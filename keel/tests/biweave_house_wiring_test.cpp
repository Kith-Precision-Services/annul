// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave House Wiring Test (Hearth oss120b H=2880 & Mistral/Nano Nemochonk):
//   1. ForOss120b(2880) & ForMistralNano(dim) Vision/Audio/TTS/Ingest presets & Trap #4 radial guards.
//   2. Disjoint multimodal scatter invariance (0.0-ULP text preservation, chunk slicing, bounds/overlap
//      fail-closed) across BiweaveEmbedOverrides, HearthAqlEngine, and NemoChonkAqlEngine.
//   3. Shared Biweave House CLI flag parsing & validation (paired trunk/proj, loopback-only TTS URL),
//      /health readiness JSON fields, opt-in chat modalities:["text","audio"] parsing & 0-byte no-op,
//      and live loopback Track-3 POST /v1/audio/speech + <think>...</think> stripping via HttpEdge.

#undef NDEBUG
#include <cassert>

#include "kps/keel/biweave_media_ingest.hpp"
#include "kps/keel/biweave_modality_bank.hpp"
#include "kps/keel/biweave_qwen3_audio_config.hpp"
#include "kps/keel/biweave_qwen4_vision_config.hpp"
#include "kps/keel/biweave_tts_sidecar.hpp"
#include "kps/keel/hearth_aql_engine.hpp"
#include "kps/keel/nemochonk_aql_engine.hpp"
#include "kps/serve/biweave_house_cli.hpp"
#include "kps/serve/http_edge.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace ba = kps::keel::biweave_audio;
namespace bt = kps::keel::biweave_tts;
namespace bv = kps::keel::biweave_vision;
namespace bw = kps::keel::biweave;
namespace sv = kps::serve;

void test_presets_and_trap4_radial_guards() {
  // 1. Hearth (oss120b, H=2880, empirical token_embd Q8_0 p50 RMS=1.750) presets
  const auto oss_vis_def = bv::BiweaveQwen4VisionConfig::ForOss120b();
  const auto oss_vis_2880 = bv::BiweaveQwen4VisionConfig::ForOss120b(2880);
  assert(oss_vis_def.text_hidden_size == 2880);
  assert(oss_vis_2880.text_hidden_size == 2880);
  assert(oss_vis_2880.adapter_norm_mode == bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm);
  assert(std::fabs(oss_vis_2880.adapter_norm_eps - 1e-5f) < 1e-8f);
  assert(std::fabs(oss_vis_2880.adapter_gamma_init - 1.750f) < 1e-6f);

  const auto oss_aud_2880 = ba::BiweaveQwen3AudioConfig::ForOss120b(2880);
  assert(oss_aud_2880.text_hidden_size == 2880);
  assert(oss_aud_2880.adapter_norm_mode == bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm);
  assert(std::fabs(oss_aud_2880.adapter_norm_eps - 1e-5f) < 1e-8f);
  assert(std::fabs(oss_aud_2880.adapter_gamma_init - 1.750f) < 1e-6f);

  const auto oss_tts = bt::BiweaveHiddenToTalkerConfig::ForOss120b();
  assert(oss_tts.llm_hidden_size == 2880 && oss_tts.talker_dim == 2048);

  // 2. Mistral / Nano (Nemochonk) dynamic dim presets
  for (int32_t dim : {2048, 3072, 4096, 5120}) {
    const auto nano_vis = bv::BiweaveQwen4VisionConfig::ForMistralNano(dim);
    const auto nano_aud = ba::BiweaveQwen3AudioConfig::ForMistralNano(dim);
    const auto nano_tts = bt::BiweaveHiddenToTalkerConfig::ForMistralNano(dim);
    assert(nano_vis.text_hidden_size == dim);
    assert(nano_vis.adapter_norm_mode == bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm);
    assert(std::fabs(nano_vis.adapter_norm_eps - 1e-5f) < 1e-8f);
    assert(nano_aud.text_hidden_size == dim);
    assert(nano_aud.adapter_norm_mode == bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm);
    assert(std::fabs(nano_aud.adapter_norm_eps - 1e-5f) < 1e-8f);
    assert(nano_tts.llm_hidden_size == dim && nano_tts.talker_dim == 2048);
  }
  const auto nano_pol = bv::BiweaveIngestPolicy::ForMistralNano();
  assert(nano_pol.boi_token == "<|boi|>" && nano_pol.boa_token == "<|boa|>");

  // 3. Trap #4 fail-closed radial norm calibration guards (oss120b & MistralNano)
  float g_rms = 0.0f;
  std::string err;

  const std::vector<float> gamma_oss_ok(2880u, 1.750f);
  assert(bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm, gamma_oss_ok,
      "oss120b.vision", bw::RadialGammaGuard::ForOss120b(), g_rms, err));
  assert(std::fabs(g_rms - 1.750f) < 1e-5f);

  const std::vector<float> gamma_nano_ok(3072u, 0.040f);
  assert(bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm, gamma_nano_ok,
      "nano.audio", bw::RadialGammaGuard::ForMistralNano(), g_rms, err));
  assert(std::fabs(g_rms - 0.040f) < 1e-5f);

  std::vector<float> gamma_muse_ok(6656u, 1.000f);
  gamma_muse_ok[0] = -1.000f;  // allow learned negative sign-flip channels
  assert(bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm, gamma_muse_ok,
      "muse15.vision", bw::RadialGammaGuard::ForMuseGlimmer15(), g_rms, err));
  assert(std::fabs(g_rms - 1.000f) < 1e-5f);
  assert(!bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm, gamma_nano_ok,
      "muse15.wrong_scale", bw::RadialGammaGuard::ForMuseGlimmer15(), g_rms, err));

  // Refuse WeightlessRmsNorm (RMS=1.0 shock) for both oss120b & MistralNano
  assert(!bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::WeightlessRmsNorm, gamma_oss_ok,
      "oss120b.vision", bw::RadialGammaGuard::ForOss120b(), g_rms, err));
  assert(!bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::WeightlessRmsNorm, gamma_nano_ok,
      "nano.vision", bw::RadialGammaGuard::ForMistralNano(), g_rms, err));

  // Refuse out-of-window (too small, too large / exploded, empty, NaN)
  const std::vector<float> gamma_tiny(64u, 0.0005f);
  const std::vector<float> gamma_huge(64u, 10.000f);
  std::vector<float> gamma_nan(64u, 1.750f);
  gamma_nan[7] = std::numeric_limits<float>::quiet_NaN();
  assert(!bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm, gamma_tiny,
      "oss120b", bw::RadialGammaGuard::ForOss120b(), g_rms, err));
  assert(!bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm, gamma_huge,
      "oss120b", bw::RadialGammaGuard::ForOss120b(), g_rms, err));
  assert(!bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm, {},
      "nano", bw::RadialGammaGuard::ForMistralNano(), g_rms, err));
  assert(!bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm, gamma_nan,
      "nano", bw::RadialGammaGuard::ForMistralNano(), g_rms, err));

  std::cout << "[PASS] ForOss120b(2880) & ForMistralNano(dim) presets + Trap #4 radial guards\n";
}

void test_disjoint_multimodal_scatter_and_engine_contracts() {
  std::string err;

  // 1. Exact n_mm == 0 zero-diff invariance across multi-chunk prefill
  const int32_t T = 26;
  const int32_t D = 16;
  std::vector<float> seq_orig(static_cast<size_t>(T * D));
  for (size_t i = 0; i < seq_orig.size(); ++i) {
    seq_orig[i] = static_cast<float>(static_cast<int32_t>(i % 89u) - 44) * 0.0125f;
  }
  std::vector<float> seq = seq_orig;

  bw::BiweaveEmbedOverrides ov;
  assert(!ov.active() && ov.count() == 0u);
  assert(ov.stage({}, {}, {}, {}, D, err));
  assert(!ov.active());
  for (int32_t off = 0; off < T; off += 7) {
    const int32_t chunk = std::min(7, T - off);
    assert(ov.apply_chunk(seq.data() + static_cast<size_t>(off * D), off, chunk, T, D, err));
  }
  assert(seq == seq_orig);

  // 2. Disjoint vision + audio rows across chunk boundaries (unsorted input order!)
  const std::vector<int32_t> vis_rows = {18, 2, 7};
  const std::vector<int32_t> aud_rows = {13, 6, 24};
  std::vector<float> vis_emb(vis_rows.size() * static_cast<size_t>(D));
  std::vector<float> aud_emb(aud_rows.size() * static_cast<size_t>(D));
  for (size_t i = 0; i < vis_rows.size(); ++i) {
    for (int32_t c = 0; c < D; ++c) {
      vis_emb[i * static_cast<size_t>(D) + static_cast<size_t>(c)] =
          10.0f + static_cast<float>(i) + static_cast<float>(c) * 0.01f;
    }
  }
  for (size_t i = 0; i < aud_rows.size(); ++i) {
    for (int32_t c = 0; c < D; ++c) {
      aud_emb[i * static_cast<size_t>(D) + static_cast<size_t>(c)] =
          -20.0f - static_cast<float>(i) - static_cast<float>(c) * 0.01f;
    }
  }
  assert(ov.stage(vis_emb, vis_rows, aud_emb, aud_rows, D, err));
  assert(ov.active() && ov.count() == 6u && ov.hidden_size() == D);

  // Verify apply_chunk AND slice_chunk + NemoChonkAqlEngine::slice_vision_scatter parity!
  std::vector<int32_t> mat_rows;
  std::vector<float> mat_embeds;
  ov.materialize_contiguous(mat_rows, mat_embeds);
  const std::vector<int32_t> expected_sorted_rows = {2, 6, 7, 13, 18, 24};
  assert(mat_rows == expected_sorted_rows);
  kps::keel::VisionScatterView full_view{
      mat_embeds.data(), mat_rows.data(), static_cast<int32_t>(mat_rows.size())};

  for (int32_t off = 0; off < T; off += 7) {
    const int32_t chunk = std::min(7, T - off);
    assert(ov.apply_chunk(seq.data() + static_cast<size_t>(off * D), off, chunk, T, D, err));

    std::vector<int32_t> sl_rows, nc_rows;
    std::vector<float> sl_emb, nc_emb;
    kps::keel::VisionScatterView nc_view{};
    assert(ov.slice_chunk(off, chunk, T, sl_rows, sl_emb, err));
    kps::keel::NemoChonkAqlEngine::slice_vision_scatter(
        full_view, off, chunk, D, nc_rows, nc_emb, nc_view);
    assert(sl_rows == nc_rows);
    assert(sl_emb == nc_emb);
  }

  for (int32_t r = 0; r < T; ++r) {
    const float* got = seq.data() + static_cast<size_t>(r * D);
    auto vit = std::find(vis_rows.begin(), vis_rows.end(), r);
    auto ait = std::find(aud_rows.begin(), aud_rows.end(), r);
    if (vit != vis_rows.end()) {
      const size_t idx = static_cast<size_t>(vit - vis_rows.begin());
      assert(std::memcmp(got, vis_emb.data() + idx * static_cast<size_t>(D),
                         static_cast<size_t>(D) * sizeof(float)) == 0);
    } else if (ait != aud_rows.end()) {
      const size_t idx = static_cast<size_t>(ait - aud_rows.begin());
      assert(std::memcmp(got, aud_emb.data() + idx * static_cast<size_t>(D),
                         static_cast<size_t>(D) * sizeof(float)) == 0);
    } else {
      assert(std::memcmp(got, seq_orig.data() + static_cast<size_t>(r * D),
                         static_cast<size_t>(D) * sizeof(float)) == 0);
    }
  }

  // 3. Fail-closed checks: overlap, duplicate, negative, OOB, mismatched dims
  const std::vector<int32_t> overlap_aud = {7, 9, 11};
  const std::vector<int32_t> dup_vis = {4, 4, 8};
  const std::vector<int32_t> neg_vis = {-1, 2, 3};
  const std::vector<int32_t> oob_vis = {1, 2, T};
  assert(!ov.stage(vis_emb, vis_rows, aud_emb, overlap_aud, D, err));
  assert(!ov.active());
  assert(!ov.stage(vis_emb, dup_vis, {}, {}, D, err));
  assert(!ov.stage(vis_emb, neg_vis, {}, {}, D, err));
  assert(!ov.stage(vis_emb, {}, {}, {}, D, err));
  assert(ov.stage(vis_emb, oob_vis, {}, {}, D, err));
  std::vector<float> seq_oob = seq_orig;
  assert(!ov.scatter_into_sequence(seq_oob, T, D, err));
  assert(!ov.active());  // ScopedClear cleaned up on error
  assert(seq_oob == seq_orig);

  // 4. HearthAqlEngine & NemoChonkAqlEngine Biweave Modality Bank API contracts
  kps::keel::HearthAqlEngine hearth;
  assert(!hearth.has_vision() && !hearth.has_biweave_vision());
  assert(!hearth.has_audio() && !hearth.has_biweave_audio() && !hearth.has_ast_tagger());
  assert(!hearth.has_pending_embed_overrides() && hearth.pending_embed_overrides_count() == 0u);
  assert(hearth.set_pending_embed_overrides({}, {}, {}, {}, err));
  const std::vector<float> h_row(static_cast<size_t>(hearth.arch().hidden), 0.08f);
  const std::array<int32_t, 1> r0 = {0};
  assert(!hearth.set_pending_embed_overrides(h_row, r0, h_row, r0, err));  // overlap rejected
  assert(hearth.set_pending_embed_overrides(h_row, r0, {}, {}, err));
  assert(hearth.has_pending_embed_overrides() && hearth.pending_embed_overrides_count() == 1u);
  hearth.clear_pending_embed_overrides();
  assert(!hearth.has_pending_embed_overrides());

  kps::keel::NemoChonkAqlEngine nano;
  assert(!nano.has_biweave_vision() && !nano.has_biweave_audio() && !nano.has_ast_tagger());
  assert(!nano.has_pending_biweave_scatter() && nano.pending_biweave_scatter_count() == 0u);
  assert(nano.set_pending_biweave_scatter({}, {}, {}, {}, err));
  const std::vector<float> n_row(static_cast<size_t>(nano.arch().dim), 0.04f);
  assert(!nano.set_pending_biweave_scatter(n_row, r0, n_row, r0, err));  // overlap rejected
  assert(nano.set_pending_biweave_scatter(n_row, r0, {}, {}, err));
  assert(nano.has_pending_biweave_scatter() && nano.pending_biweave_scatter_count() == 1u);
  nano.clear_pending_biweave_scatter();
  assert(!nano.has_pending_biweave_scatter());

  std::cout << "[PASS] Disjoint multimodal scatter invariance + Hearth & Nemochonk engine contracts\n";
}

void test_biweave_cli_and_health_json() {
  // 1. Valid full Biweave House CLI parse
  const char* argv_ok[] = {
      "prog",
      "--biweave-vision-trunk", "/models/qwen4_vit.safetensors",
      "--biweave-vision-proj", "/models/hearth_vis_proj.safetensors",
      "--biweave-audio-trunk", "/models/qwen3_aut.safetensors",
      "--biweave-audio-proj", "/models/hearth_aud_proj.safetensors",
      "--ast-model", "/models/ast-audioset",
      "--biweave-tts-url", "http://127.0.0.1:8195",
      "--biweave-tts-backend", "voxcpm2",
      "--biweave-tts-timeout-ms", "20000",
      "--vision-max-tokens", "512",
  };
  sv::BiweaveHouseCliOptions opts{};
  std::string err;
  for (int i = 1; i < static_cast<int>(std::size(argv_ok)); ++i) {
    assert(sv::try_parse_biweave_cli_arg(
        static_cast<int>(std::size(argv_ok)), const_cast<char**>(argv_ok), i, opts, true, err));
    assert(err.empty());
  }
  assert(sv::validate_biweave_cli_options(opts, err));
  assert(opts.has_vision_paths() && opts.has_audio_paths() && opts.has_ast_path() && opts.has_tts_url());
  assert(opts.tts_backend == bt::BiweaveTtsBackend::VoxCpm2);
  assert(opts.tts_timeout_ms == 20000);
  assert(opts.vision_max_tokens == 512);

  // 2. Fail-closed CLI validation: unpaired trunk/proj & non-loopback TTS SSRF rejection
  {
    sv::BiweaveHouseCliOptions unpaired_v{};
    unpaired_v.vision_trunk_path = "/models/qwen4_vit.safetensors";
    assert(!sv::validate_biweave_cli_options(unpaired_v, err));
  }
  {
    sv::BiweaveHouseCliOptions unpaired_a{};
    unpaired_a.audio_proj_path = "/models/aud_proj.safetensors";
    assert(!sv::validate_biweave_cli_options(unpaired_a, err));
  }
  for (const char* bad_url : {
           "http://192.0.2.5:8195",
           "https://127.0.0.1:8195",
           "http://169.254.169.254/latest/meta-data",
           "http://[::2]:8195"}) {
    sv::BiweaveHouseCliOptions bad_tts{};
    bad_tts.tts_url = bad_url;
    assert(!sv::validate_biweave_cli_options(bad_tts, err));
  }

  // 3. Health readiness JSON fields
  bw::BiweaveHealthStatus st{};
  st.vision_ready = true;
  st.audio_ready = true;
  st.ast_audio_tagger_ready = true;
  st.tts_ready = true;
  st.tts_backend = "qwen3_tts_12hz";
  st.vision_host_weights_bytes = 1234567u;
  st.audio_host_weights_bytes = 7654321u;
  std::string hj = "{\"status\":\"ok\"";
  bw::append_biweave_health_json_fields(hj, st);
  hj += "}";
  assert(hj.find("\"biweave_vision_ready\":true") != std::string::npos);
  assert(hj.find("\"biweave_audio_ready\":true") != std::string::npos);
  assert(hj.find("\"ast_audio_tagger_ready\":true") != std::string::npos);
  assert(hj.find("\"biweave_tts_ready\":true") != std::string::npos);
  assert(hj.find("\"biweave_voice_loop_ready\":true") != std::string::npos);
  assert(hj.find("\"biweave_tts_backend\":\"qwen3_tts_12hz\"") != std::string::npos);
  assert(hj.find("\"vision_host_weights_bytes\":1234567") != std::string::npos);
  assert(hj.find("\"audio_host_weights_bytes\":7654321") != std::string::npos);

  // 4. Opt-in chat modalities:["text","audio"] parsing & strict 0-byte no-op when omitted
  sv::BiweaveChatAudioOutputSpec spec{};
  assert(sv::parse_biweave_chat_audio_output_from_body(
      R"({"model":"hearth-v6","messages":[{"role":"user","content":"hi"}]})", spec, err));
  assert(!spec.want_audio);

  assert(sv::parse_biweave_chat_audio_output_from_body(
      R"({"model":"hearth-v6","modalities":["text"],"messages":[]})", spec, err));
  assert(!spec.want_audio);

  assert(sv::parse_biweave_chat_audio_output_from_body(
      R"({"model":"hearth-v6","modalities":["text","audio"],"audio":{"voice":"warm","format":"wav","speed":1.15},"messages":[]})",
      spec, err));
  assert(spec.want_audio && spec.voice == "warm" && spec.format == "wav" &&
         std::fabs(spec.speed - 1.15) < 1e-6);

  assert(!sv::parse_biweave_chat_audio_output_from_body(
      R"({"modalities":["text","hologram"]})", spec, err));
  assert(!sv::parse_biweave_chat_audio_output_from_body(
      R"({"modalities":["audio"],"audio":{"format":"mp3"}})", spec, err));
  assert(!sv::parse_biweave_chat_audio_output_from_body(
      R"({"modalities":["audio"],"audio":{"speed":3.0}})", spec, err));

  std::cout << "[PASS] Biweave House CLI validation, /health readiness JSON & chat modalities parsing\n";
}

// Minimal single-use loopback HTTP POST client for live HttpEdge testing.
std::string http_roundtrip_local(uint16_t port, const std::string& raw_req) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  assert(fd >= 0);
  sockaddr_in sa{};
  sa.sin_family = AF_INET;
  sa.sin_port = htons(port);
  assert(::inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr) == 1);
  assert(::connect(fd, reinterpret_cast<const sockaddr*>(&sa), sizeof(sa)) == 0);
  size_t sent = 0;
  while (sent < raw_req.size()) {
    const ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
    assert(n > 0);
    sent += static_cast<size_t>(n);
  }
  std::string resp;
  char buf[4096];
  while (true) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    resp.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  return resp;
}

void test_live_track3_tts_sidecar_and_http_edge_route() {
  // Spawn an ephemeral loopback mock Track-3 TTS sidecar returning 480 PCM16 samples (20 ms @ 24 kHz)
  // and capturing the exact request body so we prove <think>...</think> NEVER reaches the sidecar.
  const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  assert(lfd >= 0);
  int opt = 1;
  (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
  sockaddr_in sa{};
  sa.sin_family = AF_INET;
  sa.sin_port = htons(0);
  assert(::inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr) == 1);
  assert(::bind(lfd, reinterpret_cast<const sockaddr*>(&sa), sizeof(sa)) == 0);
  assert(::listen(lfd, 8) == 0);
  socklen_t slen = sizeof(sa);
  assert(::getsockname(lfd, reinterpret_cast<sockaddr*>(&sa), &slen) == 0);
  const uint16_t mock_port = ntohs(sa.sin_port);

  std::vector<std::string> captured_bodies;
  std::thread mock_sidecar([&]() {
    std::vector<uint8_t> pcm_bytes(480u * 2u, 0u);
    for (size_t i = 0; i < 480u; ++i) {
      const int16_t v = static_cast<int16_t>(std::llround(
          8000.0 * std::sin(2.0 * 3.141592653589793 * 440.0 * static_cast<double>(i) / 24000.0)));
      pcm_bytes[i * 2u] = static_cast<uint8_t>(v & 0xFFu);
      pcm_bytes[i * 2u + 1u] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    }
    // Serve 2 synthesis calls: 1 from POST /v1/audio/speech, 1 from chat modalities:["text","audio"]
    for (int iter = 0; iter < 2; ++iter) {
      const int cfd = ::accept(lfd, nullptr, nullptr);
      if (cfd < 0) break;
      std::string req;
      char buf[4096];
      size_t header_end = std::string::npos;
      size_t content_len = 0u;
      while (true) {
        const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        req.append(buf, static_cast<size_t>(n));
        if (header_end == std::string::npos) {
          header_end = req.find("\r\n\r\n");
          if (header_end != std::string::npos) {
            const auto cl_pos = req.find("Content-Length:");
            if (cl_pos != std::string::npos && cl_pos < header_end) {
              content_len = static_cast<size_t>(std::strtoull(req.c_str() + cl_pos + 15u, nullptr, 10));
            }
          }
        }
        if (header_end != std::string::npos && req.size() >= header_end + 4u + content_len) {
          break;
        }
      }
      if (header_end != std::string::npos) {
        captured_bodies.push_back(req.substr(header_end + 4u, content_len));
      }
      std::ostringstream hdr;
      hdr << "HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nContent-Length: " << pcm_bytes.size()
          << "\r\nConnection: close\r\n\r\n";
      const std::string h = hdr.str();
      (void)::send(cfd, h.data(), h.size(), 0);
      (void)::send(cfd, pcm_bytes.data(), pcm_bytes.size(), 0);
      ::close(cfd);
    }
    ::close(lfd);
  });

  // 1. Unconfigured TTS handler returns 503 cleanly
  const auto unconf_resp = sv::handle_biweave_audio_speech_request(
      nullptr, R"({"input":"Hello world","response_format":"wav"})");
  assert(unconf_resp.status == 503);

  // 2. Configure loopback client & wire onto live HttpEdge
  bt::BiweaveTtsSidecarClient tts_client;
  std::string err;
  assert(tts_client.configure(
      "http://127.0.0.1:" + std::to_string(mock_port),
      bt::BiweaveTtsBackend::Qwen3Tts12Hz, 5000u, err));
  assert(tts_client.is_configured());

  sv::HttpEdgeConfig ecfg{};
  ecfg.host = "127.0.0.1";
  ecfg.port = 0;
  ecfg.workers = 2;
  sv::HttpEdge edge(ecfg);
  edge.set_audio_speech_handler([&](sv::HttpRequest&& req) {
    return sv::handle_biweave_audio_speech_request(&tts_client, req.body_view());
  });
  assert(edge.start(&err));
  const uint16_t edge_port = edge.bound_port();
  assert(edge_port != 0);
  std::thread edge_th([&]() { edge.serve_forever(); });

  // 2a. GET /v1/audio/speech -> 405 Method Not Allowed
  const std::string get_resp = http_roundtrip_local(
      edge_port, "GET /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
  assert(get_resp.find("405") != std::string::npos);

  // 2b. POST /v1/audio/speech with <think>...</think> -> 200 audio/wav RIFF/WAVE & secret stripped
  const std::string speech_body =
      R"({"input":"<think>PRIVATE THOUGHTS</think>Good morning house.","response_format":"wav","voice":"default"})";
  std::ostringstream post_req;
  post_req << "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
           << "Content-Length: " << speech_body.size() << "\r\nConnection: close\r\n\r\n"
           << speech_body;
  const std::string speech_resp = http_roundtrip_local(edge_port, post_req.str());
  assert(speech_resp.find("200 OK") != std::string::npos);
  assert(speech_resp.find("Content-Type: audio/wav") != std::string::npos);
  const size_t body_off = speech_resp.find("\r\n\r\n");
  assert(body_off != std::string::npos);
  const std::string wav_out = speech_resp.substr(body_off + 4u);
  assert(wav_out.size() > 44u && wav_out.substr(0, 4) == "RIFF" && wav_out.substr(8, 4) == "WAVE");

  // 3. Opt-in chat modalities:["text","audio"] synthesis strips <think>...</think>
  sv::BiweaveChatAudioOutputSpec aspec{};
  aspec.want_audio = true;
  aspec.format = "wav";
  std::string audio_field;
  int http_status = 0;
  assert(sv::synthesize_biweave_chat_audio_json_field(
      &tts_client, aspec, "<think>hidden chain of thought</think>Ready to build.",
      "audio_house_1", audio_field, http_status, err));
  assert(http_status == 200);
  assert(audio_field.find("\"audio\":{") != std::string::npos);
  assert(audio_field.find("\"transcript\":\"Ready to build.\"") != std::string::npos);
  assert(audio_field.find("hidden chain of thought") == std::string::npos);
  assert(audio_field.find("\"sample_rate_hz\":24000") != std::string::npos);

  // Strict 0-byte no-op when want_audio == false
  sv::BiweaveChatAudioOutputSpec no_audio{};
  std::string empty_field = "sentinel";
  assert(sv::synthesize_biweave_chat_audio_json_field(
      nullptr, no_audio, "Ignored text", "audio_none", empty_field, http_status, err));
  assert(http_status == 200 && empty_field.empty());

  edge.stop();
  edge_th.join();
  mock_sidecar.join();

  assert(captured_bodies.size() == 2u);
  for (const auto& cb : captured_bodies) {
    assert(cb.find("PRIVATE THOUGHTS") == std::string::npos);
    assert(cb.find("hidden chain of thought") == std::string::npos);
    assert(cb.find("<think>") == std::string::npos);
  }
  assert(captured_bodies[0].find("Good morning house.") != std::string::npos);
  assert(captured_bodies[1].find("Ready to build.") != std::string::npos);

  std::cout << "[PASS] Live Track-3 POST /v1/audio/speech + chat modalities:[text,audio] + <think> strip\n";
}

}  // namespace

int main() {
  test_presets_and_trap4_radial_guards();
  test_disjoint_multimodal_scatter_and_engine_contracts();
  test_biweave_cli_and_health_json();
  test_live_track3_tts_sidecar_and_http_edge_route();
  std::cout << "ALL BIWEAVE HOUSE WIRING TESTS PASSED\n";
  return 0;
}
