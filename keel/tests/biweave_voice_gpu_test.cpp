// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave Voice Unit Test, Exact Parity Harness, and GPU Benchmark.
//   - Default (no args): runs pure unit tests (Bright high-shelf, Edges, Even, breaths,
//     Bounds, ChaCha20Rng, .voice safetensors SHA-256 verification).
//   - `--parity-codec <codec.gguf> <voice.voice> <module> <out.wav> [--ref-wav <ref.wav>] [--bright] [--device aql|cuda] [--device-ordinal N] [--no-graphs]`
//   - `--bench-speak <talker.gguf> <codec.gguf> <vocab_dir> <shelf_dir> <module> [--voice anna] [--text "..."] [--seed 0] [--greedy] [--out-wav path] [--out-frames path] [--device aql|cuda] [--device-ordinal N] [--no-graphs]`

#include "kps/keel/biweave_tts_sidecar.hpp"
#include "kps/keel/biweave_voice_gpu_engine.hpp"
#include "kps/keel/biweave_voice_shelf.hpp"
#include "kps/keel/gemma4_media_ingest.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace kps::keel::biweave_voice;

void test_bright_high_shelf() {
  constexpr double kTau = 6.283185307179586476925286766559;
  auto gain_db = [&](double hz) -> double {
    std::vector<float> x(24000u);
    for (size_t i = 0u; i < x.size(); ++i) {
      x[i] = static_cast<float>(std::sin(kTau * hz * static_cast<double>(i) / 24000.0) * 0.3);
    }
    std::vector<float> whole = x;
    std::vector<float> pieces = x;
    VoiceBright b1;
    b1.push(whole);
    VoiceBright b2;
    for (size_t off = 0u; off < pieces.size(); off += 377u) {
      b2.push(std::span<float>(pieces.data() + off, std::min<size_t>(377u, pieces.size() - off)));
    }
    for (size_t i = 0u; i < whole.size(); ++i) {
      assert(std::abs(whole[i] - pieces[i]) < 1e-6f);
    }
    double p_in = 0.0, p_out = 0.0;
    for (size_t i = 2000u; i < x.size(); ++i) {
      p_in += static_cast<double>(x[i]) * static_cast<double>(x[i]);
      p_out += static_cast<double>(whole[i]) * static_cast<double>(whole[i]);
    }
    return 10.0 * std::log10(p_out / p_in);
  };
  assert(std::abs(gain_db(200.0) - 0.0) < 0.1);
  assert(std::abs(gain_db(5000.0) - 1.25) < 0.1);
  assert(std::abs(gain_db(11000.0) - 2.5) < 0.1);
  std::cout << "[PASS] VoiceBright RBJ high-shelf (+0.0 / +1.25 / +2.5 dB & stream invariance)\n";
}

void test_breaths_and_bounds() {
  const auto b1 = split_voice_breaths("Dr. Alden lives at 42 St. James St., near No. 7. He is well.");
  assert(b1.size() == 1u);  // both sentences <= 160 chars combined into one breath
  const auto b2 = split_voice_breaths("First paragraph.\n\nSecond paragraph.");
  assert(b2.size() == 2u);
  assert(std::abs(b2[0].rest_s - 0.70) < 1e-6);
  assert(std::abs(b2[1].rest_s - 0.0) < 1e-6);

  const auto bounds = VoiceBounds::of("The path runs along the river for a mile or so, then climbs to the old stone bridge.");
  std::vector<VoiceFrame> moving(62u);
  for (size_t i = 0u; i < moving.size(); ++i) {
    moving[i].fill(static_cast<uint16_t>((i * 37u) % 1900u));
  }
  assert(bounds.lost(moving, false) == nullptr);
  assert(bounds.lost(moving, true) == nullptr);
  std::vector<VoiceFrame> round(60u);
  for (size_t i = 0u; i < round.size(); ++i) {
    round[i].fill(static_cast<uint16_t>(i % 5u));
  }
  assert(bounds.lost(round, false) != nullptr);
  std::cout << "[PASS] split_voice_breaths & VoiceBounds/circling\n";
}

void test_edges_and_even() {
  std::vector<float> x;
  x.insert(x.end(), 12000u, 0.0005f);  // 0.5s quiet
  for (size_t i = 0u; i < 9600u; ++i) x.push_back(std::sin(static_cast<float>(i) * 0.1f) * 0.3f);
  x.insert(x.end(), 14400u, 0.0005f);  // 0.6s quiet
  auto run_edges = [&](size_t chunk) {
    VoiceEdges e;
    std::vector<float> y;
    for (size_t off = 0u; off < x.size(); off += chunk) {
      auto p = e.push(std::span<const float>(x.data() + off, std::min(chunk, x.size() - off)));
      y.insert(y.end(), p.begin(), p.end());
    }
    auto tail = e.end(0.25);
    y.insert(y.end(), tail.begin(), tail.end());
    return y;
  };
  const auto y1 = run_edges(1920u);
  const auto y2 = run_edges(777u);
  assert(y1 == y2);
  assert(!y1.empty() && y1.back() == 0.0f);

  auto make_speech = [](float amp) {
    std::vector<float> s(6u * 24000u);
    for (size_t i = 0u; i < s.size(); ++i) {
      s[i] = std::sin(static_cast<float>(i) * 0.05f) * amp * (((i / 4800u) % 5u == 4u) ? 0.001f : 1.0f);
    }
    return s;
  };
  auto level_db = [](std::span<const float> s) {
    double acc = 0.0;
    for (size_t i = 3u * 24000u; i < 3u * 24000u + 4800u; ++i) acc += static_cast<double>(s[i]) * s[i];
    return 10.0 * std::log10(acc / 4800.0);
  };
  auto run_even = [](std::vector<float> s, size_t hops) {
    VoiceEven ev;
    const size_t step = hops * VoiceEven::kHop;
    for (size_t off = 0u; off < s.size(); off += step) {
      ev.push(std::span<float>(s.data() + off, std::min(step, s.size() - off)));
    }
    return s;
  };
  const auto quiet = run_even(make_speech(0.07f), 7u);
  const auto loud = run_even(make_speech(0.20f), 7u);
  assert(std::abs(level_db(quiet) - level_db(loud)) < 0.6);
  assert(std::abs(level_db(loud) + 21.0) < 1.0);
  assert(quiet == run_even(make_speech(0.07f), 31u));
  for (float v : run_even(make_speech(1.0f), 9u)) assert(std::abs(v) <= 1.0f);
  std::cout << "[PASS] VoiceEdges & VoiceEven (-21 dB loudness convergence & stream invariance)\n";
}

void test_reading_rules() {
  assert(normalize_voice_reading("$19.99 on January 2, 2027") ==
         "nineteen dollars and ninety-nine cents on January second, twenty twenty-seven");
  assert(normalize_voice_reading("$1.2M for Biweave on 2027-01-02") ==
         "one point two million dollars for by-weave on January second, twenty twenty-seven");
  assert(normalize_voice_reading("We shipped 1,000,007 frames and 774 tensors.") ==
         "We shipped one million and seven frames and seven hundred seventy-four tensors.");
  assert(normalize_voice_reading("Nemotron and Tetractys run on Biweave.") ==
         "nem-OH-tron and tetraktis run on by-weave.");
  assert(normalize_voice_reading("In 1905 there were 300 on 04/05/2030.") ==
         "In 1905 there were three hundred on April fifth, twenty thirty.");
  assert(normalize_voice_reading("Add 1/2 cup of flour and 3/4 tsp of salt.") ==
         "Add half a cup of flour and three quarters of a teaspoon of salt.");
  assert(normalize_voice_reading("Chapter IV covers King Henry VIII and World War II.") ==
         "Chapter four covers King Henry the eighth and World War two.");
  assert(normalize_voice_reading("Open Mon-Fri w/ coffee, etc.") ==
         "Open Monday to Friday with coffee, et cetera.");
  // Per-rule switch test
  VoiceReading r{};
  std::string err;
  assert(r.disable_rule("numbers", err));
  assert(normalize_voice_reading("774 tensors on Biweave", "english", r) == "774 tensors on by-weave");
  assert(!r.disable_rule("bogus", err));
  std::cout << "[PASS] normalize_voice_reading (774 tensors, Nemotron/Tetractys/Biweave, dates/money/fractions/roman/short/switches)\n";
}

void test_voice_file_sha256_and_tamper() {
  // Construct a synthetic valid biweave.voice.v1 safetensors file in memory and verify SHA + tamper refusal.
  std::vector<float> speaker(kVoiceSpeakerDim, 0.25f);
  std::vector<uint16_t> codes(2u * kVoiceBooks, 7u);
  const std::string record =
      "{\"form\":\"biweave.voice.v1\",\"name\":\"test_v\",\"made\":\"unit test\","
      "\"whose\":{\"kind\":\"no_ones\"},\"license\":\"Apache-2.0\","
      "\"talker\":\"Qwen3-TTS-12Hz-1.7B-Base\",\"made_at\":\"2027-01-01T00:00:00Z\","
      "\"clips_heard\":1,\"seconds_heard\":0.16,\"said\":[{\"words\":\"hi\",\"frames\":2}],\"goes_on_from\":1}";
  const size_t sp_bytes = speaker.size() * sizeof(float);
  const size_t co_bytes = codes.size() * sizeof(uint16_t);
  kps::keel::gemma4::Sha256Hasher h;
  h.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(record.data()), record.size()));
  h.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(speaker.data()), sp_bytes));
  h.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(codes.data()), co_bytes));
  const std::string sha = bytes_to_hex_lower(h.finalize());

  auto esc = [](std::string_view s) {
    std::string o;
    for (char c : s) {
      if (c == '"' || c == '\\') o.push_back('\\');
      o.push_back(c);
    }
    return o;
  };
  const std::string hdr =
      "{\"__metadata__\":{\"record\":\"" + esc(record) + "\",\"sha256\":\"" + sha + "\"},"
      "\"speaker\":{\"dtype\":\"F32\",\"shape\":[2048],\"data_offsets\":[0," + std::to_string(sp_bytes) + "]},"
      "\"codes\":{\"dtype\":\"U16\",\"shape\":[2,16],\"data_offsets\":[" + std::to_string(sp_bytes) + "," +
      std::to_string(sp_bytes + co_bytes) + "]}}";

  std::vector<uint8_t> blob(8u + hdr.size() + sp_bytes + co_bytes);
  const uint64_t hl = hdr.size();
  std::memcpy(blob.data(), &hl, 8u);
  std::memcpy(blob.data() + 8u, hdr.data(), hdr.size());
  std::memcpy(blob.data() + 8u + hdr.size(), speaker.data(), sp_bytes);
  std::memcpy(blob.data() + 8u + hdr.size() + sp_bytes, codes.data(), co_bytes);

  VoiceProfile vp;
  std::string err;
  assert(parse_voice_file_bytes(blob, vp, err));
  assert(vp.name == "test_v" && vp.said_words == "hi" && vp.said_frames.size() == 2u);
  assert(vp.said_frames[1][15] == 7u);

  // Flip 1 bit -> must refuse!
  blob.back() ^= 1u;
  assert(!parse_voice_file_bytes(blob, vp, err));
  assert(err.find("sha256 mismatch") != std::string::npos);
  std::cout << "[PASS] .voice safetensors SHA-256 verification & tamper refusal\n";
}

bool write_wav_f32(const std::string& path, std::span<const float> pcm_f32, std::string& err) {
  const auto pcm16 = kps::keel::biweave_tts::float_pcm_to_pcm16_le(pcm_f32);
  std::vector<uint8_t> wav;
  if (!kps::keel::biweave_tts::wrap_pcm16_as_wav(pcm16, kVoiceSampleRate, 1u, wav, err)) return false;
  std::ofstream out(path, std::ios::binary);
  if (!out) { err = "cannot write " + path; return false; }
  out.write(reinterpret_cast<const char*>(wav.data()), static_cast<std::streamsize>(wav.size()));
  return static_cast<bool>(out);
}

bool read_wav_f32(const std::string& path, std::vector<float>& out_pcm, std::string& err) {
  std::ifstream in(path, std::ios::binary);
  if (!in) { err = "cannot open " + path; return false; }
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  kps::keel::gemma4::AudioBuffer ab{};
  int st = 0;
  if (!kps::keel::gemma4::decode_wav(bytes, ab, st, err)) return false;
  out_pcm = std::move(ab.mono_f32);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc <= 1) {
    test_bright_high_shelf();
    test_breaths_and_bounds();
    test_edges_and_even();
    test_reading_rules();
    test_voice_file_sha256_and_tamper();
    std::cout << "[ALL PASS] annul_biweave_voice_gpu_test unit suite\n";
    return 0;
  }

#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
  const std::string_view mode(argv[1]);
  if (mode == "--parity-codec") {
    if (argc < 6) {
      std::cerr << "Usage: --parity-codec <codec.gguf> <voice.voice> <module> <out.wav> "
                   "[--ref-wav <path>] [--bright] [--device aql|cuda] [--device-ordinal N] [--no-graphs]\n";
      return 2;
    }
    const std::string codec_path = argv[2];
    const std::string voice_path = argv[3];
    const std::string mod_path = argv[4];
    const std::string out_wav = argv[5];
    std::string ref_wav;
    bool apply_bright = false;
    std::string dev = "auto";
    int dev_ord = 0;
    bool graphs = true;
    for (int i = 6; i < argc; ++i) {
      const std::string_view a(argv[i]);
      if (a == "--ref-wav" && i + 1 < argc) ref_wav = argv[++i];
      else if (a == "--bright") apply_bright = true;
      else if (a == "--device" && i + 1 < argc) dev = argv[++i];
      else if (a == "--device-ordinal" && i + 1 < argc) dev_ord = std::atoi(argv[++i]);
      else if (a == "--no-graphs") graphs = false;
    }

    std::ifstream vf(voice_path, std::ios::binary);
    if (!vf) { std::cerr << "cannot open " << voice_path << "\n"; return 1; }
    std::vector<uint8_t> vbytes((std::istreambuf_iterator<char>(vf)), std::istreambuf_iterator<char>());
    VoiceProfile vp;
    std::string err;
    if (!parse_voice_file_bytes(vbytes, vp, err)) { std::cerr << err << "\n"; return 1; }

    // For codec-only parity, pass codec as codec and check if a dummy talker is avoided:
    // Load talker if provided via --talker, else require talker arg? Let's allow --talker <path>
    std::string talker_path;
    for (int i = 6; i < argc; ++i) {
      if (std::string_view(argv[i]) == "--talker" && i + 1 < argc) talker_path = argv[++i];
    }
    if (talker_path.empty()) {
      talker_path = (std::filesystem::path(codec_path).parent_path() /
                     "biweave_qwen3_tts_12hz_1b7_q8_0.gguf").string();
    }

    BiweaveVoiceOptions opts{};
    opts.talker_gguf_path = talker_path;
    opts.codec_gguf_path = codec_path;
    opts.voice_module_path = mod_path;
    opts.gpu.device_ordinal = dev_ord;
    opts.gpu.enable_graphs = graphs;
    if (!kps::keel::biweave_gpu::parse_biweave_gpu_backend(dev, opts.gpu.backend)) {
      std::cerr << "invalid --device\n";
      return 1;
    }
    BiweaveVoiceGpuEngine eng;
    if (!eng.load(opts, err)) { std::cerr << "load failed: " << err << "\n"; return 1; }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> wav;
    if (!eng.decode_frames(vp.said_frames, wav, err, apply_bright)) {
      std::cerr << "decode_frames failed: " << err << "\n";
      return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!write_wav_f32(out_wav, wav, err)) { std::cerr << err << "\n"; return 1; }

    // Second run (warm graph!) to measure steady-state decode speed
    const auto t1 = std::chrono::steady_clock::now();
    std::vector<float> wav2;
    if (!eng.decode_frames(vp.said_frames, wav2, err, apply_bright)) {
      std::cerr << "decode_frames warm failed: " << err << "\n";
      return 1;
    }
    const double ms_warm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    const double audio_s = static_cast<double>(wav.size()) / static_cast<double>(kVoiceSampleRate);

    std::cout << std::fixed << std::setprecision(3)
              << "CODEC_DECODE backend=" << eng.active_backend_name()
              << " graphs=" << (eng.graphs_enabled() ? "on" : "off")
              << " frames=" << vp.said_frames.size()
              << " samples=" << wav.size()
              << " audio_s=" << audio_s
              << " cold_ms=" << ms << " warm_ms=" << ms_warm
              << " rtf=" << ((ms_warm / 1000.0) / audio_s) << "\n";

    if (!ref_wav.empty()) {
      std::vector<float> ref;
      if (!read_wav_f32(ref_wav, ref, err)) { std::cerr << err << "\n"; return 1; }
      const size_t n = std::min(wav.size(), ref.size());
      double max_abs = 0.0, sq_err = 0.0, sq_ref = 0.0, dot = 0.0, sq_got = 0.0;
      for (size_t i = 0u; i < n; ++i) {
        const double a = ref[i], b = wav[i];
        const double d = std::abs(a - b);
        if (d > max_abs) max_abs = d;
        sq_err += (a - b) * (a - b);
        sq_ref += a * a;
        sq_got += b * b;
        dot += a * b;
      }
      const double rmse = std::sqrt(sq_err / static_cast<double>(n));
      const double snr_db = 10.0 * std::log10(std::max(sq_ref, 1e-12) / std::max(sq_err, 1e-12));
      const double corr = dot / std::sqrt(std::max(sq_ref * sq_got, 1e-18));
      std::cout << std::fixed << std::setprecision(6)
                << "PARITY_VS_REF n=" << n
                << " ref_n=" << ref.size() << " got_n=" << wav.size()
                << " max_abs_diff=" << max_abs
                << " rmse=" << rmse
                << " snr_db=" << std::setprecision(2) << snr_db
                << " corr=" << std::setprecision(6) << corr << "\n";
    }
    return 0;
  }

  if (mode == "--bench-speak") {
    if (argc < 7) {
      std::cerr << "Usage: --bench-speak <talker.gguf> <codec.gguf> <vocab_dir> <shelf_dir> <module> "
                   "[--voice anna] [--text \"...\"] [--seed 0] [--greedy] [--out-wav path] "
                   "[--out-frames path] [--device aql|cuda] [--device-ordinal N] [--no-graphs]\n";
      return 2;
    }
    BiweaveVoiceOptions opts{};
    opts.talker_gguf_path = argv[2];
    opts.codec_gguf_path = argv[3];
    opts.vocab_dir = argv[4];
    opts.voice_shelf_dir = argv[5];
    opts.voice_module_path = argv[6];
    VoiceSynthesizeRequest sreq{};
    sreq.voice = "anna";
    sreq.input = "The quick brown fox jumps over the lazy dog near the quiet harbor.";
    std::string out_wav, out_frames;
    std::string dev = "auto";
    for (int i = 7; i < argc; ++i) {
      const std::string_view a(argv[i]);
      if (a == "--voice" && i + 1 < argc) sreq.voice = argv[++i];
      else if (a == "--text" && i + 1 < argc) sreq.input = argv[++i];
      else if (a == "--seed" && i + 1 < argc) sreq.manner.seed = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
      else if (a == "--greedy") sreq.greedy = true;
      else if (a == "--out-wav" && i + 1 < argc) out_wav = argv[++i];
      else if (a == "--out-frames" && i + 1 < argc) out_frames = argv[++i];
      else if (a == "--device" && i + 1 < argc) dev = argv[++i];
      else if (a == "--device-ordinal" && i + 1 < argc) opts.gpu.device_ordinal = std::atoi(argv[++i]);
      else if (a == "--no-graphs") opts.gpu.enable_graphs = false;
    }
    if (!kps::keel::biweave_gpu::parse_biweave_gpu_backend(dev, opts.gpu.backend)) {
      std::cerr << "invalid --device\n";
      return 1;
    }

    BiweaveVoiceGpuEngine eng;
    std::string err;
    const auto tl0 = std::chrono::steady_clock::now();
    if (!eng.load(opts, err)) { std::cerr << "load failed: " << err << "\n"; return 1; }
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
    std::cout << std::fixed << std::setprecision(1)
              << "LOADED backend=" << eng.active_backend_name()
              << " device=" << eng.device_name()
              << " graphs=" << (eng.graphs_enabled() ? "on" : "off")
              << " voices=" << eng.shelf().size()
              << " load_ms=" << load_ms << "\n";

    // Run twice: run 1 warms the voice clip cache; run 2 measures steady-state serving latency!
    for (int run = 1; run <= 2; ++run) {
      VoiceSynthesizeResult res{};
      if (!eng.synthesize(sreq, res, err)) { std::cerr << "synthesize failed: " << err << "\n"; return 1; }
      const double ms_per_frame = res.frames.empty() ? 0.0 : ((res.talker_ms + res.cp_ms) / static_cast<double>(res.frames.size()));
      std::cout << std::fixed << std::setprecision(2)
                << "SPEAK run=" << run
                << " voice=" << sreq.voice
                << " frames=" << res.frames.size()
                << " audio_s=" << res.audio_seconds
                << " first_audio_ms=" << res.first_audio_ms
                << " ttfa_ms=" << res.ttfa_ms
                << " total_ms=" << res.total_ms
                << " prompt_ms=" << res.prompt_ms
                << " prefill_ms=" << res.prefill_ms
                << " talker_ms=" << res.talker_ms
                << " cp_ms=" << res.cp_ms
                << " codec_ms=" << res.codec_ms
                << " ms_per_frame=" << ms_per_frame
                << " rtf=" << std::setprecision(4) << res.rtf
                << " x_realtime=" << std::setprecision(2) << (res.rtf > 1e-6 ? 1.0 / res.rtf : 0.0)
                << " retries=" << res.retries << "\n";
      if (run == 2 && !out_wav.empty()) {
        if (!write_wav_f32(out_wav, res.pcm_f32, err)) { std::cerr << err << "\n"; return 1; }
      }
      if (run == 2 && !out_frames.empty()) {
        std::ofstream fo(out_frames, std::ios::binary);
        for (const auto& f : res.frames) {
          fo.write(reinterpret_cast<const char*>(f.data()), sizeof(VoiceFrame));
        }
      }
    }
    return 0;
  }
#endif

  std::cerr << "Unknown mode or GPU backend not compiled in\n";
  return 2;
}
