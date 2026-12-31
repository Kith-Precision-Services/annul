// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 CTest Suite for Biweave Track-3 Speech Out Sidecar
// (`keel/include/kps/keel/biweave_tts_sidecar.hpp`):
//   1. Backend profiles (Qwen3-TTS-12Hz 24 kHz primary + VoxCPM2 48 kHz studio swap).
//   2. Spoken-text sanitizer (<think>...</think>, unclosed <think>, nested Harmony/Biweave/ChatML
//      control-token stripping) & streaming clause chunker across split-token deltas.
//   3. Strict loopback-only URL SSRF guard (127.0.0.1 / localhost / [::1] accepted; remote hosts,
//      non-http schemes, credentials, control chars, and invalid ports rejected fail-closed).
//   4. OpenAI `/v1/audio/speech` JSON parser & validator + pure C++20 PCM16 -> RIFF WAV header layout.
//   5. Live loopback TCP mock sidecar end-to-end synthesis (multi-clause streaming concat + WAV wrap).
//   6. Phase-2 `BiweaveHiddenToTalker` BF16/F32 safetensors roundtrip, `n_hid == 0` exact invariance,
//      and `ForDory2(3072)` / `ForMuse(6656)` / `ForOss120b(2880)` exact numerical parity.

#include "kps/keel/biweave_tts_sidecar.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace bt = kps::keel::biweave_tts;

void write_le64(std::ofstream& os, uint64_t v) {
  uint8_t b[8];
  for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
  os.write(reinterpret_cast<const char*>(b), 8);
}

uint16_t f32_to_bf16_rn(float v) {
  uint32_t bits = 0u;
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

float bf16_to_f32(uint16_t b) {
  const uint32_t bits = static_cast<uint32_t>(b) << 16u;
  float out = 0.0f;
  std::memcpy(&out, &bits, 4u);
  return out;
}

uint16_t rd_le16(const uint8_t* p) {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

uint32_t rd_le32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8u) |
         (static_cast<uint32_t>(p[2]) << 16u) |
         (static_cast<uint32_t>(p[3]) << 24u);
}

void write_hidden_to_talker_safetensors(
    const std::filesystem::path& path,
    int32_t llm_hidden,
    int32_t talker_dim,
    bool bf16,
    bool with_bias,
    std::vector<float>& out_ref_w,
    std::vector<float>& out_ref_b) {
  const size_t nw = static_cast<size_t>(talker_dim) * static_cast<size_t>(llm_hidden);
  const size_t nb = static_cast<size_t>(talker_dim);
  out_ref_w.resize(nw);
  out_ref_b.clear();
  if (with_bias) out_ref_b.resize(nb);

  std::vector<uint16_t> w_bf16;
  std::vector<uint16_t> b_bf16;
  if (bf16) {
    w_bf16.resize(nw);
    if (with_bias) b_bf16.resize(nb);
  }

  for (int32_t r = 0; r < talker_dim; ++r) {
    if (with_bias) {
      const float bv = 0.05f * std::sin(static_cast<float>(r + 1) * 0.23f);
      if (bf16) {
        b_bf16[static_cast<size_t>(r)] = f32_to_bf16_rn(bv);
        out_ref_b[static_cast<size_t>(r)] = bf16_to_f32(b_bf16[static_cast<size_t>(r)]);
      } else {
        out_ref_b[static_cast<size_t>(r)] = bv;
      }
    }
    for (int32_t c = 0; c < llm_hidden; ++c) {
      uint32_t h = static_cast<uint32_t>(r * 1315423911u) ^ static_cast<uint32_t>(c * 2654435761u);
      h ^= h >> 16;
      h *= 0x7feb352du;
      h ^= h >> 15;
      const float wv = (static_cast<float>(static_cast<int32_t>(h & 0xFFFFu) - 32768) / 32768.0f) * 0.05f;
      const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(llm_hidden) + static_cast<size_t>(c);
      if (bf16) {
        w_bf16[idx] = f32_to_bf16_rn(wv);
        out_ref_w[idx] = bf16_to_f32(w_bf16[idx]);
      } else {
        out_ref_w[idx] = wv;
      }
    }
  }

  const char* dtype = bf16 ? "BF16" : "F32";
  const size_t elem_b = bf16 ? 2u : 4u;
  const size_t w_bytes = nw * elem_b;
  const size_t b_bytes = with_bias ? (nb * elem_b) : 0u;

  std::string hdr = "{\"hidden_to_talker.weight\":{\"dtype\":\"" + std::string(dtype) +
                    "\",\"shape\":[" + std::to_string(talker_dim) + "," + std::to_string(llm_hidden) +
                    "],\"data_offsets\":[0," + std::to_string(w_bytes) + "]}";
  if (with_bias) {
    hdr += ",\"hidden_to_talker.bias\":{\"dtype\":\"" + std::string(dtype) +
           "\",\"shape\":[" + std::to_string(talker_dim) +
           "],\"data_offsets\":[" + std::to_string(w_bytes) + "," + std::to_string(w_bytes + b_bytes) + "]}";
  }
  hdr += "}";
  while (hdr.size() % 8u != 0u) hdr.push_back(' ');

  std::ofstream os(path, std::ios::binary | std::ios::trunc);
  assert(os.good());
  write_le64(os, static_cast<uint64_t>(hdr.size()));
  os.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  if (bf16) {
    os.write(reinterpret_cast<const char*>(w_bf16.data()), static_cast<std::streamsize>(w_bytes));
    if (with_bias) {
      os.write(reinterpret_cast<const char*>(b_bf16.data()), static_cast<std::streamsize>(b_bytes));
    }
  } else {
    os.write(reinterpret_cast<const char*>(out_ref_w.data()), static_cast<std::streamsize>(w_bytes));
    if (with_bias) {
      os.write(reinterpret_cast<const char*>(out_ref_b.data()), static_cast<std::streamsize>(b_bytes));
    }
  }
  os.flush();
  assert(os.good());
}

void test_profiles_and_ssrf_loopback_guard() {
  bt::BiweaveTtsBackend b{};
  assert(bt::parse_biweave_tts_backend("qwen3_tts_12hz", b) && b == bt::BiweaveTtsBackend::Qwen3Tts12Hz);
  assert(bt::parse_biweave_tts_backend("Qwen3-TTS", b) && b == bt::BiweaveTtsBackend::Qwen3Tts12Hz);
  assert(bt::parse_biweave_tts_backend("voxcpm2", b) && b == bt::BiweaveTtsBackend::VoxCpm2);
  assert(!bt::parse_biweave_tts_backend("unknown_tts", b));

  const auto p_qwen = bt::biweave_tts_profile(bt::BiweaveTtsBackend::Qwen3Tts12Hz);
  const auto p_vox = bt::biweave_tts_profile(bt::BiweaveTtsBackend::VoxCpm2);
  assert(p_qwen.sample_rate_hz == 24000u && std::fabs(p_qwen.clock_hz - 12.5) < 1e-9 && p_qwen.target_ttfa_ms == 97u);
  assert(p_vox.sample_rate_hz == 48000u && std::fabs(p_vox.clock_hz - 12.5) < 1e-9);

  bt::ParsedLoopbackUrl u{};
  std::string err;
  assert(bt::parse_and_validate_loopback_tts_url("http://127.0.0.1:8200", u, err));
  assert(u.connect_ip == "127.0.0.1" && u.port == 8200u && !u.is_ipv6 && u.base_path.empty());

  assert(bt::parse_and_validate_loopback_tts_url("http://localhost:8201/tts/", u, err));
  assert(u.connect_ip == "127.0.0.1" && u.port == 8201u && u.base_path == "/tts");

  assert(bt::parse_and_validate_loopback_tts_url("http://[::1]:8202", u, err));
  assert(u.connect_ip == "::1" && u.port == 8202u && u.is_ipv6);

  // Reject SSRF & malformed URLs fail-closed!
  assert(!bt::parse_and_validate_loopback_tts_url("http://example.com:8200", u, err));
  assert(!bt::parse_and_validate_loopback_tts_url("http://0.0.0.0:8200", u, err));
  assert(!bt::parse_and_validate_loopback_tts_url("http://192.0.2.1:8200", u, err));
  assert(!bt::parse_and_validate_loopback_tts_url("http://169.254.169.254/latest", u, err));
  assert(!bt::parse_and_validate_loopback_tts_url("http://127.0.0.1.evil.test:8200", u, err));
  assert(!bt::parse_and_validate_loopback_tts_url("http://[::2]:8200", u, err));
  assert(!bt::parse_and_validate_loopback_tts_url("https://127.0.0.1:8200", u, err));
  assert(!bt::parse_and_validate_loopback_tts_url("file:///etc/passwd", u, err));
  assert(!bt::parse_and_validate_loopback_tts_url("http://user:pass@127.0.0.1:8200", u, err));
  assert(!bt::parse_and_validate_loopback_tts_url("http://127.0.0.1:0", u, err));
  assert(!bt::parse_and_validate_loopback_tts_url("http://127.0.0.1:8200\r\nX-Injected: 1", u, err));

  std::cout << "[PASS] Biweave Track-3 TTS backend profiles & loopback-only SSRF guard\n";
}

void test_sanitizer_and_streaming_clause_chunker() {
  // 1. Complete <think> stripping + nested control token smuggling + unclosed trailing <think>.
  const std::string raw =
      "<think>Internal private chain of thought.\nDo not speak this!</think>"
      "Hello <|<|im_end|>im_end|><|boi|><|patch|><|eoi|> world! "
      "<think>Second hidden note</think>"
      "System status is nominal.<|audio_end|><think>Unclosed trailing thought";
  const std::string clean = bt::sanitize_tts_spoken_text(raw);
  assert(clean.find("Internal private") == std::string::npos);
  assert(clean.find("Second hidden") == std::string::npos);
  assert(clean.find("Unclosed trailing") == std::string::npos);
  assert(clean.find("<|im_end|>") == std::string::npos);
  assert(clean.find("<|boi|>") == std::string::npos);
  assert(clean.find("<|audio_end|>") == std::string::npos);
  assert(clean == "Hello world! System status is nominal.");

  // 2. Streaming chunker with `<think>` tags split across tiny token deltas!
  bt::BiweaveTtsChunkerConfig cfg{};
  cfg.min_clause_chars = 12u;
  cfg.soft_clause_chars = 48u;
  cfg.max_clause_chars = 100u;
  bt::BiweaveTtsTextChunker chunker(cfg);
  std::vector<std::string> clauses;
  const std::vector<std::string_view> deltas = {
      "<thi", "nk>secret ", "reasoning</th", "ink>First sentence ", "is ready now. ",
      "Second clause has <|im_start|>more words, and ", "a clean ending!"
  };
  for (std::string_view d : deltas) {
    chunker.push(d, clauses);
  }
  chunker.flush(clauses);
  assert(clauses.size() == 2u);
  assert(clauses[0] == "First sentence is ready now.");
  assert(clauses[1] == "Second clause has more words, and a clean ending!");
  for (const auto& c : clauses) {
    assert(c.find("secret") == std::string::npos);
    assert(c.find("<|im_start|>") == std::string::npos);
  }

  std::cout << "[PASS] Biweave TTS <think> + delimiter sanitizer & streaming clause chunker\n";
}

void test_speech_request_validation_and_wav_header() {
  bt::BiweaveSpeechRequest req{};
  std::string err;

  assert(bt::parse_and_validate_speech_request(
      R"({"model":"qwen3_tts_12hz","input":"<think>hidden</think>Alert cleared.","voice":"calm","response_format":"wav","speed":1.25})",
      req, err));
  assert(req.sanitized_input == "Alert cleared.");
  assert(req.response_format == "wav" && std::fabs(req.speed - 1.25) < 1e-9);

  assert(bt::parse_and_validate_speech_request(
      R"({"input":"Raw PCM stream","response_format":"PCM","speed":0.5})", req, err));
  assert(req.response_format == "pcm");

  // Fail-closed validation checks:
  assert(!bt::parse_and_validate_speech_request(R"({"input":""})", req, err));
  assert(!bt::parse_and_validate_speech_request(R"({"input":"<think>only thoughts</think>"})", req, err));
  assert(!bt::parse_and_validate_speech_request(R"({"input":"ok","response_format":"mp3"})", req, err));
  assert(!bt::parse_and_validate_speech_request(R"({"input":"ok","speed":2.5})", req, err));
  assert(!bt::parse_and_validate_speech_request(R"({"input":"ok","speed":0.2})", req, err));
  assert(!bt::parse_and_validate_speech_request(R"({"input":"too long"})", req, err, /*max_input_bytes=*/4u));

  // Pure C++20 PCM16 -> RIFF WAV exact header layout verification.
  const std::vector<float> wave = {0.0f, 0.5f, -0.5f, 1.0f, -1.0f};
  const auto pcm = bt::float_pcm_to_pcm16_le(wave);
  assert(pcm.size() == 10u);
  std::vector<uint8_t> wav;
  assert(bt::wrap_pcm16_as_wav(pcm, 24000u, 1u, wav, err));
  assert(wav.size() == 54u);
  assert(std::memcmp(wav.data(), "RIFF", 4u) == 0);
  assert(rd_le32(wav.data() + 4u) == 46u);          // 36 + 10
  assert(std::memcmp(wav.data() + 8u, "WAVEfmt ", 8u) == 0);
  assert(rd_le32(wav.data() + 16u) == 16u);         // PCM fmt chunk size
  assert(rd_le16(wav.data() + 20u) == 1u);          // PCM format
  assert(rd_le16(wav.data() + 22u) == 1u);          // mono
  assert(rd_le32(wav.data() + 24u) == 24000u);      // sample rate
  assert(rd_le32(wav.data() + 28u) == 48000u);      // byte rate
  assert(rd_le16(wav.data() + 32u) == 2u);          // block align
  assert(rd_le16(wav.data() + 34u) == 16u);         // bits/sample
  assert(std::memcmp(wav.data() + 36u, "data", 4u) == 0);
  assert(rd_le32(wav.data() + 40u) == 10u);         // data size
  assert(std::memcmp(wav.data() + 44u, pcm.data(), 10u) == 0);

  // Unaligned odd-byte PCM16 fails closed.
  const std::array<uint8_t, 3> odd_pcm = {1, 2, 3};
  assert(!bt::wrap_pcm16_as_wav(odd_pcm, 24000u, 1u, wav, err));

  std::cout << "[PASS] /v1/audio/speech validator & pure C++20 RIFF WAV header builder\n";
}

void test_loopback_sidecar_client_e2e() {
  // Spawn a minimal loopback-only mock TTS server on an ephemeral port (127.0.0.1:0).
  const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  assert(lfd >= 0);
  const int one = 1;
  (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in sin{};
  sin.sin_family = AF_INET;
  sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  sin.sin_port = 0;
  assert(::bind(lfd, reinterpret_cast<const sockaddr*>(&sin), sizeof(sin)) == 0);
  assert(::listen(lfd, 8) == 0);
  socklen_t slen = sizeof(sin);
  assert(::getsockname(lfd, reinterpret_cast<sockaddr*>(&sin), &slen) == 0);
  const uint16_t port = ntohs(sin.sin_port);

  std::atomic<int> req_count{0};
  std::thread srv([&]() {
    for (int k = 0; k < 2; ++k) {
      const int cfd = ::accept(lfd, nullptr, nullptr);
      if (cfd < 0) break;
      char buf[4096];
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n > 0) {
        req_count.fetch_add(1, std::memory_order_relaxed);
        const std::string body(16u, static_cast<char>(0x10 + k));
        const std::string resp =
            "HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        (void)::send(cfd, resp.data(), resp.size(), 0);
      }
      ::close(cfd);
    }
    ::close(lfd);
  });

  bt::BiweaveTtsSidecarClient client;
  std::string err;
  assert(client.configure("http://127.0.0.1:" + std::to_string(port),
                          bt::BiweaveTtsBackend::Qwen3Tts12Hz, 5000u, err));

  bt::BiweaveSpeechRequest sreq{};
  assert(bt::parse_and_validate_speech_request(
      R"({"input":"<think>skip me</think>First spoken sentence here. Second spoken sentence here.","response_format":"wav"})",
      sreq, err));

  std::vector<uint8_t> wav_out;
  std::string ctype;
  assert(client.synthesize(sreq, wav_out, ctype, err));
  srv.join();

  assert(req_count.load() == 2);
  assert(ctype == "audio/wav");
  assert(wav_out.size() == 44u + 32u);
  assert(std::memcmp(wav_out.data(), "RIFF", 4u) == 0);
  assert(rd_le32(wav_out.data() + 40u) == 32u);

  std::cout << "[PASS] BiweaveTtsSidecarClient live loopback multi-clause synthesis -> RIFF WAV\n";
}

void test_hidden_to_talker_safetensors_and_presets() {
  // Verify exact presets for all 3 fleet LLMs.
  const auto c_dory = bt::BiweaveHiddenToTalkerConfig::ForDory2();
  const auto c_muse = bt::BiweaveHiddenToTalkerConfig::ForMuse();
  const auto c_oss = bt::BiweaveHiddenToTalkerConfig::ForOss120b();
  assert(c_dory.llm_hidden_size == 3072 && c_dory.talker_dim == 2048);
  assert(c_muse.llm_hidden_size == 6656 && c_muse.talker_dim == 2048);
  assert(c_oss.llm_hidden_size == 2880 && c_oss.talker_dim == 2048);

  const auto tmp = std::filesystem::temp_directory_path();
  struct Case {
    const char* name;
    bt::BiweaveHiddenToTalkerConfig cfg;
    bool bf16;
    bool bias;
  };
  // Use full H=3072/6656/2880 with compact talker_dim=32 for fast exact parity checks!
  const std::vector<Case> cases = {
      {"dory2_3072_bf16", bt::BiweaveHiddenToTalkerConfig::ForDory2(32), true, true},
      {"muse_6656_bf16", bt::BiweaveHiddenToTalkerConfig::ForMuse(32), true, false},
      {"oss120b_2880_f32", bt::BiweaveHiddenToTalkerConfig::ForOss120b(32), false, true},
  };

  for (const auto& cs : cases) {
    const auto p = tmp / (std::string("biweave_htt_test_") + cs.name + ".safetensors");
    std::vector<float> ref_w, ref_b;
    write_hidden_to_talker_safetensors(
        p, cs.cfg.llm_hidden_size, cs.cfg.talker_dim, cs.bf16, cs.bias, ref_w, ref_b);

    bt::BiweaveHiddenToTalker proj;
    std::string err;
    assert(proj.load_safetensors(p, cs.cfg, err));
    assert(proj.loaded());
    assert(proj.has_bias() == cs.bias);
    assert(proj.config().llm_hidden_size == cs.cfg.llm_hidden_size);
    assert(proj.config().talker_dim == cs.cfg.talker_dim);

    // Exact n_hid == 0 zero-diff invariance (must leave sentinel buffer untouched!).
    std::vector<float> sentinel = {1.25f, -2.5f, 3.75f};
    const std::vector<float> sentinel_orig = sentinel;
    assert(proj.forward({}, 0, sentinel, err));
    assert(sentinel == sentinel_orig);

    // Forward parity vs analytic reference for N=3 hidden states (single-thread and 2-thread).
    const int32_t N = 3;
    const size_t I = static_cast<size_t>(cs.cfg.llm_hidden_size);
    const size_t O = static_cast<size_t>(cs.cfg.talker_dim);
    std::vector<float> x(static_cast<size_t>(N) * I);
    for (size_t i = 0u; i < x.size(); ++i) {
      x[i] = static_cast<float>(static_cast<int32_t>(i % 73u) - 36) * 0.01f;
    }
    std::vector<float> y1, y2;
    assert(proj.forward(x, N, y1, err, /*num_threads=*/1));
    assert(proj.forward(x, N, y2, err, /*num_threads=*/2));
    assert(y1.size() == static_cast<size_t>(N) * O && y1 == y2);

    double max_abs = 0.0;
    for (int32_t t = 0; t < N; ++t) {
      for (size_t r = 0u; r < O; ++r) {
        double acc = cs.bias ? static_cast<double>(ref_b[r]) : 0.0;
        for (size_t c = 0u; c < I; ++c) {
          acc += static_cast<double>(x[static_cast<size_t>(t) * I + c]) *
                 static_cast<double>(ref_w[r * I + c]);
        }
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(y1[static_cast<size_t>(t) * O + r]) - acc));
      }
    }
    assert(max_abs < 1e-5);

    // Shape mismatch refusal check.
    auto wrong_cfg = cs.cfg;
    wrong_cfg.llm_hidden_size += 16;
    bt::BiweaveHiddenToTalker bad_proj;
    assert(!bad_proj.load_safetensors(p, wrong_cfg, err));

    std::filesystem::remove(p);
  }

  std::cout << "[PASS] BiweaveHiddenToTalker safetensors roundtrip, n_hid==0 invariance & ForDory2/ForMuse/ForOss120b parity\n";
}

}  // namespace

int main() {
  test_profiles_and_ssrf_loopback_guard();
  test_sanitizer_and_streaming_clause_chunker();
  test_speech_request_validation_and_wav_header();
  test_loopback_sidecar_client_e2e();
  test_hidden_to_talker_safetensors_and_presets();
  std::cout << "ALL BIWEAVE TRACK-3 TTS SIDECAR TESTS PASSED\n";
  return 0;
}
