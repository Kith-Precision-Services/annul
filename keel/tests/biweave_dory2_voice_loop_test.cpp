// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 CTest Suite for Frozen-Dory2 Bidirectional Voice Loop:
//   1. RFC 2046 `multipart/form-data` boundary & part parser + HTTP header extractor.
//   2. `/v1/audio/transcriptions` (`multipart/form-data` WAV + JSON base64 + `json|text|verbose_json`)
//      and exact frozen-Dory2 3.91% WER ASR prompt assembly (`<s>Audio: [N]\nTranscript:`).
//   3. Live POSIX TCP HTTP loopback voice-loop server exercising:
//        * POST /v1/audio/transcriptions (multipart WAV -> json, text, verbose_json; JSON base64)
//        * POST /v1/chat/completions with `input_audio` + `modalities: ["text","audio"]` ->
//          live Track-3 `BiweaveTtsSidecarClient` loopback mock -> valid 24 kHz PCM16 RIFF WAV
//          with `<think>...</think>` reasoning stripped and NEVER spoken aloud!
//        * POST /v1/audio/speech standalone synthesis (`wav` and `pcm`)
//        * Zero text regression: plain text `/v1/chat/completions` keeps exact stock prompt
//          (`has_multimodal() == false`, zero audio tokens, no `audio` JSON key)
//        * Fail-closed validation & security: invalid/corrupt WAV (400), oversized WAV (413),
//          SSRF remote HTTP/HTTPS audio & non-loopback TTS URL rejection, `--media-root`
//          O_NOFOLLOW jail + symlink escape refusal, unconfigured audio/TTS 503 refusals.
//   4. Live real-weight AuT (635 MB) + 24.04 MiB 100h Dory2 audio projector verification
//      (runs automatically when local weights are present; skips cleanly on CI runners).

#include "kps/keel/biweave_tts_sidecar.hpp"
#include "kps/keel/dory2_biweave_adapter.hpp"
#include "kps/keel/native_json_wire.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/serve/dory2_biweave_http.hpp"
#include "kps/serve/dory2_voice_http.hpp"
#include "kps/serve/http_edge.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace bt = kps::keel::biweave_tts;
namespace d2 = kps::keel::dory2;
namespace sd2 = kps::serve::dory2;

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

uint32_t rd_le32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8u) |
         (static_cast<uint32_t>(p[2]) << 16u) |
         (static_cast<uint32_t>(p[3]) << 24u);
}

std::vector<uint8_t> make_wav_16khz_mono(size_t num_samples, double freq_hz = 440.0) {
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
  for (size_t i = 0; i < num_samples; ++i) {
    const double t = static_cast<double>(i) / 16000.0;
    const double s = 0.25 * std::sin(2.0 * 3.141592653589793 * freq_hz * t);
    const int16_t v = static_cast<int16_t>(std::llround(s * 32767.0));
    push_le16(wav, static_cast<uint16_t>(v));
  }
  return wav;
}

std::string build_multipart_body(
    std::string_view boundary,
    const std::vector<std::tuple<std::string, std::string, std::string, std::string>>& parts) {
  std::string out;
  for (const auto& [name, filename, ctype, payload] : parts) {
    out += "--";
    out += boundary;
    out += "\r\nContent-Disposition: form-data; name=\"" + name + "\"";
    if (!filename.empty()) out += "; filename=\"" + filename + "\"";
    out += "\r\n";
    if (!ctype.empty()) out += "Content-Type: " + ctype + "\r\n";
    out += "\r\n";
    out += payload;
    out += "\r\n";
  }
  out += "--";
  out += boundary;
  out += "--\r\n";
  return out;
}

kps::keel::TokenizerTable make_minimal_dory2_tokenizer() {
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
  tok.tokens[280] = "<|boi|>";
  tok.tokens[281] = "<|eoi|>";
  tok.tokens[282] = "<|patch|>";
  tok.tokens[283] = "<|boa|>";
  tok.tokens[284] = "<|eoa|>";
  for (uint64_t id = 280; id <= 284; ++id) {
    tok.token_types[id] = static_cast<uint8_t>(kps::keel::TokenType::Control);
  }
  tok.vocab = tok.tokens.size();
  tok.ignore_merges = true;
  tok.ignore_merges_known = true;
  tok.loaded = true;
  kps::keel::finalize_tokenizer_table(&tok);
  assert(tok.encode_ready);
  return tok;
}

bool send_all(int fd, std::string_view data) {
  size_t off = 0u;
  while (off < data.size()) {
    const ssize_t n = ::send(fd, data.data() + off, data.size() - off, 0);
    if (n > 0) off += static_cast<size_t>(n);
    else return false;
  }
  return true;
}

struct HttpClientResp {
  int status = 0;
  std::string content_type;
  std::string body;
};

HttpClientResp http_post_loopback(
    uint16_t port,
    std::string_view target,
    std::string_view content_type,
    std::string_view body) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  assert(fd >= 0);
  sockaddr_in sin{};
  sin.sin_family = AF_INET;
  sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  sin.sin_port = htons(port);
  assert(::connect(fd, reinterpret_cast<const sockaddr*>(&sin), sizeof(sin)) == 0);

  std::ostringstream oss;
  oss << "POST " << target << " HTTP/1.1\r\n"
      << "Host: 127.0.0.1:" << port << "\r\n"
      << "Content-Type: " << content_type << "\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Connection: close\r\n\r\n";
  const std::string hdr = oss.str();
  assert(send_all(fd, hdr));
  if (!body.empty()) assert(send_all(fd, body));

  std::string raw;
  char buf[8192];
  while (true) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n > 0) raw.append(buf, static_cast<size_t>(n));
    else break;
  }
  ::close(fd);

  const size_t sep = raw.find("\r\n\r\n");
  assert(sep != std::string::npos);
  const std::string_view sl = std::string_view(raw).substr(0, raw.find("\r\n"));
  const size_t sp = sl.find(' ');
  assert(sp != std::string_view::npos && sp + 4u <= sl.size());

  HttpClientResp out{};
  out.status = std::atoi(std::string(sl.substr(sp + 1u, 3u)).c_str());
  out.content_type = sd2::extract_http_header_value(raw, "content-type");
  out.body = raw.substr(sep + 4u);
  return out;
}

bool read_http_request_simple(int fd, size_t max_bytes, std::string& raw) {
  raw.clear();
  char buf[8192];
  size_t hdr_end = std::string::npos;
  size_t cl = 0u;
  bool has_cl = false;
  while (true) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n > 0) raw.append(buf, static_cast<size_t>(n));
    else break;
    if (hdr_end == std::string::npos) {
      const size_t pos = raw.find("\r\n\r\n");
      if (pos != std::string::npos) {
        hdr_end = pos + 4u;
        const std::string cl_s = sd2::extract_http_header_value(raw, "content-length");
        if (!cl_s.empty()) {
          cl = static_cast<size_t>(std::strtoull(cl_s.c_str(), nullptr, 10));
          has_cl = true;
        }
      }
    }
    if (hdr_end != std::string::npos) {
      if (raw.size() - hdr_end > max_bytes + 65536u) return false;
      if (!has_cl || raw.size() >= hdr_end + cl) break;
    }
  }
  return !raw.empty();
}

void test_multipart_and_asr_prompt_unit() {
  // 1. Header extraction & RFC 2046 boundary parsing.
  const std::string raw_req =
      "POST /v1/audio/transcriptions HTTP/1.1\r\n"
      "Host: 127.0.0.1:8190\r\n"
      "Content-Type: multipart/form-data; boundary=\"----AnnulBound42\"\r\n"
      "Content-Length: 0\r\n\r\n";
  const std::string ct = sd2::extract_http_header_value(raw_req, "content-type");
  assert(ct == "multipart/form-data; boundary=\"----AnnulBound42\"");

  std::string boundary, err;
  assert(sd2::extract_multipart_boundary(ct, boundary, err));
  assert(boundary == "----AnnulBound42");

  // Reject invalid/oversized boundaries.
  std::string bad_boundary;
  assert(!sd2::extract_multipart_boundary("application/json", bad_boundary, err));
  assert(!sd2::extract_multipart_boundary("multipart/form-data", bad_boundary, err));
  assert(!sd2::extract_multipart_boundary(
      "multipart/form-data; boundary=" + std::string(80u, 'x'), bad_boundary, err));

  // 2. Parse multipart WAV + verify exact 3.91% WER frozen-Dory2 ASR prompt framing!
  const auto wav = make_wav_16khz_mono(16000u);  // 1.0s -> 13 audio tokens @ 12.5 Hz
  const std::string wav_str(reinterpret_cast<const char*>(wav.data()), wav.size());
  const std::string mp_body = build_multipart_body(
      boundary, {
                    {"file", "clip.wav", "audio/wav", wav_str},
                    {"model", "", "", "dory2-4b"},
                    {"response_format", "", "", "json"},
                });

  sd2::Dory2TranscriptionRequest treq{};
  int status = 0;
  sd2::Dory2MultimodalParseOptions mm_opts{false, true, 1024, {}};
  const bool ok_tr = sd2::parse_dory2_transcription_request(ct, mp_body, mm_opts, treq, status, err);
  if (!ok_tr) std::cerr << "parse_dory2_transcription_request failed: status=" << status << " err=" << err << "\n";
  assert(ok_tr);
  assert(status == 200);
  assert(treq.response_format == sd2::TranscriptionResponseFormat::Json);
  assert(treq.multimodal.has_audio() && treq.multimodal.audio_chunks.size() == 1u);
  assert(treq.multimodal.audio_chunks[0].num_audio_tokens == 13);
  assert(std::fabs(treq.duration_sec - 1.0) < 1e-3);

  // Tokenize and verify exact `<s>Audio: [13 audio tokens]\nTranscript:` geometry!
  const auto tok = make_minimal_dory2_tokenizer();
  sd2::Dory2TokenizedMultimodalPrompt tok_mm{};
  assert(sd2::tokenize_dory2_multimodal_prompt(tok, treq.multimodal, tok_mm, err));
  assert(tok_mm.audio_rows.size() == 13u);
  assert(tok_mm.vision_rows.empty());
  assert(tok_mm.token_ids[0] == 1);  // BOS `<s>`
  const auto prefix_ids = kps::keel::tokenize(tok, "<s>Audio: ", false, true);
  const auto suffix_ids = kps::keel::tokenize(tok, "\nTranscript:", false, true);
  assert(tok_mm.token_ids.size() == prefix_ids.size() + 13u + suffix_ids.size());
  for (size_t i = 0; i < 13u; ++i) {
    assert(tok_mm.audio_rows[i] == static_cast<int32_t>(prefix_ids.size() + i));
  }

  // Missing closing boundary fails closed.
  std::vector<sd2::MultipartFormPart> bad_parts;
  assert(!sd2::parse_multipart_form_data(
      "--abc\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\nhi\r\n", "abc", bad_parts, err));

  // Verify `<think>` & delimiter stripping in transcription output cleanup.
  assert(sd2::clean_transcription_output("  <think>hidden</think> The quick brown fox.\nExtra line") ==
         "The quick brown fox.");

  // Verify chat modalities & audio output validation.
  bool want_aud = false;
  assert(sd2::parse_chat_modalities_json(R"(["text","audio"])", want_aud, err) && want_aud);
  assert(sd2::parse_chat_modalities_json(R"(["text"])", want_aud, err) && !want_aud);
  assert(!sd2::parse_chat_modalities_json(R"(["text","video"])", want_aud, err));
  assert(!sd2::parse_chat_modalities_json(R"([])", want_aud, err));

  sd2::Dory2ChatAudioOutputSpec spec{};
  assert(sd2::parse_chat_audio_output_json(R"({"voice":"calm","format":"WAV","speed":1.2})", spec, err));
  assert(spec.voice == "calm" && spec.format == "wav" && std::fabs(spec.speed - 1.2) < 1e-9);
  assert(!sd2::parse_chat_audio_output_json(R"({"format":"mp3"})", spec, err));
  assert(!sd2::parse_chat_audio_output_json(R"({"voice":123})", spec, err));
  assert(!sd2::parse_chat_audio_output_json(R"({"speed":3.0})", spec, err));

  std::cout << "[PASS] RFC 2046 multipart parser, 3.91% WER ASR prompt framing & chat modalities validation\n";
}

void test_http_loopback_voice_loop_e2e_and_security() {
  // 1. Spawn live loopback mock #314 TTS sidecar (127.0.0.1:0) that records every spoken payload.
  const int tts_lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  assert(tts_lfd >= 0);
  const int one = 1;
  (void)::setsockopt(tts_lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in tts_sin{};
  tts_sin.sin_family = AF_INET;
  tts_sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  tts_sin.sin_port = 0;
  assert(::bind(tts_lfd, reinterpret_cast<const sockaddr*>(&tts_sin), sizeof(tts_sin)) == 0);
  assert(::listen(tts_lfd, 16) == 0);
  socklen_t tts_slen = sizeof(tts_sin);
  assert(::getsockname(tts_lfd, reinterpret_cast<sockaddr*>(&tts_sin), &tts_slen) == 0);
  const uint16_t tts_port = ntohs(tts_sin.sin_port);

  std::atomic<bool> stop_tts{false};
  std::mutex tts_mu;
  std::vector<std::string> tts_seen_bodies;
  std::thread tts_srv([&]() {
    while (!stop_tts.load(std::memory_order_acquire)) {
      pollfd pfd{tts_lfd, POLLIN, 0};
      if (::poll(&pfd, 1, 25) <= 0 || !(pfd.revents & POLLIN)) continue;
      const int cfd = ::accept(tts_lfd, nullptr, nullptr);
      if (cfd < 0) continue;
      std::string raw;
      if (read_http_request_simple(cfd, 1ull << 20, raw)) {
        const size_t sep = raw.find("\r\n\r\n");
        if (sep != std::string::npos) {
          std::lock_guard<std::mutex> lk(tts_mu);
          tts_seen_bodies.push_back(raw.substr(sep + 4u));
        }
        // Return 2400 samples (100 ms @ 24 kHz) of PCM16 audio.
        std::vector<float> tone(2400u, 0.1f);
        const auto pcm = bt::float_pcm_to_pcm16_le(tone);
        const std::string body(reinterpret_cast<const char*>(pcm.data()), pcm.size());
        const std::string resp =
            "HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        (void)send_all(cfd, resp);
      }
      ::close(cfd);
    }
    ::close(tts_lfd);
  });

  // Verify SSRF guard on BiweaveTtsSidecarClient rejects non-loopback targets fail-closed!
  bt::BiweaveTtsSidecarClient tts_client;
  std::string err;
  assert(!tts_client.configure("http://example.com:8200", bt::BiweaveTtsBackend::Qwen3Tts12Hz, 5000u, err));
  assert(!tts_client.configure("http://169.254.169.254/latest", bt::BiweaveTtsBackend::Qwen3Tts12Hz, 5000u, err));
  assert(!tts_client.configure("https://127.0.0.1:" + std::to_string(tts_port), bt::BiweaveTtsBackend::Qwen3Tts12Hz, 5000u, err));
  assert(tts_client.configure("http://127.0.0.1:" + std::to_string(tts_port), bt::BiweaveTtsBackend::Qwen3Tts12Hz, 5000u, err));

  // Prepare temporary `--media-root` jail + outside file + symlink escape for security tests.
  const auto wav_1s = make_wav_16khz_mono(16000u);
  const auto tmp_root = std::filesystem::canonical(std::filesystem::temp_directory_path());
  const auto jail_dir = tmp_root / "annul_dory2_voice_loop_jail";
  const auto outside_wav = tmp_root / "annul_dory2_voice_loop_outside.wav";
  std::error_code ec;
  std::filesystem::remove_all(jail_dir, ec);
  std::filesystem::create_directories(jail_dir);
  const auto inside_wav = jail_dir / "voice_ok.wav";
  const auto symlink_wav = jail_dir / "escape_link.wav";
  {
    std::ofstream f1(inside_wav, std::ios::binary | std::ios::trunc);
    f1.write(reinterpret_cast<const char*>(wav_1s.data()), static_cast<std::streamsize>(wav_1s.size()));
    std::ofstream f2(outside_wav, std::ios::binary | std::ios::trunc);
    f2.write(reinterpret_cast<const char*>(wav_1s.data()), static_cast<std::streamsize>(wav_1s.size()));
  }
  std::filesystem::create_symlink(outside_wav, symlink_wav, ec);
  const std::string jail_str = std::filesystem::canonical(jail_dir).string();

  // 2. Spawn live loopback Dory2 Voice-Loop HTTP server (127.0.0.1:0) exercising exact HTTP edge +
  //    `dory2_voice_http.hpp` + `dory2_biweave_http.hpp` + `BiweaveTtsSidecarClient`.
  const int app_lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  assert(app_lfd >= 0);
  (void)::setsockopt(app_lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in app_sin{};
  app_sin.sin_family = AF_INET;
  app_sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  app_sin.sin_port = 0;
  assert(::bind(app_lfd, reinterpret_cast<const sockaddr*>(&app_sin), sizeof(app_sin)) == 0);
  assert(::listen(app_lfd, 16) == 0);
  socklen_t app_slen = sizeof(app_sin);
  assert(::getsockname(app_lfd, reinterpret_cast<sockaddr*>(&app_sin), &app_slen) == 0);
  const uint16_t app_port = ntohs(app_sin.sin_port);

  const auto tok = make_minimal_dory2_tokenizer();
  std::atomic<bool> stop_app{false};
  std::atomic<bool> audio_enabled{true};
  std::atomic<bool> tts_enabled{true};
  std::atomic<size_t> max_audio_limit{128u * 1024u};  // 128 KiB cap for fast 413 testing
  std::atomic<size_t> last_chat_audio_rows{0u};
  std::atomic<bool> last_chat_was_multimodal{false};
  std::mutex state_mu;
  std::string last_text_only_prompt;

  std::thread app_srv([&]() {
    while (!stop_app.load(std::memory_order_acquire)) {
      pollfd pfd{app_lfd, POLLIN, 0};
      if (::poll(&pfd, 1, 25) <= 0 || !(pfd.revents & POLLIN)) continue;
      const int cfd = ::accept(app_lfd, nullptr, nullptr);
      if (cfd < 0) continue;
      std::string raw;
      if (read_http_request_simple(cfd, 4ull << 20, raw)) {
        const auto req = kps::serve::parse_http_request(raw, 4ull << 20);
        kps::serve::HttpRouteResponse resp{404, "{\"error\":{\"message\":\"unknown route\"}}", "application/json"};
        if (!req.ok) {
          resp = {req.refusal_status,
                  "{\"error\":{\"message\":\"" + sd2::voice_json_escape(req.refusal) + "\"}}",
                  "application/json"};
        } else if (req.method == "POST" && req.target == "/v1/audio/transcriptions") {
          const std::string ct = sd2::extract_http_header_value(raw, "content-type");
          sd2::Dory2TranscriptionRequest treq{};
          int pstatus = 400;
          std::string perr;
          sd2::Dory2MultimodalParseOptions mmo{false, audio_enabled.load(), 1024, jail_str};
          if (!sd2::parse_dory2_transcription_request(
                  ct, req.body_view(), mmo, treq, pstatus, perr, max_audio_limit.load())) {
            resp = {pstatus, "{\"error\":{\"message\":\"" + sd2::voice_json_escape(perr) + "\"}}",
                    "application/json"};
          } else {
            sd2::Dory2TokenizedMultimodalPrompt tmm{};
            if (!sd2::tokenize_dory2_multimodal_prompt(tok, treq.multimodal, tmm, perr)) {
              resp = {400, "{\"error\":{\"message\":\"" + sd2::voice_json_escape(perr) + "\"}}",
                      "application/json"};
            } else {
              // Simulate frozen-Dory2 generation including a <think> block + trailing newline.
              const std::string raw_gen =
                  "<think>internal audio decode scratch</think> Hello from frozen Dory2 voice loop (" +
                  std::to_string(tmm.audio_rows.size()) + " tokens).\nignored trailing line";
              const std::string clean = sd2::clean_transcription_output(raw_gen);
              std::string rbody, rct;
              sd2::format_transcription_response(
                  clean, treq.response_format, treq.duration_sec, treq.language, rbody, rct);
              resp = {200, std::move(rbody), std::move(rct)};
            }
          }
        } else if (req.method == "POST" && req.target == "/v1/audio/speech") {
          if (!tts_enabled.load()) {
            resp = {503, "{\"error\":{\"message\":\"TTS sidecar disabled\"}}", "application/json"};
          } else {
            bt::BiweaveSpeechRequest sreq{};
            std::string serr;
            if (!bt::parse_and_validate_speech_request(req.body_view(), sreq, serr)) {
              resp = {400, "{\"error\":{\"message\":\"" + sd2::voice_json_escape(serr) + "\"}}",
                      "application/json"};
            } else {
              std::vector<uint8_t> bytes;
              std::string ctype;
              if (!tts_client.synthesize(sreq, bytes, ctype, serr)) {
                resp = {502, "{\"error\":{\"message\":\"" + sd2::voice_json_escape(serr) + "\"}}",
                        "application/json"};
              } else {
                resp = {200, std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size()),
                        std::move(ctype)};
              }
            }
          }
        } else if (req.method == "POST" && req.target == "/v1/chat/completions") {
          try {
            const auto obj = kps::keel::native_json_wire::object(req.body_view());
            sd2::Dory2ChatAudioOutputSpec aout{};
            std::string perr;
            bool ok = true;
            if (auto mit = obj.find("modalities"); mit != obj.end() && sd2::detail::trim_ws(mit->second) != "null") {
              ok = sd2::parse_chat_modalities_json(mit->second, aout.want_audio, perr);
            }
            if (ok) {
              if (auto ait = obj.find("audio"); ait != obj.end() && sd2::detail::trim_ws(ait->second) != "null") {
                ok = sd2::parse_chat_audio_output_json(ait->second, aout, perr);
              }
            }
            if (!ok) {
              resp = {400, "{\"error\":{\"message\":\"" + sd2::voice_json_escape(perr) + "\"}}",
                      "application/json"};
            } else if (aout.want_audio && !tts_enabled.load()) {
              resp = {503,
                      "{\"error\":{\"message\":\"modalities includes \\\"audio\\\" but Biweave TTS sidecar is not configured\"}}",
                      "application/json"};
            } else {
              auto msgit = obj.find("messages");
              if (msgit == obj.end()) {
                resp = {400, "{\"error\":{\"message\":\"messages required\"}}", "application/json"};
              } else {
                std::string text_prompt;
                sd2::Dory2MultimodalRequest mm{};
                sd2::Dory2MultimodalParseOptions mmo{false, audio_enabled.load(), 1024, jail_str};
                if (!sd2::parse_dory2_chat_messages_json(
                        msgit->second, false, mmo, text_prompt, mm, perr)) {
                  resp = {400, "{\"error\":{\"message\":\"" + sd2::voice_json_escape(perr) + "\"}}",
                          "application/json"};
                } else {
                  last_chat_was_multimodal.store(mm.has_multimodal());
                  if (mm.has_multimodal()) {
                    sd2::Dory2TokenizedMultimodalPrompt tmm{};
                    assert(sd2::tokenize_dory2_multimodal_prompt(tok, mm, tmm, perr));
                    last_chat_audio_rows.store(tmm.audio_rows.size());
                  } else {
                    last_chat_audio_rows.store(0u);
                    std::lock_guard<std::mutex> lk(state_mu);
                    last_text_only_prompt = text_prompt;
                  }
                  const std::string reply_text = mm.has_audio()
                      ? "<think>private reasoning never spoken</think>Acknowledged your voice message."
                      : "Plain text reply preserved.";
                  std::string aud_frag;
                  int tts_st = 200;
                  if (aout.want_audio) {
                    if (!sd2::synthesize_chat_audio_json_field(
                            tts_client, aout, reply_text, aud_frag, tts_st, perr)) {
                      resp = {tts_st, "{\"error\":{\"message\":\"" + sd2::voice_json_escape(perr) + "\"}}",
                              "application/json"};
                    }
                  }
                  if (tts_st == 200) {
                    const std::string body_json =
                        "{\"id\":\"dory2-chat\",\"object\":\"chat.completion\",\"model\":\"dory2-4b\","
                        "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
                        sd2::voice_json_escape(reply_text) + "\"" + aud_frag +
                        "},\"finish_reason\":\"stop\"}]}";
                    resp = {200, body_json, "application/json"};
                  }
                }
              }
            }
          } catch (const std::exception& ex) {
            resp = {400, "{\"error\":{\"message\":\"" + sd2::voice_json_escape(ex.what()) + "\"}}",
                    "application/json"};
          }
        }
        const std::string wire = kps::serve::format_http_response(
            resp.status, resp.body, resp.content_type, {}, false);
        (void)send_all(cfd, wire);
      }
      ::close(cfd);
    }
    ::close(app_lfd);
  });

  // ---- Case A: POST /v1/audio/transcriptions (multipart WAV -> json, text, verbose_json) ----
  const std::string wav_1s_str(reinterpret_cast<const char*>(wav_1s.data()), wav_1s.size());
  {
    const std::string bnd = "----BiweaveVoiceLoopBoundary1";
    const std::string mp_json = build_multipart_body(
        bnd, {{"file", "hello.wav", "audio/wav", wav_1s_str}, {"response_format", "", "", "json"}});
    const auto r = http_post_loopback(
        app_port, "/v1/audio/transcriptions", "multipart/form-data; boundary=" + bnd, mp_json);
    assert(r.status == 200);
    assert(r.content_type.find("application/json") != std::string::npos);
    const auto obj = kps::keel::native_json_wire::object(r.body);
    const std::string txt = kps::keel::native_json_wire::string(obj.at("text"));
    assert(txt == "Hello from frozen Dory2 voice loop (13 tokens).");
    assert(txt.find("<think>") == std::string::npos);
  }
  {
    const std::string bnd = "----BiweaveVoiceLoopBoundary2";
    const std::string mp_txt = build_multipart_body(
        bnd, {{"file", "hello.wav", "audio/wav", wav_1s_str}, {"response_format", "", "", "text"}});
    const auto r = http_post_loopback(
        app_port, "/v1/audio/transcriptions", "multipart/form-data; boundary=" + bnd, mp_txt);
    assert(r.status == 200);
    assert(r.content_type.find("text/plain") != std::string::npos);
    assert(r.body == "Hello from frozen Dory2 voice loop (13 tokens).");
  }
  {
    const std::string bnd = "----BiweaveVoiceLoopBoundary3";
    const std::string mp_vj = build_multipart_body(
        bnd, {{"file", "hello.wav", "audio/wav", wav_1s_str},
              {"language", "", "", "en"},
              {"response_format", "", "", "verbose_json"}});
    const auto r = http_post_loopback(
        app_port, "/v1/audio/transcriptions", "multipart/form-data; boundary=" + bnd, mp_vj);
    assert(r.status == 200);
    const auto obj = kps::keel::native_json_wire::object(r.body);
    assert(kps::keel::native_json_wire::string(obj.at("task")) == "transcribe");
    assert(kps::keel::native_json_wire::string(obj.at("language")) == "en");
    assert(std::fabs(kps::keel::native_json_wire::number(obj.at("duration"), "duration") - 1.0) < 1e-2);
  }

  // ---- Case B: POST /v1/audio/transcriptions (JSON base64 WAV + jailed file_path) ----
  const std::string wav_b64 = sd2::encode_base64_bytes(wav_1s);
  {
    const std::string jbody =
        R"({"file":")" + wav_b64 + R"(","format":"wav","prompt":"glossary","language":"en"})";
    const auto r = http_post_loopback(app_port, "/v1/audio/transcriptions", "application/json", jbody);
    assert(r.status == 200);
    const auto obj = kps::keel::native_json_wire::object(r.body);
    assert(kps::keel::native_json_wire::string(obj.at("text")) ==
           "Hello from frozen Dory2 voice loop (13 tokens).");
  }
  {
    const std::string ok_file = R"({"file_path":")" + inside_wav.string() + R"("})";
    const auto r = http_post_loopback(app_port, "/v1/audio/transcriptions", "application/json", ok_file);
    assert(r.status == 200);
  }

  // ---- Case C: Full-Duplex POST /v1/chat/completions (`input_audio` -> text + `#314` WAV out) ----
  {
    const std::string chat_body =
        R"({"model":"dory2-4b","modalities":["text","audio"],)"
        R"("audio":{"voice":"calm","format":"wav","speed":1.05},)"
        R"("messages":[{"role":"user","content":[)"
        R"({"type":"text","text":"Reply by voice."},)"
        R"({"type":"input_audio","input_audio":{"data":")" + wav_b64 + R"(","format":"wav"}})"
        R"(]}]})";
    const auto r = http_post_loopback(app_port, "/v1/chat/completions", "application/json", chat_body);
    assert(r.status == 200);
    assert(last_chat_was_multimodal.load() && last_chat_audio_rows.load() == 13u);

    const auto root = kps::keel::native_json_wire::object(r.body);
    const auto choices = kps::keel::native_json_wire::array(root.at("choices"));
    assert(choices.size() == 1u);
    const auto msg = kps::keel::native_json_wire::object(
        kps::keel::native_json_wire::object(choices[0]).at("message"));
    const auto aud = kps::keel::native_json_wire::object(msg.at("audio"));
    assert(kps::keel::native_json_wire::string(aud.at("format")) == "wav");
    assert(kps::keel::native_json_wire::string(aud.at("transcript")) ==
           "Acknowledged your voice message.");

    const std::string out_b64 = kps::keel::native_json_wire::string(aud.at("data"));
    std::vector<uint8_t> out_wav;
    std::string out_mime;
    kps::keel::gemma4::IngestStatus dec_st;
    assert(kps::keel::gemma4::decode_ingest_data_uri_or_base64(
        out_b64, out_mime, out_wav, dec_st, 4ull << 20));
    assert(out_wav.size() == 44u + 2400u * 2u);
    assert(std::memcmp(out_wav.data(), "RIFF", 4u) == 0);
    assert(std::memcmp(out_wav.data() + 8u, "WAVE", 4u) == 0);
    assert(rd_le32(out_wav.data() + 24u) == 24000u);

    // Verify `<think>` content was NEVER sent to the TTS sidecar!
    std::lock_guard<std::mutex> lk(tts_mu);
    assert(!tts_seen_bodies.empty());
    assert(tts_seen_bodies.back().find("private reasoning") == std::string::npos);
    assert(tts_seen_bodies.back().find("Acknowledged your voice message.") != std::string::npos);
  }

  // ---- Case D: Standalone POST /v1/audio/speech ----
  {
    const auto r = http_post_loopback(
        app_port, "/v1/audio/speech", "application/json",
        R"({"input":"<think>skip</think>Voice loop online.","voice":"default","response_format":"wav"})");
    assert(r.status == 200);
    assert(r.content_type == "audio/wav");
    assert(r.body.size() == 44u + 2400u * 2u);
    assert(r.body.substr(0, 4) == "RIFF");
  }

  // ---- Case E: Zero Text Regression (no audio attached, no audio modality) ----
  {
    const auto r = http_post_loopback(
        app_port, "/v1/chat/completions", "application/json",
        R"({"model":"dory2-4b","messages":[{"role":"user","content":"Pure text check."}]})");
    assert(r.status == 200);
    assert(!last_chat_was_multimodal.load() && last_chat_audio_rows.load() == 0u);
    {
      std::lock_guard<std::mutex> lk(state_mu);
      assert(last_text_only_prompt ==
             "<|im_start|>user\nPure text check.<|im_end|>\n<|im_start|>assistant\n<think></think>");
    }
    const auto root = kps::keel::native_json_wire::object(r.body);
    const auto choices = kps::keel::native_json_wire::array(root.at("choices"));
    const auto msg = kps::keel::native_json_wire::object(
        kps::keel::native_json_wire::object(choices[0]).at("message"));
    assert(msg.find("audio") == msg.end());
    assert(kps::keel::native_json_wire::string(msg.at("content")) == "Plain text reply preserved.");
  }

  // ---- Case F: Failure & Security Validation Paths ----
  // F1: Corrupt / invalid WAV -> HTTP 400
  {
    const std::string bnd = "----BadWav";
    const std::string mp = build_multipart_body(
        bnd, {{"file", "corrupt.wav", "audio/wav", "NOT_A_VALID_RIFF_WAV_PAYLOAD"}});
    const auto r = http_post_loopback(
        app_port, "/v1/audio/transcriptions", "multipart/form-data; boundary=" + bnd, mp);
    assert(r.status == 400);
  }
  // F2: Oversized WAV exceeding max_audio_bytes -> HTTP 413
  {
    const auto big_wav = make_wav_16khz_mono(80000u);  // 160 KB > 128 KiB test limit
    const std::string big_str(reinterpret_cast<const char*>(big_wav.data()), big_wav.size());
    const std::string bnd = "----BigWav";
    const std::string mp = build_multipart_body(bnd, {{"file", "big.wav", "audio/wav", big_str}});
    const auto r = http_post_loopback(
        app_port, "/v1/audio/transcriptions", "multipart/form-data; boundary=" + bnd, mp);
    assert(r.status == 413);
  }
  // F3: SSRF remote URLs rejected fail-closed in BOTH /v1/audio/transcriptions & /v1/chat/completions
  {
    const auto r1 = http_post_loopback(
        app_port, "/v1/audio/transcriptions", "application/json",
        R"({"file":"http://169.254.169.254/latest/meta-data"})");
    assert(r1.status == 400);
    const auto r2 = http_post_loopback(
        app_port, "/v1/audio/transcriptions", "application/json",
        R"({"file":"https://example.com/audio.wav"})");
    assert(r2.status == 400);
    const auto r3 = http_post_loopback(
        app_port, "/v1/chat/completions", "application/json",
        R"({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"url":"https://example.com/a.wav"}}]}]})");
    assert(r3.status == 400);
  }
  // F4: Symlink escape & outside-jail file_path rejected fail-closed!
  {
    const auto r_out = http_post_loopback(
        app_port, "/v1/audio/transcriptions", "application/json",
        R"({"file_path":")" + outside_wav.string() + R"("})");
    assert(r_out.status == 400);
    const auto r_sym = http_post_loopback(
        app_port, "/v1/audio/transcriptions", "application/json",
        R"({"file_path":")" + symlink_wav.string() + R"("})");
    assert(r_sym.status == 400);
  }
  // F5: Unknown response_format & unknown modalities -> HTTP 400
  {
    const auto r1 = http_post_loopback(
        app_port, "/v1/audio/transcriptions", "application/json",
        R"({"file":")" + wav_b64 + R"(","format":"wav","response_format":"srt"})");
    assert(r1.status == 400);
    const auto r2 = http_post_loopback(
        app_port, "/v1/chat/completions", "application/json",
        R"({"modalities":["text","hologram"],"messages":[{"role":"user","content":"hi"}]})");
    assert(r2.status == 400);
  }
  // F6: Unconfigured audio model -> HTTP 503; unconfigured TTS with audio modality -> HTTP 503
  {
    audio_enabled.store(false);
    const auto r_no_aud = http_post_loopback(
        app_port, "/v1/audio/transcriptions", "application/json",
        R"({"file":")" + wav_b64 + R"(","format":"wav"})");
    assert(r_no_aud.status == 503);
    audio_enabled.store(true);

    tts_enabled.store(false);
    const auto r_no_tts = http_post_loopback(
        app_port, "/v1/chat/completions", "application/json",
        R"({"modalities":["text","audio"],"messages":[{"role":"user","content":"speak"}]})");
    assert(r_no_tts.status == 503);
    tts_enabled.store(true);
  }

  stop_app.store(true, std::memory_order_release);
  app_srv.join();
  stop_tts.store(true, std::memory_order_release);
  tts_srv.join();
  std::filesystem::remove_all(jail_dir, ec);
  std::filesystem::remove(outside_wav, ec);

  std::cout << "[PASS] Live HTTP loopback bidirectional voice loop (/v1/audio/transcriptions, "
            << "/v1/chat/completions input_audio+TTS, /v1/audio/speech, zero text regression, "
            << "SSRF/jail/413/400/503 guards)\n";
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

void test_real_weights_aut_plus_100h_dory2_projector() {
  const auto aud_trunk = find_local_weight_file(
      "BIWEAVE_QWEN3_AUDIO_TRUNK_PATH",
      "biweave/weights/qwen3-audio/biweave_qwen3_audio_trunk.safetensors");
  const auto aud_proj = find_local_weight_file(
      "BIWEAVE_DORY2_AUDIO_PROJ_PATH",
      "biweave/weights/dory2-proj/biweave_dory2_audio_proj_100h.safetensors");
  if (aud_trunk.empty() || aud_proj.empty()) {
    std::cout << "[SKIP] Real-weight 12.5 Hz AuT + 24.04 MiB Dory2 100h audio_proj check (weights not present)\n";
    return;
  }

  const auto t_load0 = std::chrono::steady_clock::now();
  d2::Dory2BiweaveMultimodal mm;
  std::string err;
  assert(mm.load_biweave_audio_model(aud_trunk, aud_proj, 3072, err));
  const double load_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_load0)
                             .count();
  assert(mm.has_audio() && mm.audio_gamma_rms() >= 0.005f && mm.audio_gamma_rms() <= 0.150f);

  // Build multipart WAV upload -> parse via /v1/audio/transcriptions -> real AuT + real 100h proj!
  const auto wav_1s = make_wav_16khz_mono(16000u, 330.0);
  const std::string wav_str(reinterpret_cast<const char*>(wav_1s.data()), wav_1s.size());
  const std::string bnd = "----RealWeightWav";
  const std::string mp = build_multipart_body(bnd, {{"file", "sample.wav", "audio/wav", wav_str}});

  sd2::Dory2TranscriptionRequest treq{};
  int st = 0;
  sd2::Dory2MultimodalParseOptions mmo{false, true, 1024, {}};
  assert(sd2::parse_dory2_transcription_request(
      "multipart/form-data; boundary=" + bnd, mp, mmo, treq, st, err));

  const auto tok = make_minimal_dory2_tokenizer();
  sd2::Dory2TokenizedMultimodalPrompt tok_mm{};
  assert(sd2::tokenize_dory2_multimodal_prompt(tok, treq.multimodal, tok_mm, err));
  assert(tok_mm.audio_rows.size() == 13u);

  std::vector<std::vector<float>> pcm_chunks;
  for (const auto& c : treq.multimodal.audio_chunks) pcm_chunks.push_back(c.mono_f32);
  std::vector<float> aud_embeds;
  std::vector<int32_t> chunk_toks;
  double encode_ms = 0.0;
  assert(mm.encode_biweave_audio_chunks(pcm_chunks, aud_embeds, &chunk_toks, encode_ms, err));
  assert(chunk_toks.size() == 1u && chunk_toks[0] == 13);
  assert(aud_embeds.size() == 13u * 3072u);

  double rms_sum = 0.0;
  for (int32_t r = 0; r < 13; ++r) {
    double ss = 0.0;
    for (int32_t c = 0; c < 3072; ++c) {
      const float v = aud_embeds[static_cast<size_t>(r) * 3072u + static_cast<size_t>(c)];
      assert(std::isfinite(v));
      ss += static_cast<double>(v) * static_cast<double>(v);
    }
    rms_sum += std::sqrt(ss / 3072.0);
  }
  const double mean_rms = rms_sum / 13.0;
  assert(mean_rms >= 0.005 && mean_rms <= 0.150);

  // Disjoint scatter into exact `<s>Audio: [13]\nTranscript:` sequence with untouched text rows.
  const int32_t T = static_cast<int32_t>(tok_mm.token_ids.size());
  std::vector<float> seq_orig(static_cast<size_t>(T) * 3072u, 0.0125f);
  std::vector<float> seq = seq_orig;
  assert(mm.set_pending_multimodal_scatter({}, {}, aud_embeds, tok_mm.audio_rows, 3072, err));
  assert(mm.scatter_into_sequence(seq, T, 3072, err));
  assert(!mm.has_pending_scatter());
  assert(std::memcmp(seq.data(), seq_orig.data(), 3072u * sizeof(float)) == 0);
  assert(std::memcmp(
             seq.data() + static_cast<size_t>(tok_mm.audio_rows[0]) * 3072u,
             aud_embeds.data(), 3072u * sizeof(float)) == 0);

  std::cout << "[LIVE PASS] Real 635 MB Qwen3-ASR 12.5 Hz AuT + 24.04 MiB Dory2 100h projector "
            << "(gamma_rms=" << mm.audio_gamma_rms() << ", load_ms=" << load_ms
            << ", encode_1s_ms=" << encode_ms << ", out_rms=" << mean_rms << ")\n";
}

}  // namespace

int main() {
  test_multipart_and_asr_prompt_unit();
  test_http_loopback_voice_loop_e2e_and_security();
  test_real_weights_aut_plus_100h_dory2_projector();
  std::cout << "ALL BIWEAVE DORY2 VOICE LOOP TESTS PASSED\n";
  return 0;
}
