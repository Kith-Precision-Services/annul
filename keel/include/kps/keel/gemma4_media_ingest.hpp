// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Multimodal Media Ingest Wrapper for Gemma 4:
//   - Unified MediaBundle & fail-closed IngestLimits (Image, Audio, Video+Audio, PDF)
//   - Strict path validation (rejects symlinks, "..", non-regular files, TOCTOU O_NOFOLLOW)
//   - Zero-shell-injection subprocess runner (posix_spawn + pipe, argv-only, timeout + output cap)
//   - Optional external CLI tool discovery (ffmpeg, ffprobe, pdftoppm, pdftotext, mutool, sips)
//     with zero copyleft static/dynamic library linking
//   - Image ingest: native pure-C++ PNG/RGB24/RGBF32 + JPEG/WebP/BMP/GIF decode to RGB8
//   - Audio ingest: native pure-C++ WAV/PCM_F32 + MP3/OGG/M4A/FLAC decode to 16 kHz mono f32
//   - Video + Synced Audio ingest: bounded sampled RGB frames (timestamps + per-frame SHA-256)
//     interleaved with aligned 16 kHz mono PCM audio chunks (per-chunk SHA-256) for
//     MmPrefixCache & MediaEmbeddingLruCache sliding-window dedup
//   - PDF ingest: bounded multi-page rendering to RGB8 + optional per-page text extraction
//   - Interleaved Prompt & Token-Budget Planner with dynamic visual soft-token downshifting
//     (280 -> 140 -> 70) and explicit telemetry
//   - HTTP JSON ingest helper (`ingest_http_media_json`) for multimodal server wiring

#pragma once

#include "kps/keel/gemma4_loader.hpp"
#include "kps/keel/gemma4_mm_cache.hpp"
#include "kps/keel/gemma4_preproc.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <poll.h>
#include <signal.h>
#include <span>
#include <spawn.h>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <crt_externs.h>
#else
extern char** environ;
#endif

namespace kps::keel::gemma4 {

// ---------------------------------------------------------------------------
// 1. Constants, Structured Error Codes & Fail-Closed IngestLimits
// ---------------------------------------------------------------------------

inline constexpr std::array<uint32_t, 5> kGemma4VisualSoftTokenTiers = {
    70u, 140u, 280u, 560u, 1120u};

[[nodiscard]] inline constexpr bool is_valid_visual_soft_tokens(uint32_t n) noexcept {
  for (uint32_t tier : kGemma4VisualSoftTokenTiers) {
    if (tier == n) return true;
  }
  return false;
}

enum class IngestErrorCode : uint8_t {
  Ok = 0,
  InvalidInput = 1,
  InvalidPath = 2,
  BoundsExceeded = 3,
  UnsupportedCodec = 4,
  ToolUnavailable = 5,
  SubprocessFailed = 6,
  SubprocessTimeout = 7,
  CorruptPayload = 8,
  TokenBudgetExceeded = 9,
};

[[nodiscard]] inline const char* ingest_error_code_name(IngestErrorCode code) noexcept {
  switch (code) {
    case IngestErrorCode::Ok: return "ok";
    case IngestErrorCode::InvalidInput: return "invalid_input";
    case IngestErrorCode::InvalidPath: return "invalid_path";
    case IngestErrorCode::BoundsExceeded: return "bounds_exceeded";
    case IngestErrorCode::UnsupportedCodec: return "unsupported_codec";
    case IngestErrorCode::ToolUnavailable: return "tool_unavailable";
    case IngestErrorCode::SubprocessFailed: return "subprocess_failed";
    case IngestErrorCode::SubprocessTimeout: return "subprocess_timeout";
    case IngestErrorCode::CorruptPayload: return "corrupt_payload";
    case IngestErrorCode::TokenBudgetExceeded: return "token_budget_exceeded";
  }
  return "unknown";
}

struct IngestStatus {
  IngestErrorCode code{IngestErrorCode::Ok};
  int http_status{200};
  std::string message;

  [[nodiscard]] bool ok() const noexcept { return code == IngestErrorCode::Ok; }

  [[nodiscard]] static IngestStatus OkStatus() { return {IngestErrorCode::Ok, 200, {}}; }

  [[nodiscard]] static IngestStatus Error(IngestErrorCode c, std::string msg, int http = -1) {
    int st = http;
    if (st < 0) {
      switch (c) {
        case IngestErrorCode::Ok: st = 200; break;
        case IngestErrorCode::ToolUnavailable: st = 501; break;
        case IngestErrorCode::SubprocessTimeout: st = 504; break;
        case IngestErrorCode::SubprocessFailed: st = 422; break;
        default: st = 400; break;
      }
    }
    return {c, st, std::move(msg)};
  }
};

struct IngestLimits {
  static constexpr size_t kHardMaxBytes = kMaxHttpMediaBytes;  // 32 MiB
  static constexpr uint32_t kHardMaxVideoFrames = 32u;
  static constexpr uint32_t kHardMaxPdfPages = 32u;
  static constexpr double kMinFps = 0.25;
  static constexpr double kMaxFps = 4.0;
  static constexpr double kHardMaxAudioSeconds = 60.0;
  static constexpr double kMaxSingleAudioChunkSeconds = 15.0;  // <= 1500 mel frames @ 16 kHz
  static constexpr uint32_t kMinPdfDpi = 72u;
  static constexpr uint32_t kMaxPdfDpi = 300u;
  static constexpr uint32_t kMinTimeoutMs = 100u;
  static constexpr uint32_t kHardMaxTimeoutMs = 120000u;

  size_t max_bytes{kMaxHttpMediaBytes};          // default 32 MiB
  uint32_t max_video_frames{16u};                // default 16, hard cap 32
  double default_fps{1.0};                       // range 0.25..4.0
  uint32_t frame_soft_tokens{70u};               // 70 | 140 | 280 (16 * 70 = 1120)
  uint32_t image_soft_tokens{kVisionDefaultOutputLength};  // 280 default
  double max_audio_seconds{60.0};                // hard cap 60.0s
  uint32_t max_pdf_pages{16u};                   // default 16, hard cap 32
  uint32_t pdf_render_dpi{144u};                 // range 72..300
  uint32_t timeout_ms{15000u};                   // default 15s
  uint32_t max_video_frame_edge{1024u};          // downscale ceiling for huge videos
  bool extract_video_audio{true};
  bool extract_pdf_text{true};

  [[nodiscard]] bool validate(IngestStatus& status) const {
    if (max_bytes == 0u || max_bytes > kHardMaxBytes) {
      status = IngestStatus::Error(
          IngestErrorCode::BoundsExceeded,
          "IngestLimits.max_bytes out of range (1.." + std::to_string(kHardMaxBytes) + ")");
      return false;
    }
    if (max_video_frames == 0u || max_video_frames > kHardMaxVideoFrames) {
      status = IngestStatus::Error(
          IngestErrorCode::BoundsExceeded,
          "IngestLimits.max_video_frames out of range (1.." +
              std::to_string(kHardMaxVideoFrames) + ")");
      return false;
    }
    if (!std::isfinite(default_fps) || default_fps < kMinFps || default_fps > kMaxFps) {
      status = IngestStatus::Error(
          IngestErrorCode::BoundsExceeded,
          "IngestLimits.default_fps out of range (0.25..4.0)");
      return false;
    }
    if (!is_valid_visual_soft_tokens(frame_soft_tokens)) {
      status = IngestStatus::Error(
          IngestErrorCode::InvalidInput,
          "IngestLimits.frame_soft_tokens must be one of {70, 140, 280, 560, 1120}");
      return false;
    }
    if (!is_valid_visual_soft_tokens(image_soft_tokens)) {
      status = IngestStatus::Error(
          IngestErrorCode::InvalidInput,
          "IngestLimits.image_soft_tokens must be one of {70, 140, 280, 560, 1120}");
      return false;
    }
    if (!std::isfinite(max_audio_seconds) || max_audio_seconds <= 0.0 ||
        max_audio_seconds > kHardMaxAudioSeconds) {
      status = IngestStatus::Error(
          IngestErrorCode::BoundsExceeded,
          "IngestLimits.max_audio_seconds out of range (0..60.0]");
      return false;
    }
    if (max_pdf_pages == 0u || max_pdf_pages > kHardMaxPdfPages) {
      status = IngestStatus::Error(
          IngestErrorCode::BoundsExceeded,
          "IngestLimits.max_pdf_pages out of range (1.." +
              std::to_string(kHardMaxPdfPages) + ")");
      return false;
    }
    if (pdf_render_dpi < kMinPdfDpi || pdf_render_dpi > kMaxPdfDpi) {
      status = IngestStatus::Error(
          IngestErrorCode::BoundsExceeded,
          "IngestLimits.pdf_render_dpi out of range (72..300)");
      return false;
    }
    if (timeout_ms < kMinTimeoutMs || timeout_ms > kHardMaxTimeoutMs) {
      status = IngestStatus::Error(
          IngestErrorCode::BoundsExceeded,
          "IngestLimits.timeout_ms out of range (100..120000)");
      return false;
    }
    if (max_video_frame_edge < 64u || max_video_frame_edge > kMaxImageDim) {
      status = IngestStatus::Error(
          IngestErrorCode::BoundsExceeded,
          "IngestLimits.max_video_frame_edge out of range (64..4096)");
      return false;
    }
    status = IngestStatus::OkStatus();
    return true;
  }
};

// ---------------------------------------------------------------------------
// 2. Unified MediaBundle Types & Canonical Content Hashing
// ---------------------------------------------------------------------------

// Matches preprocess_image(..., format="rgb24") content_sha256 bit-for-bit so
// MediaEmbeddingLruCache and MmPrefixCache keys are identical across ingest & preproc.
[[nodiscard]] inline std::array<uint8_t, 32> compute_rgb24_content_sha256(
    std::span<const uint8_t> rgb24, uint32_t width, uint32_t height) noexcept {
  Sha256Hasher h;
  h.update(rgb24);
  h.update_u32_le(width);
  h.update_u32_le(height);
  h.update_str("rgb24");
  return h.finalize();
}

// Matches preprocess_audio(..., format="pcm_f32") content_sha256 bit-for-bit.
[[nodiscard]] inline std::array<uint8_t, 32> compute_pcm_f32_content_sha256(
    std::span<const float> mono_f32, uint32_t sample_rate) noexcept {
  Sha256Hasher h;
  for (float s : mono_f32) {
    h.update_u32_le(std::bit_cast<uint32_t>(s));
  }
  h.update_u32_le(sample_rate);
  h.update_str("pcm_f32");
  return h.finalize();
}

enum class IngestSourceKind : uint8_t {
  Image = 0,
  Audio = 1,
  Video = 2,
  Pdf = 3,
};

enum class BundleItemKind : uint8_t {
  Text = 0,
  Image = 1,
  Audio = 2,
};

struct IngestedImage {
  uint32_t width{0};
  uint32_t height{0};
  std::vector<uint8_t> rgb24;  // width * height * 3 RGB8 bytes
  std::array<uint8_t, 32> content_sha256{};
  uint32_t target_soft_tokens{kVisionDefaultOutputLength};
  int64_t timestamp_ms{-1};  // >= 0 for video frames
  uint32_t page_index{0};    // 1-based for PDF pages

  [[nodiscard]] bool to_image_buffer(ImageBuffer& out, int& http_status, std::string& err) const {
    return decode_rgb24(width, height, rgb24, out, http_status, err);
  }

  [[nodiscard]] MediaInputPayload to_media_payload() const {
    MediaInputPayload p;
    p.kind = MediaKind::Image;
    p.format = "rgb24";
    p.width = width;
    p.height = height;
    p.bytes = rgb24;
    return p;
  }
};

struct IngestedAudio {
  uint32_t sample_rate{kAudioSampleRate};
  std::vector<float> mono_f32;  // 16 kHz mono float32 PCM
  std::array<uint8_t, 32> content_sha256{};
  int64_t start_ms{0};
  int64_t end_ms{0};

  [[nodiscard]] AudioBuffer to_audio_buffer() const {
    AudioBuffer ab;
    ab.sample_rate = sample_rate;
    ab.mono_f32 = mono_f32;
    return ab;
  }

  [[nodiscard]] MediaInputPayload to_media_payload() const {
    MediaInputPayload p;
    p.kind = MediaKind::Audio;
    p.format = "pcm_f32";
    p.sample_rate = sample_rate;
    p.bytes.resize(mono_f32.size() * sizeof(float));
    for (size_t i = 0; i < mono_f32.size(); ++i) {
      const uint32_t bits = std::bit_cast<uint32_t>(mono_f32[i]);
      p.bytes[i * 4u + 0u] = static_cast<uint8_t>(bits & 0xffu);
      p.bytes[i * 4u + 1u] = static_cast<uint8_t>((bits >> 8u) & 0xffu);
      p.bytes[i * 4u + 2u] = static_cast<uint8_t>((bits >> 16u) & 0xffu);
      p.bytes[i * 4u + 3u] = static_cast<uint8_t>((bits >> 24u) & 0xffu);
    }
    return p;
  }
};

struct BundleItem {
  BundleItemKind kind{BundleItemKind::Text};
  std::string text;
  IngestedImage image;
  IngestedAudio audio;
  int64_t timestamp_ms{-1};
  uint32_t source_index{0};
};

struct MediaBundle {
  IngestSourceKind source_kind{IngestSourceKind::Image};
  std::string source_mime;
  std::array<uint8_t, 32> source_sha256{};
  std::vector<BundleItem> items;
  std::vector<std::string> pdf_page_texts;
  double duration_seconds{0.0};
  double effective_fps{0.0};
  uint32_t frame_count{0};
  uint32_t audio_chunk_count{0};
  bool has_audio_track{false};
  bool audio_truncated{false};

  [[nodiscard]] std::vector<MediaInputPayload> to_media_payloads() const {
    std::vector<MediaInputPayload> out;
    for (const auto& it : items) {
      if (it.kind == BundleItemKind::Image) {
        out.push_back(it.image.to_media_payload());
      } else if (it.kind == BundleItemKind::Audio) {
        out.push_back(it.audio.to_media_payload());
      }
    }
    return out;
  }

  [[nodiscard]] std::vector<MediaKind> media_kinds() const {
    std::vector<MediaKind> out;
    for (const auto& it : items) {
      if (it.kind == BundleItemKind::Image) out.push_back(MediaKind::Image);
      else if (it.kind == BundleItemKind::Audio) out.push_back(MediaKind::Audio);
    }
    return out;
  }
};

// ---------------------------------------------------------------------------
// 3. Strict Fail-Closed Path Validation & Safe File Reader
// ---------------------------------------------------------------------------

namespace ingest_detail {

[[nodiscard]] inline bool has_dotdot_component(std::string_view raw) noexcept {
  size_t pos = 0;
  while (pos <= raw.size()) {
    size_t sep = raw.find_first_of("/\\", pos);
    if (sep == std::string_view::npos) sep = raw.size();
    const std::string_view seg = raw.substr(pos, sep - pos);
    if (seg == "..") return true;
    if (sep == raw.size()) break;
    pos = sep + 1u;
  }
  return false;
}

[[nodiscard]] inline bool is_executable_regular_file(const std::string& path) noexcept {
  struct stat st{};
  if (::stat(path.c_str(), &st) != 0) return false;
  if (!S_ISREG(st.st_mode)) return false;
  return ::access(path.c_str(), X_OK) == 0;
}

[[nodiscard]] inline std::string find_tool_in_env_path(std::string_view name) {
  if (name.empty() || name.find('/') != std::string_view::npos ||
      name.find('\0') != std::string_view::npos) {
    return {};
  }
  std::vector<std::string> dirs;
  if (const char* env_path = std::getenv("PATH")) {
    std::string_view pv(env_path);
    size_t pos = 0;
    while (pos <= pv.size()) {
      size_t colon = pv.find(':', pos);
      if (colon == std::string_view::npos) colon = pv.size();
      if (colon > pos) {
        dirs.emplace_back(pv.substr(pos, colon - pos));
      }
      if (colon == pv.size()) break;
      pos = colon + 1u;
    }
  }
  // Standard POSIX system tool locations.
  dirs.emplace_back("/usr/bin");
  dirs.emplace_back("/usr/local/bin");

  for (const auto& dir : dirs) {
    std::string candidate = dir;
    if (!candidate.empty() && candidate.back() != '/') candidate.push_back('/');
    candidate.append(name);
    if (is_executable_regular_file(candidate)) {
      return candidate;
    }
  }
  return {};
}

class ScopedTempDir {
 public:
  ScopedTempDir() = default;
  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;

  ~ScopedTempDir() { cleanup(); }

  [[nodiscard]] bool create(IngestStatus& status) {
    cleanup();
    std::error_code ec;
    std::filesystem::path base = std::filesystem::temp_directory_path(ec);
    if (!ec && !base.empty()) {
      base = std::filesystem::canonical(base, ec);
    }
    if (ec || base.empty() || !base.is_absolute() || base.string()[0] != '/') {
      ec.clear();
      base = std::filesystem::canonical("/tmp", ec);
      if (ec || base.empty() || !base.is_absolute() || base.string()[0] != '/') {
        base = "/tmp";
      }
    }
    std::string tmpl = (base / "annul_mm_ingest_XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* res = ::mkdtemp(buf.data());
    if (!res) {
      status = IngestStatus::Error(
          IngestErrorCode::SubprocessFailed,
          std::string("mkdtemp failed: ") + std::strerror(errno), 500);
      return false;
    }
    dir_ = std::filesystem::path(res);
    return true;
  }

  [[nodiscard]] const std::filesystem::path& path() const noexcept { return dir_; }

  [[nodiscard]] bool write_file(std::string_view filename,
                                std::span<const uint8_t> bytes,
                                std::filesystem::path& out_path,
                                IngestStatus& status) const {
    if (dir_.empty() || filename.empty() || filename.find('/') != std::string_view::npos ||
        filename.find('\\') != std::string_view::npos || filename == ".." || filename == ".") {
      status = IngestStatus::Error(IngestErrorCode::InvalidPath, "invalid temp filename");
      return false;
    }
    out_path = dir_ / std::string(filename);
    const int fd = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
      status = IngestStatus::Error(
          IngestErrorCode::SubprocessFailed,
          std::string("failed to create temp media file: ") + std::strerror(errno), 500);
      return false;
    }
    size_t written = 0u;
    while (written < bytes.size()) {
      const ssize_t n = ::write(fd, bytes.data() + written, bytes.size() - written);
      if (n < 0) {
        if (errno == EINTR) continue;
        const int saved = errno;
        ::close(fd);
        status = IngestStatus::Error(
            IngestErrorCode::SubprocessFailed,
            std::string("failed to write temp media file: ") + std::strerror(saved), 500);
        return false;
      }
      written += static_cast<size_t>(n);
    }
    ::close(fd);
    return true;
  }

  void cleanup() noexcept {
    if (!dir_.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(dir_, ec);
      dir_.clear();
    }
  }

 private:
  std::filesystem::path dir_;
};

// Clean-room parser for binary PPM (P6) images and concatenated P6 image streams.
[[nodiscard]] inline bool parse_ppm_p6_stream(std::span<const uint8_t> data,
                                              uint32_t max_frames,
                                              std::vector<IngestedImage>& out_frames,
                                              IngestStatus& status) {
  out_frames.clear();
  size_t pos = 0u;
  auto skip_ws_and_comments = [&]() {
    while (pos < data.size()) {
      const uint8_t c = data[pos];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos;
      } else if (c == '#') {
        while (pos < data.size() && data[pos] != '\n') ++pos;
      } else {
        break;
      }
    }
  };
  auto read_u32 = [&](uint32_t& out_v) -> bool {
    skip_ws_and_comments();
    if (pos >= data.size() || data[pos] < '0' || data[pos] > '9') return false;
    uint64_t val = 0u;
    while (pos < data.size() && data[pos] >= '0' && data[pos] <= '9') {
      val = val * 10u + static_cast<uint64_t>(data[pos] - '0');
      if (val > 1000000u) return false;
      ++pos;
    }
    out_v = static_cast<uint32_t>(val);
    return true;
  };

  while (pos < data.size()) {
    skip_ws_and_comments();
    if (pos >= data.size()) break;
    if (out_frames.size() >= max_frames) break;

    if (pos + 2u > data.size() || data[pos] != 'P' || data[pos + 1u] != '6') {
      status = IngestStatus::Error(IngestErrorCode::CorruptPayload,
                                   "expected P6 PPM header from media decoder");
      return false;
    }
    pos += 2u;

    uint32_t w = 0u, h = 0u, maxval = 0u;
    if (!read_u32(w) || !read_u32(h) || !read_u32(maxval)) {
      status = IngestStatus::Error(IngestErrorCode::CorruptPayload, "malformed PPM P6 header");
      return false;
    }
    if (w == 0u || h == 0u || w > kMaxImageDim || h > kMaxImageDim || maxval != 255u) {
      status = IngestStatus::Error(
          IngestErrorCode::BoundsExceeded,
          "decoded image dimensions or maxval out of bounds (max 4096x4096, 8-bit RGB)");
      return false;
    }
    if (pos >= data.size() ||
        !(data[pos] == ' ' || data[pos] == '\t' || data[pos] == '\r' || data[pos] == '\n')) {
      status = IngestStatus::Error(IngestErrorCode::CorruptPayload,
                                   "missing whitespace separator after PPM P6 maxval");
      return false;
    }
    ++pos;  // single whitespace byte before binary pixel raster

    const size_t nbytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
    if (nbytes > data.size() - pos) {
      status = IngestStatus::Error(IngestErrorCode::CorruptPayload, "truncated PPM P6 pixel raster");
      return false;
    }

    IngestedImage img;
    img.width = w;
    img.height = h;
    img.rgb24.assign(data.data() + pos, data.data() + pos + nbytes);
    img.content_sha256 = compute_rgb24_content_sha256(img.rgb24, w, h);
    out_frames.push_back(std::move(img));
    pos += nbytes;
  }

  if (out_frames.empty()) {
    status = IngestStatus::Error(IngestErrorCode::CorruptPayload, "no frames decoded from PPM stream");
    return false;
  }
  status = IngestStatus::OkStatus();
  return true;
}

[[nodiscard]] inline std::vector<uint8_t> image_buffer_to_rgb24(const ImageBuffer& img) {
  std::vector<uint8_t> out(img.rgb_f32.size());
  for (size_t i = 0; i < img.rgb_f32.size(); ++i) {
    const float clamped = std::clamp(img.rgb_f32[i], 0.0f, 1.0f);
    out[i] = static_cast<uint8_t>(std::llround(clamped * 255.0f));
  }
  return out;
}

[[nodiscard]] inline std::string format_double_fixed(double v, int prec = 6) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
  return std::string(buf);
}

[[nodiscard]] inline std::string sanitize_tool_stderr(std::string_view s) {
  std::string out;
  out.reserve(std::min<size_t>(s.size(), 256u));
  for (char c : s) {
    if (out.size() >= 256u) break;
    if (c == '\n' || c == '\r') {
      if (!out.empty() && out.back() != ' ') out.push_back(' ');
    } else if (static_cast<unsigned char>(c) >= 0x20u && static_cast<unsigned char>(c) < 0x7fu) {
      out.push_back(c);
    }
  }
  return out;
}

[[nodiscard]] inline bool is_valid_audio_pcm_samples(std::span<const uint8_t> f32le_bytes,
                                                     size_t max_samples,
                                                     std::vector<float>& out_pcm,
                                                     bool& out_truncated,
                                                     IngestStatus& status) {
  out_pcm.clear();
  out_truncated = false;
  if ((f32le_bytes.size() % sizeof(float)) != 0u) {
    status = IngestStatus::Error(IngestErrorCode::CorruptPayload,
                                 "decoded f32le PCM byte length not aligned to 4 bytes");
    return false;
  }
  const size_t total = f32le_bytes.size() / sizeof(float);
  size_t take = total;
  if (take > max_samples) {
    take = max_samples;
    out_truncated = true;
  }
  out_pcm.resize(take);
  for (size_t i = 0; i < take; ++i) {
    const uint32_t bits = detail::read_le32(f32le_bytes.data() + i * 4u);
    const float v = std::bit_cast<float>(bits);
    out_pcm[i] = std::isfinite(v) ? std::clamp(v, -1.0f, 1.0f) : 0.0f;
  }
  status = IngestStatus::OkStatus();
  return true;
}

[[nodiscard]] inline uint32_t estimate_audio_soft_tokens(size_t num_samples,
                                                         uint32_t sample_rate,
                                                         const AudioPreprocConfig& cfg) noexcept {
  if (num_samples == 0u || sample_rate == 0u || cfg.hop_length == 0u) return 0u;
  const double ratio =
      static_cast<double>(cfg.target_sample_rate) / static_cast<double>(sample_rate);
  const size_t resampled =
      (sample_rate == cfg.target_sample_rate)
          ? num_samples
          : std::max<size_t>(1u, static_cast<size_t>(std::llround(num_samples * ratio)));
  const uint32_t frame_win = cfg.center ? cfg.n_fft : cfg.win_length;
  size_t padded_len = resampled;
  if (cfg.center) {
    padded_len += cfg.n_fft;
  }
  if (padded_len < frame_win) padded_len = frame_win;
  const uint32_t num_frames =
      static_cast<uint32_t>((padded_len - frame_win) / cfg.hop_length + 1u);
  return (num_frames + 3u) / 4u;
}

[[nodiscard]] inline uint64_t saturating_add_u64(uint64_t a, uint64_t b) noexcept {
  return (a > std::numeric_limits<uint64_t>::max() - b)
             ? std::numeric_limits<uint64_t>::max()
             : (a + b);
}

[[nodiscard]] inline uint32_t clamp_u64_to_u32(uint64_t v) noexcept {
  return (v > std::numeric_limits<uint32_t>::max())
             ? std::numeric_limits<uint32_t>::max()
             : static_cast<uint32_t>(v);
}

[[nodiscard]] inline uint32_t default_text_token_estimate(std::string_view text) noexcept {
  if (text.empty()) return 0u;
  // Conservative ceiling (~1 token per 3 UTF-8 bytes) using overflow-safe uint64_t arithmetic.
  const uint64_t sz = static_cast<uint64_t>(text.size());
  const uint64_t est = (sz / 3ull) + ((sz % 3ull) != 0ull ? 1ull : 0ull);
  return clamp_u64_to_u32(est);
}

// Neutralizes literal Gemma-4 media & turn-boundary delimiters inside untrusted extracted text
// (e.g. PDF text) so split_prompt_media_placeholders and chat turn framing can never be
// desynchronized or spoofed by adversarial document text.
[[nodiscard]] inline std::string sanitize_untrusted_mm_delimiters(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  static constexpr std::array<std::pair<std::string_view, std::string_view>, 4> kTags = {{
      {"<|image|>", "<| image |>"},
      {"<|audio|>", "<| audio |>"},
      {"<|turn>", "<| turn >"},
      {"<turn|>", "< turn |>"},
  }};
  size_t pos = 0u;
  while (pos < input.size()) {
    size_t best_pos = std::string_view::npos;
    size_t best_idx = 0u;
    for (size_t ti = 0u; ti < kTags.size(); ++ti) {
      const size_t p = input.find(kTags[ti].first, pos);
      if (p < best_pos) {
        best_pos = p;
        best_idx = ti;
      }
    }
    if (best_pos == std::string_view::npos) {
      out.append(input.substr(pos));
      break;
    }
    out.append(input.substr(pos, best_pos - pos));
    out.append(kTags[best_idx].second);
    pos = best_pos + kTags[best_idx].first.size();
  }
  return out;
}

[[nodiscard]] inline bool extract_trailing_page_number(const std::string& filename,
                                                       uint32_t& out_num) noexcept {
  const size_t dot = filename.rfind('.');
  const std::string_view stem =
      (dot == std::string::npos) ? std::string_view(filename)
                                 : std::string_view(filename).substr(0, dot);
  size_t end = stem.size();
  size_t beg = end;
  while (beg > 0u && stem[beg - 1u] >= '0' && stem[beg - 1u] <= '9') --beg;
  if (beg == end) return false;
  uint64_t val = 0u;
  for (size_t i = beg; i < end; ++i) {
    val = val * 10u + static_cast<uint64_t>(stem[i] - '0');
    if (val > 1000000u) return false;
  }
  out_num = static_cast<uint32_t>(val);
  return true;
}

}  // namespace ingest_detail

namespace ingest_detail {

// Validates a media file path and returns an already-opened O_NOFOLLOW file descriptor
// (eliminating double-open TOCTOU races). When allowed_root is supplied, walks every
// lexical path component beneath allowed_root via lstat + openat(O_NOFOLLOW) BEFORE
// canonicalization so intermediate symlink directories inside allowed_root are rejected.
[[nodiscard]] inline bool open_validated_media_fd(
    std::string_view raw_path,
    size_t max_bytes,
    std::filesystem::path& out_clean_path,
    uint64_t& out_file_size,
    int& out_fd,
    IngestStatus& status,
    std::optional<std::filesystem::path> allowed_root = std::nullopt) {
  out_clean_path.clear();
  out_file_size = 0u;
  out_fd = -1;

  if (raw_path.empty() || raw_path.find('\0') != std::string_view::npos) {
    status = IngestStatus::Error(IngestErrorCode::InvalidPath,
                                 "media path is empty or contains NUL byte");
    return false;
  }
  if (has_dotdot_component(raw_path)) {
    status = IngestStatus::Error(IngestErrorCode::InvalidPath,
                                 "media path traversal ('..') is forbidden");
    return false;
  }

  const std::string path_str(raw_path);
  std::error_code ec;
  const std::filesystem::path abs_path =
      std::filesystem::absolute(std::filesystem::path(path_str), ec);
  if (ec) {
    status = IngestStatus::Error(IngestErrorCode::InvalidPath, "failed to resolve absolute path");
    return false;
  }

  int fd = -1;
  std::filesystem::path resolved_path = abs_path;

  if (allowed_root.has_value()) {
    const std::filesystem::path canon_root = std::filesystem::canonical(*allowed_root, ec);
    if (ec) {
      status = IngestStatus::Error(IngestErrorCode::InvalidPath, "invalid allowed_root directory");
      return false;
    }
    const std::filesystem::path abs_root =
        std::filesystem::absolute(*allowed_root, ec).lexically_normal();
    if (ec) {
      status = IngestStatus::Error(IngestErrorCode::InvalidPath, "failed to resolve allowed_root");
      return false;
    }

    // Derive lexical relative path beneath allowed_root BEFORE canonicalizing abs_path
    // so intermediate symlink directories inside allowed_root are preserved and caught.
    const std::filesystem::path norm_abs = abs_path.lexically_normal();
    std::filesystem::path rel = norm_abs.lexically_relative(canon_root);
    if (rel.empty() || rel == "." || has_dotdot_component(rel.string())) {
      rel = norm_abs.lexically_relative(abs_root);
    }
    if (rel.empty() || rel == "." || has_dotdot_component(rel.string())) {
      status = IngestStatus::Error(IngestErrorCode::InvalidPath,
                                   "media path escapes allowed_root directory");
      return false;
    }

    std::vector<std::string> parts;
    for (const auto& part : rel) {
      const std::string ps = part.string();
      if (ps.empty() || ps == ".") continue;
      if (ps == "..") {
        status = IngestStatus::Error(IngestErrorCode::InvalidPath,
                                     "media path traversal ('..') is forbidden");
        return false;
      }
      parts.push_back(ps);
    }
    if (parts.empty()) {
      status = IngestStatus::Error(IngestErrorCode::InvalidPath,
                                   "media path must refer to a regular file");
      return false;
    }

    // Pre-flight lstat walk of every lexical component inside canon_root before opening.
    std::filesystem::path walk = canon_root;
    for (size_t i = 0; i < parts.size(); ++i) {
      walk /= parts[i];
      struct stat pst{};
      if (::lstat(walk.c_str(), &pst) != 0) {
        status = IngestStatus::Error(
            IngestErrorCode::InvalidPath,
            std::string("media path stat failed: ") + std::strerror(errno));
        return false;
      }
      if (S_ISLNK(pst.st_mode)) {
        status = IngestStatus::Error(
            IngestErrorCode::InvalidPath,
            (i + 1u < parts.size())
                ? "intermediate symlink inside allowed_root is forbidden"
                : "media path symlink is forbidden");
        return false;
      }
      if (i + 1u < parts.size() && !S_ISDIR(pst.st_mode)) {
        status = IngestStatus::Error(IngestErrorCode::InvalidPath,
                                     "media path parent is not a directory");
        return false;
      }
      if (i + 1u == parts.size() && !S_ISREG(pst.st_mode)) {
        status = IngestStatus::Error(IngestErrorCode::InvalidPath,
                                     "media path must refer to a regular file");
        return false;
      }
    }

    // Open component-by-component with openat(..., O_NOFOLLOW) to eliminate symlink TOCTOU.
    int dir_fd = ::open(canon_root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir_fd < 0) {
      status = IngestStatus::Error(
          IngestErrorCode::InvalidPath,
          std::string("failed to open allowed_root directory: ") + std::strerror(errno));
      return false;
    }
    for (size_t i = 0; i + 1u < parts.size(); ++i) {
      const int next_dir =
          ::openat(dir_fd, parts[i].c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      ::close(dir_fd);
      if (next_dir < 0) {
        status = IngestStatus::Error(
            IngestErrorCode::InvalidPath,
            (errno == ELOOP || errno == ENOTDIR)
                ? std::string("intermediate symlink inside allowed_root is forbidden")
                : (std::string("failed to traverse media directory: ") + std::strerror(errno)));
        return false;
      }
      dir_fd = next_dir;
    }
    fd = ::openat(dir_fd, parts.back().c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    ::close(dir_fd);
    if (fd < 0) {
      status = IngestStatus::Error(
          IngestErrorCode::InvalidPath,
          (errno == ELOOP)
              ? std::string("media path symlink is forbidden")
              : (std::string("media path openat(O_NOFOLLOW) failed: ") + std::strerror(errno)));
      return false;
    }
    resolved_path = walk;
  } else {
    struct stat lst{};
    if (::lstat(path_str.c_str(), &lst) != 0) {
      status = IngestStatus::Error(
          IngestErrorCode::InvalidPath,
          std::string("media path stat failed: ") + std::strerror(errno));
      return false;
    }
    if (S_ISLNK(lst.st_mode)) {
      status = IngestStatus::Error(IngestErrorCode::InvalidPath,
                                   "media path symlink is forbidden");
      return false;
    }
    if (!S_ISREG(lst.st_mode)) {
      status = IngestStatus::Error(IngestErrorCode::InvalidPath,
                                   "media path must refer to a regular file");
      return false;
    }
    fd = ::open(path_str.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
      status = IngestStatus::Error(
          IngestErrorCode::InvalidPath,
          std::string("media path open(O_NOFOLLOW) failed: ") + std::strerror(errno));
      return false;
    }
    struct stat fst_check{};
    if (::fstat(fd, &fst_check) != 0 || !S_ISREG(fst_check.st_mode) ||
        fst_check.st_ino != lst.st_ino || fst_check.st_dev != lst.st_dev) {
      ::close(fd);
      status = IngestStatus::Error(IngestErrorCode::InvalidPath,
                                   "media path failed regular-file identity verification");
      return false;
    }
  }

  struct stat fst{};
  if (::fstat(fd, &fst) != 0 || !S_ISREG(fst.st_mode)) {
    ::close(fd);
    status = IngestStatus::Error(IngestErrorCode::InvalidPath,
                                 "media path must refer to a regular file");
    return false;
  }
  if (fst.st_size <= 0) {
    ::close(fd);
    status = IngestStatus::Error(IngestErrorCode::InvalidInput, "media file is empty");
    return false;
  }
  const uint64_t fsz = static_cast<uint64_t>(fst.st_size);
  if (fsz > max_bytes) {
    ::close(fd);
    status = IngestStatus::Error(
        IngestErrorCode::BoundsExceeded,
        "media file size (" + std::to_string(fsz) + ") exceeds max_bytes (" +
            std::to_string(max_bytes) + ")");
    return false;
  }

  out_clean_path = std::move(resolved_path);
  out_file_size = fsz;
  out_fd = fd;
  status = IngestStatus::OkStatus();
  return true;
}

}  // namespace ingest_detail

// Strict path validation: rejects empty, NUL, "..", symlinks (lstat + O_NOFOLLOW),
// intermediate symlink directories inside allowed_root, non-regular files, and files > max_bytes.
[[nodiscard]] inline bool validate_media_path(
    std::string_view raw_path,
    size_t max_bytes,
    std::filesystem::path& out_clean_path,
    uint64_t& out_file_size,
    IngestStatus& status,
    std::optional<std::filesystem::path> allowed_root = std::nullopt) {
  int fd = -1;
  if (!ingest_detail::open_validated_media_fd(
          raw_path, max_bytes, out_clean_path, out_file_size, fd, status, allowed_root)) {
    return false;
  }
  ::close(fd);
  return true;
}

[[nodiscard]] inline bool read_validated_media_file(
    std::string_view raw_path,
    size_t max_bytes,
    std::vector<uint8_t>& out_bytes,
    IngestStatus& status,
    std::optional<std::filesystem::path> allowed_root = std::nullopt) {
  out_bytes.clear();
  std::filesystem::path clean_path;
  uint64_t expected_size = 0u;
  int fd = -1;
  if (!ingest_detail::open_validated_media_fd(
          raw_path, max_bytes, clean_path, expected_size, fd, status, allowed_root)) {
    return false;
  }

  out_bytes.reserve(static_cast<size_t>(std::min<uint64_t>(expected_size, max_bytes)));
  std::array<uint8_t, 65536u> chunk{};
  while (true) {
    const ssize_t n = ::read(fd, chunk.data(), chunk.size());
    if (n < 0) {
      if (errno == EINTR) continue;
      const int saved = errno;
      ::close(fd);
      out_bytes.clear();
      status = IngestStatus::Error(
          IngestErrorCode::InvalidInput,
          std::string("failed reading media file: ") + std::strerror(saved));
      return false;
    }
    if (n == 0) break;
    if (out_bytes.size() + static_cast<size_t>(n) > max_bytes) {
      ::close(fd);
      out_bytes.clear();
      status = IngestStatus::Error(IngestErrorCode::BoundsExceeded,
                                   "media file grew beyond max_bytes during read");
      return false;
    }
    out_bytes.insert(out_bytes.end(), chunk.begin(), chunk.begin() + n);
  }
  ::close(fd);
  if (out_bytes.empty()) {
    status = IngestStatus::Error(IngestErrorCode::InvalidInput, "media file is empty");
    return false;
  }
  status = IngestStatus::OkStatus();
  return true;
}

// ---------------------------------------------------------------------------
// 4. Optional External Tool Discovery & Zero-Shell-Injection posix_spawn Runner
// ---------------------------------------------------------------------------

struct IngestToolRegistry {
  std::string ffmpeg_path;
  std::string ffprobe_path;
  std::string pdftoppm_path;
  std::string pdftotext_path;
  std::string mutool_path;
  std::string sips_path;
  std::string tesseract_path;

  [[nodiscard]] static IngestToolRegistry discover() {
    IngestToolRegistry r;
    r.ffmpeg_path = ingest_detail::find_tool_in_env_path("ffmpeg");
    r.ffprobe_path = ingest_detail::find_tool_in_env_path("ffprobe");
    r.pdftoppm_path = ingest_detail::find_tool_in_env_path("pdftoppm");
    r.pdftotext_path = ingest_detail::find_tool_in_env_path("pdftotext");
    r.mutool_path = ingest_detail::find_tool_in_env_path("mutool");
    r.sips_path = ingest_detail::find_tool_in_env_path("sips");
    r.tesseract_path = ingest_detail::find_tool_in_env_path("tesseract");
    return r;
  }

  [[nodiscard]] bool has_ffmpeg() const noexcept { return !ffmpeg_path.empty(); }
  [[nodiscard]] bool has_ffprobe() const noexcept { return !ffprobe_path.empty(); }
  [[nodiscard]] bool has_pdftoppm() const noexcept { return !pdftoppm_path.empty(); }
  [[nodiscard]] bool has_pdftotext() const noexcept { return !pdftotext_path.empty(); }
  [[nodiscard]] bool has_mutool() const noexcept { return !mutool_path.empty(); }
  [[nodiscard]] bool has_sips() const noexcept { return !sips_path.empty(); }
  [[nodiscard]] bool has_tesseract() const noexcept { return !tesseract_path.empty(); }
};

struct SubprocessResult {
  int exit_code{-1};
  int term_signal{0};
  int spawn_errno{0};
  bool timed_out{false};
  bool output_limit_exceeded{false};
  std::vector<uint8_t> stdout_bytes;
  std::string stderr_text;
};

// Executes an external binary strictly via posix_spawn + pipe with argv-only
// arguments (NEVER invokes a shell, system(), or popen()). Enforces wall-clock
// timeout (SIGKILL on expiry) and bounded stdout/stderr collection.
[[nodiscard]] inline bool run_subprocess_argv(
    const std::string& executable_path,
    const std::vector<std::string>& args,
    uint32_t timeout_ms,
    size_t max_stdout_bytes,
    SubprocessResult& out,
    IngestStatus& status,
    size_t max_stderr_bytes = 65536u) {
  out = SubprocessResult{};
  if (executable_path.empty() || !ingest_detail::is_executable_regular_file(executable_path)) {
    status = IngestStatus::Error(
        IngestErrorCode::ToolUnavailable,
        "required external media tool is unavailable: " + executable_path);
    return false;
  }

  int stdout_pipe[2] = {-1, -1};
  int stderr_pipe[2] = {-1, -1};
  if (::pipe(stdout_pipe) != 0) {
    status = IngestStatus::Error(IngestErrorCode::SubprocessFailed, "stdout pipe() failed", 500);
    return false;
  }
  if (::pipe(stderr_pipe) != 0) {
    ::close(stdout_pipe[0]);
    ::close(stdout_pipe[1]);
    status = IngestStatus::Error(IngestErrorCode::SubprocessFailed, "stderr pipe() failed", 500);
    return false;
  }

  auto set_cloexec = [](int fd) noexcept {
    const int flags = ::fcntl(fd, F_GETFD);
    if (flags >= 0) (void)::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
  };
  auto set_nonblock = [](int fd) noexcept {
    const int flags = ::fcntl(fd, F_GETFL);
    if (flags >= 0) (void)::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
  };
  set_cloexec(stdout_pipe[0]);
  set_cloexec(stdout_pipe[1]);
  set_cloexec(stderr_pipe[0]);
  set_cloexec(stderr_pipe[1]);

  posix_spawn_file_actions_t actions;
  bool actions_init = false;
  posix_spawnattr_t attr;
  bool attr_init = false;

  auto cleanup_spawn_setup = [&]() noexcept {
    if (actions_init) {
      ::posix_spawn_file_actions_destroy(&actions);
      actions_init = false;
    }
    if (attr_init) {
      ::posix_spawnattr_destroy(&attr);
      attr_init = false;
    }
    for (int* pfd : {&stdout_pipe[0], &stdout_pipe[1], &stderr_pipe[0], &stderr_pipe[1]}) {
      if (*pfd >= 0) {
        ::close(*pfd);
        *pfd = -1;
      }
    }
  };

  auto check_spawn_rc = [&](int rc, const char* step) -> bool {
    if (rc == 0) return true;
    cleanup_spawn_setup();
    out.spawn_errno = rc;
    status = IngestStatus::Error(
        IngestErrorCode::SubprocessFailed,
        std::string(step) + " failed: " + std::strerror(rc), 500);
    return false;
  };

  if (!check_spawn_rc(::posix_spawn_file_actions_init(&actions),
                      "posix_spawn_file_actions_init")) {
    return false;
  }
  actions_init = true;
  if (!check_spawn_rc(::posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null",
                                                         O_RDONLY, 0),
                      "posix_spawn_file_actions_addopen") ||
      !check_spawn_rc(::posix_spawn_file_actions_adddup2(&actions, stdout_pipe[1], STDOUT_FILENO),
                      "posix_spawn_file_actions_adddup2(stdout)") ||
      !check_spawn_rc(::posix_spawn_file_actions_adddup2(&actions, stderr_pipe[1], STDERR_FILENO),
                      "posix_spawn_file_actions_adddup2(stderr)") ||
      !check_spawn_rc(::posix_spawn_file_actions_addclose(&actions, stdout_pipe[0]),
                      "posix_spawn_file_actions_addclose(stdout[0])") ||
      !check_spawn_rc(::posix_spawn_file_actions_addclose(&actions, stdout_pipe[1]),
                      "posix_spawn_file_actions_addclose(stdout[1])") ||
      !check_spawn_rc(::posix_spawn_file_actions_addclose(&actions, stderr_pipe[0]),
                      "posix_spawn_file_actions_addclose(stderr[0])") ||
      !check_spawn_rc(::posix_spawn_file_actions_addclose(&actions, stderr_pipe[1]),
                      "posix_spawn_file_actions_addclose(stderr[1])")) {
    return false;
  }

  if (!check_spawn_rc(::posix_spawnattr_init(&attr), "posix_spawnattr_init")) {
    return false;
  }
  attr_init = true;

  std::vector<std::string> argv_storage;
  argv_storage.reserve(args.size() + 1u);
  argv_storage.push_back(executable_path);
  for (const auto& a : args) argv_storage.push_back(a);

  std::vector<char*> argv_ptrs;
  argv_ptrs.reserve(argv_storage.size() + 1u);
  for (auto& s : argv_storage) argv_ptrs.push_back(s.data());
  argv_ptrs.push_back(nullptr);

#if defined(__APPLE__)
  char** envp = *_NSGetEnviron();
#else
  char** envp = environ;
#endif

  pid_t pid = -1;
  const int spawn_rc =
      ::posix_spawn(&pid, executable_path.c_str(), &actions, &attr, argv_ptrs.data(), envp);
  ::posix_spawn_file_actions_destroy(&actions);
  actions_init = false;
  ::posix_spawnattr_destroy(&attr);
  attr_init = false;
  ::close(stdout_pipe[1]);
  stdout_pipe[1] = -1;
  ::close(stderr_pipe[1]);
  stderr_pipe[1] = -1;

  if (spawn_rc != 0) {
    cleanup_spawn_setup();
    out.spawn_errno = spawn_rc;
    status = IngestStatus::Error(
        IngestErrorCode::SubprocessFailed,
        std::string("posix_spawn failed: ") + std::strerror(spawn_rc), 500);
    return false;
  }

  set_nonblock(stdout_pipe[0]);
  set_nonblock(stderr_pipe[0]);

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  int fd_out = stdout_pipe[0];
  int fd_err = stderr_pipe[0];
  bool poll_invalid = false;
  std::array<uint8_t, 65536u> buf{};

  auto kill_and_reap = [&]() noexcept {
    if (pid > 0) {
      ::kill(pid, SIGKILL);
      int wst = 0;
      while (::waitpid(pid, &wst, 0) < 0 && errno == EINTR) {}
      pid = -1;
    }
  };

  while (fd_out >= 0 || fd_err >= 0) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      out.timed_out = true;
      kill_and_reap();
      break;
    }
    const auto rem_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    const int wait_ms = static_cast<int>(std::clamp<int64_t>(rem_ms, 1, 200));

    struct pollfd fds[2];
    nfds_t nfds = 0;
    int idx_out = -1;
    int idx_err = -1;
    if (fd_out >= 0) {
      idx_out = static_cast<int>(nfds);
      fds[nfds].fd = fd_out;
      fds[nfds].events = POLLIN;
      fds[nfds].revents = 0;
      ++nfds;
    }
    if (fd_err >= 0) {
      idx_err = static_cast<int>(nfds);
      fds[nfds].fd = fd_err;
      fds[nfds].events = POLLIN;
      fds[nfds].revents = 0;
      ++nfds;
    }

    const int prc = ::poll(fds, nfds, wait_ms);
    if (prc < 0) {
      if (errno == EINTR) continue;
      kill_and_reap();
      break;
    }
    if (prc == 0) continue;

    if (idx_out >= 0 && (fds[idx_out].revents & POLLNVAL)) {
      poll_invalid = true;
      fd_out = -1;
      kill_and_reap();
      break;
    }
    if (idx_err >= 0 && (fds[idx_err].revents & POLLNVAL)) {
      poll_invalid = true;
      fd_err = -1;
      kill_and_reap();
      break;
    }

    if (idx_out >= 0 && (fds[idx_out].revents & (POLLIN | POLLHUP | POLLERR))) {
      while (true) {
        const ssize_t n = ::read(fd_out, buf.data(), buf.size());
        if (n > 0) {
          if (out.stdout_bytes.size() + static_cast<size_t>(n) > max_stdout_bytes) {
            out.output_limit_exceeded = true;
            kill_and_reap();
            ::close(fd_out);
            fd_out = -1;
            break;
          }
          out.stdout_bytes.insert(out.stdout_bytes.end(), buf.begin(), buf.begin() + n);
        } else if (n == 0) {
          ::close(fd_out);
          fd_out = -1;
          break;
        } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
          break;
        } else if (errno == EINTR) {
          continue;
        } else {
          ::close(fd_out);
          fd_out = -1;
          break;
        }
      }
    }
    if (out.output_limit_exceeded) break;

    if (idx_err >= 0 && (fds[idx_err].revents & (POLLIN | POLLHUP | POLLERR))) {
      while (true) {
        const ssize_t n = ::read(fd_err, buf.data(), buf.size());
        if (n > 0) {
          if (out.stderr_text.size() < max_stderr_bytes) {
            const size_t take =
                std::min<size_t>(static_cast<size_t>(n), max_stderr_bytes - out.stderr_text.size());
            out.stderr_text.append(reinterpret_cast<const char*>(buf.data()), take);
          }
        } else if (n == 0) {
          ::close(fd_err);
          fd_err = -1;
          break;
        } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
          break;
        } else if (errno == EINTR) {
          continue;
        } else {
          ::close(fd_err);
          fd_err = -1;
          break;
        }
      }
    }
  }

  if (fd_out >= 0) ::close(fd_out);
  if (fd_err >= 0) ::close(fd_err);

  if (poll_invalid) {
    status = IngestStatus::Error(IngestErrorCode::SubprocessFailed,
                                 "media subprocess pipe descriptor became invalid (POLLNVAL)",
                                 500);
    return false;
  }

  if (pid > 0) {
    int wst = 0;
    while (true) {
      const pid_t w = ::waitpid(pid, &wst, WNOHANG);
      if (w == pid) {
        if (WIFEXITED(wst)) out.exit_code = WEXITSTATUS(wst);
        else if (WIFSIGNALED(wst)) out.term_signal = WTERMSIG(wst);
        pid = -1;
        break;
      }
      if (w < 0 && errno != EINTR) {
        pid = -1;
        break;
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        out.timed_out = true;
        kill_and_reap();
        break;
      }
      struct pollfd dummy{};
      (void)::poll(&dummy, 0, 10);
    }
  }

  if (out.timed_out) {
    status = IngestStatus::Error(IngestErrorCode::SubprocessTimeout,
                                 "media subprocess timed out after " +
                                     std::to_string(timeout_ms) + " ms");
    return false;
  }
  if (out.output_limit_exceeded) {
    status = IngestStatus::Error(IngestErrorCode::BoundsExceeded,
                                 "media subprocess output exceeded max_stdout_bytes (" +
                                     std::to_string(max_stdout_bytes) + ")");
    return false;
  }
  if (out.term_signal != 0 || out.exit_code != 0) {
    status = IngestStatus::Error(
        IngestErrorCode::SubprocessFailed,
        "media subprocess exited with code " + std::to_string(out.exit_code) +
            (out.stderr_text.empty()
                 ? std::string{}
                 : (": " + ingest_detail::sanitize_tool_stderr(out.stderr_text))));
    return false;
  }
  status = IngestStatus::OkStatus();
  return true;
}

// ---------------------------------------------------------------------------
// 5. Data-URI / Base64 Decoder Supporting Extended Media MIME Types
// ---------------------------------------------------------------------------

[[nodiscard]] inline bool decode_ingest_data_uri_or_base64(
    std::string_view input,
    std::string& detected_mime,
    std::vector<uint8_t>& out,
    IngestStatus& status,
    size_t max_decoded_bytes = kMaxHttpMediaBytes) {
  detected_mime.clear();
  out.clear();
  std::string_view payload = input;
  if (input.rfind("data:", 0) == 0) {
    const size_t comma = input.find(',');
    if (comma == std::string_view::npos) {
      status = IngestStatus::Error(IngestErrorCode::InvalidInput, "malformed data URI");
      return false;
    }
    const std::string_view header = input.substr(5, comma - 5);
    const size_t semi = header.find(';');
    const std::string_view mime =
        (semi == std::string_view::npos) ? header : header.substr(0, semi);
    detected_mime = detail::ascii_lower(mime);
    if (header.find(";base64") == std::string_view::npos) {
      status = IngestStatus::Error(IngestErrorCode::InvalidInput, "data URI must specify ;base64");
      return false;
    }
    payload = input.substr(comma + 1u);
  }
  std::string b64_err;
  if (!decode_base64(payload, out, b64_err, max_decoded_bytes)) {
    const bool is_bound = b64_err.find("exceeds") != std::string::npos;
    status = IngestStatus::Error(
        is_bound ? IngestErrorCode::BoundsExceeded : IngestErrorCode::InvalidInput, b64_err);
    return false;
  }
  status = IngestStatus::OkStatus();
  return true;
}

// ---------------------------------------------------------------------------
// 6. Image Ingest (Native PNG/RGB24/RGBF32 + JPEG/WebP/BMP/GIF via ffmpeg/sips)
// ---------------------------------------------------------------------------

[[nodiscard]] inline bool ingest_image(
    std::span<const uint8_t> bytes,
    std::string_view format_hint,
    const IngestLimits& limits,
    const IngestToolRegistry& tools,
    MediaBundle& out,
    IngestStatus& status,
    uint32_t raw_width = 0u,
    uint32_t raw_height = 0u) {
  out = MediaBundle{};
  if (!limits.validate(status)) return false;
  if (bytes.empty()) {
    status = IngestStatus::Error(IngestErrorCode::InvalidInput, "empty image payload");
    return false;
  }
  if (bytes.size() > limits.max_bytes) {
    status = IngestStatus::Error(IngestErrorCode::BoundsExceeded,
                                 "image payload exceeds IngestLimits.max_bytes");
    return false;
  }

  std::string fmt = detail::ascii_lower(format_hint);
  if (fmt == "image/png") fmt = "png";
  else if (fmt == "image/jpeg" || fmt == "image/jpg") fmt = "jpeg";
  else if (fmt == "image/webp") fmt = "webp";
  else if (fmt == "image/gif") fmt = "gif";
  else if (fmt == "image/bmp") fmt = "bmp";
  else if (fmt == "image/tiff") fmt = "tiff";
  else if (fmt == "image/heic") fmt = "heic";
  else if (fmt == "image/avif") fmt = "avif";

  auto is_png_magic = [&]() noexcept {
    static constexpr uint8_t kPng[8] = {0x89u, 0x50u, 0x4eu, 0x47u, 0x0du, 0x0au, 0x1au, 0x0au};
    return bytes.size() >= 8u && std::memcmp(bytes.data(), kPng, 8u) == 0;
  };
  auto is_jpeg_magic = [&]() noexcept {
    return bytes.size() >= 3u && bytes[0] == 0xffu && bytes[1] == 0xd8u && bytes[2] == 0xffu;
  };
  auto is_webp_magic = [&]() noexcept {
    return bytes.size() >= 12u && std::memcmp(bytes.data(), "RIFF", 4u) == 0 &&
           std::memcmp(bytes.data() + 8u, "WEBP", 4u) == 0;
  };
  auto is_gif_magic = [&]() noexcept {
    return bytes.size() >= 6u && (std::memcmp(bytes.data(), "GIF87a", 6u) == 0 ||
                                  std::memcmp(bytes.data(), "GIF89a", 6u) == 0);
  };
  auto is_bmp_magic = [&]() noexcept {
    return bytes.size() >= 2u && bytes[0] == 'B' && bytes[1] == 'M';
  };

  if (fmt.empty() || fmt == "auto") {
    if (is_png_magic()) fmt = "png";
    else if (is_jpeg_magic()) fmt = "jpeg";
    else if (is_webp_magic()) fmt = "webp";
    else if (is_gif_magic()) fmt = "gif";
    else if (is_bmp_magic()) fmt = "bmp";
    else {
      status = IngestStatus::Error(IngestErrorCode::CorruptPayload,
                                   "unrecognized or corrupt image container");
      return false;
    }
  }

  IngestedImage img;
  img.target_soft_tokens = limits.image_soft_tokens;

  if (fmt == "rgb24") {
    ImageBuffer tmp;
    int http_st = 200;
    std::string perr;
    if (!decode_rgb24(raw_width, raw_height, bytes, tmp, http_st, perr)) {
      status = IngestStatus::Error(IngestErrorCode::InvalidInput, perr, http_st);
      return false;
    }
    img.width = raw_width;
    img.height = raw_height;
    img.rgb24.assign(bytes.begin(), bytes.end());
    img.content_sha256 = compute_rgb24_content_sha256(img.rgb24, img.width, img.height);
  } else if (fmt == "rgbf32") {
    ImageBuffer tmp;
    int http_st = 200;
    std::string perr;
    if (!decode_rgbf32(raw_width, raw_height, bytes, tmp, http_st, perr)) {
      status = IngestStatus::Error(IngestErrorCode::InvalidInput, perr, http_st);
      return false;
    }
    img.width = tmp.width;
    img.height = tmp.height;
    img.rgb24 = ingest_detail::image_buffer_to_rgb24(tmp);
    img.content_sha256 = compute_rgb24_content_sha256(img.rgb24, img.width, img.height);
  } else if (fmt == "png") {
    ImageBuffer tmp;
    int http_st = 200;
    std::string perr;
    if (!decode_png_rgb(bytes, tmp, http_st, perr)) {
      status = IngestStatus::Error(IngestErrorCode::CorruptPayload, perr, http_st);
      return false;
    }
    img.width = tmp.width;
    img.height = tmp.height;
    img.rgb24 = ingest_detail::image_buffer_to_rgb24(tmp);
    img.content_sha256 = compute_rgb24_content_sha256(img.rgb24, img.width, img.height);
  } else if (fmt == "jpeg" || fmt == "jpg" || fmt == "webp" || fmt == "gif" ||
             fmt == "bmp" || fmt == "tiff" || fmt == "heic" || fmt == "avif") {
    ingest_detail::ScopedTempDir tmp_dir;
    if (!tmp_dir.create(status)) return false;
    std::filesystem::path in_path;
    const std::string ext = (fmt == "jpg") ? "jpeg" : fmt;
    if (!tmp_dir.write_file("input." + ext, bytes, in_path, status)) return false;

    const size_t max_ppm_bytes =
        static_cast<size_t>(kMaxImageDim) * static_cast<size_t>(kMaxImageDim) * 3u + 1024u;
    if (tools.has_ffmpeg()) {
      SubprocessResult sres;
      const std::vector<std::string> args = {
          "-nostdin", "-v", "error",
          "-i", in_path.string(),
          "-frames:v", "1",
          "-f", "image2pipe",
          "-vcodec", "ppm",
          "pipe:1",
      };
      if (!run_subprocess_argv(tools.ffmpeg_path, args, limits.timeout_ms, max_ppm_bytes,
                               sres, status)) {
        if (status.code == IngestErrorCode::SubprocessFailed) {
          status.code = IngestErrorCode::CorruptPayload;
          status.http_status = 400;
        }
        return false;
      }
      std::vector<IngestedImage> decoded;
      if (!ingest_detail::parse_ppm_p6_stream(sres.stdout_bytes, 1u, decoded, status)) {
        return false;
      }
      img = std::move(decoded[0]);
      img.target_soft_tokens = limits.image_soft_tokens;
    } else if (tools.has_sips()) {
      const std::filesystem::path out_png = tmp_dir.path() / "decoded.png";
      SubprocessResult sres;
      const std::vector<std::string> args = {
          "-s", "format", "png",
          in_path.string(),
          "--out", out_png.string(),
      };
      if (!run_subprocess_argv(tools.sips_path, args, limits.timeout_ms, 65536u, sres, status)) {
        if (status.code == IngestErrorCode::SubprocessFailed) {
          status.code = IngestErrorCode::CorruptPayload;
          status.http_status = 400;
        }
        return false;
      }
      std::vector<uint8_t> png_bytes;
      if (!read_validated_media_file(out_png.string(), max_ppm_bytes, png_bytes, status,
                                     tmp_dir.path())) {
        return false;
      }
      ImageBuffer tmp;
      int http_st = 200;
      std::string perr;
      if (!decode_png_rgb(png_bytes, tmp, http_st, perr)) {
        status = IngestStatus::Error(IngestErrorCode::CorruptPayload, perr, http_st);
        return false;
      }
      img.width = tmp.width;
      img.height = tmp.height;
      img.rgb24 = ingest_detail::image_buffer_to_rgb24(tmp);
      img.content_sha256 = compute_rgb24_content_sha256(img.rgb24, img.width, img.height);
    } else {
      status = IngestStatus::Error(
          IngestErrorCode::ToolUnavailable,
          "image codec '" + fmt + "' requires external 'ffmpeg' or 'sips' tool");
      return false;
    }
  } else {
    status = IngestStatus::Error(IngestErrorCode::UnsupportedCodec,
                                 "unsupported image format: " + fmt);
    return false;
  }

  out.source_kind = IngestSourceKind::Image;
  out.source_mime = "image/" + fmt;
  out.source_sha256 = sha256_bytes(bytes);
  out.frame_count = 1u;

  BundleItem item;
  item.kind = BundleItemKind::Image;
  item.image = std::move(img);
  item.source_index = 0u;
  out.items.push_back(std::move(item));

  status = IngestStatus::OkStatus();
  return true;
}

[[nodiscard]] inline bool ingest_image_file(
    std::string_view path,
    const IngestLimits& limits,
    const IngestToolRegistry& tools,
    MediaBundle& out,
    IngestStatus& status,
    std::optional<std::filesystem::path> allowed_root = std::nullopt) {
  if (!limits.validate(status)) return false;
  std::vector<uint8_t> bytes;
  if (!read_validated_media_file(path, limits.max_bytes, bytes, status, allowed_root)) {
    return false;
  }
  return ingest_image(bytes, "auto", limits, tools, out, status);
}

// ---------------------------------------------------------------------------
// 7. Audio Ingest (Native WAV/PCM_F32 + MP3/OGG/M4A/FLAC via ffmpeg -> 16 kHz)
// ---------------------------------------------------------------------------

[[nodiscard]] inline bool ingest_audio(
    std::span<const uint8_t> bytes,
    std::string_view format_hint,
    const IngestLimits& limits,
    const IngestToolRegistry& tools,
    MediaBundle& out,
    IngestStatus& status,
    uint32_t raw_sample_rate = kAudioSampleRate) {
  out = MediaBundle{};
  if (!limits.validate(status)) return false;
  if (bytes.empty()) {
    status = IngestStatus::Error(IngestErrorCode::InvalidInput, "empty audio payload");
    return false;
  }
  if (bytes.size() > limits.max_bytes) {
    status = IngestStatus::Error(IngestErrorCode::BoundsExceeded,
                                 "audio payload exceeds IngestLimits.max_bytes");
    return false;
  }

  std::string fmt = detail::ascii_lower(format_hint);
  if (fmt == "audio/wav" || fmt == "audio/x-wav") fmt = "wav";
  else if (fmt == "audio/mpeg" || fmt == "audio/mp3") fmt = "mp3";
  else if (fmt == "audio/ogg" || fmt == "audio/opus") fmt = "ogg";
  else if (fmt == "audio/flac") fmt = "flac";
  else if (fmt == "audio/mp4" || fmt == "audio/x-m4a" || fmt == "audio/aac") fmt = "m4a";
  else if (fmt == "audio/webm") fmt = "webm";

  if (fmt.empty() || fmt == "auto") {
    if (bytes.size() >= 12u && std::memcmp(bytes.data(), "RIFF", 4u) == 0 &&
        std::memcmp(bytes.data() + 8u, "WAVE", 4u) == 0) {
      fmt = "wav";
    } else if (bytes.size() >= 4u && std::memcmp(bytes.data(), "OggS", 4u) == 0) {
      fmt = "ogg";
    } else if (bytes.size() >= 4u && std::memcmp(bytes.data(), "fLaC", 4u) == 0) {
      fmt = "flac";
    } else if (bytes.size() >= 3u && std::memcmp(bytes.data(), "ID3", 3u) == 0) {
      fmt = "mp3";
    } else if (bytes.size() >= 2u && bytes[0] == 0xffu && (bytes[1] & 0xe0u) == 0xe0u) {
      fmt = "mp3";
    } else if (bytes.size() >= 8u && std::memcmp(bytes.data() + 4u, "ftyp", 4u) == 0) {
      fmt = "m4a";
    } else if (bytes.size() >= 4u && bytes[0] == 0x1au && bytes[1] == 0x45u &&
               bytes[2] == 0xdfu && bytes[3] == 0xa3u) {
      fmt = "webm";
    } else {
      status = IngestStatus::Error(IngestErrorCode::CorruptPayload,
                                   "unrecognized or corrupt audio container");
      return false;
    }
  }

  const size_t max_samples =
      static_cast<size_t>(std::llround(limits.max_audio_seconds * kAudioSampleRate));
  std::vector<float> pcm16k;
  bool truncated = false;

  if (fmt == "pcm_f32") {
    if ((bytes.size() % sizeof(float)) != 0u || raw_sample_rate < 4000u ||
        raw_sample_rate > 192000u) {
      status = IngestStatus::Error(IngestErrorCode::InvalidInput,
                                   "invalid pcm_f32 audio length or sample_rate");
      return false;
    }
    const size_t n = bytes.size() / sizeof(float);
    // Bound raw samples BEFORE Lanczos3 resampling (keep +16 filter margin) to avoid
    // unbounded CPU/RAM work on long buffers when max_audio_seconds is smaller.
    const size_t max_raw_samples =
        static_cast<size_t>(std::ceil(limits.max_audio_seconds *
                                      static_cast<double>(raw_sample_rate))) +
        16u;
    size_t take_n = n;
    if (take_n > max_raw_samples) {
      take_n = max_raw_samples;
      truncated = true;
    }
    std::vector<float> raw_pcm(take_n);
    for (size_t i = 0; i < take_n; ++i) {
      const float v = std::bit_cast<float>(detail::read_le32(bytes.data() + i * 4u));
      if (!std::isfinite(v)) {
        status = IngestStatus::Error(IngestErrorCode::CorruptPayload,
                                     "pcm_f32 contains non-finite sample");
        return false;
      }
      raw_pcm[i] = v;
    }
    pcm16k = detail::resample_lanczos3(raw_pcm, raw_sample_rate, kAudioSampleRate);
    if (pcm16k.size() > max_samples) {
      pcm16k.resize(max_samples);
      truncated = true;
    }
  } else if (fmt == "wav") {
    AudioBuffer ab;
    int http_st = 200;
    std::string werr;
    if (decode_wav(bytes, ab, http_st, werr)) {
      const size_t max_raw_samples =
          static_cast<size_t>(std::ceil(limits.max_audio_seconds *
                                        static_cast<double>(ab.sample_rate))) +
          16u;
      if (ab.mono_f32.size() > max_raw_samples) {
        ab.mono_f32.resize(max_raw_samples);
        truncated = true;
      }
      pcm16k = detail::resample_lanczos3(ab.mono_f32, ab.sample_rate, kAudioSampleRate);
      if (pcm16k.size() > max_samples) {
        pcm16k.resize(max_samples);
        truncated = true;
      }
    } else if (werr.find("1500 mel frame bound") != std::string::npos && tools.has_ffmpeg()) {
      // WAV longer than 16s: decode bounded <= max_audio_seconds via ffmpeg and slice cleanly.
      fmt = "wav_long";
    } else {
      status = IngestStatus::Error(IngestErrorCode::CorruptPayload, werr, http_st);
      return false;
    }
  }

  if (fmt == "mp3" || fmt == "ogg" || fmt == "opus" || fmt == "flac" ||
      fmt == "m4a" || fmt == "aac" || fmt == "webm" || fmt == "wav_long") {
    if (!tools.has_ffmpeg()) {
      status = IngestStatus::Error(
          IngestErrorCode::ToolUnavailable,
          "audio codec '" + fmt + "' requires external 'ffmpeg' tool");
      return false;
    }
    ingest_detail::ScopedTempDir tmp_dir;
    if (!tmp_dir.create(status)) return false;
    std::filesystem::path in_path;
    const std::string ext = (fmt == "wav_long") ? "wav" : fmt;
    if (!tmp_dir.write_file("input." + ext, bytes, in_path, status)) return false;

    const double probe_cap_s = limits.max_audio_seconds + 0.1;
    const size_t max_stdout = (max_samples + kAudioSampleRate) * sizeof(float);
    SubprocessResult sres;
    const std::vector<std::string> args = {
        "-nostdin", "-v", "error",
        "-i", in_path.string(),
        "-vn",
        "-ac", "1",
        "-ar", std::to_string(kAudioSampleRate),
        "-t", ingest_detail::format_double_fixed(probe_cap_s, 3),
        "-f", "f32le",
        "pipe:1",
    };
    if (!run_subprocess_argv(tools.ffmpeg_path, args, limits.timeout_ms, max_stdout,
                             sres, status)) {
      if (status.code == IngestErrorCode::SubprocessFailed) {
        status.code = IngestErrorCode::CorruptPayload;
        status.http_status = 400;
      }
      return false;
    }
    if (!ingest_detail::is_valid_audio_pcm_samples(sres.stdout_bytes, max_samples,
                                                   pcm16k, truncated, status)) {
      return false;
    }
  } else if (fmt != "wav" && fmt != "pcm_f32") {
    status = IngestStatus::Error(IngestErrorCode::UnsupportedCodec,
                                 "unsupported audio format: " + fmt);
    return false;
  }

  if (pcm16k.empty()) {
    status = IngestStatus::Error(IngestErrorCode::CorruptPayload, "decoded audio has 0 samples");
    return false;
  }

  // Slice into <= 15.0s chunks so every chunk fits Gemma-4's <= 1500 mel-frame window.
  const size_t max_chunk_samples =
      static_cast<size_t>(std::llround(IngestLimits::kMaxSingleAudioChunkSeconds * kAudioSampleRate));
  out.source_kind = IngestSourceKind::Audio;
  out.source_mime = "audio/" + ((fmt == "wav_long") ? std::string("wav") : fmt);
  out.source_sha256 = sha256_bytes(bytes);
  out.duration_seconds = static_cast<double>(pcm16k.size()) / static_cast<double>(kAudioSampleRate);
  out.has_audio_track = true;
  out.audio_truncated = truncated;

  uint32_t chunk_idx = 0u;
  for (size_t off = 0u; off < pcm16k.size(); off += max_chunk_samples) {
    const size_t len = std::min(max_chunk_samples, pcm16k.size() - off);
    IngestedAudio aud;
    aud.sample_rate = kAudioSampleRate;
    aud.mono_f32.assign(pcm16k.begin() + static_cast<ptrdiff_t>(off),
                        pcm16k.begin() + static_cast<ptrdiff_t>(off + len));
    aud.content_sha256 = compute_pcm_f32_content_sha256(aud.mono_f32, kAudioSampleRate);
    aud.start_ms = static_cast<int64_t>(std::llround(
        (static_cast<double>(off) * 1000.0) / static_cast<double>(kAudioSampleRate)));
    aud.end_ms = static_cast<int64_t>(std::llround(
        (static_cast<double>(off + len) * 1000.0) / static_cast<double>(kAudioSampleRate)));

    BundleItem item;
    item.kind = BundleItemKind::Audio;
    item.timestamp_ms = aud.start_ms;
    item.source_index = chunk_idx++;
    item.audio = std::move(aud);
    out.items.push_back(std::move(item));
  }
  out.audio_chunk_count = chunk_idx;
  status = IngestStatus::OkStatus();
  return true;
}

[[nodiscard]] inline bool ingest_audio_file(
    std::string_view path,
    const IngestLimits& limits,
    const IngestToolRegistry& tools,
    MediaBundle& out,
    IngestStatus& status,
    std::optional<std::filesystem::path> allowed_root = std::nullopt) {
  if (!limits.validate(status)) return false;
  std::vector<uint8_t> bytes;
  if (!read_validated_media_file(path, limits.max_bytes, bytes, status, allowed_root)) {
    return false;
  }
  return ingest_audio(bytes, "auto", limits, tools, out, status);
}

// ---------------------------------------------------------------------------
// 8. Video + Synced Audio Ingest (MP4 / WebM / MKV -> Interleaved Frames + PCM)
// ---------------------------------------------------------------------------

namespace ingest_detail {

struct VideoProbeInfo {
  bool probed{false};
  bool has_video{false};
  bool has_audio{false};
  double duration_seconds{0.0};
};

[[nodiscard]] inline bool probe_video_container(
    const std::string& ffprobe_path,
    const std::filesystem::path& input_path,
    uint32_t timeout_ms,
    VideoProbeInfo& out,
    IngestStatus& status) {
  out = VideoProbeInfo{};
  if (ffprobe_path.empty()) return true;

  SubprocessResult sres;
  const std::vector<std::string> args = {
      "-v", "error",
      "-show_entries", "format=duration:stream=codec_type,duration",
      "-of", "default=noprint_wrappers=1",
      input_path.string(),
  };
  if (!run_subprocess_argv(ffprobe_path, args, timeout_ms, 65536u, sres, status)) {
    if (status.code == IngestErrorCode::SubprocessFailed) {
      status.code = IngestErrorCode::CorruptPayload;
      status.http_status = 400;
    }
    return false;
  }

  out.probed = true;
  std::string_view txt(reinterpret_cast<const char*>(sres.stdout_bytes.data()),
                       sres.stdout_bytes.size());
  size_t pos = 0u;
  while (pos < txt.size()) {
    size_t nl = txt.find('\n', pos);
    if (nl == std::string_view::npos) nl = txt.size();
    std::string_view line = txt.substr(pos, nl - pos);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1u);
    if (line == "codec_type=video") {
      out.has_video = true;
    } else if (line == "codec_type=audio") {
      out.has_audio = true;
    } else if (line.rfind("duration=", 0) == 0) {
      std::string val_str(line.substr(9u));
      char* endp = nullptr;
      const double d = std::strtod(val_str.c_str(), &endp);
      if (endp != val_str.c_str() && std::isfinite(d) && d > out.duration_seconds) {
        out.duration_seconds = d;
      }
    }
    pos = (nl == txt.size()) ? txt.size() : (nl + 1u);
  }
  status = IngestStatus::OkStatus();
  return true;
}

}  // namespace ingest_detail

[[nodiscard]] inline bool ingest_video(
    std::span<const uint8_t> bytes,
    std::string_view format_hint,
    const IngestLimits& limits,
    const IngestToolRegistry& tools,
    MediaBundle& out,
    IngestStatus& status) {
  out = MediaBundle{};
  if (!limits.validate(status)) return false;
  if (bytes.empty()) {
    status = IngestStatus::Error(IngestErrorCode::InvalidInput, "empty video payload");
    return false;
  }
  if (bytes.size() > limits.max_bytes) {
    status = IngestStatus::Error(IngestErrorCode::BoundsExceeded,
                                 "video payload exceeds IngestLimits.max_bytes");
    return false;
  }

  std::string fmt = detail::ascii_lower(format_hint);
  if (fmt == "video/mp4") fmt = "mp4";
  else if (fmt == "video/webm") fmt = "webm";
  else if (fmt == "video/x-matroska" || fmt == "video/matroska") fmt = "mkv";
  else if (fmt == "video/quicktime") fmt = "mov";

  if (fmt.empty() || fmt == "auto") {
    if (bytes.size() >= 8u && std::memcmp(bytes.data() + 4u, "ftyp", 4u) == 0) {
      fmt = "mp4";
    } else if (bytes.size() >= 4u && bytes[0] == 0x1au && bytes[1] == 0x45u &&
               bytes[2] == 0xdfu && bytes[3] == 0xa3u) {
      fmt = "mkv";
    } else if (bytes.size() >= 12u && std::memcmp(bytes.data(), "RIFF", 4u) == 0 &&
               std::memcmp(bytes.data() + 8u, "AVI ", 4u) == 0) {
      fmt = "avi";
    } else {
      status = IngestStatus::Error(IngestErrorCode::CorruptPayload,
                                   "unrecognized or corrupt video container");
      return false;
    }
  }
  if (fmt != "mp4" && fmt != "webm" && fmt != "mkv" && fmt != "mov" && fmt != "avi") {
    status = IngestStatus::Error(IngestErrorCode::UnsupportedCodec,
                                 "unsupported video format: " + fmt);
    return false;
  }
  if (!tools.has_ffmpeg()) {
    status = IngestStatus::Error(IngestErrorCode::ToolUnavailable,
                                 "video ingest requires external 'ffmpeg' tool");
    return false;
  }

  ingest_detail::ScopedTempDir tmp_dir;
  if (!tmp_dir.create(status)) return false;
  std::filesystem::path in_path;
  if (!tmp_dir.write_file("input." + fmt, bytes, in_path, status)) return false;

  ingest_detail::VideoProbeInfo probe;
  if (tools.has_ffprobe()) {
    if (!ingest_detail::probe_video_container(tools.ffprobe_path, in_path, limits.timeout_ms,
                                              probe, status)) {
      return false;
    }
    if (!probe.has_video) {
      status = IngestStatus::Error(IngestErrorCode::CorruptPayload,
                                   "video container has no decodable video stream");
      return false;
    }
  }

  // Choose sampling cadence: honor default_fps when total frames fit within max_video_frames
  // (preserves exact sliding-window frame alignment & SHA-256 stability), otherwise uniformly
  // stride across the video duration so max_video_frames spans the full clip.
  double effective_fps = limits.default_fps;
  if (probe.probed && probe.duration_seconds > 0.0) {
    const double natural_frames = probe.duration_seconds * limits.default_fps;
    if (natural_frames > static_cast<double>(limits.max_video_frames) + 1e-6) {
      effective_fps = static_cast<double>(limits.max_video_frames) / probe.duration_seconds;
      effective_fps = std::max(0.01, effective_fps);
    }
  }

  // 1. Extract bounded sampled RGB frames as concatenated PPM P6 on stdout.
  const std::string edge_str = std::to_string(limits.max_video_frame_edge);
  const std::string vf =
      "fps=fps=" + ingest_detail::format_double_fixed(effective_fps, 6) +
      ":start_time=0:round=near,"
      "scale=w='min(iw," + edge_str + ")':h='min(ih," + edge_str +
      ")':force_original_aspect_ratio=decrease";
  const size_t max_frame_bytes =
      static_cast<size_t>(limits.max_video_frame_edge) *
          static_cast<size_t>(limits.max_video_frame_edge) * 3u +
      128u;
  constexpr size_t kHardMaxVideoStdoutBytes = 256u * 1024u * 1024u;
  const size_t max_video_stdout = std::min<size_t>(
      kHardMaxVideoStdoutBytes, static_cast<size_t>(limits.max_video_frames) * max_frame_bytes);

  SubprocessResult vres;
  const std::vector<std::string> vargs = {
      "-nostdin", "-v", "error",
      "-i", in_path.string(),
      "-map", "0:v:0",
      "-vf", vf,
      "-frames:v", std::to_string(limits.max_video_frames),
      "-f", "image2pipe",
      "-vcodec", "ppm",
      "pipe:1",
  };
  if (!run_subprocess_argv(tools.ffmpeg_path, vargs, limits.timeout_ms, max_video_stdout,
                           vres, status)) {
    if (status.code == IngestErrorCode::SubprocessFailed) {
      status.code = IngestErrorCode::CorruptPayload;
      status.http_status = 400;
    }
    return false;
  }

  std::vector<IngestedImage> frames;
  if (!ingest_detail::parse_ppm_p6_stream(vres.stdout_bytes, limits.max_video_frames,
                                          frames, status)) {
    return false;
  }

  const double frame_step_ms = 1000.0 / effective_fps;
  for (size_t i = 0; i < frames.size(); ++i) {
    frames[i].target_soft_tokens = limits.frame_soft_tokens;
    frames[i].timestamp_ms = static_cast<int64_t>(std::llround(static_cast<double>(i) * frame_step_ms));
  }

  // 2. Extract synchronized 16 kHz mono float32 PCM audio track if present.
  std::vector<float> audio_pcm;
  bool audio_truncated = false;
  const bool should_extract_audio =
      limits.extract_video_audio && (!probe.probed || probe.has_audio);
  if (should_extract_audio) {
    const size_t max_audio_samples =
        static_cast<size_t>(std::llround(limits.max_audio_seconds * kAudioSampleRate));
    const size_t max_audio_stdout = (max_audio_samples + kAudioSampleRate) * sizeof(float);
    SubprocessResult ares;
    const std::vector<std::string> aargs = {
        "-nostdin", "-v", "error",
        "-i", in_path.string(),
        "-map", "0:a:0",
        "-vn",
        "-ac", "1",
        "-ar", std::to_string(kAudioSampleRate),
        "-t", ingest_detail::format_double_fixed(limits.max_audio_seconds + 0.1, 3),
        "-f", "f32le",
        "pipe:1",
    };
    IngestStatus astatus;
    if (run_subprocess_argv(tools.ffmpeg_path, aargs, limits.timeout_ms, max_audio_stdout,
                            ares, astatus)) {
      if (!ares.stdout_bytes.empty()) {
        if (!ingest_detail::is_valid_audio_pcm_samples(ares.stdout_bytes, max_audio_samples,
                                                       audio_pcm, audio_truncated, status)) {
          return false;
        }
      }
    } else if ((probe.probed && probe.has_audio) ||
               astatus.code == IngestErrorCode::SubprocessTimeout ||
               astatus.code == IngestErrorCode::BoundsExceeded) {
      // Probed audio stream existed or hard resource/timeout limit hit -> fail closed.
      status = (astatus.code == IngestErrorCode::SubprocessFailed)
                   ? IngestStatus::Error(IngestErrorCode::CorruptPayload, astatus.message)
                   : astatus;
      return false;
    }
    // If ffprobe was unavailable and ffmpeg reported no audio stream, treat cleanly as silent video.
  }

  // 3. Interleave [frame_0, audio_0, frame_1, audio_1, ...] aligned to frame timestamps.
  const size_t max_slice_samples =
      static_cast<size_t>(std::llround(IngestLimits::kMaxSingleAudioChunkSeconds * kAudioSampleRate));
  const double total_audio_ms =
      (static_cast<double>(audio_pcm.size()) * 1000.0) / static_cast<double>(kAudioSampleRate);

  out.source_kind = IngestSourceKind::Video;
  out.source_mime = "video/" + fmt;
  out.source_sha256 = sha256_bytes(bytes);
  out.effective_fps = effective_fps;
  out.duration_seconds =
      (probe.probed && probe.duration_seconds > 0.0)
          ? probe.duration_seconds
          : std::max(static_cast<double>(frames.size()) / effective_fps, total_audio_ms / 1000.0);
  out.frame_count = static_cast<uint32_t>(frames.size());
  out.has_audio_track = !audio_pcm.empty();
  out.audio_truncated = audio_truncated;

  uint32_t audio_chunks = 0u;
  for (size_t i = 0; i < frames.size(); ++i) {
    const int64_t t_start_ms = frames[i].timestamp_ms;
    const int64_t t_end_ms =
        (i + 1u < frames.size())
            ? frames[i + 1u].timestamp_ms
            : static_cast<int64_t>(std::llround(static_cast<double>(i + 1u) * frame_step_ms));

    BundleItem fitem;
    fitem.kind = BundleItemKind::Image;
    fitem.timestamp_ms = t_start_ms;
    fitem.source_index = static_cast<uint32_t>(i);
    fitem.image = std::move(frames[i]);
    out.items.push_back(std::move(fitem));

    if (!audio_pcm.empty()) {
      const size_t s_beg = static_cast<size_t>(std::llround(
          (static_cast<double>(t_start_ms) * kAudioSampleRate) / 1000.0));
      size_t s_end = static_cast<size_t>(std::llround(
          (static_cast<double>(t_end_ms) * kAudioSampleRate) / 1000.0));
      if (s_beg < audio_pcm.size()) {
        s_end = std::min(s_end, audio_pcm.size());
        // Split any strided frame interval > 15s into consecutive <= 15s sub-chunks so
        // every chunk fits Gemma-4's <= 1500 mel-frame window without dropping audio.
        for (size_t off = s_beg; off < s_end; off += max_slice_samples) {
          const size_t slice_len = std::min(s_end - off, max_slice_samples);
          IngestedAudio slice;
          slice.sample_rate = kAudioSampleRate;
          slice.mono_f32.assign(audio_pcm.begin() + static_cast<ptrdiff_t>(off),
                                audio_pcm.begin() + static_cast<ptrdiff_t>(off + slice_len));
          slice.content_sha256 = compute_pcm_f32_content_sha256(slice.mono_f32, kAudioSampleRate);
          slice.start_ms = static_cast<int64_t>(std::llround(
              (static_cast<double>(off) * 1000.0) / static_cast<double>(kAudioSampleRate)));
          slice.end_ms = static_cast<int64_t>(std::llround(
              (static_cast<double>(off + slice_len) * 1000.0) /
              static_cast<double>(kAudioSampleRate)));

          BundleItem aitem;
          aitem.kind = BundleItemKind::Audio;
          aitem.timestamp_ms = slice.start_ms;
          aitem.source_index = static_cast<uint32_t>(i);
          aitem.audio = std::move(slice);
          out.items.push_back(std::move(aitem));
          ++audio_chunks;
        }
      }
    }
  }

  out.audio_chunk_count = audio_chunks;
  status = IngestStatus::OkStatus();
  return true;
}

[[nodiscard]] inline bool ingest_video_file(
    std::string_view path,
    const IngestLimits& limits,
    const IngestToolRegistry& tools,
    MediaBundle& out,
    IngestStatus& status,
    std::optional<std::filesystem::path> allowed_root = std::nullopt) {
  if (!limits.validate(status)) return false;
  std::vector<uint8_t> bytes;
  if (!read_validated_media_file(path, limits.max_bytes, bytes, status, allowed_root)) {
    return false;
  }
  return ingest_video(bytes, "auto", limits, tools, out, status);
}

// ---------------------------------------------------------------------------
// 9. PDF Ingest (Multi-Page Render to RGB8 + Optional Per-Page Text)
// ---------------------------------------------------------------------------

[[nodiscard]] inline bool ingest_pdf(
    std::span<const uint8_t> bytes,
    const IngestLimits& limits,
    const IngestToolRegistry& tools,
    MediaBundle& out,
    IngestStatus& status) {
  out = MediaBundle{};
  if (!limits.validate(status)) return false;
  if (bytes.empty()) {
    status = IngestStatus::Error(IngestErrorCode::InvalidInput, "empty PDF payload");
    return false;
  }
  if (bytes.size() > limits.max_bytes) {
    status = IngestStatus::Error(IngestErrorCode::BoundsExceeded,
                                 "PDF payload exceeds IngestLimits.max_bytes");
    return false;
  }

  // PDF spec requires "%PDF-" header within the first 1024 bytes.
  const size_t header_scan = std::min<size_t>(bytes.size(), 1024u);
  const std::string_view head_sv(reinterpret_cast<const char*>(bytes.data()), header_scan);
  if (head_sv.find("%PDF-") == std::string_view::npos) {
    status = IngestStatus::Error(IngestErrorCode::CorruptPayload, "missing %PDF- header");
    return false;
  }

  if (!tools.has_pdftoppm() && !tools.has_mutool()) {
    status = IngestStatus::Error(
        IngestErrorCode::ToolUnavailable,
        "PDF ingest requires external 'pdftoppm' or 'mutool' tool");
    return false;
  }

  ingest_detail::ScopedTempDir tmp_dir;
  if (!tmp_dir.create(status)) return false;
  std::filesystem::path in_pdf;
  if (!tmp_dir.write_file("input.pdf", bytes, in_pdf, status)) return false;

  const std::filesystem::path out_prefix = tmp_dir.path() / "page";
  SubprocessResult rres;
  if (tools.has_pdftoppm()) {
    const std::vector<std::string> args = {
        "-r", std::to_string(limits.pdf_render_dpi),
        "-f", "1",
        "-l", std::to_string(limits.max_pdf_pages),
        in_pdf.string(),
        out_prefix.string(),
    };
    if (!run_subprocess_argv(tools.pdftoppm_path, args, limits.timeout_ms, 65536u, rres, status)) {
      if (status.code == IngestErrorCode::SubprocessFailed) {
        status.code = IngestErrorCode::CorruptPayload;
        status.http_status = 400;
      }
      return false;
    }
  } else {
    const std::string out_pattern = (tmp_dir.path() / "page-%d.ppm").string();
    const std::string page_range = "1-" + std::to_string(limits.max_pdf_pages);
    const std::vector<std::string> args = {
        "draw",
        "-F", "ppm",
        "-r", std::to_string(limits.pdf_render_dpi),
        "-o", out_pattern,
        in_pdf.string(),
        page_range,
    };
    if (!run_subprocess_argv(tools.mutool_path, args, limits.timeout_ms, 65536u, rres, status)) {
      if (status.code == IngestErrorCode::SubprocessFailed) {
        status.code = IngestErrorCode::CorruptPayload;
        status.http_status = 400;
      }
      return false;
    }
  }

  // Collect rendered PPM files sorted numerically by page number.
  struct PageFile {
    uint32_t page_num;
    std::filesystem::path path;
  };
  std::vector<PageFile> page_files;
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(tmp_dir.path(), ec)) {
    if (!entry.is_regular_file(ec)) continue;
    const std::string fname = entry.path().filename().string();
    if (fname.rfind("page", 0) != 0 || entry.path().extension() != ".ppm") continue;
    uint32_t pnum = 0u;
    if (ingest_detail::extract_trailing_page_number(fname, pnum)) {
      page_files.push_back({pnum, entry.path()});
    }
  }
  std::sort(page_files.begin(), page_files.end(),
            [](const PageFile& a, const PageFile& b) { return a.page_num < b.page_num; });

  if (page_files.empty()) {
    status = IngestStatus::Error(IngestErrorCode::CorruptPayload,
                                 "PDF renderer produced 0 page images");
    return false;
  }
  if (page_files.size() > limits.max_pdf_pages) {
    page_files.resize(limits.max_pdf_pages);
  }

  const size_t max_page_ppm_bytes =
      static_cast<size_t>(kMaxImageDim) * static_cast<size_t>(kMaxImageDim) * 3u + 1024u;
  out.source_kind = IngestSourceKind::Pdf;
  out.source_mime = "application/pdf";
  out.source_sha256 = sha256_bytes(bytes);

  for (size_t i = 0; i < page_files.size(); ++i) {
    std::vector<uint8_t> ppm_bytes;
    if (!read_validated_media_file(page_files[i].path.string(), max_page_ppm_bytes,
                                   ppm_bytes, status, tmp_dir.path())) {
      return false;
    }
    std::vector<IngestedImage> decoded;
    if (!ingest_detail::parse_ppm_p6_stream(ppm_bytes, 1u, decoded, status)) {
      return false;
    }
    IngestedImage& pimg = decoded[0];
    pimg.target_soft_tokens = limits.image_soft_tokens;
    pimg.page_index = static_cast<uint32_t>(i + 1u);

    BundleItem item;
    item.kind = BundleItemKind::Image;
    item.source_index = pimg.page_index;
    item.image = std::move(pimg);
    out.items.push_back(std::move(item));
  }
  out.frame_count = static_cast<uint32_t>(out.items.size());

  // Best-effort per-page text extraction via pdftotext (optional).
  if (limits.extract_pdf_text && tools.has_pdftotext()) {
    SubprocessResult tres;
    IngestStatus tstatus;
    const std::vector<std::string> targs = {
        "-f", "1",
        "-l", std::to_string(out.frame_count),
        in_pdf.string(),
        "-",
    };
    if (run_subprocess_argv(tools.pdftotext_path, targs, limits.timeout_ms, 2u * 1024u * 1024u,
                            tres, tstatus)) {
      const std::string all_text(reinterpret_cast<const char*>(tres.stdout_bytes.data()),
                                 tres.stdout_bytes.size());
      size_t start = 0u;
      while (out.pdf_page_texts.size() < out.frame_count && start <= all_text.size()) {
        const size_t ff = all_text.find('\f', start);
        if (ff == std::string::npos) {
          if (start < all_text.size()) {
            out.pdf_page_texts.push_back(all_text.substr(start));
          }
          break;
        }
        out.pdf_page_texts.push_back(all_text.substr(start, ff - start));
        start = ff + 1u;
      }
      while (out.pdf_page_texts.size() < out.frame_count) {
        out.pdf_page_texts.emplace_back();
      }
    }
  }

  status = IngestStatus::OkStatus();
  return true;
}

[[nodiscard]] inline bool ingest_pdf_file(
    std::string_view path,
    const IngestLimits& limits,
    const IngestToolRegistry& tools,
    MediaBundle& out,
    IngestStatus& status,
    std::optional<std::filesystem::path> allowed_root = std::nullopt) {
  if (!limits.validate(status)) return false;
  std::vector<uint8_t> bytes;
  if (!read_validated_media_file(path, limits.max_bytes, bytes, status, allowed_root)) {
    return false;
  }
  return ingest_pdf(bytes, limits, tools, out, status);
}

// ---------------------------------------------------------------------------
// 10. Interleaved Prompt & Token-Budget Planner (Auto-Downshift 280 -> 140 -> 70)
// ---------------------------------------------------------------------------

struct InterleavedPlanConfig {
  uint32_t max_seq{4096u};
  uint32_t reserved_generation_tokens{0u};
  uint32_t initial_visual_soft_tokens{kVisionDefaultOutputLength};  // 280 default
  bool allow_visual_downshift{true};
  bool include_timestamps{false};
  bool include_pdf_page_text{false};
  VisionPreprocConfig vision_cfg{};
  AudioPreprocConfig audio_cfg{};
  std::function<uint32_t(std::string_view)> count_text_tokens;
};

struct PlannedMediaItem {
  MediaKind kind{MediaKind::Image};
  MediaInputPayload payload;
  uint32_t target_soft_tokens{kVisionDefaultOutputLength};
  uint32_t planned_soft_tokens{0};
  uint32_t span_tokens{0};  // planned_soft_tokens + 2 (boi/eoi or boa/eoa)
  std::array<uint8_t, 32> content_sha256{};
  std::array<uint8_t, 32> preproc_params_sha256{};
  int64_t timestamp_ms{-1};
  uint32_t source_index{0};
};

struct InterleavedPlanTelemetry {
  uint32_t requested_visual_soft_tokens{0};
  uint32_t selected_visual_soft_tokens{0};
  bool downshifted{false};
  uint32_t downshift_steps{0};
  std::vector<uint32_t> downshift_history;
  uint32_t text_tokens{0};
  uint32_t image_span_tokens{0};
  uint32_t audio_span_tokens{0};
  uint32_t total_tokens{0};
  uint32_t max_seq{0};
  uint32_t effective_max_seq{0};
  uint32_t image_count{0};
  uint32_t audio_count{0};
};

struct InterleavedMmPlan {
  std::string interleaved_prompt;
  std::vector<MediaKind> media_kinds;
  std::vector<PlannedMediaItem> planned_items;
  InterleavedPlanTelemetry telemetry;
};

[[nodiscard]] inline bool plan_interleaved_mm_sequence(
    std::span<const MediaBundle> bundles,
    std::string_view prefix_text,
    std::string_view suffix_text,
    const InterleavedPlanConfig& cfg,
    InterleavedMmPlan& out,
    IngestStatus& status) {
  out = InterleavedMmPlan{};
  if (cfg.max_seq == 0u || cfg.reserved_generation_tokens >= cfg.max_seq) {
    status = IngestStatus::Error(IngestErrorCode::InvalidInput,
                                 "invalid max_seq / reserved_generation_tokens budget");
    return false;
  }
  if (!is_valid_visual_soft_tokens(cfg.initial_visual_soft_tokens)) {
    status = IngestStatus::Error(
        IngestErrorCode::InvalidInput,
        "initial_visual_soft_tokens must be one of {70, 140, 280, 560, 1120}");
    return false;
  }

  const uint32_t effective_max_seq = cfg.max_seq - cfg.reserved_generation_tokens;
  auto count_tokens = [&](std::string_view s) -> uint32_t {
    if (s.empty()) return 0u;
    return cfg.count_text_tokens ? cfg.count_text_tokens(s)
                                 : ingest_detail::default_text_token_estimate(s);
  };

  // Build deterministic interleaved prompt text segments and collect media items.
  struct RawSlot {
    const BundleItem* item{nullptr};
    const MediaBundle* bundle{nullptr};
  };
  std::vector<RawSlot> raw_slots;
  std::string prompt;
  std::vector<std::string> text_pieces;

  auto append_text = [&](std::string_view t) {
    if (!t.empty()) {
      prompt.append(t);
      text_pieces.emplace_back(t);
    }
  };

  append_text(prefix_text);
  for (const auto& bundle : bundles) {
    uint32_t pdf_page_cursor = 0u;
    for (const auto& it : bundle.items) {
      if (it.kind == BundleItemKind::Text) {
        append_text(it.text);
      } else if (it.kind == BundleItemKind::Image) {
        const auto& img = it.image;
        if (img.width == 0u || img.height == 0u ||
            img.width > kMaxImageDim || img.height > kMaxImageDim) {
          status = IngestStatus::Error(IngestErrorCode::InvalidInput,
                                       "planned image dimensions out of bounds (1..4096)");
          return false;
        }
        const size_t expected_rgb =
            static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 3u;
        if (img.rgb24.size() != expected_rgb) {
          status = IngestStatus::Error(IngestErrorCode::InvalidInput,
                                       "planned image rgb24 buffer size mismatch");
          return false;
        }
        if (cfg.include_timestamps && img.timestamp_ms >= 0) {
          append_text("[t=" + ingest_detail::format_double_fixed(
                                  static_cast<double>(img.timestamp_ms) / 1000.0, 2) +
                      "s]");
        }
        prompt.append("<|image|>");
        raw_slots.push_back({&it, &bundle});
        if (cfg.include_pdf_page_text && bundle.source_kind == IngestSourceKind::Pdf &&
            pdf_page_cursor < bundle.pdf_page_texts.size() &&
            !bundle.pdf_page_texts[pdf_page_cursor].empty()) {
          const std::string safe_text =
              ingest_detail::sanitize_untrusted_mm_delimiters(bundle.pdf_page_texts[pdf_page_cursor]);
          append_text("\n[page " + std::to_string(pdf_page_cursor + 1u) + " text]\n" +
                      safe_text + "\n");
        }
        ++pdf_page_cursor;
      } else if (it.kind == BundleItemKind::Audio) {
        const auto& aud = it.audio;
        if (aud.mono_f32.empty() || aud.sample_rate < 4000u || aud.sample_rate > 192000u) {
          status = IngestStatus::Error(IngestErrorCode::InvalidInput,
                                       "planned audio item is empty or has invalid sample_rate");
          return false;
        }
        prompt.append("<|audio|>");
        raw_slots.push_back({&it, &bundle});
      }
    }
  }
  append_text(suffix_text);

  uint64_t text_tokens_64 = 0ull;
  for (const auto& piece : text_pieces) {
    text_tokens_64 = ingest_detail::saturating_add_u64(text_tokens_64, count_tokens(piece));
  }

  // Build candidate visual token tiers from initial_visual_soft_tokens downward.
  std::vector<uint32_t> candidate_tiers;
  candidate_tiers.push_back(cfg.initial_visual_soft_tokens);
  if (cfg.allow_visual_downshift) {
    for (auto it = kGemma4VisualSoftTokenTiers.rbegin();
         it != kGemma4VisualSoftTokenTiers.rend(); ++it) {
      if (*it < cfg.initial_visual_soft_tokens) {
        candidate_tiers.push_back(*it);
      }
    }
  }

  const auto audio_params_sha = cfg.audio_cfg.sha256();
  std::vector<uint32_t> tried_tiers;
  uint64_t last_total_tokens_64 = 0ull;

  for (size_t ti = 0; ti < candidate_tiers.size(); ++ti) {
    const uint32_t tier = candidate_tiers[ti];
    tried_tiers.push_back(tier);

    VisionPreprocConfig vcfg = cfg.vision_cfg;
    vcfg.target_output_length = tier;
    const auto vision_params_sha = vcfg.sha256();

    uint64_t image_span_tokens_64 = 0ull;
    uint64_t audio_span_tokens_64 = 0ull;
    uint32_t image_count = 0u;
    uint32_t audio_count = 0u;
    std::vector<PlannedMediaItem> items;
    std::vector<MediaKind> kinds;
    items.reserve(raw_slots.size());
    kinds.reserve(raw_slots.size());

    for (const auto& slot : raw_slots) {
      PlannedMediaItem pm;
      if (slot.item->kind == BundleItemKind::Image) {
        const auto& img = slot.item->image;
        uint32_t gw = 0u, gh = 0u;
        detail::compute_aspect_grid(img.width, img.height, vcfg, gw, gh);
        const uint32_t soft = gw * gh;
        pm.kind = MediaKind::Image;
        pm.target_soft_tokens = tier;
        pm.planned_soft_tokens = soft;
        pm.span_tokens = soft + 2u;  // boi + soft + eoi
        pm.content_sha256 = img.content_sha256;
        pm.preproc_params_sha256 = vision_params_sha;
        pm.timestamp_ms = img.timestamp_ms;
        pm.source_index = slot.item->source_index;
        image_span_tokens_64 =
            ingest_detail::saturating_add_u64(image_span_tokens_64, pm.span_tokens);
        ++image_count;
        kinds.push_back(MediaKind::Image);
      } else {
        const auto& aud = slot.item->audio;
        const uint32_t soft = ingest_detail::estimate_audio_soft_tokens(
            aud.mono_f32.size(), aud.sample_rate, cfg.audio_cfg);
        if (soft == 0u) {
          status = IngestStatus::Error(IngestErrorCode::InvalidInput,
                                       "planned audio item produces 0 soft tokens");
          return false;
        }
        pm.kind = MediaKind::Audio;
        pm.target_soft_tokens = soft;
        pm.planned_soft_tokens = soft;
        pm.span_tokens = soft + 2u;  // boa + soft + eoa
        pm.content_sha256 = aud.content_sha256;
        pm.preproc_params_sha256 = audio_params_sha;
        pm.timestamp_ms = aud.start_ms;
        pm.source_index = slot.item->source_index;
        audio_span_tokens_64 =
            ingest_detail::saturating_add_u64(audio_span_tokens_64, pm.span_tokens);
        ++audio_count;
        kinds.push_back(MediaKind::Audio);
      }
      items.push_back(std::move(pm));
    }

    const uint64_t total_tokens_64 = ingest_detail::saturating_add_u64(
        text_tokens_64,
        ingest_detail::saturating_add_u64(image_span_tokens_64, audio_span_tokens_64));
    last_total_tokens_64 = total_tokens_64;

    if (total_tokens_64 <= static_cast<uint64_t>(effective_max_seq)) {
      // Materialize payloads only for the winning tier.
      for (size_t i = 0; i < raw_slots.size(); ++i) {
        items[i].payload = (raw_slots[i].item->kind == BundleItemKind::Image)
                               ? raw_slots[i].item->image.to_media_payload()
                               : raw_slots[i].item->audio.to_media_payload();
      }

      // Verify placeholder parity against Teamwork's exact Gemma-4 splitter.
      std::vector<std::string_view> segs;
      int split_http = 200;
      std::string split_err;
      if (!split_prompt_media_placeholders(prompt, kinds, segs, split_http, split_err)) {
        status = IngestStatus::Error(IngestErrorCode::InvalidInput, split_err, split_http);
        return false;
      }

      out.interleaved_prompt = std::move(prompt);
      out.media_kinds = std::move(kinds);
      out.planned_items = std::move(items);
      out.telemetry.requested_visual_soft_tokens = cfg.initial_visual_soft_tokens;
      out.telemetry.selected_visual_soft_tokens = tier;
      out.telemetry.downshifted = (ti > 0u);
      out.telemetry.downshift_steps = static_cast<uint32_t>(ti);
      out.telemetry.downshift_history = std::move(tried_tiers);
      out.telemetry.text_tokens = ingest_detail::clamp_u64_to_u32(text_tokens_64);
      out.telemetry.image_span_tokens = ingest_detail::clamp_u64_to_u32(image_span_tokens_64);
      out.telemetry.audio_span_tokens = ingest_detail::clamp_u64_to_u32(audio_span_tokens_64);
      out.telemetry.total_tokens = ingest_detail::clamp_u64_to_u32(total_tokens_64);
      out.telemetry.max_seq = cfg.max_seq;
      out.telemetry.effective_max_seq = effective_max_seq;
      out.telemetry.image_count = image_count;
      out.telemetry.audio_count = audio_count;
      status = IngestStatus::OkStatus();
      return true;
    }
  }

  out.telemetry.requested_visual_soft_tokens = cfg.initial_visual_soft_tokens;
  out.telemetry.selected_visual_soft_tokens = candidate_tiers.back();
  out.telemetry.downshifted = (candidate_tiers.size() > 1u);
  out.telemetry.downshift_steps = static_cast<uint32_t>(candidate_tiers.size() - 1u);
  out.telemetry.downshift_history = std::move(tried_tiers);
  out.telemetry.text_tokens = ingest_detail::clamp_u64_to_u32(text_tokens_64);
  out.telemetry.total_tokens = ingest_detail::clamp_u64_to_u32(last_total_tokens_64);
  out.telemetry.max_seq = cfg.max_seq;
  out.telemetry.effective_max_seq = effective_max_seq;

  status = IngestStatus::Error(
      IngestErrorCode::TokenBudgetExceeded,
      "multimodal sequence (" + std::to_string(last_total_tokens_64) +
          " tokens at visual tier " + std::to_string(candidate_tiers.back()) +
          ") exceeds max_seq budget (" + std::to_string(effective_max_seq) + ")");
  return false;
}

[[nodiscard]] inline bool plan_interleaved_mm_sequence(
    const MediaBundle& bundle,
    std::string_view prefix_text,
    std::string_view suffix_text,
    const InterleavedPlanConfig& cfg,
    InterleavedMmPlan& out,
    IngestStatus& status) {
  return plan_interleaved_mm_sequence(std::span<const MediaBundle>(&bundle, 1u),
                                      prefix_text, suffix_text, cfg, out, status);
}

// ---------------------------------------------------------------------------
// 11. HTTP JSON Media Ingest Helper (Ready for ~20-Line Server Wiring)
// ---------------------------------------------------------------------------

inline constexpr size_t kMaxHttpMediaItems = 32u;

namespace ingest_detail {

[[nodiscard]] inline bool parse_optional_json_int_range(
    const JsonValue& obj,
    const char* key,
    size_t idx,
    int64_t min_v,
    int64_t max_v,
    std::optional<int64_t>& out,
    IngestStatus& status) {
  out = std::nullopt;
  const JsonValue* v = obj.get(key);
  if (!v || v->is_null()) return true;
  const double* d = v->as_number();
  if (!d) {
    status = IngestStatus::Error(
        IngestErrorCode::InvalidInput,
        "media[" + std::to_string(idx) + "] '" + key + "' must be an integer");
    return false;
  }
  constexpr double kMaxExactInt = 9007199254740992.0;  // 2^53
  if (!std::isfinite(*d) || std::floor(*d) != *d || *d < -kMaxExactInt || *d > kMaxExactInt) {
    status = IngestStatus::Error(
        IngestErrorCode::InvalidInput,
        "media[" + std::to_string(idx) + "] '" + key + "' must be a finite exact integer");
    return false;
  }
  const int64_t iv = static_cast<int64_t>(*d);
  if (iv < min_v || iv > max_v) {
    status = IngestStatus::Error(
        IngestErrorCode::BoundsExceeded,
        "media[" + std::to_string(idx) + "] '" + key + "' out of range [" +
            std::to_string(min_v) + ", " + std::to_string(max_v) + "]");
    return false;
  }
  out = iv;
  return true;
}

[[nodiscard]] inline bool parse_optional_json_double(
    const JsonValue& obj,
    const char* key,
    size_t idx,
    std::optional<double>& out,
    IngestStatus& status) {
  out = std::nullopt;
  const JsonValue* v = obj.get(key);
  if (!v || v->is_null()) return true;
  const double* d = v->as_number();
  if (!d || !std::isfinite(*d)) {
    status = IngestStatus::Error(
        IngestErrorCode::InvalidInput,
        "media[" + std::to_string(idx) + "] '" + key + "' must be a finite number");
    return false;
  }
  out = *d;
  return true;
}

[[nodiscard]] inline bool parse_optional_json_bool(
    const JsonValue& obj,
    const char* key,
    size_t idx,
    std::optional<bool>& out,
    IngestStatus& status) {
  out = std::nullopt;
  const JsonValue* v = obj.get(key);
  if (!v || v->is_null()) return true;
  const bool* b = v->as_bool();
  if (!b) {
    status = IngestStatus::Error(
        IngestErrorCode::InvalidInput,
        "media[" + std::to_string(idx) + "] '" + key + "' must be a boolean");
    return false;
  }
  out = *b;
  return true;
}

[[nodiscard]] inline bool parse_optional_json_string(
    const JsonValue& obj,
    const char* key,
    size_t idx,
    std::optional<std::string_view>& out,
    IngestStatus& status) {
  out = std::nullopt;
  const JsonValue* v = obj.get(key);
  if (!v || v->is_null()) return true;
  const std::string* s = v->as_string();
  if (!s) {
    status = IngestStatus::Error(
        IngestErrorCode::InvalidInput,
        "media[" + std::to_string(idx) + "] '" + key + "' must be a string");
    return false;
  }
  out = std::string_view(*s);
  return true;
}

}  // namespace ingest_detail

struct HttpMediaIngestResult {
  std::vector<MediaBundle> bundles;
  std::vector<MediaInputPayload> payloads;
  std::vector<MediaKind> kinds_order;
  std::vector<uint32_t> target_soft_tokens;
  std::string prompt_markers;  // concatenated "<|image|>" / "<|audio|>" in exact payload order
  size_t total_decoded_bytes{0};
};

[[nodiscard]] inline bool ingest_http_media_object_json(
    const JsonValue& item,
    size_t idx,
    const IngestLimits& default_limits,
    const IngestToolRegistry& tools,
    MediaBundle& out_bundle,
    IngestStatus& status,
    size_t* out_decoded_bytes = nullptr) {
  if (out_decoded_bytes) *out_decoded_bytes = 0u;
  if (!item.as_object()) {
    status = IngestStatus::Error(IngestErrorCode::InvalidInput,
                                 "media[" + std::to_string(idx) + "] must be a JSON object");
    return false;
  }

  std::optional<std::string_view> type_sv, mod_sv;
  if (!ingest_detail::parse_optional_json_string(item, "type", idx, type_sv, status) ||
      !ingest_detail::parse_optional_json_string(item, "modality", idx, mod_sv, status)) {
    return false;
  }
  if (!type_sv) type_sv = mod_sv;
  if (!type_sv || type_sv->empty()) {
    status = IngestStatus::Error(
        IngestErrorCode::InvalidInput,
        "media[" + std::to_string(idx) + "] missing 'type' (image|audio|video|pdf)");
    return false;
  }
  const std::string kind_s = detail::ascii_lower(*type_sv);

  std::optional<std::string_view> fmt_sv, mime_sv, enc_sv;
  if (!ingest_detail::parse_optional_json_string(item, "format", idx, fmt_sv, status) ||
      !ingest_detail::parse_optional_json_string(item, "mime_type", idx, mime_sv, status) ||
      !ingest_detail::parse_optional_json_string(item, "encoding", idx, enc_sv, status)) {
    return false;
  }
  if (!fmt_sv) fmt_sv = mime_sv;
  if (!fmt_sv) fmt_sv = enc_sv;
  std::string fmt = fmt_sv ? detail::ascii_lower(*fmt_sv) : std::string("auto");

  std::optional<std::string_view> data_sv, b64_sv;
  if (!ingest_detail::parse_optional_json_string(item, "data", idx, data_sv, status) ||
      !ingest_detail::parse_optional_json_string(item, "base64", idx, b64_sv, status)) {
    return false;
  }
  if (!data_sv) data_sv = b64_sv;
  if (!data_sv || data_sv->empty()) {
    status = IngestStatus::Error(
        IngestErrorCode::InvalidInput,
        "media[" + std::to_string(idx) + "] missing non-empty 'data' base64 string");
    return false;
  }

  IngestLimits lim = default_limits;
  std::optional<double> fps_opt;
  std::optional<int64_t> mf_opt, mp_opt, fst_opt;
  std::optional<bool> inc_aud_opt, ext_txt_opt;
  if (!ingest_detail::parse_optional_json_double(item, "fps", idx, fps_opt, status) ||
      !ingest_detail::parse_optional_json_int_range(
          item, "max_frames", idx, 1, static_cast<int64_t>(IngestLimits::kHardMaxVideoFrames),
          mf_opt, status) ||
      !ingest_detail::parse_optional_json_int_range(
          item, "max_pages", idx, 1, static_cast<int64_t>(IngestLimits::kHardMaxPdfPages),
          mp_opt, status) ||
      !ingest_detail::parse_optional_json_int_range(
          item, "frame_soft_tokens", idx, 70, 1120, fst_opt, status) ||
      !ingest_detail::parse_optional_json_bool(item, "include_audio", idx, inc_aud_opt, status) ||
      !ingest_detail::parse_optional_json_bool(item, "extract_text", idx, ext_txt_opt, status)) {
    return false;
  }
  if (fps_opt) lim.default_fps = *fps_opt;
  if (mf_opt) lim.max_video_frames = static_cast<uint32_t>(*mf_opt);
  if (mp_opt) lim.max_pdf_pages = static_cast<uint32_t>(*mp_opt);
  if (fst_opt) {
    const uint32_t fst_u = static_cast<uint32_t>(*fst_opt);
    if (!is_valid_visual_soft_tokens(fst_u)) {
      status = IngestStatus::Error(
          IngestErrorCode::InvalidInput,
          "media[" + std::to_string(idx) + "] frame_soft_tokens must be in {70,140,280,560,1120}");
      return false;
    }
    lim.frame_soft_tokens = fst_u;
    lim.image_soft_tokens = fst_u;
  }
  if (inc_aud_opt) lim.extract_video_audio = *inc_aud_opt;
  if (ext_txt_opt) lim.extract_pdf_text = *ext_txt_opt;
  if (!lim.validate(status)) return false;

  std::string detected_mime;
  std::vector<uint8_t> raw_bytes;
  if (!decode_ingest_data_uri_or_base64(*data_sv, detected_mime, raw_bytes, status, lim.max_bytes)) {
    status.message = "media[" + std::to_string(idx) + "]: " + status.message;
    return false;
  }
  if (out_decoded_bytes) *out_decoded_bytes = raw_bytes.size();
  if ((fmt == "auto" || fmt.empty()) && !detected_mime.empty()) {
    fmt = detected_mime;
  }

  if (kind_s == "image") {
    std::optional<int64_t> wv, hv;
    if (!ingest_detail::parse_optional_json_int_range(
            item, "width", idx, 1, static_cast<int64_t>(kMaxImageDim), wv, status) ||
        !ingest_detail::parse_optional_json_int_range(
            item, "height", idx, 1, static_cast<int64_t>(kMaxImageDim), hv, status)) {
      return false;
    }
    const uint32_t w = wv ? static_cast<uint32_t>(*wv) : 0u;
    const uint32_t h = hv ? static_cast<uint32_t>(*hv) : 0u;
    return ingest_image(raw_bytes, fmt, lim, tools, out_bundle, status, w, h);
  }
  if (kind_s == "audio") {
    std::optional<int64_t> srv;
    if (!ingest_detail::parse_optional_json_int_range(
            item, "sample_rate", idx, 4000, 192000, srv, status)) {
      return false;
    }
    const uint32_t sr = srv ? static_cast<uint32_t>(*srv) : kAudioSampleRate;
    return ingest_audio(raw_bytes, fmt, lim, tools, out_bundle, status, sr);
  }
  if (kind_s == "video") {
    return ingest_video(raw_bytes, fmt, lim, tools, out_bundle, status);
  }
  if (kind_s == "pdf" || kind_s == "document") {
    return ingest_pdf(raw_bytes, lim, tools, out_bundle, status);
  }

  status = IngestStatus::Error(IngestErrorCode::UnsupportedCodec,
                               "unsupported media type: " + kind_s);
  return false;
}

[[nodiscard]] inline bool ingest_http_media_json(
    const JsonValue& json_val,
    const IngestLimits& default_limits,
    const IngestToolRegistry& tools,
    HttpMediaIngestResult& out,
    IngestStatus& status) {
  out = HttpMediaIngestResult{};
  if (!default_limits.validate(status)) return false;

  auto append_bundle = [&](MediaBundle&& b, size_t item_bytes) {
    out.total_decoded_bytes += item_bytes;
    for (const auto& it : b.items) {
      if (it.kind == BundleItemKind::Image) {
        out.payloads.push_back(it.image.to_media_payload());
        out.kinds_order.push_back(MediaKind::Image);
        out.target_soft_tokens.push_back(it.image.target_soft_tokens);
        out.prompt_markers += "<|image|>";
      } else if (it.kind == BundleItemKind::Audio) {
        out.payloads.push_back(it.audio.to_media_payload());
        out.kinds_order.push_back(MediaKind::Audio);
        out.target_soft_tokens.push_back(0u);
        out.prompt_markers += "<|audio|>";
      }
    }
    out.bundles.push_back(std::move(b));
  };

  if (json_val.as_object()) {
    MediaBundle b;
    size_t dec_bytes = 0u;
    if (!ingest_http_media_object_json(json_val, 0u, default_limits, tools, b, status,
                                       &dec_bytes)) {
      return false;
    }
    append_bundle(std::move(b), dec_bytes);
    status = IngestStatus::OkStatus();
    return true;
  }
  if (const auto* arr = json_val.as_array()) {
    if (arr->size() > kMaxHttpMediaItems) {
      status = IngestStatus::Error(
          IngestErrorCode::BoundsExceeded,
          "media array length (" + std::to_string(arr->size()) +
              ") exceeds kMaxHttpMediaItems (" + std::to_string(kMaxHttpMediaItems) + ")");
      return false;
    }
    for (size_t i = 0; i < arr->size(); ++i) {
      if (out.total_decoded_bytes >= default_limits.max_bytes) {
        status = IngestStatus::Error(
            IngestErrorCode::BoundsExceeded,
            "cumulative decoded media bytes exceeded IngestLimits.max_bytes");
        return false;
      }
      IngestLimits item_lim = default_limits;
      item_lim.max_bytes = default_limits.max_bytes - out.total_decoded_bytes;
      MediaBundle b;
      size_t dec_bytes = 0u;
      if (!ingest_http_media_object_json((*arr)[i], i, item_lim, tools, b, status, &dec_bytes)) {
        return false;
      }
      append_bundle(std::move(b), dec_bytes);
    }
    status = IngestStatus::OkStatus();
    return true;
  }

  status = IngestStatus::Error(IngestErrorCode::InvalidInput,
                               "expected JSON media object or array");
  return false;
}

}  // namespace kps::keel::gemma4
