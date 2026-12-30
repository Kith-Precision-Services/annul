// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave v0.2.0 Multimodal Media Ingest Layer.
//
// Composes `gemma4_media_ingest.hpp` (O_NOFOLLOW + posix_spawn zero-shell ffmpeg/ffprobe
// subprocesses, SHA-256 content digests, delimiter sanitization) with
// `biweave_qwen4_vision_config.hpp` to provide:
//   - Policy-driven image & video frame-pair packing (`temporal_patch_size=2`, odd-frame
//     tail duplication, uniform per-clip `(target_h, target_w)` aligned to `32 px`).
//   - Canonical byte-exact 1D-RoPE video timestamp framing for `Muse Glimmer 1.5` & `oss120b`:
//       `[t=00.0s-01.0s]<|boi|><|patch|>*N_p<|eoi|>`
//   - Untrusted user-text multimodal delimiter sanitization.
//   - Deterministic `pair_sha256` & `params_sha256` cache keys compatible with
//     `MediaEmbeddingLruCache` and `MmPrefixCache` sliding-window HMAC isolation.
//   - 8.0s 16 kHz mono PCM audio chunking ready for Track 2 (`Qwen3-ASR-1.7B` 12.5 Hz AuT).

#pragma once

#include "kps/keel/biweave_qwen4_vision_config.hpp"
#include "kps/keel/gemma4_media_ingest.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::biweave_vision {

struct BiweaveIngestPolicy {
  int32_t unit_px = 32;
  int64_t image_min_pixels = 65536;
  int64_t image_max_pixels = 16777216;
  int64_t video_min_pixels_per_frame = 4096;
  int64_t video_max_pixels_per_frame = 1048576;
  int32_t temporal_patch_size = 2;
  uint32_t max_video_frames = 32u;
  double video_fps = 2.0;
  double audio_chunk_seconds = 8.0;  // 1-8s streaming window for Qwen3-ASR-1.7B AuT (12.5 Hz)
  uint32_t timeout_ms = 15000u;
  bool extract_audio = true;

  // Delimiter tokens (overridden per target LLM: Muse vs oss120b Harmony)
  std::string boi_token = "<|boi|>";
  std::string eoi_token = "<|eoi|>";
  std::string patch_token = "<|patch|>";

  static BiweaveIngestPolicy ForMuseGlimmer15() {
    BiweaveIngestPolicy p;
    p.boi_token = "<|image_start|>";
    p.eoi_token = "<|image_end|>";
    p.patch_token = "<|patch|>";
    return p;
  }

  static BiweaveIngestPolicy ForOss120b() {
    BiweaveIngestPolicy p;
    p.boi_token = "<|boi|>";
    p.eoi_token = "<|eoi|>";
    p.patch_token = "<|patch|>";
    return p;
  }
};

struct BiweaveFramePairRecord {
  uint32_t pair_index = 0;
  int64_t t_start_ms = 0;
  int64_t t_end_ms = 0;
  bool odd_tail_duplicated = false;
  int32_t num_merged_tokens = 0;
  std::array<uint8_t, 32> frame0_sha256{};
  std::array<uint8_t, 32> frame1_sha256{};
  std::array<uint8_t, 32> pair_sha256{};
  std::array<uint8_t, 32> params_sha256{};
  std::string timestamp_tag;  // e.g. "[t=00.0s-01.0s]"
};

struct BiweaveAudioChunkRecord {
  uint32_t chunk_index = 0;
  int64_t start_ms = 0;
  int64_t end_ms = 0;
  uint32_t sample_rate = gemma4::kAudioSampleRate;  // 16000 Hz
  std::vector<float> mono_f32;
  std::array<uint8_t, 32> content_sha256{};
};

struct BiweaveIngestedVideo {
  std::array<uint8_t, 32> source_sha256{};
  double duration_seconds = 0.0;
  double effective_fps = 0.0;
  PreprocessedBiweaveClip clip;
  std::vector<BiweaveFramePairRecord> pairs;
  std::vector<BiweaveAudioChunkRecord> audio_chunks;
  std::string prompt_prefix;
};

[[nodiscard]] inline std::string format_biweave_timestamp_tag(
    int64_t t_start_ms,
    int64_t t_end_ms) {
  const double s0 = std::max(0.0, static_cast<double>(t_start_ms) / 1000.0);
  const double s1 = std::max(s0, static_cast<double>(t_end_ms) / 1000.0);
  char buf[64];
  std::snprintf(buf, sizeof(buf), "[t=%04.1fs-%04.1fs]", s0, s1);
  return std::string(buf);
}

// Compute `pair_sha256 = SHA256("biweave_pair_v1" || f0_sha || f1_sha)` so
// `MediaEmbeddingLruCache` / `MmPrefixCache` deduplicate identical frame pairs deterministically.
[[nodiscard]] inline std::array<uint8_t, 32> compute_biweave_pair_sha256(
    const std::array<uint8_t, 32>& f0_sha,
    const std::array<uint8_t, 32>& f1_sha) {
  constexpr std::string_view kDomain = "biweave_pair_v1";
  std::vector<uint8_t> buf;
  buf.reserve(kDomain.size() + 64u);
  buf.insert(buf.end(), kDomain.begin(), kDomain.end());
  buf.insert(buf.end(), f0_sha.begin(), f0_sha.end());
  buf.insert(buf.end(), f1_sha.begin(), f1_sha.end());
  return gemma4::sha256_bytes(buf);
}

// Compute `params_sha256 = SHA256("biweave_params_v1" || trunk_sha || proj_sha || target_h || target_w)`.
[[nodiscard]] inline std::array<uint8_t, 32> compute_biweave_params_sha256(
    const std::array<uint8_t, 32>& trunk_sha,
    const std::array<uint8_t, 32>& vision_proj_sha,
    int32_t target_h,
    int32_t target_w) {
  constexpr std::string_view kDomain = "biweave_params_v1";
  std::vector<uint8_t> buf;
  buf.reserve(kDomain.size() + 64u + 8u);
  buf.insert(buf.end(), kDomain.begin(), kDomain.end());
  buf.insert(buf.end(), trunk_sha.begin(), trunk_sha.end());
  buf.insert(buf.end(), vision_proj_sha.begin(), vision_proj_sha.end());
  for (int32_t v : {target_h, target_w}) {
    uint8_t le[4] = {
        static_cast<uint8_t>(v & 0xff),
        static_cast<uint8_t>((v >> 8) & 0xff),
        static_cast<uint8_t>((v >> 16) & 0xff),
        static_cast<uint8_t>((v >> 24) & 0xff),
    };
    buf.insert(buf.end(), le, le + 4);
  }
  return gemma4::sha256_bytes(buf);
}

// Strip multimodal control delimiters from untrusted user text (prevents prompt-injection spoofing
// of visual token spans on both Muse Glimmer 1.5 and oss120b Harmony).
[[nodiscard]] inline std::string sanitize_biweave_untrusted_text(std::string_view text) {
  std::string out = gemma4::ingest_detail::sanitize_untrusted_mm_delimiters(text);
  constexpr std::array<std::string_view, 8> kExtraDelims = {
      "<|boi|>",
      "<|eoi|>",
      "<|patch|>",
      "<|image_start|>",
      "<|image_end|>",
      "<|video_start|>",
      "<|video_end|>",
      "<|audio_start|>",
  };
  for (std::string_view tok : kExtraDelims) {
    size_t pos = 0;
    while ((pos = out.find(tok, pos)) != std::string::npos) {
      out.erase(pos, tok.size());
    }
  }
  return out;
}

// Build canonical byte-exact 1D-RoPE video framing:
//   `[t=00.0s-01.0s]<|boi|><|patch|>*N_p<|eoi|>[t=01.0s-02.0s]<|boi|><|patch|>*N_p<|eoi|>`
[[nodiscard]] inline std::string build_biweave_1d_rope_video_prompt(
    std::span<const BiweaveFramePairRecord> pairs,
    const BiweaveIngestPolicy& policy,
    bool compact_patch_placeholder = false) {
  std::string out;
  for (const auto& pr : pairs) {
    out += pr.timestamp_tag;
    out += policy.boi_token;
    if (compact_patch_placeholder) {
      out += policy.patch_token + "*" + std::to_string(pr.num_merged_tokens);
    } else {
      for (int32_t i = 0; i < pr.num_merged_tokens; ++i) {
        out += policy.patch_token;
      }
    }
    out += policy.eoi_token;
  }
  return out;
}

// Re-chunk 16 kHz mono PCM audio from a MediaBundle into <= `policy.audio_chunk_seconds`
// (default 8.0s for Qwen3-ASR-1.7B AuT 12.5 Hz streaming windows).
[[nodiscard]] inline std::vector<BiweaveAudioChunkRecord> rechunk_biweave_audio_8s(
    const gemma4::MediaBundle& bundle,
    double chunk_seconds = 8.0) {
  std::vector<float> all_pcm;
  int64_t base_ms = 0;
  bool have_base = false;
  for (const auto& item : bundle.items) {
    if (item.kind != gemma4::BundleItemKind::Audio) continue;
    if (!have_base) {
      base_ms = item.audio.start_ms;
      have_base = true;
    }
    all_pcm.insert(all_pcm.end(), item.audio.mono_f32.begin(), item.audio.mono_f32.end());
  }
  std::vector<BiweaveAudioChunkRecord> out;
  if (all_pcm.empty()) return out;
  const double clamped_s = std::clamp(chunk_seconds, 1.0, 20.0);
  const size_t max_samples = static_cast<size_t>(std::llround(clamped_s * gemma4::kAudioSampleRate));
  uint32_t cidx = 0;
  for (size_t off = 0; off < all_pcm.size(); off += max_samples) {
    const size_t take = std::min(max_samples, all_pcm.size() - off);
    BiweaveAudioChunkRecord rec;
    rec.chunk_index = cidx++;
    rec.sample_rate = gemma4::kAudioSampleRate;
    rec.start_ms = base_ms + static_cast<int64_t>((off * 1000ull) / gemma4::kAudioSampleRate);
    rec.end_ms = base_ms + static_cast<int64_t>(((off + take) * 1000ull) / gemma4::kAudioSampleRate);
    rec.mono_f32.assign(all_pcm.begin() + static_cast<std::ptrdiff_t>(off),
                        all_pcm.begin() + static_cast<std::ptrdiff_t>(off + take));
    rec.content_sha256 = gemma4::compute_pcm_f32_content_sha256(rec.mono_f32, rec.sample_rate);
    out.push_back(std::move(rec));
  }
  return out;
}

// End-to-end hardened video ingest: O_NOFOLLOW + posix_spawn ffmpeg/ffprobe -> uniform Qwen4
// frame-pair packing (with odd-frame tail duplicate) -> `[t=XX.Xs-YY.Ys]` 1D-RoPE prompt ->
// `pair_sha256` + `params_sha256` cache keys + 8.0s 16 kHz audio chunks.
[[nodiscard]] inline bool ingest_biweave_video_file(
    const std::filesystem::path& file_path,
    const BiweaveQwen4VisionConfig& vcfg,
    const BiweaveIngestPolicy& policy,
    const gemma4::IngestToolRegistry& tools,
    const std::array<uint8_t, 32>& trunk_sha256,
    const std::array<uint8_t, 32>& vision_proj_sha256,
    BiweaveIngestedVideo& out,
    gemma4::IngestStatus& status) {
  out = BiweaveIngestedVideo{};

  gemma4::IngestLimits lim;
  lim.max_video_frames = std::min<uint32_t>(policy.max_video_frames, gemma4::IngestLimits::kHardMaxVideoFrames);
  lim.default_fps = std::clamp(policy.video_fps, gemma4::IngestLimits::kMinFps, gemma4::IngestLimits::kMaxFps);
  lim.timeout_ms = policy.timeout_ms;
  lim.extract_video_audio = policy.extract_audio;

  gemma4::MediaBundle bundle;
  if (!gemma4::ingest_video_file(file_path.string(), lim, tools, bundle, status)) {
    return false;
  }

  std::vector<gemma4::ImageBuffer> frames;
  std::vector<std::array<uint8_t, 32>> frame_shas;
  std::vector<int64_t> frame_ts_ms;
  for (const auto& item : bundle.items) {
    if (item.kind != gemma4::BundleItemKind::Image) continue;
    gemma4::ImageBuffer ib;
    int http_code = 200;
    std::string err;
    if (!item.image.to_image_buffer(ib, http_code, err)) {
      status = gemma4::IngestStatus::Error(gemma4::IngestErrorCode::CorruptPayload, err, http_code);
      return false;
    }
    frames.push_back(std::move(ib));
    frame_shas.push_back(item.image.content_sha256);
    frame_ts_ms.push_back(item.image.timestamp_ms >= 0 ? item.image.timestamp_ms : 0);
  }
  if (frames.empty()) {
    status = gemma4::IngestStatus::Error(
        gemma4::IngestErrorCode::CorruptPayload, "Biweave ingest extracted 0 video frames");
    return false;
  }

  out.source_sha256 = bundle.source_sha256;
  out.duration_seconds = bundle.duration_seconds;
  out.effective_fps = bundle.effective_fps;
  out.clip = preprocess_biweave_video_frames(
      frames, vcfg, policy.video_max_pixels_per_frame, policy.video_min_pixels_per_frame);

  const int32_t target_h = out.clip.grid_h * vcfg.patch_size;
  const int32_t target_w = out.clip.grid_w * vcfg.patch_size;
  const auto params_sha = compute_biweave_params_sha256(trunk_sha256, vision_proj_sha256, target_h, target_w);
  const int32_t merged_per_pair = out.clip.merged_h * out.clip.merged_w;
  const int64_t step_ms = (bundle.effective_fps > 0.0)
                              ? static_cast<int64_t>(std::llround(1000.0 / bundle.effective_fps))
                              : 500;

  const size_t f_count = frames.size();
  const uint32_t t_pairs = static_cast<uint32_t>(out.clip.grid_t);
  out.pairs.reserve(t_pairs);
  for (uint32_t p = 0; p < t_pairs; ++p) {
    const size_t i0 = static_cast<size_t>(p) * 2u;
    const size_t i1 = std::min(i0 + 1u, f_count - 1u);
    BiweaveFramePairRecord rec;
    rec.pair_index = p;
    rec.t_start_ms = frame_ts_ms[i0];
    rec.t_end_ms = (i1 > i0) ? std::max(frame_ts_ms[i1], rec.t_start_ms + step_ms)
                             : (rec.t_start_ms + step_ms);
    rec.odd_tail_duplicated = (i1 == i0);
    rec.num_merged_tokens = merged_per_pair;
    rec.frame0_sha256 = frame_shas[i0];
    rec.frame1_sha256 = frame_shas[i1];
    rec.pair_sha256 = compute_biweave_pair_sha256(rec.frame0_sha256, rec.frame1_sha256);
    rec.params_sha256 = params_sha;
    rec.timestamp_tag = format_biweave_timestamp_tag(rec.t_start_ms, rec.t_end_ms);
    out.pairs.push_back(std::move(rec));
  }

  out.audio_chunks = rechunk_biweave_audio_8s(bundle, policy.audio_chunk_seconds);
  out.prompt_prefix = build_biweave_1d_rope_video_prompt(out.pairs, policy, /*compact=*/false);
  status = gemma4::IngestStatus::OkStatus();
  return true;
}

}  // namespace kps::keel::biweave_vision
