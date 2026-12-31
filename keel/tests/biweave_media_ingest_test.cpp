// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Biweave v0.2.0 Multimodal Media Ingest Tests:
//   - Byte-exact 1D-RoPE timestamp prompt formatting (`[t=00.0s-01.0s]<|boi|>...<|eoi|>`)
//   - Untrusted user-text multimodal delimiter sanitization
//   - Deterministic pair_sha256 & params_sha256 cache keys
//   - 8.0s 16 kHz audio re-chunking (Qwen3-ASR-1.7B 12.5 Hz AuT window)
//   - Live FFmpeg MP4 video+audio ingest test (when ffmpeg is available on PATH)

#include "kps/keel/biweave_media_ingest.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace bv = kps::keel::biweave_vision;
namespace g4 = kps::keel::gemma4;

static void test_timestamp_prompt_and_sanitization() {
  assert(bv::format_biweave_timestamp_tag(0, 1000) == "[t=00.0s-01.0s]");
  assert(bv::format_biweave_timestamp_tag(12500, 13500) == "[t=12.5s-13.5s]");

  const auto pol_oss = bv::BiweaveIngestPolicy::ForOss120b();
  std::vector<bv::BiweaveFramePairRecord> pairs(2);
  pairs[0].timestamp_tag = "[t=00.0s-01.0s]";
  pairs[0].num_merged_tokens = 3;
  pairs[1].timestamp_tag = "[t=01.0s-02.0s]";
  pairs[1].num_merged_tokens = 3;

  const std::string prompt = bv::build_biweave_1d_rope_video_prompt(pairs, pol_oss, false);
  const std::string expect =
      "[t=00.0s-01.0s]<|boi|><|patch|><|patch|><|patch|><|eoi|>"
      "[t=01.0s-02.0s]<|boi|><|patch|><|patch|><|patch|><|eoi|>";
  assert(prompt == expect);

  const std::string dirty = "Hello <|boi|><|patch|><|image_start|>world<|eoi|><|image_end|>!";
  const std::string clean = bv::sanitize_biweave_untrusted_text(dirty);
  assert(clean.find("<|boi|>") == std::string::npos);
  assert(clean.find("<|patch|>") == std::string::npos);
  assert(clean.find("<|image_start|>") == std::string::npos);
  assert(clean.find("Hello") != std::string::npos && clean.find("world") != std::string::npos);
  std::puts("[PASS] 1D-RoPE timestamp prompt format & untrusted delimiter sanitization");
}

static void test_pair_and_params_cache_keys() {
  std::array<uint8_t, 32> f0{}, f1{}, f2{}, trunk{}, proj{};
  f0[0] = 0x11;
  f1[0] = 0x22;
  f2[0] = 0x33;
  trunk[0] = 0xaa;
  proj[0] = 0xbb;

  const auto k01_a = bv::compute_biweave_pair_sha256(f0, f1);
  const auto k01_b = bv::compute_biweave_pair_sha256(f0, f1);
  const auto k10 = bv::compute_biweave_pair_sha256(f1, f0);
  const auto k02 = bv::compute_biweave_pair_sha256(f0, f2);
  assert(k01_a == k01_b);
  assert(k01_a != k10);  // Temporal order matters for Conv3d!
  assert(k01_a != k02);

  const auto p_a = bv::compute_biweave_params_sha256(trunk, proj, 128, 256);
  const auto p_b = bv::compute_biweave_params_sha256(trunk, proj, 256, 128);
  assert(p_a != p_b);
  std::puts("[PASS] pair_sha256 order-sensitivity & params_sha256 cache keys");
}

static void test_audio_rechunk_8s() {
  g4::MediaBundle b;
  g4::BundleItem item;
  item.kind = g4::BundleItemKind::Audio;
  item.audio.sample_rate = 16000;
  item.audio.start_ms = 0;
  item.audio.end_ms = 18000;
  item.audio.mono_f32.assign(18u * 16000u, 0.25f);  // 18 seconds -> 8s + 8s + 2s
  b.items.push_back(std::move(item));

  const auto chunks = bv::rechunk_biweave_audio_8s(b, 8.0);
  assert(chunks.size() == 3u);
  assert(chunks[0].mono_f32.size() == 8u * 16000u && chunks[0].start_ms == 0 && chunks[0].end_ms == 8000);
  assert(chunks[1].mono_f32.size() == 8u * 16000u && chunks[1].start_ms == 8000 && chunks[1].end_ms == 16000);
  assert(chunks[2].mono_f32.size() == 2u * 16000u && chunks[2].start_ms == 16000 && chunks[2].end_ms == 18000);
  std::puts("[PASS] 8.0s 16 kHz audio re-chunking (18s -> 8s + 8s + 2s)");
}

static void test_live_ffmpeg_video_ingest() {
  const auto tools = g4::IngestToolRegistry::discover();
  if (!tools.has_ffmpeg()) {
    std::puts("[SKIP] ffmpeg not found on PATH — skipping live MP4 video ingest test");
    return;
  }
  const std::filesystem::path mp4 = std::filesystem::temp_directory_path() / "biweave_ingest_test_clip.mp4";
  const std::string gen_cmd =
      "\"" + tools.ffmpeg_path +
      "\" -y -v error -f lavfi -i testsrc2=size=160x96:rate=10:duration=2.5 "
      "-f lavfi -i sine=frequency=440:sample_rate=16000:duration=2.5 "
      "-c:v libx264 -pix_fmt yuv420p -c:a aac -shortest \"" +
      mp4.string() + "\"";
  const int rc = std::system(gen_cmd.c_str());
  assert(rc == 0 && std::filesystem::exists(mp4));

  const auto vcfg = bv::BiweaveQwen4VisionConfig::ForMuseGlimmer15();
  auto policy = bv::BiweaveIngestPolicy::ForMuseGlimmer15();
  policy.video_fps = 2.0;  // 2.5s @ 2fps -> 5 frames (odd -> tests odd-tail duplication -> 3 pairs!)
  policy.video_min_pixels_per_frame = 4096;
  policy.video_max_pixels_per_frame = 16384;

  std::array<uint8_t, 32> trunk_sha{}, proj_sha{};
  trunk_sha[0] = 0x42;
  proj_sha[0] = 0x99;

  bv::BiweaveIngestedVideo ingested;
  g4::IngestStatus status;
  const bool ok = bv::ingest_biweave_video_file(mp4, vcfg, policy, tools, trunk_sha, proj_sha, ingested, status);
  std::filesystem::remove(mp4);
  if (!ok) {
    std::fprintf(stderr, "Live ffmpeg video ingest failed: %s\n", status.message.c_str());
    assert(ok);
  }
  assert(ingested.clip.grid_t >= 2);
  assert(ingested.pairs.size() == static_cast<size_t>(ingested.clip.grid_t));
  assert(ingested.audio_chunks.size() >= 1u);
  assert(ingested.prompt_prefix.find("[t=00.0s-") == 0u);
  assert(ingested.prompt_prefix.find("<|image_start|>") != std::string::npos);
  std::printf("[LIVE PASS] FFmpeg MP4 ingest: source_frames=%d grid_t=%d pairs=%zu audio_chunks=%zu merged_toks=%d\n",
              ingested.clip.source_frames, ingested.clip.grid_t,
              ingested.pairs.size(), ingested.audio_chunks.size(), ingested.clip.num_merged_tokens);
}

int main() {
  test_timestamp_prompt_and_sanitization();
  test_pair_and_params_cache_keys();
  test_audio_rechunk_8s();
  test_live_ffmpeg_video_ingest();
  std::puts("ALL BIWEAVE MEDIA INGEST TESTS PASSED");
  return 0;
}
