// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave v0.2.0 OpenAI-Compatible Multimodal HTTP Parser &
// Harmony Piecewise Scatter Assembler for Hearth / gpt-oss-120b (H=2880, 1D RoPE,
// LearnedGammaRmsNorm calibrated to empirical token_embd Q8_0 p50 RMS=1.747).
//
// Invariants:
//   - Zero-diff text-only fast path: requests without image/audio content parts return
//     `has_media() == false` so stock Harmony tokenization runs byte-identically.
//   - Fixed-point untrusted Harmony + Biweave delimiter sanitization prevents attacker text
//     from forging control delimiters or shifting placeholder row indices.
//   - Piecewise placeholder insertion records exact `(vis_rows, aud_rows)` token indices
//     directly without relying on single-token special BPE IDs in the target vocab.

#pragma once

#include "kps/keel/biweave_media_ingest.hpp"
#include "kps/keel/biweave_qwen4_vision_config.hpp"
#include "kps/keel/gemma4_media_ingest.hpp"
#include "kps/keel/muse_vision_config.hpp"
#include "kps/keel/native_json_wire.hpp"
#include "kps/keel/pixtral_vision_config.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/serve/hearth_harmony.hpp"
#include "kps/serve/tetractys_media_determinists.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace kps::serve {

struct HearthBiweaveParseOptions {
  bool allow_vision = false;
  bool allow_audio = false;
  int32_t vision_max_tokens = 1024;
  bool grounded_vision_facts = false;
  bool grounded_audio_facts = false;
  const kps::keel::biweave::BiweaveModalityBank* modality_bank = nullptr;
};

struct HearthBiweaveMediaSpan {
  bool is_audio = false;
  int32_t num_tokens = 0;
  std::string sentinel;
};

struct HearthBiweavePayload {
  std::vector<kps::keel::biweave_vision::PreprocessedBiweaveClip> clips;
  std::vector<std::vector<float>> audio_chunks;
  std::vector<HearthBiweaveMediaSpan> spans;
  // Rewritten per-message content strings with unique sentinels (only populated when has_media()).
  std::vector<std::string> rewritten_contents;

  [[nodiscard]] bool has_vision() const noexcept { return !clips.empty(); }
  [[nodiscard]] bool has_audio() const noexcept { return !audio_chunks.empty(); }
  [[nodiscard]] bool has_media() const noexcept { return has_vision() || has_audio(); }
};

struct HearthBiweaveTokenizedPrompt {
  std::vector<int32_t> token_ids;
  std::vector<int32_t> vis_rows;
  std::vector<int32_t> aud_rows;
};

// Inspects OpenAI `messages[]` for multimodal content parts (`image_url`, `input_image`, `image`,
// `input_audio`, `audio`). Returns true with `out.has_media() == false` for pure-text requests.
[[nodiscard]] inline bool parse_hearth_biweave_media(
    std::string_view json_body,
    const HearthBiweaveParseOptions& opts,
    HearthBiweavePayload& out,
    std::string& err) {
  namespace jw = kps::keel::native_json_wire;
  out = HearthBiweavePayload{};
  try {
    const auto trimmed = hearth_json::trim_ws(json_body);
    if (!hearth_json::validate_json_object(trimmed)) return true;
    const auto root = jw::object(trimmed);
    auto mit = root.find("messages");
    if (mit == root.end()) return true;
    const auto mraw = hearth_json::trim_ws(mit->second);
    if (mraw.empty() || mraw.front() != '[') return true;
    const auto msgs = jw::array(mraw);

    std::vector<std::string> per_msg(msgs.size());
    bool found_media = false;
    size_t sentinel_seq = 0u;

    for (size_t mi = 0; mi < msgs.size(); ++mi) {
      const auto mf = jw::object(msgs[mi]);
      const std::string role = mf.count("role") ? hearth_json::parse_string(mf.at("role"), "role") : "";
      if (!mf.count("content")) continue;
      const auto craw = hearth_json::trim_ws(mf.at("content"));
      if (craw.empty() || craw == "null") continue;
      if (craw.front() == '"') {
        per_msg[mi] = jw::string(craw);
        continue;
      }
      if (craw.front() != '[') continue;

      const auto parts = jw::array(craw);
      std::string combined;
      for (const auto pv : parts) {
        const auto p = jw::object(pv);
        const std::string ptype =
            (p.count("type") && hearth_json::trim_ws(p.at("type")) != "null")
                ? hearth_json::parse_string(p.at("type"), "content[].type")
                : "text";
        if (ptype == "text" && p.count("text") && hearth_json::trim_ws(p.at("text")) != "null") {
          std::string t = hearth_json::parse_string(p.at("text"), "content[].text");
          if (role == "user" || role == "tool") {
            t = sanitize_harmony_biweave_text(t);
          }
          if (!combined.empty() && !t.empty()) combined.push_back('\n');
          combined += t;
        } else if (ptype == "image_url" || ptype == "input_image" || ptype == "image") {
          if (role != "user" && role != "tool") {
            err = "multimodal image content is only supported for user or tool messages";
            return false;
          }
          if (!opts.allow_vision) {
            err = "Biweave vision model is not loaded on this Hearth server";
            return false;
          }
          std::string url;
          if (auto it = p.find("image_url"); it != p.end() && hearth_json::trim_ws(it->second) != "null") {
            const auto uv = hearth_json::trim_ws(it->second);
            if (!uv.empty() && uv.front() == '"') {
              url = jw::string(uv);
            } else if (!uv.empty() && uv.front() == '{') {
              const auto uo = jw::object(uv);
              if (auto uit = uo.find("url"); uit != uo.end() && hearth_json::trim_ws(uit->second) != "null") {
                url = hearth_json::parse_string(uit->second, "image_url.url");
              }
            }
          } else if (auto uit = p.find("url"); uit != p.end() && hearth_json::trim_ws(uit->second) != "null") {
            url = hearth_json::parse_string(uit->second, "url");
          }
          std::vector<uint8_t> raw_bytes;
          std::string derr;
          if (!kps::keel::pixtral_vision::parse_pixtral_data_uri(url, raw_bytes, derr)) {
            err = derr;
            return false;
          }
          kps::keel::gemma4::ImageBuffer img;
          if (!kps::keel::muse_vision::decode_image_bytes_muse(raw_bytes, img, derr)) {
            err = "failed to decode image: " + derr;
            return false;
          }
          const auto vcfg = kps::keel::biweave_vision::BiweaveQwen4VisionConfig::ForOss120b();
          const int64_t max_px =
              static_cast<int64_t>(std::max<int32_t>(1, opts.vision_max_tokens)) *
              static_cast<int64_t>(vcfg.spatial_unit_px()) *
              static_cast<int64_t>(vcfg.spatial_unit_px());
          auto clip = kps::keel::biweave_vision::preprocess_biweave_image(img, vcfg, max_px);
          if (opts.grounded_vision_facts) {
            const uint32_t idx1 = static_cast<uint32_t>(out.clips.size() + 1u);
            const std::array<uint8_t, 32> zero_sha{};
            const auto vfacts = kps::serve::tetractys::VisualGeometryDeterminist::analyze(
                img, clip, idx1, idx1, zero_sha, vcfg.patch_size,
                static_cast<uint32_t>(std::max<int32_t>(64, opts.vision_max_tokens)));
            if (!combined.empty()) combined.push_back('\n');
            combined += kps::serve::tetractys::VisualGeometryDeterminist::format_grounded_header(vfacts);
          }
          const std::string sent = "__KPS_BW_VIS_" + std::to_string(sentinel_seq++) + "__";
          if (!combined.empty()) combined.push_back('\n');
          combined += sent;
          out.spans.push_back(HearthBiweaveMediaSpan{false, clip.num_merged_tokens, sent});
          out.clips.push_back(std::move(clip));
          found_media = true;
        } else if (ptype == "input_audio" || ptype == "audio") {
          if (role != "user" && role != "tool") {
            err = "multimodal audio content is only supported for user or tool messages";
            return false;
          }
          if (!opts.allow_audio) {
            err = "Biweave audio model is not loaded on this Hearth server";
            return false;
          }
          std::string b64_data;
          if (auto it = p.find("input_audio"); it != p.end() && hearth_json::trim_ws(it->second) != "null") {
            const auto ao = jw::object(hearth_json::trim_ws(it->second));
            if (auto dit = ao.find("data"); dit != ao.end() && hearth_json::trim_ws(dit->second) != "null") {
              b64_data = hearth_json::parse_string(dit->second, "input_audio.data");
            }
          } else if (auto dit = p.find("data"); dit != p.end() && hearth_json::trim_ws(dit->second) != "null") {
            b64_data = hearth_json::parse_string(dit->second, "audio.data");
          }
          if (b64_data.empty()) {
            err = "input_audio requires non-empty base64 data";
            return false;
          }
          std::vector<uint8_t> wav_bytes;
          std::string derr;
          if (!kps::keel::gemma4::decode_base64(b64_data, wav_bytes, derr)) {
            err = "failed to decode input_audio base64: " + derr;
            return false;
          }
          kps::keel::gemma4::AudioBuffer wav{};
          int wav_status = 400;
          if (!kps::keel::gemma4::decode_wav(wav_bytes, wav, wav_status, derr)) {
            err = "failed to decode input_audio WAV: " + derr;
            return false;
          }
          const std::vector<float> pcm_16k =
              (wav.sample_rate == kps::keel::gemma4::kAudioSampleRate)
                  ? std::move(wav.mono_f32)
                  : kps::keel::gemma4::detail::resample_lanczos3(
                        wav.mono_f32, wav.sample_rate, kps::keel::gemma4::kAudioSampleRate);
          const auto chunks = kps::keel::biweave_vision::rechunk_biweave_audio_pcm_8s(
              pcm_16k, /*start_ms=*/0, /*chunk_seconds=*/8.0);
          if (chunks.empty()) {
            err = "input_audio produced zero audio tokens";
            return false;
          }
          const uint32_t total_ch = static_cast<uint32_t>(chunks.size());
          for (size_t ci = 0; ci < chunks.size(); ++ci) {
            const auto& ch = chunks[ci];
            if (opts.grounded_audio_facts) {
              const auto sha = kps::keel::gemma4::compute_pcm_f32_content_sha256(
                  ch.mono_f32, kps::keel::gemma4::kAudioSampleRate);
              kps::keel::ast::AstTagResult ast_res;
              const kps::keel::ast::AstTagResult* ast_ptr = nullptr;
              if (opts.modality_bank != nullptr && opts.modality_bank->has_ast_tagger()) {
                bool pure_speech_only = true;
                std::string ast_err;
                if (opts.modality_bank->tag_audio_pcm_cached(
                        ch.mono_f32, kps::keel::gemma4::kAudioSampleRate, sha,
                        ast_res, pure_speech_only, ast_err)) {
                  ast_ptr = &ast_res;
                }
              }
              const auto afacts = kps::serve::tetractys::AcousticProsodyDeterminist::analyze(
                  ch.mono_f32, static_cast<int32_t>(kps::keel::gemma4::kAudioSampleRate),
                  ch.num_audio_tokens, sha, ast_ptr);
              if (!combined.empty()) combined.push_back('\n');
              combined += kps::serve::tetractys::AcousticProsodyDeterminist::format_grounded_audio_header(
                  static_cast<uint32_t>(ci + 1u), total_ch, ch.start_ms, ch.end_ms, afacts);
            }
            const std::string sent = "__KPS_BW_AUD_" + std::to_string(sentinel_seq++) + "__";
            if (!combined.empty()) combined.push_back('\n');
            combined += sent;
            out.spans.push_back(HearthBiweaveMediaSpan{true, ch.num_audio_tokens, sent});
            out.audio_chunks.push_back(ch.mono_f32);
          }
          found_media = true;
        }
      }
      per_msg[mi] = std::move(combined);
    }

    if (found_media) {
      out.rewritten_contents = std::move(per_msg);
    }
    return true;
  } catch (const std::exception& ex) {
    err = std::string("Biweave multimodal parse error: ") + ex.what();
    return false;
  }
}

// Piecewise Harmony prompt encoder for Hearth Biweave multimodal requests:
// substitutes each unique media sentinel with `num_tokens` placeholder IDs and records the
// exact token row indices into `out.vis_rows` and `out.aud_rows`.
[[nodiscard]] inline bool encode_hearth_biweave_prompt(
    const kps::keel::TokenizerTable& tokenizer,
    const HearthChatCompletionRequest& parsed_req,
    const HearthBiweavePayload& payload,
    std::string_view current_date,
    HearthBiweaveTokenizedPrompt& out,
    std::string& err,
    int32_t* out_first_message_end = nullptr) {
  out = HearthBiweaveTokenizedPrompt{};
  HearthChatCompletionRequest patched = parsed_req;
  if (payload.rewritten_contents.size() == patched.messages.size()) {
    for (size_t i = 0; i < patched.messages.size(); ++i) {
      if (patched.messages[i].role == "user" || patched.messages[i].role == "tool") {
        patched.messages[i].content = payload.rewritten_contents[i];
      }
    }
  }

  // Build structured Harmony segments with untrusted Biweave delimiter sanitization enabled,
  // keeping special control tokens strictly separate from untrusted user text (`parse_special=false`).
  const auto segs = build_hearth_harmony_segments(
      patched, current_date, /*sanitize_biweave_delimiters=*/true);
  if (segs.empty()) {
    err = "empty Harmony prompt";
    return false;
  }

  const int32_t placeholder_id =
      (tokenizer.eos_id < static_cast<uint64_t>(INT32_MAX))
          ? static_cast<int32_t>(tokenizer.eos_id)
          : 0;

  size_t next_span = 0u;
  auto append_chunk = [&](std::string_view chunk, bool parse_special) {
    if (chunk.empty()) return;
    const std::string owned(chunk);
    const auto ids = kps::keel::encode_text(tokenizer, owned, parse_special);
    for (uint64_t id : ids) out.token_ids.push_back(static_cast<int32_t>(id));
  };

  for (const auto& seg : segs) {
    if (seg.is_special) {
      append_chunk(seg.text, /*parse_special=*/true);
      continue;
    }
    size_t cursor = 0u;
    while (next_span < payload.spans.size()) {
      const auto& spn = payload.spans[next_span];
      const size_t pos = seg.text.find(spn.sentinel, cursor);
      if (pos == std::string::npos) break;
      append_chunk(std::string_view(seg.text).substr(cursor, pos - cursor), /*parse_special=*/false);
      auto& dst_rows = spn.is_audio ? out.aud_rows : out.vis_rows;
      for (int32_t k = 0; k < spn.num_tokens; ++k) {
        dst_rows.push_back(static_cast<int32_t>(out.token_ids.size()));
        out.token_ids.push_back(placeholder_id);
      }
      cursor = pos + spn.sentinel.size();
      ++next_span;
    }
    append_chunk(std::string_view(seg.text).substr(cursor), /*parse_special=*/false);
  }
  if (next_span != payload.spans.size()) {
    err = "internal Biweave sentinel missing from Harmony segments";
    out = HearthBiweaveTokenizedPrompt{};
    return false;
  }
  if (out_first_message_end != nullptr) {
    *out_first_message_end = 0;
  }
  return !out.token_ids.empty();
}

}  // namespace kps::serve
