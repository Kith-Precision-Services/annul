// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave v0.2.0 OpenAI-Compatible Multimodal HTTP Parsing,
// Synced A/V NoPE Timeline Assembly, and Piecewise Scatter Tokenization for
// Dory2ForCausalLM (Tetractys v4: H=3072, rms_norm_eps=1e-5, vocab=131072, NoPE).
//
// Security & Correctness Invariants:
//   - Zero-diff text-only fast path: requests without multimodal content parts produce
//     byte-identical prompts & token IDs (`has_multimodal() == false`, `n_mm == 0`).
//   - Untrusted user text is fixed-point sanitized via `sanitize_biweave_untrusted_text()`
//     and tokenized with `parse_special=false`, so attacker text can never forge control
//     delimiters or hijack placeholder scatter row indices.
//   - Remote `http://` / `https://` media URLs are rejected fail-closed (no SSRF).
//   - Local `file_path` / `file://` media ingest requires explicit `--media-root` and
//     enforces `O_NOFOLLOW` + canonical directory jail containment via `gemma4_media_ingest`.

#pragma once

#include "kps/keel/biweave_media_ingest.hpp"
#include "kps/keel/biweave_modality_bank.hpp"
#include "kps/keel/biweave_qwen4_vision_config.hpp"
#include "kps/keel/dory2_biweave_adapter.hpp"
#include "kps/keel/native_json_wire.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/serve/dory2_prefix_cache.hpp"
#include "kps/serve/tetractys_media_determinists.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kps::serve::dory2 {

struct Dory2MultimodalParseOptions {
  bool allow_vision = false;
  bool allow_audio = false;
  int32_t vision_max_tokens = 1024;
  std::string_view allowed_media_root{};
  const kps::keel::biweave::BiweaveModalityBank* modality_bank = nullptr;
  // Opt-in extended grounded visual header (color-sense, geometry/layout, OCR tier, ROI).
  bool emit_grounded_visual_facts = false;
  // Opt-in tight ROI crop on sparse non-primitive canvases (e.g., borderless signs / single glyphs).
  bool auto_roi_crop = false;
  // Opt-in extended grounded audio header (adaptive VAD, prosody, routing, valley splits).
  bool emit_grounded_audio_facts = false;
  // Opt-in adaptive pre-resize vision token tiering (128..1024 bounded by vision_max_tokens).
  bool auto_vision_tier = false;
  // Opt-in dead-silence AuT token skip when pre-encode audio determinist reports SkipSilence.
  bool skip_silent_audio = false;
};

enum class Dory2PromptSegmentKind : uint8_t {
  TemplateText = 0,
  UntrustedText = 1,
  VisionTokens = 2,
  AudioTokens = 3,
};

struct Dory2PromptSegment {
  Dory2PromptSegmentKind kind = Dory2PromptSegmentKind::TemplateText;
  std::string text;
  size_t media_index = 0;    // clip index (VisionTokens) or audio chunk index (AudioTokens)
  int32_t token_offset = 0;  // offset inside clip's merged tokens (VisionTokens)
  int32_t num_tokens = 0;    // exact number of placeholder slots
};

struct Dory2MultimodalRequest {
  std::vector<Dory2PromptSegment> segments;
  std::vector<kps::keel::biweave_vision::PreprocessedBiweaveClip> vision_clips;
  std::vector<kps::keel::biweave_vision::BiweaveAudioChunkRecord> audio_chunks;
  tetractys::MediaFacts media_facts;

  [[nodiscard]] bool has_vision() const noexcept { return !vision_clips.empty(); }
  [[nodiscard]] bool has_audio() const noexcept { return !audio_chunks.empty(); }
  [[nodiscard]] bool has_multimodal() const noexcept { return has_vision() || has_audio() || !media_facts.empty(); }
};

struct Dory2TokenizedMultimodalPrompt {
  std::vector<int32_t> token_ids;
  std::vector<int32_t> vision_rows;  // indexed in clip order [0..total_vis_tokens)
  std::vector<int32_t> audio_rows;   // indexed in chunk order [0..total_aud_tokens)
  std::vector<Dory2MediaSpanDigest> media_spans;

  [[nodiscard]] bool has_scatter() const noexcept {
    return !vision_rows.empty() || !audio_rows.empty();
  }
};

namespace detail {

[[nodiscard]] inline std::string_view trim_ws(std::string_view sv) noexcept {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1);
  }
  return sv;
}

[[nodiscard]] inline bool json_string_field(
    const std::map<std::string, std::string_view>& obj,
    const char* key,
    std::string& out) {
  auto it = obj.find(key);
  if (it == obj.end()) return false;
  const std::string_view v = trim_ws(it->second);
  if (v.empty() || v == "null" || v.front() != '"') return false;
  out = kps::keel::native_json_wire::string(v);
  return true;
}

[[nodiscard]] inline bool extract_image_part(
    const std::map<std::string, std::string_view>& part_obj,
    const Dory2MultimodalParseOptions& opts,
    uint32_t total_images_in_req,
    Dory2MultimodalRequest& mm,
    std::string& err) {
  if (!opts.allow_vision) {
    err = "Biweave vision model is not loaded on this server";
    return false;
  }

  std::map<std::string, std::string_view> inner = part_obj;
  for (const char* nested_key : {"image_url", "input_image", "image"}) {
    auto it = part_obj.find(nested_key);
    if (it == part_obj.end()) continue;
    const std::string_view v = trim_ws(it->second);
    if (!v.empty() && v.front() == '{') {
      inner = kps::keel::native_json_wire::object(v);
      break;
    }
    if (!v.empty() && v.front() == '"') {
      inner = {{"url", v}};
      break;
    }
  }

  std::string file_path;
  (void)json_string_field(inner, "file_path", file_path);
  std::string url;
  if (!json_string_field(inner, "url", url)) {
    if (!json_string_field(inner, "data", url)) {
      (void)json_string_field(inner, "base64", url);
    }
  }
  if (file_path.empty() && url.rfind("file://", 0) == 0) {
    file_path = url.substr(7);
    url.clear();
  }

  const auto tools = kps::keel::gemma4::IngestToolRegistry::discover();
  kps::keel::gemma4::IngestLimits lim;
  lim.max_bytes = 20ull << 20;
  kps::keel::gemma4::MediaBundle bundle;
  kps::keel::gemma4::IngestStatus status;

  if (!file_path.empty()) {
    if (opts.allowed_media_root.empty()) {
      err = "local media file ingest requires --media-root";
      return false;
    }
    if (!kps::keel::gemma4::ingest_image_file(
            file_path, lim, tools, bundle, status,
            std::filesystem::path(opts.allowed_media_root))) {
      err = "failed to ingest image file: " + status.message;
      return false;
    }
  } else {
    if (url.empty()) {
      err = "image_url part missing base64 data URI (or file_path with --media-root)";
      return false;
    }
    if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
      err = "image_url does not allow remote HTTP/HTTPS URLs; send a base64 data: URI";
      return false;
    }
    std::vector<uint8_t> raw_bytes;
    std::string mime;
    if (!kps::keel::gemma4::decode_ingest_data_uri_or_base64(
            url, mime, raw_bytes, status, lim.max_bytes)) {
      err = "invalid image_url base64: " + status.message;
      return false;
    }
    std::string fmt;
    if (!json_string_field(inner, "format", fmt) || fmt.empty()) {
      fmt = mime.empty() ? std::string("auto") : mime;
    }
    if (!kps::keel::gemma4::ingest_image(raw_bytes, fmt, lim, tools, bundle, status)) {
      err = "failed to decode image: " + status.message;
      return false;
    }
  }

  if (bundle.items.empty() || bundle.items[0].kind != kps::keel::gemma4::BundleItemKind::Image) {
    err = "image ingest produced no decoded frame";
    return false;
  }
  kps::keel::gemma4::ImageBuffer img;
  int http_code = 200;
  std::string ierr;
  if (!bundle.items[0].image.to_image_buffer(img, http_code, ierr)) {
    err = "failed to convert decoded image: " + ierr;
    return false;
  }

  const auto vcfg = kps::keel::biweave_vision::BiweaveQwen4VisionConfig::ForDory2();
  const auto policy = kps::keel::biweave_vision::BiweaveIngestPolicy::ForDory2();
  const int32_t cap_tok = std::max<int32_t>(1, opts.vision_max_tokens);
  const size_t clip_idx = mm.vision_clips.size();
  const uint32_t img_idx = static_cast<uint32_t>(mm.media_facts.images.size() + 1u);
  const uint32_t total_imgs = std::max<uint32_t>(img_idx, total_images_in_req);

  auto vfacts = tetractys::VisualGeometryDeterminist::analyze_pre_resize(
      img, img_idx, total_imgs, bundle.items[0].image.content_sha256, vcfg, cap_tok);

  int32_t target_tok = cap_tok;
  if (opts.auto_vision_tier) {
    target_tok = std::clamp<int32_t>(
        static_cast<int32_t>(vfacts.text_budget.recommended_vision_max_tokens),
        std::min<int32_t>(64, cap_tok),
        cap_tok);
  }

  kps::keel::gemma4::ImageBuffer target_img;
  const kps::keel::gemma4::ImageBuffer* encode_img_ptr = &img;
  if (opts.auto_roi_crop && vfacts.text_budget.roi_plan.has_value() &&
      vfacts.text_budget.roi_plan->recommend_crop) {
    target_img = tetractys::VisualRoiCropper::crop(
        img, vfacts.text_budget.roi_plan->crop_rect);
    if (target_img.width > 0u && target_img.height > 0u) {
      encode_img_ptr = &target_img;
      target_tok = std::min<int32_t>(
          cap_tok,
          static_cast<int32_t>(vfacts.text_budget.recommended_vision_max_tokens));
    }
  }

  const int64_t final_max_px = static_cast<int64_t>(std::max<int32_t>(1, target_tok)) *
                               static_cast<int64_t>(vcfg.spatial_unit_px()) *
                               static_cast<int64_t>(vcfg.spatial_unit_px());
  const bool gpu_vis = (opts.modality_bank != nullptr && opts.modality_bank->vision_gpu_active());
  kps::keel::biweave_vision::PreprocessedBiweaveClip clip =
      gpu_vis
          ? kps::keel::biweave_vision::make_deferred_biweave_image_clip(
                (encode_img_ptr == &target_img) ? std::move(target_img) : std::move(img),
                vcfg, final_max_px)
          : kps::keel::biweave_vision::preprocess_biweave_image(*encode_img_ptr, vcfg, final_max_px);
  if (clip.num_merged_tokens <= 0) {
    err = "preprocessed Biweave image has 0 merged tokens";
    return false;
  }
  tetractys::VisualGeometryDeterminist::sync_grid_dims(
      vfacts, clip.grid_h, clip.grid_w, vcfg.patch_size, vcfg.spatial_merge_size);
  const int32_t n_toks = clip.num_merged_tokens;
  const std::string img_hdr = opts.emit_grounded_visual_facts
                                  ? tetractys::VisualGeometryDeterminist::format_grounded_header(vfacts)
                                  : tetractys::VisualGeometryDeterminist::format_header(vfacts);
  mm.media_facts.images.push_back(std::move(vfacts));
  mm.vision_clips.push_back(std::move(clip));

  mm.segments.push_back(Dory2PromptSegment{
      Dory2PromptSegmentKind::TemplateText, img_hdr + policy.boi_token, 0, 0, 0});
  mm.segments.push_back(Dory2PromptSegment{Dory2PromptSegmentKind::VisionTokens, {}, clip_idx, 0, n_toks});
  mm.segments.push_back(Dory2PromptSegment{Dory2PromptSegmentKind::TemplateText, policy.eoi_token, 0, 0, 0});
  return true;
}

[[nodiscard]] inline bool extract_pdf_part(
    const std::map<std::string, std::string_view>& part_obj,
    const Dory2MultimodalParseOptions& opts,
    Dory2MultimodalRequest& mm,
    std::string& err) {
  if (!opts.allow_vision) {
    err = "Biweave vision model is not loaded on this server";
    return false;
  }

  std::map<std::string, std::string_view> inner = part_obj;
  for (const char* nested_key : {"pdf", "pdf_url", "document", "input_pdf", "file"}) {
    auto it = part_obj.find(nested_key);
    if (it == part_obj.end()) continue;
    const std::string_view v = trim_ws(it->second);
    if (!v.empty() && v.front() == '{') {
      inner = kps::keel::native_json_wire::object(v);
      break;
    }
    if (!v.empty() && v.front() == '"') {
      inner = {{"url", v}};
      break;
    }
  }

  std::string file_path;
  (void)json_string_field(inner, "file_path", file_path);
  std::string data_or_url;
  if (!json_string_field(inner, "data", data_or_url)) {
    if (!json_string_field(inner, "file_data", data_or_url)) {
      if (!json_string_field(inner, "base64", data_or_url)) {
        (void)json_string_field(inner, "url", data_or_url);
      }
    }
  }
  if (file_path.empty() && data_or_url.rfind("file://", 0) == 0) {
    file_path = data_or_url.substr(7);
    data_or_url.clear();
  }

  const auto tools = kps::keel::gemma4::IngestToolRegistry::discover();
  kps::keel::gemma4::IngestLimits lim;
  lim.max_bytes = 50ull << 20;
  lim.extract_pdf_text = true;
  kps::keel::gemma4::MediaBundle bundle;
  kps::keel::gemma4::IngestStatus status;

  if (!file_path.empty()) {
    if (opts.allowed_media_root.empty()) {
      err = "local media file ingest requires --media-root";
      return false;
    }
    if (!kps::keel::gemma4::ingest_pdf_file(
            file_path, lim, tools, bundle, status,
            std::filesystem::path(opts.allowed_media_root))) {
      err = "failed to ingest PDF file: " + status.message;
      return false;
    }
  } else {
    if (data_or_url.empty()) {
      err = "pdf/document part missing base64 data (or file_path with --media-root)";
      return false;
    }
    if (data_or_url.rfind("http://", 0) == 0 || data_or_url.rfind("https://", 0) == 0) {
      err = "pdf/document does not allow remote HTTP/HTTPS URLs; send base64 data";
      return false;
    }
    std::vector<uint8_t> raw_bytes;
    std::string mime;
    if (!kps::keel::gemma4::decode_ingest_data_uri_or_base64(
            data_or_url, mime, raw_bytes, status, lim.max_bytes)) {
      err = "invalid pdf base64: " + status.message;
      return false;
    }
    if (!kps::keel::gemma4::ingest_pdf(raw_bytes, lim, tools, bundle, status)) {
      err = "failed to decode PDF: " + status.message;
      return false;
    }
  }

  const auto vcfg = kps::keel::biweave_vision::BiweaveQwen4VisionConfig::ForDory2();
  const auto policy = kps::keel::biweave_vision::BiweaveIngestPolicy::ForDory2();
  const int32_t total_pages = static_cast<int32_t>(bundle.items.size());
  int32_t page_num = 0;
  for (size_t i = 0u; i < bundle.items.size(); ++i) {
    if (bundle.items[i].kind != kps::keel::gemma4::BundleItemKind::Image) continue;
    ++page_num;
    kps::keel::gemma4::ImageBuffer img;
    int http_code = 200;
    std::string ierr;
    if (!bundle.items[i].image.to_image_buffer(img, http_code, ierr)) {
      err = "failed to convert PDF page image: " + ierr;
      return false;
    }
    const std::string_view page_txt =
        (i < bundle.pdf_page_texts.size()) ? std::string_view(bundle.pdf_page_texts[i]) : std::string_view{};
    int32_t non_ws = 0;
    for (unsigned char c : page_txt) {
      if (c > ' ') ++non_ws;
    }
    const int32_t srv_cap = std::max<int32_t>(64, opts.vision_max_tokens);
    auto pfacts = tetractys::PdfDocumentDeterminist::analyze_page_pre_resize(
        page_num, total_pages, static_cast<int32_t>(lim.pdf_render_dpi),
        page_txt, img, bundle.items[i].image.content_sha256, vcfg,
        std::min<int32_t>(srv_cap, (non_ws < 32) ? 512 : 256));
    const int32_t desired_page_tok =
        opts.auto_vision_tier ? pfacts.recommended_vision_max_tokens : ((non_ws < 32) ? 512 : 256);
    const int32_t page_tok_cap = std::min<int32_t>(srv_cap, std::max<int32_t>(64, desired_page_tok));
    const int64_t max_px = static_cast<int64_t>(page_tok_cap) *
                           static_cast<int64_t>(vcfg.spatial_unit_px()) *
                           static_cast<int64_t>(vcfg.spatial_unit_px());
    const bool gpu_vis = (opts.modality_bank != nullptr && opts.modality_bank->vision_gpu_active());
    auto clip = gpu_vis
                    ? kps::keel::biweave_vision::make_deferred_biweave_image_clip(
                          std::move(img), vcfg, max_px)
                    : kps::keel::biweave_vision::preprocess_biweave_image(img, vcfg, max_px);
    if (clip.num_merged_tokens <= 0) continue;
    tetractys::VisualGeometryDeterminist::sync_grid_dims(
        pfacts.page_visual, clip.grid_h, clip.grid_w, vcfg.patch_size, vcfg.spatial_merge_size);
    const std::string phdr = tetractys::PdfDocumentDeterminist::format_page_header(pfacts);
    mm.media_facts.pdf_pages.push_back(pfacts);

    const size_t clip_idx = mm.vision_clips.size();
    const int32_t n_toks = clip.num_merged_tokens;
    mm.vision_clips.push_back(std::move(clip));

    mm.segments.push_back(Dory2PromptSegment{
        Dory2PromptSegmentKind::TemplateText, phdr + policy.boi_token, 0, 0, 0});
    mm.segments.push_back(Dory2PromptSegment{
        Dory2PromptSegmentKind::VisionTokens, {}, clip_idx, 0, n_toks});
    mm.segments.push_back(Dory2PromptSegment{
        Dory2PromptSegmentKind::TemplateText, policy.eoi_token, 0, 0, 0});
    if (non_ws >= 32) {
      const std::string safe_txt = kps::keel::biweave_vision::sanitize_biweave_untrusted_text(page_txt);
      if (!safe_txt.empty()) {
        mm.segments.push_back(Dory2PromptSegment{
            Dory2PromptSegmentKind::UntrustedText, "\n" + safe_txt + "\n", 0, 0, 0});
      }
    }
  }
  if (page_num == 0) {
    err = "PDF ingest produced 0 renderable pages";
    return false;
  }
  return true;
}

[[nodiscard]] inline bool extract_audio_part(
    const std::map<std::string, std::string_view>& part_obj,
    const Dory2MultimodalParseOptions& opts,
    Dory2MultimodalRequest& mm,
    std::string& err) {
  if (!opts.allow_audio) {
    err = "Biweave audio model is not loaded on this server";
    return false;
  }

  std::map<std::string, std::string_view> inner = part_obj;
  for (const char* nested_key : {"input_audio", "audio", "audio_url"}) {
    auto it = part_obj.find(nested_key);
    if (it == part_obj.end()) continue;
    const std::string_view v = trim_ws(it->second);
    if (!v.empty() && v.front() == '{') {
      inner = kps::keel::native_json_wire::object(v);
      break;
    }
    if (!v.empty() && v.front() == '"') {
      inner = {{"url", v}};
      break;
    }
  }

  const auto policy = kps::keel::biweave_vision::BiweaveIngestPolicy::ForDory2();
  const auto tools = kps::keel::gemma4::IngestToolRegistry::discover();
  std::vector<kps::keel::biweave_vision::BiweaveAudioChunkRecord> chunks;
  kps::keel::gemma4::IngestStatus status;

  std::string file_path;
  (void)json_string_field(inner, "file_path", file_path);
  std::string data_or_url;
  if (!json_string_field(inner, "data", data_or_url)) {
    if (!json_string_field(inner, "base64", data_or_url)) {
      (void)json_string_field(inner, "url", data_or_url);
    }
  }
  if (file_path.empty() && data_or_url.rfind("file://", 0) == 0) {
    file_path = data_or_url.substr(7);
    data_or_url.clear();
  }

  if (!file_path.empty()) {
    if (opts.allowed_media_root.empty()) {
      err = "local media file ingest requires --media-root";
      return false;
    }
    if (!kps::keel::biweave_vision::ingest_biweave_audio_file(
            file_path, policy, tools, chunks, status,
            std::filesystem::path(opts.allowed_media_root))) {
      err = "failed to ingest audio file: " + status.message;
      return false;
    }
  } else {
    if (data_or_url.empty()) {
      err = "input_audio part missing base64 data";
      return false;
    }
    if (data_or_url.rfind("http://", 0) == 0 || data_or_url.rfind("https://", 0) == 0) {
      err = "input_audio does not allow remote HTTP/HTTPS URLs; send base64 data";
      return false;
    }
    std::vector<uint8_t> raw_bytes;
    std::string mime;
    constexpr std::size_t kMaxAudBytes = 50ull << 20;
    if (!kps::keel::gemma4::decode_ingest_data_uri_or_base64(
            data_or_url, mime, raw_bytes, status, kMaxAudBytes)) {
      err = "invalid input_audio base64: " + status.message;
      return false;
    }
    std::string fmt;
    if (!json_string_field(inner, "format", fmt) || fmt.empty()) {
      fmt = mime.empty() ? std::string("auto") : mime;
    }
    uint32_t raw_sr = kps::keel::gemma4::kAudioSampleRate;
    if (auto sr_it = inner.find("sample_rate"); sr_it != inner.end()) {
      const std::string sr_s(trim_ws(sr_it->second));
      char* end = nullptr;
      const long long parsed_sr = std::strtoll(sr_s.c_str(), &end, 10);
      if (end != nullptr && *end == '\0' && parsed_sr >= 8000 && parsed_sr <= 192000) {
        raw_sr = static_cast<uint32_t>(parsed_sr);
      }
    }
    if (!kps::keel::biweave_vision::ingest_biweave_audio_bytes(
            raw_bytes, fmt, policy, tools, chunks, status, raw_sr)) {
      err = "failed to decode input_audio: " + status.message;
      return false;
    }
  }

  const uint32_t total_chunks = static_cast<uint32_t>(chunks.size());
  uint32_t c_idx_1based = 0u;
  for (auto& ch : chunks) {
    if (ch.num_audio_tokens <= 0) continue;
    ++c_idx_1based;
    kps::keel::ast::AstTagResult ast_res{};
    bool has_ast = false;
    if (opts.modality_bank != nullptr && opts.modality_bank->has_ast_tagger()) {
      bool pure_speech = true;
      std::string aerr;
      if (opts.modality_bank->tag_audio_pcm_cached(
              ch.mono_f32, ch.sample_rate, ch.content_sha256, ast_res, pure_speech, aerr)) {
        has_ast = true;
      }
    }
    const auto afacts = tetractys::AcousticProsodyDeterminist::analyze(
        ch.mono_f32, static_cast<int32_t>(ch.sample_rate), ch.num_audio_tokens,
        ch.content_sha256, has_ast ? &ast_res : nullptr);
    const bool skip_silent_chunk =
        opts.skip_silent_audio &&
        afacts.routing.action == tetractys::AudioRouteAction::SkipSilence;
    const std::string ahdr = (opts.emit_grounded_audio_facts || skip_silent_chunk)
                                 ? tetractys::AcousticProsodyDeterminist::format_grounded_audio_header(
                                       c_idx_1based, total_chunks, ch.start_ms, ch.end_ms, afacts)
                                 : tetractys::AcousticProsodyDeterminist::format_chunk_header(
                                       c_idx_1based, total_chunks, ch.start_ms, ch.end_ms, &afacts);
    mm.media_facts.audio_streams.push_back(afacts);
    if (skip_silent_chunk) {
      mm.segments.push_back(Dory2PromptSegment{
          Dory2PromptSegmentKind::TemplateText, ahdr, 0, 0, 0});
      continue;
    }

    const int32_t n_aud = ch.num_audio_tokens;
    const size_t chunk_idx = mm.audio_chunks.size();
    mm.audio_chunks.push_back(std::move(ch));
    mm.segments.push_back(Dory2PromptSegment{
        Dory2PromptSegmentKind::TemplateText, ahdr + policy.boa_token, 0, 0, 0});
    mm.segments.push_back(Dory2PromptSegment{
        Dory2PromptSegmentKind::AudioTokens, {}, chunk_idx, 0, n_aud});
    mm.segments.push_back(Dory2PromptSegment{
        Dory2PromptSegmentKind::TemplateText, policy.eoa_token, 0, 0, 0});
  }
  return true;
}

[[nodiscard]] inline bool extract_video_part(
    const std::map<std::string, std::string_view>& part_obj,
    const Dory2MultimodalParseOptions& opts,
    Dory2MultimodalRequest& mm,
    std::string& err) {
  if (!opts.allow_vision) {
    err = "Biweave vision model is not loaded on this server";
    return false;
  }

  std::map<std::string, std::string_view> inner = part_obj;
  for (const char* nested_key : {"video_url", "input_video", "video"}) {
    auto it = part_obj.find(nested_key);
    if (it == part_obj.end()) continue;
    const std::string_view v = trim_ws(it->second);
    if (!v.empty() && v.front() == '{') {
      inner = kps::keel::native_json_wire::object(v);
      break;
    }
    if (!v.empty() && v.front() == '"') {
      inner = {{"url", v}};
      break;
    }
  }

  auto vcfg = kps::keel::biweave_vision::BiweaveQwen4VisionConfig::ForDory2();
  auto policy = kps::keel::biweave_vision::BiweaveIngestPolicy::ForDory2();
  policy.extract_audio = opts.allow_audio;
  const int64_t max_frame_px = static_cast<int64_t>(std::max<int32_t>(1, opts.vision_max_tokens)) *
                               static_cast<int64_t>(vcfg.spatial_unit_px()) *
                               static_cast<int64_t>(vcfg.spatial_unit_px());
  policy.video_max_pixels_per_frame = std::min(policy.video_max_pixels_per_frame, max_frame_px);

  const auto tools = kps::keel::gemma4::IngestToolRegistry::discover();
  const std::array<uint8_t, 32> zero_sha{};
  kps::keel::biweave_vision::BiweaveIngestedVideo ingested;
  kps::keel::gemma4::IngestStatus status;

  std::string file_path;
  (void)json_string_field(inner, "file_path", file_path);
  std::string url;
  if (!json_string_field(inner, "url", url)) {
    (void)json_string_field(inner, "data", url);
  }
  if (file_path.empty() && url.rfind("file://", 0) == 0) {
    file_path = url.substr(7);
    url.clear();
  }

  if (!file_path.empty()) {
    if (opts.allowed_media_root.empty()) {
      err = "local media file ingest requires --media-root";
      return false;
    }
    if (!kps::keel::biweave_vision::ingest_biweave_video_file(
            file_path, vcfg, policy, tools, zero_sha, zero_sha, ingested, status,
            std::filesystem::path(opts.allowed_media_root))) {
      err = "failed to ingest video file: " + status.message;
      return false;
    }
  } else {
    if (url.empty() || url.rfind("data:", 0) != 0) {
      err = "video_url must be a base64 data: URI (or file_path with --media-root)";
      return false;
    }
    std::vector<uint8_t> raw_bytes;
    std::string mime;
    constexpr std::size_t kMaxVidBytes = 50ull << 20;
    if (!kps::keel::gemma4::decode_ingest_data_uri_or_base64(
            url, mime, raw_bytes, status, kMaxVidBytes)) {
      err = "invalid video_url base64: " + status.message;
      return false;
    }
    if (!kps::keel::biweave_vision::ingest_biweave_video_bytes(
            raw_bytes, mime.empty() ? std::string_view("auto") : std::string_view(mime),
            vcfg, policy, tools, zero_sha, zero_sha, ingested, status)) {
      err = "failed to decode video: " + status.message;
      return false;
    }
  }

  mm.media_facts.av_sync = tetractys::TemporalAvSyncDeterminist::analyze_video(ingested);
  const uint32_t total_pairs = static_cast<uint32_t>(ingested.pairs.size());
  const int32_t v_mh = ingested.clip.merged_h;
  const int32_t v_mw = ingested.clip.merged_w;
  const size_t clip_idx = mm.vision_clips.size();
  mm.vision_clips.push_back(std::move(ingested.clip));

  const size_t aud_base_idx = mm.audio_chunks.size();
  std::vector<tetractys::AudioStreamFacts> vid_aud_facts;
  if (policy.extract_audio) {
    vid_aud_facts.reserve(ingested.audio_chunks.size());
    for (auto& ch : ingested.audio_chunks) {
      kps::keel::ast::AstTagResult ast_res{};
      bool has_ast = false;
      if (opts.modality_bank != nullptr && opts.modality_bank->has_ast_tagger()) {
        bool pure_speech = true;
        std::string aerr;
        if (opts.modality_bank->tag_audio_pcm_cached(
                ch.mono_f32, ch.sample_rate, ch.content_sha256, ast_res, pure_speech, aerr)) {
          has_ast = true;
        }
      }
      auto af = tetractys::AcousticProsodyDeterminist::analyze(
          ch.mono_f32, static_cast<int32_t>(ch.sample_rate), ch.num_audio_tokens,
          ch.content_sha256, has_ast ? &ast_res : nullptr);
      vid_aud_facts.push_back(af);
      mm.media_facts.audio_streams.push_back(std::move(af));
      mm.audio_chunks.push_back(std::move(ch));
    }
  }

  const uint32_t total_aud_chunks = static_cast<uint32_t>(vid_aud_facts.size());
  for (const auto& seg : ingested.timeline) {
    if (seg.num_tokens <= 0) continue;
    const bool is_vis = (seg.kind == kps::keel::biweave_vision::BiweaveTimelineKind::Vision);
    if (!is_vis && !policy.extract_audio) continue;
    if (is_vis) {
      const tetractys::VideoPairVisualFacts* vpf =
          (mm.media_facts.av_sync.has_value() &&
           seg.item_index < mm.media_facts.av_sync->scene_graph.pairs.size())
              ? &mm.media_facts.av_sync->scene_graph.pairs[seg.item_index]
              : nullptr;
      const std::string vhdr =
          opts.emit_grounded_visual_facts
              ? tetractys::TemporalAvSyncDeterminist::format_grounded_video_pair_header(
                    seg.item_index + 1u, total_pairs, seg.start_ms, seg.end_ms, v_mh, v_mw, vpf)
              : tetractys::TemporalAvSyncDeterminist::format_video_pair_header(
                    seg.item_index + 1u, total_pairs, seg.start_ms, seg.end_ms, v_mh, v_mw);
      mm.segments.push_back(Dory2PromptSegment{
          Dory2PromptSegmentKind::TemplateText, vhdr + policy.boi_token, 0, 0, 0});
      mm.segments.push_back(Dory2PromptSegment{
          Dory2PromptSegmentKind::VisionTokens, {}, clip_idx, seg.token_offset, seg.num_tokens});
      mm.segments.push_back(Dory2PromptSegment{
          Dory2PromptSegmentKind::TemplateText, policy.eoi_token, 0, 0, 0});
    } else {
      const tetractys::AudioStreamFacts* afp =
          (seg.item_index < vid_aud_facts.size()) ? &vid_aud_facts[seg.item_index] : nullptr;
      const std::string ahdr =
          (opts.emit_grounded_audio_facts && afp != nullptr)
              ? tetractys::AcousticProsodyDeterminist::format_grounded_audio_header(
                    seg.item_index + 1u, total_aud_chunks, seg.start_ms, seg.end_ms, *afp)
              : tetractys::AcousticProsodyDeterminist::format_chunk_header(
                    seg.item_index + 1u, total_aud_chunks, seg.start_ms, seg.end_ms, afp);
      mm.segments.push_back(Dory2PromptSegment{
          Dory2PromptSegmentKind::TemplateText, ahdr + policy.boa_token, 0, 0, 0});
      mm.segments.push_back(Dory2PromptSegment{
          Dory2PromptSegmentKind::AudioTokens, {}, aud_base_idx + seg.item_index, 0, seg.num_tokens});
      mm.segments.push_back(Dory2PromptSegment{
          Dory2PromptSegmentKind::TemplateText, policy.eoa_token, 0, 0, 0});
    }
  }
  return true;
}

}  // namespace detail

// Parse an OpenAI `messages` JSON array into either:
//   - Text-only ChatML prompt (`out_mm.has_multimodal() == false`, byte-identical to stock Dory2), OR
//   - Piecewise multimodal segments + preprocessed clips / 8.0s audio chunks with fixed-point
//     delimiter sanitization and NoPE `[t=XX.Xs-YY.Ys]` timestamp framing.
[[nodiscard]] inline bool parse_dory2_chat_messages_json(
    std::string_view messages_array_json,
    bool enable_thinking,
    const Dory2MultimodalParseOptions& opts,
    std::string& out_text_prompt,
    Dory2MultimodalRequest& out_mm,
    std::string& err) {
  out_text_prompt.clear();
  out_mm = Dory2MultimodalRequest{};

  try {
    const auto msg_items = kps::keel::native_json_wire::array(detail::trim_ws(messages_array_json));
    if (msg_items.empty()) return true;

    // First pass: check if any message carries non-text multimodal parts and count total images.
    bool saw_mm_part = false;
    uint32_t total_images_in_req = 0u;
    struct RawMsg {
      std::string role;
      std::string_view content_raw;
      bool content_is_array = false;
      std::string plain_content;
    };
    std::vector<RawMsg> parsed_msgs;
    parsed_msgs.reserve(msg_items.size());

    for (std::string_view mv : msg_items) {
      const auto mobj = kps::keel::native_json_wire::object(mv);
      RawMsg rm{};
      (void)detail::json_string_field(mobj, "role", rm.role);
      if (auto cit = mobj.find("content"); cit != mobj.end()) {
        const std::string_view cv = detail::trim_ws(cit->second);
        rm.content_raw = cv;
        if (cv == "null" || cv.empty()) {
          // empty content
        } else if (cv.front() == '"') {
          rm.plain_content = kps::keel::native_json_wire::string(cv);
        } else if (cv.front() == '[') {
          rm.content_is_array = true;
          for (std::string_view pv : kps::keel::native_json_wire::array(cv)) {
            const auto pobj = kps::keel::native_json_wire::object(pv);
            std::string ptype;
            (void)detail::json_string_field(pobj, "type", ptype);
            if (ptype == "image_url" || ptype == "input_image" || ptype == "image") {
              saw_mm_part = true;
              ++total_images_in_req;
            } else if (ptype == "input_audio" || ptype == "audio" || ptype == "audio_url" ||
                       ptype == "video_url" || ptype == "input_video" || ptype == "video" ||
                       ptype == "pdf" || ptype == "document" || ptype == "input_pdf" ||
                       ptype == "pdf_url" || ptype == "file") {
              saw_mm_part = true;
            }
          }
        } else {
          err = "message content must be a string, array, or null";
          return false;
        }
      }
      parsed_msgs.push_back(std::move(rm));
    }

    if (!saw_mm_part) {
      // Exact stock Dory2 ChatML text-only fast path (100% bit-identical).
      for (const auto& rm : parsed_msgs) {
        std::string text = rm.plain_content;
        if (rm.content_is_array) {
          for (std::string_view pv : kps::keel::native_json_wire::array(rm.content_raw)) {
            const auto pobj = kps::keel::native_json_wire::object(pv);
            std::string ptext;
            if (detail::json_string_field(pobj, "text", ptext)) {
              text += ptext;
            }
          }
        }
        out_text_prompt += "<|im_start|>";
        out_text_prompt += rm.role;
        out_text_prompt += "\n";
        out_text_prompt += text;
        out_text_prompt += "<|im_end|>\n";
      }
      if (enable_thinking) {
        out_text_prompt += "<|im_start|>assistant\n<think>\n";
      } else {
        out_text_prompt += "<|im_start|>assistant\n<think></think>";
      }
      return true;
    }

    // Multimodal path: build piecewise segments with fixed-point delimiter sanitization.
    for (const auto& rm : parsed_msgs) {
      const std::string safe_role = kps::keel::biweave_vision::sanitize_biweave_untrusted_text(rm.role);
      out_mm.segments.push_back(Dory2PromptSegment{
          Dory2PromptSegmentKind::TemplateText, "<|im_start|>" + safe_role + "\n", 0, 0, 0});
      if (!rm.content_is_array) {
        if (!rm.plain_content.empty()) {
          out_mm.segments.push_back(Dory2PromptSegment{
              Dory2PromptSegmentKind::UntrustedText,
              kps::keel::biweave_vision::sanitize_biweave_untrusted_text(rm.plain_content),
              0, 0, 0});
        }
      } else {
        for (std::string_view pv : kps::keel::native_json_wire::array(rm.content_raw)) {
          const auto pobj = kps::keel::native_json_wire::object(pv);
          std::string ptype;
          (void)detail::json_string_field(pobj, "type", ptype);
          if (ptype == "image_url" || ptype == "input_image" || ptype == "image") {
            if (!detail::extract_image_part(pobj, opts, total_images_in_req, out_mm, err)) return false;
          } else if (ptype == "input_audio" || ptype == "audio" || ptype == "audio_url") {
            if (!detail::extract_audio_part(pobj, opts, out_mm, err)) return false;
          } else if (ptype == "video_url" || ptype == "input_video" || ptype == "video") {
            if (!detail::extract_video_part(pobj, opts, out_mm, err)) return false;
          } else if (ptype == "pdf" || ptype == "document" || ptype == "input_pdf" ||
                     ptype == "pdf_url" || ptype == "file") {
            if (!detail::extract_pdf_part(pobj, opts, out_mm, err)) return false;
          } else {
            std::string ptext;
            if (detail::json_string_field(pobj, "text", ptext) && !ptext.empty()) {
              out_mm.segments.push_back(Dory2PromptSegment{
                  Dory2PromptSegmentKind::UntrustedText,
                  kps::keel::biweave_vision::sanitize_biweave_untrusted_text(ptext),
                  0, 0, 0});
            }
          }
        }
      }
      out_mm.segments.push_back(Dory2PromptSegment{
          Dory2PromptSegmentKind::TemplateText, "<|im_end|>\n", 0, 0, 0});
    }

    out_mm.media_facts.decision_graph =
        tetractys::MultimodalDecisionGraphDeterminist::evaluate(out_mm.media_facts);

    out_mm.segments.push_back(Dory2PromptSegment{
        Dory2PromptSegmentKind::TemplateText,
        enable_thinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think></think>",
        0, 0, 0});
    return true;
  } catch (const std::exception& ex) {
    err = std::string("malformed multimodal messages JSON: ") + ex.what();
    return false;
  }
}

// Resolve placeholder token ID for Biweave scatter slots: prefers `<|patch|>` if present
// in `tok_table`, else falls back to a valid in-vocab token ID (`pad_id` or `0`), which is
// overwritten 100% by `Dory2BiweaveMultimodal::apply_chunk_scatter()` right after embed lookup.
[[nodiscard]] inline int32_t resolve_dory2_patch_placeholder_id(
    const kps::keel::TokenizerTable& tok_table) noexcept {
  const auto it = tok_table.piece_to_id.find("<|patch|>");
  if (it != tok_table.piece_to_id.end() && it->second < tok_table.vocab) {
    return static_cast<int32_t>(it->second);
  }
  if (tok_table.pad_known && tok_table.pad_id < tok_table.vocab) {
    return static_cast<int32_t>(tok_table.pad_id);
  }
  return 0;
}

// Tokenize piecewise multimodal segments into `token_ids` plus exact 1-to-1 `vision_rows`
// (ordered by clip index + within-clip token offset) and `audio_rows` (ordered by chunk index).
[[nodiscard]] inline bool tokenize_dory2_multimodal_prompt(
    const kps::keel::TokenizerTable& tok_table,
    const Dory2MultimodalRequest& mm,
    Dory2TokenizedMultimodalPrompt& out,
    std::string& err,
    std::string_view scope_id = {}) {
  out = Dory2TokenizedMultimodalPrompt{};

  // Compute clip and audio chunk base offsets so arbitrary video+audio interleaving maps
  // each scatter row back to its exact embedding vector with zero permutation copies.
  std::vector<size_t> clip_bases(mm.vision_clips.size(), 0u);
  size_t total_vis = 0u;
  for (size_t i = 0; i < mm.vision_clips.size(); ++i) {
    clip_bases[i] = total_vis;
    total_vis += static_cast<size_t>(std::max<int32_t>(0, mm.vision_clips[i].num_merged_tokens));
  }

  std::vector<size_t> aud_bases(mm.audio_chunks.size(), 0u);
  size_t total_aud = 0u;
  for (size_t i = 0; i < mm.audio_chunks.size(); ++i) {
    aud_bases[i] = total_aud;
    total_aud += static_cast<size_t>(std::max<int32_t>(0, mm.audio_chunks[i].num_audio_tokens));
  }

  out.vision_rows.assign(total_vis, -1);
  out.audio_rows.assign(total_aud, -1);
  const int32_t placeholder_id = resolve_dory2_patch_placeholder_id(tok_table);

  for (const auto& seg : mm.segments) {
    switch (seg.kind) {
      case Dory2PromptSegmentKind::TemplateText: {
        if (seg.text.empty()) break;
        const auto ids = kps::keel::tokenize(tok_table, seg.text, /*add_special=*/false, /*parse_special=*/true);
        for (uint64_t id : ids) out.token_ids.push_back(static_cast<int32_t>(id));
        break;
      }
      case Dory2PromptSegmentKind::UntrustedText: {
        if (seg.text.empty()) break;
        // Untrusted user text is NEVER allowed to parse special tokens!
        const auto ids = kps::keel::tokenize(tok_table, seg.text, /*add_special=*/false, /*parse_special=*/false);
        for (uint64_t id : ids) out.token_ids.push_back(static_cast<int32_t>(id));
        break;
      }
      case Dory2PromptSegmentKind::VisionTokens: {
        if (seg.media_index >= mm.vision_clips.size() || seg.token_offset < 0 || seg.num_tokens <= 0) {
          err = "invalid vision segment geometry";
          return false;
        }
        const size_t base = clip_bases[seg.media_index] + static_cast<size_t>(seg.token_offset);
        if (base + static_cast<size_t>(seg.num_tokens) > out.vision_rows.size()) {
          err = "vision segment exceeds clip token count";
          return false;
        }
        const int32_t span_start = static_cast<int32_t>(out.token_ids.size());
        for (int32_t k = 0; k < seg.num_tokens; ++k) {
          const int32_t row = static_cast<int32_t>(out.token_ids.size());
          out.token_ids.push_back(placeholder_id);
          out.vision_rows[base + static_cast<size_t>(k)] = row;
        }
        {
          Dory2MediaSpanDigest dig{};
          dig.start_tok = span_start;
          dig.num_tok = seg.num_tokens;
          dig.modality_slot_id = 0u;  // vision.primary.qwen4_vit
          const auto& cl = mm.vision_clips[seg.media_index];
          kps::keel::gemma4::Sha256Hasher ch;
          ch.update_str("biweave_vis_clip_v1");
          ch.update_u64_le(cl.content_hash);
          ch.update_u32_le(static_cast<uint32_t>(seg.token_offset));
          ch.update_u32_le(static_cast<uint32_t>(seg.num_tokens));
          dig.content_sha256 = ch.finalize();
          kps::keel::gemma4::Sha256Hasher ph;
          ph.update_u32_le(static_cast<uint32_t>(cl.grid_t));
          ph.update_u32_le(static_cast<uint32_t>(cl.grid_h));
          ph.update_u32_le(static_cast<uint32_t>(cl.grid_w));
          dig.params_sha256 = ph.finalize();
          dig.scope_id.assign(scope_id.begin(), scope_id.end());
          out.media_spans.push_back(std::move(dig));
        }
        break;
      }
      case Dory2PromptSegmentKind::AudioTokens: {
        if (seg.media_index >= mm.audio_chunks.size() || seg.token_offset < 0 || seg.num_tokens <= 0) {
          err = "invalid audio segment geometry";
          return false;
        }
        const size_t base = aud_bases[seg.media_index] + static_cast<size_t>(seg.token_offset);
        if (base + static_cast<size_t>(seg.num_tokens) > out.audio_rows.size()) {
          err = "audio segment exceeds chunk token count";
          return false;
        }
        const int32_t span_start = static_cast<int32_t>(out.token_ids.size());
        for (int32_t k = 0; k < seg.num_tokens; ++k) {
          const int32_t row = static_cast<int32_t>(out.token_ids.size());
          out.token_ids.push_back(placeholder_id);
          out.audio_rows[base + static_cast<size_t>(k)] = row;
        }
        {
          Dory2MediaSpanDigest dig{};
          dig.start_tok = span_start;
          dig.num_tok = seg.num_tokens;
          dig.modality_slot_id = 2u;  // hearing.primary.qwen3_aut
          const auto& ac = mm.audio_chunks[seg.media_index];
          dig.content_sha256 = ac.content_sha256;
          kps::keel::gemma4::Sha256Hasher ph;
          ph.update_u32_le(ac.sample_rate);
          ph.update_u32_le(static_cast<uint32_t>(seg.num_tokens));
          dig.params_sha256 = ph.finalize();
          dig.scope_id.assign(scope_id.begin(), scope_id.end());
          out.media_spans.push_back(std::move(dig));
        }
        break;
      }
    }
  }

  for (int32_t r : out.vision_rows) {
    if (r < 0) {
      err = "incomplete vision scatter row mapping";
      return false;
    }
  }
  for (int32_t r : out.audio_rows) {
    if (r < 0) {
      err = "incomplete audio scatter row mapping";
      return false;
    }
  }
  if (out.token_ids.empty()) {
    err = "empty tokenized multimodal prompt";
    return false;
  }
  return true;
}

}  // namespace kps::serve::dory2
