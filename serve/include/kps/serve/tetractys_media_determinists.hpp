// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Tetractys Hot-Path Multimodal Determinists (CPU Microseconds).
//
// KPS Law: "The deterministic substrate is the floor; the neural organ is the lift."
// Extracts exact physical, geometric, document, acoustic, and temporal facts directly
// from decoded media bytes before neural encoding, emits unspoofable TemplateText headers
// (solving Dory2 NoPE multi-image/PDF order ambiguity), and bridges typed MediaFacts into
// nano_substrates.hpp (urgency_substrate_logit_bias & RouteProfileSubstrate).

#pragma once

#include "kps/keel/ast_audio_tagger.hpp"
#include "kps/keel/biweave_media_ingest.hpp"
#include "kps/keel/biweave_qwen4_vision_config.hpp"
#include "kps/serve/nano_substrates.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kps::serve::tetractys {

struct VisualItemFacts {
  uint32_t index_1based = 1;
  uint32_t total_items = 1;
  int32_t src_w = 0, src_h = 0;          // Exact decoded dimensions pre-resize
  int32_t resized_w = 0, resized_h = 0;  // Biweave 32-px-aligned smart_resize dimensions
  int32_t merged_h = 0, merged_w = 0;    // Exact 2x2 post-merger token grid (tokens = merged_h * merged_w)
  float effective_px_per_tok = 1024.0f;  // (src_w * src_h) / max(1, merged_h * merged_w)
  float luma_p05 = 0.0f, luma_p50 = 0.0f, luma_p95 = 0.0f;
  float laplacian_sharpness = 0.0f;      // Deterministic 3x3 Laplacian focus score
  bool low_contrast_warning = false;     // (luma_p95 - luma_p05) < 0.12f
  bool severe_downscale_warning = false; // effective_px_per_tok > 4096.0f (tiny glyphs at risk)
  std::array<uint8_t, 32> content_sha256{};
};

struct AcousticEventFact {
  float t_start_s = 0.0f;
  float t_end_s = 0.0f;
  std::string label;                     // Sanitized AudioSet label from AstAudioTagger
  float prob = 0.0f;
  bool is_hazard_class = false;          // Siren, Smoke detector, Fire alarm, Screaming, Glass, Explosion
};

struct AudioStreamFacts {
  double duration_s = 0.0;
  int32_t orig_sample_rate_hz = 16000;
  int32_t num_aut_tokens = 0;            // Exact 12.5 Hz AuT token count (104 per 8.0s full window)
  float rms_dbfs = -120.0f;
  float peak_dbfs = -120.0f;
  float clipped_sample_ratio = 0.0f;     // Fraction of samples with |x| >= 0.999f
  float active_voice_ratio = 0.0f;       // Deterministic 20 ms frame-energy VAD ratio
  bool near_silent = false;              // rms_dbfs < -55.0f
  bool pure_speech_only = true;          // AstAudioTagger::is_pure_speech_only() verdict
  std::vector<AcousticEventFact> ast_events;
  std::array<uint8_t, 32> pcm_sha256{};
};

struct PdfPageFacts {
  int32_t page_1based = 1;
  int32_t total_pages = 1;
  int32_t rendered_dpi = 150;
  int32_t pdftotext_char_count = 0;      // Exact extracted character count from pdftotext
  bool is_scanned_image_page = false;    // pdftotext_char_count < 32 while visual luma variance present
  int32_t recommended_vision_max_tokens = 256;
  VisualItemFacts page_visual;
};

struct AvSyncFacts {
  uint32_t num_video_frame_pairs = 0;    // Conv3d t=2 pairs
  bool odd_tail_frame_duplicated = false;
  double video_span_s = 0.0;
  double audio_span_s = 0.0;
  double av_duration_drift_s = 0.0;      // |video_span_s - audio_span_s|
};

struct MediaBudgetFacts {
  int32_t max_ctx_tokens = 8192;
  int32_t reserved_answer_and_ask_tokens = 512;
  int32_t hoisted_fewshot_tokens = 0;
  int32_t media_tokens_allocated = 0;
  int32_t text_tokens_before_trunc = 0;
  int32_t text_tokens_after_trunc = 0;
  int32_t applied_vision_max_tokens = 256;
  bool vision_budget_downshifted = false;
  bool state_text_truncated = false;
};

struct MediaFacts {
  std::vector<VisualItemFacts> images;
  std::vector<PdfPageFacts> pdf_pages;
  std::vector<AudioStreamFacts> audio_streams;
  std::optional<AvSyncFacts> av_sync;
  MediaBudgetFacts budget;

  [[nodiscard]] bool empty() const noexcept {
    return images.empty() && pdf_pages.empty() && audio_streams.empty();
  }

  [[nodiscard]] nano_mm::MediaUrgencyFacts to_urgency_facts() const {
    nano_mm::MediaUrgencyFacts out{};
    for (const auto& img : images) {
      if (img.severe_downscale_warning) out.severe_downscale_warning = true;
    }
    for (const auto& pg : pdf_pages) {
      if (pg.page_visual.severe_downscale_warning) out.severe_downscale_warning = true;
    }
    for (const auto& aud : audio_streams) {
      if (aud.near_silent) out.near_silent_audio = true;
      for (const auto& ev : aud.ast_events) {
        if (ev.is_hazard_class && ev.prob > out.max_hazard_prob) {
          out.has_hazard_audio = true;
          out.max_hazard_prob = ev.prob;
          out.top_hazard_label = ev.label;
        }
      }
    }
    return out;
  }

  [[nodiscard]] nano_mm::RouteMediaRequirements to_route_requirements() const noexcept {
    nano_mm::RouteMediaRequirements req{};
    req.requires_vision = !images.empty() || !pdf_pages.empty() || av_sync.has_value();
    req.requires_audio = !audio_streams.empty();
    req.requires_av_sync = av_sync.has_value() && !audio_streams.empty();
    for (const auto& pg : pdf_pages) {
      if (pg.is_scanned_image_page || pg.page_visual.severe_downscale_warning) {
        req.requires_dense_ocr = true;
      }
    }
    for (const auto& img : images) {
      if (img.severe_downscale_warning) req.requires_dense_ocr = true;
    }
    return req;
  }
};

// ---------------------------------------------------------------------------
// Determinist 1: VisualGeometryDeterminist
// ---------------------------------------------------------------------------
struct VisualGeometryDeterminist {
  [[nodiscard]] static VisualItemFacts analyze(
      const kps::keel::gemma4::ImageBuffer& img,
      const kps::keel::biweave_vision::PreprocessedBiweaveClip& clip,
      uint32_t index_1based,
      uint32_t total_items,
      const std::array<uint8_t, 32>& content_sha256,
      int32_t patch_size = 16) {
    VisualItemFacts out{};
    out.index_1based = std::max<uint32_t>(1u, index_1based);
    out.total_items = std::max<uint32_t>(out.index_1based, total_items);
    out.src_w = static_cast<int32_t>(img.width);
    out.src_h = static_cast<int32_t>(img.height);
    out.resized_w = clip.grid_w * patch_size;
    out.resized_h = clip.grid_h * patch_size;
    out.merged_h = clip.merged_h;
    out.merged_w = clip.merged_w;
    out.content_sha256 = content_sha256;

    const int32_t n_toks = std::max<int32_t>(1, out.merged_h * out.merged_w);
    out.effective_px_per_tok =
        static_cast<float>(static_cast<double>(out.src_w) * static_cast<double>(out.src_h) /
                           static_cast<double>(n_toks));
    out.severe_downscale_warning = (out.effective_px_per_tok > 4096.0f);

    if (img.width == 0u || img.height == 0u ||
        img.rgb_f32.size() < static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 3u) {
      return out;
    }

    // Subsample up to 128x128 grid for sub-millisecond O(1) luma quantiles + Laplacian sharpness.
    const uint32_t stride_x = std::max<uint32_t>(1u, img.width / 128u);
    const uint32_t stride_y = std::max<uint32_t>(1u, img.height / 128u);
    const uint32_t sw = (img.width + stride_x - 1u) / stride_x;
    const uint32_t sh = (img.height + stride_y - 1u) / stride_y;
    std::vector<float> luma;
    luma.resize(static_cast<size_t>(sw) * static_cast<size_t>(sh));
    for (uint32_t sy = 0u; sy < sh; ++sy) {
      const uint32_t y = std::min(img.height - 1u, sy * stride_y);
      for (uint32_t sx = 0u; sx < sw; ++sx) {
        const uint32_t x = std::min(img.width - 1u, sx * stride_x);
        const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(img.width) + static_cast<size_t>(x)) * 3u;
        const float r = img.rgb_f32[o + 0u];
        const float g = img.rgb_f32[o + 1u];
        const float b = img.rgb_f32[o + 2u];
        luma[static_cast<size_t>(sy) * static_cast<size_t>(sw) + static_cast<size_t>(sx)] =
            0.2126f * r + 0.7152f * g + 0.0722f * b;
      }
    }

    if (sw >= 3u && sh >= 3u) {
      double lap_sq = 0.0;
      size_t lap_n = 0u;
      for (uint32_t y = 1u; y + 1u < sh; ++y) {
        for (uint32_t x = 1u; x + 1u < sw; ++x) {
          const float c = luma[static_cast<size_t>(y) * sw + x];
          const float n = luma[static_cast<size_t>(y - 1u) * sw + x];
          const float s = luma[static_cast<size_t>(y + 1u) * sw + x];
          const float w = luma[static_cast<size_t>(y) * sw + (x - 1u)];
          const float e = luma[static_cast<size_t>(y) * sw + (x + 1u)];
          const double d = static_cast<double>(4.0f * c - n - s - w - e);
          lap_sq += d * d;
          ++lap_n;
        }
      }
      if (lap_n > 0u) {
        out.laplacian_sharpness = static_cast<float>(lap_sq / static_cast<double>(lap_n));
      }
    }

    std::vector<float> sorted_luma = luma;
    std::sort(sorted_luma.begin(), sorted_luma.end());
    auto pct = [&](double q) -> float {
      if (sorted_luma.empty()) return 0.0f;
      const size_t idx = std::min(
          sorted_luma.size() - 1u,
          static_cast<size_t>(std::llround(q * static_cast<double>(sorted_luma.size() - 1u))));
      return sorted_luma[idx];
    };
    out.luma_p05 = pct(0.05);
    out.luma_p50 = pct(0.50);
    out.luma_p95 = pct(0.95);
    out.low_contrast_warning = ((out.luma_p95 - out.luma_p05) < 0.12f);
    return out;
  }

  [[nodiscard]] static std::string format_header(const VisualItemFacts& f) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "[img=%u/%u grid=%dx%d px=%dx%d]",
                  f.index_1based, f.total_items, f.merged_h, f.merged_w, f.src_w, f.src_h);
    return std::string(buf);
  }
};

// ---------------------------------------------------------------------------
// Determinist 2: PdfDocumentDeterminist
// ---------------------------------------------------------------------------
struct PdfDocumentDeterminist {
  [[nodiscard]] static PdfPageFacts analyze_page(
      int32_t page_1based,
      int32_t total_pages,
      int32_t rendered_dpi,
      std::string_view pdftotext_text,
      const kps::keel::gemma4::ImageBuffer& img,
      const kps::keel::biweave_vision::PreprocessedBiweaveClip& clip,
      const std::array<uint8_t, 32>& content_sha256) {
    PdfPageFacts pf{};
    pf.page_1based = std::max<int32_t>(1, page_1based);
    pf.total_pages = std::max<int32_t>(pf.page_1based, total_pages);
    pf.rendered_dpi = rendered_dpi;
    int32_t non_ws = 0;
    for (unsigned char c : pdftotext_text) {
      if (c > ' ') ++non_ws;
    }
    pf.pdftotext_char_count = non_ws;
    pf.page_visual = VisualGeometryDeterminist::analyze(
        img, clip, static_cast<uint32_t>(pf.page_1based),
        static_cast<uint32_t>(pf.total_pages), content_sha256);
    const float contrast = pf.page_visual.luma_p95 - pf.page_visual.luma_p05;
    pf.is_scanned_image_page = (pf.pdftotext_char_count < 32 && contrast >= 0.05f);
    pf.recommended_vision_max_tokens = pf.is_scanned_image_page ? 512 : 256;
    return pf;
  }

  [[nodiscard]] static std::string format_page_header(const PdfPageFacts& pf) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "[pdf_page=%d/%d dpi=%d grid=%dx%d mode=%s]",
                  pf.page_1based, pf.total_pages, pf.rendered_dpi,
                  pf.page_visual.merged_h, pf.page_visual.merged_w,
                  pf.is_scanned_image_page ? "scan" : "hybrid");
    return std::string(buf);
  }
};

// ---------------------------------------------------------------------------
// Determinist 3: AcousticProsodyDeterminist (+ AstAudioTagger Fusion)
// ---------------------------------------------------------------------------
struct AcousticProsodyDeterminist {
  [[nodiscard]] static bool is_hazard_audioset_label(std::string_view label) {
    const std::string low = nano_mm::ascii_lower(label);
    constexpr std::array<std::string_view, 9> kHazards = {
        "siren", "smoke detector", "smoke alarm", "fire alarm",
        "screaming", "explosion", "glass", "alarm", "gunshot"};
    for (std::string_view h : kHazards) {
      if (low.find(h) != std::string::npos) return true;
    }
    return false;
  }

  [[nodiscard]] static AudioStreamFacts analyze(
      std::span<const float> pcm_16khz,
      int32_t orig_sample_rate_hz,
      int32_t num_aut_tokens,
      const std::array<uint8_t, 32>& pcm_sha256,
      const kps::keel::ast::AstTagResult* opt_ast = nullptr) {
    AudioStreamFacts out{};
    out.orig_sample_rate_hz = (orig_sample_rate_hz > 0) ? orig_sample_rate_hz : 16000;
    out.num_aut_tokens = num_aut_tokens;
    out.pcm_sha256 = pcm_sha256;
    if (pcm_16khz.empty()) {
      out.near_silent = true;
      return out;
    }

    out.duration_s = static_cast<double>(pcm_16khz.size()) / 16000.0;
    double sum_sq = 0.0;
    float peak = 0.0f;
    size_t clipped = 0u;
    for (float x : pcm_16khz) {
      if (!std::isfinite(x)) continue;
      const float ax = std::fabs(x);
      if (ax > peak) peak = ax;
      if (ax >= 0.999f) ++clipped;
      sum_sq += static_cast<double>(x) * static_cast<double>(x);
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(pcm_16khz.size()));
    out.rms_dbfs = (rms > 1e-6) ? static_cast<float>(20.0 * std::log10(rms)) : -120.0f;
    out.peak_dbfs = (peak > 1e-6f) ? static_cast<float>(20.0 * std::log10(static_cast<double>(peak))) : -120.0f;
    out.clipped_sample_ratio = static_cast<float>(static_cast<double>(clipped) / static_cast<double>(pcm_16khz.size()));
    out.near_silent = (out.rms_dbfs < -55.0f);

    // Deterministic 20 ms (320-sample) frame-energy VAD ratio (-45 dBFS threshold).
    constexpr size_t kFrame = 320u;
    size_t active_frames = 0u;
    size_t total_frames = 0u;
    for (size_t off = 0u; off < pcm_16khz.size(); off += kFrame) {
      const size_t n = std::min(kFrame, pcm_16khz.size() - off);
      double fsq = 0.0;
      for (size_t i = 0u; i < n; ++i) {
        const float v = pcm_16khz[off + i];
        fsq += static_cast<double>(v) * static_cast<double>(v);
      }
      const double frms = std::sqrt(fsq / static_cast<double>(n));
      if (frms > 0.005623) ++active_frames;  // > -45 dBFS
      ++total_frames;
    }
    out.active_voice_ratio =
        (total_frames > 0u) ? static_cast<float>(static_cast<double>(active_frames) / static_cast<double>(total_frames))
                            : 0.0f;

    if (opt_ast != nullptr && !opt_ast->overall.tags.empty()) {
      out.pure_speech_only = kps::keel::ast::AstAudioTagger::is_pure_speech_only(
          opt_ast->overall.tags, 0.50f, 0.25f);
      if (!out.pure_speech_only) {
        for (const auto& t : opt_ast->overall.tags) {
          AcousticEventFact ef{};
          ef.t_start_s = 0.0f;
          ef.t_end_s = static_cast<float>(out.duration_s);
          ef.label = kps::keel::biweave_vision::sanitize_biweave_untrusted_text(t.label);
          ef.prob = t.prob;
          ef.is_hazard_class = is_hazard_audioset_label(ef.label);
          if (!ef.label.empty()) out.ast_events.push_back(std::move(ef));
        }
      }
    }
    return out;
  }

  [[nodiscard]] static std::string format_chunk_header(
      uint32_t chunk_1based,
      uint32_t total_chunks,
      int64_t start_ms,
      int64_t end_ms,
      const AudioStreamFacts* opt_facts = nullptr) {
    const double s0 = std::max(0.0, static_cast<double>(start_ms) / 1000.0);
    const double s1 = std::max(s0, static_cast<double>(end_ms) / 1000.0);
    char head[128];
    std::snprintf(head, sizeof(head), "[audio=%u/%u t=%04.1fs-%04.1fs",
                  std::max<uint32_t>(1u, chunk_1based),
                  std::max<uint32_t>(std::max<uint32_t>(1u, chunk_1based), total_chunks),
                  s0, s1);
    std::string out(head);
    if (opt_facts != nullptr && !opt_facts->pure_speech_only && !opt_facts->ast_events.empty()) {
      out += " events=\"";
      const size_t n = std::min<size_t>(opt_facts->ast_events.size(), 4u);
      for (size_t i = 0u; i < n; ++i) {
        if (i > 0u) out += ", ";
        char pbuf[16];
        std::snprintf(pbuf, sizeof(pbuf), "%.2f", static_cast<double>(opt_facts->ast_events[i].prob));
        out += opt_facts->ast_events[i].label + " (" + pbuf + ")";
      }
      out.push_back('"');
    }
    out.push_back(']');
    return out;
  }
};

// ---------------------------------------------------------------------------
// Determinist 4: TemporalAvSyncDeterminist
// ---------------------------------------------------------------------------
struct TemporalAvSyncDeterminist {
  [[nodiscard]] static AvSyncFacts analyze_video(
      const kps::keel::biweave_vision::BiweaveIngestedVideo& vid) noexcept {
    AvSyncFacts out{};
    out.num_video_frame_pairs = static_cast<uint32_t>(vid.pairs.size());
    for (const auto& pr : vid.pairs) {
      if (pr.odd_tail_duplicated) out.odd_tail_frame_duplicated = true;
    }
    if (!vid.pairs.empty()) {
      out.video_span_s =
          static_cast<double>(std::max<int64_t>(0, vid.pairs.back().t_end_ms - vid.pairs.front().t_start_ms)) / 1000.0;
    }
    if (!vid.audio_chunks.empty()) {
      out.audio_span_s =
          static_cast<double>(std::max<int64_t>(0, vid.audio_chunks.back().end_ms - vid.audio_chunks.front().start_ms)) /
          1000.0;
    }
    out.av_duration_drift_s = std::fabs(out.video_span_s - out.audio_span_s);
    return out;
  }

  [[nodiscard]] static std::string format_video_pair_header(
      uint32_t pair_1based,
      uint32_t total_pairs,
      int64_t start_ms,
      int64_t end_ms,
      int32_t merged_h,
      int32_t merged_w) {
    const double s0 = std::max(0.0, static_cast<double>(start_ms) / 1000.0);
    const double s1 = std::max(s0, static_cast<double>(end_ms) / 1000.0);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "[video_pair=%u/%u t=%04.1fs-%04.1fs grid=%dx%d]",
                  std::max<uint32_t>(1u, pair_1based),
                  std::max<uint32_t>(std::max<uint32_t>(1u, pair_1based), total_pairs),
                  s0, s1, merged_h, merged_w);
    return std::string(buf);
  }
};

// ---------------------------------------------------------------------------
// Determinist 5: BiweaveBudgetDeterminist
// ---------------------------------------------------------------------------
struct BiweaveBudgetDeterminist {
  [[nodiscard]] static MediaBudgetFacts plan(
      int32_t max_ctx_tokens,
      int32_t reserved_answer_and_ask_tokens,
      int32_t hoisted_fewshot_tokens,
      int32_t num_visual_items,
      int32_t audio_tokens,
      int32_t text_tokens,
      int32_t requested_vision_max_tokens) noexcept {
    MediaBudgetFacts out{};
    out.max_ctx_tokens = std::max<int32_t>(256, max_ctx_tokens);
    out.reserved_answer_and_ask_tokens = std::max<int32_t>(64, reserved_answer_and_ask_tokens);
    out.hoisted_fewshot_tokens = std::max<int32_t>(0, hoisted_fewshot_tokens);
    out.text_tokens_before_trunc = std::max<int32_t>(0, text_tokens);

    const int32_t usable = std::max<int32_t>(
        0, out.max_ctx_tokens - out.reserved_answer_and_ask_tokens - out.hoisted_fewshot_tokens);
    const int32_t aud_tok = std::max<int32_t>(0, audio_tokens);

    // Continuous Biweave smart_resize budget ladder (leaving 12.5 Hz audio lossless up to budget).
    const std::array<int32_t, 6> ladder = {
        std::max<int32_t>(64, requested_vision_max_tokens), 512, 384, 256, 144, 64};
    int32_t chosen_vis_cap = ladder[0];
    if (num_visual_items > 0) {
      for (int32_t cap : ladder) {
        if (cap > requested_vision_max_tokens && cap != ladder[0]) continue;
        chosen_vis_cap = cap;
        const int64_t vis_total = static_cast<int64_t>(num_visual_items) * static_cast<int64_t>(cap);
        if (vis_total + aud_tok + out.text_tokens_before_trunc <= usable) {
          break;
        }
      }
      out.vision_budget_downshifted = (chosen_vis_cap < requested_vision_max_tokens);
    }
    out.applied_vision_max_tokens = chosen_vis_cap;
    out.media_tokens_allocated =
        static_cast<int32_t>(std::min<int64_t>(
            usable,
            static_cast<int64_t>(std::max<int32_t>(0, num_visual_items)) * chosen_vis_cap + aud_tok));
    const int32_t text_budget = std::max<int32_t>(0, usable - out.media_tokens_allocated);
    out.text_tokens_after_trunc = std::min(out.text_tokens_before_trunc, text_budget);
    out.state_text_truncated = (out.text_tokens_after_trunc < out.text_tokens_before_trunc);
    return out;
  }
};

}  // namespace kps::serve::tetractys
