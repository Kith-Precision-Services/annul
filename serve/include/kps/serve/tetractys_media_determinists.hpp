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
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kps::serve::tetractys {

// Canonical Biweave vision token escalation tiers (32-px spatial unit smart_resize ladder).
inline constexpr uint32_t kBiweaveTierTriage = 144u;
inline constexpr uint32_t kBiweaveTierInspect = 384u;
inline constexpr uint32_t kBiweaveTierFine = 512u;
inline constexpr uint32_t kBiweaveTierUltra = 1024u;

// ---------------------------------------------------------------------------
// Zero-copy RGB8 view / buffer + pixel bounding box + 32-px Biweave grid math
// ---------------------------------------------------------------------------
struct Rgb8View {
  uint32_t width = 0;
  uint32_t height = 0;
  const uint8_t* rgb = nullptr;  // tightly packed [height, width, 3]

  [[nodiscard]] bool valid() const noexcept {
    return width > 0u && height > 0u && rgb != nullptr;
  }

  [[nodiscard]] std::array<uint8_t, 3> pixel(uint32_t x, uint32_t y) const noexcept {
    const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3u;
    return {rgb[o + 0u], rgb[o + 1u], rgb[o + 2u]};
  }
};

struct Rgb8Image {
  uint32_t width = 0;
  uint32_t height = 0;
  std::vector<uint8_t> rgb;

  [[nodiscard]] Rgb8View view() const noexcept {
    return Rgb8View{width, height, rgb.empty() ? nullptr : rgb.data()};
  }
};

struct PixelRect {
  uint32_t x0 = 0;
  uint32_t y0 = 0;
  uint32_t x1 = 0;
  uint32_t y1 = 0;

  [[nodiscard]] uint32_t width() const noexcept { return (x1 > x0) ? (x1 - x0) : 0u; }
  [[nodiscard]] uint32_t height() const noexcept { return (y1 > y0) ? (y1 - y0) : 0u; }
  [[nodiscard]] uint64_t area() const noexcept {
    return static_cast<uint64_t>(width()) * static_cast<uint64_t>(height());
  }
};

struct BiweaveGridGeometry {
  uint32_t src_w = 0;
  uint32_t src_h = 0;
  uint32_t resized_w = 0;
  uint32_t resized_h = 0;
  uint32_t merged_h = 0;
  uint32_t merged_w = 0;
  uint32_t num_merged_tokens = 0;
  float effective_px_per_tok = 1024.0f;
  bool severe_downscale_warning = false;
};

[[nodiscard]] inline BiweaveGridGeometry compute_biweave_grid(
    uint32_t src_w, uint32_t src_h, uint32_t vision_max_tokens) noexcept {
  constexpr uint32_t kSpatialUnit = 32u;  // 16-px patch * 2x2 merger
  const uint32_t w = std::max<uint32_t>(1u, src_w);
  const uint32_t h = std::max<uint32_t>(1u, src_h);
  const uint32_t max_tok = std::max<uint32_t>(1u, vision_max_tokens);
  const double max_px = static_cast<double>(max_tok) *
                        static_cast<double>(kSpatialUnit) * static_cast<double>(kSpatialUnit);
  const double src_px = static_cast<double>(w) * static_cast<double>(h);

  double scaled_w = static_cast<double>(w);
  double scaled_h = static_cast<double>(h);
  if (src_px > max_px) {
    const double scale = std::sqrt(max_px / src_px);
    scaled_w = std::max(static_cast<double>(kSpatialUnit), scaled_w * scale);
    scaled_h = std::max(static_cast<double>(kSpatialUnit), scaled_h * scale);
  }

  uint32_t rw = std::max<uint32_t>(
      1u, static_cast<uint32_t>(std::llround(scaled_w / static_cast<double>(kSpatialUnit)))) * kSpatialUnit;
  uint32_t rh = std::max<uint32_t>(
      1u, static_cast<uint32_t>(std::llround(scaled_h / static_cast<double>(kSpatialUnit)))) * kSpatialUnit;

  while ((rw / kSpatialUnit) * (rh / kSpatialUnit) > max_tok &&
         (rw > kSpatialUnit || rh > kSpatialUnit)) {
    if (rw >= rh && rw > kSpatialUnit) {
      rw -= kSpatialUnit;
    } else if (rh > kSpatialUnit) {
      rh -= kSpatialUnit;
    } else {
      break;
    }
  }

  const uint32_t merged_w = std::max<uint32_t>(1u, rw / kSpatialUnit);
  const uint32_t merged_h = std::max<uint32_t>(1u, rh / kSpatialUnit);
  const uint32_t num_merged_tokens = merged_w * merged_h;
  const float eff_px = static_cast<float>(src_px / static_cast<double>(num_merged_tokens));

  BiweaveGridGeometry g{};
  g.src_w = w;
  g.src_h = h;
  g.resized_w = rw;
  g.resized_h = rh;
  g.merged_h = merged_h;
  g.merged_w = merged_w;
  g.num_merged_tokens = num_merged_tokens;
  g.effective_px_per_tok = eff_px;
  g.severe_downscale_warning = (eff_px > 4096.0f);
  return g;
}

// ---------------------------------------------------------------------------
// Color Sense types (HSV + CIE OKLab with 256-entry sRGB->linear LUT)
// ---------------------------------------------------------------------------
enum class NamedColor : uint8_t {
  Red = 0,
  Orange = 1,
  Yellow = 2,
  Green = 3,
  Cyan = 4,
  Blue = 5,
  Purple = 6,
  Magenta = 7,
  Brown = 8,
  Black = 9,
  Gray = 10,
  White = 11,
};

[[nodiscard]] constexpr std::string_view named_color_str(NamedColor c) noexcept {
  switch (c) {
    case NamedColor::Red: return "red";
    case NamedColor::Orange: return "orange";
    case NamedColor::Yellow: return "yellow";
    case NamedColor::Green: return "green";
    case NamedColor::Cyan: return "cyan";
    case NamedColor::Blue: return "blue";
    case NamedColor::Purple: return "purple";
    case NamedColor::Magenta: return "magenta";
    case NamedColor::Brown: return "brown";
    case NamedColor::Black: return "black";
    case NamedColor::Gray: return "gray";
    case NamedColor::White: return "white";
  }
  return "black";
}

struct OkLab {
  float l = 0.0f;
  float a = 0.0f;
  float b = 0.0f;
};

struct Hsv {
  float h_deg = 0.0f;
  float s = 0.0f;
  float v = 0.0f;
};

struct ColorSwatch {
  NamedColor name = NamedColor::Black;
  std::array<uint8_t, 3> rgb{0u, 0u, 0u};
  std::string hex = "#000000";
  Hsv hsv{};
  OkLab oklab{};
  float fg_share = 0.0f;
};

struct ColorSenseResult {
  NamedColor background_name = NamedColor::Black;
  std::array<uint8_t, 3> background_rgb{0u, 0u, 0u};
  std::string background_hex = "#000000";
  ColorSwatch primary_fg{};
  std::optional<ColorSwatch> secondary_fg;
  float fg_pixel_ratio = 0.0f;
  // Positive on purple/magenta opponent side (a* > 0, b* < 0), negative on green side (a* < 0).
  float purple_vs_green_oklab_axis = 0.0f;
  float fg_bg_oklab_delta = 0.0f;
};

// ---------------------------------------------------------------------------
// Geometry & layout types (4-CC Union-Find + convexity + fill + radial CV)
// ---------------------------------------------------------------------------
enum class ShapeLayoutClass : uint8_t {
  Circle = 0,
  Square = 1,
  Rectangle = 2,
  Triangle = 3,
  SingleGlyph = 4,
  TextDocument = 5,
  Empty = 6,
  Irregular = 7,
};

[[nodiscard]] constexpr std::string_view shape_layout_str(ShapeLayoutClass c) noexcept {
  switch (c) {
    case ShapeLayoutClass::Circle: return "circle";
    case ShapeLayoutClass::Square: return "square";
    case ShapeLayoutClass::Rectangle: return "rectangle";
    case ShapeLayoutClass::Triangle: return "triangle";
    case ShapeLayoutClass::SingleGlyph: return "single_glyph";
    case ShapeLayoutClass::TextDocument: return "text_document";
    case ShapeLayoutClass::Empty: return "empty";
    case ShapeLayoutClass::Irregular: return "irregular";
  }
  return "empty";
}

[[nodiscard]] constexpr bool is_geometric_primitive(ShapeLayoutClass c) noexcept {
  return c == ShapeLayoutClass::Circle || c == ShapeLayoutClass::Square ||
         c == ShapeLayoutClass::Rectangle || c == ShapeLayoutClass::Triangle;
}

struct GeometryResult {
  ShapeLayoutClass layout_class = ShapeLayoutClass::Empty;
  uint32_t object_count = 0;
  std::optional<PixelRect> foreground_bbox;
  float primary_aspect_ratio = 0.0f;
  float primary_fill_ratio = 0.0f;
  float radial_cv = 0.0f;
  float convex_run_purity = 0.0f;
  bool center_filled = false;
  std::array<float, 4> corner_occupancy{0.0f, 0.0f, 0.0f, 0.0f};  // TL, TR, BL, BR
  float width_taper_ratio = 0.0f;  // min(top_w, bot_w) / max(top_w, bot_w)
};

// ---------------------------------------------------------------------------
// Text/OCR resolution escalation & tight ROI cropper types
// ---------------------------------------------------------------------------
enum class EscalationReason : uint8_t {
  DenseTextOrSmallSerif = 0,
  SmallGlyphAliasingRisk = 1,
  SparseBlankCanvasRoiCrop = 2,
  LowContrastWarning = 3,
  SevereDownscaleWarning = 4,
};

[[nodiscard]] constexpr std::string_view escalation_reason_str(EscalationReason r) noexcept {
  switch (r) {
    case EscalationReason::DenseTextOrSmallSerif: return "dense_text_or_small_serif";
    case EscalationReason::SmallGlyphAliasingRisk: return "small_glyph_aliasing_risk";
    case EscalationReason::SparseBlankCanvasRoiCrop: return "sparse_blank_canvas_roi_crop";
    case EscalationReason::LowContrastWarning: return "low_contrast_warning";
    case EscalationReason::SevereDownscaleWarning: return "severe_downscale_warning";
  }
  return "unknown";
}

struct RoiCropPlan {
  PixelRect crop_rect{};
  float area_ratio = 1.0f;
  float linear_zoom_gain = 1.0f;
  bool recommend_crop = false;
};

struct BiweaveBudgetResult {
  BiweaveGridGeometry grid_at_default_cap{};
  BiweaveGridGeometry grid_at_recommended_cap{};
  float luma_p01 = 0.0f;
  float luma_p05 = 0.0f;
  float luma_p50 = 0.0f;
  float luma_p95 = 0.0f;
  float luma_p99 = 0.0f;
  float laplacian_sharpness = 0.0f;
  float sobel_gx_mean = 0.0f;
  float sobel_gy_mean = 0.0f;
  float sobel_edge_density = 0.0f;
  float otsu_bimodal_separability = 0.0f;
  uint32_t est_text_line_count = 0;
  uint32_t glyph_component_count = 0;
  float est_glyph_height_px = 0.0f;
  float glyph_px_per_biweave_patch = 0.0f;
  bool low_contrast_warning = false;
  uint32_t recommended_vision_max_tokens = kBiweaveTierTriage;
  std::vector<EscalationReason> escalation_reasons;
  std::optional<RoiCropPlan> roi_plan;
};

struct VisualItemFacts {
  uint32_t index_1based = 1;
  uint32_t total_items = 1;
  int32_t src_w = 0, src_h = 0;          // Exact decoded dimensions pre-resize
  int32_t resized_w = 0, resized_h = 0;  // Biweave 32-px-aligned smart_resize dimensions
  int32_t merged_h = 0, merged_w = 0;    // Exact 2x2 post-merger token grid (tokens = merged_h * merged_w)
  float effective_px_per_tok = 1024.0f;  // (src_w * src_h) / max(1, merged_h * merged_w)
  float luma_p05 = 0.0f, luma_p50 = 0.0f, luma_p95 = 0.0f;
  float laplacian_sharpness = 0.0f;      // Deterministic 3x3 Laplacian focus score
  bool low_contrast_warning = false;     // (luma_p99 - luma_p01) < 0.12f (sparse-ink safe)
  bool severe_downscale_warning = false; // effective_px_per_tok > 4096.0f (tiny glyphs at risk)
  std::array<uint8_t, 32> content_sha256{};
  // Extended zero-dependency visual determinist telemetry (default-initialized for ABI/API compatibility).
  float luma_p01 = 0.0f;
  float luma_p99 = 0.0f;
  ColorSenseResult color{};
  GeometryResult geometry{};
  BiweaveBudgetResult text_budget{};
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
      if (img.severe_downscale_warning ||
          img.geometry.layout_class == ShapeLayoutClass::TextDocument ||
          img.text_budget.recommended_vision_max_tokens >= kBiweaveTierFine) {
        req.requires_dense_ocr = true;
      }
    }
    return req;
  }
};

// ---------------------------------------------------------------------------
// Internal zero-copy pixel source adapters & fast color / geometry / OCR kernels
// ---------------------------------------------------------------------------
namespace detail {

[[nodiscard]] inline uint32_t div_ceil_u32(uint32_t a, uint32_t b) noexcept {
  return (b == 0u || a == 0u) ? 0u : ((a - 1u) / b + 1u);
}

[[nodiscard]] inline uint8_t f32_to_u8(float v) noexcept {
  const float s = std::clamp(v * 255.0f + 0.5f, 0.0f, 255.0f);
  return static_cast<uint8_t>(s);
}

struct ImageBufferPixelSource {
  uint32_t width = 0;
  uint32_t height = 0;
  const float* rgb_f32 = nullptr;

  [[nodiscard]] std::array<uint8_t, 3> pixel_u8(uint32_t x, uint32_t y) const noexcept {
    const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3u;
    return {f32_to_u8(rgb_f32[o + 0u]), f32_to_u8(rgb_f32[o + 1u]), f32_to_u8(rgb_f32[o + 2u])};
  }

  [[nodiscard]] float luma_f32(uint32_t x, uint32_t y) const noexcept {
    const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3u;
    return std::clamp(
        0.2126f * rgb_f32[o + 0u] + 0.7152f * rgb_f32[o + 1u] + 0.0722f * rgb_f32[o + 2u],
        0.0f, 1.0f);
  }
};

struct Rgb8PixelSource {
  uint32_t width = 0;
  uint32_t height = 0;
  const uint8_t* rgb = nullptr;

  [[nodiscard]] std::array<uint8_t, 3> pixel_u8(uint32_t x, uint32_t y) const noexcept {
    const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3u;
    return {rgb[o + 0u], rgb[o + 1u], rgb[o + 2u]};
  }

  [[nodiscard]] float luma_f32(uint32_t x, uint32_t y) const noexcept {
    const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3u;
    return (0.2126f * static_cast<float>(rgb[o + 0u]) +
            0.7152f * static_cast<float>(rgb[o + 1u]) +
            0.0722f * static_cast<float>(rgb[o + 2u])) * (1.0f / 255.0f);
  }
};

[[nodiscard]] inline uint8_t rgb_linf_dist(
    const std::array<uint8_t, 3>& a, const std::array<uint8_t, 3>& b) noexcept {
  const int dr = std::abs(static_cast<int>(a[0]) - static_cast<int>(b[0]));
  const int dg = std::abs(static_cast<int>(a[1]) - static_cast<int>(b[1]));
  const int db = std::abs(static_cast<int>(a[2]) - static_cast<int>(b[2]));
  return static_cast<uint8_t>(std::max(dr, std::max(dg, db)));
}

[[nodiscard]] inline std::string format_hex(const std::array<uint8_t, 3>& rgb) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "#%02x%02x%02x",
                static_cast<unsigned>(rgb[0]),
                static_cast<unsigned>(rgb[1]),
                static_cast<unsigned>(rgb[2]));
  return std::string(buf);
}

// Precomputed 256-entry sRGB -> linear LUT (eliminates powf(2.4) on hot pixel path).
[[nodiscard]] inline const std::array<float, 256>& srgb_to_linear_lut() noexcept {
  static const std::array<float, 256> kLut = []() {
    std::array<float, 256> t{};
    for (size_t i = 0u; i < 256u; ++i) {
      const float x = static_cast<float>(i) * (1.0f / 255.0f);
      t[i] = (x <= 0.04045f) ? (x / 12.92f) : std::pow((x + 0.055f) / 1.055f, 2.4f);
    }
    return t;
  }();
  return kLut;
}

// Exact sRGB -> CIE OKLab conversion (Bjorn Ottosson 2020) using O(1) linear LUT.
[[nodiscard]] inline OkLab rgb_to_oklab(const std::array<uint8_t, 3>& rgb) noexcept {
  const auto& lut = srgb_to_linear_lut();
  const float r = lut[rgb[0]];
  const float g = lut[rgb[1]];
  const float b = lut[rgb[2]];

  const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
  const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
  const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;

  const float l_ = std::cbrtf(l);
  const float m_ = std::cbrtf(m);
  const float s_ = std::cbrtf(s);

  return OkLab{
      0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
      1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
      0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_,
  };
}

[[nodiscard]] inline float oklab_dist(const OkLab& x, const OkLab& y) noexcept {
  const float dl = x.l - y.l;
  const float da = x.a - y.a;
  const float db = x.b - y.b;
  return std::sqrt(dl * dl + da * da + db * db);
}

[[nodiscard]] inline Hsv rgb_to_hsv(const std::array<uint8_t, 3>& rgb) noexcept {
  const float r = static_cast<float>(rgb[0]) * (1.0f / 255.0f);
  const float g = static_cast<float>(rgb[1]) * (1.0f / 255.0f);
  const float b = static_cast<float>(rgb[2]) * (1.0f / 255.0f);
  const float mx = std::max(r, std::max(g, b));
  const float mn = std::min(r, std::min(g, b));
  const float delta = mx - mn;

  float h_deg = 0.0f;
  if (delta > 1e-6f) {
    if (std::fabs(mx - r) <= 1e-6f) {
      h_deg = 60.0f * std::fmod((g - b) / delta, 6.0f);
      if (h_deg < 0.0f) h_deg += 360.0f;
    } else if (std::fabs(mx - g) <= 1e-6f) {
      h_deg = 60.0f * (((b - r) / delta) + 2.0f);
    } else {
      h_deg = 60.0f * (((r - g) / delta) + 4.0f);
    }
  }
  const float s = (mx <= 1e-6f) ? 0.0f : (delta / mx);
  return Hsv{h_deg, s, mx};
}

struct ClassifiedColor {
  NamedColor name = NamedColor::Black;
  Hsv hsv{};
  OkLab oklab{};
};

// Dual-space HSV + CIE OKLab classifier with explicit non-spectral purple/violet vs green/blue gate.
[[nodiscard]] inline ClassifiedColor classify_rgb_color(const std::array<uint8_t, 3>& rgb) noexcept {
  const Hsv hsv = rgb_to_hsv(rgb);
  const OkLab lab = rgb_to_oklab(rgb);
  const float chroma = std::sqrt(lab.a * lab.a + lab.b * lab.b);

  if (hsv.s < 0.16f && chroma < 0.045f) {
    const NamedColor nm = (lab.l < 0.30f || hsv.v < 0.22f)
                              ? NamedColor::Black
                              : ((lab.l > 0.85f || hsv.v > 0.86f) ? NamedColor::White : NamedColor::Gray);
    return {nm, hsv, lab};
  }
  if (hsv.v < 0.12f && chroma < 0.06f) {
    return {NamedColor::Black, hsv, lab};
  }

  const float h = hsv.h_deg;
  NamedColor nm = NamedColor::Red;
  if (h < 15.0f || h >= 340.0f) {
    nm = NamedColor::Red;
  } else if (h < 42.0f) {
    nm = (hsv.v < 0.52f && lab.l < 0.52f) ? NamedColor::Brown : NamedColor::Orange;
  } else if (h < 72.0f) {
    nm = NamedColor::Yellow;
  } else if (h < 168.0f) {
    // True green never sits at strongly positive OKLab a* (> +0.03).
    nm = (lab.a > 0.03f) ? NamedColor::Yellow : NamedColor::Green;
  } else if (h < 200.0f) {
    nm = NamedColor::Cyan;
  } else if (h < 252.0f) {
    // Violet-leaning indigo with strong positive a* and negative b* crosses into purple.
    nm = (h >= 246.0f && lab.a > 0.08f && lab.b < -0.08f) ? NamedColor::Purple : NamedColor::Blue;
  } else if (h < 318.0f) {
    nm = NamedColor::Purple;
  } else {
    nm = (lab.b < -0.025f) ? NamedColor::Magenta : NamedColor::Red;
  }
  return {nm, hsv, lab};
}

// Fast per-pixel classifier avoiding cbrtf on clear-margin chromatic interiors.
[[nodiscard]] inline NamedColor classify_rgb_fast(const std::array<uint8_t, 3>& rgb) noexcept {
  const uint8_t max_u = std::max(rgb[0], std::max(rgb[1], rgb[2]));
  const uint8_t min_u = std::min(rgb[0], std::min(rgb[1], rgb[2]));
  const uint8_t delta_u = static_cast<uint8_t>(max_u - min_u);

  if (max_u == 0u || static_cast<uint32_t>(delta_u) * 100u < static_cast<uint32_t>(max_u) * 16u) {
    return classify_rgb_color(rgb).name;
  }
  if (max_u < 31u) {
    return NamedColor::Black;
  }

  const Hsv hsv = rgb_to_hsv(rgb);
  const float h = hsv.h_deg;
  const bool near_boundary =
      (h >= 68.0f && h <= 78.0f) ||
      (h >= 160.0f && h <= 172.0f) ||
      (h >= 244.0f && h <= 256.0f) ||
      (h >= 315.0f && h <= 342.0f) ||
      ((h >= 15.0f && h <= 42.0f) && hsv.v < 0.60f);
  if (near_boundary) {
    return classify_rgb_color(rgb).name;
  }

  if (h < 15.0f || h >= 340.0f) return NamedColor::Red;
  if (h < 42.0f) return NamedColor::Orange;
  if (h < 72.0f) return NamedColor::Yellow;
  if (h < 168.0f) return NamedColor::Green;
  if (h < 200.0f) return NamedColor::Cyan;
  if (h < 252.0f) return NamedColor::Blue;
  return NamedColor::Purple;
}

template <typename PixelSrc>
[[nodiscard]] inline std::array<uint8_t, 3> estimate_background_rgb(const PixelSrc& src) noexcept {
  std::array<uint32_t, 256> hr{}, hg{}, hb{};
  uint32_t count = 0u;
  auto add = [&](uint32_t x, uint32_t y) {
    const auto p = src.pixel_u8(x, y);
    ++hr[p[0]];
    ++hg[p[1]];
    ++hb[p[2]];
    ++count;
  };

  const uint32_t w = src.width;
  const uint32_t h = src.height;
  const uint32_t ring = std::min<uint32_t>(2u, std::min(w, h));
  const uint32_t step_x = std::max<uint32_t>(1u, w / 128u);
  const uint32_t step_y = std::max<uint32_t>(1u, h / 128u);

  for (uint32_t dy = 0u; dy < ring; ++dy) {
    for (uint32_t x = 0u; x < w; x += step_x) {
      add(x, dy);
      if (h - 1u - dy != dy) add(x, h - 1u - dy);
    }
  }
  for (uint32_t dx = 0u; dx < ring; ++dx) {
    for (uint32_t y = ring; y + ring < h; y += step_y) {
      add(dx, y);
      if (w - 1u - dx != dx) add(w - 1u - dx, y);
    }
  }

  auto median = [count](const std::array<uint32_t, 256>& hist) -> uint8_t {
    const uint32_t half = count / 2u;
    uint32_t acc = 0u;
    for (size_t i = 0u; i < 256u; ++i) {
      acc += hist[i];
      if (acc > half) return static_cast<uint8_t>(i);
    }
    return 255u;
  };

  return {median(hr), median(hg), median(hb)};
}

template <typename PixelSrc>
[[nodiscard]] inline ColorSenseResult analyze_color_sense_impl(const PixelSrc& src) {
  ColorSenseResult out{};
  if (src.width == 0u || src.height == 0u) return out;

  const auto bg_rgb = estimate_background_rgb(src);
  const auto bg_cls = classify_rgb_color(bg_rgb);
  out.background_name = bg_cls.name;
  out.background_rgb = bg_rgb;
  out.background_hex = format_hex(bg_rgb);

  const uint32_t stride_x = std::max<uint32_t>(1u, src.width / 192u);
  const uint32_t stride_y = std::max<uint32_t>(1u, src.height / 192u);

  // Pass 1: maximum RGB contrast vs border background to reject anti-aliased pastel edge fringes.
  uint8_t max_linf = 0u;
  uint32_t fg_samples = 0u;
  uint32_t total_samples = 0u;
  for (uint32_t y = 0u; y < src.height; y += stride_y) {
    for (uint32_t x = 0u; x < src.width; x += stride_x) {
      const uint8_t d = rgb_linf_dist(src.pixel_u8(x, y), bg_rgb);
      if (d > 24u) {
        ++fg_samples;
        if (d > max_linf) max_linf = d;
      }
      ++total_samples;
    }
  }

  const uint8_t core_thresh = static_cast<uint8_t>(
      std::max<uint32_t>(26u, (static_cast<uint32_t>(max_linf) * 58u) / 100u));

  std::array<uint32_t, 12> bucket_counts{};
  std::array<uint64_t, 12> bucket_r{}, bucket_g{}, bucket_b{};
  uint32_t core_total = 0u;

  if (fg_samples > 0u) {
    for (uint32_t y = 0u; y < src.height; y += stride_y) {
      for (uint32_t x = 0u; x < src.width; x += stride_x) {
        const auto p = src.pixel_u8(x, y);
        if (rgb_linf_dist(p, bg_rgb) >= core_thresh) {
          const size_t idx = static_cast<size_t>(classify_rgb_fast(p));
          ++bucket_counts[idx];
          bucket_r[idx] += p[0];
          bucket_g[idx] += p[1];
          bucket_b[idx] += p[2];
          ++core_total;
        }
      }
    }
  }

  std::array<size_t, 12> order{};
  std::iota(order.begin(), order.end(), 0u);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return bucket_counts[a] > bucket_counts[b];
  });

  auto make_swatch = [&](size_t idx) -> ColorSwatch {
    const uint64_t c = std::max<uint64_t>(1u, bucket_counts[idx]);
    const std::array<uint8_t, 3> avg_rgb = {
        static_cast<uint8_t>(bucket_r[idx] / c),
        static_cast<uint8_t>(bucket_g[idx] / c),
        static_cast<uint8_t>(bucket_b[idx] / c),
    };
    const auto cls = classify_rgb_color(avg_rgb);
    ColorSwatch sw{};
    sw.name = static_cast<NamedColor>(idx);
    sw.rgb = avg_rgb;
    sw.hex = format_hex(avg_rgb);
    sw.hsv = cls.hsv;
    sw.oklab = cls.oklab;
    sw.fg_share = (core_total > 0u)
                      ? (static_cast<float>(bucket_counts[idx]) / static_cast<float>(core_total))
                      : 0.0f;
    return sw;
  };

  if (core_total > 0u) {
    out.primary_fg = make_swatch(order[0]);
    if (static_cast<uint64_t>(bucket_counts[order[1]]) * 100u >=
        static_cast<uint64_t>(core_total) * 12u) {
      out.secondary_fg = make_swatch(order[1]);
    }
  } else {
    out.primary_fg.name = bg_cls.name;
    out.primary_fg.rgb = bg_rgb;
    out.primary_fg.hex = out.background_hex;
    out.primary_fg.hsv = bg_cls.hsv;
    out.primary_fg.oklab = bg_cls.oklab;
    out.primary_fg.fg_share = 0.0f;
  }

  out.fg_pixel_ratio = (total_samples > 0u)
                           ? (static_cast<float>(fg_samples) / static_cast<float>(total_samples))
                           : 0.0f;
  // Project primary_fg onto normalized (+1/sqrt(2), -1/sqrt(2)) in CIE OKLab (a*, b*):
  // purple/magenta sits at (a* > 0, b* < 0) -> positive; green sits at (a* < 0, b* > 0) -> negative.
  constexpr float kInvSqrt2 = 0.7071067811865475244f;
  out.purple_vs_green_oklab_axis =
      (out.primary_fg.oklab.a - out.primary_fg.oklab.b) * kInvSqrt2;
  out.fg_bg_oklab_delta = oklab_dist(out.primary_fg.oklab, bg_cls.oklab);
  return out;
}

struct UnionFind {
  std::vector<uint32_t> parent;

  explicit UnionFind(size_t cap) { parent.reserve(cap); }

  uint32_t make_set() {
    const uint32_t id = static_cast<uint32_t>(parent.size());
    parent.push_back(id);
    return id;
  }

  uint32_t find(uint32_t x) noexcept {
    while (parent[x] != x) {
      const uint32_t p = parent[x];
      parent[x] = parent[p];
      x = p;
    }
    return x;
  }

  uint32_t unite(uint32_t a, uint32_t b) noexcept {
    const uint32_t ra = find(a);
    const uint32_t rb = find(b);
    if (ra == rb) return ra;
    if (ra < rb) {
      parent[rb] = ra;
      return ra;
    }
    parent[ra] = rb;
    return rb;
  }
};

struct ComponentStats {
  uint32_t area = 0;
  uint32_t x0 = 0;
  uint32_t y0 = 0;
  uint32_t x1 = 0;
  uint32_t y1 = 0;
};

struct FgGrid {
  uint32_t gw = 0;
  uint32_t gh = 0;
  uint32_t stride_x = 1;
  uint32_t stride_y = 1;
  std::vector<uint8_t> mask;
  std::vector<uint32_t> labels;
  std::vector<ComponentStats> components;
};

template <typename PixelSrc>
[[nodiscard]] inline FgGrid build_fg_grid(
    const PixelSrc& src, const std::array<uint8_t, 3>& bg_rgb) {
  FgGrid grid{};
  if (src.width == 0u || src.height == 0u) return grid;

  constexpr uint32_t kMaxDim = 192u;
  grid.stride_x = std::max<uint32_t>(1u, div_ceil_u32(src.width, kMaxDim));
  grid.stride_y = std::max<uint32_t>(1u, div_ceil_u32(src.height, kMaxDim));
  grid.gw = div_ceil_u32(src.width, grid.stride_x);
  grid.gh = div_ceil_u32(src.height, grid.stride_y);
  const size_t n = static_cast<size_t>(grid.gw) * static_cast<size_t>(grid.gh);

  grid.mask.assign(n, 0u);
  for (uint32_t gy = 0u; gy < grid.gh; ++gy) {
    const uint32_t sy = std::min(src.height - 1u, gy * grid.stride_y);
    const size_t row_off = static_cast<size_t>(gy) * static_cast<size_t>(grid.gw);
    for (uint32_t gx = 0u; gx < grid.gw; ++gx) {
      const uint32_t sx = std::min(src.width - 1u, gx * grid.stride_x);
      if (rgb_linf_dist(src.pixel_u8(sx, sy), bg_rgb) > 28u) {
        grid.mask[row_off + gx] = 1u;
      }
    }
  }

  // Two-pass 4-connected component labeling with flat Union-Find.
  grid.labels.assign(n, 0u);
  UnionFind uf(256u);
  (void)uf.make_set();  // 0 = background

  for (uint32_t gy = 0u; gy < grid.gh; ++gy) {
    const size_t row_off = static_cast<size_t>(gy) * static_cast<size_t>(grid.gw);
    for (uint32_t gx = 0u; gx < grid.gw; ++gx) {
      const size_t idx = row_off + gx;
      if (grid.mask[idx] == 0u) continue;
      const uint32_t left = (gx > 0u) ? grid.labels[idx - 1u] : 0u;
      const uint32_t up = (gy > 0u) ? grid.labels[idx - static_cast<size_t>(grid.gw)] : 0u;
      if (left == 0u && up == 0u) {
        grid.labels[idx] = uf.make_set();
      } else if (left != 0u && up == 0u) {
        grid.labels[idx] = left;
      } else if (left == 0u && up != 0u) {
        grid.labels[idx] = up;
      } else {
        grid.labels[idx] = uf.unite(left, up);
      }
    }
  }

  std::vector<uint32_t> root_to_compact(uf.parent.size(), 0u);
  for (uint32_t gy = 0u; gy < grid.gh; ++gy) {
    const size_t row_off = static_cast<size_t>(gy) * static_cast<size_t>(grid.gw);
    for (uint32_t gx = 0u; gx < grid.gw; ++gx) {
      const size_t idx = row_off + gx;
      const uint32_t lbl = grid.labels[idx];
      if (lbl == 0u) continue;
      const uint32_t r = uf.find(lbl);
      uint32_t cid = root_to_compact[r];
      if (cid == 0u) {
        grid.components.push_back(ComponentStats{0u, gx, gy, gx + 1u, gy + 1u});
        cid = static_cast<uint32_t>(grid.components.size());
        root_to_compact[r] = cid;
      }
      grid.labels[idx] = cid;
      ComponentStats& st = grid.components[cid - 1u];
      ++st.area;
      if (gx < st.x0) st.x0 = gx;
      if (gy < st.y0) st.y0 = gy;
      if (gx + 1u > st.x1) st.x1 = gx + 1u;
      if (gy + 1u > st.y1) st.y1 = gy + 1u;
    }
  }

  return grid;
}

[[nodiscard]] inline GeometryResult analyze_geometry_from_grid(
    uint32_t src_w, uint32_t src_h, const FgGrid& grid) {
  GeometryResult out{};
  if (grid.gw == 0u || grid.gh == 0u) return out;

  constexpr uint32_t kMinArea = 3u;
  std::vector<std::pair<uint32_t, ComponentStats>> significant;
  significant.reserve(grid.components.size());
  for (size_t i = 0u; i < grid.components.size(); ++i) {
    if (grid.components[i].area >= kMinArea) {
      significant.emplace_back(static_cast<uint32_t>(i + 1u), grid.components[i]);
    }
  }
  if (significant.empty()) {
    out.layout_class = ShapeLayoutClass::Empty;
    return out;
  }

  uint32_t gx0 = grid.gw, gy0 = grid.gh, gx1 = 0u, gy1 = 0u;
  size_t primary_idx = 0u;
  uint32_t total_fg_area = 0u;
  for (size_t i = 0u; i < significant.size(); ++i) {
    const auto& c = significant[i].second;
    gx0 = std::min(gx0, c.x0);
    gy0 = std::min(gy0, c.y0);
    gx1 = std::max(gx1, c.x1);
    gy1 = std::max(gy1, c.y1);
    total_fg_area += c.area;
    if (c.area > significant[primary_idx].second.area) primary_idx = i;
  }

  out.foreground_bbox = PixelRect{
      std::min(src_w, gx0 * grid.stride_x),
      std::min(src_h, gy0 * grid.stride_y),
      std::min(src_w, gx1 * grid.stride_x),
      std::min(src_h, gy1 * grid.stride_y),
  };

  const uint32_t primary_cid = significant[primary_idx].first;
  const ComponentStats primary = significant[primary_idx].second;
  const uint32_t bw = std::max<uint32_t>(1u, primary.x1 - primary.x0);
  const uint32_t bh = std::max<uint32_t>(1u, primary.y1 - primary.y0);
  out.primary_aspect_ratio =
      (static_cast<float>(bw) * static_cast<float>(grid.stride_x)) /
      (static_cast<float>(bh) * static_cast<float>(grid.stride_y));
  out.primary_fill_ratio =
      static_cast<float>(primary.area) / static_cast<float>(bw * bh);

  // Centroid + horizontal/vertical single-run convexity purity.
  double sum_x = 0.0, sum_y = 0.0;
  uint32_t count = 0u;
  uint32_t h_single_runs = 0u, h_active_rows = 0u;
  for (uint32_t gy = primary.y0; gy < primary.y1; ++gy) {
    const size_t row_off = static_cast<size_t>(gy) * static_cast<size_t>(grid.gw);
    uint32_t runs = 0u;
    bool in_run = false;
    for (uint32_t gx = primary.x0; gx < primary.x1; ++gx) {
      if (grid.labels[row_off + gx] == primary_cid) {
        sum_x += static_cast<double>(gx);
        sum_y += static_cast<double>(gy);
        ++count;
        if (!in_run) {
          ++runs;
          in_run = true;
        }
      } else {
        in_run = false;
      }
    }
    if (runs > 0u) {
      ++h_active_rows;
      if (runs == 1u) ++h_single_runs;
    }
  }

  uint32_t v_single_runs = 0u, v_active_cols = 0u;
  for (uint32_t gx = primary.x0; gx < primary.x1; ++gx) {
    uint32_t runs = 0u;
    bool in_run = false;
    for (uint32_t gy = primary.y0; gy < primary.y1; ++gy) {
      const size_t idx = static_cast<size_t>(gy) * static_cast<size_t>(grid.gw) + gx;
      if (grid.labels[idx] == primary_cid) {
        if (!in_run) {
          ++runs;
          in_run = true;
        }
      } else {
        in_run = false;
      }
    }
    if (runs > 0u) {
      ++v_active_cols;
      if (runs == 1u) ++v_single_runs;
    }
  }

  const float h_purity = (h_active_rows > 0u)
                             ? (static_cast<float>(h_single_runs) / static_cast<float>(h_active_rows))
                             : 0.0f;
  const float v_purity = (v_active_cols > 0u)
                             ? (static_cast<float>(v_single_runs) / static_cast<float>(v_active_cols))
                             : 0.0f;
  out.convex_run_purity = std::min(h_purity, v_purity);

  const float cx = static_cast<float>(sum_x / static_cast<double>(std::max<uint32_t>(1u, count)));
  const float cy = static_cast<float>(sum_y / static_cast<double>(std::max<uint32_t>(1u, count)));
  const uint32_t cx_i = static_cast<uint32_t>(std::clamp(std::lround(cx), 0L, static_cast<long>(grid.gw - 1u)));
  const uint32_t cy_i = static_cast<uint32_t>(std::clamp(std::lround(cy), 0L, static_cast<long>(grid.gh - 1u)));
  out.center_filled =
      (grid.labels[static_cast<size_t>(cy_i) * static_cast<size_t>(grid.gw) + cx_i] == primary_cid);

  // Boundary radial distance CV (std(r) / mean(r)).
  double r_sum = 0.0, r_sq_sum = 0.0;
  uint32_t b_count = 0u;
  const float sx_scale = static_cast<float>(grid.stride_x);
  const float sy_scale = static_cast<float>(grid.stride_y);
  for (uint32_t gy = primary.y0; gy < primary.y1; ++gy) {
    const size_t row_off = static_cast<size_t>(gy) * static_cast<size_t>(grid.gw);
    for (uint32_t gx = primary.x0; gx < primary.x1; ++gx) {
      const size_t idx = row_off + gx;
      if (grid.labels[idx] != primary_cid) continue;
      const bool is_boundary =
          (gx == 0u || gx + 1u == grid.gw || gy == 0u || gy + 1u == grid.gh ||
           grid.labels[idx - 1u] != primary_cid ||
           grid.labels[idx + 1u] != primary_cid ||
           grid.labels[idx - static_cast<size_t>(grid.gw)] != primary_cid ||
           grid.labels[idx + static_cast<size_t>(grid.gw)] != primary_cid);
      if (is_boundary) {
        const float dx = (static_cast<float>(gx) - cx) * sx_scale;
        const float dy = (static_cast<float>(gy) - cy) * sy_scale;
        const double r = std::sqrt(static_cast<double>(dx) * static_cast<double>(dx) +
                                   static_cast<double>(dy) * static_cast<double>(dy));
        r_sum += r;
        r_sq_sum += r * r;
        ++b_count;
      }
    }
  }
  if (b_count > 4u) {
    const double mean = r_sum / static_cast<double>(b_count);
    const double var = std::max(0.0, r_sq_sum / static_cast<double>(b_count) - mean * mean);
    out.radial_cv = (mean > 1e-6) ? static_cast<float>(std::sqrt(var) / mean) : 0.0f;
  }

  // 4-corner occupancy (16% x 16% boxes at TL, TR, BL, BR of primary bbox).
  const uint32_t cw = std::max<uint32_t>(2u, bw / 6u);
  const uint32_t ch = std::max<uint32_t>(2u, bh / 6u);
  const std::array<PixelRect, 4> corners = {{
      {primary.x0, primary.y0, std::min(primary.x1, primary.x0 + cw), std::min(primary.y1, primary.y0 + ch)},
      {primary.x1 > cw ? primary.x1 - cw : primary.x0, primary.y0, primary.x1, std::min(primary.y1, primary.y0 + ch)},
      {primary.x0, primary.y1 > ch ? primary.y1 - ch : primary.y0, std::min(primary.x1, primary.x0 + cw), primary.y1},
      {primary.x1 > cw ? primary.x1 - cw : primary.x0, primary.y1 > ch ? primary.y1 - ch : primary.y0, primary.x1, primary.y1},
  }};
  for (size_t ci = 0u; ci < 4u; ++ci) {
    uint32_t hit = 0u, tot = 0u;
    for (uint32_t gy = corners[ci].y0; gy < corners[ci].y1; ++gy) {
      const size_t ro = static_cast<size_t>(gy) * static_cast<size_t>(grid.gw);
      for (uint32_t gx = corners[ci].x0; gx < corners[ci].x1; ++gx) {
        if (grid.labels[ro + gx] == primary_cid) ++hit;
        ++tot;
      }
    }
    out.corner_occupancy[ci] = static_cast<float>(hit) / static_cast<float>(std::max<uint32_t>(1u, tot));
  }

  // Top-band vs bottom-band width taper.
  const uint32_t band_h = std::max<uint32_t>(1u, bh / 5u);
  auto band_avg_width = [&](uint32_t y_start, uint32_t y_end) -> float {
    uint32_t acc = 0u, rows = 0u;
    for (uint32_t gy = y_start; gy < y_end; ++gy) {
      const size_t ro = static_cast<size_t>(gy) * static_cast<size_t>(grid.gw);
      for (uint32_t gx = primary.x0; gx < primary.x1; ++gx) {
        if (grid.labels[ro + gx] == primary_cid) ++acc;
      }
      ++rows;
    }
    return static_cast<float>(acc) / static_cast<float>(std::max<uint32_t>(1u, rows));
  };
  const float top_w = band_avg_width(primary.y0, std::min(primary.y1, primary.y0 + band_h));
  const float bot_w = band_avg_width(primary.y1 > band_h ? primary.y1 - band_h : primary.y0, primary.y1);
  const float max_bw = std::max(top_w, bot_w);
  out.width_taper_ratio = (max_bw > 1e-3f) ? (std::min(top_w, bot_w) / max_bw) : 1.0f;

  // Deterministic physics-based layout classification.
  const uint32_t obj_count = static_cast<uint32_t>(significant.size());
  out.object_count = obj_count;
  const float primary_dominance =
      static_cast<float>(primary.area) / static_cast<float>(std::max<uint32_t>(1u, total_fg_area));

  if (obj_count >= 5u && primary_dominance < 0.55f) {
    out.layout_class = ShapeLayoutClass::TextDocument;
  } else if (obj_count <= 2u && primary_dominance >= 0.85f &&
             out.center_filled && out.convex_run_purity >= 0.94f) {
    size_t corners_filled = 0u;
    for (float c : out.corner_occupancy) {
      if (c >= 0.65f) ++corners_filled;
    }
    if (out.primary_fill_ratio >= 0.90f && corners_filled == 4u) {
      out.layout_class = (out.primary_aspect_ratio >= 0.85f && out.primary_aspect_ratio <= 1.18f)
                             ? ShapeLayoutClass::Square
                             : ShapeLayoutClass::Rectangle;
    } else if (out.primary_fill_ratio >= 0.71f && out.primary_fill_ratio <= 0.86f &&
               out.radial_cv <= 0.065f &&
               out.primary_aspect_ratio >= 0.85f && out.primary_aspect_ratio <= 1.18f) {
      out.layout_class = ShapeLayoutClass::Circle;
    } else if (out.primary_fill_ratio >= 0.42f && out.primary_fill_ratio <= 0.60f &&
               (out.width_taper_ratio <= 0.45f || out.radial_cv >= 0.16f)) {
      out.layout_class = ShapeLayoutClass::Triangle;
    } else {
      out.layout_class = ShapeLayoutClass::Irregular;
    }
  } else if (obj_count <= 3u && primary_dominance >= 0.70f) {
    out.layout_class = ShapeLayoutClass::SingleGlyph;
  } else if (obj_count >= 4u) {
    out.layout_class = ShapeLayoutClass::TextDocument;
  } else {
    out.layout_class = ShapeLayoutClass::Irregular;
  }

  return out;
}

template <typename PixelSrc>
[[nodiscard]] inline BiweaveBudgetResult analyze_text_budget_impl(
    const PixelSrc& src,
    const FgGrid& grid,
    const GeometryResult& geom,
    uint32_t default_vision_cap) {
  BiweaveBudgetResult out{};
  if (src.width == 0u || src.height == 0u) return out;

  // Subsample up to 128x128 luma grid for O(1) focus/edge/Otsu/quantile extraction.
  const uint32_t stride_x = std::max<uint32_t>(1u, src.width / 128u);
  const uint32_t stride_y = std::max<uint32_t>(1u, src.height / 128u);
  const uint32_t sw = div_ceil_u32(src.width, stride_x);
  const uint32_t sh = div_ceil_u32(src.height, stride_y);
  const size_t n = static_cast<size_t>(sw) * static_cast<size_t>(sh);

  std::vector<float> luma(n, 0.0f);
  std::array<uint32_t, 64> hist64{};

  for (uint32_t sy = 0u; sy < sh; ++sy) {
    const uint32_t y = std::min(src.height - 1u, sy * stride_y);
    const size_t ro = static_cast<size_t>(sy) * static_cast<size_t>(sw);
    for (uint32_t sx = 0u; sx < sw; ++sx) {
      const uint32_t x = std::min(src.width - 1u, sx * stride_x);
      const float yv = src.luma_f32(x, y);
      luma[ro + sx] = yv;
      const size_t bin = std::min<size_t>(
          63u, static_cast<size_t>(std::max(0L, std::lround(yv * 63.0f))));
      ++hist64[bin];
    }
  }

  // 3x3 Laplacian sharpness + Sobel Gx/Gy edge energy.
  double lap_sq = 0.0, gx_sum = 0.0, gy_sum = 0.0;
  uint32_t strong_edges = 0u, inner_n = 0u;
  if (sw >= 3u && sh >= 3u) {
    const size_t swu = static_cast<size_t>(sw);
    for (size_t y = 1u; y + 1u < static_cast<size_t>(sh); ++y) {
      const size_t r_up = (y - 1u) * swu;
      const size_t r_mid = y * swu;
      const size_t r_dn = (y + 1u) * swu;
      for (size_t x = 1u; x + 1u < swu; ++x) {
        const float tl = luma[r_up + x - 1u];
        const float tc = luma[r_up + x];
        const float tr = luma[r_up + x + 1u];
        const float ml = luma[r_mid + x - 1u];
        const float mc = luma[r_mid + x];
        const float mr = luma[r_mid + x + 1u];
        const float bl = luma[r_dn + x - 1u];
        const float bc = luma[r_dn + x];
        const float br = luma[r_dn + x + 1u];

        const double lap = static_cast<double>(4.0f * mc - tc - bc - ml - mr);
        lap_sq += lap * lap;

        const double gx = std::fabs(static_cast<double>((tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl)));
        const double gy = std::fabs(static_cast<double>((bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr)));
        gx_sum += gx;
        gy_sum += gy;
        if (gx + gy > 0.65) ++strong_edges;
        ++inner_n;
      }
    }
  }
  if (inner_n > 0u) {
    const double inv_n = 1.0 / static_cast<double>(inner_n);
    out.laplacian_sharpness = static_cast<float>(lap_sq * inv_n);
    out.sobel_gx_mean = static_cast<float>(gx_sum * inv_n);
    out.sobel_gy_mean = static_cast<float>(gy_sum * inv_n);
    out.sobel_edge_density = static_cast<float>(static_cast<double>(strong_edges) * inv_n);
  }

  // O(64) histogram luma quantiles (zero O(N log N) sort).
  auto pct_from_hist = [&](float q) -> float {
    if (n == 0u) return 0.0f;
    const uint32_t target = static_cast<uint32_t>(std::llround(
        static_cast<double>(q) * static_cast<double>(n - 1u)));
    uint32_t acc = 0u;
    for (size_t i = 0u; i < 64u; ++i) {
      acc += hist64[i];
      if (acc > target) return static_cast<float>(i) / 63.0f;
    }
    return 1.0f;
  };
  out.luma_p01 = pct_from_hist(0.01f);
  out.luma_p05 = pct_from_hist(0.05f);
  out.luma_p50 = pct_from_hist(0.50f);
  out.luma_p95 = pct_from_hist(0.95f);
  out.luma_p99 = pct_from_hist(0.99f);
  // Use (p99 - p01) so crisp sparse-ink (<5%) documents never false-positive low_contrast_warning.
  out.low_contrast_warning = ((out.luma_p99 - out.luma_p01) < 0.12f);

  // Otsu bimodal separability eta = sigma_B^2 / sigma_T^2 on 64-bin luma histogram.
  const double total_f = static_cast<double>(std::max<size_t>(1u, n));
  double total_mean = 0.0;
  for (size_t i = 0u; i < 64u; ++i) {
    total_mean += static_cast<double>(i) * static_cast<double>(hist64[i]) / total_f;
  }
  double total_var = 0.0;
  for (size_t i = 0u; i < 64u; ++i) {
    const double diff = static_cast<double>(i) - total_mean;
    total_var += diff * diff * static_cast<double>(hist64[i]) / total_f;
  }
  double w0 = 0.0, sum0 = 0.0, best_between = 0.0;
  for (size_t i = 0u; i < 64u; ++i) {
    const double p = static_cast<double>(hist64[i]) / total_f;
    w0 += p;
    if (w0 <= 1e-9 || w0 >= 1.0 - 1e-9) continue;
    sum0 += static_cast<double>(i) * p;
    const double w1 = 1.0 - w0;
    const double m0 = sum0 / w0;
    const double m1 = (total_mean - sum0) / w1;
    const double diff = m0 - m1;
    const double between = w0 * w1 * diff * diff;
    if (between > best_between) best_between = between;
  }
  out.otsu_bimodal_separability =
      (total_var > 1e-9)
          ? static_cast<float>(std::clamp(best_between / total_var, 0.0, 1.0))
          : 0.0f;

  // Horizontal projection text-line counter on foreground grid.
  uint32_t est_lines = 0u;
  bool in_band = false;
  uint32_t band_rows = 0u;
  const uint32_t max_row_fg = (grid.gw * 3u) / 4u;
  for (uint32_t gy = 0u; gy < grid.gh; ++gy) {
    const size_t ro = static_cast<size_t>(gy) * static_cast<size_t>(grid.gw);
    uint32_t row_fg = 0u;
    for (uint32_t gx = 0u; gx < grid.gw; ++gx) {
      if (grid.mask[ro + gx] != 0u) ++row_fg;
    }
    const bool active = (row_fg >= 2u && row_fg < max_row_fg);
    if (active) {
      if (!in_band) {
        in_band = true;
        band_rows = 1u;
      } else {
        ++band_rows;
      }
    } else if (in_band) {
      if (band_rows >= 2u) ++est_lines;
      in_band = false;
      band_rows = 0u;
    }
  }
  if (in_band && band_rows >= 2u) ++est_lines;
  out.est_text_line_count = est_lines;

  // Connected-component 70th-percentile glyph height estimate (excluding thin wide divider rules).
  std::vector<float> glyph_heights_px;
  glyph_heights_px.reserve(grid.components.size());
  for (const auto& c : grid.components) {
    if (c.area < 2u) continue;
    const float cw_px = static_cast<float>((c.x1 - c.x0) * grid.stride_x);
    const float ch_px = static_cast<float>((c.y1 - c.y0) * grid.stride_y);
    if (cw_px > static_cast<float>(src.width) * 0.55f && ch_px < 10.0f) continue;
    glyph_heights_px.push_back(ch_px);
  }
  out.glyph_component_count = static_cast<uint32_t>(glyph_heights_px.size());
  if (!glyph_heights_px.empty()) {
    std::sort(glyph_heights_px.begin(), glyph_heights_px.end());
    const size_t idx = ((glyph_heights_px.size() - 1u) * 70u) / 100u;
    out.est_glyph_height_px = glyph_heights_px[idx];
  }
  out.glyph_px_per_biweave_patch = out.est_glyph_height_px / 32.0f;

  // Tight ROI crop plan with safe padding (8% or >= 12 px).
  if (geom.foreground_bbox.has_value()) {
    const PixelRect& bbox = *geom.foreground_bbox;
    const uint32_t pad_x = std::max<uint32_t>(
        12u, static_cast<uint32_t>(std::lround(static_cast<float>(bbox.width()) * 0.08f)));
    const uint32_t pad_y = std::max<uint32_t>(
        12u, static_cast<uint32_t>(std::lround(static_cast<float>(bbox.height()) * 0.08f)));
    PixelRect crop{};
    crop.x0 = (bbox.x0 > pad_x) ? (bbox.x0 - pad_x) : 0u;
    crop.y0 = (bbox.y0 > pad_y) ? (bbox.y0 - pad_y) : 0u;
    crop.x1 = std::min(src.width, bbox.x1 + pad_x);
    crop.y1 = std::min(src.height, bbox.y1 + pad_y);

    const float full_area = static_cast<float>(
        std::max<uint64_t>(1u, static_cast<uint64_t>(src.width) * static_cast<uint64_t>(src.height)));
    const float area_ratio = std::clamp(static_cast<float>(crop.area()) / full_area, 0.01f, 1.0f);
    RoiCropPlan plan{};
    plan.crop_rect = crop;
    plan.area_ratio = area_ratio;
    plan.linear_zoom_gain = std::sqrt(1.0f / area_ratio);
    plan.recommend_crop = (area_ratio < 0.65f && !is_geometric_primitive(geom.layout_class));
    out.roi_plan = plan;
  }

  out.grid_at_default_cap = compute_biweave_grid(src.width, src.height, default_vision_cap);

  // Deterministic OCR resolution escalation gate (144 -> 384 -> 512 -> 1024).
  const bool is_text_layout =
      (geom.layout_class == ShapeLayoutClass::TextDocument) ||
      (out.glyph_component_count >= 6u && out.est_text_line_count >= 1u);
  const bool recommend_roi = out.roi_plan.has_value() && out.roi_plan->recommend_crop;

  if (is_geometric_primitive(geom.layout_class)) {
    out.recommended_vision_max_tokens = kBiweaveTierTriage;
  } else if (geom.layout_class == ShapeLayoutClass::SingleGlyph && out.est_glyph_height_px >= 80.0f) {
    if (recommend_roi) {
      out.escalation_reasons.push_back(EscalationReason::SparseBlankCanvasRoiCrop);
    }
    out.recommended_vision_max_tokens = kBiweaveTierTriage;
  } else if (is_text_layout) {
    const bool small_glyph = (out.est_glyph_height_px > 0.0f && out.est_glyph_height_px < 28.0f);
    if (small_glyph) {
      out.escalation_reasons.push_back(EscalationReason::SmallGlyphAliasingRisk);
    }
    if (recommend_roi) {
      out.escalation_reasons.push_back(EscalationReason::SparseBlankCanvasRoiCrop);
    }
    const uint64_t total_px =
        static_cast<uint64_t>(src.width) * static_cast<uint64_t>(src.height);
    if (total_px > 1200000ull &&
        (out.glyph_component_count >= 80u || out.grid_at_default_cap.severe_downscale_warning)) {
      out.escalation_reasons.push_back(EscalationReason::DenseTextOrSmallSerif);
      out.escalation_reasons.push_back(EscalationReason::SevereDownscaleWarning);
      out.recommended_vision_max_tokens = kBiweaveTierUltra;
    } else if (out.glyph_component_count >= 24u || (small_glyph && out.est_text_line_count >= 3u)) {
      out.escalation_reasons.push_back(EscalationReason::DenseTextOrSmallSerif);
      out.recommended_vision_max_tokens = kBiweaveTierFine;
    } else {
      out.escalation_reasons.push_back(EscalationReason::DenseTextOrSmallSerif);
      out.recommended_vision_max_tokens = kBiweaveTierInspect;
    }
  } else if (out.grid_at_default_cap.severe_downscale_warning) {
    out.escalation_reasons.push_back(EscalationReason::SevereDownscaleWarning);
    out.recommended_vision_max_tokens = kBiweaveTierFine;
  } else {
    out.recommended_vision_max_tokens = kBiweaveTierTriage;
  }

  if (out.low_contrast_warning) {
    out.escalation_reasons.push_back(EscalationReason::LowContrastWarning);
  }

  out.grid_at_recommended_cap =
      compute_biweave_grid(src.width, src.height, out.recommended_vision_max_tokens);
  return out;
}

[[nodiscard]] inline std::string escape_json_str(std::string_view sv) {
  std::string out;
  out.reserve(sv.size() + 8u);
  for (unsigned char c : sv) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(static_cast<char>(c));
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else if (c >= 0x20u) {
      out.push_back(static_cast<char>(c));
    }
  }
  return out;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Standalone modular determinist entry points + tight ROI croppers
// ---------------------------------------------------------------------------
struct ColorSenseDeterminist {
  [[nodiscard]] static OkLab rgb_to_oklab(const std::array<uint8_t, 3>& rgb) noexcept {
    return detail::rgb_to_oklab(rgb);
  }

  [[nodiscard]] static Hsv rgb_to_hsv(const std::array<uint8_t, 3>& rgb) noexcept {
    return detail::rgb_to_hsv(rgb);
  }

  [[nodiscard]] static NamedColor classify_rgb(const std::array<uint8_t, 3>& rgb) noexcept {
    return detail::classify_rgb_color(rgb).name;
  }

  [[nodiscard]] static ColorSenseResult analyze(const kps::keel::gemma4::ImageBuffer& img) {
    if (img.width == 0u || img.height == 0u ||
        img.rgb_f32.size() < static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 3u) {
      return ColorSenseResult{};
    }
    return detail::analyze_color_sense_impl(
        detail::ImageBufferPixelSource{img.width, img.height, img.rgb_f32.data()});
  }

  [[nodiscard]] static ColorSenseResult analyze_rgb8(Rgb8View img) {
    if (!img.valid()) return ColorSenseResult{};
    return detail::analyze_color_sense_impl(
        detail::Rgb8PixelSource{img.width, img.height, img.rgb});
  }
};

struct VisualRoiCropper {
  [[nodiscard]] static kps::keel::gemma4::ImageBuffer crop(
      const kps::keel::gemma4::ImageBuffer& img, const PixelRect& rect) {
    kps::keel::gemma4::ImageBuffer out{};
    if (img.width == 0u || img.height == 0u ||
        img.rgb_f32.size() < static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 3u) {
      return out;
    }
    const uint32_t x0 = std::min(rect.x0, img.width - 1u);
    const uint32_t y0 = std::min(rect.y0, img.height - 1u);
    const uint32_t x1 = std::clamp(rect.x1, x0 + 1u, img.width);
    const uint32_t y1 = std::clamp(rect.y1, y0 + 1u, img.height);
    const uint32_t cw = x1 - x0;
    const uint32_t ch = y1 - y0;
    out.width = cw;
    out.height = ch;
    out.rgb_f32.resize(static_cast<size_t>(cw) * static_cast<size_t>(ch) * 3u);
    const size_t src_stride = static_cast<size_t>(img.width) * 3u;
    const size_t dst_stride = static_cast<size_t>(cw) * 3u;
    for (uint32_t row = 0u; row < ch; ++row) {
      const size_t s_off = (static_cast<size_t>(y0 + row) * src_stride) + static_cast<size_t>(x0) * 3u;
      const size_t d_off = static_cast<size_t>(row) * dst_stride;
      std::copy_n(img.rgb_f32.data() + s_off, dst_stride, out.rgb_f32.data() + d_off);
    }
    return out;
  }

  [[nodiscard]] static Rgb8Image crop_rgb8(Rgb8View img, const PixelRect& rect) {
    Rgb8Image out{};
    if (!img.valid()) return out;
    const uint32_t x0 = std::min(rect.x0, img.width - 1u);
    const uint32_t y0 = std::min(rect.y0, img.height - 1u);
    const uint32_t x1 = std::clamp(rect.x1, x0 + 1u, img.width);
    const uint32_t y1 = std::clamp(rect.y1, y0 + 1u, img.height);
    const uint32_t cw = x1 - x0;
    const uint32_t ch = y1 - y0;
    out.width = cw;
    out.height = ch;
    out.rgb.resize(static_cast<size_t>(cw) * static_cast<size_t>(ch) * 3u);
    const size_t src_stride = static_cast<size_t>(img.width) * 3u;
    const size_t dst_stride = static_cast<size_t>(cw) * 3u;
    for (uint32_t row = 0u; row < ch; ++row) {
      const size_t s_off = (static_cast<size_t>(y0 + row) * src_stride) + static_cast<size_t>(x0) * 3u;
      const size_t d_off = static_cast<size_t>(row) * dst_stride;
      std::copy_n(img.rgb + s_off, dst_stride, out.rgb.data() + d_off);
    }
    return out;
  }
};

// ---------------------------------------------------------------------------
// Determinist 1: VisualGeometryDeterminist (Color + Shape/Layout + OCR/ROI)
// ---------------------------------------------------------------------------
struct VisualGeometryDeterminist {
  [[nodiscard]] static VisualItemFacts analyze(
      const kps::keel::gemma4::ImageBuffer& img,
      const kps::keel::biweave_vision::PreprocessedBiweaveClip& clip,
      uint32_t index_1based,
      uint32_t total_items,
      const std::array<uint8_t, 32>& content_sha256,
      int32_t patch_size = 16,
      uint32_t default_vision_cap = kBiweaveTierFine) {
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

    const detail::ImageBufferPixelSource src{img.width, img.height, img.rgb_f32.data()};
    out.color = detail::analyze_color_sense_impl(src);
    const auto fg_grid = detail::build_fg_grid(src, out.color.background_rgb);
    out.geometry = detail::analyze_geometry_from_grid(img.width, img.height, fg_grid);
    out.text_budget = detail::analyze_text_budget_impl(src, fg_grid, out.geometry, default_vision_cap);

    out.luma_p01 = out.text_budget.luma_p01;
    out.luma_p05 = out.text_budget.luma_p05;
    out.luma_p50 = out.text_budget.luma_p50;
    out.luma_p95 = out.text_budget.luma_p95;
    out.luma_p99 = out.text_budget.luma_p99;
    out.laplacian_sharpness = out.text_budget.laplacian_sharpness;
    out.low_contrast_warning = out.text_budget.low_contrast_warning;
    return out;
  }

  // Zero-copy RGB8 hot-path entry point (computes Biweave grid directly without requiring a preprocessed clip).
  [[nodiscard]] static VisualItemFacts analyze_rgb8(
      Rgb8View img,
      uint32_t index_1based = 1u,
      uint32_t total_items = 1u,
      uint32_t default_vision_cap = kBiweaveTierFine,
      const std::array<uint8_t, 32>& content_sha256 = {}) {
    VisualItemFacts out{};
    out.index_1based = std::max<uint32_t>(1u, index_1based);
    out.total_items = std::max<uint32_t>(out.index_1based, total_items);
    out.src_w = static_cast<int32_t>(img.width);
    out.src_h = static_cast<int32_t>(img.height);
    out.content_sha256 = content_sha256;
    if (!img.valid()) return out;

    const detail::Rgb8PixelSource src{img.width, img.height, img.rgb};
    out.color = detail::analyze_color_sense_impl(src);
    const auto fg_grid = detail::build_fg_grid(src, out.color.background_rgb);
    out.geometry = detail::analyze_geometry_from_grid(img.width, img.height, fg_grid);
    out.text_budget = detail::analyze_text_budget_impl(src, fg_grid, out.geometry, default_vision_cap);

    const auto& g = out.text_budget.grid_at_default_cap;
    out.resized_w = static_cast<int32_t>(g.resized_w);
    out.resized_h = static_cast<int32_t>(g.resized_h);
    out.merged_h = static_cast<int32_t>(g.merged_h);
    out.merged_w = static_cast<int32_t>(g.merged_w);
    out.effective_px_per_tok = g.effective_px_per_tok;
    out.severe_downscale_warning = g.severe_downscale_warning;
    out.luma_p01 = out.text_budget.luma_p01;
    out.luma_p05 = out.text_budget.luma_p05;
    out.luma_p50 = out.text_budget.luma_p50;
    out.luma_p95 = out.text_budget.luma_p95;
    out.luma_p99 = out.text_budget.luma_p99;
    out.laplacian_sharpness = out.text_budget.laplacian_sharpness;
    out.low_contrast_warning = out.text_budget.low_contrast_warning;
    return out;
  }

  // Legacy compact header (100% backwards-compatible with existing callers & tests).
  [[nodiscard]] static std::string format_header(const VisualItemFacts& f) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "[img=%u/%u grid=%dx%d px=%dx%d]",
                  f.index_1based, f.total_items, f.merged_h, f.merged_w, f.src_w, f.src_h);
    return std::string(buf);
  }

  // Grounded single-line visual fact header (color, shape/layout, text metrics, tight ROI, escalation tier).
  [[nodiscard]] static std::string format_grounded_header(const VisualItemFacts& f) {
    char buf[256];
    std::snprintf(
        buf, sizeof(buf),
        "[img=%u/%u grid=%dx%d px=%dx%d fg_color=%.*s(%s) bg=%.*s",
        f.index_1based, f.total_items, f.merged_h, f.merged_w, f.src_w, f.src_h,
        static_cast<int>(named_color_str(f.color.primary_fg.name).size()),
        named_color_str(f.color.primary_fg.name).data(),
        f.color.primary_fg.hex.c_str(),
        static_cast<int>(named_color_str(f.color.background_name).size()),
        named_color_str(f.color.background_name).data());
    std::string s(buf);

    if (f.color.secondary_fg.has_value()) {
      const auto& sec = *f.color.secondary_fg;
      const auto sec_name = named_color_str(sec.name);
      s += " fg2=";
      s.append(sec_name.data(), sec_name.size());
      s += "(" + sec.hex + ")";
    }

    const auto cls_str = shape_layout_str(f.geometry.layout_class);
    std::snprintf(
        buf, sizeof(buf), " %s=%.*s objects=%u",
        is_geometric_primitive(f.geometry.layout_class) ? "shape" : "layout",
        static_cast<int>(cls_str.size()), cls_str.data(),
        f.geometry.object_count);
    s += buf;

    if (f.text_budget.est_text_line_count > 0u && f.text_budget.glyph_component_count >= 4u) {
      std::snprintf(
          buf, sizeof(buf), " lines=%u glyphs=%u glyph_h=%.0fpx",
          f.text_budget.est_text_line_count,
          f.text_budget.glyph_component_count,
          static_cast<double>(f.text_budget.est_glyph_height_px));
      s += buf;
    }

    if (f.text_budget.roi_plan.has_value() && f.text_budget.roi_plan->recommend_crop) {
      const auto& roi = *f.text_budget.roi_plan;
      std::snprintf(
          buf, sizeof(buf), " roi=%u,%u,%u,%u(zoom=%.1fx)",
          roi.crop_rect.x0, roi.crop_rect.y0, roi.crop_rect.x1, roi.crop_rect.y1,
          static_cast<double>(roi.linear_zoom_gain));
      s += buf;
    }

    if (!f.text_budget.escalation_reasons.empty()) {
      s += " escalate=";
      for (size_t i = 0u; i < f.text_budget.escalation_reasons.size(); ++i) {
        if (i > 0u) s.push_back(',');
        const auto r = escalation_reason_str(f.text_budget.escalation_reasons[i]);
        s.append(r.data(), r.size());
      }
    }

    std::snprintf(buf, sizeof(buf), " tier=%u]", f.text_budget.recommended_vision_max_tokens);
    s += buf;
    return s;
  }

  // Zero-dependency compact JSON summary for structured routing / telemetry.
  [[nodiscard]] static std::string format_summary_json(const VisualItemFacts& f) {
    const std::string hdr = format_grounded_header(f);
    const bool rec_roi = f.text_budget.roi_plan.has_value() && f.text_budget.roi_plan->recommend_crop;
    std::string j = "{\"schema\":\"kps-biweave-vision-determinist-v1\"";
    j += ",\"fact_header\":\"" + detail::escape_json_str(hdr) + "\"";
    char buf[256];
    std::snprintf(
        buf, sizeof(buf),
        ",\"recommended_vision_max_tokens\":%u,\"recommend_roi_crop\":%s",
        f.text_budget.recommended_vision_max_tokens,
        rec_roi ? "true" : "false");
    j += buf;

    if (f.text_budget.roi_plan.has_value()) {
      const auto& r = f.text_budget.roi_plan->crop_rect;
      std::snprintf(
          buf, sizeof(buf), ",\"roi_crop_xyxy\":[%u,%u,%u,%u],\"roi_linear_zoom\":%.2f",
          r.x0, r.y0, r.x1, r.y1,
          static_cast<double>(f.text_budget.roi_plan->linear_zoom_gain));
      j += buf;
    } else {
      j += ",\"roi_crop_xyxy\":null,\"roi_linear_zoom\":1.00";
    }

    const auto fg_n = named_color_str(f.color.primary_fg.name);
    const auto bg_n = named_color_str(f.color.background_name);
    const auto lc_n = shape_layout_str(f.geometry.layout_class);
    j += ",\"primary_fg_color\":\"";
    j.append(fg_n.data(), fg_n.size());
    j += "\",\"primary_fg_hex\":\"" + detail::escape_json_str(f.color.primary_fg.hex) + "\"";
    j += ",\"background_color\":\"";
    j.append(bg_n.data(), bg_n.size());
    j += "\",\"layout_class\":\"";
    j.append(lc_n.data(), lc_n.size());
    std::snprintf(
        buf, sizeof(buf),
        "\",\"object_count\":%u,\"est_text_line_count\":%u,\"est_glyph_height_px\":%.1f,"
        "\"low_contrast_warning\":%s,\"severe_downscale_warning\":%s,"
        "\"purple_vs_green_oklab_axis\":%.4f,\"escalation_reasons\":[",
        f.geometry.object_count,
        f.text_budget.est_text_line_count,
        static_cast<double>(f.text_budget.est_glyph_height_px),
        f.low_contrast_warning ? "true" : "false",
        f.severe_downscale_warning ? "true" : "false",
        static_cast<double>(f.color.purple_vs_green_oklab_axis));
    j += buf;
    for (size_t i = 0u; i < f.text_budget.escalation_reasons.size(); ++i) {
      if (i > 0u) j.push_back(',');
      const auto r = escalation_reason_str(f.text_budget.escalation_reasons[i]);
      j.push_back('"');
      j.append(r.data(), r.size());
      j.push_back('"');
    }
    j += "]}";
    return j;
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
    const float contrast = pf.page_visual.luma_p99 - pf.page_visual.luma_p01;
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
    const std::array<int32_t, 7> ladder = {
        std::max<int32_t>(64, requested_vision_max_tokens), 1024, 512, 384, 256, 144, 64};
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
