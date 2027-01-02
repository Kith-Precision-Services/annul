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
  Diamond = 8,
  MultiObject = 9,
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
    case ShapeLayoutClass::Diamond: return "diamond";
    case ShapeLayoutClass::MultiObject: return "multi_object";
  }
  return "empty";
}

[[nodiscard]] constexpr bool is_geometric_primitive(ShapeLayoutClass c) noexcept {
  return c == ShapeLayoutClass::Circle || c == ShapeLayoutClass::Square ||
         c == ShapeLayoutClass::Rectangle || c == ShapeLayoutClass::Triangle ||
         c == ShapeLayoutClass::Diamond;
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
  float width_taper_ratio = 0.0f;   // min(top_w, bot_w) / max(top_w, bot_w)
  float height_taper_ratio = 0.0f;  // min(left_h, right_h) / max(left_h, right_h)
  float ellipse_iou = 0.0f;
  float diamond_iou = 0.0f;
  float triangle_iou = 0.0f;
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
  ChartOrDiagramAxes = 5,
};

[[nodiscard]] constexpr std::string_view escalation_reason_str(EscalationReason r) noexcept {
  switch (r) {
    case EscalationReason::DenseTextOrSmallSerif: return "dense_text_or_small_serif";
    case EscalationReason::SmallGlyphAliasingRisk: return "small_glyph_aliasing_risk";
    case EscalationReason::SparseBlankCanvasRoiCrop: return "sparse_blank_canvas_roi_crop";
    case EscalationReason::LowContrastWarning: return "low_contrast_warning";
    case EscalationReason::SevereDownscaleWarning: return "severe_downscale_warning";
    case EscalationReason::ChartOrDiagramAxes: return "chart_or_diagram_axes";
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

// ---------------------------------------------------------------------------
// Pass-2 Vision Determinists: 3x3 Spatial Zones, Table/Grid, Polarity/Orientation,
// Valley-Safe Multi-Strip Tiler & Print/OCR Quality Micro-Determinist
// ---------------------------------------------------------------------------
enum class SpatialZone : uint8_t {
  TopLeft = 0,
  TopCenter = 1,
  TopRight = 2,
  MidLeft = 3,
  Center = 4,
  MidRight = 5,
  BotLeft = 6,
  BotCenter = 7,
  BotRight = 8,
};

[[nodiscard]] constexpr std::string_view spatial_zone_str(SpatialZone z) noexcept {
  switch (z) {
    case SpatialZone::TopLeft: return "top-left";
    case SpatialZone::TopCenter: return "top-center";
    case SpatialZone::TopRight: return "top-right";
    case SpatialZone::MidLeft: return "mid-left";
    case SpatialZone::Center: return "center";
    case SpatialZone::MidRight: return "mid-right";
    case SpatialZone::BotLeft: return "bot-left";
    case SpatialZone::BotCenter: return "bot-center";
    case SpatialZone::BotRight: return "bot-right";
  }
  return "center";
}

struct SpatialObjectFact {
  SpatialZone zone = SpatialZone::Center;
  NamedColor color = NamedColor::Black;
  PixelRect bbox{};
  float norm_cx = 0.5f;
  float norm_cy = 0.5f;
  float area_share = 0.0f;
  ShapeLayoutClass shape = ShapeLayoutClass::Irregular;
};

struct SpatialLayoutFacts {
  std::vector<SpatialObjectFact> objects;  // Up to 16 largest significant foreground CCs
  bool has_table_grid = false;
  uint32_t est_table_rows = 0;
  uint32_t est_table_cols = 0;
  uint32_t distinct_object_count = 0;
};

enum class BgPolarity : uint8_t {
  Light = 0,
  Dark = 1,
};

[[nodiscard]] constexpr std::string_view bg_polarity_str(BgPolarity p) noexcept {
  return (p == BgPolarity::Dark) ? "dark" : "light";
}

enum class OrientationHint : uint8_t {
  HorizontalText = 0,
  Rotated90Text = 1,
};

[[nodiscard]] constexpr std::string_view orientation_hint_str(OrientationHint o) noexcept {
  return (o == OrientationHint::Rotated90Text) ? "rotated_90_text" : "horizontal_text";
}

enum class VisualTileMode : uint8_t {
  OverviewOnly = 0,
  SingleTightRoi = 1,
  OverviewPlusStrips = 2,
};

[[nodiscard]] constexpr std::string_view visual_tile_mode_str(VisualTileMode m) noexcept {
  switch (m) {
    case VisualTileMode::OverviewOnly: return "overview_only";
    case VisualTileMode::SingleTightRoi: return "single_tight_roi";
    case VisualTileMode::OverviewPlusStrips: return "overview_plus_strips";
  }
  return "overview_only";
}

struct VisualTilingPlan {
  BgPolarity bg_polarity = BgPolarity::Light;
  OrientationHint orientation_hint = OrientationHint::HorizontalText;
  VisualTileMode tile_mode = VisualTileMode::OverviewOnly;
  std::vector<PixelRect> strip_rects;  // 2-3 non-overlapping valley-safe strips when OverviewPlusStrips
};

struct OcrQualityFacts {
  bool margin_clip_warning = false;   // Ink touches within <= 2 px of image border
  bool dense_kerning_warning = false; // Anomalous wide-vs-tight inter-glyph spacing spikes
  uint32_t min_border_margin_px = 0;
  float inter_glyph_gap_cv = 0.0f;
};

// ---------------------------------------------------------------------------
// Pass-3 Vision Determinist: Chart, Plot, Pie/Donut & Flow-Diagram Structure Detector
// ---------------------------------------------------------------------------
enum class ChartKind : uint8_t {
  None = 0,
  BarChart = 1,
  LinePlot = 2,
  ScatterPlot = 3,
  DiagramFlow = 4,
  PieChart = 5,
};

[[nodiscard]] constexpr std::string_view chart_kind_str(ChartKind k) noexcept {
  switch (k) {
    case ChartKind::None: return "none";
    case ChartKind::BarChart: return "bar_chart";
    case ChartKind::LinePlot: return "line_plot";
    case ChartKind::ScatterPlot: return "scatter_plot";
    case ChartKind::DiagramFlow: return "diagram_flow";
    case ChartKind::PieChart: return "pie_chart";
  }
  return "none";
}

enum class LineTrend : uint8_t {
  None = 0,
  Rising = 1,
  Falling = 2,
  Flat = 3,
  Peaked = 4,
  Valley = 5,
  Mixed = 6,
};

[[nodiscard]] constexpr std::string_view line_trend_str(LineTrend t) noexcept {
  switch (t) {
    case LineTrend::None: return "none";
    case LineTrend::Rising: return "rising";
    case LineTrend::Falling: return "falling";
    case LineTrend::Flat: return "flat";
    case LineTrend::Peaked: return "peaked";
    case LineTrend::Valley: return "valley";
    case LineTrend::Mixed: return "mixed";
  }
  return "none";
}

struct ChartStructureFacts {
  ChartKind kind = ChartKind::None;
  bool has_x_axis = false;
  bool has_y_axis = false;
  bool bars_vertical = true;
  bool recommend_high_res_tier = false;
  float axis_origin_norm_x = 0.0f;
  float axis_origin_norm_y = 1.0f;
  uint32_t x_tick_count = 0;
  uint32_t y_tick_count = 0;
  uint32_t gridline_rows = 0;
  uint32_t gridline_cols = 0;
  uint32_t estimated_bar_count = 0;
  uint32_t estimated_series_count = 0;
  uint32_t recommended_vision_tokens = kBiweaveTierTriage;
  std::vector<NamedColor> series_colors;
  // Wave-2 quantitative zero-OCR geometric chart measurements:
  std::vector<uint8_t> bar_lengths_pct;  // Normalized 1..100% of max bar (L->R or T->B)
  uint32_t max_bar_1based = 0;
  uint32_t min_bar_1based = 0;
  bool is_stacked_or_grouped = false;
  LineTrend primary_trend = LineTrend::None;
  std::array<uint8_t, 4> line_quartile_heights_pct{0u, 0u, 0u, 0u};
  std::vector<std::pair<NamedColor, uint8_t>> pie_slices_pct;
  PixelRect chart_content_bbox{};
  PixelRect plot_axes_bbox{};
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
  // Pass-2 extended spatial/tiling/OCR-quality telemetry (default-initialized).
  SpatialLayoutFacts spatial{};
  VisualTilingPlan tiling{};
  OcrQualityFacts ocr_quality{};
  // Pass-3 chart/diagram structure telemetry (default-initialized).
  ChartStructureFacts chart{};
  // Pure-physics graphic/chart vs complex natural-photograph gate telemetry.
  float color_entropy_bits = 0.0f;
  float border_uniformity = 1.0f;
  float top3_color_bin_share = 1.0f;
  bool is_natural_photo = false;
};

struct AcousticEventFact {
  float t_start_s = 0.0f;
  float t_end_s = 0.0f;
  std::string label;                     // Sanitized AudioSet label from AstAudioTagger
  float prob = 0.0f;
  bool is_hazard_class = false;          // Siren, Smoke detector, Fire alarm, Screaming, Glass, Explosion
};

// ---------------------------------------------------------------------------
// Pass-2 Audio Determinists: Adaptive VAD, Prosody/F0, Pre-Encode Decision Graph
// ---------------------------------------------------------------------------
struct AudioVadFacts {
  float noise_floor_dbfs = -120.0f;        // p10 of 20 ms frame RMS energy (dBFS)
  float speech_peak_dbfs = -120.0f;        // p90 of 20 ms frame RMS energy (dBFS)
  float snr_db = 0.0f;                     // max(0, p90 - p10)
  float adaptive_vad_thresh_dbfs = -50.0f; // max(-50.0f, noise_floor_dbfs + 9.0f)
  float zcr_mean = 0.0f;                   // Mean zero-crossing rate on active frames
  float speech_band_energy_ratio = 0.0f;   // 300-3400 Hz speech-band energy ratio
  float adaptive_voice_ratio = 0.0f;       // Fraction of 20 ms frames classified as speech
  bool has_speech = false;
  int64_t speech_start_ms = 0;             // 80 ms pad clamped to [0, duration_ms]
  int64_t speech_end_ms = 0;               // 80 ms pad clamped to [0, duration_ms]
  float trim_savings_ratio = 0.0f;         // Trimmable dead-silence fraction [0, 1]
};

enum class PitchContourClass : uint8_t {
  Flat = 0,
  QuestionRising = 1,
  StatementFalling = 2,
};

[[nodiscard]] constexpr std::string_view pitch_contour_str(PitchContourClass c) noexcept {
  switch (c) {
    case PitchContourClass::Flat: return "flat";
    case PitchContourClass::QuestionRising: return "question_rising";
    case PitchContourClass::StatementFalling: return "statement_falling";
  }
  return "flat";
}

struct AudioProsodyFacts {
  float pitch_hz_p50 = 0.0f;               // Median voiced F0 (70-420 Hz)
  float pitch_range_semitones = 0.0f;      // p90-to-p10 voiced F0 span in semitones
  float pitch_end_slope_st = 0.0f;         // Ending pitch contour delta in semitones
  PitchContourClass pitch_contour = PitchContourClass::Flat;
  float est_syllables_per_sec = 0.0f;      // Envelope-peak syllable rate estimate
  int64_t longest_pause_ms = 0;            // Longest intra-speech silence pause
  int64_t trailing_silence_ms = 0;         // Silence after final speech frame
  bool turn_complete_hint = false;         // true when trailing_silence_ms >= 450 after speech
  float urgency_hint = 0.0f;               // Deterministic [0.0..1.0] acoustic urgency score
};

enum class AudioRouteAction : uint8_t {
  EncodeNormal = 0,
  SkipSilence = 1,
  TrimAndEncode = 2,
  NormalizeGainAndEncode = 3,
  WarnLowSnrOrClipped = 4,
  PriorityHazard = 5,
};

[[nodiscard]] constexpr std::string_view audio_route_action_str(AudioRouteAction a) noexcept {
  switch (a) {
    case AudioRouteAction::EncodeNormal: return "encode_normal";
    case AudioRouteAction::SkipSilence: return "skip_silence";
    case AudioRouteAction::TrimAndEncode: return "trim_and_encode";
    case AudioRouteAction::NormalizeGainAndEncode: return "normalize_gain_and_encode";
    case AudioRouteAction::WarnLowSnrOrClipped: return "warn_low_snr_or_clipped";
    case AudioRouteAction::PriorityHazard: return "priority_hazard";
  }
  return "encode_normal";
}

struct AudioRoutingDecision {
  AudioRouteAction action = AudioRouteAction::EncodeNormal;
  float recommend_gain_db = 0.0f;          // Safe non-clipping gain in [0, +18 dB]
  bool impulsive_transient_detected = false;
  bool narrowband_alarm_tone_detected = false;
  float alarm_tone_peak_hz = 0.0f;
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
  // Pass-2 extended audio determinist telemetry (default-initialized for ABI/API compatibility).
  AudioVadFacts vad{};
  AudioProsodyFacts prosody{};
  AudioRoutingDecision routing{};
  std::vector<int64_t> split_valley_hints_ms;  // Up to 8 local-energy-valley speaker/shift splits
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

enum class MotionLevel : uint8_t {
  Static = 0,
  Low = 1,
  Moderate = 2,
  High = 3,
};

[[nodiscard]] constexpr std::string_view motion_level_str(MotionLevel m) noexcept {
  switch (m) {
    case MotionLevel::Static: return "static";
    case MotionLevel::Low: return "low";
    case MotionLevel::Moderate: return "moderate";
    case MotionLevel::High: return "high";
  }
  return "static";
}

struct VideoPairVisualFacts {
  uint32_t pair_1based = 1;
  float intra_pair_l1 = 0.0f;            // Mean patch luma |t1 - t0| within Conv3d(t=2) pair
  float inter_pair_l1 = 0.0f;            // Mean patch luma |cur_t0 - prev_t1| across pair boundary
  bool is_scene_cut = false;             // Hard shot transition / sudden flash
  MotionLevel motion_level = MotionLevel::Static;
  SpatialZone dominant_motion_zone = SpatialZone::Center;
  NamedColor primary_fg_color = NamedColor::Black;
};

struct VideoSceneGraphFacts {
  std::vector<VideoPairVisualFacts> pairs;
  uint32_t scene_cut_count = 0;
  uint32_t peak_motion_pair_1based = 1;
  float mean_motion_l1 = 0.0f;
  MotionLevel overall_motion = MotionLevel::Static;
};

struct AvSyncFacts {
  uint32_t num_video_frame_pairs = 0;    // Conv3d t=2 pairs
  bool odd_tail_frame_duplicated = false;
  double video_span_s = 0.0;
  double audio_span_s = 0.0;
  double av_duration_drift_s = 0.0;      // |video_span_s - audio_span_s|
  VideoSceneGraphFacts scene_graph{};
};

enum class MultimodalRoutePriority : uint8_t {
  Standard = 0,
  FastLowTier = 1,
  HighDetailOcrChart = 2,
  SilentAudioTrimmed = 3,
  HazardImmediate = 4,
};

[[nodiscard]] constexpr std::string_view multimodal_route_priority_str(MultimodalRoutePriority p) noexcept {
  switch (p) {
    case MultimodalRoutePriority::Standard: return "standard";
    case MultimodalRoutePriority::FastLowTier: return "fast_low_tier";
    case MultimodalRoutePriority::HighDetailOcrChart: return "high_detail_ocr_chart";
    case MultimodalRoutePriority::SilentAudioTrimmed: return "silent_audio_trimmed";
    case MultimodalRoutePriority::HazardImmediate: return "hazard_immediate";
  }
  return "standard";
}

struct MultimodalDecisionGraph {
  MultimodalRoutePriority priority = MultimodalRoutePriority::Standard;
  bool hazard_detected = false;
  float cross_modal_urgency = 0.0f;      // Fused [0.0..1.0] acoustic + visual urgency
  uint32_t recommended_vision_max_tokens = kBiweaveTierTriage;
  uint32_t recommended_adaptive_loops = 2;
  uint32_t chart_or_diagram_count = 0;
  uint32_t dense_ocr_count = 0;
  uint32_t trimmable_silent_audio_streams = 0;
  uint32_t scene_cut_count = 0;
  std::string top_hazard_source;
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
  MultimodalDecisionGraph decision_graph{};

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
      // Deterministic hardware/safety hazard bridge even when AstAudioTagger is not loaded.
      if (aud.routing.action == AudioRouteAction::PriorityHazard &&
          aud.prosody.urgency_hint > out.max_hazard_prob) {
        out.has_hazard_audio = true;
        out.max_hazard_prob = std::max(aud.prosody.urgency_hint, 0.72f);
        if (out.top_hazard_label.empty()) {
          out.top_hazard_label = aud.routing.narrowband_alarm_tone_detected
                                     ? "narrowband_alarm"
                                     : "impulsive_hazard";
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
          img.chart.recommend_high_res_tier ||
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

struct ComponentGeometryMetrics {
  ShapeLayoutClass shape = ShapeLayoutClass::Irregular;
  float aspect_ratio = 1.0f;
  float fill_ratio = 0.0f;
  float radial_cv = 0.0f;
  float convex_run_purity = 0.0f;
  bool center_filled = false;
  std::array<float, 4> corner_occupancy{0.0f, 0.0f, 0.0f, 0.0f};
  float width_taper_ratio = 1.0f;
  float height_taper_ratio = 1.0f;
  float ellipse_iou = 0.0f;
  float diamond_iou = 0.0f;
  float triangle_iou = 0.0f;
};

[[nodiscard]] inline ComponentGeometryMetrics analyze_component_geometry(
    const FgGrid& grid, uint32_t cid, const ComponentStats& st) noexcept {
  ComponentGeometryMetrics m{};
  const uint32_t bw = std::max<uint32_t>(1u, st.x1 - st.x0);
  const uint32_t bh = std::max<uint32_t>(1u, st.y1 - st.y0);
  m.aspect_ratio =
      (static_cast<float>(bw) * static_cast<float>(grid.stride_x)) /
      (static_cast<float>(bh) * static_cast<float>(grid.stride_y));
  m.fill_ratio = static_cast<float>(st.area) / static_cast<float>(bw * bh);
  if (bw < 4u || bh < 4u || st.area < 6u) {
    return m;
  }

  // Row/column envelopes, centroid, single-run convexity purity, and closed-loop wireframe check.
  std::vector<uint32_t> row_min_x(bh, st.x1);
  std::vector<uint32_t> row_max_x(bh, st.x0);
  std::vector<uint32_t> row_cnt(bh, 0u);
  std::vector<uint32_t> col_min_y(bw, st.y1);
  std::vector<uint32_t> col_max_y(bw, st.y0);
  std::vector<uint32_t> col_cnt(bw, 0u);

  double sum_x = 0.0, sum_y = 0.0;
  uint32_t count = 0u;
  uint32_t h_single_runs = 0u, h_active_rows = 0u;
  uint32_t interior_rows = 0u, two_plus_run_interior_rows = 0u;
  const uint32_t iy_lo = st.y0 + std::max<uint32_t>(1u, bh / 5u);
  const uint32_t iy_hi = (st.y1 > std::max<uint32_t>(1u, bh / 5u))
                             ? (st.y1 - std::max<uint32_t>(1u, bh / 5u))
                             : st.y1;

  for (uint32_t gy = st.y0; gy < st.y1; ++gy) {
    const size_t row_off = static_cast<size_t>(gy) * static_cast<size_t>(grid.gw);
    const uint32_t ry = gy - st.y0;
    uint32_t runs = 0u;
    bool in_run = false;
    for (uint32_t gx = st.x0; gx < st.x1; ++gx) {
      if (grid.labels[row_off + gx] == cid) {
        const uint32_t rx = gx - st.x0;
        sum_x += static_cast<double>(gx);
        sum_y += static_cast<double>(gy);
        ++count;
        ++row_cnt[ry];
        ++col_cnt[rx];
        if (gx < row_min_x[ry]) row_min_x[ry] = gx;
        if (gx > row_max_x[ry]) row_max_x[ry] = gx;
        if (gy < col_min_y[rx]) col_min_y[rx] = gy;
        if (gy > col_max_y[rx]) col_max_y[rx] = gy;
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
      if (gy >= iy_lo && gy < iy_hi) {
        ++interior_rows;
        if (runs >= 2u && row_max_x[ry] > row_min_x[ry] + 2u) {
          ++two_plus_run_interior_rows;
        }
      }
    }
  }

  uint32_t v_single_runs = 0u, v_active_cols = 0u;
  for (uint32_t gx = st.x0; gx < st.x1; ++gx) {
    uint32_t runs = 0u;
    bool in_run = false;
    for (uint32_t gy = st.y0; gy < st.y1; ++gy) {
      const size_t idx = static_cast<size_t>(gy) * static_cast<size_t>(grid.gw) + gx;
      if (grid.labels[idx] == cid) {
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
  m.convex_run_purity = std::min(h_purity, v_purity);

  const float cx = static_cast<float>(sum_x / static_cast<double>(std::max<uint32_t>(1u, count)));
  const float cy = static_cast<float>(sum_y / static_cast<double>(std::max<uint32_t>(1u, count)));
  const uint32_t cx_i = static_cast<uint32_t>(
      std::clamp(std::lround(cx), 0L, static_cast<long>(grid.gw - 1u)));
  const uint32_t cy_i = static_cast<uint32_t>(
      std::clamp(std::lround(cy), 0L, static_cast<long>(grid.gh - 1u)));
  const uint32_t mid_gx = st.x0 + bw / 2u;
  const uint32_t mid_gy = st.y0 + bh / 2u;
  m.center_filled =
      (grid.labels[static_cast<size_t>(cy_i) * static_cast<size_t>(grid.gw) + cx_i] == cid) ||
      (grid.labels[static_cast<size_t>(mid_gy) * static_cast<size_t>(grid.gw) + mid_gx] == cid);

  // Boundary radial distance CV (std(r) / mean(r)).
  double r_sum = 0.0, r_sq_sum = 0.0;
  uint32_t b_count = 0u;
  const float sx_scale = static_cast<float>(grid.stride_x);
  const float sy_scale = static_cast<float>(grid.stride_y);
  for (uint32_t gy = st.y0; gy < st.y1; ++gy) {
    const size_t row_off = static_cast<size_t>(gy) * static_cast<size_t>(grid.gw);
    for (uint32_t gx = st.x0; gx < st.x1; ++gx) {
      const size_t idx = row_off + gx;
      if (grid.labels[idx] != cid) continue;
      const bool is_boundary =
          (gx == 0u || gx + 1u == grid.gw || gy == 0u || gy + 1u == grid.gh ||
           grid.labels[idx - 1u] != cid ||
           grid.labels[idx + 1u] != cid ||
           grid.labels[idx - static_cast<size_t>(grid.gw)] != cid ||
           grid.labels[idx + static_cast<size_t>(grid.gw)] != cid);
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
    m.radial_cv = (mean > 1e-6) ? static_cast<float>(std::sqrt(var) / mean) : 0.0f;
  }

  // Closed-loop thin wireframe detector (for hollow/outlined circles, squares, diamonds, triangles).
  const bool closed_wireframe =
      (!m.center_filled && m.fill_ratio <= 0.30f && bw >= 10u && bh >= 10u &&
       h_active_rows >= (bh * 85u) / 100u && v_active_cols >= (bw * 85u) / 100u &&
       interior_rows >= 4u && two_plus_run_interior_rows * 100u >= interior_rows * 65u);

  auto shape_cell = [&](uint32_t gx, uint32_t gy) noexcept -> bool {
    if (!closed_wireframe) {
      return grid.labels[static_cast<size_t>(gy) * static_cast<size_t>(grid.gw) + gx] == cid;
    }
    const uint32_t ry = gy - st.y0;
    const uint32_t rx = gx - st.x0;
    return (row_cnt[ry] > 0u && gx >= row_min_x[ry] && gx <= row_max_x[ry] &&
            col_cnt[rx] > 0u && gy >= col_min_y[rx] && gy <= col_max_y[rx]);
  };

  // 4-corner occupancy (16% x 16% boxes at TL, TR, BL, BR of component bbox).
  const uint32_t cw = std::max<uint32_t>(2u, bw / 6u);
  const uint32_t ch = std::max<uint32_t>(2u, bh / 6u);
  const std::array<PixelRect, 4> corners = {{
      {st.x0, st.y0, std::min(st.x1, st.x0 + cw), std::min(st.y1, st.y0 + ch)},
      {st.x1 > cw ? st.x1 - cw : st.x0, st.y0, st.x1, std::min(st.y1, st.y0 + ch)},
      {st.x0, st.y1 > ch ? st.y1 - ch : st.y0, std::min(st.x1, st.x0 + cw), st.y1},
      {st.x1 > cw ? st.x1 - cw : st.x0, st.y1 > ch ? st.y1 - ch : st.y0, st.x1, st.y1},
  }};
  std::array<float, 4> env_corners{0.0f, 0.0f, 0.0f, 0.0f};
  for (size_t ci = 0u; ci < 4u; ++ci) {
    uint32_t hit_raw = 0u, hit_env = 0u, tot = 0u;
    for (uint32_t gy = corners[ci].y0; gy < corners[ci].y1; ++gy) {
      const size_t ro = static_cast<size_t>(gy) * static_cast<size_t>(grid.gw);
      for (uint32_t gx = corners[ci].x0; gx < corners[ci].x1; ++gx) {
        if (grid.labels[ro + gx] == cid) ++hit_raw;
        if (shape_cell(gx, gy)) ++hit_env;
        ++tot;
      }
    }
    const float inv_t = 1.0f / static_cast<float>(std::max<uint32_t>(1u, tot));
    m.corner_occupancy[ci] = static_cast<float>(hit_raw) * inv_t;
    env_corners[ci] = static_cast<float>(hit_env) * inv_t;
  }

  // 4-band edge & mid-band normalized spans (using shape_cell so both filled & closed wireframe align).
  const uint32_t band_h = std::max<uint32_t>(1u, bh / 5u);
  const uint32_t band_w = std::max<uint32_t>(1u, bw / 5u);
  auto band_avg_w = [&](uint32_t y_s, uint32_t y_e) noexcept -> float {
    uint32_t acc = 0u, rows = 0u;
    for (uint32_t gy = y_s; gy < y_e; ++gy) {
      for (uint32_t gx = st.x0; gx < st.x1; ++gx) {
        if (shape_cell(gx, gy)) ++acc;
      }
      ++rows;
    }
    return static_cast<float>(acc) / static_cast<float>(std::max<uint32_t>(1u, rows));
  };
  auto band_avg_h = [&](uint32_t x_s, uint32_t x_e) noexcept -> float {
    uint32_t acc = 0u, cols = 0u;
    for (uint32_t gx = x_s; gx < x_e; ++gx) {
      for (uint32_t gy = st.y0; gy < st.y1; ++gy) {
        if (shape_cell(gx, gy)) ++acc;
      }
      ++cols;
    }
    return static_cast<float>(acc) / static_cast<float>(std::max<uint32_t>(1u, cols));
  };

  const float top_w = band_avg_w(st.y0, std::min(st.y1, st.y0 + band_h));
  const float bot_w = band_avg_w(st.y1 > band_h ? st.y1 - band_h : st.y0, st.y1);
  const uint32_t mid_y0 = st.y0 + (bh * 2u) / 5u;
  const uint32_t mid_y1 = std::max(mid_y0 + 1u, std::min(st.y1, st.y0 + (bh * 3u) / 5u));
  const float mid_w = band_avg_w(mid_y0, mid_y1);

  const float left_h = band_avg_h(st.x0, std::min(st.x1, st.x0 + band_w));
  const float right_h = band_avg_h(st.x1 > band_w ? st.x1 - band_w : st.x0, st.x1);
  const uint32_t mid_x0 = st.x0 + (bw * 2u) / 5u;
  const uint32_t mid_x1 = std::max(mid_x0 + 1u, std::min(st.x1, st.x0 + (bw * 3u) / 5u));
  const float mid_h = band_avg_h(mid_x0, mid_x1);

  const float max_tb = std::max(top_w, bot_w);
  const float max_lr = std::max(left_h, right_h);
  m.width_taper_ratio = (max_tb > 1e-3f) ? (std::min(top_w, bot_w) / max_tb) : 1.0f;
  m.height_taper_ratio = (max_lr > 1e-3f) ? (std::min(left_h, right_h) / max_lr) : 1.0f;

  const float top_r = top_w / static_cast<float>(bw);
  const float bot_r = bot_w / static_cast<float>(bw);
  const float mid_w_r = mid_w / static_cast<float>(bw);
  const float left_r = left_h / static_cast<float>(bh);
  const float right_r = right_h / static_cast<float>(bh);
  const float mid_h_r = mid_h / static_cast<float>(bh);

  // Empirical extreme vertex positions in normalized bbox coordinates [-1, +1].
  const float bcx = 0.5f * static_cast<float>(st.x0 + st.x1);
  const float bcy = 0.5f * static_cast<float>(st.y0 + st.y1);
  const float rx_half = 0.5f * static_cast<float>(bw);
  const float ry_half = 0.5f * static_cast<float>(bh);

  const uint32_t tip_h = std::max<uint32_t>(1u, bh / 12u);
  const uint32_t tip_w = std::max<uint32_t>(1u, bw / 12u);
  auto mean_tip_u = [&](uint32_t y_s, uint32_t y_e) noexcept -> float {
    double acc = 0.0;
    uint32_t n = 0u;
    for (uint32_t gy = y_s; gy < y_e; ++gy) {
      for (uint32_t gx = st.x0; gx < st.x1; ++gx) {
        if (shape_cell(gx, gy)) {
          acc += static_cast<double>((static_cast<float>(gx) + 0.5f - bcx) / rx_half);
          ++n;
        }
      }
    }
    return (n > 0u) ? std::clamp(static_cast<float>(acc / static_cast<double>(n)), -1.0f, 1.0f) : 0.0f;
  };
  auto mean_tip_v = [&](uint32_t x_s, uint32_t x_e) noexcept -> float {
    double acc = 0.0;
    uint32_t n = 0u;
    for (uint32_t gx = x_s; gx < x_e; ++gx) {
      for (uint32_t gy = st.y0; gy < st.y1; ++gy) {
        if (shape_cell(gx, gy)) {
          acc += static_cast<double>((static_cast<float>(gy) + 0.5f - bcy) / ry_half);
          ++n;
        }
      }
    }
    return (n > 0u) ? std::clamp(static_cast<float>(acc / static_cast<double>(n)), -1.0f, 1.0f) : 0.0f;
  };

  const float u_top = mean_tip_u(st.y0, std::min(st.y1, st.y0 + tip_h));
  const float u_bot = mean_tip_u(st.y1 > tip_h ? st.y1 - tip_h : st.y0, st.y1);
  const float v_left = mean_tip_v(st.x0, std::min(st.x1, st.x0 + tip_w));
  const float v_right = mean_tip_v(st.x1 > tip_w ? st.x1 - tip_w : st.x0, st.x1);
  const bool valid_quad =
      (std::fabs(u_top) <= 0.55f && std::fabs(u_bot) <= 0.55f &&
       std::fabs(v_left) <= 0.55f && std::fabs(v_right) <= 0.55f);

  // Exact analytical IoUs against L_inf box, L_2 ellipse, L_1/tilted-quad diamond, and 4-way general triangles.
  uint32_t env_area = 0u;
  uint32_t ell_inter = 0u, ell_mod = 0u;
  uint32_t dia_l1_inter = 0u, dia_l1_mod = 0u;
  uint32_t dia_q_inter = 0u, dia_q_mod = 0u;
  std::array<uint32_t, 4> tri_inter{0u, 0u, 0u, 0u};
  std::array<uint32_t, 4> tri_mod{0u, 0u, 0u, 0u};

  for (uint32_t gy = st.y0; gy < st.y1; ++gy) {
    const float v = (static_cast<float>(gy) + 0.5f - bcy) / ry_half;
    const float ty_up = std::clamp(0.5f * (v + 1.0f), 0.0f, 1.0f);
    const float ty_dn = std::clamp(0.5f * (1.0f - v), 0.0f, 1.0f);
    for (uint32_t gx = st.x0; gx < st.x1; ++gx) {
      const bool fg = shape_cell(gx, gy);
      if (fg) ++env_area;
      const float u = (static_cast<float>(gx) + 0.5f - bcx) / rx_half;

      if (u * u + v * v <= 1.02f) {
        ++ell_mod;
        if (fg) ++ell_inter;
      }
      if (std::fabs(u) + std::fabs(v) <= 1.03f) {
        ++dia_l1_mod;
        if (fg) ++dia_l1_inter;
      }
      if (valid_quad) {
        // Clockwise 4-vertex polygon V_T(u_top,-1) -> V_R(1,v_right) -> V_B(u_bot,1) -> V_L(-1,v_left).
        const float e0 = (1.0f - u_top) * (v + 1.0f) - (v_right + 1.0f) * (u - u_top);
        const float e1 = (u_bot - 1.0f) * (v - v_right) - (1.0f - v_right) * (u - 1.0f);
        const float e2 = (-1.0f - u_bot) * (v - 1.0f) - (v_left - 1.0f) * (u - u_bot);
        const float e3 = (u_top + 1.0f) * (v - v_left) - (-1.0f - v_left) * (u + 1.0f);
        if (e0 >= -0.03f && e1 >= -0.03f && e2 >= -0.03f && e3 >= -0.03f) {
          ++dia_q_mod;
          if (fg) ++dia_q_inter;
        }
      }

      const float tx_lf = std::clamp(0.5f * (u + 1.0f), 0.0f, 1.0f);
      const float tx_rt = std::clamp(0.5f * (1.0f - u), 0.0f, 1.0f);
      const bool in_t0 = (u >= u_top * (1.0f - ty_up) - ty_up - 0.03f &&
                          u <= u_top * (1.0f - ty_up) + ty_up + 0.03f);
      const bool in_t1 = (u >= u_bot * (1.0f - ty_dn) - ty_dn - 0.03f &&
                          u <= u_bot * (1.0f - ty_dn) + ty_dn + 0.03f);
      const bool in_t2 = (v >= v_left * (1.0f - tx_lf) - tx_lf - 0.03f &&
                          v <= v_left * (1.0f - tx_lf) + tx_lf + 0.03f);
      const bool in_t3 = (v >= v_right * (1.0f - tx_rt) - tx_rt - 0.03f &&
                          v <= v_right * (1.0f - tx_rt) + tx_rt + 0.03f);
      const std::array<bool, 4> in_t{in_t0, in_t1, in_t2, in_t3};
      for (size_t k = 0u; k < 4u; ++k) {
        if (in_t[k]) {
          ++tri_mod[k];
          if (fg) ++tri_inter[k];
        }
      }
    }
  }

  auto calc_iou = [&](uint32_t inter, uint32_t mod_a) noexcept -> float {
    const uint32_t uni = env_area + mod_a - inter;
    return (uni > 0u) ? (static_cast<float>(inter) / static_cast<float>(uni)) : 0.0f;
  };

  const float box_iou = static_cast<float>(env_area) / static_cast<float>(bw * bh);
  m.ellipse_iou = calc_iou(ell_inter, ell_mod);
  const float dia_l1 = calc_iou(dia_l1_inter, dia_l1_mod);
  const float dia_q = valid_quad ? calc_iou(dia_q_inter, dia_q_mod) : 0.0f;
  m.diamond_iou = std::max(dia_l1, dia_q);
  for (size_t k = 0u; k < 4u; ++k) {
    m.triangle_iou = std::max(m.triangle_iou, calc_iou(tri_inter[k], tri_mod[k]));
  }

  const bool solid_convex = (m.center_filled && m.convex_run_purity >= 0.88f);
  if (!solid_convex && !closed_wireframe) {
    return m;
  }

  size_t corners_filled = 0u;
  size_t corners_empty = 0u;
  for (float c : env_corners) {
    if (c >= 0.62f) ++corners_filled;
    if (c <= 0.18f) ++corners_empty;
  }

  const float min_iou_thr = closed_wireframe ? 0.89f : 0.81f;
  if ((box_iou >= (closed_wireframe ? 0.91f : 0.88f) && corners_filled == 4u) ||
      (solid_convex && box_iou >= 0.86f && corners_filled >= 3u && box_iou > m.ellipse_iou + 0.06f)) {
    m.shape = (m.aspect_ratio >= 0.84f && m.aspect_ratio <= 1.19f)
                  ? ShapeLayoutClass::Square
                  : ShapeLayoutClass::Rectangle;
  } else if (m.ellipse_iou >= (closed_wireframe ? 0.90f : 0.86f) &&
             (closed_wireframe || m.radial_cv <= 0.085f) &&
             m.aspect_ratio >= 0.82f && m.aspect_ratio <= 1.22f &&
             m.ellipse_iou > m.diamond_iou + 0.05f &&
             m.ellipse_iou > box_iou + 0.04f) {
    m.shape = ShapeLayoutClass::Circle;
  } else if (corners_filled == 0u && corners_empty >= 3u &&
             top_r <= 0.52f && bot_r <= 0.52f && left_r <= 0.52f && right_r <= 0.52f &&
             mid_w_r >= 0.72f && mid_h_r >= 0.72f &&
             m.diamond_iou >= min_iou_thr &&
             m.diamond_iou > m.ellipse_iou + 0.05f &&
             m.diamond_iou > m.triangle_iou + 0.05f &&
             m.aspect_ratio >= 0.40f && m.aspect_ratio <= 2.50f) {
    m.shape = ShapeLayoutClass::Diamond;
  } else if ((m.triangle_iou >= min_iou_thr &&
              m.triangle_iou > m.diamond_iou + 0.04f &&
              m.triangle_iou > m.ellipse_iou + 0.04f &&
              box_iou >= 0.34f && box_iou <= 0.65f) ||
             (solid_convex && m.fill_ratio >= 0.40f && m.fill_ratio <= 0.61f &&
              m.diamond_iou < 0.76f &&
              (std::min(m.width_taper_ratio, m.height_taper_ratio) <= 0.46f || m.radial_cv >= 0.16f))) {
    m.shape = ShapeLayoutClass::Triangle;
  }
  return m;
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
  const ComponentGeometryMetrics pm = analyze_component_geometry(grid, primary_cid, primary);

  out.primary_aspect_ratio = pm.aspect_ratio;
  out.primary_fill_ratio = pm.fill_ratio;
  out.radial_cv = pm.radial_cv;
  out.convex_run_purity = pm.convex_run_purity;
  out.center_filled = pm.center_filled;
  out.corner_occupancy = pm.corner_occupancy;
  out.width_taper_ratio = pm.width_taper_ratio;
  out.height_taper_ratio = pm.height_taper_ratio;
  out.ellipse_iou = pm.ellipse_iou;
  out.diamond_iou = pm.diamond_iou;
  out.triangle_iou = pm.triangle_iou;

  const uint32_t obj_count = static_cast<uint32_t>(significant.size());
  out.object_count = obj_count;
  const float primary_dominance =
      static_cast<float>(primary.area) / static_cast<float>(std::max<uint32_t>(1u, total_fg_area));

  // Distinguish single primitives, multi-shape counting scenes (2..20 geometric objects),
  // single glyphs, and multi-line text documents.
  if (obj_count <= 2u && primary_dominance >= 0.85f && is_geometric_primitive(pm.shape)) {
    out.layout_class = pm.shape;
  } else {
    uint32_t substantial_objs = 0u;
    uint32_t primitive_or_solid_objs = 0u;
    const uint32_t sub_min_area = std::max<uint32_t>(8u, total_fg_area / 60u);
    if (obj_count >= 2u && obj_count <= 20u) {
      for (const auto& [cid, cst] : significant) {
        if (cst.area < sub_min_area) continue;
        ++substantial_objs;
        const auto cm = analyze_component_geometry(grid, cid, cst);
        if (is_geometric_primitive(cm.shape) ||
            (cm.center_filled && cm.convex_run_purity >= 0.88f && cst.area >= 20u)) {
          ++primitive_or_solid_objs;
        }
      }
    }

    if (substantial_objs >= 2u && substantial_objs <= 18u &&
        primitive_or_solid_objs * 2u >= substantial_objs) {
      out.layout_class = ShapeLayoutClass::MultiObject;
    } else if (obj_count >= 5u && primary_dominance < 0.55f) {
      out.layout_class = ShapeLayoutClass::TextDocument;
    } else if (obj_count <= 2u && primary_dominance >= 0.85f &&
               out.center_filled && out.convex_run_purity >= 0.94f) {
      out.layout_class = ShapeLayoutClass::Irregular;
    } else if (obj_count <= 3u && primary_dominance >= 0.70f) {
      out.layout_class = ShapeLayoutClass::SingleGlyph;
    } else if (obj_count >= 4u) {
      out.layout_class = ShapeLayoutClass::TextDocument;
    } else {
      out.layout_class = ShapeLayoutClass::Irregular;
    }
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

[[nodiscard]] inline SpatialZone zone_from_norm_xy(float cx, float cy) noexcept {
  const uint8_t col = (cx < (1.0f / 3.0f)) ? 0u : ((cx < (2.0f / 3.0f)) ? 1u : 2u);
  const uint8_t row = (cy < (1.0f / 3.0f)) ? 0u : ((cy < (2.0f / 3.0f)) ? 1u : 2u);
  return static_cast<SpatialZone>(row * 3u + col);
}

// Pass-2 Vision: 3x3 Spatial Zone Map (up to 6 largest CCs) + 1-px-safe Table/Grid Detector.
template <typename PixelSrc>
[[nodiscard]] inline SpatialLayoutFacts analyze_spatial_layout_impl(
    const PixelSrc& src,
    const std::array<uint8_t, 3>& bg_rgb,
    const FgGrid& grid,
    const GeometryResult& geom) {
  SpatialLayoutFacts out{};
  if (src.width == 0u || src.height == 0u || grid.gw == 0u || grid.gh == 0u) return out;

  // 1. Multi-object 3x3 spatial zone & per-object shape+color map for up to 16 significant CCs.
  constexpr uint32_t kMinObjArea = 4u;
  uint32_t total_fg_area = 0u;
  std::vector<std::pair<uint32_t, ComponentStats>> sig;
  sig.reserve(grid.components.size());
  for (size_t i = 0u; i < grid.components.size(); ++i) {
    if (grid.components[i].area >= kMinObjArea) {
      total_fg_area += grid.components[i].area;
      sig.emplace_back(static_cast<uint32_t>(i + 1u), grid.components[i]);
    }
  }

  if (!sig.empty()) {
    std::sort(sig.begin(), sig.end(), [](const auto& a, const auto& b) {
      if (a.second.area != b.second.area) return a.second.area > b.second.area;
      if (a.second.y0 != b.second.y0) return a.second.y0 < b.second.y0;
      return a.second.x0 < b.second.x0;
    });
    const uint32_t min_keep_area = std::max<uint32_t>(6u, total_fg_area / 80u);
    uint32_t distinct_cnt = 0u;
    for (size_t k = 0u; k < sig.size(); ++k) {
      if (k > 0u && sig[k].second.area < min_keep_area) break;
      ++distinct_cnt;
    }
    out.distinct_object_count = distinct_cnt;
    const size_t max_objs = std::min<size_t>(16u, static_cast<size_t>(distinct_cnt));
    out.objects.reserve(max_objs);

    const float inv_w = 1.0f / static_cast<float>(std::max<uint32_t>(1u, src.width));
    const float inv_h = 1.0f / static_cast<float>(std::max<uint32_t>(1u, src.height));
    for (size_t k = 0u; k < max_objs; ++k) {
      const uint32_t cid = sig[k].first;
      const ComponentStats& st = sig[k].second;

      double sum_x = 0.0, sum_y = 0.0;
      uint32_t cnt = 0u;
      std::array<uint32_t, 12> color_hist{};
      uint32_t color_cnt = 0u;
      uint8_t max_d = 0u;
      // Fast two-step color sampling: compute centroid + max contrast first, then core color.
      for (uint32_t gy = st.y0; gy < st.y1; ++gy) {
        const size_t ro = static_cast<size_t>(gy) * static_cast<size_t>(grid.gw);
        const uint32_t sy = std::min(src.height - 1u, gy * grid.stride_y);
        for (uint32_t gx = st.x0; gx < st.x1; ++gx) {
          if (grid.labels[ro + gx] != cid) continue;
          const uint32_t sx = std::min(src.width - 1u, gx * grid.stride_x);
          sum_x += static_cast<double>(sx);
          sum_y += static_cast<double>(sy);
          ++cnt;
          const uint8_t d = rgb_linf_dist(src.pixel_u8(sx, sy), bg_rgb);
          if (d > max_d) max_d = d;
        }
      }
      const uint8_t core_d = static_cast<uint8_t>(
          std::max<uint32_t>(28u, (static_cast<uint32_t>(max_d) * 55u) / 100u));
      const uint32_t step_g = (st.area > 600u) ? 2u : 1u;
      for (uint32_t gy = st.y0; gy < st.y1; gy += step_g) {
        const size_t ro = static_cast<size_t>(gy) * static_cast<size_t>(grid.gw);
        const uint32_t sy = std::min(src.height - 1u, gy * grid.stride_y);
        for (uint32_t gx = st.x0; gx < st.x1; gx += step_g) {
          if (grid.labels[ro + gx] != cid) continue;
          const uint32_t sx = std::min(src.width - 1u, gx * grid.stride_x);
          const auto p = src.pixel_u8(sx, sy);
          if (rgb_linf_dist(p, bg_rgb) >= core_d) {
            ++color_hist[static_cast<size_t>(classify_rgb_fast(p))];
            ++color_cnt;
          }
        }
      }

      NamedColor obj_color = NamedColor::Black;
      if (color_cnt > 0u) {
        size_t best_c = 0u;
        for (size_t ci = 1u; ci < 12u; ++ci) {
          if (color_hist[ci] > color_hist[best_c]) best_c = ci;
        }
        obj_color = static_cast<NamedColor>(best_c);
      }

      const float cx_px = static_cast<float>(sum_x / static_cast<double>(std::max<uint32_t>(1u, cnt)));
      const float cy_px = static_cast<float>(sum_y / static_cast<double>(std::max<uint32_t>(1u, cnt)));
      const float norm_cx = std::clamp(cx_px * inv_w, 0.0f, 1.0f);
      const float norm_cy = std::clamp(cy_px * inv_h, 0.0f, 1.0f);

      SpatialObjectFact obj{};
      obj.zone = zone_from_norm_xy(norm_cx, norm_cy);
      obj.color = obj_color;
      obj.bbox = PixelRect{
          std::min(src.width, st.x0 * grid.stride_x),
          std::min(src.height, st.y0 * grid.stride_y),
          std::min(src.width, st.x1 * grid.stride_x),
          std::min(src.height, st.y1 * grid.stride_y),
      };
      obj.norm_cx = norm_cx;
      obj.norm_cy = norm_cy;
      obj.area_share = static_cast<float>(st.area) / static_cast<float>(std::max<uint32_t>(1u, total_fg_area));
      obj.shape = analyze_component_geometry(grid, cid, st).shape;
      out.objects.push_back(obj);
    }
  }

  // 2. Explicit horizontal/vertical projection-peak table/grid detector (aliasing-safe for 1-2 px rules).
  if (geom.foreground_bbox.has_value() && !is_geometric_primitive(geom.layout_class)) {
    const PixelRect& fb = *geom.foreground_bbox;
    const uint32_t bw = fb.width();
    const uint32_t bh = fb.height();
    if (bw >= 48u && bh >= 48u) {
      constexpr uint32_t kProbes = 40u;
      const uint32_t step_y = std::max<uint32_t>(1u, bh / 1024u);
      const uint32_t step_x = std::max<uint32_t>(1u, bw / 1024u);
      const uint32_t min_run = (kProbes * 55u) / 100u;  // >= 22 contiguous probes across bbox
      const uint32_t max_h_thick = std::max<uint32_t>(8u, bh / 24u);
      const uint32_t max_v_thick = std::max<uint32_t>(8u, bw / 24u);
      const uint32_t min_h_gap = std::max<uint32_t>(6u, bh / 40u);
      const uint32_t min_v_gap = std::max<uint32_t>(6u, bw / 40u);

      std::vector<uint32_t> h_lines;
      bool in_h = false;
      uint32_t h_start = 0u, h_end = 0u;
      for (uint32_t y = fb.y0; y < fb.y1; y += step_y) {
        uint32_t run = 0u, best_run = 0u;
        for (uint32_t pi = 0u; pi < kProbes; ++pi) {
          const uint32_t x = fb.x0 + ((bw - 1u) * pi) / (kProbes - 1u);
          if (rgb_linf_dist(src.pixel_u8(x, y), bg_rgb) > 28u) {
            ++run;
            if (run > best_run) best_run = run;
          } else {
            run = 0u;
          }
        }
        const bool hit = (best_run >= min_run);
        if (hit) {
          if (!in_h) {
            in_h = true;
            h_start = y;
          }
          h_end = y;
        } else if (in_h) {
          if (h_end - h_start <= max_h_thick) {
            const uint32_t mid = (h_start + h_end) / 2u;
            if (h_lines.empty() || mid - h_lines.back() >= min_h_gap) h_lines.push_back(mid);
          }
          in_h = false;
        }
      }
      if (in_h && (h_end - h_start <= max_h_thick)) {
        const uint32_t mid = (h_start + h_end) / 2u;
        if (h_lines.empty() || mid - h_lines.back() >= min_h_gap) h_lines.push_back(mid);
      }

      std::vector<uint32_t> v_lines;
      bool in_v = false;
      uint32_t v_start = 0u, v_end = 0u;
      for (uint32_t x = fb.x0; x < fb.x1; x += step_x) {
        uint32_t run = 0u, best_run = 0u;
        for (uint32_t pi = 0u; pi < kProbes; ++pi) {
          const uint32_t y = fb.y0 + ((bh - 1u) * pi) / (kProbes - 1u);
          if (rgb_linf_dist(src.pixel_u8(x, y), bg_rgb) > 28u) {
            ++run;
            if (run > best_run) best_run = run;
          } else {
            run = 0u;
          }
        }
        const bool hit = (best_run >= min_run);
        if (hit) {
          if (!in_v) {
            in_v = true;
            v_start = x;
          }
          v_end = x;
        } else if (in_v) {
          if (v_end - v_start <= max_v_thick) {
            const uint32_t mid = (v_start + v_end) / 2u;
            if (v_lines.empty() || mid - v_lines.back() >= min_v_gap) v_lines.push_back(mid);
          }
          in_v = false;
        }
      }
      if (in_v && (v_end - v_start <= max_v_thick)) {
        const uint32_t mid = (v_start + v_end) / 2u;
        if (v_lines.empty() || mid - v_lines.back() >= min_v_gap) v_lines.push_back(mid);
      }

      if ((h_lines.size() >= 3u && v_lines.size() >= 2u) ||
          (h_lines.size() >= 2u && v_lines.size() >= 3u)) {
        const uint32_t edge_tol_y = std::max<uint32_t>(8u, bh / 12u);
        const uint32_t edge_tol_x = std::max<uint32_t>(8u, bw / 12u);
        uint32_t rows = static_cast<uint32_t>(h_lines.size() - 1u);
        if (h_lines.front() > fb.y0 + edge_tol_y) ++rows;
        if (fb.y1 > h_lines.back() + edge_tol_y) ++rows;
        uint32_t cols = static_cast<uint32_t>(v_lines.size() - 1u);
        if (v_lines.front() > fb.x0 + edge_tol_x) ++cols;
        if (fb.x1 > v_lines.back() + edge_tol_x) ++cols;
        if (rows >= 2u && cols >= 2u) {
          out.has_table_grid = true;
          out.est_table_rows = rows;
          out.est_table_cols = cols;
        }
      }
    }
  }

  return out;
}

// Pass-2 Vision: Dark-Mode Polarity, 90-deg Orientation, Valley-Safe Multi-Strip Tiler & OCR Quality.
template <typename PixelSrc>
[[nodiscard]] inline std::pair<VisualTilingPlan, OcrQualityFacts> analyze_tiling_and_ocr_quality_impl(
    const PixelSrc& src,
    const std::array<uint8_t, 3>& bg_rgb,
    const ColorSenseResult& color,
    const FgGrid& grid,
    const GeometryResult& geom,
    const BiweaveBudgetResult& budget,
    const SpatialLayoutFacts& spatial) {
  VisualTilingPlan tiling{};
  OcrQualityFacts ocr{};
  if (src.width == 0u || src.height == 0u) return {tiling, ocr};

  // 1. Background polarity (Light vs Dark from border background luminance < 0.35f).
  const float bg_luma = (0.2126f * static_cast<float>(bg_rgb[0]) +
                         0.7152f * static_cast<float>(bg_rgb[1]) +
                         0.0722f * static_cast<float>(bg_rgb[2])) * (1.0f / 255.0f);
  tiling.bg_polarity = (bg_luma < 0.35f) ? BgPolarity::Dark : BgPolarity::Light;

  // 2. 90-degree text orientation hint via horizontal vs vertical ink-projection variance ratio.
  if (geom.foreground_bbox.has_value() && !spatial.has_table_grid &&
      !is_geometric_primitive(geom.layout_class) && budget.glyph_component_count >= 6u &&
      grid.gw > 0u && grid.gh > 0u) {
    const uint32_t gx0 = std::min(grid.gw - 1u, geom.foreground_bbox->x0 / grid.stride_x);
    const uint32_t gy0 = std::min(grid.gh - 1u, geom.foreground_bbox->y0 / grid.stride_y);
    const uint32_t gx1 = std::min(grid.gw, div_ceil_u32(geom.foreground_bbox->x1, grid.stride_x));
    const uint32_t gy1 = std::min(grid.gh, div_ceil_u32(geom.foreground_bbox->y1, grid.stride_y));
    const uint32_t gw_sub = (gx1 > gx0) ? (gx1 - gx0) : 1u;
    const uint32_t gh_sub = (gy1 > gy0) ? (gy1 - gy0) : 1u;

    std::vector<float> row_d(gh_sub, 0.0f);
    std::vector<float> col_d(gw_sub, 0.0f);
    for (uint32_t gy = gy0; gy < gy1; ++gy) {
      const size_t ro = static_cast<size_t>(gy) * static_cast<size_t>(grid.gw);
      uint32_t rcnt = 0u;
      for (uint32_t gx = gx0; gx < gx1; ++gx) {
        if (grid.mask[ro + gx] != 0u) {
          ++rcnt;
          col_d[gx - gx0] += 1.0f;
        }
      }
      row_d[gy - gy0] = static_cast<float>(rcnt) / static_cast<float>(gw_sub);
    }
    for (float& v : col_d) v /= static_cast<float>(gh_sub);

    auto smooth_var = [](const std::vector<float>& v) -> float {
      if (v.size() < 2u) return 0.0f;
      // 3-tap smoothing suppresses high-frequency inter-glyph gaps while preserving wide line valleys.
      std::vector<float> s(v.size(), 0.0f);
      for (size_t i = 0u; i < v.size(); ++i) {
        const float p = (i > 0u) ? v[i - 1u] : v[i];
        const float n = (i + 1u < v.size()) ? v[i + 1u] : v[i];
        s[i] = 0.25f * p + 0.50f * v[i] + 0.25f * n;
      }
      double sum = 0.0, sq = 0.0;
      for (float x : s) {
        sum += static_cast<double>(x);
        sq += static_cast<double>(x) * static_cast<double>(x);
      }
      const double m = sum / static_cast<double>(s.size());
      return static_cast<float>(std::max(0.0, sq / static_cast<double>(s.size()) - m * m));
    };
    const float var_h = smooth_var(row_d);
    const float var_v = smooth_var(col_d);

    // Count vertical ink bands & reject single-line horizontal text (where each band is 1 glyph).
    uint32_t v_bands = 0u;
    bool in_vb = false;
    uint32_t vb_cols = 0u;
    for (float d : col_d) {
      if (d > 0.015f) {
        if (!in_vb) {
          in_vb = true;
          vb_cols = 1u;
        } else {
          ++vb_cols;
        }
      } else if (in_vb) {
        if (vb_cols >= 2u) ++v_bands;
        in_vb = false;
        vb_cols = 0u;
      }
    }
    if (in_vb && vb_cols >= 2u) ++v_bands;

    const float ccs_per_vband =
        (v_bands > 0u) ? (static_cast<float>(budget.glyph_component_count) / static_cast<float>(v_bands))
                       : 0.0f;
    if (v_bands >= 2u && ccs_per_vband >= 2.5f && var_v > var_h * 2.0f && var_v > 1e-4f) {
      tiling.orientation_hint = OrientationHint::Rotated90Text;
    }
  }

  // 3. Valley-Safe Multi-Strip Tiler Decision Graph (OverviewOnly / SingleTightRoi / OverviewPlusStrips).
  if (budget.est_glyph_height_px > 0.0f && budget.est_glyph_height_px < 24.0f &&
      budget.est_text_line_count >= 8u && geom.foreground_bbox.has_value()) {
    const PixelRect& fb = *geom.foreground_bbox;
    const PixelRect base_rect =
        (budget.roi_plan.has_value() && budget.roi_plan->recommend_crop)
            ? budget.roi_plan->crop_rect
            : PixelRect{0u, 0u, src.width, src.height};
    const uint32_t num_strips = (budget.est_text_line_count >= 12u) ? 3u : 2u;

    // Exact source-row ink check inside [fb.x0, fb.x1) so strip boundaries NEVER slice through ink.
    auto row_ink_count = [&](uint32_t y) -> uint32_t {
      uint32_t ink = 0u;
      for (uint32_t x = fb.x0; x < fb.x1; ++x) {
        if (rgb_linf_dist(src.pixel_u8(x, y), bg_rgb) > 28u) ++ink;
      }
      return ink;
    };

    std::vector<uint32_t> splits;
    splits.reserve(num_strips - 1u);
    const uint32_t span_y = fb.height();
    const uint32_t search_rad = std::max<uint32_t>(16u, span_y / 6u);
    for (uint32_t k = 1u; k < num_strips; ++k) {
      const uint32_t y_target = fb.y0 + (span_y * k) / num_strips;
      const uint32_t y_lo = std::max(fb.y0 + 8u, (y_target > search_rad) ? (y_target - search_rad) : 0u);
      const uint32_t y_hi = std::min(fb.y1 > 8u ? fb.y1 - 8u : fb.y1, y_target + search_rad);
      if (y_hi <= y_lo) continue;

      // Find the widest contiguous 0-ink horizontal valley closest to y_target.
      uint32_t best_y = y_target;
      uint32_t best_ink = UINT32_MAX;
      int64_t best_dist = INT64_MAX;
      bool found_zero_valley = false;

      uint32_t y = y_lo;
      while (y < y_hi) {
        const uint32_t ink = row_ink_count(y);
        if (ink == 0u) {
          const uint32_t v_start = y;
          while (y < y_hi && row_ink_count(y) == 0u) ++y;
          const uint32_t v_end = y;  // exclusive
          const uint32_t v_mid = v_start + (v_end - v_start) / 2u;
          const int64_t dist = std::llabs(static_cast<int64_t>(v_mid) - static_cast<int64_t>(y_target));
          // Prefer valleys >= 2 px tall so both (v_mid - 1) and v_mid are guaranteed 0-ink.
          const bool wide_enough = (v_end - v_start >= 2u);
          if (!found_zero_valley || (wide_enough && dist < best_dist)) {
            found_zero_valley = true;
            best_ink = 0u;
            best_y = v_mid;
            best_dist = dist;
          }
        } else {
          if (!found_zero_valley) {
            const int64_t dist = std::llabs(static_cast<int64_t>(y) - static_cast<int64_t>(y_target));
            if (ink < best_ink || (ink == best_ink && dist < best_dist)) {
              best_ink = ink;
              best_y = y;
              best_dist = dist;
            }
          }
          ++y;
        }
      }
      if (splits.empty() || best_y > splits.back() + 16u) {
        splits.push_back(best_y);
      }
    }

    if (!splits.empty()) {
      tiling.tile_mode = VisualTileMode::OverviewPlusStrips;
      uint32_t cur_y = base_rect.y0;
      for (uint32_t sy : splits) {
        if (sy > cur_y + 4u && sy < base_rect.y1) {
          tiling.strip_rects.push_back(PixelRect{base_rect.x0, cur_y, base_rect.x1, sy});
          cur_y = sy;
        }
      }
      if (base_rect.y1 > cur_y + 4u) {
        tiling.strip_rects.push_back(PixelRect{base_rect.x0, cur_y, base_rect.x1, base_rect.y1});
      }
      if (tiling.strip_rects.size() < 2u) {
        tiling.strip_rects.clear();
        tiling.tile_mode =
            (budget.roi_plan.has_value() && budget.roi_plan->recommend_crop)
                ? VisualTileMode::SingleTightRoi
                : VisualTileMode::OverviewOnly;
      }
    }
  }
  if (tiling.tile_mode == VisualTileMode::OverviewOnly &&
      budget.roi_plan.has_value() && budget.roi_plan->recommend_crop) {
    tiling.tile_mode = VisualTileMode::SingleTightRoi;
  }

  // 4. Print / OCR Spacing Anomaly Micro-Determinist: margin clipping & kerning anomalies.
  if (color.fg_pixel_ratio > 0.002f && color.fg_pixel_ratio < 0.90f && geom.foreground_bbox.has_value()) {
    const uint32_t w = src.width;
    const uint32_t h = src.height;
    const uint32_t step_x = std::max<uint32_t>(1u, w / 256u);
    const uint32_t step_y = std::max<uint32_t>(1u, h / 256u);
    uint32_t rim_hits = 0u;
    uint32_t min_rim = 3u;
    auto check_px = [&](uint32_t x, uint32_t y, uint32_t d_edge) {
      if (rgb_linf_dist(src.pixel_u8(x, y), bg_rgb) > 36u) {
        ++rim_hits;
        if (d_edge < min_rim) min_rim = d_edge;
      }
    };
    const uint32_t max_rim = std::min<uint32_t>(3u, std::min(w, h));
    for (uint32_t d = 0u; d < max_rim; ++d) {
      for (uint32_t x = 0u; x < w; x += step_x) {
        check_px(x, d, d);
        if (h - 1u - d != d) check_px(x, h - 1u - d, d);
      }
      for (uint32_t y = max_rim; y + max_rim < h; y += step_y) {
        check_px(d, y, d);
        if (w - 1u - d != d) check_px(w - 1u - d, y, d);
      }
    }
    if (rim_hits >= 4u) {
      ocr.margin_clip_warning = true;
      ocr.min_border_margin_px = min_rim;
    } else {
      const PixelRect& fb = *geom.foreground_bbox;
      const uint32_t m_left = fb.x0;
      const uint32_t m_top = fb.y0;
      const uint32_t m_right = (w > fb.x1) ? (w - fb.x1) : 0u;
      const uint32_t m_bot = (h > fb.y1) ? (h - fb.y1) : 0u;
      ocr.min_border_margin_px = std::min(std::min(m_left, m_right), std::min(m_top, m_bot));
      ocr.margin_clip_warning = (ocr.min_border_margin_px <= 2u);
    }

    // Inter-glyph kerning spike detector on text layouts.
    if (budget.glyph_component_count >= 8u && budget.est_glyph_height_px > 2.0f &&
        !is_geometric_primitive(geom.layout_class)) {
      struct GlyphBox {
        float x0, x1, cy;
      };
      std::vector<GlyphBox> glyphs;
      glyphs.reserve(grid.components.size());
      const float max_gh = budget.est_glyph_height_px * 2.2f;
      const float min_gh = std::max(2.0f, budget.est_glyph_height_px * 0.35f);
      for (const auto& c : grid.components) {
        if (c.area < 2u) continue;
        const float gx0_px = static_cast<float>(c.x0 * grid.stride_x);
        const float gx1_px = static_cast<float>(c.x1 * grid.stride_x);
        const float gy0_px = static_cast<float>(c.y0 * grid.stride_y);
        const float gy1_px = static_cast<float>(c.y1 * grid.stride_y);
        const float ch = gy1_px - gy0_px;
        if (ch >= min_gh && ch <= max_gh) {
          glyphs.push_back(GlyphBox{gx0_px, gx1_px, 0.5f * (gy0_px + gy1_px)});
        }
      }
      if (glyphs.size() >= 8u) {
        std::sort(glyphs.begin(), glyphs.end(), [](const GlyphBox& a, const GlyphBox& b) {
          return a.cy < b.cy;
        });
        const float line_tol = std::max(4.0f, budget.est_glyph_height_px * 0.65f);
        const float max_gap_px = budget.est_glyph_height_px * 4.5f;
        std::vector<float> gaps;
        gaps.reserve(glyphs.size());

        size_t i = 0u;
        while (i < glyphs.size()) {
          size_t j = i + 1u;
          const float base_y = glyphs[i].cy;
          while (j < glyphs.size() && std::fabs(glyphs[j].cy - base_y) <= line_tol) ++j;
          if (j - i >= 3u) {
            std::sort(glyphs.begin() + static_cast<std::ptrdiff_t>(i),
                      glyphs.begin() + static_cast<std::ptrdiff_t>(j),
                      [](const GlyphBox& a, const GlyphBox& b) { return a.x0 < b.x0; });
            for (size_t k = i; k + 1u < j; ++k) {
              const float gap = std::max(0.0f, glyphs[k + 1u].x0 - glyphs[k].x1);
              if (gap <= max_gap_px) gaps.push_back(gap);
            }
          }
          i = j;
        }

        if (gaps.size() >= 6u) {
          double sum = 0.0, sq = 0.0;
          for (float g : gaps) {
            sum += static_cast<double>(g);
            sq += static_cast<double>(g) * static_cast<double>(g);
          }
          const double mean = sum / static_cast<double>(gaps.size());
          const double var = std::max(0.0, sq / static_cast<double>(gaps.size()) - mean * mean);
          ocr.inter_glyph_gap_cv =
              (mean > 1e-4) ? static_cast<float>(std::sqrt(var) / mean) : 0.0f;

          std::sort(gaps.begin(), gaps.end());
          const float p25 = gaps[(gaps.size() - 1u) / 4u];
          const float p95 = gaps[((gaps.size() - 1u) * 95u) / 100u];
          const float denom = std::max(2.0f, p25);
          // Flag anomalous wide-vs-tight inter-glyph kerning spikes (cramped pairs + wide gaps).
          if (ocr.inter_glyph_gap_cv >= 0.85f && (p95 / denom) >= 4.0f) {
            ocr.dense_kerning_warning = true;
          }
        }
      }
    }
  }

  return {std::move(tiling), ocr};
}

// ---------------------------------------------------------------------------
// Pass-2 Audio DSP Kernels (pure <cmath>, zero external dependencies, <0.5 ms)
// ---------------------------------------------------------------------------
struct BiquadFilter {
  float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f;
  float a1 = 0.0f, a2 = 0.0f;
  float z1 = 0.0f, z2 = 0.0f;

  static BiquadFilter make_butterworth_hpf(float fc_hz, float fs_hz) noexcept {
    constexpr float kPi = 3.14159265358979323846f;
    constexpr float kSqrt2 = 1.41421356237309504880f;
    const float w0 = 2.0f * kPi * fc_hz / fs_hz;
    const float cw = std::cos(w0);
    const float sw = std::sin(w0);
    const float alpha = sw / kSqrt2;  // Q = 1/sqrt(2)
    const float a0 = 1.0f + alpha;
    const float inv_a0 = 1.0f / a0;
    BiquadFilter f{};
    f.b0 = ((1.0f + cw) * 0.5f) * inv_a0;
    f.b1 = -(1.0f + cw) * inv_a0;
    f.b2 = ((1.0f + cw) * 0.5f) * inv_a0;
    f.a1 = (-2.0f * cw) * inv_a0;
    f.a2 = (1.0f - alpha) * inv_a0;
    return f;
  }

  static BiquadFilter make_butterworth_lpf(float fc_hz, float fs_hz) noexcept {
    constexpr float kPi = 3.14159265358979323846f;
    constexpr float kSqrt2 = 1.41421356237309504880f;
    const float w0 = 2.0f * kPi * fc_hz / fs_hz;
    const float cw = std::cos(w0);
    const float sw = std::sin(w0);
    const float alpha = sw / kSqrt2;  // Q = 1/sqrt(2)
    const float a0 = 1.0f + alpha;
    const float inv_a0 = 1.0f / a0;
    BiquadFilter f{};
    f.b0 = ((1.0f - cw) * 0.5f) * inv_a0;
    f.b1 = (1.0f - cw) * inv_a0;
    f.b2 = ((1.0f - cw) * 0.5f) * inv_a0;
    f.a1 = (-2.0f * cw) * inv_a0;
    f.a2 = (1.0f - alpha) * inv_a0;
    return f;
  }

  [[nodiscard]] float step(float x) noexcept {
    const float y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2;
    z2 = b2 * x - a2 * y;
    return y;
  }
};

// Pure-<cmath> 128-point radix-2 Hann-windowed FFT power spectrum (bins 0..64, 125 Hz/bin @ 16 kHz).
inline void fft128_power_spectrum(const float* samples_128, std::array<float, 65>& power_out) noexcept {
  constexpr size_t kN = 128u;
  constexpr float kPi = 3.14159265358979323846f;
  static const std::array<float, kN> kHann = []() {
    std::array<float, kN> w{};
    for (size_t i = 0u; i < kN; ++i) {
      w[i] = 0.5f * (1.0f - std::cos(2.0f * kPi * static_cast<float>(i) / static_cast<float>(kN - 1u)));
    }
    return w;
  }();
  static const std::array<uint8_t, kN> kBitRev = []() {
    std::array<uint8_t, kN> r{};
    for (size_t i = 0u; i < kN; ++i) {
      size_t x = i, y = 0u;
      for (int b = 0; b < 7; ++b) {
        y = (y << 1u) | (x & 1u);
        x >>= 1u;
      }
      r[i] = static_cast<uint8_t>(y);
    }
    return r;
  }();
  static const std::array<float, kN / 2u> kCos = []() {
    std::array<float, kN / 2u> t{};
    for (size_t i = 0u; i < kN / 2u; ++i) {
      t[i] = std::cos(-2.0f * kPi * static_cast<float>(i) / static_cast<float>(kN));
    }
    return t;
  }();
  static const std::array<float, kN / 2u> kSin = []() {
    std::array<float, kN / 2u> t{};
    for (size_t i = 0u; i < kN / 2u; ++i) {
      t[i] = std::sin(-2.0f * kPi * static_cast<float>(i) / static_cast<float>(kN));
    }
    return t;
  }();

  std::array<float, kN> re{};
  std::array<float, kN> im{};
  for (size_t i = 0u; i < kN; ++i) {
    re[kBitRev[i]] = samples_128[i] * kHann[i];
  }

  for (size_t len = 2u; len <= kN; len <<= 1u) {
    const size_t half = len >> 1u;
    const size_t step = kN / len;
    for (size_t i = 0u; i < kN; i += len) {
      for (size_t j = 0u; j < half; ++j) {
        const float wr = kCos[j * step];
        const float wi = kSin[j * step];
        const float tr = re[i + j + half] * wr - im[i + j + half] * wi;
        const float ti = re[i + j + half] * wi + im[i + j + half] * wr;
        re[i + j + half] = re[i + j] - tr;
        im[i + j + half] = im[i + j] - ti;
        re[i + j] += tr;
        im[i + j] += ti;
      }
    }
  }

  for (size_t k = 0u; k <= kN / 2u; ++k) {
    power_out[k] = re[k] * re[k] + im[k] * im[k];
  }
}

// Fast YIN CMNDF F0 estimator on 4 kHz decimated PCM (70-420 Hz -> lags 9..58, parabolic refined).
[[nodiscard]] inline float yin_estimate_f0_4khz(
    const float* dec4, size_t dec4_len, size_t offset) noexcept {
  constexpr size_t kMinLag = 9u;   // 4000 / 9 = 444.4 Hz
  constexpr size_t kMaxLag = 58u;  // 4000 / 58 = 68.97 Hz
  constexpr size_t kWin = 64u;
  if (dec4_len < kWin + kMaxLag + 1u) return 0.0f;
  const size_t start = std::min(offset, dec4_len - (kWin + kMaxLag + 1u));
  const float* x = dec4 + start;

  // Reject near-silent windows.
  float e0 = 0.0f;
  for (size_t j = 0u; j < kWin; ++j) e0 += x[j] * x[j];
  if (e0 < 1e-8f) return 0.0f;

  std::array<float, kMaxLag + 1u> d{};
  std::array<float, kMaxLag + 1u> cmndf{};
  cmndf[0] = 1.0f;
  float running = 0.0f;
  for (size_t tau = 1u; tau <= kMaxLag; ++tau) {
    float acc = 0.0f;
    for (size_t j = 0u; j < kWin; ++j) {
      const float diff = x[j] - x[j + tau];
      acc += diff * diff;
    }
    d[tau] = acc;
    running += acc;
    cmndf[tau] = (running > 1e-12f) ? (acc * static_cast<float>(tau) / running) : 1.0f;
  }

  // First local minimum below YIN threshold (prevents subharmonic octave errors).
  size_t best_tau = 0u;
  constexpr float kYinThresh = 0.25f;
  for (size_t tau = kMinLag; tau < kMaxLag; ++tau) {
    if (cmndf[tau] < kYinThresh) {
      while (tau + 1u < kMaxLag && cmndf[tau + 1u] < cmndf[tau]) ++tau;
      best_tau = tau;
      break;
    }
  }
  if (best_tau == 0u) {
    float best_v = 0.30f;
    for (size_t tau = kMinLag; tau <= kMaxLag; ++tau) {
      if (cmndf[tau] < best_v) {
        best_v = cmndf[tau];
        best_tau = tau;
      }
    }
  }
  if (best_tau == 0u) return 0.0f;

  float tau_ref = static_cast<float>(best_tau);
  if (best_tau > kMinLag && best_tau < kMaxLag) {
    const float s0 = cmndf[best_tau - 1u];
    const float s1 = cmndf[best_tau];
    const float s2 = cmndf[best_tau + 1u];
    const float denom = 2.0f * (s0 - 2.0f * s1 + s2);
    if (std::fabs(denom) > 1e-7f) {
      const float delta = std::clamp((s0 - s2) / denom, -0.5f, 0.5f);
      tau_ref += delta;
    }
  }
  const float f0 = 4000.0f / tau_ref;
  return (f0 >= 70.0f && f0 <= 420.0f) ? f0 : 0.0f;
}

[[nodiscard]] inline float median_of_copy(std::vector<float> v) noexcept {
  if (v.empty()) return 0.0f;
  const size_t mid = v.size() / 2u;
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
  return v[mid];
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


template <typename PixelSrc>
[[nodiscard]] inline ChartStructureFacts analyze_chart_structure_impl(
    const PixelSrc& src,
    const ColorSenseResult& color,
    const FgGrid& grid,
    const GeometryResult& geom,
    const BiweaveBudgetResult& text_budget,
    const SpatialLayoutFacts& spatial) {
  ChartStructureFacts out{};
  if (src.width < 32u || src.height < 32u || grid.gw < 24u || grid.gh < 24u) {
    return out;
  }
  if (geom.layout_class == ShapeLayoutClass::Empty || color.fg_pixel_ratio > 0.78f) {
    return out;
  }

  // Border-uniformity check prevents continuous-tone edge-to-edge natural photos from triggering chart rules.
  {
    const int bgr = static_cast<int>(color.background_rgb[0]);
    const int bgg = static_cast<int>(color.background_rgb[1]);
    const int bgb = static_cast<int>(color.background_rgb[2]);
    uint32_t b_match = 0u, b_tot = 0u;
    auto chk_b = [&](uint32_t x, uint32_t y) noexcept {
      const auto px = src.pixel_u8(x, y);
      const int l1 = std::abs(static_cast<int>(px[0]) - bgr) +
                     std::abs(static_cast<int>(px[1]) - bgg) +
                     std::abs(static_cast<int>(px[2]) - bgb);
      if (l1 <= 46) ++b_match;
      ++b_tot;
    };
    const uint32_t bsx = std::max<uint32_t>(1u, src.width / 96u);
    const uint32_t bsy = std::max<uint32_t>(1u, src.height / 96u);
    for (uint32_t x = 0u; x < src.width; x += bsx) {
      chk_b(x, 0u);
      chk_b(x, src.height - 1u);
    }
    for (uint32_t y = 0u; y < src.height; y += bsy) {
      chk_b(0u, y);
      chk_b(src.width - 1u, y);
    }
    if (b_tot > 0u && static_cast<float>(b_match) / static_cast<float>(b_tot) < 0.52f) {
      return out;
    }
  }

  const uint32_t gw = grid.gw;
  const uint32_t gh = grid.gh;
  auto mask_at = [&](uint32_t gx, uint32_t gy) noexcept -> uint8_t {
    return grid.mask[static_cast<size_t>(gy) * static_cast<size_t>(gw) + static_cast<size_t>(gx)];
  };

  // Pure-polar 72-ray Pie / Donut chart detector (runs before single-primitive Circle early-out so
  // multi-slice pie charts whose touching slices merge into 1 circular CC classify as PieChart!).
  if (color.secondary_fg.has_value() && !spatial.has_table_grid) {
    struct DiskCand {
      float cx_px = 0.0f;
      float cy_px = 0.0f;
      float r_px = 0.0f;
      bool valid = false;
    };
    std::array<DiskCand, 2> cands{};
    // Candidate A: primary foreground bbox when near-circular (touching-slice pie or donut ring).
    if (geom.foreground_bbox.has_value() && !grid.components.empty()) {
      size_t p_idx = 0u;
      for (size_t i = 1u; i < grid.components.size(); ++i) {
        if (grid.components[i].area > grid.components[p_idx].area) p_idx = i;
      }
      const auto& pc = grid.components[p_idx];
      const float pw = static_cast<float>((pc.x1 - pc.x0) * grid.stride_x);
      const float ph = static_cast<float>((pc.y1 - pc.y0) * grid.stride_y);
      const float ar = (ph > 1.0f) ? (pw / ph) : 0.0f;
      const float diam = 0.5f * (pw + ph);
      if (ar >= 0.76f && ar <= 1.32f && diam >= 0.24f * static_cast<float>(std::min(src.width, src.height))) {
        cands[0] = DiskCand{
            static_cast<float>(pc.x0 + pc.x1) * 0.5f * static_cast<float>(grid.stride_x),
            static_cast<float>(pc.y0 + pc.y1) * 0.5f * static_cast<float>(grid.stride_y),
            0.25f * (pw + ph),
            true};
      }
    }
    // Candidate B: chromatic cluster bbox (handles exploded/white-divider multi-wedge pie charts).
    {
      uint32_t cx0 = gw, cy0 = gh, cx1 = 0u, cy1 = 0u, c_hits = 0u;
      for (uint32_t gy = 0u; gy < gh; ++gy) {
        const uint32_t sy = std::min(src.height - 1u, gy * grid.stride_y);
        for (uint32_t gx = 0u; gx < gw; ++gx) {
          if (mask_at(gx, gy) == 0u) continue;
          const uint32_t sx = std::min(src.width - 1u, gx * grid.stride_x);
          const auto px = src.pixel_u8(sx, sy);
          if (rgb_linf_dist(px, color.background_rgb) < 36u) continue;
          const NamedColor nc = classify_rgb_fast(px);
          if (nc != NamedColor::Black && nc != NamedColor::Gray &&
              nc != NamedColor::White && nc != color.background_name) {
            cx0 = std::min(cx0, gx);
            cy0 = std::min(cy0, gy);
            cx1 = std::max(cx1, gx + 1u);
            cy1 = std::max(cy1, gy + 1u);
            ++c_hits;
          }
        }
      }
      if (c_hits >= 24u && cx1 > cx0 + 6u && cy1 > cy0 + 6u) {
        const float pw = static_cast<float>((cx1 - cx0) * grid.stride_x);
        const float ph = static_cast<float>((cy1 - cy0) * grid.stride_y);
        const float ar = (ph > 1.0f) ? (pw / ph) : 0.0f;
        const float diam = 0.5f * (pw + ph);
        if (ar >= 0.74f && ar <= 1.35f && diam >= 0.24f * static_cast<float>(std::min(src.width, src.height))) {
          cands[1] = DiskCand{
              static_cast<float>(cx0 + cx1) * 0.5f * static_cast<float>(grid.stride_x),
              static_cast<float>(cy0 + cy1) * 0.5f * static_cast<float>(grid.stride_y),
              0.25f * (pw + ph),
              true};
        }
      }
    }

    for (const auto& dc : cands) {
      if (!dc.valid || dc.r_px < 16.0f) continue;
      constexpr uint32_t kRays = 72u;
      constexpr float kTwoPi = 6.28318530717958647692f;
      std::array<int, kRays> ray_col{};
      ray_col.fill(-1);
      uint32_t fg_rays = 0u;
      uint32_t rim_in_fg = 0u;
      uint32_t out_fg = 0u, out_tot = 0u;

      for (uint32_t ri = 0u; ri < kRays; ++ri) {
        const float ang = (kTwoPi * static_cast<float>(ri)) / static_cast<float>(kRays);
        const float ca = std::cos(ang);
        const float sa = std::sin(ang);
        std::array<uint32_t, 12> r_hist{};
        uint32_t r_hits = 0u;
        for (float rf : {0.44f, 0.54f, 0.64f, 0.74f, 0.86f}) {
          const int px_i = static_cast<int>(std::lround(dc.cx_px + ca * dc.r_px * rf));
          const int py_i = static_cast<int>(std::lround(dc.cy_px + sa * dc.r_px * rf));
          if (px_i < 0 || py_i < 0 ||
              px_i >= static_cast<int>(src.width) || py_i >= static_cast<int>(src.height)) {
            continue;
          }
          const auto p = src.pixel_u8(static_cast<uint32_t>(px_i), static_cast<uint32_t>(py_i));
          if (rgb_linf_dist(p, color.background_rgb) > 32u) {
            ++r_hist[static_cast<size_t>(classify_rgb_fast(p))];
            ++r_hits;
          }
        }
        // True pie/donut wedge has radial continuity & single-color constancy along the ray!
        if (r_hits >= 4u) {
          size_t best_c = 0u;
          for (size_t ci = 1u; ci < 12u; ++ci) {
            if (r_hist[ci] > r_hist[best_c]) best_c = ci;
          }
          if (r_hist[best_c] >= 4u) {
            ++fg_rays;
            ray_col[ri] = static_cast<int>(best_c);
          }
        }

        const int ix_i = static_cast<int>(std::lround(dc.cx_px + ca * dc.r_px * 0.90f));
        const int iy_i = static_cast<int>(std::lround(dc.cy_px + sa * dc.r_px * 0.90f));
        if (ix_i >= 0 && iy_i >= 0 &&
            ix_i < static_cast<int>(src.width) && iy_i < static_cast<int>(src.height)) {
          const auto ip = src.pixel_u8(static_cast<uint32_t>(ix_i), static_cast<uint32_t>(iy_i));
          if (rgb_linf_dist(ip, color.background_rgb) > 32u) ++rim_in_fg;
        }

        const int ox_i = static_cast<int>(std::lround(dc.cx_px + ca * dc.r_px * 1.08f));
        const int oy_i = static_cast<int>(std::lround(dc.cy_px + sa * dc.r_px * 1.08f));
        if (ox_i >= 0 && oy_i >= 0 &&
            ox_i < static_cast<int>(src.width) && oy_i < static_cast<int>(src.height)) {
          ++out_tot;
          const auto op = src.pixel_u8(static_cast<uint32_t>(ox_i), static_cast<uint32_t>(oy_i));
          if (rgb_linf_dist(op, color.background_rgb) > 32u) ++out_fg;
        }
      }

      if (fg_rays < (kRays * 86u) / 100u || rim_in_fg < (kRays * 85u) / 100u ||
          out_tot < 36u || out_fg * 100u > out_tot * 18u) {
        continue;
      }

      // 3-ray circular majority filter heals 1-3px slice separator lines.
      std::array<int, kRays> smooth_col = ray_col;
      for (uint32_t ri = 0u; ri < kRays; ++ri) {
        const int cm = ray_col[(ri + kRays - 1u) % kRays];
        const int cc = ray_col[ri];
        const int cp = ray_col[(ri + 1u) % kRays];
        if (cc < 0 && cm >= 0 && cm == cp) {
          smooth_col[ri] = cm;
        } else if (cm >= 0 && cm == cp && cc != cm) {
          smooth_col[ri] = cm;
        }
      }

      std::array<uint32_t, 12> slice_rays{};
      uint32_t valid_rays = 0u;
      uint32_t transitions = 0u;
      int first_valid = -1, prev_valid = -1;
      for (uint32_t ri = 0u; ri < kRays; ++ri) {
        const int c = smooth_col[ri];
        if (c < 0 || static_cast<NamedColor>(c) == color.background_name) continue;
        ++slice_rays[static_cast<size_t>(c)];
        ++valid_rays;
        if (first_valid < 0) first_valid = c;
        if (prev_valid >= 0 && c != prev_valid) ++transitions;
        prev_valid = c;
      }
      if (first_valid >= 0 && prev_valid >= 0 && first_valid != prev_valid) ++transitions;

      std::vector<std::pair<NamedColor, uint32_t>> slices;
      uint32_t chrom_slices = 0u;
      uint32_t kept_rays = 0u;
      for (size_t ci = 0u; ci < 12u; ++ci) {
        if (slice_rays[ci] >= 4u) {  // >= 5.5% angular wedge
          const auto nc = static_cast<NamedColor>(ci);
          slices.emplace_back(nc, slice_rays[ci]);
          kept_rays += slice_rays[ci];
          if (nc != NamedColor::Black && nc != NamedColor::Gray && nc != NamedColor::White) {
            ++chrom_slices;
          }
        }
      }

      if (slices.size() >= 2u && chrom_slices >= 1u && valid_rays >= (kRays * 75u) / 100u &&
          kept_rays * 100u >= valid_rays * 82u && transitions >= 2u && transitions <= 16u) {
        std::sort(slices.begin(), slices.end(), [](const auto& a, const auto& b) {
          return a.second > b.second;
        });
        out.kind = ChartKind::PieChart;
        out.pie_slices_pct.clear();
        out.series_colors.clear();
        for (size_t si = 0u; si < std::min<size_t>(6u, slices.size()); ++si) {
          const uint8_t pct = static_cast<uint8_t>(std::clamp<uint32_t>(
              static_cast<uint32_t>(std::lround(
                  100.0 * static_cast<double>(slices[si].second) / static_cast<double>(kept_rays))),
              1u, 99u));
          out.pie_slices_pct.emplace_back(slices[si].first, pct);
          if (out.series_colors.size() < 5u) out.series_colors.push_back(slices[si].first);
        }
        out.estimated_series_count = static_cast<uint32_t>(out.pie_slices_pct.size());
        out.recommend_high_res_tier = true;
        out.recommended_vision_tokens =
            (static_cast<uint64_t>(src.width) * src.height >= 262144ull ||
             out.pie_slices_pct.size() >= 4u)
                ? kBiweaveTierUltra
                : kBiweaveTierFine;
        out.chart_content_bbox = geom.foreground_bbox.value_or(PixelRect{0u, 0u, src.width, src.height});
        const uint32_t px0 = (dc.cx_px > dc.r_px * 1.25f)
                                 ? static_cast<uint32_t>(dc.cx_px - dc.r_px * 1.25f)
                                 : 0u;
        const uint32_t py0 = (dc.cy_px > dc.r_px * 1.25f)
                                 ? static_cast<uint32_t>(dc.cy_px - dc.r_px * 1.25f)
                                 : 0u;
        const uint32_t px1 = std::min(src.width, static_cast<uint32_t>(dc.cx_px + dc.r_px * 1.25f));
        const uint32_t py1 = std::min(src.height, static_cast<uint32_t>(dc.cy_px + dc.r_px * 1.25f));
        out.plot_axes_bbox = PixelRect{px0, py0, std::max(px0 + 1u, px1), std::max(py0 + 1u, py1)};
        return out;
      }
    }
  }

  if (is_geometric_primitive(geom.layout_class)) {
    return out;
  }

  uint32_t best_x_gy = 0u;
  uint32_t best_x_span = 0u;
  uint32_t x_span_x0 = 0u, x_span_x1 = 0u;
  const uint32_t gy_lo = (gh * 45u) / 100u;
  const uint32_t gy_hi = std::min<uint32_t>(gh - 2u, (gh * 96u) / 100u);
  for (uint32_t gy = gy_lo; gy <= gy_hi; ++gy) {
    uint32_t cur_len = 0u, cur_x0 = 0u;
    uint32_t row_best = 0u, rb_x0 = 0u, rb_x1 = 0u;
    uint32_t gap_tol = 0u;
    for (uint32_t gx = 0u; gx < gw; ++gx) {
      if (mask_at(gx, gy) != 0u) {
        if (cur_len == 0u) cur_x0 = gx;
        ++cur_len;
        gap_tol = 0u;
        if (cur_len > row_best) {
          row_best = cur_len;
          rb_x0 = cur_x0;
          rb_x1 = gx + 1u;
        }
      } else if (cur_len > 0u && gap_tol < 1u && gx + 1u < gw && mask_at(gx + 1u, gy) != 0u) {
        ++cur_len;
        ++gap_tol;
      } else {
        cur_len = 0u;
        gap_tol = 0u;
      }
    }
    if (row_best >= (gw * 42u) / 100u) {
      uint32_t below_fg = 0u;
      uint32_t below_probes = 0u;
      const uint32_t py_end = std::min<uint32_t>(gh, gy + 5u);
      for (uint32_t py = gy + 2u; py < py_end; ++py) {
        for (uint32_t gx = rb_x0; gx < rb_x1; ++gx) below_fg += mask_at(gx, py);
        below_probes += (rb_x1 - rb_x0);
      }
      // Reject the bottom edge of a thick horizontal bar (where 3..5 rows above gy are >85% solid bar!).
      uint32_t above_fg = 0u, above_probes = 0u;
      const uint32_t ay_lo = (gy >= 5u) ? (gy - 5u) : 0u;
      const uint32_t ay_hi = (gy >= 3u) ? (gy - 2u) : 0u;
      for (uint32_t py = ay_lo; py < ay_hi; ++py) {
        for (uint32_t gx = rb_x0; gx < rb_x1; ++gx) above_fg += mask_at(gx, py);
        above_probes += (rb_x1 - rb_x0);
      }
      const bool not_thick_hbar = (above_probes == 0u || above_fg * 100u < above_probes * 84u);
      if (not_thick_hbar && below_probes > 0u && below_fg * 100u < below_probes * 35u) {
        if (row_best >= best_x_span) {
          best_x_span = row_best;
          best_x_gy = gy;
          x_span_x0 = rb_x0;
          x_span_x1 = rb_x1;
        }
      }
    }
  }

  uint32_t best_y_gx = 0u;
  uint32_t best_y_span = 0u;
  uint32_t y_span_y0 = 0u, y_span_y1 = 0u;
  const uint32_t gx_lo = 2u;
  const uint32_t gx_hi = std::min<uint32_t>(gw - 2u, (gw * 40u) / 100u);
  for (uint32_t gx = gx_lo; gx <= gx_hi; ++gx) {
    uint32_t cur_len = 0u, cur_y0 = 0u;
    uint32_t col_best = 0u, cb_y0 = 0u, cb_y1 = 0u;
    uint32_t gap_tol = 0u;
    for (uint32_t gy = 0u; gy < gh; ++gy) {
      if (mask_at(gx, gy) != 0u) {
        if (cur_len == 0u) cur_y0 = gy;
        ++cur_len;
        gap_tol = 0u;
        if (cur_len > col_best) {
          col_best = cur_len;
          cb_y0 = cur_y0;
          cb_y1 = gy + 1u;
        }
      } else if (cur_len > 0u && gap_tol < 1u && gy + 1u < gh && mask_at(gx, gy + 1u) != 0u) {
        ++cur_len;
        ++gap_tol;
      } else {
        cur_len = 0u;
        gap_tol = 0u;
      }
    }
    if (col_best >= (gh * 38u) / 100u) {
      uint32_t left_fg = 0u;
      uint32_t left_probes = 0u;
      const uint32_t px_start = (gx >= 4u) ? (gx - 4u) : 0u;
      const uint32_t px_end = (gx >= 1u) ? (gx - 1u) : 0u;
      for (uint32_t px = px_start; px < px_end; ++px) {
        for (uint32_t gy = cb_y0; gy < cb_y1; ++gy) left_fg += mask_at(px, gy);
        left_probes += (cb_y1 - cb_y0);
      }
      // Reject the left edge of a thick vertical bar (where 3..5 cols right of gx are >85% solid bar!).
      uint32_t right_fg = 0u, right_probes = 0u;
      const uint32_t rx_lo = std::min<uint32_t>(gw, gx + 3u);
      const uint32_t rx_hi = std::min<uint32_t>(gw, gx + 6u);
      for (uint32_t px = rx_lo; px < rx_hi; ++px) {
        for (uint32_t gy = cb_y0; gy < cb_y1; ++gy) right_fg += mask_at(px, gy);
        right_probes += (cb_y1 - cb_y0);
      }
      const bool not_thick_vbar = (right_probes == 0u || right_fg * 100u < right_probes * 84u);
      if (not_thick_vbar && left_probes > 0u && left_fg * 100u < left_probes * 35u) {
        if (col_best > best_y_span) {
          best_y_span = col_best;
          best_y_gx = gx;
          y_span_y0 = cb_y0;
          y_span_y1 = cb_y1;
        }
      }
    }
  }

  out.has_x_axis = (best_x_span >= (gw * 42u) / 100u);
  out.has_y_axis = (best_y_span >= (gh * 38u) / 100u);

  const uint32_t plot_x0 = out.has_y_axis ? std::min<uint32_t>(gw - 2u, best_y_gx + 2u)
                                          : (out.has_x_axis ? x_span_x0 : (gw * 6u) / 100u);
  const uint32_t raw_x1 = out.has_x_axis ? std::max<uint32_t>(plot_x0 + 4u, x_span_x1)
                                         : (gw * 95u) / 100u;
  const uint32_t plot_x1 = std::min<uint32_t>(gw, raw_x1);
  const uint32_t plot_y0 = out.has_y_axis ? std::min<uint32_t>(gh - 1u, y_span_y0)
                                          : (gh * 6u) / 100u;
  const uint32_t raw_y1 = out.has_x_axis ? (best_x_gy > 2u ? best_x_gy - 1u : best_x_gy)
                                         : (out.has_y_axis ? y_span_y1 : (gh * 92u) / 100u);
  const uint32_t plot_y1 = std::min<uint32_t>(gh, raw_y1);
  if (plot_x1 <= plot_x0 + 6u || plot_y1 <= plot_y0 + 6u) {
    return out;
  }

  out.axis_origin_norm_x = static_cast<float>(out.has_y_axis ? best_y_gx : plot_x0) /
                           static_cast<float>(std::max<uint32_t>(1u, gw));
  out.axis_origin_norm_y = static_cast<float>(out.has_x_axis ? best_x_gy : plot_y1) /
                           static_cast<float>(std::max<uint32_t>(1u, gh));

  if (out.has_x_axis && best_x_gy + 2u < gh) {
    const uint32_t ty = std::min<uint32_t>(gh - 1u, best_x_gy + 2u);
    uint32_t run = 0u, ticks = 0u;
    const uint32_t max_tick_w = std::max<uint32_t>(3u, gw / 24u);
    for (uint32_t gx = plot_x0; gx < plot_x1; ++gx) {
      if (mask_at(gx, ty) != 0u) {
        ++run;
      } else if (run > 0u) {
        if (run <= max_tick_w) ++ticks;
        run = 0u;
      }
    }
    if (run > 0u && run <= max_tick_w) ++ticks;
    out.x_tick_count = ticks;
  }
  if (out.has_y_axis && best_y_gx >= 2u) {
    const uint32_t tx = best_y_gx - 2u;
    uint32_t run = 0u, ticks = 0u;
    const uint32_t max_tick_h = std::max<uint32_t>(3u, gh / 24u);
    for (uint32_t gy = plot_y0; gy < plot_y1; ++gy) {
      if (mask_at(tx, gy) != 0u) {
        ++run;
      } else if (run > 0u) {
        if (run <= max_tick_h) ++ticks;
        run = 0u;
      }
    }
    if (run > 0u && run <= max_tick_h) ++ticks;
    out.y_tick_count = ticks;
  }

  const uint32_t plot_w = plot_x1 - plot_x0;
  const uint32_t plot_h = plot_y1 - plot_y0;
  for (uint32_t gy = plot_y0 + 2u; gy + 2u < plot_y1; ++gy) {
    uint32_t fg = 0u, transitions = 0u;
    uint8_t prev = 0u;
    for (uint32_t gx = plot_x0; gx < plot_x1; ++gx) {
      const uint8_t m = mask_at(gx, gy);
      fg += m;
      if (m != prev) ++transitions;
      prev = m;
    }
    if (transitions >= 8u && fg * 100u >= plot_w * 20u && fg * 100u <= plot_w * 75u) {
      ++out.gridline_rows;
    }
  }
  for (uint32_t gx = plot_x0 + 2u; gx + 2u < plot_x1; ++gx) {
    uint32_t fg = 0u, transitions = 0u;
    uint8_t prev = 0u;
    for (uint32_t gy = plot_y0; gy < plot_y1; ++gy) {
      const uint8_t m = mask_at(gx, gy);
      fg += m;
      if (m != prev) ++transitions;
      prev = m;
    }
    if (transitions >= 8u && fg * 100u >= plot_h * 20u && fg * 100u <= plot_h * 75u) {
      ++out.gridline_cols;
    }
  }

  std::array<uint32_t, 12> chrom_counts{};
  uint32_t chrom_total = 0u;
  uint32_t plot_fg_total = 0u;
  for (uint32_t gy = plot_y0; gy < plot_y1; ++gy) {
    const uint32_t sy = std::min(src.height - 1u, gy * grid.stride_y);
    for (uint32_t gx = plot_x0; gx < plot_x1; ++gx) {
      if (mask_at(gx, gy) == 0u) continue;
      ++plot_fg_total;
      const uint32_t sx = std::min(src.width - 1u, gx * grid.stride_x);
      const auto p = src.pixel_u8(sx, sy);
      if (rgb_linf_dist(p, color.background_rgb) < 36u) continue;
      const NamedColor nc = classify_rgb_fast(p);
      if (nc != NamedColor::Black && nc != NamedColor::Gray &&
          nc != NamedColor::White && nc != color.background_name) {
        ++chrom_counts[static_cast<size_t>(nc)];
        ++chrom_total;
      }
    }
  }
  std::array<size_t, 9> c_ord{0, 1, 2, 3, 4, 5, 6, 7, 8};
  std::sort(c_ord.begin(), c_ord.end(), [&](size_t a, size_t b) {
    return chrom_counts[a] > chrom_counts[b];
  });
  for (size_t idx : c_ord) {
    const uint32_t cnt = chrom_counts[idx];
    if (cnt < 10u || (chrom_total > 0u && cnt * 100u < chrom_total * 5u)) break;
    out.series_colors.push_back(static_cast<NamedColor>(idx));
    if (out.series_colors.size() >= 5u) break;
  }

  // If spatial detected a pure monochrome table grid (zero chromatic series colors), preserve table=RxC!
  if (spatial.has_table_grid && out.series_colors.empty()) {
    return out;
  }

  struct BarSpan {
    uint32_t pos0 = 0u;
    uint32_t pos1 = 0u;
    uint32_t base = 0u;
    uint32_t tip = 0u;
    uint32_t length = 0u;
    bool multi_color = false;
  };

  auto extract_vertical_bars = [&]() -> std::vector<BarSpan> {
    const uint32_t min_bar_h = std::max<uint32_t>(4u, (plot_h * 11u) / 100u);
    const uint32_t base_band = std::max<uint32_t>(3u, plot_h / 10u);
    struct ColRun {
      bool valid = false;
      uint32_t y0 = 0u;
      uint32_t y1 = 0u;
    };
    std::vector<ColRun> col_runs(plot_w);
    for (uint32_t i = 0u; i < plot_w; ++i) {
      const uint32_t gx = plot_x0 + i;
      // Longest contiguous vertical run (gap <= 1) automatically isolates the solid bar body from
      // thin horizontal gridlines floating above the bar!
      uint32_t best_len = 0u, best_y0 = 0u, best_y1 = 0u;
      uint32_t cur_y0 = 0u, cur_y1 = 0u, cur_fg = 0u, gap = 0u;
      for (uint32_t gy = plot_y0; gy < plot_y1; ++gy) {
        if (mask_at(gx, gy) != 0u) {
          if (cur_fg == 0u) cur_y0 = gy;
          cur_y1 = gy;
          ++cur_fg;
          gap = 0u;
          const uint32_t span = (cur_y1 - cur_y0) + 1u;
          if (span >= best_len && cur_fg * 100u >= span * 74u) {
            best_len = span;
            best_y0 = cur_y0;
            best_y1 = cur_y1;
          }
        } else if (cur_fg > 0u && gap < 1u) {
          ++gap;
        } else {
          cur_fg = 0u;
          gap = 0u;
        }
      }
      if (best_len >= min_bar_h) {
        if (!out.has_x_axis || (best_y1 + base_band >= plot_y1 - 1u)) {
          col_runs[i] = ColRun{true, best_y0, best_y1};
        }
      }
    }

    std::vector<BarSpan> raw_bars;
    const uint32_t min_w = 2u;
    const uint32_t max_w = std::max<uint32_t>(4u, (plot_w * 28u) / 100u);
    uint32_t i = 0u;
    while (i < plot_w) {
      if (!col_runs[i].valid) {
        ++i;
        continue;
      }
      uint32_t j = i + 1u;
      while (j < plot_w && col_runs[j].valid &&
             std::abs(static_cast<int>(col_runs[j].y1) - static_cast<int>(col_runs[i].y1)) <= 3 &&
             std::abs(static_cast<int>(col_runs[j].y0) - static_cast<int>(col_runs[i].y0)) <= 3) {
        ++j;
      }
      const uint32_t w = j - i;
      if (w >= min_w && w <= max_w) {
        std::vector<uint32_t> y0s, y1s;
        y0s.reserve(w);
        y1s.reserve(w);
        for (uint32_t k = i; k < j; ++k) {
          y0s.push_back(col_runs[k].y0);
          y1s.push_back(col_runs[k].y1);
        }
        std::sort(y0s.begin(), y0s.end());
        std::sort(y1s.begin(), y1s.end());
        const uint32_t top_med = y0s[w / 2u];
        const uint32_t bot_med = y1s[w / 2u];
        if (bot_med > top_med) {
          const uint32_t mid_gx = plot_x0 + i + w / 2u;
          const uint32_t sx = std::min(src.width - 1u, mid_gx * grid.stride_x);
          uint32_t c_mask = 0u;
          std::array<uint32_t, 12> bar_ch{};
          for (uint32_t gy = top_med; gy <= bot_med; ++gy) {
            const uint32_t sy = std::min(src.height - 1u, gy * grid.stride_y);
            const auto px = src.pixel_u8(sx, sy);
            if (rgb_linf_dist(px, color.background_rgb) < 36u) continue;
            const auto nc = classify_rgb_fast(px);
            if (nc != NamedColor::Black && nc != NamedColor::Gray && nc != NamedColor::White) {
              ++bar_ch[static_cast<size_t>(nc)];
            }
          }
          for (size_t ci = 0u; ci < 12u; ++ci) {
            if (bar_ch[ci] >= 3u) c_mask |= (1u << ci);
          }
          uint32_t n_cols = 0u;
          for (size_t ci = 0u; ci < 12u; ++ci) {
            if ((c_mask & (1u << ci)) != 0u) ++n_cols;
          }
          raw_bars.push_back(BarSpan{
              plot_x0 + i, plot_x0 + j, bot_med, top_med, (bot_med - top_med) + 1u, n_cols >= 2u});
        }
      }
      i = j;
    }

    if (raw_bars.empty()) return {};
    if (out.has_x_axis) return raw_bars;
    if (out.gridline_rows == 0u && geom.object_count < 3u) return {};

    // Reject multi-object canvases dominated by non-rectangular primitives (circles/diamonds/triangles).
    uint32_t non_rect_prims = 0u;
    for (const auto& obj : spatial.objects) {
      if (obj.shape == ShapeLayoutClass::Circle ||
          obj.shape == ShapeLayoutClass::Diamond ||
          obj.shape == ShapeLayoutClass::Triangle) {
        ++non_rect_prims;
      }
    }
    if (out.gridline_rows == 0u && non_rect_prims >= 2u) return {};

    const uint32_t base_tol = std::max<uint32_t>(3u, gh / 28u);
    std::vector<BarSpan> best_cluster;
    for (const auto& anchor : raw_bars) {
      if (anchor.base < (gh * 38u) / 100u) continue;
      std::vector<BarSpan> cl;
      uint32_t min_bw = UINT32_MAX, max_bw = 0u;
      uint32_t min_len = UINT32_MAX, max_len = 0u;
      for (const auto& b : raw_bars) {
        if (std::abs(static_cast<int>(b.base) - static_cast<int>(anchor.base)) <=
            static_cast<int>(base_tol)) {
          cl.push_back(b);
          const uint32_t bw = b.pos1 - b.pos0;
          min_bw = std::min(min_bw, bw);
          max_bw = std::max(max_bw, bw);
          min_len = std::min(min_len, b.length);
          max_len = std::max(max_len, b.length);
        }
      }
      const uint32_t min_var = std::max<uint32_t>(3u, max_len / 8u);
      const bool slender_bars =
          (max_len * grid.stride_y >= max_bw * grid.stride_x) && (max_bw * 100u <= plot_w * 28u);
      if (cl.size() > best_cluster.size() && max_bw <= min_bw * 2u + 3u &&
          slender_bars && (out.gridline_rows >= 2u || max_len >= min_len + min_var)) {
        best_cluster = std::move(cl);
      }
    }
    return best_cluster;
  };

  auto extract_horizontal_bars = [&]() -> std::vector<BarSpan> {
    const uint32_t min_bar_w = std::max<uint32_t>(4u, (plot_w * 12u) / 100u);
    const uint32_t base_band = std::max<uint32_t>(3u, plot_w / 10u);
    struct RowRun {
      bool valid = false;
      uint32_t x0 = 0u;
      uint32_t x1 = 0u;
    };
    std::vector<RowRun> row_runs(plot_h);
    for (uint32_t i = 0u; i < plot_h; ++i) {
      const uint32_t gy = plot_y0 + i;
      uint32_t best_len = 0u, best_x0 = 0u, best_x1 = 0u;
      uint32_t cur_x0 = 0u, cur_x1 = 0u, cur_fg = 0u, gap = 0u;
      for (uint32_t gx = plot_x0; gx < plot_x1; ++gx) {
        if (mask_at(gx, gy) != 0u) {
          if (cur_fg == 0u) cur_x0 = gx;
          cur_x1 = gx;
          ++cur_fg;
          gap = 0u;
          const uint32_t span = (cur_x1 - cur_x0) + 1u;
          if (span > best_len && cur_fg * 100u >= span * 80u) {
            best_len = span;
            best_x0 = cur_x0;
            best_x1 = cur_x1;
          }
        } else if (cur_fg > 0u && gap < 1u) {
          ++gap;
        } else {
          cur_fg = 0u;
          gap = 0u;
        }
      }
      if (best_len >= min_bar_w) {
        if (!out.has_y_axis || (best_x0 <= plot_x0 + base_band)) {
          row_runs[i] = RowRun{true, best_x0, best_x1};
        }
      }
    }

    std::vector<BarSpan> raw_bars;
    const uint32_t min_h = out.has_y_axis ? 2u : 3u;
    const uint32_t max_h = std::max<uint32_t>(4u, (plot_h * 26u) / 100u);
    uint32_t i = 0u;
    while (i < plot_h) {
      if (!row_runs[i].valid) {
        ++i;
        continue;
      }
      uint32_t j = i + 1u;
      while (j < plot_h && row_runs[j].valid &&
             std::abs(static_cast<int>(row_runs[j].x0) - static_cast<int>(row_runs[i].x0)) <= 3 &&
             std::abs(static_cast<int>(row_runs[j].x1) - static_cast<int>(row_runs[i].x1)) <= 3) {
        ++j;
      }
      const uint32_t h = j - i;
      if (h >= min_h && h <= max_h) {
        std::vector<uint32_t> x0s, x1s;
        x0s.reserve(h);
        x1s.reserve(h);
        for (uint32_t k = i; k < j; ++k) {
          x0s.push_back(row_runs[k].x0);
          x1s.push_back(row_runs[k].x1);
        }
        std::sort(x0s.begin(), x0s.end());
        std::sort(x1s.begin(), x1s.end());
        const uint32_t left_med = x0s[h / 2u];
        const uint32_t right_med = x1s[h / 2u];
        if (right_med > left_med) {
          const uint32_t mid_gy = plot_y0 + i + h / 2u;
          const uint32_t sy = std::min(src.height - 1u, mid_gy * grid.stride_y);
          uint32_t c_mask = 0u;
          std::array<uint32_t, 12> bar_ch{};
          for (uint32_t gx = left_med; gx <= right_med; ++gx) {
            const uint32_t sx = std::min(src.width - 1u, gx * grid.stride_x);
            const auto px = src.pixel_u8(sx, sy);
            if (rgb_linf_dist(px, color.background_rgb) < 36u) continue;
            const auto nc = classify_rgb_fast(px);
            if (nc != NamedColor::Black && nc != NamedColor::Gray && nc != NamedColor::White) {
              ++bar_ch[static_cast<size_t>(nc)];
            }
          }
          for (size_t ci = 0u; ci < 12u; ++ci) {
            if (bar_ch[ci] >= 3u) c_mask |= (1u << ci);
          }
          uint32_t n_cols = 0u;
          for (size_t ci = 0u; ci < 12u; ++ci) {
            if ((c_mask & (1u << ci)) != 0u) ++n_cols;
          }
          raw_bars.push_back(BarSpan{
              plot_y0 + i, plot_y0 + j, left_med, right_med, (right_med - left_med) + 1u, n_cols >= 2u});
        }
      }
      i = j;
    }

    if (raw_bars.empty()) return {};
    if (out.has_y_axis) return raw_bars;
    if (out.gridline_cols == 0u && geom.object_count < 3u) return {};

    if (out.series_colors.empty()) return {};
    const uint32_t base_tol = std::max<uint32_t>(3u, gw / 28u);
    std::vector<BarSpan> best_cluster;
    for (const auto& anchor : raw_bars) {
      if (anchor.base > (gw * 45u) / 100u) continue;
      std::vector<BarSpan> cl;
      uint32_t min_bh = UINT32_MAX, max_bh = 0u;
      uint32_t min_len = UINT32_MAX, max_len = 0u;
      for (const auto& b : raw_bars) {
        if (std::abs(static_cast<int>(b.base) - static_cast<int>(anchor.base)) <=
            static_cast<int>(base_tol)) {
          cl.push_back(b);
          const uint32_t bh = b.pos1 - b.pos0;
          min_bh = std::min(min_bh, bh);
          max_bh = std::max(max_bh, bh);
          min_len = std::min(min_len, b.length);
          max_len = std::max(max_len, b.length);
        }
      }
      const uint32_t min_var = std::max<uint32_t>(3u, max_len / 8u);
      const bool slender_bars =
          (max_len * grid.stride_x >= max_bh * grid.stride_y) && (max_bh * 100u <= plot_h * 26u);
      if (cl.size() > best_cluster.size() && max_bh <= min_bh * 2u + 3u &&
          slender_bars && (out.gridline_cols >= 2u || max_len >= min_len + min_var)) {
        best_cluster = std::move(cl);
      }
    }
    return best_cluster;
  };

  const auto v_bar_spans = extract_vertical_bars();
  const auto h_bar_spans = extract_horizontal_bars();
  const uint32_t v_bars = static_cast<uint32_t>(v_bar_spans.size());
  const uint32_t h_bars = static_cast<uint32_t>(h_bar_spans.size());
  const bool has_xy_axes = (out.has_x_axis && out.has_y_axis);
  const bool has_axis_or_grid = (out.has_x_axis || out.has_y_axis || out.gridline_rows >= 2u || out.gridline_cols >= 2u);

  auto populate_bar_profile = [&](const std::vector<BarSpan>& spans) {
    uint32_t max_len = 1u;
    uint32_t min_len = UINT32_MAX;
    size_t max_idx = 0u, min_idx = 0u;
    bool stacked = false;
    for (size_t bi = 0u; bi < spans.size(); ++bi) {
      if (spans[bi].length > max_len) {
        max_len = spans[bi].length;
        max_idx = bi;
      }
      if (spans[bi].length < min_len) {
        min_len = spans[bi].length;
        min_idx = bi;
      }
      if (spans[bi].multi_color) stacked = true;
    }
    out.max_bar_1based = static_cast<uint32_t>(max_idx + 1u);
    out.min_bar_1based = static_cast<uint32_t>(min_idx + 1u);
    out.is_stacked_or_grouped = stacked;
    const size_t n_emit = std::min<size_t>(12u, spans.size());
    out.bar_lengths_pct.reserve(n_emit);
    for (size_t bi = 0u; bi < n_emit; ++bi) {
      const uint8_t pct = static_cast<uint8_t>(std::clamp<uint32_t>(
          static_cast<uint32_t>(std::lround(
              100.0 * static_cast<double>(spans[bi].length) / static_cast<double>(max_len))),
          1u, 100u));
      out.bar_lengths_pct.push_back(pct);
    }
  };

  if (v_bars >= 3u || ((has_xy_axes || (has_axis_or_grid && !out.series_colors.empty() &&
                                        geom.layout_class != ShapeLayoutClass::SingleGlyph)) &&
                       v_bars >= 2u)) {
    out.kind = ChartKind::BarChart;
    out.bars_vertical = true;
    out.estimated_bar_count = v_bars;
    populate_bar_profile(v_bar_spans);
  } else if (h_bars >= 3u || ((has_xy_axes || (has_axis_or_grid && !out.series_colors.empty() &&
                                               geom.layout_class != ShapeLayoutClass::SingleGlyph)) &&
                              h_bars >= 2u)) {
    out.kind = ChartKind::BarChart;
    out.bars_vertical = false;
    out.estimated_bar_count = h_bars;
    populate_bar_profile(h_bar_spans);
  } else if ((has_xy_axes || (has_axis_or_grid && !out.series_colors.empty() &&
                              geom.layout_class != ShapeLayoutClass::SingleGlyph)) &&
             plot_fg_total >= 12u) {
    uint32_t small_markers = 0u;
    uint32_t thin_curve_cols = 0u;
    const uint32_t max_dot_area = std::max<uint32_t>(12u, (plot_w * plot_h) / 180u);
    for (const auto& c : grid.components) {
      if (c.x0 >= plot_x0 && c.x1 <= plot_x1 && c.y0 >= plot_y0 && c.y1 <= plot_y1) {
        const uint32_t cw = std::max<uint32_t>(1u, c.x1 - c.x0);
        const uint32_t ch = std::max<uint32_t>(1u, c.y1 - c.y0);
        if (c.area >= 1u && c.area <= max_dot_area && cw <= 8u && ch <= 8u) {
          ++small_markers;
        }
      }
    }
    const bool use_chrom_curve = (chrom_total >= 18u);
    std::array<double, 4> q_sum{0.0, 0.0, 0.0, 0.0};
    std::array<uint32_t, 4> q_cnt{0u, 0u, 0u, 0u};
    for (uint32_t gx = plot_x0; gx < plot_x1; ++gx) {
      uint32_t col_fg = 0u;
      const size_t qi = std::min<size_t>(3u, ((gx - plot_x0) * 4u) / std::max<uint32_t>(1u, plot_w));
      for (uint32_t gy = plot_y0; gy < plot_y1; ++gy) {
        if (mask_at(gx, gy) == 0u) continue;
        if (use_chrom_curve) {
          const uint32_t sx = std::min(src.width - 1u, gx * grid.stride_x);
          const uint32_t sy = std::min(src.height - 1u, gy * grid.stride_y);
          const auto p = src.pixel_u8(sx, sy);
          if (rgb_linf_dist(p, color.background_rgb) < 36u) continue;
          const auto nc = classify_rgb_fast(p);
          if (nc == NamedColor::Black || nc == NamedColor::Gray ||
              nc == NamedColor::White || nc == color.background_name) {
            continue;
          }
        }
        ++col_fg;
        const double elev = 100.0 * static_cast<double>(plot_y1 - 1u - gy) /
                            static_cast<double>(std::max<uint32_t>(1u, plot_h - 1u));
        q_sum[qi] += elev;
        ++q_cnt[qi];
      }
      if (col_fg >= 1u && col_fg <= std::max<uint32_t>(6u, plot_h / 10u)) {
        ++thin_curve_cols;
      }
    }
    if (small_markers >= 6u && thin_curve_cols * 100u < plot_w * 55u) {
      out.kind = ChartKind::ScatterPlot;
    } else if (thin_curve_cols * 100u >= plot_w * 32u) {
      out.kind = ChartKind::LinePlot;
      if (q_cnt[0] > 0u && q_cnt[1] > 0u && q_cnt[2] > 0u && q_cnt[3] > 0u) {
        std::array<int, 4> qv{};
        for (size_t qi = 0u; qi < 4u; ++qi) {
          qv[qi] = std::clamp(static_cast<int>(std::lround(q_sum[qi] / static_cast<double>(q_cnt[qi]))), 0, 100);
          out.line_quartile_heights_pct[qi] = static_cast<uint8_t>(qv[qi]);
        }
        const int q_min = std::min(std::min(qv[0], qv[1]), std::min(qv[2], qv[3]));
        const int q_max = std::max(std::max(qv[0], qv[1]), std::max(qv[2], qv[3]));
        const int mid_max = std::max(qv[1], qv[2]);
        const int mid_min = std::min(qv[1], qv[2]);
        const int end_max = std::max(qv[0], qv[3]);
        const int end_min = std::min(qv[0], qv[3]);
        if (q_max - q_min <= 8) {
          out.primary_trend = LineTrend::Flat;
        } else if (qv[3] >= qv[0] + 10 && qv[1] >= qv[0] - 5 && qv[2] >= qv[1] - 5 && qv[3] >= qv[2] - 5) {
          out.primary_trend = LineTrend::Rising;
        } else if (qv[0] >= qv[3] + 10 && qv[1] <= qv[0] + 5 && qv[2] <= qv[1] + 5 && qv[3] <= qv[2] + 5) {
          out.primary_trend = LineTrend::Falling;
        } else if (mid_max >= end_max + 10) {
          out.primary_trend = LineTrend::Peaked;
        } else if (mid_min + 10 <= end_min) {
          out.primary_trend = LineTrend::Valley;
        } else {
          out.primary_trend = LineTrend::Mixed;
        }
      }
    }
  } else if (!has_xy_axes &&
             !spatial.has_table_grid &&
             geom.layout_class != ShapeLayoutClass::TextDocument &&
             geom.layout_class != ShapeLayoutClass::SingleGlyph &&
             text_budget.est_text_line_count <= 8u) {
    uint32_t box_nodes = 0u;
    uint32_t non_box_prims = 0u;
    uint32_t zone_mask = 0u;
    for (size_t ci = 0u; ci < grid.components.size(); ++ci) {
      const auto& c = grid.components[ci];
      const uint32_t cw = (c.x1 > c.x0) ? (c.x1 - c.x0) : 0u;
      const uint32_t ch = (c.y1 > c.y0) ? (c.y1 - c.y0) : 0u;
      if (cw >= std::max<uint32_t>(6u, gw / 14u) && cw <= (gw * 75u) / 100u &&
          ch >= std::max<uint32_t>(5u, gh / 16u) && ch <= (gh * 65u) / 100u &&
          c.area >= 12u) {
        const auto cm = analyze_component_geometry(grid, static_cast<uint32_t>(ci + 1u), c);
        if (cm.shape == ShapeLayoutClass::Circle ||
            cm.shape == ShapeLayoutClass::Triangle ||
            cm.shape == ShapeLayoutClass::Diamond) {
          ++non_box_prims;
          continue;
        }
        ++box_nodes;
        const float cx = (static_cast<float>(c.x0 + c.x1) * 0.5f) / static_cast<float>(gw);
        const float cy = (static_cast<float>(c.y0 + c.y1) * 0.5f) / static_cast<float>(gh);
        zone_mask |= (1u << static_cast<uint32_t>(zone_from_norm_xy(cx, cy)));
      }
    }
    uint32_t distinct_zones = 0u;
    for (uint32_t z = 0u; z < 9u; ++z) {
      if ((zone_mask & (1u << z)) != 0u) ++distinct_zones;
    }
    if (box_nodes >= 3u && distinct_zones >= 2u && non_box_prims == 0u) {
      out.kind = ChartKind::DiagramFlow;
    }
  }

  if (out.kind != ChartKind::None) {
    out.estimated_series_count = std::max<uint32_t>(1u, static_cast<uint32_t>(out.series_colors.size()));
    out.recommend_high_res_tier = true;
    const bool dense_or_hires_chart =
        (static_cast<uint64_t>(src.width) * src.height >= 262144ull) ||
        (text_budget.est_glyph_height_px > 0.0f && text_budget.est_glyph_height_px < 24.0f) ||
        (out.estimated_bar_count >= 5u) ||
        (out.estimated_series_count >= 3u) ||
        (out.x_tick_count >= 4u) ||
        (out.y_tick_count >= 4u) ||
        (text_budget.est_text_line_count >= 3u);
    out.recommended_vision_tokens = dense_or_hires_chart ? kBiweaveTierUltra : kBiweaveTierFine;
    out.chart_content_bbox = geom.foreground_bbox.value_or(PixelRect{0u, 0u, src.width, src.height});

    const uint32_t pad_left_px = std::max<uint32_t>(24u, (src.width * 12u) / 100u);
    const uint32_t pad_bot_px = std::max<uint32_t>(24u, (src.height * 14u) / 100u);
    const uint32_t pad_top_px = std::max<uint32_t>(12u, (src.height * 6u) / 100u);
    const uint32_t pad_rt_px = std::max<uint32_t>(12u, (src.width * 6u) / 100u);
    const uint32_t px0_raw = plot_x0 * grid.stride_x;
    const uint32_t py0_raw = plot_y0 * grid.stride_y;
    const uint32_t px1_raw = std::min(src.width, plot_x1 * grid.stride_x);
    const uint32_t py1_raw = std::min(src.height, plot_y1 * grid.stride_y);
    out.plot_axes_bbox = PixelRect{
        (px0_raw > pad_left_px) ? (px0_raw - pad_left_px) : 0u,
        (py0_raw > pad_top_px) ? (py0_raw - pad_top_px) : 0u,
        std::min(src.width, px1_raw + pad_rt_px),
        std::min(src.height, py1_raw + pad_bot_px),
    };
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
    out.spatial = detail::analyze_spatial_layout_impl(src, out.color.background_rgb, fg_grid, out.geometry);
    auto [tiling_plan, ocr_qual] = detail::analyze_tiling_and_ocr_quality_impl(
        src, out.color.background_rgb, out.color, fg_grid, out.geometry, out.text_budget, out.spatial);
    out.tiling = std::move(tiling_plan);
    out.ocr_quality = ocr_qual;
    out.chart = detail::analyze_chart_structure_impl(
        src, out.color, fg_grid, out.geometry, out.text_budget, out.spatial);
    if (out.chart.kind == ChartKind::PieChart && is_geometric_primitive(out.geometry.layout_class)) {
      out.geometry.layout_class = ShapeLayoutClass::MultiObject;
    }
    if (out.chart.kind != ChartKind::None && out.text_budget.roi_plan.has_value() &&
        out.text_budget.roi_plan->area_ratio >= 0.30f) {
      out.text_budget.roi_plan->recommend_crop = false;
    }
    if (out.chart.recommend_high_res_tier &&
        out.text_budget.recommended_vision_max_tokens < out.chart.recommended_vision_tokens) {
      out.text_budget.recommended_vision_max_tokens = out.chart.recommended_vision_tokens;
      out.text_budget.escalation_reasons.push_back(EscalationReason::ChartOrDiagramAxes);
      out.text_budget.grid_at_recommended_cap = compute_biweave_grid(
          src.width, src.height, out.text_budget.recommended_vision_max_tokens);
    }

    out.luma_p01 = out.text_budget.luma_p01;
    out.luma_p05 = out.text_budget.luma_p05;
    out.luma_p50 = out.text_budget.luma_p50;
    out.luma_p95 = out.text_budget.luma_p95;
    out.luma_p99 = out.text_budget.luma_p99;
    out.laplacian_sharpness = out.text_budget.laplacian_sharpness;
    out.low_contrast_warning = out.text_budget.low_contrast_warning;
    classify_natural_photo_physics(src, out);
    return out;
  }

  // Pure-physics Photo vs Graphic/Chart/Document gate (zero domain keywords).
  // Separates flat-palette primitives, charts, tables, and clean UI/text from
  // continuous-tone natural photographs so noisy fg_color/shape guesses never
  // cause synthetic overconfidence on real-world photos.
  template <typename PixelSrc>
  static void classify_natural_photo_physics(const PixelSrc& src, VisualItemFacts& out) noexcept {
    const uint32_t W = src.width;
    const uint32_t H = src.height;
    if (W == 0u || H == 0u) return;

    std::array<uint32_t, 64> hist{};
    const uint32_t sx = std::max<uint32_t>(1u, W / 96u);
    const uint32_t sy = std::max<uint32_t>(1u, H / 96u);
    uint32_t total = 0u;
    for (uint32_t y = 0u; y < H; y += sy) {
      for (uint32_t x = 0u; x < W; x += sx) {
        const auto px = src.pixel_u8(x, y);
        const uint32_t rb = static_cast<uint32_t>(px[0] >> 6u);
        const uint32_t gb = static_cast<uint32_t>(px[1] >> 6u);
        const uint32_t bb = static_cast<uint32_t>(px[2] >> 6u);
        ++hist[(rb << 4u) | (gb << 2u) | bb];
        ++total;
      }
    }

    double entropy = 0.0;
    std::array<uint32_t, 64> sorted_h = hist;
    if (total > 0u) {
      const double inv_tot = 1.0 / static_cast<double>(total);
      for (uint32_t c : hist) {
        if (c == 0u) continue;
        const double p = static_cast<double>(c) * inv_tot;
        entropy -= p * std::log2(p);
      }
      std::sort(sorted_h.begin(), sorted_h.end(), std::greater<uint32_t>());
      const uint32_t top3 = sorted_h[0] + sorted_h[1] + sorted_h[2];
      out.top3_color_bin_share = static_cast<float>(static_cast<double>(top3) * inv_tot);
    }
    out.color_entropy_bits = static_cast<float>(entropy);

    const int bgr = static_cast<int>(out.color.background_rgb[0]);
    const int bgg = static_cast<int>(out.color.background_rgb[1]);
    const int bgb = static_cast<int>(out.color.background_rgb[2]);
    uint32_t b_match = 0u, b_tot = 0u;
    auto check_border = [&](uint32_t x, uint32_t y) noexcept {
      const auto px = src.pixel_u8(x, y);
      const int l1 = std::abs(static_cast<int>(px[0]) - bgr) +
                     std::abs(static_cast<int>(px[1]) - bgg) +
                     std::abs(static_cast<int>(px[2]) - bgb);
      if (l1 <= 42) ++b_match;
      ++b_tot;
    };
    const uint32_t bsx = std::max<uint32_t>(1u, W / 128u);
    const uint32_t bsy = std::max<uint32_t>(1u, H / 128u);
    for (uint32_t x = 0u; x < W; x += bsx) {
      check_border(x, 0u);
      check_border(x, H - 1u);
    }
    for (uint32_t y = 0u; y < H; y += bsy) {
      check_border(0u, y);
      check_border(W - 1u, y);
    }
    out.border_uniformity = (b_tot > 0u) ? static_cast<float>(b_match) / static_cast<float>(b_tot) : 0.0f;

    const bool flat_graphic =
        (out.top3_color_bin_share >= 0.68f && out.color_entropy_bits <= 2.35f);
    const bool clean_doc_or_scan =
        (out.border_uniformity >= 0.78f && out.text_budget.otsu_bimodal_separability >= 0.55f);
    const bool clean_chart_or_table =
        (out.border_uniformity >= 0.65f &&
         (out.chart.kind != ChartKind::None || out.spatial.has_table_grid));
    const bool clean_primitive_or_multi =
        (out.border_uniformity >= 0.74f &&
         (is_geometric_primitive(out.geometry.layout_class) ||
          out.geometry.layout_class == ShapeLayoutClass::MultiObject));
    out.is_natural_photo = !(flat_graphic || clean_doc_or_scan || clean_chart_or_table || clean_primitive_or_multi);
  }

  // Zero-CPU pre-resize ImageBuffer entry point: computes exact Biweave smart_resize grid in O(1)
  // without running CPU Catmull-Rom bicubic resize or allocating patches_2d_f32.
  [[nodiscard]] static VisualItemFacts analyze_pre_resize(
      const kps::keel::gemma4::ImageBuffer& img,
      uint32_t index_1based,
      uint32_t total_items,
      const std::array<uint8_t, 32>& content_sha256,
      const kps::keel::biweave_vision::BiweaveQwen4VisionConfig& vcfg,
      int32_t max_vision_tokens) {
    const int32_t eff_tok = std::max<int32_t>(1, max_vision_tokens);
    const int64_t max_px = static_cast<int64_t>(eff_tok) *
                           static_cast<int64_t>(vcfg.spatial_unit_px()) *
                           static_cast<int64_t>(vcfg.spatial_unit_px());
    kps::keel::biweave_vision::PreprocessedBiweaveClip meta_clip{};
    if (img.width > 0u && img.height > 0u) {
      const auto [rh, rw] = kps::keel::biweave_vision::smart_resize_qwen4(
          static_cast<int32_t>(img.height),
          static_cast<int32_t>(img.width),
          vcfg.spatial_unit_px(),
          std::min<int64_t>(vcfg.image_min_pixels, max_px),
          max_px);
      meta_clip.grid_t = 1;
      meta_clip.grid_h = rh / vcfg.patch_size;
      meta_clip.grid_w = rw / vcfg.patch_size;
      meta_clip.merged_h = meta_clip.grid_h / vcfg.spatial_merge_size;
      meta_clip.merged_w = meta_clip.grid_w / vcfg.spatial_merge_size;
      meta_clip.num_merged_tokens = meta_clip.merged_h * meta_clip.merged_w;
    }
    return analyze(img, meta_clip, index_1based, total_items, content_sha256,
                   vcfg.patch_size, static_cast<uint32_t>(eff_tok));
  }

  static void sync_grid_dims(
      VisualItemFacts& vf,
      int32_t grid_h,
      int32_t grid_w,
      int32_t patch_size = 16,
      int32_t spatial_merge_size = 2) noexcept {
    vf.resized_h = grid_h * patch_size;
    vf.resized_w = grid_w * patch_size;
    vf.merged_h = grid_h / std::max<int32_t>(1, spatial_merge_size);
    vf.merged_w = grid_w / std::max<int32_t>(1, spatial_merge_size);
    const int32_t n_toks = std::max<int32_t>(1, vf.merged_h * vf.merged_w);
    vf.effective_px_per_tok =
        static_cast<float>(static_cast<double>(vf.src_w) * static_cast<double>(vf.src_h) /
                           static_cast<double>(n_toks));
    vf.severe_downscale_warning = (vf.effective_px_per_tok > 4096.0f);
    vf.text_budget.grid_at_default_cap.resized_w = static_cast<uint32_t>(std::max<int32_t>(0, vf.resized_w));
    vf.text_budget.grid_at_default_cap.resized_h = static_cast<uint32_t>(std::max<int32_t>(0, vf.resized_h));
    vf.text_budget.grid_at_default_cap.merged_h = static_cast<uint32_t>(std::max<int32_t>(0, vf.merged_h));
    vf.text_budget.grid_at_default_cap.merged_w = static_cast<uint32_t>(std::max<int32_t>(0, vf.merged_w));
    vf.text_budget.grid_at_default_cap.num_merged_tokens = static_cast<uint32_t>(n_toks);
    vf.text_budget.grid_at_default_cap.effective_px_per_tok = vf.effective_px_per_tok;
    vf.text_budget.grid_at_default_cap.severe_downscale_warning = vf.severe_downscale_warning;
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
    out.spatial = detail::analyze_spatial_layout_impl(src, out.color.background_rgb, fg_grid, out.geometry);
    auto [tiling_plan, ocr_qual] = detail::analyze_tiling_and_ocr_quality_impl(
        src, out.color.background_rgb, out.color, fg_grid, out.geometry, out.text_budget, out.spatial);
    out.tiling = std::move(tiling_plan);
    out.ocr_quality = ocr_qual;
    out.chart = detail::analyze_chart_structure_impl(
        src, out.color, fg_grid, out.geometry, out.text_budget, out.spatial);
    if (out.chart.kind == ChartKind::PieChart && is_geometric_primitive(out.geometry.layout_class)) {
      out.geometry.layout_class = ShapeLayoutClass::MultiObject;
    }
    if (out.chart.kind != ChartKind::None && out.text_budget.roi_plan.has_value() &&
        out.text_budget.roi_plan->area_ratio >= 0.30f) {
      out.text_budget.roi_plan->recommend_crop = false;
    }
    if (out.chart.recommend_high_res_tier &&
        out.text_budget.recommended_vision_max_tokens < out.chart.recommended_vision_tokens) {
      out.text_budget.recommended_vision_max_tokens = out.chart.recommended_vision_tokens;
      out.text_budget.escalation_reasons.push_back(EscalationReason::ChartOrDiagramAxes);
      out.text_budget.grid_at_recommended_cap = compute_biweave_grid(
          src.width, src.height, out.text_budget.recommended_vision_max_tokens);
    }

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
    classify_natural_photo_physics(src, out);
    return out;
  }

  // Legacy compact header (100% backwards-compatible with existing callers & tests).
  [[nodiscard]] static std::string format_header(const VisualItemFacts& f) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "[img=%u/%u grid=%dx%d px=%dx%d]",
                  f.index_1based, f.total_items, f.merged_h, f.merged_w, f.src_w, f.src_h);
    return std::string(buf);
  }

  // Photo-gated grounded visual header: emits full shape/color/chart/OCR facts ONLY on clean
  // graphics, geometric primitives, charts, tables, and high-contrast documents/UI. On complex
  // natural photographs (`is_natural_photo == true`), emits ONLY the neutral `[img=...]` tag so
  // noisy synthetic shape/color guesses never cause LLM overconfidence.
  [[nodiscard]] static std::string format_grounded_header_gated(const VisualItemFacts& f) {
    if (f.is_natural_photo) {
      return format_header(f);
    }
    return format_grounded_header(f);
  }

  // Grounded single-line visual fact header (color, shape/layout, chart profiles, counting & zones).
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
    const uint32_t disp_objs =
        (f.spatial.distinct_object_count >= 2u && f.geometry.layout_class == ShapeLayoutClass::MultiObject)
            ? f.spatial.distinct_object_count
            : f.geometry.object_count;
    std::snprintf(
        buf, sizeof(buf), " %s=%.*s objects=%u",
        is_geometric_primitive(f.geometry.layout_class) ? "shape" : "layout",
        static_cast<int>(cls_str.size()), cls_str.data(),
        disp_objs);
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

    if (f.tiling.bg_polarity == BgPolarity::Dark) {
      s += " bg_mode=dark";
    }
    if (f.tiling.orientation_hint == OrientationHint::Rotated90Text) {
      s += " orient=rot90";
    }
    if (f.spatial.has_table_grid) {
      std::snprintf(buf, sizeof(buf), " table=%ux%u",
                    f.spatial.est_table_rows, f.spatial.est_table_cols);
      s += buf;
    }
    if (f.chart.kind != ChartKind::None) {
      const auto ck = chart_kind_str(f.chart.kind);
      s += " chart=";
      s.append(ck.data(), ck.size());
      if (f.chart.kind == ChartKind::BarChart && f.chart.estimated_bar_count > 0u) {
        s += f.chart.bars_vertical ? " bar_orient=vertical" : " bar_orient=horizontal";
        std::snprintf(buf, sizeof(buf), " bars=%u", f.chart.estimated_bar_count);
        s += buf;
        if (!f.chart.bar_lengths_pct.empty()) {
          s += " rel_bars=";
          for (size_t bi = 0u; bi < f.chart.bar_lengths_pct.size(); ++bi) {
            if (bi > 0u) s.push_back(',');
            s += std::to_string(static_cast<unsigned>(f.chart.bar_lengths_pct[bi]));
          }
          std::snprintf(buf, sizeof(buf), " max_bar=%u min_bar=%u",
                        f.chart.max_bar_1based, f.chart.min_bar_1based);
          s += buf;
        }
        if (f.chart.is_stacked_or_grouped) {
          s += " stacked=1";
        }
      } else if (f.chart.kind == ChartKind::LinePlot && f.chart.primary_trend != LineTrend::None) {
        const auto tr = line_trend_str(f.chart.primary_trend);
        s += " trend=";
        s.append(tr.data(), tr.size());
        std::snprintf(buf, sizeof(buf), " quartiles=%u,%u,%u,%u",
                      static_cast<unsigned>(f.chart.line_quartile_heights_pct[0]),
                      static_cast<unsigned>(f.chart.line_quartile_heights_pct[1]),
                      static_cast<unsigned>(f.chart.line_quartile_heights_pct[2]),
                      static_cast<unsigned>(f.chart.line_quartile_heights_pct[3]));
        s += buf;
      } else if (f.chart.kind == ChartKind::PieChart && !f.chart.pie_slices_pct.empty()) {
        s += " slices=";
        for (size_t si = 0u; si < f.chart.pie_slices_pct.size(); ++si) {
          if (si > 0u) s.push_back(',');
          const auto cn = named_color_str(f.chart.pie_slices_pct[si].first);
          s.append(cn.data(), cn.size());
          std::snprintf(buf, sizeof(buf), ":%u%%",
                        static_cast<unsigned>(f.chart.pie_slices_pct[si].second));
          s += buf;
        }
      }
      if (f.chart.estimated_series_count > 0u) {
        std::snprintf(buf, sizeof(buf), " series=%u", f.chart.estimated_series_count);
        s += buf;
      }
      if (f.chart.has_x_axis && f.chart.has_y_axis) {
        s += " axes=xy";
      } else if (f.chart.has_x_axis) {
        s += " axes=x";
      } else if (f.chart.has_y_axis) {
        s += " axes=y";
      }
    }
    if (f.spatial.objects.size() >= 2u &&
        f.geometry.layout_class != ShapeLayoutClass::TextDocument &&
        !f.spatial.has_table_grid &&
        (f.chart.kind == ChartKind::None || f.chart.kind == ChartKind::DiagramFlow)) {
      // Grouped (color, shape) counts for multi-object counting queries.
      struct GroupCount {
        NamedColor color;
        ShapeLayoutClass shape;
        uint32_t count;
      };
      std::vector<GroupCount> groups;
      uint32_t prim_hits = 0u;
      for (const auto& obj : f.spatial.objects) {
        if (is_geometric_primitive(obj.shape)) ++prim_hits;
        bool found = false;
        for (auto& g : groups) {
          if (g.color == obj.color && g.shape == obj.shape) {
            ++g.count;
            found = true;
            break;
          }
        }
        if (!found) groups.push_back(GroupCount{obj.color, obj.shape, 1u});
      }
      if (prim_hits > 0u) {
        std::sort(groups.begin(), groups.end(), [](const GroupCount& a, const GroupCount& b) {
          if (a.count != b.count) return a.count > b.count;
          if (a.color != b.color) return static_cast<uint8_t>(a.color) < static_cast<uint8_t>(b.color);
          return static_cast<uint8_t>(a.shape) < static_cast<uint8_t>(b.shape);
        });
        s += " counts=";
        for (size_t gi = 0u; gi < std::min<size_t>(6u, groups.size()); ++gi) {
          if (gi > 0u) s.push_back(',');
          const auto cn = named_color_str(groups[gi].color);
          const auto sn = shape_layout_str(groups[gi].shape);
          s += std::to_string(groups[gi].count) + "*";
          s.append(cn.data(), cn.size());
          s.push_back('_');
          s.append(sn.data(), sn.size());
        }
      }

      s += " zones=";
      const size_t nz = std::min<size_t>(f.spatial.objects.size(), 8u);
      for (size_t i = 0u; i < nz; ++i) {
        if (i > 0u) s.push_back(',');
        const auto zn = spatial_zone_str(f.spatial.objects[i].zone);
        const auto cn = named_color_str(f.spatial.objects[i].color);
        s.append(zn.data(), zn.size());
        s.push_back(':');
        s.append(cn.data(), cn.size());
        if (is_geometric_primitive(f.spatial.objects[i].shape)) {
          const auto sn = shape_layout_str(f.spatial.objects[i].shape);
          s.push_back('(');
          s.append(sn.data(), sn.size());
          s.push_back(')');
        }
      }

      if (f.spatial.objects.size() <= 6u) {
        std::vector<size_t> lr_idx(f.spatial.objects.size());
        for (size_t i = 0u; i < lr_idx.size(); ++i) lr_idx[i] = i;
        std::sort(lr_idx.begin(), lr_idx.end(), [&](size_t a, size_t b) {
          return f.spatial.objects[a].norm_cx < f.spatial.objects[b].norm_cx;
        });
        s += " order_lr=";
        for (size_t i = 0u; i < lr_idx.size(); ++i) {
          if (i > 0u) s.push_back(',');
          const auto& obj = f.spatial.objects[lr_idx[i]];
          const auto cn = named_color_str(obj.color);
          s.append(cn.data(), cn.size());
          if (is_geometric_primitive(obj.shape)) {
            const auto sn = shape_layout_str(obj.shape);
            s.push_back('_');
            s.append(sn.data(), sn.size());
          }
        }
      }
    }
    if (f.tiling.tile_mode == VisualTileMode::OverviewPlusStrips && !f.tiling.strip_rects.empty()) {
      std::snprintf(buf, sizeof(buf), " strips=%u",
                    static_cast<unsigned>(f.tiling.strip_rects.size()));
      s += buf;
    }
    if (f.ocr_quality.margin_clip_warning || f.ocr_quality.dense_kerning_warning) {
      s += " warn=";
      if (f.ocr_quality.margin_clip_warning) s += "margin_clip";
      if (f.ocr_quality.margin_clip_warning && f.ocr_quality.dense_kerning_warning) s.push_back(',');
      if (f.ocr_quality.dense_kerning_warning) s += "dense_kerning";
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
    char buf[1024];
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
    const auto bp_n = bg_polarity_str(f.tiling.bg_polarity);
    const auto oh_n = orientation_hint_str(f.tiling.orientation_hint);
    const auto tm_n = visual_tile_mode_str(f.tiling.tile_mode);
    j += ",\"primary_fg_color\":\"";
    j.append(fg_n.data(), fg_n.size());
    j += "\",\"primary_fg_hex\":\"" + detail::escape_json_str(f.color.primary_fg.hex) + "\"";
    j += ",\"background_color\":\"";
    j.append(bg_n.data(), bg_n.size());
    j += "\",\"bg_polarity\":\"";
    j.append(bp_n.data(), bp_n.size());
    j += "\",\"orientation_hint\":\"";
    j.append(oh_n.data(), oh_n.size());
    j += "\",\"tile_mode\":\"";
    j.append(tm_n.data(), tm_n.size());
    j += "\",\"layout_class\":\"";
    j.append(lc_n.data(), lc_n.size());
    std::snprintf(
        buf, sizeof(buf),
        "\",\"object_count\":%u,\"est_text_line_count\":%u,\"est_glyph_height_px\":%.1f,"
        "\"low_contrast_warning\":%s,\"severe_downscale_warning\":%s,"
        "\"margin_clip_warning\":%s,\"dense_kerning_warning\":%s,"
        "\"has_table_grid\":%s,\"est_table_rows\":%u,\"est_table_cols\":%u,"
        "\"purple_vs_green_oklab_axis\":%.4f,\"strip_rects_xyxy\":[",
        f.geometry.object_count,
        f.text_budget.est_text_line_count,
        static_cast<double>(f.text_budget.est_glyph_height_px),
        f.low_contrast_warning ? "true" : "false",
        f.severe_downscale_warning ? "true" : "false",
        f.ocr_quality.margin_clip_warning ? "true" : "false",
        f.ocr_quality.dense_kerning_warning ? "true" : "false",
        f.spatial.has_table_grid ? "true" : "false",
        f.spatial.est_table_rows,
        f.spatial.est_table_cols,
        static_cast<double>(f.color.purple_vs_green_oklab_axis));
    j += buf;
    for (size_t i = 0u; i < f.tiling.strip_rects.size(); ++i) {
      if (i > 0u) j.push_back(',');
      const auto& sr = f.tiling.strip_rects[i];
      std::snprintf(buf, sizeof(buf), "[%u,%u,%u,%u]", sr.x0, sr.y0, sr.x1, sr.y1);
      j += buf;
    }
    j += "],\"spatial_objects\":[";
    for (size_t i = 0u; i < f.spatial.objects.size(); ++i) {
      if (i > 0u) j.push_back(',');
      const auto& o = f.spatial.objects[i];
      const auto zn = spatial_zone_str(o.zone);
      const auto cn = named_color_str(o.color);
      std::snprintf(
          buf, sizeof(buf),
          "{\"zone\":\"%.*s\",\"color\":\"%.*s\",\"bbox_xyxy\":[%u,%u,%u,%u],"
          "\"norm_cx\":%.3f,\"norm_cy\":%.3f}",
          static_cast<int>(zn.size()), zn.data(),
          static_cast<int>(cn.size()), cn.data(),
          o.bbox.x0, o.bbox.y0, o.bbox.x1, o.bbox.y1,
          static_cast<double>(o.norm_cx), static_cast<double>(o.norm_cy));
      j += buf;
    }
    j += "],\"escalation_reasons\":[";
    for (size_t i = 0u; i < f.text_budget.escalation_reasons.size(); ++i) {
      if (i > 0u) j.push_back(',');
      const auto r = escalation_reason_str(f.text_budget.escalation_reasons[i]);
      j.push_back('"');
      j.append(r.data(), r.size());
      j.push_back('"');
    }
    const auto ck_s = chart_kind_str(f.chart.kind);
    std::snprintf(
        buf, sizeof(buf),
        "],\"chart\":{\"kind\":\"%.*s\",\"has_x_axis\":%s,\"has_y_axis\":%s,"
        "\"estimated_bar_count\":%u,\"estimated_series_count\":%u,"
        "\"x_tick_count\":%u,\"y_tick_count\":%u,\"series_colors\":[",
        static_cast<int>(ck_s.size()), ck_s.data(),
        f.chart.has_x_axis ? "true" : "false",
        f.chart.has_y_axis ? "true" : "false",
        f.chart.estimated_bar_count,
        f.chart.estimated_series_count,
        f.chart.x_tick_count,
        f.chart.y_tick_count);
    j += buf;
    for (size_t i = 0u; i < f.chart.series_colors.size(); ++i) {
      if (i > 0u) j.push_back(',');
      const auto cn = named_color_str(f.chart.series_colors[i]);
      j.push_back('"');
      j.append(cn.data(), cn.size());
      j.push_back('"');
    }
    j += "]}}";
    return j;
  }
};

// ---------------------------------------------------------------------------
// Determinist 1b: ChartDiagramDeterminist (Standalone Entry Point)
// ---------------------------------------------------------------------------
struct ChartDiagramDeterminist {
  [[nodiscard]] static ChartStructureFacts analyze(const kps::keel::gemma4::ImageBuffer& img) {
    if (img.width == 0u || img.height == 0u ||
        img.rgb_f32.size() < static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 3u) {
      return {};
    }
    const detail::ImageBufferPixelSource src{img.width, img.height, img.rgb_f32.data()};
    const auto color = detail::analyze_color_sense_impl(src);
    const auto fg_grid = detail::build_fg_grid(src, color.background_rgb);
    const auto geom = detail::analyze_geometry_from_grid(img.width, img.height, fg_grid);
    const auto budget = detail::analyze_text_budget_impl(src, fg_grid, geom, kBiweaveTierFine);
    const auto spatial = detail::analyze_spatial_layout_impl(src, color.background_rgb, fg_grid, geom);
    return detail::analyze_chart_structure_impl(src, color, fg_grid, geom, budget, spatial);
  }

  [[nodiscard]] static ChartStructureFacts analyze_rgb8(Rgb8View img) {
    if (!img.valid()) return {};
    const detail::Rgb8PixelSource src{img.width, img.height, img.rgb};
    const auto color = detail::analyze_color_sense_impl(src);
    const auto fg_grid = detail::build_fg_grid(src, color.background_rgb);
    const auto geom = detail::analyze_geometry_from_grid(img.width, img.height, fg_grid);
    const auto budget = detail::analyze_text_budget_impl(src, fg_grid, geom, kBiweaveTierFine);
    const auto spatial = detail::analyze_spatial_layout_impl(src, color.background_rgb, fg_grid, geom);
    return detail::analyze_chart_structure_impl(src, color, fg_grid, geom, budget, spatial);
  }
};

// ---------------------------------------------------------------------------
// Determinist 2: PdfDocumentDeterminist
// ---------------------------------------------------------------------------
struct PdfDocumentDeterminist {
  [[nodiscard]] static int32_t choose_pdf_page_tier(const PdfPageFacts& pf) noexcept {
    if (pf.page_visual.chart.recommend_high_res_tier ||
        pf.page_visual.spatial.has_table_grid) {
      return 1024;
    }
    if (pf.is_scanned_image_page) {
      return (pf.page_visual.text_budget.recommended_vision_max_tokens >= kBiweaveTierUltra)
                 ? 1024
                 : 512;
    }
    return 256;
  }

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
    pf.recommended_vision_max_tokens = choose_pdf_page_tier(pf);
    return pf;
  }

  [[nodiscard]] static PdfPageFacts analyze_page_pre_resize(
      int32_t page_1based,
      int32_t total_pages,
      int32_t rendered_dpi,
      std::string_view pdftotext_text,
      const kps::keel::gemma4::ImageBuffer& img,
      const std::array<uint8_t, 32>& content_sha256,
      const kps::keel::biweave_vision::BiweaveQwen4VisionConfig& vcfg,
      int32_t max_vision_tokens) {
    PdfPageFacts pf{};
    pf.page_1based = std::max<int32_t>(1, page_1based);
    pf.total_pages = std::max<int32_t>(pf.page_1based, total_pages);
    pf.rendered_dpi = rendered_dpi;
    int32_t non_ws = 0;
    for (unsigned char c : pdftotext_text) {
      if (c > ' ') ++non_ws;
    }
    pf.pdftotext_char_count = non_ws;
    pf.page_visual = VisualGeometryDeterminist::analyze_pre_resize(
        img, static_cast<uint32_t>(pf.page_1based),
        static_cast<uint32_t>(pf.total_pages), content_sha256, vcfg, max_vision_tokens);
    const float contrast = pf.page_visual.luma_p99 - pf.page_visual.luma_p01;
    pf.is_scanned_image_page = (pf.pdftotext_char_count < 32 && contrast >= 0.05f);
    pf.recommended_vision_max_tokens = choose_pdf_page_tier(pf);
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
      out.vad.trim_savings_ratio = 1.0f;
      out.routing.action = AudioRouteAction::SkipSilence;
      return out;
    }

    const size_t total_samples = pcm_16khz.size();
    out.duration_s = static_cast<double>(total_samples) / 16000.0;
    const int64_t duration_ms = static_cast<int64_t>(std::llround(out.duration_s * 1000.0));

    // Pass 1: Single linear sweep over 20 ms (320-sample) frames computing:
    //   - Global RMS, peak, clipping ratio
    //   - Per-frame RMS (dBFS), linear RMS, peak, ZCR
    //   - 300-3400 Hz cascaded 2nd-order Butterworth bandpass energy ratio
    //   - 4x boxcar decimated 4 kHz buffer for fast YIN F0 estimation
    constexpr size_t kFrame = 320u;
    const size_t total_frames = (total_samples + kFrame - 1u) / kFrame;

    std::vector<float> frame_rms_lin(total_frames, 0.0f);
    std::vector<float> frame_rms_dbfs(total_frames, -120.0f);
    std::vector<float> frame_band_rms(total_frames, 0.0f);
    std::vector<float> frame_band_ratio(total_frames, 0.0f);
    std::vector<float> frame_zcr(total_frames, 0.0f);
    std::vector<float> frame_peak(total_frames, 0.0f);
    std::vector<float> dec4;
    dec4.reserve(total_samples / 4u + 1u);

    detail::BiquadFilter hpf300 = detail::BiquadFilter::make_butterworth_hpf(300.0f, 16000.0f);
    detail::BiquadFilter lpf3400 = detail::BiquadFilter::make_butterworth_lpf(3400.0f, 16000.0f);

    double total_sq = 0.0;
    double total_band_sq = 0.0;
    float global_peak = 0.0f;
    size_t clipped = 0u;
    float dec_acc = 0.0f;
    uint32_t dec_cnt = 0u;

    for (size_t fi = 0u; fi < total_frames; ++fi) {
      const size_t off = fi * kFrame;
      const size_t n = std::min(kFrame, total_samples - off);
      double fsq = 0.0;
      double bsq = 0.0;
      float fpk = 0.0f;
      uint32_t zc = 0u;
      bool prev_pos = false;

      for (size_t i = 0u; i < n; ++i) {
        const float raw = pcm_16khz[off + i];
        const float x = std::isfinite(raw) ? raw : 0.0f;
        const float ax = std::fabs(x);
        if (ax > fpk) fpk = ax;
        if (ax >= 0.999f) ++clipped;
        fsq += static_cast<double>(x) * static_cast<double>(x);

        const bool cur_pos = (x >= 0.0f);
        if (i > 0u && cur_pos != prev_pos) ++zc;
        prev_pos = cur_pos;

        const float bp = lpf3400.step(hpf300.step(x));
        bsq += static_cast<double>(bp) * static_cast<double>(bp);

        dec_acc += x;
        ++dec_cnt;
        if (dec_cnt == 4u) {
          dec4.push_back(dec_acc * 0.25f);
          dec_acc = 0.0f;
          dec_cnt = 0u;
        }
      }

      if (fpk > global_peak) global_peak = fpk;
      total_sq += fsq;
      total_band_sq += bsq;

      const double inv_n = 1.0 / static_cast<double>(std::max<size_t>(1u, n));
      const double frms = std::sqrt(fsq * inv_n);
      const double brms = std::sqrt(bsq * inv_n);
      frame_rms_lin[fi] = static_cast<float>(frms);
      frame_rms_dbfs[fi] = (frms > 1e-6) ? static_cast<float>(20.0 * std::log10(frms)) : -120.0f;
      frame_band_rms[fi] = static_cast<float>(brms);
      frame_band_ratio[fi] =
          (fsq > 1e-12) ? static_cast<float>(std::clamp(bsq / fsq, 0.0, 1.0)) : 0.0f;
      frame_zcr[fi] = (n > 1u) ? (static_cast<float>(zc) / static_cast<float>(n - 1u)) : 0.0f;
      frame_peak[fi] = fpk;
    }

    const double global_rms = std::sqrt(total_sq / static_cast<double>(total_samples));
    out.rms_dbfs = (global_rms > 1e-6) ? static_cast<float>(20.0 * std::log10(global_rms)) : -120.0f;
    out.peak_dbfs = (global_peak > 1e-6f)
                        ? static_cast<float>(20.0 * std::log10(static_cast<double>(global_peak)))
                        : -120.0f;
    out.clipped_sample_ratio =
        static_cast<float>(static_cast<double>(clipped) / static_cast<double>(total_samples));
    out.near_silent = (out.rms_dbfs < -55.0f);

    // Pass 2: Adaptive noise-floor (p10), speech-peak (p90), SNR & speech-band VAD.
    std::vector<float> sorted_db = frame_rms_dbfs;
    std::sort(sorted_db.begin(), sorted_db.end());
    const size_t p10_idx = ((sorted_db.size() - 1u) * 10u) / 100u;
    const size_t p90_idx = ((sorted_db.size() - 1u) * 90u) / 100u;
    out.vad.noise_floor_dbfs = sorted_db[p10_idx];
    out.vad.speech_peak_dbfs = sorted_db[p90_idx];
    out.vad.snr_db = std::max(0.0f, out.vad.speech_peak_dbfs - out.vad.noise_floor_dbfs);
    out.vad.adaptive_vad_thresh_dbfs = std::max(-50.0f, out.vad.noise_floor_dbfs + 9.0f);

    const bool stationary_speech_candidate =
        (out.vad.snr_db < 6.0f && out.vad.speech_peak_dbfs > -42.0f &&
         out.vad.noise_floor_dbfs > -42.0f);

    std::vector<uint8_t> raw_speech(total_frames, 0u);
    for (size_t fi = 0u; fi < total_frames; ++fi) {
      const float db = frame_rms_dbfs[fi];
      const float br = frame_band_ratio[fi];
      const float zcr = frame_zcr[fi];
      const bool adaptive_hit =
          (db >= out.vad.adaptive_vad_thresh_dbfs && br >= 0.25f && zcr >= 0.004f && zcr <= 0.45f);
      const bool continuous_hit =
          (stationary_speech_candidate && db > -42.0f && br >= 0.55f && zcr >= 0.006f && zcr <= 0.35f);
      if (adaptive_hit || continuous_hit) raw_speech[fi] = 1u;
    }

    // Reject single-frame (20 ms) isolated clicks when clip has >= 5 frames.
    std::vector<uint8_t> speech_mask = raw_speech;
    if (total_frames >= 5u) {
      for (size_t fi = 0u; fi < total_frames; ++fi) {
        if (raw_speech[fi] == 0u) continue;
        const bool prev_on = (fi > 0u && raw_speech[fi - 1u] != 0u);
        const bool next_on = (fi + 1u < total_frames && raw_speech[fi + 1u] != 0u);
        if (!prev_on && !next_on) speech_mask[fi] = 0u;
      }
    }

    size_t active_frames = 0u;
    size_t first_sp = total_frames;
    size_t last_sp = 0u;
    double active_zcr_sum = 0.0;
    double active_br_sum = 0.0;
    double all_zcr_sum = 0.0;
    for (size_t fi = 0u; fi < total_frames; ++fi) {
      all_zcr_sum += static_cast<double>(frame_zcr[fi]);
      if (speech_mask[fi] != 0u) {
        ++active_frames;
        if (fi < first_sp) first_sp = fi;
        last_sp = fi;
        active_zcr_sum += static_cast<double>(frame_zcr[fi]);
        active_br_sum += static_cast<double>(frame_band_ratio[fi]);
      }
    }

    out.vad.adaptive_voice_ratio =
        (total_frames > 0u)
            ? static_cast<float>(static_cast<double>(active_frames) / static_cast<double>(total_frames))
            : 0.0f;
    out.active_voice_ratio = out.vad.adaptive_voice_ratio;
    out.vad.has_speech = (active_frames > 0u);
    out.vad.zcr_mean = (active_frames > 0u)
                           ? static_cast<float>(active_zcr_sum / static_cast<double>(active_frames))
                           : static_cast<float>(all_zcr_sum / static_cast<double>(std::max<size_t>(1u, total_frames)));
    out.vad.speech_band_energy_ratio =
        (active_frames > 0u)
            ? static_cast<float>(active_br_sum / static_cast<double>(active_frames))
            : ((total_sq > 1e-12) ? static_cast<float>(std::clamp(total_band_sq / total_sq, 0.0, 1.0)) : 0.0f);

    if (out.vad.has_speech) {
      const int64_t raw_start_ms = static_cast<int64_t>(first_sp) * 20;
      const int64_t raw_end_ms = std::min<int64_t>(duration_ms, static_cast<int64_t>(last_sp + 1u) * 20);
      out.vad.speech_start_ms = std::max<int64_t>(0, raw_start_ms - 80);
      out.vad.speech_end_ms = std::min<int64_t>(duration_ms, raw_end_ms + 80);
      const int64_t kept_ms = std::max<int64_t>(0, out.vad.speech_end_ms - out.vad.speech_start_ms);
      out.vad.trim_savings_ratio =
          (duration_ms > 0)
              ? std::clamp(1.0f - static_cast<float>(kept_ms) / static_cast<float>(duration_ms), 0.0f, 1.0f)
              : 0.0f;

      // Intra-speech longest pause & trailing silence for turn-boundary detection.
      size_t cur_gap = 0u, max_gap = 0u;
      for (size_t fi = first_sp; fi <= last_sp; ++fi) {
        if (speech_mask[fi] == 0u) {
          ++cur_gap;
          if (cur_gap > max_gap) max_gap = cur_gap;
        } else {
          cur_gap = 0u;
        }
      }
      out.prosody.longest_pause_ms = static_cast<int64_t>(max_gap) * 20;
      out.prosody.trailing_silence_ms = std::max<int64_t>(0, duration_ms - raw_end_ms);
      out.prosody.turn_complete_hint = (out.prosody.trailing_silence_ms >= 450);
    } else {
      out.vad.speech_start_ms = 0;
      out.vad.speech_end_ms = 0;
      out.vad.trim_savings_ratio = 1.0f;
      out.prosody.trailing_silence_ms = duration_ms;
      out.prosody.turn_complete_hint = false;
    }

    // Pass 3: Syllable-nucleus envelope peak counter on smoothed 20 ms speech-band RMS.
    if (out.vad.has_speech && total_frames >= 3u) {
      std::vector<float> env(total_frames, 0.0f);
      env[0] = frame_band_rms[0];
      env[total_frames - 1u] = frame_band_rms[total_frames - 1u];
      for (size_t fi = 1u; fi + 1u < total_frames; ++fi) {
        env[fi] = 0.25f * frame_band_rms[fi - 1u] + 0.50f * frame_band_rms[fi] + 0.25f * frame_band_rms[fi + 1u];
      }
      const float vad_lin = std::pow(10.0f, out.vad.adaptive_vad_thresh_dbfs / 20.0f);
      const float peak_floor = std::max(vad_lin * 0.5f, 1e-4f);
      uint32_t syl_peaks = 0u;
      size_t last_peak_fi = 0u;
      bool have_peak = false;
      float min_since_peak = env[first_sp];
      for (size_t fi = std::max<size_t>(1u, first_sp); fi + 1u <= std::min(last_sp, total_frames - 2u); ++fi) {
        if (env[fi] < min_since_peak) min_since_peak = env[fi];
        if (speech_mask[fi] == 0u) continue;
        if (env[fi] > env[fi - 1u] && env[fi] >= env[fi + 1u] && env[fi] >= peak_floor) {
          const bool spaced = (!have_peak || (fi - last_peak_fi >= 5u));  // >= 100 ms spacing
          const bool prominent = (!have_peak || (env[fi] >= min_since_peak * 1.25f));
          if (spaced && prominent) {
            ++syl_peaks;
            last_peak_fi = fi;
            have_peak = true;
            min_since_peak = env[fi];
          }
        }
      }
      if (syl_peaks == 0u && active_frames >= 3u) syl_peaks = 1u;
      const double speaking_s = std::max(0.20, static_cast<double>(active_frames) * 0.02);
      out.prosody.est_syllables_per_sec =
          std::clamp(static_cast<float>(static_cast<double>(syl_peaks) / speaking_s), 0.0f, 10.0f);
    }

    // Pass 4: Fast YIN F0 estimator (70-420 Hz) over speech-active frames (40 ms hop, bounded work).
    std::vector<float> frame_f0(total_frames, 0.0f);
    std::vector<float> voiced_f0_seq;
    if (out.vad.has_speech && dec4.size() >= 123u) {
      const size_t f0_stride = std::max<size_t>(2u, active_frames / 80u);
      voiced_f0_seq.reserve(96u);
      for (size_t fi = first_sp; fi <= last_sp; fi += f0_stride) {
        if (speech_mask[fi] == 0u || frame_zcr[fi] > 0.30f) continue;
        const size_t dec_off = fi * 80u;  // 320 / 4 = 80 samples per 20 ms frame @ 4 kHz
        const float f0 = detail::yin_estimate_f0_4khz(dec4.data(), dec4.size(), dec_off);
        if (f0 > 0.0f) {
          frame_f0[fi] = f0;
          voiced_f0_seq.push_back(f0);
          // Fill neighbor frames within stride for smooth window queries.
          for (size_t k = 1u; k < f0_stride && fi + k <= last_sp; ++k) {
            if (speech_mask[fi + k] != 0u) frame_f0[fi + k] = f0;
          }
        }
      }
    }

    if (!voiced_f0_seq.empty()) {
      std::vector<float> f0_sorted = voiced_f0_seq;
      std::sort(f0_sorted.begin(), f0_sorted.end());
      out.prosody.pitch_hz_p50 = f0_sorted[f0_sorted.size() / 2u];
      const float f0_p10 = f0_sorted[((f0_sorted.size() - 1u) * 10u) / 100u];
      const float f0_p90 = f0_sorted[((f0_sorted.size() - 1u) * 90u) / 100u];
      if (f0_p10 > 1.0f && f0_p90 >= f0_p10) {
        out.prosody.pitch_range_semitones = 12.0f * std::log2(f0_p90 / f0_p10);
      }
      if (voiced_f0_seq.size() >= 4u) {
        const size_t n_v = voiced_f0_seq.size();
        const size_t tail_n = std::clamp<size_t>(n_v / 4u, 2u, 6u);
        const size_t split_idx = n_v - tail_n;
        std::vector<float> head(voiced_f0_seq.begin(),
                                voiced_f0_seq.begin() + static_cast<std::ptrdiff_t>(split_idx));
        std::vector<float> tail(voiced_f0_seq.begin() + static_cast<std::ptrdiff_t>(split_idx),
                                voiced_f0_seq.end());
        const float f0_head = detail::median_of_copy(std::move(head));
        const float f0_tail = detail::median_of_copy(std::move(tail));
        if (f0_head > 1.0f && f0_tail > 1.0f) {
          out.prosody.pitch_end_slope_st = 12.0f * std::log2(f0_tail / f0_head);
          if (out.prosody.pitch_end_slope_st > 2.0f) {
            out.prosody.pitch_contour = PitchContourClass::QuestionRising;
          } else if (out.prosody.pitch_end_slope_st < -2.0f) {
            out.prosody.pitch_contour = PitchContourClass::StatementFalling;
          } else {
            out.prosody.pitch_contour = PitchContourClass::Flat;
          }
        }
      }
    }

    // Pass 5: Deterministic 1-4 kHz narrowband alarm/siren tonality + impulsive crest-factor detector.
    size_t energetic_frames = 0u;
    size_t alarm_frames = 0u;
    float best_alarm_hz = 0.0f;
    float best_alarm_tonality = 0.0f;

    // Impulsive transient check (high crest factor + sharp onset jump).
    for (size_t fi = 0u; fi < total_frames; ++fi) {
      if (frame_rms_dbfs[fi] > -38.0f) ++energetic_frames;
      if (frame_peak[fi] >= 0.55f && frame_rms_lin[fi] > 1e-5f) {
        const float cf = frame_peak[fi] / frame_rms_lin[fi];
        const float prev_db = (fi > 0u) ? frame_rms_dbfs[fi - 1u] : -120.0f;
        const float peak_to_global =
            (global_rms > 1e-6) ? (frame_peak[fi] / static_cast<float>(global_rms)) : 0.0f;
        const float db_jump = frame_rms_dbfs[fi] - prev_db;
        const bool sharp_spike = (cf >= 4.5f && (db_jump >= 18.0f || peak_to_global >= 8.0f));
        const bool abrupt_bang = (cf >= 3.2f && db_jump >= 25.0f && peak_to_global >= 10.0f);
        if (sharp_spike || abrupt_bang) {
          out.routing.impulsive_transient_detected = true;
        }
      }
    }

    // 128-pt radix-2 FFT narrowband 1-4 kHz tonality check on up to 24 evenly spaced energetic frames.
    if (energetic_frames > 0u && total_samples >= 128u) {
      const size_t fft_step = std::max<size_t>(1u, total_frames / 24u);
      size_t fft_energetic = 0u;
      std::array<float, 65> pwr{};
      for (size_t fi = 0u; fi < total_frames; fi += fft_step) {
        if (frame_rms_dbfs[fi] <= -35.0f) continue;
        const size_t off = fi * kFrame;
        if (off + 128u > total_samples) continue;
        ++fft_energetic;
        detail::fft128_power_spectrum(pcm_16khz.data() + off, pwr);

        float total_p = 0.0f;
        for (size_t k = 1u; k < 64u; ++k) total_p += pwr[k];
        if (total_p <= 1e-12f) continue;

        // Bins 8..32 correspond to 1000..4000 Hz at 125 Hz/bin (16 kHz / 128).
        size_t k_peak = 8u;
        for (size_t k = 9u; k <= 32u; ++k) {
          if (pwr[k] > pwr[k_peak]) k_peak = k;
        }
        const float peak3 = pwr[k_peak - 1u] + pwr[k_peak] + pwr[k_peak + 1u];
        const float tonality = peak3 / total_p;
        if (tonality >= 0.72f) {
          ++alarm_frames;
          if (tonality > best_alarm_tonality) {
            best_alarm_tonality = tonality;
            best_alarm_hz = static_cast<float>(k_peak) * 125.0f;
          }
        }
      }
      if (alarm_frames >= 3u && fft_energetic > 0u &&
          static_cast<float>(alarm_frames) >= 0.25f * static_cast<float>(fft_energetic)) {
        out.routing.narrowband_alarm_tone_detected = true;
        out.routing.alarm_tone_peak_hz = best_alarm_hz;
      }
    }

    // Pass 6: Acoustic Shift / Speaker-Change Valley Splitter (1.0 s sliding window, up to 8 hints).
    if (total_frames >= 100u && out.vad.has_speech) {  // >= 2.0 s
      constexpr size_t kWinF = 50u;   // 1.0 s window (50 x 20 ms)
      constexpr size_t kHopF = 10u;   // 0.2 s hop
      struct CandSplit {
        size_t center_fi;
        float score;
      };
      std::vector<CandSplit> cands;
      std::vector<float> f0_l, f0_r;
      f0_l.reserve(kWinF);
      f0_r.reserve(kWinF);

      for (size_t c = kWinF; c + kWinF <= total_frames; c += kHopF) {
        size_t cnt_l = 0u, cnt_r = 0u;
        double zcr_l = 0.0, zcr_r = 0.0, db_l = 0.0, db_r = 0.0;
        f0_l.clear();
        f0_r.clear();
        for (size_t i = c - kWinF; i < c; ++i) {
          if (speech_mask[i] != 0u) {
            ++cnt_l;
            zcr_l += static_cast<double>(frame_zcr[i]);
            db_l += static_cast<double>(frame_rms_dbfs[i]);
            if (frame_f0[i] > 0.0f) f0_l.push_back(frame_f0[i]);
          }
        }
        for (size_t i = c; i < c + kWinF; ++i) {
          if (speech_mask[i] != 0u) {
            ++cnt_r;
            zcr_r += static_cast<double>(frame_zcr[i]);
            db_r += static_cast<double>(frame_rms_dbfs[i]);
            if (frame_f0[i] > 0.0f) f0_r.push_back(frame_f0[i]);
          }
        }
        if (cnt_l < 5u || cnt_r < 5u) continue;

        const float mz_l = static_cast<float>(zcr_l / static_cast<double>(cnt_l));
        const float mz_r = static_cast<float>(zcr_r / static_cast<double>(cnt_r));
        const float md_l = static_cast<float>(db_l / static_cast<double>(cnt_l));
        const float md_r = static_cast<float>(db_r / static_cast<double>(cnt_r));

        float df0_st = 0.0f;
        if (f0_l.size() >= 2u && f0_r.size() >= 2u) {
          const float fl = detail::median_of_copy(f0_l);
          const float fr = detail::median_of_copy(f0_r);
          if (fl > 1.0f && fr > 1.0f) df0_st = std::fabs(12.0f * std::log2(fr / fl));
        }
        const float dzcr_rel = std::fabs(mz_r - mz_l) / std::max(0.02f, 0.5f * (mz_l + mz_r));
        const float drms_db = std::fabs(md_r - md_l);
        const float score = (df0_st / 3.0f) + (dzcr_rel / 0.35f) + (drms_db / 10.0f);
        if (score >= 1.25f) {
          cands.push_back(CandSplit{c, score});
        }
      }

      // Greedy non-maximum suppression (min 1.0 s separation) + snap to nearest local energy minimum.
      std::sort(cands.begin(), cands.end(), [](const CandSplit& a, const CandSplit& b) {
        return a.score > b.score;
      });
      for (const auto& cand : cands) {
        if (out.split_valley_hints_ms.size() >= 8u) break;
        // Snap within +/- 400 ms (+/- 20 frames) to minimum energy frame.
        const size_t s_lo = (cand.center_fi > 20u) ? (cand.center_fi - 20u) : 0u;
        const size_t s_hi = std::min(total_frames - 1u, cand.center_fi + 20u);
        size_t min_fi = cand.center_fi;
        float min_rms = frame_rms_lin[min_fi];
        for (size_t i = s_lo; i <= s_hi; ++i) {
          if (frame_rms_lin[i] < min_rms) {
            min_rms = frame_rms_lin[i];
            min_fi = i;
          }
        }
        const int64_t snap_ms = std::clamp<int64_t>(
            static_cast<int64_t>(min_fi) * 20 + 10, 0, duration_ms);
        bool too_close = false;
        for (int64_t existing : out.split_valley_hints_ms) {
          if (std::llabs(existing - snap_ms) < 800) {
            too_close = true;
            break;
          }
        }
        if (!too_close) out.split_valley_hints_ms.push_back(snap_ms);
      }
      std::sort(out.split_valley_hints_ms.begin(), out.split_valley_hints_ms.end());
    }

    // Pass 7: AST/CED event fusion with sub-chunk [start_sec, end_sec] segment localization.
    float max_ast_hazard_prob = 0.0f;
    if (opt_ast != nullptr && (!opt_ast->overall.tags.empty() || !opt_ast->segments.empty())) {
      bool any_seg_non_speech = false;
      for (const auto& seg : opt_ast->segments) {
        if (!seg.tags.empty() &&
            !kps::keel::ast::AstAudioTagger::is_pure_speech_only(seg.tags, 0.50f, 0.25f)) {
          any_seg_non_speech = true;
          break;
        }
      }
      out.pure_speech_only =
          !any_seg_non_speech &&
          kps::keel::ast::AstAudioTagger::is_pure_speech_only(opt_ast->overall.tags, 0.50f, 0.25f);
      if (!out.pure_speech_only) {
        if (!opt_ast->segments.empty()) {
          for (const auto& seg : opt_ast->segments) {
            if (seg.tags.empty() ||
                kps::keel::ast::AstAudioTagger::is_pure_speech_only(seg.tags, 0.50f, 0.25f)) {
              continue;
            }
            for (const auto& t : seg.tags) {
              AcousticEventFact ef{};
              ef.t_start_s = std::max(0.0f, seg.start_sec);
              ef.t_end_s = std::max(ef.t_start_s, seg.end_sec);
              ef.label = kps::keel::biweave_vision::sanitize_biweave_untrusted_text(t.label);
              ef.prob = t.prob;
              ef.is_hazard_class = is_hazard_audioset_label(ef.label);
              if (ef.is_hazard_class && ef.prob > max_ast_hazard_prob) {
                max_ast_hazard_prob = ef.prob;
              }
              if (!ef.label.empty()) out.ast_events.push_back(std::move(ef));
            }
          }
        }
        for (const auto& t : opt_ast->overall.tags) {
          const std::string clean_lbl =
              kps::keel::biweave_vision::sanitize_biweave_untrusted_text(t.label);
          if (is_hazard_audioset_label(clean_lbl) && t.prob > max_ast_hazard_prob) {
            max_ast_hazard_prob = t.prob;
          }
        }
        if (out.ast_events.empty()) {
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
    }

    // Deterministic urgency_hint [0.0..1.0] from speech rate + F0 elevation + impulsive/alarm/AST energy.
    float urgency = 0.0f;
    if (out.prosody.est_syllables_per_sec > 5.0f) {
      urgency += std::min(0.25f, (out.prosody.est_syllables_per_sec - 5.0f) * 0.08f);
    }
    if (out.prosody.pitch_hz_p50 > 240.0f) {
      urgency += std::min(0.20f, (out.prosody.pitch_hz_p50 - 240.0f) / 180.0f * 0.20f);
    }
    if (out.prosody.pitch_range_semitones > 10.0f) {
      urgency += std::min(0.15f, (out.prosody.pitch_range_semitones - 10.0f) * 0.02f);
    }
    if (out.vad.speech_peak_dbfs > -10.0f && out.vad.has_speech) {
      urgency += std::min(0.15f, (out.vad.speech_peak_dbfs + 10.0f) * 0.02f);
    }
    if (out.routing.impulsive_transient_detected) urgency += 0.35f;
    if (out.routing.narrowband_alarm_tone_detected) urgency += 0.75f;
    urgency = std::max(urgency, max_ast_hazard_prob);
    out.prosody.urgency_hint = std::clamp(urgency, 0.0f, 1.0f);

    // Pass 8: Pre-Encode Audio Decision Graph (AudioRoutingDecision).
    const bool has_hazard =
        (max_ast_hazard_prob >= 0.65f) ||
        out.routing.narrowband_alarm_tone_detected ||
        (out.routing.impulsive_transient_detected && out.peak_dbfs > -4.0f);

    if (has_hazard) {
      out.routing.action = AudioRouteAction::PriorityHazard;
    } else if (out.near_silent || (!out.vad.has_speech && out.peak_dbfs < -42.0f)) {
      out.routing.action = AudioRouteAction::SkipSilence;
    } else if (out.clipped_sample_ratio >= 0.005f ||
               (out.vad.has_speech && out.vad.snr_db < 8.0f && out.vad.noise_floor_dbfs > -35.0f)) {
      out.routing.action = AudioRouteAction::WarnLowSnrOrClipped;
    } else if (out.vad.has_speech && out.rms_dbfs < -34.0f && out.vad.snr_db >= 14.0f) {
      out.routing.action = AudioRouteAction::NormalizeGainAndEncode;
      const float desired_db = -20.0f - out.rms_dbfs;
      const float max_no_clip_db = std::max(0.0f, -1.0f - out.peak_dbfs);
      out.routing.recommend_gain_db = std::clamp(std::min(desired_db, max_no_clip_db), 0.0f, 18.0f);
    } else if (out.vad.has_speech && out.vad.trim_savings_ratio >= 0.25f) {
      out.routing.action = AudioRouteAction::TrimAndEncode;
    } else {
      out.routing.action = AudioRouteAction::EncodeNormal;
    }

    return out;
  }

  // Legacy compact audio chunk header (100% backwards-compatible & untouched).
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

  // Opt-in grounded audio header with adaptive VAD, prosody, routing & valley splits.
  [[nodiscard]] static std::string format_grounded_audio_header(
      uint32_t chunk_1based,
      uint32_t total_chunks,
      int64_t start_ms,
      int64_t end_ms,
      const AudioStreamFacts& f) {
    const double s0 = std::max(0.0, static_cast<double>(start_ms) / 1000.0);
    const double s1 = std::max(s0, static_cast<double>(end_ms) / 1000.0);
    const auto route_s = audio_route_action_str(f.routing.action);
    char buf[256];
    std::snprintf(
        buf, sizeof(buf),
        "[audio=%u/%u t=%04.1fs-%04.1fs route=%.*s snr=%.0fdB",
        std::max<uint32_t>(1u, chunk_1based),
        std::max<uint32_t>(std::max<uint32_t>(1u, chunk_1based), total_chunks),
        s0, s1,
        static_cast<int>(route_s.size()), route_s.data(),
        static_cast<double>(f.vad.snr_db));
    std::string out(buf);

    bool ast_says_nonspeech = false;
    if (!f.pure_speech_only && !f.ast_events.empty()) {
      ast_says_nonspeech = true;
      for (const auto& ev : f.ast_events) {
        if (kps::keel::ast::AstAudioTagger::is_speech_core_label(ev.label) && ev.prob >= 0.25f) {
          ast_says_nonspeech = false;
          break;
        }
      }
    }

    if (f.vad.has_speech && !ast_says_nonspeech) {
      std::snprintf(
          buf, sizeof(buf), " speech=%.2fs-%.2fs",
          static_cast<double>(f.vad.speech_start_ms) / 1000.0,
          static_cast<double>(f.vad.speech_end_ms) / 1000.0);
      out += buf;
    }
    if (f.routing.recommend_gain_db > 0.5f) {
      std::snprintf(buf, sizeof(buf), " gain=+%.1fdB", static_cast<double>(f.routing.recommend_gain_db));
      out += buf;
    }
    if (f.prosody.pitch_hz_p50 > 0.0f) {
      const auto pc = pitch_contour_str(f.prosody.pitch_contour);
      std::snprintf(
          buf, sizeof(buf), " f0=%.0fHz(%.*s)",
          static_cast<double>(f.prosody.pitch_hz_p50),
          static_cast<int>(pc.size()), pc.data());
      out += buf;
    }
    if (f.prosody.est_syllables_per_sec > 0.0f) {
      std::snprintf(buf, sizeof(buf), " rate=%.1fsyl/s",
                    static_cast<double>(f.prosody.est_syllables_per_sec));
      out += buf;
    }
    if (f.prosody.turn_complete_hint) {
      out += " turn_complete=1";
    }
    if (f.routing.narrowband_alarm_tone_detected) {
      std::snprintf(buf, sizeof(buf), " alarm_hz=%.0f",
                    static_cast<double>(f.routing.alarm_tone_peak_hz));
      out += buf;
    }
    if (f.routing.impulsive_transient_detected) {
      out += " impulsive=1";
    }
    if (!f.split_valley_hints_ms.empty()) {
      out += " splits=";
      const size_t ns = std::min<size_t>(f.split_valley_hints_ms.size(), 4u);
      for (size_t i = 0u; i < ns; ++i) {
        if (i > 0u) out.push_back(',');
        std::snprintf(buf, sizeof(buf), "%.2fs",
                      static_cast<double>(f.split_valley_hints_ms[i]) / 1000.0);
        out += buf;
      }
    }
    if (!f.pure_speech_only && !f.ast_events.empty()) {
      out += " events=\"";
      const size_t n = std::min<size_t>(f.ast_events.size(), 4u);
      for (size_t i = 0u; i < n; ++i) {
        if (i > 0u) out += ", ";
        std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(f.ast_events[i].prob));
        out += f.ast_events[i].label + " (" + buf + ")";
      }
      out.push_back('"');
    } else if (f.near_silent || f.routing.action == AudioRouteAction::SkipSilence) {
      out += " events=\"silence / no audible sound\"";
    }
    out.push_back(']');
    return out;
  }

  // Zero-dependency compact JSON summary for structured audio routing / telemetry.
  [[nodiscard]] static std::string format_audio_summary_json(const AudioStreamFacts& f) {
    const int64_t dur_ms = static_cast<int64_t>(std::llround(f.duration_s * 1000.0));
    const std::string hdr = format_grounded_audio_header(1u, 1u, 0, dur_ms, f);
    const auto route_s = audio_route_action_str(f.routing.action);
    const auto pc_s = pitch_contour_str(f.prosody.pitch_contour);
    char buf[2048];
    std::string j = "{\"schema\":\"kps-biweave-audio-determinist-v1\"";
    j += ",\"fact_header\":\"" + detail::escape_json_str(hdr) + "\"";
    std::snprintf(
        buf, sizeof(buf),
        ",\"duration_s\":%.3f,\"rms_dbfs\":%.2f,\"peak_dbfs\":%.2f,\"clipped_sample_ratio\":%.5f,"
        "\"route_action\":\"%.*s\",\"recommend_gain_db\":%.2f,"
        "\"impulsive_transient_detected\":%s,\"narrowband_alarm_tone_detected\":%s,"
        "\"alarm_tone_peak_hz\":%.1f,"
        "\"noise_floor_dbfs\":%.2f,\"speech_peak_dbfs\":%.2f,\"snr_db\":%.2f,"
        "\"adaptive_vad_thresh_dbfs\":%.2f,\"zcr_mean\":%.4f,\"speech_band_energy_ratio\":%.4f,"
        "\"adaptive_voice_ratio\":%.4f,\"has_speech\":%s,"
        "\"speech_start_ms\":%lld,\"speech_end_ms\":%lld,\"trim_savings_ratio\":%.4f,"
        "\"pitch_hz_p50\":%.2f,\"pitch_range_semitones\":%.2f,\"pitch_end_slope_st\":%.2f,"
        "\"pitch_contour\":\"%.*s\",\"est_syllables_per_sec\":%.2f,"
        "\"longest_pause_ms\":%lld,\"trailing_silence_ms\":%lld,"
        "\"turn_complete_hint\":%s,\"urgency_hint\":%.3f,\"split_valley_hints_ms\":[",
        f.duration_s,
        static_cast<double>(f.rms_dbfs),
        static_cast<double>(f.peak_dbfs),
        static_cast<double>(f.clipped_sample_ratio),
        static_cast<int>(route_s.size()), route_s.data(),
        static_cast<double>(f.routing.recommend_gain_db),
        f.routing.impulsive_transient_detected ? "true" : "false",
        f.routing.narrowband_alarm_tone_detected ? "true" : "false",
        static_cast<double>(f.routing.alarm_tone_peak_hz),
        static_cast<double>(f.vad.noise_floor_dbfs),
        static_cast<double>(f.vad.speech_peak_dbfs),
        static_cast<double>(f.vad.snr_db),
        static_cast<double>(f.vad.adaptive_vad_thresh_dbfs),
        static_cast<double>(f.vad.zcr_mean),
        static_cast<double>(f.vad.speech_band_energy_ratio),
        static_cast<double>(f.vad.adaptive_voice_ratio),
        f.vad.has_speech ? "true" : "false",
        static_cast<long long>(f.vad.speech_start_ms),
        static_cast<long long>(f.vad.speech_end_ms),
        static_cast<double>(f.vad.trim_savings_ratio),
        static_cast<double>(f.prosody.pitch_hz_p50),
        static_cast<double>(f.prosody.pitch_range_semitones),
        static_cast<double>(f.prosody.pitch_end_slope_st),
        static_cast<int>(pc_s.size()), pc_s.data(),
        static_cast<double>(f.prosody.est_syllables_per_sec),
        static_cast<long long>(f.prosody.longest_pause_ms),
        static_cast<long long>(f.prosody.trailing_silence_ms),
        f.prosody.turn_complete_hint ? "true" : "false",
        static_cast<double>(f.prosody.urgency_hint));
    j += buf;
    for (size_t i = 0u; i < f.split_valley_hints_ms.size(); ++i) {
      if (i > 0u) j.push_back(',');
      j += std::to_string(f.split_valley_hints_ms[i]);
    }
    j += "]}";
    return j;
  }
};

// ---------------------------------------------------------------------------
// Determinist 4a: VideoKeyframeMotionDeterminist (Scene Cuts, 3x3 Motion Zones & FG Color)
// ---------------------------------------------------------------------------
struct VideoKeyframeMotionDeterminist {
  [[nodiscard]] static constexpr MotionLevel classify_motion(float l1) noexcept {
    if (l1 >= 0.150f) return MotionLevel::High;
    if (l1 >= 0.055f) return MotionLevel::Moderate;
    if (l1 >= 0.015f) return MotionLevel::Low;
    return MotionLevel::Static;
  }

  [[nodiscard]] static VideoSceneGraphFacts analyze_clip(
      const kps::keel::biweave_vision::PreprocessedBiweaveClip& clip) {
    VideoSceneGraphFacts sg{};
    if (clip.grid_t <= 0 || clip.grid_h <= 0 || clip.grid_w <= 0) return sg;
    const int32_t T = clip.grid_t;
    const int32_t GH = clip.grid_h;
    const int32_t GW = clip.grid_w;
    const int32_t ms = (clip.merged_h > 0 && GH / clip.merged_h > 0) ? (GH / clip.merged_h) : 2;
    const int32_t MH = clip.merged_h > 0 ? clip.merged_h : (GH / ms);
    const int32_t MW = clip.merged_w > 0 ? clip.merged_w : (GW / ms);
    const size_t patches_per_pair = static_cast<size_t>(GH) * static_cast<size_t>(GW);
    const bool has_3d =
        (clip.patches_3d_f32.size() >= static_cast<size_t>(T) * patches_per_pair * 1536u);
    const bool has_2d =
        (!has_3d && clip.patches_2d_f32.size() >= static_cast<size_t>(T) * patches_per_pair * 768u);
    if (!has_3d && !has_2d) return sg;

    sg.pairs.reserve(static_cast<size_t>(T));
    std::vector<float> prev_t1_luma(patches_per_pair, 0.0f);
    float total_motion = 0.0f;
    float peak_motion = -1.0f;

    static constexpr std::array<size_t, 16> kSampleIdx = {
        18u, 22u, 26u, 30u, 82u, 86u, 90u, 94u,
        146u, 150u, 154u, 158u, 210u, 214u, 218u, 222u};

    for (int32_t t = 0; t < T; ++t) {
      VideoPairVisualFacts pf{};
      pf.pair_1based = static_cast<uint32_t>(t + 1);
      double sum_intra = 0.0;
      double sum_inter = 0.0;
      std::array<double, 9> zone_energy{};
      std::array<uint32_t, 9> zone_counts{};
      std::array<uint32_t, 12> fg_hist{};
      std::array<uint32_t, 12> all_hist{};

      size_t local_patch_idx = 0u;
      for (int32_t bh = 0; bh < MH; ++bh) {
        for (int32_t bw = 0; bw < MW; ++bw) {
          for (int32_t mh = 0; mh < ms; ++mh) {
            const int32_t gy = bh * ms + mh;
            for (int32_t mw = 0; mw < ms; ++mw) {
              const int32_t gx = bw * ms + mw;
              const size_t spatial_idx =
                  static_cast<size_t>(gy) * static_cast<size_t>(GW) + static_cast<size_t>(gx);
              const size_t global_patch =
                  static_cast<size_t>(t) * patches_per_pair + local_patch_idx++;

              float r0 = 0.0f, g0 = 0.0f, b0 = 0.0f;
              float r1 = 0.0f, g1 = 0.0f, b1 = 0.0f;
              if (has_3d) {
                const float* p = clip.patches_3d_f32.data() + global_patch * 1536u;
                for (size_t si : kSampleIdx) {
                  r0 += std::clamp(0.5f * p[0u * 512u + si] + 0.5f, 0.0f, 1.0f);
                  r1 += std::clamp(0.5f * p[0u * 512u + 256u + si] + 0.5f, 0.0f, 1.0f);
                  g0 += std::clamp(0.5f * p[1u * 512u + si] + 0.5f, 0.0f, 1.0f);
                  g1 += std::clamp(0.5f * p[1u * 512u + 256u + si] + 0.5f, 0.0f, 1.0f);
                  b0 += std::clamp(0.5f * p[2u * 512u + si] + 0.5f, 0.0f, 1.0f);
                  b1 += std::clamp(0.5f * p[2u * 512u + 256u + si] + 0.5f, 0.0f, 1.0f);
                }
              } else {
                const float* p = clip.patches_2d_f32.data() + global_patch * 768u;
                for (size_t si : kSampleIdx) {
                  const float rv = std::clamp(0.5f * p[0u * 256u + si] + 0.5f, 0.0f, 1.0f);
                  const float gv = std::clamp(0.5f * p[1u * 256u + si] + 0.5f, 0.0f, 1.0f);
                  const float bv = std::clamp(0.5f * p[2u * 256u + si] + 0.5f, 0.0f, 1.0f);
                  r0 += rv; r1 += rv;
                  g0 += gv; g1 += gv;
                  b0 += bv; b1 += bv;
                }
              }
              constexpr float kInv16 = 1.0f / 16.0f;
              r0 *= kInv16; g0 *= kInv16; b0 *= kInv16;
              r1 *= kInv16; g1 *= kInv16; b1 *= kInv16;

              const float l0 = 0.2126f * r0 + 0.7152f * g0 + 0.0722f * b0;
              const float l1 = 0.2126f * r1 + 0.7152f * g1 + 0.0722f * b1;
              const float d_intra = std::fabs(l1 - l0);
              const float d_inter = (t > 0) ? std::fabs(l0 - prev_t1_luma[spatial_idx]) : 0.0f;
              prev_t1_luma[spatial_idx] = l1;

              sum_intra += static_cast<double>(d_intra);
              sum_inter += static_cast<double>(d_inter);

              const float cx = (static_cast<float>(gx) + 0.5f) / static_cast<float>(GW);
              const float cy = (static_cast<float>(gy) + 0.5f) / static_cast<float>(GH);
              const size_t zi = static_cast<size_t>(detail::zone_from_norm_xy(cx, cy));
              const float patch_e = std::max(d_intra, d_inter);
              zone_energy[zi] += static_cast<double>(patch_e);
              ++zone_counts[zi];

              const std::array<uint8_t, 3> rgb_u8 = {
                  detail::f32_to_u8(r1), detail::f32_to_u8(g1), detail::f32_to_u8(b1)};
              const NamedColor nc = detail::classify_rgb_fast(rgb_u8);
              ++all_hist[static_cast<size_t>(nc)];
              if (patch_e >= 0.025f) {
                ++fg_hist[static_cast<size_t>(nc)];
              }
            }
          }
        }
      }

      const double inv_n = 1.0 / static_cast<double>(std::max<size_t>(1u, patches_per_pair));
      pf.intra_pair_l1 = static_cast<float>(sum_intra * inv_n);
      pf.inter_pair_l1 = (t > 0) ? static_cast<float>(sum_inter * inv_n) : 0.0f;
      const float eff_m = std::max(pf.intra_pair_l1, pf.inter_pair_l1);
      pf.is_scene_cut = (t > 0 && pf.inter_pair_l1 >= 0.22f) || (pf.intra_pair_l1 >= 0.28f);
      if (pf.is_scene_cut) ++sg.scene_cut_count;
      pf.motion_level = classify_motion(eff_m);

      size_t best_z = 4u;
      double best_ze = -1.0;
      for (size_t z = 0u; z < 9u; ++z) {
        const double avg_ze =
            (zone_counts[z] > 0u) ? (zone_energy[z] / static_cast<double>(zone_counts[z])) : 0.0;
        if (avg_ze > best_ze) {
          best_ze = avg_ze;
          best_z = z;
        }
      }
      pf.dominant_motion_zone = static_cast<SpatialZone>(best_z);

      uint32_t moving_total = 0u;
      for (uint32_t c : fg_hist) moving_total += c;
      const auto& hist_ref = (moving_total >= 2u) ? fg_hist : all_hist;
      size_t best_c = 0u;
      for (size_t ci = 1u; ci < 12u; ++ci) {
        if (hist_ref[ci] > hist_ref[best_c]) best_c = ci;
      }
      pf.primary_fg_color = static_cast<NamedColor>(best_c);

      total_motion += eff_m;
      if (eff_m > peak_motion) {
        peak_motion = eff_m;
        sg.peak_motion_pair_1based = pf.pair_1based;
      }
      sg.pairs.push_back(pf);
    }

    sg.mean_motion_l1 = total_motion / static_cast<float>(std::max<int32_t>(1, T));
    sg.overall_motion = classify_motion(std::max(sg.mean_motion_l1, peak_motion * 0.65f));
    return sg;
  }

  [[nodiscard]] static VideoSceneGraphFacts analyze_frames(
      std::span<const kps::keel::gemma4::ImageBuffer> frames) {
    if (frames.empty()) return {};
    const auto vcfg = kps::keel::biweave_vision::BiweaveQwen4VisionConfig::ForDory2();
    const int64_t max_px = 64ll * static_cast<int64_t>(vcfg.spatial_unit_px()) *
                           static_cast<int64_t>(vcfg.spatial_unit_px());
    const auto clip = kps::keel::biweave_vision::preprocess_biweave_video_frames(frames, vcfg, max_px);
    return analyze_clip(clip);
  }
};

// ---------------------------------------------------------------------------
// Determinist 4: TemporalAvSyncDeterminist
// ---------------------------------------------------------------------------
struct TemporalAvSyncDeterminist {
  [[nodiscard]] static AvSyncFacts analyze_video(
      const kps::keel::biweave_vision::BiweaveIngestedVideo& vid) {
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
    out.scene_graph = VideoKeyframeMotionDeterminist::analyze_clip(vid.clip);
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

  [[nodiscard]] static std::string format_grounded_video_pair_header(
      uint32_t pair_1based,
      uint32_t total_pairs,
      int64_t start_ms,
      int64_t end_ms,
      int32_t merged_h,
      int32_t merged_w,
      const VideoPairVisualFacts* pf) {
    if (pf == nullptr) {
      return format_video_pair_header(pair_1based, total_pairs, start_ms, end_ms, merged_h, merged_w);
    }
    const double s0 = std::max(0.0, static_cast<double>(start_ms) / 1000.0);
    const double s1 = std::max(s0, static_cast<double>(end_ms) / 1000.0);
    const auto ml = motion_level_str(pf->motion_level);
    const auto zn = spatial_zone_str(pf->dominant_motion_zone);
    const auto fg = named_color_str(pf->primary_fg_color);
    char buf[256];
    std::snprintf(
        buf, sizeof(buf),
        "[video_pair=%u/%u t=%04.1fs-%04.1fs grid=%dx%d motion=%.*s zone=%.*s fg=%.*s%s]",
        std::max<uint32_t>(1u, pair_1based),
        std::max<uint32_t>(std::max<uint32_t>(1u, pair_1based), total_pairs),
        s0, s1, merged_h, merged_w,
        static_cast<int>(ml.size()), ml.data(),
        static_cast<int>(zn.size()), zn.data(),
        static_cast<int>(fg.size()), fg.data(),
        pf->is_scene_cut ? " cut=1" : "");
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

// ---------------------------------------------------------------------------
// Determinist 6: MultimodalDecisionGraphDeterminist (Cross-Modal Fusion & Routing)
// ---------------------------------------------------------------------------
struct MultimodalDecisionGraphDeterminist {
  [[nodiscard]] static MultimodalDecisionGraph evaluate(const MediaFacts& mf) {
    MultimodalDecisionGraph g{};
    uint32_t max_rec_vis = 0u;
    bool all_simple_primitives = (!mf.images.empty() && mf.pdf_pages.empty() && !mf.av_sync.has_value());
    float max_urgency = 0.0f;

    for (const auto& img : mf.images) {
      max_rec_vis = std::max(max_rec_vis, img.text_budget.recommended_vision_max_tokens);
      if (img.chart.kind != ChartKind::None) ++g.chart_or_diagram_count;
      if (img.geometry.layout_class == ShapeLayoutClass::TextDocument ||
          img.spatial.has_table_grid ||
          img.text_budget.est_text_line_count >= 6u) {
        ++g.dense_ocr_count;
      }
      if (!is_geometric_primitive(img.geometry.layout_class) || img.chart.kind != ChartKind::None) {
        all_simple_primitives = false;
      }
      if (img.color.primary_fg.name == NamedColor::Red && img.color.primary_fg.fg_share >= 0.25f) {
        max_urgency = std::max(max_urgency, 0.20f);
      }
    }

    for (const auto& pg : mf.pdf_pages) {
      max_rec_vis = std::max(max_rec_vis, static_cast<uint32_t>(pg.recommended_vision_max_tokens));
      if (pg.page_visual.chart.kind != ChartKind::None) ++g.chart_or_diagram_count;
      if (pg.is_scanned_image_page || pg.page_visual.spatial.has_table_grid ||
          pg.pdftotext_char_count >= 120) {
        ++g.dense_ocr_count;
      }
    }

    for (const auto& aud : mf.audio_streams) {
      if (aud.routing.action == AudioRouteAction::SkipSilence) {
        ++g.trimmable_silent_audio_streams;
      }
      max_urgency = std::max(max_urgency, aud.prosody.urgency_hint);
      if (aud.routing.action == AudioRouteAction::PriorityHazard) {
        g.hazard_detected = true;
        if (g.top_hazard_source.empty()) {
          g.top_hazard_source = aud.routing.narrowband_alarm_tone_detected
                                    ? "narrowband_alarm"
                                    : "acoustic_hazard";
        }
      }
      for (const auto& ev : aud.ast_events) {
        if (ev.is_hazard_class && ev.prob >= 0.50f) {
          g.hazard_detected = true;
          max_urgency = std::max(max_urgency, ev.prob);
          g.top_hazard_source = ev.label;
        }
      }
    }

    if (mf.av_sync.has_value()) {
      g.scene_cut_count = mf.av_sync->scene_graph.scene_cut_count;
      if (mf.av_sync->scene_graph.overall_motion == MotionLevel::High && g.hazard_detected) {
        max_urgency = std::min(1.0f, max_urgency + 0.12f);
      }
    }

    g.cross_modal_urgency = std::clamp(max_urgency, 0.0f, 1.0f);
    g.recommended_vision_max_tokens =
        (max_rec_vis > 0u) ? max_rec_vis : (all_simple_primitives ? 64u : kBiweaveTierTriage);

    if (g.hazard_detected) {
      g.priority = MultimodalRoutePriority::HazardImmediate;
      g.recommended_adaptive_loops = 2u;
    } else if (g.chart_or_diagram_count > 0u || g.dense_ocr_count > 0u) {
      g.priority = MultimodalRoutePriority::HighDetailOcrChart;
      g.recommended_adaptive_loops = (g.chart_or_diagram_count > 0u && g.dense_ocr_count > 0u) ? 4u : 3u;
    } else if (!mf.audio_streams.empty() &&
               g.trimmable_silent_audio_streams == mf.audio_streams.size() &&
               mf.images.empty() && mf.pdf_pages.empty()) {
      g.priority = MultimodalRoutePriority::SilentAudioTrimmed;
      g.recommended_adaptive_loops = 1u;
    } else if (all_simple_primitives && mf.audio_streams.empty()) {
      g.priority = MultimodalRoutePriority::FastLowTier;
      g.recommended_adaptive_loops = 1u;
    } else {
      g.priority = MultimodalRoutePriority::Standard;
      g.recommended_adaptive_loops = (g.scene_cut_count >= 2u) ? 3u : 2u;
    }
    return g;
  }

  [[nodiscard]] static std::string format_grounded_header(const MultimodalDecisionGraph& g) {
    const auto pr = multimodal_route_priority_str(g.priority);
    char buf[256];
    std::snprintf(
        buf, sizeof(buf),
        "[mm_graph priority=%.*s vis_tier=%u loops=%u charts=%u ocr=%u silent_skip=%u cuts=%u urgency=%.2f%s]",
        static_cast<int>(pr.size()), pr.data(),
        g.recommended_vision_max_tokens,
        g.recommended_adaptive_loops,
        g.chart_or_diagram_count,
        g.dense_ocr_count,
        g.trimmable_silent_audio_streams,
        g.scene_cut_count,
        static_cast<double>(g.cross_modal_urgency),
        g.hazard_detected ? " hazard=1" : "");
    return std::string(buf);
  }

  [[nodiscard]] static std::string format_summary_json(const MultimodalDecisionGraph& g) {
    const auto pr = multimodal_route_priority_str(g.priority);
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "{\"priority\":\"%.*s\",\"hazard_detected\":%s,\"cross_modal_urgency\":%.3f,"
        "\"recommended_vision_max_tokens\":%u,\"recommended_adaptive_loops\":%u,"
        "\"chart_or_diagram_count\":%u,\"dense_ocr_count\":%u,"
        "\"trimmable_silent_audio_streams\":%u,\"scene_cut_count\":%u,\"top_hazard_source\":\"%s\"}",
        static_cast<int>(pr.size()), pr.data(),
        g.hazard_detected ? "true" : "false",
        static_cast<double>(g.cross_modal_urgency),
        g.recommended_vision_max_tokens,
        g.recommended_adaptive_loops,
        g.chart_or_diagram_count,
        g.dense_ocr_count,
        g.trimmable_silent_audio_streams,
        g.scene_cut_count,
        detail::escape_json_str(g.top_hazard_source).c_str());
    return std::string(buf);
  }
};

// ---------------------------------------------------------------------------
// Open Image Determinist: VisualZoomEscalation
// ("Not sure? Look closer, and closer again -> Still not sure? Ask a person")
//
// 100% domain-free pure image physics: uses roi_plan, valley-safe tiling strips,
// Sobel gradient/stroke/contrast/foreground-deviation tile saliency, and 4-CC
// foreground bounding boxes. Zero domain/category keywords.
// ---------------------------------------------------------------------------

struct VisualZoomCropCandidate {
  PixelRect rect{};
  float area_ratio = 1.0f;
  float saliency_score = 0.0f;
  const char* source = "center_65";
};

struct VisualZoomEscalationPlan {
  bool valid = false;
  VisualZoomCropCandidate zoom1{};
  VisualZoomCropCandidate zoom2{};
};

struct VisualZoomUncertainty {
  double conf = 0.0;
  double gap = 0.0;
  double soft_nll = 0.0;
  size_t top1_idx = 0u;
  size_t top2_idx = 0u;
};

struct VisualZoomEscalation {
  static constexpr double kConfidentProbMin = 0.88;
  static constexpr double kConfidentNllMax = 0.20;
  static constexpr double kConfidentGapMin = 0.45;
  static constexpr double kZoom1SoloConfMin = 0.92;
  static constexpr double kZoom1SoloNllMax = 0.15;
  static constexpr double kDefaultAskHumanThreshold = 0.74;
  static constexpr double kPass2PlusMinGap = 0.25;
  static constexpr double kDisagreeConfMin = 0.84;
  static constexpr double kFusionPriorEps = 0.15;

  [[nodiscard]] static VisualZoomUncertainty compute_uncertainty(
      std::span<const double> probs,
      std::optional<double> override_soft_nll = std::nullopt) noexcept {
    VisualZoomUncertainty out{};
    if (probs.empty()) return out;
    size_t i1 = 0u;
    for (size_t i = 1u; i < probs.size(); ++i) {
      if (probs[i] > probs[i1]) i1 = i;
    }
    size_t i2 = (i1 == 0u && probs.size() > 1u) ? 1u : 0u;
    for (size_t i = 0u; i < probs.size(); ++i) {
      if (i == i1) continue;
      if (probs[i] > probs[i2]) i2 = i;
    }
    const double p1 = std::clamp(probs[i1], 0.0, 1.0);
    const double p2 = (probs.size() > 1u) ? std::clamp(probs[i2], 0.0, 1.0) : 0.0;
    out.top1_idx = i1;
    out.top2_idx = i2;
    out.conf = p1;
    out.gap = std::max(0.0, p1 - p2);
    out.soft_nll = (override_soft_nll && std::isfinite(*override_soft_nll) && *override_soft_nll >= 0.0)
                       ? *override_soft_nll
                       : -std::log(std::max(p1, 1e-9));
    return out;
  }

  [[nodiscard]] static bool is_confident(double conf, double u, double gap) noexcept {
    return conf >= kConfidentProbMin && u <= kConfidentNllMax && gap >= kConfidentGapMin;
  }

  [[nodiscard]] static bool is_zoom1_solo_confident(double conf, double u) noexcept {
    return conf >= kZoom1SoloConfMin && u <= kZoom1SoloNllMax;
  }

  // Pure-physics detail-verification detector: charts, tables, and dense micro-print (<20px glyphs)
  // must verify overview guesses with a high-resolution Look-Closer zoom pass.
  [[nodiscard]] static bool requires_detail_verification(const VisualItemFacts& vf) noexcept {
    if (vf.chart.kind != ChartKind::None || vf.spatial.has_table_grid) {
      return true;
    }
    if (!vf.is_natural_photo &&
        vf.text_budget.glyph_component_count >= 14u &&
        vf.text_budget.est_glyph_height_px > 0.0f &&
        vf.text_budget.est_glyph_height_px < 20.0f) {
      return true;
    }
    return false;
  }

  // Cardinality-invariant Bayes-factor threshold: maps a reference 4-choice probability threshold
  // tau_4 to choice cardinality K >= 2 at constant Bayes factor B_4 = 3*tau_4 / (1 - tau_4)
  // against uniform chance 1/K (yielding exact tau_4 for K >= 4, ~0.810 for K=3, ~0.895 for K=2).
  [[nodiscard]] static double cardinality_calibrated_threshold(
      double base_thr_k4, size_t num_choices) noexcept {
    if (base_thr_k4 <= 0.0) return 0.0;
    if (base_thr_k4 >= 0.999) return 0.999;
    if (num_choices >= 4u) return base_thr_k4;
    const double km1 = static_cast<double>(std::max<size_t>(1u, num_choices > 0u ? num_choices - 1u : 1u));
    const double bayes_k4 = (3.0 * base_thr_k4) / std::max(1e-6, 1.0 - base_thr_k4);
    return std::max(base_thr_k4, bayes_k4 / (km1 + bayes_k4));
  }

  [[nodiscard]] static bool is_pass1_confident_for_task(
      double conf,
      double u,
      double gap,
      size_t num_choices = 4u,
      bool detail_verification = false) noexcept {
    if (!is_confident(conf, u, gap)) return false;
    const double card_min = cardinality_calibrated_threshold(0.76, num_choices);
    if (conf < card_min) return false;
    if (detail_verification) {
      const double detail_min = (num_choices <= 2u) ? 0.955 : 0.935;
      if (conf < detail_min) return false;
    }
    return true;
  }

  [[nodiscard]] static double effective_abstain_threshold(
      double base_thr_k4,
      size_t num_choices = 4u,
      bool detail_verification = false) noexcept {
    if (base_thr_k4 <= 0.0) return 0.0;
    double thr = cardinality_calibrated_threshold(base_thr_k4, num_choices);
    if (detail_verification) {
      thr = std::max(thr, (num_choices <= 2u) ? 0.895 : 0.820);
    }
    return std::clamp(thr, 0.0, 0.99);
  }

  [[nodiscard]] static bool should_ask_human(
      int32_t visual_zoom_passes,
      double conf_final,
      double gap_final,
      double eff_abstain_thr,
      bool pass1_pass2_disagree = false,
      double min_gap_override = kPass2PlusMinGap,
      double disagree_conf_override = kDisagreeConfMin) noexcept {
    if (eff_abstain_thr > 0.0 && conf_final < eff_abstain_thr) return true;
    if (visual_zoom_passes >= 2) {
      if (gap_final < min_gap_override) return true;
      if (pass1_pass2_disagree && conf_final < disagree_conf_override) return true;
    }
    return false;
  }

  [[nodiscard]] static std::vector<double> fuse_inverse_uncertainty(
      std::span<const double> p_a,
      double u_a,
      std::span<const double> p_b,
      double u_b) {
    const size_t K = p_a.size();
    if (K == 0u || p_b.size() != K) return std::vector<double>(p_a.begin(), p_a.end());
    const double wa = 1.0 / (std::max(0.0, u_a) + kFusionPriorEps);
    const double wb = 1.0 / (std::max(0.0, u_b) + kFusionPriorEps);
    std::vector<double> z(K, 0.0);
    double z_max = -1e300;
    for (size_t i = 0u; i < K; ++i) {
      const double la = std::log(std::max(p_a[i], 1e-9));
      const double lb = std::log(std::max(p_b[i], 1e-9));
      z[i] = (wa * la + wb * lb) / (wa + wb);
      if (z[i] > z_max) z_max = z[i];
    }
    double sum = 0.0;
    std::vector<double> out(K, 0.0);
    for (size_t i = 0u; i < K; ++i) {
      out[i] = std::exp(z[i] - z_max);
      sum += out[i];
    }
    if (sum > 0.0) {
      for (double& v : out) v /= sum;
    }
    return out;
  }

  [[nodiscard]] static std::vector<double> fuse_top2_duel(
      std::span<const double> p_prev,
      double u_prev,
      size_t idx_a,
      size_t idx_b,
      double duel_p_a,
      double duel_p_b,
      double u_duel) {
    const size_t K = p_prev.size();
    if (K < 2u || idx_a >= K || idx_b >= K || idx_a == idx_b) {
      return std::vector<double>(p_prev.begin(), p_prev.end());
    }
    const double pa = std::max(duel_p_a, 1e-9);
    const double pb = std::max(duel_p_b, 1e-9);
    const double mass_prev_top2 = std::max(p_prev[idx_a] + p_prev[idx_b], 1e-9);
    std::vector<double> p_duel_full(p_prev.begin(), p_prev.end());
    const double dsum = pa + pb;
    p_duel_full[idx_a] = mass_prev_top2 * (pa / dsum);
    p_duel_full[idx_b] = mass_prev_top2 * (pb / dsum);
    return fuse_inverse_uncertainty(p_prev, u_prev, p_duel_full, u_duel);
  }

  [[nodiscard]] static PixelRect clamp_and_pad_rect(
      const PixelRect& r, uint32_t W, uint32_t H, float margin_frac) noexcept {
    if (W == 0u || H == 0u) return PixelRect{0u, 0u, 0u, 0u};
    const uint32_t rw = (r.x1 > r.x0) ? (r.x1 - r.x0) : 1u;
    const uint32_t rh = (r.y1 > r.y0) ? (r.y1 - r.y0) : 1u;
    const uint32_t pad_x = static_cast<uint32_t>(std::round(static_cast<float>(rw) * margin_frac));
    const uint32_t pad_y = static_cast<uint32_t>(std::round(static_cast<float>(rh) * margin_frac));
    uint32_t x0 = (r.x0 > pad_x) ? (r.x0 - pad_x) : 0u;
    uint32_t y0 = (r.y0 > pad_y) ? (r.y0 - pad_y) : 0u;
    uint32_t x1 = std::min<uint32_t>(W, r.x1 + pad_x);
    uint32_t y1 = std::min<uint32_t>(H, r.y1 + pad_y);

    const uint32_t min_w = std::min<uint32_t>(W, std::max<uint32_t>(32u, W / 8u));
    const uint32_t min_h = std::min<uint32_t>(H, std::max<uint32_t>(32u, H / 8u));
    if (x1 <= x0 || (x1 - x0) < min_w) {
      const uint32_t cx = (x0 + x1) / 2u;
      x0 = (cx > min_w / 2u) ? (cx - min_w / 2u) : 0u;
      x1 = std::min<uint32_t>(W, x0 + min_w);
      if (x1 - x0 < min_w && x1 >= min_w) x0 = x1 - min_w;
    }
    if (y1 <= y0 || (y1 - y0) < min_h) {
      const uint32_t cy = (y0 + y1) / 2u;
      y0 = (cy > min_h / 2u) ? (cy - min_h / 2u) : 0u;
      y1 = std::min<uint32_t>(H, y0 + min_h);
      if (y1 - y0 < min_h && y1 >= min_h) y0 = y1 - min_h;
    }
    return PixelRect{x0, y0, x1, y1};
  }

  [[nodiscard]] static float rect_area_ratio(const PixelRect& r, uint32_t W, uint32_t H) noexcept {
    if (W == 0u || H == 0u || r.x1 <= r.x0 || r.y1 <= r.y0) return 0.0f;
    return static_cast<float>(static_cast<double>(r.x1 - r.x0) * static_cast<double>(r.y1 - r.y0) /
                              (static_cast<double>(W) * static_cast<double>(H)));
  }

  [[nodiscard]] static float rect_iou(const PixelRect& a, const PixelRect& b) noexcept {
    const uint32_t ix0 = std::max(a.x0, b.x0);
    const uint32_t iy0 = std::max(a.y0, b.y0);
    const uint32_t ix1 = std::min(a.x1, b.x1);
    const uint32_t iy1 = std::min(a.y1, b.y1);
    if (ix1 <= ix0 || iy1 <= iy0) return 0.0f;
    const double inter = static_cast<double>(ix1 - ix0) * static_cast<double>(iy1 - iy0);
    const double aa = (a.x1 > a.x0 && a.y1 > a.y0)
                          ? static_cast<double>(a.x1 - a.x0) * static_cast<double>(a.y1 - a.y0)
                          : 0.0;
    const double ab = (b.x1 > b.x0 && b.y1 > b.y0)
                          ? static_cast<double>(b.x1 - b.x0) * static_cast<double>(b.y1 - b.y0)
                          : 0.0;
    const double uni = aa + ab - inter;
    return (uni > 0.0) ? static_cast<float>(inter / uni) : 0.0f;
  }

  // Domain-free pure-physics 2-stage crop planner (Zoom 1 + distinct Zoom 2).
  [[nodiscard]] static VisualZoomEscalationPlan plan_visual_zoom_crops(
      const kps::keel::gemma4::ImageBuffer& img,
      const VisualItemFacts& vfacts) {
    VisualZoomEscalationPlan plan{};
    const uint32_t W = img.width;
    const uint32_t H = img.height;
    if (W < 4u || H < 4u ||
        img.rgb_f32.size() < static_cast<size_t>(W) * static_cast<size_t>(H) * 3u) {
      return plan;
    }

    // Build an 8x8 deterministic tile saliency grid combining local luminance gradient
    // (edge/stroke density) and RGB deviation from the image background color.
    constexpr uint32_t kGrid = 8u;
    std::array<float, kGrid * kGrid> tile_energy{};
    const float bg_r = static_cast<float>(vfacts.color.background_rgb[0]) / 255.0f;
    const float bg_g = static_cast<float>(vfacts.color.background_rgb[1]) / 255.0f;
    const float bg_b = static_cast<float>(vfacts.color.background_rgb[2]) / 255.0f;
    const uint32_t step_x = std::max<uint32_t>(1u, W / 256u);
    const uint32_t step_y = std::max<uint32_t>(1u, H / 256u);

    auto luma_at = [&](uint32_t x, uint32_t y) noexcept -> float {
      const size_t off = (static_cast<size_t>(y) * static_cast<size_t>(W) + x) * 3u;
      return 0.2126f * img.rgb_f32[off] + 0.7152f * img.rgb_f32[off + 1u] +
             0.0722f * img.rgb_f32[off + 2u];
    };

    for (uint32_t ty = 0u; ty < kGrid; ++ty) {
      const uint32_t y0 = (ty * H) / kGrid;
      const uint32_t y1 = std::max(y0 + 1u, ((ty + 1u) * H) / kGrid);
      for (uint32_t tx = 0u; tx < kGrid; ++tx) {
        const uint32_t x0 = (tx * W) / kGrid;
        const uint32_t x1 = std::max(x0 + 1u, ((tx + 1u) * W) / kGrid);
        double acc_grad = 0.0;
        double acc_dev = 0.0;
        uint32_t cnt = 0u;
        for (uint32_t y = y0; y < y1; y += step_y) {
          const uint32_t yn = std::min(H - 1u, y + step_y);
          for (uint32_t x = x0; x < x1; x += step_x) {
            const uint32_t xn = std::min(W - 1u, x + step_x);
            const size_t off = (static_cast<size_t>(y) * static_cast<size_t>(W) + x) * 3u;
            const float r = img.rgb_f32[off];
            const float g = img.rgb_f32[off + 1u];
            const float b = img.rgb_f32[off + 2u];
            const float yc = 0.2126f * r + 0.7152f * g + 0.0722f * b;
            const float gx = std::fabs(luma_at(xn, y) - yc);
            const float gy = std::fabs(luma_at(x, yn) - yc);
            const float dev = std::fabs(r - bg_r) + std::fabs(g - bg_g) + std::fabs(b - bg_b);
            acc_grad += static_cast<double>(gx + gy);
            acc_dev += static_cast<double>(dev) * 0.35;
            ++cnt;
          }
        }
        tile_energy[ty * kGrid + tx] =
            (cnt > 0u) ? static_cast<float>((acc_grad + acc_dev) / static_cast<double>(cnt)) : 0.0f;
      }
    }

    auto rect_energy = [&](const PixelRect& r) noexcept -> float {
      double acc = 0.0;
      uint32_t cnt = 0u;
      for (uint32_t ty = 0u; ty < kGrid; ++ty) {
        const uint32_t cy = ((ty * 2u + 1u) * H) / (2u * kGrid);
        if (cy < r.y0 || cy >= r.y1) continue;
        for (uint32_t tx = 0u; tx < kGrid; ++tx) {
          const uint32_t cx = ((tx * 2u + 1u) * W) / (2u * kGrid);
          if (cx < r.x0 || cx >= r.x1) continue;
          acc += static_cast<double>(tile_energy[ty * kGrid + tx]);
          ++cnt;
        }
      }
      return (cnt > 0u) ? static_cast<float>(acc / static_cast<double>(cnt)) : 0.0f;
    };

    // Axis-preserving chart & table zoom planner: NEVER chop off X/Y axes, tick digits, or legends!
    if (vfacts.chart.kind != ChartKind::None) {
      const PixelRect full_raw =
          (vfacts.chart.chart_content_bbox.x1 > vfacts.chart.chart_content_bbox.x0 &&
           vfacts.chart.chart_content_bbox.y1 > vfacts.chart.chart_content_bbox.y0)
              ? vfacts.chart.chart_content_bbox
              : vfacts.geometry.foreground_bbox.value_or(PixelRect{0u, 0u, W, H});
      const PixelRect z1 = clamp_and_pad_rect(full_raw, W, H, 0.08f);
      const PixelRect axes_raw =
          (vfacts.chart.plot_axes_bbox.x1 > vfacts.chart.plot_axes_bbox.x0 &&
           vfacts.chart.plot_axes_bbox.y1 > vfacts.chart.plot_axes_bbox.y0)
              ? vfacts.chart.plot_axes_bbox
              : z1;
      const PixelRect z2 = clamp_and_pad_rect(axes_raw, W, H, 0.04f);
      plan.zoom1 = VisualZoomCropCandidate{z1, rect_area_ratio(z1, W, H), rect_energy(z1), "chart_full_frame"};
      plan.zoom2 = VisualZoomCropCandidate{z2, rect_area_ratio(z2, W, H), rect_energy(z2), "chart_plot_axes"};
      plan.valid = (plan.zoom1.rect.x1 > plan.zoom1.rect.x0 && plan.zoom1.rect.y1 > plan.zoom1.rect.y0 &&
                    plan.zoom2.rect.x1 > plan.zoom2.rect.x0 && plan.zoom2.rect.y1 > plan.zoom2.rect.y0);
      return plan;
    }

    auto grow_salient_cluster = [&](uint32_t seed_tx, uint32_t seed_ty, float thr,
                                    const PixelRect* exclude_rect) -> PixelRect {
      std::array<uint8_t, kGrid * kGrid> vis{};
      std::vector<std::pair<uint32_t, uint32_t>> q;
      q.emplace_back(seed_tx, seed_ty);
      vis[seed_ty * kGrid + seed_tx] = 1u;
      uint32_t min_tx = seed_tx, max_tx = seed_tx, min_ty = seed_ty, max_ty = seed_ty;
      for (size_t qi = 0u; qi < q.size(); ++qi) {
        const auto [cx, cy] = q[qi];
        min_tx = std::min(min_tx, cx);
        max_tx = std::max(max_tx, cx);
        min_ty = std::min(min_ty, cy);
        max_ty = std::max(max_ty, cy);
        const int dx[4] = {-1, 1, 0, 0};
        const int dy[4] = {0, 0, -1, 1};
        for (int k = 0; k < 4; ++k) {
          const int nx = static_cast<int>(cx) + dx[k];
          const int ny = static_cast<int>(cy) + dy[k];
          if (nx < 0 || ny < 0 || nx >= static_cast<int>(kGrid) || ny >= static_cast<int>(kGrid)) {
            continue;
          }
          const uint32_t ux = static_cast<uint32_t>(nx);
          const uint32_t uy = static_cast<uint32_t>(ny);
          if (vis[uy * kGrid + ux]) continue;
          if (tile_energy[uy * kGrid + ux] < thr) continue;
          if (exclude_rect != nullptr) {
            const uint32_t pcx = ((ux * 2u + 1u) * W) / (2u * kGrid);
            const uint32_t pcy = ((uy * 2u + 1u) * H) / (2u * kGrid);
            if (pcx >= exclude_rect->x0 && pcx < exclude_rect->x1 &&
                pcy >= exclude_rect->y0 && pcy < exclude_rect->y1) {
              continue;
            }
          }
          vis[uy * kGrid + ux] = 1u;
          q.emplace_back(ux, uy);
        }
      }
      const PixelRect raw{
          (min_tx * W) / kGrid,
          (min_ty * H) / kGrid,
          ((max_tx + 1u) * W) / kGrid,
          ((max_ty + 1u) * H) / kGrid,
      };
      return clamp_and_pad_rect(raw, W, H, 0.15f);
    };

    float peak_e = 0.0f;
    uint32_t peak_tx = kGrid / 2u, peak_ty = kGrid / 2u;
    std::array<float, kGrid * kGrid> sorted_e = tile_energy;
    for (uint32_t ty = 0u; ty < kGrid; ++ty) {
      for (uint32_t tx = 0u; tx < kGrid; ++tx) {
        const float e = tile_energy[ty * kGrid + tx];
        if (e > peak_e) {
          peak_e = e;
          peak_tx = tx;
          peak_ty = ty;
        }
      }
    }
    std::sort(sorted_e.begin(), sorted_e.end());
    const float med_e = sorted_e[(kGrid * kGrid) / 2u];

    // ---- Pass 2 (Zoom 1) selection ----
    bool got_z1 = false;
    // (a) ROI plan from VisualGeometryDeterminist when area < 0.85
    if (vfacts.text_budget.roi_plan.has_value()) {
      const auto& rp = *vfacts.text_budget.roi_plan;
      const PixelRect cr = clamp_and_pad_rect(rp.crop_rect, W, H, 0.08f);
      const float ar = rect_area_ratio(cr, W, H);
      if (ar > 0.01f && ar < 0.85f) {
        plan.zoom1 = VisualZoomCropCandidate{cr, ar, rect_energy(cr), "roi_plan"};
        got_z1 = true;
      }
    }
    // (b) Highest-saliency tiling strip if tiling produced strips
    if (!got_z1 && !vfacts.tiling.strip_rects.empty()) {
      float best_se = -1.0f;
      PixelRect best_sr{};
      for (const auto& sr : vfacts.tiling.strip_rects) {
        const float ar = rect_area_ratio(sr, W, H);
        if (ar <= 0.01f || ar >= 0.88f) continue;
        const float se = rect_energy(sr);
        if (se > best_se) {
          best_se = se;
          best_sr = sr;
        }
      }
      if (best_se >= 0.0f) {
        const PixelRect cr = clamp_and_pad_rect(best_sr, W, H, 0.05f);
        plan.zoom1 = VisualZoomCropCandidate{cr, rect_area_ratio(cr, W, H), best_se, "tiling_strip"};
        got_z1 = true;
      }
    }
    // (c) Peak edge/stroke/contrast saliency tile cluster (expanded 15%)
    if (!got_z1 && peak_e > 1e-4f && peak_e >= std::max(1e-4f, med_e * 1.25f)) {
      const PixelRect cr = grow_salient_cluster(peak_tx, peak_ty, peak_e * 0.45f, nullptr);
      const float ar = rect_area_ratio(cr, W, H);
      if (ar > 0.01f && ar < 0.85f) {
        plan.zoom1 = VisualZoomCropCandidate{cr, ar, peak_e, "saliency_tile"};
        got_z1 = true;
      }
    }
    // (d) Tight bounding box around 4-CC foreground components (with 15% padding)
    if (!got_z1 && !vfacts.spatial.objects.empty()) {
      uint32_t ux0 = W, uy0 = H, ux1 = 0u, uy1 = 0u;
      for (const auto& obj : vfacts.spatial.objects) {
        if (obj.bbox.x1 > obj.bbox.x0 && obj.bbox.y1 > obj.bbox.y0) {
          ux0 = std::min(ux0, obj.bbox.x0);
          uy0 = std::min(uy0, obj.bbox.y0);
          ux1 = std::max(ux1, obj.bbox.x1);
          uy1 = std::max(uy1, obj.bbox.y1);
        }
      }
      if (ux1 > ux0 && uy1 > uy0) {
        const PixelRect cr = clamp_and_pad_rect(PixelRect{ux0, uy0, ux1, uy1}, W, H, 0.15f);
        const float ar = rect_area_ratio(cr, W, H);
        if (ar > 0.01f && ar < 0.85f) {
          plan.zoom1 = VisualZoomCropCandidate{cr, ar, rect_energy(cr), "fg_bbox"};
          got_z1 = true;
        }
      }
    }
    // (e) Fallback: centered 65% crop
    if (!got_z1) {
      const PixelRect cr{
          static_cast<uint32_t>(std::round(static_cast<double>(W) * 0.175)),
          static_cast<uint32_t>(std::round(static_cast<double>(H) * 0.175)),
          static_cast<uint32_t>(std::round(static_cast<double>(W) * 0.825)),
          static_cast<uint32_t>(std::round(static_cast<double>(H) * 0.825)),
      };
      const PixelRect safe_cr = clamp_and_pad_rect(cr, W, H, 0.0f);
      plan.zoom1 = VisualZoomCropCandidate{safe_cr, rect_area_ratio(safe_cr, W, H), rect_energy(safe_cr), "center_65"};
    }

    // ---- Pass 3 (Zoom 2) selection — distinct from Zoom 1 ----
    bool got_z2 = false;
    float peak2_e = 0.0f;
    uint32_t peak2_tx = 0u, peak2_ty = 0u;
    for (uint32_t ty = 0u; ty < kGrid; ++ty) {
      const uint32_t cy = ((ty * 2u + 1u) * H) / (2u * kGrid);
      for (uint32_t tx = 0u; tx < kGrid; ++tx) {
        const uint32_t cx = ((tx * 2u + 1u) * W) / (2u * kGrid);
        if (cx >= plan.zoom1.rect.x0 && cx < plan.zoom1.rect.x1 &&
            cy >= plan.zoom1.rect.y0 && cy < plan.zoom1.rect.y1) {
          continue;
        }
        const float e = tile_energy[ty * kGrid + tx];
        if (e > peak2_e) {
          peak2_e = e;
          peak2_tx = tx;
          peak2_ty = ty;
        }
      }
    }
    if (peak_e > 1e-4f && peak2_e >= peak_e * 0.60f) {
      const PixelRect cr2 = grow_salient_cluster(peak2_tx, peak2_ty, peak2_e * 0.45f, &plan.zoom1.rect);
      if (rect_iou(plan.zoom1.rect, cr2) < 0.35f) {
        plan.zoom2 = VisualZoomCropCandidate{cr2, rect_area_ratio(cr2, W, H), peak2_e, "secondary_saliency"};
        got_z2 = true;
      }
    }
    if (!got_z2) {
      // Tighter 50%-linear detail sub-crop inside zoom1 centered on peak edge/stroke density inside zoom1.
      const PixelRect& r1 = plan.zoom1.rect;
      const uint32_t w1 = std::max<uint32_t>(1u, r1.x1 - r1.x0);
      const uint32_t h1 = std::max<uint32_t>(1u, r1.y1 - r1.y0);
      uint32_t best_x = r1.x0 + w1 / 2u;
      uint32_t best_y = r1.y0 + h1 / 2u;
      float best_e = -1.0f;
      for (uint32_t ty = 0u; ty < kGrid; ++ty) {
        const uint32_t cy = ((ty * 2u + 1u) * H) / (2u * kGrid);
        if (cy < r1.y0 || cy >= r1.y1) continue;
        for (uint32_t tx = 0u; tx < kGrid; ++tx) {
          const uint32_t cx = ((tx * 2u + 1u) * W) / (2u * kGrid);
          if (cx < r1.x0 || cx >= r1.x1) continue;
          if (tile_energy[ty * kGrid + tx] > best_e) {
            best_e = tile_energy[ty * kGrid + tx];
            best_x = cx;
            best_y = cy;
          }
        }
      }
      const uint32_t w2 = std::max<uint32_t>(std::min<uint32_t>(W, 32u), w1 / 2u);
      const uint32_t h2 = std::max<uint32_t>(std::min<uint32_t>(H, 32u), h1 / 2u);
      uint32_t x0 = (best_x > w2 / 2u) ? (best_x - w2 / 2u) : 0u;
      uint32_t y0 = (best_y > h2 / 2u) ? (best_y - h2 / 2u) : 0u;
      x0 = std::clamp<uint32_t>(x0, r1.x0, (r1.x1 > w2) ? (r1.x1 - w2) : r1.x0);
      y0 = std::clamp<uint32_t>(y0, r1.y0, (r1.y1 > h2) ? (r1.y1 - h2) : r1.y0);
      const uint32_t x1 = std::min<uint32_t>(W, x0 + w2);
      const uint32_t y1 = std::min<uint32_t>(H, y0 + h2);
      const PixelRect cr2{x0, y0, x1, y1};
      plan.zoom2 = VisualZoomCropCandidate{cr2, rect_area_ratio(cr2, W, H), std::max(0.0f, best_e), "tight_subcrop"};
    }

    plan.valid = (plan.zoom1.rect.x1 > plan.zoom1.rect.x0 && plan.zoom1.rect.y1 > plan.zoom1.rect.y0 &&
                  plan.zoom2.rect.x1 > plan.zoom2.rect.x0 && plan.zoom2.rect.y1 > plan.zoom2.rect.y0);
    return plan;
  }
};

}  // namespace kps::serve::tetractys
