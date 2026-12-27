// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::gemma4 {

struct Gemma4MlpCaptureOptions {
  std::filesystem::path new_directory;
  int32_t layer = -1;             // -1: every decoder layer; else one layer
  uint32_t max_rows = 0;          // per layer, 1..16384
  uint32_t rows_per_stretch = 64; // at most this many rows from one stretch
};

// Offline calibration only. No request text, tokens, or logits are stored.
// Each selected layer lands in DIR/layer_{i:02}/{gate_up.f32,down.f32,manifest.json}.
class Gemma4MlpCapture {
 public:
  static constexpr uint32_t kMaxRows = 16384;

  Gemma4MlpCapture() = default;
  Gemma4MlpCapture(const Gemma4MlpCapture&) = delete;
  Gemma4MlpCapture& operator=(const Gemma4MlpCapture&) = delete;
  ~Gemma4MlpCapture() {
    std::string err;
    close(err);
  }

  bool open(const Gemma4MlpCaptureOptions& opts, uint32_t num_layers, uint32_t hidden,
            std::span<const uint32_t> ffn_per_layer, std::string_view model_sha, std::string& err) {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4u);
    if (opts.layer < -1 || (opts.layer >= 0 && static_cast<uint32_t>(opts.layer) >= num_layers) ||
        opts.max_rows == 0 || opts.max_rows > kMaxRows || opts.rows_per_stretch == 0 ||
        opts.new_directory.empty() || num_layers == 0 || hidden == 0 ||
        ffn_per_layer.size() != num_layers ||
        std::any_of(ffn_per_layer.begin(), ffn_per_layer.end(), [](uint32_t v) { return v == 0; }) ||
        model_sha.size() != 64 || model_sha.find_first_not_of("0123456789abcdef") != std::string_view::npos) {
      err = "Gemma4 MLP capture requires a fresh directory, a layer or all layers, 1..16384 rows per layer, "
            "a rows-per-stretch budget, and model provenance";
      return false;
    }
    std::error_code ec;
    if (!std::filesystem::create_directory(opts.new_directory, ec)) {
      err = "Gemma4 MLP capture could not create a fresh output directory";
      return false;
    }
    dir_ = opts.new_directory;
    layer_ = opts.layer;
    max_rows_ = opts.max_rows;
    rows_per_stretch_ = opts.rows_per_stretch;
    hidden_ = hidden;
    model_sha_ = model_sha;
    layers_.resize(num_layers);
    for (uint32_t i = 0; i < num_layers; ++i) {
      if (!selected(static_cast<int32_t>(i))) continue;
      LayerState& st = layers_[i];
      st.ffn = ffn_per_layer[i];
      const auto layer_dir = dir_ / layer_name(static_cast<int32_t>(i));
      if (!std::filesystem::create_directory(layer_dir, ec)) {
        err = "Gemma4 MLP capture could not create a layer output directory";
        return false;
      }
      st.gate_up.open(layer_dir / "gate_up.f32", std::ios::binary);
      st.down.open(layer_dir / "down.f32", std::ios::binary);
      if (!st.gate_up || !st.down) {
        err = "Gemma4 MLP capture could not open binary outputs";
        return false;
      }
    }
    opened_ = true;
    return true;
  }

  // Rows of one stretch to keep, as indices into the stretch. Empty keeps none.
  void pick(int32_t layer, uint32_t available, std::vector<uint32_t>& picks) const {
    picks.clear();
    if (!opened_ || !selected(layer) || available == 0) return;
    const uint32_t remaining = max_rows_ - layers_[static_cast<size_t>(layer)].rows;
    if (remaining == 0) return;
    const uint32_t count = std::min({rows_per_stretch_, remaining, available});
    if (count == available) {
      picks.resize(available);
      for (uint32_t j = 0; j < available; ++j) picks[j] = j;
      return;
    }
    if (remaining < rows_per_stretch_) {
      picks.resize(count);
      for (uint32_t j = 0; j < count; ++j) picks[j] = j;
      return;
    }
    picks.resize(count);
    for (uint32_t j = 0; j < count; ++j) picks[j] = (j * available) / count;
  }

  bool append(int32_t layer, std::span<const float> gate, std::span<const float> down, uint32_t rows,
              std::string& err) {
    if (!opened_ || !selected(layer) || rows == 0 || rows > max_rows_ - layers_[static_cast<size_t>(layer)].rows ||
        gate.size() != static_cast<size_t>(rows) * hidden_ ||
        down.size() != static_cast<size_t>(rows) * layers_[static_cast<size_t>(layer)].ffn ||
        !std::all_of(gate.begin(), gate.end(), [](float v) { return std::isfinite(v); }) ||
        !std::all_of(down.begin(), down.end(), [](float v) { return std::isfinite(v); })) {
      err = "Gemma4 MLP capture received invalid activation rows";
      return false;
    }
    LayerState& st = layers_[static_cast<size_t>(layer)];
    st.gate_up.write(reinterpret_cast<const char*>(gate.data()), static_cast<std::streamsize>(gate.size_bytes()));
    st.down.write(reinterpret_cast<const char*>(down.data()), static_cast<std::streamsize>(down.size_bytes()));
    st.gate_up.flush();
    st.down.flush();
    if (!st.gate_up || !st.down) {
      err = "Gemma4 MLP capture could not write paired activation rows";
      return false;
    }
    st.rows += rows;
    if (st.rows == max_rows_) return write_manifest(layer, err);  // filled: publish now
    return true;
  }

  // Publishes every selected layer's manifest; a layer's manifest is also written when it fills.
  bool close(std::string& err) {
    if (!opened_) return true;
    opened_ = false;
    for (size_t i = 0; i < layers_.size(); ++i) {
      if (!selected(static_cast<int32_t>(i))) continue;
      LayerState& st = layers_[i];
      st.gate_up.close();
      st.down.close();
      if (!write_manifest(static_cast<int32_t>(i), err)) return false;
    }
    return true;
  }

  [[nodiscard]] uint32_t rows_kept(int32_t layer) const noexcept {
    if (layer < 0 || static_cast<size_t>(layer) >= layers_.size()) return 0;
    return layers_[static_cast<size_t>(layer)].rows;
  }

 private:
  struct LayerState {
    uint32_t ffn = 0;
    uint32_t rows = 0;
    std::ofstream gate_up, down;
  };

  [[nodiscard]] bool selected(int32_t layer) const noexcept { return layer_ == -1 || layer_ == layer; }

  static std::string layer_name(int32_t layer) {
    const std::string num = std::to_string(layer);
    return "layer_" + (num.size() < 2 ? std::string("0") + num : num);
  }

  bool write_manifest(int32_t layer, std::string& err) const {
    const LayerState& st = layers_[static_cast<size_t>(layer)];
    const auto layer_dir = dir_ / layer_name(layer);
    const auto staging = layer_dir / "manifest.json.partial";
    std::ofstream out(staging);
    out << "{\n"
        << "  \"format\": \"gemma4-mlp-activation-f32le-v1\",\n"
        << "  \"source_archive_fingerprint_sha256\": \"" << model_sha_ << "\",\n"
        << "  \"layer\": " << layer << ",\n"
        << "  \"rows\": " << st.rows << ",\n"
        << "  \"max_rows\": " << max_rows_ << ",\n"
        << "  \"gate_up\": {\"file\": \"gate_up.f32\", \"width\": " << hidden_
        << ", \"tap\": \"pre_ffn_rmsnorm\"},\n"
        << "  \"down\": {\"file\": \"down.f32\", \"width\": " << st.ffn
        << ", \"tap\": \"post_geglu\"}\n}\n";
    out.close();
    std::error_code ec;
    if (out) std::filesystem::rename(staging, layer_dir / "manifest.json", ec);
    if (!out || ec) {
      err = "Gemma4 MLP capture could not publish the activation manifest";
      return false;
    }
    return true;
  }

  std::filesystem::path dir_;
  std::string model_sha_;
  std::vector<LayerState> layers_;
  int32_t layer_ = -1;
  uint32_t max_rows_ = 0, rows_per_stretch_ = 64, hidden_ = 0;
  bool opened_ = false;
};

}  // namespace kps::keel::gemma4
