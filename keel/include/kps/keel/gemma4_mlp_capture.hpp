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

namespace kps::keel::gemma4 {

struct Gemma4MlpCaptureOptions {
  std::filesystem::path new_directory;
  int32_t layer = -1;
  uint32_t max_rows = 0;
};

// Offline calibration only. No request text, tokens, or logits are stored.
class Gemma4MlpCapture {
 public:
  static constexpr uint32_t kMaxRows = 4096;

  bool open(const Gemma4MlpCaptureOptions& opts, uint32_t hidden, uint32_t ffn,
            std::string_view model_sha, std::string& err) {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4u);
    if (opts.layer < 0 || opts.max_rows == 0 || opts.max_rows > kMaxRows ||
        opts.new_directory.empty() || hidden == 0 || ffn == 0 ||
        model_sha.size() != 64 || model_sha.find_first_not_of("0123456789abcdef") != std::string_view::npos) {
      err = "Gemma4 MLP capture requires a layer, a new directory, 1..4096 rows, and model provenance";
      return false;
    }
    dir_ = opts.new_directory;
    std::error_code ec;
    if (!std::filesystem::create_directory(dir_, ec)) {
      err = "Gemma4 MLP capture could not create a fresh output directory";
      return false;
    }
    layer_ = opts.layer;
    max_rows_ = opts.max_rows;
    hidden_ = hidden;
    ffn_ = ffn;
    model_sha_ = model_sha;
    gate_up_.open(dir_ / "gate_up.f32", std::ios::binary);
    down_.open(dir_ / "down.f32", std::ios::binary);
    if (!gate_up_ || !down_) {
      err = "Gemma4 MLP capture could not open binary outputs";
      return false;
    }
    return write_manifest(err);
  }

  [[nodiscard]] uint32_t take(int32_t layer, uint32_t available) const noexcept {
    return layer == layer_ ? std::min(available, max_rows_ - rows_) : 0u;
  }

  bool append(std::span<const float> gate, std::span<const float> down, uint32_t rows,
              std::string& err) {
    if (rows == 0 || rows > max_rows_ - rows_ ||
        gate.size() != static_cast<size_t>(rows) * hidden_ ||
        down.size() != static_cast<size_t>(rows) * ffn_ ||
        !std::all_of(gate.begin(), gate.end(), [](float v) { return std::isfinite(v); }) ||
        !std::all_of(down.begin(), down.end(), [](float v) { return std::isfinite(v); })) {
      err = "Gemma4 MLP capture received invalid activation rows";
      return false;
    }
    gate_up_.write(reinterpret_cast<const char*>(gate.data()),
                   static_cast<std::streamsize>(gate.size_bytes()));
    down_.write(reinterpret_cast<const char*>(down.data()),
                static_cast<std::streamsize>(down.size_bytes()));
    gate_up_.flush();
    down_.flush();
    if (!gate_up_ || !down_) {
      err = "Gemma4 MLP capture could not write paired activation rows";
      return false;
    }
    rows_ += rows;
    return write_manifest(err);
  }

 private:
  bool write_manifest(std::string& err) const {
    const auto staging = dir_ / "manifest.json.partial";
    std::ofstream out(staging);
    out << "{\n"
        << "  \"format\": \"gemma4-mlp-activation-f32le-v1\",\n"
        << "  \"source_archive_fingerprint_sha256\": \"" << model_sha_ << "\",\n"
        << "  \"layer\": " << layer_ << ",\n"
        << "  \"rows\": " << rows_ << ",\n"
        << "  \"max_rows\": " << max_rows_ << ",\n"
        << "  \"gate_up\": {\"file\": \"gate_up.f32\", \"width\": " << hidden_
        << ", \"tap\": \"pre_ffn_rmsnorm\"},\n"
        << "  \"down\": {\"file\": \"down.f32\", \"width\": " << ffn_
        << ", \"tap\": \"post_geglu\"}\n}\n";
    out.close();
    std::error_code ec;
    if (out) std::filesystem::rename(staging, dir_ / "manifest.json", ec);
    if (!out || ec) {
      err = "Gemma4 MLP capture could not publish the activation manifest";
      return false;
    }
    return true;
  }

  std::filesystem::path dir_;
  std::string model_sha_;
  std::ofstream gate_up_, down_;
  int32_t layer_ = -1;
  uint32_t max_rows_ = 0, rows_ = 0, hidden_ = 0, ffn_ = 0;
};

}  // namespace kps::keel::gemma4
