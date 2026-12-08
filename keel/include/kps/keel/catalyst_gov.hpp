// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Clean-Room Catalyst-Gov Strix Halo (gfx1151) Telemetry & Thermal Governor.
//
// Zero-privilege, zero-dependency Linux sysfs reader for AMD APU/iGPU hwmon & DRM
// telemetry (temperature, PPT package power, SCLK frequency, GPU utilization).
// Supports an injectable sysfs root so all parsing paths are unit-tested on any host.

#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>

namespace kps::keel::catalyst {

struct CatalystGovSample {
  bool valid = false;
  double temp_c = 0.0;
  double power_w = 0.0;
  int32_t sclk_mhz = 0;
  int32_t gpu_busy_pct = 0;
  std::string card_path{};
  std::string hwmon_path{};
};

class CatalystGov {
 public:
  explicit CatalystGov(std::string sysfs_drm_root = "/sys/class/drm")
      : sysfs_drm_root_(std::move(sysfs_drm_root)) {
    discover();
  }

  [[nodiscard]] bool available() const noexcept { return discovered_; }
  [[nodiscard]] const std::string& card_device_path() const noexcept { return card_dev_path_; }
  [[nodiscard]] const std::string& hwmon_path() const noexcept { return hwmon_path_; }

  [[nodiscard]] CatalystGovSample sample() const noexcept {
    CatalystGovSample out{};
    if (!discovered_) return out;
    out.card_path = card_dev_path_;
    out.hwmon_path = hwmon_path_;

    const auto t_mc = read_i64(hwmon_path_ + "/temp1_input");
    const auto p_uw = read_i64(hwmon_path_ + "/power1_average");
    const auto f_hz = read_i64(hwmon_path_ + "/freq1_input");
    const auto busy = read_i64(card_dev_path_ + "/gpu_busy_percent");

    if (!t_mc && !p_uw && !f_hz && !busy) return out;
    out.valid = true;
    if (t_mc) out.temp_c = static_cast<double>(*t_mc) / 1000.0;
    if (p_uw) out.power_w = static_cast<double>(*p_uw) / 1000000.0;
    if (f_hz) out.sclk_mhz = static_cast<int32_t>(*f_hz / 1000000LL);
    if (busy) out.gpu_busy_pct = static_cast<int32_t>(*busy);
    return out;
  }

  [[nodiscard]] static std::string format_sample(const CatalystGovSample& s) {
    char buf[192];
    if (!s.valid) {
      std::snprintf(buf, sizeof(buf), "CATALYST_GOV unavailable=1");
      return std::string(buf);
    }
    std::snprintf(buf, sizeof(buf),
                  "CATALYST_GOV temp_c=%.1f power_w=%.1f sclk_mhz=%d busy_pct=%d",
                  s.temp_c, s.power_w, s.sclk_mhz, s.gpu_busy_pct);
    return std::string(buf);
  }

  // Returns true when SCLK has decayed well below active compute clocks while idle
  // (e.g., 600 MHz vs 2700+ MHz peak on Strix Halo), indicating a keep-warm pulse
  // or warmup hint is helpful before latency-sensitive prefill/TTFT turns.
  [[nodiscard]] static bool is_clock_decayed(
      const CatalystGovSample& s,
      int32_t floor_mhz = 1200) noexcept {
    return s.valid && s.sclk_mhz > 0 && s.sclk_mhz < floor_mhz;
  }

 private:
  static std::optional<int64_t> read_i64(const std::string& path) noexcept {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return std::nullopt;
    int64_t v = 0;
    if (!(ifs >> v)) return std::nullopt;
    return v;
  }

  static std::string read_trim(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return {};
    std::string line;
    std::getline(ifs, line);
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
      line.pop_back();
    }
    return line;
  }

  void discover() noexcept {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(sysfs_drm_root_, ec) || !fs::is_directory(sysfs_drm_root_, ec)) return;
    for (const auto& entry : fs::directory_iterator(sysfs_drm_root_, ec)) {
      if (ec) break;
      const std::string fname = entry.path().filename().string();
      if (fname.rfind("card", 0) != 0 || fname.find('-') != std::string::npos) continue;
      const fs::path dev_dir = entry.path() / "device";
      const fs::path hw_root = dev_dir / "hwmon";
      if (!fs::exists(hw_root, ec) || !fs::is_directory(hw_root, ec)) continue;
      for (const auto& hw : fs::directory_iterator(hw_root, ec)) {
        if (ec) break;
        const std::string hname = read_trim((hw.path() / "name").string());
        if (hname == "amdgpu") {
          card_dev_path_ = dev_dir.string();
          hwmon_path_ = hw.path().string();
          discovered_ = true;
          return;
        }
      }
    }
  }

  std::string sysfs_drm_root_{};
  std::string card_dev_path_{};
  std::string hwmon_path_{};
  bool discovered_ = false;
};

}  // namespace kps::keel::catalyst
