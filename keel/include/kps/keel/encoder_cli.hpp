// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Encoder service command line. One --model begins a new service;
// --port, --pooling, --alias, --max-seq, --normalize and --gelu belong to the
// service they stand in, while --host, --device, --hsaco, --cubin,
// --cuda-device and --device-ordinal are for all. A single --model behaves
// exactly as before, whatever the order of its flags.
#pragma once

#include "kps/keel/encoder_engine.hpp"

#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::encoder {

struct EncoderServiceCli {
  std::string model_path;
  std::string alias;
  uint16_t port = 8322;
  int32_t max_seq = 0;  // 0 => model context_length (capped 8192)
  int32_t pooling_override = -1;
  int32_t l2_norm_override = -1;
  int32_t gelu_tanh_override = -1;
};

struct EncoderCli {
  std::string host{"127.0.0.1"};
  EncoderDeviceMode device = EncoderDeviceMode::Auto;
  uint32_t device_ordinal = 0;
  std::string cuda_device_spec;
  std::string hsaco_path;
  std::string cubin_path;
  bool show_help = false;
  std::vector<EncoderServiceCli> services;
};

inline bool parse_encoder_i32(std::string_view s, int32_t& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  std::string tmp(s);
  const long v = std::strtol(tmp.c_str(), &end, 10);
  if (!end || *end != '\0') return false;
  out = static_cast<int32_t>(v);
  return true;
}

inline bool parse_encoder_cli(int argc, char** argv, EncoderCli& cli, std::string& err) {
  EncoderServiceCli current;
  bool model_seen = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    auto need = [&]() -> std::string_view {
      if (i + 1 >= argc) { err = "missing value for " + std::string(arg); return {}; }
      return std::string_view(argv[++i]);
    };
    if (arg == "-h" || arg == "--help") {
      cli.show_help = true;
      return true;
    } else if (arg == "--model") {
      if (model_seen) {
        cli.services.push_back(current);
        current = EncoderServiceCli{};
      }
      model_seen = true;
      current.model_path = std::string(need());
    } else if (arg == "--host") {
      cli.host = std::string(need());
    } else if (arg == "--port") {
      int32_t v = 0;
      if (!parse_encoder_i32(need(), v) || v < 0 || v > 65535) {
        err = "invalid --port";
        return false;
      }
      current.port = static_cast<uint16_t>(v);
    } else if (arg == "--alias") {
      current.alias = std::string(need());
    } else if (arg == "--hsaco") {
      cli.hsaco_path = std::string(need());
    } else if (arg == "--cubin") {
      cli.cubin_path = std::string(need());
    } else if (arg == "--device") {
      const auto v = need();
      if (v == "auto") cli.device = EncoderDeviceMode::Auto;
      else if (v == "cpu") cli.device = EncoderDeviceMode::Cpu;
      else if (v == "aql") cli.device = EncoderDeviceMode::Aql;
      else if (v == "cuda") cli.device = EncoderDeviceMode::Cuda;
      else { err = "invalid --device: " + std::string(v); return false; }
    } else if (arg == "--device-ordinal") {
      int32_t v = 0;
      if (!parse_encoder_i32(need(), v) || v < 0) { err = "invalid --device-ordinal"; return false; }
      cli.device_ordinal = static_cast<uint32_t>(v);
    } else if (arg == "--cuda-device") {
      cli.cuda_device_spec = std::string(need());
    } else if (arg == "--max-seq") {
      int32_t v = 0;
      if (!parse_encoder_i32(need(), v) || v < 0) { err = "invalid --max-seq"; return false; }
      current.max_seq = v;
    } else if (arg == "--pooling") {
      const auto v = need();
      if (v == "auto") current.pooling_override = -1;
      else if (v == "cls") current.pooling_override = 0;
      else if (v == "mean") current.pooling_override = 1;
      else if (v == "splade") current.pooling_override = 2;
      else if (v == "rank") current.pooling_override = 3;
      else { err = "invalid --pooling: " + std::string(v); return false; }
    } else if (arg == "--normalize") {
      const auto v = need();
      if (v == "auto") current.l2_norm_override = -1;
      else if (v == "on") current.l2_norm_override = 1;
      else if (v == "off") current.l2_norm_override = 0;
      else { err = "invalid --normalize: " + std::string(v); return false; }
    } else if (arg == "--gelu") {
      const auto v = need();
      if (v == "erf") current.gelu_tanh_override = 0;
      else if (v == "tanh") current.gelu_tanh_override = 1;
      else { err = "invalid --gelu: " + std::string(v); return false; }
    } else {
      err = "unknown option: " + std::string(arg);
      return false;
    }
    if (!err.empty()) return false;
  }
  if (model_seen) cli.services.push_back(current);
  for (const auto& s : cli.services) {
    if (s.model_path.empty()) {
      err = "--model <path> is required";
      return false;
    }
  }
  // The AMD driver gives a card to a process once, so each engine there needs
  // a program of its own.
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  const bool auto_means_amd = !cli.hsaco_path.empty();
#else
  const bool auto_means_amd = false;  // this build does not read --hsaco
#endif
  if (cli.services.size() > 1 &&
      (cli.device == EncoderDeviceMode::Aql ||
       (cli.device == EncoderDeviceMode::Auto && auto_means_amd))) {
    err = "several --model in one program need --device cuda or cpu; on AMD start one program for each model";
    return false;
  }
  for (size_t i = 0; i < cli.services.size(); ++i) {
    for (size_t j = i + 1; j < cli.services.size(); ++j) {
      if (cli.services[i].port == cli.services[j].port) {
        err = "duplicate --port " + std::to_string(cli.services[i].port) +
              " for models '" + cli.services[i].model_path + "' and '" +
              cli.services[j].model_path + "'";
        return false;
      }
    }
  }
  return true;
}

}  // namespace kps::keel::encoder
