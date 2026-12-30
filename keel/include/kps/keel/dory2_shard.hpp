// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — minimal read-only safetensors tensor reader for Dory 2.0
// bring-up. Loads ONE BF16 tensor from ONE shard file into float32.
// Deliberately narrow: no mmap, no index resolution, no other dtypes.
// The pinned stock shards are all BF16; anything else fails loudly.
// This is the first step of a native loader, not a general safetensors
// library — the existing SafetensorsView (vellum_solospec.hpp) remains
// the family's general reader.
//
// Header-only, host C++20.

#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::dory2 {

struct ShardTensor {
  std::vector<std::int64_t> shape;
  std::vector<float> values;  // row-major, BF16 decoded to float32
};

[[nodiscard]] inline float bf16_bits_to_f32(std::uint16_t bits) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16u;
  float f;
  __builtin_memcpy(&f, &u, sizeof(f));
  return f;
}

// Finds "key": and returns the raw JSON value text that follows it
// within [begin, end). Returns nullopt when absent.
[[nodiscard]] inline std::string_view json_value_after(std::string_view text, std::string_view key,
                                                       std::string_view begin) {
  const std::string quoted = "\"" + std::string(key) + "\"";
  const std::size_t pos = text.find(quoted, static_cast<std::size_t>(begin.data() - text.data()));
  if (pos == std::string_view::npos) return {};
  std::size_t colon = text.find(':', pos + quoted.size());
  if (colon == std::string_view::npos) return {};
  std::size_t i = colon + 1;
  while (i < text.size() && (text[i] == ' ' || text[i] == '\n' || text[i] == '\t' || text[i] == '\r')) ++i;
  if (i >= text.size()) return {};
  if (text[i] == '"') {
    std::size_t end = text.find('"', i + 1);
    return end == std::string_view::npos ? std::string_view{} : text.substr(i + 1, end - i - 1);
  }
  if (text[i] == '[') {
    std::size_t end = text.find(']', i);
    return end == std::string_view::npos ? std::string_view{} : text.substr(i, end - i + 1);
  }
  std::size_t end = i;
  while (end < text.size() && text[end] != ',' && text[end] != '}' && text[end] != '\n') ++end;
  return text.substr(i, end - i);
}

[[nodiscard]] inline std::vector<std::int64_t> parse_int_array(std::string_view raw) {
  std::vector<std::int64_t> out;
  std::size_t i = 0;
  while (i < raw.size()) {
    if ((raw[i] >= '0' && raw[i] <= '9') || raw[i] == '-') {
      std::int64_t v = 0;
      bool neg = false;
      if (raw[i] == '-') { neg = true; ++i; }
      while (i < raw.size() && raw[i] >= '0' && raw[i] <= '9') {
        v = v * 10 + (raw[i] - '0');
        ++i;
      }
      out.push_back(neg ? -v : v);
    } else {
      ++i;
    }
  }
  return out;
}

// Loads one BF16 tensor by name from one safetensors shard.
[[nodiscard]] inline bool load_bf16_tensor(const std::string& shard_path, std::string_view name,
                                           ShardTensor& out, std::string& err) {
  std::ifstream in(shard_path, std::ios::binary);
  if (!in) {
    err = "cannot open shard: " + shard_path;
    return false;
  }
  std::uint64_t hlen = 0;
  in.read(reinterpret_cast<char*>(&hlen), sizeof(hlen));
  if (!in || hlen == 0 || hlen > 100ull * 1024ull * 1024ull) {
    err = "invalid safetensors header length";
    return false;
  }
  std::string header(static_cast<std::size_t>(hlen), '\0');
  in.read(header.data(), static_cast<std::streamsize>(hlen));
  if (!in) {
    err = "short safetensors header";
    return false;
  }
  const std::string quoted = "\"" + std::string(name) + "\"";
  const std::size_t entry = header.find(quoted);
  if (entry == std::string::npos) {
    err = "tensor not found in shard: " + std::string(name);
    return false;
  }
  const std::size_t obj_start = header.find('{', entry + quoted.size());
  if (obj_start == std::string::npos) {
    err = "tensor entry has no object";
    return false;
  }
  const std::string_view header_view(header);
  const std::string_view scope = header_view.substr(obj_start);
  const auto dtype = json_value_after(header_view, "dtype", scope);
  if (dtype != "BF16") {
    err = "tensor " + std::string(name) + " is not BF16 (got '" + std::string(dtype) + "')";
    return false;
  }
  out.shape = parse_int_array(json_value_after(header_view, "shape", scope));
  const auto offsets = parse_int_array(json_value_after(header_view, "data_offsets", scope));
  if (offsets.size() != 2) {
    err = "tensor has no data_offsets";
    return false;
  }
  std::int64_t count = 1;
  for (std::int64_t s : out.shape) count *= s;
  if (offsets[1] - offsets[0] != count * 2) {
    err = "tensor byte range does not match shape";
    return false;
  }
  const std::uint64_t data_start = 8ull + hlen + static_cast<std::uint64_t>(offsets[0]);
  in.seekg(static_cast<std::streamoff>(data_start), std::ios::beg);
  // One bounded bulk read for the whole tensor (the per-element read
  // loop cost >=169 s on the stock sequence; this ran the same proof
  // in ~40 s). Bounds and shape checks above still gate the read, and
  // a short read still fails closed.
  std::vector<std::uint16_t> words(static_cast<std::size_t>(count));
  in.read(reinterpret_cast<char*>(words.data()),
          static_cast<std::streamsize>(words.size() * sizeof(std::uint16_t)));
  if (!in) {
    err = "short tensor data";
    return false;
  }
  out.values.resize(words.size());
  for (std::size_t i = 0; i < words.size(); ++i) out.values[i] = bf16_bits_to_f32(words[i]);
  return true;
}

}  // namespace kps::keel::dory2
