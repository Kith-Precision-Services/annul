// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
//
// Shared constant-RAM streaming safetensors and JSON helpers for teacher-cache
// exporters (SoloSpec, MTP, and DFlash-2 per-row tap caches).

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace kps::serve::teacher_cache_io {

struct TensorEntry {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  size_t nbytes = 0;
};

inline void write_u64_le(std::ostream& os, uint64_t v) {
  char buf[8];
  for (int i = 0; i < 8; ++i) buf[i] = static_cast<char>((v >> (8 * i)) & 0xffu);
  os.write(buf, 8);
}

inline std::vector<int32_t> parse_layer_spec(std::string_view spec) {
  std::vector<int32_t> out;
  size_t pos = 0;
  while (pos < spec.size()) {
    size_t comma = spec.find(',', pos);
    if (comma == std::string_view::npos) comma = spec.size();
    std::string_view tok = spec.substr(pos, comma - pos);
    while (!tok.empty() && tok.front() == ' ') tok.remove_prefix(1);
    while (!tok.empty() && tok.back() == ' ') tok.remove_suffix(1);
    if (!tok.empty() && tok != "none") {
      const size_t dash = tok.find('-');
      if (dash != std::string_view::npos) {
        const int32_t a = std::stoi(std::string(tok.substr(0, dash)));
        const int32_t b = std::stoi(std::string(tok.substr(dash + 1)));
        for (int32_t x = a; x <= b; ++x) out.push_back(x);
      } else {
        out.push_back(std::stoi(std::string(tok)));
      }
    }
    pos = comma + 1;
  }
  return out;
}

inline std::string format_safetensors_header(const std::vector<TensorEntry>& entries) {
  std::ostringstream hdr;
  hdr << "{";
  size_t off = 0;
  for (size_t i = 0; i < entries.size(); ++i) {
    if (i > 0) hdr << ",";
    const auto& e = entries[i];
    const size_t end = off + e.nbytes;
    hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
    for (size_t d = 0; d < e.shape.size(); ++d) {
      if (d > 0) hdr << ",";
      hdr << e.shape[d];
    }
    hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
    off = end;
  }
  hdr << "}";
  std::string hstr = hdr.str();
  while ((hstr.size() % 8u) != 0u) hstr.push_back(' ');
  return hstr;
}

template <typename T>
inline bool stream_tensor(
    std::ofstream& raw_ofs,
    std::vector<TensorEntry>& entries,
    std::string name,
    std::string dtype,
    std::vector<int64_t> shape,
    const std::vector<T>& v,
    std::string& err) {
  const size_t nbytes = v.size() * sizeof(T);
  if (nbytes > 0) {
    raw_ofs.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(nbytes));
    if (!raw_ofs.good()) {
      err = "stream write failed for tensor: " + name;
      return false;
    }
  }
  entries.push_back({std::move(name), std::move(dtype), std::move(shape), nbytes});
  return true;
}

inline bool finalize_streaming_safetensors(
    const std::filesystem::path& st_path,
    const std::filesystem::path& raw_data_path,
    const std::vector<TensorEntry>& entries,
    std::string& err) {
  const std::string hstr = format_safetensors_header(entries);
  std::ofstream ofs(st_path, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    err = "failed to open output safetensors: " + st_path.string();
    return false;
  }
  write_u64_le(ofs, static_cast<uint64_t>(hstr.size()));
  ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
  std::ifstream ifs(raw_data_path, std::ios::binary);
  if (!ifs) {
    err = "failed to reopen streaming data file: " + raw_data_path.string();
    return false;
  }
  std::vector<char> buf(4u << 20);
  while (ifs) {
    ifs.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const std::streamsize got = ifs.gcount();
    if (got > 0) ofs.write(buf.data(), got);
  }
  if (!ofs.good()) {
    err = "write failed for safetensors: " + st_path.string();
    return false;
  }
  ofs.close();
  ifs.close();
  std::error_code ec;
  std::filesystem::remove(raw_data_path, ec);
  return true;
}

inline bool write_per_row_dflash_safetensors(
    const std::filesystem::path& path,
    const std::vector<int32_t>& tap_layers,
    int64_t hidden_dim,
    int64_t tap_rows,
    int64_t n_pos,
    int64_t top_k,
    const std::vector<std::vector<uint16_t>>& htap_bf16,
    const std::vector<uint32_t>& topk_ids,
    const std::vector<float>& topk_probs,
    const std::vector<int32_t>& ids,
    const std::vector<uint8_t>& loss_mask,
    std::string& err) {
  if (htap_bf16.size() != tap_layers.size()) {
    err = "per-row dflash safetensors: htap_bf16 count mismatch";
    return false;
  }
  if (loss_mask.size() != ids.size()) {
    err = "per-row dflash safetensors: ids and loss_mask length mismatch";
    return false;
  }
  const size_t expected_tap_elems = static_cast<size_t>(tap_rows) * static_cast<size_t>(hidden_dim);
  const size_t expected_topk_elems = static_cast<size_t>(n_pos) * static_cast<size_t>(top_k);
  for (size_t ti = 0; ti < tap_layers.size(); ++ti) {
    if (htap_bf16[ti].size() != expected_tap_elems) {
      err = "per-row dflash safetensors: htap." + std::to_string(tap_layers[ti]) + " element count mismatch";
      return false;
    }
  }
  if (topk_ids.size() != expected_topk_elems || topk_probs.size() != expected_topk_elems) {
    err = "per-row dflash safetensors: topk element count mismatch";
    return false;
  }

  std::vector<uint32_t> ids_u32(ids.size());
  for (size_t i = 0; i < ids.size(); ++i) ids_u32[i] = static_cast<uint32_t>(ids[i]);

  std::vector<TensorEntry> entries;
  entries.reserve(tap_layers.size() + 4u);
  for (size_t ti = 0; ti < tap_layers.size(); ++ti) {
    entries.push_back({"htap." + std::to_string(tap_layers[ti]), "BF16",
                       {tap_rows, hidden_dim}, htap_bf16[ti].size() * sizeof(uint16_t)});
  }
  entries.push_back({"topk_ids", "U32", {n_pos, top_k}, topk_ids.size() * sizeof(uint32_t)});
  entries.push_back({"topk_probs", "F32", {n_pos, top_k}, topk_probs.size() * sizeof(float)});
  entries.push_back({"ids", "U32", {static_cast<int64_t>(ids_u32.size())}, ids_u32.size() * sizeof(uint32_t)});
  entries.push_back({"loss_mask", "U8", {static_cast<int64_t>(loss_mask.size())}, loss_mask.size()});

  const std::string hstr = format_safetensors_header(entries);
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    err = "failed to open per-row dflash safetensors: " + path.string();
    return false;
  }
  write_u64_le(ofs, static_cast<uint64_t>(hstr.size()));
  ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
  for (size_t ti = 0; ti < tap_layers.size(); ++ti) {
    const auto& tb = htap_bf16[ti];
    if (!tb.empty()) {
      ofs.write(reinterpret_cast<const char*>(tb.data()),
                static_cast<std::streamsize>(tb.size() * sizeof(uint16_t)));
    }
  }
  if (!topk_ids.empty()) {
    ofs.write(reinterpret_cast<const char*>(topk_ids.data()),
              static_cast<std::streamsize>(topk_ids.size() * sizeof(uint32_t)));
  }
  if (!topk_probs.empty()) {
    ofs.write(reinterpret_cast<const char*>(topk_probs.data()),
              static_cast<std::streamsize>(topk_probs.size() * sizeof(float)));
  }
  if (!ids_u32.empty()) {
    ofs.write(reinterpret_cast<const char*>(ids_u32.data()),
              static_cast<std::streamsize>(ids_u32.size() * sizeof(uint32_t)));
  }
  if (!loss_mask.empty()) {
    ofs.write(reinterpret_cast<const char*>(loss_mask.data()),
              static_cast<std::streamsize>(loss_mask.size()));
  }
  if (!ofs.good()) {
    err = "write failed for per-row dflash safetensors: " + path.string();
    return false;
  }
  return true;
}

inline void write_int_vec_json(std::ostream& os, const std::vector<int32_t>& v) {
  os << "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i > 0) os << ",";
    os << v[i];
  }
  os << "]";
}

inline void write_json_str(std::ostream& os, std::string_view s) {
  os << "\"";
  for (unsigned char uc : s) {
    const char c = static_cast<char>(uc);
    if (c == '"' || c == '\\') {
      os << '\\' << c;
    } else if (c == '\b') {
      os << "\\b";
    } else if (c == '\f') {
      os << "\\f";
    } else if (c == '\n') {
      os << "\\n";
    } else if (c == '\r') {
      os << "\\r";
    } else if (c == '\t') {
      os << "\\t";
    } else if (uc < 0x20u) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(uc));
      os << buf;
    } else {
      os << c;
    }
  }
  os << "\"";
}

}  // namespace kps::serve::teacher_cache_io
