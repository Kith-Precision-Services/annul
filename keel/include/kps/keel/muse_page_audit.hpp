// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Lays the rows of two pages side by side. Two pages of the same words hold the same rows but for rounding, whatever steps
// they were read or written in. A row of another caller, or of words that were taken back, stands far off.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "kps/keel/turboquant_kv.hpp"

namespace kps::keel {

// The rows a page holds as they are stored, [layer][row]: all of the whole-walk layers', the last window of the ring ones'.
struct MuseStoredRows {
  struct Part {
    const char* name = "";
    int32_t layers = 0, first = 0, rows = 0;
    size_t row_bytes = 0;
    std::vector<uint8_t> bytes{};
  };
  std::vector<Part> parts{};
  int32_t kv_heads = 0, drafter_kv_heads = 0;
};

// What a comparison found. `own` is the farthest a row stands from its twin; `stranger` the nearest that the row beside it,
// another word's, stands in the layer that tells the two apart best. Between the two lies what a wrong row would show.
struct MusePageAudit {
  float own = 0.0f, stranger = 9.0f;
  int32_t layer = -1, place = -1;  // where the farthest row stands
  int64_t rows = 0;
  char part[16] = {};
  bool same_shape = true;
  // A row that is not its own is wrong in every layer at its place; rounding shows in one here and one there. So a place is
  // judged by the middle of its layers.
  float place_own = 0.0f, place_stranger = 9.0f;
  int32_t place_at = -1;
  struct Layer {
    const char* part = "";
    int32_t layer = 0, rows = 0, far = 0;  // `far`: rows more than half way to a stranger
    float middle = 0.0f, most = 0.0f;
  };
  std::vector<Layer> layers{};
};

// 0 for the same row and about 1.4 for strangers: the length of the difference against their own. Read as a card reads
// them: 16-bit numbers, or 8-bit and 4-bit codes with a scale for every 128 numbers behind them.
inline float muse_row_distance(const uint8_t* a, const uint8_t* b, size_t row_bytes, int32_t kv_heads, int32_t head_dim = 128) {
  const size_t blocks = static_cast<size_t>(kv_heads) * static_cast<size_t>(std::max(1, head_dim / 128));
  const auto read = [&](const uint8_t* row, size_t k, float* out) {
    uint16_t v = 0;
    if (row_bytes >= blocks * 256u) {
      for (size_t i = 0; i < 128u; ++i) {
        std::memcpy(&v, row + k * 256u + i * 2u, 2);
        out[i] = quant::f16_to_f32(v);
      }
    } else if (row_bytes >= blocks * 130u) {
      std::memcpy(&v, row + blocks * 128u + k * 2u, 2);
      tq_kv::tq8_dequantize_128_host(reinterpret_cast<const int8_t*>(row) + k * 128u, v, out);
    } else {
      std::memcpy(&v, row + blocks * 64u + k * 2u, 2);
      tq_kv::tq4_dequantize_128_host(row + k * 64u, v, out);
    }
  };
  double diff = 0.0, len = 0.0;
  for (size_t k = 0; k < blocks; ++k) {
    float x[128], y[128];
    read(a, k, x);
    read(b, k, y);
    for (int32_t i = 0; i < 128; ++i) {
      diff += static_cast<double>(x[i] - y[i]) * (x[i] - y[i]);
      len += static_cast<double>(x[i]) * x[i] + static_cast<double>(y[i]) * y[i];
    }
  }
  return static_cast<float>(std::sqrt(2.0 * diff / std::max(len, 1e-12)));
}

// `words` are those of both pages: a word beside its own like is no stranger.
inline MusePageAudit muse_lay_pages_beside(const MuseStoredRows& mine, const MuseStoredRows& twin, std::span<const int32_t> words,
                                           int32_t head_dim = 128, int32_t drafter_head_dim = 128) {
  MusePageAudit r;
  std::unordered_map<int32_t, float> beside;
  std::unordered_map<int32_t, std::vector<float>> own_at, stranger_at;
  std::vector<float> in_layer;
  const auto middle = [](std::vector<float>& v) {
    if (v.empty()) return 0.0f;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2u), v.end());
    return v[v.size() / 2u];
  };
  for (const auto& p : mine.parts) {
    const bool drafter = std::string_view(p.name).starts_with("drafter");
    const int32_t heads = drafter ? mine.drafter_kv_heads : mine.kv_heads, dim = drafter ? drafter_head_dim : head_dim;
    const auto q = std::find_if(twin.parts.begin(), twin.parts.end(), [&](const auto& x) { return std::string_view(x.name) == p.name; });
    if (q == twin.parts.end()) continue;  // the drafter starts over on one of the two
    if (q->first != p.first || q->rows != p.rows || q->row_bytes != p.row_bytes || q->bytes.size() != p.bytes.size()) {
      r.same_shape = false;
      continue;
    }
    for (size_t at = 0, i = 0; at < p.bytes.size(); at += p.row_bytes, ++i) {
      const int32_t row = static_cast<int32_t>(i % static_cast<size_t>(p.rows)), place = p.first + row;
      const float d = muse_row_distance(&p.bytes[at], &q->bytes[at], p.row_bytes, heads, dim);
      ++r.rows;
      own_at[place].push_back(d);
      in_layer.push_back(d);
      if (d > r.own) {
        r.own = d;
        r.layer = static_cast<int32_t>(i / static_cast<size_t>(p.rows));
        r.place = place;
        std::strncpy(r.part, p.name, sizeof(r.part) - 1u);
      }
      if (row + 1 < p.rows && words[static_cast<size_t>(place)] != words[static_cast<size_t>(place) + 1u]) {
        auto& far = beside[place];
        const float x = muse_row_distance(&p.bytes[at], &q->bytes[at + p.row_bytes], p.row_bytes, heads, dim);
        far = std::max(far, x);
        stranger_at[place].push_back(x);
      }
      if (row + 1 == p.rows) {
        MusePageAudit::Layer l{p.name, static_cast<int32_t>(i / static_cast<size_t>(p.rows)), p.rows};
        for (const float x : in_layer) l.far += x > 0.7f, l.most = std::max(l.most, x);
        l.middle = middle(in_layer);
        r.layers.push_back(l);
        in_layer.clear();
      }
    }
  }
  for (const auto& [place, far] : beside) r.stranger = std::min(r.stranger, far);
  for (auto& [place, v] : own_at) {
    if (const float m = middle(v); m > r.place_own) r.place_own = m, r.place_at = place;
  }
  for (auto& [place, v] : stranger_at) r.place_stranger = std::min(r.place_stranger, middle(v));
  return r;
}

}  // namespace kps::keel
