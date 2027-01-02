// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave Voice Shelf (.voice safetensors + SHA-256),
// Breath/Brightness/Loudness DSP (`Bright`, `Edges`, `Even`, `breaths`, `Bounds`),
// ChaCha20 Sampler, and Qwen2 BPE (`vocab.json` + `merges.txt`) Loader.
//
// Exact behavioral parity with `kith-starforge#1244` (`6d4ba5cfe`):
//   - `.voice` format `biweave.voice.v1`: safetensors with F32 `speaker` [1024],
//     U16 `codes` [T, 16], `__metadata__.record`, and `__metadata__.sha256` over
//     `record || speaker_bytes || codes_bytes`.
//   - `Bright`: RBJ high-shelf biquad (+2.5 dB @ 5 kHz, 24 kHz SR, F64 IIR state)
//     applied immediately after codec decode and reset per breath.
//   - `breaths()`: sentence/comma breath splitter (`LONG=160`, `TOO_LONG=260`)
//     with short-form guard and natural pauses (0.38s sentence, 0.70s paragraph, 0.18s comma).
//   - `Bounds` + `circling`: guards against truncation, run-on, and 50-frame loops (<16 unique c0).
//   - `Edges` & `Even`: clean silence trimming/fade and -21 dB loudness leveling.

#pragma once

#include "kps/keel/gemma4_preproc.hpp"
#include "kps/keel/native_json_wire.hpp"
#include "kps/keel/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kps::keel::biweave_voice {

inline constexpr uint32_t kVoiceSampleRate = 24000u;
inline constexpr size_t kVoiceBooks = 16u;
inline constexpr size_t kVoiceCodes = 2048u;
inline constexpr size_t kVoiceHop = 1920u;
inline constexpr size_t kVoiceSpeakerDim = 2048u;
inline constexpr size_t kVoiceChunkMax = 8u;
inline constexpr size_t kVoiceRoundWindow = 50u;
inline constexpr size_t kVoiceRoundFew = 16u;
inline constexpr uint64_t kVoiceMaxTries = 4u;

using VoiceFrame = std::array<uint16_t, kVoiceBooks>;

inline constexpr std::string_view kVoiceFormV1 = "biweave.voice.v1";
inline constexpr std::string_view kVoiceTalkerName = "Qwen3-TTS-12Hz-1.7B-Base";

// Exact chunk ramp matching `engine.rs::run_after`.
[[nodiscard]] inline size_t voice_run_after(size_t sent) noexcept {
  if (sent == 0u) return 2u;
  if (sent <= 2u) return 3u;
  if (sent <= 5u) return 4u;
  if (sent <= 9u) return 6u;
  return kVoiceChunkMax;
}

// ---------------------------------------------------------------------------
// 1. Exact ChaCha20Rng (matching Rust `rand_chacha::ChaCha20Rng::seed_from_u64`)
//    and Sampling (`draw`)
// ---------------------------------------------------------------------------

struct VoiceDraw {
  float temperature = 0.9f;
  size_t top_k = 50u;
  float top_p = 1.0f;
};

struct VoiceManner {
  VoiceDraw first{};
  VoiceDraw rest{};
  float repeat = 1.05f;
  uint64_t seed = 0u;
  size_t max_frames = 8192u;
};

class ChaCha20Rng {
 public:
  explicit ChaCha20Rng(uint64_t seed) noexcept {
    // Rust `SeedableRng::seed_from_u64`: SplitMix64 fills 32-byte key (8 x u32 LE).
    uint64_t pcg = seed;
    auto splitmix64 = [&]() -> uint64_t {
      pcg += 0x9e3779b97f4a7c15ull;
      uint64_t z = pcg;
      z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
      z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
      return z ^ (z >> 31u);
    };
    for (int i = 0; i < 4; ++i) {
      const uint64_t v = splitmix64();
      key_[2 * i + 0] = static_cast<uint32_t>(v & 0xffffffffull);
      key_[2 * i + 1] = static_cast<uint32_t>(v >> 32u);
    }
    block_counter_ = 0u;
    idx_ = 16u;
  }

  [[nodiscard]] uint32_t next_u32() noexcept {
    if (idx_ >= 16u) {
      refill();
    }
    return buf_[idx_++];
  }

  [[nodiscard]] uint64_t next_u64() noexcept {
    const uint64_t lo = next_u32();
    const uint64_t hi = next_u32();
    return lo | (hi << 32u);
  }

 private:
  static inline uint32_t rotl32(uint32_t x, unsigned n) noexcept {
    return (x << n) | (x >> (32u - n));
  }

  static inline void qround(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) noexcept {
    a += b; d ^= a; d = rotl32(d, 16u);
    c += d; b ^= c; b = rotl32(b, 12u);
    a += b; d ^= a; d = rotl32(d, 8u);
    c += d; b ^= c; b = rotl32(b, 7u);
  }

  void refill() noexcept {
    uint32_t st[16] = {
        0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
        key_[0], key_[1], key_[2], key_[3],
        key_[4], key_[5], key_[6], key_[7],
        static_cast<uint32_t>(block_counter_ & 0xffffffffull),
        static_cast<uint32_t>(block_counter_ >> 32u),
        0u, 0u,
    };
    uint32_t x[16];
    std::memcpy(x, st, sizeof(x));
    for (int r = 0; r < 10; ++r) {
      qround(x[0], x[4], x[8], x[12]);
      qround(x[1], x[5], x[9], x[13]);
      qround(x[2], x[6], x[10], x[14]);
      qround(x[3], x[7], x[11], x[15]);
      qround(x[0], x[5], x[10], x[15]);
      qround(x[1], x[6], x[11], x[12]);
      qround(x[2], x[7], x[8], x[13]);
      qround(x[3], x[4], x[9], x[14]);
    }
    for (int i = 0; i < 16; ++i) buf_[i] = x[i] + st[i];
    ++block_counter_;
    idx_ = 0u;
  }

  uint32_t key_[8]{};
  uint32_t buf_[16]{};
  uint64_t block_counter_ = 0u;
  uint32_t idx_ = 16u;
};

// Exact replica of `talk.rs::draw`.
[[nodiscard]] inline size_t voice_draw(
    std::span<const float> score,
    const VoiceDraw& d,
    ChaCha20Rng& rng) {
  if (score.empty()) return 0u;
  if (d.temperature <= 0.0f) {
    size_t best = 0u;
    for (size_t i = 1u; i < score.size(); ++i) {
      if (score[i] > score[best]) best = i;
    }
    return best;
  }
  std::vector<size_t> keep;
  keep.reserve(score.size());
  for (size_t i = 0u; i < score.size(); ++i) {
    if (score[i] > -std::numeric_limits<float>::infinity()) keep.push_back(i);
  }
  if (keep.empty()) return 0u;
  std::sort(keep.begin(), keep.end(), [&](size_t a, size_t b) {
    if (score[a] != score[b]) return score[a] > score[b];
    return a < b;
  });
  if (d.top_k > 0u && keep.size() > d.top_k) keep.resize(d.top_k);

  std::vector<float> p(keep.size());
  float top = -std::numeric_limits<float>::infinity();
  for (size_t i = 0u; i < keep.size(); ++i) {
    p[i] = score[keep[i]] / d.temperature;
    if (p[i] > top) top = p[i];
  }
  float sum = 0.0f;
  for (float& v : p) {
    v = std::exp(v - top);
    sum += v;
  }
  for (float& v : p) v /= sum;

  if (d.top_p < 1.0f) {
    float acc = 0.0f;
    size_t n = 0u;
    for (float v : p) {
      const float before = acc;
      acc += v;
      if (before < d.top_p) {
        ++n;
      } else {
        break;
      }
    }
    p.resize(std::max<size_t>(1u, n));
  }

  double total = 0.0;
  for (float v : p) total += static_cast<double>(v);
  double at = static_cast<double>(rng.next_u64() >> 11u) / static_cast<double>(1ull << 53u) * total;
  for (size_t i = 0u; i < p.size(); ++i) {
    at -= static_cast<double>(p[i]);
    if (at < 0.0) return keep[i];
  }
  return keep[p.size() - 1u];
}

// ---------------------------------------------------------------------------
// 2. Brightness High-Shelf (`Bright`), Silence Trimming (`Edges`),
//    Loudness Normalizer (`Even`), Breaths & Bounds (`breath.rs`)
// ---------------------------------------------------------------------------

class VoiceBright {
 public:
  VoiceBright() noexcept {
    constexpr double kLiftDb = 2.5;
    constexpr double kHalfWayHz = 5000.0;
    constexpr double kTau = 6.283185307179586476925286766559;
    constexpr double kSqrt2 = 1.4142135623730950488016887242097;
    const double amp = std::pow(10.0, kLiftDb / 40.0);
    const double w = kTau * kHalfWayHz / static_cast<double>(kVoiceSampleRate);
    const double c = std::cos(w);
    const double alpha = std::sin(w) / 2.0 * kSqrt2;
    const double up = amp + 1.0;
    const double down = amp - 1.0;
    const double slope = 2.0 * std::sqrt(amp) * alpha;
    const double a0 = up - down * c + slope;
    b_[0] = amp * (up + down * c + slope) / a0;
    b_[1] = -2.0 * amp * (down + up * c) / a0;
    b_[2] = amp * (up + down * c - slope) / a0;
    a_[0] = 2.0 * (down - up * c) / a0;
    a_[1] = (up - down * c - slope) / a0;
  }

  void reset() noexcept {
    x_[0] = x_[1] = 0.0;
    y_[0] = y_[1] = 0.0;
  }

  void push(std::span<float> samples) noexcept {
    for (float& s : samples) {
      const double xv = static_cast<double>(s);
      const double yv = b_[0] * xv + b_[1] * x_[0] + b_[2] * x_[1] - a_[0] * y_[0] - a_[1] * y_[1];
      x_[1] = x_[0];
      x_[0] = xv;
      y_[1] = y_[0];
      y_[0] = yv;
      s = std::clamp(static_cast<float>(yv), -1.0f, 1.0f);
    }
  }

 private:
  double b_[3]{};
  double a_[2]{};
  double x_[2]{0.0, 0.0};
  double y_[2]{0.0, 0.0};
};

class VoiceEven {
 public:
  static constexpr size_t kHop = kVoiceSampleRate / 100u;  // 240
  static constexpr float kLevel = 0.0891f;
  static constexpr float kAtFirst = 30.0f;
  static constexpr float kAtMost = 300.0f;
  static constexpr float kTop = 0.95f;

  void push(std::span<float> samples) noexcept {
    for (size_t off = 0u; off < samples.size(); off += kHop) {
      const size_t len = std::min(kHop, samples.size() - off);
      const float n = static_cast<float>(len);
      float p_acc = 0.0f;
      float peak = 0.0f;
      for (size_t i = 0u; i < len; ++i) {
        const float v = samples[off + i];
        p_acc += v * v;
        peak = std::max(peak, std::abs(v));
      }
      const float p = p_acc / n;
      if (p > power_ * 0.01f) {
        hops_ = std::min(hops_ + 1.0f, kAtMost);
        power_ += (p - power_) / hops_;
      }
      const float peak_cap = kTop / std::max(peak, 1e-6f);
      const float to = std::min(std::clamp(kLevel / std::sqrt(power_), 0.5f, 2.0f), peak_cap);
      const float from = std::min(gain_, peak_cap);
      for (size_t i = 0u; i < len; ++i) {
        samples[off + i] *= from + (to - from) * static_cast<float>(i + 1u) / n;
      }
      gain_ = to;
    }
  }

 private:
  float power_ = kLevel * kLevel;
  float hops_ = kAtFirst;
  float gain_ = 1.0f;
};

class VoiceEdges {
 public:
  static constexpr size_t kHop = kVoiceSampleRate / 100u;  // 240
  static constexpr float kQuiet = 0.004f;
  static constexpr size_t kLead = 3u;
  static constexpr size_t kTail = 8u;

  void reset() noexcept {
    begun_ = false;
    held_.clear();
    part_.clear();
  }

  [[nodiscard]] std::vector<float> push(std::span<const float> x) {
    part_.insert(part_.end(), x.begin(), x.end());
    const size_t whole = (part_.size() / kHop) * kHop;
    std::vector<float> out;
    for (size_t off = 0u; off < whole; off += kHop) {
      float sq = 0.0f;
      for (size_t i = 0u; i < kHop; ++i) {
        const float v = part_[off + i];
        sq += v * v;
      }
      const bool quiet = std::sqrt(sq / static_cast<float>(kHop)) < kQuiet;
      held_.insert(held_.end(), part_.begin() + static_cast<std::ptrdiff_t>(off),
                   part_.begin() + static_cast<std::ptrdiff_t>(off + kHop));
      if (!quiet) {
        begun_ = true;
        out.insert(out.end(), held_.begin(), held_.end());
        held_.clear();
      } else if (!begun_ && held_.size() > kLead * kHop) {
        held_.erase(held_.begin(), held_.begin() + static_cast<std::ptrdiff_t>(kHop));
      }
    }
    part_.erase(part_.begin(), part_.begin() + static_cast<std::ptrdiff_t>(whole));
    return out;
  }

  [[nodiscard]] std::vector<float> end(double rest_s) {
    std::vector<float> out = std::move(held_);
    out.insert(out.end(), part_.begin(), part_.end());
    const size_t keep = begun_ ? std::min(out.size(), kTail * kHop) : 0u;
    out.resize(keep);
    const float n = static_cast<float>(out.size());
    for (size_t i = 0u; i < out.size(); ++i) {
      out[i] *= 1.0f - static_cast<float>(i) / n;
    }
    const size_t rest_n = static_cast<size_t>(std::max(0.0, rest_s) * static_cast<double>(kVoiceSampleRate));
    out.resize(out.size() + rest_n, 0.0f);
    reset();
    return out;
  }

 private:
  bool begun_ = false;
  std::vector<float> held_;
  std::vector<float> part_;
};

struct VoiceBreath {
  std::string text;
  double rest_s = 0.0;
};

namespace detail {

[[nodiscard]] inline std::vector<uint32_t> utf8_to_codepoints(std::string_view s) {
  std::vector<uint32_t> out;
  out.reserve(s.size());
  size_t i = 0u;
  while (i < s.size()) {
    const uint8_t b0 = static_cast<uint8_t>(s[i]);
    if (b0 < 0x80u) {
      out.push_back(b0);
      ++i;
    } else if ((b0 & 0xE0u) == 0xC0u && i + 1u < s.size()) {
      out.push_back(((b0 & 0x1Fu) << 6u) | (static_cast<uint8_t>(s[i + 1u]) & 0x3Fu));
      i += 2u;
    } else if ((b0 & 0xF0u) == 0xE0u && i + 2u < s.size()) {
      out.push_back(((b0 & 0x0Fu) << 12u) |
                    ((static_cast<uint8_t>(s[i + 1u]) & 0x3Fu) << 6u) |
                    (static_cast<uint8_t>(s[i + 2u]) & 0x3Fu));
      i += 3u;
    } else if ((b0 & 0xF8u) == 0xF0u && i + 3u < s.size()) {
      out.push_back(((b0 & 0x07u) << 18u) |
                    ((static_cast<uint8_t>(s[i + 1u]) & 0x3Fu) << 12u) |
                    ((static_cast<uint8_t>(s[i + 2u]) & 0x3Fu) << 6u) |
                    (static_cast<uint8_t>(s[i + 3u]) & 0x3Fu));
      i += 4u;
    } else {
      ++i;
    }
  }
  return out;
}

[[nodiscard]] inline std::string codepoints_to_utf8(std::span<const uint32_t> cps) {
  std::string out;
  out.reserve(cps.size());
  for (uint32_t cp : cps) {
    if (cp < 0x80u) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
      out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
      out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  }
  return out;
}

[[nodiscard]] inline bool cp_is_ws(uint32_t cp) noexcept {
  return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x00A0u || cp == 0x3000u;
}
[[nodiscard]] inline bool cp_is_alpha(uint32_t cp) noexcept {
  return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || (cp >= 0xC0u && cp != 0x2014u &&
         cp != 0x2018u && cp != 0x2019u && cp != 0x201Cu && cp != 0x201Du && cp != 0x2026u &&
         cp != 0x3000u && cp != 0x3002u && cp != 0xFF01u && cp != 0xFF1Fu);
}
[[nodiscard]] inline bool cp_is_digit(uint32_t cp) noexcept { return cp >= '0' && cp <= '9'; }
[[nodiscard]] inline bool cp_is_alnum(uint32_t cp) noexcept { return cp_is_alpha(cp) || cp_is_digit(cp); }
[[nodiscard]] inline bool cp_is_lower(uint32_t cp) noexcept { return cp >= 'a' && cp <= 'z'; }

[[nodiscard]] inline std::string trim_str(std::string_view s) {
  size_t a = 0u, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1u]))) --b;
  return std::string(s.substr(a, b - a));
}

[[nodiscard]] inline bool is_short_form(std::span<const uint32_t> before) {
  static constexpr std::array<std::string_view, 31> kShort = {
      "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "ave", "rd", "no", "nos",
      "vs", "etc", "inc", "ltd", "co", "fig", "sec", "vol", "approx", "dept", "est",
      "gen", "gov", "rev", "sgt", "capt", "lt", "col", "mt"};
  size_t end = before.size();
  size_t start = end;
  while (start > 0u && !cp_is_ws(before[start - 1u])) --start;
  while (start < end && !cp_is_alnum(before[start])) ++start;
  std::string word;
  bool all_alpha = (start < end);
  bool all_alpha_or_dot = (start < end);
  bool has_dot = false;
  for (size_t i = start; i < end; ++i) {
    const uint32_t cp = before[i];
    if (cp == '.') {
      has_dot = true;
      all_alpha = false;
    } else if (!cp_is_alpha(cp)) {
      all_alpha = false;
      all_alpha_or_dot = false;
    }
    if (cp < 128u) {
      word.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(cp))));
    }
  }
  for (std::string_view s : kShort) {
    if (word == s) return true;
  }
  if ((end - start) == 1u && all_alpha) return true;
  if (has_dot && all_alpha_or_dot) return true;
  return false;
}

[[nodiscard]] inline std::vector<std::string> split_sentences(std::string_view p) {
  const auto c = utf8_to_codepoints(p);
  std::vector<std::string> out;
  size_t from = 0u, i = 0u;
  while (i < c.size()) {
    const uint32_t ch = c[i];
    if (ch != '.' && ch != '!' && ch != '?' && ch != 0x2026u &&
        ch != 0x3002u && ch != 0xFF01u && ch != 0xFF1Fu) {
      ++i;
      continue;
    }
    const size_t stop = i;
    while (i < c.size() && !cp_is_ws(c[i]) && !cp_is_alnum(c[i])) ++i;
    const bool wide = (c[stop] == 0x3002u || c[stop] == 0xFF01u || c[stop] == 0xFF1Fu);
    const bool spaced = (i == c.size() || cp_is_ws(c[i]));
    size_t nx = i;
    while (nx < c.size() && cp_is_ws(c[nx])) ++nx;
    const bool begins = (nx == c.size() || !cp_is_lower(c[nx]));
    if (wide || (spaced && begins &&
                 !(c[stop] == '.' && i < c.size() &&
                   is_short_form(std::span<const uint32_t>(c.data() + from, stop - from))))) {
      const std::string s = trim_str(codepoints_to_utf8(std::span<const uint32_t>(c.data() + from, i - from)));
      if (!s.empty()) out.push_back(s);
      from = i;
    }
  }
  const std::string tail = trim_str(codepoints_to_utf8(std::span<const uint32_t>(c.data() + from, c.size() - from)));
  if (!tail.empty()) out.push_back(tail);
  return out;
}

inline void split_at_commas(const std::string& s, std::vector<std::string>& out) {
  constexpr size_t kTooLong = 260u;
  const auto c = utf8_to_codepoints(s);
  const size_t n = c.size();
  if (n <= kTooLong) {
    out.push_back(s);
    return;
  }
  auto spaced = [&](size_t i) { return (i + 1u < n) && cp_is_ws(c[i + 1u]); };
  std::optional<size_t> best;
  size_t best_dist = std::numeric_limits<size_t>::max();
  for (size_t i = 40u; i + 40u < n; ++i) {
    if ((c[i] == ',' || c[i] == ';' || c[i] == ':' || c[i] == 0x2014u) && spaced(i)) {
      const size_t d = (i > n / 2u) ? (i - n / 2u) : (n / 2u - i);
      if (d < best_dist) { best_dist = d; best = i; }
    }
  }
  if (!best.has_value()) {
    for (size_t i = 0u; i < n; ++i) {
      if (cp_is_ws(c[i])) {
        const size_t d = (i > n / 2u) ? (i - n / 2u) : (n / 2u - i);
        if (d < best_dist) { best_dist = d; best = i; }
      }
    }
  }
  if (!best.has_value()) {
    out.push_back(s);
    return;
  }
  const size_t cut = *best;
  split_at_commas(trim_str(codepoints_to_utf8(std::span<const uint32_t>(c.data(), cut + 1u))), out);
  split_at_commas(trim_str(codepoints_to_utf8(std::span<const uint32_t>(c.data() + cut + 1u, n - (cut + 1u)))), out);
}

}  // namespace detail

[[nodiscard]] inline std::vector<VoiceBreath> split_voice_breaths(std::string_view text) {
  constexpr size_t kLong = 160u;
  constexpr double kBetweenSentences = 0.38;
  constexpr double kBetweenParagraphs = 0.70;
  constexpr double kAtAComma = 0.18;

  auto make_rest = [](std::string s, double rest_s) -> VoiceBreath {
    auto cps = detail::utf8_to_codepoints(s);
    while (!cps.empty() && (cps.back() == '"' || cps.back() == 0x201Du ||
                            cps.back() == '\'' || cps.back() == 0x2019u || cps.back() == ')')) {
      cps.pop_back();
    }
    const bool ends = !cps.empty() && (cps.back() == '.' || cps.back() == '!' ||
                                       cps.back() == '?' || cps.back() == 0x2026u || cps.back() == ':');
    return VoiceBreath{std::move(s), (ends || rest_s == kBetweenParagraphs) ? rest_s : kAtAComma};
  };

  std::vector<VoiceBreath> out;
  size_t pos = 0u;
  while (pos <= text.size()) {
    size_t next = text.find("\n\n", pos);
    const std::string_view raw_p =
        (next == std::string_view::npos) ? text.substr(pos) : text.substr(pos, next - pos);
    const std::string p = detail::trim_str(raw_p);
    if (!p.empty()) {
      std::string now;
      size_t now_chars = 0u;
      for (const std::string& sent : detail::split_sentences(p)) {
        std::vector<std::string> pieces;
        detail::split_at_commas(sent, pieces);
        for (const std::string& piece : pieces) {
          const size_t piece_chars = detail::utf8_to_codepoints(piece).size();
          if (!now.empty() && now_chars + piece_chars + 1u > kLong) {
            out.push_back(make_rest(std::move(now), kBetweenSentences));
            now.clear();
            now_chars = 0u;
          }
          if (!now.empty()) {
            now.push_back(' ');
            ++now_chars;
          }
          now += piece;
          now_chars += piece_chars;
        }
      }
      if (!now.empty()) {
        out.push_back(make_rest(std::move(now), kBetweenParagraphs));
      }
    }
    if (next == std::string_view::npos) break;
    pos = next + 2u;
  }
  if (!out.empty()) out.back().rest_s = 0.0;
  return out;
}

struct VoiceBounds {
  size_t least = 0u;
  size_t most = 0u;

  [[nodiscard]] static VoiceBounds of(std::string_view text) {
    const auto cps = detail::utf8_to_codepoints(text);
    double letters = 0.0, wide = 0.0, said = 0.0;
    for (uint32_t cp : cps) {
      if (detail::cp_is_alpha(cp)) {
        letters += 1.0;
        if (cp > 0x2E80u) wide += 1.0;
      }
      if (detail::cp_is_digit(cp) || cp == '$' || cp == '%' || cp == '&' || cp == '@' ||
          cp == '#' || cp == '/' || cp == '+' || cp == '=' || cp == '<' || cp == '>' || cp == '*') {
        said += 1.0;
      }
    }
    const double seconds = (letters + 3.0 * wide) / 15.0 + said * 0.45;
    return VoiceBounds{
        static_cast<size_t>(seconds / 3.0 * 12.5),
        static_cast<size_t>((2.0 + 3.0 * seconds) * 12.5),
    };
  }

  [[nodiscard]] static bool circling(std::span<const VoiceFrame> frames) {
    if (frames.size() < kVoiceRoundWindow) return false;
    std::array<uint16_t, kVoiceRoundWindow> firsts{};
    const size_t base = frames.size() - kVoiceRoundWindow;
    for (size_t i = 0u; i < kVoiceRoundWindow; ++i) firsts[i] = frames[base + i][0];
    std::sort(firsts.begin(), firsts.end());
    const size_t uniq = static_cast<size_t>(std::unique(firsts.begin(), firsts.end()) - firsts.begin());
    return uniq < kVoiceRoundFew;
  }

  [[nodiscard]] const char* lost(std::span<const VoiceFrame> frames, bool ended) const {
    if (frames.size() > most) return "it ran on past its words";
    if (ended && frames.size() < least) return "it ended before its words";
    if (circling(frames)) return "it went round and round";
    return nullptr;
  }
};

// ---------------------------------------------------------------------------
// 3. `.voice` Shelf Format Reader (`shelf.rs` parity + SHA-256 verification)
// ---------------------------------------------------------------------------

struct VoiceProfile {
  std::string name;
  std::string sha256;
  bool is_no_ones = true;
  std::vector<float> speaker;                 // [1024]
  std::string said_words;                     // joined words of first `goes_on_from` clips
  std::vector<VoiceFrame> said_frames;        // concatenated frames of first `goes_on_from` clips
};

[[nodiscard]] inline bool is_valid_voice_name(std::string_view name) noexcept {
  if (name.empty() || name.size() > 64u) return false;
  if (!std::isalnum(static_cast<unsigned char>(name[0])) ||
      (name[0] >= 'A' && name[0] <= 'Z')) {
    return false;
  }
  for (unsigned char c : name) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    if (!ok) return false;
  }
  return true;
}

[[nodiscard]] inline std::string bytes_to_hex_lower(std::span<const uint8_t> bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2u);
  for (uint8_t b : bytes) {
    out.push_back(kHex[(b >> 4u) & 0xFu]);
    out.push_back(kHex[b & 0xFu]);
  }
  return out;
}

[[nodiscard]] inline bool parse_voice_file_bytes(
    std::span<const uint8_t> bytes,
    VoiceProfile& out,
    std::string& err) {
  namespace jw = kps::keel::native_json_wire;
  out = VoiceProfile{};
  if (bytes.size() < 16u) {
    err = "voice: file too small to be a .voice safetensors";
    return false;
  }
  uint64_t hdr_len = 0u;
  std::memcpy(&hdr_len, bytes.data(), sizeof(uint64_t));
  if (hdr_len == 0u || hdr_len > 16ull * 1024ull * 1024ull || 8u + hdr_len > bytes.size()) {
    err = "voice: invalid safetensors header length";
    return false;
  }
  const std::string_view hdr_sv(reinterpret_cast<const char*>(bytes.data() + 8u), static_cast<size_t>(hdr_len));
  const size_t data_base = 8u + static_cast<size_t>(hdr_len);

  try {
    const auto hdr = jw::object(hdr_sv);
    auto meta_it = hdr.find("__metadata__");
    if (meta_it == hdr.end()) {
      err = "voice: missing __metadata__";
      return false;
    }
    const auto meta = jw::object(meta_it->second);
    auto rec_it = meta.find("record");
    auto sha_it = meta.find("sha256");
    if (rec_it == meta.end() || sha_it == meta.end()) {
      err = "voice: missing record or sha256 in __metadata__";
      return false;
    }
    const std::string record_str = jw::string(rec_it->second);
    const std::string expected_sha = jw::string(sha_it->second);

    auto get_tensor_span = [&](const char* tname, std::string_view want_dtype,
                               std::vector<size_t>& out_shape,
                               std::span<const uint8_t>& out_span) -> bool {
      auto tit = hdr.find(tname);
      if (tit == hdr.end()) {
        err = std::string("voice: missing tensor '") + tname + "'";
        return false;
      }
      const auto tobj = jw::object(tit->second);
      const std::string dt = jw::string(tobj.at("dtype"));
      if (dt != want_dtype) {
        err = std::string("voice: tensor '") + tname + "' dtype is " + dt + ", expected " + std::string(want_dtype);
        return false;
      }
      out_shape.clear();
      for (const auto sv : jw::array(tobj.at("shape"))) {
        out_shape.push_back(static_cast<size_t>(jw::unsigned_integer(sv, "shape")));
      }
      const auto offs = jw::array(tobj.at("data_offsets"));
      if (offs.size() != 2u) {
        err = std::string("voice: invalid data_offsets for '") + tname + "'";
        return false;
      }
      const size_t a = static_cast<size_t>(jw::unsigned_integer(offs[0], "data_offsets[0]"));
      const size_t b = static_cast<size_t>(jw::unsigned_integer(offs[1], "data_offsets[1]"));
      if (b < a || data_base + b > bytes.size()) {
        err = std::string("voice: tensor '") + tname + "' offsets out of bounds";
        return false;
      }
      out_span = bytes.subspan(data_base + a, b - a);
      return true;
    };

    std::vector<size_t> sp_shape, co_shape;
    std::span<const uint8_t> sp_bytes, co_bytes;
    if (!get_tensor_span("speaker", "F32", sp_shape, sp_bytes)) return false;
    if (!get_tensor_span("codes", "U16", co_shape, co_bytes)) return false;

    if (sp_shape.size() != 1u || sp_shape[0] != kVoiceSpeakerDim ||
        sp_bytes.size() != kVoiceSpeakerDim * sizeof(float)) {
      err = "voice: speaker shape must be [2048] F32";
      return false;
    }
    if (co_shape.size() != 2u || co_shape[1] != kVoiceBooks ||
        co_bytes.size() != co_shape[0] * kVoiceBooks * sizeof(uint16_t)) {
      err = "voice: codes shape must be [N, 16] U16";
      return false;
    }

    // Verify exact shelf.rs SHA-256: sha256(record || speaker_raw || codes_raw).
    gemma4::Sha256Hasher h;
    h.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(record_str.data()), record_str.size()));
    h.update(sp_bytes);
    h.update(co_bytes);
    const std::string got_sha = bytes_to_hex_lower(h.finalize());
    if (got_sha != expected_sha) {
      err = "voice: sha256 mismatch (expected " + expected_sha + ", got " + got_sha + ")";
      return false;
    }

    const auto card = jw::object(record_str);
    const std::string form = jw::string(card.at("form"));
    if (form != kVoiceFormV1) {
      err = "voice: unsupported form '" + form + "'";
      return false;
    }
    out.name = jw::string(card.at("name"));
    if (!is_valid_voice_name(out.name)) {
      err = "voice: invalid name '" + out.name + "'";
      return false;
    }
    const std::string talker = jw::string(card.at("talker"));
    if (talker != kVoiceTalkerName) {
      err = "voice: made for talker '" + talker + "', expected '" + std::string(kVoiceTalkerName) + "'";
      return false;
    }
    out.sha256 = expected_sha;

    if (auto wit = card.find("whose"); wit != card.end()) {
      const auto wobj = jw::object(wit->second);
      const std::string wkind = jw::string(wobj.at("kind"));
      out.is_no_ones = (wkind == "no_ones");
    }

    out.speaker.resize(kVoiceSpeakerDim);
    std::memcpy(out.speaker.data(), sp_bytes.data(), sp_bytes.size());
    for (float v : out.speaker) {
      if (!std::isfinite(v)) {
        err = "voice: speaker vector contains non-finite value";
        return false;
      }
    }

    const size_t total_frames = co_shape[0];
    std::vector<VoiceFrame> all_frames(total_frames);
    for (size_t f = 0u; f < total_frames; ++f) {
      for (size_t b = 0u; b < kVoiceBooks; ++b) {
        const size_t off = (f * kVoiceBooks + b) * 2u;
        const uint16_t code = static_cast<uint16_t>(co_bytes[off]) |
                              static_cast<uint16_t>(static_cast<uint16_t>(co_bytes[off + 1u]) << 8u);
        if (code >= kVoiceCodes) {
          err = "voice: code out of range (>= 2048)";
          return false;
        }
        all_frames[f][b] = code;
      }
    }

    size_t goes_on_from = 1u;
    if (auto git = card.find("goes_on_from"); git != card.end()) {
      goes_on_from = static_cast<size_t>(jw::unsigned_integer(git->second, "goes_on_from"));
    }

    size_t frame_cursor = 0u;
    if (auto sit = card.find("said"); sit != card.end()) {
      const auto said_arr = jw::array(sit->second);
      const size_t take_clips = std::min(goes_on_from, said_arr.size());
      for (size_t ci = 0u; ci < said_arr.size(); ++ci) {
        const auto sobj = jw::object(said_arr[ci]);
        const std::string w = jw::string(sobj.at("words"));
        const size_t nf = static_cast<size_t>(jw::unsigned_integer(sobj.at("frames"), "frames"));
        if (frame_cursor + nf > total_frames) {
          err = "voice: said clip frame counts exceed codes tensor";
          return false;
        }
        if (ci < take_clips) {
          if (!out.said_words.empty()) out.said_words.push_back(' ');
          out.said_words += w;
          out.said_frames.insert(out.said_frames.end(),
                                 all_frames.begin() + static_cast<std::ptrdiff_t>(frame_cursor),
                                 all_frames.begin() + static_cast<std::ptrdiff_t>(frame_cursor + nf));
        }
        frame_cursor += nf;
      }
      if (frame_cursor != total_frames) {
        err = "voice: said clip frame sum disagrees with codes tensor";
        return false;
      }
    }
    return true;
  } catch (const std::exception& ex) {
    err = std::string("voice: parse error: ") + ex.what();
    return false;
  }
}

class VoiceShelf {
 public:
  [[nodiscard]] bool load_dir(const std::filesystem::path& dir, std::string& err) {
    voices_.clear();
    dir_ = dir;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
      err = "VoiceShelf: not a directory: " + dir.string();
      return false;
    }
    for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
      if (!ent.is_regular_file(ec)) continue;
      if (ent.path().extension() != ".voice") continue;
      const std::string stem = ent.path().stem().string();
      if (!is_valid_voice_name(stem)) continue;
      std::ifstream in(ent.path(), std::ios::binary);
      if (!in) continue;
      std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      VoiceProfile vp;
      std::string perr;
      if (!parse_voice_file_bytes(bytes, vp, perr)) {
        err = "VoiceShelf: failed loading " + ent.path().string() + ": " + perr;
        return false;
      }
      if (vp.name != stem) {
        err = "VoiceShelf: file " + ent.path().string() + " holds voice '" + vp.name + "'";
        return false;
      }
      voices_[vp.name] = std::move(vp);
    }
    return true;
  }

  [[nodiscard]] bool empty() const noexcept { return voices_.empty(); }
  [[nodiscard]] size_t size() const noexcept { return voices_.size(); }

  [[nodiscard]] std::vector<std::string> names() const {
    std::vector<std::string> out;
    out.reserve(voices_.size());
    for (const auto& [k, _] : voices_) out.push_back(k);
    std::sort(out.begin(), out.end());
    return out;
  }

  // Resolves a single voice name ("anna") or blend recipe ("anna(2)+leo(1)").
  [[nodiscard]] bool resolve(std::string_view spec, VoiceProfile& out, std::string& err) const {
    std::string trimmed = detail::trim_str(spec);
    if (trimmed.empty() || trimmed == "default") {
      if (auto it = voices_.find("anna"); it != voices_.end()) {
        out = it->second;
        return true;
      }
      if (!voices_.empty()) {
        auto ns = names();
        out = voices_.at(ns.front());
        return true;
      }
      err = "VoiceShelf: no voices loaded";
      return false;
    }

    std::vector<std::pair<std::string, float>> parts;
    size_t pos = 0u;
    while (pos <= trimmed.size()) {
      size_t plus = trimmed.find('+', pos);
      std::string part = detail::trim_str(
          (plus == std::string::npos) ? std::string_view(trimmed).substr(pos)
                                      : std::string_view(trimmed).substr(pos, plus - pos));
      if (part.empty()) {
        err = "voice: empty term in voice recipe";
        return false;
      }
      float weight = 1.0f;
      std::string name = part;
      if (part.back() == ')') {
        const size_t lp = part.find('(');
        if (lp == std::string::npos) {
          err = "voice: malformed weight in recipe";
          return false;
        }
        name = detail::trim_str(std::string_view(part).substr(0u, lp));
        const std::string ws = detail::trim_str(std::string_view(part).substr(lp + 1u, part.size() - lp - 2u));
        char* endp = nullptr;
        weight = std::strtof(ws.c_str(), &endp);
        if (endp == nullptr || *endp != '\0' || !std::isfinite(weight) || weight <= 0.0f) {
          err = "voice: weight must be > 0";
          return false;
        }
      }
      parts.emplace_back(std::move(name), weight);
      if (plus == std::string::npos) break;
      pos = plus + 1u;
    }

    if (parts.size() == 1u) {
      auto it = voices_.find(parts[0].first);
      if (it == voices_.end()) {
        err = "voice: no voice named '" + parts[0].first + "'";
        return false;
      }
      out = it->second;
      return true;
    }

    // Blend speakers (only no_ones voices, matching shelf.rs::blend).
    out = VoiceProfile{};
    out.name = trimmed;
    out.speaker.assign(kVoiceSpeakerDim, 0.0f);
    float total_w = 0.0f;
    for (const auto& [n, w] : parts) total_w += w;
    for (const auto& [n, w] : parts) {
      auto it = voices_.find(n);
      if (it == voices_.end()) {
        err = "voice: no voice named '" + n + "'";
        return false;
      }
      if (!it->second.is_no_ones) {
        err = "voice: '" + n + "' is a person's voice and cannot be blended";
        return false;
      }
      const float alpha = w / total_w;
      for (size_t i = 0u; i < kVoiceSpeakerDim; ++i) {
        out.speaker[i] += it->second.speaker[i] * alpha;
      }
    }
    return true;
  }

 private:
  std::filesystem::path dir_;
  std::unordered_map<std::string, VoiceProfile> voices_;
};

// ---------------------------------------------------------------------------
// 4. Qwen2 Byte-Level BPE Loader (`vocab.json` + `merges.txt` -> TokenizerTable)
// ---------------------------------------------------------------------------

[[nodiscard]] inline bool load_qwen2_bpe_from_dir(
    const std::filesystem::path& dir,
    kps::keel::TokenizerTable& out,
    std::string& err) {
  namespace jw = kps::keel::native_json_wire;
  out = kps::keel::TokenizerTable{};
  const auto vocab_path = dir / "vocab.json";
  const auto merges_path = dir / "merges.txt";

  std::ifstream vf(vocab_path, std::ios::binary);
  if (!vf) {
    err = "Qwen2BPE: cannot open " + vocab_path.string();
    return false;
  }
  const std::string vocab_str((std::istreambuf_iterator<char>(vf)), std::istreambuf_iterator<char>());

  std::ifstream mf(merges_path, std::ios::binary);
  if (!mf) {
    err = "Qwen2BPE: cannot open " + merges_path.string();
    return false;
  }

  try {
    const auto vobj = jw::object(vocab_str);
    uint64_t max_id = 0u;
    std::vector<std::pair<std::string, uint64_t>> pairs;
    pairs.reserve(vobj.size());
    for (const auto& [tok, val_sv] : vobj) {
      const uint64_t uid = jw::unsigned_integer(val_sv, "vocab id");
      if (uid > max_id) max_id = uid;
      pairs.emplace_back(tok, uid);
    }
    out.tokens.assign(static_cast<size_t>(max_id) + 1u, std::string{});
    for (auto& [tok, uid] : pairs) {
      out.tokens[static_cast<size_t>(uid)] = std::move(tok);
    }
    out.vocab = out.tokens.size();
    out.model = "gpt2";
    out.pre = "qwen2";
    out.path = dir.string();
    out.loaded = true;

    std::string line;
    int rank = 0;
    while (std::getline(mf, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty() || line[0] == '#') continue;
      out.bpe_ranks.emplace(std::move(line), rank++);
    }
    out.n_merges = static_cast<uint64_t>(rank);
    kps::keel::finalize_tokenizer_table(&out);
    if (!out.encode_ready) {
      err = "Qwen2BPE: finalize_tokenizer_table failed: " + out.note;
      return false;
    }
    return true;
  } catch (const std::exception& ex) {
    err = std::string("Qwen2BPE: parse error: ") + ex.what();
    return false;
  }
}

}  // namespace kps::keel::biweave_voice
