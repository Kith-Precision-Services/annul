// SPDX-License-Identifier: Apache-2.0
// What one bench launch may touch, worked out from the launch itself, and the refusals that keep it inside that.
// On AMD a kernel that writes past its buffer faults, the driver resets the whole card, and every serve on that card loses its
// queue. So nothing here is a default: a launch states its shape, buffers are sized from it, and anything larger is refused.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace kps::kernel_bench {

// gate + up + SwiGLU, one weight matrix, word scoring over the 2-bit planes, or two weight matrices in one launch (Q and gate)
enum class Case { Mlp, Weights, Score, Pair };

struct Launch {
  std::string kernel;
  Case shape = Case::Weights;
  bool s4 = false;        // 4-bit activations
  int32_t code = 3;       // FITQ2 code: 0 t2, 1 t2p5, 2 t3, 3 t3p5, 4 t1p5
  int32_t M = 0, N = 0, K = 0;
  int32_t threads = 0;    // threads a group
  int32_t rows = 0;       // rows of M a group covers
  int32_t cols = 0;       // columns of N a group covers
  int32_t splits = 0;     // K splits; each writes its own M x N slice
};

struct Bytes {
  size_t tiles = 0, scale = 0, x = 0, x_scale = 0, signs = 0, y = 0, y_scale = 0;
};

inline constexpr int32_t kMaxRows = 4096, kMaxCols = 65536, kMaxWords = 262144, kMaxSplits = 64;

inline int32_t tile_words(int32_t code) noexcept {
  constexpr int32_t w[] = {16, 20, 24, 28, 12};
  return (code >= 0 && code <= 4) ? w[code] : 0;
}

// "kernel:threads:rows:cols:splits". Every field is required: a guessed shape is how a launch outgrows its buffers.
inline bool parse_shape(const std::string& spec, Launch& l, std::string& err) {
  const size_t p = spec.find(':');
  char tail = 0;
  l.kernel = spec.substr(0, p);
  if (p == std::string::npos || l.kernel.empty() ||
      std::sscanf(spec.c_str() + p, ":%d:%d:%d:%d%c", &l.threads, &l.rows, &l.cols, &l.splits, &tail) != 4) {
    err = "'" + spec + "' must be kernel:threads:rows:cols:splits";
    return false;
  }
  return true;
}

inline bool sane(const Launch& l, std::string& err) {
  const auto no = [&](const std::string& why) { err = "refusing " + l.kernel + ": " + why; return false; };
  if (tile_words(l.code) == 0) return no("unknown FITQ2 code " + std::to_string(l.code));
  if (l.M < 1 || l.M > kMaxRows) return no("rows M=" + std::to_string(l.M) + " outside 1.." + std::to_string(kMaxRows));
  const int32_t most = l.shape == Case::Score ? kMaxWords : kMaxCols;
  if (l.N < 16 || l.N > most || l.N % 16 != 0) return no("width N=" + std::to_string(l.N) + " must be a multiple of 16 up to " + std::to_string(most));
  if (l.shape == Case::Score && (l.M > 32 || l.K % 512 != 0)) return no("word scoring takes up to 32 rows and a width K that is a multiple of 512");
  if (l.K < 128 || l.K > kMaxCols || l.K % 128 != 0) return no("width K=" + std::to_string(l.K) + " must be a multiple of 128 up to " + std::to_string(kMaxCols));
  if (l.shape == Case::Mlp && l.N % 128 != 0) return no("an MLP width N=" + std::to_string(l.N) + " must be a multiple of 128");
  if (l.threads < 32 || l.threads > 1024 || l.threads % 32 != 0) return no("threads=" + std::to_string(l.threads));
  if (l.rows < 1 || l.cols < 1) return no("rows and cols a group must be positive");
  if (l.splits < 1 || l.splits > kMaxSplits) return no("splits=" + std::to_string(l.splits) + " outside 1.." + std::to_string(kMaxSplits));
  if (l.shape != Case::Weights && l.splits != 1) return no("only the weight kernels have a K split");
  return true;
}

// Call only on a launch that passed sane().
inline Bytes bytes_needed(const Launch& l) noexcept {
  const size_t M = static_cast<size_t>(l.M), N = static_cast<size_t>(l.N), K = static_cast<size_t>(l.K);
  Bytes b;
  if (l.shape == Case::Score) {  // two bit planes, FP16 row scales and activations, one score a word
    b.tiles = N * (K / 8);
    b.scale = N * 2;
    b.x = M * K * 2;
    b.y = M * N * 4;
    return b;
  }
  b.tiles = (N / 16) * (K / 16) * static_cast<size_t>(tile_words(l.code)) * 4;  // for a pair, room for the wider code twice
  b.scale = N * 4;
  b.x = l.s4 ? M * K / 2 : M * K;
  b.x_scale = M * (K / 128) * 8;
  b.signs = (N + 7) / 8;
  b.y = (l.shape == Case::Mlp) ? (l.s4 ? M * N / 2 : M * N) : M * N * 4 * static_cast<size_t>(l.shape == Case::Pair ? 2 : l.splits);
  b.y_scale = (l.shape == Case::Mlp) ? M * (N / 128) * 8 : 0;
  return b;
}

inline Bytes at_least(const Bytes& a, const Bytes& b) noexcept {
  return {std::max(a.tiles, b.tiles), std::max(a.scale, b.scale), std::max(a.x, b.x), std::max(a.x_scale, b.x_scale),
          std::max(a.signs, b.signs), std::max(a.y, b.y), std::max(a.y_scale, b.y_scale)};
}

// The last look before a launch: does it fit what was really allocated?
inline bool fits(const Launch& l, const Bytes& have, std::string& err) {
  if (!sane(l, err)) return false;
  const Bytes need = bytes_needed(l);
  const auto ok = [&](const char* what, size_t n, size_t h) {
    if (n <= h) return true;
    err = "refusing " + l.kernel + ": " + what + " needs " + std::to_string(n) + " bytes, " + std::to_string(h) + " allocated";
    return false;
  };
  return ok("weights", need.tiles, have.tiles) && ok("row scales", need.scale, have.scale) && ok("activations", need.x, have.x) &&
         ok("activation scales", need.x_scale, have.x_scale) && ok("signs", need.signs, have.signs) &&
         ok("output", need.y, have.y) && ok("output scales", need.y_scale, have.y_scale);
}

// Extra memory after every buffer. After an output it holds a pattern that is checked after each launch, and it is wide enough
// (four whole output slices) that a kernel one or two splits too far lands in it and is caught, instead of faulting the card.
inline size_t guard_bytes(const Launch& l) noexcept {
  const size_t slice = static_cast<size_t>(l.M) * static_cast<size_t>(l.N) * 4;
  return std::max<size_t>(size_t{4} << 20, 4 * slice);
}

inline constexpr uint8_t kGuardByte = 0xA5;

inline void fill_guard(std::span<uint8_t> g) noexcept { std::memset(g.data(), kGuardByte, g.size()); }

// Offset of the first byte a kernel changed, or -1.
inline int64_t first_broken(std::span<const uint8_t> g) noexcept {
  for (size_t i = 0; i < g.size(); ++i) {
    if (g[i] != kGuardByte) return static_cast<int64_t>(i);
  }
  return -1;
}

}  // namespace kps::kernel_bench
