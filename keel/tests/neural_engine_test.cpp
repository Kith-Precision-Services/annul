// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
#undef NDEBUG
#include "kps/keel/neural_engine.hpp"

#include <unistd.h>

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <vector>

namespace ne = kps::keel::neural_engine;

int main() {
  std::printf("neural_engine_test\n");
  if (!ne::available()) {
    std::printf("  no Neural Engine here\nPASS\n");
    return 0;
  }
  const auto dir = std::filesystem::temp_directory_path() / ("annul_neural_engine_" + std::to_string(getpid()));
  std::string err;
  std::mt19937 rng(7u);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  for (const int parts : {1, 4}) {
    const ne::ProductSpec spec{.rows = 256, .cols = 2048, .tokens = 96, .scale = 1.0f / 256.0f, .parts = parts};
    std::vector<int8_t> q(static_cast<size_t>(spec.rows) * spec.cols);
    for (auto& v : q) v = static_cast<int8_t>(static_cast<int>(rng() % 228u) - 114);
    auto x = ne::Plane::make(spec.cols, spec.tokens, err);
    auto z = ne::Plane::make(spec.rows, spec.tokens, err);
    auto again = ne::Plane::make(spec.rows, spec.tokens, err);
    assert(x && z && again);
    for (int k = 0; k < spec.cols; ++k) {
      for (int t = 0; t < spec.tokens; ++t) {
        reinterpret_cast<__fp16*>(x->data())[static_cast<size_t>(k) * x->stride() + static_cast<size_t>(t)] = static_cast<__fp16>(normal(rng));
      }
    }
    const std::string key = "test" + std::to_string(parts);
    auto product = ne::Product::make(spec, q.data(), dir.string(), key, err);
    if (!product) std::fprintf(stderr, "%s\n", err.c_str());
    assert(product && product->run(*x, *z, err));
    double off = 0.0, all = 0.0;
    for (int r = 0; r < spec.rows; ++r) {
      for (int t = 0; t < spec.tokens; ++t) {
        double want = 0.0;
        for (int k = 0; k < spec.cols; ++k) {
          want += q[static_cast<size_t>(r) * spec.cols + k] *
                  static_cast<double>(reinterpret_cast<const __fp16*>(x->data())[static_cast<size_t>(k) * x->stride() + static_cast<size_t>(t)]);
        }
        want *= spec.scale;
        const double got = reinterpret_cast<const __fp16*>(z->data())[static_cast<size_t>(r) * z->stride() + static_cast<size_t>(t)];
        off += (got - want) * (got - want);
        all += want * want;
      }
    }
    std::printf("  %d part(s): error %.1e of the signal\n", parts, std::sqrt(off / all));
    assert(off <= all * 1e-4);
    // The same bits every time, also from the model that was kept.
    auto kept = ne::Product::make(spec, q.data(), dir.string(), key, err);
    assert(kept && kept->run(*x, *again, err));
    for (int r = 0; r < spec.rows; ++r) {
      assert(std::memcmp(z->data() + static_cast<size_t>(r) * z->stride(), again->data() + static_cast<size_t>(r) * again->stride(),
                         static_cast<size_t>(spec.tokens) * 2u) == 0);
    }
    // A kept model of other weights is refused, not believed.
    std::vector<int8_t> other = q;
    for (auto& v : other) v = static_cast<int8_t>(static_cast<int>(rng() % 228u) - 114);
    assert(!ne::Product::make(spec, other.data(), dir.string(), key, err));
    auto wrong = ne::Plane::make(spec.rows + 1, spec.tokens, err);
    assert(wrong && !product->run(*x, *wrong, err));
  }
  std::filesystem::remove_all(dir);
  std::printf("PASS\n");
  return 0;
}
