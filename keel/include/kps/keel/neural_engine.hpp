// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Matrix products on Apple's Neural Engine, through CoreML's public interface: Z = Q * X for a fixed
// matrix Q of 8-bit integers and a fixed number of tokens. The model file CoreML wants is written here,
// compiled once and kept; inputs and outputs lie in memory the CPU, the GPU and the Neural Engine share.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace kps::keel::neural_engine {

// Halves in shared memory, [rows][tokens], a row every stride() halves. It is page aligned, and size()
// is a multiple of the page, so it can become a Metal buffer without a copy.
class Plane {
 public:
  static std::unique_ptr<Plane> make(int32_t rows, int32_t tokens, std::string& err);
  ~Plane();
  [[nodiscard]] uint16_t* data() const noexcept;
  [[nodiscard]] size_t stride() const noexcept;
  [[nodiscard]] size_t size() const noexcept;
  [[nodiscard]] int32_t rows() const noexcept;
  [[nodiscard]] int32_t tokens() const noexcept;

  struct Impl;
  explicit Plane(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

struct ProductSpec {
  int32_t rows = 0, cols = 0, tokens = 0;
  // Z = scale * Q * X: keeps the sums inside a half's range. The caller takes it out again.
  float scale = 1.0f;
  // The inputs are taken in this many parts, whose products are added. On an M3 Ultra four parts of
  // 5,632 inputs run a quarter faster than one.
  int32_t parts = 4;
};

class Product {
 public:
  // `q` is [rows][cols]. The compiled model is kept as <dir>/<key>.mlmodelc and used again if it is there:
  // the key must name the weights, not only their shape. Fails where no Neural Engine would run it.
  static std::unique_ptr<Product> make(const ProductSpec& spec, const int8_t* q, const std::string& dir,
                                       const std::string& key, std::string& err);
  ~Product();
  // x is [cols][tokens], z [rows][tokens]. Blocks until the product stands in z.
  bool run(const Plane& x, Plane& z, std::string& err);
  [[nodiscard]] const ProductSpec& spec() const noexcept;

  struct Impl;
  explicit Product(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

[[nodiscard]] bool available() noexcept;

}  // namespace kps::keel::neural_engine
