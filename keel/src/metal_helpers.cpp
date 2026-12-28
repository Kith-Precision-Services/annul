// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
#include "kps/keel/metal_helpers.hpp"

#include <Accelerate/Accelerate.h>

namespace kps::keel {
namespace {

BNNSNDArrayDescriptor matrix(const void* p, int32_t rows, int32_t cols, size_t stride, BNNSDataType type) {
  BNNSNDArrayDescriptor d{};
  d.layout = BNNSDataLayoutRowMajorMatrix;
  d.size[0] = static_cast<size_t>(cols);
  d.size[1] = static_cast<size_t>(rows);
  d.stride[0] = 1;
  d.stride[1] = stride;
  d.data = const_cast<void*>(p);
  d.data_type = type;
  return d;
}

}  // namespace

bool cpu_matrix_product(const uint16_t* w, int32_t rows, int32_t cols, const uint16_t* x, size_t x_stride,
                        int32_t tokens, float* z, size_t z_stride, int32_t threads, std::string& err) {
  // On an M3 Ultra the library does 3.0 trillion products a second up to some 3,000 rows and 1.1 from 4,096
  // on, where it leaves most of the matrix units idle. So a tall matrix goes in slices.
  constexpr int32_t kMostRows = 1664;
  const int32_t slices = (rows + kMostRows - 1) / kMostRows;
  static thread_local std::vector<char> work;
  BNNSFilterParameters how{};
  how.n_threads = static_cast<size_t>(threads);
  const auto b = matrix(x, cols, tokens, x_stride, BNNSDataTypeFloat16);
  for (int32_t i = 0; i < slices; ++i) {
    const int32_t from = rows * i / slices, n = rows * (i + 1) / slices - from;
    const auto a = matrix(w + static_cast<size_t>(from) * static_cast<size_t>(cols), n, cols, static_cast<size_t>(cols), BNNSDataTypeFloat16);
    const auto c = matrix(z + static_cast<size_t>(from) * z_stride, n, tokens, z_stride, BNNSDataTypeFloat32);
    const ssize_t need = BNNSMatMulWorkspaceSize(false, false, 1.0f, &a, &b, &c, &how);
    if (need > static_cast<ssize_t>(work.size())) work.resize(static_cast<size_t>(need));
    if (need < 0 || BNNSMatMul(false, false, 1.0f, &a, &b, &c, work.data(), &how) != 0) {
      err = "the CPU's matrix units refused a product of " + std::to_string(rows) + " x " + std::to_string(cols);
      return false;
    }
  }
  return true;
}

}  // namespace kps::keel
