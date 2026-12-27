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
  const auto a = matrix(w, rows, cols, static_cast<size_t>(cols), BNNSDataTypeFloat16);
  const auto b = matrix(x, cols, tokens, x_stride, BNNSDataTypeFloat16);
  const auto c = matrix(z, rows, tokens, z_stride, BNNSDataTypeFloat32);
  BNNSFilterParameters how{};
  how.n_threads = static_cast<size_t>(threads);
  static thread_local std::vector<char> work;
  const ssize_t need = BNNSMatMulWorkspaceSize(false, false, 1.0f, &a, &b, &c, &how);
  if (need > static_cast<ssize_t>(work.size())) work.resize(static_cast<size_t>(need));
  if (need < 0 || BNNSMatMul(false, false, 1.0f, &a, &b, &c, work.data(), &how) != 0) {
    err = "the CPU's matrix units refused a product of " + std::to_string(rows) + " x " + std::to_string(cols);
    return false;
  }
  return true;
}

}  // namespace kps::keel
