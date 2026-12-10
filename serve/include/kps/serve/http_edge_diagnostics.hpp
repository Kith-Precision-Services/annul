// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once
#include "kps/serve/diagnostics.hpp"
#include <cstddef>
#include <cstdio>

namespace kps::serve {
// One FILE operation per complete record shares stdio's lock with native receipts.
inline void http_edge_chat_admitted(std::size_t bytes, std::FILE* out = stderr) {
  if (!diagnostics::verbose()) return;
  std::fprintf(out, "KPS-EDGE chat admitted bytes=%zu\n", bytes);
  std::fflush(out);
}
inline void http_edge_chat_completed(int status, std::size_t bytes, std::FILE* out = stderr) {
  if (!diagnostics::verbose()) return;
  std::fprintf(out, "KPS-EDGE chat completed status=%d bytes=%zu\n", status, bytes);
  std::fflush(out);
}
} // namespace kps::serve
