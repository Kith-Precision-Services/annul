// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
// KPS Serve — ServeSlotPool (S2-a). Thread-safe acquire/release for S2-c workers.
#pragma once
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace kps::serve {

struct ServeSlot {
  uint64_t id;
  bool busy;
  std::string state;  // idle|running|done|error
  double start_ms;
  double wall_ms;
  std::string note;
};

class ServeSlotPool {
 public:
  explicit ServeSlotPool(uint64_t n_slots = 16);
  uint64_t size() const;
  int acquire();  // slot id or -1 if full
  bool release(uint64_t id);
  uint64_t busy_count() const;
  std::string status_json() const;

 private:
  mutable std::mutex mu_;
  std::vector<ServeSlot> slots_;
};

}  // namespace kps::serve
