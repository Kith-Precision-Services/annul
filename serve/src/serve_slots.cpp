// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#include "kps/serve/serve_slots.hpp"

#include <chrono>
#include <sstream>

namespace kps::serve {

ServeSlotPool::ServeSlotPool(uint64_t n_slots) {
  slots_.reserve(n_slots);
  for (uint64_t i = 0; i < n_slots; ++i) {
    slots_.push_back(ServeSlot{.id = i,
                               .busy = false,
                               .state = "idle",
                               .start_ms = 0.0,
                               .wall_ms = 0.0,
                               .note = ""});
  }
}

uint64_t ServeSlotPool::size() const {
  std::lock_guard<std::mutex> lock(mu_);
  return static_cast<uint64_t>(slots_.size());
}

int ServeSlotPool::acquire() {
  std::lock_guard<std::mutex> lock(mu_);
  for (auto& slot : slots_) {
    if (!slot.busy) {
      slot.busy = true;
      slot.state = "running";
      slot.start_ms = static_cast<double>(
          std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::high_resolution_clock::now().time_since_epoch())
              .count() /
          1000.0);
      return static_cast<int>(slot.id);
    }
  }
  return -1;
}

bool ServeSlotPool::release(uint64_t id) {
  std::lock_guard<std::mutex> lock(mu_);
  if (id >= slots_.size()) return false;
  auto& slot = slots_[id];
  if (!slot.busy) return false;
  slot.busy = false;
  slot.state = "idle";
  slot.wall_ms = 0.0;
  slot.note = "";
  return true;
}

uint64_t ServeSlotPool::busy_count() const {
  std::lock_guard<std::mutex> lock(mu_);
  uint64_t count = 0;
  for (const auto& slot : slots_) {
    if (slot.busy) ++count;
  }
  return count;
}

std::string ServeSlotPool::status_json() const {
  std::lock_guard<std::mutex> lock(mu_);
  std::ostringstream oss;
  oss << "{\"type\":\"slots\",\"summit\":\"S2\",\"slots\":[";
  bool first = true;
  uint64_t busy = 0;
  for (const auto& slot : slots_) {
    if (!first) oss << ",";
    first = false;
    if (slot.busy) ++busy;
    oss << "{\"id\":" << slot.id << ",\"busy\":" << (slot.busy ? "true" : "false")
        << ",\"state\":\"" << slot.state << "\"}";
  }
  oss << "],\"busy_count\":" << busy << ",\"total\":" << slots_.size() << "}";
  return oss.str();
}

}  // namespace kps::serve
