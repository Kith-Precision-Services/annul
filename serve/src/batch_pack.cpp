// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#include "kps/serve/batch_pack.hpp"

#include <sstream>
#include <iomanip>

namespace kps::serve {

BatchPack::BatchPack(uint64_t max_slots)
    : max_slots_(max_slots) {
}

bool BatchPack::admit(uint64_t slot_id) {
  std::lock_guard<std::mutex> lock(mu_);
  if (slots_.size() >= max_slots_) {
    return false;
  }
  if (slots_.find(slot_id) != slots_.end()) {
    return false;
  }
  slots_[slot_id] = {slot_id, true, 0};
  return true;
}

bool BatchPack::release(uint64_t slot_id) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = slots_.find(slot_id);
  if (it == slots_.end()) {
    return false;
  }
  slots_.erase(it);
  return true;
}

bool BatchPack::queue_tokens(uint64_t slot_id, uint64_t n) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = slots_.find(slot_id);
  if (it == slots_.end() || !it->second.active) return false;
  it->second.tokens_queued += n;
  return true;
}

uint64_t BatchPack::tokens_queued_total() const {
  std::lock_guard<std::mutex> lock(mu_);
  uint64_t t = 0;
  for (const auto& pair : slots_) t += pair.second.tokens_queued;
  return t;
}

uint64_t BatchPack::active_count() const {
  std::lock_guard<std::mutex> lock(mu_);
  return slots_.size();
}

uint64_t BatchPack::capacity() const {
  return max_slots_;
}

std::vector<BatchSlotView> BatchPack::snapshot_active() const {
  std::lock_guard<std::mutex> lock(mu_);
  std::vector<BatchSlotView> out;
  out.reserve(slots_.size());
  for (const auto& pair : slots_) {
    if (pair.second.active) out.push_back(pair.second);
  }
  return out;
}

std::string BatchPack::status_json() const {
  std::lock_guard<std::mutex> lock(mu_);
  uint64_t tq = 0;
  for (const auto& pair : slots_) tq += pair.second.tokens_queued;
  std::ostringstream oss;
  oss << "{"
      << "\"ok\":true,"
      << "\"active\":" << slots_.size() << ","
      << "\"capacity\":" << max_slots_ << ","
      << "\"tokens_queued_total\":" << tq << ","
      << "\"slots\":[";
  bool first = true;
  for (const auto& pair : slots_) {
    if (!first) oss << ",";
    first = false;
    const auto& view = pair.second;
    oss << "{"
        << "\"slot_id\":" << view.slot_id << ","
        << "\"active\":" << (view.active ? "true" : "false") << ","
        << "\"tokens_queued\":" << view.tokens_queued
        << "}";
  }
  oss << "]}";
  return oss.str();
}

std::string batch_pack_status_json(const BatchPack& pack) {
  return pack.status_json();
}

}  // namespace kps::serve
