// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
// KPS Serve — BatchPack (S2-f-a). Thread-safe packed continuous batch bookkeeping.
#pragma once
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace kps::serve {

struct BatchSlotView {
  uint64_t slot_id;
  bool active;
  uint64_t tokens_queued;
};

class BatchPack {
 public:
  explicit BatchPack(uint64_t max_slots = 16);
  bool admit(uint64_t slot_id);
  bool release(uint64_t slot_id);
  // S2-f-c: bookkeeping only — tokens planned/queued on an active slot (not metal pack yet).
  bool queue_tokens(uint64_t slot_id, uint64_t n);
  uint64_t tokens_queued_total() const;
  uint64_t active_count() const;
  uint64_t capacity() const;
  // Snapshot of active slots for PackDecodePlanner (S2-f-h) — copy under lock.
  std::vector<BatchSlotView> snapshot_active() const;
  std::string status_json() const;

 private:
  mutable std::mutex mu_;
  std::unordered_map<uint64_t, BatchSlotView> slots_;
  uint64_t max_slots_;
};

std::string batch_pack_status_json(const BatchPack&);

}  // namespace kps::serve
