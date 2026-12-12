// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Shared abstract tool-call constraint interface consumed by NativeVellumSampler
// across every Annul serve family (Hearth/gpt-oss Harmony, Vellum/Inkling,
// Inkwell, Nano) and every backend (Catalyst-AQL, Catalyst-CUDA, Catalyst-Metal,
// MLX, CPU).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace kps::keel {

class NativeToolConstraint {
 public:
  virtual ~NativeToolConstraint() = default;

  virtual std::size_t vocabulary_size() const = 0;

  // Returns true only when the constraint needs to filter tokens on this step.
  // Dormant phases (lazy "auto" prose, unconstrained thinking/analysis) return
  // false so NativeVellumSampler runs on its zero-overhead unconstrained path.
  virtual bool is_active() const = 0;

  // Exact per-token legality test for the current state (O(1) on fast paths).
  virtual bool is_token_allowed(std::uint32_t id) const = 0;

  // Packed 32-bit bitset of legal token IDs (bit id%32 of word id/32).
  // Only called when the model's unconstrained top candidates are illegal.
  virtual std::vector<std::uint32_t> allowed_words() const = 0;

  // Advance durable constraint state on an accepted generated token.
  // Note: must be called even when !is_active() so dormant lazy triggers
  // (e.g. Harmony call opener or Inkling <|content_invoke_tool_json|>) wake up.
  virtual bool accept_token(std::uint32_t id) = 0;

  // Lightweight independent probe clone for speculative draft pre-filtering.
  virtual std::unique_ptr<NativeToolConstraint> clone_probe() const { return nullptr; }

  // Observability: count how many decode steps actually had an illegal
  // unconstrained top candidate masked by this constraint.
  virtual std::uint64_t mask_fire_count() const { return 0; }
  virtual void record_mask_fire() const {}
};

}  // namespace kps::keel
