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
#include <string>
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

  // True when the constraint is in an unconstrained body phase (e.g. Harmony
  // analysis/final or Inkling thinking/dormant) where only 1-3 control/EOG IDs
  // are forbidden and is_token_allowed() is O(1) without bitmask scans.
  virtual bool is_fast_body_phase() const { return false; }

  // Hard dead-end safety net: if a constraint mask ever yields zero finite
  // legal tokens or encounters an unexpected transition, release the constraint
  // for the rest of the call so generation continues unconstrained cleanly.
  virtual bool is_released() const { return false; }
  virtual const char* release_reason() const { return ""; }
  virtual void release(const char* /*reason*/) {}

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
  // unconstrained top candidate masked by this constraint, and expose a
  // content-free structural state summary (phase/lex/ws_streak — never user text).
  virtual std::uint64_t mask_fire_count() const { return 0; }
  virtual void record_mask_fire() const {}
  virtual std::string diagnostic_state() const { return {}; }
};

}  // namespace kps::keel
