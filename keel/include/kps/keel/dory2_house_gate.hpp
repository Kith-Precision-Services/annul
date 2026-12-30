// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — house loop-budget gate for Dory 2.0, isolated from stock
// recurrence.
//
// The gate chooses the loop budget BEFORE any recurrent conditioning
// exists (mirroring Incubator small/graph.rs fixed_loop_passes: the
// budget is fixed at dance start, before passes run). It never sees
// recurrent state, GDP state, or conditioning vectors, and it cannot
// alter stock learned delta / loop conditioning: run_elr_loops takes
// the chosen budget as a plain integer and derives tau = i/k,
// kappa = k/4 from it. A prefix of a budget-4 run is therefore never
// confused with stock budget 1.
//
// This increment ships only the fixed-budget plumbing (zero-effect at
// birth, like loop_ctrl::init_closed's gain/forget/query = 0). Any
// learned gate is a separate later experiment, run at equal fixed
// budgets, and must prove itself against the stock 1..4 comparison
// before it may choose. No learned gate exists in this header.
//
// Header-only, host C++20.

#pragma once

#include "kps/keel/dory2_loop.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace kps::keel::dory2 {

// Request-side features only. Deliberately no hidden state, no KV, no
// GDP state: the gate decides before recurrence begins.
struct BudgetRequest {
  std::optional<std::int32_t> explicit_k;  // caller-set budget, if any
  bool reasoning_requested = false;
  bool tool_context = false;
};

struct BudgetDecision {
  std::int32_t k = 2;  // stock default starting point (upstream README)
  bool from_explicit = false;
};

// A gate chooses a budget in 1..K from request features only.
using BudgetGateFn = std::function<std::optional<BudgetDecision>(const BudgetRequest&)>;

// Fixed-budget gate: explicit k wins; otherwise the configured default
// (2, per upstream guidance). Invalid explicit budgets are rejected,
// not clamped — a caller bug must fail, not silently change compute.
[[nodiscard]] inline std::optional<BudgetDecision> fixed_budget_gate(const BudgetRequest& req,
                                                                     std::int32_t default_k,
                                                                     std::int32_t max_k,
                                                                     std::string& err) {
  if (!valid_loop_budget(default_k, max_k)) {
    err = "fixed_budget_gate: default budget out of range";
    return std::nullopt;
  }
  if (req.explicit_k.has_value()) {
    if (!valid_loop_budget(*req.explicit_k, max_k)) {
      err = "fixed_budget_gate: explicit budget out of range 1..K";
      return std::nullopt;
    }
    return BudgetDecision{*req.explicit_k, true};
  }
  return BudgetDecision{default_k, false};
}

// Runs the ELR loop for one embedding, taking the budget from the gate
// FIRST. Conditioning is derived only from the returned k. The gate
// is called before any block function, and its decision is the only
// path into run_elr_loops.
[[nodiscard]] inline bool run_elr_loops_with_gate(std::span<const float> embedding, const BudgetRequest& req,
                                                  const BudgetGateFn& gate, std::int32_t max_k,
                                                  const InputBlockFn& input_block,
                                                  const RecurrentBlockFn& recurrent_block,
                                                  const OutputBlockFn& output_block,
                                                  const LoopConditioner& cond, const LoopSeam& seam,
                                                  const StateUpdate& upd, float rms_eps,
                                                  LoopRunResult& out, BudgetDecision& decision,
                                                  std::string& err) {
  if (!gate) {
    err = "run_elr_loops_with_gate: no gate supplied";
    return false;
  }
  std::optional<BudgetDecision> decided = gate(req);
  if (!decided.has_value()) {
    err = "run_elr_loops_with_gate: gate rejected the request";
    return false;
  }
  if (!valid_loop_budget(decided->k, max_k)) {
    err = "run_elr_loops_with_gate: gate returned invalid budget";
    return false;
  }
  decision = *decided;
  return run_elr_loops(embedding, decision.k, max_k, input_block, recurrent_block, output_block, cond,
                       seam, upd, rms_eps, out, err);
}

}  // namespace kps::keel::dory2
