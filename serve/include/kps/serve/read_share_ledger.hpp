// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Shared promise-paid read-share brake (ReadShareLedger) and prefill turn ordering
// (ReadOrder: turns | arrival | shortest) across Annul Muse and NemoChonk servers.

#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

namespace kps::serve {

// Note: tools/muse_read_brake_ledger_check.sh extracts from kWarmShortPrefillTokens through
// the closing brace of struct ReadShareLedger verbatim into an anonymous namespace with only
// <cstdint>, <cstdio>, <string>, and <cmath> included. Keep this span self-contained and at
// column 0 so the standalone source-text proof compiles identically.

inline constexpr int32_t kWarmShortPrefillTokens = 2048;
inline constexpr int32_t kColdPrefillDecodeStride = 16;
// By arrival, a caller with up to this many new words keeps his place; a longer read, seconds of it, still waits for the rest.
inline constexpr int32_t kArrivalPrefillTokens = 8192;

// Single source of truth for warm/short prefill classification: strictly uses the
// initial suffix length (`total_new`), never the dwindling remaining count (`rem`),
// so a long cold prompt cannot hijack the warm lane for its final 2048 tokens.
[[nodiscard]] inline constexpr bool is_warm_or_short_prefill(int32_t initial_total_new) noexcept {
  return initial_total_new <= kWarmShortPrefillTokens;
}

// The PP cohort ring's OWN share: how many ring rounds run before the ring breaks for a
// waiting read. This is the pipeline ring's number and it is not the read brake. The two
// were one function and are now two, because they are two brakes in fact.
[[nodiscard]] inline constexpr int32_t compute_pp_ring_rounds(
    bool is_warm_or_short,
    bool pp_active,
    int32_t n_waiting_prefill,
    int32_t cold_steps = 0) noexcept {
  if (is_warm_or_short) {
    if (pp_active && n_waiting_prefill >= 4) return 1;
    return pp_active ? 4 : 2;
  }
  const int32_t base_cold_stride = (cold_steps > 0) ? cold_steps : (pp_active ? 16 : 4);
  const int32_t want_min = pp_active ? 2 : 1;
  const int32_t min_cold_stride = (want_min < base_cold_stride) ? want_min : base_cold_stride;
  const int32_t waiting = (n_waiting_prefill > 1) ? n_waiting_prefill : 1;
  const int32_t scaled = base_cold_stride / waiting;
  return (scaled < min_cold_stride) ? min_cold_stride
       : (scaled > base_cold_stride) ? base_cold_stride
                                     : scaled;
}

// THE OLD READ BRAKE, counted in decode steps. Kept only so both arms can be measured on
// one binary in one sitting behind --ration-legacy-steps, and then deleted.
[[nodiscard]] inline constexpr int32_t compute_prefill_decode_stride(
    bool is_warm_or_short,
    bool pp_active,
    int32_t n_waiting_prefill,
    int32_t cold_steps = 0) noexcept {
  return compute_pp_ring_rounds(is_warm_or_short, pp_active, n_waiting_prefill, cold_steps);
}

// How many read chunks one turn may take once the ledger has let the read run at all.
// The writers are protected by the ledger now, not by this, so the only reasons left to
// stop at one are fairness between callers who arrived together, and keeping the ledger's
// overshoot to a single chunk while writers are active.
[[nodiscard]] inline constexpr int32_t compute_read_chunks_per_turn(
    bool is_warm_or_short,
    bool has_active_decode,
    int32_t n_warm_prefilling) noexcept {
  if (has_active_decode) return 1;
  if (is_warm_or_short && n_warm_prefilling > 1) return 1;
  return 4;
}

[[nodiscard]] inline constexpr int32_t compute_prefill_max_steps(
    bool is_warm_or_short,
    bool has_active_decode,
    int32_t n_warm_prefilling) noexcept {
  if (!is_warm_or_short || has_active_decode || n_warm_prefilling > 1) return 1;
  return 4;
}

// THE READ BRAKE, counted in the promise itself.
//
// A writer must keep `floor` tok/s. Whatever time that promise can spare belongs to
// reading, and nothing else decides. So the brake needs no per-card constant: it is the
// same brake on a Strix, an Arc Pro and a pipeline of eight, because the only thing it
// reads is what the writers are actually getting on THIS card with THIS mind right now.
//
//   writers at 50 tok/s against a floor of 10 -> they can spare 80% of the wall to reading
//   writers at 12 tok/s against a floor of 10 -> they can spare 17%
//   writers at or under the promise           -> reading keeps only its guaranteed slice
//
// The guaranteed slice is never zero: one slow writer must not be able to freeze every
// read on the box for ever, or a caller's first token has no bound at all.
//
// Credit is earned in measured milliseconds by decode waves and spent in measured
// milliseconds by read chunks (or layer-group slices). A step count cannot do this: a decode
// step costs 0.05 s with one writer and 0.10 s with eight, so counting steps silently halves
// reading's real share exactly as a crowd grows (measured on a B70 & Strix Halo, 2026-12-28).
struct ReadShareLedger {
  static constexpr double kMinReadShare = 0.10;
  static constexpr double kMaxReadShare = 0.90;
  // Credit is a float, not a bank: about one read chunk's worth, so a long quiet spell
  // cannot buy a read the right to starve the writers when they come back.
  static constexpr double kCreditCapMs = 400.0;

  double credit_ms{kCreditCapMs};  // starts able to read: a read must never wait on a
                                   // number that only writing can produce
  double write_tps{0.0};           // measured per-writer tok/s, EMA over decode waves

  // The share of wall time reading may take while the writers hold their promise.
  [[nodiscard]] static double share_for(double observed_write_tps, double floor_tps) noexcept {
    if (!(floor_tps > 0.0)) return kMaxReadShare;        // no promise asked for
    if (!(observed_write_tps > 0.0)) return kMaxReadShare;  // nothing measured yet
    const double spare = 1.0 - (floor_tps / observed_write_tps);
    return (spare < kMinReadShare) ? kMinReadShare
         : (spare > kMaxReadShare) ? kMaxReadShare
                                   : spare;
  }

  [[nodiscard]] double share(double floor_tps) const noexcept {
    return share_for(write_tps, floor_tps);
  }

  // A decode wave ran for `step_ms` and each writer got `per_slot_tps`. It pays reading
  // the time the promise can spare.
  void on_decode_wave(double step_ms, double per_slot_tps, double floor_tps) noexcept {
    if (!(step_ms > 0.0)) return;
    if (per_slot_tps > 0.0) {
      write_tps = (write_tps <= 0.0) ? per_slot_tps : (0.75 * write_tps + 0.25 * per_slot_tps);
    }
    const double s = share(floor_tps);
    credit_ms += step_ms * (s / (1.0 - s));
    if (credit_ms > kCreditCapMs) credit_ms = kCreditCapMs;
  }

  // A read chunk (or layer-group slice) took `chunk_ms` of the wall. It spends what the writers paid.
  void on_read_chunk(double chunk_ms) noexcept {
    if (chunk_ms > 0.0) credit_ms -= chunk_ms;
  }

  // Reading runs while the writers have paid for it. With nobody writing there is no
  // promise to keep and no brake at all.
  [[nodiscard]] bool may_read(bool has_active_decode) const noexcept {
    return !has_active_decode || credit_ms >= 0.0;
  }

  void idle() noexcept {
    credit_ms = kCreditCapMs;
    write_tps = 0.0;
  }
};

// Who is read next (--warm-reads <turns|arrival|shortest>).
enum class ReadOrder {
  turns,     // callers with <= 2,048 new words take turns, a pass each, before anyone with more
  arrival,   // whoever came first is read to the end, up to kArrivalPrefillTokens (8,192)
  shortest,  // whoever has the least left to read; among equals whoever came first
};

[[nodiscard]] inline bool parse_read_order(std::string_view v, ReadOrder& out) noexcept {
  if (v == "turns") {
    out = ReadOrder::turns;
    return true;
  }
  if (v == "arrival") {
    out = ReadOrder::arrival;
    return true;
  }
  if (v == "shortest") {
    out = ReadOrder::shortest;
    return true;
  }
  return false;
}

[[nodiscard]] inline constexpr const char* read_order_name(ReadOrder o) noexcept {
  switch (o) {
    case ReadOrder::turns: return "turns";
    case ReadOrder::arrival: return "arrival";
    case ReadOrder::shortest: return "shortest";
  }
  return "turns";
}

struct PrefillCandidate {
  int32_t sid{-1};
  int32_t total_new{0};
  int32_t rem{0};
  uint64_t req_seq{0};
};

struct PrefillPick {
  int32_t sid{-1};
  int32_t rem{0};
  bool is_warm_or_short{false};
  int32_t n_warm{0};
  int32_t n_bound{0};
};

inline constexpr int32_t kTinyWarmDrainTokens = 64;
inline constexpr int32_t kTinyWarmDrainMaxSlots = 16;
inline constexpr int32_t kTinyWarmDrainMaxTotalTokens = 256;

[[nodiscard]] inline PrefillPick pick_next_tiny_warm_slot(
    const std::vector<PrefillCandidate>& cands) noexcept {
  PrefillPick out{};
  out.n_bound = static_cast<int32_t>(cands.size());
  const PrefillCandidate* best = nullptr;
  for (const auto& c : cands) {
    if (!is_warm_or_short_prefill(c.total_new) || c.rem <= 0 || c.rem > kTinyWarmDrainTokens) {
      continue;
    }
    if (!best || c.rem < best->rem || (c.rem == best->rem && c.req_seq < best->req_seq)) {
      best = &c;
    }
  }
  if (!best) return out;
  out.sid = best->sid;
  out.rem = best->rem;
  out.is_warm_or_short = true;
  out.n_warm = 1;
  return out;
}

[[nodiscard]] inline constexpr bool should_continue_tiny_warm_drain(
    const PrefillPick& next_pick,
    int32_t drained_slots,
    int32_t drained_tokens,
    int32_t pp_stages = 1) noexcept {
  if (next_pick.sid < 0 || next_pick.rem <= 0 || next_pick.rem > kTinyWarmDrainTokens) return false;
  const int32_t mult = (pp_stages >= 4) ? 4 : 1;
  if (drained_slots >= kTinyWarmDrainMaxSlots) return false;
  return (drained_tokens + next_pick.rem) <= (kTinyWarmDrainMaxTotalTokens * mult);
}

// Picks the next bound prefilling slot:
//  - ReadOrder::turns (default): warm/short slots (initial total_new <= 2048) strictly preempt
//    cold slots and round-robin fairly starting strictly after `last_warm_sid` (wrapping around).
//  - ReadOrder::arrival: whoever came first (up to kArrivalPrefillTokens = 8192) is read to the end.
//  - ReadOrder::shortest: whoever has the least left to read (`rem`); ties broken by oldest `req_seq`.
//  - Cold fallback: SJF by remaining tokens (ties broken by oldest `req_seq`).
[[nodiscard]] inline PrefillPick pick_next_prefill_slot(
    const std::vector<PrefillCandidate>& cands,
    int32_t last_warm_sid,
    ReadOrder order = ReadOrder::turns) noexcept {
  PrefillPick out{};
  out.n_bound = static_cast<int32_t>(cands.size());
  if (cands.empty()) return out;

  for (const auto& c : cands) {
    if (is_warm_or_short_prefill(c.total_new)) ++out.n_warm;
  }

  if (order != ReadOrder::turns) {
    const PrefillCandidate* first = nullptr;
    for (const auto& c : cands) {
      const bool sooner =
          !first ||
          (order == ReadOrder::shortest && c.rem != first->rem
               ? (c.rem < first->rem)
               : (c.req_seq < first->req_seq));
      if ((order == ReadOrder::shortest || c.total_new <= kArrivalPrefillTokens) && sooner) {
        first = &c;
      }
    }
    if (first) {
      out.sid = first->sid;
      out.rem = first->rem;
      out.is_warm_or_short = is_warm_or_short_prefill(first->total_new);
      return out;
    }
  }

  if (out.n_warm > 0) {
    out.is_warm_or_short = true;
    const PrefillCandidate* best_after = nullptr;
    const PrefillCandidate* best_wrap = nullptr;
    for (const auto& c : cands) {
      if (!is_warm_or_short_prefill(c.total_new)) continue;
      if (c.sid > last_warm_sid) {
        if (!best_after || c.sid < best_after->sid) best_after = &c;
      } else {
        if (!best_wrap || c.sid < best_wrap->sid) best_wrap = &c;
      }
    }
    const PrefillCandidate* pick = best_after ? best_after : best_wrap;
    out.sid = pick->sid;
    out.rem = pick->rem;
    return out;
  }

  const PrefillCandidate* best = nullptr;
  for (const auto& c : cands) {
    if (!best || c.rem < best->rem || (c.rem == best->rem && c.req_seq < best->req_seq)) {
      best = &c;
    }
  }
  out.sid = best->sid;
  out.rem = best->rem;
  out.is_warm_or_short = false;
  return out;
}

[[nodiscard]] inline PrefillPick pick_next_prefill_slot(
    const std::vector<PrefillCandidate>& cands,
    int32_t last_warm_sid,
    bool by_arrival) noexcept {
  return pick_next_prefill_slot(
      cands, last_warm_sid, by_arrival ? ReadOrder::arrival : ReadOrder::turns);
}

[[nodiscard]] inline constexpr double resolve_effective_read_floor_tps(
    double read_floor_tps,
    double min_slot_tps) noexcept {
  if (read_floor_tps >= 0.0) return read_floor_tps;
  return (min_slot_tps > 0.0) ? min_slot_tps : 10.0;
}

}  // namespace kps::serve
