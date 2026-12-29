// SPDX-License-Identifier: Apache-2.0
// Does the promise-paid read brake hold its meaning on every shape of card?
//
// This compiles THE REAL SOURCE TEXT: real_ledger.inc is cut by muse_read_brake_ledger_check.sh out of
// serve/src/annul_muse_serve.cpp,
// verbatim. Nothing here is a paraphrase of the code it tests.
//
// Run: tools/muse_read_brake_ledger_check.sh

#include <cstdint>
#include <cstdio>
#include <string>
#include <cmath>

namespace {
#include "real_ledger.inc"
}  // namespace

static int failures = 0, checks = 0;
static void check(bool ok, const std::string& what) {
  ++checks;
  std::printf(ok ? "  ok    %s\n" : "  FAIL  %s\n", what.c_str());
  if (!ok) ++failures;
}
static bool near(double a, double b, double tol = 1e-9) { return std::fabs(a - b) <= tol; }

// What share of the wall reading actually got, over one earn/spend cycle.
static double realised_read_share(double write_tps, double floor_tps, double wave_ms) {
  ReadShareLedger l{};
  l.credit_ms = 0.0;                       // start neutral so the cycle is clean
  l.write_tps = write_tps;                 // as if already measured
  l.on_decode_wave(wave_ms, write_tps, floor_tps);
  const double read_ms = l.credit_ms;      // all of it is spendable on reading
  return read_ms / (read_ms + wave_ms);
}

int main() {
  const double F = 10.0;  // Configured writer tok/s floor beside cold reads.

  std::printf("\n== A. THE BRAKE IS THE PROMISE, not a per-card constant ==\n");
  check(near(ReadShareLedger::share_for(50.0, F), 0.80),
        "writers at 50 tok/s spare 80% of the wall (1 - 10/50)");
  check(near(ReadShareLedger::share_for(12.0, F), 1.0 - 10.0 / 12.0),
        "writers at 12 tok/s spare 16.7%");
  check(near(ReadShareLedger::share_for(100.0, F), 0.90),
        "writers at 100 are capped at the 90% ceiling, not given everything");
  check(near(ReadShareLedger::share_for(10.0, F), 0.10),
        "writers exactly AT the promise: reading keeps its guaranteed 10%, never 0");
  check(near(ReadShareLedger::share_for(4.0, F), 0.10),
        "writers BELOW the promise: still 10% - one slow writer cannot freeze reading");
  check(near(ReadShareLedger::share_for(50.0, 0.0), 0.90),
        "floor 0 (promise off): reading runs at the ceiling");
  check(near(ReadShareLedger::share_for(0.0, F), 0.90),
        "nothing measured yet: reading is not made to wait on a writer's number");

  std::printf("\n== B. THE SHARE IS REALISED, not just declared (earn/spend arithmetic) ==\n");
  for (double w : {12.0, 20.0, 50.0}) {
    const double want = ReadShareLedger::share_for(w, F);
    const double got = realised_read_share(w, F, 50.0);
    std::printf("        writers %5.1f tok/s -> share %.3f, realised %.3f\n", w, want, got);
    check(near(got, want, 1e-6), "writers at " + std::to_string((int)w) + ": realised == declared");
  }

  std::printf("\n== C. THE SAME BRAKE ON EVERY SHAPE OF CARD (this is the whole point) ==\n");
  {
    // A Strix wave and a pipeline-of-eight wave cost very different milliseconds.
    // The OLD brake counted steps, so the pipeline got 16 of them and the Strix 4.
    // The new one must realise the SAME share from either.
    const double strix = realised_read_share(20.0, F, 50.0);    // 50 ms waves
    const double pipe  = realised_read_share(20.0, F, 100.0);   // 100 ms waves
    const double tiny  = realised_read_share(20.0, F, 7.0);     // 7 ms waves
    std::printf("        50 ms wave %.4f · 100 ms wave %.4f · 7 ms wave %.4f\n", strix, pipe, tiny);
    check(near(strix, pipe, 1e-6) && near(strix, tiny, 1e-6),
          "wave cost does not change reading's share - the brake is wall time, not steps");
  }

  std::printf("\n== D. NO WRITERS, NO BRAKE ==\n");
  {
    ReadShareLedger l{};
    l.credit_ms = -9999.0;  // deep in debt
    check(l.may_read(/*has_active_decode=*/false),
          "a box with nothing writing reads freely whatever the ledger says");
    check(!l.may_read(/*has_active_decode=*/true), "with writers, debt stops the read");
  }

  std::printf("\n== E. A READ NEVER WAITS ON A NUMBER ONLY WRITING CAN PRODUCE ==\n");
  {
    ReadShareLedger fresh{};  // as constructed at startup
    check(fresh.may_read(/*has_active_decode=*/true),
          "cold start, writers present, nothing measured: the first read still runs");
    check(fresh.credit_ms > 0.0, "it starts with credit, not at zero");
  }

  std::printf("\n== F. CREDIT IS A FLOAT, NOT A BANK ==\n");
  {
    ReadShareLedger l{};
    for (int i = 0; i < 1000; ++i) l.on_decode_wave(100.0, 50.0, F);
    check(l.credit_ms <= ReadShareLedger::kCreditCapMs + 1e-9,
          "a long quiet spell cannot buy the right to starve the writers later");
    l.on_read_chunk(100000.0);
    check(!l.may_read(true), "one huge read puts it in debt and the next read waits");
    l.on_decode_wave(100.0, 50.0, F);
    check(l.credit_ms > -100000.0, "and a wave starts paying it back");
  }

  std::printf("\n== G. THE TWO BRAKES ARE SEPARATE (the pipeline ring keeps its own round count) ==\n");
  check(compute_pp_ring_rounds(/*warm=*/false, /*pp=*/true, 1) == 16,
        "the PP ring's own share is unchanged at 16 rounds");
  check(compute_pp_ring_rounds(/*warm=*/false, /*pp=*/false, 1) == 4,
        "and 4 on one card - byte-identical to the old stride math");
  check(compute_pp_ring_rounds(/*warm=*/true, /*pp=*/true, 4) == 1,
        "warm with 4 waiting still collapses to 1");

  std::printf("\n== H. A COLD READ MAY RUN ON WHEN THE BOX IS QUIET (Part 11 R2) ==\n");
  check(compute_read_chunks_per_turn(/*warm=*/false, /*decode=*/false, 0) == 4,
        "cold read, quiet box: 4 chunks a turn, where the old brake gave 1 for ever");
  check(compute_read_chunks_per_turn(/*warm=*/false, /*decode=*/true, 0) == 1,
        "with writers: 1 chunk, so the ledger overshoots by at most one chunk");
  check(compute_read_chunks_per_turn(/*warm=*/true, /*decode=*/false, 3) == 1,
        "co-arriving warm callers still go in lockstep");
  check(compute_read_chunks_per_turn(/*warm=*/true, /*decode=*/false, 1) == 4,
        "a lone warm caller on a quiet box runs on, as before");

  std::printf("\n== I. WHAT THE OLD BRAKE DID, for the record ==\n");
  {
    // Measured Arc Pro B70 figures: a 512-row read chunk 0.40 s; a decode wave 0.05 s
    // alone, 0.09-0.10 s with 4-8 writers.
    const double chunk = 400.0, wave1 = 50.0, wave8 = 100.0;
    const double old_1card = chunk / (chunk + 4 * wave1);
    const double old_pipe  = chunk / (chunk + 16 * wave8);
    std::printf("        OLD: one card, 4 steps  -> reading got %.1f%% of the wall\n", 100 * old_1card);
    std::printf("        OLD: pipeline, 16 steps -> reading got %.1f%% of the wall\n", 100 * old_pipe);
    const double now = ReadShareLedger::share_for(1000.0 / wave1, F);
    std::printf("        NEW: writers at %.0f tok/s        -> reading gets %.1f%%\n",
                1000.0 / wave1, 100 * now);
    check(old_pipe < 0.25, "the pipeline arm really did leave reading under a quarter");
    check(now > old_pipe, "the promise-paid brake gives reading more than that");
  }

  std::printf("\n%d checks, %d failures\n\n", checks, failures);
  return failures == 0 ? 0 : 1;
}
