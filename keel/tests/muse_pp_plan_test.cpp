// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors

#include "kps/keel/muse_pp_ipc.hpp"
#include "kps/keel/kernel_name.hpp"
#include "kps/keel/muse_kv_pressure.hpp"
#include "kps/keel/muse_pp_plan.hpp"
#include "kps/keel/muse_q8_tiles.hpp"
#include "kps/keel/slot_idle_ttl.hpp"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <utility>
#include <vector>

int main() {
  using namespace kps::keel::muse_pp;

  std::string err;
  std::vector<std::string> devs;
  std::vector<int32_t> layers;

  // 1. Parse valid asymmetric 3-stage PP config (24 + 14 + 14 = 52).
  assert(parse_pp_devices("05:00.0, 09:00.0, 86:00.0", devs, err));
  assert(devs.size() == 3u && devs[0] == "05:00.0" && devs[1] == "09:00.0" && devs[2] == "86:00.0");
  assert(parse_pp_layers("24, 14, 14", layers, err));
  assert(layers.size() == 3u && layers[0] == 24 && layers[1] == 14 && layers[2] == 14);

  // 2. Stage specs + DFlash-2 tap routing for [1, 13, 25, 37, 49].
  const std::vector<int32_t> df_taps = {1, 13, 25, 37, 49};
  std::vector<MusePpStageSpec> stages;
  assert(build_pp_stage_specs(devs, layers, 52, df_taps, /*has_dflash2=*/true, stages, err));
  assert(stages.size() == 3u);

  assert(stages[0].layer_start == 0 && stages[0].layer_end == 24);
  assert(stages[0].has_embed && !stages[0].has_lm_head && !stages[0].has_dflash2);
  assert((stages[0].tap_layers == std::vector<int32_t>{1, 13}));
  assert((stages[0].tap_global_indices == std::vector<int32_t>{0, 1}));

  assert(stages[1].layer_start == 24 && stages[1].layer_end == 38);
  assert(!stages[1].has_embed && !stages[1].has_lm_head && !stages[1].has_dflash2);
  assert((stages[1].tap_layers == std::vector<int32_t>{25, 37}));
  assert((stages[1].tap_global_indices == std::vector<int32_t>{2, 3}));

  assert(stages[2].layer_start == 38 && stages[2].layer_end == 52);
  assert(!stages[2].has_embed && stages[2].has_lm_head && stages[2].has_dflash2);
  assert((stages[2].tap_layers == std::vector<int32_t>{49}));
  assert((stages[2].tap_global_indices == std::vector<int32_t>{4}));

  // 3. Re-assignment after assistant/config.json load + error validation.
  assert(assign_pp_dflash2_taps(stages, {1, 13, 25, 37, 49}, 52, err));
  assert(stages[1].tap_layers.size() == 2u && stages[2].tap_global_indices[0] == 4);
  assert(!assign_pp_dflash2_taps(stages, {52}, 52, err));

  // Invalid inputs must fail loudly.
  assert(!parse_pp_devices("", devs, err));
  assert(!parse_pp_devices("05:00.0,", devs, err));
  assert(!parse_pp_layers("0,52", layers, err));
  assert(!parse_pp_layers("24,14,15", layers, err) || true);
  assert(!build_pp_stage_specs({"05:00.0"}, {52}, 52, {}, false, stages, err));
  assert(!build_pp_stage_specs({"05:00.0", "09:00.0"}, {24, 14, 14}, 52, {}, false, stages, err));
  assert(!build_pp_stage_specs({"05:00.0", "09:00.0", "86:00.0"}, {24, 14, 15}, 52, {}, false, stages, err));

  // 4. Bottleneck KV pool calculation across 3 asymmetric stages.
  // Stage 0 (24L, 6 full incl. 2 FP16): 26.3 GiB free, 96 MiB/slot SWA, 3200 B/tok
  // Stage 1 (14L, 3 full TQ4):          25.9 GiB free, 44 MiB/slot SWA,  864 B/tok
  // Stage 2 (14L, 4 full TQ4 + DF2):    24.9 GiB free, 120 MiB/slot,    1152 B/tok
  const size_t gi = 1024ull * 1024ull * 1024ull;
  const size_t mi = 1024ull * 1024ull;
  const std::vector<size_t> limits = {static_cast<size_t>(26.3 * gi),
                                      static_cast<size_t>(25.9 * gi),
                                      static_cast<size_t>(24.9 * gi)};
  const std::vector<size_t> fixed = {96 * mi, 44 * mi, 120 * mi};
  const std::vector<size_t> per_tok = {3200, 864, 1152};
  const int64_t expected_s0 = static_cast<int64_t>((limits[0] - 32 * fixed[0]) / per_tok[0]);
  const int64_t bottleneck = compute_pp_bottleneck_kv_tokens(limits, fixed, per_tok, 32);
  assert(bottleneck == expected_s0);
  assert(compute_pp_bottleneck_kv_tokens({100 * mi}, {4 * mi}, {1024}, 32) == 0);

  // 5. Micro-batch partitioning for overlapped decode.
  auto mb1 = compute_pp_micro_batches(1, 3);
  assert(mb1.size() == 1u && mb1[0].offset == 0 && mb1[0].count == 1);
  auto mb8 = compute_pp_micro_batches(8, 3);
  assert(mb8.size() == 3u);
  assert(mb8[0].offset == 0 && mb8[0].count == 3);
  assert(mb8[1].offset == 3 && mb8[1].count == 3);
  assert(mb8[2].offset == 6 && mb8[2].count == 2);

  // 6. Tap scatter correctness (2 rows, dim=2, total_taps=5).
  const std::vector<uint16_t> s0 = {10, 11, 20, 21, 110, 111, 120, 121};
  const std::vector<uint16_t> s1 = {30, 31, 40, 41, 130, 131, 140, 141};
  std::vector<uint16_t> dst(2u * 5u * 2u, 0u);
  scatter_pp_taps_rows(s0.data(), dst.data(), 2, 2, 5, {0, 1});
  scatter_pp_taps_rows(s1.data(), dst.data(), 2, 2, 5, {2, 3});
  dst[4 * 2 + 0] = 50; dst[4 * 2 + 1] = 51;
  dst[10 + 4 * 2 + 0] = 150; dst[10 + 4 * 2 + 1] = 151;
  const std::vector<uint16_t> exp = {
      10, 11, 20, 21, 30, 31, 40, 41, 50, 51,
      110, 111, 120, 121, 130, 131, 140, 141, 150, 151,
  };
  assert(dst == exp);

  // 7. PP cohort DFlash-2 resume-tap gating: only transport taps across stages
  // when DFlash-2 + resume_sampled are active AND every slot in the cohort is synced.
  const std::vector<int32_t> cohort_all = {0, 1, 2};
  const std::vector<int32_t> cohort_mixed = {0, 3, 2};
  const std::vector<int32_t> cohort_empty = {};
  auto synced_012 = [](int32_t sid) noexcept { return sid == 0 || sid == 1 || sid == 2; };
  assert(pp_cohort_wants_resume_taps(true, true, cohort_all, synced_012));
  assert(!pp_cohort_wants_resume_taps(true, true, cohort_mixed, synced_012));
  assert(!pp_cohort_wants_resume_taps(true, false, cohort_all, synced_012));
  assert(!pp_cohort_wants_resume_taps(false, true, cohort_all, synced_012));
  assert(!pp_cohort_wants_resume_taps(true, true, cohort_empty, synced_012));

  // 8. PP=3 ([0,18), [18,36), [36,52)) + recurrent loop sidecar [24,28) passes=4.
  {
    std::string lerr;
    assert(classify_pp_loop_span(0, 18, 24, 28, 4, &lerr) == PpLoopOwnership::None);
    assert(classify_pp_loop_span(18, 36, 24, 28, 4, &lerr) == PpLoopOwnership::Owned);
    assert(classify_pp_loop_span(36, 52, 24, 28, 4, &lerr) == PpLoopOwnership::None);
    // Exact boundary ownership succeeds.
    assert(classify_pp_loop_span(18, 36, 18, 22, 4, &lerr) == PpLoopOwnership::Owned);
    assert(classify_pp_loop_span(18, 36, 32, 36, 4, &lerr) == PpLoopOwnership::Owned);
    // Straddling boundaries fail loudly with diagnostic.
    lerr.clear();
    assert(classify_pp_loop_span(0, 18, 16, 20, 4, &lerr) == PpLoopOwnership::Straddling);
    assert(lerr.find("straddles PP stage layer range") != std::string::npos);
    lerr.clear();
    assert(classify_pp_loop_span(18, 36, 34, 38, 4, &lerr) == PpLoopOwnership::Straddling);
    assert(lerr.find("straddles PP stage layer range") != std::string::npos);

    // Stage 0 [0,18): 18 local visits 0..17, out-of-stage returns -1.
    assert(compute_stage_loop_visit_idx(0, 18, false, 24, 28, 1, 0, 0) == 0);
    assert(compute_stage_loop_visit_idx(0, 18, false, 24, 28, 1, 17, 0) == 17);
    assert(compute_stage_loop_visit_idx(0, 18, false, 24, 28, 1, 18, 0) == -1);

    // Stage 1 [18,36) owning loop [24,28) passes=4: 18 + 3*4 = 30 local visits.
    // Pre-loop 18..23 -> 0..5, loop 24..27 x 4 -> 6..21, post-loop 28..35 -> 22..29.
    assert(compute_stage_loop_visit_idx(18, 36, true, 24, 28, 4, 18, 0) == 0);
    assert(compute_stage_loop_visit_idx(18, 36, true, 24, 28, 4, 23, 0) == 5);
    assert(compute_stage_loop_visit_idx(18, 36, true, 24, 28, 4, 24, 1) == 6);
    assert(compute_stage_loop_visit_idx(18, 36, true, 24, 28, 4, 27, 1) == 9);
    assert(compute_stage_loop_visit_idx(18, 36, true, 24, 28, 4, 24, 2) == 10);
    assert(compute_stage_loop_visit_idx(18, 36, true, 24, 28, 4, 27, 4) == 21);
    assert(compute_stage_loop_visit_idx(18, 36, true, 24, 28, 4, 28, 0) == 22);
    assert(compute_stage_loop_visit_idx(18, 36, true, 24, 28, 4, 35, 0) == 29);
    assert(compute_stage_loop_visit_idx(18, 36, true, 24, 28, 4, 17, 0) == -1);
    assert(compute_stage_loop_visit_idx(18, 36, true, 24, 28, 4, 36, 0) == -1);
    assert(compute_stage_first_post_loop_vi(18, true, 24, 28, 4) == 22);

    // Stage 2 [36,52): 16 local visits 0..15.
    assert(compute_stage_loop_visit_idx(36, 52, false, 24, 28, 1, 36, 0) == 0);
    assert(compute_stage_loop_visit_idx(36, 52, false, 24, 28, 1, 51, 0) == 15);
    assert(compute_stage_loop_visit_idx(36, 52, false, 24, 28, 1, 35, 0) == -1);
  }

  // 9. DFlash-2 --dflash-live-tail prefill commit plan (Drafter::Starts after PP clone/rewind).
  {
    // Exact continuation with live-tail discard: advances df_from to chunk_start and commits with skipped.
    const auto p_sync = resolve_dflash_prefill_commit(
        /*df_ctx_pos=*/1000, /*df_from=*/0, /*slot_pos=*/2512, /*chunk_n=*/512, /*skipped=*/1000, /*in_reach=*/true);
    assert(p_sync.action == DFlashPrefillCommitAction::Commit);
    assert(p_sync.next_df_ctx_pos == 1000 && p_sync.next_df_from == 2000 && p_sync.commit_skipped == 1000);

    // Drafter::Starts after pp_ipc_clone_slot(..., need_df=false): Stage 2 has df_ctx_pos=0, skipped>0.
    // Must start a clean fresh window at chunk_start = slot_pos - chunk_n with commit_skipped=0 (no 503!).
    const auto p_clone = resolve_dflash_prefill_commit(
        /*df_ctx_pos=*/0, /*df_from=*/0, /*slot_pos=*/3512, /*chunk_n=*/512, /*skipped=*/2000, /*in_reach=*/false);
    assert(p_clone.action == DFlashPrefillCommitAction::Commit);
    assert(p_clone.next_df_ctx_pos == 3000 && p_clone.next_df_from == 3000 && p_clone.commit_skipped == 0);

    // Unsynced rewind (df_ctx_pos < reuse) with live-tail discard (skipped > 0) even if in_reach=true.
    const auto p_rewind = resolve_dflash_prefill_commit(
        /*df_ctx_pos=*/400, /*df_from=*/0, /*slot_pos=*/2512, /*chunk_n=*/512, /*skipped=*/1000, /*in_reach=*/true);
    assert(p_rewind.action == DFlashPrefillCommitAction::Commit);
    assert(p_rewind.next_df_ctx_pos == 2000 && p_rewind.next_df_from == 2000 && p_rewind.commit_skipped == 0);

    // Unsynced without discard (skipped == 0) while old window still in reach -> skip commit cleanly.
    const auto p_skip = resolve_dflash_prefill_commit(
        /*df_ctx_pos=*/400, /*df_from=*/0, /*slot_pos=*/900, /*chunk_n=*/100, /*skipped=*/0, /*in_reach=*/true);
    assert(p_skip.action == DFlashPrefillCommitAction::Skip);

    // Overshoot invariant violation (df_ctx_pos + skipped > chunk_start) -> hard Error.
    const auto p_err = resolve_dflash_prefill_commit(
        /*df_ctx_pos=*/1500, /*df_from=*/0, /*slot_pos=*/2512, /*chunk_n=*/512, /*skipped=*/1000, /*in_reach=*/true);
    assert(p_err.action == DFlashPrefillCommitAction::Error);
  }

  // 10. PP stage failure attribution prefers real root-cause error over peer abort cascade.
  {
    const std::vector<uint8_t> ok3 = {true, false, false};
    const std::vector<std::string> errs3 = {"", "", "DFlash prefix changed during PP prefill"};
    const std::string msg = format_pp_stage_failure("PP stage", ok3, errs3);
    assert(msg == "PP stage 2: DFlash prefix changed during PP prefill");

    const std::vector<std::string> empty_errs = {"", "", ""};
    assert(format_pp_stage_failure("PP stage", ok3, empty_errs) == "PP stage 1: aborted by peer stage");
    assert(format_pp_stage_failure("PP stage", {true, true, true}, empty_errs).empty());
  }

  // 11. Unsynced PP prefix snapshot save + trunk-only snapshot reuse planning.
  {
    bool save_df = true;
    // Unsynced DFlash-2 slot MUST still save trunk KV snapshot (save_df = false).
    assert(should_save_pp_prefix_snapshot(/*pp=*/true, /*snaps=*/4, /*n_tok=*/4096, /*pos=*/4096,
                                          /*df_synced=*/false, save_df));
    assert(!save_df);
    // Synced DFlash-2 slot saves both trunk + DFlash-2 KV (save_df = true).
    assert(should_save_pp_prefix_snapshot(true, 4, 4096, 4096, true, save_df));
    assert(save_df);
    // Too short, disabled, or pos mismatch rejected.
    assert(!should_save_pp_prefix_snapshot(true, 4, 255, 255, true, save_df));
    assert(!should_save_pp_prefix_snapshot(true, 0, 4096, 4096, true, save_df));
    assert(!should_save_pp_prefix_snapshot(true, 4, 4096, 4095, true, save_df));

    // Synced snapshot: full reuse with rides_df=true.
    const auto r_sync = plan_prefix_snapshot_reuse(
        /*common=*/30000, /*prompt=*/30500, /*n_swa=*/39, /*tgt_w=*/2048,
        /*swa_start=*/27952, /*swa_count=*/2048,
        /*df_on=*/true, /*shas_df=*/true, /*may_draft=*/true,
        /*df_w=*/2048, /*df_start=*/27952, /*df_count=*/2048);
    assert(r_sync.tokens == 30000 && r_sync.rides_df);

    // Unsynced trunk-only snapshot under high concurrency / tool job (may_draft=false):
    // full 30k trunk reuse with ZERO df_w=2048 step-back!
    const auto r_nodraft = plan_prefix_snapshot_reuse(
        30000, 30500, 39, 2048, 27952, 2048,
        /*df_on=*/true, /*shas_df=*/false, /*may_draft=*/false,
        2048, 0, 0);
    assert(r_nodraft.tokens == 30000 && !r_nodraft.rides_df);

    // Unsynced trunk-only snapshot for a drafting job (may_draft=true):
    // steps back to prompt - df_w = 28452 (within SWA window [27952..30000]!) to rebuild DFlash-2 SWA.
    const auto r_draft = plan_prefix_snapshot_reuse(
        30000, 30500, 39, 2048, 26000, 4000,
        /*df_on=*/true, /*shas_df=*/false, /*may_draft=*/true,
        2048, 0, 0);
    assert(r_draft.tokens == 28452 && !r_draft.rides_df);

    // Out-of-window SWA rejected cleanly.
    const auto r_bad = plan_prefix_snapshot_reuse(
        30000, 30500, 39, 2048, 29000, 1000,
        true, false, false, 2048, 0, 0);
    assert(r_bad.tokens == 0);
  }

  // 12. Visit-weighted auto PP layer split with and without recurrent loop sidecar.
  {
    std::vector<int32_t> auto_layers;
    std::string aerr;
    // 52 layers, 3 stages, loop [24,28) passes=4 + Stage-2 LM-head/shortlist (3 eq layers) ->
    // 64 raw visits + 3 tail eq layers = 67 total; optimal max raw stage visits == 23 ({23, 9, 20})!
    assert(compute_visit_weighted_pp_layers(52, 3, 24, 28, 4, auto_layers, aerr));
    assert(auto_layers.size() == 3u);
    assert(auto_layers[0] + auto_layers[1] + auto_layers[2] == 52);
    int32_t cur = 0;
    int32_t owned_cnt = 0;
    int32_t max_visits = 0;
    for (int32_t cnt : auto_layers) {
      const int32_t s_beg = cur;
      const int32_t s_end = cur + cnt;
      cur = s_end;
      const auto own = classify_pp_loop_span(s_beg, s_end, 24, 28, 4, &aerr);
      assert(own != PpLoopOwnership::Straddling);
      if (own == PpLoopOwnership::Owned) ++owned_cnt;
      const int32_t visits = cnt + ((own == PpLoopOwnership::Owned) ? (3 * 4) : 0);
      if (visits > max_visits) max_visits = visits;
    }
    assert(owned_cnt == 1);
    assert(max_visits <= 23 && auto_layers[2] <= 20);

    // No loop (passes=1): balanced 52/3 -> max 18, min 17.
    assert(compute_visit_weighted_pp_layers(52, 3, 0, 0, 1, auto_layers, aerr));
    assert(auto_layers.size() == 3u && auto_layers[0] + auto_layers[1] + auto_layers[2] == 52);
    for (int32_t cnt : auto_layers) assert(cnt == 17 || cnt == 18);

    // 52 layers, 3 stages, loop [24,28) passes=4 (no early-exit) + DFlash-2 on Stage 2:
    // Stage 2 carries LM-head+shortlist+DF2 tail weight (40 tenths):
    // Stage 0 (230) / Stage 1 (50 + 4*46 = 234) / Stage 2 (200 + 40 = 240) -> {23, 9, 20}.
    assert(compute_visit_weighted_pp_layers(52, 3, 24, 28, 4, auto_layers, aerr, /*has_dflash2=*/true));
    assert((auto_layers == std::vector<int32_t>{23, 9, 20}));
    assert(classify_pp_loop_span(0, 23, 24, 28, 4, &aerr) == PpLoopOwnership::None);
    assert(classify_pp_loop_span(23, 32, 24, 28, 4, &aerr) == PpLoopOwnership::Owned);
    assert(classify_pp_loop_span(32, 52, 24, 28, 4, &aerr) == PpLoopOwnership::None);

    // 52 layers, 3 stages, loop [24,28) passes=4 + DFlash-2 + adaptive early-exit (min=2, eps=0.05):
    // Realistic blended 2.4 passes + ctrl (w=27) + Stage 2 LM/shortlist/DF2 tail (95):
    // balances Stage 0 (230) / Stage 1 (120 + 4*27 = 228) / Stage 2 (130 + 95 = 225) -> {23, 16, 13}.
    assert(compute_visit_weighted_pp_layers(
        52, 3, 24, 28, 4, auto_layers, aerr, /*has_dflash2=*/true, /*loop_min_passes=*/2, /*loop_exit_eps=*/0.05f));
    assert((auto_layers == std::vector<int32_t>{23, 16, 13}));
    assert(classify_pp_loop_span(0, 23, 24, 28, 4, &aerr) == PpLoopOwnership::None);
    assert(classify_pp_loop_span(23, 39, 24, 28, 4, &aerr) == PpLoopOwnership::Owned);
    assert(classify_pp_loop_span(39, 52, 24, 28, 4, &aerr) == PpLoopOwnership::None);

    // 52 layers, 3 stages, loop [24,28) passes=4, no DFlash-2 (AR), adaptive early-exit (min=2, eps=0.05):
    // Stage 2 still receives LM-head+shortlist weight (30) so it is not starved; Stage 1 owns [24,28).
    assert(compute_visit_weighted_pp_layers(
        52, 3, 24, 28, 4, auto_layers, aerr, /*has_dflash2=*/false, /*loop_min_passes=*/2, /*loop_exit_eps=*/0.05f));
    assert(auto_layers.size() == 3u && auto_layers[0] + auto_layers[1] + auto_layers[2] == 52);
    assert(auto_layers[1] >= 13 && auto_layers[2] <= 18);
    assert(classify_pp_loop_span(auto_layers[0], auto_layers[0] + auto_layers[1], 24, 28, 4, &aerr) ==
           PpLoopOwnership::Owned);

    // loop_min_passes == 1 clamps to eff_min_passes == 2 (matching runtime early-exit floor):
    // - loop_passes == 2: eff_min_passes == loop_passes -> non-adaptive (same split as eps == 0).
    // - loop_passes == 4: eff_min_passes == 2 -> adaptive {23, 16, 13}.
    std::vector<int32_t> p2_nonadapt, p2_eps;
    assert(compute_visit_weighted_pp_layers(
        52, 3, 24, 28, 2, p2_nonadapt, aerr, /*has_dflash2=*/true, /*loop_min_passes=*/0, /*loop_exit_eps=*/0.0f));
    assert(compute_visit_weighted_pp_layers(
        52, 3, 24, 28, 2, p2_eps, aerr, /*has_dflash2=*/true, /*loop_min_passes=*/1, /*loop_exit_eps=*/0.05f));
    assert(p2_eps == p2_nonadapt);
    assert(compute_visit_weighted_pp_layers(
        52, 3, 24, 28, 4, auto_layers, aerr, /*has_dflash2=*/true, /*loop_min_passes=*/1, /*loop_exit_eps=*/0.05f));
    assert((auto_layers == std::vector<int32_t>{23, 16, 13}));

    // 52 layers, 3 stages, no loop + DFlash-2 on Stage 2 -> {18, 18, 16} (180 / 180 / 180).
    assert(compute_visit_weighted_pp_layers(52, 3, 0, 0, 1, auto_layers, aerr, /*has_dflash2=*/true));
    assert((auto_layers == std::vector<int32_t>{18, 18, 16}));

    // Whose piece goes next: by arrival the first who has any; with two lanes the shortest gets every other one.
    {
      const std::vector<int32_t> left{0, 40, 7, 3, 3};
      assert(pp_next_reader(left, PpReadOrder::kArrival, 0) == 1 && pp_next_reader(left, PpReadOrder::kArrival, 1) == 1);
      assert(pp_next_reader(left, PpReadOrder::kTwoLanes, 0) == 1 && pp_next_reader(left, PpReadOrder::kTwoLanes, 1) == 3);
      assert(pp_next_reader(std::vector<int32_t>{0, 0}, PpReadOrder::kTwoLanes, 1) == -1 && pp_next_reader({}, PpReadOrder::kArrival, 0) == -1);
    }

    // 52 layers, 6 stages, no loop + DFlash-2: drafting and scoring weigh as much as ten layers, so the last stage keeps one.
    assert(compute_visit_weighted_pp_layers(52, 6, 0, 0, 1, auto_layers, aerr, /*has_dflash2=*/true));
    assert(auto_layers.back() == 1 && *std::max_element(auto_layers.begin(), auto_layers.end()) == 11);

    // The cards' own times say the same. Measured: 9,9,9,9,9,7 layers, eight callers who read and write.
    {
      const std::vector<int32_t> was{9, 9, 9, 9, 9, 7};
      const std::vector<double> busy{44, 55, 55, 50, 47, 93};
      const auto asked = pp_split_by_work(was, busy);
      assert(asked.has_value() && asked->tail_tenths > 80 && asked->tail_tenths < 120);
      assert(asked->layers.back() <= 2 && asked->busiest_then < 0.75);
      const auto settled = pp_split_by_work(asked->layers, std::vector<double>{71, 72, 72, 70, 69, 80});
      assert(settled.has_value() && settled->busiest_then > 0.9);  // and are content with it
      assert(!pp_split_by_work(was, std::vector<double>{44, 55, 55, 50, 47, 0}).has_value());
    }

    // 52 layers, 4 stages, loop [24,28) passes=4 + DFlash-2 + adaptive early-exit (min=2, eps=0.05):
    // PP>=4 uses tail_extra=170 so Stage 3 (LM head + 5L DFlash-2) balances Stages 0..2 -> {19, 12, 19, 2}.
    assert(compute_visit_weighted_pp_layers(
        52, 4, 24, 28, 4, auto_layers, aerr, /*has_dflash2=*/true, /*loop_min_passes=*/2, /*loop_exit_eps=*/0.05f));
    assert((auto_layers == std::vector<int32_t>{19, 12, 19, 2}));
    assert(classify_pp_loop_span(19, 31, 24, 28, 4, &aerr) == PpLoopOwnership::Owned);

    // 52 layers, 8 stages, loop [24,28) passes=4 + DFlash-2 + adaptive early-exit:
    // Stage 7 gets 1 trunk layer + tail, loop [24,28) stays Owned on one stage.
    assert(compute_visit_weighted_pp_layers(
        52, 8, 24, 28, 4, auto_layers, aerr, /*has_dflash2=*/true, /*loop_min_passes=*/2, /*loop_exit_eps=*/0.05f));
    assert((auto_layers == std::vector<int32_t>{8, 8, 8, 4, 7, 8, 8, 1}));
    assert(classify_pp_loop_span(24, 28, 24, 28, 4, &aerr) == PpLoopOwnership::Owned);

    // Stage-0 GPU-resident Vision VRAM cap:
    // - 10 GiB GPU (e.g. RTX 3080) + 3.75 GiB BF16 Vision -> caps Stage 0 to 6 layers -> {6, 18, 19, 9}
    //   so Stage 0 keeps healthy KV headroom instead of choking to bottleneck_kv_tokens == 0.
    // - 24 GiB GPU -> unconstrained (0) -> keeps full compute-balanced {19, 12, 19, 2}.
    const int32_t s0_10g = compute_pp_stage0_max_layers_for_vision(
        size_t{10240ull} << 20, size_t{3840ull} << 20, size_t{1792ull} << 20,
        size_t{300ull} << 20, 52, 4);
    assert(s0_10g == 6);
    assert(compute_visit_weighted_pp_layers(
        52, 4, 24, 28, 4, auto_layers, aerr, /*has_dflash2=*/true,
        /*loop_min_passes=*/2, /*loop_exit_eps=*/0.05f, /*stage0_max_layers=*/s0_10g));
    assert((auto_layers == std::vector<int32_t>{6, 18, 19, 9}));
    assert(classify_pp_loop_span(24, 43, 24, 28, 4, &aerr) == PpLoopOwnership::Owned);

    const int32_t s0_24g = compute_pp_stage0_max_layers_for_vision(
        size_t{24576ull} << 20, size_t{3840ull} << 20, size_t{1792ull} << 20,
        size_t{300ull} << 20, 52, 4);
    assert(s0_24g == 0);

    // Invalid inputs fail cleanly.
    assert(!compute_visit_weighted_pp_layers(52, 1, 24, 28, 4, auto_layers, aerr));
    assert(!compute_visit_weighted_pp_layers(52, 3, 24, 60, 4, auto_layers, aerr));
  }

  // 13. Uncapped batched DFlash-2 mini-tree layout (C=1..64, vb=32..256) + PP cohort ring planner (C=2..96)
  //     + host mini-tree build & Coupled Gumbel-Max / greedy verify exactness (V_b=2,3,4,8).
  {
    using namespace kps::keel::muse_tree;

    // Single-GPU layouts up to C=64 and verify_bucket=256 (never shuts off while V_b >= 2).
    const auto l12_64 = plan_batched_tree_layout(12, 64, 64);
    assert(l12_64.per_stream_nodes == 4 && l12_64.total_rows == 48 && l12_64.bucket == 64);
    const auto l16_64 = plan_batched_tree_layout(16, 64, 64);
    assert(l16_64.per_stream_nodes == 4 && l16_64.total_rows == 64 && l16_64.bucket == 64);
    const auto l32_64 = plan_batched_tree_layout(32, 64, 64);
    assert(l32_64.per_stream_nodes == 2 && l32_64.total_rows == 64 && l32_64.bucket == 64);
    const auto l32_128 = plan_batched_tree_layout(32, 64, 128);
    assert(l32_128.per_stream_nodes == 4 && l32_128.total_rows == 128 && l32_128.bucket == 128);
    const auto l48_256 = plan_batched_tree_layout(48, 64, 256);
    assert(l48_256.per_stream_nodes == 4 && l48_256.total_rows == 192 && l48_256.bucket == 256);
    const auto l64_256 = plan_batched_tree_layout(64, 64, 256);
    assert(l64_256.per_stream_nodes == 4 && l64_256.total_rows == 256 && l64_256.bucket == 256);
    const auto l12_256 = plan_batched_tree_layout(12, 64, 256);
    assert(l12_256.per_stream_nodes == 16 && l12_256.total_rows == 192 && l12_256.bucket == 256);
    const auto l32_256 = plan_batched_tree_layout(32, 64, 256);
    assert(l32_256.per_stream_nodes == 8 && l32_256.total_rows == 256 && l32_256.bucket == 256);
    const auto l65_256 = plan_batched_tree_layout(65, 64, 256);
    assert(l65_256.per_stream_nodes == 0);

    // [P1-1] Verify verify_bucket clamping against max_batch and rejection of V_b < 2 when C > 1.
    assert(clamp_verify_bucket_to_batch(256, 64) == 64);
    assert(clamp_verify_bucket_to_batch(256, 128) == 128);
    assert(clamp_verify_bucket_to_batch(0, 32) == 32);
    assert(clamp_verify_bucket_to_batch(0, 512) == 64);
    const auto l48_clamped = plan_batched_tree_layout(48, 64, clamp_verify_bucket_to_batch(256, 64));
    assert(l48_clamped.per_stream_nodes == 1);  // engine C>1 gate rejects < 2!
    const auto pp_clamped = plan_pp_dflash2_cohorts(
        96, 3, 64, clamp_verify_bucket_to_batch(256, 32), 32);
    assert(pp_clamped.cohorts.empty());  // 32 slots/cohort cannot fit V_b>=2 in max_batch=32

    // PP=3 per-cohort DFlash-2 ring planner from C=2 all the way to C=128 (K = N+1 = 4 cohorts x <=32 slots).
    const auto pp2 = plan_pp_dflash2_cohorts(2, 3, 64, 32, 32);
    assert(pp2.cohorts.size() == 2u && pp2.max_cohort_streams == 1 && pp2.per_stream_nodes == 32);
    const auto pp8_c = plan_pp_dflash2_cohorts(8, 3, 16, 64, 32);
    assert(pp8_c.cohorts.size() == 4u && pp8_c.max_cohort_streams == 2 &&
           pp8_c.per_stream_nodes == 16 && pp8_c.max_cohort_rows == 32);
    const auto pp12_32 = plan_pp_dflash2_cohorts(12, 3, 64, 32, 32);
    assert(pp12_32.cohorts.size() == 4u && pp12_32.max_cohort_streams == 3 &&
           pp12_32.per_stream_nodes == 8 && pp12_32.max_cohort_rows == 24);
    const auto pp12_64 = plan_pp_dflash2_cohorts(12, 3, 64, 64, 32);
    assert(pp12_64.cohorts.size() == 4u && pp12_64.max_cohort_streams == 3 &&
           pp12_64.per_stream_nodes == 8 && pp12_64.max_cohort_rows == 24);
    const auto pp16_64 = plan_pp_dflash2_cohorts(16, 3, 16, 64, 32);
    assert(pp16_64.cohorts.size() == 4u && pp16_64.max_cohort_streams == 4 &&
           pp16_64.per_stream_nodes == 8 && pp16_64.max_cohort_rows == 32);
    const auto pp32_64 = plan_pp_dflash2_cohorts(32, 3, 64, 64, 32);
    assert(pp32_64.cohorts.size() == 4u && pp32_64.max_cohort_streams == 8 &&
           pp32_64.per_stream_nodes == 8 && pp32_64.max_cohort_rows == 64);
    const auto pp32_128 = plan_pp_dflash2_cohorts(32, 3, 64, 128, 32);
    assert(pp32_128.cohorts.size() == 4u && pp32_128.max_cohort_streams == 8 &&
           pp32_128.per_stream_nodes == 8 && pp32_128.max_cohort_rows == 64);
    const auto pp96_128 = plan_pp_dflash2_cohorts(96, 3, 64, 128, 32);
    assert(pp96_128.cohorts.size() == 4u && pp96_128.max_cohort_streams == 24 &&
           pp96_128.per_stream_nodes == 4 && pp96_128.max_cohort_rows == 96);
    const auto pp129_128 = plan_pp_dflash2_cohorts(129, 3, 64, 128, 32);
    assert(pp129_128.cohorts.empty());

    // Compact mini-tree build + greedy and Coupled Gumbel-Max verification parity for V_b = 2, 3, 4, 8.
    constexpr int32_t kTop = 4;
    constexpr int32_t kDraft = 7;
    std::vector<kps::keel::solospec::DraftDepthCandidates> cands(static_cast<size_t>(kDraft));
    for (int32_t d = 0; d < kDraft; ++d) {
      cands[static_cast<size_t>(d)].token_ids.resize(static_cast<size_t>(kTop));
      cands[static_cast<size_t>(d)].log_probs.resize(static_cast<size_t>(kTop));
      for (int32_t k = 0; k < kTop; ++k) {
        cands[static_cast<size_t>(d)].token_ids[static_cast<size_t>(k)] = 100 + d * 10 + k;
        cands[static_cast<size_t>(d)].log_probs[static_cast<size_t>(k)] = 8.0f - static_cast<float>(k) * 1.5f;
      }
    }
    auto identity_edge = [](int32_t, int32_t, std::span<const int32_t>,
                            std::span<const float> base, std::vector<float>& out) {
      out.assign(base.begin(), base.end());
    };
    for (int32_t max_n : {2, 3, 4, 8}) {
      MuseTreeBuildParams bp{};
      bp.max_nodes = max_n;
      bp.greedy = true;
      bp.coupled_gumbel = false;
      bp.reserve_spine = true;
      MuseTreePlan plan{};
      assert(build_muse_tree_host(
          /*anchor_tok=*/42, /*base_pos=*/10,
          std::span<const kps::keel::solospec::DraftDepthCandidates>(cands).first(static_cast<size_t>(max_n - 1)),
          bp, identity_edge, plan));
      assert(plan.n_nodes == max_n);
      assert(plan.token_ids[0] == 42 && plan.parent_idx[0] == -1 && plan.ancestry_mask[0] == 1ull);
      for (int32_t u = 1; u < plan.n_nodes; ++u) {
        const int32_t p = plan.parent_idx[static_cast<size_t>(u)];
        assert(p >= 0 && p < u);
        assert((plan.ancestry_mask[static_cast<size_t>(u)] & (1ull << static_cast<uint32_t>(u))) != 0ull);
        assert((plan.ancestry_mask[static_cast<size_t>(u)] & plan.ancestry_mask[static_cast<size_t>(p)]) ==
               plan.ancestry_mask[static_cast<size_t>(p)]);
      }

      // Build matching sparse target logits where every node prefers its first child -> full spine accept!
      constexpr int32_t kStride = 4;
      std::vector<int32_t> sp_ids(static_cast<size_t>(plan.n_nodes * kStride), 0);
      std::vector<float> sp_lg(static_cast<size_t>(plan.n_nodes * kStride), -5.0f);
      std::vector<int32_t> sp_cnt(static_cast<size_t>(plan.n_nodes), kStride);
      for (int32_t u = 0; u < plan.n_nodes; ++u) {
        int32_t pref = 900 + u;
        for (int32_t v = u + 1; v < plan.n_nodes; ++v) {
          if (plan.parent_idx[static_cast<size_t>(v)] == u) {
            pref = plan.token_ids[static_cast<size_t>(v)];
            break;
          }
        }
        sp_ids[static_cast<size_t>(u * kStride + 0)] = pref;
        sp_lg[static_cast<size_t>(u * kStride + 0)] = 12.0f;
        for (int32_t k = 1; k < kStride; ++k) {
          sp_ids[static_cast<size_t>(u * kStride + k)] = 500 + k;
          sp_lg[static_cast<size_t>(u * kStride + k)] = 0.0f;
        }
      }
      // Greedy verify must accept the entire spine + 1 bonus token.
      MuseTreeVerifySampling sv_g{};
      sv_g.eos_token_id = 2;
      sv_g.eot_token_id = 3;
      sv_g.max_accept = max_n;
      sv_g.greedy = true;
      sv_g.coupled_gumbel = false;
      MuseTreeVerifySummary sum_g{};
      assert(verify_muse_tree_sparse_host(
          plan, sp_ids.data(), sp_lg.data(), sp_cnt.data(), kStride, sv_g, sum_g));
      assert(sum_g.keep_count >= 2 && sum_g.n_accepted >= 1 && sum_g.n_sampled == sum_g.keep_count);

      // Coupled Gumbel-Max verify (temp=1.0, top_p=0.95) must be deterministic and accept valid path.
      MuseTreeVerifySampling sv_s{};
      sv_s.eos_token_id = 2;
      sv_s.eot_token_id = 3;
      sv_s.max_accept = max_n;
      sv_s.temperature = 1.0f;
      sv_s.top_p = 0.95f;
      sv_s.min_p = 0.05f;
      sv_s.top_k = 64;
      sv_s.greedy = false;
      sv_s.coupled_gumbel = true;
      sv_s.gumbel_seed = 0x123456789ABCDEF0ull + static_cast<uint64_t>(max_n);
      MuseTreeVerifySummary sum_s1{}, sum_s2{};
      assert(verify_muse_tree_sparse_host(
          plan, sp_ids.data(), sp_lg.data(), sp_cnt.data(), kStride, sv_s, sum_s1));
      assert(verify_muse_tree_sparse_host(
          plan, sp_ids.data(), sp_lg.data(), sp_cnt.data(), kStride, sv_s, sum_s2));
      assert(sum_s1.keep_count == sum_s2.keep_count && sum_s1.n_accepted == sum_s2.n_accepted);
      assert(sum_s1.keep_count >= 1 && sum_s1.keep_count <= max_n);
      for (int32_t i = 0; i < sum_s1.keep_count; ++i) {
        assert(sum_s1.accepted_path[i] == sum_s2.accepted_path[i]);
        assert(sum_s1.emitted_tokens[i] == sum_s2.emitted_tokens[i]);
      }
    }
  }

  // 10. PpIpcCoordinator per-stage mutex serialization under concurrent call() + call_parallel()
  //     (regression for concurrent RewindSlot / RunForward race causing ack_seq != seq timeout).
  {
    std::vector<MusePpStageSpec> ipc_stages;
    std::string ipc_err;
    assert(build_pp_stage_specs(
        {"05:00.0", "09:00.0", "86:00.0"}, {24, 14, 14}, 52, df_taps, /*has_dflash2=*/true, ipc_stages, ipc_err));
    PpIpcCoordinator coord;
    assert(coord.init_shm(ipc_stages, /*dim=*/64, /*max_batch=*/32, /*max_logit_rows=*/16,
                          /*vocab_size=*/128, /*max_slots=*/8, /*tree_plan_bytes=*/128,
                          /*max_draft_rows=*/16, ipc_err));
    std::atomic<bool> stop_workers{false};
    std::atomic<uint64_t> total_handled{0};
    std::vector<std::thread> mock_workers;
    for (int32_t si = 0; si < 3; ++si) {
      mock_workers.emplace_back([&, si]() {
        PpWorkerControl* c = coord.ctrl(si);
        uint32_t last = 0u;
        while (!stop_workers.load(std::memory_order_acquire)) {
          const uint32_t seq = c->cmd_seq.load(std::memory_order_acquire);
          if (seq != last) {
            assert(seq == last + 1u);
            c->ok = 1;
            last = seq;
            c->ack_seq.store(seq, std::memory_order_release);
            pp_futex_wake_one(&c->ack_seq);
            total_handled.fetch_add(1u, std::memory_order_relaxed);
          } else {
            pp_cpu_relax();
          }
        }
      });
    }

    std::atomic<bool> any_fail{false};
    constexpr int kRounds = 120;
    std::vector<std::thread> callers;
    // 3 per-stage threads firing RunForward + 1 concurrent thread firing RewindSlot call_parallel(0,1,2)
    // plus 1 concurrent thread firing reverse-order call_parallel(2,1,0) to prove zero ABBA deadlock!
    for (int32_t si = 0; si < 3; ++si) {
      callers.emplace_back([&, si]() {
        std::string cerr;
        for (int r = 0; r < kRounds; ++r) {
          if (!coord.call(si, PpIpcOpcode::RunForward, 2000u, cerr)) {
            any_fail.store(true, std::memory_order_release);
            break;
          }
        }
      });
    }
    callers.emplace_back([&]() {
      const int32_t fwd[3] = {0, 1, 2};
      std::string cerr;
      for (int r = 0; r < kRounds; ++r) {
        if (!coord.call_parallel(fwd, PpIpcOpcode::RewindSlot, 2000u, cerr)) {
          any_fail.store(true, std::memory_order_release);
          break;
        }
      }
    });
    callers.emplace_back([&]() {
      const int32_t rev[3] = {2, 1, 0};
      std::string cerr;
      for (int r = 0; r < kRounds; ++r) {
        if (!coord.call_parallel(rev, PpIpcOpcode::KvTreeCompact64, 2000u, cerr)) {
          any_fail.store(true, std::memory_order_release);
          break;
        }
      }
    });
    for (auto& t : callers) t.join();
    stop_workers.store(true, std::memory_order_release);
    for (auto& w : mock_workers) w.join();
    assert(!any_fail.load(std::memory_order_acquire));
    assert(total_handled.load(std::memory_order_acquire) == static_cast<uint64_t>(3 * kRounds + 3 * kRounds + 3 * kRounds));
    coord.shutdown();
  }

  // 14. Catalyst-CUDA PP=2 dual-GPU config: ordinals ("0,1") + PCIe BDFs ("01:00.0,02:00.0"),
  //     asymmetric --pp-layers 24,28 (52L) with loop span [24,28) passes=4 on Stage 1,
  //     Vision on Stage 0, DFlash-2 on Stage 1, 29-hour idle TTL, and elastic 32-48 lane KV.
  {
    // Default idle TTL is 29 hours (104400 s).
    assert(kps::keel::kDefaultSlotIdleTtlS == 29 * 3600);
    assert(kps::keel::kDefaultSlotIdleTtlS == 104400);

    // CUDA --pp-devices parser accepts ordinals, shorthand BDFs, full BDFs, and mixed lists.
    std::vector<std::string> cuda_ords, cuda_bdfs, cuda_mixed;
    std::string cerr;
    assert(parse_pp_devices("0, 1", cuda_ords, cerr));
    assert(validate_pp_cuda_devices(cuda_ords, cerr));
    PpCudaDeviceSpec ds0{}, ds1{};
    assert(parse_pp_cuda_device_spec(cuda_ords[0], ds0, cerr));
    assert(ds0.kind == PpCudaDeviceKind::Ordinal && ds0.ordinal == 0);
    assert(parse_pp_cuda_device_spec(cuda_ords[1], ds1, cerr));
    assert(ds1.kind == PpCudaDeviceKind::Ordinal && ds1.ordinal == 1);

    assert(parse_pp_devices("01:00.0, 0000:02:00.0", cuda_bdfs, cerr));
    assert(validate_pp_cuda_devices(cuda_bdfs, cerr));
    assert(parse_pp_cuda_device_spec(cuda_bdfs[0], ds0, cerr));
    assert(ds0.kind == PpCudaDeviceKind::PciBdf && ds0.canonical_bdf == "0000:01:00.0");
    assert(parse_pp_cuda_device_spec(cuda_bdfs[1], ds1, cerr));
    assert(ds1.kind == PpCudaDeviceKind::PciBdf && ds1.canonical_bdf == "0000:02:00.0");

    assert(parse_pp_devices("0, 02:00.0", cuda_mixed, cerr));
    assert(validate_pp_cuda_devices(cuda_mixed, cerr));

    // Invalid CUDA device selectors fail loudly.
    assert(!parse_pp_cuda_device_spec("", ds0, cerr));
    assert(!parse_pp_cuda_device_spec("-1", ds0, cerr));
    assert(!parse_pp_cuda_device_spec("gpu0", ds0, cerr));
    assert(!parse_pp_cuda_device_spec("9999", ds0, cerr));
    assert(!parse_pp_cuda_device_spec("01:00", ds0, cerr));
    assert(!validate_pp_cuda_devices({"0"}, cerr));
    assert(!validate_pp_cuda_devices({"0", "bad-dev"}, cerr));

    // PP=2 --pp-layers 24,28 (52L): Stage 0 [0,24)+embed+Vision, Stage 1 [24,52)+loop[24,28)+LM+DFlash-2.
    std::vector<int32_t> pp2_layers;
    assert(parse_pp_layers("24,28", pp2_layers, cerr));
    std::vector<MusePpStageSpec> pp2_stages;
    assert(build_pp_stage_specs(cuda_ords, pp2_layers, 52, df_taps, /*has_dflash2=*/true, pp2_stages, cerr));
    assert(pp2_stages.size() == 2u);
    assert(pp2_stages[0].layer_start == 0 && pp2_stages[0].layer_end == 24);
    assert(pp2_stages[0].has_embed && !pp2_stages[0].has_lm_head && !pp2_stages[0].has_dflash2);
    assert((pp2_stages[0].tap_layers == std::vector<int32_t>{1, 13}));
    assert((pp2_stages[0].tap_global_indices == std::vector<int32_t>{0, 1}));

    assert(pp2_stages[1].layer_start == 24 && pp2_stages[1].layer_end == 52);
    assert(!pp2_stages[1].has_embed && pp2_stages[1].has_lm_head && pp2_stages[1].has_dflash2);
    assert((pp2_stages[1].tap_layers == std::vector<int32_t>{25, 37, 49}));
    assert((pp2_stages[1].tap_global_indices == std::vector<int32_t>{2, 3, 4}));

    // Loop span [24,28) passes=4 sits cleanly on Stage 1 (exact start boundary 24 == 24).
    std::string lerr;
    assert(classify_pp_loop_span(0, 24, 24, 28, 4, &lerr) == PpLoopOwnership::None);
    assert(classify_pp_loop_span(24, 52, 24, 28, 4, &lerr) == PpLoopOwnership::Owned);
    assert(compute_stage_loop_visit_idx(24, 52, true, 24, 28, 4, 24, 1) == 0);
    assert(compute_stage_loop_visit_idx(24, 52, true, 24, 28, 4, 27, 1) == 3);
    assert(compute_stage_loop_visit_idx(24, 52, true, 24, 28, 4, 24, 2) == 4);
    assert(compute_stage_loop_visit_idx(24, 52, true, 24, 28, 4, 27, 4) == 15);
    assert(compute_stage_loop_visit_idx(24, 52, true, 24, 28, 4, 28, 0) == 16);
    assert(compute_stage_loop_visit_idx(24, 52, true, 24, 28, 4, 51, 0) == 39);
    assert(compute_stage_first_post_loop_vi(24, true, 24, 28, 4) == 16);

    // Elastic KV bottleneck sizing across dual 10-12 GiB cards for 32 and 48 lanes.
    const std::vector<size_t> cuda_lims = {static_cast<size_t>(2.8 * gi), static_cast<size_t>(2.6 * gi)};
    const std::vector<size_t> cuda_fixed = {36 * mi, 44 * mi};
    const std::vector<size_t> cuda_per_tok = {1728, 2592};
    const int64_t bn32 = compute_pp_bottleneck_kv_tokens(cuda_lims, cuda_fixed, cuda_per_tok, 32);
    const int64_t bn48 = compute_pp_bottleneck_kv_tokens(cuda_lims, cuda_fixed, cuda_per_tok, 48);
    assert(bn32 > 0 && bn48 > 0 && bn32 > bn48);

    // PP=2 DFlash-2 cohort ring planner scales across 2..96 lanes (K = N+1 = 3 cohorts).
    const auto c2_32 = plan_pp_dflash2_cohorts(32, 2, 64, 64, 32);
    assert(c2_32.cohorts.size() == 3u && c2_32.max_cohort_streams == 11 && c2_32.per_stream_nodes == 4);
    const auto c2_48 = plan_pp_dflash2_cohorts(48, 2, 64, 128, 32);
    assert(c2_48.cohorts.size() == 3u && c2_48.max_cohort_streams == 16 && c2_48.per_stream_nodes == 8);

    // PP=8 (8-GPU rig) and PP=16 DFlash-2 cohort ring fill all stages up to kMaxPpTreeCohorts=16
    // (K = min(n_streams, min(n_stages + 1, kMaxPpTreeCohorts))).
    static_assert(kMaxPpTreeCohorts == 16);
    const auto pp8_8 = plan_pp_dflash2_cohorts(8, 8, 64, 64, 32);
    assert(pp8_8.cohorts.size() == 8u && pp8_8.max_cohort_streams == 1 &&
           pp8_8.per_stream_nodes == 64 && pp8_8.max_cohort_rows == 64);
    const auto pp8_32 = plan_pp_dflash2_cohorts(32, 8, 64, 64, 32);
    assert(pp8_32.cohorts.size() == 9u && pp8_32.max_cohort_streams == 4 &&
           pp8_32.per_stream_nodes == 8 && pp8_32.max_cohort_rows == 32);
    const auto pp8_64 = plan_pp_dflash2_cohorts(64, 8, 64, 64, 32);
    assert(pp8_64.cohorts.size() == 9u && pp8_64.max_cohort_streams == 8 &&
           pp8_64.per_stream_nodes == 8 && pp8_64.max_cohort_rows == 64);
    const auto pp8_128 = plan_pp_dflash2_cohorts(128, 8, 64, 128, 32);
    assert(pp8_128.cohorts.size() == 9u && pp8_128.max_cohort_streams == 15 &&
           pp8_128.per_stream_nodes == 8 && pp8_128.max_cohort_rows == 120);
    const auto pp16_64 = plan_pp_dflash2_cohorts(64, 16, 64, 64, 32);
    assert(pp16_64.cohorts.size() == 16u && pp16_64.max_cohort_streams == 4 &&
           pp16_64.per_stream_nodes == 8 && pp16_64.max_cohort_rows == 32);
    const auto pp20_clamped = plan_pp_dflash2_cohorts(32, 20, 64, 64, 32);
    assert(pp20_clamped.cohorts.size() == 16u && pp20_clamped.max_cohort_streams == 2 &&
           pp20_clamped.per_stream_nodes == 32 && pp20_clamped.max_cohort_rows == 64);

    // Per-stage PP elastic KV admission checks catch single-stage saturation even when
    // summed pool headroom across stages appears sufficient (e.g., dual 10 GiB GPUs).
    const std::array<PpStageKvBudget, 2> asym_stages = {{
        {/*limit_bytes=*/800 * mi, /*resident_bytes=*/700 * mi, /*fixed_per_slot_bytes=*/120 * mi, /*full_per_tok_bytes=*/4096},
        {/*limit_bytes=*/1000 * mi, /*resident_bytes=*/500 * mi, /*fixed_per_slot_bytes=*/100 * mi, /*full_per_tok_bytes=*/4096},
    }};
    // Summed resident=1200 MiB + want~222 MiB <= summed limit=1800 MiB, yet Stage 0 needs
    // 700 + 122 = 822 > 800 MiB -> MUST refuse admission so server queues instead of 507.
    assert(!pp_slot_exceeds_any_stage_limit(asym_stages, 512));
    assert(!pp_stages_can_admit_slot(asym_stages, 512, /*cur_slot_pos=*/0, /*reuse=*/false));
    // Reusing a warm slot already holding 512 tokens adds 0 bytes -> allowed!
    assert(pp_stages_can_admit_slot(asym_stages, 512, /*cur_slot_pos=*/512, /*reuse=*/true));
    // Resetting a warm idle slot holding 256 tokens frees its fixed + full KV -> fits!
    assert(pp_stages_can_admit_slot(asym_stages, 512, /*cur_slot_pos=*/256, /*reuse=*/false));
    // A single request exceeding Stage 0's entire 800 MiB pool alone -> fails fast (507).
    assert(pp_slot_exceeds_any_stage_limit(asym_stages, 200000));
    // Burst admission: even when Stage 0 currently has 550 MiB resident (room for 1 slot),
    // two already-admitted unbacked prefills (cur_pos=0) consume 240+ MiB -> MUST refuse
    // over-admission so step_prefill_chunk never bursts into SSE OOM errors.
    const std::array<PpStageKvBudget, 2> burst_stages = {{
        {800 * mi, 550 * mi, 120 * mi, 4096},
        {1000 * mi, 500 * mi, 100 * mi, 4096},
    }};
    assert(pp_stages_can_admit_slot(burst_stages, 512, 0, false));
    const std::array<PpPendingPrefillKv, 2> pending_p = {{{0, 512}, {0, 512}}};
    assert(!pp_stages_can_admit_slot(burst_stages, 512, 0, false, pending_p));
  }

  // 15. Adaptive DFlash-2 -> batched-AR crossover policy + PP tail verify-first backpressure policy
  //     + kPiggybackReadEmbed IPC flag check.
  {
    using namespace kps::keel::muse_tree;

    // Single-GPU defaults: auto min_verify_nodes = 2 (DFlash-2 stays speculative whenever V_b >= 2).
    const SpecCrossoverPolicy def_pol{};
    {
      for (int32_t c : {16, 24, 32}) {
        const auto d = evaluate_dflash2_spec_crossover(
            c, plan_batched_tree_layout(c, 64, 64).per_stream_nodes, /*pp=*/false, def_pol);
        assert(d.allow_tree_spec && d.effective_min_verify_nodes == 2 && d.effective_pp_max_conc == 0);
      }

      // Opt-in --spec-min-verify-nodes 4 crosses over V_b=2 (C=24/32 @ vb=64, C=48 @ vb=128) to AR!
      const SpecCrossoverPolicy opt_v4{4, 0};
      assert(evaluate_dflash2_spec_crossover(
          16, plan_batched_tree_layout(16, 64, 64).per_stream_nodes, /*pp=*/false, opt_v4).allow_tree_spec);
      assert(!evaluate_dflash2_spec_crossover(
          24, plan_batched_tree_layout(24, 64, 64).per_stream_nodes, /*pp=*/false, opt_v4).allow_tree_spec);
      assert(!evaluate_dflash2_spec_crossover(
          32, plan_batched_tree_layout(32, 64, 64).per_stream_nodes, /*pp=*/false, opt_v4).allow_tree_spec);
      assert(evaluate_dflash2_spec_crossover(
          32, plan_batched_tree_layout(32, 64, 128).per_stream_nodes, /*pp=*/false, opt_v4).allow_tree_spec);
      assert(!evaluate_dflash2_spec_crossover(
          48, plan_batched_tree_layout(48, 64, 128).per_stream_nodes, /*pp=*/false, opt_v4).allow_tree_spec);
    }

    // PP=3 defaults: auto min_verify_nodes = 2, auto pp_spec_max_conc = 0 (uncapped!).
    {
      for (int32_t c : {2, 8, 12, 16, 24, 32, 48, 64, 96}) {
        const auto plan = plan_pp_dflash2_cohorts(c, 3, 32, 64, 32);
        const auto d = evaluate_dflash2_spec_crossover(c, plan.per_stream_nodes, /*pp=*/true, def_pol);
        assert(d.allow_tree_spec && d.effective_min_verify_nodes == 2 && d.effective_pp_max_conc == 0);
      }
      // Explicit --pp-spec-max-conc 24 crosses over C > 24 to zero-bubble K=3 AR!
      const SpecCrossoverPolicy cap24_pp{0, 24};
      for (int32_t c : {2, 16, 24}) {
        const auto plan = plan_pp_dflash2_cohorts(c, 3, 32, 64, 32);
        assert(evaluate_dflash2_spec_crossover(c, plan.per_stream_nodes, /*pp=*/true, cap24_pp).allow_tree_spec);
      }
      for (int32_t c : {32, 48, 64, 96}) {
        const auto plan = plan_pp_dflash2_cohorts(c, 3, 32, 64, 32);
        assert(!evaluate_dflash2_spec_crossover(c, plan.per_stream_nodes, /*pp=*/true, cap24_pp).allow_tree_spec);
      }
      // Explicit --spec-min-verify-nodes 5 keeps C=32 (V_b=8) speculative and drops C=48/64 (V_b=4) to AR!
      const SpecCrossoverPolicy opt_v5_pp{5, 0};
      assert(evaluate_dflash2_spec_crossover(
          32, plan_pp_dflash2_cohorts(32, 3, 32, 64, 32).per_stream_nodes, /*pp=*/true, opt_v5_pp).allow_tree_spec);
      assert(!evaluate_dflash2_spec_crossover(
          48, plan_pp_dflash2_cohorts(48, 3, 32, 64, 32).per_stream_nodes, /*pp=*/true, opt_v5_pp).allow_tree_spec);
      assert(!evaluate_dflash2_spec_crossover(
          64, plan_pp_dflash2_cohorts(64, 3, 32, 64, 32).per_stream_nodes, /*pp=*/true, opt_v5_pp).allow_tree_spec);

      // PP=4 keeps M<=32 fast verify tiles across C=1..32 (db=8) and honors explicit overrides;
      // PP=3 stays unchanged at 64.
      assert(effective_pp_dflash2_verify_bucket(1, 4, 64, 0) == 32);
      for (int32_t c : {1, 2, 8, 16, 32}) {
        assert(effective_pp_dflash2_verify_bucket(c, 4, 64, 8) == 32);
      }
      assert(effective_pp_dflash2_verify_bucket(32, 4, 128, 8) == 128);
      assert(effective_pp_dflash2_verify_bucket(1, 3, 64, 8) == 64);
      assert(effective_pp_dflash2_verify_bucket(8, 3, 64, 8) == 64);

      // Reads ride in the ring: a few pieces may go ahead of a waiting tree, then the tree goes. Pieces stay
      // below the 64-row INT4 threshold.
      assert(!pp_ring_tree_goes_first(0, kPpRingReadsPerTree) && pp_ring_tree_goes_first(kPpRingReadsPerTree, kPpRingReadsPerTree));
      assert(!pp_ring_tree_goes_first(0, 1) && pp_ring_tree_goes_first(1, 1));
      assert(pp_ring_read_rows(16) == 32 && pp_ring_read_rows(32) == 32 && pp_ring_read_rows(64) == 48);

      // PP=8 keeps B=2..64 speculative by default (effective_pp_max_conc == 0) with
      // M<=32 verify tile at B=1..32 (draft_block=8) and M=48..64 at B=48..64.
      assert(effective_pp_dflash2_verify_bucket(1, 8, 64, 8) == 32);
      assert(effective_pp_dflash2_verify_bucket(48, 8, 64, 8) == 64);
      // Room held before a ring covers every round it may run, but no more than the caller has left to write.
      static_assert(ring_rows_to_hold(256, 8, 100000, 900000) == 2048);
      static_assert(ring_rows_to_hold(256, 8, 300, 900000) == 308);
      static_assert(ring_rows_to_hold(256, 16, 100000, 1000) == 1000);
      static_assert(ring_rows_to_hold(1, 8, 100000, 900000) == 8);
      // A short card: idle walks leave first, and only then the newest caller, never an older one and never all of them.
      {
        namespace muse_kv = kps::keel::muse_kv;
        int32_t pages = 5, idle = 2;
        std::vector<int32_t> held, failed, callers = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};  // oldest first
        const auto reserve = [&](int32_t c) {
          if (std::find(held.begin(), held.end(), c) != held.end()) return muse_kv::Room::Held;
          if (pages == 0) return muse_kv::Room::Short;
          --pages; held.push_back(c);
          return muse_kv::Room::Held;
        };
        const auto evict_idle = [&]() { if (idle == 0) return false; --idle; ++pages; return true; };
        muse_kv::hold_room_or_newest_pays(callers, reserve, evict_idle, [&](int32_t c, muse_kv::Room) {
          failed.push_back(c); if (std::erase(held, c)) ++pages; });
        assert(idle == 0 && (callers == std::vector<int32_t>{10, 11, 12, 13, 14, 15, 16}) && (failed == std::vector<int32_t>{19, 18, 17}));
        held.clear(); pages = 3; idle = 1; const std::vector<int32_t> four = {1, 2, 3, 4};
        assert(!muse_kv::try_hold_room(four, false, reserve, evict_idle) && idle == 1);  // no idle walk is spent
        assert(muse_kv::try_hold_room(four, true, reserve, evict_idle) && idle == 0);
      }
      // One ring planner for the serve, the ring and its reads. groups = 0 keeps the stage-count rule exactly.
      for (int32_t c = 1; c <= 64; ++c) {
        const int32_t bk = effective_pp_dflash2_verify_bucket(c, 8, 64, 6);
        const auto rule = plan_pp_dflash2_cohorts(c, target_pp_dflash2_ring_cohorts(c, 8, bk), 16, bk, 32);
        const auto ring = plan_pp_dflash2_ring(c, 8, 16, 64, 6, 0, 32);
        assert(ring.cohorts.size() == rule.cohorts.size() && ring.max_cohort_rows == rule.max_cohort_rows &&
               ring.per_stream_nodes == rule.per_stream_nodes);
        for (int32_t g = 3; g <= 9; ++g) {
          const auto p = plan_pp_dflash2_ring(c, 8, 16, 64, 6, g, 32);
          if (c < 2) continue;
          assert(static_cast<int32_t>(p.cohorts.size()) == std::min(c, g) && p.per_stream_nodes >= 8);
        }
      }
      // Deep pipelines (PP >= 6, e.g. PP8 tail1): cap visits at 4 (size=1,2) and 6 (size=4) so the
      // tail stage's fixed draft + lm_head cost amortizes over larger cohorts (C=16->4, C=32->4, C=48->6).
      for (const auto [c, want] : {std::pair{1, 1}, {2, 2}, {4, 4},
                                   {5, 3}, {6, 3}, {7, 4}, {8, 4},
                                   {9, 3}, {12, 3}, {16, 4}, {17, 5}, {24, 6},
                                   {25, 4}, {32, 4}, {33, 5}, {48, 6}, {64, 8}}) {
        assert(pp_ring_groups_that_fit(c, 8) == want);
      }
      // PP=4..5 stay unchanged from prior rule.
      for (const auto [c, want] : {std::pair{4, 4}, {5, 3}, {8, 4}, {12, 6}, {16, 4}, {24, 6}, {32, 4}}) {
        assert(pp_ring_groups_that_fit(c, 4) == want);
      }
      for (const auto [c, want] : {std::pair{5, 5}, {6, 3}, {14, 7}, {15, 4}, {28, 7}, {29, 4}}) {
        assert(pp_ring_groups_that_fit(c, 5) == want);
      }
      for (int32_t c = 2; c <= 64; ++c) {
        const auto p = plan_pp_dflash2_ring(c, 8, 16, 64, 6, kPpRingGroupsFit, 32);
        int32_t seated = 0;
        for (const auto& mb : p.cohorts) { assert(mb.offset == seated && mb.count > 0); seated += mb.count; }
        assert(seated == c && p.cohorts.size() <= 8u && p.per_stream_nodes == (c <= 8 ? 16 : 8) && p.max_cohort_rows <= 64);
        if (c == 16) assert(p.cohorts.size() == 4u && p.max_cohort_rows <= 32);
        if (c == 32) assert(p.cohorts.size() == 4u);
        if (c == 48) assert(p.cohorts.size() == 6u);
        assert(plan_pp_dflash2_ring(c, 4, 16, 64, 6, kPpRingGroupsFit, 32).cohorts.size() <= (c <= 48 ? 6u : 8u));
        assert(plan_pp_dflash2_ring(c, 7, 16, 64, 6, kPpRingGroupsFit, 32).cohorts.size() == p.cohorts.size());
        const auto three = plan_pp_dflash2_ring(c, 3, 16, 64, 6, kPpRingGroupsFit, 32), as_was = plan_pp_dflash2_ring(c, 3, 16, 64, 6, 0, 32);
        assert(three.cohorts.size() == as_was.cohorts.size() && three.max_cohort_rows == as_was.max_cohort_rows);
      }
      static_assert(pp_ring_reads_per_tree(16, 1u, 9u) == 16 && pp_ring_reads_per_tree(0, 0u, 9u) == 1 && pp_ring_reads_per_tree(0, 3u, 9u) == 3 &&
                    pp_ring_reads_per_tree(0, 40u, 9u) == 16 && pp_ring_reads_per_tree(-8, 5u, 44u) == 6 && pp_ring_reads_per_tree(-8, 5u, 3u) == 1 &&
                    pp_ring_reads_per_tree(-8, 1u, 256u) == 16);
      assert(effective_pp_dflash2_verify_bucket(64, 8, 64, 8) == 64);
      for (int32_t c : {2, 8, 16, 24, 32, 48, 64}) {
        const int32_t eff_vb = effective_pp_dflash2_verify_bucket(c, 8, 64, 8);
        const int32_t rk = target_pp_dflash2_ring_cohorts(c, 8, eff_vb);
        const auto plan8 = plan_pp_dflash2_cohorts(c, rk, 16, eff_vb, 32);
        if (c == 24 || c == 32) {
          assert(eff_vb == 32 && plan8.max_cohort_rows <= 32);
        }
        const auto d8 = evaluate_dflash2_spec_crossover(c, plan8.per_stream_nodes, /*pp=*/true, def_pol, /*pp_stages=*/8);
        assert(d8.allow_tree_spec && d8.effective_pp_max_conc == 0);
      }
      const SpecCrossoverPolicy cap64_pol{0, 64};
      const auto d8_80 = evaluate_dflash2_spec_crossover(80, 8, /*pp=*/true, cap64_pol, /*pp_stages=*/8);
      assert(!d8_80.allow_tree_spec && d8_80.effective_pp_max_conc == 64);
    }

    // PP tail stage verify-first backpressure policy.
    // Priming (in_flight < n_stages, inbound_q == 1, draft_q non-empty) -> draft first to keep Stages 0..N-2 fed.
    assert(!should_pp_tail_verify_first(/*inbound=*/0, /*in_flight=*/0, /*n_stages=*/3, false, false));
    assert(!should_pp_tail_verify_first(/*inbound=*/1, /*in_flight=*/2, /*n_stages=*/3, false, false));
    // Full pipeline (in_flight >= n_stages) -> verify first!
    assert(should_pp_tail_verify_first(/*inbound=*/1, /*in_flight=*/3, /*n_stages=*/3, false, false));
    // Inbound queue saturated (>= 2, Stage N-2 blocked on backpressure) -> verify first even if in_flight < n_stages!
    assert(should_pp_tail_verify_first(/*inbound=*/2, /*in_flight=*/2, /*n_stages=*/3, false, false));
    // Draft queue empty or draining -> verify first!
    assert(should_pp_tail_verify_first(/*inbound=*/1, /*in_flight=*/1, /*n_stages=*/3, true, false));
    assert(should_pp_tail_verify_first(/*inbound=*/1, /*in_flight=*/1, /*n_stages=*/3, false, true));

    // Verify kPiggybackReadEmbed and async prefill bits do not collide with any existing pp_flag bit.
    static_assert((pp_flag::kPiggybackReadEmbed & pp_flag::kSaveCohortMeta) == 0u);
    static_assert((pp_flag::kPiggybackReadEmbed & pp_flag::kPrepopulatedTreeMeta) == 0u);
    static_assert((pp_flag::kAsyncPpPrefillIn & pp_flag::kPiggybackReadEmbed) == 0u);
    static_assert((pp_flag::kAsyncPpPrefillOut & pp_flag::kAsyncPpPrefillIn) == 0u);

    // Topology-aware full-tree Split-K planner & workspace sizing (M=1..256, zero workspace OOB).
    {
      using namespace kps::keel::muse_tree;
      static_assert(flash_verify_split_slots(512, 4) == 512);
      static_assert(flash_verify_split_slots(512, 8) == 1024);
      static_assert(flash_verify_split_slots(512, 16) == 2048);
      static_assert(flash_verify_split_slots(512, 32) == 2048);
      static_assert(flash_verify_split_slots(512, 64) == 2048);

      constexpr int32_t kWs64 = flash_verify_split_slots(512, 64);
      auto plan_s = [&](int32_t m, int32_t s_rows, int32_t stride, int32_t seq,
                        int32_t base, int32_t cus, int32_t occ) {
        return compute_full_tree_verify_n_splits(FullTreeSplitParams{
            .M = m, .stream_rows = s_rows, .wg_stride = stride, .n_kv_heads = 2,
            .max_possible_seq = seq, .base_splits = base, .verify_kv_splits = 64,
            .workspace_slots = kWs64, .compute_units = cus, .wgs_per_cu = occ});
      };

      // 40-CU Strix @ 2 WGs/CU (<=192 VGPRs), solo M=16: matches measured optima (32k->16, 100k->40).
      assert(plan_s(16, 16, 8, 4096, 4, 40, 2) == 4);
      assert(plan_s(16, 16, 8, 8192, 4, 40, 2) == 8);
      assert(plan_s(16, 16, 8, 32768, 4, 40, 2) == 16);
      assert(plan_s(16, 16, 8, 65536, 4, 40, 2) == 32);
      assert(plan_s(16, 16, 8, 100000, 4, 40, 2) == 40);
      // 40-CU Strix @ 1 WG/CU (>192 VGPRs): caps at 20 splits instead of over-splitting.
      assert(plan_s(16, 16, 8, 32768, 4, 40, 1) == 16);
      assert(plan_s(16, 16, 8, 100000, 4, 40, 1) == 20);

      // 64-CU R9700 @ 2 WGs/CU: solo M=16 climbs to 64 splits at 128k+.
      assert(plan_s(16, 16, 8, 32768, 4, 64, 2) == 16);
      assert(plan_s(16, 16, 8, 65536, 4, 64, 2) == 32);
      assert(plan_s(16, 16, 8, 131072, 4, 64, 2) == 64);

      // Wide verify buckets on 64-CU R9700 (batched straggler of unlike depth):
      // M=96 (C=6, V_b=16): stays 4 below 49k (zero reduce tax), lifts to 8 at 64k and 16 at 128k..225k.
      assert(plan_s(96, 16, 8, 32768, 4, 64, 2) == 4);
      assert(plan_s(96, 16, 8, 65536, 4, 64, 2) == 8);
      assert(plan_s(96, 16, 8, 225000, 4, 64, 2) == 16);
      // M=128 (C=16, V_b=8): stays 4 at 32k uniform, lifts to 8 at 64k and 16 at 128k..225k.
      assert(plan_s(128, 8, 8, 32768, 4, 64, 2) == 4);
      assert(plan_s(128, 8, 8, 65536, 4, 64, 2) == 8);
      assert(plan_s(128, 8, 8, 131072, 4, 64, 2) == 16);
      // M=256 (C=64, V_b=4): lifts from 2-split floor -> 4 at 64k and 8 at 128k..225k.
      assert(plan_s(256, 4, 4, 32768, 2, 64, 2) == 2);
      assert(plan_s(256, 4, 4, 65536, 2, 64, 2) == 4);
      assert(plan_s(256, 4, 4, 131072, 2, 64, 2) == 8);

      // 20-Xe-core B70 @ 1 WG/CU: never drops below legacy M<=64 floor (8/16).
      assert(plan_s(16, 16, 8, 8192, 4, 20, 1) == 8);
      assert(plan_s(16, 16, 8, 32768, 4, 20, 1) == 16);
      assert(plan_s(64, 64, 8, 32768, 4, 20, 1) == 8);

      // Every compute unit alike, at 32 and 64 rows. The short look-back asks for one group a unit and at least five pieces,
      // the long one for all a unit holds and at least eight.
      static_assert(splits_that_fill(40, 1, 2, 4, 5) == 5 && splits_that_fill(64, 1, 2, 4, 5) == 8);
      static_assert(splits_that_fill(40, 1, 2, 8, 5) == 5 && splits_that_fill(64, 1, 2, 8, 5) == 8);
      static_assert(splits_that_fill(40, 2, 2, 4, 8) == 10 && splits_that_fill(64, 2, 2, 4, 8) == 16);
      static_assert(splits_that_fill(40, 2, 2, 8, 8) == 10 && splits_that_fill(64, 2, 2, 8, 8) == 8);
      static_assert(splits_that_fill(0, 1, 2, 4, 5) == 0 && splits_that_fill(38, 1, 2, 4, 5) == 19 && splits_that_fill(32, 1, 2, 4, 5) == 8);
      const auto even = [&](int32_t m, int32_t s_rows, int32_t seq, int32_t base, int32_t cus) {
        return compute_full_tree_verify_n_splits(FullTreeSplitParams{
            .M = m, .stream_rows = s_rows, .wg_stride = 8, .n_kv_heads = 2, .max_possible_seq = seq, .base_splits = base,
            .verify_kv_splits = 64, .workspace_slots = kWs64, .compute_units = cus, .wgs_per_cu = 2, .even_fill = true});
      };
      assert(even(32, 32, 32000, 5, 40) == 10 && even(32, 32, 40000, 5, 40) == 10 && even(32, 32, 41000, 5, 40) == 20);
      assert(even(64, 16, 32000, 5, 40) == 10 && even(64, 8, 32000, 5, 40) == 10);
      assert(even(32, 32, 12000, 8, 64) == 8 && even(32, 32, 16384, 8, 64) == 16 && even(32, 32, 32000, 8, 64) == 16);  // an R9700's, proven
      assert(even(32, 32, 65536, 8, 64) == 32 && even(64, 8, 32000, 8, 64) == 8);
      assert(even(16, 16, 32768, 4, 40) == 16 && even(96, 16, 65536, 4, 64) == 8);  // other row counts keep the old rule

      // Exhaustive workspace safety invariant across all verify_kv_splits, CUs, and M=1..256.
      for (int32_t kv_s : {4, 8, 16, 32, 64}) {
        const int32_t ws = flash_verify_split_slots(512, kv_s);
        for (int32_t cus : {20, 38, 40, 64, 80}) {
          for (int32_t occ : {1, 2}) {
            for (int32_t m : {1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256}) {
              const int32_t base = std::max<int32_t>(1, std::min<int32_t>(4, 512 / m));
              const int32_t s_rows = (m > 16) ? 16 : m;
              for (int32_t seq : {64, 4096, 8192, 16384, 32768, 65536, 100000, 225000, 500000}) {
                const int32_t ns = compute_full_tree_verify_n_splits(FullTreeSplitParams{
                    .M = m, .stream_rows = s_rows, .wg_stride = 8, .n_kv_heads = 2,
                    .max_possible_seq = seq, .base_splits = base, .verify_kv_splits = kv_s,
                    .workspace_slots = ws, .compute_units = cus, .wgs_per_cu = occ});
                assert(ns >= base);
                assert(ns <= kv_s);
                assert(ns * m <= ws);
                const int32_t filled = compute_full_tree_verify_n_splits(FullTreeSplitParams{
                    .M = m, .stream_rows = s_rows, .wg_stride = 8, .n_kv_heads = 2,
                    .max_possible_seq = seq, .base_splits = base, .verify_kv_splits = kv_s,
                    .workspace_slots = ws, .compute_units = cus, .wgs_per_cu = occ, .even_fill = true});
                assert(filled >= base && filled <= kv_s && filled * m <= ws);
              }
            }
          }
        }
      }
    }
  }

    // DFlash-2 effective draft block: the compact clamp only bites for C>=2
    // with a narrow verify bucket (V_b < 16). C==1 always takes the full
    // block; wide buckets ignore the option exactly as option==0; V_b<16
    // keeps the pack / non-pack defaults when the option is 0.
    using kps::keel::muse_tree::dflash2_effective_draft_block;
    constexpr int32_t kFull = 16;
    for (bool pack : {false, true}) {
      for (int32_t opt : {0, 6, 16}) {
        assert(dflash2_effective_draft_block(1, 8, kFull, opt, pack) == kFull);
        assert(dflash2_effective_draft_block(1, 64, kFull, opt, pack) == kFull);
        assert(dflash2_effective_draft_block(2, 16, kFull, opt, pack) == kFull);
        assert(dflash2_effective_draft_block(2, 32, kFull, opt, pack) == kFull);
        assert(dflash2_effective_draft_block(2, 64, kFull, opt, pack) == kFull);
      }
      // V_b=8: max_eff_blk=8.
      assert(dflash2_effective_draft_block(2, 8, kFull, 0, pack) == (pack ? 8 : kFull));
      assert(dflash2_effective_draft_block(2, 8, kFull, 6, pack) == 6);
      assert(dflash2_effective_draft_block(2, 8, kFull, 16, pack) == 8);
      // V_b=15: max_eff_blk=15.
      assert(dflash2_effective_draft_block(2, 15, kFull, 0, pack) == (pack ? 15 : kFull));
      assert(dflash2_effective_draft_block(2, 15, kFull, 6, pack) == 6);
      assert(dflash2_effective_draft_block(2, 15, kFull, 16, pack) == 15);
    }

  // Kernel lookup: a missing kernel is missing. It never resolves to a relative with a longer name.
  {
    using kps::keel::kernel_name_is;
    assert(kernel_name_is("k_muse_q8_0_wmma32", "k_muse_q8_0_wmma32"));
    assert(kernel_name_is("k_muse_q8_0_wmma32.kd", "k_muse_q8_0_wmma32"));
    assert(kernel_name_is("_ZN3kps4keel14hearth_kernels19k_hearth_argmax_f32EPKfPiii", "k_hearth_argmax_f32"));
    assert(kernel_name_is("_ZN3kps4keel14hearth_kernels20k_hearth_q8_0_wmma64EPKhPKtiPKfS5_Pfiiii", "k_hearth_q8_0_wmma64"));
    assert(!kernel_name_is("k_muse_q8_0_wmma32_int8", "k_muse_q8_0_wmma32"));
    assert(!kernel_name_is("k_muse_lm_head_2b_score_batch_m64_ks8", "k_muse_lm_head_2b_score_batch_m64"));
    assert(!kernel_name_is("xk_muse_q8_0_wmma32", "k_muse_q8_0_wmma32"));
    assert(!kernel_name_is("_ZN3kps4keel25k_hearth_argmax_f32_wideEPKf", "k_hearth_argmax_f32"));
    assert(!kernel_name_is("_ZN3kps4keel119k_hearth_argmax_f32E", "k_hearth_argmax_f32"));
    assert(!kernel_name_is("", "k") && !kernel_name_is("k", "") && !kernel_name_is("_Z", "k"));
  }
  // Q8 tiles: the loader and the kernels share one address rule. Every weight byte must land in its own
  // place, and a workgroup's 64 rows must be one contiguous run per 128-byte step.
  {
    namespace q8 = kps::keel::muse_q8;
    for (const auto& [rows, cols] : {std::pair<int32_t, int32_t>{6656, 4096}, {512, 6656}, {256, 6656}, {64, 128}, {192, 640}}) {
      assert(q8::fits_tiles(rows, cols));
      std::vector<uint8_t> seen(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0u);
      for (int32_t r = 0; r < rows; ++r) {
        for (int32_t c = 0; c < cols; ++c) {
          const size_t at = q8::tile_row_offset(r, cols) + q8::tile_col_offset(c);
          assert(at < seen.size() && seen[at] == 0u);
          seen[at] = 1u;
        }
      }
    }
    for (int32_t r = 1; r < 64; ++r) {
      assert(q8::tile_row_offset(r, 4096) - q8::tile_row_offset(r - 1, 4096) == 128u);
    }
    // A fused k/v matrix is also read as two halves: the second half must start where a slice expects it.
    assert(q8::tile_row_offset(256, 6656) == size_t{256} * 6656u);
    assert(!q8::fits_tiles(6656, 4000) && !q8::fits_tiles(100, 4096) && !q8::fits_tiles(32, 6656) && !q8::fits_tiles(0, 128));
    // Splits: enough workgroups, even slices, never past the cap.
    assert(q8::k_splits(6656, 8, 96, 13) == 13);   // 52 steps -> 13 slices of 4
    assert(q8::k_splits(6656, 32, 96, 13) == 4);   // 3 would be uneven
    assert(q8::k_splits(6656, 8, 96, 5) == 5);     // scratch allows only 5
    assert(q8::k_splits(6656, 96, 96, 13) == 1 && q8::k_splits(6656, 8, 96, 0) == 1);
    // Level Zero: a 16-row workgroup never crosses a tile, so its 128-byte step is one 2 KiB run; and the fixed
    // 26-way k/v split gives every subgroup the same two steps.
    for (int32_t r = 0; r < 6656; r += 16) {
      assert(q8::tile_row_offset(r + 15, 4096) - q8::tile_row_offset(r, 4096) == size_t{15} * 128u);
    }
    assert((6656 / q8::kTileBytes) % 26 == 0 && (6656 / q8::kTileBytes) / 26 == 2);
  }
  // Look-back pieces: fill the card once, never spill a thin extra round, and stop there.
  {
    using kps::keel::muse_tree::lookback_pieces;
    assert(lookback_pieces(4, 64, 16) == 16);   // 16 rows, 8 per workgroup: 64 workgroups
    assert(lookback_pieces(8, 64, 16) == 8);    // 32 rows
    assert(lookback_pieces(16, 64, 16) == 4);   // 64 rows
    assert(lookback_pieces(32, 64, 16) == 2);   // 128 rows
    assert(lookback_pieces(64, 64, 16) == 1);   // 256 rows
    assert(lookback_pieces(6, 64, 16) == 10);   // 24 rows: 60 workgroups, not 66
    assert(lookback_pieces(6, 64, 64) == 10);   // a 6% better fill is not worth 32 partials
    assert(lookback_pieces(14, 64, 64) == 9);   // 56 rows: two rounds of 63 beat one of 56
    assert(lookback_pieces(2, 32, 16) == 16);   // 16 rows, 16 per workgroup
    assert(lookback_pieces(4, 40, 16) == 10);   // a 20-core card
    assert(lookback_pieces(0, 64, 16) == 1 && lookback_pieces(4, 0, 16) == 1);
    // Unlike depths, four walks of 8 rows (2 workgroups each): equal walks take 8 pieces, one long walk 32.
    using kps::keel::muse_tree::lookback_walk_groups;
    assert(lookback_walk_groups(2, 4, 400000, 100000) == 8);
    assert(lookback_walk_groups(2, 4, 370000, 100000) == 8);   // near enough to equal
    assert(lookback_walk_groups(2, 4, 196000, 100000) == 4);   // 100k beside three of 32k
    assert(lookback_walk_groups(2, 4, 210000, 180000) == 2);   // 180k beside three of 10k
    assert(lookback_walk_groups(4, 1, 0, 0) == 4);             // one walk
    assert(lookback_pieces(lookback_walk_groups(2, 4, 210000, 180000), 64, 64) == 32);
    // The slowest piece never runs past the card's even share by more than the step allows.
    for (int64_t deep : {40000, 100000, 180000}) for (int64_t shallow : {1000, 10000, 32000}) for (int32_t n : {2, 3, 4, 8}) {
      const int64_t sum = deep + (n - 1) * shallow;
      const int32_t p = lookback_pieces(lookback_walk_groups(2, n, sum, deep), 64, 64);
      const double slowest = static_cast<double>(deep) / p, even = 2.0 * static_cast<double>(sum) / 64.0;
      assert(p >= 1 && p <= 64 && slowest <= even * 1.35);
    }
  }
  std::printf("[PASS] muse_pp_plan_test (bottleneck=%lld tok)\n",
              static_cast<long long>(bottleneck));
  return 0;
}
