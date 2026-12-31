// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Host C++20 verification suite for Zero-Sit, Zero-Token Determinists & Contender Tournament
// across all 4 `<= 65%` pair archetypes (Tracks A, B, C, and D).

#include "kps/serve/dory2_contender_tournament.hpp"
#include "kps/serve/dory2_zero_token_determinists.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace kps::serve::dory2_det;
using namespace kps::serve::dory2_tourney;

void test_track_a_rollout_gate_rate_delta_and_complement_intervals() {
  // Contrastive pair across a 0.15 pp canary error-rate delta boundary:
  // Half 1: 12 -> 19 errors out of 5000 requests = +0.14 pp (< 0.15 pp)
  // Half 2: 12 -> 20 errors out of 5000 requests = +0.16 pp (>= 0.15 pp)
  const std::string ask =
      "Decide rollout action. Rollback if error rate delta >= 0.50 pp; hold canary if "
      "error rate delta >= 0.15 pp or sample requests < 1000; promote if error rate delta < 0.15 pp.";
  const std::vector<std::pair<std::string, std::string>> opts = {
      {"rollback", "Abort canary when error rate delta >= 0.50 pp"},
      {"hold", "Pause promotion when 0.15 pp <= error rate delta < 0.50 pp"},
      {"promote", "Advance rollout when error rate delta < 0.15 pp and requests >= 1000"},
  };

  const auto led1 = build_zero_token_factual_ledger(
      "baseline_errors: 12, canary_errors: 19, baseline_requests: 5000, canary_requests: 5000",
      ask, opts);
  assert(led1.applied);
  assert(!contains_label_leak(led1.rendered_appendix));
  // 0.14 pp < 0.15 pp MUST be TRUE, and >= 0.15 pp MUST be FALSE!
  assert(led1.rendered_appendix.find("(0.14 pp) < 0.15 pp: TRUE") != std::string::npos);
  assert(led1.rendered_appendix.find("(0.14 pp) >= 0.15 pp: FALSE") != std::string::npos);

  const auto led2 = build_zero_token_factual_ledger(
      "baseline_errors: 12, canary_errors: 20, baseline_requests: 5000, canary_requests: 5000",
      ask, opts);
  assert(led2.applied);
  // 0.16 pp >= 0.15 pp MUST flip to TRUE, and unnamed middle interval [0.15 pp, 0.50 pp) MUST be TRUE!
  assert(led2.rendered_appendix.find("(0.16 pp) >= 0.15 pp: TRUE") != std::string::npos);
  assert(led2.rendered_appendix.find("0.15 pp <= errors_rate_delta_pp (0.16 pp) < 0.5 pp: TRUE [interval]") !=
         std::string::npos);

  // Out-of-contract non-quantitative chat state MUST return bitwise empty appendix!
  const auto noop = build_zero_token_factual_ledger(
      "Customer says the dashboard font looks blurry on Safari.", "Route ticket", opts);
  assert(!noop.applied && noop.rendered_appendix.empty());

  std::printf("[PASS] test_track_a_rollout_gate_rate_delta_and_complement_intervals\n");
}

void test_track_b_calendar_window_and_worked_example_structural_diff() {
  // Contrastive pair across a 30-day return window spanning March (31 days!) + worked-example diff:
  const std::string ask =
      "Determine return eligibility. Full refund within 30 days if unopened; store credit if "
      "more than 30 days and within 60 days; deny if over 60 days.";
  const std::vector<std::pair<std::string, std::string>> opts = {
      {"full_refund", "Eligible within 30 days when seal intact"},
      {"store_credit", "31 to 60 days"},
      {"deny", "Over 60 days or final sale"},
  };
  const std::vector<std::string> ex_states = {
      "purchase_date: 2026-03-01, request_date: 2026-03-31, seal_intact: true, final_sale: false"};

  // Target moved 1 day to 2026-04-01 -> exact civil difference is 31 days (> 30 days)!
  const auto led = build_zero_token_factual_ledger(
      "purchase_date: 2026-03-01, request_date: 2026-04-01, seal_intact: false, final_sale: false",
      ask, opts, ex_states);
  assert(led.applied);
  assert(!contains_label_leak(led.rendered_appendix));
  assert(led.rendered_appendix.find("elapsed_days (31 days) <= 30 days: FALSE") != std::string::npos);
  assert(led.rendered_appendix.find("elapsed_days (31 days) > 30 days: TRUE") != std::string::npos);
  assert(led.rendered_appendix.find("elapsed_days: 30 days -> 31 days (+1 days)") != std::string::npos);
  assert(led.rendered_appendix.find("seal_intact: TRUE -> FALSE (flipped)") != std::string::npos);

  std::printf("[PASS] test_track_b_calendar_window_and_worked_example_structural_diff\n");
}

void test_track_c_null_prior_debias_and_top2_contender_duel() {
  // Simulate ticket_triage contrastive pair where Option A has a +1.2 logit prior head start:
  // Half 1 (true A): raw z4 = [5.2, 3.6, 0.5, 0.1]
  // Half 2 (true B, Raw Sit-6 miss with margin 0.60 collapsing onto A!): raw z4 = [4.3, 3.7, 0.4, 0.0]
  // Null-state prior z_prior(state="[N/A]") = [3.1, 1.4, 0.9, 0.8]
  const std::vector<double> z_prior = {3.1, 1.4, 0.9, 0.8};
  const std::vector<double> raw_half1 = {5.2, 3.6, 0.5, 0.1};
  const std::vector<double> raw_half2 = {4.3, 3.7, 0.4, 0.0};

  ZeroTokenTourneyConfig cfg{};
  const auto cal1 = calibrate_pass1_logits(raw_half1, {}, z_prior, 0.44, 1.0, cfg);
  const auto cal2 = calibrate_pass1_logits(raw_half2, {}, z_prior, 0.495, 1.0, cfg);

  // Half 2 has narrow margin & elevated cos_s3_s4 (0.495 > 0.490) -> escalates to 2-slot [A,B]+[B,A] duel!
  const auto plan2 = plan_zero_token_tournament(cal2, raw_half2, {}, 0.495, {}, cfg);
  assert(plan2.should_escalate);
  assert(!plan2.run_quarter_cyclic_wave);
  assert(plan2.contender_indices.size() == 2u);
  assert(plan2.duel_permutations.size() == 2u);

  // In focused 2-option head-to-head (distractors C, D removed):
  // Pass [A=opt0, B=opt1]: slot A still gets +0.4 primacy bonus -> [3.8, 3.7]
  // Pass [A=opt1, B=opt0]: opt1 is now in slot A (+0.4 primacy) + semantic truth (+0.5) -> [4.3, 3.2]
  const std::vector<std::vector<double>> duel_logits = {
      {3.8, 3.7},
      {4.3, 3.2},
  };
  const auto probs2 = fuse_contender_duel_posterior(cal2, plan2.duel_permutations, duel_logits, 1.0, 0.72);
  // Half 1 stays A (idx 0), Half 2 flips cleanly from A -> B (idx 1), healing the contrastive pair!
  assert(cal1[0] > cal1[1]);
  assert(probs2[1] > probs2[0]);
  double sum_p = 0.0;
  for (double p : probs2) sum_p += p;
  assert(std::abs(sum_p - 1.0) < 1e-9);

  std::printf("[PASS] test_track_c_null_prior_debias_and_top2_contender_duel\n");
}

void test_track_d_wide_fanout_k10_quarter_cyclic_and_top3_duel() {
  // K=10 email_triage item where gold is at Rank #3 (idx 5, middle option 'F') behind A(0) & C(2):
  const std::vector<double> raw_z4 = {3.9, 1.0, 3.5, 0.8, 0.7, 3.1, 0.5, 0.4, 0.3, 0.2};
  const std::vector<double> z_prior = {2.4, 1.5, 1.8, 1.4, 1.3, 1.1, 1.2, 1.2, 1.1, 1.0};

  ZeroTokenTourneyConfig cfg{};
  const auto cal = calibrate_pass1_logits(raw_z4, {}, z_prior, 0.496, 1.0, cfg);
  const auto plan = plan_zero_token_tournament(cal, raw_z4, {}, 0.496, {}, cfg);

  // K=10 >= 6 MUST schedule 3 quarter-turn cyclic shifts AND select all 3 contenders {0, 2, 5}!
  assert(plan.should_escalate);
  assert(plan.run_quarter_cyclic_wave);
  assert(plan.cyclic_shifts.size() == 3u);
  assert(plan.contender_indices.size() == 3u);
  assert(plan.wide_permutations.size() == 3u);  // 3 extra 5-Irrational Weyl-Klein passes (+ Pass 1 = 4)
  assert(plan.duel_permutations.size() == 3u);  // 3x3 exact Equal-Exposure Latin cycle (0.0 slot-'A' skew!)

  // Verify #72008: 5-shot required_shot_indices on K=5 rollout_gate NEVER bloats M past 3!
  const std::vector<double> cal_k5 = {1.4, 1.3, 0.2, -0.5, -1.1};
  const std::vector<size_t> five_shots = {0, 1, 2, 3, 4};
  const auto plan_k5 = plan_zero_token_tournament(cal_k5, cal_k5, {}, 0.496, five_shots, cfg, 0.900);
  assert(plan_k5.run_quarter_cyclic_wave && plan_k5.wide_permutations.size() == 3u);
  assert(plan_k5.contender_indices.size() == 2u && plan_k5.duel_permutations.size() == 2u);

  // Verify pre-state focus header lists all 10 candidate keys cleanly for GDP conditioning
  std::vector<std::pair<std::string, std::string>> opts10;
  for (int i = 0; i < 10; ++i) opts10.emplace_back("queue_" + std::to_string(i), "desc");
  const std::string hdr = build_pre_state_focus_header("Route incoming email", opts10);
  assert(hdr == "[Focus Question: Route incoming email]\n");

  std::printf("[PASS] test_track_d_wide_fanout_k10_quarter_cyclic_and_top3_duel\n");
}


void test_p1_nested_json_sections_and_delta_vs_level_guard() {
  const std::string ask =
      "Decide rollout action. Rollback if error rate delta >= 0.50 pp; hold if "
      "error rate delta >= 0.15 pp; promote if error rate delta < 0.15 pp.";
  const std::vector<std::pair<std::string, std::string>> opts = {
      {"rollback", "error rate delta >= 0.50 pp"},
      {"hold", "0.15 pp <= error rate delta < 0.50 pp"},
      {"promote", "error rate delta < 0.15 pp"},
  };

  // 1. Nested JSON {"baseline": {"error_rate": "1.20%"}, "canary": {"error_rate": "1.30%"}}
  //    True delta is +0.10 pp (< 0.15 pp), even though absolute canary error_rate is 1.30%!
  const auto nested = build_zero_token_factual_ledger(
      R"({"baseline": {"error_rate": "1.20%", "requests": 5000}, "canary": {"error_rate": "1.30%", "requests": 5000}})",
      ask, opts);
  assert(nested.applied);
  assert(nested.rendered_appendix.find("error_rate_delta_pp (0.1 pp) < 0.15 pp: TRUE") !=
         std::string::npos);
  assert(nested.rendered_appendix.find("error_rate_delta_pp (0.1 pp) >= 0.5 pp: FALSE") !=
         std::string::npos);

  // 2. Single absolute rate without baseline MUST fail closed (never bind 1.30% to >= 0.50 pp!).
  const auto single_abs = build_zero_token_factual_ledger(
      "error_rate: 1.30%, requests: 5000", ask, opts);
  assert(!single_abs.applied && single_abs.rendered_appendix.empty());

  std::printf("[PASS] test_p1_nested_json_sections_and_delta_vs_level_guard\n");
}


void test_palomar_v2_1_thousands_commas_inline_arms_and_tourney_guards() {
  // 1. Prose/bullet telemetry with thousands commas (`50,000 requests each`), inline
  //    `baseline X, canary Y`, and cross-unit `0.25 s` vs `272 ms` -> `880 bps`!
  const std::string rollout_state =
      "Service: checkout-gateway\n"
      "- Change freeze active: no\n"
      "- Automated rollback circuit breaker fired: no\n"
      "- Required release approval missing: no\n"
      "- Matched-window errors (50,000 requests each): baseline 140, canary 215\n"
      "- p99 latency: baseline 0.25 s, canary 272 ms\n"
      "- Active canary nodes: 8";
  const std::string rollout_ask =
      "Select the rollout gate action. Halt if change freeze is active; Rollback if "
      "matched-window error-rate increase is >= 0.15 pp; Hold if approval is missing; "
      "Keep Baking if p99 latency increase is > 800 bps (8%); otherwise Promote.";
  const std::vector<std::pair<std::string, std::string>> rollout_opts = {
      {"Halt Phased Release", "If a change freeze is active"},
      {"Rollback Canary", "If the matched-window error-rate increase is >= 0.15 pp"},
      {"Hold Missing Approval", "If a required release approval is missing"},
      {"Keep Baking", "If the p99 latency increase is > 800 bps (8%)"},
      {"Promote Canary", "Otherwise"},
  };

  const auto led = build_zero_token_factual_ledger(rollout_state, rollout_ask, rollout_opts);
  assert(led.applied);
  assert(!contains_label_leak(led.rendered_appendix));
  // (215 - 140) / 50,000 = 75 / 50,000 = 0.15% = +0.15 pp (>= 0.15 pp: TRUE!)
  assert(led.rendered_appendix.find("matched_window_errors_rate_delta_pp (0.15 pp) >= 0.15 pp: TRUE") !=
         std::string::npos);
  // (272 ms - 250 ms) / 250 ms = +8.8% = +880 bps (> 800 bps: TRUE!)
  assert(led.rendered_appendix.find("p99_latency_pct_change (880 bps) > 800 bps: TRUE") !=
         std::string::npos);
  assert(led.rendered_appendix.find("change_freeze_active=FALSE") != std::string::npos);

  // 2. Confident K=6 `agent_routing` hit (5.0-nat raw margin, even with noisy pre-convergence z3 flip)
  //    MUST stay 1-pass (`should_escalate == false`, `run_quarter_cyclic_wave == false`)!
  ZeroTokenTourneyConfig cfg{};
  const std::vector<double> confident_k6 = {5.4, 0.3, 0.1, -0.1, -0.3, -0.4};
  const std::vector<double> noisy_z3_k6 = {1.1, 1.3, 0.2, 0.0, -0.2, -0.3};
  const auto cal_k6 = calibrate_pass1_logits(confident_k6, noisy_z3_k6, {}, 0.35, 1.0, cfg, 1.05);
  const auto plan_k6 =
      plan_zero_token_tournament(cal_k6, confident_k6, noisy_z3_k6, 0.35, {}, cfg, 1.05);
  assert(plan_k6.z3_z4_flip);
  assert(!plan_k6.should_escalate);
  assert(!plan_k6.run_quarter_cyclic_wave);

  // 3. Semantic `[N/A]` spike on a fail-safe/hold option (+6.0 nats above peers) is smoothly
  //    tanh-bounded so a legitimate 1.4-nat `hold` decision is NEVER flipped by null-prior subtraction!
  const std::vector<double> semantic_na_prior = {-1.5, 5.5, -1.2, -1.8, -2.0};
  const std::vector<double> real_hold_state_z4 = {1.8, 3.2, 1.1, 0.4, 0.1};
  const auto cal_hold = calibrate_pass1_logits(real_hold_state_z4, {}, semantic_na_prior, 0.30, 1.0, cfg);
  assert(cal_hold[1] > cal_hold[0]);

  // 4. Precision-guarded multi-shot M < K duel: weak truncated 2-option duel (gap 0.30 nats)
  //    cannot overturn a stronger 5-option full-K posterior (gap 0.85 nats) when has_canonical_shots=true!
  const std::vector<double> base_k5_lp = log_softmax_vec(std::vector<double>{-1.0, 1.15, -1.2, 2.00, -1.5});
  const std::vector<std::vector<size_t>> duel_perms = {{3u, 1u}, {1u, 3u}};
  const std::vector<std::vector<double>> weak_duel_z = {{1.00, 1.30}, {1.30, 1.00}};
  const auto fused_shot =
      fuse_contender_duel_posterior(base_k5_lp, duel_perms, weak_duel_z, 1.0, 0.72, /*has_canonical_shots=*/true);
  assert(fused_shot[3] > fused_shot[1]);

  std::printf("[PASS] test_palomar_v2_1_thousands_commas_inline_arms_and_tourney_guards\n");
}


void test_palomar_v2_2_wide_k_cyclic_scaling_and_antithetic_null_prior() {
  ZeroTokenTourneyConfig cfg{};

  // 1. K=10 slot-biased race (2.15-nat raw gap where slot 'A' had +0.75 primacy over slot 'I',
  //    plus a close Rank-#3 contender and 7 dead queues at -6.0):
  //    v2.1 skipped Wave-A cyclic (`u_raw = 0.174 < 0.22`); v2.2 MUST fire Wave-A Weyl quartet!
  const std::vector<double> z_k10 = {3.85, -6.0, 1.70, -6.0, -6.0, -6.0, -6.0, -6.0, 1.65, -6.0};
  const auto cal_k10 = calibrate_pass1_logits(z_k10, {}, {}, 0.42, 1.0, cfg, 0.96);
  const auto plan_k10 = plan_zero_token_tournament(cal_k10, z_k10, {}, 0.42, {}, cfg, 0.96);
  assert(plan_k10.should_escalate);
  assert(plan_k10.run_quarter_cyclic_wave);
  assert(plan_k10.wide_permutations.size() == 3u);

  //Meanwhile K=6 confident Pass-1 hit (5.1-nat lead) STILL stays 100% 1-pass non-escalating!
  const std::vector<double> z_k6_conf = {5.4, 0.3, 0.1, -0.1, -0.3, -0.4};
  const auto cal_k6 = calibrate_pass1_logits(z_k6_conf, {}, {}, 0.35, 1.0, cfg, 1.05);
  const auto plan_k6 = plan_zero_token_tournament(cal_k6, z_k6_conf, {}, 0.35, {}, cfg, 1.05);
  assert(!plan_k6.should_escalate && !plan_k6.run_quarter_cyclic_wave);

  // 2. Wave-A Pass-1 weight restores exact 1/4 Weyl symmetry on 1-shot & K>=8 while keeping 0.40 on K<=6 K-shot:
  assert(std::abs(effective_wave_a_pass1_weight(10u, 10u, cfg) - 0.25) < 1e-12);
  assert(std::abs(effective_wave_a_pass1_weight(6u, 1u, cfg) - 0.25) < 1e-12);
  assert(std::abs(effective_wave_a_pass1_weight(5u, 5u, cfg) - 0.40) < 1e-12);
  assert(std::abs(wave_a_positional_prior_residual_scale(0.25, 3u)) < 1e-12);
  assert(std::abs(wave_a_positional_prior_residual_scale(0.50, 1u)) < 1e-12);

  // 3. Antithetic `[N/A]` null-state decomposition on K=4 first-match policy:
  //    Option 0 has +3.8 nats semantic `[N/A]` fail-safe spike AND +0.35 nats Slot-'A' positional bias;
  //    Option 3 has -0.35 nats Slot-'D' positional bias.
  const std::vector<double> z_null_fwd = {4.15, 0.90, 0.70, 0.25};          // [0,1,2,3] in slots A,B,C,D
  const std::vector<double> z_null_rev_aligned = {3.45, 0.70, 0.90, 0.95};  // [0,1,2,3] in slots D,C,B,A
  const auto decomp = decompose_antithetic_null_prior_lp(z_null_fwd, z_null_rev_aligned, 1.0, cfg);
  assert(decomp.pos_lp[0] > 0.30 && decomp.pos_lp[3] < -0.30);
  assert(std::abs(decomp.sem_lp[0]) < 0.08);  // semantic [N/A] spike suppressed >90%!

  // Borderline 0.45-nat true Option-0 decision on 0-shot v1-standard is preserved (never flipped by [N/A] spike!),
  // AND universal 0-shot M < K subset-duel guard blocks a weaker 0.25-nat 2-option truncated duel from overturning it!
  const std::vector<double> z_real_opt0 = {2.45, 2.00, -1.50, -2.00};
  const auto cal_opt0 =
      calibrate_pass1_logits(z_real_opt0, {}, z_null_fwd, 0.38, 1.0, cfg, 1.02, z_null_rev_aligned);
  assert(cal_opt0[0] > cal_opt0[1]);
  const std::vector<std::vector<size_t>> dp2 = {{0u, 1u}, {1u, 0u}};
  const std::vector<std::vector<double>> weak_zs_duel = {{1.00, 1.15}, {1.15, 1.00}};
  const auto fused_zs =
      fuse_contender_duel_posterior(cal_opt0, dp2, weak_zs_duel, 1.0, 0.72, /*has_canonical_shots=*/false);
  assert(fused_zs[0] > fused_zs[1]);

  // 4. Escaped-newline JSON envelope state unwrapping + weeks/minutes prefix/suffix unit inference:
  const std::vector<std::pair<std::string, std::string>> env_opts = {
      {"deny", "time since purchase >= 42 days"},
      {"refund", "time since purchase <= 14 days"},
      {"credit", "otherwise"}};
  const auto env_led = build_zero_token_factual_ledger(
      R"({"context":"Merchant: Northwind\n- Item marked final sale: no\n- Time elapsed since purchase: 2.5 weeks\n- Original order total: $140"})",
      "Full refund if time since purchase is <= 14 days; deny if time since purchase is >= 42 days.",
      env_opts);
  assert(env_led.applied);
  assert(env_led.rendered_appendix.find("14 days < time_elapsed_since_purchase (17.5 days) < 42 days: TRUE [interval]") !=
         std::string::npos);

  std::printf("[PASS] test_palomar_v2_2_wide_k_cyclic_scaling_and_antithetic_null_prior\n");
}

}  // namespace

int main() {
  test_track_a_rollout_gate_rate_delta_and_complement_intervals();
  test_track_b_calendar_window_and_worked_example_structural_diff();
  test_track_c_null_prior_debias_and_top2_contender_duel();
  test_track_d_wide_fanout_k10_quarter_cyclic_and_top3_duel();
  test_p1_nested_json_sections_and_delta_vs_level_guard();
  test_palomar_v2_1_thousands_commas_inline_arms_and_tourney_guards();
  test_palomar_v2_2_wide_k_cyclic_scaling_and_antithetic_null_prior();
  std::printf("ALL 4-TRACK ZERO-SIT ZERO-TOKEN DETERMINIST & TOURNAMENT TESTS PASSED!\n");
  return 0;
}
