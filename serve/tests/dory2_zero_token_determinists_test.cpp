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

void test_track_a_release_gate_rate_delta_and_complement_intervals() {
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

  std::printf("[PASS] test_track_a_release_gate_rate_delta_and_complement_intervals\n");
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
  // Simulate queue-routing contrastive pair where Option A has a +1.2 logit prior head start:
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
  // K=10 wide-fanout routing item where gold is at Rank #3 (idx 5, middle option 'F') behind A(0) & C(2):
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

  // Verify #72008: 5-shot required_shot_indices on K=5 release-gate schema NEVER bloats M past 3!
  const std::vector<double> cal_k5 = {1.4, 1.3, 0.2, -0.5, -1.1};
  const std::vector<size_t> five_shots = {0, 1, 2, 3, 4};
  const auto plan_k5 = plan_zero_token_tournament(cal_k5, cal_k5, {}, 0.496, five_shots, cfg, 0.900);
  assert(plan_k5.run_quarter_cyclic_wave && plan_k5.wide_permutations.size() == 4u);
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

  // 2. Confident K=6 specialist-routing hit (5.0-nat raw margin, even with noisy pre-convergence z3 flip)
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


void test_palomar_v2_3_prose_json_tables_pareto_lock_and_cascade_tourney() {
  using namespace kps::serve::dory2_det;
  using namespace kps::serve::dory2_tourney;

  const std::string ask =
      "Evaluate canary release gate in precedence order: rollback immediately if 5xx error rate "
      "increase >= 0.15 pp or p99 latency increase > 12%; hold for soak if soak duration < 45 min; "
      "promote otherwise.";
  const std::vector<std::pair<std::string, std::string>> opts = {
      {"rollback", "5xx error rate increase >= 0.15 pp or p99 latency increase > 12%"},
      {"hold", "soak duration < 45 min"},
      {"expand_25", "traffic < 20,000 requests and no blocking issue"},
      {"promote", "all gates pass; otherwise promote"},
  };

  // 1. JSON-wrapped multi-paragraph realistic prose state (`{"domain": ..., "context": "...\n..."}`)
  const std::string json_prose_state =
      R"({"domain":"canary_ops","context":"Release summary for checkout-v42:\nDuring the afternoon canary window, 5xx error rate rose from 0.30% to 0.44% while p95 latency was 110 ms and canary p99 latency is 218 ms (baseline 200 ms).\nThe canary has soaked for 50 minutes across 30,000 requests."})";
  const auto led_json = build_zero_token_factual_ledger(json_prose_state, ask, opts);
  assert(led_json.applied);
  assert(led_json.rendered_appendix.find("(0.14 pp) >= 0.15 pp: FALSE") != std::string::npos);
  assert(led_json.rendered_appendix.find("(9%) > 12%: FALSE") != std::string::npos);
  assert(led_json.rendered_appendix.find("(50 min) < 45 min: FALSE") != std::string::npos);

  // 2. Markdown pipe table with exact same numbers produces identical TRUE/FALSE verdicts!
  const std::string table_state =
      "Canary telemetry snapshot (soaked for 50 minutes across 30k requests):\n"
      "| Metric | Baseline | Canary |\n"
      "| --- | --- | --- |\n"
      "| 5xx Error Rate | 0.30% | 0.44% |\n"
      "| P99 Latency | 0.20 s | 218 ms |\n";
  const auto led_tbl = build_zero_token_factual_ledger(table_state, ask, opts);
  assert(led_tbl.applied);
  assert(led_tbl.rendered_appendix.find("(0.14 pp) >= 0.15 pp: FALSE") != std::string::npos);
  assert(led_tbl.rendered_appendix.find("(9%) > 12%: FALSE") != std::string::npos);
  assert(led_tbl.rendered_appendix.find("(50 min) < 45 min: FALSE") != std::string::npos);

  // 3. Pareto-Lock Zero-Perturbation Invariant on adversarial pure semantic prompts:
  //    - Substring trap: `account_age: 4` vs `"page on-call if affected services > 2"` ("age" inside "page"!)
  //    - Generic head trap: `retry_count: 5` vs `"affected_user_count > 3"` ("count" without shared subject!)
  //    - Percentile conflict: `p95_latency: 400 ms` vs `"p99_latency > 250 ms"`
  const std::vector<std::pair<std::string, std::string>> sem_opts = {
      {"page_oncall", "page on-call immediately if affected services > 2 or affected_user_count > 3"},
      {"queue_normal", "route to standard support queue"},
      {"close_spam", "archive promotional message"},
  };
  const std::string sem_state =
      R"({"domain":"inbox","context":"account_age: 4\nretry_count: 5\np95_latency: 400 ms\nCustomer wrote: Hi team, 2 colleagues noticed dark-mode icon alignment looks off on page 3."})";
  const auto led_sem = build_zero_token_factual_ledger(
      sem_state, "Classify incoming support message.", sem_opts);
  assert(!led_sem.applied);
  assert(led_sem.rendered_appendix.empty());

  // 4. Complement-cascade detector preserves Full-K on K=4 (`M=4` Williams-DNA) and skips M<K after K=5 Weyl!
  assert(has_cross_option_complement_dependency(ask, opts));
  ZeroTokenTourneyConfig ccfg{};
  ccfg.is_complement_cascade = true;
  ccfg.preserve_full_k_on_cascade = true;
  const std::vector<double> z_k4 = log_softmax_vec(std::vector<double>{2.1, 2.0, 0.5, 1.9});
  const std::vector<double> raw_k4 = {2.1, 2.0, 0.5, 1.9};
  const auto plan_k4 = plan_zero_token_tournament(z_k4, raw_k4, {}, 0.42, {}, ccfg, 0.95);
  assert(plan_k4.should_escalate);
  assert(plan_k4.contender_indices.size() == 4u);
  assert(plan_k4.duel_permutations.size() == 4u);

  const std::vector<std::pair<std::string, std::string>> indep_opts = {
      {"billing", "invoice or charge inquiry"},
      {"technical", "bug or crash report"},
      {"shipping", "parcel tracking request"},
      {"feedback", "product feature suggestion"},
  };
  assert(!has_cross_option_complement_dependency("Route customer inquiry.", indep_opts));

  std::printf("[PASS] test_palomar_v2_3_prose_json_tables_pareto_lock_and_cascade_tourney\n");
}


void test_palomar_v2_4_mirror_immunity_drop_polarity_unit_suffix_and_duel_recovery() {
  using namespace kps::serve::dory2_det;
  using namespace kps::serve::dory2_tourney;

  // 1. Non-canonical arm prefixes (`current_*`, `rollout_*`, `candidate_*`, `prod_*`) NEVER
  //    self-cancel via duplicate shadow clones, AND homologous deltas still synthesize cleanly!
  const std::string ask =
      "Select release action: abort if error rate > 0.50% or error rate increase >= 0.15 pp or "
      "p99_ms > 250 or conversion rate drop >= 0.40 pp; hold if canary_minutes < 30 or "
      "window < 30 min; promote otherwise.";
  const std::vector<std::pair<std::string, std::string>> opts = {
      {"abort", "error rate > 0.50% or error rate increase >= 0.15 pp or p99_ms > 250 or conversion rate drop >= 0.40 pp"},
      {"hold", "canary_minutes < 30 or window < 30 min"},
      {"promote", "otherwise"},
  };
  const std::string state =
      "prod_error_rate: 0.20%, current_error_rate: 0.42%, "
      "prod_conversion_rate: 4.00%, current_conversion_rate: 3.50%, "
      "current_p99_ms: 215, canary_minutes: 25, window_min: 20, freeze_active: false";
  const auto led = build_zero_token_factual_ledger(state, ask, opts);
  assert(led.applied);
  // Active cohort `current_error_rate (0.42%)` beats `prod_error_rate (0.20%)` with zero tie wipeout:
  assert(led.rendered_appendix.find("current_error_rate (0.42%) > 0.5%: FALSE") != std::string::npos);
  // Homologous delta across `prod_*` and `current_*` synthesizes +0.22 pp >= 0.15 pp: TRUE!
  assert(led.rendered_appendix.find("error_rate_delta_pp (0.22 pp) >= 0.15 pp: TRUE") != std::string::npos);
  // Unsigned drop polarity: 4.00% -> 3.50% is +0.50 pp drop >= 0.40 pp: TRUE (never -0.50 >= +0.40 FALSE!):
  assert(led.rendered_appendix.find("conversion_rate_drop_pp (0.5 pp) >= 0.4 pp: TRUE") != std::string::npos);
  // Bare-number context-suffix unit inference (`p99_ms > 250`, `canary_minutes < 30`) + `window_min < 30 min`:
  assert(led.rendered_appendix.find("current_p99_ms (215 ms) > 250 ms: FALSE") != std::string::npos);
  assert(led.rendered_appendix.find("canary_minutes (25 min) < 30 min: TRUE") != std::string::npos);
  assert(led.rendered_appendix.find("window_min (20 min) < 30 min: TRUE") != std::string::npos);
  assert(led.rendered_appendix.find("freeze_active=FALSE") != std::string::npos);

  // 2. Unindented Markdown bullets under `Baseline:` / `Canary:` headers + bidirectional `relative` %:
  const std::string bullet_state =
      "Baseline:\n"
      "- error_rate: 0.40%\n"
      "Canary:\n"
      "- error_rate: 0.52%\n";
  const std::vector<std::pair<std::string, std::string>> rel_opts = {
      {"abort", "relative error rate increase > 25%"},
      {"promote", "otherwise"},
  };
  const auto led_rel = build_zero_token_factual_ledger(
      bullet_state, "Abort if relative error rate increase > 25%; otherwise promote.", rel_opts);
  assert(led_rel.applied);
  // (0.52 - 0.40) / 0.40 = +30% > 25%: TRUE!
  assert(led_rel.rendered_appendix.find("error_rate_relative_pct_change (30%) > 25%: TRUE") !=
         std::string::npos);

  // 3. Default v2.4 tournament schedules focused M=2/3 Wave-B contender duels on K=5 cascades!
  ZeroTokenTourneyConfig dcfg{};
  dcfg.is_complement_cascade = true;
  assert(!dcfg.preserve_full_k_on_cascade);
  const std::vector<double> z_k5 = log_softmax_vec(std::vector<double>{2.05, 1.98, 0.1, -0.6, -1.2});
  const std::vector<double> raw_k5 = {2.05, 1.98, 0.1, -0.6, -1.2};
  const std::vector<size_t> s5 = {0, 1, 2, 3, 4};
  const auto plan_k5 = plan_zero_token_tournament(z_k5, raw_k5, {}, 0.44, s5, dcfg, 0.94);
  assert(plan_k5.should_escalate);
  assert(plan_k5.run_quarter_cyclic_wave);
  assert(plan_k5.contender_indices.size() == 2u);
  assert(plan_k5.duel_permutations.size() == 2u);

  std::printf("[PASS] test_palomar_v2_4_mirror_immunity_drop_polarity_unit_suffix_and_duel_recovery\n");
}


void test_palomar_v2_5_false_true_pruning_and_natural_calendar_windows() {
  using namespace kps::serve::dory2_det;

  // 1. Noun-bridge polarity ("exceeds the maximum of 250 ms", "below the minimum of 30 minutes"),
  //    unified out-of-band `[q1, q2]` interval (`0` spurious out-of-band TRUEs!), `change_freeze`
  //    cross-clause delta-bleed immunity, post-threshold `"above baseline"` delta detection, and
  //    single-cutpoint `(P, ~P)` option-complement collapse:
  const std::string ask =
      "Evaluate release decision.";
  const std::vector<std::pair<std::string, std::string>> opts = {
      {"abort", "Abort if p99 latency exceeds the maximum of 250 ms or error rate is more than 0.20% above baseline"},
      {"pause", "Pause if soak duration is below the minimum of 30 minutes or error rate increase is between 0.10 pp and 0.20 pp"},
      {"advance", "Advance if no change freeze is active and p99 latency is below 250 ms and soak duration is 30 minutes or more"},
  };
  // Healthy canary: error_rate 0.30% -> 0.35% (+0.05 pp; absolute 0.35% > 0.20% would be a false-TRUE
  // if `"above baseline"` were missed!), p99_ms 190 -> 210 ms (<= 250 ms), soak = 45 min (>= 30 min):
  const std::string healthy_state =
      "baseline_error_rate: 0.30%, canary_error_rate: 0.35%, "
      "baseline_p99_latency: 190 ms, canary_p99_latency: 210 ms, "
      "soak_duration: 45 min, max_cpu_pct: 85%, cpu_pct: 42%, change_freeze: false";
  const auto led_healthy = build_zero_token_factual_ledger(healthy_state, ask, opts);
  assert(led_healthy.applied);
  // EVERY single breach/hold/band predicate on this healthy state MUST certify FALSE (`predicates_true == 0`!)
  assert(led_healthy.predicates_true == 0u);
  assert(led_healthy.predicates_false == 4u);
  assert(led_healthy.rendered_appendix.find("canary_p99_latency (210 ms) > 250 ms: FALSE") != std::string::npos);
  assert(led_healthy.rendered_appendix.find("error_rate_delta (0.05%) > 0.2%: FALSE") != std::string::npos);
  assert(led_healthy.rendered_appendix.find("soak_duration (45 min) < 30 min: FALSE") != std::string::npos);
  assert(led_healthy.rendered_appendix.find("0.1 pp <= error_rate_delta_pp (0.05 pp) <= 0.2 pp: FALSE [interval]") !=
         std::string::npos);
  // Distractor `max_cpu_pct` MUST NOT bloat explicit-rubric ledgers!
  assert(led_healthy.rendered_appendix.find("cpu_pct") == std::string::npos);

  // 2. Natural English calendar dates (`Month DD, YYYY`, `Mon. DDth, YYYY`, `DD Mon YYYY`, `MM/DD/YYYY`),
  //    3-date post-threshold `"within 30 days of delivery"` / `"31-60 days after delivery"` / `"after 60 days"`,
  //    rubric-unique lifecycle anchor inheritance, `"delivered N days ago"`, and `$` price threshold promotion:
  const std::string ret_ask =
      "Evaluate customer return request (eligibility window measured from delivery date).";
  const std::vector<std::pair<std::string, std::string>> ret_opts = {
      {"full_refund", "Full refund within 30 days if unopened and order under $500"},
      {"manager_review", "Manager review within 30 days for purchases of $500 or more"},
      {"store_credit", "Store credit 31-60 days"},
      {"deny", "Deny after 60 days"},
  };
  const std::string ret_state_prose =
      R"({"domain":"commerce","context":"Order placed on Feb 10, 2025, item_price: 620.00, delivered on Feb 14, 2025, and return requested on Mar 20, 2025. Packaging unopened: yes."})";
  const auto led_ret = build_zero_token_factual_ledger(ret_state_prose, ret_ask, ret_opts);
  assert(led_ret.applied);
  // Feb 14, 2025 -> Mar 20, 2025 (non-leap Feb = 28 days -> 14 + 20 = 34 days!)
  assert(led_ret.rendered_appendix.find("delivery_elapsed_days (34 days) <= 30 days: FALSE") != std::string::npos);
  assert(led_ret.rendered_appendix.find("31 days <= delivery_elapsed_days (34 days) <= 60 days: TRUE [interval]") !=
         std::string::npos);
  assert(led_ret.rendered_appendix.find("delivery_elapsed_days (34 days) > 60 days: FALSE") != std::string::npos);
  assert(led_ret.rendered_appendix.find("item_price ($620) >= $500: TRUE") != std::string::npos);

  // Relative prose elapsed window (`"delivered 24 days ago"`) + `DD Mon YYYY` & `MM/DD/YYYY`:
  const auto led_ago = build_zero_token_factual_ledger(
      "Customer bought headphones ($140) and parcel was delivered 24 days ago.",
      "Approve refund within 30 days of delivery; deny after 30 days of delivery.",
      {{{"approve", "within 30 days of delivery"}, {"deny", "after 30 days of delivery"}}});
  assert(led_ago.applied);
  assert(led_ago.rendered_appendix.find("delivery_elapsed_days (24 days) <= 30 days: TRUE") != std::string::npos);

  std::printf("[PASS] test_palomar_v2_5_false_true_pruning_and_natural_calendar_windows\n");
}


void test_palomar_v2_6_disjoint_ratio_families_and_real_prose_windows() {
  using namespace kps::serve::dory2_det;

  // 1. Live Catch #1 reproduction: canary error rate (0.9% / 2.6%) + remaining_error_budget (58%)
  //    against error-rate threshold `> 2.0%` -> remaining_error_budget MUST NEVER bind to `> 2.0%`!
  {
    const std::string ask = "Determine canary deployment progression.";
    const std::vector<std::pair<std::string, std::string>> opts = {
        {"promote", "Promote canary if error rate <= 2.0% and no active freeze"},
        {"rollback", "Rollback immediately if error rate > 2.0%"},
    };
    const std::string state_a =
        "Canary deployment telemetry: canary error rate remains at 0.9% across 18,400 requests, "
        "with 58% of the error budget remaining.";
    const auto led_a = build_zero_token_factual_ledger(state_a, ask, opts);
    assert(led_a.applied);
    assert(led_a.rendered_appendix.find("remaining_error_budget") == std::string::npos);
    assert(led_a.rendered_appendix.find("canary_error_rate (0.9%) > 2%: FALSE") != std::string::npos);

    const auto led_only_b = build_zero_token_factual_ledger(
        "remaining_error_budget: 58%, active_freeze: false", ask, opts);
    assert(!led_only_b.applied);
    assert(led_only_b.rendered_appendix.empty());

    const auto led_b = build_zero_token_factual_ledger(
        "canary_5xx_rate: 2.6%, remaining_error_budget: 58%", ask, opts);
    assert(led_b.applied);
    assert(led_b.rendered_appendix.find("remaining_error_budget") == std::string::npos);
    assert(led_b.rendered_appendix.find("canary_5xx_rate (2.6%) > 2%: TRUE") != std::string::npos);
  }

  // 2. Live Catch #2 reproduction: canary_error_rate = 0.31% + remaining_error_budget = 62%
  //    with BOTH an error-rate gate (`> 0.1%`) AND an error-budget gate (`error budget < 20%`):
  //    canary_error_rate MUST NEVER bind to `< 20%` or merge into `0.1% < canary_error_rate < 20%`!
  {
    const std::string ask = "Evaluate staged release telemetry.";
    const std::vector<std::pair<std::string, std::string>> opts = {
        {"hold", "Hold release if canary error rate > 0.1% or error budget < 20%"},
        {"abort", "Abort release if canary error rate > 1.0%"},
        {"advance", "Advance release when canary error rate <= 0.1% and error budget >= 20%"},
    };
    const std::string state =
        "Telemetry summary: canary_error_rate = 0.31%; 62% error budget remaining.";
    const auto led = build_zero_token_factual_ledger(state, ask, opts);
    assert(led.applied);
    assert(led.rendered_appendix.find("canary_error_rate (0.31%) < 20%") == std::string::npos);
    assert(led.rendered_appendix.find("0.1% < canary_error_rate (0.31%) < 20%") == std::string::npos);
    assert(led.rendered_appendix.find("remaining_error_budget (62%) < 20%: FALSE") != std::string::npos);
    assert(led.rendered_appendix.find("0.1% < canary_error_rate (0.31%) <= 1%: TRUE [interval]") !=
           std::string::npos);
  }

  // 3. Disjoint Traffic Share vs Fault Rate, Health Hit/Pass vs Fault Miss/Error, Discount vs Fee:
  {
    const auto led_tr = build_zero_token_factual_ledger(
        "canary_traffic_share: 25%, soak_minutes: 45",
        "Rollback if canary error rate > 2.0%",
        {{{"rollback", "canary error rate > 2.0%"}, {"keep", "otherwise"}}});
    assert(!led_tr.applied);

    const auto led_ch = build_zero_token_factual_ledger(
        "canary_cache_hit_rate: 94%",
        "Rollback if cache miss rate > 5%",
        {{{"rollback", "cache miss rate > 5%"}, {"keep", "otherwise"}}});
    assert(!led_ch.applied);

    const auto led_df = build_zero_token_factual_ledger(
        "discount_pct: 25%",
        "Apply surcharge if restocking fee > 15%",
        {{{"apply", "restocking fee > 15%"}, {"waive", "otherwise"}}});
    assert(!led_df.applied);
  }

  // 4. Clock-colon (`14:30 UTC`) prose immunity + hyphenated `30-day return window` +
  //    `outside 30 days` + prose purchase price (`paid $240.00`) & markdown (`25% off`):
  {
    const std::string state =
        "Delivered on 2026-03-05 at 14:30 UTC, requested on 2026-03-27 at 09:15 UTC. "
        "The customer paid $240.00 for the espresso machine at 25% off.";
    const std::string ask = "Determine eligibility under the retail return policy.";
    const std::vector<std::pair<std::string, std::string>> opts = {
        {"approve", "Full refund within the 30-day return window of delivery for items under $300 and markdown under 30%"},
        {"credit", "Store credit for items discounted 30% or more"},
        {"deny", "Deny requests outside the 30-day return window of delivery"},
    };
    const auto led = build_zero_token_factual_ledger(state, ask, opts);
    assert(led.applied);
    assert(led.rendered_appendix.find("elapsed_days (22 days)") != std::string::npos);
    assert(led.rendered_appendix.find("purchase_price ($240) < $300: TRUE") != std::string::npos);
    assert(led.rendered_appendix.find("discount_pct (25%) >= 30%: FALSE") != std::string::npos);
  }

  std::printf("[PASS] test_palomar_v2_6_disjoint_ratio_families_and_real_prose_windows\n");
}



void test_palomar_v2_7_real_prose_5_gate_rollout_and_future_date_guard() {
  using namespace kps::serve::dory2_det;

  // 1. Verbatim 5-gate real prose (`re32_rollout_gate_02134_fs`) across explicit, mixed, and delegated rubrics:
  const std::string rg_state =
      "The canary has soaked for 95 minutes (minimum 90 minutes), "
      "Remaining error budget is 42% (floor 40%), "
      "sample size is 5000 completed observations (minimum 2000), "
      "p99 latency delta is 3% above baseline (limit 5%), "
      "canary error rate is 0.09 percentage points above baseline (tolerance 0.10 points).";
  const std::string ask_exp =
      "Evaluate rollout gate: promote if canary soak is at least 90 minutes, "
      "remaining error budget >= 40%, sample size >= 2000, p99 latency delta <= 5%, "
      "and canary error rate is within 0.10 points of baseline.";
  const std::vector<std::pair<std::string, std::string>> opts_exp = {
      {"promote", "soak at least 90 minutes, error budget at least 40%, sample size at least 2000, p99 latency delta at most 5%, and error rate delta at most 0.10 points"},
      {"hold", "soak < 90 minutes or sample size < 2000"},
      {"rollback", "remaining error budget < 40% or p99 latency delta > 5% or error rate > 0.10 points above baseline"},
  };
  const auto led_exp = build_zero_token_factual_ledger(rg_state, ask_exp, opts_exp);
  assert(led_exp.applied);
  assert(led_exp.predicates_true == 5u && led_exp.predicates_false == 0u);
  assert(led_exp.rendered_appendix.find("soak_duration (95 min) >= 90 min: TRUE") != std::string::npos);
  assert(led_exp.rendered_appendix.find("remaining_error_budget (42%) >= 40%: TRUE") != std::string::npos);
  assert(led_exp.rendered_appendix.find("sample_size (5000) >= 2000: TRUE") != std::string::npos);
  assert(led_exp.rendered_appendix.find("p99_latency_delta (3%) <= 5%: TRUE") != std::string::npos);
  assert(led_exp.rendered_appendix.find("error_rate_delta_pp (0.09 pp) <= 0.1 pp: TRUE") != std::string::npos);

  // Post-threshold noun order ("at least a 90-minute soak", "at least 2000 observations"):
  const auto led_post = build_zero_token_factual_ledger(
      rg_state,
      "Promote after at least a 90-minute soak with at least 2000 observations.",
      {{{"promote", "at least a 90-minute soak and at least 2000 observations"}, {"hold", "otherwise"}}});
  assert(led_post.applied);
  assert(led_post.rendered_appendix.find("soak_duration (95 min) >= 90 min: TRUE") != std::string::npos);
  assert(led_post.rendered_appendix.find("sample_size (5000 observations) >= 2000 observations: TRUE") !=
         std::string::npos);

  // Ratio-dimension latency-vs-fault disjointness: `%` p99 latency delta MUST NEVER bind to `%` error rate!
  const auto led_disj = build_zero_token_factual_ledger(
      "p99 latency delta is 3% above baseline (limit 5%).",
      "Rollback if canary error rate increase > 1.0%.",
      {{{"rollback", "canary error rate increase > 1.0%"}, {"promote", "otherwise"}}});
  assert(!led_disj.applied && led_disj.rendered_appendix.empty());

  // Context-guarded `points` semantic lock: loyalty / story / ticket points MUST NEVER bind as `pp`!
  const auto led_pts_sem = build_zero_token_factual_ledger(
      "Customer account has 4,200 loyalty points and sprint story is 8 points.",
      "Route VIP members over 5,000 loyalty points or tickets over 5 points.",
      {{{"vip", "over 5,000 loyalty points"}, {"eng", "tickets over 5 points"}}});
  assert(!led_pts_sem.applied && led_pts_sem.rendered_appendix.empty());

  // 2. Multi-date `returns_policy` future concert/flight/expiry date guard:
  const std::string ret_state =
      "Customer purchased 2 concert tickets on 2026-03-01 for $180.00 and requested a refund on 2026-03-10 "
      "for the concert scheduled on 2026-04-20.";
  const std::vector<std::pair<std::string, std::string>> ret_opts = {
      {"full_refund", "Full refund within 14 days of purchase"},
      {"credit", "Account credit 15-30 days after purchase"},
      {"deny", "Deny more than 30 days after purchase"},
  };
  const auto led_ret = build_zero_token_factual_ledger(
      ret_state, "Evaluate ticket refund eligibility from purchase date.", ret_opts);
  assert(led_ret.applied);
  // True purchase_elapsed_days at request time is Mar 10 - Mar 1 = 9 days (NOT Apr 20 - Mar 1 = 50 days)!
  assert(led_ret.rendered_appendix.find("purchase_elapsed_days (9 days) <= 14 days: TRUE") != std::string::npos);
  assert(led_ret.rendered_appendix.find("50 days") == std::string::npos);

  std::printf("[PASS] test_palomar_v2_7_real_prose_5_gate_rollout_and_future_date_guard\n");
}

void test_palomar_v2_8_redteam_5_p0_p1_inversions_and_mega_delta() {
  using namespace kps::serve::dory2_det;

  // 1. P0-1 (`v32_rollout_gate_20550_fs`): `Soak completed 48 hours, next freeze starts 2026-03-15, today is 2026-03-02`
  //    MUST bind `soak_duration (48 h)` and NEVER date-derived `elapsed_days (312 h)`!
  {
    const std::string state =
        "Soak completed 48 hours, next freeze starts 2026-03-15, today is 2026-03-02.";
    const std::string ask = "Select rollout decision based on canary soak duration.";
    const std::vector<std::pair<std::string, std::string>> opts = {
        {"promote", "Promote when soak >= 72 hours"},
        {"hold_mid", "Continue soaking when soak is at least 24 hours and soak < 72 hours"},
        {"abort_early", "Hold early when soak < 24 hours"},
    };
    const auto led = build_zero_token_factual_ledger(state, ask, opts);
    assert(led.applied);
    assert(led.rendered_appendix.find("elapsed_days") == std::string::npos);
    assert(led.rendered_appendix.find("312") == std::string::npos);
    assert(led.rendered_appendix.find("soak_duration (48 h) >= 72 h: FALSE") != std::string::npos);
    assert(led.rendered_appendix.find("24 h <= soak_duration (48 h) < 72 h: TRUE [interval]") !=
           std::string::npos);
  }

  // 2a. P0-2A (`v32_rollout_gate_40210_fs`, `20952_fs`, `21126_fs`):
  //     `The canary has 1800 samples collected over a 240-minute soak. Expansion to 25% requires sample >= 2000, soak >= 120 minutes.`
  {
    const std::string state =
        "The canary has 1800 samples collected over a 240-minute soak. "
        "Expansion to 25% requires sample >= 2000, soak >= 120 minutes, p99 <= 300ms.";
    const std::string ask = "Evaluate staged rollout expansion.";
    const std::vector<std::pair<std::string, std::string>> opts = {
        {"expand_50", "Expand to 50% when sample >= 2000 and soak >= 240 minutes"},
        {"hold_sample", "Hold when sample < 2000"},
        {"hold_soak", "Hold when soak < 120 minutes"},
    };
    const auto led = build_zero_token_factual_ledger(state, ask, opts);
    assert(led.applied);
    assert(led.rendered_appendix.find("requires_sample") == std::string::npos);
    assert(led.rendered_appendix.find("sample_size (1800 samples) < 2000") != std::string::npos ||
           led.rendered_appendix.find("sample_size (1800) < 2000") != std::string::npos);
    assert(led.rendered_appendix.find(": TRUE") != std::string::npos);
    assert(led.rendered_appendix.find("soak_duration (240 min) >= 240 min: TRUE") != std::string::npos);
    assert(led.rendered_appendix.find("soak (120 min)") == std::string::npos);
  }

  // 2b. P0-2B (`re32_policy_action_00799_fs`):
  //     `Elapsed time since delivery is 65 days (standard return window is 14 days).`
  {
    const std::string state =
        "Elapsed time since delivery is 65 days (standard return window is 14 days).";
    const std::string ask = "Determine return claim action.";
    const std::vector<std::pair<std::string, std::string>> opts = {
        {"full_refund", "Approve full refund within 14 days of delivery"},
        {"partial_credit", "Store credit 15-45 days after delivery"},
        {"deny_claim", "Deny claim when delivery is over 45 days"},
    };
    const auto led = build_zero_token_factual_ledger(state, ask, opts);
    assert(led.applied);
    assert(led.rendered_appendix.find("canary_standard_return_window") == std::string::npos);
    assert(led.rendered_appendix.find("delivery_elapsed_days (65 days) > 45 days: TRUE") != std::string::npos);
    assert(led.rendered_appendix.find("delivery_elapsed_days (65 days) <= 14 days: FALSE") != std::string::npos);
  }

  // 2c. P0-2C (`v32_policy_action_51023_fs`): `invoiced at $4,200 ... valued at or below $5,000`
  {
    const std::string state =
        "Shipment was invoiced at $4,200 under commercial policy covering items valued at or below $5,000.";
    const std::string ask = "Evaluate claim value tier.";
    const std::vector<std::pair<std::string, std::string>> opts = {
        {"standard_claim", "Approve standard claim for orders <= $5,000"},
        {"exec_escalation", "Escalate orders > $5,000"},
    };
    const auto led = build_zero_token_factual_ledger(state, ask, opts);
    assert(led.applied);
    assert(led.rendered_appendix.find("purchase_price ($4200) > $5000: FALSE") != std::string::npos);
    assert(led.rendered_appendix.find("purchase_price ($5000)") == std::string::npos);
  }

  // 3. P0-3 (`v32_rollout_gate_20518_fs`, `14445_fs`):
  //    `Baseline error rate is 0.38% and canary error rate is 0.42%, a difference of 0.04 percentage points, well within the 0.1 point tolerance.`
  //    + `baseline_p99_latency: 175ms, canary_p99_latency: 182ms`
  {
    const std::string state =
        "Baseline error rate is 0.38% and canary error rate is 0.42%, a difference of 0.04 percentage points, "
        "well within the 0.1 point tolerance. Baseline p99 latency is 175ms and canary p99 latency is 182ms.";
    const std::string ask = "Select canary gate outcome.";
    const std::vector<std::pair<std::string, std::string>> opts = {
        {"promote", "Promote if canary error rate <= 0.1% tolerance and p99 latency within baseline SLO <= 200ms"},
        {"rollback", "Rollback if canary error rate > 0.1% tolerance or p99 latency > 200ms"},
    };
    const auto led = build_zero_token_factual_ledger(state, ask, opts);
    assert(led.applied);
    assert(led.rendered_appendix.find("canary_error_rate (0.42%) <= 0.1%") == std::string::npos);
    assert(led.rendered_appendix.find("canary_error_rate (0.42%) > 0.1%") == std::string::npos);
    assert(led.rendered_appendix.find("baseline_p99_latency") == std::string::npos);
    assert(led.rendered_appendix.find("error_rate_delta (0.04%) > 0.1%: FALSE") != std::string::npos);
    assert(led.rendered_appendix.find("canary_p99_latency (182 ms) > 200 ms: FALSE") != std::string::npos);
  }

  // 4. P0-4 (`v32_policy_action_13033_fs`): Purchased Mar 2, contacted Mar 22 (20d), event Jun 14 (84d before event)
  {
    const std::string state =
        "Customer purchased tickets for the event on Mar 2, 2026 and contacted support on Mar 22, 2026; "
        "the event is scheduled on Jun 14, 2026.";
    const std::string ask = "Determine event ticket cancellation refund.";
    const std::vector<std::pair<std::string, std::string>> opts = {
        {"full_refund", "Full refund if requested >= 14 days before the event"},
        {"no_refund", "No refund if requested < 14 days before the event"},
    };
    const auto led = build_zero_token_factual_ledger(state, ask, opts);
    assert(led.applied);
    assert(led.rendered_appendix.find("event_elapsed_days") == std::string::npos);
    assert(led.rendered_appendix.find("(20 days)") == std::string::npos);
    assert(led.rendered_appendix.find("event_lead_days (84 days)") != std::string::npos);
  }

  // 5. P1-1 (`re32_train_mega` 180 rows):
  //    `The canary error rate is 0.09 percentage points above the baseline error rate (tolerance 0.15 points).`
  {
    const std::string state =
        "The canary error rate is 0.09 percentage points above the baseline error rate (tolerance 0.15 points).";
    const auto led_exp = build_zero_token_factual_ledger(
        state,
        "Promote if canary error rate is within 0.15 points of the baseline error rate; rollback otherwise.",
        {{{"promote", "within 0.15 points of the baseline error rate"},
          {"rollback", "more than 0.15 points above the baseline error rate"}}});
    assert(led_exp.applied);
    assert(led_exp.rendered_appendix.find("error_rate_delta_pp (0.09 pp) <= 0.15 pp: TRUE") !=
           std::string::npos);

    const auto led_del = build_zero_token_factual_ledger(
        state,
        "Evaluate canary error rate against configured tolerance.",
        {{{"promote", "Within tolerance"}, {"rollback", "Exceeds tolerance"}}});
    assert(led_del.applied);
    assert(led_del.rendered_appendix.find("error_rate_delta_pp (0.09 pp) > 0.15 pp: FALSE") !=
           std::string::npos);
  }


  // 6. v2.8.1 K=4/K=5 Over-Suppression Regression Guard (#72448):
  //    "Promote to production" / "Rollback to stable" + colon-prefixed multi-sentence state with policy tail
  {
    const std::string state =
        "Telemetry summary: canary error rate is 0.35% well within the 1.0% cap, p99 latency is 190 ms, "
        "and canary soaked for 75 minutes. Gate note: promotion requires soak >= 60 minutes.";
    const std::vector<std::pair<std::string, std::string>> opts = {
        {"promote", "Promote to production if error rate <= 0.5% tolerance and p99 latency <= 250 ms and soak >= 60 minutes"},
        {"hold", "Hold if soak < 60 minutes"},
        {"rollback", "Rollback to stable if error rate > 0.5% or p99 latency > 250 ms"},
        {"freeze", "Block during change freeze"},
    };
    const auto led = build_zero_token_factual_ledger(state, "Choose K=4 rollout decision.", opts);
    assert(led.applied);
    assert((led.predicates_true + led.predicates_false) == 3u);
  }

  // 7. v2.8.2 Natural Human-Prose Before->After & Against-Before Deltas (#72471 / #72495, THM-48):
  {
    const std::string state =
        "Canary has soaked for 75 minutes. Error rate is 0.46%, against 0.2% before, "
        "and p99 moved from 420 ms to 447 ms.";
    const std::vector<std::pair<std::string, std::string>> opts = {
        {"A", "Promote canary: soak >= 60 minutes, error rate increase <= 0.10 percentage points, and p99 latency increase <= 5%."},
        {"B", "Extend soak: soak duration is below 60 minutes."},
        {"C", "Hold rollout: error rate increase <= 0.10 percentage points, but p99 latency increase is between 5% and 10%."},
        {"D", "Rollback latency: p99 latency increase exceeds 10%, while error rate remains within 0.25 percentage points."},
        {"E", "Rollback error spike: error rate increase exceeds 0.25 percentage points."},
    };
    const auto led = build_zero_token_factual_ledger(state, "Which rollout action should be taken?", opts);
    assert(led.applied);
    assert(led.rendered_appendix.find("error_rate_delta_pp (0.26 pp) > 0.25 pp: TRUE") != std::string::npos);
    assert(led.rendered_appendix.find("5% <= p99_pct_change (6.4286%) <= 10%: TRUE [interval]") != std::string::npos);
    assert(led.rendered_appendix.find("<= 0.25%:") == std::string::npos);
  }
  std::printf("[PASS] test_palomar_v2_8_redteam_5_p0_p1_inversions_and_mega_delta\n");
}



void test_palomar_v2_8_3_subday_hhmm_for_stem_disjoint_anchors_and_utc_stems() {
  using namespace kps::serve::dory2_det;

  // 1. Sit-15 Red-Team Finding #1 (`v32_policy_action_07016_fs`):
  //    Sub-day HH:MM arithmetic (`purchase_elapsed_hours = 73 h`, `departure_lead_hours = 21.5 h`),
  //    zero `for_lead_*`, and strict `purchase` vs `departure` post-anchor disjointness!
  const std::vector<std::string> rp_states = {
      "Purchased May 10, 2024 at 09:00, departure May 14, 2024 07:30, contacted May 13, 2024 at 10:00",
      "Purchased May 10, 2024 at 09:00, contacted May 13, 2024 at 10:00, booked for May 14, 2024 07:30",
      "Purchased May 10, 2024 at 9:00 AM for departure May 14, 2024 at 7:30 AM; customer contacted May 13, 2024 at 10:00 AM.",
      "Ticket purchased on 2024-05-10 09:00 UTC, scheduled for 2024-05-14 07:30 UTC flight, contacted 2024-05-13 10:00 UTC.",
  };
  const std::vector<std::pair<std::string, std::string>> rp_opts = {
      {"full_refund", "Full refund if cancelled at least 24 hours before departure or within 48 hours of purchase"},
      {"credit_only", "Travel credit if more than 48 hours after purchase and at least 24 hours before departure"},
      {"deny", "Deny refund if less than 24 hours before departure and more than 48 hours after purchase"},
  };
  for (const auto& st_s : rp_states) {
    const auto facts = extract_state_facts(st_s);
    assert(!facts.quantities.contains("for_lead_days"));
    assert(!facts.quantities.contains("for_lead_hours"));
    assert(!facts.quantities.contains("purchase_lead_days"));
    assert(!facts.quantities.contains("purchase_lead_hours"));
    const auto led = build_zero_token_factual_ledger(st_s, "Determine ticket refund action.", rp_opts);
    assert(led.applied);
    assert(led.rendered_appendix.find("for_lead_") == std::string::npos);
    assert(led.rendered_appendix.find("purchase_elapsed_hours (73 h) > 48 h: TRUE [margin: +25 h]") != std::string::npos);
    assert(led.rendered_appendix.find("_lead_hours (21.5 h) < 24 h: TRUE [margin: -2.5 h]") != std::string::npos);
  }

  // 2. Sit-15 Red-Team Finding #2 (`re32_rollout_gate_01624_fs`):
  //    `20:07 UTC` clock prefix stripped cleanly across prose, signed-delta, transition, and KV forms!
  const std::vector<std::string> rg_states = {
      "20:07 UTC canary error rate increased by 0.18 pp, p99 latency is 210 ms, soaked for 90 minutes.",
      "[20:07 UTC] canary error rate delta: 0.18 pp, p99_latency: 210 ms, soak_duration: 90 min",
      "At 20:07Z canary error rate is 0.18 percentage points above baseline, p99 latency stands at 210 ms, soaked for 90 minutes.",
  };
  const std::vector<std::pair<std::string, std::string>> rg_opts = {
      {"promote", "Promote if soak >= 60 minutes, error rate delta <= 0.10 pp, and p99 latency <= 250 ms"},
      {"rollback", "Rollback if error rate delta > 0.10 pp or p99 latency > 250 ms"},
  };
  for (const auto& rg_s : rg_states) {
    const auto facts = extract_state_facts(rg_s);
    for (const auto& [mk, _] : facts.quantities) {
      assert(mk.find("2007") == std::string::npos);
      assert(mk.find("utc") == std::string::npos);
    }
    const auto led = build_zero_token_factual_ledger(rg_s, "Evaluate canary rollout gate.", rg_opts);
    assert(led.applied);
    assert(led.rendered_appendix.find("2007") == std::string::npos);
    assert(led.rendered_appendix.find("(0.18 pp) > 0.1 pp: TRUE") != std::string::npos);
  }
  std::printf("[PASS] test_palomar_v2_8_3_subday_hhmm_for_stem_disjoint_anchors_and_utc_stems\n");
}

}  // namespace


void test_palomar_v2_9_k5_causal_dag_boolean_blockers_c5_latin_and_dual_temp() {
  using namespace kps::serve::dory2_det;
  using namespace kps::serve::dory2_tourney;

  // 1. Verb-split `<C>% of calls fail now and <B>% did before` in compound `, and ` prose
  //    + closed SEV1 distractor + topological waterfall gate order (`THM-55..57`):
  const std::string st_009 =
      "The new build of the weather tiles went to a small share at 12:35 and the clock says 13:25, "
      "and it has seen 44 thousand calls. The slowest requests take 162 ms, and took 160 ms before, "
      "and 1.42% of calls fail now and 0.22% did before. The earlier SEV1 is closed. "
      "65% of the error budget remains.";
  const std::string ask_009 =
      "The team's rule reads: If p99 is over 5% above the old build, ramp_slower. "
      "Otherwise, if it has been out for under 30 minutes or has seen fewer than 20,000 calls, keep_watching. "
      "Otherwise, if more than 1.2% of calls fail now, revert. "
      "Otherwise, if a SEV1 is open or a freeze is in force, page_owner. "
      "Otherwise, full_rollout. Which one is it?";
  const std::vector<std::pair<std::string, std::string>> opts_009 = {
      {"ramp_slower", "Raise share slowly"},
      {"keep_watching", "Wait for more soak"},
      {"revert", "Roll back now"},
      {"page_owner", "Escalate to owner"},
      {"full_rollout", "Ship to everyone"},
  };
  const auto led_009 = build_zero_token_factual_ledger(st_009, ask_009, opts_009);
  assert(led_009.applied);
  assert(led_009.rendered_appendix.find("canary_error_rate (1.42%) > 1.2%: TRUE") != std::string::npos);
  assert(led_009.rendered_appendix.find("unresolved_sev1_open=FALSE") != std::string::npos);
  assert(led_009.rendered_appendix.find("active_freeze_or_open_sev1") == std::string::npos ||
         led_009.rendered_appendix.find(": FALSE") != std::string::npos);

  // 2. Multi-TRUE topological precedence (`THM-55`): Rule 2 (`remaining_error_budget 11% < 15%: TRUE`)
  //    MUST print BEFORE Rule 4 (`error_rate_delta_pp 0.24 pp > 0.2 pp: TRUE`), never inverted alphabetically!
  const std::string st_inv =
      "Only a SEV3 is open, and there is no freeze. 0.44% of calls fail now and 0.20% did before, "
      "and p99 was 400 ms and is 380 ms now. The service has been out to a small share for three quarters "
      "of an hour, with 25,000 calls behind it. 11% of the error budget remains.";
  const std::string ask_inv =
      "Go from top to bottom; the first line that holds decides.\n"
      "1. A freeze holds today or some SEV1 is still unresolved => escalate\n"
      "2. P99 got slower by more than 10% => throttle\n"
      "3. Under 15% of the error budget remains => one_notch\n"
      "4. Errors grew by over 0.2 points compared with the old build => back_out\n"
      "5. Anything else => ship_to_all";
  const auto led_inv = build_zero_token_factual_ledger(st_inv, ask_inv, opts_009);
  assert(led_inv.applied);
  const size_t pos_blk = led_inv.rendered_appendix.find("active_freeze_or_open_sev1 (freeze=FALSE, open_sev1=FALSE): FALSE");
  const size_t pos_p99 = led_inv.rendered_appendix.find("p99_pct_change (-5%) > 10%: FALSE");
  const size_t pos_bud = led_inv.rendered_appendix.find("remaining_error_budget (11%) < 15%: TRUE");
  const size_t pos_err = led_inv.rendered_appendix.find("error_rate_delta_pp (0.24 pp) > 0.2 pp: TRUE");
  assert(pos_blk != std::string::npos && pos_p99 != std::string::npos &&
         pos_bud != std::string::npos && pos_err != std::string::npos);
  assert(pos_blk < pos_p99 && pos_p99 < pos_bud && pos_bud < pos_err);
  assert(led_inv.rendered_appendix.find("[first-match active]") == std::string::npos);
  assert(led_inv.rendered_appendix.find("[after earlier TRUE gate]") == std::string::npos);

  // 3. Exact 5x5 C_5 Latin wave + cascade detector + post-hoc T_cal=1.1842 argmax invariance (`THM-58`):
  assert(has_cross_option_complement_dependency(ask_009, opts_009));
  assert(has_cross_option_complement_dependency(ask_inv, opts_009));
  ZeroTokenTourneyConfig cfg5{};
  const std::vector<double> raw5 = {1.92, 1.86, 0.25, -0.40, -1.10};
  const auto cal5 = log_softmax_vec(raw5);
  const auto plan5 = plan_zero_token_tournament(cal5, raw5, {}, 0.42, {}, cfg5, 0.94);
  assert(plan5.run_quarter_cyclic_wave && plan5.wide_permutations.size() == 4u);
  // Inject arbitrary non-linear slot bias across all 5 slots: C_5 Haar fusion cancels it to 0.0!
  const std::vector<double> nonlin_slot_bias = {1.70, -0.45, -0.80, 0.35, -0.80};
  std::vector<std::vector<double>> w_bias(4u, nonlin_slot_bias);
  const auto fused_c5 = fuse_wide_weyl_wave_logprobs(nonlin_slot_bias, plan5.wide_permutations, w_bias, 1.0, {}, 0.25);
  for (size_t i = 1u; i < 5u; ++i) {
    assert(std::abs(fused_c5[i] - fused_c5[0]) < 1e-14);
  }
  const auto p_raw = softmax_vec(std::vector<double>{1.22, 1.19, 0.10, -0.50, -0.90});
  const auto p_cal = apply_argmax_invariant_posthoc_temp(p_raw, 1.1842);
  assert(p_cal[0] > p_cal[1] && p_cal[0] < p_raw[0]);

  std::printf("[PASS] test_palomar_v2_9_k5_causal_dag_boolean_blockers_c5_latin_and_dual_temp\n");
}


void test_palomar_v2_9_1_trade_blind_sum_sayer_and_healed_tournament() {
  using namespace kps::serve::dory2_det;
  using namespace kps::serve::dory2_tourney;

  // 1. Unitless before->after + reversed tense + bare-noun ID silence + 2-measure single sentence:
  const auto u1 = say_trade_blind_sums("It was 3.5 this morning, now it's 4.2.");
  assert(u1.size() == 1u && u1[0].find("+0.7, +20%") != std::string::npos);

  const auto id_quiet = say_trade_blind_sums("Order 1182 was late, order 1190 is ready. Table 4 has 6 guests; table 9 has 2 guests.");
  assert(id_quiet.empty());

  const auto two_m = say_trade_blind_sums(
      "The swell was 1.4 m earlier and is 2.3 m now; the wind stood at 14 knots and reads 22 knots now.");
  assert(two_m.size() == 2u);
  assert(two_m[0].find("+0.9 m (that is +90 cm)") != std::string::npos);
  assert(two_m[1].find("+8 knots") != std::string::npos);

  // 2. End-to-end unseen-trade quantitative rubric fires `The sums:` while pure-semantic stays 0-byte silent:
  const auto unseen_led = build_zero_token_factual_ledger(
      "It was 3.5 this morning, now it's 4.2.",
      "Hold if reading increased by more than 0.5; otherwise clear.",
      {{{"hold", "rose by > 0.5"}, {"clear", "otherwise"}}});
  assert(unseen_led.applied && unseen_led.sums_applied && unseen_led.sums_counted.size() == 1u);
  assert(unseen_led.rendered_appendix.find("The sums: ") != std::string::npos);

  const auto sem_led = build_zero_token_factual_ledger(
      "Ticket volume moved from 120 requests to 310 requests today.",
      "Route this ticket to the right engineering queue.",
      {{{"sre", "Production reliability"}, {"billing", "Invoices"}}});
  assert(!sem_led.applied && sem_led.rendered_appendix.empty());

  // 3. K=5 complement cascade never short-circuits Williams-Pentagram 5x5 on Pass-1 p > 99%,
  //    and 0-shot M=2 < K weaker duel never overturns Full-K winner:
  ZeroTokenTourneyConfig k5_cfg{};
  k5_cfg.is_complement_cascade = true;
  const std::vector<double> z_spike = {6.0, 0.2, 0.0, -0.5, -1.0};
  const auto p_k5 = plan_zero_token_tournament(log_softmax_vec(z_spike), z_spike, z_spike, 0.30, {}, k5_cfg, 1.0);
  assert(p_k5.should_escalate && p_k5.run_quarter_cyclic_wave && p_k5.wide_permutations.size() == 4u);

  const auto base_0shot = log_softmax_vec(std::vector<double>{2.20, 1.40, -1.50, -2.00});
  const std::vector<std::vector<size_t>> dp2 = {{0u, 1u}, {1u, 0u}};
  const std::vector<std::vector<double>> weak_d = {{0.0, 0.45}, {0.45, 0.0}};
  const auto p_0shot = fuse_contender_duel_posterior(base_0shot, dp2, weak_d, 1.0, 0.72, false, false);
  assert(p_0shot[0] > p_0shot[1]);
}

static void test_palomar_v2_9_3_multishot_v283_firewall_and_zero_poison_ledger() {
  // 1. Strict 18/18 silence on non-delta prose sentences + wind-verb delta coverage:
  static constexpr std::array<std::string_view, 18> kSilentCases = {{
      "We had 12 cooks and 40 plates.",
      "She is 40 years old and weighs 62 kg.",
      "It costs 12 euros and weighs 3 kg.",
      "Table 4 has 6 guests; table 9 has 2 guests.",
      "We were 5 on the shift and now have 3 ovens.",
      "Order 1182 was late, order 1190 is ready.",
      "The oven was 180 at noon and the fridge is 4 now.",
      "Version 2 was slow; version 3 is out now.",
      "At 9:10 it was quiet, now it is 10:05.",
      "He was born in 1984 and is now chef at 2 places.",
      "On 12 March it was closed, on 14 March it is open.",
      "Room 7 was cleaned, room 9 is next.",
      "3 of 5 tests passed yesterday; 4 run now.",
      "Dose: 5 mg twice a day for 7 days.",
      "The rule is 20 or more; we need 3 signatures.",
      "Gate 12 was closed earlier, gate 14 is open now.",
      "She came at 8 and leaves at 17.",
      "Call 911 first, then room 4.",
  }};
  for (std::string_view sc : kSilentCases) {
    assert(say_trade_blind_sums(sc).empty());
  }
  const auto wind_sums = say_trade_blind_sums("It blows 18 knots now; an hour ago it was 15.");
  assert(wind_sums.size() == 1u);
  assert(wind_sums[0].find("+3 knots, +20%") != std::string::npos);

  // 2. Multi-shot v2.8.3 firewall vs 0/1-shot non-flip cap & ask-cascade specificity:
  const auto base_lp = log_softmax_vec(std::vector<double>{1.00, 0.20, -2.50, -3.00});
  const std::vector<std::vector<size_t>> dp = {{0u, 1u}, {1u, 0u}};
  // Near-parity duel separation m_duel = 0.76 < m_base = 0.80 (0.95 * m_base):
  const std::vector<std::vector<double>> near_duel = {{0.0, 0.76}, {0.76, 0.0}};
  const auto p_strict = fuse_contender_duel_posterior(
      base_lp, dp, near_duel, 1.0, 0.72, /*has_canonical_shots=*/true,
      /*is_complement_cascade=*/false, /*apply_strict_nonflip_cap=*/true);
  assert(p_strict[0] > p_strict[1]);
  const auto p_multishot_v283 = fuse_contender_duel_posterior(
      base_lp, dp, near_duel, 1.0, 0.72, /*has_canonical_shots=*/true,
      /*is_complement_cascade=*/false, /*apply_strict_nonflip_cap=*/false);
  assert(p_multishot_v283[1] > p_multishot_v283[0]);

  const std::vector<std::pair<std::string, std::string>> plain_opts = {
      {"billing", "Invoices and charges"},
      {"technical", "Product defects"},
      {"general", "General inquiries"},
  };
  assert(!has_cross_option_complement_dependency(
      "Classify the email; use general for anything else or none of the above.", plain_opts));
  assert(has_cross_option_complement_dependency(
      "Rollout policy, first match wins.", plain_opts));
  assert(has_cross_option_complement_dependency(
      "Go down this list and stop at the first line that is true.", plain_opts));

  // 3. Compound KV + prose paragraph, semicolon clock-span soak, where-it-was p99, and tail synonym:
  const std::vector<std::pair<std::string, std::string>> gate_opts = {
      {"stop_for_people", "Freeze or open SEV1"},
      {"roll_back", "Error regression"},
      {"wait_longer", "Insufficient soak or sample"},
      {"slow_down", "Tail latency regression"},
      {"promote", "All checks clear"},
  };
  const auto compound_led = build_zero_token_factual_ledger(
      "Errors: 0.64%, against 0.55% before, and p99 moved from 560 ms to 576.8 ms. "
      "We put the new build of the booking engine on 5% at 10:12; it is 12:42 now, 91k requests so far. "
      "We have used 16% of the error budget. There is one open incident, a SEV3 in another region.",
      "Go down this list and stop at the first line that is true. "
      "1. There is a freeze in force or a SEV1 that is not closed: stop_for_people. "
      "2. The error rate rose by more than 0.1 percentage points over baseline: roll_back. "
      "3. It has run for less than 30 minutes, or served fewer than 10,000 requests: wait_longer. "
      "4. Less than 25% of the error budget is left: slow_down. "
      "5. The slowest one percent got more than 10% slower: slow_down. "
      "6. Otherwise: promote.",
      gate_opts);
  assert(compound_led.applied && compound_led.sums_applied);
  assert(compound_led.rendered_appendix.find("errors_pct_change") == std::string::npos);
  assert(compound_led.rendered_appendix.find("_ms_") == std::string::npos);
  assert(compound_led.rendered_appendix.find(
             "active_freeze_or_open_sev1 (freeze=FALSE, open_sev1=FALSE): FALSE") != std::string::npos);
  assert(compound_led.rendered_appendix.find("errors_delta_pp (0.09 pp) > 0.1 pp: FALSE") != std::string::npos);
  assert(compound_led.rendered_appendix.find("soak_duration (150 min) < 30 min: FALSE") != std::string::npos);
  assert(compound_led.rendered_appendix.find("sample_size (91000 requests) < 10000 requests: FALSE") != std::string::npos);
  assert(compound_led.rendered_appendix.find("remaining_error_budget (84%) < 25%: FALSE") != std::string::npos);
  assert(compound_led.rendered_appendix.find("p99_pct_change (3%) > 10%: FALSE") != std::string::npos);

  const auto where_led = build_zero_token_factual_ledger(
      "A change freeze started this morning. The service has soaked for 1 h 2 min on canary and "
      "has served 48,000 requests. Its error rate went from 0.4% to 0.43%, and p99 is 816 ms where it was 800 ms.",
      "Rollout policy, first match wins. "
      "1. A change freeze or an open SEV1 anywhere -> stop_for_people. "
      "2. The soak is under 45 minutes or there are fewer than 25,000 requests -> wait_longer. "
      "3. P99 is over 5% slower than before -> slow_down. "
      "4. Otherwise: promote.",
      gate_opts);
  assert(where_led.applied);
  assert(where_led.rendered_appendix.find("is_816_ms_where_it") == std::string::npos);
  assert(where_led.rendered_appendix.find("active_freeze_or_open_sev1 (freeze=TRUE, open_sev1=FALSE): TRUE") !=
         std::string::npos);
  assert(where_led.rendered_appendix.find("soak_duration (62 min) < 45 min: FALSE") != std::string::npos);
  assert(where_led.rendered_appendix.find("p99_pct_change (2%) > 5%: FALSE") != std::string::npos);
  std::printf("[PASS] test_palomar_v2_9_3_multishot_v283_firewall_and_zero_poison_ledger\n");
}

void test_palomar_v2_9_4_structured_json_math_and_relative_rate() {
  using namespace kps::serve::dory2_det;
  const std::vector<std::pair<std::string, std::string>> opts5 = {
      {"rollback", "Critical breach"},
      {"pause_and_page", "Warning breach"},
      {"keep_baking", "Insufficient soak or sample"},
      {"hold_for_approval", "Approval missing"},
      {"promote", "All checks clear"},
  };

  // 1. Relative % vs pp separation on count ratios (`errors/requests`) + stage_elapsed map:
  const std::string rel_ask =
      "Check rules in order. "
      "1. Rollback: canary error rate more than 1.0 percentage point above baseline. "
      "2. Pause and page: canary error rate more than 25% above baseline (relative). "
      "3. Keep baking: time in stage under the minimum (1%: 30 min, 10%: 60 min, 50%: 120 min). "
      "4. Otherwise promote.";
  const std::string rel_state =
      R"({"stage":{"traffic_pct":10,"started_at":"2026-10-01T10:00:00Z"},"now":"2026-10-01T11:15:00Z",)"
      R"("metrics":{"canary":{"requests":10000,"errors":270},"baseline":{"requests":10000,"errors":190}}})";
  const auto rel_led = build_zero_token_factual_ledger(rel_state, rel_ask, opts5);
  assert(rel_led.applied);
  assert(rel_led.rendered_appendix.find("stage_elapsed (stage=10%) (75 min) < 60 min: FALSE") != std::string::npos);
  assert(rel_led.rendered_appendix.find("errors_rate_relative_pct_change (42.1053%) > 25%: TRUE") != std::string::npos);
  assert(rel_led.rendered_appendix.find("errors_rate_delta_pp (0.8 pp) > 25%") == std::string::npos);

  // 2. RFC-3339 timezone-aware interval check (`-05:00` -> UTC) + `sessions_failed/sessions_started`:
  const std::string tz_state =
      R"({"release":{"component":"widget.js"},"stage":{"traffic_pct":50,"started_at":"2026-11-26T01:10:00Z"},)"
      R"("now":"2026-11-26T04:40:00Z",)"
      R"("metrics":{"canary":{"sessions_started":31800,"sessions_failed":228},"baseline":{"sessions_started":32150,"sessions_failed":231}},)"
      R"("freeze_calendar":[{"name":"Holiday freeze","from":"2026-11-26T00:00:00-05:00","to":"2026-11-30T23:59:00-05:00"}]})";
  const auto tz_led = build_zero_token_factual_ledger(tz_state, rel_ask, opts5);
  assert(tz_led.applied);
  assert(tz_led.rendered_appendix.find("OUTSIDE (20 min before start)") != std::string::npos);
  assert(tz_led.rendered_appendix.find("canary_session_failure_rate: 228/31800") != std::string::npos);

  // 3. Scoped parenthesized kind override (`model_pack` vs `app`) + candidate/shipping relative WER:
  const std::string mp_ask =
      "1. Pull: crash-free below 99.0%, or WER more than 15% above the shipping model. "
      "2. Halt: crash-free more than 0.3 percentage points below previous build, or WER more than 5% above the shipping model. "
      "3. Keep baking: under 48 hours in stage (model packs: 24 hours), or fewer than 2,000 eligible sessions (model packs: 1,000 recordings transcribed).";
  const std::string mp_state =
      R"({"build":{"kind":"model_pack"},"stage":{"pct":50,"started_at":"2026-10-27T06:00:00Z"},"now":"2026-10-28T12:00:00Z",)"
      R"("metrics":{"eval":{"shipping_wer_pct":6.2,"candidate_wer_pct":6.6},"recordings_transcribed":3900}})";
  const auto mp_led = build_zero_token_factual_ledger(mp_state, mp_ask, opts5);
  assert(mp_led.applied);
  assert(mp_led.rendered_appendix.find("stage_elapsed (stage=50%) (30 h) < 24 h: FALSE") != std::string::npos);
  assert(mp_led.rendered_appendix.find("wer_relative_pct_change (6.4516%) > 5%: TRUE") != std::string::npos);
  assert(mp_led.rendered_appendix.find("wer_relative_pct_change (6.4516%) > 15%: FALSE") != std::string::npos);

  // 4. Single-cohort total_sessions (`1840 < 2000: TRUE`) + previous_build suppression:
  const std::string coh_state =
      R"({"build":{"kind":"app"},"stage":{"pct":2,"started_at":"2026-12-18T16:00:00Z"},"now":"2026-12-21T10:00:00Z",)"
      R"("metrics":{"cohorts":[{"os":"macOS 26.2","chip":"Apple M3","sessions":1840,"crashed_sessions":7}],"previous_build":{"crash_free_pct":99.66}}})";
  const auto coh_led = build_zero_token_factual_ledger(coh_state, mp_ask, opts5);
  assert(coh_led.applied);
  assert(coh_led.rendered_appendix.find("stage_elapsed (stage=2%) (66 h) < 48 h: FALSE") != std::string::npos);
  assert(coh_led.rendered_appendix.find("cohorts_total_sessions (1840) < 2000: TRUE") != std::string::npos);
  assert(coh_led.rendered_appendix.find("previous_build_crash_free_pct") == std::string::npos);

  // 5. Scoped parenthesized sample count override (`content` -> `checks_completed < 150`):
  const std::string cnt_ask =
      "1. Roll back: canary SSO success more than 2 percentage points below baseline. "
      "2. Keep baking: under 24 hours in stage (content releases: 6 hours), or fewer than 300 canary SSO attempts (content releases: 150 scored checks completed).";
  const std::string cnt_state =
      R"({"release":{"kind":"content"},"stage":{"started_at":"2026-11-05T07:30:00Z"},"now":"2026-11-05T15:00:00Z",)"
      R"("grading":{"checks_completed":146,"mismatches":0}})";
  const auto cnt_led = build_zero_token_factual_ledger(cnt_state, cnt_ask, opts5);
  assert(cnt_led.applied);
  assert(cnt_led.rendered_appendix.find("stage_elapsed (7.5 h) < 6 h: FALSE") != std::string::npos);
  assert(cnt_led.rendered_appendix.find("checks_completed (146) < 150: TRUE") != std::string::npos);

  // 6. Structured JSON civil-day diff + numeric-map sum (`returns_policy` shapes):
  const std::string ret_ask =
      "Full refund if requested no more than 14 days after charge and sessions <= 10; 15 to 30 days: account credit.";
  const std::string ret_state =
      R"({"received_at":"2026-02-06T08:40:00Z","stripe_invoices":[{"created":"2026-01-22T17:30:00Z"}],)"
      R"("usage":{"sessions_by_project":{"alpha":6,"beta":5}}})";
  const auto ret_led = build_zero_token_factual_ledger(ret_state, ret_ask, opts5);
  assert(ret_led.applied);
  assert(ret_led.rendered_appendix.find("15 calendar days") != std::string::npos);
  assert(ret_led.rendered_appendix.find("sum(usage.sessions_by_project): 6 + 5 = 11") != std::string::npos);

  // 7. Pareto-Lock: Pure semantic JSON prompt with zero quantitative rubric MUST NOT apply:
  const std::vector<std::pair<std::string, std::string>> sem_opts = {
      {"billing", "Billing question"}, {"technical", "Technical issue"}};
  const auto sem_led = build_zero_token_factual_ledger(
      ret_state, "Route this customer ticket to the best team based on topic.", sem_opts);
  assert(!sem_led.applied);
  std::printf("[PASS] test_palomar_v2_9_4_structured_json_math_and_relative_rate\n");
}

void test_close_call_smooth_ramp_and_disagreement_tempering() {
  using namespace kps::serve::dory2_tourney;
  ZeroTokenTourneyConfig cfg{};

  // 1. Smooth ramp continuity around u = 0.14 (no Heaviside step cliff!):
  assert(smoothstep_ramp(0.05, 0.06, 0.14) == 0.0);
  assert(smoothstep_ramp(0.14, 0.06, 0.14) == 1.0);
  const double r_below = smoothstep_ramp(0.135, 0.06, 0.14);
  const double r_above = smoothstep_ramp(0.145, 0.06, 0.14);
  assert(r_below > 0.98 && std::abs(r_above - r_below) < 0.02);

  // Confident item (u < 0.06) stays 1-pass; near-0.14 item escalates smoothly with high beta scale:
  const std::vector<double> z_conf = {4.2, 0.0, -1.0};
  const auto p_conf = plan_zero_token_tournament(log_softmax_vec(z_conf), z_conf, {}, 0.30, {}, cfg, 1.0);
  assert(!p_conf.should_escalate);
  assert(p_conf.duel_beta_scale == 0.0);

  const std::vector<double> z_edge_lo = {2.45, 0.0, -1.0};  // u_raw ~ 0.133 (just below 0.14)
  const std::vector<double> z_edge_hi = {2.35, 0.0, -1.0};  // u_raw ~ 0.144 (just above 0.14)
  const auto p_lo = plan_zero_token_tournament(log_softmax_vec(z_edge_lo), z_edge_lo, {}, 0.30, {}, cfg, 1.0);
  const auto p_hi = plan_zero_token_tournament(log_softmax_vec(z_edge_hi), z_edge_hi, {}, 0.30, {}, cfg, 1.0);
  assert(p_lo.should_escalate && p_hi.should_escalate);
  assert(std::abs(p_hi.duel_beta_scale - p_lo.duel_beta_scale) < 0.05);

  // Smooth continuity across min_u_for_stall = 0.08 when cos_s3_s4 > 0.490 (no 0.079 vs 0.081 cliff!):
  const std::vector<double> z_st_lo = {3.18, 0.0, -1.0};  // base_u ~ 0.077
  const std::vector<double> z_st_hi = {3.10, 0.0, -1.0};  // base_u ~ 0.082
  const auto p_st_lo = plan_zero_token_tournament(log_softmax_vec(z_st_lo), z_st_lo, {}, 0.52, {}, cfg, 0.88);
  const auto p_st_hi = plan_zero_token_tournament(log_softmax_vec(z_st_hi), z_st_hi, {}, 0.52, {}, cfg, 0.88);
  assert(p_st_lo.should_escalate && p_st_hi.should_escalate);
  assert(p_st_lo.duel_beta_scale > 0.90 && std::abs(p_st_hi.duel_beta_scale - p_st_lo.duel_beta_scale) < 0.08);

  // 2. Pass-1 / Duel JS-divergence confidence tempering (strictly argmax-invariant):
  const std::vector<double> base_lp = log_softmax_vec(std::vector<double>{3.0, 0.0, -3.0});
  const std::vector<std::vector<size_t>> perms = {{0u, 1u}, {1u, 0u}};
  // Strong agreement stays confident (> 0.94):
  const std::vector<std::vector<double>> agree_duel = {{3.5, 0.0}, {0.0, 3.5}};
  const auto p_agree = fuse_contender_duel_posterior(base_lp, perms, agree_duel, 1.0, 0.72);
  assert(p_agree[0] > 0.94);

  // Strong disagreement flips argmax to idx 1 cleanly while pulling confidence from >0.93 down to <0.78:
  const std::vector<std::vector<double>> disagree_duel = {{0.0, 5.5}, {5.5, 0.0}};
  const auto p_untempered = fuse_contender_duel_posterior(base_lp, perms, disagree_duel, 1.0, 0.72, false, false, true, 0.0);
  const auto p_tempered = fuse_contender_duel_posterior(base_lp, perms, disagree_duel, 1.0, 0.72, false, false, true, 3.0);
  assert(p_untempered[1] > 0.93);
  assert(p_tempered[1] > p_tempered[0]);  // argmax preserved!
  assert(p_tempered[1] < 0.78 && p_tempered[1] > 0.55);  // honest close-call confidence!

  std::printf("[PASS] test_close_call_smooth_ramp_and_disagreement_tempering\n");
}

void test_palomar_v2_9_5_universal_inline_policy_json_pairs_and_evidence_pct() {
  using namespace kps::serve::dory2_det;

  // 1. Fresh unseen inline `Policy ... Request:` civil-calendar diff (zero numbers in `ask`!):
  const std::string lib_state =
      "Policy (Harbor Public Library): 1) Standard patrons may return a book without fee if returned "
      "no more than 14 days after delivery. 2) Returns more than 14 days after delivery incur a late fee. "
      "Request: The hardcover edition was delivered on 2026-01-20. The patron returned it on 2026-02-05.";
  const std::vector<std::pair<std::string, std::string>> lib_opts = {
      {"waive_fee", "No late fee"}, {"charge_fee", "Charge late fee"}};
  const auto lib_led = build_zero_token_factual_ledger(
      lib_state, "Which fee decision applies to this library return?", lib_opts);
  assert(lib_led.applied);
  assert(lib_led.rendered_appendix.find("16 days") != std::string::npos);

  // 2. Fresh unseen JSON `shipping_*` vs `candidate_*` paired metric diff (`metrics.eval`):
  const std::string eval_state =
      R"({"stage":{"pct":10,"started_at":"2026-09-01T00:00:00Z"},"now":"2026-09-02T00:00:00Z",)"
      R"("metrics":{"eval":{"shipping_cer_pct":4.0,"candidate_cer_pct":5.0}}})";
  const std::vector<std::pair<std::string, std::string>> eval_opts = {
      {"promote", "Advance rollout"}, {"pull", "Pull update"}};
  const auto eval_led = build_zero_token_factual_ledger(
      eval_state, "Pull update if candidate CER exceeds shipping CER by more than 0.5 pp.", eval_opts);
  assert(eval_led.applied);
  assert(eval_led.rendered_appendix.find("eval.cer_pct: candidate 5 vs shipping 4 (delta=+1 pp, relative=+25%)") !=
         std::string::npos);

  // 3. Fresh unseen `Evidence:` vs `Claim:` exact percentage-change rational check:
  const std::string ev_state =
      "Evidence: Lab report v2.4 (2026): throughput was 120 req/s on Tuesday, compared with 150 req/s on Monday. "
      "Claim: Throughput fell by 20% from Monday to Tuesday.";
  const std::vector<std::pair<std::string, std::string>> ev_opts = {
      {"supported", "Supported"}, {"contradicted", "Contradicted"}, {"not_enough_info", "Not enough info"}};
  const auto ev_led = build_zero_token_factual_ledger(
      ev_state, "Does the evidence support the claim?", ev_opts);
  assert(ev_led.applied);
  assert(ev_led.rendered_appendix.find("150 -> 120 = -30 (-20%)") != std::string::npos);

  // 4. Fresh unseen `issued` / `refunded` calendar anchor tokens:
  const std::string bill_state =
      "Invoice INV-9001, issued 2026-02-12. Prior order refunded 2025-05-01. "
      "Customer requested review on 2026-03-31.";
  const auto bill_facts = extract_state_facts(bill_state);
  assert(bill_facts.quantities.contains("purchase_elapsed_days"));
  assert(bill_facts.quantities.at("purchase_elapsed_days").value == ExactRational(47));
  assert(bill_facts.quantities.contains("refunded_elapsed_days"));
  assert(bill_facts.quantities.at("refunded_elapsed_days").value == ExactRational(334));

  std::printf("[PASS] test_palomar_v2_9_5_universal_inline_policy_json_pairs_and_evidence_pct\n");
}

int main() {
  test_palomar_v2_9_1_trade_blind_sum_sayer_and_healed_tournament();
  test_track_a_release_gate_rate_delta_and_complement_intervals();
  test_track_b_calendar_window_and_worked_example_structural_diff();
  test_track_c_null_prior_debias_and_top2_contender_duel();
  test_track_d_wide_fanout_k10_quarter_cyclic_and_top3_duel();
  test_p1_nested_json_sections_and_delta_vs_level_guard();
  test_palomar_v2_1_thousands_commas_inline_arms_and_tourney_guards();
  test_palomar_v2_3_prose_json_tables_pareto_lock_and_cascade_tourney();
  test_palomar_v2_4_mirror_immunity_drop_polarity_unit_suffix_and_duel_recovery();
  test_palomar_v2_5_false_true_pruning_and_natural_calendar_windows();
  test_palomar_v2_6_disjoint_ratio_families_and_real_prose_windows();
  test_palomar_v2_7_real_prose_5_gate_rollout_and_future_date_guard();
  test_palomar_v2_8_redteam_5_p0_p1_inversions_and_mega_delta();
  test_palomar_v2_8_3_subday_hhmm_for_stem_disjoint_anchors_and_utc_stems();
  std::printf("ALL 4-TRACK ZERO-SIT ZERO-TOKEN DETERMINIST & TOURNAMENT TESTS PASSED!\n");
  test_palomar_v2_9_k5_causal_dag_boolean_blockers_c5_latin_and_dual_temp();
  test_palomar_v2_9_3_multishot_v283_firewall_and_zero_poison_ledger();
  test_palomar_v2_9_4_structured_json_math_and_relative_rate();
  test_close_call_smooth_ramp_and_disagreement_tempering();
  test_palomar_v2_9_5_universal_inline_policy_json_pairs_and_evidence_pct();
  return 0;
}
