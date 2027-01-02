// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors

#include "kps/serve/dory2_unknown_trade_graph.hpp"

#include <cassert>
#include <cstdio>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using namespace kps::serve::dory2_unknown_graph;

const std::unordered_set<std::string> kKeys = {
    "hot", "warm", "low", "full", "long", "up", "down", "flat", "open", "fallback"};

void check_bound(std::string_view condition, CmpOp op, __int128 num, __int128 den,
                 bool pct, bool delta, bool rise) {
  const auto bound = parse_numeric_bound(condition);
  assert(bound.has_value());
  assert(bound->op == op);
  assert(bound->thr == ExactRational(num, den));
  assert(bound->is_pct == pct);
  assert(bound->is_delta == delta);
  assert(bound->is_rise == rise);
}

void test_rule_formats() {
  const std::string table =
      "| condition | key |\n"
      "| --- | --- |\n"
      "| hotter than 28 C | hot |\n"
      "| under 15% full | low |\n"
      "| otherwise | fallback |\n";
  const auto parsed_table = parse_ordered_rules(table, kKeys);
  assert(!parsed_table.empty());
  assert(parsed_table.rules.size() == 2u);
  assert(parsed_table.rules[0].first == "hotter than 28 C");
  assert(parsed_table.rules[0].second == "hot");
  assert(parsed_table.rules[1].second == "low");
  assert(parsed_table.otherwise_key == "fallback");

  const std::string numbered =
      "1. hotter than 28 C -> hot\n"
      "2. under 15% full \xE2\x86\x92 low\n"
      "3. longer than 25 people : long\n"
      "4. otherwise -> fallback\n";
  const auto parsed_numbered = parse_ordered_rules(numbered, kKeys);
  assert(!parsed_numbered.empty());
  assert(parsed_numbered.rules.size() == 3u);
  assert(parsed_numbered.rules[1].second == "low");
  assert(parsed_numbered.rules[2].second == "long");
  assert(parsed_numbered.otherwise_key == "fallback");

  const std::string semicolon =
      "when hotter than 28 C, hot; under 15% full, low; "
      "longer than 25 people, long; nothing above fallback.";
  const auto parsed_semicolon = parse_ordered_rules(semicolon, kKeys);
  assert(!parsed_semicolon.empty());
  assert(parsed_semicolon.rules.size() == 3u);
  assert(parsed_semicolon.rules[0].first == "hotter than 28 C");
  assert(parsed_semicolon.rules[2].second == "long");
  assert(parsed_semicolon.otherwise_key == "fallback");

  const auto none_fallback = parse_ordered_rules(
      "when hotter than 28 C, hot; under 15% full, low; none of these fallback.", kKeys);
  assert(!none_fallback.empty());
  assert(none_fallback.otherwise_key == "fallback");

  // Bulleted lists, "if ...;" semicolon prose, sentence prose, key-first, and criteria fallback.
  const std::string bullets =
      "- hotter than 28 C -> hot\n"
      "- under 15% full: low\n"
      "- otherwise -> fallback\n";
  const auto parsed_bullets = parse_ordered_rules(bullets, kKeys);
  assert(!parsed_bullets.empty() && parsed_bullets.rules.size() == 2u);
  assert(parsed_bullets.otherwise_key == "fallback");

  const auto if_semi = parse_ordered_rules(
      "If hotter than 28 C, hot; if under 15% full, low; otherwise fallback.", kKeys);
  assert(!if_semi.empty() && if_semi.rules.size() == 2u && if_semi.otherwise_key == "fallback");

  const auto prose_sents = parse_ordered_rules(
      "If hotter than 28 C, hot. When under 15% full, low. Otherwise fallback.", kKeys);
  assert(!prose_sents.empty() && prose_sents.rules.size() == 2u &&
         prose_sents.otherwise_key == "fallback");

  const auto key_first = parse_ordered_rules(
      "hot: when hotter than 28 C\nlow: when under 15% full\nfallback: otherwise\n", kKeys);
  assert(!key_first.empty() && key_first.rules.size() == 2u &&
         key_first.otherwise_key == "fallback");

  const Options crit_opts = {
      {"hot", "When hotter than 28 C"},
      {"low", "When under 15% full"},
      {"fallback", "Otherwise"},
  };
  const auto from_crit = parse_ordered_rules_with_options("Which action applies?", crit_opts);
  assert(!from_crit.empty() && from_crit.rules.size() == 2u &&
         from_crit.otherwise_key == "fallback");

  const auto too_few = parse_ordered_rules("1. hotter than 28 C -> hot", kKeys);
  assert(too_few.empty());
  const auto invalid = parse_ordered_rules(
      "1. hotter than 28 C -> unknown\n2. under 15% full -> low", kKeys);
  assert(invalid.empty());
  assert(parse_ordered_rules("This is plain prose. Nothing to parse.", kKeys).empty());
  std::printf("[PASS] rule formats\n");
}

void test_numeric_bounds() {
  check_bound("less than 10% left", CmpOp::Lt, 1, 10, true, false, false);
  check_bound("under 15% full", CmpOp::Lt, 15, 100, true, false, false);
  check_bound("hotter than 28 C", CmpOp::Gt, 28, 1, false, false, false);
  check_bound("longer than 25 people", CmpOp::Gt, 25, 1, false, false, false);
  check_bound("climbed over 5 C", CmpOp::Gt, 5, 1, false, true, true);
  check_bound("warmed by more than 1 C", CmpOp::Gt, 1, 1, false, true, true);
  check_bound("cooled by more than 4 C", CmpOp::Gt, 4, 1, false, true, false);
  check_bound("over 10 points drier", CmpOp::Gt, 10, 1, false, true, false);
  check_bound("rose by more than 25%", CmpOp::Gt, 1, 4, true, true, true);
  check_bound("fell by less than 5 C", CmpOp::Lt, 5, 1, false, true, false);
  assert(!parse_numeric_bound("the door is open").has_value());
  std::printf("[PASS] numeric bounds\n");
}

void test_sentence_extraction_and_order() {
  const auto sentences = split_numeric_sentences(
      "No digits here. It is 1.4 C. Next 2.8 C!\nLast 3 C?");
  assert(sentences.size() == 3u);
  assert(sentences[0] == "It is 1.4 C.");
  assert(sentences[1] == "Next 2.8 C!");
  assert(sentences[2] == "Last 3 C?");

  const auto numbers = extract_sentence_numbers(
      "It is 1.4 C in the fridge, up or down from 2.8 C at opening.");
  assert(numbers.size() == 2u);
  assert(numbers[0] == ExactRational(7, 5));
  assert(numbers[1] == ExactRational(14, 5));
  assert(detect_from_before_order(
      "It is 1.4 C in the fridge, up or down from 2.8 C at opening."));
  assert(detect_from_before_order("It is 1.4 C than 2.8 C."));
  assert(detect_from_before_order("It is 1.4 C, 2.8 C yesterday."));
  assert(!detect_from_before_order("It moved from 2.8 C to 1.4 C."));
  // Regression guard: "79 last evening and stands at 69" has 79 earlier, NOT 69!
  assert(!detect_from_before_order("Soil moisture stood at 79 last evening and stands at 69."));
  std::printf("[PASS] sentence extraction and temporal order\n");
}

void test_qualitative_and_level_decisions() {
  const Options options = {{"hot", "hot"}, {"warm", "warm"}, {"fallback", "fallback"}};
  const std::string qualitative =
      "1. the door is open -> hot\n"
      "2. the door is closed -> warm\n"
      "3. otherwise -> fallback\n";
  size_t calls = 0u;
  const EvalChoiceFn yes_first = [&](std::string_view, std::string_view ask,
                                     const Options& opts) -> Choice {
    ++calls;
    assert(opts.size() == 2u);
    assert(opts[0].first == "yes" && opts[1].first == "no");
    return ask.find("open") != std::string_view::npos ? Choice{"yes", 0.8} : Choice{"no", 0.9};
  };
  const auto first = run_unknown_trade_tree("No numbers.", qualitative, options, yes_first);
  assert(first.first == "hot" && first.second == 0.8);
  assert(calls == 1u);

  const auto fallback = run_unknown_trade_tree("No numbers.", qualitative, options,
      [](std::string_view, std::string_view, const Options&) -> Choice {
        return {"no", 0.95};
      });
  assert(fallback.first == "fallback" && fallback.second == 0.95);

  const std::string levels =
      "1. hotter than 28 C -> hot\n"
      "2. hotter than 40 C -> warm\n"
      "3. otherwise -> fallback\n";
  const auto hot = run_unknown_trade_tree("It is 29 C.", levels, options,
      [](std::string_view, std::string_view, const Options&) -> Choice {
        assert(false && "exact level evaluation must not ask a callback");
        return {"no", 0.0};
      });
  assert(hot.first == "hot" && hot.second == 1.0);
  const auto no_level = run_unknown_trade_tree("It is 27 C.", levels, options,
      [](std::string_view, std::string_view, const Options&) -> Choice {
        return {"no", 0.9};
      });
  assert(no_level.first == "fallback");
  std::printf("[PASS] qualitative and level decisions\n");
}

void test_sentence_binding_and_delta_direction() {
  const Options options = {{"hot", "hot"}, {"warm", "warm"}, {"fallback", "fallback"}};
  const std::string levels =
      "1. hotter than 28 C -> hot\n"
      "2. hotter than 40 C -> warm\n"
      "3. otherwise -> fallback\n";
  const auto bound = run_unknown_trade_tree("It is 27 C. It is 41 C.", levels, options,
      [&](std::string_view, std::string_view ask, const Options& opts) -> Choice {
        assert(opts.size() == 2u);
        assert(opts[0].first == "0" && opts[1].first == "1");
        const size_t index = ask.find("40") != std::string_view::npos ? 1u : 0u;
        return {std::to_string(index), 0.9};
      });
  assert(bound.first == "warm");

  const Options delta_options = {{"up", "up"}, {"down", "down"}, {"flat", "flat"}, {"open", "open"}};
  const std::string deltas =
      "1. climbed over 1 C -> up\n"
      "2. cooled by more than 1 C -> down\n"
      "3. otherwise -> flat\n";
  size_t delta_calls = 0u;
  const auto cooled = run_unknown_trade_tree(
      "It is 1.4 C in the fridge, up or down from 2.8 C at opening.", deltas,
      delta_options, [&](std::string_view, std::string_view, const Options&) -> Choice {
        ++delta_calls;
        return {"no", 0.9};
      });
  assert(cooled.first == "down");
  assert(delta_calls == 0u);  // explicit from-order needs no callback

  const auto warmed = run_unknown_trade_tree(
      "It is 2.8 C in the fridge, up from 1.4 C at opening.", deltas, delta_options,
      [](std::string_view, std::string_view, const Options&) -> Choice {
        return {"no", 0.9};
      });
  assert(warmed.first == "up");

  const std::string cool_only =
      "1. cooled by more than 1 C -> down\n"
      "2. the door is open -> open\n"
      "3. otherwise -> flat\n";
  const auto ambiguous = run_unknown_trade_tree("It moved 2.8 C to 1.4 C.", cool_only,
      delta_options, [](std::string_view, std::string_view, const Options& opts) -> Choice {
        assert(opts.size() == 2u);
        assert(opts[0].first == "first_to_second");
        assert(opts[1].first == "second_to_first");
        return {"first_to_second", 0.9};
      });
  assert(ambiguous.first == "down");
  std::printf("[PASS] sentence binding and delta direction\n");
}

void test_percentage_ratios_and_fallback_cap() {
  const Options options = {{"low", "low"}, {"full", "full"}, {"fallback", "fallback"}};
  const std::string percentages =
      "1. less than 10% left -> low\n"
      "2. under 15% full -> full\n"
      "3. otherwise -> fallback\n";
  size_t ratio_calls = 0u;
  const auto stated = run_unknown_trade_tree("5 out of 100 left.", percentages, options,
      [&](std::string_view, std::string_view, const Options& opts) -> Choice {
        ++ratio_calls;
        assert(opts.size() == 2u);
        assert(opts[0].first == "stated" && opts[1].first == "leftover");
        return {"stated", 0.9};
      });
  assert(stated.first == "low");
  assert(ratio_calls == 1u);

  const auto leftover = run_unknown_trade_tree("95 out of 100 used.", percentages, options,
      [](std::string_view, std::string_view, const Options&) -> Choice {
        return {"leftover", 0.9};
      });
  assert(leftover.first == "low");

  // Regression guard: whole before part ("Of 300 gloves ..., 204 have been used") -> 96/300 = 32%,
  // must NOT invert to (204-300)/204 = -47% < 10%!
  const auto whole_first = run_unknown_trade_tree(
      "Of 300 items in the cupboard this morning, 204 have been used.", percentages, options,
      [](std::string_view, std::string_view, const Options&) -> Choice {
        return {"leftover", 0.9};
      });
  assert(whole_first.first == "fallback");

  // Relative percentage delta: 100 -> 130 is +30% > 25%.
  const Options pct_delta_opts = {{"up", "up"}, {"low", "low"}, {"fallback", "fallback"}};
  const auto pct_delta = run_unknown_trade_tree(
      "Output went from 100 to 130 units.",
      "1. rose by more than 25% -> up\n2. under 10% full -> low\n3. otherwise -> fallback\n",
      pct_delta_opts,
      [](std::string_view, std::string_view, const Options&) -> Choice {
        return {"first_to_second", 0.9};
      });
  assert(pct_delta.first == "up");

  const auto explicit_pct = run_unknown_trade_tree("5% left and 95% used.", percentages, options,
      [](std::string_view, std::string_view, const Options&) -> Choice {
        return {"stated", 0.9};
      });
  assert(explicit_pct.first == "low");

  const auto capped = run_unknown_trade_tree("No numeric fact here.", percentages, options,
      [](std::string_view, std::string_view, const Options&) -> Choice {
        return {"yes", 0.99};
      });
  assert(capped.first == "low");
  assert(capped.second <= 0.70);
  assert(capped.second == 0.70);

  const auto passthrough = run_unknown_trade_tree("state", "plain prose", options,
      [](std::string_view, std::string_view, const Options&) -> Choice {
        return {"yes", 1.0};
      });
  assert(passthrough.first.empty());
  std::printf("[PASS] percentage ratios and fallback cap\n");
}

}  // namespace

int main() {
  test_rule_formats();
  test_numeric_bounds();
  test_sentence_extraction_and_order();
  test_qualitative_and_level_decisions();
  test_sentence_binding_and_delta_direction();
  test_percentage_ratios_and_fallback_cap();
  std::printf("ALL UNKNOWN-TRADE GRAPH TESTS PASSED\n");
  return 0;
}
