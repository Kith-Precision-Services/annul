// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room unit tests for WideNamespaceLruAdmission:
//   1. Concurrent signed same-namespace calls admit onto an idle lane as a cold
//      non-publishing independent sibling while preserving the primary warm owner.
//   2. True full capacity returns Result::full with zero slot mutation.
//   3. Prefix-aware placement protects idle long-prefix conversations against
//      sequential unrelated short calls (even when sharing a common system prompt).
//   4. Failed/cancelled release drops resident bindings; capacity=1 enforces strict solo.

#include "kps/serve/wide/mini_wide_session.hpp"

#include <cassert>
#include <cstdio>
#include <string>

namespace {

using kps::serve::borrowed::WideCachePlacement;
using kps::serve::borrowed::WideNamespaceKey;
using kps::serve::borrowed::WideNamespaceLruAdmission;
using kps::serve::borrowed::WidePrefixFingerprint;

WideNamespaceKey make_ns(uint8_t tag) {
  return WideNamespaceKey(32, static_cast<char>(tag));
}

std::string make_chat_prompt(const std::string& sys, const std::string& body) {
  return std::string("[{\"role\":\"system\",\"content\":\"") + sys +
         "\"},{\"role\":\"user\",\"content\":\"" + body + "\"}]";
}

}  // namespace

int main() {
  const auto house = make_ns(0x42);
  const auto other = make_ns(0x99);

  // 1. Concurrent signed same-namespace -> cold non-publishing independent sibling on idle lane;
  //    true full -> Result::full with zero slot mutation.
  {
    WideNamespaceLruAdmission adm(2, 0);
    WideNamespaceLruAdmission::Lease l1{}, l2{}, l3{};

    assert(adm.admit_signed(house, 1, l1) == WideNamespaceLruAdmission::Result::admitted);
    assert(l1.placement.lane == 1 && l1.placement.park && !l1.cold_sibling && !l1.evicted);
    const uint64_t primary_scope = l1.placement.scope;

    // Concurrent second signed call on the SAME shared namespace while l1 is active!
    assert(adm.admit_signed(house, 2, l2) == WideNamespaceLruAdmission::Result::admitted);
    assert(l2.placement.lane == 2);
    assert(!l2.placement.park);
    assert(l2.cold_sibling);
    assert(l2.placement.scope > primary_scope);
    assert(adm.active_count() == 2);

    // Truly full (2/2 active): signed same-ns, distinct ns, and unsigned cold ALL get Result::full
    // without mutating any slot state.
    const auto snap_before = adm.snapshot();
    assert(adm.admit_signed(house, 3, l3) == WideNamespaceLruAdmission::Result::full);
    assert(adm.admit_signed(other, 4, l3) == WideNamespaceLruAdmission::Result::full);
    assert(adm.admit_signed(std::nullopt, 5, l3) == WideNamespaceLruAdmission::Result::full);
    const auto snap_after = adm.snapshot();
    for (size_t i = 0; i < 2; ++i) {
      assert(snap_before[i].request_id == snap_after[i].request_id);
      assert(snap_before[i].has_namespace == snap_after[i].has_namespace);
      assert(snap_before[i].scope == snap_after[i].scope);
    }

    // Sibling releases cleanly -> lane 2 becomes empty idle; primary lane 1 stays warm!
    assert(!adm.release(true, l2));
    assert(!adm.release(true, l1));
    const auto snap_idle = adm.snapshot();
    assert(snap_idle[0].has_namespace && snap_idle[0].scope == primary_scope);
    assert(!snap_idle[1].has_namespace && snap_idle[1].scope == 0);

    // Follow-up signed call re-attaches warmly to primary lane 1 with exact same scope!
    WideNamespaceLruAdmission::Lease l4{};
    assert(adm.admit_signed(house, 6, l4) == WideNamespaceLruAdmission::Result::admitted);
    assert(l4.placement.lane == 1 && l4.placement.scope == primary_scope && l4.placement.park && !l4.evicted);
    assert(!adm.release(true, l4));
    std::printf("[PASS] concurrent signed sibling + true-full 503 + primary warm owner preserved\n");
  }

  // 2. Prefix-aware placement: sequential unrelated short calls (even sharing a 2 KiB
  //    system prompt!) MUST NOT displace an idle long-prefix conversation in the same namespace.
  {
    WideNamespaceLruAdmission adm(2, 0);
    const std::string shared_sys(2048, 'S');
    const std::string long_turn1 = make_chat_prompt(shared_sys, std::string(12000, 'P'));
    const std::string long_turn2 =
        long_turn1.substr(0, long_turn1.size() - 1) +
        ",{\"role\":\"assistant\",\"content\":\"built level 1\"},{\"role\":\"user\",\"content\":\"add sound\"}]";
    const std::string short_unrelated = make_chat_prompt("Tiny sys", "Reply with ok.");
    const std::string short_same_sys = make_chat_prompt(shared_sys, "Quick ping: 2+2?");

    const auto fp_long1 = WidePrefixFingerprint::from_parts({}, long_turn1);
    const auto fp_long2 = WidePrefixFingerprint::from_parts({}, long_turn2);
    const auto fp_short1 = WidePrefixFingerprint::from_parts({}, short_unrelated);
    const auto fp_short2 = WidePrefixFingerprint::from_parts({}, short_same_sys);

    // Sanity check fingerprint continuation semantics
    assert(WidePrefixFingerprint::is_warm_continuation(fp_long1, fp_long2));
    assert(!WidePrefixFingerprint::is_warm_continuation(fp_long1, fp_short1));
    assert(!WidePrefixFingerprint::is_warm_continuation(fp_long1, fp_short2));

    // Turn 1 of long conversation parks on lane 1.
    WideNamespaceLruAdmission::Lease l_long1{};
    assert(adm.admit_signed(house, 10, l_long1, fp_long1) == WideNamespaceLruAdmission::Result::admitted);
    assert(l_long1.placement.lane == 1 && l_long1.placement.park);
    const uint64_t long_scope = l_long1.placement.scope;
    assert(!adm.release(true, l_long1));

    // Unrelated short call arrives sequentially -> lands on empty lane 2, lane 1 UNTOUCHED!
    WideNamespaceLruAdmission::Lease l_s1{};
    assert(adm.admit_signed(house, 11, l_s1, fp_short1) == WideNamespaceLruAdmission::Result::admitted);
    assert(l_s1.placement.lane == 2 && !l_s1.evicted);
    assert(!adm.release(true, l_s1));

    // Second unrelated short call sharing the 2 KiB system prompt -> recycles Tier-1 lane 2,
    // NEVER displacing Tier-2 long-prefix lane 1!
    WideNamespaceLruAdmission::Lease l_s2{};
    assert(adm.admit_signed(house, 12, l_s2, fp_short2) == WideNamespaceLruAdmission::Result::admitted);
    assert(l_s2.placement.lane == 2 && l_s2.evicted);
    assert(!adm.release(true, l_s2));

    // Unsigned cold call also recycles Tier-1 lane 2, leaving long-prefix lane 1 untouched!
    WideNamespaceLruAdmission::Lease l_cold{};
    assert(adm.admit_signed(std::nullopt, 13, l_cold) == WideNamespaceLruAdmission::Result::admitted);
    assert(l_cold.placement.lane == 2 && !l_cold.placement.park);
    assert(!adm.release(true, l_cold));

    // Turn 2 of long conversation returns -> warm hit on lane 1 with exact original scope!
    WideNamespaceLruAdmission::Lease l_long2{};
    assert(adm.admit_signed(house, 14, l_long2, fp_long2) == WideNamespaceLruAdmission::Result::admitted);
    assert(l_long2.placement.lane == 1 && l_long2.placement.scope == long_scope && !l_long2.evicted);

    // Concurrent signed sibling while Turn 2 is active -> runs cold non-publishing on lane 2!
    WideNamespaceLruAdmission::Lease l_sib{};
    assert(adm.admit_signed(house, 15, l_sib, fp_short2) == WideNamespaceLruAdmission::Result::admitted);
    assert(l_sib.placement.lane == 2 && l_sib.cold_sibling && !l_sib.placement.park);
    assert(!adm.release(true, l_sib));
    assert(!adm.release(true, l_long2));
    std::printf("[PASS] prefix-aware placement protects idle long prefix from unrelated short calls\n");
  }

  // 3. Capacity=1 still refuses concurrent same-namespace cleanly.
  {
    WideNamespaceLruAdmission single(1, 0);
    WideNamespaceLruAdmission::Lease a{}, b{};
    assert(single.admit_signed(house, 1, a) == WideNamespaceLruAdmission::Result::admitted);
    assert(single.admit_signed(house, 2, b) == WideNamespaceLruAdmission::Result::full);
    assert(!single.release(false, a));
    assert(!single.snapshot()[0].has_namespace);
    std::printf("[PASS] capacity=1 strict solo + failed release hygiene\n");
  }

  // 4. Two long signed sessions of ONE house (interleaved AND concurrent) both stay warm,
  //    even when a third unrelated idle long prefix already occupies lane 1, and >256 KiB
  //    prefixes still match as warm continuations.
  {
    WideNamespaceLruAdmission adm(4, 0);
    const std::string pre_idle = R"([{"role":"user","content":")" + std::string(12000, 'Z') + R"("}])";
    const std::string sess_a1 = R"([{"role":"user","content":")" + std::string(100000, 'A') + R"("}])";
    const std::string sess_a2 = sess_a1.substr(0, sess_a1.size() - 1) + R"(,{"role":"assistant","content":"ok"},{"role":"tool","content":"resA2"}])";
    const std::string sess_b1 = R"([{"role":"user","content":")" + std::string(100000, 'B') + R"("}])";
    const std::string sess_b2 = sess_b1.substr(0, sess_b1.size() - 1) + R"(,{"role":"assistant","content":"ok"},{"role":"tool","content":"resB2"}])";
    const auto fp_idle = WidePrefixFingerprint::from_parts("[]", pre_idle);
    const auto fp_a1 = WidePrefixFingerprint::from_parts("[]", sess_a1);
    const auto fp_a2 = WidePrefixFingerprint::from_parts("[]", sess_a2);
    const auto fp_b1 = WidePrefixFingerprint::from_parts("[]", sess_b1);
    const auto fp_b2 = WidePrefixFingerprint::from_parts("[]", sess_b2);

    // Pre-existing unrelated idle long prefix on lane 1.
    WideNamespaceLruAdmission::Lease l_idle{};
    assert(adm.admit_signed(house, 1, l_idle, fp_idle) == WideNamespaceLruAdmission::Result::admitted);
    assert(l_idle.placement.lane == 1 && l_idle.placement.park);
    assert(!adm.release(true, l_idle));

    // Sessions A and B start CONCURRENTLY on free lanes 2 and 3 -> BOTH publish warm!
    WideNamespaceLruAdmission::Lease la1{}, lb1{};
    assert(adm.admit_signed(house, 2, la1, fp_a1) == WideNamespaceLruAdmission::Result::admitted);
    assert(la1.placement.lane == 2 && la1.placement.park && !la1.cold_sibling);
    assert(adm.admit_signed(house, 3, lb1, fp_b1) == WideNamespaceLruAdmission::Result::admitted);
    assert(lb1.placement.lane == 3 && lb1.placement.park && !lb1.cold_sibling);
    const uint64_t scope_a = la1.placement.scope;
    const uint64_t scope_b = lb1.placement.scope;
    assert(scope_a != scope_b);
    assert(!adm.release(true, la1));
    assert(!adm.release(true, lb1));

    // Interleaved continuations hit their exact warm lanes & scopes!
    WideNamespaceLruAdmission::Lease la2{}, lb2{};
    assert(adm.admit_signed(house, 4, la2, fp_a2) == WideNamespaceLruAdmission::Result::admitted);
    assert(la2.placement.lane == 2 && la2.placement.scope == scope_a && !la2.evicted);
    assert(!adm.release(true, la2));
    assert(adm.admit_signed(house, 5, lb2, fp_b2) == WideNamespaceLruAdmission::Result::admitted);
    assert(lb2.placement.lane == 3 && lb2.placement.scope == scope_b && !lb2.evicted);
    assert(!adm.release(true, lb2));

    // >256 KiB (400 KiB) warm continuation stays warm (regression guard for kMaxChunks cap).
    const std::string huge1 = R"([{"role":"user","content":")" + std::string(400000, 'H') + R"("}])";
    const std::string huge2 = huge1.substr(0, huge1.size() - 1) + R"(,{"role":"user","content":"next"}])";
    const auto fp_h1 = WidePrefixFingerprint::from_parts("[]", huge1);
    const auto fp_h2 = WidePrefixFingerprint::from_parts("[]", huge2);
    assert(WidePrefixFingerprint::is_warm_continuation(fp_h1, fp_h2));
    std::printf("[PASS] interleaved+concurrent long house sessions + >256 KiB warm continuation\n");
  }

  // 5. All lanes hold long talks and one of them is running: a new long talk takes the oldest page's lane and is kept
  //    itself, so its second turn goes on from its first.
  {
    WideNamespaceLruAdmission adm(2, 0);
    const auto talk = [](char c) { return R"([{"role":"user","content":")" + std::string(20000, c) + R"("}])"; };
    const auto fp = [](const std::string& text) { return WidePrefixFingerprint::from_parts("[]", text); };
    WideNamespaceLruAdmission::Lease a{}, b{}, c{}, again{};
    assert(adm.admit_signed(house, 1, a, fp(talk('A'))) == WideNamespaceLruAdmission::Result::admitted);
    assert(adm.admit_signed(house, 2, b, fp(talk('B'))) == WideNamespaceLruAdmission::Result::admitted);
    assert(!adm.release(true, a));  // B runs on
    assert(adm.admit_signed(house, 3, c, fp(talk('C'))) == WideNamespaceLruAdmission::Result::admitted);
    assert(c.evicted && c.placement.lane == a.placement.lane && c.placement.park && !c.cold_sibling);
    assert(!adm.release(true, c));
    const std::string next = talk('C').substr(0, talk('C').size() - 1) + R"(,{"role":"user","content":"next"}])";
    assert(adm.admit_signed(house, 4, again, fp(next)) == WideNamespaceLruAdmission::Result::admitted);
    assert(again.placement == c.placement && !again.evicted);
    assert(!adm.release(true, again) && !adm.release(true, b));
    std::printf("[PASS] a new long talk in a full house is kept\n");
  }

  // 6. Two agents with the same tools and the same long instructions are two talks. An edited last message is one.
  {
    WideNamespaceLruAdmission adm(3, 0);
    const std::string system = R"([{"role":"system","content":")" + std::string(60000, 'S') + R"("},)";
    const auto fp = [&](const std::string& first, const std::string& more = {}) {
      const std::string opening = system + R"({"role":"user","content":")" + first + R"("})";
      auto f = WidePrefixFingerprint::from_parts("[]", opening + more + "]");
      f.first_message_end = static_cast<int32_t>(3 + opening.size());
      return f;
    };
    WideNamespaceLruAdmission::Lease a{}, b{}, b2{}, a2{}, edited{}, retry{};
    assert(adm.admit_signed(house, 1, a, fp("the river")) == WideNamespaceLruAdmission::Result::admitted);
    assert(adm.admit_signed(house, 2, b, fp("the lamp")) == WideNamespaceLruAdmission::Result::admitted);
    assert(b.placement.lane != a.placement.lane && b.placement.park && !b.cold_sibling);  // kept, though A runs
    assert(adm.admit_signed(house, 3, retry, fp("the lamp")) == WideNamespaceLruAdmission::Result::admitted);
    assert(retry.cold_sibling && !retry.placement.park);  // the same once more while it runs
    assert(!adm.release(true, retry) && !adm.release(true, b) && !adm.release(true, a));
    assert(adm.admit_signed(house, 4, b2, fp("the lamp", R"(,{"role":"user","content":"go on"})")) == WideNamespaceLruAdmission::Result::admitted);
    assert(b2.placement == b.placement && !adm.release(true, b2));
    assert(adm.admit_signed(house, 5, edited, fp("the lamp", R"(,{"role":"user","content":"or not"})")) == WideNamespaceLruAdmission::Result::admitted);
    assert(edited.placement == b.placement && !adm.release(true, edited));
    // One by one, too: a third agent takes the empty lane, not a page that only shares the instructions.
    WideNamespaceLruAdmission::Lease c{};
    assert(adm.admit_signed(house, 6, c, fp("the gate")) == WideNamespaceLruAdmission::Result::admitted);
    assert(!c.evicted && c.placement.lane == retry.placement.lane && !adm.release(true, c));
    assert(adm.admit_signed(house, 7, a2, fp("the river", R"(,{"role":"user","content":"go on"})")) == WideNamespaceLruAdmission::Result::admitted);
    assert(a2.placement == a.placement && !adm.release(true, a2));
    std::printf("[PASS] the same instructions do not make one talk\n");
  }

  // 7. A page given less time: gone on from until it runs out, never taken over by a call that gives it less, and first
  //    to go where room is needed, short or long.
  {
    int64_t passed = 0;
    WideNamespaceLruAdmission adm(3, 0, [&] { return std::chrono::steady_clock::now() + std::chrono::seconds(passed); });
    const auto talk = [](char c, int n) { return WidePrefixFingerprint::from_parts("[]", R"([{"role":"user","content":")" + std::string(n, c) + R"("}])"); };
    const auto turn = [&](const WidePrefixFingerprint& fp, int32_t ttl_s) {
      WideNamespaceLruAdmission::Lease l{};
      assert(adm.admit_signed(house, 1, l, fp, ttl_s) == WideNamespaceLruAdmission::Result::admitted && !adm.release(true, l));
      return l;
    };
    const auto his = turn(talk('A', 5000), 0), hers = turn(talk('B', 5000), 1800);
    assert(turn(talk('B', 5000), 1800).placement == hers.placement);
    const auto beside = turn(talk('A', 5000), 1800);
    assert(beside.placement.lane != his.placement.lane && beside.placement.lane != hers.placement.lane);  // not his page
    passed += 29 * 60;
    assert(turn(talk('B', 5000), 1800).placement == hers.placement);  // her half hour begins anew with each answer
    passed += 2 * 60;
    assert(turn(talk('A', 5000), 0).placement == his.placement);      // his own, the full one
    const auto small = turn(talk('c', 10), 0);
    assert(small.placement.lane == beside.placement.lane);            // that one has run out: its lane is empty
    assert(turn(talk('d', 10), 0).placement.lane == hers.placement.lane);  // hers is long, but nearest its end
    assert(turn(talk('c', 10), 0).placement == small.placement);
    WideNamespaceLruAdmission one(1, 0);
    WideNamespaceLruAdmission::Lease a{}, b{};
    assert(one.admit_signed(house, 1, a, talk('A', 5000), 0) == WideNamespaceLruAdmission::Result::admitted && !one.release(true, a));
    assert(one.admit_signed(house, 2, b, talk('A', 5000), 1800) == WideNamespaceLruAdmission::Result::admitted);
    assert(b.placement == a.placement && !one.release(true, b));      // no other lane: his page goes anyway
    passed += 30 * 3600;
    assert(turn(talk('A', 5000), 0).placement.scope != his.placement.scope);  // nobody stays longer than a day and some
    std::printf("[PASS] a page given less time\n");
  }

  return 0;
}
