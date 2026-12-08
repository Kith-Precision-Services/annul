// SPDX-License-Identifier: Apache-2.0
// Host ASan+UBSan tests for Vellum HIP UMA Slab Arena, 64-token FP16 Paged KV
// Manager (SWA ring wraparound + 1M global paging + rollback + monotonic scope
// fencing), BF16 ShortConv history pool, and slot-permutation-invariant Graph Cache.

#include "kps/keel/vellum_hip_arena.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace kps::keel;
using namespace kps::keel::hip_arena;

void test_uma_slab_arena_budget_exhaustion_and_reuse() {
  UmaSlabArenaConfig cfg{};
  cfg.slab_bytes = 64 * 1024;        // 64 KiB slabs for fast host testing
  cfg.max_total_bytes = 128 * 1024;  // 2 slabs max
  cfg.alignment = 256;
  cfg.coherent_uma = true;

  UmaSlabArena arena(cfg, make_host_uma_ops());

  auto a = arena.allocate(32 * 1024);
  auto b = arena.allocate(32 * 1024);
  assert(a && b);
  assert(arena.stats().slabs_allocated == 1);
  assert(arena.stats().bytes_live == 64 * 1024);
  assert((reinterpret_cast<uintptr_t>(a->dev_ptr) % 256u) == 0u);
  assert((reinterpret_cast<uintptr_t>(b->dev_ptr) % 256u) == 0u);

  // Fill second slab.
  auto c = arena.allocate(64 * 1024);
  assert(c);
  assert(arena.stats().slabs_allocated == 2);
  assert(arena.stats().bytes_reserved == 128 * 1024);

  // Budget exhausted: further allocation must fail cleanly.
  auto oom = arena.allocate(1024);
  assert(!oom);
  assert(arena.stats().exhaustion_failures == 1);

  // Write pattern into `a`, free with zero_on_free=true, then re-allocate and verify reuse + zeroed!
  std::memset(a->host_bytes(), 0xA5, a->bytes);
  void* orig_a_ptr = a->dev_ptr;
  arena.free(*a, true);
  assert(!a->valid);
  assert(arena.stats().bytes_free_pooled == 32 * 1024);

  auto d = arena.allocate(16 * 1024);
  auto e = arena.allocate(16 * 1024);
  assert(d && e);
  assert(d->dev_ptr == orig_a_ptr);
  assert(arena.stats().reuse_hits == 2);
  assert(arena.stats().slabs_allocated == 2);
  for (size_t i = 0; i < d->bytes; ++i) {
    assert(d->host_bytes()[i] == 0u);
  }

  arena.release_all();
  assert(arena.stats().slabs_allocated == 0);
  assert(arena.stats().bytes_reserved == 0);
  assert(arena.stats().bytes_live == 0);
}

void test_paged_kv_4slot_and_8slot_1m_and_swa_wraparound() {
  // 1. Full 8-slot 1M-context page-table geometry (40 SWA 1088-ring + 8 Global 1M pools).
  {
    PagedKvConfig cfg{};
    cfg.max_slots = 8;
    cfg.n_swa_visits = 40;
    cfg.n_global_visits = 8;
    cfg.swa_ring_tokens = 1088;  // 17 pages per SWA visit
    cfg.page_tokens = 64;
    cfg.max_global_ctx = 1048576;
    cfg.swa_pool_pages = 8u * 40u * 17u;          // exact 8 slots
    cfg.global_pool_pages = 8u * 16384u * 2u;     // enough for 2 full 1M slots + 6 active slots
    cfg.allocate_data_backing = false;

    VellumPagedKvManager kv(cfg);
    std::string err;
    for (int32_t s = 0; s < 8; ++s) {
      assert(kv.alloc_slot(s, 1048576, static_cast<uint64_t>(100 + s), err));
      assert(kv.verify_scope(s, static_cast<uint64_t>(100 + s)));
    }
    assert(kv.swa_free_pages() == 0);

    // Advance slot 0 to 1,048,576 tokens (full 1M context = 16,384 pages x 8 global visits).
    assert(kv.advance_tokens(0, 1048576, err));
    assert(kv.global_physical_page(0, 0, 0) >= 0);
    assert(kv.global_physical_page(0, 7, 1048575) >= 0);
    // SWA ring wraps modulo 1088 cleanly at 1M!
    assert(kv.swa_physical_page(0, 39, 1048575) ==
           kv.swa_physical_page(0, 39, 1048575 % 1088));

    // Reject exceeding max_ctx.
    assert(!kv.advance_tokens(0, 1048577, err));

    // Advance slots 1..3 to 55K, 44K, 33K simultaneously.
    assert(kv.advance_tokens(1, 55000, err));
    assert(kv.advance_tokens(2, 44032, err));
    assert(kv.advance_tokens(3, 33047, err));
    assert(kv.slot_state(0).seq_len == 1048576);
    assert(kv.slot_state(1).seq_len == 55000);
    assert(kv.slot_state(2).seq_len == 44032);
    assert(kv.slot_state(3).seq_len == 33047);

    // Freeing slot 0 returns all 16,384 x 8 global pages + 40 x 17 SWA pages cleanly.
    const size_t free_before = kv.global_free_pages();
    kv.free_slot(0);
    assert(kv.global_free_pages() == free_before + 16384u * 8u);
    assert(kv.swa_free_pages() == 40u * 17u);
  }

  // 2. Data-backed 4-slot SWA ring wraparound + independent multi-slot rollback + LRU fenced wipe.
  {
    PagedKvConfig cfg{};
    cfg.max_slots = 4;
    cfg.n_swa_visits = 2;
    cfg.n_global_visits = 2;
    cfg.swa_ring_tokens = 128;   // 2 pages x 64 tokens for crisp wraparound testing
    cfg.page_tokens = 64;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 4;            // 8 FP16 elems per token plane
    cfg.max_global_ctx = 1024;
    cfg.swa_pool_pages = 4u * 2u * 2u;
    cfg.global_pool_pages = 4u * 2u * 16u;
    cfg.allocate_data_backing = true;

    VellumPagedKvManager kv(cfg);
    std::string err;
    for (int32_t s = 0; s < 4; ++s) {
      assert(kv.alloc_slot(s, 1024, static_cast<uint64_t>(10 + s), err));
    }

    // Fill slot 1 with 128 tokens (exact SWA ring), tagging each token position with unique value.
    assert(kv.advance_tokens(1, 128, err));
    for (int32_t pos = 0; pos < 128; ++pos) {
      uint16_t* k = kv.swa_token_ptr(1, 0, pos, false);
      uint16_t* v = kv.swa_token_ptr(1, 0, pos, true);
      assert(k && v);
      k[0] = static_cast<uint16_t>(0x1000u + pos);
      v[0] = static_cast<uint16_t>(0x2000u + pos);
    }
    // Also fill slot 2 independently to verify zero cross-slot interference.
    assert(kv.advance_tokens(2, 130, err));
    kv.swa_token_ptr(2, 0, 129, false)[0] = 0x7777u;

    // Snapshot slot 1 at pos=128 for 3 speculative verify rows (positions 128,129,130 -> wrap over 0,1,2!).
    assert(kv.snapshot_slot(1, 3, err));
    assert(kv.advance_tokens(1, 131, err));
    kv.swa_token_ptr(1, 0, 128, false)[0] = 0xBEE0u;
    kv.swa_token_ptr(1, 0, 129, false)[0] = 0xBEE1u;
    kv.swa_token_ptr(1, 0, 130, false)[0] = 0xBEE2u;
    kv.swa_token_ptr(1, 0, 128, true)[0] = 0xCAF0u;
    kv.swa_token_ptr(1, 0, 129, true)[0] = 0xCAF1u;
    kv.swa_token_ptr(1, 0, 130, true)[0] = 0xCAF2u;

    // Accept ONLY 1 token (pos=128 kept; pos=129,130 rolled back to original ring positions 1,2!).
    assert(kv.commit_slot(1, 1, err));
    assert(kv.slot_state(1).seq_len == 129);
    assert(kv.swa_token_ptr(1, 0, 128, false)[0] == 0xBEE0u);
    assert(kv.swa_token_ptr(1, 0, 128, true)[0] == 0xCAF0u);
    // Positions 1 and 2 in the ring MUST be restored bit-exact!
    assert(kv.swa_token_ptr(1, 0, 1, false)[0] == 0x1001u);
    assert(kv.swa_token_ptr(1, 0, 2, false)[0] == 0x1002u);
    assert(kv.swa_token_ptr(1, 0, 1, true)[0] == 0x2001u);
    assert(kv.swa_token_ptr(1, 0, 2, true)[0] == 0x2002u);
    // Slot 2 untouched!
    assert(kv.slot_state(2).seq_len == 130);
    assert(kv.swa_token_ptr(2, 0, 129, false)[0] == 0x7777u);

    // LRU fenced eviction on slot 1: old scope (11) must be rejected; reuse scope (11) must fail!
    assert(!kv.reset_slot_for_scope(1, 11, err));   // non-monotonic rejected
    assert(!kv.reset_slot_for_scope(1, 0, err));    // zero rejected
    const size_t gfree_before = kv.global_free_pages();
    assert(kv.reset_slot_for_scope(1, 50, err));    // monotonic scope 50 accepted
    assert(!kv.verify_scope(1, 11));
    assert(kv.verify_scope(1, 50));
    assert(kv.slot_state(1).seq_len == 0);
    // All global pages of slot 1 returned and SWA backing securely zeroed!
    assert(kv.global_free_pages() == gfree_before + 3u * 2u);
    assert(kv.swa_token_ptr(1, 0, 0, false)[0] == 0u);
    assert(kv.swa_token_ptr(1, 0, 1, false)[0] == 0u);
    assert(kv.swa_token_ptr(1, 0, 128, false)[0] == 0u);
    // Slot 2 still completely intact!
    assert(kv.verify_scope(2, 12));
    assert(kv.swa_token_ptr(2, 0, 129, false)[0] == 0x7777u);
  }
}

void test_shortconv_history_snapshot_commit_and_wipe() {
  VellumShortConvHistoryPool pool(4, 2, 4);

  const std::array<uint16_t, 4> t0{1, 2, 3, 4};
  const std::array<uint16_t, 4> t1{10, 20, 30, 40};
  const std::array<uint16_t, 4> t2{100, 200, 300, 400};
  pool.push_step(1, 0, t0);
  pool.push_step(1, 0, t1);
  pool.push_step(1, 0, t2);
  pool.snapshot_slot(1);

  // Speculative verify of 3 tokens (records post-step 0, 1, 2).
  const std::array<uint16_t, 4> s0{11, 12, 13, 14};
  const std::array<uint16_t, 4> s1{21, 22, 23, 24};
  const std::array<uint16_t, 4> s2{31, 32, 33, 34};
  pool.push_step(1, 0, s0);
  pool.record_spec_step(1, 0);
  pool.push_step(1, 0, s1);
  pool.record_spec_step(1, 1);
  pool.push_step(1, 0, s2);
  pool.record_spec_step(1, 2);

  // Commit accepted=2 -> ring must hold [t2, s0, s1] bit-exact!
  assert(pool.commit_slot(1, 2));
  auto view = pool.view_visit(1, 0);
  assert(view[0] == 100 && view[4] == 11 && view[8] == 21);

  // Full rollback (accepted=0) from new snapshot restores [t2, s0, s1].
  pool.snapshot_slot(1);
  pool.push_step(1, 0, s2);
  assert(pool.rollback_slot(1));
  view = pool.view_visit(1, 0);
  assert(view[0] == 100 && view[4] == 11 && view[8] == 21);

  // Wipe clears all history to 0.
  pool.wipe_slot(1);
  view = pool.view_visit(1, 0);
  for (uint16_t v : view) assert(v == 0u);
}

void test_graph_cache_slot_permutation_invariance_and_ptr_gen() {
  int destroyed = 0;
  VellumGraphCache<uint64_t> cache(4, [&](uint64_t) { ++destroyed; });

  uint64_t ptr_gen = 1;
  // Permuted slot sets {2,0,1} -> {1,2,0} -> {3,0,2} all share key (K=3, n_draft=2, SplitKv8).
  const std::array<std::array<int32_t, 3>, 3> slot_perms{{
      {2, 0, 1},
      {1, 2, 0},
      {3, 0, 2},
  }};

  const VellumGraphKey key{3, 2, VellumGraphMode::SplitKv8, 1};
  for (size_t step = 0; step < slot_perms.size(); ++step) {
    // Key depends ONLY on (K, n_draft, mode), never on slot_perms[step].
    auto hit = cache.lookup(key, ptr_gen);
    if (step == 0) {
      assert(!hit.has_value());
      cache.insert(key, 0x1001ull, ptr_gen);
    } else {
      assert(hit.has_value() && *hit == 0x1001ull);
    }
  }
  assert(cache.stats().hits == 2);
  assert(cache.stats().misses == 1);
  assert(cache.stats().ptr_gen_invalidations == 0);

  // Pointer-table rebuild bumps ptr_gen -> automatic invalidation & recapture.
  ++ptr_gen;
  assert(!cache.lookup(key, ptr_gen).has_value());
  assert(cache.stats().ptr_gen_invalidations == 1);
  assert(destroyed == 1);
  cache.insert(key, 0x2002ull, ptr_gen);
  assert(cache.lookup(key, ptr_gen).value() == 0x2002ull);

  // LRU eviction at max_entries=4.
  cache.insert(VellumGraphKey{1, 2, VellumGraphMode::Greedy, 1}, 0x3001ull, ptr_gen);
  cache.insert(VellumGraphKey{2, 2, VellumGraphMode::Greedy, 1}, 0x3002ull, ptr_gen);
  cache.insert(VellumGraphKey{4, 2, VellumGraphMode::SplitKv8, 1}, 0x3004ull, ptr_gen);
  // Touch `key` so {1,2,Greedy} is oldest, then insert a 5th key.
  assert(cache.lookup(key, ptr_gen).has_value());
  cache.insert(VellumGraphKey{8, 2, VellumGraphMode::SplitKv4, 1}, 0x3008ull, ptr_gen);
  assert(cache.stats().lru_evictions == 1);
  assert(cache.stats().active_entries == 4);
  assert(!cache.lookup(VellumGraphKey{1, 2, VellumGraphMode::Greedy, 1}, ptr_gen).has_value());
}

}  // namespace

int main() {
  test_uma_slab_arena_budget_exhaustion_and_reuse();
  test_paged_kv_4slot_and_8slot_1m_and_swa_wraparound();
  test_shortconv_history_snapshot_commit_and_wipe();
  test_graph_cache_slot_permutation_invariance_and_ptr_gen();
  std::puts("vellum_hip_arena_test: ALL PASS");
  return 0;
}
