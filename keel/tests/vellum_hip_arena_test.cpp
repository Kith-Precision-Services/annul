// SPDX-License-Identifier: Apache-2.0
// Host ASan+UBSan tests for Vellum HIP UMA Slab Arena, 64-token FP16 Paged KV
// Manager (SWA ring wraparound + 1M global paging + rollback + monotonic scope
// fencing), BF16 ShortConv history pool, and slot-permutation-invariant Graph Cache.

#include "kps/keel/vellum_hip_arena.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <random>
#include <set>
#include <string>
#include <thread>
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

// ---------------------------------------------------------------------------
// Mock KFD Syscall Ops for Host ASan+UBSan make_kfd_uma_ops Verification
// ---------------------------------------------------------------------------

struct MockKfdUmaState {
  static constexpr int kKfdFd = 200;
  static constexpr int kDrmFd = 201;

  struct Bo {
    uint64_t handle = 0;
    uint64_t va = 0;
    size_t size = 0;
    uint64_t mmap_offset = 0;
    uint32_t flags = 0;
    bool gpu_mapped = false;
  };

  std::mutex mu;
  uint64_t next_handle = 1;
  uint64_t next_mmap_off = 0x20000000ULL;
  uint32_t queue_id = 3;
  uint32_t event_id = 11;
  uint64_t doorbell_offset = 0x40001000ULL;
  std::vector<uint8_t> doorbell_page = std::vector<uint8_t>(4096u, 0u);
  uint64_t event_page_offset = 0x50000000ULL;
  std::vector<uint8_t> event_page = std::vector<uint8_t>(
      kps::keel::catalyst::kfd::kSignalEventLimit * sizeof(uint64_t), 0u);

  std::map<uint64_t, Bo> bos;
  std::map<uint64_t, size_t> va_reservations;
  uint64_t alloc_calls = 0;
  uint64_t free_calls = 0;

  [[nodiscard]] kps::keel::catalyst::KfdSyscallOps make_ops() {
    using namespace kps::keel::catalyst;
    KfdSyscallOps ops{};
    ops.open_fn = [](const char* path, int /*flags*/, int& err_no) -> int {
      std::string_view p(path);
      err_no = 0;
      if (p == "/dev/kfd") return kKfdFd;
      if (p == "/dev/dri/renderD128") return kDrmFd;
      err_no = ENOENT;
      return -1;
    };
    ops.close_fn = [](int /*fd*/, int& err_no) -> int {
      err_no = 0;
      return 0;
    };
    ops.mmap_fn = [this](void* addr,
                         size_t len,
                         int prot,
                         int flags,
                         int fd,
                         uint64_t offset,
                         int& err_no) -> void* {
      std::lock_guard<std::mutex> lk(mu);
      err_no = 0;
      if (fd == -1 && (flags & MAP_ANONYMOUS) != 0 && prot == PROT_NONE) {
        void* p = ::operator new(len, std::align_val_t{4096}, std::nothrow);
        if (!p) {
          err_no = ENOMEM;
          return MAP_FAILED;
        }
        std::memset(p, 0, len);
        va_reservations[reinterpret_cast<uint64_t>(p)] = len;
        return p;
      }
      if (fd == kDrmFd && (flags & MAP_FIXED) != 0 && addr != nullptr) {
        return addr;
      }
      if (fd == kKfdFd) {
        if (offset == (doorbell_offset & ~0xFFFull)) return doorbell_page.data();
        if (offset == event_page_offset) return event_page.data();
      }
      err_no = EINVAL;
      return MAP_FAILED;
    };
    ops.munmap_fn = [this](void* addr, size_t len, int& err_no) -> int {
      std::lock_guard<std::mutex> lk(mu);
      err_no = 0;
      if (addr == doorbell_page.data() || addr == event_page.data()) return 0;
      const uint64_t va = reinterpret_cast<uint64_t>(addr);
      auto it = va_reservations.find(va);
      if (it != va_reservations.end() && len == it->second) {
        ::operator delete(addr, std::align_val_t{4096});
        va_reservations.erase(it);
        return 0;
      }
      for (auto vit = va_reservations.begin(); vit != va_reservations.end(); ++vit) {
        if (va == vit->first && len * 2u == vit->second) return 0;
        if (va == vit->first + len && len * 2u == vit->second) {
          ::operator delete(reinterpret_cast<void*>(vit->first), std::align_val_t{4096});
          va_reservations.erase(vit);
          return 0;
        }
      }
      return 0;
    };
    ops.ioctl_fn = [this](int fd, unsigned long req, void* arg, int& err_no) -> int {
      std::lock_guard<std::mutex> lk(mu);
      err_no = 0;
      if (fd != kKfdFd) {
        err_no = EBADF;
        return -1;
      }
      if (req == kfd::kIocGetVersion) {
        auto* a = static_cast<kfd::KfdGetVersionArgs*>(arg);
        a->major_version = 1;
        a->minor_version = 22;
        return 0;
      }
      if (req == kfd::kIocAcquireVm) return 0;
      if (req == kfd::kIocGetProcessAperturesNew) {
        auto* a = static_cast<kfd::KfdGetProcessAperturesNewArgs*>(arg);
        if (a->num_of_nodes == 0 || a->kfd_process_device_apertures_ptr == 0) {
          a->num_of_nodes = 1u;
          return 0;
        }
        auto* arr = reinterpret_cast<kfd::KfdProcessDeviceApertures*>(
            a->kfd_process_device_apertures_ptr);
        arr[0] = kfd::KfdProcessDeviceApertures{};
        arr[0].gpu_id = 56699u;
        arr[0].gpuvm_base = 0x1000ull;
        arr[0].gpuvm_limit = 0xFFFFFFFFFFFF0000ull;
        arr[0].lds_base = 0x0000100000000000ull;
        arr[0].scratch_base = 0x0000200000000000ull;
        a->num_of_nodes = 1u;
        return 0;
      }
      if (req == kfd::kIocAllocMemoryOfGpu) {
        auto* a = static_cast<kfd::KfdAllocMemoryOfGpuArgs*>(arg);
        Bo bo{};
        bo.handle = next_handle++;
        bo.va = a->va_addr;
        bo.size = a->size;
        bo.mmap_offset = next_mmap_off;
        next_mmap_off += 0x1000000ull;
        bo.flags = a->flags;
        bos[bo.handle] = bo;
        a->handle = bo.handle;
        a->mmap_offset = bo.mmap_offset;
        ++alloc_calls;
        return 0;
      }
      if (req == kfd::kIocMapMemoryToGpu) {
        auto* a = static_cast<kfd::KfdMapMemoryToGpuArgs*>(arg);
        auto it = bos.find(a->handle);
        if (it == bos.end()) {
          err_no = EINVAL;
          return -1;
        }
        it->second.gpu_mapped = true;
        a->n_success = a->n_devices;
        return 0;
      }
      if (req == kfd::kIocUnmapMemoryFromGpu) {
        auto* a = static_cast<kfd::KfdUnmapMemoryFromGpuArgs*>(arg);
        auto it = bos.find(a->handle);
        if (it != bos.end()) it->second.gpu_mapped = false;
        a->n_success = a->n_devices;
        return 0;
      }
      if (req == kfd::kIocFreeMemoryOfGpu) {
        auto* a = static_cast<kfd::KfdFreeMemoryOfGpuArgs*>(arg);
        bos.erase(a->handle);
        ++free_calls;
        return 0;
      }
      if (req == kfd::kIocCreateQueue) {
        auto* a = static_cast<kfd::KfdCreateQueueArgs*>(arg);
        a->queue_id = queue_id;
        a->doorbell_offset = doorbell_offset;
        return 0;
      }
      if (req == kfd::kIocDestroyQueue) return 0;
      if (req == kfd::kIocCreateEvent) {
        auto* a = static_cast<kfd::KfdCreateEventArgs*>(arg);
        a->event_id = event_id;
        a->event_page_offset = event_page_offset;
        a->event_slot_index = 2u;
        return 0;
      }
      if (req == kfd::kIocDestroyEvent) return 0;
      if (req == kfd::kIocWaitEvents) {
        auto* a = static_cast<kfd::KfdWaitEventsArgs*>(arg);
        a->wait_result = kfd::kWaitResultComplete;
        return 0;
      }
      err_no = ENOTTY;
      return -1;
    };
    ops.discover_topology_fn = [](std::string& /*err*/) {
      KfdTopologyNode n{};
      n.node_id = 1;
      n.gpu_id = 56699;
      n.drm_render_minor = 128;
      n.gfx_target_version = 110501;
      n.simd_count = 80;
      n.wave_front_size = 32;
      n.lds_size_in_kb = 64;
      n.cwsr_size = 65536;
      n.ctl_stack_size = 4096;
      n.local_mem_size = 0;
      n.array_count = 4;
      n.cu_per_simd_array = 10;
      return std::vector<KfdTopologyNode>{n};
    };
    ops.sleep_us_fn = [](uint32_t us) {
      std::this_thread::sleep_for(std::chrono::microseconds(us));
    };
    ops.now_ns_fn = []() -> uint64_t {
      return static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now().time_since_epoch())
              .count());
    };
    ops.page_size_fn = []() -> size_t { return 4096u; };
    return ops;
  }
};

void test_make_kfd_uma_ops_and_zero_leaks() {
  using namespace kps::keel::catalyst;
  MockKfdUmaState mock;
  KfdRuntimeConfig rcfg{};
  rcfg.queue_ring_packets = 32;
  rcfg.probe_ext_coherent = false;

  KfdRuntime rt(rcfg, mock.make_ops());

  // Uninitialized runtime must fail alloc cleanly.
  auto uninit_ops = make_kfd_uma_ops(rt);
  UmaBuffer fail_buf = uninit_ops.alloc(4096, 256, true);
  assert(!fail_buf.valid());

  std::string err;
  assert(rt.init(err));
  const size_t base_bos = mock.bos.size();
  const size_t base_vas = mock.va_reservations.size();

  auto kfd_ops = make_kfd_uma_ops(rt);

  // Direct UmaBuffer test: host_ptr == dev_ptr, coherent_uma == true, memset_fn, double-free safe.
  UmaBuffer raw = kfd_ops.alloc(10000, 4096, true);
  assert(raw.valid());
  assert(raw.host_ptr != nullptr);
  assert(raw.host_ptr == raw.dev_ptr);
  assert(raw.coherent_uma);
  assert(raw.bytes >= 10000);
  assert((reinterpret_cast<uintptr_t>(raw.dev_ptr) % 4096u) == 0u);
  assert(mock.bos.size() == base_bos + 1u);

  kfd_ops.memset_fn(raw, 0x5Au, 512u);
  const auto* raw_bytes = static_cast<const uint8_t*>(raw.host_ptr);
  for (size_t i = 0; i < 512u; ++i) assert(raw_bytes[i] == 0x5Au);

  UmaBuffer raw_dup = raw;
  const uint64_t frees_before = mock.free_calls;
  kfd_ops.free(raw);
  assert(!raw.valid());
  assert(mock.free_calls == frees_before + 1u);
  // Double-free on both cleared handle and stale duplicate copy must be no-op.
  kfd_ops.free(raw);
  kfd_ops.free(raw_dup);
  assert(!raw_dup.valid());
  assert(mock.free_calls == frees_before + 1u);
  assert(mock.bos.size() == base_bos);
  assert(mock.va_reservations.size() == base_vas);

  // Full UmaSlabArena lifecycle over make_kfd_uma_ops.
  {
    UmaSlabArenaConfig acfg{};
    acfg.slab_bytes = 32 * 1024;
    acfg.max_total_bytes = 64 * 1024;
    acfg.alignment = 256;
    acfg.coherent_uma = true;

    UmaSlabArena arena(acfg, make_kfd_uma_ops(rt));
    auto s1 = arena.allocate(16 * 1024);
    auto s2 = arena.allocate(16 * 1024);
    auto s3 = arena.allocate(16 * 1024);
    assert(s1 && s2 && s3);
    assert(s1->host_ptr == s1->dev_ptr);
    assert(s2->host_ptr == s2->dev_ptr);
    assert(s3->host_ptr == s3->dev_ptr);
    assert(arena.stats().slabs_allocated == 2);
    assert(mock.bos.size() == base_bos + 2u);

    std::memset(s1->host_bytes(), 0x3Cu, s1->bytes);
    for (size_t i = 0; i < s1->bytes; ++i) {
      assert(static_cast<const uint8_t*>(s1->dev_ptr)[i] == 0x3Cu);
    }

    arena.free(*s1, true);
    auto s4 = arena.allocate(16 * 1024);
    assert(s4 && s4->dev_ptr != nullptr && s4->host_ptr == s4->dev_ptr);
    assert(arena.stats().reuse_hits == 1);
    assert(arena.stats().slabs_allocated == 2);
    for (size_t i = 0; i < s4->bytes; ++i) {
      assert(s4->host_bytes()[i] == 0u);
    }

    arena.release_all();
    assert(arena.stats().slabs_allocated == 0);
    assert(mock.bos.size() == base_bos);
    assert(mock.va_reservations.size() == base_vas);
  }

  rt.shutdown();
  assert(mock.bos.empty());
  assert(mock.va_reservations.empty());
}

void test_paged_kv_in_place_repack_data_backed_and_idempotent() {
  PagedKvConfig cfg{};
  cfg.max_slots = 4;
  cfg.n_swa_visits = 2;
  cfg.n_global_visits = 2;
  cfg.swa_ring_tokens = 128;   // 2 pages per SWA visit
  cfg.page_tokens = 64;
  cfg.n_kv_heads = 2;
  cfg.head_dim = 4;            // 8 uint16_t elems per token plane
  cfg.max_global_ctx = 1024;
  cfg.swa_pool_pages = 16;
  cfg.global_pool_pages = 32;
  cfg.allocate_data_backing = true;

  VellumPagedKvManager kv(cfg);
  std::string err;

  assert(kv.alloc_slot(0, 1024, 100, err));
  assert(kv.alloc_slot(1, 1024, 101, err));
  assert(kv.alloc_slot(2, 1024, 102, err));

  // Slot 0 consumes low global pages; slots 1 and 2 sit above it.
  assert(kv.advance_tokens(0, 192, err));  // 3 pages/visit x 2 = 6 global pages
  assert(kv.advance_tokens(1, 256, err));  // 4 pages/visit x 2 = 8 global pages
  assert(kv.advance_tokens(2, 192, err));  // 3 pages/visit x 2 = 6 global pages

  auto tag_slot_tokens = [&](int32_t slot, int32_t seq_len, uint16_t base) {
    for (int32_t v = 0; v < cfg.n_global_visits; ++v) {
      for (int32_t pos = 0; pos < seq_len; ++pos) {
        uint16_t* k = kv.global_token_ptr(slot, v, pos, false);
        uint16_t* vv = kv.global_token_ptr(slot, v, pos, true);
        assert(k && vv);
        k[0] = static_cast<uint16_t>(base + v * 1000 + pos);
        vv[0] = static_cast<uint16_t>(base + 500 + v * 1000 + pos);
      }
    }
    const int32_t swa_start = std::max(0, seq_len - cfg.swa_ring_tokens);
    for (int32_t v = 0; v < cfg.n_swa_visits; ++v) {
      for (int32_t pos = swa_start; pos < seq_len; ++pos) {
        uint16_t* k = kv.swa_token_ptr(slot, v, pos, false);
        uint16_t* vv = kv.swa_token_ptr(slot, v, pos, true);
        assert(k && vv);
        k[0] = static_cast<uint16_t>(base + 8000 + v * 1000 + pos);
        vv[0] = static_cast<uint16_t>(base + 9000 + v * 1000 + pos);
      }
    }
  };

  auto verify_slot_tokens = [&](int32_t slot, int32_t glob_len, int32_t swa_seq_len, uint16_t base) {
    for (int32_t v = 0; v < cfg.n_global_visits; ++v) {
      for (int32_t pos = 0; pos < glob_len; ++pos) {
        const uint16_t* k = kv.global_token_ptr(slot, v, pos, false);
        const uint16_t* vv = kv.global_token_ptr(slot, v, pos, true);
        assert(k && vv);
        assert(k[0] == static_cast<uint16_t>(base + v * 1000 + pos));
        assert(vv[0] == static_cast<uint16_t>(base + 500 + v * 1000 + pos));
      }
    }
    const int32_t swa_start = std::max(0, swa_seq_len - cfg.swa_ring_tokens);
    for (int32_t v = 0; v < cfg.n_swa_visits; ++v) {
      for (int32_t pos = swa_start; pos < glob_len; ++pos) {
        const uint16_t* k = kv.swa_token_ptr(slot, v, pos, false);
        const uint16_t* vv = kv.swa_token_ptr(slot, v, pos, true);
        assert(k && vv);
        assert(k[0] == static_cast<uint16_t>(base + 8000 + v * 1000 + pos));
        assert(vv[0] == static_cast<uint16_t>(base + 9000 + v * 1000 + pos));
      }
    }
  };

  tag_slot_tokens(1, 256, 10000);
  tag_slot_tokens(2, 192, 20000);

  // Snapshot slot 2 before freeing slot 0 and repacking.
  assert(kv.snapshot_slot(2, 2, err));
  assert(kv.advance_tokens(2, 194, err));
  kv.swa_token_ptr(2, 0, 192, false)[0] = 0xBEE1u;
  kv.swa_token_ptr(2, 0, 193, false)[0] = 0xBEE2u;

  // Free slot 0 to fragment both Global [0..5] and SWA [0..3] lower physical pages.
  kv.free_slot(0);
  const size_t gfree_before = kv.global_free_pages();
  const size_t sfree_before = kv.swa_free_pages();
  const uint64_t gen_before = kv.ptr_gen();

  // Custody enforcement: wrong scope_id or unallocated slot must fail.
  KvRepackReceipt bad_receipt{};
  assert(!kv.repack_slot_kv_in_place(1, 999, bad_receipt, err));
  assert(!kv.repack_slot_kv_in_place(0, 100, bad_receipt, err));
  assert(kv.ptr_gen() == gen_before);

  // Repack slot 1 in place under scope_id=101.
  KvRepackReceipt slot1_rcpt{};
  assert(kv.repack_slot_kv_in_place(1, 101, slot1_rcpt, err));
  assert(slot1_rcpt.changed);
  assert(slot1_rcpt.slabs_freed == 0);
  assert(slot1_rcpt.pages_moved > 0);
  assert(slot1_rcpt.pages_reclaimed > 0);
  assert(slot1_rcpt.old_ptr_gen == gen_before);
  assert(slot1_rcpt.new_ptr_gen == gen_before + 1u);
  assert(kv.ptr_gen() == slot1_rcpt.new_ptr_gen);
  assert(kv.global_free_pages() == gfree_before);
  assert(kv.swa_free_pages() == sfree_before);

  // Data integrity across both slot 1 and untouched slot 2, plus slot 2 snapshot commit!
  verify_slot_tokens(1, 256, 256, 10000);
  verify_slot_tokens(2, 192, 194, 20000);
  assert(kv.commit_slot(2, 1, err));
  assert(kv.slot_state(2).seq_len == 193);
  assert(kv.swa_token_ptr(2, 0, 192, false)[0] == 0xBEE1u);
  verify_slot_tokens(2, 192, 193, 20000);

  // Now compact across all active slots (moves slot 2's high pages down too).
  KvRepackReceipt full_rcpt{};
  assert(kv.compact_kv_pages(full_rcpt, err));
  assert(full_rcpt.slabs_freed == 0);
  assert(full_rcpt.changed);
  assert(full_rcpt.pages_moved > 0);
  assert(kv.global_free_pages() == gfree_before);
  assert(kv.swa_free_pages() == sfree_before);
  verify_slot_tokens(1, 256, 256, 10000);
  verify_slot_tokens(2, 192, 193, 20000);
  assert(kv.swa_token_ptr(2, 0, 192, false)[0] == 0xBEE1u);

  // Verify all live Global pages occupy [0, live_global) and all vacated pages are zeroed.
  // Slot 1 has 4 pages/visit * 2 = 8 pages; slot 2 (seq_len=193 -> 4 pages/visit) * 2 = 8 pages.
  const int32_t live_global = 16;
  const int32_t live_swa = 8;
  std::set<int32_t> seen_global;
  std::set<int32_t> seen_swa;
  for (int32_t s : {1, 2}) {
    for (int32_t v = 0; v < cfg.n_global_visits; ++v) {
      for (int32_t pos = 0; pos < kv.slot_state(s).seq_len; pos += cfg.page_tokens) {
        const int32_t p = kv.global_physical_page(s, v, pos);
        assert(p >= 0 && p < live_global);
        assert(seen_global.insert(p).second);
      }
    }
    for (int32_t v = 0; v < cfg.n_swa_visits; ++v) {
      for (int32_t lp = 0; lp < cfg.swa_pages_per_slot(); ++lp) {
        const int32_t p = kv.swa_physical_page(s, v, lp * cfg.page_tokens);
        assert(p >= 0 && p < live_swa);
        assert(seen_swa.insert(p).second);
      }
    }
  }
  for (int32_t p = live_global; p < static_cast<int32_t>(cfg.global_pool_pages); ++p) {
    for (uint16_t w : kv.global_page_k(p)) assert(w == 0u);
    for (uint16_t w : kv.global_page_v(p)) assert(w == 0u);
  }
  for (int32_t p = live_swa; p < static_cast<int32_t>(cfg.swa_pool_pages); ++p) {
    for (uint16_t w : kv.swa_page_k(p)) assert(w == 0u);
    for (uint16_t w : kv.swa_page_v(p)) assert(w == 0u);
  }

  // Second compact_kv_pages call must be a strict no-op (ptr_gen unchanged!).
  const uint64_t gen_compact = kv.ptr_gen();
  KvRepackReceipt noop_rcpt{};
  assert(kv.compact_kv_pages(noop_rcpt, err));
  assert(!noop_rcpt.changed);
  assert(noop_rcpt.pages_moved == 0);
  assert(noop_rcpt.pages_reclaimed == 0);
  assert(noop_rcpt.slabs_freed == 0);
  assert(noop_rcpt.old_ptr_gen == gen_compact);
  assert(noop_rcpt.new_ptr_gen == gen_compact);
  assert(kv.ptr_gen() == gen_compact);
}

void test_paged_kv_repack_over_kfd_uma_slabs_and_error_safety() {
  using namespace kps::keel::catalyst;
  MockKfdUmaState mock;
  KfdRuntimeConfig rcfg{};
  rcfg.queue_ring_packets = 32;
  rcfg.probe_ext_coherent = false;

  KfdRuntime rt(rcfg, mock.make_ops());
  std::string err;
  assert(rt.init(err));

  PagedKvConfig cfg{};
  cfg.max_slots = 3;
  cfg.n_swa_visits = 1;
  cfg.n_global_visits = 2;
  cfg.swa_ring_tokens = 128;
  cfg.page_tokens = 64;
  cfg.n_kv_heads = 2;
  cfg.head_dim = 4;
  cfg.max_global_ctx = 512;
  cfg.swa_pool_pages = 8;
  cfg.global_pool_pages = 16;
  cfg.allocate_data_backing = false;  // Backed externally by UmaSlabArena!

  const size_t page_bytes = cfg.page_bytes_per_plane();

  UmaSlabArenaConfig acfg{};
  acfg.slab_bytes = 64 * 1024;
  acfg.max_total_bytes = 256 * 1024;
  acfg.alignment = 256;
  acfg.coherent_uma = true;
  UmaSlabArena arena(acfg, make_kfd_uma_ops(rt));

  auto glob_k = arena.allocate(cfg.global_pool_pages * page_bytes);
  auto glob_v = arena.allocate(cfg.global_pool_pages * page_bytes);
  auto swa_k = arena.allocate(cfg.swa_pool_pages * page_bytes);
  auto swa_v = arena.allocate(cfg.swa_pool_pages * page_bytes);
  assert(glob_k && glob_v && swa_k && swa_v);
  const size_t slabs_before = arena.stats().slabs_allocated;
  const size_t reserved_before = arena.stats().bytes_reserved;

  VellumPagedKvManager kv(cfg);
  assert(kv.alloc_slot(0, 512, 10, err));
  assert(kv.alloc_slot(1, 512, 11, err));
  assert(kv.advance_tokens(0, 128, err));  // 4 global pages (0..3)
  assert(kv.advance_tokens(1, 192, err));  // 6 global pages (4..9)

  // Write deterministic patterns into coherent UMA slices via host_bytes().
  for (int32_t v = 0; v < cfg.n_global_visits; ++v) {
    for (int32_t lp = 0; lp < 3; ++lp) {
      const int32_t phys = kv.global_physical_page(1, v, lp * cfg.page_tokens);
      const size_t off = static_cast<size_t>(phys) * page_bytes;
      std::memset(glob_k->host_bytes() + off, static_cast<int>(0x20 + v * 10 + lp), page_bytes);
      std::memset(glob_v->host_bytes() + off, static_cast<int>(0x70 + v * 10 + lp), page_bytes);
    }
  }
  for (int32_t lp = 0; lp < cfg.swa_pages_per_slot(); ++lp) {
    const int32_t phys = kv.swa_physical_page(1, 0, lp * cfg.page_tokens);
    const size_t off = static_cast<size_t>(phys) * page_bytes;
    std::memset(swa_k->host_bytes() + off, static_cast<int>(0xA0 + lp), page_bytes);
    std::memset(swa_v->host_bytes() + off, static_cast<int>(0xB0 + lp), page_bytes);
  }

  // Free slot 0 to create holes, then repack via UMA KvPageMoveFn + KvPageZeroFn.
  kv.free_slot(0);

  auto move_fn = [&](KvPoolKind pool,
                     uint32_t dst_id,
                     uint32_t src_id,
                     size_t bytes_per_plane,
                     std::string& /*cb_err*/) -> bool {
    assert(bytes_per_plane == page_bytes);
    auto& k_sl = (pool == KvPoolKind::Global) ? *glob_k : *swa_k;
    auto& v_sl = (pool == KvPoolKind::Global) ? *glob_v : *swa_v;
    std::memcpy(k_sl.host_bytes() + dst_id * bytes_per_plane,
                k_sl.host_bytes() + src_id * bytes_per_plane,
                bytes_per_plane);
    std::memcpy(v_sl.host_bytes() + dst_id * bytes_per_plane,
                v_sl.host_bytes() + src_id * bytes_per_plane,
                bytes_per_plane);
    return true;
  };
  auto zero_fn = [&](KvPoolKind pool,
                     uint32_t page_id,
                     size_t bytes_per_plane,
                     std::string& /*cb_err*/) -> bool {
    auto& k_sl = (pool == KvPoolKind::Global) ? *glob_k : *swa_k;
    auto& v_sl = (pool == KvPoolKind::Global) ? *glob_v : *swa_v;
    std::memset(k_sl.host_bytes() + page_id * bytes_per_plane, 0, bytes_per_plane);
    std::memset(v_sl.host_bytes() + page_id * bytes_per_plane, 0, bytes_per_plane);
    return true;
  };

  KvRepackReceipt rcpt{};
  assert(kv.compact_kv_pages(rcpt, err, move_fn, zero_fn));
  assert(rcpt.changed);
  assert(rcpt.slabs_freed == 0);
  // Zero slab free/realloc verified!
  assert(arena.stats().slabs_allocated == slabs_before);
  assert(arena.stats().bytes_reserved == reserved_before);

  // Verify coherent UMA data moved bit-exact and vacated pages are zeroed.
  for (int32_t v = 0; v < cfg.n_global_visits; ++v) {
    for (int32_t lp = 0; lp < 3; ++lp) {
      const int32_t phys = kv.global_physical_page(1, v, lp * cfg.page_tokens);
      assert(phys >= 0 && phys < 6);
      const size_t off = static_cast<size_t>(phys) * page_bytes;
      for (size_t b = 0; b < page_bytes; ++b) {
        assert(glob_k->host_bytes()[off + b] == static_cast<uint8_t>(0x20 + v * 10 + lp));
        assert(glob_v->host_bytes()[off + b] == static_cast<uint8_t>(0x70 + v * 10 + lp));
      }
    }
  }
  for (uint32_t p = 6; p < cfg.global_pool_pages; ++p) {
    const size_t off = static_cast<size_t>(p) * page_bytes;
    for (size_t b = 0; b < page_bytes; ++b) {
      assert(glob_k->host_bytes()[off + b] == 0u);
      assert(glob_v->host_bytes()[off + b] == 0u);
    }
  }
  for (int32_t lp = 0; lp < cfg.swa_pages_per_slot(); ++lp) {
    const int32_t phys = kv.swa_physical_page(1, 0, lp * cfg.page_tokens);
    assert(phys >= 0 && phys < 2);
    const size_t off = static_cast<size_t>(phys) * page_bytes;
    for (size_t b = 0; b < page_bytes; ++b) {
      assert(swa_k->host_bytes()[off + b] == static_cast<uint8_t>(0xA0 + lp));
      assert(swa_v->host_bytes()[off + b] == static_cast<uint8_t>(0xB0 + lp));
    }
  }

  // Test mid-repack move failure preserves page-table & free-list consistency.
  assert(kv.alloc_slot(0, 512, 20, err));
  assert(kv.advance_tokens(0, 128, err));  // takes pages 6..9
  assert(kv.alloc_slot(2, 512, 21, err));
  assert(kv.advance_tokens(2, 128, err));  // takes pages 10..13
  kv.free_slot(0);                         // frees pages 6..9

  size_t moves_before_fail = 0;
  auto failing_move_fn = [&](KvPoolKind pool,
                             uint32_t dst_id,
                             uint32_t src_id,
                             size_t bytes_per_plane,
                             std::string& cb_err) -> bool {
    if (moves_before_fail == 2u) {
      cb_err = "injected copy failure";
      return false;
    }
    ++moves_before_fail;
    return move_fn(pool, dst_id, src_id, bytes_per_plane, cb_err);
  };
  KvRepackReceipt fail_rcpt{};
  const uint64_t gen_pre_fail = kv.ptr_gen();
  assert(!kv.compact_kv_pages(fail_rcpt, err, failing_move_fn, zero_fn));
  assert(err == "injected copy failure");
  assert(fail_rcpt.pages_moved == 2u);
  assert(fail_rcpt.changed);
  assert(kv.ptr_gen() == gen_pre_fail + 1u);
  assert(kv.global_free_pages() == cfg.global_pool_pages - 10u);

  // Subsequent recovery repack finishes cleanly with zero lost pages!
  KvRepackReceipt rec_rcpt{};
  assert(kv.compact_kv_pages(rec_rcpt, err, move_fn, zero_fn));
  assert(kv.global_free_pages() == cfg.global_pool_pages - 10u);

  arena.release_all();
  rt.shutdown();
  assert(mock.bos.empty());
  assert(mock.va_reservations.empty());
}

void test_uma_120gib_budget_and_shared_500k_elastic_kv_lru_eviction() {
  static_assert(kDefaultMaxUmaBytes == 96ull * 1024ull * 1024ull * 1024ull);
  static_assert(kMaxUmaArenaBytes == 120ull * 1024ull * 1024ull * 1024ull);
  UmaSlabArenaConfig default_cfg{};
  assert(default_cfg.max_total_bytes == kDefaultMaxUmaBytes);
  assert(compute_uma_arena_budget_bytes(128ull * 1024ull * 1024ull * 1024ull) ==
         120ull * 1024ull * 1024ull * 1024ull);
  assert(compute_uma_arena_budget_bytes(64ull * 1024ull * 1024ull * 1024ull) ==
         56ull * 1024ull * 1024ull * 1024ull);
  assert(compute_uma_arena_budget_bytes(4ull * 1024ull * 1024ull * 1024ull) == 0u);

  uintptr_t next_va = 0x100000000ull;
  UmaSlabArenaConfig big_cfg{};
  big_cfg.slab_bytes = 32ull * 1024ull * 1024ull * 1024ull;
  big_cfg.max_total_bytes = kMaxUmaArenaBytes;
  UmaMemoryOps virtual_ops{};
  virtual_ops.alloc = [&](size_t bytes, size_t align, bool coherent) -> UmaBuffer {
    void* dev_p = reinterpret_cast<void*>(next_va);
    next_va += bytes;
    return UmaBuffer{nullptr, dev_p, bytes, align, coherent};
  };
  virtual_ops.free = [](UmaBuffer& buf) noexcept { buf = {}; };

  UmaSlabArena big_arena(big_cfg, virtual_ops);
  const auto a100 = big_arena.allocate(100ull * 1024ull * 1024ull * 1024ull);
  assert(a100.has_value() && a100->valid);
  assert(big_arena.stats().bytes_live == 100ull * 1024ull * 1024ull * 1024ull);
  const auto a19 = big_arena.allocate(19ull * 1024ull * 1024ull * 1024ull);
  assert(a19.has_value() && a19->valid);
  const auto over = big_arena.allocate(2ull * 1024ull * 1024ull * 1024ull);
  assert(!over.has_value());
  assert(big_arena.stats().exhaustion_failures == 1u);

  PagedKvConfig kv_cfg{};
  kv_cfg.max_slots = 4;
  kv_cfg.n_swa_visits = 20;
  kv_cfg.n_global_visits = 8;
  kv_cfg.swa_ring_tokens = 2048;
  kv_cfg.page_tokens = 64;
  kv_cfg.n_kv_heads = 8;
  kv_cfg.head_dim = 128;
  kv_cfg.max_global_ctx = 499968;
  kv_cfg.swa_pool_pages = 4u * 20u * 32u;
  kv_cfg.global_pool_pages = kv_cfg.elastic_global_pool_pages_for_tokens(499968);
  kv_cfg.global_kv_quant = kps::keel::tq_kv::VellumKvQuantMode::TQ4;
  kv_cfg.allocate_data_backing = false;

  assert(kv_cfg.global_pool_pages == 7812u * 8u);
  assert(kv_cfg.shared_global_token_capacity() == 499968);
  // Unified TQ4 page geometry: 64 bytes/head payload + 2 bytes/head FP16 scale!
  assert(kv_cfg.global_page_payload_bytes_per_plane() == 64u * 8u * 64u);
  assert(kv_cfg.global_scale_page_bytes_per_plane() == 64u * 8u * 2u);

  VellumPagedKvManager kv(kv_cfg);
  std::string err;
  assert(kv.alloc_slot(0, 499968, 1001, err));
  assert(kv.alloc_slot(1, 499968, 1002, err));
  assert(kv.alloc_slot(2, 499968, 1003, err));
  assert(kv.alloc_slot(3, 499968, 1004, err));

  assert(kv.advance_tokens(0, 150016, err));
  assert(kv.advance_tokens(1, 150016, err));
  assert(kv.advance_tokens(2, 150016, err));
  assert(kv.advance_tokens(3, 20032, err));

  assert(kv.park_slot(1, 10));
  assert(kv.park_slot(0, 20));
  assert(kv.park_slot(2, 30));
  assert(kv.is_slot_parked(1) && kv.is_slot_parked(0) && kv.is_slot_parked(2) && !kv.is_slot_parked(3));

  assert(!kv.ensure_global_capacity(3, 100032, err, /*evict_parked=*/false));
  assert(!err.empty());
  assert(kv.slot_state(1).allocated && kv.slot_state(0).allocated && kv.slot_state(2).allocated);

  std::vector<int32_t> evicted;
  assert(kv.advance_tokens(3, 100032, err, /*evict_parked=*/true, &evicted));
  assert(evicted.size() == 1u && evicted[0] == 1);
  assert(!kv.slot_state(1).allocated);
  assert(kv.slot_state(0).allocated && kv.slot_state(2).allocated);

  assert(kv.unpark_slot(0));
  assert(kv.unpark_slot(2));
  evicted.clear();
  assert(!kv.ensure_global_capacity(3, 300000, err, /*evict_parked=*/true, &evicted));
  assert(!err.empty());
  assert(evicted.empty());

  assert(kv.park_slot(2, 40));
  assert(kv.park_slot(0, 50));
  int32_t reuse_slot = -1;
  assert(kv.evict_lru_parked_slot(reuse_slot, err, /*exclude_slot=*/3, /*new_scope_id=*/2000));
  assert(reuse_slot == 2);
  assert(kv.verify_scope(2, 2000));
  assert(!kv.is_slot_parked(2));
  assert(kv.slot_state(2).seq_len == 0);
}

void test_banded_visit_lifecycle() {
  PagedKvConfig cfg{};
  cfg.max_slots = 2;
  cfg.n_swa_visits = 1;
  cfg.n_global_visits = 2;
  cfg.global_pool_pages = 8;
  cfg.max_global_ctx = 256;
  cfg.page_tokens = 64;
  std::array<bool, 8> live{};
  int fail = -1;
  cfg.acquire_global = [&](uint32_t page, std::string&) {
    assert(page < live.size() && !live[page]);
    if (int(page) == fail) return false;
    return live[page] = true;
  };
  cfg.release_global = [&](uint32_t page) {
    assert(page < live.size() && live[page]);
    live[page] = false;
  };
  auto resident = [&] { return std::count(live.begin(), live.end(), true); };
  VellumPagedKvManager kv(cfg);
  std::string err;
  assert(kv.alloc_slot(0, 256, 100, err) && kv.alloc_slot(1, 256, 101, err));
  assert(resident() == 0);
  fail = 3;
  assert(!kv.advance_tokens(0, 65, err));
  assert(resident() == 0 && kv.global_free_pages() == 8 && kv.slot_state(0).seq_len == 0);
  fail = -1;
  assert(kv.advance_tokens(0, 65, err) && kv.advance_tokens(1, 64, err));
  assert(resident() == 6);
  kv.free_slot(0);
  assert(resident() == 2);
  KvRepackReceipt receipt{};
  auto move = [&](KvPoolKind, uint32_t dst, uint32_t src, size_t, std::string&) {
    assert(live[dst] && live[src]);
    return true;
  };
  assert(!kv.compact_kv_pages(receipt, err, [](auto&&...) { return false; }, {}, false));
  assert(resident() == 2);
  assert(kv.compact_kv_pages(receipt, err, move, {}, false));
  assert(resident() == 2 && live[0] && live[1]);
  assert(kv.advance_tokens(1, 65, err) && resident() == 4);
  assert(kv.rollback_slot(1, 64, err) && resident() == 2);
  assert(kv.reset_slot_for_scope(1, 102, err) && resident() == 0);
}

// Random lives of one slot, on the real page book. Every ring cell remembers which row was last written there, so
// what the book says of a cut is held against what the ring holds: never whole when a row is gone, never gone when whole.
void test_a_page_knows_which_ring_rows_it_still_holds() {
  constexpr int32_t kRing = 128, kWindow = 64;
  PagedKvConfig cfg{};
  cfg.max_slots = 1;
  cfg.n_swa_visits = 1;
  cfg.n_global_visits = 1;
  cfg.swa_ring_tokens = kRing;
  cfg.page_tokens = 64;
  cfg.n_kv_heads = 1;
  cfg.head_dim = 1;
  cfg.max_global_ctx = 1024;
  cfg.swa_pool_pages = 2;
  cfg.global_pool_pages = 16;
  cfg.allocate_data_backing = true;
  VellumPagedKvManager kv(cfg);
  std::string err;
  uint64_t scope = 1;
  assert(kv.alloc_slot(0, 1024, scope, err));

  std::mt19937 rng(20261227u);
  const auto below = [&](int32_t n) { return static_cast<int32_t>(rng() % static_cast<uint32_t>(std::max(1, n))); };
  std::vector<uint32_t> page;  // the row this page wrote at each position
  uint32_t serial = 0;
  const auto cell = [&](int32_t pos) {
    return static_cast<uint32_t>(*kv.swa_token_ptr(0, 0, pos, false)) |
           static_cast<uint32_t>(*kv.swa_token_ptr(0, 0, pos, true)) << 16;
  };
  const auto write = [&](int32_t pos, uint32_t row) {
    *kv.swa_token_ptr(0, 0, pos, false) = static_cast<uint16_t>(row & 0xffffu);
    *kv.swa_token_ptr(0, 0, pos, true) = static_cast<uint16_t>(row >> 16);
  };
  const auto holds = [&](int32_t keep) {
    for (int32_t p = std::max(0, keep - kWindow); p < keep; ++p) {
      if (cell(p) != page[static_cast<size_t>(p)]) return false;
    }
    return true;
  };
  int32_t cuts = 0, gone = 0, gone_unseen_by_length = 0, restored = 0;
  std::vector<uint32_t> sealed;
  int32_t seal = 0;
  for (int32_t step = 0; step < 200000; ++step) {
    const int32_t len = static_cast<int32_t>(page.size());
    const int32_t what = below(100);
    if (what < 55 && len < 900) {  // rows are read, or drafted and partly thrown away
      const int32_t rows = 1 + below(what < 30 ? kRing - kWindow : 8), kept = what < 45 ? rows : below(rows + 1);
      assert(kv.advance_tokens(0, len + rows, err));
      for (int32_t i = 0; i < rows; ++i) {
        write(len + i, ++serial);
        if (i < kept) page.push_back(serial);
      }
      if (kept < rows) assert(kv.rollback_slot(0, len + kept, err));
    } else if (what < 60) {  // the window before here is set aside
      if (len > 0 && holds(len)) {
        seal = len;
        sealed.assign(page.end() - std::min(len, kWindow), page.end());
      }
    } else if (what < 65) {  // and put back
      if (seal > 0 && seal <= len && std::equal(sealed.begin(), sealed.end(),
                                                page.begin() + seal - static_cast<int32_t>(sealed.size()))) {
        assert(kv.rollback_slot(0, seal, err));
        page.resize(static_cast<size_t>(seal));
        const int32_t first = seal - static_cast<int32_t>(sealed.size());
        for (int32_t i = 0; i < static_cast<int32_t>(sealed.size()); ++i) write(first + i, sealed[static_cast<size_t>(i)]);
        kv.swa_put_back(0, seal, kWindow);
        ++restored;
      }
    } else if (what < 67) {
      assert(kv.reset_slot_for_scope(0, ++scope, err));
      page.clear();
      seal = 0;
    } else {  // a later request keeps only a part
      const int32_t keep = below(len + 1);
      const bool whole = kv.slot_state(0).swa.whole_at(keep, kWindow);
      assert(whole == holds(keep));
      ++cuts;
      gone += !whole;
      gone_unseen_by_length += !whole && len - keep <= kRing - kWindow;
      if (!whole) continue;
      assert(kv.rollback_slot(0, keep, err));
      page.resize(static_cast<size_t>(keep));
      if (keep == 0) seal = 0;
    }
  }
  assert(cuts > 10000 && gone > 1000 && gone_unseen_by_length > 100 && restored > 100);
  std::printf("ring rows: %d cuts asked, %d refused, %d of them the page's length alone would have let through, %d windows put back\n",
              cuts, gone, gone_unseen_by_length, restored);
}

}  // namespace

int main() {
  test_a_page_knows_which_ring_rows_it_still_holds();
  test_banded_visit_lifecycle();
  test_uma_slab_arena_budget_exhaustion_and_reuse();
  test_paged_kv_4slot_and_8slot_1m_and_swa_wraparound();
  test_shortconv_history_snapshot_commit_and_wipe();
  test_graph_cache_slot_permutation_invariance_and_ptr_gen();
  test_make_kfd_uma_ops_and_zero_leaks();
  test_paged_kv_in_place_repack_data_backed_and_idempotent();
  test_paged_kv_repack_over_kfd_uma_slabs_and_error_safety();
  test_uma_120gib_budget_and_shared_500k_elastic_kv_lru_eviction();
  std::puts("vellum_hip_arena_test: ALL PASS");
  return 0;
}
