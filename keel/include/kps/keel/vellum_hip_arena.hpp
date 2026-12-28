// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Clean-Room Vellum HIP UMA Slab Arena, Paged KV Manager,
// BF16 ShortConv History Pool, and Slot-Permutation-Invariant Graph Cache.
//
// Host-testable with injectable memory/graph hooks (zero ROCm SDK required for
// host ASan+UBSan verification; optional HIP UMA hooks enabled when compiled
// with __HIP_PLATFORM_AMD__).

#pragma once

#include "kps/keel/vellum_hip_backend.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if !defined(VELLUM_DEVICE_KERNELS_ONLY)
#include "kps/keel/catalyst_aql_runtime.hpp"
#include "kps/keel/catalyst_cuda_runtime.hpp"
#if defined(ANNUL_HAS_CATALYST_METAL)
#include "kps/keel/catalyst_metal_runtime.hpp"
#endif
#include <mutex>
#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime_api.h>
#endif
#endif

namespace kps::keel::hip_arena {

inline constexpr size_t kDefaultUmaSlabBytes = 256ull * 1024ull * 1024ull;
inline constexpr size_t kDefaultUmaAlign = 256u;
inline constexpr int32_t kDefaultKvPageTokens = 64;
inline constexpr int32_t kDefaultSwaVisits = 40;
inline constexpr int32_t kDefaultGlobalVisits = 8;
inline constexpr int32_t kDefaultSwaRingTokens = 1088;  // 17 pages x 64 tokens
inline constexpr int32_t kDefaultMaxGlobalCtx = 1048576;
inline constexpr int32_t kShortConvHistoryTaps = 3;

[[nodiscard]] constexpr size_t align_up(size_t value, size_t alignment) noexcept {
  if (alignment <= 1u) return value;
  const size_t mask = alignment - 1u;
  return (value + mask) & ~mask;
}

// ---------------------------------------------------------------------------
// 1. Injectable UMA Memory Operations & 256 MiB Coherent Slab Arena
// ---------------------------------------------------------------------------

struct UmaBuffer {
  void* host_ptr = nullptr;
  void* dev_ptr = nullptr;
  size_t bytes = 0;
  size_t alignment = kDefaultUmaAlign;
  bool coherent_uma = false;

  [[nodiscard]] constexpr bool valid() const noexcept {
    return dev_ptr != nullptr && bytes > 0;
  }
};

struct UmaMemoryOps {
  std::function<UmaBuffer(size_t bytes, size_t alignment, bool coherent_uma)> alloc;
  std::function<void(UmaBuffer&)> free;
  std::function<void(UmaBuffer&, int value, size_t bytes)> memset_fn;
};

[[nodiscard]] inline UmaMemoryOps make_host_uma_ops() {
  UmaMemoryOps ops{};
  ops.alloc = [](size_t bytes, size_t alignment, bool coherent_uma) -> UmaBuffer {
    if (bytes == 0) return {};
    const size_t eff_align = std::max<size_t>(alignment, alignof(std::max_align_t));
    const size_t padded = align_up(bytes, eff_align);
    void* ptr = ::operator new(padded, std::align_val_t{eff_align}, std::nothrow);
    if (!ptr) return {};
    std::memset(ptr, 0, padded);
    return UmaBuffer{ptr, ptr, padded, eff_align, coherent_uma};
  };
  ops.free = [](UmaBuffer& buf) {
    if (buf.host_ptr) {
      ::operator delete(buf.host_ptr, std::align_val_t{buf.alignment});
    }
    buf = {};
  };
  ops.memset_fn = [](UmaBuffer& buf, int value, size_t bytes) {
    if (!buf.host_ptr || bytes == 0) return;
    std::memset(buf.host_ptr, value, std::min(bytes, buf.bytes));
  };
  return ops;
}

#if !defined(VELLUM_DEVICE_KERNELS_ONLY)
// Clean-room /dev/kfd coherent zero-copy UMA allocator ops (host_ptr == dev_ptr).
[[nodiscard]] inline UmaMemoryOps make_kfd_uma_ops(catalyst::KfdRuntime& rt) {
  struct KfdUmaRegistry {
    std::mutex mu;
    std::unordered_map<void*, catalyst::KfdBuffer> buffers;
  };
  auto registry = std::make_shared<KfdUmaRegistry>();

  UmaMemoryOps ops{};
  ops.alloc = [&rt, registry](size_t bytes, size_t alignment, bool /*coherent_uma*/) -> UmaBuffer {
    if (bytes == 0 || !rt.is_initialized()) return {};
    const size_t eff_align = std::max<size_t>(alignment, kDefaultUmaAlign);
    const size_t padded = align_up(bytes, eff_align);
    catalyst::KfdBuffer kbuf{};
    std::string err;
    if (!rt.alloc_coherent_uma(padded, eff_align, kbuf, err)) {
      return {};
    }
    if (!kbuf.valid() || kbuf.cpu_ptr == nullptr) {
      rt.free_buffer(kbuf);
      return {};
    }
    void* const dev_ptr = reinterpret_cast<void*>(kbuf.va);
    {
      std::lock_guard<std::mutex> lock(registry->mu);
      registry->buffers.emplace(dev_ptr, kbuf);
    }
    return UmaBuffer{kbuf.cpu_ptr, dev_ptr, kbuf.size, eff_align, true};
  };
  ops.free = [&rt, registry](UmaBuffer& buf) {
    void* const key = buf.dev_ptr ? buf.dev_ptr : buf.host_ptr;
    if (key != nullptr) {
      catalyst::KfdBuffer kbuf{};
      bool found = false;
      {
        std::lock_guard<std::mutex> lock(registry->mu);
        auto it = registry->buffers.find(key);
        if (it != registry->buffers.end()) {
          kbuf = it->second;
          registry->buffers.erase(it);
          found = true;
        }
      }
      if (found) {
        rt.free_buffer(kbuf);
      }
    }
    buf = {};
  };
  ops.memset_fn = [](UmaBuffer& buf, int value, size_t bytes) {
    if (!buf.host_ptr || bytes == 0) return;
    std::memset(buf.host_ptr, value, std::min(bytes, buf.bytes));
  };
  return ops;
}

[[nodiscard]] inline UmaMemoryOps make_cuda_device_ops(catalyst_cuda::CudaRuntime& rt) {
  struct CudaBufRegistry {
    std::mutex mu;
    std::unordered_map<void*, catalyst_cuda::CudaDeviceBuffer> buffers;
  };
  auto registry = std::make_shared<CudaBufRegistry>();

  UmaMemoryOps ops{};
  ops.alloc = [&rt, registry](size_t bytes, size_t alignment, bool /*coherent_uma*/) -> UmaBuffer {
    if (bytes == 0 || !rt.is_initialized()) return {};
    const size_t eff_align = std::max<size_t>(alignment, kDefaultUmaAlign);
    const size_t padded = align_up(bytes, eff_align);
    catalyst_cuda::CudaDeviceBuffer cbuf{};
    std::string err;
    if (!rt.alloc_device(padded, cbuf, err)) {
      return {};
    }
    void* const dev_ptr = cbuf.dev_void_ptr();
    {
      std::lock_guard<std::mutex> lock(registry->mu);
      registry->buffers.emplace(dev_ptr, cbuf);
    }
    return UmaBuffer{nullptr, dev_ptr, cbuf.size, eff_align, false};
  };
  ops.free = [&rt, registry](UmaBuffer& buf) {
    if (buf.dev_ptr != nullptr) {
      catalyst_cuda::CudaDeviceBuffer cbuf{};
      bool found = false;
      {
        std::lock_guard<std::mutex> lock(registry->mu);
        auto it = registry->buffers.find(buf.dev_ptr);
        if (it != registry->buffers.end()) {
          cbuf = it->second;
          registry->buffers.erase(it);
          found = true;
        }
      }
      if (found) {
        rt.free_device(cbuf);
      }
    }
    buf = {};
  };
  ops.memset_fn = [&rt](UmaBuffer& buf, int value, size_t bytes) {
    if (!buf.dev_ptr || bytes == 0 || !rt.is_initialized()) return;
    std::string err;
    (void)rt.memset_d8(buf.dev_ptr, static_cast<uint8_t>(value), std::min(bytes, buf.bytes), err);
  };
  return ops;
}
#if defined(ANNUL_HAS_CATALYST_METAL)
// Clean-room Apple Silicon Metal zero-copy UMA allocator ops (host_ptr = contents,
// dev_ptr = MTLBuffer.gpuAddress).
[[nodiscard]] inline UmaMemoryOps make_metal_uma_ops(catalyst_metal::MetalDevice& dev) {
  struct MetalBufRegistry {
    std::mutex mu;
    std::unordered_map<void*, catalyst_metal::MetalUmaAlloc> buffers;
  };
  auto registry = std::make_shared<MetalBufRegistry>();

  UmaMemoryOps ops{};
  ops.alloc = [&dev, registry](size_t bytes, size_t alignment, bool /*coherent_uma*/) -> UmaBuffer {
    if (bytes == 0 || !dev.is_initialized()) return {};
    const size_t eff_align = std::max<size_t>(alignment, kDefaultUmaAlign);
    const size_t padded = align_up(bytes, eff_align);
    catalyst_metal::MetalUmaAlloc mbuf{};
    std::string err;
    if (!dev.alloc_shared(padded, mbuf, err)) {
      return {};
    }
    if (!mbuf.valid()) {
      dev.free_shared(mbuf);
      return {};
    }
    void* const key = mbuf.dev_ptr;
    {
      std::lock_guard<std::mutex> lock(registry->mu);
      registry->buffers.emplace(key, mbuf);
    }
    return UmaBuffer{mbuf.host_ptr, mbuf.dev_ptr, mbuf.size, eff_align, true};
  };
  ops.free = [&dev, registry](UmaBuffer& buf) {
    void* const key = buf.dev_ptr ? buf.dev_ptr : buf.host_ptr;
    if (key != nullptr) {
      catalyst_metal::MetalUmaAlloc mbuf{};
      bool found = false;
      {
        std::lock_guard<std::mutex> lock(registry->mu);
        auto it = registry->buffers.find(key);
        if (it != registry->buffers.end()) {
          mbuf = it->second;
          registry->buffers.erase(it);
          found = true;
        }
      }
      if (found) {
        dev.free_shared(mbuf);
      }
    }
    buf = {};
  };
  ops.memset_fn = [](UmaBuffer& buf, int value, size_t bytes) {
    if (!buf.host_ptr || bytes == 0) return;
    std::memset(buf.host_ptr, value, std::min(bytes, buf.bytes));
  };
  return ops;
}
#endif
#endif

#if defined(__HIP_PLATFORM_AMD__) && !defined(VELLUM_DEVICE_KERNELS_ONLY)
[[nodiscard]] inline UmaMemoryOps make_hip_uma_ops() {
  UmaMemoryOps ops{};
  ops.alloc = [](size_t bytes, size_t alignment, bool coherent_uma) -> UmaBuffer {
    if (bytes == 0) return {};
    const size_t padded = align_up(bytes, std::max<size_t>(alignment, kDefaultUmaAlign));
    void* host_p = nullptr;
    void* dev_p = nullptr;
    if (coherent_uma) {
      const hipError_t e = hipHostMalloc(
          &host_p, padded, hipHostMallocMapped | hipHostMallocCoherent);
      if (e != hipSuccess || !host_p) return {};
      if (hipHostGetDevicePointer(&dev_p, host_p, 0) != hipSuccess) {
        (void)hipHostFree(host_p);
        return {};
      }
      return UmaBuffer{host_p, dev_p, padded, alignment, true};
    }
    if (hipMalloc(&dev_p, padded) != hipSuccess || !dev_p) return {};
    return UmaBuffer{nullptr, dev_p, padded, alignment, false};
  };
  ops.free = [](UmaBuffer& buf) {
    if (buf.coherent_uma && buf.host_ptr) {
      (void)hipHostFree(buf.host_ptr);
    } else if (buf.dev_ptr) {
      (void)hipFree(buf.dev_ptr);
    }
    buf = {};
  };
  ops.memset_fn = [](UmaBuffer& buf, int value, size_t bytes) {
    if (bytes == 0) return;
    const size_t n = std::min(bytes, buf.bytes);
    if (buf.coherent_uma && buf.host_ptr) {
      std::memset(buf.host_ptr, value, n);
    } else if (buf.dev_ptr) {
      (void)hipMemset(buf.dev_ptr, value, n);
    }
  };
  return ops;
}
#endif

struct UmaSlice {
  uint32_t slab_index = 0;
  size_t offset = 0;
  size_t bytes = 0;
  void* host_ptr = nullptr;
  void* dev_ptr = nullptr;
  bool valid = false;

  [[nodiscard]] uint8_t* host_bytes() const noexcept {
    return static_cast<uint8_t*>(host_ptr);
  }
};

inline constexpr size_t kDefaultMaxUmaBytes = 96ull * 1024ull * 1024ull * 1024ull;
inline constexpr size_t kMaxUmaArenaBytes = 120ull * 1024ull * 1024ull * 1024ull;

struct UmaSlabArenaConfig {
  size_t slab_bytes = kDefaultUmaSlabBytes;
  size_t max_total_bytes = kDefaultMaxUmaBytes;
  size_t alignment = kDefaultUmaAlign;
  bool coherent_uma = true;
};

[[nodiscard]] constexpr size_t compute_uma_arena_budget_bytes(
    uint64_t total_gtt_bytes,
    size_t os_reserve_bytes = 8ull * 1024ull * 1024ull * 1024ull,
    size_t cap_bytes = kMaxUmaArenaBytes) noexcept {
  if (total_gtt_bytes <= static_cast<uint64_t>(os_reserve_bytes)) return 0u;
  const uint64_t avail = total_gtt_bytes - static_cast<uint64_t>(os_reserve_bytes);
  return static_cast<size_t>(
      avail < static_cast<uint64_t>(cap_bytes) ? avail : static_cast<uint64_t>(cap_bytes));
}

struct UmaSlabStats {
  size_t slabs_allocated = 0;
  size_t bytes_reserved = 0;
  size_t bytes_live = 0;
  size_t bytes_free_pooled = 0;
  uint64_t alloc_calls = 0;
  uint64_t reuse_hits = 0;
  uint64_t exhaustion_failures = 0;
};

// Coherent UMA slab allocator with budget enforcement and released-slice reuse.
class UmaSlabArena {
 public:
  explicit UmaSlabArena(UmaSlabArenaConfig cfg = {}, UmaMemoryOps ops = make_host_uma_ops())
      : cfg_(cfg), ops_(std::move(ops)) {
    if (cfg_.alignment == 0) cfg_.alignment = kDefaultUmaAlign;
    if (cfg_.slab_bytes < cfg_.alignment) cfg_.slab_bytes = cfg_.alignment;
  }

  ~UmaSlabArena() { release_all(); }

  UmaSlabArena(const UmaSlabArena&) = delete;
  UmaSlabArena& operator=(const UmaSlabArena&) = delete;

  [[nodiscard]] std::optional<UmaSlice> allocate(size_t bytes, size_t alignment = 0) {
    ++stats_.alloc_calls;
    if (bytes == 0) return std::nullopt;
    const size_t align = std::max<size_t>(alignment ? alignment : cfg_.alignment, cfg_.alignment);
    const size_t need = align_up(bytes, align);

    // 1. Reuse from free list (first-fit honoring alignment, splitting remainder if large).
    for (size_t i = 0; i < free_slices_.size(); ++i) {
      const UmaSlice cand = free_slices_[i];
      const size_t aligned_off = align_up(cand.offset, align);
      const size_t pad = aligned_off - cand.offset;
      if (cand.bytes >= pad + need) {
        free_slices_.erase(free_slices_.begin() + static_cast<ptrdiff_t>(i));
        stats_.bytes_free_pooled -= cand.bytes;

        const auto& slab = slabs_[cand.slab_index];
        UmaSlice out{};
        out.slab_index = cand.slab_index;
        out.offset = aligned_off;
        out.bytes = need;
        out.host_ptr = slab.buf.host_ptr
                           ? static_cast<uint8_t*>(slab.buf.host_ptr) + aligned_off
                           : nullptr;
        out.dev_ptr = static_cast<uint8_t*>(slab.buf.dev_ptr) + aligned_off;
        out.valid = true;

        const size_t tail_off = aligned_off + need;
        const size_t tail_bytes = (cand.offset + cand.bytes) - tail_off;
        if (tail_bytes >= cfg_.alignment) {
          UmaSlice tail{};
          tail.slab_index = cand.slab_index;
          tail.offset = tail_off;
          tail.bytes = tail_bytes;
          tail.host_ptr = slab.buf.host_ptr
                              ? static_cast<uint8_t*>(slab.buf.host_ptr) + tail_off
                              : nullptr;
          tail.dev_ptr = static_cast<uint8_t*>(slab.buf.dev_ptr) + tail_off;
          tail.valid = true;
          free_slices_.push_back(tail);
          stats_.bytes_free_pooled += tail_bytes;
        }
        stats_.bytes_live += need;
        ++stats_.reuse_hits;
        return out;
      }
    }

    // 2. Bump-allocate from an existing slab with sufficient headroom.
    for (size_t s = 0; s < slabs_.size(); ++s) {
      auto& slab = slabs_[s];
      const size_t aligned_off = align_up(slab.used, align);
      if (aligned_off + need <= slab.buf.bytes) {
        slab.used = aligned_off + need;
        UmaSlice out{};
        out.slab_index = static_cast<uint32_t>(s);
        out.offset = aligned_off;
        out.bytes = need;
        out.host_ptr = slab.buf.host_ptr
                           ? static_cast<uint8_t*>(slab.buf.host_ptr) + aligned_off
                           : nullptr;
        out.dev_ptr = static_cast<uint8_t*>(slab.buf.dev_ptr) + aligned_off;
        out.valid = true;
        stats_.bytes_live += need;
        return out;
      }
    }

    // 3. Allocate a new slab within max_total_bytes budget.
    if (stats_.bytes_reserved >= cfg_.max_total_bytes) {
      ++stats_.exhaustion_failures;
      return std::nullopt;
    }
    const size_t remaining_budget = cfg_.max_total_bytes - stats_.bytes_reserved;
    if (need > remaining_budget) {
      ++stats_.exhaustion_failures;
      return std::nullopt;
    }
    size_t slab_req = std::max(cfg_.slab_bytes, need);
    if (slab_req > remaining_budget) {
      slab_req = align_up(need, align);
      if (slab_req > remaining_budget) {
        ++stats_.exhaustion_failures;
        return std::nullopt;
      }
    }

    UmaBuffer buf = ops_.alloc(slab_req, align, cfg_.coherent_uma);
    if (!buf.valid()) {
      ++stats_.exhaustion_failures;
      return std::nullopt;
    }

    const uint32_t idx = static_cast<uint32_t>(slabs_.size());
    slabs_.push_back(Slab{buf, need});
    stats_.slabs_allocated = slabs_.size();
    stats_.bytes_reserved += buf.bytes;
    stats_.bytes_live += need;

    UmaSlice out{};
    out.slab_index = idx;
    out.offset = 0;
    out.bytes = need;
    out.host_ptr = buf.host_ptr;
    out.dev_ptr = buf.dev_ptr;
    out.valid = true;
    return out;
  }

  void free(UmaSlice& slice, bool zero_on_free = false) noexcept {
    if (!slice.valid || slice.slab_index >= slabs_.size()) {
      slice = {};
      return;
    }
    if (zero_on_free && slice.host_ptr) {
      std::memset(slice.host_ptr, 0, slice.bytes);
    }
    if (stats_.bytes_live >= slice.bytes) {
      stats_.bytes_live -= slice.bytes;
    } else {
      stats_.bytes_live = 0;
    }
    free_slices_.push_back(slice);
    stats_.bytes_free_pooled += slice.bytes;
    slice = {};
  }

  void release_all() noexcept {
    for (auto& s : slabs_) {
      if (ops_.free) ops_.free(s.buf);
    }
    slabs_.clear();
    free_slices_.clear();
    stats_.slabs_allocated = 0;
    stats_.bytes_reserved = 0;
    stats_.bytes_live = 0;
    stats_.bytes_free_pooled = 0;
  }

  [[nodiscard]] const UmaSlabStats& stats() const noexcept { return stats_; }
  [[nodiscard]] const UmaSlabArenaConfig& config() const noexcept { return cfg_; }

 private:
  struct Slab {
    UmaBuffer buf{};
    size_t used = 0;
  };

  UmaSlabArenaConfig cfg_{};
  UmaMemoryOps ops_{};
  std::vector<Slab> slabs_{};
  std::vector<UmaSlice> free_slices_{};
  UmaSlabStats stats_{};
};

// ---------------------------------------------------------------------------
// 2. 64-Token FP16 Paged KV Manager (40 SWA 1088-pos Rings + 8 Global 1M Pools)
// ---------------------------------------------------------------------------

struct PagedKvConfig {
  int32_t max_slots = 8;
  int32_t n_swa_visits = kDefaultSwaVisits;
  int32_t n_global_visits = kDefaultGlobalVisits;
  int32_t swa_ring_tokens = kDefaultSwaRingTokens;
  int32_t page_tokens = kDefaultKvPageTokens;
  int32_t n_kv_heads = 8;
  int32_t head_dim = 128;
  int32_t max_global_ctx = kDefaultMaxGlobalCtx;
  tq_kv::VellumKvQuantMode global_kv_quant = tq_kv::VellumKvQuantMode::FP16;
  // Physical pool capacities (in pages per plane, shared across all slots and visits).
  uint32_t swa_pool_pages = 4096;
  uint32_t global_pool_pages = 65536;
  // When true, allocate host-accessible FP16 backing arrays for direct read/write testing.
  // When false, manage logical/physical page tables with zero backing allocation (supports
  // 1M-context page-table tests in host memory without multi-GiB RAM).
  bool allocate_data_backing = false;
  // Physical page custody for device arenas with a fixed VA and sparse backing.
  std::function<bool(uint32_t, std::string&)> acquire_global;
  std::function<void(uint32_t)> release_global;

  [[nodiscard]] constexpr int32_t swa_pages_per_slot() const noexcept {
    return (page_tokens > 0) ? (swa_ring_tokens / page_tokens) : 0;
  }
  [[nodiscard]] constexpr uint32_t elastic_global_pool_pages_for_tokens(
      int32_t total_shared_tokens) const noexcept {
    if (total_shared_tokens <= 0 || page_tokens <= 0 || n_global_visits <= 0) return 0u;
    const int64_t logical_pages =
        (static_cast<int64_t>(total_shared_tokens) + page_tokens - 1) / page_tokens;
    return static_cast<uint32_t>(logical_pages * n_global_visits);
  }
  [[nodiscard]] constexpr int32_t shared_global_token_capacity() const noexcept {
    if (page_tokens <= 0 || n_global_visits <= 0) return 0;
    return static_cast<int32_t>(
        (static_cast<int64_t>(global_pool_pages) / n_global_visits) * page_tokens);
  }
  [[nodiscard]] constexpr size_t global_head_payload_bytes() const noexcept {
    return tq_kv::kv_head_payload_bytes(global_kv_quant, head_dim);
  }
  [[nodiscard]] constexpr size_t global_page_payload_bytes_per_plane() const noexcept {
    return static_cast<size_t>(page_tokens) * static_cast<size_t>(n_kv_heads) *
           global_head_payload_bytes();
  }
  [[nodiscard]] constexpr size_t global_scale_page_bytes_per_plane() const noexcept {
    return static_cast<size_t>(page_tokens) * static_cast<size_t>(n_kv_heads) *
           tq_kv::kv_head_scale_bytes(global_kv_quant);
  }
  [[nodiscard]] constexpr size_t token_elems_per_plane() const noexcept {
    return static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);
  }
  [[nodiscard]] constexpr size_t page_elems_per_plane() const noexcept {
    return static_cast<size_t>(page_tokens) * token_elems_per_plane();
  }
  [[nodiscard]] constexpr size_t page_bytes_per_plane() const noexcept {
    return page_elems_per_plane() * sizeof(uint16_t);
  }
};

enum class KvPoolKind : uint8_t {
  Global = 0,
  Swa = 1,
};

struct KvRepackReceipt {
  size_t pages_moved = 0;
  size_t pages_reclaimed = 0;
  size_t slabs_freed = 0;  // Always 0: in-place repack never frees or reallocates slabs.
  uint64_t old_ptr_gen = 0;
  uint64_t new_ptr_gen = 0;
  bool changed = false;
};

// Copies one physical KV page (both K and V planes, `bytes_per_plane` bytes each)
// from `src_page_id` to `dst_page_id` within `pool`.
using KvPageMoveFn = std::function<bool(
    KvPoolKind pool,
    uint32_t dst_page_id,
    uint32_t src_page_id,
    size_t bytes_per_plane,
    std::string& err)>;

// Zeroes one vacated physical KV page (both K and V planes, `bytes_per_plane` bytes each)
// within `pool`.
using KvPageZeroFn = std::function<bool(
    KvPoolKind pool,
    uint32_t page_id,
    size_t bytes_per_plane,
    std::string& err)>;

class VellumPagedKvManager {
 public:
  explicit VellumPagedKvManager(PagedKvConfig cfg = {}) : cfg_(cfg) {
    if (bool(cfg_.acquire_global) != bool(cfg_.release_global))
      throw std::invalid_argument("paged_kv: incomplete backing callbacks");
    slots_.resize(static_cast<size_t>(std::max(1, cfg_.max_slots)));
    swa_free_.reserve(cfg_.swa_pool_pages);
    for (uint32_t p = cfg_.swa_pool_pages; p > 0; --p) {
      swa_free_.push_back(static_cast<int32_t>(p - 1u));
    }
    global_free_.reserve(cfg_.global_pool_pages);
    for (uint32_t p = cfg_.global_pool_pages; p > 0; --p) {
      global_free_.push_back(static_cast<int32_t>(p - 1u));
    }
    order_free_pages();
    if (cfg_.allocate_data_backing) {
      const size_t swa_elems =
          static_cast<size_t>(cfg_.swa_pool_pages) * cfg_.page_elems_per_plane();
      const size_t glob_elems =
          static_cast<size_t>(cfg_.global_pool_pages) * cfg_.page_elems_per_plane();
      swa_k_data_.assign(swa_elems, 0u);
      swa_v_data_.assign(swa_elems, 0u);
      global_k_data_.assign(glob_elems, 0u);
      global_v_data_.assign(glob_elems, 0u);
    }
  }

  [[nodiscard]] bool alloc_slot(
      int32_t slot, int32_t max_ctx, uint64_t scope_id, std::string& err) {
    if (!valid_slot_idx(slot)) {
      err = "paged_kv: slot out of range";
      return false;
    }
    if (max_ctx <= 0 || max_ctx > cfg_.max_global_ctx) {
      err = "paged_kv: max_ctx out of bounds";
      return false;
    }
    if (scope_id == 0 || scope_id <= max_issued_scope_id_) {
      err = "paged_kv: scope_id must be strictly monotonic and non-zero";
      return false;
    }
    auto& st = slots_[static_cast<size_t>(slot)];
    if (st.allocated) {
      err = "paged_kv: slot already allocated";
      return false;
    }

    const int32_t swa_pages_each = cfg_.swa_pages_per_slot();
    const size_t swa_need =
        static_cast<size_t>(cfg_.n_swa_visits) * static_cast<size_t>(swa_pages_each);
    if (swa_free_.size() < swa_need) {
      err = "paged_kv: insufficient SWA physical pages";
      return false;
    }

    st.swa_pt.assign(static_cast<size_t>(cfg_.n_swa_visits),
                     std::vector<int32_t>(static_cast<size_t>(swa_pages_each), -1));
    for (int32_t v = 0; v < cfg_.n_swa_visits; ++v) {
      for (int32_t p = 0; p < swa_pages_each; ++p) {
        const int32_t phys = swa_free_.back();
        swa_free_.pop_back();
        st.swa_pt[static_cast<size_t>(v)][static_cast<size_t>(p)] = phys;
      }
    }

    st.global_pt.assign(static_cast<size_t>(cfg_.n_global_visits), {});
    st.allocated = true;
    st.scope_id = scope_id;
    st.seq_len = 0;
    st.max_ctx = max_ctx;
    st.has_snapshot = false;
    st.snap_seq_len = 0;
    st.dspark_ctx_len = 0;
    st.kv_generation = ++global_gen_;
    st.parked = false;
    st.last_used_seq = ++use_clock_;
    max_issued_scope_id_ = scope_id;
    ++ptr_gen_;
    return true;
  }

  // Fenced LRU eviction / reuse: strictly requires a fresh monotonic scope_id,
  // wipes all SWA + Global backing pages (when data backing is enabled), releases
  // all global pages back to the pool, and resets seq_len to 0.
  [[nodiscard]] bool reset_slot_for_scope(
      int32_t slot, uint64_t new_scope_id, std::string& err) {
    if (!valid_slot_idx(slot)) {
      err = "paged_kv: slot out of range";
      return false;
    }
    auto& st = slots_[static_cast<size_t>(slot)];
    if (!st.allocated) {
      err = "paged_kv: cannot reset unallocated slot";
      return false;
    }
    if (new_scope_id == 0 || new_scope_id <= max_issued_scope_id_) {
      err = "paged_kv: new_scope_id must be strictly monotonic and non-zero";
      return false;
    }

    // Release and optionally zero all global pages owned by this slot.
    for (auto& visit_pt : st.global_pt) {
      for (int32_t phys : visit_pt) {
        if (phys >= 0) {
          zero_global_page(phys);
          return_page(phys);
        }
      }
      visit_pt.clear();
    }
    // Zero SWA ring pages in place (keep SWA reservation intact for immediate reuse).
    for (auto& visit_pt : st.swa_pt) {
      for (int32_t phys : visit_pt) {
        if (phys >= 0) zero_swa_page(phys);
      }
    }

    st.swa_rollback_k.clear();
    st.swa_rollback_v.clear();
    st.scope_id = new_scope_id;
    st.seq_len = 0;
    st.swa = {};
    st.has_snapshot = false;
    st.snap_seq_len = 0;
    st.dspark_ctx_len = 0;
    st.kv_generation = ++global_gen_;
    st.parked = false;
    st.last_used_seq = ++use_clock_;
    max_issued_scope_id_ = new_scope_id;
    ++ptr_gen_;
    return true;
  }

  void free_slot(int32_t slot) noexcept {
    if (!valid_slot_idx(slot)) return;
    auto& st = slots_[static_cast<size_t>(slot)];
    if (!st.allocated) return;
    for (auto& visit_pt : st.global_pt) {
      for (int32_t phys : visit_pt) {
        if (phys >= 0) {
          zero_global_page(phys);
          return_page(phys);
        }
      }
      visit_pt.clear();
    }
    for (auto& visit_pt : st.swa_pt) {
      for (int32_t phys : visit_pt) {
        if (phys >= 0) {
          zero_swa_page(phys);
          swa_free_.push_back(phys);
        }
      }
      visit_pt.clear();
    }
    st = {};
    ++ptr_gen_;
  }

  [[nodiscard]] bool verify_scope(int32_t slot, uint64_t expected_scope_id) const noexcept {
    if (!valid_slot_idx(slot) || expected_scope_id == 0) return false;
    const auto& st = slots_[static_cast<size_t>(slot)];
    return st.allocated && st.scope_id == expected_scope_id;
  }

  [[nodiscard]] bool park_slot(int32_t slot, uint64_t override_seq = 0) noexcept {
    if (!valid_slot_idx(slot)) return false;
    auto& st = slots_[static_cast<size_t>(slot)];
    if (!st.allocated) return false;
    st.parked = true;
    if (override_seq != 0) {
      st.last_used_seq = override_seq;
      if (override_seq > use_clock_) use_clock_ = override_seq;
    } else if (st.last_used_seq == 0) {
      st.last_used_seq = ++use_clock_;
    }
    return true;
  }

  [[nodiscard]] bool unpark_slot(int32_t slot) noexcept {
    if (!valid_slot_idx(slot)) return false;
    auto& st = slots_[static_cast<size_t>(slot)];
    if (!st.allocated) return false;
    st.parked = false;
    st.last_used_seq = ++use_clock_;
    return true;
  }

  void touch_slot(int32_t slot) noexcept {
    if (!valid_slot_idx(slot)) return;
    auto& st = slots_[static_cast<size_t>(slot)];
    if (!st.allocated) return;
    st.last_used_seq = ++use_clock_;
  }

  [[nodiscard]] bool is_slot_parked(int32_t slot) const noexcept {
    if (!valid_slot_idx(slot)) return false;
    const auto& st = slots_[static_cast<size_t>(slot)];
    return st.allocated && st.parked;
  }

  [[nodiscard]] uint64_t slot_last_used_seq(int32_t slot) const noexcept {
    if (!valid_slot_idx(slot)) return 0;
    const auto& st = slots_[static_cast<size_t>(slot)];
    return st.allocated ? st.last_used_seq : 0;
  }

  [[nodiscard]] size_t global_pages_needed(int32_t slot, int32_t target_len) const noexcept {
    if (!valid_slot_idx(slot) || target_len <= 0) return 0u;
    const auto& st = slots_[static_cast<size_t>(slot)];
    if (!st.allocated) return 0u;
    const size_t pages_needed =
        static_cast<size_t>((target_len + cfg_.page_tokens - 1) / cfg_.page_tokens);
    const size_t current_pages = st.global_pt.empty() ? 0u : st.global_pt[0].size();
    if (pages_needed <= current_pages) return 0u;
    return (pages_needed - current_pages) * static_cast<size_t>(cfg_.n_global_visits);
  }

  [[nodiscard]] size_t evictable_parked_global_pages(int32_t exclude_slot = -1) const noexcept {
    size_t pages = 0u;
    for (size_t s = 0; s < slots_.size(); ++s) {
      if (static_cast<int32_t>(s) == exclude_slot) continue;
      const auto& st = slots_[s];
      if (!st.allocated || !st.parked) continue;
      for (const auto& pt : st.global_pt) {
        for (int32_t phys : pt) {
          if (phys >= 0) ++pages;
        }
      }
    }
    return pages;
  }

  [[nodiscard]] int32_t find_lru_parked_slot(
      int32_t exclude_slot = -1, bool require_global_pages = false) const noexcept {
    int32_t best_slot = -1;
    uint64_t best_seq = UINT64_MAX;
    for (size_t s = 0; s < slots_.size(); ++s) {
      const int32_t si = static_cast<int32_t>(s);
      if (si == exclude_slot) continue;
      const auto& st = slots_[s];
      if (!st.allocated || !st.parked) continue;
      if (require_global_pages) {
        bool has_global = false;
        for (const auto& pt : st.global_pt) {
          for (int32_t phys : pt) {
            if (phys >= 0) {
              has_global = true;
              break;
            }
          }
          if (has_global) break;
        }
        if (!has_global) continue;
      }
      if (best_slot < 0 || st.last_used_seq < best_seq) {
        best_slot = si;
        best_seq = st.last_used_seq;
      }
    }
    return best_slot;
  }

  [[nodiscard]] bool evict_lru_parked_slot(
      int32_t& evicted_slot_out,
      std::string& err,
      int32_t exclude_slot = -1,
      std::optional<uint64_t> new_scope_id = std::nullopt,
      bool require_global_pages = true) {
    evicted_slot_out = -1;
    const int32_t victim = find_lru_parked_slot(exclude_slot, require_global_pages);
    if (victim < 0) {
      err = "paged_kv: no evictable parked slot available";
      return false;
    }
    if (new_scope_id.has_value()) {
      if (!reset_slot_for_scope(victim, *new_scope_id, err)) return false;
    } else {
      free_slot(victim);
    }
    evicted_slot_out = victim;
    return true;
  }

  // Ensure global KV page tables cover positions [0, target_len), whose rows are about to be written.
  // When `evict_parked` is true and the free pool is insufficient, pre-verifies that
  // evicting LRU parked slots can satisfy the deficit before evicting any slot;
  // otherwise leaves parked slots intact and returns false cleanly.
  [[nodiscard]] bool ensure_global_capacity(
      int32_t slot,
      int32_t target_len,
      std::string& err,
      bool evict_parked = false,
      std::vector<int32_t>* evicted_slots = nullptr) {
    if (!valid_slot_idx(slot)) {
      err = "paged_kv: slot out of range";
      return false;
    }
    auto& st = slots_[static_cast<size_t>(slot)];
    if (!st.allocated) {
      err = "paged_kv: slot not allocated";
      return false;
    }
    if (target_len < 0 || target_len > st.max_ctx) {
      err = "paged_kv: target_len exceeds slot max_ctx";
      return false;
    }
    const size_t pages_needed =
        (target_len == 0)
            ? 0u
            : static_cast<size_t>((target_len + cfg_.page_tokens - 1) / cfg_.page_tokens);
    const size_t current_pages = st.global_pt.empty() ? 0u : st.global_pt[0].size();
    if (pages_needed <= current_pages) {
      st.swa.wrote(target_len, cfg_.swa_ring_tokens);
      return true;
    }

    const size_t delta_per_visit = pages_needed - current_pages;
    const size_t total_need = delta_per_visit * static_cast<size_t>(cfg_.n_global_visits);
    if (global_free_.size() < total_need) {
      if (!evict_parked) {
        err = "paged_kv: global physical page pool exhausted";
        return false;
      }
      const size_t avail_with_evict = global_free_.size() + evictable_parked_global_pages(slot);
      if (avail_with_evict < total_need) {
        err = "paged_kv: active global physical page pool exhausted";
        return false;
      }
      while (global_free_.size() < total_need) {
        int32_t victim = -1;
        if (!evict_lru_parked_slot(victim, err, slot, std::nullopt, true)) {
          return false;
        }
        if (evicted_slots) evicted_slots->push_back(victim);
      }
    }

    for (auto& pt : st.global_pt) pt.reserve(pages_needed);
    for (auto& pt : st.global_pt) {
      for (size_t k = 0; k < delta_per_visit; ++k) {
        if (cfg_.acquire_global) {
          if (!cfg_.acquire_global(global_free_.front(), err)) {
            // Nothing published: roll every visit back to the old length.
            for (auto& grown : st.global_pt) {
              while (grown.size() > current_pages) {
                return_page(grown.back());
                grown.pop_back();
              }
            }
            return false;
          }
          std::pop_heap(global_free_.begin(), global_free_.end(), std::greater<int32_t>{});
        }
        const int32_t phys = global_free_.back();
        global_free_.pop_back();
        pt.push_back(phys);
      }
    }
    st.swa.wrote(target_len, cfg_.swa_ring_tokens);
    st.kv_generation = ++global_gen_;
    ++ptr_gen_;
    return true;
  }

  // The window before `keep` was copied back into the slot's ring.
  void swa_put_back(int32_t slot, int32_t keep, int32_t window) noexcept {
    if (valid_slot_idx(slot)) slots_[static_cast<size_t>(slot)].swa.put_back(keep, window);
  }

  // Advance slot seq_len after writing [old_len, new_len) tokens (allocating global pages).
  [[nodiscard]] bool advance_tokens(
      int32_t slot,
      int32_t new_seq_len,
      std::string& err,
      bool evict_parked = false,
      std::vector<int32_t>* evicted_slots = nullptr) {
    if (!ensure_global_capacity(slot, new_seq_len, err, evict_parked, evicted_slots)) {
      return false;
    }
    auto& st = slots_[static_cast<size_t>(slot)];
    if (new_seq_len < st.seq_len) {
      err = "paged_kv: advance_tokens cannot shrink (use rollback_slot)";
      return false;
    }
    st.seq_len = new_seq_len;
    st.dspark_ctx_len = new_seq_len;
    st.parked = false;
    st.last_used_seq = ++use_clock_;
    return true;
  }

  // Snapshot before speculative verify of up to max_spec_rows (1..4).
  // Preserves any SWA ring positions that speculative writes would overwrite after wraparound.
  [[nodiscard]] bool snapshot_slot(
      int32_t slot, int32_t max_spec_rows, std::string& err) {
    if (!valid_slot_idx(slot)) {
      err = "paged_kv: slot out of range";
      return false;
    }
    auto& st = slots_[static_cast<size_t>(slot)];
    if (!st.allocated) {
      err = "paged_kv: slot not allocated";
      return false;
    }
    if (max_spec_rows < 1 || max_spec_rows > kVellumMaxDecodeRowsPerOwner) {
      err = "paged_kv: invalid max_spec_rows";
      return false;
    }
    st.has_snapshot = true;
    st.snap_seq_len = st.seq_len;
    st.snap_dspark_ctx_len = st.dspark_ctx_len;
    st.snap_spec_rows = max_spec_rows;

    if (cfg_.allocate_data_backing) {
      const size_t tok_elems = cfg_.token_elems_per_plane();
      const size_t total =
          static_cast<size_t>(cfg_.n_swa_visits) * static_cast<size_t>(max_spec_rows) * tok_elems;
      st.swa_rollback_k.resize(total);
      st.swa_rollback_v.resize(total);
      for (int32_t v = 0; v < cfg_.n_swa_visits; ++v) {
        for (int32_t r = 0; r < max_spec_rows; ++r) {
          const int32_t pos = st.snap_seq_len + r;
          const size_t dst_off =
              (static_cast<size_t>(v) * static_cast<size_t>(max_spec_rows) +
               static_cast<size_t>(r)) * tok_elems;
          const uint16_t* k_src = swa_token_ptr(slot, v, pos, false);
          const uint16_t* v_src = swa_token_ptr(slot, v, pos, true);
          if (k_src && v_src) {
            std::memcpy(st.swa_rollback_k.data() + dst_off, k_src, tok_elems * sizeof(uint16_t));
            std::memcpy(st.swa_rollback_v.data() + dst_off, v_src, tok_elems * sizeof(uint16_t));
          }
        }
      }
    }
    return true;
  }

  // Commit accepted speculative tokens (accepted in [0, snap_spec_rows]) and restore
  // any rejected SWA ring tail entries + free any excess global pages.
  [[nodiscard]] bool commit_slot(int32_t slot, int32_t accepted_tokens, std::string& err) {
    if (!valid_slot_idx(slot)) {
      err = "paged_kv: slot out of range";
      return false;
    }
    auto& st = slots_[static_cast<size_t>(slot)];
    if (!st.allocated || !st.has_snapshot) {
      err = "paged_kv: commit_slot requires active snapshot";
      return false;
    }
    if (accepted_tokens < 0 || accepted_tokens > st.snap_spec_rows) {
      err = "paged_kv: accepted_tokens out of range";
      return false;
    }
    const int32_t target = st.snap_seq_len + accepted_tokens;
    if (cfg_.allocate_data_backing) {
      const size_t tok_elems = cfg_.token_elems_per_plane();
      for (int32_t v = 0; v < cfg_.n_swa_visits; ++v) {
        for (int32_t r = accepted_tokens; r < st.snap_spec_rows; ++r) {
          const int32_t pos = st.snap_seq_len + r;
          const size_t src_off =
              (static_cast<size_t>(v) * static_cast<size_t>(st.snap_spec_rows) +
               static_cast<size_t>(r)) * tok_elems;
          uint16_t* k_dst = swa_token_ptr(slot, v, pos, false);
          uint16_t* v_dst = swa_token_ptr(slot, v, pos, true);
          if (k_dst && v_dst) {
            std::memcpy(k_dst, st.swa_rollback_k.data() + src_off, tok_elems * sizeof(uint16_t));
            std::memcpy(v_dst, st.swa_rollback_v.data() + src_off, tok_elems * sizeof(uint16_t));
          }
        }
      }
    }
    trim_global_pages_to(st, target);
    st.seq_len = target;
    st.dspark_ctx_len = std::min(st.dspark_ctx_len, target);
    st.has_snapshot = false;
    st.swa_rollback_k.clear();
    st.swa_rollback_v.clear();
    return true;
  }

  // Exact O(1) rollback to target_seq_len (typically snap_seq_len).
  [[nodiscard]] bool rollback_slot(int32_t slot, int32_t target_seq_len, std::string& err) {
    if (!valid_slot_idx(slot)) {
      err = "paged_kv: slot out of range";
      return false;
    }
    auto& st = slots_[static_cast<size_t>(slot)];
    if (!st.allocated) {
      err = "paged_kv: slot not allocated";
      return false;
    }
    if (target_seq_len < 0 || target_seq_len > st.seq_len) {
      err = "paged_kv: invalid rollback target_seq_len";
      return false;
    }
    if (st.has_snapshot && target_seq_len == st.snap_seq_len) {
      return commit_slot(slot, 0, err);
    }
    trim_global_pages_to(st, target_seq_len);
    st.seq_len = target_seq_len;
    if (target_seq_len == 0) st.swa = {};
    st.dspark_ctx_len = std::min(st.dspark_ctx_len, target_seq_len);
    st.has_snapshot = false;
    return true;
  }

  // Address translation helpers (SWA ring modulo + Global linear page table).
  [[nodiscard]] int32_t swa_physical_page(int32_t slot, int32_t swa_visit, int32_t pos) const noexcept {
    if (!valid_slot_idx(slot) || swa_visit < 0 || swa_visit >= cfg_.n_swa_visits || pos < 0) {
      return -1;
    }
    const auto& st = slots_[static_cast<size_t>(slot)];
    if (!st.allocated) return -1;
    const int32_t ring_pos = pos % cfg_.swa_ring_tokens;
    const int32_t page_idx = ring_pos / cfg_.page_tokens;
    return st.swa_pt[static_cast<size_t>(swa_visit)][static_cast<size_t>(page_idx)];
  }

  [[nodiscard]] int32_t global_physical_page(
      int32_t slot, int32_t global_visit, int32_t pos) const noexcept {
    if (!valid_slot_idx(slot) || global_visit < 0 || global_visit >= cfg_.n_global_visits || pos < 0) {
      return -1;
    }
    const auto& st = slots_[static_cast<size_t>(slot)];
    if (!st.allocated) return -1;
    const size_t page_idx = static_cast<size_t>(pos / cfg_.page_tokens);
    const auto& pt = st.global_pt[static_cast<size_t>(global_visit)];
    if (page_idx >= pt.size()) return -1;
    return pt[page_idx];
  }

  [[nodiscard]] uint16_t* swa_token_ptr(
      int32_t slot, int32_t swa_visit, int32_t pos, bool is_v) noexcept {
    if (!cfg_.allocate_data_backing) return nullptr;
    const int32_t phys = swa_physical_page(slot, swa_visit, pos);
    if (phys < 0) return nullptr;
    const int32_t within = (pos % cfg_.swa_ring_tokens) % cfg_.page_tokens;
    const size_t off = (static_cast<size_t>(phys) * static_cast<size_t>(cfg_.page_tokens) +
                        static_cast<size_t>(within)) * cfg_.token_elems_per_plane();
    auto& pool = is_v ? swa_v_data_ : swa_k_data_;
    return pool.data() + off;
  }

  [[nodiscard]] uint16_t* global_token_ptr(
      int32_t slot, int32_t global_visit, int32_t pos, bool is_v) noexcept {
    if (!cfg_.allocate_data_backing) return nullptr;
    const int32_t phys = global_physical_page(slot, global_visit, pos);
    if (phys < 0) return nullptr;
    const int32_t within = pos % cfg_.page_tokens;
    const size_t off = (static_cast<size_t>(phys) * static_cast<size_t>(cfg_.page_tokens) +
                        static_cast<size_t>(within)) * cfg_.token_elems_per_plane();
    auto& pool = is_v ? global_v_data_ : global_k_data_;
    return pool.data() + off;
  }

  [[nodiscard]] VellumSlotState slot_state(int32_t slot) const noexcept {
    if (!valid_slot_idx(slot)) return {};
    const auto& st = slots_[static_cast<size_t>(slot)];
    VellumSlotState out{};
    out.allocated = st.allocated;
    out.scope_id = st.scope_id;
    out.seq_len = st.seq_len;
    out.max_ctx = st.max_ctx;
    out.has_snapshot = st.has_snapshot;
    out.snap_seq_len = st.snap_seq_len;
    out.dspark_ctx_len = st.dspark_ctx_len;
    out.kv_generation = st.kv_generation;
    out.swa = st.swa;
    uint32_t pages = 0;
    for (const auto& vp : st.swa_pt) pages += static_cast<uint32_t>(vp.size());
    for (const auto& vp : st.global_pt) pages += static_cast<uint32_t>(vp.size());
    out.kv_pages_resident = pages;
    return out;
  }

  [[nodiscard]] const PagedKvConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] size_t swa_free_pages() const noexcept { return swa_free_.size(); }
  [[nodiscard]] size_t global_free_pages() const noexcept { return global_free_.size(); }
  [[nodiscard]] uint64_t ptr_gen() const noexcept { return ptr_gen_; }

  [[nodiscard]] std::span<const uint16_t> global_page_k(int32_t phys_page) const noexcept {
    return page_plane_span(global_k_data_, cfg_.global_pool_pages, phys_page);
  }
  [[nodiscard]] std::span<const uint16_t> global_page_v(int32_t phys_page) const noexcept {
    return page_plane_span(global_v_data_, cfg_.global_pool_pages, phys_page);
  }
  [[nodiscard]] std::span<const uint16_t> swa_page_k(int32_t phys_page) const noexcept {
    return page_plane_span(swa_k_data_, cfg_.swa_pool_pages, phys_page);
  }
  [[nodiscard]] std::span<const uint16_t> swa_page_v(int32_t phys_page) const noexcept {
    return page_plane_span(swa_v_data_, cfg_.swa_pool_pages, phys_page);
  }

  // In-place KV repack across all allocated slots strictly within already-resident
  // pool pages (never frees or reallocates backing slabs; slabs_freed == 0).
  [[nodiscard]] bool compact_kv_pages(
      KvRepackReceipt& receipt,
      std::string& err,
      KvPageMoveFn move_fn = {},
      KvPageZeroFn zero_fn = {},
      bool compact_swa = true) {
    receipt = KvRepackReceipt{};
    receipt.old_ptr_gen = ptr_gen_;
    receipt.new_ptr_gen = ptr_gen_;
    receipt.slabs_freed = 0;

    std::vector<bool> slot_touched(slots_.size(), false);
    bool ok = compact_pool_impl(
        KvPoolKind::Global, std::nullopt, move_fn, zero_fn, receipt, slot_touched, err);
    if (ok && compact_swa) {
      ok = compact_pool_impl(
          KvPoolKind::Swa, std::nullopt, move_fn, zero_fn, receipt, slot_touched, err);
    }
    finalize_repack_receipt(receipt, slot_touched);
    return ok;
  }

  // In-place KV repack for a single slot under monotonic scope_id custody.
  // Shared pages referenced by other slots are pinned (never corrupted).
  [[nodiscard]] bool repack_slot_kv_in_place(
      int32_t slot,
      uint64_t expected_scope_id,
      KvRepackReceipt& receipt,
      std::string& err,
      KvPageMoveFn move_fn = {},
      KvPageZeroFn zero_fn = {},
      bool compact_swa = true) {
    receipt = KvRepackReceipt{};
    receipt.old_ptr_gen = ptr_gen_;
    receipt.new_ptr_gen = ptr_gen_;
    receipt.slabs_freed = 0;

    if (!valid_slot_idx(slot)) {
      err = "paged_kv: slot out of range";
      return false;
    }
    if (!slots_[static_cast<size_t>(slot)].allocated) {
      err = "paged_kv: slot not allocated";
      return false;
    }
    if (!verify_scope(slot, expected_scope_id)) {
      err = "paged_kv: scope_id mismatch during repack";
      return false;
    }

    std::vector<bool> slot_touched(slots_.size(), false);
    bool ok = compact_pool_impl(
        KvPoolKind::Global, slot, move_fn, zero_fn, receipt, slot_touched, err);
    if (ok && compact_swa) {
      ok = compact_pool_impl(
          KvPoolKind::Swa, slot, move_fn, zero_fn, receipt, slot_touched, err);
    }
    finalize_repack_receipt(receipt, slot_touched);
    return ok;
  }

 private:
  struct SlotEntry {
    bool allocated = false;
    uint64_t scope_id = 0;
    int32_t seq_len = 0;
    int32_t max_ctx = 0;
    bool has_snapshot = false;
    int32_t snap_seq_len = 0;
    int32_t snap_dspark_ctx_len = 0;
    int32_t snap_spec_rows = 0;
    int32_t dspark_ctx_len = 0;
    RingRows swa{};
    uint64_t kv_generation = 0;
    bool parked = false;
    uint64_t last_used_seq = 0;
    std::vector<std::vector<int32_t>> swa_pt{};
    std::vector<std::vector<int32_t>> global_pt{};
    std::vector<uint16_t> swa_rollback_k{};
    std::vector<uint16_t> swa_rollback_v{};
  };

  [[nodiscard]] bool valid_slot_idx(int32_t slot) const noexcept {
    return slot >= 0 && static_cast<size_t>(slot) < slots_.size();
  }

  void zero_swa_page(int32_t phys) noexcept {
    if (!cfg_.allocate_data_backing || phys < 0) return;
    const size_t elems = cfg_.page_elems_per_plane();
    const size_t off = static_cast<size_t>(phys) * elems;
    std::memset(swa_k_data_.data() + off, 0, elems * sizeof(uint16_t));
    std::memset(swa_v_data_.data() + off, 0, elems * sizeof(uint16_t));
  }

  void zero_global_page(int32_t phys) noexcept {
    if (!cfg_.allocate_data_backing || phys < 0) return;
    const size_t elems = cfg_.page_elems_per_plane();
    const size_t off = static_cast<size_t>(phys) * elems;
    std::memset(global_k_data_.data() + off, 0, elems * sizeof(uint16_t));
    std::memset(global_v_data_.data() + off, 0, elems * sizeof(uint16_t));
  }

  void order_free_pages() noexcept {
    if (cfg_.acquire_global)
      std::make_heap(global_free_.begin(), global_free_.end(), std::greater<int32_t>{});
  }

  void return_page(int32_t phys) noexcept {
    global_free_.push_back(phys);
    if (cfg_.release_global) {
      cfg_.release_global(phys);
      std::push_heap(global_free_.begin(), global_free_.end(), std::greater<int32_t>{});
    }
  }

  void trim_global_pages_to(SlotEntry& st, int32_t target_len) noexcept {
    const size_t keep_pages =
        (target_len <= 0)
            ? 0u
            : static_cast<size_t>((target_len + cfg_.page_tokens - 1) / cfg_.page_tokens);
    bool trimmed = false;
    for (auto& pt : st.global_pt) {
      while (pt.size() > keep_pages) {
        const int32_t phys = pt.back();
        pt.pop_back();
        if (phys >= 0) {
          zero_global_page(phys);
          return_page(phys);
        }
        trimmed = true;
      }
    }
    if (trimmed) {
      st.kv_generation = ++global_gen_;
      ++ptr_gen_;
    }
  }

  [[nodiscard]] std::span<const uint16_t> page_plane_span(
      const std::vector<uint16_t>& pool,
      uint32_t pool_pages,
      int32_t phys_page) const noexcept {
    if (!cfg_.allocate_data_backing || phys_page < 0 ||
        static_cast<uint32_t>(phys_page) >= pool_pages) {
      return {};
    }
    const size_t elems = cfg_.page_elems_per_plane();
    const size_t off = static_cast<size_t>(phys_page) * elems;
    if (off + elems > pool.size()) return {};
    return std::span<const uint16_t>(pool.data() + off, elems);
  }

  [[nodiscard]] bool compact_pool_impl(
      KvPoolKind pool,
      std::optional<int32_t> only_slot,
      const KvPageMoveFn& move_fn,
      const KvPageZeroFn& zero_fn,
      KvRepackReceipt& receipt,
      std::vector<bool>& slot_touched,
      std::string& err) {
    const uint32_t pool_pages =
        (pool == KvPoolKind::Global) ? cfg_.global_pool_pages : cfg_.swa_pool_pages;
    auto& free_vec = (pool == KvPoolKind::Global) ? global_free_ : swa_free_;
    if (pool_pages == 0u) return true;

    struct PageRef {
      int32_t slot = -1;
      int32_t visit = -1;
      uint32_t lp = 0;
    };

    std::vector<uint32_t> refcount(pool_pages, 0u);
    std::vector<uint32_t> slot_refcount(only_slot.has_value() ? pool_pages : 0u, 0u);
    std::vector<PageRef> first_ref(pool_pages);
    std::unordered_map<int32_t, std::vector<PageRef>> extra_refs;

    auto pt_for = [&](SlotEntry& st) -> std::vector<std::vector<int32_t>>& {
      return (pool == KvPoolKind::Global) ? st.global_pt : st.swa_pt;
    };

    for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
      auto& st = slots_[static_cast<size_t>(s)];
      if (!st.allocated) continue;
      auto& pts = pt_for(st);
      for (int32_t v = 0; v < static_cast<int32_t>(pts.size()); ++v) {
        const auto& pt = pts[static_cast<size_t>(v)];
        for (size_t lp = 0; lp < pt.size(); ++lp) {
          const int32_t phys = pt[lp];
          if (phys < 0 || static_cast<uint32_t>(phys) >= pool_pages) continue;
          const uint32_t up = static_cast<uint32_t>(phys);
          ++refcount[up];
          if (only_slot.has_value() && s == *only_slot) {
            ++slot_refcount[up];
          }
          if (refcount[up] == 1u) {
            first_ref[up] = PageRef{s, v, static_cast<uint32_t>(lp)};
          } else {
            extra_refs[phys].push_back(PageRef{s, v, static_cast<uint32_t>(lp)});
          }
        }
      }
    }

    std::vector<uint8_t> is_free(pool_pages, 0u);
    for (int32_t fp : free_vec) {
      if (fp >= 0 && static_cast<uint32_t>(fp) < pool_pages) {
        is_free[static_cast<uint32_t>(fp)] = 1u;
      }
    }

    auto is_movable = [&](uint32_t p) -> bool {
      if (is_free[p] != 0u || refcount[p] == 0u) return false;
      if (only_slot.has_value()) {
        return slot_refcount[p] > 0u && slot_refcount[p] == refcount[p];
      }
      return true;
    };

    auto compute_hw = [&]() -> size_t {
      for (uint32_t p = pool_pages; p > 0u; --p) {
        const uint32_t idx = p - 1u;
        if (only_slot.has_value()) {
          if (slot_refcount[idx] > 0u) return static_cast<size_t>(idx) + 1u;
        } else {
          if (refcount[idx] > 0u) return static_cast<size_t>(idx) + 1u;
        }
      }
      return 0u;
    };

    const size_t hw_before = compute_hw();

    std::vector<uint32_t> free_asc;
    free_asc.reserve(free_vec.size());
    for (uint32_t p = 0u; p < pool_pages; ++p) {
      if (is_free[p] != 0u) free_asc.push_back(p);
    }

    std::vector<uint32_t> active_desc;
    for (uint32_t p = pool_pages; p > 0u; --p) {
      const uint32_t idx = p - 1u;
      if (is_movable(idx)) active_desc.push_back(idx);
    }

    const size_t page_bytes = cfg_.page_bytes_per_plane();
    const size_t page_elems = cfg_.page_elems_per_plane();
    size_t fi = 0;
    size_t ai = 0;
    bool any_moved_in_pool = false;

    auto rebuild_free_and_reclaimed = [&]() {
      free_vec.clear();
      for (uint32_t p = pool_pages; p > 0u; --p) {
        if (is_free[p - 1u] != 0u) {
          free_vec.push_back(static_cast<int32_t>(p - 1u));
        }
      }
      if (pool == KvPoolKind::Global) order_free_pages();
      const size_t hw_after = compute_hw();
      if (hw_before > hw_after) {
        receipt.pages_reclaimed += (hw_before - hw_after);
      }
    };

    while (fi < free_asc.size() && ai < active_desc.size()) {
      const uint32_t dst = free_asc[fi];
      const uint32_t src = active_desc[ai];
      if (dst >= src) break;
      ++fi;
      ++ai;

      if (cfg_.allocate_data_backing) {
        const size_t src_off = static_cast<size_t>(src) * page_elems;
        const size_t dst_off = static_cast<size_t>(dst) * page_elems;
        auto& k_pool = (pool == KvPoolKind::Global) ? global_k_data_ : swa_k_data_;
        auto& v_pool = (pool == KvPoolKind::Global) ? global_v_data_ : swa_v_data_;
        std::memcpy(k_pool.data() + dst_off, k_pool.data() + src_off, page_bytes);
        std::memcpy(v_pool.data() + dst_off, v_pool.data() + src_off, page_bytes);
      }
      const bool sparse = pool == KvPoolKind::Global && cfg_.acquire_global;
      if (sparse && (!move_fn || !cfg_.acquire_global(dst, err))) {
        if (!move_fn) err = "paged_kv: sparse compaction requires a physical page mover";
        if (any_moved_in_pool) rebuild_free_and_reclaimed();
        return false;
      }
      if (move_fn) {
        if (!move_fn(pool, dst, src, page_bytes, err)) {
          if (sparse) cfg_.release_global(dst);
          if (any_moved_in_pool) rebuild_free_and_reclaimed();
          return false;
        }
      }

      auto apply_ref = [&](const PageRef& r) {
        auto& st = slots_[static_cast<size_t>(r.slot)];
        pt_for(st)[static_cast<size_t>(r.visit)][r.lp] = static_cast<int32_t>(dst);
        slot_touched[static_cast<size_t>(r.slot)] = true;
      };
      apply_ref(first_ref[src]);
      if (refcount[src] > 1u) {
        auto eit = extra_refs.find(static_cast<int32_t>(src));
        if (eit != extra_refs.end()) {
          for (const auto& r : eit->second) apply_ref(r);
        }
      }

      is_free[dst] = 0u;
      is_free[src] = 1u;
      refcount[dst] = refcount[src];
      refcount[src] = 0u;
      if (only_slot.has_value()) {
        slot_refcount[dst] = slot_refcount[src];
        slot_refcount[src] = 0u;
      }
      any_moved_in_pool = true;
      ++receipt.pages_moved;

      if (cfg_.allocate_data_backing) {
        if (pool == KvPoolKind::Global) {
          zero_global_page(static_cast<int32_t>(src));
        } else {
          zero_swa_page(static_cast<int32_t>(src));
        }
      }
      const bool cleared = !zero_fn || zero_fn(pool, src, page_bytes, err);
      if (sparse) cfg_.release_global(src);
      if (!cleared) {
        rebuild_free_and_reclaimed();
        return false;
      }
    }

    if (any_moved_in_pool) {
      rebuild_free_and_reclaimed();
    }
    return true;
  }

  void finalize_repack_receipt(
      KvRepackReceipt& receipt, const std::vector<bool>& slot_touched) noexcept {
    receipt.slabs_freed = 0;
    if (receipt.pages_moved > 0u) {
      for (size_t s = 0; s < slots_.size(); ++s) {
        if (slot_touched[s] && slots_[s].allocated) {
          slots_[s].kv_generation = ++global_gen_;
        }
      }
      ++ptr_gen_;
      receipt.new_ptr_gen = ptr_gen_;
      receipt.changed = true;
    } else {
      receipt.new_ptr_gen = receipt.old_ptr_gen;
      receipt.changed = false;
    }
  }

  PagedKvConfig cfg_{};
  std::vector<SlotEntry> slots_{};
  std::vector<int32_t> swa_free_{};
  std::vector<int32_t> global_free_{};
  std::vector<uint16_t> swa_k_data_{};
  std::vector<uint16_t> swa_v_data_{};
  std::vector<uint16_t> global_k_data_{};
  std::vector<uint16_t> global_v_data_{};
  uint64_t global_gen_ = 0;
  uint64_t max_issued_scope_id_ = 0;
  uint64_t ptr_gen_ = 1;
  uint64_t use_clock_ = 0;
};

// ---------------------------------------------------------------------------
// 3. Per-Slot BF16 3-Tap ShortConv History Ring & Rollback Pool
// ---------------------------------------------------------------------------

class VellumShortConvHistoryPool {
 public:
  VellumShortConvHistoryPool(int32_t max_slots, int32_t n_visits, int32_t channels)
      : max_slots_(max_slots),
        n_visits_(n_visits),
        channels_(channels),
        slot_elems_(static_cast<size_t>(n_visits) *
                    static_cast<size_t>(kShortConvHistoryTaps) *
                    static_cast<size_t>(channels)) {
    const size_t total = static_cast<size_t>(max_slots_) * slot_elems_;
    live_.assign(total, 0u);
    snap_.assign(total, 0u);
    spec_trace_.assign(total * static_cast<size_t>(kVellumMaxDecodeRowsPerOwner), 0u);
    has_snap_.assign(static_cast<size_t>(max_slots_), false);
  }

  // Push one BF16 token row into the 3-tap history ring [tap0(oldest), tap1, tap2(newest)].
  void push_step(int32_t slot, int32_t visit, std::span<const uint16_t> bf16_row) noexcept {
    if (!valid(slot, visit) || bf16_row.size() != static_cast<size_t>(channels_)) return;
    uint16_t* base = visit_ring(live_, slot, visit);
    const size_t ch = static_cast<size_t>(channels_);
    std::memmove(base, base + ch, 2u * ch * sizeof(uint16_t));
    std::memcpy(base + 2u * ch, bf16_row.data(), ch * sizeof(uint16_t));
  }

  // Record the post-row-`step_idx` (0..3) speculative ring state for O(1) exact commit.
  void record_spec_step(int32_t slot, int32_t step_idx) noexcept {
    if (slot < 0 || slot >= max_slots_ || step_idx < 0 ||
        step_idx >= kVellumMaxDecodeRowsPerOwner) {
      return;
    }
    const size_t trace_slot_stride =
        slot_elems_ * static_cast<size_t>(kVellumMaxDecodeRowsPerOwner);
    const size_t dst_off =
        static_cast<size_t>(slot) * trace_slot_stride +
        static_cast<size_t>(step_idx) * slot_elems_;
    std::memcpy(spec_trace_.data() + dst_off,
                live_.data() + static_cast<size_t>(slot) * slot_elems_,
                slot_elems_ * sizeof(uint16_t));
  }

  void snapshot_slot(int32_t slot) noexcept {
    if (slot < 0 || slot >= max_slots_) return;
    const size_t off = static_cast<size_t>(slot) * slot_elems_;
    std::memcpy(snap_.data() + off, live_.data() + off, slot_elems_ * sizeof(uint16_t));
    has_snap_[static_cast<size_t>(slot)] = true;
  }

  // Commit `accepted` in [0, 4]: 0 restores snapshot; k in 1..4 restores step k-1 trace.
  [[nodiscard]] bool commit_slot(int32_t slot, int32_t accepted) noexcept {
    if (slot < 0 || slot >= max_slots_ || !has_snap_[static_cast<size_t>(slot)]) return false;
    if (accepted < 0 || accepted > kVellumMaxDecodeRowsPerOwner) return false;
    const size_t off = static_cast<size_t>(slot) * slot_elems_;
    if (accepted == 0) {
      std::memcpy(live_.data() + off, snap_.data() + off, slot_elems_ * sizeof(uint16_t));
    } else {
      const size_t trace_slot_stride =
          slot_elems_ * static_cast<size_t>(kVellumMaxDecodeRowsPerOwner);
      const size_t src_off =
          static_cast<size_t>(slot) * trace_slot_stride +
          static_cast<size_t>(accepted - 1) * slot_elems_;
      std::memcpy(live_.data() + off, spec_trace_.data() + src_off, slot_elems_ * sizeof(uint16_t));
    }
    has_snap_[static_cast<size_t>(slot)] = false;
    return true;
  }

  [[nodiscard]] bool rollback_slot(int32_t slot) noexcept { return commit_slot(slot, 0); }

  void wipe_slot(int32_t slot) noexcept {
    if (slot < 0 || slot >= max_slots_) return;
    const size_t off = static_cast<size_t>(slot) * slot_elems_;
    std::memset(live_.data() + off, 0, slot_elems_ * sizeof(uint16_t));
    std::memset(snap_.data() + off, 0, slot_elems_ * sizeof(uint16_t));
    const size_t trace_slot_stride =
        slot_elems_ * static_cast<size_t>(kVellumMaxDecodeRowsPerOwner);
    std::memset(spec_trace_.data() + static_cast<size_t>(slot) * trace_slot_stride,
                0, trace_slot_stride * sizeof(uint16_t));
    has_snap_[static_cast<size_t>(slot)] = false;
  }

  [[nodiscard]] std::span<const uint16_t> view_visit(int32_t slot, int32_t visit) const noexcept {
    if (!valid(slot, visit)) return {};
    const size_t off = static_cast<size_t>(slot) * slot_elems_ +
                       static_cast<size_t>(visit) *
                           static_cast<size_t>(kShortConvHistoryTaps * channels_);
    return std::span<const uint16_t>(
        live_.data() + off, static_cast<size_t>(kShortConvHistoryTaps * channels_));
  }

 private:
  [[nodiscard]] bool valid(int32_t slot, int32_t visit) const noexcept {
    return slot >= 0 && slot < max_slots_ && visit >= 0 && visit < n_visits_;
  }

  [[nodiscard]] uint16_t* visit_ring(
      std::vector<uint16_t>& buf, int32_t slot, int32_t visit) noexcept {
    const size_t off = static_cast<size_t>(slot) * slot_elems_ +
                       static_cast<size_t>(visit) *
                           static_cast<size_t>(kShortConvHistoryTaps * channels_);
    return buf.data() + off;
  }

  int32_t max_slots_ = 0;
  int32_t n_visits_ = 0;
  int32_t channels_ = 0;
  size_t slot_elems_ = 0;
  std::vector<uint16_t> live_{};
  std::vector<uint16_t> snap_{};
  std::vector<uint16_t> spec_trace_{};
  std::vector<bool> has_snap_{};
};

// ---------------------------------------------------------------------------
// 4. Slot-Permutation-Invariant HIP Graph Cache
// ---------------------------------------------------------------------------

enum class VellumGraphMode : uint8_t {
  Greedy = 0,
  Sampled = 1,
  SplitKv4 = 2,
  SplitKv8 = 3,
  SplitKv16 = 4,
  SoloSpecDraft = 5,
  SoloSpecTree = 6,
  SoloSpecChain = 7,
  PromptVerify = 8,
};

// Notice: NO slot IDs in the key! Slot permutations {2,0,1} -> {1,2,0} -> {3,0,2}
// hit the exact same captured graph via pointer-table indirection, invalidated ONLY
// when ptr_gen changes (e.g. KV/DSpark backing reallocation).
struct VellumGraphKey {
  uint8_t k_owners = 0;   // 1..8
  uint8_t n_draft = 0;    // 1..7 (or decode rows per owner 1..4)
  VellumGraphMode mode = VellumGraphMode::Greedy;
  uint8_t tag = 0;        // distinguishes DSpark vs Verify graph families
  uint32_t ext_tag = 0;   // unaliased dispatch signature (split counts, rel_extent, WMMA thresholds)

  [[nodiscard]] constexpr bool operator==(const VellumGraphKey& o) const noexcept = default;
};

struct VellumGraphKeyHash {
  [[nodiscard]] size_t operator()(const VellumGraphKey& k) const noexcept {
    const uint64_t packed =
        static_cast<uint64_t>(k.k_owners) |
        (static_cast<uint64_t>(k.n_draft) << 8u) |
        (static_cast<uint64_t>(k.mode) << 16u) |
        (static_cast<uint64_t>(k.tag) << 24u) |
        (static_cast<uint64_t>(k.ext_tag) << 32u);
    return std::hash<uint64_t>{}(packed);
  }
};

struct VellumGraphCacheStats {
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t ptr_gen_invalidations = 0;
  uint64_t lru_evictions = 0;
  size_t active_entries = 0;
};

template <typename GraphExecHandle = void*>
class VellumGraphCache {
 public:
  using DestroyFn = std::function<void(GraphExecHandle)>;

  explicit VellumGraphCache(size_t max_entries = 64, DestroyFn destroy_fn = {})
      : max_entries_(std::max<size_t>(1, max_entries)), destroy_fn_(std::move(destroy_fn)) {}

  ~VellumGraphCache() { invalidate_all(); }

  VellumGraphCache(const VellumGraphCache&) = delete;
  VellumGraphCache& operator=(const VellumGraphCache&) = delete;

  // Lookup cached graph for (key, current_ptr_gen). Automatically invalidates stale ptr_gen.
  [[nodiscard]] std::optional<GraphExecHandle> lookup(
      const VellumGraphKey& key, uint64_t current_ptr_gen) {
    auto it = entries_.find(key);
    if (it == entries_.end()) {
      ++stats_.misses;
      return std::nullopt;
    }
    if (it->second.ptr_gen != current_ptr_gen) {
      if (destroy_fn_) destroy_fn_(it->second.handle);
      entries_.erase(it);
      stats_.active_entries = entries_.size();
      ++stats_.ptr_gen_invalidations;
      ++stats_.misses;
      return std::nullopt;
    }
    it->second.last_use = ++clock_;
    ++stats_.hits;
    return it->second.handle;
  }

  void insert(const VellumGraphKey& key, GraphExecHandle handle, uint64_t current_ptr_gen) {
    auto it = entries_.find(key);
    if (it != entries_.end()) {
      if (destroy_fn_) destroy_fn_(it->second.handle);
      it->second.handle = handle;
      it->second.ptr_gen = current_ptr_gen;
      it->second.last_use = ++clock_;
      return;
    }
    if (entries_.size() >= max_entries_) {
      evict_lru();
    }
    entries_.emplace(key, Entry{handle, current_ptr_gen, ++clock_});
    stats_.active_entries = entries_.size();
  }

  void invalidate_all() noexcept {
    if (destroy_fn_) {
      for (auto& [k, e] : entries_) destroy_fn_(e.handle);
    }
    entries_.clear();
    stats_.active_entries = 0;
  }

  [[nodiscard]] const VellumGraphCacheStats& stats() const noexcept { return stats_; }

 private:
  struct Entry {
    GraphExecHandle handle{};
    uint64_t ptr_gen = 0;
    uint64_t last_use = 0;
  };

  void evict_lru() {
    auto oldest = entries_.begin();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->second.last_use < oldest->second.last_use) oldest = it;
    }
    if (oldest != entries_.end()) {
      if (destroy_fn_) destroy_fn_(oldest->second.handle);
      entries_.erase(oldest);
      ++stats_.lru_evictions;
      stats_.active_entries = entries_.size();
    }
  }

  size_t max_entries_ = 64;
  DestroyFn destroy_fn_{};
  std::unordered_map<VellumGraphKey, Entry, VellumGraphKeyHash> entries_{};
  uint64_t clock_ = 0;
  VellumGraphCacheStats stats_{};
};

}  // namespace kps::keel::hip_arena
