// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Catalyst-CUDA Adapter for NemoChonkAqlEngine.
//
// Maps NemoChonkAqlEngine's dispatch, buffer, kernarg-packing, and elastic-KV
// contracts onto CatalystCudaRuntime (direct libcuda.so.1 dlopen, zero cudart/cublas).
//   - Large weight slabs, KV caches, GDP state, and trace buffers live in pure
//     cuMemAlloc device VRAM (peak GPU bandwidth on both GB10 UMA and discrete GPUs).
//   - Small host+GPU handshake buffers (scratch, logits, scatter tables) use
//     cuMemAllocManaged for direct coherent host access.
//   - Kernarg buffers & baked-plan argument blocks live in pure host memory
//     (zero GPU memory, instant CPU patching for baked decode/MTP plans).
//   - Elastic KV uses CUDA driver VMM (cuMemAddressReserve / cuMemCreate / cuMemMap)
//     so idle slots consume 0 physical bytes until demand-backed.

#pragma once

#include "kps/keel/catalyst_cuda_runtime.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::nemochonk_cuda {

inline constexpr uint8_t kAqlPacketTypeKernelDispatch = 2u;
inline constexpr uint8_t kAqlFenceScopeAgent = 1u;

[[nodiscard]] inline constexpr uint16_t make_aql_header(
    uint8_t /*type*/, bool /*barrier*/, uint8_t /*acq*/, uint8_t /*rel*/) noexcept {
  return 0u;
}

[[nodiscard]] inline uint64_t read_linux_mem_available_bytes() noexcept {
#if defined(__linux__)
  std::ifstream f("/proc/meminfo");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("MemAvailable:", 0) == 0) {
      const char* p = line.c_str() + 13;
      while (*p == ' ' || *p == '\t') ++p;
      uint64_t kib = 0;
      while (*p >= '0' && *p <= '9') {
        kib = kib * 10u + static_cast<uint64_t>(*p - '0');
        ++p;
      }
      return kib * 1024ull;
    }
  }
#endif
  return 0ull;
}

struct HiddenKernargContext {};

struct KfdRuntimeConfig {
  uint32_t device_ordinal = 0;
  uint32_t queue_ring_packets = 4096u;
  uint32_t max_wait_total_ms = 120000u;
  bool prefer_noncoherent_apu = false;
};

enum class CudaBufKind : uint8_t {
  None = 0,
  Device = 1,
  Managed = 2,
  HostKa = 3,
  VmmReserved = 4,
};

struct KfdBuffer {
  uint64_t va = 0;
  void* cpu_ptr = nullptr;
  size_t size = 0;
  size_t va_size = 0;
  CudaBufKind kind = CudaBufKind::None;
  catalyst_cuda::CudaDeviceBuffer dev{};

  [[nodiscard]] constexpr bool valid() const noexcept {
    return (va != 0 || cpu_ptr != nullptr) && size > 0;
  }

  [[nodiscard]] uint8_t* cpu_bytes() const noexcept {
    return static_cast<uint8_t*>(cpu_ptr);
  }
};

struct AqlKernelExplicitArg {
  uint32_t offset = 0;
  uint32_t size = 8;
};

// Fixed 8-byte slot stride per kernel argument (up to 48 explicit args = 384 B)
// plus a 16-byte trailer storing arg_count -> 400 B per dispatch slot.
inline constexpr size_t kMaxExplicitArgs = 48u;
inline constexpr size_t kArgSlotStride = 8u;
inline constexpr size_t kArgDataBytes = kMaxExplicitArgs * kArgSlotStride;  // 384
inline constexpr uint32_t kKernargSegmentSize = 400u;
inline constexpr uint32_t kKernargSegmentAlign = 16u;

struct AqlKernelInfo {
  std::string name;
  const catalyst_cuda::CudaKernelInfo* cuda_kernel = nullptr;
  uint32_t kernarg_segment_size = kKernargSegmentSize;
  uint32_t kernarg_segment_align = kKernargSegmentAlign;
  std::array<AqlKernelExplicitArg, kMaxExplicitArgs> explicit_args{};

  AqlKernelInfo() noexcept {
    for (size_t i = 0; i < kMaxExplicitArgs; ++i) {
      explicit_args[i].offset = static_cast<uint32_t>(i * kArgSlotStride);
      explicit_args[i].size = static_cast<uint32_t>(kArgSlotStride);
    }
  }
};

struct ParsedHsacoStub {
  std::vector<AqlKernelInfo> kernels;
};

struct HsacoModule {
  catalyst_cuda::CudaModule cuda_mod{};
  ParsedHsacoStub parsed{};
};

struct AqlKernelDispatchPacket {
  uint16_t header = 0;
  const catalyst_cuda::CudaKernelInfo* kernel = nullptr;
  uint32_t gx = 1, gy = 1, gz = 1;
  uint16_t bx = 1, by = 1, bz = 1;
  uint8_t* ka_base = nullptr;
  uint16_t arg_count = 0;
};

class KernargPacker {
 public:
  KernargPacker(const AqlKernelInfo& kernel, std::span<uint8_t> dst) noexcept
      : kernel_(kernel), dst_(dst) {
    if (dst_.size() >= kKernargSegmentSize) {
      std::memset(dst_.data(), 0, kKernargSegmentSize);
    }
  }

  [[nodiscard]] bool push_ptr(uint64_t va, std::string& err) noexcept {
    return push<uint64_t>(va, err);
  }

  template <typename T>
  [[nodiscard]] bool push(T value, std::string& err) noexcept {
    static_assert(sizeof(T) <= kArgSlotStride, "CUDA kernel scalar arg exceeds 8 bytes");
    if (dst_.size() < kKernargSegmentSize) {
      err = "Catalyst-CUDA KernargPacker: destination buffer too small";
      return false;
    }
    if (count_ >= kMaxExplicitArgs) {
      err = "Catalyst-CUDA KernargPacker: too many arguments for " + kernel_.name;
      return false;
    }
    const size_t off = count_ * kArgSlotStride;
    std::memcpy(dst_.data() + off, &value, sizeof(T));
    ++count_;
    return true;
  }

  [[nodiscard]] bool finalize(
      uint32_t /*gx*/, uint32_t /*gy*/, uint32_t /*gz*/,
      uint16_t /*bx*/, uint16_t /*by*/, uint16_t /*bz*/,
      std::string& err,
      HiddenKernargContext /*hctx*/ = {}) noexcept {
    if (dst_.size() < kKernargSegmentSize) {
      err = "Catalyst-CUDA KernargPacker: destination buffer too small on finalize";
      return false;
    }
    const uint16_t cnt = static_cast<uint16_t>(count_);
    std::memcpy(dst_.data() + kArgDataBytes, &cnt, sizeof(cnt));
    return true;
  }

 private:
  const AqlKernelInfo& kernel_;
  std::span<uint8_t> dst_;
  size_t count_ = 0;
};

class KfdRuntime {
 public:
  explicit KfdRuntime(const KfdRuntimeConfig& cfg) : cfg_(cfg) {}

  ~KfdRuntime() { shutdown(); }

  KfdRuntime(const KfdRuntime&) = delete;
  KfdRuntime& operator=(const KfdRuntime&) = delete;

  [[nodiscard]] bool init(std::string& err) {
    return rt_.init(static_cast<int>(cfg_.device_ordinal), err);
  }

  void shutdown() noexcept { rt_.shutdown(); }

  [[nodiscard]] bool is_discrete_vram() const noexcept {
    return !rt_.is_unified_memory();
  }

  [[nodiscard]] bool vmm_available() const noexcept { return rt_.vmm_available(); }
  [[nodiscard]] size_t vmm_granularity() const noexcept { return rt_.vmm_granularity(); }

  [[nodiscard]] HiddenKernargContext hidden_kernarg_context() const noexcept { return {}; }

  [[nodiscard]] catalyst_cuda::CudaRuntime& raw_cuda() noexcept { return rt_; }
  [[nodiscard]] const catalyst_cuda::CudaRuntime& raw_cuda() const noexcept { return rt_; }

  [[nodiscard]] bool load_hsaco_file(
      const std::string& path, HsacoModule& out, std::string& err) {
    unload_hsaco(out);
    if (!rt_.load_cubin_file(path, out.cuda_mod, err)) return false;
    out.parsed.kernels.clear();
    out.parsed.kernels.reserve(out.cuda_mod.kernels.size());
    for (const auto& ck : out.cuda_mod.kernels) {
      AqlKernelInfo info{};
      info.name = ck.name;
      info.cuda_kernel = &ck;
      out.parsed.kernels.push_back(std::move(info));
    }
    return true;
  }

  void unload_hsaco(HsacoModule& mod) noexcept {
    mod.parsed.kernels.clear();
    rt_.unload_module(mod.cuda_mod);
  }

  // Pure device VRAM (cuMemAlloc) — peak GPU bandwidth (238 GB/s on GB10, full GDDR on discrete).
  [[nodiscard]] bool alloc_device_buf(
      size_t bytes, size_t /*align*/, KfdBuffer& out, std::string& err) {
    out = {};
    if (!rt_.alloc_device(bytes, out.dev, err)) return false;
    // Match Linux KFD anonymous-mmap zero-init semantics (GDP state, KV, scratch, traces).
    if (!rt_.memset_d8(reinterpret_cast<void*>(static_cast<uintptr_t>(out.dev.dptr)), 0u, out.dev.size, err)) {
      rt_.free_device(out.dev);
      return false;
    }
    out.va = out.dev.dptr;
    out.cpu_ptr = nullptr;
    out.size = out.dev.size;
    out.kind = CudaBufKind::Device;
    return true;
  }

  // Managed coherent CPU+GPU memory (cuMemAllocManaged) — for hot host-touched scratch/logits.
  [[nodiscard]] bool alloc_managed_buf(
      size_t bytes, size_t /*align*/, KfdBuffer& out, std::string& err) {
    out = {};
    void* ptr = nullptr;
    size_t sz = 0;
    if (!rt_.alloc_managed(bytes, ptr, sz, err)) return false;
    std::memset(ptr, 0, sz);
    out.va = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
    out.cpu_ptr = ptr;
    out.size = sz;
    out.kind = CudaBufKind::Managed;
    return true;
  }

  // Pure host memory for kernarg slots & baked plans (passed directly to cuLaunchKernel).
  [[nodiscard]] bool alloc_host_ka_buf(
      size_t bytes, size_t align, KfdBuffer& out, std::string& err) {
    out = {};
    const size_t al = std::max<size_t>(align, 64u);
    const size_t sz = ((std::max<size_t>(bytes, 256u) + al - 1u) / al) * al;
    void* p = nullptr;
    if (::posix_memalign(&p, al, sz) != 0 || !p) {
      err = "Catalyst-CUDA: host kernarg allocation failed (" + std::to_string(sz) + " B)";
      return false;
    }
    std::memset(p, 0, sz);
    out.va = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
    out.cpu_ptr = p;
    out.size = sz;
    out.kind = CudaBufKind::HostKa;
    return true;
  }

  // Default fallback allocator matching KfdRuntime::alloc_coherent_uma signature.
  [[nodiscard]] bool alloc_coherent_uma(
      size_t bytes, size_t align, KfdBuffer& out, std::string& err) {
    return alloc_managed_buf(bytes, align, out, err);
  }

  void free_buffer(KfdBuffer& buf) noexcept {
    switch (buf.kind) {
      case CudaBufKind::Device:
        rt_.free_device(buf.dev);
        break;
      case CudaBufKind::Managed: {
        void* p = buf.cpu_ptr;
        size_t sz = buf.size;
        rt_.free_managed(p, sz);
        break;
      }
      case CudaBufKind::HostKa:
        if (buf.cpu_ptr) std::free(buf.cpu_ptr);
        break;
      case CudaBufKind::VmmReserved:
        if (buf.va != 0 && buf.va_size > 0) {
          rt_.vmm_free_va(static_cast<catalyst_cuda::CUdeviceptr>(buf.va), buf.va_size);
        }
        break;
      case CudaBufKind::None:
        break;
    }
    buf = {};
  }

  [[nodiscard]] bool zero_buffer(const KfdBuffer& buf, std::string& err) {
    if (buf.size == 0) return true;
    if (buf.kind == CudaBufKind::Device) {
      return rt_.memset_d8(
          reinterpret_cast<void*>(static_cast<uintptr_t>(buf.va)), 0u, buf.size, err);
    }
    if (buf.cpu_ptr != nullptr) {
      std::memset(buf.cpu_ptr, 0, buf.size);
      return true;
    }
    return true;
  }

  [[nodiscard]] bool copy_h2d(uint64_t dst_va, const void* src, size_t bytes, std::string& err) {
    if (bytes == 0) return true;
    return rt_.copy_h2d(
        reinterpret_cast<void*>(static_cast<uintptr_t>(dst_va)), src, bytes, err);
  }

  [[nodiscard]] bool copy_d2h(void* dst, uint64_t src_va, size_t bytes, std::string& err) {
    if (bytes == 0) return true;
    return rt_.copy_d2h(
        dst, reinterpret_cast<const void*>(static_cast<uintptr_t>(src_va)), bytes, err);
  }

  [[nodiscard]] bool make_dispatch_packet(
      const HsacoModule& /*mod*/,
      const AqlKernelInfo& ki,
      uint64_t ka_va,
      uint32_t gx, uint32_t gy, uint32_t gz,
      uint16_t bx, uint16_t by, uint16_t bz,
      AqlKernelDispatchPacket& out,
      std::string& err) const noexcept {
    if (!ki.cuda_kernel || !ki.cuda_kernel->func) {
      err = "Catalyst-CUDA: null CUfunction for " + ki.name;
      return false;
    }
    if (ka_va == 0) {
      err = "Catalyst-CUDA: null kernarg base for " + ki.name;
      return false;
    }
    auto* base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(ka_va));
    uint16_t cnt = 0;
    std::memcpy(&cnt, base + kArgDataBytes, sizeof(cnt));
    if (cnt > kMaxExplicitArgs) {
      err = "Catalyst-CUDA: invalid arg_count=" + std::to_string(cnt) + " for " + ki.name;
      return false;
    }
    out.header = 0;
    out.kernel = ki.cuda_kernel;
    out.gx = gx;
    out.gy = gy;
    out.gz = gz;
    out.bx = bx;
    out.by = by;
    out.bz = bz;
    out.ka_base = base;
    out.arg_count = cnt;
    return true;
  }

  [[nodiscard]] bool submit_raw_burst(
      std::span<AqlKernelDispatchPacket> pkts,
      bool wait_completion,
      std::string& err) {
    if (!rt_.ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    void* ptrs[kMaxExplicitArgs];
    for (const auto& p : pkts) {
      if (!p.kernel) {
        err = "Catalyst-CUDA: null kernel in dispatch burst";
        return false;
      }
      for (uint16_t i = 0; i < p.arg_count; ++i) {
        ptrs[i] = p.ka_base + static_cast<size_t>(i) * kArgSlotStride;
      }
      if (!rt_.launch_raw(*p.kernel, p.gx, p.gy, p.gz, p.bx, p.by, p.bz,
                          p.arg_count ? ptrs : nullptr, err)) {
        return false;
      }
    }
    return wait_completion ? rt_.synchronize(err) : true;
  }

 private:
  KfdRuntimeConfig cfg_{};
  catalyst_cuda::CudaRuntime rt_{};
};

// Demand-backed elastic KV bands using CUDA driver VMM (2 MiB physical chunks).
// Each layer is aligned to vmm_granularity() so layers never share physical chunks.
// Falls back cleanly to eager cuMemAlloc if driver VMM is unavailable.
class KvBands {
 public:
  static constexpr size_t pages_per_band = 512;

  static constexpr size_t align_up(size_t v, size_t a) noexcept {
    return (a <= 1u) ? v : ((v + a - 1u) / a) * a;
  }

  bool init(KfdRuntime& rt, KfdBuffer& keys, KfdBuffer& values, size_t visits,
            size_t pages, size_t page_bytes, std::string& err,
            size_t /*band_pages*/ = pages_per_band,
            size_t* out_layer_stride = nullptr) {
    return init_impl(rt, &keys, &values, 2u, visits, pages, page_bytes, err, out_layer_stride);
  }

  bool init(KfdRuntime& rt, KfdBuffer& plane, size_t visits,
            size_t pages, size_t page_bytes, std::string& err,
            size_t /*band_pages*/ = pages_per_band,
            size_t* out_layer_stride = nullptr) {
    return init_impl(rt, &plane, nullptr, 1u, visits, pages, page_bytes, err, out_layer_stride);
  }

  bool acquire(size_t page, std::string& err) {
    if (!rt_ || page >= pages_) {
      err = "CUDA KV page outside reservation";
      return false;
    }
    if (!use_vmm_) {
      ++eager_refs_;
      return true;
    }
    const size_t b0 = page * page_bytes_;
    const size_t b1 = b0 + page_bytes_;
    const size_t c_first = b0 / chunk_bytes_;
    const size_t c_last = (b1 - 1u) / chunk_bytes_;
    for (size_t c = c_first; c <= c_last; ++c) {
      if (!acquire_chunk(c, err)) {
        for (size_t rc = c_first; rc < c; ++rc) release_chunk(rc);
        return false;
      }
    }
    return true;
  }

  void release(size_t page) noexcept {
    if (!rt_ || page >= pages_) return;
    if (!use_vmm_) {
      if (eager_refs_ > 0) --eager_refs_;
      return;
    }
    const size_t b0 = page * page_bytes_;
    const size_t b1 = b0 + page_bytes_;
    const size_t c_first = b0 / chunk_bytes_;
    const size_t c_last = (b1 - 1u) / chunk_bytes_;
    for (size_t c = c_first; c <= c_last; ++c) {
      release_chunk(c);
    }
  }

  size_t resident_bytes() const noexcept { return resident_.load(); }
  size_t reserved_bytes() const noexcept { return n_planes_ * visits_ * layer_stride_; }

  void shutdown() noexcept {
    if (rt_ && use_vmm_) {
      for (size_t c = 0; c < chunks_.size(); ++c) {
        if (chunks_[c].refs > 0) {
          unmap_chunk(c);
          chunks_[c].refs = 0;
        }
      }
    }
    chunks_.clear();
    resident_.store(0u);
    eager_refs_ = 0;
    rt_ = nullptr;
    planes_[0] = planes_[1] = nullptr;
    n_planes_ = 0;
    visits_ = 0;
    pages_ = 0;
    page_bytes_ = 0;
    layer_stride_ = 0;
    chunk_bytes_ = 0;
    use_vmm_ = false;
  }

  ~KvBands() { shutdown(); }

 private:
  struct Chunk {
    size_t refs = 0;
    std::vector<catalyst_cuda::CUmemGenericAllocationHandle> handles;
  };

  bool init_impl(KfdRuntime& rt, KfdBuffer* p0, KfdBuffer* p1, size_t n_planes,
                 size_t visits, size_t pages, size_t page_bytes, std::string& err,
                 size_t* out_layer_stride) {
    if (rt_ || !visits || !pages || !page_bytes) {
      err = "invalid CUDA elastic KV geometry";
      return false;
    }
    const size_t raw_layer = pages * page_bytes;
    if (rt.vmm_available() && rt.vmm_granularity() > 0) {
      const size_t gran = rt.vmm_granularity();
      const size_t lstride = align_up(raw_layer, gran);
      const size_t total = visits * lstride;
      catalyst_cuda::CUdeviceptr va0 = 0, va1 = 0;
      if (!rt.raw_cuda().vmm_reserve(total, gran, va0, err)) return false;
      if (n_planes == 2u) {
        if (!rt.raw_cuda().vmm_reserve(total, gran, va1, err)) {
          rt.raw_cuda().vmm_free_va(va0, total);
          return false;
        }
      }
      *p0 = {};
      p0->va = static_cast<uint64_t>(va0);
      p0->size = total;
      p0->va_size = total;
      p0->kind = CudaBufKind::VmmReserved;
      if (n_planes == 2u) {
        *p1 = {};
        p1->va = static_cast<uint64_t>(va1);
        p1->size = total;
        p1->va_size = total;
        p1->kind = CudaBufKind::VmmReserved;
      }
      rt_ = &rt;
      planes_[0] = p0;
      planes_[1] = p1;
      n_planes_ = n_planes;
      visits_ = visits;
      pages_ = pages;
      page_bytes_ = page_bytes;
      layer_stride_ = lstride;
      chunk_bytes_ = gran;
      use_vmm_ = true;
      const size_t n_chunks = lstride / gran;
      chunks_.assign(n_chunks, Chunk{});
      for (auto& ch : chunks_) ch.handles.assign(n_planes * visits, 0ull);
      if (out_layer_stride) *out_layer_stride = lstride;
      return true;
    }

    // Fallback when driver VMM is unavailable: eager cuMemAlloc.
    const size_t total = visits * raw_layer;
    if (!rt.alloc_device_buf(total, 2ull << 20, *p0, err)) return false;
    if (n_planes == 2u) {
      if (!rt.alloc_device_buf(total, 2ull << 20, *p1, err)) {
        rt.free_buffer(*p0);
        return false;
      }
    }
    rt_ = &rt;
    planes_[0] = p0;
    planes_[1] = p1;
    n_planes_ = n_planes;
    visits_ = visits;
    pages_ = pages;
    page_bytes_ = page_bytes;
    layer_stride_ = raw_layer;
    chunk_bytes_ = 0;
    use_vmm_ = false;
    resident_.store(n_planes * total);
    if (out_layer_stride) *out_layer_stride = raw_layer;
    return true;
  }

  bool acquire_chunk(size_t c, std::string& err) {
    auto& ch = chunks_[c];
    if (ch.refs == 0) {
      for (size_t i = 0; i < ch.handles.size(); ++i) {
        const size_t layer = i / n_planes_;
        const size_t plane = i % n_planes_;
        const catalyst_cuda::CUdeviceptr va =
            static_cast<catalyst_cuda::CUdeviceptr>(
                planes_[plane]->va + layer * layer_stride_ + c * chunk_bytes_);
        if (!rt_->raw_cuda().vmm_map_chunk(va, chunk_bytes_, ch.handles[i], err) ||
            !rt_->raw_cuda().memset_d8(
                reinterpret_cast<void*>(static_cast<uintptr_t>(va)), 0u, chunk_bytes_, err)) {
          for (size_t ri = 0; ri < i; ++ri) {
            const size_t rl = ri / n_planes_;
            const size_t rp = ri % n_planes_;
            const catalyst_cuda::CUdeviceptr rva =
                static_cast<catalyst_cuda::CUdeviceptr>(
                    planes_[rp]->va + rl * layer_stride_ + c * chunk_bytes_);
            rt_->raw_cuda().vmm_unmap_chunk(rva, chunk_bytes_, ch.handles[ri]);
            ch.handles[ri] = 0ull;
          }
          return false;
        }
      }
      resident_ += chunk_bytes_ * ch.handles.size();
    }
    ++ch.refs;
    return true;
  }

  void release_chunk(size_t c) noexcept {
    auto& ch = chunks_[c];
    if (ch.refs > 0 && --ch.refs == 0) {
      unmap_chunk(c);
    }
  }

  void unmap_chunk(size_t c) noexcept {
    auto& ch = chunks_[c];
    for (size_t i = 0; i < ch.handles.size(); ++i) {
      if (ch.handles[i] != 0ull) {
        const size_t layer = i / n_planes_;
        const size_t plane = i % n_planes_;
        const catalyst_cuda::CUdeviceptr va =
            static_cast<catalyst_cuda::CUdeviceptr>(
                planes_[plane]->va + layer * layer_stride_ + c * chunk_bytes_);
        rt_->raw_cuda().vmm_unmap_chunk(va, chunk_bytes_, ch.handles[i]);
        ch.handles[i] = 0ull;
      }
    }
    resident_ -= chunk_bytes_ * ch.handles.size();
  }

  KfdRuntime* rt_ = nullptr;
  KfdBuffer* planes_[2]{nullptr, nullptr};
  size_t n_planes_ = 0;
  size_t visits_ = 0;
  size_t pages_ = 0;
  size_t page_bytes_ = 0;
  size_t layer_stride_ = 0;
  size_t chunk_bytes_ = 0;
  bool use_vmm_ = false;
  size_t eager_refs_ = 0;
  std::vector<Chunk> chunks_;
  std::atomic<size_t> resident_{0};
};

}  // namespace kps::keel::nemochonk_cuda
