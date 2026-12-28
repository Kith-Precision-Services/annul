// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apple Silicon Catalyst-Metal Compute Runtime.
//
// Pure C++20 public header backed by Objective-C++20 (`catalyst_metal_runtime.mm`)
// using only system Metal.framework and Foundation.framework:
//   - Runtime MSL 3.1 source compilation via `[MTLDevice newLibraryWithSource:options:error:]`
//   - Zero-copy unified memory shared buffers (`MTLResourceStorageModeShared`) exposing
//     both CPU `host_ptr` (`contents`) and 64-bit GPU `dev_ptr` (`gpuAddress`)
//   - Concurrent compute encoder bursts with one-shot `[enc useResources:slabs ...]`
//     residency binding and explicit `MTLBarrierScopeBuffers` hazard barriers
//   - Natural C++/MSL struct argument packing (`setBytes` at `[[buffer(0)]]`)

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace kps::keel::catalyst_metal {

inline constexpr size_t kMaxInlineArgBytes = 4096u;
inline constexpr uint32_t kDefaultSimdWidth = 32u;

struct MetalUmaAlloc {
  void* handle = nullptr;    // retained id<MTLBuffer> owned by caller until free_shared()
  void* host_ptr = nullptr;  // CPU virtual address ([buf contents])
  void* dev_ptr = nullptr;   // 64-bit GPU address cast to void* (buf.gpuAddress)
  uint64_t gpu_addr = 0;     // raw 64-bit buf.gpuAddress
  size_t size = 0;

  [[nodiscard]] bool valid() const noexcept {
    return handle != nullptr && host_ptr != nullptr && gpu_addr != 0u && size > 0u;
  }
  [[nodiscard]] uint8_t* host_bytes() const noexcept {
    return static_cast<uint8_t*>(host_ptr);
  }
};

struct MetalKernelInfo {
  std::string name;
  void* pso = nullptr;  // non-owning id<MTLComputePipelineState> owned by MetalModule
  uint32_t max_threads_per_threadgroup = 1024u;
  uint32_t thread_execution_width = kDefaultSimdWidth;

  [[nodiscard]] bool valid() const noexcept { return pso != nullptr; }
};

struct MetalDispatch {
  const MetalKernelInfo* kernel = nullptr;
  uint32_t gx = 1u, gy = 1u, gz = 1u;
  uint32_t bx = 1u, by = 1u, bz = 1u;
  uint32_t arg_offset = 0u;
  uint32_t arg_size = 0u;
  bool barrier = true;
};

struct PrebakedMetalSequence {
  std::vector<MetalDispatch> dispatches;
  std::vector<uint8_t> arg_blob;

  [[nodiscard]] bool valid() const noexcept { return !dispatches.empty(); }
  void clear() noexcept {
    dispatches.clear();
    arg_blob.clear();
  }
};

// Natural arm64 C++20 / Metal 3.1 struct-layout argument packer.
// Matches MSL `struct Args` byte-for-byte for scalar, 64-bit pointer (`device T*`),
// and trivially-copyable aggregate arguments (e.g. `FusedQ8Slabs6`, `FusedGemvSlabs6`).
class MetalArgPacker {
 public:
  void reset() noexcept {
    buf_.clear();
    max_align_ = 4u;
  }

  template <typename T>
  void push(const T& v) {
    if constexpr (std::is_same_v<T, std::nullptr_t>) {
      const uint64_t zero = 0ull;
      push_raw(&zero, sizeof(zero), alignof(uint64_t));
    } else if constexpr (std::is_pointer_v<T>) {
      const uint64_t p = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(v));
      push_raw(&p, sizeof(p), alignof(uint64_t));
    } else {
      static_assert(std::is_trivially_copyable_v<T>,
                    "Catalyst-Metal kernel arguments must be trivially copyable");
      push_raw(&v, sizeof(T), alignof(T));
    }
  }

  void finalize() {
    if (buf_.empty()) return;
    const size_t padded = (buf_.size() + (max_align_ - 1u)) & ~(max_align_ - 1u);
    if (padded > buf_.size()) {
      buf_.resize(padded, 0u);
    }
  }

  template <typename... Args>
  void pack_all(const Args&... args) {
    reset();
    (push(args), ...);
    finalize();
  }

  [[nodiscard]] const uint8_t* data() const noexcept { return buf_.data(); }
  [[nodiscard]] size_t size() const noexcept { return buf_.size(); }

 private:
  void push_raw(const void* src, size_t sz, size_t al) {
    const size_t align = std::max<size_t>(al, 1u);
    if (align > max_align_) max_align_ = align;
    const size_t off = (buf_.size() + (align - 1u)) & ~(align - 1u);
    buf_.resize(off + sz, 0u);
    if (sz > 0u) {
      std::memcpy(buf_.data() + off, src, sz);
    }
  }

  std::vector<uint8_t> buf_{};
  size_t max_align_ = 4u;
};

class MetalDevice {
 public:
  MetalDevice();
  ~MetalDevice();

  MetalDevice(const MetalDevice&) = delete;
  MetalDevice& operator=(const MetalDevice&) = delete;

  [[nodiscard]] bool init(int device_ordinal, std::string& err);
  void shutdown() noexcept;

  [[nodiscard]] bool is_initialized() const noexcept;
  [[nodiscard]] const std::string& device_name() const noexcept;
  [[nodiscard]] std::string arch_name() const;
  [[nodiscard]] bool has_unified_memory() const noexcept;
  [[nodiscard]] uint64_t recommended_max_working_set_bytes() const noexcept;
  [[nodiscard]] uint64_t max_buffer_bytes() const noexcept;
  [[nodiscard]] uint32_t max_threadgroup_memory_bytes() const noexcept;
  [[nodiscard]] uint32_t simd_width() const noexcept;
  [[nodiscard]] int32_t compute_units() const noexcept;

  [[nodiscard]] bool alloc_shared(size_t bytes, MetalUmaAlloc& out, std::string& err);
  // Whole pages of somebody else's memory as a buffer, without a copy. They must outlive it.
  [[nodiscard]] bool adopt_shared(void* pages, size_t bytes, MetalUmaAlloc& out, std::string& err);
  void free_shared(MetalUmaAlloc& alloc) noexcept;

  // Asks that this allocation stay in memory for the GPU until it is freed. What has only been
  // written by the CPU is ordinary memory to macOS, which compresses it as soon as free pages run
  // out: weights near the size of the machine never finish loading. Ask before filling them.
  // Nothing to do before macOS 15.
  [[nodiscard]] bool hold_resident(const MetalUmaAlloc& alloc, std::string& err);
  [[nodiscard]] size_t active_slab_count() const noexcept;

  [[nodiscard]] bool synchronize(std::string& err);
  [[nodiscard]] bool replay_sequence(
      const PrebakedMetalSequence& seq, bool wait_completion, std::string& err);

  // Internal runtime hooks consumed by MetalModule and MetalBurstBuilder (.mm).
  [[nodiscard]] void* raw_device() const noexcept;
  [[nodiscard]] void* raw_queue() const noexcept;
  void bind_active_slabs_to_encoder(void* raw_compute_encoder) const noexcept;
  void set_last_inflight_cb(void* retained_cb) noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class MetalModule {
 public:
  MetalModule();
  ~MetalModule();

  MetalModule(const MetalModule&) = delete;
  MetalModule& operator=(const MetalModule&) = delete;

  // Compiles one MSL 3.1 source string and appends all discovered kernel PSOs.
  [[nodiscard]] bool append_source(
      MetalDevice& dev,
      const std::string& source,
      const std::string& label,
      std::string& err);

  // Clears any existing kernels and compiles one MSL 3.1 source string.
  [[nodiscard]] bool load_from_source(
      MetalDevice& dev,
      const std::string& source,
      const std::string& label,
      std::string& err);

  // Loads `metal_common.metal` (if present) and concatenates it ahead of every other
  // `*.metal` file in `dir_path`, compiling each module cleanly into cached PSOs.
  [[nodiscard]] bool load_directory(
      MetalDevice& dev, const std::string& dir_path, std::string& err);

  // Resolves the shader directory from override_dir, ANNUL_CATALYST_METAL_DIR,
  // executable-relative paths, or compile-time default path and calls load_directory().
  [[nodiscard]] bool load_default_directory(
      MetalDevice& dev, std::string& err, const std::string& override_dir = "");

  // Loads a precompiled .metallib archive file and registers all compute kernel PSOs.
  [[nodiscard]] bool load_metallib_file(
      MetalDevice& dev, const std::string& path, std::string& err);

  [[nodiscard]] bool resolve(
      const char* name, const MetalKernelInfo*& out, std::string& err) const;
  [[nodiscard]] const MetalKernelInfo* find(const char* name) const noexcept;

  [[nodiscard]] size_t kernel_count() const noexcept;
  [[nodiscard]] std::vector<std::string> kernel_names() const;
  [[nodiscard]] bool valid() const noexcept;
  void unload() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// A count that the GPU and the CPU both raise and wait for.
class MetalSharedEvent {
 public:
  MetalSharedEvent();
  ~MetalSharedEvent();
  MetalSharedEvent(const MetalSharedEvent&) = delete;
  MetalSharedEvent& operator=(const MetalSharedEvent&) = delete;

  [[nodiscard]] bool init(MetalDevice& dev, std::string& err);
  [[nodiscard]] uint64_t value() const noexcept;
  void raise_to(uint64_t value) noexcept;
  // False if the count has not come that far within the time.
  [[nodiscard]] bool wait_for(uint64_t value, uint32_t timeout_ms) const noexcept;
  [[nodiscard]] void* raw() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class MetalBurstBuilder {
 public:
  // side_by_side: dispatches may overlap, and only one pushed with barrier = true waits for all those
  // before it. Otherwise each waits for the last, whatever its flag says.
  explicit MetalBurstBuilder(MetalDevice& dev, bool side_by_side = false);
  ~MetalBurstBuilder();

  MetalBurstBuilder(const MetalBurstBuilder&) = delete;
  MetalBurstBuilder& operator=(const MetalBurstBuilder&) = delete;

  [[nodiscard]] bool begin(std::string& err);
  [[nodiscard]] bool push(
      const MetalKernelInfo& k,
      uint32_t gx,
      uint32_t gy,
      uint32_t gz,
      uint32_t bx,
      uint32_t by,
      uint32_t bz,
      const void* arg_bytes,
      size_t arg_size,
      bool barrier,
      std::string& err);

  template <typename... Args>
  [[nodiscard]] bool push_args(
      const MetalKernelInfo& k,
      uint32_t gx,
      uint32_t gy,
      uint32_t gz,
      uint32_t bx,
      uint32_t by,
      uint32_t bz,
      bool barrier,
      std::string& err,
      const Args&... args) {
    packer_.pack_all(args...);
    return push(k, gx, gy, gz, bx, by, bz, packer_.data(), packer_.size(), barrier, err);
  }

  // Raise `event` once everything pushed so far is done; hold everything pushed after until it has come
  // to `value`. The GPU goes on by itself. Raising sends what has been pushed: the burst then runs in
  // parts, and one that is given up half way has already done its first ones.
  [[nodiscard]] bool raise_event(const MetalSharedEvent& event, uint64_t value, std::string& err);
  [[nodiscard]] bool wait_event(const MetalSharedEvent& event, uint64_t value, std::string& err);

  [[nodiscard]] bool submit_and_wait(std::string& err);
  [[nodiscard]] bool submit_async(std::string& err);
  void reset() noexcept;

  [[nodiscard]] size_t dispatch_count() const noexcept;

 private:
  bool open_encoder(std::string& err);
  bool close_encoder(std::string& err);

  struct Impl;
  std::unique_ptr<Impl> impl_;
  MetalArgPacker packer_{};
};

}  // namespace kps::keel::catalyst_metal
