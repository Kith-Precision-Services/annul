// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Clean-Room /dev/kfd User-Mode AQL Runtime, Queue, Signals, & Ring.
//
// Implements direct Linux AMDKFD device/VM initialization, coherent GTT UMA
// buffer management, 2x VA-mirrored AQL_QUEUE_MEM ring buffers, EXECUTABLE CWSR
// & .hsaco code object mapping, KFD event-page bounded waits, GFX11 fence-scope
// rules, and single-doorbell pre-baked AQL burst submission.
//
// Syscall operations are injected through KfdSyscallOps so both real Linux
// /dev/kfd execution and host ASan+UBSan mock unit tests run cleanly.

#pragma once

#include "kps/keel/catalyst_aql_elf.hpp"
#include "kps/keel/catalyst_kfd_uapi.hpp"

#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if !defined(MAP_ANONYMOUS) && defined(MAP_ANON)
#define MAP_ANONYMOUS MAP_ANON
#endif

namespace kps::keel::catalyst {

inline uint64_t read_linux_mem_available_bytes() noexcept {
  std::ifstream ifs("/proc/meminfo");
  std::string key, unit;
  uint64_t kb = 0;
  while (ifs >> key >> kb >> unit) {
    if (key == "MemAvailable:" && unit == "kB") return kb * 1024ull;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Topology Discovery & Injectable Syscall Interface
// ---------------------------------------------------------------------------

struct KfdTopologyNode {
  uint32_t node_id = 0;
  uint32_t gpu_id = 0;
  uint32_t drm_render_minor = 0;
  uint32_t gfx_target_version = 0;
  uint32_t simd_count = 0;
  uint32_t wave_front_size = 32;
  uint32_t lds_size_in_kb = 0;
  uint32_t cwsr_size = 0;
  uint32_t ctl_stack_size = 0;
  uint64_t local_mem_size = 0;
  uint32_t max_waves_per_simd = 0;
  uint32_t array_count = 0;
  uint32_t cu_per_simd_array = 0;
  uint32_t max_engine_clk_fcompute = 0;
  uint64_t unique_id = 0;
  uint64_t vis_vram_bytes = 0;

  [[nodiscard]] constexpr uint32_t compute_units() const noexcept {
    return array_count * cu_per_simd_array;
  }

  // Discrete AMD GPU with >= 4 GiB dedicated VRAM (either ReBAR CPU-visible or private
  // non-ReBAR such as OCuLink / eGPU with 1 GiB BAR2). APUs report unique_id == 0 and
  // stay on coherent GTT UMA.
  [[nodiscard]] constexpr bool is_discrete_vram() const noexcept {
    return unique_id != 0 && (vis_vram_bytes >= (4ull << 30) || local_mem_size >= (4ull << 30));
  }

  [[nodiscard]] constexpr bool has_large_rebar() const noexcept {
    return vis_vram_bytes >= (4ull << 30);
  }

  // Safe CPU-visible VRAM (PUBLIC BAR) budget for hot GPU scratch on discrete GPUs:
  // - Large ReBAR (>= 4 GiB vis_vram): full vis_vram_bytes.
  // - Small BAR (>= 512 MiB, e.g. 1 GiB BAR0/BAR2): 50% of vis_vram_bytes so hot
  //   scratch stays CPU-mapped while reserving 50% BAR headroom for display/driver/rings.
  // - Legacy tiny BAR (< 512 MiB, e.g. 256 MiB): 0 (use private DeviceLocal + GTT).
  [[nodiscard]] constexpr uint64_t vis_vram_scratch_budget_bytes() const noexcept {
    if (!is_discrete_vram()) return 0u;
    if (has_large_rebar()) return vis_vram_bytes;
    if (vis_vram_bytes >= (512ull << 20)) return vis_vram_bytes / 2u;
    return 0u;
  }

  [[nodiscard]] inline std::string gcn_arch_name() const {
    if (gfx_target_version == 0) return {};
    const uint32_t major = gfx_target_version / 10000u;
    const uint32_t minor = (gfx_target_version / 100u) % 100u;
    const uint32_t step = gfx_target_version % 100u;
    auto hex_nib = [](uint32_t v) -> char {
      return v < 10u ? static_cast<char>('0' + v)
                     : static_cast<char>('a' + (v - 10u));
    };
    std::string out = "gfx" + std::to_string(major);
    if (minor < 16u && step < 16u) {
      out.push_back(hex_nib(minor));
      out.push_back(hex_nib(step));
    } else {
      out += std::to_string(minor) + "_" + std::to_string(step);
    }
    return out;
  }
};

struct KfdSyscallOps {
  std::function<int(const char* path, int flags, int& err_no)> open_fn;
  std::function<int(int fd, int& err_no)> close_fn;
  std::function<int(int fd, unsigned long request, void* arg, int& err_no)> ioctl_fn;
  std::function<void*(
      void* addr, size_t len, int prot, int flags, int fd, uint64_t offset, int& err_no)>
      mmap_fn;
  std::function<int(void* addr, size_t len, int& err_no)> munmap_fn;
  std::function<std::vector<KfdTopologyNode>(std::string& err)> discover_topology_fn;
  std::function<void(uint32_t us)> sleep_us_fn;
  std::function<uint64_t()> now_ns_fn;
  std::function<size_t()> page_size_fn;
  std::function<void(const char* render_path)> wake_drm_fn;
};

namespace detail {

[[nodiscard]] inline bool read_u32_file(
    const std::filesystem::path& p, uint32_t& out) {
  std::ifstream ifs(p);
  if (!ifs) return false;
  uint64_t val = 0;
  ifs >> val;
  if (!ifs) return false;
  out = static_cast<uint32_t>(val);
  return true;
}

[[nodiscard]] inline std::vector<KfdTopologyNode> scan_kfd_sysfs_topology(
    const std::filesystem::path& nodes_root, std::string& err) {
  std::vector<KfdTopologyNode> nodes;
  std::error_code ec;
  if (!std::filesystem::exists(nodes_root, ec)) {
    err = "KFD topology directory not found: " + nodes_root.string();
    return nodes;
  }
  for (const auto& entry : std::filesystem::directory_iterator(nodes_root, ec)) {
    if (!entry.is_directory(ec)) continue;
    const std::string fname = entry.path().filename().string();
    uint32_t node_id = 0;
    const auto [ptr, conv_ec] =
        std::from_chars(fname.data(), fname.data() + fname.size(), node_id);
    if (conv_ec != std::errc{} || ptr != fname.data() + fname.size()) continue;

    uint32_t gpu_id = 0;
    if (!read_u32_file(entry.path() / "gpu_id", gpu_id) || gpu_id == 0) {
      continue;
    }

    std::ifstream prop_ifs(entry.path() / "properties");
    if (!prop_ifs) continue;

    KfdTopologyNode node{};
    node.node_id = node_id;
    node.gpu_id = gpu_id;

    std::string key;
    uint64_t val = 0;
    while (prop_ifs >> key >> val) {
      if (key == "drm_render_minor") node.drm_render_minor = static_cast<uint32_t>(val);
      else if (key == "gfx_target_version") node.gfx_target_version = static_cast<uint32_t>(val);
      else if (key == "simd_count") node.simd_count = static_cast<uint32_t>(val);
      else if (key == "wave_front_size") node.wave_front_size = static_cast<uint32_t>(val);
      else if (key == "lds_size_in_kb") node.lds_size_in_kb = static_cast<uint32_t>(val);
      else if (key == "cwsr_size") node.cwsr_size = static_cast<uint32_t>(val);
      else if (key == "ctl_stack_size") node.ctl_stack_size = static_cast<uint32_t>(val);
      else if (key == "local_mem_size") node.local_mem_size = val;
      else if (key == "max_waves_per_simd") node.max_waves_per_simd = static_cast<uint32_t>(val);
      else if (key == "array_count") node.array_count = static_cast<uint32_t>(val);
      else if (key == "cu_per_simd_array") node.cu_per_simd_array = static_cast<uint32_t>(val);
      else if (key == "max_engine_clk_fcompute") node.max_engine_clk_fcompute = static_cast<uint32_t>(val);
      else if (key == "unique_id") node.unique_id = val;
    }
    if (node.local_mem_size == 0) {
      std::error_code mb_ec;
      const auto mb_dir = entry.path() / "mem_banks";
      if (std::filesystem::is_directory(mb_dir, mb_ec)) {
        for (const auto& bank : std::filesystem::directory_iterator(mb_dir, mb_ec)) {
          std::ifstream bfs(bank.path() / "properties");
          std::string bk;
          uint64_t bv = 0, heap_type = 0, sz = 0;
          while (bfs >> bk >> bv) {
            if (bk == "heap_type") heap_type = bv;
            else if (bk == "size_in_bytes") sz = bv;
          }
          if ((heap_type == 1u || heap_type == 2u) && sz > 0) node.local_mem_size += sz;
        }
      }
    }
    if (node.simd_count > 0) {
      if (node.unique_id != 0 && node.drm_render_minor > 0) {
        std::ifstream vifs(
            "/sys/class/drm/renderD" + std::to_string(node.drm_render_minor) +
            "/device/mem_info_vis_vram_total");
        uint64_t vis_b = 0;
        if (vifs >> vis_b) node.vis_vram_bytes = vis_b;
      }
      nodes.push_back(node);
    }
  }
  std::sort(nodes.begin(), nodes.end(), [](const auto& a, const auto& b) {
    return a.node_id < b.node_id;
  });
  if (nodes.empty() && err.empty()) {
    err = "No compute-capable KFD nodes found";
  }
  return nodes;
}

[[nodiscard]] constexpr size_t align_up_sz(size_t value, size_t alignment) noexcept {
  if (alignment <= 1u) return value;
  const size_t mask = alignment - 1u;
  return (value + mask) & ~mask;
}

[[nodiscard]] inline std::string format_errno(std::string_view prefix, int err_no) {
  return std::string(prefix) + " (errno=" + std::to_string(err_no) + ": " +
         std::strerror(err_no) + ")";
}

}  // namespace detail

[[nodiscard]] inline KfdSyscallOps make_posix_kfd_syscall_ops() {
  KfdSyscallOps ops{};
  ops.open_fn = [](const char* path, int flags, int& err_no) -> int {
    int fd = -1;
    do {
      fd = ::open(path, flags);
      err_no = (fd < 0) ? errno : 0;
    } while (fd < 0 && err_no == EINTR);
    return fd;
  };
  ops.close_fn = [](int fd, int& err_no) -> int {
    const int rc = ::close(fd);
    err_no = (rc < 0) ? errno : 0;
    return rc;
  };
  ops.ioctl_fn = [](int fd, unsigned long request, void* arg, int& err_no) -> int {
    int rc = -1;
    do {
      rc = ::ioctl(fd, request, arg);
      err_no = (rc < 0) ? errno : 0;
    } while (rc < 0 && err_no == EINTR);
    return rc;
  };
  ops.mmap_fn = [](void* addr,
                   size_t len,
                   int prot,
                   int flags,
                   int fd,
                   uint64_t offset,
                   int& err_no) -> void* {
    void* p = ::mmap(addr, len, prot, flags, fd, static_cast<off_t>(offset));
    err_no = (p == MAP_FAILED) ? errno : 0;
    return p;
  };
  ops.munmap_fn = [](void* addr, size_t len, int& err_no) -> int {
    const int rc = ::munmap(addr, len);
    err_no = (rc < 0) ? errno : 0;
    return rc;
  };
  ops.discover_topology_fn = [](std::string& err) -> std::vector<KfdTopologyNode> {
    return detail::scan_kfd_sysfs_topology("/sys/class/kfd/kfd/topology/nodes", err);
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
  ops.page_size_fn = []() -> size_t {
    const long ps = ::sysconf(_SC_PAGESIZE);
    return ps > 0 ? static_cast<size_t>(ps) : 4096u;
  };
  ops.wake_drm_fn = [](const char* render_path) {
    if (!render_path || !render_path[0]) return;
    int tmp_fd = -1;
    do {
      tmp_fd = ::open(render_path, O_RDWR | O_CLOEXEC);
    } while (tmp_fd < 0 && errno == EINTR);
    if (tmp_fd < 0) return;
    struct DrmAmdgpuInfoArgs {
      uint64_t return_pointer = 0;
      uint32_t return_size = 0;
      uint32_t query = 0;
      uint64_t pad[2] = {0, 0};
    };
    static_assert(sizeof(DrmAmdgpuInfoArgs) == 32u);
    uint32_t accel_working = 0;
    DrmAmdgpuInfoArgs info{};
    info.return_pointer = reinterpret_cast<uint64_t>(&accel_working);
    info.return_size = sizeof(accel_working);
    info.query = 0x03u;  // AMDGPU_INFO_ACCEL_WORKING
    constexpr unsigned long kDrmIocAmdgpuInfo = 0x40206445ul;
    (void)::ioctl(tmp_fd, kDrmIocAmdgpuInfo, &info);
    (void)::close(tmp_fd);
  };
  return ops;
}

// ---------------------------------------------------------------------------
// Memory Buffers, Modules, & Pre-Baked AQL Sequences
// ---------------------------------------------------------------------------

enum class KfdMemKind : uint8_t {
  CoherentData = 0,
  UncachedSignal,
  ExecutableCode,
  AqlQueueRing,
  DeviceLocal,   // Private non-Public VRAM on discrete GPUs (0 BAR aperture); UMA GTT on APUs.
  HostStaging,   // CPU-cached coherent GTT for staging, kernargs, metadata & host readback.
};

struct KfdBuffer {
  uint64_t va = 0;
  void* cpu_ptr = nullptr;
  size_t size = 0;
  size_t va_size = 0;
  uint64_t handle = 0;
  uint64_t mmap_offset = 0;
  uint32_t flags = 0;
  size_t vis_vram_charged = 0;
  bool gpu_mapped = false;
  bool cpu_mapped = false;
  bool is_aql_mirror = false;
  bool va_reserved = false;

  [[nodiscard]] constexpr bool valid() const noexcept {
    return handle != 0 && va != 0 && size > 0;
  }

  [[nodiscard]] uint8_t* cpu_bytes() const noexcept {
    return static_cast<uint8_t*>(cpu_ptr);
  }
};

struct HsacoModule {
  ParsedHsaco parsed{};
  KfdBuffer code_bo{};

  [[nodiscard]] bool valid() const noexcept {
    return code_bo.valid() && !parsed.kernels.empty();
  }

  [[nodiscard]] const AqlKernelInfo* find_kernel(std::string_view name) const noexcept {
    return parsed.find_kernel(name);
  }

  [[nodiscard]] uint64_t kernel_object(const AqlKernelInfo& k) const noexcept {
    return code_bo.va + k.kd_offset;
  }
};

struct PrebakedDispatch {
  AqlKernelDispatchPacket packet{};
  size_t kernarg_offset = 0;
  size_t kernarg_size = 0;
};

struct PrebakedScalarPatch {
  size_t slab_byte_offset = 0;
  uint32_t size = 0;
};

// A launch that need not wait for the one before it. The two rules below keep the mark, except on a burst's first and last.
[[nodiscard]] constexpr uint16_t without_barrier(uint16_t header) noexcept {
  return static_cast<uint16_t>(header & ~(1u << 8u));
}

// Apply GFX11/GFX12 fence-scope rule across a single- or multi-dispatch burst:
//   - N == 1: barrier=1, acq=system(2), rel=(term ? system(2) : agent(1)), completion_signal=term
//   - N >= 2:
//       [0]:     barrier=1, acq=system(2), rel=agent(1),  completion_signal=0
//       [1..N-2]:barrier=1, acq=agent(1),  rel=agent(1),  completion_signal=0
//       [N-1]:   barrier=1, acq=agent(1),  rel=(term ? system(2) : agent(1)), completion_signal=term
// Keeping intermediate and non-waiting bursts at device scope (agent) eliminates
// unnecessary PCIe/QPI system-scope L2 flushes between GPU-to-GPU dispatches.
inline void apply_burst_fence_scopes(
    std::span<AqlKernelDispatchPacket> pkts,
    uint64_t terminal_signal_va,
    uint8_t entry_acq = kAqlFenceScopeSystem) noexcept {
  const size_t n = pkts.size();
  if (n == 0) return;
  const uint8_t tail_rel =
      (terminal_signal_va != 0ull) ? kAqlFenceScopeSystem : kAqlFenceScopeAgent;
  if (n == 1u) {
    pkts[0].header = make_aql_header(
        kAqlPacketTypeKernelDispatch, true, entry_acq, tail_rel);
    pkts[0].completion_signal = terminal_signal_va;
    return;
  }
  pkts[0].header = make_aql_header(
      kAqlPacketTypeKernelDispatch, true, entry_acq, kAqlFenceScopeAgent);
  pkts[0].completion_signal = 0;
  for (size_t i = 1; i + 1u < n; ++i) {
    const bool bar = ((pkts[i].header >> 8u) & 1u) != 0u;
    // Keep acq=agent even when bar=0 so concurrent dispatches invalidate L0/L1 and never read stale cache lines.
    pkts[i].header = make_aql_header(
        kAqlPacketTypeKernelDispatch, bar,
        kAqlFenceScopeAgent, kAqlFenceScopeAgent);
    pkts[i].completion_signal = 0;
  }
  pkts[n - 1u].header = make_aql_header(
      kAqlPacketTypeKernelDispatch, true, kAqlFenceScopeAgent, tail_rel);
  pkts[n - 1u].completion_signal = terminal_signal_va;
}

struct PrebakedAqlSequence {
  KfdBuffer owned_kernarg_slab{};
  uint8_t* slab_host_ptr = nullptr;
  uint64_t slab_dev_va = 0;
  size_t slab_bytes = 0;
  std::vector<PrebakedDispatch> dispatches;
  uint64_t completion_signal_va = 0;

  void bind_external_slab(void* host_ptr, uint64_t dev_va, size_t bytes) noexcept {
    slab_host_ptr = static_cast<uint8_t*>(host_ptr);
    slab_dev_va = dev_va;
    slab_bytes = bytes;
  }

  void bind_owned_slab() noexcept {
    slab_host_ptr = owned_kernarg_slab.cpu_bytes();
    slab_dev_va = owned_kernarg_slab.va;
    slab_bytes = owned_kernarg_slab.size;
  }

  template <typename T>
  [[nodiscard]] bool patch_scalar(size_t slab_byte_offset, const T& val) noexcept {
    static_assert(std::is_trivially_copyable_v<T>,
                  "Patched kernarg scalar must be trivially copyable");
    if (!slab_host_ptr || slab_byte_offset > slab_bytes ||
        sizeof(T) > slab_bytes - slab_byte_offset) {
      return false;
    }
    std::memcpy(slab_host_ptr + slab_byte_offset, &val, sizeof(T));
    return true;
  }

  [[nodiscard]] bool finalize_fence_scopes(
      uint64_t terminal_signal_va, std::string& err) noexcept {
    if (dispatches.empty()) {
      err = "Cannot finalize empty PrebakedAqlSequence";
      return false;
    }
    completion_signal_va = terminal_signal_va;
    const size_t n = dispatches.size();
    const uint8_t tail_rel =
        (terminal_signal_va != 0ull) ? kAqlFenceScopeSystem : kAqlFenceScopeAgent;
    if (n == 1u) {
      dispatches[0].packet.header = make_aql_header(
          kAqlPacketTypeKernelDispatch, true, kAqlFenceScopeSystem, tail_rel);
      dispatches[0].packet.completion_signal = terminal_signal_va;
      return true;
    }
    dispatches[0].packet.header = make_aql_header(
        kAqlPacketTypeKernelDispatch, true, kAqlFenceScopeSystem, kAqlFenceScopeAgent);
    dispatches[0].packet.completion_signal = 0;
    for (size_t i = 1; i + 1u < n; ++i) {
      const bool bar = ((dispatches[i].packet.header >> 8u) & 1u) != 0u;
      dispatches[i].packet.header = make_aql_header(
          kAqlPacketTypeKernelDispatch, bar,
          bar ? kAqlFenceScopeAgent : kAqlFenceScopeNone, kAqlFenceScopeAgent);
      dispatches[i].packet.completion_signal = 0;
    }
    dispatches[n - 1u].packet.header = make_aql_header(
        kAqlPacketTypeKernelDispatch, true, kAqlFenceScopeAgent, tail_rel);
    dispatches[n - 1u].packet.completion_signal = terminal_signal_va;
    return true;
  }
};

// ---------------------------------------------------------------------------
// Direct /dev/kfd User-Mode AQL Runtime
// ---------------------------------------------------------------------------

struct KfdRuntimeConfig {
  uint32_t device_ordinal = 0;
  size_t queue_ring_packets = 4096;  // Power of 2; 4096 * 64 = 256 KiB
  uint32_t queue_priority = 7;
  uint32_t queue_percentage = kfd::kMaxQueuePercentage;
  bool enable_profiling = false;
  bool kprof = false;
  bool probe_ext_coherent = true;
  bool prefer_ext_coherent = false;
  bool prefer_noncoherent_apu = false;  // Opt-in MTYPE_NC (GL2 + 32 MiB MALL) for unified-memory APUs (safe under acq/rel=system bursts)
  bool doorbell_write_index_minus_one = true;
  bool use_kfd_events = false;
  uint32_t wait_timeout_ms = 2;
  uint32_t max_wait_total_ms = 30000;
  uint32_t spin_timeout_us = 50;
  uint64_t host_reserve_bytes = 0;
};

class KfdRuntime {
 public:
  explicit KfdRuntime(
      KfdRuntimeConfig cfg = {},
      KfdSyscallOps ops = make_posix_kfd_syscall_ops())
      : cfg_(cfg), ops_(std::move(ops)) {}

  ~KfdRuntime() { shutdown(); }

  KfdRuntime(const KfdRuntime&) = delete;
  KfdRuntime& operator=(const KfdRuntime&) = delete;

  [[nodiscard]] bool init(std::string& err) {
    if (initialized_) return true;

    if (cfg_.queue_ring_packets < 16u ||
        (cfg_.queue_ring_packets & (cfg_.queue_ring_packets - 1u)) != 0u) {
      err = "queue_ring_packets must be a power of 2 >= 16";
      return false;
    }

    // 1. Discover KFD compute nodes.
    auto nodes = ops_.discover_topology_fn(err);
    if (nodes.empty()) {
      if (err.empty()) err = "No KFD compute nodes discovered";
      return false;
    }
    if (cfg_.device_ordinal >= nodes.size()) {
      err = "Requested device_ordinal out of range";
      return false;
    }
    node_ = nodes[cfg_.device_ordinal];

    // 2. Wake GFX/MES out of runtime idle BEFORE opening /dev/kfd, then open /dev/kfd.
    render_path_ = "/dev/dri/renderD" + std::to_string(node_.drm_render_minor);
    wake_gpu_drm_locked();
    int err_no = 0;
    kfd_fd_ = ops_.open_fn("/dev/kfd", O_RDWR | O_CLOEXEC, err_no);
    if (kfd_fd_ < 0) {
      err = detail::format_errno("Failed to open /dev/kfd", err_no);
      return false;
    }

    kfd::KfdGetVersionArgs ver{};
    if (ops_.ioctl_fn(kfd_fd_, kfd::kIocGetVersion, &ver, err_no) < 0) {
      err = detail::format_errno("AMDKFD_IOC_GET_VERSION failed", err_no);
      shutdown();
      return false;
    }
    if (ver.major_version != 1u) {
      err = "Unsupported KFD ioctl major version: " +
            std::to_string(ver.major_version);
      shutdown();
      return false;
    }
    kfd_version_ = ver;

    // 3. Open /dev/dri/renderD<minor> and bind VM.
    drm_fd_ = ops_.open_fn(render_path_.c_str(), O_RDWR | O_CLOEXEC, err_no);
    if (drm_fd_ < 0) {
      err = detail::format_errno("Failed to open " + render_path_, err_no);
      shutdown();
      return false;
    }

    kfd::KfdAcquireVmArgs vm_args{};
    vm_args.drm_fd = static_cast<uint32_t>(drm_fd_);
    vm_args.gpu_id = node_.gpu_id;
    {
      const uint64_t deadline_ns = ops_.now_ns_fn() + 500ull * 1000000ull;
      int vm_rc = -1;
      for (;;) {
        vm_rc = ops_.ioctl_fn(kfd_fd_, kfd::kIocAcquireVm, &vm_args, err_no);
        if (vm_rc == 0 || err_no != EBUSY || ops_.now_ns_fn() >= deadline_ns) {
          break;
        }
        ops_.sleep_us_fn(2000u);
      }
      if (vm_rc < 0) {
        err = detail::format_errno("AMDKFD_IOC_ACQUIRE_VM failed", err_no);
        shutdown();
        return false;
      }
    }

    // 4. Query process GPUVM/LDS/scratch apertures (two-step protocol).
    kfd::KfdGetProcessAperturesNewArgs ap_args{};
    ap_args.kfd_process_device_apertures_ptr = 0;
    ap_args.num_of_nodes = 0;
    if (ops_.ioctl_fn(kfd_fd_, kfd::kIocGetProcessAperturesNew, &ap_args, err_no) < 0) {
      err = detail::format_errno(
          "AMDKFD_IOC_GET_PROCESS_APERTURES_NEW count query failed", err_no);
      shutdown();
      return false;
    }
    if (ap_args.num_of_nodes == 0) {
      err = "AMDKFD_IOC_GET_PROCESS_APERTURES_NEW returned 0 nodes";
      shutdown();
      return false;
    }
    std::vector<kfd::KfdProcessDeviceApertures> ap_list(ap_args.num_of_nodes);
    ap_args.kfd_process_device_apertures_ptr =
        reinterpret_cast<uint64_t>(ap_list.data());
    if (ops_.ioctl_fn(kfd_fd_, kfd::kIocGetProcessAperturesNew, &ap_args, err_no) < 0) {
      err = detail::format_errno(
          "AMDKFD_IOC_GET_PROCESS_APERTURES_NEW failed", err_no);
      shutdown();
      return false;
    }
    bool found_ap = false;
    for (uint32_t i = 0; i < ap_args.num_of_nodes && i < ap_list.size(); ++i) {
      if (ap_list[i].gpu_id == node_.gpu_id) {
        apertures_ = ap_list[i];
        found_ap = true;
        break;
      }
    }
    if (!found_ap) {
      err = "No process aperture returned for gpu_id " +
            std::to_string(node_.gpu_id);
      shutdown();
      return false;
    }

    // 5. Enable KFD user runtime (required for GFX11 CP packet fetch).
    {
      kfd::KfdRuntimeEnableArgs rt_args{};
      rt_args.r_debug = 0;
      rt_args.mode_mask = kfd::kRuntimeEnableModeEnableMask;
      rt_args.capabilities_mask = 0;
      if (ops_.ioctl_fn(kfd_fd_, kfd::kIocRuntimeEnable, &rt_args, err_no) < 0) {
        if (err_no != ENOTTY && err_no != ENOSYS) {
          err = detail::format_errno("AMDKFD_IOC_RUNTIME_ENABLE failed", err_no);
          shutdown();
          return false;
        }
      } else {
        runtime_enabled_ = true;
      }
    }

    // 6. Optionally probe EXT_COHERENT support cleanly.
    if (cfg_.probe_ext_coherent) {
      KfdBuffer probe{};
      std::string probe_err;
      const uint32_t probe_flags = kfd::kAllocMemFlagGtt |
                                   kfd::kAllocMemFlagWritable |
                                   kfd::kAllocMemFlagPublic |
                                   kfd::kAllocMemFlagCoherent |
                                   kfd::kAllocMemFlagExtCoherent;
      if (alloc_buffer_with_flags(4096u, 4096u, probe_flags, false, false, false,
                                  probe, probe_err)) {
        ext_coherent_supported_ = true;
        free_buffer(probe);
      } else {
        ext_coherent_supported_ = false;
      }
    }

    // 7. Create user-mode AQL queue, doorbell, event page, and batch signal.
    if (!init_aql_queue(err)) {
      shutdown();
      return false;
    }

    initialized_ = true;
    return true;
  }

  void shutdown() {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    int err_no = 0;
    if (event_id_ != 0 && kfd_fd_ >= 0) {
      kfd::KfdDestroyEventArgs dargs{};
      dargs.event_id = event_id_;
      (void)ops_.ioctl_fn(kfd_fd_, kfd::kIocDestroyEvent, &dargs, err_no);
      event_id_ = 0;
    }
    if (event_page_map_ != nullptr) {
      (void)ops_.munmap_fn(event_page_map_, event_page_bytes_, err_no);
      event_page_map_ = nullptr;
      event_page_bytes_ = 0;
    }
    if (queue_created_ && kfd_fd_ >= 0) {
      kfd::KfdDestroyQueueArgs qargs{};
      qargs.queue_id = queue_id_;
      (void)ops_.ioctl_fn(kfd_fd_, kfd::kIocDestroyQueue, &qargs, err_no);
      queue_created_ = false;
      queue_id_ = 0;
    }
    if (doorbell_map_ != nullptr) {
      (void)ops_.munmap_fn(doorbell_map_, doorbell_map_bytes_, err_no);
      doorbell_map_ = nullptr;
      doorbell_map_bytes_ = 0;
      doorbell_ptr_ = nullptr;
    }

    ctrl_ = nullptr;
    ring_pkts_ = nullptr;
    batch_signal_ = nullptr;
    free_buffer(signal_buf_);
    free_buffer(scratch_buf_);
    free_buffer(cwsr_buf_);
    free_buffer(eop_buf_);
    free_buffer(ring_buf_);
    free_buffer(ctrl_buf_);
    vis_vram_used_bytes_.store(0u, std::memory_order_relaxed);

    if (runtime_enabled_ && kfd_fd_ >= 0) {
      kfd::KfdRuntimeEnableArgs rt_args{};
      rt_args.r_debug = 0;
      rt_args.mode_mask = 0;
      rt_args.capabilities_mask = 0;
      (void)ops_.ioctl_fn(kfd_fd_, kfd::kIocRuntimeEnable, &rt_args, err_no);
      runtime_enabled_ = false;
    }

    if (kfd_fd_ >= 0) {
      (void)ops_.close_fn(kfd_fd_, err_no);
      kfd_fd_ = -1;
    }
    if (drm_fd_ >= 0) {
      (void)ops_.close_fn(drm_fd_, err_no);
      drm_fd_ = -1;
    }
    has_pending_work_ = false;
    last_dispatch_ns_ = 0;
    initialized_ = false;
  }

  [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
  [[nodiscard]] const KfdRuntimeConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] const KfdTopologyNode& node() const noexcept { return node_; }
  [[nodiscard]] const kfd::KfdProcessDeviceApertures& apertures() const noexcept {
    return apertures_;
  }
  [[nodiscard]] const kfd::KfdGetVersionArgs& kfd_version() const noexcept {
    return kfd_version_;
  }
  [[nodiscard]] bool ext_coherent_supported() const noexcept {
    return ext_coherent_supported_;
  }
  [[nodiscard]] bool is_discrete_vram() const noexcept {
    return node_.is_discrete_vram();
  }
  [[nodiscard]] uint64_t read_vram_free_bytes() const noexcept {
    if (!node_.is_discrete_vram() || node_.drm_render_minor == 0) return 0;
    const std::string base =
        "/sys/class/drm/renderD" + std::to_string(node_.drm_render_minor) + "/device/";
    uint64_t total = 0, used = 0;
    std::ifstream ft(base + "mem_info_vram_total");
    std::ifstream fu(base + "mem_info_vram_used");
    if (!(ft >> total) || !(fu >> used) || total <= used) return 0;
    return total - used;
  }
  [[nodiscard]] uint32_t queue_id() const noexcept { return queue_id_; }
  [[nodiscard]] uint32_t event_id() const noexcept { return event_id_; }
  [[nodiscard]] uint64_t write_dispatch_id() const noexcept {
    return ctrl_ ? __atomic_load_n(&ctrl_->write_dispatch_id, __ATOMIC_ACQUIRE) : 0;
  }
  [[nodiscard]] uint64_t read_dispatch_id() const noexcept {
    return ctrl_ ? __atomic_load_n(&ctrl_->read_dispatch_id, __ATOMIC_ACQUIRE) : 0;
  }
  [[nodiscard]] uint64_t batch_signal_va() const noexcept {
    return signal_buf_.va;
  }
  [[nodiscard]] const AqlSignal* batch_signal() const noexcept {
    return batch_signal_;
  }
  [[nodiscard]] uint64_t last_dispatch_duration_ticks() const noexcept {
    if (!batch_signal_ || batch_signal_->end_ts < batch_signal_->start_ts) return 0;
    return batch_signal_->end_ts - batch_signal_->start_ts;
  }
  // Per-kernel host-timed profile (ANNUL_AQL_KPROF=1). Each dispatch is submitted and waited on
  // alone, so every call carries one submit+wait round trip; the smallest row shows that floor.
  [[nodiscard]] bool kprof_enabled() const noexcept { return cfg_.kprof; }
  void kprof_record(const std::string& name, double us) {
    auto& st = kprof_stats_[name];
    ++st.calls;
    st.us += us;
  }
  void kprof_reset() noexcept { kprof_stats_.clear(); }
  void kprof_dump_and_reset(std::string_view label) {
    if (kprof_stats_.empty()) return;
    std::vector<std::pair<std::string, KprofStat>> rows(kprof_stats_.begin(), kprof_stats_.end());
    std::sort(rows.begin(), rows.end(),
              [](const auto& a, const auto& b) { return a.second.us > b.second.us; });
    double total = 0.0, floor_us = std::numeric_limits<double>::infinity();
    uint64_t calls = 0;
    for (const auto& r : rows) {
      total += r.second.us;
      calls += r.second.calls;
      floor_us = std::min(floor_us, r.second.us / static_cast<double>(r.second.calls));
    }
    std::fprintf(stderr, "\n[catalyst-aql kprof] %.*s (sum=%.3f ms, dispatches=%llu, floor=%.1f us/call)\n",
                 static_cast<int>(label.size()), label.data(), 1e-3 * total,
                 static_cast<unsigned long long>(calls), floor_us);
    for (size_t i = 0; i < std::min<size_t>(rows.size(), 64u); ++i) {
      const auto& [name, st] = rows[i];
      std::fprintf(stderr, "  %5.1f%%  %9.3f ms  %6llu x  avg=%8.2f us  %s\n",
                   100.0 * st.us / std::max(1e-9, total), 1e-3 * st.us,
                   static_cast<unsigned long long>(st.calls), st.us / static_cast<double>(st.calls), name.c_str());
    }
    std::fflush(stderr);
    kprof_reset();
  }
  [[nodiscard]] const KfdBuffer& cwsr_buffer() const noexcept { return cwsr_buf_; }
  [[nodiscard]] const KfdBuffer& ring_buffer() const noexcept { return ring_buf_; }
  [[nodiscard]] const KfdBuffer& ctrl_buffer() const noexcept { return ctrl_buf_; }
  [[nodiscard]] const KfdBuffer& eop_buffer() const noexcept { return eop_buf_; }

  [[nodiscard]] uint64_t vis_vram_budget_bytes() const noexcept {
    return node_.vis_vram_scratch_budget_bytes();
  }

  [[nodiscard]] uint64_t vis_vram_used_bytes() const noexcept {
    return vis_vram_used_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint32_t flags_for_kind(KfdMemKind kind) const noexcept {
    if (kind == KfdMemKind::DeviceLocal && node_.is_discrete_vram()) {
      // Private device-local GDDR6 VRAM: omit kAllocMemFlagPublic so multi-GiB weights
      // and KV pools never occupy CPU-visible PCIe BAR aperture on X99 / multi-GPU hosts.
      return kfd::kAllocMemFlagVram | kfd::kAllocMemFlagWritable;
    }
    if (kind == KfdMemKind::CoherentData && node_.is_discrete_vram() && node_.has_large_rebar()) {
      // Discrete GPU CPU-visible ReBAR VRAM (reserved for small hot scratch only;
      // non-ReBAR discrete GPUs try public VRAM in alloc_buffer first and fall back to GTT).
      return kfd::kAllocMemFlagVram | kfd::kAllocMemFlagWritable | kfd::kAllocMemFlagPublic;
    }
    uint32_t f = kfd::kAllocMemFlagGtt | kfd::kAllocMemFlagWritable |
                 kfd::kAllocMemFlagPublic | kfd::kAllocMemFlagCoherent;
    switch (kind) {
      case KfdMemKind::CoherentData:
      case KfdMemKind::DeviceLocal:
        if (!node_.is_discrete_vram()) {
          // On unified-memory APUs (e.g. RDNA3.5 gfx1151), KFD COHERENT without EXT_COHERENT
          // forces MTYPE_UC (bypassing GL2 + 32 MiB MALL Infinity Cache). Honor explicit
          // ANNUL_APU_COHERENCY=legacy|ext|nc env override first, else cfg_.prefer_noncoherent_apu.
          const char* apu_coh = std::getenv("ANNUL_APU_COHERENCY");
          if (apu_coh != nullptr) {
            const std::string_view sv(apu_coh);
            if (sv == "nc") {
              f &= ~kfd::kAllocMemFlagCoherent;
              break;
            }
            if (sv == "ext" && ext_coherent_supported_) {
              f |= kfd::kAllocMemFlagExtCoherent;
              break;
            }
            if (sv == "legacy") {
              break;
            }
          } else if (cfg_.prefer_noncoherent_apu) {
            f &= ~kfd::kAllocMemFlagCoherent;
            break;
          }
        }
        if (cfg_.prefer_ext_coherent && ext_coherent_supported_) {
          f |= kfd::kAllocMemFlagExtCoherent;
        }
        break;
      case KfdMemKind::HostStaging:
        // Small CPU<->GPU shared metadata, kernarg slabs, and readback staging buffers MUST
        // stay CPU-coherent on APUs so chained async bursts (wait_completion=false) never
        // suffer stale CPU writes or lost dirty GL2 lines under MTYPE_NC.
        if (cfg_.prefer_ext_coherent && ext_coherent_supported_) {
          f |= kfd::kAllocMemFlagExtCoherent;
        }
        break;
      case KfdMemKind::UncachedSignal:
        f |= kfd::kAllocMemFlagUncached;
        if (ext_coherent_supported_) {
          f |= kfd::kAllocMemFlagExtCoherent;
        }
        break;
      case KfdMemKind::ExecutableCode:
        f |= kfd::kAllocMemFlagExecutable;
        break;
      case KfdMemKind::AqlQueueRing:
        f |= kfd::kAllocMemFlagAqlQueueMem |
             kfd::kAllocMemFlagUncached |
             kfd::kAllocMemFlagExecutable;
        break;
    }
    return f;
  }

  [[nodiscard]] bool alloc_buffer(
      size_t bytes,
      size_t alignment,
      KfdMemKind kind,
      bool map_cpu,
      bool map_gpu,
      KfdBuffer& out,
      std::string& err) {
    if (kfd_fd_ < 0 || drm_fd_ < 0) {
      err = "KfdRuntime is not open";
      return false;
    }
    const bool is_aql = (kind == KfdMemKind::AqlQueueRing);
    // On discrete GPUs with large ReBAR (CPU-visible BAR >= 4 GiB), prefer PUBLIC VRAM
    // for CoherentData allocations so hot buffers sit in GDDR6 with direct CPU access
    // (tracking against vis_vram_used_bytes_ and falling back to GTT if rejected or full).
    if (kind == KfdMemKind::CoherentData && node_.is_discrete_vram() && node_.has_large_rebar()) {
      const size_t page_sz = std::max<size_t>(ops_.page_size_fn(), 4096u);
      const size_t aligned_bytes = detail::align_up_sz(bytes, page_sz);
      if (aligned_bytes > 0 && try_charge_vis_vram(aligned_bytes)) {
        // Discrete VRAM with ReBAR: omit Coherent/ExtCoherent so weights & KV cache cleanly in L2/MALL.
        const uint32_t vflags = kfd::kAllocMemFlagVram | kfd::kAllocMemFlagWritable |
                                kfd::kAllocMemFlagPublic;
        std::string verr;
        if (alloc_buffer_with_flags(bytes, alignment, vflags, false, map_cpu, map_gpu, out, verr)) {
          out.vis_vram_charged = aligned_bytes;
          return true;
        }
        release_vis_vram(aligned_bytes);
      }
      const uint32_t gtt_flags = flags_for_kind(KfdMemKind::HostStaging);
      return alloc_buffer_with_flags(
          bytes, alignment, gtt_flags, false, map_cpu, map_gpu, out, err);
    }
    const uint32_t flags = flags_for_kind(kind);
    return alloc_buffer_with_flags(
        bytes, alignment, flags, is_aql, map_cpu, map_gpu, out, err);
  }

  [[nodiscard]] bool alloc_coherent_uma(
      size_t bytes, size_t alignment, KfdBuffer& out, std::string& err) {
    return alloc_buffer(
        bytes, alignment, KfdMemKind::CoherentData, true, true, out, err);
  }

  // Budget-guarded CPU-visible VRAM allocation for hot GPU scratch on discrete GPUs.
  // - APUs: coherent UMA GTT (alloc_coherent_uma).
  // - Discrete GPUs: tries CPU-mapped PUBLIC VRAM whenever aligned_bytes fits inside
  //   vis_vram_budget_bytes() (full vis_vram on ReBAR; 50% of vis_vram on >= 512 MiB BAR),
  //   reclaiming charged bytes in free_buffer(). Seamlessly falls back to private
  //   DeviceLocal VRAM when the budget is exceeded (e.g. 256 MiB BAR or oversized batch)
  //   or if KFD rejects PUBLIC VRAM.
  [[nodiscard]] bool alloc_scratch_vram(
      size_t bytes, size_t alignment, KfdBuffer& out, std::string& err) {
    if (kfd_fd_ < 0 || drm_fd_ < 0) {
      err = "KfdRuntime is not open";
      return false;
    }
    if (!node_.is_discrete_vram()) {
      return alloc_coherent_uma(bytes, alignment, out, err);
    }
    const size_t page_sz = std::max<size_t>(ops_.page_size_fn(), 4096u);
    const size_t aligned_bytes = detail::align_up_sz(bytes, page_sz);
    if (aligned_bytes > 0 && try_charge_vis_vram(aligned_bytes)) {
      const uint32_t vflags = kfd::kAllocMemFlagVram | kfd::kAllocMemFlagWritable |
                              kfd::kAllocMemFlagPublic;
      std::string verr;
      if (alloc_buffer_with_flags(bytes, alignment, vflags, false, true, true, out, verr)) {
        out.vis_vram_charged = aligned_bytes;
        return true;
      }
      release_vis_vram(aligned_bytes);
    }
    return alloc_device_local(bytes, alignment, out, err);
  }

  // Explicit host-RAM GTT coherent allocation for CPU-readback buffers (logits, taps) on
  // discrete GPUs so CPU memcpy reads host RAM (~40 GB/s) instead of uncached PCIe BAR (~16 MB/s).
  [[nodiscard]] bool alloc_coherent_gtt(
      size_t bytes, size_t alignment, KfdBuffer& out, std::string& err) {
    if (kfd_fd_ < 0 || drm_fd_ < 0) {
      err = "KfdRuntime is not open";
      return false;
    }
    const uint32_t flags = flags_for_kind(KfdMemKind::HostStaging);
    return alloc_buffer_with_flags(bytes, alignment, flags, false, true, true, out, err);
  }

  [[nodiscard]] bool alloc_device_local(
      size_t bytes, size_t alignment, KfdBuffer& out, std::string& err) {
    if (node_.is_discrete_vram()) {
      return alloc_buffer(
          bytes, alignment, KfdMemKind::DeviceLocal, false, true, out, err);
    }
    return alloc_coherent_uma(bytes, alignment, out, err);
  }

  [[nodiscard]] bool alloc_host_staging(
      size_t bytes, size_t alignment, KfdBuffer& out, std::string& err) {
    return alloc_buffer(
        bytes, alignment, KfdMemKind::HostStaging, true, true, out, err);
  }

  // GPU-only bands borrow an address from an owning PROT_NONE reservation.
  // No CPU mapping is installed, so freeing a band cannot punch a hole in it.
  [[nodiscard]] bool reserve_gpu_range(size_t bytes, KfdBuffer& range, std::string& err) {
    const size_t page = std::max<size_t>(ops_.page_size_fn(), 4096u);
    if (!bytes || bytes % page || range.va || kfd_fd_ < 0) {
      err = "Invalid GPU address reservation";
      return false;
    }
    return reserve_address(bytes, 2ull << 20, page, range, err);
  }

  [[nodiscard]] bool back_gpu_range(const KfdBuffer& range, size_t offset, size_t bytes,
                                    KfdBuffer& band, std::string& err,
                                    KfdMemKind kind = KfdMemKind::CoherentData) {
    const size_t page = std::max<size_t>(ops_.page_size_fn(), 4096u);
    if (!range.va_reserved || range.handle || !range.va || band.va || !bytes ||
        offset % page || bytes % page || offset > range.size || bytes > range.size - offset) {
      err = "Invalid GPU backing interval";
      return false;
    }
    return alloc_buffer_with_flags(bytes, page, flags_for_kind(kind),
                                   false, false, true, band, err, range.va + offset);
  }

  // GPU-only bands need a CPU alias only for fenced page migration. Keep
  // the parent GPU VA reservation intact, even on a failed CPU mapping.
  [[nodiscard]] bool map_band_alias(KfdBuffer& band, std::string& err) {
    if (!band.gpu_mapped || !band.handle || band.va_reserved || !band.size) {
      err = "invalid KFD band alias";
      return false;
    }
    if (band.cpu_mapped) return band.cpu_ptr != nullptr;
    int e = 0;
    void* ptr = ops_.mmap_fn(nullptr, band.size, PROT_READ | PROT_WRITE,
                             MAP_SHARED, drm_fd_, band.mmap_offset, e);
    if (!ptr || ptr == MAP_FAILED) {
      err = detail::format_errno("KFD migration alias failed", e);
      return false;
    }
    band.cpu_ptr = ptr;
    band.cpu_mapped = true;
    return true;
  }

  void free_buffer(KfdBuffer& buf) {
    if (buf.vis_vram_charged > 0) {
      release_vis_vram(buf.vis_vram_charged);
      buf.vis_vram_charged = 0;
    }
    if (!buf.va_reserved && buf.handle == 0 && !buf.cpu_mapped && !buf.gpu_mapped) {
      buf = {};
      return;
    }
    int err_no = 0;
    if (buf.gpu_mapped && buf.handle != 0 && kfd_fd_ >= 0) {
      uint32_t dev_id = node_.gpu_id;
      kfd::KfdUnmapMemoryFromGpuArgs uargs{};
      uargs.handle = buf.handle;
      uargs.device_ids_array_ptr = reinterpret_cast<uint64_t>(&dev_id);
      uargs.n_devices = 1u;
      uargs.n_success = 0u;
      (void)ops_.ioctl_fn(kfd_fd_, kfd::kIocUnmapMemoryFromGpu, &uargs, err_no);
      buf.gpu_mapped = false;
    }
    if (!buf.va_reserved && buf.cpu_mapped && buf.cpu_ptr) {
      (void)ops_.munmap_fn(buf.cpu_ptr, buf.size, err_no);
      buf.cpu_mapped = false;
    }
    if (buf.va != 0 && buf.va_reserved) {
      if (buf.is_aql_mirror && buf.cpu_mapped) {
        (void)ops_.munmap_fn(reinterpret_cast<void*>(buf.va), buf.size, err_no);
        (void)ops_.munmap_fn(
            reinterpret_cast<void*>(buf.va + buf.size), buf.size, err_no);
      } else {
        (void)ops_.munmap_fn(reinterpret_cast<void*>(buf.va), buf.va_size, err_no);
      }
      buf.cpu_mapped = false;
      buf.va_reserved = false;
    }
    if (buf.handle != 0 && kfd_fd_ >= 0) {
      kfd::KfdFreeMemoryOfGpuArgs fargs{};
      fargs.handle = buf.handle;
      (void)ops_.ioctl_fn(kfd_fd_, kfd::kIocFreeMemoryOfGpu, &fargs, err_no);
      buf.handle = 0;
    }
    buf = {};
  }

  // Load an ELF64 .hsaco code object into an EXECUTABLE GPU BO.
  [[nodiscard]] bool load_hsaco_bytes(
      std::span<const uint8_t> elf_bytes,
      HsacoModule& out,
      std::string& err) {
    out = {};
    if (!initialized_) {
      err = "KfdRuntime not initialized";
      return false;
    }
    if (!parse_hsaco_bytes(elf_bytes, out.parsed, err)) {
      return false;
    }
    if (!alloc_buffer(out.parsed.load_image.size() + 4096u,
                      4096u,
                      KfdMemKind::ExecutableCode,
                      true,
                      true,
                      out.code_bo,
                      err)) {
      out = {};
      return false;
    }
    std::memcpy(out.code_bo.cpu_ptr,
                out.parsed.load_image.data(),
                out.parsed.load_image.size());
    if (out.code_bo.size > out.parsed.load_image.size()) {
      std::memset(out.code_bo.cpu_bytes() + out.parsed.load_image.size(),
                  0,
                  out.code_bo.size - out.parsed.load_image.size());
    }
    std::atomic_thread_fence(std::memory_order_release);
    return true;
  }

  [[nodiscard]] bool load_hsaco_file(
      const std::string& path, HsacoModule& out, std::string& err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
      err = "Failed to open HSACO file: " + path;
      return false;
    }
    const std::streamsize fsize = ifs.tellg();
    if (fsize <= 0) {
      err = "HSACO file is empty: " + path;
      return false;
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(fsize));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(bytes.data()), fsize)) {
      err = "Failed to read HSACO file: " + path;
      return false;
    }
    return load_hsaco_bytes(bytes, out, err);
  }

  void unload_hsaco(HsacoModule& mod) {
    free_buffer(mod.code_bo);
    mod.parsed = {};
  }

  // Construct a 64-byte AQL dispatch packet from block grid & workgroup dims.
  [[nodiscard]] bool make_dispatch_packet(
      const HsacoModule& mod,
      const AqlKernelInfo& kernel,
      uint64_t kernarg_va,
      uint32_t grid_blocks_x,
      uint32_t grid_blocks_y,
      uint32_t grid_blocks_z,
      uint16_t block_dim_x,
      uint16_t block_dim_y,
      uint16_t block_dim_z,
      AqlKernelDispatchPacket& out,
      std::string& err,
      uint32_t dynamic_lds_bytes = 0) const noexcept {
    if (grid_blocks_x == 0 || grid_blocks_y == 0 || grid_blocks_z == 0 ||
        block_dim_x == 0 || block_dim_y == 0 || block_dim_z == 0) {
      err = "Grid and block dimensions must be non-zero";
      return false;
    }
    const uint64_t gx_items =
        static_cast<uint64_t>(grid_blocks_x) * static_cast<uint64_t>(block_dim_x);
    const uint64_t gy_items =
        static_cast<uint64_t>(grid_blocks_y) * static_cast<uint64_t>(block_dim_y);
    const uint64_t gz_items =
        static_cast<uint64_t>(grid_blocks_z) * static_cast<uint64_t>(block_dim_z);
    if (gx_items > 0xFFFFFFFFull || gy_items > 0xFFFFFFFFull ||
        gz_items > 0xFFFFFFFFull) {
      err = "Grid work-item count overflows uint32_t";
      return false;
    }
    const uint16_t dims =
        (grid_blocks_z > 1u || block_dim_z > 1u)
            ? 3u
            : ((grid_blocks_y > 1u || block_dim_y > 1u) ? 2u : 1u);

    out = {};
    out.header = make_aql_header(
        kAqlPacketTypeKernelDispatch, true, kAqlFenceScopeSystem, kAqlFenceScopeSystem);
    out.setup = make_aql_setup(dims);
    out.workgroup_size_x = block_dim_x;
    out.workgroup_size_y = block_dim_y;
    out.workgroup_size_z = block_dim_z;
    out.reserved0 = 0;
    out.grid_size_x = static_cast<uint32_t>(gx_items);
    out.grid_size_y = static_cast<uint32_t>(gy_items);
    out.grid_size_z = static_cast<uint32_t>(gz_items);
    out.private_segment_size = kernel.private_segment_fixed_size;
    out.group_segment_size =
        kernel.group_segment_fixed_size + dynamic_lds_bytes;
    out.kernel_object = mod.kernel_object(kernel);
    out.kernarg_address = kernarg_va;
    out.reserved2 = 0;
    out.completion_signal = 0;
    return true;
  }

  [[nodiscard]] HiddenKernargContext hidden_kernarg_context() const noexcept {
    HiddenKernargContext ctx{};
    ctx.group_segment_aperture_base_hi =
        static_cast<uint32_t>(apertures_.lds_base >> 32);
    ctx.private_segment_aperture_base_hi =
        static_cast<uint32_t>(apertures_.scratch_base >> 32);
    ctx.queue_va = ctrl_buf_.va;
    return ctx;
  }

  [[nodiscard]] bool submit_single_dispatch(
      const HsacoModule& mod,
      const AqlKernelInfo& kernel,
      uint64_t kernarg_va,
      uint32_t grid_blocks_x,
      uint32_t grid_blocks_y,
      uint32_t grid_blocks_z,
      uint16_t block_dim_x,
      uint16_t block_dim_y,
      uint16_t block_dim_z,
      bool wait_completion,
      std::string& err,
      uint32_t dynamic_lds_bytes = 0) {
    AqlKernelDispatchPacket pkt{};
    if (!make_dispatch_packet(mod,
                              kernel,
                              kernarg_va,
                              grid_blocks_x,
                              grid_blocks_y,
                              grid_blocks_z,
                              block_dim_x,
                              block_dim_y,
                              block_dim_z,
                              pkt,
                              err,
                              dynamic_lds_bytes)) {
      return false;
    }
    return submit_raw_burst(
        std::span<AqlKernelDispatchPacket>(&pkt, 1u), wait_completion, err);
  }

  [[nodiscard]] bool submit_raw_burst(
      std::span<AqlKernelDispatchPacket> pkts,
      bool wait_completion,
      std::string& err) {
    if (!initialized_) {
      err = "KfdRuntime not initialized";
      return false;
    }
    if (pkts.empty()) return true;
    if (pkts.size() > cfg_.queue_ring_packets) {
      err = "Burst packet count exceeds AQL ring capacity";
      return false;
    }

    std::lock_guard<std::mutex> lock(queue_mutex_);
    const uint64_t term_sig = wait_completion ? signal_buf_.va : 0ull;
    const uint8_t entry_acq = has_pending_work_ ? kAqlFenceScopeAgent : kAqlFenceScopeSystem;
    apply_burst_fence_scopes(pkts, term_sig, entry_acq);
    if (wait_completion) {
      reset_signal(batch_signal_);
    }
    if (!emit_packets_locked(pkts, err)) {
      return false;
    }
    if (!wait_completion) {
      has_pending_work_ = true;
      return true;
    }
    has_pending_work_ = false;
    return wait_signal_locked(batch_signal_, err);
  }

  [[nodiscard]] bool submit_prebaked(
      PrebakedAqlSequence& seq,
      bool wait_completion,
      std::string& err) {
    if (!initialized_) {
      err = "KfdRuntime not initialized";
      return false;
    }
    if (seq.dispatches.empty()) return true;
    if (seq.dispatches.size() > cfg_.queue_ring_packets) {
      err = "Prebaked burst exceeds AQL ring capacity";
      return false;
    }

    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (wait_completion) {
      reset_signal(batch_signal_);
    }
    const size_t n = seq.dispatches.size();
    const uint8_t entry_acq = has_pending_work_ ? kAqlFenceScopeAgent : kAqlFenceScopeSystem;
    scratch_pkts_.resize(n);
    for (size_t i = 0; i < n; ++i) {
      scratch_pkts_[i] = seq.dispatches[i].packet;
    }
    if (n > 1u && entry_acq != kAqlFenceScopeSystem) {
      scratch_pkts_[0].header = make_aql_header(
          kAqlPacketTypeKernelDispatch, true, entry_acq, kAqlFenceScopeAgent);
    }
    if (wait_completion) {
      if (scratch_pkts_[n - 1u].completion_signal == 0 || n == 1u) {
        scratch_pkts_[n - 1u].completion_signal = signal_buf_.va;
        scratch_pkts_[n - 1u].header = make_aql_header(
            kAqlPacketTypeKernelDispatch,
            true,
            (n == 1u) ? entry_acq : kAqlFenceScopeAgent,
            kAqlFenceScopeSystem);
      }
    } else {
      scratch_pkts_[n - 1u].completion_signal = 0;
      scratch_pkts_[n - 1u].header = make_aql_header(
          kAqlPacketTypeKernelDispatch,
          true,
          (n == 1u) ? entry_acq : kAqlFenceScopeAgent,
          kAqlFenceScopeAgent);
    }

    if (!emit_packets_locked(scratch_pkts_, err)) {
      return false;
    }
    if (!wait_completion) {
      has_pending_work_ = true;
      return true;
    }
    has_pending_work_ = false;
    return wait_signal_locked(batch_signal_, err);
  }

  [[nodiscard]] bool synchronize(std::string& err, bool force_barrier = false) {
    if (!initialized_) {
      err = "KfdRuntime not initialized";
      return false;
    }
    std::lock_guard<std::mutex> lock(queue_mutex_);
    const uint64_t wptr =
        __atomic_load_n(&ctrl_->write_dispatch_id, __ATOMIC_ACQUIRE);
    const uint64_t rptr =
        __atomic_load_n(&ctrl_->read_dispatch_id, __ATOMIC_ACQUIRE);
    if (!force_barrier && !has_pending_work_ && wptr == rptr) {
      return true;
    }

    AqlBarrierAndPacket barrier{};
    barrier.header = make_aql_header(
        kAqlPacketTypeBarrierAnd, true, kAqlFenceScopeSystem, kAqlFenceScopeSystem);
    barrier.completion_signal = signal_buf_.va;

    reset_signal(batch_signal_);
    if (!emit_raw_64b_locked(&barrier, 1u, err)) {
      return false;
    }
    has_pending_work_ = false;
    return wait_signal_locked(batch_signal_, err);
  }

 private:
  [[nodiscard]] bool alloc_buffer_with_flags(
      size_t bytes,
      size_t alignment,
      uint32_t flags,
      bool is_aql_mirror,
      bool map_cpu,
      bool map_gpu,
      KfdBuffer& out,
      std::string& err,
      uint64_t borrowed_va = 0) {
    out = {};
    if (bytes == 0) {
      err = "Cannot allocate zero-byte KFD buffer";
      return false;
    }
    const size_t page_sz = std::max<size_t>(ops_.page_size_fn(), 4096u);
    const size_t eff_align = std::max<size_t>(alignment, page_sz);
    const size_t aligned_bytes = detail::align_up_sz(bytes, page_sz);
    const size_t va_bytes = is_aql_mirror ? (aligned_bytes * 2u) : aligned_bytes;
    if (cfg_.host_reserve_bytes) {
      const uint64_t avail = read_linux_mem_available_bytes();
      if (avail <= cfg_.host_reserve_bytes || aligned_bytes > avail - cfg_.host_reserve_bytes) {
        err = "AQL allocation would consume host reserve or available memory is unknown";
        return false;
      }
    }

    if (borrowed_va) {
      out.va = borrowed_va;
    } else if (!reserve_address(va_bytes, eff_align, page_sz, out, err)) {
      return false;
    }
    out.size = aligned_bytes;
    out.flags = flags;
    out.is_aql_mirror = is_aql_mirror;
    return map_reserved_buffer(out, va_bytes, map_cpu, map_gpu, err);
  }

  bool reserve_address(size_t va_bytes, size_t eff_align, size_t page_sz,
                       KfdBuffer& out, std::string& err) {
    if (va_bytes > SIZE_MAX - eff_align) {
      err = "KFD VA reservation overflow";
      return false;
    }
    int err_no = 0;
    void* raw_map = ops_.mmap_fn(
        nullptr, va_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0, err_no);
    if (raw_map == MAP_FAILED || raw_map == nullptr) {
      err = detail::format_errno("KFD VA reservation mmap(PROT_NONE) failed", err_no);
      return false;
    }
    uint64_t va = reinterpret_cast<uint64_t>(raw_map);

    // If caller requested super-page alignment (e.g. 2 MiB) and raw_map wasn't
    // already aligned, retry with padding and trim unaligned prefix/suffix.
    if ((va & (eff_align - 1u)) != 0u && eff_align > page_sz) {
      (void)ops_.munmap_fn(raw_map, va_bytes, err_no);
      const size_t pad_bytes = va_bytes + eff_align;
      void* big_map = ops_.mmap_fn(
          nullptr, pad_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0, err_no);
      if (big_map == MAP_FAILED || big_map == nullptr) {
        err = detail::format_errno("Aligned KFD VA reservation failed", err_no);
        return false;
      }
      const uint64_t big_va = reinterpret_cast<uint64_t>(big_map);
      const uint64_t aligned_va =
          (big_va + (eff_align - 1u)) & ~static_cast<uint64_t>(eff_align - 1u);
      const size_t prefix = static_cast<size_t>(aligned_va - big_va);
      const size_t suffix = pad_bytes - prefix - va_bytes;
      if (prefix > 0) {
        (void)ops_.munmap_fn(reinterpret_cast<void*>(big_va), prefix, err_no);
      }
      if (suffix > 0) {
        (void)ops_.munmap_fn(
            reinterpret_cast<void*>(aligned_va + va_bytes), suffix, err_no);
      }
      va = aligned_va;
    }

    out.va = va;
    out.size = va_bytes;
    out.va_size = va_bytes;
    out.va_reserved = true;

    if (apertures_.gpuvm_limit > apertures_.gpuvm_base) {
      if (va < apertures_.gpuvm_base ||
          va_bytes > apertures_.gpuvm_limit || va > apertures_.gpuvm_limit - va_bytes) {
        err = "Reserved VA falls outside KFD GPUVM aperture";
        free_buffer(out);
        return false;
      }
    }

    return true;
  }

  bool map_reserved_buffer(KfdBuffer& out, size_t va_bytes, bool map_cpu, bool map_gpu,
                           std::string& err) {
    const auto va = out.va;
    const auto aligned_bytes = out.size;
    const auto flags = out.flags;
    const bool is_aql_mirror = out.is_aql_mirror;
    int err_no = 0;

    kfd::KfdAllocMemoryOfGpuArgs alloc_args{};
    alloc_args.va_addr = va;
    alloc_args.size = va_bytes;
    alloc_args.gpu_id = node_.gpu_id;
    alloc_args.flags = flags;
    if (ops_.ioctl_fn(kfd_fd_, kfd::kIocAllocMemoryOfGpu, &alloc_args, err_no) < 0) {
      err = detail::format_errno("AMDKFD_IOC_ALLOC_MEMORY_OF_GPU failed", err_no);
      free_buffer(out);
      return false;
    }
    out.handle = alloc_args.handle;
    out.mmap_offset = alloc_args.mmap_offset;

    if (map_cpu) {
      if (is_aql_mirror) {
        void* h0 = ops_.mmap_fn(reinterpret_cast<void*>(va),
                                aligned_bytes,
                                PROT_READ | PROT_WRITE,
                                MAP_SHARED | MAP_FIXED,
                                drm_fd_,
                                out.mmap_offset,
                                err_no);
        if (h0 == MAP_FAILED || h0 == nullptr) {
          err = detail::format_errno("AQL ring half-0 mmap failed", err_no);
          free_buffer(out);
          return false;
        }
        void* h1 = ops_.mmap_fn(reinterpret_cast<void*>(va + aligned_bytes),
                                aligned_bytes,
                                PROT_READ | PROT_WRITE,
                                MAP_SHARED | MAP_FIXED,
                                drm_fd_,
                                out.mmap_offset,
                                err_no);
        if (h1 == MAP_FAILED || h1 == nullptr) {
          err = detail::format_errno("AQL ring half-1 mmap failed", err_no);
          // Half-0 was mapped while half-1 wasn't; clean up cleanly.
          (void)ops_.munmap_fn(reinterpret_cast<void*>(va), aligned_bytes, err_no);
          (void)ops_.munmap_fn(
              reinterpret_cast<void*>(va + aligned_bytes), aligned_bytes, err_no);
          out.va_reserved = false;
          free_buffer(out);
          return false;
        }
        out.cpu_ptr = h0;
        out.cpu_mapped = true;
      } else {
        void* cp = ops_.mmap_fn(reinterpret_cast<void*>(va),
                                va_bytes,
                                PROT_READ | PROT_WRITE,
                                MAP_SHARED | MAP_FIXED,
                                drm_fd_,
                                out.mmap_offset,
                                err_no);
        if (cp == MAP_FAILED || cp == nullptr) {
          err = detail::format_errno("DRM render node mmap failed", err_no);
          free_buffer(out);
          return false;
        }
        out.cpu_ptr = cp;
        out.cpu_mapped = true;
      }
    }

    if (map_gpu) {
      uint32_t dev_id = node_.gpu_id;
      kfd::KfdMapMemoryToGpuArgs margs{};
      margs.handle = out.handle;
      margs.device_ids_array_ptr = reinterpret_cast<uint64_t>(&dev_id);
      margs.n_devices = 1u;
      margs.n_success = 0u;
      for (int attempt = 0; attempt < 8; ++attempt) {
        if (ops_.ioctl_fn(kfd_fd_, kfd::kIocMapMemoryToGpu, &margs, err_no) < 0) {
          err = detail::format_errno("AMDKFD_IOC_MAP_MEMORY_TO_GPU failed", err_no);
          free_buffer(out);
          return false;
        }
        if (margs.n_success >= 1u) break;
      }
      if (margs.n_success < 1u) {
        err = "AMDKFD_IOC_MAP_MEMORY_TO_GPU completed with n_success == 0";
        free_buffer(out);
        return false;
      }
      out.gpu_mapped = true;
    }

    return true;
  }

  [[nodiscard]] bool init_aql_queue(std::string& err) {
    const size_t page_sz = std::max<size_t>(ops_.page_size_fn(), 4096u);
    const size_t ring_bytes =
        cfg_.queue_ring_packets * sizeof(AqlKernelDispatchPacket);

    // 1. Control block (4096-byte page aligned, COHERENT|UNCACHED).
    if (!alloc_buffer(sizeof(AqlQueueControl),
                      4096u,
                      KfdMemKind::UncachedSignal,
                      true,
                      true,
                      ctrl_buf_,
                      err)) {
      return false;
    }
    std::memset(ctrl_buf_.cpu_ptr, 0, ctrl_buf_.size);
    ctrl_ = reinterpret_cast<AqlQueueControl*>(ctrl_buf_.cpu_ptr);

    // 2. AQL ring buffer (2x VA mirror via AQL_QUEUE_MEM).
    if (!alloc_buffer(ring_bytes,
                      4096u,
                      KfdMemKind::AqlQueueRing,
                      true,
                      true,
                      ring_buf_,
                      err)) {
      return false;
    }
    ring_pkts_ = reinterpret_cast<AqlKernelDispatchPacket*>(ring_buf_.cpu_ptr);
    for (size_t i = 0; i < cfg_.queue_ring_packets; ++i) {
      ring_pkts_[i] = AqlKernelDispatchPacket{};
      ring_pkts_[i].header = make_aql_header(kAqlPacketTypeInvalid, false, 0, 0);
    }

    // 3. EOP buffer (4096 bytes VRAM, fallback CoherentData) & CWSR buffer (EXECUTABLE!).
    {
      const uint32_t eop_vram_flags =
          kfd::kAllocMemFlagVram | kfd::kAllocMemFlagWritable |
          kfd::kAllocMemFlagExecutable | kfd::kAllocMemFlagNoSubstitute;
      std::string eop_err;
      if (!alloc_buffer_with_flags(
              4096u, 4096u, eop_vram_flags, false, false, true, eop_buf_, eop_err)) {
        if (!alloc_buffer(4096u,
                          4096u,
                          KfdMemKind::CoherentData,
                          false,
                          true,
                          eop_buf_,
                          err)) {
          return false;
        }
      }
    }

    // KFD kfd_queue_acquire_buffers checks exact BO mapping size:
    // cwsr_size + PAGE_ALIGN(simd_count * max_waves_per_simd * 32)
    // (0x3000 on gfx1035, 0xa000 on gfx1151, 0x10000 on gfx1201).
    const size_t wave_debug_bytes =
        (node_.simd_count > 0 && node_.max_waves_per_simd > 0)
            ? detail::align_up_sz(
                  static_cast<size_t>(node_.simd_count) *
                      static_cast<size_t>(node_.max_waves_per_simd) * 32u,
                  page_sz)
            : std::max<size_t>(node_.ctl_stack_size, 40960u);
    const size_t cwsr_bytes =
        static_cast<size_t>(node_.cwsr_size) + wave_debug_bytes;
    if (!alloc_buffer(cwsr_bytes,
                      4096u,
                      KfdMemKind::ExecutableCode,
                      true,
                      true,
                      cwsr_buf_,
                      err)) {
      return false;
    }
    std::memset(cwsr_buf_.cpu_ptr, 0, cwsr_buf_.size);

    // 4. Populate amd_queue_v2_t control block.
    ctrl_->type = kAqlQueueTypeMulti;
    ctrl_->features = kAqlQueueFeatureKernelDispatch;
    ctrl_->base_address = ring_buf_.va;
    ctrl_->doorbell_signal.kind = kAqlSignalKindDoorbell;
    ctrl_->doorbell_signal.value = 0;
    ctrl_->doorbell_signal_handle =
        ctrl_buf_.va + offsetof(AqlQueueControl, doorbell_signal);
    ctrl_->size = static_cast<uint32_t>(cfg_.queue_ring_packets);
    ctrl_->write_dispatch_id = 0;
    ctrl_->read_dispatch_id = 0;
    ctrl_->read_dispatch_id_field_base_byte_offset =
        static_cast<uint32_t>(offsetof(AqlQueueControl, read_dispatch_id));
    ctrl_->group_segment_aperture_base_hi =
        static_cast<uint32_t>(apertures_.lds_base >> 32);
    ctrl_->private_segment_aperture_base_hi =
        static_cast<uint32_t>(apertures_.scratch_base >> 32);
    {
      // Allocate GPU scratch backing for kernels with non-zero private_segment_fixed_size
      // (e.g. RDNA4 gfx1201 register spills). On GFX11/GFX12 COMPUTE_TMPRING_SIZE uses
      // bits [11:0] = max waves per SE (<= 1023) and bits [24:12] = per-wave bytes / 256.
      const uint32_t total_waves = std::max<uint32_t>(
          256u, std::min<uint32_t>(2048u, node_.simd_count * std::max<uint32_t>(1u, node_.max_waves_per_simd)));
      const uint32_t wave_bytes = 16384u;
      const size_t scratch_bytes = static_cast<size_t>(total_waves) * static_cast<size_t>(wave_bytes);
      const uint32_t scratch_vram_flags =
          kfd::kAllocMemFlagVram | kfd::kAllocMemFlagWritable | kfd::kAllocMemFlagNoSubstitute;
      std::string sc_err;
      bool sc_ok = alloc_buffer_with_flags(
          scratch_bytes, 4096u, scratch_vram_flags, false, false, true, scratch_buf_, sc_err);
      if (!sc_ok) {
        sc_ok = alloc_buffer(scratch_bytes, 4096u, KfdMemKind::CoherentData, false, true, scratch_buf_, sc_err);
      }
      if (sc_ok) {
        ctrl_->scratch_backing_memory_location = scratch_buf_.va;
        ctrl_->scratch_backing_memory_byte_size = scratch_buf_.size;
        ctrl_->scratch_wave64_lane_byte_size = wave_bytes / 64u;
        const uint32_t se_count = std::max<uint32_t>(1u, node_.array_count);
        const uint32_t waves_per_se = std::max<uint32_t>(1u, std::min<uint32_t>(1023u, total_waves / se_count));
        const uint32_t wavesize_256 = wave_bytes / 256u;
        ctrl_->compute_tmpring_size = (wavesize_256 << 12u) | (waves_per_se & 0x3FFu);
        ctrl_->scratch_resource_descriptor[0] = static_cast<uint32_t>(scratch_buf_.va & 0xFFFFFFFFull);
        ctrl_->scratch_resource_descriptor[1] = static_cast<uint32_t>((scratch_buf_.va >> 32u) & 0xFFFFull);
        ctrl_->scratch_resource_descriptor[2] = static_cast<uint32_t>(std::min<size_t>(scratch_buf_.size, 0xFFFFFFFFull));
        ctrl_->scratch_resource_descriptor[3] = 0x20000000u;
        {
          struct ScratchVaArgs { uint64_t va_addr; uint32_t gpu_id; uint32_t pad; };
          ScratchVaArgs sva{scratch_buf_.va, node_.gpu_id, 0u};
          const unsigned long kIocSetScratchVa = _IOWR('K', 0x11, ScratchVaArgs);
          int serr = 0;
          (void)ops_.ioctl_fn(kfd_fd_, kIocSetScratchVa, &sva, serr);
        }
      } else {
        ctrl_->compute_tmpring_size = 0;
      }
    }
    ctrl_->queue_properties =
        kAqlQueuePropIsPtr64 |
        (cfg_.enable_profiling ? kAqlQueuePropEnableProfiling : 0u);

    // 5. CREATE_QUEUE (KFD_IOC_QUEUE_TYPE_COMPUTE_AQL).
    int err_no = 0;
    kfd::KfdCreateQueueArgs qargs{};
    qargs.ring_base_address = ring_buf_.va;
    qargs.write_pointer_address =
        ctrl_buf_.va + offsetof(AqlQueueControl, write_dispatch_id);
    qargs.read_pointer_address =
        ctrl_buf_.va + offsetof(AqlQueueControl, read_dispatch_id);
    qargs.ring_size = static_cast<uint32_t>(ring_bytes);
    qargs.gpu_id = node_.gpu_id;
    qargs.queue_type = kfd::kQueueTypeComputeAql;
    qargs.queue_percentage = cfg_.queue_percentage;
    qargs.queue_priority = cfg_.queue_priority;
    qargs.eop_buffer_address = eop_buf_.va;
    qargs.eop_buffer_size = eop_buf_.size;
    qargs.ctx_save_restore_address = cwsr_buf_.va;
    qargs.ctx_save_restore_size = node_.cwsr_size;
    qargs.ctl_stack_size = node_.ctl_stack_size;

    if (ops_.ioctl_fn(kfd_fd_, kfd::kIocCreateQueue, &qargs, err_no) < 0) {
      err = detail::format_errno("AMDKFD_IOC_CREATE_QUEUE failed", err_no);
      return false;
    }
    queue_id_ = qargs.queue_id;
    queue_created_ = true;
    ctrl_->id = queue_id_;

    // 6. Map hardware doorbell on kfd_fd (try page_sz, fallback 2 * page_sz on EINVAL).
    const uint64_t db_page_off =
        qargs.doorbell_offset & ~static_cast<uint64_t>(page_sz - 1u);
    const uint64_t db_in_page =
        qargs.doorbell_offset & static_cast<uint64_t>(page_sz - 1u);
    size_t db_map_len = page_sz;
    void* db_map = ops_.mmap_fn(nullptr,
                                db_map_len,
                                PROT_READ | PROT_WRITE,
                                MAP_SHARED,
                                kfd_fd_,
                                db_page_off,
                                err_no);
    if ((db_map == MAP_FAILED || db_map == nullptr) && err_no == EINVAL) {
      db_map_len = page_sz * 2u;
      db_map = ops_.mmap_fn(nullptr,
                            db_map_len,
                            PROT_READ | PROT_WRITE,
                            MAP_SHARED,
                            kfd_fd_,
                            db_page_off,
                            err_no);
    }
    if (db_map == MAP_FAILED || db_map == nullptr) {
      err = detail::format_errno("KFD doorbell mmap failed", err_no);
      return false;
    }
    doorbell_map_ = db_map;
    doorbell_map_bytes_ = db_map_len;
    doorbell_ptr_ = reinterpret_cast<volatile uint64_t*>(
        static_cast<uint8_t*>(db_map) + db_in_page);
    ctrl_->doorbell_signal.legacy_hardware_mailbox_ptr =
        reinterpret_cast<uint64_t>(doorbell_ptr_);

    // 7. Optionally create KFD signal event + mmap shared event page on kfd_fd.
    uint64_t mailbox_va = 0;
    if (cfg_.use_kfd_events) {
      kfd::KfdCreateEventArgs ev_args{};
      ev_args.event_type = kfd::kEventTypeSignal;
      ev_args.auto_reset = 1u;
      ev_args.node_id = node_.node_id;
      if (ops_.ioctl_fn(kfd_fd_, kfd::kIocCreateEvent, &ev_args, err_no) < 0) {
        err = detail::format_errno("AMDKFD_IOC_CREATE_EVENT failed", err_no);
        return false;
      }
      event_id_ = ev_args.event_id;

      if (ev_args.event_page_offset != 0) {
        if (ev_args.event_slot_index >= kfd::kSignalEventLimit) {
          err = "KFD event_slot_index exceeds KFD_SIGNAL_EVENT_LIMIT";
          return false;
        }
        const size_t ev_bytes =
            static_cast<size_t>(kfd::kSignalEventLimit) * sizeof(uint64_t);
        void* ev_map = ops_.mmap_fn(nullptr,
                                    ev_bytes,
                                    PROT_READ | PROT_WRITE,
                                    MAP_SHARED,
                                    kfd_fd_,
                                    ev_args.event_page_offset,
                                    err_no);
        if (ev_map == MAP_FAILED || ev_map == nullptr) {
          err = detail::format_errno("KFD event page mmap failed", err_no);
          return false;
        }
        event_page_map_ = ev_map;
        event_page_bytes_ = ev_bytes;
        mailbox_va = reinterpret_cast<uint64_t>(ev_map) +
                     static_cast<uint64_t>(ev_args.event_slot_index) * sizeof(uint64_t);
      }
    }

    // 8. Allocate completion signal block (COHERENT|UNCACHED).
    if (!alloc_buffer(sizeof(AqlSignal),
                      4096u,
                      KfdMemKind::UncachedSignal,
                      true,
                      true,
                      signal_buf_,
                      err)) {
      return false;
    }
    std::memset(signal_buf_.cpu_ptr, 0, signal_buf_.size);
    batch_signal_ = reinterpret_cast<AqlSignal*>(signal_buf_.cpu_ptr);
    batch_signal_->kind = kAqlSignalKindUser;
    batch_signal_->value = 0;
    batch_signal_->event_mailbox_ptr = mailbox_va;
    batch_signal_->event_id = event_id_;
    batch_signal_->queue_ptr = ctrl_buf_.va;

    return true;
  }

  static void reset_signal(AqlSignal* sig) noexcept {
    if (!sig) return;
    sig->start_ts = 0;
    sig->end_ts = 0;
    __atomic_store_n(&sig->value, int64_t{1}, __ATOMIC_RELEASE);
  }

  [[nodiscard]] bool emit_packets_locked(
      std::span<const AqlKernelDispatchPacket> pkts, std::string& err) {
    return emit_raw_64b_locked(pkts.data(), pkts.size(), err);
  }

  [[nodiscard]] bool emit_raw_64b_locked(
      const void* pkts_ptr, size_t count, std::string& err) {
    if (count == 0) return true;
    if (count > cfg_.queue_ring_packets) {
      err = "Packet burst exceeds AQL ring capacity";
      return false;
    }

    const uint64_t wptr =
        __atomic_load_n(&ctrl_->write_dispatch_id, __ATOMIC_RELAXED);
    const uint64_t start_ns = ops_.now_ns_fn();
    if (last_dispatch_ns_ == 0 || start_ns - last_dispatch_ns_ >= 500000000ull) {
      wake_gpu_drm_locked();
    }
    const uint64_t deadline_ns =
        start_ns + static_cast<uint64_t>(cfg_.max_wait_total_ms) * 1000000ull;

    // Poll read_dispatch_id for ring space (backpressure).
    for (;;) {
      const uint64_t rptr =
          __atomic_load_n(&ctrl_->read_dispatch_id, __ATOMIC_ACQUIRE);
      const uint64_t in_flight = wptr - rptr;
      if (in_flight + count <= cfg_.queue_ring_packets) {
        break;
      }
      if (ops_.now_ns_fn() >= deadline_ns) {
        err = "AQL ring backpressure timeout (wptr=" + std::to_string(wptr) +
              ", rptr=" + std::to_string(rptr) +
              ", burst=" + std::to_string(count) + ")";
        return false;
      }
      ops_.sleep_us_fn(10u);
    }

    const auto* src_bytes = static_cast<const uint8_t*>(pkts_ptr);
    const size_t mask = cfg_.queue_ring_packets - 1u;
    for (size_t i = 0; i < count; ++i) {
      const size_t slot = static_cast<size_t>((wptr + i) & mask);
      auto* dst_pkt = &ring_pkts_[slot];
      auto* dst_bytes = reinterpret_cast<uint8_t*>(dst_pkt);
      const uint8_t* pkt_src = src_bytes + i * sizeof(AqlKernelDispatchPacket);

      // Write bytes [2..63] first, release fence, then atomic header [0..1] last.
      std::memcpy(dst_bytes + 2u, pkt_src + 2u, sizeof(AqlKernelDispatchPacket) - 2u);
      std::atomic_thread_fence(std::memory_order_release);
      uint16_t hdr = 0;
      std::memcpy(&hdr, pkt_src, sizeof(hdr));
      __atomic_store_n(&dst_pkt->header, hdr, __ATOMIC_RELEASE);
    }

    const uint64_t new_wptr = wptr + count;
    std::atomic_thread_fence(std::memory_order_release);
    __atomic_store_n(&ctrl_->write_dispatch_id, new_wptr, __ATOMIC_RELEASE);
    std::atomic_thread_fence(std::memory_order_seq_cst);

    const uint64_t db_val =
        cfg_.doorbell_write_index_minus_one ? (new_wptr - 1u) : new_wptr;
    __atomic_store_n(
        const_cast<uint64_t*>(doorbell_ptr_), db_val, __ATOMIC_RELEASE);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_dispatch_ns_ = ops_.now_ns_fn();
    return true;
  }

  [[nodiscard]] bool wait_signal_locked(AqlSignal* sig, std::string& err) {
    if (!sig) {
      err = "Null AQL completion signal";
      return false;
    }

    const uint64_t start_ns = ops_.now_ns_fn();
    const uint64_t spin_end_ns =
        start_ns + static_cast<uint64_t>(cfg_.spin_timeout_us) * 1000ull;
    const uint64_t total_deadline_ns =
        start_ns + static_cast<uint64_t>(cfg_.max_wait_total_ms) * 1000000ull;

    // 1. Short user-mode spin before entering kernel WAIT_EVENTS.
    while (ops_.now_ns_fn() < spin_end_ns) {
      if (__atomic_load_n(&sig->value, __ATOMIC_ACQUIRE) <= 0) {
        return true;
      }
    }
    if (__atomic_load_n(&sig->value, __ATOMIC_ACQUIRE) <= 0) {
      return true;
    }

    // 2. Bounded wait loop (atomic signal poll by default; KFD WAIT_EVENTS if enabled).
    uint64_t last_age = 0;
    uint32_t poll_iters = 0;
    for (;;) {
      if (__atomic_load_n(&sig->value, __ATOMIC_ACQUIRE) <= 0) {
        return true;
      }
      const uint64_t now_ns = ops_.now_ns_fn();
      if (now_ns >= total_deadline_ns) {
        err = "KFD signal wait timeout after " +
              std::to_string(cfg_.max_wait_total_ms) + " ms";
        return false;
      }

      if (!cfg_.use_kfd_events || sig->event_id == 0) {
        if (poll_iters < 32u) {
          ++poll_iters;
          std::this_thread::yield();
        } else if (!cfg_.kprof) {  // a nap here rounds every kernel between 60 and 170 us up to 170 in the profile
          ops_.sleep_us_fn(50u);
        }
        continue;
      }

      const uint64_t rem_ms = (total_deadline_ns - now_ns + 999999ull) / 1000000ull;
      const uint32_t slice_ms = static_cast<uint32_t>(
          std::min<uint64_t>(rem_ms, std::max<uint32_t>(cfg_.wait_timeout_ms, 1u)));

      kfd::KfdEventData ev{};
      ev.event_id = sig->event_id;
      ev.signal_event_data.last_event_age = last_age;

      kfd::KfdWaitEventsArgs wargs{};
      wargs.events_ptr = reinterpret_cast<uint64_t>(&ev);
      wargs.num_events = 1u;
      wargs.wait_for_all = 1u;
      wargs.timeout = slice_ms;
      wargs.wait_result = 0u;

      int err_no = 0;
      if (ops_.ioctl_fn(kfd_fd_, kfd::kIocWaitEvents, &wargs, err_no) < 0) {
        err = detail::format_errno("AMDKFD_IOC_WAIT_EVENTS failed", err_no);
        return false;
      }
      last_age = ev.signal_event_data.last_event_age;

      if (__atomic_load_n(&sig->value, __ATOMIC_ACQUIRE) <= 0) {
        return true;
      }
      if (wargs.wait_result == kfd::kWaitResultFail) {
        std::ostringstream oss;
        oss << "KFD event wait failed (wait_result=FAIL"
            << ", mem_err_va=0x" << std::hex << ev.memory_exception_data.va
            << std::dec << ", mem_err_type=" << ev.memory_exception_data.ErrorType
            << ", hw_reset_cause=" << ev.hw_exception_data.reset_cause << ")";
        err = oss.str();
        return false;
      }
      if (wargs.wait_result == kfd::kWaitResultTimeout &&
          ops_.now_ns_fn() >= total_deadline_ns) {
        err = "KFD WAIT_EVENTS timeout after " +
              std::to_string(cfg_.max_wait_total_ms) + " ms";
        return false;
      }
    }
  }

  struct KprofStat {
    uint64_t calls = 0;
    double us = 0.0;
  };
  std::map<std::string, KprofStat> kprof_stats_;
  KfdRuntimeConfig cfg_{};
  KfdSyscallOps ops_{};

  bool initialized_ = false;
  bool runtime_enabled_ = false;
  KfdTopologyNode node_{};
  kfd::KfdGetVersionArgs kfd_version_{};
  kfd::KfdProcessDeviceApertures apertures_{};
  bool ext_coherent_supported_ = false;

  int kfd_fd_ = -1;
  int drm_fd_ = -1;

  KfdBuffer ctrl_buf_{};
  KfdBuffer ring_buf_{};
  KfdBuffer eop_buf_{};
  KfdBuffer cwsr_buf_{};
  KfdBuffer scratch_buf_{};
  KfdBuffer signal_buf_{};

  AqlQueueControl* ctrl_ = nullptr;
  AqlKernelDispatchPacket* ring_pkts_ = nullptr;
  AqlSignal* batch_signal_ = nullptr;

  uint32_t queue_id_ = 0;
  bool queue_created_ = false;

  void* doorbell_map_ = nullptr;
  size_t doorbell_map_bytes_ = 0;
  volatile uint64_t* doorbell_ptr_ = nullptr;

  uint32_t event_id_ = 0;
  void* event_page_map_ = nullptr;
  size_t event_page_bytes_ = 0;

  // Wake GFX/MES domain out of runtime idle (GFXOFF) via a standalone
  // open -> DRM_IOCTL_AMDGPU_INFO (AMDGPU_INFO_ACCEL_WORKING) -> close
  // cycle on /dev/dri/renderD<minor> before opening /dev/kfd or ringing a cold doorbell.
  void wake_gpu_drm_locked() noexcept {
    if (render_path_.empty() || !ops_.wake_drm_fn) return;
    ops_.wake_drm_fn(render_path_.c_str());
  }

  [[nodiscard]] bool try_charge_vis_vram(size_t aligned_bytes) noexcept {
    const uint64_t budget = vis_vram_budget_bytes();
    if (aligned_bytes == 0 || aligned_bytes > budget) return false;
    uint64_t cur = vis_vram_used_bytes_.load(std::memory_order_relaxed);
    while (cur <= budget && aligned_bytes <= budget - cur) {
      if (vis_vram_used_bytes_.compare_exchange_weak(
              cur, cur + aligned_bytes, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        return true;
      }
    }
    return false;
  }

  void release_vis_vram(size_t bytes) noexcept {
    if (bytes == 0) return;
    uint64_t cur = vis_vram_used_bytes_.load(std::memory_order_relaxed);
    while (cur > 0) {
      const uint64_t next = (cur >= bytes) ? (cur - bytes) : 0u;
      if (vis_vram_used_bytes_.compare_exchange_weak(
              cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        return;
      }
    }
  }

  std::string render_path_{};
  bool has_pending_work_ = false;
  uint64_t last_dispatch_ns_ = 0;
  std::atomic<uint64_t> vis_vram_used_bytes_{0};
  std::mutex queue_mutex_{};
  std::vector<AqlKernelDispatchPacket> scratch_pkts_{};
};

}  // namespace kps::keel::catalyst
