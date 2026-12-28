// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Direct Level Zero Runtime (`libze_loader.so.1` via dlopen).
//
// Zero SYCL, zero oneAPI runtime, zero third-party SDK linkage: loads offline-compiled
// .zebin (ZE_MODULE_FORMAT_NATIVE) or .spv modules via zeModuleCreate, selects discrete
// Intel Xe2 Battlemage GPUs deterministically by PCI-BDF (e.g. 0000:05:00.0 / 0000:86:00.0),
// allocates private device VRAM (zeMemAllocDevice) + pinned host staging USM (zeMemAllocHost),
// and replays pre-baked command lists with single-fence synchronization.
//
// All Level Zero calls dispatch through an injectable ZeApiTable so host CPU mock unit
// tests verify lifecycle, PCI-BDF selection, argument packing, and error handling with
// zero GPU dependency.

#pragma once

#include "kps/keel/catalyst_ze_uapi.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace kps::keel::catalyst_ze {

// ---------------------------------------------------------------------------
// Injectable Level Zero API Table (dlopen or CPU mock)
// ---------------------------------------------------------------------------

struct ZeApiTable {
  ze_result_t (*zeInit)(ze_init_flags_t) = nullptr;
  ze_result_t (*zeDriverGet)(uint32_t*, ze_driver_handle_t*) = nullptr;
  ze_result_t (*zeDeviceGet)(ze_driver_handle_t, uint32_t*, ze_device_handle_t*) = nullptr;
  ze_result_t (*zeDeviceGetProperties)(ze_device_handle_t, ze_device_properties_t*) = nullptr;
  ze_result_t (*zeDevicePciGetPropertiesExt)(ze_device_handle_t, ze_pci_ext_properties_t*) =
      nullptr;
  ze_result_t (*zeDeviceGetMemoryProperties)(
      ze_device_handle_t, uint32_t*, ze_device_memory_properties_t*) = nullptr;
  ze_result_t (*zeDeviceGetCommandQueueGroupProperties)(
      ze_device_handle_t, uint32_t*, ze_command_queue_group_properties_t*) = nullptr;
  ze_result_t (*zeContextCreate)(
      ze_driver_handle_t, const ze_context_desc_t*, ze_context_handle_t*) = nullptr;
  ze_result_t (*zeContextDestroy)(ze_context_handle_t) = nullptr;
  ze_result_t (*zeCommandQueueCreate)(
      ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t*,
      ze_command_queue_handle_t*) = nullptr;
  ze_result_t (*zeCommandQueueDestroy)(ze_command_queue_handle_t) = nullptr;
  ze_result_t (*zeCommandQueueExecuteCommandLists)(
      ze_command_queue_handle_t, uint32_t, ze_command_list_handle_t*, ze_fence_handle_t) =
      nullptr;
  ze_result_t (*zeCommandQueueSynchronize)(ze_command_queue_handle_t, uint64_t) = nullptr;
  ze_result_t (*zeCommandListCreate)(
      ze_context_handle_t, ze_device_handle_t, const ze_command_list_desc_t*,
      ze_command_list_handle_t*) = nullptr;
  ze_result_t (*zeCommandListDestroy)(ze_command_list_handle_t) = nullptr;
  ze_result_t (*zeCommandListClose)(ze_command_list_handle_t) = nullptr;
  ze_result_t (*zeCommandListReset)(ze_command_list_handle_t) = nullptr;
  ze_result_t (*zeCommandListAppendBarrier)(
      ze_command_list_handle_t, ze_event_handle_t, uint32_t, ze_event_handle_t*) = nullptr;
  ze_result_t (*zeCommandListAppendMemoryCopy)(
      ze_command_list_handle_t, void*, const void*, size_t, ze_event_handle_t, uint32_t,
      ze_event_handle_t*) = nullptr;
  ze_result_t (*zeCommandListAppendMemoryFill)(
      ze_command_list_handle_t, void*, const void*, size_t, size_t, ze_event_handle_t, uint32_t,
      ze_event_handle_t*) = nullptr;
  ze_result_t (*zeCommandListAppendLaunchKernel)(
      ze_command_list_handle_t, ze_kernel_handle_t, const ze_group_count_t*, ze_event_handle_t,
      uint32_t, ze_event_handle_t*) = nullptr;
  ze_result_t (*zeCommandListAppendWriteGlobalTimestamp)(
      ze_command_list_handle_t, uint64_t*, ze_event_handle_t, uint32_t,
      ze_event_handle_t*) = nullptr;
  ze_result_t (*zeMemAllocDevice)(
      ze_context_handle_t, const ze_device_mem_alloc_desc_t*, size_t, size_t, ze_device_handle_t,
      void**) = nullptr;
  ze_result_t (*zeMemAllocHost)(
      ze_context_handle_t, const ze_host_mem_alloc_desc_t*, size_t, size_t, void**) = nullptr;
  ze_result_t (*zeMemFree)(ze_context_handle_t, void*) = nullptr;
  ze_result_t (*zeModuleCreate)(
      ze_context_handle_t, ze_device_handle_t, const ze_module_desc_t*, ze_module_handle_t*,
      ze_module_build_log_handle_t*) = nullptr;
  ze_result_t (*zeModuleDestroy)(ze_module_handle_t) = nullptr;
  ze_result_t (*zeModuleGetKernelNames)(ze_module_handle_t, uint32_t*, const char**) = nullptr;
  ze_result_t (*zeModuleBuildLogGetString)(ze_module_build_log_handle_t, size_t*, char*) = nullptr;
  ze_result_t (*zeModuleBuildLogDestroy)(ze_module_build_log_handle_t) = nullptr;
  ze_result_t (*zeKernelCreate)(
      ze_module_handle_t, const ze_kernel_desc_t*, ze_kernel_handle_t*) = nullptr;
  ze_result_t (*zeKernelDestroy)(ze_kernel_handle_t) = nullptr;
  ze_result_t (*zeKernelSetGroupSize)(
      ze_kernel_handle_t, uint32_t, uint32_t, uint32_t) = nullptr;
  ze_result_t (*zeKernelSetArgumentValue)(
      ze_kernel_handle_t, uint32_t, size_t, const void*) = nullptr;
  ze_result_t (*zeKernelSetIndirectAccess)(
      ze_kernel_handle_t, ze_kernel_indirect_access_flags_t) = nullptr;
  ze_result_t (*zeFenceCreate)(
      ze_command_queue_handle_t, const ze_fence_desc_t*, ze_fence_handle_t*) = nullptr;
  ze_result_t (*zeFenceDestroy)(ze_fence_handle_t) = nullptr;
  ze_result_t (*zeFenceHostSynchronize)(ze_fence_handle_t, uint64_t) = nullptr;
  ze_result_t (*zeFenceReset)(ze_fence_handle_t) = nullptr;
  ze_result_t (*zeVirtualMemQueryPageSize)(
      ze_context_handle_t, ze_device_handle_t, size_t, size_t*) = nullptr;
  ze_result_t (*zeVirtualMemReserve)(
      ze_context_handle_t, const void*, size_t, void**) = nullptr;
  ze_result_t (*zeVirtualMemFree)(
      ze_context_handle_t, const void*, size_t) = nullptr;
  ze_result_t (*zePhysicalMemCreate)(
      ze_context_handle_t, ze_device_handle_t, ze_physical_mem_desc_t*,
      ze_physical_mem_handle_t*) = nullptr;
  ze_result_t (*zePhysicalMemDestroy)(
      ze_context_handle_t, ze_physical_mem_handle_t) = nullptr;
  ze_result_t (*zeVirtualMemMap)(
      ze_context_handle_t, const void*, size_t, ze_physical_mem_handle_t, size_t,
      ze_memory_access_attribute_t) = nullptr;
  ze_result_t (*zeVirtualMemUnmap)(
      ze_context_handle_t, const void*, size_t) = nullptr;

  void* dl_handle = nullptr;

  [[nodiscard]] bool required_loaded() const noexcept {
    return zeInit && zeDriverGet && zeDeviceGet && zeDeviceGetProperties &&
           zeDeviceGetMemoryProperties && zeDeviceGetCommandQueueGroupProperties &&
           zeContextCreate && zeContextDestroy && zeCommandQueueCreate && zeCommandQueueDestroy &&
           zeCommandQueueExecuteCommandLists && zeCommandQueueSynchronize &&
           zeCommandListCreate && zeCommandListDestroy && zeCommandListClose &&
           zeCommandListReset && zeCommandListAppendBarrier && zeCommandListAppendMemoryCopy &&
           zeCommandListAppendMemoryFill && zeCommandListAppendLaunchKernel && zeMemAllocDevice &&
           zeMemAllocHost && zeMemFree && zeModuleCreate && zeModuleDestroy &&
           zeModuleGetKernelNames && zeKernelCreate && zeKernelDestroy && zeKernelSetGroupSize &&
           zeKernelSetArgumentValue && zeFenceCreate && zeFenceDestroy &&
           zeFenceHostSynchronize && zeFenceReset;
  }
};

namespace detail {

inline const char* ze_result_name(ze_result_t rc) noexcept {
  switch (rc) {
    case ZE_RESULT_SUCCESS: return "ZE_RESULT_SUCCESS";
    case ZE_RESULT_NOT_READY: return "ZE_RESULT_NOT_READY";
    case ZE_RESULT_ERROR_DEVICE_LOST: return "ZE_RESULT_ERROR_DEVICE_LOST";
    case ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY: return "ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY";
    case ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY: return "ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY";
    case ZE_RESULT_ERROR_MODULE_BUILD_FAILURE: return "ZE_RESULT_ERROR_MODULE_BUILD_FAILURE";
    case ZE_RESULT_ERROR_MODULE_LINK_FAILURE: return "ZE_RESULT_ERROR_MODULE_LINK_FAILURE";
    case ZE_RESULT_ERROR_DEVICE_REQUIRES_RESET: return "ZE_RESULT_ERROR_DEVICE_REQUIRES_RESET";
    case ZE_RESULT_ERROR_DEVICE_IN_LOW_POWER_STATE: return "ZE_RESULT_ERROR_DEVICE_IN_LOW_POWER_STATE";
    case ZE_RESULT_ERROR_INSUFFICIENT_PERMISSIONS: return "ZE_RESULT_ERROR_INSUFFICIENT_PERMISSIONS";
    case ZE_RESULT_ERROR_NOT_AVAILABLE: return "ZE_RESULT_ERROR_NOT_AVAILABLE";
    case ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE: return "ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE";
    case ZE_RESULT_ERROR_UNINITIALIZED: return "ZE_RESULT_ERROR_UNINITIALIZED";
    case ZE_RESULT_ERROR_UNSUPPORTED_VERSION: return "ZE_RESULT_ERROR_UNSUPPORTED_VERSION";
    case ZE_RESULT_ERROR_UNSUPPORTED_FEATURE: return "ZE_RESULT_ERROR_UNSUPPORTED_FEATURE";
    case ZE_RESULT_ERROR_INVALID_ARGUMENT: return "ZE_RESULT_ERROR_INVALID_ARGUMENT";
    case ZE_RESULT_ERROR_INVALID_NULL_HANDLE: return "ZE_RESULT_ERROR_INVALID_NULL_HANDLE";
    case ZE_RESULT_ERROR_HANDLE_OBJECT_IN_USE: return "ZE_RESULT_ERROR_HANDLE_OBJECT_IN_USE";
    case ZE_RESULT_ERROR_INVALID_NULL_POINTER: return "ZE_RESULT_ERROR_INVALID_NULL_POINTER";
    case ZE_RESULT_ERROR_INVALID_SIZE: return "ZE_RESULT_ERROR_INVALID_SIZE";
    case ZE_RESULT_ERROR_UNSUPPORTED_SIZE: return "ZE_RESULT_ERROR_UNSUPPORTED_SIZE";
    case ZE_RESULT_ERROR_INVALID_ENUMERATION: return "ZE_RESULT_ERROR_INVALID_ENUMERATION";
    case ZE_RESULT_ERROR_INVALID_NATIVE_BINARY: return "ZE_RESULT_ERROR_INVALID_NATIVE_BINARY";
    case ZE_RESULT_ERROR_INVALID_SYNCHRONIZATION_OBJECT:
      return "ZE_RESULT_ERROR_INVALID_SYNCHRONIZATION_OBJECT";
    case ZE_RESULT_ERROR_UNKNOWN: return "ZE_RESULT_ERROR_UNKNOWN";
    default: return "ZE_RESULT_UNKNOWN_CODE";
  }
}

inline std::string ze_result_hex(ze_result_t rc) {
  char buf[96];
  std::snprintf(buf, sizeof(buf), "%s (0x%08x)", ze_result_name(rc), rc);
  return std::string(buf);
}

inline void ze_apply_safe_env_defaults() noexcept {
  // Deterministic PCI bus ordering across boots (overwrite=0 preserves explicit user env).
  ::setenv("ZE_ENABLE_PCI_ID_DEVICE_ORDER", "1", 0);
}

inline uint64_t ze_env_u64_default(const char* name, uint64_t fallback) noexcept {
  const char* val = std::getenv(name);
  if (!val || val[0] == '\0') return fallback;
  char* endp = nullptr;
  const unsigned long long parsed = std::strtoull(val, &endp, 10);
  if (endp == val || *endp != '\0') return fallback;
  return static_cast<uint64_t>(parsed);
}

inline bool ze_env_flag(const char* name) noexcept {
  const char* val = std::getenv(name);
  return val && val[0] != '\0' && val[0] != '0';
}

inline std::string format_pci_bdf(const ze_pci_address_ext_t& addr) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%u", addr.domain, addr.bus, addr.device,
                addr.function);
  return std::string(buf);
}

inline std::string to_lower_ascii(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

inline bool pci_bdf_matches(std::string_view candidate, std::string_view requested) {
  if (requested.empty()) return false;
  const std::string cand = to_lower_ascii(candidate);
  const std::string req = to_lower_ascii(requested);
  if (cand == req) return true;
  // Allow shorthand "05:00.0" to match "0000:05:00.0".
  if (req.size() < cand.size() && cand.ends_with(req) &&
      cand[cand.size() - req.size() - 1u] == ':') {
    return true;
  }
  return false;
}

inline bool load_ze_api_from_dlopen(ZeApiTable& api, std::string& err) {
  if (api.required_loaded()) return true;
  void* h = ::dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!h) h = ::dlopen("libze_loader.so", RTLD_LAZY | RTLD_LOCAL);
  if (!h) {
    err = std::string("Catalyst-ZE: dlopen(libze_loader.so.1) failed: ") +
          (::dlerror() ? ::dlerror() : "unknown");
    return false;
  }
  auto sym = [&](auto& fn, const char* name, bool required = true) -> bool {
    void* p = ::dlsym(h, name);
    if (!p && required) {
      err = std::string("Catalyst-ZE: missing required symbol ") + name;
      return false;
    }
    fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
    return true;
  };
  bool ok =
      sym(api.zeInit, "zeInit") &&
      sym(api.zeDriverGet, "zeDriverGet") &&
      sym(api.zeDeviceGet, "zeDeviceGet") &&
      sym(api.zeDeviceGetProperties, "zeDeviceGetProperties") &&
      sym(api.zeDevicePciGetPropertiesExt, "zeDevicePciGetPropertiesExt", false) &&
      sym(api.zeDeviceGetMemoryProperties, "zeDeviceGetMemoryProperties") &&
      sym(api.zeDeviceGetCommandQueueGroupProperties, "zeDeviceGetCommandQueueGroupProperties") &&
      sym(api.zeContextCreate, "zeContextCreate") &&
      sym(api.zeContextDestroy, "zeContextDestroy") &&
      sym(api.zeCommandQueueCreate, "zeCommandQueueCreate") &&
      sym(api.zeCommandQueueDestroy, "zeCommandQueueDestroy") &&
      sym(api.zeCommandQueueExecuteCommandLists, "zeCommandQueueExecuteCommandLists") &&
      sym(api.zeCommandQueueSynchronize, "zeCommandQueueSynchronize") &&
      sym(api.zeCommandListCreate, "zeCommandListCreate") &&
      sym(api.zeCommandListDestroy, "zeCommandListDestroy") &&
      sym(api.zeCommandListClose, "zeCommandListClose") &&
      sym(api.zeCommandListReset, "zeCommandListReset") &&
      sym(api.zeCommandListAppendBarrier, "zeCommandListAppendBarrier") &&
      sym(api.zeCommandListAppendMemoryCopy, "zeCommandListAppendMemoryCopy") &&
      sym(api.zeCommandListAppendMemoryFill, "zeCommandListAppendMemoryFill") &&
      sym(api.zeCommandListAppendLaunchKernel, "zeCommandListAppendLaunchKernel") &&
      sym(api.zeCommandListAppendWriteGlobalTimestamp,
          "zeCommandListAppendWriteGlobalTimestamp", false) &&
      sym(api.zeMemAllocDevice, "zeMemAllocDevice") &&
      sym(api.zeMemAllocHost, "zeMemAllocHost") &&
      sym(api.zeMemFree, "zeMemFree") &&
      sym(api.zeModuleCreate, "zeModuleCreate") &&
      sym(api.zeModuleDestroy, "zeModuleDestroy") &&
      sym(api.zeModuleGetKernelNames, "zeModuleGetKernelNames") &&
      sym(api.zeModuleBuildLogGetString, "zeModuleBuildLogGetString", false) &&
      sym(api.zeModuleBuildLogDestroy, "zeModuleBuildLogDestroy", false) &&
      sym(api.zeKernelCreate, "zeKernelCreate") &&
      sym(api.zeKernelDestroy, "zeKernelDestroy") &&
      sym(api.zeKernelSetGroupSize, "zeKernelSetGroupSize") &&
      sym(api.zeKernelSetArgumentValue, "zeKernelSetArgumentValue") &&
      sym(api.zeKernelSetIndirectAccess, "zeKernelSetIndirectAccess", false) &&
      sym(api.zeFenceCreate, "zeFenceCreate") &&
      sym(api.zeFenceDestroy, "zeFenceDestroy") &&
      sym(api.zeFenceHostSynchronize, "zeFenceHostSynchronize") &&
      sym(api.zeFenceReset, "zeFenceReset") &&
      sym(api.zeVirtualMemQueryPageSize, "zeVirtualMemQueryPageSize", false) &&
      sym(api.zeVirtualMemReserve, "zeVirtualMemReserve", false) &&
      sym(api.zeVirtualMemFree, "zeVirtualMemFree", false) &&
      sym(api.zePhysicalMemCreate, "zePhysicalMemCreate", false) &&
      sym(api.zePhysicalMemDestroy, "zePhysicalMemDestroy", false) &&
      sym(api.zeVirtualMemMap, "zeVirtualMemMap", false) &&
      sym(api.zeVirtualMemUnmap, "zeVirtualMemUnmap", false);
  if (!ok) {
    ::dlclose(h);
    api = ZeApiTable{};
    return false;
  }
  api.dl_handle = h;
  return true;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Runtime Data Types
// ---------------------------------------------------------------------------

struct ZeDeviceInfo {
  ze_driver_handle_t driver = nullptr;
  ze_device_handle_t device = nullptr;
  uint32_t driver_index = 0;
  uint32_t device_index = 0;
  std::string name;
  std::string pci_bdf;
  uint32_t vendor_id = 0;
  uint32_t device_id = 0;
  uint32_t subdevice_id = 0;
  uint32_t core_clock_mhz = 0;
  uint32_t num_slices = 0;
  uint32_t num_subslices_per_slice = 0;
  uint32_t num_eus_per_subslice = 0;
  uint32_t num_threads_per_eu = 0;
  uint32_t physical_simd_width = 16;
  uint64_t timer_resolution_ns = 0;
  uint32_t kernel_ts_valid_bits = 64;
  uint64_t vram_bytes = 0;
  uint64_t max_mem_alloc_bytes = 0;
  uint32_t compute_queue_ordinal = 0;
  uint32_t copy_queue_ordinal = 0;
  bool has_dedicated_copy_queue = false;

  [[nodiscard]] constexpr uint32_t total_xve() const noexcept {
    return num_slices * num_subslices_per_slice * num_eus_per_subslice;
  }
};

struct ZeRuntimeOptions {
  // Optional PCI BDF filter, e.g. "0000:05:00.0" or "05:00.0" (takes precedence over device_index).
  std::string pci_bdf;
  uint32_t device_index = 0;
  // Require Intel vendor_id 0x8086 when true (default true).
  bool require_intel_gpu = true;
  // Optional non-owning shared Level Zero context for multi-GPU handoffs on one driver.
  ze_context_handle_t shared_context = nullptr;
  // When true and the device exposes a dedicated COPY queue ordinal, allocate a
  // separate command queue/fence/list for zero-contention pinned-host USM handoffs.
  bool use_dedicated_copy_queue = false;
};

struct ZeDeviceBuffer {
  void* ptr = nullptr;
  size_t size = 0;
  bool is_host_staging = false;

  [[nodiscard]] bool valid() const noexcept { return ptr != nullptr && size > 0; }
  [[nodiscard]] uint64_t va() const noexcept {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
  }
};

struct ZeKernelInfo {
  std::string name;
  ze_kernel_handle_t handle = nullptr;

  [[nodiscard]] bool valid() const noexcept { return handle != nullptr; }
};

struct ZeModule {
  ze_module_handle_t handle = nullptr;
  std::vector<ZeKernelInfo> kernels;

  [[nodiscard]] bool valid() const noexcept { return handle != nullptr; }

  [[nodiscard]] const ZeKernelInfo* find_kernel(std::string_view name) const noexcept {
    for (const auto& k : kernels) {
      if (k.name == name) return &k;
    }
    return nullptr;
  }
};

// Typed argument packer matching Annul's GpuArgPacker interface.
class ZeArgPacker {
 public:
  ZeArgPacker(const ZeApiTable& api, ze_kernel_handle_t kernel) noexcept
      : api_(api), kernel_(kernel) {}

  template <typename T>
  bool push(const T& val, std::string& err) {
    static_assert(std::is_trivially_copyable_v<T>, "ZeArgPacker requires trivially copyable arg");
    const ze_result_t rc = api_.zeKernelSetArgumentValue(kernel_, index_, sizeof(T), &val);
    if (rc != ZE_RESULT_SUCCESS) {
      err = "Catalyst-ZE: zeKernelSetArgumentValue(idx=" + std::to_string(index_) +
            ") failed: " + detail::ze_result_hex(rc);
      return false;
    }
    ++index_;
    return true;
  }

  template <typename P, std::enable_if_t<std::is_pointer_v<P> || std::is_null_pointer_v<P>, int> = 0>
  bool push_ptr(P ptr, std::string& err) {
    const void* p = static_cast<const void*>(ptr);
    return push<const void*>(p, err);
  }
  template <typename I, std::enable_if_t<std::is_integral_v<I>, int> = 0>
  bool push_ptr(I va, std::string& err) {
    void* p = reinterpret_cast<void*>(static_cast<uintptr_t>(va));
    return push<void*>(p, err);
  }

  [[nodiscard]] uint32_t arg_count() const noexcept { return index_; }

 private:
  const ZeApiTable& api_;
  ze_kernel_handle_t kernel_ = nullptr;
  uint32_t index_ = 0;
};

struct ZeCommandList {
  ze_command_list_handle_t handle = nullptr;
  bool closed = false;
  uint32_t dispatch_count = 0;

  [[nodiscard]] bool valid() const noexcept { return handle != nullptr; }
};

struct PrebakedZeSequence {
  ZeCommandList cl{};

  [[nodiscard]] bool valid() const noexcept { return cl.valid() && cl.closed; }
};

struct ZeFlightEntry {
  char name[64]{};
  uint32_t gx = 0;
  uint32_t gy = 0;
  uint32_t gz = 0;
  uint32_t bx = 0;
  uint32_t by = 0;
  uint32_t bz = 0;
  uint64_t submit_seq = 0;
  bool in_replay = false;
};

// ---------------------------------------------------------------------------
// Direct Level Zero Runtime
// ---------------------------------------------------------------------------

class ZeRuntime {
 public:
  ZeRuntime() = default;
  ~ZeRuntime() { shutdown(); }

  ZeRuntime(const ZeRuntime&) = delete;
  ZeRuntime& operator=(const ZeRuntime&) = delete;

  // Inject a mock or pre-loaded API table before init() (pure-CPU unit testing).
  void set_api_table(const ZeApiTable& api) noexcept {
    api_ = api;
    owns_dl_ = false;
  }

  static bool enumerate_devices(
      ZeApiTable& api,
      std::vector<ZeDeviceInfo>& out,
      std::string& err,
      bool intel_gpu_only = true) {
    out.clear();
    if (!api.required_loaded()) {
      if (!detail::load_ze_api_from_dlopen(api, err)) return false;
    }
    const ze_result_t init_rc = api.zeInit(ZE_INIT_FLAG_GPU_ONLY);
    if (init_rc != ZE_RESULT_SUCCESS) {
      err = "Catalyst-ZE: zeInit failed: " + detail::ze_result_hex(init_rc);
      return false;
    }
    uint32_t n_drv = 0;
    ze_result_t rc = api.zeDriverGet(&n_drv, nullptr);
    if (rc != ZE_RESULT_SUCCESS || n_drv == 0) {
      err = "Catalyst-ZE: zeDriverGet count failed or zero drivers (" +
            detail::ze_result_hex(rc) + ")";
      return false;
    }
    std::vector<ze_driver_handle_t> drivers(n_drv, nullptr);
    rc = api.zeDriverGet(&n_drv, drivers.data());
    if (rc != ZE_RESULT_SUCCESS) {
      err = "Catalyst-ZE: zeDriverGet failed: " + detail::ze_result_hex(rc);
      return false;
    }

    for (uint32_t di = 0; di < n_drv; ++di) {
      uint32_t n_dev = 0;
      rc = api.zeDeviceGet(drivers[di], &n_dev, nullptr);
      if (rc != ZE_RESULT_SUCCESS || n_dev == 0) continue;
      std::vector<ze_device_handle_t> devs(n_dev, nullptr);
      rc = api.zeDeviceGet(drivers[di], &n_dev, devs.data());
      if (rc != ZE_RESULT_SUCCESS) continue;

      for (uint32_t j = 0; j < n_dev; ++j) {
        ze_device_properties_t props{};
        props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        if (api.zeDeviceGetProperties(devs[j], &props) != ZE_RESULT_SUCCESS) continue;
        if (props.type != ZE_DEVICE_TYPE_GPU) continue;
        if (intel_gpu_only && props.vendorId != 0x8086u) continue;

        ZeDeviceInfo info{};
        info.driver = drivers[di];
        info.device = devs[j];
        info.driver_index = di;
        info.device_index = static_cast<uint32_t>(out.size());
        props.name[ZE_MAX_DEVICE_NAME - 1u] = '\0';
        info.name = props.name;
        info.vendor_id = props.vendorId;
        info.device_id = props.deviceId;
        info.subdevice_id = props.subdeviceId;
        info.core_clock_mhz = props.coreClockRate;
        info.num_slices = props.numSlices;
        info.num_subslices_per_slice = props.numSubslicesPerSlice;
        info.num_eus_per_subslice = props.numEUsPerSubslice;
        info.num_threads_per_eu = props.numThreadsPerEU;
        info.physical_simd_width = props.physicalEUSimdWidth;
        info.timer_resolution_ns = props.timerResolution;
        info.kernel_ts_valid_bits = props.kernelTimestampValidBits;
        info.max_mem_alloc_bytes = props.maxMemAllocSize;

        if (api.zeDevicePciGetPropertiesExt != nullptr) {
          ze_pci_ext_properties_t pci{};
          pci.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
          if (api.zeDevicePciGetPropertiesExt(devs[j], &pci) == ZE_RESULT_SUCCESS) {
            info.pci_bdf = detail::format_pci_bdf(pci.address);
          }
        }

        uint32_t n_mem = 0;
        if (api.zeDeviceGetMemoryProperties(devs[j], &n_mem, nullptr) == ZE_RESULT_SUCCESS &&
            n_mem > 0) {
          std::vector<ze_device_memory_properties_t> mems(n_mem);
          for (auto& m : mems) m.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
          if (api.zeDeviceGetMemoryProperties(devs[j], &n_mem, mems.data()) == ZE_RESULT_SUCCESS) {
            for (const auto& m : mems) {
              info.vram_bytes = std::max(info.vram_bytes, m.totalSize);
            }
          }
        }

        uint32_t n_qg = 0;
        if (api.zeDeviceGetCommandQueueGroupProperties(devs[j], &n_qg, nullptr) ==
                ZE_RESULT_SUCCESS &&
            n_qg > 0) {
          std::vector<ze_command_queue_group_properties_t> qgs(n_qg);
          for (auto& q : qgs) q.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
          if (api.zeDeviceGetCommandQueueGroupProperties(devs[j], &n_qg, qgs.data()) ==
              ZE_RESULT_SUCCESS) {
            bool found_compute = false;
            for (uint32_t q = 0; q < n_qg; ++q) {
              const auto f = qgs[q].flags;
              if (!found_compute && (f & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)) {
                info.compute_queue_ordinal = q;
                found_compute = true;
              }
              if ((f & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) &&
                  !(f & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)) {
                info.copy_queue_ordinal = q;
                info.has_dedicated_copy_queue = true;
              }
            }
            if (!info.has_dedicated_copy_queue) {
              info.copy_queue_ordinal = info.compute_queue_ordinal;
            }
          }
        }
        out.push_back(std::move(info));
      }
    }
    return true;
  }

  static bool create_shared_context(
      ZeApiTable& api,
      ze_driver_handle_t driver,
      ze_context_handle_t& out_ctx,
      std::string& err) {
    out_ctx = nullptr;
    if (!api.required_loaded()) {
      if (!detail::load_ze_api_from_dlopen(api, err)) return false;
    }
    if (!driver) {
      err = "Catalyst-ZE: create_shared_context called with null driver";
      return false;
    }
    ze_context_desc_t ctx_desc{};
    ctx_desc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
    const ze_result_t rc = api.zeContextCreate(driver, &ctx_desc, &out_ctx);
    if (rc != ZE_RESULT_SUCCESS || !out_ctx) {
      err = "Catalyst-ZE: zeContextCreate(shared) failed: " + detail::ze_result_hex(rc);
      out_ctx = nullptr;
      return false;
    }
    return true;
  }

  static void destroy_shared_context(ZeApiTable& api, ze_context_handle_t& ctx) noexcept {
    if (ctx && api.zeContextDestroy) {
      (void)api.zeContextDestroy(ctx);
    }
    ctx = nullptr;
  }

  bool init(const ZeRuntimeOptions& opts, std::string& err) {
    shutdown();
    detail::ze_apply_safe_env_defaults();
    fence_timeout_ms_ = detail::ze_env_u64_default("ANNUL_ZE_FENCE_TIMEOUT_MS", kDefaultFenceTimeoutMs);
    trace_enabled_ = detail::ze_env_flag("ANNUL_ZE_TRACE");
    kprof_enabled_ = detail::ze_env_flag("ANNUL_ZE_KPROF");
    flight_head_ = 0u;
    flight_count_ = 0u;
    submit_seq_ = 0u;
    last_exec_replay_ = false;
    if (!api_.required_loaded()) {
      if (!detail::load_ze_api_from_dlopen(api_, err)) return false;
      owns_dl_ = true;
    }

    std::vector<ZeDeviceInfo> devices;
    if (!enumerate_devices(api_, devices, err, opts.require_intel_gpu)) return false;
    if (devices.empty()) {
      err = "Catalyst-ZE: no matching Level Zero GPU devices found";
      return false;
    }

    const ZeDeviceInfo* chosen = nullptr;
    if (!opts.pci_bdf.empty()) {
      for (const auto& d : devices) {
        if (detail::pci_bdf_matches(d.pci_bdf, opts.pci_bdf)) {
          chosen = &d;
          break;
        }
      }
      if (!chosen) {
        std::ostringstream oss;
        oss << "Catalyst-ZE: requested PCI BDF '" << opts.pci_bdf << "' not found; available: ";
        for (size_t i = 0; i < devices.size(); ++i) {
          if (i) oss << ", ";
          oss << devices[i].pci_bdf << " (" << devices[i].name << ")";
        }
        err = oss.str();
        return false;
      }
    } else {
      if (opts.device_index >= devices.size()) {
        err = "Catalyst-ZE: device_index=" + std::to_string(opts.device_index) +
              " out of range (found " + std::to_string(devices.size()) + ")";
        return false;
      }
      chosen = &devices[opts.device_index];
    }
    dev_ = *chosen;

    if (opts.shared_context != nullptr) {
      context_ = opts.shared_context;
      owns_context_ = false;
    } else {
      ze_context_desc_t ctx_desc{};
      ctx_desc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
      ze_result_t rc_ctx = api_.zeContextCreate(dev_.driver, &ctx_desc, &context_);
      if (rc_ctx != ZE_RESULT_SUCCESS || !context_) {
        err = "Catalyst-ZE: zeContextCreate failed: " + detail::ze_result_hex(rc_ctx);
        shutdown();
        return false;
      }
      owns_context_ = true;
    }
    ze_result_t rc = ZE_RESULT_SUCCESS;

    ze_command_queue_desc_t q_desc{};
    q_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    q_desc.ordinal = dev_.compute_queue_ordinal;
    q_desc.index = 0;
    q_desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    q_desc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    rc = api_.zeCommandQueueCreate(context_, dev_.device, &q_desc, &compute_queue_);
    if (rc != ZE_RESULT_SUCCESS || !compute_queue_) {
      err = "Catalyst-ZE: zeCommandQueueCreate(compute) failed: " + detail::ze_result_hex(rc);
      shutdown();
      return false;
    }

    ze_fence_desc_t f_desc{};
    f_desc.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
    rc = api_.zeFenceCreate(compute_queue_, &f_desc, &sync_fence_);
    if (rc != ZE_RESULT_SUCCESS || !sync_fence_) {
      err = "Catalyst-ZE: zeFenceCreate failed: " + detail::ze_result_hex(rc);
      shutdown();
      return false;
    }

    if (!create_command_list(sync_cl_, err)) {
      shutdown();
      return false;
    }

    if (opts.use_dedicated_copy_queue && dev_.has_dedicated_copy_queue) {
      ze_command_queue_desc_t cq_desc{};
      cq_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
      cq_desc.ordinal = dev_.copy_queue_ordinal;
      cq_desc.index = 0;
      cq_desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
      cq_desc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
      ze_command_list_desc_t ccl_desc{};
      ccl_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
      ccl_desc.commandQueueGroupOrdinal = dev_.copy_queue_ordinal;
      ccl_desc.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
      if (api_.zeCommandQueueCreate(context_, dev_.device, &cq_desc, &copy_queue_) ==
              ZE_RESULT_SUCCESS &&
          copy_queue_ &&
          api_.zeFenceCreate(copy_queue_, &f_desc, &copy_fence_) == ZE_RESULT_SUCCESS &&
          copy_fence_ &&
          api_.zeCommandListCreate(context_, dev_.device, &ccl_desc, &copy_cl_.handle) ==
              ZE_RESULT_SUCCESS &&
          copy_cl_.handle) {
        copy_cl_.closed = false;
        copy_cl_.dispatch_count = 0;
      } else {
        destroy_copy_queue_handles();
      }
    }
    if (trace_enabled_) {
      std::fprintf(stderr,
                   "[catalyst-ze] init ok dev='%s' bdf=%s vram=%.1f MiB timeout_ms=%llu\n",
                   dev_.name.c_str(), dev_.pci_bdf.c_str(),
                   static_cast<double>(dev_.vram_bytes) / (1024.0 * 1024.0),
                   static_cast<unsigned long long>(fence_timeout_ms_));
    }
    pending_fence_ = false;
    device_faulted_ = false;
    initialized_ = true;
    // Pinned memory every copy goes through that does not name pinned memory itself. Without it no copy would be safe.
    // After initialized_ = true, which alloc_host_staging() asks for.
    if (!alloc_host_staging(kHostStagingBytes, host_staging_, err)) {
      initialized_ = false;
      return false;
    }
    if (kprof_enabled_ && api_.zeCommandListAppendWriteGlobalTimestamp) {
      std::string kprof_err;
      if (!alloc_host_staging(kKprofMaxSlots * 8u * sizeof(uint64_t), kprof_ts_buf_, kprof_err)) {
        kprof_enabled_ = false;
      }
      kprof_slot_used_ = 0u;
      kprof_pending_.clear();
      kprof_stats_.clear();
    }
    return true;
  }

  void shutdown() noexcept {
    if (!device_faulted_) {
      if (pending_fence_ && sync_fence_ && api_.zeFenceHostSynchronize) {
        std::string ignore_err;
        (void)wait_pending_fence(ignore_err, 5000000000ull);
      }
      if (host_staging_.ptr && context_ && api_.zeMemFree) {
        (void)api_.zeMemFree(context_, host_staging_.ptr);
      }
      if (kprof_enabled_ && !kprof_stats_.empty()) {
        kprof_dump_and_reset("shutdown");
      }
      if (kprof_ts_buf_.ptr && context_ && api_.zeMemFree) {
        (void)api_.zeMemFree(context_, kprof_ts_buf_.ptr);
      }
      destroy_copy_queue_handles();
      if (sync_cl_.handle && api_.zeCommandListDestroy) {
        api_.zeCommandListDestroy(sync_cl_.handle);
      }
      if (sync_fence_ && api_.zeFenceDestroy) {
        api_.zeFenceDestroy(sync_fence_);
      }
      if (compute_queue_ && api_.zeCommandQueueDestroy) {
        api_.zeCommandQueueDestroy(compute_queue_);
      }
      if (owns_context_ && context_ && api_.zeContextDestroy) {
        api_.zeContextDestroy(context_);
      }
      if (owns_dl_ && api_.dl_handle) {
        ::dlclose(api_.dl_handle);
        api_ = ZeApiTable{};
        owns_dl_ = false;
      }
    }
    pending_fence_ = false;
    {
      std::lock_guard<std::mutex> lk(pinned_mu_);
      pinned_.clear();
    }
    host_staging_ = ZeDeviceBuffer{};
    kprof_ts_buf_ = ZeDeviceBuffer{};
    kprof_pending_.clear();
    kprof_stats_.clear();
    kprof_slot_used_ = 0u;
    kprof_dropped_ = 0u;
    copy_cl_ = ZeCommandList{};
    copy_fence_ = nullptr;
    copy_queue_ = nullptr;
    sync_cl_ = ZeCommandList{};
    sync_fence_ = nullptr;
    compute_queue_ = nullptr;
    context_ = nullptr;
    owns_context_ = false;
    initialized_ = false;
  }

  [[nodiscard]] bool initialized() const noexcept { return initialized_; }
  [[nodiscard]] bool device_faulted() const noexcept { return device_faulted_; }
  [[nodiscard]] bool kprof_enabled() const noexcept { return kprof_enabled_; }
  void mark_device_faulted() noexcept {
    device_faulted_ = true;
    pending_fence_ = false;
  }
  void clear_device_fault_for_test() noexcept { device_faulted_ = false; }
  [[nodiscard]] const ZeDeviceInfo& device_info() const noexcept { return dev_; }
  [[nodiscard]] const ZeApiTable& api() const noexcept { return api_; }
  [[nodiscard]] ze_context_handle_t context() const noexcept { return context_; }
  [[nodiscard]] ze_driver_handle_t driver() const noexcept { return dev_.driver; }
  [[nodiscard]] bool has_dedicated_copy_queue_active() const noexcept {
    return copy_queue_ != nullptr && copy_fence_ != nullptr && copy_cl_.valid();
  }

  void kprof_dump_and_reset(std::string_view label) {
    if (!kprof_enabled_) return;
    if (pending_fence_) {
      std::string ignore_err;
      (void)wait_pending_fence(ignore_err);
    }
    kprof_harvest_pending();
    if (kprof_stats_.empty()) return;
    struct Row {
      std::string key;
      uint64_t calls = 0;
      double total_ms = 0.0;
      double min_us = 0.0;
      double max_us = 0.0;
    };
    std::vector<Row> rows;
    rows.reserve(kprof_stats_.size());
    double grand_ms = 0.0;
    for (const auto& [k, st] : kprof_stats_) {
      rows.push_back({k, st.calls, st.total_ns * 1e-6, st.min_ns * 1e-3, st.max_ns * 1e-3});
      grand_ms += st.total_ns * 1e-6;
    }
    std::sort(rows.begin(), rows.end(),
              [](const Row& a, const Row& b) { return a.total_ms > b.total_ms; });
    std::fprintf(stderr, "\n[catalyst-ze kprof] %.*s (grand=%.3f ms, entries=%zu, timer_res=%lluns",
                 static_cast<int>(label.size()), label.data(), grand_ms, rows.size(),
                 static_cast<unsigned long long>(dev_.timer_resolution_ns));
    if (kprof_dropped_ > 0u) {
      std::fprintf(stderr, ", dropped=%llu", static_cast<unsigned long long>(kprof_dropped_));
    }
    std::fprintf(stderr, ")\n");
    const size_t lim = std::min<size_t>(rows.size(), 40u);
    for (size_t i = 0; i < lim; ++i) {
      const auto& r = rows[i];
      const double avg_us = (r.calls > 0) ? (r.total_ms * 1000.0 / r.calls) : 0.0;
      const double pct = (grand_ms > 0.0) ? (100.0 * r.total_ms / grand_ms) : 0.0;
      std::fprintf(stderr, "  %5.1f%%  %8.3f ms  %5llu x  avg=%7.2f us  [%7.2f..%7.2f]  %s\n",
                   pct, r.total_ms, static_cast<unsigned long long>(r.calls),
                   avg_us, r.min_us, r.max_us, r.key.c_str());
    }
    std::fflush(stderr);
    kprof_stats_.clear();
    kprof_dropped_ = 0u;
  }

  void kprof_reset() noexcept {
    kprof_pending_.clear();
    kprof_slot_used_ = 0u;
    kprof_stats_.clear();
    kprof_dropped_ = 0u;
  }

  [[nodiscard]] uint64_t kprof_dropped_count() const noexcept { return kprof_dropped_; }

  // Pure-CPU timestamp delta validator exposed for unit tests.
  [[nodiscard]] static bool kprof_compute_valid_delta_ns(
      uint64_t raw_t0,
      uint64_t raw_t1,
      uint32_t valid_bits,
      uint64_t timer_res_ns,
      double& out_ns) noexcept {
    const uint64_t bits = (valid_bits > 0u && valid_bits < 64u) ? valid_bits : 64u;
    const uint64_t mask = (bits == 64u) ? ~uint64_t{0} : ((uint64_t{1} << bits) - 1u);
    const uint64_t mt0 = raw_t0 & mask;
    const uint64_t mt1 = raw_t1 & mask;
    if (mt0 == 0u || mt1 == 0u) return false;
    const uint64_t dt = (mt1 - mt0) & mask;
    // Reject inverted/stale slot reads (> half counter wrap period) while preserving real wraps.
    if (dt > (mask >> 1)) return false;
    const double res = (timer_res_ns > 0u) ? static_cast<double>(timer_res_ns) : 1.0;
    out_ns = static_cast<double>(dt) * res;
    return true;
  }

  // Allocate private device-local VRAM (zero CPU BAR mapping stalls).
  bool alloc_device_private(
      size_t bytes, ZeDeviceBuffer& out, std::string& err, size_t alignment = 256u) {
    out = ZeDeviceBuffer{};
    if (!initialized_ || bytes == 0) {
      err = "Catalyst-ZE: alloc_device_private invalid state or zero bytes";
      return false;
    }
    ze_device_mem_alloc_desc_t desc{};
    desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    void* ptr = nullptr;
    const ze_result_t rc =
        api_.zeMemAllocDevice(context_, &desc, bytes, alignment, dev_.device, &ptr);
    if (rc != ZE_RESULT_SUCCESS || !ptr) {
      err = "Catalyst-ZE: zeMemAllocDevice(" + std::to_string(bytes) +
            " B) failed: " + detail::ze_result_hex(rc);
      return false;
    }
    out.ptr = ptr;
    out.size = bytes;
    out.is_host_staging = false;
    return true;
  }

  // Allocate pinned host USM staging memory for fast PCIe DMA transfers.
  bool alloc_host_staging(
      size_t bytes, ZeDeviceBuffer& out, std::string& err, size_t alignment = 256u) {
    out = ZeDeviceBuffer{};
    if (!initialized_ || bytes == 0) {
      err = "Catalyst-ZE: alloc_host_staging invalid state or zero bytes";
      return false;
    }
    ze_host_mem_alloc_desc_t desc{};
    desc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
    void* ptr = nullptr;
    const ze_result_t rc = api_.zeMemAllocHost(context_, &desc, bytes, alignment, &ptr);
    if (rc != ZE_RESULT_SUCCESS || !ptr) {
      err = "Catalyst-ZE: zeMemAllocHost(" + std::to_string(bytes) +
            " B) failed: " + detail::ze_result_hex(rc);
      return false;
    }
    out.ptr = ptr;
    out.size = bytes;
    out.is_host_staging = true;
    std::lock_guard<std::mutex> lk(pinned_mu_);
    pinned_[reinterpret_cast<uintptr_t>(ptr)] = bytes;
    return true;
  }

  void free_buffer(ZeDeviceBuffer& buf) noexcept {
    if (buf.is_host_staging) {
      std::lock_guard<std::mutex> lk(pinned_mu_);
      pinned_.erase(reinterpret_cast<uintptr_t>(buf.ptr));
    }
    if (!device_faulted_ && buf.ptr && context_ && api_.zeMemFree) {
      (void)api_.zeMemFree(context_, buf.ptr);
    }
    buf = ZeDeviceBuffer{};
  }

  // Load offline-compiled .zebin (ZE_MODULE_FORMAT_NATIVE) or SPIR-V (.spv) module.
  bool load_module_bytes(
      const std::vector<uint8_t>& bytes,
      uint32_t format,
      ZeModule& out,
      std::string& err,
      const char* build_flags = nullptr) {
    destroy_module(out);
    if (!initialized_ || bytes.empty()) {
      err = "Catalyst-ZE: load_module_bytes invalid state or empty payload";
      return false;
    }
    ze_module_desc_t desc{};
    desc.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
    desc.format = format;
    desc.inputSize = bytes.size();
    desc.pInputModule = bytes.data();
    desc.pBuildFlags = build_flags;

    ze_module_build_log_handle_t log_h = nullptr;
    const ze_result_t rc = api_.zeModuleCreate(context_, dev_.device, &desc, &out.handle, &log_h);
    std::string build_log;
    if (log_h && api_.zeModuleBuildLogGetString && api_.zeModuleBuildLogDestroy) {
      size_t log_sz = 0;
      if (api_.zeModuleBuildLogGetString(log_h, &log_sz, nullptr) == ZE_RESULT_SUCCESS &&
          log_sz > 1u) {
        build_log.resize(log_sz);
        (void)api_.zeModuleBuildLogGetString(log_h, &log_sz, build_log.data());
        while (!build_log.empty() && build_log.back() == '\0') build_log.pop_back();
      }
      (void)api_.zeModuleBuildLogDestroy(log_h);
    }
    if (rc != ZE_RESULT_SUCCESS || !out.handle) {
      err = "Catalyst-ZE: zeModuleCreate failed: " + detail::ze_result_hex(rc);
      if (!build_log.empty()) err += " | log: " + build_log;
      return false;
    }

    uint32_t n_kern = 0;
    ze_result_t krc = api_.zeModuleGetKernelNames(out.handle, &n_kern, nullptr);
    if (krc != ZE_RESULT_SUCCESS) {
      err = "Catalyst-ZE: zeModuleGetKernelNames(count) failed: " + detail::ze_result_hex(krc);
      destroy_module(out);
      return false;
    }
    if (n_kern > 0) {
      std::vector<const char*> names(n_kern, nullptr);
      krc = api_.zeModuleGetKernelNames(out.handle, &n_kern, names.data());
      if (krc != ZE_RESULT_SUCCESS) {
        err = "Catalyst-ZE: zeModuleGetKernelNames failed: " + detail::ze_result_hex(krc);
        destroy_module(out);
        return false;
      }
      out.kernels.reserve(n_kern);
      for (uint32_t i = 0; i < n_kern; ++i) {
        if (!names[i]) continue;
        ze_kernel_desc_t kdesc{};
        kdesc.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kdesc.pKernelName = names[i];
        ze_kernel_handle_t kh = nullptr;
        const ze_result_t crc = api_.zeKernelCreate(out.handle, &kdesc, &kh);
        if (crc != ZE_RESULT_SUCCESS || !kh) {
          err = std::string("Catalyst-ZE: zeKernelCreate('") + names[i] +
                "') failed: " + detail::ze_result_hex(crc);
          destroy_module(out);
          return false;
        }
        // Enable indirect USM residency for kernels that dereference device/host
        // pointers embedded inside argument structs or per-slot pointer tables
        // (e.g. DFlash-2 tree builder codebooks, batched KV pointer arrays).
        if (api_.zeKernelSetIndirectAccess) {
          const ze_kernel_indirect_access_flags_t full_flags =
              ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST |
              ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE |
              ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED;
          ze_result_t irc = api_.zeKernelSetIndirectAccess(kh, full_flags);
          if (irc == ZE_RESULT_ERROR_UNSUPPORTED_FEATURE) {
            const ze_kernel_indirect_access_flags_t core_flags =
                ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST |
                ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE;
            irc = api_.zeKernelSetIndirectAccess(kh, core_flags);
          }
          if (irc != ZE_RESULT_SUCCESS && irc != ZE_RESULT_ERROR_UNSUPPORTED_FEATURE) {
            if (api_.zeKernelDestroy) api_.zeKernelDestroy(kh);
            err = std::string("Catalyst-ZE: zeKernelSetIndirectAccess('") + names[i] +
                  "') failed: " + detail::ze_result_hex(irc);
            destroy_module(out);
            return false;
          }
        }
        out.kernels.push_back(ZeKernelInfo{names[i], kh});
      }
    }
    return true;
  }

  bool load_module_file(const std::filesystem::path& path, ZeModule& out, std::string& err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
      err = "Catalyst-ZE: failed to open module file: " + path.string();
      return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
      err = "Catalyst-ZE: empty module file: " + path.string();
      return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) {
      err = "Catalyst-ZE: failed to read module file: " + path.string();
      return false;
    }
    // Auto-detect SPIR-V magic (0x07230203 LE) vs native ELF64 .zebin.
    uint32_t format = ZE_MODULE_FORMAT_NATIVE;
    if (bytes.size() >= 4u && bytes[0] == 0x03u && bytes[1] == 0x02u && bytes[2] == 0x23u &&
        bytes[3] == 0x07u) {
      format = ZE_MODULE_FORMAT_IL_SPIRV;
    }
    return load_module_bytes(bytes, format, out, err);
  }

  void destroy_module(ZeModule& mod) noexcept {
    if (!device_faulted_ && api_.zeKernelDestroy) {
      for (auto& k : mod.kernels) {
        if (k.handle) api_.zeKernelDestroy(k.handle);
      }
    }
    mod.kernels.clear();
    if (!device_faulted_ && mod.handle && api_.zeModuleDestroy) {
      api_.zeModuleDestroy(mod.handle);
    }
    mod.handle = nullptr;
  }

  // Create a reusable command list (in-order by default for zero-overhead linear bursts).
  bool create_command_list(
      ZeCommandList& out,
      std::string& err,
      ze_command_list_flags_t flags = ZE_COMMAND_LIST_FLAG_IN_ORDER) {
    destroy_command_list(out);
    if (!context_ || !dev_.device) {
      err = "Catalyst-ZE: create_command_list called before context creation";
      return false;
    }
    ze_command_list_desc_t desc{};
    desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    desc.commandQueueGroupOrdinal = dev_.compute_queue_ordinal;
    desc.flags = flags;
    const ze_result_t rc = api_.zeCommandListCreate(context_, dev_.device, &desc, &out.handle);
    if (rc != ZE_RESULT_SUCCESS || !out.handle) {
      err = "Catalyst-ZE: zeCommandListCreate failed: " + detail::ze_result_hex(rc);
      return false;
    }
    out.closed = false;
    out.dispatch_count = 0;
    return true;
  }

  void destroy_command_list(ZeCommandList& cl) noexcept {
    if (!device_faulted_ && cl.handle && api_.zeCommandListDestroy) {
      api_.zeCommandListDestroy(cl.handle);
    }
    cl = ZeCommandList{};
  }

  bool reset_command_list(ZeCommandList& cl, std::string& err) {
    if (device_faulted_) {
      err = "Catalyst-ZE: device already faulted";
      return false;
    }
    if (!cl.valid()) {
      err = "Catalyst-ZE: reset_command_list invalid handle";
      return false;
    }
    const ze_result_t rc = api_.zeCommandListReset(cl.handle);
    if (rc != ZE_RESULT_SUCCESS) {
      err = "Catalyst-ZE: zeCommandListReset failed: " + detail::ze_result_hex(rc);
      return false;
    }
    cl.closed = false;
    cl.dispatch_count = 0;
    return true;
  }

  template <typename PackFn>
  bool append_kernel(
      ZeCommandList& cl,
      const ZeKernelInfo* kernel,
      uint32_t gx,
      uint32_t gy,
      uint32_t gz,
      uint32_t bx,
      uint32_t by,
      uint32_t bz,
      PackFn&& pack_fn,
      std::string& err) {
    if (!cl.valid() || cl.closed || !kernel || !kernel->valid()) {
      err = std::string("Catalyst-ZE: append_kernel invalid: ") +
            (!cl.valid() ? "cl_invalid" : cl.closed ? "cl_closed" : !kernel ? "kernel_null" : "kernel_handle_null");
      return false;
    }
    ze_result_t rc = api_.zeKernelSetGroupSize(kernel->handle, bx, by, bz);
    if (rc != ZE_RESULT_SUCCESS) {
      err = "Catalyst-ZE: zeKernelSetGroupSize(" + kernel->name +
            ") failed: " + detail::ze_result_hex(rc);
      return false;
    }
    ZeArgPacker packer(api_, kernel->handle);
    if (!pack_fn(packer)) return false;

    const ze_group_count_t g{gx, gy, gz};
    size_t kprof_slot = kKprofMaxSlots;
    bool kprof_t0_ok = false;
    if (kprof_enabled_ && !pending_fence_ && api_.zeCommandListAppendWriteGlobalTimestamp &&
        kprof_ts_buf_.ptr && kprof_slot_used_ < kKprofMaxSlots) {
      kprof_slot = kprof_slot_used_++;
      uint64_t* ts_ptr = static_cast<uint64_t*>(kprof_ts_buf_.ptr) + kprof_slot * 8u;
      ts_ptr[0] = 0u;
      ts_ptr[1] = 0u;
      std::atomic_thread_fence(std::memory_order_release);
      kprof_t0_ok = (api_.zeCommandListAppendWriteGlobalTimestamp(
                         cl.handle, &ts_ptr[0], nullptr, 0u, nullptr) == ZE_RESULT_SUCCESS);
    }
    rc = api_.zeCommandListAppendLaunchKernel(cl.handle, kernel->handle, &g, nullptr, 0u, nullptr);
    if (rc != ZE_RESULT_SUCCESS) {
      report_failure("zeCommandListAppendLaunchKernel(" + kernel->name + ")", rc, 0.0,
                     last_exec_replay_, err);
      return false;
    }
    if (kprof_slot < kKprofMaxSlots && kprof_t0_ok) {
      uint64_t* ts_ptr = static_cast<uint64_t*>(kprof_ts_buf_.ptr) + kprof_slot * 8u;
      if (api_.zeCommandListAppendWriteGlobalTimestamp(
              cl.handle, &ts_ptr[1], nullptr, 0u, nullptr) == ZE_RESULT_SUCCESS) {
        kprof_pending_.push_back({kernel->name, gx, gy, bx, kprof_slot});
      }
    }
    record_flight(kernel->name, gx, gy, gz, bx, by, bz, /*in_replay=*/false);
    if (trace_enabled_) {
      std::fprintf(stderr, "[catalyst-ze] append seq=%llu %s grid=(%u,%u,%u) block=(%u,%u,%u)\n",
                   static_cast<unsigned long long>(submit_seq_), kernel->name.c_str(),
                   gx, gy, gz, bx, by, bz);
    }
    ++cl.dispatch_count;
    return true;
  }

  bool append_barrier(ZeCommandList& cl, std::string& err) {
    if (!cl.valid() || cl.closed) {
      err = "Catalyst-ZE: append_barrier invalid or closed command list";
      return false;
    }
    const ze_result_t rc = api_.zeCommandListAppendBarrier(cl.handle, nullptr, 0u, nullptr);
    if (rc != ZE_RESULT_SUCCESS) {
      err = "Catalyst-ZE: zeCommandListAppendBarrier failed: " + detail::ze_result_hex(rc);
      return false;
    }
    return true;
  }

  bool append_memcpy(
      ZeCommandList& cl, void* dst, const void* src, size_t bytes, std::string& err) {
    if (!cl.valid() || cl.closed) {
      err = "Catalyst-ZE: append_memcpy invalid or closed command list";
      return false;
    }
    const ze_result_t rc =
        api_.zeCommandListAppendMemoryCopy(cl.handle, dst, src, bytes, nullptr, 0u, nullptr);
    if (rc != ZE_RESULT_SUCCESS) {
      err = "Catalyst-ZE: zeCommandListAppendMemoryCopy failed: " + detail::ze_result_hex(rc);
      return false;
    }
    return true;
  }

  bool close_command_list(ZeCommandList& cl, std::string& err) {
    if (!cl.valid()) {
      err = "Catalyst-ZE: close_command_list invalid handle";
      return false;
    }
    if (cl.closed) return true;
    const ze_result_t rc = api_.zeCommandListClose(cl.handle);
    if (rc != ZE_RESULT_SUCCESS) {
      err = "Catalyst-ZE: zeCommandListClose failed: " + detail::ze_result_hex(rc);
      return false;
    }
    cl.closed = true;
    return true;
  }

  bool wait_pending_fence(
      std::string& err,
      uint64_t timeout_ns = std::numeric_limits<uint64_t>::max()) {
    if (device_faulted_) {
      pending_fence_ = false;
      err = "Catalyst-ZE: device already faulted";
      return false;
    }
    if (!pending_fence_) return true;
    pending_fence_ = false;
    const bool ok = wait_fence_bounded(sync_fence_, "zeFenceHostSynchronize", err, timeout_ns);
    if (ok && kprof_enabled_) kprof_harvest_pending();
    return ok;
  }

  // Execute a closed (pre-baked or one-shot) command list, optionally asynchronously.
  bool execute_list(
      ZeCommandList& cl,
      bool wait_completion,
      std::string& err,
      uint64_t timeout_ns = std::numeric_limits<uint64_t>::max(),
      bool is_replay = false) {
    if (device_faulted_) {
      err = "Catalyst-ZE: device already faulted";
      return false;
    }
    if (!initialized_ || !cl.valid()) {
      err = "Catalyst-ZE: execute_list invalid state";
      return false;
    }
    if (!cl.closed && !close_command_list(cl, err)) return false;
    if (!wait_pending_fence(err, timeout_ns)) return false;

    const auto t0 = std::chrono::steady_clock::now();
    ze_result_t rc = api_.zeFenceReset(sync_fence_);
    if (rc != ZE_RESULT_SUCCESS) {
      report_failure("zeFenceReset", rc, 0.0, is_replay, err);
      return false;
    }
    ++submit_seq_;
    last_exec_replay_ = is_replay;
    if (is_replay) {
      record_flight("<replay_command_list>", cl.dispatch_count, 1u, 1u, 0u, 0u, 0u,
                    /*in_replay=*/true);
    }
    if (trace_enabled_) {
      std::fprintf(stderr, "[catalyst-ze] submit seq=%llu dispatches=%u replay=%d wait=%d\n",
                   static_cast<unsigned long long>(submit_seq_), cl.dispatch_count,
                   is_replay ? 1 : 0, wait_completion ? 1 : 0);
    }
    ze_command_list_handle_t list_h = cl.handle;
    rc = api_.zeCommandQueueExecuteCommandLists(compute_queue_, 1u, &list_h, sync_fence_);
    if (rc != ZE_RESULT_SUCCESS) {
      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      report_failure("zeCommandQueueExecuteCommandLists", rc, elapsed_ms, is_replay, err);
      return false;
    }
    pending_fence_ = true;
    if (wait_completion) return wait_pending_fence(err, timeout_ns);
    return true;
  }

  bool sync_queue_bounded(std::string& err, uint64_t timeout_ms_override = 0u) {
    if (!initialized_ || !compute_queue_ || !api_.zeCommandQueueSynchronize) return true;
    const uint64_t budget_ms = (timeout_ms_override > 0u) ? timeout_ms_override : fence_timeout_ms_;
    const bool infinite = (budget_ms == 0u);
    const uint64_t slice_ms = infinite ? 500u : std::min<uint64_t>(500u, std::max<uint64_t>(1u, budget_ms));
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
      const ze_result_t rc = api_.zeCommandQueueSynchronize(compute_queue_, slice_ms * 1000000ull);
      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (rc == ZE_RESULT_SUCCESS) return true;
      if (rc != ZE_RESULT_NOT_READY) {
        report_failure("zeCommandQueueSynchronize", rc, elapsed_ms, last_exec_replay_, err);
        return false;
      }
      if (!infinite && elapsed_ms >= static_cast<double>(budget_ms)) {
        report_failure("zeCommandQueueSynchronize(WATCHDOG_TIMEOUT)", rc, elapsed_ms,
                       last_exec_replay_, err);
        return false;
      }
    }
  }

  bool execute_sync(
      ZeCommandList& cl,
      std::string& err,
      uint64_t timeout_ns = std::numeric_limits<uint64_t>::max()) {
    return execute_list(cl, true, err, timeout_ns);
  }

  bool copy_sync(void* dst, const void* src, size_t bytes, std::string& err) {
    if (bytes == 0) return true;
    if (!wait_pending_fence(err)) return false;
    if (!reset_command_list(sync_cl_, err)) return false;
    if (!append_memcpy(sync_cl_, dst, src, bytes, err)) return false;
    return execute_sync(sync_cl_, err);
  }

  bool fill_zero_sync(void* dst, size_t bytes, std::string& err) {
    if (bytes == 0) return true;
    if (!wait_pending_fence(err)) return false;
    if (!reset_command_list(sync_cl_, err)) return false;
    const uint32_t zero = 0u;
    const size_t pat_sz = ((bytes & 3u) == 0u) ? 4u : 1u;
    const ze_result_t rc = api_.zeCommandListAppendMemoryFill(
        sync_cl_.handle, dst, &zero, pat_sz, bytes, nullptr, 0u, nullptr);
    if (rc != ZE_RESULT_SUCCESS) {
      err = "Catalyst-ZE: zeCommandListAppendMemoryFill failed: " + detail::ze_result_hex(rc);
      return false;
    }
    return execute_sync(sync_cl_, err);
  }

  // Whether the card may read and write this host memory itself: only what alloc_host_staging() gave. Other pages of the
  // process the kernel may move at any moment, and a card that reads them just then faults, which ends the process.
  bool is_pinned(const void* host, size_t bytes) const {
    std::lock_guard<std::mutex> lk(pinned_mu_);
    const auto at = reinterpret_cast<uintptr_t>(host);
    auto it = pinned_.upper_bound(at);
    return it != pinned_.begin() && at + bytes <= (--it)->first + it->second;
  }

  // Large ones go through the staging memory piece by piece, unless they are pinned themselves.
  bool copy_h2d(void* dst_dev, const void* src_host, size_t bytes, std::string& err) {
    if (bytes == 0) return true;
    if (!wait_pending_fence(err)) return false;
    if (!host_staging_.valid() || (bytes > host_staging_.size && is_pinned(src_host, bytes))) return copy_sync(dst_dev, src_host, bytes, err);
    for (size_t at = 0; at < bytes; at += host_staging_.size) {
      const size_t n = std::min(bytes - at, host_staging_.size);
      std::memcpy(host_staging_.ptr, static_cast<const uint8_t*>(src_host) + at, n);
      if (!copy_sync(static_cast<uint8_t*>(dst_dev) + at, host_staging_.ptr, n, err)) return false;
    }
    return true;
  }

  bool copy_d2h(void* dst_host, const void* src_dev, size_t bytes, std::string& err) {
    if (bytes == 0) return true;
    if (!wait_pending_fence(err)) return false;
    if (!host_staging_.valid() || (bytes > host_staging_.size && is_pinned(dst_host, bytes))) return copy_sync(dst_host, src_dev, bytes, err);
    for (size_t at = 0; at < bytes; at += host_staging_.size) {
      const size_t n = std::min(bytes - at, host_staging_.size);
      if (!copy_sync(host_staging_.ptr, static_cast<const uint8_t*>(src_dev) + at, n, err)) return false;
      std::memcpy(static_cast<uint8_t*>(dst_host) + at, host_staging_.ptr, n);
    }
    return true;
  }

  struct CopyOp {
    void* dst = nullptr;
    const void* src = nullptr;
    size_t bytes = 0;
  };

  // Batches multiple host->device transfers into a single command list + single fence sync
  // using 64B-aligned slices of pinned host_staging_ whenever spans fit.
  bool copy_h2d_batch(std::span<const CopyOp> ops, std::string& err) {
    if (ops.empty()) return true;
    if (!wait_pending_fence(err)) return false;
    const size_t cap = host_staging_.valid() ? host_staging_.size : 0u;
    size_t st_off = 0u;
    bool cl_open = false;
    auto flush_cl = [&]() -> bool {
      if (!cl_open) return true;
      cl_open = false;
      st_off = 0u;
      return execute_sync(sync_cl_, err);
    };
    for (const auto& op : ops) {
      if (op.bytes == 0u) continue;
      if (cap > 0u && op.bytes <= cap) {
        const size_t aligned = (op.bytes + 63u) & ~size_t{63u};
        if (st_off + op.bytes > cap) {
          if (!flush_cl()) return false;
        }
        if (!cl_open) {
          if (!reset_command_list(sync_cl_, err)) return false;
          cl_open = true;
        }
        uint8_t* st_ptr = static_cast<uint8_t*>(host_staging_.ptr) + st_off;
        std::memcpy(st_ptr, op.src, op.bytes);
        if (!append_memcpy(sync_cl_, op.dst, st_ptr, op.bytes, err)) return false;
        st_off += std::min(aligned, cap - st_off);
      } else if (!flush_cl() || !copy_h2d(op.dst, op.src, op.bytes, err)) {
        return false;
      }
    }
    return flush_cl();
  }

  // Batches multiple device->host transfers into a single command list + single fence sync
  // using 64B-aligned slices of pinned host_staging_ whenever spans fit.
  bool copy_d2h_batch(std::span<const CopyOp> ops, std::string& err) {
    if (ops.empty()) return true;
    if (!wait_pending_fence(err)) return false;
    const size_t cap = host_staging_.valid() ? host_staging_.size : 0u;
    struct PendingCopyOut {
      void* dst = nullptr;
      size_t st_off = 0u;
      size_t bytes = 0u;
    };
    std::vector<PendingCopyOut> outs;
    outs.reserve(ops.size());
    size_t st_off = 0u;
    bool cl_open = false;
    auto flush_cl = [&]() -> bool {
      if (!cl_open) return true;
      cl_open = false;
      if (!execute_sync(sync_cl_, err)) return false;
      for (const auto& o : outs) {
        std::memcpy(o.dst, static_cast<const uint8_t*>(host_staging_.ptr) + o.st_off, o.bytes);
      }
      outs.clear();
      st_off = 0u;
      return true;
    };
    for (const auto& op : ops) {
      if (op.bytes == 0u) continue;
      if (cap > 0u && op.bytes <= cap) {
        const size_t aligned = (op.bytes + 63u) & ~size_t{63u};
        if (st_off + op.bytes > cap) {
          if (!flush_cl()) return false;
        }
        if (!cl_open) {
          if (!reset_command_list(sync_cl_, err)) return false;
          cl_open = true;
        }
        uint8_t* st_ptr = static_cast<uint8_t*>(host_staging_.ptr) + st_off;
        if (!append_memcpy(sync_cl_, st_ptr, op.src, op.bytes, err)) return false;
        outs.push_back(PendingCopyOut{op.dst, st_off, op.bytes});
        st_off += std::min(aligned, cap - st_off);
      } else if (!flush_cl() || !copy_d2h(op.dst, op.src, op.bytes, err)) {
        return false;
      }
    }
    return flush_cl();
  }

  // Zero-CPU-copy transfer between device VRAM and caller-owned pinned host USM
  // using the dedicated copy queue when available (falls back to compute queue).
  // Memory that is not pinned takes the staging memory and the compute queue, which belong to one thread: such a caller
  // must not pass sync_compute = false from another.
  bool copy_h2d_copyq(
      void* dst_dev, const void* src_host_pinned, size_t bytes, std::string& err,
      bool sync_compute = true) {
    if (!is_pinned(src_host_pinned, bytes)) return copy_h2d(dst_dev, src_host_pinned, bytes, err);
    return copy_via_copyq(dst_dev, src_host_pinned, bytes, err, sync_compute);
  }

  bool copy_d2h_copyq(
      void* dst_host_pinned, const void* src_dev, size_t bytes, std::string& err,
      bool sync_compute = true) {
    if (!is_pinned(dst_host_pinned, bytes)) return copy_d2h(dst_host_pinned, src_dev, bytes, err);
    return copy_via_copyq(dst_host_pinned, src_dev, bytes, err, sync_compute);
  }

  bool memset_d8(void* dst_dev, uint8_t value, size_t bytes, std::string& err) {
    if (bytes == 0) return true;
    if (value == 0u) return fill_zero_sync(dst_dev, bytes, err);
    if (!wait_pending_fence(err)) return false;
    if (!reset_command_list(sync_cl_, err)) return false;
    const ze_result_t rc = api_.zeCommandListAppendMemoryFill(
        sync_cl_.handle, dst_dev, &value, 1u, bytes, nullptr, 0u, nullptr);
    if (rc != ZE_RESULT_SUCCESS) {
      err = "Catalyst-ZE: zeCommandListAppendMemoryFill(d8) failed: " + detail::ze_result_hex(rc);
      return false;
    }
    return execute_sync(sync_cl_, err);
  }

  bool replay_sequence(PrebakedZeSequence& seq, bool wait_completion, std::string& err) {
    return execute_list(seq.cl, wait_completion, err,
                        std::numeric_limits<uint64_t>::max(), /*is_replay=*/true);
  }

  static constexpr size_t kFlightRingSize = 64u;
  static constexpr size_t kFlightDumpTail = 16u;
  static constexpr uint64_t kDefaultFenceTimeoutMs = 30000u;

  [[nodiscard]] uint64_t fence_timeout_ms() const noexcept { return fence_timeout_ms_; }
  void set_fence_timeout_ms(uint64_t ms) noexcept { fence_timeout_ms_ = ms; }
  [[nodiscard]] uint64_t submit_seq() const noexcept { return submit_seq_; }
  [[nodiscard]] size_t flight_recorder_count() const noexcept { return flight_count_; }

  [[nodiscard]] std::vector<ZeFlightEntry> flight_recorder_snapshot(size_t max_entries = kFlightRingSize) const {
    const size_t n = std::min(max_entries, flight_count_);
    std::vector<ZeFlightEntry> out;
    out.reserve(n);
    for (size_t i = n; i > 0u; --i) {
      const size_t idx = (flight_head_ + kFlightRingSize - i) % kFlightRingSize;
      out.push_back(flight_ring_[idx]);
    }
    return out;
  }

  [[nodiscard]] std::string format_crime_scene(
      std::string_view op, ze_result_t rc, double elapsed_ms, bool is_replay) const {
    std::ostringstream oss;
    oss << "Catalyst-ZE FAULT: op=" << op
        << " rc=" << detail::ze_result_hex(rc)
        << " dev='" << dev_.name << "'"
        << " bdf=" << (dev_.pci_bdf.empty() ? "unknown" : dev_.pci_bdf)
        << " elapsed_ms=" << static_cast<uint64_t>(elapsed_ms)
        << " replay=" << (is_replay ? 1 : 0)
        << " submit_seq=" << submit_seq_
        << " vram_alloc_mib=" << (allocated_device_bytes_ / (1024u * 1024u))
        << "\n  last_dispatches (up to " << kFlightDumpTail << "):";
    const auto tail = flight_recorder_snapshot(kFlightDumpTail);
    if (tail.empty()) {
      oss << " <none>\n";
    } else {
      oss << "\n";
      for (size_t i = 0; i < tail.size(); ++i) {
        const auto& e = tail[i];
        oss << "    [" << i << "] seq=" << e.submit_seq
            << " replay=" << (e.in_replay ? 1 : 0)
            << " " << e.name
            << " g=(" << e.gx << "," << e.gy << "," << e.gz << ")"
            << " b=(" << e.bx << "," << e.by << "," << e.bz << ")\n";
      }
    }
    return oss.str();
  }

  void destroy_sequence(PrebakedZeSequence& seq) noexcept {
    destroy_command_list(seq.cl);
  }

  [[nodiscard]] size_t query_free_vram_bytes() const noexcept {
    if (!initialized_) return 0u;
    const size_t total = static_cast<size_t>(dev_.vram_bytes);
    return (total > allocated_device_bytes_) ? (total - allocated_device_bytes_) : 0u;
  }

  void track_device_alloc(size_t bytes) noexcept { allocated_device_bytes_ += bytes; }
  void track_device_free(size_t bytes) noexcept {
    allocated_device_bytes_ = (allocated_device_bytes_ >= bytes) ? (allocated_device_bytes_ - bytes) : 0u;
  }

  [[nodiscard]] bool vmm_symbols_loaded() const noexcept {
    return api_.zeVirtualMemQueryPageSize && api_.zeVirtualMemReserve &&
           api_.zeVirtualMemFree && api_.zePhysicalMemCreate && api_.zePhysicalMemDestroy &&
           api_.zeVirtualMemMap && api_.zeVirtualMemUnmap;
  }

  [[nodiscard]] size_t vmm_granularity() const noexcept {
    if (!initialized_ || !vmm_symbols_loaded()) return 0u;
    size_t ps = 0u;
    if (api_.zeVirtualMemQueryPageSize(context_, dev_.device, 2ull << 20, &ps) != ZE_RESULT_SUCCESS) {
      return 0u;
    }
    return ps;
  }

  [[nodiscard]] bool vmm_available() const noexcept { return vmm_granularity() > 0u; }

  bool vmm_reserve(size_t bytes, uint64_t& out_va, std::string& err) {
    out_va = 0u;
    if (!initialized_ || !vmm_symbols_loaded() || bytes == 0u) {
      err = "Catalyst-ZE: vmm_reserve invalid state or zero bytes";
      return false;
    }
    void* ptr = nullptr;
    const ze_result_t rc = api_.zeVirtualMemReserve(context_, nullptr, bytes, &ptr);
    if (rc != ZE_RESULT_SUCCESS || !ptr) {
      err = "Catalyst-ZE: zeVirtualMemReserve(" + std::to_string(bytes) +
            " B) failed: " + detail::ze_result_hex(rc);
      return false;
    }
    out_va = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
    return true;
  }

  void vmm_free_va(uint64_t va, size_t bytes) noexcept {
    if (!device_faulted_ && va && bytes && context_ && api_.zeVirtualMemFree) {
      (void)api_.zeVirtualMemFree(
          context_, reinterpret_cast<const void*>(static_cast<uintptr_t>(va)), bytes);
    }
  }

  bool vmm_map_chunk(uint64_t va, size_t bytes, ze_physical_mem_handle_t& out_pmem, std::string& err) {
    out_pmem = nullptr;
    if (!initialized_ || !vmm_symbols_loaded() || !va || bytes == 0u) {
      err = "Catalyst-ZE: vmm_map_chunk invalid state";
      return false;
    }
    ze_physical_mem_desc_t desc{};
    desc.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
    desc.flags = ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE;
    desc.size = bytes;
    ze_physical_mem_handle_t pmem = nullptr;
    ze_result_t rc = api_.zePhysicalMemCreate(context_, dev_.device, &desc, &pmem);
    if (rc != ZE_RESULT_SUCCESS || !pmem) {
      err = "Catalyst-ZE: zePhysicalMemCreate(" + std::to_string(bytes) +
            " B) failed: " + detail::ze_result_hex(rc);
      return false;
    }
    rc = api_.zeVirtualMemMap(
        context_, reinterpret_cast<const void*>(static_cast<uintptr_t>(va)), bytes,
        pmem, 0u, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE);
    if (rc != ZE_RESULT_SUCCESS) {
      (void)api_.zePhysicalMemDestroy(context_, pmem);
      err = "Catalyst-ZE: zeVirtualMemMap(" + std::to_string(bytes) +
            " B) failed: " + detail::ze_result_hex(rc);
      return false;
    }
    out_pmem = pmem;
    track_device_alloc(bytes);
    return true;
  }

  void vmm_unmap_chunk(uint64_t va, size_t bytes, ze_physical_mem_handle_t pmem) noexcept {
    if (!context_) return;
    if (!device_faulted_) {
      if (va && bytes && api_.zeVirtualMemUnmap) {
        (void)api_.zeVirtualMemUnmap(
            context_, reinterpret_cast<const void*>(static_cast<uintptr_t>(va)), bytes);
      }
      if (pmem && api_.zePhysicalMemDestroy) {
        (void)api_.zePhysicalMemDestroy(context_, pmem);
      }
    }
    track_device_free(bytes);
  }

 private:
  void destroy_copy_queue_handles() noexcept {
    if (!device_faulted_) {
      if (copy_cl_.handle && api_.zeCommandListDestroy) api_.zeCommandListDestroy(copy_cl_.handle);
      if (copy_fence_ && api_.zeFenceDestroy) api_.zeFenceDestroy(copy_fence_);
      if (copy_queue_ && api_.zeCommandQueueDestroy) api_.zeCommandQueueDestroy(copy_queue_);
    }
    copy_cl_ = ZeCommandList{};
    copy_fence_ = nullptr;
    copy_queue_ = nullptr;
  }

  bool wait_fence_bounded(
      ze_fence_handle_t fence,
      std::string_view op,
      std::string& err,
      uint64_t timeout_ns = std::numeric_limits<uint64_t>::max()) {
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t budget_ms = fence_timeout_ms_;
    if (timeout_ns != std::numeric_limits<uint64_t>::max()) {
      budget_ms = std::max<uint64_t>(1u, timeout_ns / 1000000ull);
    }
    const bool infinite = (budget_ms == 0u);
    const uint64_t slice_ms = infinite ? 500u : std::min<uint64_t>(500u, std::max<uint64_t>(1u, budget_ms));
    const uint64_t slice_ns = slice_ms * 1000000ull;

    for (;;) {
      const ze_result_t rc = api_.zeFenceHostSynchronize(fence, slice_ns);
      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (rc == ZE_RESULT_SUCCESS) {
        if (trace_enabled_) {
          std::fprintf(stderr, "[catalyst-ze] sync ok seq=%llu replay=%d elapsed=%.2f ms\n",
                       static_cast<unsigned long long>(submit_seq_), last_exec_replay_ ? 1 : 0,
                       elapsed_ms);
        }
        return true;
      }
      if (rc != ZE_RESULT_NOT_READY) {
        report_failure(op, rc, elapsed_ms, last_exec_replay_, err);
        return false;
      }
      if (!infinite && elapsed_ms >= static_cast<double>(budget_ms)) {
        report_failure(std::string(op) + "(WATCHDOG_TIMEOUT)", rc, elapsed_ms,
                       last_exec_replay_, err);
        return false;
      }
    }
  }

  bool copy_via_copyq(
      void* dst, const void* src, size_t bytes, std::string& err, bool sync_compute) {
    if (bytes == 0) return true;
    if (device_faulted_) {
      err = "Catalyst-ZE: device already faulted";
      return false;
    }
    if (sync_compute && !wait_pending_fence(err)) return false;
    if (!has_dedicated_copy_queue_active()) {
      return copy_sync(dst, src, bytes, err);
    }
    if (!reset_command_list(copy_cl_, err)) return false;
    if (!append_memcpy(copy_cl_, dst, src, bytes, err)) return false;
    if (!close_command_list(copy_cl_, err)) return false;
    ze_result_t rc = api_.zeFenceReset(copy_fence_);
    if (rc != ZE_RESULT_SUCCESS) {
      report_failure("zeFenceReset(copyq)", rc, 0.0, false, err);
      return false;
    }
    ze_command_list_handle_t list_h = copy_cl_.handle;
    rc = api_.zeCommandQueueExecuteCommandLists(copy_queue_, 1u, &list_h, copy_fence_);
    if (rc != ZE_RESULT_SUCCESS) {
      report_failure("zeCommandQueueExecuteCommandLists(copyq)", rc, 0.0, false, err);
      return false;
    }
    return wait_fence_bounded(copy_fence_, "zeFenceHostSynchronize(copyq)", err);
  }

  void record_flight(
      std::string_view name, uint32_t gx, uint32_t gy, uint32_t gz,
      uint32_t bx, uint32_t by, uint32_t bz, bool in_replay) noexcept {
    auto& e = flight_ring_[flight_head_];
    const size_t n = std::min(name.size(), sizeof(e.name) - 1u);
    std::memcpy(e.name, name.data(), n);
    e.name[n] = '\0';
    e.gx = gx; e.gy = gy; e.gz = gz;
    e.bx = bx; e.by = by; e.bz = bz;
    e.submit_seq = submit_seq_;
    e.in_replay = in_replay;
    flight_head_ = (flight_head_ + 1u) % kFlightRingSize;
    if (flight_count_ < kFlightRingSize) ++flight_count_;
  }

  void report_failure(
      std::string_view op, ze_result_t rc, double elapsed_ms, bool is_replay,
      std::string& err) {
    device_faulted_ = true;
    pending_fence_ = false;
    const std::string diag = format_crime_scene(op, rc, elapsed_ms, is_replay);
    std::fprintf(stderr, "%s", diag.c_str());
    std::fflush(stderr);
    err = diag;
  }

  struct KprofPending {
    std::string name;
    uint32_t gx = 0;
    uint32_t gy = 0;
    uint32_t bx = 0;
    size_t slot = 0;
  };
  struct KprofStat {
    uint64_t calls = 0;
    double total_ns = 0.0;
    double min_ns = 1e30;
    double max_ns = 0.0;
  };

  void kprof_harvest_pending() {
    if (!kprof_ts_buf_.ptr || kprof_pending_.empty()) {
      kprof_pending_.clear();
      kprof_slot_used_ = 0u;
      return;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint64_t* base = static_cast<const uint64_t*>(kprof_ts_buf_.ptr);
    for (const auto& p : kprof_pending_) {
      const uint64_t t0 = base[p.slot * 8u + 0u];
      const uint64_t t1 = base[p.slot * 8u + 1u];
      double ns = 0.0;
      if (!kprof_compute_valid_delta_ns(
              t0, t1, dev_.kernel_ts_valid_bits, dev_.timer_resolution_ns, ns)) {
        ++kprof_dropped_;
        continue;
      }
      char key_buf[160];
      std::snprintf(key_buf, sizeof(key_buf), "%s (g=%ux%u,b=%u)", p.name.c_str(), p.gx, p.gy, p.bx);
      auto& st = kprof_stats_[std::string(key_buf)];
      ++st.calls;
      st.total_ns += ns;
      st.min_ns = std::min(st.min_ns, ns);
      st.max_ns = std::max(st.max_ns, ns);
    }
    kprof_pending_.clear();
    kprof_slot_used_ = 0u;
  }

  static constexpr size_t kHostStagingBytes = 2u * 1024u * 1024u;
  static constexpr size_t kKprofMaxSlots = 4096u;
  ZeApiTable api_{};
  bool owns_dl_ = false;
  bool initialized_ = false;
  bool device_faulted_ = false;
  bool pending_fence_ = false;
  bool trace_enabled_ = false;
  bool kprof_enabled_ = false;
  bool last_exec_replay_ = false;
  uint64_t fence_timeout_ms_ = kDefaultFenceTimeoutMs;
  uint64_t submit_seq_ = 0u;
  size_t flight_head_ = 0u;
  size_t flight_count_ = 0u;
  std::array<ZeFlightEntry, kFlightRingSize> flight_ring_{};
  ZeDeviceInfo dev_{};
  size_t allocated_device_bytes_ = 0u;
  ze_context_handle_t context_ = nullptr;
  bool owns_context_ = false;
  ze_command_queue_handle_t compute_queue_ = nullptr;
  ze_fence_handle_t sync_fence_ = nullptr;
  ZeCommandList sync_cl_{};
  ze_command_queue_handle_t copy_queue_ = nullptr;
  ze_fence_handle_t copy_fence_ = nullptr;
  ZeCommandList copy_cl_{};
  ZeDeviceBuffer host_staging_{};
  mutable std::mutex pinned_mu_;
  std::map<uintptr_t, size_t> pinned_;  // host memory the card may reach: where it begins, and how long it is
  ZeDeviceBuffer kprof_ts_buf_{};
  size_t kprof_slot_used_ = 0u;
  uint64_t kprof_dropped_ = 0u;
  std::vector<KprofPending> kprof_pending_{};
  std::map<std::string, KprofStat> kprof_stats_{};
};

// Contiguous virtual address reservation backed on demand by physical Level Zero pages.
class ZeElasticKvBand {
 public:
  ZeElasticKvBand() = default;
  ~ZeElasticKvBand() { shutdown(); }

  ZeElasticKvBand(const ZeElasticKvBand&) = delete;
  ZeElasticKvBand& operator=(const ZeElasticKvBand&) = delete;

  static constexpr size_t align_up(size_t v, size_t a) noexcept {
    return (a == 0u) ? v : ((v + a - 1u) & ~(a - 1u));
  }

  [[nodiscard]] bool init(
      ZeRuntime* rt,
      size_t n_layers,
      size_t layer_stride_bytes,
      size_t requested_page_bytes,
      std::string& err,
      size_t v_layer_stride_bytes = 0u,
      size_t v_requested_page_bytes = 0u) {
    shutdown();
    if (!rt || !rt->vmm_available()) {
      err = "ZeElasticKvBand: Level Zero VMM not available";
      return false;
    }
    const size_t gran = rt->vmm_granularity();
    page_bytes_ = align_up(std::max(requested_page_bytes, gran), gran);
    layer_stride_ = align_up(layer_stride_bytes, page_bytes_);
    v_page_bytes_ = (v_requested_page_bytes > 0u)
                        ? align_up(std::max(v_requested_page_bytes, gran), gran)
                        : page_bytes_;
    v_layer_stride_ = (v_layer_stride_bytes > 0u)
                          ? align_up(v_layer_stride_bytes, v_page_bytes_)
                          : align_up(layer_stride_bytes, v_page_bytes_);
    n_layers_ = n_layers;
    n_pages_ = (layer_stride_ + page_bytes_ - 1u) / page_bytes_;
    v_n_pages_ = (v_layer_stride_ + v_page_bytes_ - 1u) / v_page_bytes_;
    total_half_bytes_ = n_layers_ * layer_stride_;
    v_total_half_bytes_ = n_layers_ * v_layer_stride_;
    rt_ = rt;

    if (!rt_->vmm_reserve(total_half_bytes_, k_va_, err)) return false;
    if (!rt_->vmm_reserve(v_total_half_bytes_, v_va_, err)) {
      rt_->vmm_free_va(k_va_, total_half_bytes_);
      k_va_ = 0u;
      return false;
    }
    k_handles_.assign(n_pages_ * n_layers_, nullptr);
    v_handles_.assign(v_n_pages_ * n_layers_, nullptr);
    k_page_backed_.assign(n_pages_, 0u);
    v_page_backed_.assign(v_n_pages_, 0u);
    resident_bytes_ = 0u;
    return true;
  }

  [[nodiscard]] bool ensure_k_page(size_t page_idx, std::string& err) {
    if (page_idx >= n_pages_) {
      err = "ZeElasticKvBand: k page_idx out of range";
      return false;
    }
    if (k_page_backed_[page_idx]) return true;
    for (size_t l = 0u; l < n_layers_; ++l) {
      const size_t off = l * layer_stride_ + page_idx * page_bytes_;
      const size_t slot = page_idx * n_layers_ + l;
      if (!rt_->vmm_map_chunk(k_va_ + off, page_bytes_, k_handles_[slot], err)) {
        for (size_t rl = 0u; rl <= l; ++rl) {
          const size_t roff = rl * layer_stride_ + page_idx * page_bytes_;
          const size_t rslot = page_idx * n_layers_ + rl;
          if (k_handles_[rslot]) {
            rt_->vmm_unmap_chunk(k_va_ + roff, page_bytes_, k_handles_[rslot]);
            k_handles_[rslot] = nullptr;
          }
        }
        return false;
      }
    }
    k_page_backed_[page_idx] = 1u;
    resident_bytes_ += n_layers_ * page_bytes_;
    return true;
  }

  [[nodiscard]] bool ensure_v_page(size_t page_idx, std::string& err) {
    if (page_idx >= v_n_pages_) {
      err = "ZeElasticKvBand: v page_idx out of range";
      return false;
    }
    if (v_page_backed_[page_idx]) return true;
    for (size_t l = 0u; l < n_layers_; ++l) {
      const size_t off = l * v_layer_stride_ + page_idx * v_page_bytes_;
      const size_t slot = page_idx * n_layers_ + l;
      if (!rt_->vmm_map_chunk(v_va_ + off, v_page_bytes_, v_handles_[slot], err)) {
        for (size_t rl = 0u; rl <= l; ++rl) {
          const size_t roff = rl * v_layer_stride_ + page_idx * v_page_bytes_;
          const size_t rslot = page_idx * n_layers_ + rl;
          if (v_handles_[rslot]) {
            rt_->vmm_unmap_chunk(v_va_ + roff, v_page_bytes_, v_handles_[rslot]);
            v_handles_[rslot] = nullptr;
          }
        }
        return false;
      }
    }
    v_page_backed_[page_idx] = 1u;
    resident_bytes_ += n_layers_ * v_page_bytes_;
    return true;
  }

  [[nodiscard]] bool ensure_page(size_t page_idx, std::string& err) {
    if (!ensure_k_page(page_idx, err)) return false;
    if (!ensure_v_page(page_idx, err)) {
      release_k(page_idx);
      return false;
    }
    return true;
  }

  void release_k(size_t page_idx) noexcept {
    if (!rt_ || rt_->device_faulted() || page_idx >= n_pages_ || !k_page_backed_[page_idx]) return;
    for (size_t l = 0u; l < n_layers_; ++l) {
      const size_t off = l * layer_stride_ + page_idx * page_bytes_;
      const size_t slot = page_idx * n_layers_ + l;
      if (k_handles_[slot]) {
        rt_->vmm_unmap_chunk(k_va_ + off, page_bytes_, k_handles_[slot]);
        k_handles_[slot] = nullptr;
      }
    }
    k_page_backed_[page_idx] = 0u;
    const size_t dec = n_layers_ * page_bytes_;
    resident_bytes_ = (resident_bytes_ >= dec) ? (resident_bytes_ - dec) : 0u;
  }

  void release_v(size_t page_idx) noexcept {
    if (!rt_ || rt_->device_faulted() || page_idx >= v_n_pages_ || !v_page_backed_[page_idx]) return;
    for (size_t l = 0u; l < n_layers_; ++l) {
      const size_t off = l * v_layer_stride_ + page_idx * v_page_bytes_;
      const size_t slot = page_idx * n_layers_ + l;
      if (v_handles_[slot]) {
        rt_->vmm_unmap_chunk(v_va_ + off, v_page_bytes_, v_handles_[slot]);
        v_handles_[slot] = nullptr;
      }
    }
    v_page_backed_[page_idx] = 0u;
    const size_t dec = n_layers_ * v_page_bytes_;
    resident_bytes_ = (resident_bytes_ >= dec) ? (resident_bytes_ - dec) : 0u;
  }

  void release(size_t page_idx) noexcept {
    release_k(page_idx);
    release_v(page_idx);
  }

  void shutdown() noexcept {
    if (rt_ && !rt_->device_faulted()) {
      for (size_t p = 0u; p < n_pages_; ++p) release_k(p);
      for (size_t p = 0u; p < v_n_pages_; ++p) release_v(p);
      if (k_va_) rt_->vmm_free_va(k_va_, total_half_bytes_);
      if (v_va_) rt_->vmm_free_va(v_va_, v_total_half_bytes_);
    }
    rt_ = nullptr;
    k_va_ = 0u;
    v_va_ = 0u;
    n_layers_ = 0u;
    layer_stride_ = 0u;
    v_layer_stride_ = 0u;
    page_bytes_ = 0u;
    v_page_bytes_ = 0u;
    n_pages_ = 0u;
    v_n_pages_ = 0u;
    total_half_bytes_ = 0u;
    v_total_half_bytes_ = 0u;
    resident_bytes_ = 0u;
    k_handles_.clear();
    v_handles_.clear();
    k_page_backed_.clear();
    v_page_backed_.clear();
  }

  [[nodiscard]] bool initialized() const noexcept { return rt_ != nullptr && k_va_ != 0u && v_va_ != 0u; }
  [[nodiscard]] uint64_t k_va() const noexcept { return k_va_; }
  [[nodiscard]] uint64_t v_va() const noexcept { return v_va_; }
  [[nodiscard]] size_t layer_stride() const noexcept { return layer_stride_; }
  [[nodiscard]] size_t v_layer_stride() const noexcept { return v_layer_stride_; }
  [[nodiscard]] size_t page_bytes() const noexcept { return page_bytes_; }
  [[nodiscard]] size_t v_page_bytes() const noexcept { return v_page_bytes_; }
  [[nodiscard]] size_t n_pages() const noexcept { return n_pages_; }
  [[nodiscard]] size_t v_n_pages() const noexcept { return v_n_pages_; }
  [[nodiscard]] size_t reserved_bytes() const noexcept { return total_half_bytes_ + v_total_half_bytes_; }
  [[nodiscard]] size_t resident_bytes() const noexcept { return resident_bytes_; }

 private:
  ZeRuntime* rt_ = nullptr;
  uint64_t k_va_ = 0u;
  uint64_t v_va_ = 0u;
  size_t n_layers_ = 0u;
  size_t layer_stride_ = 0u;
  size_t v_layer_stride_ = 0u;
  size_t page_bytes_ = 0u;
  size_t v_page_bytes_ = 0u;
  size_t n_pages_ = 0u;
  size_t v_n_pages_ = 0u;
  size_t total_half_bytes_ = 0u;
  size_t v_total_half_bytes_ = 0u;
  size_t resident_bytes_ = 0u;
  std::vector<ze_physical_mem_handle_t> k_handles_{};
  std::vector<ze_physical_mem_handle_t> v_handles_{};
  std::vector<uint8_t> k_page_backed_{};
  std::vector<uint8_t> v_page_backed_{};
};

}  // namespace kps::keel::catalyst_ze
