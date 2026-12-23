// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Direct CUDA Driver API Runtime (`libcuda.so.1` via dlopen).
//
// Zero libcudart, zero libcublas, zero third-party SDK linkage: loads offline-compiled
// .cubin modules via cuModuleLoadData, parses ELF64 .symtab kernel names for exact
// Itanium C++ ABI resolution, allocates discrete GDDR6X VRAM via cuMemAlloc, and
// replays pre-baked decode/DSpark sequences through native CUDA Graphs (cuGraphLaunch).

#pragma once

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace kps::keel::catalyst_cuda {

// Minimal CUDA Driver API ABI types (stable NVIDIA Driver API since CUDA 4.0).
using CUresult = int;
using CUdevice = int;
using CUdeviceptr = uint64_t;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUevent = void*;
using CUgraph = void*;
using CUgraphExec = void*;
using CUmemGenericAllocationHandle = unsigned long long;

struct CUmemLocation {
  int type;
  int id;
};

struct CUmemAllocationProp {
  int type;
  int requestedHandleTypes;
  CUmemLocation location;
  void* win32HandleMetaData;
  struct {
    unsigned char compressionType;
    unsigned char gpuDirectRDMACapable;
    unsigned short usage;
    unsigned char reserved[4];
  } allocFlags;
};

struct CUmemAccessDesc {
  CUmemLocation location;
  int flags;
};

inline constexpr int kCuMemAllocationTypePinned = 1;
inline constexpr int kCuMemLocationTypeDevice = 1;
inline constexpr int kCuMemAccessFlagsProtReadWrite = 3;
inline constexpr int kCuMemAllocGranularityMinimum = 0;

inline constexpr CUresult kCudaSuccess = 0;
inline constexpr unsigned int kCuStreamNonBlocking = 1u;
inline constexpr unsigned int kCuMemHostAllocPortable = 0x01u;
inline constexpr unsigned int kCuEventDisableTiming = 0x02u;
inline constexpr int kCuStreamCaptureModeGlobal = 0;
inline constexpr int kCuDevAttrWarpSize = 10;
inline constexpr int kCuDevAttrMultiprocessorCount = 16;
inline constexpr int kCuDevAttrIntegrated = 18;
inline constexpr int kCuDevAttrComputeCapabilityMajor = 75;
inline constexpr int kCuDevAttrComputeCapabilityMinor = 76;
inline constexpr int kCuDevAttrMaxSharedMemPerBlockOptin = 97;
inline constexpr int kCuFuncAttrMaxDynamicSharedSizeBytes = 8;

static constexpr int kCuLaunchAttrProgrammaticStreamSerialization = 6;

union CUlaunchAttributeValue {
  char pad[64];
  int programmaticStreamSerializationAllowed;
};

struct CUlaunchAttribute {
  int id;
  char pad[8 - sizeof(int)];
  CUlaunchAttributeValue value;
};

struct CUlaunchConfig {
  unsigned int gridDimX;
  unsigned int gridDimY;
  unsigned int gridDimZ;
  unsigned int blockDimX;
  unsigned int blockDimY;
  unsigned int blockDimZ;
  unsigned int sharedMemBytes;
  CUstream hStream;
  CUlaunchAttribute* attrs;
  unsigned int numAttrs;
};

struct CudaKernelInfo {
  std::string name;
  std::string symbol;
  CUfunction func = nullptr;
  uint32_t dynamic_smem_bytes = 0;
  bool pdl_wait_ready = false;
};

struct CudaModule {
  CUmodule handle = nullptr;
  std::vector<CudaKernelInfo> kernels;

  [[nodiscard]] bool valid() const noexcept { return handle != nullptr; }
};

struct CudaDeviceBuffer {
  CUdeviceptr dptr = 0;
  size_t size = 0;

  [[nodiscard]] bool valid() const noexcept { return dptr != 0 && size > 0; }
  [[nodiscard]] void* dev_void_ptr() const noexcept {
    return reinterpret_cast<void*>(static_cast<uintptr_t>(dptr));
  }
};

struct CudaHostBuffer {
  void* ptr = nullptr;
  size_t size = 0;

  [[nodiscard]] bool valid() const noexcept { return ptr != nullptr && size > 0; }
  [[nodiscard]] uint8_t* bytes() const noexcept { return static_cast<uint8_t*>(ptr); }
};

struct CudaDispatch {
  const CudaKernelInfo* kernel = nullptr;
  uint32_t gx = 1, gy = 1, gz = 1;
  uint16_t bx = 1, by = 1, bz = 1;
  uint32_t arg_data_offset = 0;
  uint32_t arg_count = 0;
  uint32_t arg_offsets_begin = 0;
};

struct PrebakedCudaSequence {
  CUgraph graph = nullptr;
  CUgraphExec exec = nullptr;
  std::vector<CudaDispatch> dispatches;
  std::vector<uint8_t> arg_blob;
  std::vector<uint32_t> arg_offsets;

  [[nodiscard]] bool valid() const noexcept { return exec != nullptr; }
};

namespace detail {

// Parse ELF64 .symtab / .strtab from an in-memory .cubin image to discover all
// global STT_FUNC kernel entry symbols (zero libelf dependency).
[[nodiscard]] inline bool parse_cubin_kernel_symbols(
    const std::vector<uint8_t>& bytes,
    std::vector<std::string>& out_symbols,
    std::string& err) {
  out_symbols.clear();
  if (bytes.size() < 64u ||
      bytes[0] != 0x7fu || bytes[1] != 'E' || bytes[2] != 'L' || bytes[3] != 'F' ||
      bytes[4] != 2u) {
    err = "Catalyst-CUDA: input is not a valid ELF64 .cubin";
    return false;
  }
  auto rd16 = [&](size_t off) -> uint16_t {
    uint16_t v = 0;
    std::memcpy(&v, bytes.data() + off, 2u);
    return v;
  };
  auto rd32 = [&](size_t off) -> uint32_t {
    uint32_t v = 0;
    std::memcpy(&v, bytes.data() + off, 4u);
    return v;
  };
  auto rd64 = [&](size_t off) -> uint64_t {
    uint64_t v = 0;
    std::memcpy(&v, bytes.data() + off, 8u);
    return v;
  };

  const uint64_t shoff = rd64(40u);
  const uint16_t shentsize = rd16(58u);
  const uint16_t shnum = rd16(60u);
  if (shoff == 0u || shentsize < 64u ||
      shoff + static_cast<uint64_t>(shentsize) * static_cast<uint64_t>(shnum) > bytes.size()) {
    err = "Catalyst-CUDA: malformed ELF64 section header table in .cubin";
    return false;
  }

  for (uint16_t si = 0; si < shnum; ++si) {
    const size_t sh = static_cast<size_t>(shoff + static_cast<uint64_t>(si) * shentsize);
    const uint32_t sh_type = rd32(sh + 4u);
    if (sh_type != 2u /* SHT_SYMTAB */) continue;
    const uint64_t sym_off = rd64(sh + 24u);
    const uint64_t sym_size = rd64(sh + 32u);
    const uint32_t str_idx = rd32(sh + 40u);
    const uint64_t sym_entsize = rd64(sh + 56u);
    if (str_idx >= shnum || sym_entsize < 24u || sym_off + sym_size > bytes.size()) continue;

    const size_t str_sh = static_cast<size_t>(shoff + static_cast<uint64_t>(str_idx) * shentsize);
    const uint64_t str_off = rd64(str_sh + 24u);
    const uint64_t str_size = rd64(str_sh + 32u);
    if (str_off + str_size > bytes.size()) continue;

    const size_t n_syms = static_cast<size_t>(sym_size / sym_entsize);
    for (size_t i = 0; i < n_syms; ++i) {
      const size_t e = static_cast<size_t>(sym_off + static_cast<uint64_t>(i) * sym_entsize);
      const uint32_t st_name = rd32(e + 0u);
      const uint8_t st_info = bytes[e + 4u];
      const uint16_t st_shndx = rd16(e + 6u);
      const uint8_t bind = st_info >> 4u;
      const uint8_t type = st_info & 0x0fu;
      if (type != 2u /* STT_FUNC */ || (bind != 1u /* STB_GLOBAL */ && bind != 2u /* STB_WEAK */)) {
        continue;
      }
      if (st_shndx == 0u || st_name == 0u || st_name >= str_size) continue;
      const char* s = reinterpret_cast<const char*>(bytes.data() + str_off + st_name);
      const size_t max_len = static_cast<size_t>(str_size - st_name);
      const size_t len = ::strnlen(s, max_len);
      if (len > 0u) out_symbols.emplace_back(s, len);
    }
  }
  return !out_symbols.empty();
}

}  // namespace detail

class CudaRuntime {
  friend class CudaKvRuntime;
 public:
  CudaRuntime() = default;
  ~CudaRuntime() { shutdown(); }

  CudaRuntime(const CudaRuntime&) = delete;
  CudaRuntime& operator=(const CudaRuntime&) = delete;

  [[nodiscard]] bool init(int device_ordinal, std::string& err) {
    if (initialized_) return true;
    dl_ = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!dl_) dl_ = ::dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    if (!dl_) {
      err = "Catalyst-CUDA: failed to dlopen libcuda.so.1";
      return false;
    }

    auto sym = [&](auto& fn, const char* name) -> bool {
      fn = reinterpret_cast<std::decay_t<decltype(fn)>>(::dlsym(dl_, name));
      if (!fn) {
        err = std::string("Catalyst-CUDA: missing symbol ") + name;
        return false;
      }
      return true;
    };

    if (!sym(cuInit_, "cuInit") ||
        !sym(cuDeviceGetCount_, "cuDeviceGetCount") ||
        !sym(cuDeviceGet_, "cuDeviceGet") ||
        !sym(cuDeviceGetName_, "cuDeviceGetName") ||
        !sym(cuDeviceGetAttribute_, "cuDeviceGetAttribute") ||
        !sym(cuCtxCreate_, "cuCtxCreate_v2") ||
        !sym(cuCtxDestroy_, "cuCtxDestroy_v2") ||
        !sym(cuCtxSetCurrent_, "cuCtxSetCurrent") ||
        !sym(cuMemGetInfo_, "cuMemGetInfo_v2") ||
        !sym(cuMemAlloc_, "cuMemAlloc_v2") ||
        !sym(cuMemFree_, "cuMemFree_v2") ||
        !sym(cuMemHostAlloc_, "cuMemHostAlloc") ||
        !sym(cuMemFreeHost_, "cuMemFreeHost") ||
        !sym(cuMemcpyHtoDAsync_, "cuMemcpyHtoDAsync_v2") ||
        !sym(cuMemcpyDtoHAsync_, "cuMemcpyDtoHAsync_v2") ||
        !sym(cuMemcpyDtoDAsync_, "cuMemcpyDtoDAsync_v2") ||
        !sym(cuMemsetD8Async_, "cuMemsetD8Async") ||
        !sym(cuStreamCreate_, "cuStreamCreate") ||
        !sym(cuStreamDestroy_, "cuStreamDestroy_v2") ||
        !sym(cuStreamSynchronize_, "cuStreamSynchronize") ||
        !sym(cuEventCreate_, "cuEventCreate") ||
        !sym(cuEventDestroy_, "cuEventDestroy_v2") ||
        !sym(cuEventRecord_, "cuEventRecord") ||
        !sym(cuStreamWaitEvent_, "cuStreamWaitEvent") ||
        !sym(cuModuleLoadData_, "cuModuleLoadData") ||
        !sym(cuModuleUnload_, "cuModuleUnload") ||
        !sym(cuModuleGetFunction_, "cuModuleGetFunction") ||
        !sym(cuFuncSetAttribute_, "cuFuncSetAttribute") ||
        !sym(cuLaunchKernel_, "cuLaunchKernel") ||
        !sym(cuStreamBeginCapture_, "cuStreamBeginCapture_v2") ||
        !sym(cuStreamEndCapture_, "cuStreamEndCapture") ||
        !sym(cuGraphInstantiate_, "cuGraphInstantiateWithFlags") ||
        !sym(cuGraphLaunch_, "cuGraphLaunch") ||
        !sym(cuGraphExecDestroy_, "cuGraphExecDestroy") ||
        !sym(cuGraphDestroy_, "cuGraphDestroy")) {
      shutdown();
      return false;
    }

    // Optional CUDA Virtual Memory Management (VMM) symbols for elastic demand-backed KV bands.
    auto opt_sym = [&](auto& fn, const char* name) {
      fn = reinterpret_cast<std::decay_t<decltype(fn)>>(::dlsym(dl_, name));
    };
    opt_sym(cuLaunchKernelEx_, "cuLaunchKernelEx");
    opt_sym(cuMemGetAllocationGranularity_, "cuMemGetAllocationGranularity");
    opt_sym(cuMemAddressReserve_, "cuMemAddressReserve");
    opt_sym(cuMemAddressFree_, "cuMemAddressFree");
    opt_sym(cuMemCreate_, "cuMemCreate");
    opt_sym(cuMemRelease_, "cuMemRelease");
    opt_sym(cuMemMap_, "cuMemMap");
    opt_sym(cuMemUnmap_, "cuMemUnmap");
    opt_sym(cuMemSetAccess_, "cuMemSetAccess");

    if (const CUresult rc = cuInit_(0u); rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuInit failed rc=" + std::to_string(rc);
      shutdown();
      return false;
    }
    int count = 0;
    if (const CUresult rc = cuDeviceGetCount_(&count); rc != kCudaSuccess || count <= 0) {
      err = "Catalyst-CUDA: no CUDA devices found";
      shutdown();
      return false;
    }
    if (device_ordinal < 0 || device_ordinal >= count) device_ordinal = 0;
    if (const CUresult rc = cuDeviceGet_(&dev_, device_ordinal); rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuDeviceGet failed rc=" + std::to_string(rc);
      shutdown();
      return false;
    }
    device_ordinal_ = device_ordinal;
    char name_buf[128]{};
    (void)cuDeviceGetName_(name_buf, sizeof(name_buf), dev_);
    device_name_ = name_buf;
    (void)cuDeviceGetAttribute_(&sm_count_, kCuDevAttrMultiprocessorCount, dev_);
    (void)cuDeviceGetAttribute_(&warp_size_, kCuDevAttrWarpSize, dev_);
    (void)cuDeviceGetAttribute_(&integrated_, kCuDevAttrIntegrated, dev_);
    (void)cuDeviceGetAttribute_(&cc_major_, kCuDevAttrComputeCapabilityMajor, dev_);
    (void)cuDeviceGetAttribute_(&cc_minor_, kCuDevAttrComputeCapabilityMinor, dev_);
    (void)cuDeviceGetAttribute_(&max_optin_smem_, kCuDevAttrMaxSharedMemPerBlockOptin, dev_);

    if (const CUresult rc = cuCtxCreate_(&ctx_, 0u, dev_); rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuCtxCreate_v2 failed rc=" + std::to_string(rc);
      shutdown();
      return false;
    }
    if (const CUresult rc = cuStreamCreate_(&stream_, kCuStreamNonBlocking); rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuStreamCreate failed rc=" + std::to_string(rc);
      shutdown();
      return false;
    }
    size_t free_b = 0, total_b = 0;
    if (cuMemGetInfo_(&free_b, &total_b) == kCudaSuccess) {
      total_vram_bytes_ = total_b;
      free_vram_bytes_ = free_b;
    }
    if (cuMemGetAllocationGranularity_ && cuMemAddressReserve_ && cuMemAddressFree_ &&
        cuMemCreate_ && cuMemRelease_ && cuMemMap_ && cuMemUnmap_ && cuMemSetAccess_) {
      CUmemAllocationProp prop{};
      prop.type = kCuMemAllocationTypePinned;
      prop.location.type = kCuMemLocationTypeDevice;
      prop.location.id = dev_;
      size_t gran = 0;
      if (cuMemGetAllocationGranularity_(&gran, &prop, kCuMemAllocGranularityMinimum) == kCudaSuccess &&
          gran > 0u) {
        vmm_granularity_ = gran;
        vmm_available_ = true;
      }
    }
    pdl_disabled_ = (std::getenv("ANNUL_DISABLE_PDL") != nullptr &&
                     std::string(std::getenv("ANNUL_DISABLE_PDL")) == "1");
    initialized_ = true;
    return true;
  }

  void shutdown() noexcept {
    if (stream_ && cuStreamDestroy_) {
      (void)cuStreamDestroy_(stream_);
      stream_ = nullptr;
    }
    if (ctx_ && cuCtxDestroy_) {
      (void)cuCtxDestroy_(ctx_);
      ctx_ = nullptr;
    }
    if (dl_) {
      ::dlclose(dl_);
      dl_ = nullptr;
    }
    initialized_ = false;
  }

  [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
  [[nodiscard]] const std::string& device_name() const noexcept { return device_name_; }
  [[nodiscard]] std::string arch_name() const {
    return "sm_" + std::to_string(cc_major_) + std::to_string(cc_minor_);
  }
  [[nodiscard]] int sm_count() const noexcept { return sm_count_; }
  [[nodiscard]] int cc_major() const noexcept { return cc_major_; }
  [[nodiscard]] int cc_minor() const noexcept { return cc_minor_; }
  [[nodiscard]] int warp_size() const noexcept { return warp_size_; }
  [[nodiscard]] bool is_unified_memory() const noexcept { return integrated_ != 0; }
  [[nodiscard]] size_t total_vram_bytes() const noexcept { return total_vram_bytes_; }
  [[nodiscard]] size_t free_vram_bytes() const noexcept { return free_vram_bytes_; }
  [[nodiscard]] size_t query_free_vram_bytes() const noexcept {
    size_t free_b = 0, total_b = 0;
    if (cuMemGetInfo_ != nullptr && cuMemGetInfo_(&free_b, &total_b) == kCudaSuccess) {
      return free_b;
    }
    return free_vram_bytes_;
  }
  [[nodiscard]] CUstream stream() const noexcept { return stream_; }
  [[nodiscard]] CUdevice device_handle() const noexcept { return dev_; }
  [[nodiscard]] int device_ordinal() const noexcept { return device_ordinal_; }
  [[nodiscard]] bool vmm_available() const noexcept { return vmm_available_; }
  [[nodiscard]] size_t vmm_granularity() const noexcept { return vmm_granularity_; }

  [[nodiscard]] bool vmm_reserve(size_t bytes, size_t align, CUdeviceptr& out_va, std::string& err) {
    out_va = 0;
    if (!ensure_context() || !vmm_available_) {
      err = "Catalyst-CUDA: VMM not available";
      return false;
    }
    const CUresult rc = cuMemAddressReserve_(&out_va, bytes, align, 0u, 0ull);
    if (rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuMemAddressReserve failed rc=" + std::to_string(rc);
      return false;
    }
    return true;
  }

  void vmm_free_va(CUdeviceptr va, size_t bytes) noexcept {
    if (va == 0 || bytes == 0 || !cuMemAddressFree_) return;
    (void)ensure_context();
    (void)cuMemAddressFree_(va, bytes);
  }

  [[nodiscard]] bool vmm_map_chunk(
      CUdeviceptr va, size_t bytes, CUmemGenericAllocationHandle& out_handle, std::string& err) {
    out_handle = 0;
    if (!ensure_context() || !vmm_available_) {
      err = "Catalyst-CUDA: VMM not available";
      return false;
    }
    CUmemAllocationProp prop{};
    prop.type = kCuMemAllocationTypePinned;
    prop.location.type = kCuMemLocationTypeDevice;
    prop.location.id = dev_;
    if (const CUresult rc = cuMemCreate_(&out_handle, bytes, &prop, 0ull); rc != kCudaSuccess) {
      err = "Catalyst-CUDA OOM: cuMemCreate failed rc=" + std::to_string(rc);
      return false;
    }
    if (const CUresult rc = cuMemMap_(va, bytes, 0u, out_handle, 0ull); rc != kCudaSuccess) {
      (void)cuMemRelease_(out_handle);
      out_handle = 0;
      err = "Catalyst-CUDA: cuMemMap failed rc=" + std::to_string(rc);
      return false;
    }
    CUmemAccessDesc desc{};
    desc.location.type = kCuMemLocationTypeDevice;
    desc.location.id = dev_;
    desc.flags = kCuMemAccessFlagsProtReadWrite;
    if (const CUresult rc = cuMemSetAccess_(va, bytes, &desc, 1u); rc != kCudaSuccess) {
      (void)cuMemUnmap_(va, bytes);
      (void)cuMemRelease_(out_handle);
      out_handle = 0;
      err = "Catalyst-CUDA: cuMemSetAccess failed rc=" + std::to_string(rc);
      return false;
    }
    return true;
  }

  void vmm_unmap_chunk(CUdeviceptr va, size_t bytes, CUmemGenericAllocationHandle handle) noexcept {
    if (!cuMemUnmap_ || !cuMemRelease_) return;
    (void)ensure_context();
    if (va != 0 && bytes > 0) (void)cuMemUnmap_(va, bytes);
    if (handle != 0) (void)cuMemRelease_(handle);
  }

  bool ensure_context() const noexcept {
    return initialized_ && cuCtxSetCurrent_(ctx_) == kCudaSuccess;
  }

  [[nodiscard]] bool load_cubin_file(
      const std::string& path, CudaModule& out, std::string& err) {
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
      err = "Catalyst-CUDA: failed to open cubin: " + path;
      return false;
    }
    const auto sz = ifs.tellg();
    if (sz <= 0) {
      err = "Catalyst-CUDA: empty cubin: " + path;
      return false;
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    ifs.seekg(0);
    if (!ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) {
      err = "Catalyst-CUDA: failed to read cubin: " + path;
      return false;
    }

    std::vector<std::string> syms;
    if (!detail::parse_cubin_kernel_symbols(bytes, syms, err)) {
      return false;
    }
    CUmodule mod = nullptr;
    if (const CUresult rc = cuModuleLoadData_(&mod, bytes.data()); rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuModuleLoadData failed rc=" + std::to_string(rc);
      return false;
    }
    out = {};
    out.handle = mod;
    out.kernels.reserve(syms.size());
    for (const auto& s : syms) {
      CUfunction fn = nullptr;
      if (cuModuleGetFunction_(&fn, mod, s.c_str()) == kCudaSuccess && fn != nullptr) {
        CudaKernelInfo info{};
        info.name = s;
        info.symbol = s;
        info.func = fn;
        // Opt-in extended dynamic shared memory if needed by FlashAttn / large-tile kernels.
        if (s.find("gqa3_q32_k64") != std::string::npos && max_optin_smem_ >= 65536) {
          (void)cuFuncSetAttribute_(fn, kCuFuncAttrMaxDynamicSharedSizeBytes, 65536);
          info.dynamic_smem_bytes = 65536u;
        } else if (s.find("had128s4_mlp_gu_swiglu_iu4_m128") != std::string::npos) {
          if (max_optin_smem_ >= 100864) {
            (void)cuFuncSetAttribute_(fn, kCuFuncAttrMaxDynamicSharedSizeBytes, 100864);
            info.dynamic_smem_bytes = 100864u;
          } else {
            continue;  // Skip exposing m128 fused MLP on GPUs with <98.5 KiB opt-in SMEM.
          }
        }
        // Only enable Blackwell/Hopper PDL (programmatic stream serialization) on kernels
        // that explicitly execute griddepcontrol.wait before reading producer-written memory.
        if (s == "k_muse_had128s4_wmma128x128_iu4" ||
            s == "k_muse_had128s4_wmma128x128_iu4_m128" ||
            s == "k_muse_had128s4_mlp_gu_swiglu_iu4" ||
            s == "k_muse_had128s4_mlp_gu_swiglu_iu4_m128") {
          info.pdl_wait_ready = true;
        }
        out.kernels.push_back(std::move(info));
      }
    }
    if (out.kernels.empty()) {
      cuModuleUnload_(mod);
      out = {};
      err = "Catalyst-CUDA: no resolvable kernels in cubin: " + path;
      return false;
    }
    return true;
  }

  void unload_module(CudaModule& mod) noexcept {
    if (mod.handle && cuModuleUnload_) {
      (void)ensure_context();
      (void)cuModuleUnload_(mod.handle);
    }
    mod = {};
  }

  [[nodiscard]] bool alloc_device(size_t bytes, CudaDeviceBuffer& out, std::string& err) {
    out = {};
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    const size_t alloc_sz = std::max<size_t>(bytes, 256u);
    CUdeviceptr p = 0;
    if (const CUresult rc = cuMemAlloc_(&p, alloc_sz); rc != kCudaSuccess) {
      size_t f = 0, t = 0;
      (void)cuMemGetInfo_(&f, &t);
      err = "Catalyst-CUDA: cuMemAlloc(" + std::to_string(alloc_sz) +
            " B) failed rc=" + std::to_string(rc) + " (free=" +
            std::to_string(f / (1024ull * 1024ull)) + " MiB)";
      return false;
    }
    out.dptr = p;
    out.size = alloc_sz;
    return true;
  }

  void free_device(CudaDeviceBuffer& buf) noexcept {
    if (buf.dptr && cuMemFree_) {
      (void)ensure_context();
      (void)cuMemFree_(buf.dptr);
    }
    buf = {};
  }

  [[nodiscard]] bool alloc_host_pinned(
      size_t bytes,
      CudaHostBuffer& out,
      std::string& err,
      unsigned int flags = kCuMemHostAllocPortable) {
    out = {};
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    const size_t alloc_sz = std::max<size_t>(bytes, 256u);
    void* p = nullptr;
    if (const CUresult rc = cuMemHostAlloc_(&p, alloc_sz, flags); rc != kCudaSuccess || !p) {
      err = "Catalyst-CUDA: cuMemHostAlloc(" + std::to_string(alloc_sz) +
            " B) failed rc=" + std::to_string(rc);
      return false;
    }
    out.ptr = p;
    out.size = alloc_sz;
    return true;
  }

  void free_host_pinned(CudaHostBuffer& buf) noexcept {
    if (buf.ptr && cuMemFreeHost_) {
      (void)ensure_context();
      (void)cuMemFreeHost_(buf.ptr);
    }
    buf = {};
  }

  [[nodiscard]] bool create_stream(
      CUstream& out, std::string& err, unsigned int flags = kCuStreamNonBlocking) {
    out = nullptr;
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    if (const CUresult rc = cuStreamCreate_(&out, flags); rc != kCudaSuccess || !out) {
      out = nullptr;
      err = "Catalyst-CUDA: cuStreamCreate failed rc=" + std::to_string(rc);
      return false;
    }
    return true;
  }

  void destroy_stream(CUstream& s) noexcept {
    if (s && cuStreamDestroy_) {
      (void)ensure_context();
      (void)cuStreamDestroy_(s);
    }
    s = nullptr;
  }

  [[nodiscard]] bool synchronize_stream(CUstream s, std::string& err) {
    if (!s) return true;
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    if (const CUresult rc = cuStreamSynchronize_(s); rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuStreamSynchronize failed rc=" + std::to_string(rc);
      return false;
    }
    return true;
  }

  [[nodiscard]] bool create_event(
      CUevent& out, std::string& err, unsigned int flags = kCuEventDisableTiming) {
    out = nullptr;
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    if (const CUresult rc = cuEventCreate_(&out, flags); rc != kCudaSuccess || !out) {
      out = nullptr;
      err = "Catalyst-CUDA: cuEventCreate failed rc=" + std::to_string(rc);
      return false;
    }
    return true;
  }

  void destroy_event(CUevent& ev) noexcept {
    if (ev && cuEventDestroy_) {
      (void)ensure_context();
      (void)cuEventDestroy_(ev);
    }
    ev = nullptr;
  }

  [[nodiscard]] bool record_event(CUevent ev, CUstream s, std::string& err) {
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    if (const CUresult rc = cuEventRecord_(ev, s); rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuEventRecord failed rc=" + std::to_string(rc);
      return false;
    }
    return true;
  }

  [[nodiscard]] bool stream_wait_event(CUstream s, CUevent ev, std::string& err) {
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    if (const CUresult rc = cuStreamWaitEvent_(s, ev, 0u); rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuStreamWaitEvent failed rc=" + std::to_string(rc);
      return false;
    }
    return true;
  }

  // Copies to the card, from it and on it, and fills, ride the stream the launches ride, and are done on return: each
  // comes after every launch already sent and before every later one. On the default stream they would be ordered with
  // neither.
  [[nodiscard]] bool copy_h2d(void* dst_dev, const void* src_host, size_t bytes, std::string& err) {
    return bytes == 0u || (copy_h2d_async(dst_dev, src_host, bytes, err) && synchronize(err));
  }

  [[nodiscard]] bool copy_h2d_async(
      void* dst_dev, const void* src_host, size_t bytes, std::string& err) {
    return copy_h2d_async_on(dst_dev, src_host, bytes, stream_, err);
  }

  [[nodiscard]] bool copy_h2d_async_on(
      void* dst_dev, const void* src_host, size_t bytes, CUstream s, std::string& err) {
    if (bytes == 0u) return true;
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    const CUresult rc = cuMemcpyHtoDAsync_(
        static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(dst_dev)), src_host, bytes, s);
    if (rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuMemcpyHtoDAsync failed rc=" + std::to_string(rc);
      return false;
    }
    return true;
  }

  [[nodiscard]] bool copy_d2h(void* dst_host, const void* src_dev, size_t bytes, std::string& err) {
    if (bytes == 0u) return true;
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    const CUresult rc = cuMemcpyDtoHAsync_(
        dst_host, static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(src_dev)), bytes, stream_);
    if (rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuMemcpyDtoHAsync failed rc=" + std::to_string(rc);
      return false;
    }
    return synchronize(err);
  }

  [[nodiscard]] bool copy_d2d(void* dst_dev, const void* src_dev, size_t bytes, std::string& err) {
    if (bytes == 0u) return true;
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    const CUresult rc = cuMemcpyDtoDAsync_(
        static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(dst_dev)),
        static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(src_dev)),
        bytes, stream_);
    if (rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuMemcpyDtoDAsync failed rc=" + std::to_string(rc);
      return false;
    }
    return synchronize(err);
  }

  [[nodiscard]] bool memset_d8(void* dst_dev, uint8_t val, size_t bytes, std::string& err) {
    if (bytes == 0u) return true;
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    const CUresult rc = cuMemsetD8Async_(
        static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(dst_dev)), val, bytes, stream_);
    if (rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuMemsetD8Async failed rc=" + std::to_string(rc);
      return false;
    }
    return synchronize(err);
  }

  [[nodiscard]] bool synchronize(std::string& err) {
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    const CUresult rc = cuStreamSynchronize_(stream_);
    if (rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuStreamSynchronize failed rc=" + std::to_string(rc);
      return false;
    }
    return true;
  }

  [[nodiscard]] bool launch_raw(
      const CudaKernelInfo& k,
      uint32_t gx,
      uint32_t gy,
      uint32_t gz,
      uint16_t bx,
      uint16_t by,
      uint16_t bz,
      void** arg_ptrs,
      std::string& err) {
    CUresult rc = kCudaSuccess;
    if (k.pdl_wait_ready && cc_major_ >= 9 && cuLaunchKernelEx_ != nullptr && !pdl_disabled_) {
      CUlaunchAttribute attr{};
      attr.id = kCuLaunchAttrProgrammaticStreamSerialization;
      attr.value.programmaticStreamSerializationAllowed = 1;
      CUlaunchConfig cfg{};
      cfg.gridDimX = gx; cfg.gridDimY = gy; cfg.gridDimZ = gz;
      cfg.blockDimX = bx; cfg.blockDimY = by; cfg.blockDimZ = bz;
      cfg.sharedMemBytes = k.dynamic_smem_bytes;
      cfg.hStream = stream_;
      cfg.attrs = &attr;
      cfg.numAttrs = 1u;
      rc = cuLaunchKernelEx_(&cfg, k.func, arg_ptrs, nullptr);
    } else {
      rc = cuLaunchKernel_(
          k.func, gx, gy, gz, bx, by, bz, k.dynamic_smem_bytes, stream_, arg_ptrs, nullptr);
    }
    if (rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuLaunchKernel(" + k.name + ") failed rc=" + std::to_string(rc);
      return false;
    }
    return true;
  }

  [[nodiscard]] bool capture_sequence(PrebakedCudaSequence& seq, std::string& err) {
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    destroy_sequence(seq);
    if (seq.dispatches.empty()) return true;
    if (const CUresult rc = cuStreamBeginCapture_(stream_, kCuStreamCaptureModeGlobal);
        rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuStreamBeginCapture failed rc=" + std::to_string(rc);
      return false;
    }
    std::vector<void*> ptrs;
    for (const auto& d : seq.dispatches) {
      ptrs.resize(d.arg_count);
      for (uint32_t i = 0; i < d.arg_count; ++i) {
        ptrs[i] = seq.arg_blob.data() + seq.arg_offsets[d.arg_offsets_begin + i];
      }
      if (!launch_raw(*d.kernel, d.gx, d.gy, d.gz, d.bx, d.by, d.bz, ptrs.data(), err)) {
        CUgraph dummy = nullptr;
        (void)cuStreamEndCapture_(stream_, &dummy);
        if (dummy) (void)cuGraphDestroy_(dummy);
        return false;
      }
    }
    CUgraph g = nullptr;
    if (const CUresult rc = cuStreamEndCapture_(stream_, &g); rc != kCudaSuccess || !g) {
      err = "Catalyst-CUDA: cuStreamEndCapture failed rc=" + std::to_string(rc);
      return false;
    }
    CUgraphExec ex = nullptr;
    if (const CUresult rc = cuGraphInstantiate_(&ex, g, 0ull); rc != kCudaSuccess || !ex) {
      (void)cuGraphDestroy_(g);
      err = "Catalyst-CUDA: cuGraphInstantiateWithFlags failed rc=" + std::to_string(rc);
      return false;
    }
    seq.graph = g;
    seq.exec = ex;
    return true;
  }

  [[nodiscard]] bool replay_sequence(
      const PrebakedCudaSequence& seq, bool wait_completion, std::string& err) {
    if (!seq.valid()) return true;
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    if (const CUresult rc = cuGraphLaunch_(seq.exec, stream_); rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuGraphLaunch failed rc=" + std::to_string(rc);
      return false;
    }
    return wait_completion ? synchronize(err) : true;
  }

  void destroy_sequence(PrebakedCudaSequence& seq) noexcept {
    if (seq.exec && cuGraphExecDestroy_) {
      (void)ensure_context();
      (void)cuGraphExecDestroy_(seq.exec);
    }
    if (seq.graph && cuGraphDestroy_) {
      (void)ensure_context();
      (void)cuGraphDestroy_(seq.graph);
    }
    seq.exec = nullptr;
    seq.graph = nullptr;
  }

 private:
  void* dl_ = nullptr;
  CUdevice dev_ = 0;
  CUcontext ctx_ = nullptr;
  CUstream stream_ = nullptr;
  std::string device_name_;
  int sm_count_ = 0;
  int warp_size_ = 32;
  int integrated_ = 0;
  int cc_major_ = 0;
  int cc_minor_ = 0;
  int max_optin_smem_ = 0;
  size_t total_vram_bytes_ = 0;
  size_t free_vram_bytes_ = 0;
  int device_ordinal_ = 0;
  size_t vmm_granularity_ = 0;
  bool vmm_available_ = false;
  bool initialized_ = false;
  bool pdl_disabled_ = false;

  CUresult (*cuInit_)(unsigned int) = nullptr;
  CUresult (*cuDeviceGetCount_)(int*) = nullptr;
  CUresult (*cuDeviceGet_)(CUdevice*, int) = nullptr;
  CUresult (*cuDeviceGetName_)(char*, int, CUdevice) = nullptr;
  CUresult (*cuDeviceGetAttribute_)(int*, int, CUdevice) = nullptr;
  CUresult (*cuCtxCreate_)(CUcontext*, unsigned int, CUdevice) = nullptr;
  CUresult (*cuCtxDestroy_)(CUcontext) = nullptr;
  CUresult (*cuCtxSetCurrent_)(CUcontext) = nullptr;
  CUresult (*cuMemGetInfo_)(size_t*, size_t*) = nullptr;
  CUresult (*cuMemAlloc_)(CUdeviceptr*, size_t) = nullptr;
  CUresult (*cuMemFree_)(CUdeviceptr) = nullptr;
  CUresult (*cuMemHostAlloc_)(void**, size_t, unsigned int) = nullptr;
  CUresult (*cuMemFreeHost_)(void*) = nullptr;
  CUresult (*cuMemcpyHtoDAsync_)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
  CUresult (*cuMemcpyDtoHAsync_)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
  CUresult (*cuMemcpyDtoDAsync_)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;
  CUresult (*cuMemsetD8Async_)(CUdeviceptr, unsigned char, size_t, CUstream) = nullptr;
  CUresult (*cuStreamCreate_)(CUstream*, unsigned int) = nullptr;
  CUresult (*cuStreamDestroy_)(CUstream) = nullptr;
  CUresult (*cuStreamSynchronize_)(CUstream) = nullptr;
  CUresult (*cuEventCreate_)(CUevent*, unsigned int) = nullptr;
  CUresult (*cuEventDestroy_)(CUevent) = nullptr;
  CUresult (*cuEventRecord_)(CUevent, CUstream) = nullptr;
  CUresult (*cuStreamWaitEvent_)(CUstream, CUevent, unsigned int) = nullptr;
  CUresult (*cuModuleLoadData_)(CUmodule*, const void*) = nullptr;
  CUresult (*cuModuleUnload_)(CUmodule) = nullptr;
  CUresult (*cuModuleGetFunction_)(CUfunction*, CUmodule, const char*) = nullptr;
  CUresult (*cuFuncSetAttribute_)(CUfunction, int, int) = nullptr;
  CUresult (*cuLaunchKernel_)(
      CUfunction, unsigned int, unsigned int, unsigned int,
      unsigned int, unsigned int, unsigned int,
      unsigned int, CUstream, void**, void**) = nullptr;
  CUresult (*cuLaunchKernelEx_)(
      const CUlaunchConfig*, CUfunction, void**, void**) = nullptr;
  CUresult (*cuStreamBeginCapture_)(CUstream, int) = nullptr;
  CUresult (*cuStreamEndCapture_)(CUstream, CUgraph*) = nullptr;
  CUresult (*cuGraphInstantiate_)(CUgraphExec*, CUgraph, uint64_t) = nullptr;
  CUresult (*cuGraphLaunch_)(CUgraphExec, CUstream) = nullptr;
  CUresult (*cuGraphExecDestroy_)(CUgraphExec) = nullptr;
  CUresult (*cuGraphDestroy_)(CUgraph) = nullptr;
  CUresult (*cuMemGetAllocationGranularity_)(size_t*, const CUmemAllocationProp*, int) = nullptr;
  CUresult (*cuMemAddressReserve_)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
  CUresult (*cuMemAddressFree_)(CUdeviceptr, size_t) = nullptr;
  CUresult (*cuMemCreate_)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long) = nullptr;
  CUresult (*cuMemRelease_)(CUmemGenericAllocationHandle) = nullptr;
  CUresult (*cuMemMap_)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
  CUresult (*cuMemUnmap_)(CUdeviceptr, size_t) = nullptr;
  CUresult (*cuMemSetAccess_)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
};

// Demand-backed elastic KV band pair (K + V across N full-attention layers) built on CUDA VMM.
// Reserves contiguous virtual address space upfront (0 physical VRAM at idle), maps physical
// granularity-aligned pages on demand as sequence length grows, and unmaps/frees them on reset.
class CudaElasticKvBand {
 public:
  CudaElasticKvBand() = default;
  ~CudaElasticKvBand() { shutdown(); }

  CudaElasticKvBand(const CudaElasticKvBand&) = delete;
  CudaElasticKvBand& operator=(const CudaElasticKvBand&) = delete;

  static constexpr size_t align_up(size_t v, size_t a) noexcept {
    return (a == 0) ? v : ((v + a - 1u) & ~(a - 1u));
  }

  [[nodiscard]] bool init(
      CudaRuntime* rt,
      size_t n_layers,
      size_t layer_stride_bytes,
      size_t requested_page_bytes,
      std::string& err) {
    shutdown();
    if (!rt || !rt->vmm_available()) {
      err = "CudaElasticKvBand: CUDA VMM not available";
      return false;
    }
    const size_t gran = rt->vmm_granularity();
    page_bytes_ = align_up(std::max(requested_page_bytes, gran), gran);
    layer_stride_ = align_up(layer_stride_bytes, page_bytes_);
    n_layers_ = n_layers;
    n_pages_ = (layer_stride_ + page_bytes_ - 1u) / page_bytes_;
    total_half_bytes_ = n_layers_ * layer_stride_;
    rt_ = rt;

    if (!rt_->vmm_reserve(total_half_bytes_, gran, k_va_, err)) return false;
    if (!rt_->vmm_reserve(total_half_bytes_, gran, v_va_, err)) {
      rt_->vmm_free_va(k_va_, total_half_bytes_);
      k_va_ = 0;
      return false;
    }
    k_handles_.assign(n_pages_ * n_layers_, 0ull);
    v_handles_.assign(n_pages_ * n_layers_, 0ull);
    page_backed_.assign(n_pages_, 0u);
    resident_bytes_ = 0;
    return true;
  }

  [[nodiscard]] bool ensure_page(size_t page_idx, std::string& err) {
    if (page_idx >= n_pages_) {
      err = "CudaElasticKvBand: page_idx out of range";
      return false;
    }
    if (page_backed_[page_idx]) return true;
    for (size_t l = 0; l < n_layers_; ++l) {
      const size_t off = l * layer_stride_ + page_idx * page_bytes_;
      const size_t slot = page_idx * n_layers_ + l;
      if (!rt_->vmm_map_chunk(k_va_ + off, page_bytes_, k_handles_[slot], err) ||
          !rt_->vmm_map_chunk(v_va_ + off, page_bytes_, v_handles_[slot], err)) {
        // Roll back any mapped layers for this page cleanly.
        for (size_t rl = 0; rl <= l; ++rl) {
          const size_t roff = rl * layer_stride_ + page_idx * page_bytes_;
          const size_t rslot = page_idx * n_layers_ + rl;
          if (k_handles_[rslot]) {
            rt_->vmm_unmap_chunk(k_va_ + roff, page_bytes_, k_handles_[rslot]);
            k_handles_[rslot] = 0;
          }
          if (v_handles_[rslot]) {
            rt_->vmm_unmap_chunk(v_va_ + roff, page_bytes_, v_handles_[rslot]);
            v_handles_[rslot] = 0;
          }
        }
        return false;
      }
    }
    page_backed_[page_idx] = 1u;
    resident_bytes_ += 2u * n_layers_ * page_bytes_;
    return true;
  }

  void release(size_t page_idx) noexcept {
    if (!rt_ || page_idx >= n_pages_ || !page_backed_[page_idx]) return;
    for (size_t l = 0; l < n_layers_; ++l) {
      const size_t off = l * layer_stride_ + page_idx * page_bytes_;
      const size_t slot = page_idx * n_layers_ + l;
      if (k_handles_[slot]) {
        rt_->vmm_unmap_chunk(k_va_ + off, page_bytes_, k_handles_[slot]);
        k_handles_[slot] = 0;
      }
      if (v_handles_[slot]) {
        rt_->vmm_unmap_chunk(v_va_ + off, page_bytes_, v_handles_[slot]);
        v_handles_[slot] = 0;
      }
    }
    page_backed_[page_idx] = 0u;
    const size_t dec = 2u * n_layers_ * page_bytes_;
    resident_bytes_ = (resident_bytes_ >= dec) ? (resident_bytes_ - dec) : 0u;
  }

  void shutdown() noexcept {
    if (rt_) {
      for (size_t p = 0; p < n_pages_; ++p) release(p);
      if (k_va_) rt_->vmm_free_va(k_va_, total_half_bytes_);
      if (v_va_) rt_->vmm_free_va(v_va_, total_half_bytes_);
    }
    rt_ = nullptr;
    k_va_ = 0;
    v_va_ = 0;
    n_layers_ = 0;
    layer_stride_ = 0;
    page_bytes_ = 0;
    n_pages_ = 0;
    total_half_bytes_ = 0;
    resident_bytes_ = 0;
    k_handles_.clear();
    v_handles_.clear();
    page_backed_.clear();
  }

  [[nodiscard]] CUdeviceptr k_va() const noexcept { return k_va_; }
  [[nodiscard]] CUdeviceptr v_va() const noexcept { return v_va_; }
  [[nodiscard]] size_t layer_stride() const noexcept { return layer_stride_; }
  [[nodiscard]] size_t page_bytes() const noexcept { return page_bytes_; }
  [[nodiscard]] size_t reserved_bytes() const noexcept { return 2u * total_half_bytes_; }
  [[nodiscard]] size_t resident_bytes() const noexcept { return resident_bytes_; }

 private:
  CudaRuntime* rt_ = nullptr;
  CUdeviceptr k_va_ = 0;
  CUdeviceptr v_va_ = 0;
  size_t n_layers_ = 0;
  size_t layer_stride_ = 0;
  size_t page_bytes_ = 0;
  size_t n_pages_ = 0;
  size_t total_half_bytes_ = 0;
  size_t resident_bytes_ = 0;
  std::vector<CUmemGenericAllocationHandle> k_handles_;
  std::vector<CUmemGenericAllocationHandle> v_handles_;
  std::vector<uint8_t> page_backed_;
};

}  // namespace kps::keel::catalyst_cuda
