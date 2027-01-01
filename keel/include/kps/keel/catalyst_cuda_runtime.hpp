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
#include <array>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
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
inline constexpr unsigned int kCuEventBlockingSync = 0x01u;
inline constexpr unsigned int kCuEventDisableTiming = 0x02u;
inline constexpr int kCuStreamCaptureModeGlobal = 0;
inline constexpr int kCuStreamCaptureModeRelaxed = 2;
inline constexpr int kCuDevAttrWarpSize = 10;
inline constexpr int kCuDevAttrClockRate = 13;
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
  // Low-RAM host guard (<=8 GiB): comma-separated overlay .cubin modules let 4 GiB rigs
  // load fast whole-program ptxas -O3 kernel overlays atop a base .cubin without swap-thrashing
  // a full 368-kernel monolithic rebuild; relax when 64 GiB RAM arrives if single-file preferred.
  std::vector<CUmodule> extra_handles;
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

[[nodiscard]] inline std::string_view trim_ascii_cuda(std::string_view sv) noexcept {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                         sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                         sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1);
  }
  return sv;
}

[[nodiscard]] inline bool parse_cuda_pci_bdf_tuple(std::string_view s, uint32_t out[4]) noexcept {
  s = trim_ascii_cuda(s);
  auto parse_hex = [](std::string_view sv, uint32_t& val) noexcept -> bool {
    if (sv.empty() || sv.size() > 8u) return false;
    uint32_t acc = 0;
    for (char c : sv) {
      uint32_t d = 0;
      if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
      else return false;
      acc = (acc << 4) | d;
    }
    val = acc;
    return true;
  };
  const size_t dot = s.rfind('.');
  if (dot == std::string_view::npos) return false;
  if (!parse_hex(s.substr(dot + 1u), out[3])) return false;
  const std::string_view head = s.substr(0u, dot);
  const size_t c1 = head.rfind(':');
  if (c1 == std::string_view::npos) return false;
  if (!parse_hex(head.substr(c1 + 1u), out[2])) return false;
  const std::string_view head2 = head.substr(0u, c1);
  const size_t c0 = head2.rfind(':');
  if (c0 == std::string_view::npos) {
    out[0] = 0u;
    return parse_hex(head2, out[1]);
  }
  return parse_hex(head2.substr(0u, c0), out[0]) &&
         parse_hex(head2.substr(c0 + 1u), out[1]);
}

[[nodiscard]] inline bool cuda_pci_bdf_matches(std::string_view a, std::string_view b) noexcept {
  uint32_t ta[4]{}, tb[4]{};
  if (parse_cuda_pci_bdf_tuple(a, ta) && parse_cuda_pci_bdf_tuple(b, tb)) {
    return ta[0] == tb[0] && ta[1] == tb[1] && ta[2] == tb[2] && ta[3] == tb[3];
  }
  a = trim_ascii_cuda(a);
  b = trim_ascii_cuda(b);
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(a[i])) !=
        std::tolower(static_cast<unsigned char>(b[i]))) {
      return false;
    }
  }
  return true;
}

struct ParsedCudaDeviceSpec {
  bool is_ordinal = false;
  bool is_pci_bdf = false;
  int ordinal = -1;
  std::string canonical_bdf;
};

[[nodiscard]] inline bool parse_cuda_device_spec(
    std::string_view raw, ParsedCudaDeviceSpec& out, std::string& err) {
  out = {};
  const std::string_view sv = trim_ascii_cuda(raw);
  if (sv.empty()) {
    err = "Catalyst-CUDA: empty device selector";
    return false;
  }
  bool all_digits = true;
  for (char c : sv) {
    if (c < '0' || c > '9') {
      all_digits = false;
      break;
    }
  }
  if (all_digits) {
    int64_t val = 0;
    for (char c : sv) {
      val = val * 10 + (c - '0');
      if (val > 1024) {
        err = "Catalyst-CUDA: device ordinal out of range: " + std::string(sv);
        return false;
      }
    }
    out.is_ordinal = true;
    out.ordinal = static_cast<int>(val);
    return true;
  }
  uint32_t t[4]{};
  if (parse_cuda_pci_bdf_tuple(sv, t)) {
    char buf[32]{};
    std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", t[0], t[1], t[2], t[3]);
    out.is_pci_bdf = true;
    out.canonical_bdf = buf;
    return true;
  }
  err = "Catalyst-CUDA: invalid device selector '" + std::string(sv) +
        "' (expected numeric ordinal like '0' or PCIe BDF like '01:00.0' / '0000:01:00.0')";
  return false;
}

// Pure-CPU testable CUDA device selection across ordinal or PCIe BDF selectors.
// `get_by_bdf(canon_bdf, out_dev)` wraps cuDeviceGetByPCIBusId (may return false if
// unavailable or rejected); `get_dev(ord, out_dev)` wraps cuDeviceGet;
// `get_bdf(dev, out_bdf)` wraps cuDeviceGetPCIBusId.
template <typename GetByBdfFn, typename GetDevFn, typename GetBdfFn>
[[nodiscard]] inline bool select_cuda_device_by_spec(
    int device_count,
    int fallback_ordinal,
    std::string_view device_spec,
    GetByBdfFn&& get_by_bdf,
    GetDevFn&& get_dev,
    GetBdfFn&& get_bdf,
    CUdevice& out_dev,
    int& out_ordinal,
    std::string& out_pci_bdf,
    std::string& err) {
  out_dev = 0;
  out_ordinal = 0;
  out_pci_bdf.clear();
  if (device_count <= 0) {
    err = "Catalyst-CUDA: no CUDA devices found";
    return false;
  }
  if (device_spec.empty()) {
    int ord = fallback_ordinal;
    if (ord < 0 || ord >= device_count) ord = 0;
    if (!get_dev(ord, out_dev)) {
      err = "Catalyst-CUDA: cuDeviceGet(" + std::to_string(ord) + ") failed";
      return false;
    }
    out_ordinal = ord;
  } else {
    ParsedCudaDeviceSpec parsed{};
    if (!parse_cuda_device_spec(device_spec, parsed, err)) return false;
    if (parsed.is_ordinal) {
      if (parsed.ordinal < 0 || parsed.ordinal >= device_count) {
        err = "Catalyst-CUDA: device ordinal " + std::to_string(parsed.ordinal) +
              " out of range [0, " + std::to_string(device_count) + ")";
        return false;
      }
      if (!get_dev(parsed.ordinal, out_dev)) {
        err = "Catalyst-CUDA: cuDeviceGet(" + std::to_string(parsed.ordinal) + ") failed";
        return false;
      }
      out_ordinal = parsed.ordinal;
    } else if (parsed.is_pci_bdf) {
      bool found = false;
      if (get_by_bdf(parsed.canonical_bdf, out_dev)) {
        found = true;
        out_ordinal = -1;
        for (int i = 0; i < device_count; ++i) {
          CUdevice cand = 0;
          if (get_dev(i, cand) && cand == out_dev) {
            out_ordinal = i;
            break;
          }
        }
      } else {
        for (int i = 0; i < device_count; ++i) {
          CUdevice cand = 0;
          std::string cbdf;
          if (get_dev(i, cand) && get_bdf(cand, cbdf) &&
              cuda_pci_bdf_matches(cbdf, parsed.canonical_bdf)) {
            out_dev = cand;
            out_ordinal = i;
            found = true;
            break;
          }
        }
      }
      if (!found) {
        err = "Catalyst-CUDA: PCIe BDF '" + std::string(trim_ascii_cuda(device_spec)) +
              "' (canonical '" + parsed.canonical_bdf + "') not found among " +
              std::to_string(device_count) + " CUDA devices";
        return false;
      }
    }
  }
  std::string raw_bdf;
  if (get_bdf(out_dev, raw_bdf)) {
    uint32_t t[4]{};
    if (parse_cuda_pci_bdf_tuple(raw_bdf, t)) {
      char buf[32]{};
      std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", t[0], t[1], t[2], t[3]);
      out_pci_bdf = buf;
    } else {
      out_pci_bdf = raw_bdf;
    }
  }
  return true;
}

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

struct CubinElfInfo {
  bool is_elf64_cuda = false;
  uint8_t os_abi = 0;
  uint8_t abi_version = 0;
  uint16_t sm_arch = 0;
  int cuinfo_cuda_version = 0;  // cuDriverGetVersion() units: major * 1000 + minor * 10
  int tkinfo_cuda_version = 0;  // cuDriverGetVersion() units: major * 1000 + minor * 10
  std::string tkinfo_version_str;
};

[[nodiscard]] inline std::string format_cuda_version(int driver_ver) {
  if (driver_ver <= 0) return "unknown";
  const int major = driver_ver / 1000;
  const int minor = (driver_ver % 1000) / 10;
  return std::to_string(major) + "." + std::to_string(minor);
}

// Parse ELF64 EM_CUDA header (EI_ABIVERSION) and NVIDIA SHT_NOTE metadata
// (.note.nv.cuinfo n_type=0x3e8 and .note.nv.tkinfo n_type=0x7d0) without libelf.
inline void inspect_cubin_elf(const std::vector<uint8_t>& bytes, CubinElfInfo& out) {
  out = {};
  if (bytes.size() < 64u ||
      bytes[0] != 0x7fu || bytes[1] != 'E' || bytes[2] != 'L' || bytes[3] != 'F' ||
      bytes[4] != 2u /* ELFCLASS64 */ || bytes[5] != 1u /* ELFDATA2LSB */) {
    return;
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

  constexpr uint16_t kEmCuda = 190u;
  if (rd16(18u) != kEmCuda) return;

  out.is_elf64_cuda = true;
  out.os_abi = bytes[7];
  out.abi_version = bytes[8];
  // ELF64 EM_CUDA encodes the target SM architecture (e.g. 0x50=sm_80, 0x56=sm_86, 0x59=sm_89,
  // 0x78=sm_120) in e_flags low byte (EF_CUDA_SM), even when .note.nv.cuinfo is absent.
  const uint32_t e_flags = rd32(48u);
  if (const uint16_t flag_sm = static_cast<uint16_t>(e_flags & 0xFFu); flag_sm >= 50u && flag_sm <= 250u) {
    out.sm_arch = flag_sm;
  }

  const uint64_t shoff = rd64(40u);
  const uint16_t shentsize = rd16(58u);
  const uint16_t shnum = rd16(60u);
  if (shoff == 0u || shentsize < 64u || shnum == 0u ||
      shoff > bytes.size() ||
      static_cast<uint64_t>(shentsize) * static_cast<uint64_t>(shnum) > bytes.size() - shoff) {
    return;
  }

  auto parse_dec_pair = [](std::string_view sv, size_t pos, int& maj, int& min, size_t& end_pos) -> bool {
    size_t p = pos;
    int m0 = 0;
    size_t d0 = 0;
    while (p < sv.size() && sv[p] >= '0' && sv[p] <= '9' && d0 < 4u) {
      m0 = m0 * 10 + (sv[p] - '0');
      ++p;
      ++d0;
    }
    if (d0 == 0u || p >= sv.size() || sv[p] != '.') return false;
    ++p;
    int m1 = 0;
    size_t d1 = 0;
    while (p < sv.size() && sv[p] >= '0' && sv[p] <= '9' && d1 < 4u) {
      m1 = m1 * 10 + (sv[p] - '0');
      ++p;
      ++d1;
    }
    if (d1 == 0u || m0 <= 0 || m0 > 99 || m1 < 0 || m1 > 99) return false;
    maj = m0;
    min = m1;
    end_pos = p;
    return true;
  };

  for (uint16_t si = 0; si < shnum; ++si) {
    const size_t sh = static_cast<size_t>(shoff + static_cast<uint64_t>(si) * shentsize);
    const uint32_t sh_type = rd32(sh + 4u);
    if (sh_type != 7u /* SHT_NOTE */) continue;
    const uint64_t sec_off = rd64(sh + 24u);
    const uint64_t sec_sz = rd64(sh + 32u);
    if (sec_off > bytes.size() || sec_sz > bytes.size() - sec_off) continue;

    size_t cur = static_cast<size_t>(sec_off);
    const size_t sec_end = static_cast<size_t>(sec_off + sec_sz);
    while (sec_end - cur >= 12u) {
      const uint32_t namesz = rd32(cur + 0u);
      const uint32_t descsz = rd32(cur + 4u);
      const uint32_t ntype = rd32(cur + 8u);
      cur += 12u;
      const size_t aligned_name = (static_cast<size_t>(namesz) + 3u) & ~size_t{3u};
      const size_t aligned_desc = (static_cast<size_t>(descsz) + 3u) & ~size_t{3u};
      if (aligned_name < namesz || aligned_desc < descsz ||
          aligned_name > sec_end - cur ||
          aligned_desc > sec_end - cur - aligned_name) {
        break;
      }
      const size_t name_off = cur;
      const size_t desc_off = cur + aligned_name;
      cur = desc_off + aligned_desc;

      std::string_view owner(reinterpret_cast<const char*>(bytes.data() + name_off), namesz);
      while (!owner.empty() && owner.back() == '\0') owner.remove_suffix(1u);
      if (owner != "NVIDIA Corp") continue;

      if (ntype == 0x03e8u /* .note.nv.cuinfo */ && descsz >= 6u) {
        // Payload layout: uint16_t[4] = { version, sm_arch (e.g. 86/121), toolkit_x10 (e.g. 126/130), pad }.
        const uint16_t sm_val = rd16(desc_off + 2u);
        const uint16_t tk_x10 = rd16(desc_off + 4u);
        if (sm_val > 0u) out.sm_arch = sm_val;
        if (tk_x10 >= 10u) {
          const int maj = static_cast<int>(tk_x10 / 10u);
          const int min = static_cast<int>(tk_x10 % 10u);
          out.cuinfo_cuda_version = maj * 1000 + min * 10;
        }
      } else if (ntype == 0x07d0u /* .note.nv.tkinfo */ && descsz > 0u) {
        const std::string_view desc(reinterpret_cast<const char*>(bytes.data() + desc_off), descsz);
        // Look for "V<major>.<minor>[.<patch>]" token (e.g. "V13.0.88") and/or "release <major>.<minor>".
        for (size_t i = 0; i < desc.size(); ++i) {
          if (desc[i] == 'V' &&
              (i == 0u || desc[i - 1u] == ' ' || desc[i - 1u] == ',' || desc[i - 1u] == '\0')) {
            int maj = 0, min = 0;
            size_t ep = 0;
            if (parse_dec_pair(desc, i + 1u, maj, min, ep)) {
              const int v = maj * 1000 + min * 10;
              if (v > out.tkinfo_cuda_version) out.tkinfo_cuda_version = v;
              size_t str_end = ep;
              if (str_end < desc.size() && desc[str_end] == '.') {
                ++str_end;
                while (str_end < desc.size() && desc[str_end] >= '0' && desc[str_end] <= '9') {
                  ++str_end;
                }
              }
              out.tkinfo_version_str.assign(desc.data() + i, str_end - i);
            }
          }
        }
        constexpr std::string_view kRel = "release ";
        size_t rpos = desc.find(kRel);
        if (rpos != std::string_view::npos) {
          int maj = 0, min = 0;
          size_t ep = 0;
          if (parse_dec_pair(desc, rpos + kRel.size(), maj, min, ep)) {
            const int v = maj * 1000 + min * 10;
            if (v > out.tkinfo_cuda_version) out.tkinfo_cuda_version = v;
          }
        }
      }
    }
  }
}

// Pre-flight ELF64 EM_CUDA ABI / toolkit compatibility check before cuModuleLoadData.
// Prevents driver SIGSEGV when loading a newer-ABI cubin (e.g. CUDA 13.0 ABI v8)
// on an older NVIDIA driver (e.g. CUDA 12.6 / cuDriverGetVersion() == 12060).
[[nodiscard]] inline bool validate_cubin_driver_compat(
    const std::vector<uint8_t>& bytes,
    int driver_version,
    std::string_view label,
    std::string& err) {
  if (driver_version <= 0) return true;
  CubinElfInfo info{};
  inspect_cubin_elf(bytes, info);
  if (!info.is_elf64_cuda) return true;

  int req_ver = std::max(info.cuinfo_cuda_version, info.tkinfo_cuda_version);
  if (info.abi_version >= 8u && req_ver < 13000) {
    req_ver = 13000;
  }

  const bool abi_too_new = (info.abi_version >= 8u && driver_version < 13000);
  const bool major_too_new =
      (req_ver > 0 && (req_ver / 1000) > (driver_version / 1000));
  if (!abi_too_new && !major_too_new) {
    if (req_ver > 0 && req_ver > driver_version) {
      std::fprintf(stderr,
          "[annul_cuda] NOTE: cubin '%.*s' built with CUDA %s on same-major driver CUDA %s "
          "(cuDriverGetVersion=%d); proceeding under CUDA minor-version compatibility\n",
          static_cast<int>(label.size()), label.data(),
          format_cuda_version(req_ver).c_str(),
          format_cuda_version(driver_version).c_str(),
          driver_version);
    }
    return true;
  }

  const std::string drv_str = format_cuda_version(driver_version);
  const std::string req_str = format_cuda_version(req_ver > 0 ? req_ver : 13000);
  err = "Catalyst-CUDA: cubin '" + std::string(label) + "' requires CUDA " + req_str +
        " (ELF ABI v" + std::to_string(info.abi_version);
  if (info.sm_arch > 0u) {
    err += ", sm_" + std::to_string(info.sm_arch);
  }
  if (!info.tkinfo_version_str.empty()) {
    err += ", " + info.tkinfo_version_str;
  }
  err += "), which is newer than the installed NVIDIA driver CUDA " + drv_str +
         " (cuDriverGetVersion=" + std::to_string(driver_version) +
         "); aborting before cuModuleLoadData to avoid a driver crash. "
         "Rebuild the .cubin with nvcc <= CUDA " + drv_str +
         " or update your NVIDIA driver to >= CUDA " + req_str + ".";
  return false;
}

// Pre-flight ELF64 EM_CUDA SM architecture compatibility check before cuModuleLoadData.
// Gives a plain message when a downloaded or copied .cubin targets a different GPU family
// or newer minor SM architecture than the active NVIDIA card.
[[nodiscard]] inline bool validate_cubin_arch_compat(
    const std::vector<uint8_t>& bytes,
    int gpu_cc_major,
    int gpu_cc_minor,
    std::string_view label,
    std::string& err) {
  if (gpu_cc_major <= 0 || gpu_cc_minor < 0) return true;
  CubinElfInfo info{};
  inspect_cubin_elf(bytes, info);
  if (!info.is_elf64_cuda || info.sm_arch == 0u) return true;

  const int cubin_maj = static_cast<int>(info.sm_arch / 10u);
  const int cubin_min = static_cast<int>(info.sm_arch % 10u);
  if (gpu_cc_major == cubin_maj && gpu_cc_minor >= cubin_min) return true;

  const std::string gpu_sm = "sm_" + std::to_string(gpu_cc_major) + std::to_string(gpu_cc_minor);
  const std::string cubin_sm = "sm_" + std::to_string(info.sm_arch);
  err = "Catalyst-CUDA: cubin '" + std::string(label) + "' was built for " + cubin_sm +
        ", which cannot run on this " + gpu_sm + " GPU; download the matching " + gpu_sm +
        " .cubin from the Annul release or rebuild with nvcc -arch=" + gpu_sm + ".";
  return false;
}

[[nodiscard]] inline bool alloc_aligned_host_pageable(
    size_t bytes, CudaHostBuffer& out, std::string& err) {
  out = {};
  const size_t alloc_sz = std::max<size_t>(bytes, 256u);
  void* p = nullptr;
#if defined(_WIN32)
  p = ::_aligned_malloc(alloc_sz, 4096u);
  if (!p) {
    err = "Catalyst-CUDA: _aligned_malloc(" + std::to_string(alloc_sz) + " B) failed";
    return false;
  }
#else
  if (const int rc = ::posix_memalign(&p, 4096u, alloc_sz); rc != 0 || !p) {
    err = "Catalyst-CUDA: posix_memalign(" + std::to_string(alloc_sz) +
          " B) failed rc=" + std::to_string(rc);
    return false;
  }
#endif
  out.ptr = p;
  out.size = alloc_sz;
  return true;
}

inline void free_aligned_host_pageable(CudaHostBuffer& buf) noexcept {
  if (buf.ptr) {
#if defined(_WIN32)
    ::_aligned_free(buf.ptr);
#else
    std::free(buf.ptr);
#endif
  }
  buf = {};
}

// Pure-CPU background staging thread for pinned host bounce buffers.
// Never invokes CUDA APIs (zero CUcontext contention): only executes FIFO memcpy
// from pageable host layer slabs into pinned bounce slots so the main thread can
// overlap CPU staging with async PCIe H2D DMA and GPU compute.
class OffloadBounceStager {
 public:
  struct CopyTask {
    int32_t bounce_idx = -1;
    void* dst = nullptr;
    const void* src = nullptr;
    size_t bytes = 0u;
  };

  OffloadBounceStager() = default;
  ~OffloadBounceStager() { stop(); }

  OffloadBounceStager(const OffloadBounceStager&) = delete;
  OffloadBounceStager& operator=(const OffloadBounceStager&) = delete;

  void start(int32_t num_slots) {
    stop();
    if (num_slots <= 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    slot_copying_.assign(static_cast<size_t>(num_slots), 0u);
    slot_copied_.assign(static_cast<size_t>(num_slots), 0u);
    copied_count_.store(0u, std::memory_order_release);
    stop_ = false;
    worker_ = std::thread([this]() { run_loop(); });
  }

  void stop() noexcept {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      queue_.clear();
    }
    cv_work_.notify_all();
    if (worker_.joinable()) worker_.join();
    std::lock_guard<std::mutex> lk(mu_);
    slot_copying_.clear();
    slot_copied_.clear();
    copied_count_.store(0u, std::memory_order_release);
  }

  [[nodiscard]] bool running() const noexcept { return worker_.joinable(); }

  void submit(int32_t bounce_idx, void* dst, const void* src, size_t bytes) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      const size_t bi = static_cast<size_t>(bounce_idx);
      slot_copying_[bi] = 1u;
      slot_copied_[bi] = 0u;
      queue_.push_back(CopyTask{bounce_idx, dst, src, bytes});
    }
    cv_work_.notify_one();
  }

  [[nodiscard]] uint32_t copied_count() const noexcept {
    return copied_count_.load(std::memory_order_acquire);
  }

  [[nodiscard]] bool try_consume_copied(int32_t bounce_idx) noexcept {
    if (copied_count_.load(std::memory_order_acquire) == 0u) return false;
    std::lock_guard<std::mutex> lk(mu_);
    const size_t bi = static_cast<size_t>(bounce_idx);
    if (bi >= slot_copied_.size() || !slot_copied_[bi]) return false;
    slot_copied_[bi] = 0u;
    copied_count_.fetch_sub(1u, std::memory_order_acq_rel);
    return true;
  }

  void wait_copied(int32_t bounce_idx) noexcept {
    std::unique_lock<std::mutex> lk(mu_);
    const size_t bi = static_cast<size_t>(bounce_idx);
    cv_done_.wait(lk, [&]() {
      return bi >= slot_copied_.size() || slot_copied_[bi] != 0u || stop_;
    });
  }

  void wait_all_idle() noexcept {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&]() {
      if (!queue_.empty()) return false;
      for (uint8_t c : slot_copying_) {
        if (c != 0u) return false;
      }
      return true;
    });
  }

  void reset_copied_flags() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    std::fill(slot_copied_.begin(), slot_copied_.end(), 0u);
    copied_count_.store(0u, std::memory_order_release);
  }

 private:
  void run_loop() {
    for (;;) {
      CopyTask task{};
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_work_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
        if (stop_ && queue_.empty()) return;
        task = queue_.front();
        queue_.pop_front();
      }
      if (task.bytes > 0u && task.dst && task.src) {
        std::memcpy(task.dst, task.src, task.bytes);
      }
      {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t bi = static_cast<size_t>(task.bounce_idx);
        if (bi < slot_copying_.size()) {
          slot_copying_[bi] = 0u;
          if (!stop_) {
            slot_copied_[bi] = 1u;
            copied_count_.fetch_add(1u, std::memory_order_acq_rel);
          }
        }
      }
      cv_done_.notify_all();
    }
  }

  std::mutex mu_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  std::deque<CopyTask> queue_;
  std::vector<uint8_t> slot_copying_;
  std::vector<uint8_t> slot_copied_;
  std::atomic<uint32_t> copied_count_{0u};
  bool stop_ = false;
  std::thread worker_;
};

// Reusable pinned-bounce pipeline coordinator shared between MuseGlimmerEngine
// and GPU-less unit tests. All GPU/DMA callbacks run strictly on the caller thread;
// OffloadBounceStager executes pure-CPU memcpy in parallel on its worker thread.
enum class BounceSlotState : uint8_t { Idle = 0, Copying = 1, DmaInFlight = 2 };

struct BouncePendingJob {
  int32_t visit_p = 0;
  int32_t ring_slot = 0;
  int32_t layer = 0;
  int32_t bounce_slot = 0;
};

template <int32_t kMaxBounceSlots>
class OffloadBounceCoordinator {
 public:
  void init(int32_t bounce_slots) {
    shutdown();
    bounce_slots_ = std::clamp<int32_t>(bounce_slots, 0, kMaxBounceSlots);
    states_.fill(BounceSlotState::Idle);
    pending_.clear();
    if (bounce_slots_ > 0) {
      stager_.start(bounce_slots_);
    }
  }

  void shutdown() noexcept {
    stager_.stop();
    pending_.clear();
    states_.fill(BounceSlotState::Idle);
    bounce_slots_ = 0;
  }

  [[nodiscard]] int32_t bounce_slots() const noexcept { return bounce_slots_; }
  [[nodiscard]] bool has_pending() const noexcept { return !pending_.empty(); }

  // Drain any completed CPU bounce copies into async H2D DMAs in strict FIFO order.
  // issue_dma(ring_slot, layer, bounce_slot, err) must enqueue H2D + record h2d_done[bounce_slot] + ready[ring_slot].
  template <typename IssueDmaFn>
  [[nodiscard]] bool pump_ready(
      IssueDmaFn&& issue_dma, std::vector<uint8_t>& dma_enqueued, std::string& err) {
    if (bounce_slots_ <= 0 || pending_.empty()) return true;
    while (!pending_.empty()) {
      const BouncePendingJob job = pending_.front();
      if (!stager_.try_consume_copied(job.bounce_slot)) break;
      pending_.pop_front();
      if (!issue_dma(job.ring_slot, job.layer, job.bounce_slot, err)) {
        return false;
      }
      states_[static_cast<size_t>(job.bounce_slot)] = BounceSlotState::DmaInFlight;
      if (job.visit_p >= 0 && static_cast<size_t>(job.visit_p) < dma_enqueued.size()) {
        dma_enqueued[static_cast<size_t>(job.visit_p)] = 1u;
      }
    }
    return true;
  }

  // Schedule a pageable layer copy into bounce_slot = visit_p % B, overlapping with in-flight DMAs.
  // wait_h2d_done(bounce_slot, err) waits only for the prior DMA reading from bounce_slot to finish.
  template <typename IssueDmaFn, typename WaitH2dDoneFn>
  [[nodiscard]] bool schedule_copy(
      int32_t visit_p,
      int32_t ring_slot,
      int32_t layer,
      void* bounce_dst,
      const void* pageable_src,
      size_t bytes,
      IssueDmaFn&& issue_dma,
      WaitH2dDoneFn&& wait_h2d_done,
      std::vector<uint8_t>& dma_enqueued,
      std::string& err) {
    if (bounce_slots_ <= 0) return false;
    const int32_t b = visit_p % bounce_slots_;
    const size_t bi = static_cast<size_t>(b);
    if (!pump_ready(issue_dma, dma_enqueued, err)) return false;

    while (states_[bi] == BounceSlotState::Copying) {
      if (pending_.empty()) break;
      stager_.wait_copied(pending_.front().bounce_slot);
      if (!pump_ready(issue_dma, dma_enqueued, err)) return false;
    }
    if (states_[bi] == BounceSlotState::DmaInFlight) {
      if (!wait_h2d_done(b, err)) return false;
      states_[bi] = BounceSlotState::Idle;
    }
    states_[bi] = BounceSlotState::Copying;
    pending_.push_back(BouncePendingJob{visit_p, ring_slot, layer, b});
    stager_.submit(b, bounce_dst, pageable_src, bytes);
    return true;
  }

  // Ensure visit_p's DMA has been submitted to copy_stream_ before compute_stream_ waits on ready_ev.
  template <typename IssueDmaFn>
  [[nodiscard]] bool ensure_enqueued(
      int32_t visit_p, IssueDmaFn&& issue_dma, std::vector<uint8_t>& dma_enqueued, std::string& err) {
    if (bounce_slots_ <= 0) return true;
    const size_t pi = static_cast<size_t>(visit_p);
    while (pi < dma_enqueued.size() && !dma_enqueued[pi]) {
      if (!pump_ready(issue_dma, dma_enqueued, err)) return false;
      if (dma_enqueued[pi]) break;
      if (pending_.empty()) {
        err = "Catalyst-CUDA: internal bounce coordinator missing pending DMA for visit";
        return false;
      }
      stager_.wait_copied(pending_.front().bounce_slot);
    }
    return true;
  }

  // Called on abnormal abort after synchronizing GPU streams to restore clean Idle state.
  void reset_after_abort() noexcept {
    if (bounce_slots_ <= 0) return;
    stager_.wait_all_idle();
    stager_.reset_copied_flags();
    pending_.clear();
    states_.fill(BounceSlotState::Idle);
  }

 private:
  int32_t bounce_slots_ = 0;
  std::array<BounceSlotState, kMaxBounceSlots> states_{};
  std::deque<BouncePendingJob> pending_;
  OffloadBounceStager stager_;
};

}  // namespace detail

class CudaRuntime {
  friend class CudaKvRuntime;
 public:
  CudaRuntime() = default;
  ~CudaRuntime() { shutdown(); }

  CudaRuntime(const CudaRuntime&) = delete;
  CudaRuntime& operator=(const CudaRuntime&) = delete;

  [[nodiscard]] bool init(int device_ordinal, std::string& err, std::string_view device_spec = {}) {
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
        !sym(cuEventSynchronize_, "cuEventSynchronize") ||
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
    opt_sym(cuDriverGetVersion_, "cuDriverGetVersion");
    opt_sym(cuMemAllocManaged_, "cuMemAllocManaged");
    opt_sym(cuDeviceGetByPCIBusId_, "cuDeviceGetByPCIBusId");
    opt_sym(cuDeviceGetPCIBusId_, "cuDeviceGetPCIBusId");
    opt_sym(cuLaunchKernelEx_, "cuLaunchKernelEx");
    opt_sym(cuEventElapsedTime_, "cuEventElapsedTime");
    opt_sym(cuMemGetAllocationGranularity_, "cuMemGetAllocationGranularity");
    opt_sym(cuMemAddressReserve_, "cuMemAddressReserve");
    opt_sym(cuMemAddressFree_, "cuMemAddressFree");
    opt_sym(cuMemCreate_, "cuMemCreate");
    opt_sym(cuMemRelease_, "cuMemRelease");
    opt_sym(cuCtxSetFlags_, "cuCtxSetFlags");
    opt_sym(cuMemMap_, "cuMemMap");
    opt_sym(cuMemUnmap_, "cuMemUnmap");
    opt_sym(cuMemSetAccess_, "cuMemSetAccess");

    if (const CUresult rc = cuInit_(0u); rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuInit failed rc=" + std::to_string(rc);
      shutdown();
      return false;
    }
    driver_version_ = 0;
    if (cuDriverGetVersion_) {
      (void)cuDriverGetVersion_(&driver_version_);
    }
    int count = 0;
    if (const CUresult rc = cuDeviceGetCount_(&count); rc != kCudaSuccess || count <= 0) {
      err = "Catalyst-CUDA: no CUDA devices found";
      shutdown();
      return false;
    }
    auto get_by_bdf = [&](const std::string& canon_bdf, CUdevice& out_d) -> bool {
      return cuDeviceGetByPCIBusId_ != nullptr &&
             cuDeviceGetByPCIBusId_(&out_d, canon_bdf.c_str()) == kCudaSuccess;
    };
    auto get_dev = [&](int ord, CUdevice& out_d) -> bool {
      return cuDeviceGet_(&out_d, ord) == kCudaSuccess;
    };
    auto get_bdf = [&](CUdevice d, std::string& out_b) -> bool {
      if (cuDeviceGetPCIBusId_ == nullptr) return false;
      char bbuf[64]{};
      if (cuDeviceGetPCIBusId_(bbuf, sizeof(bbuf), d) != kCudaSuccess) return false;
      out_b = bbuf;
      return true;
    };
    if (!detail::select_cuda_device_by_spec(
            count, device_ordinal, device_spec,
            get_by_bdf, get_dev, get_bdf,
            dev_, device_ordinal_, pci_bdf_, err)) {
      shutdown();
      return false;
    }
    char name_buf[128]{};
    (void)cuDeviceGetName_(name_buf, sizeof(name_buf), dev_);
    device_name_ = name_buf;
    (void)cuDeviceGetAttribute_(&sm_count_, kCuDevAttrMultiprocessorCount, dev_);
    (void)cuDeviceGetAttribute_(&warp_size_, kCuDevAttrWarpSize, dev_);
    (void)cuDeviceGetAttribute_(&integrated_, kCuDevAttrIntegrated, dev_);
    (void)cuDeviceGetAttribute_(&cc_major_, kCuDevAttrComputeCapabilityMajor, dev_);
    (void)cuDeviceGetAttribute_(&cc_minor_, kCuDevAttrComputeCapabilityMinor, dev_);
    (void)cuDeviceGetAttribute_(&max_optin_smem_, kCuDevAttrMaxSharedMemPerBlockOptin, dev_);
    (void)cuDeviceGetAttribute_(&max_clock_khz_, kCuDevAttrClockRate, dev_);

    unsigned int ctx_flags = 0u;
    if (const char* sched = std::getenv("ANNUL_CUDA_CTX_SCHED"); sched != nullptr) {
      const std::string_view sv(sched);
      if (sv == "yield" || sv == "1") ctx_flags = 0x02u;
      else if (sv == "sleep" || sv == "blocking" || sv == "2") ctx_flags = 0x04u;
      else if (sv == "spin" || sv == "0") ctx_flags = 0x01u;
    }
    if (const CUresult rc = cuCtxCreate_(&ctx_, ctx_flags, dev_); rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuCtxCreate_v2 failed rc=" + std::to_string(rc);
      shutdown();
      return false;
    }
    if (const CUresult rc = cuStreamCreate_(&stream_, kCuStreamNonBlocking); rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuStreamCreate failed rc=" + std::to_string(rc);
      shutdown();
      return false;
    }
    if (const CUresult rc = cuStreamCreate_(&capture_stream_, kCuStreamNonBlocking); rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuStreamCreate(capture) failed rc=" + std::to_string(rc);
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
    if (cc_major_ >= 8 && std::getenv("ANNUL_SKIP_MMA_PROBE") == nullptr) {
      probe_fp16_fp32_mma_tflops();
    }
    return true;
  }

  void shutdown() noexcept {
    if (capture_stream_ && cuStreamDestroy_) {
      (void)cuStreamDestroy_(capture_stream_);
      capture_stream_ = nullptr;
    }
    if (initialized_) kprof_dump_and_reset("shutdown");
    for (auto& ev : kprof_ev_) {
      if (ev != nullptr) destroy_event(ev);
    }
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
    device_name_.clear();
    pci_bdf_.clear();
    device_ordinal_ = 0;
    vmm_available_ = false;
    vmm_granularity_ = 0;
    fp16_fp32_mma_tflops_ = 0.0;
    fp16_fp32_mma_unlocked_ = false;
    max_clock_khz_ = 0;
    initialized_ = false;
  }

  [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
  [[nodiscard]] const std::string& device_name() const noexcept { return device_name_; }
  [[nodiscard]] const std::string& pci_bdf() const noexcept { return pci_bdf_; }
  [[nodiscard]] std::string arch_name() const {
    return "sm_" + std::to_string(cc_major_) + std::to_string(cc_minor_);
  }
  [[nodiscard]] int sm_count() const noexcept { return sm_count_; }
  [[nodiscard]] int cc_major() const noexcept { return cc_major_; }
  [[nodiscard]] int cc_minor() const noexcept { return cc_minor_; }
  [[nodiscard]] int driver_version() const noexcept { return driver_version_; }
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
  [[nodiscard]] double fp16_fp32_mma_tflops() const noexcept { return fp16_fp32_mma_tflops_; }
  [[nodiscard]] bool fp16_fp32_mma_unlocked() const noexcept { return fp16_fp32_mma_unlocked_; }

  // Clean-room Apache-2.0 startup Tensor Core m16n8k16.f32.f16.f16.f32 throughput probe.
  // Measures actual per-GPU FP16->FP32 accumulation TFLOPS via a tiny JIT PTX kernel (~1 ms)
  // to verify whether GeForce Ampere/Ada half-rate speed-selector throttling is unlocked.
  void probe_fp16_fp32_mma_tflops() noexcept {
    fp16_fp32_mma_tflops_ = 0.0;
    fp16_fp32_mma_unlocked_ = false;
    if (!initialized_ || cc_major_ < 8 || sm_count_ <= 0 || !cuModuleLoadData_ ||
        !cuModuleGetFunction_ || !cuModuleUnload_ || !cuLaunchKernel_ ||
        !cuEventCreate_ || !cuEventRecord_ || !cuEventSynchronize_ ||
        !cuEventElapsedTime_ || !cuEventDestroy_ || !cuMemAlloc_ || !cuMemFree_) {
      return;
    }
    static constexpr const char* kProbePtx = R"PTX(
.version 7.5
.target sm_80
.address_size 64

.visible .entry k_annul_probe_fp16_fp32_mma(
    .param .u32 p_iters,
    .param .u64 p_out
)
{
    .reg .u32 %r<8>;
    .reg .b32 %rb<2>;
    .reg .u64 %rd<3>;
    .reg .f32 %f<18>;
    .reg .pred %p<3>;

    ld.param.u32 %r1, [p_iters];
    ld.param.u64 %rd1, [p_out];
    mov.b32 %rb1, 0x3c003c00;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    mov.f32 %f7, 0f00000000;
    mov.f32 %f8, 0f00000000;
    mov.f32 %f9, 0f00000000;
    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.u32 %r3, 0;

L_loop:
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra L_done;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f1,%f2,%f3,%f4}, {%rb1,%rb1,%rb1,%rb1}, {%rb1,%rb1}, {%f1,%f2,%f3,%f4};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f5,%f6,%f7,%f8}, {%rb1,%rb1,%rb1,%rb1}, {%rb1,%rb1}, {%f5,%f6,%f7,%f8};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f9,%f10,%f11,%f12}, {%rb1,%rb1,%rb1,%rb1}, {%rb1,%rb1}, {%f9,%f10,%f11,%f12};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f13,%f14,%f15,%f16}, {%rb1,%rb1,%rb1,%rb1}, {%rb1,%rb1}, {%f13,%f14,%f15,%f16};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f1,%f2,%f3,%f4}, {%rb1,%rb1,%rb1,%rb1}, {%rb1,%rb1}, {%f1,%f2,%f3,%f4};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f5,%f6,%f7,%f8}, {%rb1,%rb1,%rb1,%rb1}, {%rb1,%rb1}, {%f5,%f6,%f7,%f8};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f9,%f10,%f11,%f12}, {%rb1,%rb1,%rb1,%rb1}, {%rb1,%rb1}, {%f9,%f10,%f11,%f12};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f13,%f14,%f15,%f16}, {%rb1,%rb1,%rb1,%rb1}, {%rb1,%rb1}, {%f13,%f14,%f15,%f16};
    add.u32 %r3, %r3, 1;
    bra L_loop;

L_done:
    mov.u32 %r4, %tid.x;
    mov.u32 %r5, %ctaid.x;
    or.b32 %r6, %r4, %r5;
    setp.ne.u32 %p2, %r6, 0;
    @%p2 bra L_exit;
    add.f32 %f17, %f1, %f5;
    add.f32 %f17, %f17, %f9;
    add.f32 %f17, %f17, %f13;
    st.global.f32 [%rd1], %f17;
L_exit:
    ret;
}
)PTX";
    (void)ensure_context();
    CUmodule mod = nullptr;
    if (cuModuleLoadData_(&mod, kProbePtx) != kCudaSuccess || mod == nullptr) return;
    CUfunction fn = nullptr;
    if (cuModuleGetFunction_(&fn, mod, "k_annul_probe_fp16_fp32_mma") != kCudaSuccess || fn == nullptr) {
      (void)cuModuleUnload_(mod);
      return;
    }
    CUdeviceptr d_out = 0;
    if (cuMemAlloc_(&d_out, sizeof(float)) != kCudaSuccess) {
      (void)cuModuleUnload_(mod);
      return;
    }
    const unsigned int grid_x = static_cast<unsigned int>(sm_count_ * 4);
    const unsigned int block_x = 256u;  // 8 warps/block
    uint32_t warm_iters = 2048u;
    uint32_t bench_iters = 2048u;
    void* warm_args[] = {&warm_iters, &d_out};
    void* bench_args[] = {&bench_iters, &d_out};
    (void)cuLaunchKernel_(fn, grid_x, 1u, 1u, block_x, 1u, 1u, 0u, stream_, warm_args, nullptr);
    if (cuStreamSynchronize_) (void)cuStreamSynchronize_(stream_);
    CUevent ev0 = nullptr, ev1 = nullptr;
    if (cuEventCreate_(&ev0, 0u) == kCudaSuccess && cuEventCreate_(&ev1, 0u) == kCudaSuccess) {
      (void)cuEventRecord_(ev0, stream_);
      (void)cuLaunchKernel_(fn, grid_x, 1u, 1u, block_x, 1u, 1u, 0u, stream_, bench_args, nullptr);
      (void)cuEventRecord_(ev1, stream_);
      if (cuEventSynchronize_(ev1) == kCudaSuccess) {
        float ms = 0.0f;
        if (cuEventElapsedTime_(&ms, ev0, ev1) == kCudaSuccess && ms > 0.01f) {
          // 8 m16n8k16 MMAs per loop iteration * 4096 FLOPs per m16n8k16 = 32768 FLOPs/warp/iter.
          const double warps = static_cast<double>(grid_x) * (static_cast<double>(block_x) / 32.0);
          const double flops = warps * static_cast<double>(bench_iters) * 8.0 * 4096.0;
          fp16_fp32_mma_tflops_ = (flops / (static_cast<double>(ms) * 1.0e-3)) * 1.0e-12;
          // Locked GeForce sm_86/sm_89 caps FP16->FP32 MMA at 512 FLOP/clk/SM (~34.1 TFLOPS on
          // 38-SM RTX 3060 Ti @ 1755 MHz, ~27 TFLOPS on 28-SM RTX 3060). Full GA10x/AD10x rate is
          // 1024 FLOP/clk/SM (~68.2 TFLOPS on 3060 Ti @ 1755 MHz). Compare against max boost or
          // conservative 1.35 GHz floor so 125 W power-capped cards classify reliably.
          const double ref_ghz = (max_clock_khz_ > 500000)
                                     ? std::min(1.755, static_cast<double>(max_clock_khz_) * 1.0e-6)
                                     : 1.70;
          const double locked_ceil_tflops = static_cast<double>(sm_count_) * 512.0 * ref_ghz * 1.0e-3;
          fp16_fp32_mma_unlocked_ = (cc_major_ > 8) || (cc_major_ == 8 && cc_minor_ == 0) ||
                                    (fp16_fp32_mma_tflops_ > 1.30 * locked_ceil_tflops);
        }
      }
    }
    if (ev0) (void)cuEventDestroy_(ev0);
    if (ev1) (void)cuEventDestroy_(ev1);
    (void)cuMemFree_(d_out);
    (void)cuModuleUnload_(mod);
  }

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
    unload_module(out);

    std::vector<std::string> sub_paths;
    size_t pos = 0;
    while (pos <= path.size()) {
      const size_t comma = path.find(',', pos);
      const size_t end = (comma == std::string::npos) ? path.size() : comma;
      size_t b = pos;
      size_t e = end;
      while (b < e && std::isspace(static_cast<unsigned char>(path[b]))) ++b;
      while (e > b && std::isspace(static_cast<unsigned char>(path[e - 1u]))) --e;
      if (e > b) sub_paths.emplace_back(path.substr(b, e - b));
      if (comma == std::string::npos) break;
      pos = comma + 1u;
    }
    if (sub_paths.empty()) {
      err = "Catalyst-CUDA: empty cubin path";
      return false;
    }

    for (const auto& sp : sub_paths) {
      std::ifstream ifs(sp, std::ios::binary | std::ios::ate);
      if (!ifs) {
        unload_module(out);
        err = "Catalyst-CUDA: failed to open cubin: " + sp;
        return false;
      }
      const auto sz = ifs.tellg();
      if (sz <= 0) {
        unload_module(out);
        err = "Catalyst-CUDA: empty cubin: " + sp;
        return false;
      }
      std::vector<uint8_t> bytes(static_cast<size_t>(sz));
      ifs.seekg(0);
      if (!ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) {
        unload_module(out);
        err = "Catalyst-CUDA: failed to read cubin: " + sp;
        return false;
      }

      if (!detail::validate_cubin_driver_compat(bytes, driver_version_, sp, err)) {
        unload_module(out);
        return false;
      }
      if (!detail::validate_cubin_arch_compat(bytes, cc_major_, cc_minor_, sp, err)) {
        unload_module(out);
        return false;
      }
      std::vector<std::string> syms;
      if (!detail::parse_cubin_kernel_symbols(bytes, syms, err)) {
        unload_module(out);
        return false;
      }
      CUmodule mod = nullptr;
      if (const CUresult rc = cuModuleLoadData_(&mod, bytes.data()); rc != kCudaSuccess) {
        unload_module(out);
        if (rc == 209 /* CUDA_ERROR_NO_BINARY_FOR_GPU */) {
          const std::string gpu_sm =
              "sm_" + std::to_string(cc_major_) + std::to_string(cc_minor_);
          err = "Catalyst-CUDA: cubin '" + sp + "' has no binary compatible with this " + gpu_sm +
                " GPU (rc=209); download the matching " + gpu_sm +
                " .cubin from the Annul release or rebuild with nvcc -arch=" + gpu_sm + ".";
        } else {
          err = "Catalyst-CUDA: cuModuleLoadData(" + sp + ") failed rc=" + std::to_string(rc);
        }
        return false;
      }
      if (out.handle == nullptr) {
        out.handle = mod;
      } else {
        out.extra_handles.push_back(mod);
      }
      if (out.kernels.empty()) {
        out.kernels.reserve(syms.size());
      }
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
          } else if (const size_t ds = s.rfind("_ds"); s.rfind("k_fast_", 0) == 0 && ds != std::string::npos) {
            const int bytes = std::atoi(s.c_str() + ds + 3) * 1024;  // k_fast_..._dsN: N KB of dynamic shared memory
            if (bytes <= 0 || bytes > max_optin_smem_) continue;
            (void)cuFuncSetAttribute_(fn, kCuFuncAttrMaxDynamicSharedSizeBytes, bytes);
            info.dynamic_smem_bytes = static_cast<uint32_t>(bytes);
          }
          // Only enable Blackwell/Hopper PDL (programmatic stream serialization) on kernels
          // that explicitly execute griddepcontrol.wait before reading producer-written memory.
          if (s == "k_muse_had128s4_wmma128x128_iu4" ||
              s == "k_muse_had128s4_wmma128x128_iu4_m128" ||
              s == "k_muse_had128s4_mlp_gu_swiglu_iu4" ||
              s == "k_muse_had128s4_mlp_gu_swiglu_iu4_m128") {
            info.pdl_wait_ready = true;
          }
          auto it = std::find_if(out.kernels.begin(), out.kernels.end(),
                                 [&](const CudaKernelInfo& k) { return k.name == info.name; });
          if (it != out.kernels.end()) {
            *it = std::move(info);
          } else {
            out.kernels.push_back(std::move(info));
          }
        }
      }
    }
    if (out.kernels.empty()) {
      unload_module(out);
      err = "Catalyst-CUDA: no resolvable kernels in cubin: " + path;
      return false;
    }
    return true;
  }

  void unload_module(CudaModule& mod) noexcept {
    if (cuModuleUnload_ && (mod.handle || !mod.extra_handles.empty())) {
      (void)ensure_context();
      for (auto it = mod.extra_handles.rbegin(); it != mod.extra_handles.rend(); ++it) {
        if (*it) (void)cuModuleUnload_(*it);
      }
      if (mod.handle) (void)cuModuleUnload_(mod.handle);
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

  [[nodiscard]] bool alloc_managed(
      size_t bytes,
      void*& out_ptr,
      size_t& out_size,
      std::string& err,
      unsigned int flags = 1u /* CU_MEM_ATTACH_GLOBAL */) {
    out_ptr = nullptr;
    out_size = 0;
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    if (!cuMemAllocManaged_) {
      err = "Catalyst-CUDA: cuMemAllocManaged symbol unavailable";
      return false;
    }
    const size_t alloc_sz = std::max<size_t>(bytes, 256u);
    CUdeviceptr p = 0;
    if (const CUresult rc = cuMemAllocManaged_(&p, alloc_sz, flags); rc != kCudaSuccess || !p) {
      size_t f = 0, t = 0;
      (void)cuMemGetInfo_(&f, &t);
      err = "Catalyst-CUDA: cuMemAllocManaged(" + std::to_string(alloc_sz) +
            " B) failed rc=" + std::to_string(rc) + " (free=" +
            std::to_string(f / (1024ull * 1024ull)) + " MiB)";
      return false;
    }
    out_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(p));
    out_size = alloc_sz;
    return true;
  }

  void free_managed(void*& ptr, size_t& size) noexcept {
    if (ptr && cuMemFree_) {
      (void)ensure_context();
      (void)cuMemFree_(static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(ptr)));
    }
    ptr = nullptr;
    size = 0;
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

  [[nodiscard]] bool synchronize_event(CUevent ev, std::string& err) {
    if (!ev) return true;
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    if (const CUresult rc = cuEventSynchronize_(ev); rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuEventSynchronize failed rc=" + std::to_string(rc);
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

  [[nodiscard]] bool copy_d2h_async_on(
      void* dst_host, const void* src_dev, size_t bytes, CUstream s, std::string& err) {
    if (bytes == 0u) return true;
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    const CUresult rc = cuMemcpyDtoHAsync_(
        dst_host, static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(src_dev)), bytes, s);
    if (rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuMemcpyDtoHAsync failed rc=" + std::to_string(rc);
      return false;
    }
    return true;
  }

  [[nodiscard]] bool copy_d2h_async(void* dst_host, const void* src_dev, size_t bytes, std::string& err) {
    return copy_d2h_async_on(dst_host, src_dev, bytes, stream_, err);
  }

  [[nodiscard]] bool copy_d2h(void* dst_host, const void* src_dev, size_t bytes, std::string& err) {
    return bytes == 0u || (copy_d2h_async(dst_host, src_dev, bytes, err) && synchronize(err));
  }

  [[nodiscard]] bool copy_d2d_async_on(
      void* dst_dev, const void* src_dev, size_t bytes, CUstream s, std::string& err) {
    if (bytes == 0u) return true;
    if (!ensure_context()) {
      err = "Catalyst-CUDA: runtime not initialized";
      return false;
    }
    const CUresult rc = cuMemcpyDtoDAsync_(
        static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(dst_dev)),
        static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(src_dev)),
        bytes, s);
    if (rc != kCudaSuccess) {
      err = "Catalyst-CUDA: cuMemcpyDtoDAsync failed rc=" + std::to_string(rc);
      return false;
    }
    return true;
  }

  [[nodiscard]] bool copy_d2d_async(void* dst_dev, const void* src_dev, size_t bytes, std::string& err) {
    return copy_d2d_async_on(dst_dev, src_dev, bytes, stream_, err);
  }

  [[nodiscard]] bool copy_d2d(void* dst_dev, const void* src_dev, size_t bytes, std::string& err) {
    return bytes == 0u || (copy_d2d_async(dst_dev, src_dev, bytes, err) && synchronize(err));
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

  // Per-kernel GPU time from CUDA events around each eager launch (ANNUL_CUDA_KPROF=1; graph replays
  // bypass launch_raw, so profile with --no-graphs). Launches are serialized while it is on.
  // Reports itself every kKprofReportLaunches, so each pipeline stage's worker process prints its own.
  [[nodiscard]] static bool kprof_enabled() noexcept {
    static const bool on = []() {
      const char* v = std::getenv("ANNUL_CUDA_KPROF");
      return v && *v && *v != '0';
    }();
    return on;
  }

  // Pauses the timing on a running server, so one load gives both honest speeds and a kernel table.
  void set_kprof_paused(bool paused) noexcept { kprof_paused_ = paused; }

  // How a host thread waits for the card: 0 = the driver's choice (it spins), 1 = yield, 2 = sleep until the card signals.
  // Eight workers spin on four cores there, so the choice can matter once every card is busy.
  bool set_host_wait(int mode) noexcept {
    const unsigned int flags = (mode == 2) ? 0x04u : (mode == 1) ? 0x02u : 0x00u;
    return cuCtxSetFlags_ != nullptr && cuCtxSetFlags_(flags) == kCudaSuccess;
  }

  void kprof_reset() noexcept {
    kprof_stats_.clear();
    kprof_launches_ = 0u;
  }

  void kprof_dump_and_reset(std::string_view label) {
    if (kprof_stats_.empty()) return;
    std::vector<std::pair<std::string, KprofStat>> rows(kprof_stats_.begin(), kprof_stats_.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    double total = 0.0;
    for (const auto& r : rows) total += r.second.ms;
    std::fprintf(stderr, "\n[catalyst-cuda kprof] card=%s %.*s (gpu=%.3f ms, launches=%llu)\n", pci_bdf_.c_str(),
                 static_cast<int>(label.size()), label.data(), total,
                 static_cast<unsigned long long>(kprof_launches_));
    for (size_t i = 0; i < std::min<size_t>(rows.size(), 60u); ++i) {
      const auto& [name, st] = rows[i];
      std::fprintf(stderr, "  %5.1f%%  %9.3f ms  %6llu x  avg=%8.2f us  %s\n",
                   100.0 * st.ms / std::max(1e-9, total), st.ms, static_cast<unsigned long long>(st.calls),
                   1000.0 * st.ms / static_cast<double>(st.calls), name.c_str());
    }
    std::fflush(stderr);
    kprof_reset();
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
      std::string& err,
      CUstream target_stream = nullptr) {
    if (!kprof_enabled() || kprof_paused_ || cuEventElapsedTime_ == nullptr) {
      return launch_on_stream(k, gx, gy, gz, bx, by, bz, arg_ptrs, err, target_stream);
    }
    const CUstream s = target_stream ? target_stream : stream_;
    for (auto& ev : kprof_ev_) {
      if (ev == nullptr && !create_event(ev, err, /*flags=*/0u)) return false;
    }
    float ms = 0.0f;
    if (cuEventRecord_(kprof_ev_[0], s) != kCudaSuccess ||
        !launch_on_stream(k, gx, gy, gz, bx, by, bz, arg_ptrs, err, target_stream) ||
        cuEventRecord_(kprof_ev_[1], s) != kCudaSuccess ||
        cuEventSynchronize_(kprof_ev_[1]) != kCudaSuccess ||
        cuEventElapsedTime_(&ms, kprof_ev_[0], kprof_ev_[1]) != kCudaSuccess) {
      if (err.empty()) err = "Catalyst-CUDA: kprof event timing failed for " + k.name;
      return false;
    }
    // Keyed by grid too: a kernel's cost depends on how many workgroups it launches and into how many splits.
    auto& st = kprof_stats_[k.name + " [" + std::to_string(gx) + "x" + std::to_string(gy) + "x" + std::to_string(gz) + "]"];
    ++st.calls;
    st.ms += static_cast<double>(ms);
    if (++kprof_launches_ >= kKprofReportLaunches) kprof_dump_and_reset("periodic");
    return true;
  }

  [[nodiscard]] bool launch_on_stream(
      const CudaKernelInfo& k,
      uint32_t gx,
      uint32_t gy,
      uint32_t gz,
      uint16_t bx,
      uint16_t by,
      uint16_t bz,
      void** arg_ptrs,
      std::string& err,
      CUstream target_stream = nullptr) {
    const CUstream s = target_stream ? target_stream : stream_;
    CUresult rc = kCudaSuccess;
    if (k.pdl_wait_ready && cc_major_ >= 9 && cuLaunchKernelEx_ != nullptr && !pdl_disabled_) {
      CUlaunchAttribute attr{};
      attr.id = kCuLaunchAttrProgrammaticStreamSerialization;
      attr.value.programmaticStreamSerializationAllowed = 1;
      CUlaunchConfig cfg{};
      cfg.gridDimX = gx; cfg.gridDimY = gy; cfg.gridDimZ = gz;
      cfg.blockDimX = bx; cfg.blockDimY = by; cfg.blockDimZ = bz;
      cfg.sharedMemBytes = k.dynamic_smem_bytes;
      cfg.hStream = s;
      cfg.attrs = &attr;
      cfg.numAttrs = 1u;
      rc = cuLaunchKernelEx_(&cfg, k.func, arg_ptrs, nullptr);
    } else {
      rc = cuLaunchKernel_(
          k.func, gx, gy, gz, bx, by, bz, k.dynamic_smem_bytes, s, arg_ptrs, nullptr);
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
    const CUstream cap_s = capture_stream_ ? capture_stream_ : stream_;
    if (const CUresult rc = cuStreamBeginCapture_(cap_s, kCuStreamCaptureModeRelaxed);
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
      if (!launch_on_stream(*d.kernel, d.gx, d.gy, d.gz, d.bx, d.by, d.bz, ptrs.data(), err, cap_s)) {
        CUgraph dummy = nullptr;
        (void)cuStreamEndCapture_(cap_s, &dummy);
        if (dummy) (void)cuGraphDestroy_(dummy);
        return false;
      }
    }
    CUgraph g = nullptr;
    if (const CUresult rc = cuStreamEndCapture_(cap_s, &g); rc != kCudaSuccess || !g) {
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
  CUstream capture_stream_ = nullptr;
  std::string device_name_;
  std::string pci_bdf_;
  int sm_count_ = 0;
  int warp_size_ = 32;
  int integrated_ = 0;
  int cc_major_ = 0;
  int cc_minor_ = 0;
  int driver_version_ = 0;
  int max_optin_smem_ = 0;
  size_t total_vram_bytes_ = 0;
  size_t free_vram_bytes_ = 0;
  int device_ordinal_ = 0;
  size_t vmm_granularity_ = 0;
  bool vmm_available_ = false;
  bool initialized_ = false;
  bool pdl_disabled_ = false;

  CUresult (*cuInit_)(unsigned int) = nullptr;
  CUresult (*cuDriverGetVersion_)(int*) = nullptr;
  CUresult (*cuDeviceGetCount_)(int*) = nullptr;
  CUresult (*cuDeviceGet_)(CUdevice*, int) = nullptr;
  CUresult (*cuDeviceGetByPCIBusId_)(CUdevice*, const char*) = nullptr;
  CUresult (*cuDeviceGetPCIBusId_)(char*, int, CUdevice) = nullptr;
  CUresult (*cuDeviceGetName_)(char*, int, CUdevice) = nullptr;
  CUresult (*cuDeviceGetAttribute_)(int*, int, CUdevice) = nullptr;
  CUresult (*cuCtxCreate_)(CUcontext*, unsigned int, CUdevice) = nullptr;
  CUresult (*cuCtxSetFlags_)(unsigned int) = nullptr;
  CUresult (*cuCtxDestroy_)(CUcontext) = nullptr;
  CUresult (*cuCtxSetCurrent_)(CUcontext) = nullptr;
  CUresult (*cuMemGetInfo_)(size_t*, size_t*) = nullptr;
  CUresult (*cuMemAlloc_)(CUdeviceptr*, size_t) = nullptr;
  CUresult (*cuMemAllocManaged_)(CUdeviceptr*, size_t, unsigned int) = nullptr;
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
  struct KprofStat {
    uint64_t calls = 0;
    double ms = 0.0;
  };
  static constexpr uint64_t kKprofReportLaunches = 20000u;
  std::map<std::string, KprofStat> kprof_stats_;
  uint64_t kprof_launches_ = 0u;
  bool kprof_paused_ = false;
  std::array<CUevent, 2> kprof_ev_{};
  CUresult (*cuEventCreate_)(CUevent*, unsigned int) = nullptr;
  CUresult (*cuEventDestroy_)(CUevent) = nullptr;
  CUresult (*cuEventRecord_)(CUevent, CUstream) = nullptr;
  CUresult (*cuEventElapsedTime_)(float*, CUevent, CUevent) = nullptr;
  CUresult (*cuEventSynchronize_)(CUevent) = nullptr;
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
  int max_clock_khz_ = 0;
  double fp16_fp32_mma_tflops_ = 0.0;
  bool fp16_fp32_mma_unlocked_ = false;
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
      std::string& err,
      size_t v_layer_stride_bytes = 0u,
      size_t v_requested_page_bytes = 0u) {
    shutdown();
    if (!rt || !rt->vmm_available()) {
      err = "CudaElasticKvBand: CUDA VMM not available";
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

    if (!rt_->vmm_reserve(total_half_bytes_, gran, k_va_, err)) return false;
    if (!rt_->vmm_reserve(v_total_half_bytes_, gran, v_va_, err)) {
      rt_->vmm_free_va(k_va_, total_half_bytes_);
      k_va_ = 0;
      return false;
    }
    k_handles_.assign(n_pages_ * n_layers_, 0ull);
    v_handles_.assign(v_n_pages_ * n_layers_, 0ull);
    k_page_backed_.assign(n_pages_, 0u);
    v_page_backed_.assign(v_n_pages_, 0u);
    resident_bytes_ = 0;
    return true;
  }

  [[nodiscard]] bool ensure_k_page(size_t page_idx, std::string& err) {
    if (page_idx >= n_pages_) {
      err = "CudaElasticKvBand: k page_idx out of range";
      return false;
    }
    if (k_page_backed_[page_idx]) return true;
    for (size_t l = 0; l < n_layers_; ++l) {
      const size_t off = l * layer_stride_ + page_idx * page_bytes_;
      const size_t slot = page_idx * n_layers_ + l;
      if (!rt_->vmm_map_chunk(k_va_ + off, page_bytes_, k_handles_[slot], err)) {
        for (size_t rl = 0; rl <= l; ++rl) {
          const size_t roff = rl * layer_stride_ + page_idx * page_bytes_;
          const size_t rslot = page_idx * n_layers_ + rl;
          if (k_handles_[rslot]) {
            rt_->vmm_unmap_chunk(k_va_ + roff, page_bytes_, k_handles_[rslot]);
            k_handles_[rslot] = 0;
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
      err = "CudaElasticKvBand: v page_idx out of range";
      return false;
    }
    if (v_page_backed_[page_idx]) return true;
    for (size_t l = 0; l < n_layers_; ++l) {
      const size_t off = l * v_layer_stride_ + page_idx * v_page_bytes_;
      const size_t slot = page_idx * n_layers_ + l;
      if (!rt_->vmm_map_chunk(v_va_ + off, v_page_bytes_, v_handles_[slot], err)) {
        for (size_t rl = 0; rl <= l; ++rl) {
          const size_t roff = rl * v_layer_stride_ + page_idx * v_page_bytes_;
          const size_t rslot = page_idx * n_layers_ + rl;
          if (v_handles_[rslot]) {
            rt_->vmm_unmap_chunk(v_va_ + roff, v_page_bytes_, v_handles_[rslot]);
            v_handles_[rslot] = 0;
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
    if (!rt_ || page_idx >= n_pages_ || !k_page_backed_[page_idx]) return;
    for (size_t l = 0; l < n_layers_; ++l) {
      const size_t off = l * layer_stride_ + page_idx * page_bytes_;
      const size_t slot = page_idx * n_layers_ + l;
      if (k_handles_[slot]) {
        rt_->vmm_unmap_chunk(k_va_ + off, page_bytes_, k_handles_[slot]);
        k_handles_[slot] = 0;
      }
    }
    k_page_backed_[page_idx] = 0u;
    const size_t dec = n_layers_ * page_bytes_;
    resident_bytes_ = (resident_bytes_ >= dec) ? (resident_bytes_ - dec) : 0u;
  }

  void release_v(size_t page_idx) noexcept {
    if (!rt_ || page_idx >= v_n_pages_ || !v_page_backed_[page_idx]) return;
    for (size_t l = 0; l < n_layers_; ++l) {
      const size_t off = l * v_layer_stride_ + page_idx * v_page_bytes_;
      const size_t slot = page_idx * n_layers_ + l;
      if (v_handles_[slot]) {
        rt_->vmm_unmap_chunk(v_va_ + off, v_page_bytes_, v_handles_[slot]);
        v_handles_[slot] = 0;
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
    if (rt_) {
      for (size_t p = 0; p < n_pages_; ++p) release_k(p);
      for (size_t p = 0; p < v_n_pages_; ++p) release_v(p);
      if (k_va_) rt_->vmm_free_va(k_va_, total_half_bytes_);
      if (v_va_) rt_->vmm_free_va(v_va_, v_total_half_bytes_);
    }
    rt_ = nullptr;
    k_va_ = 0;
    v_va_ = 0;
    n_layers_ = 0;
    layer_stride_ = 0;
    v_layer_stride_ = 0;
    page_bytes_ = 0;
    v_page_bytes_ = 0;
    n_pages_ = 0;
    v_n_pages_ = 0;
    total_half_bytes_ = 0;
    v_total_half_bytes_ = 0;
    resident_bytes_ = 0;
    k_handles_.clear();
    v_handles_.clear();
    k_page_backed_.clear();
    v_page_backed_.clear();
  }

  [[nodiscard]] CUdeviceptr k_va() const noexcept { return k_va_; }
  [[nodiscard]] CUdeviceptr v_va() const noexcept { return v_va_; }
  [[nodiscard]] size_t layer_stride() const noexcept { return layer_stride_; }
  [[nodiscard]] size_t v_layer_stride() const noexcept { return v_layer_stride_; }
  [[nodiscard]] size_t page_bytes() const noexcept { return page_bytes_; }
  [[nodiscard]] size_t v_page_bytes() const noexcept { return v_page_bytes_; }
  [[nodiscard]] size_t reserved_bytes() const noexcept { return total_half_bytes_ + v_total_half_bytes_; }
  [[nodiscard]] size_t resident_bytes() const noexcept { return resident_bytes_; }

 private:
  CudaRuntime* rt_ = nullptr;
  CUdeviceptr k_va_ = 0;
  CUdeviceptr v_va_ = 0;
  size_t n_layers_ = 0;
  size_t layer_stride_ = 0;
  size_t v_layer_stride_ = 0;
  size_t page_bytes_ = 0;
  size_t v_page_bytes_ = 0;
  size_t n_pages_ = 0;
  size_t v_n_pages_ = 0;
  size_t total_half_bytes_ = 0;
  size_t v_total_half_bytes_ = 0;
  size_t resident_bytes_ = 0;
  std::vector<CUmemGenericAllocationHandle> k_handles_;
  std::vector<CUmemGenericAllocationHandle> v_handles_;
  std::vector<uint8_t> k_page_backed_;
  std::vector<uint8_t> v_page_backed_;
};

}  // namespace kps::keel::catalyst_cuda
