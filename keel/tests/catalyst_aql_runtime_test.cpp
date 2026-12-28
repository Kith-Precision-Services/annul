// SPDX-License-Identifier: Apache-2.0
// Host ASan+UBSan tests for Catalyst-AQL clean-room KFD UAPI layouts,
// ELF64 + MsgPack .hsaco parsing, Code Object v5 kernarg packing,
// 2x VA-mirrored AQL_QUEUE_MEM allocation, EXECUTABLE CWSR, ring wraparound,
// backpressure, GFX11 fence-scope rules, pre-baked burst doorbell protocol,
// and bounded event-wait error propagation.

#include "kps/keel/catalyst_aql_elf.hpp"
#include "kps/keel/catalyst_aql_runtime.hpp"
#include "kps/keel/catalyst_kv_bands.hpp"
#include "kps/keel/catalyst_gov.hpp"
#include "kps/keel/catalyst_kfd_uapi.hpp"

#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace kps::keel::catalyst;

// ---------------------------------------------------------------------------
// Synthetic ELF64 + MsgPack .hsaco Builder for Self-Contained Tests
// ---------------------------------------------------------------------------

class MsgPackBuilder {
 public:
  void write_nil() { buf_.push_back(0xC0u); }
  void write_bool(bool b) { buf_.push_back(b ? 0xC3u : 0xC2u); }

  void write_uint(uint64_t v) {
    if (v <= 0x7Fu) {
      buf_.push_back(static_cast<uint8_t>(v));
    } else if (v <= 0xFFu) {
      buf_.push_back(0xCCu);
      buf_.push_back(static_cast<uint8_t>(v));
    } else if (v <= 0xFFFFu) {
      buf_.push_back(0xCDu);
      push_be16(static_cast<uint16_t>(v));
    } else if (v <= 0xFFFFFFFFu) {
      buf_.push_back(0xCEu);
      push_be32(static_cast<uint32_t>(v));
    } else {
      buf_.push_back(0xCFu);
      push_be64(v);
    }
  }

  void write_str(std::string_view s) {
    if (s.size() <= 31u) {
      buf_.push_back(static_cast<uint8_t>(0xA0u | s.size()));
    } else if (s.size() <= 0xFFu) {
      buf_.push_back(0xD9u);
      buf_.push_back(static_cast<uint8_t>(s.size()));
    } else {
      buf_.push_back(0xDAu);
      push_be16(static_cast<uint16_t>(s.size()));
    }
    buf_.insert(buf_.end(), s.begin(), s.end());
  }

  void write_array_header(size_t n) {
    if (n <= 15u) {
      buf_.push_back(static_cast<uint8_t>(0x90u | n));
    } else {
      buf_.push_back(0xDCu);
      push_be16(static_cast<uint16_t>(n));
    }
  }

  void write_map_header(size_t n) {
    if (n <= 15u) {
      buf_.push_back(static_cast<uint8_t>(0x80u | n));
    } else {
      buf_.push_back(0xDEu);
      push_be16(static_cast<uint16_t>(n));
    }
  }

  [[nodiscard]] const std::vector<uint8_t>& bytes() const noexcept { return buf_; }

 private:
  void push_be16(uint16_t v) {
    buf_.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf_.push_back(static_cast<uint8_t>(v & 0xFFu));
  }
  void push_be32(uint32_t v) {
    buf_.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    buf_.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf_.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf_.push_back(static_cast<uint8_t>(v & 0xFFu));
  }
  void push_be64(uint64_t v) {
    for (int s = 56; s >= 0; s -= 8) {
      buf_.push_back(static_cast<uint8_t>((v >> s) & 0xFFu));
    }
  }
  std::vector<uint8_t> buf_;
};

struct alignas(8) TestByValueStruct {
  uint64_t ptr_a = 0;
  uint64_t ptr_b = 0;
  uint32_t count = 0;
  float scale = 0.0f;
};
static_assert(sizeof(TestByValueStruct) == 24);
static_assert(std::is_trivially_copyable_v<TestByValueStruct>);

struct SyntheticHsacoOverrides {
  uint64_t kernarg_segment_size = 96;
  uint64_t arg0_offset = 0;
  uint64_t arg0_size = 8;
  uint64_t wavefront_size = 32;
};

[[nodiscard]] std::vector<uint8_t> build_synthetic_hsaco(
    const SyntheticHsacoOverrides& ov = {}) {
  // Build MsgPack metadata matching AMDGPU Code Object v5.
  MsgPackBuilder mp;
  mp.write_map_header(2);
  mp.write_str("amdhsa.version");
  mp.write_array_header(2);
  mp.write_uint(1);
  mp.write_uint(2);

  mp.write_str("amdhsa.kernels");
  mp.write_array_header(2);

  // Kernel 0: kernel_a with global_buffer, by_value struct, 1-byte bool,
  // uint32_t scalar, and COv5 implicit hidden args.
  mp.write_map_header(10);
  mp.write_str(".name");
  mp.write_str("kernel_a");
  mp.write_str(".symbol");
  mp.write_str("kernel_a.kd");
  mp.write_str(".kernarg_segment_size");
  mp.write_uint(ov.kernarg_segment_size);
  mp.write_str(".kernarg_segment_align");
  mp.write_uint(8);
  mp.write_str(".group_segment_fixed_size");
  mp.write_uint(2048);
  mp.write_str(".private_segment_fixed_size");
  mp.write_uint(32);
  mp.write_str(".wavefront_size");
  mp.write_uint(ov.wavefront_size);
  mp.write_str(".max_flat_workgroup_size");
  mp.write_uint(256);
  mp.write_str(".sgpr_count");
  mp.write_uint(32);

  mp.write_str(".args");
  mp.write_array_header(16);
  auto write_arg = [&](std::string_view name,
                       std::string_view vkind,
                       uint64_t off,
                       uint64_t sz) {
    mp.write_map_header(4);
    mp.write_str(".name");
    mp.write_str(name);
    mp.write_str(".value_kind");
    mp.write_str(vkind);
    mp.write_str(".offset");
    mp.write_uint(off);
    mp.write_str(".size");
    mp.write_uint(sz);
  };
  write_arg("dst", "global_buffer", ov.arg0_offset, ov.arg0_size);
  write_arg("slabs", "by_value", 8, 24);
  write_arg("flag", "by_value", 32, 1);
  write_arg("n_elems", "by_value", 36, 4);
  write_arg("hidden_block_count_x", "hidden_block_count_x", 40, 4);
  write_arg("hidden_block_count_y", "hidden_block_count_y", 44, 4);
  write_arg("hidden_block_count_z", "hidden_block_count_z", 48, 4);
  write_arg("hidden_group_size_x", "hidden_group_size_x", 52, 2);
  write_arg("hidden_group_size_y", "hidden_group_size_y", 54, 2);
  write_arg("hidden_group_size_z", "hidden_group_size_z", 56, 2);
  write_arg("hidden_remainder_x", "hidden_remainder_x", 58, 2);
  write_arg("hidden_remainder_y", "hidden_remainder_y", 60, 2);
  write_arg("hidden_remainder_z", "hidden_remainder_z", 62, 2);
  write_arg("hidden_global_offset_x", "hidden_global_offset_x", 64, 8);
  write_arg("hidden_grid_dims", "hidden_grid_dims", 72, 2);
  write_arg("hidden_shared_base", "hidden_shared_base", 76, 4);

  // Kernel 1: kernel_b (simple 1-ptr kernel).
  mp.write_map_header(7);
  mp.write_str(".name");
  mp.write_str("kernel_b");
  mp.write_str(".symbol");
  mp.write_str("kernel_b.kd");
  mp.write_str(".kernarg_segment_size");
  mp.write_uint(8);
  mp.write_str(".kernarg_segment_align");
  mp.write_uint(8);
  mp.write_str(".group_segment_fixed_size");
  mp.write_uint(0);
  mp.write_str(".wavefront_size");
  mp.write_uint(32);
  mp.write_str(".args");
  mp.write_array_header(1);
  write_arg("out", "global_buffer", 0, 8);

  // Assemble PT_NOTE payload.
  const auto& desc = mp.bytes();
  std::vector<uint8_t> note_sec;
  Elf64Nhdr nh{};
  nh.n_namesz = 7;  // "AMDGPU\0"
  nh.n_descsz = static_cast<uint32_t>(desc.size());
  nh.n_type = kNtAmdgpuMetadata;
  note_sec.resize(sizeof(nh));
  std::memcpy(note_sec.data(), &nh, sizeof(nh));
  const char owner[8] = {'A', 'M', 'D', 'G', 'P', 'U', '\0', '\0'};
  note_sec.insert(note_sec.end(), owner, owner + 8);
  note_sec.insert(note_sec.end(), desc.begin(), desc.end());
  while ((note_sec.size() % 4u) != 0u) note_sec.push_back(0u);

  // Construct .rodata (128 bytes at vaddr 0x1000) and .text (64 bytes at vaddr 0x2000).
  std::vector<uint8_t> rodata(128u, 0u);
  rodata[0] = 0xA1u;   // marker for kernel_a.kd at vaddr 0x1000
  rodata[64] = 0xB2u;  // marker for kernel_b.kd at vaddr 0x1040

  std::vector<uint8_t> text(64u, 0xCCu);
  text[0] = 0x7Eu;  // dummy ISA marker at vaddr 0x2000

  // Construct .strtab and .symtab.
  std::vector<uint8_t> strtab;
  auto add_str = [&](std::string_view s) -> uint32_t {
    const uint32_t off = static_cast<uint32_t>(strtab.size());
    strtab.insert(strtab.end(), s.begin(), s.end());
    strtab.push_back('\0');
    return off;
  };
  strtab.push_back('\0');
  const uint32_t ka_off = add_str("kernel_a.kd");
  const uint32_t kb_off = add_str("kernel_b.kd");

  std::vector<Elf64Sym> syms(3);
  syms[1].st_name = ka_off;
  syms[1].st_info = kSttObject;
  syms[1].st_shndx = 1;
  syms[1].st_value = 0x1000;
  syms[1].st_size = 64;

  syms[2].st_name = kb_off;
  syms[2].st_info = kSttObject;
  syms[2].st_shndx = 1;
  syms[2].st_value = 0x1040;
  syms[2].st_size = 64;

  // Layout ELF file offsets cleanly.
  const uint64_t phoff = sizeof(Elf64Header);
  const uint64_t note_off = 0x0400;
  const uint64_t rodata_off = 0x1000;
  const uint64_t text_off = 0x2000;
  const uint64_t symtab_off = 0x2100;
  const uint64_t strtab_off = 0x2200;
  const uint64_t shoff = 0x2300;
  const uint64_t total_size = shoff + 3 * sizeof(Elf64Shdr);

  std::vector<uint8_t> elf(total_size, 0u);

  Elf64Header eh{};
  eh.e_ident[0] = kElfMagic0;
  eh.e_ident[1] = kElfMagic1;
  eh.e_ident[2] = kElfMagic2;
  eh.e_ident[3] = kElfMagic3;
  eh.e_ident[4] = kElfClass64;
  eh.e_ident[5] = kElfData2Lsb;
  eh.e_ident[6] = kElfVersionCurrent;
  eh.e_type = 3;  // ET_DYN
  eh.e_machine = kElfMachineAmdgpu;
  eh.e_version = 1;
  eh.e_phoff = phoff;
  eh.e_shoff = shoff;
  eh.e_ehsize = sizeof(Elf64Header);
  eh.e_phentsize = sizeof(Elf64Phdr);
  eh.e_phnum = 3;
  eh.e_shentsize = sizeof(Elf64Shdr);
  eh.e_shnum = 3;
  std::memcpy(elf.data(), &eh, sizeof(eh));

  Elf64Phdr ph[3]{};
  ph[0].p_type = kPtNote;
  ph[0].p_offset = note_off;
  ph[0].p_filesz = note_sec.size();
  ph[0].p_memsz = note_sec.size();
  ph[0].p_align = 4;

  ph[1].p_type = kPtLoad;
  ph[1].p_flags = 4;  // PF_R
  ph[1].p_offset = rodata_off;
  ph[1].p_vaddr = 0x1000;
  ph[1].p_paddr = 0x1000;
  ph[1].p_filesz = rodata.size();
  ph[1].p_memsz = rodata.size();
  ph[1].p_align = 4096;

  ph[2].p_type = kPtLoad;
  ph[2].p_flags = 5;  // PF_R | PF_X
  ph[2].p_offset = text_off;
  ph[2].p_vaddr = 0x2000;
  ph[2].p_paddr = 0x2000;
  ph[2].p_filesz = text.size();
  ph[2].p_memsz = text.size();
  ph[2].p_align = 4096;
  std::memcpy(elf.data() + phoff, ph, sizeof(ph));

  std::memcpy(elf.data() + note_off, note_sec.data(), note_sec.size());
  std::memcpy(elf.data() + rodata_off, rodata.data(), rodata.size());
  std::memcpy(elf.data() + text_off, text.data(), text.size());
  std::memcpy(elf.data() + symtab_off, syms.data(), syms.size() * sizeof(Elf64Sym));
  std::memcpy(elf.data() + strtab_off, strtab.data(), strtab.size());

  Elf64Shdr sh[3]{};
  // sh[0] = null section
  sh[1].sh_type = kShtSymtab;
  sh[1].sh_offset = symtab_off;
  sh[1].sh_size = syms.size() * sizeof(Elf64Sym);
  sh[1].sh_link = 2;
  sh[1].sh_entsize = sizeof(Elf64Sym);

  sh[2].sh_type = kShtStrtab;
  sh[2].sh_offset = strtab_off;
  sh[2].sh_size = strtab.size();
  std::memcpy(elf.data() + shoff, sh, sizeof(sh));

  return elf;
}

// ---------------------------------------------------------------------------
// Mock KFD Kernel State for Host ASan+UBSan Runtime Verification
// ---------------------------------------------------------------------------

struct MockBo {
  uint64_t handle = 0;
  uint64_t va = 0;
  size_t size = 0;
  uint64_t mmap_offset = 0;
  uint32_t gpu_id = 0;
  uint32_t flags = 0;
  bool gpu_mapped = false;
};

struct MockKfdState {
  static constexpr int kKfdFd = 100;
  static constexpr int kDrmFd = 101;

  std::mutex mu;
  bool reject_ext_coherent = false;
  int fail_alloc_after = -1;
  std::align_val_t reservation_alignment{4096};
  bool require_2page_doorbell = false;
  bool force_wait_timeout = false;
  bool force_wait_fail_mem = false;
  bool runtime_enabled = false;
  uint32_t acquire_vm_ebusy_remaining = 0;
  uint32_t acquire_vm_calls = 0;
  uint32_t apertures_query_calls = 0;
  size_t last_doorbell_mmap_len = 0;
  uint64_t fault_va = 0xDEAD0000ULL;

  uint64_t next_handle = 1;
  uint64_t next_mmap_off = 0x10000000ULL;

  bool kfd_open = false;
  bool drm_open = false;
  bool vm_acquired = false;
  bool queue_created = false;
  uint32_t queue_id = 7;
  uint32_t event_id = 42;
  bool event_created = false;

  uint64_t doorbell_offset = 0x40001000ULL + 128u;  // Non-zero in-page offset!
  std::vector<uint8_t> doorbell_page = std::vector<uint8_t>(8192u, 0u);
  uint64_t event_page_offset = 0x50000000ULL;
  std::vector<uint8_t> event_page =
      std::vector<uint8_t>(kfd::kSignalEventLimit * sizeof(uint64_t), 0u);

  kfd::KfdCreateQueueArgs last_create_queue{};
  std::vector<uint64_t> doorbell_writes;
  std::map<uint64_t, MockBo> bos;
  std::map<uint64_t, size_t> va_reservations;
  std::vector<std::pair<uint64_t, size_t>> drm_mmaps;
  std::vector<std::pair<uint64_t, size_t>> drm_munmaps;
  std::vector<std::string> lifecycle_ops;
  std::vector<int> close_order;

  // Live pointers into host-allocated queue buffers so test GPU thread can inspect.
  AqlQueueControl* ctrl = nullptr;
  AqlKernelDispatchPacket* ring = nullptr;
  size_t ring_packets = 0;
  AqlSignal* active_signal = nullptr;

  [[nodiscard]] KfdSyscallOps make_ops() {
    KfdSyscallOps ops{};
    ops.open_fn = [this](const char* path, int /*flags*/, int& err_no) -> int {
      std::lock_guard<std::mutex> lk(mu);
      std::string_view p(path);
      if (p == "/dev/kfd") {
        kfd_open = true;
        err_no = 0;
        return kKfdFd;
      }
      if (p == "/dev/dri/renderD128") {
        drm_open = true;
        err_no = 0;
        return kDrmFd;
      }
      err_no = ENOENT;
      return -1;
    };
    ops.close_fn = [this](int fd, int& err_no) -> int {
      std::lock_guard<std::mutex> lk(mu);
      err_no = 0;
      close_order.push_back(fd);
      if (fd == kKfdFd) kfd_open = false;
      if (fd == kDrmFd) drm_open = false;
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
        void* p = ::operator new(len, reservation_alignment, std::nothrow);
        if (!p) {
          err_no = ENOMEM;
          return MAP_FAILED;
        }
        std::memset(p, 0, len);
        va_reservations[reinterpret_cast<uint64_t>(p)] = len;
        return p;
      }
      if (fd == kDrmFd && flags == MAP_SHARED && addr == nullptr) {
        for (const auto& [id, bo] : bos) {
          if (id && bo.gpu_mapped && bo.mmap_offset == offset && bo.size == len) {
            void* p = ::operator new(len, reservation_alignment, std::nothrow);
            if (!p) { err_no = ENOMEM; return MAP_FAILED; }
            va_reservations[reinterpret_cast<uint64_t>(p)] = len;
            return p;
          }
        }
        err_no = EINVAL;
        return MAP_FAILED;
      }
      if (fd == kDrmFd && (flags & MAP_FIXED) != 0 && addr != nullptr) {
        const uint64_t va = reinterpret_cast<uint64_t>(addr);
        drm_mmaps.emplace_back(va, len);
        // Check that AQL ring never passes 2x size in a single mmap.
        for (const auto& [h, bo] : bos) {
          (void)h;
          if ((bo.flags & kfd::kAllocMemFlagAqlQueueMem) != 0u &&
              bo.mmap_offset == offset) {
            assert(len == bo.size / 2u);
          }
        }
        return addr;
      }
      if (fd == kKfdFd) {
        if (offset == (doorbell_offset & ~0xFFFull)) {
          if (require_2page_doorbell && len < 8192u) {
            err_no = EINVAL;
            return MAP_FAILED;
          }
          assert(len == 4096u || len == 8192u);
          last_doorbell_mmap_len = len;
          return doorbell_page.data();
        }
        if (offset == event_page_offset) {
          assert(len == kfd::kSignalEventLimit * sizeof(uint64_t));
          return event_page.data();
        }
      }
      err_no = EINVAL;
      return MAP_FAILED;
    };
    ops.munmap_fn = [this](void* addr, size_t len, int& err_no) -> int {
      std::lock_guard<std::mutex> lk(mu);
      err_no = 0;
      if (addr == doorbell_page.data() || addr == event_page.data()) {
        return 0;
      }
      const uint64_t va = reinterpret_cast<uint64_t>(addr);
      auto it = va_reservations.find(va);
      if (it != va_reservations.end()) {
        if (len == it->second) {
          ::operator delete(addr, reservation_alignment);
          va_reservations.erase(it);
          lifecycle_ops.push_back("munmap");
          return 0;
        }
      }
      // Handle split AQL mirror munmap (first half + second half).
      drm_munmaps.emplace_back(va, len);
      for (auto vit = va_reservations.begin(); vit != va_reservations.end(); ++vit) {
        if (va == vit->first && len * 2u == vit->second) {
          return 0;
        }
        if (va == vit->first + len && len * 2u == vit->second) {
          ::operator delete(reinterpret_cast<void*>(vit->first), reservation_alignment);
          va_reservations.erase(vit);
          lifecycle_ops.push_back("munmap_aql_pair");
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
      if (req == kfd::kIocAcquireVm) {
        auto* a = static_cast<kfd::KfdAcquireVmArgs*>(arg);
        assert(a->drm_fd == static_cast<uint32_t>(kDrmFd));
        assert(a->gpu_id == 56699u);
        ++acquire_vm_calls;
        if (acquire_vm_ebusy_remaining > 0) {
          --acquire_vm_ebusy_remaining;
          err_no = EBUSY;
          return -1;
        }
        vm_acquired = true;
        return 0;
      }
      if (req == kfd::kIocGetProcessAperturesNew) {
        auto* a = static_cast<kfd::KfdGetProcessAperturesNewArgs*>(arg);
        ++apertures_query_calls;
        constexpr uint32_t kActualNodes = 1u;
        if (a->num_of_nodes == 0u) {
          a->num_of_nodes = kActualNodes;
          return 0;
        }
        if (a->num_of_nodes != kActualNodes ||
            a->kfd_process_device_apertures_ptr == 0u) {
          err_no = EINVAL;
          return -1;
        }
        auto* arr = reinterpret_cast<kfd::KfdProcessDeviceApertures*>(
            a->kfd_process_device_apertures_ptr);
        arr[0] = kfd::KfdProcessDeviceApertures{};
        arr[0].gpu_id = 56699u;
        arr[0].gpuvm_base = 0x10000ull;
        arr[0].gpuvm_limit = 0x7FFFFFFFFFFFull;
        arr[0].lds_base = 0x0001000000000000ull;
        arr[0].lds_limit = 0x00010000FFFFFFFFull;
        arr[0].scratch_base = 0x0002000000000000ull;
        arr[0].scratch_limit = 0x00020000FFFFFFFFull;
        a->num_of_nodes = kActualNodes;
        return 0;
      }
      if (req == kfd::kIocAllocMemoryOfGpu) {
        if (fail_alloc_after == 0) {
          err_no = ENOMEM;
          return -1;
        }
        if (fail_alloc_after > 0) --fail_alloc_after;
        auto* a = static_cast<kfd::KfdAllocMemoryOfGpuArgs*>(arg);
        if (reject_ext_coherent &&
            (a->flags & kfd::kAllocMemFlagExtCoherent) != 0u) {
          err_no = EINVAL;
          return -1;
        }
        MockBo bo{};
        bo.handle = next_handle++;
        bo.va = a->va_addr;
        bo.size = a->size;
        bo.mmap_offset = next_mmap_off;
        next_mmap_off += 0x1000000ull;
        bo.gpu_id = a->gpu_id;
        bo.flags = a->flags;
        bos[bo.handle] = bo;
        a->handle = bo.handle;
        a->mmap_offset = bo.mmap_offset;
        if ((bo.flags & kfd::kAllocMemFlagAqlQueueMem) != 0u) {
          ring = reinterpret_cast<AqlKernelDispatchPacket*>(bo.va);
          ring_packets = (bo.size / 2u) / sizeof(AqlKernelDispatchPacket);
        }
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
        if (it != bos.end()) {
          it->second.gpu_mapped = false;
        }
        a->n_success = a->n_devices;
        lifecycle_ops.push_back("unmap");
        return 0;
      }
      if (req == kfd::kIocFreeMemoryOfGpu) {
        auto* a = static_cast<kfd::KfdFreeMemoryOfGpuArgs*>(arg);
        bos.erase(a->handle);
        lifecycle_ops.push_back("free");
        return 0;
      }
      if (req == kfd::kIocCreateQueue) {
        auto* a = static_cast<kfd::KfdCreateQueueArgs*>(arg);
        last_create_queue = *a;
        assert(a->queue_type == kfd::kQueueTypeComputeAql);
        ctrl = reinterpret_cast<AqlQueueControl*>(
            a->read_pointer_address - offsetof(AqlQueueControl, read_dispatch_id));
        a->queue_id = queue_id;
        a->doorbell_offset = doorbell_offset;
        queue_created = true;
        return 0;
      }
      if (req == kfd::kIocDestroyQueue) {
        queue_created = false;
        return 0;
      }
      if (req == kfd::kIocCreateEvent) {
        auto* a = static_cast<kfd::KfdCreateEventArgs*>(arg);
        a->event_id = event_id;
        a->event_page_offset = event_page_offset;
        a->event_slot_index = 5u;
        event_created = true;
        return 0;
      }
      if (req == kfd::kIocDestroyEvent) {
        event_created = false;
        return 0;
      }
      if (req == kfd::kIocWaitEvents) {
        auto* a = static_cast<kfd::KfdWaitEventsArgs*>(arg);
        auto* ev = reinterpret_cast<kfd::KfdEventData*>(a->events_ptr);
        if (force_wait_fail_mem) {
          ev->memory_exception_data.va = fault_va;
          ev->memory_exception_data.ErrorType = 3u;
          a->wait_result = kfd::kWaitResultFail;
          return 0;
        }
        if (force_wait_timeout) {
          a->wait_result = kfd::kWaitResultTimeout;
          return 0;
        }
        a->wait_result = kfd::kWaitResultComplete;
        return 0;
      }
      if (req == kfd::kIocRuntimeEnable) {
        auto* a = static_cast<kfd::KfdRuntimeEnableArgs*>(arg);
        runtime_enabled = (a->mode_mask & kfd::kRuntimeEnableModeEnableMask) != 0u;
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
      n.cwsr_size = 19185664;
      n.ctl_stack_size = 16384;
      n.local_mem_size = 0;
      n.max_waves_per_simd = 16;
      n.array_count = 4;
      n.cu_per_simd_array = 10;
      n.max_engine_clk_fcompute = 2900;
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

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_uapi_and_aql_abi_layouts() {
  assert(sizeof(kfd::KfdGetVersionArgs) == 8);
  assert(sizeof(kfd::KfdCreateQueueArgs) == 96);
  assert(sizeof(kfd::KfdDestroyQueueArgs) == 8);
  assert(sizeof(kfd::KfdProcessDeviceApertures) == 56);
  assert(sizeof(kfd::KfdGetProcessAperturesNewArgs) == 16);
  assert(sizeof(kfd::KfdAcquireVmArgs) == 8);
  assert(sizeof(kfd::KfdAllocMemoryOfGpuArgs) == 40);
  assert(sizeof(kfd::KfdFreeMemoryOfGpuArgs) == 8);
  assert(sizeof(kfd::KfdMapMemoryToGpuArgs) == 24);
  assert(sizeof(kfd::KfdUnmapMemoryFromGpuArgs) == 24);
  assert(sizeof(kfd::KfdCreateEventArgs) == 32);
  assert(sizeof(kfd::KfdDestroyEventArgs) == 8);
  assert(sizeof(kfd::KfdEventData) == 48);
  assert(sizeof(kfd::KfdWaitEventsArgs) == 24);
  assert(sizeof(kfd::KfdRuntimeEnableArgs) == 16);

  assert(kfd::kIocGetVersion == 0x80084B01UL);
  assert(kfd::kIocCreateQueue == 0xC0604B02UL);
  assert(kfd::kIocDestroyQueue == 0xC0084B03UL);
  assert(kfd::kIocCreateEvent == 0xC0204B08UL);
  assert(kfd::kIocDestroyEvent == 0x40084B09UL);
  assert(kfd::kIocWaitEvents == 0xC0184B0CUL);
  assert(kfd::kIocGetProcessAperturesNew == 0xC0104B14UL);
  assert(kfd::kIocAcquireVm == 0x40084B15UL);
  assert(kfd::kIocAllocMemoryOfGpu == 0xC0284B16UL);
  assert(kfd::kIocFreeMemoryOfGpu == 0x40084B17UL);
  assert(kfd::kIocMapMemoryToGpu == 0xC0184B18UL);
  assert(kfd::kIocUnmapMemoryFromGpu == 0xC0184B19UL);
  assert(kfd::kIocRuntimeEnable == 0xC0104B25UL);

  const uint16_t hdr = make_aql_header(
      kAqlPacketTypeKernelDispatch, true, kAqlFenceScopeAgent, kAqlFenceScopeSystem);
  assert(aql_header_type(hdr) == kAqlPacketTypeKernelDispatch);
  assert(aql_header_barrier(hdr));
  assert(aql_header_acquire_scope(hdr) == kAqlFenceScopeAgent);
  assert(aql_header_release_scope(hdr) == kAqlFenceScopeSystem);
  assert(make_aql_setup(3) == 3);
}

void test_synthetic_hsaco_elf_msgpack_and_kernarg_packing() {
  const auto elf = build_synthetic_hsaco();
  ParsedHsaco parsed{};
  std::string err;
  assert(parse_hsaco_bytes(elf, parsed, err));
  assert(parsed.amdhsa_version_major == 1);
  assert(parsed.amdhsa_version_minor == 2);
  assert(parsed.base_vaddr == 0x1000);
  assert(parsed.load_image.size() == 8192);  // [0x1000, 0x3000) aligned to 4096
  assert(parsed.kernels.size() == 2);

  const auto* ka = parsed.find_kernel("kernel_a");
  const auto* kb = parsed.find_kernel("kernel_b.kd");
  assert(ka != nullptr && kb != nullptr);
  assert(parsed.find_kernel("kernel_b") == kb);
  assert(ka->kd_offset == 0x0000);
  assert(kb->kd_offset == 0x0040);
  assert(parsed.load_image[ka->kd_offset] == 0xA1u);
  assert(parsed.load_image[kb->kd_offset] == 0xB2u);
  assert(parsed.load_image[0x1000] == 0x7Eu);  // .text at 0x2000 -> offset 0x1000
  assert(ka->wavefront_size == 32);
  assert(ka->group_segment_fixed_size == 2048);
  assert(ka->private_segment_fixed_size == 32);
  assert(ka->explicit_args.size() == 4);
  assert(ka->implicit_args.size() == 12);

  std::vector<uint8_t> kbuf(ka->kernarg_segment_size, 0xFFu);
  KernargPacker packer(*ka, kbuf);
  assert(packer.push_ptr(0xCAFE000012340000ULL, err));
  TestByValueStruct st{};
  st.ptr_a = 0x1111222233334444ULL;
  st.ptr_b = 0x5555666677778888ULL;
  st.count = 99;
  st.scale = 1.5f;
  assert(packer.push(st, err));
  const bool flag_true = true;
  assert(packer.push(flag_true, err));
  const uint32_t n_elems = 4096;
  assert(packer.push(n_elems, err));
  const size_t scalar_off = packer.last_offset();
  assert(scalar_off == 36);

  HiddenKernargContext hctx{};
  hctx.group_segment_aperture_base_hi = 0x00001000u;
  hctx.global_offset_x = 128;
  hctx.remainder_x = 4;
  assert(packer.finalize(12, 3, 2, 64, 2, 1, err, hctx));

  uint64_t got_ptr = 0;
  std::memcpy(&got_ptr, kbuf.data() + 0, 8);
  assert(got_ptr == 0xCAFE000012340000ULL);
  TestByValueStruct got_st{};
  std::memcpy(&got_st, kbuf.data() + 8, sizeof(got_st));
  assert(got_st.ptr_a == st.ptr_a && got_st.count == 99 && got_st.scale == 1.5f);
  assert(kbuf[32] == 1u);
  uint32_t got_n = 0;
  std::memcpy(&got_n, kbuf.data() + 36, 4);
  assert(got_n == 4096u);

  uint32_t bc_x = 0, bc_y = 0, bc_z = 0, sh_hi = 0;
  uint16_t gs_x = 0, gs_y = 0, gs_z = 0, rem_x = 0, gdims = 0;
  uint64_t go_x = 0;
  std::memcpy(&bc_x, kbuf.data() + 40, 4);
  std::memcpy(&bc_y, kbuf.data() + 44, 4);
  std::memcpy(&bc_z, kbuf.data() + 48, 4);
  std::memcpy(&gs_x, kbuf.data() + 52, 2);
  std::memcpy(&gs_y, kbuf.data() + 54, 2);
  std::memcpy(&gs_z, kbuf.data() + 56, 2);
  std::memcpy(&rem_x, kbuf.data() + 58, 2);
  std::memcpy(&go_x, kbuf.data() + 64, 8);
  std::memcpy(&gdims, kbuf.data() + 72, 2);
  std::memcpy(&sh_hi, kbuf.data() + 76, 4);
  assert(bc_x == 12 && bc_y == 3 && bc_z == 2);
  assert(gs_x == 64 && gs_y == 2 && gs_z == 1);
  assert(rem_x == 4 && go_x == 128 && gdims == 3 && sh_hi == 0x00001000u);

  // Negative checks: wrong arg size, incomplete pack, corrupted ELF.
  KernargPacker bad_packer(*ka, kbuf);
  assert(!bad_packer.push<uint32_t>(7u, err));  // arg 0 expects 8-byte global_buffer
  assert(!bad_packer.finalize(1, 1, 1, 32, 1, 1, err));

  auto bad_elf = elf;
  bad_elf[18] = 0x3Eu;  // change e_machine away from EM_AMDGPU
  ParsedHsaco bad_out{};
  assert(!parse_hsaco_bytes(bad_elf, bad_out, err));
}

void test_banded_kv() {
  MockKfdState mock;
  // The heap-backed mock cannot munmap arbitrary padding slices.
  mock.reservation_alignment = std::align_val_t{2u << 20};
  KfdRuntimeConfig cfg{};
  cfg.queue_ring_packets = 64;
  KfdRuntime rt(cfg, mock.make_ops());
  std::string err;
  assert(rt.init(err));
  const size_t base = mock.bos.size();
  KfdBuffer k{}, v{}, idx{}, bad{};
  KvBands pool, idx_pool;
  constexpr size_t page = 4096, width = KvBands::pages_per_band;
  assert(pool.init(rt, k, v, 2, width + 1, page, err));
  assert(idx_pool.init(rt, idx, 2, width + 1, page, err, 256));
  assert(mock.bos.size() == base && pool.resident_bytes() == 0 && idx_pool.resident_bytes() == 0);
  {
    KvBands flat;
    KfdBuffer keys{}, values{};
    assert(flat.init(rt, keys, values, 1, 8, page, err, 4));
    assert(!flat.page_alias(0, 0, err));
    assert(flat.acquire(0, err) && flat.acquire(1, err));
    auto* ptr = flat.page_alias(0, 0, err);
    assert(ptr && ptr != reinterpret_cast<uint8_t*>(keys.va));
    assert(flat.page_alias(1, 0, err) == ptr + page);
    assert(flat.page_alias(0, 1, err) != ptr);
    assert(!flat.page_alias(0, 2, err));
    flat.release(0);
    assert(flat.resident_bytes() == 8 * page);
    flat.release(1);
    assert(!flat.page_alias(0, 0, err) && flat.resident_bytes() == 0);
    flat.shutdown();
    rt.free_buffer(keys);
    rt.free_buffer(values);
  }
  assert(pool.reserved_bytes() == 4 * (width + 1) * page);
  {
    // 28 short callers, then a 34k caller, then all short again.
    // Model the execution owner's warm reference independently of slots.
    KvBands warm;
    KfdBuffer keys{}, values{};
    assert(warm.init(rt, keys, values, 2, width * 2, page, err));
    assert(warm.acquire(0, err));
    const auto first_handle_after_start = mock.next_handle;
    constexpr int short_pages = 28 * 4;
    for (int pass = 0; pass < 3; ++pass) {
      for (int p = 0; p < short_pages; ++p) assert(warm.acquire(p, err));
      for (int p = 0; p < short_pages; ++p) warm.release(p);
    }
    assert(mock.next_handle == first_handle_after_start);
    for (int p = 0; p < 535; ++p) assert(warm.acquire(p, err));
    assert(warm.resident_bytes() == 8 * width * page);
    for (int p = 0; p < 535; ++p) warm.release(p);
    assert(warm.resident_bytes() == 4 * width * page);
    warm.shutdown();
    rt.free_buffer(keys);
    rt.free_buffer(values);
    assert(mock.bos.size() == base);
  }
  assert(idx_pool.reserved_bytes() == 2 * (width + 1) * page);
  {
    // Band-aligned sub-4K scale planes (1024 B/page x 512 pages = 512 KiB/band)
    // require pages to be a multiple of band_pages so every offset stays 4K-aligned.
    KvBands scale_pool;
    KfdBuffer sk{}, sv{};
    assert(!scale_pool.init(rt, sk, sv, 2, width + 1, 1024, err));
    assert(scale_pool.init(rt, sk, sv, 2, width * 2, 1024, err));
    assert(scale_pool.resident_bytes() == 0);
    assert(scale_pool.reserved_bytes() == 4 * width * 2 * 1024);
    assert(scale_pool.acquire(0, err));
    assert(scale_pool.resident_bytes() == 4 * width * 1024);
    assert(scale_pool.acquire(width, err));
    assert(scale_pool.resident_bytes() == 4 * width * 2 * 1024);
    scale_pool.release(0);
    scale_pool.release(width);
    assert(scale_pool.resident_bytes() == 0);
    scale_pool.shutdown();
    rt.free_buffer(sk);
    rt.free_buffer(sv);
    assert(mock.bos.size() == base);
  }
  assert(!rt.back_gpu_range(k, 1, page, bad, err));
  assert(!rt.back_gpu_range(k, k.size, page, bad, err));
  assert(!pool.acquire(width + 1, err));
  const auto kva = k.va, vva = v.va, iva = idx.va;
  assert(pool.acquire(0, err) && pool.acquire(width - 1, err));
  assert(mock.bos.size() == base + 4 && pool.resident_bytes() == 4 * width * page);
  assert(idx_pool.acquire(0, err));
  assert(mock.bos.size() == base + 6 && idx_pool.resident_bytes() == 2 * 256 * page);
  mock.fail_alloc_after = 2;
  assert(!pool.acquire(width, err));
  assert(mock.bos.size() == base + 6 && pool.resident_bytes() == 4 * width * page);
  mock.fail_alloc_after = -1;
  assert(pool.acquire(width, err));
  assert(pool.resident_bytes() == 4 * (width + 1) * page);
  pool.release(0);
  assert(mock.bos.size() == base + 10);
  pool.release(width - 1);
  assert(pool.resident_bytes() == 4 * page);
  idx_pool.release(0);
  assert(idx_pool.resident_bytes() == 0);
  assert(pool.acquire(0, err));
  assert(k.va == kva && v.va == vva && idx.va == iva);
  idx_pool.shutdown();
  pool.shutdown();
  assert(mock.bos.size() == base && pool.resident_bytes() == 0 && idx_pool.resident_bytes() == 0);
  rt.free_buffer(idx);
  rt.free_buffer(k);
  rt.free_buffer(v);
  rt.shutdown();
  assert(mock.bos.empty() && mock.va_reservations.empty());
}

void test_mock_kfd_init_aql_mirror_cwsr_and_ext_coherent_fallback() {
  {
    MockKfdState limited;
    KfdRuntimeConfig cfg{};
    cfg.host_reserve_bytes = UINT64_MAX;
    cfg.probe_ext_coherent = false;
    KfdRuntime rt(cfg, limited.make_ops());
    std::string err;
    assert(!rt.init(err));
    assert(err.find("host reserve") != std::string::npos);
    assert(!limited.queue_created);
  }
  MockKfdState mock;
  mock.reject_ext_coherent = true;     // Force EXT_COHERENT probe fallback!
  mock.require_2page_doorbell = true;  // Force 4096 EINVAL -> 8192 doorbell mmap fallback!

  KfdRuntimeConfig cfg{};
  cfg.queue_ring_packets = 64;
  cfg.probe_ext_coherent = true;

  {
    KfdRuntime rt(cfg, mock.make_ops());
    std::string err;
    assert(rt.init(err));
    assert(rt.is_initialized());
    assert(rt.node().gcn_arch_name() == "gfx1151");
    assert(rt.node().compute_units() == 40);
    assert(rt.kfd_version().major_version == 1);
    assert(rt.kfd_version().minor_version == 22);
    assert(!rt.ext_coherent_supported());  // Fallback verified.
    assert(mock.vm_acquired);
    assert(mock.runtime_enabled);
    assert(mock.queue_created);
    assert(!mock.event_created);  // Polling mode by default (no event stall).
    assert(mock.last_doorbell_mmap_len == 8192u);

    // Verify 2x VA mirror allocation + 2 half-sized DRM mmaps + UNCACHED|EXECUTABLE.
    const size_t ring_bytes = 64u * sizeof(AqlKernelDispatchPacket);
    assert(rt.ring_buffer().size == ring_bytes);
    assert(rt.ring_buffer().va_size == ring_bytes * 2u);
    assert((rt.ring_buffer().flags & kfd::kAllocMemFlagAqlQueueMem) != 0u);
    assert((rt.ring_buffer().flags & kfd::kAllocMemFlagUncached) != 0u);
    assert((rt.ring_buffer().flags & kfd::kAllocMemFlagExecutable) != 0u);
    assert(mock.last_create_queue.ring_size == ring_bytes);
    assert(mock.drm_mmaps.size() >= 2u);
    int aql_half_maps = 0;
    for (const auto& [addr, len] : mock.drm_mmaps) {
      if ((addr == rt.ring_buffer().va || addr == rt.ring_buffer().va + ring_bytes) &&
          len == ring_bytes) {
        ++aql_half_maps;
      }
    }
    assert(aql_half_maps == 2);

    // Verify EOP buffer uses VRAM | WRITABLE | EXECUTABLE | NO_SUBSTITUTE without CPU map.
    assert((rt.eop_buffer().flags & kfd::kAllocMemFlagVram) != 0u);
    assert((rt.eop_buffer().flags & kfd::kAllocMemFlagWritable) != 0u);
    assert((rt.eop_buffer().flags & kfd::kAllocMemFlagExecutable) != 0u);
    assert((rt.eop_buffer().flags & kfd::kAllocMemFlagNoSubstitute) != 0u);
    assert(!rt.eop_buffer().cpu_mapped);

    // Verify CWSR has EXECUTABLE + CPU RW mapping and extra ctl_stack headroom.
    assert((rt.cwsr_buffer().flags & kfd::kAllocMemFlagExecutable) != 0u);
    assert(rt.cwsr_buffer().cpu_mapped);
    assert(rt.cwsr_buffer().size >= 19185664u + 40960u);
    assert(mock.last_create_queue.ctx_save_restore_size == 19185664u);
    assert(mock.last_create_queue.ctl_stack_size == 16384u);

    // Verify signal block defaults to polling (event_id == 0, event_mailbox_ptr == 0).
    assert(rt.batch_signal() != nullptr);
    assert(rt.batch_signal()->event_id == 0u);
    assert(rt.batch_signal()->event_mailbox_ptr == 0ull);

    // Verify .hsaco module loading into EXECUTABLE BO.
    const auto elf = build_synthetic_hsaco();
    HsacoModule mod{};
    assert(rt.load_hsaco_bytes(elf, mod, err));
    assert((mod.code_bo.flags & kfd::kAllocMemFlagExecutable) != 0u);
    const auto* ka = mod.find_kernel("kernel_a");
    assert(ka != nullptr);
    assert(mod.kernel_object(*ka) == mod.code_bo.va + ka->kd_offset);
    rt.unload_hsaco(mod);

    mock.lifecycle_ops.clear();
    rt.shutdown();
    assert(!rt.is_initialized());
    assert(!mock.runtime_enabled);
  }

  // Verify zero leaked BOs or VA reservations and unmap -> munmap -> free order.
  assert(mock.bos.empty());
  assert(mock.va_reservations.empty());
  assert(!mock.kfd_open && !mock.drm_open);
  assert(mock.lifecycle_ops.size() >= 3u);
  assert(mock.lifecycle_ops[0] == "unmap");
}

void test_ring_wraparound_backpressure_fence_scopes_and_prebaked_burst() {
  MockKfdState mock;
  KfdRuntimeConfig cfg{};
  cfg.queue_ring_packets = 16;  // Small 16-slot ring to exercise wraparound & backpressure
  cfg.spin_timeout_us = 100;
  cfg.wait_timeout_ms = 200;
  cfg.max_wait_total_ms = 2000;

  KfdRuntime rt(cfg, mock.make_ops());
  std::string err;
  assert(rt.init(err));
  assert(rt.ext_coherent_supported());

  const auto elf = build_synthetic_hsaco();
  HsacoModule mod{};
  assert(rt.load_hsaco_bytes(elf, mod, err));
  const auto* ka = mod.find_kernel("kernel_a");
  assert(ka != nullptr);

  // Build PrebakedAqlSequence with 10 dispatches using owned coherent kernarg slab.
  PrebakedAqlSequence seq{};
  const size_t stride = 256u;
  assert(rt.alloc_coherent_uma(10u * stride, 256u, seq.owned_kernarg_slab, err));
  seq.bind_owned_slab();

  size_t patch_offset = 0;
  for (size_t i = 0; i < 10u; ++i) {
    const size_t k_off = i * stride;
    std::span<uint8_t> dst(seq.slab_host_ptr + k_off, ka->kernarg_segment_size);
    KernargPacker packer(*ka, dst);
    assert(packer.push_ptr(0x10000000ULL + i * 64u, err));
    TestByValueStruct st{0xAAAULL, 0xBBBULL, static_cast<uint32_t>(i), 2.0f};
    assert(packer.push(st, err));
    assert(packer.push(true, err));
    assert(packer.push(static_cast<uint32_t>(100 + i), err));
    if (i == 0) patch_offset = k_off + packer.last_offset();
    assert(packer.finalize(4, 1, 1, 32, 1, 1, err, rt.hidden_kernarg_context()));

    PrebakedDispatch pd{};
    assert(rt.make_dispatch_packet(
        mod, *ka, seq.slab_dev_va + k_off, 4, 1, 1, 32, 1, 1, pd.packet, err));
    pd.kernarg_offset = k_off;
    pd.kernarg_size = ka->kernarg_segment_size;
    seq.dispatches.push_back(pd);
  }
  assert(seq.finalize_fence_scopes(rt.batch_signal_va(), err));

  // Verify GFX11 burst fence scopes before submission.
  assert(aql_header_acquire_scope(seq.dispatches[0].packet.header) == kAqlFenceScopeSystem);
  assert(aql_header_release_scope(seq.dispatches[0].packet.header) == kAqlFenceScopeAgent);
  assert(seq.dispatches[0].packet.completion_signal == 0);
  for (size_t i = 1; i <= 8; ++i) {
    assert(aql_header_barrier(seq.dispatches[i].packet.header));
    assert(aql_header_acquire_scope(seq.dispatches[i].packet.header) == kAqlFenceScopeAgent);
    assert(aql_header_release_scope(seq.dispatches[i].packet.header) == kAqlFenceScopeAgent);
    assert(seq.dispatches[i].packet.completion_signal == 0);
  }
  assert(aql_header_barrier(seq.dispatches[9].packet.header));
  assert(aql_header_acquire_scope(seq.dispatches[9].packet.header) == kAqlFenceScopeAgent);
  assert(aql_header_release_scope(seq.dispatches[9].packet.header) == kAqlFenceScopeSystem);
  assert(seq.dispatches[9].packet.completion_signal == rt.batch_signal_va());

  // Mock GPU consumer thread watching doorbell & write_dispatch_id.
  volatile uint64_t* doorbell_va = reinterpret_cast<volatile uint64_t*>(
      mock.doorbell_page.data() + (mock.doorbell_offset & 0xFFFull));
  std::atomic<bool> stop_gpu{false};
  std::vector<uint64_t> observed_doorbells;
  std::vector<uint32_t> observed_patched_n;
  std::thread gpu_thread([&]() {
    uint64_t last_rptr = 0;
    while (!stop_gpu.load(std::memory_order_acquire)) {
      const uint64_t wptr =
          __atomic_load_n(&mock.ctrl->write_dispatch_id, __ATOMIC_ACQUIRE);
      if (wptr > last_rptr) {
        // Delay slightly on burst 2 to force host ring backpressure!
        if (last_rptr == 10u) {
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        const uint64_t db_seen =
            __atomic_load_n(const_cast<uint64_t*>(doorbell_va), __ATOMIC_ACQUIRE);
        observed_doorbells.push_back(db_seen);

        for (uint64_t idx = last_rptr; idx < wptr; ++idx) {
          const size_t slot = static_cast<size_t>(idx & 15u);
          const auto& pkt = mock.ring[slot];
          const uint8_t ptype = aql_header_type(pkt.header);
          assert(ptype == kAqlPacketTypeKernelDispatch ||
                 ptype == kAqlPacketTypeBarrierAnd);
          if (ptype == kAqlPacketTypeKernelDispatch && idx < 30u && (idx % 10u) == 0u) {
            uint32_t n_val = 0;
            std::memcpy(&n_val,
                        reinterpret_cast<const uint8_t*>(pkt.kernarg_address) + 36u,
                        4u);
            observed_patched_n.push_back(n_val);
          }
          if (pkt.completion_signal != 0) {
            auto* sig = reinterpret_cast<AqlSignal*>(pkt.completion_signal);
            sig->start_ts = 1000;
            sig->end_ts = 2500;
            __atomic_store_n(&sig->value, int64_t{0}, __ATOMIC_RELEASE);
          }
        }
        last_rptr = wptr;
        __atomic_store_n(&mock.ctrl->read_dispatch_id, last_rptr, __ATOMIC_RELEASE);
      } else {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
    }
  });

  // Execute 3 bursts of 10 dispatches -> 30 total packets across 16-slot ring!
  for (uint32_t iter = 0; iter < 3u; ++iter) {
    assert(seq.patch_scalar<uint32_t>(patch_offset, 777u + iter));
    assert(rt.submit_prebaked(seq, true, err));
    assert(rt.last_dispatch_duration_ticks() == 1500u);
  }

  // Test non-blocking single dispatch followed by BARRIER_AND synchronize().
  assert(rt.submit_single_dispatch(
      mod, *ka, seq.slab_dev_va, 2, 1, 1, 32, 1, 1, false, err));
  assert(rt.synchronize(err));

  stop_gpu.store(true, std::memory_order_release);
  gpu_thread.join();

  // Verify single doorbell write per burst with value == new_wptr - 1.
  assert(observed_doorbells.size() >= 3u);
  assert(observed_doorbells[0] == 9u);   // 10 - 1
  assert(observed_doorbells[1] == 19u);  // 20 - 1
  assert(observed_doorbells[2] == 29u);  // 30 - 1
  assert(observed_patched_n == (std::vector<uint32_t>{777u, 778u, 779u}));
  assert(rt.write_dispatch_id() == 32u);
  assert(rt.read_dispatch_id() == 32u);

  rt.free_buffer(seq.owned_kernarg_slab);
  rt.unload_hsaco(mod);
  rt.shutdown();
}

void test_bounded_wait_timeout_and_gpu_fault_propagation() {
  // 1. Default atomic polling timeout propagation (use_kfd_events == false).
  {
    MockKfdState mock;
    KfdRuntimeConfig cfg{};
    cfg.queue_ring_packets = 16;
    cfg.use_kfd_events = false;
    cfg.spin_timeout_us = 10;
    cfg.max_wait_total_ms = 15;

    KfdRuntime rt(cfg, mock.make_ops());
    std::string err;
    assert(rt.init(err));

    AqlKernelDispatchPacket pkt{};
    pkt.kernel_object = 0x1000;
    assert(!rt.submit_raw_burst(
        std::span<AqlKernelDispatchPacket>(&pkt, 1u), true, err));
    assert(err.find("timeout") != std::string::npos);
    rt.shutdown();
  }

  // 2. KFD WAIT_EVENTS timeout propagation (use_kfd_events == true).
  {
    MockKfdState mock;
    mock.force_wait_timeout = true;
    KfdRuntimeConfig cfg{};
    cfg.queue_ring_packets = 16;
    cfg.use_kfd_events = true;
    cfg.spin_timeout_us = 10;
    cfg.wait_timeout_ms = 2;
    cfg.max_wait_total_ms = 20;

    KfdRuntime rt(cfg, mock.make_ops());
    std::string err;
    assert(rt.init(err));
    assert(mock.event_created);
    assert(rt.batch_signal()->event_id == mock.event_id);
    assert(rt.batch_signal()->event_mailbox_ptr ==
           reinterpret_cast<uint64_t>(mock.event_page.data()) + 5u * sizeof(uint64_t));

    AqlKernelDispatchPacket pkt{};
    pkt.kernel_object = 0x1000;
    assert(!rt.submit_raw_burst(
        std::span<AqlKernelDispatchPacket>(&pkt, 1u), true, err));
    assert(err.find("timeout") != std::string::npos);
    rt.shutdown();
  }

  // 3. GPU memory fault propagation (use_kfd_events == true).
  {
    MockKfdState mock;
    mock.force_wait_fail_mem = true;
    mock.fault_va = 0xCAFEBABE0000ULL;
    KfdRuntimeConfig cfg{};
    cfg.queue_ring_packets = 16;
    cfg.use_kfd_events = true;
    cfg.spin_timeout_us = 10;
    cfg.wait_timeout_ms = 2;
    cfg.max_wait_total_ms = 500;

    KfdRuntime rt(cfg, mock.make_ops());
    std::string err;
    assert(rt.init(err));

    AqlKernelDispatchPacket pkt{};
    pkt.kernel_object = 0x1000;
    assert(!rt.submit_raw_burst(
        std::span<AqlKernelDispatchPacket>(&pkt, 1u), true, err));
    assert(err.find("FAIL") != std::string::npos);
    assert(err.find("cafebabe0000") != std::string::npos);
    rt.shutdown();
  }
}

void test_reinit_acquire_vm_ebusy_retry_and_two_step_apertures() {
  // 1. Same-process shutdown -> immediate re-init hitting EBUSY on ACQUIRE_VM.
  {
    MockKfdState mock;
    KfdRuntimeConfig cfg{};
    cfg.queue_ring_packets = 16;
    cfg.probe_ext_coherent = false;

    auto ops = mock.make_ops();
    // Avoid wall-clock waits during unit test.
    ops.sleep_us_fn = [](uint32_t) {};

    KfdRuntime rt(cfg, ops);
    std::string err;
    assert(rt.init(err));
    assert(mock.acquire_vm_calls == 1u);
    assert(mock.apertures_query_calls == 2u);
    assert(rt.apertures().gpuvm_base == 0x10000ull);
    assert(rt.apertures().gpuvm_limit == 0x7FFFFFFFFFFFull);
    rt.shutdown();

    // Verify kfd_fd_ closed before drm_fd_.
    assert(mock.close_order.size() == 2u);
    assert(mock.close_order[0] == MockKfdState::kKfdFd);
    assert(mock.close_order[1] == MockKfdState::kDrmFd);

    // Simulate kernel SRCU teardown holding VM busy for 3 calls on immediate re-init.
    mock.acquire_vm_ebusy_remaining = 3u;
    assert(rt.init(err));
    assert(mock.acquire_vm_calls == 5u);  // 1 + (3 EBUSY + 1 success)
    assert(mock.apertures_query_calls == 4u);
    rt.shutdown();

    assert(mock.close_order.size() == 4u);
    assert(mock.close_order[2] == MockKfdState::kKfdFd);
    assert(mock.close_order[3] == MockKfdState::kDrmFd);
    assert(mock.bos.empty());
    assert(mock.va_reservations.empty());
  }

  // 2. Persistent EBUSY beyond retry deadline fails cleanly and cleans up FDs.
  {
    MockKfdState mock;
    mock.acquire_vm_ebusy_remaining = 1000u;
    uint64_t fake_now_ns = 0;
    auto ops = mock.make_ops();
    ops.now_ns_fn = [&]() { return fake_now_ns; };
    ops.sleep_us_fn = [&](uint32_t us) {
      fake_now_ns += static_cast<uint64_t>(us) * 100000ull;  // Fast-forward clock
    };

    KfdRuntimeConfig cfg{};
    cfg.queue_ring_packets = 16;
    KfdRuntime rt(cfg, ops);
    std::string err;
    assert(!rt.init(err));
    assert(err.find("AMDKFD_IOC_ACQUIRE_VM failed") != std::string::npos);
    assert(!mock.kfd_open && !mock.drm_open);
    assert(mock.close_order ==
           (std::vector<int>{MockKfdState::kKfdFd, MockKfdState::kDrmFd}));
  }
}

void test_gate2_edge_case_regressions() {
  std::string err;

  // 1. Reject uint64_t > UINT32_MAX truncation in kernarg_segment_size / offset / size.
  {
    SyntheticHsacoOverrides ov{};
    ov.kernarg_segment_size = 0x100000060ULL;
    ParsedHsaco out{};
    assert(!parse_hsaco_bytes(build_synthetic_hsaco(ov), out, err));
  }
  {
    SyntheticHsacoOverrides ov{};
    ov.arg0_offset = 0x100000000ULL;
    ParsedHsaco out{};
    assert(!parse_hsaco_bytes(build_synthetic_hsaco(ov), out, err));
  }
  {
    SyntheticHsacoOverrides ov{};
    ov.arg0_size = 0x100000008ULL;
    ParsedHsaco out{};
    assert(!parse_hsaco_bytes(build_synthetic_hsaco(ov), out, err));
  }

  // 2. Reject wavefront_size != 32.
  {
    SyntheticHsacoOverrides ov{};
    ov.wavefront_size = 64;
    ParsedHsaco out{};
    assert(!parse_hsaco_bytes(build_synthetic_hsaco(ov), out, err));
    assert(err.find("wavefront_size") != std::string::npos);
  }

  // 3. Reject KernargPacker::push_raw(nullptr, size > 0, err).
  {
    ParsedHsaco parsed{};
    assert(parse_hsaco_bytes(build_synthetic_hsaco(), parsed, err));
    const auto* ka = parsed.find_kernel("kernel_a");
    assert(ka != nullptr);
    std::vector<uint8_t> kbuf(ka->kernarg_segment_size, 0u);
    KernargPacker packer(*ka, kbuf);
    assert(!packer.push_raw(nullptr, 8u, err));
    assert(err.find("Null data pointer") != std::string::npos);
  }

  // 4. submit_prebaked(..., wait_completion=false) must clear terminal completion_signal.
  {
    MockKfdState mock;
    KfdRuntimeConfig cfg{};
    cfg.queue_ring_packets = 16;
    cfg.probe_ext_coherent = false;
    KfdRuntime rt(cfg, mock.make_ops());
    assert(rt.init(err));

    HsacoModule mod{};
    assert(rt.load_hsaco_bytes(build_synthetic_hsaco(), mod, err));
    const auto* kb = mod.find_kernel("kernel_b");
    assert(kb != nullptr);

    PrebakedAqlSequence seq{};
    assert(rt.alloc_coherent_uma(256u, 256u, seq.owned_kernarg_slab, err));
    seq.bind_owned_slab();

    PrebakedDispatch pd{};
    assert(rt.make_dispatch_packet(
        mod, *kb, seq.slab_dev_va, 1, 1, 1, 32, 1, 1, pd.packet, err));
    seq.dispatches.push_back(pd);
    assert(seq.finalize_fence_scopes(rt.batch_signal_va(), err));
    assert(seq.dispatches[0].packet.completion_signal == rt.batch_signal_va());

    std::atomic<bool> stop_gpu{false};
    std::vector<uint64_t> observed_signals;
    std::thread gpu_thread([&]() {
      uint64_t last_rptr = 0;
      while (!stop_gpu.load(std::memory_order_acquire)) {
        const uint64_t wptr =
            __atomic_load_n(&mock.ctrl->write_dispatch_id, __ATOMIC_ACQUIRE);
        if (wptr > last_rptr) {
          for (uint64_t idx = last_rptr; idx < wptr; ++idx) {
            const auto& pkt = mock.ring[idx & 15u];
            observed_signals.push_back(pkt.completion_signal);
            if (pkt.completion_signal != 0) {
              auto* sig = reinterpret_cast<AqlSignal*>(pkt.completion_signal);
              __atomic_store_n(&sig->value, int64_t{0}, __ATOMIC_RELEASE);
            }
          }
          last_rptr = wptr;
          __atomic_store_n(&mock.ctrl->read_dispatch_id, last_rptr, __ATOMIC_RELEASE);
        } else {
          std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
      }
    });

    assert(rt.submit_prebaked(seq, /*wait_completion=*/false, err));
    assert(seq.dispatches[0].packet.completion_signal == rt.batch_signal_va());
    assert(rt.synchronize(err));

    stop_gpu.store(true, std::memory_order_release);
    gpu_thread.join();

    assert(observed_signals.size() == 2u);
    assert(observed_signals[0] == 0ull);
    assert(observed_signals[1] == rt.batch_signal_va());

    rt.free_buffer(seq.owned_kernarg_slab);
    rt.unload_hsaco(mod);
    rt.shutdown();
  }
}

void test_catalyst_gov_telemetry() {
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "annul_catalyst_gov_test_sysfs";
  std::error_code ec;
  fs::remove_all(root, ec);

  // Missing sysfs root degrades gracefully.
  {
    CatalystGov gov(root.string());
    assert(!gov.available());
    const auto s = gov.sample();
    assert(!s.valid);
    assert(!CatalystGov::is_clock_decayed(s));
    assert(CatalystGov::format_sample(s) == "CATALYST_GOV unavailable=1");
  }

  // Synthetic Strix Halo DRM + hwmon tree.
  const fs::path dev_dir = root / "card0" / "device";
  const fs::path hw_dir = dev_dir / "hwmon" / "hwmon1";
  fs::create_directories(hw_dir);
  auto write_txt = [](const fs::path& p, const char* v) {
    std::ofstream ofs(p);
    ofs << v;
  };
  write_txt(hw_dir / "name", "amdgpu\n");
  write_txt(hw_dir / "temp1_input", "64500\n");
  write_txt(hw_dir / "power1_average", "114500000\n");
  write_txt(hw_dir / "freq1_input", "2785000000\n");
  write_txt(dev_dir / "gpu_busy_percent", "99\n");

  {
    CatalystGov gov(root.string());
    assert(gov.available());
    const auto s = gov.sample();
    assert(s.valid);
    assert(std::abs(s.temp_c - 64.5) < 1e-6);
    assert(std::abs(s.power_w - 114.5) < 1e-6);
    assert(s.sclk_mhz == 2785);
    assert(s.gpu_busy_pct == 99);
    assert(!CatalystGov::is_clock_decayed(s));
    const std::string fmt = CatalystGov::format_sample(s);
    assert(fmt.find("temp_c=64.5") != std::string::npos);
    assert(fmt.find("power_w=114.5") != std::string::npos);
    assert(fmt.find("sclk_mhz=2785") != std::string::npos);
    assert(fmt.find("busy_pct=99") != std::string::npos);

    write_txt(hw_dir / "freq1_input", "600000000\n");
    const auto s_idle = gov.sample();
    assert(s_idle.valid && s_idle.sclk_mhz == 600);
    assert(CatalystGov::is_clock_decayed(s_idle));
  }

  fs::remove_all(root, ec);
}

void test_discrete_vram_private_flags_and_chained_agent_fences() {
  using namespace kps::keel::catalyst;
  // 1. Verify DeviceLocal drops kAllocMemFlagPublic on discrete ReBAR GPUs while HostStaging stays GTT.
  KfdTopologyNode disc{};
  disc.unique_id = 0x123456789abcdef0ull;
  disc.vis_vram_bytes = 32ull << 30;
  assert(disc.is_discrete_vram());
  KfdTopologyNode apu{};
  apu.unique_id = 0ull;
  apu.vis_vram_bytes = 1ull << 30;
  apu.local_mem_size = 16ull << 30;
  assert(!apu.is_discrete_vram());
  // Non-ReBAR discrete GPU (e.g. OCuLink eGPU with 32 GiB private VRAM and 1 GiB BAR2):
  KfdTopologyNode non_rebar{};
  non_rebar.unique_id = 0x123456789abcdef1ull;
  non_rebar.vis_vram_bytes = 1ull << 30;
  non_rebar.local_mem_size = 32ull << 30;
  assert(non_rebar.is_discrete_vram());
  assert(!non_rebar.has_large_rebar());

  MockKfdState mock;
  auto ops = mock.make_ops();
  auto base_topo = ops.discover_topology_fn;
  ops.discover_topology_fn = [base_topo, disc](std::string& e) -> std::vector<KfdTopologyNode> {
    auto nodes = base_topo(e);
    for (auto& n : nodes) {
      n.gfx_target_version = 120001;
      n.unique_id = disc.unique_id;
      n.vis_vram_bytes = disc.vis_vram_bytes;
    }
    return nodes;
  };
  KfdRuntimeConfig cfg{};
  cfg.probe_ext_coherent = false;
  KfdRuntime rt(cfg, ops);
  std::string err;
  assert(rt.init(err));
  assert(rt.is_discrete_vram());

  const uint32_t dev_flags = rt.flags_for_kind(KfdMemKind::DeviceLocal);
  assert((dev_flags & kfd::kAllocMemFlagVram) != 0u);
  assert((dev_flags & kfd::kAllocMemFlagWritable) != 0u);
  assert((dev_flags & kfd::kAllocMemFlagPublic) == 0u);

  const uint32_t host_flags = rt.flags_for_kind(KfdMemKind::HostStaging);
  assert((host_flags & kfd::kAllocMemFlagGtt) != 0u);
  assert((host_flags & kfd::kAllocMemFlagPublic) != 0u);
  assert((host_flags & kfd::kAllocMemFlagVram) == 0u);

  KfdBuffer dev_bo{};
  assert(rt.alloc_device_local(4096u, 4096u, dev_bo, err));
  assert(dev_bo.valid() && dev_bo.gpu_mapped && !dev_bo.cpu_mapped && dev_bo.cpu_ptr == nullptr);
  assert((dev_bo.flags & kfd::kAllocMemFlagPublic) == 0u);
  rt.free_buffer(dev_bo);

  KfdBuffer host_bo{};
  assert(rt.alloc_host_staging(4096u, 4096u, host_bo, err));
  assert(host_bo.valid() && host_bo.gpu_mapped && host_bo.cpu_mapped && host_bo.cpu_ptr != nullptr);
  assert((host_bo.flags & kfd::kAllocMemFlagGtt) != 0u);
  rt.free_buffer(host_bo);
  rt.shutdown();

  // 2. Verify apply_burst_fence_scopes uses device-scope (Agent) release on non-waiting bursts
  //    and System release only when signalling host completion (terminal_signal_va != 0).
  std::vector<AqlKernelDispatchPacket> pkts(3);
  for (auto& p : pkts) p.header = make_aql_header(kAqlPacketTypeKernelDispatch, true, 0, 0);
  apply_burst_fence_scopes(pkts, 0ull);
  assert(((pkts[0].header >> 9u) & 3u) == kAqlFenceScopeSystem);
  assert(((pkts[0].header >> 11u) & 3u) == kAqlFenceScopeAgent);
  assert(((pkts[1].header >> 9u) & 3u) == kAqlFenceScopeAgent);
  assert(((pkts[1].header >> 11u) & 3u) == kAqlFenceScopeAgent);
  assert(((pkts[2].header >> 9u) & 3u) == kAqlFenceScopeAgent);
  assert(((pkts[2].header >> 11u) & 3u) == kAqlFenceScopeAgent);

  apply_burst_fence_scopes(pkts, 0x1000ull);
  assert(((pkts[2].header >> 11u) & 3u) == kAqlFenceScopeSystem);
  assert(pkts[2].completion_signal == 0x1000ull);
}

void test_vis_vram_scratch_budget_and_fallback() {
  using namespace kps::keel::catalyst;

  // Helper: create a MockKfdState with synthetic virtual-only VA reservations for
  // multi-hundred-MiB allocations so we can test exact BAR budgets without real RAM cost.
  auto make_budget_rt = [](MockKfdState& mock, uint64_t vis_vram, uint64_t local_mem,
                           bool* reject_public_vram, bool* synth_large_va) -> KfdSyscallOps {
    auto ops = mock.make_ops();
    auto base_topo = ops.discover_topology_fn;
    ops.discover_topology_fn = [base_topo, vis_vram, local_mem](std::string& e) {
      auto nodes = base_topo(e);
      for (auto& n : nodes) {
        n.gfx_target_version = 120001;
        n.unique_id = 0x123456789abcdef2ull;
        n.vis_vram_bytes = vis_vram;
        n.local_mem_size = local_mem;
      }
      return nodes;
    };
    auto base_mmap = ops.mmap_fn;
    auto base_munmap = ops.munmap_fn;
    auto base_ioctl = ops.ioctl_fn;
    auto next_synth_va = std::make_shared<std::atomic<uint64_t>>(0x10000000000ull);
    ops.mmap_fn = [base_mmap, next_synth_va, synth_large_va](void* addr, size_t len, int prot, int flags,
                                                             int fd, off_t offset, int& err_no) -> void* {
      // Virtual-only anonymous reservation & MAP_FIXED DRM mapping for large (>= 1 MiB) test BOs
      // after init_aql_queue() finishes so CWSR/ring buffers keep real host backing.
      if (synth_large_va && *synth_large_va && fd == -1 && prot == PROT_NONE && len >= (1ull << 20)) {
        err_no = 0;
        const size_t stride = (len + (4ull << 20) - 1u) & ~((4ull << 20) - 1u);
        const uint64_t va = next_synth_va->fetch_add(stride, std::memory_order_relaxed);
        return reinterpret_cast<void*>(va);
      }
      if (fd == MockKfdState::kDrmFd && (flags & MAP_FIXED) != 0 &&
          reinterpret_cast<uint64_t>(addr) >= 0x10000000000ull) {
        err_no = 0;
        return addr;
      }
      return base_mmap(addr, len, prot, flags, fd, offset, err_no);
    };
    ops.munmap_fn = [base_munmap](void* addr, size_t len, int& err_no) -> int {
      if (reinterpret_cast<uint64_t>(addr) >= 0x10000000000ull) {
        err_no = 0;
        return 0;
      }
      return base_munmap(addr, len, err_no);
    };
    ops.ioctl_fn = [base_ioctl, reject_public_vram](int fd, unsigned long req, void* arg, int& err_no) -> int {
      if (reject_public_vram && *reject_public_vram && req == kfd::kIocAllocMemoryOfGpu) {
        auto* a = static_cast<kfd::KfdAllocMemoryOfGpuArgs*>(arg);
        if ((a->flags & (kfd::kAllocMemFlagVram | kfd::kAllocMemFlagPublic)) ==
            (kfd::kAllocMemFlagVram | kfd::kAllocMemFlagPublic)) {
          err_no = ENOMEM;
          return -1;
        }
      }
      return base_ioctl(fd, req, arg, err_no);
    };
    return ops;
  };

  // 1. Legacy 256 MiB BAR discrete GPU: budget == 0, stays on private DeviceLocal VRAM.
  {
    MockKfdState mock;
    bool reject_pub = false;
    bool synth_va = false;
    KfdRuntimeConfig cfg{};
    cfg.probe_ext_coherent = false;
    KfdRuntime rt(cfg, make_budget_rt(mock, 256ull << 20, 16ull << 30, &reject_pub, &synth_va));
    std::string err;
    assert(rt.init(err));
    synth_va = true;
    assert(rt.is_discrete_vram());
    assert(!rt.node().has_large_rebar());
    assert(rt.vis_vram_budget_bytes() == 0u);
    assert(rt.vis_vram_used_bytes() == 0u);

    KfdBuffer sc{};
    assert(rt.alloc_scratch_vram(32ull << 20, 2ull << 20, sc, err));
    assert(sc.valid() && sc.gpu_mapped && !sc.cpu_mapped && sc.cpu_ptr == nullptr);
    assert((sc.flags & kfd::kAllocMemFlagVram) != 0u);
    assert((sc.flags & kfd::kAllocMemFlagPublic) == 0u);
    assert(sc.vis_vram_charged == 0u);
    assert(rt.vis_vram_used_bytes() == 0u);
    rt.free_buffer(sc);
    rt.shutdown();
  }

  // 2. 1 GiB BAR discrete GPU: 50% (512 MiB) PUBLIC VRAM scratch budget, reclaim on free,
  //    overflow fallback to private DeviceLocal VRAM, and KFD ENOMEM budget rollback.
  {
    MockKfdState mock;
    bool reject_pub = false;
    bool synth_va = false;
    KfdRuntimeConfig cfg{};
    cfg.probe_ext_coherent = false;
    KfdRuntime rt(cfg, make_budget_rt(mock, 1ull << 30, 32ull << 30, &reject_pub, &synth_va));
    std::string err;
    assert(rt.init(err));
    synth_va = true;
    assert(rt.is_discrete_vram());
    assert(!rt.node().has_large_rebar());
    assert(rt.vis_vram_budget_bytes() == (512ull << 20));
    assert(rt.vis_vram_used_bytes() == 0u);

    // Allocate realistic sl_scratch (28 MiB) + scratch (256 MiB) + df_scratch (164 MiB) = 448 MiB <= 512 MiB.
    KfdBuffer sl{}, sc{}, df{};
    assert(rt.alloc_scratch_vram(28ull << 20, 2ull << 20, sl, err));
    assert(rt.alloc_scratch_vram(256ull << 20, 2ull << 20, sc, err));
    assert(rt.alloc_scratch_vram(164ull << 20, 2ull << 20, df, err));
    for (const auto* b : {&sl, &sc, &df}) {
      assert(b->valid() && b->gpu_mapped && b->cpu_mapped && b->cpu_ptr != nullptr);
      assert((b->flags & (kfd::kAllocMemFlagVram | kfd::kAllocMemFlagPublic)) ==
             (kfd::kAllocMemFlagVram | kfd::kAllocMemFlagPublic));
      assert(b->vis_vram_charged == b->size);
    }
    assert(rt.vis_vram_used_bytes() == ((28ull + 256ull + 164ull) << 20));

    // Overflow (128 MiB would push 448 + 128 = 576 > 512 MiB): falls back to private DeviceLocal!
    KfdBuffer over{};
    assert(rt.alloc_scratch_vram(128ull << 20, 2ull << 20, over, err));
    assert(over.valid() && over.gpu_mapped && !over.cpu_mapped && over.cpu_ptr == nullptr);
    assert((over.flags & kfd::kAllocMemFlagVram) != 0u);
    assert((over.flags & kfd::kAllocMemFlagPublic) == 0u);
    assert(over.vis_vram_charged == 0u);
    assert(rt.vis_vram_used_bytes() == ((28ull + 256ull + 164ull) << 20));
    rt.free_buffer(over);

    // Free df (164 MiB) -> budget reclaimed -> 128 MiB now fits in PUBLIC VRAM!
    rt.free_buffer(df);
    assert(rt.vis_vram_used_bytes() == ((28ull + 256ull) << 20));
    KfdBuffer reclaimed{};
    assert(rt.alloc_scratch_vram(128ull << 20, 2ull << 20, reclaimed, err));
    assert(reclaimed.valid() && reclaimed.cpu_mapped &&
           (reclaimed.flags & kfd::kAllocMemFlagPublic) != 0u);
    assert(rt.vis_vram_used_bytes() == ((28ull + 256ull + 128ull) << 20));
    rt.free_buffer(reclaimed);

    // Simulate KFD rejecting PUBLIC VRAM (ENOMEM): budget MUST roll back and fall back to DeviceLocal.
    reject_pub = true;
    const uint64_t used_before = rt.vis_vram_used_bytes();
    KfdBuffer fb{};
    assert(rt.alloc_scratch_vram(64ull << 20, 2ull << 20, fb, err));
    assert(fb.valid() && fb.gpu_mapped && !fb.cpu_mapped &&
           (fb.flags & kfd::kAllocMemFlagPublic) == 0u && fb.vis_vram_charged == 0u);
    assert(rt.vis_vram_used_bytes() == used_before);
    rt.free_buffer(fb);
    rt.free_buffer(sc);
    rt.free_buffer(sl);
    assert(rt.vis_vram_used_bytes() == 0u);
    rt.shutdown();
  }

  // 3. 32 GiB ReBAR discrete GPU with local_mem_size == 0 (KFD topology omits local_mem_size):
  //    Full 32 GiB vis_vram budget, CoherentData & scratch get PUBLIC VRAM, alloc_coherent_gtt gets GTT.
  {
    MockKfdState mock;
    bool reject_pub = false;
    bool synth_va = false;
    KfdRuntimeConfig cfg{};
    cfg.probe_ext_coherent = false;
    KfdRuntime rt(cfg, make_budget_rt(mock, 32ull << 30, 0u, &reject_pub, &synth_va));
    std::string err;
    assert(rt.init(err));
    synth_va = true;
    assert(rt.is_discrete_vram());
    assert(rt.node().has_large_rebar());
    assert(rt.vis_vram_budget_bytes() == (32ull << 30));

    KfdBuffer sc{}, coh{}, gtt{};
    assert(rt.alloc_scratch_vram(256ull << 20, 2ull << 20, sc, err));
    assert(sc.valid() && sc.cpu_mapped &&
           (sc.flags & (kfd::kAllocMemFlagVram | kfd::kAllocMemFlagPublic)) ==
               (kfd::kAllocMemFlagVram | kfd::kAllocMemFlagPublic));
    assert(rt.alloc_coherent_uma(16ull << 20, 2ull << 20, coh, err));
    assert(coh.valid() && coh.cpu_mapped &&
           (coh.flags & (kfd::kAllocMemFlagVram | kfd::kAllocMemFlagPublic)) ==
               (kfd::kAllocMemFlagVram | kfd::kAllocMemFlagPublic));
    assert(rt.vis_vram_used_bytes() == ((256ull + 16ull) << 20));

    // Explicit GTT readback must stay in GTT host RAM (not uncached PCIe BAR VRAM).
    assert(rt.alloc_coherent_gtt(4096u, 4096u, gtt, err));
    assert(gtt.valid() && gtt.cpu_mapped && (gtt.flags & kfd::kAllocMemFlagGtt) != 0u &&
           (gtt.flags & kfd::kAllocMemFlagVram) == 0u && gtt.vis_vram_charged == 0u);

    // If PUBLIC VRAM is rejected on ReBAR CoherentData, falls back cleanly to GTT (no double-retry failure).
    reject_pub = true;
    KfdBuffer coh_fb{};
    assert(rt.alloc_coherent_uma(16ull << 20, 2ull << 20, coh_fb, err));
    assert(coh_fb.valid() && coh_fb.cpu_mapped && (coh_fb.flags & kfd::kAllocMemFlagGtt) != 0u &&
           coh_fb.vis_vram_charged == 0u);
    assert(rt.vis_vram_used_bytes() == ((256ull + 16ull) << 20));

    rt.free_buffer(coh_fb);
    rt.free_buffer(gtt);
    rt.free_buffer(coh);
    rt.free_buffer(sc);
    assert(rt.vis_vram_used_bytes() == 0u);
    rt.shutdown();
  }
}

// A new queue is asked for one answer. The card that gives it is taken; one that stays silent is given up soon, with a
// line that says what to do, and not after the minutes that real work is granted.
void test_a_silent_new_queue_is_given_up_soon() {
  KfdRuntimeConfig cfg{};
  cfg.queue_ring_packets = 16;
  cfg.max_wait_total_ms = 60000;
  cfg.first_answer_ms = 50;
  const auto queue_is_up = [](MockKfdState& mock) {
    std::lock_guard<std::mutex> lk(mock.mu);
    return mock.queue_created && mock.ctrl != nullptr && mock.ring != nullptr;
  };
  {
    MockKfdState mock;
    KfdRuntime rt(cfg, mock.make_ops());
    std::thread card([&] {
      while (!queue_is_up(mock)) std::this_thread::yield();
      while (__atomic_load_n(&mock.ctrl->write_dispatch_id, __ATOMIC_ACQUIRE) == 0) std::this_thread::yield();
      while (aql_header_type(__atomic_load_n(&mock.ring[0].header, __ATOMIC_ACQUIRE)) != kAqlPacketTypeBarrierAnd) std::this_thread::yield();
      auto* done = reinterpret_cast<AqlSignal*>(mock.ring[0].completion_signal);
      __atomic_store_n(&mock.ctrl->read_dispatch_id, uint64_t{1}, __ATOMIC_RELEASE);
      __atomic_store_n(&done->value, int64_t{0}, __ATOMIC_RELEASE);
    });
    std::string err;
    const bool up = rt.init(err);
    card.join();
    assert(up && rt.is_initialized() && err.empty());
    rt.shutdown();
  }
  {
    MockKfdState mock;
    KfdRuntime rt(cfg, mock.make_ops());
    std::string err;
    const auto from = std::chrono::steady_clock::now();
    assert(!rt.init(err) && !rt.is_initialized());
    assert(std::chrono::steady_clock::now() - from < std::chrono::seconds(10));
    assert(err.find("did not answer its new queue within 50 ms: start this process again") != std::string::npos);
    assert(err.find("compute firmware") != std::string::npos);
    assert(!mock.queue_created && !mock.kfd_open && !mock.drm_open);  // nothing is left behind
  }
  std::printf("[PASS] a new queue that stays silent is given up soon, with a line that says what to do\n");
}

}  // namespace

int main() {
  test_uapi_and_aql_abi_layouts();
  test_synthetic_hsaco_elf_msgpack_and_kernarg_packing();
  test_mock_kfd_init_aql_mirror_cwsr_and_ext_coherent_fallback();
  test_banded_kv();
  test_ring_wraparound_backpressure_fence_scopes_and_prebaked_burst();
  test_bounded_wait_timeout_and_gpu_fault_propagation();
  test_reinit_acquire_vm_ebusy_retry_and_two_step_apertures();
  test_gate2_edge_case_regressions();
  test_catalyst_gov_telemetry();
  test_discrete_vram_private_flags_and_chained_agent_fences();
  test_vis_vram_scratch_budget_and_fallback();
  test_a_silent_new_queue_is_given_up_soon();
  return 0;
}
