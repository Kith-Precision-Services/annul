// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Clean-Room AMDHSA ELF64 (.hsaco) & MsgPack Metadata Loader.
//
// Parses raw elf64-amdgpu (EM_AMDGPU = 0xE0, Code Object v5) images from file
// or memory, builds the flat PT_LOAD code image, resolves kernel descriptor
// (.kd) offsets from .symtab/.dynsym, decodes PT_NOTE AMDGPU MsgPack metadata,
// and packs explicit + LLVM Code Object v5 implicit hidden kernel arguments.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace kps::keel::catalyst {

// ---------------------------------------------------------------------------
// Clean-Room ELF64 Structures & Constants
// ---------------------------------------------------------------------------

inline constexpr uint8_t kElfMagic0 = 0x7Fu;
inline constexpr uint8_t kElfMagic1 = static_cast<uint8_t>('E');
inline constexpr uint8_t kElfMagic2 = static_cast<uint8_t>('L');
inline constexpr uint8_t kElfMagic3 = static_cast<uint8_t>('F');
inline constexpr uint8_t kElfClass64 = 2u;
inline constexpr uint8_t kElfData2Lsb = 1u;
inline constexpr uint8_t kElfVersionCurrent = 1u;
inline constexpr uint16_t kElfMachineAmdgpu = 0xE0u;  // 224

inline constexpr uint32_t kPtLoad = 1u;
inline constexpr uint32_t kPtNote = 4u;

inline constexpr uint32_t kShtSymtab = 2u;
inline constexpr uint32_t kShtStrtab = 3u;
inline constexpr uint32_t kShtNote = 7u;
inline constexpr uint32_t kShtDynsym = 11u;

inline constexpr uint8_t kSttObject = 1u;
inline constexpr uint8_t kSttFunc = 2u;

inline constexpr uint32_t kNtAmdgpuMetadata = 32u;

struct Elf64Header {
  uint8_t e_ident[16];
  uint16_t e_type;
  uint16_t e_machine;
  uint32_t e_version;
  uint64_t e_entry;
  uint64_t e_phoff;
  uint64_t e_shoff;
  uint32_t e_flags;
  uint16_t e_ehsize;
  uint16_t e_phentsize;
  uint16_t e_phnum;
  uint16_t e_shentsize;
  uint16_t e_shnum;
  uint16_t e_shstrndx;
};
static_assert(sizeof(Elf64Header) == 64);

struct Elf64Phdr {
  uint32_t p_type;
  uint32_t p_flags;
  uint64_t p_offset;
  uint64_t p_vaddr;
  uint64_t p_paddr;
  uint64_t p_filesz;
  uint64_t p_memsz;
  uint64_t p_align;
};
static_assert(sizeof(Elf64Phdr) == 56);

struct Elf64Shdr {
  uint32_t sh_name;
  uint32_t sh_type;
  uint64_t sh_flags;
  uint64_t sh_addr;
  uint64_t sh_offset;
  uint64_t sh_size;
  uint32_t sh_link;
  uint32_t sh_info;
  uint64_t sh_addralign;
  uint64_t sh_entsize;
};
static_assert(sizeof(Elf64Shdr) == 64);

struct Elf64Sym {
  uint32_t st_name;
  uint8_t st_info;
  uint8_t st_other;
  uint16_t st_shndx;
  uint64_t st_value;
  uint64_t st_size;
};
static_assert(sizeof(Elf64Sym) == 24);

struct Elf64Nhdr {
  uint32_t n_namesz;
  uint32_t n_descsz;
  uint32_t n_type;
};
static_assert(sizeof(Elf64Nhdr) == 12);

// ---------------------------------------------------------------------------
// Clean-Room MsgPack Decoder
// ---------------------------------------------------------------------------

struct MsgPackValue;
using MsgPackArray = std::vector<MsgPackValue>;
using MsgPackMap = std::vector<std::pair<std::string, MsgPackValue>>;

struct MsgPackValue {
  using Storage = std::variant<
      std::monostate,
      bool,
      int64_t,
      uint64_t,
      double,
      std::string,
      std::vector<uint8_t>,
      MsgPackArray,
      MsgPackMap>;

  Storage data{};

  [[nodiscard]] bool is_null() const noexcept {
    return std::holds_alternative<std::monostate>(data);
  }
  [[nodiscard]] bool is_map() const noexcept {
    return std::holds_alternative<MsgPackMap>(data);
  }
  [[nodiscard]] bool is_array() const noexcept {
    return std::holds_alternative<MsgPackArray>(data);
  }

  [[nodiscard]] const MsgPackValue* find(std::string_view key) const noexcept {
    const auto* m = std::get_if<MsgPackMap>(&data);
    if (!m) return nullptr;
    for (const auto& [k, v] : *m) {
      if (k == key) return &v;
    }
    return nullptr;
  }

  [[nodiscard]] std::optional<std::string_view> as_string() const noexcept {
    if (const auto* s = std::get_if<std::string>(&data)) {
      return std::string_view(*s);
    }
    return std::nullopt;
  }

  [[nodiscard]] std::optional<uint64_t> as_uint() const noexcept {
    if (const auto* u = std::get_if<uint64_t>(&data)) return *u;
    if (const auto* i = std::get_if<int64_t>(&data)) {
      if (*i >= 0) return static_cast<uint64_t>(*i);
    }
    return std::nullopt;
  }

  [[nodiscard]] std::optional<int64_t> as_int() const noexcept {
    if (const auto* i = std::get_if<int64_t>(&data)) return *i;
    if (const auto* u = std::get_if<uint64_t>(&data)) {
      if (*u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return static_cast<int64_t>(*u);
      }
    }
    return std::nullopt;
  }

  [[nodiscard]] std::optional<bool> as_bool() const noexcept {
    if (const auto* b = std::get_if<bool>(&data)) return *b;
    return std::nullopt;
  }

  [[nodiscard]] const MsgPackArray* as_array() const noexcept {
    return std::get_if<MsgPackArray>(&data);
  }

  [[nodiscard]] const MsgPackMap* as_map() const noexcept {
    return std::get_if<MsgPackMap>(&data);
  }
};

namespace detail {

[[nodiscard]] constexpr uint64_t align_up_u64(uint64_t v, uint64_t align) noexcept {
  if (align <= 1u) return v;
  const uint64_t mask = align - 1u;
  return (v + mask) & ~mask;
}

class MsgPackCursor {
 public:
  explicit MsgPackCursor(std::span<const uint8_t> bytes) noexcept
      : bytes_(bytes) {}

  [[nodiscard]] bool parse(MsgPackValue& out, std::string& err, int depth = 0) {
    if (depth > 32) {
      err = "MsgPack nesting depth exceeded";
      return false;
    }
    uint8_t tag = 0;
    if (!read_u8(tag, err)) return false;

    if (tag <= 0x7Fu) {
      out.data = static_cast<uint64_t>(tag);
      return true;
    }
    if (tag >= 0xE0u) {
      out.data = static_cast<int64_t>(static_cast<int8_t>(tag));
      return true;
    }
    if ((tag & 0xF0u) == 0x80u) {
      return read_map(tag & 0x0Fu, out, err, depth);
    }
    if ((tag & 0xF0u) == 0x90u) {
      return read_array(tag & 0x0Fu, out, err, depth);
    }
    if ((tag & 0xE0u) == 0xA0u) {
      return read_str(tag & 0x1Fu, out, err);
    }

    switch (tag) {
      case 0xC0u:
        out.data = std::monostate{};
        return true;
      case 0xC2u:
        out.data = false;
        return true;
      case 0xC3u:
        out.data = true;
        return true;
      case 0xC4u: {
        uint8_t n = 0;
        return read_u8(n, err) && read_bin(n, out, err);
      }
      case 0xC5u: {
        uint16_t n = 0;
        return read_be16(n, err) && read_bin(n, out, err);
      }
      case 0xC6u: {
        uint32_t n = 0;
        return read_be32(n, err) && read_bin(n, out, err);
      }
      case 0xC7u: {
        uint8_t n = 0;
        uint8_t ext_type = 0;
        return read_u8(n, err) && read_u8(ext_type, err) && read_bin(n, out, err);
      }
      case 0xC8u: {
        uint16_t n = 0;
        uint8_t ext_type = 0;
        return read_be16(n, err) && read_u8(ext_type, err) && read_bin(n, out, err);
      }
      case 0xC9u: {
        uint32_t n = 0;
        uint8_t ext_type = 0;
        return read_be32(n, err) && read_u8(ext_type, err) && read_bin(n, out, err);
      }
      case 0xCAu: {
        uint32_t raw = 0;
        if (!read_be32(raw, err)) return false;
        float f = 0.0f;
        std::memcpy(&f, &raw, sizeof(f));
        out.data = static_cast<double>(f);
        return true;
      }
      case 0xCBu: {
        uint64_t raw = 0;
        if (!read_be64(raw, err)) return false;
        double d = 0.0;
        std::memcpy(&d, &raw, sizeof(d));
        out.data = d;
        return true;
      }
      case 0xCCu: {
        uint8_t v = 0;
        if (!read_u8(v, err)) return false;
        out.data = static_cast<uint64_t>(v);
        return true;
      }
      case 0xCDu: {
        uint16_t v = 0;
        if (!read_be16(v, err)) return false;
        out.data = static_cast<uint64_t>(v);
        return true;
      }
      case 0xCEu: {
        uint32_t v = 0;
        if (!read_be32(v, err)) return false;
        out.data = static_cast<uint64_t>(v);
        return true;
      }
      case 0xCFu: {
        uint64_t v = 0;
        if (!read_be64(v, err)) return false;
        out.data = v;
        return true;
      }
      case 0xD0u: {
        uint8_t v = 0;
        if (!read_u8(v, err)) return false;
        out.data = static_cast<int64_t>(static_cast<int8_t>(v));
        return true;
      }
      case 0xD1u: {
        uint16_t v = 0;
        if (!read_be16(v, err)) return false;
        out.data = static_cast<int64_t>(static_cast<int16_t>(v));
        return true;
      }
      case 0xD2u: {
        uint32_t v = 0;
        if (!read_be32(v, err)) return false;
        out.data = static_cast<int64_t>(static_cast<int32_t>(v));
        return true;
      }
      case 0xD3u: {
        uint64_t v = 0;
        if (!read_be64(v, err)) return false;
        out.data = static_cast<int64_t>(v);
        return true;
      }
      case 0xD4u:
      case 0xD5u:
      case 0xD6u:
      case 0xD7u:
      case 0xD8u: {
        static constexpr size_t kFixExtSizes[5] = {1u, 2u, 4u, 8u, 16u};
        uint8_t ext_type = 0;
        if (!read_u8(ext_type, err)) return false;
        return read_bin(kFixExtSizes[tag - 0xD4u], out, err);
      }
      case 0xD9u: {
        uint8_t n = 0;
        return read_u8(n, err) && read_str(n, out, err);
      }
      case 0xDAu: {
        uint16_t n = 0;
        return read_be16(n, err) && read_str(n, out, err);
      }
      case 0xDBu: {
        uint32_t n = 0;
        return read_be32(n, err) && read_str(n, out, err);
      }
      case 0xDCu: {
        uint16_t n = 0;
        return read_be16(n, err) && read_array(n, out, err, depth);
      }
      case 0xDDu: {
        uint32_t n = 0;
        return read_be32(n, err) && read_array(n, out, err, depth);
      }
      case 0xDEu: {
        uint16_t n = 0;
        return read_be16(n, err) && read_map(n, out, err, depth);
      }
      case 0xDFu: {
        uint32_t n = 0;
        return read_be32(n, err) && read_map(n, out, err, depth);
      }
      default:
        err = "Unsupported MsgPack tag";
        return false;
    }
  }

  [[nodiscard]] size_t pos() const noexcept { return pos_; }

 private:
  [[nodiscard]] bool ensure(size_t n, std::string& err) const {
    if (n > bytes_.size() - pos_) {
      err = "Unexpected EOF in MsgPack stream";
      return false;
    }
    return true;
  }

  [[nodiscard]] bool read_u8(uint8_t& out, std::string& err) {
    if (!ensure(1u, err)) return false;
    out = bytes_[pos_++];
    return true;
  }

  [[nodiscard]] bool read_be16(uint16_t& out, std::string& err) {
    if (!ensure(2u, err)) return false;
    out = static_cast<uint16_t>(
        (static_cast<uint16_t>(bytes_[pos_]) << 8) |
        static_cast<uint16_t>(bytes_[pos_ + 1u]));
    pos_ += 2u;
    return true;
  }

  [[nodiscard]] bool read_be32(uint32_t& out, std::string& err) {
    if (!ensure(4u, err)) return false;
    out = (static_cast<uint32_t>(bytes_[pos_]) << 24) |
          (static_cast<uint32_t>(bytes_[pos_ + 1u]) << 16) |
          (static_cast<uint32_t>(bytes_[pos_ + 2u]) << 8) |
          static_cast<uint32_t>(bytes_[pos_ + 3u]);
    pos_ += 4u;
    return true;
  }

  [[nodiscard]] bool read_be64(uint64_t& out, std::string& err) {
    if (!ensure(8u, err)) return false;
    out = (static_cast<uint64_t>(bytes_[pos_]) << 56) |
          (static_cast<uint64_t>(bytes_[pos_ + 1u]) << 48) |
          (static_cast<uint64_t>(bytes_[pos_ + 2u]) << 40) |
          (static_cast<uint64_t>(bytes_[pos_ + 3u]) << 32) |
          (static_cast<uint64_t>(bytes_[pos_ + 4u]) << 24) |
          (static_cast<uint64_t>(bytes_[pos_ + 5u]) << 16) |
          (static_cast<uint64_t>(bytes_[pos_ + 6u]) << 8) |
          static_cast<uint64_t>(bytes_[pos_ + 7u]);
    pos_ += 8u;
    return true;
  }

  [[nodiscard]] bool read_str(size_t n, MsgPackValue& out, std::string& err) {
    if (!ensure(n, err)) return false;
    std::string s(reinterpret_cast<const char*>(bytes_.data() + pos_), n);
    pos_ += n;
    out.data = std::move(s);
    return true;
  }

  [[nodiscard]] bool read_bin(size_t n, MsgPackValue& out, std::string& err) {
    if (!ensure(n, err)) return false;
    std::vector<uint8_t> b(bytes_.begin() + static_cast<ptrdiff_t>(pos_),
                           bytes_.begin() + static_cast<ptrdiff_t>(pos_ + n));
    pos_ += n;
    out.data = std::move(b);
    return true;
  }

  [[nodiscard]] bool read_array(
      size_t n, MsgPackValue& out, std::string& err, int depth) {
    if (!ensure(n, err)) return false;
    MsgPackArray arr;
    arr.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      MsgPackValue elem;
      if (!parse(elem, err, depth + 1)) return false;
      arr.push_back(std::move(elem));
    }
    out.data = std::move(arr);
    return true;
  }

  [[nodiscard]] bool read_map(
      size_t n, MsgPackValue& out, std::string& err, int depth) {
    if (!ensure(n * 2u, err)) return false;
    MsgPackMap mp;
    mp.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      MsgPackValue k;
      MsgPackValue v;
      if (!parse(k, err, depth + 1)) return false;
      if (!parse(v, err, depth + 1)) return false;
      std::string key_str;
      if (const auto ks = k.as_string()) {
        key_str = std::string(*ks);
      } else if (const auto ku = k.as_uint()) {
        key_str = std::to_string(*ku);
      } else if (const auto ki = k.as_int()) {
        key_str = std::to_string(*ki);
      }
      mp.emplace_back(std::move(key_str), std::move(v));
    }
    out.data = std::move(mp);
    return true;
  }

  std::span<const uint8_t> bytes_;
  size_t pos_ = 0;
};

}  // namespace detail

[[nodiscard]] inline bool decode_msgpack(
    std::span<const uint8_t> bytes,
    MsgPackValue& out,
    std::string& err) {
  detail::MsgPackCursor cursor(bytes);
  return cursor.parse(out, err);
}

// ---------------------------------------------------------------------------
// Kernel Metadata & Kernarg Layout Structures
// ---------------------------------------------------------------------------

enum class HiddenArgKind : uint8_t {
  Unknown = 0,
  BlockCountX,
  BlockCountY,
  BlockCountZ,
  GroupSizeX,
  GroupSizeY,
  GroupSizeZ,
  RemainderX,
  RemainderY,
  RemainderZ,
  GlobalOffsetX,
  GlobalOffsetY,
  GlobalOffsetZ,
  GridDims,
  PrivateBase,
  SharedBase,
  QueuePtr,
  PrintfBuffer,
  HostcallBuffer,
  HeapV1,
  DefaultQueue,
  CompletionAction,
  MultigridSyncArg,
};

[[nodiscard]] inline HiddenArgKind classify_hidden_arg(std::string_view value_kind) noexcept {
  if (value_kind == "hidden_block_count_x") return HiddenArgKind::BlockCountX;
  if (value_kind == "hidden_block_count_y") return HiddenArgKind::BlockCountY;
  if (value_kind == "hidden_block_count_z") return HiddenArgKind::BlockCountZ;
  if (value_kind == "hidden_group_size_x") return HiddenArgKind::GroupSizeX;
  if (value_kind == "hidden_group_size_y") return HiddenArgKind::GroupSizeY;
  if (value_kind == "hidden_group_size_z") return HiddenArgKind::GroupSizeZ;
  if (value_kind == "hidden_remainder_x") return HiddenArgKind::RemainderX;
  if (value_kind == "hidden_remainder_y") return HiddenArgKind::RemainderY;
  if (value_kind == "hidden_remainder_z") return HiddenArgKind::RemainderZ;
  if (value_kind == "hidden_global_offset_x") return HiddenArgKind::GlobalOffsetX;
  if (value_kind == "hidden_global_offset_y") return HiddenArgKind::GlobalOffsetY;
  if (value_kind == "hidden_global_offset_z") return HiddenArgKind::GlobalOffsetZ;
  if (value_kind == "hidden_grid_dims") return HiddenArgKind::GridDims;
  if (value_kind == "hidden_private_base") return HiddenArgKind::PrivateBase;
  if (value_kind == "hidden_shared_base") return HiddenArgKind::SharedBase;
  if (value_kind == "hidden_queue_ptr") return HiddenArgKind::QueuePtr;
  if (value_kind == "hidden_printf_buffer") return HiddenArgKind::PrintfBuffer;
  if (value_kind == "hidden_hostcall_buffer") return HiddenArgKind::HostcallBuffer;
  if (value_kind == "hidden_heap_v1") return HiddenArgKind::HeapV1;
  if (value_kind == "hidden_default_queue") return HiddenArgKind::DefaultQueue;
  if (value_kind == "hidden_completion_action") return HiddenArgKind::CompletionAction;
  if (value_kind == "hidden_multigrid_sync_arg") return HiddenArgKind::MultigridSyncArg;
  return HiddenArgKind::Unknown;
}

struct AqlKernelExplicitArg {
  std::string name;
  std::string value_kind;
  std::string type_name;
  uint32_t offset = 0;
  uint32_t size = 0;
};

struct AqlKernelImplicitArg {
  std::string value_kind;
  HiddenArgKind kind = HiddenArgKind::Unknown;
  uint32_t offset = 0;
  uint32_t size = 0;
};

struct AqlKernelInfo {
  std::string name;
  std::string symbol;
  uint64_t kd_offset = 0;
  uint32_t kernarg_segment_size = 0;
  uint32_t kernarg_segment_align = 8;
  uint32_t group_segment_fixed_size = 0;
  uint32_t private_segment_fixed_size = 0;
  uint32_t wavefront_size = 32;
  uint32_t max_flat_workgroup_size = 1024;
  uint32_t sgpr_count = 0;
  uint32_t vgpr_count = 0;
  uint32_t agpr_count = 0;
  std::vector<AqlKernelExplicitArg> explicit_args;
  std::vector<AqlKernelImplicitArg> implicit_args;

  [[nodiscard]] size_t explicit_arg_count() const noexcept {
    return explicit_args.size();
  }
};

struct ParsedHsaco {
  uint32_t amdhsa_version_major = 0;
  uint32_t amdhsa_version_minor = 0;
  uint64_t base_vaddr = 0;
  std::vector<uint8_t> load_image;
  std::vector<AqlKernelInfo> kernels;

  [[nodiscard]] const AqlKernelInfo* find_kernel(std::string_view query) const noexcept {
    for (const auto& k : kernels) {
      if (k.name == query || k.symbol == query) return &k;
    }
    for (const auto& k : kernels) {
      if (k.symbol.size() > 3 && k.symbol.ends_with(".kd")) {
        const std::string_view stripped(k.symbol.data(), k.symbol.size() - 3u);
        if (stripped == query) return &k;
      }
    }
    return nullptr;
  }

  [[nodiscard]] std::vector<const AqlKernelInfo*> find_kernels_containing(
      std::string_view substr) const {
    std::vector<const AqlKernelInfo*> hits;
    for (const auto& k : kernels) {
      if (k.name.find(substr) != std::string::npos ||
          k.symbol.find(substr) != std::string::npos) {
        hits.push_back(&k);
      }
    }
    return hits;
  }
};

struct HiddenKernargContext {
  uint32_t group_segment_aperture_base_hi = 0;
  uint32_t private_segment_aperture_base_hi = 0;
  uint64_t queue_va = 0;
  uint16_t remainder_x = 0;
  uint16_t remainder_y = 0;
  uint16_t remainder_z = 0;
  uint64_t global_offset_x = 0;
  uint64_t global_offset_y = 0;
  uint64_t global_offset_z = 0;
};

// Validates and serializes explicit user arguments + Code Object v5 implicit
// hidden arguments directly into a caller-supplied coherent kernarg buffer.
class KernargPacker {
 public:
  KernargPacker(const AqlKernelInfo& kernel, std::span<uint8_t> dst) noexcept
      : kernel_(kernel), dst_(dst) {
    if (dst_.size() >= kernel_.kernarg_segment_size &&
        kernel_.kernarg_segment_size > 0) {
      std::memset(dst_.data(), 0, kernel_.kernarg_segment_size);
    }
  }

  [[nodiscard]] bool push_raw(
      const void* data, size_t size, std::string& err) noexcept {
    if (dst_.size() < kernel_.kernarg_segment_size) {
      err = "Kernarg destination buffer smaller than kernarg_segment_size";
      return false;
    }
    if (next_explicit_ >= kernel_.explicit_args.size()) {
      err = "Too many explicit kernel arguments for " + kernel_.name;
      return false;
    }
    const auto& arg = kernel_.explicit_args[next_explicit_];
    if (size != arg.size) {
      err = "Kernel arg size mismatch on " + kernel_.name + " arg#" +
            std::to_string(next_explicit_) + " (" + arg.name + "): expected " +
            std::to_string(arg.size) + " got " + std::to_string(size);
      return false;
    }
    if (static_cast<uint64_t>(arg.offset) + arg.size > dst_.size()) {
      err = "Kernel arg offset out of bounds";
      return false;
    }
    if (size > 0 && data == nullptr) {
      err = "Null data pointer for non-zero kernel arg size on " +
            kernel_.name + " arg#" + std::to_string(next_explicit_);
      return false;
    }
    if (size > 0) {
      std::memcpy(dst_.data() + arg.offset, data, size);
    }
    last_offset_ = arg.offset;
    ++next_explicit_;
    return true;
  }

  template <typename T>
  [[nodiscard]] bool push(const T& val, std::string& err) noexcept {
    static_assert(std::is_trivially_copyable_v<T>,
                  "Kernel arguments must be trivially copyable");
    return push_raw(&val, sizeof(T), err);
  }

  [[nodiscard]] bool push_ptr(uint64_t dev_va, std::string& err) noexcept {
    return push<uint64_t>(dev_va, err);
  }

  [[nodiscard]] size_t last_offset() const noexcept { return last_offset_; }
  [[nodiscard]] size_t next_arg_index() const noexcept { return next_explicit_; }

  [[nodiscard]] bool finalize(
      uint32_t grid_blocks_x,
      uint32_t grid_blocks_y,
      uint32_t grid_blocks_z,
      uint16_t block_dim_x,
      uint16_t block_dim_y,
      uint16_t block_dim_z,
      std::string& err,
      const HiddenKernargContext& ctx = {}) const noexcept {
    if (dst_.size() < kernel_.kernarg_segment_size) {
      err = "Kernarg destination buffer smaller than kernarg_segment_size";
      return false;
    }
    if (next_explicit_ != kernel_.explicit_args.size()) {
      err = "Incomplete explicit kernel arguments for " + kernel_.name +
            ": packed " + std::to_string(next_explicit_) + " expected " +
            std::to_string(kernel_.explicit_args.size());
      return false;
    }
    const uint16_t grid_dims =
        (grid_blocks_z > 1u || block_dim_z > 1u)
            ? 3u
            : ((grid_blocks_y > 1u || block_dim_y > 1u) ? 2u : 1u);

    for (const auto& h : kernel_.implicit_args) {
      if (static_cast<uint64_t>(h.offset) + h.size > dst_.size()) {
        err = "Implicit hidden kernel arg out of bounds";
        return false;
      }
      uint64_t val = 0;
      switch (h.kind) {
        case HiddenArgKind::BlockCountX:
          val = grid_blocks_x;
          break;
        case HiddenArgKind::BlockCountY:
          val = grid_blocks_y;
          break;
        case HiddenArgKind::BlockCountZ:
          val = grid_blocks_z;
          break;
        case HiddenArgKind::GroupSizeX:
          val = block_dim_x;
          break;
        case HiddenArgKind::GroupSizeY:
          val = block_dim_y;
          break;
        case HiddenArgKind::GroupSizeZ:
          val = block_dim_z;
          break;
        case HiddenArgKind::RemainderX:
          val = ctx.remainder_x;
          break;
        case HiddenArgKind::RemainderY:
          val = ctx.remainder_y;
          break;
        case HiddenArgKind::RemainderZ:
          val = ctx.remainder_z;
          break;
        case HiddenArgKind::GlobalOffsetX:
          val = ctx.global_offset_x;
          break;
        case HiddenArgKind::GlobalOffsetY:
          val = ctx.global_offset_y;
          break;
        case HiddenArgKind::GlobalOffsetZ:
          val = ctx.global_offset_z;
          break;
        case HiddenArgKind::GridDims:
          val = grid_dims;
          break;
        case HiddenArgKind::PrivateBase:
          val = ctx.private_segment_aperture_base_hi;
          break;
        case HiddenArgKind::SharedBase:
          val = ctx.group_segment_aperture_base_hi;
          break;
        case HiddenArgKind::QueuePtr:
          val = ctx.queue_va;
          break;
        default:
          val = 0;
          break;
      }
      if (!write_sized_uint(dst_.data() + h.offset, h.size, val)) {
        err = "Unsupported hidden kernel arg byte width";
        return false;
      }
    }
    return true;
  }

 private:
  [[nodiscard]] static bool write_sized_uint(
      uint8_t* p, uint32_t size, uint64_t val) noexcept {
    if (size == 0) return true;
    if (size == 1u) {
      const uint8_t v = static_cast<uint8_t>(val);
      std::memcpy(p, &v, 1u);
      return true;
    }
    if (size == 2u) {
      const uint16_t v = static_cast<uint16_t>(val);
      std::memcpy(p, &v, 2u);
      return true;
    }
    if (size == 4u) {
      const uint32_t v = static_cast<uint32_t>(val);
      std::memcpy(p, &v, 4u);
      return true;
    }
    if (size == 8u) {
      std::memcpy(p, &val, 8u);
      return true;
    }
    return false;
  }

  const AqlKernelInfo& kernel_;
  std::span<uint8_t> dst_;
  size_t next_explicit_ = 0;
  size_t last_offset_ = 0;
};

// ---------------------------------------------------------------------------
// ELF64 + MsgPack .hsaco Parser
// ---------------------------------------------------------------------------

[[nodiscard]] inline bool parse_hsaco_bytes(
    std::span<const uint8_t> elf_bytes,
    ParsedHsaco& out,
    std::string& err) {
  out = {};
  if (elf_bytes.size() < sizeof(Elf64Header)) {
    err = "ELF buffer smaller than Elf64Header";
    return false;
  }

  Elf64Header eh{};
  std::memcpy(&eh, elf_bytes.data(), sizeof(eh));
  if (eh.e_ident[0] != kElfMagic0 || eh.e_ident[1] != kElfMagic1 ||
      eh.e_ident[2] != kElfMagic2 || eh.e_ident[3] != kElfMagic3) {
    err = "Invalid ELF magic";
    return false;
  }
  if (eh.e_ident[4] != kElfClass64 || eh.e_ident[5] != kElfData2Lsb ||
      eh.e_ident[6] != kElfVersionCurrent) {
    err = "Unsupported ELF class/endianness (expected ELF64 LSB)";
    return false;
  }
  if (eh.e_machine != kElfMachineAmdgpu) {
    err = "Unsupported ELF e_machine (expected EM_AMDGPU 0xE0)";
    return false;
  }
  if (eh.e_phnum == 0 || eh.e_phentsize < sizeof(Elf64Phdr)) {
    err = "Missing or invalid ELF program header table";
    return false;
  }
  const uint64_t ph_bytes =
      static_cast<uint64_t>(eh.e_phnum) * static_cast<uint64_t>(eh.e_phentsize);
  if (eh.e_phoff > elf_bytes.size() || ph_bytes > elf_bytes.size() - eh.e_phoff) {
    err = "ELF program headers exceed file bounds";
    return false;
  }
  if (eh.e_shnum > 0) {
    if (eh.e_shentsize < sizeof(Elf64Shdr)) {
      err = "Invalid ELF section header entry size";
      return false;
    }
    const uint64_t sh_bytes =
        static_cast<uint64_t>(eh.e_shnum) * static_cast<uint64_t>(eh.e_shentsize);
    if (eh.e_shoff > elf_bytes.size() || sh_bytes > elf_bytes.size() - eh.e_shoff) {
      err = "ELF section headers exceed file bounds";
      return false;
    }
  }

  // 1. Collect PT_LOAD segments & compute [base_vaddr, max_vaddr).
  std::vector<Elf64Phdr> load_phdrs;
  std::vector<Elf64Phdr> note_phdrs;
  uint64_t min_vaddr = std::numeric_limits<uint64_t>::max();
  uint64_t max_vaddr = 0;

  for (uint16_t i = 0; i < eh.e_phnum; ++i) {
    Elf64Phdr ph{};
    std::memcpy(&ph,
                elf_bytes.data() + eh.e_phoff +
                    static_cast<uint64_t>(i) * eh.e_phentsize,
                sizeof(ph));
    if (ph.p_type == kPtLoad && ph.p_memsz > 0) {
      if (ph.p_filesz > ph.p_memsz) {
        err = "PT_LOAD p_filesz exceeds p_memsz";
        return false;
      }
      if (ph.p_offset > elf_bytes.size() ||
          ph.p_filesz > elf_bytes.size() - ph.p_offset) {
        err = "PT_LOAD segment exceeds ELF bounds";
        return false;
      }
      if (ph.p_vaddr > std::numeric_limits<uint64_t>::max() - ph.p_memsz) {
        err = "PT_LOAD virtual address overflow";
        return false;
      }
      min_vaddr = std::min(min_vaddr, ph.p_vaddr);
      max_vaddr = std::max(max_vaddr, ph.p_vaddr + ph.p_memsz);
      load_phdrs.push_back(ph);
    } else if (ph.p_type == kPtNote && ph.p_filesz > 0) {
      if (ph.p_offset > elf_bytes.size() ||
          ph.p_filesz > elf_bytes.size() - ph.p_offset) {
        err = "PT_NOTE segment exceeds ELF bounds";
        return false;
      }
      note_phdrs.push_back(ph);
    }
  }

  if (load_phdrs.empty() || min_vaddr >= max_vaddr) {
    err = "ELF has no valid PT_LOAD segments";
    return false;
  }

  const uint64_t base_vaddr = min_vaddr & ~0xFFFull;
  const uint64_t image_size = detail::align_up_u64(max_vaddr - base_vaddr, 4096u);
  if (image_size == 0 || image_size > (1024ull * 1024ull * 1024ull)) {
    err = "ELF PT_LOAD image size out of reasonable bounds";
    return false;
  }
  out.base_vaddr = base_vaddr;
  out.load_image.assign(static_cast<size_t>(image_size), 0u);
  for (const auto& ph : load_phdrs) {
    if (ph.p_filesz > 0) {
      const size_t dst_off = static_cast<size_t>(ph.p_vaddr - base_vaddr);
      std::memcpy(out.load_image.data() + dst_off,
                  elf_bytes.data() + ph.p_offset,
                  static_cast<size_t>(ph.p_filesz));
    }
  }

  // 2. Parse symbol tables (.symtab / .dynsym) for descriptor offsets.
  std::vector<Elf64Shdr> shdrs(eh.e_shnum);
  for (uint16_t i = 0; i < eh.e_shnum; ++i) {
    std::memcpy(&shdrs[i],
                elf_bytes.data() + eh.e_shoff +
                    static_cast<uint64_t>(i) * eh.e_shentsize,
                sizeof(Elf64Shdr));
  }

  std::unordered_map<std::string, uint64_t> sym_vaddrs;
  for (const auto& sh : shdrs) {
    if (sh.sh_type != kShtSymtab && sh.sh_type != kShtDynsym) continue;
    if (sh.sh_link >= shdrs.size()) continue;
    const auto& str_sh = shdrs[sh.sh_link];
    if (str_sh.sh_type != kShtStrtab) continue;
    if (sh.sh_entsize < sizeof(Elf64Sym)) continue;
    if (sh.sh_offset > elf_bytes.size() ||
        sh.sh_size > elf_bytes.size() - sh.sh_offset) {
      continue;
    }
    if (str_sh.sh_offset > elf_bytes.size() ||
        str_sh.sh_size > elf_bytes.size() - str_sh.sh_offset) {
      continue;
    }
    const char* strtab = reinterpret_cast<const char*>(elf_bytes.data() + str_sh.sh_offset);
    const size_t strtab_size = static_cast<size_t>(str_sh.sh_size);
    const size_t n_syms = static_cast<size_t>(sh.sh_size / sh.sh_entsize);
    for (size_t i = 0; i < n_syms; ++i) {
      Elf64Sym sym{};
      std::memcpy(&sym,
                  elf_bytes.data() + sh.sh_offset +
                      static_cast<uint64_t>(i) * sh.sh_entsize,
                  sizeof(sym));
      if (sym.st_name >= strtab_size || sym.st_shndx == 0) continue;
      const char* raw_name = strtab + sym.st_name;
      const size_t max_len = strtab_size - sym.st_name;
      const void* nul = std::memchr(raw_name, '\0', max_len);
      if (!nul) continue;
      const size_t len = static_cast<const char*>(nul) - raw_name;
      if (len == 0) continue;
      const uint8_t st_type = static_cast<uint8_t>(sym.st_info & 0x0Fu);
      if (st_type != kSttObject && st_type != kSttFunc && st_type != 0u) continue;
      if (sym.st_value >= base_vaddr && sym.st_value < max_vaddr) {
        sym_vaddrs.emplace(std::string(raw_name, len), sym.st_value);
      }
    }
  }

  // 3. Scan PT_NOTE (or SHT_NOTE fallback) for AMDGPU MsgPack metadata (type 32).
  std::optional<MsgPackValue> metadata_root;
  auto scan_note_range = [&](uint64_t off, uint64_t sz) -> bool {
    uint64_t cursor = 0;
    while (cursor + sizeof(Elf64Nhdr) <= sz) {
      Elf64Nhdr nh{};
      std::memcpy(&nh, elf_bytes.data() + off + cursor, sizeof(nh));
      cursor += sizeof(Elf64Nhdr);
      const uint64_t name_aligned = detail::align_up_u64(nh.n_namesz, 4u);
      const uint64_t desc_aligned = detail::align_up_u64(nh.n_descsz, 4u);
      if (name_aligned > sz - cursor) break;
      const uint64_t name_off = off + cursor;
      cursor += name_aligned;
      if (desc_aligned > sz - cursor) break;
      const uint64_t desc_off = off + cursor;
      cursor += desc_aligned;

      std::string_view owner;
      if (nh.n_namesz > 0) {
        const char* p = reinterpret_cast<const char*>(elf_bytes.data() + name_off);
        size_t len = nh.n_namesz;
        while (len > 0 && p[len - 1u] == '\0') --len;
        owner = std::string_view(p, len);
      }
      if (owner == "AMDGPU" && nh.n_type == kNtAmdgpuMetadata && nh.n_descsz > 0) {
        MsgPackValue val;
        if (!decode_msgpack(
                elf_bytes.subspan(static_cast<size_t>(desc_off), nh.n_descsz),
                val,
                err)) {
          return false;
        }
        metadata_root = std::move(val);
        return true;
      }
    }
    return true;
  };

  for (const auto& ph : note_phdrs) {
    if (!scan_note_range(ph.p_offset, ph.p_filesz)) return false;
    if (metadata_root.has_value()) break;
  }
  if (!metadata_root.has_value()) {
    for (const auto& sh : shdrs) {
      if (sh.sh_type != kShtNote || sh.sh_size == 0) continue;
      if (sh.sh_offset > elf_bytes.size() ||
          sh.sh_size > elf_bytes.size() - sh.sh_offset) {
        continue;
      }
      if (!scan_note_range(sh.sh_offset, sh.sh_size)) return false;
      if (metadata_root.has_value()) break;
    }
  }
  if (!metadata_root.has_value()) {
    err = "Missing AMDGPU NT_AMDGPU_METADATA (type 32) note";
    return false;
  }

  // 4. Decode amdhsa.version and amdhsa.kernels[].
  if (const auto* ver_node = metadata_root->find("amdhsa.version")) {
    if (const auto* arr = ver_node->as_array(); arr && arr->size() >= 2) {
      out.amdhsa_version_major =
          static_cast<uint32_t>((*arr)[0].as_uint().value_or(0));
      out.amdhsa_version_minor =
          static_cast<uint32_t>((*arr)[1].as_uint().value_or(0));
    }
  }

  const auto* kernels_node = metadata_root->find("amdhsa.kernels");
  if (!kernels_node || !kernels_node->is_array()) {
    err = "AMDGPU metadata missing amdhsa.kernels array";
    return false;
  }

  for (const auto& kv : *kernels_node->as_array()) {
    if (!kv.is_map()) continue;
    AqlKernelInfo info{};
    auto read_u32_field = [&](const MsgPackValue& map_val,
                              std::string_view key,
                              uint32_t default_val,
                              uint32_t& dst) -> bool {
      const auto* v = map_val.find(key);
      if (!v) {
        dst = default_val;
        return true;
      }
      const auto u = v->as_uint();
      if (!u.has_value() || *u > std::numeric_limits<uint32_t>::max()) {
        err = "AMDGPU metadata field '" + std::string(key) +
              "' is invalid or exceeds uint32_t";
        return false;
      }
      dst = static_cast<uint32_t>(*u);
      return true;
    };

    if (const auto* v = kv.find(".name")) {
      info.name = std::string(v->as_string().value_or(""));
    }
    if (const auto* v = kv.find(".symbol")) {
      info.symbol = std::string(v->as_string().value_or(""));
    }
    if (info.symbol.empty() && !info.name.empty()) {
      info.symbol = info.name + ".kd";
    }
    if (!read_u32_field(kv, ".kernarg_segment_size", 0u, info.kernarg_segment_size) ||
        !read_u32_field(kv, ".kernarg_segment_align", 8u, info.kernarg_segment_align) ||
        !read_u32_field(
            kv, ".group_segment_fixed_size", 0u, info.group_segment_fixed_size) ||
        !read_u32_field(
            kv, ".private_segment_fixed_size", 0u, info.private_segment_fixed_size) ||
        !read_u32_field(kv, ".wavefront_size", 32u, info.wavefront_size) ||
        !read_u32_field(
            kv, ".max_flat_workgroup_size", 1024u, info.max_flat_workgroup_size) ||
        !read_u32_field(kv, ".sgpr_count", 0u, info.sgpr_count) ||
        !read_u32_field(kv, ".vgpr_count", 0u, info.vgpr_count) ||
        !read_u32_field(kv, ".agpr_count", 0u, info.agpr_count)) {
      return false;
    }
    if (info.wavefront_size != 32u) {
      err = "Unsupported wavefront_size " + std::to_string(info.wavefront_size) +
            " for kernel '" + info.name + "' (expected 32)";
      return false;
    }

    auto sym_it = sym_vaddrs.find(info.symbol);
    if (sym_it == sym_vaddrs.end() && !info.name.empty()) {
      sym_it = sym_vaddrs.find(info.name + ".kd");
    }
    if (sym_it == sym_vaddrs.end()) {
      err = "Missing .kd descriptor symbol in ELF symbol table for " + info.symbol;
      return false;
    }
    const uint64_t kd_off = sym_it->second - base_vaddr;
    if (kd_off + 64u > out.load_image.size()) {
      err = "Kernel descriptor .kd offset out of PT_LOAD bounds for " + info.symbol;
      return false;
    }
    info.kd_offset = kd_off;

    if (const auto* args_node = kv.find(".args")) {
      if (const auto* args_arr = args_node->as_array()) {
        for (const auto& av : *args_arr) {
          if (!av.is_map()) continue;
          const std::string vkind = std::string(
              av.find(".value_kind") ? av.find(".value_kind")->as_string().value_or("")
                                     : "");
          uint32_t off = 0;
          uint32_t sz = 0;
          if (!read_u32_field(av, ".offset", 0u, off) ||
              !read_u32_field(av, ".size", 0u, sz)) {
            return false;
          }
          if (static_cast<uint64_t>(off) > info.kernarg_segment_size ||
              static_cast<uint64_t>(sz) >
                  static_cast<uint64_t>(info.kernarg_segment_size) - off) {
            err = "Kernel arg exceeds kernarg_segment_size in " + info.name;
            return false;
          }
          if (vkind.starts_with("hidden_")) {
            AqlKernelImplicitArg imp{};
            imp.value_kind = vkind;
            imp.kind = classify_hidden_arg(vkind);
            imp.offset = off;
            imp.size = sz;
            info.implicit_args.push_back(std::move(imp));
          } else {
            AqlKernelExplicitArg exp{};
            if (const auto* n = av.find(".name")) {
              exp.name = std::string(n->as_string().value_or(""));
            }
            if (const auto* t = av.find(".type_name")) {
              exp.type_name = std::string(t->as_string().value_or(""));
            }
            exp.value_kind = vkind;
            exp.offset = off;
            exp.size = sz;
            info.explicit_args.push_back(std::move(exp));
          }
        }
      }
    }

    out.kernels.push_back(std::move(info));
  }

  return true;
}

[[nodiscard]] inline bool parse_hsaco_file(
    const std::string& path,
    ParsedHsaco& out,
    std::string& err) {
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
  return parse_hsaco_bytes(bytes, out, err);
}

}  // namespace kps::keel::catalyst
