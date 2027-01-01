// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave Lean Q8_0 GGUF v3 Runtime Loader & Fast CPU Ops.
//
// Zero external dependencies (C++20 stdlib + POSIX mmap; optional Apple Accelerate /
// ARM64 NEON / x86 AVX2 acceleration). Supports canonical `fitq2_biweave_v1` GGUF v3
// checkpoints for all 3 Biweave Lean specialist encoders:
//   - `qwen4_vit`  (`biweave_qwen4_vit`): Qwen4-35B-A3B ViT (27L, H=1152, K_pad=4352, split QKV)
//   - `qwen3_aut`  (`biweave_qwen3_aut`): Qwen3-ASR-1.7B AuT (24L, H=1024, conv_out [1024,7680])
//   - `ast`        (`biweave_ast`):       Audio Spectrogram Transformer (12L, H=768, 527 labels)

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define ANNUL_BIWEAVE_HAS_NEON 1
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define ANNUL_BIWEAVE_HAS_AVX2 1
#endif

#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

namespace kps::keel::biweave_q8 {

// ============================================================================
// 1. GGUF v3 Constants, IEEE-754 F16/BF16 Converters & Q8_0 Block Geometry
// ============================================================================

inline constexpr uint32_t kGgufVersion3 = 3u;
inline constexpr uint64_t kGgufDefaultAlignment = 32u;

inline constexpr uint32_t kGgufValU8 = 0u;
inline constexpr uint32_t kGgufValI8 = 1u;
inline constexpr uint32_t kGgufValU16 = 2u;
inline constexpr uint32_t kGgufValI16 = 3u;
inline constexpr uint32_t kGgufValU32 = 4u;
inline constexpr uint32_t kGgufValI32 = 5u;
inline constexpr uint32_t kGgufValF32 = 6u;
inline constexpr uint32_t kGgufValBool = 7u;
inline constexpr uint32_t kGgufValString = 8u;
inline constexpr uint32_t kGgufValArray = 9u;
inline constexpr uint32_t kGgufValU64 = 10u;
inline constexpr uint32_t kGgufValI64 = 11u;
inline constexpr uint32_t kGgufValF64 = 12u;

inline constexpr uint32_t kGgufTypeF32 = 0u;
inline constexpr uint32_t kGgufTypeF16 = 1u;
inline constexpr uint32_t kGgufTypeQ8_0 = 8u;
inline constexpr uint32_t kGgufTypeBF16 = 30u;

inline constexpr size_t kQ8BlockElems = 32u;
inline constexpr size_t kQ8BlockBytes = 34u;  // 2 B IEEE-754 F16 scale + 32 B int8

enum class BiweaveArchKind : uint8_t {
  Unknown = 0,
  Qwen4Vit = 1,
  Qwen3Aut = 2,
  Ast = 3,
};

[[nodiscard]] inline const char* biweave_arch_kind_name(BiweaveArchKind k) noexcept {
  switch (k) {
    case BiweaveArchKind::Qwen4Vit: return "qwen4_vit";
    case BiweaveArchKind::Qwen3Aut: return "qwen3_aut";
    case BiweaveArchKind::Ast: return "ast";
    case BiweaveArchKind::Unknown: break;
  }
  return "unknown";
}

[[nodiscard]] inline BiweaveArchKind parse_biweave_arch_kind(std::string_view s) noexcept {
  if (s == "qwen4_vit" || s == "biweave_qwen4_vit") return BiweaveArchKind::Qwen4Vit;
  if (s == "qwen3_aut" || s == "biweave_qwen3_aut") return BiweaveArchKind::Qwen3Aut;
  if (s == "ast" || s == "biweave_ast") return BiweaveArchKind::Ast;
  return BiweaveArchKind::Unknown;
}

[[nodiscard]] inline uint16_t load_le16(const uint8_t* p) noexcept {
  uint16_t v = 0u;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

[[nodiscard]] inline float bf16_to_f32(uint16_t raw) noexcept {
  const uint32_t bits = static_cast<uint32_t>(raw) << 16u;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

[[nodiscard]] inline uint16_t f32_to_bf16(float x) noexcept {
  uint32_t bits = 0u;
  std::memcpy(&bits, &x, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
  }
  const uint32_t bias = 0x7fffu + ((bits >> 16u) & 1u);
  return static_cast<uint16_t>((bits + bias) >> 16u);
}

[[nodiscard]] inline float f16_to_f32(uint16_t h) noexcept {
#if defined(ANNUL_BIWEAVE_HAS_NEON)
  __fp16 f16 = 0;
  std::memcpy(&f16, &h, sizeof(h));
  return static_cast<float>(f16);
#else
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
  const uint32_t exp = (h >> 10u) & 0x1fu;
  const uint32_t mant = h & 0x03ffu;
  uint32_t bits = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1u;
        --e;
      }
      m &= 0x03ffu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7f800000u | (mant << 13u);
  } else {
    bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
#endif
}

[[nodiscard]] inline uint16_t f32_to_f16(float x) noexcept {
#if defined(ANNUL_BIWEAVE_HAS_NEON)
  const __fp16 f16 = static_cast<__fp16>(x);
  uint16_t h = 0u;
  std::memcpy(&h, &f16, sizeof(h));
  return h;
#else
  uint32_t bits = 0u;
  std::memcpy(&bits, &x, sizeof(bits));
  const uint32_t sign = (bits >> 16u) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xffu) - 127;
  const uint32_t mant = bits & 0x007fffffu;
  if (exp == 128) {
    return static_cast<uint16_t>(sign | 0x7c00u | ((mant != 0u) ? 0x0200u : 0u));
  }
  if (exp > 15) return static_cast<uint16_t>(sign | 0x7c00u);
  if (exp < -24) return static_cast<uint16_t>(sign);
  if (exp < -14) {
    const uint32_t m = (0x00800000u | mant) >> static_cast<uint32_t>(-14 - exp + 13);
    return static_cast<uint16_t>(sign | m);
  }
  const uint32_t round = (mant + 0x00000fffu + ((mant >> 13u) & 1u)) >> 13u;
  uint32_t e_out = static_cast<uint32_t>(exp + 15);
  uint32_t m_out = round;
  if (m_out >= 0x0400u) {
    m_out = 0u;
    ++e_out;
    if (e_out >= 31u) return static_cast<uint16_t>(sign | 0x7c00u);
  }
  return static_cast<uint16_t>(sign | (e_out << 10u) | m_out);
#endif
}

[[nodiscard]] inline uint64_t align_up(uint64_t n, uint64_t align) noexcept {
  const uint64_t a = std::max<uint64_t>(1u, align);
  const uint64_t r = n % a;
  return (r == 0u) ? n : (n + (a - r));
}

[[nodiscard]] inline bool tensor_byte_size(uint32_t dtype,
                                           std::span<const uint64_t> ne,
                                           size_t& out_bytes) noexcept {
  if (ne.empty()) return false;
  uint64_t elems = 1u;
  for (uint64_t d : ne) {
    if (d == 0u || elems > std::numeric_limits<uint64_t>::max() / d) return false;
    elems *= d;
  }
  switch (dtype) {
    case kGgufTypeF32:
      if (elems > std::numeric_limits<size_t>::max() / 4u) return false;
      out_bytes = static_cast<size_t>(elems) * 4u;
      return true;
    case kGgufTypeF16:
    case kGgufTypeBF16:
      if (elems > std::numeric_limits<size_t>::max() / 2u) return false;
      out_bytes = static_cast<size_t>(elems) * 2u;
      return true;
    case kGgufTypeQ8_0:
      if ((ne[0] % kQ8BlockElems) != 0u || (elems % kQ8BlockElems) != 0u) return false;
      if ((elems / kQ8BlockElems) > std::numeric_limits<size_t>::max() / kQ8BlockBytes) return false;
      out_bytes = static_cast<size_t>(elems / kQ8BlockElems) * kQ8BlockBytes;
      return true;
    default:
      return false;
  }
}

// ============================================================================
// 2. RAII Read-Only Memory-Mapped File
// ============================================================================

class BiweaveMappedFile {
 public:
  BiweaveMappedFile() = default;
  ~BiweaveMappedFile() { reset(); }

  BiweaveMappedFile(const BiweaveMappedFile&) = delete;
  BiweaveMappedFile& operator=(const BiweaveMappedFile&) = delete;

  BiweaveMappedFile(BiweaveMappedFile&& o) noexcept
      : data_(o.data_), size_(o.size_), fd_(o.fd_) {
    o.data_ = nullptr;
    o.size_ = 0u;
    o.fd_ = -1;
  }

  BiweaveMappedFile& operator=(BiweaveMappedFile&& o) noexcept {
    if (this != &o) {
      reset();
      data_ = o.data_;
      size_ = o.size_;
      fd_ = o.fd_;
      o.data_ = nullptr;
      o.size_ = 0u;
      o.fd_ = -1;
    }
    return *this;
  }

  [[nodiscard]] bool open(const std::filesystem::path& path, std::string& err) {
    reset();
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
      err = "BiweaveQ8Gguf: cannot open '" + path.string() + "'";
      return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
      ::close(fd);
      err = "BiweaveQ8Gguf: empty or unreadable file '" + path.string() + "'";
      return false;
    }
    const size_t sz = static_cast<size_t>(st.st_size);
    void* p = ::mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
      ::close(fd);
      err = "BiweaveQ8Gguf: mmap failed for '" + path.string() + "'";
      return false;
    }
    fd_ = fd;
    data_ = static_cast<const uint8_t*>(p);
    size_ = sz;
    return true;
  }

  void reset() noexcept {
    if (data_ != nullptr && size_ > 0u) {
      ::munmap(const_cast<uint8_t*>(data_), size_);
    }
    if (fd_ >= 0) {
      ::close(fd_);
    }
    data_ = nullptr;
    size_ = 0u;
    fd_ = -1;
  }

  [[nodiscard]] const uint8_t* data() const noexcept { return data_; }
  [[nodiscard]] size_t size() const noexcept { return size_; }
  [[nodiscard]] bool valid() const noexcept { return data_ != nullptr && size_ > 0u; }

 private:
  const uint8_t* data_ = nullptr;
  size_t size_ = 0u;
  int fd_ = -1;
};

// ============================================================================
// 3. Clean-Room GGUF v3 Archive Reader & Auto-Detection Helpers
// ============================================================================

struct GgufKvValue {
  uint32_t type = kGgufValString;
  std::string str_val;
  uint64_t u64_val = 0u;
  int64_t i64_val = 0;
  double f64_val = 0.0;
  bool bool_val = false;
  std::vector<std::string> str_array;
  std::vector<uint32_t> u32_array;
};

struct GgufTensorInfo {
  std::string name;
  std::vector<uint64_t> ne;  // GGUF fastest-axis-first order (ne[0] = cols for 2D)
  uint32_t dtype = kGgufTypeF32;
  uint64_t offset = 0u;
  size_t byte_size = 0u;
  const uint8_t* data = nullptr;

  [[nodiscard]] uint64_t numel() const noexcept {
    if (ne.empty()) return 0u;
    uint64_t n = 1u;
    for (uint64_t d : ne) n *= d;
    return n;
  }
};

struct Q8MatrixView {
  const uint8_t* data = nullptr;
  int32_t rows = 0;
  int32_t cols = 0;
  size_t byte_size = 0u;

  [[nodiscard]] bool valid() const noexcept {
    return data != nullptr && rows > 0 && cols > 0 && (cols % static_cast<int32_t>(kQ8BlockElems)) == 0 &&
           byte_size == (static_cast<size_t>(rows) * static_cast<size_t>(cols) / kQ8BlockElems) * kQ8BlockBytes;
  }
};

[[nodiscard]] inline bool is_gguf_file(const std::filesystem::path& path) noexcept {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) return false;
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  char magic[4] = {};
  in.read(magic, 4);
  return static_cast<bool>(in) && std::memcmp(magic, "GGUF", 4) == 0;
}

[[nodiscard]] inline std::filesystem::path resolve_biweave_path(
    const std::filesystem::path& path,
    std::initializer_list<const char*> dir_candidates) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(path, ec)) return path;
  if (std::filesystem::is_directory(path, ec)) {
    for (const char* name : dir_candidates) {
      const std::filesystem::path p = path / name;
      if (std::filesystem::is_regular_file(p, ec)) return p;
    }
  }
  return {};
}

class BiweaveGgufArchive {
 public:
  [[nodiscard]] bool open(const std::filesystem::path& path, std::string& err) {
    reset();
    if (!mapped_.open(path, err)) return false;
    path_ = path;

    const uint8_t* const base = mapped_.data();
    const size_t total = mapped_.size();
    size_t pos = 0u;

    auto read_bytes = [&](void* dst, size_t n) -> bool {
      if (n > total - pos) return false;
      if (n > 0u) std::memcpy(dst, base + pos, n);
      pos += n;
      return true;
    };
    auto read_pod = [&](auto& v) -> bool { return read_bytes(&v, sizeof(v)); };
    auto read_str = [&](std::string& out) -> bool {
      uint64_t len = 0u;
      if (!read_pod(len) || len > 16ull * 1024ull * 1024ull || len > total - pos) return false;
      out.assign(reinterpret_cast<const char*>(base + pos), static_cast<size_t>(len));
      pos += static_cast<size_t>(len);
      return true;
    };

    char magic[4] = {};
    if (!read_bytes(magic, 4u) || std::memcmp(magic, "GGUF", 4) != 0) {
      err = "BiweaveQ8Gguf: invalid GGUF magic in '" + path.string() + "'";
      return false;
    }
    uint64_t n_tensors = 0u;
    uint64_t n_kv = 0u;
    if (!read_pod(version_) || !read_pod(n_tensors) || !read_pod(n_kv)) {
      err = "BiweaveQ8Gguf: truncated GGUF header";
      return false;
    }
    if (version_ != kGgufVersion3) {
      err = "BiweaveQ8Gguf: unsupported GGUF version " + std::to_string(version_);
      return false;
    }
    if (n_tensors > 100000u || n_kv > 100000u) {
      err = "BiweaveQ8Gguf: unreasonable tensor or KV count";
      return false;
    }

    auto skip_scalar = [&](uint32_t t) -> bool {
      size_t sz = 0u;
      switch (t) {
        case kGgufValU8:
        case kGgufValI8:
        case kGgufValBool: sz = 1u; break;
        case kGgufValU16:
        case kGgufValI16: sz = 2u; break;
        case kGgufValU32:
        case kGgufValI32:
        case kGgufValF32: sz = 4u; break;
        case kGgufValU64:
        case kGgufValI64:
        case kGgufValF64: sz = 8u; break;
        default: return false;
      }
      if (sz > total - pos) return false;
      pos += sz;
      return true;
    };

    kvs_.reserve(static_cast<size_t>(n_kv));
    for (uint64_t i = 0u; i < n_kv; ++i) {
      std::string key;
      GgufKvValue kv;
      if (!read_str(key) || !read_pod(kv.type)) {
        err = "BiweaveQ8Gguf: truncated KV entry";
        return false;
      }
      switch (kv.type) {
        case kGgufValU8: {
          uint8_t v = 0u;
          if (!read_pod(v)) return false;
          kv.u64_val = v;
          kv.i64_val = v;
          break;
        }
        case kGgufValI8: {
          int8_t v = 0;
          if (!read_pod(v)) return false;
          kv.i64_val = v;
          break;
        }
        case kGgufValU16: {
          uint16_t v = 0u;
          if (!read_pod(v)) return false;
          kv.u64_val = v;
          kv.i64_val = v;
          break;
        }
        case kGgufValI16: {
          int16_t v = 0;
          if (!read_pod(v)) return false;
          kv.i64_val = v;
          break;
        }
        case kGgufValU32: {
          uint32_t v = 0u;
          if (!read_pod(v)) return false;
          kv.u64_val = v;
          kv.i64_val = static_cast<int64_t>(v);
          break;
        }
        case kGgufValI32: {
          int32_t v = 0;
          if (!read_pod(v)) return false;
          kv.i64_val = v;
          kv.u64_val = (v >= 0) ? static_cast<uint64_t>(v) : 0u;
          break;
        }
        case kGgufValU64: {
          if (!read_pod(kv.u64_val)) return false;
          kv.i64_val = static_cast<int64_t>(kv.u64_val);
          break;
        }
        case kGgufValI64: {
          if (!read_pod(kv.i64_val)) return false;
          kv.u64_val = (kv.i64_val >= 0) ? static_cast<uint64_t>(kv.i64_val) : 0u;
          break;
        }
        case kGgufValF32: {
          float v = 0.0f;
          if (!read_pod(v)) return false;
          kv.f64_val = static_cast<double>(v);
          break;
        }
        case kGgufValF64: {
          if (!read_pod(kv.f64_val)) return false;
          break;
        }
        case kGgufValBool: {
          uint8_t b = 0u;
          if (!read_pod(b)) return false;
          kv.bool_val = (b != 0u);
          break;
        }
        case kGgufValString: {
          if (!read_str(kv.str_val)) return false;
          break;
        }
        case kGgufValArray: {
          uint32_t elem_type = 0u;
          uint64_t count = 0u;
          if (!read_pod(elem_type) || !read_pod(count) || count > 2000000u) {
            err = "BiweaveQ8Gguf: invalid KV array header for '" + key + "'";
            return false;
          }
          if (elem_type == kGgufValString) {
            kv.str_array.resize(static_cast<size_t>(count));
            for (uint64_t k = 0u; k < count; ++k) {
              if (!read_str(kv.str_array[static_cast<size_t>(k)])) return false;
            }
          } else if (elem_type == kGgufValU32) {
            kv.u32_array.resize(static_cast<size_t>(count));
            for (uint64_t k = 0u; k < count; ++k) {
              if (!read_pod(kv.u32_array[static_cast<size_t>(k)])) return false;
            }
          } else {
            for (uint64_t k = 0u; k < count; ++k) {
              if (!skip_scalar(elem_type)) {
                err = "BiweaveQ8Gguf: unsupported KV array elem_type=" + std::to_string(elem_type);
                return false;
              }
            }
          }
          break;
        }
        default:
          err = "BiweaveQ8Gguf: unsupported KV type " + std::to_string(kv.type);
          return false;
      }
      kvs_.emplace(std::move(key), std::move(kv));
    }

    uint64_t alignment = kGgufDefaultAlignment;
    if (const auto a = get_u32("general.alignment"); a && *a > 0u) {
      alignment = *a;
    }

    std::vector<GgufTensorInfo> list;
    list.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0u; i < n_tensors; ++i) {
      GgufTensorInfo ti;
      uint32_t ndim = 0u;
      if (!read_str(ti.name) || !read_pod(ndim) || ndim == 0u || ndim > 8u) {
        err = "BiweaveQ8Gguf: invalid tensor metadata";
        return false;
      }
      ti.ne.resize(ndim);
      for (uint32_t d = 0u; d < ndim; ++d) {
        if (!read_pod(ti.ne[d])) return false;
      }
      if (!read_pod(ti.dtype) || !read_pod(ti.offset)) {
        err = "BiweaveQ8Gguf: truncated tensor dtype/offset";
        return false;
      }
      if (!tensor_byte_size(ti.dtype, ti.ne, ti.byte_size)) {
        err = "BiweaveQ8Gguf: unsupported dtype (" + std::to_string(ti.dtype) +
              ") or invalid shape on tensor '" + ti.name + "'";
        return false;
      }
      list.push_back(std::move(ti));
    }

    data_start_ = align_up(static_cast<uint64_t>(pos), alignment);
    if (data_start_ > total) {
      err = "BiweaveQ8Gguf: data section offset exceeds file size";
      return false;
    }

    tensors_.reserve(list.size());
    for (auto& ti : list) {
      if (ti.offset > total - data_start_ || ti.byte_size > total - data_start_ - ti.offset) {
        err = "BiweaveQ8Gguf: tensor '" + ti.name + "' extends beyond EOF";
        return false;
      }
      ti.data = base + static_cast<size_t>(data_start_ + ti.offset);
      tensors_.emplace(ti.name, std::move(ti));
    }

    arch_ = BiweaveArchKind::Unknown;
    if (const auto s = get_str("biweave.arch")) arch_ = parse_biweave_arch_kind(*s);
    if (arch_ == BiweaveArchKind::Unknown) {
      if (const auto s = get_str("general.architecture")) arch_ = parse_biweave_arch_kind(*s);
    }
    return true;
  }

  void reset() noexcept {
    tensors_.clear();
    kvs_.clear();
    mapped_.reset();
    path_.clear();
    version_ = 0u;
    data_start_ = 0u;
    arch_ = BiweaveArchKind::Unknown;
  }

  [[nodiscard]] bool valid() const noexcept { return mapped_.valid(); }
  [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
  [[nodiscard]] size_t file_bytes() const noexcept { return mapped_.size(); }
  [[nodiscard]] size_t tensor_count() const noexcept { return tensors_.size(); }
  [[nodiscard]] BiweaveArchKind arch() const noexcept { return arch_; }

  [[nodiscard]] std::optional<std::string_view> get_str(std::string_view key) const noexcept {
    const auto it = kvs_.find(std::string(key));
    if (it == kvs_.end() || it->second.type != kGgufValString) return std::nullopt;
    return std::string_view(it->second.str_val);
  }

  [[nodiscard]] std::optional<uint32_t> get_u32(std::string_view key) const noexcept {
    const auto it = kvs_.find(std::string(key));
    if (it == kvs_.end()) return std::nullopt;
    const uint32_t t = it->second.type;
    if (t == kGgufValU32 || t == kGgufValI32 || t == kGgufValU64 || t == kGgufValI64 ||
        t == kGgufValU16 || t == kGgufValU8) {
      return static_cast<uint32_t>(it->second.u64_val);
    }
    return std::nullopt;
  }

  [[nodiscard]] std::optional<float> get_f32(std::string_view key) const noexcept {
    const auto it = kvs_.find(std::string(key));
    if (it == kvs_.end()) return std::nullopt;
    if (it->second.type == kGgufValF32 || it->second.type == kGgufValF64) {
      return static_cast<float>(it->second.f64_val);
    }
    return std::nullopt;
  }

  [[nodiscard]] std::optional<bool> get_bool(std::string_view key) const noexcept {
    const auto it = kvs_.find(std::string(key));
    if (it == kvs_.end() || it->second.type != kGgufValBool) return std::nullopt;
    return it->second.bool_val;
  }

  [[nodiscard]] const std::vector<std::string>* get_str_array(std::string_view key) const noexcept {
    const auto it = kvs_.find(std::string(key));
    if (it == kvs_.end() || it->second.type != kGgufValArray) return nullptr;
    return &it->second.str_array;
  }

  [[nodiscard]] const GgufTensorInfo* find_tensor(std::string_view name) const noexcept {
    const auto it = tensors_.find(std::string(name));
    return (it != tensors_.end()) ? &it->second : nullptr;
  }

  [[nodiscard]] bool validate_biweave_header(BiweaveArchKind expect_arch, std::string& err) const {
    if (const auto fmt = get_str("kps.biweave.format"); fmt && *fmt != "fitq2_biweave_v1") {
      err = "BiweaveQ8Gguf: unsupported kps.biweave.format '" + std::string(*fmt) + "'";
      return false;
    }
    if (arch_ != expect_arch) {
      err = "BiweaveQ8Gguf: architecture mismatch (expected '" +
            std::string(biweave_arch_kind_name(expect_arch)) + "', got '" +
            std::string(biweave_arch_kind_name(arch_)) + "')";
      return false;
    }
    return true;
  }

  // Reads an F32, BF16, or F16 tensor into contiguous FP32 vector, validating element count.
  [[nodiscard]] bool read_tensor_f32(std::string_view name,
                                     size_t expect_numel,
                                     std::vector<float>& out,
                                     std::string& err) const {
    const auto* ti = find_tensor(name);
    if (ti == nullptr) {
      err = "BiweaveQ8Gguf: missing tensor '" + std::string(name) + "'";
      return false;
    }
    if (ti->numel() != expect_numel) {
      err = "BiweaveQ8Gguf: numel mismatch on '" + std::string(name) + "' (expected " +
            std::to_string(expect_numel) + ", got " + std::to_string(ti->numel()) + ")";
      return false;
    }
    out.resize(expect_numel);
    if (ti->dtype == kGgufTypeF32) {
      std::memcpy(out.data(), ti->data, expect_numel * sizeof(float));
      return true;
    }
    if (ti->dtype == kGgufTypeBF16) {
      for (size_t i = 0u; i < expect_numel; ++i) {
        out[i] = bf16_to_f32(load_le16(ti->data + i * 2u));
      }
      return true;
    }
    if (ti->dtype == kGgufTypeF16) {
      for (size_t i = 0u; i < expect_numel; ++i) {
        out[i] = f16_to_f32(load_le16(ti->data + i * 2u));
      }
      return true;
    }
    err = "BiweaveQ8Gguf: expected F32/BF16/F16 tensor on '" + std::string(name) + "'";
    return false;
  }

  // Validates and returns a zero-copy Q8MatrixView for a 2D [rows, cols] Q8_0 tensor.
  // GGUF ne order is fastest-axis-first: ne = [cols, rows].
  [[nodiscard]] bool require_q8_matrix(std::string_view name,
                                       int32_t expect_rows,
                                       int32_t expect_cols,
                                       Q8MatrixView& out,
                                       std::string& err) const {
    const auto* ti = find_tensor(name);
    if (ti == nullptr) {
      err = "BiweaveQ8Gguf: missing Q8_0 tensor '" + std::string(name) + "'";
      return false;
    }
    if (ti->dtype != kGgufTypeQ8_0) {
      err = "BiweaveQ8Gguf: expected Q8_0 dtype on '" + std::string(name) + "', got " +
            std::to_string(ti->dtype);
      return false;
    }
    if (ti->ne.size() != 2u ||
        ti->ne[0] != static_cast<uint64_t>(expect_cols) ||
        ti->ne[1] != static_cast<uint64_t>(expect_rows)) {
      err = "BiweaveQ8Gguf: Q8_0 shape mismatch on '" + std::string(name) + "'";
      return false;
    }
    out.data = ti->data;
    out.rows = expect_rows;
    out.cols = expect_cols;
    out.byte_size = ti->byte_size;
    if (!out.valid()) {
      err = "BiweaveQ8Gguf: invalid Q8_0 byte span on '" + std::string(name) + "'";
      return false;
    }
    return true;
  }

 private:
  BiweaveMappedFile mapped_;
  std::filesystem::path path_;
  uint32_t version_ = 0u;
  uint64_t data_start_ = 0u;
  BiweaveArchKind arch_ = BiweaveArchKind::Unknown;
  std::unordered_map<std::string, GgufKvValue> kvs_;
  std::unordered_map<std::string, GgufTensorInfo> tensors_;
};

// ============================================================================
// 4. Q8_0 Quantizer (for synthetic tests) & Fast CPU Q8_0 GEMM / Ops
// ============================================================================

inline void quantize_q8_0(std::span<const float> src, std::vector<uint8_t>& out) {
  const size_t n_blocks = src.size() / kQ8BlockElems;
  out.resize(n_blocks * kQ8BlockBytes);
  for (size_t b = 0u; b < n_blocks; ++b) {
    const float* x = src.data() + b * kQ8BlockElems;
    float amax = 0.0f;
    for (size_t i = 0u; i < kQ8BlockElems; ++i) {
      amax = std::max(amax, std::fabs(x[i]));
    }
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    uint8_t* dst = out.data() + b * kQ8BlockBytes;
    const uint16_t d_f16 = f32_to_f16(d);
    std::memcpy(dst, &d_f16, 2u);
    int8_t* qs = reinterpret_cast<int8_t*>(dst + 2u);
    for (size_t i = 0u; i < kQ8BlockElems; ++i) {
      const int32_t q = static_cast<int32_t>(std::lrintf(x[i] * id));
      qs[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
    }
  }
}

inline void dequant_q8_0_row(const uint8_t* q8_row, int32_t cols, float* dst) noexcept {
  const int32_t nblk = cols / static_cast<int32_t>(kQ8BlockElems);
  for (int32_t b = 0; b < nblk; ++b) {
    const uint8_t* blk = q8_row + static_cast<size_t>(b) * kQ8BlockBytes;
    const float d = f16_to_f32(load_le16(blk));
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2u);
    float* out = dst + static_cast<size_t>(b) * kQ8BlockElems;
#if defined(ANNUL_BIWEAVE_HAS_NEON)
    const float32x4_t vd = vdupq_n_f32(d);
    for (int32_t j = 0; j < 32; j += 16) {
      const int8x16_t q16 = vld1q_s8(qs + j);
      const int16x8_t qlo = vmovl_s8(vget_low_s8(q16));
      const int16x8_t qhi = vmovl_s8(vget_high_s8(q16));
      vst1q_f32(out + j + 0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(qlo))), vd));
      vst1q_f32(out + j + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(qlo))), vd));
      vst1q_f32(out + j + 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(qhi))), vd));
      vst1q_f32(out + j + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(qhi))), vd));
    }
#elif defined(ANNUL_BIWEAVE_HAS_AVX2)
    const __m256 vd = _mm256_set1_ps(d);
    for (int32_t j = 0; j < 32; j += 8) {
      const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + j));
      const __m256i q32 = _mm256_cvtepi8_epi32(q8);
      _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_cvtepi32_ps(q32), vd));
    }
#else
    for (int32_t j = 0; j < 32; ++j) {
      out[j] = static_cast<float>(qs[j]) * d;
    }
#endif
  }
}

inline float dot_q8_0_f32(const uint8_t* q8_row, const float* x_row, int32_t cols) noexcept {
  const int32_t nblk = cols / static_cast<int32_t>(kQ8BlockElems);
#if defined(ANNUL_BIWEAVE_HAS_NEON)
  float32x4_t total = vdupq_n_f32(0.0f);
  for (int32_t b = 0; b < nblk; ++b) {
    const uint8_t* blk = q8_row + static_cast<size_t>(b) * kQ8BlockBytes;
    const float d = f16_to_f32(load_le16(blk));
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2u);
    const float* xb = x_row + static_cast<size_t>(b) * kQ8BlockElems;
    float32x4_t b0 = vdupq_n_f32(0.0f);
    float32x4_t b1 = vdupq_n_f32(0.0f);
    for (int32_t j = 0; j < 32; j += 16) {
      const int8x16_t q16 = vld1q_s8(qs + j);
      const int16x8_t qlo = vmovl_s8(vget_low_s8(q16));
      const int16x8_t qhi = vmovl_s8(vget_high_s8(q16));
      b0 = vfmaq_f32(b0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qlo))), vld1q_f32(xb + j + 0));
      b1 = vfmaq_f32(b1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qlo))), vld1q_f32(xb + j + 4));
      b0 = vfmaq_f32(b0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qhi))), vld1q_f32(xb + j + 8));
      b1 = vfmaq_f32(b1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qhi))), vld1q_f32(xb + j + 12));
    }
    total = vfmaq_n_f32(total, vaddq_f32(b0, b1), d);
  }
  return vaddvq_f32(total);
#elif defined(ANNUL_BIWEAVE_HAS_AVX2)
  __m256 total = _mm256_setzero_ps();
  for (int32_t b = 0; b < nblk; ++b) {
    const uint8_t* blk = q8_row + static_cast<size_t>(b) * kQ8BlockBytes;
    const __m256 vd = _mm256_set1_ps(f16_to_f32(load_le16(blk)));
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2u);
    const float* xb = x_row + static_cast<size_t>(b) * kQ8BlockElems;
    __m256 acc = _mm256_setzero_ps();
    for (int32_t j = 0; j < 32; j += 8) {
      const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + j));
      const __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
      acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(xb + j), acc);
    }
    total = _mm256_fmadd_ps(acc, vd, total);
  }
  __m128 lo = _mm256_castps256_ps128(total);
  __m128 hi = _mm256_extractf128_ps(total, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
#else
  float total = 0.0f;
  for (int32_t b = 0; b < nblk; ++b) {
    const uint8_t* blk = q8_row + static_cast<size_t>(b) * kQ8BlockBytes;
    const float d = f16_to_f32(load_le16(blk));
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2u);
    const float* xb = x_row + static_cast<size_t>(b) * kQ8BlockElems;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int32_t j = 0; j < 32; j += 4) {
      s0 += static_cast<float>(qs[j + 0]) * xb[j + 0];
      s1 += static_cast<float>(qs[j + 1]) * xb[j + 1];
      s2 += static_cast<float>(qs[j + 2]) * xb[j + 2];
      s3 += static_cast<float>(qs[j + 3]) * xb[j + 3];
    }
    total += ((s0 + s1) + (s2 + s3)) * d;
  }
  return total;
#endif
}

// Fast multi-threaded CPU Q8_0 GEMM:
//   Y[M, N] = X[M, K] @ W_q8[N, K]^T + bias[N]   (or += when residual_add == true).
// On Apple Silicon with Accelerate, strip-mines Q8_0 -> F32 via NEON into an L2-sized
// scratch strip and dispatches AMX-accelerated `cblas_sgemm`.
inline void q8_0_linear_cpu(const float* x,
                            const Q8MatrixView& w,
                            const float* bias,
                            int32_t M,
                            float* y,
                            bool residual_add = false,
                            int32_t num_threads = 0) {
  const int32_t N = w.rows;
  const int32_t K = w.cols;
  if (M <= 0 || N <= 0 || K <= 0) return;
  const size_t row_bytes = (static_cast<size_t>(K) / kQ8BlockElems) * kQ8BlockBytes;

#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
  if (M >= 4) {
    (void)num_threads;
    constexpr int32_t kStripN = 512;
    const int32_t strip_n = std::min(N, kStripN);
    std::vector<float> w_strip(static_cast<size_t>(strip_n) * static_cast<size_t>(K));
    const float beta = residual_add ? 1.0f : 0.0f;
    for (int32_t n0 = 0; n0 < N; n0 += strip_n) {
      const int32_t bn = std::min(strip_n, N - n0);
      for (int32_t i = 0; i < bn; ++i) {
        dequant_q8_0_row(w.data + static_cast<size_t>(n0 + i) * row_bytes,
                         K, w_strip.data() + static_cast<size_t>(i) * static_cast<size_t>(K));
      }
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                  M, bn, K,
                  1.0f, x, K, w_strip.data(), K,
                  beta, y + n0, N);
      if (bias != nullptr) {
        for (int32_t m = 0; m < M; ++m) {
          float* ym = y + static_cast<size_t>(m) * static_cast<size_t>(N) + n0;
          const float* bm = bias + n0;
          for (int32_t i = 0; i < bn; ++i) ym[i] += bm[i];
        }
      }
    }
    return;
  }
#endif

  const int32_t hw = static_cast<int32_t>(std::max<unsigned>(1u, std::thread::hardware_concurrency()));
  const int32_t raw_nt = std::clamp((num_threads > 0) ? num_threads : hw, 1, N);
  const int32_t nt = (static_cast<int64_t>(M) * N * K < 262144) ? 1 : raw_nt;
  auto worker = [&](int32_t tid) {
    const int32_t n0 = (N * tid) / nt;
    const int32_t n1 = (N * (tid + 1)) / nt;
    for (int32_t n = n0; n < n1; ++n) {
      const uint8_t* w_row = w.data + static_cast<size_t>(n) * row_bytes;
      const float bv = (bias != nullptr) ? bias[n] : 0.0f;
      for (int32_t m = 0; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * static_cast<size_t>(K);
        const float val = dot_q8_0_f32(w_row, xm, K) + bv;
        float& dst = y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)];
        dst = residual_add ? (dst + val) : val;
      }
    }
  };
  if (nt <= 1) {
    worker(0);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(nt));
  for (int32_t t = 0; t < nt; ++t) pool.emplace_back(worker, t);
  for (auto& th : pool) th.join();
}

// Fast F32 linear: Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]
inline void linear_f32_cpu(const float* x,
                           const float* w,
                           const float* bias,
                           int32_t M,
                           int32_t N,
                           int32_t K,
                           float* y,
                           int32_t num_threads = 0) {
  if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
  (void)num_threads;
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
              M, N, K,
              1.0f, x, K, w, K,
              0.0f, y, N);
  if (bias != nullptr) {
    for (int32_t m = 0; m < M; ++m) {
      float* ym = y + static_cast<size_t>(m) * static_cast<size_t>(N);
      for (int32_t n = 0; n < N; ++n) ym[n] += bias[n];
    }
  }
#else
  const int32_t hw = static_cast<int32_t>(std::max<unsigned>(1u, std::thread::hardware_concurrency()));
  const int32_t raw_nt = std::clamp((num_threads > 0) ? num_threads : hw, 1, M);
  const int32_t nt = (static_cast<int64_t>(M) * N * K < 262144) ? 1 : raw_nt;
  auto worker = [&](int32_t tid) {
    const int32_t m0 = (M * tid) / nt;
    const int32_t m1 = (M * (tid + 1)) / nt;
    for (int32_t m = m0; m < m1; ++m) {
      const float* xm = x + static_cast<size_t>(m) * static_cast<size_t>(K);
      float* ym = y + static_cast<size_t>(m) * static_cast<size_t>(N);
      for (int32_t n = 0; n < N; ++n) {
        const float* wn = w + static_cast<size_t>(n) * static_cast<size_t>(K);
        float acc = (bias != nullptr) ? bias[n] : 0.0f;
        for (int32_t k = 0; k < K; ++k) acc += xm[k] * wn[k];
        ym[n] = acc;
      }
    }
  };
  if (nt <= 1) {
    worker(0);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(nt));
  for (int32_t t = 0; t < nt; ++t) pool.emplace_back(worker, t);
  for (auto& th : pool) th.join();
#endif
}

// Shared exact F32 LayerNorm (defined once, composed by Vision/Audio/AST).
inline void layernorm_f32_cpu(const float* x,
                              const float* w,
                              const float* b,
                              int32_t rows,
                              int32_t dim,
                              float eps,
                              float* out) noexcept {
  for (int32_t r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(dim);
    float* yr = out + static_cast<size_t>(r) * static_cast<size_t>(dim);
    double sum = 0.0;
    for (int32_t c = 0; c < dim; ++c) sum += static_cast<double>(xr[c]);
    const double mean = sum / static_cast<double>(dim);
    double var = 0.0;
    for (int32_t c = 0; c < dim; ++c) {
      const double d = static_cast<double>(xr[c]) - mean;
      var += d * d;
    }
    const double inv_std = 1.0 / std::sqrt(var / static_cast<double>(dim) + static_cast<double>(eps));
    for (int32_t c = 0; c < dim; ++c) {
      const double norm = (static_cast<double>(xr[c]) - mean) * inv_std;
      yr[c] = static_cast<float>(norm * static_cast<double>(w[c]) + static_cast<double>(b[c]));
    }
  }
}

// Shared bidirectional segmented multi-head SDPA over cu_seqlens segments.
inline void segmented_sdpa_f32_cpu(const float* q,
                                   const float* k,
                                   const float* v,
                                   std::span<const int32_t> cu_seqlens,
                                   int32_t S,
                                   int32_t D,
                                   int32_t H,
                                   int32_t HD,
                                   float* ctx_out) {
  std::fill(ctx_out, ctx_out + static_cast<size_t>(S) * static_cast<size_t>(D), 0.0f);
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  for (size_t seg = 1u; seg < cu_seqlens.size(); ++seg) {
    const int32_t s0 = cu_seqlens[seg - 1u];
    const int32_t s1 = cu_seqlens[seg];
    const int32_t L = s1 - s0;
    if (L <= 0) continue;
    std::vector<float> scores(static_cast<size_t>(L) * static_cast<size_t>(L));
    for (int32_t h = 0; h < H; ++h) {
      const float* qh = q + static_cast<size_t>(s0) * static_cast<size_t>(D) + static_cast<size_t>(h) * static_cast<size_t>(HD);
      const float* kh = k + static_cast<size_t>(s0) * static_cast<size_t>(D) + static_cast<size_t>(h) * static_cast<size_t>(HD);
      const float* vh = v + static_cast<size_t>(s0) * static_cast<size_t>(D) + static_cast<size_t>(h) * static_cast<size_t>(HD);
      float* ch = ctx_out + static_cast<size_t>(s0) * static_cast<size_t>(D) + static_cast<size_t>(h) * static_cast<size_t>(HD);
#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                  L, L, HD, scale, qh, D, kh, D, 0.0f, scores.data(), L);
      for (int32_t r = 0; r < L; ++r) {
        float* sr = scores.data() + static_cast<size_t>(r) * static_cast<size_t>(L);
        float mx = sr[0];
        for (int32_t c = 1; c < L; ++c) mx = std::max(mx, sr[c]);
        double sum = 0.0;
        for (int32_t c = 0; c < L; ++c) {
          sr[c] = std::exp(sr[c] - mx);
          sum += static_cast<double>(sr[c]);
        }
        const float inv = static_cast<float>(1.0 / sum);
        for (int32_t c = 0; c < L; ++c) sr[c] *= inv;
      }
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                  L, HD, L, 1.0f, scores.data(), L, vh, D, 0.0f, ch, D);
#else
      for (int32_t qi = 0; qi < L; ++qi) {
        const float* qr = qh + static_cast<size_t>(qi) * static_cast<size_t>(D);
        float* sr = scores.data() + static_cast<size_t>(qi) * static_cast<size_t>(L);
        float mx = -std::numeric_limits<float>::infinity();
        for (int32_t ki = 0; ki < L; ++ki) {
          const float* kr = kh + static_cast<size_t>(ki) * static_cast<size_t>(D);
          float dot = 0.0f;
          for (int32_t d = 0; d < HD; ++d) dot += qr[d] * kr[d];
          const float v_s = dot * scale;
          sr[ki] = v_s;
          mx = std::max(mx, v_s);
        }
        double sum = 0.0;
        for (int32_t ki = 0; ki < L; ++ki) {
          sr[ki] = std::exp(sr[ki] - mx);
          sum += static_cast<double>(sr[ki]);
        }
        const float inv = static_cast<float>(1.0 / sum);
        float* cr = ch + static_cast<size_t>(qi) * static_cast<size_t>(D);
        std::fill(cr, cr + HD, 0.0f);
        for (int32_t ki = 0; ki < L; ++ki) {
          const float w_att = sr[ki] * inv;
          const float* vr = vh + static_cast<size_t>(ki) * static_cast<size_t>(D);
          for (int32_t d = 0; d < HD; ++d) cr[d] += w_att * vr[d];
        }
      }
#endif
    }
  }
}

// Fast im2col + BLAS Conv2d(k=3, s=2, p=1) + exact erf GELU on [B, C_in, H_in, W_in].
inline void conv2d_k3_s2_p1_gelu_fast(const float* x,
                                      const float* w,  // [C_out, C_in, 3, 3]
                                      const float* b,  // [C_out]
                                      float* y,
                                      int32_t B,
                                      int32_t C_in,
                                      int32_t C_out,
                                      int32_t H_in,
                                      int32_t W_in) {
  const int32_t H_out = (H_in - 1) / 2 + 1;
  const int32_t W_out = (W_in - 1) / 2 + 1;
  const size_t in_hw = static_cast<size_t>(H_in) * static_cast<size_t>(W_in);
  const size_t out_hw = static_cast<size_t>(H_out) * static_cast<size_t>(W_out);
  const int32_t K = C_in * 9;
  constexpr float kInvSqrt2 = 0.70710678118654752440f;

  std::vector<float> col(out_hw * static_cast<size_t>(K));
  std::vector<float> y_tmp(static_cast<size_t>(C_out) * out_hw);

  for (int32_t n = 0; n < B; ++n) {
    const float* xn = x + static_cast<size_t>(n) * static_cast<size_t>(C_in) * in_hw;
    std::fill(col.begin(), col.end(), 0.0f);
    for (int32_t oh = 0; oh < H_out; ++oh) {
      const int32_t ih_base = oh * 2 - 1;
      for (int32_t ow = 0; ow < W_out; ++ow) {
        const int32_t iw_base = ow * 2 - 1;
        float* col_row = col.data() + (static_cast<size_t>(oh) * static_cast<size_t>(W_out) + static_cast<size_t>(ow)) * static_cast<size_t>(K);
        for (int32_t ic = 0; ic < C_in; ++ic) {
          const float* xic = xn + static_cast<size_t>(ic) * in_hw;
          float* dst9 = col_row + static_cast<size_t>(ic) * 9u;
          for (int32_t kh = 0; kh < 3; ++kh) {
            const int32_t ih = ih_base + kh;
            if (ih < 0 || ih >= H_in) continue;
            const float* xrow = xic + static_cast<size_t>(ih) * static_cast<size_t>(W_in);
            for (int32_t kw = 0; kw < 3; ++kw) {
              const int32_t iw = iw_base + kw;
              if (iw < 0 || iw >= W_in) continue;
              dst9[kh * 3 + kw] = xrow[iw];
            }
          }
        }
      }
    }
    // y_tmp[C_out, out_hw] = W[C_out, K] @ col[out_hw, K]^T
#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                C_out, static_cast<int32_t>(out_hw), K,
                1.0f, w, K, col.data(), K,
                0.0f, y_tmp.data(), static_cast<int32_t>(out_hw));
#else
    linear_f32_cpu(w, col.data(), nullptr, C_out, static_cast<int32_t>(out_hw), K, y_tmp.data());
#endif
    float* yn = y + static_cast<size_t>(n) * static_cast<size_t>(C_out) * out_hw;
    for (int32_t oc = 0; oc < C_out; ++oc) {
      const float bv = b[oc];
      const float* src = y_tmp.data() + static_cast<size_t>(oc) * out_hw;
      float* dst = yn + static_cast<size_t>(oc) * out_hw;
      for (size_t i = 0u; i < out_hw; ++i) {
        const float v = src[i] + bv;
        dst[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
      }
    }
  }
}

// ============================================================================
// 5. Minimal Clean-Room GGUF v3 Writer (for Synthetic Round-Trip Unit Tests)
// ============================================================================

struct GgufWriteKv {
  std::string key;
  uint32_t type = kGgufValString;
  std::string str_val;
  uint32_t u32_val = 0u;
  float f32_val = 0.0f;
  bool bool_val = false;
  std::vector<std::string> str_array;

  static GgufWriteKv str(std::string k, std::string v) {
    GgufWriteKv kv;
    kv.key = std::move(k);
    kv.type = kGgufValString;
    kv.str_val = std::move(v);
    return kv;
  }
  static GgufWriteKv u32(std::string k, uint32_t v) {
    GgufWriteKv kv;
    kv.key = std::move(k);
    kv.type = kGgufValU32;
    kv.u32_val = v;
    return kv;
  }
  static GgufWriteKv f32(std::string k, float v) {
    GgufWriteKv kv;
    kv.key = std::move(k);
    kv.type = kGgufValF32;
    kv.f32_val = v;
    return kv;
  }
  static GgufWriteKv boolean(std::string k, bool v) {
    GgufWriteKv kv;
    kv.key = std::move(k);
    kv.type = kGgufValBool;
    kv.bool_val = v;
    return kv;
  }
  static GgufWriteKv str_arr(std::string k, std::vector<std::string> v) {
    GgufWriteKv kv;
    kv.key = std::move(k);
    kv.type = kGgufValArray;
    kv.str_array = std::move(v);
    return kv;
  }
};

struct GgufWriteTensor {
  std::string name;
  std::vector<uint64_t> ne;  // fastest-axis-first
  uint32_t dtype = kGgufTypeF32;
  std::vector<uint8_t> bytes;
};

[[nodiscard]] inline bool write_biweave_gguf_v3(const std::filesystem::path& out_path,
                                                const std::vector<GgufWriteKv>& kvs,
                                                const std::vector<GgufWriteTensor>& tensors,
                                                std::string& err) {
  std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
  if (!out) {
    err = "write_biweave_gguf_v3: cannot create '" + out_path.string() + "'";
    return false;
  }
  uint64_t written = 0u;
  auto write_raw = [&](const void* p, size_t n) {
    if (n > 0u) out.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n));
    written += static_cast<uint64_t>(n);
  };
  auto write_pod = [&](const auto& v) { write_raw(&v, sizeof(v)); };
  auto write_str = [&](const std::string& s) {
    const uint64_t len = static_cast<uint64_t>(s.size());
    write_pod(len);
    write_raw(s.data(), s.size());
  };
  auto write_zeros = [&](uint64_t n) {
    static constexpr uint8_t kZ[32] = {};
    while (n > 0u) {
      const size_t c = static_cast<size_t>(std::min<uint64_t>(n, sizeof(kZ)));
      write_raw(kZ, c);
      n -= c;
    }
  };

  write_raw("GGUF", 4u);
  write_pod(kGgufVersion3);
  write_pod(static_cast<uint64_t>(tensors.size()));
  write_pod(static_cast<uint64_t>(kvs.size()));

  for (const auto& kv : kvs) {
    write_str(kv.key);
    write_pod(kv.type);
    switch (kv.type) {
      case kGgufValString: write_str(kv.str_val); break;
      case kGgufValU32: write_pod(kv.u32_val); break;
      case kGgufValF32: write_pod(kv.f32_val); break;
      case kGgufValBool: {
        const uint8_t b = kv.bool_val ? 1u : 0u;
        write_pod(b);
        break;
      }
      case kGgufValArray: {
        write_pod(kGgufValString);
        write_pod(static_cast<uint64_t>(kv.str_array.size()));
        for (const auto& s : kv.str_array) write_str(s);
        break;
      }
      default:
        err = "write_biweave_gguf_v3: unsupported KV type";
        return false;
    }
  }

  uint64_t cur_off = 0u;
  std::vector<uint64_t> offsets(tensors.size(), 0u);
  for (size_t i = 0u; i < tensors.size(); ++i) {
    offsets[i] = cur_off;
    cur_off = align_up(cur_off + static_cast<uint64_t>(tensors[i].bytes.size()), kGgufDefaultAlignment);
  }

  for (size_t i = 0u; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    write_str(t.name);
    write_pod(static_cast<uint32_t>(t.ne.size()));
    for (uint64_t d : t.ne) write_pod(d);
    write_pod(t.dtype);
    write_pod(offsets[i]);
  }

  const uint64_t data_start = align_up(written, kGgufDefaultAlignment);
  write_zeros(data_start - written);
  for (size_t i = 0u; i < tensors.size(); ++i) {
    const uint64_t target = data_start + offsets[i];
    if (target > written) write_zeros(target - written);
    write_raw(tensors[i].bytes.data(), tensors[i].bytes.size());
  }
  out.flush();
  if (!out) {
    err = "write_biweave_gguf_v3: write failed for '" + out_path.string() + "'";
    return false;
  }
  return true;
}

}  // namespace kps::keel::biweave_q8
