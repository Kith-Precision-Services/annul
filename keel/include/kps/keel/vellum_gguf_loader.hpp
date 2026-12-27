// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 GGUF v3 mmap reader, metadata extractor, and strict
// weight binding contract for Vellum (Inkling-2-Mini 24->48 looped MoE with
// Mix-a padded-down 1280 experts) and DSpark (3-layer Block-8 Markov drafter).
// Zero llama.cpp, zero ggml, zero Strata, zero zstd dependencies.
#pragma once

#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/vellum_hip_backend.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace kps::keel {

// GGUF v3 scalar/array metadata type tags (per public GGUF v3 file specification).
enum class GgufValueType : uint32_t {
  Uint8 = 0,
  Int8 = 1,
  Uint16 = 2,
  Int16 = 3,
  Uint32 = 4,
  Int32 = 5,
  Float32 = 6,
  Bool = 7,
  String = 8,
  Array = 9,
  Uint64 = 10,
  Int64 = 11,
  Float64 = 12,
};

struct GgufMetadataValue {
  GgufValueType type{GgufValueType::Uint32};
  GgufValueType array_elem_type{GgufValueType::Uint32};
  uint64_t array_count{0};
  std::variant<std::monostate, uint64_t, int64_t, double, bool, std::string,
               std::vector<uint64_t>, std::vector<int64_t>, std::vector<double>,
               std::vector<bool>, std::vector<std::string>>
      data;

  [[nodiscard]] std::optional<uint64_t> as_u64() const noexcept {
    if (const auto* u = std::get_if<uint64_t>(&data)) return *u;
    if (const auto* i = std::get_if<int64_t>(&data)) {
      if (*i >= 0) return static_cast<uint64_t>(*i);
    }
    return std::nullopt;
  }

  [[nodiscard]] std::optional<int64_t> as_i64() const noexcept {
    if (const auto* i = std::get_if<int64_t>(&data)) return *i;
    if (const auto* u = std::get_if<uint64_t>(&data)) {
      if (*u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return static_cast<int64_t>(*u);
      }
    }
    return std::nullopt;
  }

  [[nodiscard]] std::optional<double> as_f64() const noexcept {
    if (const auto* d = std::get_if<double>(&data)) return *d;
    if (const auto* u = std::get_if<uint64_t>(&data)) return static_cast<double>(*u);
    if (const auto* i = std::get_if<int64_t>(&data)) return static_cast<double>(*i);
    return std::nullopt;
  }

  [[nodiscard]] std::optional<bool> as_bool() const noexcept {
    if (const auto* b = std::get_if<bool>(&data)) return *b;
    return std::nullopt;
  }

  [[nodiscard]] std::optional<std::string_view> as_string() const noexcept {
    if (const auto* s = std::get_if<std::string>(&data)) return std::string_view(*s);
    return std::nullopt;
  }
};

// Bytes that exist only once they are written where they will live (a tensor gathered from several
// parts of another container). The view's `data` then holds the blob's headers alone, enough to
// read its shape; `n_bytes` is the whole blob, which write() fills.
struct DeferredTensorBytes {
  virtual ~DeferredTensorBytes() = default;
  virtual void write(uint8_t* dst) const = 0;
};

struct GgufTensorView {
  std::string name;
  VellumQuantFormat format{VellumQuantFormat::F32};
  uint32_t raw_type_id{0};
  uint32_t n_dims{0};
  std::array<uint64_t, 4> ne{1, 1, 1, 1};
  uint64_t rel_offset{0};
  uint64_t abs_offset{0};
  size_t n_bytes{0};
  const uint8_t* data{nullptr};
  const DeferredTensorBytes* deferred{nullptr};

  [[nodiscard]] bool valid() const noexcept { return data != nullptr && n_bytes > 0; }

  [[nodiscard]] std::span<const uint8_t> bytes() const noexcept {
    return {data, n_bytes};
  }
};

// Supported GGUF tensor type decoder matching VellumQuantFormat + e8_lattice_quant.
[[nodiscard]] constexpr std::optional<VellumQuantFormat> gguf_type_to_vellum_format(
    uint32_t raw_type) noexcept {
  switch (raw_type) {
    case 0: return VellumQuantFormat::F32;
    case 1: return VellumQuantFormat::F16;
    case 2: return VellumQuantFormat::Q4_0;
    case 8: return VellumQuantFormat::Q8_0;
    case 16: return VellumQuantFormat::IQ2_XXS;
    case 21: return VellumQuantFormat::IQ3_S;
    case 22: return VellumQuantFormat::IQ2_S;
    case 30: return VellumQuantFormat::BF16;
    case 39: return VellumQuantFormat::MXFP4;
    default: return std::nullopt;
  }
}

// Sanity checks tying VellumQuantFormat block sizes to e8_lattice_quant constants.
static_assert(quant_block_elements(VellumQuantFormat::Q4_0) == 32u);
static_assert(quant_block_bytes(VellumQuantFormat::Q4_0) == 18u);
static_assert(quant_block_elements(VellumQuantFormat::Q8_0) == quant::kQ8_0BlockElems);
static_assert(quant_block_bytes(VellumQuantFormat::Q8_0) == quant::kQ8_0BlockBytes);
static_assert(quant_block_elements(VellumQuantFormat::IQ2_XXS) == quant::kIq2XxsBlockElems);
static_assert(quant_block_bytes(VellumQuantFormat::IQ2_XXS) == quant::kIq2XxsBlockBytes);
static_assert(quant_block_elements(VellumQuantFormat::IQ2_S) == quant::kIq2SBlockElems);
static_assert(quant_block_bytes(VellumQuantFormat::IQ2_S) == quant::kIq2SBlockBytes);
static_assert(quant_block_elements(VellumQuantFormat::IQ3_S) == quant::kIq3SBlockElems);
static_assert(quant_block_bytes(VellumQuantFormat::IQ3_S) == quant::kIq3SBlockBytes);

// Overflow-checked exact tensor payload byte count for ne[0..3].
[[nodiscard]] inline std::optional<size_t> compute_gguf_tensor_bytes(
    VellumQuantFormat fmt, uint32_t n_dims, const std::array<uint64_t, 4>& ne) noexcept {
  if (n_dims == 0 || n_dims > 4) return std::nullopt;
  for (uint32_t d = 0; d < n_dims; ++d) {
    if (ne[d] == 0) return std::nullopt;
  }
  const size_t row_bytes = quant_row_bytes(fmt, static_cast<size_t>(ne[0]));
  if (row_bytes == 0) return std::nullopt;
  uint64_t rows = 1;
  for (uint32_t d = 1; d < n_dims; ++d) {
    if (ne[d] > std::numeric_limits<uint64_t>::max() / rows) return std::nullopt;
    rows *= ne[d];
  }
  if (rows > std::numeric_limits<size_t>::max() / row_bytes) return std::nullopt;
  return static_cast<size_t>(rows) * row_bytes;
}

// RAII read-only POSIX mmap owner for GGUF files.
class GgufMappedFile {
 public:
  GgufMappedFile() = default;

  explicit GgufMappedFile(const std::string& path) { open_mmap(path); }

  ~GgufMappedFile() { reset(); }

  GgufMappedFile(const GgufMappedFile&) = delete;
  GgufMappedFile& operator=(const GgufMappedFile&) = delete;

  GgufMappedFile(GgufMappedFile&& other) noexcept
      : base_(std::exchange(other.base_, nullptr)),
        size_(std::exchange(other.size_, 0)),
        path_(std::move(other.path_)) {}

  GgufMappedFile& operator=(GgufMappedFile&& other) noexcept {
    if (this != &other) {
      reset();
      base_ = std::exchange(other.base_, nullptr);
      size_ = std::exchange(other.size_, 0);
      path_ = std::move(other.path_);
    }
    return *this;
  }

  void reset() noexcept {
    if (base_ != nullptr && size_ > 0) {
      ::munmap(const_cast<uint8_t*>(base_), size_);
    }
    base_ = nullptr;
    size_ = 0;
  }

  [[nodiscard]] const uint8_t* data() const noexcept { return base_; }
  [[nodiscard]] size_t size() const noexcept { return size_; }
  [[nodiscard]] const std::string& path() const noexcept { return path_; }
  [[nodiscard]] bool mapped() const noexcept { return base_ != nullptr && size_ > 0; }

 private:
  void open_mmap(const std::string& path) {
    if (path.empty()) throw std::invalid_argument("GGUF path must not be empty");
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      throw std::runtime_error("cannot open GGUF file '" + path + "': " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
      const int err = errno;
      ::close(fd);
      throw std::runtime_error("fstat failed on GGUF file '" + path + "': " + std::strerror(err));
    }
    if (!S_ISREG(st.st_mode) || st.st_size <= 0) {
      ::close(fd);
      throw std::runtime_error("GGUF path is not a non-empty regular file: " + path);
    }
    const auto fsz = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    const int err = errno;
    ::close(fd);
    if (ptr == MAP_FAILED) {
      throw std::runtime_error("mmap failed on GGUF file '" + path + "': " + std::strerror(err));
    }
    base_ = static_cast<const uint8_t*>(ptr);
    size_ = fsz;
    path_ = path;
  }

  const uint8_t* base_{nullptr};
  size_t size_{0};
  std::string path_;
};

// Parsed GGUF v3 document backed by either an mmap'd file or an in-memory buffer.
class GgufDocument {
 public:
  static constexpr uint32_t kDefaultAlignment = 32;
  static constexpr uint64_t kMaxKvCount = 65536;
  static constexpr uint64_t kMaxTensorCount = 65536;
  static constexpr uint64_t kMaxStringBytes = 16ull * 1024ull * 1024ull;
  static constexpr uint64_t kMaxRetainedArrayElems = 512;

  static GgufDocument open(const std::string& path) {
    GgufDocument doc;
    doc.mapping_ = GgufMappedFile(path);
    doc.parse_buffer({doc.mapping_.data(), doc.mapping_.size()});
    return doc;
  }

  static GgufDocument from_memory(std::span<const uint8_t> bytes) {
    GgufDocument doc;
    doc.parse_buffer(bytes);
    return doc;
  }

  [[nodiscard]] uint32_t version() const noexcept { return version_; }
  [[nodiscard]] uint32_t alignment() const noexcept { return alignment_; }
  [[nodiscard]] uint64_t data_offset() const noexcept { return data_offset_; }
  [[nodiscard]] size_t file_size() const noexcept { return file_size_; }

  [[nodiscard]] const std::unordered_map<std::string, GgufMetadataValue>& metadata() const noexcept {
    return metadata_;
  }
  [[nodiscard]] const std::vector<GgufTensorView>& tensors() const noexcept { return tensors_; }

  [[nodiscard]] const GgufMetadataValue* find_kv(std::string_view key) const {
    const auto it = metadata_.find(std::string(key));
    return it == metadata_.end() ? nullptr : &it->second;
  }

  [[nodiscard]] const GgufTensorView* find_tensor(std::string_view name) const {
    const auto it = tensor_index_.find(std::string(name));
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
  }

  [[nodiscard]] std::optional<std::string_view> kv_string(std::string_view key) const {
    const auto* v = find_kv(key);
    return v ? v->as_string() : std::nullopt;
  }

  [[nodiscard]] std::optional<uint64_t> kv_u64(std::string_view key) const {
    const auto* v = find_kv(key);
    return v ? v->as_u64() : std::nullopt;
  }

  [[nodiscard]] std::optional<double> kv_f64(std::string_view key) const {
    const auto* v = find_kv(key);
    return v ? v->as_f64() : std::nullopt;
  }

  [[nodiscard]] std::optional<bool> kv_bool(std::string_view key) const {
    const auto* v = find_kv(key);
    return v ? v->as_bool() : std::nullopt;
  }

 private:
  struct Reader {
    std::span<const uint8_t> buf;
    size_t pos{0};

    void require_avail(size_t n, const char* what) const {
      if (n > buf.size() - pos) {
        throw std::runtime_error(std::string("truncated GGUF stream while reading ") + what);
      }
    }

    template <class T>
    T read_le(const char* what) {
      require_avail(sizeof(T), what);
      T val{};
      std::memcpy(&val, buf.data() + pos, sizeof(T));
      pos += sizeof(T);
      return val;
    }

    std::string read_string(const char* what) {
      const uint64_t len = read_le<uint64_t>(what);
      if (len > kMaxStringBytes) {
        throw std::runtime_error(std::string("GGUF string length exceeds bound: ") + what);
      }
      require_avail(static_cast<size_t>(len), what);
      std::string s(reinterpret_cast<const char*>(buf.data() + pos), static_cast<size_t>(len));
      pos += static_cast<size_t>(len);
      return s;
    }

    void skip_bytes(uint64_t n, const char* what) {
      if (n > buf.size() - pos) {
        throw std::runtime_error(std::string("truncated GGUF stream while skipping ") + what);
      }
      pos += static_cast<size_t>(n);
    }
  };

  static size_t scalar_size(GgufValueType t) {
    switch (t) {
      case GgufValueType::Uint8:
      case GgufValueType::Int8:
      case GgufValueType::Bool:
        return 1;
      case GgufValueType::Uint16:
      case GgufValueType::Int16:
        return 2;
      case GgufValueType::Uint32:
      case GgufValueType::Int32:
      case GgufValueType::Float32:
        return 4;
      case GgufValueType::Uint64:
      case GgufValueType::Int64:
      case GgufValueType::Float64:
        return 8;
      default:
        return 0;
    }
  }

  static GgufMetadataValue read_value(Reader& r, GgufValueType t, bool retain_large_array) {
    GgufMetadataValue out;
    out.type = t;
    switch (t) {
      case GgufValueType::Uint8: out.data = uint64_t(r.read_le<uint8_t>("u8")); return out;
      case GgufValueType::Int8: out.data = int64_t(r.read_le<int8_t>("i8")); return out;
      case GgufValueType::Uint16: out.data = uint64_t(r.read_le<uint16_t>("u16")); return out;
      case GgufValueType::Int16: out.data = int64_t(r.read_le<int16_t>("i16")); return out;
      case GgufValueType::Uint32: out.data = uint64_t(r.read_le<uint32_t>("u32")); return out;
      case GgufValueType::Int32: out.data = int64_t(r.read_le<int32_t>("i32")); return out;
      case GgufValueType::Float32: out.data = double(r.read_le<float>("f32")); return out;
      case GgufValueType::Bool: {
        const uint8_t b = r.read_le<uint8_t>("bool");
        if (b > 1) throw std::runtime_error("invalid GGUF bool byte");
        out.data = (b != 0);
        return out;
      }
      case GgufValueType::String: out.data = r.read_string("kv string"); return out;
      case GgufValueType::Uint64: out.data = r.read_le<uint64_t>("u64"); return out;
      case GgufValueType::Int64: out.data = r.read_le<int64_t>("i64"); return out;
      case GgufValueType::Float64: out.data = r.read_le<double>("f64"); return out;
      case GgufValueType::Array: {
        const uint32_t raw_et = r.read_le<uint32_t>("array elem type");
        if (raw_et > static_cast<uint32_t>(GgufValueType::Float64) ||
            raw_et == static_cast<uint32_t>(GgufValueType::Array)) {
          throw std::runtime_error("unsupported GGUF array element type");
        }
        const auto et = static_cast<GgufValueType>(raw_et);
        const uint64_t cnt = r.read_le<uint64_t>("array count");
        out.array_elem_type = et;
        out.array_count = cnt;

        const bool keep = retain_large_array && cnt <= kMaxRetainedArrayElems;
        if (!keep) {
          if (et == GgufValueType::String) {
            for (uint64_t i = 0; i < cnt; ++i) {
              const uint64_t slen = r.read_le<uint64_t>("array string len");
              if (slen > kMaxStringBytes) {
                throw std::runtime_error("GGUF array string exceeds bound");
              }
              r.skip_bytes(slen, "array string bytes");
            }
          } else {
            const size_t esz = scalar_size(et);
            if (esz == 0 || cnt > std::numeric_limits<uint64_t>::max() / esz) {
              throw std::runtime_error("GGUF array byte extent overflow");
            }
            r.skip_bytes(cnt * esz, "array scalar bytes");
          }
          return out;
        }

        if (et == GgufValueType::Bool) {
          std::vector<bool> arr;
          arr.reserve(static_cast<size_t>(cnt));
          for (uint64_t i = 0; i < cnt; ++i) {
            const uint8_t b = r.read_le<uint8_t>("array bool");
            if (b > 1) throw std::runtime_error("invalid GGUF bool element in array");
            arr.push_back(b != 0);
          }
          out.data = std::move(arr);
        } else if (et == GgufValueType::String) {
          std::vector<std::string> arr;
          arr.reserve(static_cast<size_t>(cnt));
          for (uint64_t i = 0; i < cnt; ++i) arr.push_back(r.read_string("array str"));
          out.data = std::move(arr);
        } else if (et == GgufValueType::Float32 || et == GgufValueType::Float64) {
          std::vector<double> arr;
          arr.reserve(static_cast<size_t>(cnt));
          for (uint64_t i = 0; i < cnt; ++i) {
            arr.push_back(et == GgufValueType::Float32 ? double(r.read_le<float>("array f32"))
                                                       : r.read_le<double>("array f64"));
          }
          out.data = std::move(arr);
        } else if (et == GgufValueType::Int8 || et == GgufValueType::Int16 ||
                   et == GgufValueType::Int32 || et == GgufValueType::Int64) {
          std::vector<int64_t> arr;
          arr.reserve(static_cast<size_t>(cnt));
          for (uint64_t i = 0; i < cnt; ++i) {
            const auto elem = read_value(r, et, false);
            arr.push_back(*elem.as_i64());
          }
          out.data = std::move(arr);
        } else {
          std::vector<uint64_t> arr;
          arr.reserve(static_cast<size_t>(cnt));
          for (uint64_t i = 0; i < cnt; ++i) {
            const auto elem = read_value(r, et, false);
            arr.push_back(*elem.as_u64());
          }
          out.data = std::move(arr);
        }
        return out;
      }
    }
    throw std::runtime_error("unknown GGUF metadata value type");
  }

  static uint64_t align_up(uint64_t v, uint32_t align) {
    const uint64_t mask = static_cast<uint64_t>(align) - 1u;
    if (v > std::numeric_limits<uint64_t>::max() - mask) {
      throw std::runtime_error("GGUF alignment overflow");
    }
    return (v + mask) & ~mask;
  }

  void parse_buffer(std::span<const uint8_t> buf) {
    file_size_ = buf.size();
    Reader r{buf, 0};
    r.require_avail(24, "GGUF header");
    if (std::memcmp(buf.data(), "GGUF", 4) != 0) {
      throw std::runtime_error("invalid GGUF magic bytes");
    }
    r.pos = 4;
    version_ = r.read_le<uint32_t>("version");
    if (version_ != 3) {
      throw std::runtime_error("unsupported GGUF version (expected v3, got " +
                               std::to_string(version_) + ")");
    }
    const uint64_t n_tensors = r.read_le<uint64_t>("n_tensors");
    const uint64_t n_kv = r.read_le<uint64_t>("n_kv");
    if (n_tensors > kMaxTensorCount) throw std::runtime_error("GGUF tensor count exceeds bound");
    if (n_kv > kMaxKvCount) throw std::runtime_error("GGUF KV count exceeds bound");

    metadata_.reserve(static_cast<size_t>(n_kv));
    for (uint64_t i = 0; i < n_kv; ++i) {
      std::string key = r.read_string("kv key");
      const uint32_t raw_vt = r.read_le<uint32_t>("kv type");
      if (raw_vt > static_cast<uint32_t>(GgufValueType::Float64)) {
        throw std::runtime_error("invalid GGUF metadata type tag for key: " + key);
      }
      const bool retain = key.rfind("tokenizer.", 0) != 0;
      auto val = read_value(r, static_cast<GgufValueType>(raw_vt), retain);
      if (!metadata_.emplace(std::move(key), std::move(val)).second) {
        throw std::runtime_error("duplicate GGUF metadata key");
      }
    }

    alignment_ = kDefaultAlignment;
    if (const auto align_kv = kv_u64("general.alignment")) {
      if (*align_kv == 0 || *align_kv > (1ull << 20) || ((*align_kv & (*align_kv - 1u)) != 0)) {
        throw std::runtime_error("invalid GGUF general.alignment (must be power of two)");
      }
      alignment_ = static_cast<uint32_t>(*align_kv);
    }

    tensors_.reserve(static_cast<size_t>(n_tensors));
    tensor_index_.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
      GgufTensorView tv;
      tv.name = r.read_string("tensor name");
      if (tv.name.empty()) throw std::runtime_error("empty GGUF tensor name");
      tv.n_dims = r.read_le<uint32_t>("tensor n_dims");
      if (tv.n_dims == 0 || tv.n_dims > 4) {
        throw std::runtime_error("invalid tensor n_dims for: " + tv.name);
      }
      tv.ne = {1, 1, 1, 1};
      for (uint32_t d = 0; d < tv.n_dims; ++d) {
        tv.ne[d] = r.read_le<uint64_t>("tensor dim");
        if (tv.ne[d] == 0) throw std::runtime_error("zero tensor dimension for: " + tv.name);
      }
      tv.raw_type_id = r.read_le<uint32_t>("tensor type");
      tv.rel_offset = r.read_le<uint64_t>("tensor offset");
      if (tv.raw_type_id == 24u) {
        // GGML_TYPE_I8 raw byte container (e.g. canonical "FTQ2" / "FM2E" packed payloads).
        tv.format = VellumQuantFormat::F32;
        uint64_t total_elems = 1;
        for (uint32_t d = 0; d < tv.n_dims; ++d) {
          if (tv.ne[d] > std::numeric_limits<uint64_t>::max() / total_elems) {
            throw std::runtime_error("tensor byte size overflow for: " + tv.name);
          }
          total_elems *= tv.ne[d];
        }
        if (total_elems > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
          throw std::runtime_error("tensor byte size exceeds size_t for: " + tv.name);
        }
        tv.n_bytes = static_cast<size_t>(total_elems);
      } else {
        const auto fmt = gguf_type_to_vellum_format(tv.raw_type_id);
        if (!fmt) {
          throw std::runtime_error("unsupported GGUF tensor quant format " +
                                   std::to_string(tv.raw_type_id) + " for: " + tv.name);
        }
        tv.format = *fmt;
        const auto nbytes = compute_gguf_tensor_bytes(tv.format, tv.n_dims, tv.ne);
        if (!nbytes) {
          throw std::runtime_error("invalid tensor shape/block alignment for: " + tv.name);
        }
        tv.n_bytes = *nbytes;
      }
      if ((tv.rel_offset % alignment_) != 0) {
        throw std::runtime_error("tensor offset misaligned for: " + tv.name);
      }
      if (!tensor_index_.emplace(tv.name, tensors_.size()).second) {
        throw std::runtime_error("duplicate GGUF tensor name: " + tv.name);
      }
      tensors_.push_back(std::move(tv));
    }

    data_offset_ = align_up(static_cast<uint64_t>(r.pos), alignment_);
    if (data_offset_ > buf.size()) {
      throw std::runtime_error("GGUF data section offset exceeds file size");
    }
    for (auto& tv : tensors_) {
      if (tv.rel_offset > buf.size() - data_offset_) {
        throw std::runtime_error("GGUF tensor offset exceeds file size: " + tv.name);
      }
      tv.abs_offset = data_offset_ + tv.rel_offset;
      if (tv.n_bytes > buf.size() - tv.abs_offset) {
        throw std::runtime_error("GGUF tensor payload truncated: " + tv.name);
      }
      tv.data = buf.data() + tv.abs_offset;
    }
  }

  GgufMappedFile mapping_;
  uint32_t version_{0};
  uint32_t alignment_{kDefaultAlignment};
  uint64_t data_offset_{0};
  size_t file_size_{0};
  std::unordered_map<std::string, GgufMetadataValue> metadata_;
  std::vector<GgufTensorView> tensors_;
  std::unordered_map<std::string, size_t> tensor_index_;
};

// ---------------------------------------------------------------------------
// Extended metadata + weight bindings for Vellum (inkling2_loop & inkling2)
// ---------------------------------------------------------------------------
struct VellumExtendedConfig {
  std::string arch_name{"inkling2_loop"};
  VellumArchConfig arch{};
  uint32_t vocab_padded{201024};
  uint32_t context_length{1048576};
  uint32_t attn_res_block_size{6};
  uint32_t loop_gate_rank{64};
  bool loop_varying{false};
  float situ_beta{4.0f};
  float situ_linear_beta{25.0f};
  uint32_t log_scale_floor{8192};
  float log_scale_alpha{0.1f};
  std::vector<bool> sliding_window_pattern;  // true = SWA, false = Global
};

struct VellumLoopControllerWeights {
  GgufTensorView msg_query;
  GgufTensorView q_down, q_forget, q_gain;
  GgufTensorView k_down, k_forget, k_gain;
  GgufTensorView v_down, v_forget, v_gain;
  GgufTensorView ffn_down, ffn_forget, ffn_gain;
};

struct VellumLayerWeights {
  int32_t layer_index{0};
  int32_t n_experts{0};
  int32_t inter{0};
  bool is_swa{true};
  bool is_loop_layer{false};
  bool mixa_padded_down{false};
  size_t gu_expert_stride_bytes{0};
  size_t dn_expert_stride_bytes{0};

  // Core attention & shortconv weights (attn_norm is present on SWA layers; global layers use q/k/v_inp_norm)
  std::optional<GgufTensorView> attn_norm;
  GgufTensorView attn_q;
  GgufTensorView attn_k;
  GgufTensorView attn_v;
  GgufTensorView attn_gate;
  GgufTensorView attn_output;
  GgufTensorView attn_k_conv;
  GgufTensorView attn_v_conv;
  GgufTensorView attn_post_conv;
  GgufTensorView attn_q_clip;
  GgufTensorView attn_rel;
  GgufTensorView attn_rel_bias;
  GgufTensorView attn_rel_clip;
  GgufTensorView attn_sink_proj;

  // Optional AttnRes query (present on layers >= 1)
  std::optional<GgufTensorView> attn_res_query;

  // Global-layer extra input norms & conv projections (present when !is_swa)
  std::optional<GgufTensorView> attn_q_inp_norm;
  std::optional<GgufTensorView> attn_k_inp_norm;
  std::optional<GgufTensorView> attn_v_inp_norm;
  std::optional<GgufTensorView> attn_k_conv_proj;
  std::optional<GgufTensorView> attn_v_conv_proj;

  // MoE FFN weights
  GgufTensorView ffn_norm;
  GgufTensorView ffn_gate_inp;
  GgufTensorView exp_probs_b;
  GgufTensorView ffn_gate_up_exps;
  GgufTensorView ffn_down_exps;
  GgufTensorView ffn_post_conv;
  GgufTensorView ffn_res_query;

  // Loop controller weights (present on loop_start <= l < loop_end)
  std::optional<VellumLoopControllerWeights> loop_ctrl;
};

struct VellumModelWeights {
  VellumExtendedConfig config{};
  GgufTensorView token_embd;
  GgufTensorView token_embd_norm;
  GgufTensorView output;
  GgufTensorView output_norm;
  GgufTensorView output_res_query;
  std::vector<VellumLayerWeights> layers;
  size_t bound_tensor_count{0};
  size_t total_weight_bytes{0};
  size_t mixa_padded_down_layers{0};
};

// ---------------------------------------------------------------------------
// Extended metadata + weight bindings for DSpark (dflash)
// ---------------------------------------------------------------------------
struct VellumDSparkExtendedConfig {
  VellumDSparkConfig arch{};
  uint32_t vocab_padded{201024};
  uint32_t vocab_unpadded{200058};
  uint32_t context_length{1048576};
  float rms_eps{1e-6f};
  float logit_softcap{30.0f};
  bool causal{false};
  bool has_markov_context{false};
  bool has_confidence_head{false};
  bool sample_from_anchor{false};
  uint32_t rope_dims{0};
  float rope_freq_base{1000000.0f};
  std::vector<int32_t> target_layers;
  std::vector<bool> sliding_window_pattern;
};

struct VellumDSparkLayerWeights {
  int32_t layer_index{0};
  bool is_swa{true};
  GgufTensorView attn_norm;
  GgufTensorView attn_q;
  GgufTensorView attn_k;
  GgufTensorView attn_v;
  GgufTensorView attn_output;
  GgufTensorView attn_k_ctx;
  GgufTensorView attn_v_ctx;
  GgufTensorView attn_q_norm;
  GgufTensorView attn_k_norm;
  GgufTensorView attn_k_ctx_norm;
  GgufTensorView ffn_norm;
  GgufTensorView ffn_gate;
  GgufTensorView ffn_up;
  GgufTensorView ffn_down;
  // Variant-specific context norm/mix (dspark_v1 uses dflare_norm; v2 uses ctx_norm + ctx_mix)
  std::optional<GgufTensorView> dflare_norm;
  std::optional<GgufTensorView> ctx_norm;
  std::optional<GgufTensorView> ctx_mix;
};

struct VellumDSparkWeights {
  VellumDSparkExtendedConfig config{};
  GgufTensorView output_norm;
  GgufTensorView mask_embd;
  GgufTensorView joint_proj_weight;
  GgufTensorView joint_proj_bias;
  GgufTensorView markov_w1;
  // Variant v1 (Q8_0_Old)
  std::optional<GgufTensorView> dspark_fuse;
  std::optional<GgufTensorView> dspark_norm;
  std::optional<GgufTensorView> dspark_hidden_out_weight;
  std::optional<GgufTensorView> dspark_hidden_out_bias;
  // Variant v2 (BF16 has_markov_context)
  std::optional<GgufTensorView> token_embd_norm;
  std::optional<GgufTensorView> markov_ctx_mix;
  std::optional<GgufTensorView> markov_ctx_norm;
  std::optional<GgufTensorView> markov_w2;
  std::optional<GgufTensorView> markov_w2_bias;
  std::vector<VellumDSparkLayerWeights> layers;
  size_t bound_tensor_count{0};
  size_t total_weight_bytes{0};
};

namespace gguf_detail {

inline uint32_t require_u32_kv(const GgufDocument& doc, std::string_view key) {
  const auto v = doc.kv_u64(key);
  if (!v || *v > std::numeric_limits<uint32_t>::max()) {
    throw std::runtime_error("missing or invalid required GGUF uint32 KV: " + std::string(key));
  }
  return static_cast<uint32_t>(*v);
}

inline std::vector<uint32_t> read_u32_or_arr_kv(const GgufDocument& doc,
                                               std::string_view key,
                                               size_t expected_len) {
  const auto* kv = doc.find_kv(key);
  if (!kv) throw std::runtime_error("missing required GGUF uint32/array KV: " + std::string(key));
  if (expected_len == 0) {
    throw std::runtime_error("expected_len must be > 0 for KV: " + std::string(key));
  }
  if (const auto scalar = kv->as_u64()) {
    if (*scalar == 0 || *scalar > std::numeric_limits<uint32_t>::max()) {
      throw std::runtime_error("out-of-range scalar KV: " + std::string(key));
    }
    return std::vector<uint32_t>(expected_len, static_cast<uint32_t>(*scalar));
  }
  if (const auto* arr = std::get_if<std::vector<uint64_t>>(&kv->data)) {
    if (arr->size() != expected_len) {
      throw std::runtime_error("array length mismatch for KV: " + std::string(key) +
                               " (got " + std::to_string(arr->size()) + ", expected " +
                               std::to_string(expected_len) + ")");
    }
    std::vector<uint32_t> out;
    out.reserve(expected_len);
    for (uint64_t x : *arr) {
      if (x == 0 || x > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("out-of-range array element for KV: " + std::string(key));
      }
      out.push_back(static_cast<uint32_t>(x));
    }
    return out;
  }
  if (const auto* arr = std::get_if<std::vector<int64_t>>(&kv->data)) {
    if (arr->size() != expected_len) {
      throw std::runtime_error("array length mismatch for KV: " + std::string(key) +
                               " (got " + std::to_string(arr->size()) + ", expected " +
                               std::to_string(expected_len) + ")");
    }
    std::vector<uint32_t> out;
    out.reserve(expected_len);
    for (int64_t x : *arr) {
      if (x <= 0 || x > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("out-of-range signed array element for KV: " + std::string(key));
      }
      out.push_back(static_cast<uint32_t>(x));
    }
    return out;
  }
  throw std::runtime_error("invalid scalar/array KV type: " + std::string(key));
}

inline uint32_t read_head_count_kv(const GgufDocument& doc, std::string_view key) {
  const auto* kv = doc.find_kv(key);
  if (!kv) throw std::runtime_error("missing required head count KV: " + std::string(key));
  if (const auto scalar = kv->as_u64()) {
    if (*scalar == 0 || *scalar > std::numeric_limits<uint32_t>::max()) {
      throw std::runtime_error("out-of-range head count KV: " + std::string(key));
    }
    return static_cast<uint32_t>(*scalar);
  }
  if (const auto* arr = std::get_if<std::vector<uint64_t>>(&kv->data); arr && !arr->empty()) {
    const uint64_t first = arr->front();
    if (first == 0 || first > std::numeric_limits<uint32_t>::max()) {
      throw std::runtime_error("out-of-range head count array value for: " + std::string(key));
    }
    for (uint64_t x : *arr) {
      if (x != first) {
        throw std::runtime_error("non-uniform head count array unsupported for: " + std::string(key));
      }
    }
    return static_cast<uint32_t>(first);
  }
  if (const auto* arr = std::get_if<std::vector<int64_t>>(&kv->data); arr && !arr->empty()) {
    const int64_t first = arr->front();
    if (first <= 0 || first > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::runtime_error("out-of-range signed head count array value for: " + std::string(key));
    }
    for (int64_t x : *arr) {
      if (x != first) {
        throw std::runtime_error("non-uniform head count array unsupported for: " + std::string(key));
      }
    }
    return static_cast<uint32_t>(first);
  }
  throw std::runtime_error("invalid head count KV type: " + std::string(key));
}

inline GgufTensorView require_tensor(const GgufDocument& doc, const std::string& name,
                                     uint32_t expected_dims,
                                     std::array<uint64_t, 4> expected_ne,
                                     size_t& bound_count, size_t& total_bytes) {
  const auto* tv = doc.find_tensor(name);
  if (!tv) throw std::runtime_error("missing required GGUF tensor: " + name);
  if (tv->n_dims != expected_dims) {
    throw std::runtime_error("unexpected tensor rank for " + name + " (got " +
                             std::to_string(tv->n_dims) + ", expected " +
                             std::to_string(expected_dims) + ")");
  }
  for (uint32_t d = 0; d < expected_dims; ++d) {
    if (expected_ne[d] != 0 && tv->ne[d] != expected_ne[d]) {
      throw std::runtime_error("unexpected tensor dim[" + std::to_string(d) + "] for " + name +
                               " (got " + std::to_string(tv->ne[d]) + ", expected " +
                               std::to_string(expected_ne[d]) + ")");
    }
  }
  ++bound_count;
  total_bytes += tv->n_bytes;
  return *tv;
}

inline std::optional<GgufTensorView> optional_tensor(const GgufDocument& doc,
                                                     const std::string& name,
                                                     uint32_t expected_dims,
                                                     std::array<uint64_t, 4> expected_ne,
                                                     size_t& bound_count, size_t& total_bytes) {
  if (!doc.find_tensor(name)) return std::nullopt;
  return require_tensor(doc, name, expected_dims, expected_ne, bound_count, total_bytes);
}

}  // namespace gguf_detail

inline VellumExtendedConfig extract_vellum_arch_config(const GgufDocument& doc) {
  const auto arch_name = doc.kv_string("general.architecture");
  if (!arch_name || (*arch_name != "inkling2_loop" && *arch_name != "inkling2")) {
    throw std::runtime_error("expected general.architecture == 'inkling2_loop' or 'inkling2'");
  }
  const std::string prefix(*arch_name);
  const auto key = [&](std::string_view suffix) { return prefix + "." + std::string(suffix); };

  VellumExtendedConfig ext;
  ext.arch_name = prefix;
  auto& a = ext.arch;
  a.is_looped = (*arch_name == "inkling2_loop");
  a.n_phys_layers = static_cast<int32_t>(gguf_detail::require_u32_kv(doc, key("block_count")));
  if (a.n_phys_layers <= 0 || a.n_phys_layers > kVellumMaxPhysLayers) {
    throw std::runtime_error("invalid block_count in " + prefix);
  }
  const size_t n_phys = static_cast<size_t>(a.n_phys_layers);

  if (a.is_looped) {
    ext.context_length = gguf_detail::require_u32_kv(doc, key("context_length"));
  } else {
    ext.context_length = static_cast<uint32_t>(doc.kv_u64(key("context_length")).value_or(1048576));
  }
  a.hidden = static_cast<int32_t>(gguf_detail::require_u32_kv(doc, key("embedding_length")));

  const std::string ffn_key = doc.find_kv(key("expert_feed_forward_length"))
                                  ? key("expert_feed_forward_length")
                                  : key("feed_forward_length");
  const auto layer_ffn = gguf_detail::read_u32_or_arr_kv(doc, ffn_key, n_phys);
  uint32_t max_inter = 0;
  for (size_t l = 0; l < n_phys; ++l) {
    a.layer_inter[l] = static_cast<int32_t>(layer_ffn[l]);
    max_inter = std::max(max_inter, layer_ffn[l]);
  }
  a.inter = static_cast<int32_t>(max_inter);
  a.stored_down_inter = a.inter;

  const auto layer_exp = gguf_detail::read_u32_or_arr_kv(doc, key("expert_count"), n_phys);
  uint32_t min_exp = std::numeric_limits<uint32_t>::max();
  uint32_t max_exp = 0;
  for (size_t l = 0; l < n_phys; ++l) {
    if (layer_exp[l] > static_cast<uint32_t>(kVellumMaxExperts)) {
      throw std::runtime_error("expert_count exceeds kVellumMaxExperts at layer " + std::to_string(l));
    }
    a.layer_n_experts[l] = static_cast<int32_t>(layer_exp[l]);
    min_exp = std::min(min_exp, layer_exp[l]);
    max_exp = std::max(max_exp, layer_exp[l]);
  }
  a.n_experts = static_cast<int32_t>(max_exp);
  a.has_ragged_experts = (min_exp != max_exp);

  a.top_k = static_cast<int32_t>(gguf_detail::require_u32_kv(doc, key("expert_used_count")));
  if (a.top_k <= 0 || static_cast<uint32_t>(a.top_k) > min_exp) {
    throw std::runtime_error("expert_used_count exceeds minimum layer expert_count");
  }

  const auto q_heads = gguf_detail::read_u32_or_arr_kv(doc, key("attention.head_count"), n_phys);
  const auto kv_heads = gguf_detail::read_u32_or_arr_kv(doc, key("attention.head_count_kv"), n_phys);
  for (size_t l = 0; l < n_phys; ++l) {
    if (q_heads[l] % kv_heads[l] != 0) {
      throw std::runtime_error("attention.head_count not divisible by head_count_kv at layer " + std::to_string(l));
    }
    a.layer_n_q_heads[l] = static_cast<int32_t>(q_heads[l]);
    a.layer_n_kv_heads[l] = static_cast<int32_t>(kv_heads[l]);
  }
  a.n_q_heads = a.layer_n_q_heads[0];
  a.n_kv_heads = a.layer_n_kv_heads[0];

  a.head_dim = static_cast<int32_t>(gguf_detail::require_u32_kv(doc, key("attention.key_length")));
  a.swa_window = static_cast<int32_t>(doc.kv_u64(key("attention.sliding_window")).value_or(1024));
  a.swa_ring = ((a.swa_window + 63) / 64) * 64;
  a.shortconv_taps = static_cast<int32_t>(doc.kv_u64(key("shortconv.l_cache")).value_or(4));
  a.d_rel = static_cast<int32_t>(doc.kv_u64(key("attention.relative_length")).value_or(16));
  a.rel_extent = static_cast<int32_t>(doc.kv_u64(key("attention.relative_extent")).value_or(1024));

  if (a.is_looped) {
    a.loop_start = static_cast<int32_t>(doc.kv_u64(key("loop.start")).value_or(6));
    a.loop_end = static_cast<int32_t>(doc.kv_u64(key("loop.end")).value_or(18));
    a.loop_repeats = static_cast<int32_t>(doc.kv_u64(key("loop.count")).value_or(3));
    if (a.loop_end < a.loop_start || a.loop_end > a.n_phys_layers || a.loop_repeats < 1) {
      throw std::runtime_error("invalid inkling2_loop loop bounds");
    }
    const int32_t loop_span = a.loop_end - a.loop_start;
    a.n_visits = a.n_phys_layers + loop_span * (a.loop_repeats - 1);
    ext.loop_gate_rank = static_cast<uint32_t>(doc.kv_u64(key("loop.gate_rank")).value_or(64));
    ext.loop_varying = doc.kv_bool(key("loop.varying")).value_or(false);
  } else {
    a.loop_start = 0;
    a.loop_end = 0;
    a.loop_repeats = 1;
    a.n_visits = a.n_phys_layers;
    ext.loop_gate_rank = 0;
    ext.loop_varying = false;
  }

  ext.vocab_padded = static_cast<uint32_t>(doc.kv_u64(key("vocab_size")).value_or(201024));
  uint64_t unpadded_default = ext.vocab_padded;
  if (const auto* tok_kv = doc.find_kv("tokenizer.ggml.tokens");
      tok_kv && tok_kv->array_count > 0 && tok_kv->array_count <= ext.vocab_padded) {
    unpadded_default = tok_kv->array_count;
  }
  a.vocab_padded = static_cast<int32_t>(ext.vocab_padded);
  a.vocab_unpadded = static_cast<int32_t>(
      doc.kv_u64(key("vocab_size_unpadded")).value_or(unpadded_default));
  a.vocab_size = a.vocab_unpadded;
  a.eos_token_id = static_cast<int32_t>(doc.kv_u64("tokenizer.ggml.eos_token_id").value_or(200006));
  a.rms_eps = static_cast<float>(doc.kv_f64(key("attention.layer_norm_rms_epsilon")).value_or(1e-6));
  a.qk_l2_clip = static_cast<float>(doc.kv_f64(key("attention.qk_clip")).value_or(22.6274166));
  a.rel_l2_clip = static_cast<float>(doc.kv_f64(key("attention.relative_clip")).value_or(8.0));
  a.logit_softcap = static_cast<float>(doc.kv_f64(key("final_logit_softcapping")).value_or(30.0));
  a.route_scale = static_cast<float>(doc.kv_f64(key("expert_weights_scale")).value_or(8.0));

  ext.attn_res_block_size = static_cast<uint32_t>(doc.kv_u64(key("attn_res.block_size")).value_or(6));
  a.attn_res_block_size = static_cast<int32_t>(ext.attn_res_block_size);
  ext.situ_beta = static_cast<float>(doc.kv_f64(key("activation.situ_beta")).value_or(4.0));
  ext.situ_linear_beta = static_cast<float>(doc.kv_f64(key("activation.situ_linear_beta")).value_or(25.0));
  ext.log_scale_floor = static_cast<uint32_t>(doc.kv_u64(key("attention.log_scale_floor")).value_or(8192));
  ext.log_scale_alpha = static_cast<float>(doc.kv_f64(key("attention.log_scale_alpha")).value_or(0.1));
  a.situ_beta = ext.situ_beta;
  a.situ_linear_beta = ext.situ_linear_beta;
  a.log_scale_floor = ext.log_scale_floor;
  a.log_scale_alpha = ext.log_scale_alpha;

  if (const auto* pat = doc.find_kv(key("attention.sliding_window_pattern"))) {
    if (const auto* barr = std::get_if<std::vector<bool>>(&pat->data)) {
      if (barr->size() != n_phys) {
        throw std::runtime_error("sliding_window_pattern length != block_count");
      }
      ext.sliding_window_pattern = *barr;
    }
  }
  if (ext.sliding_window_pattern.empty()) {
    ext.sliding_window_pattern.assign(n_phys, true);
    for (int32_t l = 5; l < a.n_phys_layers; l += 6) {
      ext.sliding_window_pattern[static_cast<size_t>(l)] = false;
    }
  }
  for (size_t l = 0; l < n_phys; ++l) {
    a.layer_is_swa[l] = ext.sliding_window_pattern[l];
  }
  if (!a.valid()) throw std::runtime_error("extracted VellumArchConfig failed validation");
  return ext;
}

inline VellumModelWeights bind_vellum_model_weights(const GgufDocument& doc) {
  using namespace gguf_detail;
  VellumModelWeights out;
  out.config = extract_vellum_arch_config(doc);
  const auto& a = out.config.arch;

  const uint64_t H = static_cast<uint64_t>(a.hidden);
  const uint64_t D = static_cast<uint64_t>(a.head_dim);
  const uint64_t DR = static_cast<uint64_t>(a.d_rel);
  const uint64_t RE = static_cast<uint64_t>(a.rel_extent);
  const uint64_t SWA_RE = static_cast<uint64_t>(a.swa_window);
  const uint64_t T = static_cast<uint64_t>(a.shortconv_taps);
  const uint64_t R = static_cast<uint64_t>(out.config.loop_gate_rank);
  const uint64_t VP = static_cast<uint64_t>(out.config.vocab_padded);

  size_t bound = 0;
  size_t bytes = 0;
  out.token_embd = require_tensor(doc, "token_embd.weight", 2, {H, VP, 1, 1}, bound, bytes);
  out.token_embd_norm = require_tensor(doc, "token_embd_norm.weight", 1, {H, 1, 1, 1}, bound, bytes);
  out.output = require_tensor(doc, "output.weight", 2, {H, VP, 1, 1}, bound, bytes);
  out.output_norm = require_tensor(doc, "output_norm.weight", 1, {H, 1, 1, 1}, bound, bytes);
  out.output_res_query = require_tensor(doc, "output_res_query.weight", 1, {H, 1, 1, 1}, bound, bytes);

  out.layers.reserve(static_cast<size_t>(a.n_phys_layers));
  uint64_t detected_stored_down_inter = static_cast<uint64_t>(a.inter);

  for (int32_t l = 0; l < a.n_phys_layers; ++l) {
    VellumLayerWeights lw;
    lw.layer_index = l;
    lw.is_swa = out.config.sliding_window_pattern[static_cast<size_t>(l)];
    lw.is_loop_layer = a.is_looped && (l >= a.loop_start && l < a.loop_end);
    const uint64_t E_l = static_cast<uint64_t>(a.experts_for_layer(l));
    const uint64_t I_l = static_cast<uint64_t>(a.inter_for_layer(l));
    const uint64_t HQ_l = static_cast<uint64_t>(
        a.layer_n_q_heads[static_cast<size_t>(l)] > 0 ? a.layer_n_q_heads[static_cast<size_t>(l)]
                                                      : a.n_q_heads);
    const uint64_t HKV_l = static_cast<uint64_t>(
        a.layer_n_kv_heads[static_cast<size_t>(l)] > 0 ? a.layer_n_kv_heads[static_cast<size_t>(l)]
                                                       : a.n_kv_heads);
    const uint64_t Q_l = HQ_l * D;
    const uint64_t KV_l = HKV_l * D;
    lw.n_experts = static_cast<int32_t>(E_l);
    lw.inter = static_cast<int32_t>(I_l);
    const std::string p = "blk." + std::to_string(l) + ".";

    if (lw.is_swa) {
      lw.attn_norm = require_tensor(doc, p + "attn_norm.weight", 1, {H, 1, 1, 1}, bound, bytes);
    }
    lw.attn_q = require_tensor(doc, p + "attn_q.weight", 2, {H, Q_l, 1, 1}, bound, bytes);
    lw.attn_k = require_tensor(doc, p + "attn_k.weight", 2, {H, KV_l, 1, 1}, bound, bytes);
    lw.attn_v = require_tensor(doc, p + "attn_v.weight", 2, {H, KV_l, 1, 1}, bound, bytes);
    lw.attn_gate = require_tensor(doc, p + "attn_gate.weight", 2, {H, Q_l, 1, 1}, bound, bytes);
    lw.attn_output = require_tensor(doc, p + "attn_output.weight", 2, {Q_l, H, 1, 1}, bound, bytes);
    lw.attn_k_conv = require_tensor(doc, p + "attn_k_conv.weight", 2, {T, KV_l, 1, 1}, bound, bytes);
    lw.attn_v_conv = require_tensor(doc, p + "attn_v_conv.weight", 2, {T, KV_l, 1, 1}, bound, bytes);
    lw.attn_post_conv = require_tensor(doc, p + "attn_post_conv.weight", 2, {T, H, 1, 1}, bound, bytes);
    lw.attn_q_clip = require_tensor(doc, p + "attn_q_clip.weight", 2, {D, HQ_l, 1, 1}, bound, bytes);
    lw.attn_rel = require_tensor(doc, p + "attn_rel.weight", 2, {H, DR * HQ_l, 1, 1}, bound, bytes);
    lw.attn_rel_bias = require_tensor(doc, p + "attn_rel_bias.weight", 2, {DR, 0, 1, 1}, bound, bytes);
    const uint64_t expected_rel_extent = lw.is_swa ? SWA_RE : RE;
    if (lw.attn_rel_bias.ne[1] != expected_rel_extent && lw.attn_rel_bias.ne[1] != RE) {
      throw std::runtime_error("unexpected attn_rel_bias extent at " + p + " (got " +
                               std::to_string(lw.attn_rel_bias.ne[1]) + ")");
    }
    lw.attn_rel_clip = require_tensor(doc, p + "attn_rel_clip.weight", 2, {DR, HQ_l, 1, 1}, bound, bytes);
    lw.attn_sink_proj = require_tensor(doc, p + "attn_sink_proj.weight", 2, {H, HQ_l, 1, 1}, bound, bytes);

    if (const auto* rq = doc.find_tensor(p + "attn_res_query.weight")) {
      const bool valid_swa =
          lw.is_swa && ((rq->n_dims == 1 && rq->ne[0] == H) ||
                        (rq->n_dims == 2 && rq->ne[0] == H && rq->ne[1] == 1));
      const bool valid_global = !lw.is_swa && rq->n_dims == 2 && rq->ne[0] == H && rq->ne[1] == 3;
      if (!valid_swa && !valid_global) {
        throw std::runtime_error("invalid attn_res_query shape at " + p);
      }
      lw.attn_res_query = *rq;
      ++bound;
      bytes += rq->n_bytes;
    } else if (l > 0) {
      throw std::runtime_error("missing required attn_res_query.weight at " + p);
    }

    if (!lw.is_swa) {
      const uint64_t conv_proj_cols = T * HKV_l;
      lw.attn_q_inp_norm = require_tensor(doc, p + "attn_q_inp_norm.weight", 1, {H, 1, 1, 1}, bound, bytes);
      lw.attn_k_inp_norm = require_tensor(doc, p + "attn_k_inp_norm.weight", 1, {H, 1, 1, 1}, bound, bytes);
      lw.attn_v_inp_norm = require_tensor(doc, p + "attn_v_inp_norm.weight", 1, {H, 1, 1, 1}, bound, bytes);
      lw.attn_k_conv_proj =
          require_tensor(doc, p + "attn_k_conv_proj.weight", 2, {H, conv_proj_cols, 1, 1}, bound, bytes);
      lw.attn_v_conv_proj =
          require_tensor(doc, p + "attn_v_conv_proj.weight", 2, {H, conv_proj_cols, 1, 1}, bound, bytes);
    }

    lw.ffn_norm = require_tensor(doc, p + "ffn_norm.weight", 1, {H, 1, 1, 1}, bound, bytes);
    lw.ffn_gate_inp = require_tensor(doc, p + "ffn_gate_inp.weight", 2, {H, E_l, 1, 1}, bound, bytes);
    if (auto bias_opt = optional_tensor(doc, p + "exp_probs_b.bias", 1, {E_l, 1, 1, 1}, bound, bytes)) {
      lw.exp_probs_b = *bias_opt;
    }
    lw.ffn_gate_up_exps = require_tensor(doc, p + "ffn_gate_up_exps.weight", 3, {H, 2 * I_l, E_l, 1}, bound, bytes);
    if ((lw.ffn_gate_up_exps.n_bytes % static_cast<size_t>(E_l)) != 0) {
      throw std::runtime_error("ffn_gate_up_exps byte size not divisible by layer expert count at " + p);
    }
    lw.gu_expert_stride_bytes = lw.ffn_gate_up_exps.n_bytes / static_cast<size_t>(E_l);
    lw.ffn_post_conv = require_tensor(doc, p + "ffn_post_conv.weight", 2, {T, H, 1, 1}, bound, bytes);
    lw.ffn_res_query = require_tensor(doc, p + "ffn_res_query.weight", 1, {H, 1, 1, 1}, bound, bytes);

    // Validate ffn_down_exps: either exact logical width (I_l) or Mix-a 1280 padded IQ contract.
    const auto* dn = doc.find_tensor(p + "ffn_down_exps.weight");
    if (!dn || dn->n_dims != 3 || dn->ne[1] != H || dn->ne[2] != E_l) {
      throw std::runtime_error("missing or malformed ffn_down_exps.weight at " + p);
    }
    if ((dn->n_bytes % static_cast<size_t>(E_l)) != 0) {
      throw std::runtime_error("ffn_down_exps byte size not divisible by layer expert count at " + p);
    }
    const size_t dn_expert_stride = dn->n_bytes / static_cast<size_t>(E_l);
    const VellumMixADownContract mixa{a.hidden, static_cast<int32_t>(I_l), 1280, static_cast<int32_t>(E_l)};
    if (dn->ne[0] == I_l) {
      lw.mixa_padded_down = false;
    } else if (a.is_looped && dn->ne[0] == static_cast<uint64_t>(mixa.stored_inter)) {
      if (!mixa.matches_down_tensor(lw.ffn_gate_up_exps.format, dn->format,
                                    dn->ne[0], dn->ne[1], dn->ne[2], dn_expert_stride)) {
        throw std::runtime_error("ffn_down_exps violates Mix-a 1280 IQ contract at " + p);
      }
      lw.mixa_padded_down = true;
      detected_stored_down_inter = dn->ne[0];
      ++out.mixa_padded_down_layers;
    } else {
      throw std::runtime_error("unsupported ffn_down_exps ne[0]=" + std::to_string(dn->ne[0]) +
                               " at " + p);
    }
    lw.ffn_down_exps = *dn;
    lw.dn_expert_stride_bytes = dn_expert_stride;
    ++bound;
    bytes += dn->n_bytes;

    if (lw.is_loop_layer) {
      VellumLoopControllerWeights lc;
      lc.msg_query = require_tensor(doc, p + "loop_msg_query.weight", 2, {H, 0, 1, 1}, bound, bytes);
      lc.q_down = require_tensor(doc, p + "loop_q_ctrl_down.weight", 2, {2 * H, R, 1, 1}, bound, bytes);
      lc.q_forget = require_tensor(doc, p + "loop_q_ctrl_forget.weight", 2, {R, H, 1, 1}, bound, bytes);
      lc.q_gain = require_tensor(doc, p + "loop_q_ctrl_gain.weight", 2, {R, H, 1, 1}, bound, bytes);
      lc.k_down = require_tensor(doc, p + "loop_k_ctrl_down.weight", 2, {2 * H, R, 1, 1}, bound, bytes);
      lc.k_forget = require_tensor(doc, p + "loop_k_ctrl_forget.weight", 2, {R, H, 1, 1}, bound, bytes);
      lc.k_gain = require_tensor(doc, p + "loop_k_ctrl_gain.weight", 2, {R, H, 1, 1}, bound, bytes);
      lc.v_down = require_tensor(doc, p + "loop_v_ctrl_down.weight", 2, {2 * H, R, 1, 1}, bound, bytes);
      lc.v_forget = require_tensor(doc, p + "loop_v_ctrl_forget.weight", 2, {R, H, 1, 1}, bound, bytes);
      lc.v_gain = require_tensor(doc, p + "loop_v_ctrl_gain.weight", 2, {R, H, 1, 1}, bound, bytes);
      lc.ffn_down = require_tensor(doc, p + "loop_ffn_ctrl_down.weight", 2, {2 * H, R, 1, 1}, bound, bytes);
      lc.ffn_forget = require_tensor(doc, p + "loop_ffn_ctrl_forget.weight", 2, {R, H, 1, 1}, bound, bytes);
      lc.ffn_gain = require_tensor(doc, p + "loop_ffn_ctrl_gain.weight", 2, {R, H, 1, 1}, bound, bytes);
      lw.loop_ctrl = lc;
    }

    out.layers.push_back(std::move(lw));
  }

  out.config.arch.stored_down_inter = static_cast<int32_t>(detected_stored_down_inter);
  out.config.arch.mixa_padded_down = (out.mixa_padded_down_layers > 0);
  if (bound != doc.tensors().size()) {
    throw std::runtime_error("GGUF contains unbound tensors (bound " + std::to_string(bound) +
                             " of " + std::to_string(doc.tensors().size()) + ")");
  }
  out.bound_tensor_count = bound;
  out.total_weight_bytes = bytes;
  return out;
}

inline VellumDSparkExtendedConfig extract_vellum_dspark_config(const GgufDocument& doc) {
  const auto arch_name = doc.kv_string("general.architecture");
  if (!arch_name || *arch_name != "dflash") {
    throw std::runtime_error("expected general.architecture == 'dflash'");
  }
  VellumDSparkExtendedConfig ext;
  auto& a = ext.arch;
  a.n_layers = static_cast<int32_t>(gguf_detail::require_u32_kv(doc, "dflash.block_count"));
  if (a.n_layers <= 0 || a.n_layers > kVellumMaxDSparkLayers) {
    throw std::runtime_error("dflash.block_count out of range");
  }
  ext.context_length = static_cast<uint32_t>(doc.kv_u64("dflash.context_length").value_or(1048576));
  a.hidden = static_cast<int32_t>(gguf_detail::require_u32_kv(doc, "dflash.embedding_length"));
  a.inter = static_cast<int32_t>(gguf_detail::require_u32_kv(doc, "dflash.feed_forward_length"));
  a.n_q_heads = static_cast<int32_t>(gguf_detail::read_head_count_kv(doc, "dflash.attention.head_count"));
  a.n_kv_heads = static_cast<int32_t>(gguf_detail::read_head_count_kv(doc, "dflash.attention.head_count_kv"));
  a.head_dim = static_cast<int32_t>(gguf_detail::require_u32_kv(doc, "dflash.attention.key_length"));
  a.block_size = static_cast<int32_t>(doc.kv_u64("dflash.block_size").value_or(kVellumDSparkBlockSize));
  a.markov_rank = static_cast<int32_t>(doc.kv_u64("dflash.dspark.markov_rank").value_or(256));
  a.swa_window = static_cast<int32_t>(doc.kv_u64("dflash.attention.sliding_window").value_or(1024));
  ext.rope_freq_base = static_cast<float>(doc.kv_f64("dflash.rope.freq_base").value_or(1000000.0));
  a.rope_theta = ext.rope_freq_base;
  ext.rms_eps = static_cast<float>(doc.kv_f64("dflash.attention.layer_norm_rms_epsilon").value_or(1e-6));
  ext.logit_softcap = static_cast<float>(doc.kv_f64("dflash.final_logit_softcapping").value_or(30.0));
  ext.causal = doc.kv_bool("dflash.attention.causal").value_or(false);
  ext.has_markov_context = doc.kv_bool("dflash.has_markov_context").value_or(false);
  ext.has_confidence_head = doc.kv_bool("dflash.has_confidence_head").value_or(false);
  ext.sample_from_anchor = doc.kv_bool("dflash.sample_from_anchor").value_or(false);
  ext.rope_dims = static_cast<uint32_t>(doc.kv_u64("dflash.rope.dimension_count")
      .value_or(ext.has_markov_context ? static_cast<uint64_t>(a.head_dim)
                                       : static_cast<uint64_t>(a.head_dim / 2)));

  ext.vocab_padded = static_cast<uint32_t>(doc.kv_u64("dflash.vocab_size").value_or(201024));
  uint64_t unpadded_default = 200058;
  if (const auto* tok_kv = doc.find_kv("tokenizer.ggml.tokens");
      tok_kv && tok_kv->array_count > 0) {
    unpadded_default = tok_kv->array_count;
  }
  ext.vocab_unpadded = static_cast<uint32_t>(
      doc.kv_u64("dflash.vocab_size_unpadded").value_or(unpadded_default));

  a.has_markov_context = ext.has_markov_context;
  a.has_confidence_head = ext.has_confidence_head;
  a.sample_from_anchor = ext.sample_from_anchor;
  a.rope_dims = static_cast<int32_t>(ext.rope_dims);
  a.vocab_padded = static_cast<int32_t>(ext.vocab_padded);
  a.vocab_unpadded = static_cast<int32_t>(ext.vocab_unpadded);
  a.logit_softcap = ext.logit_softcap;

  if (const auto* tl = doc.find_kv("dflash.target_layers")) {
    if (const auto* uarr = std::get_if<std::vector<uint64_t>>(&tl->data)) {
      for (uint64_t x : *uarr) ext.target_layers.push_back(static_cast<int32_t>(x));
    } else if (const auto* iarr = std::get_if<std::vector<int64_t>>(&tl->data)) {
      for (int64_t x : *iarr) ext.target_layers.push_back(static_cast<int32_t>(x));
    }
    if (ext.target_layers.size() > static_cast<size_t>(kVellumMaxDSparkTaps)) {
      throw std::runtime_error("dflash.target_layers exceeds kVellumMaxDSparkTaps");
    }
    a.n_taps = static_cast<int32_t>(ext.target_layers.size());
    for (size_t i = 0; i < ext.target_layers.size(); ++i) {
      a.target_taps[i] = ext.target_layers[i];
    }
    if (ext.target_layers.size() == kVellumDSparkTapCount) {
      for (size_t i = 0; i < kVellumDSparkTapCount; ++i) {
        a.tap_visits[i] = ext.target_layers[i];
      }
    }
  }
  if (const auto* pat = doc.find_kv("dflash.attention.sliding_window_pattern")) {
    if (const auto* barr = std::get_if<std::vector<bool>>(&pat->data)) {
      if (barr->size() != static_cast<size_t>(a.n_layers)) {
        throw std::runtime_error("dflash sliding_window_pattern length != block_count");
      }
      ext.sliding_window_pattern = *barr;
    }
  }
  if (ext.sliding_window_pattern.empty()) {
    ext.sliding_window_pattern.assign(static_cast<size_t>(a.n_layers), true);
    if (a.n_layers >= 2) ext.sliding_window_pattern[1] = false;
  }
  for (size_t i = 0; i < static_cast<size_t>(a.n_layers); ++i) {
    a.all_layer_is_swa[i] = ext.sliding_window_pattern[i];
    if (i < 3) a.layer_is_swa[i] = ext.sliding_window_pattern[i];
  }

  const auto basename = doc.kv_string("general.basename");
  const auto size_label = doc.kv_string("general.size_label");
  a.is_inkwell_v2 = ext.has_markov_context && basename && size_label &&
                    *basename == "Inkling-2" && *size_label == "Small";
  if (a.is_inkwell_v2) {
    bool taps_valid = !ext.target_layers.empty() && ext.target_layers.front() >= 0;
    for (size_t i = 1; taps_valid && i < ext.target_layers.size(); ++i) {
      taps_valid = ext.target_layers[i] > ext.target_layers[i - 1];
    }
    if (!taps_valid || a.block_size < 2 || a.block_size > 8 ||
        ext.sample_from_anchor || ext.has_confidence_head || !(ext.logit_softcap > 0.0f)) {
      throw std::runtime_error("Inkwell DSpark geometry violates family contract");
    }
  }
  return ext;
}

inline VellumDSparkWeights bind_vellum_dspark_weights(const GgufDocument& doc) {
  using namespace gguf_detail;
  VellumDSparkWeights out;
  out.config = extract_vellum_dspark_config(doc);
  auto& a = out.config.arch;

  if (!doc.find_kv("dflash.dspark.markov_rank")) {
    if (const auto* mw1 = doc.find_tensor("markov_w1.weight"); mw1 && mw1->n_dims == 2 && mw1->ne[0] > 0) {
      a.markov_rank = static_cast<int32_t>(mw1->ne[0]);
    }
  }

  const uint64_t H = static_cast<uint64_t>(a.hidden);
  const uint64_t I = static_cast<uint64_t>(a.inter);
  const uint64_t Q = static_cast<uint64_t>(a.n_q_heads) * static_cast<uint64_t>(a.head_dim);
  const uint64_t KV = static_cast<uint64_t>(a.n_kv_heads) * static_cast<uint64_t>(a.head_dim);
  const uint64_t D = static_cast<uint64_t>(a.head_dim);
  const uint64_t MR = static_cast<uint64_t>(a.markov_rank);

  size_t bound = 0;
  size_t bytes = 0;
  out.output_norm = require_tensor(doc, "output_norm.weight", 1, {H, 1, 1, 1}, bound, bytes);
  if (const auto* mask = doc.find_tensor("mask_embd.weight")) {
    if ((mask->n_dims != 1 && mask->n_dims != 2) || mask->ne[0] != H) {
      throw std::runtime_error("invalid mask_embd.weight shape");
    }
    if (a.is_inkwell_v2 &&
        (mask->n_dims != 2 || mask->ne[1] != static_cast<uint64_t>(a.block_size - 1))) {
      throw std::runtime_error("invalid Inkwell mask_embd.weight columns");
    }
    out.mask_embd = *mask;
    ++bound;
    bytes += mask->n_bytes;
  } else {
    throw std::runtime_error("missing required GGUF tensor: mask_embd.weight");
  }
  out.joint_proj_weight = require_tensor(doc, "joint_proj.weight", 2, {0, 0, 1, 1}, bound, bytes);
  out.joint_proj_bias = require_tensor(doc, "joint_proj.bias", 1, {out.joint_proj_weight.ne[1], 1, 1, 1}, bound, bytes);
  out.markov_w1 = require_tensor(doc, "markov_w1.weight", 2, {MR, 0, 1, 1}, bound, bytes);

  // Optional v1 (Q8_0_Old) and v2 (BF16 markov_context) top-level tensors.
  out.dspark_fuse = optional_tensor(doc, "dspark_fuse.weight", 2, {0, 0, 1, 1}, bound, bytes);
  out.dspark_norm = optional_tensor(doc, "dspark_norm.weight", 1, {H, 1, 1, 1}, bound, bytes);
  out.dspark_hidden_out_weight =
      optional_tensor(doc, "dspark_hidden_out.weight", 2, {MR, H, 1, 1}, bound, bytes);
  out.dspark_hidden_out_bias =
      optional_tensor(doc, "dspark_hidden_out.bias", 1, {H, 1, 1, 1}, bound, bytes);

  out.token_embd_norm = optional_tensor(doc, "token_embd_norm.weight", 1, {H, 1, 1, 1}, bound, bytes);
  out.markov_ctx_mix = optional_tensor(doc, "markov_ctx_mix.weight", 1, {0, 1, 1, 1}, bound, bytes);
  out.markov_ctx_norm = optional_tensor(doc, "markov_ctx_norm.weight", 1, {H, 1, 1, 1}, bound, bytes);
  out.markov_w2 = optional_tensor(doc, "markov_w2.weight", 2, {MR, 0, 1, 1}, bound, bytes);
  out.markov_w2_bias = optional_tensor(doc, "markov_w2.bias", 1, {0, 1, 1, 1}, bound, bytes);

  if (a.is_inkwell_v2) {
    if (!out.token_embd_norm || !out.markov_ctx_mix || !out.markov_ctx_norm ||
        !out.markov_w2 || !out.markov_w2_bias) {
      throw std::runtime_error("Inkwell DSpark v2 missing required Markov/context tensors");
    }
    if (a.n_taps > 0 && out.markov_ctx_mix->ne[0] != static_cast<uint64_t>(a.n_taps)) {
      throw std::runtime_error("Inkwell DSpark markov_ctx_mix length != n_taps");
    }
    if (out.joint_proj_weight.ne[0] != (2 * H + 2 * MR) ||
        out.joint_proj_weight.ne[1] != (3 * MR)) {
      throw std::runtime_error("Inkwell DSpark joint_proj.weight shape mismatch");
    }
  }

  out.layers.reserve(static_cast<size_t>(a.n_layers));
  for (int32_t l = 0; l < a.n_layers; ++l) {
    VellumDSparkLayerWeights lw;
    lw.layer_index = l;
    lw.is_swa = out.config.sliding_window_pattern[static_cast<size_t>(l)];
    const std::string p = "blk." + std::to_string(l) + ".";

    lw.attn_norm = require_tensor(doc, p + "attn_norm.weight", 1, {H, 1, 1, 1}, bound, bytes);
    lw.attn_q = require_tensor(doc, p + "attn_q.weight", 2, {H, Q, 1, 1}, bound, bytes);
    lw.attn_k = require_tensor(doc, p + "attn_k.weight", 2, {H, KV, 1, 1}, bound, bytes);
    lw.attn_v = require_tensor(doc, p + "attn_v.weight", 2, {H, KV, 1, 1}, bound, bytes);
    lw.attn_output = require_tensor(doc, p + "attn_output.weight", 2, {Q, H, 1, 1}, bound, bytes);
    lw.attn_k_ctx = require_tensor(doc, p + "attn_k_ctx.weight", 2, {H, KV, 1, 1}, bound, bytes);
    lw.attn_v_ctx = require_tensor(doc, p + "attn_v_ctx.weight", 2, {H, KV, 1, 1}, bound, bytes);
    lw.attn_q_norm = require_tensor(doc, p + "attn_q_norm.weight", 1, {D, 1, 1, 1}, bound, bytes);
    lw.attn_k_norm = require_tensor(doc, p + "attn_k_norm.weight", 1, {D, 1, 1, 1}, bound, bytes);
    lw.attn_k_ctx_norm = require_tensor(doc, p + "attn_k_ctx_norm.weight", 1, {D, 1, 1, 1}, bound, bytes);
    lw.ffn_norm = require_tensor(doc, p + "ffn_norm.weight", 1, {H, 1, 1, 1}, bound, bytes);
    lw.ffn_gate = require_tensor(doc, p + "ffn_gate.weight", 2, {H, I, 1, 1}, bound, bytes);
    lw.ffn_up = require_tensor(doc, p + "ffn_up.weight", 2, {H, I, 1, 1}, bound, bytes);
    lw.ffn_down = require_tensor(doc, p + "ffn_down.weight", 2, {I, H, 1, 1}, bound, bytes);

    lw.dflare_norm = optional_tensor(doc, p + "dflare_norm.weight", 1, {H, 1, 1, 1}, bound, bytes);
    lw.ctx_norm = optional_tensor(doc, p + "ctx_norm.weight", 1, {H, 1, 1, 1}, bound, bytes);
    lw.ctx_mix = optional_tensor(doc, p + "ctx_mix.weight", 1, {0, 1, 1, 1}, bound, bytes);

    if (a.is_inkwell_v2) {
      if (!lw.ctx_norm || !lw.ctx_mix) {
        throw std::runtime_error("Inkwell DSpark v2 missing ctx_norm/ctx_mix at " + p);
      }
      if (a.n_taps > 0 && lw.ctx_mix->ne[0] != static_cast<uint64_t>(a.n_taps)) {
        throw std::runtime_error("Inkwell DSpark ctx_mix length != n_taps at " + p);
      }
    }

    out.layers.push_back(std::move(lw));
  }

  if (bound != doc.tensors().size()) {
    throw std::runtime_error("DSpark GGUF contains unbound tensors (bound " +
                             std::to_string(bound) + " of " +
                             std::to_string(doc.tensors().size()) + ")");
  }
  out.bound_tensor_count = bound;
  out.total_weight_bytes = bytes;
  return out;
}

}  // namespace kps::keel
