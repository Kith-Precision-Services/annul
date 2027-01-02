// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — stock Dory 2.0 causal multi-token K=1..4 forward, shared host
// safetensors/mmap helpers, multimodal span scatter/bypass, Dory2CpuEngine,
// and shared host FP32 parity oracle composed by AQL / CUDA / ZE engines.
//
// Cache export shape (the Incubator frozen-trunk adapter seam):
//   * GDP layers (23): GdpState per layer —
//       S: [num_value_heads=96][key_dim=64][value_dim=32] floats
//       conv: [conv_kernel-1=3][conv_channels=11264] floats (oldest first)
//   * Full-attention layers (6: 5, 12, 19, 26, 33, 42):
//       k_hist / v_hist: [num_tokens][num_kv_heads=8][head_dim=128] floats
//   * No other positional state exists (no RoPE).
//
// Header-only, host C++20.

#pragma once

#include "kps/keel/dory2_biweave_adapter.hpp"
#include "kps/keel/dory2_stock_conditioned.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#if defined(__SSE2__)
#include <emmintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <unordered_map>
#include <utility>
#include <vector>

namespace kps::keel::dory2 {

// ---------------------------------------------------------------------------
// 1. Shared Host Utilities (BF16/FP16 Conversion, Schedule, Mmap, Engine Types)
// ---------------------------------------------------------------------------

[[nodiscard]] inline uint16_t f32_to_bf16_rne_host(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16u) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16u) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16u);
}

[[nodiscard]] inline float fp16_bits_to_f32_host(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1u;
        --e;
      }
      m &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13u);
  } else {
    out = sign | ((exp + 112u) << 23u) | (mant << 13u);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

[[nodiscard]] inline std::vector<std::string> default_dory2_layer_types() {
  return {
      "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention",
      "full_attention",   "mlp", "linear_attention", "mlp", "linear_attention",
      "mlp",              "linear_attention", "full_attention", "mlp",
      "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention",
      "full_attention",   "mlp", "linear_attention", "mlp", "linear_attention",
      "mlp",              "linear_attention", "full_attention", "mlp",
      "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention",
      "full_attention",   "mlp", "linear_attention", "mlp", "linear_attention",
      "mlp",              "linear_attention", "mlp", "linear_attention",
      "full_attention",   "mlp", "linear_attention", "mlp", "linear_attention",
      "mlp",              "linear_attention", "mlp", "linear_attention", "mlp",
  };
}

class MmapRegion {
 public:
  MmapRegion() = default;
  ~MmapRegion() { close(); }
  MmapRegion(const MmapRegion&) = delete;
  MmapRegion& operator=(const MmapRegion&) = delete;
  MmapRegion(MmapRegion&& o) noexcept : data_(o.data_), size_(o.size_), fd_(o.fd_) {
    o.data_ = nullptr;
    o.size_ = 0;
    o.fd_ = -1;
  }
  MmapRegion& operator=(MmapRegion&& o) noexcept {
    if (this != &o) {
      close();
      data_ = o.data_;
      size_ = o.size_;
      fd_ = o.fd_;
      o.data_ = nullptr;
      o.size_ = 0;
      o.fd_ = -1;
    }
    return *this;
  }

  [[nodiscard]] bool open(const std::string& path, std::string& err) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
      err = "failed to open file: " + path;
      return false;
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
      err = "failed to stat file: " + path;
      close();
      return false;
    }
    size_ = static_cast<size_t>(st.st_size);
    void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) {
      err = "mmap failed for: " + path;
      close();
      return false;
    }
    data_ = static_cast<const uint8_t*>(p);
    return true;
  }

  void close() noexcept {
    if (data_ != nullptr && size_ > 0) {
      ::munmap(const_cast<uint8_t*>(data_), size_);
    }
    if (fd_ >= 0) ::close(fd_);
    data_ = nullptr;
    size_ = 0;
    fd_ = -1;
  }

  [[nodiscard]] const uint8_t* data() const noexcept { return data_; }
  [[nodiscard]] size_t size() const noexcept { return size_; }
  [[nodiscard]] bool valid() const noexcept { return data_ != nullptr && size_ > 0; }

 private:
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
  int fd_ = -1;
};

class MmapSafetensorsDir {
 public:
  struct Entry {
    size_t shard_idx = 0;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_offset = 0;
    uint64_t byte_len = 0;
  };

  [[nodiscard]] bool open(const std::string& dir, std::string& err) {
    shards_.clear();
    entries_.clear();
    dir_ = dir;

    std::vector<std::string> files;
    namespace fs = std::filesystem;
    if (!fs::exists(dir)) {
      err = "safetensors path does not exist: " + dir;
      return false;
    }
    if (fs::is_regular_file(dir)) {
      files.push_back(dir);
    } else {
      for (const auto& de : fs::directory_iterator(dir)) {
        if (de.is_regular_file() && de.path().extension() == ".safetensors") {
          files.push_back(de.path().string());
        }
      }
      std::sort(files.begin(), files.end());
    }
    if (files.empty()) {
      err = "no .safetensors shards found in: " + dir;
      return false;
    }

    shards_.reserve(files.size());
    for (size_t s = 0; s < files.size(); ++s) {
      MmapRegion mr;
      if (!mr.open(files[s], err)) return false;
      if (mr.size() < 8u) {
        err = "truncated safetensors shard: " + files[s];
        return false;
      }
      uint64_t hlen = 0;
      std::memcpy(&hlen, mr.data(), sizeof(hlen));
      if (hlen == 0u || 8u + hlen > mr.size()) {
        err = "invalid safetensors header length in: " + files[s];
        return false;
      }
      const std::string_view hdr(reinterpret_cast<const char*>(mr.data() + 8u),
                                 static_cast<size_t>(hlen));
      if (!parse_header(hdr, s, 8u + hlen, mr.size(), err)) return false;
      shards_.push_back(std::move(mr));
    }
    return !entries_.empty();
  }

  [[nodiscard]] bool has(const std::string& name) const noexcept {
    return entries_.find(name) != entries_.end();
  }

  [[nodiscard]] const Entry* find(const std::string& name) const noexcept {
    const auto it = entries_.find(name);
    return (it == entries_.end()) ? nullptr : &it->second;
  }

  [[nodiscard]] const uint8_t* raw_ptr(const Entry& e) const noexcept {
    return shards_[e.shard_idx].data() + e.data_offset;
  }

  [[nodiscard]] bool load_f32(const std::string& name, std::vector<float>& out,
                              std::vector<int64_t>* out_shape, std::string& err) const {
    const Entry* e = find(name);
    if (!e) {
      err = "tensor not found in safetensors: " + name;
      return false;
    }
    int64_t count = 1;
    for (int64_t d : e->shape) count *= d;
    const uint8_t* ptr = raw_ptr(*e);
    out.resize(static_cast<size_t>(count));
    if (e->dtype == "BF16") {
      if (e->byte_len != static_cast<uint64_t>(count) * 2u) {
        err = "BF16 byte length mismatch: " + name;
        return false;
      }
      const auto* words = reinterpret_cast<const uint16_t*>(ptr);
      for (int64_t i = 0; i < count; ++i) out[static_cast<size_t>(i)] = bf16_bits_to_f32(words[i]);
    } else if (e->dtype == "F32") {
      if (e->byte_len != static_cast<uint64_t>(count) * 4u) {
        err = "F32 byte length mismatch: " + name;
        return false;
      }
      std::memcpy(out.data(), ptr, static_cast<size_t>(e->byte_len));
    } else if (e->dtype == "F16") {
      if (e->byte_len != static_cast<uint64_t>(count) * 2u) {
        err = "F16 byte length mismatch: " + name;
        return false;
      }
      const auto* words = reinterpret_cast<const uint16_t*>(ptr);
      for (int64_t i = 0; i < count; ++i) out[static_cast<size_t>(i)] = fp16_bits_to_f32_host(words[i]);
    } else {
      err = "unsupported safetensors dtype '" + e->dtype + "' for: " + name;
      return false;
    }
    if (out_shape) *out_shape = e->shape;
    return true;
  }

  [[nodiscard]] bool open() const noexcept { return !shards_.empty(); }
  [[nodiscard]] const std::unordered_map<std::string, Entry>& entries() const noexcept {
    return entries_;
  }
  [[nodiscard]] const std::vector<MmapRegion>& shards() const noexcept { return shards_; }

  void advise_dontneed_all() noexcept {
    for (auto& mr : shards_) {
      if (mr.valid()) {
        ::madvise(const_cast<uint8_t*>(mr.data()), mr.size(), MADV_DONTNEED);
      }
    }
  }

 private:
  static void skip_ws(std::string_view s, size_t& i) noexcept {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
  }

  static bool parse_json_str(std::string_view s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size() && s[i] != '"') {
      if (s[i] == '\\' && i + 1 < s.size()) {
        ++i;
        out.push_back(s[i]);
      } else {
        out.push_back(s[i]);
      }
      ++i;
    }
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    return true;
  }

  static bool skip_json_val(std::string_view s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return false;
    if (s[i] == '"') {
      std::string dummy;
      return parse_json_str(s, i, dummy);
    }
    if (s[i] == '{' || s[i] == '[') {
      const char open_c = s[i];
      const char close_c = (open_c == '{') ? '}' : ']';
      int depth = 1;
      ++i;
      while (i < s.size() && depth > 0) {
        if (s[i] == '"') {
          std::string dummy;
          if (!parse_json_str(s, i, dummy)) return false;
        } else {
          if (s[i] == open_c) ++depth;
          else if (s[i] == close_c) --depth;
          ++i;
        }
      }
      return depth == 0;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    return true;
  }

  bool parse_header(std::string_view hdr, size_t shard_idx, uint64_t base_off, size_t file_sz,
                    std::string& err) {
    size_t i = 0;
    skip_ws(hdr, i);
    if (i >= hdr.size() || hdr[i] != '{') {
      err = "safetensors header must be a JSON object";
      return false;
    }
    ++i;
    while (i < hdr.size()) {
      skip_ws(hdr, i);
      if (i < hdr.size() && hdr[i] == '}') break;
      std::string key;
      if (!parse_json_str(hdr, i, key)) {
        err = "safetensors header malformed key";
        return false;
      }
      skip_ws(hdr, i);
      if (i >= hdr.size() || hdr[i] != ':') return false;
      ++i;
      if (key == "__metadata__") {
        if (!skip_json_val(hdr, i)) return false;
      } else {
        skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] != '{') return false;
        const size_t obj_start = i;
        if (!skip_json_val(hdr, i)) return false;
        const std::string_view obj = hdr.substr(obj_start, i - obj_start);
        Entry e{};
        e.shard_idx = shard_idx;
        e.dtype = std::string(json_value_after(obj, "dtype", obj));
        e.shape = parse_int_array(json_value_after(obj, "shape", obj));
        const auto offs = parse_int_array(json_value_after(obj, "data_offsets", obj));
        if (offs.size() != 2 || offs[0] < 0 || offs[1] < offs[0]) {
          err = "invalid data_offsets for tensor: " + key;
          return false;
        }
        e.data_offset = base_off + static_cast<uint64_t>(offs[0]);
        e.byte_len = static_cast<uint64_t>(offs[1] - offs[0]);
        if (e.data_offset + e.byte_len > file_sz) {
          err = "out-of-range data_offsets for tensor: " + key;
          return false;
        }
        entries_[std::move(key)] = std::move(e);
      }
      skip_ws(hdr, i);
      if (i < hdr.size() && hdr[i] == ',') ++i;
    }
    return true;
  }

  std::string dir_;
  std::vector<MmapRegion> shards_;
  std::unordered_map<std::string, Entry> entries_;
};

enum class MatrixKind : uint8_t {
  BF16 = 0,
  Q8_0 = 1,
  FTQ2 = 2,
};

// Dory 2.0 KV cache quantization mode (shared across Metal, AQL, ZE, CUDA).
// - BlendQ: K in FWHT-128 TQ8 (8.125 bpw, 1040 B/tok) + V in FWHT-128 TQ4 (4.125 bpw, 528 B/tok),
//   2.61x smaller than FP16 (367.5 KiB/page across 15 virtual GQA layers x 16 tok/page).
// - TQ8:    K in FWHT-128 TQ8 (8.125 bpw, 1040 B/tok) + V in FWHT-128 TQ8 (8.125 bpw, 1040 B/tok),
//   1.97x smaller than FP16 (495.0 KiB/page) with >44 dB SNR on both K and V.
enum class Dory2KvQuant : uint8_t {
  FP16 = 0,
  BlendQ = 1,
  TQ8 = 2,
};

inline constexpr size_t kDory2KvHeads = 8u;
inline constexpr size_t kDory2HeadDim = 128u;
inline constexpr size_t kDory2Fp16RowBytes = kDory2KvHeads * kDory2HeadDim * 2u;       // 2048 B
inline constexpr size_t kDory2Tq8KPayloadBytes = kDory2KvHeads * kDory2HeadDim;        // 1024 B
inline constexpr size_t kDory2Tq8KScaleOff = kDory2Tq8KPayloadBytes;                   // 1024 B
inline constexpr size_t kDory2Tq8KRowBytes = kDory2Tq8KPayloadBytes + kDory2KvHeads * 2u; // 1040 B (16B-aligned)
inline constexpr size_t kDory2Tq8VPayloadBytes = kDory2Tq8KPayloadBytes;               // 1024 B
inline constexpr size_t kDory2Tq8VScaleOff = kDory2Tq8KScaleOff;                       // 1024 B
inline constexpr size_t kDory2Tq8VRowBytes = kDory2Tq8KRowBytes;                       // 1040 B (16B-aligned)
inline constexpr size_t kDory2Tq4VPayloadBytes = kDory2KvHeads * (kDory2HeadDim / 2u); // 512 B
inline constexpr size_t kDory2Tq4VScaleOff = kDory2Tq4VPayloadBytes;                   // 512 B
inline constexpr size_t kDory2Tq4VRowBytes = kDory2Tq4VPayloadBytes + kDory2KvHeads * 2u; // 528 B (16B-aligned)

[[nodiscard]] constexpr bool dory2_is_tq_kv(Dory2KvQuant q) noexcept {
  return q == Dory2KvQuant::BlendQ || q == Dory2KvQuant::TQ8;
}

[[nodiscard]] constexpr size_t dory2_kv_k_row_bytes(Dory2KvQuant q) noexcept {
  return dory2_is_tq_kv(q) ? kDory2Tq8KRowBytes : kDory2Fp16RowBytes;
}

[[nodiscard]] constexpr size_t dory2_kv_v_row_bytes(Dory2KvQuant q) noexcept {
  return (q == Dory2KvQuant::TQ8)
             ? kDory2Tq8VRowBytes
             : ((q == Dory2KvQuant::BlendQ) ? kDory2Tq4VRowBytes : kDory2Fp16RowBytes);
}
inline constexpr int32_t kDory2KvPageTokens = 16;  // 16 tokens/page (367.5 KiB/page across 15 virtual GQA layers)
inline constexpr int32_t kDory2KvPageShift = 4;
inline constexpr int32_t kDory2KvPageMask = kDory2KvPageTokens - 1;

struct Dory2KvPoolStats {
  bool elastic_enabled = false;
  int32_t page_tokens = kDory2KvPageTokens;
  int32_t total_pages = 0;
  int32_t used_pages = 0;
  int32_t free_pages = 0;
  int32_t total_tokens = 0;
  int32_t used_tokens = 0;
};

// Shared host-side paged KV allocator composed across Metal, AQL, ZE, and CUDA engines.
// Physical KV pool layout: [15 virtual attn layers, total_pages, 16 tokens, row_bytes].
// Per-slot page table: [num_slots, max_pages_per_slot] int32_t (-1 = unmapped).
class Dory2KvPagePool {
 public:
  void reset() noexcept {
    num_slots_ = 0;
    max_pages_per_slot_ = 0;
    total_pages_ = 0;
    free_pages_.clear();
    slot_pages_.clear();
    host_page_table_.clear();
  }

  [[nodiscard]] bool init(int32_t num_slots, int32_t max_ctx, int32_t pool_tokens, std::string& err) {
    reset();
    if (num_slots < 1 || max_ctx < kDory2KvPageTokens) {
      err = "Dory2KvPagePool: invalid num_slots or max_ctx";
      return false;
    }
    max_pages_per_slot_ = (max_ctx + kDory2KvPageTokens - 1) / kDory2KvPageTokens;
    const int64_t full_tokens = static_cast<int64_t>(num_slots) *
                                static_cast<int64_t>(max_pages_per_slot_) * kDory2KvPageTokens;
    const int64_t target_tokens =
        (pool_tokens > 0) ? std::min<int64_t>(pool_tokens, full_tokens)
                          : std::min<int64_t>(full_tokens, 131072);
    total_pages_ = static_cast<int32_t>(
        std::max<int64_t>(1, (target_tokens + kDory2KvPageTokens - 1) / kDory2KvPageTokens));
    num_slots_ = num_slots;
    free_pages_.resize(static_cast<size_t>(total_pages_));
    for (int32_t p = 0; p < total_pages_; ++p) {
      free_pages_[static_cast<size_t>(p)] = total_pages_ - 1 - p;  // LIFO pop allocates 0, 1, 2...
    }
    slot_pages_.assign(static_cast<size_t>(num_slots_), {});
    host_page_table_.assign(
        static_cast<size_t>(num_slots_) * static_cast<size_t>(max_pages_per_slot_), -1);
    return true;
  }

  [[nodiscard]] bool active() const noexcept { return total_pages_ > 0; }
  [[nodiscard]] int32_t num_slots() const noexcept { return num_slots_; }
  [[nodiscard]] int32_t max_pages_per_slot() const noexcept { return max_pages_per_slot_; }
  [[nodiscard]] int32_t total_pages() const noexcept { return total_pages_; }
  [[nodiscard]] int32_t total_tokens() const noexcept { return total_pages_ * kDory2KvPageTokens; }
  [[nodiscard]] const int32_t* host_table_data() const noexcept { return host_page_table_.data(); }
  [[nodiscard]] size_t host_table_bytes() const noexcept {
    return host_page_table_.size() * sizeof(int32_t);
  }
  [[nodiscard]] const int32_t* slot_row(int32_t slot) const noexcept {
    return host_page_table_.data() +
           static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot_);
  }
  [[nodiscard]] const std::vector<int32_t>& slot_pages(int32_t slot) const noexcept {
    return slot_pages_[static_cast<size_t>(slot)];
  }
  [[nodiscard]] Dory2KvPoolStats stats() const noexcept {
    Dory2KvPoolStats st{};
    st.elastic_enabled = active();
    st.page_tokens = kDory2KvPageTokens;
    st.total_pages = total_pages_;
    st.free_pages = static_cast<int32_t>(free_pages_.size());
    st.used_pages = total_pages_ - st.free_pages;
    st.total_tokens = total_pages_ * kDory2KvPageTokens;
    st.used_tokens = st.used_pages * kDory2KvPageTokens;
    return st;
  }

  // Ensures `slot` has enough mapped pages for `required_seq_len` tokens.
  // Sets `out_dirty = true` if the slot's page table row changed.
  [[nodiscard]] bool ensure_pages(
      int32_t slot, int32_t required_seq_len, bool& out_dirty, std::string& err) {
    out_dirty = false;
    if (slot < 0 || slot >= num_slots_) {
      err = "Dory2KvPagePool::ensure_pages: invalid slot";
      return false;
    }
    const size_t need =
        (required_seq_len > 0)
            ? static_cast<size_t>((required_seq_len + kDory2KvPageTokens - 1) / kDory2KvPageTokens)
            : 0u;
    if (need > static_cast<size_t>(max_pages_per_slot_)) {
      err = "Dory2KvPagePool: sequence length exceeds max_ctx page table capacity";
      return false;
    }
    auto& sp = slot_pages_[static_cast<size_t>(slot)];
    int32_t* row = host_page_table_.data() +
                   static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot_);
    while (sp.size() < need) {
      if (free_pages_.empty()) {
        err = "Dory2KvPagePool: elastic KV pool exhausted (" +
              std::to_string(total_tokens()) + " tokens)";
        return false;
      }
      const int32_t pp = free_pages_.back();
      free_pages_.pop_back();
      row[sp.size()] = pp;
      sp.push_back(pp);
      out_dirty = true;
    }
    return true;
  }

  // Releases pages beyond `keep_seq_len` tokens back to the shared free list.
  bool truncate_slot(int32_t slot, int32_t keep_seq_len) noexcept {
    if (slot < 0 || slot >= num_slots_) return false;
    const size_t keep =
        (keep_seq_len > 0)
            ? static_cast<size_t>((keep_seq_len + kDory2KvPageTokens - 1) / kDory2KvPageTokens)
            : 0u;
    auto& sp = slot_pages_[static_cast<size_t>(slot)];
    int32_t* row = host_page_table_.data() +
                   static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot_);
    bool dirty = false;
    while (sp.size() > keep) {
      const size_t lp = sp.size() - 1u;
      const int32_t pp = sp.back();
      sp.pop_back();
      row[lp] = -1;
      if (pp >= 0) free_pages_.push_back(pp);
      dirty = true;
    }
    return dirty;
  }

  bool release_slot(int32_t slot) noexcept { return truncate_slot(slot, 0); }

 private:
  int32_t num_slots_ = 0;
  int32_t max_pages_per_slot_ = 0;
  int32_t total_pages_ = 0;
  std::vector<int32_t> free_pages_;
  std::vector<std::vector<int32_t>> slot_pages_;
  std::vector<int32_t> host_page_table_;
};

[[nodiscard]] constexpr const char* dory2_kv_quant_name(Dory2KvQuant q) noexcept {
  switch (q) {
    case Dory2KvQuant::FP16: return "fp16";
    case Dory2KvQuant::BlendQ: return "blendq_tq8k_tq4v";
    case Dory2KvQuant::TQ8: return "tq8_tq8k_tq8v";
  }
  return "fp16";
}

[[nodiscard]] inline bool parse_dory2_kv_quant(std::string_view s, Dory2KvQuant& out) noexcept {
  if (s == "fp16" || s == "f16") {
    out = Dory2KvQuant::FP16;
    return true;
  }
  if (s == "blendq" || s == "blendq_tq8k_tq4v" || s == "tq8k_tq4v" || s == "tq8k-tq4v") {
    out = Dory2KvQuant::BlendQ;
    return true;
  }
  if (s == "tq8" || s == "q8" || s == "tq8_tq8k_tq8v" || s == "tq8k_tq8v" || s == "tq8k-tq8v") {
    out = Dory2KvQuant::TQ8;
    return true;
  }
  return false;
}

struct EngineOptions {
  std::string model_dir;        // BF16 safetensors directory
  std::string gguf_path;        // Optional FTQ2 / Q8_0 / Q6_K / BF16 GGUF path
  std::string weights_f32_dir;  // Optional per-tensor .f32 weights directory
  std::string stock_fallback;   // Optional BF16 safetensors fallback for missing .f32 tensors
  std::string hsaco_path;       // Path to compiled dory2_gfx1151.hsaco / dory2_gfx1201.hsaco
  std::string cubin_path;       // Path to compiled dory2_sm80.cubin (or alias)
  std::string zebin_path;       // Path to compiled dory2_bmg_g31.zebin (Catalyst-ZE)
  std::string metal_src_path;   // Path to metal_dory2.metal or .metallib (Catalyst-Metal)
  std::string pci_bdf;          // Optional PCI-BDF selector for Catalyst-ZE (e.g. "0000:8a:00.0")
  int device_ordinal = 0;
  int32_t default_loops = 4;    // 1..4
  int32_t num_slots = 1;
  int32_t max_ctx = 4096;
  int32_t max_chunk = 512;
  size_t max_vram_mib = 16384;  // UMA / VRAM ceiling in MiB (0 = auto on UMA Metal)
  Dory2KvQuant kv_quant = Dory2KvQuant::FP16;
  bool elastic_kv = false;      // Paged shared BlendQ KV pool (16 tok/page; supports 128k max_ctx)
  int32_t kv_pool_tokens = 0;   // Shared pool capacity in tokens (0 => auto)
};

using Dory2ZeConfig = EngineOptions;
using Dory2MetalConfig = EngineOptions;

struct ParityPositionStats {
  int32_t pos = 0;
  int32_t token_id = 0;
  double max_abs = 0.0;
  double rmse = 0.0;
  int32_t gpu_top1 = 0;
  int32_t cpu_top1 = 0;
  bool top1_match = false;
  bool top5_match = false;
};

struct KldEvalReport {
  int32_t n_tokens = 0;
  int32_t loops = 1;
  double mean_kld = 0.0;
  double max_kld = 0.0;
  double top1_match_pct = 0.0;
  double ref_nll = 0.0;
  double test_nll = 0.0;
  double ref_ppl = 0.0;
  double test_ppl = 0.0;
  double delta_ppl = 0.0;
};

struct HessianSpace {
  uint32_t K = 0;
  uint64_t n_samples = 0;
  double weighted_samples = 0.0;
  std::vector<double> diag;
  std::vector<double> blk128;
};

// ---------------------------------------------------------------------------
// 2. Multimodal Span Validation & Shared Embedding RMS Helper
// ---------------------------------------------------------------------------

template <typename GatherRowFn>
[[nodiscard]] inline bool compute_strided_embed_tokens_rms(
    std::int32_t vocab_size,
    std::size_t sample_rows,
    GatherRowFn&& gather_row_fn,
    float& out_rms,
    std::string& err) {
  if (vocab_size <= 0 || sample_rows == 0u) {
    out_rms = 0.0f;
    return true;
  }
  const std::size_t n_rows = std::min<std::size_t>(sample_rows, static_cast<std::size_t>(vocab_size));
  const std::size_t step = std::max<std::size_t>(1u, static_cast<std::size_t>(vocab_size) / n_rows);
  double ss = 0.0;
  std::array<float, 3072> row{};
  std::size_t counted = 0u;
  for (std::size_t r = 0u; r < static_cast<std::size_t>(vocab_size) && counted < n_rows; r += step) {
    if (!gather_row_fn(static_cast<std::int32_t>(r), row.data(), err)) return false;
    for (float v : row) ss += static_cast<double>(v) * static_cast<double>(v);
    ++counted;
  }
  out_rms = (counted > 0u)
                ? static_cast<float>(std::sqrt(ss / static_cast<double>(counted * 3072u)))
                : 0.0f;
  return true;
}

[[nodiscard]] inline bool validate_dory2_media_spans(
    std::size_t seq_len,
    std::span<const Dory2MediaSpan> media_spans,
    std::string& err) {
  std::uint32_t prev_end = 0u;
  for (std::size_t i = 0; i < media_spans.size(); ++i) {
    const auto& sp = media_spans[i];
    if (sp.soft_len == 0u) {
      err = "dory2 media_span[" + std::to_string(i) + "] has soft_len == 0";
      return false;
    }
    if (static_cast<std::size_t>(sp.soft_start) > seq_len ||
        static_cast<std::size_t>(sp.soft_len) > seq_len - static_cast<std::size_t>(sp.soft_start)) {
      err = "dory2 media_span[" + std::to_string(i) + "] exceeds sequence bounds";
      return false;
    }
    if (sp.soft_start < prev_end) {
      err = "dory2 media_span[" + std::to_string(i) + "] is unsorted or overlaps previous span";
      return false;
    }
    if (sp.embeddings == nullptr) {
      err = "dory2 media_span[" + std::to_string(i) + "] has null embeddings pointer";
      return false;
    }
    const std::size_t n_floats = static_cast<std::size_t>(sp.soft_len) * 3072u;
    for (std::size_t j = 0; j < n_floats; ++j) {
      if (!std::isfinite(sp.embeddings[j])) {
        err = "dory2 media_span[" + std::to_string(i) + "] contains non-finite embedding";
        return false;
      }
    }
    prev_end = sp.soft_start + sp.soft_len;
  }
  return true;
}

// ---------------------------------------------------------------------------
// 3. Stock K=1 Sequence & Multimodal Forward Helpers
// ---------------------------------------------------------------------------

struct Dory2SequenceCache {
  std::map<std::int32_t, GdpState> gdp_states;   // layer -> GDP/conv state
  std::map<std::int32_t, AttnCache> attn_caches; // layer -> KV history
  std::int32_t tokens = 0;
};

class Dory2WeightCache {
 public:
  explicit Dory2WeightCache(std::string shard1, std::string shard2)
      : shard1_(std::move(shard1)), shard2_(std::move(shard2)) {}
  [[nodiscard]] bool get(const std::string& name, ShardTensor& out, std::string& err) {
    const auto it = cache_.find(name);
    if (it != cache_.end()) {
      out = it->second;
      return true;
    }
    ShardTensor t;
    if (!load_bf16_tensor(shard1_, name, t, err) && !load_bf16_tensor(shard2_, name, t, err))
      return false;
    cache_[name] = t;
    out = t;
    return true;
  }
  [[nodiscard]] StockTensorLoader loader() {
    return [this](const std::string& name, ShardTensor& t, std::string& err) {
      return get(name, t, err);
    };
  }

 private:
  std::string shard1_, shard2_;
  std::map<std::string, ShardTensor> cache_;
};

[[nodiscard]] inline std::vector<float> stock_lm_head_logits(std::span<const float> hidden,
                                                             std::span<const float> lm_head_w) {
  return gemv_row_major(lm_head_w, hidden, 131072, 3072);
}

[[nodiscard]] inline std::int32_t lm_head_argmax(std::span<const float> logits) {
  std::int32_t best = 0;
  for (std::int32_t i = 1; i < static_cast<std::int32_t>(logits.size()); ++i)
    if (logits[static_cast<std::size_t>(i)] > logits[static_cast<std::size_t>(best)]) best = i;
  return best;
}

[[nodiscard]] inline bool stock_k1_token_forward(std::span<const float> embedding,
                                                 const StockTensorLoader& load,
                                                 const std::vector<std::string>& layer_types,
                                                 const std::vector<float>& c, Dory2SequenceCache& cache,
                                                 std::span<float> out, float rms_eps, std::string& err) {
  std::vector<float> h_in(3072);
  if (!stock_input_block_forward(embedding, load, layer_types, &cache.gdp_states, &cache.attn_caches,
                                 h_in, nullptr, rms_eps, err))
    return false;
  std::vector<float> rec_out(3072);
  if (!stock_recurrent_k1(h_in, load, layer_types, &cache.gdp_states, &cache.attn_caches, c, rec_out,
                          rms_eps, err))
    return false;
  if (!stock_output_k1(rec_out, load, layer_types, &cache.gdp_states, &cache.attn_caches, c, out, rms_eps,
                       err))
    return false;
  ++cache.tokens;
  return true;
}

[[nodiscard]] inline bool stock_k1_sequence_forward(
    const std::vector<std::vector<float>>& embeddings, const StockTensorLoader& load,
    const std::vector<std::string>& layer_types, const std::vector<float>& c, Dory2SequenceCache& cache,
    std::vector<std::vector<float>>* per_token, std::span<float> out, float rms_eps, std::string& err) {
  if (embeddings.empty()) {
    err = "stock K=1 sequence needs at least one token";
    return false;
  }
  std::vector<float> last;
  for (const auto& emb : embeddings) {
    std::vector<float> token_out(3072);
    if (!stock_k1_token_forward(emb, load, layer_types, c, cache, token_out, rms_eps, err)) return false;
    if (per_token) per_token->push_back(token_out);
    last = token_out;
  }
  std::copy(last.begin(), last.end(), out.begin());
  return true;
}

[[nodiscard]] inline bool stock_k1_multimodal_forward(
    std::span<const std::int32_t> tokens,
    std::span<const Dory2MediaSpan> media_spans,
    const std::function<bool(std::int32_t, float*, std::string&)>& embed_row_fn,
    const StockTensorLoader& load,
    const std::vector<std::string>& layer_types,
    const std::vector<float>& c,
    Dory2SequenceCache& cache,
    std::vector<std::vector<float>>* per_token,
    std::span<float> out,
    float rms_eps,
    std::string& err) {
  if (tokens.empty()) {
    err = "stock K=1 multimodal sequence needs at least one token";
    return false;
  }
  if (!validate_dory2_media_spans(tokens.size(), media_spans, err)) return false;

  std::size_t span_idx = 0u;
  std::vector<float> emb(3072);
  std::vector<float> last(3072);

  for (std::size_t pos = 0; pos < tokens.size(); ++pos) {
    while (span_idx < media_spans.size() &&
           pos >= static_cast<std::size_t>(media_spans[span_idx].soft_start) +
                      media_spans[span_idx].soft_len) {
      ++span_idx;
    }
    if (span_idx < media_spans.size() &&
        pos >= static_cast<std::size_t>(media_spans[span_idx].soft_start) &&
        pos < static_cast<std::size_t>(media_spans[span_idx].soft_start) +
                  media_spans[span_idx].soft_len) {
      const std::size_t rel = pos - static_cast<std::size_t>(media_spans[span_idx].soft_start);
      std::memcpy(emb.data(), media_spans[span_idx].embeddings + rel * 3072u, 3072u * sizeof(float));
    } else {
      if (!embed_row_fn || !embed_row_fn(tokens[pos], emb.data(), err)) {
        if (err.empty()) err = "stock_k1_multimodal_forward: embed_row_fn failed";
        return false;
      }
    }
    std::vector<float> token_out(3072);
    if (!stock_k1_token_forward(emb, load, layer_types, c, cache, token_out, rms_eps, err)) {
      return false;
    }
    if (per_token) per_token->push_back(token_out);
    last = std::move(token_out);
  }
  std::copy(last.begin(), last.end(), out.begin());
  return true;
}

// ---------------------------------------------------------------------------
// 4. Clean-Room Host FP32 Dory 2.0 Engine (`Dory2CpuEngine`)
//    Pre-binds all 52 layers' float32 weight spans once at load time (zero
//    per-token ShardTensor heap copies) and executes large GEMVs across a
//    persistent worker pool with 0.0 ULP drift vs gemv_row_major.
// ---------------------------------------------------------------------------

class Dory2CpuEngine {
 public:
  static constexpr bool kSupportsCausalRewind = true;
  static constexpr bool kSupportsLoopTelemetry = true;

  Dory2CpuEngine() = default;
  ~Dory2CpuEngine() { shutdown(); }
  Dory2CpuEngine(const Dory2CpuEngine&) = delete;
  Dory2CpuEngine& operator=(const Dory2CpuEngine&) = delete;

  [[nodiscard]] bool load(const EngineOptions& opts, std::string& err) {
    shutdown();
    opts_ = opts;
    if (opts_.default_loops < 1 || opts_.default_loops > 4) {
      err = "dory2-cpu: --loops must be in 1..4";
      return false;
    }
    if (opts_.num_slots < 1 || opts_.max_ctx < 16) {
      err = "dory2-cpu: invalid slots / ctx parameters";
      return false;
    }
    cfg_ = Config{};
    cfg_.layer_types = default_dory2_layer_types();

    if (!opts_.gguf_path.empty()) {
      err = "dory2-cpu: GGUF requires GPU engine; use safetensors --model or --weights-f32-dir";
      return false;
    }
    if (!opts_.weights_f32_dir.empty()) {
      if (!std::filesystem::is_directory(opts_.weights_f32_dir)) {
        err = "dory2-cpu: weights-f32-dir not found: " + opts_.weights_f32_dir;
        return false;
      }
      if (!opts_.stock_fallback.empty()) {
        if (!fallback_sf_.open(opts_.stock_fallback, err)) return false;
      }
      source_mode_ = SourceMode::F32Dir;
    } else if (!opts_.model_dir.empty()) {
      if (!primary_sf_.open(opts_.model_dir, err)) return false;
      source_mode_ = SourceMode::Safetensors;
    } else {
      err = "dory2-cpu: must specify --model or --weights-f32-dir";
      return false;
    }

    if (!bind_host_embeddings(err)) {
      shutdown();
      return false;
    }

    custom_loader_ = [this](const std::string& name, ShardTensor& t, std::string& e) -> bool {
      if (const auto it = tensor_cache_.find(name); it != tensor_cache_.end()) {
        t = it->second;
        return true;
      }
      if (!load_host_tensor_f32(name, t.values, &t.shape, e)) return false;
      tensor_cache_.emplace(name, t);
      return true;
    };

    return finish_load(err);
  }

  [[nodiscard]] bool load_with_loader(
      const Config& cfg,
      StockTensorLoader loader,
      std::function<bool(int32_t, float*, std::string&)> embed_fn,
      const EngineOptions& opts,
      std::string& err) {
    shutdown();
    opts_ = opts;
    cfg_ = cfg;
    if (cfg_.layer_types.empty()) cfg_.layer_types = default_dory2_layer_types();
    if (!loader || !embed_fn) {
      err = "dory2-cpu: loader and embed_fn must be provided";
      return false;
    }
    source_mode_ = SourceMode::CustomLoader;
    custom_loader_ = std::move(loader);
    custom_embed_fn_ = std::move(embed_fn);
    return finish_load(err);
  }

  void shutdown() noexcept {
    loaded_ = false;
    pool_.reset();
    slots_.clear();
    {
      std::lock_guard<std::mutex> snap_lk(snapshots_mu_);
      snapshots_.clear();
    }
    layers_.clear();
    cond_vecs_.clear();
    seam_entry_gamma_.clear();
    seam_entry_beta_.clear();
    seam_input_mix_.clear();
    seam_exit_gate_.clear();
    entry_norm_w_ = {};
    state_update_proj_w_ = {};
    state_update_proj_b_ = {};
    base_alpha_raw_ = {};
    norm_f_w_ = {};
    tensor_cache_.clear();
    lm_head_w_.clear();
    embed_f32_mmap_.close();
    embed_bf16_ptr_ = nullptr;
    embed_f32_ptr_ = nullptr;
    embed_kind_ = EmbedKind::None;
    custom_loader_ = nullptr;
    custom_embed_fn_ = nullptr;
    biweave_mm_.clear_pending_multimodal_scatter();
  }

  // Biweave v0.2.0 shared Vision (Qwen4 ViT) & Hearing (Qwen3-ASR AuT) multimodal API.
  [[nodiscard]] bool has_vision() const noexcept { return biweave_mm_.has_vision(); }
  [[nodiscard]] bool has_biweave_vision() const noexcept { return biweave_mm_.has_biweave_vision(); }
  [[nodiscard]] bool has_audio() const noexcept { return biweave_mm_.has_audio(); }
  [[nodiscard]] bool has_biweave_audio() const noexcept { return biweave_mm_.has_biweave_audio(); }
  [[nodiscard]] bool has_ast_tagger() const noexcept { return biweave_mm_.has_ast_tagger(); }
  [[nodiscard]] const biweave::BiweaveModalityBank& modality_bank() const noexcept {
    return biweave_mm_.modality_bank();
  }
  [[nodiscard]] bool load_ast_audio_tagger(const std::filesystem::path& model_dir, std::string& err) {
    return biweave_mm_.load_ast_audio_tagger(model_dir, err);
  }
  [[nodiscard]] bool load_biweave_vision_model(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      int32_t max_image_tokens,
      std::string& err) {
    return biweave_mm_.load_biweave_vision_model(
        trunk_path, projector_path, max_image_tokens, cfg_.hidden_size, err);
  }
  [[nodiscard]] bool load_biweave_audio_model(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      std::string& err) {
    return biweave_mm_.load_biweave_audio_model(trunk_path, projector_path, cfg_.hidden_size, err);
  }
  [[nodiscard]] size_t vision_host_weights_bytes() const noexcept {
    return biweave_mm_.vision_host_weights_bytes();
  }
  [[nodiscard]] size_t audio_host_weights_bytes() const noexcept {
    return biweave_mm_.audio_host_weights_bytes();
  }
  [[nodiscard]] bool encode_biweave_clips(
      std::span<const biweave_vision::PreprocessedBiweaveClip> clips,
      std::vector<float>& out_embeds_f32,
      std::string& err) const {
    return biweave_mm_.encode_biweave_clips(clips, out_embeds_f32, err);
  }
  [[nodiscard]] bool encode_biweave_clips(
      std::span<const biweave_vision::PreprocessedBiweaveClip> clips,
      std::vector<float>& out_embeds_f32,
      double& out_encode_ms,
      std::string& err) const {
    return biweave_mm_.encode_biweave_clips(clips, out_embeds_f32, out_encode_ms, err);
  }
  [[nodiscard]] bool encode_biweave_audio(
      std::span<const float> pcm_16khz_f32,
      std::vector<float>& out_embeds_f32,
      int32_t& out_num_tokens,
      std::string& err) const {
    return biweave_mm_.encode_biweave_audio(pcm_16khz_f32, out_embeds_f32, out_num_tokens, err);
  }
  [[nodiscard]] bool encode_biweave_audio_chunks(
      std::span<const std::vector<float>> chunks_16khz,
      std::vector<float>& out_embeds_f32,
      std::vector<int32_t>* out_chunk_tokens,
      double& out_encode_ms,
      std::string& err) const {
    return biweave_mm_.encode_biweave_audio_chunks(
        chunks_16khz, out_embeds_f32, out_chunk_tokens, out_encode_ms, err);
  }
  [[nodiscard]] bool set_pending_multimodal_scatter(
      std::span<const float> vis_embeds_f32,
      std::span<const int32_t> vis_rows,
      std::span<const float> aud_embeds_f32,
      std::span<const int32_t> aud_rows,
      std::string& err) {
    return biweave_mm_.set_pending_multimodal_scatter(
        vis_embeds_f32, vis_rows, aud_embeds_f32, aud_rows, cfg_.hidden_size, err);
  }
  void clear_pending_multimodal_scatter() noexcept {
    biweave_mm_.clear_pending_multimodal_scatter();
  }

  [[nodiscard]] bool is_loaded() const noexcept { return loaded_; }
  [[nodiscard]] const Config& config() const noexcept { return cfg_; }
  [[nodiscard]] const EngineOptions& options() const noexcept { return opts_; }
  [[nodiscard]] size_t tracked_vram_bytes() const noexcept { return 0u; }
  [[nodiscard]] size_t driver_vram_delta_bytes() const noexcept { return 0u; }
  [[nodiscard]] size_t weights_vram_bytes() const noexcept { return 0u; }
  [[nodiscard]] size_t kv_vram_bytes() const noexcept { return 0u; }
  [[nodiscard]] size_t gdp_vram_bytes() const noexcept { return 0u; }
  [[nodiscard]] size_t scratch_vram_bytes() const noexcept { return 0u; }
  [[nodiscard]] std::string device_name() const { return "Host CPU FP32 (Dory2CpuEngine)"; }
  [[nodiscard]] int32_t slot_pos(int32_t slot) const noexcept {
    return (slot >= 0 && slot < static_cast<int32_t>(slots_.size())) ? slots_[slot].pos : 0;
  }

  [[nodiscard]] bool compute_embed_tokens_rms(size_t sample_rows, float& out_rms, std::string& err) const {
    if (!loaded_) {
      err = "dory2-cpu: engine not loaded";
      return false;
    }
    return compute_strided_embed_tokens_rms(
        cfg_.vocab_size, sample_rows,
        [this](int32_t tok, float* dst, std::string& e) {
          return gather_embedding_checked(tok, dst, e);
        },
        out_rms, err);
  }

  [[nodiscard]] bool reset_slot(int32_t slot, std::string& err) {
    if (!loaded_ || slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2-cpu: invalid slot index";
      return false;
    }
    auto& sl = slots_[static_cast<size_t>(slot)];
    sl.pos = 0;
    sl.outer = Dory2SequenceCache{};
    sl.rec_caches.assign(4u, LoopCache{});
    spec_clear_checkpoint(slot);
    return true;
  }

  [[nodiscard]] bool snapshot_slot(
      int32_t slot, const std::string& snapshot_id, int32_t& out_pos, std::string& err) {
    if (!loaded_ || slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2-cpu: invalid slot index";
      return false;
    }
    if (snapshot_id.empty()) {
      err = "dory2-cpu: snapshot_id must be non-empty";
      return false;
    }
    const auto& sl = slots_[static_cast<size_t>(slot)];
    SlotSnapshot snap;
    snap.slot = slot;
    snap.pos = sl.pos;
    snap.outer_gdp = sl.outer.gdp_states;
    snap.rec_gdp.resize(sl.rec_caches.size());
    for (size_t d = 0; d < sl.rec_caches.size(); ++d) {
      snap.rec_gdp[d] = sl.rec_caches[d].gdp;
    }
    out_pos = snap.pos;
    {
      std::lock_guard<std::mutex> snap_lk(snapshots_mu_);
      snapshots_[snapshot_id] = std::move(snap);
    }
    return true;
  }

  bool erase_snapshot(std::string_view snapshot_id) noexcept {
    std::lock_guard<std::mutex> snap_lk(snapshots_mu_);
    return snapshots_.erase(std::string(snapshot_id)) > 0u;
  }

  void erase_slot_snapshots(int32_t slot) noexcept {
    std::lock_guard<std::mutex> snap_lk(snapshots_mu_);
    for (auto it = snapshots_.begin(); it != snapshots_.end();) {
      if (it->second.slot == slot) {
        it = snapshots_.erase(it);
      } else {
        ++it;
      }
    }
  }

  [[nodiscard]] size_t snapshot_count() const noexcept {
    std::lock_guard<std::mutex> snap_lk(snapshots_mu_);
    return snapshots_.size();
  }

  [[nodiscard]] bool rewind_slot(
      int32_t slot, const std::string& snapshot_id, int32_t& out_pos, std::string& err) {
    if (!loaded_ || slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2-cpu: invalid slot index";
      return false;
    }
    SlotSnapshot snap{};
    {
      std::lock_guard<std::mutex> snap_lk(snapshots_mu_);
      const auto it = snapshots_.find(snapshot_id);
      if (it == snapshots_.end()) {
        err = "dory2-cpu: unknown snapshot_id: " + snapshot_id;
        return false;
      }
      snap = it->second;
    }
    spec_clear_checkpoint(slot);
    auto& sl = slots_[static_cast<size_t>(slot)];
    sl.pos = snap.pos;
    sl.outer.tokens = snap.pos;
    sl.outer.gdp_states = snap.outer_gdp;
    const size_t kv_floats = static_cast<size_t>(snap.pos) * 8u * 128u;
    for (auto& [_, ac] : sl.outer.attn_caches) {
      if (ac.k_hist.size() > kv_floats) ac.k_hist.resize(kv_floats);
      if (ac.v_hist.size() > kv_floats) ac.v_hist.resize(kv_floats);
    }
    for (size_t d = 0; d < sl.rec_caches.size() && d < snap.rec_gdp.size(); ++d) {
      sl.rec_caches[d].gdp = snap.rec_gdp[d];
      for (auto& [_, ac] : sl.rec_caches[d].attn) {
        if (ac.k_hist.size() > kv_floats) ac.k_hist.resize(kv_floats);
        if (ac.v_hist.size() > kv_floats) ac.v_hist.resize(kv_floats);
      }
    }
    out_pos = snap.pos;
    return true;
  }

  [[nodiscard]] bool forward_sequence_with_telemetry(
      int32_t slot,
      std::span<const int32_t> tokens,
      std::span<const Dory2MediaSpan> media_spans,
      int32_t loops,
      std::span<const int32_t> option_token_ids,
      bool compute_z3_full,
      std::vector<float>* out_last_logits,
      DoryTelemetryResult* out_telemetry,
      std::string& err,
      std::vector<std::vector<float>>* out_all_logits = nullptr,
      std::map<std::string, HessianSpace>* /*hessians*/ = nullptr,
      bool /*linear_depth_weighting*/ = false,
      const DoryHiddenCaptureOptions& hidden_capture = {}) {
    if (!loaded_) {
      err = "dory2-cpu: engine not loaded";
      return false;
    }
    if (slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2-cpu: invalid slot index";
      return false;
    }
    if (loops < 1 || loops > 4) {
      err = "dory2-cpu: loops must be 1..4";
      return false;
    }
    if (tokens.empty()) return true;
    if (!validate_dory2_media_spans(tokens.size(), media_spans, err)) return false;

    auto& sl = slots_[static_cast<size_t>(slot)];
    if (sl.pos + static_cast<int32_t>(tokens.size()) > opts_.max_ctx) {
      err = "dory2-cpu: sequence exceeds max_ctx (" + std::to_string(opts_.max_ctx) + ")";
      return false;
    }

    const bool want_tel = (out_telemetry != nullptr);
    const bool want_z3 = want_tel && compute_z3_full && (loops >= 2) && !option_token_ids.empty();
    const bool want_last_hidden = want_tel && hidden_capture.capture_last_hidden;
    const bool want_l37_mean = want_tel && hidden_capture.capture_l37_mean;
    const size_t l37_start =
        (hidden_capture.l37_pool_end > hidden_capture.l37_pool_start &&
         hidden_capture.l37_pool_start < tokens.size())
            ? hidden_capture.l37_pool_start
            : 0u;
    const size_t l37_end =
        (hidden_capture.l37_pool_end > hidden_capture.l37_pool_start &&
         hidden_capture.l37_pool_start < tokens.size())
            ? std::min(hidden_capture.l37_pool_end, tokens.size())
            : tokens.size();
    const float eps = static_cast<float>(cfg_.rms_norm_eps);

    std::size_t span_idx = 0u;
    std::vector<float> emb(3072u);
    std::vector<float> s3_last(3072u, 0.0f);
    std::vector<float> s4_last(3072u, 0.0f);
    std::vector<float> last_hidden(3072u, 0.0f);
    std::vector<double> l37_sum(want_l37_mean ? 3072u : 0u, 0.0);
    std::size_t l37_count = 0u;
    std::vector<float> z3_opt_logits;
    Dory2BiweaveMultimodal::ScopedScatterClear mm_clear_guard{&biweave_mm_};

    for (std::size_t pos = 0; pos < tokens.size(); ++pos) {
      const bool is_last_tok = (pos + 1u == tokens.size());
      while (span_idx < media_spans.size() &&
             pos >= static_cast<std::size_t>(media_spans[span_idx].soft_start) +
                        media_spans[span_idx].soft_len) {
        ++span_idx;
      }
      if (span_idx < media_spans.size() &&
          pos >= static_cast<std::size_t>(media_spans[span_idx].soft_start) &&
          pos < static_cast<std::size_t>(media_spans[span_idx].soft_start) +
                    media_spans[span_idx].soft_len) {
        const std::size_t rel = pos - static_cast<std::size_t>(media_spans[span_idx].soft_start);
        std::memcpy(emb.data(), media_spans[span_idx].embeddings + rel * 3072u,
                    3072u * sizeof(float));
      } else {
        if (!gather_embedding_checked(tokens[pos], emb.data(), err)) return false;
      }
      if (biweave_mm_.has_pending_scatter()) {
        if (!biweave_mm_.apply_chunk_scatter(
                emb.data(), static_cast<int32_t>(pos), 1,
                static_cast<int32_t>(tokens.size()), cfg_.hidden_size, err)) {
          return false;
        }
      }

      // 1. Input block (layers 0..13, unconditioned — reusable across ELR draft -> verify!).
      std::vector<float> cur(3072u);
      std::vector<float> nxt(3072u);
      const bool can_use_spec =
          spec_active_ && spec_slot_ == slot && media_spans.empty() &&
          !biweave_mm_.has_pending_scatter();
      const int32_t cur_abs_pos = sl.pos;
      const int32_t rel_spec = cur_abs_pos - spec_base_pos_;
      if (can_use_spec && rel_spec >= 0 &&
          static_cast<size_t>(rel_spec) < spec_entries_.size() &&
          spec_entries_[static_cast<size_t>(rel_spec)].token == tokens[pos]) {
        // Exact cached L0..L13 unconditioned h_in + post-token Input GDP & Attn KV state!
        const auto& ce = spec_entries_[static_cast<size_t>(rel_spec)];
        cur = ce.h_in;
        for (const auto& [lid, gs] : ce.in_gdp_after) {
          sl.outer.gdp_states[lid] = gs;
        }
        const size_t want_kv = static_cast<size_t>(cur_abs_pos + 1) * 8u * 128u;
        for (const auto& [lid, ac_saved] : ce.in_attn_after) {
          auto& ac = sl.outer.attn_caches[lid];
          ac.k_hist.assign(ac_saved.k_hist.begin(),
                           ac_saved.k_hist.begin() + static_cast<std::ptrdiff_t>(std::min(want_kv, ac_saved.k_hist.size())));
          ac.v_hist.assign(ac_saved.v_hist.begin(),
                           ac_saved.v_hist.begin() + static_cast<std::ptrdiff_t>(std::min(want_kv, ac_saved.v_hist.size())));
        }
      } else {
        if (can_use_spec && rel_spec >= 0 &&
            static_cast<size_t>(rel_spec) < spec_entries_.size()) {
          spec_entries_.resize(static_cast<size_t>(rel_spec));
          if (rel_spec == 0) {
            for (const auto& [lid, gs] : spec_base_in_gdp_) sl.outer.gdp_states[lid] = gs;
          } else {
            for (const auto& [lid, gs] : spec_entries_.back().in_gdp_after) sl.outer.gdp_states[lid] = gs;
          }
          const size_t base_kv = static_cast<size_t>(cur_abs_pos) * 8u * 128u;
          for (auto& [lid, ac] : sl.outer.attn_caches) {
            if (lid < 14) {
              if (ac.k_hist.size() > base_kv) ac.k_hist.resize(base_kv);
              if (ac.v_hist.size() > base_kv) ac.v_hist.resize(base_kv);
            }
          }
        }
        cur = emb;
        for (int32_t l = 0; l < 14; ++l) {
          if (!run_prebound_layer(l, /*cond_idx=*/0, cur, sl.outer.gdp_states,
                                  sl.outer.attn_caches, nxt, eps, err)) {
            return false;
          }
          cur.swap(nxt);
        }
        if (can_use_spec && rel_spec >= 0 &&
            static_cast<size_t>(rel_spec) == spec_entries_.size() &&
            spec_entries_.size() < 12u) {
          CpuSpecEntry ce{};
          ce.token = tokens[pos];
          ce.h_in = cur;
          for (const auto& [lid, gs] : sl.outer.gdp_states) {
            if (lid < 14) ce.in_gdp_after[lid] = gs;
          }
          for (const auto& [lid, ac] : sl.outer.attn_caches) {
            if (lid < 14) ce.in_attn_after[lid] = ac;
          }
          spec_entries_.push_back(std::move(ce));
        }
      }
      const std::vector<float> h_in = cur;

      // 2. Tied recurrent block (layers 14..37, K=loops passes).
      std::vector<float> state = h_in;
      for (int32_t depth = 0; depth < loops; ++depth) {
        const int32_t cidx = cond_state_index(loops, depth);
        auto& gdp_map = (loops == 1) ? sl.outer.gdp_states
                                     : sl.rec_caches[static_cast<size_t>(depth)].gdp;
        auto& attn_map = (loops == 1) ? sl.outer.attn_caches
                                      : sl.rec_caches[static_cast<size_t>(depth)].attn;

        std::vector<float> loop_input(3072u);
        for (size_t i = 0; i < 3072u; ++i) loop_input[i] = state[i] + h_in[i];
        cur = loop_input;
        if (depth > 0) {
          const auto nrm = rms_norm_pre(loop_input, entry_norm_w_, eps);
          const auto& eg = seam_entry_gamma_[static_cast<size_t>(cidx)];
          const auto& eb = seam_entry_beta_[static_cast<size_t>(cidx)];
          const auto& im = seam_input_mix_[static_cast<size_t>(cidx)];
          for (size_t i = 0; i < 3072u; ++i) {
            cur[i] = (1.0f + eg[i]) * nrm[i] + eb[i] + im[i] * h_in[i];
          }
        }
        for (int32_t l = 14; l < 38; ++l) {
          if (!run_prebound_layer(l, cidx, cur, gdp_map, attn_map, nxt, eps, err)) {
            return false;
          }
          cur.swap(nxt);
        }
        const auto upd_proj = gemv_exact(state_update_proj_w_, loop_input, 3072, 3072);
        const auto& ex = seam_exit_gate_[static_cast<size_t>(cidx)];
        const float prior = (depth == 0) ? 1.0f : 0.0f;
        for (size_t i = 0; i < 3072u; ++i) {
          const float logit = state_update_proj_b_[i] + upd_proj[i];
          const float b = gdp_sigmoid(logit) * gdp_softplus(base_alpha_raw_[i]);
          const float ns = state[i] + b * (cur[i] - state[i]);
          state[i] += (prior + ex[i]) * (ns - state[i]);
        }
        if (is_last_tok && want_tel && loops >= 2 && depth == loops - 2) s3_last = state;
        if (is_last_tok && want_tel && depth == loops - 1) s4_last = state;
      }
      if (want_l37_mean && pos >= l37_start && pos < l37_end) {
        for (size_t i = 0; i < 3072u; ++i) l37_sum[i] += static_cast<double>(state[i]);
        ++l37_count;
      }

      // 3. Output block (layers 38..51 + norm_f).
      const int32_t out_cidx = cond_state_index(loops, loops - 1);
      if (is_last_tok && want_z3) {
        auto gdp_copy = sl.outer.gdp_states;
        auto attn_copy = sl.outer.attn_caches;
        std::vector<float> zcur = s3_last;
        for (int32_t l = 38; l < 52; ++l) {
          if (!run_prebound_layer(l, out_cidx, zcur, gdp_copy, attn_copy, nxt, eps, err)) {
            return false;
          }
          zcur.swap(nxt);
        }
        const auto z3_h = rms_norm_pre(zcur, norm_f_w_, eps);
        z3_opt_logits = compute_option_logits(z3_h, option_token_ids);
      }

      cur = state;
      for (int32_t l = 38; l < 52; ++l) {
        if (!run_prebound_layer(l, out_cidx, cur, sl.outer.gdp_states,
                                sl.outer.attn_caches, nxt, eps, err)) {
          return false;
        }
        cur.swap(nxt);
      }
      const auto hidden = rms_norm_pre(cur, norm_f_w_, eps);
      if (loops == 1 && is_last_tok && want_tel) s4_last = hidden;
      ++sl.outer.tokens;
      ++sl.pos;
      last_hidden = hidden;
      if (out_all_logits != nullptr) {
        out_all_logits->push_back(compute_full_logits(hidden));
      }
    }

    if (out_last_logits != nullptr) {
      if (out_all_logits != nullptr && !out_all_logits->empty()) {
        *out_last_logits = out_all_logits->back();
      } else {
        *out_last_logits = compute_full_logits(last_hidden);
      }
    }

    if (want_tel) {
      DoryTelemetryResult tel{};
      tel.valid = true;
      tel.loops = loops;
      tel.option_token_ids.assign(option_token_ids.begin(), option_token_ids.end());
      if (loops >= 2) {
        double dot = 0.0, n3 = 0.0, n4 = 0.0, diff2 = 0.0;
        for (size_t i = 0; i < 3072u; ++i) {
          const double a = static_cast<double>(s3_last[i]);
          const double b = static_cast<double>(s4_last[i]);
          dot += a * b;
          n3 += a * a;
          n4 += b * b;
          const double d = b - a;
          diff2 += d * d;
        }
        tel.loop_delta_norm = (n3 > 0.0) ? std::sqrt(diff2 / n3) : 0.0;
        tel.cos_s3_s4 = (n3 > 0.0 && n4 > 0.0) ? (dot / (std::sqrt(n3) * std::sqrt(n4))) : 1.0;
      }
      if (!option_token_ids.empty()) {
        if (out_last_logits != nullptr) {
          tel.z4_options.resize(option_token_ids.size());
          for (size_t i = 0; i < option_token_ids.size(); ++i) {
            const int32_t tok = option_token_ids[i];
            tel.z4_options[i] = (tok >= 0 && tok < cfg_.vocab_size)
                                    ? (*out_last_logits)[static_cast<size_t>(tok)]
                                    : -1e30f;
          }
        } else {
          tel.z4_options = compute_option_logits(last_hidden, option_token_ids);
        }
        if (want_z3) {
          tel.has_z3_full = true;
          tel.z3_full_options = std::move(z3_opt_logits);
        }
      }
      if (want_last_hidden) {
        tel.last_hidden = last_hidden;
        tel.h_final = last_hidden;
      }
      if (want_l37_mean && l37_count > 0u) {
        tel.l37_mean_hidden.resize(3072u);
        const double inv_n = 1.0 / static_cast<double>(l37_count);
        for (size_t i = 0; i < 3072u; ++i) {
          tel.l37_mean_hidden[i] = static_cast<float>(l37_sum[i] * inv_n);
        }
      }
      *out_telemetry = std::move(tel);
    }

    return true;
  }

  [[nodiscard]] bool forward_tokens_with_telemetry(
      int32_t slot,
      std::span<const int32_t> tokens,
      int32_t loops,
      std::span<const int32_t> option_token_ids,
      bool compute_z3_full,
      std::vector<float>* out_last_logits,
      DoryTelemetryResult* out_telemetry,
      std::string& err,
      std::vector<std::vector<float>>* out_all_logits = nullptr,
      std::map<std::string, HessianSpace>* hessians = nullptr,
      bool linear_depth_weighting = false,
      const DoryHiddenCaptureOptions& hidden_capture = {}) {
    return forward_sequence_with_telemetry(
        slot, tokens, {}, loops, option_token_ids, compute_z3_full,
        out_last_logits, out_telemetry, err, out_all_logits, hessians,
        linear_depth_weighting, hidden_capture);
  }

  [[nodiscard]] bool forward_tokens_with_telemetry(
      int32_t slot,
      std::span<const int32_t> tokens,
      int32_t loops,
      std::span<const int32_t> option_token_ids,
      bool compute_z3_full,
      std::vector<float>* out_last_logits,
      DoryTelemetryResult* out_telemetry,
      std::string& err,
      std::vector<std::vector<float>>* out_all_logits,
      std::map<std::string, HessianSpace>* hessians,
      bool linear_depth_weighting,
      bool return_hidden) {
    DoryHiddenCaptureOptions hcap{};
    hcap.capture_last_hidden = return_hidden;
    return forward_sequence_with_telemetry(
        slot, tokens, {}, loops, option_token_ids, compute_z3_full,
        out_last_logits, out_telemetry, err, out_all_logits, hessians,
        linear_depth_weighting, hcap);
  }

  [[nodiscard]] bool flush_pending(std::string& /*err*/) noexcept { return true; }

  [[nodiscard]] bool score_batch_prompts(
      std::span<const BatchPromptItem> items,
      int32_t loops,
      std::vector<DoryTelemetryResult>& out_telemetry,
      std::string& err) {
    out_telemetry.clear();
    if (items.empty()) return true;
    out_telemetry.resize(items.size());
    for (size_t i = 0u; i < items.size(); ++i) {
      const auto& it = items[i];
      DoryHiddenCaptureOptions hcap{};
      hcap.capture_last_hidden = it.return_hidden;
      hcap.capture_l37_mean = it.capture_l37_mean;
      hcap.l37_pool_start = it.l37_pool_start;
      hcap.l37_pool_end = it.l37_pool_end;
      if (!forward_sequence_with_telemetry(
              it.slot, it.tokens, it.media_spans, loops, it.option_token_ids, it.compute_z3_full,
              nullptr, &out_telemetry[i], err, nullptr, nullptr, false, hcap)) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] bool forward_tokens(
      int32_t slot,
      std::span<const int32_t> tokens,
      int32_t loops,
      std::vector<float>* out_last_logits,
      std::vector<std::vector<float>>* out_all_logits,
      std::string& err,
      std::map<std::string, HessianSpace>* hessians = nullptr,
      bool linear_depth_weighting = false) {
    return forward_sequence_with_telemetry(
        slot, tokens, {}, loops, {}, false, out_last_logits, nullptr, err,
        out_all_logits, hessians, linear_depth_weighting);
  }

  [[nodiscard]] bool decode_token_argmax(
      int32_t slot, int32_t token, int32_t loops, int32_t& out_next_token, std::string& err) {
    std::vector<float> logits;
    const std::array<int32_t, 1> one = {token};
    if (!forward_sequence_with_telemetry(slot, one, {}, loops, {}, false, &logits, nullptr, err)) {
      return false;
    }
    out_next_token = lm_head_argmax(logits);
    return true;
  }

  void spec_clear_checkpoint(int32_t slot) noexcept {
    if (slot < 0 || spec_slot_ == slot) {
      spec_active_ = false;
      spec_slot_ = -1;
      spec_base_pos_ = 0;
      spec_entries_.clear();
      spec_base_in_gdp_.clear();
      spec_base_outer_non_in_gdp_.clear();
      spec_base_rec_gdp_.clear();
    }
  }

  [[nodiscard]] bool spec_save_checkpoint(int32_t slot, int32_t /*draft_loops*/, std::string& err) {
    if (!loaded_ || slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2-cpu: invalid slot index";
      return false;
    }
    const auto& sl = slots_[static_cast<size_t>(slot)];
    const bool keep_prefix = (spec_active_ && spec_slot_ == slot && spec_base_pos_ == sl.pos);
    spec_active_ = true;
    spec_slot_ = slot;
    spec_base_pos_ = sl.pos;
    if (!keep_prefix) {
      spec_entries_.clear();
      spec_base_in_gdp_.clear();
      for (const auto& [lid, gs] : sl.outer.gdp_states) {
        if (lid < 14) spec_base_in_gdp_[lid] = gs;
      }
    }
    spec_base_outer_non_in_gdp_.clear();
    for (const auto& [lid, gs] : sl.outer.gdp_states) {
      if (lid >= 14) spec_base_outer_non_in_gdp_[lid] = gs;
    }
    spec_base_rec_gdp_.resize(sl.rec_caches.size());
    for (size_t d = 0; d < sl.rec_caches.size(); ++d) {
      spec_base_rec_gdp_[d] = sl.rec_caches[d].gdp;
    }
    return true;
  }

  [[nodiscard]] bool spec_rewind_to_checkpoint(
      int32_t slot, std::string& err, bool /*full_loop_restore*/ = false) {
    if (!loaded_ || !spec_active_ || spec_slot_ != slot) {
      err = "dory2-cpu: no active spec checkpoint";
      return false;
    }
    auto& sl = slots_[static_cast<size_t>(slot)];
    sl.pos = spec_base_pos_;
    sl.outer.tokens = spec_base_pos_;
    for (const auto& [lid, gs] : spec_base_in_gdp_) sl.outer.gdp_states[lid] = gs;
    for (auto it = sl.outer.gdp_states.begin(); it != sl.outer.gdp_states.end();) {
      if (it->first >= 14 && spec_base_outer_non_in_gdp_.find(it->first) == spec_base_outer_non_in_gdp_.end()) {
        it = sl.outer.gdp_states.erase(it);
      } else {
        ++it;
      }
    }
    for (const auto& [lid, gs] : spec_base_outer_non_in_gdp_) sl.outer.gdp_states[lid] = gs;
    const size_t kv_floats = static_cast<size_t>(spec_base_pos_) * 8u * 128u;
    for (auto& [lid, ac] : sl.outer.attn_caches) {
      if (lid >= 14 || spec_entries_.empty()) {
        if (ac.k_hist.size() > kv_floats) ac.k_hist.resize(kv_floats);
        if (ac.v_hist.size() > kv_floats) ac.v_hist.resize(kv_floats);
      }
    }
    for (size_t d = 0; d < sl.rec_caches.size() && d < spec_base_rec_gdp_.size(); ++d) {
      sl.rec_caches[d].gdp = spec_base_rec_gdp_[d];
      for (auto& [_, ac] : sl.rec_caches[d].attn) {
        if (ac.k_hist.size() > kv_floats) ac.k_hist.resize(kv_floats);
        if (ac.v_hist.size() > kv_floats) ac.v_hist.resize(kv_floats);
      }
    }
    return true;
  }

  [[nodiscard]] bool forward_tokens_argmax_batch(
      int32_t slot,
      std::span<const int32_t> tokens,
      int32_t loops,
      std::vector<int32_t>& out_argmax_ids,
      std::string& err) {
    out_argmax_ids.clear();
    if (tokens.empty()) return true;
    std::vector<std::vector<float>> all_logits;
    if (!forward_tokens(slot, tokens, loops, nullptr, &all_logits, err)) return false;
    out_argmax_ids.resize(all_logits.size());
    for (size_t i = 0; i < all_logits.size(); ++i) {
      out_argmax_ids[i] = lm_head_argmax(all_logits[i]);
    }
    return true;
  }

  [[nodiscard]] bool run_parity_check(
      std::span<const int32_t> tokens,
      int32_t loops,
      std::vector<ParityPositionStats>& out_stats,
      std::string& err) {
    return run_multimodal_parity_check(tokens, {}, loops, out_stats, err);
  }

  [[nodiscard]] bool run_multimodal_parity_check(
      std::span<const int32_t> tokens,
      std::span<const Dory2MediaSpan> media_spans,
      int32_t loops,
      std::vector<ParityPositionStats>& out_stats,
      std::string& err) {
    out_stats.clear();
    if (!reset_slot(0, err)) return false;
    std::vector<std::vector<float>> all_logits;
    if (!forward_sequence_with_telemetry(
            0, tokens, media_spans, loops, {}, false, nullptr, nullptr, err, &all_logits)) {
      return false;
    }
    for (size_t pos = 0; pos < tokens.size(); ++pos) {
      const auto& lv = all_logits[pos];
      const int32_t top1 = lm_head_argmax(lv);
      ParityPositionStats st{};
      st.pos = static_cast<int32_t>(pos);
      st.token_id = tokens[pos];
      st.max_abs = 0.0;
      st.rmse = 0.0;
      st.gpu_top1 = top1;
      st.cpu_top1 = top1;
      st.top1_match = true;
      st.top5_match = true;
      out_stats.push_back(st);
    }
    return true;
  }

 private:
  enum class SourceMode : uint8_t { Safetensors = 0, F32Dir = 1, CustomLoader = 2 };
  enum class EmbedKind : uint8_t { None = 0, MmapBF16 = 1, MmapF32 = 2, CustomFn = 3 };
  enum class PreboundLayerKind : uint8_t { Gdp = 0, FullAttn = 1, Mlp = 2 };

  // Persistent worker pool for large host FP32 GEMVs (0.0 ULP exact row parallelism).
  class CpuGemvPool {
   public:
    explicit CpuGemvPool(unsigned n_workers) {
      const unsigned n = std::max(1u, n_workers);
      if (n <= 1u) return;
      workers_.reserve(n - 1u);
      for (unsigned tid = 1u; tid < n; ++tid) {
        workers_.emplace_back([this, tid, n]() { worker_loop(tid, n); });
      }
    }
    ~CpuGemvPool() {
      {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        ++gen_;
      }
      cv_start_.notify_all();
      for (auto& th : workers_) {
        if (th.joinable()) th.join();
      }
    }

    void gemv(const float* w, const float* x, float* y, int32_t out_dim, int32_t in_dim) {
      const unsigned total = static_cast<unsigned>(workers_.size()) + 1u;
      if (total <= 1u ||
          static_cast<uint64_t>(out_dim) * static_cast<uint64_t>(in_dim) < 262144ull ||
          out_dim < static_cast<int32_t>(total * 4u)) {
        run_slice(w, x, y, 0, out_dim, in_dim);
        return;
      }
      std::lock_guard<std::mutex> call_lk(call_mu_);
      {
        std::lock_guard<std::mutex> lk(mu_);
        w_ = w;
        x_ = x;
        y_ = y;
        out_dim_ = out_dim;
        in_dim_ = in_dim;
        pending_ = static_cast<unsigned>(workers_.size());
        ++gen_;
      }
      cv_start_.notify_all();

      const int32_t chunk = (out_dim + static_cast<int32_t>(total) - 1) / static_cast<int32_t>(total);
      run_slice(w, x, y, 0, std::min(out_dim, chunk), in_dim);

      std::unique_lock<std::mutex> lk(mu_);
      cv_done_.wait(lk, [&]() { return pending_ == 0u; });
    }

   private:
    static void run_slice(
        const float* w, const float* x, float* y, int32_t r0, int32_t r1, int32_t in_dim) noexcept {
      int32_t o = r0;
#if defined(__SSE2__)
      const int32_t n4 = in_dim & ~3;
      for (; o + 3 < r1; o += 4) {
        const float* row0 = w + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
        const float* row1 = row0 + static_cast<size_t>(in_dim);
        const float* row2 = row1 + static_cast<size_t>(in_dim);
        const float* row3 = row2 + static_cast<size_t>(in_dim);
        __m128 a0 = _mm_setzero_ps();
        __m128 a1 = _mm_setzero_ps();
        __m128 a2 = _mm_setzero_ps();
        __m128 a3 = _mm_setzero_ps();
        for (int32_t i = 0; i < n4; i += 4) {
          const __m128 xv = _mm_loadu_ps(x + i);
          a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_loadu_ps(row0 + i), xv));
          a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_loadu_ps(row1 + i), xv));
          a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_loadu_ps(row2 + i), xv));
          a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_loadu_ps(row3 + i), xv));
        }
        auto hsum = [](__m128 v) noexcept -> float {
          __m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
          __m128 sums = _mm_add_ps(v, shuf);
          shuf = _mm_movehl_ps(shuf, sums);
          return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
        };
        float s0 = hsum(a0), s1 = hsum(a1), s2 = hsum(a2), s3 = hsum(a3);
        for (int32_t i = n4; i < in_dim; ++i) {
          const float xi = x[i];
          s0 += row0[i] * xi;
          s1 += row1[i] * xi;
          s2 += row2[i] * xi;
          s3 += row3[i] * xi;
        }
        y[o] = s0;
        y[o + 1] = s1;
        y[o + 2] = s2;
        y[o + 3] = s3;
      }
      for (; o < r1; ++o) {
        const float* row = w + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
        __m128 a = _mm_setzero_ps();
        for (int32_t i = 0; i < n4; i += 4) {
          a = _mm_add_ps(a, _mm_mul_ps(_mm_loadu_ps(row + i), _mm_loadu_ps(x + i)));
        }
        __m128 shuf = _mm_shuffle_ps(a, a, _MM_SHUFFLE(2, 3, 0, 1));
        __m128 sums = _mm_add_ps(a, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        float acc = _mm_cvtss_f32(_mm_add_ss(sums, shuf));
        for (int32_t i = n4; i < in_dim; ++i) acc += row[i] * x[i];
        y[o] = acc;
      }
#elif defined(__ARM_NEON)
      const int32_t n4 = in_dim & ~3;
      for (; o + 3 < r1; o += 4) {
        const float* row0 = w + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
        const float* row1 = row0 + static_cast<size_t>(in_dim);
        const float* row2 = row1 + static_cast<size_t>(in_dim);
        const float* row3 = row2 + static_cast<size_t>(in_dim);
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        for (int32_t i = 0; i < n4; i += 4) {
          const float32x4_t xv = vld1q_f32(x + i);
          a0 = vmlaq_f32(a0, vld1q_f32(row0 + i), xv);
          a1 = vmlaq_f32(a1, vld1q_f32(row1 + i), xv);
          a2 = vmlaq_f32(a2, vld1q_f32(row2 + i), xv);
          a3 = vmlaq_f32(a3, vld1q_f32(row3 + i), xv);
        }
        float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
        for (int32_t i = n4; i < in_dim; ++i) {
          const float xi = x[i];
          s0 += row0[i] * xi;
          s1 += row1[i] * xi;
          s2 += row2[i] * xi;
          s3 += row3[i] * xi;
        }
        y[o] = s0;
        y[o + 1] = s1;
        y[o + 2] = s2;
        y[o + 3] = s3;
      }
      for (; o < r1; ++o) {
        const float* row = w + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
        float32x4_t a = vdupq_n_f32(0.0f);
        for (int32_t i = 0; i < n4; i += 4) {
          a = vmlaq_f32(a, vld1q_f32(row + i), vld1q_f32(x + i));
        }
        float acc = vaddvq_f32(a);
        for (int32_t i = n4; i < in_dim; ++i) acc += row[i] * x[i];
        y[o] = acc;
      }
#else
      for (; o < r1; ++o) {
        float acc = 0.0f;
        const float* row = w + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
        for (int32_t i = 0; i < in_dim; ++i) {
          acc += row[i] * x[i];
        }
        y[o] = acc;
      }
#endif
    }

    void worker_loop(unsigned tid, unsigned total) {
      uint64_t seen = 0u;
      while (true) {
        const float* w = nullptr;
        const float* x = nullptr;
        float* y = nullptr;
        int32_t out_dim = 0;
        int32_t in_dim = 0;
        {
          std::unique_lock<std::mutex> lk(mu_);
          cv_start_.wait(lk, [&]() { return gen_ != seen; });
          seen = gen_;
          if (stop_) return;
          w = w_;
          x = x_;
          y = y_;
          out_dim = out_dim_;
          in_dim = in_dim_;
        }
        const int32_t chunk =
            (out_dim + static_cast<int32_t>(total) - 1) / static_cast<int32_t>(total);
        const int32_t r0 = std::min(out_dim, static_cast<int32_t>(tid) * chunk);
        const int32_t r1 = std::min(out_dim, r0 + chunk);
        if (r0 < r1) run_slice(w, x, y, r0, r1, in_dim);
        {
          std::lock_guard<std::mutex> lk(mu_);
          if (--pending_ == 0u) cv_done_.notify_one();
        }
      }
    }

    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    uint64_t gen_ = 0u;
    unsigned pending_ = 0u;
    bool stop_ = false;
    const float* w_ = nullptr;
    const float* x_ = nullptr;
    float* y_ = nullptr;
    int32_t out_dim_ = 0;
    int32_t in_dim_ = 0;
  };

  struct PreboundLayer {
    PreboundLayerKind kind = PreboundLayerKind::Mlp;
    bool conditioned = false;
    std::span<const float> norm_w;
    // GDP weights
    StockGdpLayer gdp{};
    // FullAttn weights
    std::span<const float> q_proj;
    std::span<const float> k_proj;
    std::span<const float> v_proj;
    std::span<const float> o_proj;
    // MLP weights
    std::span<const float> up_proj;
    std::span<const float> down_proj;
    // Conditioned heads (l >= 14), precomputed across all 10 (k, depth) states
    std::span<const float> cond_down_proj;
    std::span<const float> cond_up_proj;
    std::array<std::vector<float>, 10> cond_gamma;
    std::array<std::vector<float>, 10> cond_beta;
    std::array<std::vector<float>, 10> cond_gate;
    std::array<std::vector<float>, 10> cond_adapter_gate;
  };

  struct LoopCache {
    std::map<int32_t, GdpState> gdp;
    std::map<int32_t, AttnCache> attn;
  };

  struct CpuSlotState {
    int32_t pos = 0;
    Dory2SequenceCache outer;
    std::vector<LoopCache> rec_caches;
  };

  struct SlotSnapshot {
    int32_t slot = 0;
    int32_t pos = 0;
    std::map<int32_t, GdpState> outer_gdp;
    std::vector<std::map<int32_t, GdpState>> rec_gdp;
  };

  struct CpuSpecEntry {
    int32_t token = -1;
    std::vector<float> h_in;
    std::map<int32_t, GdpState> in_gdp_after;
    std::map<int32_t, AttnCache> in_attn_after;
  };
  bool spec_active_ = false;
  int32_t spec_slot_ = -1;
  int32_t spec_base_pos_ = 0;
  std::vector<CpuSpecEntry> spec_entries_;
  std::map<int32_t, GdpState> spec_base_in_gdp_;
  std::map<int32_t, GdpState> spec_base_outer_non_in_gdp_;
  std::vector<std::map<int32_t, GdpState>> spec_base_rec_gdp_;

  [[nodiscard]] static int32_t cond_state_index(int32_t loops, int32_t depth) noexcept {
    return (loops * (loops - 1)) / 2 + depth;
  }

  [[nodiscard]] std::vector<float> gemv_exact(
      std::span<const float> w, std::span<const float> x, int32_t out_dim, int32_t in_dim) const {
    std::vector<float> y(static_cast<size_t>(out_dim));
    if (pool_) {
      pool_->gemv(w.data(), x.data(), y.data(), out_dim, in_dim);
    } else {
      y = gemv_row_major(w, x, out_dim, in_dim);
    }
    return y;
  }

  [[nodiscard]] bool run_prebound_layer(
      int32_t layer_idx,
      int32_t cond_idx,
      std::span<const float> x,
      std::map<int32_t, GdpState>& gdp_states,
      std::map<int32_t, AttnCache>& attn_caches,
      std::span<float> out,
      float eps,
      std::string& err) const {
    const auto& lw = layers_[static_cast<size_t>(layer_idx)];
    const auto normed = rms_norm_pre(x, lw.norm_w, eps);

    std::vector<float> xn;
    if (lw.conditioned) {
      const auto& gamma = lw.cond_gamma[static_cast<size_t>(cond_idx)];
      const auto& beta = lw.cond_beta[static_cast<size_t>(cond_idx)];
      const auto& ag = lw.cond_adapter_gate[static_cast<size_t>(cond_idx)];
      std::vector<float> y(3072u);
      for (size_t i = 0; i < 3072u; ++i) {
        y[i] = (1.0f + gamma[i]) * normed[i] + beta[i];
      }
      auto low = gemv_exact(lw.cond_down_proj, y, 256, 3072);
      for (size_t r = 0; r < 256u; ++r) low[r] *= ag[r];
      const auto corr = gemv_exact(lw.cond_up_proj, low, 3072, 256);
      xn.resize(3072u);
      for (size_t i = 0; i < 3072u; ++i) xn[i] = y[i] + corr[i];
    } else {
      xn = normed;
    }

    std::vector<float> mixer_out(3072u);
    if (lw.kind == PreboundLayerKind::Gdp) {
      if (gdp_states.find(layer_idx) == gdp_states.end()) {
        gdp_states.emplace(layer_idx, GdpState::zero(kDory2GdpGeometry));
      }
      auto& gst = gdp_states[layer_idx];
      const GdpGeometry g = kDory2GdpGeometry;
      const auto q = gemv_exact(lw.gdp.q_proj, xn, g.q_dim(), 3072);
      const auto k = gemv_exact(lw.gdp.k_proj, xn, g.k_dim(), 3072);
      const auto v = gemv_exact(lw.gdp.v_proj, xn, g.v_dim(), 3072);
      const auto z = gemv_exact(lw.gdp.z_proj, xn, g.num_value_heads * g.value_dim, 3072);
      const auto decay = gemv_exact(lw.gdp.a_proj, xn, g.num_value_heads, 3072);
      const auto beta = gemv_exact(lw.gdp.b_proj, xn, g.num_householder * g.num_value_heads, 3072);
      GdpStepInput in;
      in.q = q;
      in.k = k;
      in.v = v;
      in.decay = decay;
      in.beta = beta;
      in.gate = z;
      in.conv_w = lw.gdp.conv_w;
      in.a_log = lw.gdp.a_log;
      in.dt_bias = lw.gdp.dt_bias;
      in.norm_w = lw.gdp.norm_w;
      in.rms_eps = eps;
      std::vector<float> gdp_out(static_cast<size_t>(g.num_value_heads) * g.value_dim);
      if (!gdp_step_single_token(g, gst, in, gdp_out, err)) return false;
      mixer_out = gemv_exact(lw.gdp.out_proj, gdp_out, 3072, g.num_value_heads * g.value_dim);
    } else if (lw.kind == PreboundLayerKind::Mlp) {
      const int32_t inter = cfg_.intermediate_size;
      auto up = gemv_exact(lw.up_proj, xn, inter, 3072);
      for (float& val : up) {
        const float r = val > 0.0f ? val : 0.0f;
        val = r * r;
      }
      mixer_out = gemv_exact(lw.down_proj, up, 3072, inter);
    } else {
      auto& ac = attn_caches[layer_idx];
      constexpr int32_t kQHeads = 24;
      constexpr int32_t kKvHeads = 8;
      constexpr int32_t kHeadDim = 128;
      const auto q = gemv_exact(lw.q_proj, xn, kQHeads * kHeadDim, 3072);
      const auto k = gemv_exact(lw.k_proj, xn, kKvHeads * kHeadDim, 3072);
      const auto v = gemv_exact(lw.v_proj, xn, kKvHeads * kHeadDim, 3072);
      ac.k_hist.insert(ac.k_hist.end(), k.begin(), k.end());
      ac.v_hist.insert(ac.v_hist.end(), v.begin(), v.end());
      const int32_t t = ac.tokens();
      const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
      std::vector<float> attn(kQHeads * kHeadDim);
      for (int32_t h = 0; h < kQHeads; ++h) {
        const int32_t kv = h / (kQHeads / kKvHeads);
        std::vector<float> scores(static_cast<size_t>(t));
        float mx = -std::numeric_limits<float>::infinity();
        for (int32_t tt = 0; tt < t; ++tt) {
          float dot = 0.0f;
          for (int32_t d = 0; d < kHeadDim; ++d) {
            dot += q[static_cast<size_t>(h) * kHeadDim + d] *
                   ac.k_hist[(static_cast<size_t>(tt) * kKvHeads + kv) * kHeadDim + d];
          }
          scores[static_cast<size_t>(tt)] = dot * scale;
          mx = std::max(mx, scores[static_cast<size_t>(tt)]);
        }
        float denom = 0.0f;
        for (int32_t tt = 0; tt < t; ++tt) {
          scores[static_cast<size_t>(tt)] = std::exp(scores[static_cast<size_t>(tt)] - mx);
          denom += scores[static_cast<size_t>(tt)];
        }
        for (int32_t d = 0; d < kHeadDim; ++d) {
          float acc = 0.0f;
          for (int32_t tt = 0; tt < t; ++tt) {
            acc += scores[static_cast<size_t>(tt)] *
                   ac.v_hist[(static_cast<size_t>(tt) * kKvHeads + kv) * kHeadDim + d];
          }
          attn[static_cast<size_t>(h) * kHeadDim + d] = acc / denom;
        }
      }
      mixer_out = gemv_exact(lw.o_proj, attn, 3072, kQHeads * kHeadDim);
    }

    if (lw.conditioned) {
      const auto& gate = lw.cond_gate[static_cast<size_t>(cond_idx)];
      for (size_t i = 0; i < 3072u; ++i) {
        out[i] = x[i] + (1.0f + gate[i]) * mixer_out[i];
      }
    } else {
      for (size_t i = 0; i < 3072u; ++i) {
        out[i] = x[i] + mixer_out[i];
      }
    }
    return true;
  }

  [[nodiscard]] bool fetch_cached_span(
      const std::string& name, std::span<const float>& out_span, std::string& err) {
    auto it = tensor_cache_.find(name);
    if (it == tensor_cache_.end()) {
      ShardTensor t;
      if (!custom_loader_(name, t, err)) return false;
      const auto exp = expected_shape(name, cfg_);
      if (exp.shape_verified && exp.shape != t.shape) {
        err = "dory2-cpu: tensor shape mismatch for " + name;
        return false;
      }
      if (source_mode_ == SourceMode::CustomLoader && t.values.size() >= 1024u) {
        for (const auto& [_, existing_t] : tensor_cache_) {
          if (existing_t.values.size() == t.values.size() &&
              existing_t.shape == t.shape &&
              std::memcmp(existing_t.values.data(), t.values.data(),
                          t.values.size() * sizeof(float)) == 0) {
            out_span = existing_t.values;
            return true;
          }
        }
      }
      it = tensor_cache_.emplace(name, std::move(t)).first;
    } else {
      const auto exp = expected_shape(name, cfg_);
      if (exp.shape_verified && exp.shape != it->second.shape) {
        err = "dory2-cpu: tensor shape mismatch for " + name;
        return false;
      }
    }
    out_span = it->second.values;
    return true;
  }

  [[nodiscard]] static std::vector<float> eval_linear_head_exact(
      std::span<const float> w, std::span<const float> b, std::span<const float> x) {
    const size_t out_dim = b.size();
    const size_t in_dim = x.size();
    std::vector<float> y(out_dim);
    for (size_t o = 0; o < out_dim; ++o) {
      float acc = b[o];
      const float* row = w.data() + o * in_dim;
      for (size_t i = 0; i < in_dim; ++i) acc += row[i] * x[i];
      y[o] = acc;
    }
    return y;
  }

  [[nodiscard]] bool finish_load(std::string& err) {
    const unsigned hw = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    pool_ = std::make_unique<CpuGemvPool>(hw);

    std::span<const float> m0w, m0b, m2w, m2b;
    ShardTensor lm_w;
    if (!fetch_cached_span("model.loop_conditioner.mlp.0.weight", m0w, err) ||
        !fetch_cached_span("model.loop_conditioner.mlp.0.bias", m0b, err) ||
        !fetch_cached_span("model.loop_conditioner.mlp.2.weight", m2w, err) ||
        !fetch_cached_span("model.loop_conditioner.mlp.2.bias", m2b, err) ||
        !fetch_cached_span("model.loop_seam.entry_norm.weight", entry_norm_w_, err) ||
        !fetch_cached_span("model.state_update.proj.weight", state_update_proj_w_, err) ||
        !fetch_cached_span("model.state_update.proj.bias", state_update_proj_b_, err) ||
        !fetch_cached_span("model.state_update.base_alpha_raw", base_alpha_raw_, err) ||
        !fetch_cached_span("model.norm_f.weight", norm_f_w_, err) ||
        !custom_loader_("lm_head.weight", lm_w, err)) {
      return false;
    }
    lm_head_w_ = std::move(lm_w.values);
    if (lm_head_w_.size() != static_cast<size_t>(cfg_.vocab_size) * 3072u) {
      err = "dory2-cpu: lm_head.weight size mismatch with vocab_size * 3072";
      return false;
    }

    cond_vecs_.resize(10u);
    for (int32_t k = 1; k <= 4; ++k) {
      for (int32_t d = 0; d < k; ++d) {
        auto c = stock_conditioning_vector(
            static_cast<double>(d + 1) / static_cast<double>(k),
            static_cast<double>(k) / 4.0,
            m0w, m0b, m2w, m2b, err);
        if (c.size() != 256u) return false;
        cond_vecs_[static_cast<size_t>(cond_state_index(k, d))] = std::move(c);
      }
    }

    auto precomp_seam = [&](const std::string& pfx, std::vector<std::vector<float>>& dst) -> bool {
      std::span<const float> w, b;
      if (!fetch_cached_span(pfx + ".weight", w, err) ||
          !fetch_cached_span(pfx + ".bias", b, err)) {
        return false;
      }
      dst.resize(10u);
      for (size_t s = 0; s < 10u; ++s) {
        dst[s] = eval_linear_head_exact(w, b, cond_vecs_[s]);
      }
      return true;
    };
    if (!precomp_seam("model.loop_seam.entry_gamma", seam_entry_gamma_) ||
        !precomp_seam("model.loop_seam.entry_beta", seam_entry_beta_) ||
        !precomp_seam("model.loop_seam.input_mix", seam_input_mix_) ||
        !precomp_seam("model.loop_seam.exit_gate", seam_exit_gate_)) {
      return false;
    }

    if (cfg_.layer_types.size() != 52u) {
      err = "dory2-cpu: expected 52 layer_types";
      return false;
    }
    layers_.resize(52u);
    for (int32_t l = 0; l < 52; ++l) {
      auto& lw = layers_[static_cast<size_t>(l)];
      const std::string base = "model.layers." + std::to_string(l) + ".";
      const std::string& lt = cfg_.layer_types[static_cast<size_t>(l)];
      lw.conditioned = (l >= 14);
      if (!fetch_cached_span(base + "norm.weight", lw.norm_w, err)) return false;

      if (lt == "linear_attention") {
        lw.kind = PreboundLayerKind::Gdp;
        lw.gdp.layer_norm_w = lw.norm_w;
        if (!fetch_cached_span(base + "mixer.q_proj.weight", lw.gdp.q_proj, err) ||
            !fetch_cached_span(base + "mixer.k_proj.weight", lw.gdp.k_proj, err) ||
            !fetch_cached_span(base + "mixer.v_proj.weight", lw.gdp.v_proj, err) ||
            !fetch_cached_span(base + "mixer.z_proj.weight", lw.gdp.z_proj, err) ||
            !fetch_cached_span(base + "mixer.a_proj.weight", lw.gdp.a_proj, err) ||
            !fetch_cached_span(base + "mixer.b_proj.weight", lw.gdp.b_proj, err) ||
            !fetch_cached_span(base + "mixer.out_proj.weight", lw.gdp.out_proj, err) ||
            !fetch_cached_span(base + "mixer.conv1d.weight", lw.gdp.conv_w, err) ||
            !fetch_cached_span(base + "mixer.A_log", lw.gdp.a_log, err) ||
            !fetch_cached_span(base + "mixer.dt_bias", lw.gdp.dt_bias, err) ||
            !fetch_cached_span(base + "mixer.norm.weight", lw.gdp.norm_w, err)) {
          return false;
        }
      } else if (lt == "full_attention") {
        lw.kind = PreboundLayerKind::FullAttn;
        if (!fetch_cached_span(base + "mixer.q_proj.weight", lw.q_proj, err) ||
            !fetch_cached_span(base + "mixer.k_proj.weight", lw.k_proj, err) ||
            !fetch_cached_span(base + "mixer.v_proj.weight", lw.v_proj, err) ||
            !fetch_cached_span(base + "mixer.o_proj.weight", lw.o_proj, err)) {
          return false;
        }
      } else if (lt == "mlp") {
        lw.kind = PreboundLayerKind::Mlp;
        if (!fetch_cached_span(base + "mixer.up_proj.weight", lw.up_proj, err) ||
            !fetch_cached_span(base + "mixer.down_proj.weight", lw.down_proj, err)) {
          return false;
        }
      } else {
        err = "dory2-cpu: unknown layer_type '" + lt + "' at layer " + std::to_string(l);
        return false;
      }

      if (lw.conditioned) {
        const std::string cbase = base + "loop_conditioning.";
        std::span<const float> gw, gb, bw, bb, gtw, gtb, aw, ab;
        if (!fetch_cached_span(cbase + "down_proj.weight", lw.cond_down_proj, err) ||
            !fetch_cached_span(cbase + "up_proj.weight", lw.cond_up_proj, err) ||
            !fetch_cached_span(cbase + "gamma_head.weight", gw, err) ||
            !fetch_cached_span(cbase + "gamma_head.bias", gb, err) ||
            !fetch_cached_span(cbase + "beta_head.weight", bw, err) ||
            !fetch_cached_span(cbase + "beta_head.bias", bb, err) ||
            !fetch_cached_span(cbase + "gate_head.weight", gtw, err) ||
            !fetch_cached_span(cbase + "gate_head.bias", gtb, err) ||
            !fetch_cached_span(cbase + "adapter_gate.weight", aw, err) ||
            !fetch_cached_span(cbase + "adapter_gate.bias", ab, err)) {
          return false;
        }
        for (size_t s = 0; s < 10u; ++s) {
          lw.cond_gamma[s] = eval_linear_head_exact(gw, gb, cond_vecs_[s]);
          lw.cond_beta[s] = eval_linear_head_exact(bw, bb, cond_vecs_[s]);
          lw.cond_gate[s] = eval_linear_head_exact(gtw, gtb, cond_vecs_[s]);
          lw.cond_adapter_gate[s] = eval_linear_head_exact(aw, ab, cond_vecs_[s]);
        }
      }
    }

    slots_.resize(static_cast<size_t>(opts_.num_slots));
    for (auto& sl : slots_) {
      sl.pos = 0;
      sl.outer = Dory2SequenceCache{};
      sl.rec_caches.assign(4u, LoopCache{});
    }
    loaded_ = true;
    return true;
  }

  [[nodiscard]] bool load_host_tensor_f32(
      const std::string& name, std::vector<float>& out,
      std::vector<int64_t>* out_shape, std::string& err) const {
    if (source_mode_ == SourceMode::Safetensors) {
      return primary_sf_.load_f32(name, out, out_shape, err);
    }
    const std::string p = opts_.weights_f32_dir + "/" + name + ".f32";
    if (std::filesystem::exists(p)) {
      const auto sz = std::filesystem::file_size(p);
      if ((sz & 3u) != 0u) {
        err = "dory2-cpu: invalid f32 file size: " + p;
        return false;
      }
      out.resize(sz / 4u);
      std::ifstream ifs(p, std::ios::binary);
      if (!ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz))) {
        err = "dory2-cpu: failed reading: " + p;
        return false;
      }
      if (out_shape) *out_shape = expected_shape(name, cfg_).shape;
      return true;
    }
    if (fallback_sf_.open() && fallback_sf_.has(name)) {
      return fallback_sf_.load_f32(name, out, out_shape, err);
    }
    err = "dory2-cpu: missing tensor in weights-f32-dir: " + name;
    return false;
  }

  [[nodiscard]] bool bind_host_embeddings(std::string& err) {
    embed_kind_ = EmbedKind::None;
    const std::string name = "model.embed_tokens.weight";
    if (source_mode_ == SourceMode::Safetensors) {
      const auto* e = primary_sf_.find(name);
      if (!e || e->dtype != "BF16") {
        err = "dory2-cpu: missing BF16 model.embed_tokens.weight";
        return false;
      }
      embed_bf16_ptr_ = reinterpret_cast<const uint16_t*>(primary_sf_.raw_ptr(*e));
      embed_kind_ = EmbedKind::MmapBF16;
      return true;
    }
    const std::string p = opts_.weights_f32_dir + "/" + name + ".f32";
    if (std::filesystem::exists(p)) {
      if (!embed_f32_mmap_.open(p, err)) return false;
      if (embed_f32_mmap_.size() != static_cast<size_t>(cfg_.vocab_size) * 3072u * sizeof(float)) {
        err = "dory2-cpu: embed_tokens.weight.f32 unexpected byte size";
        return false;
      }
      embed_f32_ptr_ = reinterpret_cast<const float*>(embed_f32_mmap_.data());
      embed_kind_ = EmbedKind::MmapF32;
      return true;
    }
    if (fallback_sf_.open() && fallback_sf_.has(name)) {
      const auto* e = fallback_sf_.find(name);
      embed_bf16_ptr_ = reinterpret_cast<const uint16_t*>(fallback_sf_.raw_ptr(*e));
      embed_kind_ = EmbedKind::MmapBF16;
      return true;
    }
    err = "dory2-cpu: missing embed_tokens.weight";
    return false;
  }

  [[nodiscard]] bool gather_embedding_checked(int32_t tok, float* dst_3072, std::string& err) const {
    if (tok < 0 || tok >= cfg_.vocab_size) {
      err = "dory2-cpu: token id out of range: " + std::to_string(tok);
      return false;
    }
    if (source_mode_ == SourceMode::CustomLoader) {
      return custom_embed_fn_(tok, dst_3072, err);
    }
    const size_t row = static_cast<size_t>(tok);
    if (embed_kind_ == EmbedKind::MmapBF16) {
      const uint16_t* src = embed_bf16_ptr_ + row * 3072u;
      for (size_t i = 0; i < 3072u; ++i) dst_3072[i] = bf16_bits_to_f32(src[i]);
    } else if (embed_kind_ == EmbedKind::MmapF32) {
      std::memcpy(dst_3072, embed_f32_ptr_ + row * 3072u, 3072u * sizeof(float));
    } else {
      err = "dory2-cpu: embeddings not bound";
      return false;
    }
    return true;
  }

  [[nodiscard]] std::vector<float> compute_full_logits(std::span<const float> hidden) const {
    return gemv_exact(lm_head_w_, hidden, cfg_.vocab_size, 3072);
  }

  [[nodiscard]] std::vector<float> compute_option_logits(
      std::span<const float> hidden,
      std::span<const int32_t> option_token_ids) const {
    std::vector<float> out(option_token_ids.size(), -1e30f);
    for (size_t k = 0; k < option_token_ids.size(); ++k) {
      const int32_t tok = option_token_ids[k];
      if (tok < 0 || tok >= cfg_.vocab_size) continue;
      const float* row = lm_head_w_.data() + static_cast<size_t>(tok) * 3072u;
      float acc = 0.0f;
      for (size_t i = 0; i < 3072u; ++i) acc += row[i] * hidden[i];
      out[k] = acc;
    }
    return out;
  }

  EngineOptions opts_{};
  Config cfg_{};
  SourceMode source_mode_ = SourceMode::Safetensors;
  EmbedKind embed_kind_ = EmbedKind::None;
  bool loaded_ = false;

  MmapSafetensorsDir primary_sf_;
  MmapSafetensorsDir fallback_sf_;
  MmapRegion embed_f32_mmap_;
  const uint16_t* embed_bf16_ptr_ = nullptr;
  const float* embed_f32_ptr_ = nullptr;

  StockTensorLoader custom_loader_;
  std::function<bool(int32_t, float*, std::string&)> custom_embed_fn_;
  std::map<std::string, ShardTensor> tensor_cache_;
  std::vector<PreboundLayer> layers_;
  std::vector<float> lm_head_w_;
  std::vector<std::vector<float>> cond_vecs_;
  std::vector<std::vector<float>> seam_entry_gamma_;
  std::vector<std::vector<float>> seam_entry_beta_;
  std::vector<std::vector<float>> seam_input_mix_;
  std::vector<std::vector<float>> seam_exit_gate_;
  std::span<const float> entry_norm_w_;
  std::span<const float> state_update_proj_w_;
  std::span<const float> state_update_proj_b_;
  std::span<const float> base_alpha_raw_;
  std::span<const float> norm_f_w_;
  std::unique_ptr<CpuGemvPool> pool_;
  std::vector<CpuSlotState> slots_;
  mutable std::mutex snapshots_mu_;
  std::unordered_map<std::string, SlotSnapshot> snapshots_;
  Dory2BiweaveMultimodal biweave_mm_{};
};

// Shared Host FP32 Oracle Parity Verifier composed by AQL, CUDA, and ZE engines.
[[nodiscard]] inline bool compare_gpu_logits_against_host_fp32_oracle(
    const Config& cfg,
    StockTensorLoader host_loader,
    std::function<bool(int32_t, float*, std::string&)> embed_fn,
    std::span<const int32_t> tokens,
    std::span<const Dory2MediaSpan> media_spans,
    int32_t loops,
    const std::vector<std::vector<float>>& gpu_logits,
    std::vector<ParityPositionStats>& out_stats,
    std::string& err) {
  out_stats.clear();
  if (gpu_logits.size() != tokens.size()) {
    err = "parity-check: gpu_logits count mismatch vs tokens";
    return false;
  }
  EngineOptions cpu_opts{};
  cpu_opts.num_slots = 1;
  cpu_opts.max_ctx = std::max<int32_t>(4096, static_cast<int32_t>(tokens.size()) + 16);
  cpu_opts.default_loops = loops;
  Dory2CpuEngine oracle;
  if (!oracle.load_with_loader(cfg, std::move(host_loader), std::move(embed_fn), cpu_opts, err)) {
    return false;
  }
  std::vector<std::vector<float>> cpu_all_logits;
  if (!oracle.forward_sequence_with_telemetry(
          0, tokens, media_spans, loops, {}, false, nullptr, nullptr, err, &cpu_all_logits)) {
    return false;
  }

  auto top5 = [](const std::vector<float>& v) {
    const size_t k = std::min<size_t>(5u, v.size());
    std::vector<int32_t> idx(v.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + static_cast<ptrdiff_t>(k), idx.end(),
                      [&](int32_t a, int32_t b) { return v[a] > v[b]; });
    idx.resize(k);
    return idx;
  };

  out_stats.reserve(tokens.size());
  for (size_t pos = 0; pos < tokens.size(); ++pos) {
    const auto& gl = gpu_logits[pos];
    const auto& cl = cpu_all_logits[pos];
    double max_abs = 0.0;
    double sq = 0.0;
    for (size_t i = 0; i < cl.size(); ++i) {
      const double d = std::abs(static_cast<double>(gl[i]) - static_cast<double>(cl[i]));
      max_abs = std::max(max_abs, d);
      sq += d * d;
    }
    const auto g5 = top5(gl);
    const auto c5 = top5(cl);
    ParityPositionStats st{};
    st.pos = static_cast<int32_t>(pos);
    st.token_id = tokens[pos];
    st.max_abs = max_abs;
    st.rmse = std::sqrt(sq / static_cast<double>(std::max<size_t>(1u, cl.size())));
    st.gpu_top1 = g5.empty() ? 0 : g5[0];
    st.cpu_top1 = c5.empty() ? 0 : c5[0];
    st.top1_match = (st.gpu_top1 == st.cpu_top1);
    st.top5_match = (g5 == c5);
    out_stats.push_back(st);
  }
  return true;
}

}  // namespace kps::keel::dory2
