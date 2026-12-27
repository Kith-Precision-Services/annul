// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Gemma-4 Dual Loader (Safetensors + GGUF v3) & Tokenizer.
//
// Features:
//   - POSIX mmap(PROT_READ) Safetensors parser (64-bit offsets, zero copies)
//   - GGUF v3 loader via kps::keel::GgufDocument with explicit gemma4.* metadata validation
//   - Canonical tensor lookup bridging HF Safetensors and GGUF tensor names
//   - ClippableLinear scalar bound extraction (fail-closed when use_clipped_linears=true)
//   - Host-mmap row gather for embed_tokens and embed_tokens_per_layer
//   - Fast on-the-fly BF16/F32 -> Q8_0 row quantization for < 4.50 GB GPU residency
//   - Clean-room JSON parser + streaming Gemma-4 tokenizer.json -> TokenizerTable loader
//   - Clean-room SHA-256 helper

#pragma once

#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/gemma4_arch.hpp"
#include "kps/keel/muse_fitq2_kernels.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/keel/vellum_gguf_loader.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace kps::keel::gemma4 {

// ---------------------------------------------------------------------------
// 1. Clean-Room SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------

class Sha256 {
 public:
  Sha256() { reset(); }

  void reset() noexcept {
    state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    bit_len_ = 0u;
    buf_len_ = 0u;
  }

  void update(const void* data, size_t len) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
      buf_[buf_len_++] = bytes[i];
      if (buf_len_ == 64u) {
        transform(buf_.data());
        bit_len_ += 512u;
        buf_len_ = 0u;
      }
    }
  }

  void update(std::string_view sv) noexcept { update(sv.data(), sv.size()); }

  std::array<uint8_t, 32> finish() noexcept {
    size_t i = buf_len_;
    if (buf_len_ < 56u) {
      buf_[i++] = 0x80u;
      while (i < 56u) buf_[i++] = 0x00u;
    } else {
      buf_[i++] = 0x80u;
      while (i < 64u) buf_[i++] = 0x00u;
      transform(buf_.data());
      std::memset(buf_.data(), 0, 56u);
    }
    bit_len_ += static_cast<uint64_t>(buf_len_) * 8u;
    for (int k = 0; k < 8; ++k) {
      buf_[63u - static_cast<size_t>(k)] =
          static_cast<uint8_t>((bit_len_ >> (8u * static_cast<uint64_t>(k))) & 0xffu);
    }
    transform(buf_.data());

    std::array<uint8_t, 32> hash{};
    for (int k = 0; k < 8; ++k) {
      const uint32_t w = state_[static_cast<size_t>(k)];
      hash[static_cast<size_t>(k) * 4u + 0u] = static_cast<uint8_t>((w >> 24u) & 0xffu);
      hash[static_cast<size_t>(k) * 4u + 1u] = static_cast<uint8_t>((w >> 16u) & 0xffu);
      hash[static_cast<size_t>(k) * 4u + 2u] = static_cast<uint8_t>((w >> 8u) & 0xffu);
      hash[static_cast<size_t>(k) * 4u + 3u] = static_cast<uint8_t>(w & 0xffu);
    }
    return hash;
  }

  std::string finish_hex() {
    const auto digest = finish();
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (size_t i = 0; i < 32u; ++i) {
      out[2u * i] = kHex[(digest[i] >> 4u) & 0x0fu];
      out[2u * i + 1u] = kHex[digest[i] & 0x0fu];
    }
    return out;
  }

 private:
  static constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
  }

  void transform(const uint8_t block[64]) noexcept {
    static constexpr uint32_t kRoundK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
        0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
        0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
        0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
        0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24u) |
             (static_cast<uint32_t>(block[i * 4 + 1]) << 16u) |
             (static_cast<uint32_t>(block[i * 4 + 2]) << 8u) |
             static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
      const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t temp1 = h + S1 + ch + kRoundK[i] + w[i];
      const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t temp2 = S0 + maj;
      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
  }

  std::array<uint32_t, 8> state_{};
  uint64_t bit_len_ = 0u;
  std::array<uint8_t, 64> buf_{};
  size_t buf_len_ = 0u;
};

[[nodiscard]] inline std::string sha256_hex(const void* data, size_t len) {
  Sha256 hasher;
  hasher.update(data, len);
  return hasher.finish_hex();
}

// ---------------------------------------------------------------------------
// 2. Clean-Room Minimal JSON Parser
// ---------------------------------------------------------------------------

struct JsonValue {
  using Object = std::unordered_map<std::string, JsonValue>;
  using Array = std::vector<JsonValue>;
  std::variant<std::nullptr_t, bool, double, std::string, Array, Object> v{nullptr};
  std::vector<std::string> key_order;

  [[nodiscard]] bool is_null() const noexcept { return std::holds_alternative<std::nullptr_t>(v); }
  [[nodiscard]] const bool* as_bool() const noexcept { return std::get_if<bool>(&v); }
  [[nodiscard]] const double* as_number() const noexcept { return std::get_if<double>(&v); }
  [[nodiscard]] const std::string* as_string() const noexcept { return std::get_if<std::string>(&v); }
  [[nodiscard]] const Array* as_array() const noexcept { return std::get_if<Array>(&v); }
  [[nodiscard]] const Object* as_object() const noexcept { return std::get_if<Object>(&v); }
  [[nodiscard]] const std::vector<std::string>& ordered_keys() const noexcept { return key_order; }

  [[nodiscard]] const JsonValue* get(std::string_view key) const noexcept {
    const auto* obj = as_object();
    if (!obj) return nullptr;
    auto it = obj->find(std::string(key));
    return (it == obj->end()) ? nullptr : &it->second;
  }
  [[nodiscard]] std::optional<int64_t> get_i64(std::string_view key) const noexcept {
    const auto* p = get(key);
    if (!p) return std::nullopt;
    if (const auto* d = p->as_number()) return static_cast<int64_t>(std::llround(*d));
    return std::nullopt;
  }
  [[nodiscard]] std::optional<double> get_f64(std::string_view key) const noexcept {
    const auto* p = get(key);
    if (!p) return std::nullopt;
    if (const auto* d = p->as_number()) return *d;
    return std::nullopt;
  }
  [[nodiscard]] std::optional<bool> get_bool(std::string_view key) const noexcept {
    const auto* p = get(key);
    if (!p) return std::nullopt;
    if (const auto* b = p->as_bool()) return *b;
    return std::nullopt;
  }
  [[nodiscard]] std::optional<std::string_view> get_str(std::string_view key) const noexcept {
    const auto* p = get(key);
    if (!p) return std::nullopt;
    if (const auto* s = p->as_string()) return std::string_view(*s);
    return std::nullopt;
  }
};

namespace detail {

class JsonCursor {
 public:
  explicit JsonCursor(std::string_view src) noexcept : src_(src) {}

  void skip_ws() noexcept {
    while (pos_ < src_.size()) {
      const char c = src_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  [[nodiscard]] bool eof() const noexcept { return pos_ >= src_.size(); }
  [[nodiscard]] char peek() const noexcept { return eof() ? '\0' : src_[pos_]; }
  [[nodiscard]] char next() noexcept { return eof() ? '\0' : src_[pos_++]; }
  [[nodiscard]] size_t pos() const noexcept { return pos_; }

  bool consume(char ch) noexcept {
    skip_ws();
    if (peek() == ch) {
      ++pos_;
      return true;
    }
    return false;
  }

  static void append_utf8(uint32_t cp, std::string& out) {
    if (cp <= 0x7fu) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7ffu) {
      out.push_back(static_cast<char>(0xc0u | (cp >> 6u)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
    } else if (cp <= 0xffffu) {
      out.push_back(static_cast<char>(0xe0u | (cp >> 12u)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
    } else {
      out.push_back(static_cast<char>(0xf0u | (cp >> 18u)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
    }
  }

  bool parse_hex4(uint32_t& out) noexcept {
    if (pos_ + 4u > src_.size()) return false;
    uint32_t v = 0u;
    for (int i = 0; i < 4; ++i) {
      const char c = src_[pos_++];
      v <<= 4u;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
      else return false;
    }
    out = v;
    return true;
  }

  bool parse_string(std::string& out, std::string& err) {
    skip_ws();
    if (next() != '"') {
      err = "JSON: expected '\"'";
      return false;
    }
    out.clear();
    while (!eof()) {
      const char c = next();
      if (c == '"') return true;
      if (c == '\\') {
        if (eof()) {
          err = "JSON: unterminated escape";
          return false;
        }
        const char e = next();
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            uint32_t cp = 0u;
            if (!parse_hex4(cp)) {
              err = "JSON: invalid \\uXXXX escape";
              return false;
            }
            if (cp >= 0xd800u && cp <= 0xdbffu && pos_ + 2u <= src_.size() &&
                src_[pos_] == '\\' && src_[pos_ + 1u] == 'u') {
              pos_ += 2u;
              uint32_t lo = 0u;
              if (!parse_hex4(lo)) {
                err = "JSON: invalid surrogate pair";
                return false;
              }
              if (lo >= 0xdc00u && lo <= 0xdfffu) {
                cp = 0x10000u + (((cp - 0xd800u) << 10u) | (lo - 0xdc00u));
              }
            }
            append_utf8(cp, out);
            break;
          }
          default:
            err = "JSON: unsupported escape sequence";
            return false;
        }
      } else {
        out.push_back(c);
      }
    }
    err = "JSON: unterminated string";
    return false;
  }

  bool parse_number(double& out, std::string& err) {
    skip_ws();
    const size_t start = pos_;
    if (peek() == '-') ++pos_;
    while (!eof() && std::isdigit(static_cast<unsigned char>(peek()))) ++pos_;
    if (peek() == '.') {
      ++pos_;
      while (!eof() && std::isdigit(static_cast<unsigned char>(peek()))) ++pos_;
    }
    if (peek() == 'e' || peek() == 'E') {
      ++pos_;
      if (peek() == '+' || peek() == '-') ++pos_;
      while (!eof() && std::isdigit(static_cast<unsigned char>(peek()))) ++pos_;
    }
    if (pos_ == start) {
      err = "JSON: invalid number";
      return false;
    }
    std::string tmp(src_.substr(start, pos_ - start));
    char* endp = nullptr;
    out = std::strtod(tmp.c_str(), &endp);
    if (endp == tmp.c_str()) {
      err = "JSON: failed to parse number";
      return false;
    }
    return true;
  }

  bool parse_value(JsonValue& out, std::string& err, int depth = 0) {
    if (depth > 128) {
      err = "JSON: nesting depth exceeded";
      return false;
    }
    skip_ws();
    const char c = peek();
    if (c == '"') {
      std::string s;
      if (!parse_string(s, err)) return false;
      out.v = std::move(s);
      return true;
    }
    if (c == '{') {
      ++pos_;
      JsonValue::Object obj;
      std::vector<std::string> order;
      if (consume('}')) {
        out.v = std::move(obj);
        out.key_order.clear();
        return true;
      }
      while (true) {
        std::string key;
        if (!parse_string(key, err)) return false;
        if (!consume(':')) {
          err = "JSON: expected ':'";
          return false;
        }
        JsonValue val;
        if (!parse_value(val, err, depth + 1)) return false;
        auto it = obj.find(key);
        if (it == obj.end()) {
          order.push_back(key);
          obj.emplace(std::move(key), std::move(val));
        } else {
          it->second = std::move(val);
        }
        if (consume('}')) break;
        if (!consume(',')) {
          err = "JSON: expected ',' or '}' in object";
          return false;
        }
      }
      out.v = std::move(obj);
      out.key_order = std::move(order);
      return true;
    }
    if (c == '[') {
      ++pos_;
      JsonValue::Array arr;
      if (consume(']')) {
        out.v = std::move(arr);
        return true;
      }
      while (true) {
        JsonValue val;
        if (!parse_value(val, err, depth + 1)) return false;
        arr.push_back(std::move(val));
        if (consume(']')) break;
        if (!consume(',')) {
          err = "JSON: expected ',' or ']' in array";
          return false;
        }
      }
      out.v = std::move(arr);
      return true;
    }
    if (c == 't' && src_.substr(pos_, 4u) == "true") {
      pos_ += 4u;
      out.v = true;
      return true;
    }
    if (c == 'f' && src_.substr(pos_, 5u) == "false") {
      pos_ += 5u;
      out.v = false;
      return true;
    }
    if (c == 'n' && src_.substr(pos_, 4u) == "null") {
      pos_ += 4u;
      out.v = nullptr;
      return true;
    }
    double num = 0.0;
    if (!parse_number(num, err)) return false;
    out.v = num;
    return true;
  }

  bool skip_value(std::string& err, int depth = 0) {
    if (depth > 128) {
      err = "JSON: nesting depth exceeded";
      return false;
    }
    skip_ws();
    const char c = peek();
    if (c == '"') {
      std::string dummy;
      return parse_string(dummy, err);
    }
    if (c == '{') {
      ++pos_;
      if (consume('}')) return true;
      std::string dummy;
      while (true) {
        if (!parse_string(dummy, err)) return false;
        if (!consume(':')) {
          err = "JSON: expected ':'";
          return false;
        }
        if (!skip_value(err, depth + 1)) return false;
        if (consume('}')) return true;
        if (!consume(',')) {
          err = "JSON: expected ',' or '}'";
          return false;
        }
      }
    }
    if (c == '[') {
      ++pos_;
      if (consume(']')) return true;
      while (true) {
        if (!skip_value(err, depth + 1)) return false;
        if (consume(']')) return true;
        if (!consume(',')) {
          err = "JSON: expected ',' or ']'";
          return false;
        }
      }
    }
    if (c == 't' && src_.substr(pos_, 4u) == "true") {
      pos_ += 4u;
      return true;
    }
    if (c == 'f' && src_.substr(pos_, 5u) == "false") {
      pos_ += 5u;
      return true;
    }
    if (c == 'n' && src_.substr(pos_, 4u) == "null") {
      pos_ += 4u;
      return true;
    }
    double dummy = 0.0;
    return parse_number(dummy, err);
  }

 private:
  std::string_view src_;
  size_t pos_ = 0u;
};

}  // namespace detail

[[nodiscard]] inline bool parse_json(std::string_view text, JsonValue& out, std::string& err) {
  detail::JsonCursor cur(text);
  if (!cur.parse_value(out, err)) return false;
  cur.skip_ws();
  if (!cur.eof()) {
    err = "JSON: trailing characters";
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// 3. POSIX Read-Only Mmap Owner (64-bit clean for >4 GB Safetensors)
// ---------------------------------------------------------------------------

class Gemma4MappedFile {
 public:
  Gemma4MappedFile() = default;
  ~Gemma4MappedFile() { reset(); }

  Gemma4MappedFile(const Gemma4MappedFile&) = delete;
  Gemma4MappedFile& operator=(const Gemma4MappedFile&) = delete;

  Gemma4MappedFile(Gemma4MappedFile&& other) noexcept
      : base_(std::exchange(other.base_, nullptr)),
        size_(std::exchange(other.size_, 0u)),
        path_(std::move(other.path_)) {}

  Gemma4MappedFile& operator=(Gemma4MappedFile&& other) noexcept {
    if (this != &other) {
      reset();
      base_ = std::exchange(other.base_, nullptr);
      size_ = std::exchange(other.size_, 0u);
      path_ = std::move(other.path_);
    }
    return *this;
  }

  void reset() noexcept {
    if (base_ != nullptr && size_ > 0u) {
      ::munmap(const_cast<uint8_t*>(base_), size_);
    }
    base_ = nullptr;
    size_ = 0u;
  }

  bool open(const std::string& path, std::string& err) {
    reset();
    if (path.empty()) {
      err = "Gemma4MappedFile: empty path";
      return false;
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      err = "cannot open '" + path + "': " + std::strerror(errno);
      return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
      const int e = errno;
      ::close(fd);
      err = "fstat failed on '" + path + "': " + std::strerror(e);
      return false;
    }
    if (!S_ISREG(st.st_mode) || st.st_size <= 0) {
      ::close(fd);
      err = "not a non-empty regular file: " + path;
      return false;
    }
    const auto fsz = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    const int e = errno;
    ::close(fd);
    if (ptr == MAP_FAILED) {
      err = "mmap failed on '" + path + "': " + std::strerror(e);
      return false;
    }
    base_ = static_cast<const uint8_t*>(ptr);
    size_ = fsz;
    path_ = path;
    return true;
  }

  [[nodiscard]] const uint8_t* data() const noexcept { return base_; }
  [[nodiscard]] size_t size() const noexcept { return size_; }
  [[nodiscard]] const std::string& path() const noexcept { return path_; }
  [[nodiscard]] bool valid() const noexcept { return base_ != nullptr && size_ > 0u; }

 private:
  const uint8_t* base_ = nullptr;
  size_t size_ = 0u;
  std::string path_;
};

// ---------------------------------------------------------------------------
// 4. Unified Tensor View & Conversions
// ---------------------------------------------------------------------------

enum class Gemma4TensorDtype : uint8_t {
  F32 = 0,
  F16 = 1,
  BF16 = 2,
  Q8_0 = 3,
  I8 = 4,
  U8 = 5,
  I32 = 6,
};

[[nodiscard]] inline std::optional<Gemma4TensorDtype> parse_safetensors_dtype(
    std::string_view dt) noexcept {
  if (dt == "F32") return Gemma4TensorDtype::F32;
  if (dt == "F16") return Gemma4TensorDtype::F16;
  if (dt == "BF16") return Gemma4TensorDtype::BF16;
  if (dt == "I8") return Gemma4TensorDtype::I8;
  if (dt == "U8") return Gemma4TensorDtype::U8;
  if (dt == "I32") return Gemma4TensorDtype::I32;
  return std::nullopt;
}

[[nodiscard]] inline std::optional<Gemma4TensorDtype> vellum_fmt_to_gemma4_dtype(
    VellumQuantFormat fmt) noexcept {
  switch (fmt) {
    case VellumQuantFormat::F32: return Gemma4TensorDtype::F32;
    case VellumQuantFormat::F16: return Gemma4TensorDtype::F16;
    case VellumQuantFormat::BF16: return Gemma4TensorDtype::BF16;
    case VellumQuantFormat::Q8_0: return Gemma4TensorDtype::Q8_0;
    default: return std::nullopt;
  }
}

struct Gemma4Fitq2Linear {
  muse_fitq2::Fitq2TensorHeader format{};
  muse_fitq2::Fitq2BlobLayout layout{};
  // Names the signs that rotate the input: equal for matrices that can share one rotated input,
  // 0 when the input is not rotated.
  uint64_t rotation = 0u;
};
struct Gemma4TensorView {
  std::string name;
  Gemma4TensorDtype dtype = Gemma4TensorDtype::BF16;
  std::vector<uint64_t> shape;  // row-major [out, in] for 2D, {} or {1} for scalar
  const uint8_t* data = nullptr;
  size_t n_bytes = 0u;

  [[nodiscard]] bool valid() const noexcept { return data != nullptr; }

  // Safetensors stores the existing FTQ2 payload as a one-dimensional byte tensor.
  [[nodiscard]] bool has_fitq2_storage() const noexcept {
    return (dtype == Gemma4TensorDtype::U8 || dtype == Gemma4TensorDtype::I8) &&
           shape.size() == 1u && valid() && n_bytes >= 4u && std::memcmp(data, "FTQ2", 4u) == 0;
  }

  [[nodiscard]] bool read_fitq2_linear(Gemma4Fitq2Linear& out, std::string& err) const {
    if (!has_fitq2_storage() || shape.front() != n_bytes || n_bytes < sizeof(out.format)) {
      err = "expected a complete FTQ2 byte tensor on " + name;
      return false;
    }
    std::memcpy(&out.format, data, sizeof(out.format));
    // Bound dimensions before the shared FTQ2 layout arithmetic; one dense matrix only.
    if (out.format.rows > 32768u || out.format.cols > 32768u ||
        (out.format.flags & ~muse_fitq2::kFitq2FlagHasSuhHad128) != 0u ||
        out.format.reserved != 0u || !std::isfinite(out.format.centre_f32) ||
        !std::isfinite(out.format.unit_f32) || out.format.unit_f32 <= 0.0f ||
        (out.format.code_id == 3u && out.format.centre_f32 != muse_fitq2::kSplitT3P5Centre) ||
        !muse_fitq2::parse_fitq2_header(data, n_bytes, out.format, out.layout) ||
        out.layout.total_bytes != n_bytes) {
      err = "invalid FTQ2 header, dimensions, or extent on " + name;
      return false;
    }
    out.rotation = 0u;
    if ((out.format.flags & muse_fitq2::kFitq2FlagHasSuhHad128) != 0u) {
      uint64_t h = 14695981039346656037ull;
      for (size_t i = 0u; i < out.layout.suh_bytes; ++i) h = (h ^ data[out.layout.suh_off + i]) * 1099511628211ull;
      out.rotation = h | 1u;
    }
    return true;
  }

  [[nodiscard]] uint64_t num_elements() const noexcept {
    uint64_t prod = 1u;
    for (uint64_t d : shape) prod *= d;
    return prod;
  }

  [[nodiscard]] size_t row_bytes(uint64_t cols) const noexcept {
    switch (dtype) {
      case Gemma4TensorDtype::F32:
      case Gemma4TensorDtype::I32:
        return static_cast<size_t>(cols) * 4u;
      case Gemma4TensorDtype::F16:
      case Gemma4TensorDtype::BF16:
        return static_cast<size_t>(cols) * 2u;
      case Gemma4TensorDtype::I8:
      case Gemma4TensorDtype::U8:
        return static_cast<size_t>(cols);
      case Gemma4TensorDtype::Q8_0:
        return quant_row_bytes(VellumQuantFormat::Q8_0, static_cast<size_t>(cols));
    }
    return 0u;
  }

  [[nodiscard]] bool read_f32(std::vector<float>& out, std::string& err) const {
    if (!valid()) {
      err = "Gemma4TensorView::read_f32 on invalid tensor " + name;
      return false;
    }
    const uint64_t n = num_elements();
    out.resize(static_cast<size_t>(n));
    switch (dtype) {
      case Gemma4TensorDtype::F32: {
        if (n_bytes != static_cast<size_t>(n) * 4u) {
          err = "F32 byte size mismatch on " + name;
          return false;
        }
        std::memcpy(out.data(), data, n_bytes);
        return true;
      }
      case Gemma4TensorDtype::F16: {
        if (n_bytes != static_cast<size_t>(n) * 2u) {
          err = "F16 byte size mismatch on " + name;
          return false;
        }
        for (size_t i = 0; i < static_cast<size_t>(n); ++i) {
          out[i] = quant::f16_to_f32(quant::load_le16(data + i * 2u));
        }
        return true;
      }
      case Gemma4TensorDtype::BF16: {
        if (n_bytes != static_cast<size_t>(n) * 2u) {
          err = "BF16 byte size mismatch on " + name;
          return false;
        }
        for (size_t i = 0; i < static_cast<size_t>(n); ++i) {
          out[i] = quant::bf16_to_f32(quant::load_le16(data + i * 2u));
        }
        return true;
      }
      case Gemma4TensorDtype::Q8_0: {
        const uint64_t cols = shape.empty() ? n : shape.back();
        if ((cols % quant::kQ8_0BlockElems) != 0u) {
          err = "Q8_0 tensor trailing dim not multiple of 32 on " + name;
          return false;
        }
        const uint64_t rows = n / cols;
        const size_t rb = quant_row_bytes(VellumQuantFormat::Q8_0, static_cast<size_t>(cols));
        if (n_bytes != static_cast<size_t>(rows) * rb) {
          err = "Q8_0 byte size mismatch on " + name;
          return false;
        }
        for (uint64_t r = 0; r < rows; ++r) {
          const uint8_t* src = data + static_cast<size_t>(r) * rb;
          float* dst = out.data() + static_cast<size_t>(r * cols);
          const size_t nb = static_cast<size_t>(cols) / quant::kQ8_0BlockElems;
          for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src + b * quant::kQ8_0BlockBytes;
            const float sc = quant::f16_to_f32(quant::load_le16(blk));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            for (size_t k = 0; k < quant::kQ8_0BlockElems; ++k) {
              dst[b * quant::kQ8_0BlockElems + k] = sc * static_cast<float>(qs[k]);
            }
          }
        }
        return true;
      }
      default:
        err = "unsupported dtype for read_f32 on " + name;
        return false;
    }
  }

  [[nodiscard]] bool read_i32(std::vector<int32_t>& out, std::string& err) const {
    if (!valid()) {
      err = "Gemma4TensorView::read_i32 on invalid tensor " + name;
      return false;
    }
    if (dtype != Gemma4TensorDtype::I32) {
      err = "expected I32 dtype on " + name;
      return false;
    }
    const uint64_t n = num_elements();
    if (n_bytes != static_cast<size_t>(n) * 4u) {
      err = "I32 byte size mismatch on " + name;
      return false;
    }
    out.resize(static_cast<size_t>(n));
    if (n_bytes > 0u) {
      std::memcpy(out.data(), data, n_bytes);
    }
    return true;
  }

  [[nodiscard]] bool read_bf16(std::vector<uint16_t>& out, std::string& err) const {
    if (!valid()) {
      err = "Gemma4TensorView::read_bf16 on invalid tensor " + name;
      return false;
    }
    const uint64_t n = num_elements();
    out.resize(static_cast<size_t>(n));
    if (dtype == Gemma4TensorDtype::BF16) {
      if (n_bytes != static_cast<size_t>(n) * 2u) {
        err = "BF16 byte size mismatch on " + name;
        return false;
      }
      std::memcpy(out.data(), data, n_bytes);
      return true;
    }
    std::vector<float> tmp;
    if (!read_f32(tmp, err)) return false;
    for (size_t i = 0; i < tmp.size(); ++i) {
      out[i] = quant::f32_to_bf16(tmp[i]);
    }
    return true;
  }

  [[nodiscard]] bool read_scalar_f32(float& out, std::string& err) const {
    if (num_elements() != 1u) {
      err = "expected scalar tensor (1 element) for " + name;
      return false;
    }
    std::vector<float> tmp;
    if (!read_f32(tmp, err)) return false;
    out = tmp[0];
    return true;
  }

  [[nodiscard]] bool gather_rows_f32(
      const uint32_t* row_ids,
      size_t n_rows,
      size_t expected_cols,
      float scale,
      float* dst,
      std::string& err) const {
    if (!valid() || shape.size() != 2u || shape[1] != expected_cols) {
      err = "gather_rows_f32 shape mismatch on " + name;
      return false;
    }
    const uint64_t total_rows = shape[0];
    const size_t rb = row_bytes(expected_cols);
    if (rb == 0u) {
      err = "gather_rows_f32 unsupported dtype on " + name;
      return false;
    }
    for (size_t r = 0; r < n_rows; ++r) {
      const uint32_t idx = row_ids[r];
      if (idx >= total_rows) {
        err = "gather_rows_f32 row index out of range on " + name;
        return false;
      }
      const uint8_t* src = data + static_cast<size_t>(idx) * rb;
      float* out_row = dst + r * expected_cols;
      switch (dtype) {
        case Gemma4TensorDtype::BF16:
          for (size_t c = 0; c < expected_cols; ++c) {
            out_row[c] = quant::bf16_to_f32(quant::load_le16(src + c * 2u)) * scale;
          }
          break;
        case Gemma4TensorDtype::F16:
          for (size_t c = 0; c < expected_cols; ++c) {
            out_row[c] = quant::f16_to_f32(quant::load_le16(src + c * 2u)) * scale;
          }
          break;
        case Gemma4TensorDtype::F32:
          for (size_t c = 0; c < expected_cols; ++c) {
            float v = 0.0f;
            std::memcpy(&v, src + c * 4u, 4u);
            out_row[c] = v * scale;
          }
          break;
        case Gemma4TensorDtype::Q8_0: {
          const size_t nb = expected_cols / quant::kQ8_0BlockElems;
          for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src + b * quant::kQ8_0BlockBytes;
            const float sc = quant::f16_to_f32(quant::load_le16(blk)) * scale;
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            for (size_t k = 0; k < quant::kQ8_0BlockElems; ++k) {
              out_row[b * quant::kQ8_0BlockElems + k] = sc * static_cast<float>(qs[k]);
            }
          }
          break;
        }
        default:
          err = "gather_rows_f32 unsupported dtype on " + name;
          return false;
      }
    }
    return true;
  }

  // Gather only the leading `prefix_cols` (`<= shape[1]`) of each row, emitting zeros for any
  // `row_ids[r] == zero_sentinel` (`engram.v3` Matryoshka prefix slice + zero-masked heads).
  [[nodiscard]] bool gather_rows_prefix_f32(
      const uint32_t* row_ids,
      size_t n_rows,
      size_t prefix_cols,
      uint32_t zero_sentinel,
      float scale,
      float* dst,
      std::string& err) const {
    if (!valid() || shape.size() != 2u || prefix_cols == 0u || prefix_cols > shape[1]) {
      err = "gather_rows_prefix_f32 shape mismatch on " + name;
      return false;
    }
    const uint64_t total_rows = shape[0];
    const uint64_t full_cols = shape[1];
    const size_t rb = row_bytes(full_cols);
    if (rb == 0u) {
      err = "gather_rows_prefix_f32 unsupported dtype on " + name;
      return false;
    }
    if (dtype == Gemma4TensorDtype::Q8_0 &&
        (prefix_cols % quant::kQ8_0BlockElems) != 0u) {
      err = "gather_rows_prefix_f32 Q8_0 prefix_cols must be a multiple of 32 on " + name;
      return false;
    }
    for (size_t r = 0u; r < n_rows; ++r) {
      float* out_row = dst + r * prefix_cols;
      const uint32_t idx = row_ids[r];
      if (idx == zero_sentinel) {
        std::fill(out_row, out_row + prefix_cols, 0.0f);
        continue;
      }
      if (idx >= total_rows) {
        err = "gather_rows_prefix_f32 row index out of range on " + name;
        return false;
      }
      const uint8_t* src = data + static_cast<size_t>(idx) * rb;
      switch (dtype) {
        case Gemma4TensorDtype::BF16:
          for (size_t c = 0u; c < prefix_cols; ++c) {
            out_row[c] = quant::bf16_to_f32(quant::load_le16(src + c * 2u)) * scale;
          }
          break;
        case Gemma4TensorDtype::F16:
          for (size_t c = 0u; c < prefix_cols; ++c) {
            out_row[c] = quant::f16_to_f32(quant::load_le16(src + c * 2u)) * scale;
          }
          break;
        case Gemma4TensorDtype::F32:
          for (size_t c = 0u; c < prefix_cols; ++c) {
            float v = 0.0f;
            std::memcpy(&v, src + c * 4u, 4u);
            out_row[c] = v * scale;
          }
          break;
        case Gemma4TensorDtype::Q8_0: {
          const size_t nb = prefix_cols / quant::kQ8_0BlockElems;
          for (size_t b = 0u; b < nb; ++b) {
            const uint8_t* blk = src + b * quant::kQ8_0BlockBytes;
            const float sc = quant::f16_to_f32(quant::load_le16(blk)) * scale;
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            for (size_t k = 0u; k < quant::kQ8_0BlockElems; ++k) {
              out_row[b * quant::kQ8_0BlockElems + k] = sc * static_cast<float>(qs[k]);
            }
          }
          break;
        }
        default:
          err = "gather_rows_prefix_f32 unsupported dtype on " + name;
          return false;
      }
    }
    return true;
  }

  // Quantizes a 2D [rows, cols] matrix to Q8_0 (34 B per 32-element block) for Profile B GPU residency.
  [[nodiscard]] bool quantize_to_q8_0(std::vector<uint8_t>& out_q8, std::string& err) const {
    if (!valid() || shape.size() != 2u) {
      err = "quantize_to_q8_0 requires 2D tensor: " + name;
      return false;
    }
    const uint64_t rows = shape[0];
    const uint64_t cols = shape[1];
    if ((cols % quant::kQ8_0BlockElems) != 0u) {
      err = "quantize_to_q8_0 cols not multiple of 32: " + name;
      return false;
    }
    if (dtype == Gemma4TensorDtype::Q8_0) {
      out_q8.assign(data, data + n_bytes);
      return true;
    }
    const size_t nb_per_row = static_cast<size_t>(cols) / quant::kQ8_0BlockElems;
    const size_t rb_q8 = nb_per_row * quant::kQ8_0BlockBytes;
    const size_t rb_src = row_bytes(cols);
    out_q8.resize(static_cast<size_t>(rows) * rb_q8);

    std::array<float, quant::kQ8_0BlockElems> buf{};
    for (uint64_t r = 0; r < rows; ++r) {
      const uint8_t* srow = data + static_cast<size_t>(r) * rb_src;
      uint8_t* drow = out_q8.data() + static_cast<size_t>(r) * rb_q8;
      for (size_t b = 0; b < nb_per_row; ++b) {
        const size_t off = b * quant::kQ8_0BlockElems;
        float amax = 0.0f;
        if (dtype == Gemma4TensorDtype::BF16) {
          for (size_t k = 0; k < quant::kQ8_0BlockElems; ++k) {
            const float v = quant::bf16_to_f32(quant::load_le16(srow + (off + k) * 2u));
            buf[k] = v;
            amax = std::max(amax, std::fabs(v));
          }
        } else if (dtype == Gemma4TensorDtype::F16) {
          for (size_t k = 0; k < quant::kQ8_0BlockElems; ++k) {
            const float v = quant::f16_to_f32(quant::load_le16(srow + (off + k) * 2u));
            buf[k] = v;
            amax = std::max(amax, std::fabs(v));
          }
        } else if (dtype == Gemma4TensorDtype::F32) {
          for (size_t k = 0; k < quant::kQ8_0BlockElems; ++k) {
            float v = 0.0f;
            std::memcpy(&v, srow + (off + k) * 4u, 4u);
            buf[k] = v;
            amax = std::max(amax, std::fabs(v));
          }
        } else {
          err = "quantize_to_q8_0 unsupported dtype on " + name;
          return false;
        }
        uint8_t* dst_blk = drow + b * quant::kQ8_0BlockBytes;
        if (!(amax > 0.0f)) {
          std::memset(dst_blk, 0, quant::kQ8_0BlockBytes);
        } else {
          const float sc = amax / 127.0f;
          const float inv_sc = 127.0f / amax;
          quant::store_le16(dst_blk, quant::f32_to_f16(sc));
          int8_t* qs = reinterpret_cast<int8_t*>(dst_blk + 2);
          for (size_t k = 0; k < quant::kQ8_0BlockElems; ++k) {
            const long q = std::lrintf(buf[k] * inv_sc);
            qs[k] = static_cast<int8_t>(std::clamp<long>(q, -127, 127));
          }
        }
      }
    }
    return true;
  }
};

// ---------------------------------------------------------------------------
// 5. Streaming HF tokenizer.json Loader -> kps::keel::TokenizerTable
// ---------------------------------------------------------------------------

[[nodiscard]] inline bool load_gemma4_tokenizer_json(
    const std::string& path,
    const Gemma4SpecialTokens& specials,
    TokenizerTable& out,
    std::string& err) {
  Gemma4MappedFile mf;
  if (!mf.open(path, err)) return false;
  const std::string_view src(reinterpret_cast<const char*>(mf.data()), mf.size());

  out = TokenizerTable{};
  out.path = path;
  out.model = "gemma4";
  out.pre = "gemma4";
  out.bos_id = specials.bos_token_id;
  out.eos_id = specials.eos_token_id;
  out.pad_id = specials.pad_token_id;
  out.unk_id = specials.unk_token_id;
  out.bos_known = true;
  out.eos_known = true;
  out.pad_known = true;
  out.unk_known = true;
  out.add_bos = true;
  out.add_bos_known = true;
  out.clean_spaces = true;
  out.clean_spaces_known = true;

  detail::JsonCursor cur(src);
  if (!cur.consume('{')) {
    err = "tokenizer.json: expected root object";
    return false;
  }

  std::vector<std::pair<uint64_t, std::string>> vocab_entries;
  std::vector<std::pair<uint64_t, bool>> added_specials;
  bool got_vocab = false;

  if (!cur.consume('}')) {
    while (true) {
      std::string key;
      if (!cur.parse_string(key, err)) return false;
      if (!cur.consume(':')) {
        err = "tokenizer.json: expected ':'";
        return false;
      }
      if (key == "added_tokens") {
        if (!cur.consume('[')) {
          err = "tokenizer.json: expected added_tokens array";
          return false;
        }
        if (!cur.consume(']')) {
          while (true) {
            JsonValue item;
            if (!cur.parse_value(item, err)) return false;
            if (const auto id = item.get_i64("id")) {
              const bool sp = item.get_bool("special").value_or(false);
              added_specials.emplace_back(static_cast<uint64_t>(*id), sp);
            }
            if (cur.consume(']')) break;
            if (!cur.consume(',')) {
              err = "tokenizer.json: expected ',' in added_tokens";
              return false;
            }
          }
        }
      } else if (key == "model") {
        if (!cur.consume('{')) {
          err = "tokenizer.json: expected model object";
          return false;
        }
        if (!cur.consume('}')) {
          while (true) {
            std::string mkey;
            if (!cur.parse_string(mkey, err)) return false;
            if (!cur.consume(':')) {
              err = "tokenizer.json: expected ':' in model";
              return false;
            }
            if (mkey == "ignore_merges") {
              JsonValue v;
              if (!cur.parse_value(v, err)) return false;
              if (const auto* b = v.as_bool()) {
                out.ignore_merges = *b;
                out.ignore_merges_known = true;
              }
            } else if (mkey == "vocab") {
              if (!cur.consume('{')) {
                err = "tokenizer.json: expected vocab object";
                return false;
              }
              got_vocab = true;
              vocab_entries.reserve(262144u);
              if (!cur.consume('}')) {
                std::string piece;
                double id_num = 0.0;
                while (true) {
                  if (!cur.parse_string(piece, err)) return false;
                  if (!cur.consume(':')) {
                    err = "tokenizer.json: expected ':' in vocab";
                    return false;
                  }
                  if (!cur.parse_number(id_num, err)) return false;
                  vocab_entries.emplace_back(static_cast<uint64_t>(std::llround(id_num)),
                                             std::move(piece));
                  if (cur.consume('}')) break;
                  if (!cur.consume(',')) {
                    err = "tokenizer.json: expected ',' in vocab";
                    return false;
                  }
                }
              }
            } else if (mkey == "merges") {
              if (!cur.consume('[')) {
                err = "tokenizer.json: expected merges array";
                return false;
              }
              out.bpe_ranks.reserve(520000u);
              int rank = 0;
              if (!cur.consume(']')) {
                std::string a, b, pair;
                while (true) {
                  cur.skip_ws();
                  if (cur.peek() == '[') {
                    (void)cur.consume('[');
                    if (!cur.parse_string(a, err)) return false;
                    if (!cur.consume(',')) {
                      err = "tokenizer.json: expected ',' in merge pair";
                      return false;
                    }
                    if (!cur.parse_string(b, err)) return false;
                    if (!cur.consume(']')) {
                      err = "tokenizer.json: expected ']' in merge pair";
                      return false;
                    }
                    pair.clear();
                    pair.reserve(a.size() + 1u + b.size());
                    pair.append(a);
                    pair.push_back(' ');
                    pair.append(b);
                    out.bpe_ranks.emplace(std::move(pair), rank++);
                  } else {
                    if (!cur.parse_string(pair, err)) return false;
                    out.bpe_ranks.emplace(std::move(pair), rank++);
                  }
                  if (cur.consume(']')) break;
                  if (!cur.consume(',')) {
                    err = "tokenizer.json: expected ',' in merges";
                    return false;
                  }
                }
              }
              out.n_merges = static_cast<uint64_t>(out.bpe_ranks.size());
            } else {
              if (!cur.skip_value(err)) return false;
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) {
              err = "tokenizer.json: expected ',' in model";
              return false;
            }
          }
        }
      } else {
        if (!cur.skip_value(err)) return false;
      }
      if (cur.consume('}')) break;
      if (!cur.consume(',')) {
        err = "tokenizer.json: expected ',' at root";
        return false;
      }
    }
  }

  if (!got_vocab || vocab_entries.empty()) {
    err = "tokenizer.json: missing model.vocab";
    return false;
  }

  uint64_t max_id = 0u;
  for (const auto& [id, _] : vocab_entries) {
    max_id = std::max(max_id, id);
  }
  out.vocab = max_id + 1u;
  out.tokens.assign(static_cast<size_t>(out.vocab), std::string());
  out.token_types.assign(static_cast<size_t>(out.vocab),
                         static_cast<uint8_t>(TokenType::Normal));
  for (auto& [id, piece] : vocab_entries) {
    out.tokens[static_cast<size_t>(id)] = std::move(piece);
  }
  for (const auto& [id, is_special] : added_specials) {
    if (id < out.vocab && is_special) {
      out.token_types[static_cast<size_t>(id)] = static_cast<uint8_t>(TokenType::Control);
    }
  }
  if (out.unk_id < out.vocab) {
    out.token_types[static_cast<size_t>(out.unk_id)] = static_cast<uint8_t>(TokenType::Unknown);
  }
  out.loaded = true;
  finalize_tokenizer_table(&out);
  return true;
}

// ---------------------------------------------------------------------------
// 6. Dual-Format Gemma4ModelArchive (Safetensors + GGUF v3)
// ---------------------------------------------------------------------------

class Gemma4ModelArchive {
 public:
  Gemma4ModelArchive() = default;

  bool open(const std::string& path, std::string& err) {
    reset();
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(path);
    if (!fs::exists(p, ec)) {
      err = "Gemma4ModelArchive: path does not exist: " + path;
      return false;
    }

    if (fs::is_directory(p, ec)) {
      return open_directory(p, err);
    }

    // Check GGUF magic bytes first, fallback to Safetensors.
    {
      std::ifstream probe(path, std::ios::binary);
      char magic[4]{};
      if (probe && probe.read(magic, 4) && std::memcmp(magic, "GGUF", 4) == 0) {
        return open_gguf(path, err);
      }
    }
    return open_safetensors_file(p, p.parent_path() / "config.json", err);
  }

  void reset() noexcept {
    st_file_.reset();
    gguf_doc_.reset();
    tensors_.clear();
    tensor_map_.clear();
    tokenizer_ = TokenizerTable{};
    arch_ = Gemma4ArchConfig::default_e2b();
    is_gguf_ = false;
    weights_sha256_hex_.clear();
    source_path_.clear();
  }

  [[nodiscard]] const Gemma4ArchConfig& arch() const noexcept { return arch_; }
  [[nodiscard]] bool is_gguf() const noexcept { return is_gguf_; }
  [[nodiscard]] const std::string& weights_sha256_hex() const noexcept {
    return weights_sha256_hex_;
  }
  [[nodiscard]] const std::string& source_path() const noexcept { return source_path_; }
  [[nodiscard]] const std::vector<Gemma4TensorView>& tensors() const noexcept { return tensors_; }
  [[nodiscard]] bool has_tokenizer() const noexcept { return tokenizer_.loaded; }
  [[nodiscard]] const TokenizerTable& tokenizer() const noexcept { return tokenizer_; }

  [[nodiscard]] const Gemma4TensorView* find_tensor(std::string_view canonical_name) const {
    if (const auto it = tensor_map_.find(std::string(canonical_name)); it != tensor_map_.end()) {
      return &tensors_[it->second];
    }
    const std::string alt = translate_tensor_alias(canonical_name);
    if (!alt.empty()) {
      if (const auto it = tensor_map_.find(alt); it != tensor_map_.end()) {
        return &tensors_[it->second];
      }
    }
    return nullptr;
  }

  [[nodiscard]] const Gemma4TensorView* require_tensor(
      std::string_view canonical_name, std::string& err) const {
    const auto* tv = find_tensor(canonical_name);
    if (!tv) {
      err = "Gemma4ModelArchive: missing required tensor '" + std::string(canonical_name) + "'";
    }
    return tv;
  }

  [[nodiscard]] bool read_tensor_f32(
      std::string_view canonical_name,
      std::vector<float>& out,
      std::string& err) const {
    const auto* tv = require_tensor(canonical_name, err);
    return tv ? tv->read_f32(out, err) : false;
  }

  [[nodiscard]] bool read_clipped_bounds(
      std::string_view linear_prefix,
      bool required,
      Gemma4ClippableBounds& out,
      std::string& err) const {
    out = Gemma4ClippableBounds{};
    auto read_bound = [&](std::string_view suffix, float& dst) -> bool {
      const std::string key = std::string(linear_prefix) + "." + std::string(suffix);
      if (const auto* tv = find_tensor(key)) {
        return tv->read_scalar_f32(dst, err);
      }
      if (required) {
        err = "Gemma4ModelArchive: missing required ClippableLinear bound '" + key + "'";
        return false;
      }
      return true;
    };
    return read_bound("input_min", out.input_min) &&
           read_bound("input_max", out.input_max) &&
           read_bound("output_min", out.output_min) &&
           read_bound("output_max", out.output_max);
  }

  [[nodiscard]] bool tokenize(
      std::string_view text,
      std::vector<uint32_t>& out_ids,
      bool add_bos,
      bool parse_special,
      std::string& err) const {
    if (!tokenizer_.loaded || !tokenizer_.encode_ready) {
      err = "Gemma4ModelArchive: tokenizer is not loaded/ready";
      return false;
    }
    auto ids64 = kps::keel::tokenize(tokenizer_, text, add_bos, parse_special);
    if (ids64.empty() && !text.empty()) {
      err = "Gemma4ModelArchive: tokenization failed for non-empty input";
      return false;
    }
    out_ids.resize(ids64.size());
    for (size_t i = 0; i < ids64.size(); ++i) {
      out_ids[i] = static_cast<uint32_t>(ids64[i]);
    }
    return true;
  }

 private:
  static std::string translate_tensor_alias(std::string_view name) {
    // Map HF Safetensors canonical names <-> GGUF names.
    if (name == "model.language_model.embed_tokens.weight") return "token_embd.weight";
    if (name == "token_embd.weight") return "model.language_model.embed_tokens.weight";
    if (name == "model.language_model.embed_tokens_per_layer.weight") {
      return "per_layer_token_embd.weight";
    }
    if (name == "per_layer_token_embd.weight") {
      return "model.language_model.embed_tokens_per_layer.weight";
    }
    if (name == "model.language_model.per_layer_model_projection.weight") {
      return "per_layer_model_proj.weight";
    }
    if (name == "per_layer_model_proj.weight") {
      return "model.language_model.per_layer_model_projection.weight";
    }
    if (name == "model.language_model.per_layer_projection_norm.weight") {
      return "per_layer_proj_norm.weight";
    }
    if (name == "per_layer_proj_norm.weight") {
      return "model.language_model.per_layer_projection_norm.weight";
    }
    if (name == "model.language_model.norm.weight") return "output_norm.weight";
    if (name == "output_norm.weight") return "model.language_model.norm.weight";

    // Language layers: model.language_model.layers.{i}.* <-> blk.{i}.*
    constexpr std::string_view kHfLayerPfx = "model.language_model.layers.";
    if (name.rfind(kHfLayerPfx, 0) == 0) {
      const auto rest = name.substr(kHfLayerPfx.size());
      const size_t dot = rest.find('.');
      if (dot != std::string_view::npos) {
        const auto idx = rest.substr(0, dot);
        const auto sub = rest.substr(dot + 1);
        std::string g = "blk." + std::string(idx) + ".";
        if (sub == "input_layernorm.weight") return g + "attn_norm.weight";
        if (sub == "post_attention_layernorm.weight") return g + "post_attention_norm.weight";
        if (sub == "pre_feedforward_layernorm.weight") return g + "ffn_norm.weight";
        if (sub == "post_feedforward_layernorm.weight") return g + "post_ffw_norm.weight";
        if (sub == "self_attn.q_proj.weight") return g + "attn_q.weight";
        if (sub == "self_attn.k_proj.weight") return g + "attn_k.weight";
        if (sub == "self_attn.v_proj.weight") return g + "attn_v.weight";
        if (sub == "self_attn.o_proj.weight") return g + "attn_output.weight";
        if (sub == "self_attn.q_norm.weight") return g + "attn_q_norm.weight";
        if (sub == "self_attn.k_norm.weight") return g + "attn_k_norm.weight";
        if (sub == "mlp.gate_proj.weight") return g + "ffn_gate.weight";
        if (sub == "mlp.up_proj.weight") return g + "ffn_up.weight";
        if (sub == "mlp.down_proj.weight") return g + "ffn_down.weight";
        return g + std::string(sub);
      }
    }
    constexpr std::string_view kGgufBlkPfx = "blk.";
    if (name.rfind(kGgufBlkPfx, 0) == 0) {
      const auto rest = name.substr(kGgufBlkPfx.size());
      const size_t dot = rest.find('.');
      if (dot != std::string_view::npos) {
        const auto idx = rest.substr(0, dot);
        const auto sub = rest.substr(dot + 1);
        std::string h = std::string(kHfLayerPfx) + std::string(idx) + ".";
        if (sub == "attn_norm.weight") return h + "input_layernorm.weight";
        if (sub == "post_attention_norm.weight") return h + "post_attention_layernorm.weight";
        if (sub == "ffn_norm.weight") return h + "pre_feedforward_layernorm.weight";
        if (sub == "post_ffw_norm.weight") return h + "post_feedforward_layernorm.weight";
        if (sub == "attn_q.weight") return h + "self_attn.q_proj.weight";
        if (sub == "attn_k.weight") return h + "self_attn.k_proj.weight";
        if (sub == "attn_v.weight") return h + "self_attn.v_proj.weight";
        if (sub == "attn_output.weight") return h + "self_attn.o_proj.weight";
        if (sub == "attn_q_norm.weight") return h + "self_attn.q_norm.weight";
        if (sub == "attn_k_norm.weight") return h + "self_attn.k_norm.weight";
        if (sub == "ffn_gate.weight") return h + "mlp.gate_proj.weight";
        if (sub == "ffn_up.weight") return h + "mlp.up_proj.weight";
        if (sub == "ffn_down.weight") return h + "mlp.down_proj.weight";
        return h + std::string(sub);
      }
    }

    // Vision / Audio block aliases: model.vision_tower.encoder.layers.{i}.* <-> vision.blk.{i}.*
    constexpr std::string_view kHfVisLayer = "model.vision_tower.encoder.layers.";
    if (name.rfind(kHfVisLayer, 0) == 0) {
      return "vision.blk." + std::string(name.substr(kHfVisLayer.size()));
    }
    constexpr std::string_view kGgufVisLayer = "vision.blk.";
    if (name.rfind(kGgufVisLayer, 0) == 0) {
      return std::string(kHfVisLayer) + std::string(name.substr(kGgufVisLayer.size()));
    }
    constexpr std::string_view kHfAudLayer = "model.audio_tower.layers.";
    if (name.rfind(kHfAudLayer, 0) == 0) {
      return "audio.blk." + std::string(name.substr(kHfAudLayer.size()));
    }
    constexpr std::string_view kGgufAudLayer = "audio.blk.";
    if (name.rfind(kGgufAudLayer, 0) == 0) {
      return std::string(kHfAudLayer) + std::string(name.substr(kGgufAudLayer.size()));
    }
    return {};
  }

  static bool read_small_text_file(const std::filesystem::path& p, std::string& out, std::string& err) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) {
      err = "cannot open '" + p.string() + "'";
      return false;
    }
    out.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
    return true;
  }

  bool apply_config_json(const std::filesystem::path& cfg_path, std::string& weights_rel, std::string& tok_rel, std::string& err) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(cfg_path, ec)) {
      arch_ = Gemma4ArchConfig::default_e2b();
      return true;
    }
    std::string raw;
    if (!read_small_text_file(cfg_path, raw, err)) return false;
    JsonValue root;
    if (!parse_json(raw, root, err)) {
      err = "config.json parse error: " + err;
      return false;
    }

    arch_ = Gemma4ArchConfig::default_e2b();

    // Support both HF config.json (text_config + vision_config + audio_config)
    // and Nano bundle config.json (gemma4 + weights + tokenizers).
    if (const auto* wobj = root.get("weights")) {
      if (const auto w = wobj->get_str("model")) weights_rel = std::string(*w);
    }
    if (const auto* tobj = root.get("tokenizers")) {
      if (const auto t = tobj->get_str("trunk")) tok_rel = std::string(*t);
    }
    bool has_explicit_kv_prods = false;
    bool has_explicit_head_dims = false;
    if (const auto* tc = root.get("text_config")) {
      if (!parse_text_config(*tc, has_explicit_kv_prods, has_explicit_head_dims, err)) {
        return false;
      }
    } else if (const auto* gc = root.get("gemma4")) {
      if (!parse_text_config(*gc, has_explicit_kv_prods, has_explicit_head_dims, err)) {
        return false;
      }
    }
    if (const auto* vc = root.get("vision_config")) {
      parse_vision_config(*vc);
    }
    if (const auto* ac = root.get("audio_config")) {
      parse_audio_config(*ac);
    }
    if (const auto v = root.get_i64("boi_token_id")) arch_.tokens.boi_token_id = static_cast<uint32_t>(*v);
    if (const auto v = root.get_i64("boa_token_id")) arch_.tokens.boa_token_id = static_cast<uint32_t>(*v);
    if (const auto v = root.get_i64("image_token_id")) arch_.tokens.image_token_id = static_cast<uint32_t>(*v);
    if (const auto v = root.get_i64("audio_token_id")) arch_.tokens.audio_token_id = static_cast<uint32_t>(*v);
    if (const auto v = root.get_i64("eoi_token_id")) arch_.tokens.eoi_token_id = static_cast<uint32_t>(*v);
    if (const auto v = root.get_i64("eoa_token_id")) arch_.tokens.eoa_token_id = static_cast<uint32_t>(*v);
    if (const auto v = root.get_i64("video_token_id")) arch_.tokens.video_token_id = static_cast<uint32_t>(*v);
    if (arch_.engram_version == 0) {
      if (const auto v = root.get_i64("engram_version")) arch_.engram_version = static_cast<int32_t>(*v);
    }
    if (arch_.engram_slice_dim == 0) {
      if (const auto v = root.get_i64("engram_slice_dim")) arch_.engram_slice_dim = static_cast<int32_t>(*v);
    }
    if (arch_.engram_layers.empty()) {
      if (const auto* el_jv = root.get("engram_layers")) {
        if (const auto* arr = el_jv->as_array()) {
          for (const auto& elem : *arr) {
            if (const auto* num = elem.as_number()) {
              arch_.engram_layers.push_back(static_cast<int32_t>(std::llround(*num)));
            }
          }
        }
      }
    }

    if (!has_explicit_kv_prods || !has_explicit_head_dims) {
      const auto saved_kv = arch_.kv_producer_layer;
      const auto saved_hd = arch_.head_dim_per_layer;
      arch_.recompute_kv_producer_and_head_dims();
      if (has_explicit_kv_prods) arch_.kv_producer_layer = saved_kv;
      if (has_explicit_head_dims) arch_.head_dim_per_layer = saved_hd;
    }
    return arch_.validate(err, /*check_upper_loop_damping=*/false);
  }

  bool parse_text_config(
      const JsonValue& tc,
      bool& has_explicit_kv_prods,
      bool& has_explicit_head_dims,
      std::string& err) {
    if (const auto v = tc.get_i64("vocab_size")) arch_.vocab_size = static_cast<uint32_t>(*v);
    if (const auto v = tc.get_i64("vocab_size_per_layer_input")) {
      arch_.vocab_size_per_layer_input = static_cast<uint32_t>(*v);
    }
    if (const auto v = tc.get_i64("hidden_size")) arch_.hidden_size = static_cast<int32_t>(*v);
    if (const auto v = tc.get_i64("num_hidden_layers")) arch_.num_hidden_layers = static_cast<int32_t>(*v);
    if (const auto v = tc.get_i64("num_attention_heads")) arch_.num_attention_heads = static_cast<int32_t>(*v);
    if (const auto v = tc.get_i64("num_key_value_heads")) arch_.num_key_value_heads = static_cast<int32_t>(*v);
    if (const auto v = tc.get_i64("num_global_key_value_heads")) {
      arch_.num_global_key_value_heads = static_cast<int32_t>(*v);
    }
    if (const auto v = tc.get_i64("head_dim")) arch_.head_dim = static_cast<int32_t>(*v);
    if (const auto v = tc.get_i64("global_head_dim")) arch_.global_head_dim = static_cast<int32_t>(*v);
    if (const auto v = tc.get_i64("intermediate_size")) arch_.intermediate_size = static_cast<int32_t>(*v);
    if (const auto v = tc.get_i64("hidden_size_per_layer_input")) arch_.ple_dim = static_cast<int32_t>(*v);
    if (const auto v = tc.get_i64("ple_dim")) arch_.ple_dim = static_cast<int32_t>(*v);
    if (const auto v = tc.get_i64("sliding_window")) arch_.sliding_window = static_cast<int32_t>(*v);
    if (const auto v = tc.get_i64("num_kv_shared_layers")) arch_.num_kv_shared_layers = static_cast<int32_t>(*v);
    if (const auto v = tc.get_i64("max_position_embeddings")) arch_.max_position_embeddings = static_cast<int32_t>(*v);
    if (const auto v = tc.get_i64("max_seq")) arch_.max_position_embeddings = static_cast<int32_t>(*v);
    if (const auto v = tc.get_bool("use_double_wide_mlp")) arch_.use_double_wide_mlp = *v;
    if (const auto v = tc.get_bool("bidirectional_full")) arch_.bidirectional_full = *v;
    if (const auto v = tc.get_bool("tie_word_embeddings")) arch_.tie_word_embeddings = *v;
    if (const auto v = tc.get_bool("attention_bias")) arch_.attention_bias = *v;
    if (const auto v = tc.get_bool("attention_k_eq_v")) arch_.attention_k_eq_v = *v;
    if (const auto v = tc.get_f64("rms_norm_eps")) arch_.rms_norm_eps = static_cast<float>(*v);
    if (const auto v = tc.get_f64("final_logit_softcapping")) arch_.final_logit_softcapping = static_cast<float>(*v);
    if (const auto v = tc.get_str("dtype")) {
      arch_.source_bf16 = (*v == "bfloat16" || *v == "bf16");
    }
    if (const auto v = tc.get_i64("pad_token_id")) arch_.tokens.pad_token_id = static_cast<uint32_t>(*v);
    if (const auto v = tc.get_i64("eos_token_id")) arch_.tokens.eos_token_id = static_cast<uint32_t>(*v);
    if (const auto v = tc.get_i64("bos_token_id")) arch_.tokens.bos_token_id = static_cast<uint32_t>(*v);
    if (const auto v = tc.get_i64("unk_token_id")) arch_.tokens.unk_token_id = static_cast<uint32_t>(*v);
    if (const auto v = tc.get_f64("sliding_rope_theta")) arch_.sliding_rope.theta = *v;
    if (const auto v = tc.get_f64("full_rope_theta")) arch_.full_rope.theta = *v;
    if (const auto v = tc.get_f64("full_partial_rotary_factor")) arch_.full_rope.partial_rotary_factor = *v;
    if (const auto v = tc.get_i64("engram_version")) arch_.engram_version = static_cast<int32_t>(*v);
    if (const auto v = tc.get_i64("engram_slice_dim")) arch_.engram_slice_dim = static_cast<int32_t>(*v);
    if (const auto* el_jv = tc.get("engram_layers")) {
      const auto* arr = el_jv->as_array();
      if (!arr) {
        err = "config.json engram_layers must be an array";
        return false;
      }
      arch_.engram_layers.clear();
      arch_.engram_layers.reserve(arr->size());
      for (const auto& elem : *arr) {
        const auto* num = elem.as_number();
        if (!num) {
          err = "config.json engram_layers entries must be integers";
          return false;
        }
        arch_.engram_layers.push_back(static_cast<int32_t>(std::llround(*num)));
      }
    }

    if (const auto* rp = tc.get("rope_parameters")) {
      if (const auto* sl = rp->get("sliding_attention")) {
        if (const auto v = sl->get_f64("rope_theta")) arch_.sliding_rope.theta = *v;
        if (const auto v = sl->get_f64("partial_rotary_factor")) arch_.sliding_rope.partial_rotary_factor = *v;
      }
      if (const auto* fl = rp->get("full_attention")) {
        if (const auto v = fl->get_f64("rope_theta")) arch_.full_rope.theta = *v;
        if (const auto v = fl->get_f64("partial_rotary_factor")) arch_.full_rope.partial_rotary_factor = *v;
        if (const auto v = fl->get_str("rope_type")) {
          arch_.full_rope.type = (*v == "proportional") ? Gemma4RopeType::Proportional : Gemma4RopeType::Default;
        }
      }
    }

    if (const auto* lt_jv = tc.get("layer_types")) {
      const auto* arr = lt_jv->as_array();
      if (!arr) {
        err = "config.json layer_types must be an array";
        return false;
      }
      arch_.layer_types.clear();
      arch_.layer_types.reserve(arr->size());
      for (const auto& elem : *arr) {
        const auto* s = elem.as_string();
        if (!s) {
          err = "config.json layer_types entries must be strings";
          return false;
        }
        if (*s == "full_attention") {
          arch_.layer_types.push_back(Gemma4LayerType::FullAttention);
        } else if (*s == "sliding_attention") {
          arch_.layer_types.push_back(Gemma4LayerType::SlidingAttention);
        } else {
          err = "config.json invalid layer_types entry: " + *s;
          return false;
        }
      }
    }

    if (const auto* kp_jv = tc.get("kv_producer_layer")) {
      const auto* arr = kp_jv->as_array();
      if (!arr) {
        err = "config.json kv_producer_layer must be an array";
        return false;
      }
      arch_.kv_producer_layer.clear();
      arch_.kv_producer_layer.reserve(arr->size());
      for (const auto& elem : *arr) {
        const auto* num = elem.as_number();
        if (!num) {
          err = "config.json kv_producer_layer entries must be integers";
          return false;
        }
        arch_.kv_producer_layer.push_back(static_cast<int32_t>(std::llround(*num)));
      }
      has_explicit_kv_prods = true;
    }

    if (const auto* hd_jv = tc.get("head_dim_per_layer")) {
      const auto* arr = hd_jv->as_array();
      if (!arr) {
        err = "config.json head_dim_per_layer must be an array";
        return false;
      }
      arch_.head_dim_per_layer.clear();
      arch_.head_dim_per_layer.reserve(arr->size());
      for (const auto& elem : *arr) {
        const auto* num = elem.as_number();
        if (!num) {
          err = "config.json head_dim_per_layer entries must be integers";
          return false;
        }
        arch_.head_dim_per_layer.push_back(static_cast<int32_t>(std::llround(*num)));
      }
      has_explicit_head_dims = true;
    }

    if (const auto* ul = tc.get("upper_loop")) {
      bool has_s = false;
      bool has_e = false;
      if (const auto v = ul->get_i64("start_layer")) {
        arch_.upper_loop.start_layer = static_cast<int32_t>(*v);
        has_s = true;
      }
      if (const auto v = ul->get_i64("end_layer")) {
        arch_.upper_loop.end_layer = static_cast<int32_t>(*v);
        has_e = true;
      }
      if (!has_s) arch_.upper_loop.start_layer = arch_.first_kv_shared_layer();
      if (!has_e) arch_.upper_loop.end_layer = arch_.num_hidden_layers;
      if (const auto v = ul->get_i64("default_passes")) arch_.upper_loop.default_passes = static_cast<int32_t>(*v);
      if (const auto v = ul->get_i64("max_passes")) arch_.upper_loop.max_passes = static_cast<int32_t>(*v);
      if (const auto v = ul->get_f64("damping_alpha")) arch_.upper_loop.damping_alpha = static_cast<float>(*v);
    } else {
      arch_.upper_loop.start_layer = arch_.first_kv_shared_layer();
      arch_.upper_loop.end_layer = arch_.num_hidden_layers;
      if (arch_.num_kv_shared_layers == 0) {
        arch_.upper_loop.default_passes = 1;
        arch_.upper_loop.max_passes = 1;
      }
    }
    return true;
  }

  void parse_vision_config(const JsonValue& vc) {
    if (const auto v = vc.get_i64("hidden_size")) arch_.vision.hidden_size = static_cast<int32_t>(*v);
    if (const auto v = vc.get_i64("intermediate_size")) arch_.vision.intermediate_size = static_cast<int32_t>(*v);
    if (const auto v = vc.get_i64("num_hidden_layers")) arch_.vision.num_hidden_layers = static_cast<int32_t>(*v);
    if (const auto v = vc.get_i64("num_attention_heads")) arch_.vision.num_attention_heads = static_cast<int32_t>(*v);
    if (const auto v = vc.get_i64("num_key_value_heads")) arch_.vision.num_key_value_heads = static_cast<int32_t>(*v);
    if (const auto v = vc.get_i64("head_dim")) arch_.vision.head_dim = static_cast<int32_t>(*v);
    if (const auto v = vc.get_i64("patch_size")) arch_.vision.patch_size = static_cast<int32_t>(*v);
    if (const auto v = vc.get_i64("pooling_kernel_size")) arch_.vision.pooling_kernel_size = static_cast<int32_t>(*v);
    if (const auto v = vc.get_i64("default_output_length")) arch_.vision.default_output_length = static_cast<int32_t>(*v);
    if (const auto v = vc.get_i64("position_embedding_size")) arch_.vision.position_embedding_size = static_cast<int32_t>(*v);
    if (const auto v = vc.get_f64("rms_norm_eps")) arch_.vision.rms_norm_eps = static_cast<float>(*v);
    if (const auto v = vc.get_bool("use_clipped_linears")) arch_.vision.use_clipped_linears = *v;
    if (const auto v = vc.get_bool("standardize")) arch_.vision.standardize = *v;
    if (const auto* rp = vc.get("rope_parameters")) {
      if (const auto v = rp->get_f64("rope_theta")) arch_.vision.rope_theta = *v;
    }
  }

  void parse_audio_config(const JsonValue& ac) {
    if (const auto v = ac.get_i64("hidden_size")) arch_.audio.hidden_size = static_cast<int32_t>(*v);
    if (const auto v = ac.get_i64("num_hidden_layers")) arch_.audio.num_hidden_layers = static_cast<int32_t>(*v);
    if (const auto v = ac.get_i64("num_attention_heads")) arch_.audio.num_attention_heads = static_cast<int32_t>(*v);
    if (const auto v = ac.get_i64("output_proj_dims")) arch_.audio.output_proj_dims = static_cast<int32_t>(*v);
    if (const auto v = ac.get_i64("conv_kernel_size")) arch_.audio.conv_kernel_size = static_cast<int32_t>(*v);
    if (const auto v = ac.get_i64("attention_chunk_size")) arch_.audio.attention_chunk_size = static_cast<int32_t>(*v);
    if (const auto v = ac.get_i64("attention_context_left")) arch_.audio.attention_context_left = static_cast<int32_t>(*v);
    if (const auto v = ac.get_i64("attention_context_right")) arch_.audio.attention_context_right = static_cast<int32_t>(*v);
    if (const auto v = ac.get_f64("attention_logit_cap")) arch_.audio.attention_logit_cap = static_cast<float>(*v);
    if (const auto v = ac.get_f64("attention_invalid_logits_value")) {
      arch_.audio.attention_invalid_logits_value = static_cast<float>(*v);
    }
    if (const auto v = ac.get_f64("residual_weight")) arch_.audio.residual_weight = static_cast<float>(*v);
    if (const auto v = ac.get_f64("rms_norm_eps")) arch_.audio.rms_norm_eps = static_cast<float>(*v);
    if (const auto v = ac.get_bool("use_clipped_linears")) arch_.audio.use_clipped_linears = *v;
  }

  bool open_directory(const std::filesystem::path& dir, std::string& err) {
    std::string weights_rel = "model.safetensors";
    std::string tok_rel;
    if (!apply_config_json(dir / "config.json", weights_rel, tok_rel, err)) {
      return false;
    }
    const std::filesystem::path wpath = dir / weights_rel;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(wpath, ec)) {
      // Fallback: check for single .gguf in directory if safetensors absent.
      for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (entry.is_regular_file(ec) && entry.path().extension() == ".gguf") {
          return open_gguf(entry.path().string(), err);
        }
      }
      err = "Gemma4ModelArchive: missing weights file '" + wpath.string() + "'";
      return false;
    }
    if (!open_safetensors_file(wpath, dir / "config.json", err)) return false;

    // Locate tokenizer.json if present (HF root or bundle tokenizers/trunk/tokenizer.json).
    std::vector<std::filesystem::path> tok_candidates;
    if (!tok_rel.empty()) {
      tok_candidates.push_back(dir / tok_rel / "tokenizer.json");
      tok_candidates.push_back(dir / tok_rel);
    }
    tok_candidates.push_back(dir / "tokenizer.json");
    tok_candidates.push_back(dir / "tokenizers" / "trunk" / "tokenizer.json");
    for (const auto& tc : tok_candidates) {
      if (std::filesystem::is_regular_file(tc, ec)) {
        std::string tok_err;
        if (!load_gemma4_tokenizer_json(tc.string(), arch_.tokens, tokenizer_, tok_err)) {
          err = "Gemma4ModelArchive: tokenizer load failed (" + tc.string() + "): " + tok_err;
          return false;
        }
        break;
      }
    }
    return true;
  }

  bool open_safetensors_file(
      const std::filesystem::path& st_path,
      const std::filesystem::path& cfg_path,
      std::string& err) {
    if (source_path_.empty() && std::filesystem::is_regular_file(cfg_path)) {
      std::string dummy_w, dummy_t;
      if (!apply_config_json(cfg_path, dummy_w, dummy_t, err)) return false;
    }
    if (!st_file_.open(st_path.string(), err)) return false;
    if (st_file_.size() < 8u) {
      err = "Safetensors file smaller than 8-byte header length";
      return false;
    }
    uint64_t hdr_len = 0u;
    std::memcpy(&hdr_len, st_file_.data(), 8u);
    if (hdr_len == 0u || hdr_len > st_file_.size() - 8u || hdr_len > (128ull << 20u)) {
      err = "Safetensors invalid header length";
      return false;
    }
    const std::string_view hdr_sv(reinterpret_cast<const char*>(st_file_.data() + 8u),
                                  static_cast<size_t>(hdr_len));
    JsonValue hdr;
    if (!parse_json(hdr_sv, hdr, err)) {
      err = "Safetensors header JSON parse error: " + err;
      return false;
    }
    const auto* obj = hdr.as_object();
    if (!obj) {
      err = "Safetensors header is not a JSON object";
      return false;
    }

    const size_t data_base = 8u + static_cast<size_t>(hdr_len);
    const size_t payload_avail = st_file_.size() - data_base;
    tensors_.reserve(obj->size());
    tensor_map_.reserve(obj->size());

    for (const auto& [tname, meta] : *obj) {
      if (tname == "__metadata__") continue;
      const auto dt_str = meta.get_str("dtype");
      const auto* shape_jv = meta.get("shape");
      const auto* off_jv = meta.get("data_offsets");
      if (!dt_str || !shape_jv || !off_jv) {
        err = "Safetensors tensor missing fields: " + tname;
        return false;
      }
      const auto dt = parse_safetensors_dtype(*dt_str);
      if (!dt) {
        err = "Safetensors unsupported dtype '" + std::string(*dt_str) + "' on " + tname;
        return false;
      }
      const auto* shape_arr = shape_jv->as_array();
      const auto* off_arr = off_jv->as_array();
      if (!shape_arr || !off_arr || off_arr->size() != 2u) {
        err = "Safetensors invalid shape/offsets on " + tname;
        return false;
      }
      const auto* b0 = (*off_arr)[0].as_number();
      const auto* b1 = (*off_arr)[1].as_number();
      if (!b0 || !b1 || *b0 < 0.0 || *b1 < *b0) {
        err = "Safetensors invalid data_offsets on " + tname;
        return false;
      }
      const uint64_t begin = static_cast<uint64_t>(std::llround(*b0));
      const uint64_t end = static_cast<uint64_t>(std::llround(*b1));
      if (end > payload_avail) {
        err = "Safetensors tensor data_offsets out of bounds on " + tname;
        return false;
      }

      Gemma4TensorView tv;
      tv.name = tname;
      tv.dtype = *dt;
      tv.shape.reserve(shape_arr->size());
      for (const auto& d : *shape_arr) {
        const auto* dn = d.as_number();
        if (!dn || *dn < 0.0) {
          err = "Safetensors negative/non-numeric dim on " + tname;
          return false;
        }
        tv.shape.push_back(static_cast<uint64_t>(std::llround(*dn)));
      }
      tv.data = st_file_.data() + data_base + static_cast<size_t>(begin);
      tv.n_bytes = static_cast<size_t>(end - begin);
      const size_t idx = tensors_.size();
      tensors_.push_back(std::move(tv));
      tensor_map_.emplace(tname, idx);
    }

    // Update trained upper_loop.g_res presence flag and complete damping validation.
    arch_.upper_loop.has_trained_g_res = (find_tensor("upper_loop.g_res") != nullptr);
    if (!arch_.validate(err, /*check_upper_loop_damping=*/true)) return false;
    is_gguf_ = false;
    source_path_ = st_path.string();

    // Deterministic weights identity digest over file size + Safetensors header.
    Sha256 h;
    const uint64_t fsz = st_file_.size();
    h.update(&fsz, sizeof(fsz));
    h.update(hdr_sv);
    weights_sha256_hex_ = h.finish_hex();
    return true;
  }

  bool open_gguf(const std::string& gguf_path, std::string& err) {
    try {
      gguf_doc_ = std::make_unique<GgufDocument>(GgufDocument::open(gguf_path));
    } catch (const std::exception& ex) {
      err = std::string("Gemma4ModelArchive GGUF open failed: ") + ex.what();
      return false;
    }

    arch_ = Gemma4ArchConfig::default_e2b();
    if (const auto v = gguf_doc_->kv_u64("gemma4.vocab_size")) arch_.vocab_size = static_cast<uint32_t>(*v);
    if (const auto v = gguf_doc_->kv_u64("gemma4.embedding_length")) arch_.hidden_size = static_cast<int32_t>(*v);
    if (const auto v = gguf_doc_->kv_u64("gemma4.block_count")) arch_.num_hidden_layers = static_cast<int32_t>(*v);
    if (const auto v = gguf_doc_->kv_u64("gemma4.attention.head_count")) {
      arch_.num_attention_heads = static_cast<int32_t>(*v);
    }
    if (const auto v = gguf_doc_->kv_u64("gemma4.attention.head_count_kv")) {
      arch_.num_key_value_heads = static_cast<int32_t>(*v);
    }
    if (const auto v = gguf_doc_->kv_u64("gemma4.attention.key_length")) {
      arch_.head_dim = static_cast<int32_t>(*v);
    }
    if (const auto v = gguf_doc_->kv_u64("gemma4.attention.global_key_length")) {
      arch_.global_head_dim = static_cast<int32_t>(*v);
    }
    if (const auto v = gguf_doc_->kv_u64("gemma4.feed_forward_length")) {
      arch_.intermediate_size = static_cast<int32_t>(*v);
    }
    if (const auto v = gguf_doc_->kv_u64("gemma4.sliding_window")) {
      arch_.sliding_window = static_cast<int32_t>(*v);
    }
    if (const auto v = gguf_doc_->kv_u64("gemma4.ple_dim")) {
      arch_.ple_dim = static_cast<int32_t>(*v);
    }
    if (const auto v = gguf_doc_->kv_u64("gemma4.num_kv_shared_layers")) {
      arch_.num_kv_shared_layers = static_cast<int32_t>(*v);
    }
    if (const auto v = gguf_doc_->kv_f64("gemma4.final_logit_softcapping")) {
      arch_.final_logit_softcapping = static_cast<float>(*v);
    }
    if (const auto v = gguf_doc_->kv_f64("gemma4.attention.layer_norm_rms_epsilon")) {
      arch_.rms_norm_eps = static_cast<float>(*v);
    }
    if (const auto v = gguf_doc_->kv_bool("gemma4.use_double_wide_mlp")) {
      arch_.use_double_wide_mlp = *v;
    }
    if (const auto v = gguf_doc_->kv_bool("gemma4.bidirectional_full")) {
      arch_.bidirectional_full = *v;
    }

    // Explicit per-layer arrays in GGUF metadata (fail closed if malformed).
    if (const auto* lt_kv = gguf_doc_->find_kv("gemma4.layer_types")) {
      if (const auto* svec = std::get_if<std::vector<std::string>>(&lt_kv->data)) {
        arch_.layer_types.clear();
        for (const auto& s : *svec) {
          if (s == "full_attention") arch_.layer_types.push_back(Gemma4LayerType::FullAttention);
          else if (s == "sliding_attention") arch_.layer_types.push_back(Gemma4LayerType::SlidingAttention);
          else {
            err = "GGUF gemma4.layer_types invalid entry: " + s;
            return false;
          }
        }
      } else if (const auto* uvec = std::get_if<std::vector<uint64_t>>(&lt_kv->data)) {
        arch_.layer_types.clear();
        for (uint64_t u : *uvec) {
          arch_.layer_types.push_back(u != 0 ? Gemma4LayerType::FullAttention
                                             : Gemma4LayerType::SlidingAttention);
        }
      }
    }
    arch_.recompute_kv_producer_and_head_dims();
    arch_.upper_loop.start_layer = arch_.first_kv_shared_layer();
    arch_.upper_loop.end_layer = arch_.num_hidden_layers;
    if (const auto v = gguf_doc_->kv_u64("gemma4.upper_loop.start_layer")) {
      arch_.upper_loop.start_layer = static_cast<int32_t>(*v);
    }
    if (const auto v = gguf_doc_->kv_u64("gemma4.upper_loop.end_layer")) {
      arch_.upper_loop.end_layer = static_cast<int32_t>(*v);
    }
    if (const auto v = gguf_doc_->kv_u64("gemma4.upper_loop.default_passes")) {
      arch_.upper_loop.default_passes = static_cast<int32_t>(*v);
    }
    if (const auto v = gguf_doc_->kv_u64("gemma4.upper_loop.max_passes")) {
      arch_.upper_loop.max_passes = static_cast<int32_t>(*v);
    }
    if (const auto v = gguf_doc_->kv_f64("gemma4.upper_loop.damping_alpha")) {
      arch_.upper_loop.damping_alpha = static_cast<float>(*v);
    }

    if (const auto* kp_kv = gguf_doc_->find_kv("gemma4.kv_producer_layer")) {
      arch_.kv_producer_layer.clear();
      if (const auto* ivec = std::get_if<std::vector<int64_t>>(&kp_kv->data)) {
        for (int64_t v : *ivec) arch_.kv_producer_layer.push_back(static_cast<int32_t>(v));
      } else if (const auto* uvec = std::get_if<std::vector<uint64_t>>(&kp_kv->data)) {
        for (uint64_t v : *uvec) arch_.kv_producer_layer.push_back(static_cast<int32_t>(v));
      }
    }
    if (const auto* hd_kv = gguf_doc_->find_kv("gemma4.head_dim_per_layer")) {
      arch_.head_dim_per_layer.clear();
      if (const auto* ivec = std::get_if<std::vector<int64_t>>(&hd_kv->data)) {
        for (int64_t v : *ivec) arch_.head_dim_per_layer.push_back(static_cast<int32_t>(v));
      } else if (const auto* uvec = std::get_if<std::vector<uint64_t>>(&hd_kv->data)) {
        for (uint64_t v : *uvec) arch_.head_dim_per_layer.push_back(static_cast<int32_t>(v));
      }
    }

    if (!arch_.validate(err, /*check_upper_loop_damping=*/false)) return false;

    const auto& g_tensors = gguf_doc_->tensors();
    tensors_.reserve(g_tensors.size());
    tensor_map_.reserve(g_tensors.size());
    for (const auto& gt : g_tensors) {
      const auto dt = vellum_fmt_to_gemma4_dtype(gt.format);
      if (!dt) continue;
      Gemma4TensorView tv;
      tv.name = gt.name;
      tv.dtype = *dt;
      tv.shape.reserve(gt.n_dims);
      for (uint32_t d = gt.n_dims; d > 0; --d) {
        tv.shape.push_back(gt.ne[d - 1u]);
      }
      tv.data = gt.data;
      tv.n_bytes = gt.n_bytes;
      const size_t idx = tensors_.size();
      tensors_.push_back(std::move(tv));
      tensor_map_.emplace(gt.name, idx);
    }

    arch_.upper_loop.has_trained_g_res = (find_tensor("upper_loop.g_res") != nullptr);
    if (!arch_.validate(err, /*check_upper_loop_damping=*/true)) return false;
    is_gguf_ = true;
    source_path_ = gguf_path;

    // Load tokenizer if GGUF includes tokenizer.ggml.tokens.
    if (gguf_doc_->find_kv("tokenizer.ggml.tokens") != nullptr) {
      tokenizer_ = load_tokenizer_from_gguf(gguf_path);
    }

    Sha256 h;
    const uint64_t fsz = gguf_doc_->file_size();
    h.update(&fsz, sizeof(fsz));
    for (const auto& tv : tensors_) {
      h.update(tv.name);
      h.update(&tv.n_bytes, sizeof(tv.n_bytes));
    }
    weights_sha256_hex_ = h.finish_hex();
    return true;
  }

  Gemma4MappedFile st_file_;
  std::unique_ptr<GgufDocument> gguf_doc_;
  std::vector<Gemma4TensorView> tensors_;
  std::unordered_map<std::string, size_t> tensor_map_;
  TokenizerTable tokenizer_;
  Gemma4ArchConfig arch_{Gemma4ArchConfig::default_e2b()};
  bool is_gguf_ = false;
  std::string weights_sha256_hex_;
  std::string source_path_;
};

}  // namespace kps::keel::gemma4
