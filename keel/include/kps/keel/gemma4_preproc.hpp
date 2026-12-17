// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 multimodal preprocessing for Gemma 4:
//   - FIPS 180-4 SHA-256 hashing (no OpenSSL dependency)
//   - RFC 4648 Base64 + data-URI decoder
//   - Minimal clean-room PNG decoder (RFC 2083 + RFC 1950 zlib + RFC 1951 DEFLATE)
//   - Raw RGB24 / RGBF32 image input validators (fail-closed <= 4096x4096)
//   - Antialiased bicubic / bilinear resize + [pH, pW, C] patchify + (x, y) IDs
//   - Clean-room WAV (PCM16 / IEEE F32) decoder, windowed-sinc 16 kHz resampler,
//     radix-2 Hann STFT, and 128-bin log-mel spectrogram (fail-closed <= 1500 frames)

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::gemma4 {

inline constexpr uint32_t kPreprocVersion = 1u;
inline constexpr uint32_t kMaxImageDim = 4096u;
inline constexpr size_t kMaxHttpMediaBytes = 32u * 1024u * 1024u;
inline constexpr uint32_t kMaxAudioFrames = 1500u;
inline constexpr uint32_t kVisionDefaultOutputLength = 280u;
inline constexpr uint32_t kVisionPatchSize = 16u;
inline constexpr uint32_t kVisionPoolKernel = 3u;
inline constexpr uint32_t kAudioSampleRate = 16000u;
inline constexpr uint32_t kAudioNumMelBins = 128u;

enum class MediaKind : uint8_t {
  Image = 1,
  Video = 2,
  Audio = 3,
};

enum class PreprocStatus : uint8_t {
  Ok = 0,
  InvalidInput = 1,
  UnsupportedCodec = 2,
  BoundsExceeded = 3,
  CorruptPayload = 4,
};

// ---------------------------------------------------------------------------
// Clean-Room FIPS 180-4 SHA-256
// ---------------------------------------------------------------------------

class Sha256Hasher {
 public:
  Sha256Hasher() noexcept { reset(); }

  void reset() noexcept {
    state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    total_bytes_ = 0;
    buf_len_ = 0;
  }

  void update(const uint8_t* data, size_t len) noexcept {
    if (!data || len == 0) return;
    total_bytes_ += static_cast<uint64_t>(len);
    size_t off = 0;
    if (buf_len_ > 0) {
      const size_t take = std::min(len, 64u - buf_len_);
      std::memcpy(buf_.data() + buf_len_, data, take);
      buf_len_ += take;
      off += take;
      if (buf_len_ == 64u) {
        compress_block(buf_.data());
        buf_len_ = 0;
      }
    }
    while (off + 64u <= len) {
      compress_block(data + off);
      off += 64u;
    }
    if (off < len) {
      buf_len_ = len - off;
      std::memcpy(buf_.data(), data + off, buf_len_);
    }
  }

  void update(std::span<const uint8_t> bytes) noexcept {
    update(bytes.data(), bytes.size());
  }

  void update_u8(uint8_t v) noexcept { update(&v, 1); }

  void update_u32_le(uint32_t v) noexcept {
    const uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xffu),
        static_cast<uint8_t>((v >> 8u) & 0xffu),
        static_cast<uint8_t>((v >> 16u) & 0xffu),
        static_cast<uint8_t>((v >> 24u) & 0xffu),
    };
    update(b, 4);
  }

  void update_u64_le(uint64_t v) noexcept {
    uint8_t b[8];
    for (int i = 0; i < 8; ++i) {
      b[i] = static_cast<uint8_t>((v >> (8u * i)) & 0xffu);
    }
    update(b, 8);
  }

  void update_f32_le(float f) noexcept {
    update_u32_le(std::bit_cast<uint32_t>(f));
  }

  void update_str(std::string_view s) noexcept {
    update_u64_le(static_cast<uint64_t>(s.size()));
    update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
  }

  [[nodiscard]] std::array<uint8_t, 32> finalize() noexcept {
    const uint64_t total_bits = total_bytes_ * 8ull;
    update_u8(0x80u);
    while (buf_len_ != 56u) {
      update_u8(0x00u);
    }
    uint8_t len_be[8];
    for (int i = 0; i < 8; ++i) {
      len_be[i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xffu);
    }
    update(len_be, 8);

    std::array<uint8_t, 32> out{};
    for (size_t i = 0; i < 8; ++i) {
      out[i * 4 + 0] = static_cast<uint8_t>((state_[i] >> 24u) & 0xffu);
      out[i * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16u) & 0xffu);
      out[i * 4 + 2] = static_cast<uint8_t>((state_[i] >> 8u) & 0xffu);
      out[i * 4 + 3] = static_cast<uint8_t>(state_[i] & 0xffu);
    }
    return out;
  }

 private:
  static constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
  }

  void compress_block(const uint8_t* block) noexcept {
    static constexpr std::array<uint32_t, 64> kRound = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };

    std::array<uint32_t, 64> w{};
    for (size_t i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24u) |
             (static_cast<uint32_t>(block[i * 4 + 1]) << 16u) |
             (static_cast<uint32_t>(block[i * 4 + 2]) << 8u) |
             static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (size_t i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3u);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10u);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0];
    uint32_t b = state_[1];
    uint32_t c = state_[2];
    uint32_t d = state_[3];
    uint32_t e = state_[4];
    uint32_t f = state_[5];
    uint32_t g = state_[6];
    uint32_t h = state_[7];

    for (size_t i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t temp1 = h + S1 + ch + kRound[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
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
  uint64_t total_bytes_{0};
  std::array<uint8_t, 64> buf_{};
  size_t buf_len_{0};
};

[[nodiscard]] inline std::array<uint8_t, 32> sha256_bytes(std::span<const uint8_t> data) noexcept {
  Sha256Hasher h;
  h.update(data);
  return h.finalize();
}

[[nodiscard]] inline std::string sha256_to_hex(const std::array<uint8_t, 32>& digest) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64, '0');
  for (size_t i = 0; i < 32; ++i) {
    out[i * 2 + 0] = kHex[(digest[i] >> 4u) & 0x0fu];
    out[i * 2 + 1] = kHex[digest[i] & 0x0fu];
  }
  return out;
}

[[nodiscard]] inline std::string sha256_hex(std::span<const uint8_t> data) {
  return sha256_to_hex(sha256_bytes(data));
}

[[nodiscard]] inline uint64_t digest_prefix_u64(const std::array<uint8_t, 32>& d) noexcept {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(d[i]) << (8u * i);
  }
  return v;
}

// ---------------------------------------------------------------------------
// Clean-Room Base64 & Data-URI Decoder
// ---------------------------------------------------------------------------

namespace detail {

[[nodiscard]] inline int base64_char_val(uint8_t c) noexcept {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return 26 + (c - 'a');
  if (c >= '0' && c <= '9') return 52 + (c - '0');
  if (c == '+' || c == '-') return 62;
  if (c == '/' || c == '_') return 63;
  return -1;
}

[[nodiscard]] inline std::string ascii_lower(std::string_view s) {
  std::string out(s);
  for (char& ch : out) {
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
  }
  return out;
}

[[nodiscard]] inline bool is_unsupported_image_mime(std::string_view mime_lower) noexcept {
  return mime_lower == "image/jpeg" || mime_lower == "image/jpg" ||
         mime_lower == "image/webp" || mime_lower == "image/gif" ||
         mime_lower == "image/bmp" || mime_lower == "image/tiff" ||
         mime_lower == "image/heic" || mime_lower == "image/avif";
}

[[nodiscard]] inline bool is_unsupported_audio_mime(std::string_view mime_lower) noexcept {
  return mime_lower == "audio/mpeg" || mime_lower == "audio/mp3" ||
         mime_lower == "audio/ogg" || mime_lower == "audio/opus" ||
         mime_lower == "audio/flac" || mime_lower == "audio/aac" ||
         mime_lower == "audio/mp4" || mime_lower == "audio/webm";
}

}  // namespace detail

[[nodiscard]] inline bool decode_base64(std::string_view input,
                                        std::vector<uint8_t>& out,
                                        std::string& err,
                                        size_t max_decoded_bytes = kMaxHttpMediaBytes) {
  out.clear();
  std::string clean;
  clean.reserve(input.size());
  for (unsigned char c : input) {
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
    clean.push_back(static_cast<char>(c));
  }
  if (clean.empty()) {
    err = "empty base64 payload";
    return false;
  }
  if ((clean.size() & 3u) != 0u) {
    err = "invalid base64 length (not a multiple of 4)";
    return false;
  }
  const size_t n_groups = clean.size() / 4u;
  size_t pad = 0;
  if (clean[clean.size() - 1] == '=') ++pad;
  if (clean.size() >= 2 && clean[clean.size() - 2] == '=') ++pad;
  const size_t decoded_len = n_groups * 3u - pad;
  if (decoded_len > max_decoded_bytes) {
    err = "decoded base64 payload exceeds max_decoded_bytes";
    return false;
  }

  out.reserve(decoded_len);
  for (size_t g = 0; g < n_groups; ++g) {
    const size_t idx = g * 4u;
    const uint8_t c0 = static_cast<uint8_t>(clean[idx + 0]);
    const uint8_t c1 = static_cast<uint8_t>(clean[idx + 1]);
    const uint8_t c2 = static_cast<uint8_t>(clean[idx + 2]);
    const uint8_t c3 = static_cast<uint8_t>(clean[idx + 3]);

    const int v0 = detail::base64_char_val(c0);
    const int v1 = detail::base64_char_val(c1);
    if (v0 < 0 || v1 < 0) {
      out.clear();
      err = "invalid base64 character";
      return false;
    }
    const bool is_last = (g + 1u == n_groups);
    if (c2 == '=' && c3 != '=') {
      out.clear();
      err = "invalid base64 padding";
      return false;
    }
    if (!is_last && (c2 == '=' || c3 == '=')) {
      out.clear();
      err = "base64 padding in non-final quantum";
      return false;
    }

    const int v2 = (c2 == '=') ? 0 : detail::base64_char_val(c2);
    const int v3 = (c3 == '=') ? 0 : detail::base64_char_val(c3);
    if (v2 < 0 || v3 < 0) {
      out.clear();
      err = "invalid base64 character";
      return false;
    }

    const uint32_t triple = (static_cast<uint32_t>(v0) << 18u) |
                            (static_cast<uint32_t>(v1) << 12u) |
                            (static_cast<uint32_t>(v2) << 6u) |
                            static_cast<uint32_t>(v3);
    out.push_back(static_cast<uint8_t>((triple >> 16u) & 0xffu));
    if (c2 != '=') out.push_back(static_cast<uint8_t>((triple >> 8u) & 0xffu));
    if (c3 != '=') out.push_back(static_cast<uint8_t>(triple & 0xffu));
  }
  return true;
}

[[nodiscard]] inline bool decode_data_uri_or_base64(std::string_view input,
                                                    std::string& detected_mime,
                                                    std::vector<uint8_t>& out,
                                                    int& http_status,
                                                    std::string& err,
                                                    size_t max_decoded_bytes = kMaxHttpMediaBytes) {
  detected_mime.clear();
  std::string_view payload = input;
  if (input.rfind("data:", 0) == 0) {
    const size_t comma = input.find(',');
    if (comma == std::string_view::npos) {
      http_status = 400;
      err = "malformed data URI";
      return false;
    }
    const std::string_view header = input.substr(5, comma - 5);
    const size_t semi = header.find(';');
    const std::string_view mime = (semi == std::string_view::npos) ? header : header.substr(0, semi);
    detected_mime = detail::ascii_lower(mime);
    if (detail::is_unsupported_image_mime(detected_mime) ||
        detail::is_unsupported_audio_mime(detected_mime)) {
      http_status = 400;
      err = "Unsupported Media Codec: " + detected_mime;
      return false;
    }
    if (header.find(";base64") == std::string_view::npos) {
      http_status = 400;
      err = "data URI must specify ;base64";
      return false;
    }
    payload = input.substr(comma + 1);
  }
  if (!decode_base64(payload, out, err, max_decoded_bytes)) {
    http_status = 400;
    return false;
  }
  http_status = 200;
  return true;
}

// ---------------------------------------------------------------------------
// Clean-Room RFC 1950 (zlib) + RFC 1951 (DEFLATE) + PNG Decoder
// ---------------------------------------------------------------------------

namespace detail {

[[nodiscard]] inline uint16_t read_be16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8u) | p[1]);
}

[[nodiscard]] inline uint32_t read_be32(const uint8_t* p) noexcept {
  return (static_cast<uint32_t>(p[0]) << 24u) |
         (static_cast<uint32_t>(p[1]) << 16u) |
         (static_cast<uint32_t>(p[2]) << 8u) |
         static_cast<uint32_t>(p[3]);
}

[[nodiscard]] inline uint16_t read_le16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8u));
}

[[nodiscard]] inline uint32_t read_le32(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8u) |
         (static_cast<uint32_t>(p[2]) << 16u) |
         (static_cast<uint32_t>(p[3]) << 24u);
}

[[nodiscard]] inline uint32_t adler32_compute(std::span<const uint8_t> data) noexcept {
  uint32_t s1 = 1u;
  uint32_t s2 = 0u;
  constexpr uint32_t kMod = 65521u;
  for (uint8_t b : data) {
    s1 += b;
    if (s1 >= kMod) s1 -= kMod;
    s2 += s1;
    if (s2 >= kMod) s2 -= kMod;
  }
  return (s2 << 16u) | s1;
}

class LsbBitReader {
 public:
  explicit LsbBitReader(std::span<const uint8_t> data) noexcept : data_(data) {}

  [[nodiscard]] bool read_bits(uint32_t n, uint32_t& out) noexcept {
    while (bit_count_ < n) {
      if (byte_pos_ >= data_.size()) return false;
      bit_buf_ |= static_cast<uint64_t>(data_[byte_pos_++]) << bit_count_;
      bit_count_ += 8u;
    }
    out = static_cast<uint32_t>(bit_buf_ & ((1ull << n) - 1ull));
    bit_buf_ >>= n;
    bit_count_ -= n;
    return true;
  }

  void align_to_byte() noexcept {
    const uint32_t drop = bit_count_ & 7u;
    bit_buf_ >>= drop;
    bit_count_ -= drop;
    while (bit_count_ >= 8u && byte_pos_ > 0) {
      --byte_pos_;
      bit_count_ -= 8u;
    }
    bit_buf_ = 0;
    bit_count_ = 0;
  }

  [[nodiscard]] bool read_aligned_bytes(uint8_t* dst, size_t n) noexcept {
    align_to_byte();
    if (byte_pos_ + n > data_.size()) return false;
    std::memcpy(dst, data_.data() + byte_pos_, n);
    byte_pos_ += n;
    return true;
  }

  [[nodiscard]] size_t bytes_consumed() const noexcept {
    return byte_pos_ - (bit_count_ / 8u);
  }

 private:
  std::span<const uint8_t> data_;
  size_t byte_pos_{0};
  uint64_t bit_buf_{0};
  uint32_t bit_count_{0};
};

struct HuffmanDecoder {
  static constexpr int kMaxBits = 15;
  std::array<int, kMaxBits + 1> counts{};
  std::vector<uint16_t> symbols;

  [[nodiscard]] bool build(std::span<const uint8_t> lengths) {
    counts.fill(0);
    for (uint8_t len : lengths) {
      if (len > kMaxBits) return false;
      if (len > 0) ++counts[len];
    }
    int left = 1;
    for (int len = 1; len <= kMaxBits; ++len) {
      left <<= 1;
      left -= counts[len];
      if (left < 0) return false;
    }
    std::array<int, kMaxBits + 1> offsets{};
    for (int len = 1; len < kMaxBits; ++len) {
      offsets[len + 1] = offsets[len] + counts[len];
    }
    symbols.assign(lengths.size(), 0);
    for (size_t sym = 0; sym < lengths.size(); ++sym) {
      if (lengths[sym] != 0) {
        symbols[offsets[lengths[sym]]++] = static_cast<uint16_t>(sym);
      }
    }
    return true;
  }

  [[nodiscard]] bool decode(LsbBitReader& br, uint16_t& sym_out) const noexcept {
    int code = 0;
    int first = 0;
    int index = 0;
    for (int len = 1; len <= kMaxBits; ++len) {
      uint32_t bit = 0;
      if (!br.read_bits(1, bit)) return false;
      code |= static_cast<int>(bit);
      const int count = counts[len];
      if (code - count < first) {
        const int idx = index + (code - first);
        if (idx < 0 || static_cast<size_t>(idx) >= symbols.size()) return false;
        sym_out = symbols[static_cast<size_t>(idx)];
        return true;
      }
      index += count;
      first += count;
      first <<= 1;
      code <<= 1;
    }
    return false;
  }
};

[[nodiscard]] inline bool inflate_zlib(std::span<const uint8_t> zlib_stream,
                                       std::vector<uint8_t>& out,
                                       size_t max_output_bytes,
                                       std::string& err) {
  out.clear();
  if (zlib_stream.size() < 6u) {
    err = "zlib stream too short";
    return false;
  }
  const uint8_t cmf = zlib_stream[0];
  const uint8_t flg = zlib_stream[1];
  if ((cmf & 0x0fu) != 8u || (cmf >> 4u) > 7u) {
    err = "invalid zlib compression method/window";
    return false;
  }
  if (((static_cast<uint32_t>(cmf) * 256u + flg) % 31u) != 0u) {
    err = "invalid zlib header check";
    return false;
  }
  if ((flg & 0x20u) != 0u) {
    err = "zlib preset dictionary unsupported";
    return false;
  }

  const std::span<const uint8_t> deflate_data =
      zlib_stream.subspan(2u, zlib_stream.size() - 6u);
  LsbBitReader br(deflate_data);

  static constexpr std::array<uint16_t, 29> kLenBase = {
      3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
      35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
  static constexpr std::array<uint8_t, 29> kLenExtra = {
      0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
      3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
  static constexpr std::array<uint16_t, 30> kDistBase = {
      1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
      257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
  static constexpr std::array<uint8_t, 30> kDistExtra = {
      0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
      7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
  static constexpr std::array<uint8_t, 19> kCodeLenOrder = {
      16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

  uint32_t bfinal = 0;
  do {
    uint32_t btype = 0;
    if (!br.read_bits(1, bfinal) || !br.read_bits(2, btype)) {
      err = "truncated deflate block header";
      return false;
    }
    if (btype == 0u) {
      uint8_t hdr[4];
      if (!br.read_aligned_bytes(hdr, 4)) {
        err = "truncated stored deflate block";
        return false;
      }
      const uint16_t len = read_le16(hdr);
      const uint16_t nlen = read_le16(hdr + 2);
      if (static_cast<uint16_t>(len ^ 0xffffu) != nlen) {
        err = "corrupt stored deflate block length";
        return false;
      }
      if (out.size() + len > max_output_bytes) {
        err = "deflate output exceeds expected bound";
        return false;
      }
      const size_t cur = out.size();
      out.resize(cur + len);
      if (!br.read_aligned_bytes(out.data() + cur, len)) {
        err = "truncated stored deflate payload";
        return false;
      }
    } else if (btype == 1u || btype == 2u) {
      HuffmanDecoder lit_dec;
      HuffmanDecoder dist_dec;
      if (btype == 1u) {
        std::array<uint8_t, 288> lit_lens{};
        for (int i = 0; i <= 143; ++i) lit_lens[i] = 8;
        for (int i = 144; i <= 255; ++i) lit_lens[i] = 9;
        for (int i = 256; i <= 279; ++i) lit_lens[i] = 7;
        for (int i = 280; i <= 287; ++i) lit_lens[i] = 8;
        std::array<uint8_t, 32> dist_lens{};
        dist_lens.fill(5);
        if (!lit_dec.build(lit_lens) || !dist_dec.build(dist_lens)) {
          err = "failed building fixed Huffman tables";
          return false;
        }
      } else {
        uint32_t hlit_raw = 0, hdist_raw = 0, hclen_raw = 0;
        if (!br.read_bits(5, hlit_raw) || !br.read_bits(5, hdist_raw) ||
            !br.read_bits(4, hclen_raw)) {
          err = "truncated dynamic Huffman header";
          return false;
        }
        const uint32_t hlit = hlit_raw + 257u;
        const uint32_t hdist = hdist_raw + 1u;
        const uint32_t hclen = hclen_raw + 4u;
        if (hlit > 286u || hdist > 30u || hclen > 19u) {
          err = "invalid dynamic Huffman header counts";
          return false;
        }
        std::array<uint8_t, 19> cl_lens{};
        for (uint32_t i = 0; i < hclen; ++i) {
          uint32_t v = 0;
          if (!br.read_bits(3, v)) {
            err = "truncated code-length table";
            return false;
          }
          cl_lens[kCodeLenOrder[i]] = static_cast<uint8_t>(v);
        }
        HuffmanDecoder cl_dec;
        if (!cl_dec.build(cl_lens)) {
          err = "corrupt code-length Huffman table";
          return false;
        }
        std::vector<uint8_t> combined(hlit + hdist, 0);
        uint32_t idx = 0;
        while (idx < hlit + hdist) {
          uint16_t sym = 0;
          if (!cl_dec.decode(br, sym)) {
            err = "failed decoding dynamic Huffman lengths";
            return false;
          }
          if (sym < 16u) {
            combined[idx++] = static_cast<uint8_t>(sym);
          } else {
            uint32_t rep = 0;
            uint8_t val = 0;
            if (sym == 16u) {
              if (idx == 0 || !br.read_bits(2, rep)) {
                err = "corrupt repeat code 16";
                return false;
              }
              rep += 3u;
              val = combined[idx - 1u];
            } else if (sym == 17u) {
              if (!br.read_bits(3, rep)) {
                err = "corrupt repeat code 17";
                return false;
              }
              rep += 3u;
            } else if (sym == 18u) {
              if (!br.read_bits(7, rep)) {
                err = "corrupt repeat code 18";
                return false;
              }
              rep += 11u;
            } else {
              err = "invalid code-length symbol";
              return false;
            }
            if (idx + rep > hlit + hdist) {
              err = "dynamic Huffman repeat overflows table";
              return false;
            }
            for (uint32_t r = 0; r < rep; ++r) combined[idx++] = val;
          }
        }
        if (combined[256] == 0) {
          err = "dynamic Huffman missing end-of-block symbol";
          return false;
        }
        if (!lit_dec.build(std::span<const uint8_t>(combined.data(), hlit)) ||
            !dist_dec.build(std::span<const uint8_t>(combined.data() + hlit, hdist))) {
          err = "corrupt dynamic literal/distance Huffman table";
          return false;
        }
      }

      while (true) {
        uint16_t sym = 0;
        if (!lit_dec.decode(br, sym)) {
          err = "corrupt deflate literal/length stream";
          return false;
        }
        if (sym < 256u) {
          if (out.size() + 1u > max_output_bytes) {
            err = "deflate output exceeds expected bound";
            return false;
          }
          out.push_back(static_cast<uint8_t>(sym));
        } else if (sym == 256u) {
          break;
        } else {
          if (sym > 285u) {
            err = "invalid deflate length symbol";
            return false;
          }
          const uint32_t lidx = sym - 257u;
          uint32_t lextra = 0;
          if (kLenExtra[lidx] > 0 && !br.read_bits(kLenExtra[lidx], lextra)) {
            err = "truncated deflate length extra bits";
            return false;
          }
          const uint32_t match_len = kLenBase[lidx] + lextra;

          uint16_t dsym = 0;
          if (!dist_dec.decode(br, dsym) || dsym >= 30u) {
            err = "invalid deflate distance symbol";
            return false;
          }
          uint32_t dextra = 0;
          if (kDistExtra[dsym] > 0 && !br.read_bits(kDistExtra[dsym], dextra)) {
            err = "truncated deflate distance extra bits";
            return false;
          }
          const uint32_t dist = kDistBase[dsym] + dextra;
          if (dist == 0 || dist > out.size()) {
            err = "deflate back-reference before start of stream";
            return false;
          }
          if (out.size() + match_len > max_output_bytes) {
            err = "deflate output exceeds expected bound";
            return false;
          }
          for (uint32_t m = 0; m < match_len; ++m) {
            out.push_back(out[out.size() - dist]);
          }
        }
      }
    } else {
      err = "reserved deflate BTYPE=3";
      return false;
    }
  } while (bfinal == 0u);

  const uint32_t expected_adler =
      read_be32(zlib_stream.data() + zlib_stream.size() - 4u);
  const uint32_t actual_adler = adler32_compute(out);
  if (expected_adler != actual_adler) {
    err = "zlib Adler-32 checksum mismatch";
    return false;
  }
  return true;
}

[[nodiscard]] inline uint8_t paeth_predictor(uint8_t a, uint8_t b, uint8_t c) noexcept {
  const int p = static_cast<int>(a) + static_cast<int>(b) - static_cast<int>(c);
  const int pa = std::abs(p - static_cast<int>(a));
  const int pb = std::abs(p - static_cast<int>(b));
  const int pc = std::abs(p - static_cast<int>(c));
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

[[nodiscard]] inline bool unfilter_png_pass(std::span<const uint8_t> raw,
                                            size_t& raw_pos,
                                            uint32_t pass_w,
                                            uint32_t pass_h,
                                            uint8_t color_type,
                                            uint8_t bit_depth,
                                            std::vector<uint8_t>& recon,
                                            std::string& err) {
  const uint32_t samples_per_px =
      (color_type == 0 || color_type == 3) ? 1u
      : (color_type == 2)                  ? 3u
      : (color_type == 4)                  ? 2u
                                           : 4u;
  const uint32_t bits_per_px = samples_per_px * bit_depth;
  const size_t row_bytes = (static_cast<size_t>(pass_w) * bits_per_px + 7u) / 8u;
  const size_t bpp = std::max<size_t>(1u, bits_per_px / 8u);

  if (raw_pos + static_cast<size_t>(pass_h) * (1u + row_bytes) > raw.size()) {
    err = "PNG decompressed scanlines truncated";
    return false;
  }
  recon.assign(static_cast<size_t>(pass_h) * row_bytes, 0u);
  for (uint32_t y = 0; y < pass_h; ++y) {
    const uint8_t ftype = raw[raw_pos++];
    const uint8_t* src = raw.data() + raw_pos;
    raw_pos += row_bytes;
    uint8_t* dst = recon.data() + static_cast<size_t>(y) * row_bytes;
    const uint8_t* prev = (y > 0) ? (recon.data() + static_cast<size_t>(y - 1u) * row_bytes) : nullptr;

    switch (ftype) {
      case 0:
        std::memcpy(dst, src, row_bytes);
        break;
      case 1:
        for (size_t i = 0; i < row_bytes; ++i) {
          const uint8_t a = (i >= bpp) ? dst[i - bpp] : 0u;
          dst[i] = static_cast<uint8_t>(src[i] + a);
        }
        break;
      case 2:
        for (size_t i = 0; i < row_bytes; ++i) {
          const uint8_t b = prev ? prev[i] : 0u;
          dst[i] = static_cast<uint8_t>(src[i] + b);
        }
        break;
      case 3:
        for (size_t i = 0; i < row_bytes; ++i) {
          const uint8_t a = (i >= bpp) ? dst[i - bpp] : 0u;
          const uint8_t b = prev ? prev[i] : 0u;
          dst[i] = static_cast<uint8_t>(src[i] + ((static_cast<uint32_t>(a) + b) >> 1u));
        }
        break;
      case 4:
        for (size_t i = 0; i < row_bytes; ++i) {
          const uint8_t a = (i >= bpp) ? dst[i - bpp] : 0u;
          const uint8_t b = prev ? prev[i] : 0u;
          const uint8_t c = (prev && i >= bpp) ? prev[i - bpp] : 0u;
          dst[i] = static_cast<uint8_t>(src[i] + paeth_predictor(a, b, c));
        }
        break;
      default:
        err = "unsupported PNG scanline filter type";
        return false;
    }
  }
  return true;
}

[[nodiscard]] constexpr std::array<uint32_t, 256> make_crc32_table() noexcept {
  std::array<uint32_t, 256> tbl{};
  for (uint32_t n = 0; n < 256u; ++n) {
    uint32_t c = n;
    for (int k = 0; k < 8; ++k) {
      c = (c & 1u) ? (0xedb88320u ^ (c >> 1u)) : (c >> 1u);
    }
    tbl[n] = c;
  }
  return tbl;
}

[[nodiscard]] inline uint32_t crc32_ieee(const uint8_t* data, size_t len) noexcept {
  static constexpr std::array<uint32_t, 256> kTable = make_crc32_table();
  uint32_t crc = 0xffffffffu;
  for (size_t i = 0; i < len; ++i) {
    crc = kTable[(crc ^ data[i]) & 0xffu] ^ (crc >> 8u);
  }
  return crc ^ 0xffffffffu;
}

}  // namespace detail

struct ImageBuffer {
  uint32_t width{0};
  uint32_t height{0};
  std::vector<float> rgb_f32;  // [height, width, 3] in [0, 1]
};

[[nodiscard]] inline bool decode_png_rgb(std::span<const uint8_t> bytes,
                                         ImageBuffer& out,
                                         int& http_status,
                                         std::string& err) {
  out = ImageBuffer{};
  static constexpr uint8_t kPngSig[8] = {0x89u, 0x50u, 0x4eu, 0x47u, 0x0du, 0x0au, 0x1au, 0x0au};
  if (bytes.size() < 8u || std::memcmp(bytes.data(), kPngSig, 8u) != 0) {
    http_status = 400;
    err = "invalid PNG signature";
    return false;
  }

  bool seen_ihdr = false;
  bool seen_iend = false;
  uint32_t width = 0, height = 0;
  uint8_t bit_depth = 0, color_type = 0, comp = 0, filter = 0, interlace = 0;
  std::vector<uint8_t> palette;
  std::vector<uint8_t> idat;

  size_t pos = 8u;
  while (pos + 12u <= bytes.size()) {
    const uint32_t len = detail::read_be32(bytes.data() + pos);
    const uint8_t* ctype = bytes.data() + pos + 4u;
    pos += 8u;
    if (static_cast<size_t>(len) + 4u > bytes.size() - pos) {
      http_status = 400;
      err = "truncated PNG chunk";
      return false;
    }
    const uint8_t* cdata = bytes.data() + pos;
    const uint32_t expected_crc = detail::read_be32(cdata + len);
    const uint32_t actual_crc = detail::crc32_ieee(ctype, 4u + static_cast<size_t>(len));
    if (actual_crc != expected_crc) {
      http_status = 400;
      err = "PNG chunk CRC-32 mismatch";
      return false;
    }
    pos += static_cast<size_t>(len) + 4u;

    if (std::memcmp(ctype, "IHDR", 4) == 0) {
      if (seen_ihdr || len != 13u) {
        http_status = 400;
        err = "invalid PNG IHDR chunk";
        return false;
      }
      width = detail::read_be32(cdata);
      height = detail::read_be32(cdata + 4);
      bit_depth = cdata[8];
      color_type = cdata[9];
      comp = cdata[10];
      filter = cdata[11];
      interlace = cdata[12];
      seen_ihdr = true;
      if (width == 0 || height == 0 || width > kMaxImageDim || height > kMaxImageDim) {
        http_status = 400;
        err = "PNG image dimensions out of bounds (max 4096x4096)";
        return false;
      }
      if (comp != 0 || filter != 0 || (interlace != 0 && interlace != 1)) {
        http_status = 400;
        err = "unsupported PNG compression/filter/interlace mode";
        return false;
      }
      bool valid_bd = false;
      if (color_type == 0) valid_bd = (bit_depth == 1 || bit_depth == 2 || bit_depth == 4 || bit_depth == 8 || bit_depth == 16);
      else if (color_type == 2 || color_type == 4 || color_type == 6) valid_bd = (bit_depth == 8 || bit_depth == 16);
      else if (color_type == 3) valid_bd = (bit_depth == 1 || bit_depth == 2 || bit_depth == 4 || bit_depth == 8);
      if (!valid_bd) {
        http_status = 400;
        err = "unsupported PNG color_type / bit_depth";
        return false;
      }
    } else if (std::memcmp(ctype, "PLTE", 4) == 0) {
      if (!seen_ihdr || (len % 3u) != 0u || len > 768u) {
        http_status = 400;
        err = "invalid PNG PLTE chunk";
        return false;
      }
      palette.assign(cdata, cdata + len);
    } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
      if (!seen_ihdr) {
        http_status = 400;
        err = "PNG IDAT before IHDR";
        return false;
      }
      if (idat.size() + len > kMaxHttpMediaBytes) {
        http_status = 400;
        err = "PNG IDAT exceeds max_body_bytes";
        return false;
      }
      idat.insert(idat.end(), cdata, cdata + len);
    } else if (std::memcmp(ctype, "IEND", 4) == 0) {
      seen_iend = true;
      break;
    }
  }

  if (!seen_ihdr || !seen_iend || idat.empty()) {
    http_status = 400;
    err = "incomplete PNG stream";
    return false;
  }
  if (color_type == 3 && palette.empty()) {
    http_status = 400;
    err = "indexed PNG missing PLTE";
    return false;
  }

  const uint32_t samples_per_px =
      (color_type == 0 || color_type == 3) ? 1u
      : (color_type == 2)                  ? 3u
      : (color_type == 4)                  ? 2u
                                           : 4u;
  const uint32_t bits_per_px = samples_per_px * bit_depth;
  const size_t max_raw_bytes =
      static_cast<size_t>(height) * (1u + (static_cast<size_t>(width) * bits_per_px + 7u) / 8u) +
      static_cast<size_t>(height) * 8u + 64u;

  std::vector<uint8_t> raw;
  if (!detail::inflate_zlib(idat, raw, max_raw_bytes, err)) {
    http_status = 400;
    return false;
  }

  out.width = width;
  out.height = height;
  out.rgb_f32.assign(static_cast<size_t>(width) * height * 3u, 0.0f);

  auto emit_pass = [&](uint32_t x0, uint32_t y0, uint32_t dx, uint32_t dy,
                       uint32_t pw, uint32_t ph, const std::vector<uint8_t>& recon) -> bool {
    const size_t row_bytes = (static_cast<size_t>(pw) * bits_per_px + 7u) / 8u;
    for (uint32_t py = 0; py < ph; ++py) {
      const uint8_t* row = recon.data() + static_cast<size_t>(py) * row_bytes;
      const uint32_t dst_y = y0 + py * dy;
      for (uint32_t px = 0; px < pw; ++px) {
        const uint32_t dst_x = x0 + px * dx;
        float r = 0.0f, g = 0.0f, b = 0.0f;
        if (color_type == 0) {
          float v = 0.0f;
          if (bit_depth == 16) {
            v = static_cast<float>(detail::read_be16(row + px * 2u)) / 65535.0f;
          } else if (bit_depth == 8) {
            v = static_cast<float>(row[px]) / 255.0f;
          } else {
            const uint32_t ppb = 8u / bit_depth;
            const uint32_t shift = (ppb - 1u - (px % ppb)) * bit_depth;
            const uint32_t mask = (1u << bit_depth) - 1u;
            v = static_cast<float>((row[px / ppb] >> shift) & mask) / static_cast<float>(mask);
          }
          r = g = b = v;
        } else if (color_type == 2) {
          if (bit_depth == 16) {
            r = static_cast<float>(detail::read_be16(row + px * 6u + 0u)) / 65535.0f;
            g = static_cast<float>(detail::read_be16(row + px * 6u + 2u)) / 65535.0f;
            b = static_cast<float>(detail::read_be16(row + px * 6u + 4u)) / 65535.0f;
          } else {
            r = static_cast<float>(row[px * 3u + 0u]) / 255.0f;
            g = static_cast<float>(row[px * 3u + 1u]) / 255.0f;
            b = static_cast<float>(row[px * 3u + 2u]) / 255.0f;
          }
        } else if (color_type == 3) {
          uint32_t pidx = 0;
          if (bit_depth == 8) {
            pidx = row[px];
          } else {
            const uint32_t ppb = 8u / bit_depth;
            const uint32_t shift = (ppb - 1u - (px % ppb)) * bit_depth;
            const uint32_t mask = (1u << bit_depth) - 1u;
            pidx = (row[px / ppb] >> shift) & mask;
          }
          if (pidx * 3u + 2u >= palette.size()) {
            err = "PNG palette index out of range";
            return false;
          }
          r = static_cast<float>(palette[pidx * 3u + 0u]) / 255.0f;
          g = static_cast<float>(palette[pidx * 3u + 1u]) / 255.0f;
          b = static_cast<float>(palette[pidx * 3u + 2u]) / 255.0f;
        } else if (color_type == 4) {
          float v = 0.0f;
          if (bit_depth == 16) {
            v = static_cast<float>(detail::read_be16(row + px * 4u)) / 65535.0f;
          } else {
            v = static_cast<float>(row[px * 2u]) / 255.0f;
          }
          r = g = b = v;
        } else {
          if (bit_depth == 16) {
            r = static_cast<float>(detail::read_be16(row + px * 8u + 0u)) / 65535.0f;
            g = static_cast<float>(detail::read_be16(row + px * 8u + 2u)) / 65535.0f;
            b = static_cast<float>(detail::read_be16(row + px * 8u + 4u)) / 65535.0f;
          } else {
            r = static_cast<float>(row[px * 4u + 0u]) / 255.0f;
            g = static_cast<float>(row[px * 4u + 1u]) / 255.0f;
            b = static_cast<float>(row[px * 4u + 2u]) / 255.0f;
          }
        }
        const size_t dst_off = (static_cast<size_t>(dst_y) * width + dst_x) * 3u;
        out.rgb_f32[dst_off + 0u] = r;
        out.rgb_f32[dst_off + 1u] = g;
        out.rgb_f32[dst_off + 2u] = b;
      }
    }
    return true;
  };

  size_t raw_pos = 0;
  std::vector<uint8_t> recon;
  if (interlace == 0) {
    if (!detail::unfilter_png_pass(raw, raw_pos, width, height, color_type, bit_depth, recon, err) ||
        !emit_pass(0, 0, 1, 1, width, height, recon)) {
      http_status = 400;
      return false;
    }
  } else {
    static constexpr uint32_t kX0[7] = {0, 4, 0, 2, 0, 1, 0};
    static constexpr uint32_t kY0[7] = {0, 0, 4, 0, 2, 0, 1};
    static constexpr uint32_t kDX[7] = {8, 8, 4, 4, 2, 2, 1};
    static constexpr uint32_t kDY[7] = {8, 8, 8, 4, 4, 2, 2};
    for (int pass = 0; pass < 7; ++pass) {
      if (width <= kX0[pass] || height <= kY0[pass]) continue;
      const uint32_t pw = (width - kX0[pass] + kDX[pass] - 1u) / kDX[pass];
      const uint32_t ph = (height - kY0[pass] + kDY[pass] - 1u) / kDY[pass];
      if (!detail::unfilter_png_pass(raw, raw_pos, pw, ph, color_type, bit_depth, recon, err) ||
          !emit_pass(kX0[pass], kY0[pass], kDX[pass], kDY[pass], pw, ph, recon)) {
        http_status = 400;
        return false;
      }
    }
  }

  http_status = 200;
  return true;
}

[[nodiscard]] inline bool decode_rgb24(uint32_t width,
                                       uint32_t height,
                                       std::span<const uint8_t> bytes,
                                       ImageBuffer& out,
                                       int& http_status,
                                       std::string& err) {
  if (width == 0 || height == 0 || width > kMaxImageDim || height > kMaxImageDim) {
    http_status = 400;
    err = "rgb24 dimensions out of bounds (max 4096x4096)";
    return false;
  }
  const size_t expected = static_cast<size_t>(width) * height * 3u;
  if (bytes.size() != expected) {
    http_status = 400;
    err = "rgb24 byte length mismatch";
    return false;
  }
  out.width = width;
  out.height = height;
  out.rgb_f32.resize(expected);
  for (size_t i = 0; i < expected; ++i) {
    out.rgb_f32[i] = static_cast<float>(bytes[i]) / 255.0f;
  }
  http_status = 200;
  return true;
}

[[nodiscard]] inline bool decode_rgbf32(uint32_t width,
                                        uint32_t height,
                                        std::span<const uint8_t> bytes,
                                        ImageBuffer& out,
                                        int& http_status,
                                        std::string& err) {
  if (width == 0 || height == 0 || width > kMaxImageDim || height > kMaxImageDim) {
    http_status = 400;
    err = "rgbf32 dimensions out of bounds (max 4096x4096)";
    return false;
  }
  const size_t n_floats = static_cast<size_t>(width) * height * 3u;
  if (bytes.size() != n_floats * sizeof(float)) {
    http_status = 400;
    err = "rgbf32 byte length mismatch";
    return false;
  }
  out.width = width;
  out.height = height;
  out.rgb_f32.resize(n_floats);
  for (size_t i = 0; i < n_floats; ++i) {
    const uint32_t raw_bits = detail::read_le32(bytes.data() + i * 4u);
    const float v = std::bit_cast<float>(raw_bits);
    if (!std::isfinite(v)) {
      http_status = 400;
      err = "rgbf32 contains non-finite value";
      return false;
    }
    out.rgb_f32[i] = std::clamp(v, 0.0f, 1.0f);
  }
  http_status = 200;
  return true;
}

// ---------------------------------------------------------------------------
// Clean-Room Image Resize & Patchify (Gemma 4 Vision Frontend)
// ---------------------------------------------------------------------------

enum class ResizeInterpolation : uint8_t {
  Bilinear = 0,
  Bicubic = 1,
};

enum class AspectBucketPolicy : uint8_t {
  AspectPreservingFloor = 0,  // floor(ideal / 48) * 48 (matches HF aspect_ratio_preserving_resize)
  BestFitMaxTokens = 1,       // searches (gw, gh) <= target_output_length maximizing coverage
};

struct VisionPreprocConfig {
  uint32_t patch_size{kVisionPatchSize};
  uint32_t pooling_kernel_size{kVisionPoolKernel};
  uint32_t target_output_length{kVisionDefaultOutputLength};
  ResizeInterpolation interpolation{ResizeInterpolation::Bicubic};
  AspectBucketPolicy bucket_policy{AspectBucketPolicy::AspectPreservingFloor};
  bool antialias{true};
  bool pad_to_max_patches{true};

  [[nodiscard]] std::array<uint8_t, 32> sha256() const noexcept {
    Sha256Hasher h;
    h.update_u32_le(kPreprocVersion);
    h.update_u32_le(patch_size);
    h.update_u32_le(pooling_kernel_size);
    h.update_u32_le(target_output_length);
    h.update_u8(static_cast<uint8_t>(interpolation));
    h.update_u8(static_cast<uint8_t>(bucket_policy));
    h.update_u8(antialias ? 1u : 0u);
    h.update_u8(pad_to_max_patches ? 1u : 0u);
    return h.finalize();
  }
};

struct MediaInputPayload {
  MediaKind kind{MediaKind::Image};
  std::string format;  // "png" | "rgb24" | "rgbf32" | "wav" | "pcm_f32" | "auto"
  std::vector<uint8_t> bytes;
  uint32_t width{0};
  uint32_t height{0};
  uint32_t sample_rate{kAudioSampleRate};
};

struct PreprocessedImage {
  std::vector<float> patch_pixels;   // [num_patches, patch_size * patch_size * 3]
  std::vector<int32_t> pos_x;        // [num_patches] (-1 for padding)
  std::vector<int32_t> pos_y;        // [num_patches] (-1 for padding)
  uint32_t num_patches{0};           // total patches passed to vision encoder
  uint32_t num_valid_patches{0};     // (grid_w * k) * (grid_h * k)
  uint32_t output_length{280};       // num_patches / (k * k)
  uint32_t num_soft_tokens{0};       // grid_w * grid_h (actual non-pad soft tokens)
  uint32_t grid_w{0};
  uint32_t grid_h{0};
  std::array<uint8_t, 32> content_sha256{};
  std::array<uint8_t, 32> preproc_params_sha256{};
  uint64_t preproc_params_hash{0};
};

namespace detail {

[[nodiscard]] inline float bicubic_weight(float x) noexcept {
  const float ax = std::abs(x);
  constexpr float a = -0.5f;  // Catmull-Rom / Keys cubic matching PIL BICUBIC
  if (ax < 1.0f) {
    return ((a + 2.0f) * ax - (a + 3.0f)) * ax * ax + 1.0f;
  }
  if (ax < 2.0f) {
    return (((a * ax - 5.0f * a) * ax + 8.0f * a) * ax - 4.0f * a);
  }
  return 0.0f;
}

[[nodiscard]] inline float bilinear_weight(float x) noexcept {
  const float ax = std::abs(x);
  return (ax < 1.0f) ? (1.0f - ax) : 0.0f;
}

inline void resize_rgb_image(const ImageBuffer& src,
                             uint32_t dst_w,
                             uint32_t dst_h,
                             ResizeInterpolation interp,
                             bool antialias,
                             std::vector<float>& dst_rgb) {
  if (src.width == dst_w && src.height == dst_h) {
    dst_rgb = src.rgb_f32;
    return;
  }
  const float scale_x = static_cast<float>(src.width) / static_cast<float>(dst_w);
  const float scale_y = static_cast<float>(src.height) / static_cast<float>(dst_h);
  const float base_support = (interp == ResizeInterpolation::Bicubic) ? 2.0f : 1.0f;
  const float filter_scale_x = (antialias && scale_x > 1.0f) ? scale_x : 1.0f;
  const float filter_scale_y = (antialias && scale_y > 1.0f) ? scale_y : 1.0f;
  const float support_x = base_support * filter_scale_x;
  const float support_y = base_support * filter_scale_y;

  // Separable 2-pass resize: horizontal into tmp [src.height, dst_w, 3], then vertical.
  std::vector<float> tmp(static_cast<size_t>(src.height) * dst_w * 3u, 0.0f);
  std::vector<float> weights;

  for (uint32_t dx = 0; dx < dst_w; ++dx) {
    const float center = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
    const int x_min = std::max(0, static_cast<int>(std::floor(center - support_x)));
    const int x_max = std::min(static_cast<int>(src.width) - 1,
                               static_cast<int>(std::ceil(center + support_x)));
    const size_t span = static_cast<size_t>(std::max(0, x_max - x_min + 1));
    weights.resize(span);
    float wsum = 0.0f;
    for (int sx = x_min; sx <= x_max; ++sx) {
      const float arg = (static_cast<float>(sx) - center) / filter_scale_x;
      const float w = (interp == ResizeInterpolation::Bicubic) ? bicubic_weight(arg)
                                                               : bilinear_weight(arg);
      weights[static_cast<size_t>(sx - x_min)] = w;
      wsum += w;
    }
    const float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 0.0f;
    for (uint32_t sy = 0; sy < src.height; ++sy) {
      float r = 0.0f, g = 0.0f, b = 0.0f;
      const size_t srow = static_cast<size_t>(sy) * src.width * 3u;
      for (int sx = x_min; sx <= x_max; ++sx) {
        const float w = weights[static_cast<size_t>(sx - x_min)] * inv_w;
        const size_t idx = srow + static_cast<size_t>(sx) * 3u;
        r += src.rgb_f32[idx + 0u] * w;
        g += src.rgb_f32[idx + 1u] * w;
        b += src.rgb_f32[idx + 2u] * w;
      }
      const size_t tidx = (static_cast<size_t>(sy) * dst_w + dx) * 3u;
      tmp[tidx + 0u] = r;
      tmp[tidx + 1u] = g;
      tmp[tidx + 2u] = b;
    }
  }

  dst_rgb.resize(static_cast<size_t>(dst_h) * dst_w * 3u);
  for (uint32_t dy = 0; dy < dst_h; ++dy) {
    const float center = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
    const int y_min = std::max(0, static_cast<int>(std::floor(center - support_y)));
    const int y_max = std::min(static_cast<int>(src.height) - 1,
                               static_cast<int>(std::ceil(center + support_y)));
    const size_t span = static_cast<size_t>(std::max(0, y_max - y_min + 1));
    weights.resize(span);
    float wsum = 0.0f;
    for (int sy = y_min; sy <= y_max; ++sy) {
      const float arg = (static_cast<float>(sy) - center) / filter_scale_y;
      const float w = (interp == ResizeInterpolation::Bicubic) ? bicubic_weight(arg)
                                                               : bilinear_weight(arg);
      weights[static_cast<size_t>(sy - y_min)] = w;
      wsum += w;
    }
    const float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 0.0f;
    for (uint32_t dx = 0; dx < dst_w; ++dx) {
      float r = 0.0f, g = 0.0f, b = 0.0f;
      for (int sy = y_min; sy <= y_max; ++sy) {
        const float w = weights[static_cast<size_t>(sy - y_min)] * inv_w;
        const size_t tidx = (static_cast<size_t>(sy) * dst_w + dx) * 3u;
        r += tmp[tidx + 0u] * w;
        g += tmp[tidx + 1u] * w;
        b += tmp[tidx + 2u] * w;
      }
      const size_t didx = (static_cast<size_t>(dy) * dst_w + dx) * 3u;
      dst_rgb[didx + 0u] = std::clamp(r, 0.0f, 1.0f);
      dst_rgb[didx + 1u] = std::clamp(g, 0.0f, 1.0f);
      dst_rgb[didx + 2u] = std::clamp(b, 0.0f, 1.0f);
    }
  }
}

inline void compute_aspect_grid(uint32_t src_w,
                                uint32_t src_h,
                                const VisionPreprocConfig& cfg,
                                uint32_t& out_gw,
                                uint32_t& out_gh) noexcept {
  const double budget = static_cast<double>(cfg.target_output_length);
  const double ratio = static_cast<double>(src_w) / static_cast<double>(src_h);
  const double ideal_gw = std::sqrt(budget * ratio);
  const double ideal_gh = std::sqrt(budget / ratio);

  if (cfg.bucket_policy == AspectBucketPolicy::AspectPreservingFloor) {
    uint32_t gw = std::max<uint32_t>(1u, static_cast<uint32_t>(std::floor(ideal_gw + 1e-6)));
    uint32_t gh = std::max<uint32_t>(1u, static_cast<uint32_t>(std::floor(ideal_gh + 1e-6)));
    while (gw * gh > cfg.target_output_length) {
      if (gw >= gh && gw > 1u) --gw;
      else if (gh > 1u) --gh;
      else break;
    }
    out_gw = gw;
    out_gh = gh;
    return;
  }

  uint32_t best_gw = 1u;
  uint32_t best_gh = 1u;
  uint32_t best_prod = 0u;
  double best_dist = std::numeric_limits<double>::infinity();
  for (uint32_t gh = 1u; gh <= cfg.target_output_length; ++gh) {
    const uint32_t gw = std::min(cfg.target_output_length / gh, cfg.target_output_length);
    if (gw == 0u) continue;
    const uint32_t prod = gw * gh;
    const double dist = std::abs(std::log((static_cast<double>(gw) / gh) / ratio));
    if (prod > best_prod || (prod == best_prod && dist < best_dist)) {
      best_prod = prod;
      best_dist = dist;
      best_gw = gw;
      best_gh = gh;
    }
  }
  out_gw = best_gw;
  out_gh = best_gh;
}

}  // namespace detail

[[nodiscard]] inline bool preprocess_image_buffer(const ImageBuffer& img,
                                                  const std::array<uint8_t, 32>& content_sha256,
                                                  const VisionPreprocConfig& cfg,
                                                  PreprocessedImage& out,
                                                  int& http_status,
                                                  std::string& err) {
  out = PreprocessedImage{};
  if (img.width == 0 || img.height == 0 || img.width > kMaxImageDim || img.height > kMaxImageDim) {
    http_status = 400;
    err = "image dimensions out of bounds (max 4096x4096)";
    return false;
  }
  if (cfg.patch_size == 0 || cfg.pooling_kernel_size == 0 || cfg.target_output_length == 0) {
    http_status = 400;
    err = "invalid vision preprocessing config";
    return false;
  }

  uint32_t gw = 0, gh = 0;
  detail::compute_aspect_grid(img.width, img.height, cfg, gw, gh);
  const uint32_t pW = gw * cfg.pooling_kernel_size;
  const uint32_t pH = gh * cfg.pooling_kernel_size;
  const uint32_t dst_w = pW * cfg.patch_size;
  const uint32_t dst_h = pH * cfg.patch_size;

  std::vector<float> resized_rgb;
  detail::resize_rgb_image(img, dst_w, dst_h, cfg.interpolation, cfg.antialias, resized_rgb);

  const uint32_t k2 = cfg.pooling_kernel_size * cfg.pooling_kernel_size;
  const uint32_t valid_patches = pW * pH;
  const uint32_t max_patches = cfg.target_output_length * k2;
  const uint32_t total_patches = cfg.pad_to_max_patches ? max_patches : valid_patches;
  const uint32_t patch_dim = cfg.patch_size * cfg.patch_size * 3u;

  out.grid_w = gw;
  out.grid_h = gh;
  out.num_valid_patches = valid_patches;
  out.num_patches = total_patches;
  out.output_length = total_patches / k2;
  out.num_soft_tokens = gw * gh;
  out.content_sha256 = content_sha256;
  out.preproc_params_sha256 = cfg.sha256();
  out.preproc_params_hash = digest_prefix_u64(out.preproc_params_sha256);

  out.patch_pixels.assign(static_cast<size_t>(total_patches) * patch_dim, 0.0f);
  out.pos_x.assign(total_patches, -1);
  out.pos_y.assign(total_patches, -1);

  // [pH, pW, C] patchify with [dy, dx, c] internal flatten and (x, y) position IDs.
  for (uint32_t py = 0; py < pH; ++py) {
    for (uint32_t px = 0; px < pW; ++px) {
      const uint32_t patch_idx = py * pW + px;
      out.pos_x[patch_idx] = static_cast<int32_t>(px);
      out.pos_y[patch_idx] = static_cast<int32_t>(py);
      float* dst_patch = out.patch_pixels.data() + static_cast<size_t>(patch_idx) * patch_dim;
      for (uint32_t dy = 0; dy < cfg.patch_size; ++dy) {
        const uint32_t sy = py * cfg.patch_size + dy;
        for (uint32_t dx = 0; dx < cfg.patch_size; ++dx) {
          const uint32_t sx = px * cfg.patch_size + dx;
          const size_t src_off = (static_cast<size_t>(sy) * dst_w + sx) * 3u;
          const size_t loc = (static_cast<size_t>(dy) * cfg.patch_size + dx) * 3u;
          dst_patch[loc + 0u] = resized_rgb[src_off + 0u];
          dst_patch[loc + 1u] = resized_rgb[src_off + 1u];
          dst_patch[loc + 2u] = resized_rgb[src_off + 2u];
        }
      }
    }
  }

  http_status = 200;
  return true;
}

[[nodiscard]] inline bool preprocess_image(const MediaInputPayload& in,
                                           PreprocessedImage& out,
                                           int& http_status,
                                           std::string& err,
                                           uint32_t target_output_length = kVisionDefaultOutputLength,
                                           const VisionPreprocConfig& base_cfg = VisionPreprocConfig{}) {
  if (in.kind != MediaKind::Image) {
    http_status = 400;
    err = "MediaInputPayload kind is not Image";
    return false;
  }
  if (in.bytes.empty()) {
    http_status = 400;
    err = "empty image payload";
    return false;
  }
  if (in.bytes.size() > kMaxHttpMediaBytes) {
    http_status = 400;
    err = "image payload exceeds max_body_bytes";
    return false;
  }

  const std::string fmt = detail::ascii_lower(in.format);
  if (fmt == "jpeg" || fmt == "jpg" || fmt == "webp" || fmt == "gif" ||
      fmt == "bmp" || fmt == "tiff" || fmt == "heic" || fmt == "avif") {
    http_status = 400;
    err = "Unsupported Media Codec: " + fmt;
    return false;
  }

  // Sniff magic bytes for known unsupported encoded formats.
  if (fmt.empty() || fmt == "auto" || fmt == "png") {
    if (in.bytes.size() >= 3u && in.bytes[0] == 0xffu && in.bytes[1] == 0xd8u && in.bytes[2] == 0xffu) {
      http_status = 400;
      err = "Unsupported Media Codec: jpeg";
      return false;
    }
    if (in.bytes.size() >= 12u && std::memcmp(in.bytes.data(), "RIFF", 4) == 0 &&
        std::memcmp(in.bytes.data() + 8, "WEBP", 4) == 0) {
      http_status = 400;
      err = "Unsupported Media Codec: webp";
      return false;
    }
    if (in.bytes.size() >= 6u &&
        (std::memcmp(in.bytes.data(), "GIF87a", 6) == 0 ||
         std::memcmp(in.bytes.data(), "GIF89a", 6) == 0)) {
      http_status = 400;
      err = "Unsupported Media Codec: gif";
      return false;
    }
  }

  ImageBuffer img;
  if (fmt == "rgb24") {
    if (!decode_rgb24(in.width, in.height, in.bytes, img, http_status, err)) return false;
  } else if (fmt == "rgbf32") {
    if (!decode_rgbf32(in.width, in.height, in.bytes, img, http_status, err)) return false;
  } else if (fmt == "png" || fmt == "auto" || fmt.empty()) {
    if (!decode_png_rgb(in.bytes, img, http_status, err)) return false;
  } else {
    http_status = 400;
    err = "Unsupported Media Codec: " + fmt;
    return false;
  }

  VisionPreprocConfig cfg = base_cfg;
  cfg.target_output_length = target_output_length;
  // Include input dimensions & format? No, content_sha256 already captures raw media bytes;
  // for raw rgb24/rgbf32 include width/height in content hash so 2x4 != 4x2!
  Sha256Hasher content_h;
  content_h.update(in.bytes);
  if (fmt == "rgb24" || fmt == "rgbf32") {
    content_h.update_u32_le(in.width);
    content_h.update_u32_le(in.height);
    content_h.update_str(fmt);
  }
  const auto content_sha = content_h.finalize();
  return preprocess_image_buffer(img, content_sha, cfg, out, http_status, err);
}

// ---------------------------------------------------------------------------
// Clean-Room WAV Decoder, 16 kHz Resampler, Hann STFT & 128-bin Log-Mel
// ---------------------------------------------------------------------------

struct AudioBuffer {
  uint32_t sample_rate{kAudioSampleRate};
  std::vector<float> mono_f32;
};

struct AudioPreprocConfig {
  uint32_t target_sample_rate{kAudioSampleRate};
  uint32_t n_fft{512u};
  uint32_t win_length{320u};   // 20 ms @ 16 kHz
  uint32_t hop_length{160u};   // 10 ms @ 16 kHz
  uint32_t n_mels{kAudioNumMelBins};
  uint32_t max_frames{kMaxAudioFrames};
  float preemphasis{0.0f};
  float f_min{125.0f};
  float f_max{7500.0f};
  float log_floor{1e-6f};
  bool periodic_hann{true};
  bool center{false};
  bool power_spectrum{false};  // false = magnitude, true = squared magnitude
  bool htk_mel{true};
  bool cmvn{false};

  [[nodiscard]] std::array<uint8_t, 32> sha256() const noexcept {
    Sha256Hasher h;
    h.update_u32_le(kPreprocVersion);
    h.update_u32_le(target_sample_rate);
    h.update_u32_le(n_fft);
    h.update_u32_le(win_length);
    h.update_u32_le(hop_length);
    h.update_u32_le(n_mels);
    h.update_u32_le(max_frames);
    h.update_f32_le(preemphasis);
    h.update_f32_le(f_min);
    h.update_f32_le(f_max);
    h.update_f32_le(log_floor);
    h.update_u8(periodic_hann ? 1u : 0u);
    h.update_u8(center ? 1u : 0u);
    h.update_u8(power_spectrum ? 1u : 0u);
    h.update_u8(htk_mel ? 1u : 0u);
    h.update_u8(cmvn ? 1u : 0u);
    return h.finalize();
  }
};

struct PreprocessedAudio {
  std::vector<float> mel_features;   // [num_frames, 128]
  std::vector<uint8_t> feature_mask; // [num_frames], 1 = valid, 0 = padding
  uint32_t num_frames{0};            // total frames (valid + padding)
  uint32_t num_valid_frames{0};      // count of mask == 1 frames
  uint32_t num_tokens{0};            // valid soft tokens after mask[::2][::2] striding
  std::array<uint8_t, 32> content_sha256{};
  std::array<uint8_t, 32> preproc_params_sha256{};
  uint64_t preproc_params_hash{0};
};

// SubsampleConvProjection applies stride-2 twice: mask1 = mask[::2], mask2 = mask1[::2] = mask[::4].
// Audio soft-token count MUST be computed from valid masked frames, not padded length.
[[nodiscard]] inline uint32_t count_valid_audio_soft_tokens(std::span<const uint8_t> feature_mask) noexcept {
  uint32_t valid = 0u;
  for (size_t t = 0; t < feature_mask.size(); t += 4u) {
    if (feature_mask[t] != 0u) ++valid;
  }
  return valid;
}

[[nodiscard]] inline bool decode_wav(std::span<const uint8_t> bytes,
                                     AudioBuffer& out,
                                     int& http_status,
                                     std::string& err) {
  out = AudioBuffer{};
  if (bytes.size() < 44u) {
    http_status = 400;
    err = "WAV payload too short";
    return false;
  }
  if (std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
      std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
    http_status = 400;
    err = "invalid WAV RIFF/WAVE header";
    return false;
  }

  bool has_fmt = false;
  bool has_data = false;
  uint16_t audio_fmt = 0;
  uint16_t channels = 0;
  uint32_t sample_rate = 0;
  uint16_t bits_per_sample = 0;
  std::span<const uint8_t> pcm_data;

  size_t pos = 12u;
  while (pos + 8u <= bytes.size()) {
    const uint8_t* id = bytes.data() + pos;
    const uint32_t chunk_sz = detail::read_le32(bytes.data() + pos + 4u);
    pos += 8u;
    if (chunk_sz > bytes.size() - pos) {
      http_status = 400;
      err = "truncated WAV subchunk";
      return false;
    }
    if (std::memcmp(id, "fmt ", 4) == 0) {
      if (chunk_sz < 16u) {
        http_status = 400;
        err = "invalid WAV fmt subchunk";
        return false;
      }
      audio_fmt = detail::read_le16(bytes.data() + pos + 0u);
      channels = detail::read_le16(bytes.data() + pos + 2u);
      sample_rate = detail::read_le32(bytes.data() + pos + 4u);
      bits_per_sample = detail::read_le16(bytes.data() + pos + 14u);
      has_fmt = true;
    } else if (std::memcmp(id, "data", 4) == 0) {
      pcm_data = bytes.subspan(pos, chunk_sz);
      has_data = true;
    }
    pos += chunk_sz + (chunk_sz & 1u);
  }

  if (!has_fmt || !has_data) {
    http_status = 400;
    err = "WAV missing fmt or data chunk";
    return false;
  }
  if ((audio_fmt != 1u && audio_fmt != 3u) ||
      (audio_fmt == 1u && bits_per_sample != 16u) ||
      (audio_fmt == 3u && bits_per_sample != 32u)) {
    http_status = 400;
    err = "Unsupported Media Codec: WAV format must be PCM16 or IEEE F32";
    return false;
  }
  if (channels == 0 || channels > 8u || sample_rate < 4000u || sample_rate > 192000u) {
    http_status = 400;
    err = "unsupported WAV channel count or sample rate";
    return false;
  }

  const size_t bytes_per_sample = bits_per_sample / 8u;
  const size_t frame_bytes = static_cast<size_t>(channels) * bytes_per_sample;
  if (frame_bytes == 0 || (pcm_data.size() % frame_bytes) != 0u) {
    http_status = 400;
    err = "corrupt WAV data length";
    return false;
  }
  const size_t num_frames = pcm_data.size() / frame_bytes;
  if (num_frames == 0) {
    http_status = 400;
    err = "empty WAV audio";
    return false;
  }
  // Reject durations > 16 s upfront before resampling.
  if (num_frames > static_cast<size_t>(sample_rate) * 16u) {
    http_status = 400;
    err = "audio duration exceeds 1500 mel frame bound";
    return false;
  }

  out.sample_rate = sample_rate;
  out.mono_f32.resize(num_frames);
  const float inv_ch = 1.0f / static_cast<float>(channels);
  for (size_t i = 0; i < num_frames; ++i) {
    float sum = 0.0f;
    const uint8_t* frame = pcm_data.data() + i * frame_bytes;
    for (uint16_t c = 0; c < channels; ++c) {
      if (audio_fmt == 1u) {
        const int16_t s = static_cast<int16_t>(detail::read_le16(frame + c * 2u));
        sum += static_cast<float>(s) / 32768.0f;
      } else {
        const float s = std::bit_cast<float>(detail::read_le32(frame + c * 4u));
        sum += std::isfinite(s) ? s : 0.0f;
      }
    }
    out.mono_f32[i] = sum * inv_ch;
  }

  http_status = 200;
  return true;
}

namespace detail {

[[nodiscard]] inline std::vector<float> resample_lanczos3(std::span<const float> src,
                                                          uint32_t src_rate,
                                                          uint32_t dst_rate) {
  if (src_rate == dst_rate || src.empty()) {
    return std::vector<float>(src.begin(), src.end());
  }
  const double ratio = static_cast<double>(dst_rate) / static_cast<double>(src_rate);
  const size_t dst_len = std::max<size_t>(1u, static_cast<size_t>(std::llround(src.size() * ratio)));
  std::vector<float> dst(dst_len, 0.0f);
  constexpr double kPi = 3.14159265358979323846;
  constexpr int kA = 3;
  const double filter_scale = (ratio < 1.0) ? (1.0 / ratio) : 1.0;
  const double support = static_cast<double>(kA) * filter_scale;

  auto sinc = [&](double x) noexcept -> double {
    if (std::abs(x) < 1e-12) return 1.0;
    const double px = kPi * x;
    return std::sin(px) / px;
  };

  for (size_t i = 0; i < dst_len; ++i) {
    const double center = static_cast<double>(i) / ratio;
    const int k_min = std::max(0, static_cast<int>(std::floor(center - support)));
    const int k_max = std::min(static_cast<int>(src.size()) - 1,
                               static_cast<int>(std::ceil(center + support)));
    double acc = 0.0;
    double wsum = 0.0;
    for (int k = k_min; k <= k_max; ++k) {
      const double d = (static_cast<double>(k) - center) / filter_scale;
      if (std::abs(d) >= static_cast<double>(kA)) continue;
      const double w = sinc(d) * sinc(d / static_cast<double>(kA));
      acc += static_cast<double>(src[static_cast<size_t>(k)]) * w;
      wsum += w;
    }
    dst[i] = (wsum > 1e-12) ? static_cast<float>(acc / wsum) : 0.0f;
  }
  return dst;
}

// Clean-room in-place radix-2 Cooley-Tukey FFT on power-of-2 length N.
inline void fft_radix2_real_to_mag2(std::span<const float> windowed,
                                    uint32_t n_fft,
                                    std::vector<float>& real,
                                    std::vector<float>& imag,
                                    std::vector<float>& spec_out,
                                    bool power_spectrum) {
  real.assign(n_fft, 0.0f);
  imag.assign(n_fft, 0.0f);
  const size_t copy_n = std::min<size_t>(windowed.size(), n_fft);
  for (size_t i = 0; i < copy_n; ++i) real[i] = windowed[i];

  // Bit-reversal permutation.
  for (uint32_t i = 1, j = 0; i < n_fft; ++i) {
    uint32_t bit = n_fft >> 1u;
    while (j & bit) {
      j ^= bit;
      bit >>= 1u;
    }
    j ^= bit;
    if (i < j) {
      std::swap(real[i], real[j]);
      std::swap(imag[i], imag[j]);
    }
  }

  constexpr double kTwoPi = 6.28318530717958647692;
  for (uint32_t len = 2u; len <= n_fft; len <<= 1u) {
    const double ang = -kTwoPi / static_cast<double>(len);
    const float wlen_r = static_cast<float>(std::cos(ang));
    const float wlen_i = static_cast<float>(std::sin(ang));
    for (uint32_t i = 0; i < n_fft; i += len) {
      float wr = 1.0f;
      float wi = 0.0f;
      const uint32_t half = len >> 1u;
      for (uint32_t j = 0; j < half; ++j) {
        const float ur = real[i + j];
        const float ui = imag[i + j];
        const float vr = real[i + j + half] * wr - imag[i + j + half] * wi;
        const float vi = real[i + j + half] * wi + imag[i + j + half] * wr;
        real[i + j] = ur + vr;
        imag[i + j] = ui + vi;
        real[i + j + half] = ur - vr;
        imag[i + j + half] = ui - vi;
        const float next_wr = wr * wlen_r - wi * wlen_i;
        wi = wr * wlen_i + wi * wlen_r;
        wr = next_wr;
      }
    }
  }

  const uint32_t n_bins = n_fft / 2u + 1u;
  spec_out.resize(n_bins);
  for (uint32_t k = 0; k < n_bins; ++k) {
    const float p2 = real[k] * real[k] + imag[k] * imag[k];
    spec_out[k] = power_spectrum ? p2 : std::sqrt(p2);
  }
}

[[nodiscard]] inline double hz_to_mel(double hz, bool htk) noexcept {
  if (htk) {
    return 2595.0 * std::log10(1.0 + hz / 700.0);
  }
  constexpr double f_sp = 200.0 / 3.0;
  constexpr double min_log_hz = 1000.0;
  constexpr double min_log_mel = min_log_hz / f_sp;
  const double logstep = std::log(6.4) / 27.0;
  return (hz >= min_log_hz) ? (min_log_mel + std::log(hz / min_log_hz) / logstep) : (hz / f_sp);
}

[[nodiscard]] inline double mel_to_hz(double mel, bool htk) noexcept {
  if (htk) {
    return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
  }
  constexpr double f_sp = 200.0 / 3.0;
  constexpr double min_log_hz = 1000.0;
  constexpr double min_log_mel = min_log_hz / f_sp;
  const double logstep = std::log(6.4) / 27.0;
  return (mel >= min_log_mel) ? (min_log_hz * std::exp(logstep * (mel - min_log_mel))) : (f_sp * mel);
}

}  // namespace detail

[[nodiscard]] inline bool preprocess_audio_buffer(const AudioBuffer& audio,
                                                  const std::array<uint8_t, 32>& content_sha256,
                                                  const AudioPreprocConfig& cfg,
                                                  PreprocessedAudio& out,
                                                  int& http_status,
                                                  std::string& err) {
  out = PreprocessedAudio{};
  if (audio.mono_f32.empty() || cfg.n_fft == 0 || (cfg.n_fft & (cfg.n_fft - 1u)) != 0u ||
      cfg.win_length == 0 || cfg.hop_length == 0 || cfg.win_length > cfg.n_fft ||
      cfg.n_mels == 0) {
    http_status = 400;
    err = "invalid audio buffer or STFT parameters";
    return false;
  }

  std::vector<float> wave = detail::resample_lanczos3(
      audio.mono_f32, audio.sample_rate, cfg.target_sample_rate);

  if (cfg.preemphasis > 0.0f && wave.size() > 1u) {
    for (size_t i = wave.size() - 1u; i >= 1u; --i) {
      wave[i] -= cfg.preemphasis * wave[i - 1u];
    }
    wave[0] -= cfg.preemphasis * wave[0];
  }

  std::vector<float> padded;
  if (cfg.center) {
    const size_t pad = cfg.n_fft / 2u;
    padded.assign(pad, 0.0f);
    padded.insert(padded.end(), wave.begin(), wave.end());
    padded.resize(padded.size() + pad, 0.0f);
  } else {
    padded = std::move(wave);
    if (padded.size() < cfg.win_length) {
      padded.resize(cfg.win_length, 0.0f);
    }
  }

  const uint32_t frame_win = cfg.center ? cfg.n_fft : cfg.win_length;
  if (padded.size() < frame_win) {
    padded.resize(frame_win, 0.0f);
  }
  const uint32_t num_frames =
      static_cast<uint32_t>((padded.size() - frame_win) / cfg.hop_length + 1u);
  if (num_frames == 0 || num_frames > cfg.max_frames) {
    http_status = 400;
    err = "audio mel frames exceed maximum (" + std::to_string(num_frames) + " > " +
          std::to_string(cfg.max_frames) + ")";
    return false;
  }

  // Hann window.
  std::vector<float> window(cfg.win_length, 0.0f);
  constexpr double kTwoPi = 6.28318530717958647692;
  const double denom = cfg.periodic_hann ? static_cast<double>(cfg.win_length)
                                         : static_cast<double>(std::max<uint32_t>(1u, cfg.win_length - 1u));
  for (uint32_t i = 0; i < cfg.win_length; ++i) {
    window[i] = static_cast<float>(0.5 - 0.5 * std::cos(kTwoPi * static_cast<double>(i) / denom));
  }

  // Mel filterbank [n_mels, n_bins].
  const uint32_t n_bins = cfg.n_fft / 2u + 1u;
  const double mel_min = detail::hz_to_mel(cfg.f_min, cfg.htk_mel);
  const double mel_max = detail::hz_to_mel(
      std::min<double>(cfg.f_max, 0.5 * cfg.target_sample_rate), cfg.htk_mel);
  std::vector<double> bin_freqs(n_bins);
  for (uint32_t k = 0; k < n_bins; ++k) {
    bin_freqs[k] = static_cast<double>(k) * static_cast<double>(cfg.target_sample_rate) /
                   static_cast<double>(cfg.n_fft);
  }
  std::vector<double> mel_hz(cfg.n_mels + 2u);
  for (uint32_t m = 0; m < cfg.n_mels + 2u; ++m) {
    const double mel_val = mel_min + (mel_max - mel_min) * static_cast<double>(m) /
                                         static_cast<double>(cfg.n_mels + 1u);
    mel_hz[m] = detail::mel_to_hz(mel_val, cfg.htk_mel);
  }

  std::vector<float> fb(static_cast<size_t>(cfg.n_mels) * n_bins, 0.0f);
  for (uint32_t m = 0; m < cfg.n_mels; ++m) {
    const double f_left = mel_hz[m];
    const double f_center = mel_hz[m + 1u];
    const double f_right = mel_hz[m + 2u];
    const double enorm = cfg.htk_mel ? 1.0 : (2.0 / std::max(1e-12, f_right - f_left));
    for (uint32_t k = 0; k < n_bins; ++k) {
      const double f = bin_freqs[k];
      double w = 0.0;
      if (f >= f_left && f <= f_center && f_center > f_left) {
        w = (f - f_left) / (f_center - f_left);
      } else if (f > f_center && f <= f_right && f_right > f_center) {
        w = (f_right - f) / (f_right - f_center);
      }
      fb[static_cast<size_t>(m) * n_bins + k] = static_cast<float>(w * enorm);
    }
  }

  out.num_frames = num_frames;
  out.num_valid_frames = num_frames;
  out.feature_mask.assign(num_frames, 1u);
  out.num_tokens = count_valid_audio_soft_tokens(out.feature_mask);
  out.content_sha256 = content_sha256;
  out.preproc_params_sha256 = cfg.sha256();
  out.preproc_params_hash = digest_prefix_u64(out.preproc_params_sha256);
  out.mel_features.resize(static_cast<size_t>(num_frames) * cfg.n_mels);

  std::vector<float> win_buf(cfg.n_fft, 0.0f);
  std::vector<float> fft_re;
  std::vector<float> fft_im;
  std::vector<float> spec;
  const uint32_t pad_left = cfg.center ? (cfg.n_fft - cfg.win_length) / 2u : 0u;

  for (uint32_t t = 0; t < num_frames; ++t) {
    const size_t start = static_cast<size_t>(t) * cfg.hop_length;
    std::fill(win_buf.begin(), win_buf.end(), 0.0f);
    for (uint32_t i = 0; i < cfg.win_length; ++i) {
      win_buf[i] = padded[start + pad_left + i] * window[i];
    }
    detail::fft_radix2_real_to_mag2(win_buf, cfg.n_fft, fft_re, fft_im, spec, cfg.power_spectrum);
    float* dst_row = out.mel_features.data() + static_cast<size_t>(t) * cfg.n_mels;
    for (uint32_t m = 0; m < cfg.n_mels; ++m) {
      const float* fb_row = fb.data() + static_cast<size_t>(m) * n_bins;
      float acc = 0.0f;
      for (uint32_t k = 0; k < n_bins; ++k) {
        acc += fb_row[k] * spec[k];
      }
      dst_row[m] = std::log(std::max(acc, cfg.log_floor));
    }
  }

  if (cfg.cmvn && num_frames > 0u) {
    for (uint32_t m = 0; m < cfg.n_mels; ++m) {
      double sum = 0.0;
      for (uint32_t t = 0; t < num_frames; ++t) {
        sum += out.mel_features[static_cast<size_t>(t) * cfg.n_mels + m];
      }
      const double mean = sum / static_cast<double>(num_frames);
      double var = 0.0;
      for (uint32_t t = 0; t < num_frames; ++t) {
        const double d = out.mel_features[static_cast<size_t>(t) * cfg.n_mels + m] - mean;
        var += d * d;
      }
      const double inv_std = 1.0 / std::sqrt(var / static_cast<double>(num_frames) + 1e-6);
      for (uint32_t t = 0; t < num_frames; ++t) {
        float& cell = out.mel_features[static_cast<size_t>(t) * cfg.n_mels + m];
        cell = static_cast<float>((cell - mean) * inv_std);
      }
    }
  }

  http_status = 200;
  return true;
}

[[nodiscard]] inline bool preprocess_audio(const MediaInputPayload& in,
                                           PreprocessedAudio& out,
                                           int& http_status,
                                           std::string& err,
                                           const AudioPreprocConfig& cfg = AudioPreprocConfig{}) {
  if (in.kind != MediaKind::Audio) {
    http_status = 400;
    err = "MediaInputPayload kind is not Audio";
    return false;
  }
  if (in.bytes.empty()) {
    http_status = 400;
    err = "empty audio payload";
    return false;
  }
  if (in.bytes.size() > kMaxHttpMediaBytes) {
    http_status = 400;
    err = "audio payload exceeds max_body_bytes";
    return false;
  }

  const std::string fmt = detail::ascii_lower(in.format);
  if (fmt == "mp3" || fmt == "ogg" || fmt == "opus" || fmt == "flac" ||
      fmt == "aac" || fmt == "m4a" || fmt == "webm") {
    http_status = 400;
    err = "Unsupported Media Codec: " + fmt;
    return false;
  }

  if (fmt.empty() || fmt == "auto" || fmt == "wav") {
    if (in.bytes.size() >= 4u &&
        (std::memcmp(in.bytes.data(), "OggS", 4) == 0 ||
         std::memcmp(in.bytes.data(), "fLaC", 4) == 0 ||
         std::memcmp(in.bytes.data(), "ID3", 3) == 0)) {
      http_status = 400;
      err = "Unsupported Media Codec";
      return false;
    }
    if (in.bytes.size() >= 2u && in.bytes[0] == 0xffu && (in.bytes[1] & 0xe0u) == 0xe0u) {
      http_status = 400;
      err = "Unsupported Media Codec: mp3/aac";
      return false;
    }
  }

  AudioBuffer audio;
  if (fmt == "pcm_f32") {
    if ((in.bytes.size() % sizeof(float)) != 0u || in.sample_rate < 4000u || in.sample_rate > 192000u) {
      http_status = 400;
      err = "invalid pcm_f32 audio length or sample_rate";
      return false;
    }
    const size_t n = in.bytes.size() / sizeof(float);
    if (n > static_cast<size_t>(in.sample_rate) * 16u) {
      http_status = 400;
      err = "audio duration exceeds 1500 mel frame bound";
      return false;
    }
    audio.sample_rate = in.sample_rate;
    audio.mono_f32.resize(n);
    for (size_t i = 0; i < n; ++i) {
      const float v = std::bit_cast<float>(detail::read_le32(in.bytes.data() + i * 4u));
      if (!std::isfinite(v)) {
        http_status = 400;
        err = "pcm_f32 contains non-finite sample";
        return false;
      }
      audio.mono_f32[i] = v;
    }
  } else if (fmt == "wav" || fmt == "auto" || fmt.empty()) {
    if (!decode_wav(in.bytes, audio, http_status, err)) return false;
  } else {
    http_status = 400;
    err = "Unsupported Media Codec: " + fmt;
    return false;
  }

  Sha256Hasher content_h;
  content_h.update(in.bytes);
  if (fmt == "pcm_f32") {
    content_h.update_u32_le(in.sample_rate);
    content_h.update_str(fmt);
  }
  const auto content_sha = content_h.finalize();
  return preprocess_audio_buffer(audio, content_sha, cfg, out, http_status, err);
}

}  // namespace kps::keel::gemma4
