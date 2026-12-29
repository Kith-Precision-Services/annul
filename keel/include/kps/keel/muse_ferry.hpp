// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
//
// Clean-room USB4 / TCP-IPv6 disaggregated KV Vault and 13-Layer NoPE Split-KV
// transport ("Annul Ferry") for Muse-Glimmer-1.5 engines.
//
// Architecture:
//   - ANFY v1 framed dual-lane POSIX socket multiplexer:
//       * Lane P0 (low-latency control + 13-layer NoPE Split-KV attention partials)
//       * Lane P1 (64 KiB TSO-safe chunked bulk KV snapshot / standby streaming)
//   - Per-frame 64-bit XXH64 integrity verification + HMAC-SHA256 salted tenant
//     namespace isolation (zero cross-tenant prefix leakage).
//   - Cross-ISA byte-exact BlendQ (TQ8 K / TQ4 V / FP16 SWA / TQ4 DFlash-2) slab
//     preservation and online-softmax partial attention (O_rem_rot, m_rem, l_rem)
//     directly compatible with k_muse_gqa16_flash_reduce_gate_meta.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>
#define ANNUL_FERRY_HAS_POSIX_SOCKETS 1
#else
#define ANNUL_FERRY_HAS_POSIX_SOCKETS 0
#endif

namespace kps::keel::muse_ferry {

inline constexpr uint32_t kFerryMagic = 0x59464E41u;  // "ANFY" little-endian
inline constexpr uint16_t kFerryVersion = 1u;
inline constexpr uint32_t kFerryChunkBytes = 65536u;  // 64 KiB TSO-safe frame bound
inline constexpr uint32_t kFerryMaxControlBytes = 64u << 20;
inline constexpr uint64_t kFerryMaxSlabBytes = 16ull << 30;

enum class FerryPrio : uint8_t {
  P0_SplitKv = 0,
  P1_VaultBulk = 1,
  P2_Control = 2,
};

enum class FerryOp : uint8_t {
  Ping = 1,
  Pong = 2,
  GetStats = 3,
  StatsResp = 4,
  PutSnapshot = 5,
  PutSnapshotResp = 6,
  MatchPrefix = 7,
  MatchPrefixResp = 8,
  GetSnapshot = 9,
  GetSnapshotResp = 10,
  DropSnapshot = 11,
  DropSnapshotResp = 12,
  MountSplitKv = 13,
  MountSplitKvResp = 14,
  EvalSplitKvNope = 15,
  EvalSplitKvNopeResp = 16,
  DropSplitKv = 17,
  DropSplitKvResp = 18,
  Auth = 19,
  AuthResp = 20,
  ErrorResp = 255,
};

enum class FerryKvMode : uint8_t {
  Fp16 = 0,
  Tq4 = 1,
  Tq8 = 2,
};

#pragma pack(push, 1)
struct FerryFrameHdr {
  uint32_t magic = kFerryMagic;
  uint16_t version = kFerryVersion;
  uint8_t prio = 0;
  uint8_t op = 0;
  uint32_t flags = 0;
  uint32_t stream_id = 0;
  uint64_t payload_len = 0;
  uint64_t xxh64 = 0;
};
#pragma pack(pop)
static_assert(sizeof(FerryFrameHdr) == 32, "FerryFrameHdr must be 32 bytes");

using FerryDigest256 = std::array<uint8_t, 32>;

// ---------------------------------------------------------------------------
// Clean-room XXH64 (64-bit non-cryptographic frame integrity hash)
// ---------------------------------------------------------------------------
[[nodiscard]] inline uint64_t ferry_rotl64(uint64_t x, int r) noexcept {
  return (x << r) | (x >> (64 - r));
}

[[nodiscard]] inline uint64_t ferry_read_le64(const uint8_t* p) noexcept {
  uint64_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

[[nodiscard]] inline uint32_t ferry_read_le32(const uint8_t* p) noexcept {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

[[nodiscard]] inline uint64_t ferry_xxh64(const void* data, size_t len, uint64_t seed = 0x4B50534645525259ull) noexcept {
  constexpr uint64_t P1 = 11400714785074694791ull;
  constexpr uint64_t P2 = 14029467366897019727ull;
  constexpr uint64_t P3 = 1609587929392839161ull;
  constexpr uint64_t P4 = 9650029242287828579ull;
  constexpr uint64_t P5 = 2870177450012600261ull;

  auto round = [&](uint64_t acc, uint64_t input) noexcept -> uint64_t {
    acc += input * P2;
    acc = ferry_rotl64(acc, 31);
    acc *= P1;
    return acc;
  };
  auto merge_round = [&](uint64_t acc, uint64_t val) noexcept -> uint64_t {
    val = round(0, val);
    acc ^= val;
    acc = acc * P1 + P4;
    return acc;
  };

  if (len == 0u || data == nullptr) {
    uint64_t h64 = seed + P5;
    h64 ^= h64 >> 33;
    h64 *= P2;
    h64 ^= h64 >> 29;
    h64 *= P3;
    h64 ^= h64 >> 32;
    return h64;
  }

  const auto* p = static_cast<const uint8_t*>(data);
  const uint8_t* const b_end = p + len;
  uint64_t h64 = 0;

  if (len >= 32u) {
    const uint8_t* const limit = b_end - 32u;
    uint64_t v1 = seed + P1 + P2;
    uint64_t v2 = seed + P2;
    uint64_t v3 = seed + 0;
    uint64_t v4 = seed - P1;
    do {
      v1 = round(v1, ferry_read_le64(p));      p += 8;
      v2 = round(v2, ferry_read_le64(p));      p += 8;
      v3 = round(v3, ferry_read_le64(p));      p += 8;
      v4 = round(v4, ferry_read_le64(p));      p += 8;
    } while (p <= limit);

    h64 = ferry_rotl64(v1, 1) + ferry_rotl64(v2, 7) + ferry_rotl64(v3, 12) + ferry_rotl64(v4, 18);
    h64 = merge_round(h64, v1);
    h64 = merge_round(h64, v2);
    h64 = merge_round(h64, v3);
    h64 = merge_round(h64, v4);
  } else {
    h64 = seed + P5;
  }

  h64 += static_cast<uint64_t>(len);
  while (p + 8 <= b_end) {
    const uint64_t k1 = round(0, ferry_read_le64(p));
    h64 ^= k1;
    h64 = ferry_rotl64(h64, 27) * P1 + P4;
    p += 8;
  }
  if (p + 4 <= b_end) {
    h64 ^= static_cast<uint64_t>(ferry_read_le32(p)) * P1;
    h64 = ferry_rotl64(h64, 23) * P2 + P3;
    p += 4;
  }
  while (p < b_end) {
    h64 ^= static_cast<uint64_t>(*p) * P5;
    h64 = ferry_rotl64(h64, 11) * P1;
    ++p;
  }

  h64 ^= h64 >> 33;
  h64 *= P2;
  h64 ^= h64 >> 29;
  h64 *= P3;
  h64 ^= h64 >> 32;
  return h64;
}

// ---------------------------------------------------------------------------
// Clean-room FIPS 180-4 SHA-256 & RFC 2104 HMAC-SHA256 for tenant isolation
// ---------------------------------------------------------------------------
class FerrySha256 {
 public:
  FerrySha256() noexcept { reset(); }

  void reset() noexcept {
    state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    bit_len_ = 0;
    buf_len_ = 0;
  }

  void update(const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
      buf_[buf_len_++] = p[i];
      if (buf_len_ == 64u) {
        transform(buf_.data());
        bit_len_ += 512ull;
        buf_len_ = 0;
      }
    }
  }

  [[nodiscard]] FerryDigest256 finalize() noexcept {
    const uint64_t total_bits = bit_len_ + static_cast<uint64_t>(buf_len_) * 8ull;
    buf_[buf_len_++] = 0x80u;
    if (buf_len_ > 56u) {
      while (buf_len_ < 64u) buf_[buf_len_++] = 0u;
      transform(buf_.data());
      buf_len_ = 0;
    }
    while (buf_len_ < 56u) buf_[buf_len_++] = 0u;
    for (int i = 7; i >= 0; --i) {
      buf_[buf_len_++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFFu);
    }
    transform(buf_.data());

    FerryDigest256 out{};
    for (size_t i = 0; i < 8u; ++i) {
      out[i * 4 + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFu);
      out[i * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFu);
      out[i * 4 + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFu);
      out[i * 4 + 3] = static_cast<uint8_t>(state_[i] & 0xFFu);
    }
    return out;
  }

 private:
  static constexpr uint32_t rotr32(uint32_t x, int n) noexcept {
    return (x >> n) | (x << (32 - n));
  }

  void transform(const uint8_t block[64]) noexcept {
    static constexpr std::array<uint32_t, 64> K = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
             (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
             static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t temp1 = h + S1 + ch + K[static_cast<size_t>(i)] + w[i];
      const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t temp2 = S0 + maj;
      h = g; g = f; f = e; e = d + temp1;
      d = c; c = b; b = a; a = temp1 + temp2;
    }
    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
  }

  std::array<uint32_t, 8> state_{};
  std::array<uint8_t, 64> buf_{};
  uint64_t bit_len_ = 0;
  size_t buf_len_ = 0;
};

[[nodiscard]] inline FerryDigest256 ferry_hmac_sha256(
    std::string_view key, std::span<const uint8_t> msg) noexcept {
  std::array<uint8_t, 64> k_pad{};
  if (key.size() > 64u) {
    FerrySha256 kh;
    kh.update(key.data(), key.size());
    const auto kd = kh.finalize();
    std::memcpy(k_pad.data(), kd.data(), kd.size());
  } else if (!key.empty()) {
    std::memcpy(k_pad.data(), key.data(), key.size());
  }

  std::array<uint8_t, 64> i_pad{};
  std::array<uint8_t, 64> o_pad{};
  for (size_t i = 0; i < 64u; ++i) {
    i_pad[i] = static_cast<uint8_t>(k_pad[i] ^ 0x36u);
    o_pad[i] = static_cast<uint8_t>(k_pad[i] ^ 0x5Cu);
  }

  FerrySha256 inner;
  inner.update(i_pad.data(), i_pad.size());
  if (!msg.empty()) inner.update(msg.data(), msg.size());
  const auto inner_d = inner.finalize();

  FerrySha256 outer;
  outer.update(o_pad.data(), o_pad.size());
  outer.update(inner_d.data(), inner_d.size());
  return outer.finalize();
}

// Builds a salted namespace tag combining tenant_salt, model/KV geometry signature,
// and the slot's page_mark so multi-tenant callers cannot collide or probe prefixes.
[[nodiscard]] inline FerryDigest256 make_namespace_tag(
    std::string_view tenant_salt,
    uint64_t arch_geom_sig,
    int32_t page_mark) noexcept {
  std::array<uint8_t, 16> raw{};
  std::memcpy(raw.data() + 0, &arch_geom_sig, sizeof(uint64_t));
  std::memcpy(raw.data() + 8, &page_mark, sizeof(int32_t));
  const uint32_t tag_ver = 0x414E4631u;
  std::memcpy(raw.data() + 12, &tag_ver, sizeof(uint32_t));
  return ferry_hmac_sha256(tenant_salt, raw);
}

// ---------------------------------------------------------------------------
// Portable IEEE-754 FP16 <-> FP32 helpers + TQ4 centroid LUT
// ---------------------------------------------------------------------------
[[nodiscard]] inline float ferry_f16_to_f32(uint16_t h) noexcept {
#if defined(__ARM_NEON)
  __fp16 fh;
  std::memcpy(&fh, &h, sizeof(uint16_t));
  return static_cast<float>(fh);
#else
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      uint32_t m = mant;
      uint32_t e = 127u - 15u + 1u;
      while ((m & 0x0400u) == 0u) {
        m <<= 1u;
        --e;
      }
      m &= 0x03FFu;
      out = sign | (e << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(float));
  return f;
#endif
}

[[nodiscard]] inline uint16_t ferry_f32_to_f16(float f) noexcept {
#if defined(__ARM_NEON)
  const __fp16 fh = static_cast<__fp16>(f);
  uint16_t h = 0;
  std::memcpy(&h, &fh, sizeof(uint16_t));
  return h;
#else
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(uint32_t));
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x00800000u;
    const int32_t shift = 14 - exp;
    const uint32_t half_bit = 1u << (shift - 1);
    const uint32_t sticky = (mant & (half_bit - 1u)) != 0u ? 1u : 0u;
    uint32_t h_mant = mant >> shift;
    if ((mant & half_bit) != 0u && (sticky != 0u || (h_mant & 1u) != 0u)) ++h_mant;
    return static_cast<uint16_t>(sign | h_mant);
  }
  if (exp >= 31) {
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  const uint32_t round_bit = 0x00001000u;
  if ((mant & round_bit) != 0u && ((mant & (round_bit - 1u)) != 0u || ((mant >> 13) & 1u) != 0u)) {
    mant += 0x00002000u;
    if ((mant & 0x00800000u) != 0u) {
      mant = 0u;
      ++exp;
      if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
#endif
}

inline constexpr std::array<float, 16> kFerryTq4Centroids = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f,
};

// ---------------------------------------------------------------------------
// Wire Payload Descriptors
// ---------------------------------------------------------------------------
#pragma pack(push, 1)
struct FerrySnapshotWireMeta {
  FerryDigest256 ns_tag{};
  uint64_t snap_uid = 0;       // 0 on PutSnapshot -> assigned by Hub
  uint64_t head_hash = 0;
  uint64_t arch_geom_sig = 0;
  int32_t n_tokens = 0;
  int32_t full_tokens = 0;
  int32_t swa_start = 0;
  int32_t swa_count = 0;
  int32_t df_start = 0;
  int32_t df_count = 0;
  int32_t max_written_pos = 0;
  int32_t swa_from = 0;
  int32_t df_ctx_pos = 0;
  int32_t df_from = 0;
  int32_t page_mark = 0;
  int32_t asked_rows = 0;
  uint8_t has_df = 0;
  uint8_t is_standby = 0;
  uint8_t full_lo_k_mode = static_cast<uint8_t>(FerryKvMode::Tq8);
  uint8_t full_lo_v_mode = static_cast<uint8_t>(FerryKvMode::Tq4);
  int32_t n_heads = 32;
  int32_t n_kv_heads = 2;
  int32_t head_dim = 128;
  int32_t swa_window = 2048;
  int32_t df_swa_window = 512;
  int32_t full_lo_layers = 0;
  int32_t full_hi_layers = 0;
  int32_t swa_layers = 0;
  int32_t df_layers = 0;
  uint32_t full_lo_k_rb = 0;
  uint32_t full_lo_v_rb = 0;
  uint32_t full_hi_k_rb = 0;
  uint32_t full_hi_v_rb = 0;
  uint32_t swa_rb = 0;
  uint32_t df_rb = 0;
  // Optional turn_mark ring backup + per-snapshot Hub TTL
  uint8_t has_turn_mark = 0;
  uint8_t reserved_pad[3]{};
  uint32_t ttl_s = 0;          // 0 = Hub LRU only; >0 = expire after ttl_s seconds idle
  int32_t mark_asked_rows = 0;
  uint64_t mark_words_hash = 0;
  int32_t mark_swa_start = 0;
  int32_t mark_swa_count = 0;
  int32_t mark_df_start = 0;
  int32_t mark_df_count = 0;
  // Exact byte lengths of the 12 trailing slabs
  uint64_t full_k_bytes = 0;
  uint64_t full_v_bytes = 0;
  uint64_t full_hi_k_bytes = 0;
  uint64_t full_hi_v_bytes = 0;
  uint64_t swa_k_bytes = 0;
  uint64_t swa_v_bytes = 0;
  uint64_t df_k_bytes = 0;
  uint64_t df_v_bytes = 0;
  uint64_t mark_swa_k_bytes = 0;
  uint64_t mark_swa_v_bytes = 0;
  uint64_t mark_df_k_bytes = 0;
  uint64_t mark_df_v_bytes = 0;
};

struct FerryMatchReqHdr {
  FerryDigest256 ns_tag{};
  uint64_t head_hash = 0;
  uint64_t arch_geom_sig = 0;
  int32_t n_tokens = 0;
  uint8_t allow_standby = 1;
  uint8_t reserved[3]{};
};

struct FerryMatchRespHdr {
  uint64_t snap_uid = 0;        // 0 = miss
  int32_t matched_tokens = 0;   // common prefix length (< prompt len)
  int32_t snap_total_tokens = 0;
  uint8_t is_standby = 0;
  uint8_t has_df = 0;
  uint8_t has_turn_mark = 0;
  uint8_t reserved = 0;
  int32_t swa_start = 0;
  int32_t swa_count = 0;
  int32_t df_start = 0;
  int32_t df_count = 0;
  int32_t max_written_pos = 0;
  int32_t swa_from = 0;
  int32_t df_ctx_pos = 0;
  int32_t df_from = 0;
  int32_t page_mark = 0;
  int32_t asked_rows = 0;
  int32_t mark_asked_rows = 0;
  uint64_t mark_words_hash = 0;
  int32_t mark_swa_start = 0;
  int32_t mark_swa_count = 0;
  int32_t mark_df_start = 0;
  int32_t mark_df_count = 0;
};

struct FerryGetReqHdr {
  FerryDigest256 ns_tag{};
  uint64_t snap_uid = 0;
  int32_t want_full_tokens = 0;  // <= meta.full_tokens (partial prefix slice supported!)
  uint8_t want_rings = 1;
  uint8_t want_df = 1;
  uint8_t want_turn_mark = 1;
  uint8_t reserved = 0;
};

struct FerryMountSplitKvHdr {
  FerryDigest256 ns_tag{};
  uint64_t session_uid = 0;      // 0 = allocate new session, >0 = replace/update
  uint64_t from_snap_uid = 0;    // >0 = zero-upload mount directly from Vault snapshot!
  int32_t n_layers = 0;          // e.g. 13 NoPE full-attention layers
  int32_t n_tokens = 0;          // T_cut tokens in [0, T_cut)
  int32_t n_heads = 32;
  int32_t n_kv_heads = 2;
  int32_t head_dim = 128;
  uint8_t k_mode = static_cast<uint8_t>(FerryKvMode::Tq8);
  uint8_t v_mode = static_cast<uint8_t>(FerryKvMode::Tq4);
  uint8_t reserved[2]{};
  uint32_t k_row_bytes = 0;
  uint32_t v_row_bytes = 0;
  uint64_t k_slab_bytes = 0;     // 0 when from_snap_uid > 0
  uint64_t v_slab_bytes = 0;     // 0 when from_snap_uid > 0
};

struct FerryMountSplitKvResp {
  uint64_t session_uid = 0;
  int32_t mounted_tokens = 0;
  int32_t n_layers = 0;
};

struct FerryEvalSplitKvReqHdr {
  FerryDigest256 ns_tag{};
  uint64_t session_uid = 0;
  int32_t full_layer_idx = 0;    // 0 .. n_layers-1 (e.g. 0..12)
  int32_t t_end = 0;             // evaluate [0, t_end), <= mounted_tokens
  int32_t M = 1;                 // query rows (1 for decode, up to 64 for DFlash-2 tree verify)
  int32_t n_heads = 32;
  int32_t head_dim = 128;
  uint8_t q_is_fp16 = 1;         // 1 = Q_rot packed FP16 [M, n_heads, head_dim], 0 = FP32
  uint8_t reserved[3]{};
};

struct FerryEvalSplitKvRespHdr {
  uint64_t session_uid = 0;
  int32_t full_layer_idx = 0;
  int32_t M = 0;
  int32_t n_heads = 0;
  int32_t head_dim = 0;
  double compute_us = 0.0;
  // Followed by:
  //   float o_rem[M * n_heads * head_dim]  (unnormalized FWHT-rotated partial sum)
  //   float m_rem[M * n_heads]             (natural-log max score)
  //   float l_rem[M * n_heads]             (sum exp(score - m_rem))
};

struct FerryHubStatsWire {
  uint64_t max_vault_bytes = 0;
  uint64_t used_vault_bytes = 0;
  uint64_t active_snapshots = 0;
  uint64_t active_split_sessions = 0;
  uint64_t total_puts = 0;
  uint64_t total_gets = 0;
  uint64_t total_hits = 0;
  uint64_t total_misses = 0;
  uint64_t total_evictions = 0;
  uint64_t total_split_evals = 0;
  uint64_t bytes_rx = 0;
  uint64_t bytes_tx = 0;
  double last_split_eval_us = 0.0;
  uint32_t worker_threads = 0;
  uint32_t active_connections = 0;
};
#pragma pack(pop)

// ---------------------------------------------------------------------------
// Overflow-Safe Arithmetic, Bounds Validation & Auth Helpers
// ---------------------------------------------------------------------------
[[nodiscard]] constexpr bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a > std::numeric_limits<uint64_t>::max() - b) return false;
  out = a + b;
  return true;
}

[[nodiscard]] constexpr bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
  out = a * b;
  return true;
}

[[nodiscard]] constexpr uint32_t min_kv_row_bytes(FerryKvMode mode, int32_t n_kv_heads) noexcept {
  if (n_kv_heads <= 0) return 0u;
  const uint64_t h = static_cast<uint64_t>(n_kv_heads);
  switch (mode) {
    case FerryKvMode::Tq8: return static_cast<uint32_t>(h * 130u);
    case FerryKvMode::Tq4: return static_cast<uint32_t>(h * 66u);
    case FerryKvMode::Fp16: return static_cast<uint32_t>(h * 256u);
  }
  return 0u;
}

[[nodiscard]] inline bool validate_slab_bytes(
    int32_t layers,
    int32_t rows,
    uint32_t row_bytes,
    uint64_t slab_bytes,
    std::string_view label,
    std::string& err) {
  if (layers < 0 || rows < 0) {
    err = std::string(label) + ": negative layer/row count";
    return false;
  }
  uint64_t lr = 0u;
  uint64_t need = 0u;
  if (!checked_mul_u64(static_cast<uint64_t>(layers), static_cast<uint64_t>(rows), lr) ||
      !checked_mul_u64(lr, static_cast<uint64_t>(row_bytes), need)) {
    err = std::string(label) + ": slab dimension overflow";
    return false;
  }
  if (slab_bytes != need) {
    err = std::string(label) + ": slab byte count mismatch vs layers * rows * row_bytes";
    return false;
  }
  return true;
}

[[nodiscard]] inline bool validate_snapshot_meta(
    const FerrySnapshotWireMeta& m, uint64_t& out_total_slab_bytes, std::string& err) {
  if (m.n_tokens <= 0 || m.n_tokens > 2097152) {
    err = "PutSnapshot n_tokens out of bounds";
    return false;
  }
  if (m.full_tokens < 0 || m.full_tokens > m.n_tokens) {
    err = "PutSnapshot full_tokens out of bounds";
    return false;
  }
  if (m.swa_start < 0 || m.swa_count < 0 || m.df_start < 0 || m.df_count < 0 ||
      m.mark_asked_rows < 0 || m.mark_swa_start < 0 || m.mark_swa_count < 0 ||
      m.mark_df_start < 0 || m.mark_df_count < 0) {
    err = "PutSnapshot negative ring/mark count";
    return false;
  }
  if (m.n_kv_heads <= 0 || m.n_heads <= 0 || (m.n_heads % m.n_kv_heads) != 0 || m.head_dim != 128) {
    err = "PutSnapshot invalid head geometry";
    return false;
  }
  if (m.full_lo_layers < 0 || m.full_hi_layers < 0 || m.swa_layers < 0 || m.df_layers < 0) {
    err = "PutSnapshot negative layer count";
    return false;
  }
  if (m.full_lo_k_mode > static_cast<uint8_t>(FerryKvMode::Tq8) ||
      m.full_lo_v_mode > static_cast<uint8_t>(FerryKvMode::Tq8)) {
    err = "PutSnapshot invalid KV mode";
    return false;
  }

  if (!validate_slab_bytes(m.full_lo_layers, m.full_tokens, m.full_lo_k_rb, m.full_k_bytes, "full_k", err) ||
      !validate_slab_bytes(m.full_lo_layers, m.full_tokens, m.full_lo_v_rb, m.full_v_bytes, "full_v", err) ||
      !validate_slab_bytes(m.full_hi_layers, m.full_tokens, m.full_hi_k_rb, m.full_hi_k_bytes, "full_hi_k", err) ||
      !validate_slab_bytes(m.full_hi_layers, m.full_tokens, m.full_hi_v_rb, m.full_hi_v_bytes, "full_hi_v", err) ||
      !validate_slab_bytes(m.swa_layers, m.swa_count, m.swa_rb, m.swa_k_bytes, "swa_k", err) ||
      !validate_slab_bytes(m.swa_layers, m.swa_count, m.swa_rb, m.swa_v_bytes, "swa_v", err) ||
      !validate_slab_bytes(m.df_layers, m.df_count, m.df_rb, m.df_k_bytes, "df_k", err) ||
      !validate_slab_bytes(m.df_layers, m.df_count, m.df_rb, m.df_v_bytes, "df_v", err)) {
    return false;
  }

  if (m.has_turn_mark != 0u) {
    if (!validate_slab_bytes(m.swa_layers, m.mark_swa_count, m.swa_rb, m.mark_swa_k_bytes, "mark_swa_k", err) ||
        !validate_slab_bytes(m.swa_layers, m.mark_swa_count, m.swa_rb, m.mark_swa_v_bytes, "mark_swa_v", err) ||
        !validate_slab_bytes(m.df_layers, m.mark_df_count, m.df_rb, m.mark_df_k_bytes, "mark_df_k", err) ||
        !validate_slab_bytes(m.df_layers, m.mark_df_count, m.df_rb, m.mark_df_v_bytes, "mark_df_v", err)) {
      return false;
    }
  } else if (m.mark_swa_k_bytes != 0u || m.mark_swa_v_bytes != 0u ||
             m.mark_df_k_bytes != 0u || m.mark_df_v_bytes != 0u) {
    err = "PutSnapshot non-zero turn_mark slab bytes when has_turn_mark==0";
    return false;
  }

  const uint64_t slabs[12] = {
      m.full_k_bytes, m.full_v_bytes, m.full_hi_k_bytes, m.full_hi_v_bytes,
      m.swa_k_bytes, m.swa_v_bytes, m.df_k_bytes, m.df_v_bytes,
      m.mark_swa_k_bytes, m.mark_swa_v_bytes, m.mark_df_k_bytes, m.mark_df_v_bytes,
  };
  uint64_t sum = 0u;
  for (uint64_t s : slabs) {
    if (!checked_add_u64(sum, s, sum)) {
      err = "PutSnapshot slab sum overflow";
      return false;
    }
  }
  uint64_t total_check = 0u;
  const uint64_t tok_bytes = static_cast<uint64_t>(m.n_tokens) * sizeof(int32_t);
  if (!checked_add_u64(sum, tok_bytes, total_check) || sum > kFerryMaxSlabBytes || total_check > kFerryMaxSlabBytes) {
    err = "PutSnapshot slab size exceeds 16 GiB safety limit";
    return false;
  }
  out_total_slab_bytes = sum;
  return true;
}

[[nodiscard]] inline bool validate_split_kv_hdr(
    const FerryMountSplitKvHdr& h, bool check_slabs, uint64_t& out_total_slab_bytes, std::string& err) {
  out_total_slab_bytes = 0u;
  if (h.n_tokens <= 0 || h.n_tokens > 2097152) {
    err = "MountSplitKv n_tokens out of bounds";
    return false;
  }
  if (!check_slabs) {
    if (h.k_slab_bytes != 0u || h.v_slab_bytes != 0u) {
      err = "MountSplitKv from_snap_uid must have zero slab bytes";
      return false;
    }
    return true;
  }
  if (h.n_layers <= 0 || h.n_layers > 1024) {
    err = "MountSplitKv n_layers out of bounds";
    return false;
  }
  if (h.n_kv_heads <= 0 || h.n_heads <= 0 || (h.n_heads % h.n_kv_heads) != 0 || h.head_dim != 128) {
    err = "MountSplitKv invalid head geometry";
    return false;
  }
  if (h.k_mode > static_cast<uint8_t>(FerryKvMode::Tq8) ||
      h.v_mode > static_cast<uint8_t>(FerryKvMode::Tq8)) {
    err = "MountSplitKv invalid KV mode";
    return false;
  }
  if (h.k_row_bytes < min_kv_row_bytes(static_cast<FerryKvMode>(h.k_mode), h.n_kv_heads) ||
      h.v_row_bytes < min_kv_row_bytes(static_cast<FerryKvMode>(h.v_mode), h.n_kv_heads)) {
    err = "MountSplitKv row_bytes smaller than head geometry requires";
    return false;
  }
  if (!validate_slab_bytes(h.n_layers, h.n_tokens, h.k_row_bytes, h.k_slab_bytes, "MountSplitKv k_slab", err) ||
      !validate_slab_bytes(h.n_layers, h.n_tokens, h.v_row_bytes, h.v_slab_bytes, "MountSplitKv v_slab", err)) {
    return false;
  }
  uint64_t sum = 0u;
  if (!checked_add_u64(h.k_slab_bytes, h.v_slab_bytes, sum) || sum > kFerryMaxSlabBytes) {
    err = "MountSplitKv slab size exceeds safety limit";
    return false;
  }
  out_total_slab_bytes = sum;
  return true;
}

[[nodiscard]] inline bool ferry_constant_time_eq(const uint8_t* a, const uint8_t* b, size_t n) noexcept {
  uint8_t diff = 0u;
  for (size_t i = 0; i < n; ++i) diff |= static_cast<uint8_t>(a[i] ^ b[i]);
  return diff == 0u;
}

[[nodiscard]] inline std::string_view ferry_trim_ws(std::string_view sv) noexcept {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1);
  }
  return sv;
}

[[nodiscard]] inline std::vector<std::string> ferry_split_csv(std::string_view csv) {
  std::vector<std::string> out;
  size_t start = 0;
  while (start <= csv.size()) {
    const size_t comma = csv.find(',', start);
    const std::string_view tok = ferry_trim_ws(
        (comma == std::string_view::npos) ? csv.substr(start) : csv.substr(start, comma - start));
    if (!tok.empty()) out.emplace_back(tok);
    if (comma == std::string_view::npos) break;
    start = comma + 1;
  }
  return out;
}

[[nodiscard]] inline FerryDigest256 ferry_auth_mac(
    std::string_view key,
    std::string_view domain,
    const FerryDigest256& client_nonce,
    const FerryDigest256& server_nonce) noexcept {
  std::array<uint8_t, 80> msg{};
  const size_t dlen = std::min(domain.size(), size_t{16});
  if (dlen > 0u) std::memcpy(msg.data(), domain.data(), dlen);
  std::memcpy(msg.data() + dlen, client_nonce.data(), 32u);
  std::memcpy(msg.data() + dlen + 32u, server_nonce.data(), 32u);
  return ferry_hmac_sha256(key, std::span<const uint8_t>(msg.data(), dlen + 64u));
}

[[nodiscard]] inline bool ferry_read_auth_key_file(
    std::string_view path, std::string& out_key, std::string& err) {
  std::ifstream ifs(std::string(path), std::ios::binary);
  if (!ifs.is_open()) {
    err = std::string("failed to open ferry auth key file: ") + std::string(path);
    return false;
  }
  std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  while (!content.empty() && (content.back() == '\r' || content.back() == '\n')) content.pop_back();
  if (content.empty()) {
    err = std::string("ferry auth key file is empty: ") + std::string(path);
    return false;
  }
  out_key = std::move(content);
  return true;
}

[[nodiscard]] inline FerryDigest256 ferry_random_nonce256() noexcept {
  FerryDigest256 out{};
#if ANNUL_FERRY_HAS_POSIX_SOCKETS
  const int urfd = ::open("/dev/urandom", O_RDONLY);
  if (urfd >= 0) {
    size_t got = 0;
    while (got < out.size()) {
      const ssize_t n = ::read(urfd, out.data() + got, out.size() - got);
      if (n <= 0) {
        if (n < 0 && errno == EINTR) continue;
        break;
      }
      got += static_cast<size_t>(n);
    }
    ::close(urfd);
    if (got == out.size()) return out;
  }
#endif
  std::random_device rd;
  FerrySha256 sha;
  for (int i = 0; i < 8; ++i) {
    const uint32_t r = rd();
    sha.update(&r, sizeof(r));
  }
  const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
  sha.update(&now, sizeof(now));
  const uintptr_t addr = reinterpret_cast<uintptr_t>(&out);
  sha.update(&addr, sizeof(addr));
  return sha.finalize();
}

// ---------------------------------------------------------------------------
// Scatter-Gather Framed Socket I/O (64 KiB chunking + XXH64 verification)
// ---------------------------------------------------------------------------
struct FerryConstSpan {
  const void* ptr = nullptr;
  size_t len = 0;
};

struct FerryMutSpan {
  void* ptr = nullptr;
  size_t len = 0;
};

#if ANNUL_FERRY_HAS_POSIX_SOCKETS

inline void ferry_close_fd(int& fd) noexcept {
  if (fd >= 0) {
    ::close(fd);
    fd = -1;
  }
}

inline void ferry_configure_socket(int fd, bool bulk_lane, int timeout_ms = 15000) noexcept {
  int one = 1;
  (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  (void)::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
#if defined(SO_NOSIGPIPE)
  (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
  const int buf_sz = bulk_lane ? (16 << 20) : (2 << 20);
  (void)::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
  (void)::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
  if (timeout_ms > 0) {
    timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  }
}

[[nodiscard]] inline bool ferry_parse_host_port(
    std::string_view endpoint, std::string& out_host, std::string& out_port, std::string& err) {
  if (endpoint.empty()) {
    err = "empty ferry endpoint";
    return false;
  }
  if (endpoint.front() == '[') {
    const size_t close = endpoint.find(']');
    if (close == std::string_view::npos || close + 2 > endpoint.size() || endpoint[close + 1] != ':') {
      err = "invalid IPv6 ferry endpoint (expected [addr%iface]:port)";
      return false;
    }
    out_host.assign(endpoint.substr(1, close - 1));
    out_port.assign(endpoint.substr(close + 2));
  } else {
    const size_t colon = endpoint.rfind(':');
    if (colon == std::string_view::npos || colon == 0 || colon + 1 >= endpoint.size()) {
      err = "invalid ferry endpoint (expected host:port)";
      return false;
    }
    out_host.assign(endpoint.substr(0, colon));
    out_port.assign(endpoint.substr(colon + 1));
  }
  return !out_host.empty() && !out_port.empty();
}

struct FerryIpAddr {
  bool is_v4 = false;
  std::array<uint8_t, 16> bytes{};

  [[nodiscard]] bool operator==(const FerryIpAddr& o) const noexcept {
    if (is_v4 != o.is_v4) return false;
    const size_t n = is_v4 ? 4u : 16u;
    return std::memcmp(bytes.data(), o.bytes.data(), n) == 0;
  }

  [[nodiscard]] bool is_loopback() const noexcept {
    if (is_v4) return bytes[0] == 127u;
    for (size_t i = 0; i < 15u; ++i) {
      if (bytes[i] != 0u) return false;
    }
    return bytes[15] == 1u;
  }
};

[[nodiscard]] inline bool ferry_parse_ip_addr(std::string_view raw, FerryIpAddr& out) {
  std::string_view sv = ferry_trim_ws(raw);
  if (sv.size() >= 2u && sv.front() == '[' && sv.back() == ']') {
    sv = sv.substr(1, sv.size() - 2);
  }
  const size_t pct = sv.find('%');
  if (pct != std::string_view::npos) sv = sv.substr(0, pct);
  if (sv.empty() || sv.size() >= 128u) return false;
  const std::string s(sv);
  in_addr v4{};
  if (::inet_pton(AF_INET, s.c_str(), &v4) == 1) {
    out = FerryIpAddr{};
    out.is_v4 = true;
    std::memcpy(out.bytes.data(), &v4, 4u);
    return true;
  }
  in6_addr v6{};
  if (::inet_pton(AF_INET6, s.c_str(), &v6) == 1) {
    out = FerryIpAddr{};
    bool v4_mapped = true;
    for (int i = 0; i < 10; ++i) {
      if (v6.s6_addr[i] != 0u) {
        v4_mapped = false;
        break;
      }
    }
    if (v4_mapped && v6.s6_addr[10] == 0xFFu && v6.s6_addr[11] == 0xFFu) {
      out.is_v4 = true;
      std::memcpy(out.bytes.data(), v6.s6_addr + 12, 4u);
    } else {
      out.is_v4 = false;
      std::memcpy(out.bytes.data(), v6.s6_addr, 16u);
    }
    return true;
  }
  return false;
}

[[nodiscard]] inline bool ferry_sockaddr_to_ip(const sockaddr_storage& ss, FerryIpAddr& out) noexcept {
  out = FerryIpAddr{};
  if (ss.ss_family == AF_INET) {
    const auto* sin = reinterpret_cast<const sockaddr_in*>(&ss);
    out.is_v4 = true;
    std::memcpy(out.bytes.data(), &sin->sin_addr, 4u);
    return true;
  }
  if (ss.ss_family == AF_INET6) {
    const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(&ss);
    bool v4_mapped = true;
    for (int i = 0; i < 10; ++i) {
      if (sin6->sin6_addr.s6_addr[i] != 0u) {
        v4_mapped = false;
        break;
      }
    }
    if (v4_mapped && sin6->sin6_addr.s6_addr[10] == 0xFFu && sin6->sin6_addr.s6_addr[11] == 0xFFu) {
      out.is_v4 = true;
      std::memcpy(out.bytes.data(), sin6->sin6_addr.s6_addr + 12, 4u);
    } else {
      out.is_v4 = false;
      std::memcpy(out.bytes.data(), sin6->sin6_addr.s6_addr, 16u);
    }
    return true;
  }
  return false;
}

class FerryIpAllowlist {
 public:
  void clear() noexcept { addrs_.clear(); }
  [[nodiscard]] bool empty() const noexcept { return addrs_.empty(); }

  void add_loopback_defaults() {
    FerryIpAddr lo4{}, lo6{};
    (void)ferry_parse_ip_addr("127.0.0.1", lo4);
    (void)ferry_parse_ip_addr("::1", lo6);
    add_unique(lo4);
    add_unique(lo6);
  }

  [[nodiscard]] bool add_from_strings(std::span<const std::string> entries, std::string& err) {
    for (const auto& e : entries) {
      FerryIpAddr ip{};
      if (!ferry_parse_ip_addr(e, ip)) {
        err = std::string("invalid --allow-peer IP address: ") + e;
        return false;
      }
      add_unique(ip);
    }
    return !addrs_.empty();
  }

  [[nodiscard]] bool allows_sockaddr(const sockaddr_storage& ss) const noexcept {
    if (ss.ss_family == AF_UNIX) return true;
    FerryIpAddr peer{};
    if (!ferry_sockaddr_to_ip(ss, peer)) return false;
    for (const auto& a : addrs_) {
      if (a == peer) return true;
    }
    return false;
  }

 private:
  void add_unique(const FerryIpAddr& ip) {
    for (const auto& a : addrs_) {
      if (a == ip) return;
    }
    addrs_.push_back(ip);
  }

  std::vector<FerryIpAddr> addrs_;
};

[[nodiscard]] inline bool ferry_is_loopback_host(std::string_view host) {
  std::string_view sv = ferry_trim_ws(host);
  if (sv.size() >= 2u && sv.front() == '[' && sv.back() == ']') {
    sv = sv.substr(1, sv.size() - 2);
  }
  if (sv == "localhost") return true;
  FerryIpAddr ip{};
  return ferry_parse_ip_addr(sv, ip) && ip.is_loopback();
}

[[nodiscard]] inline bool ferry_is_loopback_bind_list(std::string_view bind_hosts_csv) {
  const auto hosts = ferry_split_csv(bind_hosts_csv);
  if (hosts.empty()) return false;
  for (const auto& h : hosts) {
    if (h.starts_with("unix://")) continue;
    if (!ferry_is_loopback_host(h)) return false;
  }
  return true;
}

[[nodiscard]] inline bool ferry_is_loopback_endpoint(std::string_view endpoint) {
  if (endpoint.starts_with("unix://")) return true;
  std::string host, port, err;
  if (!ferry_parse_host_port(endpoint, host, port, err)) return false;
  return ferry_is_loopback_host(host);
}

[[nodiscard]] inline bool ferry_bind_listen_sockets(
    std::string_view bind_hosts_csv,
    uint16_t port,
    int backlog,
    std::vector<int>& out_fds,
    uint16_t& out_bound_port,
    std::string& out_unix_path,
    std::string& err) {
  out_fds.clear();
  out_bound_port = 0;
  out_unix_path.clear();

  const auto hosts = ferry_split_csv(bind_hosts_csv);
  if (hosts.empty()) {
    err = "empty ferry bind host list";
    return false;
  }
  auto cleanup = [&]() {
    for (int fd : out_fds) ferry_close_fd(fd);
    out_fds.clear();
    if (!out_unix_path.empty()) {
      (void)::unlink(out_unix_path.c_str());
      out_unix_path.clear();
    }
  };

  if (hosts.size() == 1u && hosts[0].starts_with("unix://")) {
    const std::string upath = hosts[0].substr(7);
    sockaddr_un sun{};
    sun.sun_family = AF_UNIX;
    if (upath.empty() || upath.size() >= sizeof(sun.sun_path)) {
      err = "invalid unix:// bind path";
      return false;
    }
    (void)::unlink(upath.c_str());
    std::memcpy(sun.sun_path, upath.data(), upath.size());
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0 || ::bind(fd, reinterpret_cast<sockaddr*>(&sun), sizeof(sun)) != 0 || ::listen(fd, backlog) != 0) {
      err = std::string("failed to bind/listen on ") + hosts[0];
      if (fd >= 0) ::close(fd);
      return false;
    }
    out_unix_path = upath;
    out_fds.push_back(fd);
    return true;
  }

  for (const auto& raw_host : hosts) {
    if (raw_host.starts_with("unix://")) {
      cleanup();
      err = "unix:// bind path cannot be combined with TCP addresses";
      return false;
    }
    std::string host_buf = raw_host;
    if (host_buf.size() >= 2u && host_buf.front() == '[' && host_buf.back() == ']') {
      host_buf = host_buf.substr(1, host_buf.size() - 2);
    }
    const bool dual_stack_wildcard = (host_buf == "*");
    const uint16_t target_port = (port == 0u && out_bound_port != 0u) ? out_bound_port : port;
    const std::string port_s = std::to_string(target_port);

    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    hints.ai_flags = AI_PASSIVE;

    addrinfo* res = nullptr;
    const int gai = ::getaddrinfo(dual_stack_wildcard ? nullptr : host_buf.c_str(), port_s.c_str(), &hints, &res);
    if (gai != 0 || res == nullptr) {
      cleanup();
      err = std::string("getaddrinfo bind failed for ") + raw_host + ": " + ::gai_strerror(gai);
      return false;
    }

    int lfd = -1;
    for (int pass = 0; pass < 2 && lfd < 0; ++pass) {
      for (addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
        if (dual_stack_wildcard && pass == 0 && ai->ai_family != AF_INET6) continue;
        if (dual_stack_wildcard && pass == 1 && ai->ai_family == AF_INET6) continue;
        int fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        int one = 1;
        (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (ai->ai_family == AF_INET6) {
          int v6only = dual_stack_wildcard ? 0 : 1;
          (void)::setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof(v6only));
        }
        if (::bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(fd, backlog) == 0) {
          lfd = fd;
          if (out_bound_port == 0u) {
            sockaddr_storage ss{};
            socklen_t slen = sizeof(ss);
            if (::getsockname(fd, reinterpret_cast<sockaddr*>(&ss), &slen) == 0) {
              if (ss.ss_family == AF_INET) {
                out_bound_port = ntohs(reinterpret_cast<sockaddr_in*>(&ss)->sin_port);
              } else if (ss.ss_family == AF_INET6) {
                out_bound_port = ntohs(reinterpret_cast<sockaddr_in6*>(&ss)->sin6_port);
              }
            }
          }
          break;
        }
        ::close(fd);
      }
    }
    ::freeaddrinfo(res);
    if (lfd < 0) {
      cleanup();
      err = std::string("failed to bind/listen on ") + raw_host + ":" + port_s;
      return false;
    }
    out_fds.push_back(lfd);
  }
  return true;
}

[[nodiscard]] inline int ferry_connect_endpoint(
    std::string_view endpoint, bool bulk_lane, int connect_timeout_ms, int io_timeout_ms, std::string& err) {
  if (endpoint.starts_with("unix://")) {
    const std::string_view upath = endpoint.substr(7);
    sockaddr_un sun{};
    sun.sun_family = AF_UNIX;
    if (upath.empty() || upath.size() >= sizeof(sun.sun_path)) {
      err = "unix:// ferry endpoint path invalid or too long";
      return -1;
    }
    std::memcpy(sun.sun_path, upath.data(), upath.size());
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
      err = std::string("AF_UNIX socket failed: ") + std::strerror(errno);
      return -1;
    }
    if (::connect(fd, reinterpret_cast<sockaddr*>(&sun), sizeof(sun)) != 0) {
      err = std::string("AF_UNIX connect failed: ") + std::strerror(errno);
      ::close(fd);
      return -1;
    }
    ferry_configure_socket(fd, bulk_lane, io_timeout_ms);
    return fd;
  }
  std::string host, port;
  if (!ferry_parse_host_port(endpoint, host, port, err)) return -1;

  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_protocol = IPPROTO_TCP;

  addrinfo* res = nullptr;
  const int gai = ::getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
  if (gai != 0 || res == nullptr) {
    err = std::string("getaddrinfo failed for ") + std::string(endpoint) + ": " + ::gai_strerror(gai);
    return -1;
  }

  int sock = -1;
  for (addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
    int fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (fd < 0) continue;

    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) (void)::fcntl(fd, F_SETFL, flags | O_NONBLOCK);

    int rc = ::connect(fd, ai->ai_addr, ai->ai_addrlen);
    if (rc < 0 && errno == EINPROGRESS) {
      pollfd pfd{};
      pfd.fd = fd;
      pfd.events = POLLOUT;
      rc = ::poll(&pfd, 1, std::max(50, connect_timeout_ms));
      if (rc > 0) {
        int so_err = 0;
        socklen_t slen = sizeof(so_err);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 && so_err == 0) {
          rc = 0;
        } else {
          errno = so_err;
          rc = -1;
        }
      } else {
        rc = -1;
      }
    }
    if (rc == 0) {
      if (flags >= 0) (void)::fcntl(fd, F_SETFL, flags & ~O_NONBLOCK);
      ferry_configure_socket(fd, bulk_lane, io_timeout_ms);
      sock = fd;
      break;
    }
    ::close(fd);
  }
  ::freeaddrinfo(res);
  if (sock < 0) {
    err = std::string("connect failed to ") + std::string(endpoint);
  }
  return sock;
}

[[nodiscard]] inline bool ferry_write_exact(int fd, const void* buf, size_t len, std::string& err) {
  const auto* p = static_cast<const uint8_t*>(buf);
  size_t done = 0;
  int send_flags = 0;
#if defined(MSG_NOSIGNAL)
  send_flags |= MSG_NOSIGNAL;
#endif
  while (done < len) {
    const size_t step = std::min<size_t>(len - done, 1u << 20);
    const ssize_t n = ::send(fd, p + done, step, send_flags);
    if (n < 0) {
      if (errno == EINTR) continue;
      err = std::string("ferry socket send failed: ") + std::strerror(errno);
      return false;
    }
    if (n == 0) {
      err = "ferry socket peer closed during send";
      return false;
    }
    done += static_cast<size_t>(n);
  }
  return true;
}

[[nodiscard]] inline bool ferry_read_exact(int fd, void* buf, size_t len, std::string& err) {
  auto* p = static_cast<uint8_t*>(buf);
  size_t done = 0;
  while (done < len) {
    const ssize_t n = ::recv(fd, p + done, len - done, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      err = std::string("ferry socket recv failed: ") + std::strerror(errno);
      return false;
    }
    if (n == 0) {
      err = "ferry socket EOF";
      return false;
    }
    done += static_cast<size_t>(n);
  }
  return true;
}

// Sends a multi-segment message chopped into <= 64 KiB TSO-safe ANFY frames
// with per-frame XXH64 checksums. Flag bit 0 = EOM (end of logical message).
[[nodiscard]] inline bool ferry_send_message(
    int fd,
    FerryPrio prio,
    FerryOp op,
    uint32_t stream_id,
    std::span<const FerryConstSpan> parts,
    std::string& err,
    uint64_t* out_wire_bytes = nullptr) {
  size_t total = 0;
  for (const auto& pt : parts) total += pt.len;

  if (total == 0u) {
    FerryFrameHdr hdr{};
    hdr.prio = static_cast<uint8_t>(prio);
    hdr.op = static_cast<uint8_t>(op);
    hdr.flags = 1u;  // EOM
    hdr.stream_id = stream_id;
    hdr.payload_len = 0u;
    hdr.xxh64 = ferry_xxh64(nullptr, 0u);
    if (!ferry_write_exact(fd, &hdr, sizeof(hdr), err)) return false;
    if (out_wire_bytes) *out_wire_bytes += sizeof(hdr);
    return true;
  }

  std::array<uint8_t, kFerryChunkBytes> stage{};
  size_t part_idx = 0;
  size_t part_off = 0;
  size_t rem = total;

  while (rem > 0u) {
    const size_t chunk = std::min<size_t>(rem, kFerryChunkBytes);
    // Zero-copy fast path when the current span natively holds >= chunk bytes!
    while (part_idx < parts.size() && parts[part_idx].len == 0u) {
      ++part_idx;
      part_off = 0u;
    }
    const uint8_t* send_ptr = nullptr;
    if (part_idx < parts.size() && (parts[part_idx].len - part_off) >= chunk) {
      send_ptr = static_cast<const uint8_t*>(parts[part_idx].ptr) + part_off;
      part_off += chunk;
      if (part_off == parts[part_idx].len) {
        ++part_idx;
        part_off = 0u;
      }
    } else {
      size_t filled = 0u;
      while (filled < chunk) {
        while (part_idx < parts.size() && parts[part_idx].len == part_off) {
          ++part_idx;
          part_off = 0u;
        }
        const size_t avail = parts[part_idx].len - part_off;
        const size_t take = std::min(avail, chunk - filled);
        std::memcpy(stage.data() + filled,
                    static_cast<const uint8_t*>(parts[part_idx].ptr) + part_off,
                    take);
        part_off += take;
        filled += take;
      }
      send_ptr = stage.data();
    }

    rem -= chunk;
    FerryFrameHdr hdr{};
    hdr.prio = static_cast<uint8_t>(prio);
    hdr.op = static_cast<uint8_t>(op);
    hdr.flags = (rem == 0u) ? 1u : 0u;
    hdr.stream_id = stream_id;
    hdr.payload_len = chunk;
    hdr.xxh64 = ferry_xxh64(send_ptr, chunk);
    if (!ferry_write_exact(fd, &hdr, sizeof(hdr), err)) return false;
    if (!ferry_write_exact(fd, send_ptr, chunk, err)) return false;
    if (out_wire_bytes) *out_wire_bytes += sizeof(hdr) + chunk;
  }
  return true;
}

// Receives a framed ANFY message into a dynamic byte vector (for control/metadata/split-KV).
[[nodiscard]] inline bool ferry_recv_message(
    int fd,
    FerryOp& out_op,
    uint32_t& out_stream_id,
    std::vector<uint8_t>& out_payload,
    size_t max_bytes,
    std::string& err,
    uint64_t* out_wire_bytes = nullptr) {
  out_payload.clear();
  bool first = true;
  while (true) {
    FerryFrameHdr hdr{};
    if (!ferry_read_exact(fd, &hdr, sizeof(hdr), err)) return false;
    if (hdr.magic != kFerryMagic || hdr.version != kFerryVersion) {
      err = "invalid ANFY frame header magic/version";
      return false;
    }
    if (hdr.payload_len > kFerryChunkBytes) {
      err = "ANFY frame chunk exceeds 64 KiB TSO bound";
      return false;
    }
    if (out_payload.size() + hdr.payload_len > max_bytes) {
      err = "ANFY message exceeds max allowed payload bytes";
      return false;
    }
    if (first) {
      out_op = static_cast<FerryOp>(hdr.op);
      out_stream_id = hdr.stream_id;
      first = false;
    } else if (static_cast<FerryOp>(hdr.op) != out_op || hdr.stream_id != out_stream_id) {
      err = "interleaved stream/opcode mismatch on single lane";
      return false;
    }
    const size_t old_sz = out_payload.size();
    if (hdr.payload_len > 0u) {
      out_payload.resize(old_sz + static_cast<size_t>(hdr.payload_len));
      if (!ferry_read_exact(fd, out_payload.data() + old_sz, static_cast<size_t>(hdr.payload_len), err)) {
        return false;
      }
      const uint64_t calc = ferry_xxh64(out_payload.data() + old_sz, static_cast<size_t>(hdr.payload_len));
      if (calc != hdr.xxh64) {
        err = "ANFY frame XXH64 integrity check failed";
        return false;
      }
    } else {
      if (hdr.xxh64 != ferry_xxh64(nullptr, 0u)) {
        err = "ANFY empty frame XXH64 check failed";
        return false;
      }
    }
    if (out_wire_bytes) *out_wire_bytes += sizeof(hdr) + hdr.payload_len;
    if ((hdr.flags & 1u) != 0u) break;
  }
  return true;
}

// Streaming bulk receiver: reads fixed prefix header via callback, then streams
// remaining bytes directly into caller-allocated slabs without double-allocating GiBs!
template <typename AllocDestFn>
[[nodiscard]] inline bool ferry_recv_streaming(
    int fd,
    FerryOp& out_op,
    uint32_t& out_stream_id,
    size_t prefix_bytes,
    std::vector<uint8_t>& out_prefix,
    AllocDestFn&& on_prefix_ready,
    std::string& err,
    uint64_t* out_wire_bytes = nullptr) {
  out_prefix.clear();
  out_prefix.reserve(prefix_bytes);
  std::vector<FerryMutSpan> dst_spans;
  size_t dst_idx = 0;
  size_t dst_off = 0;
  bool prefix_done = (prefix_bytes == 0u);
  if (prefix_done) {
    if (!on_prefix_ready(out_prefix, dst_spans, err)) return false;
  }

  std::array<uint8_t, kFerryChunkBytes> chunk_buf{};
  bool first = true;
  while (true) {
    FerryFrameHdr hdr{};
    if (!ferry_read_exact(fd, &hdr, sizeof(hdr), err)) return false;
    if (hdr.magic != kFerryMagic || hdr.version != kFerryVersion || hdr.payload_len > kFerryChunkBytes) {
      err = "invalid ANFY streaming frame header";
      return false;
    }
    if (first) {
      out_op = static_cast<FerryOp>(hdr.op);
      out_stream_id = hdr.stream_id;
      first = false;
      if (out_op == FerryOp::ErrorResp) {
        prefix_done = false;
        prefix_bytes = std::numeric_limits<size_t>::max() / 2u;
      }
    }
    const size_t clen = static_cast<size_t>(hdr.payload_len);
    if (clen > 0u) {
      if (!ferry_read_exact(fd, chunk_buf.data(), clen, err)) return false;
      if (ferry_xxh64(chunk_buf.data(), clen) != hdr.xxh64) {
        err = "ANFY streaming frame XXH64 checksum mismatch";
        return false;
      }
      size_t consumed = 0u;
      if (!prefix_done) {
        const size_t need = std::min(clen, prefix_bytes - out_prefix.size());
        out_prefix.insert(out_prefix.end(), chunk_buf.data(), chunk_buf.data() + need);
        consumed += need;
        if (out_prefix.size() == prefix_bytes) {
          prefix_done = true;
          if (!on_prefix_ready(out_prefix, dst_spans, err)) return false;
        }
      }
      while (consumed < clen) {
        while (dst_idx < dst_spans.size() && dst_spans[dst_idx].len == dst_off) {
          ++dst_idx;
          dst_off = 0u;
        }
        if (dst_idx >= dst_spans.size()) {
          err = "ANFY streaming payload exceeded destination slab capacity";
          return false;
        }
        const size_t avail = dst_spans[dst_idx].len - dst_off;
        const size_t take = std::min(avail, clen - consumed);
        std::memcpy(static_cast<uint8_t*>(dst_spans[dst_idx].ptr) + dst_off,
                    chunk_buf.data() + consumed,
                    take);
        dst_off += take;
        consumed += take;
      }
    }
    if (out_wire_bytes) *out_wire_bytes += sizeof(hdr) + hdr.payload_len;
    if ((hdr.flags & 1u) != 0u) break;
  }
  if (out_op == FerryOp::ErrorResp) {
    err.assign(reinterpret_cast<const char*>(out_prefix.data()), out_prefix.size());
    return false;
  }
  if (!prefix_done) {
    err = "ANFY truncated prefix header";
    return false;
  }
  while (dst_idx < dst_spans.size() && dst_spans[dst_idx].len == dst_off) {
    ++dst_idx;
    dst_off = 0u;
  }
  if (dst_idx != dst_spans.size()) {
    err = "ANFY truncated slab body";
    return false;
  }
  return true;
}

#endif  // ANNUL_FERRY_HAS_POSIX_SOCKETS

// ---------------------------------------------------------------------------
// Persistent Worker Pool + Multi-Core NEON/SIMD 13-Layer NoPE Split-KV Engine
// ---------------------------------------------------------------------------
class FerryThreadPool {
 public:
  explicit FerryThreadPool(uint32_t n_threads = 0) {
    if (n_threads == 0u) {
      const uint32_t hw = std::max(1u, std::thread::hardware_concurrency());
      n_threads = std::min(28u, hw);
    }
    workers_.reserve(n_threads);
    for (uint32_t i = 0; i < n_threads; ++i) {
      workers_.emplace_back([this]() { worker_loop(); });
    }
  }

  ~FerryThreadPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  [[nodiscard]] uint32_t size() const noexcept {
    return static_cast<uint32_t>(workers_.size());
  }

  template <typename Fn>
  void parallel_for(int32_t count, Fn&& fn) {
    if (count <= 0) return;
    if (count == 1 || workers_.empty()) {
      for (int32_t i = 0; i < count; ++i) fn(i);
      return;
    }
    std::mutex batch_mu;
    std::condition_variable done_cv;
    std::atomic<int32_t> next_idx{0};
    const int32_t n_tasks = std::min<int32_t>(count, static_cast<int32_t>(workers_.size()) + 1);
    std::atomic<int32_t> pending{n_tasks};
    bool done = false;

    auto run_task = [&]() {
      while (true) {
        const int32_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
        if (idx >= count) break;
        fn(idx);
      }
      if (pending.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> blk(batch_mu);
        done = true;
        done_cv.notify_one();
      }
    };

    {
      std::lock_guard<std::mutex> lk(mu_);
      for (int32_t w = 0; w < n_tasks - 1; ++w) {
        queue_.emplace_back(run_task);
      }
    }
    cv_.notify_all();

    // Caller thread participates as worker 0 for sub-5us zero-wake latency on small batches!
    run_task();

    std::unique_lock<std::mutex> blk(batch_mu);
    done_cv.wait(blk, [&]() { return done; });
  }

 private:
  void worker_loop() {
    while (true) {
      std::function<void()> job;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() { return stop_ || !queue_.empty(); });
        if (stop_ && queue_.empty()) return;
        job = std::move(queue_.front());
        queue_.pop_front();
      }
      job();
    }
  }

  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> queue_;
  std::vector<std::thread> workers_;
  bool stop_ = false;
};

// Unpacks one KV head vector (dim == 128) from TQ8, TQ4, or FP16 into float[128].
inline void unpack_kv_head_128(
    const uint8_t* row_ptr,
    int32_t n_kv_heads,
    int32_t kvh,
    FerryKvMode mode,
    float* __restrict__ out_128) noexcept {
  if (mode == FerryKvMode::Tq8) {
    const auto* qs = reinterpret_cast<const int8_t*>(row_ptr + static_cast<size_t>(kvh) * 128u);
    uint16_t sc_h = 0;
    std::memcpy(&sc_h, row_ptr + static_cast<size_t>(n_kv_heads) * 128u + static_cast<size_t>(kvh) * 2u, sizeof(uint16_t));
    const float sc = ferry_f16_to_f32(sc_h);
#if defined(__ARM_NEON)
    const float32x4_t vsc = vdupq_n_f32(sc);
    for (int d = 0; d < 128; d += 16) {
      const int8x16_t q8 = vld1q_s8(qs + d);
      const int16x8_t lo16 = vmovl_s8(vget_low_s8(q8));
      const int16x8_t hi16 = vmovl_s8(vget_high_s8(q8));
      vst1q_f32(out_128 + d + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vsc));
      vst1q_f32(out_128 + d + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vsc));
      vst1q_f32(out_128 + d + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vsc));
      vst1q_f32(out_128 + d + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vsc));
    }
#else
    for (int d = 0; d < 128; ++d) {
      out_128[d] = static_cast<float>(qs[d]) * sc;
    }
#endif
  } else if (mode == FerryKvMode::Tq4) {
    const uint8_t* pk = row_ptr + static_cast<size_t>(kvh) * 64u;
    uint16_t sc_h = 0;
    std::memcpy(&sc_h, row_ptr + static_cast<size_t>(n_kv_heads) * 64u + static_cast<size_t>(kvh) * 2u, sizeof(uint16_t));
    const float sc = ferry_f16_to_f32(sc_h);
    for (int b = 0; b < 64; ++b) {
      const uint8_t byte = pk[b];
      out_128[2 * b + 0] = kFerryTq4Centroids[byte & 0x0Fu] * sc;
      out_128[2 * b + 1] = kFerryTq4Centroids[(byte >> 4) & 0x0Fu] * sc;
    }
  } else {
    const auto* hp = reinterpret_cast<const uint16_t*>(row_ptr) + static_cast<size_t>(kvh) * 128u;
    for (int d = 0; d < 128; ++d) {
      out_128[d] = ferry_f16_to_f32(hp[d]);
    }
  }
}

// Evaluates exact NoPE partial attention over t in [0, t_end) for one layer:
//   score_{m, qh, t} = (1 / sqrt(128)) * dot(Q_rot[m, qh], K_rot[t, kvh])
//   m_rem[m, qh]     = max_t score_{m, qh, t}                  (natural log)
//   l_rem[m, qh]     = sum_t exp(score_{m, qh, t} - m_rem)
//   O_rem[m, qh, :]  = sum_t exp(score_{m, qh, t} - m_rem) * V_rot[t, kvh, :]
//
// Directly plugs into k_muse_gqa16_flash_reduce_gate_meta as an online-softmax split!
inline void compute_nope_split_kv_layer(
    FerryThreadPool* pool,
    const float* __restrict__ q_f32,  // [M, n_heads, 128]
    const uint8_t* __restrict__ k_layer_base,
    const uint8_t* __restrict__ v_layer_base,
    int32_t t_end,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv_heads,
    uint32_t k_row_bytes,
    uint32_t v_row_bytes,
    FerryKvMode k_mode,
    FerryKvMode v_mode,
    float* __restrict__ out_o,  // [M, n_heads, 128]
    float* __restrict__ out_m,  // [M, n_heads]
    float* __restrict__ out_l   // [M, n_heads]
) {
  const size_t total_qh = static_cast<size_t>(M) * static_cast<size_t>(n_heads);
  if (t_end <= 0 || M <= 0 || n_heads <= 0 || n_kv_heads <= 0) {
    std::memset(out_o, 0, total_qh * 128u * sizeof(float));
    std::fill(out_m, out_m + total_qh, -1e30f);
    std::fill(out_l, out_l + total_qh, 0.0f);
    return;
  }

  constexpr float kInvSqrt128 = 0.08838834764831844f;
  const int32_t G = n_heads / n_kv_heads;
  // Tile M into L1D-resident blocks of <= 2 query tokens (<= 32 query heads/KV head = 32 KiB stack)
  // and partition [0, t_end) into stripes so all 28 M3 Ultra cores saturate 819.2 GB/s without L1D spills!
  const int32_t m_blk = (G <= 16) ? 2 : 1;
  const int32_t m_tiles = (M + m_blk - 1) / m_blk;
  const int32_t max_stripes = (m_tiles >= 8) ? 4 : ((m_tiles >= 4) ? 8 : 16);
  const int32_t target_stripes_per_kv = std::clamp((t_end + 511) / 512, 1, max_stripes);
  const int32_t stripe_toks = (t_end + target_stripes_per_kv - 1) / target_stripes_per_kv;
  const int32_t n_jobs = m_tiles * n_kv_heads * target_stripes_per_kv;

  std::vector<float> stripe_o(static_cast<size_t>(target_stripes_per_kv) * total_qh * 128u, 0.0f);
  std::vector<float> stripe_m(static_cast<size_t>(target_stripes_per_kv) * total_qh, -1e30f);
  std::vector<float> stripe_l(static_cast<size_t>(target_stripes_per_kv) * total_qh, 0.0f);

  auto run_job = [&](int32_t job_id) {
    const int32_t mt = job_id / (n_kv_heads * target_stripes_per_kv);
    const int32_t rem = job_id % (n_kv_heads * target_stripes_per_kv);
    const int32_t kvh = rem / target_stripes_per_kv;
    const int32_t sid = rem % target_stripes_per_kv;
    const int32_t t0 = sid * stripe_toks;
    const int32_t t1 = std::min(t_end, t0 + stripe_toks);
    if (t0 >= t1) return;

    const int32_t m0 = mt * m_blk;
    const int32_t m_cnt = std::min(M - m0, m_blk);
    const int32_t qh0 = kvh * G;
    const int32_t n_rows = m_cnt * G;

    alignas(64) float stack_o[32 * 128];
    alignas(64) float stack_q[32 * 128];
    alignas(64) float stack_m[32];
    alignas(64) float stack_l[32];
    alignas(64) float stack_sc[32];
    std::vector<float> heap_o, heap_q, heap_m, heap_l, heap_sc;
    float* loc_o = stack_o;
    float* q_pack = stack_q;
    float* loc_m = stack_m;
    float* loc_l = stack_l;
    float* sc_arr = stack_sc;
    if (n_rows > 32) {
      heap_o.assign(static_cast<size_t>(n_rows) * 128u, 0.0f);
      heap_q.resize(static_cast<size_t>(n_rows) * 128u);
      heap_m.assign(static_cast<size_t>(n_rows), -1e30f);
      heap_l.assign(static_cast<size_t>(n_rows), 0.0f);
      heap_sc.resize(static_cast<size_t>(n_rows));
      loc_o = heap_o.data();
      q_pack = heap_q.data();
      loc_m = heap_m.data();
      loc_l = heap_l.data();
      sc_arr = heap_sc.data();
    } else {
      std::memset(loc_o, 0, static_cast<size_t>(n_rows) * 128u * sizeof(float));
      for (int32_t r = 0; r < n_rows; ++r) {
        loc_m[r] = -1e30f;
        loc_l[r] = 0.0f;
      }
    }

    for (int32_t dm = 0; dm < m_cnt; ++dm) {
      for (int32_t g = 0; g < G; ++g) {
        std::memcpy(q_pack + static_cast<size_t>(dm * G + g) * 128u,
                    q_f32 + (static_cast<size_t>(m0 + dm) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh0 + g)) * 128u,
                    128u * sizeof(float));
      }
    }

    alignas(64) float k_vec[128];
    alignas(64) float v_vec[128];

    for (int32_t t = t0; t < t1; ++t) {
      const uint8_t* k_row = k_layer_base + static_cast<size_t>(t) * k_row_bytes;
      unpack_kv_head_128(k_row, n_kv_heads, kvh, k_mode, k_vec);

      bool need_v = false;
      for (int32_t r = 0; r < n_rows; ++r) {
        const float* qr = q_pack + static_cast<size_t>(r) * 128u;
        float dot = 0.0f;
#if defined(__ARM_NEON)
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f);
        float32x4_t acc3 = vdupq_n_f32(0.0f);
        for (int d = 0; d < 128; d += 16) {
          acc0 = vfmaq_f32(acc0, vld1q_f32(qr + d + 0),  vld1q_f32(k_vec + d + 0));
          acc1 = vfmaq_f32(acc1, vld1q_f32(qr + d + 4),  vld1q_f32(k_vec + d + 4));
          acc2 = vfmaq_f32(acc2, vld1q_f32(qr + d + 8),  vld1q_f32(k_vec + d + 8));
          acc3 = vfmaq_f32(acc3, vld1q_f32(qr + d + 12), vld1q_f32(k_vec + d + 12));
        }
        dot = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#else
        for (int d = 0; d < 128; ++d) dot += qr[d] * k_vec[d];
#endif
        const float sc = dot * kInvSqrt128;
        sc_arr[r] = sc;
        if (loc_l[r] <= 0.0f || (sc - loc_m[r]) > -18.5f) need_v = true;
      }
      if (!need_v) continue;

      const uint8_t* v_row = v_layer_base + static_cast<size_t>(t) * v_row_bytes;
      unpack_kv_head_128(v_row, n_kv_heads, kvh, v_mode, v_vec);

      for (int32_t r = 0; r < n_rows; ++r) {
        const float sc = sc_arr[r];
        const float m_old = loc_m[r];
        const float l_old = loc_l[r];
        float* orow = loc_o + static_cast<size_t>(r) * 128u;
        if (l_old <= 0.0f) {
          loc_m[r] = sc;
          loc_l[r] = 1.0f;
          std::memcpy(orow, v_vec, 128u * sizeof(float));
        } else if (sc > m_old) {
          const float alpha = std::exp(m_old - sc);
          loc_m[r] = sc;
          loc_l[r] = l_old * alpha + 1.0f;
#if defined(__ARM_NEON)
          const float32x4_t valpha = vdupq_n_f32(alpha);
          for (int d = 0; d < 128; d += 16) {
            vst1q_f32(orow + d + 0,  vfmaq_f32(vld1q_f32(v_vec + d + 0),  vld1q_f32(orow + d + 0),  valpha));
            vst1q_f32(orow + d + 4,  vfmaq_f32(vld1q_f32(v_vec + d + 4),  vld1q_f32(orow + d + 4),  valpha));
            vst1q_f32(orow + d + 8,  vfmaq_f32(vld1q_f32(v_vec + d + 8),  vld1q_f32(orow + d + 8),  valpha));
            vst1q_f32(orow + d + 12, vfmaq_f32(vld1q_f32(v_vec + d + 12), vld1q_f32(orow + d + 12), valpha));
          }
#else
          for (int d = 0; d < 128; ++d) orow[d] = orow[d] * alpha + v_vec[d];
#endif
        } else if ((sc - m_old) > -18.5f) {
          const float w = std::exp(sc - m_old);
          loc_l[r] = l_old + w;
#if defined(__ARM_NEON)
          const float32x4_t vw = vdupq_n_f32(w);
          for (int d = 0; d < 128; d += 16) {
            vst1q_f32(orow + d + 0,  vfmaq_f32(vld1q_f32(orow + d + 0),  vld1q_f32(v_vec + d + 0),  vw));
            vst1q_f32(orow + d + 4,  vfmaq_f32(vld1q_f32(orow + d + 4),  vld1q_f32(v_vec + d + 4),  vw));
            vst1q_f32(orow + d + 8,  vfmaq_f32(vld1q_f32(orow + d + 8),  vld1q_f32(v_vec + d + 8),  vw));
            vst1q_f32(orow + d + 12, vfmaq_f32(vld1q_f32(orow + d + 12), vld1q_f32(v_vec + d + 12), vw));
          }
#else
          for (int d = 0; d < 128; ++d) orow[d] += w * v_vec[d];
#endif
        }
      }
    }

    for (int32_t dm = 0; dm < m_cnt; ++dm) {
      for (int32_t g = 0; g < G; ++g) {
        const size_t qh_idx = static_cast<size_t>(m0 + dm) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh0 + g);
        const size_t s_idx = static_cast<size_t>(sid) * total_qh + qh_idx;
        stripe_m[s_idx] = loc_m[dm * G + g];
        stripe_l[s_idx] = loc_l[dm * G + g];
        std::memcpy(stripe_o.data() + s_idx * 128u,
                    loc_o + static_cast<size_t>(dm * G + g) * 128u,
                    128u * sizeof(float));
      }
    }
  };

  if (pool != nullptr && n_jobs > 1) {
    pool->parallel_for(n_jobs, run_job);
  } else {
    for (int32_t j = 0; j < n_jobs; ++j) run_job(j);
  }

  // Exact online-softmax reduction across stripes -> unnormalized (out_o, out_m, out_l)
  auto reduce_qh = [&](size_t qh_idx) {
    float m_tot = -1e30f;
    for (int32_t sid = 0; sid < target_stripes_per_kv; ++sid) {
      const size_t s_idx = static_cast<size_t>(sid) * total_qh + qh_idx;
      if (stripe_l[s_idx] > 0.0f) m_tot = std::max(m_tot, stripe_m[s_idx]);
    }
    float l_tot = 0.0f;
    float* dst_o = out_o + qh_idx * 128u;
    std::memset(dst_o, 0, 128u * sizeof(float));
    for (int32_t sid = 0; sid < target_stripes_per_kv; ++sid) {
      const size_t s_idx = static_cast<size_t>(sid) * total_qh + qh_idx;
      if (stripe_l[s_idx] > 0.0f) {
        const float w = std::exp(stripe_m[s_idx] - m_tot);
        l_tot += w * stripe_l[s_idx];
        const float* src_o = stripe_o.data() + s_idx * 128u;
        for (int d = 0; d < 128; ++d) dst_o[d] += w * src_o[d];
      }
    }
    out_m[qh_idx] = (l_tot > 0.0f) ? m_tot : -1e30f;
    out_l[qh_idx] = l_tot;
  };
  if (pool != nullptr && total_qh >= 128u) {
    const int32_t n_red = static_cast<int32_t>((total_qh + 31u) / 32u);
    pool->parallel_for(n_red, [&](int32_t rblk) {
      const size_t q0 = static_cast<size_t>(rblk) * 32u;
      const size_t q1 = std::min(total_qh, q0 + 32u);
      for (size_t q = q0; q < q1; ++q) reduce_qh(q);
    });
  } else {
    for (size_t qh_idx = 0; qh_idx < total_qh; ++qh_idx) reduce_qh(qh_idx);
  }
}

// ---------------------------------------------------------------------------
// Hub-Side Vault & Split-KV Arena (MuseFerryVaultEngine)
// ---------------------------------------------------------------------------
struct FerryVaultEntry {
  FerrySnapshotWireMeta meta{};
  std::vector<int32_t> tokens;
  std::vector<uint8_t> full_k;
  std::vector<uint8_t> full_v;
  std::vector<uint8_t> full_hi_k;
  std::vector<uint8_t> full_hi_v;
  std::vector<uint8_t> swa_k;
  std::vector<uint8_t> swa_v;
  std::vector<uint8_t> df_k;
  std::vector<uint8_t> df_v;
  std::vector<uint8_t> mark_swa_k;
  std::vector<uint8_t> mark_swa_v;
  std::vector<uint8_t> mark_df_k;
  std::vector<uint8_t> mark_df_v;
  uint64_t total_bytes = 0;
  uint64_t lru_seq = 0;
  std::chrono::steady_clock::time_point last_used_at = std::chrono::steady_clock::now();
};

struct FerrySplitKvSession {
  FerryMountSplitKvHdr hdr{};
  std::shared_ptr<FerryVaultEntry> backing_snap;  // Zero-copy reference when mounted from Vault!
  std::vector<uint8_t> owned_k;
  std::vector<uint8_t> owned_v;
  uint64_t total_bytes = 0;
  uint64_t lru_seq = 0;
  uint32_t ttl_s = 0;
  std::chrono::steady_clock::time_point last_used_at = std::chrono::steady_clock::now();

  [[nodiscard]] const uint8_t* k_ptr() const noexcept {
    return backing_snap ? backing_snap->full_k.data() : owned_k.data();
  }
  [[nodiscard]] const uint8_t* v_ptr() const noexcept {
    return backing_snap ? backing_snap->full_v.data() : owned_v.data();
  }
  [[nodiscard]] size_t k_size() const noexcept {
    return backing_snap ? backing_snap->full_k.size() : owned_k.size();
  }
  [[nodiscard]] size_t v_size() const noexcept {
    return backing_snap ? backing_snap->full_v.size() : owned_v.size();
  }
};

class MuseFerryVaultEngine {
 public:
  explicit MuseFerryVaultEngine(uint64_t max_vault_bytes = (192ull << 30), uint32_t n_workers = 0)
      : max_vault_bytes_(max_vault_bytes), pool_(n_workers) {}

  [[nodiscard]] uint32_t worker_threads() const noexcept { return pool_.size(); }

  [[nodiscard]] FerryHubStatsWire stats(uint32_t active_conns = 0) const noexcept {
    std::shared_lock<std::shared_mutex> lk(mu_);
    FerryHubStatsWire s{};
    s.max_vault_bytes = max_vault_bytes_;
    s.used_vault_bytes = used_bytes_;
    s.active_snapshots = entries_.size();
    s.active_split_sessions = split_sessions_.size();
    s.total_puts = total_puts_.load(std::memory_order_relaxed);
    s.total_gets = total_gets_.load(std::memory_order_relaxed);
    s.total_hits = total_hits_.load(std::memory_order_relaxed);
    s.total_misses = total_misses_.load(std::memory_order_relaxed);
    s.total_evictions = total_evictions_.load(std::memory_order_relaxed);
    s.total_split_evals = total_split_evals_.load(std::memory_order_relaxed);
    s.bytes_rx = bytes_rx_.load(std::memory_order_relaxed);
    s.bytes_tx = bytes_tx_.load(std::memory_order_relaxed);
    s.last_split_eval_us = last_split_eval_us_.load(std::memory_order_relaxed);
    s.worker_threads = pool_.size();
    s.active_connections = active_conns;
    return s;
  }

  void add_wire_bytes(uint64_t rx, uint64_t tx) noexcept {
    if (rx > 0) bytes_rx_.fetch_add(rx, std::memory_order_relaxed);
    if (tx > 0) bytes_tx_.fetch_add(tx, std::memory_order_relaxed);
  }

  void prune_expired() noexcept {
    std::unique_lock<std::shared_mutex> lk(mu_);
    prune_expired_locked(std::chrono::steady_clock::now());
  }

  [[nodiscard]] bool put_snapshot(std::shared_ptr<FerryVaultEntry> entry, uint64_t& out_uid, std::string& err) {
    if (!entry) {
      err = "null vault entry";
      return false;
    }
    const uint64_t need = entry->total_bytes;
    if (need > max_vault_bytes_) {
      err = "snapshot exceeds total vault capacity";
      return false;
    }

    const auto now = std::chrono::steady_clock::now();
    std::unique_lock<std::shared_mutex> lk(mu_);
    prune_expired_locked(now);
    // Deduplicate exact match within the same salted namespace if replacing an older turn
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      const auto& ex = it->second;
      if (ex->meta.ns_tag == entry->meta.ns_tag &&
          ex->meta.head_hash == entry->meta.head_hash &&
          ex->tokens == entry->tokens &&
          ex->meta.is_standby == entry->meta.is_standby) {
        release_entry_accounting_locked(ex.get());
        entries_.erase(it);
        break;
      }
    }
    if (!evict_until_fits_locked(need)) {
      err = "vault full and unable to evict enough entries";
      return false;
    }
    const uint64_t uid = next_uid_++;
    entry->meta.snap_uid = uid;
    entry->lru_seq = ++lru_clock_;
    entry->last_used_at = now;
    used_bytes_ += need;
    entries_[uid] = std::move(entry);
    total_puts_.fetch_add(1, std::memory_order_relaxed);
    out_uid = uid;
    return true;
  }

  [[nodiscard]] FerryMatchRespHdr match_prefix(
      const FerryMatchReqHdr& req, std::span<const int32_t> prompt_tokens) noexcept {
    FerryMatchRespHdr best{};
    if (prompt_tokens.empty()) return best;

    const auto now = std::chrono::steady_clock::now();
    std::unique_lock<std::shared_mutex> lk(mu_);
    prune_expired_locked(now);
    uint64_t best_lru = 0;
    FerryVaultEntry* best_entry = nullptr;

    for (auto& [uid, ep] : entries_) {
      if (ep->meta.ns_tag != req.ns_tag ||
          ep->meta.arch_geom_sig != req.arch_geom_sig ||
          ep->meta.head_hash != req.head_hash ||
          ep->tokens.empty()) {
        continue;
      }
      if (!req.allow_standby && ep->meta.is_standby != 0u) continue;

      const size_t lim = std::min(ep->tokens.size(), prompt_tokens.size());
      size_t common = 0;
      while (common < lim && ep->tokens[common] == prompt_tokens[common]) ++common;
      // Leave >= 1 token to read so engine prefill produces fresh logits.
      if (common == prompt_tokens.size() && common > 0u) --common;
      if (common < 32u) continue;

      // Verify SWA ring coverage when common < ep->tokens.size()
      const int32_t icommon = static_cast<int32_t>(common);
      const int32_t swa_w = ep->meta.swa_window;
      const int32_t need_swa_lo = (swa_w > 0 && icommon > swa_w) ? (icommon - swa_w) : 0;
      const int32_t held_swa_hi = ep->meta.swa_start + ep->meta.swa_count;
      const bool main_rings_cover =
          (ep->meta.swa_layers == 0) ||
          (ep->meta.swa_start <= need_swa_lo && held_swa_hi >= icommon);

      bool mark_covers = false;
      if (!main_rings_cover && ep->meta.has_turn_mark != 0u && icommon <= ep->meta.mark_asked_rows) {
        const int32_t m_hi = ep->meta.mark_swa_start + ep->meta.mark_swa_count;
        mark_covers = (ep->meta.mark_swa_start <= need_swa_lo && m_hi >= icommon);
      }
      if (!main_rings_cover && !mark_covers) continue;

      if (icommon > best.matched_tokens ||
          (icommon == best.matched_tokens && ep->lru_seq > best_lru)) {
        best.snap_uid = uid;
        best.matched_tokens = icommon;
        best.snap_total_tokens = static_cast<int32_t>(ep->tokens.size());
        best.is_standby = ep->meta.is_standby;
        best.has_df = ep->meta.has_df;
        best.has_turn_mark = ep->meta.has_turn_mark;
        best.swa_start = ep->meta.swa_start;
        best.swa_count = ep->meta.swa_count;
        best.df_start = ep->meta.df_start;
        best.df_count = ep->meta.df_count;
        best.max_written_pos = ep->meta.max_written_pos;
        best.swa_from = ep->meta.swa_from;
        best.df_ctx_pos = ep->meta.df_ctx_pos;
        best.df_from = ep->meta.df_from;
        best.page_mark = ep->meta.page_mark;
        best.asked_rows = ep->meta.asked_rows;
        best.mark_asked_rows = ep->meta.mark_asked_rows;
        best.mark_words_hash = ep->meta.mark_words_hash;
        best.mark_swa_start = ep->meta.mark_swa_start;
        best.mark_swa_count = ep->meta.mark_swa_count;
        best.mark_df_start = ep->meta.mark_df_start;
        best.mark_df_count = ep->meta.mark_df_count;
        best_lru = ep->lru_seq;
        best_entry = ep.get();
      }
    }

    if (best_entry != nullptr) {
      best_entry->lru_seq = ++lru_clock_;
      best_entry->last_used_at = now;
      total_hits_.fetch_add(1, std::memory_order_relaxed);
    } else {
      total_misses_.fetch_add(1, std::memory_order_relaxed);
    }
    return best;
  }

  [[nodiscard]] std::shared_ptr<FerryVaultEntry> get_snapshot(
      const FerryDigest256& ns_tag, uint64_t snap_uid) noexcept {
    const auto now = std::chrono::steady_clock::now();
    std::unique_lock<std::shared_mutex> lk(mu_);
    prune_expired_locked(now);
    auto it = entries_.find(snap_uid);
    if (it == entries_.end() || it->second->meta.ns_tag != ns_tag) return nullptr;
    it->second->lru_seq = ++lru_clock_;
    it->second->last_used_at = now;
    total_gets_.fetch_add(1, std::memory_order_relaxed);
    return it->second;
  }

  bool drop_snapshot(const FerryDigest256& ns_tag, uint64_t snap_uid) noexcept {
    std::unique_lock<std::shared_mutex> lk(mu_);
    auto it = entries_.find(snap_uid);
    if (it == entries_.end() || it->second->meta.ns_tag != ns_tag) return false;
    release_entry_accounting_locked(it->second.get());
    entries_.erase(it);
    return true;
  }

  [[nodiscard]] bool mount_split_kv(
      std::shared_ptr<FerrySplitKvSession> sess, uint64_t& out_session_uid, std::string& err) {
    if (!sess) {
      err = "null split-KV session";
      return false;
    }
    const auto now = std::chrono::steady_clock::now();
    std::unique_lock<std::shared_mutex> lk(mu_);
    prune_expired_locked(now);
    if (sess->hdr.from_snap_uid != 0u) {
      auto it = entries_.find(sess->hdr.from_snap_uid);
      if (it == entries_.end() || it->second->meta.ns_tag != sess->hdr.ns_tag) {
        err = "mount_split_kv referenced missing or unauthorized snapshot";
        return false;
      }
      const auto& snap = it->second;
      if (sess->hdr.n_tokens <= 0 || sess->hdr.n_tokens > snap->meta.full_tokens) {
        err = "mount_split_kv n_tokens exceeds backing snapshot full_tokens";
        return false;
      }
      if (snap->meta.full_lo_layers <= 0 || snap->meta.full_lo_layers > 1024 ||
          snap->meta.n_kv_heads <= 0 || snap->meta.n_heads <= 0 ||
          (snap->meta.n_heads % snap->meta.n_kv_heads) != 0 || snap->meta.head_dim != 128) {
        err = "mount_split_kv backing snapshot has invalid head/layer geometry";
        return false;
      }
      if (snap->meta.full_lo_k_mode > static_cast<uint8_t>(FerryKvMode::Tq8) ||
          snap->meta.full_lo_v_mode > static_cast<uint8_t>(FerryKvMode::Tq8) ||
          snap->meta.full_lo_k_rb < min_kv_row_bytes(static_cast<FerryKvMode>(snap->meta.full_lo_k_mode), snap->meta.n_kv_heads) ||
          snap->meta.full_lo_v_rb < min_kv_row_bytes(static_cast<FerryKvMode>(snap->meta.full_lo_v_mode), snap->meta.n_kv_heads)) {
        err = "mount_split_kv backing snapshot has invalid KV row layout";
        return false;
      }
      if (!validate_slab_bytes(snap->meta.full_lo_layers, snap->meta.full_tokens, snap->meta.full_lo_k_rb,
                               snap->full_k.size(), "mount_split_kv backing full_k", err) ||
          !validate_slab_bytes(snap->meta.full_lo_layers, snap->meta.full_tokens, snap->meta.full_lo_v_rb,
                               snap->full_v.size(), "mount_split_kv backing full_v", err)) {
        return false;
      }
      sess->backing_snap = snap;
      sess->hdr.n_layers = snap->meta.full_lo_layers;
      sess->hdr.n_heads = snap->meta.n_heads;
      sess->hdr.n_kv_heads = snap->meta.n_kv_heads;
      sess->hdr.head_dim = snap->meta.head_dim;
      sess->hdr.k_mode = snap->meta.full_lo_k_mode;
      sess->hdr.v_mode = snap->meta.full_lo_v_mode;
      sess->hdr.k_row_bytes = snap->meta.full_lo_k_rb;
      sess->hdr.v_row_bytes = snap->meta.full_lo_v_rb;
      sess->ttl_s = snap->meta.ttl_s;
      sess->total_bytes = 0u;  // Zero-copy share with Vault entry!
      snap->lru_seq = ++lru_clock_;
      snap->last_used_at = now;
    } else {
      uint64_t dummy_sum = 0u;
      if (!validate_split_kv_hdr(sess->hdr, /*check_slabs=*/true, dummy_sum, err) ||
          sess->owned_k.size() != sess->hdr.k_slab_bytes ||
          sess->owned_v.size() != sess->hdr.v_slab_bytes) {
        if (err.empty()) err = "mount_split_kv invalid session slabs";
        return false;
      }
      if (sess->total_bytes > max_vault_bytes_ || !evict_until_fits_locked(sess->total_bytes)) {
        err = "insufficient vault capacity for split-KV session";
        return false;
      }
      used_bytes_ += sess->total_bytes;
    }

    uint64_t uid = sess->hdr.session_uid;
    if (uid != 0u) {
      auto old = split_sessions_.find(uid);
      if (old != split_sessions_.end() && old->second->hdr.ns_tag == sess->hdr.ns_tag) {
        release_session_accounting_locked(old->second.get());
        split_sessions_.erase(old);
      } else {
        uid = next_session_uid_++;
      }
    } else {
      uid = next_session_uid_++;
    }
    sess->hdr.session_uid = uid;
    sess->lru_seq = ++lru_clock_;
    sess->last_used_at = now;
    split_sessions_[uid] = std::move(sess);
    out_session_uid = uid;
    return true;
  }

  bool drop_split_kv(const FerryDigest256& ns_tag, uint64_t session_uid) noexcept {
    std::unique_lock<std::shared_mutex> lk(mu_);
    auto it = split_sessions_.find(session_uid);
    if (it == split_sessions_.end() || it->second->hdr.ns_tag != ns_tag) return false;
    release_session_accounting_locked(it->second.get());
    split_sessions_.erase(it);
    return true;
  }

  [[nodiscard]] bool eval_split_kv_nope(
      const FerryEvalSplitKvReqHdr& req,
      std::span<const uint8_t> q_bytes,
      std::vector<float>& out_o,
      std::vector<float>& out_m,
      std::vector<float>& out_l,
      double& out_compute_us,
      std::string& err) {
    std::shared_ptr<FerrySplitKvSession> sess;
    int32_t backing_stride_tokens = 0;
    {
      const auto now = std::chrono::steady_clock::now();
      std::unique_lock<std::shared_mutex> lk(mu_);
      prune_expired_locked(now);
      auto it = split_sessions_.find(req.session_uid);
      if (it == split_sessions_.end() || it->second->hdr.ns_tag != req.ns_tag) {
        err = "unknown or unauthorized split-KV session_uid";
        return false;
      }
      sess = it->second;
      sess->lru_seq = ++lru_clock_;
      sess->last_used_at = now;
      if (sess->backing_snap) {
        sess->backing_snap->lru_seq = lru_clock_;
        sess->backing_snap->last_used_at = now;
      }
      backing_stride_tokens = sess->backing_snap ? sess->backing_snap->meta.full_tokens : sess->hdr.n_tokens;
    }

    if (req.full_layer_idx < 0 || req.full_layer_idx >= sess->hdr.n_layers) {
      err = "full_layer_idx out of range";
      return false;
    }
    if (req.t_end < 0 || req.t_end > sess->hdr.n_tokens || req.M <= 0 || req.M > 256 || req.head_dim != 128) {
      err = "invalid eval_split_kv_nope dimensions";
      return false;
    }
    if (req.n_heads <= 0 || sess->hdr.n_kv_heads <= 0 ||
        req.n_heads != sess->hdr.n_heads || (req.n_heads % sess->hdr.n_kv_heads) != 0) {
      err = "eval_split_kv_nope invalid n_heads geometry";
      return false;
    }
    if (backing_stride_tokens < sess->hdr.n_tokens) {
      err = "eval_split_kv_nope invalid backing stride";
      return false;
    }
    uint64_t k_need_end = 0u;
    uint64_t v_need_end = 0u;
    uint64_t row_off = 0u;
    if (!checked_mul_u64(static_cast<uint64_t>(req.full_layer_idx), static_cast<uint64_t>(backing_stride_tokens), row_off) ||
        !checked_add_u64(row_off, static_cast<uint64_t>(req.t_end), row_off) ||
        !checked_mul_u64(row_off, sess->hdr.k_row_bytes, k_need_end) ||
        !checked_mul_u64(row_off, sess->hdr.v_row_bytes, v_need_end) ||
        k_need_end > sess->k_size() || v_need_end > sess->v_size()) {
      err = "eval_split_kv_nope backing KV slab smaller than requested range";
      return false;
    }

    const size_t q_elems = static_cast<size_t>(req.M) * static_cast<size_t>(req.n_heads) * 128u;
    const size_t expect_q_bytes = q_elems * (req.q_is_fp16 ? sizeof(uint16_t) : sizeof(float));
    if (q_bytes.size() != expect_q_bytes) {
      err = "eval_split_kv_nope Q byte size mismatch";
      return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> q_f32(q_elems);
    if (req.q_is_fp16 != 0u) {
      const auto* qh = reinterpret_cast<const uint16_t*>(q_bytes.data());
      for (size_t i = 0; i < q_elems; ++i) q_f32[i] = ferry_f16_to_f32(qh[i]);
    } else if (expect_q_bytes > 0u) {
      std::memcpy(q_f32.data(), q_bytes.data(), expect_q_bytes);
    }

    const size_t total_qh = static_cast<size_t>(req.M) * static_cast<size_t>(req.n_heads);
    out_o.resize(total_qh * 128u);
    out_m.resize(total_qh);
    out_l.resize(total_qh);

    const uint8_t* k_layer = sess->k_ptr() +
        static_cast<size_t>(req.full_layer_idx) * static_cast<size_t>(backing_stride_tokens) * sess->hdr.k_row_bytes;
    const uint8_t* v_layer = sess->v_ptr() +
        static_cast<size_t>(req.full_layer_idx) * static_cast<size_t>(backing_stride_tokens) * sess->hdr.v_row_bytes;

    compute_nope_split_kv_layer(
        &pool_,
        q_f32.data(),
        k_layer,
        v_layer,
        req.t_end,
        req.M,
        req.n_heads,
        sess->hdr.n_kv_heads,
        sess->hdr.k_row_bytes,
        sess->hdr.v_row_bytes,
        static_cast<FerryKvMode>(sess->hdr.k_mode),
        static_cast<FerryKvMode>(sess->hdr.v_mode),
        out_o.data(),
        out_m.data(),
        out_l.data());

    const auto t1 = std::chrono::steady_clock::now();
    out_compute_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    last_split_eval_us_.store(out_compute_us, std::memory_order_relaxed);
    total_split_evals_.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

 private:
  [[nodiscard]] bool is_entry_pinned_locked(const FerryVaultEntry* ep) const noexcept {
    if (ep == nullptr) return false;
    for (const auto& [uid, sp] : split_sessions_) {
      (void)uid;
      if (sp->backing_snap.get() == ep) return true;
    }
    return false;
  }

  // When an entry is removed from entries_ while referenced by active Split-KV sessions,
  // transfer its byte accounting onto the first referencing session so used_bytes_ stays exact.
  void release_entry_accounting_locked(const FerryVaultEntry* ep) noexcept {
    if (ep == nullptr || ep->total_bytes == 0u) return;
    for (auto& [uid, sp] : split_sessions_) {
      (void)uid;
      if (sp->backing_snap.get() == ep) {
        sp->total_bytes += ep->total_bytes;
        return;
      }
    }
    used_bytes_ -= std::min(used_bytes_, ep->total_bytes);
  }

  // When a Split-KV session is removed, keep backing_snap byte accounting if another
  // live Split-KV session still holds it (and it is no longer in entries_).
  void release_session_accounting_locked(const FerrySplitKvSession* sess) noexcept {
    if (sess == nullptr || sess->total_bytes == 0u) return;
    if (sess->backing_snap) {
      for (auto& [uid, sp] : split_sessions_) {
        (void)uid;
        if (sp.get() != sess && sp->backing_snap.get() == sess->backing_snap.get()) {
          sp->total_bytes += sess->total_bytes;
          return;
        }
      }
    }
    used_bytes_ -= std::min(used_bytes_, sess->total_bytes);
  }

  void prune_expired_locked(std::chrono::steady_clock::time_point now) noexcept {
    for (auto it = split_sessions_.begin(); it != split_sessions_.end(); ) {
      const uint32_t ttl_s = it->second->ttl_s;
      if (ttl_s > 0u && (now - it->second->last_used_at) >= std::chrono::seconds(ttl_s)) {
        release_session_accounting_locked(it->second.get());
        it = split_sessions_.erase(it);
        total_evictions_.fetch_add(1, std::memory_order_relaxed);
      } else {
        ++it;
      }
    }
    for (auto it = entries_.begin(); it != entries_.end(); ) {
      const uint32_t ttl_s = it->second->meta.ttl_s;
      if (ttl_s > 0u && (now - it->second->last_used_at) >= std::chrono::seconds(ttl_s) &&
          !is_entry_pinned_locked(it->second.get())) {
        used_bytes_ -= std::min(used_bytes_, it->second->total_bytes);
        it = entries_.erase(it);
        total_evictions_.fetch_add(1, std::memory_order_relaxed);
      } else {
        ++it;
      }
    }
  }

  bool evict_until_fits_locked(uint64_t need) noexcept {
    while (used_bytes_ + need > max_vault_bytes_) {
      uint64_t oldest_seq = std::numeric_limits<uint64_t>::max();
      uint64_t victim_uid = 0;
      bool victim_is_sess = false;

      for (const auto& [uid, ep] : entries_) {
        if (!is_entry_pinned_locked(ep.get()) && ep->lru_seq < oldest_seq) {
          oldest_seq = ep->lru_seq;
          victim_uid = uid;
          victim_is_sess = false;
        }
      }
      for (const auto& [uid, sp] : split_sessions_) {
        if (sp->total_bytes > 0u && sp->lru_seq < oldest_seq) {
          oldest_seq = sp->lru_seq;
          victim_uid = uid;
          victim_is_sess = true;
        }
      }
      if (victim_uid == 0u) {
        for (const auto& [uid, sp] : split_sessions_) {
          if (sp->lru_seq < oldest_seq) {
            oldest_seq = sp->lru_seq;
            victim_uid = uid;
            victim_is_sess = true;
          }
        }
      }
      if (victim_uid == 0u) return false;
      if (victim_is_sess) {
        auto it = split_sessions_.find(victim_uid);
        release_session_accounting_locked(it->second.get());
        split_sessions_.erase(it);
      } else {
        auto it = entries_.find(victim_uid);
        used_bytes_ -= std::min(used_bytes_, it->second->total_bytes);
        entries_.erase(it);
      }
      total_evictions_.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
  }

  uint64_t max_vault_bytes_ = 0;
  mutable FerryThreadPool pool_;
  mutable std::shared_mutex mu_;
  uint64_t used_bytes_ = 0;
  uint64_t next_uid_ = 1;
  uint64_t next_session_uid_ = 1;
  uint64_t lru_clock_ = 0;
  std::unordered_map<uint64_t, std::shared_ptr<FerryVaultEntry>> entries_;
  std::unordered_map<uint64_t, std::shared_ptr<FerrySplitKvSession>> split_sessions_;

  std::atomic<uint64_t> total_puts_{0};
  std::atomic<uint64_t> total_gets_{0};
  std::atomic<uint64_t> total_hits_{0};
  std::atomic<uint64_t> total_misses_{0};
  std::atomic<uint64_t> total_evictions_{0};
  std::atomic<uint64_t> total_split_evals_{0};
  std::atomic<uint64_t> bytes_rx_{0};
  std::atomic<uint64_t> bytes_tx_{0};
  std::atomic<double> last_split_eval_us_{0.0};
};

// ---------------------------------------------------------------------------
// Spoke-Side Client (MuseFerryClient): Dual-Lane P0/P1 Multiplexed Connector
// ---------------------------------------------------------------------------
struct FerryClientTelemetry {
  bool configured = false;
  bool connected = false;
  std::string endpoint;
  uint64_t puts = 0;
  uint64_t gets = 0;
  uint64_t match_hits = 0;
  uint64_t match_misses = 0;
  uint64_t split_mounts = 0;
  uint64_t split_evals = 0;
  uint64_t fallbacks = 0;
  uint64_t bytes_tx = 0;
  uint64_t bytes_rx = 0;
  double last_put_ms = 0.0;
  double last_get_ms = 0.0;
  double last_split_step_ms = 0.0;
};

#if ANNUL_FERRY_HAS_POSIX_SOCKETS

class MuseFerryClient {
 public:
  MuseFerryClient(std::string endpoint, std::string tenant_salt, std::string auth_key = {})
      : endpoint_(std::move(endpoint)),
        tenant_salt_(std::move(tenant_salt)),
        auth_key_(std::move(auth_key)) {}

  ~MuseFerryClient() { disconnect(); }

  MuseFerryClient(const MuseFerryClient&) = delete;
  MuseFerryClient& operator=(const MuseFerryClient&) = delete;

  [[nodiscard]] const std::string& endpoint() const noexcept { return endpoint_; }
  [[nodiscard]] const std::string& tenant_salt() const noexcept { return tenant_salt_; }
  [[nodiscard]] const std::string& auth_key() const noexcept { return auth_key_; }

  void attach_connected_fds(int p0_fd, int p1_fd) noexcept {
    disconnect();
    if (p0_fd >= 0) ferry_configure_socket(p0_fd, /*bulk_lane=*/false, 5000);
    if (p1_fd >= 0) ferry_configure_socket(p1_fd, /*bulk_lane=*/true, 30000);
    p0_fd_ = p0_fd;
    p1_fd_ = p1_fd;
    p0_authed_ = auth_key_.empty();
    p1_authed_ = auth_key_.empty();
    connected_.store(p0_fd >= 0 || p1_fd >= 0, std::memory_order_relaxed);
    if (p0_fd >= 0 || p1_fd >= 0) {
      next_retry_at_ = std::chrono::steady_clock::time_point::max();
    }
  }

  bool connect_lanes(std::string& err) {
    std::lock_guard<std::mutex> lk0(p0_mu_);
    std::lock_guard<std::mutex> lk1(p1_mu_);
    return ensure_p0_locked(err) && ensure_p1_locked(err);
  }

  void disconnect() noexcept {
    {
      std::lock_guard<std::mutex> lk0(p0_mu_);
      ferry_close_fd(p0_fd_);
      p0_authed_ = false;
    }
    {
      std::lock_guard<std::mutex> lk1(p1_mu_);
      ferry_close_fd(p1_fd_);
      p1_authed_ = false;
    }
    connected_.store(false, std::memory_order_relaxed);
  }

  [[nodiscard]] FerryClientTelemetry telemetry() const noexcept {
    FerryClientTelemetry t{};
    t.configured = !endpoint_.empty();
    t.connected = connected_.load(std::memory_order_relaxed);
    t.endpoint = endpoint_;
    t.puts = puts_.load(std::memory_order_relaxed);
    t.gets = gets_.load(std::memory_order_relaxed);
    t.match_hits = match_hits_.load(std::memory_order_relaxed);
    t.match_misses = match_misses_.load(std::memory_order_relaxed);
    t.split_mounts = split_mounts_.load(std::memory_order_relaxed);
    t.split_evals = split_evals_.load(std::memory_order_relaxed);
    t.fallbacks = fallbacks_.load(std::memory_order_relaxed);
    t.bytes_tx = bytes_tx_.load(std::memory_order_relaxed);
    t.bytes_rx = bytes_rx_.load(std::memory_order_relaxed);
    t.last_put_ms = last_put_ms_.load(std::memory_order_relaxed);
    t.last_get_ms = last_get_ms_.load(std::memory_order_relaxed);
    t.last_split_step_ms = last_split_step_ms_.load(std::memory_order_relaxed);
    return t;
  }

  void record_split_step_ms(double ms) noexcept {
    last_split_step_ms_.store(ms, std::memory_order_relaxed);
  }

  [[nodiscard]] bool ping(double& out_rtt_us, std::string& err) {
    std::lock_guard<std::mutex> lk(p0_mu_);
    if (!ensure_p0_locked(err)) return fail_p0_locked();
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t nonce = 0x414E465950494E47ull;
    const FerryConstSpan sp{&nonce, sizeof(nonce)};
    uint64_t tx = 0, rx = 0;
    if (!ferry_send_message(p0_fd_, FerryPrio::P2_Control, FerryOp::Ping, ++stream_seq_, std::span(&sp, 1), err, &tx)) {
      return fail_p0_locked();
    }
    FerryOp rop{};
    uint32_t rsid = 0;
    std::vector<uint8_t> rpay;
    if (!ferry_recv_message(p0_fd_, rop, rsid, rpay, 1024u, err, &rx)) {
      return fail_p0_locked();
    }
    if (rop == FerryOp::ErrorResp) {
      err.assign(reinterpret_cast<const char*>(rpay.data()), rpay.size());
      return fail_p0_locked();
    }
    if (rop != FerryOp::Pong) {
      err = "unexpected Pong response";
      return fail_p0_locked();
    }
    bytes_tx_.fetch_add(tx, std::memory_order_relaxed);
    bytes_rx_.fetch_add(rx, std::memory_order_relaxed);
    out_rtt_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    return true;
  }

  [[nodiscard]] bool fetch_hub_stats(FerryHubStatsWire& out, std::string& err) {
    std::lock_guard<std::mutex> lk(p0_mu_);
    if (!ensure_p0_locked(err)) return fail_p0_locked();
    uint64_t tx = 0, rx = 0;
    if (!ferry_send_message(p0_fd_, FerryPrio::P2_Control, FerryOp::GetStats, ++stream_seq_, {}, err, &tx)) {
      return fail_p0_locked();
    }
    FerryOp rop{};
    uint32_t rsid = 0;
    std::vector<uint8_t> rpay;
    if (!ferry_recv_message(p0_fd_, rop, rsid, rpay, 4096u, err, &rx)) {
      return fail_p0_locked();
    }
    if (rop == FerryOp::ErrorResp) {
      err.assign(reinterpret_cast<const char*>(rpay.data()), rpay.size());
      return fail_p0_locked();
    }
    if (rop != FerryOp::StatsResp || rpay.size() != sizeof(FerryHubStatsWire)) {
      err = "unexpected StatsResp response";
      return fail_p0_locked();
    }
    bytes_tx_.fetch_add(tx, std::memory_order_relaxed);
    bytes_rx_.fetch_add(rx, std::memory_order_relaxed);
    std::memcpy(&out, rpay.data(), sizeof(out));
    return true;
  }

  // Streams a linearized snapshot (8 main KV slabs + 4 optional turn_mark slabs) over Lane P1.
  [[nodiscard]] bool put_snapshot(
      const FerrySnapshotWireMeta& meta,
      std::span<const int32_t> tokens,
      std::span<const FerryConstSpan> slabs_12,
      uint64_t& out_snap_uid,
      std::string& err) {
    if (slabs_12.size() != 12u) {
      err = "put_snapshot expects 12 slab spans";
      return false;
    }
    std::lock_guard<std::mutex> lk(p1_mu_);
    if (!ensure_p1_locked(err)) return fail_p1_locked();
    const auto t0 = std::chrono::steady_clock::now();

    std::array<FerryConstSpan, 14> parts{};
    parts[0] = {&meta, sizeof(meta)};
    parts[1] = {tokens.data(), tokens.size() * sizeof(int32_t)};
    for (size_t i = 0; i < 12u; ++i) parts[2u + i] = slabs_12[i];

    uint64_t tx = 0, rx = 0;
    if (!ferry_send_message(p1_fd_, FerryPrio::P1_VaultBulk, FerryOp::PutSnapshot, ++stream_seq_, parts, err, &tx)) {
      return fail_p1_locked();
    }
    FerryOp rop{};
    uint32_t rsid = 0;
    std::vector<uint8_t> rpay;
    if (!ferry_recv_message(p1_fd_, rop, rsid, rpay, 4096u, err, &rx)) {
      return fail_p1_locked();
    }
    bytes_tx_.fetch_add(tx, std::memory_order_relaxed);
    bytes_rx_.fetch_add(rx, std::memory_order_relaxed);
    if (rop == FerryOp::ErrorResp) {
      err.assign(reinterpret_cast<const char*>(rpay.data()), rpay.size());
      return false;
    }
    if (rop != FerryOp::PutSnapshotResp || rpay.size() != sizeof(uint64_t)) {
      err = "unexpected PutSnapshotResp";
      return fail_p1_locked();
    }
    std::memcpy(&out_snap_uid, rpay.data(), sizeof(uint64_t));
    puts_.fetch_add(1, std::memory_order_relaxed);
    last_put_ms_.store(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    return true;
  }

  // Sub-200us prefix discovery over Lane P0 (never queued behind P1 bulk uploads!).
  [[nodiscard]] bool match_prefix(
      const FerryDigest256& ns_tag,
      uint64_t head_hash,
      uint64_t arch_geom_sig,
      std::span<const int32_t> prompt_tokens,
      bool allow_standby,
      FerryMatchRespHdr& out_match,
      std::string& err,
      std::vector<int32_t>* out_snap_tokens = nullptr) {
    out_match = FerryMatchRespHdr{};
    if (out_snap_tokens) out_snap_tokens->clear();
    std::lock_guard<std::mutex> lk(p0_mu_);
    if (!ensure_p0_locked(err)) return fail_p0_locked();

    FerryMatchReqHdr req{};
    req.ns_tag = ns_tag;
    req.head_hash = head_hash;
    req.arch_geom_sig = arch_geom_sig;
    req.n_tokens = static_cast<int32_t>(prompt_tokens.size());
    req.allow_standby = allow_standby ? 1u : 0u;

    std::array<FerryConstSpan, 2> parts{{
        {&req, sizeof(req)},
        {prompt_tokens.data(), prompt_tokens.size() * sizeof(int32_t)},
    }};
    uint64_t tx = 0, rx = 0;
    if (!ferry_send_message(p0_fd_, FerryPrio::P0_SplitKv, FerryOp::MatchPrefix, ++stream_seq_, parts, err, &tx)) {
      return fail_p0_locked();
    }
    FerryOp rop{};
    uint32_t rsid = 0;
    std::vector<uint8_t> rpay;
    if (!ferry_recv_message(p0_fd_, rop, rsid, rpay, 16u << 20, err, &rx)) {
      return fail_p0_locked();
    }
    bytes_tx_.fetch_add(tx, std::memory_order_relaxed);
    bytes_rx_.fetch_add(rx, std::memory_order_relaxed);
    if (rop == FerryOp::ErrorResp) {
      err.assign(reinterpret_cast<const char*>(rpay.data()), rpay.size());
      return fail_p0_locked();
    }
    if (rop != FerryOp::MatchPrefixResp || rpay.size() < sizeof(FerryMatchRespHdr)) {
      err = "unexpected MatchPrefixResp";
      return fail_p0_locked();
    }
    std::memcpy(&out_match, rpay.data(), sizeof(out_match));
    const size_t tok_bytes = rpay.size() - sizeof(FerryMatchRespHdr);
    if (out_match.snap_uid != 0u) {
      if (tok_bytes == static_cast<size_t>(std::max(0, out_match.snap_total_tokens)) * sizeof(int32_t) &&
          out_snap_tokens != nullptr && tok_bytes > 0u) {
        out_snap_tokens->resize(static_cast<size_t>(out_match.snap_total_tokens));
        std::memcpy(out_snap_tokens->data(), rpay.data() + sizeof(FerryMatchRespHdr), tok_bytes);
      }
      match_hits_.fetch_add(1, std::memory_order_relaxed);
    } else {
      match_misses_.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
  }

  // Streams a remote snapshot slice directly into caller-allocated GPU/UMA buffers over Lane P1.
  template <typename PrepareDestFn>
  [[nodiscard]] bool get_snapshot_into(
      const FerryGetReqHdr& req,
      FerrySnapshotWireMeta& out_meta,
      std::vector<int32_t>& out_tokens,
      PrepareDestFn&& prepare_dest,
      std::string& err) {
    std::lock_guard<std::mutex> lk(p1_mu_);
    if (!ensure_p1_locked(err)) return fail_p1_locked();
    const auto t0 = std::chrono::steady_clock::now();

    const FerryConstSpan sp{&req, sizeof(req)};
    uint64_t tx = 0, rx = 0;
    if (!ferry_send_message(p1_fd_, FerryPrio::P1_VaultBulk, FerryOp::GetSnapshot, ++stream_seq_, std::span(&sp, 1), err, &tx)) {
      return fail_p1_locked();
    }

    FerryOp rop{};
    uint32_t rsid = 0;
    std::vector<uint8_t> pfx;
    const bool ok = ferry_recv_streaming(
        p1_fd_, rop, rsid, sizeof(FerrySnapshotWireMeta), pfx,
        [&](const std::vector<uint8_t>& hdr_bytes, std::vector<FerryMutSpan>& dst_spans, std::string& cb_err) -> bool {
          if (rop != FerryOp::GetSnapshotResp || hdr_bytes.size() != sizeof(FerrySnapshotWireMeta)) {
            cb_err = "unexpected GetSnapshotResp header";
            return false;
          }
          std::memcpy(&out_meta, hdr_bytes.data(), sizeof(out_meta));
          if (out_meta.n_tokens < 0 || out_meta.n_tokens > 2097152) {
            cb_err = "GetSnapshotResp n_tokens out of range";
            return false;
          }
          out_tokens.resize(static_cast<size_t>(out_meta.n_tokens));
          dst_spans.clear();
          dst_spans.push_back({out_tokens.data(), out_tokens.size() * sizeof(int32_t)});
          return prepare_dest(out_meta, dst_spans, cb_err);
        },
        err, &rx);
    bytes_tx_.fetch_add(tx, std::memory_order_relaxed);
    bytes_rx_.fetch_add(rx, std::memory_order_relaxed);
    if (!ok) {
      if (rop != FerryOp::ErrorResp) (void)fail_p1_locked();
      return false;
    }
    gets_.fetch_add(1, std::memory_order_relaxed);
    last_get_ms_.store(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    return true;
  }

  bool drop_snapshot(const FerryDigest256& ns_tag, uint64_t snap_uid) noexcept {
    if (snap_uid == 0u) return true;
    std::lock_guard<std::mutex> lk(p0_mu_);
    std::string err;
    if (!ensure_p0_locked(err)) return false;
    struct DropPayload {
      FerryDigest256 ns{};
      uint64_t uid = 0;
    } dp{ns_tag, snap_uid};
    const FerryConstSpan sp{&dp, sizeof(dp)};
    uint64_t tx = 0, rx = 0;
    if (!ferry_send_message(p0_fd_, FerryPrio::P2_Control, FerryOp::DropSnapshot, ++stream_seq_, std::span(&sp, 1), err, &tx)) {
      return fail_p0_locked();
    }
    FerryOp rop{};
    uint32_t rsid = 0;
    std::vector<uint8_t> rpay;
    if (!ferry_recv_message(p0_fd_, rop, rsid, rpay, 256u, err, &rx)) {
      return fail_p0_locked();
    }
    bytes_tx_.fetch_add(tx, std::memory_order_relaxed);
    bytes_rx_.fetch_add(rx, std::memory_order_relaxed);
    return rop == FerryOp::DropSnapshotResp && rpay.size() == 1u && rpay[0] != 0u;
  }

  // Mounts a 13-layer NoPE Split-KV session on the Hub (either zero-copy from a Vault snap_uid,
  // or uploading contiguous [n_layers, n_tokens, row_bytes] K and V slabs over Lane P1).
  [[nodiscard]] bool mount_split_kv(
      const FerryMountSplitKvHdr& hdr,
      const void* k_slab,
      const void* v_slab,
      uint64_t& out_session_uid,
      std::string& err) {
    std::lock_guard<std::mutex> lk(p1_mu_);
    if (!ensure_p1_locked(err)) return fail_p1_locked();

    std::vector<FerryConstSpan> parts;
    parts.push_back({&hdr, sizeof(hdr)});
    if (hdr.from_snap_uid == 0u) {
      if (hdr.k_slab_bytes > 0u) parts.push_back({k_slab, static_cast<size_t>(hdr.k_slab_bytes)});
      if (hdr.v_slab_bytes > 0u) parts.push_back({v_slab, static_cast<size_t>(hdr.v_slab_bytes)});
    }
    uint64_t tx = 0, rx = 0;
    if (!ferry_send_message(p1_fd_, FerryPrio::P1_VaultBulk, FerryOp::MountSplitKv, ++stream_seq_, parts, err, &tx)) {
      return fail_p1_locked();
    }
    FerryOp rop{};
    uint32_t rsid = 0;
    std::vector<uint8_t> rpay;
    if (!ferry_recv_message(p1_fd_, rop, rsid, rpay, 4096u, err, &rx)) {
      return fail_p1_locked();
    }
    bytes_tx_.fetch_add(tx, std::memory_order_relaxed);
    bytes_rx_.fetch_add(rx, std::memory_order_relaxed);
    if (rop == FerryOp::ErrorResp) {
      err.assign(reinterpret_cast<const char*>(rpay.data()), rpay.size());
      return false;
    }
    if (rop != FerryOp::MountSplitKvResp || rpay.size() != sizeof(FerryMountSplitKvResp)) {
      err = "unexpected MountSplitKvResp";
      return fail_p1_locked();
    }
    FerryMountSplitKvResp resp{};
    std::memcpy(&resp, rpay.data(), sizeof(resp));
    out_session_uid = resp.session_uid;
    split_mounts_.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  bool drop_split_kv(const FerryDigest256& ns_tag, uint64_t session_uid) noexcept {
    if (session_uid == 0u) return true;
    std::lock_guard<std::mutex> lk(p0_mu_);
    std::string err;
    if (!ensure_p0_locked(err)) return false;
    struct DropPayload {
      FerryDigest256 ns{};
      uint64_t uid = 0;
    } dp{ns_tag, session_uid};
    const FerryConstSpan sp{&dp, sizeof(dp)};
    uint64_t tx = 0, rx = 0;
    if (!ferry_send_message(p0_fd_, FerryPrio::P2_Control, FerryOp::DropSplitKv, ++stream_seq_, std::span(&sp, 1), err, &tx)) {
      return fail_p0_locked();
    }
    FerryOp rop{};
    uint32_t rsid = 0;
    std::vector<uint8_t> rpay;
    if (!ferry_recv_message(p0_fd_, rop, rsid, rpay, 256u, err, &rx)) {
      return fail_p0_locked();
    }
    bytes_tx_.fetch_add(tx, std::memory_order_relaxed);
    bytes_rx_.fetch_add(rx, std::memory_order_relaxed);
    return rop == FerryOp::DropSplitKvResp && rpay.size() == 1u && rpay[0] != 0u;
  }

  // Asynchronous two-phase Lane P0 Split-KV dispatch so Strix overlaps local GPU split kernel
  // execution with the remote peer's NoPE Split-KV evaluation over USB4!
  [[nodiscard]] bool begin_eval_split_kv_nope(
      const FerryDigest256& ns_tag,
      uint64_t session_uid,
      int32_t full_layer_idx,
      int32_t t_end,
      int32_t M,
      int32_t n_heads,
      std::span<const uint16_t> q_rot_fp16,
      std::string& err) {
    p0_mu_.lock();
    p0_inflight_ = false;
    if (!ensure_p0_locked(err)) {
      (void)fail_p0_locked();
      p0_mu_.unlock();
      return false;
    }
    FerryEvalSplitKvReqHdr req{};
    req.ns_tag = ns_tag;
    req.session_uid = session_uid;
    req.full_layer_idx = full_layer_idx;
    req.t_end = t_end;
    req.M = M;
    req.n_heads = n_heads;
    req.head_dim = 128;
    req.q_is_fp16 = 1u;

    std::array<FerryConstSpan, 2> parts{{
        {&req, sizeof(req)},
        {q_rot_fp16.data(), q_rot_fp16.size() * sizeof(uint16_t)},
    }};
    uint64_t tx = 0;
    if (!ferry_send_message(p0_fd_, FerryPrio::P0_SplitKv, FerryOp::EvalSplitKvNope, ++stream_seq_, parts, err, &tx)) {
      (void)fail_p0_locked();
      p0_mu_.unlock();
      return false;
    }
    bytes_tx_.fetch_add(tx, std::memory_order_relaxed);
    p0_inflight_ = true;
    return true;
  }

  [[nodiscard]] bool finish_eval_split_kv_nope(
      int32_t expect_M,
      int32_t expect_n_heads,
      float* __restrict__ out_o,
      float* __restrict__ out_m,
      float* __restrict__ out_l,
      std::string& err) {
    if (!p0_inflight_) {
      err = "finish_eval_split_kv_nope called with no in-flight request";
      return false;
    }
    p0_inflight_ = false;
    struct UnlockGuard {
      std::mutex& m;
      ~UnlockGuard() { m.unlock(); }
    } guard{p0_mu_};

    FerryOp rop{};
    uint32_t rsid = 0;
    std::vector<uint8_t> rpay;
    uint64_t rx = 0;
    if (!ferry_recv_message(p0_fd_, rop, rsid, rpay, kFerryMaxControlBytes, err, &rx)) {
      return fail_p0_locked();
    }
    bytes_rx_.fetch_add(rx, std::memory_order_relaxed);
    if (rop == FerryOp::ErrorResp) {
      err.assign(reinterpret_cast<const char*>(rpay.data()), rpay.size());
      fallbacks_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    const size_t qh = static_cast<size_t>(expect_M) * static_cast<size_t>(expect_n_heads);
    const size_t o_bytes = qh * 128u * sizeof(float);
    const size_t ml_bytes = qh * sizeof(float);
    const size_t expect_total = sizeof(FerryEvalSplitKvRespHdr) + o_bytes + 2u * ml_bytes;
    if (rop != FerryOp::EvalSplitKvNopeResp || rpay.size() != expect_total) {
      err = "unexpected EvalSplitKvNopeResp payload size";
      return fail_p0_locked();
    }
    const uint8_t* p = rpay.data() + sizeof(FerryEvalSplitKvRespHdr);
    std::memcpy(out_o, p, o_bytes);
    std::memcpy(out_m, p + o_bytes, ml_bytes);
    std::memcpy(out_l, p + o_bytes + ml_bytes, ml_bytes);
    split_evals_.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

 private:
  bool authenticate_fd_locked(int fd, std::string& err) {
    if (auth_key_.empty()) return true;
    const FerryDigest256 client_nonce = ferry_random_nonce256();
    const FerryConstSpan sp1{client_nonce.data(), client_nonce.size()};
    uint64_t tx = 0, rx = 0;
    if (!ferry_send_message(fd, FerryPrio::P2_Control, FerryOp::Auth, ++stream_seq_, std::span(&sp1, 1), err, &tx)) {
      return false;
    }
    FerryOp rop{};
    uint32_t rsid = 0;
    std::vector<uint8_t> rpay;
    if (!ferry_recv_message(fd, rop, rsid, rpay, 1024u, err, &rx)) return false;
    bytes_tx_.fetch_add(tx, std::memory_order_relaxed);
    bytes_rx_.fetch_add(rx, std::memory_order_relaxed);
    if (rop == FerryOp::ErrorResp) {
      err.assign(reinterpret_cast<const char*>(rpay.data()), rpay.size());
      return false;
    }
    if (rop != FerryOp::AuthResp || rpay.size() != 64u) {
      err = "unexpected Ferry Auth challenge response";
      return false;
    }
    FerryDigest256 server_nonce{};
    std::memcpy(server_nonce.data(), rpay.data(), 32u);
    const FerryDigest256 expect_srv_mac = ferry_auth_mac(auth_key_, "ANFY/1-SRV:", client_nonce, server_nonce);
    if (!ferry_constant_time_eq(rpay.data() + 32u, expect_srv_mac.data(), 32u)) {
      err = "Ferry Hub server authentication failed";
      return false;
    }
    const FerryDigest256 cli_mac = ferry_auth_mac(auth_key_, "ANFY/1-CLI:", client_nonce, server_nonce);
    const FerryConstSpan sp2{cli_mac.data(), cli_mac.size()};
    tx = 0; rx = 0;
    if (!ferry_send_message(fd, FerryPrio::P2_Control, FerryOp::Auth, ++stream_seq_, std::span(&sp2, 1), err, &tx)) {
      return false;
    }
    if (!ferry_recv_message(fd, rop, rsid, rpay, 256u, err, &rx)) return false;
    bytes_tx_.fetch_add(tx, std::memory_order_relaxed);
    bytes_rx_.fetch_add(rx, std::memory_order_relaxed);
    if (rop == FerryOp::ErrorResp) {
      err.assign(reinterpret_cast<const char*>(rpay.data()), rpay.size());
      return false;
    }
    if (rop != FerryOp::AuthResp || rpay.size() != 1u || rpay[0] == 0u) {
      err = "Ferry Hub rejected authentication";
      return false;
    }
    return true;
  }

  bool ensure_p0_locked(std::string& err) {
    if (p0_fd_ >= 0) {
      if (!p0_authed_) {
        if (!authenticate_fd_locked(p0_fd_, err)) {
          ferry_close_fd(p0_fd_);
          connected_.store(false, std::memory_order_relaxed);
          return false;
        }
        p0_authed_ = true;
      }
      return true;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now < next_retry_at_) {
      err = "ferry hub reconnect backoff active";
      return false;
    }
    p0_fd_ = ferry_connect_endpoint(endpoint_, /*bulk_lane=*/false, /*connect_timeout_ms=*/800, /*io_timeout_ms=*/5000, err);
    if (p0_fd_ < 0) {
      next_retry_at_ = now + std::chrono::seconds(2);
      connected_.store(false, std::memory_order_relaxed);
      return false;
    }
    if (!authenticate_fd_locked(p0_fd_, err)) {
      ferry_close_fd(p0_fd_);
      next_retry_at_ = now + std::chrono::seconds(2);
      connected_.store(false, std::memory_order_relaxed);
      return false;
    }
    p0_authed_ = true;
    connected_.store(true, std::memory_order_relaxed);
    return true;
  }

  bool ensure_p1_locked(std::string& err) {
    if (p1_fd_ >= 0) {
      if (!p1_authed_) {
        if (!authenticate_fd_locked(p1_fd_, err)) {
          ferry_close_fd(p1_fd_);
          connected_.store(false, std::memory_order_relaxed);
          return false;
        }
        p1_authed_ = true;
      }
      return true;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now < next_retry_at_) {
      err = "ferry hub reconnect backoff active";
      return false;
    }
    p1_fd_ = ferry_connect_endpoint(endpoint_, /*bulk_lane=*/true, /*connect_timeout_ms=*/1000, /*io_timeout_ms=*/30000, err);
    if (p1_fd_ < 0) {
      next_retry_at_ = now + std::chrono::seconds(2);
      connected_.store(false, std::memory_order_relaxed);
      return false;
    }
    if (!authenticate_fd_locked(p1_fd_, err)) {
      ferry_close_fd(p1_fd_);
      next_retry_at_ = now + std::chrono::seconds(2);
      connected_.store(false, std::memory_order_relaxed);
      return false;
    }
    p1_authed_ = true;
    connected_.store(true, std::memory_order_relaxed);
    return true;
  }

  bool fail_p0_locked() noexcept {
    ferry_close_fd(p0_fd_);
    p0_authed_ = false;
    connected_.store(false, std::memory_order_relaxed);
    fallbacks_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }

  bool fail_p1_locked() noexcept {
    ferry_close_fd(p1_fd_);
    p1_authed_ = false;
    connected_.store(false, std::memory_order_relaxed);
    fallbacks_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }

  std::string endpoint_;
  std::string tenant_salt_;
  std::string auth_key_;
  std::mutex p0_mu_;
  std::mutex p1_mu_;
  int p0_fd_ = -1;
  int p1_fd_ = -1;
  bool p0_authed_ = false;
  bool p1_authed_ = false;
  bool p0_inflight_ = false;
  std::atomic<uint32_t> stream_seq_{0};
  std::chrono::steady_clock::time_point next_retry_at_{};

  std::atomic<bool> connected_{false};
  std::atomic<uint64_t> puts_{0};
  std::atomic<uint64_t> gets_{0};
  std::atomic<uint64_t> match_hits_{0};
  std::atomic<uint64_t> match_misses_{0};
  std::atomic<uint64_t> split_mounts_{0};
  std::atomic<uint64_t> split_evals_{0};
  std::atomic<uint64_t> fallbacks_{0};
  std::atomic<uint64_t> bytes_tx_{0};
  std::atomic<uint64_t> bytes_rx_{0};
  std::atomic<double> last_put_ms_{0.0};
  std::atomic<double> last_get_ms_{0.0};
  std::atomic<double> last_split_step_ms_{0.0};
};

// ---------------------------------------------------------------------------
// Hub Connection Handler & Embedded/Standalone Multi-Spoke TCP/IPv6 Server
// ---------------------------------------------------------------------------
inline bool handle_ferry_hub_connection_loop_impl(
    int fd, MuseFerryVaultEngine& vault, std::string_view auth_key) {
  auto send_err = [&](uint32_t sid, std::string_view msg) -> bool {
    const FerryConstSpan sp{msg.data(), msg.size()};
    std::string dummy;
    uint64_t tx = 0;
    const bool ok = ferry_send_message(fd, FerryPrio::P2_Control, FerryOp::ErrorResp, sid, std::span(&sp, 1), dummy, &tx);
    vault.add_wire_bytes(0, tx);
    return ok;
  };

  const bool auth_required = !auth_key.empty();
  bool authenticated = !auth_required;
  bool challenge_issued = false;
  FerryDigest256 client_nonce{};
  FerryDigest256 server_nonce{};

  while (true) {
    FerryFrameHdr hdr{};
    std::string err;
    if (!ferry_read_exact(fd, &hdr, sizeof(hdr), err)) return false;
    if (hdr.magic != kFerryMagic || hdr.version != kFerryVersion || hdr.payload_len > kFerryChunkBytes) {
      return false;
    }
    const auto op = static_cast<FerryOp>(hdr.op);
    const uint32_t sid = hdr.stream_id;

    if (!authenticated && op != FerryOp::Auth) {
      (void)send_err(sid, "authentication required");
      return false;
    }

    // Streaming fast path for large P1 PutSnapshot & MountSplitKv payloads
    if (op == FerryOp::PutSnapshot) {
      uint64_t rx = sizeof(hdr) + hdr.payload_len;
      std::vector<uint8_t> first_chunk(static_cast<size_t>(hdr.payload_len));
      if (hdr.payload_len > 0u) {
        if (!ferry_read_exact(fd, first_chunk.data(), first_chunk.size(), err)) return false;
        if (ferry_xxh64(first_chunk.data(), first_chunk.size()) != hdr.xxh64) return false;
      } else if (hdr.xxh64 != ferry_xxh64(nullptr, 0u)) {
        return false;
      }
      // Assemble header + slabs stream
      std::vector<uint8_t> prefix;
      prefix.reserve(sizeof(FerrySnapshotWireMeta));
      auto entry = std::make_shared<FerryVaultEntry>();
      std::vector<FerryMutSpan> dst_spans;
      size_t dst_idx = 0, dst_off = 0;
      bool meta_ready = false;
      std::string app_err;

      auto process_bytes = [&](const uint8_t* data, size_t len) -> bool {
        size_t pos = 0;
        if (!meta_ready) {
          const size_t take = std::min(len, sizeof(FerrySnapshotWireMeta) - prefix.size());
          prefix.insert(prefix.end(), data, data + take);
          pos += take;
          if (prefix.size() == sizeof(FerrySnapshotWireMeta)) {
            meta_ready = true;
            std::memcpy(&entry->meta, prefix.data(), sizeof(FerrySnapshotWireMeta));
            const auto& m = entry->meta;
            uint64_t sum = 0u;
            if (!validate_snapshot_meta(m, sum, app_err)) {
              return false;
            }
            const uint64_t tok_bytes = static_cast<uint64_t>(m.n_tokens) * sizeof(int32_t);
            uint64_t tot_bytes = 0u;
            if (!checked_add_u64(sum, tok_bytes, tot_bytes) ||
                !checked_add_u64(tot_bytes, sizeof(FerryVaultEntry), tot_bytes)) {
              app_err = "PutSnapshot entry total_bytes overflow";
              return false;
            }
            entry->tokens.resize(static_cast<size_t>(m.n_tokens));
            entry->full_k.resize(static_cast<size_t>(m.full_k_bytes));
            entry->full_v.resize(static_cast<size_t>(m.full_v_bytes));
            entry->full_hi_k.resize(static_cast<size_t>(m.full_hi_k_bytes));
            entry->full_hi_v.resize(static_cast<size_t>(m.full_hi_v_bytes));
            entry->swa_k.resize(static_cast<size_t>(m.swa_k_bytes));
            entry->swa_v.resize(static_cast<size_t>(m.swa_v_bytes));
            entry->df_k.resize(static_cast<size_t>(m.df_k_bytes));
            entry->df_v.resize(static_cast<size_t>(m.df_v_bytes));
            entry->mark_swa_k.resize(static_cast<size_t>(m.mark_swa_k_bytes));
            entry->mark_swa_v.resize(static_cast<size_t>(m.mark_swa_v_bytes));
            entry->mark_df_k.resize(static_cast<size_t>(m.mark_df_k_bytes));
            entry->mark_df_v.resize(static_cast<size_t>(m.mark_df_v_bytes));
            entry->total_bytes = tot_bytes;

            dst_spans = {
                {entry->tokens.data(), entry->tokens.size() * sizeof(int32_t)},
                {entry->full_k.data(), entry->full_k.size()},
                {entry->full_v.data(), entry->full_v.size()},
                {entry->full_hi_k.data(), entry->full_hi_k.size()},
                {entry->full_hi_v.data(), entry->full_hi_v.size()},
                {entry->swa_k.data(), entry->swa_k.size()},
                {entry->swa_v.data(), entry->swa_v.size()},
                {entry->df_k.data(), entry->df_k.size()},
                {entry->df_v.data(), entry->df_v.size()},
                {entry->mark_swa_k.data(), entry->mark_swa_k.size()},
                {entry->mark_swa_v.data(), entry->mark_swa_v.size()},
                {entry->mark_df_k.data(), entry->mark_df_k.size()},
                {entry->mark_df_v.data(), entry->mark_df_v.size()},
            };
          }
        }
        while (pos < len) {
          while (dst_idx < dst_spans.size() && dst_spans[dst_idx].len == dst_off) {
            ++dst_idx;
            dst_off = 0;
          }
          if (dst_idx >= dst_spans.size()) {
            app_err = "PutSnapshot trailing bytes past slabs";
            return false;
          }
          const size_t take = std::min(len - pos, dst_spans[dst_idx].len - dst_off);
          if (take > 0u) {
            std::memcpy(static_cast<uint8_t*>(dst_spans[dst_idx].ptr) + dst_off, data + pos, take);
          }
          dst_off += take;
          pos += take;
        }
        return true;
      };

      bool ok = process_bytes(first_chunk.data(), first_chunk.size());
      std::array<uint8_t, kFerryChunkBytes> cbuf{};
      bool eom = ((hdr.flags & 1u) != 0u);
      while (!eom) {
        FerryFrameHdr nh{};
        if (!ferry_read_exact(fd, &nh, sizeof(nh), err)) return false;
        if (nh.magic != kFerryMagic || nh.version != kFerryVersion || nh.payload_len > kFerryChunkBytes) return false;
        const size_t cl = static_cast<size_t>(nh.payload_len);
        if (cl > 0u) {
          if (!ferry_read_exact(fd, cbuf.data(), cl, err)) return false;
          if (ferry_xxh64(cbuf.data(), cl) != nh.xxh64) return false;
          if (ok) ok = process_bytes(cbuf.data(), cl);
        } else if (nh.xxh64 != ferry_xxh64(nullptr, 0u)) {
          return false;
        }
        rx += sizeof(nh) + nh.payload_len;
        eom = ((nh.flags & 1u) != 0u);
      }
      vault.add_wire_bytes(rx, 0);
      while (dst_idx < dst_spans.size() && dst_spans[dst_idx].len == dst_off) {
        ++dst_idx;
        dst_off = 0;
      }
      if (ok && (!meta_ready || dst_idx != dst_spans.size())) {
        ok = false;
        if (app_err.empty()) app_err = "PutSnapshot truncated stream body";
      }
      if (!ok || !meta_ready) {
        if (!send_err(sid, app_err.empty() ? "invalid PutSnapshot stream" : app_err)) return false;
        continue;
      }
      uint64_t uid = 0;
      if (!vault.put_snapshot(std::move(entry), uid, app_err)) {
        if (!send_err(sid, app_err)) return false;
        continue;
      }
      const FerryConstSpan sp{&uid, sizeof(uid)};
      uint64_t tx = 0;
      if (!ferry_send_message(fd, FerryPrio::P1_VaultBulk, FerryOp::PutSnapshotResp, sid, std::span(&sp, 1), err, &tx)) {
        return false;
      }
      vault.add_wire_bytes(0, tx);
      continue;
    }

    if (op == FerryOp::MountSplitKv) {
      uint64_t rx = sizeof(hdr) + hdr.payload_len;
      std::vector<uint8_t> first_chunk(static_cast<size_t>(hdr.payload_len));
      if (hdr.payload_len > 0u) {
        if (!ferry_read_exact(fd, first_chunk.data(), first_chunk.size(), err)) return false;
        if (ferry_xxh64(first_chunk.data(), first_chunk.size()) != hdr.xxh64) return false;
      } else if (hdr.xxh64 != ferry_xxh64(nullptr, 0u)) {
        return false;
      }
      std::vector<uint8_t> prefix;
      prefix.reserve(sizeof(FerryMountSplitKvHdr));
      auto sess = std::make_shared<FerrySplitKvSession>();
      std::vector<FerryMutSpan> dst_spans;
      size_t dst_idx = 0, dst_off = 0;
      bool meta_ready = false;
      std::string app_err;

      auto process_bytes = [&](const uint8_t* data, size_t len) -> bool {
        size_t pos = 0;
        if (!meta_ready) {
          const size_t take = std::min(len, sizeof(FerryMountSplitKvHdr) - prefix.size());
          prefix.insert(prefix.end(), data, data + take);
          pos += take;
          if (prefix.size() == sizeof(FerryMountSplitKvHdr)) {
            meta_ready = true;
            std::memcpy(&sess->hdr, prefix.data(), sizeof(FerryMountSplitKvHdr));
            uint64_t sum = 0u;
            const bool check_slabs = (sess->hdr.from_snap_uid == 0u);
            if (!validate_split_kv_hdr(sess->hdr, check_slabs, sum, app_err)) {
              return false;
            }
            if (check_slabs) {
              uint64_t tot_bytes = 0u;
              if (!checked_add_u64(sum, sizeof(FerrySplitKvSession), tot_bytes)) {
                app_err = "MountSplitKv total_bytes overflow";
                return false;
              }
              sess->owned_k.resize(static_cast<size_t>(sess->hdr.k_slab_bytes));
              sess->owned_v.resize(static_cast<size_t>(sess->hdr.v_slab_bytes));
              sess->total_bytes = tot_bytes;
              dst_spans = {
                  {sess->owned_k.data(), sess->owned_k.size()},
                  {sess->owned_v.data(), sess->owned_v.size()},
              };
            }
          }
        }
        while (pos < len) {
          while (dst_idx < dst_spans.size() && dst_spans[dst_idx].len == dst_off) {
            ++dst_idx;
            dst_off = 0;
          }
          if (dst_idx >= dst_spans.size()) {
            app_err = "MountSplitKv trailing bytes";
            return false;
          }
          const size_t take = std::min(len - pos, dst_spans[dst_idx].len - dst_off);
          if (take > 0u) {
            std::memcpy(static_cast<uint8_t*>(dst_spans[dst_idx].ptr) + dst_off, data + pos, take);
          }
          dst_off += take;
          pos += take;
        }
        return true;
      };

      bool ok = process_bytes(first_chunk.data(), first_chunk.size());
      std::array<uint8_t, kFerryChunkBytes> cbuf{};
      bool eom = ((hdr.flags & 1u) != 0u);
      while (!eom) {
        FerryFrameHdr nh{};
        if (!ferry_read_exact(fd, &nh, sizeof(nh), err)) return false;
        if (nh.magic != kFerryMagic || nh.version != kFerryVersion || nh.payload_len > kFerryChunkBytes) return false;
        const size_t cl = static_cast<size_t>(nh.payload_len);
        if (cl > 0u) {
          if (!ferry_read_exact(fd, cbuf.data(), cl, err)) return false;
          if (ferry_xxh64(cbuf.data(), cl) != nh.xxh64) return false;
          if (ok) ok = process_bytes(cbuf.data(), cl);
        } else if (nh.xxh64 != ferry_xxh64(nullptr, 0u)) {
          return false;
        }
        rx += sizeof(nh) + nh.payload_len;
        eom = ((nh.flags & 1u) != 0u);
      }
      vault.add_wire_bytes(rx, 0);
      while (dst_idx < dst_spans.size() && dst_spans[dst_idx].len == dst_off) {
        ++dst_idx;
        dst_off = 0;
      }
      if (ok && (!meta_ready || dst_idx != dst_spans.size())) {
        ok = false;
        if (app_err.empty()) app_err = "MountSplitKv truncated stream body";
      }
      if (!ok || !meta_ready) {
        if (!send_err(sid, app_err.empty() ? "invalid MountSplitKv stream" : app_err)) return false;
        continue;
      }
      uint64_t suid = 0;
      const int32_t m_toks = sess->hdr.n_tokens;
      int32_t m_layers = sess->hdr.n_layers;
      if (!vault.mount_split_kv(sess, suid, app_err)) {
        if (!send_err(sid, app_err)) return false;
        continue;
      }
      m_layers = sess->hdr.n_layers;
      FerryMountSplitKvResp resp{suid, m_toks, m_layers};
      const FerryConstSpan sp{&resp, sizeof(resp)};
      uint64_t tx = 0;
      if (!ferry_send_message(fd, FerryPrio::P1_VaultBulk, FerryOp::MountSplitKvResp, sid, std::span(&sp, 1), err, &tx)) {
        return false;
      }
      vault.add_wire_bytes(0, tx);
      continue;
    }

    // Standard control / P0 Split-KV messages (<= 64 MiB)
    std::vector<uint8_t> payload(static_cast<size_t>(hdr.payload_len));
    uint64_t rx = sizeof(hdr) + hdr.payload_len;
    if (hdr.payload_len > 0u) {
      if (!ferry_read_exact(fd, payload.data(), payload.size(), err)) return false;
      if (ferry_xxh64(payload.data(), payload.size()) != hdr.xxh64) return false;
    } else if (hdr.xxh64 != ferry_xxh64(nullptr, 0u)) {
      return false;
    }
    bool eom = ((hdr.flags & 1u) != 0u);
    while (!eom) {
      FerryFrameHdr nh{};
      if (!ferry_read_exact(fd, &nh, sizeof(nh), err)) return false;
      if (nh.magic != kFerryMagic || nh.version != kFerryVersion || nh.payload_len > kFerryChunkBytes) return false;
      if (payload.size() + nh.payload_len > kFerryMaxControlBytes) return false;
      const size_t old = payload.size();
      if (nh.payload_len > 0u) {
        payload.resize(old + static_cast<size_t>(nh.payload_len));
        if (!ferry_read_exact(fd, payload.data() + old, static_cast<size_t>(nh.payload_len), err)) return false;
        if (ferry_xxh64(payload.data() + old, static_cast<size_t>(nh.payload_len)) != nh.xxh64) return false;
      } else if (nh.xxh64 != ferry_xxh64(nullptr, 0u)) {
        return false;
      }
      rx += sizeof(nh) + nh.payload_len;
      eom = ((nh.flags & 1u) != 0u);
    }
    vault.add_wire_bytes(rx, 0);

    if (op == FerryOp::Auth) {
      if (!auth_required) {
        (void)send_err(sid, "hub has no auth key configured");
        return false;
      }
      if (authenticated) {
        (void)send_err(sid, "already authenticated");
        return false;
      }
      if (!challenge_issued) {
        if (payload.size() != 32u) {
          (void)send_err(sid, "invalid Auth challenge request");
          return false;
        }
        std::memcpy(client_nonce.data(), payload.data(), 32u);
        server_nonce = ferry_random_nonce256();
        challenge_issued = true;
        const FerryDigest256 srv_mac = ferry_auth_mac(auth_key, "ANFY/1-SRV:", client_nonce, server_nonce);
        std::array<uint8_t, 64> resp{};
        std::memcpy(resp.data(), server_nonce.data(), 32u);
        std::memcpy(resp.data() + 32u, srv_mac.data(), 32u);
        const FerryConstSpan sp{resp.data(), resp.size()};
        uint64_t tx = 0;
        if (!ferry_send_message(fd, FerryPrio::P2_Control, FerryOp::AuthResp, sid, std::span(&sp, 1), err, &tx)) {
          return false;
        }
        vault.add_wire_bytes(0, tx);
      } else {
        if (payload.size() != 32u) {
          (void)send_err(sid, "invalid Auth response");
          return false;
        }
        const FerryDigest256 expect_mac = ferry_auth_mac(auth_key, "ANFY/1-CLI:", client_nonce, server_nonce);
        if (!ferry_constant_time_eq(payload.data(), expect_mac.data(), 32u)) {
          (void)send_err(sid, "authentication failed");
          return false;
        }
        authenticated = true;
        const uint8_t ok_byte = 1u;
        const FerryConstSpan sp{&ok_byte, 1u};
        uint64_t tx = 0;
        if (!ferry_send_message(fd, FerryPrio::P2_Control, FerryOp::AuthResp, sid, std::span(&sp, 1), err, &tx)) {
          return false;
        }
        vault.add_wire_bytes(0, tx);
      }
      continue;
    }

    if (op == FerryOp::Ping) {
      const FerryConstSpan sp{payload.data(), payload.size()};
      uint64_t tx = 0;
      if (!ferry_send_message(fd, FerryPrio::P2_Control, FerryOp::Pong, sid, std::span(&sp, 1), err, &tx)) return false;
      vault.add_wire_bytes(0, tx);
    } else if (op == FerryOp::GetStats) {
      vault.prune_expired();
      const auto st = vault.stats();
      const FerryConstSpan sp{&st, sizeof(st)};
      uint64_t tx = 0;
      if (!ferry_send_message(fd, FerryPrio::P2_Control, FerryOp::StatsResp, sid, std::span(&sp, 1), err, &tx)) return false;
      vault.add_wire_bytes(0, tx);
    } else if (op == FerryOp::MatchPrefix) {
      if (payload.size() < sizeof(FerryMatchReqHdr)) {
        if (!send_err(sid, "truncated MatchPrefix")) return false;
        continue;
      }
      FerryMatchReqHdr req{};
      std::memcpy(&req, payload.data(), sizeof(req));
      if (req.n_tokens < 0 || req.n_tokens > 2097152) {
        if (!send_err(sid, "MatchPrefix n_tokens out of bounds")) return false;
        continue;
      }
      const size_t expect = sizeof(req) + static_cast<size_t>(req.n_tokens) * sizeof(int32_t);
      if (payload.size() != expect) {
        if (!send_err(sid, "MatchPrefix token count mismatch")) return false;
        continue;
      }
      std::span<const int32_t> toks(
          reinterpret_cast<const int32_t*>(payload.data() + sizeof(req)),
          static_cast<size_t>(req.n_tokens));
      const auto match = vault.match_prefix(req, toks);
      std::shared_ptr<FerryVaultEntry> matched_snap;
      if (match.snap_uid != 0u) matched_snap = vault.get_snapshot(req.ns_tag, match.snap_uid);
      std::vector<FerryConstSpan> mparts;
      mparts.push_back({&match, sizeof(match)});
      if (matched_snap && static_cast<int32_t>(matched_snap->tokens.size()) == match.snap_total_tokens) {
        mparts.push_back({matched_snap->tokens.data(), matched_snap->tokens.size() * sizeof(int32_t)});
      }
      uint64_t tx = 0;
      if (!ferry_send_message(fd, FerryPrio::P0_SplitKv, FerryOp::MatchPrefixResp, sid, mparts, err, &tx)) return false;
      vault.add_wire_bytes(0, tx);
    } else if (op == FerryOp::GetSnapshot) {
      if (payload.size() != sizeof(FerryGetReqHdr)) {
        if (!send_err(sid, "invalid GetSnapshot request")) return false;
        continue;
      }
      FerryGetReqHdr req{};
      std::memcpy(&req, payload.data(), sizeof(req));
      auto snap = vault.get_snapshot(req.ns_tag, req.snap_uid);
      if (!snap) {
        if (!send_err(sid, "snapshot not found in vault")) return false;
        continue;
      }
      const auto& sm = snap->meta;
      if (req.want_full_tokens < 0 || req.want_full_tokens > sm.full_tokens) {
        if (!send_err(sid, "GetSnapshot want_full_tokens out of range")) return false;
        continue;
      }
      const int32_t n_full = (req.want_full_tokens > 0 && req.want_full_tokens < sm.full_tokens)
                                 ? req.want_full_tokens
                                 : sm.full_tokens;
      FerrySnapshotWireMeta out_m = sm;
      out_m.full_tokens = n_full;
      uint64_t tmp_unused = 0u;
      uint64_t out_fk = 0u, out_fv = 0u, out_hik = 0u, out_hiv = 0u;
      if (!checked_mul_u64(static_cast<uint64_t>(std::max(0, sm.full_lo_layers)), static_cast<uint64_t>(n_full), tmp_unused) ||
          !checked_mul_u64(tmp_unused, sm.full_lo_k_rb, out_fk) ||
          !checked_mul_u64(tmp_unused, sm.full_lo_v_rb, out_fv)) {
        if (!send_err(sid, "GetSnapshot full_lo size overflow")) return false;
        continue;
      }
      if (!checked_mul_u64(static_cast<uint64_t>(std::max(0, sm.full_hi_layers)), static_cast<uint64_t>(n_full), tmp_unused) ||
          !checked_mul_u64(tmp_unused, sm.full_hi_k_rb, out_hik) ||
          !checked_mul_u64(tmp_unused, sm.full_hi_v_rb, out_hiv)) {
        if (!send_err(sid, "GetSnapshot full_hi size overflow")) return false;
        continue;
      }
      out_m.full_k_bytes = out_fk;
      out_m.full_v_bytes = out_fv;
      out_m.full_hi_k_bytes = out_hik;
      out_m.full_hi_v_bytes = out_hiv;
      if (!req.want_rings) {
        out_m.swa_k_bytes = out_m.swa_v_bytes = 0u;
      }
      if (!req.want_rings || !req.want_df) {
        out_m.df_k_bytes = out_m.df_v_bytes = 0u;
      }
      if (!req.want_turn_mark || sm.has_turn_mark == 0u) {
        out_m.has_turn_mark = 0u;
        out_m.mark_swa_k_bytes = out_m.mark_swa_v_bytes = out_m.mark_df_k_bytes = out_m.mark_df_v_bytes = 0u;
      }
      if (snap->tokens.size() != static_cast<size_t>(std::max(0, sm.n_tokens)) ||
          snap->full_k.size() < out_m.full_k_bytes || snap->full_v.size() < out_m.full_v_bytes ||
          snap->full_hi_k.size() < out_m.full_hi_k_bytes || snap->full_hi_v.size() < out_m.full_hi_v_bytes ||
          snap->swa_k.size() < out_m.swa_k_bytes || snap->swa_v.size() < out_m.swa_v_bytes ||
          snap->df_k.size() < out_m.df_k_bytes || snap->df_v.size() < out_m.df_v_bytes ||
          snap->mark_swa_k.size() < out_m.mark_swa_k_bytes || snap->mark_swa_v.size() < out_m.mark_swa_v_bytes ||
          snap->mark_df_k.size() < out_m.mark_df_k_bytes || snap->mark_df_v.size() < out_m.mark_df_v_bytes) {
        if (!send_err(sid, "GetSnapshot backing buffer invariant violation")) return false;
        continue;
      }

      // Build scatter-gather spans (slicing each layer's [0..n_full) rows cleanly when n_full < sm.full_tokens!)
      std::vector<FerryConstSpan> parts;
      parts.reserve(32);
      parts.push_back({&out_m, sizeof(out_m)});
      parts.push_back({snap->tokens.data(), snap->tokens.size() * sizeof(int32_t)});

      auto push_full_2d = [&](const std::vector<uint8_t>& buf, int32_t layers, uint32_t rb, uint64_t expected_bytes) -> bool {
        if (expected_bytes == 0u) return true;
        if (layers <= 0 || n_full <= 0 || rb == 0u) return false;
        const size_t src_st = static_cast<size_t>(sm.full_tokens) * rb;
        const size_t dst_st = static_cast<size_t>(n_full) * rb;
        if (buf.size() < static_cast<size_t>(layers) * src_st) return false;
        if (n_full == sm.full_tokens) {
          parts.push_back({buf.data(), static_cast<size_t>(expected_bytes)});
        } else {
          for (int32_t l = 0; l < layers; ++l) {
            parts.push_back({buf.data() + static_cast<size_t>(l) * src_st, dst_st});
          }
        }
        return true;
      };
      if (!push_full_2d(snap->full_k, sm.full_lo_layers, sm.full_lo_k_rb, out_m.full_k_bytes) ||
          !push_full_2d(snap->full_v, sm.full_lo_layers, sm.full_lo_v_rb, out_m.full_v_bytes) ||
          !push_full_2d(snap->full_hi_k, sm.full_hi_layers, sm.full_hi_k_rb, out_m.full_hi_k_bytes) ||
          !push_full_2d(snap->full_hi_v, sm.full_hi_layers, sm.full_hi_v_rb, out_m.full_hi_v_bytes)) {
        if (!send_err(sid, "GetSnapshot 2D backing slab shorter than metadata")) return false;
        continue;
      }

      if (out_m.swa_k_bytes > 0u) parts.push_back({snap->swa_k.data(), static_cast<size_t>(out_m.swa_k_bytes)});
      if (out_m.swa_v_bytes > 0u) parts.push_back({snap->swa_v.data(), static_cast<size_t>(out_m.swa_v_bytes)});
      if (out_m.df_k_bytes > 0u) parts.push_back({snap->df_k.data(), static_cast<size_t>(out_m.df_k_bytes)});
      if (out_m.df_v_bytes > 0u) parts.push_back({snap->df_v.data(), static_cast<size_t>(out_m.df_v_bytes)});
      if (out_m.mark_swa_k_bytes > 0u) parts.push_back({snap->mark_swa_k.data(), static_cast<size_t>(out_m.mark_swa_k_bytes)});
      if (out_m.mark_swa_v_bytes > 0u) parts.push_back({snap->mark_swa_v.data(), static_cast<size_t>(out_m.mark_swa_v_bytes)});
      if (out_m.mark_df_k_bytes > 0u) parts.push_back({snap->mark_df_k.data(), static_cast<size_t>(out_m.mark_df_k_bytes)});
      if (out_m.mark_df_v_bytes > 0u) parts.push_back({snap->mark_df_v.data(), static_cast<size_t>(out_m.mark_df_v_bytes)});

      uint64_t tx = 0;
      if (!ferry_send_message(fd, FerryPrio::P1_VaultBulk, FerryOp::GetSnapshotResp, sid, parts, err, &tx)) return false;
      vault.add_wire_bytes(0, tx);
    } else if (op == FerryOp::DropSnapshot || op == FerryOp::DropSplitKv) {
      if (payload.size() != sizeof(FerryDigest256) + sizeof(uint64_t)) {
        if (!send_err(sid, "invalid Drop request")) return false;
        continue;
      }
      FerryDigest256 ns{};
      uint64_t uid = 0;
      std::memcpy(ns.data(), payload.data(), sizeof(ns));
      std::memcpy(&uid, payload.data() + sizeof(ns), sizeof(uid));
      const uint8_t ok = (op == FerryOp::DropSnapshot)
                             ? (vault.drop_snapshot(ns, uid) ? 1u : 0u)
                             : (vault.drop_split_kv(ns, uid) ? 1u : 0u);
      const FerryConstSpan sp{&ok, sizeof(ok)};
      const FerryOp rop = (op == FerryOp::DropSnapshot) ? FerryOp::DropSnapshotResp : FerryOp::DropSplitKvResp;
      uint64_t tx = 0;
      if (!ferry_send_message(fd, FerryPrio::P2_Control, rop, sid, std::span(&sp, 1), err, &tx)) return false;
      vault.add_wire_bytes(0, tx);
    } else if (op == FerryOp::EvalSplitKvNope) {
      if (payload.size() < sizeof(FerryEvalSplitKvReqHdr)) {
        if (!send_err(sid, "truncated EvalSplitKvNope")) return false;
        continue;
      }
      FerryEvalSplitKvReqHdr req{};
      std::memcpy(&req, payload.data(), sizeof(req));
      std::span<const uint8_t> q_span(payload.data() + sizeof(req), payload.size() - sizeof(req));
      std::vector<float> o_rem, m_rem, l_rem;
      double comp_us = 0.0;
      std::string eval_err;
      if (!vault.eval_split_kv_nope(req, q_span, o_rem, m_rem, l_rem, comp_us, eval_err)) {
        if (!send_err(sid, eval_err)) return false;
        continue;
      }
      FerryEvalSplitKvRespHdr resp{};
      resp.session_uid = req.session_uid;
      resp.full_layer_idx = req.full_layer_idx;
      resp.M = req.M;
      resp.n_heads = req.n_heads;
      resp.head_dim = req.head_dim;
      resp.compute_us = comp_us;

      std::array<FerryConstSpan, 4> parts{{
          {&resp, sizeof(resp)},
          {o_rem.data(), o_rem.size() * sizeof(float)},
          {m_rem.data(), m_rem.size() * sizeof(float)},
          {l_rem.data(), l_rem.size() * sizeof(float)},
      }};
      uint64_t tx = 0;
      if (!ferry_send_message(fd, FerryPrio::P0_SplitKv, FerryOp::EvalSplitKvNopeResp, sid, parts, err, &tx)) return false;
      vault.add_wire_bytes(0, tx);
    } else {
      if (!send_err(sid, "unsupported ANFY opcode")) return false;
    }
  }
}

inline bool handle_ferry_hub_connection_loop(
    int fd, MuseFerryVaultEngine& vault, std::string_view auth_key = {}) noexcept {
  try {
    return handle_ferry_hub_connection_loop_impl(fd, vault, auth_key);
  } catch (...) {
    return false;
  }
}

struct FerryHubServerConfig {
  std::string auth_key;
  std::vector<std::string> allow_peers;
};

class MuseFerryHubServer {
 public:
  explicit MuseFerryHubServer(MuseFerryVaultEngine& vault) : vault_(vault) {}
  ~MuseFerryHubServer() { stop(); }

  void set_auth_key(std::string auth_key) { default_cfg_.auth_key = std::move(auth_key); }
  void set_allow_peers(std::vector<std::string> peers) { default_cfg_.allow_peers = std::move(peers); }

  [[nodiscard]] bool start(std::string_view bind_host, uint16_t port, std::string& err) {
    return start(bind_host, port, default_cfg_, err);
  }

  [[nodiscard]] bool start(
      std::string_view bind_host, uint16_t port, const FerryHubServerConfig& cfg, std::string& err) {
    stop();
    const bool loopback_only = ferry_is_loopback_bind_list(bind_host);

    FerryIpAllowlist allowlist;
    if (!cfg.allow_peers.empty()) {
      if (!allowlist.add_from_strings(cfg.allow_peers, err)) return false;
    } else if (loopback_only) {
      allowlist.add_loopback_defaults();
    } else {
      err = "non-loopback Ferry Hub bind requires explicit --allow-peer allowlist";
      return false;
    }

    if (!loopback_only && cfg.auth_key.empty()) {
      err = "non-loopback Ferry Hub bind requires --ferry-auth-key or --ferry-auth-key-file";
      return false;
    }

    std::vector<int> fds;
    uint16_t bport = 0;
    std::string upath;
    if (!ferry_bind_listen_sockets(bind_host, port, 128, fds, bport, upath, err)) {
      return false;
    }

    auth_key_ = cfg.auth_key;
    allowlist_ = std::move(allowlist);
    listen_fds_ = std::move(fds);
    bound_port_ = bport;
    unix_path_ = std::move(upath);
    stop_.store(false, std::memory_order_release);
    accept_thread_ = std::thread([this]() { accept_loop(); });
    return true;
  }

  void stop() noexcept {
    stop_.store(true, std::memory_order_release);
    for (int lfd : listen_fds_) {
      if (lfd >= 0) {
        ::shutdown(lfd, SHUT_RDWR);
        ferry_close_fd(lfd);
      }
    }
    listen_fds_.clear();
    if (!unix_path_.empty()) {
      (void)::unlink(unix_path_.c_str());
      unix_path_.clear();
    }
    if (accept_thread_.joinable()) accept_thread_.join();
    std::vector<int> fds;
    std::vector<std::thread> threads;
    {
      std::lock_guard<std::mutex> lk(conn_mu_);
      fds = client_fds_;
      client_fds_.clear();
      threads = std::move(client_threads_);
    }
    for (int cfd : fds) {
      if (cfd >= 0) ::shutdown(cfd, SHUT_RDWR);
    }
    for (auto& t : threads) {
      if (t.joinable()) t.join();
    }
  }

  void attach_client_fd(int cfd) {
    if (cfd < 0) return;
    spawn_client_thread(cfd);
  }

  [[nodiscard]] uint16_t bound_port() const noexcept { return bound_port_; }
  [[nodiscard]] uint32_t active_connections() const noexcept {
    return active_conns_.load(std::memory_order_relaxed);
  }

 private:
  void spawn_client_thread(int cfd) {
    ferry_configure_socket(cfd, /*bulk_lane=*/true, /*timeout_ms=*/0);
    active_conns_.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(conn_mu_);
    client_fds_.push_back(cfd);
    const std::string auth_copy = auth_key_;
    client_threads_.emplace_back([this, cfd, auth_copy]() {
      (void)handle_ferry_hub_connection_loop(cfd, vault_, auth_copy);
      {
        std::lock_guard<std::mutex> clk(conn_mu_);
        auto it = std::find(client_fds_.begin(), client_fds_.end(), cfd);
        if (it != client_fds_.end()) client_fds_.erase(it);
      }
      ::close(cfd);
      active_conns_.fetch_sub(1, std::memory_order_relaxed);
    });
  }

  void accept_loop() {
    auto last_prune = std::chrono::steady_clock::now();
    std::vector<pollfd> pfds;
    pfds.reserve(listen_fds_.size());
    while (!stop_.load(std::memory_order_acquire)) {
      pfds.clear();
      for (int lfd : listen_fds_) {
        if (lfd >= 0) pfds.push_back(pollfd{lfd, POLLIN, 0});
      }
      if (pfds.empty()) break;
      const int pr = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), 250);
      const auto now = std::chrono::steady_clock::now();
      if (now - last_prune >= std::chrono::seconds(1)) {
        vault_.prune_expired();
        last_prune = now;
      }
      if (pr <= 0) continue;

      for (const auto& pfd : pfds) {
        if ((pfd.revents & POLLIN) == 0) continue;
        sockaddr_storage ss{};
        socklen_t slen = sizeof(ss);
        int cfd = ::accept(pfd.fd, reinterpret_cast<sockaddr*>(&ss), &slen);
        if (cfd < 0) continue;
        if (!allowlist_.allows_sockaddr(ss)) {
          ::close(cfd);
          continue;
        }
        spawn_client_thread(cfd);
      }
    }
  }

  MuseFerryVaultEngine& vault_;
  FerryHubServerConfig default_cfg_{};
  std::string auth_key_;
  FerryIpAllowlist allowlist_;
  std::vector<int> listen_fds_;
  uint16_t bound_port_ = 0;
  std::string unix_path_;
  std::atomic<bool> stop_{false};
  std::atomic<uint32_t> active_conns_{0};
  std::thread accept_thread_;
  std::mutex conn_mu_;
  std::vector<int> client_fds_;
  std::vector<std::thread> client_threads_;
};

#endif  // ANNUL_FERRY_HAS_POSIX_SOCKETS

}  // namespace kps::keel::muse_ferry
