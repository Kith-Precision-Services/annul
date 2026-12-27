// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Vellum wide executor.
// Binds kps::keel::VellumHipBackend (and VellumHipEngine when present) directly
// onto Annul's multi-lane binary IPC tape, 1..8-slot MappedVerifyRows scratch,
// multi-owner mixed GPU frames (K_d decode/verify + K_p aligned prefill),
// batched multi-owner DSpark proposals (dspark_draft_many), and private KV
// cache custody with monotonic 64-bit scope fencing and LRU eviction.
// Zero donor runtime, zero llama.cpp, zero ggml, zero Strata dependencies.

#include "kps/keel/annul_commit.hpp"
#include "kps/keel/vellum_hip_backend.hpp"
#if __has_include("kps/keel/vellum_hip_engine.hpp")
#include "kps/keel/vellum_hip_engine.hpp"
#define ANNUL_VELLUM_HAS_HIP_ENGINE 1
#else
#define ANNUL_VELLUM_HAS_HIP_ENGINE 0
#endif

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kps::serve::vellum_exec {

// ---------------------------------------------------------------------------
// Wire-compatible binary tape definitions (identical framing to annul_vellum_peer)
// ---------------------------------------------------------------------------

inline constexpr uint64_t kTapeGeneration = 0x57494445ULL;
inline constexpr uint64_t kDefaultRequestId = 1ULL;
inline constexpr uint32_t kMaxManagedLanes = 64u;
inline constexpr size_t kMaxTapeElements = 1u << 20;
inline constexpr size_t kMaxProposals = 7u;
inline constexpr size_t kMiniVocab = 200058u;
inline constexpr size_t kMaxVerifyElements = (kMaxProposals + 1u) * kMiniVocab;
inline constexpr size_t kMaxProposalSupport = 512u;
inline constexpr size_t kPairedPrefixRows = 2048u;
inline constexpr size_t kPairedPrefixHeaderWords = 8u;
inline constexpr size_t kPairedPrefixWords = kPairedPrefixHeaderWords + 2u * kPairedPrefixRows;
inline constexpr int32_t kMultiPrefillMagic = 0x4D505246;      // "MPRF"
inline constexpr int32_t kMultiPrefillTailMagic = 0x4D505254;  // "MPRT"
inline constexpr int32_t kMultiPrefillLastMagic = 0x4D50524C;  // "MPRL"
inline constexpr size_t kCacheAddressWords = 3u;
inline constexpr int32_t kReadyPrefixVersion = 1;
inline constexpr int32_t kMixedGpuFrameVersion = 2;
inline constexpr int32_t kDefaultDrawLimit = 512;
inline constexpr int32_t kMaxManagedDrawLimit = 32768;

enum class Kind : uint32_t {
  prompt = 1,
  logits = 2,
  token = 3,
  done = 4,
  released = 5,
  ready = 6,
  proposals = 7,
  verify_rows = 8,
  keep = 9,
  settled = 10,
  plain_token = 11,
  shutdown = 12,
  closed = 13,
  prefill_begin = 14,
  prefill_more = 15,
  prefill_last = 16,
  prefix_ready = 17,
  cohort = 18,
  cache_prompt = 19,
  cache_info = 20,
  park_request = 21,
  prefill_seal = 22,
  settle_token = 23,
  sampled_proposals = 24,
  proposal_support = 25,
  mapped_verify_rows = 26,
  paired_prefix = 27,
  ready_prefix_pull = 28,
  ready_prefix_cursor = 29,
  multi_draft = 30,
  error = 31,
};

struct TapeRequestError : std::runtime_error {
  int32_t http_status;
  std::vector<uint64_t> request_ids;
  TapeRequestError(int32_t status, const std::string& msg, std::vector<uint64_t> reqs = {})
      : std::runtime_error(msg), http_status(status), request_ids(std::move(reqs)) {}
};

[[noreturn]] inline void reject_request(int32_t status, const std::string& msg,
                                          std::vector<uint64_t> reqs = {}) {
  throw TapeRequestError(status, msg, std::move(reqs));
}

[[nodiscard]] inline bool is_unrecoverable_kfd_fault(std::string_view err) noexcept {
  return err.find("KFD runtime previously faulted") != std::string_view::npos ||
         err.find("KFD signal wait timeout") != std::string_view::npos ||
         err.find("KFD WAIT_EVENTS timeout") != std::string_view::npos ||
         err.find("AMDKFD_IOC_") != std::string_view::npos ||
         err.find("AQL ring backpressure timeout") != std::string_view::npos ||
         err.find("Null AQL completion signal") != std::string_view::npos ||
         err.find("KfdRuntime") != std::string_view::npos ||
         err.find("kfd_faulted") != std::string_view::npos;
}

struct Header {
  uint64_t generation_id;
  uint64_t request_id;
  uint32_t kind;
  uint32_t count;
};
static_assert(sizeof(Header) == 24);

struct CohortToken {
  uint64_t request_id;
  int32_t token;
  uint32_t reserved;
};
static_assert(sizeof(CohortToken) == 16);

struct ProposalMass {
  int32_t token;
  float probability;
};
static_assert(sizeof(ProposalMass) == 8);

struct CacheAddress {
  uint32_t lane{0};
  uint64_t scope{0};
};

struct PairedPrefixSpan {
  uint64_t request_id{0};
  uint32_t position{0};
  std::span<const int32_t> tokens{};
};

inline void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

inline void require(bool ok, const std::string& why) {
  if (!ok) throw std::runtime_error(why);
}

[[nodiscard]] constexpr size_t frame_limit(Kind kind) noexcept {
  if (kind == Kind::paired_prefix) return kPairedPrefixWords;
  if (kind == Kind::ready_prefix_pull) return 2u;
  if (kind == Kind::ready_prefix_cursor) return 1u;
  if (kind == Kind::multi_draft) return kMaxManagedLanes;
  return kind == Kind::verify_rows ? kMaxVerifyElements : kMaxTapeElements;
}

inline std::array<int32_t, kCacheAddressWords> encode_cache_address(CacheAddress a) noexcept {
  return {std::bit_cast<int32_t>(a.lane),
          std::bit_cast<int32_t>(static_cast<uint32_t>(a.scope)),
          std::bit_cast<int32_t>(static_cast<uint32_t>(a.scope >> 32))};
}

inline CacheAddress decode_cache_address(const int32_t* words) noexcept {
  return {std::bit_cast<uint32_t>(words[0]),
          static_cast<uint64_t>(std::bit_cast<uint32_t>(words[1])) |
              (static_cast<uint64_t>(std::bit_cast<uint32_t>(words[2])) << 32)};
}

struct MultiPrefillSpan {
  uint64_t request_id;
  uint32_t position;
  uint32_t rows;
};

inline std::optional<std::vector<MultiPrefillSpan>> decode_multi_prefill_impl(
    std::span<const int32_t> words, uint64_t leading_request, int32_t expected_magic,
    bool require_aligned, bool require_single_row, uint32_t max_context = 1048576u) {
  if (words.size() < 10u || words[0] != expected_magic || !leading_request) return std::nullopt;
  const int32_t k_i32 = words[1];
  if (k_i32 < 2 || k_i32 > static_cast<int32_t>(kps::keel::kVellumMaxPrefillOwners)) return std::nullopt;
  const size_t k = static_cast<size_t>(k_i32);
  if (words.size() != 2u + k * 4u) return std::nullopt;
  const auto u = [&](size_t i) { return std::bit_cast<uint32_t>(words[i]); };
  std::vector<MultiPrefillSpan> out;
  out.reserve(k);
  uint32_t total_rows = 0u;
  for (size_t i = 0; i < k; ++i) {
    const size_t base = 2u + i * 4u;
    const uint64_t id = static_cast<uint64_t>(u(base)) | (static_cast<uint64_t>(u(base + 1u)) << 32);
    const uint32_t pos = u(base + 2u);
    const uint32_t rows = u(base + 3u);
    if (!id || rows < 1u || rows > kPairedPrefixRows || pos >= max_context ||
        rows > max_context - pos) {
      return std::nullopt;
    }
    if (require_single_row && rows != 1u) return std::nullopt;
    if (require_aligned && (rows < 128u || (rows % 128u) != 0u || (pos % 128u) != 0u)) {
      return std::nullopt;
    }
    for (const auto& prev : out) {
      if (prev.request_id == id) return std::nullopt;
    }
    total_rows += rows;
    out.push_back({id, pos, rows});
  }
  if (out[0].request_id != leading_request ||
      total_rows > static_cast<uint32_t>(kps::keel::kVellumMaxPurePrefillRows)) {
    return std::nullopt;
  }
  return out;
}

inline std::optional<std::vector<MultiPrefillSpan>> decode_multi_prefill(
    std::span<const int32_t> words, uint64_t leading_request, uint32_t max_context = 1048576u) {
  return decode_multi_prefill_impl(words, leading_request, kMultiPrefillMagic,
                                   /*require_aligned=*/true, /*require_single_row=*/false,
                                   max_context);
}

inline std::optional<std::vector<MultiPrefillSpan>> decode_multi_prefill_tail(
    std::span<const int32_t> words, uint64_t leading_request, uint32_t max_context = 1048576u) {
  return decode_multi_prefill_impl(words, leading_request, kMultiPrefillTailMagic,
                                   /*require_aligned=*/false, /*require_single_row=*/false,
                                   max_context);
}

inline std::optional<std::vector<MultiPrefillSpan>> decode_multi_prefill_last(
    std::span<const int32_t> words, uint64_t leading_request, uint32_t max_context = 1048576u) {
  return decode_multi_prefill_impl(words, leading_request, kMultiPrefillLastMagic,
                                   /*require_aligned=*/false, /*require_single_row=*/true,
                                   max_context);
}

inline std::optional<std::array<PairedPrefixSpan, 2>> decode_paired_prefix(
    std::span<const int32_t> words, uint64_t leading_request, uint32_t max_context = 1048576u) {
  if (words.size() != kPairedPrefixWords || !leading_request) return std::nullopt;
  const auto u = [&](size_t i) { return std::bit_cast<uint32_t>(words[i]); };
  std::array<PairedPrefixSpan, 2> out{};
  for (size_t i = 0; i < out.size(); ++i) {
    const size_t h = i * 4u;
    const uint64_t id = static_cast<uint64_t>(u(h)) | (static_cast<uint64_t>(u(h + 1u)) << 32);
    const uint32_t pos = u(h + 2u);
    if (!id || u(h + 3u) != kPairedPrefixRows || pos >= max_context - kPairedPrefixRows) {
      return std::nullopt;
    }
    out[i] = {id, pos,
              words.subspan(kPairedPrefixHeaderWords + i * kPairedPrefixRows, kPairedPrefixRows)};
  }
  if (out[0].request_id != leading_request || out[0].request_id == out[1].request_id) {
    return std::nullopt;
  }
  return out;
}

inline std::optional<std::vector<int32_t>> encode_paired_prefix(
    const std::array<PairedPrefixSpan, 2>& parts) {
  std::vector<int32_t> words;
  words.reserve(kPairedPrefixWords);
  for (const auto& part : parts) {
    if (part.tokens.size() != kPairedPrefixRows) return std::nullopt;
    words.push_back(std::bit_cast<int32_t>(static_cast<uint32_t>(part.request_id)));
    words.push_back(std::bit_cast<int32_t>(static_cast<uint32_t>(part.request_id >> 32)));
    words.push_back(std::bit_cast<int32_t>(part.position));
    words.push_back(static_cast<int32_t>(part.tokens.size()));
  }
  for (const auto& part : parts) {
    words.insert(words.end(), part.tokens.begin(), part.tokens.end());
  }
  if (!decode_paired_prefix(words, parts[0].request_id)) return std::nullopt;
  return words;
}

struct TapeFileCloser {
  void operator()(FILE* f) const noexcept {
    if (f) std::fclose(f);
  }
};
using TapeFile = std::unique_ptr<FILE, TapeFileCloser>;

inline TapeFile dup_binary_stdout() {
  const int fd = ::dup(STDOUT_FILENO);
  require(fd >= 0, "executor tape dup failed");
  if (::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
    ::close(fd);
    throw std::runtime_error("executor stdout redirect failed");
  }
  FILE* f = ::fdopen(fd, "wb");
  if (!f) {
    ::close(fd);
    throw std::runtime_error("executor tape fdopen failed");
  }
  return TapeFile(f);
}

inline Header read_header(FILE* in, uint64_t expected_request = 0) {
  Header h{};
  require(std::fread(&h, sizeof(h), 1, in) == 1, "executor tape short header");
  require(h.generation_id == kTapeGeneration && h.request_id != 0 &&
              (!expected_request || h.request_id == expected_request) &&
              h.count <= frame_limit(static_cast<Kind>(h.kind)),
          "executor tape invalid header");
  return h;
}

template <class T>
std::vector<T> read_frame(FILE* in, Header h, Kind expected, size_t limit) {
  require(h.kind == static_cast<uint32_t>(expected) && h.count <= limit,
          "executor tape unexpected frame");
  std::vector<T> out(h.count);
  require(out.empty() || std::fread(out.data(), sizeof(T), out.size(), in) == out.size(),
          "executor tape short payload");
  return out;
}

template <class T>
void write_frame_noflush(FILE* out, Kind kind, const T* data, size_t n,
                         uint64_t request_id = kDefaultRequestId) {
  require(n <= frame_limit(kind) && request_id != 0, "executor tape invalid output frame");
  const Header h{kTapeGeneration, request_id, static_cast<uint32_t>(kind),
                 static_cast<uint32_t>(n)};
  require(std::fwrite(&h, sizeof(h), 1, out) == 1 &&
              (!n || std::fwrite(data, sizeof(T), n, out) == n),
          "executor tape write failed");
}

inline void flush_tape(FILE* out) {
  require(std::fflush(out) == 0, "executor tape flush failed");
}

template <class T>
void write_frame(FILE* out, Kind kind, const T* data, size_t n,
                 uint64_t request_id = kDefaultRequestId) {
  write_frame_noflush(out, kind, data, n, request_id);
  flush_tape(out);
}

inline void write_empty(FILE* out, Kind kind, uint64_t request_id = kDefaultRequestId) {
  write_frame<uint8_t>(out, kind, nullptr, 0, request_id);
}

inline void write_error_frame(FILE* out, uint64_t request_id, int32_t http_status,
                              std::string_view message) {
  const size_t max_msg = 4096u;
  const size_t msg_len = std::min(message.size(), max_msg);
  std::vector<uint8_t> payload(sizeof(int32_t) + msg_len);
  std::memcpy(payload.data(), &http_status, sizeof(http_status));
  if (msg_len > 0u) {
    std::memcpy(payload.data() + sizeof(int32_t), message.data(), msg_len);
  }
  write_frame(out, Kind::error, payload.data(), payload.size(), request_id);
}

inline void write_sampled_proposals(FILE* out, const std::vector<int32_t>& ids,
                                    const std::vector<std::vector<ProposalMass>>& support,
                                    uint64_t request_id) {
  require(!ids.empty() && ids.size() == support.size(),
          "sampled proposal and support count mismatch");
  for (const auto& row : support) {
    require(!row.empty() && row.size() <= kMaxProposalSupport,
            "invalid sampled proposal support extent");
  }
  write_frame(out, Kind::sampled_proposals, ids.data(), ids.size(), request_id);
  for (const auto& row : support) {
    write_frame(out, Kind::proposal_support, row.data(), row.size(), request_id);
  }
}

// ---------------------------------------------------------------------------
// 1..8-slot private 0600 MappedVerifyRows scratch file
// ---------------------------------------------------------------------------

class MappedVerifyRows {
  struct Stamp {
    uint64_t request_id;
    uint64_t sequence;
    uint64_t count;
  };
  static_assert(sizeof(Stamp) == 24);

 public:
  static constexpr size_t bytes = sizeof(Stamp) + kMaxTapeElements * sizeof(float);

  explicit MappedVerifyRows(bool producer,
                            const char* path = std::getenv("ANNUL_WIDE_MAPPED_ROWS"))
      : producer_(producer) {
    if (!path || !*path) return;
    require(path[0] == '/', "mapped verify scratch path must be absolute");
    const int fd =
        ::open(path, (producer ? O_RDWR : O_RDONLY) | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    require(fd >= 0, "mapped verify scratch open failed");
    struct stat st{};
    const size_t sz =
        (::fstat(fd, &st) == 0 && st.st_size > 0) ? static_cast<size_t>(st.st_size) : 0u;
    const size_t nslots = (sz >= bytes && (sz % bytes) == 0) ? (sz / bytes) : 0u;
    const bool ok_file = nslots >= 1 && nslots <= kMaxManagedLanes && S_ISREG(st.st_mode) &&
                         st.st_uid == ::geteuid() && (st.st_mode & 0777) == 0600 &&
                         st.st_nlink == 1;
    void* addr = ok_file ? ::mmap(nullptr, nslots * bytes, PROT_READ | (producer ? PROT_WRITE : 0),
                                  MAP_SHARED, fd, 0)
                         : MAP_FAILED;
    ::close(fd);
    require(addr != MAP_FAILED, "mapped verify scratch file incompatible");
    base_ = static_cast<std::byte*>(addr);
    slots_ = static_cast<uint32_t>(nslots);
  }

  ~MappedVerifyRows() {
    if (base_) ::munmap(base_, static_cast<size_t>(slots_) * bytes);
  }

  MappedVerifyRows(const MappedVerifyRows&) = delete;
  MappedVerifyRows& operator=(const MappedVerifyRows&) = delete;

  explicit operator bool() const noexcept { return base_ != nullptr; }
  [[nodiscard]] uint32_t slots() const noexcept { return slots_; }

  uint64_t publish(uint64_t request_id, std::span<const float> logits) {
    return publish_slot(0u, request_id, logits);
  }

  uint64_t publish_slot(uint32_t slot, uint64_t request_id, std::span<const float> logits) {
    require(base_ && producer_ && slot < slots_ && request_id != 0 && !logits.empty() &&
                logits.size() <= kMaxTapeElements,
            "invalid mapped verify publish");
    std::byte* seg = base_ + static_cast<size_t>(slot) * bytes;
    const Stamp stamp{request_id, ++sequence_[slot], logits.size()};
    std::memcpy(seg + sizeof(Stamp), logits.data(), logits.size_bytes());
    std::memcpy(seg, &stamp, sizeof(stamp));
    std::atomic_thread_fence(std::memory_order_release);
    return stamp.sequence;
  }

  std::span<const float> view_slot(uint32_t slot, uint64_t request_id, uint64_t sequence,
                                   size_t count) {
    require(base_ && !producer_ && slot < slots_ && request_id != 0 &&
                sequence == sequence_[slot] + 1u && count != 0 && count <= kMaxTapeElements,
            "invalid mapped verify view reference");
    std::atomic_thread_fence(std::memory_order_acquire);
    const std::byte* seg = base_ + static_cast<size_t>(slot) * bytes;
    Stamp stamp{};
    std::memcpy(&stamp, seg, sizeof(stamp));
    require(stamp.request_id == request_id && stamp.sequence == sequence && stamp.count == count,
            "mapped verify slot stamp mismatch");
    sequence_[slot] = sequence;
    return {reinterpret_cast<const float*>(seg + sizeof(Stamp)), count};
  }

 private:
  std::byte* base_{nullptr};
  bool producer_{false};
  uint32_t slots_{0};
  std::array<uint64_t, kMaxManagedLanes> sequence_{};
};

// ---------------------------------------------------------------------------
// Bounded ReadyPrefix / Mixed-GPU-Frame Offer Window
// ---------------------------------------------------------------------------

class ReadyPrefixWindow {
 public:
  static constexpr uint32_t kQuantum = 1024u;
  static constexpr uint32_t kWindow = 4u * kQuantum;
  static constexpr uint32_t kMixedWindow = 8u * kQuantum;
  static constexpr uint32_t kMixedAlign = 128u;
  static constexpr uint32_t kMaxContext = 1048576u;

  [[nodiscard]] bool open() const noexcept { return end_ != 0u; }
  [[nodiscard]] uint32_t reported() const noexcept { return reported_; }
  [[nodiscard]] uint32_t end() const noexcept { return end_; }

  void reset() noexcept {
    reported_ = 0u;
    end_ = 0u;
  }

  uint32_t offer_mixed(uint32_t known, uint32_t end, uint32_t cursor, size_t prompt_size) {
    if (prompt_size > kMaxContext || known > cursor || cursor >= prompt_size) {
      throw std::invalid_argument("mixed ready prefix crossed its frontier");
    }
    if (known == end) {
      if (open() && (known != reported_ || cursor > end_)) {
        throw std::invalid_argument("mixed ready prefix close crossed frontier");
      }
      reported_ = cursor;
      end_ = 0u;
      return cursor;
    }
    if (known >= end || end >= prompt_size || end - known > kMixedWindow || cursor > end ||
        (end % kMixedAlign) != 0u ||
        (open() ? (known != reported_ || end != end_) : known != cursor)) {
      throw std::invalid_argument("mixed ready prefix span invalid");
    }
    reported_ = cursor;
    end_ = (cursor < end) ? end : 0u;
    return cursor;
  }

  [[nodiscard]] uint32_t next_mixed_slice(uint32_t cursor, uint32_t max_slice) const noexcept {
    if (!open() || cursor >= end_ || (cursor % kMixedAlign) != 0u) return 0u;
    const uint32_t rem = end_ - cursor;
    if (rem < kMixedAlign) return 0u;
    const uint32_t capped = std::min(rem, max_slice);
    return (capped / kMixedAlign) * kMixedAlign;
  }

  template <class Fence>
  uint32_t pull(uint32_t known, uint32_t end, uint32_t cursor, size_t prompt_size, Fence&& fence) {
    if (known >= end || end >= prompt_size || prompt_size > kMaxContext || end - known > kWindow ||
        known > cursor || cursor > end || cursor - known > kQuantum ||
        (open() ? (known != reported_ || end != end_) : known != cursor)) {
      throw std::invalid_argument("ready prefix pull crossed frontier");
    }
    if (!open()) {
      reported_ = known;
      end_ = end;
    }
    if (cursor == reported_ && cursor < end_) {
      const uint32_t step = std::min(kQuantum, end_ - cursor);
      fence(cursor, step);
      cursor += step;
    }
    reported_ = cursor;
    if (cursor == end_) end_ = 0u;
    return cursor;
  }

 private:
  uint32_t reported_{0u};
  uint32_t end_{0u};
};

// ---------------------------------------------------------------------------
// Executor Configuration & Telemetry
// ---------------------------------------------------------------------------

struct ExecutorConfig {
  uint32_t lanes{2u};
  int32_t capacity{65536};
  int32_t prefill_width{8192};
  int32_t draw_limit{kDefaultDrawLimit};
  int32_t proposal_limit{2};
  // Inkwell-only (!arch().is_looped) optional per-concurrency draft cap for K>=2.
  // Empty = use proposal_limit for all K (Vellum default 100% untouched).
  // Index 0 applies to K=2, index 1 to K=3, ..., last element applies to all higher K.
  std::vector<int32_t> multi_proposal_schedule;
  bool enable_cache{true};
  bool allow_cold_in_cache{true};
  bool enable_dspark{true};
  bool sampled_proposals{true};
  bool ready_prefix{false};
  bool mixed_gpu_frame{true};
  bool join_settle{true};
  bool allow_mixed_draft{true};
  bool signed_cache{true};
  bool managed{true};
  bool emit_ready_handshake{true};
  uint32_t mixed_slice_rows{1024u};
  float dspark_temperature{0.0f};
  kps::keel::tq_kv::VellumKvQuantMode global_kv_quant{kps::keel::tq_kv::VellumKvQuantMode::FP16};
  uint32_t kv_pool_tokens{0u};
#if defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_CUDA_KV_VMM) || defined(ANNUL_HAS_CATALYST_METAL)
  bool elastic_global_kv{true};
#else
  bool elastic_global_kv{false};
#endif
  std::string mapped_rows_path;
};

[[nodiscard]] inline kps::keel::tq_kv::VellumKvQuantMode parse_kv_quant_mode(
    std::string_view text) {
  if (text == "fp16" || text == "FP16" || text == "16") {
    return kps::keel::tq_kv::VellumKvQuantMode::FP16;
  }
  if (text == "tq8" || text == "TQ8" || text == "q8_0" || text == "Q8_0" || text == "q8" ||
      text == "8") {
    return kps::keel::tq_kv::VellumKvQuantMode::TQ8;
  }
  if (text == "tq4" || text == "TQ4" || text == "q4" || text == "4" || text == "turboquant4" ||
      text == "TURBOQUANT4") {
    return kps::keel::tq_kv::VellumKvQuantMode::TQ4;
  }
  throw std::invalid_argument(
      "invalid kv quant mode (expected fp16, tq8/q8_0, or tq4/turboquant4)");
}

struct ExecutorStats {
  uint64_t requests_admitted{0};
  uint64_t cache_hits{0};
  uint64_t cache_evictions{0};
  uint64_t scope_fences_minted{0};
  uint64_t prefill_chunks{0};
  uint64_t paired_prefix_frames{0};
  uint64_t ready_prefix_pulls{0};
  uint64_t mixed_gpu_frames{0};
  uint64_t mixed_prefill_rows{0};
  uint64_t single_draft_calls{0};
  uint64_t multi_draft_calls{0};
  uint64_t batched_dspark_calls{0};
  uint64_t dspark_proposals_total{0};
  uint64_t keep_settlements{0};
  uint64_t settle_token_calls{0};
  uint64_t park_releases{0};
  uint64_t done_wipes{0};
  uint64_t mapped_verify_publishes{0};
};

// Optional hook allowing concrete engines to supply full Top-512 proposal support
// distributions alongside greedy/stochastic VellumDSparkBatchResult tokens.
using ProposalSupportHook =
    std::function<bool(const kps::keel::VellumDSparkBatchRequest&,
                       const kps::keel::VellumDSparkBatchResult&,
                       std::vector<std::vector<std::vector<ProposalMass>>>&)>;

// ---------------------------------------------------------------------------
// Clean-Room Vellum Wide Executor Session
// ---------------------------------------------------------------------------

class VellumExecutorSession {
 public:
  VellumExecutorSession(kps::keel::VellumHipBackend& backend, ExecutorConfig cfg,
                        ProposalSupportHook support_hook = {})
      : backend_(backend),
        cfg_(std::move(cfg)),
        support_hook_(std::move(support_hook)),
        mapped_(true, cfg_.mapped_rows_path.empty() ? nullptr : cfg_.mapped_rows_path.c_str()) {
    require(cfg_.lanes >= 1u && cfg_.lanes <= kMaxManagedLanes, "invalid executor lane count");
    require(cfg_.capacity > 4, "invalid executor context capacity");
    require(cfg_.prefill_width >= 1 && cfg_.prefill_width <= 16384, "invalid prefill width");
    require(cfg_.draw_limit > 0 && cfg_.draw_limit <= kMaxManagedDrawLimit,
            "invalid executor draw limit");
    require(cfg_.proposal_limit >= 1 && cfg_.proposal_limit <= static_cast<int32_t>(kMaxProposals),
            "invalid proposal limit");
    require(!(cfg_.ready_prefix && cfg_.mixed_gpu_frame),
            "ready_prefix and mixed_gpu_frame are mutually exclusive");
    require(cfg_.mixed_slice_rows >= 128u && cfg_.mixed_slice_rows <= 2048u &&
                (cfg_.mixed_slice_rows % 128u) == 0u,
            "mixed_slice_rows must be 128-aligned in [128, 2048]");
    const auto& arch = backend_.arch();
    require(arch.vocab_size > 0, "backend reported non-positive vocab_size");
    vocab_unpadded_ =
        (arch.vocab_unpadded > 0 && arch.vocab_unpadded <= arch.vocab_size) ? arch.vocab_unpadded
                                                                            : arch.vocab_size;
    vocab_ = vocab_unpadded_;
    vocab_padded_ =
        (arch.vocab_padded >= vocab_unpadded_ && arch.vocab_size >= vocab_unpadded_)
            ? arch.vocab_padded
            : vocab_unpadded_;
    backend_logit_vocab_ = arch.vocab_size;
    if (mapped_) {
      require(static_cast<size_t>(vocab_) * static_cast<size_t>(cfg_.proposal_limit + 1) <=
                  kMaxTapeElements,
              "mapped verify rows cannot fit proposal verify frame");
    }

    slots_.resize(cfg_.lanes);
    std::string err;
    for (uint32_t s = 0; s < cfg_.lanes; ++s) {
      const uint64_t fence = mint_scope_fence();
      require(backend_.alloc_slot(static_cast<int32_t>(s), cfg_.capacity, fence, err),
              "backend alloc_slot failed: " + err);
      slots_[s].slot_index = static_cast<int32_t>(s);
      slots_[s].backend_scope_id = fence;
    }
  }

  ~VellumExecutorSession() {
    std::string err;
    (void)backend_.synchronize(err);
    for (auto& s : slots_) {
      if (s.slot_index >= 0) backend_.free_slot(s.slot_index);
    }
  }

  VellumExecutorSession(const VellumExecutorSession&) = delete;
  VellumExecutorSession& operator=(const VellumExecutorSession&) = delete;

  [[nodiscard]] const ExecutorStats& stats() const noexcept { return stats_; }
  [[nodiscard]] uint64_t slot_scope_id(uint32_t s) const {
    require(s < slots_.size(), "slot index out of range");
    return slots_[s].backend_scope_id;
  }
  [[nodiscard]] bool slot_parked(uint32_t s) const {
    require(s < slots_.size(), "slot index out of range");
    return slots_[s].parked_valid;
  }
  [[nodiscard]] uint64_t slot_parked_scope(uint32_t s) const {
    require(s < slots_.size(), "slot index out of range");
    return slots_[s].parked_scope;
  }

  [[nodiscard]] int32_t vocab_unpadded() const noexcept { return vocab_unpadded_; }
  [[nodiscard]] int32_t vocab_padded() const noexcept { return vocab_padded_; }
  [[nodiscard]] bool fatal_fault() const noexcept { return fatal_fault_; }

  int run(FILE* in, FILE* out) {
    if (cfg_.emit_ready_handshake) emit_ready(out);

    while (true) {
      const Header h = read_header(in, 0);
      const auto kind = static_cast<Kind>(h.kind);
      const uint64_t req_id = h.request_id;

      if (kind == Kind::shutdown) {
        require(h.count == 0, "shutdown payload must be empty");
        wipe_all_slots();
        write_empty(out, Kind::closed, req_id);
        return 0;
      }

      try {
        if (kind == Kind::paired_prefix) {
          handle_paired_prefix(in, out, h);
          continue;
        }

        if (kind == Kind::cohort) {
          handle_cohort(in, out, h);
          continue;
        }

        if (kind == Kind::multi_draft) {
          handle_multi_draft(in, out, h);
          continue;
        }

        if (kind == Kind::prompt || kind == Kind::prefill_begin || kind == Kind::cache_prompt) {
          handle_admit(in, out, h, kind);
          continue;
        }

        Slot* slot = find_active_request(req_id);
        if (slot == nullptr) {
          drain_unexpected_payload(in, h);
          reject_request(400, "tape command for unknown request_id");
        }

        if (slot->ready_window.open() && kind != Kind::ready_prefix_pull && kind != Kind::done) {
          drain_unexpected_payload(in, h);
          reject_request(400, "open ready_prefix window may only be pulled or closed/done");
        }

        if (kind == Kind::ready_prefix_pull) {
          handle_ready_prefix_pull(in, out, h, *slot);
          continue;
        }
        if (kind == Kind::done || kind == Kind::park_request) {
          handle_release(out, h, *slot, kind == Kind::park_request);
          if (cfg_.lanes == 1u && !cfg_.enable_cache && !cfg_.signed_cache) return 0;
          continue;
        }
        if (kind == Kind::prefill_seal) {
          handle_prefill_seal(out, h, *slot);
          continue;
        }
        if (kind == Kind::prefill_more || kind == Kind::prefill_last) {
          handle_prefill_step(in, out, h, *slot, kind == Kind::prefill_last);
          continue;
        }

        if (!slot->ready) {
          drain_unexpected_payload(in, h);
          reject_request(400, "decode command before prompt prefill completed");
        }
        if (kind == Kind::keep) {
          handle_keep(in, out, h, *slot);
          continue;
        }
        if (kind == Kind::token || kind == Kind::plain_token || kind == Kind::settle_token) {
          handle_decode_token(in, out, h, *slot, kind);
          continue;
        }
        drain_unexpected_payload(in, h);
        reject_request(400, "unsupported tape command kind=" + std::to_string(h.kind));
      } catch (const TapeRequestError& e) {
        const bool kfd_fatal = fatal_fault_ || is_unrecoverable_kfd_fault(e.what());
        if (kfd_fatal) fatal_fault_ = true;
        if (e.request_ids.empty()) {
          if (!kfd_fatal) {
            if (Slot* s = find_active_request(req_id)) abort_slot_with_error(*s);
          }
          write_error_frame(out, req_id, e.http_status, e.what());
        } else {
          for (uint64_t id : e.request_ids) {
            if (!kfd_fatal) {
              if (Slot* s = find_active_request(id)) abort_slot_with_error(*s);
            }
            write_error_frame(out, id, e.http_status, e.what());
          }
        }
        std::fflush(out);
        if (kfd_fatal) {
          std::cerr << "ANNUL_VELLUM_EXECUTOR_FATAL_KFD_FAULT " << e.what() << '\n';
          return 2;
        }
        if (cfg_.lanes == 1u && !cfg_.enable_cache && !cfg_.signed_cache) return 0;
      }
    }
  }

 private:
  struct Slot {
    int32_t slot_index{-1};
    bool active{false};
    uint64_t request_id{0};
    uint64_t backend_scope_id{0};
    uint64_t client_scope{0};
    uint64_t lru_tick{0};

    // Parked cache state (retained only on Kind::park_request for same client_scope)
    bool parked_valid{false};
    uint64_t parked_scope{0};
    std::vector<int32_t> parked_tokens;
    size_t parked_len{0};

    // Active turn state
    std::vector<int32_t> prompt_tokens;
    size_t cursor{0};
    size_t remaining_prompt{0};
    size_t sealed_len{0};
    bool sealed{false};
    bool ready{false};
    int32_t commands{0};

    // Speculative verify snapshot custody
    bool snapshot_active{false};
    size_t snapshot_base_pos{0};
    int32_t pending_proposals{0};

    // Ready-prefix / mixed-GPU-frame offer state
    ReadyPrefixWindow ready_window;
    std::mt19937_64 draft_rng;
    bool dspark_taps_stale{false};
  };

  struct MixedPrefillPartner {
    Slot* slot{nullptr};
    uint32_t pos{0};
    uint32_t rows{0};
  };

  uint64_t mint_scope_fence() noexcept {
    ++stats_.scope_fences_minted;
    return ++next_scope_id_;
  }

  Slot* find_active_request(uint64_t req_id) noexcept {
    for (auto& s : slots_) {
      if (s.active && s.request_id == req_id) return &s;
    }
    return nullptr;
  }

  uint32_t count_active() const noexcept {
    uint32_t n = 0;
    for (const auto& s : slots_) {
      if (s.active) ++n;
    }
    return n;
  }

  void emit_ready(FILE* out) {
    const int32_t prompt_budget = effective_slot_capacity() - cfg_.draw_limit;
    require(prompt_budget > 1, "capacity must exceed draw_limit + 1");
    if (!cfg_.signed_cache) {
      write_empty(out, Kind::ready, kDefaultRequestId);
      return;
    }
    std::vector<int32_t> words;
    words.push_back(prompt_budget);
    if (cfg_.managed || cfg_.lanes > 1u) {
      words.push_back(static_cast<int32_t>(cfg_.lanes));
    }
    if (cfg_.managed) {
      words.push_back(cfg_.draw_limit);
      if (cfg_.ready_prefix) {
        words.push_back(kReadyPrefixVersion);
      } else if (cfg_.mixed_gpu_frame) {
        words.push_back(kMixedGpuFrameVersion);
      }
    }
    write_frame(out, Kind::ready, words.data(), words.size(), kDefaultRequestId);
  }

  static constexpr size_t kGlobalKvPageTokens = 64u;

  [[nodiscard]] static constexpr size_t pages_for_tokens(size_t tokens) noexcept {
    return (tokens + kGlobalKvPageTokens - 1u) / kGlobalKvPageTokens;
  }

  static void drain_unexpected_payload(FILE* in, Header h) {
    if (h.count == 0u) return;
    const size_t elem_size =
        (h.kind == static_cast<uint32_t>(Kind::cohort) ||
         h.kind == static_cast<uint32_t>(Kind::multi_draft))
            ? sizeof(CohortToken)
            : sizeof(int32_t);
    std::vector<uint8_t> sink(static_cast<size_t>(h.count) * elem_size);
    require(std::fread(sink.data(), elem_size, h.count, in) == h.count,
            "executor tape short drain payload");
  }

  Slot* find_slot_by_index(int32_t slot_index) noexcept {
    if (slot_index < 0 || static_cast<size_t>(slot_index) >= slots_.size()) return nullptr;
    return &slots_[static_cast<size_t>(slot_index)];
  }

  [[nodiscard]] int32_t effective_slot_capacity() const noexcept {
    if (!backend_.arch().is_looped && cfg_.kv_pool_tokens > 0u &&
        cfg_.kv_pool_tokens < static_cast<uint32_t>(cfg_.capacity)) {
      return static_cast<int32_t>(cfg_.kv_pool_tokens);
    }
    return cfg_.capacity;
  }

  [[nodiscard]] size_t global_kv_page_budget() const noexcept {
    if (!backend_.arch().is_looped) {
      const size_t pool_tokens = cfg_.kv_pool_tokens > 0u
                                     ? static_cast<size_t>(cfg_.kv_pool_tokens)
                                     : static_cast<size_t>(cfg_.capacity);
      return pages_for_tokens(pool_tokens);
    }
    return static_cast<size_t>(cfg_.lanes) * pages_for_tokens(static_cast<size_t>(cfg_.capacity));
  }

  [[nodiscard]] size_t slot_occupied_token_pages(const Slot& s) const noexcept {
    if (!s.active && !s.parked_valid) return 0u;
    if (s.active) return pages_for_tokens(s.cursor);
    return pages_for_tokens(s.parked_len);
  }

  Slot* find_oldest_parked_slot(std::span<Slot* const> exclude) noexcept {
    Slot* victim = nullptr;
    for (auto& s : slots_) {
      if (s.active || !s.parked_valid) continue;
      if (std::find(exclude.begin(), exclude.end(), &s) != exclude.end()) continue;
      if (!victim || s.lru_tick < victim->lru_tick) victim = &s;
    }
    return victim;
  }

  void ensure_global_kv_headroom(size_t extra_pages, std::span<Slot* const> exclude) {
    if (backend_.arch().is_looped || extra_pages == 0u) return;
    size_t used = 0u;
    for (const auto& s : slots_) used += slot_occupied_token_pages(s);
    const size_t budget = global_kv_page_budget();
    while (used + extra_pages > budget) {
      Slot* victim = find_oldest_parked_slot(exclude);
      if (!victim) break;
      const size_t freed = slot_occupied_token_pages(*victim);
      reset_slot_with_new_fence(*victim);
      used = (used > freed) ? (used - freed) : 0u;
    }
  }

  bool try_forward_mixed_frame_with_eviction(const kps::keel::VellumMixedFrame& frame,
                                             bool capture_taps,
                                             std::vector<float>* logits_out,
                                             size_t n_logit_rows,
                                             std::string& err) {
    std::vector<Slot*> pinned;
    size_t extra_pages = 0u;
    auto account = [&](int32_t slot_idx, int32_t first_pos, int32_t n_rows) {
      if (Slot* s = find_slot_by_index(slot_idx)) {
        pinned.push_back(s);
        const size_t before_p = pages_for_tokens(static_cast<size_t>(std::max(0, first_pos)));
        const size_t after_p =
            pages_for_tokens(static_cast<size_t>(std::max(0, first_pos + n_rows)));
        if (after_p > before_p) extra_pages += (after_p - before_p);
      }
    };
    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      account(frame.decode[static_cast<size_t>(i)].slot,
              frame.decode[static_cast<size_t>(i)].first_pos,
              frame.decode[static_cast<size_t>(i)].n_rows);
    }
    for (int32_t p = 0; p < frame.prefill_owners; ++p) {
      account(frame.prefill[static_cast<size_t>(p)].slot,
              frame.prefill[static_cast<size_t>(p)].first_pos,
              frame.prefill[static_cast<size_t>(p)].n_rows);
    }
    ensure_global_kv_headroom(extra_pages, pinned);

    kps::keel::VellumForwardOutput fout{};
    fout.capture_dspark_taps = capture_taps;
    const bool compact_vocab = (logits_out != nullptr && backend_logit_vocab_ > vocab_);
    if (logits_out != nullptr) {
      require(n_logit_rows > 0u, "missing logit row count");
      if (compact_vocab) {
        raw_logits_scratch_.resize(n_logit_rows * static_cast<size_t>(backend_logit_vocab_));
        fout.logits = raw_logits_scratch_;
      } else {
        logits_out->resize(n_logit_rows * static_cast<size_t>(vocab_));
        fout.logits = *logits_out;
      }
    }

    while (true) {
      if (backend_.forward_mixed_frame(frame, fout, err)) {
        if (compact_vocab) {
          logits_out->resize(n_logit_rows * static_cast<size_t>(vocab_));
          for (size_t r = 0; r < n_logit_rows; ++r) {
            const float* src =
                raw_logits_scratch_.data() + r * static_cast<size_t>(backend_logit_vocab_);
            float* dst = logits_out->data() + r * static_cast<size_t>(vocab_);
            std::copy_n(src, static_cast<size_t>(vocab_), dst);
          }
        }
        return true;
      }
      if (is_unrecoverable_kfd_fault(err)) {
        fatal_fault_ = true;
        return false;
      }
      Slot* victim = find_oldest_parked_slot(pinned);
      if (!victim) return false;
      reset_slot_with_new_fence(*victim);
    }
  }

  // Forward an arbitrary token span on a single slot in batched prefill chunks
  // (up to kVellumMaxPurePrefillRows = 8192 per frame, avoiding 1..4-row tail loops).
  void forward_slot_span(Slot& slot, size_t start_pos, std::span<const int32_t> tokens,
                         bool emit_last_logit, std::vector<float>* logits_out) {
    require(!tokens.empty(), "cannot forward empty token span");
    size_t off = 0;
    std::string err;

    // Never exceed swa_ring - swa_window in a single prefill frame unless the backend provides
    // a dedicated solo SWA prefill lease (solo_prefill_workspace_rows()), otherwise qrkv_scatter
    // wraps the SWA ring and overwrites live history before SWA attention runs.
    const auto& arch = backend_.arch();
    const size_t safe_ring =
        (arch.swa_ring > arch.swa_window) ? static_cast<size_t>(arch.swa_ring - arch.swa_window) : size_t{1024u};
    const size_t lease_rows = static_cast<size_t>(std::max(0, backend_.solo_prefill_workspace_rows()));
    const size_t max_rows = std::min<size_t>(
        {static_cast<size_t>(kps::keel::kVellumMaxPurePrefillRows),
         static_cast<size_t>(cfg_.prefill_width),
         std::max(safe_ring, lease_rows)});
    while (off < tokens.size()) {
      const size_t avail = tokens.size() - off;
      const size_t chunk = std::min<size_t>(avail, max_rows);
      const bool last_chunk = (off + chunk == tokens.size());
      const bool want_logit = emit_last_logit && last_chunk;

      kps::keel::VellumMixedFrame frame{};
      frame.prefill_owners = 1;
      frame.prefill[0].slot = slot.slot_index;
      frame.prefill[0].first_pos = static_cast<int32_t>(start_pos + off);
      frame.prefill[0].n_rows = static_cast<int32_t>(chunk);
      frame.prefill[0].tokens = tokens.subspan(off, chunk);
      frame.prefill[0].emit_last_logit = want_logit;
      require(frame.validate(static_cast<int32_t>(cfg_.lanes)),
              "internal prefill frame validation failed");

      if (!try_forward_mixed_frame_with_eviction(frame, cfg_.enable_dspark,
                                                 want_logit ? logits_out : nullptr,
                                                 want_logit ? 1u : 0u, err)) {
        reject_request(503, "backend prefill forward failed: " + err, {slot.request_id});
      }
      off += chunk;
      slot.cursor = start_pos + off;
    }
    slot.cursor = start_pos + tokens.size();
  }

  // Pick slot for Kind::cache_prompt:
  //   - lane in [1..lanes]: explicit slot placement (must not be active)
  //   - lane == 0: auto-LRU placement (matching parked scope -> empty -> oldest parked LRU)
  Slot* select_cache_slot(CacheAddress addr) {
    if (addr.lane != 0u) {
      if (addr.lane > cfg_.lanes) {
        reject_request(400, "cache_prompt lane exceeds configured lanes");
      }
      Slot& s = slots_[addr.lane - 1u];
      if (s.active) return nullptr;
      return &s;
    }
    // 1. Exact matching parked scope.
    for (auto& s : slots_) {
      if (!s.active && s.parked_valid && s.parked_scope == addr.scope) return &s;
    }
    // 2. Empty unparked slot.
    for (auto& s : slots_) {
      if (!s.active && !s.parked_valid) return &s;
    }
    // 3. LRU parked slot (strictly smallest lru_tick among non-active slots).
    Slot* victim = nullptr;
    for (auto& s : slots_) {
      if (s.active) continue;
      if (!victim || s.lru_tick < victim->lru_tick) victim = &s;
    }
    return victim;
  }

  void clear_slot_active_state(Slot& s) noexcept {
    s.active = false;
    s.request_id = 0;
    s.client_scope = 0;
    s.prompt_tokens.clear();
    s.cursor = 0;
    s.remaining_prompt = 0;
    s.sealed_len = 0;
    s.sealed = false;
    s.ready = false;
    s.commands = 0;
    s.snapshot_active = false;
    s.snapshot_base_pos = 0;
    s.pending_proposals = 0;
    s.ready_window.reset();
    s.dspark_taps_stale = false;
  }

  void abort_slot_with_error(Slot& slot) noexcept {
    try {
      reset_slot_with_new_fence(slot);
    } catch (...) {
      slot.parked_valid = false;
      slot.parked_scope = 0;
      slot.parked_tokens.clear();
      slot.parked_len = 0;
    }
    clear_slot_active_state(slot);
  }

  void reset_slot_with_new_fence(Slot& slot) {
    if (slot.parked_valid) ++stats_.cache_evictions;
    const uint64_t fence = mint_scope_fence();
    std::string err;
    require(backend_.reset_slot(slot.slot_index, fence, err),
            "backend reset_slot failed: " + err);
    slot.backend_scope_id = fence;
    slot.parked_valid = false;
    slot.parked_scope = 0;
    slot.parked_tokens.clear();
    slot.parked_len = 0;
  }

  void wipe_all_slots() {
    for (auto& s : slots_) {
      reset_slot_with_new_fence(s);
      clear_slot_active_state(s);
    }
  }

  void handle_admit(FILE* in, FILE* out, Header h, Kind kind) {
    const bool retaining = (kind == Kind::cache_prompt);
    const bool sliced = (kind == Kind::prefill_begin);

    const size_t overhead = retaining ? kCacheAddressWords : 0u;
    const int32_t eff_cap = effective_slot_capacity();
    const int32_t min_reserve =
        (!backend_.arch().is_looped && cfg_.managed) ? 1 : cfg_.draw_limit;
    const size_t max_words =
        (eff_cap > min_reserve ? static_cast<size_t>(eff_cap - min_reserve) : 0u) + overhead;
    if (h.count > max_words) {
      drain_unexpected_payload(in, h);
      reject_request(400, "prompt length exceeds executor context capacity");
    }
    const auto payload = read_frame<int32_t>(in, h, kind, max_words);

    if (find_active_request(h.request_id) != nullptr) {
      reject_request(400, "duplicate active request_id");
    }
    if (retaining != cfg_.enable_cache &&
        !(cfg_.enable_cache && cfg_.allow_cold_in_cache && !retaining)) {
      reject_request(400, "cache_prompt requires cache-enabled executor");
    }

    Slot* chosen = nullptr;
    CacheAddress addr{};
    if (retaining) {
      if (payload.size() <= overhead + 1u) {
        reject_request(400, "cache_prompt requires address and >=2 prompt tokens");
      }
      addr = decode_cache_address(payload.data());
      if (addr.scope == 0u) reject_request(400, "cache_prompt requires non-zero private scope");
      chosen = select_cache_slot(addr);
      if (chosen == nullptr) reject_request(503, "no free slot available for cache_prompt");
    } else {
      for (auto& s : slots_) {
        if (!s.active) {
          chosen = &s;
          break;
        }
      }
      if (chosen == nullptr) reject_request(503, "all executor slots active");
    }

    Slot& slot = *chosen;
    const auto ids = std::span<const int32_t>(payload).subspan(overhead);
    if (sliced) {
      if (ids.size() != 1u || ids[0] <= 1 || ids[0] > eff_cap - min_reserve) {
        reject_request(400, "invalid prefill_begin prompt length");
      }
    } else {
      if (ids.empty()) reject_request(400, "empty prompt token payload");
      for (int32_t tok : ids) {
        if (tok < 0 || tok >= vocab_) {
          reject_request(400, "prompt token ID out of vocabulary bounds");
        }
      }
    }

    size_t reused = 0;
    if (retaining && slot.parked_valid && slot.parked_scope == addr.scope && slot.parked_len > 0) {
      const size_t limit = std::min(slot.parked_len, ids.size() - 1u);
      while (reused < limit && slot.parked_tokens[reused] == ids[reused]) ++reused;
      if (reused > 0) {
        std::string err;
        if (reused < slot.parked_len) {
          if (!backend_.rollback_slot(slot.slot_index, static_cast<int32_t>(reused), err)) {
            if (is_unrecoverable_kfd_fault(err)) {
              fatal_fault_ = true;
              reject_request(503, "backend admit rollback failed: " + err, {h.request_id});
            }
            reused = 0;
          }
        }
      }
    }

    if (reused > 0) {
      ++stats_.cache_hits;
      // Transition from parked custody to active ownership cleanly so LRU eviction & stats
      // only ever count genuinely parked inactive slots.
      slot.parked_valid = false;
      slot.parked_scope = 0;
      slot.parked_tokens.clear();
      slot.parked_len = 0;
    } else {
      reset_slot_with_new_fence(slot);
    }

    slot.active = true;
    slot.request_id = h.request_id;
    slot.client_scope = addr.scope;
    slot.lru_tick = ++lru_tick_;
    slot.cursor = reused;
    slot.sealed = false;
    slot.sealed_len = 0;
    slot.commands = 0;
    slot.snapshot_active = false;
    slot.snapshot_base_pos = 0;
    slot.pending_proposals = 0;
    slot.ready_window.reset();
    slot.dspark_taps_stale = false;
    slot.draft_rng.seed(h.request_id ^ 0x764c4d4452414654ULL);
    ++stats_.requests_admitted;

    if (retaining) {
      slot.prompt_tokens.assign(ids.begin(), ids.end());
      slot.remaining_prompt = ids.size() - reused;
      slot.ready = false;
      const int32_t cached_i32 = static_cast<int32_t>(reused);
      write_frame(out, Kind::cache_info, &cached_i32, 1u, h.request_id);
      return;
    }

    if (sliced) {
      slot.prompt_tokens.clear();
      slot.remaining_prompt = static_cast<size_t>(ids[0]);
      slot.ready = false;
      write_empty(out, Kind::prefix_ready, h.request_id);
      return;
    }

    // Immediate Kind::prompt
    slot.prompt_tokens.assign(ids.begin(), ids.end());
    slot.remaining_prompt = 0;
    slot.ready = true;
    std::vector<float> logits;
    forward_slot_span(slot, 0u, ids, /*emit_last_logit=*/true, &logits);
    write_frame(out, Kind::logits, logits.data(), logits.size(), h.request_id);
  }

  void handle_prefill_seal(FILE* out, Header h, Slot& slot) {
    require(h.count == 0 && slot.client_scope != 0 && !slot.ready && !slot.sealed &&
                slot.cursor > 0 && slot.remaining_prompt > 1u,
            "invalid prefill_seal state");
    slot.sealed = true;
    slot.sealed_len = slot.cursor;
    std::string err;
    require(backend_.save_seal_checkpoint(slot.slot_index, static_cast<int32_t>(slot.sealed_len), err),
            "backend save_seal_checkpoint failed: " + err);
    write_empty(out, Kind::prefix_ready, h.request_id);
  }

  void handle_prefill_step(FILE* in, FILE* out, Header h, Slot& slot, bool is_last) {
    const auto ids = read_frame<int32_t>(
        in, h, is_last ? Kind::prefill_last : Kind::prefill_more,
        is_last ? 1u
                : std::max<size_t>(static_cast<size_t>(cfg_.prefill_width),
                                   static_cast<size_t>(kps::keel::kVellumMaxPurePrefillRows)));
    if (slot.ready || slot.remaining_prompt == 0) {
      reject_request(400, "prefill step on ready or empty slot");
    }
    if (ids.empty() || ids.size() > slot.remaining_prompt) {
      reject_request(400, "prefill chunk exceeds remaining");
    }
    for (int32_t tok : ids) {
      if (tok < 0 || tok >= vocab_) reject_request(400, "prefill token out of vocabulary range");
    }
    if (slot.client_scope != 0) {
      require(slot.cursor + ids.size() <= slot.prompt_tokens.size() &&
                  std::equal(ids.begin(), ids.end(),
                             slot.prompt_tokens.begin() + static_cast<std::ptrdiff_t>(slot.cursor)),
              "prefill tokens diverge from admitted cache_prompt envelope");
    }

    if (is_last) {
      require(ids.size() == 1u && slot.remaining_prompt == 1u,
              "prefill_last did not land on final prompt token");
      if (slot.client_scope != 0 && !slot.sealed) {
        slot.sealed = true;
        slot.sealed_len = slot.cursor;
        std::string err;
        require(backend_.save_seal_checkpoint(
                    slot.slot_index, static_cast<int32_t>(slot.sealed_len), err),
                "backend save_seal_checkpoint failed: " + err);
      }
      std::vector<float> logits;
      forward_slot_span(slot, slot.cursor, ids, /*emit_last_logit=*/true, &logits);
      slot.remaining_prompt = 0;
      slot.ready = true;
      write_frame(out, Kind::logits, logits.data(), logits.size(), h.request_id);
      return;
    }

    forward_slot_span(slot, slot.cursor, ids, /*emit_last_logit=*/false, nullptr);
    slot.remaining_prompt -= ids.size();
    ++stats_.prefill_chunks;
    write_empty(out, Kind::prefix_ready, h.request_id);
  }

  void handle_paired_prefix(FILE* in, FILE* out, Header h) {
    const auto words = read_frame<int32_t>(in, h, Kind::paired_prefix, kPairedPrefixWords);
    if (words.size() >= 10u &&
        (words[0] == kMultiPrefillMagic || words[0] == kMultiPrefillTailMagic)) {
      const bool is_tail = (words[0] == kMultiPrefillTailMagic);
      require(!is_tail || !backend_.arch().is_looped,
              "unaligned multi_prefill tail requires non-looped architecture");
      const auto decoded =
          is_tail ? decode_multi_prefill_tail(words, h.request_id,
                                              static_cast<uint32_t>(effective_slot_capacity()))
                  : decode_multi_prefill(words, h.request_id,
                                         static_cast<uint32_t>(effective_slot_capacity()));
      require(decoded.has_value(), "malformed compact multi_prefill envelope");

      std::vector<Slot*> multi_slots;
      multi_slots.reserve(decoded->size());
      kps::keel::VellumMixedFrame frame{};
      frame.prefill_owners = static_cast<int32_t>(decoded->size());
      for (size_t i = 0; i < decoded->size(); ++i) {
        const auto& span = (*decoded)[i];
        Slot* s = find_active_request(span.request_id);
        require(s != nullptr && !s->ready && !s->ready_window.open() && s->client_scope != 0,
                "multi_prefill references inactive, ready, or unscoped slot");
        require(s->cursor == span.position && s->remaining_prompt > span.rows &&
                    span.position + span.rows < s->prompt_tokens.size(),
                "multi_prefill position/remaining mismatch");
        multi_slots.push_back(s);
        frame.prefill[i].slot = s->slot_index;
        frame.prefill[i].first_pos = static_cast<int32_t>(span.position);
        frame.prefill[i].n_rows = static_cast<int32_t>(span.rows);
        frame.prefill[i].tokens =
            std::span<const int32_t>(s->prompt_tokens).subspan(span.position, span.rows);
        frame.prefill[i].emit_last_logit = false;
      }
      require(frame.validate(static_cast<int32_t>(cfg_.lanes)),
              "multi_prefill failed VellumMixedFrame validation");

      std::vector<uint64_t> participant_reqs;
      participant_reqs.reserve(decoded->size());
      for (const auto& span : *decoded) participant_reqs.push_back(span.request_id);

      std::string err;
      if (!try_forward_mixed_frame_with_eviction(frame, cfg_.enable_dspark, nullptr, 0u, err)) {
        reject_request(503, "backend multi_prefill forward failed: " + err,
                       std::move(participant_reqs));
      }

      ++stats_.paired_prefix_frames;
      for (size_t i = 0; i < decoded->size(); ++i) {
        multi_slots[i]->cursor += (*decoded)[i].rows;
        multi_slots[i]->remaining_prompt -= (*decoded)[i].rows;
        write_frame_noflush<uint8_t>(out, Kind::prefix_ready, nullptr, 0u,
                                     multi_slots[i]->request_id);
      }
      flush_tape(out);
      return;
    }

    if (words.size() >= 10u && words[0] == kMultiPrefillLastMagic) {
      require(!backend_.arch().is_looped,
              "coalesced multi_prefill_last requires non-looped architecture");
      const auto decoded = decode_multi_prefill_last(
          words, h.request_id, static_cast<uint32_t>(effective_slot_capacity()));
      require(decoded.has_value(), "malformed compact multi_prefill_last envelope");

      const size_t K = decoded->size();
      std::vector<uint64_t> participant_reqs;
      participant_reqs.reserve(K);
      for (const auto& span : *decoded) participant_reqs.push_back(span.request_id);

      std::vector<Slot*> multi_slots;
      multi_slots.reserve(K);
      std::vector<std::array<int32_t, 1>> tok_buf(K);
      kps::keel::VellumMixedFrame frame{};
      frame.decode_owners = static_cast<int32_t>(K);
      for (size_t i = 0; i < K; ++i) {
        const auto& span = (*decoded)[i];
        Slot* s = find_active_request(span.request_id);
        if (s == nullptr || s->ready || s->ready_window.open() || s->client_scope == 0 ||
            s->cursor != span.position || s->remaining_prompt != 1u ||
            span.position + 1u != s->prompt_tokens.size()) {
          reject_request(400, "multi_prefill_last slot state mismatch", participant_reqs);
        }
        if (!s->sealed) {
          s->sealed = true;
          s->sealed_len = s->cursor;
          std::string seal_err;
          if (!backend_.save_seal_checkpoint(s->slot_index, static_cast<int32_t>(s->sealed_len),
                                             seal_err)) {
            reject_request(503, "backend save_seal_checkpoint failed: " + seal_err,
                           participant_reqs);
          }
        }
        multi_slots.push_back(s);
        tok_buf[i][0] = s->prompt_tokens.back();
        frame.decode[i].slot = s->slot_index;
        frame.decode[i].first_pos = static_cast<int32_t>(span.position);
        frame.decode[i].n_rows = 1;
        frame.decode[i].tokens = tok_buf[i];
        frame.decode[i].speculative_verify = false;
      }
      require(frame.validate(static_cast<int32_t>(cfg_.lanes)),
              "multi_prefill_last failed VellumMixedFrame validation");

      std::string err;
      if (!try_forward_mixed_frame_with_eviction(frame, cfg_.enable_dspark, &logits_scratch_, K,
                                                 err)) {
        reject_request(503, "backend multi_prefill_last forward failed: " + err,
                       std::move(participant_reqs));
      }

      const bool use_multi_mapped = mapped_ && K <= mapped_.slots();
      for (size_t i = 0; i < K; ++i) {
        multi_slots[i]->cursor += 1u;
        multi_slots[i]->remaining_prompt = 0u;
        multi_slots[i]->ready = true;
        const auto owner_span = std::span<const float>(
            logits_scratch_.data() + i * static_cast<size_t>(vocab_), static_cast<size_t>(vocab_));
        if (use_multi_mapped) {
          const uint64_t seq =
              mapped_.publish_slot(static_cast<uint32_t>(i), multi_slots[i]->request_id, owner_span);
          ++stats_.mapped_verify_publishes;
          const std::array<uint64_t, 2> ref{seq, static_cast<uint64_t>(i)};
          write_frame_noflush(out, Kind::mapped_verify_rows, ref.data(), ref.size(),
                              multi_slots[i]->request_id);
        } else {
          write_frame_noflush(out, Kind::logits, owner_span.data(), owner_span.size(),
                              multi_slots[i]->request_id);
        }
      }
      flush_tape(out);
      return;
    }

    const auto decoded = decode_paired_prefix(
        words, h.request_id, static_cast<uint32_t>(effective_slot_capacity()));
    require(decoded.has_value(), "malformed paired_prefix envelope");

    std::array<Slot*, 2> pair_slots{};
    kps::keel::VellumMixedFrame frame{};
    frame.prefill_owners = 2;
    for (size_t i = 0; i < 2u; ++i) {
      const auto& span = (*decoded)[i];
      Slot* s = find_active_request(span.request_id);
      require(s != nullptr && !s->ready && !s->ready_window.open(),
              "paired_prefix references inactive or ready slot");
      require(s->cursor == span.position && s->remaining_prompt > span.tokens.size(),
              "paired_prefix position/remaining mismatch");
      if (s->client_scope != 0) {
        require(span.position + span.tokens.size() < s->prompt_tokens.size() &&
                    std::equal(span.tokens.begin(), span.tokens.end(),
                               s->prompt_tokens.begin() + static_cast<std::ptrdiff_t>(span.position)),
                "paired_prefix tokens diverge from admitted prompt");
      }
      pair_slots[i] = s;
      frame.prefill[i].slot = s->slot_index;
      frame.prefill[i].first_pos = static_cast<int32_t>(span.position);
      frame.prefill[i].n_rows = static_cast<int32_t>(span.tokens.size());
      frame.prefill[i].tokens = span.tokens;
      frame.prefill[i].emit_last_logit = false;
    }
    require(frame.validate(static_cast<int32_t>(cfg_.lanes)),
            "paired_prefix failed VellumMixedFrame validation");

    std::vector<uint64_t> participant_reqs{pair_slots[0]->request_id, pair_slots[1]->request_id};
    std::string err;
    if (!try_forward_mixed_frame_with_eviction(frame, cfg_.enable_dspark, nullptr, 0u, err)) {
      reject_request(503, "backend paired_prefix forward failed: " + err,
                     std::move(participant_reqs));
    }

    ++stats_.paired_prefix_frames;
    for (size_t i = 0; i < 2u; ++i) {
      pair_slots[i]->cursor += kPairedPrefixRows;
      pair_slots[i]->remaining_prompt -= kPairedPrefixRows;
      write_empty(out, Kind::prefix_ready, pair_slots[i]->request_id);
    }
  }

  void handle_ready_prefix_pull(FILE* in, FILE* out, Header h, Slot& slot) {
    const auto args = read_frame<uint32_t>(in, h, Kind::ready_prefix_pull, 2u);
    require(args.size() == 2u, "ready_prefix_pull expects 2 uint32 words");
    require(slot.client_scope != 0 && !slot.ready && slot.remaining_prompt >= 1u,
            "ready_prefix_pull requires active scoped prefill slot");
    ++stats_.ready_prefix_pulls;

    if (cfg_.mixed_gpu_frame) {
      const uint32_t cur = slot.ready_window.offer_mixed(
          args[0], args[1], static_cast<uint32_t>(slot.cursor), slot.prompt_tokens.size());
      write_frame(out, Kind::ready_prefix_cursor, &cur, 1u, h.request_id);
      return;
    }

    require(cfg_.ready_prefix && slot.remaining_prompt > 1u,
            "ready_prefix_pull received while ready_prefix mode disabled");
    const uint32_t cur = slot.ready_window.pull(
        args[0], args[1], static_cast<uint32_t>(slot.cursor), slot.prompt_tokens.size(),
        [&](uint32_t pos, uint32_t n) {
          const auto span = std::span<const int32_t>(slot.prompt_tokens).subspan(pos, n);
          forward_slot_span(slot, pos, span, /*emit_last_logit=*/false, nullptr);
          slot.remaining_prompt -= n;
        });
    write_frame(out, Kind::ready_prefix_cursor, &cur, 1u, h.request_id);
  }

  // Collect open 128-aligned mixed-GPU-frame prefill partners not in `exclude`.
  // Cap TOTAL piggybacked prefill rows to cfg_.mixed_slice_rows (preventing 4x2048=8192-row
  // head-of-line decode stalls!) and round-robin across waiting prefillers for fair progress.
  std::vector<MixedPrefillPartner> collect_mixed_partners(std::span<Slot* const> exclude) {
    std::vector<MixedPrefillPartner> partners;
    if (!cfg_.mixed_gpu_frame || slots_.empty()) return partners;
    uint32_t total_rows = 0u;
    const uint32_t cap_rows = std::min(
        static_cast<uint32_t>(kps::keel::kVellumMaxMixedPrefillRows), cfg_.mixed_slice_rows);
    const size_t n_slots = slots_.size();
    const size_t start = mixed_rr_cursor_ % n_slots;
    for (size_t off = 0u; off < n_slots; ++off) {
      auto& s = slots_[(start + off) % n_slots];
      if (!s.active || s.ready || !s.ready_window.open()) continue;
      if (std::find(exclude.begin(), exclude.end(), &s) != exclude.end()) continue;
      const uint32_t avail_cap = cap_rows - total_rows;
      if (avail_cap < ReadyPrefixWindow::kMixedAlign) break;
      const uint32_t slice = s.ready_window.next_mixed_slice(
          static_cast<uint32_t>(s.cursor), avail_cap);
      if (slice < ReadyPrefixWindow::kMixedAlign) continue;
      if (s.cursor + slice >= s.prompt_tokens.size()) continue;
      partners.push_back({&s, static_cast<uint32_t>(s.cursor), slice});
      total_rows += slice;
      if (partners.size() >= static_cast<size_t>(kps::keel::kVellumMaxPrefillOwners)) break;
    }
    if (!partners.empty()) mixed_rr_cursor_ = (start + 1u) % n_slots;
    return partners;
  }

  // Build normalized ProposalMass rows for each proposed token.
  // Uses support_hook_ if registered; otherwise emits exact point-mass support
  // {{proposed_token, 1.0f}}, which is unbiased under Leviathan verification.
  std::vector<std::vector<std::vector<ProposalMass>>> build_proposal_support(
      const kps::keel::VellumDSparkBatchRequest& breq,
      const kps::keel::VellumDSparkBatchResult& bres) {
    std::vector<std::vector<std::vector<ProposalMass>>> out;
    if (support_hook_ && support_hook_(breq, bres, out)) {
      return out;
    }
    out.resize(static_cast<size_t>(bres.count));
    for (int32_t i = 0; i < bres.count; ++i) {
      const auto& o = bres.owners[static_cast<size_t>(i)];
      out[static_cast<size_t>(i)].resize(static_cast<size_t>(o.n_drafted));
      for (int32_t r = 0; r < o.n_drafted; ++r) {
        out[static_cast<size_t>(i)][static_cast<size_t>(r)].push_back(
            ProposalMass{o.tokens[static_cast<size_t>(r)], 1.0f});
      }
    }
    return out;
  }

  void settle_speculative(Slot& slot, int32_t keep_count) {
    require(slot.snapshot_active, "keep/settle without active speculative snapshot");
    require(keep_count >= 1 && keep_count <= 1 + slot.pending_proposals,
            "keep count outside verified proposal range");
    std::string err;
    require(backend_.commit_slot(slot.slot_index, keep_count, err),
            "backend commit_slot failed: " + err);
    slot.cursor = slot.snapshot_base_pos + static_cast<size_t>(keep_count);
    slot.snapshot_active = false;
    slot.pending_proposals = 0;
  }

  void handle_keep(FILE* in, FILE* out, Header h, Slot& slot) {
    const auto vals = read_frame<int32_t>(in, h, Kind::keep, 1u);
    require(vals.size() == 1u, "keep expects 1 int32");
    settle_speculative(slot, vals[0]);
    ++stats_.keep_settlements;
    write_empty(out, Kind::settled, h.request_id);
  }

  void emit_verify_reply(FILE* out, uint64_t req_id, uint32_t mapped_slot,
                         const std::vector<int32_t>& proposals,
                         const std::vector<std::vector<ProposalMass>>& support,
                         std::span<const float> logits, bool multi_slot_ref) {
    if (cfg_.sampled_proposals) {
      write_sampled_proposals(out, proposals, support, req_id);
    } else {
      write_frame(out, Kind::proposals, proposals.data(), proposals.size(), req_id);
    }
    if (mapped_ && cfg_.sampled_proposals && mapped_slot < mapped_.slots()) {
      const uint64_t seq = mapped_.publish_slot(mapped_slot, req_id, logits);
      ++stats_.mapped_verify_publishes;
      if (multi_slot_ref) {
        const std::array<uint64_t, 2> ref{seq, static_cast<uint64_t>(mapped_slot)};
        write_frame(out, Kind::mapped_verify_rows, ref.data(), ref.size(), req_id);
      } else {
        write_frame(out, Kind::mapped_verify_rows, &seq, 1u, req_id);
      }
    } else {
      write_frame(out, Kind::verify_rows, logits.data(), logits.size(), req_id);
    }
  }

  void handle_decode_token(FILE* in, FILE* out, Header h, Slot& slot, Kind kind) {
    const bool joined = (kind == Kind::settle_token);
    const auto ids = read_frame<int32_t>(in, h, kind, joined ? 2u : 1u);
    if (joined && !cfg_.join_settle) {
      reject_request(400, "settle_token disabled in executor config");
    }
    if (++slot.commands > cfg_.draw_limit) {
      reject_request(400, "slot exhausted draw_limit");
    }
    if (ids.size() != (joined ? 2u : 1u)) {
      reject_request(400, "invalid token payload count");
    }
    if (joined) {
      settle_speculative(slot, ids[0]);
      ++stats_.settle_token_calls;
    }
    const int32_t anchor = ids.back();
    if (anchor < 0 || anchor >= vocab_) {
      reject_request(400, "decode token ID out of vocabulary bounds");
    }
    if (slot.cursor >= static_cast<size_t>(effective_slot_capacity())) {
      reject_request(400, "decode step exceeds executor context capacity", {slot.request_id});
    }

    const uint32_t occupied = count_active();
    bool has_prefilling_sibling = false;
    for (const auto& other : slots_) {
      if (&other != &slot && other.active && !other.ready && other.remaining_prompt > 0) {
        has_prefilling_sibling = true;
        break;
      }
    }
    const bool can_draft =
        cfg_.enable_dspark && backend_.dspark_ready() && !slot.dspark_taps_stale &&
        kind != Kind::plain_token &&
        (occupied == 1u || (cfg_.allow_mixed_draft && has_prefilling_sibling) ||
         cfg_.mixed_gpu_frame);

    const int32_t max_verify_draft =
        std::min(cfg_.proposal_limit, kps::keel::kVellumMaxDecodeRowsPerOwner - 1);

    if (can_draft && max_verify_draft >= 1 &&
        static_cast<int32_t>(slot.cursor) + 1 + max_verify_draft <= effective_slot_capacity()) {
      kps::keel::VellumDSparkBatchRequest breq{};
      breq.count = 1;
      auto& oreq = breq.owners[0];
      oreq.slot = slot.slot_index;
      oreq.anchor_token = anchor;
      oreq.anchor_pos = static_cast<int32_t>(slot.cursor);
      oreq.max_draft = max_verify_draft;
      oreq.draw.greedy = (cfg_.dspark_temperature <= 0.0f);
      oreq.draw.temperature = cfg_.dspark_temperature;
      for (auto& u : oreq.draw.uniforms) {
        u = std::generate_canonical<double, 53>(slot.draft_rng);
      }

      kps::keel::VellumDSparkBatchResult bres{};
      std::string err;
      const bool dspark_ok = backend_.dspark_draft_many(breq, bres, err);
      if (!dspark_ok && is_unrecoverable_kfd_fault(err)) {
        fatal_fault_ = true;
        reject_request(503, "backend dspark forward failed: " + err, {slot.request_id});
      }
      if (dspark_ok && bres.count == 1 && bres.owners[0].valid && bres.owners[0].n_drafted > 0) {
        const auto& ores = bres.owners[0];
        const int32_t n_draft = ores.n_drafted;
        std::vector<int32_t> proposals(ores.tokens.begin(), ores.tokens.begin() + n_draft);
        std::vector<int32_t> verify_ids;
        verify_ids.reserve(static_cast<size_t>(1 + n_draft));
        verify_ids.push_back(anchor);
        verify_ids.insert(verify_ids.end(), proposals.begin(), proposals.end());

        if (!backend_.snapshot_slot(slot.slot_index, err)) {
          if (is_unrecoverable_kfd_fault(err)) {
            fatal_fault_ = true;
            reject_request(503, "backend snapshot_slot failed: " + err, {slot.request_id});
          }
          require(false, "backend snapshot_slot failed: " + err);
        }
        slot.snapshot_active = true;
        slot.snapshot_base_pos = slot.cursor;
        slot.pending_proposals = n_draft;

        Slot* excl[1]{&slot};
        auto partners = collect_mixed_partners(excl);

        kps::keel::VellumMixedFrame frame{};
        frame.decode_owners = 1;
        frame.decode[0].slot = slot.slot_index;
        frame.decode[0].first_pos = static_cast<int32_t>(slot.cursor);
        frame.decode[0].n_rows = static_cast<int32_t>(verify_ids.size());
        frame.decode[0].tokens = verify_ids;
        frame.decode[0].speculative_verify = true;

        frame.prefill_owners = static_cast<int32_t>(partners.size());
        for (size_t p = 0; p < partners.size(); ++p) {
          const auto& mp = partners[p];
          frame.prefill[p].slot = mp.slot->slot_index;
          frame.prefill[p].first_pos = static_cast<int32_t>(mp.pos);
          frame.prefill[p].n_rows = static_cast<int32_t>(mp.rows);
          frame.prefill[p].tokens =
              std::span<const int32_t>(mp.slot->prompt_tokens).subspan(mp.pos, mp.rows);
          frame.prefill[p].emit_last_logit = false;
        }
        require(frame.validate(static_cast<int32_t>(cfg_.lanes)),
                "single-owner mixed verify frame validation failed");

        if (!try_forward_mixed_frame_with_eviction(frame, /*capture_taps=*/true, &logits_scratch_,
                                                   verify_ids.size(), err)) {
          if (frame.prefill_owners > 0 && !fatal_fault_ && !is_unrecoverable_kfd_fault(err)) {
            partners.clear();
            frame.prefill_owners = 0;
            if (!try_forward_mixed_frame_with_eviction(frame, /*capture_taps=*/true,
                                                       &logits_scratch_, verify_ids.size(), err)) {
              reject_request(503, "backend verify forward failed: " + err, {slot.request_id});
            }
          } else {
            reject_request(503, "backend verify forward failed: " + err, {slot.request_id});
          }
        }

        slot.cursor += verify_ids.size();
        ++stats_.single_draft_calls;
        stats_.dspark_proposals_total += static_cast<uint64_t>(n_draft);
        if (!partners.empty()) {
          ++stats_.mixed_gpu_frames;
          for (const auto& mp : partners) {
            mp.slot->cursor += mp.rows;
            mp.slot->remaining_prompt -= mp.rows;
            stats_.mixed_prefill_rows += mp.rows;
          }
        }

        const auto support = build_proposal_support(breq, bres);
        emit_verify_reply(out, h.request_id, 0u, proposals, support[0], logits_scratch_,
                          /*multi_slot_ref=*/false);
        return;
      }
    }

    // Plain single-token decode fallback.
    const std::array<int32_t, 1> single{anchor};
    forward_slot_span(slot, slot.cursor, single, /*emit_last_logit=*/true, &logits_scratch_);
    write_frame(out, Kind::logits, logits_scratch_.data(), logits_scratch_.size(), h.request_id);
  }

  void handle_cohort(FILE* in, FILE* out, Header h) {
    const auto tokens = read_frame<CohortToken>(in, h, Kind::cohort, 2u);
    require(tokens.size() == 2u && tokens[0].request_id == h.request_id &&
                tokens[0].request_id != tokens[1].request_id,
            "invalid 2-way cohort frame");

    std::array<Slot*, 2> members{};
    std::array<std::array<int32_t, 1>, 2> tok_buf{};
    kps::keel::VellumMixedFrame frame{};
    frame.decode_owners = 2;
    for (size_t i = 0; i < 2u; ++i) {
      Slot* s = find_active_request(tokens[i].request_id);
      require(s != nullptr && s->ready, "cohort references inactive or unready slot");
      require(++s->commands <= cfg_.draw_limit, "cohort slot exhausted draw_limit");
      require(tokens[i].token >= 0 && tokens[i].token < vocab_, "cohort token out of bounds");
      members[i] = s;
      tok_buf[i][0] = tokens[i].token;
      frame.decode[i].slot = s->slot_index;
      frame.decode[i].first_pos = static_cast<int32_t>(s->cursor);
      frame.decode[i].n_rows = 1;
      frame.decode[i].tokens = tok_buf[i];
      frame.decode[i].speculative_verify = false;
    }
    require(frame.validate(static_cast<int32_t>(cfg_.lanes)),
            "cohort frame failed VellumMixedFrame validation");

    std::vector<float> logits;
    std::string err;
    std::vector<uint64_t> participant_reqs{tokens[0].request_id, tokens[1].request_id};
    if (!try_forward_mixed_frame_with_eviction(frame, cfg_.enable_dspark, &logits, 2u, err)) {
      reject_request(503, "backend cohort forward failed: " + err, std::move(participant_reqs));
    }

    for (size_t i = 0; i < 2u; ++i) {
      members[i]->cursor += 1u;
      write_frame(out, Kind::logits, logits.data() + i * static_cast<size_t>(vocab_),
                  static_cast<size_t>(vocab_), members[i]->request_id);
    }
  }

  [[nodiscard]] int32_t effective_multi_draft_limit(size_t k_owners) const noexcept {
    if (backend_.arch().is_looped || k_owners < 2u || cfg_.multi_proposal_schedule.empty()) {
      return std::min(cfg_.proposal_limit, kps::keel::kVellumMaxDecodeRowsPerOwner - 1);
    }
    const size_t idx = std::min(k_owners - 2u, cfg_.multi_proposal_schedule.size() - 1u);
    const int32_t capped = std::min(cfg_.proposal_limit, cfg_.multi_proposal_schedule[idx]);
    return std::min(std::max<int32_t>(0, capped), kps::keel::kVellumMaxDecodeRowsPerOwner - 1);
  }

  void handle_multi_draft(FILE* in, FILE* out, Header h) {
    const auto tokens = read_frame<CohortToken>(in, h, Kind::multi_draft, cfg_.lanes);
    require(tokens.size() >= 2u && tokens.size() <= cfg_.lanes &&
                tokens[0].request_id == h.request_id,
            "invalid multi_draft envelope");

    const size_t K = tokens.size();
    std::vector<uint64_t> participant_reqs;
    participant_reqs.reserve(K);
    for (size_t i = 0; i < K; ++i) participant_reqs.push_back(tokens[i].request_id);

    std::vector<Slot*> members(K, nullptr);
    for (size_t i = 0; i < K; ++i) {
      Slot* s = find_active_request(tokens[i].request_id);
      if (s == nullptr || !s->ready) {
        reject_request(400, "multi_draft references inactive or unready slot", participant_reqs);
      }
      for (size_t j = 0; j < i; ++j) {
        if (members[j] == s) {
          reject_request(400, "duplicate owner in multi_draft", participant_reqs);
        }
      }
      if (tokens[i].reserved > 0u) {
        if (!cfg_.join_settle) {
          reject_request(400, "inline multi_draft settlement disabled in executor config",
                         participant_reqs);
        }
        const int32_t keep_count = static_cast<int32_t>(tokens[i].reserved);
        if (!s->snapshot_active || keep_count < 1 || keep_count > 1 + s->pending_proposals) {
          reject_request(400, "multi_draft inline keep out of range or missing snapshot",
                         participant_reqs);
        }
        std::string commit_err;
        if (!backend_.commit_slot(s->slot_index, keep_count, commit_err)) {
          reject_request(503, "backend multi_draft commit_slot failed: " + commit_err,
                         participant_reqs);
        }
        s->cursor = s->snapshot_base_pos + static_cast<size_t>(keep_count);
        s->snapshot_active = false;
        s->pending_proposals = 0;
        ++stats_.settle_token_calls;
      } else if (s->snapshot_active) {
        reject_request(400, "multi_draft references unsettled slot", participant_reqs);
      }
      if (++s->commands > cfg_.draw_limit) {
        reject_request(400, "multi_draft slot exhausted draw_limit", participant_reqs);
      }
      if (tokens[i].token < 0 || tokens[i].token >= vocab_) {
        reject_request(400, "multi_draft anchor token out of bounds", participant_reqs);
      }
      members[i] = s;
    }

    const int32_t max_verify_draft = effective_multi_draft_limit(K);
    bool any_taps_stale = false;
    for (const Slot* s : members) {
      if (s->dspark_taps_stale) {
        any_taps_stale = true;
        break;
      }
    }

    if (cfg_.enable_dspark && backend_.dspark_ready() && !any_taps_stale &&
        max_verify_draft >= 1) {
      kps::keel::VellumDSparkBatchRequest breq{};
      breq.count = static_cast<int32_t>(K);
      bool all_fit = true;
      for (size_t i = 0; i < K; ++i) {
        if (static_cast<int32_t>(members[i]->cursor) + 1 + max_verify_draft >
            effective_slot_capacity()) {
          all_fit = false;
          break;
        }
        auto& oreq = breq.owners[i];
        oreq.slot = members[i]->slot_index;
        oreq.anchor_token = tokens[i].token;
        oreq.anchor_pos = static_cast<int32_t>(members[i]->cursor);
        oreq.max_draft = max_verify_draft;
        oreq.draw.greedy = (cfg_.dspark_temperature <= 0.0f);
        oreq.draw.temperature = cfg_.dspark_temperature;
        for (auto& u : oreq.draw.uniforms) {
          u = std::generate_canonical<double, 53>(members[i]->draft_rng);
        }
      }

      kps::keel::VellumDSparkBatchResult bres{};
      std::string err;
      const bool dspark_ok = all_fit && backend_.dspark_draft_many(breq, bres, err);
      if (all_fit && !dspark_ok && is_unrecoverable_kfd_fault(err)) {
        fatal_fault_ = true;
        reject_request(503, "backend multi_draft dspark failed: " + err,
                       std::move(participant_reqs));
      }
      if (dspark_ok && bres.count == static_cast<int32_t>(K)) {
        ++stats_.batched_dspark_calls;
        bool uniform_valid = true;
        int32_t n_draft = max_verify_draft;
        for (size_t i = 0; i < K; ++i) {
          const auto& ores = bres.owners[i];
          if (!ores.valid || ores.n_drafted < 1 || ores.n_drafted > max_verify_draft) {
            uniform_valid = false;
            break;
          }
          n_draft = std::min(n_draft, ores.n_drafted);
        }

        if (uniform_valid && n_draft >= 1) {
          auto support = build_proposal_support(breq, bres);
          for (size_t i = 0; i < K; ++i) {
            if (support[i].size() > static_cast<size_t>(n_draft)) {
              support[i].resize(static_cast<size_t>(n_draft));
            }
          }
          auto partners = collect_mixed_partners(members);

          std::vector<std::vector<int32_t>> verify_ids(K);
          kps::keel::VellumMixedFrame frame{};
          frame.decode_owners = static_cast<int32_t>(K);
          for (size_t i = 0; i < K; ++i) {
            if (!backend_.snapshot_slot(members[i]->slot_index, err)) {
              if (is_unrecoverable_kfd_fault(err)) {
                fatal_fault_ = true;
                reject_request(503, "backend multi_draft snapshot_slot failed: " + err,
                               std::move(participant_reqs));
              }
              require(false, "backend multi_draft snapshot_slot failed: " + err);
            }
            members[i]->snapshot_active = true;
            members[i]->snapshot_base_pos = members[i]->cursor;
            members[i]->pending_proposals = n_draft;

            verify_ids[i].reserve(static_cast<size_t>(1 + n_draft));
            verify_ids[i].push_back(tokens[i].token);
            for (int32_t r = 0; r < n_draft; ++r) {
              verify_ids[i].push_back(bres.owners[i].tokens[static_cast<size_t>(r)]);
            }
            frame.decode[i].slot = members[i]->slot_index;
            frame.decode[i].first_pos = static_cast<int32_t>(members[i]->cursor);
            frame.decode[i].n_rows = static_cast<int32_t>(1 + n_draft);
            frame.decode[i].tokens = verify_ids[i];
            frame.decode[i].speculative_verify = true;
          }

          frame.prefill_owners = static_cast<int32_t>(partners.size());
          for (size_t p = 0; p < partners.size(); ++p) {
            const auto& mp = partners[p];
            frame.prefill[p].slot = mp.slot->slot_index;
            frame.prefill[p].first_pos = static_cast<int32_t>(mp.pos);
            frame.prefill[p].n_rows = static_cast<int32_t>(mp.rows);
            frame.prefill[p].tokens =
                std::span<const int32_t>(mp.slot->prompt_tokens).subspan(mp.pos, mp.rows);
            frame.prefill[p].emit_last_logit = false;
          }
          require(frame.validate(static_cast<int32_t>(cfg_.lanes)),
                  "multi_draft mixed frame validation failed");

          const size_t rows_per_owner = static_cast<size_t>(1 + n_draft);
          const size_t owner_floats = rows_per_owner * static_cast<size_t>(vocab_);
          if (!try_forward_mixed_frame_with_eviction(frame, /*capture_taps=*/true,
                                                     &logits_scratch_, K * rows_per_owner, err)) {
            if (frame.prefill_owners > 0 && !fatal_fault_ && !is_unrecoverable_kfd_fault(err)) {
              partners.clear();
              frame.prefill_owners = 0;
              if (!try_forward_mixed_frame_with_eviction(frame, /*capture_taps=*/true,
                                                         &logits_scratch_, K * rows_per_owner,
                                                         err)) {
                reject_request(503, "backend multi_draft forward failed: " + err,
                               std::move(participant_reqs));
              }
            } else {
              reject_request(503, "backend multi_draft forward failed: " + err,
                             std::move(participant_reqs));
            }
          }

          ++stats_.multi_draft_calls;
          stats_.dspark_proposals_total += static_cast<uint64_t>(K) * static_cast<uint64_t>(n_draft);
          if (!partners.empty()) {
            ++stats_.mixed_gpu_frames;
            for (const auto& mp : partners) {
              mp.slot->cursor += mp.rows;
              mp.slot->remaining_prompt -= mp.rows;
              stats_.mixed_prefill_rows += mp.rows;
            }
          }

          const bool use_multi_mapped = mapped_ && cfg_.sampled_proposals && K <= mapped_.slots();
          for (size_t i = 0; i < K; ++i) {
            members[i]->cursor += rows_per_owner;
            std::vector<int32_t> props(bres.owners[i].tokens.begin(),
                                       bres.owners[i].tokens.begin() + n_draft);
            const auto owner_span =
                std::span<const float>(logits_scratch_).subspan(i * owner_floats, owner_floats);
            emit_verify_reply(out, members[i]->request_id,
                              use_multi_mapped ? static_cast<uint32_t>(i) : kMaxManagedLanes,
                              props, support[i], owner_span, /*multi_slot_ref=*/use_multi_mapped);
          }
          return;
        }
      }
    }

    // Fallback / adaptive dl=0 path: K-way plain batched decode in one VellumMixedFrame
    // (preserving mixed prefill partner piggybacking). On Inkwell (!is_looped), skip
    // DSpark v2 tap capture on dl=0 to avoid 47 MB/step w_kv_ctx GEMVs + tap scatters,
    // and publish logits over /dev/shm MappedVerifyRows instead of the POSIX pipe!
    auto partners = collect_mixed_partners(members);
    std::vector<std::array<int32_t, 1>> tok_buf(K);
    kps::keel::VellumMixedFrame frame{};
    frame.decode_owners = static_cast<int32_t>(K);
    for (size_t i = 0; i < K; ++i) {
      tok_buf[i][0] = tokens[i].token;
      frame.decode[i].slot = members[i]->slot_index;
      frame.decode[i].first_pos = static_cast<int32_t>(members[i]->cursor);
      frame.decode[i].n_rows = 1;
      frame.decode[i].tokens = tok_buf[i];
      frame.decode[i].speculative_verify = false;
    }
    frame.prefill_owners = static_cast<int32_t>(partners.size());
    for (size_t p = 0; p < partners.size(); ++p) {
      const auto& mp = partners[p];
      frame.prefill[p].slot = mp.slot->slot_index;
      frame.prefill[p].first_pos = static_cast<int32_t>(mp.pos);
      frame.prefill[p].n_rows = static_cast<int32_t>(mp.rows);
      frame.prefill[p].tokens =
          std::span<const int32_t>(mp.slot->prompt_tokens).subspan(mp.pos, mp.rows);
      frame.prefill[p].emit_last_logit = false;
    }
    require(frame.validate(static_cast<int32_t>(cfg_.lanes)),
            "multi_draft fallback frame validation failed");
    const bool capture_dl0_taps =
        (backend_.arch().is_looped || !partners.empty()) ? cfg_.enable_dspark : false;
    std::string err;
    if (!try_forward_mixed_frame_with_eviction(frame, capture_dl0_taps, &logits_scratch_, K,
                                               err)) {
      if (frame.prefill_owners > 0 && !fatal_fault_ && !is_unrecoverable_kfd_fault(err)) {
        partners.clear();
        frame.prefill_owners = 0;
        const bool retry_taps = backend_.arch().is_looped ? cfg_.enable_dspark : false;
        if (!try_forward_mixed_frame_with_eviction(frame, retry_taps, &logits_scratch_, K,
                                                   err)) {
          reject_request(503, "backend multi_draft fallback forward failed: " + err,
                         std::move(participant_reqs));
        }
        if (!retry_taps && cfg_.enable_dspark) {
          for (Slot* s : members) s->dspark_taps_stale = true;
        }
      } else {
        reject_request(503, "backend multi_draft fallback forward failed: " + err,
                       std::move(participant_reqs));
      }
    } else if (!capture_dl0_taps && cfg_.enable_dspark) {
      for (Slot* s : members) s->dspark_taps_stale = true;
    }
    if (!partners.empty()) {
      ++stats_.mixed_gpu_frames;
      for (const auto& mp : partners) {
        mp.slot->cursor += mp.rows;
        mp.slot->remaining_prompt -= mp.rows;
        stats_.mixed_prefill_rows += mp.rows;
      }
    }
    const bool use_multi_mapped = mapped_ && K <= mapped_.slots();
    for (size_t i = 0; i < K; ++i) {
      members[i]->cursor += 1u;
      const auto owner_span = std::span<const float>(
          logits_scratch_.data() + i * static_cast<size_t>(vocab_), static_cast<size_t>(vocab_));
      if (use_multi_mapped) {
        const uint64_t seq =
            mapped_.publish_slot(static_cast<uint32_t>(i), members[i]->request_id, owner_span);
        ++stats_.mapped_verify_publishes;
        const std::array<uint64_t, 2> ref{seq, static_cast<uint64_t>(i)};
        write_frame_noflush(out, Kind::mapped_verify_rows, ref.data(), ref.size(),
                            members[i]->request_id);
      } else {
        write_frame_noflush(out, Kind::logits, owner_span.data(), owner_span.size(),
                            members[i]->request_id);
      }
    }
    flush_tape(out);
  }

  void handle_release(FILE* out, Header h, Slot& slot, bool park) {
    require(h.count == 0, "done/park_request payload must be empty");
    require(!park || (cfg_.enable_cache && slot.client_scope != 0),
            "park_request requires verified private cache scope");

    bool parked_ok = false;
    if (park && slot.sealed && slot.sealed_len > 0) {
      std::string err;
      bool rollback_ok = true;
      if (slot.snapshot_active) {
        if (!backend_.rollback_slot(slot.slot_index, static_cast<int32_t>(slot.snapshot_base_pos),
                                    err)) {
          rollback_ok = false;
        } else {
          slot.cursor = slot.snapshot_base_pos;
          slot.snapshot_active = false;
          slot.pending_proposals = 0;
        }
      }
      if (rollback_ok && slot.cursor > slot.sealed_len) {
        if (!backend_.rollback_slot(slot.slot_index, static_cast<int32_t>(slot.sealed_len), err)) {
          rollback_ok = false;
        } else {
          slot.cursor = slot.sealed_len;
        }
      }
      if (rollback_ok) {
        slot.parked_valid = true;
        slot.parked_scope = slot.client_scope;
        slot.parked_len = slot.sealed_len;
        slot.parked_tokens.assign(
            slot.prompt_tokens.begin(),
            slot.prompt_tokens.begin() + static_cast<std::ptrdiff_t>(slot.sealed_len));
        slot.lru_tick = ++lru_tick_;
        ++stats_.park_releases;
        parked_ok = true;
      } else if (is_unrecoverable_kfd_fault(err)) {
        fatal_fault_ = true;
        slot.snapshot_active = false;
        slot.pending_proposals = 0;
        clear_slot_active_state(slot);
        std::cerr << "ANNUL_VELLUM_EXECUTOR_FATAL_KFD_FAULT slot=" << slot.slot_index
                  << " park rollback failed: " << err << '\n';
        reject_request(503, "backend park rollback failed: " + err, {h.request_id});
      } else {
        std::cerr << "ANNUL_VELLUM_EXECUTOR_PARK_FALLBACK_WIPE slot=" << slot.slot_index
                  << " sealed_len=" << slot.sealed_len << " cursor=" << slot.cursor
                  << " reason=" << err << '\n';
        slot.snapshot_active = false;
        slot.pending_proposals = 0;
      }
    }
    if (!parked_ok) {
      reset_slot_with_new_fence(slot);
      ++stats_.done_wipes;
    }

    clear_slot_active_state(slot);

    write_empty(out, Kind::released, h.request_id);
  }

  kps::keel::VellumHipBackend& backend_;
  ExecutorConfig cfg_;
  ProposalSupportHook support_hook_;
  MappedVerifyRows mapped_;
  int32_t vocab_{0};
  int32_t vocab_unpadded_{0};
  int32_t vocab_padded_{0};
  int32_t backend_logit_vocab_{0};
  uint64_t next_scope_id_{0};
  uint64_t lru_tick_{0};
  size_t mixed_rr_cursor_{0u};
  std::vector<Slot> slots_;
  std::vector<float> raw_logits_scratch_;
  std::vector<float> logits_scratch_;
  ExecutorStats stats_{};
  bool fatal_fault_{false};
};

inline int parse_bounded_int(const char* text, int lo, int hi, const char* label) {
  std::size_t end = 0;
  const std::string s(text);
  const long v = std::stol(s, &end);
  if (end != s.size() || v < lo || v > hi) {
    throw std::invalid_argument(std::string("invalid ") + label);
  }
  return static_cast<int>(v);
}

inline bool env_is_on(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && std::string_view(v) == "on";
}

inline std::vector<int32_t> parse_multi_draft_schedule(std::string_view text) {
  std::vector<int32_t> out;
  size_t pos = 0u;
  while (pos < text.size()) {
    const size_t comma = text.find(',', pos);
    const std::string_view item =
        (comma == std::string_view::npos) ? text.substr(pos) : text.substr(pos, comma - pos);
    if (item.empty()) {
      throw std::invalid_argument("empty entry in ANNUL_WIDE_MULTI_DRAFT_LIMIT");
    }
    const std::string s(item);
    out.push_back(parse_bounded_int(s.c_str(), 0, static_cast<int>(kMaxProposals),
                                    "multi_draft_limit"));
    if (comma == std::string_view::npos) break;
    pos = comma + 1u;
    if (pos == text.size()) {
      throw std::invalid_argument("trailing comma in ANNUL_WIDE_MULTI_DRAFT_LIMIT");
    }
  }
  return out;
}

struct ExecutorCliParsed {
  bool show_help{false};
  ExecutorConfig cfg{};
  std::string model_path;
  std::string draft_arg{"off"};
};

inline ExecutorCliParsed parse_executor_cli(int argc, char** argv) {
  ExecutorCliParsed out;
  if (argc >= 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
    out.show_help = true;
    return out;
  }

  std::vector<const char*> pos;
  pos.reserve(static_cast<size_t>(argc));
  if (argc > 0) pos.push_back(argv[0]);
  bool cli_kv_set = false;
  kps::keel::tq_kv::VellumKvQuantMode cli_kv_quant = kps::keel::tq_kv::VellumKvQuantMode::FP16;
  bool cli_kv_pool_set = false;
  uint32_t cli_kv_pool_tokens = 0u;
#if defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_CUDA_KV_VMM) || defined(ANNUL_HAS_CATALYST_METAL)
  bool elastic_global_kv = true;
#else
  bool elastic_global_kv = false;
#endif
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--kv-quant" || arg == "--kv-mode") {
      if (i + 1 >= argc) throw std::invalid_argument("missing value for --kv-quant/--kv-mode");
      cli_kv_quant = parse_kv_quant_mode(argv[++i]);
      cli_kv_set = true;
      continue;
    }
    constexpr std::string_view kKvQuantPrefix = "--kv-quant=";
    if (arg.starts_with(kKvQuantPrefix)) {
      cli_kv_quant = parse_kv_quant_mode(arg.substr(kKvQuantPrefix.size()));
      cli_kv_set = true;
      continue;
    }
    constexpr std::string_view kKvPrefix = "--kv-mode=";
    if (arg.starts_with(kKvPrefix)) {
      cli_kv_quant = parse_kv_quant_mode(arg.substr(kKvPrefix.size()));
      cli_kv_set = true;
      continue;
    }
    if (arg == "--elastic-global-kv") {
      elastic_global_kv = true;
      continue;
    }
    if (arg == "--no-elastic-global-kv") {
      elastic_global_kv = false;
      continue;
    }
    if (arg == "--kv-pool-tokens") {
      if (i + 1 >= argc) throw std::invalid_argument("missing value for --kv-pool-tokens");
      cli_kv_pool_tokens =
          static_cast<uint32_t>(parse_bounded_int(argv[++i], 64, 8388608, "kv_pool_tokens"));
      cli_kv_pool_set = true;
      continue;
    }
    constexpr std::string_view kKvPoolPrefix = "--kv-pool-tokens=";
    if (arg.starts_with(kKvPoolPrefix)) {
      const std::string val(arg.substr(kKvPoolPrefix.size()));
      cli_kv_pool_tokens =
          static_cast<uint32_t>(parse_bounded_int(val.c_str(), 64, 8388608, "kv_pool_tokens"));
      cli_kv_pool_set = true;
      continue;
    }
    pos.push_back(argv[i]);
  }

  const int pargc = static_cast<int>(pos.size());
  const bool managed = pargc == 8 && std::string_view(pos[1]) == "--tool-managed-cache";
  const bool signed_cache =
      managed || ((pargc == 6 || pargc == 7) && std::string_view(pos[1]) == "--tool-signed-cache");
  const bool multi = pargc == 6 && std::string_view(pos[1]) == "--tool-multi";
  const bool dual_cache = pargc == 6 && std::string_view(pos[1]) == "--tool-cache-two";
  const bool cache =
      signed_cache || dual_cache || (pargc == 6 && std::string_view(pos[1]) == "--tool-cache");
  const bool witness = pargc >= 4 && pargc <= 6 && std::string_view(pos[1]) == "--tool-witness";
  require(managed || signed_cache || multi || cache || witness,
          "unsupported annul_vellum_executor CLI mode (run with --help)");

  ExecutorConfig& cfg = out.cfg;
  cfg.managed = managed;
  cfg.signed_cache = signed_cache;
  cfg.enable_cache = cache;
  cfg.allow_cold_in_cache = signed_cache;
  cfg.capacity = parse_bounded_int(pos[3], 64, 1048576, "context");
  cfg.prefill_width = pargc >= 5 ? parse_bounded_int(pos[4], 128, 16384, "chunk") : 8192;
  cfg.lanes = signed_cache && pargc >= 7
                  ? static_cast<uint32_t>(
                        parse_bounded_int(pos[6], 1, static_cast<int>(kMaxManagedLanes), "lanes"))
                  : ((multi || dual_cache) ? 2u : 1u);
  cfg.draw_limit =
      managed ? parse_bounded_int(pos[7], 1, kMaxManagedDrawLimit, "draw_limit") : kDefaultDrawLimit;

  out.model_path = pos[2];
  out.draft_arg = (pargc >= 6) ? pos[5] : "off";
  cfg.enable_dspark = (out.draft_arg != "off" && !out.draft_arg.empty());
  cfg.sampled_proposals = env_is_on("ANNUL_WIDE_DSPARK_SAMPLED");
  cfg.ready_prefix = env_is_on("ANNUL_WIDE_HEARTH_READY_PREFIX");
  cfg.mixed_gpu_frame = env_is_on("ANNUL_WIDE_MIXA_MIXED_GPU_FRAME");
  cfg.join_settle = managed && env_is_on("ANNUL_WIDE_SETTLE_AND_NEXT");
  cfg.allow_mixed_draft = managed && cfg.sampled_proposals && env_is_on("ANNUL_WIDE_DSPARK_MIXED");
  if (const char* lim = std::getenv("ANNUL_WIDE_DRAFT_LIMIT"); lim && *lim) {
    cfg.proposal_limit = parse_bounded_int(lim, 1, static_cast<int>(kMaxProposals), "draft_limit");
  }
  if (const char* mlim = std::getenv("ANNUL_WIDE_MULTI_DRAFT_LIMIT"); mlim && *mlim) {
    cfg.multi_proposal_schedule = parse_multi_draft_schedule(mlim);
  }
  if (const char* sl = std::getenv("ANNUL_WIDE_MIXED_SLICE_ROWS"); sl && *sl) {
    cfg.mixed_slice_rows =
        static_cast<uint32_t>(parse_bounded_int(sl, 128, 8192, "mixed_slice_rows"));
  }
  if (const char* mp = std::getenv("ANNUL_WIDE_MAPPED_ROWS"); mp && *mp) {
    cfg.mapped_rows_path = mp;
  }
  if (cli_kv_set) {
    cfg.global_kv_quant = cli_kv_quant;
  } else if (const char* kq = std::getenv("ANNUL_KV_QUANT"); kq && *kq) {
    cfg.global_kv_quant = parse_kv_quant_mode(kq);
  } else if (const char* km = std::getenv("ANNUL_VELLUM_KV_MODE"); km && *km) {
    cfg.global_kv_quant = parse_kv_quant_mode(km);
  }
  cfg.elastic_global_kv = elastic_global_kv;
  if (cli_kv_pool_set) {
    cfg.kv_pool_tokens = cli_kv_pool_tokens;
  } else if (const char* kp = std::getenv("ANNUL_VELLUM_KV_POOL_TOKENS"); kp && *kp) {
    cfg.kv_pool_tokens =
        static_cast<uint32_t>(parse_bounded_int(kp, 64, 8388608, "kv_pool_tokens"));
  }
  return out;
}

}  // namespace kps::serve::vellum_exec

#ifndef ANNUL_VELLUM_EXECUTOR_NO_MAIN
int main(int argc, char** argv) try {
  if (kps::keel::said_version(argc, argv, "annul_vellum_executor")) return 0;
  using namespace kps::serve::vellum_exec;

  const auto parsed = parse_executor_cli(argc, argv);
  if (parsed.show_help) {
    std::cerr << "usage: annul_vellum_executor --tool-managed-cache MODEL.gguf CONTEXT CHUNK "
                 "DRAFT.gguf|off LANES DRAW_LIMIT [--kv-quant fp16|tq8|tq4] "
                 "[--kv-pool-tokens TOKENS]\n"
              << "       annul_vellum_executor --tool-signed-cache MODEL.gguf CONTEXT CHUNK "
                 "DRAFT.gguf|off [LANES] [--kv-quant fp16|tq8|tq4] "
                 "[--kv-pool-tokens TOKENS]\n"
              << "       annul_vellum_executor --tool-witness MODEL.gguf CONTEXT [CHUNK "
                 "[DRAFT.gguf|off]] [--kv-quant fp16|tq8|tq4] "
                 "[--kv-pool-tokens TOKENS]\n";
    return 0;
  }

  ExecutorConfig cfg = parsed.cfg;
  const std::string& model_path = parsed.model_path;
  const std::string& draft_arg = parsed.draft_arg;

  auto tape_out = dup_binary_stdout();

#if ANNUL_VELLUM_HAS_HIP_ENGINE
  static std::atomic<bool> g_hip_engine_live{false};
  struct SingleEngineGuard {
    SingleEngineGuard() {
      require(!g_hip_engine_live.exchange(true, std::memory_order_acq_rel),
              "only one VellumHipEngine instance may exist per executor process");
    }
    ~SingleEngineGuard() { g_hip_engine_live.store(false, std::memory_order_release); }
  } engine_guard;

  kps::keel::VellumHipEngine engine;
  kps::keel::VellumHipInitOptions init_opts{};
  init_opts.max_slots = static_cast<int32_t>(cfg.lanes);
  init_opts.max_ctx_per_slot = cfg.capacity;
  init_opts.kv_pool_tokens = cfg.kv_pool_tokens;
  init_opts.elastic_global_kv = cfg.elastic_global_kv;
  init_opts.global_kv_quant = cfg.global_kv_quant;
  init_opts.enable_dspark = cfg.enable_dspark;
#if defined(ANNUL_HAS_CATALYST_AQL)
  if (cfg.prefill_width >= 4096 && cfg.lanes <= 4) {
    init_opts.swa_ring_tokens = 3072;
    init_opts.ink_prefill_rows =
        std::min<int32_t>(cfg.prefill_width, kps::keel::kVellumMaxPurePrefillRows);
  }
#endif
  std::string err;
  require(engine.init(init_opts, err), "VellumHipEngine init failed: " + err);
  require(engine.load_model(model_path, err), "VellumHipEngine load_model failed: " + err);
  if (cfg.enable_dspark) {
    require(engine.load_dspark(draft_arg, err), "VellumHipEngine load_dspark failed: " + err);
  }
  int rc = 0;
  {
    VellumExecutorSession session(engine, std::move(cfg));
    rc = session.run(stdin, tape_out.get());
  }
  (void)engine.shutdown();
  return rc;
#else
  (void)model_path;
  (void)tape_out;
  throw std::runtime_error(
      "annul_vellum_executor built without concrete VellumHipEngine header; "
      "provide kps/keel/vellum_hip_engine.hpp to run standalone");
#endif
} catch (const std::exception& e) {
  std::cerr << "ANNUL_VELLUM_EXECUTOR_FAIL " << e.what() << '\n';
  return 1;
}
#endif
