// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Kept walks on disk: a conversation's page, written after its answer is sent and read back
// when its caller returns, so a long walk is loaded from the SSD instead of read again.
//
// One file per conversation state. The file grows by a turn at a time: the attention memory
// region is appended to (a clone of the previous file, never a rewrite of its bytes) and only
// the tail - the recurrent state, positions and tokens - is replaced. A file is written to a
// temporary name in the same folder, flushed, and renamed into place; a hash over the whole
// file is checked before a single byte is believed. A page comes back only when the owner,
// the tokens up to the kept length, the model file and the engine build and KV settings all
// match. Nothing is written while less than 20 GiB of the disk are free.
#pragma once

#include "kps/keel/gemma4_preproc.hpp"
#include "kps/keel/nemochonk_aql_engine.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <ctime>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#if defined(__APPLE__)
#include <sys/clonefile.h>
#endif
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace kps::serve {

namespace kept_walks_detail {

inline constexpr char kMagic[4] = {'N', 'C', 'W', 'K'};
inline constexpr uint32_t kVersion = 1;
inline constexpr size_t kFooterBytes = 128;
inline constexpr uint64_t kMinFreeBytes = 20ull << 30;
inline constexpr size_t kCopyBlockBytes = 1u << 20;

inline void put_u32(std::vector<uint8_t>& dst, uint32_t v) {
  for (int i = 0; i < 4; ++i) dst.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
inline void put_u64(std::vector<uint8_t>& dst, uint64_t v) {
  for (int i = 0; i < 8; ++i) dst.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
inline void put_i32(std::vector<uint8_t>& dst, int32_t v) {
  put_u32(dst, static_cast<uint32_t>(v));
}
inline void put_f32(std::vector<uint8_t>& dst, float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  put_u32(dst, bits);
}
inline void put_bytes(std::vector<uint8_t>& dst, const uint8_t* p, size_t n) {
  dst.insert(dst.end(), p, p + n);
}

struct Reader {
  const uint8_t* p;
  size_t left;
  bool ok = true;
  explicit Reader(std::span<const uint8_t> bytes) : p(bytes.data()), left(bytes.size()) {}
  uint32_t u32() {
    if (left < 4) { ok = false; return 0; }
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[i]) << (8 * i);
    p += 4; left -= 4;
    return v;
  }
  uint64_t u64() {
    if (left < 8) { ok = false; return 0; }
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    p += 8; left -= 8;
    return v;
  }
  int32_t i32() { return static_cast<int32_t>(u32()); }
  float f32() {
    const uint32_t bits = u32();
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
  }
  std::vector<uint8_t> bytes(size_t n) {
    if (left < n) { ok = false; return {}; }
    std::vector<uint8_t> out(p, p + n);
    p += n; left -= n;
    return out;
  }
  std::vector<int32_t> i32s(size_t n) {
    std::vector<int32_t> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) out.push_back(i32());
    return out;
  }
  std::vector<float> f32s(size_t n) {
    std::vector<float> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) out.push_back(f32());
    return out;
  }
};

struct Footer {
  uint64_t tail_offset = 0;
  uint64_t tail_len = 0;
  std::array<uint8_t, 32> file_sha256{};
  std::array<uint8_t, 32> model_sha256{};
  std::array<uint8_t, 32> settings_sha256{};
  uint64_t kept_len = 0;
};

inline std::vector<uint8_t> footer_bytes(const Footer& f) {
  std::vector<uint8_t> out;
  out.insert(out.end(), kMagic, kMagic + 4);
  put_u32(out, kVersion);
  put_u64(out, f.tail_offset);
  put_u64(out, f.tail_len);
  put_bytes(out, f.file_sha256.data(), f.file_sha256.size());
  put_bytes(out, f.model_sha256.data(), f.model_sha256.size());
  put_bytes(out, f.settings_sha256.data(), f.settings_sha256.size());
  put_u64(out, f.kept_len);
  return out;
}

inline bool parse_footer(std::span<const uint8_t> bytes, Footer& out) {
  if (bytes.size() != kFooterBytes || std::memcmp(bytes.data(), kMagic, 4) != 0) return false;
  Reader r(bytes.subspan(4));
  if (r.u32() != kVersion) return false;
  out.tail_offset = r.u64();
  out.tail_len = r.u64();
  const auto sha = [&]() {
    std::array<uint8_t, 32> a{};
    const auto v = r.bytes(32);
    if (v.size() != 32) return a;
    std::memcpy(a.data(), v.data(), 32);
    return a;
  };
  out.file_sha256 = sha();
  out.model_sha256 = sha();
  out.settings_sha256 = sha();
  out.kept_len = r.u64();
  return r.ok;
}

struct Tail {
  int32_t chunk_tokens = 0;
  uint64_t chunk_total_bytes = 0;
  uint64_t kv_len = 0;
  int32_t cur_pos = 0;
  int32_t mtp_pos = 0;
  int32_t mtp_feed_from = 0;
  int32_t mtp_rows_start = 0;
  int32_t mtp_rows_end = 0;
  std::vector<float> trunk_last_h;
  std::vector<float> mtp_last_h;
  std::vector<uint8_t> gdp_ssm;
  std::vector<uint8_t> gdp_conv;
  std::vector<float> logits;
  int32_t first_tok = 0;
  std::string owner;
  std::vector<int32_t> tokens;
  int64_t write_epoch = 0;  // when the call that left this page ended
  int32_t ttl_s = 0;        // how long it may stay idle from then; 0: no end of life
};

inline std::vector<uint8_t> tail_bytes(const Tail& t) {
  std::vector<uint8_t> out;
  put_i32(out, t.chunk_tokens);
  put_u64(out, t.chunk_total_bytes);
  put_u64(out, t.kv_len);
  put_i32(out, t.cur_pos);
  put_i32(out, t.mtp_pos);
  put_i32(out, t.mtp_feed_from);
  put_i32(out, t.mtp_rows_start);
  put_i32(out, t.mtp_rows_end);
  put_u32(out, static_cast<uint32_t>(t.trunk_last_h.size()));
  for (const float v : t.trunk_last_h) put_f32(out, v);
  put_u32(out, static_cast<uint32_t>(t.mtp_last_h.size()));
  for (const float v : t.mtp_last_h) put_f32(out, v);
  put_u64(out, t.gdp_ssm.size());
  put_bytes(out, t.gdp_ssm.data(), t.gdp_ssm.size());
  put_u64(out, t.gdp_conv.size());
  put_bytes(out, t.gdp_conv.data(), t.gdp_conv.size());
  put_u64(out, t.logits.size());
  for (const float v : t.logits) put_f32(out, v);
  put_i32(out, t.first_tok);
  put_u32(out, static_cast<uint32_t>(t.owner.size()));
  put_bytes(out, reinterpret_cast<const uint8_t*>(t.owner.data()), t.owner.size());
  put_u64(out, t.tokens.size());
  for (const int32_t v : t.tokens) put_i32(out, v);
  put_u64(out, static_cast<uint64_t>(t.write_epoch));
  put_i32(out, t.ttl_s);
  return out;
}

inline bool parse_tail(std::span<const uint8_t> bytes, Tail& out) {
  Reader r(bytes);
  out.chunk_tokens = r.i32();
  out.chunk_total_bytes = r.u64();
  out.kv_len = r.u64();
  out.cur_pos = r.i32();
  out.mtp_pos = r.i32();
  out.mtp_feed_from = r.i32();
  out.mtp_rows_start = r.i32();
  out.mtp_rows_end = r.i32();
  out.trunk_last_h = r.f32s(r.u32());
  out.mtp_last_h = r.f32s(r.u32());
  out.gdp_ssm = r.bytes(static_cast<size_t>(r.u64()));
  out.gdp_conv = r.bytes(static_cast<size_t>(r.u64()));
  out.logits = r.f32s(static_cast<size_t>(r.u64()));
  out.first_tok = r.i32();
  const auto owner = r.bytes(r.u32());
  out.owner.assign(reinterpret_cast<const char*>(owner.data()), owner.size());
  out.tokens = r.i32s(static_cast<size_t>(r.u64()));
  out.write_epoch = static_cast<int64_t>(r.u64());
  out.ttl_s = r.i32();
  return r.ok;
}

inline bool read_exact(int fd, uint8_t* dst, size_t n) {
  size_t got = 0;
  while (got < n) {
    const ssize_t r = ::read(fd, dst + got, n - got);
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    got += static_cast<size_t>(r);
  }
  return true;
}

inline bool write_exact(int fd, const uint8_t* src, size_t n) {
  size_t done = 0;
  while (done < n) {
    const ssize_t w = ::write(fd, src + done, n - done);
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (w == 0) return false;
    done += static_cast<size_t>(w);
  }
  return true;
}

inline bool read_footer_at(const std::filesystem::path& path, Footer& out) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kFooterBytes)) {
    ::close(fd);
    return false;
  }
  std::array<uint8_t, kFooterBytes> raw{};
  const bool ok = ::lseek(fd, st.st_size - static_cast<off_t>(kFooterBytes), SEEK_SET) >= 0 &&
                  read_exact(fd, raw.data(), kFooterBytes);
  ::close(fd);
  return ok && parse_footer(raw, out);
}

inline bool read_tail_at(const std::filesystem::path& path, const Footer& f, Tail& out) {
  if (f.tail_len == 0 || f.tail_offset > std::numeric_limits<uint64_t>::max() - f.tail_len -
                            kFooterBytes) {
    return false;
  }
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  struct stat st {};
  if (::fstat(fd, &st) != 0 || f.tail_offset + f.tail_len + kFooterBytes !=
                                  static_cast<uint64_t>(st.st_size)) {
    ::close(fd);
    return false;
  }
  std::vector<uint8_t> raw(static_cast<size_t>(f.tail_len));
  const bool ok = ::lseek(fd, static_cast<off_t>(f.tail_offset), SEEK_SET) >= 0 &&
                  read_exact(fd, raw.data(), raw.size());
  ::close(fd);
  return ok && parse_tail(raw, out);
}

// The whole file, hashed from the first byte to the footer. A short, changed or half-written
// file never matches its own hash.
inline bool verify_file(const std::filesystem::path& path, const Footer& f) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kFooterBytes)) {
    ::close(fd);
    return false;
  }
  const uint64_t body = static_cast<uint64_t>(st.st_size) - kFooterBytes;
  kps::keel::gemma4::Sha256Hasher h;
  std::vector<uint8_t> buf(kCopyBlockBytes);
  uint64_t left = body;
  while (left > 0) {
    const size_t want = static_cast<size_t>(std::min<uint64_t>(left, buf.size()));
    if (!read_exact(fd, buf.data(), want)) {
      ::close(fd);
      return false;
    }
    h.update(buf.data(), want);
    left -= want;
  }
  ::close(fd);
  return h.finalize() == f.file_sha256;
}

inline bool clone_or_copy(const std::filesystem::path& src, const std::filesystem::path& dst,
                          std::string& err) {
#if defined(__APPLE__)
  if (::clonefile(src.c_str(), dst.c_str(), 0) == 0) return true;
  if (errno != EOPNOTSUPP && errno != ENOTSUP) {
    err = "kept walks: clonefile failed: " + std::string(std::strerror(errno));
    return false;
  }
  // Fall through to a plain copy on filesystems without copy-on-write clones.
#endif
  const int in = ::open(src.c_str(), O_RDONLY);
  if (in < 0) {
    err = "kept walks: cannot open previous walk: " + std::string(std::strerror(errno));
    return false;
  }
  const int out = ::open(dst.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
  if (out < 0) {
    ::close(in);
    err = "kept walks: cannot create temporary walk: " + std::string(std::strerror(errno));
    return false;
  }
  bool ok = true;
  std::vector<uint8_t> buf(kCopyBlockBytes);
  for (;;) {
    const ssize_t r = ::read(in, buf.data(), buf.size());
    if (r < 0) {
      if (errno == EINTR) continue;
      ok = false;
      break;
    }
    if (r == 0) break;
    if (!write_exact(out, buf.data(), static_cast<size_t>(r))) {
      ok = false;
      break;
    }
  }
  ::close(in);
  if (ok && ::fsync(out) != 0) ok = false;
  ::close(out);
  if (!ok) {
    ::unlink(dst.c_str());
    err = "kept walks: copying the previous walk failed";
    return false;
  }
  return true;
}

inline bool free_bytes(const std::filesystem::path& dir, uint64_t& out) {
  struct statvfs s {};
  if (::statvfs(dir.c_str(), &s) != 0) return false;
  out = static_cast<uint64_t>(s.f_bfree) * static_cast<uint64_t>(s.f_bsize);
  return true;
}

inline bool ensure_dir(const std::filesystem::path& dir, std::string& err) {
  if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) {
    err = "kept walks: cannot create folder: " + std::string(std::strerror(errno));
    return false;
  }
  if (::chmod(dir.c_str(), 0700) != 0) {
    err = "kept walks: cannot set folder mode: " + std::string(std::strerror(errno));
    return false;
  }
  return true;
}

inline std::string file_name_for(std::string_view owner, std::span<const int32_t> tokens) {
  kps::keel::gemma4::Sha256Hasher h;
  h.update(reinterpret_cast<const uint8_t*>(owner.data()), owner.size());
  std::array<uint8_t, 4> word{};
  for (const int32_t t : tokens) {
    const uint32_t v = static_cast<uint32_t>(t);
    for (int i = 0; i < 4; ++i) word[static_cast<size_t>(i)] = static_cast<uint8_t>(v >> (8 * i));
    h.update(word.data(), word.size());
  }
  return kps::keel::gemma4::sha256_to_hex(h.finalize()) + ".ncwk";
}

}  // namespace kept_walks_detail

// Who a page belongs to and what it was written under.
struct KeptWalkIdentity {
  std::array<uint8_t, 32> model_sha256{};
  std::string settings;  // engine build and KV settings, one canonical string
  std::string owner;     // the caller's identity (the request's `user` field)
};

struct KeptWalkConfig {
  std::string dir;         // empty: kept walks are off
  uint64_t budget_gib{0};  // 0: no size limit
  int64_t ttl_s{0};        // 0: no age limit
  uint64_t min_free_bytes{kept_walks_detail::kMinFreeBytes};  // write nothing below this much free space
};

// A page read back from disk, ready to be put into a slot.
struct KeptWalkLoaded {
  kps::keel::NemoChonkAqlEngine::SlotPage page;
  std::vector<int32_t> tokens;
  std::vector<float> logits;
  int32_t first_tok{0};
};

class KeptWalkStore {
 public:
  KeptWalkStore() = default;
  explicit KeptWalkStore(KeptWalkConfig cfg) : cfg_(std::move(cfg)) {}

  [[nodiscard]] bool enabled() const noexcept { return !cfg_.dir.empty(); }
  [[nodiscard]] const KeptWalkConfig& config() const noexcept { return cfg_; }

  // Content hash of a model file, or of every file in a folder, sorted by relative path.
  static bool model_identity(const std::string& path, std::array<uint8_t, 32>& out,
                             std::string& err) {
    std::error_code ec;
    const std::filesystem::path p(path);
    if (!std::filesystem::exists(p, ec)) {
      err = "kept walks: model file not found for identity: " + path;
      return false;
    }
    kps::keel::gemma4::Sha256Hasher h;
    const auto hash_file = [&](const std::filesystem::path& f) -> bool {
      const int fd = ::open(f.c_str(), O_RDONLY);
      if (fd < 0) {
        err = "kept walks: cannot read model file for identity: " + f.string();
        return false;
      }
      std::vector<uint8_t> buf(1u << 20);
      for (;;) {
        const ssize_t r = ::read(fd, buf.data(), buf.size());
        if (r < 0) {
          if (errno == EINTR) continue;
          ::close(fd);
          err = "kept walks: reading model file for identity failed";
          return false;
        }
        if (r == 0) break;
        h.update(buf.data(), static_cast<size_t>(r));
      }
      ::close(fd);
      return true;
    };
    if (std::filesystem::is_directory(p, ec)) {
      std::vector<std::filesystem::path> files;
      for (const auto& entry : std::filesystem::recursive_directory_iterator(p, ec)) {
        if (!ec && entry.is_regular_file(ec)) files.push_back(entry.path());
      }
      std::sort(files.begin(), files.end());
      for (const auto& f : files) {
        const std::string rel = std::filesystem::relative(f, p, ec).string();
        h.update(reinterpret_cast<const uint8_t*>(rel.data()), rel.size());
        if (!hash_file(f)) return false;
      }
    } else if (!hash_file(p)) {
      return false;
    }
    out = h.finalize();
    return true;
  }

  // Write a finished turn's page. `keep == false` never touches the disk. A page whose tokens
  // extend a previous file appends its new attention memory to a clone of that file and replaces
  // only its tail; anything else is written fresh.
  bool save(const KeptWalkIdentity& identity, const kps::keel::NemoChonkAqlEngine::SlotPage& page,
            const std::vector<int32_t>& tokens, const std::vector<float>& logits, int32_t first_tok,
            int32_t call_ttl_s, bool keep, std::string& err) {
    if (!enabled() || !keep) return false;
    if (tokens.empty() || page.cur_pos != static_cast<int32_t>(tokens.size())) {
      err = "kept walks: page does not match its tokens";
      return false;
    }
    if (!kept_walks_detail::ensure_dir(cfg_.dir, err)) return false;
    uint64_t free = 0;
    if (!kept_walks_detail::free_bytes(cfg_.dir, free) || free < cfg_.min_free_bytes) {
      err = "kept walks: less than 20 GiB free; nothing written";
      return false;
    }
    kept_walks_detail::Tail tail;
    // The page's own end of life: what the call gave it, never more than the serve allows.
    tail.write_epoch = static_cast<int64_t>(std::time(nullptr));
    tail.ttl_s = (call_ttl_s > 0 && (cfg_.ttl_s <= 0 || call_ttl_s < cfg_.ttl_s)) ? call_ttl_s
                                                                                  : static_cast<int32_t>(cfg_.ttl_s);
    tail.chunk_tokens = page.chunk_tokens;
    tail.chunk_total_bytes = static_cast<uint64_t>(page.chunk_total_bytes);
    tail.kv_len = page.kv_bytes.size();
    tail.cur_pos = page.cur_pos;
    tail.mtp_pos = page.mtp_pos;
    tail.mtp_feed_from = page.mtp_feed_from;
    tail.mtp_rows_start = page.mtp_rows.start;
    tail.mtp_rows_end = page.mtp_rows.end;
    tail.trunk_last_h = page.trunk_last_h;
    tail.mtp_last_h = page.mtp_last_h;
    tail.gdp_ssm = page.gdp_ssm;
    tail.gdp_conv = page.gdp_conv;
    tail.logits = logits;
    tail.first_tok = first_tok;
    tail.owner = identity.owner;
    tail.tokens = tokens;
    const std::vector<uint8_t> tail_raw = kept_walks_detail::tail_bytes(tail);
    const std::filesystem::path dest =
        std::filesystem::path(cfg_.dir) / kept_walks_detail::file_name_for(identity.owner, tokens);
    const std::filesystem::path tmp = dest.string() + ".tmp";
    ::unlink(tmp.c_str());

    // The previous state of this conversation, if its file still verifies.
    std::filesystem::path previous;
    uint64_t previous_kv_len = 0;
    uint64_t previous_tail_offset = 0;
    {
      std::vector<std::pair<std::filesystem::path, uint64_t>> candidates;
      for (const auto& entry : list_walks()) {
        kept_walks_detail::Footer f;
        if (!kept_walks_detail::read_footer_at(entry, f)) continue;
        if (f.kept_len == 0 || f.kept_len >= tokens.size() || f.model_sha256 != identity.model_sha256 ||
            f.settings_sha256 != settings_sha256(identity.settings)) {
          continue;
        }
        kept_walks_detail::Tail old;
        if (!kept_walks_detail::read_tail_at(entry, f, old)) continue;
        if (old.owner != identity.owner || old.cur_pos != static_cast<int32_t>(old.tokens.size()) ||
            !std::equal(old.tokens.begin(), old.tokens.end(), tokens.begin())) {
          continue;
        }
        if (!kept_walks_detail::verify_file(entry, f)) continue;
        candidates.emplace_back(entry, f.kept_len);
      }
      std::sort(candidates.begin(), candidates.end(),
                [](const auto& a, const auto& b) { return a.second > b.second; });
      for (const auto& c : candidates) {
        kept_walks_detail::Footer f;
        kept_walks_detail::Tail old;
        if (kept_walks_detail::read_footer_at(c.first, f) &&
            kept_walks_detail::read_tail_at(c.first, f, old)) {
          previous = c.first;
          previous_kv_len = old.kv_len;
          previous_tail_offset = f.tail_offset;
          break;
        }
      }
    }
    const bool append = !previous.empty() && previous_kv_len <= page.kv_bytes.size();
    if (append) {
      if (!kept_walks_detail::clone_or_copy(previous, tmp, err)) return false;
      const int fd = ::open(tmp.c_str(), O_RDWR);
      if (fd < 0) {
        ::unlink(tmp.c_str());
        err = "kept walks: cannot reopen temporary walk";
        return false;
      }
      const bool ok = ::fchmod(fd, 0600) == 0 &&
                      ::lseek(fd, static_cast<off_t>(previous_tail_offset), SEEK_SET) >= 0 &&
                      kept_walks_detail::write_exact(fd, page.kv_bytes.data() + previous_kv_len,
                                                      page.kv_bytes.size() - previous_kv_len) &&
                      kept_walks_detail::write_exact(fd, tail_raw.data(), tail_raw.size()) &&
                      ::ftruncate(fd, static_cast<off_t>(page.kv_bytes.size() + tail_raw.size() +
                                                           kept_walks_detail::kFooterBytes)) == 0 &&
                      ::fsync(fd) == 0;
      ::close(fd);
      if (!ok) {
        ::unlink(tmp.c_str());
        err = "kept walks: appending the new turn failed";
        return false;
      }
    } else {
      const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
      if (fd < 0) {
        err = "kept walks: cannot create temporary walk: " + std::string(std::strerror(errno));
        return false;
      }
      const bool ok = ::fchmod(fd, 0600) == 0 &&
                      kept_walks_detail::write_exact(fd, page.kv_bytes.data(), page.kv_bytes.size()) &&
                      kept_walks_detail::write_exact(fd, tail_raw.data(), tail_raw.size()) &&
                      ::fsync(fd) == 0;
      ::close(fd);
      if (!ok) {
        ::unlink(tmp.c_str());
        err = "kept walks: writing the walk failed";
        return false;
      }
    }

    kept_walks_detail::Footer footer;
    footer.tail_offset = page.kv_bytes.size();
    footer.tail_len = tail_raw.size();
    footer.model_sha256 = identity.model_sha256;
    footer.settings_sha256 = settings_sha256(identity.settings);
    footer.kept_len = tokens.size();
    {
      // The hash covers everything before the footer, in the file as it now stands.
      const int fd = ::open(tmp.c_str(), O_RDWR);
      if (fd < 0) {
        ::unlink(tmp.c_str());
        err = "kept walks: cannot reopen temporary walk";
        return false;
      }
      kps::keel::gemma4::Sha256Hasher h;
      std::vector<uint8_t> buf(1u << 20);
      const uint64_t body = page.kv_bytes.size() + tail_raw.size();
      uint64_t left = body;
      ::lseek(fd, 0, SEEK_SET);
      while (left > 0) {
        const size_t want = static_cast<size_t>(std::min<uint64_t>(left, buf.size()));
        if (!kept_walks_detail::read_exact(fd, buf.data(), want)) {
          ::close(fd);
          ::unlink(tmp.c_str());
          err = "kept walks: hashing the temporary walk failed";
          return false;
        }
        h.update(buf.data(), want);
        left -= want;
      }
      footer.file_sha256 = h.finalize();
      const std::vector<uint8_t> fb = kept_walks_detail::footer_bytes(footer);
      const bool ok = ::lseek(fd, static_cast<off_t>(body), SEEK_SET) >= 0 &&
                      kept_walks_detail::write_exact(fd, fb.data(), fb.size()) && ::fsync(fd) == 0;
      ::close(fd);
      if (!ok) {
        ::unlink(tmp.c_str());
        err = "kept walks: writing the walk footer failed";
        return false;
      }
    }
    if (::rename(tmp.c_str(), dest.c_str()) != 0) {
      ::unlink(tmp.c_str());
      err = "kept walks: renaming the walk into place failed";
      return false;
    }
    if (!previous.empty() && previous != dest) ::unlink(previous.c_str());
    enforce();
    return true;
  }

  // The longest page whose kept tokens lead the prompt, with every check passed. A page that
  // fails any check is as if it did not exist.
  bool find(const KeptWalkIdentity& identity, std::span<const int32_t> prompt, int32_t call_ttl_s,
            KeptWalkLoaded& out, std::string& err) {
    if (!enabled()) return false;
    enforce();
    struct Candidate {
      std::filesystem::path path;
      kept_walks_detail::Footer footer;
      kept_walks_detail::Tail tail;
    };
    std::vector<Candidate> candidates;
    for (const auto& entry : list_walks()) {
      kept_walks_detail::Footer f;
      if (!kept_walks_detail::read_footer_at(entry, f)) continue;
      if (f.kept_len == 0 || f.kept_len > prompt.size() || f.model_sha256 != identity.model_sha256 ||
          f.settings_sha256 != settings_sha256(identity.settings)) {
        continue;
      }
      kept_walks_detail::Tail tail;
      if (!kept_walks_detail::read_tail_at(entry, f, tail)) continue;
      if (tail.owner != identity.owner || tail.cur_pos != static_cast<int32_t>(tail.tokens.size()) ||
          tail.tokens.size() != f.kept_len ||
          !std::equal(tail.tokens.begin(), tail.tokens.end(), prompt.begin())) {
        continue;
      }
      const int64_t now = static_cast<int64_t>(std::time(nullptr));
      if (tail.ttl_s > 0 && now >= tail.write_epoch + tail.ttl_s) {
        ::unlink(entry.c_str());  // its own end of life has passed
        continue;
      }
      // The page is taken over in place only by a call that leaves it at least the time it still has.
      const int32_t given = (call_ttl_s > 0 && (cfg_.ttl_s <= 0 || call_ttl_s < cfg_.ttl_s))
                                ? call_ttl_s
                                : static_cast<int32_t>(cfg_.ttl_s);
      if (tail.ttl_s > 0 && given > 0 && given < tail.write_epoch + tail.ttl_s - now) continue;
      candidates.push_back(Candidate{entry, f, std::move(tail)});
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) { return a.footer.kept_len > b.footer.kept_len; });
    for (const auto& c : candidates) {
      if (!kept_walks_detail::verify_file(c.path, c.footer)) continue;
      const int fd = ::open(c.path.c_str(), O_RDONLY);
      if (fd < 0) continue;
      std::vector<uint8_t> kv(c.tail.kv_len);
      const bool ok = ::lseek(fd, 0, SEEK_SET) >= 0 &&
                      (c.tail.kv_len == 0 || kept_walks_detail::read_exact(fd, kv.data(), kv.size()));
      ::close(fd);
      if (!ok) continue;
      KeptWalkLoaded loaded;
      loaded.page.cur_pos = c.tail.cur_pos;
      loaded.page.mtp_pos = c.tail.mtp_pos;
      loaded.page.mtp_feed_from = c.tail.mtp_feed_from;
      loaded.page.mtp_rows = kps::keel::MtpLookback{c.tail.mtp_rows_start, c.tail.mtp_rows_end};
      loaded.page.trunk_last_h = c.tail.trunk_last_h;
      loaded.page.mtp_last_h = c.tail.mtp_last_h;
      loaded.page.gdp_ssm = c.tail.gdp_ssm;
      loaded.page.gdp_conv = c.tail.gdp_conv;
      loaded.page.kv_bytes = std::move(kv);
      loaded.page.chunk_tokens = c.tail.chunk_tokens;
      loaded.page.chunk_total_bytes = static_cast<size_t>(c.tail.chunk_total_bytes);
      loaded.tokens = c.tail.tokens;
      loaded.logits = c.tail.logits;
      loaded.first_tok = c.tail.first_tok;
      out = std::move(loaded);
      return true;
    }
    err = "kept walks: no page for this prompt";
    return false;
  }

  // What runs out first is deleted first: past the age limit, then the oldest while over budget.
  void enforce() {
    if (!enabled()) return;
    struct Entry {
      std::filesystem::path path;
      uint64_t size = 0;
      std::filesystem::file_time_type mtime;
    };
    std::vector<Entry> entries;
    for (const auto& entry : list_walks()) {
      std::error_code ec;
      const auto st = std::filesystem::status(entry, ec);
      if (ec || !std::filesystem::is_regular_file(st)) continue;
      Entry e;
      e.path = entry;
      e.size = std::filesystem::file_size(entry, ec);
      if (ec) continue;
      e.mtime = std::filesystem::last_write_time(entry, ec);
      if (ec) continue;
      entries.push_back(std::move(e));
    }
    const auto now = std::filesystem::file_time_type::clock::now();
    std::vector<Entry> kept;
    for (auto& e : entries) {
      if (cfg_.ttl_s > 0 &&
          std::chrono::duration_cast<std::chrono::seconds>(now - e.mtime).count() > cfg_.ttl_s) {
        ::unlink(e.path.c_str());
      } else {
        kept.push_back(std::move(e));
      }
    }
    if (cfg_.budget_gib > 0) {
      const uint64_t budget = cfg_.budget_gib << 30;
      std::sort(kept.begin(), kept.end(),
                [](const Entry& a, const Entry& b) { return a.mtime < b.mtime; });
      uint64_t total = 0;
      for (const auto& e : kept) total += e.size;
      size_t i = 0;
      while (i < kept.size() && total > budget) {
        total -= kept[i].size;
        ::unlink(kept[i].path.c_str());
        ++i;
      }
    }
  }

 private:
  KeptWalkConfig cfg_;

  static std::array<uint8_t, 32> settings_sha256(const std::string& settings) {
    return kps::keel::gemma4::sha256_bytes(
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(settings.data()), settings.size()));
  }

  std::vector<std::filesystem::path> list_walks() const {
    std::vector<std::filesystem::path> out;
    std::error_code ec;
    const std::filesystem::path dir(cfg_.dir);
    if (!std::filesystem::is_directory(dir, ec)) return out;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
      if (ec) break;
      const std::string name = entry.path().filename().string();
      if (name.size() > 5 && name.ends_with(".ncwk")) out.push_back(entry.path());
    }
    return out;
  }
};

}  // namespace kps::serve
