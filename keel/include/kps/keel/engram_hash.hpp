// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Deterministic `engram.v1`/`engram.v2` host-RAM multi-head bigram/trigram hashing matching
// `incubator/src/nano/engram.rs` byte-for-byte. Shared by `gemma4_engine.hpp` and
// `annul_muse_engram_extract.cpp` with zero backend dependencies.

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace kps::keel::gemma4 {

struct EngramTriple {
  uint32_t prev2 = 0u;
  uint32_t prev1 = 0u;
  uint32_t cur = 0u;
  int32_t abs_pos = 0;
  uint32_t c_prev2 = 0u;
  uint32_t c_prev1 = 0u;
  uint32_t c_cur = 0u;
  uint32_t c_seen = 0u;
};

static constexpr int32_t kEngramHeads = 4;
static constexpr int32_t kEngramHeadDim = 64;
static constexpr int32_t kEngramDim = kEngramHeads * kEngramHeadDim;  // 256
static constexpr int32_t kEngramBridgeSkip = -1;
static constexpr uint64_t kEngramSeeds[4] = {
    0x1111222233334444ULL, 0x5555666677778888ULL,
    0x9999AAAABBBBCCCCULL, 0xDDDDEEEEFFFF0001ULL};
static constexpr uint64_t kEngramM1 = 0x9E3779B97F4A7C15ULL;
static constexpr uint64_t kEngramM2 = 0xBF58476D1CE4E5B9ULL;
static constexpr uint64_t kEngramM3 = 0x517CC1B727220A95ULL;
static constexpr uint64_t kEngramMix = 0x94D049BB133111EBULL;

[[nodiscard]] inline size_t engram_hash2(uint32_t a, uint32_t b, uint64_t seed,
                                         size_t buckets) noexcept {
  const uint64_t x =
      ((uint64_t(a) * kEngramM1) ^ (uint64_t(b) * kEngramM2) ^ seed) * kEngramMix;
  return static_cast<size_t>(x >> 32) % buckets;
}

[[nodiscard]] inline size_t engram_hash3(uint32_t a, uint32_t b, uint32_t c, uint64_t seed,
                                         size_t buckets) noexcept {
  const uint64_t x =
      ((uint64_t(a) * kEngramM1) ^ (uint64_t(b) * kEngramM2) ^
       (uint64_t(c) * kEngramM3) ^ seed) * kEngramMix;
  return static_cast<size_t>(x >> 32) % buckets;
}

[[nodiscard]] inline uint32_t engram_canon_or_raw(
    const std::vector<int32_t>& canon, uint32_t tok) noexcept {
  const size_t idx = static_cast<size_t>(tok);
  if (idx < canon.size() && canon[idx] >= 0) {
    return static_cast<uint32_t>(canon[idx]);
  }
  return tok;
}

struct EngramCanonState {
  uint32_t c_prev2 = 0u;
  uint32_t c_prev1 = 0u;
  uint32_t c_cur = 0u;
  uint32_t c_seen = 0u;

  void advance(const std::vector<int32_t>& canon, uint32_t tok) noexcept {
    if (canon.empty()) return;
    const size_t idx = static_cast<size_t>(tok);
    const int32_t cid = (idx < canon.size()) ? canon[idx] : static_cast<int32_t>(tok);
    if (cid >= 0) {
      c_prev2 = c_prev1;
      c_prev1 = c_cur;
      c_cur = static_cast<uint32_t>(cid);
      if (c_seen != UINT32_MAX) ++c_seen;
    }
  }

  [[nodiscard]] EngramTriple to_triple(
      uint32_t prev2, uint32_t prev1, uint32_t cur, int32_t abs_pos) const noexcept {
    return {prev2, prev1, cur, abs_pos, c_prev2, c_prev1, c_cur, c_seen};
  }
};

inline void engram_bucket_ids(
    const EngramTriple& tr,
    const std::vector<int32_t>& canon,
    size_t buckets,
    uint32_t out[kEngramHeads]) noexcept {
  size_t b0, b1, b2, b3;
  if (!canon.empty()) {
    b0 = (tr.c_seen >= 2u) ? engram_hash2(tr.c_prev1, tr.c_cur, kEngramSeeds[0], buckets)
                           : engram_hash2(tr.prev1, tr.cur, kEngramSeeds[0], buckets);
    b1 = engram_hash2(tr.prev1, tr.cur, kEngramSeeds[1], buckets);
    b2 = engram_hash3(tr.c_prev2, tr.c_prev1, tr.c_cur, kEngramSeeds[2], buckets);
    b3 = engram_hash3(
        engram_canon_or_raw(canon, tr.prev2),
        engram_canon_or_raw(canon, tr.prev1),
        engram_canon_or_raw(canon, tr.cur),
        kEngramSeeds[3],
        buckets);
  } else {
    b0 = engram_hash2(tr.prev1, tr.cur, kEngramSeeds[0], buckets);
    b1 = engram_hash2(tr.prev1, tr.cur, kEngramSeeds[1], buckets);
    b2 = engram_hash3(tr.prev2, tr.prev1, tr.cur, kEngramSeeds[2], buckets);
    b3 = engram_hash3(tr.prev2, tr.prev1, tr.cur, kEngramSeeds[3], buckets);
  }
  out[0] = static_cast<uint32_t>(b0);
  out[1] = static_cast<uint32_t>(buckets + b1);
  out[2] = static_cast<uint32_t>(2u * buckets + b2);
  out[3] = static_cast<uint32_t>(3u * buckets + b3);
}

[[nodiscard]] inline std::vector<uint32_t> compute_engram_buckets(
    const std::vector<uint32_t>& ids,
    const std::vector<int32_t>& canon,
    size_t buckets) {
  std::vector<uint32_t> row_ids(ids.size() * static_cast<size_t>(kEngramHeads));
  EngramCanonState cst;
  for (size_t pos = 0; pos < ids.size(); ++pos) {
    const uint32_t cur = ids[pos];
    const uint32_t prev1 = (pos >= 1u) ? ids[pos - 1u] : 0u;
    const uint32_t prev2 = (pos >= 2u) ? ids[pos - 2u] : 0u;
    cst.advance(canon, cur);
    engram_bucket_ids(
        cst.to_triple(prev2, prev1, cur, static_cast<int32_t>(pos)),
        canon,
        buckets,
        row_ids.data() + pos * static_cast<size_t>(kEngramHeads));
  }
  return row_ids;
}

}  // namespace kps::keel::gemma4
