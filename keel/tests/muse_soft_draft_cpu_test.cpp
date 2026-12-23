// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
// CPU regression for the multi-owner SoloSpec upload and bidirectional row layout.

#include "kps/keel/muse_glimmer_engine.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace {

using kps::keel::MuseSoftDraftScratch;
using kps::keel::MuseSlotMetaLayout;

constexpr int32_t kVocab = 32000;
constexpr int32_t kKmax = MuseSoftDraftScratch::Kmax;
constexpr int32_t kMaxRows = MuseSoftDraftScratch::kMaxRows;
constexpr int32_t kBlock = 16;

// NDEBUG-independent failure reporting: never an `assert` the build can silence.
int check(bool ok, const char* expr, const char* file, int line) {
  if (!ok) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s\n", file, line, expr);
    return 1;
  }
  return 0;
}
#define CHECK(expr)                                                                            \
  do {                                                                                        \
    const int rc_ = check(static_cast<bool>(expr), #expr, __FILE__, __LINE__);                 \
    if (rc_ != 0) return rc_;                                                                  \
  } while (0)

struct SoftDraftFixture {
  MuseSoftDraftScratch scratch;
  std::vector<int32_t> src_toks;
  std::vector<float> src_probs;
  std::vector<int32_t> src_cnts;

  void fill(int32_t rows, int32_t cnt, int32_t vocab) {
    src_cnts.assign(static_cast<size_t>(rows), cnt);
    src_toks.assign(static_cast<size_t>(rows) * kKmax, 0);
    src_probs.assign(src_toks.size(), 0.0f);
    for (size_t i = 0; i < src_toks.size(); ++i) {
      src_toks[i] = static_cast<int32_t>((i + 7) % vocab);
      if (i % kKmax == 0) src_probs[i] = 1.0f;
    }
    // Match the three independent device writes, including their order.
    std::memcpy(scratch.tokens, src_toks.data(), src_toks.size() * sizeof(int32_t));
    std::memcpy(scratch.probabilities, src_probs.data(), src_probs.size() * sizeof(float));
    std::memcpy(scratch.counts, src_cnts.data(), src_cnts.size() * sizeof(int32_t));
  }

  // Validate the first `rows` rows of the production arrays.
  bool valid(int32_t rows, int32_t vocab, std::string& err) const {
    return MuseSoftDraftScratch::validate(
        std::span<const int32_t>(scratch.tokens, static_cast<size_t>(rows) * kKmax),
        std::span<const float>(scratch.probabilities, static_cast<size_t>(rows) * kKmax),
        std::span<const int32_t>(scratch.counts, static_cast<size_t>(rows)), vocab, err);
  }
};

// --- Valid rows: 16 / 32 / 48 / 64 / 128 ------------------------------------
int test_valid_rows() {
  SoftDraftFixture fx;
  std::string err;
  for (const int32_t rows : {16, 32, 48, 64, 128}) {
    fx.fill(rows, 1, kVocab);
    CHECK(fx.valid(rows, kVocab, err));
    CHECK(std::equal(fx.src_toks.begin(), fx.src_toks.end(), fx.scratch.tokens));
    CHECK(std::equal(fx.src_probs.begin(), fx.src_probs.end(), fx.scratch.probabilities));
    CHECK(std::equal(fx.src_cnts.begin(), fx.src_cnts.end(), fx.scratch.counts));
  }
  fx.fill(3 * kBlock, kKmax, kVocab);
  CHECK(fx.valid(3 * kBlock, kVocab, err));
  fx.scratch.tokens[2 * kBlock * kKmax] = 0x3f800000;
  CHECK(!fx.valid(3 * kBlock, kVocab, err));
  return 0;
}

// --- Invalid counts: 0 and > Kmax ------------------------------------------
int test_invalid_counts() {
  SoftDraftFixture fx;
  std::string err;
  fx.fill(2, 1, kVocab);
  fx.scratch.counts[0] = 0;
  CHECK(!fx.valid(2, kVocab, err) && !err.empty());
  err.clear();
  fx.scratch.counts[0] = kKmax + 1;
  CHECK(!fx.valid(2, kVocab, err) && !err.empty());
  return 0;
}

// --- Active vs unused token IDs --------------------------------------------
int test_active_vs_unused() {
  SoftDraftFixture fx;
  std::string err;
  fx.fill(1, 1, kVocab);
  // Active entry (k < cnt) out of vocabulary -> rejected.
  fx.scratch.tokens[0] = kVocab;  // == vocab_size
  CHECK(!fx.valid(1, kVocab, err) && !err.empty());
  err.clear();
  fx.scratch.tokens[0] = -1;
  CHECK(!fx.valid(1, kVocab, err) && !err.empty());
  // Unused entries (k >= cnt) are not validated: out-of-vocabulary IDs there
  // must not reject the row.
  fx.scratch.tokens[0] = 17;
  fx.scratch.tokens[1] = kVocab;  // unused (cnt == 1)
  fx.scratch.tokens[2] = -1;     // unused
  CHECK(fx.valid(1, kVocab, err));
  return 0;
}

// --- Dimension violations: > kMaxRows and mismatched lengths ----------------
int test_dimension_violations() {
  std::string err;
  std::vector<int32_t> cnts(kMaxRows + 1, 1);
  std::vector<int32_t> toks(cnts.size() * kKmax, 0);
  std::vector<float> probs(toks.size(), 0.5f);
  CHECK(!MuseSoftDraftScratch::validate({}, {}, {}, kVocab, err));
  CHECK(!MuseSoftDraftScratch::validate(toks, probs, cnts, kVocab, err));
  cnts.resize(2);
  toks.resize(kKmax);
  probs.resize(kKmax);
  CHECK(!MuseSoftDraftScratch::validate(toks, probs, cnts, kVocab, err));
  toks.resize(2 * kKmax);
  CHECK(!MuseSoftDraftScratch::validate(toks, probs, cnts, kVocab, err));
  return 0;
}

// --- fits_tree: max_batch / sparse / verify limits ---------------------------
int test_fits_tree() {
  constexpr auto fits_tree = &MuseSoftDraftScratch::fits_tree;
  constexpr auto kMaxTreeNodes = kps::keel::muse_tree::kMuseMaxTreeNodes;
  CHECK(fits_tree(3 * kBlock, 48, 512, 64));
  CHECK(fits_tree(kMaxRows, 64, kMaxRows, kMaxRows));
  CHECK(fits_tree(16, 16, 32, 32));
  CHECK(fits_tree(64, 64, 128, 128));
  CHECK(!fits_tree(0, 16, 32, 32));                       // draft <= 0
  CHECK(!fits_tree(kMaxRows + 1, 16, 128, 128));         // draft > kMaxRows
  CHECK(!fits_tree(16, 0, 32, 32));                       // verify <= 0
  CHECK(!fits_tree(16, kMaxTreeNodes + 1, 128, 128));     // verify > tree cap
  CHECK(!fits_tree(32, 32, 16, 32));                      // draft > max_batch
  CHECK(!fits_tree(32, 32, 32, 16));                      // draft > sparse rows
  CHECK(!fits_tree(16, 32, 16, 32));                     // verify > max_batch
  CHECK(!fits_tree(16, 32, 32, 16));                     // verify > sparse rows
  CHECK(fits_tree(16, 32, 32, 32));                       // within both caps
  return 0;
}

// --- MuseSlotMetaLayout: exclusive ends after pointer/position tables --------
int test_slot_meta_layout() {
  constexpr int32_t order[] = {2, 0, 1};
  constexpr int32_t base[] = {123, 2049, 8071};
  constexpr size_t rows = 3 * kBlock;
  constexpr MuseSlotMetaLayout layout(52, rows, true);
  constexpr MuseSlotMetaLayout plain(52, rows, false);
  CHECK(layout.v_offset == 52 * rows * sizeof(uint64_t));
  CHECK(layout.pos_offset == 2 * layout.v_offset);
  CHECK(layout.end_offset == layout.pos_offset + rows * sizeof(int32_t));
  CHECK(plain.bytes == layout.end_offset);
  CHECK(layout.bytes == layout.end_offset + rows * sizeof(int32_t));
  std::vector<uint8_t> buf(layout.bytes, 0u);
  auto* pos = reinterpret_cast<int32_t*>(buf.data() + layout.pos_offset);
  std::vector<int32_t> ends(rows);
  for (size_t i = 0; i < rows; ++i) {
    const int32_t start = base[order[i / kBlock]];
    pos[i] = start + static_cast<int32_t>(i % kBlock);
    ends[i] = start + kBlock;
  }
  std::memcpy(buf.data() + layout.end_offset, ends.data(), ends.size() * sizeof(int32_t));
  const auto* uploaded = reinterpret_cast<const int32_t*>(buf.data() + layout.end_offset);
  for (size_t i = 0; i < rows; ++i) {
    CHECK(pos[i] == base[order[i / kBlock]] + static_cast<int32_t>(i % kBlock));
    CHECK(uploaded[i] == pos[i] - static_cast<int32_t>(i % kBlock) + kBlock);
  }
  return 0;
}

}  // namespace

int main() {
  if (int rc = test_valid_rows(); rc != 0) return rc;
  if (int rc = test_invalid_counts(); rc != 0) return rc;
  if (int rc = test_active_vs_unused(); rc != 0) return rc;
  if (int rc = test_dimension_violations(); rc != 0) return rc;
  if (int rc = test_fits_tree(); rc != 0) return rc;
  if (int rc = test_slot_meta_layout(); rc != 0) return rc;
  std::printf("[PASS] muse_soft_draft_cpu_test (rows 16/32/48/64/128, counts, active vs unused, dims, fits_tree, slot-meta ends)\n");
  return 0;
}
