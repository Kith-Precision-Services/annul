// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Catalyst-AQL NemoChonk (Mistral 5 Nano / Flash) Engine.
//
// Direct /dev/kfd user-mode AQL execution (zero ROCm/HIP/HSA host linkage) with
// offline-compiled zero-spill gfx1151 HSACO, 8-thread SOA Q8_0 + MXFP4 repacking
// with MADV_DONTNEED page-cache hygiene, fused 3-stream Wide Residual, fused
// 24-WG 3-Householder GDP, DSA Sparse MQA-256, Latent Shortcut MXFP4 MoE, and
// native built-in MTP (depth 1..3) with exact GDP state rollback.
// Also includes a full C++20 host reference path when ANNUL_HAS_CATALYST_AQL=0.

#pragma once

#include "kps/keel/kernel_name.hpp"
#include "kps/keel/muse_fitq2_kernels.hpp"
#include "kps/keel/muse_lm_head_shortlist.hpp"
#include "kps/keel/nemochonk_aql_kernels.hpp"
#include "kps/keel/nemochonk_fitq_folder.hpp"
#include "kps/keel/nemochonk_gguf_loader.hpp"
#include "kps/keel/pixtral_vision_engine.hpp"
#include "kps/keel/turboquant_kv.hpp"
#include "kps/keel/vellum_solospec.hpp"

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
#include "kps/keel/catalyst_aql_runtime.hpp"
#include "kps/keel/catalyst_kv_bands.hpp"
#if defined(__linux__)
#include <sys/mman.h>
#endif
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
#include "kps/keel/metal_helpers.hpp"
#include "kps/keel/neural_engine.hpp"
#include "kps/keel/catalyst_metal_runtime.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <condition_variable>
#include <mutex>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <functional>
#include <thread>
#include <vector>

namespace kps::keel {

// Parse selective mixed-precision KV (BlendQ) specification for NemoChonk-Nano DSA layers.
// Modes (comma/semicolon-separated, case-insensitive):
//   "off" | "none" | ""             -> uniform kv_quant (no promotions)
//   "idx-f16" | "idx=f16" | "idx=fp16" | "idx-fp16"
//                                   -> keep all Lightning Indexer keys (idx_k) in lossless FP16
//   "mtp-f16" | "mtp=f16" | "mtp=fp16" | "mtp-fp16"
//                                   -> keep MTP draft layer (e.g. blk.40) KV in lossless FP16
//   "edges"                         -> promote first and last trunk DSA layers (0, N_attn - 1) to FP16
//   "early"                         -> promote first 2 trunk DSA layers (0, 1) to FP16
//   "balanced"                      -> idx-f16 + edges
//   "attn:<list>" | "attn=<list>"   -> promote specified trunk DSA layer indices/ranges (e.g. "attn:0,7", "attn:0-2", "attn:all" incl. MTP)
// Pass n_attn_layers < 0 for syntax-only validation before model arch is loaded.
[[nodiscard]] inline bool parse_nemochonk_kv_blendq_spec(
    std::string_view spec,
    int32_t n_attn_layers,
    bool& out_idx_f16,
    std::vector<uint8_t>& out_attn_hi_mask,
    bool& out_mtp_f16,
    std::string& err) {
  err.clear();
  out_idx_f16 = false;
  out_mtp_f16 = false;
  out_attn_hi_mask.assign(static_cast<size_t>(std::max<int32_t>(0, n_attn_layers)), 0u);
  auto trim = [](std::string_view sv) -> std::string_view {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
      sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
      sv.remove_suffix(1);
    }
    return sv;
  };
  std::string lower;
  lower.reserve(spec.size());
  for (unsigned char ch : trim(spec)) {
    lower.push_back(static_cast<char>((ch >= 'A' && ch <= 'Z') ? (ch - 'A' + 'a') : ch));
  }
  const std::string_view s(lower);
  if (s.empty() || s == "off" || s == "none") return true;

  auto parse_one_idx = [&](std::string_view tok, int32_t& out) -> bool {
    tok = trim(tok);
    if (tok.empty()) return false;
    int64_t val = 0;
    for (char ch : tok) {
      if (ch < '0' || ch > '9') return false;
      val = val * 10 + (ch - '0');
      if (val > 4096) return false;
    }
    if (n_attn_layers >= 0 && val >= n_attn_layers) return false;
    out = static_cast<int32_t>(val);
    return true;
  };
  auto parse_attn_item = [&](std::string_view item) -> bool {
    item = trim(item);
    if (item.empty()) {
      err = "invalid --kv-blendq: empty entry in attn layer list";
      return false;
    }
    if (item == "all") {
      if (n_attn_layers > 0) std::fill(out_attn_hi_mask.begin(), out_attn_hi_mask.end(), 1u);
      out_mtp_f16 = true;
      return true;
    }
    const size_t dash = item.find('-');
    if (dash == std::string_view::npos) {
      int32_t idx = -1;
      if (!parse_one_idx(item, idx)) {
        err = "invalid --kv-blendq attn layer index: " + std::string(item);
        return false;
      }
      if (n_attn_layers >= 0) out_attn_hi_mask[static_cast<size_t>(idx)] = 1u;
    } else {
      int32_t lo = -1, hi = -1;
      if (!parse_one_idx(item.substr(0, dash), lo) ||
          !parse_one_idx(item.substr(dash + 1), hi) || lo > hi) {
        err = "invalid --kv-blendq attn layer range: " + std::string(item);
        return false;
      }
      if (n_attn_layers >= 0) {
        for (int32_t i = lo; i <= hi; ++i) out_attn_hi_mask[static_cast<size_t>(i)] = 1u;
      }
    }
    return true;
  };
  auto mark_edges = [&]() {
    if (n_attn_layers > 0) out_attn_hi_mask[0] = 1u;
    if (n_attn_layers > 1) out_attn_hi_mask[static_cast<size_t>(n_attn_layers - 1)] = 1u;
  };
  auto mark_early = [&]() {
    if (n_attn_layers > 0) out_attn_hi_mask[0] = 1u;
    if (n_attn_layers > 1) out_attn_hi_mask[1] = 1u;
  };

  bool in_attn_list = false;
  size_t pos = 0;
  while (pos <= s.size()) {
    const size_t sep = s.find_first_of(",;", pos);
    const std::string_view tok = trim((sep == std::string_view::npos) ? s.substr(pos) : s.substr(pos, sep - pos));
    if (tok.empty()) {
      err = "invalid --kv-blendq: empty entry";
      return false;
    }
    if (tok == "idx-f16" || tok == "idx=f16" || tok == "idx=fp16" || tok == "idx-fp16") {
      out_idx_f16 = true;
      in_attn_list = false;
    } else if (tok == "mtp-f16" || tok == "mtp=f16" || tok == "mtp=fp16" || tok == "mtp-fp16") {
      out_mtp_f16 = true;
      in_attn_list = false;
    } else if (tok == "edges") {
      mark_edges();
      in_attn_list = false;
    } else if (tok == "early") {
      mark_early();
      in_attn_list = false;
    } else if (tok == "balanced") {
      out_idx_f16 = true;
      mark_edges();
      in_attn_list = false;
    } else if (tok.starts_with("attn:") || tok.starts_with("attn=")) {
      if (!parse_attn_item(tok.substr(5))) return false;
      in_attn_list = true;
    } else if (in_attn_list && tok[0] >= '0' && tok[0] <= '9') {
      if (!parse_attn_item(tok)) return false;
    } else {
      err = "invalid --kv-blendq token: " + std::string(tok);
      return false;
    }
    if (sep == std::string_view::npos) break;
    pos = sep + 1;
  }
  return true;
}

// Validates a hot-vocab draft-to-target (d2t) LUT: non-empty, multiple of 128, strictly in [0, full_vocab) and unique.
[[nodiscard]] inline bool validate_mtp_draft_vocab_lut(
    std::span<const int32_t> d2t,
    int32_t full_vocab,
    std::string& err) {
  if (full_vocab <= 0) {
    err = "mtp-draft-vocab requires positive full vocab_size";
    return false;
  }
  if (d2t.empty()) {
    err = "mtp-draft-vocab LUT is empty";
    return false;
  }
  if ((d2t.size() % 128u) != 0u) {
    err = "mtp-draft-vocab size must be a multiple of 128 (got " + std::to_string(d2t.size()) + ")";
    return false;
  }
  if (d2t.size() > static_cast<size_t>(full_vocab)) {
    err = "mtp-draft-vocab size exceeds full vocab_size";
    return false;
  }
  std::vector<uint8_t> seen(static_cast<size_t>(full_vocab), 0u);
  for (size_t i = 0; i < d2t.size(); ++i) {
    const int32_t id = d2t[i];
    if (id < 0 || id >= full_vocab) {
      err = "mtp-draft-vocab entry out of range at index " + std::to_string(i);
      return false;
    }
    if (seen[static_cast<size_t>(id)] != 0u) {
      err = "mtp-draft-vocab contains duplicate token id " + std::to_string(id);
      return false;
    }
    seen[static_cast<size_t>(id)] = 1u;
  }
  return true;
}

// Loads a d2t LUT from either a .safetensors file (tensor "d2t", I32[V_d]) or a raw uint32/int32 binary array.
[[nodiscard]] inline bool load_mtp_draft_vocab_lut(
    const std::string& path,
    int32_t full_vocab,
    std::vector<int32_t>& out_d2t,
    std::string& err) {
  out_d2t.clear();
  if (path.empty()) {
    err = "mtp-draft-vocab path is empty";
    return false;
  }
  const std::string ext = (path.size() >= 12u) ? path.substr(path.size() - 12u) : std::string();
  std::string ext_lo = ext;
  for (char& c : ext_lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (ext_lo == ".safetensors") {
    solospec::SafetensorsView st{};
    if (!solospec::SafetensorsView::open(path, st, err)) return false;
    const auto* tv = st.find_tensor("d2t");
    if (!tv) {
      err = "mtp-draft-vocab safetensors missing 'd2t' tensor: " + path;
      return false;
    }
    if (tv->dtype != solospec::SafetensorsDtype::I32 || tv->shape.size() != 1) {
      err = "mtp-draft-vocab 'd2t' must be 1D I32 tensor: " + path;
      return false;
    }
    if (full_vocab <= 0 || tv->shape[0] <= 0 ||
        static_cast<uint64_t>(tv->shape[0]) > static_cast<uint64_t>(full_vocab)) {
      err = "mtp-draft-vocab 'd2t' length out of bounds: " + path;
      return false;
    }
    const size_t n = static_cast<size_t>(tv->shape[0]);
    if (tv->n_bytes() != n * sizeof(int32_t)) {
      err = "mtp-draft-vocab 'd2t' byte length mismatch: " + path;
      return false;
    }
    out_d2t.resize(n);
    std::memcpy(out_d2t.data(), tv->data, n * sizeof(int32_t));
  } else {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
      err = "failed to open mtp-draft-vocab LUT: " + path;
      return false;
    }
    const std::streamoff sz = ifs.tellg();
    if (sz <= 0 || (sz % 4) != 0 || sz > static_cast<std::streamoff>(16ull << 20)) {
      err = "invalid mtp-draft-vocab raw binary size: " + path;
      return false;
    }
    const size_t n = static_cast<size_t>(sz / 4);
    out_d2t.resize(n);
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(out_d2t.data()), sz)) {
      out_d2t.clear();
      err = "failed reading mtp-draft-vocab LUT: " + path;
      return false;
    }
  }
  if (!validate_mtp_draft_vocab_lut(out_d2t, full_vocab, err)) {
    out_d2t.clear();
    return false;
  }
  return true;
}

struct NemoChonkInitOptions {
  int32_t device_ordinal = 0;
  int32_t max_ctx = 8192;
  int32_t max_batch = 512;
  int32_t max_slots = 1;
  // Metal, two-sided FITQ2 trunks: read with the CPU's matrix units and the Neural Engine beside the GPU,
  // in one to four blocks of this many tokens (a multiple of 16) at a time. 0: the GPU alone. The Neural
  // Engine's compiled products are kept in reading_helper_dir.
  int32_t reading_helper_tokens = 0;
  std::string reading_helper_dir;
  bool reading_helper_pairs = false;       // read two pieces at once, half a block apart, each up to max_batch
  bool reading_helper_neural = true;       // false: the CPU's matrix units are the only helper
  int32_t reading_helper_fail_after = -1;  // tests: the CPU's part fails from this piece on
  int32_t warm_mtp_max_tokens = 2048;  // Prompt places whose look-back rows the MTP drafter gets (window: dsa_topk)
  int32_t mtp_window = 0;            // Rows a draft step may read, its own included; 0: the model's dsa_topk
  bool mtp_lookback = true;          // Keep the drafter's look-back filled; false when MTP never drafts
  bool elastic_kv = true;
  tq_kv::VellumKvQuantMode kv_quant{tq_kv::VellumKvQuantMode::TQ4};
  std::string kv_blendq = "off";  // Mixed-precision KV: off|idx-f16|edges|early|balanced|attn:<list>
  bool enable_solospec = false;
  std::string hsaco_path;
  std::string mtp_draft_vocab_path;
  std::vector<int32_t> mtp_draft_vocab_ids;  // Optional in-memory d2t LUT for tests
  MuseLmHeadShortlistMode lm_head_shortlist_mode = MuseLmHeadShortlistMode::Auto;
  int32_t lm_head_shortlist_k = kLmHeadDefaultShortlistK;
  int32_t lm_head_shortlist_k1 = kLmHeadDefaultShortlistK1;
  int32_t lm_head_shortlist_min_vocab = kLmHeadDefaultMinVocab;
  float lm_head_shortlist_margin_min = 0.0f;
};

struct NemoChonkStepStats {
  int32_t tokens_emitted = 0;
  int32_t mtp_proposed = 0;
  int32_t mtp_accepted = 0;
  double wall_ms = 0.0;
};

struct VisionScatterView {
  const float* host_embeds = nullptr;   // [n_rows, arch.dim] FP32
  const int32_t* local_rows = nullptr;  // [n_rows] row index in [0, chunk_len)
  int32_t n_rows = 0;
};

// The look-back rows of the MTP drafter that were written from the conversation in the slot: one unbroken
// range [start, end). A draft step reads back only while the range reaches its own place, so a row that
// nobody wrote, or that belongs to words taken back, is never read.
struct MtpLookback {
  int32_t start = 0;
  int32_t end = 0;

  [[nodiscard]] bool holds(int32_t pos) const noexcept { return pos >= start && pos < end; }
  // A row not joined to the range starts it again; a row inside it ends it there, what followed is void.
  void wrote(int32_t pos) noexcept {
    if (pos < start || pos > end) start = pos;
    end = pos + 1;
  }
  void cut(int32_t pos) noexcept {
    end = std::min(end, std::max(0, pos));
    start = std::min(start, end);
  }
  // First row a step at m_pos reads: at most `window` rows, its own included.
  [[nodiscard]] int32_t first(int32_t m_pos, int32_t window) const noexcept {
    return std::max(holds(m_pos) ? start : m_pos, m_pos + 1 - window);
  }
};

class NemoChonkAqlEngine {
 public:
  // The state of one slot in whichever backend is built; null when there is no such slot.
  [[nodiscard]] auto* slot_state(int32_t slot) noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    auto& all = slots_;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    auto& all = mslots_;
#else
    auto& all = host_slots_;
#endif
    return (slot >= 0 && static_cast<size_t>(slot) < all.size()) ? &all[static_cast<size_t>(slot)] : nullptr;
  }

  NemoChonkAqlEngine() = default;
  ~NemoChonkAqlEngine() { shutdown(); }

  NemoChonkAqlEngine(const NemoChonkAqlEngine&) = delete;
  NemoChonkAqlEngine& operator=(const NemoChonkAqlEngine&) = delete;

  [[nodiscard]] const NemoChonkArchConfig& arch() const noexcept { return arch_; }
  [[nodiscard]] int32_t max_slots() const noexcept { return std::max<int32_t>(1, opts_.max_slots); }
  [[nodiscard]] int32_t active_slot() const noexcept { return active_slot_; }
  [[nodiscard]] int32_t max_batch() const noexcept { return opts_.max_batch; }
  [[nodiscard]] int32_t pos() const noexcept { return slot_pos(active_slot_); }
  [[nodiscard]] tq_kv::VellumKvQuantMode kv_quant_mode() const noexcept { return opts_.kv_quant; }
  [[nodiscard]] bool use_tq4_kv() const noexcept {
    return opts_.kv_quant == tq_kv::VellumKvQuantMode::TQ4 && arch_.head_dim == 256;
  }
  [[nodiscard]] bool idx_k_is_tq4() const noexcept {
    return use_tq4_kv() && !blendq_idx_f16_;
  }
  [[nodiscard]] bool mtp_kv_is_tq4() const noexcept {
    return use_tq4_kv() && !blendq_mtp_f16_;
  }
  [[nodiscard]] bool layer_kv_is_tq4(int32_t dsa_idx) const noexcept {
    if (dsa_idx >= 0 && static_cast<size_t>(dsa_idx) < dsa_layer_is_tq4_.size()) {
      return dsa_layer_is_tq4_[static_cast<size_t>(dsa_idx)] != 0u;
    }
    return use_tq4_kv();
  }
  [[nodiscard]] int32_t layer_kv_pool_idx(int32_t dsa_idx) const noexcept {
    if (dsa_idx >= 0 && static_cast<size_t>(dsa_idx) < dsa_pool_idx_.size()) {
      return dsa_pool_idx_[static_cast<size_t>(dsa_idx)];
    }
    return dsa_idx;
  }
  [[nodiscard]] bool has_blendq() const noexcept {
    return blendq_idx_f16_ || blendq_mtp_f16_ || n_trunk_dsa_promoted_ > 0;
  }
  [[nodiscard]] int32_t n_trunk_dsa_layers() const noexcept { return n_trunk_dsa_layers_; }
  [[nodiscard]] int32_t n_trunk_dsa_f16_layers() const noexcept { return n_trunk_dsa_f16_layers_; }
  [[nodiscard]] int32_t n_trunk_dsa_tq4_layers() const noexcept { return n_trunk_dsa_tq4_layers_; }
  [[nodiscard]] const char* kv_quant_name() const noexcept {
    return tq_kv::kv_quant_mode_name(opts_.kv_quant);
  }
  [[nodiscard]] const char* idx_k_quant_name() const noexcept {
    return idx_k_is_tq4() ? "tq4" : "fp16";
  }
  [[nodiscard]] const char* mtp_kv_quant_name() const noexcept {
    if (!has_mtp()) return "none";
    return mtp_kv_is_tq4() ? "tq4" : "fp16";
  }
  [[nodiscard]] std::string kv_blendq_summary() const {
    if (!has_blendq()) return "off";
    std::vector<int32_t> hi_ai;
    for (int32_t i = 0; i < n_trunk_dsa_layers_ && static_cast<size_t>(i) < dsa_layer_is_tq4_.size(); ++i) {
      if (dsa_layer_is_tq4_[static_cast<size_t>(i)] == 0u) hi_ai.push_back(i);
    }
    const bool is_edges =
        (n_trunk_dsa_layers_ >= 2 && hi_ai.size() == 2 && hi_ai[0] == 0 &&
         hi_ai[1] == n_trunk_dsa_layers_ - 1) ||
        (n_trunk_dsa_layers_ == 1 && hi_ai.size() == 1 && hi_ai[0] == 0);
    const bool is_early =
        (n_trunk_dsa_layers_ >= 2 && hi_ai.size() == 2 && hi_ai[0] == 0 && hi_ai[1] == 1) ||
        (n_trunk_dsa_layers_ == 1 && hi_ai.size() == 1 && hi_ai[0] == 0);
    std::string out;
    if (blendq_idx_f16_ && is_edges) {
      out = "balanced";
    } else if (!blendq_idx_f16_ && is_edges) {
      out = "edges";
    } else if (!blendq_idx_f16_ && is_early) {
      out = "early";
    } else if (blendq_idx_f16_ && hi_ai.empty()) {
      out = "idx-f16";
    } else {
      if (blendq_idx_f16_) out = "idx-f16";
      if (!hi_ai.empty()) {
        if (!out.empty()) out.push_back(',');
        out += "attn:";
        for (size_t i = 0; i < hi_ai.size(); ++i) {
          if (i > 0) out.push_back(',');
          out += std::to_string(hi_ai[i]);
        }
      }
    }
    if (blendq_mtp_f16_) {
      if (!out.empty()) out.push_back(',');
      out += "mtp-f16";
    }
    return out;
  }
  [[nodiscard]] static bool parse_kv_blendq_spec(
      std::string_view spec,
      int32_t n_attn_layers,
      bool& out_idx_f16,
      std::vector<uint8_t>& out_attn_hi_mask,
      bool& out_mtp_f16,
      std::string& err) {
    return parse_nemochonk_kv_blendq_spec(
        spec, n_attn_layers, out_idx_f16, out_attn_hi_mask, out_mtp_f16, err);
  }
  [[nodiscard]] static bool parse_kv_blendq_spec(
      std::string_view spec,
      int32_t n_attn_layers,
      bool& out_idx_f16,
      std::vector<uint8_t>& out_attn_hi_mask,
      std::string& err) {
    bool dummy_mtp = false;
    return parse_nemochonk_kv_blendq_spec(
        spec, n_attn_layers, out_idx_f16, out_attn_hi_mask, dummy_mtp, err);
  }
  [[nodiscard]] size_t kv_row_bytes() const noexcept {
    return use_tq4_kv() ? static_cast<size_t>(nemochonk_kernels::kNcTq4KvRowBytes)
                        : static_cast<size_t>(arch_.head_dim) * sizeof(uint16_t);
  }
  [[nodiscard]] size_t layer_kv_row_bytes(int32_t dsa_idx) const noexcept {
    return layer_kv_is_tq4(dsa_idx) ? static_cast<size_t>(nemochonk_kernels::kNcTq4KvRowBytes)
                                    : static_cast<size_t>(arch_.head_dim) * sizeof(uint16_t);
  }
  [[nodiscard]] size_t idx_row_bytes() const noexcept {
    return idx_k_is_tq4() ? static_cast<size_t>(nemochonk_kernels::kNcTq4IdxKRowBytes)
                          : static_cast<size_t>(arch_.dsa_head_dim) * sizeof(uint16_t);
  }
  [[nodiscard]] int32_t active_pos() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return (!slots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < slots_.size())
               ? slots_[static_cast<size_t>(active_slot_)].cur_pos
               : 0;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return (!mslots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < mslots_.size())
               ? mslots_[static_cast<size_t>(active_slot_)].cur_pos
               : 0;
#else
    return (!host_slots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < host_slots_.size())
               ? host_slots_[static_cast<size_t>(active_slot_)].cur_pos
               : 0;
#endif
  }
  [[nodiscard]] int32_t active_mtp_pos() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return (!slots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < slots_.size())
               ? slots_[static_cast<size_t>(active_slot_)].mtp_pos
               : 0;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return (!mslots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < mslots_.size())
               ? mslots_[static_cast<size_t>(active_slot_)].mtp_pos
               : 0;
#else
    return (!host_slots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < host_slots_.size())
               ? host_slots_[static_cast<size_t>(active_slot_)].mtp_pos
               : 0;
#endif
  }
  void set_active_pos(int32_t p) noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (!slots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < slots_.size()) {
      slots_[static_cast<size_t>(active_slot_)].cur_pos = p;
    }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (!mslots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < mslots_.size()) {
      mslots_[static_cast<size_t>(active_slot_)].cur_pos = p;
    }
#else
    if (!host_slots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < host_slots_.size()) {
      host_slots_[static_cast<size_t>(active_slot_)].cur_pos = p;
    }
#endif
  }
  void set_active_mtp_pos(int32_t p) noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (!slots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < slots_.size()) {
      slots_[static_cast<size_t>(active_slot_)].mtp_pos = p;
    }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (!mslots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < mslots_.size()) {
      mslots_[static_cast<size_t>(active_slot_)].mtp_pos = p;
    }
#else
    if (!host_slots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < host_slots_.size()) {
      host_slots_[static_cast<size_t>(active_slot_)].mtp_pos = p;
    }
#endif
  }
  // Forgets the drafter's look-back; rows count again from place p.
  void set_active_mtp_valid_start(int32_t p) noexcept {
    if (auto* sl = slot_state(active_slot_)) sl->mtp_rows = MtpLookback{p, p};
  }
  // How many rows the next draft step of this slot can read besides its own.
  [[nodiscard]] int32_t mtp_window() const noexcept { return opts_.mtp_window > 0 ? opts_.mtp_window : arch_.dsa_topk; }
  [[nodiscard]] int32_t mtp_lookback_rows(int32_t slot) noexcept {
    const auto* sl = slot_state(slot);
    return (sl && sl->mtp_rows.end == sl->cur_pos - 1)
               ? std::min(sl->mtp_rows.end - sl->mtp_rows.start, mtp_window() - 1)
               : 0;
  }
  // The prompt of this slot will end at `prompt_end`. Its last warm_mtp_max_tokens places get look-back rows,
  // in whatever chunks it is read; the places before them are skipped. warm=false: no row for the prompt.
  void expect_prompt_end(int32_t slot, int32_t prompt_end, bool warm) noexcept {
    if (auto* sl = slot_state(slot)) {
      sl->mtp_feed_from = std::max(0, prompt_end - 1 - (warm ? std::max(0, opts_.warm_mtp_max_tokens) : 0));
    }
  }
  [[nodiscard]] int32_t active_mtp_pos_public() const noexcept { return active_mtp_pos(); }
  void set_active_mtp_pos_public(int32_t p) noexcept { set_active_mtp_pos(p); }
  void set_active_mtp_valid_start_public(int32_t p) noexcept { set_active_mtp_valid_start(p); }
  [[nodiscard]] const char* backend_name() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return "catalyst-aql";
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return "catalyst-metal";
#else
    return "host-ref";
#endif
  }
  [[nodiscard]] int32_t slot_pos(int32_t slot) const noexcept {
    if (slot < 0 || slot >= max_slots()) return 0;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return (static_cast<size_t>(slot) < slots_.size()) ? slots_[static_cast<size_t>(slot)].cur_pos : 0;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return (static_cast<size_t>(slot) < mslots_.size()) ? mslots_[static_cast<size_t>(slot)].cur_pos : 0;
#else
    return (static_cast<size_t>(slot) < host_slots_.size()) ? host_slots_[static_cast<size_t>(slot)].cur_pos : 0;
#endif
  }
  [[nodiscard]] bool has_mtp() const noexcept { return arch_.n_mtp_blocks > 0; }
  [[nodiscard]] bool elastic_kv_enabled() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return elastic_kv_active_;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return metal_elastic_kv_active_;
#else
    return false;
#endif
  }
  [[nodiscard]] size_t idx_scores_bytes() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return idx_scores_buf_.size;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return m_idx_scores_buf_.size;
#else
    return 0;
#endif
  }
  [[nodiscard]] size_t slot_kv_resident_bytes(int32_t slot) const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return 0;
    const auto& s = slots_[static_cast<size_t>(slot)];
    if (elastic_kv_active_) {
      return s.dsa_kv_tq4_bands.resident_bytes() + s.dsa_kv_f16_bands.resident_bytes() +
             s.dsa_idx_bands.resident_bytes();
    }
    return s.dsa_k_tq4_buf.size + s.dsa_v_tq4_buf.size +
           s.dsa_k_f16_buf.size + s.dsa_v_f16_buf.size + s.dsa_idx_k_buf.size;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (slot < 0 || static_cast<size_t>(slot) >= mslots_.size()) return 0;
    const auto& s = mslots_[static_cast<size_t>(slot)];
    return s.kv_chunks.size() * m_chunk_total_bytes_;
#else
    (void)slot;
    return 0;
#endif
  }
  [[nodiscard]] size_t slot_kv_reserved_bytes(int32_t slot) const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return 0;
    const auto& s = slots_[static_cast<size_t>(slot)];
    if (elastic_kv_active_) {
      return s.dsa_kv_tq4_bands.reserved_bytes() + s.dsa_kv_f16_bands.reserved_bytes() +
             s.dsa_idx_bands.reserved_bytes();
    }
    return s.dsa_k_tq4_buf.size + s.dsa_v_tq4_buf.size +
           s.dsa_k_f16_buf.size + s.dsa_v_f16_buf.size + s.dsa_idx_k_buf.size;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (slot < 0 || static_cast<size_t>(slot) >= mslots_.size()) return 0;
    return m_kv_max_chunks_ * m_chunk_total_bytes_;
#else
    (void)slot;
    return 0;
#endif
  }
  [[nodiscard]] size_t slot_gdp_resident_bytes(int32_t slot) const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return 0;
    const auto& s = slots_[static_cast<size_t>(slot)];
    return s.gdp_ssm_buf.size + s.gdp_conv_buf.size;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (slot < 0 || static_cast<size_t>(slot) >= mslots_.size()) return 0;
    const auto& s = mslots_[static_cast<size_t>(slot)];
    return s.gdp_ssm_buf.size + s.gdp_conv_buf.size;
#else
    (void)slot;
    return 0;
#endif
  }
  [[nodiscard]] size_t slot_checkpoint_bytes(int32_t slot) const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return 0;
    const auto& s = slots_[static_cast<size_t>(slot)];
    return s.ckpt_valid ? (s.ckpt_ssm.size() + s.ckpt_conv.size()) : 0;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (slot < 0 || static_cast<size_t>(slot) >= mslots_.size()) return 0;
    const auto& s = mslots_[static_cast<size_t>(slot)];
    return s.ckpt_valid ? (s.ckpt_ssm.size() + s.ckpt_conv.size()) : 0;
#else
    if (slot < 0 || static_cast<size_t>(slot) >= host_slots_.size()) return 0;
    const auto& s = host_slots_[static_cast<size_t>(slot)];
    if (!s.ckpt_valid) return 0;
    size_t bytes = 0;
    for (const auto& v : s.ckpt_ssm) bytes += v.size() * sizeof(float);
    for (const auto& v : s.ckpt_conv) bytes += v.size() * sizeof(float);
    return bytes;
#endif
  }
  [[nodiscard]] size_t total_checkpoint_bytes() const noexcept {
    size_t tot = 0;
    for (int32_t i = 0; i < max_slots(); ++i) tot += slot_checkpoint_bytes(i);
    return tot;
  }
  // Save a lightweight host-RAM GDP state checkpoint at the slot's current pos so
  // partial prefix reuse (e.g. when a client strips assistant thinking on the next
  // turn) restores exact recurrent state while keeping all DSA KV rows intact.
  bool save_slot_checkpoint(int32_t slot) {
    if (slot < 0 || slot >= max_slots()) return false;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (static_cast<size_t>(slot) >= slots_.size()) return false;
    auto& s = slots_[static_cast<size_t>(slot)];
    if (s.cur_pos <= 0 || !s.gdp_ssm_buf.cpu_ptr || !s.gdp_conv_buf.cpu_ptr) return false;
    s.ckpt_ssm.resize(s.gdp_ssm_buf.size);
    s.ckpt_conv.resize(s.gdp_conv_buf.size);
    std::atomic_thread_fence(std::memory_order_acquire);
    std::memcpy(s.ckpt_ssm.data(), s.gdp_ssm_buf.cpu_ptr, s.gdp_ssm_buf.size);
    std::memcpy(s.ckpt_conv.data(), s.gdp_conv_buf.cpu_ptr, s.gdp_conv_buf.size);
    s.ckpt_trunk_h = s.trunk_last_h;
    s.ckpt_pos = s.cur_pos;
    s.ckpt_mtp_rows = s.mtp_rows;
    s.ckpt_valid = true;
    return true;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (static_cast<size_t>(slot) >= mslots_.size()) return false;
    auto& s = mslots_[static_cast<size_t>(slot)];
    if (s.cur_pos <= 0 || !s.gdp_ssm_buf.host_ptr || !s.gdp_conv_buf.host_ptr) return false;
    s.ckpt_ssm.resize(s.gdp_ssm_buf.size);
    s.ckpt_conv.resize(s.gdp_conv_buf.size);
    std::atomic_thread_fence(std::memory_order_acquire);
    std::memcpy(s.ckpt_ssm.data(), s.gdp_ssm_buf.host_ptr, s.gdp_ssm_buf.size);
    std::memcpy(s.ckpt_conv.data(), s.gdp_conv_buf.host_ptr, s.gdp_conv_buf.size);
    s.ckpt_trunk_h = s.trunk_last_h;
    s.ckpt_pos = s.cur_pos;
    s.ckpt_mtp_rows = s.mtp_rows;
    s.ckpt_valid = true;
    return true;
#else
    if (static_cast<size_t>(slot) >= host_slots_.size()) return false;
    auto& s = host_slots_[static_cast<size_t>(slot)];
    if (s.cur_pos <= 0) return false;
    s.ckpt_ssm = s.gdp_ssm;
    s.ckpt_conv = s.gdp_conv;
    s.ckpt_trunk_h = s.trunk_last_h;
    s.ckpt_pos = s.cur_pos;
    s.ckpt_mtp_rows = s.mtp_rows;
    s.ckpt_valid = true;
    return true;
#endif
  }
  bool restore_slot_checkpoint(int32_t slot, int32_t& out_pos) {
    out_pos = 0;
    if (slot < 0 || slot >= max_slots()) return false;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (static_cast<size_t>(slot) >= slots_.size()) return false;
    auto& s = slots_[static_cast<size_t>(slot)];
    if (!s.ckpt_valid || !s.gdp_ssm_buf.cpu_ptr || !s.gdp_conv_buf.cpu_ptr ||
        s.ckpt_ssm.size() != s.gdp_ssm_buf.size || s.ckpt_conv.size() != s.gdp_conv_buf.size) {
      return false;
    }
    std::memcpy(s.gdp_ssm_buf.cpu_ptr, s.ckpt_ssm.data(), s.ckpt_ssm.size());
    std::memcpy(s.gdp_conv_buf.cpu_ptr, s.ckpt_conv.data(), s.ckpt_conv.size());
    std::atomic_thread_fence(std::memory_order_release);
    s.trunk_last_h = s.ckpt_trunk_h;
    s.cur_pos = s.ckpt_pos;
    s.mtp_pos = std::max(0, s.ckpt_pos - 1);
    s.mtp_rows = s.ckpt_mtp_rows;  // later words only wrote rows from the saved place on
    out_pos = s.ckpt_pos;
    return true;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (static_cast<size_t>(slot) >= mslots_.size()) return false;
    auto& s = mslots_[static_cast<size_t>(slot)];
    if (!s.ckpt_valid || !s.gdp_ssm_buf.host_ptr || !s.gdp_conv_buf.host_ptr ||
        s.ckpt_ssm.size() != s.gdp_ssm_buf.size || s.ckpt_conv.size() != s.gdp_conv_buf.size) {
      return false;
    }
    std::memcpy(s.gdp_ssm_buf.host_ptr, s.ckpt_ssm.data(), s.ckpt_ssm.size());
    std::memcpy(s.gdp_conv_buf.host_ptr, s.ckpt_conv.data(), s.ckpt_conv.size());
    std::atomic_thread_fence(std::memory_order_release);
    s.trunk_last_h = s.ckpt_trunk_h;
    s.cur_pos = s.ckpt_pos;
    s.mtp_pos = std::max(0, s.ckpt_pos - 1);
    s.mtp_rows = s.ckpt_mtp_rows;  // later words only wrote rows from the saved place on
    out_pos = s.ckpt_pos;
    return true;
#else
    if (static_cast<size_t>(slot) >= host_slots_.size()) return false;
    auto& s = host_slots_[static_cast<size_t>(slot)];
    if (!s.ckpt_valid) return false;
    s.gdp_ssm = s.ckpt_ssm;
    s.gdp_conv = s.ckpt_conv;
    s.trunk_last_h = s.ckpt_trunk_h;
    s.cur_pos = s.ckpt_pos;
    s.mtp_pos = std::max(0, s.ckpt_pos - 1);
    s.mtp_rows = s.ckpt_mtp_rows;  // later words only wrote rows from the saved place on
    out_pos = s.ckpt_pos;
    return true;
#endif
  }
  void clear_slot_checkpoint(int32_t slot) noexcept {
    if (slot < 0 || slot >= max_slots()) return;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (static_cast<size_t>(slot) >= slots_.size()) return;
    auto& s = slots_[static_cast<size_t>(slot)];
    s.ckpt_valid = false;
    s.ckpt_pos = 0;
    std::vector<uint8_t>().swap(s.ckpt_ssm);
    std::vector<uint8_t>().swap(s.ckpt_conv);
    s.ckpt_trunk_h.clear();
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (static_cast<size_t>(slot) >= mslots_.size()) return;
    auto& s = mslots_[static_cast<size_t>(slot)];
    s.ckpt_valid = false;
    s.ckpt_pos = 0;
    std::vector<uint8_t>().swap(s.ckpt_ssm);
    std::vector<uint8_t>().swap(s.ckpt_conv);
    s.ckpt_trunk_h.clear();
#else
    if (static_cast<size_t>(slot) >= host_slots_.size()) return;
    auto& s = host_slots_[static_cast<size_t>(slot)];
    s.ckpt_valid = false;
    s.ckpt_pos = 0;
    s.ckpt_ssm.clear();
    s.ckpt_conv.clear();
    s.ckpt_trunk_h.clear();
#endif
  }
  [[nodiscard]] size_t total_kv_resident_bytes() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    size_t tot = idx_scores_buf_.size;
    for (int32_t i = 0; i < static_cast<int32_t>(slots_.size()); ++i) tot += slot_kv_resident_bytes(i);
    return tot;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    size_t tot = m_idx_scores_buf_.size;
    for (int32_t i = 0; i < static_cast<int32_t>(mslots_.size()); ++i) tot += slot_kv_resident_bytes(i);
    return tot;
#else
    return 0;
#endif
  }
  [[nodiscard]] size_t total_kv_reserved_bytes() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    size_t tot = 0;
    for (int32_t i = 0; i < static_cast<int32_t>(slots_.size()); ++i) tot += slot_kv_reserved_bytes(i);
    return tot;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    size_t tot = 0;
    for (int32_t i = 0; i < static_cast<int32_t>(mslots_.size()); ++i) tot += slot_kv_reserved_bytes(i);
    return tot;
#else
    return 0;
#endif
  }
  [[nodiscard]] size_t total_gdp_resident_bytes() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    size_t tot = 0;
    for (int32_t i = 0; i < static_cast<int32_t>(slots_.size()); ++i) tot += slot_gdp_resident_bytes(i);
    return tot;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    size_t tot = 0;
    for (int32_t i = 0; i < static_cast<int32_t>(mslots_.size()); ++i) tot += slot_gdp_resident_bytes(i);
    return tot;
#else
    return 0;
#endif
  }
  [[nodiscard]] size_t elastic_kv_resident_bytes() const noexcept {
    return total_kv_resident_bytes();
  }
  [[nodiscard]] size_t elastic_kv_reserved_bytes() const noexcept {
    return total_kv_reserved_bytes();
  }

  bool init(const NemoChonkInitOptions& opts, std::string& err) {
    (void)err;
    shutdown();
    {
      bool dummy_idx = false;
      bool dummy_mtp = false;
      std::vector<uint8_t> dummy_hi;
      if (!parse_nemochonk_kv_blendq_spec(opts.kv_blendq, -1, dummy_idx, dummy_hi, dummy_mtp, err)) {
        return false;
      }
    }
    opts_ = opts;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    catalyst::KfdRuntimeConfig rcfg{};
    rcfg.device_ordinal = static_cast<uint32_t>(std::max(0, opts_.device_ordinal));
    rcfg.queue_ring_packets = 4096u;
    rcfg.max_wait_total_ms = 120000u;
    kfd_ = std::make_unique<catalyst::KfdRuntime>(rcfg);
    if (!kfd_->init(err)) {
      kfd_.reset();
      return false;
    }
    if (opts_.hsaco_path.empty()) {
      err = "NemoChonkInitOptions::hsaco_path is required for Catalyst-AQL";
      shutdown();
      return false;
    }
    if (!kfd_->load_hsaco_file(opts_.hsaco_path, hsaco_, err)) {
      shutdown();
      return false;
    }
    if (!resolve_kernels(err)) {
      shutdown();
      return false;
    }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (!metal_dev_.init(opts_.device_ordinal, err)) return false;
    if (!metal_mod_.load_default_directory(metal_dev_, err)) {
      shutdown();
      return false;
    }
    if (!resolve_metal_kernels(err)) {
      shutdown();
      return false;
    }
#endif
    initialized_ = true;
    return true;
  }

  bool load_model(std::string_view gguf_path, std::string& err) {
    if (!initialized_) {
      err = "NemoChonkAqlEngine::init must be called before load_model";
      return false;
    }
    try {
      if (NemoChonkFitqFolder::is_folder(gguf_path)) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
        err = "a FITQ 2.0 folder is served by the Metal backend; this backend has no output rotation yet";
        return false;
#else
        return load_from_bundle(NemoChonkFitqFolder::open(gguf_path), err);
#endif
      }
      auto bundle = HearthGgufBundle::open(std::string(gguf_path));
      return load_from_bundle(std::make_unique<HearthGgufBundle>(std::move(bundle)), err);
    } catch (const std::exception& ex) {
      err = std::string("NemoChonk load_model failed: ") + ex.what();
      return false;
    }
  }

  bool load_model_from_memory(std::vector<std::span<const uint8_t>> shards, std::string& err) {
    if (!initialized_) {
      err = "NemoChonkAqlEngine::init must be called before load_model_from_memory";
      return false;
    }
    try {
      auto bundle = HearthGgufBundle::from_memory_shards(std::move(shards));
      return load_from_bundle(std::make_unique<HearthGgufBundle>(std::move(bundle)), err);
    } catch (const std::exception& ex) {
      err = std::string("NemoChonk load_model_from_memory failed: ") + ex.what();
      return false;
    }
  }

  bool select_slot(int32_t slot) noexcept {
    if (slot < 0 || slot >= max_slots()) return false;
    active_slot_ = slot;
    return true;
  }

  void release_idx_scores_if_idle() noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (kfd_) kfd_->free_buffer(idx_scores_buf_);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    metal_dev_.free_shared(m_idx_scores_buf_);
#endif
  }

  void reset_slot(int32_t slot) {
    if (slot < 0 || slot >= max_slots()) return;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (static_cast<size_t>(slot) >= slots_.size()) return;
    auto& s = slots_[static_cast<size_t>(slot)];
    s.cur_pos = 0;
    s.mtp_pos = 0;
    s.mtp_rows = {};
    s.mtp_feed_from = 0;
    clear_slot_checkpoint(slot);
    std::fill(s.trunk_last_h.begin(), s.trunk_last_h.end(), 0.0f);
    std::fill(s.mtp_last_h.begin(), s.mtp_last_h.end(), 0.0f);
    if (kfd_ && (s.gdp_ssm_buf.size || s.gdp_conv_buf.size)) {
      invalidate_slot_baked_plans(s);
      kfd_->free_buffer(s.gdp_ssm_buf);
      kfd_->free_buffer(s.gdp_conv_buf);
    }
    if (elastic_kv_active_) {
      while (s.dsa_backed_pages > 0) {
        --s.dsa_backed_pages;
        if (n_dsa_idx_layers_ > 0) s.dsa_idx_bands.release(s.dsa_backed_pages);
        if (n_dsa_f16_layers_ > 0) s.dsa_kv_f16_bands.release(s.dsa_backed_pages);
        if (n_dsa_tq4_layers_ > 0) s.dsa_kv_tq4_bands.release(s.dsa_backed_pages);
      }
    } else {
      if (s.dsa_k_tq4_buf.cpu_ptr) std::memset(s.dsa_k_tq4_buf.cpu_ptr, 0, s.dsa_k_tq4_buf.size);
      if (s.dsa_v_tq4_buf.cpu_ptr) std::memset(s.dsa_v_tq4_buf.cpu_ptr, 0, s.dsa_v_tq4_buf.size);
      if (s.dsa_k_f16_buf.cpu_ptr) std::memset(s.dsa_k_f16_buf.cpu_ptr, 0, s.dsa_k_f16_buf.size);
      if (s.dsa_v_f16_buf.cpu_ptr) std::memset(s.dsa_v_f16_buf.cpu_ptr, 0, s.dsa_v_f16_buf.size);
      if (s.dsa_idx_k_buf.cpu_ptr) std::memset(s.dsa_idx_k_buf.cpu_ptr, 0, s.dsa_idx_k_buf.size);
    }
    bool any_active = false;
    for (const auto& sl : slots_) {
      if (sl.cur_pos > 0 || sl.dsa_backed_pages > 0 || sl.gdp_ssm_buf.size > 0) {
        any_active = true;
        break;
      }
    }
    if (!any_active && kfd_) {
      kfd_->free_buffer(idx_scores_buf_);
      kfd_->free_buffer(gdp_ssm_trace_buf_);
      kfd_->free_buffer(gdp_conv_trace_buf_);
      kfd_->free_buffer(gdp_solo_ssm_trace_bf16_buf_);
      kfd_->free_buffer(gdp_solo_conv_trace_buf_);
    }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (static_cast<size_t>(slot) >= mslots_.size()) return;
    auto& s = mslots_[static_cast<size_t>(slot)];
    s.cur_pos = 0;
    s.mtp_pos = 0;
    s.mtp_rows = {};
    s.mtp_feed_from = 0;
    clear_slot_checkpoint(slot);
    std::fill(s.trunk_last_h.begin(), s.trunk_last_h.end(), 0.0f);
    std::fill(s.mtp_last_h.begin(), s.mtp_last_h.end(), 0.0f);
    metal_dev_.free_shared(s.gdp_ssm_buf);
    metal_dev_.free_shared(s.gdp_conv_buf);
    for (auto& ch : s.kv_chunks) metal_dev_.free_shared(ch);
    s.kv_chunks.clear();
    metal_dev_.free_shared(s.chunk_ptrs_buf);
    metal_dev_.free_shared(s.chunk_f16_ptrs_buf);
    bool any_active = false;
    for (const auto& sl : mslots_) {
      if (sl.cur_pos > 0 || !sl.kv_chunks.empty() || sl.gdp_ssm_buf.size > 0) {
        any_active = true;
        break;
      }
    }
    if (!any_active) {
      metal_dev_.free_shared(m_idx_scores_buf_);
      metal_dev_.free_shared(m_gdp_ssm_trace_buf_);
      metal_dev_.free_shared(m_gdp_conv_trace_buf_);
    }
#else
    if (static_cast<size_t>(slot) >= host_slots_.size()) return;
    auto& s = host_slots_[static_cast<size_t>(slot)];
    s.cur_pos = 0;
    s.mtp_pos = 0;
    s.mtp_rows = {};
    s.mtp_feed_from = 0;
    clear_slot_checkpoint(slot);
    for (auto& v : s.gdp_ssm) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : s.gdp_conv) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : s.dsa_k) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : s.dsa_v) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : s.dsa_idx_k) std::fill(v.begin(), v.end(), 0.0f);
    std::fill(s.trunk_last_h.begin(), s.trunk_last_h.end(), 0.0f);
    std::fill(s.mtp_last_h.begin(), s.mtp_last_h.end(), 0.0f);
#endif
  }

  void reset_state() {
    reset_slot(active_slot_);
  }

  void shutdown() {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (kfd_) {
      for (auto& s : weight_slabs_) kfd_->free_buffer(s);
      weight_slabs_.clear();
      for (auto& sl : slots_) {
        invalidate_slot_baked_plans(sl, /*free_ka=*/true);
        kfd_->free_buffer(sl.gdp_ssm_buf);
        kfd_->free_buffer(sl.gdp_conv_buf);
        sl.dsa_idx_bands.shutdown();
        sl.dsa_kv_f16_bands.shutdown();
        sl.dsa_kv_tq4_bands.shutdown();
        sl.dsa_backed_pages = 0;
        kfd_->free_buffer(sl.dsa_k_tq4_buf);
        kfd_->free_buffer(sl.dsa_v_tq4_buf);
        kfd_->free_buffer(sl.dsa_k_f16_buf);
        kfd_->free_buffer(sl.dsa_v_f16_buf);
        kfd_->free_buffer(sl.dsa_idx_k_buf);
      }
      slots_.clear();
      kfd_->free_buffer(gdp_ssm_trace_buf_);
      kfd_->free_buffer(gdp_conv_trace_buf_);
      kfd_->free_buffer(gdp_solo_ssm_trace_bf16_buf_);
      kfd_->free_buffer(gdp_solo_conv_trace_buf_);
      kfd_->free_buffer(slots_trace_ssm_buf_);
      kfd_->free_buffer(slots_trace_conv_buf_);
      kfd_->free_buffer(slots_keep_buf_);
      kfd_->free_buffer(sl_weights_buf_);
      kfd_->free_buffer(sl_scratch_buf_);
      sl_ready_ = false;
      sl_layout_ = {};
      slots_trace_cap_b_ = 0;
      slots_trace_cap_wm1_ = 0;
      kfd_->free_buffer(solospec_lora_slab_);
      kfd_->free_buffer(mtp_lora_slab_);
      kfd_->free_buffer(mtp_override_slab_);
      mtp_lora_layer_ = {};
      mtp_lora_loaded_ = false;
      mtp_override_loaded_ = false;
      orig_mtp_block_saved_ = false;
      orig_mtp_block_ = {};
      kfd_->free_buffer(vis_weights_slab_);
      kfd_->free_buffer(vis_scratch_slab_);
      kfd_->free_buffer(vis_scatter_buf_);
      kfd_->free_buffer(vis_scatter_rows_buf_);
      vis_loaded_ = false;
      vis_weights_ = {};
      vis_scratch_layout_ = {};
      dev_output_w_q8_ = {};
      dev_mtp_d2t_va_ = 0;
      draft_head_shadow_bytes_ = 0u;
      dev_lora_layers_.clear();
      host_token_embd_ = nullptr;
      dsa_kv_pages_ = 0;
      elastic_kv_active_ = false;
      kfd_->free_buffer(idx_scores_buf_);
      kfd_->free_buffer(scratch_buf_);
      kfd_->free_buffer(logits_buf_);
      kfd_->free_buffer(kernarg_buf_);
      kfd_->unload_hsaco(hsaco_);
      kfd_->shutdown();
      kfd_.reset();
    }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    release_reading_helpers();
    for (auto& s : m_weight_slabs_) metal_dev_.free_shared(s);
    m_weight_slabs_.clear();
    for (auto& sl : mslots_) {
      metal_dev_.free_shared(sl.gdp_ssm_buf);
      metal_dev_.free_shared(sl.gdp_conv_buf);
      for (auto& ch : sl.kv_chunks) metal_dev_.free_shared(ch);
      sl.kv_chunks.clear();
      metal_dev_.free_shared(sl.chunk_ptrs_buf);
      metal_dev_.free_shared(sl.chunk_f16_ptrs_buf);
    }
    mslots_.clear();
      metal_dev_.free_shared(m_gdp_ssm_trace_buf_);
      metal_dev_.free_shared(m_gdp_conv_trace_buf_);
      metal_dev_.free_shared(m_solospec_lora_slab_);
      mtp_lora_loaded_ = false;
      m_lora_layers_.clear();
      m_host_token_embd_ = nullptr;
      metal_dev_.free_shared(m_idx_scores_buf_);
    metal_dev_.free_shared(m_vis_weights_slab_);
    metal_dev_.free_shared(m_vis_scratch_slab_);
    metal_dev_.free_shared(m_vis_scatter_buf_);
    metal_dev_.free_shared(m_vis_scatter_rows_buf_);
    m_vis_loaded_ = false;
    m_vis_weights_ = {};
    m_vis_scratch_layout_ = {};
    metal_dev_.free_shared(m_scratch_buf_);
    metal_dev_.free_shared(m_logits_buf_);
    metal_mod_.unload();
    metal_dev_.shutdown();
    metal_elastic_kv_active_ = false;
#else
    host_slots_.clear();
    host_bundle_.reset();
#endif
    active_slot_ = 0;
    model_loaded_ = false;
    initialized_ = false;
    mtp_draft_vocab_.clear();
    mtp_draft_vocab_active_ = false;
    draft_head_shadow_bytes_ = 0u;
    n_trunk_dsa_layers_ = 0;
    n_dsa_tq4_layers_ = 0;
    n_dsa_f16_layers_ = 0;
    n_trunk_dsa_tq4_layers_ = 0;
    n_trunk_dsa_f16_layers_ = 0;
    n_trunk_dsa_promoted_ = 0;
    blendq_idx_f16_ = false;
    blendq_mtp_f16_ = false;
    n_mtp_dsa_layers_ = 0;
    dsa_layer_is_tq4_.clear();
    dsa_pool_idx_.clear();
  }

  // Convenience prefill: runs all prompt tokens through trunk, returns next greedy token
  // (and optional full logits). With warm_mtp the drafter gets look-back rows for the last
  // `opts_.warm_mtp_max_tokens` places of the prompt that ends with these tokens.
  bool prefill(
      std::span<const int32_t> tokens,
      int32_t& out_next_tok,
      std::vector<float>* out_last_logits,
      bool warm_mtp,
      std::string& err) {
    return prefill_impl(tokens, nullptr, out_next_tok, out_last_logits, warm_mtp, err);
  }

  bool prefill_multimodal(
      std::span<const int32_t> tokens,
      const VisionScatterView& vis,
      int32_t& out_next_tok,
      std::vector<float>* out_last_logits,
      bool warm_mtp,
      std::string& err) {
    return prefill_impl(tokens, &vis, out_next_tok, out_last_logits, warm_mtp, err);
  }

  bool prefill_impl(
      std::span<const int32_t> tokens,
      const VisionScatterView* vis,
      int32_t& out_next_tok,
      std::vector<float>* out_last_logits,
      bool warm_mtp,
      std::string& err) {
    if (tokens.empty()) {
      err = "NemoChonk prefill requires at least 1 token";
      return false;
    }
    expect_prompt_end(active_slot_, active_pos() + static_cast<int32_t>(tokens.size()), warm_mtp);
    std::vector<int32_t> argmax;
    if (!forward_trunk_fed(tokens, vis, 1, argmax, out_last_logits, err)) return false;
    out_next_tok = argmax[0];
    return true;
  }

  // Look-back rows still to be written. Row m of blk.N is made from the token of place m+1 and the trunk's
  // hidden state of place m, the same pair the drafter was trained on.
  struct MtpRowFeed {
    std::vector<int32_t> slot, pos, tok;
    std::vector<float> h;  // [rows, dim]
  };

  // `toks` stand for good at places base.. of the slot; h[i] is the trunk's hidden state of place base+i and
  // h_before that of place base-1. Gathers every row they complete that the look-back does not hold yet.
  void gather_mtp_rows(MtpRowFeed& feed, int32_t slot, int32_t base, std::span<const int32_t> toks,
                       const float* h, const float* h_before) {
    const auto* sl = slot_state(slot);
    if (!sl || !has_mtp() || !opts_.mtp_lookback) return;
    const size_t D = static_cast<size_t>(arch_.dim);
    for (size_t i = 0; i < toks.size(); ++i) {
      const int32_t m = base - 1 + static_cast<int32_t>(i);
      const float* src = (i == 0) ? h_before : h + (i - 1) * D;
      if (m < sl->mtp_feed_from || sl->mtp_rows.holds(m) || !src) continue;
      feed.slot.push_back(slot);
      feed.pos.push_back(m);
      feed.tok.push_back(toks[i]);
      feed.h.insert(feed.h.end(), src, src + D);
    }
  }

  bool write_mtp_rows(const MtpRowFeed& feed, std::string& err) {
    if (feed.pos.empty()) return true;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (!write_mtp_rows_aql(feed, err)) return false;
#else
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (!mtp_lora_loaded_) {
      if (!write_mtp_rows_metal(feed, err)) return false;
      for (size_t i = 0; i < feed.pos.size(); ++i) slot_state(feed.slot[i])->mtp_rows.wrote(feed.pos[i]);
      return true;
    }
#endif
    const int32_t prev = active_slot_;
    bool ok = true;
    for (size_t i = 0; ok && i < feed.pos.size(); ++i) {
      int32_t unused = 0;
      select_slot(feed.slot[i]);
      ok = forward_mtp_one_ext(feed.tok[i], feed.pos[i],
                               feed.h.data() + i * static_cast<size_t>(arch_.dim),
                               /*compute_logits=*/false, unused, err);
    }
    select_slot(prev);
    if (!ok) return false;
#endif
    for (size_t i = 0; i < feed.pos.size(); ++i) slot_state(feed.slot[i])->mtp_rows.wrote(feed.pos[i]);
    return true;
  }

  // The first tokens of a verify pass at base_pos stand. The rows the drafter wrote while guessing past base_pos
  // came from its own hidden states: they are void, and each kept token gets its row from the trunk's.
  void gather_kept_rows(MtpRowFeed& feed, int32_t slot, int32_t base_pos, std::span<const int32_t> kept,
                        const float* verify_h) {
    if (auto* sl = slot_state(slot)) sl->mtp_rows.cut(base_pos);
    gather_mtp_rows(feed, slot, base_pos, kept, verify_h, nullptr);
  }

  // Hidden states of the last trunk pass, row by row, as the drafter takes them.
  [[nodiscard]] const float* last_pass_h() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return reinterpret_cast<const float*>(scratch_buf_.cpu_bytes() + sc_.norm1_f32_off);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return reinterpret_cast<const float*>(m_scratch_buf_.host_bytes() + sc_.norm1_f32_off);
#else
    return host_slots_[static_cast<size_t>(active_slot_)].tree_h_trace.data();
#endif
  }

  // One trunk pass over tokens that stand for good, with the look-back rows they complete.
  bool forward_trunk_fed(
      std::span<const int32_t> tokens,
      const VisionScatterView* vis,
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_last_logits,
      std::string& err) {
    auto* sl = slot_state(active_slot_);
    const int32_t base = active_pos();
    const int32_t N = static_cast<int32_t>(tokens.size());
    const bool feed_on = sl && has_mtp() && opts_.mtp_lookback && base + N - 2 >= sl->mtp_feed_from;
    std::vector<float> h_before, all_h;
    if (feed_on) {
      sl->mtp_rows.cut(base - 1);
      if (base > 0) h_before = sl->trunk_last_h;
    }
    if (!forward_trunk_impl(tokens, n_logit_rows, out_argmax, out_last_logits,
                            (feed_on && N > 1) ? &all_h : nullptr, err, nullptr, vis)) {
      return false;
    }
    set_active_mtp_pos(std::max(0, active_pos() - 1));
    if (!feed_on) return true;
    MtpRowFeed feed;
    gather_mtp_rows(feed, active_slot_, base, tokens, all_h.data(), h_before.empty() ? nullptr : h_before.data());
    return write_mtp_rows(feed, err);
  }

  // Run M tokens through the 40-block trunk starting at cur_pos_, updating KV & GDP state.
  // Advances cur_pos_ by M. Populates last_hidden_f32 [M, D] (post-output_norm for MTP!)
  // and computes logits + argmax for the last `n_logit_rows` tokens (1 for prefill, M for verify).
  bool forward_trunk(
      std::span<const int32_t> tokens,
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_last_logits,
      std::string& err) {
    return forward_trunk_fed(tokens, nullptr, n_logit_rows, out_argmax, out_last_logits, err);
  }

  bool forward_trunk_multimodal(
      std::span<const int32_t> tokens,
      const VisionScatterView& vis,
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_last_logits,
      std::string& err) {
    return forward_trunk_fed(tokens, &vis, n_logit_rows, out_argmax, out_last_logits, err);
  }

  static void slice_vision_scatter(
      const VisionScatterView& vis,
      int32_t off,
      int32_t chunk,
      int32_t D,
      std::vector<int32_t>& out_rows,
      std::vector<float>& out_embeds,
      VisionScatterView& out_view) {
    out_rows.clear();
    out_embeds.clear();
    out_view = VisionScatterView{};
    if (!vis.host_embeds || !vis.local_rows || vis.n_rows <= 0 || chunk <= 0) return;
    for (int32_t i = 0; i < vis.n_rows; ++i) {
      const int32_t r = vis.local_rows[i];
      if (r >= off && r < off + chunk) {
        out_rows.push_back(r - off);
        const float* sp = vis.host_embeds + static_cast<size_t>(i) * static_cast<size_t>(D);
        out_embeds.insert(out_embeds.end(), sp, sp + D);
      }
    }
    if (!out_rows.empty()) {
      out_view.host_embeds = out_embeds.data();
      out_view.local_rows = out_rows.data();
      out_view.n_rows = static_cast<int32_t>(out_rows.size());
    }
  }

  bool forward_trunk_impl(
      std::span<const int32_t> tokens,
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_last_logits,
      std::vector<float>* out_all_h,
      std::string& err,
      std::vector<std::vector<float>>* out_all_logits = nullptr,
      const VisionScatterView* vis_scatter = nullptr) {
    if (!model_loaded_) {
      err = "NemoChonk model not loaded";
      return false;
    }
    const int32_t M = static_cast<int32_t>(tokens.size());
    if (M <= 0) return true;
    if (active_pos() + M > opts_.max_ctx) {
      err = "NemoChonk context length exceeded max_ctx";
      return false;
    }
    if (n_logit_rows < 0 || n_logit_rows > M) n_logit_rows = 1;
    if (out_all_h) {
      out_all_h->clear();
      out_all_h->reserve(static_cast<size_t>(M) * arch_.dim);
    }

    // Chunk large prefills to opts_.max_batch
    if (M > opts_.max_batch) {
      if (out_all_logits && n_logit_rows > opts_.max_batch) {
        err = "out_all_logits does not support n_logit_rows > max_batch";
        return false;
      }
      int32_t off = 0;
      std::vector<int32_t> chunk_vrows;
      std::vector<float> chunk_vembeds;
      while (off < M) {
        const int32_t chunk = std::min(opts_.max_batch, M - off);
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
        if (const int32_t next = std::min(opts_.max_batch, M - off - chunk);
            next > 0 && !(vis_scatter && vis_scatter->n_rows > 0) && reading_paired(chunk, next)) {
          const bool last = (off + chunk + next == M);
          if (!forward_pair_metal(tokens.subspan(static_cast<size_t>(off), static_cast<size_t>(chunk + next)), chunk,
                                  last ? std::min(n_logit_rows, next) : 0, out_argmax, last ? out_last_logits : nullptr,
                                  out_all_h, last ? out_all_logits : nullptr, err)) {
            return false;
          }
          off += chunk + next;
          continue;
        }
#endif
        const bool is_last = (off + chunk == M);
        const int32_t lr = is_last ? std::min(n_logit_rows, chunk) : 0;
        VisionScatterView cview{};
        const VisionScatterView* cview_ptr = nullptr;
        if (vis_scatter && vis_scatter->n_rows > 0) {
          slice_vision_scatter(*vis_scatter, off, chunk, arch_.dim, chunk_vrows, chunk_vembeds, cview);
          if (cview.n_rows > 0) cview_ptr = &cview;
        }
        if (!forward_trunk_chunk(tokens.subspan(static_cast<size_t>(off), static_cast<size_t>(chunk)),
                                 lr, out_argmax, is_last ? out_last_logits : nullptr, out_all_h, err,
                                 is_last ? out_all_logits : nullptr, cview_ptr)) {
          return false;
        }
        off += chunk;
      }
      return true;
    }
    return forward_trunk_chunk(tokens, n_logit_rows, out_argmax, out_last_logits, out_all_h, err,
                               out_all_logits, vis_scatter);
  }

  // SoloSpec + Tree Verification + Draft Block + Token Embed + MTP Composition APIs
  [[nodiscard]] bool has_solospec_adapter() const noexcept { return solospec_adapter_loaded_; }
  [[nodiscard]] bool has_solospec_litetree() const noexcept { return solospec_litetree_loaded_; }
  [[nodiscard]] bool has_mtp_lora() const noexcept { return mtp_lora_loaded_; }
  [[nodiscard]] bool has_mtp_override() const noexcept { return mtp_override_loaded_; }
  [[nodiscard]] const solospec::SoloSpecConfig& solospec_config() const noexcept {
    return solospec_config_;
  }
  [[nodiscard]] const solospec::SoloSpecLiteTreeHead* solospec_litetree() const noexcept {
    return solospec_litetree_loaded_ ? &solospec_litetree_ : nullptr;
  }

  bool set_solospec_overrides(
      std::optional<int32_t> draft_shared_experts,
      std::optional<float> draft_shared_eta,
      std::optional<int32_t> block_size,
      std::optional<int32_t> verify_nodes,
      std::string& err) {
    solospec::SoloSpecConfig next = solospec_config_;
    if (draft_shared_experts) next.draft_shared_experts = *draft_shared_experts;
    if (draft_shared_eta) next.draft_shared_eta = *draft_shared_eta;
    if (block_size) next.block_size = *block_size;
    if (verify_nodes) next.verify_nodes = *verify_nodes;
    if (!next.valid()) {
      err = "invalid SoloSpec override parameters";
      return false;
    }
    solospec_config_ = std::move(next);
    return true;
  }

  bool load_solospec_litetree(const solospec::SoloSpecLiteTreeHead& head, std::string& err) {
    if (!head.loaded) {
      err = "SoloSpecLiteTreeHead is not loaded";
      return false;
    }
    solospec_litetree_ = head;
    solospec_litetree_loaded_ = true;
    return true;
  }

  // The SoloSpec draft block's attention kernel holds 16 heads and has no bands.
  bool solospec_heads_fit(std::string& err) const {
    if (arch_.n_heads <= 16) return true;
    err = "SoloSpec: n_heads " + std::to_string(arch_.n_heads) +
          " exceeds the 16 heads the draft block's attention kernel computes";
    return false;
  }

  bool load_solospec_adapter(const solospec::SoloSpecAdapter& adapter, std::string& err) {
    if (!model_loaded_) {
      err = "NemoChonk model must be loaded before load_solospec_adapter";
      return false;
    }
    if (!adapter.config.valid()) {
      err = "invalid SoloSpecConfig in SoloSpecAdapter";
      return false;
    }
    if (!solospec_heads_fit(err)) return false;
    if (!adapter.config.validate_draft_layer_ids(arch_.n_blocks, err)) {
      return false;
    }
    solospec_config_ = adapter.config;
    if (solospec_config_.draft_layer_ids.empty()) {
      solospec_config_.draft_layer_ids.resize(static_cast<size_t>(arch_.n_blocks));
      for (int32_t b = 0; b < arch_.n_blocks; ++b) {
        solospec_config_.draft_layer_ids[static_cast<size_t>(b)] = b;
      }
    }
    solospec_lora_host_ = adapter.layers;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (!upload_solospec_lora_aql(adapter, err)) return false;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (!upload_solospec_lora_metal(adapter, err)) return false;
#endif
    solospec_adapter_loaded_ = true;
    opts_.enable_solospec = true;
    return true;
  }

  bool load_mtp_lora(const solospec::SoloSpecAdapter& adapter, std::string& err) {
    if (!model_loaded_) {
      err = "NemoChonk model must be loaded before load_mtp_lora";
      return false;
    }
    if (!has_mtp()) {
      err = "NemoChonk model has no built-in MTP block (blk." + std::to_string(arch_.n_blocks) + ")";
      return false;
    }
    const size_t mtp_phys = static_cast<size_t>(arch_.n_blocks);
    if (mtp_phys >= adapter.layers.size()) {
      err = "MTP LoRA adapter missing layer index " + std::to_string(mtp_phys);
      return false;
    }
    bool any_site = false;
    for (size_t pi = 0; pi < solospec::kLoraTargetProjCount; ++pi) {
      if (adapter.layers[mtp_phys].projs[pi].complete()) {
        any_site = true;
        break;
      }
    }
    if (!any_site) {
      err = "MTP LoRA adapter has no complete projection weights at blk." + std::to_string(mtp_phys);
      return false;
    }
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    for (auto& sl : slots_) invalidate_slot_baked_plans(sl);
    if (!upload_single_lora_layer_aql(adapter.layers[mtp_phys], mtp_lora_slab_, mtp_lora_layer_, err)) {
      return false;
    }
    mtp_lora_loaded_ = true;
    return true;
#else
    err = "load_mtp_lora currently requires Catalyst-AQL";
    return false;
#endif
  }

  void clear_mtp_lora() noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    for (auto& sl : slots_) invalidate_slot_baked_plans(sl);
    if (kfd_) kfd_->free_buffer(mtp_lora_slab_);
    mtp_lora_layer_ = {};
#endif
    mtp_lora_loaded_ = false;
  }

  // Zero-overhead blk.N MTP weight override loader (re-quantizes once at startup into existing Q8Soa/BF16/F32 layout).
  bool load_mtp_override_safetensors(const std::string& path, std::string& err) {
    if (!model_loaded_) {
      err = "NemoChonk model must be loaded before load_mtp_override_safetensors";
      return false;
    }
    if (!has_mtp()) {
      err = "NemoChonk model has no built-in MTP block (blk." + std::to_string(arch_.n_blocks) + ")";
      return false;
    }
    solospec::SafetensorsView st{};
    if (!solospec::SafetensorsView::open(path, st, err)) return false;
    const auto& meta = st.metadata();
    if (auto it = meta.find("format"); it == meta.end() || it->second != "blk_mtp_override_v1") {
      const std::string got = (it == meta.end()) ? "<missing>" : it->second;
      err = "unexpected MTP override metadata.format: '" + got + "' (expected blk_mtp_override_v1)";
      return false;
    }
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    const size_t mtp_idx = static_cast<size_t>(arch_.n_blocks);
    if (mtp_idx >= dev_blocks_.size()) {
      err = "MTP dev_block missing";
      return false;
    }
    if (!orig_mtp_block_saved_) {
      orig_mtp_block_ = dev_blocks_[mtp_idx];
      orig_mtp_block_saved_ = true;
    }
    DevBlock next_db = orig_mtp_block_;
    const std::string p = "blk." + std::to_string(arch_.n_blocks) + ".";
    auto find_any = [&](std::initializer_list<std::string> names) -> const solospec::SafetensorsTensorView* {
      for (const auto& n : names) {
        if (const auto* tv = st.find_tensor(n)) return tv;
      }
      return nullptr;
    };
    struct MatBind {
      const solospec::SafetensorsTensorView* tv = nullptr;
      DevMatrix* dst = nullptr;
      int32_t rows = 0;
      int32_t cols = 0;
      size_t qs_off = 0;
      size_t sc_off = 0;
      size_t bf16_off = 0;
    };
    struct VecBind {
      const solospec::SafetensorsTensorView* tv = nullptr;
      uint64_t* dst = nullptr;
      int32_t len = 0;
      size_t off = 0;
    };
    std::vector<MatBind> mats;
    std::vector<VecBind> vecs;
    const int32_t D = arch_.dim;
    const int32_t L = arch_.moe_latent_dim;
    const int32_t qdim = arch_.n_heads * arch_.head_dim;
    auto push_mat = [&](const solospec::SafetensorsTensorView* tv, DevMatrix& mat) -> bool {
      if (!tv || mat.kind == MatKind::None) return true;
      if (tv->shape.size() != 2 ||
          static_cast<int32_t>(tv->shape[0]) != mat.rows ||
          static_cast<int32_t>(tv->shape[1]) != mat.cols) {
        err = "MTP override matrix shape mismatch for '" + tv->name + "'";
        return false;
      }
      if (!solospec::safetensors_to_lora_dtype(tv->dtype)) {
        err = "MTP override unsupported dtype for '" + tv->name + "'";
        return false;
      }
      if (mat.kind == MatKind::Q8Soa && (mat.cols % 32) != 0) {
        err = "MTP override Q8Soa matrix cols not divisible by 32: '" + tv->name + "'";
        return false;
      }
      mats.push_back(MatBind{tv, &mat, mat.rows, mat.cols, 0, 0, 0});
      return true;
    };
    auto push_vec = [&](const solospec::SafetensorsTensorView* tv, uint64_t& va, int32_t expected_len) -> bool {
      if (!tv || va == 0 || expected_len <= 0) return true;
      if (tv->shape.size() != 1 || static_cast<int32_t>(tv->shape[0]) != expected_len) {
        err = "MTP override norm shape mismatch for '" + tv->name + "'";
        return false;
      }
      if (!solospec::safetensors_to_lora_dtype(tv->dtype)) {
        err = "MTP override unsupported norm dtype for '" + tv->name + "'";
        return false;
      }
      vecs.push_back(VecBind{tv, &va, expected_len, 0});
      return true;
    };
    if (!push_mat(st.find_tensor(p + "nextn.eh_proj.weight"), next_db.nextn_eh_proj) ||
        !push_mat(st.find_tensor(p + "attn_q.weight"), next_db.attn_q) ||
        !push_mat(st.find_tensor(p + "attn_k.weight"), next_db.attn_k) ||
        !push_mat(st.find_tensor(p + "attn_v.weight"), next_db.attn_v) ||
        !push_mat(find_any({p + "attn_output.weight", p + "ssm_out.weight"}), next_db.attn_out) ||
        !push_mat(st.find_tensor(p + "ffn_up_shexp.weight"), next_db.ffn_up_shexp) ||
        !push_mat(st.find_tensor(p + "ffn_down_shexp.weight"), next_db.ffn_down_shexp) ||
        !push_mat(st.find_tensor(p + "ffn_latent_down.weight"), next_db.ffn_latent_down) ||
        !push_mat(st.find_tensor(p + "ffn_latent_up.weight"), next_db.ffn_latent_up) ||
        !push_mat(st.find_tensor(p + "ffn_gate_inp.weight"), next_db.ffn_gate_inp) ||
        !push_vec(st.find_tensor(p + "nextn.enorm.weight"), next_db.nextn_enorm, D) ||
        !push_vec(st.find_tensor(p + "nextn.hnorm.weight"), next_db.nextn_hnorm, D) ||
        !push_vec(st.find_tensor(p + "nextn.shared_head_norm.weight"), next_db.nextn_shared_head_norm, D) ||
        !push_vec(st.find_tensor(p + "attn_norm.weight"), next_db.attn_norm, D) ||
        !push_vec(st.find_tensor(p + "ffn_norm.weight"), next_db.ffn_norm, D) ||
        !push_vec(find_any({p + "ffn_pre_exp_norm.weight", p + "ffn_shexp_norm.weight"}),
                  next_db.ffn_pre_exp_norm, D) ||
        !push_vec(find_any({p + "ffn_routed_norm.weight", p + "ffn_latent_norm.weight"}),
                  next_db.ffn_routed_norm, L) ||
        !push_vec(find_any({p + "exp_probs_b.bias", p + "ffn_exp_probs_b.bias",
                            p + "exp_probs_b", p + "ffn_exp_probs_b"}),
                  next_db.ffn_exp_probs_b, arch_.n_experts)) {
      return false;
    }
    (void)qdim;
    if (mats.empty() && vecs.empty()) {
      err = "MTP override safetensors contained no matching " + p + "* tensors";
      return false;
    }
    size_t total_bytes = 0;
    for (auto& mb : mats) {
      total_bytes = align_up(total_bytes, 256u);
      mb.qs_off = total_bytes;
      const size_t n_el = static_cast<size_t>(mb.rows) * static_cast<size_t>(mb.cols);
      if (mb.dst->kind == MatKind::Q8Soa) {
        const size_t nblk = static_cast<size_t>(mb.cols) / 32u;
        const size_t sc_stride = align_up(nblk, 16u);
        mb.dst->sc_stride = static_cast<int32_t>(sc_stride);
        total_bytes += n_el;
        total_bytes = align_up(total_bytes, 256u);
        mb.sc_off = total_bytes;
        total_bytes += static_cast<size_t>(mb.rows) * sc_stride * sizeof(uint16_t);
      } else if (mb.dst->kind == MatKind::BF16 || mb.dst->kind == MatKind::F16) {
        total_bytes += n_el * sizeof(uint16_t);
      } else if (mb.dst->kind == MatKind::F32) {
        total_bytes += n_el * sizeof(float);
        if (mb.dst->bf16_va != 0) {
          total_bytes = align_up(total_bytes, 256u);
          mb.bf16_off = total_bytes;
          total_bytes += n_el * sizeof(uint16_t);
        }
      }
    }
    for (auto& vb : vecs) {
      total_bytes = align_up(total_bytes, 256u);
      vb.off = total_bytes;
      total_bytes += static_cast<size_t>(vb.len) * sizeof(float);
    }
    catalyst::KfdBuffer next_slab{};
    if (!kfd_->alloc_coherent_uma(align_up(total_bytes, 4096u), 2ull << 20, next_slab, err)) {
      return false;
    }
    uint8_t* slab_cpu = next_slab.cpu_bytes();
    const uint64_t slab_va = next_slab.va;
    std::vector<float> row_f32;
    for (auto& mb : mats) {
      const auto dt = *solospec::safetensors_to_lora_dtype(mb.tv->dtype);
      row_f32.resize(static_cast<size_t>(mb.cols));
      const size_t nblk = static_cast<size_t>(mb.cols) / 32u;
      const size_t sc_stride = static_cast<size_t>(mb.dst->sc_stride);
      for (int32_t r = 0; r < mb.rows; ++r) {
        if (!solospec::decode_lora_row_f32(
                mb.tv->data, mb.tv->n_bytes(), dt, r, mb.cols, row_f32.data())) {
          kfd_->free_buffer(next_slab);
          err = "failed decoding MTP override matrix row for '" + mb.tv->name + "'";
          return false;
        }
        for (int32_t c = 0; c < mb.cols; ++c) {
          if (!std::isfinite(row_f32[static_cast<size_t>(c)])) {
            kfd_->free_buffer(next_slab);
            err = "non-finite value in MTP override matrix '" + mb.tv->name + "'";
            return false;
          }
        }
        if (mb.dst->kind == MatKind::Q8Soa) {
          auto* rq = reinterpret_cast<int8_t*>(slab_cpu + mb.qs_off) + static_cast<size_t>(r) * mb.cols;
          auto* rd = reinterpret_cast<uint16_t*>(slab_cpu + mb.sc_off) + static_cast<size_t>(r) * sc_stride;
          for (size_t b = 0; b < nblk; ++b) {
            float amax = 0.0f;
            for (size_t j = 0; j < 32u; ++j) amax = std::max(amax, std::fabs(row_f32[b * 32u + j]));
            const uint16_t dh = f32_to_f16_host(amax / 127.0f);
            const float d = f16_to_f32_host(dh);
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            rd[b] = dh;
            for (size_t j = 0; j < 32u; ++j) {
              const int32_t q = static_cast<int32_t>(std::lrintf(row_f32[b * 32u + j] * id));
              rq[b * 32u + j] = static_cast<int8_t>(std::clamp<int32_t>(q, -127, 127));
            }
          }
          if (sc_stride > nblk) std::memset(rd + nblk, 0, (sc_stride - nblk) * sizeof(uint16_t));
        } else if (mb.dst->kind == MatKind::BF16) {
          auto* dst_b = reinterpret_cast<uint16_t*>(slab_cpu + mb.qs_off) + static_cast<size_t>(r) * mb.cols;
          for (int32_t c = 0; c < mb.cols; ++c) dst_b[c] = f32_to_bf16_host(row_f32[static_cast<size_t>(c)]);
        } else if (mb.dst->kind == MatKind::F16) {
          auto* dst_h = reinterpret_cast<uint16_t*>(slab_cpu + mb.qs_off) + static_cast<size_t>(r) * mb.cols;
          for (int32_t c = 0; c < mb.cols; ++c) dst_h[c] = f32_to_f16_host(row_f32[static_cast<size_t>(c)]);
        } else if (mb.dst->kind == MatKind::F32) {
          auto* dst_f = reinterpret_cast<float*>(slab_cpu + mb.qs_off) + static_cast<size_t>(r) * mb.cols;
          std::memcpy(dst_f, row_f32.data(), static_cast<size_t>(mb.cols) * sizeof(float));
          if (mb.bf16_off != 0) {
            auto* dst_b = reinterpret_cast<uint16_t*>(slab_cpu + mb.bf16_off) + static_cast<size_t>(r) * mb.cols;
            for (int32_t c = 0; c < mb.cols; ++c) dst_b[c] = f32_to_bf16_host(row_f32[static_cast<size_t>(c)]);
          }
        }
      }
      mb.dst->va = slab_va + mb.qs_off;
      if (mb.dst->kind == MatKind::Q8Soa) mb.dst->sc_va = slab_va + mb.sc_off;
      if (mb.dst->kind == MatKind::F32 && mb.bf16_off != 0) mb.dst->bf16_va = slab_va + mb.bf16_off;
    }
    for (auto& vb : vecs) {
      const auto dt = *solospec::safetensors_to_lora_dtype(vb.tv->dtype);
      auto* dst_f = reinterpret_cast<float*>(slab_cpu + vb.off);
      if (!solospec::decode_lora_row_f32(vb.tv->data, vb.tv->n_bytes(), dt, 0, vb.len, dst_f)) {
        kfd_->free_buffer(next_slab);
        err = "failed decoding MTP override vector '" + vb.tv->name + "'";
        return false;
      }
      for (int32_t i = 0; i < vb.len; ++i) {
        if (!std::isfinite(dst_f[i])) {
          kfd_->free_buffer(next_slab);
          err = "non-finite value in MTP override vector '" + vb.tv->name + "'";
          return false;
        }
      }
      *vb.dst = slab_va + vb.off;
    }
    std::atomic_thread_fence(std::memory_order_release);
    dev_blocks_[mtp_idx] = next_db;
    for (auto& sl : slots_) invalidate_slot_baked_plans(sl);
    if (kfd_) kfd_->free_buffer(mtp_override_slab_);
    mtp_override_slab_ = std::move(next_slab);
    mtp_override_loaded_ = true;
    return true;
#else
    err = "load_mtp_override_safetensors is currently implemented for Catalyst-AQL backend";
    return false;
#endif
  }

  void clear_mtp_override() noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (orig_mtp_block_saved_ && static_cast<size_t>(arch_.n_blocks) < dev_blocks_.size()) {
      dev_blocks_[static_cast<size_t>(arch_.n_blocks)] = orig_mtp_block_;
    }
    for (auto& sl : slots_) invalidate_slot_baked_plans(sl);
    if (kfd_) kfd_->free_buffer(mtp_override_slab_);
#endif
    mtp_override_loaded_ = false;
  }

  void clear_solospec() noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (kfd_) kfd_->free_buffer(solospec_lora_slab_);
    dev_lora_layers_.clear();
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    metal_dev_.free_shared(m_solospec_lora_slab_);
    m_lora_layers_.clear();
#endif
    solospec_lora_host_.clear();
    solospec_adapter_loaded_ = false;
    solospec_litetree_loaded_ = false;
    solospec_litetree_ = {};
  }

  bool lookup_token_embedding(int32_t tok_id, std::span<float> out_f32, std::string& err) const {
    if (!model_loaded_) {
      err = "NemoChonk model not loaded";
      return false;
    }
    if (tok_id < 0 || tok_id >= arch_.vocab_size) {
      err = "token id out of range in lookup_token_embedding";
      return false;
    }
    if (static_cast<int32_t>(out_f32.size()) != arch_.dim) {
      err = "output span size mismatch in lookup_token_embedding";
      return false;
    }
    const int32_t D = arch_.dim;
    const uint8_t* raw_base = nullptr;
    int32_t fmt = 0;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    raw_base = host_token_embd_;
    fmt = embed_fmt_;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    raw_base = m_host_token_embd_;
    fmt = embed_fmt_;
#else
    raw_base = host_weights_.token_embd.data;
    fmt = (host_weights_.token_embd.format == VellumQuantFormat::Q8_0) ? 0
        : (host_weights_.token_embd.format == VellumQuantFormat::BF16) ? 1
        : (host_weights_.token_embd.format == VellumQuantFormat::F16)  ? 2 : 3;
#endif
    if (!raw_base) {
      err = "token embedding host buffer unavailable";
      return false;
    }
    if (fmt == 3) {
      const float* p = reinterpret_cast<const float*>(raw_base) + static_cast<size_t>(tok_id) * D;
      std::memcpy(out_f32.data(), p, static_cast<size_t>(D) * sizeof(float));
    } else if (fmt == 1) {
      const uint16_t* p = reinterpret_cast<const uint16_t*>(raw_base) + static_cast<size_t>(tok_id) * D;
      for (int32_t c = 0; c < D; ++c) out_f32[static_cast<size_t>(c)] = bf16_to_f32_host(p[c]);
    } else if (fmt == 2) {
      const uint16_t* p = reinterpret_cast<const uint16_t*>(raw_base) + static_cast<size_t>(tok_id) * D;
      for (int32_t c = 0; c < D; ++c) out_f32[static_cast<size_t>(c)] = f16_to_f32_host(p[c]);
    } else {
      const int32_t nblk = D / 32;
      const uint8_t* rp = raw_base + static_cast<size_t>(tok_id) * static_cast<size_t>(nblk) * 34u;
      for (int32_t b = 0; b < nblk; ++b) {
        uint16_t db = 0;
        std::memcpy(&db, rp + static_cast<size_t>(b) * 34u, 2u);
        const float d = f16_to_f32_host(db);
        for (int32_t j = 0; j < 32; ++j) {
          out_f32[static_cast<size_t>(b) * 32u + j] =
              d * static_cast<float>(static_cast<int8_t>(rp[static_cast<size_t>(b) * 34u + 2u + j]));
        }
      }
    }
    return true;
  }

  static bool embed_lookup_trampoline(
      const void* ctx, int32_t token_id, float* dst, int32_t dim) noexcept {
    if (!ctx || !dst || dim <= 0) return false;
    const auto* self = static_cast<const NemoChonkAqlEngine*>(ctx);
    std::string dummy_err;
    return self->lookup_token_embedding(
        token_id, std::span<float>(dst, static_cast<size_t>(dim)), dummy_err);
  }

  [[nodiscard]] solospec::TokenEmbedLookup make_embed_lookup() const noexcept {
    solospec::TokenEmbedLookup lk{};
    lk.read_row = &embed_lookup_trampoline;
    lk.ctx = this;
    return lk;
  }

  bool draft_mtp_tokens(
      int32_t seed_tok,
      int32_t base_pos,
      int32_t depth,
      std::vector<int32_t>& out_tokens,
      std::string& err) {
    return draft_mtp_tokens_impl(seed_tok, base_pos, depth, out_tokens, nullptr, err);
  }

  bool draft_mtp_logits(
      int32_t seed_tok,
      int32_t base_pos,
      int32_t depth,
      std::vector<int32_t>& out_tokens,
      std::vector<std::vector<float>>& out_logits,
      std::string& err) {
    return draft_mtp_tokens_impl(seed_tok, base_pos, depth, out_tokens, &out_logits, err);
  }

  bool draft_mtp_tokens_impl(
      int32_t seed_tok,
      int32_t base_pos,
      int32_t depth,
      std::vector<int32_t>& out_tokens,
      std::vector<std::vector<float>>* out_logits,
      std::string& err) {
    out_tokens.clear();
    if (out_logits) out_logits->clear();
    if (!model_loaded_) {
      err = "NemoChonk model not loaded";
      return false;
    }
    if (!has_mtp() || depth <= 0) return true;
    const int32_t d_max = std::min<int32_t>(depth, kMaxVerifyW - 1);
    if (base_pos + d_max > opts_.max_ctx) return true;
    int32_t prev_tok = seed_tok;
    int32_t m_pos = std::max(0, base_pos - 1);
    bool from_trunk_h = true;
    for (int32_t d = 0; d < d_max; ++d) {
      int32_t pred = 0;
      std::vector<float> step_lg;
      if (!forward_mtp_one(prev_tok, m_pos, from_trunk_h, pred, err, out_logits ? &step_lg : nullptr)) {
        return false;
      }
      out_tokens.push_back(pred);
      if (out_logits) out_logits->push_back(std::move(step_lg));
      prev_tok = pred;
      m_pos += 1;
      from_trunk_h = false;
    }
    return true;
  }

  bool forward_trunk_tree(
      std::span<const int32_t> tree_tokens,
      std::span<const int32_t> parent_idx,
      std::span<const uint32_t> ancestry_mask,
      std::vector<int32_t>& out_argmax,
      std::vector<std::vector<float>>& out_all_logits,
      std::vector<float>* out_all_h,
      std::string& err) {
    if (!model_loaded_) {
      err = "NemoChonk model not loaded";
      return false;
    }
    const int32_t N = static_cast<int32_t>(tree_tokens.size());
    if (N <= 0 || N > solospec::kMaxTreeNodes) {
      err = "forward_trunk_tree requires 1 <= tree_tokens.size() <= 16";
      return false;
    }
    if (static_cast<int32_t>(parent_idx.size()) != N ||
        static_cast<int32_t>(ancestry_mask.size()) != N) {
      err = "forward_trunk_tree parent_idx and ancestry_mask must match tree_tokens length";
      return false;
    }
    if (active_pos() + N > opts_.max_ctx) {
      err = "NemoChonk context length exceeded max_ctx";
      return false;
    }
    if (out_all_h) {
      out_all_h->clear();
      out_all_h->reserve(static_cast<size_t>(N) * arch_.dim);
    }
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return forward_trunk_tree_aql(tree_tokens, parent_idx, ancestry_mask, out_argmax, out_all_logits, out_all_h, err);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return forward_trunk_tree_metal(tree_tokens, parent_idx, ancestry_mask, out_argmax, out_all_logits, out_all_h, err);
#else
    return forward_trunk_tree_host(tree_tokens, parent_idx, ancestry_mask, out_argmax, out_all_logits, out_all_h, err);
#endif
  }

  // Keeps the accepted nodes of the tree that the last pass ran at base_pos. With the tree's tokens and hidden
  // states the drafter's look-back goes on over the accepted path; without them it starts again after it.
  bool commit_tree_path(
      int32_t base_pos,
      std::span<const int32_t> accept_nodes,
      std::span<const int32_t> tree_tokens,
      std::span<const float> tree_h,
      std::string& err) {
    const size_t D = static_cast<size_t>(arch_.dim);
    std::vector<int32_t> path_toks;
    std::vector<float> path_h;
    for (int32_t node : accept_nodes) {
      const size_t u = static_cast<size_t>(node);
      if (node < 0 || u >= tree_tokens.size() || (u + 1) * D > tree_h.size()) {
        err = "commit_tree_path needs a token and a hidden state for every accepted node";
        return false;
      }
      path_toks.push_back(tree_tokens[u]);
      path_h.insert(path_h.end(), tree_h.begin() + static_cast<ptrdiff_t>(u * D),
                    tree_h.begin() + static_cast<ptrdiff_t>((u + 1) * D));
    }
    auto* sl = slot_state(active_slot_);
    MtpLookback rows = sl ? sl->mtp_rows : MtpLookback{};
    const std::vector<float> h_before = (sl && base_pos > 0) ? sl->trunk_last_h : std::vector<float>{};
    if (!commit_tree_path(base_pos, accept_nodes,
                          std::span<const float>(path_h).last(accept_nodes.empty() ? 0u : D), err)) {
      return false;
    }
    set_active_mtp_pos(std::max(0, active_pos() - 1));
    rows.cut(base_pos - 1);
    sl->mtp_rows = rows;
    MtpRowFeed feed;
    gather_mtp_rows(feed, active_slot_, base_pos, path_toks, path_h.data(),
                    h_before.empty() ? nullptr : h_before.data());
    return write_mtp_rows(feed, err);
  }

  bool commit_tree_path(
      int32_t base_pos,
      std::span<const int32_t> accept_nodes,
      std::span<const float> last_accepted_h,
      std::string& err) {
    if (!model_loaded_) {
      err = "NemoChonk model not loaded";
      return false;
    }
    if (accept_nodes.empty() || static_cast<int32_t>(accept_nodes.size()) > solospec::kMaxTreeNodes) {
      err = "commit_tree_path requires 1..16 accepted node indices";
      return false;
    }
    int32_t prev = -1;
    for (int32_t idx : accept_nodes) {
      if (idx <= prev || idx >= solospec::kMaxTreeNodes) {
        err = "commit_tree_path accept_nodes must be strictly ascending in [0..15]";
        return false;
      }
      prev = idx;
    }
    if (!last_accepted_h.empty() && static_cast<int32_t>(last_accepted_h.size()) != arch_.dim) {
      err = "commit_tree_path last_accepted_h size mismatch";
      return false;
    }
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return commit_tree_path_aql(base_pos, accept_nodes, last_accepted_h, err);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return commit_tree_path_metal(base_pos, accept_nodes, last_accepted_h, err);
#else
    return commit_tree_path_host(base_pos, accept_nodes, last_accepted_h, err);
#endif
  }

  bool forward_solospec_draft(
      std::span<const float> input_embeds,
      std::span<const float> last_h,
      int32_t base_pos,
      std::vector<float>& out_block_logits,
      std::vector<float>* out_all_h,
      std::string& err) {
    if (!model_loaded_) {
      err = "NemoChonk model not loaded";
      return false;
    }
    if (!solospec_adapter_loaded_) {
      err = "SoloSpec adapter not loaded";
      return false;
    }
    if (arch_.dim <= 0 || input_embeds.empty() ||
        (input_embeds.size() % static_cast<size_t>(arch_.dim)) != 0u) {
      err = "forward_solospec_draft input_embeds size must be B * dim";
      return false;
    }
    const int32_t B = static_cast<int32_t>(input_embeds.size() / static_cast<size_t>(arch_.dim));
    if (B <= 0 || B > solospec::kMaxBlockSize || B > opts_.max_batch) {
      err = "forward_solospec_draft invalid block size B";
      return false;
    }
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return forward_solospec_draft_aql(input_embeds, last_h, base_pos, B, out_block_logits, out_all_h, err);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return forward_solospec_draft_metal(input_embeds, last_h, base_pos, B, out_block_logits, out_all_h, err);
#else
    return forward_solospec_draft_host(input_embeds, last_h, base_pos, B, out_block_logits, out_all_h, err);
#endif
  }

  // Greedy speculative decode step using built-in MTP (depth 0 = plain decode, 1..4 = MTP).
  // Takes the last accepted token `cur_tok` (not yet fed into trunk if first decode step after prefill,
  // or already fed? Convention: `cur_tok` is the token to feed into trunk at cur_pos_!).
  // Emits 1..(1+mtp_depth) greedy tokens into `emitted`.
  bool decode_greedy_step(
      int32_t cur_tok,
      int32_t mtp_depth,
      std::vector<int32_t>& emitted,
      NemoChonkStepStats& stats,
      std::string& err,
      float conf_stop = 0.0f) {
    emitted.clear();
    stats = {};
    const auto t0 = std::chrono::steady_clock::now();

    if (mtp_depth <= 0 || !has_mtp() || active_pos() + mtp_depth + 2 > opts_.max_ctx) {
      std::vector<int32_t> argmax;
      const int32_t one[1] = {cur_tok};
      if (!forward_trunk(one, 1, argmax, nullptr, err)) return false;
      emitted.push_back(argmax[0]);
      stats.tokens_emitted = 1;
      stats.wall_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
      return true;
    }

    // 1. Draft up to `mtp_depth` tokens sequentially using blk.40 (MTP) starting from last trunk hidden state.
    const int32_t D_draft = std::min<int32_t>(mtp_depth, kMaxVerifyW - 1);
    std::vector<int32_t> draft_tokens;
    draft_tokens.reserve(static_cast<size_t>(D_draft + 1));
    draft_tokens.push_back(cur_tok);

#if !(defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) && \
    !(defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
    // Host reference path keeps simple snapshot+replay rollback.
    snapshot_gdp_state();
#endif
    const int32_t base_pos = active_pos();
    auto softmax_max_prob = [](const std::vector<float>& lg) -> float {
      if (lg.empty()) return 1.0f;
      float mx = lg[0];
      for (size_t i = 1; i < lg.size(); ++i) mx = std::max(mx, lg[i]);
      double sum = 0.0;
      for (float v : lg) sum += std::exp(static_cast<double>(v - mx));
      return (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
    };

    // Feed cur_tok through MTP using last trunk hidden state (from token at base_pos - 1) -> predicts next token!
    int32_t prev_tok = cur_tok;
    int32_t m_pos = std::max(0, base_pos - 1);
    bool use_trunk_h = true;
    std::vector<float> step_lg;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (k_.mtp_step_advance != nullptr) {
      std::vector<int32_t> chained;
      if (!forward_mtp_chain_aql(cur_tok, m_pos, D_draft, chained, err, conf_stop)) return false;
      draft_tokens.insert(draft_tokens.end(), chained.begin(), chained.end());
    } else
#endif
    {
      for (int32_t d = 0; d < D_draft; ++d) {
        int32_t pred_tok = 0;
        if (!forward_mtp_one(prev_tok, m_pos, use_trunk_h, pred_tok, err,
                             (conf_stop > 0.0f) ? &step_lg : nullptr)) {
          return false;
        }
        draft_tokens.push_back(pred_tok);
        prev_tok = pred_tok;
        m_pos += 1;
        use_trunk_h = false;
        if (conf_stop > 0.0f && d + 1 < D_draft && softmax_max_prob(step_lg) < conf_stop) {
          break;
        }
      }
    }
    const int32_t eff_draft = static_cast<int32_t>(draft_tokens.size()) - 1;
    stats.mtp_proposed = eff_draft;

    // 2. Verify all (1 + eff_draft) tokens in ONE batched trunk forward pass (pre-baked AQL ring + per-token GDP trace!).
    std::vector<int32_t> verify_argmax;
    if (!forward_trunk_impl(draft_tokens, eff_draft + 1, verify_argmax, nullptr, nullptr, err)) {
      return false;
    }

    // 3. Greedy acceptance check
    int32_t n_acc = 0;
    for (int32_t d = 0; d < eff_draft; ++d) {
      if (verify_argmax[static_cast<size_t>(d)] == draft_tokens[static_cast<size_t>(d + 1)]) {
        emitted.push_back(draft_tokens[static_cast<size_t>(d + 1)]);
        n_acc++;
      } else {
        emitted.push_back(verify_argmax[static_cast<size_t>(d)]);
        break;
      }
    }
    if (n_acc == eff_draft) {
      // All drafts accepted — also emit the bonus token from the last verified position!
      emitted.push_back(verify_argmax[static_cast<size_t>(eff_draft)]);
    }

    // 4. Reconcile exact state:
    // Zero-replay GPU rollback: restore per-token traced GDP state for slot (n_keep - 1),
    // copy post-output_norm hidden state row (n_keep - 1) into trunk_last_h, and rewind cur_pos!
    const int32_t n_keep = 1 + n_acc;
    if (n_keep < eff_draft + 1) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      auto& sl = slots_[static_cast<size_t>(active_slot_)];
      if (!restore_gdp_from_solo_bf16_trace(sl, n_keep - 1, err)) return false;
      const int32_t D = arch_.dim;
      const float* final_h_ptr =
          reinterpret_cast<const float*>(scratch_buf_.cpu_bytes() + sc_.norm1_f32_off);
      std::memcpy(sl.trunk_last_h.data(),
                  final_h_ptr + static_cast<size_t>(n_keep - 1) * D,
                  static_cast<size_t>(D) * sizeof(float));
      sl.cur_pos = base_pos + n_keep;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      auto& sl = mslots_[static_cast<size_t>(active_slot_)];
      if (!restore_gdp_from_trace_metal(sl, n_keep - 1, err)) return false;
      const int32_t D = arch_.dim;
      const float* final_h_ptr =
          reinterpret_cast<const float*>(m_scratch_buf_.host_bytes() + sc_.norm1_f32_off);
      std::memcpy(sl.trunk_last_h.data(),
                  final_h_ptr + static_cast<size_t>(n_keep - 1) * D,
                  static_cast<size_t>(D) * sizeof(float));
      sl.cur_pos = base_pos + n_keep;
#else
      restore_gdp_state();
      set_active_pos(base_pos);
      std::vector<int32_t> dummy_am;
      std::span<const int32_t> keep_span(draft_tokens.data(), static_cast<size_t>(n_keep));
      if (!forward_trunk_impl(keep_span, 0, dummy_am, nullptr, nullptr, err)) return false;
#endif
    }
    set_active_mtp_pos(std::max(0, active_pos() - 1));
    MtpRowFeed feed;
    gather_kept_rows(feed, active_slot_, base_pos,
                     std::span<const int32_t>(draft_tokens).first(static_cast<size_t>(n_keep)), last_pass_h());
    if (!write_mtp_rows(feed, err)) return false;
    stats.mtp_accepted = n_acc;
    stats.tokens_emitted = static_cast<int32_t>(emitted.size());
    stats.wall_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    return true;
  }

  static constexpr int32_t kMaxVerifyW = 5;
  static constexpr int32_t kMinpMaxCands = 1024;

  struct MinpRowData {
    int32_t count = 0;
    int32_t overflow = 0;
    int32_t best_id = 0;
    float max_logit = 0.0f;
    std::span<const int32_t> ids;
    std::span<const float> logits;
    const float* raw_full_row = nullptr;  // populated only when overflow != 0
    int32_t vocab_size = 0;
    bool is_draft_vocab = false;
  };

  [[nodiscard]] bool supports_minp_extract() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return k_.logits_minp_extract != nullptr;
#else
    return false;
#endif
  }

  [[nodiscard]] bool lm_head_shortlist_active() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return sl_ready_;
#else
    return false;
#endif
  }
  [[nodiscard]] size_t lm_head_shortlist_bytes() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return sl_ready_ ? sl_layout_.total_bytes : 0u;
#else
    return 0u;
#endif
  }
  [[nodiscard]] int32_t lm_head_shortlist_k() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return sl_ready_ ? sl_k2_ : 0;
#else
    return 0;
#endif
  }
  [[nodiscard]] const char* lm_head_shortlist_mode_name() const noexcept {
    switch (opts_.lm_head_shortlist_mode) {
      case MuseLmHeadShortlistMode::Auto: return "auto";
      case MuseLmHeadShortlistMode::OneTwoBit: return "1b2b";
      case MuseLmHeadShortlistMode::TwoBit: return "2b";
      case MuseLmHeadShortlistMode::Off: return "off";
    }
    return "off";
  }

  [[nodiscard]] bool supports_batched_mtp() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return has_mtp() && k_.gdp_step_slots_verify != nullptr && k_.gdp_restore_slots_trace != nullptr;
#else
    return false;
#endif
  }

  [[nodiscard]] bool draft_head_shadow_is_q4() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return dev_output_w_q8_.kind == MatKind::Q4Soa;
#else
    return false;
#endif
  }
  [[nodiscard]] bool draft_head_shadow_is_q8() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return dev_output_w_q8_.kind == MatKind::Q8Soa;
#else
    return false;
#endif
  }
  [[nodiscard]] size_t draft_head_shadow_bytes() const noexcept { return draft_head_shadow_bytes_; }
  [[nodiscard]] bool mtp_draft_vocab_active() const noexcept {
    return mtp_draft_vocab_active_ && !mtp_draft_vocab_.empty();
  }
  [[nodiscard]] int32_t mtp_draft_vocab_size() const noexcept {
    return mtp_draft_vocab_active() ? static_cast<int32_t>(mtp_draft_vocab_.size()) : arch_.vocab_size;
  }
  [[nodiscard]] const std::vector<int32_t>& mtp_draft_vocab_ids() const noexcept { return mtp_draft_vocab_; }
  [[nodiscard]] int32_t remap_mtp_draft_token(int32_t raw_id) const noexcept {
    if (!mtp_draft_vocab_active()) return raw_id;
    if (raw_id < 0 || static_cast<size_t>(raw_id) >= mtp_draft_vocab_.size()) return mtp_draft_vocab_[0];
    return mtp_draft_vocab_[static_cast<size_t>(raw_id)];
  }
  [[nodiscard]] bool mtp_override_is_q8() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    const size_t mtp_idx = static_cast<size_t>(arch_.n_blocks);
    if (!mtp_override_loaded_ || mtp_idx >= dev_blocks_.size()) return false;
    const auto& db = dev_blocks_[mtp_idx];
    return db.attn_q.kind == MatKind::Q8Soa && db.attn_k.kind == MatKind::Q8Soa &&
           db.attn_v.kind == MatKind::Q8Soa && db.attn_out.kind == MatKind::Q8Soa;
#else
    return false;
#endif
  }

  // Single-token native MTP (blk.40) step returning optional full vocab logits for exact rejection sampling.
  bool forward_mtp_step_one(
      int32_t tok_id,
      int32_t m_pos,
      bool from_trunk_h,
      int32_t& out_tok,
      std::vector<float>* out_logits,
      std::string& err) {
    if (!model_loaded_ || !has_mtp()) {
      err = "NemoChonk MTP not loaded";
      return false;
    }
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return forward_mtp_one_impl(tok_id, m_pos, from_trunk_h, nullptr, /*compute_logits=*/true, out_tok, err, out_logits);
#else
    return forward_mtp_one(tok_id, m_pos, from_trunk_h, out_tok, err, out_logits);
#endif
  }

  // Single-token native MTP (blk.40) step using GPU min_p extraction (zero full-vocab D2H, keeps baked plans active).
  bool forward_mtp_step_one_minp(
      int32_t tok_id,
      int32_t m_pos,
      bool from_trunk_h,
      float row_delta,
      int32_t& out_tok,
      MinpRowData& out_row,
      std::string& err) {
    if (!model_loaded_ || !has_mtp()) {
      err = "NemoChonk MTP not loaded";
      return false;
    }
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (!k_.logits_minp_extract) {
      err = "forward_mtp_step_one_minp requires k_nc_logits_minp_extract in HSACO";
      return false;
    }
    return forward_mtp_one_impl(tok_id, m_pos, from_trunk_h, nullptr, /*compute_logits=*/true,
                                out_tok, err, nullptr, &row_delta, &out_row);
#else
    (void)tok_id; (void)m_pos; (void)from_trunk_h; (void)row_delta; (void)out_tok; (void)out_row;
    err = "forward_mtp_step_one_minp requires Catalyst-AQL backend";
    return false;
#endif
  }

  bool verify_mtp_chain(
      std::span<const int32_t> tokens,
      std::vector<int32_t>& out_argmax,
      std::vector<std::vector<float>>* out_all_logits,
      std::string& err) {
    if (!model_loaded_) {
      err = "NemoChonk model not loaded";
      return false;
    }
    const int32_t M = static_cast<int32_t>(tokens.size());
    if (M < 2 || M > kMaxVerifyW) {
      err = "verify_mtp_chain requires 2..5 tokens";
      return false;
    }
    return forward_trunk_impl(tokens, M, out_argmax, nullptr, nullptr, err, out_all_logits);
  }

  // Single-slot W-token speculative verify pass using GPU min_p extraction (keeps baked plans active!).
  bool verify_mtp_chain_minp(
      std::span<const int32_t> tokens,
      std::span<const float> row_deltas,
      std::vector<int32_t>& out_argmax,
      std::vector<MinpRowData>& out_rows,
      std::string& err) {
    if (!model_loaded_) {
      err = "NemoChonk model not loaded";
      return false;
    }
    const int32_t M = static_cast<int32_t>(tokens.size());
    if (M < 2 || M > kMaxVerifyW || static_cast<int32_t>(row_deltas.size()) != M) {
      err = "verify_mtp_chain_minp invalid dimensions";
      return false;
    }
    if (active_pos() + M > opts_.max_ctx) {
      err = "NemoChonk context length exceeded max_ctx";
      return false;
    }
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (!k_.logits_minp_extract) {
      err = "verify_mtp_chain_minp requires k_nc_logits_minp_extract in HSACO";
      return false;
    }
    std::memcpy(scratch_buf_.cpu_bytes() + sc_.minp_deltas_off, row_deltas.data(),
                static_cast<size_t>(M) * sizeof(float));
    return forward_trunk_chunk_impl(tokens, M, out_argmax, nullptr, nullptr,
                                    std::span<const int32_t>{}, nullptr, false, err,
                                    nullptr, 1, nullptr, &out_rows);
#else
    (void)row_deltas; (void)out_argmax; (void)out_rows;
    err = "verify_mtp_chain_minp requires Catalyst-AQL backend";
    return false;
#endif
  }

  // Keeps the first n_keep of the `verified` tokens that the last verify pass ran at base_pos.
  bool rollback_mtp_chain(int32_t base_pos, int32_t n_keep, std::span<const int32_t> verified, std::string& err) {
    const int32_t total_verify = static_cast<int32_t>(verified.size());
    if (n_keep < 1 || n_keep > total_verify) {
      err = "rollback_mtp_chain invalid n_keep";
      return false;
    }
    if (n_keep < total_verify) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      auto& sl = slots_[static_cast<size_t>(active_slot_)];
      if (!restore_gdp_from_solo_bf16_trace(sl, n_keep - 1, err)) return false;
      const int32_t D = arch_.dim;
      const float* final_h_ptr =
          reinterpret_cast<const float*>(scratch_buf_.cpu_bytes() + sc_.norm1_f32_off);
      std::memcpy(sl.trunk_last_h.data(),
                  final_h_ptr + static_cast<size_t>(n_keep - 1) * D,
                  static_cast<size_t>(D) * sizeof(float));
      sl.cur_pos = base_pos + n_keep;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      auto& sl = mslots_[static_cast<size_t>(active_slot_)];
      if (!restore_gdp_from_trace_metal(sl, n_keep - 1, err)) return false;
      const int32_t D = arch_.dim;
      const float* final_h_ptr =
          reinterpret_cast<const float*>(m_scratch_buf_.host_bytes() + sc_.norm1_f32_off);
      std::memcpy(sl.trunk_last_h.data(),
                  final_h_ptr + static_cast<size_t>(n_keep - 1) * D,
                  static_cast<size_t>(D) * sizeof(float));
      sl.cur_pos = base_pos + n_keep;
#else
      auto& sl = host_slots_[static_cast<size_t>(active_slot_)];
      const int32_t keep_idx = n_keep - 1;
      const int32_t D = arch_.dim;
      if (keep_idx < 0 || static_cast<size_t>(keep_idx + 1) * static_cast<size_t>(D) > sl.tree_h_trace.size()) {
        err = "rollback_mtp_chain missing host-ref trace";
        return false;
      }
      for (int32_t g = 0; g < n_gdp_layers_; ++g) {
        if (static_cast<size_t>(g) >= sl.gdp_ssm_trace.size() ||
            static_cast<size_t>(keep_idx) >= sl.gdp_ssm_trace[static_cast<size_t>(g)].size()) {
          err = "rollback_mtp_chain missing host-ref GDP trace";
          return false;
        }
        sl.gdp_ssm[static_cast<size_t>(g)] = sl.gdp_ssm_trace[static_cast<size_t>(g)][static_cast<size_t>(keep_idx)];
        sl.gdp_conv[static_cast<size_t>(g)] = sl.gdp_conv_trace[static_cast<size_t>(g)][static_cast<size_t>(keep_idx)];
      }
      std::memcpy(sl.trunk_last_h.data(),
                  sl.tree_h_trace.data() + static_cast<size_t>(keep_idx) * static_cast<size_t>(D),
                  static_cast<size_t>(D) * sizeof(float));
      sl.cur_pos = base_pos + n_keep;
#endif
    }
    set_active_mtp_pos(std::max(0, active_pos() - 1));
    MtpRowFeed feed;
    gather_kept_rows(feed, active_slot_, base_pos, verified.first(static_cast<size_t>(n_keep)), last_pass_h());
    return write_mtp_rows(feed, err);
  }

  // Batched multi-slot native MTP (blk.40) draft step across B slots simultaneously.
  bool forward_mtp_slots(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> tokens,
      std::span<const int32_t> m_pos_arr,
      bool from_trunk_h,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_flat_logits,
      std::string& err) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return forward_mtp_slots_aql(slot_ids, tokens, m_pos_arr, from_trunk_h, out_argmax, out_flat_logits, nullptr, nullptr, err);
#else
    (void)slot_ids; (void)tokens; (void)m_pos_arr; (void)from_trunk_h; (void)out_argmax; (void)out_flat_logits;
    err = "forward_mtp_slots requires Catalyst-AQL backend";
    return false;
#endif
  }

  bool forward_mtp_slots_minp(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> tokens,
      std::span<const int32_t> m_pos_arr,
      bool from_trunk_h,
      std::span<const float> row_deltas,
      std::vector<int32_t>& out_argmax,
      std::vector<MinpRowData>& out_rows,
      std::string& err) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return forward_mtp_slots_aql(slot_ids, tokens, m_pos_arr, from_trunk_h, out_argmax, nullptr, &row_deltas, &out_rows, err);
#else
    (void)slot_ids; (void)tokens; (void)m_pos_arr; (void)from_trunk_h; (void)row_deltas; (void)out_argmax; (void)out_rows;
    err = "forward_mtp_slots_minp requires Catalyst-AQL backend";
    return false;
#endif
  }

  // Batched multi-slot W-token speculative verify pass (total M = B * W rows, 1 weight read!).
  bool forward_verify_slots(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> flat_tokens,
      int32_t W,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_flat_logits,
      std::string& err) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return forward_verify_slots_aql(slot_ids, flat_tokens, W, out_argmax, out_flat_logits, nullptr, nullptr, err);
#else
    (void)slot_ids; (void)flat_tokens; (void)W; (void)out_argmax; (void)out_flat_logits;
    err = "forward_verify_slots requires Catalyst-AQL backend";
    return false;
#endif
  }

  bool forward_verify_slots_minp(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> flat_tokens,
      int32_t W,
      std::span<const float> row_deltas,
      std::vector<int32_t>& out_argmax,
      std::vector<MinpRowData>& out_rows,
      std::string& err) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return forward_verify_slots_aql(slot_ids, flat_tokens, W, out_argmax, nullptr, &row_deltas, &out_rows, err);
#else
    (void)slot_ids; (void)flat_tokens; (void)W; (void)row_deltas; (void)out_argmax; (void)out_rows;
    err = "forward_verify_slots_minp requires Catalyst-AQL backend";
    return false;
#endif
  }

  // One-launch GDP trace rollback + trunk_last_h commit for batched multi-slot verify.
  bool rollback_verify_slots(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> base_pos,
      int32_t W,
      std::span<const int32_t> keep_arr,
      std::span<const int32_t> flat_tokens,
      std::string& err) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (flat_tokens.size() != slot_ids.size() * static_cast<size_t>(std::max(W, 0))) {
      err = "rollback_verify_slots needs the verified tokens";
      return false;
    }
    if (!rollback_verify_slots_aql(slot_ids, base_pos, W, keep_arr, err)) return false;
    MtpRowFeed feed;
    for (size_t i = 0; i < slot_ids.size(); ++i) {
      const size_t row0 = i * static_cast<size_t>(W);
      gather_kept_rows(feed, slot_ids[i], base_pos[i],
                       flat_tokens.subspan(row0, static_cast<size_t>(keep_arr[i])),
                       last_pass_h() + row0 * static_cast<size_t>(arch_.dim));
    }
    return write_mtp_rows(feed, err);
#else
    (void)slot_ids; (void)base_pos; (void)W; (void)keep_arr; (void)flat_tokens;
    err = "rollback_verify_slots requires Catalyst-AQL backend";
    return false;
#endif
  }

  // Batched multi-slot 1-token decode: reads ALL model weights ONCE across all B active
  // slots (mixed context lengths up to 1,048,576, elastic demand-backed KV + lazy GDP!).
  // If out_logits != nullptr, copies each row's full vocab logits for exact temperature/top_p sampling.
  bool forward_decode_slots(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> tokens,
      std::vector<int32_t>& out_argmax,
      std::vector<std::vector<float>>* out_logits,
      std::string& err) {
    if (!model_loaded_) {
      err = "NemoChonk model not loaded";
      return false;
    }
    if (slot_ids.empty() || slot_ids.size() != tokens.size()) {
      err = "forward_decode_slots requires non-empty matching slot_ids and tokens";
      return false;
    }
    const int32_t B = static_cast<int32_t>(slot_ids.size());
    if (B > max_slots()) {
      err = "forward_decode_slots batch exceeds max_slots";
      return false;
    }
    for (int32_t i = 0; i < B; ++i) {
      if (slot_ids[static_cast<size_t>(i)] < 0 || slot_ids[static_cast<size_t>(i)] >= max_slots()) {
        err = "forward_decode_slots invalid slot id";
        return false;
      }
      if (slot_pos(slot_ids[static_cast<size_t>(i)]) + 1 > opts_.max_ctx) {
        err = "NemoChonk context length exceeded max_ctx";
        return false;
      }
    }
    // No draft step wrote the row before these tokens.
    MtpRowFeed feed;
    for (size_t i = 0; i < slot_ids.size(); ++i) {
      auto* sl = slot_state(slot_ids[i]);
      sl->mtp_rows.cut(sl->cur_pos - 1);
      if (sl->cur_pos > 0) {
        gather_mtp_rows(feed, slot_ids[i], sl->cur_pos, tokens.subspan(i, 1), nullptr, sl->trunk_last_h.data());
      }
    }
    if (!write_mtp_rows(feed, err)) return false;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return forward_slots_aql(slot_ids, tokens, out_argmax, out_logits, err);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return forward_slots_metal(slot_ids, tokens, out_argmax, out_logits, err);
#else
    out_argmax.resize(static_cast<size_t>(B));
    if (out_logits) out_logits->resize(static_cast<size_t>(B));
    const int32_t prev = active_slot_;
    for (int32_t i = 0; i < B; ++i) {
      select_slot(slot_ids[static_cast<size_t>(i)]);
      std::vector<int32_t> am;
      std::vector<float> lg;
      const int32_t one[1] = {tokens[static_cast<size_t>(i)]};
      if (!forward_trunk_impl(one, 1, am, out_logits ? &lg : nullptr, nullptr, err)) {
        select_slot(prev);
        return false;
      }
      out_argmax[static_cast<size_t>(i)] = am[0];
      if (out_logits) (*out_logits)[static_cast<size_t>(i)] = std::move(lg);
      set_active_mtp_pos(std::max(0, active_pos() - 1));
    }
    select_slot(prev);
    return true;
#endif
  }

  struct MtpTeacherRowCapture {
    int32_t p0 = 0;
    int32_t n_pos = 0;
    int32_t kv_start = 0;
    int32_t kv_rows = 0;
    int32_t top_k = 64;
    double mean_topk_mass = 0.0;
    std::vector<uint16_t> trunk_h_bf16;   // [n_pos, D]
    std::vector<uint16_t> k_bf16;         // [kv_rows, kv_dim]
    std::vector<uint16_t> v_bf16;         // [kv_rows, kv_dim]
    std::vector<uint32_t> topk_ids;       // [n_pos, top_k]
    std::vector<float> topk_probs;        // [n_pos, top_k] (exact softmax prob at temp=1.0)
  };

  // Capture exact served trunk_last_h (post-output_norm), blk.40 base K/V, and top-K softmax
  // target distributions for on-policy blk.40 MTP alignment (requires FP16 KV mode).
  bool capture_mtp_teacher_row(
      std::span<const int32_t> ids,
      int32_t p0,
      int32_t n_pos,
      int32_t top_k,
      int32_t kv_pre_window,
      MtpTeacherRowCapture& out,
      std::string& err) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (!model_loaded_ || !has_mtp()) {
      err = "capture_mtp_teacher_row requires loaded NemoChonk model with MTP";
      return false;
    }
    if (use_tq4_kv()) {
      err = "capture_mtp_teacher_row requires --kv-quant fp16 for exact blk.40 KV readback";
      return false;
    }
    if (p0 < 1 || n_pos < 1 || top_k < 1 ||
        static_cast<size_t>(p0) + static_cast<size_t>(n_pos) + 1u > ids.size()) {
      err = "capture_mtp_teacher_row invalid p0/n_pos/top_k bounds";
      return false;
    }
    const int32_t D = arch_.dim;
    const int32_t V = arch_.vocab_size;
    const int32_t K = std::min(top_k, V);
    const int32_t kv_dim = arch_.n_kv_heads * arch_.head_dim;
    const int32_t cap_sup_end = p0 + n_pos;
    const int32_t kv_start = (kv_pre_window >= 0) ? std::max(0, p0 - kv_pre_window) : 0;
    const int32_t kv_end = cap_sup_end - 1;  // m_pos in [kv_start .. kv_end)
    const int32_t kv_rows = std::max(0, kv_end - kv_start);

    reset_slot(0);
    select_slot(0);

    std::vector<float> all_h(static_cast<size_t>(cap_sup_end) * static_cast<size_t>(D), 0.0f);
    std::vector<int32_t> am;
    std::vector<float> chunk_h;
    // 1. Prompt prefix [0..p0) without logits
    for (int32_t off = 0; off < p0; ) {
      const int32_t chunk = std::min(opts_.max_batch, p0 - off);
      if (!forward_trunk_impl(ids.subspan(static_cast<size_t>(off), static_cast<size_t>(chunk)),
                              0, am, nullptr, &chunk_h, err)) {
        return false;
      }
      std::memcpy(all_h.data() + static_cast<size_t>(off) * static_cast<size_t>(D),
                  chunk_h.data(), static_cast<size_t>(chunk) * static_cast<size_t>(D) * sizeof(float));
      off += chunk;
    }

    // 2. Supervised positions [p0..p0+n_pos) with full-vocab logits in bounded chunks
    out = {};
    out.p0 = p0;
    out.n_pos = n_pos;
    out.kv_start = kv_start;
    out.kv_rows = kv_rows;
    out.top_k = K;
    out.trunk_h_bf16.resize(static_cast<size_t>(n_pos) * static_cast<size_t>(D));
    out.topk_ids.resize(static_cast<size_t>(n_pos) * static_cast<size_t>(K));
    out.topk_probs.resize(static_cast<size_t>(n_pos) * static_cast<size_t>(K));
    out.k_bf16.resize(static_cast<size_t>(kv_rows) * static_cast<size_t>(kv_dim));
    out.v_bf16.resize(static_cast<size_t>(kv_rows) * static_cast<size_t>(kv_dim));

    auto f32_to_bf16_rne = [](float x) -> uint16_t {
      uint32_t u = 0;
      std::memcpy(&u, &x, 4);
      const uint32_t lsb = (u >> 16) & 1u;
      u += 0x7fffu + lsb;
      return static_cast<uint16_t>(u >> 16);
    };

    const int32_t logit_chunk = std::max(1, std::min(64, opts_.max_batch));
    std::vector<std::vector<float>> chunk_logits;
    std::vector<int32_t> idx_order(static_cast<size_t>(V));
    double mass_sum = 0.0;
    for (int32_t off = 0; off < n_pos; ) {
      const int32_t chunk = std::min(logit_chunk, n_pos - off);
      if (!forward_trunk_impl(ids.subspan(static_cast<size_t>(p0 + off), static_cast<size_t>(chunk)),
                              chunk, am, nullptr, &chunk_h, err, &chunk_logits)) {
        return false;
      }
      std::memcpy(all_h.data() + static_cast<size_t>(p0 + off) * static_cast<size_t>(D),
                  chunk_h.data(), static_cast<size_t>(chunk) * static_cast<size_t>(D) * sizeof(float));
      for (int32_t j = 0; j < chunk; ++j) {
        const int32_t local = off + j;
        const auto& lg = chunk_logits[static_cast<size_t>(j)];
        double max_z = -1e300;
        for (int32_t v = 0; v < V; ++v) {
          idx_order[static_cast<size_t>(v)] = v;
          if (static_cast<double>(lg[static_cast<size_t>(v)]) > max_z) {
            max_z = static_cast<double>(lg[static_cast<size_t>(v)]);
          }
        }
        double sum_e = 0.0;
        for (int32_t v = 0; v < V; ++v) {
          sum_e += std::exp(static_cast<double>(lg[static_cast<size_t>(v)]) - max_z);
        }
        const double inv_s = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
        std::partial_sort(
            idx_order.begin(), idx_order.begin() + K, idx_order.end(),
            [&](int32_t a, int32_t b) {
              return lg[static_cast<size_t>(a)] > lg[static_cast<size_t>(b)];
            });
        double row_mass = 0.0;
        const size_t base = static_cast<size_t>(local) * static_cast<size_t>(K);
        for (int32_t k = 0; k < K; ++k) {
          const int32_t tid = idx_order[static_cast<size_t>(k)];
          const double prob = std::exp(static_cast<double>(lg[static_cast<size_t>(tid)]) - max_z) * inv_s;
          out.topk_ids[base + static_cast<size_t>(k)] = static_cast<uint32_t>(tid);
          out.topk_probs[base + static_cast<size_t>(k)] = static_cast<float>(prob);
          row_mass += prob;
        }
        mass_sum += row_mass;
      }
      off += chunk;
    }
    out.mean_topk_mass = (n_pos > 0) ? (mass_sum / static_cast<double>(n_pos)) : 0.0;

    // 3. Store trunk_h[local] = all_h[p0 + local - 1] (exact h_in paired with ids[p0 + local] at m_pos = p0 + local - 1).
    for (int32_t local = 0; local < n_pos; ++local) {
      const float* src = all_h.data() + static_cast<size_t>(p0 + local - 1) * static_cast<size_t>(D);
      uint16_t* dst = out.trunk_h_bf16.data() + static_cast<size_t>(local) * static_cast<size_t>(D);
      for (int32_t c = 0; c < D; ++c) dst[c] = f32_to_bf16_rne(src[c]);
    }

    // 4. Populate blk.40 base K/V rows for m_pos in [kv_start .. kv_end) and read back as BF16.
    if (kv_rows > 0) {
      set_active_mtp_valid_start(kv_start);
      for (int32_t m_pos = kv_start; m_pos < kv_end; ++m_pos) {
        int32_t dummy_tok = 0;
        if (!forward_mtp_one_ext(ids[static_cast<size_t>(m_pos + 1)], m_pos,
                                 all_h.data() + static_cast<size_t>(m_pos) * static_cast<size_t>(D),
                                 /*compute_logits=*/false, dummy_tok, err)) {
          return false;
        }
      }
      std::atomic_thread_fence(std::memory_order_acquire);
      const auto& sl = slots_[0];
      const auto& db = dev_blocks_[static_cast<size_t>(arch_.n_blocks)];
      if (layer_kv_is_tq4(db.dsa_idx)) {
        err = "capture_mtp_teacher_row requires FP16 KV on blk.40 (--kv-quant fp16 or --kv-blendq mtp-f16)";
        return false;
      }
      const int32_t pi = layer_kv_pool_idx(db.dsa_idx);
      const size_t kv_rb = layer_kv_row_bytes(db.dsa_idx);
      const uint8_t* k_base = sl.dsa_k_f16_buf.cpu_bytes() + static_cast<size_t>(pi) * dsa_kv_f16_layer_bytes_;
      const uint8_t* v_base = sl.dsa_v_f16_buf.cpu_bytes() + static_cast<size_t>(pi) * dsa_kv_f16_layer_bytes_;
      for (int32_t r = 0; r < kv_rows; ++r) {
        const int32_t m_pos = kv_start + r;
        const uint16_t* kr = reinterpret_cast<const uint16_t*>(k_base + static_cast<size_t>(m_pos) * kv_rb);
        const uint16_t* vr = reinterpret_cast<const uint16_t*>(v_base + static_cast<size_t>(m_pos) * kv_rb);
        uint16_t* kd = out.k_bf16.data() + static_cast<size_t>(r) * static_cast<size_t>(kv_dim);
        uint16_t* vd = out.v_bf16.data() + static_cast<size_t>(r) * static_cast<size_t>(kv_dim);
        for (int32_t c = 0; c < kv_dim; ++c) {
          kd[c] = f32_to_bf16_rne(f16_to_f32_host(kr[c]));
          vd[c] = f32_to_bf16_rne(f16_to_f32_host(vr[c]));
        }
      }
    }
    return true;
#else
    (void)ids;
    (void)p0;
    (void)n_pos;
    (void)top_k;
    (void)kv_pre_window;
    (void)out;
    err = "capture_mtp_teacher_row requires ANNUL_HAS_CATALYST_AQL";
    return false;
#endif
  }

  // Host mirror of k_nc_mtp_step_advance (exact state machine for CPU/Metal verification of GPU conf_stop).
  static void mtp_chain_advance_step_host(
      int32_t raw_argmax,
      const std::vector<int32_t>* d2t_lut,
      const float* logits_in,
      int32_t head_v,
      float conf_stop,
      int32_t step_idx,
      int32_t D_draft,
      int32_t min_drafts,
      int32_t& stop_flag,
      int32_t& valid_count,
      int32_t& tok_out,
      int32_t* draft_chain_out) noexcept {
    if (stop_flag != 0) return;
    const bool check_before_emit = (min_drafts <= 0);
    const bool need_prob =
        (conf_stop > 0.0f && logits_in != nullptr && head_v > 0 &&
         (check_before_emit || (step_idx + 1 >= min_drafts && step_idx + 1 < D_draft)));
    float p_top1 = 1.0f;
    if (need_prob) {
      float mx = logits_in[0];
      for (int32_t i = 1; i < head_v; ++i) mx = std::max(mx, logits_in[i]);
      double sum = 0.0;
      for (int32_t i = 0; i < head_v; ++i) sum += static_cast<double>(std::exp(logits_in[i] - mx));
      p_top1 = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
    }
    const bool low_conf = need_prob && (p_top1 < conf_stop);
    const bool emit_this = !(check_before_emit && low_conf);
    if (emit_this) {
      int32_t tok = raw_argmax;
      if (d2t_lut != nullptr && !d2t_lut->empty()) {
        tok = (tok >= 0 && tok < static_cast<int32_t>(d2t_lut->size()))
                  ? (*d2t_lut)[static_cast<size_t>(tok)]
                  : (*d2t_lut)[0];
      }
      tok_out = tok;
      if (draft_chain_out) draft_chain_out[step_idx] = tok;
      valid_count = step_idx + 1;
    }
    if (low_conf) stop_flag = 1;
  }

 private:
  enum class MatKind : int32_t { None = 0, Q8Soa = 1, BF16 = 2, F16 = 3, F32 = 4, Q4Soa = 5, Fitq2 = 6 };

  struct DevMatrix {
    MatKind kind = MatKind::None;
    uint64_t va = 0;        // Q8_0: W_qs; Q4_0: W_q4; Fitq2: tiles; BF16/F16/F32: raw weights
    uint64_t sc_va = 0;     // Q8_0/Q4_0: W_d; Fitq2: s_eff[rows]
    uint64_t bf16_va = 0;   // F32 matrices: BF16 shadow for M>=16 WMMA prefill
    uint64_t suh_va = 0;    // Fitq2: optional H_128 sign bitmask VA (0 if no suh)
    int32_t sc_stride = 0;  // Q8_0/Q4_0: d_row_stride
    int32_t rows = 0;       // N_out
    int32_t cols = 0;       // K_in
    uint8_t fitq2_code_id = 0;  // Fitq2: a muse_fitq2::Fitq2CodeId
    bool fitq2_has_suh = false;
    uint64_t svh_va = 0;         // Fitq2: optional H_128 output sign bitmask VA (0 if one-sided)
    uint32_t fitq2_out_remap = 0;  // Fitq2: see muse_fitq2::fitq2_remap_row
    uint64_t suh_key = 0;          // Fitq2: equal keys mean equal input sign vectors
  };

  struct DevMxfp4Exps {
    bool is_fitq2 = false;
    bool two_sided = false;  // FM2E version 2: each expert also has an output rotation
    bool all_t3p5 = false;   // every expert is in t3p5 / fq3p5
    uint8_t uniform_code_id = 0xFFu;
    uint64_t fm2e_va = 0;
    uint64_t qs_va = 0;
    uint64_t sc_va = 0;
    size_t qs_exp_stride = 0;
    size_t sc_exp_stride = 0;
    int32_t sc_row_stride = 0;
    int32_t rows = 0;
    int32_t cols = 0;
  };

  struct DevBlock {
    bool is_mtp = false;
    bool is_gdp = false;
    bool has_dsa_indexer = false;
    bool has_dense_ffn = false;
    bool has_moe = false;
    bool has_wide_residual = false;
    bool has_shortcut_moe = false;
    int32_t gdp_idx = -1;
    int32_t dsa_idx = -1;
    int32_t dsa_idx_k_idx = -1;

    uint64_t hc_attn_read = 0, hc_attn_write = 0, hc_attn_mix = 0;
    uint64_t hc_ffn_read = 0, hc_ffn_write = 0, hc_ffn_mix = 0;
    uint64_t hc_moe_read = 0;
    uint64_t attn_norm = 0, ffn_norm = 0, ffn_pre_exp_norm = 0;

    DevMatrix attn_q, attn_k, attn_v, attn_out;

    // GDP
    uint64_t ssm_conv1d = 0, ssm_a = 0, ssm_dt_bias = 0, ssm_norm = 0;
    DevMatrix ssm_alpha, ssm_beta, attn_gate;

    // DSA indexer
    uint64_t idx_q_norm_w = 0, idx_q_norm_b = 0;
    uint64_t idx_k_norm_w = 0, idx_k_norm_b = 0;
    DevMatrix idx_q_b, idx_k, idx_proj;

    // Dense FFN
    DevMatrix ffn_up, ffn_down;

    // Latent MXFP4 MoE
    DevMatrix ffn_gate_inp, ffn_latent_down, ffn_latent_up;
    DevMatrix ffn_up_shexp, ffn_down_shexp;
    uint64_t ffn_exp_probs_b = 0, ffn_routed_norm = 0;
    DevMxfp4Exps ffn_up_exps, ffn_down_exps;

    // MTP
    DevMatrix nextn_eh_proj;
    uint64_t nextn_enorm = 0, nextn_hnorm = 0, nextn_shared_head_norm = 0;
  };

  struct DevLoraSite {
    bool present = false;
    int32_t rank = 0;
    int32_t in_dim = 0;
    int32_t out_dim = 0;
    float scale = 1.0f;
    uint64_t a_va = 0;
    uint64_t b_va = 0;
  };
  struct DevLoraLayer {
    std::array<DevLoraSite, solospec::kLoraTargetProjCount> projs{};
  };

  static inline size_t align_up(size_t v, size_t a) noexcept {
    return (v + (a - 1u)) & ~(a - 1u);
  }

  static size_t lora_layer_bytes(const solospec::LoraLayerWeights& layer) noexcept {
    size_t total_bytes = 0;
    for (size_t pi = 0; pi < solospec::kLoraTargetProjCount; ++pi) {
      const auto& s = layer.projs[pi];
      if (!s.complete()) continue;
      total_bytes = align_up(total_bytes, 256u);
      total_bytes += static_cast<size_t>(s.rank) * static_cast<size_t>(s.in_dim) * sizeof(float);
      total_bytes = align_up(total_bytes, 256u);
      total_bytes += static_cast<size_t>(s.out_dim) * static_cast<size_t>(s.rank) * sizeof(float);
    }
    return total_bytes;
  }

  static bool write_lora_layer_to_slab(
      const solospec::LoraLayerWeights& layer,
      uint8_t* slab_cpu,
      uint64_t slab_va,
      size_t& off,
      DevLoraLayer& dst_layer,
      std::string& err) {
    for (size_t pi = 0; pi < solospec::kLoraTargetProjCount; ++pi) {
      const auto& s = layer.projs[pi];
      if (!s.complete()) continue;
      auto& dst = dst_layer.projs[pi];
      dst.present = true;
      dst.rank = s.rank;
      dst.in_dim = s.in_dim;
      dst.out_dim = s.out_dim;
      dst.scale = s.scale;
      off = align_up(off, 256u);
      dst.a_va = slab_va + off;
      auto* a_dst = reinterpret_cast<float*>(slab_cpu + off);
      for (int32_t r = 0; r < s.rank; ++r) {
        if (!solospec::decode_lora_row_f32(s.a_data, s.a_bytes, s.a_dtype, r, s.in_dim,
                                           a_dst + static_cast<size_t>(r) * s.in_dim)) {
          err = "failed decoding lora_a row";
          return false;
        }
      }
      off += static_cast<size_t>(s.rank) * static_cast<size_t>(s.in_dim) * sizeof(float);
      off = align_up(off, 256u);
      dst.b_va = slab_va + off;
      auto* b_dst = reinterpret_cast<float*>(slab_cpu + off);
      for (int32_t r = 0; r < s.out_dim; ++r) {
        if (!solospec::decode_lora_row_f32(s.b_data, s.b_bytes, s.b_dtype, r, s.rank,
                                           b_dst + static_cast<size_t>(r) * s.rank)) {
          err = "failed decoding lora_b row";
          return false;
        }
      }
      off += static_cast<size_t>(s.out_dim) * static_cast<size_t>(s.rank) * sizeof(float);
    }
    return true;
  }

  static inline float f16_to_f32_host(uint16_t h) noexcept {
    const uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
    uint32_t e = (h >> 10u) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t bits = 0;
    if (e == 0) {
      if (m == 0) bits = s;
      else {
        e = 1;
        while ((m & 0x400u) == 0) { m <<= 1u; e--; }
        m &= 0x3ffu;
        bits = s | ((e + 112u) << 23u) | (m << 13u);
      }
    } else if (e == 31) {
      bits = s | 0x7f800000u | (m << 13u);
    } else {
      bits = s | ((e + 112u) << 23u) | (m << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
  }

  static inline uint16_t f32_to_f16_host(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23u) & 0xffu) - 127;
    uint32_t mant = x & 0x7fffffu;
    if (exp == 128) {
      return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7c00u);
    if (exp >= -14) {
      const uint32_t rounded = mant + 0x00000fffu + ((mant >> 13u) & 1u);
      if (rounded & 0x00800000u) {
        if (exp + 1 > 15) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | static_cast<uint32_t>((exp + 16) << 10u));
      }
      return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 15) << 10u) | (rounded >> 13u));
    }
    if (exp < -24) return static_cast<uint16_t>(sign);
    mant |= 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(-14 - exp);
    const uint32_t bias = (1u << (shift + 12u)) - 1u;
    const uint32_t rounded = mant + bias + ((mant >> (shift + 13u)) & 1u);
    return static_cast<uint16_t>(sign | (rounded >> (shift + 13u)));
  }

  static inline float bf16_to_f32_host(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
  }

  static inline uint16_t f32_to_bf16_host(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    u += 0x7fffu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
  }

  // Convert any small vector tensor (F32 / BF16 / F16) into host F32 vector.
  static std::vector<float> tensor_to_f32_vec(const GgufTensorView& tv) {
    if (!tv.data) return {};
    size_t n = 1;
    for (uint32_t i = 0; i < tv.n_dims; ++i) n *= static_cast<size_t>(tv.ne[i]);
    std::vector<float> out(n);
    if (tv.format == VellumQuantFormat::F32) {
      std::memcpy(out.data(), tv.data, n * sizeof(float));
    } else if (tv.format == VellumQuantFormat::BF16) {
      const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
      for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32_host(p[i]);
    } else if (tv.format == VellumQuantFormat::F16) {
      const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
      for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32_host(p[i]);
    } else {
      throw std::runtime_error("Unsupported small-tensor format for F32 conversion");
    }
    return out;
  }

  bool configure_kv_blendq(const NemoChonkModelWeights& weights, std::string& err) {
    n_gdp_layers_ = 0;
    n_dsa_layers_ = 0;
    n_trunk_dsa_layers_ = 0;
    n_mtp_dsa_layers_ = 0;
    n_dsa_idx_layers_ = 0;
    std::vector<uint8_t> dsa_is_mtp;
    for (const auto& blk : weights.blocks) {
      if (blk.is_gdp) {
        n_gdp_layers_++;
      } else {
        n_dsa_layers_++;
        dsa_is_mtp.push_back(blk.is_mtp ? 1u : 0u);
        if (blk.is_mtp) n_mtp_dsa_layers_++;
        else n_trunk_dsa_layers_++;
        if (blk.has_dsa_indexer) n_dsa_idx_layers_++;
      }
    }
    bool req_idx_f16 = false;
    bool req_mtp_f16 = false;
    std::vector<uint8_t> req_attn_hi;
    if (!parse_nemochonk_kv_blendq_spec(
            opts_.kv_blendq, n_trunk_dsa_layers_, req_idx_f16, req_attn_hi, req_mtp_f16, err)) {
      return false;
    }
    const bool base_tq4 = use_tq4_kv();
    blendq_idx_f16_ = base_tq4 && req_idx_f16 && (n_dsa_idx_layers_ > 0);
    blendq_mtp_f16_ = base_tq4 && req_mtp_f16 && (n_mtp_dsa_layers_ > 0);
    dsa_layer_is_tq4_.assign(static_cast<size_t>(n_dsa_layers_), 0u);
    dsa_pool_idx_.assign(static_cast<size_t>(n_dsa_layers_), -1);
    n_dsa_tq4_layers_ = 0;
    n_dsa_f16_layers_ = 0;
    n_trunk_dsa_tq4_layers_ = 0;
    n_trunk_dsa_f16_layers_ = 0;
    n_trunk_dsa_promoted_ = 0;
    int32_t trunk_cur = 0;
    for (int32_t d = 0; d < n_dsa_layers_; ++d) {
      const bool is_mtp = (dsa_is_mtp[static_cast<size_t>(d)] != 0u);
      bool hi = false;
      if (!is_mtp) {
        const int32_t ti = trunk_cur++;
        hi = base_tq4 && (ti >= 0 && static_cast<size_t>(ti) < req_attn_hi.size() &&
                          req_attn_hi[static_cast<size_t>(ti)] != 0u);
        if (hi) n_trunk_dsa_promoted_++;
      } else {
        hi = blendq_mtp_f16_;
      }
      const bool is_tq4 = base_tq4 && !hi;
      dsa_layer_is_tq4_[static_cast<size_t>(d)] = is_tq4 ? 1u : 0u;
      if (is_tq4) {
        dsa_pool_idx_[static_cast<size_t>(d)] = n_dsa_tq4_layers_++;
        if (!is_mtp) n_trunk_dsa_tq4_layers_++;
      } else {
        dsa_pool_idx_[static_cast<size_t>(d)] = n_dsa_f16_layers_++;
        if (!is_mtp) n_trunk_dsa_f16_layers_++;
      }
    }
    return true;
  }

  bool configure_mtp_draft_vocab(std::string& err) {
    mtp_draft_vocab_.clear();
    mtp_draft_vocab_active_ = false;
    if (!opts_.mtp_draft_vocab_ids.empty()) {
      if (!validate_mtp_draft_vocab_lut(opts_.mtp_draft_vocab_ids, arch_.vocab_size, err)) {
        return false;
      }
      mtp_draft_vocab_ = opts_.mtp_draft_vocab_ids;
      mtp_draft_vocab_active_ = true;
      return true;
    }
    if (!opts_.mtp_draft_vocab_path.empty()) {
      if (!load_mtp_draft_vocab_lut(opts_.mtp_draft_vocab_path, arch_.vocab_size, mtp_draft_vocab_, err)) {
        return false;
      }
      mtp_draft_vocab_active_ = true;
    }
    return true;
  }

  template <class Bundle>
  bool load_from_bundle(std::unique_ptr<Bundle> bundle, std::string& err) {
    (void)err;
#if !(defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) && \
    !(defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
    if constexpr (requires { bundle->materialize(); }) bundle->materialize();
#endif
    auto weights = NemoChonkGgufLoader::bind(*bundle);
    arch_ = weights.arch;
    if (!configure_kv_blendq(weights, err)) return false;
    if (!configure_mtp_draft_vocab(err)) return false;

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (!upload_weights_aql(weights, err)) return false;
    if (!alloc_runtime_state_aql(err)) return false;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (!upload_weights_metal(weights, err)) return false;
    if (!alloc_runtime_state_metal(err) || !prepare_reading_helpers(err)) return false;
#else
    host_bundle_ = std::move(bundle);
    host_weights_ = std::move(weights);
    alloc_runtime_state_host();
#endif
    reset_state();
    model_loaded_ = true;
    return true;
  }
  // GPU-path arch limits: every fixed threadgroup array in the Metal/AQL kernels is
  // refused here, at load, naming the size and the limit, instead of silently
  // overflowing it or computing a smaller head count than the model has.
  bool validate_arch_for_gpu(std::string& err) const {
#if !(defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
    // Metal attends in bands of 16 heads and has no ceiling here (see solospec_heads_fit).
    if (arch_.n_heads > 16) {
      err = "NemoChonk: n_heads " + std::to_string(arch_.n_heads) +
            " exceeds the 16 heads this backend's attention kernels compute";
      return false;
    }
#endif
    if (arch_.head_dim != 256) {
      err = "NemoChonk: head_dim " + std::to_string(arch_.head_dim) +
            " unsupported; the MQA-256 kernels require head_dim 256";
      return false;
    }
    if (arch_.dsa_n_heads <= 0 || arch_.dsa_n_heads > 8) {
      err = "NemoChonk: dsa_n_heads " + std::to_string(arch_.dsa_n_heads) +
            " exceeds the 8-head limit of the DSA indexer score kernels (4 or 8 heads)";
      return false;
    }
    if (arch_.dsa_head_dim != 128) {
      err = "NemoChonk: dsa_head_dim " + std::to_string(arch_.dsa_head_dim) +
            " unsupported; the DSA indexer kernels require dsa_head_dim 128";
      return false;
    }
    if (arch_.gdp_qk_head_dim != 128 || arch_.gdp_v_head_dim != 64) {
      err = "NemoChonk: GDP head dims (qk=" + std::to_string(arch_.gdp_qk_head_dim) +
            ", v=" + std::to_string(arch_.gdp_v_head_dim) +
            ") unsupported; the GDP kernels require qk=128, v=64";
      return false;
    }
    if (arch_.gdp_num_householder > 4) {
      err = "NemoChonk: gdp_num_householder " + std::to_string(arch_.gdp_num_householder) +
            " exceeds the 4-householder limit of the GDP kernels";
      return false;
    }
    if (arch_.n_experts > 512) {
      err = "NemoChonk: n_experts " + std::to_string(arch_.n_experts) +
            " exceeds the 512-expert limit of the router and moe_group_sort kernels";
      return false;
    }
    if (arch_.top_k > 16) {
      err = "NemoChonk: top_k " + std::to_string(arch_.top_k) +
            " exceeds the 16-pick limit of the router kernel";
      return false;
    }
    if (arch_.moe_latent_dim > 2048) {
      err = "NemoChonk: moe_latent_dim " + std::to_string(arch_.moe_latent_dim) +
            " exceeds the 2048 limit of the FITQ2/MXFP4 MoE W1 kernels";
      return false;
    }
    return true;
  }

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  struct KernelTable {
    const catalyst::AqlKernelInfo* quant_x = nullptr;
    const catalyst::AqlKernelInfo* embed_streams = nullptr;
    const catalyst::AqlKernelInfo* wide_read_rms = nullptr;
    const catalyst::AqlKernelInfo* wide_write = nullptr;
    const catalyst::AqlKernelInfo* wide_write_read_rms = nullptr;
    const catalyst::AqlKernelInfo* rms_norm = nullptr;
    const catalyst::AqlKernelInfo* clamped_relu2 = nullptr;
    const catalyst::AqlKernelInfo* dense_gemv_any = nullptr;
    const catalyst::AqlKernelInfo* gdp_step = nullptr;
    const catalyst::AqlKernelInfo* gdp_prefill_conv = nullptr;
    const catalyst::AqlKernelInfo* gdp_prefill_recur = nullptr;
    const catalyst::AqlKernelInfo* gdp_norm_gate_quant = nullptr;
    const catalyst::AqlKernelInfo* layernorm = nullptr;
    const catalyst::AqlKernelInfo* dsa_scores = nullptr;
    const catalyst::AqlKernelInfo* dsa_scores_tile = nullptr;
    const catalyst::AqlKernelInfo* dsa_scores_slots = nullptr;
    const catalyst::AqlKernelInfo* dsa_topk_clear = nullptr;
    const catalyst::AqlKernelInfo* dsa_topk_hist = nullptr;
    const catalyst::AqlKernelInfo* dsa_topk_pick = nullptr;
    const catalyst::AqlKernelInfo* dsa_topk_emit = nullptr;
    const catalyst::AqlKernelInfo* gdp_step_slots = nullptr;
    const catalyst::AqlKernelInfo* gdp_step_slots_verify = nullptr;
    const catalyst::AqlKernelInfo* gdp_restore_slots_trace = nullptr;
    const catalyst::AqlKernelInfo* gdp_restore_solo_bf16_trace = nullptr;
    const catalyst::AqlKernelInfo* logits_minp_extract = nullptr;
    // 2-bit lm_head shortlist kernels (Rank 4)
    const catalyst::AqlKernelInfo* lm_head_1b_score_m8 = nullptr;
    const catalyst::AqlKernelInfo* lm_head_2b_score_m8 = nullptr;
    const catalyst::AqlKernelInfo* lm_head_2b_score_gather = nullptr;
    const catalyst::AqlKernelInfo* lm_head_topk_radix = nullptr;
    const catalyst::AqlKernelInfo* q8_gemv_gather = nullptr;
    const catalyst::AqlKernelInfo* bf16_gemv_gather = nullptr;
    const catalyst::AqlKernelInfo* shortlist_minp_extract = nullptr;
    const catalyst::AqlKernelInfo* mqa_kv_write = nullptr;
    const catalyst::AqlKernelInfo* mqa_kv_write_slots = nullptr;
    const catalyst::AqlKernelInfo* idx_k_write_slots = nullptr;
    const catalyst::AqlKernelInfo* mqa_attn = nullptr;
    const catalyst::AqlKernelInfo* mqa_prefill_tile4 = nullptr;
    const catalyst::AqlKernelInfo* mqa_wmma = nullptr;
    const catalyst::AqlKernelInfo* mqa_slots_wmma = nullptr;
    const catalyst::AqlKernelInfo* q8_iu8_wmma64 = nullptr;
    const catalyst::AqlKernelInfo* q8_gemv_m4 = nullptr;
    const catalyst::AqlKernelInfo* q8_gemv_m8 = nullptr;
    const catalyst::AqlKernelInfo* q8_multi_proj = nullptr;
    const catalyst::AqlKernelInfo* q8_multi_proj_m1 = nullptr;
    const catalyst::AqlKernelInfo* q8_multi_proj_m8 = nullptr;
    const catalyst::AqlKernelInfo* bf16_gemv_m4 = nullptr;
    const catalyst::AqlKernelInfo* bf16_multi_proj = nullptr;
    const catalyst::AqlKernelInfo* bf16_multi_proj_m8 = nullptr;
    const catalyst::AqlKernelInfo* bf16_wmma16 = nullptr;
    const catalyst::AqlKernelInfo* bf16_multi_wmma16 = nullptr;
    const catalyst::AqlKernelInfo* bf16_multi_wmma64 = nullptr;
    const catalyst::AqlKernelInfo* mtp_step_advance = nullptr;
    const catalyst::AqlKernelInfo* bf16_wmma64_supertile = nullptr;
    const catalyst::AqlKernelInfo* router_topk = nullptr;
    const catalyst::AqlKernelInfo* moe_w1 = nullptr;
    const catalyst::AqlKernelInfo* moe_w2 = nullptr;
    const catalyst::AqlKernelInfo* fitq2_group_sort = nullptr;
    const catalyst::AqlKernelInfo* fitq2_prep_act = nullptr;
    const catalyst::AqlKernelInfo* fitq2_moe_w1 = nullptr;
    const catalyst::AqlKernelInfo* fitq2_moe_w2 = nullptr;
    const catalyst::AqlKernelInfo* fitq2_moe_grouped_m16 = nullptr;
    const catalyst::AqlKernelInfo* fitq2_moe_grouped_m16_c3_w1 = nullptr;
    const catalyst::AqlKernelInfo* fitq2_moe_grouped_m16_c3_nt = nullptr;
    const catalyst::AqlKernelInfo* fitq2_moe_grouped_m16_c3 = nullptr;
    const catalyst::AqlKernelInfo* fitq2_moe_grouped_m16_c2_w1 = nullptr;
    const catalyst::AqlKernelInfo* fitq2_moe_grouped_m16_c2 = nullptr;
    const catalyst::AqlKernelInfo* fitq2_moe_grouped = nullptr;
    const catalyst::AqlKernelInfo* fitq2_moe_block_shared = nullptr;
    // Dense-trunk single-matrix FITQ2 ("FTQ2") & Q4Soa kernels (Wave 7)
    const catalyst::AqlKernelInfo* fitq2_dense_prep_x = nullptr;
    const catalyst::AqlKernelInfo* fitq2_dense_gemv_m1 = nullptr;
    const catalyst::AqlKernelInfo* fitq2_dense_gemv_m8 = nullptr;
    const catalyst::AqlKernelInfo* fitq2_dense_wmma16 = nullptr;
    const catalyst::AqlKernelInfo* fitq2_dense_wmma32 = nullptr;
    const catalyst::AqlKernelInfo* fitq2_dense_wmma48 = nullptr;
    const catalyst::AqlKernelInfo* fitq2_dense_wmma64 = nullptr;
    const catalyst::AqlKernelInfo* q4_gemv_m1 = nullptr;
    const catalyst::AqlKernelInfo* q4_gemv_m4 = nullptr;
    const catalyst::AqlKernelInfo* q4_gemv_m8 = nullptr;
    const catalyst::AqlKernelInfo* q4_iu8_wmma48 = nullptr;
    const catalyst::AqlKernelInfo* q4_iu8_wmma64 = nullptr;
    const catalyst::AqlKernelInfo* moe_group_sort = nullptr;
    const catalyst::AqlKernelInfo* moe_w1_grouped = nullptr;
    const catalyst::AqlKernelInfo* moe_w2_grouped = nullptr;
    const catalyst::AqlKernelInfo* moe_reduce_topk = nullptr;
    const catalyst::AqlKernelInfo* moe_reduce_rmsnorm = nullptr;
    const catalyst::AqlKernelInfo* mtp_concat_norm = nullptr;
    const catalyst::AqlKernelInfo* add_f32 = nullptr;
    const catalyst::AqlKernelInfo* copy_f32 = nullptr;
    // R1 TQ4 KV kernels
    const catalyst::AqlKernelInfo* q_fwht256 = nullptr;
    const catalyst::AqlKernelInfo* q_idx_fwht128 = nullptr;
    const catalyst::AqlKernelInfo* mqa_kv_write_tq4 = nullptr;
    const catalyst::AqlKernelInfo* mqa_kv_write_slots_tq4 = nullptr;
    const catalyst::AqlKernelInfo* idx_k_ln_write_tq4 = nullptr;
    const catalyst::AqlKernelInfo* idx_k_write_slots_tq4 = nullptr;
    const catalyst::AqlKernelInfo* dsa_scores_tq4 = nullptr;
    const catalyst::AqlKernelInfo* dsa_scores_tile_tq4 = nullptr;
    const catalyst::AqlKernelInfo* dsa_scores_slots_tq4 = nullptr;
    const catalyst::AqlKernelInfo* mqa_attn_tq4 = nullptr;
    const catalyst::AqlKernelInfo* mqa_slots_wmma_tq4 = nullptr;
    // R2 SoloSpec / Tree kernels
    const catalyst::AqlKernelInfo* gdp_tree_step = nullptr;
    const catalyst::AqlKernelInfo* gdp_draft_block = nullptr;
    const catalyst::AqlKernelInfo* lora_add = nullptr;
    const catalyst::AqlKernelInfo* lora_down = nullptr;
    const catalyst::AqlKernelInfo* lora_up = nullptr;
    const catalyst::AqlKernelInfo* mqa_draft_bidir = nullptr;
    const catalyst::AqlKernelInfo* mqa_draft_bidir_tq4 = nullptr;
    const catalyst::AqlKernelInfo* router_block_shared = nullptr;
    const catalyst::AqlKernelInfo* compact_kv_rows = nullptr;
    // R3 Performance kernels
    const catalyst::AqlKernelInfo* q8_iu8_wmma16 = nullptr;
    const catalyst::AqlKernelInfo* q8_iu8_wmma32 = nullptr;
    const catalyst::AqlKernelInfo* q8_iu8_wmma48 = nullptr;
    const catalyst::AqlKernelInfo* q8_iu8_multi_wmma16 = nullptr;
    const catalyst::AqlKernelInfo* q8_iu8_multi_wmma32 = nullptr;
    const catalyst::AqlKernelInfo* q8_iu8_multi_wmma48 = nullptr;
    const catalyst::AqlKernelInfo* q8_iu8_multi_wmma64 = nullptr;
    const catalyst::AqlKernelInfo* q4_iu8_wmma16 = nullptr;
    const catalyst::AqlKernelInfo* q4_iu8_wmma32 = nullptr;
    const catalyst::AqlKernelInfo* q8_iu8_wmma64_supertile = nullptr;
    const catalyst::AqlKernelInfo* moe_w1_iu8_grouped = nullptr;
    const catalyst::AqlKernelInfo* moe_w2_iu8_grouped = nullptr;
    const catalyst::AqlKernelInfo* moe_w1_block_shared = nullptr;
    const catalyst::AqlKernelInfo* moe_w2_block_shared = nullptr;
    const catalyst::AqlKernelInfo* mqa_prefill_fa2 = nullptr;
    const catalyst::AqlKernelInfo* mqa_prefill_fa2_tq4 = nullptr;
    const catalyst::AqlKernelInfo* mqa_wmma_tq4 = nullptr;
    const catalyst::AqlKernelInfo* mqa_flash_split = nullptr;
    const catalyst::AqlKernelInfo* mqa_flash_split_tq4 = nullptr;
    const catalyst::AqlKernelInfo* mqa_flash_split_slots = nullptr;
    const catalyst::AqlKernelInfo* mqa_flash_split_slots_tq4 = nullptr;
    const catalyst::AqlKernelInfo* mqa_flash_combine = nullptr;

    // Reused from hearth_aql_kernels.hpp (define once, compose everywhere!)
    const catalyst::AqlKernelInfo* q8_gemv_m1 = nullptr;
    const catalyst::AqlKernelInfo* q8_gemv_multi = nullptr;
    const catalyst::AqlKernelInfo* q8_wmma64 = nullptr;
    const catalyst::AqlKernelInfo* bf16_gemv_m1 = nullptr;
    const catalyst::AqlKernelInfo* bf16_gemv_multi = nullptr;
    const catalyst::AqlKernelInfo* bf16_wmma64 = nullptr;
    const catalyst::AqlKernelInfo* argmax_f32 = nullptr;

    // Optional Pixtral Vision kernels (reusing k_muse_vis_bf16_wmma64 + k_muse_vis_rope2d_f32).
    const catalyst::AqlKernelInfo* vis_bf16_wmma64 = nullptr;
    const catalyst::AqlKernelInfo* vis_rope2d_f32 = nullptr;
    const catalyst::AqlKernelInfo* vis_rmsnorm_bf16 = nullptr;
    const catalyst::AqlKernelInfo* vis_attn_hd128_f32 = nullptr;
    const catalyst::AqlKernelInfo* vis_swiglu_bf16 = nullptr;
    const catalyst::AqlKernelInfo* vis_gelu_tanh_bf16 = nullptr;
    const catalyst::AqlKernelInfo* vis_patch_merge_bf16 = nullptr;
    const catalyst::AqlKernelInfo* vis_scatter_streams = nullptr;
  };

  bool resolve_kernels(std::string& err) {
    auto find_sub = [&](std::string_view needle, const catalyst::AqlKernelInfo*& dst) -> bool {
      for (const auto& ki : hsaco_.parsed.kernels) {
        if (kernel_name_is(ki.name, needle)) {
          dst = &ki;
          return true;
        }
      }
      err = "HSACO missing NemoChonk kernel matching: " + std::string(needle);
      return false;
    };
    const bool ok_base = find_sub("k_nc_quant_x_q8_1_bf16", k_.quant_x) &&
           find_sub("k_nc_embed_init_streams", k_.embed_streams) &&
           find_sub("k_nc_wide_read_rms", k_.wide_read_rms) &&
           find_sub("k_nc_wide_write", k_.wide_write) &&
           find_sub("k_nc_wide_write_read_rms", k_.wide_write_read_rms) &&
           find_sub("k_nc_rms_norm_q8_bf16", k_.rms_norm) &&
           find_sub("k_nc_clamped_relu2_q8_bf16", k_.clamped_relu2) &&
           find_sub("k_nc_dense_gemv_any", k_.dense_gemv_any) &&
           find_sub("k_nc_gdp_conv_delta3_norm_gate", k_.gdp_step) &&
           find_sub("k_nc_gdp_prefill_conv_norm", k_.gdp_prefill_conv) &&
           find_sub("k_nc_gdp_prefill_recur", k_.gdp_prefill_recur) &&
           find_sub("k_nc_gdp_norm_gate_quant", k_.gdp_norm_gate_quant) &&
           find_sub("k_nc_layernorm_f32", k_.layernorm) &&
           find_sub("k_nc_dsa_indexer_scores", k_.dsa_scores) &&
           find_sub("k_nc_dsa_indexer_scores_tile", k_.dsa_scores_tile) &&
           find_sub("k_nc_dsa_indexer_scores_slots", k_.dsa_scores_slots) &&
           find_sub("k_nc_dsa_topk_clear", k_.dsa_topk_clear) &&
           find_sub("k_nc_dsa_topk_hist", k_.dsa_topk_hist) &&
           find_sub("k_nc_dsa_topk_pick", k_.dsa_topk_pick) &&
           find_sub("k_nc_dsa_topk_emit", k_.dsa_topk_emit) &&
           find_sub("k_nc_gdp_step_slots", k_.gdp_step_slots) &&
           find_sub("k_nc_mqa256_kv_write", k_.mqa_kv_write) &&
           find_sub("k_nc_mqa256_kv_write_slots", k_.mqa_kv_write_slots) &&
           find_sub("k_nc_idx_k_write_slots", k_.idx_k_write_slots) &&
           find_sub("k_nc_sparse_mqa256_attn", k_.mqa_attn) &&
           find_sub("k_nc_mqa256_prefill_tile4", k_.mqa_prefill_tile4) &&
           find_sub("k_nc_mqa256_prefill_wmma", k_.mqa_wmma) &&
           find_sub("k_nc_mqa256_slots_wmma", k_.mqa_slots_wmma) &&
           find_sub("k_nc_q8_iu8_wmma64", k_.q8_iu8_wmma64) &&
           find_sub("k_nc_q8_gemv_m4", k_.q8_gemv_m4) &&
           find_sub("k_nc_q8_gemv_m8", k_.q8_gemv_m8) &&
           find_sub("k_nc_q8_multi_proj", k_.q8_multi_proj) &&
           find_sub("k_nc_q8_multi_proj_m1", k_.q8_multi_proj_m1) &&
           find_sub("k_nc_q8_multi_proj_m8", k_.q8_multi_proj_m8) &&
           find_sub("k_nc_bf16_gemv_m4", k_.bf16_gemv_m4) &&
           find_sub("k_nc_bf16_multi_proj", k_.bf16_multi_proj) &&
           find_sub("k_nc_bf16_wmma16", k_.bf16_wmma16) &&
           find_sub("k_nc_bf16_multi_wmma16", k_.bf16_multi_wmma16) &&
           find_sub("k_nc_bf16_wmma64_supertile", k_.bf16_wmma64_supertile) &&
           find_sub("k_nc_router_sigmoid_bias_topk", k_.router_topk) &&
           find_sub("k_nc_mxfp4_moe_w1_crelu2", k_.moe_w1) &&
           find_sub("k_nc_mxfp4_moe_w2_accum", k_.moe_w2) &&
           find_sub("k_nc_fitq2_group_sort", k_.fitq2_group_sort) &&
           find_sub("k_nc_fitq2_prep_act", k_.fitq2_prep_act) &&
           find_sub("k_nc_fitq2_moe_w1_crelu2", k_.fitq2_moe_w1) &&
           find_sub("k_nc_fitq2_moe_w2_accum", k_.fitq2_moe_w2) &&
           find_sub("k_nc_fitq2_moe_iu8_grouped_m16", k_.fitq2_moe_grouped_m16) &&
           find_sub("k_nc_fitq2_moe_iu8_grouped", k_.fitq2_moe_grouped) &&
           find_sub("k_nc_fitq2_moe_iu8_block_shared", k_.fitq2_moe_block_shared) &&
           find_sub("k_nc_moe_group_sort", k_.moe_group_sort) &&
           find_sub("k_nc_mxfp4_moe_w1_grouped", k_.moe_w1_grouped) &&
           find_sub("k_nc_mxfp4_moe_w2_grouped", k_.moe_w2_grouped) &&
           find_sub("k_nc_moe_reduce_topk", k_.moe_reduce_topk) &&
           find_sub("k_nc_moe_reduce_rmsnorm", k_.moe_reduce_rmsnorm) &&
           find_sub("k_nc_mtp_concat_norm", k_.mtp_concat_norm) &&
           find_sub("k_nc_add_f32", k_.add_f32) &&
           find_sub("k_nc_copy_f32", k_.copy_f32) &&
           find_sub("k_nc_q_fwht256", k_.q_fwht256) &&
           find_sub("k_nc_q_idx_fwht128", k_.q_idx_fwht128) &&
           find_sub("k_nc_mqa256_kv_write_tq4", k_.mqa_kv_write_tq4) &&
           find_sub("k_nc_mqa256_kv_write_slots_tq4", k_.mqa_kv_write_slots_tq4) &&
           find_sub("k_nc_idx_k_ln_write_tq4", k_.idx_k_ln_write_tq4) &&
           find_sub("k_nc_idx_k_write_slots_tq4", k_.idx_k_write_slots_tq4) &&
           find_sub("k_nc_dsa_indexer_scores_tq4", k_.dsa_scores_tq4) &&
           find_sub("k_nc_dsa_indexer_scores_tile_tq4", k_.dsa_scores_tile_tq4) &&
           find_sub("k_nc_dsa_indexer_scores_slots_tq4", k_.dsa_scores_slots_tq4) &&
           find_sub("k_nc_sparse_mqa256_attn_tq4", k_.mqa_attn_tq4) &&
           find_sub("k_nc_mqa256_slots_wmma_tq4", k_.mqa_slots_wmma_tq4) &&
           find_sub("k_nc_gdp_tree_step", k_.gdp_tree_step) &&
           find_sub("k_nc_gdp_draft_block", k_.gdp_draft_block) &&
           find_sub("k_nc_lora_add", k_.lora_add) &&
           find_sub("k_nc_lora_down", k_.lora_down) &&
           find_sub("k_nc_lora_up", k_.lora_up) &&
           find_sub("k_nc_mqa256_draft_bidir", k_.mqa_draft_bidir) &&
           find_sub("k_nc_mqa256_draft_bidir_tq4", k_.mqa_draft_bidir_tq4) &&
           find_sub("k_nc_router_block_shared", k_.router_block_shared) &&
           find_sub("k_nc_compact_kv_rows", k_.compact_kv_rows) &&
           find_sub("k_nc_q8_iu8_wmma16", k_.q8_iu8_wmma16) &&
           find_sub("k_nc_q8_iu8_wmma64_supertile", k_.q8_iu8_wmma64_supertile) &&
           find_sub("k_nc_mxfp4_moe_w1_iu8_grouped", k_.moe_w1_iu8_grouped) &&
           find_sub("k_nc_mxfp4_moe_w2_iu8_grouped", k_.moe_w2_iu8_grouped) &&
           find_sub("k_nc_mxfp4_moe_w1_block_shared", k_.moe_w1_block_shared) &&
           find_sub("k_nc_mxfp4_moe_w2_block_shared", k_.moe_w2_block_shared) &&
           find_sub("k_nc_mqa256_prefill_fa2", k_.mqa_prefill_fa2) &&
           find_sub("k_nc_mqa256_prefill_fa2_tq4", k_.mqa_prefill_fa2_tq4) &&
           find_sub("k_nc_mqa256_prefill_wmma_tq4", k_.mqa_wmma_tq4) &&
           find_sub("k_nc_mqa256_flash_split", k_.mqa_flash_split) &&
           find_sub("k_nc_mqa256_flash_split_tq4", k_.mqa_flash_split_tq4) &&
           find_sub("k_nc_mqa256_flash_split_slots", k_.mqa_flash_split_slots) &&
           find_sub("k_nc_mqa256_flash_split_slots_tq4", k_.mqa_flash_split_slots_tq4) &&
           find_sub("k_nc_mqa256_flash_combine", k_.mqa_flash_combine) &&
           find_sub("k_hearth_q8_0_gemv_m1", k_.q8_gemv_m1) &&
           find_sub("k_hearth_q8_0_gemv_multi", k_.q8_gemv_multi) &&
           find_sub("k_hearth_q8_0_wmma64", k_.q8_wmma64) &&
           find_sub("k_hearth_bf16_gemv_m1", k_.bf16_gemv_m1) &&
           find_sub("k_hearth_bf16_gemv_multi", k_.bf16_gemv_multi) &&
           find_sub("k_hearth_bf16_wmma64", k_.bf16_wmma64) &&
           find_sub("k_hearth_argmax_f32", k_.argmax_f32);
    if (!ok_base) return false;
    auto try_find = [&](std::string_view needle, const catalyst::AqlKernelInfo*& dst) {
      (void)find_sub(needle, dst);
      err.clear();
    };
    try_find("k_muse_vis_bf16_wmma64", k_.vis_bf16_wmma64);
    try_find("k_pixtral_rope2d_interleaved_f32", k_.vis_rope2d_f32);
    try_find("k_pixtral_rmsnorm_bf16", k_.vis_rmsnorm_bf16);
    try_find("k_pixtral_attn_hd128_f32", k_.vis_attn_hd128_f32);
    try_find("k_pixtral_swiglu_bf16", k_.vis_swiglu_bf16);
    try_find("k_pixtral_gelu_tanh_bf16", k_.vis_gelu_tanh_bf16);
    try_find("k_nc_q8_iu8_wmma32", k_.q8_iu8_wmma32);
    try_find("k_nc_q8_iu8_wmma48", k_.q8_iu8_wmma48);
    try_find("k_nc_q8_iu8_multi_wmma16", k_.q8_iu8_multi_wmma16);
    try_find("k_nc_q8_iu8_multi_wmma32", k_.q8_iu8_multi_wmma32);
    try_find("k_nc_q8_iu8_multi_wmma48", k_.q8_iu8_multi_wmma48);
    try_find("k_nc_q8_iu8_multi_wmma64", k_.q8_iu8_multi_wmma64);
    try_find("k_nc_q4_iu8_wmma16", k_.q4_iu8_wmma16);
    try_find("k_nc_q4_iu8_wmma32", k_.q4_iu8_wmma32);
    try_find("k_nc_q4_iu8_wmma48", k_.q4_iu8_wmma48);
    try_find("k_nc_q4_iu8_wmma64", k_.q4_iu8_wmma64);
    try_find("k_nc_q4_gemv_m1", k_.q4_gemv_m1);
    try_find("k_nc_q4_gemv_m4", k_.q4_gemv_m4);
    try_find("k_nc_q4_gemv_m8", k_.q4_gemv_m8);
    try_find("k_nc_fitq2_dense_prep_x", k_.fitq2_dense_prep_x);
    try_find("k_nc_fitq2_dense_gemv_m1", k_.fitq2_dense_gemv_m1);
    try_find("k_nc_fitq2_dense_gemv_m8", k_.fitq2_dense_gemv_m8);
    try_find("k_nc_fitq2_dense_wmma16", k_.fitq2_dense_wmma16);
    try_find("k_nc_fitq2_dense_wmma32", k_.fitq2_dense_wmma32);
    try_find("k_nc_fitq2_dense_wmma48", k_.fitq2_dense_wmma48);
    try_find("k_nc_fitq2_dense_wmma64", k_.fitq2_dense_wmma64);
    try_find("k_nc_bf16_multi_wmma64", k_.bf16_multi_wmma64);
    try_find("k_nc_bf16_multi_proj_m8", k_.bf16_multi_proj_m8);
    try_find("k_nc_mtp_step_advance", k_.mtp_step_advance);
    try_find("k_pixtral_patch_merge_bf16", k_.vis_patch_merge_bf16);
    try_find("k_nc_scatter_embeds_streams_f32", k_.vis_scatter_streams);
    try_find("k_nc_gdp_step_slots_verify", k_.gdp_step_slots_verify);
    try_find("k_nc_gdp_restore_slots_trace", k_.gdp_restore_slots_trace);
    try_find("k_nc_gdp_restore_solo_bf16_trace", k_.gdp_restore_solo_bf16_trace);
    try_find("k_nc_logits_minp_extract", k_.logits_minp_extract);
    try_find("k_nc_lm_head_1b_score_m8", k_.lm_head_1b_score_m8);
    try_find("k_nc_lm_head_2b_score_m8", k_.lm_head_2b_score_m8);
    try_find("k_nc_lm_head_2b_score_gather", k_.lm_head_2b_score_gather);
    try_find("k_nc_lm_head_topk_radix", k_.lm_head_topk_radix);
    try_find("k_nc_q8_gemv_gather", k_.q8_gemv_gather);
    try_find("k_nc_bf16_gemv_gather", k_.bf16_gemv_gather);
    try_find("k_nc_shortlist_minp_extract", k_.shortlist_minp_extract);
    try_find("k_nc_fitq2_moe_iu8_grouped_m16_c3_w1", k_.fitq2_moe_grouped_m16_c3_w1);
    try_find("k_nc_fitq2_moe_iu8_grouped_m16_c3_nt", k_.fitq2_moe_grouped_m16_c3_nt);
    try_find("k_nc_fitq2_moe_iu8_grouped_m16_c3", k_.fitq2_moe_grouped_m16_c3);
    try_find("k_nc_fitq2_moe_iu8_grouped_m16_c2_w1", k_.fitq2_moe_grouped_m16_c2_w1);
    try_find("k_nc_fitq2_moe_iu8_grouped_m16_c2", k_.fitq2_moe_grouped_m16_c2);
    return true;
  }

  bool upload_weights_aql(const NemoChonkModelWeights& w, std::string& err) {
    enum class CopyKind { Raw, VecF32, Q8Soa, Q4Soa, Fitq2Raw, Mxfp4Soa, F32ToBf16, Bf16ToQ8Soa, Bf16ToQ4Soa, Q8_0ToQ4Soa, Q8_0ToQ8Soa };
    struct Item {
      CopyKind kind = CopyKind::Raw;
      const uint8_t* src = nullptr;
      size_t src_bytes = 0;
      std::vector<float> vec_f32;
      const std::vector<int32_t>* row_indices = nullptr;
      size_t bytes = 0;
      uint64_t* dst_va = nullptr;
      uint64_t* dst_sc_va = nullptr;
      uint64_t* dst_suh_va = nullptr;
      size_t tiles_off = 0;
      size_t sc_off = 0;
      size_t suh_off = 0;
      size_t n_rows = 0;
      size_t nblk = 0;
      size_t sc_row_stride = 0;
      bool madvise_drop = true;  // Only drop mmap'd GGUF pages, NEVER anonymous heap vectors!
    };

    std::vector<Item> items;
    items.reserve(2048);

    auto add_raw = [&](const GgufTensorView& tv, uint64_t* dst_va) {
      if (!tv.data) return;
      Item it{};
      it.kind = CopyKind::Raw;
      it.src = tv.data;
      it.src_bytes = tv.n_bytes;
      it.bytes = tv.n_bytes;
      it.dst_va = dst_va;
      items.push_back(std::move(it));
    };

    auto add_f32_vec = [&](const GgufTensorView& tv, uint64_t* dst_va) {
      if (!tv.data) return;
      Item it{};
      it.kind = CopyKind::VecF32;
      it.vec_f32 = tensor_to_f32_vec(tv);
      it.bytes = it.vec_f32.size() * sizeof(float);
      it.dst_va = dst_va;
      items.push_back(std::move(it));
    };

    auto add_matrix = [&](const GgufTensorView& tv, DevMatrix& dm) {
      if (!tv.data) return;
      if (is_ftq2_tensor(tv)) {
        muse_fitq2::Fitq2TensorHeader hdr{};
        muse_fitq2::Fitq2BlobLayout lay{};
        if (!muse_fitq2::parse_fitq2_header(tv.data, tv.n_bytes, hdr, lay) || (hdr.cols & 127u) != 0u) {
          throw std::runtime_error("Invalid single-matrix FTQ2 tensor in NemoChonk GGUF: " + tv.name);
        }
        dm.kind = MatKind::Fitq2;
        dm.rows = static_cast<int32_t>(hdr.rows);
        dm.cols = static_cast<int32_t>(hdr.cols);
        dm.fitq2_code_id = hdr.code_id;
        dm.fitq2_has_suh = (hdr.flags & muse_fitq2::kFitq2FlagHasSuhHad128) != 0u;
        dm.suh_va = 0ull;
        Item it{};
        it.kind = CopyKind::Fitq2Raw;
        it.src = tv.data;
        it.src_bytes = tv.n_bytes;
        it.bytes = lay.total_bytes;
        it.dst_va = &dm.va;
        it.dst_sc_va = &dm.sc_va;
        it.dst_suh_va = dm.fitq2_has_suh ? &dm.suh_va : nullptr;
        it.tiles_off = lay.tiles_off;
        it.sc_off = lay.scales_off;
        it.suh_off = lay.suh_off;
        items.push_back(std::move(it));
        return;
      }
      dm.cols = static_cast<int32_t>(tv.ne[0]);
      dm.rows = static_cast<int32_t>(tv.ne[1]);
      if (tv.format == VellumQuantFormat::Q8_0) {
        dm.kind = MatKind::Q8Soa;
        const size_t nblk = static_cast<size_t>(dm.cols) / 32u;
        const size_t sc_stride = align_up(nblk, 16u);
        dm.sc_stride = static_cast<int32_t>(sc_stride);
        const size_t qs_bytes = static_cast<size_t>(dm.rows) * nblk * 32u;
        const size_t sc_off = align_up(qs_bytes, 256u);
        const size_t sc_bytes = static_cast<size_t>(dm.rows) * sc_stride * sizeof(uint16_t);
        Item it{};
        it.kind = CopyKind::Q8Soa;
        it.src = tv.data;
        it.src_bytes = tv.n_bytes;
        it.bytes = sc_off + sc_bytes;
        it.dst_va = &dm.va;
        it.dst_sc_va = &dm.sc_va;
        it.sc_off = sc_off;
        it.n_rows = static_cast<size_t>(dm.rows);
        it.nblk = nblk;
        it.sc_row_stride = sc_stride;
        items.push_back(std::move(it));
      } else if (tv.format == VellumQuantFormat::Q4_0) {
        dm.kind = MatKind::Q4Soa;
        const size_t nblk = static_cast<size_t>(dm.cols) / 32u;
        const size_t sc_stride = align_up(nblk, 16u);
        dm.sc_stride = static_cast<int32_t>(sc_stride);
        const size_t qs_bytes = static_cast<size_t>(dm.rows) * nblk * 16u;
        const size_t sc_off = align_up(qs_bytes, 256u);
        const size_t sc_bytes = static_cast<size_t>(dm.rows) * sc_stride * sizeof(uint16_t);
        Item it{};
        it.kind = CopyKind::Q4Soa;
        it.src = tv.data;
        it.src_bytes = tv.n_bytes;
        it.bytes = sc_off + sc_bytes;
        it.dst_va = &dm.va;
        it.dst_sc_va = &dm.sc_va;
        it.sc_off = sc_off;
        it.n_rows = static_cast<size_t>(dm.rows);
        it.nblk = nblk;
        it.sc_row_stride = sc_stride;
        items.push_back(std::move(it));
      } else if (tv.format == VellumQuantFormat::BF16) {
        dm.kind = MatKind::BF16;
        add_raw(tv, &dm.va);
      } else if (tv.format == VellumQuantFormat::F16) {
        dm.kind = MatKind::F16;
        add_raw(tv, &dm.va);
      } else if (tv.format == VellumQuantFormat::F32) {
        dm.kind = MatKind::F32;
        add_raw(tv, &dm.va);
        // Also upload a BF16 shadow for M>=16 hardware WMMA64 prefill (keeps exact F32 for decode!).
        if ((dm.cols & 31) == 0 && dm.rows >= 16) {
          Item bf{};
          bf.kind = CopyKind::F32ToBf16;
          bf.src = tv.data;
          bf.src_bytes = tv.n_bytes;
          bf.bytes = static_cast<size_t>(dm.rows) * static_cast<size_t>(dm.cols) * sizeof(uint16_t);
          bf.dst_va = &dm.bf16_va;
          bf.n_rows = static_cast<size_t>(dm.rows) * static_cast<size_t>(dm.cols);
          items.push_back(std::move(bf));
        }
      } else {
        throw std::runtime_error("Unsupported matrix format in NemoChonk GGUF");
      }
    };

    auto add_mxfp4_exps = [&](const GgufTensorView& tv, DevMxfp4Exps& de, bool is_w1) {
      if (!tv.data) return;
      if (is_fm2e_tensor(tv)) {
        uint32_t ne = 0, mr = 0, mc = 0;
        uint8_t u_cid = 0xFFu;
        if (!parse_fm2e_dims(tv, ne, mr, mc, is_w1, &u_cid)) {
          throw std::runtime_error("Invalid FM2E FITQ2 MoE blob during Catalyst-AQL upload");
        }
        de.is_fitq2 = true;
        de.uniform_code_id = u_cid;
        de.rows = static_cast<int32_t>(mr);
        de.cols = static_cast<int32_t>(mc);
        add_raw(tv, &de.fm2e_va);
        return;
      }
      de.is_fitq2 = false;
      de.cols = static_cast<int32_t>(tv.ne[0]);
      de.rows = static_cast<int32_t>(tv.ne[1]);
      const size_t n_exp = static_cast<size_t>(tv.ne[2]);
      const size_t nblk = static_cast<size_t>(de.cols) / 32u;
      const size_t sc_stride = align_up(nblk, 16u);
      de.sc_row_stride = static_cast<int32_t>(sc_stride);
      de.qs_exp_stride = static_cast<size_t>(de.rows) * nblk * 16u;
      de.sc_exp_stride = static_cast<size_t>(de.rows) * sc_stride;
      const size_t total_rows = n_exp * static_cast<size_t>(de.rows);
      const size_t qs_bytes = total_rows * nblk * 16u;
      const size_t sc_off = align_up(qs_bytes, 256u);
      const size_t sc_bytes = total_rows * sc_stride;
      Item it{};
      it.kind = CopyKind::Mxfp4Soa;
      it.src = tv.data;
      it.src_bytes = tv.n_bytes;
      it.bytes = sc_off + sc_bytes;
      it.dst_va = &de.qs_va;
      it.dst_sc_va = &de.sc_va;
      it.sc_off = sc_off;
      it.n_rows = total_rows;
      it.nblk = nblk;
      it.sc_row_stride = sc_stride;
      items.push_back(std::move(it));
    };

    // Embeddings & head
    embed_fmt_ = (w.token_embd.format == VellumQuantFormat::Q8_0) ? 0
               : (w.token_embd.format == VellumQuantFormat::BF16) ? 1
               : (w.token_embd.format == VellumQuantFormat::F16)  ? 2 : 3;
    host_token_embd_ = w.token_embd.data;
    add_raw(w.token_embd, &dev_token_embd_);
    add_f32_vec(w.hc_head_read, &dev_hc_head_read_);
    add_f32_vec(w.output_norm, &dev_output_norm_);
    add_matrix(w.output_weight, dev_output_w_);
    dev_output_w_q8_ = {};
    dev_mtp_d2t_va_ = 0;
    draft_head_shadow_bytes_ = 0u;
    const bool out_is_bf16 = (w.output_weight.format == VellumQuantFormat::BF16);
    const bool out_is_q8 = (w.output_weight.format == VellumQuantFormat::Q8_0);
    if (w.output_weight.data && (out_is_bf16 || out_is_q8) &&
        w.blocks.size() > static_cast<size_t>(arch_.n_blocks) &&
        (w.output_weight.ne[0] % 32u) == 0u) {
      const char* dh_env = std::getenv("ANNUL_NEMOCHONK_DRAFT_HEAD");
      const bool want_bf16 = (dh_env != nullptr && std::string_view(dh_env) == "bf16");
      const bool want_q8 = (dh_env != nullptr && std::string_view(dh_env) == "q8");
      const bool want_q4 = (!want_bf16 && !want_q8 &&
                            k_.q4_iu8_wmma16 != nullptr && k_.q4_iu8_wmma32 != nullptr);
      const bool has_d2t = mtp_draft_vocab_active();
      // Q8_0 output.weight is already Q8Soa on device, so it only needs a shadow for Q4_0 or a sub-vocab d2t LUT.
      const bool need_shadow = want_q4 || (out_is_bf16 && !want_bf16) || (out_is_q8 && has_d2t && !want_bf16);
      if (need_shadow) {
        const size_t shadow_rows = has_d2t ? mtp_draft_vocab_.size() : static_cast<size_t>(w.output_weight.ne[1]);
        dev_output_w_q8_.kind = want_q4 ? MatKind::Q4Soa : MatKind::Q8Soa;
        dev_output_w_q8_.cols = static_cast<int32_t>(w.output_weight.ne[0]);
        dev_output_w_q8_.rows = static_cast<int32_t>(shadow_rows);
        const size_t nblk = static_cast<size_t>(dev_output_w_q8_.cols) / 32u;
        const size_t sc_stride = align_up(nblk, 16u);
        dev_output_w_q8_.sc_stride = static_cast<int32_t>(sc_stride);
        const size_t qs_bytes = shadow_rows * nblk * (want_q4 ? 16u : 32u);
        const size_t sc_off = align_up(qs_bytes, 256u);
        const size_t sc_bytes = shadow_rows * sc_stride * sizeof(uint16_t);
        draft_head_shadow_bytes_ = sc_off + sc_bytes;
        Item q8_it{};
        q8_it.kind = out_is_q8 ? (want_q4 ? CopyKind::Q8_0ToQ4Soa : CopyKind::Q8_0ToQ8Soa)
                               : (want_q4 ? CopyKind::Bf16ToQ4Soa : CopyKind::Bf16ToQ8Soa);
        q8_it.src = w.output_weight.data;
        q8_it.src_bytes = w.output_weight.n_bytes;
        q8_it.row_indices = has_d2t ? &mtp_draft_vocab_ : nullptr;
        q8_it.bytes = sc_off + sc_bytes;
        q8_it.dst_va = &dev_output_w_q8_.va;
        q8_it.dst_sc_va = &dev_output_w_q8_.sc_va;
        q8_it.sc_off = sc_off;
        q8_it.n_rows = shadow_rows;
        q8_it.nblk = nblk;
        q8_it.sc_row_stride = sc_stride;
        items.push_back(std::move(q8_it));
      } else if (has_d2t) {
        // No draft-head shadow built (e.g. explicit ANNUL_NEMOCHONK_DRAFT_HEAD=bf16); disable sub-vocab remap.
        mtp_draft_vocab_active_ = false;
        std::fprintf(stderr,
                     "[annul_nemochonk] warning: mtp-draft-vocab disabled (no draft-head shadow built)\n");
      }
    } else if (mtp_draft_vocab_active()) {
      mtp_draft_vocab_active_ = false;
      std::fprintf(stderr,
                   "[annul_nemochonk] warning: mtp-draft-vocab disabled (output.weight shadow unavailable)\n");
    }
    if (mtp_draft_vocab_active()) {
      Item d2t_it{};
      d2t_it.kind = CopyKind::Raw;
      d2t_it.src = reinterpret_cast<const uint8_t*>(mtp_draft_vocab_.data());
      d2t_it.src_bytes = mtp_draft_vocab_.size() * sizeof(int32_t);
      d2t_it.bytes = d2t_it.src_bytes;
      d2t_it.dst_va = &dev_mtp_d2t_va_;
      d2t_it.madvise_drop = false;  // Heap std::vector: Linux MADV_DONTNEED would zero anonymous RAM!
      items.push_back(std::move(d2t_it));
    }

    dev_blocks_.resize(w.blocks.size());
    int32_t gdp_cur = 0, dsa_cur = 0, dsa_idx_k_cur = 0;
    for (size_t i = 0; i < w.blocks.size(); ++i) {
      const auto& sb = w.blocks[i];
      auto& db = dev_blocks_[i];
      db.is_mtp = sb.is_mtp;
      db.is_gdp = sb.is_gdp;
      db.has_dsa_indexer = sb.has_dsa_indexer;
      db.has_dense_ffn = sb.has_dense_ffn;
      db.has_moe = sb.has_moe;
      db.has_wide_residual = sb.has_wide_residual;
      db.has_shortcut_moe = sb.has_shortcut_moe;
      if (sb.is_gdp) db.gdp_idx = gdp_cur++;
      else {
        db.dsa_idx = dsa_cur++;
        if (sb.has_dsa_indexer) db.dsa_idx_k_idx = dsa_idx_k_cur++;
      }

      add_f32_vec(sb.hc_attn_read, &db.hc_attn_read);
      add_f32_vec(sb.hc_attn_write, &db.hc_attn_write);
      add_f32_vec(sb.hc_attn_mix, &db.hc_attn_mix);
      add_f32_vec(sb.hc_ffn_read, &db.hc_ffn_read);
      add_f32_vec(sb.hc_ffn_write, &db.hc_ffn_write);
      add_f32_vec(sb.hc_ffn_mix, &db.hc_ffn_mix);
      add_f32_vec(sb.hc_moe_read, &db.hc_moe_read);

      add_f32_vec(sb.attn_norm, &db.attn_norm);
      add_f32_vec(sb.ffn_norm, &db.ffn_norm);
      add_f32_vec(sb.ffn_pre_exp_norm, &db.ffn_pre_exp_norm);

      add_matrix(sb.attn_q, db.attn_q);
      add_matrix(sb.attn_k, db.attn_k);
      add_matrix(sb.attn_v, db.attn_v);
      add_matrix(sb.attn_out, db.attn_out);

      if (sb.is_gdp) {
        add_f32_vec(sb.ssm_conv1d, &db.ssm_conv1d);
        add_f32_vec(sb.ssm_a, &db.ssm_a);
        add_f32_vec(sb.ssm_dt_bias, &db.ssm_dt_bias);
        add_f32_vec(sb.ssm_norm, &db.ssm_norm);
        add_matrix(sb.ssm_alpha, db.ssm_alpha);
        add_matrix(sb.ssm_beta, db.ssm_beta);
        add_matrix(sb.attn_gate, db.attn_gate);
      } else if (sb.has_dsa_indexer) {
        add_f32_vec(sb.idx_q_norm_w, &db.idx_q_norm_w);
        add_f32_vec(sb.idx_q_norm_b, &db.idx_q_norm_b);
        add_f32_vec(sb.idx_k_norm_w, &db.idx_k_norm_w);
        add_f32_vec(sb.idx_k_norm_b, &db.idx_k_norm_b);
        add_matrix(sb.idx_q_b, db.idx_q_b);
        add_matrix(sb.idx_k, db.idx_k);
        add_matrix(sb.idx_proj, db.idx_proj);
      }

      if (sb.has_dense_ffn) {
        add_matrix(sb.ffn_up, db.ffn_up);
        add_matrix(sb.ffn_down, db.ffn_down);
      }
      if (sb.has_moe) {
        add_matrix(sb.ffn_gate_inp, db.ffn_gate_inp);
        add_f32_vec(sb.ffn_exp_probs_b, &db.ffn_exp_probs_b);
        add_matrix(sb.ffn_latent_down, db.ffn_latent_down);
        add_f32_vec(sb.ffn_routed_norm, &db.ffn_routed_norm);
        add_matrix(sb.ffn_latent_up, db.ffn_latent_up);
        add_matrix(sb.ffn_up_shexp, db.ffn_up_shexp);
        add_matrix(sb.ffn_down_shexp, db.ffn_down_shexp);
        add_mxfp4_exps(sb.ffn_up_exps, db.ffn_up_exps, /*is_w1=*/true);
        add_mxfp4_exps(sb.ffn_down_exps, db.ffn_down_exps, /*is_w1=*/false);
      }
      if (sb.is_mtp) {
        add_matrix(sb.nextn_eh_proj, db.nextn_eh_proj);
        add_f32_vec(sb.nextn_enorm, &db.nextn_enorm);
        add_f32_vec(sb.nextn_hnorm, &db.nextn_hnorm);
        add_f32_vec(sb.nextn_shared_head_norm, &db.nextn_shared_head_norm);
      }
    }

    // Allocate 2 GiB UMA slabs & pack with 8 parallel threads + MADV_DONTNEED!
    constexpr size_t kSlabCap = 2ull << 30;
    constexpr size_t kAlign = 256u;
    size_t idx = 0;
    while (idx < items.size()) {
      size_t slab_sz = 0;
      size_t end = idx;
      while (end < items.size()) {
        const size_t nxt = align_up(slab_sz, kAlign) + items[end].bytes;
        if (end > idx && nxt > kSlabCap) break;
        slab_sz = nxt;
        ++end;
      }
      catalyst::KfdBuffer slab{};
      if (!kfd_->alloc_coherent_uma(std::max<size_t>(4096u, slab_sz), 2ull << 20, slab, err)) {
        return false;
      }
      std::vector<size_t> offs(end - idx);
      size_t off = 0;
      for (size_t i = idx; i < end; ++i) {
        off = align_up(off, kAlign);
        offs[i - idx] = off;
        *items[i].dst_va = slab.va + off + items[i].tiles_off;
        if (items[i].dst_va == &dev_token_embd_) host_token_embd_ = slab.cpu_bytes() + off;
        if (items[i].dst_sc_va) *items[i].dst_sc_va = slab.va + off + items[i].sc_off;
        if (items[i].dst_suh_va) *items[i].dst_suh_va = slab.va + off + items[i].suh_off;
        off += items[i].bytes;
      }

      auto copy_one = [&](size_t local_i) {
        const auto& it = items[idx + local_i];
        uint8_t* dst = slab.cpu_bytes() + offs[local_i];
        if (it.kind == CopyKind::Raw || it.kind == CopyKind::Fitq2Raw) {
          std::memcpy(dst, it.src, it.bytes);
        } else if (it.kind == CopyKind::VecF32) {
          std::memcpy(dst, it.vec_f32.data(), it.bytes);
        } else if (it.kind == CopyKind::Q8Soa) {
          uint8_t* dqs = dst;
          uint16_t* dd = reinterpret_cast<uint16_t*>(dst + it.sc_off);
          const uint8_t* s = it.src;
          for (size_t r = 0; r < it.n_rows; ++r) {
            uint8_t* rq = dqs + r * it.nblk * 32u;
            uint16_t* rd = dd + r * it.sc_row_stride;
            for (size_t b = 0; b < it.nblk; ++b) {
              std::memcpy(&rd[b], s, 2u);
              std::memcpy(rq + b * 32u, s + 2u, 32u);
              s += 34u;
            }
            if (it.sc_row_stride > it.nblk) {
              std::memset(rd + it.nblk, 0, (it.sc_row_stride - it.nblk) * sizeof(uint16_t));
            }
          }
        } else if (it.kind == CopyKind::Q4Soa) {
          uint8_t* dqs = dst;
          uint16_t* dd = reinterpret_cast<uint16_t*>(dst + it.sc_off);
          const uint8_t* s = it.src;
          for (size_t r = 0; r < it.n_rows; ++r) {
            uint8_t* rq = dqs + r * it.nblk * 16u;
            uint16_t* rd = dd + r * it.sc_row_stride;
            for (size_t b = 0; b < it.nblk; ++b) {
              std::memcpy(&rd[b], s, 2u);
              std::memcpy(rq + b * 16u, s + 2u, 16u);
              s += 18u;
            }
            if (it.sc_row_stride > it.nblk) {
              std::memset(rd + it.nblk, 0, (it.sc_row_stride - it.nblk) * sizeof(uint16_t));
            }
          }
        } else if (it.kind == CopyKind::Mxfp4Soa) {
          uint8_t* dqs = dst;
          uint8_t* dsc = dst + it.sc_off;
          const uint8_t* s = it.src;
          for (size_t r = 0; r < it.n_rows; ++r) {
            uint8_t* rq = dqs + r * it.nblk * 16u;
            uint8_t* rs = dsc + r * it.sc_row_stride;
            for (size_t b = 0; b < it.nblk; ++b) {
              rs[b] = s[0];
              std::memcpy(rq + b * 16u, s + 1u, 16u);
              s += 17u;
            }
            if (it.sc_row_stride > it.nblk) {
              std::memset(rs + it.nblk, 0, it.sc_row_stride - it.nblk);
            }
          }
        } else if (it.kind == CopyKind::F32ToBf16) {
          const auto* src_f = reinterpret_cast<const float*>(it.src);
          auto* dst_b = reinterpret_cast<uint16_t*>(dst);
          for (size_t e = 0; e < it.n_rows; ++e) dst_b[e] = f32_to_bf16_host(src_f[e]);
        } else if (it.kind == CopyKind::Bf16ToQ8Soa || it.kind == CopyKind::Bf16ToQ4Soa ||
                   it.kind == CopyKind::Q8_0ToQ4Soa || it.kind == CopyKind::Q8_0ToQ8Soa) {
          // Draft-only Q8_0 / Q4_0 SoA shadow of BF16 or Q8_0 output.weight (full or d2t hot-vocab rows).
          const bool is_q4 = (it.kind == CopyKind::Bf16ToQ4Soa || it.kind == CopyKind::Q8_0ToQ4Soa);
          const bool src_is_q8 = (it.kind == CopyKind::Q8_0ToQ4Soa || it.kind == CopyKind::Q8_0ToQ8Soa);
          const auto* src_b = reinterpret_cast<const uint16_t*>(it.src);
          const uint8_t* src_q8 = it.src;
          auto* dqs = reinterpret_cast<int8_t*>(dst);
          auto* dqs_u = reinterpret_cast<uint8_t*>(dst);
          auto* dd = reinterpret_cast<uint16_t*>(dst + it.sc_off);
          const size_t n_pack_thr = std::min<size_t>(8u, std::max<size_t>(1u, it.n_rows / 4096u));
          auto pack_range = [&](size_t r0, size_t r1) {
            const size_t k_cols = it.nblk * 32u;
            const size_t q_row_bytes = it.nblk * (is_q4 ? 16u : 32u);
            const size_t src_q8_row_bytes = it.nblk * 34u;
            const float q_max = is_q4 ? 7.0f : 127.0f;
            for (size_t r = r0; r < r1; ++r) {
              const size_t src_r = it.row_indices ? static_cast<size_t>((*it.row_indices)[r]) : r;
              int8_t* rq = dqs + r * k_cols;
              uint8_t* rq4 = dqs_u + r * q_row_bytes;
              uint16_t* rd = dd + r * it.sc_row_stride;
              for (size_t b = 0; b < it.nblk; ++b) {
                float vals[32];
                float amax = 0.0f;
                if (src_is_q8) {
                  const uint8_t* sqr = src_q8 + src_r * src_q8_row_bytes;
                  uint16_t d16 = 0u;
                  std::memcpy(&d16, sqr + b * 34u, 2u);
                  const float sd = f16_to_f32_host(d16);
                  const auto* sq = reinterpret_cast<const int8_t*>(sqr + b * 34u + 2u);
                  for (size_t j = 0; j < 32u; ++j) {
                    const float v = sd * static_cast<float>(sq[j]);
                    vals[j] = v;
                    const float av = std::fabs(v);
                    if (av > amax) amax = av;
                  }
                } else {
                  const uint16_t* sr = src_b + src_r * k_cols;
                  for (size_t j = 0; j < 32u; ++j) {
                    const float v = bf16_to_f32_host(sr[b * 32u + j]);
                    vals[j] = v;
                    const float av = std::fabs(v);
                    if (av > amax) amax = av;
                  }
                }
                const uint16_t dh = f32_to_f16_host(amax / q_max);
                const float d = f16_to_f32_host(dh);
                const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                rd[b] = dh;
                if (is_q4) {
                  uint8_t* blk = rq4 + b * 16u;
                  for (size_t j = 0; j < 16u; ++j) {
                    const int32_t q0 = std::clamp<int32_t>(static_cast<int32_t>(std::lrintf(vals[j] * id)), -7, 7) + 8;
                    const int32_t q1 = std::clamp<int32_t>(static_cast<int32_t>(std::lrintf(vals[j + 16u] * id)), -7, 7) + 8;
                    blk[j] = static_cast<uint8_t>(q0 | (q1 << 4));
                  }
                } else {
                  for (size_t j = 0; j < 32u; ++j) {
                    const int32_t q = static_cast<int32_t>(std::lrintf(vals[j] * id));
                    rq[b * 32u + j] = static_cast<int8_t>(std::clamp<int32_t>(q, -127, 127));
                  }
                }
              }
              if (it.sc_row_stride > it.nblk) {
                std::memset(rd + it.nblk, 0, (it.sc_row_stride - it.nblk) * sizeof(uint16_t));
              }
            }
          };
          std::vector<std::thread> pthrs;
          const size_t chunk = (it.n_rows + n_pack_thr - 1u) / n_pack_thr;
          for (size_t t = 1; t < n_pack_thr; ++t) {
            const size_t r0 = t * chunk;
            const size_t r1 = std::min(it.n_rows, r0 + chunk);
            if (r0 < r1) pthrs.emplace_back([&, r0, r1]() { pack_range(r0, r1); });
          }
          pack_range(0, std::min(it.n_rows, chunk));
          for (auto& th : pthrs) th.join();
        }
#if defined(__linux__)
        if (it.madvise_drop && it.src && it.src_bytes >= 65536u) {
          const uintptr_t p0 = (reinterpret_cast<uintptr_t>(it.src) + 4095u) & ~uintptr_t(4095u);
          const uintptr_t p1 = (reinterpret_cast<uintptr_t>(it.src) + it.src_bytes) & ~uintptr_t(4095u);
          if (p1 > p0) (void)::madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_DONTNEED);
        }
#endif
      };

      const size_t n_it = end - idx;
      const size_t n_thr = std::min<size_t>(8u, n_it);
      if (n_thr <= 1u || slab_sz < (16ull << 20)) {
        for (size_t i = 0; i < n_it; ++i) copy_one(i);
      } else {
        std::atomic<size_t> next_i{0};
        std::vector<std::thread> workers;
        workers.reserve(n_thr);
        for (size_t t = 0; t < n_thr; ++t) {
          workers.emplace_back([&]() {
            for (;;) {
              const size_t i = next_i.fetch_add(1u, std::memory_order_relaxed);
              if (i >= n_it) break;
              copy_one(i);
            }
          });
        }
        for (auto& th : workers) th.join();
      }
      weight_slabs_.push_back(std::move(slab));
      idx = end;
    }
    if (!init_lm_head_shortlist_aql(err)) return false;
    return true;
  }

  [[nodiscard]] const uint8_t* find_weight_host_ptr(uint64_t va) const noexcept {
    for (const auto& s : weight_slabs_) {
      if (s.cpu_ptr && va >= s.va && va < s.va + s.size) {
        return s.cpu_bytes() + static_cast<size_t>(va - s.va);
      }
    }
    return nullptr;
  }

  bool init_lm_head_shortlist_aql(std::string& err) {
    sl_ready_ = false;
    sl_layout_ = {};
    if (kfd_) {
      kfd_->free_buffer(sl_weights_buf_);
      kfd_->free_buffer(sl_scratch_buf_);
    }
    if (opts_.lm_head_shortlist_mode == MuseLmHeadShortlistMode::Off) return true;
    const bool is_q8 = (dev_output_w_.kind == MatKind::Q8Soa);
    const bool is_bf16 = (dev_output_w_.kind == MatKind::BF16);
    if (!is_q8 && !is_bf16) return true;
    const bool have_kernels =
        (k_.lm_head_1b_score_m8 != nullptr && k_.lm_head_2b_score_m8 != nullptr &&
         k_.lm_head_2b_score_gather != nullptr && k_.lm_head_topk_radix != nullptr &&
         k_.shortlist_minp_extract != nullptr &&
         (is_q8 ? (k_.q8_gemv_gather != nullptr) : (k_.bf16_gemv_gather != nullptr)));
    const int32_t V = dev_output_w_.rows;
    const int32_t D = dev_output_w_.cols;
    if (!have_kernels || V < opts_.lm_head_shortlist_min_vocab || V <= 0 || D <= 0 || (D % 32) != 0) {
      return true;
    }
    const uint8_t* w_ptr = find_weight_host_ptr(dev_output_w_.va);
    const uint8_t* sc_ptr = is_q8 ? find_weight_host_ptr(dev_output_w_.sc_va) : nullptr;
    if (!w_ptr || (is_q8 && !sc_ptr)) return true;

    sl_layout_ = lm_head_sl::compute_bitplane_layout(V, D);
    if (!kfd_->alloc_coherent_uma(align_up(sl_layout_.total_bytes, 4096u), 2ull << 20, sl_weights_buf_, err)) {
      return false;
    }
    if (is_q8) {
      lm_head_sl::pack_bitplanes_from_q8_soa(
          reinterpret_cast<const int8_t*>(w_ptr),
          reinterpret_cast<const uint16_t*>(sc_ptr),
          V, D, dev_output_w_.sc_stride, sl_weights_buf_.cpu_bytes());
    } else {
      lm_head_sl::pack_bitplanes_from_bf16(
          reinterpret_cast<const uint16_t*>(w_ptr),
          V, D, sl_weights_buf_.cpu_bytes());
    }

    sl_k2_ = std::max(1, std::min(V, opts_.lm_head_shortlist_k));
    sl_k1_ = std::max(sl_k2_, std::min(V, opts_.lm_head_shortlist_k1));
    sl_id_stride_ = sl_k2_ + kLmHeadMaxForceIds;
    constexpr size_t kSlMaxM = 8u;
    size_t off = 0;
    auto carve = [&](size_t bytes, size_t& out_off) {
      off = align_up(off, 256u);
      out_off = off;
      off += bytes;
    };
    carve(kSlMaxM * static_cast<size_t>(V) * sizeof(float), sl_scores_off_);
    carve(kSlMaxM * static_cast<size_t>(sl_k1_) * sizeof(float), sl_scores_k1_off_);
    carve(kSlMaxM * static_cast<size_t>(sl_k1_) * sizeof(int32_t), sl_cand1_off_);
    carve(kSlMaxM * static_cast<size_t>(sl_id_stride_) * sizeof(int32_t), sl_out_ids_off_);
    carve(kSlMaxM * static_cast<size_t>(sl_id_stride_) * sizeof(float), sl_out_logits_off_);
    carve(kSlMaxM * sizeof(int32_t), sl_out_cnt_off_);
    carve(kSlMaxM * sizeof(float), sl_out_margin_off_);
    if (!kfd_->alloc_coherent_uma(align_up(off, 4096u), 2ull << 20, sl_scratch_buf_, err)) {
      kfd_->free_buffer(sl_weights_buf_);
      return false;
    }
    std::atomic_thread_fence(std::memory_order_release);
    sl_ready_ = true;
    return true;
  }

  static constexpr size_t kMaxIdxScoresBytes = 64ull << 20;  // cap lazy indexer scores at 64 MiB even at 1M ctx
  static constexpr int32_t kMaxTopkTileRows = 128;
  static constexpr size_t kMtpFeedRows = 256;  // Look-back rows written in one burst, at most

  struct BakedTrunkPlan {
    bool valid = false;
    catalyst::KfdBuffer ka_buf{};
    std::vector<catalyst::AqlKernelDispatchPacket> pkts;
    std::vector<size_t> pos0_patch_offs;
    std::vector<size_t> kv_stride_patch_offs;
    std::vector<size_t> idx_scores_va_patch_offs;
  };

  struct BakedMtpStepPatches {
    std::vector<size_t> pos0_patch_offs;
    std::vector<size_t> rel_mpos_patch_offs;
    std::vector<size_t> k_win_va_patch_offs;
    std::vector<size_t> v_win_va_patch_offs;
    void clear() noexcept {
      pos0_patch_offs.clear();
      rel_mpos_patch_offs.clear();
      k_win_va_patch_offs.clear();
      v_win_va_patch_offs.clear();
    }
  };

  struct BakedMtpPlan {
    bool valid = false;
    catalyst::KfdBuffer ka_buf{};
    std::vector<catalyst::AqlKernelDispatchPacket> pkts;
    BakedMtpStepPatches patches;
  };

  struct BakedMtpChainPlan {
    bool valid = false;
    catalyst::KfdBuffer ka_buf{};
    std::vector<catalyst::AqlKernelDispatchPacket> pkts;
    std::vector<BakedMtpStepPatches> step_patches;
  };

  struct SlotState {
    int32_t cur_pos = 0;
    int32_t mtp_pos = 0;
    MtpLookback mtp_rows{};
    int32_t mtp_feed_from = 0;  // Places before this one get no look-back row
    std::vector<float> trunk_last_h;
    std::vector<float> mtp_last_h;
    catalyst::KfdBuffer gdp_ssm_buf{};
    catalyst::KfdBuffer gdp_conv_buf{};
    catalyst::KfdBuffer dsa_k_tq4_buf{};
    catalyst::KfdBuffer dsa_v_tq4_buf{};
    catalyst::KfdBuffer dsa_k_f16_buf{};
    catalyst::KfdBuffer dsa_v_f16_buf{};
    catalyst::KfdBuffer dsa_idx_k_buf{};
    catalyst::KvBands dsa_kv_tq4_bands{};
    catalyst::KvBands dsa_kv_f16_bands{};
    catalyst::KvBands dsa_idx_bands{};
    size_t dsa_backed_pages = 0;
    bool ckpt_valid = false;
    int32_t ckpt_pos = 0;
    MtpLookback ckpt_mtp_rows{};
    std::vector<uint8_t> ckpt_ssm;
    std::vector<uint8_t> ckpt_conv;
    std::vector<float> ckpt_trunk_h;
    BakedTrunkPlan baked_plans[kMaxVerifyW + 1][3];  // [M][0=dense<256, 1=dense>=256, 2=sparse>dsa_topk]
    BakedMtpPlan baked_mtp_plans[2][2];              // [from_trunk_h][mtp_flash]
    BakedMtpChainPlan baked_mtp_chain_plans[kMaxVerifyW][2];  // [D_draft][all_flash]
  };

  void invalidate_slot_baked_plans(SlotState& sl, bool free_ka = false) noexcept {
    for (auto& row : sl.baked_plans) {
      for (auto& bp : row) {
        if (free_ka && kfd_) kfd_->free_buffer(bp.ka_buf);
        bp.pkts.clear();
        bp.pos0_patch_offs.clear();
        bp.kv_stride_patch_offs.clear();
        bp.idx_scores_va_patch_offs.clear();
        bp.valid = false;
      }
    }
    for (auto& row : sl.baked_mtp_plans) {
      for (auto& bp : row) {
        if (free_ka && kfd_) kfd_->free_buffer(bp.ka_buf);
        bp.pkts.clear();
        bp.patches.clear();
        bp.valid = false;
      }
    }
    for (auto& row : sl.baked_mtp_chain_plans) {
      for (auto& bp : row) {
        if (free_ka && kfd_) kfd_->free_buffer(bp.ka_buf);
        bp.pkts.clear();
        bp.step_patches.clear();
        bp.valid = false;
      }
    }
  }



  bool ensure_slot_gdp_backed(SlotState& sl, std::string& err) {
    if (n_gdp_layers_ <= 0) return true;
    if (sl.gdp_ssm_buf.size > 0 && sl.gdp_conv_buf.size > 0) return true;
    const size_t ssm_total = static_cast<size_t>(n_gdp_layers_) * gdp_ssm_layer_bytes_;
    const size_t conv_total = static_cast<size_t>(n_gdp_layers_) * gdp_conv_layer_bytes_;
    if (sl.gdp_ssm_buf.size == 0) {
      if (!kfd_->alloc_coherent_uma(ssm_total, 2ull << 20, sl.gdp_ssm_buf, err)) return false;
      std::memset(sl.gdp_ssm_buf.cpu_ptr, 0, sl.gdp_ssm_buf.size);
    }
    if (sl.gdp_conv_buf.size == 0) {
      if (!kfd_->alloc_coherent_uma(conv_total, 2ull << 20, sl.gdp_conv_buf, err)) {
        kfd_->free_buffer(sl.gdp_ssm_buf);
        return false;
      }
      std::memset(sl.gdp_conv_buf.cpu_ptr, 0, sl.gdp_conv_buf.size);
    }
    return true;
  }

  bool ensure_gdp_trace_backed(std::string& err) {
    if (n_gdp_layers_ <= 0) return true;
    if (gdp_ssm_trace_buf_.size > 0 && gdp_conv_trace_buf_.size > 0) return true;
    const size_t ssm_total = static_cast<size_t>(n_gdp_layers_) * gdp_ssm_layer_bytes_ *
                             static_cast<size_t>(solospec::kMaxTreeNodes);
    const size_t conv_total = static_cast<size_t>(n_gdp_layers_) * gdp_conv_layer_bytes_ *
                              static_cast<size_t>(solospec::kMaxTreeNodes);
    if (gdp_ssm_trace_buf_.size == 0) {
      if (!kfd_->alloc_coherent_uma(ssm_total, 2ull << 20, gdp_ssm_trace_buf_, err)) return false;
    }
    if (gdp_conv_trace_buf_.size == 0) {
      if (!kfd_->alloc_coherent_uma(conv_total, 2ull << 20, gdp_conv_trace_buf_, err)) {
        kfd_->free_buffer(gdp_ssm_trace_buf_);
        return false;
      }
    }
    return true;
  }

  // Compact 4-token BF16 solo GDP trace (kMaxVerifyW - 1 snapshots; 2.5x smaller than 5-token FP32 trace).
  bool ensure_gdp_solo_bf16_trace_backed(std::string& err) {
    if (n_gdp_layers_ <= 0) return true;
    if (gdp_solo_ssm_trace_bf16_buf_.size > 0 && gdp_solo_conv_trace_buf_.size > 0) return true;
    const size_t n_snaps = static_cast<size_t>(kMaxVerifyW - 1);
    const size_t ssm_bf16_layer = gdp_ssm_layer_bytes_ / 2u;
    const size_t ssm_total = static_cast<size_t>(n_gdp_layers_) * ssm_bf16_layer * n_snaps;
    const size_t conv_total = static_cast<size_t>(n_gdp_layers_) * gdp_conv_layer_bytes_ * n_snaps;
    if (gdp_solo_ssm_trace_bf16_buf_.size == 0) {
      if (!kfd_->alloc_coherent_uma(ssm_total, 2ull << 20, gdp_solo_ssm_trace_bf16_buf_, err)) return false;
    }
    if (gdp_solo_conv_trace_buf_.size == 0) {
      if (!kfd_->alloc_coherent_uma(conv_total, 2ull << 20, gdp_solo_conv_trace_buf_, err)) {
        kfd_->free_buffer(gdp_solo_ssm_trace_bf16_buf_);
        return false;
      }
    }
    return true;
  }

  // Shared single-matrix BF16 m<=8 4-wave projection helper (define once, compose across all forward paths).
  template <typename EmitImplFn>
  bool emit_bf16_single_m8_aql(
      EmitImplFn&& emit_impl,
      uint64_t w_bf16_va, uint64_t x_f32_va, uint64_t y_va,
      int32_t m_rows, int32_t N, int32_t K, bool barrier, std::string& err) const {
    return emit_impl(k_.bf16_multi_proj_m8, static_cast<uint32_t>((N + 3) / 4), 1, 1, 128, 1, 1, barrier,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(w_bf16_va, err) && kp.push_ptr(y_va, err) && kp.push<int32_t>(N, err) &&
                              kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                              kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                              kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                              kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                              kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                              kp.push_ptr(x_f32_va, err) && kp.push<int32_t>(m_rows, err) && kp.push<int32_t>(K, err);
                     });
  }

  // Shared multi-projection fusion helpers (define once, compose across trunk GDP/DSA, blk.40, and draft).
  template <typename EmitImplFn>
  bool emit_q8_multi_aql(
      EmitImplFn&& emit_impl,
      const DevMatrix* const* mats, const uint64_t* ys, int32_t n_mats,
      uint64_t x_qs_va, uint64_t x_qd_va, int32_t m_rows,
      bool first_barrier, bool& handled, std::string& err) const {
    handled = false;
    if (n_mats <= 1 || m_rows <= 0) return true;
    const int32_t sc_s = mats[0]->sc_stride;
    const int32_t K = mats[0]->cols;
    const catalyst::AqlKernelInfo* ki = nullptr;
    bool is_wmma = false;
    uint32_t m_tile = 16u;
    if (m_rows == 1) {
      ki = k_.q8_multi_proj_m1;
    } else if (m_rows <= 4) {
      ki = k_.q8_multi_proj;
    } else if (m_rows <= 8 && k_.q8_multi_proj_m8 != nullptr) {
      ki = k_.q8_multi_proj_m8;
    } else if (m_rows <= 16 && k_.q8_iu8_multi_wmma16 != nullptr) {
      ki = k_.q8_iu8_multi_wmma16; is_wmma = true; m_tile = 16u;
    } else if (m_rows <= 32 && k_.q8_iu8_multi_wmma32 != nullptr) {
      ki = k_.q8_iu8_multi_wmma32; is_wmma = true; m_tile = 32u;
    } else if (m_rows <= 48 && k_.q8_iu8_multi_wmma48 != nullptr) {
      ki = k_.q8_iu8_multi_wmma48; is_wmma = true; m_tile = 48u;
    } else if (m_rows >= 33 && k_.q8_iu8_multi_wmma64 != nullptr) {
      ki = k_.q8_iu8_multi_wmma64; is_wmma = true; m_tile = 64u;
    }
    if (ki == nullptr || (is_wmma && (K & 31) != 0)) return true;
    int32_t total_n = 0;
    uint32_t total_g = 0;
    for (int32_t i = 0; i < n_mats; ++i) {
      if (!mats[i] || mats[i]->kind != MatKind::Q8Soa || mats[i]->sc_stride != sc_s ||
          mats[i]->cols != K || (!is_wmma && (mats[i]->rows & 1) != 0)) {
        return true;
      }
      total_n += mats[i]->rows;
      total_g += static_cast<uint32_t>((mats[i]->rows + 127) / 128);
    }
    handled = true;
    auto g_va = [&](int32_t i) -> uint64_t { return (i < n_mats) ? mats[i]->va : 0ull; };
    auto g_sc = [&](int32_t i) -> uint64_t { return (i < n_mats) ? mats[i]->sc_va : 0ull; };
    auto g_y  = [&](int32_t i) -> uint64_t { return (i < n_mats) ? ys[i] : 0ull; };
    auto g_n  = [&](int32_t i) -> int32_t  { return (i < n_mats) ? mats[i]->rows : 0; };
    const uint32_t gx = is_wmma ? total_g : static_cast<uint32_t>((total_n + 7) / 8);
    const uint32_t gy = is_wmma ? static_cast<uint32_t>((m_rows + static_cast<int32_t>(m_tile) - 1) / static_cast<int32_t>(m_tile)) : 1u;
    const uint16_t bx = is_wmma ? 256u : 128u;
    return emit_impl(ki, gx, gy, 1, bx, 1, 1, first_barrier,
                     [&](catalyst::KernargPacker& kp) {
                       bool ok = true;
                       for (int32_t i = 0; i < 6 && ok; ++i) {
                         ok = kp.push_ptr(g_va(i), err) && kp.push_ptr(g_sc(i), err) &&
                              kp.push_ptr(g_y(i), err) && kp.push<int32_t>(g_n(i), err);
                       }
                       ok = ok && kp.push<int32_t>(sc_s, err) && kp.push_ptr(x_qs_va, err) &&
                            kp.push_ptr(x_qd_va, err);
                       if (m_rows != 1) ok = ok && kp.push<int32_t>(m_rows, err);
                       return ok && kp.push<int32_t>(K, err);
                     });
  }

  template <typename EmitImplFn>
  bool emit_bf16_multi_aql(
      EmitImplFn&& emit_impl,
      const DevMatrix* const* mats, const uint64_t* ys, int32_t n_mats,
      uint64_t x_f32_va, uint64_t x_bf16_va, int32_t m_rows,
      bool first_barrier, bool& handled, std::string& err) const {
    handled = false;
    if (n_mats <= 1 || m_rows <= 0) return true;
    const int32_t K = mats[0]->cols;
    const catalyst::AqlKernelInfo* ki = nullptr;
    uint32_t gx = 0u, gy = 1u;
    uint16_t bx = 128u;
    uint64_t x_va = x_f32_va;
    auto check_all = [&](bool need_k64, bool need_even_n, int32_t& out_total_n, int32_t& out_total_g, int32_t g_shift) -> bool {
      out_total_n = 0;
      out_total_g = 0;
      if (need_k64 && (K & 63) != 0) return false;
      if (!need_k64 && (K & 7) != 0) return false;
      const int32_t g_mask = (1 << g_shift) - 1;
      for (int32_t i = 0; i < n_mats; ++i) {
        if (!mats[i] || mats[i]->kind != MatKind::BF16 || mats[i]->cols != K ||
            (need_even_n && (mats[i]->rows & 1) != 0)) {
          return false;
        }
        out_total_n += mats[i]->rows;
        out_total_g += (mats[i]->rows + g_mask) >> g_shift;
      }
      return true;
    };
    int32_t total_n = 0, total_g = 0;
    if (m_rows >= 17 && x_bf16_va != 0 && k_.bf16_multi_wmma64 != nullptr &&
        check_all(true, false, total_n, total_g, 7)) {
      ki = k_.bf16_multi_wmma64; gx = static_cast<uint32_t>(total_g);
      gy = static_cast<uint32_t>((m_rows + 63) / 64); bx = 256u; x_va = x_bf16_va;
    } else if (m_rows >= 4 && m_rows <= 16 && x_bf16_va != 0 && k_.bf16_multi_wmma16 != nullptr &&
               check_all(true, false, total_n, total_g, 4) &&
               (total_n >= 1024 || m_rows >= 9)) {
      ki = k_.bf16_multi_wmma16; gx = static_cast<uint32_t>(total_g);
      gy = 1u; bx = 32u; x_va = x_bf16_va;
    } else if (m_rows <= 8 && k_.bf16_multi_proj_m8 != nullptr &&
               check_all(false, false, total_n, total_g, 2) &&
               (m_rows >= 5 || total_n <= 512)) {
      ki = k_.bf16_multi_proj_m8; gx = static_cast<uint32_t>((total_n + 3) / 4);
      gy = 1u; bx = 128u; x_va = x_f32_va;
    } else if (m_rows <= 4 && k_.bf16_multi_proj != nullptr &&
               check_all(false, true, total_n, total_g, 3)) {
      ki = k_.bf16_multi_proj; gx = static_cast<uint32_t>((total_n + 7) / 8);
      gy = 1u; bx = 128u; x_va = x_f32_va;
    }
    if (ki == nullptr) return true;
    handled = true;
    auto g_va = [&](int32_t i) -> uint64_t { return (i < n_mats) ? mats[i]->va : 0ull; };
    auto g_y  = [&](int32_t i) -> uint64_t { return (i < n_mats) ? ys[i] : 0ull; };
    auto g_n  = [&](int32_t i) -> int32_t  { return (i < n_mats) ? mats[i]->rows : 0; };
    return emit_impl(ki, gx, gy, 1, bx, 1, 1, first_barrier,
                     [&](catalyst::KernargPacker& kp) {
                       bool ok = true;
                       for (int32_t i = 0; i < 6 && ok; ++i) {
                         ok = kp.push_ptr(g_va(i), err) && kp.push_ptr(g_y(i), err) &&
                              kp.push<int32_t>(g_n(i), err);
                       }
                       return ok && kp.push_ptr(x_va, err) && kp.push<int32_t>(m_rows, err) &&
                              kp.push<int32_t>(K, err);
                     });
  }

  struct Fitq2PrepCache {
    uint64_t x_f32_va = 0;
    uint64_t suh_va = 0;
    int32_t m_rows = 0;
    int32_t K = 0;
    bool valid = false;
  };

  // Single shared AQL dense linear emitter (define once, compose across trunk, MTP, slots, and SoloSpec!).
  // Supports MatKind::Fitq2 (single-matrix FTQ2, H_128), MatKind::Q4Soa, Q8Soa, BF16, F32, F16 across M=1..64+.
  template <typename EmitImplFn>
  bool emit_linear_aql(
      EmitImplFn&& emit_impl,
      const DevMatrix& mat,
      uint64_t x_f32_va,
      uint64_t x_qs_va,
      uint64_t x_qd_va,
      uint64_t x_bf16_va,
      uint64_t y_va,
      int32_t m_rows,
      int32_t add_res,
      bool barrier,
      std::string& err,
      Fitq2PrepCache* fitq2_cache = nullptr) const {
    const int32_t N = mat.rows;
    const int32_t K = mat.cols;
    if (mat.kind == MatKind::Fitq2) {
      if (!k_.fitq2_dense_prep_x || !k_.fitq2_dense_gemv_m1 || !k_.fitq2_dense_gemv_m8 ||
          !k_.fitq2_dense_wmma16 || !k_.fitq2_dense_wmma32 ||
          !k_.fitq2_dense_wmma48 || !k_.fitq2_dense_wmma64) {
        err = "HSACO missing dense FITQ2 kernels (k_nc_fitq2_dense_*)";
        return false;
      }
      const uint64_t q8_va = scratch_buf_.va + sc_.fitq2_dense_rot_off;
      const uint64_t ds_va = scratch_buf_.va + sc_.fitq2_dense_sum_off;
      const uint64_t suh_va = mat.fitq2_has_suh ? mat.suh_va : 0ull;
      const bool cache_hit =
          (fitq2_cache != nullptr && fitq2_cache->valid &&
           fitq2_cache->x_f32_va == x_f32_va && fitq2_cache->suh_va == suh_va &&
           fitq2_cache->m_rows == m_rows && fitq2_cache->K == K);
      bool mat_bar = barrier;
      if (!cache_hit) {
        const uint32_t n_sb = static_cast<uint32_t>(K >> 7);
        if (!emit_impl(k_.fitq2_dense_prep_x, (n_sb + 7u) / 8u, static_cast<uint32_t>(m_rows), 1,
                       256, 1, 1, /*barrier=*/true,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(x_f32_va, err) && kp.push_ptr(suh_va, err) &&
                                kp.push_ptr(q8_va, err) && kp.push_ptr(ds_va, err) &&
                                kp.push<int32_t>(m_rows, err) && kp.push<int32_t>(K, err);
                       })) {
          return false;
        }
        if (fitq2_cache != nullptr) {
          fitq2_cache->x_f32_va = x_f32_va;
          fitq2_cache->suh_va = suh_va;
          fitq2_cache->m_rows = m_rows;
          fitq2_cache->K = K;
          fitq2_cache->valid = true;
        }
        mat_bar = true;
      }
      const int32_t cid = static_cast<int32_t>(mat.fitq2_code_id);
      if (m_rows == 1) {
        return emit_impl(k_.fitq2_dense_gemv_m1, static_cast<uint32_t>((N + 31) / 32), 1, 1,
                         256, 1, 1, mat_bar,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                  kp.push_ptr(q8_va, err) && kp.push_ptr(ds_va, err) &&
                                  kp.push_ptr(y_va, err) && kp.push<int32_t>(N, err) &&
                                  kp.push<int32_t>(K, err) && kp.push<int32_t>(cid, err) &&
                                  kp.push<int32_t>(add_res, err);
                         });
      }
      if (m_rows <= 8) {
        return emit_impl(k_.fitq2_dense_gemv_m8, static_cast<uint32_t>((N + 63) / 64), 1, 1,
                         128, 1, 1, mat_bar,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                  kp.push_ptr(q8_va, err) && kp.push_ptr(ds_va, err) &&
                                  kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                  kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                  kp.push<int32_t>(cid, err) && kp.push<int32_t>(add_res, err);
                         });
      }
      const auto* fki = (m_rows <= 16) ? k_.fitq2_dense_wmma16
                      : (m_rows <= 32) ? k_.fitq2_dense_wmma32
                      : (m_rows <= 48) ? k_.fitq2_dense_wmma48
                                       : k_.fitq2_dense_wmma64;
      const uint32_t mt = (fki == k_.fitq2_dense_wmma16) ? 16u
                        : (fki == k_.fitq2_dense_wmma32) ? 32u
                        : (fki == k_.fitq2_dense_wmma48) ? 48u : 64u;
      return emit_impl(fki, static_cast<uint32_t>((N + 127) / 128),
                       static_cast<uint32_t>((m_rows + mt - 1u) / mt), 1, 256, 1, 1, mat_bar,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                kp.push_ptr(q8_va, err) && kp.push_ptr(ds_va, err) &&
                                kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                kp.push<int32_t>(cid, err) && kp.push<int32_t>(add_res, err);
                       });
    }
    if (mat.kind == MatKind::Q4Soa) {
      if (m_rows == 1 && k_.q4_gemv_m1 != nullptr) {
        return emit_impl(k_.q4_gemv_m1, static_cast<uint32_t>((N + 7) / 8), 1, 1, 128, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                  kp.push<int32_t>(mat.sc_stride, err) &&
                                  kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                  kp.push_ptr(y_va, err) && kp.push<int32_t>(N, err) &&
                                  kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                         });
      }
      if (m_rows <= 4 && k_.q4_gemv_m4 != nullptr) {
        return emit_impl(k_.q4_gemv_m4, static_cast<uint32_t>((N + 7) / 8), 1, 1, 128, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                  kp.push<int32_t>(mat.sc_stride, err) &&
                                  kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                  kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                  kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                  kp.push<int32_t>(add_res, err);
                         });
      }
      if (m_rows <= 8 && k_.q4_gemv_m8 != nullptr) {
        return emit_impl(k_.q4_gemv_m8, static_cast<uint32_t>((N + 7) / 8), 1, 1, 128, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                  kp.push<int32_t>(mat.sc_stride, err) &&
                                  kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                  kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                  kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                  kp.push<int32_t>(add_res, err);
                         });
      }
      const auto* q4_ki = (m_rows <= 16 && k_.q4_iu8_wmma16 != nullptr)
                              ? k_.q4_iu8_wmma16
                              : (m_rows <= 32 && k_.q4_iu8_wmma32 != nullptr)
                                    ? k_.q4_iu8_wmma32
                                    : (m_rows <= 48 && k_.q4_iu8_wmma48 != nullptr)
                                          ? k_.q4_iu8_wmma48
                                          : (k_.q4_iu8_wmma64 != nullptr)
                                                ? k_.q4_iu8_wmma64
                                                : k_.q4_iu8_wmma32;
      if (!q4_ki) {
        err = "HSACO missing Q4Soa kernels (k_nc_q4_*)";
        return false;
      }
      const uint32_t mt = (q4_ki == k_.q4_iu8_wmma16) ? 16u
                        : (q4_ki == k_.q4_iu8_wmma32) ? 32u
                        : (q4_ki == k_.q4_iu8_wmma48) ? 48u : 64u;
      return emit_impl(q4_ki, static_cast<uint32_t>((N + 127) / 128),
                       static_cast<uint32_t>((m_rows + mt - 1u) / mt), 1, 256, 1, 1, barrier,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                kp.push<int32_t>(mat.sc_stride, err) &&
                                kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                kp.push<int32_t>(add_res, err);
                       });
    }
    if (mat.kind == MatKind::Q8Soa) {
      if (m_rows == 1) {
        return emit_impl(k_.q8_gemv_m1, static_cast<uint32_t>((N + 7) / 8), 1, 1, 128, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                  kp.push<int32_t>(mat.sc_stride, err) && kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                  kp.push_ptr(y_va, err) && kp.push<int32_t>(N, err) &&
                                  kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                         });
      }
      if (m_rows <= 4) {
        return emit_impl(k_.q8_gemv_m4, static_cast<uint32_t>((N + 7) / 8), 1, 1, 128, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                  kp.push<int32_t>(mat.sc_stride, err) &&
                                  kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                  kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                  kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                  kp.push<int32_t>(add_res, err);
                         });
      }
      if (m_rows <= 8 && k_.q8_gemv_m8 != nullptr) {
        return emit_impl(k_.q8_gemv_m8, static_cast<uint32_t>((N + 7) / 8), 1, 1, 128, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                  kp.push<int32_t>(mat.sc_stride, err) &&
                                  kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                  kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                  kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                  kp.push<int32_t>(add_res, err);
                         });
      }
      if (m_rows <= 12) {
        return emit_impl(k_.q8_gemv_multi, static_cast<uint32_t>((N + 3) / 4), 1, 1, 128, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                  kp.push<int32_t>(mat.sc_stride, err) && kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                  kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                  kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                  kp.push<int32_t>(add_res, err);
                         });
      }
      const auto* lin_ki = (m_rows <= 16 && k_.q8_iu8_wmma16 != nullptr)
                               ? k_.q8_iu8_wmma16
                               : (m_rows <= 32 && k_.q8_iu8_wmma32 != nullptr)
                                     ? k_.q8_iu8_wmma32
                                     : (m_rows <= 48 && k_.q8_iu8_wmma48 != nullptr)
                                           ? k_.q8_iu8_wmma48
                                           : (m_rows > 64) ? k_.q8_iu8_wmma64_supertile : k_.q8_iu8_wmma64;
      const uint32_t m_tile = (lin_ki == k_.q8_iu8_wmma16) ? 16u
                            : (lin_ki == k_.q8_iu8_wmma32) ? 32u
                            : (lin_ki == k_.q8_iu8_wmma48) ? 48u : 64u;
      return emit_impl(lin_ki, static_cast<uint32_t>((N + 127) / 128),
                       static_cast<uint32_t>((m_rows + m_tile - 1u) / m_tile), 1, 256, 1, 1, barrier,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                kp.push<int32_t>(mat.sc_stride, err) &&
                                kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                kp.push<int32_t>(add_res, err);
                       });
    }
    if (mat.kind == MatKind::BF16) {
      if (m_rows >= 4 && m_rows <= 16 && (K & 63) == 0 && x_bf16_va != 0 &&
          (N >= 1024 || m_rows >= 9)) {
        return emit_impl(k_.bf16_wmma16, static_cast<uint32_t>((N + 15) / 16), 1, 1, 32, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(x_bf16_va, err) &&
                                  kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                  kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                  kp.push<int32_t>(add_res, err);
                         });
      }
      if (m_rows <= 8 && (K & 7) == 0 && add_res == 0 && k_.bf16_multi_proj_m8 != nullptr &&
          (m_rows >= 5 || N <= 512)) {
        return emit_bf16_single_m8_aql(emit_impl, mat.va, x_f32_va, y_va, m_rows, N, K, barrier, err);
      }
      if (m_rows <= 4 && (K & 7) == 0 && add_res == 0 && (N & 1) == 0 && (m_rows > 1 || K >= 2048)) {
        return emit_impl(k_.bf16_multi_proj, static_cast<uint32_t>((N + 7) / 8), 1, 1, 128, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(y_va, err) && kp.push<int32_t>(N, err) &&
                                  kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                                  kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                                  kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                                  kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                                  kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                                  kp.push_ptr(x_f32_va, err) && kp.push<int32_t>(m_rows, err) && kp.push<int32_t>(K, err);
                         });
      }
      if (m_rows == 1) {
        return emit_impl(k_.bf16_gemv_m1, static_cast<uint32_t>((N + 7) / 8), 1, 1, 128, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(x_f32_va, err) && kp.push_ptr(y_va, err) &&
                                  kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                  kp.push<int32_t>(add_res, err);
                         });
      }
      if (m_rows <= 4 && (K & 7) == 0) {
        return emit_impl(k_.bf16_gemv_m4, static_cast<uint32_t>((N + 3) / 4), 1, 1, 128, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(x_f32_va, err) &&
                                  kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                  kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                  kp.push<int32_t>(add_res, err);
                         });
      }
      if (m_rows <= 16) {
        return emit_impl(k_.bf16_gemv_multi, static_cast<uint32_t>((N + 7) / 8),
                         static_cast<uint32_t>((m_rows + 7) / 8), 1, 128, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(x_f32_va, err) && kp.push_ptr(y_va, err) &&
                                  kp.push<int32_t>(m_rows, err) && kp.push<int32_t>(N, err) &&
                                  kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                         });
      }
      if ((K & 63) == 0 && m_rows >= 17 && N >= 128 && x_bf16_va != 0) {
        return emit_impl(k_.bf16_wmma64_supertile, static_cast<uint32_t>((N + 127) / 128),
                         static_cast<uint32_t>((m_rows + 63) / 64), 1, 256, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(x_bf16_va, err) &&
                                  kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                  kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                  kp.push<int32_t>(add_res, err);
                         });
      }
      return emit_impl(k_.bf16_wmma64, static_cast<uint32_t>((N + 63) / 64),
                       static_cast<uint32_t>((m_rows + 63) / 64), 1, 128, 1, 1, barrier,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(mat.va, err) && kp.push_ptr(0ull, err) &&
                                kp.push_ptr(x_bf16_va, err) && kp.push_ptr(y_va, err) &&
                                kp.push<int32_t>(m_rows, err) && kp.push<int32_t>(N, err) &&
                                kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                       });
    }
    if (mat.kind == MatKind::F32 && mat.bf16_va != 0) {
      if (m_rows <= 4 && (K & 7) == 0) {
        return emit_impl(k_.bf16_gemv_m4, static_cast<uint32_t>((N + 3) / 4), 1, 1, 128, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.bf16_va, err) && kp.push_ptr(x_f32_va, err) &&
                                  kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                  kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                  kp.push<int32_t>(add_res, err);
                         });
      }
      if (m_rows <= 16) {
        if (m_rows <= 8 && (K & 7) == 0 && add_res == 0 && k_.bf16_multi_proj_m8 != nullptr &&
            (N < 1024)) {
          return emit_bf16_single_m8_aql(emit_impl, mat.bf16_va, x_f32_va, y_va, m_rows, N, K, barrier, err);
        }
        if ((K & 63) == 0 && x_bf16_va != 0 && (N >= 1024 || m_rows >= 9)) {
          return emit_impl(k_.bf16_wmma16, static_cast<uint32_t>((N + 15) / 16), 1, 1, 32, 1, 1, barrier,
                           [&](catalyst::KernargPacker& kp) {
                             return kp.push_ptr(mat.bf16_va, err) && kp.push_ptr(x_bf16_va, err) &&
                                    kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                    kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                    kp.push<int32_t>(add_res, err);
                           });
        }
        return emit_impl(k_.bf16_gemv_multi, static_cast<uint32_t>((N + 7) / 8),
                         static_cast<uint32_t>((m_rows + 7) / 8), 1, 128, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.bf16_va, err) && kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(x_f32_va, err) && kp.push_ptr(y_va, err) &&
                                  kp.push<int32_t>(m_rows, err) && kp.push<int32_t>(N, err) &&
                                  kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                         });
      }
      if (x_bf16_va != 0) {
        if ((K & 63) == 0 && m_rows >= 17 && N >= 128) {
          return emit_impl(k_.bf16_wmma64_supertile, static_cast<uint32_t>((N + 127) / 128),
                           static_cast<uint32_t>((m_rows + 63) / 64), 1, 256, 1, 1, barrier,
                           [&](catalyst::KernargPacker& kp) {
                             return kp.push_ptr(mat.bf16_va, err) && kp.push_ptr(x_bf16_va, err) &&
                                    kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                    kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                    kp.push<int32_t>(add_res, err);
                           });
        }
        return emit_impl(k_.bf16_wmma64, static_cast<uint32_t>((N + 63) / 64),
                         static_cast<uint32_t>((m_rows + 63) / 64), 1, 128, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.bf16_va, err) && kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(x_bf16_va, err) && kp.push_ptr(y_va, err) &&
                                  kp.push<int32_t>(m_rows, err) && kp.push<int32_t>(N, err) &&
                                  kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                         });
      }
    }
    const int32_t wf = (mat.kind == MatKind::F32) ? 0 : 1;
    return emit_impl(k_.dense_gemv_any, static_cast<uint32_t>((N + 7) / 8),
                     static_cast<uint32_t>((m_rows + 3) / 4), 1, 128, 1, 1, barrier,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(mat.va, err) && kp.push_ptr(x_f32_va, err) &&
                              kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                              kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                              kp.push<int32_t>(wf, err) && kp.push<int32_t>(add_res, err);
                     });
  }

  // Partition mixed-kind projection groups (e.g. TightQ8 GDP: 4 Q8Soa + 2 BF16) into overlapped fused launches.
  template <typename EmitImplFn, typename EmitOneFn>
  bool emit_mixed_multi_proj_aql(
      EmitImplFn&& emit_impl, EmitOneFn&& emit_one,
      const DevMatrix* mats[6], const uint64_t ys[6], int32_t n_mats,
      uint64_t x_f32_va, uint64_t x_qs_va, uint64_t x_qd_va, uint64_t x_bf16_va,
      int32_t m_rows, std::string& err) const {
    const DevMatrix* q8_m[6]{}; uint64_t q8_y[6]{}; int32_t n_q8 = 0;
    const DevMatrix* bf_m[6]{}; uint64_t bf_y[6]{}; int32_t n_bf = 0;
    const DevMatrix* ot_m[6]{}; uint64_t ot_y[6]{}; int32_t n_ot = 0;
    for (int32_t i = 0; i < n_mats; ++i) {
      if (!mats[i]) continue;
      if (mats[i]->kind == MatKind::Q8Soa &&
          (n_q8 == 0 || (mats[i]->sc_stride == q8_m[0]->sc_stride && mats[i]->cols == q8_m[0]->cols))) {
        q8_m[n_q8] = mats[i]; q8_y[n_q8] = ys[i]; ++n_q8;
      } else if (mats[i]->kind == MatKind::BF16 && (n_bf == 0 || mats[i]->cols == bf_m[0]->cols)) {
        bf_m[n_bf] = mats[i]; bf_y[n_bf] = ys[i]; ++n_bf;
      } else {
        ot_m[n_ot] = mats[i]; ot_y[n_ot] = ys[i]; ++n_ot;
      }
    }
    bool next_bar = true;
    auto emit_subset = [&](const DevMatrix* const* sm, const uint64_t* sy, int32_t sn) -> bool {
      for (int32_t i = 0; i < sn; ++i) {
        if (!emit_one(*sm[i], sy[i], next_bar)) return false;
        next_bar = false;
      }
      return true;
    };
    if (n_q8 >= 2) {
      bool ok_fused = false;
      if (!emit_q8_multi_aql(emit_impl, q8_m, q8_y, n_q8, x_qs_va, x_qd_va, m_rows, next_bar, ok_fused, err)) {
        return false;
      }
      if (ok_fused) next_bar = false;
      else if (!emit_subset(q8_m, q8_y, n_q8)) return false;
    } else if (!emit_subset(q8_m, q8_y, n_q8)) {
      return false;
    }
    if (n_bf >= 2) {
      bool ok_fused = false;
      if (!emit_bf16_multi_aql(emit_impl, bf_m, bf_y, n_bf, x_f32_va, x_bf16_va, m_rows, next_bar, ok_fused, err)) {
        return false;
      }
      if (ok_fused) next_bar = false;
      else if (!emit_subset(bf_m, bf_y, n_bf)) return false;
    } else if (!emit_subset(bf_m, bf_y, n_bf)) {
      return false;
    }
    return emit_subset(ot_m, ot_y, n_ot);
  }

  template <typename EmitImplFn, typename ScVaFn>
  bool emit_lora_site_aql(
      const DevLoraSite& site,
      uint64_t x_va,
      uint64_t y_va,
      int32_t m_rows,
      int32_t tmp_slot,
      bool barrier,
      EmitImplFn&& emit_impl,
      ScVaFn&& sc_va,
      std::string& err) const {
    if (!site.present || site.rank <= 0) return true;
    if (m_rows <= 16 && site.rank <= 128 && (site.in_dim & 3) == 0 && (site.rank & 3) == 0 &&
        k_.lora_down != nullptr && k_.lora_up != nullptr) {
      const uint64_t tmp_va =
          sc_va(sc_.lora_tmp_off) + static_cast<size_t>(tmp_slot & 3) * 2048u * sizeof(float);
      return emit_impl(k_.lora_down, static_cast<uint32_t>(site.rank), 1, 1, 256, 1, 1, barrier,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(x_va, err) && kp.push_ptr(site.a_va, err) &&
                                kp.push_ptr(tmp_va, err) && kp.push<int32_t>(m_rows, err) &&
                                kp.push<int32_t>(site.in_dim, err) &&
                                kp.push<int32_t>(site.rank, err) &&
                                kp.push<float>(site.scale, err);
                       }) &&
             emit_impl(k_.lora_up, static_cast<uint32_t>((site.out_dim + 15) / 16),
                       1, 1, 256, 1, 1, true,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(tmp_va, err) && kp.push_ptr(site.b_va, err) &&
                                kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                kp.push<int32_t>(site.out_dim, err) &&
                                kp.push<int32_t>(site.rank, err);
                       });
    }
    return emit_impl(k_.lora_add, static_cast<uint32_t>((site.out_dim + 255) / 256),
                     static_cast<uint32_t>(m_rows), 1, 256, 1, 1, barrier,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(x_va, err) && kp.push_ptr(site.a_va, err) &&
                              kp.push_ptr(site.b_va, err) && kp.push_ptr(y_va, err) &&
                              kp.push<int32_t>(m_rows, err) && kp.push<int32_t>(site.out_dim, err) &&
                              kp.push<int32_t>(site.in_dim, err) && kp.push<int32_t>(site.rank, err) &&
                              kp.push<float>(site.scale, err);
                     });
  }

  [[nodiscard]] const catalyst::AqlKernelInfo* select_fitq2_m16_ki(
      const DevMxfp4Exps& exps, bool is_w1, int32_t m_rows) const noexcept {
    if (exps.uniform_code_id == 3u) {
      if (is_w1 && m_rows <= 48 && k_.fitq2_moe_grouped_m16_c3_w1 != nullptr) {
        return k_.fitq2_moe_grouped_m16_c3_w1;
      }
      if (!is_w1 && m_rows <= 48 && k_.fitq2_moe_grouped_m16_c3_nt != nullptr) {
        return k_.fitq2_moe_grouped_m16_c3_nt;
      }
      if (k_.fitq2_moe_grouped_m16_c3 != nullptr) {
        return k_.fitq2_moe_grouped_m16_c3;
      }
    } else if (exps.uniform_code_id == 2u) {
      if (is_w1 && m_rows <= 48 && k_.fitq2_moe_grouped_m16_c2_w1 != nullptr) {
        return k_.fitq2_moe_grouped_m16_c2_w1;
      }
      if (k_.fitq2_moe_grouped_m16_c2 != nullptr) {
        return k_.fitq2_moe_grouped_m16_c2;
      }
    }
    return k_.fitq2_moe_grouped_m16;
  }

  bool upload_single_lora_layer_aql(
      const solospec::LoraLayerWeights& layer,
      catalyst::KfdBuffer& slab,
      DevLoraLayer& dst_layer,
      std::string& err) {
    if (kfd_) kfd_->free_buffer(slab);
    dst_layer = {};
    const size_t total_bytes = lora_layer_bytes(layer);
    if (total_bytes == 0u) return true;
    if (!kfd_->alloc_coherent_uma(align_up(total_bytes, 4096u), 2ull << 20, slab, err)) {
      return false;
    }
    size_t off = 0;
    if (!write_lora_layer_to_slab(layer, slab.cpu_bytes(), slab.va, off, dst_layer, err)) {
      kfd_->free_buffer(slab);
      dst_layer = {};
      return false;
    }
    std::atomic_thread_fence(std::memory_order_release);
    return true;
  }

  bool upload_solospec_lora_aql(const solospec::SoloSpecAdapter& adapter, std::string& err) {
    if (kfd_) kfd_->free_buffer(solospec_lora_slab_);
    const size_t n_total = static_cast<size_t>(arch_.n_blocks);
    dev_lora_layers_.assign(n_total, DevLoraLayer{});
    size_t total_bytes = 0;
    const size_t limit_layers = std::min(adapter.layers.size(), n_total);
    for (size_t li = 0; li < limit_layers; ++li) {
      total_bytes = align_up(total_bytes, 256u);
      total_bytes += lora_layer_bytes(adapter.layers[li]);
    }
    if (total_bytes == 0u) return true;
    if (!kfd_->alloc_coherent_uma(align_up(total_bytes, 4096u), 2ull << 20, solospec_lora_slab_, err)) {
      return false;
    }
    size_t off = 0;
    for (size_t li = 0; li < limit_layers; ++li) {
      off = align_up(off, 256u);
      if (!write_lora_layer_to_slab(
              adapter.layers[li], solospec_lora_slab_.cpu_bytes(), solospec_lora_slab_.va,
              off, dev_lora_layers_[li], err)) {
        return false;
      }
    }
    std::atomic_thread_fence(std::memory_order_release);
    return true;
  }

  bool alloc_runtime_state_aql(std::string& err) {
    if (!validate_arch_for_gpu(err)) return false;
    const size_t gdp_ssm_layer = static_cast<size_t>(arch_.gdp_n_v_heads) *
                                 arch_.gdp_v_head_dim * arch_.gdp_qk_head_dim * sizeof(float);
    const size_t conv_dim = static_cast<size_t>(arch_.gdp_n_qk_heads) * arch_.gdp_qk_head_dim *
                                (1u + static_cast<size_t>(arch_.gdp_num_householder)) +
                            static_cast<size_t>(arch_.gdp_n_v_heads) * arch_.gdp_v_head_dim *
                                static_cast<size_t>(arch_.gdp_num_householder);
    const size_t gdp_conv_layer = static_cast<size_t>(arch_.gdp_conv_k - 1) * conv_dim * sizeof(float);
    gdp_ssm_layer_bytes_ = gdp_ssm_layer;
    gdp_conv_layer_bytes_ = gdp_conv_layer;

    // Trace buffers are 16 slots (solospec::kMaxTreeNodes) and lazily allocated on first spec/tree use!
    const int32_t n_slots = std::max<int32_t>(1, opts_.max_slots);
    slots_.clear();
    for (int32_t si = 0; si < n_slots; ++si) slots_.emplace_back();
    elastic_kv_active_ = (n_dsa_layers_ > 0 && opts_.elastic_kv);
    if (n_dsa_layers_ > 0) {
      const size_t tq4_rb = static_cast<size_t>(nemochonk_kernels::kNcTq4KvRowBytes);
      const size_t f16_rb = static_cast<size_t>(arch_.head_dim) * sizeof(uint16_t);
      const size_t idx_rb = idx_row_bytes();
      if (opts_.elastic_kv) {
        size_t page_toks = 1;
        while ((n_dsa_tq4_layers_ > 0 && (page_toks * tq4_rb) % 4096u != 0u) ||
               (n_dsa_f16_layers_ > 0 && (page_toks * f16_rb) % 4096u != 0u) ||
               (n_dsa_idx_layers_ > 0 && (page_toks * idx_rb) % 4096u != 0u)) {
          ++page_toks;
        }
        kv_page_tokens_ = page_toks;
        const size_t tq4_page_bytes = kv_page_tokens_ * tq4_rb;
        const size_t f16_page_bytes = kv_page_tokens_ * f16_rb;
        const size_t idx_page_bytes = kv_page_tokens_ * idx_rb;
        dsa_kv_pages_ = (static_cast<size_t>(opts_.max_ctx) + kv_page_tokens_ - 1u) / kv_page_tokens_;
        dsa_kv_tq4_layer_bytes_ = (n_dsa_tq4_layers_ > 0) ? (dsa_kv_pages_ * tq4_page_bytes) : 0u;
        dsa_kv_f16_layer_bytes_ = (n_dsa_f16_layers_ > 0) ? (dsa_kv_pages_ * f16_page_bytes) : 0u;
        dsa_idx_layer_bytes_ = (n_dsa_idx_layers_ > 0) ? (dsa_kv_pages_ * idx_page_bytes) : 0u;
        const size_t band_pages = std::max<size_t>(1u, 4096u / kv_page_tokens_);
        for (int32_t si = 0; si < n_slots; ++si) {
          auto& sl = slots_[static_cast<size_t>(si)];
          if (n_dsa_tq4_layers_ > 0) {
            if (!sl.dsa_kv_tq4_bands.init(*kfd_, sl.dsa_k_tq4_buf, sl.dsa_v_tq4_buf,
                                          static_cast<size_t>(n_dsa_tq4_layers_),
                                          dsa_kv_pages_, tq4_page_bytes, err, band_pages)) {
              return false;
            }
          }
          if (n_dsa_f16_layers_ > 0) {
            if (!sl.dsa_kv_f16_bands.init(*kfd_, sl.dsa_k_f16_buf, sl.dsa_v_f16_buf,
                                          static_cast<size_t>(n_dsa_f16_layers_),
                                          dsa_kv_pages_, f16_page_bytes, err, band_pages)) {
              sl.dsa_kv_tq4_bands.shutdown();
              kfd_->free_buffer(sl.dsa_k_tq4_buf);
              kfd_->free_buffer(sl.dsa_v_tq4_buf);
              return false;
            }
          }
          if (n_dsa_idx_layers_ > 0) {
            if (!sl.dsa_idx_bands.init(*kfd_, sl.dsa_idx_k_buf, static_cast<size_t>(n_dsa_idx_layers_),
                                       dsa_kv_pages_, idx_page_bytes, err, band_pages)) {
              sl.dsa_kv_f16_bands.shutdown();
              sl.dsa_kv_tq4_bands.shutdown();
              kfd_->free_buffer(sl.dsa_k_f16_buf);
              kfd_->free_buffer(sl.dsa_v_f16_buf);
              kfd_->free_buffer(sl.dsa_k_tq4_buf);
              kfd_->free_buffer(sl.dsa_v_tq4_buf);
              return false;
            }
          }
          sl.dsa_backed_pages = 0;
        }
      } else {
        dsa_kv_tq4_layer_bytes_ = (n_dsa_tq4_layers_ > 0) ? (static_cast<size_t>(opts_.max_ctx) * tq4_rb) : 0u;
        dsa_kv_f16_layer_bytes_ = (n_dsa_f16_layers_ > 0) ? (static_cast<size_t>(opts_.max_ctx) * f16_rb) : 0u;
        dsa_idx_layer_bytes_ = (n_dsa_idx_layers_ > 0) ? (static_cast<size_t>(opts_.max_ctx) * idx_rb) : 0u;
        const size_t tq4_total = static_cast<size_t>(n_dsa_tq4_layers_) * dsa_kv_tq4_layer_bytes_;
        const size_t f16_total = static_cast<size_t>(n_dsa_f16_layers_) * dsa_kv_f16_layer_bytes_;
        const size_t idx_total = static_cast<size_t>(n_dsa_idx_layers_) * dsa_idx_layer_bytes_;
        for (int32_t si = 0; si < n_slots; ++si) {
          auto& sl = slots_[static_cast<size_t>(si)];
          if (tq4_total > 0u) {
            if (!kfd_->alloc_coherent_uma(tq4_total, 2ull << 20, sl.dsa_k_tq4_buf, err)) return false;
            if (!kfd_->alloc_coherent_uma(tq4_total, 2ull << 20, sl.dsa_v_tq4_buf, err)) return false;
          }
          if (f16_total > 0u) {
            if (!kfd_->alloc_coherent_uma(f16_total, 2ull << 20, sl.dsa_k_f16_buf, err)) return false;
            if (!kfd_->alloc_coherent_uma(f16_total, 2ull << 20, sl.dsa_v_f16_buf, err)) return false;
          }
          if (idx_total > 0u) {
            if (!kfd_->alloc_coherent_uma(idx_total, 2ull << 20, sl.dsa_idx_k_buf, err)) return false;
          }
        }
      }
    }
    for (auto& sl : slots_) {
      sl.trunk_last_h.assign(static_cast<size_t>(arch_.dim), 0.0f);
      sl.mtp_last_h.assign(static_cast<size_t>(arch_.dim), 0.0f);
    }

    // Scratch buffers sized for max(max_batch, max_slots, SoloSpec tree/block cap)
    const size_t min_m = static_cast<size_t>(
        opts_.enable_solospec
            ? std::max(solospec::kMaxBlockSize, solospec::kMaxTreeNodes)
            : solospec::kMaxTreeNodes);
    const size_t M = std::max({static_cast<size_t>(opts_.max_batch), static_cast<size_t>(n_slots), min_m});
    const size_t D = static_cast<size_t>(arch_.dim);
    const int32_t gdp_qk_heads = std::max(arch_.gdp_n_v_heads, arch_.gdp_n_qk_heads);
    const int32_t gdp_q_dim = gdp_qk_heads * arch_.gdp_qk_head_dim;
    const int32_t gdp_k_dim = arch_.gdp_num_householder * gdp_qk_heads * arch_.gdp_qk_head_dim;
    const int32_t gdp_v_dim = arch_.gdp_num_householder * arch_.gdp_n_v_heads * arch_.gdp_v_head_dim;
    const int32_t gdp_gate_dim = arch_.gdp_n_v_heads * arch_.gdp_v_head_dim;
    const int32_t dsa_q_dim = arch_.n_heads * arch_.head_dim;
    const int32_t dsa_kv_dim = arch_.n_kv_heads * arch_.head_dim;
    const size_t q_cap = static_cast<size_t>(std::max({gdp_q_dim, dsa_q_dim, 4096}));
    const size_t k_cap = static_cast<size_t>(std::max({gdp_k_dim, dsa_kv_dim, 9216}));
    const size_t v_cap = static_cast<size_t>(std::max({gdp_v_dim, dsa_kv_dim, 4608}));
    const size_t decay_cap = static_cast<size_t>(std::max<int32_t>(arch_.gdp_n_v_heads, 256));
    const size_t beta_cap =
        static_cast<size_t>(std::max<int32_t>(arch_.gdp_num_householder * arch_.gdp_n_v_heads, 256));
    const size_t gate_cap = static_cast<size_t>(std::max<int32_t>(gdp_gate_dim, 1536));
    const size_t attn_out_cap = static_cast<size_t>(std::max({gdp_gate_dim, dsa_q_dim, 4096}));
    const size_t max_k =
        static_cast<size_t>(std::max({arch_.dense_ffn_dim, arch_.expert_hidden_dim, 2 * arch_.dim, 9216,
                                       gdp_k_dim, gdp_q_dim, dsa_q_dim}));
    const size_t max_moe_k = static_cast<size_t>(std::max<int32_t>(arch_.top_k, 64));
    size_t off = 0;
    auto carve = [&](size_t bytes, size_t& out_off) {
      off = align_up(off, 256u);
      out_off = off;
      off += bytes;
    };
    carve(M * sizeof(int32_t), sc_.tok_off);
    carve(M * static_cast<size_t>(arch_.num_residuals) * D * sizeof(float), sc_.streams_off);
    carve(M * D * sizeof(float), sc_.norm1_f32_off);
    carve(M * max_k * sizeof(int8_t), sc_.x_qs_off);
    carve(M * (max_k / 32u) * sizeof(float), sc_.x_qd_off);
    carve(M * max_k * sizeof(uint16_t), sc_.x_bf16_off);
    carve(M * D * sizeof(float), sc_.norm2_f32_off);
    carve(M * D * sizeof(int8_t), sc_.x2_qs_off);
    carve(M * (D / 32u) * sizeof(float), sc_.x2_qd_off);
    carve(M * D * sizeof(uint16_t), sc_.x2_bf16_off);

    carve(M * q_cap * sizeof(float), sc_.q_off);
    carve(M * q_cap * sizeof(float), sc_.q_rot_off);
    carve(M * k_cap * sizeof(float), sc_.k_off);
    carve(M * v_cap * sizeof(float), sc_.v_off);
    carve(M * decay_cap * sizeof(float), sc_.decay_off);
    carve(M * beta_cap * sizeof(float), sc_.beta_off);
    carve(M * gate_cap * sizeof(float), sc_.gate_off);
    carve(M * attn_out_cap * sizeof(float), sc_.attn_out_off);
    carve(M * D * sizeof(float), sc_.upd1_off);
    carve(M * D * sizeof(float), sc_.upd2_off);

    // Dense FFN / Shared / Latent MoE scratch
    carve(M * static_cast<size_t>(arch_.dense_ffn_dim) * sizeof(float), sc_.ffn_h_off);
    carve(M * static_cast<size_t>(arch_.n_experts) * sizeof(float), sc_.router_logits_off);
    carve(M * max_moe_k * sizeof(int32_t), sc_.topk_ids_off);
    carve(M * max_moe_k * sizeof(float), sc_.topk_w_off);
    carve(M * static_cast<size_t>(arch_.moe_latent_dim) * sizeof(float), sc_.lat_in_off);
    carve(M * static_cast<size_t>(arch_.moe_latent_dim) * sizeof(int8_t), sc_.lat_in_qs_off);
    carve(M * static_cast<size_t>(std::max<int32_t>(1, arch_.moe_latent_dim / 32)) * sizeof(float), sc_.lat_in_qd_off);
    moe_act_bytes_ = M * max_moe_k * static_cast<size_t>(arch_.expert_hidden_dim) * sizeof(float);
    carve(moe_act_bytes_, sc_.moe_act_off);
    carve(M * max_moe_k * static_cast<size_t>(std::max<int32_t>(1, arch_.expert_hidden_dim / 32)) * sizeof(float),
          sc_.moe_act_d_off);
    carve(M * max_moe_k * static_cast<size_t>(arch_.moe_latent_dim) * sizeof(float), sc_.moe_lat_part_off);
    carve(M * static_cast<size_t>(arch_.moe_latent_dim) * sizeof(float), sc_.lat_out_off);
    carve((static_cast<size_t>(arch_.n_experts) + 1u) * sizeof(int32_t), sc_.moe_goff_off);
    carve(static_cast<size_t>(arch_.n_experts) * sizeof(int32_t), sc_.moe_gactive_off);
    carve(M * max_moe_k * sizeof(int32_t), sc_.moe_gm_off);
    carve(M * max_moe_k * sizeof(int32_t), sc_.moe_gslot_off);
    carve(M * max_moe_k * sizeof(float), sc_.moe_gw_off);
    const size_t fitq2_pairs_cap = std::max<size_t>(
        M * static_cast<size_t>(arch_.top_k),
        static_cast<size_t>(std::max<int32_t>(solospec::kMaxBlockSize, solospec::kMaxTreeNodes)) * max_moe_k);
    const size_t fitq2_max_k = static_cast<size_t>(std::max<int32_t>(arch_.moe_latent_dim, arch_.expert_hidden_dim));
    carve(fitq2_pairs_cap * fitq2_max_k * sizeof(int8_t), sc_.fitq2_rot_off);
    carve(fitq2_pairs_cap * std::max<size_t>(1u, fitq2_max_k / 128u) * sizeof(float) * 2u, sc_.fitq2_sum_off);
    // Dedicated dense-trunk FTQ2 scratch (strictly disjoint from FM2E MoE scratch under Dual-Stream Shortcut Overlap!).
    carve(M * max_k * sizeof(int8_t), sc_.fitq2_dense_rot_off);
    carve(M * std::max<size_t>(1u, max_k / 128u) * sizeof(float) * 2u, sc_.fitq2_dense_sum_off);

    // DSA indexer & GPU radix top-K scratch (idx_scores_buf_ is lazy and capped at 64 MiB!)
    carve(M * D * sizeof(float), sc_.idx_qnorm_off);
    carve(M * static_cast<size_t>(arch_.dsa_n_heads * arch_.dsa_head_dim) * sizeof(float), sc_.idx_q_off);
    carve(M * static_cast<size_t>(arch_.dsa_n_heads * arch_.dsa_head_dim) * sizeof(float), sc_.idx_q_rot_off);
    carve(M * static_cast<size_t>(arch_.dsa_head_dim) * sizeof(float), sc_.idx_k_off);
    const size_t ns = static_cast<size_t>(n_slots);
    multi_slots_ptr_cap_ = ns * static_cast<size_t>(kMaxVerifyW);
    carve(M * static_cast<size_t>(arch_.dsa_n_heads) * sizeof(float), sc_.idx_w_off);
    carve(std::max<size_t>(M, multi_slots_ptr_cap_) * static_cast<size_t>(arch_.dsa_topk) * sizeof(int32_t),
          sc_.idx_topk_off);
    const size_t tk_rows = std::max<size_t>(kMaxTopkTileRows, multi_slots_ptr_cap_);
    carve(std::max<size_t>(M, multi_slots_ptr_cap_) * sizeof(int32_t), sc_.dsa_topk_seq_lens_off);
    carve(tk_rows * 8u * sizeof(uint32_t), sc_.dsa_topk_state_off);
    carve(tk_rows * 2048u * sizeof(uint32_t), sc_.dsa_topk_hist_off);

    // FlashDecoding Split-K scratch (up to 16 splits x max(16, max_slots * kMaxVerifyW))
    const size_t flash_rows = std::max<size_t>(16u, multi_slots_ptr_cap_);
    carve(flash_rows * 16u * static_cast<size_t>(std::max(16, arch_.n_heads)) * sizeof(float),
          sc_.flash_part_m_off);
    carve(flash_rows * 16u * static_cast<size_t>(std::max(16, arch_.n_heads)) * sizeof(float),
          sc_.flash_part_l_off);
    carve(flash_rows * 16u * static_cast<size_t>(std::max(16, arch_.n_heads)) *
              static_cast<size_t>(std::max<int32_t>(256, arch_.head_dim)) *
              sizeof(float),
          sc_.flash_part_o_off);

    // Tree verify & SoloSpec block draft scratch
    carve(static_cast<size_t>(solospec::kMaxTreeNodes) * sizeof(int32_t), sc_.tree_parent_off);
    carve(static_cast<size_t>(solospec::kMaxTreeNodes) * sizeof(uint32_t), sc_.tree_ancestry_off);
    carve(static_cast<size_t>(solospec::kMaxBlockSize) * sizeof(float), sc_.draft_depth_w_off);
    carve(4u * 16u * 128u * sizeof(float), sc_.lora_tmp_off);

    // Per-slot device pointer tables for batched multi-slot decode, verify & compact_kv_rows
    const size_t ng = static_cast<size_t>(std::max(1, n_gdp_layers_));
    const size_t nd = static_cast<size_t>(std::max(1, n_dsa_layers_));
    carve(ng * multi_slots_ptr_cap_ * sizeof(uint64_t), sc_.slot_conv_ptrs_off);
    carve(ng * multi_slots_ptr_cap_ * sizeof(uint64_t), sc_.slot_ssm_ptrs_off);
    carve(nd * multi_slots_ptr_cap_ * sizeof(uint64_t), sc_.slot_k_ptrs_off);
    carve(nd * multi_slots_ptr_cap_ * sizeof(uint64_t), sc_.slot_v_ptrs_off);
    carve(nd * multi_slots_ptr_cap_ * sizeof(uint64_t), sc_.slot_idx_k_ptrs_off);
    carve(multi_slots_ptr_cap_ * sizeof(int32_t), sc_.slot_pos_arr_off);
    carve(multi_slots_ptr_cap_ * sizeof(int32_t), sc_.slot_topk_row_arr_off);
    carve(multi_slots_ptr_cap_ * sizeof(int32_t), sc_.slot_sparse_ids_off);
    carve(multi_slots_ptr_cap_ * sizeof(int32_t), sc_.slot_sparse_seq_lens_off);

    // Last hidden state (for single & batched MTP) + MTP scratch + argmax IDs
    mtp_feed_rows_cap_ = std::max<size_t>(ns, std::min<size_t>(M, kMtpFeedRows));
    carve(mtp_feed_rows_cap_ * D * sizeof(float), sc_.trunk_last_h_off);
    carve(ns * D * sizeof(float), sc_.mtp_last_h_off);
    carve(D * sizeof(float), sc_.mtp_saved_h_off);
    carve(mtp_feed_rows_cap_ * 2u * D * sizeof(float), sc_.mtp_cat_off);
    carve(mtp_feed_rows_cap_ * D * sizeof(float), sc_.mtp_res_off);
    carve(std::max<size_t>(M, multi_slots_ptr_cap_) * sizeof(int32_t), sc_.argmax_off);
    carve(static_cast<size_t>(kMaxVerifyW) * sizeof(int32_t), sc_.mtp_chain_toks_off);
    carve(sizeof(float), sc_.mtp_conf_stop_off);
    carve(sizeof(int32_t), sc_.mtp_stop_flag_off);
    carve(sizeof(int32_t), sc_.mtp_valid_count_off);
    const size_t minp_rows_cap = std::max<size_t>(multi_slots_ptr_cap_, 8u);
    carve(minp_rows_cap * sizeof(float), sc_.minp_deltas_off);
    carve(minp_rows_cap * sizeof(int32_t), sc_.minp_cnt_off);
    carve(minp_rows_cap * sizeof(int32_t), sc_.minp_ovf_off);
    carve(minp_rows_cap * sizeof(float), sc_.minp_max_off);
    carve(minp_rows_cap * static_cast<size_t>(kMinpMaxCands) * sizeof(int32_t), sc_.minp_ids_off);
    carve(minp_rows_cap * static_cast<size_t>(kMinpMaxCands) * sizeof(float), sc_.minp_logits_off);

    if (!kfd_->alloc_coherent_uma(align_up(off, 4096u), 2ull << 20, scratch_buf_, err)) return false;
    const size_t min_logits =
        opts_.enable_solospec ? static_cast<size_t>(solospec::kMaxBlockSize)
                              : static_cast<size_t>(solospec::kMaxTreeNodes);
    const size_t logit_rows_cap = std::max<size_t>(min_logits, multi_slots_ptr_cap_);
    if (!kfd_->alloc_coherent_uma(logit_rows_cap * static_cast<size_t>(arch_.vocab_size) * sizeof(float),
                                  2ull << 20, logits_buf_, err)) {
      return false;
    }
    if (!kfd_->alloc_coherent_uma(4ull << 20, 2ull << 20, kernarg_buf_, err)) return false;
    return true;
  }

  bool restore_gdp_from_trace(SlotState& sl, int32_t keep_idx, std::string& err) {
    if (n_gdp_layers_ <= 0 || !gdp_ssm_trace_buf_.cpu_ptr || !sl.gdp_ssm_buf.va ||
        keep_idx < 0 || keep_idx >= solospec::kMaxTreeNodes) {
      return true;
    }
    uint8_t* ka_host = kernarg_buf_.cpu_bytes();
    const uint64_t ka_va = kernarg_buf_.va;
    size_t ka_off = 0;
    const auto hctx = kfd_->hidden_kernarg_context();
    std::vector<catalyst::AqlKernelDispatchPacket> pkts;
    pkts.reserve(static_cast<size_t>(n_gdp_layers_) * 2u);

    auto push_copy = [&](uint64_t src_va, uint64_t dst_va, size_t n_bytes) -> bool {
      const int32_t n_f32 = static_cast<int32_t>(n_bytes / sizeof(float));
      const uint32_t gx = static_cast<uint32_t>(((n_f32 + 3) / 4 + 255) / 256);
      const size_t align = std::max<size_t>(16u, k_.copy_f32->kernarg_segment_align);
      ka_off = align_up(ka_off, align);
      catalyst::KernargPacker kp(*k_.copy_f32, std::span<uint8_t>(ka_host + ka_off, k_.copy_f32->kernarg_segment_size));
      if (!kp.push_ptr(src_va, err) || !kp.push_ptr(dst_va, err) || !kp.push<int32_t>(n_f32, err) ||
          !kp.finalize(gx, 1, 1, 256, 1, 1, err, hctx)) {
        return false;
      }
      catalyst::AqlKernelDispatchPacket pkt{};
      if (!kfd_->make_dispatch_packet(hsaco_, *k_.copy_f32, ka_va + ka_off, gx, 1, 1, 256, 1, 1, pkt, err)) {
        return false;
      }
      pkts.push_back(pkt);
      ka_off += k_.copy_f32->kernarg_segment_size;
      return true;
    };

    for (int32_t g = 0; g < n_gdp_layers_; ++g) {
      const size_t stride_slots = static_cast<size_t>(solospec::kMaxTreeNodes);
      const size_t ssm_slot = (static_cast<size_t>(g) * stride_slots + static_cast<size_t>(keep_idx)) * gdp_ssm_layer_bytes_;
      const size_t ssm_dst = static_cast<size_t>(g) * gdp_ssm_layer_bytes_;
      const size_t conv_slot = (static_cast<size_t>(g) * stride_slots + static_cast<size_t>(keep_idx)) * gdp_conv_layer_bytes_;
      const size_t conv_dst = static_cast<size_t>(g) * gdp_conv_layer_bytes_;
      if (!push_copy(gdp_ssm_trace_buf_.va + ssm_slot, sl.gdp_ssm_buf.va + ssm_dst, gdp_ssm_layer_bytes_) ||
          !push_copy(gdp_conv_trace_buf_.va + conv_slot, sl.gdp_conv_buf.va + conv_dst, gdp_conv_layer_bytes_)) {
        return false;
      }
    }
    return kfd_->submit_raw_burst(pkts, /*wait_completion=*/true, err);
  }

  // 1-launch GPU restore of all GDP layers from 4-token BF16 solo verify trace.
  bool restore_gdp_from_solo_bf16_trace(SlotState& sl, int32_t keep_idx, std::string& err) {
    constexpr int32_t kSoloTraceSlots = kMaxVerifyW - 1;
    if (n_gdp_layers_ <= 0 || !gdp_solo_ssm_trace_bf16_buf_.cpu_ptr || !sl.gdp_ssm_buf.va ||
        keep_idx < 0 || keep_idx >= kSoloTraceSlots) {
      return true;
    }
    if (!k_.gdp_restore_solo_bf16_trace) {
      err = "HSACO missing k_nc_gdp_restore_solo_bf16_trace";
      return false;
    }
    const int32_t total_conv = static_cast<int32_t>(gdp_conv_layer_bytes_ / (3u * sizeof(float)));
    const auto hctx = kfd_->hidden_kernarg_context();
    const auto* ki = k_.gdp_restore_solo_bf16_trace;
    catalyst::KernargPacker kp(*ki, std::span<uint8_t>(kernarg_buf_.cpu_bytes(), ki->kernarg_segment_size));
    if (!kp.push_ptr(sl.gdp_conv_buf.va, err) ||
        !kp.push_ptr(sl.gdp_ssm_buf.va, err) ||
        !kp.push_ptr(gdp_solo_conv_trace_buf_.va, err) ||
        !kp.push_ptr(gdp_solo_ssm_trace_bf16_buf_.va, err) ||
        !kp.push<int32_t>(keep_idx, err) ||
        !kp.push<int32_t>(kSoloTraceSlots, err) ||
        !kp.push<int32_t>(arch_.gdp_n_v_heads, err) ||
        !kp.push<int32_t>(total_conv, err) ||
        !kp.finalize(static_cast<uint32_t>(arch_.gdp_n_v_heads), 1u,
                     static_cast<uint32_t>(n_gdp_layers_), 256, 1, 1, err, hctx)) {
      return false;
    }
    catalyst::AqlKernelDispatchPacket pkt{};
    if (!kfd_->make_dispatch_packet(hsaco_, *ki, kernarg_buf_.va,
                                    static_cast<uint32_t>(arch_.gdp_n_v_heads), 1u,
                                    static_cast<uint32_t>(n_gdp_layers_),
                                    256, 1, 1, pkt, err)) {
      return false;
    }
    return kfd_->submit_raw_burst(std::span<catalyst::AqlKernelDispatchPacket>(&pkt, 1),
                                  /*wait_completion=*/true, err);
  }

  // Exact full-vocab lm_head fallback when shortlist boundary overflow / low margin triggers.
  bool fallback_full_lm_head_aql(int32_t n_final, int32_t n_logit_rows, bool use_minp, std::string& err) {
    const int32_t D = arch_.dim;
    const int32_t V = arch_.vocab_size;
    const size_t need_logit_bytes =
        static_cast<size_t>(n_logit_rows) * static_cast<size_t>(V) * sizeof(float);
    if (need_logit_bytes > logits_buf_.size) {
      kfd_->free_buffer(logits_buf_);
      if (!kfd_->alloc_coherent_uma(need_logit_bytes, 2ull << 20, logits_buf_, err)) return false;
    }
    const int32_t logit_row_off = n_final - n_logit_rows;
    const uint64_t ln_f32 = scratch_buf_.va + sc_.norm1_f32_off + static_cast<size_t>(logit_row_off) * D * sizeof(float);
    const uint64_t ln_qs  = scratch_buf_.va + sc_.x_qs_off + static_cast<size_t>(logit_row_off) * D;
    const uint64_t ln_qd  = scratch_buf_.va + sc_.x_qd_off + static_cast<size_t>(logit_row_off) * (D / 32) * sizeof(float);
    const uint64_t ln_bf  = scratch_buf_.va + sc_.x_bf16_off + static_cast<size_t>(logit_row_off) * D * sizeof(uint16_t);

    uint8_t* ka_host = kernarg_buf_.cpu_bytes();
    const uint64_t ka_va = kernarg_buf_.va;
    size_t ka_off = 0;
    const auto hctx = kfd_->hidden_kernarg_context();
    std::vector<catalyst::AqlKernelDispatchPacket> pkts;
    pkts.reserve(4);
    auto emit_fb = [&](const catalyst::AqlKernelInfo* ki,
                       uint32_t gx, uint32_t gy, uint32_t gz,
                       uint16_t bx, uint16_t by, uint16_t bz,
                       auto&& pack_fn) -> bool {
      ka_off = align_up(ka_off, std::max<size_t>(16u, ki->kernarg_segment_align));
      catalyst::KernargPacker kp(*ki, std::span<uint8_t>(ka_host + ka_off, ki->kernarg_segment_size));
      if (!pack_fn(kp) || !kp.finalize(gx, gy, gz, bx, by, bz, err, hctx)) return false;
      catalyst::AqlKernelDispatchPacket pkt{};
      if (!kfd_->make_dispatch_packet(hsaco_, *ki, ka_va + ka_off, gx, gy, gz, bx, by, bz, pkt, err)) return false;
      pkts.push_back(pkt);
      ka_off += ki->kernarg_segment_size;
      return true;
    };

    if (dev_output_w_.kind == MatKind::Q8Soa) {
      if (n_logit_rows == 1) {
        if (!emit_fb(k_.q8_gemv_m1, static_cast<uint32_t>((V + 7) / 8), 1, 1, 128, 1, 1,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(dev_output_w_.va, err) && kp.push_ptr(dev_output_w_.sc_va, err) &&
                              kp.push<int32_t>(dev_output_w_.sc_stride, err) && kp.push_ptr(0ull, err) &&
                              kp.push_ptr(ln_qs, err) && kp.push_ptr(ln_qd, err) &&
                              kp.push_ptr(logits_buf_.va, err) && kp.push<int32_t>(V, err) &&
                              kp.push<int32_t>(D, err) && kp.push<int32_t>(0, err);
                     })) return false;
      } else if (n_logit_rows <= 4) {
        if (!emit_fb(k_.q8_gemv_m4, static_cast<uint32_t>((V + 7) / 8), 1, 1, 128, 1, 1,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(dev_output_w_.va, err) && kp.push_ptr(dev_output_w_.sc_va, err) &&
                              kp.push<int32_t>(dev_output_w_.sc_stride, err) &&
                              kp.push_ptr(ln_qs, err) && kp.push_ptr(ln_qd, err) &&
                              kp.push_ptr(logits_buf_.va, err) && kp.push<int32_t>(n_logit_rows, err) &&
                              kp.push<int32_t>(V, err) && kp.push<int32_t>(D, err) && kp.push<int32_t>(0, err);
                     })) return false;
      } else {
        if (!emit_fb(k_.q8_gemv_m8, static_cast<uint32_t>((V + 7) / 8), 1, 1, 128, 1, 1,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(dev_output_w_.va, err) && kp.push_ptr(dev_output_w_.sc_va, err) &&
                              kp.push<int32_t>(dev_output_w_.sc_stride, err) &&
                              kp.push_ptr(ln_qs, err) && kp.push_ptr(ln_qd, err) &&
                              kp.push_ptr(logits_buf_.va, err) && kp.push<int32_t>(n_logit_rows, err) &&
                              kp.push<int32_t>(V, err) && kp.push<int32_t>(D, err) && kp.push<int32_t>(0, err);
                     })) return false;
      }
    } else if (dev_output_w_.kind == MatKind::BF16) {
      if (n_logit_rows == 1) {
        if (!emit_fb(k_.bf16_gemv_m1, static_cast<uint32_t>((V + 7) / 8), 1, 1, 128, 1, 1,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(dev_output_w_.va, err) && kp.push_ptr(0ull, err) &&
                              kp.push_ptr(ln_f32, err) && kp.push_ptr(logits_buf_.va, err) &&
                              kp.push<int32_t>(V, err) && kp.push<int32_t>(D, err) && kp.push<int32_t>(0, err);
                     })) return false;
      } else if (n_logit_rows <= 4 && (D & 7) == 0) {
        if (!emit_fb(k_.bf16_gemv_m4, static_cast<uint32_t>((V + 3) / 4), 1, 1, 128, 1, 1,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(dev_output_w_.va, err) && kp.push_ptr(ln_f32, err) &&
                              kp.push_ptr(logits_buf_.va, err) && kp.push<int32_t>(n_logit_rows, err) &&
                              kp.push<int32_t>(V, err) && kp.push<int32_t>(D, err) && kp.push<int32_t>(0, err);
                     })) return false;
      } else if ((D & 63) == 0 && ln_bf != 0) {
        if (!emit_fb(k_.bf16_wmma16, static_cast<uint32_t>((V + 15) / 16), 1, 1, 32, 1, 1,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(dev_output_w_.va, err) && kp.push_ptr(ln_bf, err) &&
                              kp.push_ptr(logits_buf_.va, err) && kp.push<int32_t>(n_logit_rows, err) &&
                              kp.push<int32_t>(V, err) && kp.push<int32_t>(D, err) && kp.push<int32_t>(0, err);
                     })) return false;
      } else {
        if (!emit_fb(k_.bf16_gemv_multi, static_cast<uint32_t>((V + 7) / 8),
                     static_cast<uint32_t>((n_logit_rows + 7) / 8), 1, 128, 1, 1,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(dev_output_w_.va, err) && kp.push_ptr(0ull, err) &&
                              kp.push_ptr(ln_f32, err) && kp.push_ptr(logits_buf_.va, err) &&
                              kp.push<int32_t>(n_logit_rows, err) && kp.push<int32_t>(V, err) &&
                              kp.push<int32_t>(D, err) && kp.push<int32_t>(0, err);
                     })) return false;
      }
    } else {
      err = "fallback_full_lm_head_aql unsupported output weight kind";
      return false;
    }

    if (use_minp && k_.logits_minp_extract) {
      if (!emit_fb(k_.logits_minp_extract, static_cast<uint32_t>(n_logit_rows), 1, 1, 256, 1, 1,
                   [&](catalyst::KernargPacker& kp) {
                     return kp.push_ptr(logits_buf_.va, err) &&
                            kp.push_ptr(scratch_buf_.va + sc_.minp_deltas_off, err) &&
                            kp.push_ptr(scratch_buf_.va + sc_.minp_cnt_off, err) &&
                            kp.push_ptr(scratch_buf_.va + sc_.minp_ovf_off, err) &&
                            kp.push_ptr(scratch_buf_.va + sc_.argmax_off, err) &&
                            kp.push_ptr(scratch_buf_.va + sc_.minp_max_off, err) &&
                            kp.push_ptr(scratch_buf_.va + sc_.minp_ids_off, err) &&
                            kp.push_ptr(scratch_buf_.va + sc_.minp_logits_off, err) &&
                            kp.push<int32_t>(n_logit_rows, err) &&
                            kp.push<int32_t>(V, err) &&
                            kp.push<int32_t>(kMinpMaxCands, err);
                   })) return false;
    } else {
      if (!emit_fb(k_.argmax_f32, static_cast<uint32_t>(n_logit_rows), 1, 1, 256, 1, 1,
                   [&](catalyst::KernargPacker& kp) {
                     return kp.push_ptr(logits_buf_.va, err) &&
                            kp.push_ptr(scratch_buf_.va + sc_.argmax_off, err) &&
                            kp.push<int32_t>(n_logit_rows, err) &&
                            kp.push<int32_t>(V, err);
                   })) return false;
    }
    if (!kfd_->submit_raw_burst(pkts, /*wait_completion=*/true, err)) return false;
    std::atomic_thread_fence(std::memory_order_acquire);
    return true;
  }

  [[nodiscard]] bool shortlist_any_overflow(int32_t n_logit_rows) const noexcept {
    const auto* ovf = reinterpret_cast<const int32_t*>(scratch_buf_.cpu_bytes() + sc_.minp_ovf_off);
    for (int32_t r = 0; r < n_logit_rows; ++r) {
      if (ovf[r] != 0) return true;
    }
    return false;
  }

  void layer_kv_va(const SlotState& sl, int32_t dsa_idx, uint64_t& out_k_va, uint64_t& out_v_va) const noexcept {
    const int32_t pi = layer_kv_pool_idx(dsa_idx);
    if (layer_kv_is_tq4(dsa_idx)) {
      out_k_va = sl.dsa_k_tq4_buf.va + static_cast<size_t>(pi) * dsa_kv_tq4_layer_bytes_;
      out_v_va = sl.dsa_v_tq4_buf.va + static_cast<size_t>(pi) * dsa_kv_tq4_layer_bytes_;
    } else {
      out_k_va = sl.dsa_k_f16_buf.va + static_cast<size_t>(pi) * dsa_kv_f16_layer_bytes_;
      out_v_va = sl.dsa_v_f16_buf.va + static_cast<size_t>(pi) * dsa_kv_f16_layer_bytes_;
    }
  }

  bool ensure_dsa_kv_backed(SlotState& sl, int32_t needed_tokens, std::string& err) {
    if (!elastic_kv_active_ || n_dsa_layers_ <= 0 || needed_tokens <= 0) return true;
    const size_t need_pages =
        (static_cast<size_t>(needed_tokens) + kv_page_tokens_ - 1u) / kv_page_tokens_;
    if (need_pages > dsa_kv_pages_) {
      err = "NemoChonk elastic KV page outside reservation";
      return false;
    }
    while (sl.dsa_backed_pages < need_pages) {
      const size_t p = sl.dsa_backed_pages;
      if (n_dsa_tq4_layers_ > 0 && !sl.dsa_kv_tq4_bands.acquire(p, err)) return false;
      if (n_dsa_f16_layers_ > 0 && !sl.dsa_kv_f16_bands.acquire(p, err)) {
        if (n_dsa_tq4_layers_ > 0) sl.dsa_kv_tq4_bands.release(p);
        return false;
      }
      if (n_dsa_idx_layers_ > 0 && !sl.dsa_idx_bands.acquire(p, err)) {
        if (n_dsa_f16_layers_ > 0) sl.dsa_kv_f16_bands.release(p);
        if (n_dsa_tq4_layers_ > 0) sl.dsa_kv_tq4_bands.release(p);
        return false;
      }
      ++sl.dsa_backed_pages;
    }
    return true;
  }

  bool ensure_idx_scores_backed(size_t need_bytes, std::string& err) {
    if (need_bytes <= idx_scores_buf_.size && idx_scores_buf_.cpu_ptr) return true;
    kfd_->free_buffer(idx_scores_buf_);
    const size_t alloc_bytes = align_up(std::max<size_t>(4096u, need_bytes), 4096u);
    return kfd_->alloc_coherent_uma(alloc_bytes, 2ull << 20, idx_scores_buf_, err);
  }

  bool forward_trunk_chunk(
      std::span<const int32_t> tokens,
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_last_logits,
      std::vector<float>* out_all_h,
      std::string& err,
      std::vector<std::vector<float>>* out_all_logits = nullptr,
      const VisionScatterView* vis_scatter = nullptr) {
    return forward_trunk_chunk_impl(tokens, n_logit_rows, out_argmax, out_last_logits, out_all_h,
                                    std::span<const int32_t>{}, out_all_logits, false, err,
                                    vis_scatter);
  }

  bool forward_slots_aql(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> tokens,
      std::vector<int32_t>& out_argmax,
      std::vector<std::vector<float>>* out_logits,
      std::string& err) {
    return forward_trunk_chunk_impl(tokens, static_cast<int32_t>(tokens.size()), out_argmax,
                                    nullptr, nullptr, slot_ids, out_logits, false, err, nullptr);
  }

  bool ensure_slots_trace_backed(int32_t B, int32_t wm1, std::string& err) {
    if (n_gdp_layers_ <= 0 || B <= 0 || wm1 <= 0) return true;
    if (slots_trace_ssm_buf_.cpu_ptr && slots_trace_conv_buf_.cpu_ptr && slots_keep_buf_.cpu_ptr &&
        B <= slots_trace_cap_b_ && wm1 <= slots_trace_cap_wm1_) {
      return true;
    }
    const int32_t cap_b = std::max(B, slots_trace_cap_b_);
    const int32_t cap_w = std::max(wm1, slots_trace_cap_wm1_);
    const size_t n_snaps = static_cast<size_t>(n_gdp_layers_) * static_cast<size_t>(cap_b) * static_cast<size_t>(cap_w);
    kfd_->free_buffer(slots_trace_ssm_buf_);
    kfd_->free_buffer(slots_trace_conv_buf_);
    kfd_->free_buffer(slots_keep_buf_);
    if (!kfd_->alloc_coherent_uma(n_snaps * (gdp_ssm_layer_bytes_ / 2u), 2ull << 20, slots_trace_ssm_buf_, err) ||
        !kfd_->alloc_coherent_uma(n_snaps * gdp_conv_layer_bytes_, 2ull << 20, slots_trace_conv_buf_, err) ||
        !kfd_->alloc_coherent_uma(std::max<size_t>(4096u, static_cast<size_t>(cap_b) * sizeof(int32_t)),
                                  4096u, slots_keep_buf_, err)) {
      kfd_->free_buffer(slots_trace_ssm_buf_);
      kfd_->free_buffer(slots_trace_conv_buf_);
      kfd_->free_buffer(slots_keep_buf_);
      slots_trace_cap_b_ = 0;
      slots_trace_cap_wm1_ = 0;
      return false;
    }
    slots_trace_cap_b_ = cap_b;
    slots_trace_cap_wm1_ = cap_w;
    return true;
  }

  void populate_minp_rows(int32_t n_rows, std::vector<MinpRowData>& out_rows,
                          int32_t eff_vocab = 0, bool is_draft_vocab = false) const {
    const uint8_t* sb = scratch_buf_.cpu_bytes();
    const auto* cnt = reinterpret_cast<const int32_t*>(sb + sc_.minp_cnt_off);
    const auto* ovf = reinterpret_cast<const int32_t*>(sb + sc_.minp_ovf_off);
    const auto* best = reinterpret_cast<const int32_t*>(sb + sc_.argmax_off);
    const auto* mx = reinterpret_cast<const float*>(sb + sc_.minp_max_off);
    const auto* ids_base = reinterpret_cast<const int32_t*>(sb + sc_.minp_ids_off);
    const auto* lg_base = reinterpret_cast<const float*>(sb + sc_.minp_logits_off);
    const auto* full_base = static_cast<const float*>(logits_buf_.cpu_ptr);
    const int32_t V_i = (eff_vocab > 0) ? eff_vocab : arch_.vocab_size;
    const size_t V = static_cast<size_t>(V_i);
    out_rows.resize(static_cast<size_t>(n_rows));
    for (int32_t r = 0; r < n_rows; ++r) {
      auto& d = out_rows[static_cast<size_t>(r)];
      d.count = cnt[r];
      d.overflow = ovf[r];
      d.best_id = best[r];
      d.max_logit = mx[r];
      d.ids = std::span<const int32_t>(ids_base + static_cast<size_t>(r) * kMinpMaxCands,
                                       static_cast<size_t>(std::max(0, d.count)));
      d.logits = std::span<const float>(lg_base + static_cast<size_t>(r) * kMinpMaxCands,
                                        static_cast<size_t>(std::max(0, d.count)));
      d.raw_full_row = (d.overflow != 0) ? (full_base + static_cast<size_t>(r) * V) : nullptr;
      d.vocab_size = V_i;
      d.is_draft_vocab = is_draft_vocab;
    }
  }

  bool forward_verify_slots_aql(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> flat_tokens,
      int32_t W,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_flat_logits,
      const std::span<const float>* minp_deltas,
      std::vector<MinpRowData>* out_minp_rows,
      std::string& err) {
    if (!supports_batched_mtp()) {
      err = "NemoChonk batched MTP kernels missing in HSACO";
      return false;
    }
    if (slot_ids.empty() || W < 2 || W > kMaxVerifyW ||
        flat_tokens.size() != slot_ids.size() * static_cast<size_t>(W)) {
      err = "forward_verify_slots invalid dimensions";
      return false;
    }
    const int32_t B = static_cast<int32_t>(slot_ids.size());
    if (B > max_slots()) {
      err = "forward_verify_slots exceeds max_slots";
      return false;
    }
    if (static_cast<int64_t>(B) * static_cast<int64_t>(W) > static_cast<int64_t>(opts_.max_batch)) {
      err = "forward_verify_slots B*W exceeds max_batch";
      return false;
    }
    if (out_minp_rows) {
      if (!k_.logits_minp_extract || !minp_deltas ||
          static_cast<int32_t>(minp_deltas->size()) != B * W) {
        err = "forward_verify_slots_minp unavailable or mismatched deltas";
        return false;
      }
      std::memcpy(scratch_buf_.cpu_bytes() + sc_.minp_deltas_off, minp_deltas->data(),
                  static_cast<size_t>(B * W) * sizeof(float));
    }
    if (!ensure_slots_trace_backed(B, W - 1, err)) return false;
    return forward_trunk_chunk_impl(flat_tokens, B * W, out_argmax, nullptr, nullptr,
                                    slot_ids, nullptr, false, err, nullptr, W,
                                    out_flat_logits, out_minp_rows);
  }

  bool rollback_verify_slots_aql(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> base_pos,
      int32_t W,
      std::span<const int32_t> keep_arr,
      std::string& err) {
    const int32_t B = static_cast<int32_t>(slot_ids.size());
    if (B <= 0 || W < 2 || W > kMaxVerifyW ||
        static_cast<int32_t>(base_pos.size()) != B ||
        static_cast<int32_t>(keep_arr.size()) != B) {
      err = "rollback_verify_slots invalid args";
      return false;
    }
    bool any_rollback = false;
    for (int32_t i = 0; i < B; ++i) {
      if (keep_arr[static_cast<size_t>(i)] < 1 || keep_arr[static_cast<size_t>(i)] > W) {
        err = "rollback_verify_slots invalid keep count";
        return false;
      }
      if (keep_arr[static_cast<size_t>(i)] < W) any_rollback = true;
    }
    if (any_rollback && n_gdp_layers_ > 0) {
      std::memcpy(slots_keep_buf_.cpu_bytes(), keep_arr.data(), static_cast<size_t>(B) * sizeof(int32_t));
      std::atomic_thread_fence(std::memory_order_release);
      const int32_t total_conv = static_cast<int32_t>(gdp_conv_layer_bytes_ / (3u * sizeof(float)));
      const auto hctx = kfd_->hidden_kernarg_context();
      const auto* ki = k_.gdp_restore_slots_trace;
      catalyst::KernargPacker kp(*ki, std::span<uint8_t>(kernarg_buf_.cpu_bytes(), ki->kernarg_segment_size));
      if (!kp.push_ptr(scratch_buf_.va + sc_.slot_conv_ptrs_off, err) ||
          !kp.push_ptr(scratch_buf_.va + sc_.slot_ssm_ptrs_off, err) ||
          !kp.push_ptr(slots_trace_conv_buf_.va, err) ||
          !kp.push_ptr(slots_trace_ssm_buf_.va, err) ||
          !kp.push_ptr(slots_keep_buf_.va, err) ||
          !kp.push<int32_t>(B, err) ||
          !kp.push<int32_t>(static_cast<int32_t>(multi_slots_ptr_cap_), err) ||
          !kp.push<int32_t>(W, err) ||
          !kp.push<int32_t>(arch_.gdp_n_v_heads, err) ||
          !kp.push<int32_t>(total_conv, err) ||
          !kp.finalize(static_cast<uint32_t>(arch_.gdp_n_v_heads), static_cast<uint32_t>(B),
                       static_cast<uint32_t>(n_gdp_layers_), 256, 1, 1, err, hctx)) {
        return false;
      }
      catalyst::AqlKernelDispatchPacket pkt{};
      if (!kfd_->make_dispatch_packet(hsaco_, *ki, kernarg_buf_.va,
                                      static_cast<uint32_t>(arch_.gdp_n_v_heads),
                                      static_cast<uint32_t>(B),
                                      static_cast<uint32_t>(n_gdp_layers_),
                                      256, 1, 1, pkt, err) ||
          !kfd_->submit_raw_burst(std::span<catalyst::AqlKernelDispatchPacket>(&pkt, 1),
                                  /*wait_completion=*/true, err)) {
        return false;
      }
      std::atomic_thread_fence(std::memory_order_acquire);
    }
    const int32_t D = arch_.dim;
    const float* final_h_ptr = reinterpret_cast<const float*>(scratch_buf_.cpu_bytes() + sc_.norm1_f32_off);
    for (int32_t i = 0; i < B; ++i) {
      auto& ms = slots_[static_cast<size_t>(slot_ids[static_cast<size_t>(i)])];
      const int32_t k = keep_arr[static_cast<size_t>(i)];
      const int32_t row = i * W + (k - 1);
      std::memcpy(ms.trunk_last_h.data(),
                  final_h_ptr + static_cast<size_t>(row) * D,
                  static_cast<size_t>(D) * sizeof(float));
      ms.cur_pos = base_pos[static_cast<size_t>(i)] + k;
      ms.mtp_pos = std::max(0, ms.cur_pos - 1);
    }
    return true;
  }

  bool forward_trunk_chunk_impl(
      std::span<const int32_t> tokens,
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_last_logits,
      std::vector<float>* out_all_h,
      std::span<const int32_t> multi_slots,
      std::vector<std::vector<float>>* out_all_logits,
      bool tree_mode,
      std::string& err,
      const VisionScatterView* vis_scatter = nullptr,
      int32_t multi_verify_w = 1,
      std::vector<float>* out_flat_logits = nullptr,
      std::vector<MinpRowData>* out_minp_rows = nullptr) {
    const bool is_multi = !multi_slots.empty();
    const bool is_multi_verify = (is_multi && multi_verify_w > 1);
    const bool has_vis_scatter = (vis_scatter != nullptr && vis_scatter->n_rows > 0);
    if (has_vis_scatter && is_multi) {
      err = "NemoChonk multimodal scatter is not supported in multi-slot decode";
      return false;
    }
    const int32_t M = static_cast<int32_t>(tokens.size());
    const int32_t B_multi = static_cast<int32_t>(multi_slots.size());
    const int32_t W_verify = is_multi_verify ? multi_verify_w : 1;
    const int32_t D = arch_.dim;
    const int32_t S = arch_.num_residuals;
    auto& sl = slots_[static_cast<size_t>(active_slot_)];
    const int32_t pos0 = is_multi ? 0 : sl.cur_pos;
    int32_t n_sparse_slots = 0;
    int32_t max_sparse_seq = 0;
    int32_t max_slot_seq = 0;

    int32_t sparse_tile_rows = M;
    const bool sparse_dsa = (!is_multi && (pos0 + M) > arch_.dsa_topk);
    const int32_t single_kv_stride = pos0 + M;
    if (is_multi) {
      const size_t ns = multi_slots_ptr_cap_;
      auto* conv_ptrs = reinterpret_cast<uint64_t*>(scratch_buf_.cpu_bytes() + sc_.slot_conv_ptrs_off);
      auto* ssm_ptrs = reinterpret_cast<uint64_t*>(scratch_buf_.cpu_bytes() + sc_.slot_ssm_ptrs_off);
      auto* k_ptrs = reinterpret_cast<uint64_t*>(scratch_buf_.cpu_bytes() + sc_.slot_k_ptrs_off);
      auto* v_ptrs = reinterpret_cast<uint64_t*>(scratch_buf_.cpu_bytes() + sc_.slot_v_ptrs_off);
      auto* ik_ptrs = reinterpret_cast<uint64_t*>(scratch_buf_.cpu_bytes() + sc_.slot_idx_k_ptrs_off);
      auto* pos_arr = reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.slot_pos_arr_off);
      auto* tk_row = reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.slot_topk_row_arr_off);
      auto* sp_ids = reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.slot_sparse_ids_off);
      auto* sp_lens = reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.slot_sparse_seq_lens_off);
      for (int32_t b = 0; b < B_multi; ++b) {
        auto& ms = slots_[static_cast<size_t>(multi_slots[static_cast<size_t>(b)])];
        if (!ensure_slot_gdp_backed(ms, err)) return false;
        if (!ensure_dsa_kv_backed(ms, ms.cur_pos + W_verify, err)) return false;
        for (int32_t g = 0; g < n_gdp_layers_; ++g) {
          conv_ptrs[static_cast<size_t>(g) * ns + static_cast<size_t>(b)] =
              ms.gdp_conv_buf.va + static_cast<size_t>(g) * gdp_conv_layer_bytes_;
          ssm_ptrs[static_cast<size_t>(g) * ns + static_cast<size_t>(b)] =
              ms.gdp_ssm_buf.va + static_cast<size_t>(g) * gdp_ssm_layer_bytes_;
        }
        for (int32_t w = 0; w < W_verify; ++w) {
          const int32_t row = b * W_verify + w;
          const int32_t cur_p = ms.cur_pos + w;
          pos_arr[row] = cur_p;
          const int32_t slen = cur_p + 1;
          max_slot_seq = std::max(max_slot_seq, slen);
          if (slen > arch_.dsa_topk) {
            tk_row[row] = n_sparse_slots;
            sp_ids[n_sparse_slots] = row;
            sp_lens[n_sparse_slots] = slen;
            max_sparse_seq = std::max(max_sparse_seq, slen);
            ++n_sparse_slots;
          } else {
            tk_row[row] = -1;
          }
          for (int32_t d = 0; d < n_dsa_layers_; ++d) {
            uint64_t kva = 0, vva = 0;
            layer_kv_va(ms, d, kva, vva);
            k_ptrs[static_cast<size_t>(d) * ns + static_cast<size_t>(row)] = kva;
            v_ptrs[static_cast<size_t>(d) * ns + static_cast<size_t>(row)] = vva;
          }
          for (int32_t bl = 0; bl < arch_.n_blocks; ++bl) {
            const auto& db = dev_blocks_[static_cast<size_t>(bl)];
            if (db.has_dsa_indexer && db.dsa_idx_k_idx >= 0) {
              ik_ptrs[static_cast<size_t>(db.dsa_idx_k_idx) * ns + static_cast<size_t>(row)] =
                  ms.dsa_idx_k_buf.va + static_cast<size_t>(db.dsa_idx_k_idx) * dsa_idx_layer_bytes_;
            }
          }
        }
      }
      if (n_sparse_slots > 0) {
        const size_t need_scores =
            static_cast<size_t>(n_sparse_slots) * static_cast<size_t>(max_sparse_seq) * sizeof(float);
        if (!ensure_idx_scores_backed(need_scores, err)) return false;
      }
    } else {
      if (!ensure_slot_gdp_backed(sl, err)) return false;
      if (!ensure_dsa_kv_backed(sl, pos0 + M, err)) return false;
      if (sparse_dsa) {
        const size_t row_bytes = static_cast<size_t>(single_kv_stride) * sizeof(float);
        sparse_tile_rows = std::max<int32_t>(
            1, std::min<int32_t>(M, std::min<int32_t>(kMaxTopkTileRows,
                                                      static_cast<int32_t>(kMaxIdxScoresBytes / row_bytes))));
        if (!ensure_idx_scores_backed(static_cast<size_t>(sparse_tile_rows) * row_bytes, err)) return false;
        auto* seq_lens = reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.dsa_topk_seq_lens_off);
        for (int32_t m = 0; m < M; ++m) seq_lens[m] = pos0 + m + 1;
      }
    }

    std::memcpy(scratch_buf_.cpu_bytes() + sc_.tok_off, tokens.data(),
                static_cast<size_t>(M) * sizeof(int32_t));
    // Fast-path Pre-Baked AQL Ring for single-slot M=1..5 decode / MTP verify (dense AND sparse > dsa_topk):
    const int32_t flash_regime = sparse_dsa ? 2 : ((!is_multi && (pos0 + 1 >= 256)) ? 1 : 0);
    const bool want_dense_logits =
        (out_last_logits != nullptr || out_all_logits != nullptr || out_flat_logits != nullptr);
    const bool use_shortlist =
        (sl_ready_ && !want_dense_logits && n_logit_rows >= 1 && n_logit_rows <= 8);
    const bool can_use_baked =
        (!has_vis_scatter && !tree_mode && !is_multi && M >= 1 && M <= kMaxVerifyW && n_logit_rows == M &&
         out_all_h == nullptr && out_all_logits == nullptr &&
         !(sl_ready_ && want_dense_logits) &&
         (!sparse_dsa || sparse_tile_rows == M));
    if ((can_use_baked || use_shortlist) && out_minp_rows == nullptr &&
        (k_.logits_minp_extract != nullptr || k_.shortlist_minp_extract != nullptr)) {
      auto* deltas = reinterpret_cast<float*>(scratch_buf_.cpu_bytes() + sc_.minp_deltas_off);
      for (int32_t m = 0; m < n_logit_rows; ++m) deltas[m] = 1.0f;
    }
    std::atomic_thread_fence(std::memory_order_release);

    if (can_use_baked && sl.baked_plans[M][flash_regime].valid) {
      auto& bp = sl.baked_plans[M][flash_regime];
      uint8_t* bk = bp.ka_buf.cpu_bytes();
      for (size_t off : bp.pos0_patch_offs) {
        std::memcpy(bk + off, &pos0, sizeof(int32_t));
      }
      for (size_t off : bp.kv_stride_patch_offs) {
        std::memcpy(bk + off, &single_kv_stride, sizeof(int32_t));
      }
      const uint64_t is_va = idx_scores_buf_.va;
      for (size_t off : bp.idx_scores_va_patch_offs) {
        std::memcpy(bk + off, &is_va, sizeof(uint64_t));
      }
      std::atomic_thread_fence(std::memory_order_release);
      if (!kfd_->submit_raw_burst(bp.pkts, /*wait_completion=*/true, err)) return false;
      std::atomic_thread_fence(std::memory_order_acquire);

      if (use_shortlist && shortlist_any_overflow(M)) {
        if (!fallback_full_lm_head_aql(M, M, out_minp_rows != nullptr, err)) return false;
      }

      const float* final_h_ptr = reinterpret_cast<const float*>(scratch_buf_.cpu_bytes() + sc_.norm1_f32_off);
      std::memcpy(sl.trunk_last_h.data(),
                  final_h_ptr + static_cast<size_t>(M - 1) * D,
                  static_cast<size_t>(D) * sizeof(float));
      out_argmax.resize(static_cast<size_t>(M));
      std::memcpy(out_argmax.data(), scratch_buf_.cpu_bytes() + sc_.argmax_off,
                  static_cast<size_t>(M) * sizeof(int32_t));
      if (out_minp_rows) populate_minp_rows(M, *out_minp_rows);
      if (out_last_logits) {
        out_last_logits->resize(static_cast<size_t>(arch_.vocab_size));
        const float* last_row = static_cast<const float*>(logits_buf_.cpu_ptr) +
                                static_cast<size_t>(M - 1) * arch_.vocab_size;
        std::memcpy(out_last_logits->data(), last_row,
                    static_cast<size_t>(arch_.vocab_size) * sizeof(float));
      }
      sl.cur_pos += M;
      return true;
    }

    const bool recording_baked = can_use_baked && !sl.baked_plans[M][flash_regime].valid;
    if (recording_baked) {
      if (!sl.baked_plans[M][flash_regime].ka_buf.cpu_ptr) {
        if (!kfd_->alloc_coherent_uma(1ull << 20, 2ull << 20, sl.baked_plans[M][flash_regime].ka_buf, err)) {
          return false;
        }
      }
      sl.baked_plans[M][flash_regime].pkts.clear();
      sl.baked_plans[M][flash_regime].pos0_patch_offs.clear();
      sl.baked_plans[M][flash_regime].kv_stride_patch_offs.clear();
      sl.baked_plans[M][flash_regime].idx_scores_va_patch_offs.clear();
    }

    uint8_t* ka_host = recording_baked ? sl.baked_plans[M][flash_regime].ka_buf.cpu_bytes() : kernarg_buf_.cpu_bytes();
    const uint64_t ka_va = recording_baked ? sl.baked_plans[M][flash_regime].ka_buf.va : kernarg_buf_.va;
    const size_t ka_cap = recording_baked ? sl.baked_plans[M][flash_regime].ka_buf.size : kernarg_buf_.size;
    size_t ka_off = 0;
    const auto hctx = kfd_->hidden_kernarg_context();
    auto sc_va = [&](size_t off) -> uint64_t { return scratch_buf_.va + off; };

    std::vector<catalyst::AqlKernelDispatchPacket> pkts;
    pkts.reserve(2048);

    auto flush_burst = [&]() -> bool {
      if (pkts.empty()) return true;
      if (recording_baked) {
        sl.baked_plans[M][flash_regime].pkts = pkts;
        sl.baked_plans[M][flash_regime].valid = true;
      }
      if (!kfd_->submit_raw_burst(pkts, /*wait_completion=*/true, err)) return false;
      pkts.clear();
      ka_off = 0;
      return true;
    };

    size_t last_emit_ka_off = 0;
    auto emit_impl = [&](const catalyst::AqlKernelInfo* ki,
                         uint32_t gx, uint32_t gy, uint32_t gz,
                         uint16_t bx, uint16_t by, uint16_t bz,
                         bool barrier,
                         auto&& pack_fn) -> bool {
      const size_t align = std::max<size_t>(16u, ki->kernarg_segment_align);
      ka_off = align_up(ka_off, align);
      if (ka_off + ki->kernarg_segment_size > ka_cap) {
        if (recording_baked) {
          err = "Pre-baked AQL kernarg slab overflow";
          return false;
        }
        if (!flush_burst()) return false;
        ka_off = align_up(ka_off, align);
      }
      last_emit_ka_off = ka_off;
      catalyst::KernargPacker kp(*ki, std::span<uint8_t>(ka_host + ka_off, ki->kernarg_segment_size));
      if (!pack_fn(kp)) return false;
      if (!kp.finalize(gx, gy, gz, bx, by, bz, err, hctx)) return false;
      catalyst::AqlKernelDispatchPacket pkt{};
      if (!kfd_->make_dispatch_packet(hsaco_, *ki, ka_va + ka_off, gx, gy, gz, bx, by, bz, pkt, err)) {
        return false;
      }
      if (!barrier) {
        pkt.header = catalyst::make_aql_header(
            catalyst::kAqlPacketTypeKernelDispatch, false,
            catalyst::kAqlFenceScopeAgent, catalyst::kAqlFenceScopeAgent);
      }
      pkts.push_back(pkt);
      ka_off += ki->kernarg_segment_size;
      return true;
    };
    auto emit = [&](const catalyst::AqlKernelInfo* ki,
                    uint32_t gx, uint32_t gy, uint32_t gz,
                    uint16_t bx, uint16_t by, uint16_t bz,
                    auto&& pack_fn) -> bool {
      return emit_impl(ki, gx, gy, gz, bx, by, bz, true, pack_fn);
    };
    auto emit_nb = [&](const catalyst::AqlKernelInfo* ki,
                       uint32_t gx, uint32_t gy, uint32_t gz,
                       uint16_t bx, uint16_t by, uint16_t bz,
                       auto&& pack_fn) -> bool {
      return emit_impl(ki, gx, gy, gz, bx, by, bz, false, pack_fn);
    };
    auto record_pos0_patch = [&](const catalyst::AqlKernelInfo* ki, size_t arg_idx) {
      if (recording_baked) {
        sl.baked_plans[M][flash_regime].pos0_patch_offs.push_back(
            last_emit_ka_off + static_cast<size_t>(ki->explicit_args[arg_idx].offset));
      }
    };
    auto record_kv_stride_patch = [&](const catalyst::AqlKernelInfo* ki, size_t arg_idx) {
      if (recording_baked) {
        sl.baked_plans[M][flash_regime].kv_stride_patch_offs.push_back(
            last_emit_ka_off + static_cast<size_t>(ki->explicit_args[arg_idx].offset));
      }
    };
    auto record_idx_scores_va_patch = [&](const catalyst::AqlKernelInfo* ki, size_t arg_idx) {
      if (recording_baked) {
        sl.baked_plans[M][flash_regime].idx_scores_va_patch_offs.push_back(
            last_emit_ka_off + static_cast<size_t>(ki->explicit_args[arg_idx].offset));
      }
    };

    auto emit_gpu_topk = [&](uint64_t seq_lens_va, int32_t n_rows, int32_t kv_stride) -> bool {
      const uint32_t n_splits =
          recording_baked
              ? 16u
              : std::clamp<uint32_t>(static_cast<uint32_t>((kv_stride + 4095) / 4096), 1u, 64u);
      const uint64_t hist_va = sc_va(sc_.dsa_topk_hist_off);
      const uint64_t state_va = sc_va(sc_.dsa_topk_state_off);
      if (!emit(k_.dsa_topk_clear, static_cast<uint32_t>(n_rows), 1, 1, 256, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(hist_va, err) && kp.push_ptr(state_va, err) &&
                         kp.push<int32_t>(n_rows, err) && kp.push<int32_t>(arch_.dsa_topk, err);
                })) {
        return false;
      }
      for (int32_t pass = 0; pass < 3; ++pass) {
        if (!emit(k_.dsa_topk_hist, n_splits, static_cast<uint32_t>(n_rows), 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(idx_scores_buf_.va, err) && kp.push_ptr(seq_lens_va, err) &&
                           kp.push_ptr(hist_va, err) && kp.push_ptr(state_va, err) &&
                           kp.push<int32_t>(kv_stride, err) && kp.push<int32_t>(arch_.dsa_topk, err) &&
                           kp.push<int32_t>(pass, err);
                  })) {
          return false;
        }
        record_idx_scores_va_patch(k_.dsa_topk_hist, 0);
        record_kv_stride_patch(k_.dsa_topk_hist, 4);
        if (!emit(k_.dsa_topk_pick, static_cast<uint32_t>(n_rows), 1, 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(hist_va, err) && kp.push_ptr(seq_lens_va, err) &&
                           kp.push_ptr(state_va, err) && kp.push<int32_t>(arch_.dsa_topk, err) &&
                           kp.push<int32_t>(pass, err);
                  })) {
          return false;
        }
      }
      return true;
    };

    auto emit_quant = [&](uint64_t x_va, uint64_t qs_va, uint64_t qd_va, uint64_t bf_va,
                          int32_t m_rows, int32_t K) -> bool {
      return emit(k_.quant_x, static_cast<uint32_t>(m_rows), 1, 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(x_va, err) && kp.push_ptr(qs_va, err) &&
                           kp.push_ptr(qd_va, err) && kp.push_ptr(bf_va, err) &&
                           kp.push<int32_t>(m_rows, err) && kp.push<int32_t>(K, err);
                  });
    };

    auto emit_linear = [&](const DevMatrix& mat,
                           uint64_t x_f32_va, uint64_t x_qs_va, uint64_t x_qd_va, uint64_t x_bf16_va,
                           uint64_t y_va, int32_t m_rows, int32_t add_res,
                           bool barrier = true, Fitq2PrepCache* fitq2_cache = nullptr) -> bool {
      return emit_linear_aql(emit_impl, mat, x_f32_va, x_qs_va, x_qd_va, x_bf16_va,
                             y_va, m_rows, add_res, barrier, err, fitq2_cache);
    };

    const bool want_solo_bf16_trace =
        !is_multi && !tree_mode && has_mtp() && M >= 2 && M <= kMaxVerifyW && n_logit_rows == M;
    const bool want_tree_fp32_trace = !is_multi && tree_mode;
    if (want_solo_bf16_trace && !ensure_gdp_solo_bf16_trace_backed(err)) return false;
    if (want_tree_fp32_trace && !ensure_gdp_trace_backed(err)) return false;
    const bool record_solo_bf16_trace =
        (want_solo_bf16_trace && gdp_solo_ssm_trace_bf16_buf_.cpu_ptr != nullptr);
    const bool record_tree_fp32_trace =
        (want_tree_fp32_trace && gdp_ssm_trace_buf_.cpu_ptr != nullptr);
    const bool record_gdp_trace = (record_solo_bf16_trace || record_tree_fp32_trace);

    // Clean composable FITQ2 MoE helpers (define once, compose across GDP/DSA overlap + non-overlap!)
    auto emit_fitq2_prep = [&](uint64_t fm2e_va, uint64_t x_f32_va, uint64_t x_h16_va,
                               int32_t k_dim, int32_t is_f32, bool bar) -> bool {
      return emit_impl(k_.fitq2_prep_act, static_cast<uint32_t>(arch_.top_k),
                       static_cast<uint32_t>(M), 1, 256, 1, 1, bar,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(fm2e_va, err) &&
                                kp.push_ptr(x_f32_va, err) &&
                                kp.push_ptr(x_h16_va, err) &&
                                kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.top_k, err) &&
                                kp.push<int32_t>(k_dim, err) && kp.push<int32_t>(is_f32, err);
                       });
    };
    auto emit_fitq2_sort = [&](bool bar) -> bool {
      if (arch_.n_experts > 512) {
        err = "k_nc_fitq2_group_sort supports at most 512 experts";
        return false;
      }
      return emit_impl(k_.fitq2_group_sort, 1, 1, 1, 256, 1, 1, bar,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                                kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                                kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                                kp.push_ptr(sc_va(sc_.moe_gw_off), err) &&
                                kp.push_ptr(sc_va(sc_.moe_gactive_off), err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                                kp.push<int32_t>(arch_.top_k, err);
                       });
    };
    const uint32_t fitq2_act_gy = static_cast<uint32_t>(std::min<int32_t>(arch_.n_experts, M * arch_.top_k));
    auto emit_fitq2_w1 = [&](const DevMxfp4Exps& exps, int32_t H_exp, int32_t L, bool bar) -> bool {
      const uint64_t fm2e_va = exps.fm2e_va;
      if (M > 64) {
        return emit_impl(k_.fitq2_moe_grouped, static_cast<uint32_t>((H_exp + 63) / 64),
                         static_cast<uint32_t>(arch_.n_experts), 1, 128, 1, 1, bar,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(fm2e_va, err) &&
                                  kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                  kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_gw_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                  kp.push_ptr(0ull, err) &&
                                  kp.push<int32_t>(arch_.top_k, err) &&
                                  kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(L, err) &&
                                  kp.push<float>(arch_.clamp_scale, err);
                         });
      }
      if (M >= 4) {
        return emit_impl(select_fitq2_m16_ki(exps, /*is_w1=*/true, M),
                         static_cast<uint32_t>((H_exp + 63) / 64),
                         fitq2_act_gy, 1, 128, 1, 1, bar,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(fm2e_va, err) &&
                                  kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                  kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_gw_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_gactive_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                  kp.push_ptr(0ull, err) &&
                                  kp.push<int32_t>(arch_.top_k, err) &&
                                  kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(L, err) &&
                                  kp.push<float>(arch_.clamp_scale, err);
                         });
      }
      return emit_impl(k_.fitq2_moe_w1, static_cast<uint32_t>((H_exp + 31) / 32),
                       static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(M), 192, 1, 1, bar,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(fm2e_va, err) &&
                                kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.top_k, err) &&
                                kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(L, err) &&
                                kp.push<float>(arch_.clamp_scale, err);
                       });
    };
    auto emit_fitq2_w2 = [&](const DevMxfp4Exps& exps, int32_t L, int32_t H_exp, bool bar) -> bool {
      const uint64_t fm2e_va = exps.fm2e_va;
      if (M > 64) {
        return emit_impl(k_.fitq2_moe_grouped, static_cast<uint32_t>((L + 63) / 64),
                         static_cast<uint32_t>(arch_.n_experts), 1, 128, 1, 1, bar,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(fm2e_va, err) &&
                                  kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                  kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_gw_off), err) &&
                                  kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                                  kp.push<int32_t>(arch_.top_k, err) &&
                                  kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err) &&
                                  kp.push<float>(0.0f, err);
                         });
      }
      if (M >= 4) {
        return emit_impl(select_fitq2_m16_ki(exps, /*is_w1=*/false, M),
                         static_cast<uint32_t>((L + 63) / 64),
                         fitq2_act_gy, 1, 128, 1, 1, bar,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(fm2e_va, err) &&
                                  kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                  kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_gw_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_gactive_off), err) &&
                                  kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                                  kp.push<int32_t>(arch_.top_k, err) &&
                                  kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err) &&
                                  kp.push<float>(0.0f, err);
                         });
      }
      return emit_impl(k_.fitq2_moe_w2, static_cast<uint32_t>((L + 31) / 32),
                       static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(M), 256, 1, 1, bar,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(fm2e_va, err) &&
                                kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.top_k, err) &&
                                kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err);
                       });
    };

    // 1. Embed & replicate to 3 streams
    if (!emit(k_.embed_streams, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
              [&](catalyst::KernargPacker& kp) {
                return kp.push_ptr(dev_token_embd_, err) &&
                       kp.push_ptr(sc_va(sc_.tok_off), err) &&
                       kp.push_ptr(sc_va(sc_.streams_off), err) &&
                       kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                       kp.push<int32_t>(S, err) && kp.push<int32_t>(embed_fmt_, err);
              })) {
      return false;
    }

    // 1b. Optional Pixtral Vision embedding scatter into all wide-residual streams
    if (has_vis_scatter) {
      if (!k_.vis_scatter_streams) {
        err = "NemoChonk HSACO missing k_nc_scatter_embeds_streams_f32 kernel";
        return false;
      }
      const int32_t vn = vis_scatter->n_rows;
      if (vn > M || !vis_scatter->host_embeds || !vis_scatter->local_rows) {
        err = "NemoChonk invalid VisionScatterView";
        return false;
      }
      for (int32_t i = 0; i < vn; ++i) {
        const int32_t lr = vis_scatter->local_rows[i];
        if (lr < 0 || lr >= M) {
          err = "NemoChonk VisionScatterView row out of chunk bounds";
          return false;
        }
      }
      const size_t emb_bytes = static_cast<size_t>(vn) * static_cast<size_t>(D) * sizeof(float);
      const size_t row_bytes = static_cast<size_t>(vn) * sizeof(int32_t);
      if (vis_scatter_buf_.size < emb_bytes) {
        kfd_->free_buffer(vis_scatter_buf_);
        const size_t cap = std::max<size_t>(emb_bytes, static_cast<size_t>(opts_.max_batch) * D * sizeof(float));
        if (!kfd_->alloc_coherent_uma(cap, 2ull << 20, vis_scatter_buf_, err)) return false;
      }
      if (vis_scatter_rows_buf_.size < row_bytes) {
        kfd_->free_buffer(vis_scatter_rows_buf_);
        const size_t cap = std::max<size_t>(row_bytes, static_cast<size_t>(opts_.max_batch) * sizeof(int32_t));
        if (!kfd_->alloc_coherent_uma(std::max<size_t>(4096u, cap), 2ull << 20, vis_scatter_rows_buf_, err)) {
          return false;
        }
      }
      std::memcpy(vis_scatter_buf_.cpu_bytes(), vis_scatter->host_embeds, emb_bytes);
      std::memcpy(vis_scatter_rows_buf_.cpu_bytes(), vis_scatter->local_rows, row_bytes);
      std::atomic_thread_fence(std::memory_order_release);
      if (!emit(k_.vis_scatter_streams, static_cast<uint32_t>(vn), 1, 1, 256, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(vis_scatter_buf_.va, err) &&
                         kp.push_ptr(vis_scatter_rows_buf_.va, err) &&
                         kp.push_ptr(sc_va(sc_.streams_off), err) &&
                         kp.push<int32_t>(vn, err) && kp.push<int32_t>(D, err) &&
                         kp.push<int32_t>(S, err);
                })) {
        return false;
      }
    }

    // 2. All 40 trunk blocks (with fused wide_write_read_rms deleting 79+ barriers!)
    bool next_attn_preloaded = false;
    bool final_head_preloaded = false;
    const int32_t n_final = out_all_h ? M : std::max(1, n_logit_rows);
    for (int32_t b = 0; b < arch_.n_blocks; ++b) {
      const auto& db = dev_blocks_[static_cast<size_t>(b)];
      const bool dual_shortcut = db.has_moe && db.has_shortcut_moe && (db.hc_moe_read != 0);
      // Shortcut MoE Dual-Stream Co-Schedule: for M<=7, the routed MoE branch reads norm2/x2
      // computed BEFORE the mixer (disjoint from mixer & DSA indexer scratch), so we overlap all
      // routed MoE stages concurrently with the mixer & shared expert for both <2K and >=2K context!
      const bool use_shortcut_overlap = dual_shortcut && M <= 7;
      const int32_t L_ov = arch_.moe_latent_dim;
      const int32_t H_exp_ov = arch_.expert_hidden_dim;

      // Wide-residual read + RMSNorm for mixer (already done by previous block's fused wide_write_read_rms when b > 0!)
      const uint64_t x1_bf16_va = (M >= 4) ? sc_va(sc_.x_bf16_off) : 0ull;
      const uint64_t x2_bf16_va = (M >= 4) ? sc_va(sc_.x2_bf16_off) : 0ull;
      if (!next_attn_preloaded) {
        if (!emit(k_.wide_read_rms, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(sc_va(sc_.streams_off), err) &&
                           kp.push_ptr(db.hc_attn_read, err) &&
                           kp.push_ptr(db.attn_norm, err) &&
                           kp.push_ptr(sc_va(sc_.norm1_f32_off), err) &&
                           kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                           kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                           kp.push_ptr(x1_bf16_va, err) &&
                           kp.push_ptr(dual_shortcut ? db.hc_moe_read : 0ull, err) &&
                           kp.push_ptr(dual_shortcut ? db.ffn_pre_exp_norm : 0ull, err) &&
                           kp.push_ptr(dual_shortcut ? sc_va(sc_.norm2_f32_off) : 0ull, err) &&
                           kp.push_ptr(dual_shortcut ? sc_va(sc_.x2_qs_off) : 0ull, err) &&
                           kp.push_ptr(dual_shortcut ? sc_va(sc_.x2_qd_off) : 0ull, err) &&
                           kp.push_ptr(dual_shortcut ? x2_bf16_va : 0ull, err) &&
                           kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(S, err) && kp.push<float>(arch_.norm_eps, err);
                  })) {
          return false;
        }
      }
      next_attn_preloaded = false;

      if (db.is_gdp) {
        // GDP projections: partition mixed MatKind subsets (e.g. TightQ8: 4 Q8Soa + 2 BF16) with overlapped launches.
        const DevMatrix* gdp_mats[6] = {&db.attn_q, &db.attn_k, &db.attn_v,
                                        &db.ssm_alpha, &db.ssm_beta, &db.attn_gate};
        const uint64_t gdp_ys[6] = {sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                                    sc_va(sc_.decay_off), sc_va(sc_.beta_off), sc_va(sc_.gate_off)};
        Fitq2PrepCache gdp_f2_cache{};
        auto emit_n1 = [&](const DevMatrix& mat, uint64_t y_va, bool bar) -> bool {
          return emit_linear(mat, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                             sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), y_va, M, 0, bar, &gdp_f2_cache);
        };
        if (!emit_mixed_multi_proj_aql(
                emit_impl, emit_n1, gdp_mats, gdp_ys, 6,
                sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), x1_bf16_va, M, err)) {
          return false;
        }
        if (use_shortcut_overlap) {
          // Stage 1 overlap: router + lat_dn run concurrently with gdp_proj!
          if (!emit_linear(db.ffn_gate_inp, sc_va(sc_.norm2_f32_off), sc_va(sc_.x2_qs_off),
                           sc_va(sc_.x2_qd_off), sc_va(sc_.x2_bf16_off), sc_va(sc_.router_logits_off), M, 0, false) ||
              !emit_linear(db.ffn_latent_down, sc_va(sc_.norm2_f32_off), sc_va(sc_.x2_qs_off),
                           sc_va(sc_.x2_qd_off), sc_va(sc_.x2_bf16_off), sc_va(sc_.lat_in_off), M, 0, false)) {
            return false;
          }
        }
        // Parallel Barrier-Free 96-WG GDP Prefill (M>=16) OR Multi-Slot Batched GDP OR Fused 24-WG GDP + Q8 Quant!
        const size_t ns_ptrs = multi_slots_ptr_cap_;
        const uint64_t ssm_va = sl.gdp_ssm_buf.va + static_cast<size_t>(db.gdp_idx) * gdp_ssm_layer_bytes_;
        const uint64_t conv_va = sl.gdp_conv_buf.va + static_cast<size_t>(db.gdp_idx) * gdp_conv_layer_bytes_;
        const int32_t q_dim_gdp = arch_.gdp_n_v_heads * arch_.gdp_qk_head_dim;
        const int32_t k_dim_gdp = arch_.gdp_num_householder * arch_.gdp_n_v_heads * arch_.gdp_qk_head_dim;
        const int32_t v_dim_gdp = arch_.gdp_num_householder * arch_.gdp_n_v_heads * arch_.gdp_v_head_dim;
        const size_t total_conv_bytes =
            static_cast<size_t>(M) * static_cast<size_t>(q_dim_gdp + k_dim_gdp + v_dim_gdp) * sizeof(uint16_t);
        const bool use_parallel_gdp =
            (!is_multi && M >= 32 && !record_gdp_trace && arch_.gdp_num_householder <= 4 && total_conv_bytes <= moe_act_bytes_);
        if (is_multi) {
          const uint64_t c_ptrs_va = sc_va(sc_.slot_conv_ptrs_off) + static_cast<size_t>(db.gdp_idx) * ns_ptrs * sizeof(uint64_t);
          const uint64_t s_ptrs_va = sc_va(sc_.slot_ssm_ptrs_off) + static_cast<size_t>(db.gdp_idx) * ns_ptrs * sizeof(uint64_t);
          if (is_multi_verify) {
            const size_t layer_snap_off = static_cast<size_t>(db.gdp_idx) *
                                          static_cast<size_t>(B_multi) *
                                          static_cast<size_t>(W_verify - 1);
            const uint64_t tr_c_va = slots_trace_conv_buf_.va + layer_snap_off * gdp_conv_layer_bytes_;
            const uint64_t tr_s_va = slots_trace_ssm_buf_.va + layer_snap_off * (gdp_ssm_layer_bytes_ / 2u);
            if (!emit(k_.gdp_step_slots_verify, static_cast<uint32_t>(arch_.gdp_n_v_heads),
                      static_cast<uint32_t>(B_multi), 1, 256, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.q_off), err) &&
                               kp.push_ptr(sc_va(sc_.k_off), err) &&
                               kp.push_ptr(sc_va(sc_.v_off), err) &&
                               kp.push_ptr(sc_va(sc_.decay_off), err) &&
                               kp.push_ptr(sc_va(sc_.beta_off), err) &&
                               kp.push_ptr(sc_va(sc_.gate_off), err) &&
                               kp.push_ptr(db.ssm_conv1d, err) &&
                               kp.push_ptr(db.ssm_a, err) &&
                               kp.push_ptr(db.ssm_dt_bias, err) &&
                               kp.push_ptr(db.ssm_norm, err) &&
                               kp.push_ptr(c_ptrs_va, err) &&
                               kp.push_ptr(s_ptrs_va, err) &&
                               kp.push_ptr(tr_c_va, err) &&
                               kp.push_ptr(tr_s_va, err) &&
                               kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                               kp.push_ptr(x1_bf16_va, err) &&
                               kp.push<int32_t>(B_multi, err) &&
                               kp.push<int32_t>(W_verify, err) &&
                               kp.push<int32_t>(arch_.gdp_n_v_heads, err) &&
                               kp.push<int32_t>(arch_.gdp_num_householder, err) &&
                               kp.push<int32_t>(arch_.gdp_has_decay_min ? 1 : 0, err) &&
                               kp.push<float>(arch_.gdp_decay_min, err) &&
                               kp.push<float>(arch_.norm_eps, err);
                      })) {
              return false;
            }
          } else if (!emit(k_.gdp_step_slots, static_cast<uint32_t>(arch_.gdp_n_v_heads),
                           static_cast<uint32_t>(M), 1, 256, 1, 1,
                           [&](catalyst::KernargPacker& kp) {
                             return kp.push_ptr(sc_va(sc_.q_off), err) &&
                                    kp.push_ptr(sc_va(sc_.k_off), err) &&
                                    kp.push_ptr(sc_va(sc_.v_off), err) &&
                                    kp.push_ptr(sc_va(sc_.decay_off), err) &&
                                    kp.push_ptr(sc_va(sc_.beta_off), err) &&
                                    kp.push_ptr(sc_va(sc_.gate_off), err) &&
                                    kp.push_ptr(db.ssm_conv1d, err) &&
                                    kp.push_ptr(db.ssm_a, err) &&
                                    kp.push_ptr(db.ssm_dt_bias, err) &&
                                    kp.push_ptr(db.ssm_norm, err) &&
                                    kp.push_ptr(c_ptrs_va, err) &&
                                    kp.push_ptr(s_ptrs_va, err) &&
                                    kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                                    kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                                    kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                                    kp.push_ptr(x1_bf16_va, err) &&
                                    kp.push<int32_t>(M, err) &&
                                    kp.push<int32_t>(arch_.gdp_n_v_heads, err) &&
                                    kp.push<int32_t>(arch_.gdp_num_householder, err) &&
                                    kp.push<int32_t>(arch_.gdp_has_decay_min ? 1 : 0, err) &&
                                    kp.push<float>(arch_.gdp_decay_min, err) &&
                                    kp.push<float>(arch_.norm_eps, err);
                           })) {
            return false;
          }
          if (use_shortcut_overlap) {
            if (!emit_nb(k_.router_topk, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(sc_va(sc_.router_logits_off), err) &&
                                  kp.push_ptr(db.ffn_exp_probs_b, err) &&
                                  kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                  kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                  kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                                  kp.push<int32_t>(arch_.top_k, err) &&
                                  kp.push<float>(arch_.routed_scale, err) &&
                                  kp.push<int32_t>(arch_.router_bias_in_score_space ? 1 : 0, err);
                         })) {
              return false;
            }
          }
        } else if (use_parallel_gdp) {
          const uint64_t q_conv_va = sc_va(sc_.moe_act_off);
          const uint64_t k_conv_va = q_conv_va + static_cast<size_t>(M) * q_dim_gdp * sizeof(uint16_t);
          const uint64_t v_conv_va = k_conv_va + static_cast<size_t>(M) * k_dim_gdp * sizeof(uint16_t);
          if (!emit(k_.gdp_prefill_conv, static_cast<uint32_t>(arch_.gdp_n_v_heads),
                    static_cast<uint32_t>((M + 15) / 16), 1, 128, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.q_off), err) &&
                             kp.push_ptr(sc_va(sc_.k_off), err) &&
                             kp.push_ptr(sc_va(sc_.v_off), err) &&
                             kp.push_ptr(db.ssm_conv1d, err) &&
                             kp.push_ptr(conv_va, err) &&
                             kp.push_ptr(q_conv_va, err) &&
                             kp.push_ptr(k_conv_va, err) &&
                             kp.push_ptr(v_conv_va, err) &&
                             kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(arch_.gdp_n_v_heads, err) &&
                             kp.push<int32_t>(arch_.gdp_num_householder, err);
                    }) ||
              !emit(k_.gdp_prefill_recur, static_cast<uint32_t>(arch_.gdp_n_v_heads), 4, 1, 128, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.q_off), err) &&
                             kp.push_ptr(sc_va(sc_.k_off), err) &&
                             kp.push_ptr(sc_va(sc_.v_off), err) &&
                             kp.push_ptr(q_conv_va, err) &&
                             kp.push_ptr(k_conv_va, err) &&
                             kp.push_ptr(v_conv_va, err) &&
                             kp.push_ptr(sc_va(sc_.decay_off), err) &&
                             kp.push_ptr(sc_va(sc_.beta_off), err) &&
                             kp.push_ptr(db.ssm_a, err) &&
                             kp.push_ptr(db.ssm_dt_bias, err) &&
                             kp.push_ptr(conv_va, err) &&
                             kp.push_ptr(ssm_va, err) &&
                             kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                             kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(arch_.gdp_n_v_heads, err) &&
                             kp.push<int32_t>(arch_.gdp_num_householder, err) &&
                             kp.push<int32_t>(arch_.gdp_has_decay_min ? 1 : 0, err) &&
                             kp.push<float>(arch_.gdp_decay_min, err);
                    }) ||
              !emit(k_.gdp_norm_gate_quant, static_cast<uint32_t>(arch_.gdp_n_v_heads),
                    static_cast<uint32_t>(M), 1, 64, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                             kp.push_ptr(sc_va(sc_.gate_off), err) &&
                             kp.push_ptr(db.ssm_norm, err) &&
                             kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                             kp.push_ptr(x1_bf16_va, err) &&
                             kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(arch_.gdp_n_v_heads, err) &&
                             kp.push<float>(arch_.norm_eps, err);
                    })) {
            return false;
          }
        } else {
          if (tree_mode) {
            const size_t trace_slots = static_cast<size_t>(solospec::kMaxTreeNodes);
            const uint64_t ssm_tr_va = record_tree_fp32_trace
                ? (gdp_ssm_trace_buf_.va + static_cast<size_t>(db.gdp_idx) * trace_slots * gdp_ssm_layer_bytes_)
                : 0ull;
            const uint64_t conv_tr_va = record_tree_fp32_trace
                ? (gdp_conv_trace_buf_.va + static_cast<size_t>(db.gdp_idx) * trace_slots * gdp_conv_layer_bytes_)
                : 0ull;
            if (!emit(k_.gdp_tree_step, static_cast<uint32_t>(arch_.gdp_n_v_heads), 1, 1, 256, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.q_off), err) &&
                               kp.push_ptr(sc_va(sc_.k_off), err) &&
                               kp.push_ptr(sc_va(sc_.v_off), err) &&
                               kp.push_ptr(sc_va(sc_.decay_off), err) &&
                               kp.push_ptr(sc_va(sc_.beta_off), err) &&
                               kp.push_ptr(sc_va(sc_.gate_off), err) &&
                               kp.push_ptr(db.ssm_conv1d, err) &&
                               kp.push_ptr(db.ssm_a, err) &&
                               kp.push_ptr(db.ssm_dt_bias, err) &&
                               kp.push_ptr(db.ssm_norm, err) &&
                               kp.push_ptr(conv_va, err) &&
                               kp.push_ptr(ssm_va, err) &&
                               kp.push_ptr(sc_va(sc_.tree_parent_off), err) &&
                               kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                               kp.push_ptr(x1_bf16_va, err) &&
                               kp.push_ptr(ssm_tr_va, err) &&
                               kp.push_ptr(conv_tr_va, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(arch_.gdp_n_v_heads, err) &&
                               kp.push<int32_t>(arch_.gdp_num_householder, err) &&
                               kp.push<int32_t>(arch_.gdp_has_decay_min ? 1 : 0, err) &&
                               kp.push<float>(arch_.gdp_decay_min, err) &&
                               kp.push<float>(arch_.norm_eps, err);
                      })) {
              return false;
            }
          } else {
            const size_t solo_slots = static_cast<size_t>(kMaxVerifyW - 1);
            const size_t ssm_bf16_layer = gdp_ssm_layer_bytes_ / 2u;
            const uint64_t ssm_tr_va = record_solo_bf16_trace
                ? (gdp_solo_ssm_trace_bf16_buf_.va + static_cast<size_t>(db.gdp_idx) * solo_slots * ssm_bf16_layer)
                : 0ull;
            const uint64_t conv_tr_va = record_solo_bf16_trace
                ? (gdp_solo_conv_trace_buf_.va + static_cast<size_t>(db.gdp_idx) * solo_slots * gdp_conv_layer_bytes_)
                : 0ull;
            if (!emit(k_.gdp_step, static_cast<uint32_t>(arch_.gdp_n_v_heads), 1, 1, 256, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.q_off), err) &&
                               kp.push_ptr(sc_va(sc_.k_off), err) &&
                               kp.push_ptr(sc_va(sc_.v_off), err) &&
                               kp.push_ptr(sc_va(sc_.decay_off), err) &&
                               kp.push_ptr(sc_va(sc_.beta_off), err) &&
                               kp.push_ptr(sc_va(sc_.gate_off), err) &&
                               kp.push_ptr(db.ssm_conv1d, err) &&
                               kp.push_ptr(db.ssm_a, err) &&
                               kp.push_ptr(db.ssm_dt_bias, err) &&
                               kp.push_ptr(db.ssm_norm, err) &&
                               kp.push_ptr(conv_va, err) &&
                               kp.push_ptr(ssm_va, err) &&
                               kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                               kp.push_ptr(x1_bf16_va, err) &&
                               kp.push_ptr(ssm_tr_va, err) &&
                               kp.push_ptr(conv_tr_va, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(arch_.gdp_n_v_heads, err) &&
                               kp.push<int32_t>(arch_.gdp_num_householder, err) &&
                               kp.push<int32_t>(arch_.gdp_has_decay_min ? 1 : 0, err) &&
                               kp.push<float>(arch_.gdp_decay_min, err) &&
                               kp.push<float>(arch_.norm_eps, err);
                      })) {
              return false;
            }
          }
            if (use_shortcut_overlap) {
              // Stage 2 overlap: 1-WG router_topk hides 100% inside 24-WG gdp_step!
              if (!emit_nb(k_.router_topk, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                           [&](catalyst::KernargPacker& kp) {
                             return kp.push_ptr(sc_va(sc_.router_logits_off), err) &&
                                    kp.push_ptr(db.ffn_exp_probs_b, err) &&
                                    kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                    kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                    kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                                    kp.push<int32_t>(arch_.top_k, err) &&
                                    kp.push<float>(arch_.routed_scale, err) &&
                                    kp.push<int32_t>(arch_.router_bias_in_score_space ? 1 : 0, err);
                           })) {
                return false;
              }
            }
        }
        // Fused quant already populated x_qs/x_qd -> project directly via attn_out (wo: 1536 -> 3072)!
        if (!emit_linear(db.attn_out, sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off),
                         sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off), M, 0)) {
          return false;
        }
        if (use_shortcut_overlap) {
          // Stage 3 overlap: FITQ2 prep_act W1 (+ active sort for M>=4) hides 100% inside gdp attn_out!
          if (db.ffn_up_exps.is_fitq2 && db.ffn_down_exps.is_fitq2) {
            if ((M >= 4 && !emit_fitq2_sort(false)) ||
                !emit_fitq2_prep(db.ffn_up_exps.fm2e_va, sc_va(sc_.lat_in_off), 0ull, L_ov, 1, false)) {
              return false;
            }
          } else if (!emit_nb(k_.moe_w1, static_cast<uint32_t>((H_exp_ov + 31) / 32),
                              static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(M), 128, 1, 1,
                              [&](catalyst::KernargPacker& kp) {
                                return kp.push_ptr(db.ffn_up_exps.qs_va, err) &&
                                       kp.push_ptr(db.ffn_up_exps.sc_va, err) &&
                                       kp.push<uint64_t>(db.ffn_up_exps.qs_exp_stride, err) &&
                                       kp.push<uint64_t>(db.ffn_up_exps.sc_exp_stride, err) &&
                                       kp.push<int32_t>(db.ffn_up_exps.sc_row_stride, err) &&
                                       kp.push_ptr(sc_va(sc_.lat_in_off), err) &&
                                       kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                       kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                       kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.top_k, err) &&
                                       kp.push<int32_t>(H_exp_ov, err) && kp.push<int32_t>(L_ov, err) &&
                                       kp.push<float>(arch_.clamp_scale, err);
                              })) {
            return false;
          }
        }
      } else {
        // DSA Sparse MQA-256: partition mixed MatKind subsets (Q, K, V, optional idx_k).
        const DevMatrix* dsa_mats[6] = {&db.attn_q, &db.attn_k, &db.attn_v,
                                        db.has_dsa_indexer ? &db.idx_k : nullptr, nullptr, nullptr};
        const uint64_t dsa_ys[6] = {sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                                    sc_va(sc_.idx_k_off), 0ull, 0ull};
        Fitq2PrepCache dsa_f2_cache{};
        auto emit_n1 = [&](const DevMatrix& mat, uint64_t y_va, bool bar) -> bool {
          return emit_linear(mat, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                             sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), y_va, M, 0, bar, &dsa_f2_cache);
        };
        if (!emit_mixed_multi_proj_aql(
                emit_impl, emit_n1, dsa_mats, dsa_ys, db.has_dsa_indexer ? 4 : 3,
                sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), x1_bf16_va, M, err)) {
          return false;
        }
        if (use_shortcut_overlap) {
          if (!emit_linear(db.ffn_gate_inp, sc_va(sc_.norm2_f32_off), sc_va(sc_.x2_qs_off),
                           sc_va(sc_.x2_qd_off), sc_va(sc_.x2_bf16_off), sc_va(sc_.router_logits_off), M, 0, false) ||
              !emit_linear(db.ffn_latent_down, sc_va(sc_.norm2_f32_off), sc_va(sc_.x2_qs_off),
                           sc_va(sc_.x2_qd_off), sc_va(sc_.x2_bf16_off), sc_va(sc_.lat_in_off), M, 0, false)) {
            return false;
          }
        }
        const size_t ns_ptrs = multi_slots_ptr_cap_;
        const uint64_t k_ptrs_va = sc_va(sc_.slot_k_ptrs_off) + static_cast<size_t>(db.dsa_idx) * ns_ptrs * sizeof(uint64_t);
        const uint64_t v_ptrs_va = sc_va(sc_.slot_v_ptrs_off) + static_cast<size_t>(db.dsa_idx) * ns_ptrs * sizeof(uint64_t);
        const uint64_t ik_ptrs_va =
            (db.has_dsa_indexer && db.dsa_idx_k_idx >= 0)
                ? (sc_va(sc_.slot_idx_k_ptrs_off) + static_cast<size_t>(db.dsa_idx_k_idx) * ns_ptrs * sizeof(uint64_t))
                : 0ull;
        uint64_t k_cache_va = 0, v_cache_va = 0;
        layer_kv_va(sl, db.dsa_idx, k_cache_va, v_cache_va);
        const bool tq4 = layer_kv_is_tq4(db.dsa_idx);
        const bool idx_tq4 = idx_k_is_tq4();
        if (is_multi) {
          const auto* kw_slots_ki = tq4 ? k_.mqa_kv_write_slots_tq4 : k_.mqa_kv_write_slots;
          const uint16_t kw_bx = tq4 ? 128u : 256u;
          if (!emit(kw_slots_ki, static_cast<uint32_t>(M), 1, 1, kw_bx, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.k_off), err) &&
                             kp.push_ptr(sc_va(sc_.v_off), err) &&
                             kp.push_ptr(k_ptrs_va, err) &&
                             kp.push_ptr(v_ptrs_va, err) &&
                             kp.push_ptr(sc_va(sc_.slot_pos_arr_off), err) &&
                             kp.push<int32_t>(M, err);
                    })) {
            return false;
          }
        } else {
          const auto* kw_ki = tq4 ? k_.mqa_kv_write_tq4 : k_.mqa_kv_write;
          const uint16_t kw_bx = tq4 ? 128u : 256u;
          if (!emit(kw_ki, static_cast<uint32_t>(M), 1, 1, kw_bx, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.k_off), err) &&
                             kp.push_ptr(sc_va(sc_.v_off), err) &&
                             kp.push_ptr(k_cache_va, err) &&
                             kp.push_ptr(v_cache_va, err) &&
                             kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                             kp.push_ptr(0ull, err);
                    })) {
            return false;
          }
          record_pos0_patch(kw_ki, 4);
        }
        if (use_shortcut_overlap) {
          if (!emit_nb(k_.router_topk, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(sc_va(sc_.router_logits_off), err) &&
                                kp.push_ptr(db.ffn_exp_probs_b, err) &&
                                kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                                kp.push<int32_t>(arch_.top_k, err) &&
                                kp.push<float>(arch_.routed_scale, err) &&
                                kp.push<int32_t>(arch_.router_bias_in_score_space ? 1 : 0, err);
                       })) {
            return false;
          }
        }
        // Indexer K-cache maintenance (overlapped with mqa_kv_write!)
        const bool need_sparse = is_multi ? (n_sparse_slots > 0) : (pos0 + M > arch_.dsa_topk);
        const uint64_t ancestry_va = tree_mode ? sc_va(sc_.tree_ancestry_off) : 0ull;
        const int32_t tree_base = pos0;
        uint64_t topk_va = 0ull;
        if (db.has_dsa_indexer && db.dsa_idx_k_idx >= 0) {
          const uint64_t idx_k_cache_va =
              sl.dsa_idx_k_buf.va + static_cast<size_t>(db.dsa_idx_k_idx) * dsa_idx_layer_bytes_;
          if (is_multi) {
            const auto* ikw_slots_ki = idx_tq4 ? k_.idx_k_write_slots_tq4 : k_.idx_k_write_slots;
            const uint16_t ikw_bx = idx_tq4 ? 32u : 256u;
            if (!emit_nb(ikw_slots_ki, static_cast<uint32_t>(M), 1, 1, ikw_bx, 1, 1,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(sc_va(sc_.idx_k_off), err) &&
                                  kp.push_ptr(db.idx_k_norm_w, err) &&
                                  kp.push_ptr(db.idx_k_norm_b, err) &&
                                  kp.push_ptr(ik_ptrs_va, err) &&
                                  kp.push_ptr(sc_va(sc_.slot_pos_arr_off), err) &&
                                  kp.push<int32_t>(M, err) &&
                                  kp.push<int32_t>(arch_.dsa_head_dim, err) &&
                                  kp.push<float>(arch_.dsa_norm_eps, err);
                         })) {
              return false;
            }
          } else if (idx_tq4) {
            if (!emit_nb(k_.idx_k_ln_write_tq4, static_cast<uint32_t>(M), 1, 1, 32, 1, 1,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(sc_va(sc_.idx_k_off), err) &&
                                  kp.push_ptr(db.idx_k_norm_w, err) &&
                                  kp.push_ptr(db.idx_k_norm_b, err) &&
                                  kp.push_ptr(idx_k_cache_va, err) &&
                                  kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                  kp.push<int32_t>(arch_.dsa_head_dim, err) &&
                                  kp.push<float>(arch_.dsa_norm_eps, err);
                         })) {
              return false;
            }
            record_pos0_patch(k_.idx_k_ln_write_tq4, 4);
          } else {
            if (!emit_nb(k_.layernorm, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(sc_va(sc_.idx_k_off), err) &&
                                  kp.push_ptr(db.idx_k_norm_w, err) &&
                                  kp.push_ptr(db.idx_k_norm_b, err) &&
                                  kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(idx_k_cache_va, err) &&
                                  kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                  kp.push<int32_t>(arch_.dsa_head_dim, err) &&
                                  kp.push<float>(arch_.dsa_norm_eps, err);
                         })) {
              return false;
            }
            record_pos0_patch(k_.layernorm, 5);
          }
          // 100% GPU-Resident Indexer Scoring + 3-Pass Radix Top-2048 (zero CPU flush, 64 MiB cap!)
          if (need_sparse) {
            const float w_scale = 1.0f / std::sqrt(static_cast<float>(arch_.dsa_head_dim * arch_.dsa_n_heads));
            if (!emit(k_.layernorm, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.norm1_f32_off), err) &&
                               kp.push_ptr(db.idx_q_norm_w, err) &&
                               kp.push_ptr(db.idx_q_norm_b, err) &&
                               kp.push_ptr(sc_va(sc_.idx_qnorm_off), err) &&
                               kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                               kp.push<float>(arch_.dsa_norm_eps, err);
                      }) ||
                !emit_quant(sc_va(sc_.idx_qnorm_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                            sc_va(sc_.x_bf16_off), M, D) ||
                !emit_linear(db.idx_q_b, sc_va(sc_.idx_qnorm_off), sc_va(sc_.x_qs_off),
                             sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.idx_q_off), M, 0) ||
                !emit_quant(sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                            sc_va(sc_.x_bf16_off), M, D) ||
                !emit_linear(db.idx_proj, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                             sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.idx_w_off), M, 0)) {
              return false;
            }
            if (idx_tq4) {
              if (!emit(k_.q_idx_fwht128, static_cast<uint32_t>(M), 1, 1, 128, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(sc_va(sc_.idx_q_off), err) &&
                                 kp.push_ptr(sc_va(sc_.idx_q_rot_off), err) &&
                                 kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(arch_.dsa_n_heads, err);
                        })) {
                return false;
              }
            }
            const uint64_t idx_q_for_scores = idx_tq4 ? sc_va(sc_.idx_q_rot_off) : sc_va(sc_.idx_q_off);
            if (is_multi) {
              const auto* sc_slots_ki = idx_tq4 ? k_.dsa_scores_slots_tq4 : k_.dsa_scores_slots;
              const uint32_t t_groups = std::min<uint32_t>(
                  1024u, static_cast<uint32_t>((max_sparse_seq + 7) / 8));
              if (!emit(sc_slots_ki, t_groups, static_cast<uint32_t>(n_sparse_slots), 1, 256, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(idx_q_for_scores, err) &&
                                 kp.push_ptr(sc_va(sc_.idx_w_off), err) &&
                                 kp.push_ptr(ik_ptrs_va, err) &&
                                 kp.push_ptr(sc_va(sc_.slot_pos_arr_off), err) &&
                                 kp.push_ptr(sc_va(sc_.slot_sparse_ids_off), err) &&
                                 kp.push_ptr(idx_scores_buf_.va, err) &&
                                 kp.push<int32_t>(n_sparse_slots, err) &&
                                 kp.push<int32_t>(max_sparse_seq, err) &&
                                 kp.push<float>(w_scale, err) && kp.push<int32_t>(arch_.dsa_n_heads, err);
                        }) ||
                  !emit_gpu_topk(sc_va(sc_.slot_sparse_seq_lens_off), n_sparse_slots, max_sparse_seq) ||
                  !emit(k_.dsa_topk_emit, 1u, static_cast<uint32_t>(n_sparse_slots), 1, 256, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(idx_scores_buf_.va, err) &&
                                 kp.push_ptr(sc_va(sc_.slot_sparse_seq_lens_off), err) &&
                                 kp.push_ptr(sc_va(sc_.dsa_topk_state_off), err) &&
                                 kp.push_ptr(sc_va(sc_.idx_topk_off), err) &&
                                 kp.push<int32_t>(max_sparse_seq, err) &&
                                 kp.push<int32_t>(arch_.dsa_topk, err);
                        })) {
                return false;
              }
            } else {
              const auto* sc_tile_ki = idx_tq4 ? k_.dsa_scores_tile_tq4 : k_.dsa_scores_tile;
              const int32_t kv_stride = pos0 + M;
              const size_t row_bytes = static_cast<size_t>(kv_stride) * sizeof(float);
              const int32_t tile_rows = std::max<int32_t>(
                  1, std::min<int32_t>(M, std::min<int32_t>(kMaxTopkTileRows,
                                                            static_cast<int32_t>(kMaxIdxScoresBytes / row_bytes))));
              for (int32_t toff = 0; toff < M; toff += tile_rows) {
                const int32_t nt = std::min(tile_rows, M - toff);
                if (toff > 0 && !flush_burst()) return false;
                const int32_t tile_kv = pos0 + toff + nt;
                const uint32_t t_groups =
                    recording_baked
                        ? 256u
                        : std::min<uint32_t>(1024u, static_cast<uint32_t>((tile_kv + 7) / 8));
                const uint64_t q_tile_va = idx_q_for_scores + static_cast<size_t>(toff) * static_cast<size_t>(arch_.dsa_n_heads * arch_.dsa_head_dim) * sizeof(float);
                const uint64_t w_tile_va = sc_va(sc_.idx_w_off) + static_cast<size_t>(toff) * static_cast<size_t>(arch_.dsa_n_heads) * sizeof(float);
                const uint64_t sl_tile_va = sc_va(sc_.dsa_topk_seq_lens_off) + static_cast<size_t>(toff) * sizeof(int32_t);
                const uint64_t tk_out_va = sc_va(sc_.idx_topk_off) +
                                           static_cast<size_t>(toff) * static_cast<size_t>(arch_.dsa_topk) * sizeof(int32_t);
                const uint64_t tile_anc_va =
                    ancestry_va ? (ancestry_va + static_cast<size_t>(toff) * sizeof(uint32_t)) : 0ull;
                const int32_t idx_rows_per_tile =
                    std::max<int32_t>(1, 4096 / (arch_.dsa_n_heads * (idx_tq4 ? 64 : arch_.dsa_head_dim)));
                const uint32_t dsa_tile_gy =
                    static_cast<uint32_t>((nt + idx_rows_per_tile - 1) / idx_rows_per_tile);
                if (!emit(sc_tile_ki, t_groups, dsa_tile_gy, 1, 256, 1, 1,
                          [&](catalyst::KernargPacker& kp) {
                            return kp.push_ptr(q_tile_va, err) &&
                                   kp.push_ptr(w_tile_va, err) &&
                                   kp.push_ptr(idx_k_cache_va, err) &&
                                   kp.push_ptr(idx_scores_buf_.va, err) &&
                                   kp.push<int32_t>(nt, err) &&
                                   kp.push<int32_t>(pos0 + toff, err) &&
                                   kp.push<int32_t>(tile_kv, err) &&
                                   kp.push<float>(w_scale, err) &&
                                   kp.push_ptr(tile_anc_va, err) &&
                                   kp.push<int32_t>(tree_base, err) && kp.push<int32_t>(arch_.dsa_n_heads, err);
                          })) {
                  return false;
                }
                record_idx_scores_va_patch(sc_tile_ki, 3);
                record_pos0_patch(sc_tile_ki, 5);
                record_kv_stride_patch(sc_tile_ki, 6);
                record_pos0_patch(sc_tile_ki, 9);
                if (!emit_gpu_topk(sl_tile_va, nt, tile_kv) ||
                    !emit(k_.dsa_topk_emit, 1u, static_cast<uint32_t>(nt), 1, 256, 1, 1,
                          [&](catalyst::KernargPacker& kp) {
                            return kp.push_ptr(idx_scores_buf_.va, err) &&
                                   kp.push_ptr(sl_tile_va, err) &&
                                   kp.push_ptr(sc_va(sc_.dsa_topk_state_off), err) &&
                                   kp.push_ptr(tk_out_va, err) &&
                                   kp.push<int32_t>(tile_kv, err) &&
                                   kp.push<int32_t>(arch_.dsa_topk, err);
                          })) {
                  return false;
                }
                record_idx_scores_va_patch(k_.dsa_topk_emit, 0);
                record_kv_stride_patch(k_.dsa_topk_emit, 4);
              }
            }
            topk_va = sc_va(sc_.idx_topk_off);
          }
        }
        // Sparse/Full MQA-256 Attention: TQ4 FWHT-128 / FP16 WMMA / FA2 / FlashDecoding Split-K!
        uint64_t q_attn_va = sc_va(sc_.q_off);
        if (tq4) {
          if (!emit(k_.q_fwht256, static_cast<uint32_t>(arch_.n_heads), static_cast<uint32_t>(M), 1, 64, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.q_off), err) &&
                             kp.push_ptr(sc_va(sc_.q_rot_off), err) &&
                             kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(arch_.n_heads, err) &&
                             kp.push<int32_t>(0, err);
                    })) {
            return false;
          }
          q_attn_va = sc_va(sc_.q_rot_off);
        }
        if (is_multi) {
          if (max_slot_seq >= 256 && arch_.head_dim == 256 && arch_.n_heads <= 16) {
            const int32_t n_attend_max = std::min(max_slot_seq, arch_.dsa_topk);
            const int32_t n_splits = std::clamp<int32_t>((n_attend_max + 63) / 64, 4, 16);
            const auto* fs_ki = tq4 ? k_.mqa_flash_split_slots_tq4 : k_.mqa_flash_split_slots;
            if (!emit(fs_ki, static_cast<uint32_t>(n_splits), static_cast<uint32_t>(M), 1, 128, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(q_attn_va, err) &&
                               kp.push_ptr(k_ptrs_va, err) &&
                               kp.push_ptr(v_ptrs_va, err) &&
                               kp.push_ptr(sc_va(sc_.slot_pos_arr_off), err) &&
                               kp.push_ptr(topk_va, err) &&
                               kp.push_ptr(sc_va(sc_.slot_topk_row_arr_off), err) &&
                               kp.push_ptr(sc_va(sc_.flash_part_m_off), err) &&
                               kp.push_ptr(sc_va(sc_.flash_part_l_off), err) &&
                               kp.push_ptr(sc_va(sc_.flash_part_o_off), err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                               kp.push<int32_t>(arch_.dsa_topk, err) && kp.push<int32_t>(n_splits, err);
                      }) ||
                !emit(k_.mqa_flash_combine, static_cast<uint32_t>(arch_.n_heads), static_cast<uint32_t>(M), 1, 64, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.flash_part_m_off), err) &&
                               kp.push_ptr(sc_va(sc_.flash_part_l_off), err) &&
                               kp.push_ptr(sc_va(sc_.flash_part_o_off), err) &&
                               kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                               kp.push<int32_t>(n_splits, err) && kp.push<int32_t>(tq4 ? 1 : 0, err);
                      })) {
              return false;
            }
          } else {
            const auto* sw_ki = tq4 ? k_.mqa_slots_wmma_tq4 : k_.mqa_slots_wmma;
            if (!emit(sw_ki, static_cast<uint32_t>(M), 1, 1, 128, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(q_attn_va, err) &&
                               kp.push_ptr(k_ptrs_va, err) &&
                               kp.push_ptr(v_ptrs_va, err) &&
                               kp.push_ptr(sc_va(sc_.slot_pos_arr_off), err) &&
                               kp.push_ptr(topk_va, err) &&
                               kp.push_ptr(sc_va(sc_.slot_topk_row_arr_off), err) &&
                               kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                               kp.push<int32_t>(arch_.dsa_topk, err);
                      })) {
              return false;
            }
          }
        } else if (!need_sparse && M >= 8 && arch_.head_dim == 256 && arch_.n_heads <= 16) {
          const auto* fa2_ki = tq4 ? k_.mqa_prefill_fa2_tq4 : k_.mqa_prefill_fa2;
          if (!emit(fa2_ki, static_cast<uint32_t>((M + 3) / 4), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(q_attn_va, err) &&
                             kp.push_ptr(k_cache_va, err) &&
                             kp.push_ptr(v_cache_va, err) &&
                             kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                             kp.push<int32_t>(pos0, err) &&
                             kp.push_ptr(ancestry_va, err) && kp.push<int32_t>(tree_base, err);
                    })) {
            return false;
          }
        } else if (M <= 16 && arch_.head_dim == 256 && arch_.n_heads <= 16 &&
                   (need_sparse ? (arch_.dsa_topk >= 256) : (pos0 + 1 >= 256))) {
          const int32_t n_splits = 16;
          const auto* fs_ki = tq4 ? k_.mqa_flash_split_tq4 : k_.mqa_flash_split;
          if (!emit(fs_ki, static_cast<uint32_t>(n_splits), static_cast<uint32_t>(M), 1, 128, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(q_attn_va, err) &&
                             kp.push_ptr(k_cache_va, err) &&
                             kp.push_ptr(v_cache_va, err) &&
                             kp.push_ptr(topk_va, err) &&
                             kp.push_ptr(sc_va(sc_.flash_part_m_off), err) &&
                             kp.push_ptr(sc_va(sc_.flash_part_l_off), err) &&
                             kp.push_ptr(sc_va(sc_.flash_part_o_off), err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                             kp.push<int32_t>(pos0, err) && kp.push<int32_t>(arch_.dsa_topk, err) &&
                             kp.push<int32_t>(n_splits, err) &&
                             kp.push_ptr(ancestry_va, err) && kp.push<int32_t>(tree_base, err);
                    })) {
            return false;
          }
          record_pos0_patch(fs_ki, 9);
          record_pos0_patch(fs_ki, 13);
          if (!emit(k_.mqa_flash_combine, static_cast<uint32_t>(arch_.n_heads), static_cast<uint32_t>(M), 1, 64, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.flash_part_m_off), err) &&
                             kp.push_ptr(sc_va(sc_.flash_part_l_off), err) &&
                             kp.push_ptr(sc_va(sc_.flash_part_o_off), err) &&
                             kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                             kp.push<int32_t>(n_splits, err) && kp.push<int32_t>(tq4 ? 1 : 0, err);
                    })) {
            return false;
          }
        } else if (arch_.head_dim == 256 && arch_.n_heads <= 16 && (!tq4 || (!tree_mode && M > 16))) {
          const auto* pw_ki = tq4 ? k_.mqa_wmma_tq4 : k_.mqa_wmma;
          if (!emit(pw_ki, static_cast<uint32_t>(M), 1, 1, 128, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(q_attn_va, err) &&
                             kp.push_ptr(k_cache_va, err) &&
                             kp.push_ptr(v_cache_va, err) &&
                             kp.push_ptr(topk_va, err) &&
                             kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                             kp.push<int32_t>(pos0, err) && kp.push<int32_t>(arch_.dsa_topk, err) &&
                             kp.push_ptr(ancestry_va, err) && kp.push<int32_t>(tree_base, err);
                    })) {
            return false;
          }
          record_pos0_patch(pw_ki, 7);
          record_pos0_patch(pw_ki, 10);
        } else if (tq4) {
          if (!emit(k_.mqa_attn_tq4, static_cast<uint32_t>(arch_.n_heads), static_cast<uint32_t>(M), 1,
                    64, 1, 1, [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(q_attn_va, err) &&
                             kp.push_ptr(k_cache_va, err) &&
                             kp.push_ptr(v_cache_va, err) &&
                             kp.push_ptr(topk_va, err) &&
                             kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                             kp.push<int32_t>(pos0, err) && kp.push<int32_t>(arch_.dsa_topk, err) &&
                             kp.push_ptr(ancestry_va, err) && kp.push<int32_t>(tree_base, err);
                    })) {
            return false;
          }
          record_pos0_patch(k_.mqa_attn_tq4, 7);
          record_pos0_patch(k_.mqa_attn_tq4, 10);
        } else {
          if (!emit(k_.mqa_attn, static_cast<uint32_t>(arch_.n_heads), static_cast<uint32_t>(M), 1,
                    256, 1, 1, [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.q_off), err) &&
                             kp.push_ptr(k_cache_va, err) &&
                             kp.push_ptr(v_cache_va, err) &&
                             kp.push_ptr(topk_va, err) &&
                             kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                             kp.push<int32_t>(pos0, err) && kp.push<int32_t>(arch_.dsa_topk, err) &&
                             kp.push_ptr(ancestry_va, err) && kp.push<int32_t>(tree_base, err);
                    })) {
            return false;
          }
          record_pos0_patch(k_.mqa_attn, 7);
          record_pos0_patch(k_.mqa_attn, 10);
        }
        const int32_t qdim = arch_.n_heads * arch_.head_dim;
        if (!emit_quant(sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                        sc_va(sc_.x_bf16_off), M, qdim) ||
            !emit_linear(db.attn_out, sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off),
                         sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off), M, 0)) {
          return false;
        }
        if (use_shortcut_overlap) {
          if (db.ffn_up_exps.is_fitq2 && db.ffn_down_exps.is_fitq2) {
            if ((M >= 4 && !emit_fitq2_sort(false)) ||
                !emit_fitq2_prep(db.ffn_up_exps.fm2e_va, sc_va(sc_.lat_in_off), 0ull, L_ov, 1, false)) {
              return false;
            }
          } else if (!emit_nb(k_.moe_w1, static_cast<uint32_t>((H_exp_ov + 31) / 32),
                              static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(M), 128, 1, 1,
                              [&](catalyst::KernargPacker& kp) {
                                return kp.push_ptr(db.ffn_up_exps.qs_va, err) &&
                                       kp.push_ptr(db.ffn_up_exps.sc_va, err) &&
                                       kp.push<uint64_t>(db.ffn_up_exps.qs_exp_stride, err) &&
                                       kp.push<uint64_t>(db.ffn_up_exps.sc_exp_stride, err) &&
                                       kp.push<int32_t>(db.ffn_up_exps.sc_row_stride, err) &&
                                       kp.push_ptr(sc_va(sc_.lat_in_off), err) &&
                                       kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                       kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                       kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.top_k, err) &&
                                       kp.push<int32_t>(H_exp_ov, err) && kp.push<int32_t>(L_ov, err) &&
                                       kp.push<float>(arch_.clamp_scale, err);
                              })) {
            return false;
          }
        }
      }

      // Fused mixer wide_write + FFN wide_read_rms in ONE launch!
      if (db.has_dense_ffn || db.has_moe) {
        if (!emit(k_.wide_write_read_rms, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(sc_va(sc_.streams_off), err) &&
                           kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                           kp.push_ptr(0ull, err) &&
                           kp.push_ptr(db.hc_attn_write, err) &&
                           kp.push_ptr(db.hc_attn_mix, err) &&
                           kp.push_ptr(db.hc_ffn_read, err) &&
                           kp.push_ptr(db.ffn_norm, err) &&
                           kp.push_ptr(sc_va(sc_.norm1_f32_off), err) &&
                           kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                           kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                           kp.push_ptr(x1_bf16_va, err) &&
                           kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                           kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                           kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                           kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(S, err) && kp.push<float>(arch_.norm_eps, err);
                  })) {
          return false;
        }
        if (use_shortcut_overlap) {
          // Stage 4 overlap: 1-WG wide_write_read_rms hides 100% inside FITQ2 W1 (or MXFP4 W2)!
          if (db.ffn_up_exps.is_fitq2 && db.ffn_down_exps.is_fitq2) {
            if (!emit_fitq2_w1(db.ffn_up_exps, H_exp_ov, L_ov, false)) {
              return false;
            }
          } else if (!emit_nb(k_.moe_w2, static_cast<uint32_t>((L_ov + 7) / 8),
                              static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(M), 128, 1, 1,
                              [&](catalyst::KernargPacker& kp) {
                                return kp.push_ptr(db.ffn_down_exps.qs_va, err) &&
                                       kp.push_ptr(db.ffn_down_exps.sc_va, err) &&
                                       kp.push<uint64_t>(db.ffn_down_exps.qs_exp_stride, err) &&
                                       kp.push<uint64_t>(db.ffn_down_exps.sc_exp_stride, err) &&
                                       kp.push<int32_t>(db.ffn_down_exps.sc_row_stride, err) &&
                                       kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                       kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                       kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                       kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                                       kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.top_k, err) &&
                                       kp.push<int32_t>(L_ov, err) && kp.push<int32_t>(H_exp_ov, err);
                              })) {
            return false;
          }
        }
      } else {
        if (!emit(k_.wide_write, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(M), 1,
                  256, 1, 1, [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(sc_va(sc_.streams_off), err) &&
                           kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                           kp.push_ptr(0ull, err) &&
                           kp.push_ptr(db.hc_attn_write, err) &&
                           kp.push_ptr(db.hc_attn_mix, err) &&
                           kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(S, err);
                  })) {
          return false;
        }
      }

      // FFN sublayer (Dense OR Latent Shortcut MXFP4 MoE)
      auto emit_ffn_write_and_next = [&](uint64_t ffn_upd2_va) -> bool {
        if (b + 1 < arch_.n_blocks) {
          const auto& nb = dev_blocks_[static_cast<size_t>(b + 1)];
          const bool nxt_dual = nb.has_moe && nb.has_shortcut_moe && (nb.hc_moe_read != 0);
          next_attn_preloaded = true;
          return emit(k_.wide_write_read_rms, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.streams_off), err) &&
                               kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                               kp.push_ptr(ffn_upd2_va, err) &&
                               kp.push_ptr(db.hc_ffn_write, err) &&
                               kp.push_ptr(db.hc_ffn_mix, err) &&
                               kp.push_ptr(nb.hc_attn_read, err) &&
                               kp.push_ptr(nb.attn_norm, err) &&
                               kp.push_ptr(sc_va(sc_.norm1_f32_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                               kp.push_ptr(x1_bf16_va, err) &&
                               kp.push_ptr(nxt_dual ? nb.hc_moe_read : 0ull, err) &&
                               kp.push_ptr(nxt_dual ? nb.ffn_pre_exp_norm : 0ull, err) &&
                               kp.push_ptr(nxt_dual ? sc_va(sc_.norm2_f32_off) : 0ull, err) &&
                               kp.push_ptr(nxt_dual ? sc_va(sc_.x2_qs_off) : 0ull, err) &&
                               kp.push_ptr(nxt_dual ? sc_va(sc_.x2_qd_off) : 0ull, err) &&
                               kp.push_ptr(nxt_dual ? x2_bf16_va : 0ull, err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                               kp.push<int32_t>(S, err) && kp.push<float>(arch_.norm_eps, err);
                      });
        }
        if (n_final == M) {
          final_head_preloaded = true;
          return emit(k_.wide_write_read_rms, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.streams_off), err) &&
                               kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                               kp.push_ptr(ffn_upd2_va, err) &&
                               kp.push_ptr(db.hc_ffn_write, err) &&
                               kp.push_ptr(db.hc_ffn_mix, err) &&
                               kp.push_ptr(dev_hc_head_read_, err) &&
                               kp.push_ptr(dev_output_norm_, err) &&
                               kp.push_ptr(sc_va(sc_.norm1_f32_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                               kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                               kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                               kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                               kp.push<int32_t>(S, err) && kp.push<float>(arch_.norm_eps, err);
                      });
        }
        return emit(k_.wide_write, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(M), 1,
                    256, 1, 1, [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.streams_off), err) &&
                             kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                             kp.push_ptr(ffn_upd2_va, err) &&
                             kp.push_ptr(db.hc_ffn_write, err) &&
                             kp.push_ptr(db.hc_ffn_mix, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                             kp.push<int32_t>(S, err);
                    });
      };

      if (db.has_dense_ffn || db.has_moe) {
        if (db.has_dense_ffn) {
          const int32_t H_ffn = db.ffn_up.rows;
          if (!emit_linear(db.ffn_up, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.ffn_h_off), M, 0) ||
              !emit(k_.clamped_relu2, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                             kp.push_ptr(x1_bf16_va, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(H_ffn, err) &&
                             kp.push<float>(arch_.clamp_scale, err);
                    }) ||
              !emit_linear(db.ffn_down, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off), M, 0) ||
              !emit_ffn_write_and_next(0ull)) {
            return false;
          }
        } else if (db.has_moe && use_shortcut_overlap) {
          const int32_t H_sh = db.ffn_up_shexp.rows;
          if (db.ffn_up_exps.is_fitq2 && db.ffn_down_exps.is_fitq2) {
            // FITQ2 Zero-Extra-Barrier Co-Schedule (Stages 5-8):
            // Stage 5: shexp_up (bar) + fitq2_prep_act W2 (nb)
            // Stage 6: clamped_relu2 (bar)
            // Stage 7: shexp_down (bar) + fitq2_moe W2 (nb) — 100% concurrent!
            // Stage 8: moe_reduce_rmsnorm -> ffn_latent_up -> wide_write_read_rms
            if (!emit_linear(db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                             sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.ffn_h_off), M, 0, true) ||
                !emit_fitq2_prep(db.ffn_down_exps.fm2e_va, 0ull, sc_va(sc_.moe_act_off), H_exp_ov, 0, false) ||
                !emit(k_.clamped_relu2, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                               kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                               kp.push_ptr(x1_bf16_va, err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(H_sh, err) &&
                               kp.push<float>(arch_.clamp_scale, err);
                      }) ||
                !emit_linear(db.ffn_down_shexp, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off),
                             sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off), M, 0, true) ||
                !emit_fitq2_w2(db.ffn_down_exps, L_ov, H_exp_ov, false) ||
                !emit(k_.moe_reduce_rmsnorm, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                               kp.push_ptr(db.ffn_routed_norm, err) &&
                               kp.push_ptr(sc_va(sc_.lat_out_off), err) &&
                               kp.push_ptr(sc_va(sc_.x2_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.x2_qd_off), err) &&
                               kp.push_ptr(x2_bf16_va, err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.top_k, err) &&
                               kp.push<int32_t>(L_ov, err) && kp.push<float>(arch_.norm_eps, err);
                      }) ||
                !emit_linear(db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x2_qs_off),
                             sc_va(sc_.x2_qd_off), sc_va(sc_.x2_bf16_off), sc_va(sc_.upd2_off), M, 0, true) ||
                !emit_ffn_write_and_next(sc_va(sc_.upd2_off))) {
              return false;
            }
          } else {
          // Stages 5-8 of Shortcut MoE Dual-Stream Co-Schedule:
          // Stage 5: shexp_up (bar) + moe_reduce_rmsnorm -> x2_* (nb)
          // Stage 6: clamped_relu2 -> x_* (bar) + ffn_latent_up(x2_*) -> upd2 (nb)
          // Stage 7: shexp_down(x_*) -> upd1 (bar)
          // Stage 8: wide_write_read_rms(upd1 + upd2) -> next block (bar)
          if (!emit_linear(db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.ffn_h_off), M, 0, true) ||
              !emit_nb(k_.moe_reduce_rmsnorm, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                                kp.push_ptr(db.ffn_routed_norm, err) &&
                                kp.push_ptr(sc_va(sc_.lat_out_off), err) &&
                                kp.push_ptr(sc_va(sc_.x2_qs_off), err) &&
                                kp.push_ptr(sc_va(sc_.x2_qd_off), err) &&
                                kp.push_ptr(0ull, err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.top_k, err) &&
                                kp.push<int32_t>(L_ov, err) && kp.push<float>(arch_.norm_eps, err);
                       }) ||
              !emit(k_.clamped_relu2, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                             kp.push_ptr(x1_bf16_va, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(H_sh, err) &&
                             kp.push<float>(arch_.clamp_scale, err);
                    }) ||
              !emit_linear(db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x2_qs_off),
                           sc_va(sc_.x2_qd_off), sc_va(sc_.x2_bf16_off), sc_va(sc_.upd2_off), M, 0, false) ||
              !emit_linear(db.ffn_down_shexp, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off), M, 0, true) ||
              !emit_ffn_write_and_next(sc_va(sc_.upd2_off))) {
            return false;
          }
          }
        } else if (db.has_moe) {
          // Overlapped Group A: Shared up_proj (bar) + Router (nb) + Latent down_proj (nb)
          const int32_t H_sh = db.ffn_up_shexp.rows;
          const uint64_t r_f32 = dual_shortcut ? sc_va(sc_.norm2_f32_off) : sc_va(sc_.norm1_f32_off);
          const uint64_t r_qs = dual_shortcut ? sc_va(sc_.x2_qs_off) : sc_va(sc_.x_qs_off);
          const uint64_t r_qd = dual_shortcut ? sc_va(sc_.x2_qd_off) : sc_va(sc_.x_qd_off);
          const uint64_t r_bf = dual_shortcut ? sc_va(sc_.x2_bf16_off) : sc_va(sc_.x_bf16_off);
          const int32_t L = arch_.moe_latent_dim;
          const int32_t H_exp = arch_.expert_hidden_dim;
          if (!emit_linear(db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.ffn_h_off), M, 0, true) ||
              !emit_linear(db.ffn_gate_inp, r_f32, r_qs, r_qd, r_bf, sc_va(sc_.router_logits_off), M, 0, false) ||
              !emit_linear(db.ffn_latent_down, r_f32, r_qs, r_qd, r_bf, sc_va(sc_.lat_in_off), M, 0, false) ||
              // Overlapped Group B: Shared Clamped ReLU^2 (bar) + Router Top-K (nb)
              !emit(k_.clamped_relu2, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                             kp.push_ptr(x1_bf16_va, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(H_sh, err) &&
                             kp.push<float>(arch_.clamp_scale, err);
                    }) ||
              !emit_nb(k_.router_topk, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(sc_va(sc_.router_logits_off), err) &&
                                kp.push_ptr(db.ffn_exp_probs_b, err) &&
                                kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                                kp.push<int32_t>(arch_.top_k, err) &&
                                kp.push<float>(arch_.routed_scale, err) &&
                                kp.push<int32_t>(arch_.router_bias_in_score_space ? 1 : 0, err);
                       }) ||
              // Overlapped Group C: Shared down_proj (bar) + MoE W1 / group_sort (nb)
              !emit_linear(db.ffn_down_shexp, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off), M, 0, true)) {
            return false;
          }
          if (db.ffn_up_exps.is_fitq2 && db.ffn_down_exps.is_fitq2) {
            if (!emit_fitq2_prep(db.ffn_up_exps.fm2e_va, sc_va(sc_.lat_in_off), 0ull, L, 1, false)) {
              return false;
            }
            if (M > 64) {
              if (!emit_nb(k_.moe_group_sort, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                           kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                           kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                           kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                           kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                           kp.push_ptr(sc_va(sc_.moe_gw_off), err) &&
                           kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                           kp.push<int32_t>(arch_.top_k, err);
                  })) {
                return false;
              }
            } else if (M >= 4) {
              if (!emit_fitq2_sort(false)) return false;
            }
            if (!emit_fitq2_w1(db.ffn_up_exps, H_exp, L, true) ||
                !emit_fitq2_prep(db.ffn_down_exps.fm2e_va, 0ull, sc_va(sc_.moe_act_off), H_exp, 0, true) ||
                !emit_fitq2_w2(db.ffn_down_exps, L, H_exp, true)) {
              return false;
            }
          } else if (M >= 8) {
            const bool use_iu8_moe = ((L & 31) == 0 && (H_exp & 31) == 0 && arch_.n_experts <= 512);
            if (!emit_nb(k_.moe_group_sort, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                         kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                         kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                         kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                         kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                         kp.push_ptr(sc_va(sc_.moe_gw_off), err) &&
                         kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                         kp.push<int32_t>(arch_.top_k, err);
                })) {
              return false;
            }
            if (use_iu8_moe) {
              if (!emit_quant(sc_va(sc_.lat_in_off), sc_va(sc_.lat_in_qs_off),
                              sc_va(sc_.lat_in_qd_off), 0ull, M, L) ||
                  !emit(k_.moe_w1_iu8_grouped, static_cast<uint32_t>((H_exp + 63) / 64),
                        static_cast<uint32_t>(arch_.n_experts), 1, 128, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(db.ffn_up_exps.qs_va, err) &&
                                 kp.push_ptr(db.ffn_up_exps.sc_va, err) &&
                                 kp.push<uint64_t>(db.ffn_up_exps.qs_exp_stride, err) &&
                                 kp.push<uint64_t>(db.ffn_up_exps.sc_exp_stride, err) &&
                                 kp.push<int32_t>(db.ffn_up_exps.sc_row_stride, err) &&
                                 kp.push_ptr(sc_va(sc_.lat_in_qs_off), err) &&
                                 kp.push_ptr(sc_va(sc_.lat_in_qd_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_act_d_off), err) &&
                                 kp.push<int32_t>(arch_.top_k, err) &&
                                 kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(L, err) &&
                                 kp.push<float>(arch_.clamp_scale, err);
                        }) ||
                  !emit(k_.moe_w2_iu8_grouped, static_cast<uint32_t>((L + 63) / 64),
                        static_cast<uint32_t>(arch_.n_experts), 1, 128, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(db.ffn_down_exps.qs_va, err) &&
                                 kp.push_ptr(db.ffn_down_exps.sc_va, err) &&
                                 kp.push<uint64_t>(db.ffn_down_exps.qs_exp_stride, err) &&
                                 kp.push<uint64_t>(db.ffn_down_exps.sc_exp_stride, err) &&
                                 kp.push<int32_t>(db.ffn_down_exps.sc_row_stride, err) &&
                                 kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_act_d_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_gw_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                                 kp.push<int32_t>(arch_.top_k, err) &&
                                 kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err);
                        })) {
                return false;
              }
            } else {
              if (!emit(k_.moe_w1_grouped, static_cast<uint32_t>((H_exp + 63) / 64),
                        static_cast<uint32_t>(arch_.n_experts), 1, 128, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(db.ffn_up_exps.qs_va, err) &&
                                 kp.push_ptr(db.ffn_up_exps.sc_va, err) &&
                                 kp.push<uint64_t>(db.ffn_up_exps.qs_exp_stride, err) &&
                                 kp.push<uint64_t>(db.ffn_up_exps.sc_exp_stride, err) &&
                                 kp.push<int32_t>(db.ffn_up_exps.sc_row_stride, err) &&
                                 kp.push_ptr(sc_va(sc_.lat_in_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                 kp.push<int32_t>(arch_.top_k, err) &&
                                 kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(L, err) &&
                                 kp.push<float>(arch_.clamp_scale, err);
                        }) ||
                  !emit(k_.moe_w2_grouped, static_cast<uint32_t>((L + 63) / 64),
                        static_cast<uint32_t>(arch_.n_experts), 1, 128, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(db.ffn_down_exps.qs_va, err) &&
                                 kp.push_ptr(db.ffn_down_exps.sc_va, err) &&
                                 kp.push<uint64_t>(db.ffn_down_exps.qs_exp_stride, err) &&
                                 kp.push<uint64_t>(db.ffn_down_exps.sc_exp_stride, err) &&
                                 kp.push<int32_t>(db.ffn_down_exps.sc_row_stride, err) &&
                                 kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_gw_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                                 kp.push<int32_t>(arch_.top_k, err) &&
                                 kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err);
                        })) {
                return false;
              }
            }
          } else {
            // Decode path: High-Occupancy 32-row/WG W1 (-> pre-paired FP16) + 64-bit Staggered W2!
            if (!emit_nb(k_.moe_w1, static_cast<uint32_t>((H_exp + 31) / 32),
                         static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(M), 128, 1, 1,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(db.ffn_up_exps.qs_va, err) &&
                                  kp.push_ptr(db.ffn_up_exps.sc_va, err) &&
                                  kp.push<uint64_t>(db.ffn_up_exps.qs_exp_stride, err) &&
                                  kp.push<uint64_t>(db.ffn_up_exps.sc_exp_stride, err) &&
                                  kp.push<int32_t>(db.ffn_up_exps.sc_row_stride, err) &&
                                  kp.push_ptr(sc_va(sc_.lat_in_off), err) &&
                                  kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                  kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.top_k, err) &&
                                  kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(L, err) &&
                                  kp.push<float>(arch_.clamp_scale, err);
                         }) ||
                !emit(k_.moe_w2, static_cast<uint32_t>((L + 7) / 8),
                      static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(M),
                      128, 1, 1, [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(db.ffn_down_exps.qs_va, err) &&
                               kp.push_ptr(db.ffn_down_exps.sc_va, err) &&
                               kp.push<uint64_t>(db.ffn_down_exps.qs_exp_stride, err) &&
                               kp.push<uint64_t>(db.ffn_down_exps.sc_exp_stride, err) &&
                               kp.push<int32_t>(db.ffn_down_exps.sc_row_stride, err) &&
                               kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                               kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                               kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.top_k, err) &&
                               kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err);
                      })) {
              return false;
            }
          }
          // Fused MoE Top-K Reduce + Post-Expert Latent RMSNorm + Q8_1 -> up_proj (768 -> 3072) -> upd2
          if (!emit(k_.moe_reduce_rmsnorm, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                             kp.push_ptr(db.ffn_routed_norm, err) &&
                             kp.push_ptr(sc_va(sc_.lat_out_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                             kp.push_ptr(x1_bf16_va, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.top_k, err) &&
                             kp.push<int32_t>(L, err) && kp.push<float>(arch_.norm_eps, err);
                    }) ||
              !emit_linear(db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd2_off), M, 0) ||
              !emit_ffn_write_and_next(sc_va(sc_.upd2_off))) {
            return false;
          }
        }
      }
    }

    // 3. Final wide-residual readout + output_norm (already done when fused with block 39!)
    const int32_t row_start = M - n_final;
    const uint64_t final_streams_va =
        sc_va(sc_.streams_off) + static_cast<size_t>(row_start) * S * D * sizeof(float);
    if (!final_head_preloaded) {
      if (!emit(k_.wide_read_rms, static_cast<uint32_t>(n_final), 1, 1, 256, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(final_streams_va, err) &&
                         kp.push_ptr(dev_hc_head_read_, err) &&
                         kp.push_ptr(dev_output_norm_, err) &&
                         kp.push_ptr(sc_va(sc_.norm1_f32_off), err) &&
                         kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                         kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                         kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                         kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                         kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                         kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                         kp.push<int32_t>(n_final, err) && kp.push<int32_t>(D, err) &&
                         kp.push<int32_t>(S, err) && kp.push<float>(arch_.norm_eps, err);
                })) {
        return false;
      }
    }

    if (n_logit_rows > 0) {
      const int32_t logit_row_off = n_final - n_logit_rows;
      const uint64_t ln_f32 = sc_va(sc_.norm1_f32_off) + static_cast<size_t>(logit_row_off) * D * sizeof(float);
      const uint64_t ln_qs  = sc_va(sc_.x_qs_off) + static_cast<size_t>(logit_row_off) * D;
      const uint64_t ln_qd  = sc_va(sc_.x_qd_off) + static_cast<size_t>(logit_row_off) * (D / 32) * sizeof(float);
      const uint64_t ln_bf  = sc_va(sc_.x_bf16_off) + static_cast<size_t>(logit_row_off) * D * sizeof(uint16_t);
      if (use_shortlist) {
        const int32_t V = arch_.vocab_size;
        const int32_t wpr = sl_layout_.words_per_row;
        const uint64_t p0_va = sl_weights_buf_.va + sl_layout_.plane0_off;
        const uint64_t p1_va = sl_weights_buf_.va + sl_layout_.plane1_off;
        const uint64_t rs_va = sl_weights_buf_.va + sl_layout_.row_scale_off;
        const uint64_t scores_va = sl_scratch_buf_.va + sl_scores_off_;
        const uint64_t scores_k1_va = sl_scratch_buf_.va + sl_scores_k1_off_;
        const uint64_t cand1_va = sl_scratch_buf_.va + sl_cand1_off_;
        const uint64_t out_ids_va = sl_scratch_buf_.va + sl_out_ids_off_;
        const uint64_t out_logits_va = sl_scratch_buf_.va + sl_out_logits_off_;
        const uint64_t out_cnt_va = sl_scratch_buf_.va + sl_out_cnt_off_;
        const uint64_t out_margin_va = sl_scratch_buf_.va + sl_out_margin_off_;
        const uint64_t force_ids_va = sc_va(sc_.tok_off);
        const int32_t n_force = std::min<int32_t>(M, kLmHeadMaxForceIds);
        const bool use_1b2b =
            (opts_.lm_head_shortlist_mode == MuseLmHeadShortlistMode::OneTwoBit) ||
            (opts_.lm_head_shortlist_mode == MuseLmHeadShortlistMode::Auto && n_logit_rows <= 5);
        if (use_1b2b) {
          const int32_t n_k1 = std::min(V, sl_k1_);
          if (!emit(k_.lm_head_1b_score_m8, static_cast<uint32_t>((V + 3) / 4), 1, 1, 128, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(p0_va, err) && kp.push_ptr(rs_va, err) &&
                             kp.push<int32_t>(wpr, err) && kp.push_ptr(ln_qs, err) &&
                             kp.push_ptr(ln_qd, err) && kp.push_ptr(scores_va, err) &&
                             kp.push<int32_t>(n_logit_rows, err) && kp.push<int32_t>(V, err);
                    }) ||
              !emit(k_.lm_head_topk_radix, static_cast<uint32_t>(n_logit_rows), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(scores_va, err) && kp.push_ptr(0ull, err) &&
                             kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                             kp.push_ptr(cand1_va, err) && kp.push_ptr(0ull, err) &&
                             kp.push_ptr(0ull, err) && kp.push<int32_t>(n_logit_rows, err) &&
                             kp.push<int32_t>(V, err) && kp.push<int32_t>(n_k1, err) &&
                             kp.push<int32_t>(n_k1, err) && kp.push<int32_t>(V, err);
                    }) ||
              !emit(k_.lm_head_2b_score_gather, static_cast<uint32_t>((n_k1 + 3) / 4),
                    static_cast<uint32_t>(n_logit_rows), 1, 128, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(p0_va, err) && kp.push_ptr(p1_va, err) &&
                             kp.push_ptr(rs_va, err) && kp.push<int32_t>(wpr, err) &&
                             kp.push_ptr(cand1_va, err) && kp.push_ptr(ln_qs, err) &&
                             kp.push_ptr(ln_qd, err) && kp.push_ptr(scores_k1_va, err) &&
                             kp.push<int32_t>(n_logit_rows, err) && kp.push<int32_t>(n_k1, err);
                    }) ||
              !emit(k_.lm_head_topk_radix, static_cast<uint32_t>(n_logit_rows), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(scores_k1_va, err) && kp.push_ptr(cand1_va, err) &&
                             kp.push_ptr(force_ids_va, err) && kp.push<int32_t>(n_force, err) &&
                             kp.push_ptr(out_ids_va, err) && kp.push_ptr(out_cnt_va, err) &&
                             kp.push_ptr(out_margin_va, err) && kp.push<int32_t>(n_logit_rows, err) &&
                             kp.push<int32_t>(n_k1, err) && kp.push<int32_t>(sl_k2_, err) &&
                             kp.push<int32_t>(sl_id_stride_, err) && kp.push<int32_t>(V, err);
                    })) {
            return false;
          }
        } else {
          if (!emit(k_.lm_head_2b_score_m8, static_cast<uint32_t>((V + 3) / 4), 1, 1, 128, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(p0_va, err) && kp.push_ptr(p1_va, err) &&
                             kp.push_ptr(rs_va, err) && kp.push<int32_t>(wpr, err) &&
                             kp.push_ptr(ln_qs, err) && kp.push_ptr(ln_qd, err) &&
                             kp.push_ptr(scores_va, err) && kp.push<int32_t>(n_logit_rows, err) &&
                             kp.push<int32_t>(V, err);
                    }) ||
              !emit(k_.lm_head_topk_radix, static_cast<uint32_t>(n_logit_rows), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(scores_va, err) && kp.push_ptr(0ull, err) &&
                             kp.push_ptr(force_ids_va, err) && kp.push<int32_t>(n_force, err) &&
                             kp.push_ptr(out_ids_va, err) && kp.push_ptr(out_cnt_va, err) &&
                             kp.push_ptr(out_margin_va, err) && kp.push<int32_t>(n_logit_rows, err) &&
                             kp.push<int32_t>(V, err) && kp.push<int32_t>(sl_k2_, err) &&
                             kp.push<int32_t>(sl_id_stride_, err) && kp.push<int32_t>(V, err);
                    })) {
            return false;
          }
        }
        if (dev_output_w_.kind == MatKind::Q8Soa) {
          if (!emit(k_.q8_gemv_gather, static_cast<uint32_t>((sl_id_stride_ + 3) / 4),
                    static_cast<uint32_t>(n_logit_rows), 1, 128, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(dev_output_w_.va, err) && kp.push_ptr(dev_output_w_.sc_va, err) &&
                             kp.push<int32_t>(dev_output_w_.sc_stride, err) &&
                             kp.push_ptr(out_ids_va, err) && kp.push_ptr(out_cnt_va, err) &&
                             kp.push<int32_t>(sl_id_stride_, err) && kp.push_ptr(ln_qs, err) &&
                             kp.push_ptr(ln_qd, err) && kp.push_ptr(out_logits_va, err) &&
                             kp.push<int32_t>(n_logit_rows, err) && kp.push<int32_t>(V, err) &&
                             kp.push<int32_t>(D, err);
                    })) {
            return false;
          }
        } else {
          if (!emit(k_.bf16_gemv_gather, static_cast<uint32_t>((sl_id_stride_ + 3) / 4),
                    static_cast<uint32_t>(n_logit_rows), 1, 128, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(dev_output_w_.va, err) &&
                             kp.push_ptr(out_ids_va, err) && kp.push_ptr(out_cnt_va, err) &&
                             kp.push<int32_t>(sl_id_stride_, err) && kp.push_ptr(ln_f32, err) &&
                             kp.push_ptr(out_logits_va, err) &&
                             kp.push<int32_t>(n_logit_rows, err) && kp.push<int32_t>(V, err) &&
                             kp.push<int32_t>(D, err);
                    })) {
            return false;
          }
        }
        if (!emit(k_.shortlist_minp_extract, static_cast<uint32_t>(n_logit_rows), 1, 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(out_ids_va, err) && kp.push_ptr(out_logits_va, err) &&
                           kp.push_ptr(out_cnt_va, err) && kp.push_ptr(out_margin_va, err) &&
                           kp.push_ptr(sc_va(sc_.minp_deltas_off), err) &&
                           kp.push_ptr(sc_va(sc_.minp_cnt_off), err) &&
                           kp.push_ptr(sc_va(sc_.minp_ovf_off), err) &&
                           kp.push_ptr(sc_va(sc_.argmax_off), err) &&
                           kp.push_ptr(sc_va(sc_.minp_max_off), err) &&
                           kp.push_ptr(sc_va(sc_.minp_ids_off), err) &&
                           kp.push_ptr(sc_va(sc_.minp_logits_off), err) &&
                           kp.push<int32_t>(n_logit_rows, err) &&
                           kp.push<int32_t>(sl_id_stride_, err) &&
                           kp.push<int32_t>(sl_k2_, err) &&
                           kp.push<int32_t>(kMinpMaxCands, err) &&
                           kp.push<float>(opts_.lm_head_shortlist_margin_min, err);
                  })) {
          return false;
        }
      } else {
        const size_t need_logit_bytes =
            static_cast<size_t>(n_logit_rows) * static_cast<size_t>(arch_.vocab_size) * sizeof(float);
        if (need_logit_bytes > logits_buf_.size) {
          if (!flush_burst()) return false;
          kfd_->free_buffer(logits_buf_);
          if (!kfd_->alloc_coherent_uma(need_logit_bytes, 2ull << 20, logits_buf_, err)) {
            return false;
          }
        }
        if (!emit_linear(dev_output_w_, ln_f32, ln_qs, ln_qd, ln_bf, logits_buf_.va, n_logit_rows, 0)) {
          return false;
        }
        if ((out_minp_rows || can_use_baked) && k_.logits_minp_extract) {
          if (!emit(k_.logits_minp_extract, static_cast<uint32_t>(n_logit_rows), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(logits_buf_.va, err) &&
                             kp.push_ptr(sc_va(sc_.minp_deltas_off), err) &&
                             kp.push_ptr(sc_va(sc_.minp_cnt_off), err) &&
                             kp.push_ptr(sc_va(sc_.minp_ovf_off), err) &&
                             kp.push_ptr(sc_va(sc_.argmax_off), err) &&
                             kp.push_ptr(sc_va(sc_.minp_max_off), err) &&
                             kp.push_ptr(sc_va(sc_.minp_ids_off), err) &&
                             kp.push_ptr(sc_va(sc_.minp_logits_off), err) &&
                             kp.push<int32_t>(n_logit_rows, err) &&
                             kp.push<int32_t>(arch_.vocab_size, err) &&
                             kp.push<int32_t>(kMinpMaxCands, err);
                    })) {
            return false;
          }
        } else if (!emit(k_.argmax_f32, static_cast<uint32_t>(n_logit_rows), 1, 1, 256, 1, 1,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(logits_buf_.va, err) &&
                                  kp.push_ptr(sc_va(sc_.argmax_off), err) &&
                                  kp.push<int32_t>(n_logit_rows, err) &&
                                  kp.push<int32_t>(arch_.vocab_size, err);
                         })) {
          return false;
        }
      }
    }

    if (!flush_burst()) return false;
    std::atomic_thread_fence(std::memory_order_acquire);
    if (use_shortlist && shortlist_any_overflow(n_logit_rows)) {
      if (!fallback_full_lm_head_aql(n_final, n_logit_rows, out_minp_rows != nullptr, err)) return false;
    }

    // Save post-output_norm hidden states for MTP (per-slot on multi-slot batch!)
    const float* final_h_ptr = reinterpret_cast<const float*>(scratch_buf_.cpu_bytes() + sc_.norm1_f32_off);
    if (is_multi) {
      out_argmax.resize(static_cast<size_t>(M));
      std::memcpy(out_argmax.data(), scratch_buf_.cpu_bytes() + sc_.argmax_off,
                  static_cast<size_t>(M) * sizeof(int32_t));
      if (out_minp_rows) populate_minp_rows(M, *out_minp_rows);
      if (out_flat_logits) {
        const size_t n_el = static_cast<size_t>(M) * static_cast<size_t>(arch_.vocab_size);
        out_flat_logits->resize(n_el);
        std::memcpy(out_flat_logits->data(), logits_buf_.cpu_ptr, n_el * sizeof(float));
      }
      if (out_all_logits) out_all_logits->resize(static_cast<size_t>(M));
      if (is_multi_verify) {
        if (out_all_logits) {
          for (int32_t i = 0; i < M; ++i) {
            auto& dst = (*out_all_logits)[static_cast<size_t>(i)];
            dst.resize(static_cast<size_t>(arch_.vocab_size));
            const float* row = static_cast<const float*>(logits_buf_.cpu_ptr) +
                               static_cast<size_t>(i) * arch_.vocab_size;
            std::memcpy(dst.data(), row, static_cast<size_t>(arch_.vocab_size) * sizeof(float));
          }
        }
        return true;
      }
      for (int32_t i = 0; i < M; ++i) {
        auto& ms = slots_[static_cast<size_t>(multi_slots[static_cast<size_t>(i)])];
        std::memcpy(ms.trunk_last_h.data(),
                    final_h_ptr + static_cast<size_t>(i) * D,
                    static_cast<size_t>(D) * sizeof(float));
        if (out_all_logits) {
          auto& dst = (*out_all_logits)[static_cast<size_t>(i)];
          dst.resize(static_cast<size_t>(arch_.vocab_size));
          const float* row = static_cast<const float*>(logits_buf_.cpu_ptr) +
                             static_cast<size_t>(i) * arch_.vocab_size;
          std::memcpy(dst.data(), row, static_cast<size_t>(arch_.vocab_size) * sizeof(float));
        }
        ms.cur_pos += 1;
        ms.mtp_pos = std::max(0, ms.cur_pos - 1);
      }
      return true;
    }
    if (out_all_h) {
      out_all_h->insert(out_all_h->end(), final_h_ptr, final_h_ptr + static_cast<size_t>(M) * D);
    }
    if (!tree_mode) {
      std::memcpy(sl.trunk_last_h.data(),
                  final_h_ptr + static_cast<size_t>(n_final - 1) * D,
                  static_cast<size_t>(D) * sizeof(float));
    }

    out_argmax.resize(static_cast<size_t>(n_logit_rows));
    if (n_logit_rows > 0) {
      std::memcpy(out_argmax.data(), scratch_buf_.cpu_bytes() + sc_.argmax_off,
                  static_cast<size_t>(n_logit_rows) * sizeof(int32_t));
      if (out_minp_rows) populate_minp_rows(n_logit_rows, *out_minp_rows);
      if (out_last_logits) {
        out_last_logits->resize(static_cast<size_t>(arch_.vocab_size));
        const float* last_row = static_cast<const float*>(logits_buf_.cpu_ptr) +
                                static_cast<size_t>(n_logit_rows - 1) * arch_.vocab_size;
        std::memcpy(out_last_logits->data(), last_row,
                    static_cast<size_t>(arch_.vocab_size) * sizeof(float));
      }
      if (out_all_logits) {
        out_all_logits->resize(static_cast<size_t>(n_logit_rows));
        for (int32_t r = 0; r < n_logit_rows; ++r) {
          auto& dst = (*out_all_logits)[static_cast<size_t>(r)];
          dst.resize(static_cast<size_t>(arch_.vocab_size));
          const float* row = static_cast<const float*>(logits_buf_.cpu_ptr) +
                             static_cast<size_t>(r) * arch_.vocab_size;
          std::memcpy(dst.data(), row, static_cast<size_t>(arch_.vocab_size) * sizeof(float));
        }
      }
    }
    if (!tree_mode) {
      sl.cur_pos += M;
    }
    return true;
  }

  // Built-in MTP (blk.40) single-token step: single-stream SparseMQA + Shortcut Latent MoE
  bool forward_mtp_one(
      int32_t tok_id, int32_t m_pos, bool from_trunk_h, int32_t& out_tok, std::string& err,
      std::vector<float>* out_logits = nullptr) {
    return forward_mtp_one_impl(tok_id, m_pos, from_trunk_h, nullptr, /*compute_logits=*/true, out_tok, err, out_logits);
  }

  bool forward_mtp_one_ext(
      int32_t tok_id, int32_t m_pos, const float* ext_h, bool compute_logits, int32_t& out_tok, std::string& err) {
    return forward_mtp_one_impl(tok_id, m_pos, false, ext_h, compute_logits, out_tok, err);
  }

  void patch_mtp_step_kernargs(
      const SlotState& sl, uint8_t* bk, const BakedMtpStepPatches& p, int32_t m_pos) const noexcept {
    const auto& db = dev_blocks_[static_cast<size_t>(arch_.n_blocks)];
    uint64_t k_cache_va = 0, v_cache_va = 0;
    layer_kv_va(sl, db.dsa_idx, k_cache_va, v_cache_va);
    const size_t kv_rb = layer_kv_row_bytes(db.dsa_idx);
    const int32_t win_start = sl.mtp_rows.first(m_pos, mtp_window());
    const int32_t rel_mpos = m_pos - win_start;
    const uint64_t k_win_va = k_cache_va + static_cast<size_t>(win_start) * kv_rb;
    const uint64_t v_win_va = v_cache_va + static_cast<size_t>(win_start) * kv_rb;
    for (size_t off : p.pos0_patch_offs) std::memcpy(bk + off, &m_pos, sizeof(int32_t));
    for (size_t off : p.rel_mpos_patch_offs) std::memcpy(bk + off, &rel_mpos, sizeof(int32_t));
    for (size_t off : p.k_win_va_patch_offs) std::memcpy(bk + off, &k_win_va, sizeof(uint64_t));
    for (size_t off : p.v_win_va_patch_offs) std::memcpy(bk + off, &v_win_va, sizeof(uint64_t));
  }

  // Shared single-step blk.40 packet emitter (composed by forward_mtp_one_impl and 1-burst forward_mtp_chain_aql).
  bool emit_mtp_single_step_packets(
      const SlotState& sl,
      int32_t m_pos,
      bool from_trunk_h,
      bool compute_logits,
      bool use_minp_extract,
      const DevMatrix& head_w,
      int32_t head_v,
      uint8_t* ka_host,
      uint64_t ka_va,
      size_t ka_cap,
      size_t& ka_off,
      std::vector<catalyst::AqlKernelDispatchPacket>& pkts,
      BakedMtpStepPatches* patches,
      std::string& err,
      uint64_t stop_flag_va = 0ull) const {
    const auto& db = dev_blocks_[static_cast<size_t>(arch_.n_blocks)];
    const int32_t D = arch_.dim;
    const int32_t L = arch_.moe_latent_dim;
    const int32_t H_exp = arch_.expert_hidden_dim;
    const int32_t H_sh = db.ffn_up_shexp.rows;
    const int32_t win_start = sl.mtp_rows.first(m_pos, mtp_window());
    const int32_t rel_mpos = m_pos - win_start;
    const int32_t mtp_flash = (rel_mpos + 1 >= 256 && arch_.head_dim == 256 && arch_.n_heads <= 16) ? 1 : 0;

    size_t last_mtp_ka_off = 0;
    const auto hctx = kfd_->hidden_kernarg_context();
    auto sc_va = [&](size_t off) -> uint64_t { return scratch_buf_.va + off; };

    auto emit_impl = [&](const catalyst::AqlKernelInfo* ki,
                         uint32_t gx, uint32_t gy, uint32_t gz,
                         uint16_t bx, uint16_t by, uint16_t bz,
                         bool barrier,
                         auto&& pack_fn) -> bool {
      const size_t align = std::max<size_t>(16u, ki->kernarg_segment_align);
      ka_off = align_up(ka_off, align);
      if (ka_off + ki->kernarg_segment_size > ka_cap) {
        err = "MTP AQL kernarg buffer overflow";
        return false;
      }
      last_mtp_ka_off = ka_off;
      catalyst::KernargPacker kp(*ki, std::span<uint8_t>(ka_host + ka_off, ki->kernarg_segment_size));
      if (!pack_fn(kp)) return false;
      if (!kp.finalize(gx, gy, gz, bx, by, bz, err, hctx)) return false;
      catalyst::AqlKernelDispatchPacket pkt{};
      if (!kfd_->make_dispatch_packet(hsaco_, *ki, ka_va + ka_off, gx, gy, gz, bx, by, bz, pkt, err)) {
        return false;
      }
      if (!barrier) {
        pkt.header = catalyst::make_aql_header(
            catalyst::kAqlPacketTypeKernelDispatch, false,
            catalyst::kAqlFenceScopeAgent, catalyst::kAqlFenceScopeAgent);
      }
      pkts.push_back(pkt);
      ka_off += ki->kernarg_segment_size;
      return true;
    };
    auto record_patch = [&](std::vector<size_t>& vec, const catalyst::AqlKernelInfo* ki, size_t arg_idx) {
      if (patches) {
        vec.push_back(last_mtp_ka_off + static_cast<size_t>(ki->explicit_args[arg_idx].offset));
      }
    };
    auto emit = [&](const catalyst::AqlKernelInfo* ki,
                    uint32_t gx, uint32_t gy, uint32_t gz,
                    uint16_t bx, uint16_t by, uint16_t bz,
                    auto&& pack_fn) -> bool {
      return emit_impl(ki, gx, gy, gz, bx, by, bz, true, pack_fn);
    };
    auto emit_nb = [&](const catalyst::AqlKernelInfo* ki,
                       uint32_t gx, uint32_t gy, uint32_t gz,
                       uint16_t bx, uint16_t by, uint16_t bz,
                       auto&& pack_fn) -> bool {
      return emit_impl(ki, gx, gy, gz, bx, by, bz, false, pack_fn);
    };

    auto emit_quant = [&](uint64_t x_va, uint64_t qs_va, uint64_t qd_va, uint64_t bf_va, int32_t K) -> bool {
      return emit(k_.quant_x, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
        return kp.push_ptr(x_va, err) && kp.push_ptr(qs_va, err) &&
               kp.push_ptr(qd_va, err) && kp.push_ptr(bf_va, err) &&
               kp.push<int32_t>(1, err) && kp.push<int32_t>(K, err);
      });
    };

    auto emit_lin1 = [&](const DevMatrix& mat, uint64_t xf, uint64_t xq, uint64_t xd, uint64_t y,
                         int32_t add_r, bool barrier = true) -> bool {
      return emit_linear_aql(emit_impl, mat, xf, xq, xd, 0ull, y, 1, add_r, barrier, err);
    };

    const uint64_t h_in_va = from_trunk_h ? sc_va(sc_.trunk_last_h_off) : sc_va(sc_.mtp_last_h_off);
    uint64_t k_cache_va = 0, v_cache_va = 0;
    layer_kv_va(sl, db.dsa_idx, k_cache_va, v_cache_va);
    const size_t kv_rb = layer_kv_row_bytes(db.dsa_idx);
    const uint64_t k_win_va = k_cache_va + static_cast<size_t>(win_start) * kv_rb;
    const uint64_t v_win_va = v_cache_va + static_cast<size_t>(win_start) * kv_rb;
    const bool use_mtp_shortcut_overlap = db.has_shortcut_moe;
    const bool is_fitq2 = (db.ffn_up_exps.is_fitq2 && db.ffn_down_exps.is_fitq2);

    // 1. Embed tok_id -> concat RMSNorm(emb, enorm) + RMSNorm(h, hnorm) -> eh_proj -> mtp_res_off
    if (!emit(k_.embed_streams, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(dev_token_embd_, err) && kp.push_ptr(sc_va(sc_.tok_off), err) &&
                 kp.push_ptr(sc_va(sc_.upd1_off), err) && kp.push<int32_t>(1, err) &&
                 kp.push<int32_t>(D, err) && kp.push<int32_t>(1, err) && kp.push<int32_t>(embed_fmt_, err);
        }) ||
        !emit(k_.mtp_concat_norm, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.upd1_off), err) && kp.push_ptr(h_in_va, err) &&
                 kp.push_ptr(db.nextn_enorm, err) && kp.push_ptr(db.nextn_hnorm, err) &&
                 kp.push_ptr(sc_va(sc_.mtp_cat_off), err) && kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                 kp.push_ptr(sc_va(sc_.x_qd_off), err) && kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                 kp.push<int32_t>(1, err) && kp.push<int32_t>(D, err) && kp.push<float>(arch_.norm_eps, err);
        }) ||
        !emit_lin1(db.nextn_eh_proj, sc_va(sc_.mtp_cat_off), sc_va(sc_.x_qs_off),
                   sc_va(sc_.x_qd_off), sc_va(sc_.mtp_res_off), 0) ||
        // 2. Pre-attn RMSNorm + overlapped shortcut_norm (disjoint outputs norm1/x_* vs norm2/x2_*)
        !emit(k_.rms_norm, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.mtp_res_off), err) && kp.push_ptr(0ull, err) &&
                 kp.push_ptr(0ull, err) && kp.push_ptr(db.attn_norm, err) &&
                 kp.push_ptr(sc_va(sc_.norm1_f32_off), err) && kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                 kp.push_ptr(sc_va(sc_.x_qd_off), err) && kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                 kp.push<int32_t>(1, err) && kp.push<int32_t>(D, err) && kp.push<float>(arch_.norm_eps, err);
        })) {
      return false;
    }

    if (db.has_shortcut_moe) {
      if (!emit_nb(k_.rms_norm, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
            return kp.push_ptr(sc_va(sc_.mtp_res_off), err) && kp.push_ptr(0ull, err) &&
                   kp.push_ptr(0ull, err) && kp.push_ptr(db.ffn_pre_exp_norm, err) &&
                   kp.push_ptr(sc_va(sc_.norm2_f32_off), err) && kp.push_ptr(sc_va(sc_.x2_qs_off), err) &&
                   kp.push_ptr(sc_va(sc_.x2_qd_off), err) && kp.push_ptr(sc_va(sc_.x2_bf16_off), err) &&
                   kp.push<int32_t>(1, err) && kp.push<int32_t>(D, err) && kp.push<float>(arch_.norm_eps, err);
          })) {
        return false;
      }
    }

    // 3. MQA-256 Attention + Shortcut MoE Dual-Stream Co-Schedule (Stages 1-4)!
    auto emit_lora_one = [&](solospec::LoraTargetProj proj, uint64_t x_va, uint64_t y_va, int32_t tmp_slot) -> bool {
      if (!mtp_lora_loaded_) return true;
      return emit_lora_site_aql(
          mtp_lora_layer_.projs[static_cast<size_t>(proj)], x_va, y_va, 1, tmp_slot, true, emit_impl, sc_va, err);
    };
    const int32_t qdim = arch_.n_heads * arch_.head_dim;
    const DevMatrix* mtp_qkv_mats[6] = {&db.attn_q, &db.attn_k, &db.attn_v, nullptr, nullptr, nullptr};
    const uint64_t mtp_qkv_ys[6] = {sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off), 0ull, 0ull, 0ull};
    auto emit_mtp_qkv1 = [&](const DevMatrix& mat, uint64_t y_va, bool bar) -> bool {
      return emit_lin1(mat, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), y_va, 0, bar);
    };
    if (!emit_mixed_multi_proj_aql(
            emit_impl, emit_mtp_qkv1, mtp_qkv_mats, mtp_qkv_ys, 3,
            sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), 1, err)) {
      return false;
    }
    if (use_mtp_shortcut_overlap) {
      // Stage 1 overlap: router + latent_down run concurrently with MQA Q/K/V!
      if (!emit_lin1(db.ffn_gate_inp, sc_va(sc_.norm2_f32_off), sc_va(sc_.x2_qs_off), sc_va(sc_.x2_qd_off),
                     sc_va(sc_.router_logits_off), 0, false) ||
          !emit_lin1(db.ffn_latent_down, sc_va(sc_.norm2_f32_off), sc_va(sc_.x2_qs_off), sc_va(sc_.x2_qd_off),
                     sc_va(sc_.lat_in_off), 0, false)) {
        return false;
      }
    }
    if (!emit_lora_one(solospec::LoraTargetProj::Q, sc_va(sc_.norm1_f32_off), sc_va(sc_.q_off), 0) ||
        !emit_lora_one(solospec::LoraTargetProj::K, sc_va(sc_.norm1_f32_off), sc_va(sc_.k_off), 1) ||
        !emit_lora_one(solospec::LoraTargetProj::V, sc_va(sc_.norm1_f32_off), sc_va(sc_.v_off), 2)) {
      return false;
    }
    const bool tq4_mtp = layer_kv_is_tq4(db.dsa_idx);
    const auto* mtp_kw_ki = tq4_mtp ? k_.mqa_kv_write_tq4 : k_.mqa_kv_write;
    if (!emit(mtp_kw_ki, 1, 1, 1, tq4_mtp ? 128u : 256u, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.k_off), err) && kp.push_ptr(sc_va(sc_.v_off), err) &&
                 kp.push_ptr(k_cache_va, err) && kp.push_ptr(v_cache_va, err) &&
                 kp.push<int32_t>(m_pos, err) && kp.push<int32_t>(1, err) &&
                 kp.push_ptr(stop_flag_va, err);
        })) {
      return false;
    }
    if (patches) record_patch(patches->pos0_patch_offs, mtp_kw_ki, 4);
    if (use_mtp_shortcut_overlap) {
      // Stage 2 overlap: router_topk runs concurrently with mqa_kv_write (+ q_fwht256)!
      if (!emit_nb(k_.router_topk, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
            return kp.push_ptr(sc_va(sc_.router_logits_off), err) && kp.push_ptr(db.ffn_exp_probs_b, err) &&
                   kp.push_ptr(sc_va(sc_.topk_ids_off), err) && kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                   kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                   kp.push<int32_t>(arch_.top_k, err) && kp.push<float>(arch_.routed_scale, err) &&
                   kp.push<int32_t>(arch_.router_bias_in_score_space ? 1 : 0, err);
          })) {
        return false;
      }
    }
    uint64_t mtp_q_va = sc_va(sc_.q_off);
    if (tq4_mtp) {
      if (!emit_nb(k_.q_fwht256, static_cast<uint32_t>(arch_.n_heads), 1, 1, 64, 1, 1,
                   [&](catalyst::KernargPacker& kp) {
                     return kp.push_ptr(sc_va(sc_.q_off), err) &&
                            kp.push_ptr(sc_va(sc_.q_rot_off), err) &&
                            kp.push<int32_t>(1, err) &&
                            kp.push<int32_t>(arch_.n_heads, err) &&
                            kp.push<int32_t>(0, err);
                   })) {
        return false;
      }
      mtp_q_va = sc_va(sc_.q_rot_off);
    }
    if (mtp_flash != 0) {
      const int32_t n_splits = 16;
      const auto* fs_ki = tq4_mtp ? k_.mqa_flash_split_tq4 : k_.mqa_flash_split;
      if (!emit(fs_ki, static_cast<uint32_t>(n_splits), 1, 1, 128, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(mtp_q_va, err) && kp.push_ptr(k_win_va, err) &&
                         kp.push_ptr(v_win_va, err) && kp.push_ptr(0ull, err) &&
                         kp.push_ptr(sc_va(sc_.flash_part_m_off), err) &&
                         kp.push_ptr(sc_va(sc_.flash_part_l_off), err) &&
                         kp.push_ptr(sc_va(sc_.flash_part_o_off), err) &&
                         kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                         kp.push<int32_t>(rel_mpos, err) && kp.push<int32_t>(arch_.dsa_topk, err) &&
                         kp.push<int32_t>(n_splits, err) && kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err);
                })) {
        return false;
      }
      if (patches) {
        record_patch(patches->k_win_va_patch_offs, fs_ki, 1);
        record_patch(patches->v_win_va_patch_offs, fs_ki, 2);
        record_patch(patches->rel_mpos_patch_offs, fs_ki, 9);
      }
    } else if (tq4_mtp) {
      if (!emit(k_.mqa_attn_tq4, static_cast<uint32_t>(arch_.n_heads), 1, 1, 64, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(mtp_q_va, err) && kp.push_ptr(k_win_va, err) &&
                         kp.push_ptr(v_win_va, err) && kp.push_ptr(0ull, err) &&
                         kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                         kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                         kp.push<int32_t>(rel_mpos, err) && kp.push<int32_t>(arch_.dsa_topk, err) &&
                         kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err);
                })) {
        return false;
      }
      if (patches) {
        record_patch(patches->k_win_va_patch_offs, k_.mqa_attn_tq4, 1);
        record_patch(patches->v_win_va_patch_offs, k_.mqa_attn_tq4, 2);
        record_patch(patches->rel_mpos_patch_offs, k_.mqa_attn_tq4, 7);
      }
    } else if (arch_.head_dim == 256 && arch_.n_heads <= 16) {
      if (!emit(k_.mqa_wmma, 1, 1, 1, 128, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(sc_va(sc_.q_off), err) && kp.push_ptr(k_win_va, err) &&
                         kp.push_ptr(v_win_va, err) && kp.push_ptr(0ull, err) &&
                         kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                         kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                         kp.push<int32_t>(rel_mpos, err) && kp.push<int32_t>(arch_.dsa_topk, err) &&
                         kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err);
                })) {
        return false;
      }
      if (patches) {
        record_patch(patches->k_win_va_patch_offs, k_.mqa_wmma, 1);
        record_patch(patches->v_win_va_patch_offs, k_.mqa_wmma, 2);
        record_patch(patches->rel_mpos_patch_offs, k_.mqa_wmma, 7);
      }
    } else {
      if (!emit(k_.mqa_attn, static_cast<uint32_t>(arch_.n_heads), 1, 1, 256, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(sc_va(sc_.q_off), err) && kp.push_ptr(k_win_va, err) &&
                         kp.push_ptr(v_win_va, err) && kp.push_ptr(0ull, err) &&
                         kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                         kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                         kp.push<int32_t>(rel_mpos, err) && kp.push<int32_t>(arch_.dsa_topk, err) &&
                         kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err);
                })) {
        return false;
      }
      if (patches) {
        record_patch(patches->k_win_va_patch_offs, k_.mqa_attn, 1);
        record_patch(patches->v_win_va_patch_offs, k_.mqa_attn, 2);
        record_patch(patches->rel_mpos_patch_offs, k_.mqa_attn, 7);
      }
    }
    if (use_mtp_shortcut_overlap) {
      // Stage 3 overlap: fitq2_prep_act(W1) or moe_w1 runs concurrently with MQA attention!
      if (is_fitq2) {
        if (!emit_nb(k_.fitq2_prep_act, static_cast<uint32_t>(arch_.top_k), 1, 1, 256, 1, 1,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(db.ffn_up_exps.fm2e_va, err) &&
                              kp.push_ptr(sc_va(sc_.lat_in_off), err) &&
                              kp.push_ptr(0ull, err) &&
                              kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                              kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                              kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                              kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.top_k, err) &&
                              kp.push<int32_t>(L, err) && kp.push<int32_t>(1, err);
                     })) {
          return false;
        }
      } else {
        if (!emit_nb(k_.moe_w1, static_cast<uint32_t>((H_exp + 31) / 32), static_cast<uint32_t>(arch_.top_k), 1, 128, 1, 1,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(db.ffn_up_exps.qs_va, err) && kp.push_ptr(db.ffn_up_exps.sc_va, err) &&
                              kp.push<uint64_t>(db.ffn_up_exps.qs_exp_stride, err) &&
                              kp.push<uint64_t>(db.ffn_up_exps.sc_exp_stride, err) &&
                              kp.push<int32_t>(db.ffn_up_exps.sc_row_stride, err) &&
                              kp.push_ptr(sc_va(sc_.lat_in_off), err) && kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                              kp.push_ptr(sc_va(sc_.moe_act_off), err) && kp.push<int32_t>(1, err) &&
                              kp.push<int32_t>(arch_.top_k, err) && kp.push<int32_t>(H_exp, err) &&
                              kp.push<int32_t>(L, err) && kp.push<float>(arch_.clamp_scale, err);
                     })) {
          return false;
        }
      }
    }
    if (mtp_flash != 0) {
      if (!emit(k_.mqa_flash_combine, static_cast<uint32_t>(arch_.n_heads), 1, 1, 64, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(sc_va(sc_.flash_part_m_off), err) &&
                         kp.push_ptr(sc_va(sc_.flash_part_l_off), err) &&
                         kp.push_ptr(sc_va(sc_.flash_part_o_off), err) &&
                         kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                         kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                         kp.push<int32_t>(16, err) && kp.push<int32_t>(tq4_mtp ? 1 : 0, err);
                })) {
        return false;
      }
    }
    if (!emit_quant(sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), qdim) ||
        !emit_lin1(db.attn_out, sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.upd1_off), 0)) {
      return false;
    }
    if (use_mtp_shortcut_overlap) {
      // Stage 4 overlap: fitq2_moe_w1 (or MXFP4 moe_w2) runs concurrently with attn_out!
      if (is_fitq2) {
        if (!emit_nb(k_.fitq2_moe_w1, static_cast<uint32_t>((H_exp + 31) / 32), static_cast<uint32_t>(arch_.top_k), 1, 192, 1, 1,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(db.ffn_up_exps.fm2e_va, err) &&
                              kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                              kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                              kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                              kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                              kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.top_k, err) &&
                              kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(L, err) &&
                              kp.push<float>(arch_.clamp_scale, err);
                     })) {
          return false;
        }
      } else {
        if (!emit_nb(k_.moe_w2, static_cast<uint32_t>((L + 7) / 8), static_cast<uint32_t>(arch_.top_k), 1, 128, 1, 1,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(db.ffn_down_exps.qs_va, err) && kp.push_ptr(db.ffn_down_exps.sc_va, err) &&
                              kp.push<uint64_t>(db.ffn_down_exps.qs_exp_stride, err) &&
                              kp.push<uint64_t>(db.ffn_down_exps.sc_exp_stride, err) &&
                              kp.push<int32_t>(db.ffn_down_exps.sc_row_stride, err) &&
                              kp.push_ptr(sc_va(sc_.moe_act_off), err) && kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                              kp.push_ptr(sc_va(sc_.topk_w_off), err) && kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                              kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.top_k, err) &&
                              kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err);
                     })) {
          return false;
        }
      }
    }
    if (!emit_lora_one(solospec::LoraTargetProj::O, sc_va(sc_.attn_out_off), sc_va(sc_.upd1_off), 0) ||
        // Residual add + post-attn RMSNorm -> norm1 (waits for attn_out + Stage 4!)
        !emit(k_.rms_norm, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.mtp_res_off), err) && kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                 kp.push_ptr(sc_va(sc_.mtp_res_off), err) && kp.push_ptr(db.ffn_norm, err) &&
                 kp.push_ptr(sc_va(sc_.norm1_f32_off), err) && kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                 kp.push_ptr(sc_va(sc_.x_qd_off), err) && kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                 kp.push<int32_t>(1, err) && kp.push<int32_t>(D, err) && kp.push<float>(arch_.norm_eps, err);
        })) {
      return false;
    }

    // 4. Shared + Routed Latent MoE (Stage 5 co-schedule when shortcut_moe, else standard overlap)
    if (use_mtp_shortcut_overlap) {
      if (is_fitq2) {
        if (!emit_lin1(db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                       sc_va(sc_.ffn_h_off), 0, true) ||
            !emit_nb(k_.fitq2_prep_act, static_cast<uint32_t>(arch_.top_k), 1, 1, 256, 1, 1,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(db.ffn_down_exps.fm2e_va, err) &&
                              kp.push_ptr(0ull, err) &&
                              kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                              kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                              kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                              kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                              kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.top_k, err) &&
                              kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(0, err);
                     }) ||
            !emit_lora_one(solospec::LoraTargetProj::FfnUp, sc_va(sc_.norm1_f32_off), sc_va(sc_.ffn_h_off), 0) ||
            !emit(k_.clamped_relu2, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
              return kp.push_ptr(sc_va(sc_.ffn_h_off), err) && kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                     kp.push_ptr(sc_va(sc_.x_qs_off), err) && kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                     kp.push_ptr(sc_va(sc_.x_bf16_off), err) && kp.push<int32_t>(1, err) &&
                     kp.push<int32_t>(H_sh, err) && kp.push<float>(arch_.clamp_scale, err);
            }) ||
            !emit_lin1(db.ffn_down_shexp, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                       sc_va(sc_.upd1_off), 0, true) ||
            !emit_nb(k_.fitq2_moe_w2, static_cast<uint32_t>((L + 31) / 32), static_cast<uint32_t>(arch_.top_k), 1, 256, 1, 1,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(db.ffn_down_exps.fm2e_va, err) &&
                              kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                              kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                              kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                              kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                              kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                              kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.top_k, err) &&
                              kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err);
                     }) ||
            !emit_lora_one(solospec::LoraTargetProj::FfnDown, sc_va(sc_.ffn_h_off), sc_va(sc_.upd1_off), 0) ||
            !emit(k_.moe_reduce_rmsnorm, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
              return kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) && kp.push_ptr(db.ffn_routed_norm, err) &&
                     kp.push_ptr(sc_va(sc_.lat_out_off), err) && kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                     kp.push_ptr(sc_va(sc_.x_qd_off), err) && kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                     kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.top_k, err) &&
                     kp.push<int32_t>(L, err) && kp.push<float>(arch_.norm_eps, err);
            }) ||
            !emit_lin1(db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                       sc_va(sc_.upd2_off), 0)) {
          return false;
        }
      } else {
        if (!emit_lin1(db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                       sc_va(sc_.ffn_h_off), 0, true) ||
            !emit_lora_one(solospec::LoraTargetProj::FfnUp, sc_va(sc_.norm1_f32_off), sc_va(sc_.ffn_h_off), 0) ||
            !emit(k_.clamped_relu2, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
              return kp.push_ptr(sc_va(sc_.ffn_h_off), err) && kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                     kp.push_ptr(sc_va(sc_.x_qs_off), err) && kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                     kp.push_ptr(sc_va(sc_.x_bf16_off), err) && kp.push<int32_t>(1, err) &&
                     kp.push<int32_t>(H_sh, err) && kp.push<float>(arch_.clamp_scale, err);
            }) ||
            !emit_nb(k_.moe_reduce_rmsnorm, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
              return kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) && kp.push_ptr(db.ffn_routed_norm, err) &&
                     kp.push_ptr(sc_va(sc_.lat_out_off), err) && kp.push_ptr(sc_va(sc_.x2_qs_off), err) &&
                     kp.push_ptr(sc_va(sc_.x2_qd_off), err) && kp.push_ptr(sc_va(sc_.x2_bf16_off), err) &&
                     kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.top_k, err) &&
                     kp.push<int32_t>(L, err) && kp.push<float>(arch_.norm_eps, err);
            }) ||
            !emit_lin1(db.ffn_down_shexp, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                       sc_va(sc_.upd1_off), 0, true) ||
            !emit_lin1(db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x2_qs_off), sc_va(sc_.x2_qd_off),
                       sc_va(sc_.upd2_off), 0, false) ||
            !emit_lora_one(solospec::LoraTargetProj::FfnDown, sc_va(sc_.ffn_h_off), sc_va(sc_.upd1_off), 0)) {
          return false;
        }
      }
    } else {
      const uint64_t r_f32 = sc_va(sc_.norm1_f32_off);
      const uint64_t r_qs = sc_va(sc_.x_qs_off);
      const uint64_t r_qd = sc_va(sc_.x_qd_off);
      if (!emit_lin1(db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.ffn_h_off), 0, true) ||
          !emit_lin1(db.ffn_gate_inp, r_f32, r_qs, r_qd, sc_va(sc_.router_logits_off), 0, false) ||
          !emit_lin1(db.ffn_latent_down, r_f32, r_qs, r_qd, sc_va(sc_.lat_in_off), 0, false) ||
          !emit_lora_one(solospec::LoraTargetProj::FfnUp, sc_va(sc_.norm1_f32_off), sc_va(sc_.ffn_h_off), 0) ||
          !emit(k_.clamped_relu2, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
            return kp.push_ptr(sc_va(sc_.ffn_h_off), err) && kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                   kp.push_ptr(sc_va(sc_.x_qs_off), err) && kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                   kp.push_ptr(sc_va(sc_.x_bf16_off), err) && kp.push<int32_t>(1, err) &&
                   kp.push<int32_t>(H_sh, err) && kp.push<float>(arch_.clamp_scale, err);
          }) ||
          !emit_nb(k_.router_topk, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
            return kp.push_ptr(sc_va(sc_.router_logits_off), err) && kp.push_ptr(db.ffn_exp_probs_b, err) &&
                   kp.push_ptr(sc_va(sc_.topk_ids_off), err) && kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                   kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                   kp.push<int32_t>(arch_.top_k, err) && kp.push<float>(arch_.routed_scale, err) &&
                   kp.push<int32_t>(arch_.router_bias_in_score_space ? 1 : 0, err);
          }) ||
          !emit_lin1(db.ffn_down_shexp, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.upd1_off), 0, true) ||
          !emit_lora_one(solospec::LoraTargetProj::FfnDown, sc_va(sc_.ffn_h_off), sc_va(sc_.upd1_off), 0)) {
        return false;
      }
      if (is_fitq2) {
        if (!emit_nb(k_.fitq2_prep_act, static_cast<uint32_t>(arch_.top_k), 1, 1, 256, 1, 1,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(db.ffn_up_exps.fm2e_va, err) &&
                              kp.push_ptr(sc_va(sc_.lat_in_off), err) &&
                              kp.push_ptr(0ull, err) &&
                              kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                              kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                              kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                              kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.top_k, err) &&
                              kp.push<int32_t>(L, err) && kp.push<int32_t>(1, err);
                     }) ||
            !emit(k_.fitq2_moe_w1, static_cast<uint32_t>((H_exp + 31) / 32), static_cast<uint32_t>(arch_.top_k), 1, 192, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(db.ffn_up_exps.fm2e_va, err) &&
                           kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                           kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                           kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                           kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                           kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.top_k, err) &&
                           kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(L, err) &&
                           kp.push<float>(arch_.clamp_scale, err);
                  }) ||
            !emit(k_.fitq2_prep_act, static_cast<uint32_t>(arch_.top_k), 1, 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(db.ffn_down_exps.fm2e_va, err) &&
                           kp.push_ptr(0ull, err) &&
                           kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                           kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                           kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                           kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                           kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.top_k, err) &&
                           kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(0, err);
                  }) ||
            !emit(k_.fitq2_moe_w2, static_cast<uint32_t>((L + 31) / 32), static_cast<uint32_t>(arch_.top_k), 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(db.ffn_down_exps.fm2e_va, err) &&
                           kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                           kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                           kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                           kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                           kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                           kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.top_k, err) &&
                           kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err);
                  })) {
          return false;
        }
      } else if (!emit_nb(k_.moe_w1, static_cast<uint32_t>((H_exp + 31) / 32), static_cast<uint32_t>(arch_.top_k), 1, 128, 1, 1,
                          [&](catalyst::KernargPacker& kp) {
                            return kp.push_ptr(db.ffn_up_exps.qs_va, err) && kp.push_ptr(db.ffn_up_exps.sc_va, err) &&
                                   kp.push<uint64_t>(db.ffn_up_exps.qs_exp_stride, err) &&
                                   kp.push<uint64_t>(db.ffn_up_exps.sc_exp_stride, err) &&
                                   kp.push<int32_t>(db.ffn_up_exps.sc_row_stride, err) &&
                                   kp.push_ptr(sc_va(sc_.lat_in_off), err) && kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                   kp.push_ptr(sc_va(sc_.moe_act_off), err) && kp.push<int32_t>(1, err) &&
                                   kp.push<int32_t>(arch_.top_k, err) && kp.push<int32_t>(H_exp, err) &&
                                   kp.push<int32_t>(L, err) && kp.push<float>(arch_.clamp_scale, err);
                          }) ||
                 !emit(k_.moe_w2, static_cast<uint32_t>((L + 7) / 8), static_cast<uint32_t>(arch_.top_k), 1, 128, 1, 1,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(db.ffn_down_exps.qs_va, err) && kp.push_ptr(db.ffn_down_exps.sc_va, err) &&
                                kp.push<uint64_t>(db.ffn_down_exps.qs_exp_stride, err) &&
                                kp.push<uint64_t>(db.ffn_down_exps.sc_exp_stride, err) &&
                                kp.push<int32_t>(db.ffn_down_exps.sc_row_stride, err) &&
                                kp.push_ptr(sc_va(sc_.moe_act_off), err) && kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_w_off), err) && kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                                kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.top_k, err) &&
                                kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err);
                       })) {
        return false;
      }
      if (!emit(k_.moe_reduce_rmsnorm, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
            return kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) && kp.push_ptr(db.ffn_routed_norm, err) &&
                   kp.push_ptr(sc_va(sc_.lat_out_off), err) && kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                   kp.push_ptr(sc_va(sc_.x_qd_off), err) && kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                   kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.top_k, err) &&
                   kp.push<int32_t>(L, err) && kp.push<float>(arch_.norm_eps, err);
          }) ||
          !emit_lin1(db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.upd2_off), 0)) {
        return false;
      }
    }

    // 5. Final MTP RMSNorm(mtp_res + ffn_out) -> mtp_last_h_off + shared LM head + minp_extract/argmax
    if (!emit(k_.add_f32, static_cast<uint32_t>((D + 255) / 256), 1, 1, 256, 1, 1,
              [&](catalyst::KernargPacker& kp) {
                return kp.push_ptr(sc_va(sc_.upd1_off), err) && kp.push_ptr(sc_va(sc_.upd2_off), err) &&
                       kp.push_ptr(sc_va(sc_.upd1_off), err) && kp.push<int32_t>(D, err);
              }) ||
        !emit(k_.rms_norm, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.mtp_res_off), err) && kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                 kp.push_ptr(sc_va(sc_.mtp_res_off), err) && kp.push_ptr(db.nextn_shared_head_norm, err) &&
                 kp.push_ptr(sc_va(sc_.mtp_last_h_off), err) && kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                 kp.push_ptr(sc_va(sc_.x_qd_off), err) && kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                 kp.push<int32_t>(1, err) && kp.push<int32_t>(D, err) && kp.push<float>(arch_.norm_eps, err);
        })) {
      return false;
    }

    if (compute_logits) {
      if (!emit_lin1(head_w, sc_va(sc_.mtp_last_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), logits_buf_.va, 0)) {
        return false;
      }
      if (use_minp_extract && k_.logits_minp_extract) {
        if (!emit(k_.logits_minp_extract, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
              return kp.push_ptr(logits_buf_.va, err) &&
                     kp.push_ptr(sc_va(sc_.minp_deltas_off), err) &&
                     kp.push_ptr(sc_va(sc_.minp_cnt_off), err) &&
                     kp.push_ptr(sc_va(sc_.minp_ovf_off), err) &&
                     kp.push_ptr(sc_va(sc_.argmax_off), err) &&
                     kp.push_ptr(sc_va(sc_.minp_max_off), err) &&
                     kp.push_ptr(sc_va(sc_.minp_ids_off), err) &&
                     kp.push_ptr(sc_va(sc_.minp_logits_off), err) &&
                     kp.push<int32_t>(1, err) &&
                     kp.push<int32_t>(head_v, err) &&
                     kp.push<int32_t>(kMinpMaxCands, err);
            })) {
          return false;
        }
      } else if (!emit(k_.argmax_f32, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
                   return kp.push_ptr(logits_buf_.va, err) && kp.push_ptr(sc_va(sc_.argmax_off), err) &&
                          kp.push<int32_t>(1, err) && kp.push<int32_t>(head_v, err);
                 })) {
        return false;
      }
    }
    return true;
  }

  bool forward_mtp_one_impl(
      int32_t tok_id, int32_t m_pos, bool from_trunk_h, const float* ext_h,
      bool compute_logits, int32_t& out_tok, std::string& err,
      std::vector<float>* out_logits = nullptr,
      const float* minp_delta = nullptr,
      MinpRowData* out_minp_row = nullptr) {
    auto& sl = slots_[static_cast<size_t>(active_slot_)];
    if (!ensure_slot_gdp_backed(sl, err)) return false;
    if (!ensure_dsa_kv_backed(sl, m_pos + 1, err)) return false;
    sl.mtp_rows.wrote(m_pos);
    const int32_t D = arch_.dim;

    const DevMatrix& head_w = (dev_output_w_q8_.kind == MatKind::Q8Soa ||
                               dev_output_w_q8_.kind == MatKind::Q4Soa)
                                  ? dev_output_w_q8_
                                  : dev_output_w_;
    const bool use_d2t = (&head_w == &dev_output_w_q8_ && mtp_draft_vocab_active());
    const int32_t head_v = use_d2t ? head_w.rows : arch_.vocab_size;

    const int32_t win_start = sl.mtp_rows.first(m_pos, mtp_window());
    const int32_t rel_mpos = m_pos - win_start;
    const int32_t mtp_slot = from_trunk_h ? 1 : 0;
    const int32_t mtp_flash = (rel_mpos + 1 >= 256 && arch_.head_dim == 256 && arch_.n_heads <= 16) ? 1 : 0;
    const bool can_bake_mtp = (ext_h == nullptr && compute_logits);
    const bool use_minp_extract = (compute_logits && (out_minp_row != nullptr || can_bake_mtp) && k_.logits_minp_extract != nullptr);

    *reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.tok_off) = tok_id;
    if (ext_h) {
      std::memcpy(scratch_buf_.cpu_bytes() + sc_.mtp_last_h_off, ext_h, static_cast<size_t>(D) * sizeof(float));
    } else if (from_trunk_h) {
      std::memcpy(scratch_buf_.cpu_bytes() + sc_.trunk_last_h_off, sl.trunk_last_h.data(), static_cast<size_t>(D) * sizeof(float));
    } else {
      std::memcpy(scratch_buf_.cpu_bytes() + sc_.mtp_last_h_off, sl.mtp_last_h.data(), static_cast<size_t>(D) * sizeof(float));
    }
    if (use_minp_extract) {
      *reinterpret_cast<float*>(scratch_buf_.cpu_bytes() + sc_.minp_deltas_off) =
          (minp_delta != nullptr) ? *minp_delta : 1.0f;
    }
    std::atomic_thread_fence(std::memory_order_release);

    auto finalize_readback = [&]() {
      std::atomic_thread_fence(std::memory_order_acquire);
      std::memcpy(sl.mtp_last_h.data(), scratch_buf_.cpu_bytes() + sc_.mtp_last_h_off, static_cast<size_t>(D) * sizeof(float));
      out_tok = compute_logits
                    ? *reinterpret_cast<const int32_t*>(scratch_buf_.cpu_bytes() + sc_.argmax_off)
                    : 0;
      if (compute_logits && use_d2t) out_tok = remap_mtp_draft_token(out_tok);
      if (compute_logits && out_minp_row != nullptr) {
        std::vector<MinpRowData> one_row;
        populate_minp_rows(1, one_row, head_v, use_d2t);
        *out_minp_row = one_row[0];
      }
      if (compute_logits && out_logits) {
        out_logits->resize(static_cast<size_t>(head_v));
        std::memcpy(out_logits->data(), logits_buf_.cpu_ptr,
                    static_cast<size_t>(head_v) * sizeof(float));
      }
    };

    if (can_bake_mtp && sl.baked_mtp_plans[mtp_slot][mtp_flash].valid) {
      auto& bp = sl.baked_mtp_plans[mtp_slot][mtp_flash];
      patch_mtp_step_kernargs(sl, bp.ka_buf.cpu_bytes(), bp.patches, m_pos);
      std::atomic_thread_fence(std::memory_order_release);
      if (!kfd_->submit_raw_burst(bp.pkts, /*wait_completion=*/true, err)) return false;
      finalize_readback();
      return true;
    }

    const bool rec_mtp = can_bake_mtp && !sl.baked_mtp_plans[mtp_slot][mtp_flash].valid;
    if (rec_mtp) {
      if (!sl.baked_mtp_plans[mtp_slot][mtp_flash].ka_buf.cpu_ptr) {
        if (!kfd_->alloc_coherent_uma(65536u, 4096u, sl.baked_mtp_plans[mtp_slot][mtp_flash].ka_buf, err)) {
          return false;
        }
      }
      sl.baked_mtp_plans[mtp_slot][mtp_flash].pkts.clear();
      sl.baked_mtp_plans[mtp_slot][mtp_flash].patches.clear();
    }

    uint8_t* ka_host = rec_mtp ? sl.baked_mtp_plans[mtp_slot][mtp_flash].ka_buf.cpu_bytes() : kernarg_buf_.cpu_bytes();
    const uint64_t ka_va = rec_mtp ? sl.baked_mtp_plans[mtp_slot][mtp_flash].ka_buf.va : kernarg_buf_.va;
    const size_t ka_cap = rec_mtp ? sl.baked_mtp_plans[mtp_slot][mtp_flash].ka_buf.size : kernarg_buf_.size;
    size_t ka_off = 0;
    std::vector<catalyst::AqlKernelDispatchPacket> pkts;
    pkts.reserve(64);
    if (!emit_mtp_single_step_packets(
            sl, m_pos, from_trunk_h, compute_logits, use_minp_extract, head_w, head_v,
            ka_host, ka_va, ka_cap, ka_off, pkts,
            rec_mtp ? &sl.baked_mtp_plans[mtp_slot][mtp_flash].patches : nullptr, err)) {
      return false;
    }
    if (rec_mtp) {
      sl.baked_mtp_plans[mtp_slot][mtp_flash].pkts = pkts;
      sl.baked_mtp_plans[mtp_slot][mtp_flash].valid = true;
    }
    if (!kfd_->submit_raw_burst(pkts, /*wait_completion=*/true, err)) return false;
    finalize_readback();
    return true;
  }

  // 1-burst on-GPU D-step blk.40 greedy draft chain (zero host syncs between draft steps + on-GPU d2t remap + on-GPU conf_stop!).
  bool forward_mtp_chain_aql(
      int32_t start_tok,
      int32_t m_pos0,
      int32_t D_draft,
      std::vector<int32_t>& out_draft_toks,
      std::string& err,
      float conf_stop = 0.0f,
      int32_t min_drafts = 1) {
    if (D_draft <= 0 || D_draft >= kMaxVerifyW) {
      err = "forward_mtp_chain_aql invalid D_draft";
      return false;
    }
    auto& sl = slots_[static_cast<size_t>(active_slot_)];
    if (!ensure_slot_gdp_backed(sl, err)) return false;
    if (!ensure_dsa_kv_backed(sl, m_pos0 + D_draft, err)) return false;
    for (int32_t d = 0; d < D_draft; ++d) sl.mtp_rows.wrote(m_pos0 + d);
    const int32_t D = arch_.dim;

    const DevMatrix& head_w = (dev_output_w_q8_.kind == MatKind::Q8Soa ||
                               dev_output_w_q8_.kind == MatKind::Q4Soa)
                                  ? dev_output_w_q8_
                                  : dev_output_w_;
    const bool use_d2t = (&head_w == &dev_output_w_q8_ && mtp_draft_vocab_active());
    const int32_t head_v = use_d2t ? head_w.rows : arch_.vocab_size;
    const uint64_t d2t_va = use_d2t ? dev_mtp_d2t_va_ : 0ull;
    const int32_t d2t_sz = use_d2t ? static_cast<int32_t>(mtp_draft_vocab_.size()) : 0;
    const bool use_minp_extract = (k_.logits_minp_extract != nullptr);

    bool can_bake_chain = (min_drafts == 1);
    int32_t chain_flash = -1;
    for (int32_t d = 0; d < D_draft; ++d) {
      const int32_t mp = m_pos0 + d;
      const int32_t ws = sl.mtp_rows.first(mp, mtp_window());
      const int32_t rmp = mp - ws;
      const int32_t mf = (rmp + 1 >= 256 && arch_.head_dim == 256 && arch_.n_heads <= 16) ? 1 : 0;
      if (chain_flash < 0) chain_flash = mf;
      else if (chain_flash != mf) can_bake_chain = false;
    }

    *reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.tok_off) = start_tok;
    std::memcpy(scratch_buf_.cpu_bytes() + sc_.trunk_last_h_off, sl.trunk_last_h.data(), static_cast<size_t>(D) * sizeof(float));
    *reinterpret_cast<float*>(scratch_buf_.cpu_bytes() + sc_.mtp_conf_stop_off) = conf_stop;
    *reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.mtp_stop_flag_off) = 0;
    *reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.mtp_valid_count_off) = 0;
    if (use_minp_extract) {
      *reinterpret_cast<float*>(scratch_buf_.cpu_bytes() + sc_.minp_deltas_off) = 1.0f;
    }
    std::atomic_thread_fence(std::memory_order_release);

    auto finalize_chain = [&]() {
      std::atomic_thread_fence(std::memory_order_acquire);
      const int32_t raw_valid =
          *reinterpret_cast<const int32_t*>(scratch_buf_.cpu_bytes() + sc_.mtp_valid_count_off);
      const int32_t n_valid = std::clamp<int32_t>(raw_valid, 0, D_draft);
      if (n_valid > 0) {
        std::memcpy(sl.mtp_last_h.data(), scratch_buf_.cpu_bytes() + sc_.mtp_saved_h_off,
                    static_cast<size_t>(D) * sizeof(float));
      }
      out_draft_toks.resize(static_cast<size_t>(n_valid));
      if (n_valid > 0) {
        std::memcpy(out_draft_toks.data(), scratch_buf_.cpu_bytes() + sc_.mtp_chain_toks_off,
                    static_cast<size_t>(n_valid) * sizeof(int32_t));
      }
    };

    if (can_bake_chain && sl.baked_mtp_chain_plans[D_draft][chain_flash].valid) {
      auto& bp = sl.baked_mtp_chain_plans[D_draft][chain_flash];
      uint8_t* bk = bp.ka_buf.cpu_bytes();
      for (int32_t d = 0; d < D_draft; ++d) {
        patch_mtp_step_kernargs(sl, bk, bp.step_patches[static_cast<size_t>(d)], m_pos0 + d);
      }
      std::atomic_thread_fence(std::memory_order_release);
      if (!kfd_->submit_raw_burst(bp.pkts, /*wait_completion=*/true, err)) return false;
      finalize_chain();
      return true;
    }

    const bool rec_chain = can_bake_chain && !sl.baked_mtp_chain_plans[D_draft][chain_flash].valid;
    if (rec_chain) {
      auto& bp = sl.baked_mtp_chain_plans[D_draft][chain_flash];
      if (!bp.ka_buf.cpu_ptr) {
        if (!kfd_->alloc_coherent_uma(262144u, 4096u, bp.ka_buf, err)) return false;
      }
      bp.pkts.clear();
      bp.step_patches.assign(static_cast<size_t>(D_draft), BakedMtpStepPatches{});
    }

    uint8_t* ka_host = rec_chain ? sl.baked_mtp_chain_plans[D_draft][chain_flash].ka_buf.cpu_bytes() : kernarg_buf_.cpu_bytes();
    const uint64_t ka_va = rec_chain ? sl.baked_mtp_chain_plans[D_draft][chain_flash].ka_buf.va : kernarg_buf_.va;
    const size_t ka_cap = rec_chain ? sl.baked_mtp_chain_plans[D_draft][chain_flash].ka_buf.size : kernarg_buf_.size;
    size_t ka_off = 0;
    const auto hctx = kfd_->hidden_kernarg_context();
    auto sc_va = [&](size_t off) -> uint64_t { return scratch_buf_.va + off; };
    std::vector<catalyst::AqlKernelDispatchPacket> pkts;
    pkts.reserve(static_cast<size_t>(D_draft) * 64u);

    for (int32_t d = 0; d < D_draft; ++d) {
      BakedMtpStepPatches* sp =
          rec_chain ? &sl.baked_mtp_chain_plans[D_draft][chain_flash].step_patches[static_cast<size_t>(d)] : nullptr;
      if (!emit_mtp_single_step_packets(
              sl, m_pos0 + d, /*from_trunk_h=*/(d == 0), /*compute_logits=*/true,
              use_minp_extract, head_w, head_v, ka_host, ka_va, ka_cap, ka_off, pkts, sp, err,
              /*stop_flag_va=*/sc_va(sc_.mtp_stop_flag_off))) {
        return false;
      }
      const auto* adv_ki = k_.mtp_step_advance;
      ka_off = align_up(ka_off, std::max<size_t>(16u, adv_ki->kernarg_segment_align));
      if (ka_off + adv_ki->kernarg_segment_size > ka_cap) {
        err = "MTP chain AQL kernarg buffer overflow";
        return false;
      }
      catalyst::KernargPacker kp(*adv_ki, std::span<uint8_t>(ka_host + ka_off, adv_ki->kernarg_segment_size));
      if (!kp.push_ptr(sc_va(sc_.argmax_off), err) ||
          !kp.push_ptr(d2t_va, err) ||
          !kp.push_ptr(sc_va(sc_.tok_off), err) ||
          !kp.push_ptr(sc_va(sc_.mtp_chain_toks_off), err) ||
          !kp.push_ptr(logits_buf_.va, err) ||
          !kp.push_ptr(sc_va(sc_.mtp_conf_stop_off), err) ||
          !kp.push_ptr(sc_va(sc_.mtp_stop_flag_off), err) ||
          !kp.push_ptr(sc_va(sc_.mtp_valid_count_off), err) ||
          !kp.push_ptr(sc_va(sc_.mtp_last_h_off), err) ||
          !kp.push_ptr(sc_va(sc_.mtp_saved_h_off), err) ||
          !kp.push<int32_t>(d2t_sz, err) ||
          !kp.push<int32_t>(d, err) ||
          !kp.push<int32_t>(D_draft, err) ||
          !kp.push<int32_t>(head_v, err) ||
          !kp.push<int32_t>(min_drafts, err) ||
          !kp.push<int32_t>(D, err) ||
          !kp.finalize(1, 1, 1, 256, 1, 1, err, hctx)) {
        return false;
      }
      catalyst::AqlKernelDispatchPacket adv_pkt{};
      if (!kfd_->make_dispatch_packet(hsaco_, *adv_ki, ka_va + ka_off, 1, 1, 1, 256, 1, 1, adv_pkt, err)) {
        return false;
      }
      pkts.push_back(adv_pkt);
      ka_off += adv_ki->kernarg_segment_size;
    }

    if (rec_chain) {
      sl.baked_mtp_chain_plans[D_draft][chain_flash].pkts = pkts;
      sl.baked_mtp_chain_plans[D_draft][chain_flash].valid = true;
    }
    if (!kfd_->submit_raw_burst(pkts, /*wait_completion=*/true, err)) return false;
    finalize_chain();
    return true;
  }

  // Batched multi-slot native MTP (blk.40) draft step: zero new kernels, reuses Q8_0 draft head + compacted FITQ2!
  // Token and previous hidden state -> blk.N residual (mtp_res) and attention input (norm1), for B rows.
  template <typename EmitImplFn>
  bool emit_mtp_inputs_aql(EmitImplFn&& emit_impl, const DevBlock& db, int32_t B, uint64_t h_in_va,
                           std::string& err) const {
    const int32_t D = arch_.dim;
    auto sc_va = [&](size_t off) -> uint64_t { return scratch_buf_.va + off; };
    auto emit = [&](const catalyst::AqlKernelInfo* ki, uint32_t gx, uint32_t gy, uint32_t gz,
                    uint16_t bx, uint16_t by, uint16_t bz, auto&& pack_fn) -> bool {
      return emit_impl(ki, gx, gy, gz, bx, by, bz, true, pack_fn);
    };
    auto emit_lin = [&](const DevMatrix& mat, uint64_t xf, uint64_t xq, uint64_t xd, uint64_t xb, uint64_t y) -> bool {
      return emit_linear_aql(emit_impl, mat, xf, xq, xd, xb, y, B, 0, true, err);
    };
    if (!emit(k_.embed_streams, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(dev_token_embd_, err) && kp.push_ptr(sc_va(sc_.tok_off), err) &&
                 kp.push_ptr(sc_va(sc_.upd1_off), err) && kp.push<int32_t>(B, err) &&
                 kp.push<int32_t>(D, err) && kp.push<int32_t>(1, err) && kp.push<int32_t>(embed_fmt_, err);
        }) ||
        !emit(k_.mtp_concat_norm, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.upd1_off), err) && kp.push_ptr(h_in_va, err) &&
                 kp.push_ptr(db.nextn_enorm, err) && kp.push_ptr(db.nextn_hnorm, err) &&
                 kp.push_ptr(sc_va(sc_.mtp_cat_off), err) && kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                 kp.push_ptr(sc_va(sc_.x_qd_off), err) && kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                 kp.push<int32_t>(B, err) && kp.push<int32_t>(D, err) && kp.push<float>(arch_.norm_eps, err);
        }) ||
        !emit_lin(db.nextn_eh_proj, sc_va(sc_.mtp_cat_off), sc_va(sc_.x_qs_off),
                  sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.mtp_res_off)) ||
        !emit(k_.rms_norm, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.mtp_res_off), err) && kp.push_ptr(0ull, err) &&
                 kp.push_ptr(0ull, err) && kp.push_ptr(db.attn_norm, err) &&
                 kp.push_ptr(sc_va(sc_.norm1_f32_off), err) && kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                 kp.push_ptr(sc_va(sc_.x_qd_off), err) && kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                 kp.push<int32_t>(B, err) && kp.push<int32_t>(D, err) && kp.push<float>(arch_.norm_eps, err);
        })) {
      return false;
    }
    return true;
  }

  // Writes the K/V rows of blk.N for many (slot, place) pairs in few bursts: no attention, MoE or head runs.
  bool write_mtp_rows_aql(const MtpRowFeed& feed, std::string& err) {
    const auto& db = dev_blocks_[static_cast<size_t>(arch_.n_blocks)];
    const size_t D = static_cast<size_t>(arch_.dim);
    const bool tq4 = layer_kv_is_tq4(db.dsa_idx);
    const auto* kw_ki = tq4 ? k_.mqa_kv_write_slots_tq4 : k_.mqa_kv_write_slots;
    const size_t total = feed.pos.size();
    const size_t cap = std::min(mtp_feed_rows_cap_, multi_slots_ptr_cap_);
    const auto hctx = kfd_->hidden_kernarg_context();
    auto sc_va = [&](size_t off) -> uint64_t { return scratch_buf_.va + off; };
    auto* tok_dst = reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.tok_off);
    auto* k_ptrs = reinterpret_cast<uint64_t*>(scratch_buf_.cpu_bytes() + sc_.slot_k_ptrs_off);
    auto* v_ptrs = reinterpret_cast<uint64_t*>(scratch_buf_.cpu_bytes() + sc_.slot_v_ptrs_off);
    auto* pos_dst = reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.slot_pos_arr_off);
    for (size_t off = 0; off < total; off += cap) {
      const size_t n = std::min(cap, total - off);
      const int32_t B = static_cast<int32_t>(n);
      for (size_t i = 0; i < n; ++i) {
        auto& ms = slots_[static_cast<size_t>(feed.slot[off + i])];
        if (!ensure_dsa_kv_backed(ms, feed.pos[off + i] + 1, err)) return false;
        tok_dst[i] = feed.tok[off + i];
        pos_dst[i] = feed.pos[off + i];
        layer_kv_va(ms, db.dsa_idx, k_ptrs[i], v_ptrs[i]);
      }
      std::memcpy(scratch_buf_.cpu_bytes() + sc_.trunk_last_h_off, feed.h.data() + off * D, n * D * sizeof(float));
      std::atomic_thread_fence(std::memory_order_release);

      size_t ka_off = 0;
      std::vector<catalyst::AqlKernelDispatchPacket> pkts;
      pkts.reserve(16);
      auto emit_impl = [&](const catalyst::AqlKernelInfo* ki, uint32_t gx, uint32_t gy, uint32_t gz,
                           uint16_t bx, uint16_t by, uint16_t bz, bool barrier, auto&& pack_fn) -> bool {
        ka_off = align_up(ka_off, std::max<size_t>(16u, ki->kernarg_segment_align));
        catalyst::KernargPacker kp(
            *ki, std::span<uint8_t>(kernarg_buf_.cpu_bytes() + ka_off, ki->kernarg_segment_size));
        if (!pack_fn(kp) || !kp.finalize(gx, gy, gz, bx, by, bz, err, hctx)) return false;
        catalyst::AqlKernelDispatchPacket pkt{};
        if (!kfd_->make_dispatch_packet(hsaco_, *ki, kernarg_buf_.va + ka_off, gx, gy, gz, bx, by, bz, pkt, err)) {
          return false;
        }
        if (!barrier) {
          pkt.header = catalyst::make_aql_header(
              catalyst::kAqlPacketTypeKernelDispatch, false,
              catalyst::kAqlFenceScopeAgent, catalyst::kAqlFenceScopeAgent);
        }
        pkts.push_back(pkt);
        ka_off += ki->kernarg_segment_size;
        return true;
      };
      auto emit_kv = [&](const DevMatrix& mat, uint64_t y_va, bool barrier) -> bool {
        return emit_linear_aql(emit_impl, mat, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               sc_va(sc_.x_bf16_off), y_va, B, 0, barrier, err);
      };
      auto emit_lora = [&](solospec::LoraTargetProj proj, uint64_t y_va, int32_t tmp_slot) -> bool {
        return !mtp_lora_loaded_ ||
               emit_lora_site_aql(mtp_lora_layer_.projs[static_cast<size_t>(proj)], sc_va(sc_.norm1_f32_off), y_va,
                                  B, tmp_slot, true, emit_impl, sc_va, err);
      };
      if (!emit_mtp_inputs_aql(emit_impl, db, B, sc_va(sc_.trunk_last_h_off), err) ||
          !emit_kv(db.attn_k, sc_va(sc_.k_off), true) ||
          !emit_kv(db.attn_v, sc_va(sc_.v_off), false) ||
          !emit_lora(solospec::LoraTargetProj::K, sc_va(sc_.k_off), 1) ||
          !emit_lora(solospec::LoraTargetProj::V, sc_va(sc_.v_off), 2) ||
          !emit_impl(kw_ki, static_cast<uint32_t>(B), 1, 1, tq4 ? 128u : 256u, 1, 1, true,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(sc_va(sc_.k_off), err) && kp.push_ptr(sc_va(sc_.v_off), err) &&
                              kp.push_ptr(sc_va(sc_.slot_k_ptrs_off), err) &&
                              kp.push_ptr(sc_va(sc_.slot_v_ptrs_off), err) &&
                              kp.push_ptr(sc_va(sc_.slot_pos_arr_off), err) && kp.push<int32_t>(B, err);
                     }) ||
          !kfd_->submit_raw_burst(pkts, /*wait_completion=*/true, err)) {
        return false;
      }
      std::atomic_thread_fence(std::memory_order_acquire);
    }
    return true;
  }

  bool forward_mtp_slots_aql(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> tokens,
      std::span<const int32_t> m_pos_arr,
      bool from_trunk_h,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_flat_logits,
      const std::span<const float>* minp_deltas,
      std::vector<MinpRowData>* out_minp_rows,
      std::string& err) {
    if (!model_loaded_ || !has_mtp()) {
      err = "NemoChonk MTP not loaded";
      return false;
    }
    const int32_t B = static_cast<int32_t>(slot_ids.size());
    if (B <= 0 || B > max_slots() ||
        static_cast<int32_t>(tokens.size()) != B ||
        static_cast<int32_t>(m_pos_arr.size()) != B) {
      err = "forward_mtp_slots invalid arguments";
      return false;
    }
    if (out_minp_rows) {
      if (!k_.logits_minp_extract || !minp_deltas || static_cast<int32_t>(minp_deltas->size()) != B) {
        err = "forward_mtp_slots_minp unavailable or mismatched deltas";
        return false;
      }
      std::memcpy(scratch_buf_.cpu_bytes() + sc_.minp_deltas_off, minp_deltas->data(),
                  static_cast<size_t>(B) * sizeof(float));
    }
    const auto& db = dev_blocks_[static_cast<size_t>(arch_.n_blocks)];
    const int32_t D = arch_.dim;
    const int32_t L = arch_.moe_latent_dim;
    const int32_t H_exp = arch_.expert_hidden_dim;
    const int32_t H_sh = db.ffn_up_shexp.rows;
    const int32_t qdim = arch_.n_heads * arch_.head_dim;
    const bool tq4 = layer_kv_is_tq4(db.dsa_idx);
    const size_t kv_rb = layer_kv_row_bytes(db.dsa_idx);

    auto* tok_dst = reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.tok_off);
    auto* k_ptrs = reinterpret_cast<uint64_t*>(scratch_buf_.cpu_bytes() + sc_.slot_k_ptrs_off);
    auto* v_ptrs = reinterpret_cast<uint64_t*>(scratch_buf_.cpu_bytes() + sc_.slot_v_ptrs_off);
    auto* rel_pos = reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.slot_pos_arr_off);
    auto* tk_row = reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.slot_topk_row_arr_off);
    auto* h_dst = reinterpret_cast<float*>(scratch_buf_.cpu_bytes() +
                                           (from_trunk_h ? sc_.trunk_last_h_off : sc_.mtp_last_h_off));
    int32_t max_rel_seq = 0;
    for (int32_t i = 0; i < B; ++i) {
      auto& ms = slots_[static_cast<size_t>(slot_ids[static_cast<size_t>(i)])];
      const int32_t mp = m_pos_arr[static_cast<size_t>(i)];
      if (mp < 0 || mp + 1 > opts_.max_ctx) {
        err = "forward_mtp_slots position out of bounds";
        return false;
      }
      if (!ensure_dsa_kv_backed(ms, mp + 1, err)) return false;
      ms.mtp_rows.wrote(mp);
      const int32_t win_start = ms.mtp_rows.first(mp, mtp_window());
      const int32_t rp = mp - win_start;
      tok_dst[i] = tokens[static_cast<size_t>(i)];
      rel_pos[i] = rp;
      tk_row[i] = -1;
      max_rel_seq = std::max(max_rel_seq, rp + 1);
      uint64_t kva = 0, vva = 0;
      layer_kv_va(ms, db.dsa_idx, kva, vva);
      k_ptrs[i] = kva + static_cast<size_t>(win_start) * kv_rb;
      v_ptrs[i] = vva + static_cast<size_t>(win_start) * kv_rb;
      const auto& src_h = from_trunk_h ? ms.trunk_last_h : ms.mtp_last_h;
      std::memcpy(h_dst + static_cast<size_t>(i) * D, src_h.data(), static_cast<size_t>(D) * sizeof(float));
    }
    std::atomic_thread_fence(std::memory_order_release);

    uint8_t* ka_host = kernarg_buf_.cpu_bytes();
    const uint64_t ka_va = kernarg_buf_.va;
    size_t ka_off = 0;
    const auto hctx = kfd_->hidden_kernarg_context();
    auto sc_va = [&](size_t off) -> uint64_t { return scratch_buf_.va + off; };
    std::vector<catalyst::AqlKernelDispatchPacket> pkts;
    pkts.reserve(96);

    auto emit_impl = [&](const catalyst::AqlKernelInfo* ki,
                         uint32_t gx, uint32_t gy, uint32_t gz,
                         uint16_t bx, uint16_t by, uint16_t bz,
                         bool barrier,
                         auto&& pack_fn) -> bool {
      const size_t align = std::max<size_t>(16u, ki->kernarg_segment_align);
      ka_off = align_up(ka_off, align);
      catalyst::KernargPacker kp(*ki, std::span<uint8_t>(ka_host + ka_off, ki->kernarg_segment_size));
      if (!pack_fn(kp) || !kp.finalize(gx, gy, gz, bx, by, bz, err, hctx)) return false;
      catalyst::AqlKernelDispatchPacket pkt{};
      if (!kfd_->make_dispatch_packet(hsaco_, *ki, ka_va + ka_off, gx, gy, gz, bx, by, bz, pkt, err)) {
        return false;
      }
      if (!barrier) {
        pkt.header = catalyst::make_aql_header(
            catalyst::kAqlPacketTypeKernelDispatch, false,
            catalyst::kAqlFenceScopeAgent, catalyst::kAqlFenceScopeAgent);
      }
      pkts.push_back(pkt);
      ka_off += ki->kernarg_segment_size;
      return true;
    };
    auto emit = [&](const catalyst::AqlKernelInfo* ki, uint32_t gx, uint32_t gy, uint32_t gz,
                    uint16_t bx, uint16_t by, uint16_t bz, auto&& pack_fn) -> bool {
      return emit_impl(ki, gx, gy, gz, bx, by, bz, true, pack_fn);
    };
    auto emit_nb = [&](const catalyst::AqlKernelInfo* ki, uint32_t gx, uint32_t gy, uint32_t gz,
                       uint16_t bx, uint16_t by, uint16_t bz, auto&& pack_fn) -> bool {
      return emit_impl(ki, gx, gy, gz, bx, by, bz, false, pack_fn);
    };
    auto emit_quant = [&](uint64_t x_va, uint64_t qs_va, uint64_t qd_va, uint64_t bf_va, int32_t K) -> bool {
      return emit(k_.quant_x, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
        return kp.push_ptr(x_va, err) && kp.push_ptr(qs_va, err) &&
               kp.push_ptr(qd_va, err) && kp.push_ptr(bf_va, err) &&
               kp.push<int32_t>(B, err) && kp.push<int32_t>(K, err);
      });
    };
    auto emit_lin = [&](const DevMatrix& mat, uint64_t xf, uint64_t xq, uint64_t xd, uint64_t xb,
                        uint64_t y, bool barrier = true) -> bool {
      return emit_linear_aql(emit_impl, mat, xf, xq, xd, xb, y, B, 0, barrier, err);
    };

    const uint64_t h_in_va = from_trunk_h ? sc_va(sc_.trunk_last_h_off) : sc_va(sc_.mtp_last_h_off);
    if (!emit_mtp_inputs_aql(emit_impl, db, B, h_in_va, err)) return false;
    if (db.has_shortcut_moe) {
      if (!emit(k_.rms_norm, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
            return kp.push_ptr(sc_va(sc_.mtp_res_off), err) && kp.push_ptr(0ull, err) &&
                   kp.push_ptr(0ull, err) && kp.push_ptr(db.ffn_pre_exp_norm, err) &&
                   kp.push_ptr(sc_va(sc_.norm2_f32_off), err) && kp.push_ptr(sc_va(sc_.x2_qs_off), err) &&
                   kp.push_ptr(sc_va(sc_.x2_qd_off), err) && kp.push_ptr(sc_va(sc_.x2_bf16_off), err) &&
                   kp.push<int32_t>(B, err) && kp.push<int32_t>(D, err) && kp.push<float>(arch_.norm_eps, err);
          })) {
        return false;
      }
    }
    auto emit_lora_b = [&](solospec::LoraTargetProj proj, uint64_t x_va, uint64_t y_va, int32_t tmp_slot) -> bool {
      if (!mtp_lora_loaded_) return true;
      return emit_lora_site_aql(
          mtp_lora_layer_.projs[static_cast<size_t>(proj)], x_va, y_va, B, tmp_slot, true, emit_impl, sc_va, err);
    };
    const DevMatrix* mtp_qkv_mats[6] = {&db.attn_q, &db.attn_k, &db.attn_v, nullptr, nullptr, nullptr};
    const uint64_t mtp_qkv_ys[6] = {sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off), 0ull, 0ull, 0ull};
    auto emit_mtp_qkv_b = [&](const DevMatrix& mat, uint64_t y_va, bool bar) -> bool {
      return emit_lin(mat, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                      sc_va(sc_.x_bf16_off), y_va, bar);
    };
    if (!emit_mixed_multi_proj_aql(
            emit_impl, emit_mtp_qkv_b, mtp_qkv_mats, mtp_qkv_ys, 3,
            sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
            (B >= 4) ? sc_va(sc_.x_bf16_off) : 0ull, B, err) ||
        !emit_lora_b(solospec::LoraTargetProj::Q, sc_va(sc_.norm1_f32_off), sc_va(sc_.q_off), 0) ||
        !emit_lora_b(solospec::LoraTargetProj::K, sc_va(sc_.norm1_f32_off), sc_va(sc_.k_off), 1) ||
        !emit_lora_b(solospec::LoraTargetProj::V, sc_va(sc_.norm1_f32_off), sc_va(sc_.v_off), 2)) {
      return false;
    }
    const auto* kw_ki = tq4 ? k_.mqa_kv_write_slots_tq4 : k_.mqa_kv_write_slots;
    if (!emit(kw_ki, static_cast<uint32_t>(B), 1, 1, tq4 ? 128u : 256u, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.k_off), err) && kp.push_ptr(sc_va(sc_.v_off), err) &&
                 kp.push_ptr(sc_va(sc_.slot_k_ptrs_off), err) && kp.push_ptr(sc_va(sc_.slot_v_ptrs_off), err) &&
                 kp.push_ptr(sc_va(sc_.slot_pos_arr_off), err) && kp.push<int32_t>(B, err);
        })) {
      return false;
    }
    uint64_t q_attn_va = sc_va(sc_.q_off);
    if (tq4) {
      if (!emit(k_.q_fwht256, static_cast<uint32_t>(arch_.n_heads), static_cast<uint32_t>(B), 1, 64, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(sc_va(sc_.q_off), err) && kp.push_ptr(sc_va(sc_.q_rot_off), err) &&
                         kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(0, err);
                })) {
        return false;
      }
      q_attn_va = sc_va(sc_.q_rot_off);
    }
    if (max_rel_seq >= 256 && arch_.head_dim == 256 && arch_.n_heads <= 16) {
      const int32_t n_splits = std::clamp<int32_t>((std::min(max_rel_seq, arch_.dsa_topk) + 63) / 64, 4, 16);
      const auto* fs_ki = tq4 ? k_.mqa_flash_split_slots_tq4 : k_.mqa_flash_split_slots;
      if (!emit(fs_ki, static_cast<uint32_t>(n_splits), static_cast<uint32_t>(B), 1, 128, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(q_attn_va, err) && kp.push_ptr(sc_va(sc_.slot_k_ptrs_off), err) &&
                         kp.push_ptr(sc_va(sc_.slot_v_ptrs_off), err) &&
                         kp.push_ptr(sc_va(sc_.slot_pos_arr_off), err) && kp.push_ptr(0ull, err) &&
                         kp.push_ptr(sc_va(sc_.slot_topk_row_arr_off), err) &&
                         kp.push_ptr(sc_va(sc_.flash_part_m_off), err) &&
                         kp.push_ptr(sc_va(sc_.flash_part_l_off), err) &&
                         kp.push_ptr(sc_va(sc_.flash_part_o_off), err) &&
                         kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                         kp.push<int32_t>(arch_.dsa_topk, err) && kp.push<int32_t>(n_splits, err);
                }) ||
          !emit(k_.mqa_flash_combine, static_cast<uint32_t>(arch_.n_heads), static_cast<uint32_t>(B), 1, 64, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(sc_va(sc_.flash_part_m_off), err) &&
                         kp.push_ptr(sc_va(sc_.flash_part_l_off), err) &&
                         kp.push_ptr(sc_va(sc_.flash_part_o_off), err) &&
                         kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                         kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                         kp.push<int32_t>(n_splits, err) && kp.push<int32_t>(tq4 ? 1 : 0, err);
                })) {
        return false;
      }
    } else {
      const auto* sw_ki = tq4 ? k_.mqa_slots_wmma_tq4 : k_.mqa_slots_wmma;
      if (!emit(sw_ki, static_cast<uint32_t>(B), 1, 1, 128, 1, 1, [&](catalyst::KernargPacker& kp) {
            return kp.push_ptr(q_attn_va, err) && kp.push_ptr(sc_va(sc_.slot_k_ptrs_off), err) &&
                   kp.push_ptr(sc_va(sc_.slot_v_ptrs_off), err) &&
                   kp.push_ptr(sc_va(sc_.slot_pos_arr_off), err) && kp.push_ptr(0ull, err) &&
                   kp.push_ptr(sc_va(sc_.slot_topk_row_arr_off), err) &&
                   kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                   kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                   kp.push<int32_t>(arch_.dsa_topk, err);
          })) {
        return false;
      }
    }
    if (!emit_quant(sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), qdim) ||
        !emit_lin(db.attn_out, sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                  sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off)) ||
        !emit_lora_b(solospec::LoraTargetProj::O, sc_va(sc_.attn_out_off), sc_va(sc_.upd1_off), 0) ||
        !emit(k_.rms_norm, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.mtp_res_off), err) && kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                 kp.push_ptr(sc_va(sc_.mtp_res_off), err) && kp.push_ptr(db.ffn_norm, err) &&
                 kp.push_ptr(sc_va(sc_.norm1_f32_off), err) && kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                 kp.push_ptr(sc_va(sc_.x_qd_off), err) && kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                 kp.push<int32_t>(B, err) && kp.push<int32_t>(D, err) && kp.push<float>(arch_.norm_eps, err);
        })) {
      return false;
    }
    const uint64_t r_f32 = db.has_shortcut_moe ? sc_va(sc_.norm2_f32_off) : sc_va(sc_.norm1_f32_off);
    const uint64_t r_qs = db.has_shortcut_moe ? sc_va(sc_.x2_qs_off) : sc_va(sc_.x_qs_off);
    const uint64_t r_qd = db.has_shortcut_moe ? sc_va(sc_.x2_qd_off) : sc_va(sc_.x_qd_off);
    const uint64_t r_bf = db.has_shortcut_moe ? sc_va(sc_.x2_bf16_off) : sc_va(sc_.x_bf16_off);
    if (!emit_lin(db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                  sc_va(sc_.x_bf16_off), sc_va(sc_.ffn_h_off), true) ||
        !emit_lin(db.ffn_gate_inp, r_f32, r_qs, r_qd, r_bf, sc_va(sc_.router_logits_off), false) ||
        !emit_lin(db.ffn_latent_down, r_f32, r_qs, r_qd, r_bf, sc_va(sc_.lat_in_off), false) ||
        !emit_lora_b(solospec::LoraTargetProj::FfnUp, sc_va(sc_.norm1_f32_off), sc_va(sc_.ffn_h_off), 0) ||
        !emit(k_.clamped_relu2, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.ffn_h_off), err) && kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                 kp.push_ptr(sc_va(sc_.x_qs_off), err) && kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                 kp.push_ptr(sc_va(sc_.x_bf16_off), err) && kp.push<int32_t>(B, err) &&
                 kp.push<int32_t>(H_sh, err) && kp.push<float>(arch_.clamp_scale, err);
        }) ||
        !emit_nb(k_.router_topk, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.router_logits_off), err) && kp.push_ptr(db.ffn_exp_probs_b, err) &&
                 kp.push_ptr(sc_va(sc_.topk_ids_off), err) && kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                 kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                 kp.push<int32_t>(arch_.top_k, err) && kp.push<float>(arch_.routed_scale, err) &&
                 kp.push<int32_t>(arch_.router_bias_in_score_space ? 1 : 0, err);
        }) ||
        !emit_lin(db.ffn_down_shexp, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                  sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off), true) ||
        !emit_lora_b(solospec::LoraTargetProj::FfnDown, sc_va(sc_.ffn_h_off), sc_va(sc_.upd1_off), 0)) {
      return false;
    }
    if (db.ffn_up_exps.is_fitq2 && db.ffn_down_exps.is_fitq2) {
      if (arch_.n_experts > 512) {
        err = "k_nc_fitq2_group_sort supports at most 512 experts";
        return false;
      }
      const uint32_t act_gy = static_cast<uint32_t>(std::min<int32_t>(arch_.n_experts, B * arch_.top_k));
      if (!emit_nb(k_.fitq2_prep_act, static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(B), 1, 256, 1, 1,
                   [&](catalyst::KernargPacker& kp) {
                     return kp.push_ptr(db.ffn_up_exps.fm2e_va, err) && kp.push_ptr(sc_va(sc_.lat_in_off), err) &&
                            kp.push_ptr(0ull, err) && kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                            kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) && kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                            kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.top_k, err) &&
                            kp.push<int32_t>(L, err) && kp.push<int32_t>(1, err);
                   })) {
        return false;
      }
      if (B >= 4) {
        if (!emit_nb(k_.fitq2_group_sort, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
              return kp.push_ptr(sc_va(sc_.topk_ids_off), err) && kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                     kp.push_ptr(sc_va(sc_.moe_goff_off), err) && kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                     kp.push_ptr(sc_va(sc_.moe_gslot_off), err) && kp.push_ptr(sc_va(sc_.moe_gw_off), err) &&
                     kp.push_ptr(sc_va(sc_.moe_gactive_off), err) && kp.push<int32_t>(B, err) &&
                     kp.push<int32_t>(arch_.n_experts, err) && kp.push<int32_t>(arch_.top_k, err);
            }) ||
            !emit(select_fitq2_m16_ki(db.ffn_up_exps, /*is_w1=*/true, B),
                  static_cast<uint32_t>((H_exp + 63) / 64), act_gy, 1, 128, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(db.ffn_up_exps.fm2e_va, err) && kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                           kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) && kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                           kp.push_ptr(sc_va(sc_.moe_gm_off), err) && kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                           kp.push_ptr(sc_va(sc_.moe_gw_off), err) && kp.push_ptr(sc_va(sc_.moe_gactive_off), err) &&
                           kp.push_ptr(sc_va(sc_.moe_act_off), err) && kp.push_ptr(0ull, err) &&
                           kp.push<int32_t>(arch_.top_k, err) && kp.push<int32_t>(H_exp, err) &&
                           kp.push<int32_t>(L, err) && kp.push<float>(arch_.clamp_scale, err);
                  }) ||
            !emit(k_.fitq2_prep_act, static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(B), 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(db.ffn_down_exps.fm2e_va, err) && kp.push_ptr(0ull, err) &&
                           kp.push_ptr(sc_va(sc_.moe_act_off), err) && kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                           kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) && kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                           kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.top_k, err) &&
                           kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(0, err);
                  }) ||
            !emit(select_fitq2_m16_ki(db.ffn_down_exps, /*is_w1=*/false, B),
                  static_cast<uint32_t>((L + 63) / 64), act_gy, 1, 128, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(db.ffn_down_exps.fm2e_va, err) && kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                           kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) && kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                           kp.push_ptr(sc_va(sc_.moe_gm_off), err) && kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                           kp.push_ptr(sc_va(sc_.moe_gw_off), err) && kp.push_ptr(sc_va(sc_.moe_gactive_off), err) &&
                           kp.push_ptr(0ull, err) && kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                           kp.push<int32_t>(arch_.top_k, err) && kp.push<int32_t>(L, err) &&
                           kp.push<int32_t>(H_exp, err) && kp.push<float>(0.0f, err);
                  })) {
          return false;
        }
      } else {
        if (!emit(k_.fitq2_moe_w1, static_cast<uint32_t>((H_exp + 31) / 32),
                  static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(B), 192, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(db.ffn_up_exps.fm2e_va, err) && kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                           kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) && kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                           kp.push_ptr(sc_va(sc_.moe_act_off), err) && kp.push<int32_t>(B, err) &&
                           kp.push<int32_t>(arch_.top_k, err) && kp.push<int32_t>(H_exp, err) &&
                           kp.push<int32_t>(L, err) && kp.push<float>(arch_.clamp_scale, err);
                  }) ||
            !emit(k_.fitq2_prep_act, static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(B), 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(db.ffn_down_exps.fm2e_va, err) && kp.push_ptr(0ull, err) &&
                           kp.push_ptr(sc_va(sc_.moe_act_off), err) && kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                           kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) && kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                           kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.top_k, err) &&
                           kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(0, err);
                  }) ||
            !emit(k_.fitq2_moe_w2, static_cast<uint32_t>((L + 31) / 32),
                  static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(B), 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(db.ffn_down_exps.fm2e_va, err) && kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                           kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) && kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                           kp.push_ptr(sc_va(sc_.topk_w_off), err) && kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                           kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.top_k, err) &&
                           kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err);
                  })) {
          return false;
        }
      }
    } else if (!emit_nb(k_.moe_w1, static_cast<uint32_t>((H_exp + 31) / 32),
                        static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(B), 128, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(db.ffn_up_exps.qs_va, err) && kp.push_ptr(db.ffn_up_exps.sc_va, err) &&
                                 kp.push<uint64_t>(db.ffn_up_exps.qs_exp_stride, err) &&
                                 kp.push<uint64_t>(db.ffn_up_exps.sc_exp_stride, err) &&
                                 kp.push<int32_t>(db.ffn_up_exps.sc_row_stride, err) &&
                                 kp.push_ptr(sc_va(sc_.lat_in_off), err) && kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_act_off), err) && kp.push<int32_t>(B, err) &&
                                 kp.push<int32_t>(arch_.top_k, err) && kp.push<int32_t>(H_exp, err) &&
                                 kp.push<int32_t>(L, err) && kp.push<float>(arch_.clamp_scale, err);
                        }) ||
               !emit(k_.moe_w2, static_cast<uint32_t>((L + 7) / 8),
                     static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(B), 128, 1, 1,
                     [&](catalyst::KernargPacker& kp) {
                       return kp.push_ptr(db.ffn_down_exps.qs_va, err) && kp.push_ptr(db.ffn_down_exps.sc_va, err) &&
                              kp.push<uint64_t>(db.ffn_down_exps.qs_exp_stride, err) &&
                              kp.push<uint64_t>(db.ffn_down_exps.sc_exp_stride, err) &&
                              kp.push<int32_t>(db.ffn_down_exps.sc_row_stride, err) &&
                              kp.push_ptr(sc_va(sc_.moe_act_off), err) && kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                              kp.push_ptr(sc_va(sc_.topk_w_off), err) && kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                              kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.top_k, err) &&
                              kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err);
                     })) {
      return false;
    }
    const DevMatrix& head_w = (dev_output_w_q8_.kind == MatKind::Q8Soa ||
                               dev_output_w_q8_.kind == MatKind::Q4Soa)
                                  ? dev_output_w_q8_
                                  : dev_output_w_;
    if (!emit(k_.moe_reduce_rmsnorm, static_cast<uint32_t>(B), 1, 1, 256, 1, 1,
              [&](catalyst::KernargPacker& kp) {
                return kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) && kp.push_ptr(db.ffn_routed_norm, err) &&
                       kp.push_ptr(sc_va(sc_.lat_out_off), err) && kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                       kp.push_ptr(sc_va(sc_.x_qd_off), err) && kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                       kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.top_k, err) &&
                       kp.push<int32_t>(L, err) && kp.push<float>(arch_.norm_eps, err);
              }) ||
        !emit_lin(db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                  sc_va(sc_.x_bf16_off), sc_va(sc_.upd2_off)) ||
        !emit(k_.add_f32, static_cast<uint32_t>((B * D + 255) / 256), 1, 1, 256, 1, 1,
              [&](catalyst::KernargPacker& kp) {
                return kp.push_ptr(sc_va(sc_.upd1_off), err) && kp.push_ptr(sc_va(sc_.upd2_off), err) &&
                       kp.push_ptr(sc_va(sc_.upd1_off), err) && kp.push<int32_t>(B * D, err);
              }) ||
        !emit(k_.rms_norm, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.mtp_res_off), err) && kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                 kp.push_ptr(sc_va(sc_.mtp_res_off), err) && kp.push_ptr(db.nextn_shared_head_norm, err) &&
                 kp.push_ptr(sc_va(sc_.mtp_last_h_off), err) && kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                 kp.push_ptr(sc_va(sc_.x_qd_off), err) && kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                 kp.push<int32_t>(B, err) && kp.push<int32_t>(D, err) && kp.push<float>(arch_.norm_eps, err);
        }) ||
        !emit_lin(head_w, sc_va(sc_.mtp_last_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                  sc_va(sc_.x_bf16_off), logits_buf_.va)) {
      return false;
    }
    const bool use_d2t = (&head_w == &dev_output_w_q8_ && mtp_draft_vocab_active());
    const int32_t head_v = use_d2t ? head_w.rows : arch_.vocab_size;
    if (out_minp_rows && k_.logits_minp_extract) {
      if (!emit(k_.logits_minp_extract, static_cast<uint32_t>(B), 1, 1, 256, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(logits_buf_.va, err) &&
                         kp.push_ptr(sc_va(sc_.minp_deltas_off), err) &&
                         kp.push_ptr(sc_va(sc_.minp_cnt_off), err) &&
                         kp.push_ptr(sc_va(sc_.minp_ovf_off), err) &&
                         kp.push_ptr(sc_va(sc_.argmax_off), err) &&
                         kp.push_ptr(sc_va(sc_.minp_max_off), err) &&
                         kp.push_ptr(sc_va(sc_.minp_ids_off), err) &&
                         kp.push_ptr(sc_va(sc_.minp_logits_off), err) &&
                         kp.push<int32_t>(B, err) &&
                         kp.push<int32_t>(head_v, err) &&
                         kp.push<int32_t>(kMinpMaxCands, err);
                })) {
        return false;
      }
    } else if (!emit(k_.argmax_f32, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
                 return kp.push_ptr(logits_buf_.va, err) && kp.push_ptr(sc_va(sc_.argmax_off), err) &&
                        kp.push<int32_t>(B, err) && kp.push<int32_t>(head_v, err);
               })) {
      return false;
    }

    if (!kfd_->submit_raw_burst(pkts, /*wait_completion=*/true, err)) return false;
    std::atomic_thread_fence(std::memory_order_acquire);
    const float* mh_ptr = reinterpret_cast<const float*>(scratch_buf_.cpu_bytes() + sc_.mtp_last_h_off);
    out_argmax.resize(static_cast<size_t>(B));
    std::memcpy(out_argmax.data(), scratch_buf_.cpu_bytes() + sc_.argmax_off,
                static_cast<size_t>(B) * sizeof(int32_t));
    if (use_d2t) {
      for (int32_t& id : out_argmax) id = remap_mtp_draft_token(id);
    }
    if (out_minp_rows) populate_minp_rows(B, *out_minp_rows, head_v, use_d2t);
    for (int32_t i = 0; i < B; ++i) {
      auto& ms = slots_[static_cast<size_t>(slot_ids[static_cast<size_t>(i)])];
      std::memcpy(ms.mtp_last_h.data(), mh_ptr + static_cast<size_t>(i) * D, static_cast<size_t>(D) * sizeof(float));
    }
    if (out_flat_logits) {
      const size_t n_el = static_cast<size_t>(B) * static_cast<size_t>(head_v);
      out_flat_logits->resize(n_el);
      std::memcpy(out_flat_logits->data(), logits_buf_.cpu_ptr, n_el * sizeof(float));
    }
    return true;
  }

  bool forward_trunk_tree_aql(
      std::span<const int32_t> tree_tokens,
      std::span<const int32_t> parent_idx,
      std::span<const uint32_t> ancestry_mask,
      std::vector<int32_t>& out_argmax,
      std::vector<std::vector<float>>& out_all_logits,
      std::vector<float>* out_all_h,
      std::string& err) {
    const int32_t N = static_cast<int32_t>(tree_tokens.size());
    if (!ensure_gdp_trace_backed(err)) return false;
    std::memcpy(scratch_buf_.cpu_bytes() + sc_.tree_parent_off, parent_idx.data(),
                static_cast<size_t>(N) * sizeof(int32_t));
    std::memcpy(scratch_buf_.cpu_bytes() + sc_.tree_ancestry_off, ancestry_mask.data(),
                static_cast<size_t>(N) * sizeof(uint32_t));
    std::atomic_thread_fence(std::memory_order_release);
    return forward_trunk_chunk_impl(tree_tokens, N, out_argmax, nullptr, out_all_h,
                                    std::span<const int32_t>{}, &out_all_logits,
                                    /*tree_mode=*/true, err);
  }

  bool commit_tree_path_aql(
      int32_t base_pos,
      std::span<const int32_t> accept_nodes,
      std::span<const float> last_accepted_h,
      std::string& err) {
    auto& sl = slots_[static_cast<size_t>(active_slot_)];
    const int32_t n_keep = static_cast<int32_t>(accept_nodes.size());
    const int32_t D = arch_.dim;
    if (!restore_gdp_from_trace(sl, accept_nodes.back(), err)) return false;

    bool needs_compact = false;
    for (int32_t i = 0; i < n_keep; ++i) {
      if (accept_nodes[static_cast<size_t>(i)] != i) {
        needs_compact = true;
        break;
      }
    }
    if (needs_compact && n_dsa_layers_ > 0) {
      std::memcpy(scratch_buf_.cpu_bytes() + sc_.tree_parent_off, accept_nodes.data(),
                  static_cast<size_t>(n_keep) * sizeof(int32_t));
      auto* k_ptrs = reinterpret_cast<uint64_t*>(scratch_buf_.cpu_bytes() + sc_.slot_k_ptrs_off);
      auto* v_ptrs = reinterpret_cast<uint64_t*>(scratch_buf_.cpu_bytes() + sc_.slot_v_ptrs_off);
      auto* ik_ptrs = reinterpret_cast<uint64_t*>(scratch_buf_.cpu_bytes() + sc_.slot_idx_k_ptrs_off);
      std::vector<uint64_t> k_tq4, v_tq4, k_f16, v_f16;
      int32_t n_trunk_idx = 0;
      for (int32_t b = 0; b < arch_.n_blocks; ++b) {
        const auto& db = dev_blocks_[static_cast<size_t>(b)];
        if (!db.is_gdp && db.dsa_idx >= 0) {
          uint64_t kva = 0, vva = 0;
          layer_kv_va(sl, db.dsa_idx, kva, vva);
          if (layer_kv_is_tq4(db.dsa_idx)) {
            k_tq4.push_back(kva);
            v_tq4.push_back(vva);
          } else {
            k_f16.push_back(kva);
            v_f16.push_back(vva);
          }
        }
        if (db.has_dsa_indexer && db.dsa_idx_k_idx >= 0) {
          ik_ptrs[n_trunk_idx] =
              sl.dsa_idx_k_buf.va + static_cast<size_t>(db.dsa_idx_k_idx) * dsa_idx_layer_bytes_;
          ++n_trunk_idx;
        }
      }
      const int32_t n_k_tq4 = static_cast<int32_t>(k_tq4.size());
      const int32_t n_k_f16 = static_cast<int32_t>(k_f16.size());
      if (n_k_tq4 > 0) {
        std::memcpy(k_ptrs, k_tq4.data(), k_tq4.size() * sizeof(uint64_t));
        std::memcpy(v_ptrs, v_tq4.data(), v_tq4.size() * sizeof(uint64_t));
      }
      if (n_k_f16 > 0) {
        std::memcpy(k_ptrs + n_k_tq4, k_f16.data(), k_f16.size() * sizeof(uint64_t));
        std::memcpy(v_ptrs + n_k_tq4, v_f16.data(), v_f16.size() * sizeof(uint64_t));
      }
      std::atomic_thread_fence(std::memory_order_release);

      uint8_t* ka_host = kernarg_buf_.cpu_bytes();
      const uint64_t ka_va = kernarg_buf_.va;
      size_t ka_off = 0;
      const auto hctx = kfd_->hidden_kernarg_context();
      std::vector<catalyst::AqlKernelDispatchPacket> pkts;
      auto emit_compact = [&](uint64_t ptrs_va, int32_t row_bytes, int32_t n_layers) -> bool {
        if (n_layers <= 0) return true;
        const size_t align = std::max<size_t>(16u, k_.compact_kv_rows->kernarg_segment_align);
        ka_off = align_up(ka_off, align);
        catalyst::KernargPacker kp(*k_.compact_kv_rows,
                                   std::span<uint8_t>(ka_host + ka_off, k_.compact_kv_rows->kernarg_segment_size));
        if (!kp.push_ptr(ptrs_va, err) ||
            !kp.push<int32_t>(row_bytes, err) ||
            !kp.push<int32_t>(base_pos, err) ||
            !kp.push_ptr(scratch_buf_.va + sc_.tree_parent_off, err) ||
            !kp.push<int32_t>(n_keep, err) ||
            !kp.push<int32_t>(n_layers, err) ||
            !kp.finalize(static_cast<uint32_t>(n_layers), 1, 1, 128, 1, 1, err, hctx)) {
          return false;
        }
        catalyst::AqlKernelDispatchPacket pkt{};
        if (!kfd_->make_dispatch_packet(hsaco_, *k_.compact_kv_rows, ka_va + ka_off,
                                        static_cast<uint32_t>(n_layers), 1, 1, 128, 1, 1, pkt, err)) {
          return false;
        }
        pkts.push_back(pkt);
        ka_off += k_.compact_kv_rows->kernarg_segment_size;
        return true;
      };
      const int32_t tq4_rb = static_cast<int32_t>(nemochonk_kernels::kNcTq4KvRowBytes);
      const int32_t f16_rb = static_cast<int32_t>(arch_.head_dim * sizeof(uint16_t));
      const uint64_t k_f16_va = scratch_buf_.va + sc_.slot_k_ptrs_off + static_cast<size_t>(n_k_tq4) * sizeof(uint64_t);
      const uint64_t v_f16_va = scratch_buf_.va + sc_.slot_v_ptrs_off + static_cast<size_t>(n_k_tq4) * sizeof(uint64_t);
      if (!emit_compact(scratch_buf_.va + sc_.slot_k_ptrs_off, tq4_rb, n_k_tq4) ||
          !emit_compact(scratch_buf_.va + sc_.slot_v_ptrs_off, tq4_rb, n_k_tq4) ||
          !emit_compact(k_f16_va, f16_rb, n_k_f16) ||
          !emit_compact(v_f16_va, f16_rb, n_k_f16) ||
          !emit_compact(scratch_buf_.va + sc_.slot_idx_k_ptrs_off, static_cast<int32_t>(idx_row_bytes()), n_trunk_idx)) {
        return false;
      }
      if (!pkts.empty() && !kfd_->submit_raw_burst(pkts, /*wait_completion=*/true, err)) {
        return false;
      }
      std::atomic_thread_fence(std::memory_order_acquire);
    }

    if (!last_accepted_h.empty()) {
      std::memcpy(sl.trunk_last_h.data(), last_accepted_h.data(), static_cast<size_t>(D) * sizeof(float));
    } else {
      const float* final_h_ptr = reinterpret_cast<const float*>(scratch_buf_.cpu_bytes() + sc_.norm1_f32_off);
      std::memcpy(sl.trunk_last_h.data(),
                  final_h_ptr + static_cast<size_t>(accept_nodes.back()) * D,
                  static_cast<size_t>(D) * sizeof(float));
    }
    sl.cur_pos = base_pos + n_keep;
    sl.mtp_pos = std::max(0, sl.cur_pos - 1);
    sl.mtp_rows = {};
    return true;
  }

  bool forward_solospec_draft_aql(
      std::span<const float> input_embeds,
      std::span<const float> last_h,
      int32_t base_pos,
      int32_t B,
      std::vector<float>& out_block_logits,
      std::vector<float>* out_all_h,
      std::string& err) {
    if (!last_h.empty() && static_cast<int32_t>(last_h.size()) != arch_.dim) {
      err = "forward_solospec_draft last_h size mismatch";
      return false;
    }
    auto& sl = slots_[static_cast<size_t>(active_slot_)];
    if (base_pos < 0 || base_pos > sl.cur_pos) {
      err = "forward_solospec_draft base_pos out of range";
      return false;
    }
    if (!ensure_slot_gdp_backed(sl, err)) return false;
    if (n_dsa_layers_ > 0 && base_pos > 0 && !ensure_dsa_kv_backed(sl, base_pos, err)) return false;

    const size_t need_logit_bytes =
        static_cast<size_t>(B) * static_cast<size_t>(arch_.vocab_size) * sizeof(float);
    if (logits_buf_.size < need_logit_bytes) {
      kfd_->free_buffer(logits_buf_);
      const size_t cap_rows = static_cast<size_t>(std::max<int32_t>(solospec::kMaxBlockSize, max_slots()));
      if (!kfd_->alloc_coherent_uma(cap_rows * static_cast<size_t>(arch_.vocab_size) * sizeof(float),
                                    2ull << 20, logits_buf_, err)) {
        return false;
      }
    }

    const int32_t D = arch_.dim;
    const int32_t S = arch_.num_residuals;
    const std::vector<float> dw =
        (static_cast<int32_t>(solospec_config_.depth_weights.size()) >= B)
            ? std::vector<float>(solospec_config_.depth_weights.begin(),
                                 solospec_config_.depth_weights.begin() + B)
            : solospec::default_block_depth_weights(B);
    std::memcpy(scratch_buf_.cpu_bytes() + sc_.draft_depth_w_off, dw.data(),
                static_cast<size_t>(B) * sizeof(float));

    auto* streams_host = reinterpret_cast<float*>(scratch_buf_.cpu_bytes() + sc_.streams_off);
    for (int32_t b = 0; b < B; ++b) {
      const float* src = input_embeds.data() + static_cast<size_t>(b) * D;
      for (int32_t s = 0; s < S; ++s) {
        std::memcpy(streams_host + (static_cast<size_t>(b) * S + s) * D, src,
                    static_cast<size_t>(D) * sizeof(float));
      }
    }
    if (base_pos > arch_.dsa_topk) {
      const size_t row_bytes = static_cast<size_t>(base_pos) * sizeof(float);
      const int32_t tile_rows = std::max<int32_t>(
          1, std::min<int32_t>(B, std::min<int32_t>(kMaxTopkTileRows,
                                                    static_cast<int32_t>(kMaxIdxScoresBytes / row_bytes))));
      if (!ensure_idx_scores_backed(static_cast<size_t>(tile_rows) * row_bytes, err)) return false;
      auto* seq_lens = reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.dsa_topk_seq_lens_off);
      for (int32_t m = 0; m < B; ++m) seq_lens[m] = base_pos;
    }
    std::atomic_thread_fence(std::memory_order_release);

    uint8_t* ka_host = kernarg_buf_.cpu_bytes();
    const uint64_t ka_va = kernarg_buf_.va;
    const size_t ka_cap = kernarg_buf_.size;
    size_t ka_off = 0;
    const auto hctx = kfd_->hidden_kernarg_context();
    auto sc_va = [&](size_t off) -> uint64_t { return scratch_buf_.va + off; };
    std::vector<catalyst::AqlKernelDispatchPacket> pkts;
    pkts.reserve(512);

    auto flush_burst = [&]() -> bool {
      if (pkts.empty()) return true;
      if (!kfd_->submit_raw_burst(pkts, /*wait_completion=*/true, err)) return false;
      pkts.clear();
      ka_off = 0;
      return true;
    };

    auto emit_impl = [&](const catalyst::AqlKernelInfo* ki,
                         uint32_t gx, uint32_t gy, uint32_t gz,
                         uint16_t bx, uint16_t by, uint16_t bz,
                         bool barrier,
                         auto&& pack_fn) -> bool {
      const size_t align = std::max<size_t>(16u, ki->kernarg_segment_align);
      ka_off = align_up(ka_off, align);
      if (ka_off + ki->kernarg_segment_size > ka_cap) {
        if (!flush_burst()) return false;
        ka_off = align_up(ka_off, align);
      }
      catalyst::KernargPacker kp(*ki, std::span<uint8_t>(ka_host + ka_off, ki->kernarg_segment_size));
      if (!pack_fn(kp)) return false;
      if (!kp.finalize(gx, gy, gz, bx, by, bz, err, hctx)) return false;
      catalyst::AqlKernelDispatchPacket pkt{};
      if (!kfd_->make_dispatch_packet(hsaco_, *ki, ka_va + ka_off, gx, gy, gz, bx, by, bz, pkt, err)) {
        return false;
      }
      if (!barrier) {
        pkt.header = catalyst::make_aql_header(
            catalyst::kAqlPacketTypeKernelDispatch, false,
            catalyst::kAqlFenceScopeAgent, catalyst::kAqlFenceScopeAgent);
      }
      pkts.push_back(pkt);
      ka_off += ki->kernarg_segment_size;
      return true;
    };
    auto emit = [&](const catalyst::AqlKernelInfo* ki,
                    uint32_t gx, uint32_t gy, uint32_t gz,
                    uint16_t bx, uint16_t by, uint16_t bz,
                    auto&& pack_fn) -> bool {
      return emit_impl(ki, gx, gy, gz, bx, by, bz, true, pack_fn);
    };
    auto emit_nb = [&](const catalyst::AqlKernelInfo* ki,
                       uint32_t gx, uint32_t gy, uint32_t gz,
                       uint16_t bx, uint16_t by, uint16_t bz,
                       auto&& pack_fn) -> bool {
      return emit_impl(ki, gx, gy, gz, bx, by, bz, false, pack_fn);
    };

    auto emit_quant = [&](uint64_t x_va, uint64_t qs_va, uint64_t qd_va, uint64_t bf_va,
                          int32_t m_rows, int32_t K) -> bool {
      return emit(k_.quant_x, static_cast<uint32_t>(m_rows), 1, 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(x_va, err) && kp.push_ptr(qs_va, err) &&
                           kp.push_ptr(qd_va, err) && kp.push_ptr(bf_va, err) &&
                           kp.push<int32_t>(m_rows, err) && kp.push<int32_t>(K, err);
                  });
    };

    auto emit_linear = [&](const DevMatrix& mat,
                           uint64_t x_f32_va, uint64_t x_qs_va, uint64_t x_qd_va, uint64_t x_bf16_va,
                           uint64_t y_va, int32_t m_rows, int32_t add_res,
                           bool barrier = true) -> bool {
      return emit_linear_aql(emit_impl, mat, x_f32_va, x_qs_va, x_qd_va, x_bf16_va,
                             y_va, m_rows, add_res, barrier, err);
    };

    auto emit_lora = [&](const DevLoraSite& site, uint64_t x_va, uint64_t y_va,
                         bool barrier = true, int32_t tmp_slot = 0) -> bool {
      return emit_lora_site_aql(site, x_va, y_va, B, tmp_slot, barrier, emit_impl, sc_va, err);
    };

    auto emit_gpu_topk = [&](uint64_t seq_lens_va, int32_t n_rows, int32_t kv_stride) -> bool {
      const uint32_t n_splits = std::clamp<uint32_t>(
          static_cast<uint32_t>((kv_stride + 4095) / 4096), 1u, 64u);
      const uint64_t hist_va = sc_va(sc_.dsa_topk_hist_off);
      const uint64_t state_va = sc_va(sc_.dsa_topk_state_off);
      if (!emit(k_.dsa_topk_clear, static_cast<uint32_t>(n_rows), 1, 1, 256, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(hist_va, err) && kp.push_ptr(state_va, err) &&
                         kp.push<int32_t>(n_rows, err) && kp.push<int32_t>(arch_.dsa_topk, err);
                })) {
        return false;
      }
      for (int32_t pass = 0; pass < 3; ++pass) {
        if (!emit(k_.dsa_topk_hist, n_splits, static_cast<uint32_t>(n_rows), 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(idx_scores_buf_.va, err) && kp.push_ptr(seq_lens_va, err) &&
                           kp.push_ptr(hist_va, err) && kp.push_ptr(state_va, err) &&
                           kp.push<int32_t>(kv_stride, err) && kp.push<int32_t>(arch_.dsa_topk, err) &&
                           kp.push<int32_t>(pass, err);
                  }) ||
            !emit(k_.dsa_topk_pick, static_cast<uint32_t>(n_rows), 1, 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(hist_va, err) && kp.push_ptr(seq_lens_va, err) &&
                           kp.push_ptr(state_va, err) && kp.push<int32_t>(arch_.dsa_topk, err) &&
                           kp.push<int32_t>(pass, err);
                  })) {
          return false;
        }
      }
      return true;
    };

    const auto& layer_ids = solospec_config_.draft_layer_ids;
    const bool idx_tq4 = idx_k_is_tq4();
    const uint64_t x1_bf16_va = (B >= 4) ? sc_va(sc_.x_bf16_off) : 0ull;
    const uint64_t x2_bf16_va = (B >= 4) ? sc_va(sc_.x2_bf16_off) : 0ull;
    bool next_draft_preloaded = false;
    bool final_draft_head_preloaded = false;

    for (size_t li = 0; li < layer_ids.size(); ++li) {
      const int32_t b = layer_ids[li];
      const auto& db = dev_blocks_[static_cast<size_t>(b)];
      const DevLoraLayer* ll =
          (b >= 0 && static_cast<size_t>(b) < dev_lora_layers_.size())
              ? &dev_lora_layers_[static_cast<size_t>(b)]
              : nullptr;
      const bool dual_shortcut = db.has_moe && db.has_shortcut_moe && (db.hc_moe_read != 0);
      const bool draft_overlap =
          dual_shortcut && solospec_config_.draft_shared_experts > 0 && B >= 4 &&
          (arch_.moe_latent_dim & 31) == 0 && (arch_.expert_hidden_dim & 31) == 0 &&
          ((db.ffn_up_exps.is_fitq2 && db.ffn_down_exps.is_fitq2 && k_.fitq2_moe_block_shared != nullptr) ||
           (!db.ffn_up_exps.is_fitq2 && k_.moe_w1_block_shared != nullptr && k_.moe_w2_block_shared != nullptr));

      if (li == 0 || !next_draft_preloaded) {
        if (!emit(k_.wide_read_rms, static_cast<uint32_t>(B), 1, 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(sc_va(sc_.streams_off), err) &&
                           kp.push_ptr(db.hc_attn_read, err) &&
                           kp.push_ptr(db.attn_norm, err) &&
                           kp.push_ptr(sc_va(sc_.norm1_f32_off), err) &&
                           kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                           kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                           kp.push_ptr(x1_bf16_va, err) &&
                           kp.push_ptr(dual_shortcut ? db.hc_moe_read : 0ull, err) &&
                           kp.push_ptr(dual_shortcut ? db.ffn_pre_exp_norm : 0ull, err) &&
                           kp.push_ptr(dual_shortcut ? sc_va(sc_.norm2_f32_off) : 0ull, err) &&
                           kp.push_ptr(dual_shortcut ? sc_va(sc_.x2_qs_off) : 0ull, err) &&
                           kp.push_ptr(dual_shortcut ? sc_va(sc_.x2_qd_off) : 0ull, err) &&
                           kp.push_ptr(dual_shortcut ? x2_bf16_va : 0ull, err) &&
                           kp.push<int32_t>(B, err) && kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(S, err) && kp.push<float>(arch_.norm_eps, err);
                  })) {
          return false;
        }
      }
      next_draft_preloaded = false;

      if (db.is_gdp) {
        const DevMatrix* gdp_mats[6] = {&db.attn_q, &db.attn_k, &db.attn_v,
                                        &db.ssm_alpha, &db.ssm_beta, &db.attn_gate};
        const uint64_t gdp_ys[6] = {sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                                    sc_va(sc_.decay_off), sc_va(sc_.beta_off), sc_va(sc_.gate_off)};
        auto emit_n1 = [&](const DevMatrix& mat, uint64_t y_va, bool bar) -> bool {
          return emit_linear(mat, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                             sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), y_va, B, 0, bar);
        };
        if (!emit_mixed_multi_proj_aql(
                emit_impl, emit_n1, gdp_mats, gdp_ys, 6,
                sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), x1_bf16_va, B, err)) {
          return false;
        }
        if (ll) {
          if (!emit_lora(ll->projs[static_cast<size_t>(solospec::LoraTargetProj::Q)],
                         sc_va(sc_.norm1_f32_off), sc_va(sc_.q_off), true, 0) ||
              !emit_lora(ll->projs[static_cast<size_t>(solospec::LoraTargetProj::K)],
                         sc_va(sc_.norm1_f32_off), sc_va(sc_.k_off), false, 1) ||
              !emit_lora(ll->projs[static_cast<size_t>(solospec::LoraTargetProj::V)],
                         sc_va(sc_.norm1_f32_off), sc_va(sc_.v_off), false, 2) ||
              !emit_lora(ll->projs[static_cast<size_t>(solospec::LoraTargetProj::Gate)],
                         sc_va(sc_.norm1_f32_off), sc_va(sc_.gate_off), false, 3)) {
            return false;
          }
        }
        const uint64_t ssm_va = sl.gdp_ssm_buf.va + static_cast<size_t>(db.gdp_idx) * gdp_ssm_layer_bytes_;
        const uint64_t conv_va = sl.gdp_conv_buf.va + static_cast<size_t>(db.gdp_idx) * gdp_conv_layer_bytes_;
        if (!emit(k_.gdp_draft_block, static_cast<uint32_t>(arch_.gdp_n_v_heads), 1, 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(sc_va(sc_.q_off), err) &&
                           kp.push_ptr(sc_va(sc_.k_off), err) &&
                           kp.push_ptr(sc_va(sc_.v_off), err) &&
                           kp.push_ptr(sc_va(sc_.decay_off), err) &&
                           kp.push_ptr(sc_va(sc_.beta_off), err) &&
                           kp.push_ptr(sc_va(sc_.gate_off), err) &&
                           kp.push_ptr(db.ssm_conv1d, err) &&
                           kp.push_ptr(db.ssm_a, err) &&
                           kp.push_ptr(db.ssm_dt_bias, err) &&
                           kp.push_ptr(db.ssm_norm, err) &&
                           kp.push_ptr(conv_va, err) &&
                           kp.push_ptr(ssm_va, err) &&
                           kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                           kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                           kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                           kp.push_ptr(x1_bf16_va, err) &&
                           kp.push<int32_t>(B, err) &&
                           kp.push<int32_t>(arch_.gdp_n_v_heads, err) &&
                           kp.push<int32_t>(arch_.gdp_num_householder, err) &&
                           kp.push<int32_t>(arch_.gdp_has_decay_min ? 1 : 0, err) &&
                           kp.push<float>(arch_.gdp_decay_min, err) &&
                           kp.push<float>(arch_.norm_eps, err);
                  })) {
          return false;
        }
        if (draft_overlap) {
          if (!emit_linear(db.ffn_gate_inp, sc_va(sc_.norm2_f32_off), sc_va(sc_.x2_qs_off),
                           sc_va(sc_.x2_qd_off), x2_bf16_va, sc_va(sc_.router_logits_off), B, 0, false) ||
              !emit_linear(db.ffn_latent_down, sc_va(sc_.norm2_f32_off), sc_va(sc_.x2_qs_off),
                           sc_va(sc_.x2_qd_off), x2_bf16_va, sc_va(sc_.lat_in_off), B, 0, false)) {
            return false;
          }
        }
        if (!emit_linear(db.attn_out, sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off),
                         sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off), B, 0)) {
          return false;
        }
        if (draft_overlap && db.ffn_up_exps.is_fitq2 && db.ffn_down_exps.is_fitq2) {
          const int32_t eff_topk_ov = std::min<int32_t>(
              solospec_config_.draft_shared_experts, std::min<int32_t>(arch_.n_experts, 64));
          if (!emit_nb(k_.router_block_shared, 1, 1, 1, 256, 1, 1,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(sc_va(sc_.router_logits_off), err) &&
                                kp.push_ptr(db.ffn_exp_probs_b, err) &&
                                kp.push_ptr(sc_va(sc_.draft_depth_w_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                                kp.push<int32_t>(eff_topk_ov, err) &&
                                kp.push<float>(solospec_config_.draft_shared_eta, err) &&
                                kp.push<float>(arch_.routed_scale, err);
                       })) {
            return false;
          }
        }
        if (ll && !emit_lora(ll->projs[static_cast<size_t>(solospec::LoraTargetProj::O)],
                             sc_va(sc_.attn_out_off), sc_va(sc_.upd1_off))) {
          return false;
        }
      } else {
        const DevMatrix* dsa_mats[6] = {&db.attn_q, &db.attn_k, &db.attn_v, nullptr, nullptr, nullptr};
        const uint64_t dsa_ys[6] = {sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off), 0ull, 0ull, 0ull};
        auto emit_n1 = [&](const DevMatrix& mat, uint64_t y_va, bool bar) -> bool {
          return emit_linear(mat, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                             sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), y_va, B, 0, bar);
        };
        if (!emit_mixed_multi_proj_aql(
                emit_impl, emit_n1, dsa_mats, dsa_ys, 3,
                sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), x1_bf16_va, B, err)) {
          return false;
        }
        if (ll) {
          if (!emit_lora(ll->projs[static_cast<size_t>(solospec::LoraTargetProj::Q)],
                         sc_va(sc_.norm1_f32_off), sc_va(sc_.q_off), true, 0) ||
              !emit_lora(ll->projs[static_cast<size_t>(solospec::LoraTargetProj::K)],
                         sc_va(sc_.norm1_f32_off), sc_va(sc_.k_off), false, 1) ||
              !emit_lora(ll->projs[static_cast<size_t>(solospec::LoraTargetProj::V)],
                         sc_va(sc_.norm1_f32_off), sc_va(sc_.v_off), false, 2)) {
            return false;
          }
        }
        uint64_t topk_va = 0ull;
        if (db.has_dsa_indexer && db.dsa_idx_k_idx >= 0 && base_pos > arch_.dsa_topk) {
          const uint64_t idx_k_cache_va =
              sl.dsa_idx_k_buf.va + static_cast<size_t>(db.dsa_idx_k_idx) * dsa_idx_layer_bytes_;
          const float w_scale = 1.0f / std::sqrt(static_cast<float>(arch_.dsa_head_dim * arch_.dsa_n_heads));
          if (!emit(k_.layernorm, static_cast<uint32_t>(B), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.norm1_f32_off), err) &&
                             kp.push_ptr(db.idx_q_norm_w, err) &&
                             kp.push_ptr(db.idx_q_norm_b, err) &&
                             kp.push_ptr(sc_va(sc_.idx_qnorm_off), err) &&
                             kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                             kp.push<int32_t>(B, err) && kp.push<int32_t>(D, err) &&
                             kp.push<float>(arch_.dsa_norm_eps, err);
                    }) ||
              !emit_quant(sc_va(sc_.idx_qnorm_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                          sc_va(sc_.x_bf16_off), B, D) ||
              !emit_linear(db.idx_q_b, sc_va(sc_.idx_qnorm_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.idx_q_off), B, 0) ||
              !emit_quant(sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                          sc_va(sc_.x_bf16_off), B, D) ||
              !emit_linear(db.idx_proj, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.idx_w_off), B, 0)) {
            return false;
          }
          if (idx_tq4) {
            if (!emit(k_.q_idx_fwht128, static_cast<uint32_t>(B), 1, 1, 128, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.idx_q_off), err) &&
                               kp.push_ptr(sc_va(sc_.idx_q_rot_off), err) &&
                               kp.push<int32_t>(B, err) &&
                               kp.push<int32_t>(arch_.dsa_n_heads, err);
                      })) {
              return false;
            }
          }
          const uint64_t idx_q_for_scores = idx_tq4 ? sc_va(sc_.idx_q_rot_off) : sc_va(sc_.idx_q_off);
          const auto* sc_tile_ki = idx_tq4 ? k_.dsa_scores_tile_tq4 : k_.dsa_scores_tile;
          const size_t row_bytes = static_cast<size_t>(base_pos) * sizeof(float);
          const int32_t tile_rows = std::max<int32_t>(
              1, std::min<int32_t>(B, std::min<int32_t>(kMaxTopkTileRows,
                                                        static_cast<int32_t>(kMaxIdxScoresBytes / row_bytes))));
          for (int32_t toff = 0; toff < B; toff += tile_rows) {
            const int32_t nt = std::min(tile_rows, B - toff);
            if (toff > 0 && !flush_burst()) return false;
            const uint32_t t_groups = std::min<uint32_t>(1024u, static_cast<uint32_t>((base_pos + 7) / 8));
            const uint64_t q_tile_va = idx_q_for_scores + static_cast<size_t>(toff) * static_cast<size_t>(arch_.dsa_n_heads * arch_.dsa_head_dim) * sizeof(float);
            const uint64_t w_tile_va = sc_va(sc_.idx_w_off) + static_cast<size_t>(toff) * static_cast<size_t>(arch_.dsa_n_heads) * sizeof(float);
            const uint64_t sl_tile_va = sc_va(sc_.dsa_topk_seq_lens_off) + static_cast<size_t>(toff) * sizeof(int32_t);
            const uint64_t tk_out_va = sc_va(sc_.idx_topk_off) +
                                       static_cast<size_t>(toff) * static_cast<size_t>(arch_.dsa_topk) * sizeof(int32_t);
            const int32_t idx_rows_per_tile =
                std::max<int32_t>(1, 4096 / (arch_.dsa_n_heads * (idx_tq4 ? 64 : arch_.dsa_head_dim)));
            const uint32_t draft_tile_gy =
                static_cast<uint32_t>((nt + idx_rows_per_tile - 1) / idx_rows_per_tile);
            if (!emit(sc_tile_ki, t_groups, draft_tile_gy, 1, 256, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(q_tile_va, err) &&
                               kp.push_ptr(w_tile_va, err) &&
                               kp.push_ptr(idx_k_cache_va, err) &&
                               kp.push_ptr(idx_scores_buf_.va, err) &&
                               kp.push<int32_t>(nt, err) &&
                               kp.push<int32_t>(base_pos - 1, err) &&
                               kp.push<int32_t>(base_pos, err) &&
                               kp.push<float>(w_scale, err) &&
                               kp.push_ptr(0ull, err) &&
                               kp.push<int32_t>(base_pos, err) && kp.push<int32_t>(arch_.dsa_n_heads, err);
                      }) ||
                !emit_gpu_topk(sl_tile_va, nt, base_pos) ||
                !emit(k_.dsa_topk_emit, 1u, static_cast<uint32_t>(nt), 1, 256, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(idx_scores_buf_.va, err) &&
                               kp.push_ptr(sl_tile_va, err) &&
                               kp.push_ptr(sc_va(sc_.dsa_topk_state_off), err) &&
                               kp.push_ptr(tk_out_va, err) &&
                               kp.push<int32_t>(base_pos, err) &&
                               kp.push<int32_t>(arch_.dsa_topk, err);
                      })) {
              return false;
            }
          }
          topk_va = sc_va(sc_.idx_topk_off);
        }

        uint64_t k_cache_va = 0, v_cache_va = 0;
        layer_kv_va(sl, db.dsa_idx, k_cache_va, v_cache_va);
        const bool tq4 = layer_kv_is_tq4(db.dsa_idx);
        uint64_t q_bidir_va = sc_va(sc_.q_off);
        if (tq4) {
          if (!emit(k_.q_fwht256, static_cast<uint32_t>(arch_.n_heads), static_cast<uint32_t>(B), 1, 64, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.q_off), err) &&
                             kp.push_ptr(sc_va(sc_.q_rot_off), err) &&
                             kp.push<int32_t>(B, err) &&
                             kp.push<int32_t>(arch_.n_heads, err) &&
                             kp.push<int32_t>(0, err);
                    })) {
            return false;
          }
          q_bidir_va = sc_va(sc_.q_rot_off);
        }
        const auto* bidir_ki = tq4 ? k_.mqa_draft_bidir_tq4 : k_.mqa_draft_bidir;
        const uint16_t bidir_bx = tq4 ? 64u : 256u;
        const int32_t qdim = arch_.n_heads * arch_.head_dim;
        if (!emit(bidir_ki, static_cast<uint32_t>(arch_.n_heads), static_cast<uint32_t>(B), 1, bidir_bx, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(q_bidir_va, err) &&
                           kp.push_ptr(k_cache_va, err) &&
                           kp.push_ptr(v_cache_va, err) &&
                           kp.push_ptr(sc_va(sc_.k_off), err) &&
                           kp.push_ptr(sc_va(sc_.v_off), err) &&
                           kp.push_ptr(topk_va, err) &&
                           kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                           kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                           kp.push<int32_t>(base_pos, err) && kp.push<int32_t>(arch_.dsa_topk, err);
                  })) {
          return false;
        }
        if (draft_overlap) {
          if (!emit_linear(db.ffn_gate_inp, sc_va(sc_.norm2_f32_off), sc_va(sc_.x2_qs_off),
                           sc_va(sc_.x2_qd_off), x2_bf16_va, sc_va(sc_.router_logits_off), B, 0, false) ||
              !emit_linear(db.ffn_latent_down, sc_va(sc_.norm2_f32_off), sc_va(sc_.x2_qs_off),
                           sc_va(sc_.x2_qd_off), x2_bf16_va, sc_va(sc_.lat_in_off), B, 0, false)) {
            return false;
          }
        }
        if (!emit_quant(sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                        sc_va(sc_.x_bf16_off), B, qdim) ||
            !emit_linear(db.attn_out, sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off),
                         sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off), B, 0)) {
          return false;
        }
        if (draft_overlap && db.ffn_up_exps.is_fitq2 && db.ffn_down_exps.is_fitq2) {
          const int32_t eff_topk_ov = std::min<int32_t>(
              solospec_config_.draft_shared_experts, std::min<int32_t>(arch_.n_experts, 64));
          if (!emit_nb(k_.router_block_shared, 1, 1, 1, 256, 1, 1,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(sc_va(sc_.router_logits_off), err) &&
                                kp.push_ptr(db.ffn_exp_probs_b, err) &&
                                kp.push_ptr(sc_va(sc_.draft_depth_w_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                                kp.push<int32_t>(eff_topk_ov, err) &&
                                kp.push<float>(solospec_config_.draft_shared_eta, err) &&
                                kp.push<float>(arch_.routed_scale, err);
                       })) {
            return false;
          }
        }
        if (ll && !emit_lora(ll->projs[static_cast<size_t>(solospec::LoraTargetProj::O)],
                             sc_va(sc_.attn_out_off), sc_va(sc_.upd1_off))) {
          return false;
        }
      }

      auto emit_draft_ffn_write_and_next = [&](uint64_t ffn_upd2_va, bool ffn_present) -> bool {
        const uint64_t w_fn = ffn_present ? db.hc_ffn_write : db.hc_attn_write;
        const uint64_t m_fn = ffn_present ? db.hc_ffn_mix : db.hc_attn_mix;
        if (li + 1 < layer_ids.size()) {
          const auto& nb = dev_blocks_[static_cast<size_t>(layer_ids[li + 1])];
          const bool nxt_dual = nb.has_moe && nb.has_shortcut_moe && (nb.hc_moe_read != 0);
          next_draft_preloaded = true;
          return emit(k_.wide_write_read_rms, static_cast<uint32_t>(B), 1, 1, 256, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.streams_off), err) &&
                               kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                               kp.push_ptr(ffn_upd2_va, err) &&
                               kp.push_ptr(w_fn, err) &&
                               kp.push_ptr(m_fn, err) &&
                               kp.push_ptr(nb.hc_attn_read, err) &&
                               kp.push_ptr(nb.attn_norm, err) &&
                               kp.push_ptr(sc_va(sc_.norm1_f32_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                               kp.push_ptr(x1_bf16_va, err) &&
                               kp.push_ptr(nxt_dual ? nb.hc_moe_read : 0ull, err) &&
                               kp.push_ptr(nxt_dual ? nb.ffn_pre_exp_norm : 0ull, err) &&
                               kp.push_ptr(nxt_dual ? sc_va(sc_.norm2_f32_off) : 0ull, err) &&
                               kp.push_ptr(nxt_dual ? sc_va(sc_.x2_qs_off) : 0ull, err) &&
                               kp.push_ptr(nxt_dual ? sc_va(sc_.x2_qd_off) : 0ull, err) &&
                               kp.push_ptr(nxt_dual ? x2_bf16_va : 0ull, err) &&
                               kp.push<int32_t>(B, err) && kp.push<int32_t>(D, err) &&
                               kp.push<int32_t>(S, err) && kp.push<float>(arch_.norm_eps, err);
                      });
        }
        final_draft_head_preloaded = true;
        return emit(k_.wide_write_read_rms, static_cast<uint32_t>(B), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.streams_off), err) &&
                             kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                             kp.push_ptr(ffn_upd2_va, err) &&
                             kp.push_ptr(w_fn, err) &&
                             kp.push_ptr(m_fn, err) &&
                             kp.push_ptr(dev_hc_head_read_, err) &&
                             kp.push_ptr(dev_output_norm_, err) &&
                             kp.push_ptr(sc_va(sc_.norm1_f32_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                             kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                             kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                             kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                             kp.push<int32_t>(B, err) && kp.push<int32_t>(D, err) &&
                             kp.push<int32_t>(S, err) && kp.push<float>(arch_.norm_eps, err);
                    });
      };

      if (db.has_dense_ffn || db.has_moe) {
        if (!emit(k_.wide_write_read_rms, static_cast<uint32_t>(B), 1, 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(sc_va(sc_.streams_off), err) &&
                           kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                           kp.push_ptr(0ull, err) &&
                           kp.push_ptr(db.hc_attn_write, err) &&
                           kp.push_ptr(db.hc_attn_mix, err) &&
                           kp.push_ptr(db.hc_ffn_read, err) &&
                           kp.push_ptr(db.ffn_norm, err) &&
                           kp.push_ptr(sc_va(sc_.norm1_f32_off), err) &&
                           kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                           kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                           kp.push_ptr(0ull, err) &&
                           kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                           kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                           kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                           kp.push<int32_t>(B, err) && kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(S, err) && kp.push<float>(arch_.norm_eps, err);
                  })) {
          return false;
        }
        uint64_t ffn_upd2_va = 0ull;
        if (db.has_dense_ffn) {
          const int32_t H_ffn = db.ffn_up.rows;
          if (!emit_linear(db.ffn_up, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.ffn_h_off), B, 0) ||
              !emit(k_.clamped_relu2, static_cast<uint32_t>(B), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                             kp.push_ptr(0ull, err) &&
                             kp.push<int32_t>(B, err) && kp.push<int32_t>(H_ffn, err) &&
                             kp.push<float>(arch_.clamp_scale, err);
                    }) ||
              !emit_linear(db.ffn_down, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off), B, 0)) {
            return false;
          }
        } else if (draft_overlap) {
          const int32_t H_sh = db.ffn_up_shexp.rows;
          const int32_t L = arch_.moe_latent_dim;
          const int32_t H_exp = arch_.expert_hidden_dim;
          const int32_t eff_topk = std::min<int32_t>(
              solospec_config_.draft_shared_experts, std::min<int32_t>(arch_.n_experts, 64));
          if (db.ffn_up_exps.is_fitq2 && db.ffn_down_exps.is_fitq2) {
            // True Zero-Extra-Barrier Draft Overlap:
            // router_block_shared already ran concurrently with attn_out!
            // prep_act W1 (nb) hides in wide_write_read_rms;
            // block_shared W1 (nb) runs 100% concurrently with ffn_up_shexp (bar);
            // prep_act W2 (nb) hides in clamped_relu2 (bar);
            // block_shared W2 (nb) runs 100% concurrently with ffn_down_shexp (bar)!
            if (!emit_nb(k_.fitq2_prep_act, static_cast<uint32_t>(eff_topk), static_cast<uint32_t>(B), 1, 256, 1, 1,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(db.ffn_up_exps.fm2e_va, err) &&
                                  kp.push_ptr(sc_va(sc_.lat_in_off), err) &&
                                  kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                  kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                  kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                  kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                                  kp.push<int32_t>(L, err) && kp.push<int32_t>(1, err);
                         }) ||
                !emit_linear(db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                             sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.ffn_h_off), B, 0, true) ||
                !emit_nb(k_.fitq2_moe_block_shared, static_cast<uint32_t>((H_exp + 63) / 64),
                         static_cast<uint32_t>(eff_topk), 1, 128, 1, 1,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(db.ffn_up_exps.fm2e_va, err) &&
                                  kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                  kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                  kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                  kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                  kp.push_ptr(0ull, err) &&
                                  kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                                  kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(L, err) &&
                                  kp.push<float>(arch_.clamp_scale, err);
                         }) ||
                !emit(k_.clamped_relu2, static_cast<uint32_t>(B), 1, 1, 256, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                               kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                               kp.push_ptr(x1_bf16_va, err) &&
                               kp.push<int32_t>(B, err) && kp.push<int32_t>(H_sh, err) &&
                               kp.push<float>(arch_.clamp_scale, err);
                      }) ||
                !emit_nb(k_.fitq2_prep_act, static_cast<uint32_t>(eff_topk), static_cast<uint32_t>(B), 1, 256, 1, 1,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(db.ffn_down_exps.fm2e_va, err) &&
                                  kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                  kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                  kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                  kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                  kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                                  kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(0, err);
                         }) ||
                !emit_linear(db.ffn_down_shexp, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off),
                             sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off), B, 0, true) ||
                !emit_nb(k_.fitq2_moe_block_shared, static_cast<uint32_t>((L + 63) / 64),
                         static_cast<uint32_t>(eff_topk), 1, 128, 1, 1,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(db.ffn_down_exps.fm2e_va, err) &&
                                  kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                  kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                  kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                  kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                  kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                                  kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                                  kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err) &&
                                  kp.push<float>(0.0f, err);
                         }) ||
                !emit(k_.moe_reduce_rmsnorm, static_cast<uint32_t>(B), 1, 1, 256, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                               kp.push_ptr(db.ffn_routed_norm, err) &&
                               kp.push_ptr(sc_va(sc_.lat_out_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                               kp.push_ptr(x1_bf16_va, err) &&
                               kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                               kp.push<int32_t>(L, err) && kp.push<float>(arch_.norm_eps, err);
                      }) ||
                !emit_linear(db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x_qs_off),
                             sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd2_off), B, 0)) {
              return false;
            }
          } else if (!emit_nb(k_.router_block_shared, 1, 1, 1, 256, 1, 1,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(sc_va(sc_.router_logits_off), err) &&
                                kp.push_ptr(db.ffn_exp_probs_b, err) &&
                                kp.push_ptr(sc_va(sc_.draft_depth_w_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                                kp.push<int32_t>(eff_topk, err) &&
                                kp.push<float>(solospec_config_.draft_shared_eta, err) &&
                                kp.push<float>(arch_.routed_scale, err);
                       }) ||
              !emit_impl(k_.quant_x, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, false,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(sc_va(sc_.lat_in_off), err) &&
                                  kp.push_ptr(sc_va(sc_.lat_in_qs_off), err) &&
                                  kp.push_ptr(sc_va(sc_.lat_in_qd_off), err) &&
                                  kp.push_ptr(0ull, err) &&
                                  kp.push<int32_t>(B, err) && kp.push<int32_t>(L, err);
                         }) ||
              !emit_linear(db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.ffn_h_off), B, 0, true) ||
              !emit_nb(k_.moe_w1_block_shared, static_cast<uint32_t>((H_exp + 63) / 64),
                       static_cast<uint32_t>(eff_topk), 1, 128, 1, 1,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(db.ffn_up_exps.qs_va, err) &&
                                kp.push_ptr(db.ffn_up_exps.sc_va, err) &&
                                kp.push<uint64_t>(db.ffn_up_exps.qs_exp_stride, err) &&
                                kp.push<uint64_t>(db.ffn_up_exps.sc_exp_stride, err) &&
                                kp.push<int32_t>(db.ffn_up_exps.sc_row_stride, err) &&
                                kp.push_ptr(sc_va(sc_.lat_in_qs_off), err) &&
                                kp.push_ptr(sc_va(sc_.lat_in_qd_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                kp.push_ptr(sc_va(sc_.moe_act_d_off), err) &&
                                kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                                kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(L, err) &&
                                kp.push<float>(arch_.clamp_scale, err);
                       }) ||
              !emit(k_.clamped_relu2, static_cast<uint32_t>(B), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                             kp.push_ptr(0ull, err) &&
                             kp.push<int32_t>(B, err) && kp.push<int32_t>(H_sh, err) &&
                             kp.push<float>(arch_.clamp_scale, err);
                    }) ||
              !emit_linear(db.ffn_down_shexp, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off), B, 0, true) ||
              !emit_nb(k_.moe_w2_block_shared, static_cast<uint32_t>((L + 63) / 64),
                       static_cast<uint32_t>(eff_topk), 1, 128, 1, 1,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(db.ffn_down_exps.qs_va, err) &&
                                kp.push_ptr(db.ffn_down_exps.sc_va, err) &&
                                kp.push<uint64_t>(db.ffn_down_exps.qs_exp_stride, err) &&
                                kp.push<uint64_t>(db.ffn_down_exps.sc_exp_stride, err) &&
                                kp.push<int32_t>(db.ffn_down_exps.sc_row_stride, err) &&
                                kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                kp.push_ptr(sc_va(sc_.moe_act_d_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                                kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                                kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err);
                       }) ||
              !emit(k_.moe_reduce_rmsnorm, static_cast<uint32_t>(B), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                             kp.push_ptr(db.ffn_routed_norm, err) &&
                             kp.push_ptr(sc_va(sc_.lat_out_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                             kp.push_ptr(0ull, err) &&
                             kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                             kp.push<int32_t>(L, err) && kp.push<float>(arch_.norm_eps, err);
                    }) ||
              !emit_linear(db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd2_off), B, 0)) {
            return false;
          }
          ffn_upd2_va = sc_va(sc_.upd2_off);
        } else {
          const int32_t H_sh = db.ffn_up_shexp.rows;
          const uint64_t r_f32 = dual_shortcut ? sc_va(sc_.norm2_f32_off) : sc_va(sc_.norm1_f32_off);
          const uint64_t r_qs = dual_shortcut ? sc_va(sc_.x2_qs_off) : sc_va(sc_.x_qs_off);
          const uint64_t r_qd = dual_shortcut ? sc_va(sc_.x2_qd_off) : sc_va(sc_.x_qd_off);
          const uint64_t r_bf = dual_shortcut ? sc_va(sc_.x2_bf16_off) : sc_va(sc_.x_bf16_off);
          const int32_t L = arch_.moe_latent_dim;
          const int32_t H_exp = arch_.expert_hidden_dim;
          const int32_t eff_topk =
              (solospec_config_.draft_shared_experts > 0)
                  ? std::min<int32_t>(solospec_config_.draft_shared_experts, std::min<int32_t>(arch_.n_experts, 64))
                  : arch_.top_k;
          if (!emit_linear(db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.ffn_h_off), B, 0, true) ||
              !emit_linear(db.ffn_gate_inp, r_f32, r_qs, r_qd, r_bf, sc_va(sc_.router_logits_off), B, 0, false) ||
              !emit_linear(db.ffn_latent_down, r_f32, r_qs, r_qd, r_bf, sc_va(sc_.lat_in_off), B, 0, false) ||
              !emit(k_.clamped_relu2, static_cast<uint32_t>(B), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                             kp.push_ptr(0ull, err) &&
                             kp.push<int32_t>(B, err) && kp.push<int32_t>(H_sh, err) &&
                             kp.push<float>(arch_.clamp_scale, err);
                    })) {
            return false;
          }
          if (solospec_config_.draft_shared_experts > 0) {
            if (!emit_nb(k_.router_block_shared, 1, 1, 1, 256, 1, 1,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(sc_va(sc_.router_logits_off), err) &&
                                  kp.push_ptr(db.ffn_exp_probs_b, err) &&
                                  kp.push_ptr(sc_va(sc_.draft_depth_w_off), err) &&
                                  kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                  kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                  kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                                  kp.push<int32_t>(eff_topk, err) &&
                                  kp.push<float>(solospec_config_.draft_shared_eta, err) &&
                                  kp.push<float>(arch_.routed_scale, err);
                         })) {
              return false;
            }
          } else {
            if (!emit_nb(k_.router_topk, static_cast<uint32_t>(B), 1, 1, 256, 1, 1,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(sc_va(sc_.router_logits_off), err) &&
                                  kp.push_ptr(db.ffn_exp_probs_b, err) &&
                                  kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                  kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                  kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                                  kp.push<int32_t>(eff_topk, err) &&
                                  kp.push<float>(arch_.routed_scale, err) &&
                                  kp.push<int32_t>(arch_.router_bias_in_score_space ? 1 : 0, err);
                         })) {
              return false;
            }
          }
          if (!emit_linear(db.ffn_down_shexp, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off), B, 0, true)) {
            return false;
          }
          if (db.ffn_up_exps.is_fitq2 && db.ffn_down_exps.is_fitq2) {
            if (!emit_nb(k_.fitq2_prep_act, static_cast<uint32_t>(eff_topk), static_cast<uint32_t>(B), 1, 256, 1, 1,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(db.ffn_up_exps.fm2e_va, err) &&
                                  kp.push_ptr(sc_va(sc_.lat_in_off), err) &&
                                  kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                  kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                  kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                  kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                                  kp.push<int32_t>(L, err) && kp.push<int32_t>(1, err);
                         })) {
              return false;
            }
            if (solospec_config_.draft_shared_experts > 0 && B >= 4 && k_.fitq2_moe_block_shared != nullptr) {
              if (!emit(k_.fitq2_moe_block_shared, static_cast<uint32_t>((H_exp + 63) / 64),
                        static_cast<uint32_t>(eff_topk), 1, 128, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(db.ffn_up_exps.fm2e_va, err) &&
                                 kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                 kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                 kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                 kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                 kp.push_ptr(0ull, err) &&
                                 kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                                 kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(L, err) &&
                                 kp.push<float>(arch_.clamp_scale, err);
                        }) ||
                  !emit(k_.fitq2_prep_act, static_cast<uint32_t>(eff_topk), static_cast<uint32_t>(B), 1, 256, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(db.ffn_down_exps.fm2e_va, err) &&
                                 kp.push_ptr(0ull, err) &&
                                 kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                 kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                 kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                 kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                 kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                                 kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(0, err);
                        }) ||
                  !emit(k_.fitq2_moe_block_shared, static_cast<uint32_t>((L + 63) / 64),
                        static_cast<uint32_t>(eff_topk), 1, 128, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(db.ffn_down_exps.fm2e_va, err) &&
                                 kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                 kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                 kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                 kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                 kp.push_ptr(0ull, err) &&
                                 kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                                 kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                                 kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err) &&
                                 kp.push<float>(0.0f, err);
                        })) {
                return false;
              }
            } else if (B >= 8) {
              if (!emit_nb(k_.moe_group_sort, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                           kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                           kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                           kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                           kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                           kp.push_ptr(sc_va(sc_.moe_gw_off), err) &&
                           kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                           kp.push<int32_t>(eff_topk, err);
                  }) ||
                  !emit(k_.fitq2_moe_grouped, static_cast<uint32_t>((H_exp + 63) / 64),
                        static_cast<uint32_t>(arch_.n_experts), 1, 128, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(db.ffn_up_exps.fm2e_va, err) &&
                                 kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                 kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_gw_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                 kp.push_ptr(0ull, err) &&
                                 kp.push<int32_t>(eff_topk, err) &&
                                 kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(L, err) &&
                                 kp.push<float>(arch_.clamp_scale, err);
                        }) ||
                  !emit(k_.fitq2_prep_act, static_cast<uint32_t>(eff_topk), static_cast<uint32_t>(B), 1, 256, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(db.ffn_down_exps.fm2e_va, err) &&
                                 kp.push_ptr(0ull, err) &&
                                 kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                 kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                 kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                 kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                 kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                                 kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(0, err);
                        }) ||
                  !emit(k_.fitq2_moe_grouped, static_cast<uint32_t>((L + 63) / 64),
                        static_cast<uint32_t>(arch_.n_experts), 1, 128, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(db.ffn_down_exps.fm2e_va, err) &&
                                 kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                 kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_gw_off), err) &&
                                 kp.push_ptr(0ull, err) &&
                                 kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                                 kp.push<int32_t>(eff_topk, err) &&
                                 kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err) &&
                                 kp.push<float>(0.0f, err);
                        })) {
                return false;
              }
            } else {
              if (!emit(k_.fitq2_moe_w1, static_cast<uint32_t>((H_exp + 31) / 32),
                        static_cast<uint32_t>(eff_topk), static_cast<uint32_t>(B), 192, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(db.ffn_up_exps.fm2e_va, err) &&
                                 kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                 kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                 kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                 kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                                 kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(L, err) &&
                                 kp.push<float>(arch_.clamp_scale, err);
                        }) ||
                  !emit(k_.fitq2_prep_act, static_cast<uint32_t>(eff_topk), static_cast<uint32_t>(B), 1, 256, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(db.ffn_down_exps.fm2e_va, err) &&
                                 kp.push_ptr(0ull, err) &&
                                 kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                 kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                 kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                 kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                 kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                                 kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(0, err);
                        }) ||
                  !emit(k_.fitq2_moe_w2, static_cast<uint32_t>((L + 31) / 32),
                        static_cast<uint32_t>(eff_topk), static_cast<uint32_t>(B), 256, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(db.ffn_down_exps.fm2e_va, err) &&
                                 kp.push_ptr(sc_va(sc_.fitq2_rot_off), err) &&
                                 kp.push_ptr(sc_va(sc_.fitq2_sum_off), err) &&
                                 kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                 kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                 kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                                 kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                                 kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err);
                        })) {
                return false;
              }
            }
          } else if (solospec_config_.draft_shared_experts > 0 && B >= 4 && (L & 31) == 0 && (H_exp & 31) == 0 &&
              k_.moe_w1_block_shared != nullptr && k_.moe_w2_block_shared != nullptr) {
            if (!emit_quant(sc_va(sc_.lat_in_off), sc_va(sc_.lat_in_qs_off),
                            sc_va(sc_.lat_in_qd_off), 0ull, B, L) ||
                !emit(k_.moe_w1_block_shared, static_cast<uint32_t>((H_exp + 63) / 64),
                      static_cast<uint32_t>(eff_topk), 1, 128, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(db.ffn_up_exps.qs_va, err) &&
                               kp.push_ptr(db.ffn_up_exps.sc_va, err) &&
                               kp.push<uint64_t>(db.ffn_up_exps.qs_exp_stride, err) &&
                               kp.push<uint64_t>(db.ffn_up_exps.sc_exp_stride, err) &&
                               kp.push<int32_t>(db.ffn_up_exps.sc_row_stride, err) &&
                               kp.push_ptr(sc_va(sc_.lat_in_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.lat_in_qd_off), err) &&
                               kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_act_d_off), err) &&
                               kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                               kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(L, err) &&
                               kp.push<float>(arch_.clamp_scale, err);
                      }) ||
                !emit(k_.moe_w2_block_shared, static_cast<uint32_t>((L + 63) / 64),
                      static_cast<uint32_t>(eff_topk), 1, 128, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(db.ffn_down_exps.qs_va, err) &&
                               kp.push_ptr(db.ffn_down_exps.sc_va, err) &&
                               kp.push<uint64_t>(db.ffn_down_exps.qs_exp_stride, err) &&
                               kp.push<uint64_t>(db.ffn_down_exps.sc_exp_stride, err) &&
                               kp.push<int32_t>(db.ffn_down_exps.sc_row_stride, err) &&
                               kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_act_d_off), err) &&
                               kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                               kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                               kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                               kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err);
                      })) {
              return false;
            }
          } else if (B >= 8 && (L & 31) == 0 && (H_exp & 31) == 0 && arch_.n_experts <= 512) {
            if (!emit_nb(k_.moe_group_sort, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                         kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                         kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                         kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                         kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                         kp.push_ptr(sc_va(sc_.moe_gw_off), err) &&
                         kp.push<int32_t>(B, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                         kp.push<int32_t>(eff_topk, err);
                }) ||
                !emit_quant(sc_va(sc_.lat_in_off), sc_va(sc_.lat_in_qs_off),
                            sc_va(sc_.lat_in_qd_off), 0ull, B, L) ||
                !emit(k_.moe_w1_iu8_grouped, static_cast<uint32_t>((H_exp + 63) / 64),
                      static_cast<uint32_t>(arch_.n_experts), 1, 128, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(db.ffn_up_exps.qs_va, err) &&
                               kp.push_ptr(db.ffn_up_exps.sc_va, err) &&
                               kp.push<uint64_t>(db.ffn_up_exps.qs_exp_stride, err) &&
                               kp.push<uint64_t>(db.ffn_up_exps.sc_exp_stride, err) &&
                               kp.push<int32_t>(db.ffn_up_exps.sc_row_stride, err) &&
                               kp.push_ptr(sc_va(sc_.lat_in_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.lat_in_qd_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_act_d_off), err) &&
                               kp.push<int32_t>(eff_topk, err) &&
                               kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(L, err) &&
                               kp.push<float>(arch_.clamp_scale, err);
                      }) ||
                !emit(k_.moe_w2_iu8_grouped, static_cast<uint32_t>((L + 63) / 64),
                      static_cast<uint32_t>(arch_.n_experts), 1, 128, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(db.ffn_down_exps.qs_va, err) &&
                               kp.push_ptr(db.ffn_down_exps.sc_va, err) &&
                               kp.push<uint64_t>(db.ffn_down_exps.qs_exp_stride, err) &&
                               kp.push<uint64_t>(db.ffn_down_exps.sc_exp_stride, err) &&
                               kp.push<int32_t>(db.ffn_down_exps.sc_row_stride, err) &&
                               kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_act_d_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_gw_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                               kp.push<int32_t>(eff_topk, err) &&
                               kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err);
                      })) {
              return false;
            }
          } else {
            if (!emit_nb(k_.moe_w1, static_cast<uint32_t>((H_exp + 31) / 32),
                         static_cast<uint32_t>(eff_topk), static_cast<uint32_t>(B), 128, 1, 1,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(db.ffn_up_exps.qs_va, err) &&
                                  kp.push_ptr(db.ffn_up_exps.sc_va, err) &&
                                  kp.push<uint64_t>(db.ffn_up_exps.qs_exp_stride, err) &&
                                  kp.push<uint64_t>(db.ffn_up_exps.sc_exp_stride, err) &&
                                  kp.push<int32_t>(db.ffn_up_exps.sc_row_stride, err) &&
                                  kp.push_ptr(sc_va(sc_.lat_in_off), err) &&
                                  kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                  kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                                  kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(L, err) &&
                                  kp.push<float>(arch_.clamp_scale, err);
                         }) ||
                !emit(k_.moe_w2, static_cast<uint32_t>((L + 7) / 8),
                      static_cast<uint32_t>(eff_topk), static_cast<uint32_t>(B), 128, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(db.ffn_down_exps.qs_va, err) &&
                               kp.push_ptr(db.ffn_down_exps.sc_va, err) &&
                               kp.push<uint64_t>(db.ffn_down_exps.qs_exp_stride, err) &&
                               kp.push<uint64_t>(db.ffn_down_exps.sc_exp_stride, err) &&
                               kp.push<int32_t>(db.ffn_down_exps.sc_row_stride, err) &&
                               kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                               kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                               kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                               kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                               kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err);
                      })) {
              return false;
            }
          }
          if (!emit(k_.moe_reduce_rmsnorm, static_cast<uint32_t>(B), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                             kp.push_ptr(db.ffn_routed_norm, err) &&
                             kp.push_ptr(sc_va(sc_.lat_out_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                             kp.push_ptr(0ull, err) &&
                             kp.push<int32_t>(B, err) && kp.push<int32_t>(eff_topk, err) &&
                             kp.push<int32_t>(L, err) && kp.push<float>(arch_.norm_eps, err);
                    }) ||
              !emit_linear(db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd2_off), B, 0)) {
            return false;
          }
          ffn_upd2_va = sc_va(sc_.upd2_off);
        }
        if (!emit_draft_ffn_write_and_next(ffn_upd2_va, true)) return false;
      } else {
        if (!emit_draft_ffn_write_and_next(0ull, false)) return false;
      }
    }

    if (!final_draft_head_preloaded) {
      if (!emit(k_.wide_read_rms, static_cast<uint32_t>(B), 1, 1, 256, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(sc_va(sc_.streams_off), err) &&
                         kp.push_ptr(dev_hc_head_read_, err) &&
                         kp.push_ptr(dev_output_norm_, err) &&
                         kp.push_ptr(sc_va(sc_.norm1_f32_off), err) &&
                         kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                         kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                         kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                         kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                         kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                         kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                         kp.push<int32_t>(B, err) && kp.push<int32_t>(D, err) &&
                         kp.push<int32_t>(S, err) && kp.push<float>(arch_.norm_eps, err);
                })) {
        return false;
      }
    }
    if (!emit_linear(dev_output_w_, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                     sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), logits_buf_.va, B, 0) ||
        !flush_burst()) {
      return false;
    }
    std::atomic_thread_fence(std::memory_order_acquire);

    out_block_logits.resize(static_cast<size_t>(B) * static_cast<size_t>(arch_.vocab_size));
    std::memcpy(out_block_logits.data(), logits_buf_.cpu_ptr,
                static_cast<size_t>(B) * static_cast<size_t>(arch_.vocab_size) * sizeof(float));
    if (out_all_h) {
      const float* hptr = reinterpret_cast<const float*>(scratch_buf_.cpu_bytes() + sc_.norm1_f32_off);
      out_all_h->assign(hptr, hptr + static_cast<size_t>(B) * D);
    }
    return true;
  }

  struct ScratchOffsets {
    size_t tok_off = 0, streams_off = 0;
    size_t norm1_f32_off = 0, x_qs_off = 0, x_qd_off = 0, x_bf16_off = 0;
    size_t norm2_f32_off = 0, x2_qs_off = 0, x2_qd_off = 0, x2_bf16_off = 0;
    size_t q_off = 0, q_rot_off = 0, k_off = 0, v_off = 0, decay_off = 0, beta_off = 0, gate_off = 0;
    size_t attn_out_off = 0, upd1_off = 0, upd2_off = 0;
    size_t ffn_h_off = 0, router_logits_off = 0, topk_ids_off = 0, topk_w_off = 0;
    size_t lat_in_off = 0, lat_in_qs_off = 0, lat_in_qd_off = 0;
    size_t moe_act_off = 0, moe_act_d_off = 0, moe_lat_part_off = 0, lat_out_off = 0;
    size_t fitq2_rot_off = 0, fitq2_sum_off = 0;
    size_t fitq2_dense_rot_off = 0, fitq2_dense_sum_off = 0;
    size_t moe_goff_off = 0, moe_gactive_off = 0, moe_gm_off = 0, moe_gslot_off = 0, moe_gw_off = 0;
    size_t idx_qnorm_off = 0, idx_q_off = 0, idx_q_rot_off = 0, idx_k_off = 0, idx_w_off = 0;
    size_t idx_topk_off = 0;
    size_t dsa_topk_seq_lens_off = 0, dsa_topk_state_off = 0, dsa_topk_hist_off = 0;
    size_t flash_part_m_off = 0, flash_part_l_off = 0, flash_part_o_off = 0;
    size_t tree_parent_off = 0, tree_ancestry_off = 0, draft_depth_w_off = 0, lora_tmp_off = 0;
    size_t slot_conv_ptrs_off = 0, slot_ssm_ptrs_off = 0;
    size_t slot_k_ptrs_off = 0, slot_v_ptrs_off = 0, slot_idx_k_ptrs_off = 0;
    size_t slot_pos_arr_off = 0, slot_topk_row_arr_off = 0;
    size_t slot_sparse_ids_off = 0, slot_sparse_seq_lens_off = 0;
    size_t trunk_last_h_off = 0, mtp_last_h_off = 0, mtp_saved_h_off = 0, mtp_cat_off = 0, mtp_res_off = 0;
    size_t argmax_off = 0, mtp_chain_toks_off = 0;
    size_t mtp_conf_stop_off = 0, mtp_stop_flag_off = 0, mtp_valid_count_off = 0;
    size_t minp_deltas_off = 0, minp_cnt_off = 0, minp_ovf_off = 0, minp_max_off = 0;
    size_t minp_ids_off = 0, minp_logits_off = 0;
  };

  size_t moe_act_bytes_ = 0;
  size_t multi_slots_ptr_cap_ = 0;
  size_t mtp_feed_rows_cap_ = 0;
  int32_t slots_trace_cap_b_ = 0;
  int32_t slots_trace_cap_wm1_ = 0;

  std::unique_ptr<catalyst::KfdRuntime> kfd_;
  catalyst::HsacoModule hsaco_{};
  KernelTable k_{};
  std::vector<catalyst::KfdBuffer> weight_slabs_;
  uint64_t dev_token_embd_ = 0, dev_hc_head_read_ = 0, dev_output_norm_ = 0;
  const uint8_t* host_token_embd_ = nullptr;
  int32_t embed_fmt_ = 0;
  DevMatrix dev_output_w_{};
  DevMatrix dev_output_w_q8_{};
  uint64_t dev_mtp_d2t_va_ = 0;
  std::vector<DevBlock> dev_blocks_;
  std::deque<SlotState> slots_;
  catalyst::KfdBuffer gdp_ssm_trace_buf_{}, gdp_conv_trace_buf_{};
  catalyst::KfdBuffer gdp_solo_ssm_trace_bf16_buf_{}, gdp_solo_conv_trace_buf_{};
  catalyst::KfdBuffer slots_trace_ssm_buf_{}, slots_trace_conv_buf_{}, slots_keep_buf_{};
  catalyst::KfdBuffer sl_weights_buf_{}, sl_scratch_buf_{};
  lm_head_sl::BitPlaneLayout sl_layout_{};
  bool sl_ready_ = false;
  int32_t sl_k1_ = kLmHeadDefaultShortlistK1;
  int32_t sl_k2_ = kLmHeadDefaultShortlistK;
  int32_t sl_id_stride_ = kLmHeadDefaultShortlistK + kLmHeadMaxForceIds;
  size_t sl_scores_off_ = 0, sl_scores_k1_off_ = 0, sl_cand1_off_ = 0;
  size_t sl_out_ids_off_ = 0, sl_out_logits_off_ = 0, sl_out_cnt_off_ = 0, sl_out_margin_off_ = 0;
  catalyst::KfdBuffer solospec_lora_slab_{};
  catalyst::KfdBuffer mtp_lora_slab_{};
  catalyst::KfdBuffer mtp_override_slab_{};
  DevLoraLayer mtp_lora_layer_{};
  DevBlock orig_mtp_block_{};
  bool orig_mtp_block_saved_ = false;
  std::vector<DevLoraLayer> dev_lora_layers_;
  catalyst::KfdBuffer vis_weights_slab_{}, vis_scratch_slab_{};
  catalyst::KfdBuffer vis_scatter_buf_{}, vis_scatter_rows_buf_{};
  pixtral_vision::PixtralWeightsLayout vis_weights_{};
  pixtral_vision::PixtralScratchLayout vis_scratch_layout_{};
  bool vis_loaded_ = false;
  int32_t vis_max_image_tokens_ = 1024;
  catalyst::KfdBuffer idx_scores_buf_{};

 public:
  [[nodiscard]] bool has_vision() const noexcept { return vis_loaded_; }
  [[nodiscard]] size_t vision_weights_bytes() const noexcept {
    return vis_loaded_ ? vis_weights_.total_bytes : 0u;
  }
  [[nodiscard]] int32_t vision_max_image_tokens() const noexcept { return vis_max_image_tokens_; }

  bool load_vision_model(const std::filesystem::path& path, int32_t max_image_tokens, std::string& err) {
    if (!model_loaded_) {
      err = "NemoChonkAqlEngine: load_model must run before load_vision_model";
      return false;
    }
    if (!k_.vis_bf16_wmma64 || !k_.vis_rope2d_f32 || !k_.vis_rmsnorm_bf16 ||
        !k_.vis_attn_hd128_f32 || !k_.vis_swiglu_bf16 || !k_.vis_gelu_tanh_bf16 ||
        !k_.vis_patch_merge_bf16 || !k_.vis_scatter_streams) {
      err = "NemoChonkAqlEngine: HSACO missing Pixtral vision kernels (k_pixtral_* / k_muse_vis_* / k_nc_scatter_embeds_streams_f32)";
      return false;
    }
    const int32_t eff_max_tokens = std::clamp<int32_t>(max_image_tokens, 64, 4096);
    pixtral_vision::PixtralWeightsLayout next{};
    catalyst::KfdBuffer next_slab{};
    const bool ok = pixtral_vision::load_pixtral_weights_to_slab(
        path, next,
        [&](size_t bytes, uint64_t& base_va, std::string& aerr) -> bool {
          if (!kfd_->alloc_coherent_uma(std::max<size_t>(4096u, bytes), 2ull << 20, next_slab, aerr)) {
            return false;
          }
          base_va = next_slab.va;
          return true;
        },
        [&](size_t off, const void* src, size_t bytes, std::string&) -> bool {
          std::memcpy(next_slab.cpu_bytes() + off, src, bytes);
          return true;
        },
        err);
    if (!ok) {
      kfd_->free_buffer(next_slab);
      return false;
    }
    if (next.cfg.text_hidden_size != arch_.dim) {
      kfd_->free_buffer(next_slab);
      err = "NemoChonkAqlEngine: Pixtral text_hidden_size mismatch with loaded GGUF";
      return false;
    }
    const int32_t cap_patches = std::max<int32_t>(1024, eff_max_tokens * next.cfg.merge_area());
    const auto sc_layout = pixtral_vision::PixtralScratchLayout::Build(cap_patches, next.cfg);
    catalyst::KfdBuffer next_scratch{};
    if (!kfd_->alloc_coherent_uma(sc_layout.total_bytes, 2ull << 20, next_scratch, err)) {
      kfd_->free_buffer(next_slab);
      return false;
    }
    std::atomic_thread_fence(std::memory_order_release);
    kfd_->free_buffer(vis_weights_slab_);
    kfd_->free_buffer(vis_scratch_slab_);
    vis_weights_slab_ = std::move(next_slab);
    vis_scratch_slab_ = std::move(next_scratch);
    vis_weights_ = std::move(next);
    vis_scratch_layout_ = sc_layout;
    vis_max_image_tokens_ = eff_max_tokens;
    vis_loaded_ = true;
    return true;
  }

  bool encode_vision_images(
      std::span<const pixtral_vision::PreprocessedPixtralImage> images,
      std::vector<float>& out_embeds_f32,
      double& out_encode_ms,
      std::string& err) {
    out_embeds_f32.clear();
    out_encode_ms = 0.0;
    if (!vis_loaded_) {
      err = "NemoChonkAqlEngine: vision model not loaded";
      return false;
    }
    if (images.empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const auto& cfg = vis_weights_.cfg;
    const auto& sc = vis_scratch_layout_;
    const int32_t D = cfg.hidden_size;
    const int32_t F = cfg.intermediate_size;
    const int32_t H = cfg.num_heads;
    const int32_t hd = cfg.head_dim;
    const int32_t TD = cfg.text_hidden_size;
    const int32_t pdim = cfg.patch_dim();
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    auto sva = [&](size_t off) -> uint64_t { return vis_scratch_slab_.va + off; };

    size_t total_merged = 0;
    for (const auto& img : images) total_merged += static_cast<size_t>(img.num_merged_tokens);
    out_embeds_f32.reserve(total_merged * static_cast<size_t>(TD));

    uint8_t* ka_host = kernarg_buf_.cpu_bytes();
    const uint64_t ka_va = kernarg_buf_.va;
    const size_t ka_cap = kernarg_buf_.size;
    const auto hctx = kfd_->hidden_kernarg_context();
    std::vector<catalyst::AqlKernelDispatchPacket> pkts;
    pkts.reserve(512);
    size_t ka_off = 0;

    auto flush = [&]() -> bool {
      if (pkts.empty()) return true;
      if (!kfd_->submit_raw_burst(pkts, /*wait_completion=*/true, err)) return false;
      pkts.clear();
      ka_off = 0;
      return true;
    };
    auto emit = [&](const catalyst::AqlKernelInfo* ki,
                    uint32_t gx, uint32_t gy, uint32_t gz,
                    uint16_t bx, uint16_t by, uint16_t bz,
                    auto&& pack_fn) -> bool {
      const size_t align = std::max<size_t>(16u, ki->kernarg_segment_align);
      ka_off = align_up(ka_off, align);
      if (ka_off + ki->kernarg_segment_size > ka_cap) {
        if (!flush()) return false;
        ka_off = align_up(ka_off, align);
      }
      catalyst::KernargPacker kp(*ki, std::span<uint8_t>(ka_host + ka_off, ki->kernarg_segment_size));
      if (!pack_fn(kp)) return false;
      if (!kp.finalize(gx, gy, gz, bx, by, bz, err, hctx)) return false;
      catalyst::AqlKernelDispatchPacket pkt{};
      if (!kfd_->make_dispatch_packet(hsaco_, *ki, ka_va + ka_off, gx, gy, gz, bx, by, bz, pkt, err)) {
        return false;
      }
      pkts.push_back(pkt);
      ka_off += ki->kernarg_segment_size;
      return true;
    };
    auto emit_gemm = [&](uint64_t x_bf16, uint64_t w_bf16, uint64_t out_f32, uint64_t out_bf16,
                         int32_t M, int32_t N, int32_t K, int32_t add_res) -> bool {
      return emit(k_.vis_bf16_wmma64,
                  static_cast<uint32_t>((N + 63) / 64), static_cast<uint32_t>((M + 63) / 64), 1,
                  128, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(x_bf16, err) && kp.push_ptr(w_bf16, err) &&
                           kp.push_ptr(0ull, err) && kp.push_ptr(out_f32, err) &&
                           kp.push_ptr(out_bf16, err) && kp.push<int32_t>(M, err) &&
                           kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                           kp.push<int32_t>(add_res, err) && kp.push<int32_t>(0, err);
                  });
    };
    auto emit_rmsnorm = [&](uint64_t in_f32, uint64_t norm_w, uint64_t out_bf16,
                            int32_t S, int32_t dim, float eps, int32_t write_in_f32) -> bool {
      return emit(k_.vis_rmsnorm_bf16, static_cast<uint32_t>(S), 1, 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(in_f32, err) && kp.push_ptr(0ull, err) &&
                           kp.push_ptr(norm_w, err) && kp.push_ptr(out_bf16, err) &&
                           kp.push<int32_t>(S, err) && kp.push<int32_t>(dim, err) &&
                           kp.push<float>(eps, err) && kp.push<int32_t>(write_in_f32, err);
                  });
    };

    std::vector<float> rope_cos, rope_sin;
    for (const auto& img : images) {
      const int32_t S = img.num_patches;
      const int32_t N = img.num_merged_tokens;
      if (S <= 0 || N <= 0 || S > sc.cap_patches) {
        err = "NemoChonkAqlEngine: image patch count exceeds vision scratch capacity";
        return false;
      }
      if (img.pixel_values_bf16.size() != static_cast<size_t>(S) * static_cast<size_t>(pdim)) {
        err = "NemoChonkAqlEngine: image pixel_values_bf16 size mismatch";
        return false;
      }
      pixtral_vision::build_pixtral_rope_tables(img.grid_h, img.grid_w, cfg, rope_cos, rope_sin);
      const auto merge_idx = pixtral_vision::build_pixtral_patch_merge_src_indices(
          img.grid_h, img.grid_w, cfg.spatial_merge_size);

      uint8_t* sb = vis_scratch_slab_.cpu_bytes();
      std::memcpy(sb + sc.pixel_bf16_off, img.pixel_values_bf16.data(),
                  img.pixel_values_bf16.size() * sizeof(uint16_t));
      std::memcpy(sb + sc.merge_src_idx_off, merge_idx.data(), merge_idx.size() * sizeof(int32_t));
      std::memcpy(sb + sc.rope_cos_off, rope_cos.data(), rope_cos.size() * sizeof(float));
      std::memcpy(sb + sc.rope_sin_off, rope_sin.data(), rope_sin.size() * sizeof(float));
      std::atomic_thread_fence(std::memory_order_release);

      // 1. patch_conv -> in-place ln_pre (residual entering layer 0 is ln_pre(patch_conv(x)))
      if (!emit_gemm(sva(sc.pixel_bf16_off), vis_weights_.patch_conv_w,
                     sva(sc.hidden_f32_off), 0ull, S, D, pdim, 0) ||
          !emit_rmsnorm(sva(sc.hidden_f32_off), vis_weights_.ln_pre_w,
                        0ull, S, D, cfg.norm_eps, /*write_in_f32=*/1)) {
        return false;
      }

      // 2. 30 Pixtral ViT layers (bidirectional attention + 2D RoPE + SwiGLU)
      for (int32_t l = 0; l < cfg.num_layers; ++l) {
        const auto& lp = vis_weights_.layers[static_cast<size_t>(l)];
        if (!emit_rmsnorm(sva(sc.hidden_f32_off), lp.attn_norm_w,
                          sva(sc.norm_bf16_off), S, D, cfg.norm_eps, /*write_in_f32=*/0) ||
            !emit_gemm(sva(sc.norm_bf16_off), lp.wq, sva(sc.q_f32_off), 0ull, S, D, D, 0) ||
            !emit_gemm(sva(sc.norm_bf16_off), lp.wk, sva(sc.k_f32_off), 0ull, S, D, D, 0) ||
            !emit_gemm(sva(sc.norm_bf16_off), lp.wv, sva(sc.v_f32_off), 0ull, S, D, D, 0) ||
            !emit(k_.vis_rope2d_f32, static_cast<uint32_t>(S), static_cast<uint32_t>(H), 1,
                  static_cast<uint16_t>(hd / 2), 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(sva(sc.q_f32_off), err) &&
                           kp.push_ptr(sva(sc.k_f32_off), err) &&
                           kp.push_ptr(sva(sc.rope_cos_off), err) &&
                           kp.push_ptr(sva(sc.rope_sin_off), err) &&
                           kp.push<int32_t>(S, err) && kp.push<int32_t>(H, err) &&
                           kp.push<int32_t>(hd, err);
                  }) ||
            !emit(k_.vis_attn_hd128_f32,
                  static_cast<uint32_t>((S + 7) / 8), static_cast<uint32_t>(H), 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(sva(sc.q_f32_off), err) &&
                           kp.push_ptr(sva(sc.k_f32_off), err) &&
                           kp.push_ptr(sva(sc.v_f32_off), err) &&
                           kp.push_ptr(sva(sc.norm_bf16_off), err) &&
                           kp.push<int32_t>(S, err) && kp.push<int32_t>(H, err) &&
                           kp.push<float>(attn_scale, err);
                  }) ||
            !emit_gemm(sva(sc.norm_bf16_off), lp.wo, sva(sc.hidden_f32_off), 0ull, S, D, D, 1) ||
            !emit_rmsnorm(sva(sc.hidden_f32_off), lp.ffn_norm_w,
                          sva(sc.norm_bf16_off), S, D, cfg.norm_eps, /*write_in_f32=*/0) ||
            !emit_gemm(sva(sc.norm_bf16_off), lp.w1, sva(sc.gate_f32_off), 0ull, S, F, D, 0) ||
            !emit_gemm(sva(sc.norm_bf16_off), lp.w3, sva(sc.q_f32_off), 0ull, S, F, D, 0) ||
            !emit(k_.vis_swiglu_bf16,
                  static_cast<uint32_t>((S * F + 255) / 256), 1, 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(sva(sc.gate_f32_off), err) &&
                           kp.push_ptr(sva(sc.q_f32_off), err) &&
                           kp.push_ptr(sva(sc.mlp_bf16_off), err) &&
                           kp.push<int32_t>(S * F, err);
                  }) ||
            !emit_gemm(sva(sc.mlp_bf16_off), lp.w2, sva(sc.hidden_f32_off), 0ull, S, D, F, 1)) {
          return false;
        }
      }

      // 3. pre_mm_projector_norm + 2x2 patch merge + merging_layer + w_in -> GELU(tanh) -> w_out
      if (!emit(k_.vis_patch_merge_bf16, static_cast<uint32_t>(N), 4, 1, 256, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(sva(sc.hidden_f32_off), err) &&
                         kp.push_ptr(sva(sc.merge_src_idx_off), err) &&
                         kp.push_ptr(vis_weights_.pre_mm_projector_norm_w, err) &&
                         kp.push_ptr(sva(sc.merged_bf16_off), err) &&
                         kp.push<int32_t>(N, err) && kp.push<int32_t>(D, err) &&
                         kp.push<float>(cfg.projector_norm_eps, err);
                }) ||
          !emit_gemm(sva(sc.merged_bf16_off), vis_weights_.merging_layer_w,
                     0ull, sva(sc.proj_bf16_off), N, D, cfg.merged_hidden_size(), 0) ||
          !emit_gemm(sva(sc.proj_bf16_off), vis_weights_.adapter_w_in,
                     sva(sc.ad1_f32_off), 0ull, N, TD, D, 0) ||
          !emit(k_.vis_gelu_tanh_bf16,
                static_cast<uint32_t>((N * TD + 255) / 256), 1, 1, 256, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(sva(sc.ad1_f32_off), err) &&
                         kp.push_ptr(sva(sc.ad1_bf16_off), err) &&
                         kp.push<int32_t>(N * TD, err);
                }) ||
          !emit_gemm(sva(sc.ad1_bf16_off), vis_weights_.adapter_w_out,
                     sva(sc.out_f32_off), 0ull, N, TD, TD, 0)) {
        return false;
      }

      if (!flush()) return false;
      std::atomic_thread_fence(std::memory_order_acquire);
      const float* out_ptr = reinterpret_cast<const float*>(sb + sc.out_f32_off);
      out_embeds_f32.insert(out_embeds_f32.end(), out_ptr, out_ptr + static_cast<size_t>(N) * TD);
    }
    out_encode_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    return true;
  }

 private:
  bool elastic_kv_active_ = false;
  size_t kv_page_tokens_ = 16;
  size_t dsa_kv_pages_ = 0;
  catalyst::KfdBuffer scratch_buf_{}, logits_buf_{}, kernarg_buf_{};
  ScratchOffsets sc_{};
  size_t gdp_ssm_layer_bytes_ = 0, gdp_conv_layer_bytes_ = 0;
  size_t dsa_kv_tq4_layer_bytes_ = 0, dsa_kv_f16_layer_bytes_ = 0, dsa_idx_layer_bytes_ = 0;

#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  struct MetalKernelTable {
    const catalyst_metal::MetalKernelInfo* quant_x = nullptr;
    const catalyst_metal::MetalKernelInfo* embed_streams = nullptr;
    const catalyst_metal::MetalKernelInfo* wide_read_rms = nullptr;
    const catalyst_metal::MetalKernelInfo* wide_write = nullptr;
    const catalyst_metal::MetalKernelInfo* wide_write_read_rms = nullptr;
    const catalyst_metal::MetalKernelInfo* rms_norm = nullptr;
    const catalyst_metal::MetalKernelInfo* clamped_relu2 = nullptr;
    const catalyst_metal::MetalKernelInfo* q8_gemv_m1 = nullptr;
    const catalyst_metal::MetalKernelInfo* q8_gemv_m4 = nullptr;
    const catalyst_metal::MetalKernelInfo* q8_multi_proj = nullptr;
    const catalyst_metal::MetalKernelInfo* q8_multi_proj_m1 = nullptr;
    const catalyst_metal::MetalKernelInfo* q8_wmma16_amx = nullptr;
    const catalyst_metal::MetalKernelInfo* q8_wmma64_amx = nullptr;
    const catalyst_metal::MetalKernelInfo* dense_gemv_any = nullptr;
    const catalyst_metal::MetalKernelInfo* q4_gemv_any = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_dense_prep_x = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_dense_gemm = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_dense_gemm_m8 = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_dense_gemm_m64 = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_dense_tile = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_plane_in = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_plane_sum = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_plane_out = nullptr;
    const catalyst_metal::MetalKernelInfo* dsa_pack_q = nullptr;
    const catalyst_metal::MetalKernelInfo* dsa_scores_mat = nullptr;
    const catalyst_metal::MetalKernelInfo* dsa_scores_mat_tq4 = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_moe_split = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_dense_split2 = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_dense_split4 = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_pack_pairs = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_dense_pairs = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_moe_pairs = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_dense_slice = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_moe_tile = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_dense_unrot = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_dense_mid = nullptr;
    const catalyst_metal::MetalKernelInfo* wide_step = nullptr;
    const catalyst_metal::MetalKernelInfo* wide_norm = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_moe_mid = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_moe_unrot = nullptr;
    const catalyst_metal::MetalKernelInfo* bf16_wmma16_amx = nullptr;
    const catalyst_metal::MetalKernelInfo* dense_gemm_sg = nullptr;
    const catalyst_metal::MetalKernelInfo* gdp_step = nullptr;
    const catalyst_metal::MetalKernelInfo* gdp_step_slots = nullptr;
    const catalyst_metal::MetalKernelInfo* gdp_prefill_conv = nullptr;
    const catalyst_metal::MetalKernelInfo* gdp_prefill_recur = nullptr;
    const catalyst_metal::MetalKernelInfo* gdp_norm_gate_quant = nullptr;
    const catalyst_metal::MetalKernelInfo* gdp_tree_step = nullptr;
    const catalyst_metal::MetalKernelInfo* gdp_draft_block = nullptr;
    const catalyst_metal::MetalKernelInfo* q_fwht256 = nullptr;
    const catalyst_metal::MetalKernelInfo* q_idx_fwht128 = nullptr;
    const catalyst_metal::MetalKernelInfo* layernorm = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_kv_write = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_kv_write_tq4 = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_kv_write_slots = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_kv_write_slots_tq4 = nullptr;
    const catalyst_metal::MetalKernelInfo* idx_k_write_tq4 = nullptr;
    const catalyst_metal::MetalKernelInfo* idx_k_write_slots = nullptr;
    const catalyst_metal::MetalKernelInfo* idx_k_write_slots_tq4 = nullptr;
    const catalyst_metal::MetalKernelInfo* dsa_scores_tile = nullptr;
    const catalyst_metal::MetalKernelInfo* dsa_scores_tile_tq4 = nullptr;
    const catalyst_metal::MetalKernelInfo* dsa_scores_slots = nullptr;
    const catalyst_metal::MetalKernelInfo* dsa_scores_slots_tq4 = nullptr;
    const catalyst_metal::MetalKernelInfo* dsa_topk_clear = nullptr;
    const catalyst_metal::MetalKernelInfo* dsa_topk_hist = nullptr;
    const catalyst_metal::MetalKernelInfo* dsa_topk_pick = nullptr;
    const catalyst_metal::MetalKernelInfo* dsa_topk_count = nullptr;
    const catalyst_metal::MetalKernelInfo* dsa_topk_emit = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_attn = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_attn_tq4 = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_slots_attn = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_slots_attn_tq4 = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_flash_split = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_flash_split_tq4 = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_flash_split_slots = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_flash_split_slots_tq4 = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_flash_combine = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_prefill_fa2 = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_prefill_fa2_tq4 = nullptr;
    const catalyst_metal::MetalKernelInfo* lora_add = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_draft_bidir = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_draft_bidir_tq4 = nullptr;
    const catalyst_metal::MetalKernelInfo* compact_kv_rows = nullptr;
    const catalyst_metal::MetalKernelInfo* router_topk = nullptr;
    const catalyst_metal::MetalKernelInfo* router_block_shared = nullptr;
    const catalyst_metal::MetalKernelInfo* moe_w1 = nullptr;
    const catalyst_metal::MetalKernelInfo* moe_w2 = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_prep_act = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_moe_w1 = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_moe_w2 = nullptr;
    const catalyst_metal::MetalKernelInfo* fitq2_moe_grouped = nullptr;
    const catalyst_metal::MetalKernelInfo* mxfp4_wmma64_amx = nullptr;
    const catalyst_metal::MetalKernelInfo* moe_group_sort = nullptr;
    const catalyst_metal::MetalKernelInfo* moe_w1_grouped = nullptr;
    const catalyst_metal::MetalKernelInfo* moe_w2_grouped = nullptr;
    const catalyst_metal::MetalKernelInfo* moe_reduce_rmsnorm = nullptr;
    const catalyst_metal::MetalKernelInfo* mtp_concat_norm = nullptr;
    const catalyst_metal::MetalKernelInfo* add_f32 = nullptr;
    const catalyst_metal::MetalKernelInfo* copy_f32 = nullptr;
    const catalyst_metal::MetalKernelInfo* argmax_f32 = nullptr;
    // Optional Pixtral Vision kernels (reusing k_muse_vis_bf16_wmma64 from metal_muse.metal).
    const catalyst_metal::MetalKernelInfo* vis_bf16_wmma64 = nullptr;
    const catalyst_metal::MetalKernelInfo* vis_rope2d_f32 = nullptr;
    const catalyst_metal::MetalKernelInfo* vis_rmsnorm_bf16 = nullptr;
    const catalyst_metal::MetalKernelInfo* vis_attn_hd128_f32 = nullptr;
    const catalyst_metal::MetalKernelInfo* vis_swiglu_bf16 = nullptr;
    const catalyst_metal::MetalKernelInfo* vis_gelu_tanh_bf16 = nullptr;
    const catalyst_metal::MetalKernelInfo* vis_patch_merge_bf16 = nullptr;
    const catalyst_metal::MetalKernelInfo* vis_scatter_streams = nullptr;
  };

  bool resolve_metal_kernels(std::string& err) {
    const bool ok_core =
        metal_mod_.resolve("k_ncm_quant_x_q8_1", mk_.quant_x, err) &&
           metal_mod_.resolve("k_ncm_embed_init_streams", mk_.embed_streams, err) &&
           metal_mod_.resolve("k_ncm_wide_read_rms", mk_.wide_read_rms, err) &&
           metal_mod_.resolve("k_ncm_wide_write", mk_.wide_write, err) &&
           metal_mod_.resolve("k_ncm_wide_write_read_rms", mk_.wide_write_read_rms, err) &&
           metal_mod_.resolve("k_ncm_rms_norm_q8", mk_.rms_norm, err) &&
           metal_mod_.resolve("k_ncm_clamped_relu2_q8", mk_.clamped_relu2, err) &&
           metal_mod_.resolve("k_ncm_q8_gemv_m1", mk_.q8_gemv_m1, err) &&
           metal_mod_.resolve("k_ncm_q8_gemv_m4", mk_.q8_gemv_m4, err) &&
           metal_mod_.resolve("k_ncm_q8_multi_proj", mk_.q8_multi_proj, err) &&
           metal_mod_.resolve("k_ncm_q8_multi_proj_m1", mk_.q8_multi_proj_m1, err) &&
           metal_mod_.resolve("k_ncm_q8_wmma16_amx", mk_.q8_wmma16_amx, err) &&
           metal_mod_.resolve("k_ncm_q8_wmma64_amx", mk_.q8_wmma64_amx, err) &&
           metal_mod_.resolve("k_ncm_dense_gemv_any", mk_.dense_gemv_any, err) &&
           metal_mod_.resolve("k_ncm_bf16_wmma16_amx", mk_.bf16_wmma16_amx, err) &&
           metal_mod_.resolve("k_ncm_dense_gemm_sg", mk_.dense_gemm_sg, err) &&
           metal_mod_.resolve("k_ncm_gdp_conv_delta3_norm_gate", mk_.gdp_step, err) &&
           metal_mod_.resolve("k_ncm_gdp_step_slots", mk_.gdp_step_slots, err) &&
           metal_mod_.resolve("k_ncm_gdp_prefill_conv_norm", mk_.gdp_prefill_conv, err) &&
           metal_mod_.resolve("k_ncm_gdp_prefill_recur", mk_.gdp_prefill_recur, err) &&
           metal_mod_.resolve("k_ncm_gdp_norm_gate_quant", mk_.gdp_norm_gate_quant, err) &&
           metal_mod_.resolve("k_ncm_gdp_tree_step", mk_.gdp_tree_step, err) &&
           metal_mod_.resolve("k_ncm_gdp_draft_block", mk_.gdp_draft_block, err) &&
           metal_mod_.resolve("k_ncm_q_fwht256", mk_.q_fwht256, err) &&
           metal_mod_.resolve("k_ncm_q_idx_fwht128", mk_.q_idx_fwht128, err) &&
           metal_mod_.resolve("k_ncm_layernorm_f32", mk_.layernorm, err) &&
           metal_mod_.resolve("k_ncm_mqa256_kv_write", mk_.mqa_kv_write, err) &&
           metal_mod_.resolve("k_ncm_mqa256_kv_write_tq4", mk_.mqa_kv_write_tq4, err) &&
           metal_mod_.resolve("k_ncm_mqa256_kv_write_slots", mk_.mqa_kv_write_slots, err) &&
           metal_mod_.resolve("k_ncm_mqa256_kv_write_slots_tq4", mk_.mqa_kv_write_slots_tq4, err) &&
           metal_mod_.resolve("k_ncm_idx_k_write_tq4", mk_.idx_k_write_tq4, err) &&
           metal_mod_.resolve("k_ncm_idx_k_write_slots", mk_.idx_k_write_slots, err) &&
           metal_mod_.resolve("k_ncm_idx_k_write_slots_tq4", mk_.idx_k_write_slots_tq4, err) &&
           metal_mod_.resolve("k_ncm_dsa_indexer_scores_tile", mk_.dsa_scores_tile, err) &&
           metal_mod_.resolve("k_ncm_dsa_indexer_scores_tile_tq4", mk_.dsa_scores_tile_tq4, err) &&
           metal_mod_.resolve("k_ncm_dsa_indexer_scores_slots", mk_.dsa_scores_slots, err) &&
           metal_mod_.resolve("k_ncm_dsa_indexer_scores_slots_tq4", mk_.dsa_scores_slots_tq4, err) &&
           metal_mod_.resolve("k_ncm_dsa_topk_clear", mk_.dsa_topk_clear, err) &&
           metal_mod_.resolve("k_ncm_dsa_topk_hist", mk_.dsa_topk_hist, err) &&
           metal_mod_.resolve("k_ncm_dsa_topk_pick", mk_.dsa_topk_pick, err) &&
           metal_mod_.resolve("k_ncm_dsa_topk_count", mk_.dsa_topk_count, err) &&
           metal_mod_.resolve("k_ncm_dsa_topk_emit", mk_.dsa_topk_emit, err) &&
           metal_mod_.resolve("k_ncm_mqa256_attn", mk_.mqa_attn, err) &&
           metal_mod_.resolve("k_ncm_mqa256_attn_tq4", mk_.mqa_attn_tq4, err) &&
           metal_mod_.resolve("k_ncm_mqa256_slots_attn", mk_.mqa_slots_attn, err) &&
           metal_mod_.resolve("k_ncm_mqa256_slots_attn_tq4", mk_.mqa_slots_attn_tq4, err) &&
           metal_mod_.resolve("k_ncm_mqa256_flash_split", mk_.mqa_flash_split, err) &&
           metal_mod_.resolve("k_ncm_mqa256_flash_split_tq4", mk_.mqa_flash_split_tq4, err) &&
           metal_mod_.resolve("k_ncm_mqa256_flash_split_slots", mk_.mqa_flash_split_slots, err) &&
           metal_mod_.resolve("k_ncm_mqa256_flash_split_slots_tq4", mk_.mqa_flash_split_slots_tq4, err) &&
           metal_mod_.resolve("k_ncm_mqa256_flash_combine", mk_.mqa_flash_combine, err) &&
           metal_mod_.resolve("k_ncm_mqa256_prefill_fa2", mk_.mqa_prefill_fa2, err) &&
           metal_mod_.resolve("k_ncm_mqa256_prefill_fa2_tq4", mk_.mqa_prefill_fa2_tq4, err) &&
           metal_mod_.resolve("k_ncm_lora_add", mk_.lora_add, err) &&
           metal_mod_.resolve("k_ncm_mqa256_draft_bidir", mk_.mqa_draft_bidir, err) &&
           metal_mod_.resolve("k_ncm_mqa256_draft_bidir_tq4", mk_.mqa_draft_bidir_tq4, err) &&
           metal_mod_.resolve("k_ncm_compact_kv_rows", mk_.compact_kv_rows, err) &&
           metal_mod_.resolve("k_ncm_router_sigmoid_bias_topk", mk_.router_topk, err) &&
           metal_mod_.resolve("k_ncm_router_block_shared", mk_.router_block_shared, err) &&
           metal_mod_.resolve("k_ncm_mxfp4_moe_w1_crelu2", mk_.moe_w1, err) &&
           metal_mod_.resolve("k_ncm_mxfp4_moe_w2_accum", mk_.moe_w2, err) &&
           metal_mod_.resolve("k_ncm_fitq2_prep_act", mk_.fitq2_prep_act, err) &&
           metal_mod_.resolve("k_ncm_fitq2_moe_w1_crelu2", mk_.fitq2_moe_w1, err) &&
           metal_mod_.resolve("k_ncm_fitq2_moe_w2_accum", mk_.fitq2_moe_w2, err) &&
           metal_mod_.resolve("k_ncm_fitq2_moe_grouped", mk_.fitq2_moe_grouped, err) &&
           metal_mod_.resolve("k_ncm_mxfp4_wmma64_amx", mk_.mxfp4_wmma64_amx, err) &&
           metal_mod_.resolve("k_ncm_moe_group_sort", mk_.moe_group_sort, err) &&
           metal_mod_.resolve("k_ncm_mxfp4_moe_w1_grouped", mk_.moe_w1_grouped, err) &&
           metal_mod_.resolve("k_ncm_mxfp4_moe_w2_grouped", mk_.moe_w2_grouped, err) &&
           metal_mod_.resolve("k_ncm_moe_reduce_rmsnorm", mk_.moe_reduce_rmsnorm, err) &&
           metal_mod_.resolve("k_ncm_mtp_concat_norm", mk_.mtp_concat_norm, err) &&
           metal_mod_.resolve("k_ncm_add_f32", mk_.add_f32, err) &&
           metal_mod_.resolve("k_ncm_copy_f32", mk_.copy_f32, err) &&
           metal_mod_.resolve("k_ncm_argmax_f32", mk_.argmax_f32, err);
    if (!ok_core) return false;
    mk_.q4_gemv_any = metal_mod_.find("k_ncm_q4_gemv_any");
    mk_.fitq2_dense_prep_x = metal_mod_.find("k_ncm_fitq2_dense_prep_x");
    mk_.fitq2_dense_gemm = metal_mod_.find("k_ncm_fitq2_dense_gemm");
    mk_.fitq2_dense_gemm_m8 = metal_mod_.find("k_ncm_fitq2_dense_gemm_m8");
    mk_.fitq2_dense_gemm_m64 = metal_mod_.find("k_ncm_fitq2_dense_gemm_m64");
    mk_.fitq2_dense_tile = metal_mod_.find("k_ncm_fitq2_dense_tile");
    mk_.fitq2_dense_slice = metal_mod_.find("k_ncm_fitq2_dense_slice");
    mk_.fitq2_moe_tile = metal_mod_.find("k_ncm_fitq2_moe_tile");
    mk_.fitq2_plane_in = metal_mod_.find("k_ncm_fitq2_plane_in");
    mk_.fitq2_plane_sum = metal_mod_.find("k_ncm_fitq2_plane_sum");
    mk_.fitq2_plane_out = metal_mod_.find("k_ncm_fitq2_plane_out");
    mk_.dsa_pack_q = metal_mod_.find("k_ncm_dsa_pack_q");
    mk_.dsa_scores_mat = metal_mod_.find("k_ncm_dsa_scores_mat");
    mk_.dsa_scores_mat_tq4 = metal_mod_.find("k_ncm_dsa_scores_mat_tq4");
    mk_.fitq2_moe_split = metal_mod_.find("k_ncm_fitq2_moe_split");
    mk_.fitq2_dense_split2 = metal_mod_.find("k_ncm_fitq2_dense_split2");
    mk_.fitq2_dense_split4 = metal_mod_.find("k_ncm_fitq2_dense_split4");
    mk_.fitq2_pack_pairs = metal_mod_.find("k_ncm_fitq2_pack_pairs");
    mk_.fitq2_dense_pairs = metal_mod_.find("k_ncm_fitq2_dense_pairs");
    mk_.fitq2_moe_pairs = metal_mod_.find("k_ncm_fitq2_moe_pairs");
    mk_.fitq2_dense_unrot = metal_mod_.find("k_ncm_fitq2_dense_unrot");
    mk_.fitq2_dense_mid = metal_mod_.find("k_ncm_fitq2_dense_mid");
    mk_.wide_step = metal_mod_.find("k_ncm_wide_step");
    mk_.wide_norm = metal_mod_.find("k_ncm_wide_norm");
    mk_.fitq2_moe_mid = metal_mod_.find("k_ncm_fitq2_moe_mid");
    mk_.fitq2_moe_unrot = metal_mod_.find("k_ncm_fitq2_moe_unrot");
    mk_.vis_bf16_wmma64 = metal_mod_.find("k_muse_vis_bf16_wmma64");
    mk_.vis_rope2d_f32 = metal_mod_.find("k_pixtral_rope2d_interleaved_f32");
    mk_.vis_rmsnorm_bf16 = metal_mod_.find("k_pixtral_rmsnorm_bf16");
    mk_.vis_attn_hd128_f32 = metal_mod_.find("k_pixtral_attn_hd128_f32");
    mk_.vis_swiglu_bf16 = metal_mod_.find("k_pixtral_swiglu_bf16");
    mk_.vis_gelu_tanh_bf16 = metal_mod_.find("k_pixtral_gelu_tanh_bf16");
    mk_.vis_patch_merge_bf16 = metal_mod_.find("k_pixtral_patch_merge_bf16");
    mk_.vis_scatter_streams = metal_mod_.find("k_nc_scatter_embeds_streams_f32");
    return true;
  }

  bool upload_weights_metal(const NemoChonkModelWeights& w, std::string& err) {
    enum class CopyKind { Raw, VecF32, Q8Soa, Q4Soa, Fitq2Raw, Mxfp4Soa };
    struct Item {
      CopyKind kind = CopyKind::Raw;
      const uint8_t* src = nullptr;
      const DeferredTensorBytes* deferred = nullptr;  // writes the bytes itself; src is then its headers
      size_t src_bytes = 0;                           // Mxfp4Soa: bytes of the source form
      std::vector<float> vec_f32;
      size_t bytes = 0;
      uint64_t* dst_va = nullptr;
      uint64_t* dst_sc_va = nullptr;
      uint64_t* dst_suh_va = nullptr;
      uint64_t* dst_svh_va = nullptr;
      uint64_t* dst_suh_key = nullptr;
      size_t suh_bytes = 0;
      size_t tiles_off = 0;
      size_t sc_off = 0;
      size_t suh_off = 0;
      size_t svh_off = 0;
      size_t n_rows = 0;
      size_t nblk = 0;
      size_t sc_row_stride = 0;
    };

    std::vector<Item> items;
    items.reserve(2048);

    auto add_raw = [&](const GgufTensorView& tv, uint64_t* dst_va) {
      if (!tv.data) return;
      Item it{};
      it.kind = CopyKind::Raw;
      it.src = tv.data;
      it.deferred = tv.deferred;
      it.bytes = tv.n_bytes;
      it.dst_va = dst_va;
      items.push_back(std::move(it));
    };
    auto add_f32_vec = [&](const GgufTensorView& tv, uint64_t* dst_va) {
      if (!tv.data) return;
      Item it{};
      it.kind = CopyKind::VecF32;
      it.vec_f32 = tensor_to_f32_vec(tv);
      it.bytes = it.vec_f32.size() * sizeof(float);
      it.dst_va = dst_va;
      items.push_back(std::move(it));
    };
    auto add_matrix = [&](const GgufTensorView& tv, DevMatrix& dm) {
      if (!tv.data) return;
      if (is_ftq2_tensor(tv)) {
        muse_fitq2::Fitq2TensorHeader hdr{};
        muse_fitq2::Fitq2BlobLayout lay{};
        if (!muse_fitq2::parse_fitq2_header_any(tv.data, tv.n_bytes, hdr, lay) || (hdr.cols & 127u) != 0u) {
          throw std::runtime_error("Invalid single-matrix FTQ2 tensor during Metal upload: " + tv.name);
        }
        dm.kind = MatKind::Fitq2;
        dm.rows = static_cast<int32_t>(hdr.rows);
        dm.cols = static_cast<int32_t>(hdr.cols);
        dm.fitq2_code_id = hdr.code_id;
        dm.fitq2_has_suh = (hdr.flags & muse_fitq2::kFitq2FlagHasSuhHad128) != 0u;
        dm.suh_va = 0ull;
        dm.svh_va = 0ull;
        dm.fitq2_out_remap = hdr.out_remap;
        Item it{};
        it.kind = CopyKind::Fitq2Raw;
        it.src = tv.data;
        it.deferred = tv.deferred;
        it.bytes = lay.total_bytes;
        it.dst_va = &dm.va;
        it.dst_sc_va = &dm.sc_va;
        it.dst_suh_va = dm.fitq2_has_suh ? &dm.suh_va : nullptr;
        it.tiles_off = lay.tiles_off;
        it.sc_off = lay.scales_off;
        it.suh_off = lay.suh_off;
        it.dst_suh_key = lay.suh_bytes ? &dm.suh_key : nullptr;
        it.suh_bytes = lay.suh_bytes;
        it.dst_svh_va = lay.svh_bytes ? &dm.svh_va : nullptr;
        it.svh_off = lay.svh_off;
        items.push_back(std::move(it));
        return;
      }
      dm.cols = static_cast<int32_t>(tv.ne[0]);
      dm.rows = static_cast<int32_t>(tv.ne[1]);
      if (tv.format == VellumQuantFormat::Q8_0) {
        dm.kind = MatKind::Q8Soa;
        const size_t nblk = static_cast<size_t>(dm.cols) / 32u;
        const size_t sc_stride = align_up(nblk, 16u);
        dm.sc_stride = static_cast<int32_t>(sc_stride);
        const size_t qs_bytes = static_cast<size_t>(dm.rows) * nblk * 32u;
        const size_t sc_off = align_up(qs_bytes, 256u);
        const size_t sc_bytes = static_cast<size_t>(dm.rows) * sc_stride * sizeof(uint16_t);
        Item it{};
        it.kind = CopyKind::Q8Soa;
        it.src = tv.data;
        it.bytes = sc_off + sc_bytes;
        it.dst_va = &dm.va;
        it.dst_sc_va = &dm.sc_va;
        it.sc_off = sc_off;
        it.n_rows = static_cast<size_t>(dm.rows);
        it.nblk = nblk;
        it.sc_row_stride = sc_stride;
        items.push_back(std::move(it));
      } else if (tv.format == VellumQuantFormat::Q4_0) {
        dm.kind = MatKind::Q4Soa;
        const size_t nblk = static_cast<size_t>(dm.cols) / 32u;
        const size_t sc_stride = align_up(nblk, 16u);
        dm.sc_stride = static_cast<int32_t>(sc_stride);
        const size_t qs_bytes = static_cast<size_t>(dm.rows) * nblk * 16u;
        const size_t sc_off = align_up(qs_bytes, 256u);
        const size_t sc_bytes = static_cast<size_t>(dm.rows) * sc_stride * sizeof(uint16_t);
        Item it{};
        it.kind = CopyKind::Q4Soa;
        it.src = tv.data;
        it.bytes = sc_off + sc_bytes;
        it.dst_va = &dm.va;
        it.dst_sc_va = &dm.sc_va;
        it.sc_off = sc_off;
        it.n_rows = static_cast<size_t>(dm.rows);
        it.nblk = nblk;
        it.sc_row_stride = sc_stride;
        items.push_back(std::move(it));
      } else if (tv.format == VellumQuantFormat::BF16) {
        dm.kind = MatKind::BF16;
        add_raw(tv, &dm.va);
      } else if (tv.format == VellumQuantFormat::F16) {
        dm.kind = MatKind::F16;
        add_raw(tv, &dm.va);
      } else if (tv.format == VellumQuantFormat::F32) {
        dm.kind = MatKind::F32;
        add_raw(tv, &dm.va);
      } else {
        throw std::runtime_error("Unsupported matrix format in NemoChonk GGUF");
      }
    };
    auto add_mxfp4_exps = [&](const GgufTensorView& tv, DevMxfp4Exps& de, bool is_w1) {
      if (!tv.data) return;
      if (is_fm2e_tensor(tv)) {
        uint32_t ne = 0, mr = 0, mc = 0;
        uint8_t code = 0xFFu;
        if (!parse_fm2e_dims(tv, ne, mr, mc, is_w1, &code, &de.two_sided)) {
          throw std::runtime_error("Invalid FM2E FITQ2 MoE blob during Metal upload");
        }
        de.all_t3p5 = code == static_cast<uint8_t>(muse_fitq2::Fitq2CodeId::T3P5);
        de.is_fitq2 = true;
        de.rows = static_cast<int32_t>(mr);
        de.cols = static_cast<int32_t>(mc);
        add_raw(tv, &de.fm2e_va);
        return;
      }
      de.is_fitq2 = false;
      de.cols = static_cast<int32_t>(tv.ne[0]);
      de.rows = static_cast<int32_t>(tv.ne[1]);
      const size_t n_exp = static_cast<size_t>(tv.ne[2]);
      const size_t nblk = static_cast<size_t>(de.cols) / 32u;
      const size_t sc_stride = align_up(nblk, 16u);
      de.sc_row_stride = static_cast<int32_t>(sc_stride);
      de.qs_exp_stride = static_cast<size_t>(de.rows) * nblk * 16u;
      de.sc_exp_stride = static_cast<size_t>(de.rows) * sc_stride;
      const size_t total_rows = n_exp * static_cast<size_t>(de.rows);
      const size_t qs_bytes = total_rows * nblk * 16u;
      const size_t sc_off = align_up(qs_bytes, 256u);
      const size_t sc_bytes = total_rows * sc_stride;
      Item it{};
      it.kind = CopyKind::Mxfp4Soa;
      it.src = tv.data;
      it.deferred = tv.deferred;
      it.src_bytes = tv.n_bytes;
      it.bytes = sc_off + sc_bytes;
      it.dst_va = &de.qs_va;
      it.dst_sc_va = &de.sc_va;
      it.sc_off = sc_off;
      it.n_rows = total_rows;
      it.nblk = nblk;
      it.sc_row_stride = sc_stride;
      items.push_back(std::move(it));
    };

    embed_fmt_ = (w.token_embd.format == VellumQuantFormat::Q8_0) ? 0
               : (w.token_embd.format == VellumQuantFormat::BF16) ? 1
               : (w.token_embd.format == VellumQuantFormat::F16)  ? 2 : 3;
    m_host_token_embd_ = nullptr;
    add_raw(w.token_embd, &dev_token_embd_);
    add_f32_vec(w.hc_head_read, &dev_hc_head_read_);
    add_f32_vec(w.output_norm, &dev_output_norm_);
    add_matrix(w.output_weight, dev_output_w_);

    dev_blocks_.resize(w.blocks.size());
    int32_t gdp_cur = 0, dsa_cur = 0, dsa_idx_k_cur = 0;
    for (size_t i = 0; i < w.blocks.size(); ++i) {
      const auto& sb = w.blocks[i];
      auto& db = dev_blocks_[i];
      db.is_mtp = sb.is_mtp;
      db.is_gdp = sb.is_gdp;
      db.has_dsa_indexer = sb.has_dsa_indexer;
      db.has_dense_ffn = sb.has_dense_ffn;
      db.has_moe = sb.has_moe;
      db.has_wide_residual = sb.has_wide_residual;
      db.has_shortcut_moe = sb.has_shortcut_moe;
      if (sb.is_gdp) db.gdp_idx = gdp_cur++;
      else {
        db.dsa_idx = dsa_cur++;
        if (sb.has_dsa_indexer) db.dsa_idx_k_idx = dsa_idx_k_cur++;
      }

      add_f32_vec(sb.hc_attn_read, &db.hc_attn_read);
      add_f32_vec(sb.hc_attn_write, &db.hc_attn_write);
      add_f32_vec(sb.hc_attn_mix, &db.hc_attn_mix);
      add_f32_vec(sb.hc_ffn_read, &db.hc_ffn_read);
      add_f32_vec(sb.hc_ffn_write, &db.hc_ffn_write);
      add_f32_vec(sb.hc_ffn_mix, &db.hc_ffn_mix);
      add_f32_vec(sb.hc_moe_read, &db.hc_moe_read);
      add_f32_vec(sb.attn_norm, &db.attn_norm);
      add_f32_vec(sb.ffn_norm, &db.ffn_norm);
      add_f32_vec(sb.ffn_pre_exp_norm, &db.ffn_pre_exp_norm);
      add_matrix(sb.attn_q, db.attn_q);
      add_matrix(sb.attn_k, db.attn_k);
      add_matrix(sb.attn_v, db.attn_v);
      add_matrix(sb.attn_out, db.attn_out);

      if (sb.is_gdp) {
        add_f32_vec(sb.ssm_conv1d, &db.ssm_conv1d);
        add_f32_vec(sb.ssm_a, &db.ssm_a);
        add_f32_vec(sb.ssm_dt_bias, &db.ssm_dt_bias);
        add_f32_vec(sb.ssm_norm, &db.ssm_norm);
        add_matrix(sb.ssm_alpha, db.ssm_alpha);
        add_matrix(sb.ssm_beta, db.ssm_beta);
        add_matrix(sb.attn_gate, db.attn_gate);
      } else if (sb.has_dsa_indexer) {
        add_f32_vec(sb.idx_q_norm_w, &db.idx_q_norm_w);
        add_f32_vec(sb.idx_q_norm_b, &db.idx_q_norm_b);
        add_f32_vec(sb.idx_k_norm_w, &db.idx_k_norm_w);
        add_f32_vec(sb.idx_k_norm_b, &db.idx_k_norm_b);
        add_matrix(sb.idx_q_b, db.idx_q_b);
        add_matrix(sb.idx_k, db.idx_k);
        add_matrix(sb.idx_proj, db.idx_proj);
      }
      if (sb.has_dense_ffn) {
        add_matrix(sb.ffn_up, db.ffn_up);
        add_matrix(sb.ffn_down, db.ffn_down);
      }
      if (sb.has_moe) {
        add_matrix(sb.ffn_gate_inp, db.ffn_gate_inp);
        add_f32_vec(sb.ffn_exp_probs_b, &db.ffn_exp_probs_b);
        add_matrix(sb.ffn_latent_down, db.ffn_latent_down);
        add_f32_vec(sb.ffn_routed_norm, &db.ffn_routed_norm);
        add_matrix(sb.ffn_latent_up, db.ffn_latent_up);
        add_matrix(sb.ffn_up_shexp, db.ffn_up_shexp);
        add_matrix(sb.ffn_down_shexp, db.ffn_down_shexp);
        add_mxfp4_exps(sb.ffn_up_exps, db.ffn_up_exps, /*is_w1=*/true);
        add_mxfp4_exps(sb.ffn_down_exps, db.ffn_down_exps, /*is_w1=*/false);
      }
      if (sb.is_mtp) {
        add_matrix(sb.nextn_eh_proj, db.nextn_eh_proj);
        add_f32_vec(sb.nextn_enorm, &db.nextn_enorm);
        add_f32_vec(sb.nextn_hnorm, &db.nextn_hnorm);
        add_f32_vec(sb.nextn_shared_head_norm, &db.nextn_shared_head_norm);
      }
    }

    const size_t max_buf = static_cast<size_t>(metal_dev_.max_buffer_bytes());
    const size_t slab_cap = (max_buf > 0u) ? std::min<size_t>(1ull << 30, max_buf / 2u) : (1ull << 30);
    constexpr size_t kAlign = 256u;
    size_t idx = 0;
    while (idx < items.size()) {
      size_t slab_sz = 0;
      size_t end = idx;
      while (end < items.size()) {
        const size_t nxt = align_up(slab_sz, kAlign) + items[end].bytes;
        if (end > idx && nxt > slab_cap) break;
        slab_sz = nxt;
        ++end;
      }
      catalyst_metal::MetalUmaAlloc slab{};
      if (!metal_dev_.alloc_shared(std::max<size_t>(4096u, slab_sz), slab, err)) return false;
      m_weight_slabs_.push_back(slab);
      if (!metal_dev_.hold_resident(slab, err)) return false;

      std::vector<size_t> offs(end - idx);
      size_t off = 0;
      for (size_t i = idx; i < end; ++i) {
        off = align_up(off, kAlign);
        offs[i - idx] = off;
        *items[i].dst_va = slab.gpu_addr + off + items[i].tiles_off;
        if (items[i].dst_va == &dev_token_embd_) m_host_token_embd_ = slab.host_bytes() + off;
        if (items[i].dst_sc_va) *items[i].dst_sc_va = slab.gpu_addr + off + items[i].sc_off;
        if (items[i].dst_suh_va) *items[i].dst_suh_va = slab.gpu_addr + off + items[i].suh_off;
        if (items[i].dst_svh_va) *items[i].dst_svh_va = slab.gpu_addr + off + items[i].svh_off;
        off += items[i].bytes;
      }

      auto copy_one = [&](size_t local_i) {
        const auto& it = items[idx + local_i];
        uint8_t* dst = slab.host_bytes() + offs[local_i];
        if (it.kind == CopyKind::Raw || it.kind == CopyKind::Fitq2Raw) {
          if (it.deferred) it.deferred->write(dst);
          else std::memcpy(dst, it.src, it.bytes);
          if (it.dst_suh_key) {
            uint64_t key = 1469598103934665603ull;  // FNV-1a
            for (size_t i = 0; i < it.suh_bytes; ++i) key = (key ^ dst[it.suh_off + i]) * 1099511628211ull;
            *it.dst_suh_key = key;
          }
        } else if (it.kind == CopyKind::VecF32) {
          std::memcpy(dst, it.vec_f32.data(), it.bytes);
        } else if (it.kind == CopyKind::Q8Soa) {
          uint8_t* dqs = dst;
          uint16_t* dd = reinterpret_cast<uint16_t*>(dst + it.sc_off);
          const uint8_t* s = it.src;
          for (size_t r = 0; r < it.n_rows; ++r) {
            uint8_t* rq = dqs + r * it.nblk * 32u;
            uint16_t* rd = dd + r * it.sc_row_stride;
            for (size_t b = 0; b < it.nblk; ++b) {
              std::memcpy(&rd[b], s, 2u);
              std::memcpy(rq + b * 32u, s + 2u, 32u);
              s += 34u;
            }
            if (it.sc_row_stride > it.nblk) {
              std::memset(rd + it.nblk, 0, (it.sc_row_stride - it.nblk) * sizeof(uint16_t));
            }
          }
        } else if (it.kind == CopyKind::Q4Soa) {
          uint8_t* dqs = dst;
          uint16_t* dd = reinterpret_cast<uint16_t*>(dst + it.sc_off);
          const uint8_t* s = it.src;
          for (size_t r = 0; r < it.n_rows; ++r) {
            uint8_t* rq = dqs + r * it.nblk * 16u;
            uint16_t* rd = dd + r * it.sc_row_stride;
            for (size_t b = 0; b < it.nblk; ++b) {
              std::memcpy(&rd[b], s, 2u);
              std::memcpy(rq + b * 16u, s + 2u, 16u);
              s += 18u;
            }
            if (it.sc_row_stride > it.nblk) {
              std::memset(rd + it.nblk, 0, (it.sc_row_stride - it.nblk) * sizeof(uint16_t));
            }
          }
        } else if (it.kind == CopyKind::Mxfp4Soa) {
          uint8_t* dqs = dst;
          uint8_t* dsc = dst + it.sc_off;
          std::vector<uint8_t> gathered(it.deferred ? it.src_bytes : 0u);
          if (it.deferred) it.deferred->write(gathered.data());
          const uint8_t* s = it.deferred ? gathered.data() : it.src;
          for (size_t r = 0; r < it.n_rows; ++r) {
            uint8_t* rq = dqs + r * it.nblk * 16u;
            uint8_t* rs = dsc + r * it.sc_row_stride;
            for (size_t b = 0; b < it.nblk; ++b) {
              rs[b] = s[0];
              std::memcpy(rq + b * 16u, s + 1u, 16u);
              s += 17u;
            }
            if (it.sc_row_stride > it.nblk) {
              std::memset(rs + it.nblk, 0, it.sc_row_stride - it.nblk);
            }
          }
        }
      };

      const size_t n_it = end - idx;
      const size_t n_thr = std::min<size_t>(8u, n_it);
      if (n_thr <= 1u || slab_sz < (16ull << 20)) {
        for (size_t i = 0; i < n_it; ++i) copy_one(i);
      } else {
        std::atomic<size_t> next_i{0};
        std::vector<std::thread> workers;
        workers.reserve(n_thr);
        for (size_t t = 0; t < n_thr; ++t) {
          workers.emplace_back([&]() {
            for (;;) {
              const size_t i = next_i.fetch_add(1u, std::memory_order_relaxed);
              if (i >= n_it) break;
              copy_one(i);
            }
          });
        }
        for (auto& th : workers) th.join();
      }
      idx = end;
    }
    std::atomic_thread_fence(std::memory_order_release);
    return true;
  }

  static constexpr size_t kMetalMaxIdxScoresBytes = 512ull << 20;  // 128 rows of a 1M text

  // The attention kernels hold 16 heads a threadgroup (ncm_head_band in metal_nemochonk.metal).
  [[nodiscard]] uint32_t mqa_head_bands() const noexcept {
    return static_cast<uint32_t>((arch_.n_heads + 15) / 16);
  }
  static constexpr int32_t kMetalMaxTopkTileRows = 128;
  static constexpr int32_t kTopkPartTokens = 4096;  // kNcmTopkPart

  struct MetalSlotState {
    int32_t cur_pos = 0;
    int32_t mtp_pos = 0;
    MtpLookback mtp_rows{};
    int32_t mtp_feed_from = 0;  // Places before this one get no look-back row
    std::vector<float> trunk_last_h;
    std::vector<float> mtp_last_h;
    catalyst_metal::MetalUmaAlloc gdp_ssm_buf{};
    catalyst_metal::MetalUmaAlloc gdp_conv_buf{};
    catalyst_metal::MetalUmaAlloc chunk_ptrs_buf{};
    catalyst_metal::MetalUmaAlloc chunk_f16_ptrs_buf{};
    std::vector<catalyst_metal::MetalUmaAlloc> kv_chunks;
    bool ckpt_valid = false;
    int32_t ckpt_pos = 0;
    MtpLookback ckpt_mtp_rows{};
    std::vector<uint8_t> ckpt_ssm;
    std::vector<uint8_t> ckpt_conv;
    std::vector<float> ckpt_trunk_h;
  };

  bool ensure_slot_gdp_backed_metal(MetalSlotState& sl, std::string& err) {
    if (n_gdp_layers_ <= 0) return true;
    if (sl.gdp_ssm_buf.size > 0 && sl.gdp_conv_buf.size > 0) return true;
    const size_t ssm_total = static_cast<size_t>(n_gdp_layers_) * gdp_ssm_layer_bytes_;
    const size_t conv_total = static_cast<size_t>(n_gdp_layers_) * gdp_conv_layer_bytes_;
    if (sl.gdp_ssm_buf.size == 0) {
      if (!metal_dev_.alloc_shared(ssm_total, sl.gdp_ssm_buf, err)) return false;
      std::memset(sl.gdp_ssm_buf.host_ptr, 0, sl.gdp_ssm_buf.size);
    }
    if (sl.gdp_conv_buf.size == 0) {
      if (!metal_dev_.alloc_shared(conv_total, sl.gdp_conv_buf, err)) {
        metal_dev_.free_shared(sl.gdp_ssm_buf);
        return false;
      }
      std::memset(sl.gdp_conv_buf.host_ptr, 0, sl.gdp_conv_buf.size);
    }
    return true;
  }

  bool ensure_gdp_trace_backed_metal(std::string& err) {
    if (n_gdp_layers_ <= 0) return true;
    if (m_gdp_ssm_trace_buf_.size > 0 && m_gdp_conv_trace_buf_.size > 0) return true;
    const size_t ssm_total = static_cast<size_t>(n_gdp_layers_) * gdp_ssm_layer_bytes_ *
                             static_cast<size_t>(solospec::kMaxTreeNodes);
    const size_t conv_total = static_cast<size_t>(n_gdp_layers_) * gdp_conv_layer_bytes_ *
                              static_cast<size_t>(solospec::kMaxTreeNodes);
    if (m_gdp_ssm_trace_buf_.size == 0) {
      if (!metal_dev_.alloc_shared(ssm_total, m_gdp_ssm_trace_buf_, err)) return false;
    }
    if (m_gdp_conv_trace_buf_.size == 0) {
      if (!metal_dev_.alloc_shared(conv_total, m_gdp_conv_trace_buf_, err)) {
        metal_dev_.free_shared(m_gdp_ssm_trace_buf_);
        return false;
      }
    }
    return true;
  }

  bool upload_solospec_lora_metal(const solospec::SoloSpecAdapter& adapter, std::string& err) {
    metal_dev_.free_shared(m_solospec_lora_slab_);
    const size_t n_total = static_cast<size_t>(arch_.n_blocks);
    m_lora_layers_.assign(n_total, DevLoraLayer{});
    size_t total_bytes = 0;
    const size_t limit_layers = std::min(adapter.layers.size(), n_total);
    for (size_t li = 0; li < limit_layers; ++li) {
      total_bytes = align_up(total_bytes, 256u);
      total_bytes += lora_layer_bytes(adapter.layers[li]);
    }
    if (total_bytes == 0u) return true;
    if (!metal_dev_.alloc_shared(align_up(total_bytes, 4096u), m_solospec_lora_slab_, err)) {
      return false;
    }
    size_t off = 0;
    for (size_t li = 0; li < limit_layers; ++li) {
      off = align_up(off, 256u);
      if (!write_lora_layer_to_slab(
              adapter.layers[li], m_solospec_lora_slab_.host_bytes(), m_solospec_lora_slab_.gpu_addr,
              off, m_lora_layers_[li], err)) {
        return false;
      }
    }
    std::atomic_thread_fence(std::memory_order_release);
    return true;
  }

  bool ensure_dsa_kv_backed_metal(MetalSlotState& sl, int32_t needed_tokens, std::string& err) {
    if (n_dsa_layers_ <= 0 || needed_tokens <= 0) return true;
    const size_t need_chunks =
        (static_cast<size_t>(needed_tokens) + m_kv_chunk_tokens_ - 1u) / m_kv_chunk_tokens_;
    if (need_chunks > m_kv_max_chunks_) {
      err = "NemoChonk Metal elastic KV chunk outside max_ctx reservation";
      return false;
    }
    const bool need_f16_ptrs = (n_dsa_tq4_layers_ > 0 && n_dsa_f16_layers_ > 0);
    if (!sl.chunk_ptrs_buf.valid()) {
      if (!metal_dev_.alloc_shared(m_kv_max_chunks_ * sizeof(uint64_t), sl.chunk_ptrs_buf, err)) {
        return false;
      }
      std::memset(sl.chunk_ptrs_buf.host_ptr, 0, sl.chunk_ptrs_buf.size);
    }
    if (need_f16_ptrs && !sl.chunk_f16_ptrs_buf.valid()) {
      if (!metal_dev_.alloc_shared(m_kv_max_chunks_ * sizeof(uint64_t), sl.chunk_f16_ptrs_buf, err)) {
        return false;
      }
      std::memset(sl.chunk_f16_ptrs_buf.host_ptr, 0, sl.chunk_f16_ptrs_buf.size);
    }
    auto* ptrs = reinterpret_cast<uint64_t*>(sl.chunk_ptrs_buf.host_ptr);
    auto* f16_ptrs = need_f16_ptrs
                         ? reinterpret_cast<uint64_t*>(sl.chunk_f16_ptrs_buf.host_ptr)
                         : nullptr;
    while (sl.kv_chunks.size() < need_chunks) {
      catalyst_metal::MetalUmaAlloc ch{};
      if (!metal_dev_.alloc_shared(m_chunk_total_bytes_, ch, err)) return false;
      const size_t ci = sl.kv_chunks.size();
      ptrs[ci] = ch.gpu_addr;
      if (f16_ptrs) f16_ptrs[ci] = ch.gpu_addr + m_kv_f16_base_off_;
      sl.kv_chunks.push_back(ch);
    }
    return true;
  }

  void metal_layer_kv_layout(
      const MetalSlotState& sl,
      int32_t dsa_idx,
      bool is_multi,
      uint64_t& out_chunk_ptrs_va,
      int32_t& out_pool_idx,
      size_t& out_layer_stride,
      size_t& out_half_bytes,
      bool& out_tq4) const noexcept {
    out_tq4 = layer_kv_is_tq4(dsa_idx);
    out_pool_idx = layer_kv_pool_idx(dsa_idx);
    if (out_tq4) {
      out_layer_stride = m_chunk_tq4_layer_bytes_;
      out_half_bytes = m_kv_half_tq4_bytes_;
      out_chunk_ptrs_va = is_multi
                              ? (m_scratch_buf_.gpu_addr + sc_.slot_k_ptrs_off)
                              : sl.chunk_ptrs_buf.gpu_addr;
    } else {
      out_layer_stride = m_chunk_f16_layer_bytes_;
      out_half_bytes = m_kv_half_f16_bytes_;
      const bool split_ptrs = (n_dsa_tq4_layers_ > 0 && n_dsa_f16_layers_ > 0);
      out_chunk_ptrs_va = is_multi
                              ? (m_scratch_buf_.gpu_addr + (split_ptrs ? sc_.slot_v_ptrs_off : sc_.slot_k_ptrs_off))
                              : (split_ptrs ? sl.chunk_f16_ptrs_buf.gpu_addr : sl.chunk_ptrs_buf.gpu_addr);
    }
  }

  bool ensure_idx_scores_backed_metal(size_t need_bytes, std::string& err) {
    if (need_bytes <= m_idx_scores_buf_.size && m_idx_scores_buf_.host_ptr) return true;
    metal_dev_.free_shared(m_idx_scores_buf_);
    const size_t alloc_bytes = align_up(std::max<size_t>(4096u, need_bytes), 4096u);
    return metal_dev_.alloc_shared(alloc_bytes, m_idx_scores_buf_, err);
  }

  bool alloc_runtime_state_metal(std::string& err) {
    if (!validate_arch_for_gpu(err)) return false;
    const size_t gdp_ssm_layer = static_cast<size_t>(arch_.gdp_n_v_heads) *
                                 arch_.gdp_v_head_dim * arch_.gdp_qk_head_dim * sizeof(float);
    const size_t conv_dim = static_cast<size_t>(arch_.gdp_n_qk_heads) * arch_.gdp_qk_head_dim *
                                (1u + static_cast<size_t>(arch_.gdp_num_householder)) +
                            static_cast<size_t>(arch_.gdp_n_v_heads) * arch_.gdp_v_head_dim *
                                static_cast<size_t>(arch_.gdp_num_householder);
    gdp_ssm_layer_bytes_ = gdp_ssm_layer;
    gdp_conv_layer_bytes_ = static_cast<size_t>(arch_.gdp_conv_k - 1) * conv_dim * sizeof(float);

    const int32_t n_slots = std::max<int32_t>(1, opts_.max_slots);
    mslots_.clear();
    for (int32_t si = 0; si < n_slots; ++si) mslots_.emplace_back();
    metal_elastic_kv_active_ = (n_dsa_layers_ > 0 && opts_.elastic_kv);

    if (n_dsa_layers_ > 0) {
      m_kv_chunk_tokens_ = (opts_.max_ctx <= 256) ? 16u : 4096u;
      m_kv_chunk_shift_ = (m_kv_chunk_tokens_ == 16u) ? 4 : 12;
      m_kv_chunk_mask_ = static_cast<int32_t>(m_kv_chunk_tokens_ - 1u);
      m_kv_max_chunks_ =
          (static_cast<size_t>(opts_.max_ctx) + m_kv_chunk_tokens_ - 1u) / m_kv_chunk_tokens_;
      m_kv_half_tq4_bytes_ = (n_dsa_tq4_layers_ > 0)
                                 ? align_up(m_kv_chunk_tokens_ * static_cast<size_t>(nemochonk_kernels::kNcTq4KvRowBytes), 256u)
                                 : 0u;
      m_kv_half_f16_bytes_ = (n_dsa_f16_layers_ > 0)
                                 ? align_up(m_kv_chunk_tokens_ * static_cast<size_t>(arch_.head_dim) * sizeof(uint16_t), 256u)
                                 : 0u;
      m_idx_half_bytes_ =
          (n_dsa_idx_layers_ > 0) ? align_up(m_kv_chunk_tokens_ * idx_row_bytes(), 256u) : 0u;
      m_chunk_tq4_layer_bytes_ = 2u * m_kv_half_tq4_bytes_;
      m_chunk_f16_layer_bytes_ = 2u * m_kv_half_f16_bytes_;
      m_kv_f16_base_off_ = static_cast<size_t>(n_dsa_tq4_layers_) * m_chunk_tq4_layer_bytes_;
      m_idx_base_off_ = m_kv_f16_base_off_ + static_cast<size_t>(n_dsa_f16_layers_) * m_chunk_f16_layer_bytes_;
      m_chunk_total_bytes_ =
          m_idx_base_off_ + static_cast<size_t>(n_dsa_idx_layers_) * m_idx_half_bytes_;
      if (!opts_.elastic_kv) {
        for (int32_t si = 0; si < n_slots; ++si) {
          if (!ensure_dsa_kv_backed_metal(mslots_[static_cast<size_t>(si)], opts_.max_ctx, err)) {
            return false;
          }
        }
      }
    }
    for (auto& sl : mslots_) {
      sl.trunk_last_h.assign(static_cast<size_t>(arch_.dim), 0.0f);
      sl.mtp_last_h.assign(static_cast<size_t>(arch_.dim), 0.0f);
    }

    const size_t M = static_cast<size_t>(std::max({opts_.max_batch, n_slots, solospec::kMaxTreeNodes}));
    const size_t D = static_cast<size_t>(arch_.dim);
    const int32_t gdp_qk_heads = std::max(arch_.gdp_n_v_heads, arch_.gdp_n_qk_heads);
    const int32_t gdp_q_dim = gdp_qk_heads * arch_.gdp_qk_head_dim;
    const int32_t gdp_k_dim = arch_.gdp_num_householder * gdp_qk_heads * arch_.gdp_qk_head_dim;
    const int32_t gdp_v_dim = arch_.gdp_num_householder * arch_.gdp_n_v_heads * arch_.gdp_v_head_dim;
    const int32_t gdp_gate_dim = arch_.gdp_n_v_heads * arch_.gdp_v_head_dim;
    const int32_t dsa_q_dim = arch_.n_heads * arch_.head_dim;
    const int32_t dsa_kv_dim = arch_.n_kv_heads * arch_.head_dim;
    const size_t q_cap = static_cast<size_t>(std::max({gdp_q_dim, dsa_q_dim, 4096}));
    const size_t k_cap = static_cast<size_t>(std::max({gdp_k_dim, dsa_kv_dim, 9216}));
    const size_t v_cap = static_cast<size_t>(std::max({gdp_v_dim, dsa_kv_dim, 4608}));
    const size_t decay_cap = static_cast<size_t>(std::max<int32_t>(arch_.gdp_n_v_heads, 256));
    const size_t beta_cap =
        static_cast<size_t>(std::max<int32_t>(arch_.gdp_num_householder * arch_.gdp_n_v_heads, 256));
    const size_t gate_cap = static_cast<size_t>(std::max<int32_t>(gdp_gate_dim, 1536));
    const size_t attn_out_cap = static_cast<size_t>(std::max({gdp_gate_dim, dsa_q_dim, 4096}));
    const size_t max_k =
        static_cast<size_t>(std::max({arch_.dense_ffn_dim, arch_.expert_hidden_dim, 2 * arch_.dim, 9216,
                                       gdp_k_dim, gdp_q_dim, dsa_q_dim}));
    const size_t max_moe_k = static_cast<size_t>(std::max<int32_t>(arch_.top_k, 64));
    const size_t moe_pairs_cap =
        std::max<size_t>(M * static_cast<size_t>(arch_.top_k),
                         static_cast<size_t>(solospec::kMaxBlockSize) * max_moe_k);
    size_t off = 0;
    auto carve = [&](size_t bytes, size_t& out_off) {
      off = align_up(off, 256u);
      out_off = off;
      off += bytes;
    };
    carve(M * sizeof(int32_t), sc_.tok_off);
    carve(M * static_cast<size_t>(arch_.num_residuals) * D * sizeof(float), sc_.streams_off);
    carve(M * D * sizeof(float), sc_.norm1_f32_off);
    carve(M * max_k * sizeof(int8_t), sc_.x_qs_off);
    carve(M * (max_k / 32u) * sizeof(float), sc_.x_qd_off);
    carve(M * D * sizeof(float), sc_.norm2_f32_off);
    carve(M * D * sizeof(int8_t), sc_.x2_qs_off);
    carve(M * (D / 32u) * sizeof(float), sc_.x2_qd_off);

    carve(M * q_cap * sizeof(float), sc_.q_off);
    carve(M * q_cap * sizeof(float), sc_.q_rot_off);
    carve(M * k_cap * sizeof(float), sc_.k_off);
    carve(M * v_cap * sizeof(float), sc_.v_off);
    carve(M * decay_cap * sizeof(float), sc_.decay_off);
    carve(M * beta_cap * sizeof(float), sc_.beta_off);
    carve(M * gate_cap * sizeof(float), sc_.gate_off);
    carve(M * attn_out_cap * sizeof(float), sc_.attn_out_off);
    carve(M * D * sizeof(float), sc_.upd1_off);
    carve(M * D * sizeof(float), sc_.upd2_off);

    m_flash_split_rows_cap_ = std::max<int32_t>(16, std::min<int32_t>(static_cast<int32_t>(M), 32));
    const size_t split_meta = static_cast<size_t>(m_flash_split_rows_cap_) * kMetalMaxFlashSplits *
                              static_cast<size_t>(arch_.n_heads);
    carve(split_meta * sizeof(float), sc_.flash_part_m_off);
    carve(split_meta * sizeof(float), sc_.flash_part_l_off);
    carve(split_meta * static_cast<size_t>(arch_.head_dim) * sizeof(float), sc_.flash_part_o_off);

    carve(M * static_cast<size_t>(arch_.dense_ffn_dim) * sizeof(float), sc_.ffn_h_off);
    carve(M * static_cast<size_t>(arch_.n_experts) * sizeof(float), sc_.router_logits_off);
    carve(moe_pairs_cap * sizeof(int32_t), sc_.topk_ids_off);
    carve(moe_pairs_cap * sizeof(float), sc_.topk_w_off);
    carve(M * static_cast<size_t>(arch_.moe_latent_dim) * sizeof(float), sc_.lat_in_off);
    moe_act_bytes_ = moe_pairs_cap * static_cast<size_t>(arch_.expert_hidden_dim) * sizeof(uint16_t);
    carve(std::max<size_t>(moe_act_bytes_,
                           M * static_cast<size_t>(std::max<int32_t>(16384, gdp_q_dim + gdp_k_dim + gdp_v_dim)) *
                               sizeof(uint16_t)),
          sc_.moe_act_off);
    carve(moe_pairs_cap * static_cast<size_t>(arch_.moe_latent_dim) * sizeof(float), sc_.moe_lat_part_off);
    carve(M * static_cast<size_t>(arch_.moe_latent_dim) * sizeof(float), sc_.lat_out_off);
    carve((static_cast<size_t>(arch_.n_experts) + 1u) * sizeof(int32_t), sc_.moe_goff_off);
    carve(moe_pairs_cap * sizeof(int32_t), sc_.moe_gm_off);
    carve(moe_pairs_cap * sizeof(int32_t), sc_.moe_gslot_off);
    carve(moe_pairs_cap * sizeof(float), sc_.moe_gw_off);
    const size_t fitq2_max_k = static_cast<size_t>(std::max<int32_t>(arch_.moe_latent_dim, arch_.expert_hidden_dim));
    carve(moe_pairs_cap * fitq2_max_k * sizeof(uint16_t), sc_.fitq2_rot_off);
    carve(moe_pairs_cap * sizeof(float), sc_.fitq2_sum_off);
    carve((moe_pairs_cap + static_cast<size_t>(arch_.n_experts)) * fitq2_max_k * sizeof(uint16_t), sc_.fitq2_pack_off);
    fitq2_input_stride_ = align_up((M + 1u) * max_k * sizeof(uint16_t), 256u);
    fitq2_sum_stride_ = align_up(M * sizeof(float), 256u);
    carve(static_cast<size_t>(kFitq2InputSlots) * fitq2_input_stride_, sc_.fitq2_dense_rot_off);
    carve(static_cast<size_t>(kFitq2InputSlots) * fitq2_input_stride_, sc_.fitq2_dense_pack_off);
    carve(static_cast<size_t>(kFitq2InputSlots) * fitq2_sum_stride_, sc_.fitq2_dense_sum_off);
    carve(fitq2_sum_stride_, sc_.help_sum_off);
    mtp_feed_rows_cap_ = std::min<size_t>(M, 512u);
    if (has_mtp()) {
      carve(mtp_feed_rows_cap_ * static_cast<size_t>(arch_.dim) * sizeof(float), sc_.mtp_feed_h_off);
      carve(mtp_feed_rows_cap_ * 2u * static_cast<size_t>(arch_.dim) * sizeof(float), sc_.mtp_feed_cat_off);
    }
    // Rotated outputs that wait side by side: q, k, v and gate, or an up projection and the latent one.
    size_t fitq2_out_rows = 0;
    fitq2_trunk_ = !dev_blocks_.empty();
    for (const auto& b : dev_blocks_) {
      auto rows = [](std::initializer_list<const DevMatrix*> mats) {
        size_t n = 0;
        for (const auto* m : mats) n += m->svh_va ? static_cast<size_t>(m->rows) : 0u;
        return n;
      };
      fitq2_out_rows = std::max({fitq2_out_rows, rows({&b.attn_q, &b.attn_k, &b.attn_v, &b.attn_gate}),
                                 rows({&b.ffn_up_shexp, &b.ffn_latent_down}), rows({&b.ffn_up}), rows({&b.ffn_down}),
                                 rows({&b.ffn_down_shexp}), rows({&b.ffn_latent_up}), rows({&b.attn_out}),
                                 rows({&b.idx_q_b}), rows({&b.idx_k}), rows({&b.idx_proj}), rows({&b.nextn_eh_proj})});
      if (!b.is_mtp && !fitq2_two_sided(b.attn_q)) fitq2_trunk_ = false;
    }
    fitq2_trunk_ = fitq2_trunk_ && mk_.wide_step && mk_.wide_norm && mk_.fitq2_dense_mid;
    carve(M * fitq2_out_rows * sizeof(float), sc_.fitq2_dense_out_off);
    carve(M * ((D + 255u) / 256u) * 2u * sizeof(float), sc_.wide_squares_off);

    carve(M * D * sizeof(float), sc_.idx_qnorm_off);
    carve(M * static_cast<size_t>(arch_.dsa_n_heads * arch_.dsa_head_dim) * sizeof(float), sc_.idx_q_off);
    carve(M * static_cast<size_t>(arch_.dsa_n_heads * arch_.dsa_head_dim) * sizeof(float), sc_.idx_q_rot_off);
    carve(M * static_cast<size_t>(arch_.dsa_n_heads * arch_.dsa_head_dim) * sizeof(float), sc_.idx_q_pack_off);
    carve(M * static_cast<size_t>(arch_.dsa_head_dim) * sizeof(float), sc_.idx_k_off);
    carve(M * static_cast<size_t>(arch_.dsa_n_heads) * sizeof(float), sc_.idx_w_off);
    carve(M * static_cast<size_t>(arch_.dsa_topk) * sizeof(int32_t), sc_.idx_topk_off);
    const size_t tk_rows = static_cast<size_t>(std::max<int32_t>(kMetalMaxTopkTileRows, n_slots));
    carve(M * sizeof(int32_t), sc_.dsa_topk_seq_lens_off);
    carve(tk_rows * 8u * sizeof(uint32_t), sc_.dsa_topk_state_off);
    carve(tk_rows * 2048u * sizeof(uint32_t), sc_.dsa_topk_hist_off);
    carve(tk_rows * (static_cast<size_t>(opts_.max_ctx) / kTopkPartTokens + 2u) * 2u * sizeof(uint32_t), sc_.dsa_topk_counts_off);

    const size_t ns = static_cast<size_t>(n_slots);
    const size_t ng = static_cast<size_t>(std::max(1, n_gdp_layers_));
    carve(ng * ns * sizeof(uint64_t), sc_.slot_conv_ptrs_off);
    carve(ng * ns * sizeof(uint64_t), sc_.slot_ssm_ptrs_off);
    carve(ns * sizeof(uint64_t), sc_.slot_k_ptrs_off);
    carve(ns * sizeof(uint64_t), sc_.slot_v_ptrs_off);
    carve(std::max<size_t>(ns, static_cast<size_t>(std::max(1, n_dsa_layers_))) * sizeof(int32_t),
          sc_.slot_pos_arr_off);
    carve(ns * sizeof(int32_t), sc_.slot_topk_row_arr_off);
    carve(ns * sizeof(int32_t), sc_.slot_sparse_ids_off);
    carve(ns * sizeof(int32_t), sc_.slot_sparse_seq_lens_off);

    carve(static_cast<size_t>(solospec::kMaxTreeNodes) * sizeof(int32_t), sc_.tree_parent_off);
    carve(static_cast<size_t>(solospec::kMaxTreeNodes) * sizeof(uint32_t), sc_.tree_ancestry_off);
    carve(static_cast<size_t>(solospec::kMaxBlockSize) * sizeof(float), sc_.draft_depth_w_off);
    carve(4u * 16u * 128u * sizeof(float), sc_.lora_tmp_off);

    carve(D * sizeof(float), sc_.trunk_last_h_off);
    carve(D * sizeof(float), sc_.mtp_last_h_off);
    carve(2u * D * sizeof(float), sc_.mtp_cat_off);
    carve(D * sizeof(float), sc_.mtp_res_off);
    carve(M * sizeof(int32_t), sc_.argmax_off);

    if (!metal_dev_.alloc_shared(align_up(off, 4096u), m_scratch_buf_, err)) return false;
    const size_t min_logits = static_cast<size_t>(
        std::max<int32_t>(solospec::kMaxBlockSize, solospec::kMaxTreeNodes));
    const size_t logit_rows_cap = std::max<size_t>(min_logits, ns);
    if (!metal_dev_.alloc_shared(logit_rows_cap * static_cast<size_t>(arch_.vocab_size) * sizeof(float),
                                 m_logits_buf_, err)) {
      return false;
    }
    return true;
  }

  bool restore_gdp_from_trace_metal(MetalSlotState& sl, int32_t keep_idx, std::string& err) {
    if (n_gdp_layers_ <= 0 || !m_gdp_ssm_trace_buf_.host_ptr || !sl.gdp_ssm_buf.gpu_addr ||
        keep_idx < 0 || keep_idx >= solospec::kMaxTreeNodes) {
      return true;
    }
    catalyst_metal::MetalBurstBuilder burst(metal_dev_);
    if (!burst.begin(err)) return false;
    auto push_copy = [&](uint64_t src_va, uint64_t dst_va, size_t n_bytes) -> bool {
      const int32_t n_f32 = static_cast<int32_t>(n_bytes / sizeof(float));
      const uint32_t gx = static_cast<uint32_t>(((n_f32 + 3) / 4 + 255) / 256);
      return burst.push_args(*mk_.copy_f32, gx, 1u, 1u, 256u, 1u, 1u, true, err,
                             src_va, dst_va, n_f32);
    };
    const size_t trace_slots = static_cast<size_t>(solospec::kMaxTreeNodes);
    for (int32_t g = 0; g < n_gdp_layers_; ++g) {
      const size_t ssm_slot = (static_cast<size_t>(g) * trace_slots + static_cast<size_t>(keep_idx)) * gdp_ssm_layer_bytes_;
      const size_t ssm_dst = static_cast<size_t>(g) * gdp_ssm_layer_bytes_;
      const size_t conv_slot = (static_cast<size_t>(g) * trace_slots + static_cast<size_t>(keep_idx)) * gdp_conv_layer_bytes_;
      const size_t conv_dst = static_cast<size_t>(g) * gdp_conv_layer_bytes_;
      if (!push_copy(m_gdp_ssm_trace_buf_.gpu_addr + ssm_slot, sl.gdp_ssm_buf.gpu_addr + ssm_dst, gdp_ssm_layer_bytes_) ||
          !push_copy(m_gdp_conv_trace_buf_.gpu_addr + conv_slot, sl.gdp_conv_buf.gpu_addr + conv_dst, gdp_conv_layer_bytes_)) {
        return false;
      }
    }
    return burst.submit_and_wait(err);
  }

  bool forward_trunk_chunk(
      std::span<const int32_t> tokens,
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_last_logits,
      std::vector<float>* out_all_h,
      std::string& err,
      std::vector<std::vector<float>>* out_all_logits = nullptr,
      const VisionScatterView* vis_scatter = nullptr) {
    return forward_trunk_chunk_metal_impl(tokens, n_logit_rows, out_argmax, out_last_logits, out_all_h,
                                          std::span<const int32_t>{}, out_all_logits, false, err,
                                          vis_scatter);
  }

 public:
  [[nodiscard]] bool has_vision() const noexcept { return m_vis_loaded_; }
  [[nodiscard]] size_t vision_weights_bytes() const noexcept {
    return m_vis_loaded_ ? m_vis_weights_.total_bytes : 0u;
  }
  [[nodiscard]] int32_t vision_max_image_tokens() const noexcept { return m_vis_max_image_tokens_; }

  bool load_vision_model(const std::filesystem::path& path, int32_t max_image_tokens, std::string& err) {
    if (!model_loaded_) {
      err = "NemoChonkAqlEngine: load_model must run before load_vision_model";
      return false;
    }
    if (!mk_.vis_bf16_wmma64 || !mk_.vis_rope2d_f32 || !mk_.vis_rmsnorm_bf16 ||
        !mk_.vis_attn_hd128_f32 || !mk_.vis_swiglu_bf16 || !mk_.vis_gelu_tanh_bf16 ||
        !mk_.vis_patch_merge_bf16 || !mk_.vis_scatter_streams) {
      err = "NemoChonkAqlEngine: Metal library missing Pixtral vision kernels (k_pixtral_* / k_muse_vis_bf16_wmma64 / k_nc_scatter_embeds_streams_f32)";
      return false;
    }
    const int32_t eff_max_tokens = std::clamp<int32_t>(max_image_tokens, 64, 4096);
    pixtral_vision::PixtralWeightsLayout next{};
    catalyst_metal::MetalUmaAlloc next_slab{};
    const bool ok = pixtral_vision::load_pixtral_weights_to_slab(
        path, next,
        [&](size_t bytes, uint64_t& base_va, std::string& aerr) -> bool {
          if (!metal_dev_.alloc_shared(std::max<size_t>(4096u, bytes), next_slab, aerr)) {
            return false;
          }
          base_va = next_slab.gpu_addr;
          return true;
        },
        [&](size_t off, const void* src, size_t bytes, std::string&) -> bool {
          std::memcpy(next_slab.host_bytes() + off, src, bytes);
          return true;
        },
        err);
    if (!ok) {
      metal_dev_.free_shared(next_slab);
      return false;
    }
    if (next.cfg.text_hidden_size != arch_.dim) {
      metal_dev_.free_shared(next_slab);
      err = "NemoChonkAqlEngine: Pixtral text_hidden_size mismatch with loaded GGUF";
      return false;
    }
    const int32_t cap_patches = std::max<int32_t>(1024, eff_max_tokens * next.cfg.merge_area());
    const auto sc_layout = pixtral_vision::PixtralScratchLayout::Build(cap_patches, next.cfg);
    catalyst_metal::MetalUmaAlloc next_scratch{};
    if (!metal_dev_.alloc_shared(sc_layout.total_bytes, next_scratch, err)) {
      metal_dev_.free_shared(next_slab);
      return false;
    }
    std::atomic_thread_fence(std::memory_order_release);
    metal_dev_.free_shared(m_vis_weights_slab_);
    metal_dev_.free_shared(m_vis_scratch_slab_);
    m_vis_weights_slab_ = std::move(next_slab);
    m_vis_scratch_slab_ = std::move(next_scratch);
    m_vis_weights_ = std::move(next);
    m_vis_scratch_layout_ = sc_layout;
    m_vis_max_image_tokens_ = eff_max_tokens;
    m_vis_loaded_ = true;
    return true;
  }

  bool encode_vision_images(
      std::span<const pixtral_vision::PreprocessedPixtralImage> images,
      std::vector<float>& out_embeds_f32,
      double& out_encode_ms,
      std::string& err) {
    out_embeds_f32.clear();
    out_encode_ms = 0.0;
    if (!m_vis_loaded_) {
      err = "NemoChonkAqlEngine: vision model not loaded";
      return false;
    }
    if (images.empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const auto& cfg = m_vis_weights_.cfg;
    const auto& sc = m_vis_scratch_layout_;
    const int32_t D = cfg.hidden_size;
    const int32_t F = cfg.intermediate_size;
    const int32_t H = cfg.num_heads;
    const int32_t hd = cfg.head_dim;
    const int32_t TD = cfg.text_hidden_size;
    const int32_t pdim = cfg.patch_dim();
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    auto sva = [&](size_t off) -> uint64_t { return m_vis_scratch_slab_.gpu_addr + off; };

    size_t total_merged = 0;
    for (const auto& img : images) total_merged += static_cast<size_t>(img.num_merged_tokens);
    out_embeds_f32.reserve(total_merged * static_cast<size_t>(TD));

    std::vector<float> rope_cos, rope_sin;
    for (const auto& img : images) {
      const int32_t S = img.num_patches;
      const int32_t N = img.num_merged_tokens;
      if (S <= 0 || N <= 0 || S > sc.cap_patches) {
        err = "NemoChonkAqlEngine: image patch count exceeds vision scratch capacity";
        return false;
      }
      if (img.pixel_values_bf16.size() != static_cast<size_t>(S) * static_cast<size_t>(pdim)) {
        err = "NemoChonkAqlEngine: image pixel_values_bf16 size mismatch";
        return false;
      }
      pixtral_vision::build_pixtral_rope_tables(img.grid_h, img.grid_w, cfg, rope_cos, rope_sin);
      const auto merge_idx = pixtral_vision::build_pixtral_patch_merge_src_indices(
          img.grid_h, img.grid_w, cfg.spatial_merge_size);

      uint8_t* sb = m_vis_scratch_slab_.host_bytes();
      std::memcpy(sb + sc.pixel_bf16_off, img.pixel_values_bf16.data(),
                  img.pixel_values_bf16.size() * sizeof(uint16_t));
      std::memcpy(sb + sc.merge_src_idx_off, merge_idx.data(), merge_idx.size() * sizeof(int32_t));
      std::memcpy(sb + sc.rope_cos_off, rope_cos.data(), rope_cos.size() * sizeof(float));
      std::memcpy(sb + sc.rope_sin_off, rope_sin.data(), rope_sin.size() * sizeof(float));
      std::atomic_thread_fence(std::memory_order_release);

      catalyst_metal::MetalBurstBuilder burst(metal_dev_);
      if (!burst.begin(err)) return false;

      auto emit_gemm = [&](uint64_t x_bf16, uint64_t w_bf16, uint64_t out_f32, uint64_t out_bf16,
                           int32_t M, int32_t No, int32_t Ko, int32_t add_res) -> bool {
        return burst.push_args(*mk_.vis_bf16_wmma64,
                               static_cast<uint32_t>((No + 63) / 64),
                               static_cast<uint32_t>((M + 63) / 64), 1u,
                               128u, 1u, 1u, true, err,
                               x_bf16, w_bf16, uint64_t{0}, out_f32, out_bf16,
                               M, No, Ko, add_res, 0);
      };
      auto emit_rmsnorm = [&](uint64_t in_f32, uint64_t norm_w, uint64_t out_bf16,
                              int32_t rows, int32_t dim, float eps, int32_t write_in_f32) -> bool {
        return burst.push_args(*mk_.vis_rmsnorm_bf16,
                               static_cast<uint32_t>(rows), 1u, 1u,
                               256u, 1u, 1u, true, err,
                               in_f32, uint64_t{0}, norm_w, out_bf16,
                               rows, dim, eps, write_in_f32);
      };

      // 1. patch_conv -> in-place ln_pre (residual entering layer 0 is ln_pre(patch_conv(x)))
      if (!emit_gemm(sva(sc.pixel_bf16_off), m_vis_weights_.patch_conv_w,
                     sva(sc.hidden_f32_off), 0ull, S, D, pdim, 0) ||
          !emit_rmsnorm(sva(sc.hidden_f32_off), m_vis_weights_.ln_pre_w,
                        0ull, S, D, cfg.norm_eps, /*write_in_f32=*/1)) {
        return false;
      }

      // 2. 30 Pixtral ViT layers (bidirectional attention + 2D RoPE + SwiGLU)
      for (int32_t l = 0; l < cfg.num_layers; ++l) {
        const auto& lp = m_vis_weights_.layers[static_cast<size_t>(l)];
        if (!emit_rmsnorm(sva(sc.hidden_f32_off), lp.attn_norm_w,
                          sva(sc.norm_bf16_off), S, D, cfg.norm_eps, /*write_in_f32=*/0) ||
            !emit_gemm(sva(sc.norm_bf16_off), lp.wq, sva(sc.q_f32_off), 0ull, S, D, D, 0) ||
            !emit_gemm(sva(sc.norm_bf16_off), lp.wk, sva(sc.k_f32_off), 0ull, S, D, D, 0) ||
            !emit_gemm(sva(sc.norm_bf16_off), lp.wv, sva(sc.v_f32_off), 0ull, S, D, D, 0) ||
            !burst.push_args(*mk_.vis_rope2d_f32,
                             static_cast<uint32_t>(S), static_cast<uint32_t>(H), 1u,
                             static_cast<uint32_t>(hd / 2), 1u, 1u, true, err,
                             sva(sc.q_f32_off), sva(sc.k_f32_off),
                             sva(sc.rope_cos_off), sva(sc.rope_sin_off),
                             S, H, hd) ||
            !burst.push_args(*mk_.vis_attn_hd128_f32,
                             static_cast<uint32_t>((S + 31) / 32), static_cast<uint32_t>(H), 1u,
                             128u, 1u, 1u, true, err,
                             sva(sc.q_f32_off), sva(sc.k_f32_off), sva(sc.v_f32_off),
                             sva(sc.norm_bf16_off), S, H, attn_scale) ||
            !emit_gemm(sva(sc.norm_bf16_off), lp.wo, sva(sc.hidden_f32_off), 0ull, S, D, D, 1) ||
            !emit_rmsnorm(sva(sc.hidden_f32_off), lp.ffn_norm_w,
                          sva(sc.norm_bf16_off), S, D, cfg.norm_eps, /*write_in_f32=*/0) ||
            !emit_gemm(sva(sc.norm_bf16_off), lp.w1, sva(sc.gate_f32_off), 0ull, S, F, D, 0) ||
            !emit_gemm(sva(sc.norm_bf16_off), lp.w3, sva(sc.q_f32_off), 0ull, S, F, D, 0) ||
            !burst.push_args(*mk_.vis_swiglu_bf16,
                             static_cast<uint32_t>((S * F + 255) / 256), 1u, 1u,
                             256u, 1u, 1u, true, err,
                             sva(sc.gate_f32_off), sva(sc.q_f32_off),
                             sva(sc.mlp_bf16_off), S * F) ||
            !emit_gemm(sva(sc.mlp_bf16_off), lp.w2, sva(sc.hidden_f32_off), 0ull, S, D, F, 1)) {
          return false;
        }
      }

      // 3. pre_mm_projector_norm + 2x2 patch merge + merging_layer + w_in -> GELU(tanh) -> w_out
      if (!burst.push_args(*mk_.vis_patch_merge_bf16,
                           static_cast<uint32_t>(N), 4u, 1u,
                           256u, 1u, 1u, true, err,
                           sva(sc.hidden_f32_off), sva(sc.merge_src_idx_off),
                           m_vis_weights_.pre_mm_projector_norm_w, sva(sc.merged_bf16_off),
                           N, D, cfg.projector_norm_eps) ||
          !emit_gemm(sva(sc.merged_bf16_off), m_vis_weights_.merging_layer_w,
                     0ull, sva(sc.proj_bf16_off), N, D, cfg.merged_hidden_size(), 0) ||
          !emit_gemm(sva(sc.proj_bf16_off), m_vis_weights_.adapter_w_in,
                     sva(sc.ad1_f32_off), 0ull, N, TD, D, 0) ||
          !burst.push_args(*mk_.vis_gelu_tanh_bf16,
                           static_cast<uint32_t>((N * TD + 255) / 256), 1u, 1u,
                           256u, 1u, 1u, true, err,
                           sva(sc.ad1_f32_off), sva(sc.ad1_bf16_off), N * TD) ||
          !emit_gemm(sva(sc.ad1_bf16_off), m_vis_weights_.adapter_w_out,
                     sva(sc.out_f32_off), 0ull, N, TD, TD, 0)) {
        return false;
      }

      if (!burst.submit_and_wait(err)) return false;
      std::atomic_thread_fence(std::memory_order_acquire);
      const float* out_ptr = reinterpret_cast<const float*>(sb + sc.out_f32_off);
      out_embeds_f32.insert(out_embeds_f32.end(), out_ptr, out_ptr + static_cast<size_t>(N) * TD);
    }
    out_encode_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    return true;
  }

 private:

  bool forward_slots_metal(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> tokens,
      std::vector<int32_t>& out_argmax,
      std::vector<std::vector<float>>* out_logits,
      std::string& err) {
    return forward_trunk_chunk_metal_impl(tokens, static_cast<int32_t>(tokens.size()), out_argmax,
                                          nullptr, nullptr, slot_ids, out_logits, false, err);
  }

  bool emit_metal_moe_exps(
      catalyst_metal::MetalBurstBuilder& burst,
      const DevBlock& db,
      int32_t M,
      int32_t eff_topk,
      int32_t H_exp,
      int32_t L,
      std::string& err,
      const std::function<bool()>& beside_w1 = {},   // pushed with W1 and with W2, for work that
      const std::function<bool()>& beside_w2 = {}) {  // depends on neither
    auto sc_va = [&](size_t off) -> uint64_t { return m_scratch_buf_.gpu_addr + off; };
    if (db.ffn_up_exps.is_fitq2 && db.ffn_down_exps.is_fitq2) {
      // A two-sided expert leaves W1 in its rotated basis: _mid undoes that, activates and rotates
      // into W2's basis (in place of W2's prep), and _unrot undoes W2's before the experts are summed.
      const bool two_sided = db.ffn_up_exps.two_sided;
      if (two_sided && (!mk_.fitq2_moe_mid || !mk_.fitq2_moe_unrot)) {
        err = "NemoChonk Metal library missing the two-sided FITQ2 expert kernels (k_ncm_fitq2_moe_mid, _unrot)";
        return false;
      }
      auto emit_between = [&]() -> bool {
        if (!two_sided) {
          return burst.push_args(*mk_.fitq2_prep_act, static_cast<uint32_t>(eff_topk),
                                 static_cast<uint32_t>(M), 1u, 256u, 1u, 1u, true, err,
                                 db.ffn_down_exps.fm2e_va,
                                 uint64_t{0}, sc_va(sc_.moe_act_off), sc_va(sc_.topk_ids_off),
                                 sc_va(sc_.fitq2_rot_off), sc_va(sc_.fitq2_sum_off),
                                 M, eff_topk, H_exp, 0);
        }
        return burst.push_args(*mk_.fitq2_moe_mid, static_cast<uint32_t>(eff_topk),
                               static_cast<uint32_t>(M), 1u, 256u, 1u, 1u, true, err,
                               db.ffn_up_exps.fm2e_va, db.ffn_down_exps.fm2e_va,
                               sc_va(sc_.moe_act_off), sc_va(sc_.topk_ids_off),
                               sc_va(sc_.fitq2_rot_off), sc_va(sc_.fitq2_sum_off),
                               M, eff_topk, H_exp, arch_.clamp_scale);
      };
      auto emit_after = [&]() -> bool {
        return !two_sided ||
               burst.push_args(*mk_.fitq2_moe_unrot, static_cast<uint32_t>(eff_topk),
                               static_cast<uint32_t>(M), 1u, 256u, 1u, 1u, true, err,
                               db.ffn_down_exps.fm2e_va, sc_va(sc_.topk_ids_off),
                               sc_va(sc_.moe_lat_part_off), M, eff_topk, L);
      };
      const int32_t raw_out = two_sided ? 1 : 0;
      if (!burst.push_args(*mk_.fitq2_prep_act, static_cast<uint32_t>(eff_topk),
                           static_cast<uint32_t>(M), 1u, 256u, 1u, 1u, true, err,
                           db.ffn_up_exps.fm2e_va,
                           sc_va(sc_.lat_in_off), uint64_t{0}, sc_va(sc_.topk_ids_off),
                           sc_va(sc_.fitq2_rot_off), sc_va(sc_.fitq2_sum_off),
                           M, eff_topk, L, 1)) {
        return false;
      }
      if (db.ffn_up_exps.all_t3p5 && db.ffn_down_exps.all_t3p5 && mk_.fitq2_moe_tile) {
        // One read of an expert for up to four pairs that chose it; alone, a caller needs no sorting.
        const int32_t n_pairs = M * eff_topk;
        const uint64_t groups_va = (M > 1) ? sc_va(sc_.moe_goff_off) : 0ull;
        // From about five pairs an expert, a matrix product over all of them beats reading it by fours.
        const bool many = mk_.fitq2_pack_pairs && mk_.fitq2_moe_pairs && n_pairs >= 5 * arch_.n_experts;
        auto emit_half = [&](const DevMxfp4Exps& exps, int32_t n_stride, int32_t k_stride, bool is_w1) -> bool {
          if (many) {
            const uint32_t experts = static_cast<uint32_t>(arch_.n_experts);
            return burst.push_args(*mk_.fitq2_pack_pairs, static_cast<uint32_t>((k_stride + 1023) / 1024), experts, 1u,
                                   256u, 1u, 1u, true, err, sc_va(sc_.fitq2_rot_off), sc_va(sc_.fitq2_pack_off),
                                   sc_va(sc_.moe_goff_off), sc_va(sc_.moe_gm_off), sc_va(sc_.moe_gslot_off),
                                   eff_topk, 0, k_stride) &&
                   burst.push_args(*mk_.fitq2_moe_pairs, static_cast<uint32_t>((exps.rows + 63) / 64), experts, 1u,
                                   128u, 1u, 1u, true, err, exps.fm2e_va, sc_va(sc_.fitq2_pack_off),
                                   sc_va(sc_.fitq2_sum_off), sc_va(sc_.moe_goff_off), sc_va(sc_.moe_gm_off),
                                   sc_va(sc_.moe_gslot_off), sc_va(sc_.moe_gw_off),
                                   is_w1 ? sc_va(sc_.moe_act_off) : 0ull,
                                   is_w1 ? 0ull : sc_va(sc_.moe_lat_part_off),
                                   eff_topk, n_stride, k_stride, is_w1 ? arch_.clamp_scale : 0.0f, is_w1 ? raw_out : 0);
          }
          // W1 has many rows and a short walk along its inputs, W2 the reverse.
          const bool split = !is_w1 && mk_.fitq2_moe_split;
          const int32_t group_rows = split ? 16 : 64;
          return burst.push_args(split ? *mk_.fitq2_moe_split : *mk_.fitq2_moe_tile,
                                 static_cast<uint32_t>((exps.rows + group_rows - 1) / group_rows),
                                 static_cast<uint32_t>(n_pairs), 1u, 128u, 1u, 1u, true, err,
                                 exps.fm2e_va, sc_va(sc_.fitq2_rot_off), sc_va(sc_.fitq2_sum_off),
                                 sc_va(sc_.topk_ids_off), sc_va(sc_.topk_w_off),
                                 groups_va, sc_va(sc_.moe_gm_off), sc_va(sc_.moe_gslot_off),
                                 is_w1 ? sc_va(sc_.moe_act_off) : 0ull,
                                 is_w1 ? 0ull : sc_va(sc_.moe_lat_part_off),
                                 n_pairs, eff_topk, n_stride, k_stride, arch_.clamp_scale, is_w1 ? raw_out : 0);
        };
        return (M == 1 ||
                burst.push_args(*mk_.moe_group_sort, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                                sc_va(sc_.topk_ids_off), sc_va(sc_.topk_w_off),
                                sc_va(sc_.moe_goff_off), sc_va(sc_.moe_gm_off),
                                sc_va(sc_.moe_gslot_off), sc_va(sc_.moe_gw_off),
                                M, arch_.n_experts, eff_topk)) &&
               emit_half(db.ffn_up_exps, H_exp, L, true) && (!beside_w1 || beside_w1()) && emit_between() &&
               emit_half(db.ffn_down_exps, L, H_exp, false) && (!beside_w2 || beside_w2()) && emit_after();
      }
      if ((beside_w1 && !beside_w1()) || (beside_w2 && (!burst.submit_and_wait(err) || !burst.begin(err) || !beside_w2()))) {
        return false;
      }
      if (M >= 8) {
        return burst.push_args(*mk_.moe_group_sort, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                               sc_va(sc_.topk_ids_off), sc_va(sc_.topk_w_off),
                               sc_va(sc_.moe_goff_off), sc_va(sc_.moe_gm_off),
                               sc_va(sc_.moe_gslot_off), sc_va(sc_.moe_gw_off),
                               M, arch_.n_experts, eff_topk) &&
               burst.push_args(*mk_.fitq2_moe_grouped, static_cast<uint32_t>((H_exp + 63) / 64),
                               static_cast<uint32_t>(arch_.n_experts), 1u, 256u, 1u, 1u, true, err,
                               db.ffn_up_exps.fm2e_va,
                               sc_va(sc_.fitq2_rot_off), sc_va(sc_.fitq2_sum_off),
                               sc_va(sc_.moe_goff_off), sc_va(sc_.moe_gm_off),
                               sc_va(sc_.moe_gslot_off), sc_va(sc_.moe_gw_off),
                               sc_va(sc_.moe_act_off), uint64_t{0},
                               eff_topk, H_exp, L, arch_.clamp_scale, raw_out) &&
               emit_between() &&
               burst.push_args(*mk_.fitq2_moe_grouped, static_cast<uint32_t>((L + 63) / 64),
                               static_cast<uint32_t>(arch_.n_experts), 1u, 256u, 1u, 1u, true, err,
                               db.ffn_down_exps.fm2e_va,
                               sc_va(sc_.fitq2_rot_off), sc_va(sc_.fitq2_sum_off),
                               sc_va(sc_.moe_goff_off), sc_va(sc_.moe_gm_off),
                               sc_va(sc_.moe_gslot_off), sc_va(sc_.moe_gw_off),
                               uint64_t{0}, sc_va(sc_.moe_lat_part_off),
                               eff_topk, L, H_exp, 0.0f, 0) &&
               emit_after();
      }
      if (L > 2048) {
        err = "k_ncm_fitq2_moe_w1_crelu2 supports moe_latent_dim " + std::to_string(L) +
              " <= 2048";
        return false;
      }
      return burst.push_args(*mk_.fitq2_moe_w1, static_cast<uint32_t>((H_exp + 31) / 32),
                             static_cast<uint32_t>(eff_topk), static_cast<uint32_t>(M),
                             128u, 1u, 1u, true, err,
                             db.ffn_up_exps.fm2e_va,
                             sc_va(sc_.fitq2_rot_off), sc_va(sc_.fitq2_sum_off),
                             sc_va(sc_.topk_ids_off), sc_va(sc_.moe_act_off),
                             M, eff_topk, H_exp, L, arch_.clamp_scale, raw_out) &&
             emit_between() &&
             burst.push_args(*mk_.fitq2_moe_w2, static_cast<uint32_t>((L + 15) / 16),
                             static_cast<uint32_t>(eff_topk), static_cast<uint32_t>(M),
                             128u, 1u, 1u, true, err,
                             db.ffn_down_exps.fm2e_va,
                             sc_va(sc_.fitq2_rot_off), sc_va(sc_.fitq2_sum_off),
                             sc_va(sc_.topk_ids_off), sc_va(sc_.topk_w_off),
                             sc_va(sc_.moe_lat_part_off), M, eff_topk, L, H_exp) &&
             emit_after();
    }
    if (M >= 8) {
      return burst.push_args(*mk_.moe_group_sort, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                             sc_va(sc_.topk_ids_off), sc_va(sc_.topk_w_off),
                             sc_va(sc_.moe_goff_off), sc_va(sc_.moe_gm_off),
                             sc_va(sc_.moe_gslot_off), sc_va(sc_.moe_gw_off),
                             M, arch_.n_experts, eff_topk) &&
             burst.push_args(*mk_.moe_w1_grouped, static_cast<uint32_t>((H_exp + 63) / 64),
                             static_cast<uint32_t>(arch_.n_experts), 1u, 256u, 1u, 1u, true, err,
                             db.ffn_up_exps.qs_va, db.ffn_up_exps.sc_va,
                             db.ffn_up_exps.qs_exp_stride, db.ffn_up_exps.sc_exp_stride,
                             db.ffn_up_exps.sc_row_stride,
                             sc_va(sc_.lat_in_off), sc_va(sc_.moe_goff_off),
                             sc_va(sc_.moe_gm_off), sc_va(sc_.moe_gslot_off), sc_va(sc_.moe_act_off),
                             eff_topk, H_exp, L, arch_.clamp_scale) &&
             burst.push_args(*mk_.moe_w2_grouped, static_cast<uint32_t>((L + 63) / 64),
                             static_cast<uint32_t>(arch_.n_experts), 1u, 256u, 1u, 1u, true, err,
                             db.ffn_down_exps.qs_va, db.ffn_down_exps.sc_va,
                             db.ffn_down_exps.qs_exp_stride, db.ffn_down_exps.sc_exp_stride,
                             db.ffn_down_exps.sc_row_stride,
                             sc_va(sc_.moe_act_off), sc_va(sc_.moe_goff_off),
                             sc_va(sc_.moe_gm_off), sc_va(sc_.moe_gslot_off), sc_va(sc_.moe_gw_off),
                             sc_va(sc_.moe_lat_part_off), eff_topk, L, H_exp);
    }
    return burst.push_args(*mk_.moe_w1, static_cast<uint32_t>((H_exp + 15) / 16),
                           static_cast<uint32_t>(eff_topk), static_cast<uint32_t>(M),
                           128u, 1u, 1u, true, err,
                           db.ffn_up_exps.qs_va, db.ffn_up_exps.sc_va,
                           db.ffn_up_exps.qs_exp_stride, db.ffn_up_exps.sc_exp_stride,
                           db.ffn_up_exps.sc_row_stride,
                           sc_va(sc_.lat_in_off), sc_va(sc_.topk_ids_off), sc_va(sc_.moe_act_off),
                           M, eff_topk, H_exp, L, arch_.clamp_scale) &&
           burst.push_args(*mk_.moe_w2, static_cast<uint32_t>((L + 15) / 16),
                           static_cast<uint32_t>(eff_topk), static_cast<uint32_t>(M),
                           128u, 1u, 1u, true, err,
                           db.ffn_down_exps.qs_va, db.ffn_down_exps.sc_va,
                           db.ffn_down_exps.qs_exp_stride, db.ffn_down_exps.sc_exp_stride,
                           db.ffn_down_exps.sc_row_stride,
                           sc_va(sc_.moe_act_off), sc_va(sc_.topk_ids_off), sc_va(sc_.topk_w_off),
                           sc_va(sc_.moe_lat_part_off), M, eff_topk, L, H_exp);
  }

  // The last input a dense FITQ2 matrix was given: matrices that read the same vector through the
  // same signs share one rotation of it. Good only while that vector stands unchanged.
  struct Fitq2DensePrep {
    uint64_t x_va = 0, suh_key = 0;
    int32_t m_rows = 0, cols = 0;
    bool packed = false;  // also laid out for the many-row product
  };

  // A dense FITQ2 product in its three steps: rotate the input (into one of two slots), multiply,
  // undo the output's rotation. `wait`: hold for everything pushed before (see MetalBurstBuilder).
  static constexpr int32_t kFitq2InputSlots = 2;
  [[nodiscard]] uint64_t fitq2_input_va(int32_t slot) const noexcept {
    return m_scratch_buf_.gpu_addr + sc_.fitq2_dense_rot_off + static_cast<size_t>(slot) * fitq2_input_stride_;
  }
  [[nodiscard]] uint64_t fitq2_input_sum_va(int32_t slot) const noexcept {
    return m_scratch_buf_.gpu_addr + sc_.fitq2_dense_sum_off + static_cast<size_t>(slot) * fitq2_sum_stride_;
  }
  [[nodiscard]] uint64_t fitq2_out_va(size_t rows_before, int32_t m_rows) const noexcept {
    return m_scratch_buf_.gpu_addr + sc_.fitq2_dense_out_off + rows_before * static_cast<size_t>(m_rows) * sizeof(float);
  }

  bool emit_fitq2_rotate_in(catalyst_metal::MetalBurstBuilder& burst, const DevMatrix& mat, uint64_t x_f32_va,
                            int32_t slot, int32_t m_rows, bool wait, std::string& err) {
    return burst.push_args(*mk_.fitq2_dense_prep_x, static_cast<uint32_t>(m_rows), 1u, 1u, 256u, 1u, 1u, wait, err,
                           x_f32_va, mat.fitq2_has_suh ? mat.suh_va : 0ull, fitq2_input_va(slot),
                           fitq2_input_sum_va(slot), m_rows, mat.cols);
  }

  // Codes with a whole-tile decoder; from how many rows their product takes its inputs in pairs of rows.
  [[nodiscard]] static bool fitq2_has_tiles(const DevMatrix& m) noexcept {
    return m.fitq2_code_id == 3u || m.fitq2_code_id >= 5u;
  }
  [[nodiscard]] bool fitq2_by_pairs(const DevMatrix& m, int32_t m_rows) const noexcept {
    return m_rows > 16 && fitq2_has_tiles(m) && mk_.fitq2_pack_pairs && mk_.fitq2_dense_pairs;
  }
  [[nodiscard]] uint64_t fitq2_packed_va(int32_t slot) const noexcept {
    return m_scratch_buf_.gpu_addr + sc_.fitq2_dense_pack_off + static_cast<size_t>(slot) * fitq2_input_stride_;
  }

  // Lay a slot's rotated input out for the many-row product, if `mat` will take it that way. Matrices
  // that share a slot share this too.
  bool emit_fitq2_pack(catalyst_metal::MetalBurstBuilder& burst, const DevMatrix& mat, int32_t slot, int32_t m_rows,
                       bool wait, std::string& err) {
    if (!fitq2_by_pairs(mat, m_rows)) return true;
    return burst.push_args(*mk_.fitq2_pack_pairs, static_cast<uint32_t>((mat.cols + 1023) / 1024),
                           static_cast<uint32_t>((m_rows + 1) / 2), 1u, 256u, 1u, 1u, wait, err,
                           fitq2_input_va(slot), fitq2_packed_va(slot), uint64_t{0}, uint64_t{0}, uint64_t{0},
                           1, m_rows, mat.cols);
  }

  bool emit_fitq2_multiply(catalyst_metal::MetalBurstBuilder& burst, const DevMatrix& mat, int32_t slot,
                           uint64_t z_va, int32_t m_rows, int32_t add_res, bool wait, std::string& err) {
    if (fitq2_by_pairs(mat, m_rows)) {
      return burst.push_args(*mk_.fitq2_dense_pairs, static_cast<uint32_t>((mat.rows + 63) / 64),
                             static_cast<uint32_t>((m_rows + 63) / 64), 1u, 128u, 1u, 1u, wait, err, mat.va, mat.sc_va,
                             fitq2_packed_va(slot), fitq2_input_sum_va(slot), z_va, m_rows, mat.rows, mat.cols,
                             static_cast<int32_t>(mat.fitq2_code_id), add_res);
    }
    // Measured on Apple9 at a 422B model's shapes. What a small matrix costs is the walk along its inputs,
    // so for few rows that walk is split. From 5 rows a matrix product over slices reads faster, but its
    // walk is long, so the small ones stay split up to 8. Pairs of rows above 16. The oldest codes have no
    // whole-tile decoder and keep the row kernels and the 64-row product.
    struct Choice {
      const catalyst_metal::MetalKernelInfo* kernel;
      int32_t rows, threads;  // output rows and threads to a group
    };
    const int32_t N = mat.rows;
    const bool wide = m_rows > 16 || (!fitq2_has_tiles(mat) && m_rows > 8);
    const Choice c = wide                    ? Choice{mk_.fitq2_dense_gemm_m64, 64, 256}
                     : !fitq2_has_tiles(mat) ? Choice{m_rows == 1 ? mk_.fitq2_dense_gemm : mk_.fitq2_dense_gemm_m8, 4, 128}
                     : m_rows <= (N <= 2560 ? 8 : 4)
                         ? (N <= 5120 ? Choice{mk_.fitq2_dense_split4, 16, 128} : Choice{mk_.fitq2_dense_split2, 16, 64})
                         : Choice{mk_.fitq2_dense_slice, 64, 256};
    return burst.push_args(*c.kernel, static_cast<uint32_t>((N + c.rows - 1) / c.rows),
                           static_cast<uint32_t>(wide ? (m_rows + 63) / 64 : 1), 1u, static_cast<uint32_t>(c.threads),
                           1u, 1u, wait, err, mat.va, mat.sc_va, fitq2_input_va(slot), fitq2_input_sum_va(slot), z_va,
                           m_rows, N, mat.cols, static_cast<int32_t>(mat.fitq2_code_id), add_res);
  }

  // z holds `rows` of the matrix's rows from `first` on; -1: all of them.
  bool emit_fitq2_rotate_out(catalyst_metal::MetalBurstBuilder& burst, const DevMatrix& mat, uint64_t z_va,
                             uint64_t y_va, int32_t m_rows, int32_t add_res, bool wait, std::string& err,
                             int32_t first = 0, int32_t rows = -1) {
    if (rows < 0) rows = mat.rows;
    return burst.push_args(*mk_.fitq2_dense_unrot, static_cast<uint32_t>((rows + 1023) / 1024),
                           static_cast<uint32_t>(m_rows), 1u, 256u, 1u, 1u, wait, err,
                           z_va, mat.svh_va, y_va, m_rows, mat.rows, mat.fitq2_out_remap, add_res, first, rows);
  }

  // From one matrix's rotated output, through the activation, to the next one's rotated input.
  bool emit_fitq2_activate(catalyst_metal::MetalBurstBuilder& burst, const DevMatrix& up, uint64_t z_va,
                           const DevMatrix& down, int32_t slot, int32_t m_rows, bool wait, std::string& err) {
    return burst.push_args(*mk_.fitq2_dense_mid, static_cast<uint32_t>(m_rows), 1u, 1u, 256u, 1u, 1u, wait, err,
                           z_va, up.svh_va, down.suh_va, fitq2_input_va(slot), fitq2_input_sum_va(slot),
                           m_rows, up.rows, arch_.clamp_scale);
  }

  bool emit_metal_fitq2_dense(
      catalyst_metal::MetalBurstBuilder& burst, const DevMatrix& mat, uint64_t x_f32_va, uint64_t y_va,
      int32_t m_rows, int32_t add_res, Fitq2DensePrep* prep, std::string& err) {
    if (!mk_.fitq2_dense_prep_x || !mk_.fitq2_dense_gemm || !mk_.fitq2_dense_gemm_m8 ||
        !mk_.fitq2_dense_gemm_m64 || !mk_.fitq2_dense_tile || !mk_.fitq2_dense_slice ||
        !mk_.fitq2_dense_split2 || !mk_.fitq2_dense_split4 || !mk_.fitq2_dense_unrot) {
      err = "NemoChonk Metal library missing dense FITQ2 kernels (k_ncm_fitq2_dense_*)";
      return false;
    }
    if (const Handout* h = handout_for(mat)) {
      if (add_res != 0) {
        err = "a product that is handed out cannot add to what stands";
        return false;
      }
      if (prep) *prep = {};
      return emit_handed_out(burst, *h, x_f32_va, m_rows, err, [&](const DevMatrix&) { return y_va; }, [] { return true; });
    }
    const bool ready = prep && mat.fitq2_has_suh && prep->x_va == x_f32_va && prep->suh_key == mat.suh_key &&
                       prep->m_rows == m_rows && prep->cols == mat.cols;
    if (!ready && !emit_fitq2_rotate_in(burst, mat, x_f32_va, 0, m_rows, true, err)) return false;
    const bool packed = ready && prep->packed;
    const bool by_pairs = fitq2_by_pairs(mat, m_rows);
    if (!packed && by_pairs && !emit_fitq2_pack(burst, mat, 0, m_rows, true, err)) return false;
    if (prep) {
      *prep = mat.fitq2_has_suh ? Fitq2DensePrep{x_f32_va, mat.suh_key, m_rows, mat.cols, packed || by_pairs}
                                : Fitq2DensePrep{};
    }
    const bool two_sided = mat.svh_va != 0ull;
    const uint64_t z_va = two_sided ? fitq2_out_va(0, m_rows) : y_va;
    return emit_fitq2_multiply(burst, mat, 0, z_va, m_rows, two_sided ? 0 : add_res, true, err) &&
           (!two_sided || emit_fitq2_rotate_out(burst, mat, z_va, y_va, m_rows, add_res, true, err));
  }

  [[nodiscard]] static bool fitq2_two_sided(const DevMatrix& m) noexcept {
    return m.kind == MatKind::Fitq2 && m.svh_va != 0ull && m.suh_va != 0ull;
  }

  // Matrices that read one vector: rotated once if they agree on its signs, multiplied side by side.
  // `beside`, if given, is pushed with the products, which are long enough to hide it.
  struct Fitq2Job {
    const DevMatrix* mat;
    uint64_t y_va;
  };
  template <class Beside>
  bool emit_fitq2_together(catalyst_metal::MetalBurstBuilder& burst, std::initializer_list<Fitq2Job> jobs,
                           uint64_t x_f32_va, int32_t m_rows, std::string& err, Beside&& beside) {
    const DevMatrix& first = *jobs.begin()->mat;
    if (!emit_fitq2_rotate_in(burst, first, x_f32_va, 0, m_rows, true, err)) return false;
    for (const auto& j : jobs) {
      if (!fitq2_by_pairs(*j.mat, m_rows)) continue;
      if (!emit_fitq2_pack(burst, *j.mat, 0, m_rows, true, err)) return false;
      break;
    }
    size_t before = 0;
    bool wait = true;
    for (const auto& j : jobs) {
      if (!emit_fitq2_multiply(burst, *j.mat, 0, fitq2_out_va(before, m_rows), m_rows, 0, wait, err)) return false;
      before += static_cast<size_t>(j.mat->rows);
      wait = false;
    }
    if (!beside()) return false;
    before = 0;
    wait = true;
    for (const auto& j : jobs) {
      if (!emit_fitq2_rotate_out(burst, *j.mat, fitq2_out_va(before, m_rows), j.y_va, m_rows, 0, wait, err)) return false;
      before += static_cast<size_t>(j.mat->rows);
      wait = false;
    }
    return true;
  }
  [[nodiscard]] static bool fitq2_can_share(std::initializer_list<const DevMatrix*> mats) noexcept {
    const DevMatrix& first = **mats.begin();
    for (const auto* m : mats) {
      if (!fitq2_two_sided(*m) || m->suh_key != first.suh_key || m->cols != first.cols) return false;
    }
    return true;
  }

  // A matrix with few rows (router, decay, indexer key), without holding for what stands before it.
  bool emit_metal_small_linear(catalyst_metal::MetalBurstBuilder& burst, const DevMatrix& mat, uint64_t x_f32_va,
                               uint64_t y_va, int32_t m_rows, bool wait, std::string& err) {
    const int32_t wf = (mat.kind == MatKind::F32) ? 0 : ((mat.kind == MatKind::F16) ? 1 : 2);
    if ((mat.kind != MatKind::F32 && mat.kind != MatKind::F16 && mat.kind != MatKind::BF16) || m_rows > 16) {
      return emit_metal_linear(burst, mat, x_f32_va, 0ull, 0ull, y_va, m_rows, 0, err);
    }
    for (int32_t m = 0; m < m_rows; m += 4) {
      const size_t at = static_cast<size_t>(m) * sizeof(float);
      if (!burst.push_args(*mk_.dense_gemv_any, static_cast<uint32_t>((mat.rows + 7) / 8), 1u, 1u, 128u, 1u, 1u,
                           wait && m == 0, err, mat.va, x_f32_va + at * static_cast<size_t>(mat.cols),
                           y_va + at * static_cast<size_t>(mat.rows), std::min(4, m_rows - m), mat.rows, mat.cols,
                           wf, 0)) {
        return false;
      }
    }
    return true;
  }

  bool emit_metal_linear(
      catalyst_metal::MetalBurstBuilder& burst,
      const DevMatrix& mat, uint64_t x_f32_va, uint64_t x_qs_va, uint64_t x_qd_va,
      uint64_t y_va, int32_t m_rows, int32_t add_res, std::string& err, Fitq2DensePrep* prep = nullptr) {
    const int32_t N = mat.rows;
    const int32_t K = mat.cols;
    if (mat.kind == MatKind::Fitq2) {
      return emit_metal_fitq2_dense(burst, mat, x_f32_va, y_va, m_rows, add_res, prep, err);
    }
    if (mat.kind == MatKind::Q4Soa) {
      if (!mk_.q4_gemv_any) {
        err = "NemoChonk Metal library missing k_ncm_q4_gemv_any";
        return false;
      }
      return burst.push_args(*mk_.q4_gemv_any, static_cast<uint32_t>((N + 3) / 4),
                             static_cast<uint32_t>(m_rows), 1u, 128u, 1u, 1u, true, err,
                             mat.va, mat.sc_va, mat.sc_stride, x_qs_va, x_qd_va, y_va,
                             m_rows, N, K, add_res);
    }
    if (mat.kind == MatKind::Q8Soa) {
      if (m_rows == 1) {
        return burst.push_args(*mk_.q8_gemv_m1, static_cast<uint32_t>((N + 15) / 16), 1u, 1u,
                               128u, 1u, 1u, true, err,
                               mat.va, mat.sc_va, mat.sc_stride, x_qs_va, x_qd_va, y_va, m_rows, N, K, add_res);
      }
      if (m_rows <= 4) {
        return burst.push_args(*mk_.q8_gemv_m4, static_cast<uint32_t>((N + 7) / 8),
                               1u, 1u, 128u, 1u, 1u, true, err,
                               mat.va, mat.sc_va, mat.sc_stride, x_qs_va, x_qd_va, y_va, m_rows, N, K, add_res);
      }
      if (m_rows <= 16) {
        return burst.push_args(*mk_.q8_wmma16_amx, static_cast<uint32_t>((N + 63) / 64),
                               1u, 1u, 128u, 1u, 1u, true, err,
                               mat.va, mat.sc_va, mat.sc_stride, x_qs_va, x_qd_va, y_va, m_rows, N, K, add_res);
      }
      return burst.push_args(*mk_.q8_wmma64_amx, static_cast<uint32_t>((N + 63) / 64),
                             static_cast<uint32_t>((m_rows + 63) / 64), 1u, 256u, 1u, 1u, true, err,
                             mat.va, mat.sc_va, mat.sc_stride, x_qs_va, x_qd_va, y_va, m_rows, N, K, add_res);
    }
    const int32_t wf = (mat.kind == MatKind::F32) ? 0 : ((mat.kind == MatKind::F16) ? 1 : 2);
    if (m_rows <= 4) {
      return burst.push_args(*mk_.dense_gemv_any, static_cast<uint32_t>((N + 7) / 8),
                             1u, 1u, 128u, 1u, 1u, true, err,
                             mat.va, x_f32_va, y_va, m_rows, N, K, wf, add_res);
    }
    if (m_rows <= 16 && wf != 0 && (K & 7) == 0) {
      return burst.push_args(*mk_.bf16_wmma16_amx, static_cast<uint32_t>((N + 63) / 64),
                             1u, 1u, 128u, 1u, 1u, true, err,
                             mat.va, x_f32_va, y_va, m_rows, N, K, wf, add_res);
    }
    return burst.push_args(*mk_.dense_gemm_sg, static_cast<uint32_t>((N + 63) / 64),
                           static_cast<uint32_t>((m_rows + 63) / 64), 1u, 256u, 1u, 1u, true, err,
                           mat.va, x_f32_va, y_va, m_rows, N, K, wf, add_res);
  }

  bool try_emit_metal_q8_multi(
      catalyst_metal::MetalBurstBuilder& burst,
      const DevMatrix* mats[6], const uint64_t ys[6], int32_t n_mats,
      uint64_t x_f32_va, uint64_t x_qs_va, uint64_t x_qd_va, int32_t m_rows,
      bool& handled, std::string& err) {
    handled = false;
    if (m_rows > 4 || n_mats <= 1) return true;
    const DevMatrix* q8_m[6]{}; uint64_t q8_y[6]{}; int32_t n_q8 = 0;
    const DevMatrix* ot_m[6]{}; uint64_t ot_y[6]{}; int32_t n_ot = 0;
    int32_t total_n = 0;
    for (int32_t i = 0; i < n_mats; ++i) {
      if (!mats[i]) continue;
      if (mats[i]->kind == MatKind::Q8Soa && (mats[i]->rows & 1) == 0 &&
          (n_q8 == 0 || (mats[i]->sc_stride == q8_m[0]->sc_stride && mats[i]->cols == q8_m[0]->cols))) {
        q8_m[n_q8] = mats[i]; q8_y[n_q8] = ys[i]; ++n_q8;
        total_n += mats[i]->rows;
      } else {
        ot_m[n_ot] = mats[i]; ot_y[n_ot] = ys[i]; ++n_ot;
      }
    }
    if (n_q8 < 2) return true;
    handled = true;
    auto g_va = [&](int32_t i) -> uint64_t { return (i < n_q8) ? q8_m[i]->va : 0ull; };
    auto g_sc = [&](int32_t i) -> uint64_t { return (i < n_q8) ? q8_m[i]->sc_va : 0ull; };
    auto g_y  = [&](int32_t i) -> uint64_t { return (i < n_q8) ? q8_y[i] : 0ull; };
    auto g_n  = [&](int32_t i) -> int32_t  { return (i < n_q8) ? q8_m[i]->rows : 0; };
    const auto* ki = (m_rows == 1) ? mk_.q8_multi_proj_m1 : mk_.q8_multi_proj;
    if (!burst.push_args(*ki, static_cast<uint32_t>((total_n + 7) / 8), 1u, 1u, 128u, 1u, 1u, true, err,
                         g_va(0), g_sc(0), g_y(0), g_n(0),
                         g_va(1), g_sc(1), g_y(1), g_n(1),
                         g_va(2), g_sc(2), g_y(2), g_n(2),
                         g_va(3), g_sc(3), g_y(3), g_n(3),
                         g_va(4), g_sc(4), g_y(4), g_n(4),
                         g_va(5), g_sc(5), g_y(5), g_n(5),
                         q8_m[0]->sc_stride, x_qs_va, x_qd_va, m_rows, q8_m[0]->cols)) {
      return false;
    }
    for (int32_t i = 0; i < n_ot; ++i) {
      if (!emit_metal_linear(burst, *ot_m[i], x_f32_va, x_qs_va, x_qd_va, ot_y[i], m_rows, 0, err)) {
        return false;
      }
    }
    return true;
  }

  bool emit_metal_gpu_topk(
      catalyst_metal::MetalBurstBuilder& burst,
      uint64_t seq_lens_va, int32_t n_rows, int32_t kv_stride, uint64_t places_va, std::string& err) {
    const uint32_t n_splits = std::clamp<uint32_t>(
        static_cast<uint32_t>((kv_stride + 4095) / 4096), 1u, 64u);
    const uint64_t hist_va = m_scratch_buf_.gpu_addr + sc_.dsa_topk_hist_off;
    const uint64_t state_va = m_scratch_buf_.gpu_addr + sc_.dsa_topk_state_off;
    if (!burst.push_args(*mk_.dsa_topk_clear, static_cast<uint32_t>(n_rows), 1u, 1u, 256u, 1u, 1u, true, err,
                         hist_va, state_va, n_rows, arch_.dsa_topk)) {
      return false;
    }
    for (int32_t pass = 0; pass < 3; ++pass) {
      if (!burst.push_args(*mk_.dsa_topk_hist, n_splits, static_cast<uint32_t>(n_rows), 1u, 256u, 1u, 1u, true, err,
                           m_idx_scores_buf_.gpu_addr, seq_lens_va, hist_va, state_va,
                           kv_stride, arch_.dsa_topk, pass, static_cast<int32_t>(n_splits)) ||
          !burst.push_args(*mk_.dsa_topk_pick, static_cast<uint32_t>(n_rows), 1u, 1u, 256u, 1u, 1u, true, err,
                           hist_va, seq_lens_va, state_va, arch_.dsa_topk, pass)) {
        return false;
      }
    }
    // The chosen places, each part of the text by a group of its own.
    const uint32_t parts = static_cast<uint32_t>((kv_stride + kTopkPartTokens - 1) / kTopkPartTokens);
    const uint64_t counts_va = m_scratch_buf_.gpu_addr + sc_.dsa_topk_counts_off;
    for (const auto* k : {mk_.dsa_topk_count, mk_.dsa_topk_emit}) {
      if (!burst.push_args(*k, parts, static_cast<uint32_t>(n_rows), 1u, 256u, 1u, 1u, true, err,
                           m_idx_scores_buf_.gpu_addr, seq_lens_va, state_va, places_va, counts_va,
                           kv_stride, arch_.dsa_topk, static_cast<int32_t>(parts))) {
        return false;
      }
    }
    return true;
  }

  // One product, or several of one input, divided by rows between the GPU, the CPU's matrix units and the
  // Neural Engine.
  struct Handout {
    struct Part {
      const DevMatrix* mat = nullptr;
      int32_t first = 0, rows = 0;  // of the matrix, multiples of 128
      size_t row = 0;               // where they start in the output of who computes them
      float rest = 0.0f;            // what of the code's centre the helpers' whole numbers leave out
    };
    std::vector<const DevMatrix*> mats;
    std::vector<Part> gpu, ne, cpu;
    std::unique_ptr<neural_engine::Product> product;
    struct Shared {
      std::vector<std::unique_ptr<neural_engine::Plane>> plane;  // one for each block of tokens
      std::vector<catalyst_metal::MetalUmaAlloc> buf;
    };
    catalyst_metal::MetalUmaAlloc cpu_w{};  // halves, [cpu_rows][cols]
    int32_t cols = 0, cpu_rows = 0;
  };

  [[nodiscard]] const uint8_t* weights_on_host(uint64_t va) const noexcept {
    for (const auto& w : m_weight_slabs_) {
      if (va >= w.gpu_addr && va < w.gpu_addr + w.size) return static_cast<const uint8_t*>(w.host_ptr) + (va - w.gpu_addr);
    }
    return nullptr;
  }

  // The codes of some rows of a dense FITQ2 matrix as whole numbers in [-128, 127], a row every
  // `stride`. Returns what has to be taken from each once more to be the centred code.
  template <class T>
  float fitq2_whole_numbers(const DevMatrix& mat, int32_t first, int32_t rows, T* out, size_t stride) const {
    const uint8_t code = mat.fitq2_code_id;
    const float bias = (code == 3u) ? 0.0f : 128.0f - ((code == 5u) ? 114.5f : 120.0f);
    const int shift = static_cast<int>(std::ceil(bias));
    const size_t tc = static_cast<size_t>(mat.cols) / 16u, words = muse_fitq2::expected_tile_words(code);
    const auto* tiles = reinterpret_cast<const uint32_t*>(weights_on_host(mat.va)) + static_cast<size_t>(first / 16) * tc * words;
    const int32_t row_tiles = rows / 16;
    std::atomic<int32_t> next{0};
    auto work = [&] {
      int8_t q[256];
      for (int32_t rt; (rt = next.fetch_add(1)) < row_tiles;) {
        for (size_t ct = 0; ct < tc; ++ct) {
          muse_fitq2::decode_tile_i8_host(code, tiles + (static_cast<size_t>(rt) * tc + ct) * words, q);
          for (size_t r = 0; r < 16u; ++r) {
            T* dst = out + (static_cast<size_t>(rt) * 16u + r) * stride + ct * 16u;
            for (size_t c = 0; c < 16u; ++c) dst[c] = static_cast<T>(static_cast<int>(q[r * 16u + c]) + shift);
          }
        }
      }
    };
    std::vector<std::thread> crew;
    for (int i = 0; i < 12; ++i) crew.emplace_back(work);
    for (auto& t : crew) t.join();
    return static_cast<float>(shift) - bias;
  }

  void release_reading_helpers() noexcept {
    m_help_ne_.stop();
    m_help_cpu_.stop();
    for (auto& h : m_help_) metal_dev_.free_shared(h.cpu_w);
    m_help_.clear();
    for (auto* w : {&m_walk_, &m_other_walk_}) {
      for (auto& [rows, plane] : w->planes) {
        for (auto& buf : plane.buf) metal_dev_.free_shared(buf);
      }
      w->planes.clear();
      metal_dev_.free_shared(w->any_x);
      metal_dev_.free_shared(w->cpu_z);
    }
    metal_dev_.free_shared(m_other_scratch_);
  }

  // Divide the rows of `mats`, one after another, by the speeds given, in blocks of 128.
  bool make_handout(std::vector<const DevMatrix*> mats, float gpu, float ne, float cpu, Handout& h, std::string& err) {
    h.mats = std::move(mats);
    h.cols = h.mats[0]->cols;
    int32_t total = 0;
    for (const auto* m : h.mats) total += m->rows;
    const float all = gpu + ne + cpu;
    const int32_t n_gpu = static_cast<int32_t>(std::lround(static_cast<float>(total / 128) * gpu / all)) * 128;
    const int32_t n_ne = std::min(total - n_gpu, static_cast<int32_t>(std::lround(static_cast<float>(total / 128) * ne / all)) * 128);
    std::vector<Handout::Part>* who[3] = {&h.gpu, &h.ne, &h.cpu};
    int32_t left[3] = {n_gpu, n_ne, total - n_gpu - n_ne}, at = 0;
    size_t row = 0;
    for (const auto* m : h.mats) {
      for (int32_t first = 0; first < m->rows;) {
        while (left[at] == 0) { ++at; row = 0; }
        const int32_t n = std::min(left[at], m->rows - first);
        who[at]->push_back({m, first, n, row, 0.0f});
        first += n;
        left[at] -= n;
        row += static_cast<size_t>(n);
      }
    }
    h.cpu_rows = total - n_gpu - n_ne;
    const size_t k = static_cast<size_t>(h.cols);
    if (n_ne > 0) {
      std::vector<int8_t> q(static_cast<size_t>(n_ne) * k);
      for (auto& p : h.ne) p.rest = fitq2_whole_numbers(*p.mat, p.first, p.rows, q.data() + p.row * k, k);
      uint64_t hash = 1469598103934665603ull;
      for (size_t i = 0; i + 8u <= q.size(); i += 8u) {
        uint64_t w;
        std::memcpy(&w, q.data() + i, 8u);
        hash = (hash ^ w) * 1099511628211ull;
        hash ^= hash >> 29u;
      }
      char key[96];
      std::snprintf(key, sizeof(key), "%016llx_%dx%d_t%d_s%d", static_cast<unsigned long long>(hash), n_ne, h.cols,
                    opts_.reading_helper_tokens, static_cast<int>(1.0f / kReadingHelperScale));
      h.product = neural_engine::Product::make(
          {.rows = n_ne, .cols = h.cols, .tokens = opts_.reading_helper_tokens, .scale = kReadingHelperScale, .parts = 4},
          q.data(), opts_.reading_helper_dir, key, err);
      if (!h.product) return false;
    }
    if (h.cpu_rows > 0) {
      if (!metal_dev_.alloc_shared(static_cast<size_t>(h.cpu_rows) * k * sizeof(__fp16), h.cpu_w, err) ||
          !metal_dev_.hold_resident(h.cpu_w, err)) {
        return false;
      }
      for (auto& p : h.cpu) {
        p.rest = fitq2_whole_numbers(*p.mat, p.first, p.rows, static_cast<__fp16*>(h.cpu_w.host_ptr) + p.row * k, k);
      }
    }
    return true;
  }

  [[nodiscard]] static bool experts_beside_attention(const DevBlock& db) noexcept {
    return db.has_moe && db.has_shortcut_moe && db.hc_moe_read != 0;
  }

  // What the walk will hand out.
  bool prepare_reading_helpers(std::string& err) {
    release_reading_helpers();
    const int32_t T = opts_.reading_helper_tokens;
    if (T <= 0) return true;
    if (T % 16 != 0 || T > opts_.max_batch || T * kReadingBlocks < opts_.max_batch) {
      err = "reading_helper_tokens must be a multiple of 16, at most max_batch and at least a quarter of it";
      return false;
    }
    m_help_blocks_ = (opts_.max_batch + T - 1) / T;
    if (!fitq2_trunk_ || !mk_.fitq2_plane_in || !mk_.fitq2_plane_sum || !mk_.fitq2_plane_out) {
      err = "reading helpers need a trunk of two-sided FITQ2 matrices";
      return false;
    }
    if (opts_.reading_helper_neural && !neural_engine::available()) {
      err = "this machine has no Neural Engine to help with reading";
      return false;
    }
    // While the GPU walks one piece's experts the helpers can do another piece's shared expert, whole.
    const bool pairs = opts_.reading_helper_pairs;
    // Trillions of products a second on an M3 Ultra with 60 GPU cores, all three at work.
    constexpr float kGpu = 8.5f, kCpu = 2.0f;
    const float kNe = opts_.reading_helper_neural ? 6.5f : 0.0f;
    constexpr int32_t kMostNeuralInputs = 16384;  // channels the Neural Engine takes
    int32_t any_cols = 0, cpu_rows = 0;
    // Planes of the same height are one: a handout's input is read before the next one's is written, and
    // inputs and results are kept apart.
    auto plane = [&](int32_t rows, bool result) {
      auto& p = m_walk_.planes[{rows, result}];
      while (static_cast<int32_t>(p.plane.size()) < m_help_blocks_) {
        auto one = neural_engine::Plane::make(rows, T, err);
        catalyst_metal::MetalUmaAlloc buf{};
        if (!one || !metal_dev_.adopt_shared(one->data(), one->size(), buf, err)) return false;
        p.plane.push_back(std::move(one));
        p.buf.push_back(buf);
      }
      return true;
    };
    auto add = [&](std::vector<const DevMatrix*> mats, float gpu, float ne) {
      for (const auto* m : mats) {
        if (!fitq2_two_sided(*m) || m->rows % 128 != 0) return true;  // stays with the GPU
      }
      auto& h = m_help_.emplace_back();
      if (!make_handout(std::move(mats), gpu, ne, kCpu, h, err)) return false;
      if (h.product) {
        if (!plane(h.cols, false) || !plane(h.product->spec().rows, true)) return false;
      } else {
        any_cols = std::max(any_cols, h.cols);
      }
      cpu_rows = std::max(cpu_rows, h.cpu_rows);
      return true;
    };
    // The Neural Engine keeps 127 programs of one process; one more runs elsewhere, at a third of the
    // speed. The attention's products come first, then as many lone matrices as are left. Those of a
    // short block are done before the Neural Engine would be under way.
    int32_t lone = 0;
    if (T >= 256) {
      lone = 126;
      for (const auto& db : dev_blocks_) lone -= db.is_mtp ? 0 : 1;
    }
    int32_t shared_experts = 0;  // matrices of theirs still to come: they have the first claim
    for (const auto& db : dev_blocks_) shared_experts += (!db.is_mtp && experts_beside_attention(db)) ? 2 : 0;
    experts_beside_attention_anywhere_ = shared_experts > 0;
    auto add_lone = [&](const DevMatrix* mat, bool of_shared_expert = false) {
      const bool neural = kNe > 0.0f && mat->cols >= 4096 && mat->cols <= kMostNeuralInputs &&
                          lone > (of_shared_expert ? 0 : shared_experts);
      if (neural) --lone;
      if (of_shared_expert) --shared_experts;
      return add({mat}, of_shared_expert && pairs ? 0.0f : kGpu, neural ? kNe : 0.0f);
    };
    for (const auto& db : dev_blocks_) {
      if (db.is_mtp) continue;
      // Where the experts walk beside the attention they keep the GPU busy, and the helpers do its products.
      const float gpu = experts_beside_attention(db) ? 0.0f : kGpu;
      const bool attention = db.is_gdp ? (!fitq2_can_share({&db.attn_q, &db.attn_k, &db.attn_v, &db.attn_gate}) ||
                                          add({&db.attn_k, &db.attn_gate, &db.attn_q, &db.attn_v}, gpu, kNe))
                                       : (!fitq2_can_share({&db.attn_q, &db.attn_k, &db.attn_v}) ||
                                          add({&db.attn_q, &db.attn_k, &db.attn_v}, gpu, kNe));
      if (!attention || !add_lone(&db.attn_out)) return false;
      if (db.has_dense_ffn && (!add_lone(&db.ffn_up) || !add_lone(&db.ffn_down))) return false;
      if (db.has_moe && (!add_lone(&db.ffn_up_shexp, experts_beside_attention(db)) || !add_lone(&db.ffn_down_shexp, experts_beside_attention(db)))) return false;
    }
    if (m_help_.empty()) {
      err = "no block of this model gains from reading helpers";
      return false;
    }
    const size_t t = static_cast<size_t>(T) * static_cast<size_t>(m_help_blocks_);
    m_help_count_ = 0;
    auto memory = [&](WalkMemory& w) {
      return metal_dev_.alloc_shared(static_cast<size_t>(any_cols) * t * sizeof(uint16_t), w.any_x, err) &&
             metal_dev_.alloc_shared(static_cast<size_t>(cpu_rows) * t * sizeof(float), w.cpu_z, err);
    };
    if (!memory(m_walk_)) return false;
    if (pairs) {
      std::vector<std::pair<int32_t, bool>> heights;
      for (const auto& [key, p] : m_walk_.planes) heights.push_back(key);
      std::swap(m_walk_, m_other_walk_);
      bool ok = metal_dev_.alloc_shared(m_scratch_buf_.size, m_other_scratch_, err) && memory(m_walk_);
      for (const auto& [rows, result] : heights) ok = ok && plane(rows, result);
      std::swap(m_walk_, m_other_walk_);
      if (!ok) return false;
    }
    return m_help_ready_.init(metal_dev_, err) && m_help_ne_.start(metal_dev_, err) && m_help_cpu_.start(metal_dev_, err);
  }

  [[nodiscard]] const Handout::Shared* plane_of(const Handout& h, bool result) const {
    return h.product ? &m_walk_.planes.at({result ? h.product->spec().rows : h.cols, result}) : nullptr;
  }
  void change_walks() noexcept {
    std::swap(m_walk_, m_other_walk_);
    std::swap(m_scratch_buf_, m_other_scratch_);
    m_walks_changed_ = !m_walks_changed_;
  }

  // The handout that starts with this matrix, while a round is on.
  [[nodiscard]] const Handout* handout_for(const DevMatrix& mat) const noexcept {
    if (!m_help_on_) return nullptr;
    for (const auto& h : m_help_) {
      if (h.mats[0] == &mat) return &h;
    }
    return nullptr;
  }

  // A piece of M tokens is worth handing out if it fills its blocks well: the Neural Engine always
  // multiplies whole ones.
  [[nodiscard]] bool reading_helped(int32_t M) const noexcept {
    const int32_t T = opts_.reading_helper_tokens;
    return !m_help_.empty() && M * 5 >= T * 4 && M * 20 >= reading_blocks(M) * T * 11;
  }
  [[nodiscard]] int32_t reading_blocks(int32_t M) const noexcept {
    return (M + opts_.reading_helper_tokens - 1) / opts_.reading_helper_tokens;
  }

  // While this stands, the walk hands products out. However the walk ends, the helpers are let go.
  class ReadingRound {
   public:
    ReadingRound(NemoChonkAqlEngine& e, bool on) : e_(e), on_(on) {
      if (!on) return;
      e.m_help_on_ = true;
      e.m_help_fail_ = e.opts_.reading_helper_fail_after >= 0 && e.m_help_pieces_++ >= e.opts_.reading_helper_fail_after;
    }
    ReadingRound(const ReadingRound&) = delete;
    ReadingRound& operator=(const ReadingRound&) = delete;
    ~ReadingRound() {
      if (!on_) return;
      e_.m_help_ne_.cancel();
      e_.m_help_cpu_.cancel();
      e_.m_help_ready_.raise_to(e_.m_help_count_);
      std::string ignored;
      (void)finish(ignored);
    }
    // After the burst: false, and why, if a helper failed.
    bool finish(std::string& err) {
      if (!on_) return true;
      on_ = e_.m_help_on_ = false;
      const bool a = e_.m_help_ne_.finish(err);
      return e_.m_help_cpu_.finish(err) && a;
    }

   private:
    NemoChonkAqlEngine& e_;
    bool on_;
  };

  // Two neighbouring pieces of a prompt written into one burst by two walks that take turns. The second
  // starts when the first has handed out its first shared expert, and stays half a block behind: then the
  // helpers do one piece's shared expert, and its attention, while the GPU walks the other's experts. The
  // first is always the one ahead, so each block's state and memory stand before the second needs them.
  // Only the walk whose turn it is touches the engine; turning changes the scratch memory with it.
  class ReadingPair {
   public:
    explicit ReadingPair(NemoChonkAqlEngine& e) : burst(e.metal_dev_, /*side_by_side=*/true), round(e, true), e_(e) {}

    catalyst_metal::MetalBurstBuilder burst;
    ReadingRound round;

    // Let the other walk write on. `start`: also if it has not begun yet. False if the other one failed.
    bool turn(int me, bool start = false) {
      std::unique_lock<std::mutex> lk(mu_);
      if (failed_) return false;
      if (ended_[1 - me] || (me == 0 && !begun_ && !start)) return true;
      begun_ = true;
      hand_over(lk, me);
      return !failed_;
    }
    // This walk has written all it has. The later one sends the burst and waits for it.
    bool end(int me, std::string& err) {
      std::unique_lock<std::mutex> lk(mu_);
      ended_[me] = begun_ = true;
      if (ended_[1 - me] && !failed_) {
        std::string why;
        if (!burst.submit_and_wait(why) || !round.finish(why)) fail(why);
      }
      hand_over(lk, me);
      if (failed_) err = why_;
      return !failed_;
    }
    // This walk's function has returned.
    void leave(int me, bool ok, const std::string& err) {
      std::lock_guard<std::mutex> lk(mu_);
      if (!ok) fail(err);
      ended_[me] = begun_ = left_[me] = true;
      if (!left_[1 - me]) e_.change_walks();
      whose_ = 1 - me;
      cv_.notify_all();
    }
    // Before the second walk's function is called: false if there is nothing to begin.
    bool wait_to_begin() {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return whose_ == 1; });
      return !failed_;
    }

   private:
    void fail(const std::string& why) {
      if (!failed_) why_ = why;
      failed_ = true;
    }
    void hand_over(std::unique_lock<std::mutex>& lk, int me) {
      if (left_[1 - me]) return;
      e_.change_walks();
      whose_ = 1 - me;
      cv_.notify_all();
      cv_.wait(lk, [&] { return whose_ == me; });
    }

    NemoChonkAqlEngine& e_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::string why_;
    int whose_ = 0;
    bool begun_ = false, failed_ = false, ended_[2] = {}, left_[2] = {};
  };

  // Whether the next two pieces, of M and M2 tokens, can be read as a pair.
  [[nodiscard]] bool reading_paired(int32_t M, int32_t M2) const noexcept {
    return m_other_scratch_.valid() && reading_helped(M) && reading_helped(M2) && experts_beside_attention_anywhere_;
  }

  bool forward_pair_metal(std::span<const int32_t> tokens, int32_t M, int32_t n_logit_rows, std::vector<int32_t>& out_argmax,
                          std::vector<float>* out_last_logits, std::vector<float>* out_all_h,
                          std::vector<std::vector<float>>* out_all_logits, std::string& err) {
    auto& sl = mslots_[static_cast<size_t>(active_slot_)];
    const int32_t N = static_cast<int32_t>(tokens.size()), end = sl.cur_pos + N;
    // Nothing may move or grow once the first commands are on their way.
    size_t scores = 0;
    for (const int32_t kv : {sl.cur_pos + M, end}) {
      if (kv > arch_.dsa_topk) {
        const int32_t rows = std::max(M, N - M);
        scores = std::max(scores, static_cast<size_t>(dsa_band_rows(rows, kv)) * static_cast<size_t>(kv) * sizeof(float));
      }
    }
    if (!ensure_slot_gdp_backed_metal(sl, err) || !ensure_dsa_kv_backed_metal(sl, end, err) ||
        (scores > 0 && !ensure_idx_scores_backed_metal(scores, err))) {
      return false;
    }
    ReadingPair pair(*this);
    if (!pair.burst.begin(err)) return false;
    std::vector<float> second_h;
    std::string second_err;
    bool second_ok = false;
    std::thread second([&] {
      if (pair.wait_to_begin()) {
        second_ok = forward_trunk_chunk_metal_impl(tokens.subspan(static_cast<size_t>(M)), n_logit_rows, out_argmax,
                                                   out_last_logits, out_all_h ? &second_h : nullptr, {}, out_all_logits,
                                                   false, second_err, nullptr, &pair, 1);
      }
      pair.leave(1, second_ok, second_err);
    });
    std::vector<int32_t> none;
    const bool first_ok = forward_trunk_chunk_metal_impl(tokens.first(static_cast<size_t>(M)), 0, none, nullptr, out_all_h, {},
                                                         nullptr, false, err, nullptr, &pair, 0);
    pair.leave(0, first_ok, err);
    second.join();
    if (m_walks_changed_) change_walks();
    if (first_ok && !second_ok) err = second_err;
    if (first_ok && second_ok && out_all_h) out_all_h->insert(out_all_h->end(), second_h.begin(), second_h.end());
    return first_ok && second_ok;
  }

  // Both helpers' parts of a handout for M tokens, once the GPU has come to `count`.
  void post_reading_jobs(const Handout& h, int32_t M, uint64_t count) {
    const int32_t t = opts_.reading_helper_tokens;
    if (h.product) {
      m_help_ne_.post(m_help_ready_, count, [&h, x = plane_of(h, false), z = plane_of(h, true),
                                             blocks = static_cast<size_t>(reading_blocks(M))](std::string& why) {
        bool ok = true;
        for (size_t i = 0; ok && i < blocks; ++i) ok = h.product->run(*x->plane[i], *z->plane[i], why);
        return ok;
      });
    }
    if (h.cpu_rows > 0) {
      m_help_cpu_.post(m_help_ready_, count, [&h, M, t, fail = m_help_fail_, planes = plane_of(h, false),
                                              any_x = static_cast<const uint16_t*>(m_walk_.any_x.host_ptr),
                                              z = static_cast<float*>(m_walk_.cpu_z.host_ptr)](std::string& why) {
        if (fail) {
          why = "a helper failed, as the test asked";
          return false;
        }
        const size_t block = static_cast<size_t>(t);
        bool ok = true;
        for (int32_t i = 0; ok && i * t < M; ++i) {
          const size_t n = static_cast<size_t>(i);
          const uint16_t* x = planes ? planes->plane[n]->data() : any_x + n * static_cast<size_t>(h.cols) * block;
          ok = cpu_matrix_product(static_cast<const uint16_t*>(h.cpu_w.host_ptr), h.cpu_rows, h.cols, x,
                                  planes ? planes->plane[n]->stride() : block, std::min(t, M - i * t),
                                  z + n * static_cast<size_t>(h.cpu_rows) * block,
                                  block, kReadingHelperThreads, why);
        }
        return ok;
      });
    }
  }

  // The products of a handout with x. The GPU does its own part and `meanwhile`; y_of(matrix) says where a
  // matrix's result goes.
  template <class YOf, class Meanwhile>
  bool emit_handed_out(catalyst_metal::MetalBurstBuilder& burst, const Handout& h, uint64_t x_f32_va, int32_t M,
                       std::string& err, YOf&& y_of, Meanwhile&& meanwhile) {
    const DevMatrix& first = *h.mats[0];
    const int32_t K = h.cols, T = opts_.reading_helper_tokens;
    const Handout::Shared *ne_x = plane_of(h, false), *ne_z = plane_of(h, true);
    const int32_t in_stride = h.product ? static_cast<int32_t>(ne_x->plane[0]->stride()) : T;
    const uint32_t bands = static_cast<uint32_t>((M + 15) / 16);
    std::array<uint64_t, kReadingBlocks> x_planes{};
    for (size_t i = 0; i < static_cast<size_t>(m_help_blocks_); ++i) {
      x_planes[i] = h.product ? ne_x->buf[i].gpu_addr
                              : m_walk_.any_x.gpu_addr + i * static_cast<size_t>(K) * static_cast<size_t>(T) * sizeof(uint16_t);
    }
    const uint64_t sum_va = m_scratch_buf_.gpu_addr + sc_.help_sum_off, count = ++m_help_count_;
    post_reading_jobs(h, M, count);
    if (!burst.push_args(*mk_.fitq2_plane_in, static_cast<uint32_t>(K / 128), bands, 1u, 512u, 1u, 1u, true, err,
                         x_f32_va, first.suh_va, x_planes, sum_va, M, K, in_stride, T) ||
        !burst.push_args(*mk_.fitq2_plane_sum, static_cast<uint32_t>(M), 1u, 1u, 32u, 1u, 1u, false, err,
                         x_f32_va, first.suh_va, x_planes, sum_va, M, K, in_stride, T) ||
        (!h.gpu.empty() && !emit_fitq2_rotate_in(burst, first, x_f32_va, 0, M, false, err)) ||
        !burst.raise_event(m_help_ready_, count, err) || !meanwhile() ||
        (!h.gpu.empty() && !emit_fitq2_pack(burst, first, 0, M, true, err))) {
      return false;
    }
    bool wait = true;
    for (const auto& p : h.gpu) {
      DevMatrix rows = *p.mat;
      rows.va += static_cast<uint64_t>(p.first / 16) * static_cast<uint64_t>(K / 16) * muse_fitq2::expected_tile_words(rows.fitq2_code_id) * 4u;
      rows.sc_va += static_cast<uint64_t>(p.first) * sizeof(float);
      rows.rows = p.rows;
      if (!emit_fitq2_multiply(burst, rows, 0, fitq2_out_va(p.row, M), M, 0, wait, err)) return false;
      wait = false;
    }
    if ((h.product && !burst.wait_event(m_help_ne_.done(), count, err)) ||
        (h.cpu_rows > 0 && !burst.wait_event(m_help_cpu_.done(), count, err))) {
      return false;
    }
    wait = true;
    for (const auto& p : h.gpu) {
      if (!emit_fitq2_rotate_out(burst, *p.mat, fitq2_out_va(p.row, M), y_of(*p.mat), M, 0, wait, err, p.first, p.rows)) return false;
      wait = false;
    }
    auto take = [&](const Handout::Part& p, bool ne) {
      const size_t stride = ne ? ne_z->plane[0]->stride() : static_cast<size_t>(T);
      std::array<uint64_t, kReadingBlocks> halves{}, floats{};
      for (size_t i = 0; i < static_cast<size_t>(m_help_blocks_); ++i) {
        if (ne) halves[i] = ne_z->buf[i].gpu_addr + p.row * stride * sizeof(uint16_t);
        else floats[i] = m_walk_.cpu_z.gpu_addr + (i * static_cast<size_t>(h.cpu_rows) + p.row) * stride * sizeof(float);
      }
      const bool ok = burst.push_args(*mk_.fitq2_plane_out, static_cast<uint32_t>(p.rows / 128), bands, 1u, 512u, 1u, 1u,
                                      wait, err, halves, floats, p.mat->sc_va, p.mat->svh_va, sum_va, y_of(*p.mat),
                                      M, p.mat->rows, static_cast<int32_t>(stride), p.mat->fitq2_out_remap,
                                      ne ? 1.0f / kReadingHelperScale : 1.0f, p.rest, p.first, T);
      wait = false;
      return ok;
    };
    for (const auto& p : h.ne) if (!take(p, true)) return false;
    for (const auto& p : h.cpu) if (!take(p, false)) return false;
    return true;
  }

  // A block's routed experts by themselves: from the residual's second read to sc_.upd2_off.
  // `after_w1` is pushed between the experts' two products.
  bool emit_routed_experts(catalyst_metal::MetalBurstBuilder& burst, const DevBlock& db, int32_t M, std::string& err,
                           const std::function<bool()>& after_w1) {
    auto sc_va = [&](size_t off) -> uint64_t { return m_scratch_buf_.gpu_addr + off; };
    const uint64_t x = sc_va(sc_.norm2_f32_off), z = fitq2_out_va(0, M);
    const int32_t L = arch_.moe_latent_dim;
    return emit_fitq2_rotate_in(burst, db.ffn_latent_down, x, 1, M, true, err) &&
           emit_fitq2_pack(burst, db.ffn_latent_down, 1, M, true, err) &&
           emit_fitq2_multiply(burst, db.ffn_latent_down, 1, z, M, 0, true, err) &&
           emit_metal_small_linear(burst, db.ffn_gate_inp, x, sc_va(sc_.router_logits_off), M, false, err) &&
           emit_fitq2_rotate_out(burst, db.ffn_latent_down, z, sc_va(sc_.lat_in_off), M, 0, true, err) &&
           burst.push_args(*mk_.router_topk, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, false, err,
                           sc_va(sc_.router_logits_off), db.ffn_exp_probs_b, sc_va(sc_.topk_ids_off), sc_va(sc_.topk_w_off),
                           M, arch_.n_experts, arch_.top_k, arch_.routed_scale, arch_.router_bias_in_score_space ? 1 : 0) &&
           emit_metal_moe_exps(burst, db, M, arch_.top_k, arch_.expert_hidden_dim, L, err, after_w1) &&
           burst.push_args(*mk_.moe_reduce_rmsnorm, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                           sc_va(sc_.moe_lat_part_off), db.ffn_routed_norm, sc_va(sc_.lat_out_off),
                           sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), M, arch_.top_k, L, arch_.norm_eps) &&
           emit_metal_linear(burst, db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                             sc_va(sc_.upd2_off), M, 0, err);
  }

  // How many rows the search scores at once over a text of kv_len tokens.
  [[nodiscard]] static int32_t dsa_band_rows(int32_t rows, int32_t kv_len) noexcept {
    const size_t row_bytes = static_cast<size_t>(kv_len) * sizeof(float);
    return std::max<int32_t>(1, std::min({rows, int32_t{kMetalMaxTopkTileRows},
                                          static_cast<int32_t>(kMetalMaxIdxScoresBytes / row_bytes)}));
  }

  // For each of `rows` query rows, the dsa_topk places of the text its search heads score highest, in
  // sc_.idx_topk_off. Row 0 sees `first_len` tokens, each further row one more if `growing`.
  bool emit_metal_dsa_places(catalyst_metal::MetalBurstBuilder& burst, const MetalSlotState& sl, const DevBlock& db,
                             int32_t rows, int32_t first_len, bool growing, uint64_t tree_va, int32_t tree_base,
                             std::string& err) {
    auto sc_va = [&](size_t off) -> uint64_t { return m_scratch_buf_.gpu_addr + off; };
    const bool tq4 = idx_k_is_tq4();
    const int32_t heads = arch_.dsa_n_heads;
    const size_t q_row = static_cast<size_t>(heads) * static_cast<size_t>(arch_.dsa_head_dim) * sizeof(float);
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(arch_.dsa_head_dim * heads));
    const auto* mat = tq4 ? mk_.dsa_scores_mat_tq4 : mk_.dsa_scores_mat;
    const bool by_mat = mat && mk_.dsa_pack_q && arch_.dsa_head_dim == 128 && (heads == 4 || heads == 8);
    uint64_t q_va = sc_va(tq4 ? sc_.idx_q_rot_off : sc_.idx_q_off);
    if (by_mat) {
      if (!burst.push_args(*mk_.dsa_pack_q, static_cast<uint32_t>(rows), 1u, 1u, 256u, 1u, 1u, true, err,
                           q_va, sc_va(sc_.idx_q_pack_off), rows, heads)) {
        return false;
      }
      q_va = sc_va(sc_.idx_q_pack_off);
    }
    const auto* scores = by_mat ? mat : (tq4 ? mk_.dsa_scores_tile_tq4 : mk_.dsa_scores_tile);
    // Of the text a group takes 64 tokens in turn, or 8; of the rows as many as make 64 heads, or 32.
    const int32_t group_keys = by_mat ? 64 : 8;
    const int32_t group_rows = std::max<int32_t>(1, (by_mat ? 64 : 32) / heads);
    const int32_t band = dsa_band_rows(rows, first_len + (growing ? rows - 1 : 0));
    for (int32_t at = 0; at < rows; at += band) {
      const int32_t n = std::min(band, rows - at);
      const int32_t see = first_len + (growing ? at : 0);  // tokens the band's first row sees
      const int32_t kv = growing ? see + n - 1 : see;      // and its last
      const uint32_t groups = std::min<uint32_t>(1024u, static_cast<uint32_t>((kv + group_keys - 1) / group_keys));
      const size_t o = static_cast<size_t>(at);
      const uint64_t lens_va = sc_va(sc_.dsa_topk_seq_lens_off) + o * sizeof(int32_t);
      if (!burst.push_args(*scores, groups, static_cast<uint32_t>((n + group_rows - 1) / group_rows), 1u,
                           by_mat ? 128u : 256u, 1u, 1u, true, err, q_va + o * q_row,
                           sc_va(sc_.idx_w_off) + o * static_cast<size_t>(heads) * sizeof(float),
                           sl.chunk_ptrs_buf.gpu_addr, m_idx_scores_buf_.gpu_addr,
                           tree_va ? tree_va + o * sizeof(uint32_t) : uint64_t{0}, db.dsa_idx_k_idx, m_idx_base_off_,
                           m_idx_half_bytes_, m_kv_chunk_shift_, m_kv_chunk_mask_, n, see - 1, tree_base, kv, w_scale,
                           static_cast<int32_t>(groups), heads) ||
          !emit_metal_gpu_topk(burst, lens_va, n, kv,
                               sc_va(sc_.idx_topk_off) + o * static_cast<size_t>(arch_.dsa_topk) * sizeof(int32_t), err)) {
        return false;
      }
    }
    return true;
  }

  bool forward_trunk_chunk_metal_impl(
      std::span<const int32_t> tokens,
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_last_logits,
      std::vector<float>* out_all_h,
      std::span<const int32_t> multi_slots,
      std::vector<std::vector<float>>* out_all_logits,
      bool tree_mode,
      std::string& err,
      const VisionScatterView* vis_scatter = nullptr,
      ReadingPair* pair = nullptr, int me = 0) {
    const bool is_multi = !multi_slots.empty();
    const bool has_vis_scatter = (vis_scatter != nullptr && vis_scatter->n_rows > 0);
    if (has_vis_scatter && is_multi) {
      err = "NemoChonk Metal backend: vision scatter is not supported in multi-slot decode";
      return false;
    }
    const int32_t M = static_cast<int32_t>(tokens.size());
    const int32_t D = arch_.dim;
    const int32_t S = arch_.num_residuals;
    auto& sl = mslots_[static_cast<size_t>(active_slot_)];
    // The second of a pair stands behind the first, which has not been counted yet when it begins.
    const int32_t pos0 = is_multi ? 0 : sl.cur_pos + ((pair && me == 1) ? opts_.max_batch : 0);
    int32_t n_sparse_slots = 0;
    int32_t max_sparse_seq = 0;
    int32_t max_slot_seq = 0;

    const bool record_gdp_trace =
        tree_mode || (!is_multi && has_mtp() && M >= 2 && M <= kMaxVerifyW && n_logit_rows == M);
    if (record_gdp_trace && !ensure_gdp_trace_backed_metal(err)) return false;

    if (is_multi) {
      const size_t ns = static_cast<size_t>(max_slots());
      auto* conv_ptrs = reinterpret_cast<uint64_t*>(m_scratch_buf_.host_bytes() + sc_.slot_conv_ptrs_off);
      auto* ssm_ptrs = reinterpret_cast<uint64_t*>(m_scratch_buf_.host_bytes() + sc_.slot_ssm_ptrs_off);
      auto* chunk_arr = reinterpret_cast<uint64_t*>(m_scratch_buf_.host_bytes() + sc_.slot_k_ptrs_off);
      auto* chunk_f16_arr = reinterpret_cast<uint64_t*>(m_scratch_buf_.host_bytes() + sc_.slot_v_ptrs_off);
      auto* pos_arr = reinterpret_cast<int32_t*>(m_scratch_buf_.host_bytes() + sc_.slot_pos_arr_off);
      auto* tk_row = reinterpret_cast<int32_t*>(m_scratch_buf_.host_bytes() + sc_.slot_topk_row_arr_off);
      auto* sp_ids = reinterpret_cast<int32_t*>(m_scratch_buf_.host_bytes() + sc_.slot_sparse_ids_off);
      auto* sp_lens = reinterpret_cast<int32_t*>(m_scratch_buf_.host_bytes() + sc_.slot_sparse_seq_lens_off);
      for (int32_t i = 0; i < M; ++i) {
        auto& ms = mslots_[static_cast<size_t>(multi_slots[static_cast<size_t>(i)])];
        if (!ensure_slot_gdp_backed_metal(ms, err)) return false;
        if (!ensure_dsa_kv_backed_metal(ms, ms.cur_pos + 1, err)) return false;
        pos_arr[i] = ms.cur_pos;
        chunk_arr[i] = ms.chunk_ptrs_buf.gpu_addr;
        chunk_f16_arr[i] = ms.chunk_f16_ptrs_buf.valid()
                               ? ms.chunk_f16_ptrs_buf.gpu_addr
                               : ms.chunk_ptrs_buf.gpu_addr;
        const int32_t slen = ms.cur_pos + 1;
        max_slot_seq = std::max(max_slot_seq, slen);
        if (slen > arch_.dsa_topk) {
          tk_row[i] = n_sparse_slots;
          sp_ids[n_sparse_slots] = i;
          sp_lens[n_sparse_slots] = slen;
          max_sparse_seq = std::max(max_sparse_seq, slen);
          ++n_sparse_slots;
        } else {
          tk_row[i] = -1;
        }
        for (int32_t g = 0; g < n_gdp_layers_; ++g) {
          conv_ptrs[static_cast<size_t>(g) * ns + i] =
              ms.gdp_conv_buf.gpu_addr + static_cast<size_t>(g) * gdp_conv_layer_bytes_;
          ssm_ptrs[static_cast<size_t>(g) * ns + i] =
              ms.gdp_ssm_buf.gpu_addr + static_cast<size_t>(g) * gdp_ssm_layer_bytes_;
        }
      }
      if (n_sparse_slots > 0) {
        const size_t need_scores =
            static_cast<size_t>(n_sparse_slots) * static_cast<size_t>(max_sparse_seq) * sizeof(float);
        if (!ensure_idx_scores_backed_metal(need_scores, err)) return false;
      }
    } else {
      if (!ensure_slot_gdp_backed_metal(sl, err)) return false;
      if (!ensure_dsa_kv_backed_metal(sl, pos0 + M, err)) return false;
      if (pos0 + M > arch_.dsa_topk) {
        const int32_t kv_stride = pos0 + M;
        const size_t row_bytes = static_cast<size_t>(kv_stride) * sizeof(float);
        if (!ensure_idx_scores_backed_metal(static_cast<size_t>(dsa_band_rows(M, kv_stride)) * row_bytes, err)) return false;
        auto* seq_lens = reinterpret_cast<int32_t*>(m_scratch_buf_.host_bytes() + sc_.dsa_topk_seq_lens_off);
        for (int32_t m = 0; m < M; ++m) seq_lens[m] = pos0 + m + 1;
      }
    }

    // Pre-allocate & populate optional Pixtral vision scatter buffers BEFORE burst.begin()
    // so MetalBurstBuilder binds their MTLBuffers into the encoder residency set on the first call.
    if (has_vis_scatter) {
      if (!mk_.vis_scatter_streams) {
        err = "NemoChonk Metal library missing k_nc_scatter_embeds_streams_f32 kernel";
        return false;
      }
      const int32_t vn = vis_scatter->n_rows;
      if (vn > M || !vis_scatter->host_embeds || !vis_scatter->local_rows) {
        err = "NemoChonk invalid VisionScatterView";
        return false;
      }
      for (int32_t i = 0; i < vn; ++i) {
        const int32_t lr = vis_scatter->local_rows[i];
        if (lr < 0 || lr >= M) {
          err = "NemoChonk VisionScatterView row out of chunk bounds";
          return false;
        }
      }
      const size_t emb_bytes = static_cast<size_t>(vn) * static_cast<size_t>(D) * sizeof(float);
      const size_t row_bytes = static_cast<size_t>(vn) * sizeof(int32_t);
      if (m_vis_scatter_buf_.size < emb_bytes) {
        metal_dev_.free_shared(m_vis_scatter_buf_);
        const size_t cap = std::max<size_t>(emb_bytes, 64u * static_cast<size_t>(D) * sizeof(float));
        if (!metal_dev_.alloc_shared(cap, m_vis_scatter_buf_, err)) return false;
      }
      if (m_vis_scatter_rows_buf_.size < row_bytes) {
        metal_dev_.free_shared(m_vis_scatter_rows_buf_);
        const size_t cap = std::max<size_t>(4096u, row_bytes);
        if (!metal_dev_.alloc_shared(cap, m_vis_scatter_rows_buf_, err)) return false;
      }
      std::memcpy(m_vis_scatter_buf_.host_bytes(), vis_scatter->host_embeds, emb_bytes);
      std::memcpy(m_vis_scatter_rows_buf_.host_bytes(), vis_scatter->local_rows, row_bytes);
    }

    std::memcpy(m_scratch_buf_.host_bytes() + sc_.tok_off, tokens.data(),
                static_cast<size_t>(M) * sizeof(int32_t));
    std::atomic_thread_fence(std::memory_order_release);

    const bool idx_tq4 = idx_k_is_tq4();
    auto sc_va = [&](size_t off) -> uint64_t { return m_scratch_buf_.gpu_addr + off; };
    std::optional<catalyst_metal::MetalBurstBuilder> own_burst;
    if (!pair) own_burst.emplace(metal_dev_, /*side_by_side=*/fitq2_trunk_);
    auto& burst = pair ? pair->burst : *own_burst;
    if (!burst.begin(err)) return false;
    const bool helped = reading_helped(M) && !is_multi && !tree_mode && !record_gdp_trace;
    ReadingRound own_round(*this, helped && !pair);

    auto emit_quant = [&](uint64_t x_va, uint64_t qs_va, uint64_t qd_va, int32_t m_rows, int32_t K) -> bool {
      return burst.push_args(*mk_.quant_x, static_cast<uint32_t>(m_rows), 1u, 1u, 256u, 1u, 1u, true, err,
                             x_va, qs_va, qd_va, m_rows, K);
    };

    // Residual write (if upd1), then one or two normalized reads. A two-sided FITQ2 trunk reads no Q8
    // inputs, so there it is spread over the device; otherwise one group a row also quantizes.
    auto emit_wide = [&](uint64_t streams_va, uint64_t upd1, uint64_t upd2, uint64_t write_w, uint64_t mix,
                         uint64_t read1, uint64_t rms1, uint64_t read2, uint64_t rms2, int32_t rows) -> bool {
      const uint64_t out1 = sc_va(sc_.norm1_f32_off), out2 = read2 ? sc_va(sc_.norm2_f32_off) : 0ull;
      if (fitq2_trunk_) {
        const auto groups = static_cast<uint32_t>((D + 255) / 256);
        return burst.push_args(*mk_.wide_step, groups, static_cast<uint32_t>(rows), 1u, 256u, 1u, 1u, true, err,
                               streams_va, upd1, upd2, write_w, mix, read1, read2, out1, out2,
                               sc_va(sc_.wide_squares_off), rows, D, S) &&
               burst.push_args(*mk_.wide_norm, groups, static_cast<uint32_t>(rows), 1u, 256u, 1u, 1u, true, err,
                               sc_va(sc_.wide_squares_off), rms1, rms2, out1, out2, rows, D, arch_.norm_eps);
      }
      const uint64_t qs2 = read2 ? sc_va(sc_.x2_qs_off) : 0ull, qd2 = read2 ? sc_va(sc_.x2_qd_off) : 0ull;
      return upd1 ? burst.push_args(*mk_.wide_write_read_rms, static_cast<uint32_t>(rows), 1u, 1u, 256u, 1u, 1u, true, err,
                                    streams_va, upd1, upd2, write_w, mix, read1, rms1,
                                    out1, sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                                    read2, rms2, out2, qs2, qd2, rows, D, S, arch_.norm_eps)
                  : burst.push_args(*mk_.wide_read_rms, static_cast<uint32_t>(rows), 1u, 1u, 256u, 1u, 1u, true, err,
                                    streams_va, read1, rms1, out1, sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                                    read2, rms2, out2, qs2, qd2, rows, D, S, arch_.norm_eps);
    };

    // 1. Embed & replicate to 3 streams
    if (!burst.push_args(*mk_.embed_streams, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                         dev_token_embd_, sc_va(sc_.tok_off), sc_va(sc_.streams_off),
                         M, D, S, embed_fmt_)) {
      return false;
    }

    // 1b. Optional Pixtral Vision embedding scatter into all wide-residual streams
    if (has_vis_scatter) {
      const int32_t vn = vis_scatter->n_rows;
      if (!burst.push_args(*mk_.vis_scatter_streams, static_cast<uint32_t>(vn), 1u, 1u,
                           256u, 1u, 1u, true, err,
                           m_vis_scatter_buf_.gpu_addr, m_vis_scatter_rows_buf_.gpu_addr,
                           sc_va(sc_.streams_off), vn, D, S)) {
        return false;
      }
    }

    // 2. All trunk blocks
    bool next_attn_preloaded = false;
    bool final_head_preloaded = false;
    const int32_t n_final = (out_all_h || tree_mode) ? M : std::max(1, n_logit_rows);
    for (int32_t b = 0; b < arch_.n_blocks; ++b) {
      const auto& db = dev_blocks_[static_cast<size_t>(b)];
      const bool dual_shortcut = db.has_moe && db.has_shortcut_moe && (db.hc_moe_read != 0);

      if (!next_attn_preloaded) {
        if (!emit_wide(sc_va(sc_.streams_off), 0ull, 0ull, 0ull, 0ull, db.hc_attn_read, db.attn_norm,
                       dual_shortcut ? db.hc_moe_read : 0ull, dual_shortcut ? db.ffn_pre_exp_norm : 0ull, M)) {
          return false;
        }
      }
      next_attn_preloaded = false;

      bool routed_done = false;  // the experts have already walked, beside the attention's products
      if (db.is_gdp) {
        bool gdp_fused = false;
        if (const Handout* h = handout_for(db.attn_k)) {
          const uint64_t x = sc_va(sc_.norm1_f32_off);
          routed_done = experts_beside_attention(db);
          if (!emit_handed_out(burst, *h, x, M, err,
                               [&](const DevMatrix& m) {
                                 return sc_va(&m == &db.attn_q ? sc_.q_off : &m == &db.attn_k ? sc_.k_off
                                              : &m == &db.attn_v ? sc_.v_off : sc_.gate_off);
                               },
                               [&] {
                                 return (!routed_done || emit_routed_experts(burst, db, M, err, [&] { return !pair || pair->turn(me); })) &&
                                        emit_metal_small_linear(burst, db.ssm_alpha, x, sc_va(sc_.decay_off), M, false, err) &&
                                        emit_metal_small_linear(burst, db.ssm_beta, x, sc_va(sc_.beta_off), M, false, err);
                               })) {
            return false;
          }
          gdp_fused = true;
        }
        const DevMatrix* gdp_mats[6] = {&db.attn_q, &db.attn_k, &db.attn_v,
                                        &db.ssm_alpha, &db.ssm_beta, &db.attn_gate};
        const uint64_t gdp_ys[6] = {sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                                    sc_va(sc_.decay_off), sc_va(sc_.beta_off), sc_va(sc_.gate_off)};
        if (!gdp_fused && !try_emit_metal_q8_multi(burst, gdp_mats, gdp_ys, 6,
                                     sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), M, gdp_fused, err)) {
          return false;
        }
        if (!gdp_fused && fitq2_trunk_ && fitq2_can_share({&db.attn_q, &db.attn_k, &db.attn_v, &db.attn_gate})) {
          const uint64_t x = sc_va(sc_.norm1_f32_off);
          if (!emit_fitq2_together(burst,
                                   {{&db.attn_q, sc_va(sc_.q_off)}, {&db.attn_k, sc_va(sc_.k_off)},
                                    {&db.attn_v, sc_va(sc_.v_off)}, {&db.attn_gate, sc_va(sc_.gate_off)}},
                                   x, M, err, [&] {
                                     return emit_metal_small_linear(burst, db.ssm_alpha, x, sc_va(sc_.decay_off), M, false, err) &&
                                            emit_metal_small_linear(burst, db.ssm_beta, x, sc_va(sc_.beta_off), M, false, err);
                                   })) {
            return false;
          }
          gdp_fused = true;
        }
        if (!gdp_fused) {
          Fitq2DensePrep prep;  // q, k, v and the gate read one vector
          if (!emit_metal_linear(burst, db.attn_q, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.q_off), M, 0, err, &prep) ||
              !emit_metal_linear(burst, db.attn_k, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.k_off), M, 0, err, &prep) ||
              !emit_metal_linear(burst, db.attn_v, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.v_off), M, 0, err, &prep) ||
              !emit_metal_linear(burst, db.ssm_alpha, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.decay_off), M, 0, err, &prep) ||
              !emit_metal_linear(burst, db.ssm_beta, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.beta_off), M, 0, err, &prep) ||
              !emit_metal_linear(burst, db.attn_gate, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.gate_off), M, 0, err, &prep)) {
            return false;
          }
        }
        const size_t ns_ptrs = static_cast<size_t>(max_slots());
        const uint64_t ssm_va = sl.gdp_ssm_buf.gpu_addr + static_cast<size_t>(db.gdp_idx) * gdp_ssm_layer_bytes_;
        const uint64_t conv_va = sl.gdp_conv_buf.gpu_addr + static_cast<size_t>(db.gdp_idx) * gdp_conv_layer_bytes_;
        const int32_t q_dim_gdp = arch_.gdp_n_v_heads * arch_.gdp_qk_head_dim;
        const int32_t k_dim_gdp = arch_.gdp_num_householder * arch_.gdp_n_v_heads * arch_.gdp_qk_head_dim;
        const int32_t v_dim_gdp = arch_.gdp_num_householder * arch_.gdp_n_v_heads * arch_.gdp_v_head_dim;
        const size_t total_conv_bytes =
            static_cast<size_t>(M) * static_cast<size_t>(q_dim_gdp + k_dim_gdp + v_dim_gdp) * sizeof(uint16_t);
        const bool use_parallel_gdp =
            (!is_multi && !tree_mode && M >= 32 && !record_gdp_trace && arch_.gdp_num_householder <= 4 &&
             total_conv_bytes <= moe_act_bytes_);
        if (is_multi) {
          const uint64_t c_ptrs_va = sc_va(sc_.slot_conv_ptrs_off) + static_cast<size_t>(db.gdp_idx) * ns_ptrs * sizeof(uint64_t);
          const uint64_t s_ptrs_va = sc_va(sc_.slot_ssm_ptrs_off) + static_cast<size_t>(db.gdp_idx) * ns_ptrs * sizeof(uint64_t);
          if (!burst.push_args(*mk_.gdp_step_slots, static_cast<uint32_t>(arch_.gdp_n_v_heads),
                               static_cast<uint32_t>(M), 1u, 256u, 1u, 1u, true, err,
                               sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                               sc_va(sc_.decay_off), sc_va(sc_.beta_off), sc_va(sc_.gate_off),
                               db.ssm_conv1d, db.ssm_a, db.ssm_dt_bias, db.ssm_norm,
                               c_ptrs_va, s_ptrs_va,
                               sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               M, arch_.gdp_n_v_heads, arch_.gdp_num_householder,
                               arch_.gdp_has_decay_min ? 1 : 0, arch_.gdp_decay_min, arch_.norm_eps)) {
            return false;
          }
        } else if (tree_mode) {
          const size_t trace_slots = static_cast<size_t>(solospec::kMaxTreeNodes);
          const uint64_t ssm_tr_va =
              m_gdp_ssm_trace_buf_.gpu_addr + static_cast<size_t>(db.gdp_idx) * trace_slots * gdp_ssm_layer_bytes_;
          const uint64_t conv_tr_va =
              m_gdp_conv_trace_buf_.gpu_addr + static_cast<size_t>(db.gdp_idx) * trace_slots * gdp_conv_layer_bytes_;
          if (!burst.push_args(*mk_.gdp_tree_step, static_cast<uint32_t>(arch_.gdp_n_v_heads), 1u, 1u, 256u, 1u, 1u, true, err,
                               sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                               sc_va(sc_.decay_off), sc_va(sc_.beta_off), sc_va(sc_.gate_off),
                               db.ssm_conv1d, db.ssm_a, db.ssm_dt_bias, db.ssm_norm,
                               conv_va, ssm_va, sc_va(sc_.tree_parent_off),
                               sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               ssm_tr_va, conv_tr_va,
                               M, arch_.gdp_n_v_heads, arch_.gdp_num_householder,
                               arch_.gdp_has_decay_min ? 1 : 0, arch_.gdp_decay_min, arch_.norm_eps)) {
            return false;
          }
        } else if (use_parallel_gdp) {
          const uint64_t q_conv_va = sc_va(sc_.moe_act_off);
          const uint64_t k_conv_va = q_conv_va + static_cast<size_t>(M) * q_dim_gdp * sizeof(uint16_t);
          const uint64_t v_conv_va = k_conv_va + static_cast<size_t>(M) * k_dim_gdp * sizeof(uint16_t);
          if (!burst.push_args(*mk_.gdp_prefill_conv, static_cast<uint32_t>(arch_.gdp_n_v_heads),
                               static_cast<uint32_t>((M + 15) / 16), 1u, 128u, 1u, 1u, true, err,
                               sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                               db.ssm_conv1d, conv_va, q_conv_va, k_conv_va, v_conv_va,
                               M, arch_.gdp_n_v_heads, arch_.gdp_num_householder) ||
              !burst.push_args(*mk_.gdp_prefill_recur, static_cast<uint32_t>(arch_.gdp_n_v_heads),
                               4u, 1u, 128u, 1u, 1u, true, err,
                               sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                               q_conv_va, k_conv_va, v_conv_va,
                               sc_va(sc_.decay_off), sc_va(sc_.beta_off), db.ssm_a, db.ssm_dt_bias,
                               conv_va, ssm_va, sc_va(sc_.attn_out_off),
                               M, arch_.gdp_n_v_heads, arch_.gdp_num_householder,
                               arch_.gdp_has_decay_min ? 1 : 0, arch_.gdp_decay_min) ||
              !burst.push_args(*mk_.gdp_norm_gate_quant, static_cast<uint32_t>(arch_.gdp_n_v_heads),
                               static_cast<uint32_t>(M), 1u, 64u, 1u, 1u, true, err,
                               sc_va(sc_.attn_out_off), sc_va(sc_.gate_off), db.ssm_norm,
                               sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               M, arch_.gdp_n_v_heads, arch_.norm_eps)) {
            return false;
          }
        } else {
          const size_t trace_slots = static_cast<size_t>(solospec::kMaxTreeNodes);
          const uint64_t ssm_tr_va = record_gdp_trace
              ? (m_gdp_ssm_trace_buf_.gpu_addr + static_cast<size_t>(db.gdp_idx) * trace_slots * gdp_ssm_layer_bytes_)
              : 0ull;
          const uint64_t conv_tr_va = record_gdp_trace
              ? (m_gdp_conv_trace_buf_.gpu_addr + static_cast<size_t>(db.gdp_idx) * trace_slots * gdp_conv_layer_bytes_)
              : 0ull;
          if (!burst.push_args(*mk_.gdp_step, static_cast<uint32_t>(arch_.gdp_n_v_heads), 1u, 1u, 256u, 1u, 1u, true, err,
                               sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                               sc_va(sc_.decay_off), sc_va(sc_.beta_off), sc_va(sc_.gate_off),
                               db.ssm_conv1d, db.ssm_a, db.ssm_dt_bias, db.ssm_norm,
                               conv_va, ssm_va, sc_va(sc_.attn_out_off),
                               sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               ssm_tr_va, conv_tr_va,
                               M, arch_.gdp_n_v_heads, arch_.gdp_num_householder,
                               arch_.gdp_has_decay_min ? 1 : 0, arch_.gdp_decay_min, arch_.norm_eps)) {
            return false;
          }
        }
        if (!emit_metal_linear(burst, db.attn_out, sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               sc_va(sc_.upd1_off), M, 0, err)) {
          return false;
        }
      } else {
        // DSA Sparse MQA-256 (FP16 or FWHT-128 TQ4, Split-K, FA2 Q-block, Tree Masks)
        bool dsa_fused = false;
        if (const Handout* h = handout_for(db.attn_q)) {
          const uint64_t x = sc_va(sc_.norm1_f32_off);
          routed_done = experts_beside_attention(db);
          if (!emit_handed_out(burst, *h, x, M, err,
                               [&](const DevMatrix& m) {
                                 return sc_va(&m == &db.attn_q ? sc_.q_off : &m == &db.attn_k ? sc_.k_off : sc_.v_off);
                               },
                               [&] {
                                 return (!routed_done || emit_routed_experts(burst, db, M, err, [&] { return !pair || pair->turn(me); })) &&
                                        (!db.has_dsa_indexer ||
                                         emit_metal_small_linear(burst, db.idx_k, x, sc_va(sc_.idx_k_off), M, false, err));
                               })) {
            return false;
          }
          dsa_fused = true;
        }
        const DevMatrix* dsa_mats[6] = {&db.attn_q, &db.attn_k, &db.attn_v,
                                        db.has_dsa_indexer ? &db.idx_k : nullptr, nullptr, nullptr};
        const uint64_t dsa_ys[6] = {sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                                    sc_va(sc_.idx_k_off), 0ull, 0ull};
        if (!dsa_fused && !try_emit_metal_q8_multi(burst, dsa_mats, dsa_ys, db.has_dsa_indexer ? 4 : 3,
                                     sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), M, dsa_fused, err)) {
          return false;
        }
        if (!dsa_fused && fitq2_trunk_ && fitq2_can_share({&db.attn_q, &db.attn_k, &db.attn_v})) {
          const uint64_t x = sc_va(sc_.norm1_f32_off);
          if (!emit_fitq2_together(burst,
                                   {{&db.attn_q, sc_va(sc_.q_off)}, {&db.attn_k, sc_va(sc_.k_off)}, {&db.attn_v, sc_va(sc_.v_off)}},
                                   x, M, err, [&] {
                                     return !db.has_dsa_indexer ||
                                            emit_metal_small_linear(burst, db.idx_k, x, sc_va(sc_.idx_k_off), M, false, err);
                                   })) {
            return false;
          }
          dsa_fused = true;
        }
        if (!dsa_fused) {
          Fitq2DensePrep prep;  // q, k and v read one vector
          if (!emit_metal_linear(burst, db.attn_q, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.q_off), M, 0, err, &prep) ||
              !emit_metal_linear(burst, db.attn_k, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.k_off), M, 0, err, &prep) ||
              !emit_metal_linear(burst, db.attn_v, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.v_off), M, 0, err, &prep)) {
            return false;
          }
          if (db.has_dsa_indexer &&
              !emit_metal_linear(burst, db.idx_k, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.idx_k_off), M, 0, err)) {
            return false;
          }
        }
        const uint64_t slot_idx_c_ptrs_va = sc_va(sc_.slot_k_ptrs_off);
        uint64_t layer_c_ptrs_va = 0ull;
        int32_t pool_idx = 0;
        size_t layer_stride = 0, kv_half_bytes = 0;
        bool tq4 = false;
        metal_layer_kv_layout(sl, db.dsa_idx, is_multi, layer_c_ptrs_va, pool_idx,
                              layer_stride, kv_half_bytes, tq4);
        if (is_multi) {
          const auto* kw_ki = tq4 ? mk_.mqa_kv_write_slots_tq4 : mk_.mqa_kv_write_slots;
          const uint32_t kw_bx = tq4 ? 128u : 256u;
          if (!burst.push_args(*kw_ki, static_cast<uint32_t>(M), 1u, 1u, kw_bx, 1u, 1u, true, err,
                               sc_va(sc_.k_off), sc_va(sc_.v_off), layer_c_ptrs_va, sc_va(sc_.slot_pos_arr_off),
                               pool_idx, layer_stride, kv_half_bytes,
                               m_kv_chunk_shift_, m_kv_chunk_mask_, M)) {
            return false;
          }
        } else {
          const auto* kw_ki = tq4 ? mk_.mqa_kv_write_tq4 : mk_.mqa_kv_write;
          const uint32_t kw_bx = tq4 ? 128u : 256u;
          if (!burst.push_args(*kw_ki, static_cast<uint32_t>(M), 1u, 1u, kw_bx, 1u, 1u, true, err,
                               sc_va(sc_.k_off), sc_va(sc_.v_off), layer_c_ptrs_va,
                               pool_idx, layer_stride, kv_half_bytes,
                               m_kv_chunk_shift_, m_kv_chunk_mask_, pos0, M)) {
            return false;
          }
        }

        uint64_t topk_va = 0ull;
        const bool need_sparse = is_multi ? (n_sparse_slots > 0) : (pos0 + M > arch_.dsa_topk);
        if (db.has_dsa_indexer && db.dsa_idx_k_idx >= 0) {
          if (is_multi) {
            const auto* ik_ki = idx_tq4 ? mk_.idx_k_write_slots_tq4 : mk_.idx_k_write_slots;
            const uint32_t ik_bx = idx_tq4 ? 32u : 256u;
            if (!burst.push_args(*ik_ki, static_cast<uint32_t>(M), 1u, 1u, ik_bx, 1u, 1u, true, err,
                                 sc_va(sc_.idx_k_off), db.idx_k_norm_w, db.idx_k_norm_b,
                                 slot_idx_c_ptrs_va, sc_va(sc_.slot_pos_arr_off),
                                 db.dsa_idx_k_idx, m_idx_base_off_, m_idx_half_bytes_,
                                 m_kv_chunk_shift_, m_kv_chunk_mask_, M, arch_.dsa_head_dim, arch_.dsa_norm_eps)) {
              return false;
            }
          } else {
            const auto* ik_ki = idx_tq4 ? mk_.idx_k_write_tq4 : mk_.layernorm;
            const uint32_t ik_bx = idx_tq4 ? 32u : 256u;
            if (!burst.push_args(*ik_ki, static_cast<uint32_t>(M), 1u, 1u, ik_bx, 1u, 1u, true, err,
                                 sc_va(sc_.idx_k_off), db.idx_k_norm_w, db.idx_k_norm_b, 0ull,
                                 sl.chunk_ptrs_buf.gpu_addr, db.dsa_idx_k_idx, m_idx_base_off_, m_idx_half_bytes_,
                                 m_kv_chunk_shift_, m_kv_chunk_mask_, pos0, M, arch_.dsa_head_dim, arch_.dsa_norm_eps)) {
              return false;
            }
          }
          if (need_sparse) {
            const float w_scale = 1.0f / std::sqrt(static_cast<float>(arch_.dsa_head_dim * arch_.dsa_n_heads));
            if (!burst.push_args(*mk_.layernorm, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                                 sc_va(sc_.norm1_f32_off), db.idx_q_norm_w, db.idx_q_norm_b, sc_va(sc_.idx_qnorm_off),
                                 0ull, -1, size_t{0}, size_t{0}, 0, 0, 0, M, D, arch_.dsa_norm_eps) ||
                !emit_quant(sc_va(sc_.idx_qnorm_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), M, D) ||
                !emit_metal_linear(burst, db.idx_q_b, sc_va(sc_.idx_qnorm_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                                   sc_va(sc_.idx_q_off), M, 0, err) ||
                !emit_quant(sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), M, D) ||
                !emit_metal_linear(burst, db.idx_proj, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                                   sc_va(sc_.idx_w_off), M, 0, err)) {
              return false;
            }
            if (idx_tq4) {
              if (!burst.push_args(*mk_.q_idx_fwht128, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u, true, err,
                                   sc_va(sc_.idx_q_off), sc_va(sc_.idx_q_rot_off), M, arch_.dsa_n_heads)) {
                return false;
              }
            }
            const uint64_t idx_q_va = idx_tq4 ? sc_va(sc_.idx_q_rot_off) : sc_va(sc_.idx_q_off);
            if (is_multi) {
              const auto* sc_slots_ki = idx_tq4 ? mk_.dsa_scores_slots_tq4 : mk_.dsa_scores_slots;
              const uint32_t t_groups = std::min<uint32_t>(1024u, static_cast<uint32_t>((max_sparse_seq + 7) / 8));
              if (!burst.push_args(*sc_slots_ki, t_groups, static_cast<uint32_t>(n_sparse_slots), 1u, 256u, 1u, 1u, true, err,
                                   idx_q_va, sc_va(sc_.idx_w_off), slot_idx_c_ptrs_va,
                                   sc_va(sc_.slot_pos_arr_off), sc_va(sc_.slot_sparse_ids_off), m_idx_scores_buf_.gpu_addr,
                                   db.dsa_idx_k_idx, m_idx_base_off_, m_idx_half_bytes_,
                                   m_kv_chunk_shift_, m_kv_chunk_mask_,
                                   n_sparse_slots, max_sparse_seq, w_scale, static_cast<int32_t>(t_groups), arch_.dsa_n_heads) ||
                  !emit_metal_gpu_topk(burst, sc_va(sc_.slot_sparse_seq_lens_off), n_sparse_slots, max_sparse_seq,
                                       sc_va(sc_.idx_topk_off), err)) {
                return false;
              }
            } else {
              if (!emit_metal_dsa_places(burst, sl, db, M, pos0 + 1, /*growing=*/true,
                                         tree_mode ? sc_va(sc_.tree_ancestry_off) : 0ull, pos0, err)) {
                return false;
              }
            }
            topk_va = sc_va(sc_.idx_topk_off);
          }
        }

        uint64_t q_attn_va = sc_va(sc_.q_off);
        if (tq4) {
          if (!burst.push_args(*mk_.q_fwht256, static_cast<uint32_t>(arch_.n_heads),
                               static_cast<uint32_t>(M), 1u, 64u, 1u, 1u, true, err,
                               sc_va(sc_.q_off), sc_va(sc_.q_rot_off), M, arch_.n_heads, 0)) {
            return false;
          }
          q_attn_va = sc_va(sc_.q_rot_off);
        }

        if (is_multi) {
          const int32_t max_attend = std::min(max_slot_seq, arch_.dsa_topk);
          const bool use_split = (M <= m_flash_split_rows_cap_ && max_attend >= 256);
          if (use_split) {
            const int32_t n_splits = std::clamp<int32_t>((max_attend + 255) / 256, 2, static_cast<int32_t>(kMetalMaxFlashSplits));
            const auto* sp_ki = tq4 ? mk_.mqa_flash_split_slots_tq4 : mk_.mqa_flash_split_slots;
            if (!burst.push_args(*sp_ki, static_cast<uint32_t>(n_splits), static_cast<uint32_t>(M), mqa_head_bands(),
                                 128u, 1u, 1u, true, err,
                                 q_attn_va, layer_c_ptrs_va, sc_va(sc_.slot_pos_arr_off),
                                 topk_va, sc_va(sc_.slot_topk_row_arr_off), 0ull,
                                 sc_va(sc_.flash_part_m_off), sc_va(sc_.flash_part_l_off), sc_va(sc_.flash_part_o_off),
                                 pool_idx, layer_stride, kv_half_bytes,
                                 m_kv_chunk_shift_, m_kv_chunk_mask_, M, arch_.n_heads, arch_.dsa_topk, n_splits) ||
                !burst.push_args(*mk_.mqa_flash_combine, static_cast<uint32_t>(arch_.n_heads),
                                 static_cast<uint32_t>(M), 1u, 64u, 1u, 1u, true, err,
                                 sc_va(sc_.flash_part_m_off), sc_va(sc_.flash_part_l_off), sc_va(sc_.flash_part_o_off),
                                 sc_va(sc_.attn_out_off), M, n_splits, arch_.n_heads, tq4 ? 1 : 0)) {
              return false;
            }
          } else {
            const auto* sa_ki = tq4 ? mk_.mqa_slots_attn_tq4 : mk_.mqa_slots_attn;
            if (!burst.push_args(*sa_ki, static_cast<uint32_t>(M), 1u, mqa_head_bands(), 128u, 1u, 1u, true, err,
                                 q_attn_va, layer_c_ptrs_va, sc_va(sc_.slot_pos_arr_off),
                                 topk_va, sc_va(sc_.slot_topk_row_arr_off), sc_va(sc_.attn_out_off),
                                 0ull, 0ull, 0ull,
                                 pool_idx, layer_stride, kv_half_bytes,
                                 m_kv_chunk_shift_, m_kv_chunk_mask_, M, arch_.n_heads, arch_.dsa_topk, 1)) {
              return false;
            }
          }
        } else {
          const uint64_t am_va = tree_mode ? sc_va(sc_.tree_ancestry_off) : 0ull;
          const int32_t max_attend = need_sparse ? arch_.dsa_topk : (pos0 + M);
          const bool use_fa2 = (M >= 8 && !need_sparse);
          const bool use_split = (!use_fa2 && M <= m_flash_split_rows_cap_ && max_attend >= 256);
          if (use_fa2) {
            const auto* fa2_ki = tq4 ? mk_.mqa_prefill_fa2_tq4 : mk_.mqa_prefill_fa2;
            if (!burst.push_args(*fa2_ki, static_cast<uint32_t>((M + 1) / 2),
                                 static_cast<uint32_t>((arch_.n_heads + 7) / 8), 1u, 128u, 1u, 1u, true, err,
                                 q_attn_va, layer_c_ptrs_va, 0ull, sc_va(sc_.attn_out_off),
                                 am_va, 0ull, 0ull, 0ull,
                                 pool_idx, layer_stride, kv_half_bytes,
                                 m_kv_chunk_shift_, m_kv_chunk_mask_,
                                 M, arch_.n_heads, pos0, 0, pos0, arch_.dsa_topk, 1)) {
              return false;
            }
          } else if (use_split) {
            const int32_t n_splits = std::clamp<int32_t>((max_attend + 255) / 256, 2, static_cast<int32_t>(kMetalMaxFlashSplits));
            const auto* sp_ki = tq4 ? mk_.mqa_flash_split_tq4 : mk_.mqa_flash_split;
            if (!burst.push_args(*sp_ki, static_cast<uint32_t>(n_splits), static_cast<uint32_t>(M), mqa_head_bands(),
                                 128u, 1u, 1u, true, err,
                                 q_attn_va, layer_c_ptrs_va, topk_va, 0ull, am_va,
                                 sc_va(sc_.flash_part_m_off), sc_va(sc_.flash_part_l_off), sc_va(sc_.flash_part_o_off),
                                 pool_idx, layer_stride, kv_half_bytes,
                                 m_kv_chunk_shift_, m_kv_chunk_mask_,
                                 M, arch_.n_heads, pos0, 0, pos0, arch_.dsa_topk, n_splits) ||
                !burst.push_args(*mk_.mqa_flash_combine, static_cast<uint32_t>(arch_.n_heads),
                                 static_cast<uint32_t>(M), 1u, 64u, 1u, 1u, true, err,
                                 sc_va(sc_.flash_part_m_off), sc_va(sc_.flash_part_l_off), sc_va(sc_.flash_part_o_off),
                                 sc_va(sc_.attn_out_off), M, n_splits, arch_.n_heads, tq4 ? 1 : 0)) {
              return false;
            }
          } else {
            const auto* att_ki = tq4 ? mk_.mqa_attn_tq4 : mk_.mqa_attn;
            if (!burst.push_args(*att_ki, static_cast<uint32_t>(M), 1u, mqa_head_bands(), 128u, 1u, 1u, true, err,
                                 q_attn_va, layer_c_ptrs_va, topk_va, sc_va(sc_.attn_out_off), am_va,
                                 0ull, 0ull, 0ull,
                                 pool_idx, layer_stride, kv_half_bytes,
                                 m_kv_chunk_shift_, m_kv_chunk_mask_,
                                 M, arch_.n_heads, pos0, 0, pos0, arch_.dsa_topk, 1)) {
              return false;
            }
          }
        }
        const int32_t qdim = arch_.n_heads * arch_.head_dim;
        if (!emit_quant(sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), M, qdim) ||
            !emit_metal_linear(burst, db.attn_out, sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               sc_va(sc_.upd1_off), M, 0, err)) {
          return false;
        }
      }

      if (db.has_dense_ffn || db.has_moe) {
        if (!emit_wide(sc_va(sc_.streams_off), sc_va(sc_.upd1_off), 0ull, db.hc_attn_write, db.hc_attn_mix,
                       db.hc_ffn_read, db.ffn_norm, 0ull, 0ull, M)) {
          return false;
        }
      } else {
        if (!burst.push_args(*mk_.wide_write, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(M), 1u,
                             256u, 1u, 1u, true, err,
                             sc_va(sc_.streams_off), sc_va(sc_.upd1_off), 0ull,
                             db.hc_attn_write, db.hc_attn_mix, M, D, S)) {
          return false;
        }
      }

      auto emit_ffn_write_and_next = [&](uint64_t ffn_upd2_va) -> bool {
        if (b + 1 < arch_.n_blocks) {
          const auto& nb = dev_blocks_[static_cast<size_t>(b + 1)];
          const bool nxt_dual = nb.has_moe && nb.has_shortcut_moe && (nb.hc_moe_read != 0);
          next_attn_preloaded = true;
          return emit_wide(sc_va(sc_.streams_off), sc_va(sc_.upd1_off), ffn_upd2_va, db.hc_ffn_write, db.hc_ffn_mix,
                           nb.hc_attn_read, nb.attn_norm, nxt_dual ? nb.hc_moe_read : 0ull,
                           nxt_dual ? nb.ffn_pre_exp_norm : 0ull, M);
        }
        if (n_final == M) {
          final_head_preloaded = true;
          return emit_wide(sc_va(sc_.streams_off), sc_va(sc_.upd1_off), ffn_upd2_va, db.hc_ffn_write, db.hc_ffn_mix,
                           dev_hc_head_read_, dev_output_norm_, 0ull, 0ull, M);
        }
        return burst.push_args(*mk_.wide_write, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(M), 1u,
                               256u, 1u, 1u, true, err,
                               sc_va(sc_.streams_off), sc_va(sc_.upd1_off), ffn_upd2_va,
                               db.hc_ffn_write, db.hc_ffn_mix, M, D, S);
      };

      if (db.has_dense_ffn) {
        const int32_t H_ffn = db.ffn_up.rows;
        if (!handout_for(db.ffn_up) && fitq2_trunk_ && fitq2_two_sided(db.ffn_up) && fitq2_two_sided(db.ffn_down)) {
          const uint64_t z = fitq2_out_va(0, M);
          if (!emit_fitq2_rotate_in(burst, db.ffn_up, sc_va(sc_.norm1_f32_off), 0, M, true, err) ||
              !emit_fitq2_pack(burst, db.ffn_up, 0, M, true, err) ||
              !emit_fitq2_multiply(burst, db.ffn_up, 0, z, M, 0, true, err) ||
              !emit_fitq2_activate(burst, db.ffn_up, z, db.ffn_down, 0, M, true, err) ||
              !emit_fitq2_pack(burst, db.ffn_down, 0, M, true, err) ||
              !emit_fitq2_multiply(burst, db.ffn_down, 0, z, M, 0, true, err) ||
              !emit_fitq2_rotate_out(burst, db.ffn_down, z, sc_va(sc_.upd1_off), M, 0, true, err) ||
              !emit_ffn_write_and_next(0ull)) {
            return false;
          }
        } else if (!emit_metal_linear(burst, db.ffn_up, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               sc_va(sc_.ffn_h_off), M, 0, err) ||
            !burst.push_args(*mk_.clamped_relu2, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                             sc_va(sc_.ffn_h_off), sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                             M, H_ffn, arch_.clamp_scale) ||
            !emit_metal_linear(burst, db.ffn_down, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               sc_va(sc_.upd1_off), M, 0, err) ||
            !emit_ffn_write_and_next(0ull)) {
          return false;
        }
      } else if (db.has_moe) {
        const int32_t H_sh = db.ffn_up_shexp.rows;
        const uint64_t r_f32 = dual_shortcut ? sc_va(sc_.norm2_f32_off) : sc_va(sc_.norm1_f32_off);
        const uint64_t r_qs = dual_shortcut ? sc_va(sc_.x2_qs_off) : sc_va(sc_.x_qs_off);
        const uint64_t r_qd = dual_shortcut ? sc_va(sc_.x2_qd_off) : sc_va(sc_.x_qd_off);
        const int32_t L = arch_.moe_latent_dim;
        const int32_t H_exp = arch_.expert_hidden_dim;
        const bool side_by_side = fitq2_trunk_ && fitq2_two_sided(db.ffn_up_shexp) && fitq2_two_sided(db.ffn_down_shexp) &&
                                  fitq2_two_sided(db.ffn_latent_down) && db.ffn_up_exps.all_t3p5 && db.ffn_down_exps.all_t3p5;
        auto emit_router_pick = [&](bool wait) {
          return burst.push_args(*mk_.router_topk, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, wait, err,
                                 sc_va(sc_.router_logits_off), db.ffn_exp_probs_b,
                                 sc_va(sc_.topk_ids_off), sc_va(sc_.topk_w_off),
                                 M, arch_.n_experts, arch_.top_k, arch_.routed_scale,
                                 arch_.router_bias_in_score_space ? 1 : 0);
        };
        if (routed_done && handout_for(db.ffn_up_shexp) && handout_for(db.ffn_down_shexp)) {
          // Only the shared expert is left, and it is handed out. While the helpers do its two products the
          // other walk of a pair writes on.
          const Handout *up = handout_for(db.ffn_up_shexp), *down = handout_for(db.ffn_down_shexp);
          if (!emit_handed_out(burst, *up, sc_va(sc_.norm1_f32_off), M, err,
                               [&](const DevMatrix&) { return sc_va(sc_.ffn_h_off); },
                               [&] { return !pair || pair->turn(me, /*start=*/true); }) ||
              !burst.push_args(*mk_.clamped_relu2, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                               sc_va(sc_.ffn_h_off), sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               M, H_sh, arch_.clamp_scale) ||
              !emit_handed_out(burst, *down, sc_va(sc_.ffn_h_off), M, err,
                               [&](const DevMatrix&) { return sc_va(sc_.upd1_off); }, [&] { return !pair || pair->turn(me); })) {
            return false;
          }
        } else if (routed_done) {
          const uint64_t z = fitq2_out_va(0, M);
          if (!emit_fitq2_rotate_in(burst, db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), 0, M, true, err) ||
              !emit_fitq2_pack(burst, db.ffn_up_shexp, 0, M, true, err) ||
              !emit_fitq2_multiply(burst, db.ffn_up_shexp, 0, z, M, 0, true, err) ||
              !emit_fitq2_activate(burst, db.ffn_up_shexp, z, db.ffn_down_shexp, 0, M, true, err) ||
              !emit_fitq2_pack(burst, db.ffn_down_shexp, 0, M, true, err) ||
              !emit_fitq2_multiply(burst, db.ffn_down_shexp, 0, z, M, 0, true, err) ||
              !emit_fitq2_rotate_out(burst, db.ffn_down_shexp, z, sc_va(sc_.upd1_off), M, 0, true, err)) {
            return false;
          }
        } else if (side_by_side) {
          // The shared expert walks beneath the routed ones: its up projection beside the latent one and
          // the router, its down projection beside the experts' W1, its last rotation beside their W2.
          const uint64_t z_sh = fitq2_out_va(0, M), z_lat = fitq2_out_va(static_cast<size_t>(H_sh), M);
          if (!emit_fitq2_rotate_in(burst, db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), 0, M, true, err) ||
              !emit_fitq2_rotate_in(burst, db.ffn_latent_down, r_f32, 1, M, false, err) ||
              !emit_fitq2_pack(burst, db.ffn_up_shexp, 0, M, true, err) ||
              !emit_fitq2_pack(burst, db.ffn_latent_down, 1, M, false, err) ||
              !emit_fitq2_multiply(burst, db.ffn_up_shexp, 0, z_sh, M, 0, true, err) ||
              !emit_fitq2_multiply(burst, db.ffn_latent_down, 1, z_lat, M, 0, false, err) ||
              !emit_metal_small_linear(burst, db.ffn_gate_inp, r_f32, sc_va(sc_.router_logits_off), M, false, err) ||
              !emit_fitq2_activate(burst, db.ffn_up_shexp, z_sh, db.ffn_down_shexp, 0, M, true, err) ||
              !emit_fitq2_rotate_out(burst, db.ffn_latent_down, z_lat, sc_va(sc_.lat_in_off), M, 0, false, err) ||
              !emit_router_pick(false) || !emit_fitq2_pack(burst, db.ffn_down_shexp, 0, M, true, err) ||
              !emit_metal_moe_exps(
                  burst, db, M, arch_.top_k, H_exp, L, err,
                  [&] { return emit_fitq2_multiply(burst, db.ffn_down_shexp, 0, z_sh, M, 0, false, err); },
                  [&] { return emit_fitq2_rotate_out(burst, db.ffn_down_shexp, z_sh, sc_va(sc_.upd1_off), M, 0, false, err); })) {
            return false;
          }
        } else if (!emit_metal_linear(burst, db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               sc_va(sc_.ffn_h_off), M, 0, err) ||
            !emit_metal_linear(burst, db.ffn_gate_inp, r_f32, r_qs, r_qd, sc_va(sc_.router_logits_off), M, 0, err) ||
            !emit_metal_linear(burst, db.ffn_latent_down, r_f32, r_qs, r_qd, sc_va(sc_.lat_in_off), M, 0, err) ||
            !burst.push_args(*mk_.clamped_relu2, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                             sc_va(sc_.ffn_h_off), sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                             M, H_sh, arch_.clamp_scale) ||
            !emit_router_pick(true) ||
            !emit_metal_linear(burst, db.ffn_down_shexp, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               sc_va(sc_.upd1_off), M, 0, err)) {
          return false;
        }
        if (!routed_done && !side_by_side && !emit_metal_moe_exps(burst, db, M, arch_.top_k, H_exp, L, err)) {
          return false;
        }
        if ((!routed_done &&
             (!burst.push_args(*mk_.moe_reduce_rmsnorm, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                               sc_va(sc_.moe_lat_part_off), db.ffn_routed_norm, sc_va(sc_.lat_out_off),
                               sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               M, arch_.top_k, L, arch_.norm_eps) ||
              !emit_metal_linear(burst, db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                                 sc_va(sc_.upd2_off), M, 0, err))) ||
            !emit_ffn_write_and_next(sc_va(sc_.upd2_off))) {
          return false;
        }
      }
    }

    // 3. Final wide-residual readout + output_norm
    const int32_t row_start = M - n_final;
    const uint64_t final_streams_va =
        sc_va(sc_.streams_off) + static_cast<size_t>(row_start) * S * D * sizeof(float);
    if (!final_head_preloaded) {
      if (!emit_wide(final_streams_va, 0ull, 0ull, 0ull, 0ull, dev_hc_head_read_, dev_output_norm_, 0ull, 0ull, n_final)) {
        return false;
      }
    }
    if (n_logit_rows > 0) {
      const int32_t logit_row_off = n_final - n_logit_rows;
      const uint64_t ln_f32 = sc_va(sc_.norm1_f32_off) + static_cast<size_t>(logit_row_off) * D * sizeof(float);
      const uint64_t ln_qs  = sc_va(sc_.x_qs_off) + static_cast<size_t>(logit_row_off) * D;
      const uint64_t ln_qd  = sc_va(sc_.x_qd_off) + static_cast<size_t>(logit_row_off) * (D / 32) * sizeof(float);
      if (!emit_metal_linear(burst, dev_output_w_, ln_f32, ln_qs, ln_qd, m_logits_buf_.gpu_addr, n_logit_rows, 0, err) ||
          !burst.push_args(*mk_.argmax_f32, static_cast<uint32_t>(n_logit_rows), 1u, 1u, 256u, 1u, 1u, true, err,
                           m_logits_buf_.gpu_addr, sc_va(sc_.argmax_off), n_logit_rows, arch_.vocab_size)) {
        return false;
      }
    }

    if (pair ? !pair->end(me, err) : (!burst.submit_and_wait(err) || !own_round.finish(err))) return false;
    std::atomic_thread_fence(std::memory_order_acquire);

    const float* final_h_ptr = reinterpret_cast<const float*>(m_scratch_buf_.host_bytes() + sc_.norm1_f32_off);
    if (is_multi) {
      out_argmax.resize(static_cast<size_t>(M));
      std::memcpy(out_argmax.data(), m_scratch_buf_.host_bytes() + sc_.argmax_off,
                  static_cast<size_t>(M) * sizeof(int32_t));
      if (out_all_logits) out_all_logits->resize(static_cast<size_t>(M));
      for (int32_t i = 0; i < M; ++i) {
        auto& ms = mslots_[static_cast<size_t>(multi_slots[static_cast<size_t>(i)])];
        std::memcpy(ms.trunk_last_h.data(),
                    final_h_ptr + static_cast<size_t>(i) * D,
                    static_cast<size_t>(D) * sizeof(float));
        if (out_all_logits) {
          auto& dst = (*out_all_logits)[static_cast<size_t>(i)];
          dst.resize(static_cast<size_t>(arch_.vocab_size));
          const float* row = static_cast<const float*>(m_logits_buf_.host_ptr) +
                             static_cast<size_t>(i) * arch_.vocab_size;
          std::memcpy(dst.data(), row, static_cast<size_t>(arch_.vocab_size) * sizeof(float));
        }
        ms.cur_pos += 1;
        ms.mtp_pos = std::max(0, ms.cur_pos - 1);
      }
      return true;
    }
    if (out_all_h) {
      out_all_h->insert(out_all_h->end(), final_h_ptr, final_h_ptr + static_cast<size_t>(M) * D);
    }
    if (!tree_mode) {
      std::memcpy(sl.trunk_last_h.data(),
                  final_h_ptr + static_cast<size_t>(n_final - 1) * D,
                  static_cast<size_t>(D) * sizeof(float));
    }
    out_argmax.resize(static_cast<size_t>(n_logit_rows));
    if (n_logit_rows > 0) {
      std::memcpy(out_argmax.data(), m_scratch_buf_.host_bytes() + sc_.argmax_off,
                  static_cast<size_t>(n_logit_rows) * sizeof(int32_t));
      if (out_last_logits) {
        out_last_logits->resize(static_cast<size_t>(arch_.vocab_size));
        const float* last_row = static_cast<const float*>(m_logits_buf_.host_ptr) +
                                static_cast<size_t>(n_logit_rows - 1) * arch_.vocab_size;
        std::memcpy(out_last_logits->data(), last_row,
                    static_cast<size_t>(arch_.vocab_size) * sizeof(float));
      }
      if (out_all_logits) {
        out_all_logits->resize(static_cast<size_t>(n_logit_rows));
        for (int32_t r = 0; r < n_logit_rows; ++r) {
          auto& dst = (*out_all_logits)[static_cast<size_t>(r)];
          dst.resize(static_cast<size_t>(arch_.vocab_size));
          const float* row = static_cast<const float*>(m_logits_buf_.host_ptr) +
                             static_cast<size_t>(r) * arch_.vocab_size;
          std::memcpy(dst.data(), row, static_cast<size_t>(arch_.vocab_size) * sizeof(float));
        }
      }
    }
    if (!tree_mode) sl.cur_pos += M;
    return true;
  }

  // Look-back rows need only a key and a value each, from the token and the trunk's hidden state: many at
  // once, without the draft block's attention and experts.
  bool write_mtp_rows_metal(const MtpRowFeed& feed, std::string& err) {
    const auto& db = dev_blocks_[static_cast<size_t>(arch_.n_blocks)];
    const int32_t D = arch_.dim, kd = db.attn_k.rows, vd = db.attn_v.rows;
    const size_t total = feed.pos.size(), d = static_cast<size_t>(D);
    auto sc_va = [&](size_t off) -> uint64_t { return m_scratch_buf_.gpu_addr + off; };
    for (size_t off = 0; off < total; off += mtp_feed_rows_cap_) {
      const size_t n = std::min(mtp_feed_rows_cap_, total - off);
      const int32_t B = static_cast<int32_t>(n);
      const uint32_t b = static_cast<uint32_t>(B);
      for (size_t i = 0; i < n; ++i) {
        auto& sl = mslots_[static_cast<size_t>(feed.slot[off + i])];
        if (!ensure_slot_gdp_backed_metal(sl, err) || !ensure_dsa_kv_backed_metal(sl, feed.pos[off + i] + 1, err)) return false;
      }
      std::memcpy(m_scratch_buf_.host_bytes() + sc_.tok_off, feed.tok.data() + off, n * sizeof(int32_t));
      std::memcpy(m_scratch_buf_.host_bytes() + sc_.mtp_feed_h_off, feed.h.data() + off * d, n * d * sizeof(float));
      std::atomic_thread_fence(std::memory_order_release);
      const uint64_t x = sc_va(sc_.norm1_f32_off), qs = sc_va(sc_.x_qs_off), qd = sc_va(sc_.x_qd_off);
      catalyst_metal::MetalBurstBuilder burst(metal_dev_);
      if (!burst.begin(err) ||
          !burst.push_args(*mk_.embed_streams, b, 1u, 1u, 256u, 1u, 1u, true, err,
                           dev_token_embd_, sc_va(sc_.tok_off), sc_va(sc_.upd1_off), B, D, 1, embed_fmt_) ||
          !burst.push_args(*mk_.mtp_concat_norm, b, 1u, 1u, 256u, 1u, 1u, true, err,
                           sc_va(sc_.upd1_off), sc_va(sc_.mtp_feed_h_off), db.nextn_enorm, db.nextn_hnorm,
                           sc_va(sc_.mtp_feed_cat_off), qs, qd, B, D, arch_.norm_eps) ||
          !emit_metal_linear(burst, db.nextn_eh_proj, sc_va(sc_.mtp_feed_cat_off), qs, qd, sc_va(sc_.upd1_off), B, 0, err) ||
          !burst.push_args(*mk_.rms_norm, b, 1u, 1u, 256u, 1u, 1u, true, err,
                           sc_va(sc_.upd1_off), 0ull, 0ull, db.attn_norm, x, qs, qd, B, D, arch_.norm_eps) ||
          !emit_metal_linear(burst, db.attn_k, x, qs, qd, sc_va(sc_.k_off), B, 0, err) ||
          !emit_metal_linear(burst, db.attn_v, x, qs, qd, sc_va(sc_.v_off), B, 0, err)) {
        return false;
      }
      // Neighbouring places of one caller are written together.
      for (size_t i = 0; i < n;) {
        size_t j = i + 1;
        while (j < n && feed.slot[off + j] == feed.slot[off + i] && feed.pos[off + j] == feed.pos[off + j - 1] + 1) ++j;
        uint64_t ptrs_va = 0ull;
        int32_t pool_idx = 0;
        size_t layer_stride = 0, half_bytes = 0;
        bool tq4 = false;
        metal_layer_kv_layout(mslots_[static_cast<size_t>(feed.slot[off + i])], db.dsa_idx, /*is_multi=*/false, ptrs_va,
                              pool_idx, layer_stride, half_bytes, tq4);
        const int32_t rows = static_cast<int32_t>(j - i);
        if (!burst.push_args(tq4 ? *mk_.mqa_kv_write_tq4 : *mk_.mqa_kv_write, static_cast<uint32_t>(rows), 1u, 1u,
                             tq4 ? 128u : 256u, 1u, 1u, true, err,
                             sc_va(sc_.k_off) + i * static_cast<size_t>(kd) * sizeof(float),
                             sc_va(sc_.v_off) + i * static_cast<size_t>(vd) * sizeof(float), ptrs_va,
                             pool_idx, layer_stride, half_bytes, m_kv_chunk_shift_, m_kv_chunk_mask_, feed.pos[off + i], rows)) {
          return false;
        }
        i = j;
      }
      if (!burst.submit_and_wait(err)) return false;
      std::atomic_thread_fence(std::memory_order_acquire);
    }
    return true;
  }

  bool forward_mtp_one(
      int32_t tok_id, int32_t m_pos, bool from_trunk_h, int32_t& out_tok, std::string& err,
      std::vector<float>* out_logits = nullptr) {
    return forward_mtp_one_impl_metal(tok_id, m_pos, from_trunk_h, nullptr, true, out_tok, err, out_logits);
  }

  bool forward_mtp_one_ext(
      int32_t tok_id, int32_t m_pos, const float* ext_h, bool compute_logits, int32_t& out_tok, std::string& err) {
    return forward_mtp_one_impl_metal(tok_id, m_pos, false, ext_h, compute_logits, out_tok, err);
  }

  bool forward_mtp_one_impl_metal(
      int32_t tok_id, int32_t m_pos, bool from_trunk_h, const float* ext_h,
      bool compute_logits, int32_t& out_tok, std::string& err,
      std::vector<float>* out_logits = nullptr) {
    auto& sl = mslots_[static_cast<size_t>(active_slot_)];
    if (!ensure_slot_gdp_backed_metal(sl, err)) return false;
    if (!ensure_dsa_kv_backed_metal(sl, m_pos + 1, err)) return false;
    sl.mtp_rows.wrote(m_pos);
    const auto& db = dev_blocks_[static_cast<size_t>(arch_.n_blocks)];
    const int32_t D = arch_.dim;
    const int32_t L = arch_.moe_latent_dim;
    const int32_t H_exp = arch_.expert_hidden_dim;
    const int32_t H_sh = db.ffn_up_shexp.rows;
    uint64_t mtp_c_ptrs_va = 0ull;
    int32_t mtp_pool_idx = 0;
    size_t mtp_layer_stride = 0, mtp_half_bytes = 0;
    bool tq4 = false;
    metal_layer_kv_layout(sl, db.dsa_idx, /*is_multi=*/false, mtp_c_ptrs_va, mtp_pool_idx,
                          mtp_layer_stride, mtp_half_bytes, tq4);

    *reinterpret_cast<int32_t*>(m_scratch_buf_.host_bytes() + sc_.tok_off) = tok_id;
    if (ext_h) {
      std::memcpy(m_scratch_buf_.host_bytes() + sc_.mtp_last_h_off, ext_h, static_cast<size_t>(D) * sizeof(float));
    } else if (from_trunk_h) {
      std::memcpy(m_scratch_buf_.host_bytes() + sc_.trunk_last_h_off, sl.trunk_last_h.data(), static_cast<size_t>(D) * sizeof(float));
    } else {
      std::memcpy(m_scratch_buf_.host_bytes() + sc_.mtp_last_h_off, sl.mtp_last_h.data(), static_cast<size_t>(D) * sizeof(float));
    }
    std::atomic_thread_fence(std::memory_order_release);

    const int32_t win_start = sl.mtp_rows.first(m_pos, mtp_window());
    const uint64_t h_in_va = from_trunk_h ? (m_scratch_buf_.gpu_addr + sc_.trunk_last_h_off)
                                          : (m_scratch_buf_.gpu_addr + sc_.mtp_last_h_off);
    auto sc_va = [&](size_t off) -> uint64_t { return m_scratch_buf_.gpu_addr + off; };

    catalyst_metal::MetalBurstBuilder burst(metal_dev_);
    if (!burst.begin(err)) return false;

    auto emit_lin1 = [&](const DevMatrix& mat, uint64_t xf, uint64_t xq, uint64_t xd, uint64_t y,
                         int32_t add_r) -> bool {
      return emit_metal_linear(burst, mat, xf, xq, xd, y, 1, add_r, err);
    };

    if (!burst.push_args(*mk_.embed_streams, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         dev_token_embd_, sc_va(sc_.tok_off), sc_va(sc_.upd1_off), 1, D, 1, embed_fmt_) ||
        !burst.push_args(*mk_.mtp_concat_norm, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.upd1_off), h_in_va, db.nextn_enorm, db.nextn_hnorm,
                         sc_va(sc_.mtp_cat_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                         1, D, arch_.norm_eps) ||
        !emit_lin1(db.nextn_eh_proj, sc_va(sc_.mtp_cat_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                   sc_va(sc_.mtp_res_off), 0) ||
        !burst.push_args(*mk_.rms_norm, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.mtp_res_off), 0ull, 0ull, db.attn_norm,
                         sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                         1, D, arch_.norm_eps)) {
      return false;
    }
    if (db.has_shortcut_moe) {
      if (!burst.push_args(*mk_.rms_norm, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                           sc_va(sc_.mtp_res_off), 0ull, 0ull, db.ffn_pre_exp_norm,
                           sc_va(sc_.norm2_f32_off), sc_va(sc_.x2_qs_off), sc_va(sc_.x2_qd_off),
                           1, D, arch_.norm_eps)) {
        return false;
      }
    }

    const int32_t qdim = arch_.n_heads * arch_.head_dim;
    bool mtp_qkv_fused = false;
    const DevMatrix* qkv_mats[6] = {&db.attn_q, &db.attn_k, &db.attn_v, nullptr, nullptr, nullptr};
    const uint64_t qkv_ys[6] = {sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off), 0ull, 0ull, 0ull};
    if (!try_emit_metal_q8_multi(burst, qkv_mats, qkv_ys, 3,
                                 sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                                 1, mtp_qkv_fused, err)) {
      return false;
    }
    if (!mtp_qkv_fused) {
      if (!emit_lin1(db.attn_q, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.q_off), 0) ||
          !emit_lin1(db.attn_k, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.k_off), 0) ||
          !emit_lin1(db.attn_v, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.v_off), 0)) {
        return false;
      }
    }

    const auto* kw_ki = tq4 ? mk_.mqa_kv_write_tq4 : mk_.mqa_kv_write;
    const uint32_t kw_bx = tq4 ? 128u : 256u;
    if (!burst.push_args(*kw_ki, 1u, 1u, 1u, kw_bx, 1u, 1u, true, err,
                         sc_va(sc_.k_off), sc_va(sc_.v_off), mtp_c_ptrs_va,
                         mtp_pool_idx, mtp_layer_stride, mtp_half_bytes,
                         m_kv_chunk_shift_, m_kv_chunk_mask_, m_pos, 1)) {
      return false;
    }
    uint64_t q_attn_va = sc_va(sc_.q_off);
    if (tq4) {
      if (!burst.push_args(*mk_.q_fwht256, static_cast<uint32_t>(arch_.n_heads), 1u, 1u,
                           64u, 1u, 1u, true, err,
                           sc_va(sc_.q_off), sc_va(sc_.q_rot_off), 1, arch_.n_heads, 0)) {
        return false;
      }
      q_attn_va = sc_va(sc_.q_rot_off);
    }
    const int32_t n_attend = std::max(0, (m_pos + 1) - win_start);
    if (n_attend >= 256) {
      const int32_t n_splits = std::clamp<int32_t>((n_attend + 255) / 256, 2, static_cast<int32_t>(kMetalMaxFlashSplits));
      const auto* sp_ki = tq4 ? mk_.mqa_flash_split_tq4 : mk_.mqa_flash_split;
      if (!burst.push_args(*sp_ki, static_cast<uint32_t>(n_splits), 1u, mqa_head_bands(), 128u, 1u, 1u, true, err,
                           q_attn_va, mtp_c_ptrs_va, 0ull, 0ull, 0ull,
                           sc_va(sc_.flash_part_m_off), sc_va(sc_.flash_part_l_off), sc_va(sc_.flash_part_o_off),
                           mtp_pool_idx, mtp_layer_stride, mtp_half_bytes,
                           m_kv_chunk_shift_, m_kv_chunk_mask_,
                           1, arch_.n_heads, m_pos, win_start, m_pos, arch_.dsa_topk, n_splits) ||
          !burst.push_args(*mk_.mqa_flash_combine, static_cast<uint32_t>(arch_.n_heads), 1u, 1u,
                           64u, 1u, 1u, true, err,
                           sc_va(sc_.flash_part_m_off), sc_va(sc_.flash_part_l_off), sc_va(sc_.flash_part_o_off),
                           sc_va(sc_.attn_out_off), 1, n_splits, arch_.n_heads, tq4 ? 1 : 0)) {
        return false;
      }
    } else {
      const auto* att_ki = tq4 ? mk_.mqa_attn_tq4 : mk_.mqa_attn;
      if (!burst.push_args(*att_ki, 1u, 1u, mqa_head_bands(), 128u, 1u, 1u, true, err,
                           q_attn_va, mtp_c_ptrs_va, 0ull, sc_va(sc_.attn_out_off), 0ull,
                           0ull, 0ull, 0ull,
                           mtp_pool_idx, mtp_layer_stride, mtp_half_bytes,
                           m_kv_chunk_shift_, m_kv_chunk_mask_,
                           1, arch_.n_heads, m_pos, win_start, m_pos, arch_.dsa_topk, 1)) {
        return false;
      }
    }

    if (!burst.push_args(*mk_.quant_x, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), 1, qdim) ||
        !emit_lin1(db.attn_out, sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.upd1_off), 0) ||
        !burst.push_args(*mk_.rms_norm, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.mtp_res_off), sc_va(sc_.upd1_off), sc_va(sc_.mtp_res_off), db.ffn_norm,
                         sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                         1, D, arch_.norm_eps)) {
      return false;
    }

    const uint64_t r_f32 = db.has_shortcut_moe ? sc_va(sc_.norm2_f32_off) : sc_va(sc_.norm1_f32_off);
    const uint64_t r_qs = db.has_shortcut_moe ? sc_va(sc_.x2_qs_off) : sc_va(sc_.x_qs_off);
    const uint64_t r_qd = db.has_shortcut_moe ? sc_va(sc_.x2_qd_off) : sc_va(sc_.x_qd_off);
    if (!emit_lin1(db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.ffn_h_off), 0) ||
        !emit_lin1(db.ffn_gate_inp, r_f32, r_qs, r_qd, sc_va(sc_.router_logits_off), 0) ||
        !emit_lin1(db.ffn_latent_down, r_f32, r_qs, r_qd, sc_va(sc_.lat_in_off), 0) ||
        !burst.push_args(*mk_.clamped_relu2, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.ffn_h_off), sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                         1, H_sh, arch_.clamp_scale) ||
        !burst.push_args(*mk_.router_topk, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.router_logits_off), db.ffn_exp_probs_b,
                         sc_va(sc_.topk_ids_off), sc_va(sc_.topk_w_off),
                         1, arch_.n_experts, arch_.top_k, arch_.routed_scale,
                         arch_.router_bias_in_score_space ? 1 : 0) ||
        !emit_lin1(db.ffn_down_shexp, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.upd1_off), 0) ||
        !emit_metal_moe_exps(burst, db, 1, arch_.top_k, H_exp, L, err) ||
        !burst.push_args(*mk_.moe_reduce_rmsnorm, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.moe_lat_part_off), db.ffn_routed_norm, sc_va(sc_.lat_out_off),
                         sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), 1, arch_.top_k, L, arch_.norm_eps) ||
        !emit_lin1(db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.upd2_off), 0) ||
        !burst.push_args(*mk_.add_f32, static_cast<uint32_t>((D + 255) / 256), 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.upd1_off), sc_va(sc_.upd2_off), sc_va(sc_.upd1_off), D) ||
        !burst.push_args(*mk_.rms_norm, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.mtp_res_off), sc_va(sc_.upd1_off), sc_va(sc_.mtp_res_off), db.nextn_shared_head_norm,
                         sc_va(sc_.mtp_last_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                         1, D, arch_.norm_eps)) {
      return false;
    }

    if (compute_logits) {
      if (!emit_lin1(dev_output_w_, sc_va(sc_.mtp_last_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                     m_logits_buf_.gpu_addr, 0) ||
          !burst.push_args(*mk_.argmax_f32, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                           m_logits_buf_.gpu_addr, sc_va(sc_.argmax_off), 1, arch_.vocab_size)) {
        return false;
      }
    }

    if (!burst.submit_and_wait(err)) return false;
    std::atomic_thread_fence(std::memory_order_acquire);
    std::memcpy(sl.mtp_last_h.data(), m_scratch_buf_.host_bytes() + sc_.mtp_last_h_off,
                static_cast<size_t>(D) * sizeof(float));
    out_tok = compute_logits
                  ? *reinterpret_cast<const int32_t*>(m_scratch_buf_.host_bytes() + sc_.argmax_off)
                  : 0;
    if (compute_logits && mtp_draft_vocab_active()) {
      const float* full_lg = static_cast<const float*>(m_logits_buf_.host_ptr);
      const size_t vd = mtp_draft_vocab_.size();
      std::vector<float> sub_lg(vd);
      int32_t best_sub = 0;
      for (size_t i = 0; i < vd; ++i) {
        const float v = full_lg[mtp_draft_vocab_[i]];
        sub_lg[i] = v;
        if (v > sub_lg[static_cast<size_t>(best_sub)]) best_sub = static_cast<int32_t>(i);
      }
      out_tok = mtp_draft_vocab_[static_cast<size_t>(best_sub)];
      if (out_logits) *out_logits = std::move(sub_lg);
    } else if (compute_logits && out_logits) {
      out_logits->resize(static_cast<size_t>(arch_.vocab_size));
      std::memcpy(out_logits->data(), m_logits_buf_.host_ptr,
                  static_cast<size_t>(arch_.vocab_size) * sizeof(float));
    }
    return true;
  }

  bool forward_trunk_tree_metal(
      std::span<const int32_t> tree_tokens,
      std::span<const int32_t> parent_idx,
      std::span<const uint32_t> ancestry_mask,
      std::vector<int32_t>& out_argmax,
      std::vector<std::vector<float>>& out_all_logits,
      std::vector<float>* out_all_h,
      std::string& err) {
    const int32_t N = static_cast<int32_t>(tree_tokens.size());
    if (!ensure_gdp_trace_backed_metal(err)) return false;
    std::memcpy(m_scratch_buf_.host_bytes() + sc_.tree_parent_off, parent_idx.data(),
                static_cast<size_t>(N) * sizeof(int32_t));
    std::memcpy(m_scratch_buf_.host_bytes() + sc_.tree_ancestry_off, ancestry_mask.data(),
                static_cast<size_t>(N) * sizeof(uint32_t));
    std::atomic_thread_fence(std::memory_order_release);
    return forward_trunk_chunk_metal_impl(tree_tokens, N, out_argmax, nullptr, out_all_h,
                                          std::span<const int32_t>{}, &out_all_logits, true, err);
  }

  bool commit_tree_path_metal(
      int32_t base_pos,
      std::span<const int32_t> accept_nodes,
      std::span<const float> last_accepted_h,
      std::string& err) {
    auto& sl = mslots_[static_cast<size_t>(active_slot_)];
    const int32_t n_keep = static_cast<int32_t>(accept_nodes.size());
    const int32_t D = arch_.dim;
    if (!restore_gdp_from_trace_metal(sl, accept_nodes.back(), err)) return false;

    bool needs_compact = false;
    for (int32_t i = 0; i < n_keep; ++i) {
      if (accept_nodes[static_cast<size_t>(i)] != i) {
        needs_compact = true;
        break;
      }
    }
    if (needs_compact && n_dsa_layers_ > 0) {
      std::memcpy(m_scratch_buf_.host_bytes() + sc_.tree_parent_off, accept_nodes.data(),
                  static_cast<size_t>(n_keep) * sizeof(int32_t));
      auto* dsa_to_idxk = reinterpret_cast<int32_t*>(m_scratch_buf_.host_bytes() + sc_.slot_pos_arr_off);
      std::fill_n(dsa_to_idxk, n_dsa_layers_, -1);
      for (int32_t b = 0; b < arch_.n_blocks; ++b) {
        const auto& db = dev_blocks_[static_cast<size_t>(b)];
        if (!db.is_gdp && db.dsa_idx >= 0) {
          const int32_t pi = layer_kv_pool_idx(db.dsa_idx);
          const int32_t slot = layer_kv_is_tq4(db.dsa_idx) ? pi : (n_dsa_tq4_layers_ + pi);
          dsa_to_idxk[slot] = (db.has_dsa_indexer && db.dsa_idx_k_idx >= 0) ? db.dsa_idx_k_idx : -1;
        }
      }
      std::atomic_thread_fence(std::memory_order_release);

      catalyst_metal::MetalBurstBuilder burst(metal_dev_);
      if (!burst.begin(err)) return false;
      auto sc_va = [&](size_t off) -> uint64_t { return m_scratch_buf_.gpu_addr + off; };
      if (n_dsa_tq4_layers_ > 0) {
        if (!burst.push_args(*mk_.compact_kv_rows, static_cast<uint32_t>(n_dsa_tq4_layers_), 1u, 1u,
                             128u, 1u, 1u, true, err,
                             sl.chunk_ptrs_buf.gpu_addr, sc_va(sc_.tree_parent_off), sc_va(sc_.slot_pos_arr_off),
                             m_chunk_tq4_layer_bytes_, m_kv_half_tq4_bytes_, m_idx_base_off_, m_idx_half_bytes_,
                             m_kv_chunk_shift_, m_kv_chunk_mask_, n_dsa_tq4_layers_, base_pos, n_keep,
                             static_cast<size_t>(nemochonk_kernels::kNcTq4KvRowBytes), idx_row_bytes())) {
          return false;
        }
      }
      if (n_dsa_f16_layers_ > 0) {
        const bool split_ptrs = (n_dsa_tq4_layers_ > 0);
        const uint64_t f16_ptrs_va = split_ptrs ? sl.chunk_f16_ptrs_buf.gpu_addr : sl.chunk_ptrs_buf.gpu_addr;
        const size_t f16_idx_base = m_idx_base_off_ - (split_ptrs ? m_kv_f16_base_off_ : 0u);
        const uint64_t f16_map_va = sc_va(sc_.slot_pos_arr_off) +
                                    static_cast<size_t>(n_dsa_tq4_layers_) * sizeof(int32_t);
        if (!burst.push_args(*mk_.compact_kv_rows, static_cast<uint32_t>(n_dsa_f16_layers_), 1u, 1u,
                             128u, 1u, 1u, true, err,
                             f16_ptrs_va, sc_va(sc_.tree_parent_off), f16_map_va,
                             m_chunk_f16_layer_bytes_, m_kv_half_f16_bytes_, f16_idx_base, m_idx_half_bytes_,
                             m_kv_chunk_shift_, m_kv_chunk_mask_, n_dsa_f16_layers_, base_pos, n_keep,
                             static_cast<size_t>(arch_.head_dim) * sizeof(uint16_t), idx_row_bytes())) {
          return false;
        }
      }
      if (!burst.submit_and_wait(err)) return false;
      std::atomic_thread_fence(std::memory_order_acquire);
    }

    if (!last_accepted_h.empty()) {
      std::memcpy(sl.trunk_last_h.data(), last_accepted_h.data(), static_cast<size_t>(D) * sizeof(float));
    } else {
      const float* final_h_ptr = reinterpret_cast<const float*>(m_scratch_buf_.host_bytes() + sc_.norm1_f32_off);
      std::memcpy(sl.trunk_last_h.data(),
                  final_h_ptr + static_cast<size_t>(accept_nodes.back()) * D,
                  static_cast<size_t>(D) * sizeof(float));
    }
    sl.cur_pos = base_pos + n_keep;
    sl.mtp_pos = std::max(0, sl.cur_pos - 1);
    sl.mtp_rows = {};
    return true;
  }

  bool forward_solospec_draft_metal(
      std::span<const float> input_embeds,
      std::span<const float> last_h,
      int32_t base_pos,
      int32_t B,
      std::vector<float>& out_block_logits,
      std::vector<float>* out_all_h,
      std::string& err) {
    if (!last_h.empty() && static_cast<int32_t>(last_h.size()) != arch_.dim) {
      err = "forward_solospec_draft last_h size mismatch";
      return false;
    }
    auto& sl = mslots_[static_cast<size_t>(active_slot_)];
    if (base_pos < 0 || base_pos > sl.cur_pos) {
      err = "forward_solospec_draft base_pos out of range";
      return false;
    }
    if (!ensure_slot_gdp_backed_metal(sl, err)) return false;
    if (n_dsa_layers_ > 0 && base_pos > 0 && !ensure_dsa_kv_backed_metal(sl, base_pos, err)) return false;

    const int32_t D = arch_.dim;
    const int32_t S = arch_.num_residuals;
    const std::vector<float> dw =
        (static_cast<int32_t>(solospec_config_.depth_weights.size()) >= B)
            ? std::vector<float>(solospec_config_.depth_weights.begin(),
                                 solospec_config_.depth_weights.begin() + B)
            : solospec::default_block_depth_weights(B);
    std::memcpy(m_scratch_buf_.host_bytes() + sc_.draft_depth_w_off, dw.data(),
                static_cast<size_t>(B) * sizeof(float));

    auto* streams_host = reinterpret_cast<float*>(m_scratch_buf_.host_bytes() + sc_.streams_off);
    for (int32_t b = 0; b < B; ++b) {
      const float* src = input_embeds.data() + static_cast<size_t>(b) * D;
      for (int32_t s = 0; s < S; ++s) {
        std::memcpy(streams_host + (static_cast<size_t>(b) * S + s) * D, src,
                    static_cast<size_t>(D) * sizeof(float));
      }
    }
    if (base_pos > arch_.dsa_topk) {
      const size_t row_bytes = static_cast<size_t>(base_pos) * sizeof(float);
      if (!ensure_idx_scores_backed_metal(static_cast<size_t>(dsa_band_rows(B, base_pos)) * row_bytes, err)) return false;
      auto* seq_lens = reinterpret_cast<int32_t*>(m_scratch_buf_.host_bytes() + sc_.dsa_topk_seq_lens_off);
      for (int32_t m = 0; m < B; ++m) seq_lens[m] = base_pos;
    }
    std::atomic_thread_fence(std::memory_order_release);

    const bool idx_tq4 = idx_k_is_tq4();
    auto sc_va = [&](size_t off) -> uint64_t { return m_scratch_buf_.gpu_addr + off; };
    catalyst_metal::MetalBurstBuilder burst(metal_dev_);
    if (!burst.begin(err)) return false;

    auto emit_quant = [&](uint64_t x_va, uint64_t qs_va, uint64_t qd_va, int32_t m_rows, int32_t K) -> bool {
      return burst.push_args(*mk_.quant_x, static_cast<uint32_t>(m_rows), 1u, 1u, 256u, 1u, 1u, true, err,
                             x_va, qs_va, qd_va, m_rows, K);
    };
    auto emit_lora = [&](const DevLoraSite& site, uint64_t x_va, uint64_t y_va) -> bool {
      if (!site.present || site.rank <= 0) return true;
      return burst.push_args(*mk_.lora_add, static_cast<uint32_t>((site.out_dim + 255) / 256),
                             static_cast<uint32_t>(B), 1u, 256u, 1u, 1u, true, err,
                             x_va, site.a_va, site.b_va, y_va,
                             B, site.out_dim, site.in_dim, site.rank, site.scale);
    };

    const auto& layer_ids = solospec_config_.draft_layer_ids;
    for (size_t li = 0; li < layer_ids.size(); ++li) {
      const int32_t b = layer_ids[li];
      const auto& db = dev_blocks_[static_cast<size_t>(b)];
      const DevLoraLayer* ll =
          (b >= 0 && static_cast<size_t>(b) < m_lora_layers_.size())
              ? &m_lora_layers_[static_cast<size_t>(b)]
              : nullptr;
      const bool dual_shortcut = db.has_moe && db.has_shortcut_moe && (db.hc_moe_read != 0);

      if (!burst.push_args(*mk_.wide_read_rms, static_cast<uint32_t>(B), 1u, 1u, 256u, 1u, 1u, true, err,
                           sc_va(sc_.streams_off), db.hc_attn_read, db.attn_norm,
                           sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                           dual_shortcut ? db.hc_moe_read : 0ull,
                           dual_shortcut ? db.ffn_pre_exp_norm : 0ull,
                           dual_shortcut ? sc_va(sc_.norm2_f32_off) : 0ull,
                           dual_shortcut ? sc_va(sc_.x2_qs_off) : 0ull,
                           dual_shortcut ? sc_va(sc_.x2_qd_off) : 0ull,
                           B, D, S, arch_.norm_eps)) {
        return false;
      }

      if (db.is_gdp) {
        if (!emit_metal_linear(burst, db.attn_q, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.q_off), B, 0, err) ||
            !emit_metal_linear(burst, db.attn_k, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.k_off), B, 0, err) ||
            !emit_metal_linear(burst, db.attn_v, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.v_off), B, 0, err) ||
            !emit_metal_linear(burst, db.ssm_alpha, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.decay_off), B, 0, err) ||
            !emit_metal_linear(burst, db.ssm_beta, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.beta_off), B, 0, err) ||
            !emit_metal_linear(burst, db.attn_gate, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.gate_off), B, 0, err)) {
          return false;
        }
        if (ll) {
          if (!emit_lora(ll->projs[static_cast<size_t>(solospec::LoraTargetProj::Q)], sc_va(sc_.norm1_f32_off), sc_va(sc_.q_off)) ||
              !emit_lora(ll->projs[static_cast<size_t>(solospec::LoraTargetProj::K)], sc_va(sc_.norm1_f32_off), sc_va(sc_.k_off)) ||
              !emit_lora(ll->projs[static_cast<size_t>(solospec::LoraTargetProj::V)], sc_va(sc_.norm1_f32_off), sc_va(sc_.v_off)) ||
              !emit_lora(ll->projs[static_cast<size_t>(solospec::LoraTargetProj::Gate)], sc_va(sc_.norm1_f32_off), sc_va(sc_.gate_off))) {
            return false;
          }
        }
        const uint64_t ssm_va = sl.gdp_ssm_buf.gpu_addr + static_cast<size_t>(db.gdp_idx) * gdp_ssm_layer_bytes_;
        const uint64_t conv_va = sl.gdp_conv_buf.gpu_addr + static_cast<size_t>(db.gdp_idx) * gdp_conv_layer_bytes_;
        if (!burst.push_args(*mk_.gdp_draft_block, static_cast<uint32_t>(arch_.gdp_n_v_heads), 1u, 1u, 256u, 1u, 1u, true, err,
                             sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                             sc_va(sc_.decay_off), sc_va(sc_.beta_off), sc_va(sc_.gate_off),
                             db.ssm_conv1d, db.ssm_a, db.ssm_dt_bias, db.ssm_norm,
                             conv_va, ssm_va, 0ull,
                             sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                             0ull, 0ull,
                             B, arch_.gdp_n_v_heads, arch_.gdp_num_householder,
                             arch_.gdp_has_decay_min ? 1 : 0, arch_.gdp_decay_min, arch_.norm_eps) ||
            !emit_metal_linear(burst, db.attn_out, sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               sc_va(sc_.upd1_off), B, 0, err)) {
          return false;
        }
        if (ll && !emit_lora(ll->projs[static_cast<size_t>(solospec::LoraTargetProj::O)],
                             sc_va(sc_.attn_out_off), sc_va(sc_.upd1_off))) {
          return false;
        }
      } else {
        if (!emit_metal_linear(burst, db.attn_q, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.q_off), B, 0, err) ||
            !emit_metal_linear(burst, db.attn_k, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.k_off), B, 0, err) ||
            !emit_metal_linear(burst, db.attn_v, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.v_off), B, 0, err)) {
          return false;
        }
        if (ll) {
          if (!emit_lora(ll->projs[static_cast<size_t>(solospec::LoraTargetProj::Q)], sc_va(sc_.norm1_f32_off), sc_va(sc_.q_off)) ||
              !emit_lora(ll->projs[static_cast<size_t>(solospec::LoraTargetProj::K)], sc_va(sc_.norm1_f32_off), sc_va(sc_.k_off)) ||
              !emit_lora(ll->projs[static_cast<size_t>(solospec::LoraTargetProj::V)], sc_va(sc_.norm1_f32_off), sc_va(sc_.v_off))) {
            return false;
          }
        }
        uint64_t topk_va = 0ull;
        if (db.has_dsa_indexer && db.dsa_idx_k_idx >= 0 && base_pos > arch_.dsa_topk) {
          if (!burst.push_args(*mk_.layernorm, static_cast<uint32_t>(B), 1u, 1u, 256u, 1u, 1u, true, err,
                               sc_va(sc_.norm1_f32_off), db.idx_q_norm_w, db.idx_q_norm_b, sc_va(sc_.idx_qnorm_off),
                               0ull, -1, size_t{0}, size_t{0}, 0, 0, 0, B, D, arch_.dsa_norm_eps) ||
              !emit_quant(sc_va(sc_.idx_qnorm_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), B, D) ||
              !emit_metal_linear(burst, db.idx_q_b, sc_va(sc_.idx_qnorm_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                                 sc_va(sc_.idx_q_off), B, 0, err) ||
              !emit_quant(sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), B, D) ||
              !emit_metal_linear(burst, db.idx_proj, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                                 sc_va(sc_.idx_w_off), B, 0, err)) {
            return false;
          }
          if (idx_tq4) {
            if (!burst.push_args(*mk_.q_idx_fwht128, static_cast<uint32_t>(B), 1u, 1u, 128u, 1u, 1u, true, err,
                                 sc_va(sc_.idx_q_off), sc_va(sc_.idx_q_rot_off), B, arch_.dsa_n_heads)) {
              return false;
            }
          }
          if (!emit_metal_dsa_places(burst, sl, db, B, base_pos, /*growing=*/false, 0ull, base_pos, err)) return false;
          topk_va = sc_va(sc_.idx_topk_off);
        }

        uint64_t layer_c_ptrs_va = 0ull;
        int32_t pool_idx = 0;
        size_t layer_stride = 0, kv_half_bytes = 0;
        bool tq4 = false;
        metal_layer_kv_layout(sl, db.dsa_idx, /*is_multi=*/false, layer_c_ptrs_va, pool_idx,
                              layer_stride, kv_half_bytes, tq4);
        uint64_t q_bidir_va = sc_va(sc_.q_off);
        if (tq4) {
          if (!burst.push_args(*mk_.q_fwht256, static_cast<uint32_t>(arch_.n_heads), static_cast<uint32_t>(B), 1u,
                               64u, 1u, 1u, true, err,
                               sc_va(sc_.q_off), sc_va(sc_.q_rot_off), B, arch_.n_heads, 0)) {
            return false;
          }
          q_bidir_va = sc_va(sc_.q_rot_off);
        }
        const auto* bidir_ki = tq4 ? mk_.mqa_draft_bidir_tq4 : mk_.mqa_draft_bidir;
        const uint32_t bidir_bx = tq4 ? 64u : 256u;
        const int32_t qdim = arch_.n_heads * arch_.head_dim;
        if (!burst.push_args(*bidir_ki, static_cast<uint32_t>(arch_.n_heads), static_cast<uint32_t>(B), 1u,
                             bidir_bx, 1u, 1u, true, err,
                             q_bidir_va, layer_c_ptrs_va, sc_va(sc_.k_off), sc_va(sc_.v_off),
                             topk_va, sc_va(sc_.attn_out_off),
                             pool_idx, layer_stride, kv_half_bytes,
                             m_kv_chunk_shift_, m_kv_chunk_mask_,
                             B, arch_.n_heads, base_pos, arch_.dsa_topk) ||
            !emit_quant(sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), B, qdim) ||
            !emit_metal_linear(burst, db.attn_out, sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               sc_va(sc_.upd1_off), B, 0, err)) {
          return false;
        }
        if (ll && !emit_lora(ll->projs[static_cast<size_t>(solospec::LoraTargetProj::O)],
                             sc_va(sc_.attn_out_off), sc_va(sc_.upd1_off))) {
          return false;
        }
      }

      if (db.has_dense_ffn || db.has_moe) {
        if (!burst.push_args(*mk_.wide_write_read_rms, static_cast<uint32_t>(B), 1u, 1u, 256u, 1u, 1u, true, err,
                             sc_va(sc_.streams_off), sc_va(sc_.upd1_off), 0ull,
                             db.hc_attn_write, db.hc_attn_mix, db.hc_ffn_read, db.ffn_norm,
                             sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                             0ull, 0ull, 0ull, 0ull, 0ull,
                             B, D, S, arch_.norm_eps)) {
          return false;
        }
        uint64_t ffn_upd2_va = 0ull;
        if (db.has_dense_ffn) {
          const int32_t H_ffn = db.ffn_up.rows;
          if (!emit_metal_linear(burst, db.ffn_up, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                                 sc_va(sc_.ffn_h_off), B, 0, err) ||
              !burst.push_args(*mk_.clamped_relu2, static_cast<uint32_t>(B), 1u, 1u, 256u, 1u, 1u, true, err,
                               sc_va(sc_.ffn_h_off), sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               B, H_ffn, arch_.clamp_scale) ||
              !emit_metal_linear(burst, db.ffn_down, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                                 sc_va(sc_.upd1_off), B, 0, err)) {
            return false;
          }
        } else {
          const int32_t H_sh = db.ffn_up_shexp.rows;
          const uint64_t r_f32 = dual_shortcut ? sc_va(sc_.norm2_f32_off) : sc_va(sc_.norm1_f32_off);
          const uint64_t r_qs = dual_shortcut ? sc_va(sc_.x2_qs_off) : sc_va(sc_.x_qs_off);
          const uint64_t r_qd = dual_shortcut ? sc_va(sc_.x2_qd_off) : sc_va(sc_.x_qd_off);
          const int32_t L = arch_.moe_latent_dim;
          const int32_t H_exp = arch_.expert_hidden_dim;
          const int32_t eff_topk =
              (solospec_config_.draft_shared_experts > 0)
                  ? std::min<int32_t>(solospec_config_.draft_shared_experts, std::min<int32_t>(arch_.n_experts, 64))
                  : arch_.top_k;
          if (!emit_metal_linear(burst, db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                                 sc_va(sc_.ffn_h_off), B, 0, err) ||
              !emit_metal_linear(burst, db.ffn_gate_inp, r_f32, r_qs, r_qd, sc_va(sc_.router_logits_off), B, 0, err) ||
              !emit_metal_linear(burst, db.ffn_latent_down, r_f32, r_qs, r_qd, sc_va(sc_.lat_in_off), B, 0, err) ||
              !burst.push_args(*mk_.clamped_relu2, static_cast<uint32_t>(B), 1u, 1u, 256u, 1u, 1u, true, err,
                               sc_va(sc_.ffn_h_off), sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               B, H_sh, arch_.clamp_scale)) {
            return false;
          }
          if (solospec_config_.draft_shared_experts > 0) {
            if (!burst.push_args(*mk_.router_block_shared, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                                 sc_va(sc_.router_logits_off), db.ffn_exp_probs_b, sc_va(sc_.draft_depth_w_off),
                                 sc_va(sc_.topk_ids_off), sc_va(sc_.topk_w_off),
                                 B, arch_.n_experts, eff_topk, solospec_config_.draft_shared_eta, arch_.routed_scale)) {
              return false;
            }
          } else {
            if (!burst.push_args(*mk_.router_topk, static_cast<uint32_t>(B), 1u, 1u, 256u, 1u, 1u, true, err,
                                 sc_va(sc_.router_logits_off), db.ffn_exp_probs_b,
                                 sc_va(sc_.topk_ids_off), sc_va(sc_.topk_w_off),
                                 B, arch_.n_experts, eff_topk, arch_.routed_scale,
                                 arch_.router_bias_in_score_space ? 1 : 0)) {
              return false;
            }
          }
          if (!emit_metal_linear(burst, db.ffn_down_shexp, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                                 sc_va(sc_.upd1_off), B, 0, err)) {
            return false;
          }
          if (!emit_metal_moe_exps(burst, db, B, eff_topk, H_exp, L, err)) {
            return false;
          }
          if (!burst.push_args(*mk_.moe_reduce_rmsnorm, static_cast<uint32_t>(B), 1u, 1u, 256u, 1u, 1u, true, err,
                               sc_va(sc_.moe_lat_part_off), db.ffn_routed_norm, sc_va(sc_.lat_out_off),
                               sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), B, eff_topk, L, arch_.norm_eps) ||
              !emit_metal_linear(burst, db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                                 sc_va(sc_.upd2_off), B, 0, err)) {
            return false;
          }
          ffn_upd2_va = sc_va(sc_.upd2_off);
        }
        if (!burst.push_args(*mk_.wide_write, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(B), 1u,
                             256u, 1u, 1u, true, err,
                             sc_va(sc_.streams_off), sc_va(sc_.upd1_off), ffn_upd2_va,
                             db.hc_ffn_write, db.hc_ffn_mix, B, D, S)) {
          return false;
        }
      } else {
        if (!burst.push_args(*mk_.wide_write, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(B), 1u,
                             256u, 1u, 1u, true, err,
                             sc_va(sc_.streams_off), sc_va(sc_.upd1_off), 0ull,
                             db.hc_attn_write, db.hc_attn_mix, B, D, S)) {
          return false;
        }
      }
    }

    if (!burst.push_args(*mk_.wide_read_rms, static_cast<uint32_t>(B), 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.streams_off), dev_hc_head_read_, dev_output_norm_,
                         sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                         0ull, 0ull, 0ull, 0ull, 0ull,
                         B, D, S, arch_.norm_eps) ||
        !emit_metal_linear(burst, dev_output_w_, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                           m_logits_buf_.gpu_addr, B, 0, err) ||
        !burst.submit_and_wait(err)) {
      return false;
    }
    std::atomic_thread_fence(std::memory_order_acquire);

    out_block_logits.resize(static_cast<size_t>(B) * static_cast<size_t>(arch_.vocab_size));
    std::memcpy(out_block_logits.data(), m_logits_buf_.host_ptr,
                static_cast<size_t>(B) * static_cast<size_t>(arch_.vocab_size) * sizeof(float));
    if (out_all_h) {
      const float* hptr = reinterpret_cast<const float*>(m_scratch_buf_.host_bytes() + sc_.norm1_f32_off);
      out_all_h->assign(hptr, hptr + static_cast<size_t>(B) * D);
    }
    return true;
  }

  static constexpr size_t kMetalMaxFlashSplits = 16u;

  struct ScratchOffsets {
    size_t tok_off = 0, streams_off = 0;
    size_t norm1_f32_off = 0, x_qs_off = 0, x_qd_off = 0;
    size_t norm2_f32_off = 0, x2_qs_off = 0, x2_qd_off = 0;
    size_t q_off = 0, q_rot_off = 0, k_off = 0, v_off = 0, decay_off = 0, beta_off = 0, gate_off = 0;
    size_t attn_out_off = 0, upd1_off = 0, upd2_off = 0;
    size_t flash_part_m_off = 0, flash_part_l_off = 0, flash_part_o_off = 0;
    size_t ffn_h_off = 0, router_logits_off = 0, topk_ids_off = 0, topk_w_off = 0;
    size_t lat_in_off = 0, moe_act_off = 0, moe_lat_part_off = 0, lat_out_off = 0;
    size_t fitq2_rot_off = 0, fitq2_sum_off = 0;
    size_t fitq2_dense_rot_off = 0, fitq2_dense_sum_off = 0, fitq2_dense_out_off = 0, wide_squares_off = 0;
    size_t fitq2_pack_off = 0, fitq2_dense_pack_off = 0, idx_q_pack_off = 0, help_sum_off = 0;
    size_t mtp_feed_h_off = 0, mtp_feed_cat_off = 0;
    size_t moe_goff_off = 0, moe_gactive_off = 0, moe_gm_off = 0, moe_gslot_off = 0, moe_gw_off = 0;
    size_t idx_qnorm_off = 0, idx_q_off = 0, idx_q_rot_off = 0, idx_k_off = 0, idx_w_off = 0;
    size_t idx_topk_off = 0;
    size_t dsa_topk_seq_lens_off = 0, dsa_topk_state_off = 0, dsa_topk_hist_off = 0, dsa_topk_counts_off = 0;
    size_t slot_conv_ptrs_off = 0, slot_ssm_ptrs_off = 0, slot_k_ptrs_off = 0, slot_v_ptrs_off = 0;
    size_t slot_pos_arr_off = 0, slot_topk_row_arr_off = 0;
    size_t slot_sparse_ids_off = 0, slot_sparse_seq_lens_off = 0;
    size_t tree_parent_off = 0, tree_ancestry_off = 0, draft_depth_w_off = 0, lora_tmp_off = 0;
    size_t trunk_last_h_off = 0, mtp_last_h_off = 0, mtp_saved_h_off = 0, mtp_cat_off = 0, mtp_res_off = 0;
    size_t argmax_off = 0, mtp_chain_toks_off = 0;
    size_t mtp_conf_stop_off = 0, mtp_stop_flag_off = 0, mtp_valid_count_off = 0;
    size_t minp_deltas_off = 0, minp_cnt_off = 0, minp_ovf_off = 0, minp_max_off = 0;
    size_t minp_ids_off = 0, minp_logits_off = 0;
  };

  size_t moe_act_bytes_ = 0;
  size_t fitq2_input_stride_ = 0, fitq2_sum_stride_ = 0;
  // Keeps the Neural Engine's halves in range. Behind the activation an input can be 256, and a rotation
  // gathers up to eleven of them into one; the codes and their products stay above the smallest half.
  static constexpr float kReadingHelperScale = 1.0f / 4096.0f;
  static constexpr int32_t kReadingHelperThreads = 8;
  static constexpr int32_t kReadingBlocks = 4;  // kNcmPlaneBlocks
  int32_t m_help_blocks_ = 1;
  size_t mtp_feed_rows_cap_ = 0;  // look-back rows written in one burst
  std::deque<Handout> m_help_;  // empty: the GPU reads alone
  bool m_help_on_ = false, m_help_fail_ = false;
  // What one walk hands over and takes back. Two pieces of a prompt can be under way, each with its own,
  // and with a scratch memory of its own.
  struct WalkMemory {
    std::map<std::pair<int32_t, bool>, Handout::Shared> planes;  // by height, inputs and results
    catalyst_metal::MetalUmaAlloc any_x{}, cpu_z{};
  };
  WalkMemory m_walk_, m_other_walk_;
  catalyst_metal::MetalUmaAlloc m_other_scratch_{};
  bool m_walks_changed_ = false;
  bool experts_beside_attention_anywhere_ = false;
  catalyst_metal::MetalSharedEvent m_help_ready_;
  MetalHelper m_help_ne_, m_help_cpu_;
  uint64_t m_help_count_ = 0;
  int32_t m_help_pieces_ = 0;
  bool fitq2_trunk_ = false;  // every trunk block's projections are two-sided FITQ2: no Q8 inputs are read
  int32_t m_flash_split_rows_cap_ = 16;
  catalyst_metal::MetalDevice metal_dev_{};
  catalyst_metal::MetalModule metal_mod_{};
  MetalKernelTable mk_{};
  std::vector<catalyst_metal::MetalUmaAlloc> m_weight_slabs_;
  uint64_t dev_token_embd_ = 0, dev_hc_head_read_ = 0, dev_output_norm_ = 0;
  const uint8_t* m_host_token_embd_ = nullptr;
  int32_t embed_fmt_ = 0;
  DevMatrix dev_output_w_{};
  std::vector<DevBlock> dev_blocks_;
  std::deque<MetalSlotState> mslots_;
  catalyst_metal::MetalUmaAlloc m_gdp_ssm_trace_buf_{}, m_gdp_conv_trace_buf_{};
  catalyst_metal::MetalUmaAlloc m_solospec_lora_slab_{};
  std::vector<DevLoraLayer> m_lora_layers_;
  catalyst_metal::MetalUmaAlloc m_idx_scores_buf_{};
  bool metal_elastic_kv_active_ = false;
  size_t m_kv_chunk_tokens_ = 4096u;
  int32_t m_kv_chunk_shift_ = 12;
  int32_t m_kv_chunk_mask_ = 4095;
  size_t m_kv_max_chunks_ = 0;
  size_t m_kv_half_tq4_bytes_ = 0, m_kv_half_f16_bytes_ = 0, m_idx_half_bytes_ = 0;
  size_t m_chunk_tq4_layer_bytes_ = 0, m_chunk_f16_layer_bytes_ = 0;
  size_t m_kv_f16_base_off_ = 0, m_idx_base_off_ = 0, m_chunk_total_bytes_ = 0;
  catalyst_metal::MetalUmaAlloc m_scratch_buf_{}, m_logits_buf_{};
  catalyst_metal::MetalUmaAlloc m_vis_weights_slab_{}, m_vis_scratch_slab_{};
  catalyst_metal::MetalUmaAlloc m_vis_scatter_buf_{}, m_vis_scatter_rows_buf_{};
  pixtral_vision::PixtralWeightsLayout m_vis_weights_{};
  pixtral_vision::PixtralScratchLayout m_vis_scratch_layout_{};
  bool m_vis_loaded_ = false;
  int32_t m_vis_max_image_tokens_ = 1024;
  ScratchOffsets sc_{};
  size_t gdp_ssm_layer_bytes_ = 0, gdp_conv_layer_bytes_ = 0;

#else
  // -------------------------------------------------------------------------
  // Clean-room C++20 host reference implementation (for macOS/Linux unit tests)
  // -------------------------------------------------------------------------
  struct HostSlotState {
    int32_t cur_pos = 0;
    int32_t mtp_pos = 0;
    MtpLookback mtp_rows{};
    int32_t mtp_feed_from = 0;  // Places before this one get no look-back row
    std::vector<std::vector<float>> gdp_ssm, gdp_conv;
    std::vector<std::vector<float>> gdp_ssm_snap, gdp_conv_snap;
    std::vector<std::vector<std::vector<float>>> gdp_ssm_trace, gdp_conv_trace;
    std::vector<std::vector<float>> dsa_k, dsa_v, dsa_idx_k;
    std::vector<float> trunk_last_h, mtp_last_h, tree_h_trace;
    bool ckpt_valid = false;
    int32_t ckpt_pos = 0;
    MtpLookback ckpt_mtp_rows{};
    std::vector<std::vector<float>> ckpt_ssm, ckpt_conv;
    std::vector<float> ckpt_trunk_h;
  };

  void alloc_runtime_state_host() {
    const size_t ssm_elems = static_cast<size_t>(arch_.gdp_n_v_heads) *
                             arch_.gdp_v_head_dim * arch_.gdp_qk_head_dim;
    const size_t conv_dim = static_cast<size_t>(arch_.gdp_n_qk_heads) * arch_.gdp_qk_head_dim *
                                (1u + static_cast<size_t>(arch_.gdp_num_householder)) +
                            static_cast<size_t>(arch_.gdp_n_v_heads) * arch_.gdp_v_head_dim *
                                static_cast<size_t>(arch_.gdp_num_householder);
    host_slots_.resize(static_cast<size_t>(max_slots()));
    for (auto& sl : host_slots_) {
      sl.cur_pos = 0;
      sl.mtp_pos = 0;
      sl.mtp_rows = {};
      sl.gdp_ssm.assign(static_cast<size_t>(n_gdp_layers_), std::vector<float>(ssm_elems, 0.0f));
      sl.gdp_conv.assign(static_cast<size_t>(n_gdp_layers_),
                         std::vector<float>(static_cast<size_t>(arch_.gdp_conv_k - 1) * conv_dim, 0.0f));
      sl.gdp_ssm_trace.assign(
          static_cast<size_t>(n_gdp_layers_),
          std::vector<std::vector<float>>(static_cast<size_t>(solospec::kMaxTreeNodes),
                                          std::vector<float>(ssm_elems, 0.0f)));
      sl.gdp_conv_trace.assign(
          static_cast<size_t>(n_gdp_layers_),
          std::vector<std::vector<float>>(
              static_cast<size_t>(solospec::kMaxTreeNodes),
              std::vector<float>(static_cast<size_t>(arch_.gdp_conv_k - 1) * conv_dim, 0.0f)));
      sl.dsa_k.assign(static_cast<size_t>(n_dsa_layers_),
                      std::vector<float>(static_cast<size_t>(opts_.max_ctx) * arch_.head_dim, 0.0f));
      sl.dsa_v.assign(static_cast<size_t>(n_dsa_layers_),
                      std::vector<float>(static_cast<size_t>(opts_.max_ctx) * arch_.head_dim, 0.0f));
      sl.dsa_idx_k.assign(static_cast<size_t>(n_dsa_layers_),
                          std::vector<float>(static_cast<size_t>(opts_.max_ctx) * arch_.dsa_head_dim, 0.0f));
      sl.trunk_last_h.assign(static_cast<size_t>(arch_.dim), 0.0f);
      sl.mtp_last_h.assign(static_cast<size_t>(arch_.dim), 0.0f);
    }
  }

  void snapshot_gdp_state() {
    auto& sl = host_slots_[static_cast<size_t>(active_slot_)];
    sl.gdp_ssm_snap = sl.gdp_ssm;
    sl.gdp_conv_snap = sl.gdp_conv;
  }
  void restore_gdp_state() {
    auto& sl = host_slots_[static_cast<size_t>(active_slot_)];
    sl.gdp_ssm = sl.gdp_ssm_snap;
    sl.gdp_conv = sl.gdp_conv_snap;
  }

  // Normalized Sylvester H_128 over each consecutive block of 128.
  static void host_had128_blocks(float* v, uint32_t n) {
    for (uint32_t sb = 0; sb < n; sb += 128u) {
      for (uint32_t stride = 1u; stride < 128u; stride <<= 1u) {
        for (uint32_t i = 0; i < 128u; i += stride * 2u) {
          for (uint32_t j = 0; j < stride; ++j) {
            const float a = v[sb + i + j];
            const float b = v[sb + i + j + stride];
            v[sb + i + j] = a + b;
            v[sb + i + j + stride] = a - b;
          }
        }
      }
      for (uint32_t i = 0; i < 128u; ++i) v[sb + i] *= 0.08838834764831845f;
    }
  }

  // Shared pure-CPU FP32 reference for single-matrix FTQ2 (composed by host_matvec and host_mxfp4_matvec_exp!).
  static void host_fitq2_matvec_raw(
      const uint8_t* ftq, size_t byte_len, const float* x, float* y, int32_t M,
      uint32_t live_k = UINT32_MAX, uint32_t live_n = UINT32_MAX, uint32_t max_out = 0u) {
    muse_fitq2::Fitq2TensorHeader hdr{};
    muse_fitq2::Fitq2BlobLayout lay{};
    if (!muse_fitq2::parse_fitq2_header_any(ftq, byte_len, hdr, lay)) {
      throw std::runtime_error("host_fitq2_matvec_raw: invalid FTQ2 blob");
    }
    const uint32_t rows = hdr.rows, cols = hdr.cols;
    const uint32_t tr = rows >> 4u, tc = cols >> 4u, tw = hdr.tile_words;
    const uint32_t* tiles = reinterpret_cast<const uint32_t*>(ftq + lay.tiles_off);
    const float* s_eff = reinterpret_cast<const float*>(ftq + lay.scales_off);
    const uint8_t* suh = ftq + lay.suh_off;
    const bool has_suh = (hdr.flags & muse_fitq2::kFitq2FlagHasSuhHad128) != 0u;
    const uint32_t out_n = (max_out > rows) ? max_out : rows;
    std::vector<float> x_rot(cols, 0.0f);
    float tile_f32[256];
    for (int32_t m = 0; m < M; ++m) {
      const float* xm = x + static_cast<size_t>(m) * cols;
      float* ym = y + static_cast<size_t>(m) * out_n;
      for (uint32_t c = 0; c < cols; ++c) {
        float xv = (c >= live_k) ? 0.0f : xm[c];
        if (has_suh && ((suh[c >> 3u] >> (c & 7u)) & 1u)) xv = -xv;
        x_rot[c] = xv;
      }
      if (has_suh) host_had128_blocks(x_rot.data(), cols);
      for (uint32_t r = 0; r < out_n; ++r) ym[r] = 0.0f;
      for (uint32_t rt = 0; rt < tr; ++rt) {
        for (uint32_t ct = 0; ct < tc; ++ct) {
          muse_fitq2::decode_tile_f32_host(
              hdr, tiles + (static_cast<size_t>(rt) * tc + ct) * tw, s_eff + rt * 16u, tile_f32);
          for (uint32_t lr = 0; lr < 16u; ++lr) {
            float acc = 0.0f;
            for (uint32_t lc = 0; lc < 16u; ++lc) {
              acc += tile_f32[lr * 16u + lc] * x_rot[ct * 16u + lc];
            }
            ym[rt * 16u + lr] += acc;
          }
        }
      }
      if (lay.svh_bytes != 0u) {
        const uint8_t* svh = ftq + lay.svh_off;
        host_had128_blocks(ym, rows);
        for (uint32_t r = 0; r < rows; ++r) {
          if ((svh[r >> 3u] >> (r & 7u)) & 1u) ym[r] = -ym[r];
        }
      }
      if (hdr.out_remap != 0u) {
        const std::vector<float> stored(ym, ym + rows);
        for (uint32_t r = 0; r < rows; ++r) ym[muse_fitq2::fitq2_remap_row(r, rows, hdr.out_remap)] = stored[r];
      }
      if (live_n < out_n) {
        for (uint32_t r = live_n; r < out_n; ++r) ym[r] = 0.0f;
      }
    }
  }

  static void host_matvec(const GgufTensorView& tv, const float* x, float* y, int32_t M) {
    if (is_ftq2_tensor(tv)) {
      host_fitq2_matvec_raw(tv.data, tv.n_bytes, x, y, M);
      return;
    }
    const int32_t K = static_cast<int32_t>(tv.ne[0]);
    const int32_t N = static_cast<int32_t>(tv.ne[1]);
    for (int32_t m = 0; m < M; ++m) {
      const float* xm = x + static_cast<size_t>(m) * K;
      float* ym = y + static_cast<size_t>(m) * N;
      if (tv.format == VellumQuantFormat::Q8_0) {
        const int32_t nblk = K / 32;
        for (int32_t n = 0; n < N; ++n) {
          float acc = 0.0f;
          const uint8_t* row = tv.data + static_cast<size_t>(n) * nblk * 34u;
          for (int32_t b = 0; b < nblk; ++b) {
            uint16_t db;
            std::memcpy(&db, row + b * 34u, 2);
            const float d = f16_to_f32_host(db);
            float bs = 0.0f;
            for (int32_t j = 0; j < 32; ++j) {
              bs += static_cast<float>(static_cast<int8_t>(row[b * 34u + 2u + j])) * xm[b * 32 + j];
            }
            acc += d * bs;
          }
          ym[n] = acc;
        }
      } else if (tv.format == VellumQuantFormat::Q4_0) {
        const int32_t nblk = K / 32;
        for (int32_t n = 0; n < N; ++n) {
          float acc = 0.0f;
          const uint8_t* row = tv.data + static_cast<size_t>(n) * nblk * 18u;
          for (int32_t b = 0; b < nblk; ++b) {
            uint16_t db;
            std::memcpy(&db, row + b * 18u, 2);
            const float d = f16_to_f32_host(db);
            float bs = 0.0f;
            const uint8_t* qs = row + b * 18u + 2u;
            for (int32_t j = 0; j < 16; ++j) {
              const int32_t q0 = static_cast<int32_t>(qs[j] & 0x0fu) - 8;
              const int32_t q1 = static_cast<int32_t>(qs[j] >> 4u) - 8;
              bs += static_cast<float>(q0) * xm[b * 32 + j] +
                    static_cast<float>(q1) * xm[b * 32 + j + 16];
            }
            acc += d * bs;
          }
          ym[n] = acc;
        }
      } else if (tv.format == VellumQuantFormat::BF16) {
        const auto* w = reinterpret_cast<const uint16_t*>(tv.data);
        for (int32_t n = 0; n < N; ++n) {
          float acc = 0.0f;
          const uint16_t* row = w + static_cast<size_t>(n) * K;
          for (int32_t c = 0; c < K; ++c) acc += bf16_to_f32_host(row[c]) * xm[c];
          ym[n] = acc;
        }
      } else if (tv.format == VellumQuantFormat::F16) {
        const auto* w = reinterpret_cast<const uint16_t*>(tv.data);
        for (int32_t n = 0; n < N; ++n) {
          float acc = 0.0f;
          const uint16_t* row = w + static_cast<size_t>(n) * K;
          for (int32_t c = 0; c < K; ++c) acc += f16_to_f32_host(row[c]) * xm[c];
          ym[n] = acc;
        }
      } else {
        const auto* w = reinterpret_cast<const float*>(tv.data);
        for (int32_t n = 0; n < N; ++n) {
          float acc = 0.0f;
          const float* row = w + static_cast<size_t>(n) * K;
          for (int32_t c = 0; c < K; ++c) acc += row[c] * xm[c];
          ym[n] = acc;
        }
      }
    }
  }

  static void host_rmsnorm(const float* x, const std::vector<float>& w, float* y, int32_t M, int32_t K, float eps) {
    for (int32_t m = 0; m < M; ++m) {
      const float* xm = x + static_cast<size_t>(m) * K;
      float* ym = y + static_cast<size_t>(m) * K;
      double ss = 0.0;
      for (int32_t c = 0; c < K; ++c) ss += static_cast<double>(xm[c]) * xm[c];
      const float inv = 1.0f / std::sqrt(static_cast<float>(ss / K) + eps);
      for (int32_t c = 0; c < K; ++c) ym[c] = xm[c] * inv * w[static_cast<size_t>(c)];
    }
  }

  static void host_layernorm(
      const float* x, const GgufTensorView& w_tv, const GgufTensorView& b_tv,
      float* y, int32_t M, int32_t K, float eps) {
    auto w = w_tv.data ? tensor_to_f32_vec(w_tv) : std::vector<float>(static_cast<size_t>(K), 1.0f);
    auto b = b_tv.data ? tensor_to_f32_vec(b_tv) : std::vector<float>();
    for (int32_t m = 0; m < M; ++m) {
      const float* xm = x + static_cast<size_t>(m) * K;
      float* ym = y + static_cast<size_t>(m) * K;
      double s1 = 0.0, s2 = 0.0;
      for (int32_t c = 0; c < K; ++c) {
        const double v = static_cast<double>(xm[c]);
        s1 += v;
        s2 += v * v;
      }
      const double invK = 1.0 / static_cast<double>(K);
      const float mean = static_cast<float>(s1 * invK);
      const float var = std::max(0.0f, static_cast<float>(s2 * invK - static_cast<double>(mean) * mean));
      const float inv = 1.0f / std::sqrt(var + eps);
      for (int32_t c = 0; c < K; ++c) {
        float v = (xm[c] - mean) * inv * w[static_cast<size_t>(c)];
        if (!b.empty()) v += b[static_cast<size_t>(c)];
        ym[c] = v;
      }
    }
  }

  void host_select_dsa_topk(
      const NemoChonkBlockWeights& blk,
      const float* norm1,
      const std::vector<float>& idx_k_cache,
      int32_t n_rows,
      int32_t kv_len,
      int32_t pos_start,
      std::span<const uint32_t> ancestry_mask,
      std::vector<int32_t>& out_topk) const {
    const int32_t D = arch_.dim;
    const int32_t nh = arch_.dsa_n_heads;
    const int32_t hd = arch_.dsa_head_dim;
    std::vector<float> qn(static_cast<size_t>(n_rows) * D);
    host_layernorm(norm1, blk.idx_q_norm_w, blk.idx_q_norm_b, qn.data(), n_rows, D, arch_.dsa_norm_eps);
    std::vector<float> idx_q(static_cast<size_t>(n_rows) * nh * hd);
    std::vector<float> idx_w(static_cast<size_t>(n_rows) * nh);
    host_matvec(blk.idx_q_b, qn.data(), idx_q.data(), n_rows);
    host_matvec(blk.idx_proj, norm1, idx_w.data(), n_rows);
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(hd * nh));
    out_topk.assign(static_cast<size_t>(n_rows) * arch_.dsa_topk, -1);
    std::vector<std::pair<float, int32_t>> scored;
    scored.reserve(static_cast<size_t>(kv_len));
    for (int32_t m = 0; m < n_rows; ++m) {
      scored.clear();
      const int32_t max_t = (pos_start >= 0) ? std::min(kv_len, pos_start + m + 1) : kv_len;
      const uint32_t amask =
          (!ancestry_mask.empty() && m < static_cast<int32_t>(ancestry_mask.size()))
              ? ancestry_mask[static_cast<size_t>(m)]
              : 0u;
      for (int32_t t = 0; t < max_t; ++t) {
        if (!ancestry_mask.empty() && pos_start >= 0 && t >= pos_start) {
          const int32_t bit = t - pos_start;
          if (bit >= 32 || ((amask >> bit) & 1u) == 0u) continue;
        }
        const float* kt = idx_k_cache.data() + static_cast<size_t>(t) * hd;
        float tot = 0.0f;
        for (int32_t h = 0; h < nh; ++h) {
          const float* qh = idx_q.data() + (static_cast<size_t>(m) * nh + h) * hd;
          float d = 0.0f;
          for (int32_t i = 0; i < hd; ++i) d += qh[i] * kt[i];
          tot += (idx_w[static_cast<size_t>(m) * nh + h] * w_scale) * std::max(0.0f, d);
        }
        scored.emplace_back(tot, -t);
      }
      const int32_t k_cnt = std::min<int32_t>(arch_.dsa_topk, static_cast<int32_t>(scored.size()));
      std::partial_sort(scored.begin(), scored.begin() + k_cnt, scored.end(),
                        std::greater<std::pair<float, int32_t>>());
      for (int32_t k = 0; k < k_cnt; ++k) {
        out_topk[static_cast<size_t>(m) * arch_.dsa_topk + k] = -scored[static_cast<size_t>(k)].second;
      }
    }
  }

  static float host_clamped_relu2(float x, float cs) {
    const float c = cs * std::tanh(x / cs);
    const float r = std::max(0.0f, c);
    return r * r;
  }

  static inline float host_mxfp4_scale_f32(uint8_t e) noexcept {
    if (e == 0u) return 0.0f;
    // UE8M0 half-scale matching k_mxfp4_half_scale (values in table are 2x true E2M1):
    // true E2M1 value = kLut2x[nib] * 0.5 * 2^(e - 127) = kLut2x[nib] * 2^(e - 128).
    const int32_t exp_unbiased = static_cast<int32_t>(e) - 128;
    return std::ldexp(1.0f, exp_unbiased);
  }

  static inline float host_mxfp4_val2x(uint8_t nib) noexcept {
    static constexpr float kLut2x[16] = {
        0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
        -0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f};
    return kLut2x[nib & 0x0fu];
  }

  static void host_mxfp4_matvec_exp(
      const GgufTensorView& tv, int32_t eid, const float* x, float* y,
      bool is_w1 = false, uint32_t max_out = 0u) {
    if (is_fm2e_tensor(tv)) {
      Fm2eExpertEntry ent{};
      std::memcpy(&ent, tv.data + 16u + static_cast<size_t>(eid) * 32u, 32u);
      host_fitq2_matvec_raw(
          tv.data + ent.byte_offset, ent.byte_len, x, y, 1,
          /*live_k=*/is_w1 ? UINT32_MAX : ent.live_dim,
          /*live_n=*/is_w1 ? ent.live_dim : UINT32_MAX,
          max_out);
      return;
    }
    const int32_t K = static_cast<int32_t>(tv.ne[0]);
    const int32_t N = static_cast<int32_t>(tv.ne[1]);
    const int32_t nblk = K / 32;
    const size_t exp_bytes = static_cast<size_t>(N) * nblk * 17u;
    const uint8_t* ep = tv.data + static_cast<size_t>(eid) * exp_bytes;
    for (int32_t n = 0; n < N; ++n) {
      const uint8_t* rp = ep + static_cast<size_t>(n) * nblk * 17u;
      float acc = 0.0f;
      for (int32_t b = 0; b < nblk; ++b) {
        const uint8_t* bp = rp + b * 17u;
        const float sc = host_mxfp4_scale_f32(bp[0]);
        float bs = 0.0f;
        for (int32_t j = 0; j < 16; ++j) {
          const uint8_t byte = bp[1 + j];
          bs += host_mxfp4_val2x(byte & 0x0fu) * x[b * 32 + j];
          bs += host_mxfp4_val2x((byte >> 4u) & 0x0fu) * x[b * 32 + 16 + j];
        }
        acc += sc * bs;
      }
      y[n] = acc;
    }
  }

  bool forward_trunk_chunk(
      std::span<const int32_t> tokens,
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_last_logits,
      std::vector<float>* out_all_h,
      std::string& err,
      std::vector<std::vector<float>>* out_all_logits = nullptr,
      const VisionScatterView* vis_scatter = nullptr,
      std::span<const int32_t> parent_idx = {},
      std::span<const uint32_t> ancestry_mask = {},
      bool tree_mode = false) {
    (void)err;
    const int32_t M = static_cast<int32_t>(tokens.size());
    const int32_t D = arch_.dim;
    const int32_t S = arch_.num_residuals;
    auto& sl = host_slots_[static_cast<size_t>(active_slot_)];
    const int32_t pos0 = sl.cur_pos;

    // Embed -> 3 streams
    std::vector<float> streams(static_cast<size_t>(M) * S * D, 0.0f);
    for (int32_t m = 0; m < M; ++m) {
      const int32_t tok = tokens[static_cast<size_t>(m)];
      std::vector<float> e(static_cast<size_t>(D), 0.0f);
      if (host_weights_.token_embd.format == VellumQuantFormat::F32) {
        const auto* p = reinterpret_cast<const float*>(host_weights_.token_embd.data) + static_cast<size_t>(tok) * D;
        std::memcpy(e.data(), p, static_cast<size_t>(D) * sizeof(float));
      } else if (host_weights_.token_embd.format == VellumQuantFormat::BF16) {
        const auto* p = reinterpret_cast<const uint16_t*>(host_weights_.token_embd.data) + static_cast<size_t>(tok) * D;
        for (int32_t c = 0; c < D; ++c) e[c] = bf16_to_f32_host(p[c]);
      } else {
        const int32_t nblk = D / 32;
        const uint8_t* rp = host_weights_.token_embd.data + static_cast<size_t>(tok) * nblk * 34u;
        for (int32_t b = 0; b < nblk; ++b) {
          uint16_t db; std::memcpy(&db, rp + b * 34u, 2);
          const float d = f16_to_f32_host(db);
          for (int32_t j = 0; j < 32; ++j) {
            e[b * 32 + j] = d * static_cast<float>(static_cast<int8_t>(rp[b * 34u + 2u + j]));
          }
        }
      }
      for (int32_t s = 0; s < S; ++s) {
        std::memcpy(streams.data() + (static_cast<size_t>(m) * S + s) * D, e.data(),
                    static_cast<size_t>(D) * sizeof(float));
      }
    }
    if (vis_scatter && vis_scatter->n_rows > 0) {
      for (int32_t i = 0; i < vis_scatter->n_rows; ++i) {
        const int32_t dst = vis_scatter->local_rows[i];
        if (dst < 0 || dst >= M) continue;
        const float* sp = vis_scatter->host_embeds + static_cast<size_t>(i) * static_cast<size_t>(D);
        for (int32_t s = 0; s < S; ++s) {
          std::memcpy(streams.data() + (static_cast<size_t>(dst) * S + s) * D, sp,
                      static_cast<size_t>(D) * sizeof(float));
        }
      }
    }

    auto wide_read_rms = [&](const GgufTensorView& r_tv, const GgufTensorView& n_tv, std::vector<float>& out) {
      auto rv = tensor_to_f32_vec(r_tv);
      auto nv = tensor_to_f32_vec(n_tv);
      out.assign(static_cast<size_t>(M) * D, 0.0f);
      std::vector<float> mix(static_cast<size_t>(M) * D, 0.0f);
      for (int32_t m = 0; m < M; ++m) {
        for (int32_t s = 0; s < S; ++s) {
          for (int32_t c = 0; c < D; ++c) {
            mix[static_cast<size_t>(m) * D + c] += rv[s] * streams[(static_cast<size_t>(m) * S + s) * D + c];
          }
        }
      }
      host_rmsnorm(mix.data(), nv, out.data(), M, D, arch_.norm_eps);
    };

    auto wide_write = [&](const std::vector<float>& u, const GgufTensorView& w_tv, const GgufTensorView& m_tv) {
      auto wv = tensor_to_f32_vec(w_tv);
      auto mv = tensor_to_f32_vec(m_tv);
      for (int32_t m = 0; m < M; ++m) {
        for (int32_t s = 0; s < S; ++s) {
          const float ret = mv[static_cast<size_t>(s) * S + s];
          const float ww = wv[s];
          for (int32_t c = 0; c < D; ++c) {
            float& cell = streams[(static_cast<size_t>(m) * S + s) * D + c];
            cell = cell * ret + ww * u[static_cast<size_t>(m) * D + c];
          }
        }
      }
    };

    int32_t gdp_cur = 0, dsa_cur = 0;
    for (int32_t b = 0; b < arch_.n_blocks; ++b) {
      const auto& blk = host_weights_.blocks[static_cast<size_t>(b)];
      std::vector<float> norm1, norm2;
      wide_read_rms(blk.hc_attn_read, blk.attn_norm, norm1);
      if (blk.has_moe && blk.has_shortcut_moe && blk.hc_moe_read.data) {
        wide_read_rms(blk.hc_moe_read, blk.ffn_pre_exp_norm, norm2);
      }

      std::vector<float> attn_upd(static_cast<size_t>(M) * D, 0.0f);
      if (blk.is_gdp) {
        const int32_t gi = gdp_cur++;
        const int32_t nh = arch_.gdp_n_v_heads;
        const int32_t dk = arch_.gdp_qk_head_dim;
        const int32_t dv = arch_.gdp_v_head_dim;
        const int32_t H = arch_.gdp_num_householder;
        std::vector<float> Q(static_cast<size_t>(M) * nh * dk);
        std::vector<float> K(static_cast<size_t>(M) * H * nh * dk);
        std::vector<float> V(static_cast<size_t>(M) * H * nh * dv);
        std::vector<float> dec(static_cast<size_t>(M) * nh);
        std::vector<float> beta(static_cast<size_t>(M) * H * nh);
        std::vector<float> gate(static_cast<size_t>(M) * nh * dv);
        host_matvec(blk.attn_q, norm1.data(), Q.data(), M);
        host_matvec(blk.attn_k, norm1.data(), K.data(), M);
        host_matvec(blk.attn_v, norm1.data(), V.data(), M);
        host_matvec(blk.ssm_alpha, norm1.data(), dec.data(), M);
        host_matvec(blk.ssm_beta, norm1.data(), beta.data(), M);
        host_matvec(blk.attn_gate, norm1.data(), gate.data(), M);

        auto cw = tensor_to_f32_vec(blk.ssm_conv1d);
        auto sa = tensor_to_f32_vec(blk.ssm_a);
        auto dtb = blk.ssm_dt_bias.data ? tensor_to_f32_vec(blk.ssm_dt_bias) : std::vector<float>(nh, 0.0f);
        auto onw = tensor_to_f32_vec(blk.ssm_norm);
        auto& cs_live = sl.gdp_conv[static_cast<size_t>(gi)];
        auto& ssm_live = sl.gdp_ssm[static_cast<size_t>(gi)];
        auto cs_buf = cs_live;
        auto ssm_buf = ssm_live;
        const int32_t qdim = nh * dk, kdim = H * nh * dk, vdim = H * nh * dv;
        const int32_t tot_c = qdim + kdim + vdim;
        std::vector<float> aout(static_cast<size_t>(M) * nh * dv, 0.0f);

        auto conv_step = [&](int32_t ch, float cur) -> float {
          float& h0 = cs_buf[0 * tot_c + ch];
          float& h1 = cs_buf[1 * tot_c + ch];
          float& h2 = cs_buf[2 * tot_c + ch];
          float y = h0 * cw[ch * 4 + 0] + h1 * cw[ch * 4 + 1] + h2 * cw[ch * 4 + 2] + cur * cw[ch * 4 + 3];
          h0 = h1; h1 = h2; h2 = cur;
          return y / (1.0f + std::exp(-y));
        };

        for (int32_t m = 0; m < M; ++m) {
          if (tree_mode && m > 0) {
            const int32_t p = (m < static_cast<int32_t>(parent_idx.size())) ? parent_idx[static_cast<size_t>(m)] : (m - 1);
            if (p != m - 1) {
              if (p < 0) {
                cs_buf = cs_live;
                ssm_buf = ssm_live;
              } else {
                cs_buf = sl.gdp_conv_trace[static_cast<size_t>(gi)][static_cast<size_t>(p)];
                ssm_buf = sl.gdp_ssm_trace[static_cast<size_t>(gi)][static_cast<size_t>(p)];
              }
            }
          }
          for (int32_t i = 0; i < qdim; ++i) Q[m * qdim + i] = conv_step(i, Q[m * qdim + i]);
          for (int32_t i = 0; i < kdim; ++i) K[m * kdim + i] = conv_step(qdim + i, K[m * kdim + i]);
          for (int32_t i = 0; i < vdim; ++i) V[m * vdim + i] = conv_step(qdim + kdim + i, V[m * vdim + i]);

          for (int32_t h = 0; h < nh; ++h) {
            float* sh = ssm_buf.data() + static_cast<size_t>(h) * dv * dk;
            // L2 norm q (* 1/sqrt(dk))
            double sq = 0.0;
            for (int32_t i = 0; i < dk; ++i) sq += Q[m * qdim + h * dk + i] * Q[m * qdim + h * dk + i];
            const float iq = 1.0f / std::sqrt(static_cast<float>(sq) + 1e-6f) / std::sqrt(static_cast<float>(dk));
            std::vector<float> qh(dk);
            for (int32_t i = 0; i < dk; ++i) qh[i] = Q[m * qdim + h * dk + i] * iq;

            const float xd = dec[m * nh + h] + dtb[h];
            float lg = sa[h] * ((xd > 20.0f) ? xd : std::log1p(std::exp(xd)));
            if (arch_.gdp_has_decay_min && lg < arch_.gdp_decay_min) lg = arch_.gdp_decay_min;
            const float gd = std::exp(lg);
            for (int32_t idx = 0; idx < dv * dk; ++idx) sh[idx] *= gd;

            for (int32_t u = 0; u < H; ++u) {
              const float bu = 1.0f / (1.0f + std::exp(-beta[m * H * nh + u * nh + h]));
              double sk2 = 0.0;
              const float* kp = K.data() + m * kdim + (u * nh + h) * dk;
              for (int32_t i = 0; i < dk; ++i) sk2 += kp[i] * kp[i];
              const float ik = 1.0f / std::sqrt(static_cast<float>(sk2) + 1e-6f);
              std::vector<float> kh(dk);
              for (int32_t i = 0; i < dk; ++i) kh[i] = kp[i] * ik;
              const float* vp = V.data() + m * vdim + (u * nh + h) * dv;
              for (int32_t r = 0; r < dv; ++r) {
                float dot = 0.0f;
                for (int32_t i = 0; i < dk; ++i) dot += sh[r * dk + i] * kh[i];
                const float del = bu * (vp[r] - dot);
                for (int32_t i = 0; i < dk; ++i) sh[r * dk + i] += del * kh[i];
              }
            }
            std::vector<float> og(dv);
            double oss = 0.0;
            for (int32_t r = 0; r < dv; ++r) {
              float ov = 0.0f;
              for (int32_t i = 0; i < dk; ++i) ov += sh[r * dk + i] * qh[i];
              const float gv = gate[m * nh * dv + h * dv + r];
              og[r] = ov * (gv / (1.0f + std::exp(-gv)));
              oss += static_cast<double>(og[r]) * og[r];
            }
            const float ir = 1.0f / std::sqrt(static_cast<float>(oss / dv) + arch_.norm_eps);
            for (int32_t r = 0; r < dv; ++r) {
              aout[m * nh * dv + h * dv + r] = og[r] * ir * onw[h * dv + r];
            }
          }
          if ((tree_mode || (has_mtp() && M >= 2 && M <= kMaxVerifyW)) && m < solospec::kMaxTreeNodes) {
            sl.gdp_conv_trace[static_cast<size_t>(gi)][static_cast<size_t>(m)] = cs_buf;
            sl.gdp_ssm_trace[static_cast<size_t>(gi)][static_cast<size_t>(m)] = ssm_buf;
          }
        }
        if (!tree_mode) {
          cs_live = std::move(cs_buf);
          ssm_live = std::move(ssm_buf);
        }
        host_matvec(blk.attn_out, aout.data(), attn_upd.data(), M);
      } else {
        const int32_t di = dsa_cur++;
        const int32_t nh = arch_.n_heads;
        const int32_t hd = arch_.head_dim;
        std::vector<float> Q(static_cast<size_t>(M) * nh * hd);
        std::vector<float> K(static_cast<size_t>(M) * hd);
        std::vector<float> V(static_cast<size_t>(M) * hd);
        host_matvec(blk.attn_q, norm1.data(), Q.data(), M);
        host_matvec(blk.attn_k, norm1.data(), K.data(), M);
        host_matvec(blk.attn_v, norm1.data(), V.data(), M);
        auto& kc = sl.dsa_k[static_cast<size_t>(di)];
        auto& vc = sl.dsa_v[static_cast<size_t>(di)];
        for (int32_t m = 0; m < M; ++m) {
          std::memcpy(kc.data() + static_cast<size_t>(pos0 + m) * hd, K.data() + static_cast<size_t>(m) * hd, hd * sizeof(float));
          std::memcpy(vc.data() + static_cast<size_t>(pos0 + m) * hd, V.data() + static_cast<size_t>(m) * hd, hd * sizeof(float));
        }
        if (blk.has_dsa_indexer && blk.idx_k.data && di < static_cast<int32_t>(sl.dsa_idx_k.size())) {
          const int32_t ihd = arch_.dsa_head_dim;
          std::vector<float> ik_raw(static_cast<size_t>(M) * ihd);
          std::vector<float> ik_ln(static_cast<size_t>(M) * ihd);
          host_matvec(blk.idx_k, norm1.data(), ik_raw.data(), M);
          host_layernorm(ik_raw.data(), blk.idx_k_norm_w, blk.idx_k_norm_b, ik_ln.data(), M, ihd, arch_.dsa_norm_eps);
          auto& ikc = sl.dsa_idx_k[static_cast<size_t>(di)];
          for (int32_t m = 0; m < M; ++m) {
            std::memcpy(ikc.data() + static_cast<size_t>(pos0 + m) * ihd,
                        ik_ln.data() + static_cast<size_t>(m) * ihd,
                        static_cast<size_t>(ihd) * sizeof(float));
          }
        }
        std::vector<int32_t> topk_idx;
        if (blk.has_dsa_indexer && (pos0 + M) > arch_.dsa_topk &&
            di < static_cast<int32_t>(sl.dsa_idx_k.size())) {
          host_select_dsa_topk(blk, norm1.data(), sl.dsa_idx_k[static_cast<size_t>(di)], M, pos0 + M,
                               pos0, tree_mode ? ancestry_mask : std::span<const uint32_t>{}, topk_idx);
        }
        std::vector<float> aout(static_cast<size_t>(M) * nh * hd, 0.0f);
        const float sc = 1.0f / std::sqrt(static_cast<float>(hd));
        for (int32_t m = 0; m < M; ++m) {
          const int32_t slen = pos0 + m + 1;
          const bool use_sparse = (!topk_idx.empty() && slen > arch_.dsa_topk);
          const int32_t n_att = use_sparse ? arch_.dsa_topk : slen;
          const uint32_t amask =
              (tree_mode && m < static_cast<int32_t>(ancestry_mask.size())) ? ancestry_mask[static_cast<size_t>(m)] : 0u;
          for (int32_t h = 0; h < nh; ++h) {
            const float* qh = Q.data() + (static_cast<size_t>(m) * nh + h) * hd;
            std::vector<float> scs(static_cast<size_t>(n_att), -1e30f);
            float mx = -1e30f;
            for (int32_t i = 0; i < n_att; ++i) {
              const int32_t t = use_sparse ? topk_idx[static_cast<size_t>(m) * arch_.dsa_topk + i] : i;
              if (t < 0 || t >= slen) continue;
              if (tree_mode && t >= pos0) {
                const int32_t bit = t - pos0;
                if (bit >= 32 || ((amask >> bit) & 1u) == 0u) continue;
              }
              float d = 0.0f;
              const float* kt = kc.data() + static_cast<size_t>(t) * hd;
              for (int32_t j = 0; j < hd; ++j) d += qh[j] * kt[j];
              scs[static_cast<size_t>(i)] = d * sc;
              mx = std::max(mx, scs[static_cast<size_t>(i)]);
            }
            float sm = 0.0f;
            for (int32_t i = 0; i < n_att; ++i) {
              if (scs[static_cast<size_t>(i)] <= -1e29f) { scs[static_cast<size_t>(i)] = 0.0f; continue; }
              scs[static_cast<size_t>(i)] = std::exp(scs[static_cast<size_t>(i)] - mx);
              sm += scs[static_cast<size_t>(i)];
            }
            float* oh = aout.data() + (static_cast<size_t>(m) * nh + h) * hd;
            for (int32_t i = 0; i < n_att; ++i) {
              const int32_t t = use_sparse ? topk_idx[static_cast<size_t>(m) * arch_.dsa_topk + i] : i;
              if (t < 0 || t >= slen) continue;
              const float p = (sm > 0.0f) ? (scs[static_cast<size_t>(i)] / sm) : 0.0f;
              const float* vt = vc.data() + static_cast<size_t>(t) * hd;
              for (int32_t j = 0; j < hd; ++j) oh[j] += p * vt[j];
            }
          }
        }
        host_matvec(blk.attn_out, aout.data(), attn_upd.data(), M);
      }

      wide_write(attn_upd, blk.hc_attn_write, blk.hc_attn_mix);

      if (blk.has_dense_ffn || blk.has_moe) {
        std::vector<float> fn;
        wide_read_rms(blk.hc_ffn_read, blk.ffn_norm, fn);
        std::vector<float> ffn_upd(static_cast<size_t>(M) * D, 0.0f);
        if (blk.has_dense_ffn) {
          const int32_t Hf = matrix_rows_ne1(blk.ffn_up);
          std::vector<float> fh(static_cast<size_t>(M) * Hf);
          host_matvec(blk.ffn_up, fn.data(), fh.data(), M);
          for (auto& x : fh) x = host_clamped_relu2(x, arch_.clamp_scale);
          host_matvec(blk.ffn_down, fh.data(), ffn_upd.data(), M);
        } else {
          // Shared expert
          const int32_t Hs = matrix_rows_ne1(blk.ffn_up_shexp);
          std::vector<float> sh(static_cast<size_t>(M) * Hs);
          host_matvec(blk.ffn_up_shexp, fn.data(), sh.data(), M);
          for (auto& x : sh) x = host_clamped_relu2(x, arch_.clamp_scale);
          host_matvec(blk.ffn_down_shexp, sh.data(), ffn_upd.data(), M);

          // Routed Latent MXFP4 MoE
          const auto& rin = norm2.empty() ? fn : norm2;
          const int32_t E = arch_.n_experts;
          const int32_t L = arch_.moe_latent_dim;
          const int32_t He = arch_.expert_hidden_dim;
          std::vector<float> rlog(static_cast<size_t>(M) * E);
          host_matvec(blk.ffn_gate_inp, rin.data(), rlog.data(), M);
          auto rb = blk.ffn_exp_probs_b.data ? tensor_to_f32_vec(blk.ffn_exp_probs_b) : std::vector<float>(E, 0.0f);
          std::vector<float> lin(static_cast<size_t>(M) * L);
          host_matvec(blk.ffn_latent_down, rin.data(), lin.data(), M);
          std::vector<float> lout(static_cast<size_t>(M) * L, 0.0f);
          for (int32_t m = 0; m < M; ++m) {
            std::vector<std::pair<float, int32_t>> keys(E);
            std::vector<float> scs(E);
            for (int32_t e = 0; e < E; ++e) {
              const float lg = rlog[m * E + e];
              scs[e] = 1.0f / (1.0f + std::exp(-lg));
              keys[e] = {arch_.router_bias_in_score_space ? (scs[e] + rb[e]) : (lg + rb[e]), -e};
            }
            std::partial_sort(keys.begin(), keys.begin() + arch_.top_k, keys.end(),
                              std::greater<std::pair<float, int32_t>>());
            float wsum = 0.0f;
            for (int32_t k = 0; k < arch_.top_k; ++k) wsum += scs[-keys[k].second];
            std::vector<float> eh(He), eo(L);
            for (int32_t k = 0; k < arch_.top_k; ++k) {
              const int32_t eid = -keys[k].second;
              const float wk = scs[eid] / wsum * arch_.routed_scale;
              host_mxfp4_matvec_exp(blk.ffn_up_exps, eid, lin.data() + m * L, eh.data(), true, static_cast<uint32_t>(He));
              for (auto& v : eh) v = host_clamped_relu2(v, arch_.clamp_scale);
              host_mxfp4_matvec_exp(blk.ffn_down_exps, eid, eh.data(), eo.data(), false, static_cast<uint32_t>(L));
              for (int32_t j = 0; j < L; ++j) lout[m * L + j] += wk * eo[j];
            }
          }
          auto rnw = tensor_to_f32_vec(blk.ffn_routed_norm);
          host_rmsnorm(lout.data(), rnw, lout.data(), M, L, arch_.norm_eps);
          std::vector<float> rup(static_cast<size_t>(M) * D);
          host_matvec(blk.ffn_latent_up, lout.data(), rup.data(), M);
          for (size_t i = 0; i < ffn_upd.size(); ++i) ffn_upd[i] += rup[i];
        }
        wide_write(ffn_upd, blk.hc_ffn_write, blk.hc_ffn_mix);
      }
    }

    // Final readout + output_norm
    std::vector<float> final_h;
    wide_read_rms(host_weights_.hc_head_read, host_weights_.output_norm, final_h);
    if (out_all_h) {
      out_all_h->insert(out_all_h->end(), final_h.begin(), final_h.end());
    }
    if (!tree_mode) {
      std::memcpy(sl.trunk_last_h.data(), final_h.data() + static_cast<size_t>(M - 1) * D, D * sizeof(float));
    }
    if (tree_mode || (has_mtp() && M >= 2 && M <= kMaxVerifyW)) {
      sl.tree_h_trace = final_h;
    }

    out_argmax.resize(static_cast<size_t>(n_logit_rows));
    if (n_logit_rows > 0) {
      std::vector<float> logits(static_cast<size_t>(n_logit_rows) * arch_.vocab_size);
      host_matvec(host_weights_.output_weight, final_h.data() + static_cast<size_t>(M - n_logit_rows) * D,
                  logits.data(), n_logit_rows);
      for (int32_t i = 0; i < n_logit_rows; ++i) {
        const float* row = logits.data() + static_cast<size_t>(i) * arch_.vocab_size;
        int32_t best = 0;
        for (int32_t v = 1; v < arch_.vocab_size; ++v) if (row[v] > row[best]) best = v;
        out_argmax[static_cast<size_t>(i)] = best;
      }
      if (out_last_logits) {
        out_last_logits->assign(logits.end() - arch_.vocab_size, logits.end());
      }
      if (out_all_logits) {
        out_all_logits->resize(static_cast<size_t>(n_logit_rows));
        for (int32_t r = 0; r < n_logit_rows; ++r) {
          auto& dst = (*out_all_logits)[static_cast<size_t>(r)];
          const float* row = logits.data() + static_cast<size_t>(r) * arch_.vocab_size;
          dst.assign(row, row + arch_.vocab_size);
        }
      }
    }
    if (!tree_mode) sl.cur_pos += M;
    return true;
  }

  bool forward_trunk_tree_host(
      std::span<const int32_t> tree_tokens,
      std::span<const int32_t> parent_idx,
      std::span<const uint32_t> ancestry_mask,
      std::vector<int32_t>& out_argmax,
      std::vector<std::vector<float>>& out_all_logits,
      std::vector<float>* out_all_h,
      std::string& err) {
    return forward_trunk_chunk(tree_tokens, static_cast<int32_t>(tree_tokens.size()), out_argmax,
                               nullptr, out_all_h, err, &out_all_logits, nullptr, parent_idx, ancestry_mask, true);
  }

  bool commit_tree_path_host(
      int32_t base_pos,
      std::span<const int32_t> accept_nodes,
      std::span<const float> last_accepted_h,
      std::string& err) {
    (void)err;
    auto& sl = host_slots_[static_cast<size_t>(active_slot_)];
    const int32_t keep_idx = accept_nodes.back();
    const int32_t n_keep = static_cast<int32_t>(accept_nodes.size());
    for (int32_t g = 0; g < n_gdp_layers_; ++g) {
      sl.gdp_ssm[static_cast<size_t>(g)] = sl.gdp_ssm_trace[static_cast<size_t>(g)][static_cast<size_t>(keep_idx)];
      sl.gdp_conv[static_cast<size_t>(g)] = sl.gdp_conv_trace[static_cast<size_t>(g)][static_cast<size_t>(keep_idx)];
    }
    const int32_t hd = arch_.head_dim;
    for (int32_t d = 0; d < std::max(0, n_dsa_layers_ - (has_mtp() ? 1 : 0)); ++d) {
      std::vector<float> tmp_k(static_cast<size_t>(n_keep) * hd);
      std::vector<float> tmp_v(static_cast<size_t>(n_keep) * hd);
      for (int32_t i = 0; i < n_keep; ++i) {
        const size_t src = static_cast<size_t>(base_pos + accept_nodes[static_cast<size_t>(i)]) * hd;
        std::memcpy(tmp_k.data() + static_cast<size_t>(i) * hd, sl.dsa_k[static_cast<size_t>(d)].data() + src,
                    static_cast<size_t>(hd) * sizeof(float));
        std::memcpy(tmp_v.data() + static_cast<size_t>(i) * hd, sl.dsa_v[static_cast<size_t>(d)].data() + src,
                    static_cast<size_t>(hd) * sizeof(float));
      }
      for (int32_t i = 0; i < n_keep; ++i) {
        const size_t dst = static_cast<size_t>(base_pos + i) * hd;
        std::memcpy(sl.dsa_k[static_cast<size_t>(d)].data() + dst, tmp_k.data() + static_cast<size_t>(i) * hd,
                    static_cast<size_t>(hd) * sizeof(float));
        std::memcpy(sl.dsa_v[static_cast<size_t>(d)].data() + dst, tmp_v.data() + static_cast<size_t>(i) * hd,
                    static_cast<size_t>(hd) * sizeof(float));
      }
      if (d < static_cast<int32_t>(sl.dsa_idx_k.size()) && !sl.dsa_idx_k[static_cast<size_t>(d)].empty()) {
        const int32_t ihd = arch_.dsa_head_dim;
        std::vector<float> tmp_ik(static_cast<size_t>(n_keep) * ihd);
        for (int32_t i = 0; i < n_keep; ++i) {
          const size_t src = static_cast<size_t>(base_pos + accept_nodes[static_cast<size_t>(i)]) * ihd;
          std::memcpy(tmp_ik.data() + static_cast<size_t>(i) * ihd,
                      sl.dsa_idx_k[static_cast<size_t>(d)].data() + src,
                      static_cast<size_t>(ihd) * sizeof(float));
        }
        for (int32_t i = 0; i < n_keep; ++i) {
          const size_t dst = static_cast<size_t>(base_pos + i) * ihd;
          std::memcpy(sl.dsa_idx_k[static_cast<size_t>(d)].data() + dst,
                      tmp_ik.data() + static_cast<size_t>(i) * ihd,
                      static_cast<size_t>(ihd) * sizeof(float));
        }
      }
    }
    if (!last_accepted_h.empty()) {
      sl.trunk_last_h.assign(last_accepted_h.begin(), last_accepted_h.end());
    } else if (keep_idx >= 0 &&
               static_cast<size_t>(keep_idx + 1) * static_cast<size_t>(arch_.dim) <= sl.tree_h_trace.size()) {
      sl.trunk_last_h.assign(
          sl.tree_h_trace.begin() + static_cast<ptrdiff_t>(keep_idx) * arch_.dim,
          sl.tree_h_trace.begin() + static_cast<ptrdiff_t>(keep_idx + 1) * arch_.dim);
    }
    sl.cur_pos = base_pos + n_keep;
    sl.mtp_pos = std::max(0, sl.cur_pos - 1);
    sl.mtp_rows = {};
    return true;
  }

  bool forward_solospec_draft_host(
      std::span<const float> input_embeds,
      std::span<const float> last_h,
      int32_t base_pos,
      int32_t B,
      std::vector<float>& out_block_logits,
      std::vector<float>* out_all_h,
      std::string& err) {
    (void)last_h;
    auto& sl = host_slots_[static_cast<size_t>(active_slot_)];
    const int32_t D = arch_.dim;
    const int32_t S = arch_.num_residuals;
    std::vector<float> streams(static_cast<size_t>(B) * S * D, 0.0f);
    for (int32_t m = 0; m < B; ++m) {
      for (int32_t s = 0; s < S; ++s) {
        std::memcpy(streams.data() + (static_cast<size_t>(m) * S + s) * D,
                    input_embeds.data() + static_cast<size_t>(m) * D,
                    static_cast<size_t>(D) * sizeof(float));
      }
    }
    auto apply_lora_host_vec = [&](int32_t b, solospec::LoraTargetProj proj,
                                   const float* x, float* y, int32_t K, int32_t N) -> bool {
      if (b < 0 || static_cast<size_t>(b) >= solospec_lora_host_.size()) return true;
      const auto& s = solospec_lora_host_[static_cast<size_t>(b)].projs[static_cast<size_t>(proj)];
      if (!s.complete()) return true;
      std::vector<float> a_row(static_cast<size_t>(K)), b_row(static_cast<size_t>(s.rank));
      std::vector<float> mid(static_cast<size_t>(B) * s.rank, 0.0f);
      for (int32_t r = 0; r < s.rank; ++r) {
        if (!solospec::decode_lora_row_f32(s.a_data, s.a_bytes, s.a_dtype, r, K, a_row.data())) {
          err = "failed decoding lora_a row";
          return false;
        }
        for (int32_t m = 0; m < B; ++m) {
          float acc = 0.0f;
          for (int32_t k = 0; k < K; ++k) acc += x[static_cast<size_t>(m) * K + k] * a_row[static_cast<size_t>(k)];
          mid[static_cast<size_t>(m) * s.rank + r] = acc;
        }
      }
      for (int32_t n = 0; n < N; ++n) {
        if (!solospec::decode_lora_row_f32(s.b_data, s.b_bytes, s.b_dtype, n, s.rank, b_row.data())) {
          err = "failed decoding lora_b row";
          return false;
        }
        for (int32_t m = 0; m < B; ++m) {
          float acc = 0.0f;
          for (int32_t r = 0; r < s.rank; ++r) acc += mid[static_cast<size_t>(m) * s.rank + r] * b_row[static_cast<size_t>(r)];
          y[static_cast<size_t>(m) * N + n] += acc * s.scale;
        }
      }
      return true;
    };
    auto wide_read_rms = [&](const GgufTensorView& r_tv, const GgufTensorView& n_tv, std::vector<float>& out) {
      auto rv = tensor_to_f32_vec(r_tv);
      auto nv = tensor_to_f32_vec(n_tv);
      out.assign(static_cast<size_t>(B) * D, 0.0f);
      std::vector<float> mix(static_cast<size_t>(B) * D, 0.0f);
      for (int32_t m = 0; m < B; ++m) {
        for (int32_t s = 0; s < S; ++s) {
          for (int32_t c = 0; c < D; ++c) {
            mix[static_cast<size_t>(m) * D + c] += rv[s] * streams[(static_cast<size_t>(m) * S + s) * D + c];
          }
        }
      }
      host_rmsnorm(mix.data(), nv, out.data(), B, D, arch_.norm_eps);
    };
    auto wide_write = [&](const std::vector<float>& u, const GgufTensorView& w_tv, const GgufTensorView& m_tv) {
      auto wv = tensor_to_f32_vec(w_tv);
      auto mv = tensor_to_f32_vec(m_tv);
      for (int32_t m = 0; m < B; ++m) {
        for (int32_t s = 0; s < S; ++s) {
          const float ret = mv[static_cast<size_t>(s) * S + s];
          const float ww = wv[s];
          for (int32_t c = 0; c < D; ++c) {
            float& cell = streams[(static_cast<size_t>(m) * S + s) * D + c];
            cell = cell * ret + ww * u[static_cast<size_t>(m) * D + c];
          }
        }
      }
    };

    for (size_t li = 0; li < solospec_config_.draft_layer_ids.size(); ++li) {
      const int32_t b = solospec_config_.draft_layer_ids[li];
      const auto& blk = host_weights_.blocks[static_cast<size_t>(b)];
      int32_t gi = 0, di = 0;
      for (int32_t bi = 0; bi < b; ++bi) {
        if (host_weights_.blocks[static_cast<size_t>(bi)].is_gdp) ++gi;
        else ++di;
      }
      std::vector<float> norm1, norm2;
      wide_read_rms(blk.hc_attn_read, blk.attn_norm, norm1);
      if (blk.has_moe && blk.has_shortcut_moe && blk.hc_moe_read.data) {
        wide_read_rms(blk.hc_moe_read, blk.ffn_pre_exp_norm, norm2);
      }
      std::vector<float> attn_upd(static_cast<size_t>(B) * D, 0.0f);
      if (blk.is_gdp) {
        const int32_t nh = arch_.gdp_n_v_heads, dk = arch_.gdp_qk_head_dim, dv = arch_.gdp_v_head_dim, H = arch_.gdp_num_householder;
        std::vector<float> Q(B * nh * dk), K(B * H * nh * dk), V(B * H * nh * dv), dec(B * nh), beta(B * H * nh), gate(B * nh * dv);
        host_matvec(blk.attn_q, norm1.data(), Q.data(), B);
        host_matvec(blk.attn_k, norm1.data(), K.data(), B);
        host_matvec(blk.attn_v, norm1.data(), V.data(), B);
        host_matvec(blk.ssm_alpha, norm1.data(), dec.data(), B);
        host_matvec(blk.ssm_beta, norm1.data(), beta.data(), B);
        host_matvec(blk.attn_gate, norm1.data(), gate.data(), B);
        if (!apply_lora_host_vec(b, solospec::LoraTargetProj::Q, norm1.data(), Q.data(), D, nh * dk) ||
            !apply_lora_host_vec(b, solospec::LoraTargetProj::K, norm1.data(), K.data(), D, H * nh * dk) ||
            !apply_lora_host_vec(b, solospec::LoraTargetProj::V, norm1.data(), V.data(), D, H * nh * dv) ||
            !apply_lora_host_vec(b, solospec::LoraTargetProj::Gate, norm1.data(), gate.data(), D, nh * dv)) {
          return false;
        }
        auto cw = tensor_to_f32_vec(blk.ssm_conv1d), sa = tensor_to_f32_vec(blk.ssm_a), onw = tensor_to_f32_vec(blk.ssm_norm);
        auto dtb = blk.ssm_dt_bias.data ? tensor_to_f32_vec(blk.ssm_dt_bias) : std::vector<float>(nh, 0.0f);
        auto cs = sl.gdp_conv[static_cast<size_t>(gi)];
        auto ssm = sl.gdp_ssm[static_cast<size_t>(gi)];
        const int32_t qdim = nh * dk, kdim = H * nh * dk, vdim = H * nh * dv, tot_c = qdim + kdim + vdim;
        std::vector<float> aout(B * nh * dv, 0.0f);
        auto conv_step = [&](int32_t ch, float cur) -> float {
          float& h0 = cs[0 * tot_c + ch], &h1 = cs[1 * tot_c + ch], &h2 = cs[2 * tot_c + ch];
          float y = h0 * cw[ch * 4 + 0] + h1 * cw[ch * 4 + 1] + h2 * cw[ch * 4 + 2] + cur * cw[ch * 4 + 3];
          h0 = h1; h1 = h2; h2 = cur;
          return y / (1.0f + std::exp(-y));
        };
        for (int32_t m = 0; m < B; ++m) {
          for (int32_t i = 0; i < qdim; ++i) Q[m * qdim + i] = conv_step(i, Q[m * qdim + i]);
          for (int32_t i = 0; i < kdim; ++i) K[m * kdim + i] = conv_step(qdim + i, K[m * kdim + i]);
          for (int32_t i = 0; i < vdim; ++i) V[m * vdim + i] = conv_step(qdim + kdim + i, V[m * vdim + i]);
          for (int32_t h = 0; h < nh; ++h) {
            float* sh = ssm.data() + static_cast<size_t>(h) * dv * dk;
            double sq = 0.0;
            for (int32_t i = 0; i < dk; ++i) sq += Q[m * qdim + h * dk + i] * Q[m * qdim + h * dk + i];
            const float iq = 1.0f / std::sqrt(static_cast<float>(sq) + 1e-6f) / std::sqrt(static_cast<float>(dk));
            std::vector<float> qh(dk);
            for (int32_t i = 0; i < dk; ++i) qh[i] = Q[m * qdim + h * dk + i] * iq;
            const float xd = dec[m * nh + h] + dtb[h];
            float lg = sa[h] * ((xd > 20.0f) ? xd : std::log1p(std::exp(xd)));
            if (arch_.gdp_has_decay_min && lg < arch_.gdp_decay_min) lg = arch_.gdp_decay_min;
            const float gd = std::exp(lg);
            for (int32_t idx = 0; idx < dv * dk; ++idx) sh[idx] *= gd;
            for (int32_t u = 0; u < H; ++u) {
              const float bu = 1.0f / (1.0f + std::exp(-beta[m * H * nh + u * nh + h]));
              double sk2 = 0.0;
              const float* kp = K.data() + m * kdim + (u * nh + h) * dk;
              for (int32_t i = 0; i < dk; ++i) sk2 += kp[i] * kp[i];
              const float ik = 1.0f / std::sqrt(static_cast<float>(sk2) + 1e-6f);
              std::vector<float> kh(dk);
              for (int32_t i = 0; i < dk; ++i) kh[i] = kp[i] * ik;
              const float* vp = V.data() + m * vdim + (u * nh + h) * dv;
              for (int32_t r = 0; r < dv; ++r) {
                float dot = 0.0f;
                for (int32_t i = 0; i < dk; ++i) dot += sh[r * dk + i] * kh[i];
                const float del = bu * (vp[r] - dot);
                for (int32_t i = 0; i < dk; ++i) sh[r * dk + i] += del * kh[i];
              }
            }
            std::vector<float> og(dv); double oss = 0.0;
            for (int32_t r = 0; r < dv; ++r) {
              float ov = 0.0f;
              for (int32_t i = 0; i < dk; ++i) ov += sh[r * dk + i] * qh[i];
              const float gv = gate[m * nh * dv + h * dv + r];
              og[r] = ov * (gv / (1.0f + std::exp(-gv)));
              oss += static_cast<double>(og[r]) * og[r];
            }
            const float ir = 1.0f / std::sqrt(static_cast<float>(oss / dv) + arch_.norm_eps);
            for (int32_t r = 0; r < dv; ++r) aout[m * nh * dv + h * dv + r] = og[r] * ir * onw[h * dv + r];
          }
        }
        host_matvec(blk.attn_out, aout.data(), attn_upd.data(), B);
        if (!apply_lora_host_vec(b, solospec::LoraTargetProj::O, aout.data(), attn_upd.data(), nh * dv, D)) return false;
      } else {
        const int32_t nh = arch_.n_heads, hd = arch_.head_dim;
        std::vector<float> Q(B * nh * hd), K(B * hd), V(B * hd);
        host_matvec(blk.attn_q, norm1.data(), Q.data(), B);
        host_matvec(blk.attn_k, norm1.data(), K.data(), B);
        host_matvec(blk.attn_v, norm1.data(), V.data(), B);
        if (!apply_lora_host_vec(b, solospec::LoraTargetProj::Q, norm1.data(), Q.data(), D, nh * hd) ||
            !apply_lora_host_vec(b, solospec::LoraTargetProj::K, norm1.data(), K.data(), D, hd) ||
            !apply_lora_host_vec(b, solospec::LoraTargetProj::V, norm1.data(), V.data(), D, hd)) {
          return false;
        }
        const auto& kc = sl.dsa_k[static_cast<size_t>(di)];
        const auto& vc = sl.dsa_v[static_cast<size_t>(di)];
        std::vector<int32_t> topk_idx;
        const bool use_sparse = (blk.has_dsa_indexer && base_pos > arch_.dsa_topk &&
                                 di < static_cast<int32_t>(sl.dsa_idx_k.size()));
        if (use_sparse) {
          host_select_dsa_topk(blk, norm1.data(), sl.dsa_idx_k[static_cast<size_t>(di)], B, base_pos,
                               -1, {}, topk_idx);
        }
        const int32_t n_pref = use_sparse ? arch_.dsa_topk : base_pos;
        std::vector<float> aout(static_cast<size_t>(B) * nh * hd, 0.0f);
        const float sc = 1.0f / std::sqrt(static_cast<float>(hd));
        for (int32_t m = 0; m < B; ++m) {
          for (int32_t h = 0; h < nh; ++h) {
            const float* qh = Q.data() + (static_cast<size_t>(m) * nh + h) * hd;
            const int32_t n_tot = n_pref + B;
            std::vector<float> scs(static_cast<size_t>(n_tot), -1e30f);
            float mx = -1e30f;
            for (int32_t i = 0; i < n_pref; ++i) {
              const int32_t t = use_sparse ? topk_idx[static_cast<size_t>(m) * arch_.dsa_topk + i] : i;
              if (t < 0 || t >= base_pos) continue;
              const float* kt = kc.data() + static_cast<size_t>(t) * hd;
              float d = 0.0f;
              for (int32_t j = 0; j < hd; ++j) d += qh[j] * kt[j];
              scs[static_cast<size_t>(i)] = d * sc;
              mx = std::max(mx, scs[static_cast<size_t>(i)]);
            }
            for (int32_t b_j = 0; b_j < B; ++b_j) {
              const float* kt = K.data() + static_cast<size_t>(b_j) * hd;
              float d = 0.0f;
              for (int32_t j = 0; j < hd; ++j) d += qh[j] * kt[j];
              scs[static_cast<size_t>(n_pref + b_j)] = d * sc;
              mx = std::max(mx, scs[static_cast<size_t>(n_pref + b_j)]);
            }
            float sm = 0.0f;
            for (int32_t i = 0; i < n_tot; ++i) {
              if (scs[static_cast<size_t>(i)] <= -1e29f) { scs[static_cast<size_t>(i)] = 0.0f; continue; }
              scs[static_cast<size_t>(i)] = std::exp(scs[static_cast<size_t>(i)] - mx);
              sm += scs[static_cast<size_t>(i)];
            }
            float* oh = aout.data() + (static_cast<size_t>(m) * nh + h) * hd;
            for (int32_t i = 0; i < n_pref; ++i) {
              const int32_t t = use_sparse ? topk_idx[static_cast<size_t>(m) * arch_.dsa_topk + i] : i;
              if (t < 0 || t >= base_pos) continue;
              const float p = (sm > 0.0f) ? (scs[static_cast<size_t>(i)] / sm) : 0.0f;
              const float* vt = vc.data() + static_cast<size_t>(t) * hd;
              for (int32_t j = 0; j < hd; ++j) oh[j] += p * vt[j];
            }
            for (int32_t b_j = 0; b_j < B; ++b_j) {
              const float p = (sm > 0.0f) ? (scs[static_cast<size_t>(n_pref + b_j)] / sm) : 0.0f;
              const float* vt = V.data() + static_cast<size_t>(b_j) * hd;
              for (int32_t j = 0; j < hd; ++j) oh[j] += p * vt[j];
            }
          }
        }
        host_matvec(blk.attn_out, aout.data(), attn_upd.data(), B);
        if (!apply_lora_host_vec(b, solospec::LoraTargetProj::O, aout.data(), attn_upd.data(), nh * hd, D)) return false;
      }
      wide_write(attn_upd, blk.hc_attn_write, blk.hc_attn_mix);
      if (blk.has_dense_ffn || blk.has_moe) {
        std::vector<float> fn;
        wide_read_rms(blk.hc_ffn_read, blk.ffn_norm, fn);
        std::vector<float> ffn_upd(static_cast<size_t>(B) * D, 0.0f);
        if (blk.has_dense_ffn) {
          const int32_t Hf = matrix_rows_ne1(blk.ffn_up);
          std::vector<float> fh(static_cast<size_t>(B) * Hf);
          host_matvec(blk.ffn_up, fn.data(), fh.data(), B);
          for (auto& x : fh) x = host_clamped_relu2(x, arch_.clamp_scale);
          host_matvec(blk.ffn_down, fh.data(), ffn_upd.data(), B);
        } else {
          const int32_t Hs = matrix_rows_ne1(blk.ffn_up_shexp);
          std::vector<float> sh(static_cast<size_t>(B) * Hs);
          host_matvec(blk.ffn_up_shexp, fn.data(), sh.data(), B);
          for (auto& x : sh) x = host_clamped_relu2(x, arch_.clamp_scale);
          host_matvec(blk.ffn_down_shexp, sh.data(), ffn_upd.data(), B);
          const auto& rin = norm2.empty() ? fn : norm2;
          const int32_t E = arch_.n_experts, L = arch_.moe_latent_dim, He = arch_.expert_hidden_dim;
          std::vector<float> rlog(static_cast<size_t>(B) * E);
          host_matvec(blk.ffn_gate_inp, rin.data(), rlog.data(), B);
          auto rb = blk.ffn_exp_probs_b.data ? tensor_to_f32_vec(blk.ffn_exp_probs_b) : std::vector<float>(E, 0.0f);
          std::vector<float> lin(static_cast<size_t>(B) * L);
          host_matvec(blk.ffn_latent_down, rin.data(), lin.data(), B);
          std::vector<float> lout(static_cast<size_t>(B) * L, 0.0f);
          if (solospec_config_.draft_shared_experts > 0) {
            const int32_t Ke = std::min<int32_t>(solospec_config_.draft_shared_experts, E);
            std::vector<float> rho(static_cast<size_t>(B) * E);
            for (size_t idx = 0; idx < rho.size(); ++idx) rho[idx] = 1.0f / (1.0f + std::exp(-rlog[idx]));
            solospec::BlockSharedMoERoute sel{};
            if (!solospec::select_block_shared_experts_host(
                    rho.data(), blk.ffn_exp_probs_b.data ? rb.data() : nullptr, B, E, Ke,
                    solospec_config_.draft_shared_eta, solospec_config_.depth_weights, sel)) {
              err = "select_block_shared_experts_host failed";
              return false;
            }
            std::vector<float> eh(He), eo(L);
            for (int32_t m = 0; m < B; ++m) {
              for (int32_t k = 0; k < Ke; ++k) {
                const int32_t eid = sel.selected_experts[static_cast<size_t>(k)];
                const float wk = sel.weights[static_cast<size_t>(m) * Ke + k] * arch_.routed_scale;
                host_mxfp4_matvec_exp(blk.ffn_up_exps, eid, lin.data() + m * L, eh.data(), true, static_cast<uint32_t>(He));
                for (auto& v : eh) v = host_clamped_relu2(v, arch_.clamp_scale);
                host_mxfp4_matvec_exp(blk.ffn_down_exps, eid, eh.data(), eo.data(), false, static_cast<uint32_t>(L));
                for (int32_t j = 0; j < L; ++j) lout[m * L + j] += wk * eo[j];
              }
            }
          } else {
            for (int32_t m = 0; m < B; ++m) {
              std::vector<std::pair<float, int32_t>> keys(E);
              std::vector<float> scs(E);
              for (int32_t e = 0; e < E; ++e) {
                scs[e] = 1.0f / (1.0f + std::exp(-rlog[m * E + e]));
                keys[e] = {arch_.router_bias_in_score_space ? (scs[e] + rb[e]) : (rlog[m * E + e] + rb[e]), -e};
              }
              std::partial_sort(keys.begin(), keys.begin() + arch_.top_k, keys.end(),
                                std::greater<std::pair<float, int32_t>>());
              float wsum = 0.0f;
              for (int32_t k = 0; k < arch_.top_k; ++k) wsum += scs[-keys[k].second];
              std::vector<float> eh(He), eo(L);
              for (int32_t k = 0; k < arch_.top_k; ++k) {
                const int32_t eid = -keys[k].second;
                const float wk = scs[eid] / wsum * arch_.routed_scale;
                host_mxfp4_matvec_exp(blk.ffn_up_exps, eid, lin.data() + m * L, eh.data(), true, static_cast<uint32_t>(He));
                for (auto& v : eh) v = host_clamped_relu2(v, arch_.clamp_scale);
                host_mxfp4_matvec_exp(blk.ffn_down_exps, eid, eh.data(), eo.data(), false, static_cast<uint32_t>(L));
                for (int32_t j = 0; j < L; ++j) lout[m * L + j] += wk * eo[j];
              }
            }
          }
          host_rmsnorm(lout.data(), tensor_to_f32_vec(blk.ffn_routed_norm), lout.data(), B, L, arch_.norm_eps);
          std::vector<float> rup(static_cast<size_t>(B) * D);
          host_matvec(blk.ffn_latent_up, lout.data(), rup.data(), B);
          for (size_t i = 0; i < ffn_upd.size(); ++i) ffn_upd[i] += rup[i];
        }
        wide_write(ffn_upd, blk.hc_ffn_write, blk.hc_ffn_mix);
      }
    }

    std::vector<float> final_h;
    wide_read_rms(host_weights_.hc_head_read, host_weights_.output_norm, final_h);
    out_block_logits.resize(static_cast<size_t>(B) * static_cast<size_t>(arch_.vocab_size));
    host_matvec(host_weights_.output_weight, final_h.data(), out_block_logits.data(), B);
    if (out_all_h) *out_all_h = std::move(final_h);
    return true;
  }

  bool forward_mtp_one(
      int32_t tok_id, int32_t m_pos, bool from_trunk_h, int32_t& out_tok, std::string& err,
      std::vector<float>* out_logits = nullptr) {
    return forward_mtp_one_ext(tok_id, m_pos,
                               from_trunk_h ? host_slots_[static_cast<size_t>(active_slot_)].trunk_last_h.data()
                                            : host_slots_[static_cast<size_t>(active_slot_)].mtp_last_h.data(),
                               true, out_tok, err, out_logits);
  }

  bool forward_mtp_one_ext(
      int32_t tok_id, int32_t m_pos, const float* h_in, bool compute_logits, int32_t& out_tok, std::string& err,
      std::vector<float>* out_logits = nullptr) {
    (void)err;
    const auto& blk = host_weights_.blocks[static_cast<size_t>(arch_.n_blocks)];
    const int32_t D = arch_.dim;
    const int32_t nh = arch_.n_heads;
    const int32_t hd = arch_.head_dim;

    // 1. Embed tok_id
    std::vector<float> emb(static_cast<size_t>(D), 0.0f);
    if (host_weights_.token_embd.format == VellumQuantFormat::F32) {
      const auto* p = reinterpret_cast<const float*>(host_weights_.token_embd.data) + static_cast<size_t>(tok_id) * D;
      std::memcpy(emb.data(), p, static_cast<size_t>(D) * sizeof(float));
    } else if (host_weights_.token_embd.format == VellumQuantFormat::BF16) {
      const auto* p = reinterpret_cast<const uint16_t*>(host_weights_.token_embd.data) + static_cast<size_t>(tok_id) * D;
      for (int32_t c = 0; c < D; ++c) emb[c] = bf16_to_f32_host(p[c]);
    } else {
      const int32_t nblk = D / 32;
      const uint8_t* rp = host_weights_.token_embd.data + static_cast<size_t>(tok_id) * nblk * 34u;
      for (int32_t b = 0; b < nblk; ++b) {
        uint16_t db; std::memcpy(&db, rp + b * 34u, 2);
        const float d = f16_to_f32_host(db);
        for (int32_t j = 0; j < 32; ++j) {
          emb[b * 32 + j] = d * static_cast<float>(static_cast<int8_t>(rp[b * 34u + 2u + j]));
        }
      }
    }

    // 2. RMSNorm(emb, enorm) + RMSNorm(h_in, hnorm) -> concat -> eh_proj
    std::vector<float> cat_eh(static_cast<size_t>(2 * D));
    host_rmsnorm(emb.data(), tensor_to_f32_vec(blk.nextn_enorm), cat_eh.data(), 1, D, arch_.norm_eps);
    host_rmsnorm(h_in, tensor_to_f32_vec(blk.nextn_hnorm), cat_eh.data() + D, 1, D, arch_.norm_eps);
    std::vector<float> res(static_cast<size_t>(D));
    host_matvec(blk.nextn_eh_proj, cat_eh.data(), res.data(), 1);

    // 3. Pre-attn RMSNorm + optional shortcut norm
    std::vector<float> norm1(static_cast<size_t>(D)), norm2;
    host_rmsnorm(res.data(), tensor_to_f32_vec(blk.attn_norm), norm1.data(), 1, D, arch_.norm_eps);
    if (blk.has_shortcut_moe && blk.ffn_pre_exp_norm.data) {
      norm2.resize(static_cast<size_t>(D));
      host_rmsnorm(res.data(), tensor_to_f32_vec(blk.ffn_pre_exp_norm), norm2.data(), 1, D, arch_.norm_eps);
    }

    // 4. MQA Attention (last DSA cache slot belongs to blk.40)
    const int32_t di = n_dsa_layers_ - 1;
    std::vector<float> Q(static_cast<size_t>(nh) * hd), K(static_cast<size_t>(hd)), V(static_cast<size_t>(hd));
    host_matvec(blk.attn_q, norm1.data(), Q.data(), 1);
    host_matvec(blk.attn_k, norm1.data(), K.data(), 1);
    host_matvec(blk.attn_v, norm1.data(), V.data(), 1);
    auto& sl = host_slots_[static_cast<size_t>(active_slot_)];
    auto& kc = sl.dsa_k[static_cast<size_t>(di)];
    auto& vc = sl.dsa_v[static_cast<size_t>(di)];
    std::memcpy(kc.data() + static_cast<size_t>(m_pos) * hd, K.data(), static_cast<size_t>(hd) * sizeof(float));
    std::memcpy(vc.data() + static_cast<size_t>(m_pos) * hd, V.data(), static_cast<size_t>(hd) * sizeof(float));

    std::vector<float> aout(static_cast<size_t>(nh) * hd, 0.0f);
    const float sc = 1.0f / std::sqrt(static_cast<float>(hd));
    sl.mtp_rows.wrote(m_pos);
    const int32_t t0 = sl.mtp_rows.first(m_pos, mtp_window());
    const int32_t slen = m_pos + 1 - t0;
    for (int32_t h = 0; h < nh; ++h) {
      const float* qh = Q.data() + static_cast<size_t>(h) * hd;
      std::vector<float> scs(static_cast<size_t>(slen));
      float mx = -1e30f;
      for (int32_t t = 0; t < slen; ++t) {
        float d = 0.0f;
        const float* kt = kc.data() + static_cast<size_t>(t0 + t) * hd;
        for (int32_t i = 0; i < hd; ++i) d += qh[i] * kt[i];
        scs[t] = d * sc;
        mx = std::max(mx, scs[t]);
      }
      float sm = 0.0f;
      for (int32_t t = 0; t < slen; ++t) { scs[t] = std::exp(scs[t] - mx); sm += scs[t]; }
      float* oh = aout.data() + static_cast<size_t>(h) * hd;
      for (int32_t t = 0; t < slen; ++t) {
        const float p = scs[t] / sm;
        const float* vt = vc.data() + static_cast<size_t>(t0 + t) * hd;
        for (int32_t i = 0; i < hd; ++i) oh[i] += p * vt[i];
      }
    }
    std::vector<float> aupd(static_cast<size_t>(D));
    host_matvec(blk.attn_out, aout.data(), aupd.data(), 1);
    for (int32_t c = 0; c < D; ++c) res[c] += aupd[c];

    // 5. Post-attn RMSNorm + Shared & Routed Latent MXFP4 MoE
    std::vector<float> fn(static_cast<size_t>(D)), ffn_upd(static_cast<size_t>(D), 0.0f);
    host_rmsnorm(res.data(), tensor_to_f32_vec(blk.ffn_norm), fn.data(), 1, D, arch_.norm_eps);
    const int32_t Hs = matrix_rows_ne1(blk.ffn_up_shexp);
    std::vector<float> sh(static_cast<size_t>(Hs));
    host_matvec(blk.ffn_up_shexp, fn.data(), sh.data(), 1);
    for (auto& v : sh) v = host_clamped_relu2(v, arch_.clamp_scale);
    host_matvec(blk.ffn_down_shexp, sh.data(), ffn_upd.data(), 1);

    const auto& rin = norm2.empty() ? fn : norm2;
    const int32_t E = arch_.n_experts;
    const int32_t L = arch_.moe_latent_dim;
    const int32_t He = arch_.expert_hidden_dim;
    std::vector<float> rlog(static_cast<size_t>(E));
    host_matvec(blk.ffn_gate_inp, rin.data(), rlog.data(), 1);
    auto rb = blk.ffn_exp_probs_b.data ? tensor_to_f32_vec(blk.ffn_exp_probs_b) : std::vector<float>(E, 0.0f);
    std::vector<float> lin(static_cast<size_t>(L));
    host_matvec(blk.ffn_latent_down, rin.data(), lin.data(), 1);
    std::vector<float> lout(static_cast<size_t>(L), 0.0f);
    std::vector<std::pair<float, int32_t>> keys(E);
    std::vector<float> scs(E);
    for (int32_t e = 0; e < E; ++e) {
      scs[e] = 1.0f / (1.0f + std::exp(-rlog[e]));
      keys[e] = {arch_.router_bias_in_score_space ? (scs[e] + rb[e]) : (rlog[e] + rb[e]), -e};
    }
    std::partial_sort(keys.begin(), keys.begin() + arch_.top_k, keys.end(),
                      std::greater<std::pair<float, int32_t>>());
    float wsum = 0.0f;
    for (int32_t k = 0; k < arch_.top_k; ++k) wsum += scs[-keys[k].second];
    std::vector<float> eh(static_cast<size_t>(He)), eo(static_cast<size_t>(L));
    for (int32_t k = 0; k < arch_.top_k; ++k) {
      const int32_t eid = -keys[k].second;
      const float wk = scs[eid] / wsum * arch_.routed_scale;
      host_mxfp4_matvec_exp(blk.ffn_up_exps, eid, lin.data(), eh.data(), true, static_cast<uint32_t>(He));
      for (auto& v : eh) v = host_clamped_relu2(v, arch_.clamp_scale);
      host_mxfp4_matvec_exp(blk.ffn_down_exps, eid, eh.data(), eo.data(), false, static_cast<uint32_t>(L));
      for (int32_t j = 0; j < L; ++j) lout[j] += wk * eo[j];
    }
    host_rmsnorm(lout.data(), tensor_to_f32_vec(blk.ffn_routed_norm), lout.data(), 1, L, arch_.norm_eps);
    std::vector<float> rup(static_cast<size_t>(D));
    host_matvec(blk.ffn_latent_up, lout.data(), rup.data(), 1);
    for (int32_t c = 0; c < D; ++c) res[c] += ffn_upd[c] + rup[c];

    host_rmsnorm(res.data(), tensor_to_f32_vec(blk.nextn_shared_head_norm),
                 sl.mtp_last_h.data(), 1, D, arch_.norm_eps);

    if (compute_logits) {
      std::vector<float> logits(static_cast<size_t>(arch_.vocab_size));
      host_matvec(host_weights_.output_weight, sl.mtp_last_h.data(), logits.data(), 1);
      if (mtp_draft_vocab_active()) {
        const size_t vd = mtp_draft_vocab_.size();
        std::vector<float> sub_lg(vd);
        int32_t best_sub = 0;
        for (size_t i = 0; i < vd; ++i) {
          const float v = logits[mtp_draft_vocab_[i]];
          sub_lg[i] = v;
          if (v > sub_lg[static_cast<size_t>(best_sub)]) best_sub = static_cast<int32_t>(i);
        }
        out_tok = mtp_draft_vocab_[static_cast<size_t>(best_sub)];
        if (out_logits) *out_logits = std::move(sub_lg);
      } else {
        int32_t best = 0;
        for (int32_t v = 1; v < arch_.vocab_size; ++v) if (logits[v] > logits[best]) best = v;
        out_tok = best;
        if (out_logits) *out_logits = std::move(logits);
      }
    } else {
      out_tok = 0;
    }
    return true;
  }

  std::shared_ptr<const void> host_bundle_;  // keeps the weights' bytes alive
  NemoChonkModelWeights host_weights_{};
  std::vector<HostSlotState> host_slots_;

 public:
  [[nodiscard]] bool has_vision() const noexcept { return false; }
  [[nodiscard]] size_t vision_weights_bytes() const noexcept { return 0u; }
  [[nodiscard]] int32_t vision_max_image_tokens() const noexcept { return 0; }
  bool load_vision_model(const std::filesystem::path&, int32_t, std::string& err) {
    err = "NemoChonk host-ref backend does not support Pixtral vision";
    return false;
  }
  bool encode_vision_images(
      std::span<const pixtral_vision::PreprocessedPixtralImage>,
      std::vector<float>&,
      double&,
      std::string& err) {
    err = "NemoChonk host-ref backend does not support Pixtral vision";
    return false;
  }

 private:
#endif

  NemoChonkInitOptions opts_{};
  NemoChonkArchConfig arch_{};
  bool initialized_ = false;
  bool model_loaded_ = false;
  int32_t n_gdp_layers_ = 0;
  int32_t n_dsa_layers_ = 0;
  int32_t n_trunk_dsa_layers_ = 0;
  int32_t n_mtp_dsa_layers_ = 0;
  int32_t n_dsa_idx_layers_ = 0;
  int32_t n_dsa_tq4_layers_ = 0;
  int32_t n_dsa_f16_layers_ = 0;
  int32_t n_trunk_dsa_tq4_layers_ = 0;
  int32_t n_trunk_dsa_f16_layers_ = 0;
  int32_t n_trunk_dsa_promoted_ = 0;
  bool blendq_idx_f16_ = false;
  bool blendq_mtp_f16_ = false;
  std::vector<uint8_t> dsa_layer_is_tq4_;
  std::vector<int32_t> dsa_pool_idx_;
  int32_t active_slot_ = 0;

  solospec::SoloSpecConfig solospec_config_{};
  std::vector<solospec::LoraLayerWeights> solospec_lora_host_;
  solospec::SoloSpecLiteTreeHead solospec_litetree_{};
  bool solospec_adapter_loaded_ = false;
  bool solospec_litetree_loaded_ = false;
  bool mtp_lora_loaded_ = false;
  bool mtp_override_loaded_ = false;
  std::vector<int32_t> mtp_draft_vocab_;
  bool mtp_draft_vocab_active_ = false;
  size_t draft_head_shadow_bytes_ = 0u;
};

}  // namespace kps::keel
