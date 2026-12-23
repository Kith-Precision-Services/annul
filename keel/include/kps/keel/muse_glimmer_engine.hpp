// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apache-2.0 Muse Glimmer 1.5 Engine (Catalyst-AQL + Host Reference).
//
// Direct /dev/kfd user-mode AQL execution (no ROCm/HIP/HSA at run time) with:
//   - Multi-shard BF16 Safetensors mmap + 16-thread on-load OCP MXFP4 SOA packing
//     (fusing Q+Gate+K+V -> qkvg and MLP Gate+Up -> mlp_gu) + Q8_0 SOA embed/lm_head
//   - Truly elastic multi-slot KV (std::deque<MuseSlotState>):
//       * 39 SWA-2048 ring layers: lazily allocated only when a slot is active (0 MiB idle)
//       * 13 Full-Attention NoPE layers: catalyst::KvBands stable-VA demand-backed 4K bands
//         (0 MiB idle -> 52 MiB/4K active -> 0 MiB on reset/eviction, up to 1M ctx)
//   - Hardware FP16 WMMA64 MXFP4 prefill/batch + 1-cycle v_perm_b32 M=1 GEMV
//   - Hardware FP16 WMMA 16:1 GQA FlashAttention fused with * sigmoid(attn_gate)
//   - SWA-safe prefix KV reuse + 29-hour idle TTL + memory-pressure early eviction
//   - Full C++20 host reference when ANNUL_HAS_CATALYST_AQL=0.

#pragma once

#include "kps/keel/muse_aql_kernels.hpp"
#include "kps/keel/muse_exl3_kernels.hpp"
#include "kps/keel/muse_fitq2_kernels.hpp"
#include "kps/keel/muse_glimmer_loader.hpp"
#include "kps/keel/muse_kv_pressure.hpp"
#include "kps/keel/muse_lm_head_shortlist.hpp"
#include "kps/keel/muse_tree_spec.hpp"
#include "kps/keel/slot_idle_ttl.hpp"
#include "kps/keel/turboquant_kv.hpp"
#include "kps/keel/vellum_solospec.hpp"

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
#include "kps/keel/catalyst_aql_runtime.hpp"
#include "kps/keel/catalyst_kv_bands.hpp"
#define ANNUL_MUSE_HAS_GPU 1
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
#include "kps/keel/catalyst_cuda_runtime.hpp"
#define ANNUL_MUSE_HAS_GPU 1
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
#include "kps/keel/catalyst_ze_runtime.hpp"
#define ANNUL_MUSE_HAS_GPU 1
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
#include "kps/keel/catalyst_metal_runtime.hpp"
#define ANNUL_MUSE_HAS_GPU 1
#else
#define ANNUL_MUSE_HAS_GPU 0
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_host.h>
#endif
#include <vector>

namespace kps::keel {

// Parse comma-separated layer indices and inclusive ranges (e.g. "48-51" or "48,49,50,51")
// into a boolean mask of size n_layers. Empty spec sets all 0u and succeeds.
[[nodiscard]] inline bool parse_muse_layer_spec(
    std::string_view spec,
    int32_t n_layers,
    std::vector<uint8_t>& out_mask,
    std::string& err) {
  out_mask.assign(static_cast<size_t>(std::max<int32_t>(0, n_layers)), 0u);
  auto trim = [](std::string_view sv) -> std::string_view {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
      sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
      sv.remove_suffix(1);
    }
    return sv;
  };
  spec = trim(spec);
  if (spec.empty()) return true;
  if (n_layers <= 0) {
    err = "parse_muse_layer_spec: invalid n_layers";
    return false;
  }
  auto parse_idx = [&](std::string_view sv, int32_t& out) -> bool {
    sv = trim(sv);
    if (sv.empty()) return false;
    int64_t val = 0;
    for (char ch : sv) {
      if (ch < '0' || ch > '9') return false;
      val = val * 10 + (ch - '0');
      if (val >= n_layers) return false;
    }
    out = static_cast<int32_t>(val);
    return true;
  };
  size_t pos = 0;
  while (pos <= spec.size()) {
    const size_t comma = spec.find(',', pos);
    const std::string_view tok = trim((comma == std::string_view::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos));
    if (tok.empty()) {
      err = "parse_muse_layer_spec: empty entry in layer spec";
      return false;
    }
    const size_t dash = tok.find('-');
    if (dash == std::string_view::npos) {
      int32_t idx = -1;
      if (!parse_idx(tok, idx)) {
        err = "parse_muse_layer_spec: invalid or out-of-range layer index: " + std::string(tok);
        return false;
      }
      out_mask[static_cast<size_t>(idx)] = 1u;
    } else {
      int32_t lo = -1, hi = -1;
      if (!parse_idx(tok.substr(0, dash), lo) || !parse_idx(tok.substr(dash + 1), hi) || lo > hi) {
        err = "parse_muse_layer_spec: invalid or out-of-range layer range: " + std::string(tok);
        return false;
      }
      for (int32_t l = lo; l <= hi; ++l) out_mask[static_cast<size_t>(l)] = 1u;
    }
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return true;
}

// Parse selective mixed-precision KV (BlendQ) specification.
// Modes (comma/semicolon-separated, lowercase):
//   "off" | "none" | ""  -> no promoted layers
//   "swa-f16" | "swa=f16" | "swa=fp16" -> promote all SWA layers to FP16
//   "global-early"       -> promote early full global layers {full_idx 0, 2} to FP16
//   "balanced"           -> swa-f16 + global-early
//   "full:<list>" | "full=<list>" -> promote specified full-layer indices/ranges (e.g. "full:0,2" or "swa=f16,full=0-2")
// Pass n_full_layers < 0 for syntax-only validation before model arch is loaded.
[[nodiscard]] inline bool parse_muse_kv_blendq_spec(
    std::string_view spec,
    int32_t n_full_layers,
    bool& out_swa_f16,
    std::vector<uint8_t>& out_full_hi_mask,
    std::string& err) {
  out_swa_f16 = false;
  out_full_hi_mask.assign(static_cast<size_t>(std::max<int32_t>(0, n_full_layers)), 0u);
  auto trim = [](std::string_view sv) -> std::string_view {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
      sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
      sv.remove_suffix(1);
    }
    return sv;
  };
  spec = trim(spec);
  if (spec.empty() || spec == "off" || spec == "none") return true;

  auto parse_full_item = [&](std::string_view item) -> bool {
    item = trim(item);
    if (item.empty()) {
      err = "invalid --kv-blendq: empty entry in full layer list";
      return false;
    }
    if (item == "all") {
      if (n_full_layers > 0) std::fill(out_full_hi_mask.begin(), out_full_hi_mask.end(), 1u);
      return true;
    }
    auto parse_one = [&](std::string_view s, int32_t& out) -> bool {
      s = trim(s);
      if (s.empty()) return false;
      int64_t val = 0;
      for (char ch : s) {
        if (ch < '0' || ch > '9') return false;
        val = val * 10 + (ch - '0');
        if (val > 4096) return false;
      }
      if (n_full_layers >= 0 && val >= n_full_layers) return false;
      out = static_cast<int32_t>(val);
      return true;
    };
    const size_t dash = item.find('-');
    if (dash == std::string_view::npos) {
      int32_t idx = -1;
      if (!parse_one(item, idx)) {
        err = "invalid --kv-blendq full layer index: " + std::string(item);
        return false;
      }
      if (n_full_layers >= 0) out_full_hi_mask[static_cast<size_t>(idx)] = 1u;
    } else {
      int32_t lo = -1, hi = -1;
      if (!parse_one(item.substr(0, dash), lo) || !parse_one(item.substr(dash + 1), hi) || lo > hi) {
        err = "invalid --kv-blendq full layer range: " + std::string(item);
        return false;
      }
      if (n_full_layers >= 0) {
        for (int32_t fi = lo; fi <= hi; ++fi) out_full_hi_mask[static_cast<size_t>(fi)] = 1u;
      }
    }
    return true;
  };
  auto mark_early = [&]() {
    if (n_full_layers > 0) out_full_hi_mask[0] = 1u;
    if (n_full_layers > 2) out_full_hi_mask[2] = 1u;
  };

  bool in_full_list = false;
  size_t pos = 0;
  while (pos <= spec.size()) {
    const size_t sep = spec.find_first_of(",;", pos);
    const std::string_view tok = trim((sep == std::string_view::npos) ? spec.substr(pos) : spec.substr(pos, sep - pos));
    if (tok.empty()) {
      err = "invalid --kv-blendq: empty entry";
      return false;
    }
    if (tok == "swa-f16" || tok == "swa=f16" || tok == "swa=fp16") {
      out_swa_f16 = true;
      in_full_list = false;
    } else if (tok == "global-early") {
      mark_early();
      in_full_list = false;
    } else if (tok == "balanced") {
      out_swa_f16 = true;
      mark_early();
      in_full_list = false;
    } else if (tok.starts_with("full:") || tok.starts_with("full=")) {
      if (!parse_full_item(tok.substr(5))) return false;
      in_full_list = true;
    } else if (in_full_list && (tok[0] >= '0' && tok[0] <= '9')) {
      if (!parse_full_item(tok)) return false;
    } else {
      err = "invalid --kv-blendq token: " + std::string(tok);
      return false;
    }
    if (sep == std::string_view::npos) break;
    pos = sep + 1;
  }
  return true;
}

enum class MuseWeightMode : uint8_t {
  Mxfp4 = 0,     // Default: OCP MXFP4 SOA for 52 transformer blocks + Q8_0 SOA embed/lm_head (~15.1 GiB)
  Bf16 = 1,      // Unquantized BF16 (for exact small/synthetic parity verification)
  Had128S4 = 2,  // AMUSE001 v2: Had128+g128 h75 MSE s4 + FP16 scale (~14.75 GiB, 0 prefill shadow)
  MixA = 3,      // Padded Sub-3 EXL3T16 + Q8_0/Q6_K + F32 Mix-A GGUF (~9.0-9.7 GiB, full DFlash-2)
};

struct MuseRuntimeLoraSpec {
  std::string path;
  float scale = 1.0f;
};

struct MuseRuntimeLoraInfo {
  std::string path;
  int32_t rank = 0;
  float alpha = 0.0f;
  float user_scale = 1.0f;
  float effective_scale = 1.0f;
  size_t sites = 0;
  std::string config_source;
};

enum class MuseRuntimeLoraProj : uint8_t {
  Q = 0,
  K = 1,
  V = 2,
  O = 3,
  AttnGate = 4,
  MlpGate = 5,
  MlpUp = 6,
  MlpDown = 7,
  Count = 8,
};

inline constexpr size_t kMuseRuntimeLoraProjCount = static_cast<size_t>(MuseRuntimeLoraProj::Count);

enum class MusePrefillQuantMode : uint8_t {
  Exact = 0,
  Had128Iu8G256 = 1,
  Had128Iu4G128 = 2,
};

enum class MusePrefillShadowMode : uint8_t {
  Auto = 0,
  Persistent = 1,
  Stream = 2,
};

struct MuseInitOptions {
  int32_t device_ordinal = 0;
  std::string ze_pci_bdf;
  int32_t max_ctx = 131072;
  int32_t max_batch = 512;
  bool auto_max_batch_uma = false; // Auto-promote max_batch -> 2048 ONLY on large UMA AQL hosts (>=40 GiB RAM), never discrete VRAM
  int32_t max_logit_rows = 0;      // 0 = auto (max(32, max_slots)); set >32 for linear verify >32
  int32_t max_slots = 4;
  int32_t slot_idle_ttl_s = kDefaultSlotIdleTtlS;
  int32_t swa_ring_cap = 0;        // 0 = auto (max(sliding_window + max_batch, 4096))
  bool elastic_kv = true;
  bool use_graphs = true;
  bool dflash_live_tail = false;
  bool profile_phases = false;
  size_t kv_pool_bytes = 0;        // >0: explicit shared resident KV byte cap across all slots
  int64_t kv_pool_tokens = 0;      // >0: explicit shared Full-KV token budget across all slots
  int32_t min_free_ram_mib = 8192; // Auto pool headroom MiB when elastic_kv && kv_pool_* == 0 (0 = off)
  std::string keep_bf16_o_proj;    // Optional layer spec (e.g. "48-51") whose o_proj stays BF16 under Mxfp4
  float mlp_sparse_keep = 1.0f;    // Opt-in B=1 exact-gate sparse MLP fraction (0, 1]; 1.0 = off
  float solospec_sparse_draft = 1.0f;  // Opt-in block-shared sparse MLP for SoloSpecDraft only (0, 1]; 1.0 = off
  int32_t solospec_refine_passes = 0;  // In-block soft-embedding refine passes (0 = 1-pass, 1 = 2-pass)
  int32_t solospec_refine_carry_k = 16; // Top-K tokens carried into soft embeddings per refine pass (1..32)
  int32_t solospec_tree_carry = -1;    // GPU tree cross-tick carry: -1=branch-guarded auto, 0=off, 1=always on
  std::vector<MuseRuntimeLoraSpec> runtime_loras;  // Optional zero-repack FP32 runtime LoRA overlays
  MuseWeightMode weight_mode = MuseWeightMode::Mxfp4;
  tq_kv::VellumKvQuantMode kv_quant = tq_kv::VellumKvQuantMode::FP16;
  std::string kv_blendq = "off";   // Selective mixed-precision KV: off|swa-f16|global-early|balanced|full:<list>
  MuseLmHeadShortlistMode lm_head_shortlist_mode = MuseLmHeadShortlistMode::Auto;
  int32_t lm_head_shortlist_k = kLmHeadDefaultShortlistK;
  int32_t lm_head_shortlist_k1 = kLmHeadDefaultShortlistK1;
  int32_t lm_head_shortlist_min_vocab = kLmHeadDefaultMinVocab;
  float lm_head_shortlist_margin_min = 0.0f;
  bool prefill_iu4 = false;
  MusePrefillQuantMode prefill_mode = MusePrefillQuantMode::Exact;
  MusePrefillShadowMode prefill_shadow = MusePrefillShadowMode::Auto;
  float prefill_iu4_clip = 0.90f;
  int32_t prefix_snapshots = 0;      // >0: copies of read prompts kept beside the slots, at most this many
  int32_t prefill_sparse_pages = 0;  // >0: NoPE 64-tok page-centroid top-K sparse full-attn prefill
  std::string hsaco_path;
  std::string mixa_gguf_path;
  bool exl3_fp16 = false;   // Force legacy FP16 WMMA / fdot2 on EXL3T16 (default: cb12_i8 IU8 WMMA + dot4_i8)
  std::string loop_sidecar_path;
  int32_t loop_passes = 0;  // 0 = sidecar default (or 1 when no loop sidecar)
};

struct MusePhaseTimings {
  double attn_ms = 0.0;
  double mlp_ms = 0.0;
  double lm_head_ms = 0.0;
  double total_ms = 0.0;
};

struct MuseMemoryStats {
  size_t weight_bytes = 0;
  size_t kv_reserved_bytes = 0;
  size_t kv_full_resident_bytes = 0;
  size_t kv_swa_resident_bytes = 0;
  size_t kv_dflash_resident_bytes = 0;
  size_t kv_snapshot_resident_bytes = 0;
  size_t kv_pool_limit_bytes = 0;
  size_t kv_pool_used_bytes = 0;
  int64_t kv_pool_tokens = 0;
  int64_t kv_pool_used_tokens = 0;
  int32_t active_slots = 0;
  int32_t total_slots = 0;
};

struct MuseSlotInfo {
  int32_t id = 0;
  bool active = false;
  int32_t pos = 0;
  size_t kv_full_resident_bytes = 0;
  size_t kv_swa_resident_bytes = 0;
  int64_t idle_s = 0;
};

// GPU uploads are row-major slabs, not the 32-node legacy tree ancestry table.
struct MuseSoftDraftScratch {
  static constexpr int32_t kMaxRows = 128;
  static constexpr int32_t Kmax = solospec::kMaxCarryTopK;
  int32_t tokens[kMaxRows * Kmax];
  float probabilities[kMaxRows * Kmax];
  int32_t counts[kMaxRows];

  static constexpr bool fits_tree(int32_t draft, int32_t verify, int32_t max_batch,
                                  int32_t sparse_rows) noexcept {
    return draft > 0 && draft <= kMaxRows && verify > 0 && verify <= muse_tree::kMuseMaxTreeNodes &&
           std::max(draft, verify) <= std::min(max_batch, sparse_rows);
  }

  static bool validate(std::span<const int32_t> soft_toks, std::span<const float> soft_probs,
                       std::span<const int32_t> soft_cnts, int32_t vocab_size, std::string& err) {
    if (soft_cnts.empty() || soft_cnts.size() > kMaxRows ||
        soft_toks.size() != soft_cnts.size() * Kmax || soft_probs.size() != soft_toks.size()) {
      err = "MuseGlimmerEngine: invalid soft-draft upload dimensions";
      return false;
    }
    for (size_t row = 0; row < soft_cnts.size(); ++row) {
      const int32_t cnt = soft_cnts[row];
      if (cnt < 1 || cnt > Kmax) {
        err = "MuseGlimmerEngine: soft-draft row " + std::to_string(row) + " has count " +
              std::to_string(cnt) + " outside [1, " + std::to_string(Kmax) + "]";
        return false;
      }
      for (int32_t k = 0; k < cnt; ++k) {
        const int32_t tid = soft_toks[row * static_cast<size_t>(Kmax) + static_cast<size_t>(k)];
        if (tid < 0 || tid >= vocab_size) {
          err = "MuseGlimmerEngine: soft-draft row " + std::to_string(row) + " entry " +
                std::to_string(k) + " has token id " + std::to_string(tid) +
                " outside vocabulary [0, " + std::to_string(vocab_size) + ")";
          return false;
        }
      }
    }
    return true;
  }
};

// The row's exclusive attention end belongs with its slot and position, not a tree bit mask.
struct MuseSlotMetaLayout {
  size_t v_offset, pos_offset, end_offset, bytes;
  constexpr MuseSlotMetaLayout(size_t layers, size_t rows, bool bidirectional)
      : v_offset(layers * rows * sizeof(uint64_t)),
        pos_offset(2u * v_offset),
        end_offset(pos_offset + rows * sizeof(int32_t)),
        bytes(end_offset + (bidirectional ? rows * sizeof(int32_t) : 0u)) {}
};
// Only entire chunks which will be overwritten before the first possible draft
// may be omitted. Keeping the physical ring (not just the visible window) also
// preserves prefix rewind, cloning and the original GEMM shape on retained rows.
inline constexpr int32_t muse_dflash_discard_rows(
    int32_t incoming, int32_t batch, int32_t ring, bool synced) noexcept {
  if (!synced || batch <= 0 || ring <= 0 || incoming <= ring) return 0;
  return ((incoming - ring) / batch) * batch;
}
class MuseGlimmerEngine {
 public:
  MuseGlimmerEngine() = default;
  ~MuseGlimmerEngine() { shutdown(); }

  MuseGlimmerEngine(const MuseGlimmerEngine&) = delete;
  MuseGlimmerEngine& operator=(const MuseGlimmerEngine&) = delete;

  [[nodiscard]] const MuseGlimmerArchConfig& arch() const noexcept { return arch_; }
  [[nodiscard]] const MuseInitOptions& opts() const noexcept { return opts_; }
  [[nodiscard]] bool use_tq4_kv() const noexcept {
    return opts_.kv_quant == tq_kv::VellumKvQuantMode::TQ4 &&
           arch_.head_dim == 128 &&
           arch_.n_kv_heads > 0 &&
           (arch_.n_heads / arch_.n_kv_heads) <= 16;
  }
  [[nodiscard]] bool swa_kv_tq4() const noexcept {
    return use_tq4_kv() && !blendq_swa_f16_;
  }
  [[nodiscard]] bool layer_kv_tq4(int32_t layer) const noexcept {
    if (layer >= 0 && static_cast<size_t>(layer) < layer_is_tq4_.size()) {
      return layer_is_tq4_[static_cast<size_t>(layer)] != 0u;
    }
    return use_tq4_kv();
  }
  [[nodiscard]] bool has_blendq() const noexcept {
    return blendq_swa_f16_ || n_full_hi_layers_ > 0;
  }
  [[nodiscard]] bool uses_mixed_kv() const noexcept {
    return !compact_tq4_layers_.empty() && !compact_f16_layers_.empty();
  }
  [[nodiscard]] bool has_any_tq4_kv() const noexcept {
    return model_loaded_ ? !compact_tq4_layers_.empty() : use_tq4_kv();
  }
  [[nodiscard]] bool has_any_fp16_kv() const noexcept {
    return model_loaded_ ? !compact_f16_layers_.empty() : !use_tq4_kv();
  }
  [[nodiscard]] int32_t n_full_lo_layers() const noexcept { return n_full_lo_layers_; }
  [[nodiscard]] int32_t n_full_hi_layers() const noexcept { return n_full_hi_layers_; }
  [[nodiscard]] std::string kv_blendq_summary() const {
    if (!has_blendq()) return "off";
    std::vector<int32_t> hi_fi;
    for (int32_t l = 0; l < static_cast<int32_t>(full_is_hi_.size()); ++l) {
      if (full_is_hi_[static_cast<size_t>(l)] != 0u) hi_fi.push_back(full_map_[static_cast<size_t>(l)]);
    }
    const bool is_early = (n_full_layers_ > 2 && hi_fi.size() == 2 && hi_fi[0] == 0 && hi_fi[1] == 2) ||
                          (n_full_layers_ > 0 && n_full_layers_ <= 2 && hi_fi.size() == 1 && hi_fi[0] == 0);
    if (blendq_swa_f16_ && is_early) return "balanced";
    if (!blendq_swa_f16_ && is_early) return "global-early";
    std::string out;
    if (blendq_swa_f16_) out = "swa-f16";
    if (!hi_fi.empty()) {
      if (!out.empty()) out.push_back(',');
      out += "full:";
      for (size_t i = 0; i < hi_fi.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += std::to_string(hi_fi[i]);
      }
    }
    return out;
  }
  [[nodiscard]] static bool parse_kv_blendq_spec(
      std::string_view spec,
      int32_t n_full_layers,
      bool& out_swa_f16,
      std::vector<uint8_t>& out_full_hi_mask,
      std::string& err) {
    return parse_muse_kv_blendq_spec(spec, n_full_layers, out_swa_f16, out_full_hi_mask, err);
  }
  [[nodiscard]] int32_t max_slots() const noexcept { return opts_.max_slots; }
  [[nodiscard]] int32_t slot_pos(int32_t slot_id = 0) const noexcept {
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) return 0;
    return slots_[static_cast<size_t>(slot_id)].pos;
  }
  [[nodiscard]] const std::vector<int32_t>& slot_tokens(int32_t slot_id = 0) const {
    static const std::vector<int32_t> kEmpty;
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) return kEmpty;
    return slots_[static_cast<size_t>(slot_id)].cached_tokens;
  }

  struct SparseLogitRow {
    const int32_t* ids = nullptr;
    const float* logits = nullptr;
    int32_t count = 0;
  };

  struct SparseLogitsBatch {
    int32_t n_rows = 0;
    int32_t id_stride = 0;
    std::vector<int32_t> ids;
    std::vector<float> logits;
    std::vector<int32_t> counts;
    void clear() noexcept {
      n_rows = 0;
      id_stride = 0;
      ids.clear();
      logits.clear();
      counts.clear();
    }
    [[nodiscard]] bool valid() const noexcept {
      return n_rows > 0 && id_stride > 0 &&
             counts.size() >= static_cast<size_t>(n_rows) &&
             ids.size() >= static_cast<size_t>(n_rows) * static_cast<size_t>(id_stride) &&
             logits.size() >= static_cast<size_t>(n_rows) * static_cast<size_t>(id_stride);
    }
    [[nodiscard]] SparseLogitRow row(int32_t m) const noexcept {
      const size_t off = static_cast<size_t>(m) * static_cast<size_t>(id_stride);
      return SparseLogitRow{ids.data() + off, logits.data() + off, counts[static_cast<size_t>(m)]};
    }
  };

  [[nodiscard]] bool lm_head_shortlist_active() const noexcept { return sl_ready_; }
  [[nodiscard]] int32_t lm_head_shortlist_k() const noexcept { return sl_k2_; }
  [[nodiscard]] int32_t max_batch() const noexcept { return opts_.max_batch; }
  [[nodiscard]] static int32_t resolve_auto_max_batch(
      int32_t requested_max_batch,
      bool auto_uma,
      bool is_discrete_gpu,
      size_t host_avail_ram_bytes) noexcept {
    if (auto_uma && !is_discrete_gpu && host_avail_ram_bytes >= (40ull << 30)) {
      return std::max<int32_t>(requested_max_batch, 2048);
    }
    return requested_max_batch;
  }
  [[nodiscard]] int32_t max_logit_rows() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return static_cast<int32_t>(logit_cap_);
#else
    return opts_.max_batch;
#endif
  }
  [[nodiscard]] int32_t lm_head_shortlist_max_sparse_rows() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return static_cast<int32_t>(sl_max_out_rows_);
#else
    return 0;
#endif
  }
  [[nodiscard]] size_t lm_head_shortlist_bytes() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return sl_weights_buf_.size + sl_scratch_buf_.size;
#else
    return 0u;
#endif
  }
  [[nodiscard]] bool last_lm_head_fell_back() const noexcept { return last_lm_head_fell_back_; }

  // Reads a single dequantized FP32 token embedding row for LiteTree bilinear rescoring.
  [[nodiscard]] bool read_token_embedding_f32(
      int32_t token_id, std::span<float> dst) const noexcept {
    const int32_t D = arch_.dim;
    if (!model_loaded_ || token_id < 0 || token_id >= arch_.vocab_size || D <= 0 ||
        static_cast<int32_t>(dst.size()) < D) {
      return false;
    }
#if ANNUL_MUSE_HAS_GPU
    if (!gpu_ready() || dev_embed_.va == 0 || token_id >= dev_embed_.rows ||
        dev_embed_.cols < D) {
      return false;
    }
    const size_t row = static_cast<size_t>(token_id);
    const int8_t* q_row = nullptr;
    const uint16_t* sc_row = nullptr;
    const uint16_t* b_row = nullptr;
#if (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA) || \
    (defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE)
    try {
      std::string err;
      auto d2h = [&](void* dst, uint64_t src_va, size_t n) -> bool {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
        return const_cast<catalyst_cuda::CudaRuntime*>(cuda_.get())->copy_d2h(
            dst, reinterpret_cast<const void*>(static_cast<uintptr_t>(src_va)), n, err);
#else
        return const_cast<catalyst_ze::ZeRuntime*>(ze_.get())->copy_d2h(
            dst, reinterpret_cast<const void*>(static_cast<uintptr_t>(src_va)), n, err);
#endif
      };
      thread_local std::vector<uint8_t> row_buf;
      if (dev_embed_.kind == DevMatKind::Q8Soa) {
        if (dev_embed_.sc_va == 0 || dev_embed_.sc_stride < ((D + 31) >> 5)) return false;
        const size_t q_bytes = static_cast<size_t>(D);
        const size_t sc_bytes = static_cast<size_t>(dev_embed_.sc_stride) * sizeof(uint16_t);
        const size_t sc_off = (q_bytes + 15u) & ~size_t{15u};
        row_buf.resize(sc_off + sc_bytes);
        if (!d2h(row_buf.data(), dev_embed_.va + row * q_bytes, q_bytes) ||
            !d2h(row_buf.data() + sc_off, dev_embed_.sc_va + row * sc_bytes, sc_bytes)) {
          return false;
        }
        q_row = reinterpret_cast<const int8_t*>(row_buf.data());
        sc_row = reinterpret_cast<const uint16_t*>(row_buf.data() + sc_off);
      } else if (dev_embed_.kind == DevMatKind::Bf16) {
        const size_t row_bytes = static_cast<size_t>(D) * sizeof(uint16_t);
        row_buf.resize(row_bytes);
        if (!d2h(row_buf.data(), dev_embed_.va + row * row_bytes, row_bytes)) {
          return false;
        }
        b_row = reinterpret_cast<const uint16_t*>(row_buf.data());
      } else {
        return false;
      }
    } catch (...) {
      return false;
    }
#else
    if (dev_embed_.kind == DevMatKind::Q8Soa) {
      if (dev_embed_.sc_va == 0 || dev_embed_.sc_stride < ((D + 31) >> 5)) return false;
      const size_t q_bytes = static_cast<size_t>(D);
      const size_t sc_bytes = static_cast<size_t>(dev_embed_.sc_stride) * sizeof(uint16_t);
      const uint8_t* q_ptr = weight_va_to_cpu_ptr(dev_embed_.va + row * q_bytes, q_bytes);
      const uint8_t* sc_ptr = weight_va_to_cpu_ptr(dev_embed_.sc_va + row * sc_bytes, sc_bytes);
      if (q_ptr && sc_ptr) {
        q_row = reinterpret_cast<const int8_t*>(q_ptr);
        sc_row = reinterpret_cast<const uint16_t*>(sc_ptr);
      } else {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
        thread_local std::vector<uint8_t> row_buf;
        const size_t sc_off = (q_bytes + 15u) & ~size_t{15u};
        row_buf.resize(sc_off + sc_bytes);
        std::string derr;
        auto* self = const_cast<MuseGlimmerEngine*>(this);
        if (!self->gpu_d2h_va(row_buf.data(), dev_embed_.va + row * q_bytes, q_bytes, derr) ||
            !self->gpu_d2h_va(row_buf.data() + sc_off, dev_embed_.sc_va + row * sc_bytes, sc_bytes, derr)) {
          return false;
        }
        q_row = reinterpret_cast<const int8_t*>(row_buf.data());
        sc_row = reinterpret_cast<const uint16_t*>(row_buf.data() + sc_off);
#else
        return false;
#endif
      }
    } else if (dev_embed_.kind == DevMatKind::Bf16) {
      const size_t row_bytes = static_cast<size_t>(D) * sizeof(uint16_t);
      const uint8_t* b_ptr = weight_va_to_cpu_ptr(dev_embed_.va + row * row_bytes, row_bytes);
      if (b_ptr) {
        b_row = reinterpret_cast<const uint16_t*>(b_ptr);
      } else {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
        thread_local std::vector<uint8_t> row_buf;
        row_buf.resize(row_bytes);
        std::string derr;
        auto* self = const_cast<MuseGlimmerEngine*>(this);
        if (!self->gpu_d2h_va(row_buf.data(), dev_embed_.va + row * row_bytes, row_bytes, derr)) {
          return false;
        }
        b_row = reinterpret_cast<const uint16_t*>(row_buf.data());
#else
        return false;
#endif
      }
    } else {
      return false;
    }
#endif
    if (q_row != nullptr) {
      for (int32_t c = 0; c < D; ++c) {
        dst[static_cast<size_t>(c)] =
            f16_to_f32_host(sc_row[c >> 5]) * static_cast<float>(q_row[c]);
      }
      return true;
    }
    for (int32_t c = 0; c < D; ++c) {
      dst[static_cast<size_t>(c)] = bf16_to_f32_host(b_row[c]);
    }
    return true;
#else
    if (!host_weights_.embed_tokens.valid() || token_id >= host_weights_.embed_tokens.rows() ||
        host_weights_.embed_tokens.cols() < D) {
      return false;
    }
    read_tensor_row_f32(
        host_weights_.embed_tokens, static_cast<size_t>(token_id), dst.data(),
        static_cast<size_t>(D));
    return true;
#endif
  }

  class ScopedExactLmHead {
   public:
    explicit ScopedExactLmHead(MuseGlimmerEngine& eng, bool enable = true) noexcept
        : eng_(enable ? &eng : nullptr) {
      if (eng_) ++eng_->force_exact_lm_head_depth_;
    }
    ~ScopedExactLmHead() noexcept {
      if (eng_ && eng_->force_exact_lm_head_depth_ > 0) --eng_->force_exact_lm_head_depth_;
    }
    ScopedExactLmHead(const ScopedExactLmHead&) = delete;
    ScopedExactLmHead& operator=(const ScopedExactLmHead&) = delete;
   private:
    MuseGlimmerEngine* eng_ = nullptr;
  };

  [[nodiscard]] MuseMemoryStats memory_stats() const noexcept {
    MuseMemoryStats st{};
    st.total_slots = static_cast<int32_t>(slots_.size());
    st.kv_pool_limit_bytes = kv_pool_limit_bytes_;
    st.kv_pool_tokens = kv_pool_tokens();
#if ANNUL_MUSE_HAS_GPU
    for (const auto& slab : weight_slabs_) st.weight_bytes += slab.size;
    st.weight_bytes += sl_weights_buf_.size + exl3_cb_buf_.size;
    for (const auto& s : slots_) {
      st.kv_reserved_bytes += slot_full_reserved_bytes(s);
      st.kv_full_resident_bytes += slot_full_resident_bytes(s);
      st.kv_swa_resident_bytes += s.swa_k_buf.size + s.swa_v_buf.size;
      st.kv_dflash_resident_bytes += s.df_ctx_k_buf.size + s.df_ctx_v_buf.size;
      st.kv_pool_used_bytes += slot_total_kv_resident_bytes(s);
      if (s.pos > 0 || slot_total_kv_resident_bytes(s) > 0) {
        ++st.active_slots;
      }
    }
    st.kv_pool_used_tokens = kv_pool_used_tokens();
#else
    for (const auto& s : slots_) {
      if (s.pos > 0) ++st.active_slots;
    }
#endif
    return st;
  }

  [[nodiscard]] size_t kv_pool_limit_bytes() const noexcept { return kv_pool_limit_bytes_; }
  [[nodiscard]] size_t kv_pool_bytes() const noexcept { return kv_pool_limit_bytes_; }
  // Reserve elastic KV backing for `slot_id` to grow by `extra_tokens` without disturbing active `peers`.
  bool reserve_slot_kv_for_step(
      int32_t slot_id,
      int32_t extra_tokens,
      std::span<const int32_t> peers,
      std::string& err) {
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) {
      err = "MuseGlimmerEngine: invalid slot_id";
      return false;
    }
    const int32_t need = std::min<int32_t>(
        opts_.max_ctx, slots_[static_cast<size_t>(slot_id)].pos + std::max(1, extra_tokens));
#if ANNUL_MUSE_HAS_GPU
    return ensure_slot_backed(slot_id, need, err, {.peers = peers});
#else
    (void)peers;
    (void)need;
    return true;
#endif
  }
  [[nodiscard]] size_t kv_resident_bytes() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    size_t tot = prefix_pool_bytes_;
    for (const auto& s : slots_) tot += slot_total_kv_resident_bytes(s);
    return tot;
#else
    return 0;
#endif
  }
  [[nodiscard]] double last_prefix_clone_ms() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return last_prefix_clone_ms_;
#else
    return 0.0;
#endif
  }
  [[nodiscard]] size_t prefix_pool_bytes() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return prefix_pool_bytes_;
#else
    return 0;
#endif
  }
  [[nodiscard]] size_t prefix_pool_count() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return prefix_pool_.size();
#else
    return 0;
#endif
  }
  [[nodiscard]] size_t full_kv_bytes_per_token() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return static_cast<size_t>(full_lo_geom_.n_layers) * 2u * full_lo_geom_.row_bytes +
           static_cast<size_t>(full_hi_geom_.n_layers) * 2u * full_hi_geom_.row_bytes;
#else
    return static_cast<size_t>(n_full_lo_layers_) * 2u * host_kv_row_bytes(use_tq4_kv()) +
           static_cast<size_t>(n_full_hi_layers_) * 2u * host_kv_row_bytes(false);
#endif
  }
  [[nodiscard]] static size_t compute_kv_pool_limit_bytes(
      size_t kv_pool_bytes,
      int64_t kv_pool_tokens,
      bool elastic_kv,
      int32_t min_free_ram_mib,
      int32_t max_slots,
      int32_t max_ctx,
      size_t per_tok_full_bytes,
      size_t per_slot_fixed_bytes,
      size_t avail_mem_bytes,
      bool is_discrete_gpu) noexcept {
    const size_t min_free =
        (min_free_ram_mib > 0) ? (static_cast<size_t>(min_free_ram_mib) << 20) : 0u;
    auto avail_budget = [&]() noexcept -> size_t {
      if (avail_mem_bytes > min_free) return avail_mem_bytes - min_free;
      if (avail_mem_bytes > 0u) return avail_mem_bytes / 2u;
      return 0u;
    };
    if (kv_pool_bytes > 0u) {
      return kv_pool_bytes;
    }
    if (kv_pool_tokens > 0 && per_tok_full_bytes > 0u) {
      const size_t slots = (max_slots > 0) ? static_cast<size_t>(max_slots) : 0u;
      const size_t desired =
          static_cast<size_t>(kv_pool_tokens) * per_tok_full_bytes +
          slots * per_slot_fixed_bytes;
      if (is_discrete_gpu && avail_mem_bytes > 0u && min_free_ram_mib > 0) {
        return std::min(desired, avail_budget());
      }
      return desired;
    }
    if (elastic_kv && min_free_ram_mib > 0 && max_slots > 1 && max_ctx >= 32768) {
      return avail_budget();
    }
    return 0u;
  }
  [[nodiscard]] static int64_t compute_kv_pool_tokens(
      size_t kv_pool_limit_bytes,
      size_t kv_pool_bytes_opt,
      int64_t kv_pool_tokens_opt,
      int32_t max_slots,
      size_t per_tok_full_bytes,
      size_t per_slot_fixed_bytes) noexcept {
    if (kv_pool_limit_bytes == 0u) return kv_pool_tokens_opt > 0 ? kv_pool_tokens_opt : 0;
    if (per_tok_full_bytes == 0u) {
      return (kv_pool_tokens_opt > 0 && kv_pool_bytes_opt == 0u) ? kv_pool_tokens_opt : 0;
    }
    const size_t slots = (max_slots > 0) ? static_cast<size_t>(max_slots) : 0u;
    const size_t fixed_res = slots * per_slot_fixed_bytes;
    if (kv_pool_limit_bytes <= fixed_res) return 0;
    const int64_t derived =
        static_cast<int64_t>((kv_pool_limit_bytes - fixed_res) / per_tok_full_bytes);
    if (kv_pool_tokens_opt > 0 && kv_pool_bytes_opt == 0u) {
      return std::min(kv_pool_tokens_opt, derived);
    }
    return derived;
  }
  [[nodiscard]] int64_t kv_pool_tokens() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return compute_kv_pool_tokens(
        kv_pool_limit_bytes_, opts_.kv_pool_bytes, opts_.kv_pool_tokens,
        opts_.max_slots, full_kv_bytes_per_token(), per_slot_fixed_kv_bytes());
#else
    if (kv_pool_limit_bytes_ == 0u) return opts_.kv_pool_tokens > 0 ? opts_.kv_pool_tokens : 0;
    if (opts_.kv_pool_tokens > 0 && opts_.kv_pool_bytes == 0u) return opts_.kv_pool_tokens;
    return 0;
#endif
  }
  [[nodiscard]] int64_t kv_pool_used_tokens() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    const size_t per_tok = full_kv_bytes_per_token();
    if (per_tok == 0u) return 0;
    size_t full_bytes = 0;
    for (const auto& s : slots_) full_bytes += slot_full_resident_bytes(s);
    return static_cast<int64_t>(full_bytes / per_tok);
#else
    int64_t tot = 0;
    for (const auto& s : slots_) tot += static_cast<int64_t>(s.pos);
    return tot;
#endif
  }
  [[nodiscard]] size_t estimate_slot_kv_bytes(int32_t n_tokens) const noexcept {
    if (n_tokens <= 0) return 0;
    const int32_t clamped = std::min(n_tokens, opts_.max_ctx);
#if ANNUL_MUSE_HAS_GPU
    size_t total = static_cast<size_t>(n_swa_layers_) * 2u * swa_kv_layer_bytes_;
    total += 2u * dflash2_kv_buffer_bytes();
    total += estimate_full_pool_bytes(full_lo_geom_, clamped);
    total += estimate_full_pool_bytes(full_hi_geom_, clamped);
    return total;
#else
    const size_t swa_toks = std::min<size_t>(static_cast<size_t>(clamped), static_cast<size_t>(host_swa_ring_cap_));
    const size_t swa_rb = host_kv_row_bytes(swa_kv_tq4());
    return static_cast<size_t>(n_swa_layers_) * swa_toks * 2u * swa_rb +
           static_cast<size_t>(clamped) * full_kv_bytes_per_token();
#endif
  }

  [[nodiscard]] static bool parse_layer_spec(
      std::string_view spec,
      int32_t n_layers,
      std::vector<uint8_t>& out_mask,
      std::string& err) {
    return parse_muse_layer_spec(spec, n_layers, out_mask, err);
  }

  [[nodiscard]] std::vector<MuseSlotInfo> slot_infos() const {
    std::vector<MuseSlotInfo> out;
    out.reserve(slots_.size());
    const auto now = std::chrono::steady_clock::now();
    for (int32_t i = 0; i < static_cast<int32_t>(slots_.size()); ++i) {
      const auto& s = slots_[static_cast<size_t>(i)];
      MuseSlotInfo info{};
      info.id = i;
      info.pos = s.pos;
#if ANNUL_MUSE_HAS_GPU
      info.kv_full_resident_bytes = slot_full_resident_bytes(s);
      info.kv_swa_resident_bytes = s.swa_k_buf.size + s.swa_v_buf.size +
                                   s.df_ctx_k_buf.size + s.df_ctx_v_buf.size;
      info.active = (s.pos > 0 || info.kv_full_resident_bytes > 0 || info.kv_swa_resident_bytes > 0);
#else
      info.active = (s.pos > 0);
#endif
      if (s.touched) {
        info.idle_s = std::chrono::duration_cast<std::chrono::seconds>(now - s.last_used).count();
      }
      out.push_back(info);
    }
    return out;
  }

  bool init(const MuseInitOptions& opts, std::string& err) {
    shutdown();
    opts_ = opts;
    if (opts_.max_slots < 1) opts_.max_slots = 1;
    if (opts_.max_batch < 1) opts_.max_batch = 1;
    if (opts_.max_ctx < 64) opts_.max_ctx = 64;
    if (!std::isfinite(opts_.mlp_sparse_keep) || opts_.mlp_sparse_keep <= 0.0f || opts_.mlp_sparse_keep > 1.0f) {
      err = "MuseGlimmerEngine: mlp_sparse_keep must be finite and in (0, 1]";
      return false;
    }
    if (!std::isfinite(opts_.solospec_sparse_draft) || opts_.solospec_sparse_draft <= 0.0f ||
        opts_.solospec_sparse_draft > 1.0f) {
      err = "MuseGlimmerEngine: solospec_sparse_draft must be finite and in (0, 1]";
      return false;
    }
    if (opts_.solospec_refine_passes < 0 || opts_.solospec_refine_passes > 4) {
      err = "MuseGlimmerEngine: solospec_refine_passes must be in [0, 4]";
      return false;
    }
    if (opts_.solospec_refine_carry_k < 1 || opts_.solospec_refine_carry_k > solospec::kMaxCarryTopK) {
      err = "MuseGlimmerEngine: solospec_refine_carry_k must be in [1, 32]";
      return false;
    }
    {
      bool dummy_swa = false;
      std::vector<uint8_t> dummy_hi;
      if (!parse_muse_kv_blendq_spec(opts_.kv_blendq, -1, dummy_swa, dummy_hi, err)) return false;
    }
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    catalyst::KfdRuntimeConfig rcfg{};
    rcfg.device_ordinal = static_cast<uint32_t>(std::max(0, opts_.device_ordinal));
    rcfg.queue_ring_packets = 4096u;
    rcfg.max_wait_total_ms = 180000u;
    kfd_ = std::make_unique<catalyst::KfdRuntime>(rcfg);
    if (!kfd_->init(err)) {
      kfd_.reset();
      return false;
    }
    opts_.max_batch = resolve_auto_max_batch(
        opts_.max_batch, opts_.auto_max_batch_uma, kfd_->is_discrete_vram(),
        query_host_avail_ram_bytes());
    if (opts_.hsaco_path.empty()) {
      err = "MuseInitOptions::hsaco_path is required for Catalyst-AQL";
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
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    cuda_ = std::make_unique<catalyst_cuda::CudaRuntime>();
    if (!cuda_->init(std::max(0, opts_.device_ordinal), err)) {
      cuda_.reset();
      return false;
    }
    if (opts_.hsaco_path.empty()) {
      err = "MuseInitOptions::hsaco_path (--cubin) is required for Catalyst-CUDA";
      shutdown();
      return false;
    }
    if (!cuda_->load_cubin_file(opts_.hsaco_path, cubin_, err)) {
      shutdown();
      return false;
    }
    if (!resolve_kernels(err)) {
      shutdown();
      return false;
    }
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    ze_ = std::make_unique<catalyst_ze::ZeRuntime>();
    catalyst_ze::ZeRuntimeOptions zopts{};
    zopts.pci_bdf = opts_.ze_pci_bdf;
    zopts.device_index = static_cast<uint32_t>(std::max(0, opts_.device_ordinal));
    if (!ze_->init(zopts, err)) {
      ze_.reset();
      return false;
    }
    if (opts_.hsaco_path.empty()) {
      err = "MuseInitOptions::hsaco_path (--zebin) is required for Catalyst-ZE";
      shutdown();
      return false;
    }
    if (!ze_->load_module_file(opts_.hsaco_path, ze_mod_, err)) {
      shutdown();
      return false;
    }
    if (!ze_->create_command_list(ze_burst_cl_, err)) {
      shutdown();
      return false;
    }
    if (!resolve_kernels(err)) {
      shutdown();
      return false;
    }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    metal_ = std::make_unique<catalyst_metal::MetalDevice>();
    if (!metal_->init(std::max(0, opts_.device_ordinal), err)) {
      metal_.reset();
      return false;
    }
    if (opts_.hsaco_path.empty()) {
      if (!metal_mod_.load_default_directory(*metal_, err)) {
        shutdown();
        return false;
      }
    } else {
      std::error_code ec;
      if (std::filesystem::is_directory(opts_.hsaco_path, ec)) {
        if (!metal_mod_.load_directory(*metal_, opts_.hsaco_path, err)) {
          shutdown();
          return false;
        }
      } else {
        if (!metal_mod_.load_metallib_file(*metal_, opts_.hsaco_path, err)) {
          shutdown();
          return false;
        }
      }
    }
    if (!resolve_kernels(err)) {
      shutdown();
      return false;
    }
#else
    (void)err;
#endif
    initialized_ = true;
    return true;
  }

  bool load_model_dir(const std::filesystem::path& model_dir, std::string& err) {
    if (!initialized_) {
      err = "MuseGlimmerEngine::init must be called before load_model_dir";
      return false;
    }
    gemma4::Gemma4MappedFile cfg_mf;
    if (!cfg_mf.open((model_dir / "config.json").string(), err)) return false;
    MuseGlimmerArchConfig arch{};
    if (!parse_muse_glimmer_config_json(
            std::string_view(reinterpret_cast<const char*>(cfg_mf.data()), cfg_mf.size()),
            arch, err)) {
      return false;
    }
#if ANNUL_MUSE_HAS_GPU
    if (opts_.weight_mode == MuseWeightMode::MixA || !opts_.mixa_gguf_path.empty()) {
      opts_.weight_mode = MuseWeightMode::MixA;
      if (!exl3_kernels_ready_ && !exl3i8_kernels_ready_ && !exl3_cb12i8_kernels_ready_ && !fitq2_kernels_ready_) {
        err = "MuseGlimmerEngine: GPU module missing Mix-A/FITQ2 kernels (k_muse_exl3_* / k_muse_fitq2_*)";
        return false;
      }
      const std::filesystem::path gguf_path = opts_.mixa_gguf_path.empty()
          ? (model_dir / "model.mixa.gguf")
          : std::filesystem::path(opts_.mixa_gguf_path);
      if (!load_mixa_gguf_aql(gguf_path, arch, err)) return false;
      return opts_.runtime_loras.empty() ? true : load_runtime_loras(opts_.runtime_loras, err);
    }
    if (opts_.weight_mode == MuseWeightMode::Had128S4) {
      if (!had128s4_kernels_ready_) {
        err = "MuseGlimmerEngine: GPU module missing Had128S4 kernels (k_muse_had128s4_*)";
        return false;
      }
    }
    const std::filesystem::path amuse_path =
        (opts_.weight_mode == MuseWeightMode::Had128S4)
            ? (model_dir / "muse_target_had128s4.amuse")
            : (model_dir / "muse_target.amuse");
    const bool want_amuse =
        (opts_.weight_mode == MuseWeightMode::Mxfp4 || opts_.weight_mode == MuseWeightMode::Had128S4) &&
        std::filesystem::is_regular_file(amuse_path);
    if (want_amuse) {
      bool use_amuse = true;
      if (!opts_.keep_bf16_o_proj.empty()) {
        std::vector<uint8_t> keep_mask;
        if (!parse_muse_layer_spec(opts_.keep_bf16_o_proj, arch.n_layers, keep_mask, err)) return false;
        const bool have_safetensors =
            std::filesystem::is_regular_file(model_dir / "model.safetensors") ||
            std::filesystem::is_regular_file(model_dir / "model.safetensors.index.json");
        if (!amuse_target_matches_bf16_o_proj(amuse_path, arch, opts_.weight_mode, keep_mask, use_amuse, err)) {
          return false;
        }
        if (!use_amuse && !have_safetensors) {
          err = "MuseGlimmerEngine: " + amuse_path.string() +
                " does not match requested keep_bf16_o_proj (" + opts_.keep_bf16_o_proj +
                ") and no Safetensors shards exist in " + model_dir.string();
          return false;
        }
      }
      if (use_amuse) {
        if (!load_target_amuse_aql(amuse_path, arch, err)) return false;
        return opts_.runtime_loras.empty() ? true : load_runtime_loras(opts_.runtime_loras, err);
      }
    }
#endif
    auto archive = std::make_unique<MuseSafetensorsArchive>();
    if (!archive->open_directory(model_dir, err)) return false;
    if (!load_from_archive(std::move(archive), arch, err)) return false;
    return opts_.runtime_loras.empty() ? true : load_runtime_loras(opts_.runtime_loras, err);
  }

  bool load_from_memory(
      std::span<const uint8_t> safetensors_blob,
      const MuseGlimmerArchConfig& arch,
      std::string& err) {
    if (!initialized_) {
      err = "MuseGlimmerEngine::init must be called before load_from_memory";
      return false;
    }
    auto archive = std::make_unique<MuseSafetensorsArchive>();
    if (!archive->add_memory_buffer(safetensors_blob, "memory.safetensors", err)) return false;
    if (!load_from_archive(std::move(archive), arch, err)) return false;
    return opts_.runtime_loras.empty() ? true : load_runtime_loras(opts_.runtime_loras, err);
  }

  [[nodiscard]] bool has_dflash2() const noexcept { return dflash2_loaded_; }
  [[nodiscard]] bool has_mlp_sparse() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return mlp_sparse_ready_;
#else
    return false;
#endif
  }
  [[nodiscard]] int32_t mlp_sparse_k() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return mlp_sparse_k_;
#else
    return 0;
#endif
  }
  [[nodiscard]] float mlp_sparse_keep() const noexcept { return opts_.mlp_sparse_keep; }
  [[nodiscard]] bool has_solospec_sparse_draft() const noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return draft_sparse_ready_;
#else
    return false;
#endif
  }
  [[nodiscard]] int32_t solospec_sparse_draft_k() const noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return draft_sparse_k_;
#else
    return 0;
#endif
  }
  [[nodiscard]] float solospec_sparse_draft() const noexcept { return opts_.solospec_sparse_draft; }
  [[nodiscard]] int32_t solospec_refine_passes() const noexcept { return opts_.solospec_refine_passes; }
  [[nodiscard]] int32_t solospec_refine_carry_k() const noexcept { return opts_.solospec_refine_carry_k; }
  [[nodiscard]] size_t mlp_sparse_shadow_bytes() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return mlp_sparse_bytes_;
#else
    return 0u;
#endif
  }
  [[nodiscard]] bool prefill_iu4_active() const noexcept {
#if defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    return prefill_iu4_ready_ || fitq2_ze_iu4_ready();
#elif ANNUL_MUSE_HAS_GPU
    return prefill_iu4_ready_;
#else
    return false;
#endif
  }
  [[nodiscard]] bool fitq2_native_iu4_ready() const noexcept {
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
    const bool req = (opts_.prefill_mode == MusePrefillQuantMode::Had128Iu4G128) || opts_.prefill_iu4;
    return req && fitq2_iu4_kernels_ready_ && !dev_layers_.empty() &&
           dev_layers_[0].is_mixa_split &&
           dev_layers_[0].mixa_q.kind == DevMatKind::Fitq2;
#else
    return false;
#endif
  }
  [[nodiscard]] bool prefill_fast_active() const noexcept {
#if defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    return prefill_iu4_ready_ || prefill_iu8_ready_ || fitq2_ze_iu4_ready();
#elif ANNUL_MUSE_HAS_GPU
    return prefill_iu4_ready_ || prefill_iu8_ready_ ||
           (opts_.weight_mode == MuseWeightMode::Had128S4 && had128s4_native_iu4_ready()) ||
           fitq2_native_iu4_ready();
#else
    return false;
#endif
  }
  [[nodiscard]] MusePrefillQuantMode active_prefill_mode() const noexcept {
#if defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    if (prefill_iu4_ready_ || fitq2_ze_iu4_ready()) {
      return MusePrefillQuantMode::Had128Iu4G128;
    }
    if (prefill_iu8_ready_) return MusePrefillQuantMode::Had128Iu8G256;
#elif ANNUL_MUSE_HAS_GPU
    if (prefill_iu4_ready_ ||
        (opts_.weight_mode == MuseWeightMode::Had128S4 && had128s4_native_iu4_ready()) ||
        fitq2_native_iu4_ready()) {
      return MusePrefillQuantMode::Had128Iu4G128;
    }
    if (prefill_iu8_ready_) return MusePrefillQuantMode::Had128Iu8G256;
#endif
    return MusePrefillQuantMode::Exact;
  }
  [[nodiscard]] size_t prefill_iu4_bytes() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return iu4_bytes_;
#else
    return 0u;
#endif
  }
  [[nodiscard]] size_t prefill_shadow_bytes() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return iu4_bytes_ + iu8_bytes_;
#else
    return 0u;
#endif
  }
  [[nodiscard]] bool prefill_shadow_streaming() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return prefill_shadow_stream_;
#else
    return false;
#endif
  }
  [[nodiscard]] const MuseDFlash2Config& dflash2_config() const noexcept { return df_cfg_; }

  // CPU-only offline MXFP4 + Q8_0 packer: converts 65 GB BF16 Safetensors into a self-contained
  // ~15.1 GiB directory (muse_target.amuse + optional assistant/muse_dflash2.amuse) that loads
  // bit-identically directly into GPU slabs across Catalyst-AQL, Catalyst-CUDA, and Catalyst-Metal.
  static bool pack_mxfp4_dir(
      const std::filesystem::path& model_dir,
      const std::filesystem::path& assistant_dir,
      const std::filesystem::path& out_dir,
      std::string& err,
      std::string_view keep_bf16_o_proj = {}) {
#if ANNUL_MUSE_HAS_GPU
    return pack_amuse_dir_impl(model_dir, assistant_dir, out_dir, MuseWeightMode::Mxfp4, err, keep_bf16_o_proj);
#else
    (void)model_dir; (void)assistant_dir; (void)out_dir; (void)keep_bf16_o_proj;
    err = "pack_mxfp4_dir requires a GPU-enabled build";
    return false;
#endif
  }

  // CPU-only offline AMUSE001 v2 (Had128+g128 h75 MSE s4 + FP16 scale) packer (~14.75 GiB,
  // zero prefill shadow, strictly lower MSE than MXFP4).
  static bool pack_had128s4_dir(
      const std::filesystem::path& model_dir,
      const std::filesystem::path& assistant_dir,
      const std::filesystem::path& out_dir,
      std::string& err,
      std::string_view keep_bf16_o_proj = {}) {
#if ANNUL_MUSE_HAS_GPU
    return pack_amuse_dir_impl(model_dir, assistant_dir, out_dir, MuseWeightMode::Had128S4, err, keep_bf16_o_proj);
#else
    (void)model_dir; (void)assistant_dir; (void)out_dir; (void)keep_bf16_o_proj;
    err = "pack_had128s4_dir requires a GPU-enabled build";
    return false;
#endif
  }

  // Normalized orthogonal in-place signed FWHT-128 (composes tq_kv::fwht128_host;
  // matches tq_kv::dev_fwht128_wave32_contig bit-for-bit).
  static void fwht128_inplace_host(float* x, bool inverse = false) noexcept {
    tq_kv::fwht128_host(x, inverse);
  }

  // Single-quant Had128+g128 h75 MSE s4 packer (19-step alpha search [0.55..1.00], FP16 scale).
  static void quant_row_had128_s4_h75(
      const float* src,
      size_t cols,
      uint8_t* dst_q4,
      uint16_t* dst_sc) noexcept {
    const size_t n_grp = cols / 128u;
    float buf[128];
    for (size_t g = 0; g < n_grp; ++g) {
      std::memcpy(buf, src + g * 128u, 128u * sizeof(float));
      fwht128_inplace_host(buf);
      float amax = 0.0f;
      for (size_t i = 0; i < 128u; ++i) amax = std::max(amax, std::fabs(buf[i]));
      uint8_t* qout = dst_q4 + g * 64u;
      if (amax <= 0.0f) {
        dst_sc[g] = 0u;
        std::memset(qout, 0, 64u);
        continue;
      }
      float best_err = 1e30f;
      uint16_t best_h = 0u;
      float best_d = 0.0f;
      for (int it = 0; it < 19; ++it) {
        const float alpha = 0.55f + 0.45f * static_cast<float>(it) / 18.0f;
        const uint16_t dh = f32_to_f16_host((amax * alpha) * (1.0f / 7.5f));
        const float d = f16_to_f32_host(dh);
        if (d <= 0.0f) continue;
        const float inv = 1.0f / d;
        float mse = 0.0f;
        for (size_t i = 0; i < 128u; ++i) {
          const int32_t q = std::clamp(static_cast<int32_t>(std::floor(buf[i] * inv)), -8, 7);
          const float e = buf[i] - (static_cast<float>(q) + 0.5f) * d;
          mse += e * e;
        }
        if (mse < best_err) {
          best_err = mse;
          best_h = dh;
          best_d = d;
        }
      }
      dst_sc[g] = best_h;
      const float inv = (best_d > 0.0f) ? (1.0f / best_d) : 0.0f;
      for (size_t i = 0; i < 64u; ++i) {
        const int32_t q0 = std::clamp(static_cast<int32_t>(std::floor(buf[2 * i + 0] * inv)), -8, 7);
        const int32_t q1 = std::clamp(static_cast<int32_t>(std::floor(buf[2 * i + 1] * inv)), -8, 7);
        qout[i] = static_cast<uint8_t>((static_cast<uint32_t>(q0) & 0xFu) |
                                       ((static_cast<uint32_t>(q1) & 0xFu) << 4u));
      }
    }
  }

  // Exact inverse of quant_row_had128_s4_h75 (orthogonal FWHT-128 is self-inverse).
  static void dequant_had128_s4_h75_row(
      const uint8_t* src_q4,
      const uint16_t* src_sc,
      size_t cols,
      float* dst) noexcept {
    const size_t n_grp = cols / 128u;
    for (size_t g = 0; g < n_grp; ++g) {
      const float d = f16_to_f32_host(src_sc[g]);
      const uint8_t* qin = src_q4 + g * 64u;
      float* out = dst + g * 128u;
      for (size_t i = 0; i < 64u; ++i) {
        const int32_t n0 = static_cast<int32_t>(qin[i] & 0xFu);
        const int32_t n1 = static_cast<int32_t>((qin[i] >> 4u) & 0xFu);
        const int32_t q0 = (n0 & 8) ? (n0 - 16) : n0;
        const int32_t q1 = (n1 & 8) ? (n1 - 16) : n1;
        out[2 * i + 0] = (static_cast<float>(q0) + 0.5f) * d;
        out[2 * i + 1] = (static_cast<float>(q1) + 0.5f) * d;
      }
      fwht128_inplace_host(out, /*inverse=*/true);
    }
  }

  bool load_dflash2_dir(const std::filesystem::path& assistant_dir, std::string& err) {
    if (!model_loaded_) {
      err = "MuseGlimmerEngine::load_model_dir must be called before load_dflash2_dir";
      return false;
    }
    gemma4::Gemma4MappedFile cfg_mf;
    if (!cfg_mf.open((assistant_dir / "config.json").string(), err)) return false;
    MuseDFlash2Config dcfg{};
    if (!parse_muse_dflash2_config_json(
            std::string_view(reinterpret_cast<const char*>(cfg_mf.data()), cfg_mf.size()),
            dcfg, err)) {
      return false;
    }
#if ANNUL_MUSE_HAS_GPU
    const std::filesystem::path df_amuse_path = assistant_dir / "muse_dflash2.amuse";
    if ((opts_.weight_mode == MuseWeightMode::Mxfp4 || opts_.weight_mode == MuseWeightMode::Had128S4 ||
         opts_.weight_mode == MuseWeightMode::MixA) &&
        std::filesystem::is_regular_file(df_amuse_path)) {
      return load_dflash2_amuse_aql(df_amuse_path, dcfg, err);
    }
#endif
    auto archive = std::make_unique<MuseSafetensorsArchive>();
    if (!archive->open_directory(assistant_dir, err)) return false;
    MuseDFlash2Weights dw{};
    if (!MuseGlimmerLoader::bind_dflash2(*archive, dcfg, dw, err)) return false;
#if ANNUL_MUSE_HAS_GPU
    df_cfg_ = dcfg;
    if (!upload_dflash2_weights_aql(dw, *archive, err)) return false;
    if (!alloc_dflash2_scratch_aql(err)) return false;
    dflash2_loaded_ = true;
    reconcile_kv_pool_limit_after_dflash2();
    return true;
#else
    (void)dw;
    err = "DFlash-2 assistant requires Catalyst-AQL, Catalyst-CUDA, or Catalyst-Metal backend";
    return false;
#endif
  }

  struct DFlash2StepResult {
    std::vector<int32_t> committed_tokens;  // accepted draft tokens + 1 bonus token (1..block_size)
    int32_t next_anchor = 0;                // exact target token for next step (= committed_tokens.back())
    int32_t n_drafted = 0;
    int32_t n_accepted = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
  };

  // Run one DFlash-2 speculative draft + parallel target verify step on `slot_id`.
  // 100% deterministic greedy parity with ordinary M=1 decode!
  // `anchor_tok` is the exact verified token sitting at position `slot.pos` (not yet in target KV).
  bool dflash2_decode_step(
      int32_t slot_id,
      int32_t anchor_tok,
      int32_t n_draft_override,  // 0 = use block_size - 1 (15)
      DFlash2StepResult& out,
      std::string& err) {
#if ANNUL_MUSE_HAS_GPU
    if (!dflash2_loaded_) {
      err = "MuseGlimmerEngine: DFlash-2 assistant not loaded";
      return false;
    }
    if (!dflash2_may_draft(slot_id, err)) return false;
    return run_dflash2_step_aql(slot_id, anchor_tok, n_draft_override, out, err);
#else
    (void)slot_id; (void)anchor_tok; (void)n_draft_override; (void)out;
    err = "DFlash-2 requires Catalyst-AQL, Catalyst-CUDA, or Catalyst-Metal";
    return false;
#endif
  }

  void set_slot_in_use(int32_t slot_id, bool in_use) noexcept {
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) return;
    auto& s = slots_[static_cast<size_t>(slot_id)];
    s.in_use = in_use;
    if (in_use) {
      touch_slot_state(s, /*set_touched=*/false);
    }
  }

  [[nodiscard]] bool slot_in_use(int32_t slot_id) const noexcept {
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) return false;
    return slots_[static_cast<size_t>(slot_id)].in_use;
  }

  [[nodiscard]] bool slot_dflash2_synced(int32_t slot_id) const noexcept {
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) return false;
#if ANNUL_MUSE_HAS_GPU
    const auto& s = slots_[static_cast<size_t>(slot_id)];
    return dflash2_loaded_ && s.df_ctx_pos == s.pos && dflash2_window_whole(s, s.pos);
#else
    return false;
#endif
  }

  void reset_slot(int32_t slot_id = 0) {
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) return;
    auto& s = slots_[static_cast<size_t>(slot_id)];
    s.pos = 0;
    s.max_written_pos = 0;
    s.swa_from = 0;
    s.cached_tokens.clear();
    s.touched = false;
    s.last_used = {};
    s.last_used_seq = 0;
    s.last_lv_tap_row_off = -1;
#if ANNUL_MUSE_HAS_GPU
    s.ss_tree_carry.clear();
    s.ss_tree_carry_pos = -1;
    s.ss_tree_carry_acc = 0;
    ++s.kv_generation;
    s.df_ctx_pos = 0;
    s.df_from = 0;
    if (s.ss_last_tap.size > 0) {
      std::string zerr;
      (void)gpu_zero(s.ss_last_tap, zerr);
    }
    if (opts_.elastic_kv) {
      reset_slot_full_pool(s.full_lo, full_lo_geom_);
      reset_slot_full_pool(s.full_hi, full_hi_geom_);
      gpu_free(s.swa_k_buf);
      gpu_free(s.swa_v_buf);
      gpu_free(s.full_k_centroids_buf);
      gpu_free(s.df_ctx_k_buf);
      gpu_free(s.df_ctx_v_buf);
    } else {
      std::string zerr;
      (void)gpu_zero(s.swa_k_buf, zerr);
      (void)gpu_zero(s.swa_v_buf, zerr);
      (void)gpu_zero(s.full_lo.k_buf, zerr);
      (void)gpu_zero(s.full_lo.v_buf, zerr);
      (void)gpu_zero(s.full_hi.k_buf, zerr);
      (void)gpu_zero(s.full_hi.v_buf, zerr);
      (void)gpu_zero(s.df_ctx_k_buf, zerr);
      (void)gpu_zero(s.df_ctx_v_buf, zerr);
    }
#else
    for (auto& v : s.host_k) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : s.host_v) std::fill(v.begin(), v.end(), 0.0f);
    std::fill(s.host_ss_last_tap.begin(), s.host_ss_last_tap.end(), 0.0f);
#endif
  }

  void reset_all_slots() {
#if ANNUL_MUSE_HAS_GPU
    clear_prefix_pool();
#endif
    for (int32_t i = 0; i < static_cast<int32_t>(slots_.size()); ++i) {
      reset_slot(i);
    }
  }

  [[nodiscard]] const char* backend_name() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return "catalyst-aql";
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    return "catalyst-cuda";
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    return "catalyst-ze";
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return "catalyst-metal";
#else
    return "host-ref";
#endif
  }

  struct SlotSnapshot {
    int32_t id = 0;
    int32_t pos = 0;
    size_t kv_resident_bytes = 0;
    int64_t idle_s = 0;
    bool in_use = false;
    bool touched = false;
    std::chrono::steady_clock::time_point last_used{};
    uint64_t last_used_seq = 0;
  };

  [[nodiscard]] std::vector<SlotSnapshot> slot_snapshots() const {
    const auto now = std::chrono::steady_clock::now();
    std::vector<SlotSnapshot> out;
    out.reserve(slots_.size());
    for (int32_t i = 0; i < static_cast<int32_t>(slots_.size()); ++i) {
      const auto& s = slots_[static_cast<size_t>(i)];
      SlotSnapshot snap{};
      snap.id = i;
      snap.pos = s.pos;
      snap.in_use = s.in_use;
      snap.touched = s.touched;
      snap.last_used = s.last_used;
      snap.last_used_seq = s.last_used_seq;
      snap.idle_s = s.touched
          ? std::chrono::duration_cast<std::chrono::seconds>(now - s.last_used).count()
          : 0;
#if ANNUL_MUSE_HAS_GPU
      snap.kv_resident_bytes = slot_total_kv_resident_bytes(s);
#endif
      out.push_back(snap);
    }
    return out;
  }

  // Evict the oldest idle touched slot (excluding `exclude_slot`). Returns true if one was evicted.
  bool evict_lru_slot(int32_t exclude_slot = -1) {
#if ANNUL_MUSE_HAS_GPU
    if (evict_one_prefix_snapshot()) return true;  // a copy goes before any slot's own page
#endif
    int32_t victim = -1;
    std::chrono::steady_clock::time_point oldest{};
    for (int32_t i = 0; i < static_cast<int32_t>(slots_.size()); ++i) {
      if (i == exclude_slot) continue;
      const auto& s = slots_[static_cast<size_t>(i)];
      if (s.in_use || !s.touched) continue;
      if (victim < 0 || s.last_used < oldest) {
        victim = i;
        oldest = s.last_used;
      }
    }
    if (victim < 0) return false;
    reset_slot(victim);
    return true;
  }

  bool evict_lru_idle_slot(int32_t exclude_slot = -1) { return evict_lru_slot(exclude_slot); }

  // Reclaim slots idle longer than opts_.slot_idle_ttl_s (returns number evicted).
  int32_t evict_idle_slots(int32_t ttl_override_s = -1) {
    const int32_t ttl = (ttl_override_s >= 0) ? ttl_override_s : opts_.slot_idle_ttl_s;
    if (ttl <= 0) return 0;
    const auto now = std::chrono::steady_clock::now();
    int32_t evicted = 0;
    for (int32_t i = 0; i < static_cast<int32_t>(slots_.size()); ++i) {
      auto& s = slots_[static_cast<size_t>(i)];
      if (s.in_use || !s.touched) continue;
      if (std::chrono::duration_cast<std::chrono::seconds>(now - s.last_used).count() >= ttl) {
        reset_slot(i);
        ++evicted;
      }
    }
    return evicted;
  }

  // Takes the last `n` rows a step just wrote back off a page. The rings keep the window behind them: a step writes
  // far fewer rows than a ring holds past its window. False when the page does not hold them: it is out of step.
  [[nodiscard]] bool rewind_slot(int32_t slot_id, int32_t n) noexcept {
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) return false;
    auto& s = slots_[static_cast<size_t>(slot_id)];
    if (n < 0 || n > s.pos || static_cast<size_t>(s.pos) != s.cached_tokens.size()) return false;
    s.pos -= n;
    s.cached_tokens.resize(static_cast<size_t>(s.pos));
#if ANNUL_MUSE_HAS_GPU
    s.df_ctx_pos = std::min(s.df_ctx_pos, s.pos);
#endif
    return true;
  }

  // Rows [end - window, end) were all written for this page, when its unbroken history begins at `from`.
  [[nodiscard]] static bool window_whole(int32_t from, int32_t end, int32_t window) noexcept {
    return from == 0 || (window > 0 && end - from >= window);
  }

  // What a slot's page can keep of `tokens`, SWA-safe: never a prefix whose window the ring has overwritten.
  // What becomes of the assistant there: its rows run unbroken to that point too; or it starts a window there; or it
  // stopped earlier and waits, while the page can still step back to it.
  enum class Drafter : uint8_t { Rides, Starts, Waits };
  struct PageReuse {
    int32_t tokens = 0;
    Drafter drafter = Drafter::Starts;
  };

  // The assistant's history can end behind the target's, since a plain batch does not feed it. For a request that
  // may draft, the page then steps back as little as makes the assistant whole: to where it stopped, or a window
  // before the prompt's end, so that this read rebuilds it. Where the rings no longer reach that far, or the request
  // cannot draft, the target's own page is kept, and the assistant rebuilds from the tokens that follow.
  [[nodiscard]] PageReuse page_reuse(int32_t slot_id, std::span<const int32_t> tokens,
                                     bool may_draft = true) const noexcept {
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) return {};
    const auto& s = slots_[static_cast<size_t>(slot_id)];
    const auto& cached = s.cached_tokens;
    if (cached.empty() || tokens.empty()) return {};
    const size_t lim = std::min(cached.size(), tokens.size());
    size_t common = 0;
    while (common < lim && cached[common] == tokens[common]) ++common;
    // Leave at least 1 token to run forward and produce next-token logits!
    if (common == tokens.size() && common > 0) --common;
    if (common == 0) return {};
    // Exact SWA ring-buffer overwrite check:
    // Positions in [win_lo .. keep) sit at ring slots p % C and are overwritten only if
    // writing up to L = max(cached.size(), max_written_pos) wraps past win_lo + C.
    const size_t L = std::max(cached.size(), static_cast<size_t>(std::max(0, s.max_written_pos)));
    const auto ring_holds = [&](size_t keep, size_t W, size_t C, int32_t from) -> bool {
      if (W == 0) return true;
      const size_t win_lo = std::max((keep > W) ? (keep - W) : 0u, static_cast<size_t>(from));
      return win_lo < keep && (L - win_lo) <= C;
    };
    const auto ring_intact = [&](size_t keep, size_t W, size_t C, int32_t from) -> bool {
      return window_whole(from, static_cast<int32_t>(keep), static_cast<int32_t>(W)) && ring_holds(keep, W, C, from);
    };
    const size_t tgt_w = static_cast<size_t>(arch_.sliding_window);
    const size_t tgt_c =
#if ANNUL_MUSE_HAS_GPU
        (swa_ring_cap_ > 0) ? static_cast<size_t>(swa_ring_cap_) : tgt_w;
#else
        tgt_w;
#endif
#if ANNUL_MUSE_HAS_GPU
    if (dflash2_loaded_) {
      const size_t df_w = static_cast<size_t>(std::max(0, df_cfg_.sliding_window));
      const size_t df_c = (df_swa_ring_cap_ > 0) ? static_cast<size_t>(df_swa_ring_cap_) : df_w;
      const size_t fed = static_cast<size_t>(std::max(0, s.df_ctx_pos));
      const bool unbroken = fed >= common && ring_holds(common, df_w, df_c, s.df_from);
      const bool whole_after =
          unbroken && window_whole(s.df_from, static_cast<int32_t>(tokens.size()), df_cfg_.sliding_window);
      if (may_draft && !whole_after) {
        const size_t fed_to = std::min(common, fed);
        const size_t window_back = std::min(common, tokens.size() - std::min(tokens.size(), df_w));
        if (fed_to >= window_back && ring_intact(fed_to, tgt_w, tgt_c, s.swa_from) &&
            ring_intact(fed_to, df_w, df_c, s.df_from)) {
          return {static_cast<int32_t>(fed_to), Drafter::Rides};
        }
        if (df_w > 0 && (window_back == 0 || ring_intact(window_back, tgt_w, tgt_c, s.swa_from))) {
          return {static_cast<int32_t>(window_back), Drafter::Starts};
        }
      }
      if (!ring_intact(common, tgt_w, tgt_c, s.swa_from)) return {};
      return {static_cast<int32_t>(common), unbroken ? Drafter::Rides : fed < common ? Drafter::Waits : Drafter::Starts};
    }
#endif
    if (!ring_intact(common, tgt_w, tgt_c, s.swa_from)) return {};
    return {static_cast<int32_t>(common), Drafter::Starts};
  }

  [[nodiscard]] int32_t reusable_prefix_len(int32_t slot_id, std::span<const int32_t> tokens,
                                            bool may_draft = true) const noexcept {
    return page_reuse(slot_id, tokens, may_draft).tokens;
  }

  void shutdown() {
#if ANNUL_MUSE_HAS_GPU
    if (gpu_ready()) {
      clear_graph_cache();
      clear_prefix_pool();
      for (auto& s : slots_) {
        slot_shutdown_full_pool(s.full_lo);
        slot_shutdown_full_pool(s.full_hi);
        gpu_free(s.full_lo.k_buf);
        gpu_free(s.full_lo.v_buf);
        gpu_free(s.full_hi.k_buf);
        gpu_free(s.full_hi.v_buf);
        gpu_free(s.swa_k_buf);
        gpu_free(s.swa_v_buf);
        gpu_free(s.full_k_centroids_buf);
        gpu_free(s.df_ctx_k_buf);
        gpu_free(s.df_ctx_v_buf);
        gpu_free(s.ss_last_tap);
      }
      slots_.clear();
      for (auto& sl : weight_slabs_) gpu_free(sl);
      weight_slabs_.clear();
#if ANNUL_MUSE_HAS_GPU
      for (auto& sl : mlp_down_t_slabs_) gpu_free(sl);
      mlp_down_t_slabs_.clear();
      gpu_free(mlp_sparse_buf_);
      mlp_sparse_ready_ = false;
      mlp_sparse_k_ = 0;
      draft_sparse_ready_ = false;
      draft_sparse_k_ = 0;
      mlp_sparse_bytes_ = 0u;
#endif
      for (auto& sl : iu4_slabs_) gpu_free(sl);
      iu4_slabs_.clear();
      prefill_iu4_ready_ = false;
      prefill_iu8_ready_ = false;
      prefill_shadow_stream_ = false;
      stream_q_va_ = 0u;
      stream_d_va_ = 0u;
      iu4_bytes_ = 0u;
      iu8_bytes_ = 0u;
      gpu_free(solospec_slab_);
      gpu_free(solospec_tf_slab_);
      gpu_free(ss_tf_scratch_);
      free_solospec_litetree_gpu();
      gpu_free(tc_tap_buf_);
      tc_active_ = nullptr;
      dev_tf_ = DevTailFusion{};
      solospec_dev_layers_.clear();
      solospec_loaded_ = false;
      solospec_tail_fusion_loaded_ = false;
      ss_tap_index_.clear();
      solospec_active_layers_.clear();
      gpu_free(runtime_lora_slab_);
      runtime_lora_dev_layers_.clear();
      gpu_free(loop_weight_slab_);
      gpu_free(loop_scratch_buf_);
      dev_loop_layers_.clear();
      visits_.clear();
      loop_sidecar_loaded_ = false;
      loop_start_ = 0;
      loop_end_ = 0;
      loop_passes_ = 1;
      loop_rank_ = 0;
      n_kv_visits_ = 0;
      gpu_free(scratch_buf_);
      gpu_free(logits_buf_);
      gpu_free(kernarg_buf_);
      gpu_free(slot_meta_buf_);
      gpu_free(graph_meta_buf_);
      gpu_free(df_tap_buf_);
      gpu_free(df_tap_compact_buf_);
      gpu_free(df_layer_kptrs_buf_);
      gpu_free(df_layer_vptrs_buf_);
      gpu_free(df_scratch_buf_);
      gpu_free(df_sel_pred_dev_);
      gpu_free(df_sel_succ_dev_);
      gpu_free(sl_weights_buf_);
      gpu_free(sl_scratch_buf_);
      gpu_free(exl3_cb_buf_);
      gpu_free(exl3_scratch_buf_);
      gpu_free(vram_stage_buf_);
      sl_ready_ = false;
      dflash2_loaded_ = false;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      kfd_->unload_hsaco(hsaco_);
      kfd_->shutdown();
      kfd_.reset();
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      cuda_->unload_module(cubin_);
      cuda_->shutdown();
      cuda_.reset();
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
      ze_->destroy_command_list(ze_burst_cl_);
      ze_->destroy_module(ze_mod_);
      ze_->shutdown();
      ze_.reset();
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      metal_mod_.unload();
      metal_->shutdown();
      metal_.reset();
#endif
    }
#else
    slots_.clear();
    host_ss_tap_scratch_.clear();
    solospec_tail_fusion_loaded_ = false;
    ss_tap_index_.clear();
    host_archive_.reset();
#endif
    model_loaded_ = false;
    initialized_ = false;
    runtime_lora_layers_.clear();
    runtime_lora_infos_.clear();
    runtime_lora_loaded_ = false;
    runtime_lora_generation_ = 0;
  }

  // Prefill (or continue) a single slot with `tokens`, returning next greedy token + optional logits.
  bool prefill_slot(
      int32_t slot_id,
      std::span<const int32_t> tokens,
      int32_t& out_next_tok,
      std::vector<float>* out_last_logits,
      std::string& err) {
    return prefill_impl(slot_id, tokens, out_next_tok, out_last_logits, nullptr, err);
  }

 private:
  bool prefill_impl(int32_t slot_id, std::span<const int32_t> tokens, int32_t& out_next_tok,
                    std::vector<float>* out_last_logits, SparseLogitsBatch* sparse, std::string& err) {
    if (!model_loaded_) {
      err = "MuseGlimmerEngine: model not loaded";
      return false;
    }
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) {
      err = "MuseGlimmerEngine: invalid slot_id";
      return false;
    }
    if (tokens.empty()) {
      err = "MuseGlimmerEngine: prefill requires at least 1 token";
      return false;
    }
    auto& s = slots_[static_cast<size_t>(slot_id)];
    if (s.pos < 0 || s.pos > opts_.max_ctx || tokens.size() > static_cast<size_t>(opts_.max_ctx - s.pos)) {
      err = "MuseGlimmerEngine: context length exceeded max_ctx";
      return false;
    }
    const int32_t N = static_cast<int32_t>(tokens.size());
#if ANNUL_MUSE_HAS_GPU
    const int32_t discard = muse_dflash_discard_rows(N, opts_.max_batch, df_swa_ring_cap_,
        opts_.dflash_live_tail && dflash2_loaded_ && df_cfg_.sliding_window > 0 &&
        !solospec_tail_fusion_loaded_ && s.df_ctx_pos == s.pos);
#else
    (void)sparse;
#endif

    const int32_t start = s.pos;
    int32_t off = 0;
    std::vector<int32_t> argmax;
    while (off < N) {
      const int32_t chunk = std::min(opts_.max_batch, N - off);
      const bool is_last = (off + chunk == N);
      auto sub = tokens.subspan(static_cast<size_t>(off), static_cast<size_t>(chunk));
      const bool ok = forward_single_slot_chunk(slot_id, sub, is_last ? 1 : 0, argmax,
                                                is_last ? out_last_logits : nullptr, err
#if ANNUL_MUSE_HAS_GPU
                                                , is_last ? sparse : nullptr,
                                                off < discard, off == discard ? discard : 0
#endif
      );
      if (!ok) {
#if ANNUL_MUSE_HAS_GPU
        if (discard > 0) {
          reset_slot(slot_id);
          return false;
        }
#endif
        // The page keeps the chunks that were read, and counts the rows the failed one may have written over.
        s.cached_tokens.insert(s.cached_tokens.end(), tokens.begin(), tokens.begin() + (s.pos - start));
        s.max_written_pos = std::max(s.max_written_pos, start + off + chunk);
        return false;
      }
      off += chunk;
    }
    out_next_tok = argmax[0];
    s.cached_tokens.insert(s.cached_tokens.end(), tokens.begin(), tokens.end());
    touch_slot_state(s);
    return true;
  }

 public:
  struct MuseTeacherCaptureSpec {
    std::vector<int32_t> draft_layers{};
    std::vector<int32_t> tap_layers{};
    int32_t top_k = 64;
  };

  struct MuseTeacherRowCapture {
    int32_t p0 = 0;
    int32_t n_pos = 0;
    int32_t tap_start = 0;
    int32_t cap_len = 0;
    std::vector<std::vector<uint16_t>> htap_bf16;
    std::vector<std::vector<uint16_t>> k_bf16;
    std::vector<std::vector<uint16_t>> v_bf16;
    std::vector<uint32_t> topk_ids;
    std::vector<float> topk_probs;
  };

#if ANNUL_MUSE_HAS_GPU && defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  bool capture_solospec_teacher_row(
      std::span<const int32_t> tokens,
      int32_t p0,
      int32_t n_pos,
      const MuseTeacherCaptureSpec& spec,
      MuseTeacherRowCapture& out,
      std::string& err) {
    if (!model_loaded_) {
      err = "MuseGlimmerEngine: model not loaded";
      return false;
    }
    if (opts_.kv_quant != tq_kv::VellumKvQuantMode::FP16) {
      err = "MuseGlimmerEngine: teacher cache capture requires kv_quant=FP16";
      return false;
    }
    if (slots_.empty()) {
      err = "MuseGlimmerEngine: no slots allocated";
      return false;
    }
    const int32_t N = static_cast<int32_t>(tokens.size());
    const int32_t cap_len = std::min(N, p0 + n_pos);
    if (p0 < 0 || n_pos <= 0 || cap_len <= p0 || cap_len > opts_.max_ctx) {
      err = "MuseGlimmerEngine: invalid p0/n_pos for teacher capture";
      return false;
    }
    const int32_t tap_start = std::min(cap_len, std::max(0, p0 - 1));
    const int32_t n_tap_rows = cap_len - tap_start;
    const int32_t D = arch_.dim;
    const int32_t kvdim = arch_.n_kv_heads * arch_.head_dim;
    const int32_t V = arch_.vocab_size;
    const int32_t n_taps = static_cast<int32_t>(spec.tap_layers.size());
    const int32_t n_draft = static_cast<int32_t>(spec.draft_layers.size());
    const int32_t k_keep = std::max(1, std::min(spec.top_k, V));

    for (int32_t l : spec.tap_layers) {
      if (l < 0 || l >= arch_.n_layers - 1) {
        err = "MuseGlimmerEngine: tap_layer out of [0, n_layers - 2]";
        return false;
      }
    }
    for (int32_t l : spec.draft_layers) {
      if (l < 0 || l >= arch_.n_layers) {
        err = "MuseGlimmerEngine: draft_layer out of [0, n_layers - 1]";
        return false;
      }
    }

    if (n_taps > 0) {
      const size_t need = static_cast<size_t>(opts_.max_batch) * static_cast<size_t>(n_taps) *
                          static_cast<size_t>(D) * sizeof(float);
      if (tc_tap_buf_.size < need) {
        gpu_free(tc_tap_buf_);
        if (!gpu_alloc_device(align_up(need, 4096u), 2ull << 20, tc_tap_buf_, err)) return false;
      }
    }

    out = MuseTeacherRowCapture{};
    out.p0 = p0;
    out.n_pos = n_pos;
    out.tap_start = tap_start;
    out.cap_len = cap_len;
    out.htap_bf16.resize(static_cast<size_t>(n_taps));
    for (auto& b : out.htap_bf16) b.resize(static_cast<size_t>(n_tap_rows) * static_cast<size_t>(D));
    out.k_bf16.resize(static_cast<size_t>(n_draft));
    out.v_bf16.resize(static_cast<size_t>(n_draft));
    for (int32_t i = 0; i < n_draft; ++i) {
      out.k_bf16[static_cast<size_t>(i)].resize(static_cast<size_t>(cap_len) * static_cast<size_t>(kvdim));
      out.v_bf16[static_cast<size_t>(i)].resize(static_cast<size_t>(cap_len) * static_cast<size_t>(kvdim));
    }
    out.topk_ids.resize(static_cast<size_t>(n_pos) * static_cast<size_t>(k_keep));
    out.topk_probs.resize(static_cast<size_t>(n_pos) * static_cast<size_t>(k_keep));

    TeacherCaptureCtx ctx{};
    ctx.tap_layers = spec.tap_layers;
    ctx.tap_index.assign(static_cast<size_t>(arch_.n_layers), -1);
    for (int32_t i = 0; i < n_taps; ++i) ctx.tap_index[static_cast<size_t>(spec.tap_layers[static_cast<size_t>(i)])] = i;

    reset_slot(0);
    tc_active_ = &ctx;
    struct TcGuard {
      const TeacherCaptureCtx** slot;
      ~TcGuard() { *slot = nullptr; }
    } tc_guard{&tc_active_};
    ScopedExactLmHead exact_guard(*this, true);

    const int32_t max_logit = std::max<int32_t>(1, static_cast<int32_t>(logit_cap_));
    const int32_t swa_lim = (swa_ring_cap_ > 0) ? swa_ring_cap_ : opts_.max_batch;
    const int32_t max_prefill_chunk = std::max(1, std::min(opts_.max_batch, swa_lim));
    const int32_t max_sup_chunk = std::max(1, std::min(max_prefill_chunk, max_logit));
    std::vector<float> tap_host;
    std::vector<uint16_t> kv_host;
    std::vector<int32_t> argmax;
    std::vector<float> logits;

    auto extract_chunk = [&](int32_t pos0, int32_t chunk, bool want_logits) -> bool {
      const int32_t pos1 = pos0 + chunk;
      // 1. Copy tapped post-FFN residual rows overlapping [tap_start, cap_len).
      if (n_taps > 0 && pos1 > tap_start && pos0 < cap_len) {
        const int32_t c0 = std::max(pos0, tap_start);
        const int32_t c1 = std::min(pos1, cap_len);
        const int32_t row_off = c0 - pos0;
        const int32_t n_rows = c1 - c0;
        const size_t stride = static_cast<size_t>(n_taps) * static_cast<size_t>(D);
        tap_host.resize(static_cast<size_t>(n_rows) * stride);
        if (!gpu_d2h(tap_host.data(), tc_tap_buf_,
                     static_cast<size_t>(row_off) * stride * sizeof(float),
                     tap_host.size() * sizeof(float), err)) {
          return false;
        }
        for (int32_t r = 0; r < n_rows; ++r) {
          const int32_t dst_r = c0 + r - tap_start;
          const float* src_base = tap_host.data() + static_cast<size_t>(r) * stride;
          for (int32_t ti = 0; ti < n_taps; ++ti) {
            const float* src = src_base + static_cast<size_t>(ti) * static_cast<size_t>(D);
            uint16_t* dst = out.htap_bf16[static_cast<size_t>(ti)].data() +
                            static_cast<size_t>(dst_r) * static_cast<size_t>(D);
            for (int32_t d = 0; d < D; ++d) dst[d] = f32_to_bf16_host(src[d]);
          }
        }
      }
      // 2. Copy post-RoPE K and V from slot 0 FP16 KV buffers for draft layers.
      const auto& s = slots_[0];
      for (int32_t di = 0; di < n_draft; ++di) {
        const int32_t l = spec.draft_layers[static_cast<size_t>(di)];
        const bool swa = arch_.is_sliding[static_cast<size_t>(l)];
        const GpuBuf& kbuf = swa ? s.swa_k_buf : s.full_lo.k_buf;
        const GpuBuf& vbuf = swa ? s.swa_v_buf : s.full_lo.v_buf;
        const size_t l_off = swa
                                 ? (static_cast<size_t>(swa_map_[static_cast<size_t>(l)]) * swa_kv_layer_bytes_)
                                 : (static_cast<size_t>(full_map_[static_cast<size_t>(l)]) * full_kv_layer_bytes_);
        kv_host.resize(static_cast<size_t>(chunk) * static_cast<size_t>(kvdim));
        auto copy_one = [&](const GpuBuf& src_buf, std::vector<uint16_t>& dst_vec) -> bool {
          if (!swa) {
            if (!gpu_d2h(kv_host.data(), src_buf, l_off + static_cast<size_t>(pos0) * kv_row_bytes_,
                         static_cast<size_t>(chunk) * kv_row_bytes_, err)) {
              return false;
            }
          } else {
            const int32_t r0 = pos0 % swa_ring_cap_;
            const int32_t first = std::min(chunk, swa_ring_cap_ - r0);
            if (!gpu_d2h(kv_host.data(), src_buf, l_off + static_cast<size_t>(r0) * kv_row_bytes_,
                         static_cast<size_t>(first) * kv_row_bytes_, err)) {
              return false;
            }
            if (first < chunk) {
              const int32_t rem = chunk - first;
              if (!gpu_d2h(kv_host.data() + static_cast<size_t>(first) * kvdim, src_buf, l_off,
                           static_cast<size_t>(rem) * kv_row_bytes_, err)) {
                return false;
              }
            }
          }
          uint16_t* dst = dst_vec.data() + static_cast<size_t>(pos0) * static_cast<size_t>(kvdim);
          for (size_t i = 0; i < kv_host.size(); ++i) dst[i] = f32_to_bf16_host(f16_to_f32_host(kv_host[i]));
          return true;
        };
        if (!copy_one(kbuf, out.k_bf16[static_cast<size_t>(di)]) ||
            !copy_one(vbuf, out.v_bf16[static_cast<size_t>(di)])) {
          return false;
        }
      }
      // 3. Softmax + top-K on supervised logits (softcap already applied by k_.logit_softcap).
      if (want_logits) {
        const int32_t base_r = pos0 - p0;
        const size_t n_thr = std::max<size_t>(1u, std::min<size_t>(static_cast<size_t>(chunk),
                                                                   std::max<size_t>(1u, std::thread::hardware_concurrency())));
        std::vector<std::thread> workers;
        workers.reserve(n_thr);
        auto work = [&](size_t tid) {
          std::vector<std::pair<float, uint32_t>> cand;
          cand.reserve(static_cast<size_t>(k_keep) * 2u);
          for (int32_t r = static_cast<int32_t>(tid); r < chunk; r += static_cast<int32_t>(n_thr)) {
            const float* row = logits.data() + static_cast<size_t>(r) * static_cast<size_t>(V);
            float max_z = -std::numeric_limits<float>::infinity();
            for (int32_t v = 0; v < V; ++v) {
              if (row[v] > max_z) max_z = row[v];
            }
            double sum_e = 0.0;
            for (int32_t v = 0; v < V; ++v) sum_e += std::exp(static_cast<double>(row[v] - max_z));
            const double inv_e = 1.0 / sum_e;
            cand.clear();
            // Track top-k via min-heap on logit value (monotonic with softmax prob).
            for (int32_t v = 0; v < V; ++v) {
              const float zv = row[v];
              if (static_cast<int32_t>(cand.size()) < k_keep) {
                cand.emplace_back(zv, static_cast<uint32_t>(v));
                if (static_cast<int32_t>(cand.size()) == k_keep) {
                  std::make_heap(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
                    return a.first > b.first || (a.first == b.first && a.second < b.second);
                  });
                }
              } else if (zv > cand.front().first) {
                std::pop_heap(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
                  return a.first > b.first || (a.first == b.first && a.second < b.second);
                });
                cand.back() = {zv, static_cast<uint32_t>(v)};
                std::push_heap(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
                  return a.first > b.first || (a.first == b.first && a.second < b.second);
                });
              }
            }
            std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
              return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            uint32_t* o_ids = out.topk_ids.data() + static_cast<size_t>(base_r + r) * static_cast<size_t>(k_keep);
            float* o_pr = out.topk_probs.data() + static_cast<size_t>(base_r + r) * static_cast<size_t>(k_keep);
            double top_sum = 0.0;
            for (int32_t i = 0; i < k_keep; ++i) {
              o_ids[i] = cand[static_cast<size_t>(i)].second;
              const double pe = std::exp(static_cast<double>(cand[static_cast<size_t>(i)].first - max_z)) * inv_e;
              o_pr[i] = static_cast<float>(pe);
              top_sum += pe;
            }
            if (top_sum > 0.0) {
              const float renorm = static_cast<float>(1.0 / top_sum);
              for (int32_t i = 0; i < k_keep; ++i) o_pr[i] *= renorm;
            }
          }
        };
        if (n_thr == 1u) {
          work(0);
        } else {
          for (size_t t = 0; t < n_thr; ++t) workers.emplace_back(work, t);
          for (auto& w : workers) w.join();
        }
      }
      return true;
    };

    int32_t pos = 0;
    while (pos < p0) {
      const int32_t chunk = std::min(max_prefill_chunk, p0 - pos);
      auto sub = tokens.subspan(static_cast<size_t>(pos), static_cast<size_t>(chunk));
      if (!run_forward_aql(sub, 0, {}, 0, argmax, nullptr, err)) return false;
      if (!extract_chunk(pos, chunk, false)) return false;
      pos += chunk;
    }
    while (pos < cap_len) {
      const int32_t chunk = std::min(max_sup_chunk, cap_len - pos);
      auto sub = tokens.subspan(static_cast<size_t>(pos), static_cast<size_t>(chunk));
      if (!run_forward_aql(sub, 0, {}, chunk, argmax, &logits, err)) return false;
      if (!extract_chunk(pos, chunk, true)) return false;
      pos += chunk;
    }
    return true;
  }
#endif

  // Batched 1-token decode across B active slots in a single forward pass!
  // Reads all 52 layers of weights ONCE for all B concurrent callers.
  bool decode_slots_batch(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> tokens,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_all_logits,  // optional [B * vocab_size]
      std::string& err, bool resume_sampled = false) {
    if (!model_loaded_) {
      err = "MuseGlimmerEngine: model not loaded";
      return false;
    }
    const int32_t B = static_cast<int32_t>(slot_ids.size());
    if (B <= 0 || B != static_cast<int32_t>(tokens.size())) {
      err = "MuseGlimmerEngine: invalid batch size";
      return false;
    }
    if (B == 1) {
      int32_t next_tok = 0;
      if (!prefill_slot(slot_ids[0], tokens, next_tok, out_all_logits, err)) return false;
      out_argmax = {next_tok};
      return true;
    }
    return forward_decode_slots_impl(slot_ids, tokens, out_argmax, out_all_logits, err, resume_sampled);
  }

  // Prefill (or continue) a single slot with `tokens`, returning compact sparse top-K candidates
  // when shortlist is active (avoiding full-vocab D2H + CPU scan), else falling back to full logits.
  bool prefill_slot_sparse(
      int32_t slot_id,
      std::span<const int32_t> tokens,
      int32_t& out_next_tok,
      SparseLogitsBatch& out_sparse,
      std::vector<float>* out_fallback_logits,
      bool& out_used_sparse,
      std::string& err) {
    out_sparse.clear();
    out_used_sparse = false;
    if (!sl_ready_ || force_exact_lm_head_depth_ > 0 ||
        opts_.lm_head_shortlist_mode == MuseLmHeadShortlistMode::Off) {
      return prefill_slot(slot_id, tokens, out_next_tok, out_fallback_logits, err);
    }
#if ANNUL_MUSE_HAS_GPU
    if (!prefill_impl(slot_id, tokens, out_next_tok, out_fallback_logits, &out_sparse, err)) return false;
    out_used_sparse = out_sparse.valid();
    return true;
#else
    return prefill_slot(slot_id, tokens, out_next_tok, out_fallback_logits, err);
#endif
  }

  // Batched 1-token decode returning compact sparse top-K candidates (~135 KiB D2H for B=16).
  bool decode_slots_batch_sparse(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> tokens,
      std::vector<int32_t>& out_argmax,
      SparseLogitsBatch& out_sparse,
      std::vector<float>* out_fallback_logits,
      bool& out_used_sparse,
      std::string& err, bool resume_sampled = false) {
    out_sparse.clear();
    out_used_sparse = false;
    const int32_t B = static_cast<int32_t>(slot_ids.size());
    if (B <= 0 || B != static_cast<int32_t>(tokens.size())) {
      err = "MuseGlimmerEngine: invalid batch size";
      return false;
    }
    if (B == 1) {
      int32_t nt = 0;
      if (!prefill_slot_sparse(slot_ids[0], tokens, nt, out_sparse, out_fallback_logits, out_used_sparse, err)) {
        return false;
      }
      out_argmax = {nt};
      return true;
    }
    if (!sl_ready_ || force_exact_lm_head_depth_ > 0 ||
        opts_.lm_head_shortlist_mode == MuseLmHeadShortlistMode::Off) {
      return decode_slots_batch(slot_ids, tokens, out_argmax, out_fallback_logits, err, resume_sampled);
    }
#if ANNUL_MUSE_HAS_GPU
    if (!model_loaded_) {
      err = "MuseGlimmerEngine: model not loaded";
      return false;
    }
    if (!forward_decode_slots_impl(slot_ids, tokens, out_argmax, out_fallback_logits, err,
                                   resume_sampled, &out_sparse)) {
      return false;
    }
    out_used_sparse = out_sparse.valid();
    return true;
#else
    return decode_slots_batch(slot_ids, tokens, out_argmax, out_fallback_logits, err, resume_sampled);
#endif
  }

  // Convenience single-slot prefill with automatic SWA-safe prefix reuse +
  // cross-slot GPU KV prefix cloning (from any active/idle slot or pinned checkpoint).
  bool prefill_with_reuse(
      int32_t slot_id,
      std::span<const int32_t> full_prompt_tokens,
      int32_t& out_next_tok,
      int32_t& out_cached_tokens,
      std::vector<float>* out_last_logits,
      std::string& err,
      bool may_draft = true) {
#if ANNUL_MUSE_HAS_GPU
    last_prefix_clone_ms_ = 0.0;
#endif
    PageReuse kept = page_reuse(slot_id, full_prompt_tokens, may_draft);
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
    if (k_.kv_clone_2d != nullptr && k_.kv_clone_ring != nullptr) {
      int32_t donor_slot = -1;
      int32_t snap_idx = -1;
      PageReuse found = find_best_external_prefix(
          slot_id, full_prompt_tokens, may_draft, donor_slot, snap_idx);
      if (found.tokens > kept.tokens + 32) {
        if (found.drafter == Drafter::Waits) found.drafter = Drafter::Starts;  // where it waits was not copied
        if (!clone_kv_prefix_to_slot(slot_id, donor_slot, snap_idx, found.drafter == Drafter::Rides,
                                     full_prompt_tokens.first(static_cast<size_t>(found.tokens)), err)) {
          return false;
        }
        kept = found;
      }
    }
#endif
    const int32_t reuse = kept.tokens;
    auto& s = slots_[static_cast<size_t>(slot_id)];
    if (reuse > 0) {
      s.pos = reuse;
      s.cached_tokens.resize(static_cast<size_t>(reuse));
#if ANNUL_MUSE_HAS_GPU
      if (kept.drafter != Drafter::Waits) s.df_ctx_pos = reuse;
      if (kept.drafter == Drafter::Starts) s.df_from = reuse;
#endif
    } else {
      reset_slot(slot_id);
    }
    out_cached_tokens = reuse;
    const bool ok = prefill_slot(slot_id, full_prompt_tokens.subspan(static_cast<size_t>(reuse)),
                                 out_next_tok, out_last_logits, err);
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
    if (ok && full_prompt_tokens.size() >= 256u &&
        k_.kv_clone_2d != nullptr && k_.kv_clone_ring != nullptr) {
      maybe_save_prefix_snapshot(slot_id);
    }
#endif
    return ok;
  }

  [[nodiscard]] const MusePhaseTimings& last_phase_timings() const noexcept {
    return last_phase_timings_;
  }

  // -------------------------------------------------------------------------
  // House SoloSpec Runtime API (Adapter Load, Draft Block, Tree Verify, Compact)
  // -------------------------------------------------------------------------
  static constexpr int32_t kMaxGraphTokens = 32;
  static constexpr int32_t kMaxTreeGraphTokens = muse_tree::kMuseMaxTreeNodes;

  struct TreeVerifyCarrySpec {
    int32_t n_nodes = 0;                                        // C carry rows appended at [V .. V+C-1]
    std::array<int32_t, kMaxGraphTokens> token_ids{};           // discrete token ID (or <0 => mask_token_id)
    std::array<int32_t, kMaxGraphTokens> logical_pos{};         // RoPE position (>= plan.base_pos)
    std::array<uint32_t, kMaxGraphTokens> ancestry_mask{};      // bitmask over [0 .. V+C-1]
    std::array<solospec::SoloSpecCarrySlot, kMaxGraphTokens> soft_slots{};  // optional soft-embed carry (count > 0)
    bool apply_lora = true;                                     // apply SoloSpec LoRA only to rows [V .. V+C-1]
  };

  [[nodiscard]] bool has_runtime_lora() const noexcept { return runtime_lora_loaded_; }
  [[nodiscard]] const std::vector<MuseRuntimeLoraInfo>& runtime_lora_infos() const noexcept {
    return runtime_lora_infos_;
  }

  void clear_runtime_loras() noexcept {
#if ANNUL_MUSE_HAS_GPU
    if (gpu_ready()) {
      clear_graph_cache();
      gpu_free(runtime_lora_slab_);
    }
    runtime_lora_dev_layers_.clear();
#endif
    runtime_lora_layers_.clear();
    runtime_lora_infos_.clear();
    runtime_lora_loaded_ = false;
    ++runtime_lora_generation_;
  }

 private:
  struct RuntimeLoraSite {
    int32_t rank = 0;
    int32_t in_dim = 0;
    int32_t out_dim = 0;
    float scale = 1.0f;
    std::vector<float> a_f32;  // [rank, in_dim]
    std::vector<float> b_f32;  // [out_dim, rank]
  };

  struct RuntimeLoraLayer {
    std::array<std::vector<RuntimeLoraSite>, kMuseRuntimeLoraProjCount> projs{};
    bool has_any = false;
    bool has_mlp_gu = false;
    bool has_mlp_down = false;
  };

 public:
  bool load_runtime_loras(const std::vector<MuseRuntimeLoraSpec>& specs, std::string& err) {
    if (!model_loaded_) {
      err = "MuseGlimmerEngine: load base model before loading runtime LoRA adapters";
      return false;
    }
    if (specs.empty()) {
      clear_runtime_loras();
      return true;
    }

    const int32_t nl = arch_.n_layers;
    const int32_t D = arch_.dim;
    const int32_t H = arch_.intermediate_size;
    const int32_t qdim = arch_.n_heads * arch_.head_dim;
    const int32_t kvdim = arch_.n_kv_heads * arch_.head_dim;

    auto expected_dims = [&](MuseRuntimeLoraProj proj, int32_t& in_d, int32_t& out_d) {
      switch (proj) {
        case MuseRuntimeLoraProj::Q:
        case MuseRuntimeLoraProj::AttnGate:
          in_d = D; out_d = qdim; return;
        case MuseRuntimeLoraProj::K:
        case MuseRuntimeLoraProj::V:
          in_d = D; out_d = kvdim; return;
        case MuseRuntimeLoraProj::O:
          in_d = qdim; out_d = D; return;
        case MuseRuntimeLoraProj::MlpGate:
        case MuseRuntimeLoraProj::MlpUp:
          in_d = D; out_d = H; return;
        case MuseRuntimeLoraProj::MlpDown:
          in_d = H; out_d = D; return;
        case MuseRuntimeLoraProj::Count:
          break;
      }
      in_d = 0; out_d = 0;
    };

    auto parse_runtime_lora_name = [&](std::string_view name,
                                       int32_t& out_layer,
                                       MuseRuntimeLoraProj& out_proj,
                                       bool& out_is_b,
                                       bool& out_recognized,
                                       std::string& perr) -> bool {
      out_recognized = false;
      const auto parts = solospec::detail::split_dot(name);
      int role = 0;
      bool in_mlp = false;
      bool in_attn = false;
      for (const auto tok : parts) {
        if (tok == "lora_A" || tok == "lora_a") role = 1;
        else if (tok == "lora_B" || tok == "lora_b") role = 2;
        if (tok == "mlp" || tok == "ffn" || tok == "moe" || tok == "experts" ||
            tok == "feed_forward" || tok == "block_sparse_moe") {
          in_mlp = true;
        }
        if (tok == "self_attn" || tok == "attn" || tok == "attention") {
          in_attn = true;
        }
      }
      if (role == 0) return true;  // non-LoRA metadata/auxiliary tensor

      int32_t layer_idx = -1;
      for (size_t i = 0; i + 1 < parts.size(); ++i) {
        if (parts[i] == "layers" || parts[i] == "blk" || parts[i] == "blocks" || parts[i] == "h") {
          if (const auto idx = solospec::detail::parse_nonneg_int(parts[i + 1])) {
            layer_idx = *idx;
            break;
          }
        }
      }
      if (layer_idx < 0 || layer_idx >= nl) {
        perr = "runtime LoRA tensor has missing or out-of-range layer index (n_layers=" +
               std::to_string(nl) + "): " + std::string(name);
        return false;
      }

      MuseRuntimeLoraProj proj = MuseRuntimeLoraProj::Count;
      for (const auto tok : parts) {
        if (tok == "q_proj" || tok == "attn_q") {
          proj = MuseRuntimeLoraProj::Q;
        } else if (tok == "k_proj" || tok == "attn_k") {
          proj = MuseRuntimeLoraProj::K;
        } else if (tok == "v_proj" || tok == "attn_v") {
          proj = MuseRuntimeLoraProj::V;
        } else if (tok == "o_proj" || tok == "attn_output") {
          proj = MuseRuntimeLoraProj::O;
        } else if (tok == "attn_gate" || tok == "gate_attn") {
          proj = MuseRuntimeLoraProj::AttnGate;
        } else if (tok == "ffn_gate" || tok == "mlp_gate") {
          proj = MuseRuntimeLoraProj::MlpGate;
        } else if (tok == "gate_proj") {
          if (in_mlp && !in_attn) {
            proj = MuseRuntimeLoraProj::MlpGate;
          } else if (in_attn && !in_mlp) {
            proj = MuseRuntimeLoraProj::AttnGate;
          } else {
            perr = "runtime LoRA tensor has ambiguous gate_proj (expected self_attn.gate_proj or mlp.gate_proj): " +
                   std::string(name);
            return false;
          }
        } else if (tok == "up_proj" || tok == "ffn_up" || tok == "mlp_up") {
          proj = MuseRuntimeLoraProj::MlpUp;
        } else if (tok == "down_proj" || tok == "ffn_down" || tok == "mlp_down") {
          proj = MuseRuntimeLoraProj::MlpDown;
        }
      }
      if (proj == MuseRuntimeLoraProj::Count) {
        perr = "runtime LoRA tensor targets unsupported projection: " + std::string(name);
        return false;
      }

      out_layer = layer_idx;
      out_proj = proj;
      out_is_b = (role == 2);
      out_recognized = true;
      return true;
    };

    std::vector<RuntimeLoraLayer> new_layers(static_cast<size_t>(nl));
    std::vector<MuseRuntimeLoraInfo> new_infos;
    new_infos.reserve(specs.size());

    for (const auto& spec : specs) {
      if (spec.path.empty()) {
        err = "runtime LoRA adapter path cannot be empty";
        return false;
      }
      if (!std::isfinite(spec.scale)) {
        err = "runtime LoRA user scale must be finite for: " + spec.path;
        return false;
      }
      const std::filesystem::path raw_path(spec.path);
      std::error_code ec;
      std::filesystem::path cfg_dir;
      std::filesystem::path st_path;
      if (std::filesystem::is_directory(raw_path, ec)) {
        cfg_dir = raw_path;
        st_path = raw_path / "adapter_model.safetensors";
      } else if (std::filesystem::is_regular_file(raw_path, ec)) {
        cfg_dir = raw_path.parent_path();
        st_path = raw_path;
      } else {
        err = "runtime LoRA adapter path does not exist: " + spec.path;
        return false;
      }

      int32_t cfg_rank = 0;
      float cfg_alpha = 0.0f;
      bool use_rslora = false;
      std::string cfg_source;
      const auto peft_cfg_path = cfg_dir / "adapter_config.json";
      const auto report_cfg_path = cfg_dir / "REPORT.json";

      auto read_cfg_file = [](const std::filesystem::path& p, std::string& out_txt, std::string& rerr) -> bool {
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs) {
          rerr = "cannot open runtime LoRA config file: " + p.string();
          return false;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        out_txt = oss.str();
        return true;
      };

      if (std::filesystem::is_regular_file(peft_cfg_path, ec)) {
        std::string txt;
        if (!read_cfg_file(peft_cfg_path, txt, err)) return false;
        solospec::JsonValue root;
        if (!solospec::parse_json(txt, root, err)) {
          err = peft_cfg_path.string() + ": " + err;
          return false;
        }
        if (!root.is_object()) {
          err = peft_cfg_path.string() + ": root must be a JSON object";
          return false;
        }
        const auto* r_val = root.find("r");
        const auto r_i64 = r_val ? r_val->as_i64() : std::nullopt;
        if (!r_i64 || *r_i64 <= 0 || *r_i64 > 4096) {
          err = peft_cfg_path.string() + ": missing or invalid required integer 'r'";
          return false;
        }
        const auto* a_val = root.find("lora_alpha");
        const auto a_d = a_val ? a_val->as_double() : std::nullopt;
        if (!a_d || !std::isfinite(*a_d) || *a_d < 0.0) {
          err = peft_cfg_path.string() + ": missing or invalid required explicit 'lora_alpha'";
          return false;
        }
        if (const auto* rs = root.find("use_rslora")) {
          if (const auto bv = rs->as_bool()) use_rslora = *bv;
        }
        cfg_rank = static_cast<int32_t>(*r_i64);
        cfg_alpha = static_cast<float>(*a_d);
        cfg_source = "adapter_config.json";
      } else if (std::filesystem::is_regular_file(report_cfg_path, ec)) {
        std::string txt;
        if (!read_cfg_file(report_cfg_path, txt, err)) return false;
        solospec::JsonValue root;
        if (!solospec::parse_json(txt, root, err)) {
          err = report_cfg_path.string() + ": " + err;
          return false;
        }
        if (!root.is_object()) {
          err = report_cfg_path.string() + ": root must be a JSON object";
          return false;
        }
        const auto* r_val = root.find("rank");
        const auto r_i64 = r_val ? r_val->as_i64() : std::nullopt;
        if (!r_i64 || *r_i64 <= 0 || *r_i64 > 4096) {
          err = report_cfg_path.string() + ": missing or invalid required integer 'rank'";
          return false;
        }
        const auto* a_val = root.find("alpha");
        const auto a_d = a_val ? a_val->as_double() : std::nullopt;
        if (!a_d || !std::isfinite(*a_d) || *a_d < 0.0) {
          err = report_cfg_path.string() + ": missing or invalid required explicit 'alpha'";
          return false;
        }
        cfg_rank = static_cast<int32_t>(*r_i64);
        cfg_alpha = static_cast<float>(*a_d);
        cfg_source = "REPORT.json";
      } else {
        err = "runtime LoRA adapter requires adapter_config.json (r, lora_alpha) or REPORT.json (rank, alpha) in: " +
              cfg_dir.string();
        return false;
      }

#if ANNUL_MUSE_HAS_GPU
      if (cfg_rank > 256) {
        err = "runtime LoRA rank > 256 not supported on GPU scratch: " + std::to_string(cfg_rank);
        return false;
      }
#endif
      const float adapter_scale = use_rslora
                                      ? (cfg_alpha / std::sqrt(static_cast<float>(cfg_rank)))
                                      : (cfg_alpha / static_cast<float>(cfg_rank));
      const float eff_scale = adapter_scale * spec.scale;

      solospec::SafetensorsView st_view;
      if (!solospec::SafetensorsView::open(st_path.string(), st_view, err)) return false;

      struct PendingSite {
        bool has_a = false;
        bool has_b = false;
        RuntimeLoraSite site{};
      };
      std::vector<std::array<PendingSite, kMuseRuntimeLoraProjCount>> pending(static_cast<size_t>(nl));

      for (const auto& tv : st_view.tensors()) {
        int32_t layer_idx = -1;
        MuseRuntimeLoraProj proj = MuseRuntimeLoraProj::Count;
        bool is_b = false;
        bool recognized = false;
        if (!parse_runtime_lora_name(tv.name, layer_idx, proj, is_b, recognized, err)) return false;
        if (!recognized) continue;

        if (tv.shape.size() != 2 || tv.shape[0] <= 0 || tv.shape[1] <= 0) {
          err = "runtime LoRA tensor must be 2D with positive shape: " + tv.name;
          return false;
        }
        const auto dt = solospec::safetensors_to_lora_dtype(tv.dtype);
        if (!dt || (*dt != solospec::LoraWeightDtype::F32 &&
                    *dt != solospec::LoraWeightDtype::BF16 &&
                    *dt != solospec::LoraWeightDtype::F16)) {
          err = "runtime LoRA tensor dtype must be F32, BF16, or F16: " + tv.name;
          return false;
        }
        int32_t exp_in = 0, exp_out = 0;
        expected_dims(proj, exp_in, exp_out);

        auto& ps = pending[static_cast<size_t>(layer_idx)][static_cast<size_t>(proj)];
        ps.site.rank = cfg_rank;
        ps.site.in_dim = exp_in;
        ps.site.out_dim = exp_out;
        ps.site.scale = eff_scale;

        if (!is_b) {
          if (ps.has_a) {
            err = "duplicate runtime LoRA lora_A tensor for same layer/proj: " + tv.name;
            return false;
          }
          const int64_t r_actual = tv.shape[0];
          const int64_t in_actual = tv.shape[1];
          if (r_actual != cfg_rank) {
            err = "runtime LoRA rank mismatch in " + tv.name + ": config=" +
                  std::to_string(cfg_rank) + " tensor=" + std::to_string(r_actual);
            return false;
          }
          if (in_actual != exp_in) {
            err = "runtime LoRA in_dim mismatch in " + tv.name + ": expected=" +
                  std::to_string(exp_in) + " got=" + std::to_string(in_actual);
            return false;
          }
          ps.site.a_f32.resize(static_cast<size_t>(cfg_rank) * static_cast<size_t>(exp_in));
          for (int32_t r = 0; r < cfg_rank; ++r) {
            if (!solospec::decode_lora_row_f32(
                    tv.data, tv.n_bytes(), *dt, r, exp_in,
                    ps.site.a_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(exp_in))) {
              err = "failed decoding runtime LoRA A tensor: " + tv.name;
              return false;
            }
          }
          ps.has_a = true;
        } else {
          if (ps.has_b) {
            err = "duplicate runtime LoRA lora_B tensor for same layer/proj: " + tv.name;
            return false;
          }
          const int64_t out_actual = tv.shape[0];
          const int64_t r_actual = tv.shape[1];
          if (r_actual != cfg_rank) {
            err = "runtime LoRA rank mismatch in " + tv.name + ": config=" +
                  std::to_string(cfg_rank) + " tensor=" + std::to_string(r_actual);
            return false;
          }
          if (out_actual != exp_out) {
            err = "runtime LoRA out_dim mismatch in " + tv.name + ": expected=" +
                  std::to_string(exp_out) + " got=" + std::to_string(out_actual);
            return false;
          }
          ps.site.b_f32.resize(static_cast<size_t>(exp_out) * static_cast<size_t>(cfg_rank));
          for (int32_t o = 0; o < exp_out; ++o) {
            if (!solospec::decode_lora_row_f32(
                    tv.data, tv.n_bytes(), *dt, o, cfg_rank,
                    ps.site.b_f32.data() + static_cast<size_t>(o) * static_cast<size_t>(cfg_rank))) {
              err = "failed decoding runtime LoRA B tensor: " + tv.name;
              return false;
            }
          }
          ps.has_b = true;
        }
      }

      size_t adapter_sites = 0;
      for (int32_t l = 0; l < nl; ++l) {
        for (size_t p = 0; p < kMuseRuntimeLoraProjCount; ++p) {
          auto& ps = pending[static_cast<size_t>(l)][p];
          if (!ps.has_a && !ps.has_b) continue;
          if (ps.has_a != ps.has_b) {
            err = "runtime LoRA incomplete A/B pair at layer " + std::to_string(l) +
                  " in adapter: " + spec.path;
            return false;
          }
          new_layers[static_cast<size_t>(l)].projs[p].push_back(std::move(ps.site));
          new_layers[static_cast<size_t>(l)].has_any = true;
          if (p == static_cast<size_t>(MuseRuntimeLoraProj::MlpGate) ||
              p == static_cast<size_t>(MuseRuntimeLoraProj::MlpUp)) {
            new_layers[static_cast<size_t>(l)].has_mlp_gu = true;
          } else if (p == static_cast<size_t>(MuseRuntimeLoraProj::MlpDown)) {
            new_layers[static_cast<size_t>(l)].has_mlp_down = true;
          }
          ++adapter_sites;
        }
      }
      if (adapter_sites == 0u) {
        err = "runtime LoRA adapter contains zero matched A/B sites: " + spec.path;
        return false;
      }

      MuseRuntimeLoraInfo info{};
      info.path = spec.path;
      info.rank = cfg_rank;
      info.alpha = cfg_alpha;
      info.user_scale = spec.scale;
      info.effective_scale = eff_scale;
      info.sites = adapter_sites;
      info.config_source = std::move(cfg_source);
      new_infos.push_back(std::move(info));
    }

#if ANNUL_MUSE_HAS_GPU
    GpuBuf new_slab{};
    std::vector<RuntimeDevLoraLayer> new_dev_layers;
    if (!upload_runtime_loras_gpu(new_layers, new_slab, new_dev_layers, err)) {
      gpu_free(new_slab);
      return false;
    }
    clear_graph_cache();
    gpu_free(runtime_lora_slab_);
    runtime_lora_slab_ = new_slab;
    runtime_lora_dev_layers_ = std::move(new_dev_layers);
    runtime_lora_layers_.clear();
#else
    runtime_lora_layers_ = std::move(new_layers);
#endif
    runtime_lora_infos_ = std::move(new_infos);
    runtime_lora_loaded_ = true;
    ++runtime_lora_generation_;
    return true;
  }

  [[nodiscard]] bool has_solospec() const noexcept { return solospec_loaded_; }
  [[nodiscard]] bool has_solospec_tail_fusion() const noexcept {
    return solospec_loaded_ && solospec_tail_fusion_loaded_;
  }
  [[nodiscard]] bool has_solospec_litetree_gpu() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return ss_lt_ready_;
#else
    return false;
#endif
  }
  [[nodiscard]] int32_t solospec_litetree_rank() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return ss_lt_ready_ ? ss_lt_rank_ : 0;
#else
    return 0;
#endif
  }

  // Precompute BF16 2-gram codebooks (pred_cb, succ_cb) + context projection weights on GPU
  // so SoloSpec GPU 64-node Coupled Gumbel-Max tree uses LiteTree's 2-gram bilinear selector.
  bool load_solospec_litetree(const solospec::SoloSpecLiteTreeHead& head, std::string& err) {
#if ANNUL_MUSE_HAS_GPU
    free_solospec_litetree_gpu();
    if (!model_loaded_ || !gpu_ready()) {
      err = "MuseGlimmerEngine: model must be loaded on GPU before load_solospec_litetree";
      return false;
    }
    if (!head.loaded || head.proj_dim <= 0 || head.proj_dim > 256 || head.embed_dim != arch_.dim) {
      err = "MuseGlimmerEngine: invalid LiteTree head dims (proj_dim must be in 1..256 and embed_dim == dim)";
      return false;
    }
    if (!k_.litetree_embed_cb || !k_.litetree_ctx_proj) {
      err = "MuseGlimmerEngine: GPU module missing k_muse_litetree_* kernels (rebuild module)";
      return false;
    }
    const int32_t V = arch_.vocab_size;
    const int32_t D = arch_.dim;
    const int32_t R = head.proj_dim;
    const float inv_tau = 1.0f / std::max(0.1f, head.tau);
    const int32_t emb_fmt = (dev_embed_.kind == DevMatKind::Q8Soa) ? 0 : 1;

    // Upload temporary w_parent/b_parent/w_child/b_child and build [V, R] BF16 codebooks on GPU (~20ms).
    const size_t w_bytes = static_cast<size_t>(R) * static_cast<size_t>(D) * sizeof(float);
    const size_t b_bytes = static_cast<size_t>(R) * sizeof(float);
    const size_t cb_bytes = align_up(static_cast<size_t>(V) * static_cast<size_t>(R) * sizeof(uint16_t), 4096u);
    GpuBuf tmp_w{}, tmp_b{};
    auto fail_lt = [&]() {
      gpu_free(tmp_w);
      gpu_free(tmp_b);
      free_solospec_litetree_gpu();
      return false;
    };
    if (!gpu_alloc(align_up(w_bytes, 4096u), 4096u, tmp_w, err) ||
        !gpu_alloc(align_up(b_bytes, 4096u), 4096u, tmp_b, err) ||
        !gpu_alloc(cb_bytes, 2ull << 20, ss_lt_pred_cb_, err) ||
        !gpu_alloc(cb_bytes, 2ull << 20, ss_lt_succ_cb_, err)) {
      return fail_lt();
    }
    auto build_one_cb = [&](const std::vector<float>& w, const std::vector<float>& b,
                            GpuBuf& dst_cb, float sc) -> bool {
      if (!gpu_h2d(tmp_w, 0, w.data(), w_bytes, err)) return false;
      const uint64_t b_va = (!b.empty() && b.size() == static_cast<size_t>(R)) ? tmp_b.va : 0ull;
      if (b_va != 0ull && !gpu_h2d(tmp_b, 0, b.data(), b_bytes, err)) return false;
      GpuBurst burst(this, 2u);
      return burst.emit(k_.litetree_embed_cb, static_cast<uint32_t>(V), 1, 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(dev_embed_.va, err) &&
                                 kp.push_ptr(dev_embed_.sc_va, err) &&
                                 kp.push<int32_t>(dev_embed_.sc_stride, err) &&
                                 kp.push<int32_t>(emb_fmt, err) &&
                                 kp.push_ptr(tmp_w.va, err) &&
                                 kp.push_ptr(b_va, err) &&
                                 kp.push_ptr(dst_cb.va, err) &&
                                 kp.push<int32_t>(V, err) &&
                                 kp.push<int32_t>(R, err) &&
                                 kp.push<int32_t>(D, err) &&
                                 kp.push<float>(sc, err);
                        }, err) &&
             burst.flush(err);
    };
    if (!build_one_cb(head.w_parent, head.b_parent, ss_lt_pred_cb_, inv_tau) ||
        !build_one_cb(head.w_child, head.b_child, ss_lt_succ_cb_, 1.0f)) {
      return fail_lt();
    }
    gpu_free(tmp_w);
    gpu_free(tmp_b);

    ss_lt_has_ctx_ = (head.hidden_dim == D && head.w_ctx.size() == static_cast<size_t>(R) * static_cast<size_t>(D));
    if (ss_lt_has_ctx_) {
      if (!gpu_alloc(align_up(w_bytes, 4096u), 4096u, ss_lt_w_ctx_, err) ||
          !gpu_alloc(align_up(b_bytes, 4096u), 4096u, ss_lt_b_ctx_, err) ||
          !gpu_alloc(align_up(128u * static_cast<size_t>(R) * sizeof(float), 4096u), 4096u, ss_lt_hproj_, err) ||
          !gpu_h2d(ss_lt_w_ctx_, 0, head.w_ctx.data(), w_bytes, err)) {
        return fail_lt();
      }
      std::vector<float> bc(static_cast<size_t>(R), 0.0f);
      if (head.b_ctx.size() == static_cast<size_t>(R)) bc = head.b_ctx;
      if (!gpu_h2d(ss_lt_b_ctx_, 0, bc.data(), b_bytes, err)) return fail_lt();
    }
    ss_lt_rank_ = R;
    ss_lt_inv_tau_ = inv_tau;
    ss_lt_multiplicative_ = head.multiplicative;
    ss_lt_ready_ = true;
    return true;
#else
    (void)head;
    (void)err;
    return true;
#endif
  }
  [[nodiscard]] const solospec::SoloSpecConfig& solospec_config() const noexcept {
    return solospec_adapter_.config;
  }
  [[nodiscard]] const solospec::SoloSpecAdapter& solospec_adapter() const noexcept {
    return solospec_adapter_;
  }

  bool load_solospec_adapter(const std::filesystem::path& path, std::string& err) {
    if (!model_loaded_) {
      err = "MuseGlimmerEngine: load base model before loading SoloSpec adapter";
      return false;
    }
    solospec::SoloSpecAdapter loaded{};
    std::error_code ec;
    const bool is_dir = std::filesystem::is_directory(path, ec);
    if (is_dir) {
      if (!solospec::SoloSpecAdapter::load_from_directory(path.string(), loaded, err)) {
        return false;
      }
    } else if (path.extension() == ".gguf") {
      if (!solospec::SoloSpecAdapter::load_from_gguf(path.string(), loaded, err)) {
        return false;
      }
    } else {
      err = "MuseGlimmerEngine: SoloSpec path must be a PEFT directory or .gguf file: " +
            path.string();
      return false;
    }

    if (!loaded.config.valid()) {
      err = "MuseGlimmerEngine: invalid SoloSpecConfig in adapter";
      return false;
    }
    if (!loaded.config.validate_draft_layer_ids(arch_.n_layers, err)) {
      return false;
    }
    const bool use_tf = loaded.config.tail_fusion || loaded.tail_fusion.present;
    if (use_tf) {
      if (dflash2_loaded_) {
        err = "MuseGlimmerEngine: tail_fusion SoloSpec and DFlash-2 cannot be loaded simultaneously";
        return false;
      }
      if (!loaded.tail_fusion.valid()) {
        err = "MuseGlimmerEngine: tail_fusion SoloSpec adapter is missing valid fusion weights";
        return false;
      }
      if (!loaded.config.validate_tap_layers(arch_.n_layers, err)) {
        return false;
      }
      if (loaded.tail_fusion.hidden_size != arch_.dim) {
        err = "MuseGlimmerEngine: tail_fusion hidden_size mismatch with model dim";
        return false;
      }
      if (loaded.tail_fusion.num_taps != static_cast<int32_t>(loaded.config.tap_layers.size())) {
        err = "MuseGlimmerEngine: tail_fusion num_taps mismatch with tap_layers";
        return false;
      }
      if (loaded.tail_fusion.block_size < loaded.config.block_size) {
        err = "MuseGlimmerEngine: tail_fusion block_size < SoloSpec block_size";
        return false;
      }
    }
    if (!loaded.convert_weights_to_fp16(err)) {
      return false;
    }

    std::vector<int32_t> active_layers;
    if (loaded.config.draft_layer_ids.empty()) {
      active_layers.resize(static_cast<size_t>(arch_.n_layers));
      std::iota(active_layers.begin(), active_layers.end(), 0);
    } else {
      active_layers = loaded.config.draft_layer_ids;
    }

    std::vector<int32_t> tap_index(static_cast<size_t>(arch_.n_layers), -1);
    if (use_tf) {
      for (size_t i = 0; i < loaded.config.tap_layers.size(); ++i) {
        tap_index[static_cast<size_t>(loaded.config.tap_layers[i])] = static_cast<int32_t>(i);
      }
    }

#if ANNUL_MUSE_HAS_GPU
    clear_graph_cache();
    gpu_free(solospec_slab_);
    gpu_free(solospec_tf_slab_);
    gpu_free(ss_tf_scratch_);
    for (auto& s : slots_) gpu_free(s.ss_last_tap);
    dev_tf_ = DevTailFusion{};
    solospec_tail_fusion_loaded_ = false;
    solospec_dev_layers_.assign(static_cast<size_t>(arch_.n_layers), DevLoraLayer{});
    if (!upload_solospec_adapter_gpu(loaded, err)) {
      return false;
    }
    if (use_tf) {
      if (!upload_solospec_tail_fusion_gpu(loaded.tail_fusion, err)) {
        gpu_free(solospec_tf_slab_);
        gpu_free(ss_tf_scratch_);
        for (auto& s : slots_) gpu_free(s.ss_last_tap);
        dev_tf_ = DevTailFusion{};
        return false;
      }
    }
#else
    if (use_tf) {
      const size_t tap_elems = static_cast<size_t>(loaded.tail_fusion.in_dim());
      for (auto& s : slots_) s.host_ss_last_tap.assign(tap_elems, 0.0f);
      host_ss_tap_scratch_.clear();
    } else {
      for (auto& s : slots_) s.host_ss_last_tap.clear();
      host_ss_tap_scratch_.clear();
    }
#endif
    solospec_adapter_ = std::move(loaded);
    solospec_active_layers_ = std::move(active_layers);
    ss_tap_index_ = std::move(tap_index);
    solospec_tail_fusion_loaded_ = use_tf;
    solospec_loaded_ = true;
    ++solospec_generation_;
    return true;
  }

  bool forward_solospec_draft(
      int32_t slot_id,
      int32_t pending_tok,
      int32_t committed_count,
      const solospec::SoloSpecCarryState* carry,
      std::vector<float>& out_logits,
      std::vector<float>* out_hidden,
      std::string& err) {
    return forward_solospec_draft_checked(
        slot_id, pending_tok, committed_count, carry, &out_logits, nullptr, out_hidden, err);
  }

  // Sparse shortlist variant of forward_solospec_draft: skips full-vocab fill/argmax/D2H
  // when the 2-bit lm_head shortlist is active, falling back to *out_fallback_logits otherwise.
  bool forward_solospec_draft_sparse(
      int32_t slot_id,
      int32_t pending_tok,
      int32_t committed_count,
      const solospec::SoloSpecCarryState* carry,
      SparseLogitsBatch& out_sparse,
      std::vector<float>* out_fallback_logits,
      std::vector<float>* out_hidden,
      bool& out_used_sparse,
      std::string& err) {
    out_sparse.clear();
    out_used_sparse = false;
#if ANNUL_MUSE_HAS_GPU
    if (can_emit_sparse_lm_head()) {
      if (!forward_solospec_draft_checked(
              slot_id, pending_tok, committed_count, carry, out_fallback_logits, &out_sparse, out_hidden, err)) {
        return false;
      }
      out_used_sparse = out_sparse.valid();
      return true;
    }
#endif
    if (!out_fallback_logits) {
      err = "MuseGlimmerEngine: sparse draft logits unavailable without fallback buffer";
      return false;
    }
    return forward_solospec_draft_checked(
        slot_id, pending_tok, committed_count, carry, out_fallback_logits, nullptr, out_hidden, err);
  }

  bool forward_tree_verify(
      int32_t slot_id,
      const solospec::VellumTreePlan& plan,
      std::vector<float>& out_logits,
      std::string& err) {
    return forward_tree_verify_checked(slot_id, plan, nullptr, &out_logits, nullptr, err);
  }

  // Sparse shortlist variant of forward_tree_verify (for sampling/greedy without active tool constraints).
  bool forward_tree_verify_sparse(
      int32_t slot_id,
      const solospec::VellumTreePlan& plan,
      SparseLogitsBatch& out_sparse,
      std::vector<float>* out_fallback_logits,
      bool& out_used_sparse,
      std::string& err) {
    out_sparse.clear();
    out_used_sparse = false;
#if ANNUL_MUSE_HAS_GPU
    if (can_emit_sparse_lm_head()) {
      if (!forward_tree_verify_checked(slot_id, plan, nullptr, out_fallback_logits, &out_sparse, err)) {
        return false;
      }
      out_used_sparse = out_sparse.valid();
      return true;
    }
#endif
    if (!out_fallback_logits) {
      err = "MuseGlimmerEngine: sparse tree verify logits unavailable without fallback buffer";
      return false;
    }
    return forward_tree_verify_checked(slot_id, plan, nullptr, out_fallback_logits, nullptr, err);
  }

  // Parallel target verify on rows [0 .. plan.n_nodes - 1] with trailing carried draft rows
  // [plan.n_nodes .. plan.n_nodes + carry.n_nodes - 1] in a single forward pass.
  // SoloSpec LoRA is masked strictly to rows >= plan.n_nodes (zero change to verify rows 0..V-1).
  bool forward_tree_verify_with_carry(
      int32_t slot_id,
      const solospec::VellumTreePlan& plan,
      const TreeVerifyCarrySpec& carry,
      std::vector<float>& out_logits,
      std::string& err) {
    return forward_tree_verify_checked(slot_id, plan, &carry, &out_logits, nullptr, err);
  }

  // Parameters for GPU-resident sparse SoloSpec tree verification (k_muse_solospec_sparse_verify).
  struct SparseVerifySampling {
    int32_t eos_token_id = -1;
    int32_t eot_token_id = -1;
    int32_t max_accept = solospec::kMaxTreeNodes;
    int32_t carry_top_k = 0;       // 0..16 top candidates extracted from accepted last_node
    float   temperature = 0.0f;
    float   top_p = 1.0f;
    float   min_p = 0.0f;
    int32_t top_k = 64;            // 1..256 when stochastic
    bool    greedy = true;
    float   pre_u[32]{};           // canonical u in [0, 1) per depth
  };

  // Compact GPU->CPU summary returned by forward_tree_verify_and_compact_sparse (408 B vs 128 KiB).
  struct SparseVerifySummary {
    int32_t keep_count = 0;
    int32_t n_accepted = 0;
    int32_t last_node = 0;
    int32_t n_sampled = 0;
    int32_t finished_eos = 0;
    int32_t carry_count = 0;
    int32_t accepted_path[32]{};
    int32_t emitted_tokens[32]{};
    int32_t carry_ids[16]{};
    float   carry_logits[16]{};
  };
  static_assert(sizeof(SparseVerifySummary) == 102u * 4u, "SparseVerifySummary ABI mismatch");

  // Device argument block uploaded once before TreeVerify launch on AQL/CUDA
  // (mirrors MuseSparseVerifyPlanDev in muse_solospec_verify_kernel.hpp).
  struct SparseVerifyPlanHost {
    uint64_t ids = 0;
    uint64_t logits = 0;
    uint64_t counts = 0;
    uint64_t out_keep = 0;
    uint64_t out_path = 0;
    uint64_t out_summary = 0;
    int32_t  id_stride = 0;
    int32_t  n_nodes = 0;
    int32_t  eos_id = -1;
    int32_t  eot_id = -1;
    int32_t  max_accept = 0;
    int32_t  carry_top_k = 0;
    float    temperature = 0.0f;
    float    top_p = 1.0f;
    float    min_p = 0.0f;
    int32_t  top_k = 64;
    int32_t  greedy = 1;
    int32_t  _pad0 = 0;
    int32_t  parent[32]{};
    int32_t  token_ids[32]{};
    float    pre_u[32]{};
  };
  static_assert(sizeof(SparseVerifyPlanHost) == 480u, "SparseVerifyPlanHost ABI mismatch");

  [[nodiscard]] bool gpu_fused_verify_available() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return k_.solospec_sparse_verify != nullptr &&
           can_emit_sparse_lm_head() &&
           dev_lm_head_.kind == DevMatKind::Q8Soa &&
           opts_.lm_head_shortlist_margin_min <= 0.0f &&
           sl_id_stride_ > 0 && sl_id_stride_ <= 2048;
#else
    return false;
#endif
  }

  [[nodiscard]] bool has_tree64_gpu_kernels() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    const bool need_tq4 = has_any_tq4_kv();
    const bool need_f16 = has_any_fp16_kv();
    return k_.tree_coupled_verify != nullptr &&
           (!need_tq4 || (k_.kv_tree_compact64_tq4 != nullptr && k_.gqa16_tree_shared_tq4 != nullptr)) &&
           (!need_f16 || (k_.kv_tree_compact64 != nullptr && k_.gqa16_tree_shared != nullptr)) &&
           k_.gqa16_flash_reduce_gate_meta != nullptr &&
           can_emit_sparse_lm_head() &&
           dev_lm_head_.kind == DevMatKind::Q8Soa &&
           opts_.lm_head_shortlist_margin_min <= 0.0f &&
           sl_id_stride_ > 0 && sl_id_stride_ <= 2048;
#else
    return false;
#endif
  }

  [[nodiscard]] bool has_dflash2_gpu_tree() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return dflash2_loaded_ &&
           has_tree64_gpu_kernels() &&
           k_.dflash2_build_tree != nullptr &&
           k_.dflash2_compact_taps != nullptr &&
           k_.topk_sparse_f32 != nullptr &&
           k_.dedup_force_ids != nullptr &&
           (!df_has_selector_ || (df_sel_pred_dev_.va != 0ull && df_sel_succ_dev_.va != 0ull));
#else
    return false;
#endif
  }

  [[nodiscard]] bool has_solospec_gpu_tree() const noexcept {
#if ANNUL_MUSE_HAS_GPU
    return solospec_loaded_ &&
           has_tree64_gpu_kernels() &&
           k_.dflash2_build_tree != nullptr &&
           k_.topk_sparse_f32 != nullptr &&
           k_.dedup_force_ids != nullptr &&
           solospec_adapter_.config.block_size >= 2 &&
           solospec_adapter_.config.block_size <= solospec::kMaxBlockSize &&
           solospec_adapter_.config.block_size <= std::min(opts_.max_batch, lm_head_shortlist_max_sparse_rows());
#else
    return false;
#endif
  }

  struct DFlash2TreeBatchReq {
    int32_t slot_id = -1;
    int32_t anchor_tok = 0;
    int32_t max_nodes = 64;
    int32_t max_accept = 64;
    uint64_t gumbel_seed = 0;
  };

  struct DFlash2TreeStepResult {
    std::vector<int32_t> committed_tokens;
    int32_t next_anchor = 0;
    int32_t n_nodes = 0;
    int32_t n_accepted = 0;
    int32_t keep_count = 0;
    bool finished_eos = false;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
  };

  // Shared GPU-resident 64-node Coupled Gumbel-Max TreeVerify + KV compact (SoloSpec & tests).
  bool forward_tree_verify64_and_compact_coupled(
      int32_t slot_id,
      const muse_tree::MuseTreePlan& plan,
      const muse_tree::MuseTreeVerifySampling& sampling,
      muse_tree::MuseTreeVerifySummary& out_summary,
      std::string& err) {
    out_summary = muse_tree::MuseTreeVerifySummary{};
#if ANNUL_MUSE_HAS_GPU
    if (!has_tree64_gpu_kernels()) {
      err = "MuseGlimmerEngine: 64-node GPU tree verify kernels unavailable";
      return false;
    }
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size()) ||
        !plan.validate() ||
        plan.n_nodes > static_cast<int32_t>(sl_max_out_rows_) ||
        sampling.max_accept <= 0 ||
        (!sampling.greedy && sampling.temperature > 1e-6f &&
         sampling.top_k > 256)) {
      err = "MuseGlimmerEngine: invalid forward_tree_verify64_and_compact_coupled arguments";
      return false;
    }
    auto& s = slots_[static_cast<size_t>(slot_id)];
    if (s.pos != plan.base_pos) {
      err = "MuseGlimmerEngine: tree64 base_pos mismatch";
      return false;
    }
    if (!ensure_slot_backed(slot_id, plan.base_pos + plan.n_nodes, err)) return false;

    const uint64_t dev_kp = graph_meta_buf_.va + offsetof(GraphMetaHost, keep);
    const uint64_t dev_path = graph_meta_buf_.va + offsetof(GraphMetaHost, accepted_path);
    const uint64_t dev_sum = graph_meta_buf_.va + verify_summary64_off_;
    if (!upload_compact_layer_tables(slot_id, err) ||
        !prepare_tree_coupled_verify_args(
            0, 0,
            sl_scratch_buf_.va + sl_out_ids_off_,
            sl_scratch_buf_.va + sl_out_logits_off_,
            sl_scratch_buf_.va + sl_out_cnt_off_,
            sl_id_stride_, &plan, sampling, dev_kp, dev_path, dev_sum, err)) {
      return false;
    }

    std::vector<int32_t> toks(static_cast<size_t>(plan.n_nodes), 0);
    for (int32_t m = 0; m < plan.n_nodes; ++m) toks[static_cast<size_t>(m)] = plan.token_ids[static_cast<size_t>(m)];

    FusedVerifySpec fv{};
    fv.plan64 = &plan;
    fv.sampling64 = &sampling;
    fv.out_summary64 = &out_summary;
    SparseLogitsBatch sp_dummy;
    std::vector<int32_t> argmax_dummy;
    if (!run_forward_aql(toks, slot_id, {}, plan.n_nodes, argmax_dummy, nullptr, err,
                           ForwardMode::TreeVerify, nullptr, nullptr, nullptr, false,
                           &sp_dummy, &fv, {}, {}, &plan)) {
      return false;
    }
    const int32_t keep = std::clamp<int32_t>(out_summary.keep_count, 1, plan.n_nodes);
    out_summary.keep_count = keep;
    s.pos = plan.base_pos + keep;
    s.max_written_pos = std::max(s.max_written_pos, plan.base_pos + plan.n_nodes);
    for (int32_t i = 0; i < keep; ++i) {
      const int32_t nid = std::clamp<int32_t>(out_summary.accepted_path[i], 0, plan.n_nodes - 1);
      s.cached_tokens.push_back(plan.token_ids[static_cast<size_t>(nid)]);
    }
    touch_slot_state(s);
    return true;
#else
    (void)slot_id; (void)plan; (void)sampling;
    err = "MuseGlimmerEngine: 64-node GPU tree verify requires AQL/CUDA backend";
    return false;
#endif
  }

  // Batched DFlash-2 tree speculation (C=1..8 streams sharing ONE M<=64 30B TreeVerify pass!).
  // Zero CPU round-trip between draft -> tree build -> verify -> Coupled Gumbel-Max -> KV/tap compact.
  bool dflash2_tree_decode_batch(
      std::span<const DFlash2TreeBatchReq> reqs,
      const muse_tree::MuseTreeVerifySampling& sampling,
      std::vector<DFlash2TreeStepResult>& outs,
      std::string& err) {
    outs.assign(reqs.size(), DFlash2TreeStepResult{});
#if ANNUL_MUSE_HAS_GPU
    return run_dflash2_tree_batch_aql(reqs, sampling, outs, err);
#else
    (void)reqs; (void)sampling;
    err = "MuseGlimmerEngine: DFlash-2 GPU tree decode requires GPU backend";
    return false;
#endif
  }

  // Batched House SoloSpec tree speculation (C=1..8 streams sharing ONE M<=64 30B TreeVerify pass!).
  // Reuses the exact same PR #91/#92 GPU tree builder, shared-KV TQ4 attention, Coupled Gumbel-Max
  // verification, and KV compaction as DFlash-2, with zero host D2H on draft logits.
  bool solospec_tree_decode_batch(
      std::span<const DFlash2TreeBatchReq> reqs,
      const muse_tree::MuseTreeVerifySampling& sampling,
      std::vector<DFlash2TreeStepResult>& outs,
      std::string& err) {
    outs.assign(reqs.size(), DFlash2TreeStepResult{});
#if ANNUL_MUSE_HAS_GPU
    return run_solospec_tree_batch_aql(reqs, sampling, outs, err);
#else
    (void)reqs; (void)sampling;
    err = "MuseGlimmerEngine: SoloSpec GPU tree decode requires GPU backend";
    return false;
#endif
  }

  // Fused TreeVerify + lm_head shortlist + GPU-side sparse walk/sampling + kv_tree_compact.
  // Reuses the cached TreeVerify graph (Metal/AQL/CUDA) and appends [sparse_verify ->
  // kv_tree_compact] on the same command queue/stream with one final wait and 408 B D2H.
  bool forward_tree_verify_and_compact_sparse(
      int32_t slot_id,
      const solospec::VellumTreePlan& plan,
      const SparseVerifySampling& sampling,
      SparseVerifySummary& out_summary,
      std::string& err) {
    out_summary = SparseVerifySummary{};
#if ANNUL_MUSE_HAS_GPU
    if (!gpu_fused_verify_available()) {
      err = "MuseGlimmerEngine: GPU fused sparse verify unavailable";
      return false;
    }
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size()) ||
        plan.n_nodes <= 0 || plan.n_nodes > solospec::kMaxTreeNodes ||
        plan.n_nodes > static_cast<int32_t>(sl_max_out_rows_) ||
        sampling.max_accept <= 0 ||
        (!sampling.greedy && sampling.temperature > 1e-6f &&
         (sampling.top_k <= 0 || sampling.top_k > 256))) {
      err = "MuseGlimmerEngine: invalid forward_tree_verify_and_compact_sparse arguments";
      return false;
    }
    auto& s = slots_[static_cast<size_t>(slot_id)];
    if (s.pos != plan.base_pos) {
      err = "MuseGlimmerEngine: forward_tree_verify_and_compact_sparse base_pos mismatch";
      return false;
    }
    if (!ensure_slot_backed(slot_id, plan.base_pos + plan.n_nodes, err)) return false;

    // Upload layer tables and sparse-verify plan BEFORE TreeVerify launch so discrete
    // CUDA avoids any mid-flight H2D synchronization between graph replay and tail.
    const uint64_t dev_kp = graph_meta_buf_.va + offsetof(GraphMetaHost, keep);
    const uint64_t dev_path = graph_meta_buf_.va + offsetof(GraphMetaHost, accepted_path);
    const uint64_t dev_sum = graph_meta_buf_.va + verify_summary_off_;
    if (!upload_compact_layer_tables(slot_id, err) ||
        !prepare_solospec_sparse_verify_args(
            sl_scratch_buf_.va + sl_out_ids_off_,
            sl_scratch_buf_.va + sl_out_logits_off_,
            sl_scratch_buf_.va + sl_out_cnt_off_,
            sl_id_stride_, plan, sampling, dev_kp, dev_path, dev_sum, err)) {
      return false;
    }

    std::vector<int32_t> toks(static_cast<size_t>(plan.n_nodes), 0);
    for (int32_t m = 0; m < plan.n_nodes; ++m) toks[static_cast<size_t>(m)] = plan.token_ids[static_cast<size_t>(m)];

    FusedVerifySpec fv{};
    fv.plan = &plan;
    fv.sampling = &sampling;
    fv.out_summary = &out_summary;

    SparseLogitsBatch sp_dummy;
    std::vector<int32_t> argmax_dummy;
    if (!run_forward_aql(toks, slot_id, {}, plan.n_nodes, argmax_dummy, nullptr, err,
                           ForwardMode::TreeVerify, &plan, nullptr, nullptr, false, &sp_dummy, &fv)) {
      return false;
    }
    const int32_t keep = std::clamp<int32_t>(out_summary.keep_count, 1, plan.n_nodes);
    out_summary.keep_count = keep;
    s.pos = plan.base_pos + keep;
    s.max_written_pos = std::max(s.max_written_pos, plan.base_pos + plan.n_nodes);
    for (int32_t i = 0; i < keep; ++i) {
      const int32_t nid = std::clamp<int32_t>(out_summary.accepted_path[i], 0, plan.n_nodes - 1);
      s.cached_tokens.push_back(plan.token_ids[static_cast<size_t>(nid)]);
    }
    touch_slot_state(s);
    return true;
#else
    (void)slot_id; (void)plan; (void)sampling;
    err = "MuseGlimmerEngine: GPU fused sparse verify requires a GPU backend";
    return false;
#endif
  }

  // Standalone unit-test entry point invoking k_muse_solospec_sparse_verify on synthetic rows.
  bool run_sparse_verify_kernel_for_test(
      const SparseLogitsBatch& sparse,
      const solospec::VellumTreePlan& plan,
      const SparseVerifySampling& sampling,
      SparseVerifySummary& out_summary,
      std::string& err) {
    out_summary = SparseVerifySummary{};
#if ANNUL_MUSE_HAS_GPU
    if (k_.solospec_sparse_verify == nullptr || !sparse.valid() ||
        sparse.id_stride <= 0 || sparse.id_stride > 2048 ||
        plan.n_nodes <= 0 || plan.n_nodes > solospec::kMaxTreeNodes ||
        sparse.n_rows < plan.n_nodes) {
      err = "MuseGlimmerEngine: invalid run_sparse_verify_kernel_for_test arguments";
      return false;
    }
    const size_t n_elems = static_cast<size_t>(sparse.n_rows) * static_cast<size_t>(sparse.id_stride);
    const size_t ids_b = align_up(n_elems * sizeof(int32_t), 64u);
    const size_t lg_b = align_up(n_elems * sizeof(float), 64u);
    const size_t cnt_b = align_up(static_cast<size_t>(sparse.n_rows) * sizeof(int32_t), 64u);
    GpuBuf tmp{};
    if (!gpu_alloc(align_up(ids_b + lg_b + cnt_b, 4096u), 4096u, tmp, err)) return false;
    const uint64_t dev_kp = graph_meta_buf_.va + offsetof(GraphMetaHost, keep);
    const uint64_t dev_path = graph_meta_buf_.va + offsetof(GraphMetaHost, accepted_path);
    const uint64_t dev_sum = graph_meta_buf_.va + verify_summary_off_;
    const bool up_ok =
        gpu_h2d(tmp, 0u, sparse.ids.data(), n_elems * sizeof(int32_t), err) &&
        gpu_h2d(tmp, ids_b, sparse.logits.data(), n_elems * sizeof(float), err) &&
        gpu_h2d(tmp, ids_b + lg_b, sparse.counts.data(), static_cast<size_t>(sparse.n_rows) * sizeof(int32_t), err) &&
        prepare_solospec_sparse_verify_args(
            tmp.va, tmp.va + ids_b, tmp.va + ids_b + lg_b, sparse.id_stride,
            plan, sampling, dev_kp, dev_path, dev_sum, err);
    bool ok = false;
    if (up_ok) {
      GpuBurst burst(this, 1u, /*tail=*/true);
      ok = emit_solospec_sparse_verify(
               burst, tmp.va, tmp.va + ids_b, tmp.va + ids_b + lg_b, sparse.id_stride,
               plan, sampling, dev_kp, dev_path, dev_sum, err) &&
           burst.flush(err, /*wait_completion=*/true) &&
           gpu_d2h(&out_summary, graph_meta_buf_, verify_summary_off_, sizeof(out_summary), err);
    }
    gpu_free(tmp);
    return ok;
#else
    (void)sparse; (void)plan; (void)sampling;
    err = "MuseGlimmerEngine: run_sparse_verify_kernel_for_test requires a GPU backend";
    return false;
#endif
  }

  // Sparse shortlist variant of forward_tree_verify_with_carry.
  bool forward_tree_verify_with_carry_sparse(
      int32_t slot_id,
      const solospec::VellumTreePlan& plan,
      const TreeVerifyCarrySpec& carry,
      SparseLogitsBatch& out_sparse,
      std::vector<float>* out_fallback_logits,
      bool& out_used_sparse,
      std::string& err) {
    out_sparse.clear();
    out_used_sparse = false;
#if ANNUL_MUSE_HAS_GPU
    if (can_emit_sparse_lm_head()) {
      if (!forward_tree_verify_checked(slot_id, plan, &carry, out_fallback_logits, &out_sparse, err)) {
        return false;
      }
      out_used_sparse = out_sparse.valid();
      return true;
    }
#endif
    if (!out_fallback_logits) {
      err = "MuseGlimmerEngine: sparse tree verify carry logits unavailable without fallback buffer";
      return false;
    }
    return forward_tree_verify_checked(slot_id, plan, &carry, out_fallback_logits, nullptr, err);
  }

  [[nodiscard]] bool can_emit_sparse_lm_head() const noexcept {
    return sl_ready_ && force_exact_lm_head_depth_ == 0 &&
           opts_.lm_head_shortlist_mode != MuseLmHeadShortlistMode::Off;
  }

  bool forward_solospec_draft_checked(
      int32_t slot_id,
      int32_t pending_tok,
      int32_t committed_count,
      const solospec::SoloSpecCarryState* carry,
      std::vector<float>* out_logits,
      SparseLogitsBatch* out_sparse,
      std::vector<float>* out_hidden,
      std::string& err) {
    if (!model_loaded_ || !solospec_loaded_) {
      err = "MuseGlimmerEngine: model and SoloSpec adapter must be loaded";
      return false;
    }
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) {
      err = "MuseGlimmerEngine: invalid slot_id";
      return false;
    }
    const int32_t B = solospec_adapter_.config.block_size;
    if (B <= 0 || B > solospec::kMaxBlockSize || B > opts_.max_batch) {
      err = "MuseGlimmerEngine: SoloSpec block_size exceeds max_batch";
      return false;
    }
    if (pending_tok < 0 || pending_tok >= arch_.vocab_size) {
      err = "MuseGlimmerEngine: pending_tok out of vocab range";
      return false;
    }
    auto& s = slots_[static_cast<size_t>(slot_id)];
    if (s.pos + B > opts_.max_ctx) {
      err = "MuseGlimmerEngine: SoloSpec draft block exceeds max_ctx";
      return false;
    }
    return forward_solospec_draft_impl(
        slot_id, pending_tok, committed_count, carry, out_logits, out_sparse, out_hidden, err);
  }

  bool forward_tree_verify_checked(
      int32_t slot_id,
      const solospec::VellumTreePlan& plan,
      const TreeVerifyCarrySpec* carry,
      std::vector<float>* out_logits,
      SparseLogitsBatch* out_sparse,
      std::string& err) {
    if (!model_loaded_) {
      err = "MuseGlimmerEngine: model not loaded";
      return false;
    }
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) {
      err = "MuseGlimmerEngine: invalid slot_id";
      return false;
    }
    if (!plan.validate()) {
      err = "MuseGlimmerEngine: invalid VellumTreePlan";
      return false;
    }
    const int32_t C = (carry != nullptr) ? carry->n_nodes : 0;
    if (carry != nullptr && (C < 0 || C > kMaxGraphTokens)) {
      err = "MuseGlimmerEngine: invalid carry.n_nodes";
      return false;
    }
    const TreeVerifyCarrySpec* eff_carry = (C > 0) ? carry : nullptr;
    const int32_t M = plan.n_nodes + (eff_carry ? C : 0);
    if ((eff_carry != nullptr && M > kMaxGraphTokens) || M > opts_.max_batch) {
      err = eff_carry
          ? "MuseGlimmerEngine: verify + carry n_nodes exceeds kMaxGraphTokens/max_batch"
          : "MuseGlimmerEngine: VellumTreePlan n_nodes exceeds max_batch";
      return false;
    }
    if (eff_carry && eff_carry->apply_lora && !solospec_loaded_) {
      err = "MuseGlimmerEngine: SoloSpec adapter required when TreeVerifyCarrySpec::apply_lora is true";
      return false;
    }
    const auto& s = slots_[static_cast<size_t>(slot_id)];
    if (plan.base_pos != s.pos) {
      err = "MuseGlimmerEngine: tree plan base_pos (" + std::to_string(plan.base_pos) +
            ") does not match slot pos (" + std::to_string(s.pos) + ")";
      return false;
    }
    if (plan.base_pos + M > opts_.max_ctx) {
      err = eff_carry ? "MuseGlimmerEngine: tree plan + carry exceeds max_ctx"
                      : "MuseGlimmerEngine: tree plan exceeds max_ctx";
      return false;
    }
    if (eff_carry) {
      for (int32_t c = 0; c < C; ++c) {
        if (eff_carry->logical_pos[static_cast<size_t>(c)] < plan.base_pos ||
            eff_carry->logical_pos[static_cast<size_t>(c)] >= opts_.max_ctx) {
          err = "MuseGlimmerEngine: carry logical_pos out of range";
          return false;
        }
        if (M < 32 && (eff_carry->ancestry_mask[static_cast<size_t>(c)] >> static_cast<uint32_t>(M)) != 0u) {
          err = "MuseGlimmerEngine: carry ancestry_mask references node >= M";
          return false;
        }
        const auto count = eff_carry->soft_slots[static_cast<size_t>(c)].count;
        if (count < 0 || count > solospec::kMaxCarryTopK) {
          err = "MuseGlimmerEngine: carry count out of range";
          return false;
        }
        if (count == 0) {
          const int32_t tok = eff_carry->token_ids[static_cast<size_t>(c)];
          if (tok < 0 && !solospec_loaded_) {
            err = "MuseGlimmerEngine: negative carry token_id requires loaded SoloSpec mask_token_id";
            return false;
          }
          if (tok >= arch_.vocab_size) {
            err = "MuseGlimmerEngine: carry token_id out of vocab range";
            return false;
          }
        }
      }
    }
    return forward_tree_verify_impl(slot_id, plan, eff_carry, out_logits, out_sparse, err);
  }

  bool compact_tree_kv(
      int32_t slot_id,
      int32_t base_pos,
      int32_t n_nodes,
      std::span<const int32_t> accepted_path,
      std::span<const int32_t> accepted_tokens,
      std::string& err) {
    if (!model_loaded_) {
      err = "MuseGlimmerEngine: model not loaded";
      return false;
    }
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) {
      err = "MuseGlimmerEngine: invalid slot_id";
      return false;
    }
    const int32_t keep = static_cast<int32_t>(accepted_path.size());
    if (keep <= 0 || keep > solospec::kMaxBlockSize || keep > n_nodes ||
        static_cast<int32_t>(accepted_tokens.size()) != keep) {
      err = "MuseGlimmerEngine: invalid compact_tree_kv arguments";
      return false;
    }
    const auto& s = slots_[static_cast<size_t>(slot_id)];
    if (base_pos != s.pos) {
      err = "MuseGlimmerEngine: compact_tree_kv base_pos mismatch";
      return false;
    }
    for (int32_t idx : accepted_path) {
      if (idx < 0 || idx >= n_nodes) {
        err = "MuseGlimmerEngine: compact_tree_kv path node out of range";
        return false;
      }
    }
    return compact_tree_kv_impl(slot_id, base_pos, n_nodes, accepted_path, accepted_tokens, err);
  }

  bool compact_tree_kv(
      int32_t slot_id,
      const solospec::VellumTreePlan& plan,
      std::span<const int32_t> accepted_path,
      std::string& err) {
    std::vector<int32_t> toks;
    toks.reserve(accepted_path.size());
    for (int32_t idx : accepted_path) {
      if (idx < 0 || idx >= plan.n_nodes) {
        err = "MuseGlimmerEngine: accepted_path node index out of range";
        return false;
      }
      toks.push_back(plan.token_ids[static_cast<size_t>(idx)]);
    }
    return compact_tree_kv(slot_id, plan.base_pos, plan.n_nodes, accepted_path, toks, err);
  }

  // Strictly linear causal verify fast path (up to max_logit_rows / max_batch) without tree
  // bitmask limits or KV compaction. Writes KV contiguously at [base_pos .. base_pos + L - 1]
  // without advancing s.pos until commit_linear_verify(). Passing out_logits == nullptr with
  // out_argmax != nullptr skips full-vocab D2H (greedy reads only L * 4 bytes).
  bool forward_linear_verify(
      int32_t slot_id,
      std::span<const int32_t> tokens,
      std::vector<float>* out_logits,
      std::vector<int32_t>* out_argmax,
      std::string& err) {
    return forward_linear_verify_checked(slot_id, tokens, out_logits, nullptr, out_argmax, err);
  }

  // Sparse shortlist variant of forward_linear_verify: uses 2-bit shortlist for L <= sl_max_out_rows_
  // (up to 64 rows in <= 2 chunks, cutting DRAM & D2H vs dense), transparently falling back to
  // single-pass dense Q8_0 wmma64 for L > 64 or when shortlist/sparse output is unavailable.
  bool forward_linear_verify_sparse(
      int32_t slot_id,
      std::span<const int32_t> tokens,
      SparseLogitsBatch& out_sparse,
      std::vector<float>* out_fallback_logits,
      std::vector<int32_t>* out_argmax,
      bool& out_used_sparse,
      std::string& err) {
    out_sparse.clear();
    out_used_sparse = false;
#if ANNUL_MUSE_HAS_GPU
    if (can_emit_sparse_lm_head() &&
        tokens.size() <= sl_max_out_rows_) {
      if (!forward_linear_verify_checked(
              slot_id, tokens, out_fallback_logits, &out_sparse, out_argmax, err)) {
        return false;
      }
      out_used_sparse = out_sparse.valid();
      return true;
    }
#endif
    if (!out_fallback_logits && !out_argmax) {
      err = "MuseGlimmerEngine: linear verify requires fallback logits or argmax buffer";
      return false;
    }
    return forward_linear_verify_checked(
        slot_id, tokens, out_fallback_logits, nullptr, out_argmax, err);
  }

  // Commit the contiguous accepted prefix of a forward_linear_verify pass (zero KV copy!).
  bool commit_linear_verify(
      int32_t slot_id,
      int32_t base_pos,
      int32_t n_written,
      std::span<const int32_t> accepted_tokens,
      std::string& err) {
    if (!model_loaded_) {
      err = "MuseGlimmerEngine: model not loaded";
      return false;
    }
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) {
      err = "MuseGlimmerEngine: invalid slot_id";
      return false;
    }
    const int32_t keep = static_cast<int32_t>(accepted_tokens.size());
    if (keep <= 0 || n_written < keep || base_pos + n_written > opts_.max_ctx) {
      err = "MuseGlimmerEngine: invalid commit_linear_verify arguments";
      return false;
    }
    auto& s = slots_[static_cast<size_t>(slot_id)];
    if (base_pos != s.pos) {
      err = "MuseGlimmerEngine: commit_linear_verify base_pos mismatch";
      return false;
    }
    const int32_t tap_off = (s.last_lv_tap_row_off >= 0) ? s.last_lv_tap_row_off : 0;
#if ANNUL_MUSE_HAS_GPU
    if (dflash2_loaded_ && s.df_ctx_pos == base_pos) {
      if (!commit_dflash2_taps_aql(slot_id, keep, err, /*skipped=*/0, tap_off)) {
        return false;
      }
    }
#endif
    if (solospec_tail_fusion_loaded_) {
      const int32_t tap_row = tap_off + keep - 1;
#if ANNUL_MUSE_HAS_GPU
      if (ss_tf_scratch_.va != 0ull && s.ss_last_tap.va != 0ull) {
        const int32_t in_d = dev_tf_.num_taps * arch_.dim;
        const int32_t src_off = tap_row * in_d;
        const uint64_t src_va = ss_tf_scratch_.va + dev_tf_.tap_scratch_off;
        GpuBurst tap_burst(this, 2u);
        if (!tap_burst.emit(k_.tf_copy, static_cast<uint32_t>((in_d + 255) / 256), 1, 1, 256, 1, 1,
                            [&](GpuArgPacker& kp) {
                              return kp.push_ptr(src_va, err) && kp.push_ptr(s.ss_last_tap.va, err) &&
                                     kp.push<int32_t>(src_off, err) && kp.push<int32_t>(in_d, err);
                            }, err) ||
            !tap_burst.flush(err)) {
          return false;
        }
      }
#else
      if (!host_ss_tap_scratch_.empty()) {
        const size_t in_d = static_cast<size_t>(solospec_adapter_.tail_fusion.in_dim());
        const size_t off = static_cast<size_t>(tap_row) * in_d;
        if (off + in_d <= host_ss_tap_scratch_.size() && s.host_ss_last_tap.size() == in_d) {
          std::memcpy(s.host_ss_last_tap.data(), host_ss_tap_scratch_.data() + off, in_d * sizeof(float));
        }
      }
#endif
    }
    s.last_lv_tap_row_off = -1;
    s.pos = base_pos + keep;
    s.max_written_pos = std::max(s.max_written_pos, base_pos + n_written);
    s.cached_tokens.insert(s.cached_tokens.end(), accepted_tokens.begin(), accepted_tokens.end());
    touch_slot_state(s);
    return true;
  }

  struct BatchedDraftSlot {
    int32_t slot_id = -1;
    int32_t pending_tok = 0;
    int32_t width = 0;  // 2 <= width <= solospec_config().block_size
    const solospec::SoloSpecCarryState* carry = nullptr;
    int32_t committed_count = 0;
  };

  struct BatchedLinearVerifySlot {
    int32_t slot_id = -1;
    std::span<const int32_t> tokens;
  };

  // Multi-slot batched SoloSpec draft (B=1..8 callers fused into one M=sum(width)<=32 pass).
  // Each slot runs LoRA + block-local bidirectional attention strictly inside its own KV cache
  // without advancing s.pos. Supports both dense logits and sparse top-K shortlist readback.
  bool forward_solospec_draft_batch(
      std::span<const BatchedDraftSlot> reqs,
      std::vector<float>* out_logits,
      SparseLogitsBatch* out_sparse,
      bool& out_used_sparse,
      std::vector<float>* out_hidden,
      std::string& err) {
    if (out_sparse) out_sparse->clear();
    out_used_sparse = false;
    if (!model_loaded_ || !solospec_loaded_) {
      err = "MuseGlimmerEngine: model and SoloSpec adapter must be loaded";
      return false;
    }
    if (reqs.empty()) {
      err = "MuseGlimmerEngine: batched draft requires at least 1 slot";
      return false;
    }
    if (!out_logits && !out_sparse) {
      err = "MuseGlimmerEngine: batched draft requires logits or sparse output";
      return false;
    }
    int32_t total_m = 0;
    for (size_t i = 0; i < reqs.size(); ++i) {
      const auto& r = reqs[i];
      if (r.width < 2 || r.width > solospec_adapter_.config.block_size) {
        err = "MuseGlimmerEngine: batched draft width out of [2, block_size]";
        return false;
      }
      if (!validate_batched_slot_span(r.slot_id, r.width, reqs, i, err)) return false;
      total_m += r.width;
    }
    if (total_m > kMaxGraphTokens || total_m > opts_.max_batch) {
      err = "MuseGlimmerEngine: batched draft total rows exceeds kMaxGraphTokens/max_batch";
      return false;
    }
#if ANNUL_MUSE_HAS_GPU
    if (out_logits && total_m > static_cast<int32_t>(logit_cap_)) {
      err = "MuseGlimmerEngine: batched draft rows exceed max_logit_rows";
      return false;
    }
    const bool try_sparse = (out_sparse != nullptr && can_emit_sparse_lm_head() &&
                             static_cast<size_t>(total_m) <= sl_max_out_rows_);
    if (!try_sparse && !out_logits) {
      err = "MuseGlimmerEngine: batched draft sparse shortlist unavailable without fallback logits";
      return false;
    }
    if (!forward_solospec_draft_batch_impl(
            reqs, total_m, out_logits, try_sparse ? out_sparse : nullptr, out_hidden, err)) {
      return false;
    }
    out_used_sparse = (try_sparse && out_sparse->valid());
    return true;
#else
    if (!out_logits) {
      err = "MuseGlimmerEngine: host batched draft requires fallback logits";
      return false;
    }
    return forward_solospec_draft_batch_impl(reqs, total_m, out_logits, nullptr, out_hidden, err);
#endif
  }

  // Multi-slot batched causal linear verify (B=1..8 callers fused into one M=sum(K_b)<=32 pass).
  // Writes KV contiguously at [s.pos .. s.pos + K_b - 1] per slot without advancing s.pos until
  // commit_linear_verify() is called for each slot.
  bool forward_linear_verify_batch(
      std::span<const BatchedLinearVerifySlot> reqs,
      std::vector<float>* out_logits,
      SparseLogitsBatch* out_sparse,
      bool& out_used_sparse,
      std::vector<int32_t>* out_argmax,
      std::string& err) {
    if (out_sparse) out_sparse->clear();
    out_used_sparse = false;
    if (!model_loaded_) {
      err = "MuseGlimmerEngine: model not loaded";
      return false;
    }
    if (reqs.empty()) {
      err = "MuseGlimmerEngine: batched linear verify requires at least 1 slot";
      return false;
    }
    if (!out_logits && !out_sparse && !out_argmax) {
      err = "MuseGlimmerEngine: batched linear verify requires output buffer";
      return false;
    }
    int32_t total_m = 0;
    for (size_t i = 0; i < reqs.size(); ++i) {
      const auto& r = reqs[i];
      const int32_t L = static_cast<int32_t>(r.tokens.size());
      if (L <= 0) {
        err = "MuseGlimmerEngine: batched linear verify slot has empty tokens";
        return false;
      }
      if (!validate_batched_slot_span(r.slot_id, L, reqs, i, err)) return false;
      total_m += L;
    }
    if (total_m > kMaxGraphTokens || total_m > opts_.max_batch) {
      err = "MuseGlimmerEngine: batched linear verify total rows exceeds kMaxGraphTokens/max_batch";
      return false;
    }
#if ANNUL_MUSE_HAS_GPU
    if (out_logits && total_m > static_cast<int32_t>(logit_cap_)) {
      err = "MuseGlimmerEngine: batched linear verify rows exceed max_logit_rows";
      return false;
    }
    const bool try_sparse = (out_sparse != nullptr && can_emit_sparse_lm_head() &&
                             static_cast<size_t>(total_m) <= sl_max_out_rows_);
    if (!try_sparse && !out_logits && !out_argmax) {
      err = "MuseGlimmerEngine: batched linear verify sparse shortlist unavailable without fallback";
      return false;
    }
    if (!forward_linear_verify_batch_impl(
            reqs, total_m, out_logits, try_sparse ? out_sparse : nullptr, out_argmax, err)) {
      return false;
    }
    out_used_sparse = (try_sparse && out_sparse->valid());
    return true;
#else
    if (!out_logits && !out_argmax) {
      err = "MuseGlimmerEngine: host batched linear verify requires logits or argmax";
      return false;
    }
    return forward_linear_verify_batch_impl(reqs, total_m, out_logits, nullptr, out_argmax, err);
#endif
  }

 private:
  template <typename ReqT>
  bool validate_batched_slot_span(
      int32_t slot_id,
      int32_t width,
      std::span<const ReqT> reqs,
      size_t idx,
      std::string& err) const {
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) {
      err = "MuseGlimmerEngine: invalid slot_id in batch";
      return false;
    }
    for (size_t j = 0; j < idx; ++j) {
      if (reqs[j].slot_id == slot_id) {
        err = "MuseGlimmerEngine: duplicate slot_id in batch";
        return false;
      }
    }
    const auto& s = slots_[static_cast<size_t>(slot_id)];
    if (s.pos + width > opts_.max_ctx) {
      err = "MuseGlimmerEngine: batched slot exceeded max_ctx";
      return false;
    }
#if ANNUL_MUSE_HAS_GPU
    if (n_swa_layers_ > 0 && arch_.sliding_window > 0 &&
        width > swa_ring_cap_ - arch_.sliding_window) {
      err = "MuseGlimmerEngine: batched slot width exceeds SWA ring headroom";
      return false;
    }
#endif
    return true;
  }

  static void build_dense_refine_carry(
      const float* logits,
      int32_t B,
      int32_t V,
      int32_t Kref,
      solospec::SoloSpecCarryState& out_carry) {
    out_carry.clear();
    out_carry.valid_len = std::min(B, solospec::kMaxBlockSize);
    const int32_t K = std::clamp<int32_t>(Kref, 1, solospec::kMaxCarryTopK);
    std::vector<std::pair<float, int32_t>> top(static_cast<size_t>(K));
    for (int32_t j = 1; j < out_carry.valid_len; ++j) {
      const float* row = logits + static_cast<size_t>(j - 1) * static_cast<size_t>(V);
      int32_t n_top = 0;
      for (int32_t v = 0; v < V; ++v) {
        const float val = row[v];
        if (n_top < K) {
          top[static_cast<size_t>(n_top++)] = {val, v};
          if (n_top == K) {
            std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
          }
        } else if (val > top.back().first) {
          int32_t p = K - 1;
          while (p > 0 && val > top[static_cast<size_t>(p - 1)].first) {
            top[static_cast<size_t>(p)] = top[static_cast<size_t>(p - 1)];
            --p;
          }
          top[static_cast<size_t>(p)] = {val, v};
        }
      }
      if (n_top < K) {
        std::sort(top.begin(), top.begin() + n_top,
                  [](const auto& a, const auto& b) { return a.first > b.first; });
      }
      const float mx = (n_top > 0) ? top[0].first : 0.0f;
      double sm = 0.0;
      for (int32_t k = 0; k < n_top; ++k) {
        sm += std::exp(static_cast<double>(top[static_cast<size_t>(k)].first - mx));
      }
      if (sm > 0.0) {
        auto& sl = out_carry.slots[static_cast<size_t>(j)];
        sl.count = n_top;
        for (int32_t k = 0; k < n_top; ++k) {
          sl.entries[static_cast<size_t>(k)].token_id = top[static_cast<size_t>(k)].second;
          sl.entries[static_cast<size_t>(k)].prob =
              static_cast<float>(std::exp(static_cast<double>(top[static_cast<size_t>(k)].first - mx)) / sm);
        }
      }
    }
  }

  static void fill_soft_draft_rows(
      int32_t row_off,
      int32_t width,
      int32_t pending_tok,
      int32_t committed_count,
      int32_t mask_id,
      const solospec::SoloSpecCarryState* carry,
      std::vector<int32_t>& soft_toks,
      std::vector<float>& soft_probs,
      std::vector<int32_t>& soft_cnts) {
    constexpr int32_t Kmax = solospec::kMaxCarryTopK;
    soft_toks[static_cast<size_t>(row_off) * Kmax] = pending_tok;
    soft_probs[static_cast<size_t>(row_off) * Kmax] = 1.0f;
    soft_cnts[static_cast<size_t>(row_off)] = 1;
    const int32_t carry_limit = std::max(1, width - std::max(0, committed_count));
    for (int32_t j = 1; j < width; ++j) {
      const size_t dst = static_cast<size_t>(row_off + j);
      const int32_t src_idx = committed_count + j;
      const bool use_carry = (carry != nullptr) && (j < carry_limit) &&
                             (src_idx >= 0) && (src_idx < carry->valid_len) &&
                             (src_idx < solospec::kMaxBlockSize) &&
                             (carry->slots[static_cast<size_t>(src_idx)].count > 0);
      if (use_carry) {
        const auto& sl = carry->slots[static_cast<size_t>(src_idx)];
        const int32_t cnt = std::min(sl.count, Kmax);
        soft_cnts[dst] = sl.count;
        for (int32_t k = 0; k < cnt; ++k) {
          soft_toks[dst * Kmax + k] = sl.entries[static_cast<size_t>(k)].token_id;
          soft_probs[dst * Kmax + k] = sl.entries[static_cast<size_t>(k)].prob;
        }
      } else {
        soft_cnts[dst] = 1;
        soft_toks[dst * Kmax] = mask_id;
        soft_probs[dst * Kmax] = 1.0f;
      }
    }
  }

  bool forward_linear_verify_checked(
      int32_t slot_id,
      std::span<const int32_t> tokens,
      std::vector<float>* out_logits,
      SparseLogitsBatch* out_sparse,
      std::vector<int32_t>* out_argmax,
      std::string& err) {
    if (!model_loaded_) {
      err = "MuseGlimmerEngine: model not loaded";
      return false;
    }
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) {
      err = "MuseGlimmerEngine: invalid slot_id";
      return false;
    }
    const int32_t L = static_cast<int32_t>(tokens.size());
    if (L <= 0 || L > opts_.max_batch) {
      err = "MuseGlimmerEngine: linear verify length out of max_batch range";
      return false;
    }
#if ANNUL_MUSE_HAS_GPU
    if (L > static_cast<int32_t>(logit_cap_)) {
      err = "MuseGlimmerEngine: linear verify length exceeds max_logit_rows (" +
            std::to_string(logit_cap_) + ")";
      return false;
    }
    if (n_swa_layers_ > 0 && arch_.sliding_window > 0 &&
        L > swa_ring_cap_ - arch_.sliding_window) {
      err = "MuseGlimmerEngine: linear verify length exceeds SWA ring headroom";
      return false;
    }
#else
    if (n_swa_layers_ > 0 && arch_.sliding_window > 0 &&
        L > host_swa_ring_cap_ - arch_.sliding_window) {
      err = "MuseGlimmerEngine: linear verify length exceeds host SWA ring headroom";
      return false;
    }
#endif
    const auto& s = slots_[static_cast<size_t>(slot_id)];
    if (s.pos + L > opts_.max_ctx) {
      err = "MuseGlimmerEngine: linear verify exceeds max_ctx";
      return false;
    }
    for (int32_t tid : tokens) {
      if (tid < 0 || tid >= arch_.vocab_size) {
        err = "MuseGlimmerEngine: linear verify token_id out of vocab range";
        return false;
      }
    }
#if ANNUL_MUSE_HAS_GPU
    std::vector<int32_t> argmax_local;
    std::vector<int32_t>& am = out_argmax ? *out_argmax : argmax_local;
    if (!run_forward_aql(tokens, slot_id, {}, L, am, out_logits, err,
                           ForwardMode::LinearVerify, nullptr, nullptr, nullptr, false, out_sparse)) {
      return false;
    }
    if (solospec_tail_fusion_loaded_ || dflash2_loaded_) {
      slots_[static_cast<size_t>(slot_id)].last_lv_tap_row_off = 0;
    }
    return true;
#else
    std::vector<int32_t> argmax_local;
    std::vector<int32_t>& am = out_argmax ? *out_argmax : argmax_local;
    if (!forward_single_slot_chunk(slot_id, tokens, L, am, nullptr, err,
                                   /*advance_pos=*/false, out_logits)) {
      return false;
    }
    if (solospec_tail_fusion_loaded_ || dflash2_loaded_) {
      slots_[static_cast<size_t>(slot_id)].last_lv_tap_row_off = 0;
    }
    if (out_sparse) out_sparse->clear();
    return true;
#endif
  }
  static constexpr size_t align_up(size_t v, size_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
  }

  static float bf16_to_f32_host(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
  }

  static float f16_to_f32_host(uint16_t h) noexcept {
    const uint32_t s = (static_cast<uint32_t>(h) >> 15u) & 1u;
    const uint32_t e = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t m = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
      if (m == 0) u = s << 31u;
      else {
        uint32_t em = m, ee = 127u - 14u;
        while ((em & 0x400u) == 0u) { em <<= 1u; --ee; }
        em &= 0x3FFu;
        u = (s << 31u) | (ee << 23u) | (em << 13u);
      }
    } else if (e == 31u) {
      u = (s << 31u) | (0xFFu << 23u) | (m << 13u);
    } else {
      u = (s << 31u) | ((e + 112u) << 23u) | (m << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
  }

  static uint16_t f32_to_f16_host(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(float));
    const uint32_t s = (x >> 16u) & 0x8000u;
    int32_t e = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) {
      if (e < -10) return static_cast<uint16_t>(s);
      m |= 0x800000u;
      const uint32_t shift = static_cast<uint32_t>(14 - e);
      return static_cast<uint16_t>(s | ((m + (1u << (shift - 1u))) >> shift));
    }
    if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10u) | ((m + 0x1000u) >> 13u));
  }

  static uint16_t f32_to_bf16_host(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(float));
    const uint32_t lsb = (x >> 16u) & 1u;
    x += 0x7FFFu + lsb;
    return static_cast<uint16_t>(x >> 16u);
  }

  static void read_tensor_row_f32(const MuseTensorView& tv, size_t row, float* dst, size_t cols) noexcept {
    if (tv.dtype == MuseTensorDtype::BF16) {
      const uint16_t* p = reinterpret_cast<const uint16_t*>(tv.data) + row * cols;
      for (size_t c = 0; c < cols; ++c) dst[c] = bf16_to_f32_host(p[c]);
    } else if (tv.dtype == MuseTensorDtype::F16) {
      const uint16_t* p = reinterpret_cast<const uint16_t*>(tv.data) + row * cols;
      for (size_t c = 0; c < cols; ++c) dst[c] = f16_to_f32_host(p[c]);
    } else {
      const float* p = reinterpret_cast<const float*>(tv.data) + row * cols;
      std::memcpy(dst, p, cols * sizeof(float));
    }
  }

  // Exact OCP MXFP4 E2M1 + E8M0 block-32 quantizer (matches hardware v_perm_b32 decode!).
  static uint8_t quant_e2m1_nibble(float v) noexcept {
    const uint8_t sgn = (v < 0.0f) ? 8u : 0u;
    const float a = std::fabs(v);
    // OCP E2M1 positive levels: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    // Midpoints: {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}
    uint8_t mag = 0;
    if (a >= 5.0f) mag = 7u;
    else if (a >= 3.5f) mag = 6u;
    else if (a >= 2.5f) mag = 5u;
    else if (a >= 1.75f) mag = 4u;
    else if (a >= 1.25f) mag = 3u;
    else if (a >= 0.75f) mag = 2u;
    else if (a >= 0.25f) mag = 1u;
    return static_cast<uint8_t>(sgn | mag);
  }

  static void quant_row_mxfp4_soa(const float* src, size_t cols, uint8_t* dst_qs, uint8_t* dst_sc) noexcept {
    const size_t nblk = cols / 32u;
    for (size_t b = 0; b < nblk; ++b) {
      const float* blk = src + b * 32u;
      float amax = 0.0f;
      for (size_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(blk[i]));
      uint8_t e8m0 = 0;
      float inv_scale = 0.0f;
      if (amax > 0.0f) {
        // Choose smallest power-of-2 scale S = 2^(e - 127) such that amax / S <= 6.0.
        // Using exact IEEE-754 exponent of (amax / 6.0): ceil(log2(amax / 6.0))
        const float req = amax * (1.0f / 6.0f);
        int exp_i = 0;
        const float mant = std::frexp(req, &exp_i);  // req = mant * 2^exp_i, mant in [0.5, 1)
        // If mant == 0.5 then req = 2^(exp_i - 1) exact; else ceil is 2^exp_i
        const int pow2_exp = (mant == 0.5f) ? (exp_i - 1) : exp_i;
        const int biased = std::clamp(pow2_exp + 127, 1, 254);
        e8m0 = static_cast<uint8_t>(biased);
        const uint32_t inv_bits = static_cast<uint32_t>(254 - biased) << 23u;
        std::memcpy(&inv_scale, &inv_bits, sizeof(float));
      }
      dst_sc[b] = e8m0;
      uint8_t* qout = dst_qs + b * 16u;
      for (size_t i = 0; i < 16u; ++i) {
        const uint8_t n0 = quant_e2m1_nibble(blk[2 * i + 0] * inv_scale);
        const uint8_t n1 = quant_e2m1_nibble(blk[2 * i + 1] * inv_scale);
        qout[i] = static_cast<uint8_t>(n0 | (n1 << 4u));
      }
    }
  }

  static void quant_row_q8_soa(const float* src, size_t cols, int8_t* dst_qs, uint16_t* dst_sc) noexcept {
    const size_t nblk = cols / 32u;
    for (size_t b = 0; b < nblk; ++b) {
      const float* blk = src + b * 32u;
      float amax = 0.0f;
      for (size_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(blk[i]));
      const float d = amax * (1.0f / 127.0f);
      const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      dst_sc[b] = f32_to_f16_host(d);
      int8_t* qout = dst_qs + b * 32u;
      for (size_t i = 0; i < 32u; ++i) {
        const int32_t q = std::clamp(static_cast<int32_t>(std::lround(blk[i] * id)), -127, 127);
        qout[i] = static_cast<int8_t>(q);
      }
    }
  }

  bool load_from_archive(
      std::unique_ptr<MuseSafetensorsArchive> archive,
      const MuseGlimmerArchConfig& arch,
      std::string& err) {
    MuseModelWeights w{};
    if (!MuseGlimmerLoader::bind_base(*archive, arch, w, err)) return false;
    std::vector<uint8_t> keep_bf16_o_mask;
    if (!parse_muse_layer_spec(opts_.keep_bf16_o_proj, arch.n_layers, keep_bf16_o_mask, err)) return false;
    arch_ = arch;
    if (!configure_kv_layer_maps(err)) return false;
#if ANNUL_MUSE_HAS_GPU
    if (!init_kv_visits_and_loop_sidecar_aql(err)) return false;
    if (!upload_weights_aql(w, *archive, err)) return false;
    if (!alloc_runtime_state_aql(err)) return false;
    if (!build_mlp_down_transpose_gpu(err)) return false;
    archive->advise_dontneed_all();
#else
    swa_map_.assign(static_cast<size_t>(arch_.n_layers), -1);
    full_map_.assign(static_cast<size_t>(arch_.n_layers), -1);
    n_swa_layers_ = 0;
    n_full_layers_ = 0;
    for (int32_t i = 0; i < arch_.n_layers; ++i) {
      if (arch_.is_sliding[static_cast<size_t>(i)]) swa_map_[static_cast<size_t>(i)] = n_swa_layers_++;
      else full_map_[static_cast<size_t>(i)] = n_full_layers_++;
    }
    host_archive_ = std::move(archive);
    host_weights_ = std::move(w);
    alloc_runtime_state_host();
#endif
    model_loaded_ = true;
    return true;
  }

#if ANNUL_MUSE_HAS_GPU
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  using GpuKernelInfo = catalyst::AqlKernelInfo;
  using GpuBuf = catalyst::KfdBuffer;
  using GpuArgPacker = catalyst::KernargPacker;
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  using GpuKernelInfo = catalyst_cuda::CudaKernelInfo;
  struct GpuBuf {
    catalyst_cuda::CudaDeviceBuffer dev{};
    void* cpu_ptr = nullptr;
    uint64_t va = 0;
    size_t size = 0;
    [[nodiscard]] uint8_t* cpu_bytes() const noexcept { return nullptr; }
  };
  struct CudaArgPacker {
    std::array<uint64_t, 28> storage{};
    std::array<void*, 28> ptrs{};
    size_t count = 0;
    bool push_ptr(uint64_t va, std::string&) {
      storage[count] = va;
      ptrs[count] = &storage[count];
      ++count;
      return true;
    }
    template <typename T>
    bool push(T v, std::string&) {
      storage[count] = 0;
      std::memcpy(&storage[count], &v, sizeof(T));
      ptrs[count] = &storage[count];
      ++count;
      return true;
    }
  };
  using GpuArgPacker = CudaArgPacker;
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
  using GpuKernelInfo = catalyst_ze::ZeKernelInfo;
  struct GpuBuf {
    catalyst_ze::ZeDeviceBuffer dev{};
    void* cpu_ptr = nullptr;
    uint64_t va = 0;
    size_t size = 0;
    [[nodiscard]] uint8_t* cpu_bytes() const noexcept { return nullptr; }
  };
  using GpuArgPacker = catalyst_ze::ZeArgPacker;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  using GpuKernelInfo = catalyst_metal::MetalKernelInfo;
  struct GpuBuf {
    catalyst_metal::MetalUmaAlloc alloc{};
    void* cpu_ptr = nullptr;
    uint64_t va = 0;
    size_t size = 0;
    [[nodiscard]] uint8_t* cpu_bytes() const noexcept {
      return static_cast<uint8_t*>(cpu_ptr);
    }
  };
  struct MetalMuseArgPacker {
    catalyst_metal::MetalArgPacker packer{};
    bool push_ptr(uint64_t va, std::string&) {
      packer.push<uint64_t>(va);
      return true;
    }
    template <typename T>
    bool push(T v, std::string&) {
      packer.push<T>(v);
      return true;
    }
  };
  using GpuArgPacker = MetalMuseArgPacker;
#endif

  [[nodiscard]] bool gpu_ready() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return kfd_ != nullptr;
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    return cuda_ != nullptr;
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    return ze_ != nullptr;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return metal_ != nullptr;
#endif
  }

  bool gpu_alloc_readback(size_t bytes, size_t align, GpuBuf& out, std::string& err) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return kfd_->alloc_coherent_gtt(bytes, align, out, err);
#else
    return gpu_alloc(bytes, align, out, err);
#endif
  }

  bool gpu_alloc(size_t bytes, size_t align, GpuBuf& out, std::string& err) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return kfd_->alloc_coherent_uma(bytes, align, out, err);
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    (void)align;
    out = GpuBuf{};
    if (!cuda_->alloc_device(bytes, out.dev, err)) return false;
    out.va = out.dev.dptr;
    out.size = out.dev.size;
    return true;
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    out = GpuBuf{};
    const size_t al = std::max<size_t>(256u, align);
    if (!ze_->alloc_device_private(bytes, out.dev, err, al)) return false;
    ze_->track_device_alloc(out.dev.size);
    out.va = out.dev.va();
    out.size = out.dev.size;
    return true;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    (void)align;
    out = GpuBuf{};
    if (!metal_->alloc_shared(bytes, out.alloc, err)) return false;
    out.cpu_ptr = out.alloc.host_ptr;
    out.va = out.alloc.gpu_addr;
    out.size = out.alloc.size;
    return true;
#endif
  }

  // Private device-local VRAM (omits kAllocMemFlagPublic on discrete AMD GPUs so
  // multi-GiB weights/KV/scratch never pressure CPU-visible PCIe BAR aperture).
  bool gpu_alloc_device(size_t bytes, size_t align, GpuBuf& out, std::string& err) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (kfd_ && kfd_->is_discrete_vram() && k_.memcpy_bytes != nullptr && k_.memset_zero != nullptr) {
      return kfd_->alloc_device_local(bytes, align, out, err);
    }
    return kfd_->alloc_coherent_uma(bytes, align, out, err);
#else
    return gpu_alloc(bytes, align, out, err);
#endif
  }

  // CPU-cached coherent GTT for small host-written/host-read buffers (kernargs,
  // metadata tables, logits readback) — zero BAR aperture, fast cached CPU access.
  bool gpu_alloc_host(size_t bytes, size_t align, GpuBuf& out, std::string& err) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (kfd_ && kfd_->is_discrete_vram()) {
      return kfd_->alloc_host_staging(bytes, align, out, err);
    }
    return kfd_->alloc_coherent_uma(bytes, align, out, err);
#else
    return gpu_alloc(bytes, align, out, err);
#endif
  }

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  static constexpr size_t kVramStageBytes = 32ull << 20;
  static constexpr size_t kVramStageKaReserve = 4096u;

  bool ensure_vram_stage_aql(std::string& err) {
    if (vram_stage_buf_.valid()) return true;
    return kfd_->alloc_host_staging(
        kVramStageBytes + kVramStageKaReserve, 2ull << 20, vram_stage_buf_, err);
  }

  bool gpu_copy_bytes_aql(uint64_t dst_va, uint64_t src_va, size_t bytes, std::string& err) {
    if (bytes == 0u) return true;
    if (!k_.memcpy_bytes) {
      err = "MuseGlimmerEngine: HSACO missing k_muse_memcpy_bytes for private VRAM transfer";
      return false;
    }
    if (!ensure_vram_stage_aql(err)) return false;
    const size_t ka_off = kVramStageBytes;
    const uint32_t n_vec = static_cast<uint32_t>(std::min<uint64_t>(
        4096ull, std::max<uint64_t>(1ull, ((bytes + 15u) / 16u + 255u) / 256u)));
    catalyst::KernargPacker kp(
        *k_.memcpy_bytes,
        std::span<uint8_t>(vram_stage_buf_.cpu_bytes() + ka_off, k_.memcpy_bytes->kernarg_segment_size));
    if (!kp.push_ptr(dst_va, err) ||
        !kp.push_ptr(src_va, err) ||
        !kp.push<uint64_t>(static_cast<uint64_t>(bytes), err) ||
        !kp.finalize(n_vec, 1u, 1u, 256u, 1u, 1u, err, kfd_->hidden_kernarg_context())) {
      return false;
    }
    std::atomic_thread_fence(std::memory_order_release);
    return kfd_->submit_single_dispatch(
        hsaco_, *k_.memcpy_bytes, vram_stage_buf_.va + ka_off,
        n_vec, 1u, 1u, 256u, 1u, 1u, /*wait_completion=*/true, err);
  }

  bool gpu_zero_va_aql(uint64_t dst_va, size_t bytes, std::string& err) {
    if (bytes == 0u) return true;
    if (!k_.memset_zero) {
      err = "MuseGlimmerEngine: HSACO missing k_muse_memset_zero for private VRAM zero";
      return false;
    }
    if (!ensure_vram_stage_aql(err)) return false;
    const size_t ka_off = kVramStageBytes;
    const uint32_t n_vec = static_cast<uint32_t>(std::min<uint64_t>(
        4096ull, std::max<uint64_t>(1ull, ((bytes + 15u) / 16u + 255u) / 256u)));
    catalyst::KernargPacker kp(
        *k_.memset_zero,
        std::span<uint8_t>(vram_stage_buf_.cpu_bytes() + ka_off, k_.memset_zero->kernarg_segment_size));
    if (!kp.push_ptr(dst_va, err) ||
        !kp.push<uint64_t>(static_cast<uint64_t>(bytes), err) ||
        !kp.finalize(n_vec, 1u, 1u, 256u, 1u, 1u, err, kfd_->hidden_kernarg_context())) {
      return false;
    }
    std::atomic_thread_fence(std::memory_order_release);
    return kfd_->submit_single_dispatch(
        hsaco_, *k_.memset_zero, vram_stage_buf_.va + ka_off,
        n_vec, 1u, 1u, 256u, 1u, 1u, /*wait_completion=*/true, err);
  }

  bool gpu_h2d_va(uint64_t dst_va, const void* src, size_t bytes, std::string& err) {
    if (bytes == 0u) return true;
    if (!ensure_vram_stage_aql(err)) return false;
    const uint8_t* p = static_cast<const uint8_t*>(src);
    size_t done = 0u;
    while (done < bytes) {
      const size_t chunk = std::min(kVramStageBytes, bytes - done);
      std::memcpy(vram_stage_buf_.cpu_bytes(), p + done, chunk);
      if (!gpu_copy_bytes_aql(dst_va + done, vram_stage_buf_.va, chunk, err)) return false;
      done += chunk;
    }
    return true;
  }

  bool gpu_d2h_va(void* dst, uint64_t src_va, size_t bytes, std::string& err) {
    if (bytes == 0u) return true;
    if (!ensure_vram_stage_aql(err)) return false;
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0u;
    while (done < bytes) {
      const size_t chunk = std::min(kVramStageBytes, bytes - done);
      if (!gpu_copy_bytes_aql(vram_stage_buf_.va, src_va + done, chunk, err)) return false;
      std::atomic_thread_fence(std::memory_order_acquire);
      std::memcpy(p + done, vram_stage_buf_.cpu_bytes(), chunk);
      done += chunk;
    }
    return true;
  }
#endif

  void gpu_free(GpuBuf& buf) noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (kfd_) kfd_->free_buffer(buf);
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    if (cuda_ && buf.dev.valid()) cuda_->free_device(buf.dev);
    buf.va = 0;
    buf.size = 0;
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    if (ze_ && buf.dev.valid()) {
      ze_->track_device_free(buf.dev.size);
      ze_->free_buffer(buf.dev);
    }
    buf.va = 0;
    buf.size = 0;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (metal_ && buf.alloc.handle != nullptr) metal_->free_shared(buf.alloc);
    buf.cpu_ptr = nullptr;
    buf.va = 0;
    buf.size = 0;
#endif
  }

  bool gpu_zero(GpuBuf& buf, std::string& err) {
    if (buf.size == 0) return true;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (buf.cpu_ptr) {
      std::memset(buf.cpu_ptr, 0, buf.size);
      std::atomic_thread_fence(std::memory_order_release);
      return true;
    }
    if (buf.va != 0ull) return gpu_zero_va_aql(buf.va, buf.size, err);
    return true;
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    return cuda_->memset_d8(reinterpret_cast<void*>(static_cast<uintptr_t>(buf.va)), 0, buf.size, err);
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    return ze_->memset_d8(reinterpret_cast<void*>(static_cast<uintptr_t>(buf.va)), 0, buf.size, err);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    (void)err;
    if (buf.cpu_ptr) std::memset(buf.cpu_ptr, 0, buf.size);
    return true;
#endif
  }

  bool gpu_h2d(GpuBuf& dst, size_t off, const void* src, size_t bytes, std::string& err) {
    if (bytes == 0) return true;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (dst.cpu_ptr) {
      std::memcpy(dst.cpu_bytes() + off, src, bytes);
      std::atomic_thread_fence(std::memory_order_release);
      return true;
    }
    return gpu_h2d_va(dst.va + off, src, bytes, err);
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    return cuda_->copy_h2d(reinterpret_cast<void*>(static_cast<uintptr_t>(dst.va + off)), src, bytes, err);
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    return ze_->copy_h2d(reinterpret_cast<void*>(static_cast<uintptr_t>(dst.va + off)), src, bytes, err);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    (void)err;
    std::memcpy(dst.cpu_bytes() + off, src, bytes);
    std::atomic_thread_fence(std::memory_order_release);
    return true;
#endif
  }

  bool gpu_d2h(void* dst, const GpuBuf& src, size_t off, size_t bytes, std::string& err) {
    if (bytes == 0) return true;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (src.cpu_ptr) {
      std::atomic_thread_fence(std::memory_order_acquire);
      std::memcpy(dst, src.cpu_bytes() + off, bytes);
      return true;
    }
    return gpu_d2h_va(dst, src.va + off, bytes, err);
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    return cuda_->copy_d2h(dst, reinterpret_cast<const void*>(static_cast<uintptr_t>(src.va + off)), bytes, err);
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    return ze_->copy_d2h(dst, reinterpret_cast<const void*>(static_cast<uintptr_t>(src.va + off)), bytes, err);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    (void)err;
    std::atomic_thread_fence(std::memory_order_acquire);
    std::memcpy(dst, src.cpu_bytes() + off, bytes);
    return true;
#endif
  }

  struct GpuBurst {
    MuseGlimmerEngine* eng = nullptr;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    static constexpr size_t kTailKernargReserve = 4096u;
    static constexpr size_t kStage1KernargReserve = 512u * 1024u;
    std::vector<catalyst::AqlKernelDispatchPacket> pkts;
    size_t ka_start = 0;
    size_t ka_off = 0;
    size_t ka_limit = 0;
    catalyst::PrebakedAqlSequence* record_aql_seq = nullptr;
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    catalyst_cuda::PrebakedCudaSequence* record_cuda_seq = nullptr;
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    catalyst_ze::PrebakedZeSequence* record_ze_seq = nullptr;
    bool ze_started = false;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    catalyst_metal::MetalBurstBuilder mb;
    catalyst_metal::PrebakedMetalSequence* record_metal_seq = nullptr;
#endif
    explicit GpuBurst(MuseGlimmerEngine* e, size_t reserve_pkts = 256u, bool is_tail = false, bool is_stage1 = false)
        : eng(e)
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
        , mb(*e->metal_)
#endif
    {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      pkts.reserve(reserve_pkts);
      const size_t full_sz = e->kernarg_buf_.size;
      const size_t tail_base = (full_sz > kTailKernargReserve) ? (full_sz - kTailKernargReserve) : full_sz;
      const size_t st1_base = (tail_base > kStage1KernargReserve) ? (tail_base - kStage1KernargReserve) : tail_base;
      if (is_tail && full_sz > kTailKernargReserve) {
        ka_start = tail_base;
        ka_limit = full_sz;
      } else if (is_stage1 && tail_base > kStage1KernargReserve) {
        ka_start = st1_base;
        ka_limit = tail_base;
      } else {
        ka_start = 0u;
        ka_limit = st1_base;
      }
      ka_off = ka_start;
#else
      (void)reserve_pkts;
      (void)is_tail;
      (void)is_stage1;
#endif
    }

    bool flush(std::string& err, bool wait_completion = true) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      if (record_aql_seq != nullptr) {
        if (record_aql_seq->dispatches.empty()) return true;
        std::vector<catalyst::AqlKernelDispatchPacket> tmp;
        tmp.reserve(record_aql_seq->dispatches.size());
        for (const auto& d : record_aql_seq->dispatches) tmp.push_back(d.packet);
        catalyst::apply_burst_fence_scopes(tmp, 0ull);
        for (size_t i = 0; i < tmp.size(); ++i) {
          record_aql_seq->dispatches[i].packet = tmp[i];
        }
        return eng->kfd_->submit_prebaked(*record_aql_seq, wait_completion, err);
      }
      if (pkts.empty()) return true;
      if (!eng->kfd_->submit_raw_burst(pkts, wait_completion, err)) return false;
      pkts.clear();
      ka_off = ka_start;
      return true;
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (record_cuda_seq != nullptr) {
        if (!eng->cuda_->capture_sequence(*record_cuda_seq, err)) return false;
        return eng->cuda_->replay_sequence(*record_cuda_seq, wait_completion, err);
      }
      return wait_completion ? eng->cuda_->synchronize(err) : true;
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
      if (record_ze_seq != nullptr) {
        if (!record_ze_seq->cl.valid()) return true;
        if (!eng->ze_->close_command_list(record_ze_seq->cl, err)) return false;
        return eng->ze_->replay_sequence(*record_ze_seq, wait_completion, err);
      }
      if (!ze_started) return true;
      ze_started = false;
      return eng->ze_->execute_sync(eng->ze_burst_cl_, err);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      if (record_metal_seq != nullptr) {
        return eng->metal_->replay_sequence(*record_metal_seq, wait_completion, err);
      }
      return wait_completion ? mb.submit_and_wait(err) : mb.submit_async(err);
#endif
    }

    template <typename PackFn>
    bool emit(
        const GpuKernelInfo* ki,
        uint32_t gx, uint32_t gy, uint32_t gz,
        uint16_t bx, uint16_t by, uint16_t bz,
        PackFn&& pack_fn,
        std::string& err) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      const size_t align = std::max<size_t>(16u, ki->kernarg_segment_align);
      ka_off = align_up(ka_off, align);
      if (record_aql_seq != nullptr) {
        if (ka_off + ki->kernarg_segment_size > record_aql_seq->slab_bytes) {
          err = "Prebaked AQL sequence exceeded kernarg slab capacity";
          return false;
        }
        catalyst::KernargPacker kp(
            *ki, std::span<uint8_t>(record_aql_seq->slab_host_ptr + ka_off, ki->kernarg_segment_size));
        if (!pack_fn(kp) || !kp.finalize(gx, gy, gz, bx, by, bz, err, eng->kfd_->hidden_kernarg_context())) {
          return false;
        }
        catalyst::PrebakedDispatch disp{};
        if (!eng->kfd_->make_dispatch_packet(
                eng->hsaco_, *ki, record_aql_seq->slab_dev_va + ka_off, gx, gy, gz, bx, by, bz,
                disp.packet, err)) {
          return false;
        }
        disp.kernarg_offset = ka_off;
        disp.kernarg_size = ki->kernarg_segment_size;
        record_aql_seq->dispatches.push_back(disp);
        ka_off += ki->kernarg_segment_size;
        return true;
      }
      if (ka_off + ki->kernarg_segment_size > ka_limit) {
        if (!flush(err)) return false;
        ka_off = align_up(ka_off, align);
      }
      catalyst::KernargPacker kp(
          *ki, std::span<uint8_t>(eng->kernarg_buf_.cpu_bytes() + ka_off, ki->kernarg_segment_size));
      if (!pack_fn(kp) || !kp.finalize(gx, gy, gz, bx, by, bz, err, eng->kfd_->hidden_kernarg_context())) {
        return false;
      }
      catalyst::AqlKernelDispatchPacket pkt{};
      if (!eng->kfd_->make_dispatch_packet(
              eng->hsaco_, *ki, eng->kernarg_buf_.va + ka_off, gx, gy, gz, bx, by, bz, pkt, err)) {
        return false;
      }
      pkts.push_back(pkt);
      ka_off += ki->kernarg_segment_size;
      return true;
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      CudaArgPacker kp{};
      if (!pack_fn(kp)) return false;
      if (record_cuda_seq != nullptr) {
        const uint32_t data_off = static_cast<uint32_t>(record_cuda_seq->arg_blob.size());
        const uint32_t off_begin = static_cast<uint32_t>(record_cuda_seq->arg_offsets.size());
        record_cuda_seq->arg_blob.resize(static_cast<size_t>(data_off) + kp.count * sizeof(uint64_t));
        std::memcpy(record_cuda_seq->arg_blob.data() + data_off, kp.storage.data(), kp.count * sizeof(uint64_t));
        for (size_t i = 0; i < kp.count; ++i) {
          record_cuda_seq->arg_offsets.push_back(data_off + static_cast<uint32_t>(i * sizeof(uint64_t)));
        }
        catalyst_cuda::CudaDispatch disp{};
        disp.kernel = ki;
        disp.gx = gx;
        disp.gy = gy;
        disp.gz = gz;
        disp.bx = bx;
        disp.by = by;
        disp.bz = bz;
        disp.arg_data_offset = data_off;
        disp.arg_count = static_cast<uint32_t>(kp.count);
        disp.arg_offsets_begin = off_begin;
        record_cuda_seq->dispatches.push_back(disp);
        return true;
      }
      return eng->cuda_->launch_raw(*ki, gx, gy, gz, bx, by, bz, kp.ptrs.data(), err);
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
      if (record_ze_seq != nullptr) {
        if (!record_ze_seq->cl.valid()) {
          if (!eng->ze_->create_command_list(record_ze_seq->cl, err)) return false;
        }
        return eng->ze_->append_kernel(
            record_ze_seq->cl, ki, gx, gy, gz, bx, by, bz, pack_fn, err);
      }
      if (!ze_started) {
        if (!eng->ze_->reset_command_list(eng->ze_burst_cl_, err)) return false;
        ze_started = true;
      }
      return eng->ze_->append_kernel(
          eng->ze_burst_cl_, ki, gx, gy, gz, bx, by, bz, pack_fn, err);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      MetalMuseArgPacker kp{};
      if (!pack_fn(kp)) return false;
      kp.packer.finalize();
      if (record_metal_seq != nullptr) {
        const uint32_t arg_off = static_cast<uint32_t>(record_metal_seq->arg_blob.size());
        const uint32_t arg_sz = static_cast<uint32_t>(kp.packer.size());
        if (arg_sz > 0u) {
          record_metal_seq->arg_blob.insert(
              record_metal_seq->arg_blob.end(), kp.packer.data(), kp.packer.data() + arg_sz);
        }
        catalyst_metal::MetalDispatch disp{};
        disp.kernel = ki;
        disp.gx = gx;
        disp.gy = gy;
        disp.gz = gz;
        disp.bx = bx;
        disp.by = by;
        disp.bz = bz;
        disp.arg_offset = arg_off;
        disp.arg_size = arg_sz;
        disp.barrier = true;
        record_metal_seq->dispatches.push_back(disp);
        return true;
      }
      return mb.push(*ki, gx, gy, gz, bx, by, bz, kp.packer.data(), kp.packer.size(), true, err);
#endif
    }
  };

  struct KernelTable {
    const GpuKernelInfo* embed_norm = nullptr;
    const GpuKernelInfo* centered_rmsnorm = nullptr;
    const GpuKernelInfo* centered_rmsnorm_q8 = nullptr;
    const GpuKernelInfo* centered_rmsnorm_had128 = nullptr;
    const GpuKernelInfo* centered_rmsnorm_fitq2_prep_x = nullptr;
    const GpuKernelInfo* centered_rmsnorm_fitq2_prep_x_s4 = nullptr;
    const GpuKernelInfo* quant_x_q8_1 = nullptr;
    const GpuKernelInfo* post_res_pre_norm = nullptr;
    const GpuKernelInfo* post_res_pre_norm_had128 = nullptr;
    const GpuKernelInfo* post_res_pre_norm_fitq2_prep_x = nullptr;
    const GpuKernelInfo* post_res_pre_norm_fitq2_prep_x_s4 = nullptr;
    const GpuKernelInfo* mxfp4_gemv_m1 = nullptr;
    const GpuKernelInfo* mxfp4_gemv_m1_q8 = nullptr;
    const GpuKernelInfo* mxfp4_gemv_m2 = nullptr;
    const GpuKernelInfo* mxfp4_gemv_m3 = nullptr;
    const GpuKernelInfo* mxfp4_gemv_m4 = nullptr;
    const GpuKernelInfo* mxfp4_gemv_m5 = nullptr;
    const GpuKernelInfo* mxfp4_gemv_m6 = nullptr;
    const GpuKernelInfo* mxfp4_mlp_gu_swiglu_m1 = nullptr;
    const GpuKernelInfo* mxfp4_mlp_gu_swiglu_m1_q8 = nullptr;
    const GpuKernelInfo* mlp_gate_m1 = nullptr;
    const GpuKernelInfo* mlp_sparse_select = nullptr;
    const GpuKernelInfo* mlp_up_sparse_m1 = nullptr;
    const GpuKernelInfo* mlp_down_sparse_m1 = nullptr;
    const GpuKernelInfo* mlp_down_sparse_reduce = nullptr;
    const GpuKernelInfo* mlp_gate_score = nullptr;
    const GpuKernelInfo* mlp_gate_wmma_m8 = nullptr;
    const GpuKernelInfo* mlp_gate_wmma_m16 = nullptr;
    const GpuKernelInfo* mlp_sparse_compact = nullptr;
    const GpuKernelInfo* mlp_up_sparse_wmma_m8 = nullptr;
    const GpuKernelInfo* mlp_up_sparse_wmma_m16 = nullptr;
    const GpuKernelInfo* mlp_down_sparse_k32_m8 = nullptr;
    const GpuKernelInfo* mlp_down_sparse_k32_m16 = nullptr;
    const GpuKernelInfo* mlp_down_sparse_reduce_mn = nullptr;
    const GpuKernelInfo* mxfp4_wmma16 = nullptr;
    const GpuKernelInfo* mxfp4_wmma16_hw = nullptr;
    const GpuKernelInfo* mxfp4_wmma_1sg_n16_m8 = nullptr;
    const GpuKernelInfo* mxfp4_wmma_1sg_n16_m16 = nullptr;
    const GpuKernelInfo* mxfp4_wmma16_int8 = nullptr;
    const GpuKernelInfo* mxfp4_wmma32 = nullptr;
    const GpuKernelInfo* mxfp4_wmma32x64_bk128 = nullptr;
    const GpuKernelInfo* mxfp4_wmma32_int8 = nullptr;
    const GpuKernelInfo* mxfp4_wmma64 = nullptr;
    const GpuKernelInfo* mxfp4_mpp_m16 = nullptr;
    const GpuKernelInfo* mxfp4_mpp_m32 = nullptr;
    const GpuKernelInfo* mxfp4_mpp64 = nullptr;
    const GpuKernelInfo* mxfp4_wmma64_int8 = nullptr;
    const GpuKernelInfo* mxfp4_wmma128x64_int8 = nullptr;
    const GpuKernelInfo* q8_wmma16 = nullptr;
    const GpuKernelInfo* q8_wmma_1sg_n16_m16 = nullptr;
    const GpuKernelInfo* q8_wmma16_int8 = nullptr;
    const GpuKernelInfo* q8_wmma32_int8 = nullptr;
    const GpuKernelInfo* q8_wmma64_int8 = nullptr;
    const GpuKernelInfo* q8_gemv_m1_q8 = nullptr;
    const GpuKernelInfo* muse_q8_gemv_m1 = nullptr;
    const GpuKernelInfo* qk_norm_rope_kv = nullptr;
    const GpuKernelInfo* qk_norm_rope_kv_tq4 = nullptr;
    const GpuKernelInfo* qk_norm_rope_kv_tree = nullptr;
    const GpuKernelInfo* qk_norm_rope_kv_tree_tq4 = nullptr;
    const GpuKernelInfo* gqa16_wmma_attn_gate = nullptr;
    const GpuKernelInfo* gqa16_wmma_attn_gate_tq4 = nullptr;
    const GpuKernelInfo* gqa16_flash_split = nullptr;
    const GpuKernelInfo* gqa16_flash_split_tq4 = nullptr;
    const GpuKernelInfo* gqa16_flash_reduce_gate = nullptr;
    const GpuKernelInfo* gqa16_flash_reduce_gate_meta = nullptr;
    const GpuKernelInfo* gqa16_tree_attn_gate = nullptr;
    const GpuKernelInfo* gqa16_tree_attn_gate_tq4 = nullptr;
    const GpuKernelInfo* gqa16_flash_split_tree = nullptr;
    const GpuKernelInfo* gqa16_flash_split_tree_tq4 = nullptr;
    const GpuKernelInfo* gqa16_prefill_fa2 = nullptr;
    const GpuKernelInfo* gqa16_prefill_fa2_tq4 = nullptr;
    const GpuKernelInfo* pack_q_f16 = nullptr;
    const GpuKernelInfo* gqa16_prefill_fa2_mpp = nullptr;
    const GpuKernelInfo* gqa16_prefill_fa2_mpp_tq4 = nullptr;
    const GpuKernelInfo* gqa16_prefill_fa2_tq4_w8 = nullptr;
    const GpuKernelInfo* gqa16_prefill_fa2_tq4_w8_hads4 = nullptr;
    const GpuKernelInfo* gqa16_prefill_fa2_tq4_w8_fitq2 = nullptr;
    const GpuKernelInfo* gqa16_prefill_fa2_tq4_w8_fitq2_s4 = nullptr;
    const GpuKernelInfo* gqa16_prefill_fa2_f16_fitq2_s4 = nullptr;
    const GpuKernelInfo* gqa16_prefill_fa2_tq4_w8_sparse = nullptr;
    const GpuKernelInfo* select_sparse_pages_tq4 = nullptr;
    const GpuKernelInfo* build_kv_page_centroids_tq4 = nullptr;
    const GpuKernelInfo* gqa_generic_attn_gate = nullptr;
    const GpuKernelInfo* swiglu = nullptr;
    const GpuKernelInfo* swiglu_q8 = nullptr;
    const GpuKernelInfo* logit_softcap = nullptr;
    const GpuKernelInfo* rmsnorm = nullptr;
    const GpuKernelInfo* dflash_conv = nullptr;
    const GpuKernelInfo* dflash_qk_norm_rope = nullptr;
    const GpuKernelInfo* dflash_bidir_attn = nullptr;
    const GpuKernelInfo* topk_f32 = nullptr;
    const GpuKernelInfo* lora_down = nullptr;
    const GpuKernelInfo* lora_up_add = nullptr;
    const GpuKernelInfo* lora_down_m16 = nullptr;
    const GpuKernelInfo* lora_up_add_m16 = nullptr;
    const GpuKernelInfo* lora_down_wmma = nullptr;
    const GpuKernelInfo* lora_up_add_wmma = nullptr;
    const GpuKernelInfo* lora_down_f32 = nullptr;
    const GpuKernelInfo* lora_up_add_f32 = nullptr;
    const GpuKernelInfo* solospec_soft_embed = nullptr;
    const GpuKernelInfo* kv_tree_compact = nullptr;
    const GpuKernelInfo* kv_tree_compact_tq4 = nullptr;
    const GpuKernelInfo* kv_tree_compact64 = nullptr;
    const GpuKernelInfo* kv_tree_compact64_tq4 = nullptr;
    const GpuKernelInfo* kv_clone_2d = nullptr;
    const GpuKernelInfo* kv_clone_ring = nullptr;
    const GpuKernelInfo* gqa16_tree_shared = nullptr;
    const GpuKernelInfo* gqa16_tree_shared_tq4 = nullptr;
    const GpuKernelInfo* solospec_sparse_verify = nullptr;
    const GpuKernelInfo* tree_coupled_verify = nullptr;
    const GpuKernelInfo* dflash2_build_tree = nullptr;
    const GpuKernelInfo* dflash2_pack_lm_rows = nullptr;
    const GpuKernelInfo* dflash2_compact_taps = nullptr;
    const GpuKernelInfo* dflash_bidir_attn_tiled = nullptr;
    const GpuKernelInfo* dflash_conv_batch = nullptr;
    const GpuKernelInfo* dflash_qk_norm_rope_batch = nullptr;
    const GpuKernelInfo* dedup_force_ids = nullptr;
    const GpuKernelInfo* topk_sparse_f32 = nullptr;

    // Reused from hearth_aql_kernels.hpp
    const GpuKernelInfo* q8_gemv_m1 = nullptr;
    const GpuKernelInfo* q8_gemv_multi = nullptr;
    const GpuKernelInfo* q8_wmma64 = nullptr;
    const GpuKernelInfo* bf16_gemv_m1 = nullptr;
    const GpuKernelInfo* bf16_gemv_multi = nullptr;
    const GpuKernelInfo* bf16_wmma64 = nullptr;
    const GpuKernelInfo* argmax_f32 = nullptr;

    // Optional zero-scale 2-bit lm_head shortlist kernels (resolved softly for old modules).
    const GpuKernelInfo* fill_f32 = nullptr;
    const GpuKernelInfo* lm_head_1b_score = nullptr;
    const GpuKernelInfo* lm_head_2b_score_gather = nullptr;
    const GpuKernelInfo* lm_head_2b_score_batch = nullptr;
    const GpuKernelInfo* lm_head_2b_score_batch_1sg_m8 = nullptr;
    const GpuKernelInfo* lm_head_2b_score_batch_1sg_m16 = nullptr;
    const GpuKernelInfo* lm_head_2b_score_batch_m32 = nullptr;
    const GpuKernelInfo* lm_head_topk_radix = nullptr;
    const GpuKernelInfo* q8_gemv_gather = nullptr;

    // Optional AMD gfx1151 Had128+g128 INT4 / Had128+g256 INT8 prefill kernels (resolved softly).
    const GpuKernelInfo* pack_mxfp4_had128_q4 = nullptr;
    const GpuKernelInfo* quant_x_had128_q4 = nullptr;
    const GpuKernelInfo* swiglu_had128_q4 = nullptr;
    const GpuKernelInfo* mxfp4_wmma128x128_iu4 = nullptr;
    const GpuKernelInfo* pack_mxfp4_had128_q8_g256 = nullptr;
    const GpuKernelInfo* quant_x_had128_q8_g256 = nullptr;
    const GpuKernelInfo* swiglu_had128_q8_g256 = nullptr;
    const GpuKernelInfo* mxfp4_wmma128x128_iu8_g256 = nullptr;

    // Optional AMUSE001 v2 native Had128+g128 h75 MSE (s4 + FP16 scale) kernels.
    const GpuKernelInfo* quant_x_had128_q8_gsum = nullptr;
    const GpuKernelInfo* swiglu_had128_q8_gsum = nullptr;
    const GpuKernelInfo* quant_x_had128_s4_gsum = nullptr;
    const GpuKernelInfo* swiglu_had128_s4_gsum = nullptr;
    const GpuKernelInfo* had128s4_gemv_m1_q8 = nullptr;
    const GpuKernelInfo* had128s4_mlp_gu_swiglu_m1_q8 = nullptr;
    const GpuKernelInfo* had128s4_mlp_gu_swiglu_iu4 = nullptr;
    const GpuKernelInfo* had128s4_mlp_gu_swiglu64_iu4 = nullptr;
    const GpuKernelInfo* had128s4_mlp_gu_swiglu64_i8 = nullptr;
    const GpuKernelInfo* had128s4_wmma16_int8 = nullptr;
    const GpuKernelInfo* had128s4_wmma32_int8 = nullptr;
    const GpuKernelInfo* had128s4_wmma64_int8 = nullptr;
    const GpuKernelInfo* had128s4_wmma64x128_i8 = nullptr;
    const GpuKernelInfo* had128s4_wmma64x128_iu4 = nullptr;
    const GpuKernelInfo* had128s4_wmma128x128_iu4 = nullptr;
    const GpuKernelInfo* fwht128_f16 = nullptr;
    const GpuKernelInfo* swiglu_fwht128_f16 = nullptr;
    const GpuKernelInfo* had128s4_gemv_m1 = nullptr;
    const GpuKernelInfo* had128s4_mlp_gu_swiglu_m1 = nullptr;
    const GpuKernelInfo* had128s4_gemv_m2 = nullptr;
    const GpuKernelInfo* had128s4_gemv_m3 = nullptr;
    const GpuKernelInfo* had128s4_gemv_m4 = nullptr;
    const GpuKernelInfo* had128s4_gemv_m5 = nullptr;
    const GpuKernelInfo* had128s4_gemv_m6 = nullptr;
    const GpuKernelInfo* had128s4_wmma_1sg_n16_m8 = nullptr;
    const GpuKernelInfo* had128s4_wmma_1sg_n16_m16 = nullptr;
    const GpuKernelInfo* had128s4_wmma32x64_bk64 = nullptr;
    const GpuKernelInfo* had128s4_wmma32x64_bk128 = nullptr;
    const GpuKernelInfo* had128s4_wmma32_wide = nullptr;
    const GpuKernelInfo* had128s4_splitk_reduce = nullptr;

    // Optional House Tail Hidden-Fusion SoloSpec kernels (resolved softly for old modules).
    const GpuKernelInfo* tf_norm = nullptr;
    const GpuKernelInfo* tf_gemv = nullptr;
    const GpuKernelInfo* tf_gemv_bf16 = nullptr;
    const GpuKernelInfo* tf_norm_inject = nullptr;
    const GpuKernelInfo* tf_layer_mix = nullptr;
    const GpuKernelInfo* tf_bridge_rmsnorm = nullptr;
    const GpuKernelInfo* tf_gemm_m = nullptr;
    const GpuKernelInfo* tf_copy = nullptr;
    const GpuKernelInfo* tf_copy_from_path = nullptr;
    const GpuKernelInfo* solospec_refine_soft_carry = nullptr;
    const GpuKernelInfo* litetree_embed_cb = nullptr;
    const GpuKernelInfo* litetree_ctx_proj = nullptr;

    // Native Mix-A EXL3T16 + 256-Aligned Zero-Pad kernels.
    const GpuKernelInfo* exl3_prep_x = nullptr;
    const GpuKernelInfo* exl3_prep_x_pair = nullptr;
    const GpuKernelInfo* exl3_swiglu_prep_x = nullptr;
    const GpuKernelInfo* exl3_gemv_m1 = nullptr;
    const GpuKernelInfo* exl3_gemv_m1_l12 = nullptr;
    const GpuKernelInfo* exl3_b_gemv_m1_l12[4] = {nullptr, nullptr, nullptr, nullptr};
    const GpuKernelInfo* exl3_gemv_m1_l12_pair = nullptr;
    const GpuKernelInfo* exl3_wmma16 = nullptr;
    const GpuKernelInfo* exl3_wmma16_l12 = nullptr;
    const GpuKernelInfo* exl3_b_wmma16_l12[4] = {nullptr, nullptr, nullptr, nullptr};
    const GpuKernelInfo* exl3_wmma16_l12_pair = nullptr;
    const GpuKernelInfo* exl3_wmma64_regb_l12 = nullptr;
    const GpuKernelInfo* exl3_b_wmma64_regb_l12[4] = {nullptr, nullptr, nullptr, nullptr};
    const GpuKernelInfo* exl3_wmma64_regb_l12_pair = nullptr;
    const GpuKernelInfo* exl3_wmma64_sk = nullptr;
    const GpuKernelInfo* exl3_wmma64_sk_l12 = nullptr;
    const GpuKernelInfo* exl3_b_wmma64_sk_l12[4] = {nullptr, nullptr, nullptr, nullptr};
    const GpuKernelInfo* exl3_wmma64 = nullptr;
    const GpuKernelInfo* exl3_wmma64_l12 = nullptr;
    const GpuKernelInfo* exl3_b_wmma64_l12[4] = {nullptr, nullptr, nullptr, nullptr};
    const GpuKernelInfo* exl3_unrot_y = nullptr;
    const GpuKernelInfo* exl3_unrot_y_pair = nullptr;
    // Zero-recut EXL3T16 -> cb12_i8 (`IU8` WMMA + `dot4_i8`, `L=12`) kernels.
    const GpuKernelInfo* exl3_gemv_m1_cb12i8 = nullptr;
    const GpuKernelInfo* exl3_b_gemv_m1_cb12i8[4] = {nullptr, nullptr, nullptr, nullptr};
    const GpuKernelInfo* exl3_gemv_m1_cb12i8_pair = nullptr;
    const GpuKernelInfo* exl3_wmma16_cb12i8 = nullptr;
    const GpuKernelInfo* exl3_b_wmma16_cb12i8[4] = {nullptr, nullptr, nullptr, nullptr};
    const GpuKernelInfo* exl3_wmma16_cb12i8_pair = nullptr;
    const GpuKernelInfo* exl3_wmma32_regb_cb12i8 = nullptr;
    const GpuKernelInfo* exl3_b_wmma32_regb_cb12i8[4] = {nullptr, nullptr, nullptr, nullptr};
    const GpuKernelInfo* exl3_wmma32_regb_cb12i8_pair = nullptr;
    const GpuKernelInfo* exl3_wmma64_regb_cb12i8 = nullptr;
    const GpuKernelInfo* exl3_b_wmma64_regb_cb12i8[4] = {nullptr, nullptr, nullptr, nullptr};
    const GpuKernelInfo* exl3_wmma64_regb_cb12i8_pair = nullptr;
    // Native Mix-A-I8 (`EXL3I8\0\0`) INT8 WMMA + `dot4_i8` kernels.
    const GpuKernelInfo* exl3i8_prep_x = nullptr;
    const GpuKernelInfo* exl3i8_prep_x_pair = nullptr;
    const GpuKernelInfo* exl3i8_swiglu_prep_x = nullptr;
    const GpuKernelInfo* exl3i8_gemv_m1 = nullptr;
    const GpuKernelInfo* exl3i8_b_gemv_m1[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    const GpuKernelInfo* exl3i8_gemv_m1_pair = nullptr;
    const GpuKernelInfo* exl3i8_wmma16 = nullptr;
    const GpuKernelInfo* exl3i8_b_wmma16[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    const GpuKernelInfo* exl3i8_wmma16_pair = nullptr;
    const GpuKernelInfo* exl3i8_wmma32_regb = nullptr;
    const GpuKernelInfo* exl3i8_b_wmma32_regb[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    const GpuKernelInfo* exl3i8_wmma32_regb_pair = nullptr;
    const GpuKernelInfo* exl3i8_wmma64_regb = nullptr;
    const GpuKernelInfo* exl3i8_b_wmma64_regb[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    const GpuKernelInfo* exl3i8_wmma64_regb_pair = nullptr;
    const GpuKernelInfo* exl3i8_unrot_y = nullptr;
    const GpuKernelInfo* exl3i8_unrot_y_pair = nullptr;
    // Native FITQ2 (t2 / t2p5 / t3 / t3p5) zero-LDS IU8 WMMA + dot4_i8 kernels.
    const GpuKernelInfo* fitq2_prep_x = nullptr;
    const GpuKernelInfo* fitq2_prep_x_s4 = nullptr;
    const GpuKernelInfo* fitq2_swiglu_prep_x = nullptr;
    const GpuKernelInfo* fitq2_gemv_m1 = nullptr;
    const GpuKernelInfo* fitq2_t3_gemv_m1 = nullptr;
    const GpuKernelInfo* fitq2_t3p5_gemv_m1 = nullptr;
    const GpuKernelInfo* fitq2_gemv_m1_pair = nullptr;
    const GpuKernelInfo* fitq2_wmma16 = nullptr;
    const GpuKernelInfo* fitq2_t3_wmma16 = nullptr;
    const GpuKernelInfo* fitq2_t3p5_wmma16 = nullptr;
    const GpuKernelInfo* fitq2_wmma16_pair = nullptr;
    const GpuKernelInfo* fitq2_t3_wmma16_pair = nullptr;
    const GpuKernelInfo* fitq2_wmma32_regb = nullptr;
    const GpuKernelInfo* fitq2_t3_wmma32_regb = nullptr;
    const GpuKernelInfo* fitq2_t3p5_wmma32_regb = nullptr;
    const GpuKernelInfo* fitq2_wmma32_regb_pair = nullptr;
    const GpuKernelInfo* fitq2_t3_wmma32_regb_pair = nullptr;
    const GpuKernelInfo* fitq2_wmma64_regb = nullptr;
    const GpuKernelInfo* fitq2_t3_wmma64_regb = nullptr;
    const GpuKernelInfo* fitq2_t3p5_wmma64_regb = nullptr;
    const GpuKernelInfo* fitq2_wmma64_regb_pair = nullptr;
    const GpuKernelInfo* fitq2_t3_wmma64_regb_pair = nullptr;
    const GpuKernelInfo* fitq2_wmma128_prefill = nullptr;
    const GpuKernelInfo* fitq2_t3_wmma128_prefill = nullptr;
    const GpuKernelInfo* fitq2_t3p5_wmma128_prefill = nullptr;
    const GpuKernelInfo* fitq2_wmma128x64_prefill = nullptr;
    const GpuKernelInfo* fitq2_t3_wmma128x64_prefill = nullptr;
    const GpuKernelInfo* fitq2_t3p5_wmma128x64_prefill = nullptr;
    const GpuKernelInfo* fitq2_wmma128_iu4 = nullptr;
    const GpuKernelInfo* fitq2_t3_wmma128_iu4 = nullptr;
    const GpuKernelInfo* fitq2_t3p5_wmma128_iu4 = nullptr;
    const GpuKernelInfo* fitq2_t3_mlp_gu_swiglu_m1 = nullptr;
    const GpuKernelInfo* fitq2_t3_mlp_gu_swiglu_prep_x_m16 = nullptr;
    const GpuKernelInfo* fitq2_t3_mlp_gu_swiglu_prep_x_m32 = nullptr;
    const GpuKernelInfo* fitq2_t3_mlp_gu_swiglu_prep_x_m64 = nullptr;
    const GpuKernelInfo* fitq2_t3_mlp_gu_swiglu_prep_x_m128 = nullptr;
    const GpuKernelInfo* fitq2_t3_mlp_gu_swiglu_prep_x_m64_iu4 = nullptr;
    const GpuKernelInfo* fitq2_t3_mlp_gu_swiglu_prep_x_m128_iu4 = nullptr;
    const GpuKernelInfo* fitq2_reduce_splitk = nullptr;
#if defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    const GpuKernelInfo* fitq2_swiglu_prep_x_s4 = nullptr;
    const GpuKernelInfo* fitq2_dpas32_iu4 = nullptr;
    const GpuKernelInfo* fitq2_t3_dpas32_iu4 = nullptr;
    const GpuKernelInfo* fitq2_t3p5_dpas32_iu4 = nullptr;
    const GpuKernelInfo* fitq2_t3_dpas64_iu4 = nullptr;
    const GpuKernelInfo* fitq2_t3_mlp_gu_swiglu_prep_x_m32_iu4 = nullptr;
#endif
    const GpuKernelInfo* copy_cols_f32 = nullptr;

    // Gated Loop-Sidecar (4-Site GlimmerLoopCtrls) kernels.
    const GpuKernelInfo* loop_copy_rms = nullptr;
    const GpuKernelInfo* loop_messages = nullptr;
    const GpuKernelInfo* loop_ctrl_prep = nullptr;
    const GpuKernelInfo* loop_ctrl_down = nullptr;
    const GpuKernelInfo* loop_ctrl_apply = nullptr;
    const GpuKernelInfo* memcpy_bytes = nullptr;
    const GpuKernelInfo* memset_zero = nullptr;
  };

  bool resolve_kernels(std::string& err) {
    auto find_sub = [&](std::string_view needle, const GpuKernelInfo*& dst) -> bool {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      return metal_mod_.resolve(std::string(needle).c_str(), dst, err);
#else
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      const auto& list = hsaco_.parsed.kernels;
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      const auto& list = cubin_.kernels;
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
      const auto& list = ze_mod_.kernels;
#endif
      for (const auto& ki : list) {
        if (ki.name == needle ||
            (ki.name.size() > needle.size() && ki.name.compare(0, needle.size(), needle) == 0 &&
             ki.name[needle.size()] == '.')) {
          dst = &ki;
          return true;
        }
      }
      for (const auto& ki : list) {
        if (ki.name.find(needle) != std::string::npos) {
          dst = &ki;
          return true;
        }
      }
      err = "GPU module missing Muse kernel matching: " + std::string(needle);
      return false;
#endif
    };
    const bool common_ok =
        find_sub("k_muse_embed_norm", k_.embed_norm) &&
        find_sub("k_muse_centered_rmsnorm", k_.centered_rmsnorm) &&
        find_sub("k_muse_post_res_pre_norm", k_.post_res_pre_norm) &&
#if !defined(ANNUL_HAS_CATALYST_ZE) || !ANNUL_HAS_CATALYST_ZE
        find_sub("k_muse_mxfp4_gemv_m1", k_.mxfp4_gemv_m1) &&
        find_sub("k_muse_mxfp4_wmma16", k_.mxfp4_wmma16) &&
        find_sub("k_muse_mxfp4_wmma16_hw", k_.mxfp4_wmma16_hw) &&
        find_sub("k_muse_mxfp4_wmma64", k_.mxfp4_wmma64) &&
#endif
        find_sub("k_muse_q8_0_wmma16", k_.q8_wmma16) &&
        find_sub("k_muse_qk_norm_rope_kv_write", k_.qk_norm_rope_kv) &&
        find_sub("k_muse_qk_norm_rope_kv_write_tq4", k_.qk_norm_rope_kv_tq4) &&
        find_sub("k_muse_qk_norm_rope_kv_write_tree", k_.qk_norm_rope_kv_tree) &&
        find_sub("k_muse_qk_norm_rope_kv_write_tree_tq4", k_.qk_norm_rope_kv_tree_tq4) &&
        find_sub("k_muse_gqa16_wmma_attn_gate", k_.gqa16_wmma_attn_gate) &&
        find_sub("k_muse_gqa16_wmma_attn_gate_tq4", k_.gqa16_wmma_attn_gate_tq4) &&
        find_sub("k_muse_gqa16_flash_split", k_.gqa16_flash_split) &&
        find_sub("k_muse_gqa16_flash_split_tq4", k_.gqa16_flash_split_tq4) &&
        find_sub("k_muse_gqa16_flash_reduce_gate", k_.gqa16_flash_reduce_gate) &&
        find_sub("k_muse_gqa16_tree_attn_gate", k_.gqa16_tree_attn_gate) &&
        find_sub("k_muse_gqa16_tree_attn_gate_tq4", k_.gqa16_tree_attn_gate_tq4) &&
        find_sub("k_muse_gqa16_flash_split_tree", k_.gqa16_flash_split_tree) &&
        find_sub("k_muse_gqa16_flash_split_tree_tq4", k_.gqa16_flash_split_tree_tq4) &&
        find_sub("k_muse_gqa16_prefill_fa2", k_.gqa16_prefill_fa2) &&
        find_sub("k_muse_gqa16_prefill_fa2_tq4", k_.gqa16_prefill_fa2_tq4) &&
        find_sub("k_muse_gqa_generic_attn_gate", k_.gqa_generic_attn_gate) &&
        find_sub("k_muse_swiglu", k_.swiglu) &&
        find_sub("k_muse_logit_softcap", k_.logit_softcap) &&
        find_sub("k_muse_rmsnorm", k_.rmsnorm) &&
        find_sub("k_muse_dflash_conv", k_.dflash_conv) &&
        find_sub("k_muse_dflash_qk_norm_rope", k_.dflash_qk_norm_rope) &&
        find_sub("k_muse_dflash_bidir_attn", k_.dflash_bidir_attn) &&
        find_sub("k_muse_topk_f32", k_.topk_f32) &&
        find_sub("k_muse_lora_up_add", k_.lora_up_add) &&
        find_sub("k_muse_solospec_soft_embed", k_.solospec_soft_embed) &&
        find_sub("k_muse_kv_tree_compact", k_.kv_tree_compact) &&
        find_sub("k_muse_kv_tree_compact_tq4", k_.kv_tree_compact_tq4) &&
        find_sub("k_hearth_q8_0_gemv_m1", k_.q8_gemv_m1) &&
        find_sub("k_hearth_q8_0_gemv_multi", k_.q8_gemv_multi) &&
        find_sub("k_hearth_q8_0_wmma64", k_.q8_wmma64) &&
        find_sub("k_hearth_bf16_gemv_m1", k_.bf16_gemv_m1) &&
        find_sub("k_hearth_bf16_gemv_multi", k_.bf16_gemv_multi) &&
        find_sub("k_hearth_bf16_wmma64", k_.bf16_wmma64) &&
        find_sub("k_hearth_argmax_f32", k_.argmax_f32);
    auto try_find_sub = [&](std::string_view needle, const GpuKernelInfo*& dst) -> bool {
      const std::string saved_err = err;
      if (!find_sub(needle, dst)) {
        dst = nullptr;
        err = saved_err;
        return false;
      }
      return true;
    };
    sl_kernels_ready_ =
        try_find_sub("k_muse_fill_f32", k_.fill_f32) &&
        try_find_sub("k_muse_lm_head_1b_score", k_.lm_head_1b_score) &&
        try_find_sub("k_muse_lm_head_2b_score_gather", k_.lm_head_2b_score_gather) &&
        try_find_sub("k_muse_lm_head_2b_score_batch", k_.lm_head_2b_score_batch) &&
        try_find_sub("k_muse_lm_head_topk_radix", k_.lm_head_topk_radix) &&
        try_find_sub("k_muse_q8_0_gemv_gather", k_.q8_gemv_gather);
    (void)try_find_sub("k_muse_solospec_sparse_verify", k_.solospec_sparse_verify);
    (void)try_find_sub("k_muse_kv_tree_compact64", k_.kv_tree_compact64);
    (void)try_find_sub("k_muse_kv_tree_compact64_tq4", k_.kv_tree_compact64_tq4);
    (void)try_find_sub("k_muse_gqa16_tree_shared", k_.gqa16_tree_shared);
    (void)try_find_sub("k_muse_gqa16_tree_shared_tq4", k_.gqa16_tree_shared_tq4);
    (void)try_find_sub("k_muse_gqa16_flash_reduce_gate_meta", k_.gqa16_flash_reduce_gate_meta);
    (void)try_find_sub("k_muse_tree_coupled_verify", k_.tree_coupled_verify);
    (void)try_find_sub("k_muse_dflash2_build_tree", k_.dflash2_build_tree);
    (void)try_find_sub("k_muse_dflash2_pack_lm_rows", k_.dflash2_pack_lm_rows);
    (void)try_find_sub("k_muse_dflash2_compact_taps", k_.dflash2_compact_taps);
    (void)try_find_sub("k_muse_dflash_bidir_attn_tiled", k_.dflash_bidir_attn_tiled);
    (void)try_find_sub("k_muse_dflash_conv_batch", k_.dflash_conv_batch);
    (void)try_find_sub("k_muse_dflash_qk_norm_rope_batch", k_.dflash_qk_norm_rope_batch);
    (void)try_find_sub("k_muse_dedup_force_ids", k_.dedup_force_ids);
    (void)try_find_sub("k_muse_topk_sparse_f32", k_.topk_sparse_f32);
    (void)try_find_sub("k_muse_tail_fusion_norm", k_.tf_norm);
    (void)try_find_sub("k_muse_tail_fusion_gemv", k_.tf_gemv);
    (void)try_find_sub("k_muse_tail_fusion_gemv_bf16", k_.tf_gemv_bf16);
    (void)try_find_sub("k_muse_tail_fusion_norm_inject", k_.tf_norm_inject);
    (void)try_find_sub("k_muse_tail_fusion_layer_mix", k_.tf_layer_mix);
    (void)try_find_sub("k_muse_tail_fusion_bridge_rmsnorm", k_.tf_bridge_rmsnorm);
    (void)try_find_sub("k_muse_tail_fusion_gemm_m", k_.tf_gemm_m);
    (void)try_find_sub("k_muse_tail_fusion_copy", k_.tf_copy);
    (void)try_find_sub("k_muse_tail_fusion_copy_from_path", k_.tf_copy_from_path);
    (void)try_find_sub("k_muse_lora_down_m16", k_.lora_down_m16);
    (void)try_find_sub("k_muse_lora_up_add_m16", k_.lora_up_add_m16);
    (void)try_find_sub("k_muse_lora_down_wmma", k_.lora_down_wmma);
    (void)try_find_sub("k_muse_lora_up_add_wmma", k_.lora_up_add_wmma);
    (void)try_find_sub("k_muse_solospec_refine_soft_carry", k_.solospec_refine_soft_carry);
    (void)try_find_sub("k_muse_litetree_embed_cb", k_.litetree_embed_cb);
    (void)try_find_sub("k_muse_litetree_ctx_proj", k_.litetree_ctx_proj);
    if (!common_ok) return false;
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    (void)try_find_sub("k_muse_mxfp4_gemv_m2", k_.mxfp4_gemv_m2);
    (void)try_find_sub("k_muse_mxfp4_gemv_m3", k_.mxfp4_gemv_m3);
    (void)try_find_sub("k_muse_mxfp4_gemv_m4", k_.mxfp4_gemv_m4);
    (void)try_find_sub("k_muse_mxfp4_gemv_m5", k_.mxfp4_gemv_m5);
    (void)try_find_sub("k_muse_mxfp4_gemv_m6", k_.mxfp4_gemv_m6);
    (void)try_find_sub("k_muse_mxfp4_wmma_1sg_n16_m8", k_.mxfp4_wmma_1sg_n16_m8);
    (void)try_find_sub("k_muse_mxfp4_wmma_1sg_n16_m16", k_.mxfp4_wmma_1sg_n16_m16);
    (void)try_find_sub("k_muse_mxfp4_wmma32", k_.mxfp4_wmma32);
    (void)try_find_sub("k_muse_mxfp4_wmma32x64_bk128", k_.mxfp4_wmma32x64_bk128);
    (void)try_find_sub("k_muse_mxfp4_mpp_m16", k_.mxfp4_mpp_m16);
    (void)try_find_sub("k_muse_mxfp4_mpp_m32", k_.mxfp4_mpp_m32);
    (void)try_find_sub("k_muse_mxfp4_mpp64", k_.mxfp4_mpp64);
    (void)try_find_sub("k_muse_pack_q_f16", k_.pack_q_f16);
    (void)try_find_sub("k_muse_gqa16_prefill_fa2_mpp", k_.gqa16_prefill_fa2_mpp);
    (void)try_find_sub("k_muse_gqa16_prefill_fa2_mpp_tq4", k_.gqa16_prefill_fa2_mpp_tq4);
    (void)try_find_sub("k_muse_q8_0_wmma_1sg_n16_m16", k_.q8_wmma_1sg_n16_m16);
    (void)try_find_sub("k_muse_lm_head_2b_score_batch_1sg_m8", k_.lm_head_2b_score_batch_1sg_m8);
    (void)try_find_sub("k_muse_lm_head_2b_score_batch_1sg_m16", k_.lm_head_2b_score_batch_1sg_m16);
    (void)try_find_sub("k_muse_lm_head_2b_score_batch_m32", k_.lm_head_2b_score_batch_m32);
    (void)try_find_sub("k_muse_mxfp4_mlp_gate_m1", k_.mlp_gate_m1);
    (void)try_find_sub("k_muse_mlp_sparse_select", k_.mlp_sparse_select);
    (void)try_find_sub("k_muse_mxfp4_mlp_up_sparse_m1", k_.mlp_up_sparse_m1);
    (void)try_find_sub("k_muse_mxfp4_mlp_down_sparse_m1", k_.mlp_down_sparse_m1);
    (void)try_find_sub("k_muse_mlp_down_sparse_reduce", k_.mlp_down_sparse_reduce);
    (void)try_find_sub("k_muse_mlp_gate_score", k_.mlp_gate_score);
    (void)try_find_sub("k_muse_mxfp4_mlp_gate_wmma_m8", k_.mlp_gate_wmma_m8);
    (void)try_find_sub("k_muse_mxfp4_mlp_gate_wmma_m16", k_.mlp_gate_wmma_m16);
    (void)try_find_sub("k_muse_mlp_sparse_compact", k_.mlp_sparse_compact);
    (void)try_find_sub("k_muse_mxfp4_mlp_up_sparse_wmma_m8", k_.mlp_up_sparse_wmma_m8);
    (void)try_find_sub("k_muse_mxfp4_mlp_up_sparse_wmma_m16", k_.mlp_up_sparse_wmma_m16);
    (void)try_find_sub("k_muse_mxfp4_mlp_down_sparse_k32_m8", k_.mlp_down_sparse_k32_m8);
    (void)try_find_sub("k_muse_mxfp4_mlp_down_sparse_k32_m16", k_.mlp_down_sparse_k32_m16);
    (void)try_find_sub("k_muse_mlp_down_sparse_reduce_mn", k_.mlp_down_sparse_reduce_mn);
    (void)try_find_sub("k_muse_lora_down", k_.lora_down);
    (void)try_find_sub("k_muse_had128s4_wmma32x64_bk64", k_.had128s4_wmma32x64_bk64);
    had128s4_kernels_ready_ =
        try_find_sub("k_muse_fwht128_f16", k_.fwht128_f16) &&
        try_find_sub("k_muse_swiglu_fwht128_f16", k_.swiglu_fwht128_f16) &&
        try_find_sub("k_muse_had128s4_gemv_m1", k_.had128s4_gemv_m1) &&
        try_find_sub("k_muse_had128s4_mlp_gu_swiglu_m1", k_.had128s4_mlp_gu_swiglu_m1) &&
        try_find_sub("k_muse_had128s4_gemv_m2", k_.had128s4_gemv_m2) &&
        try_find_sub("k_muse_had128s4_gemv_m3", k_.had128s4_gemv_m3) &&
        try_find_sub("k_muse_had128s4_gemv_m4", k_.had128s4_gemv_m4) &&
        try_find_sub("k_muse_had128s4_gemv_m5", k_.had128s4_gemv_m5) &&
        try_find_sub("k_muse_had128s4_gemv_m6", k_.had128s4_gemv_m6) &&
        try_find_sub("k_muse_had128s4_wmma_1sg_n16_m8", k_.had128s4_wmma_1sg_n16_m8) &&
        try_find_sub("k_muse_had128s4_wmma_1sg_n16_m16", k_.had128s4_wmma_1sg_n16_m16) &&
        try_find_sub("k_muse_had128s4_wmma32x64_bk128", k_.had128s4_wmma32x64_bk128);
    exl3i8_kernels_ready_ =
        try_find_sub("k_muse_exl3i8_prep_x", k_.exl3i8_prep_x) &&
        try_find_sub("k_muse_exl3i8_gemv_m1", k_.exl3i8_gemv_m1) &&
        try_find_sub("k_muse_exl3i8_wmma16", k_.exl3i8_wmma16) &&
        try_find_sub("k_muse_exl3i8_wmma64_regb", k_.exl3i8_wmma64_regb) &&
        try_find_sub("k_muse_exl3i8_unrot_y", k_.exl3i8_unrot_y) &&
        try_find_sub("k_muse_copy_cols_f32", k_.copy_cols_f32);
    (void)try_find_sub("k_muse_exl3i8_prep_x_pair", k_.exl3i8_prep_x_pair);
    (void)try_find_sub("k_muse_exl3i8_swiglu_prep_x", k_.exl3i8_swiglu_prep_x);
    (void)try_find_sub("k_muse_exl3i8_gemv_m1_pair", k_.exl3i8_gemv_m1_pair);
    (void)try_find_sub("k_muse_exl3i8_wmma16_pair", k_.exl3i8_wmma16_pair);
    (void)try_find_sub("k_muse_exl3i8_wmma32_regb", k_.exl3i8_wmma32_regb);
    (void)try_find_sub("k_muse_exl3i8_wmma32_regb_pair", k_.exl3i8_wmma32_regb_pair);
    (void)try_find_sub("k_muse_exl3i8_wmma64_regb_pair", k_.exl3i8_wmma64_regb_pair);
    (void)try_find_sub("k_muse_exl3i8_unrot_y_pair", k_.exl3i8_unrot_y_pair);
    exl3_cb12i8_kernels_ready_ =
        (k_.exl3i8_prep_x != nullptr) &&
        try_find_sub("k_muse_exl3_gemv_m1_cb12i8", k_.exl3_gemv_m1_cb12i8) &&
        try_find_sub("k_muse_exl3_wmma16_cb12i8", k_.exl3_wmma16_cb12i8) &&
        try_find_sub("k_muse_exl3_wmma64_regb_cb12i8", k_.exl3_wmma64_regb_cb12i8) &&
        try_find_sub("k_muse_exl3_unrot_y", k_.exl3_unrot_y) &&
        (k_.copy_cols_f32 != nullptr);
    (void)try_find_sub("k_muse_exl3_wmma32_regb_cb12i8", k_.exl3_wmma32_regb_cb12i8);
    fitq2_kernels_ready_ =
        try_find_sub("k_muse_fitq2_prep_x", k_.fitq2_prep_x) &&
        try_find_sub("k_muse_fitq2_gemv_m1", k_.fitq2_gemv_m1) &&
        try_find_sub("k_muse_fitq2_wmma16", k_.fitq2_wmma16) &&
        try_find_sub("k_muse_fitq2_wmma64_regb", k_.fitq2_wmma64_regb);
    (void)try_find_sub("k_muse_fitq2_swiglu_prep_x", k_.fitq2_swiglu_prep_x);
    (void)try_find_sub("k_muse_fitq2_t3_gemv_m1", k_.fitq2_t3_gemv_m1);
    (void)try_find_sub("k_muse_fitq2_t3p5_gemv_m1", k_.fitq2_t3p5_gemv_m1);
    (void)try_find_sub("k_muse_fitq2_gemv_m1_pair", k_.fitq2_gemv_m1_pair);
    (void)try_find_sub("k_muse_fitq2_t3_wmma16", k_.fitq2_t3_wmma16);
    (void)try_find_sub("k_muse_fitq2_t3p5_wmma16", k_.fitq2_t3p5_wmma16);
    (void)try_find_sub("k_muse_fitq2_wmma16_pair", k_.fitq2_wmma16_pair);
    (void)try_find_sub("k_muse_fitq2_t3_wmma16_pair", k_.fitq2_t3_wmma16_pair);
    (void)try_find_sub("k_muse_fitq2_wmma32_regb", k_.fitq2_wmma32_regb);
    (void)try_find_sub("k_muse_fitq2_t3_wmma32_regb", k_.fitq2_t3_wmma32_regb);
    (void)try_find_sub("k_muse_fitq2_t3p5_wmma32_regb", k_.fitq2_t3p5_wmma32_regb);
    (void)try_find_sub("k_muse_fitq2_wmma32_regb_pair", k_.fitq2_wmma32_regb_pair);
    (void)try_find_sub("k_muse_fitq2_t3_wmma32_regb_pair", k_.fitq2_t3_wmma32_regb_pair);
    (void)try_find_sub("k_muse_fitq2_t3_wmma64_regb", k_.fitq2_t3_wmma64_regb);
    (void)try_find_sub("k_muse_fitq2_t3p5_wmma64_regb", k_.fitq2_t3p5_wmma64_regb);
    (void)try_find_sub("k_muse_fitq2_wmma64_regb_pair", k_.fitq2_wmma64_regb_pair);
    (void)try_find_sub("k_muse_fitq2_t3_wmma64_regb_pair", k_.fitq2_t3_wmma64_regb_pair);
    (void)try_find_sub("k_muse_fitq2_t3_mlp_gu_swiglu_m1", k_.fitq2_t3_mlp_gu_swiglu_m1);
    (void)try_find_sub("k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m16", k_.fitq2_t3_mlp_gu_swiglu_prep_x_m16);
    k_.fitq2_t3_mlp_gu_swiglu_prep_x_m32 = nullptr;
    k_.fitq2_t3_mlp_gu_swiglu_prep_x_m64 = nullptr;
    (void)try_find_sub("k_muse_fitq2_reduce_splitk", k_.fitq2_reduce_splitk);
    err.clear();
    return find_sub("k_muse_mxfp4_mlp_gu_swiglu_m1", k_.mxfp4_mlp_gu_swiglu_m1) &&
           find_sub("k_muse_q8_0_gemv_m1", k_.muse_q8_gemv_m1);
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    (void)try_find_sub("k_muse_centered_rmsnorm_q8", k_.centered_rmsnorm_q8);
    (void)try_find_sub("k_muse_quant_x_q8_1", k_.quant_x_q8_1);
    (void)try_find_sub("k_muse_swiglu_q8", k_.swiglu_q8);
    (void)try_find_sub("k_muse_copy_cols_f32", k_.copy_cols_f32);
    (void)try_find_sub("k_muse_lora_down", k_.lora_down);
    (void)try_find_sub("k_muse_lora_down_f32", k_.lora_down_f32);
    (void)try_find_sub("k_muse_lora_up_add_f32", k_.lora_up_add_f32);
    fitq2_kernels_ready_ =
        try_find_sub("k_muse_fitq2_prep_x", k_.fitq2_prep_x) &&
        try_find_sub("k_muse_fitq2_gemv_m1", k_.fitq2_gemv_m1) &&
        try_find_sub("k_muse_fitq2_dpas16_ks", k_.fitq2_wmma16) &&
        try_find_sub("k_muse_fitq2_dpas32_ks", k_.fitq2_wmma64_regb);
    (void)try_find_sub("k_muse_fitq2_swiglu_prep_x", k_.fitq2_swiglu_prep_x);
    (void)try_find_sub("k_muse_fitq2_t3_gemv_m1", k_.fitq2_t3_gemv_m1);
    (void)try_find_sub("k_muse_fitq2_t3p5_gemv_m1", k_.fitq2_t3p5_gemv_m1);
    (void)try_find_sub("k_muse_fitq2_gemv_m1_pair", k_.fitq2_gemv_m1_pair);
    (void)try_find_sub("k_muse_fitq2_t3_dpas16_ks", k_.fitq2_t3_wmma16);
    (void)try_find_sub("k_muse_fitq2_t3p5_dpas16_ks", k_.fitq2_t3p5_wmma16);
    (void)try_find_sub("k_muse_fitq2_dpas32_ks", k_.fitq2_wmma32_regb);
    (void)try_find_sub("k_muse_fitq2_t3_dpas32_ks", k_.fitq2_t3_wmma32_regb);
    (void)try_find_sub("k_muse_fitq2_t3p5_dpas32_ks", k_.fitq2_t3p5_wmma32_regb);
    (void)try_find_sub("k_muse_fitq2_t3_dpas32_ks", k_.fitq2_t3_wmma64_regb);
    (void)try_find_sub("k_muse_fitq2_t3p5_dpas32_ks", k_.fitq2_t3p5_wmma64_regb);
    (void)try_find_sub("k_muse_fitq2_dpas16_pair", k_.fitq2_wmma16_pair);
    // For M > 16 on Catalyst-ZE, prefer two specialized single-matrix 0-spill dpas32_ks launches
    // (1 weight read per 32 rows) over the 2x16 pair fallback.
    k_.fitq2_wmma32_regb_pair = nullptr;
    k_.fitq2_wmma64_regb_pair = nullptr;
    (void)try_find_sub("k_muse_fitq2_reduce_splitk", k_.fitq2_reduce_splitk);
    (void)try_find_sub("k_muse_fitq2_prep_x_s4", k_.fitq2_prep_x_s4);
    (void)try_find_sub("k_muse_fitq2_swiglu_prep_x_s4", k_.fitq2_swiglu_prep_x_s4);
    (void)try_find_sub("k_muse_fitq2_dpas32_iu4", k_.fitq2_dpas32_iu4);
    (void)try_find_sub("k_muse_fitq2_t3_dpas32_iu4", k_.fitq2_t3_dpas32_iu4);
    (void)try_find_sub("k_muse_fitq2_t3p5_dpas32_iu4", k_.fitq2_t3p5_dpas32_iu4);
    (void)try_find_sub("k_muse_fitq2_t3_dpas64_iu4", k_.fitq2_t3_dpas64_iu4);
    (void)try_find_sub("k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m32_iu4",
                       k_.fitq2_t3_mlp_gu_swiglu_prep_x_m32_iu4);
    loop_kernels_ready_ =
        try_find_sub("k_muse_loop_copy_rms", k_.loop_copy_rms) &&
        try_find_sub("k_muse_loop_messages", k_.loop_messages) &&
        try_find_sub("k_muse_loop_ctrl_prep", k_.loop_ctrl_prep) &&
        try_find_sub("k_muse_loop_ctrl_down", k_.loop_ctrl_down) &&
        try_find_sub("k_muse_loop_ctrl_apply", k_.loop_ctrl_apply) &&
        (k_.copy_cols_f32 != nullptr);
    err.clear();
    return fitq2_kernels_ready_;
#else
    (void)find_sub("k_muse_lora_down_f32", k_.lora_down_f32);
    (void)find_sub("k_muse_lora_up_add_f32", k_.lora_up_add_f32);
    (void)find_sub("k_muse_mxfp4_wmma32_int8", k_.mxfp4_wmma32_int8);
    (void)find_sub("k_muse_q8_0_wmma32_int8", k_.q8_wmma32_int8);
    (void)try_find_sub("k_muse_q8_0_wmma64_int8", k_.q8_wmma64_int8);
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
    (void)try_find_sub("k_muse_gqa16_prefill_fa2_tq4_w8", k_.gqa16_prefill_fa2_tq4_w8);
    (void)try_find_sub("k_muse_gqa16_prefill_fa2_tq4_w8_hads4", k_.gqa16_prefill_fa2_tq4_w8_hads4);
    (void)try_find_sub("k_muse_gqa16_prefill_fa2_tq4_w8_sparse", k_.gqa16_prefill_fa2_tq4_w8_sparse);
    (void)try_find_sub("k_muse_select_sparse_pages_tq4", k_.select_sparse_pages_tq4);
    (void)try_find_sub("k_muse_build_kv_page_centroids_tq4", k_.build_kv_page_centroids_tq4);
    iu4_kernels_ready_ =
        try_find_sub("k_muse_pack_mxfp4_had128_q4", k_.pack_mxfp4_had128_q4) &&
        try_find_sub("k_muse_quant_x_had128_q4", k_.quant_x_had128_q4) &&
        try_find_sub("k_muse_swiglu_had128_q4", k_.swiglu_had128_q4) &&
        try_find_sub("k_muse_mxfp4_wmma128x128_iu4", k_.mxfp4_wmma128x128_iu4);
    iu8_g256_kernels_ready_ =
        try_find_sub("k_muse_pack_mxfp4_had128_q8_g256", k_.pack_mxfp4_had128_q8_g256) &&
        try_find_sub("k_muse_quant_x_had128_q8_g256", k_.quant_x_had128_q8_g256) &&
        try_find_sub("k_muse_swiglu_had128_q8_g256", k_.swiglu_had128_q8_g256) &&
        try_find_sub("k_muse_mxfp4_wmma128x128_iu8_g256", k_.mxfp4_wmma128x128_iu8_g256);
    (void)try_find_sub("k_muse_lora_down", k_.lora_down);
    (void)try_find_sub("k_muse_had128s4_wmma32x64_bk64", k_.had128s4_wmma32x64_bk64);
    had128s4_kernels_ready_ =
        try_find_sub("k_muse_quant_x_had128_q8_gsum", k_.quant_x_had128_q8_gsum) &&
        try_find_sub("k_muse_swiglu_had128_q8_gsum", k_.swiglu_had128_q8_gsum) &&
        try_find_sub("k_muse_had128s4_gemv_m1_q8", k_.had128s4_gemv_m1_q8) &&
        try_find_sub("k_muse_had128s4_mlp_gu_swiglu_m1_q8", k_.had128s4_mlp_gu_swiglu_m1_q8) &&
        try_find_sub("k_muse_had128s4_wmma16_int8", k_.had128s4_wmma16_int8) &&
        try_find_sub("k_muse_had128s4_wmma32_int8", k_.had128s4_wmma32_int8) &&
        try_find_sub("k_muse_had128s4_wmma64_int8", k_.had128s4_wmma64_int8);
    had128s4_iu4_kernels_ready_ =
        had128s4_kernels_ready_ &&
        try_find_sub("k_muse_quant_x_had128_s4_gsum", k_.quant_x_had128_s4_gsum) &&
        try_find_sub("k_muse_swiglu_had128_s4_gsum", k_.swiglu_had128_s4_gsum) &&
        try_find_sub("k_muse_had128s4_wmma128x128_iu4", k_.had128s4_wmma128x128_iu4);
    (void)try_find_sub("k_muse_mxfp4_mlp_gate_m1_q8", k_.mlp_gate_m1);
    (void)try_find_sub("k_muse_mlp_sparse_select", k_.mlp_sparse_select);
    (void)try_find_sub("k_muse_mxfp4_mlp_up_sparse_m1_q8", k_.mlp_up_sparse_m1);
    (void)try_find_sub("k_muse_mxfp4_mlp_down_sparse_m1", k_.mlp_down_sparse_m1);
    (void)try_find_sub("k_muse_mlp_down_sparse_reduce", k_.mlp_down_sparse_reduce);
    (void)try_find_sub("k_muse_had128s4_splitk_reduce", k_.had128s4_splitk_reduce);
    (void)try_find_sub("k_muse_had128s4_wmma32_wide", k_.had128s4_wmma32_wide);
    (void)try_find_sub("k_muse_centered_rmsnorm_had128", k_.centered_rmsnorm_had128);
    (void)try_find_sub("k_muse_post_res_pre_norm_had128", k_.post_res_pre_norm_had128);
    (void)try_find_sub("k_muse_had128s4_mlp_gu_swiglu_iu4", k_.had128s4_mlp_gu_swiglu_iu4);
    (void)try_find_sub("k_muse_had128s4_mlp_gu_swiglu64_iu4", k_.had128s4_mlp_gu_swiglu64_iu4);
    (void)try_find_sub("k_muse_had128s4_mlp_gu_swiglu64_i8", k_.had128s4_mlp_gu_swiglu64_i8);
    (void)try_find_sub("k_muse_had128s4_wmma64x128_i8", k_.had128s4_wmma64x128_i8);
    (void)try_find_sub("k_muse_had128s4_wmma64x128_iu4", k_.had128s4_wmma64x128_iu4);
    (void)try_find_sub("k_muse_kv_clone_2d", k_.kv_clone_2d);
    (void)try_find_sub("k_muse_kv_clone_ring", k_.kv_clone_ring);
    (void)try_find_sub("k_muse_memcpy_bytes", k_.memcpy_bytes);
    (void)try_find_sub("k_muse_memset_zero", k_.memset_zero);
    exl3_kernels_ready_ =
        try_find_sub("k_muse_exl3_prep_x", k_.exl3_prep_x) &&
        try_find_sub("k_muse_exl3_gemv_m1", k_.exl3_gemv_m1) &&
        try_find_sub("k_muse_exl3_wmma64", k_.exl3_wmma64) &&
        try_find_sub("k_muse_exl3_unrot_y", k_.exl3_unrot_y) &&
        try_find_sub("k_muse_copy_cols_f32", k_.copy_cols_f32);
    (void)try_find_sub("k_muse_exl3_prep_x_pair", k_.exl3_prep_x_pair);
    (void)try_find_sub("k_muse_exl3_swiglu_prep_x", k_.exl3_swiglu_prep_x);
    (void)try_find_sub("k_muse_exl3_gemv_m1_l12", k_.exl3_gemv_m1_l12);
    (void)try_find_sub("k_muse_exl3_gemv_m1_l12_pair", k_.exl3_gemv_m1_l12_pair);
    (void)try_find_sub("k_muse_exl3_wmma16", k_.exl3_wmma16);
    (void)try_find_sub("k_muse_exl3_wmma16_l12", k_.exl3_wmma16_l12);
    (void)try_find_sub("k_muse_exl3_wmma16_l12_pair", k_.exl3_wmma16_l12_pair);
    (void)try_find_sub("k_muse_exl3_wmma64_regb_l12", k_.exl3_wmma64_regb_l12);
    (void)try_find_sub("k_muse_exl3_wmma64_regb_l12_pair", k_.exl3_wmma64_regb_l12_pair);
    (void)try_find_sub("k_muse_exl3_wmma64_sk", k_.exl3_wmma64_sk);
    (void)try_find_sub("k_muse_exl3_wmma64_sk_l12", k_.exl3_wmma64_sk_l12);
    (void)try_find_sub("k_muse_exl3_wmma64_l12", k_.exl3_wmma64_l12);
    (void)try_find_sub("k_muse_exl3_unrot_y_pair", k_.exl3_unrot_y_pair);
    for (int bi = 0; bi < 4; ++bi) {
      const std::string pfx = "k_muse_exl3_b" + std::to_string(4 + bi) + "_";
      (void)try_find_sub(pfx + "gemv_m1_l12", k_.exl3_b_gemv_m1_l12[bi]);
      (void)try_find_sub(pfx + "wmma16_l12", k_.exl3_b_wmma16_l12[bi]);
      (void)try_find_sub(pfx + "wmma64_regb_l12", k_.exl3_b_wmma64_regb_l12[bi]);
      (void)try_find_sub(pfx + "wmma64_sk_l12", k_.exl3_b_wmma64_sk_l12[bi]);
      (void)try_find_sub(pfx + "wmma64_l12", k_.exl3_b_wmma64_l12[bi]);
    }
    exl3i8_kernels_ready_ =
        try_find_sub("k_muse_exl3i8_prep_x", k_.exl3i8_prep_x) &&
        try_find_sub("k_muse_exl3i8_gemv_m1", k_.exl3i8_gemv_m1) &&
        try_find_sub("k_muse_exl3i8_wmma16", k_.exl3i8_wmma16) &&
        try_find_sub("k_muse_exl3i8_wmma64_regb", k_.exl3i8_wmma64_regb) &&
        try_find_sub("k_muse_exl3i8_unrot_y", k_.exl3i8_unrot_y) &&
        (k_.copy_cols_f32 != nullptr);
    (void)try_find_sub("k_muse_exl3i8_prep_x_pair", k_.exl3i8_prep_x_pair);
    (void)try_find_sub("k_muse_exl3i8_swiglu_prep_x", k_.exl3i8_swiglu_prep_x);
    (void)try_find_sub("k_muse_exl3i8_gemv_m1_pair", k_.exl3i8_gemv_m1_pair);
    (void)try_find_sub("k_muse_exl3i8_wmma16_pair", k_.exl3i8_wmma16_pair);
    (void)try_find_sub("k_muse_exl3i8_wmma32_regb", k_.exl3i8_wmma32_regb);
    (void)try_find_sub("k_muse_exl3i8_wmma32_regb_pair", k_.exl3i8_wmma32_regb_pair);
    (void)try_find_sub("k_muse_exl3i8_wmma64_regb_pair", k_.exl3i8_wmma64_regb_pair);
    (void)try_find_sub("k_muse_exl3i8_unrot_y_pair", k_.exl3i8_unrot_y_pair);
    for (int bi = 0; bi < 5; ++bi) {
      const std::string pfx = "k_muse_exl3i8_b" + std::to_string(4 + bi) + "_";
      (void)try_find_sub(pfx + "gemv_m1", k_.exl3i8_b_gemv_m1[bi]);
      (void)try_find_sub(pfx + "wmma16", k_.exl3i8_b_wmma16[bi]);
      (void)try_find_sub(pfx + "wmma32_regb", k_.exl3i8_b_wmma32_regb[bi]);
      (void)try_find_sub(pfx + "wmma64_regb", k_.exl3i8_b_wmma64_regb[bi]);
    }
    exl3_cb12i8_kernels_ready_ =
        (k_.exl3i8_prep_x != nullptr) &&
        (k_.exl3_unrot_y != nullptr) &&
        try_find_sub("k_muse_exl3_gemv_m1_cb12i8", k_.exl3_gemv_m1_cb12i8) &&
        try_find_sub("k_muse_exl3_wmma16_cb12i8", k_.exl3_wmma16_cb12i8) &&
        try_find_sub("k_muse_exl3_wmma64_regb_cb12i8", k_.exl3_wmma64_regb_cb12i8) &&
        (k_.copy_cols_f32 != nullptr);
    (void)try_find_sub("k_muse_exl3_gemv_m1_cb12i8_pair", k_.exl3_gemv_m1_cb12i8_pair);
    (void)try_find_sub("k_muse_exl3_wmma16_cb12i8_pair", k_.exl3_wmma16_cb12i8_pair);
    (void)try_find_sub("k_muse_exl3_wmma32_regb_cb12i8", k_.exl3_wmma32_regb_cb12i8);
    (void)try_find_sub("k_muse_exl3_wmma32_regb_cb12i8_pair", k_.exl3_wmma32_regb_cb12i8_pair);
    (void)try_find_sub("k_muse_exl3_wmma64_regb_cb12i8_pair", k_.exl3_wmma64_regb_cb12i8_pair);
    for (int bi = 0; bi < 4; ++bi) {
      const std::string pfx = "k_muse_exl3_b" + std::to_string(4 + bi) + "_";
      (void)try_find_sub(pfx + "gemv_m1_cb12i8", k_.exl3_b_gemv_m1_cb12i8[bi]);
      (void)try_find_sub(pfx + "wmma16_cb12i8", k_.exl3_b_wmma16_cb12i8[bi]);
      (void)try_find_sub(pfx + "wmma32_regb_cb12i8", k_.exl3_b_wmma32_regb_cb12i8[bi]);
      (void)try_find_sub(pfx + "wmma64_regb_cb12i8", k_.exl3_b_wmma64_regb_cb12i8[bi]);
    }
    fitq2_kernels_ready_ =
        try_find_sub("k_muse_fitq2_prep_x", k_.fitq2_prep_x) &&
        try_find_sub("k_muse_fitq2_gemv_m1", k_.fitq2_gemv_m1) &&
        try_find_sub("k_muse_fitq2_wmma16", k_.fitq2_wmma16) &&
        try_find_sub("k_muse_fitq2_wmma64_regb", k_.fitq2_wmma64_regb);
    (void)try_find_sub("k_muse_fitq2_swiglu_prep_x", k_.fitq2_swiglu_prep_x);
    (void)try_find_sub("k_muse_fitq2_t3_gemv_m1", k_.fitq2_t3_gemv_m1);
    (void)try_find_sub("k_muse_fitq2_t3p5_gemv_m1", k_.fitq2_t3p5_gemv_m1);
    (void)try_find_sub("k_muse_fitq2_gemv_m1_pair", k_.fitq2_gemv_m1_pair);
    (void)try_find_sub("k_muse_fitq2_t3_wmma16", k_.fitq2_t3_wmma16);
    (void)try_find_sub("k_muse_fitq2_t3p5_wmma16", k_.fitq2_t3p5_wmma16);
    (void)try_find_sub("k_muse_fitq2_wmma16_pair", k_.fitq2_wmma16_pair);
    (void)try_find_sub("k_muse_fitq2_t3_wmma16_pair", k_.fitq2_t3_wmma16_pair);
    (void)try_find_sub("k_muse_fitq2_wmma32_regb", k_.fitq2_wmma32_regb);
    (void)try_find_sub("k_muse_fitq2_t3_wmma32_regb", k_.fitq2_t3_wmma32_regb);
    (void)try_find_sub("k_muse_fitq2_t3p5_wmma32_regb", k_.fitq2_t3p5_wmma32_regb);
    (void)try_find_sub("k_muse_fitq2_wmma32_regb_pair", k_.fitq2_wmma32_regb_pair);
    (void)try_find_sub("k_muse_fitq2_t3_wmma32_regb_pair", k_.fitq2_t3_wmma32_regb_pair);
    (void)try_find_sub("k_muse_fitq2_t3_wmma64_regb", k_.fitq2_t3_wmma64_regb);
    (void)try_find_sub("k_muse_fitq2_t3p5_wmma64_regb", k_.fitq2_t3p5_wmma64_regb);
    (void)try_find_sub("k_muse_fitq2_wmma64_regb_pair", k_.fitq2_wmma64_regb_pair);
    (void)try_find_sub("k_muse_fitq2_t3_wmma64_regb_pair", k_.fitq2_t3_wmma64_regb_pair);
    (void)try_find_sub("k_muse_fitq2_wmma128_prefill", k_.fitq2_wmma128_prefill);
    (void)try_find_sub("k_muse_fitq2_t3_wmma128_prefill", k_.fitq2_t3_wmma128_prefill);
    (void)try_find_sub("k_muse_fitq2_t3p5_wmma128_prefill", k_.fitq2_t3p5_wmma128_prefill);
    (void)try_find_sub("k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m16", k_.fitq2_t3_mlp_gu_swiglu_prep_x_m16);
    (void)try_find_sub("k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m32", k_.fitq2_t3_mlp_gu_swiglu_prep_x_m32);
    (void)try_find_sub("k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m64", k_.fitq2_t3_mlp_gu_swiglu_prep_x_m64);
    (void)try_find_sub("k_muse_fitq2_reduce_splitk", k_.fitq2_reduce_splitk);
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    (void)try_find_sub("k_muse_fitq2_wmma128x64_prefill", k_.fitq2_wmma128x64_prefill);
    (void)try_find_sub("k_muse_fitq2_t3_wmma128x64_prefill", k_.fitq2_t3_wmma128x64_prefill);
    (void)try_find_sub("k_muse_fitq2_t3p5_wmma128x64_prefill", k_.fitq2_t3p5_wmma128x64_prefill);
    (void)try_find_sub("k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m128", k_.fitq2_t3_mlp_gu_swiglu_prep_x_m128);
    (void)try_find_sub("k_muse_gqa16_prefill_fa2_tq4_w8_fitq2", k_.gqa16_prefill_fa2_tq4_w8_fitq2);
    (void)try_find_sub("k_muse_centered_rmsnorm_fitq2_prep_x", k_.centered_rmsnorm_fitq2_prep_x);
    (void)try_find_sub("k_muse_post_res_pre_norm_fitq2_prep_x", k_.post_res_pre_norm_fitq2_prep_x);
    (void)try_find_sub("k_muse_centered_rmsnorm_fitq2_prep_x_s4", k_.centered_rmsnorm_fitq2_prep_x_s4);
    (void)try_find_sub("k_muse_post_res_pre_norm_fitq2_prep_x_s4", k_.post_res_pre_norm_fitq2_prep_x_s4);
    (void)try_find_sub("k_muse_gqa16_prefill_fa2_tq4_w8_fitq2_s4", k_.gqa16_prefill_fa2_tq4_w8_fitq2_s4);
    (void)try_find_sub("k_muse_gqa16_prefill_fa2_f16_fitq2_s4", k_.gqa16_prefill_fa2_f16_fitq2_s4);
    (void)try_find_sub("k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m128_iu4", k_.fitq2_t3_mlp_gu_swiglu_prep_x_m128_iu4);
#endif
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
    (void)try_find_sub("k_muse_fitq2_prep_x_s4", k_.fitq2_prep_x_s4);
    (void)try_find_sub("k_muse_fitq2_wmma128_iu4", k_.fitq2_wmma128_iu4);
    (void)try_find_sub("k_muse_fitq2_t3_wmma128_iu4", k_.fitq2_t3_wmma128_iu4);
    (void)try_find_sub("k_muse_fitq2_t3p5_wmma128_iu4", k_.fitq2_t3p5_wmma128_iu4);
    (void)try_find_sub("k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m64_iu4", k_.fitq2_t3_mlp_gu_swiglu_prep_x_m64_iu4);
    fitq2_iu4_kernels_ready_ =
        (k_.fitq2_prep_x_s4 != nullptr) &&
        (k_.fitq2_wmma128_iu4 != nullptr) &&
        (k_.fitq2_t3_wmma128_iu4 != nullptr) &&
        (k_.fitq2_t3p5_wmma128_iu4 != nullptr);
#endif
    loop_kernels_ready_ =
        try_find_sub("k_muse_loop_copy_rms", k_.loop_copy_rms) &&
        try_find_sub("k_muse_loop_messages", k_.loop_messages) &&
        try_find_sub("k_muse_loop_ctrl_prep", k_.loop_ctrl_prep) &&
        try_find_sub("k_muse_loop_ctrl_down", k_.loop_ctrl_down) &&
        try_find_sub("k_muse_loop_ctrl_apply", k_.loop_ctrl_apply) &&
        (k_.copy_cols_f32 != nullptr);
#endif
    err.clear();
    return find_sub("k_muse_centered_rmsnorm_q8", k_.centered_rmsnorm_q8) &&
           find_sub("k_muse_quant_x_q8_1", k_.quant_x_q8_1) &&
           find_sub("k_muse_mxfp4_gemv_m1_q8", k_.mxfp4_gemv_m1_q8) &&
           find_sub("k_muse_mxfp4_mlp_gu_swiglu_m1", k_.mxfp4_mlp_gu_swiglu_m1) &&
           find_sub("k_muse_mxfp4_mlp_gu_swiglu_m1_q8", k_.mxfp4_mlp_gu_swiglu_m1_q8) &&
           find_sub("k_muse_mxfp4_wmma16_int8", k_.mxfp4_wmma16_int8) &&
           find_sub("k_muse_mxfp4_wmma64_int8", k_.mxfp4_wmma64_int8) &&
           find_sub("k_muse_mxfp4_wmma128x64_int8", k_.mxfp4_wmma128x64_int8) &&
           find_sub("k_muse_q8_0_gemv_m1_q8", k_.q8_gemv_m1_q8) &&
           find_sub("k_muse_q8_0_wmma16_int8", k_.q8_wmma16_int8) &&
           find_sub("k_muse_lora_down", k_.lora_down) &&
           find_sub("k_muse_swiglu_q8", k_.swiglu_q8) &&
           find_sub("k_muse_gqa16_flash_reduce_gate_meta", k_.gqa16_flash_reduce_gate_meta);
#endif
  }

  enum class DevMatKind : uint8_t {
    Mxfp4Soa = 0,
    Q8Soa = 1,
    Bf16 = 2,
    Had128S4H75 = 3,
    Exl3T16 = 4,
    Exl3I8 = 5,
    Fitq2 = 6,
  };

  struct DevMatrix {
    DevMatKind kind = DevMatKind::Mxfp4Soa;
    uint64_t va = 0;
    uint64_t sc_va = 0;
    uint64_t q4_va = 0;
    uint64_t q4d_va = 0;
    uint64_t suh_va = 0;
    uint64_t svh_va = 0;
    int32_t rows = 0;
    int32_t cols = 0;
    int32_t logical_rows = 0;
    int32_t logical_cols = 0;
    int32_t sc_stride = 0;
    uint8_t exl3_b_bits = 0;
    uint8_t exl3_l_bits = 0;
    uint16_t exl3_had_in = 128;
    uint16_t exl3_had_out = 128;
  };

  struct DevLoraSite {
    uint64_t a_va = 0;  // [rank, in_dim] FP16 (w_fmt=0) or FP32 (w_fmt=2)
    uint64_t b_va = 0;  // [out_dim, rank] FP16 (w_fmt=0) or FP32 (w_fmt=2)
    int32_t rank = 0;
    int32_t in_dim = 0;
    int32_t out_dim = 0;
    float scale = 1.0f;
    uint8_t w_fmt = 0;  // 0 = FP16 (SoloSpec), 2 = FP32 (Runtime LoRA)
    [[nodiscard]] bool valid() const noexcept { return a_va != 0 && b_va != 0 && rank > 0; }
  };

  struct RuntimeDevLoraLayer {
    std::array<std::vector<DevLoraSite>, kMuseRuntimeLoraProjCount> projs{};
    bool has_any = false;
    bool has_mlp_gu = false;
    bool has_mlp_down = false;
  };

  struct DevLoraLayer {
    DevLoraSite q{};
    DevLoraSite k{};
    DevLoraSite v{};
    DevLoraSite o{};
    DevLoraSite gate{};
    DevLoraSite ffn_gate{};
    DevLoraSite ffn_up{};
    DevLoraSite ffn_down{};
  };

  struct DevTailFusion {
    uint64_t tap_norm_w = 0;
    uint64_t fc_down = 0;
    uint64_t fc_up = 0;
    uint64_t out_norm_w = 0;
    uint64_t pos_emb = 0;
    uint64_t slot_gate = 0;
    uint64_t slot_conv_w = 0;
    uint64_t layer_slot_conv_w = 0;
    uint64_t layer_ctx_gate = 0;
    uint64_t bridge_norm_w = 0;
    uint64_t bridge_down = 0;
    uint64_t bridge_up = 0;
    int32_t num_taps = 0;
    int32_t hidden_size = 0;
    int32_t fusion_dim = 0;
    int32_t block_size = 0;
    int32_t num_draft_layers = 0;
    int32_t bridge_layer_idx = -1;
    int32_t bridge_dim = 0;
    float eps = 1e-5f;
    size_t normed_taps_off = 0;
    size_t h_act_off = 0;
    size_t ctx_raw_off = 0;
    size_t fused_ctx_off = 0;
    size_t bridge_norm_off = 0;
    size_t bridge_h_off = 0;
    size_t tap_scratch_off = 0;

    [[nodiscard]] bool has_layer_mix() const noexcept {
      return num_draft_layers > 0 && layer_slot_conv_w != 0ull && layer_ctx_gate != 0ull;
    }
    [[nodiscard]] bool has_bridge() const noexcept {
      return bridge_layer_idx >= 0 && bridge_dim > 0 && bridge_norm_w != 0ull &&
             bridge_down != 0ull && bridge_up != 0ull;
    }
  };

  struct GraphMetaHost {
    int32_t rope_pos[kMaxTreeGraphTokens]{};       // offset 0
    int32_t kv_write_pos[kMaxTreeGraphTokens]{};   // offset 256
    uint32_t ancestry_mask[kMaxGraphTokens]{};     // offset 512 (legacy 32-bit kernel & Metal)
    int32_t accepted_path[kMaxTreeGraphTokens]{};  // offset 640
    int32_t base_pos = 0;                          // offset 896
    int32_t keep = 0;                              // offset 900
    int32_t seq_len = 0;                           // offset 904
    int32_t n_splits = 1;                          // offset 908
    uint64_t ancestry_mask64[kMaxTreeGraphTokens]{}; // offset 912 (64-bit shared-KV tree attn)
    int32_t row_base_pos[kMaxTreeGraphTokens]{};     // offset 1424
    int32_t row_tail_off[kMaxTreeGraphTokens]{};     // offset 1680
    int32_t row_tail_len[kMaxTreeGraphTokens]{};     // offset 1936
    int32_t batch_keep[8]{};                         // offset 2192
    int32_t batch_path[8][kMaxTreeGraphTokens]{};    // offset 2224
  };
  static_assert(sizeof(GraphMetaHost) == 4272u);

  enum class ForwardMode : uint8_t { Standard = 0, TreeVerify = 1, SoloSpecDraft = 2, LinearVerify = 3 };
  enum class DFlashTaps : uint8_t { Default, DiscardOverwritten, ResumeSampled };

  struct GraphCacheKey {
    int32_t single_slot_id = 0;
    uint64_t kv_generation = 0;
    uint64_t solospec_generation = 0;
    uint64_t runtime_lora_generation = 0;
    uint64_t tf_shape_hash = 0;
    int32_t M = 0;
    int32_t forward_mode = 0;
    int32_t n_logit_rows = 0;
    int32_t n_splits_bucket = 1;
    uint8_t use_tq4 = 0;
    uint8_t dflash_tap = 0;
    uint8_t has_lora = 0;
    uint8_t lora_start_row = 0;
    uint8_t soft_embed = 0;
    uint8_t pad = 0;
    bool operator==(const GraphCacheKey&) const noexcept = default;
  };

  struct CachedGraphEntry {
    GraphCacheKey key{};
    uint64_t lru_tick = 0;
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    catalyst_cuda::PrebakedCudaSequence cuda_seq{};
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    catalyst_ze::PrebakedZeSequence ze_seq{};
#elif defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    catalyst::PrebakedAqlSequence aql_seq{};
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    catalyst_metal::PrebakedMetalSequence metal_seq{};
#endif
  };

  struct DevLayer {
    uint64_t input_ln = 0;
    uint64_t post_attn_ln = 0;
    uint64_t pre_ffn_ln = 0;
    uint64_t post_ffn_ln = 0;
    DevMatrix qkvg{};      // Fused [q, gate, k, v] -> [2*qdim + 2*kvdim, D]
    DevMatrix o_proj{};    // [D, qdim]
    DevMatrix mlp_gu{};    // Fused [mlp.gate, mlp.up] -> [2*H, D]
    DevMatrix mlp_down{};  // [D, H]
    DevMatrix mlp_down_t{};  // Optional transposed [H, D] MXFP4 shadow for B=1 sparse MLP
    bool is_mixa_split = false;
    DevMatrix mixa_q{};
    DevMatrix mixa_gate{};
    DevMatrix mixa_kv{};
    DevMatrix mixa_ffn_gate{};
    DevMatrix mixa_ffn_up{};
  };

  struct DevDFlash2Layer {
    uint64_t input_ln = 0;
    uint64_t post_attn_ln = 0;
    uint64_t q_norm = 0;
    uint64_t k_norm = 0;
    uint64_t attn_conv_base = 0;
    uint64_t mlp_conv_base = 0;
    DevMatrix attn_conv_proj{};  // [1664, D]
    DevMatrix mlp_conv_proj{};   // [1664, D]
    DevMatrix q_proj{};          // [4096, D]
    DevMatrix k_proj{};          // [1024, D]
    DevMatrix v_proj{};          // [1024, D]
    DevMatrix o_proj{};          // [D, 4096]
    DevMatrix mlp_gu{};          // Fused [2*H, D]
    DevMatrix mlp_down{};        // [D, H]
  };

  enum class PackKind { VecF32, MatrixMxfp4, MatrixQ8, MatrixBf16, MatrixHad128S4H75 };
  struct PackItem {
    PackKind kind = PackKind::VecF32;
    std::vector<MuseTensorView> srcs;
    size_t total_rows = 0;
    size_t cols = 0;
    size_t sc_stride = 0;
    size_t sc_off = 0;
    size_t bytes = 0;
    uint64_t* dst_va = nullptr;
    uint64_t* dst_sc_va = nullptr;
  };

  static void append_vec_f32_item(std::vector<PackItem>& items, const MuseTensorView& tv, uint64_t* dst_va) {
    PackItem it{};
    it.kind = PackKind::VecF32;
    it.srcs.push_back(tv);
    it.total_rows = 1;
    it.cols = tv.numel();
    it.bytes = it.cols * sizeof(float);
    it.dst_va = dst_va;
    items.push_back(std::move(it));
  }

  static void append_matrix_item(
      std::vector<PackItem>& items,
      std::vector<MuseTensorView> tvs,
      DevMatKind mode,
      DevMatrix& dm) {
    size_t rows = 0;
    const size_t cols = static_cast<size_t>(tvs[0].cols());
    for (const auto& t : tvs) rows += static_cast<size_t>(t.rows());
    dm.kind = mode;
    dm.rows = static_cast<int32_t>(rows);
    dm.cols = static_cast<int32_t>(cols);
    PackItem it{};
    it.srcs = std::move(tvs);
    it.total_rows = rows;
    it.cols = cols;
    it.dst_va = &dm.va;
    if (mode == DevMatKind::Mxfp4Soa) {
      const size_t nblk = cols / 32u;
      const size_t sc_s = align_up(nblk, 16u);
      dm.sc_stride = static_cast<int32_t>(sc_s);
      const size_t qs_bytes = rows * nblk * 16u;
      const size_t sc_off = align_up(qs_bytes, 256u);
      const size_t sc_bytes = rows * sc_s;
      it.kind = PackKind::MatrixMxfp4;
      it.sc_stride = sc_s;
      it.sc_off = sc_off;
      it.bytes = sc_off + sc_bytes;
      it.dst_sc_va = &dm.sc_va;
    } else if (mode == DevMatKind::Had128S4H75) {
      const size_t n_grp = cols / 128u;
      const size_t sc_s = align_up(n_grp, 16u);
      dm.sc_stride = static_cast<int32_t>(sc_s);
      const size_t qs_bytes = rows * (cols / 2u);
      const size_t sc_off = align_up(qs_bytes, 256u);
      const size_t sc_bytes = rows * sc_s * sizeof(uint16_t);
      it.kind = PackKind::MatrixHad128S4H75;
      it.sc_stride = sc_s;
      it.sc_off = sc_off;
      it.bytes = sc_off + sc_bytes;
      it.dst_sc_va = &dm.sc_va;
    } else if (mode == DevMatKind::Q8Soa) {
      const size_t nblk = cols / 32u;
      const size_t sc_s = align_up(nblk, 16u);
      dm.sc_stride = static_cast<int32_t>(sc_s);
      const size_t qs_bytes = rows * cols;
      const size_t sc_off = align_up(qs_bytes, 256u);
      const size_t sc_bytes = rows * sc_s * sizeof(uint16_t);
      it.kind = PackKind::MatrixQ8;
      it.sc_stride = sc_s;
      it.sc_off = sc_off;
      it.bytes = sc_off + sc_bytes;
      it.dst_sc_va = &dm.sc_va;
    } else {
      dm.sc_stride = 0;
      dm.sc_va = 0;
      it.kind = PackKind::MatrixBf16;
      it.bytes = rows * cols * sizeof(uint16_t);
    }
    items.push_back(std::move(it));
  }

  struct AmuseItemMeta {
    uint32_t kind = 0;      // 0=VecF32, 1=Q8Soa, 2=Mxfp4Soa, 3=Bf16
    int32_t rows = 0;
    int32_t cols = 0;
    int32_t sc_stride = 0;
    uint32_t slab_idx = 0;
    uint32_t reserved = 0;
    uint64_t slab_off = 0;
    uint64_t sc_off = 0;
    uint64_t bytes = 0;
  };

  struct AmuseTargetHeader {
    char magic[8];
    uint32_t version = 1;
    uint32_t weight_mode = 0;
    uint32_t n_layers = 0;
    uint32_t n_items = 0;
    uint32_t n_slabs = 0;
    uint32_t reserved = 0;
  };

  struct AmuseDFlash2Header {
    char magic[8];
    uint32_t version = 1;
    uint32_t n_layers = 0;
    uint32_t n_items = 0;
    uint32_t n_slabs = 0;
    uint32_t has_selector = 0;
    uint32_t reserved = 0;
    uint64_t pred_bytes = 0;
    uint64_t succ_bytes = 0;
  };

  static void pack_item_to_buffer(const PackItem& it, uint8_t* dst, unsigned n_threads) {
    if (it.kind == PackKind::VecF32) {
      read_tensor_row_f32(it.srcs[0], 0, reinterpret_cast<float*>(dst), it.cols);
      return;
    }
    const size_t cols = it.cols;
    const size_t nblk = cols / 32u;
    const size_t total_r = it.total_rows;
    auto do_row_range = [&](size_t r_begin, size_t r_end) {
      std::vector<float> tmp(cols);
      size_t g_row = 0;
      for (const auto& tv : it.srcs) {
        const size_t tv_r = static_cast<size_t>(tv.rows());
        if (r_end <= g_row || r_begin >= g_row + tv_r) {
          g_row += tv_r;
          continue;
        }
        const size_t lo = (r_begin > g_row) ? (r_begin - g_row) : 0;
        const size_t hi = (r_end < g_row + tv_r) ? (r_end - g_row) : tv_r;
        if (lo < hi) {
          for (size_t lr = lo; lr < hi; ++lr) {
            const size_t gr = g_row + lr;
            if (it.kind == PackKind::MatrixBf16) {
              uint16_t* drow = reinterpret_cast<uint16_t*>(dst) + gr * cols;
              if (tv.dtype == MuseTensorDtype::BF16) {
                std::memcpy(drow, tv.data + lr * cols * 2u, cols * 2u);
              } else {
                read_tensor_row_f32(tv, lr, tmp.data(), cols);
                for (size_t c = 0; c < cols; ++c) drow[c] = f32_to_bf16_host(tmp[c]);
              }
            } else if (it.kind == PackKind::MatrixHad128S4H75) {
              read_tensor_row_f32(tv, lr, tmp.data(), cols);
              const size_t n_grp = cols / 128u;
              uint8_t* rq = dst + gr * (cols / 2u);
              uint16_t* rs = reinterpret_cast<uint16_t*>(dst + it.sc_off) + gr * it.sc_stride;
              quant_row_had128_s4_h75(tmp.data(), cols, rq, rs);
              if (it.sc_stride > n_grp) std::memset(rs + n_grp, 0, (it.sc_stride - n_grp) * 2u);
            } else if (it.kind == PackKind::MatrixMxfp4) {
              read_tensor_row_f32(tv, lr, tmp.data(), cols);
              uint8_t* rq = dst + gr * nblk * 16u;
              uint8_t* rs = dst + it.sc_off + gr * it.sc_stride;
              quant_row_mxfp4_soa(tmp.data(), cols, rq, rs);
              if (it.sc_stride > nblk) std::memset(rs + nblk, 0, it.sc_stride - nblk);
            } else {
              read_tensor_row_f32(tv, lr, tmp.data(), cols);
              int8_t* rq = reinterpret_cast<int8_t*>(dst) + gr * cols;
              uint16_t* rs = reinterpret_cast<uint16_t*>(dst + it.sc_off) + gr * it.sc_stride;
              quant_row_q8_soa(tmp.data(), cols, rq, rs);
              if (it.sc_stride > nblk) std::memset(rs + nblk, 0, (it.sc_stride - nblk) * 2u);
            }
          }
        }
        g_row += tv_r;
      }
    };

    if (total_r >= 256u && n_threads > 1u) {
      std::vector<std::thread> workers;
      workers.reserve(n_threads);
      const size_t chunk = (total_r + n_threads - 1u) / n_threads;
      for (unsigned t = 0; t < n_threads; ++t) {
        const size_t rb = t * chunk;
        const size_t re = std::min(total_r, rb + chunk);
        if (rb < re) workers.emplace_back(do_row_range, rb, re);
      }
      for (auto& th : workers) th.join();
    } else {
      do_row_range(0, total_r);
    }
  }

  static void plan_slab_layout(
      const std::vector<PackItem>& items,
      std::vector<AmuseItemMeta>& metas,
      std::vector<uint64_t>& slab_sizes) {
    constexpr size_t kSlabCap = 2ull << 30;
    constexpr size_t kAlign = 256u;
    metas.clear();
    metas.resize(items.size());
    slab_sizes.clear();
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
      const uint32_t sidx = static_cast<uint32_t>(slab_sizes.size());
      const uint64_t alloc_sz = static_cast<uint64_t>(std::max<size_t>(4096u, slab_sz));
      slab_sizes.push_back(alloc_sz);
      size_t off = 0;
      for (size_t i = idx; i < end; ++i) {
        off = align_up(off, kAlign);
        auto& m = metas[i];
        m.kind = static_cast<uint32_t>(items[i].kind);
        m.rows = static_cast<int32_t>(items[i].total_rows);
        m.cols = static_cast<int32_t>(items[i].cols);
        m.sc_stride = static_cast<int32_t>(items[i].sc_stride);
        m.slab_idx = sidx;
        m.slab_off = static_cast<uint64_t>(off);
        m.sc_off = static_cast<uint64_t>(items[i].sc_off);
        m.bytes = static_cast<uint64_t>(items[i].bytes);
        off += items[i].bytes;
      }
      idx = end;
    }
  }

  static bool write_slabs_to_stream(
      std::ofstream& ofs,
      const std::vector<PackItem>& items,
      const std::vector<AmuseItemMeta>& metas,
      const std::vector<uint64_t>& slab_sizes,
      MuseSafetensorsArchive& archive,
      std::string& err) {
    const unsigned n_threads = std::min<unsigned>(16u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
    for (size_t sidx = 0; sidx < slab_sizes.size(); ++sidx) {
      std::vector<uint8_t> host_slab(static_cast<size_t>(slab_sizes[sidx]), 0u);
      for (size_t i = 0; i < items.size(); ++i) {
        if (metas[i].slab_idx == static_cast<uint32_t>(sidx)) {
          pack_item_to_buffer(items[i], host_slab.data() + metas[i].slab_off, n_threads);
        }
      }
      ofs.write(reinterpret_cast<const char*>(host_slab.data()), static_cast<std::streamsize>(host_slab.size()));
      if (!ofs) {
        err = "pack_mxfp4_dir: failed writing packed slab";
        return false;
      }
      archive.advise_dontneed_all();
    }
    return true;
  }

  static bool pack_amuse_dir_impl(
      const std::filesystem::path& model_dir,
      const std::filesystem::path& assistant_dir,
      const std::filesystem::path& out_dir,
      MuseWeightMode mode,
      std::string& err,
      std::string_view keep_bf16_o_proj = {}) {
    if (mode != MuseWeightMode::Mxfp4 && mode != MuseWeightMode::Had128S4) {
      err = "pack_amuse_dir: unsupported weight mode";
      return false;
    }
    const bool is_had128s4 = (mode == MuseWeightMode::Had128S4);
    const DevMatKind block_kind = is_had128s4 ? DevMatKind::Had128S4H75 : DevMatKind::Mxfp4Soa;
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) { err = "pack_amuse_dir: cannot create out_dir: " + ec.message(); return false; }

    gemma4::Gemma4MappedFile cfg_mf;
    if (!cfg_mf.open((model_dir / "config.json").string(), err)) return false;
    MuseGlimmerArchConfig arch{};
    if (!parse_muse_glimmer_config_json(
            std::string_view(reinterpret_cast<const char*>(cfg_mf.data()), cfg_mf.size()), arch, err)) {
      return false;
    }
    std::vector<uint8_t> keep_bf16_o_mask;
    if (!parse_muse_layer_spec(keep_bf16_o_proj, arch.n_layers, keep_bf16_o_mask, err)) {
      return false;
    }
    MuseSafetensorsArchive archive;
    if (!archive.open_directory(model_dir, err)) return false;
    MuseModelWeights w{};
    if (!MuseGlimmerLoader::bind_base(archive, arch, w, err)) return false;
    if (is_had128s4) {
      const int32_t qdim = arch.n_heads * arch.head_dim;
      if ((arch.dim % 128) != 0 || (qdim % 128) != 0 || (arch.intermediate_size % 128) != 0) {
        err = "pack_had128s4_dir: dim, n_heads*head_dim, and intermediate_size must be multiples of 128";
        return false;
      }
    }

    std::vector<PackItem> items;
    items.reserve(static_cast<size_t>(arch.n_layers) * 8u + 8u);
    DevMatrix dm_dummy{};
    uint64_t va_dummy = 0;
    append_matrix_item(items, {w.embed_tokens}, DevMatKind::Q8Soa, dm_dummy);
    append_vec_f32_item(items, w.final_norm, &va_dummy);
    append_matrix_item(items, {w.lm_head}, DevMatKind::Q8Soa, dm_dummy);
    for (int32_t i = 0; i < arch.n_layers; ++i) {
      const auto& sl = w.layers[static_cast<size_t>(i)];
      const DevMatKind o_kind =
          keep_bf16_o_mask[static_cast<size_t>(i)] ? DevMatKind::Bf16 : block_kind;
      append_vec_f32_item(items, sl.input_layernorm, &va_dummy);
      append_vec_f32_item(items, sl.post_attention_layernorm, &va_dummy);
      append_vec_f32_item(items, sl.pre_feedforward_layernorm, &va_dummy);
      append_vec_f32_item(items, sl.post_feedforward_layernorm, &va_dummy);
      append_matrix_item(items, {sl.q_proj, sl.gate_proj, sl.k_proj, sl.v_proj}, block_kind, dm_dummy);
      append_matrix_item(items, {sl.o_proj}, o_kind, dm_dummy);
      append_matrix_item(items, {sl.mlp_gate_proj, sl.mlp_up_proj}, block_kind, dm_dummy);
      append_matrix_item(items, {sl.mlp_down_proj}, block_kind, dm_dummy);
    }
    std::vector<AmuseItemMeta> metas;
    std::vector<uint64_t> slab_sizes;
    plan_slab_layout(items, metas, slab_sizes);

    AmuseTargetHeader hdr{};
    std::memcpy(hdr.magic, "AMUSE001", 8);
    hdr.version = is_had128s4 ? 2u : 1u;
    hdr.weight_mode = static_cast<uint32_t>(mode);
    hdr.n_layers = static_cast<uint32_t>(arch.n_layers);
    hdr.n_items = static_cast<uint32_t>(metas.size());
    hdr.n_slabs = static_cast<uint32_t>(slab_sizes.size());

    const auto dst_name = is_had128s4 ? "muse_target_had128s4.amuse" : "muse_target.amuse";
    const auto tmp_target = out_dir / (std::string(dst_name) + ".part");
    const auto dst_target = out_dir / dst_name;
    {
      std::ofstream ofs(tmp_target, std::ios::binary | std::ios::trunc);
      if (!ofs) { err = "pack_mxfp4_dir: cannot open " + tmp_target.string(); return false; }
      ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
      ofs.write(reinterpret_cast<const char*>(metas.data()), static_cast<std::streamsize>(metas.size() * sizeof(AmuseItemMeta)));
      ofs.write(reinterpret_cast<const char*>(slab_sizes.data()), static_cast<std::streamsize>(slab_sizes.size() * sizeof(uint64_t)));
      if (!write_slabs_to_stream(ofs, items, metas, slab_sizes, archive, err)) return false;
      ofs.flush();
      if (!ofs) { err = "pack_mxfp4_dir: flush failed on target"; return false; }
    }
    std::filesystem::rename(tmp_target, dst_target, ec);
    if (ec) { err = "pack_mxfp4_dir: rename target failed: " + ec.message(); return false; }

    for (const char* fname : {"config.json", "generation_config.json", "processor_config.json",
                              "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}) {
      const auto src = model_dir / fname;
      if (std::filesystem::is_regular_file(src)) {
        std::filesystem::copy_file(src, out_dir / fname, std::filesystem::copy_options::overwrite_existing, ec);
      }
    }

    if (!assistant_dir.empty()) {
      const auto df_out_dir = out_dir / "assistant";
      std::filesystem::create_directories(df_out_dir, ec);
      gemma4::Gemma4MappedFile dcfg_mf;
      if (!dcfg_mf.open((assistant_dir / "config.json").string(), err)) return false;
      MuseDFlash2Config dcfg{};
      if (!parse_muse_dflash2_config_json(
              std::string_view(reinterpret_cast<const char*>(dcfg_mf.data()), dcfg_mf.size()), dcfg, err)) {
        return false;
      }
      MuseSafetensorsArchive df_arch;
      if (!df_arch.open_directory(assistant_dir, err)) return false;
      MuseDFlash2Weights dw{};
      if (!MuseGlimmerLoader::bind_dflash2(df_arch, dcfg, dw, err)) return false;

      std::vector<PackItem> ditems;
      std::vector<uint32_t> lflags(static_cast<size_t>(dcfg.n_layers), 0u);
      append_matrix_item(ditems, {dw.fc}, DevMatKind::Mxfp4Soa, dm_dummy);
      append_vec_f32_item(ditems, dw.hidden_norm, &va_dummy);
      append_vec_f32_item(ditems, dw.norm, &va_dummy);
      for (int32_t i = 0; i < dcfg.n_layers; ++i) {
        const auto& sl = dw.layers[static_cast<size_t>(i)];
        uint32_t fl = 0;
        append_vec_f32_item(ditems, sl.input_layernorm, &va_dummy);
        append_vec_f32_item(ditems, sl.post_attention_layernorm, &va_dummy);
        append_vec_f32_item(ditems, sl.q_norm, &va_dummy);
        append_vec_f32_item(ditems, sl.k_norm, &va_dummy);
        if (sl.attn_conv_base.valid()) { fl |= 1u; append_vec_f32_item(ditems, sl.attn_conv_base, &va_dummy); }
        if (sl.mlp_conv_base.valid()) { fl |= 2u; append_vec_f32_item(ditems, sl.mlp_conv_base, &va_dummy); }
        if (sl.attn_conv_proj.valid()) { fl |= 4u; append_matrix_item(ditems, {sl.attn_conv_proj}, DevMatKind::Mxfp4Soa, dm_dummy); }
        if (sl.mlp_conv_proj.valid()) { fl |= 8u; append_matrix_item(ditems, {sl.mlp_conv_proj}, DevMatKind::Mxfp4Soa, dm_dummy); }
        lflags[static_cast<size_t>(i)] = fl;
        append_matrix_item(ditems, {sl.q_proj}, DevMatKind::Mxfp4Soa, dm_dummy);
        append_matrix_item(ditems, {sl.k_proj}, DevMatKind::Mxfp4Soa, dm_dummy);
        append_matrix_item(ditems, {sl.v_proj}, DevMatKind::Mxfp4Soa, dm_dummy);
        append_matrix_item(ditems, {sl.o_proj}, DevMatKind::Mxfp4Soa, dm_dummy);
        append_matrix_item(ditems, {sl.mlp_gate_proj, sl.mlp_up_proj}, DevMatKind::Mxfp4Soa, dm_dummy);
        append_matrix_item(ditems, {sl.mlp_down_proj}, DevMatKind::Mxfp4Soa, dm_dummy);
      }

      std::vector<uint16_t> pred_bf16, succ_bf16;
      uint32_t has_sel = 0;
      if (dw.selector_hidden_proj.valid() && dw.selector_pred_cb.valid() && dw.selector_succ_cb.valid()) {
        has_sel = 1;
        append_matrix_item(ditems, {dw.selector_hidden_proj}, DevMatKind::Bf16, dm_dummy);
        const size_t R = static_cast<size_t>(dcfg.selector_rank);
        const size_t V = static_cast<size_t>(dcfg.vocab_size);
        pred_bf16.resize(V * R);
        succ_bf16.resize(V * R);
        if (dw.selector_pred_cb.dtype == MuseTensorDtype::BF16) {
          std::memcpy(pred_bf16.data(), dw.selector_pred_cb.data, V * R * 2u);
        } else {
          std::vector<float> tmp(R);
          for (size_t v = 0; v < V; ++v) {
            read_tensor_row_f32(dw.selector_pred_cb, v, tmp.data(), R);
            for (size_t r = 0; r < R; ++r) pred_bf16[v * R + r] = f32_to_bf16_host(tmp[r]);
          }
        }
        if (dw.selector_succ_cb.dtype == MuseTensorDtype::BF16) {
          std::memcpy(succ_bf16.data(), dw.selector_succ_cb.data, V * R * 2u);
        } else {
          std::vector<float> tmp(R);
          for (size_t v = 0; v < V; ++v) {
            read_tensor_row_f32(dw.selector_succ_cb, v, tmp.data(), R);
            for (size_t r = 0; r < R; ++r) succ_bf16[v * R + r] = f32_to_bf16_host(tmp[r]);
          }
        }
      }

      std::vector<AmuseItemMeta> dmetas;
      std::vector<uint64_t> dslab_sizes;
      plan_slab_layout(ditems, dmetas, dslab_sizes);

      AmuseDFlash2Header dhdr{};
      std::memcpy(dhdr.magic, "AMUSDF01", 8);
      dhdr.version = 1;
      dhdr.n_layers = static_cast<uint32_t>(dcfg.n_layers);
      dhdr.n_items = static_cast<uint32_t>(dmetas.size());
      dhdr.n_slabs = static_cast<uint32_t>(dslab_sizes.size());
      dhdr.has_selector = has_sel;
      dhdr.pred_bytes = pred_bf16.size() * sizeof(uint16_t);
      dhdr.succ_bytes = succ_bf16.size() * sizeof(uint16_t);

      const auto tmp_df = df_out_dir / "muse_dflash2.amuse.part";
      const auto dst_df = df_out_dir / "muse_dflash2.amuse";
      {
        std::ofstream ofs(tmp_df, std::ios::binary | std::ios::trunc);
        if (!ofs) { err = "pack_mxfp4_dir: cannot open " + tmp_df.string(); return false; }
        ofs.write(reinterpret_cast<const char*>(&dhdr), sizeof(dhdr));
        ofs.write(reinterpret_cast<const char*>(lflags.data()), static_cast<std::streamsize>(lflags.size() * sizeof(uint32_t)));
        ofs.write(reinterpret_cast<const char*>(dmetas.data()), static_cast<std::streamsize>(dmetas.size() * sizeof(AmuseItemMeta)));
        ofs.write(reinterpret_cast<const char*>(dslab_sizes.data()), static_cast<std::streamsize>(dslab_sizes.size() * sizeof(uint64_t)));
        if (dhdr.pred_bytes) ofs.write(reinterpret_cast<const char*>(pred_bf16.data()), static_cast<std::streamsize>(dhdr.pred_bytes));
        if (dhdr.succ_bytes) ofs.write(reinterpret_cast<const char*>(succ_bf16.data()), static_cast<std::streamsize>(dhdr.succ_bytes));
        if (!write_slabs_to_stream(ofs, ditems, dmetas, dslab_sizes, df_arch, err)) return false;
        ofs.flush();
        if (!ofs) { err = "pack_mxfp4_dir: flush failed on dflash2"; return false; }
      }
      std::filesystem::rename(tmp_df, dst_df, ec);
      if (ec) { err = "pack_mxfp4_dir: rename dflash2 failed: " + ec.message(); return false; }
      std::filesystem::copy_file(assistant_dir / "config.json", df_out_dir / "config.json",
                                 std::filesystem::copy_options::overwrite_existing, ec);
    }
    return true;
  }

  bool init_lm_head_shortlist_from_q8_host(
      const uint8_t* lm_head_host_base,
      size_t sc_off,
      int32_t rows,
      int32_t cols,
      int32_t sc_stride,
      std::string& err) {
    sl_ready_ = false;
    gpu_free(sl_weights_buf_);
    gpu_free(sl_scratch_buf_);
    if (opts_.lm_head_shortlist_mode == MuseLmHeadShortlistMode::Off) return true;
    if (!sl_kernels_ready_ || rows < opts_.lm_head_shortlist_min_vocab || rows <= 0 ||
        cols <= 0 || (cols % 32) != 0) {
      return true;
    }
    sl_layout_ = lm_head_sl::compute_bitplane_layout(rows, cols);
    if (!gpu_alloc_device(sl_layout_.total_bytes, 2ull << 20, sl_weights_buf_, err)) return false;

    const int8_t* w_qs = reinterpret_cast<const int8_t*>(lm_head_host_base);
    const uint16_t* w_d = reinterpret_cast<const uint16_t*>(lm_head_host_base + sc_off);
#if (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA) || \
    (defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE)
    const bool stage_sl = true;
#else
    const bool stage_sl = (sl_weights_buf_.cpu_ptr == nullptr);
#endif
    if (stage_sl) {
      std::vector<uint8_t> host_bp(sl_layout_.total_bytes, 0u);
      lm_head_sl::pack_bitplanes_from_q8_soa(w_qs, w_d, rows, cols, sc_stride, host_bp.data());
      if (!gpu_h2d(sl_weights_buf_, 0, host_bp.data(), sl_layout_.total_bytes, err)) {
        gpu_free(sl_weights_buf_);
        return false;
      }
    } else {
      lm_head_sl::pack_bitplanes_from_q8_soa(w_qs, w_d, rows, cols, sc_stride, sl_weights_buf_.cpu_bytes());
      std::atomic_thread_fence(std::memory_order_release);
    }

    sl_k2_ = std::max(1, std::min(rows, opts_.lm_head_shortlist_k));
    sl_k1_ = std::max(sl_k2_, std::min(rows, opts_.lm_head_shortlist_k1));
    sl_id_stride_ = sl_k2_ + kLmHeadMaxForceIds;
    sl_max_rows_ = static_cast<size_t>(std::max<int32_t>(32, opts_.max_slots));
    logit_cap_ = compute_logit_cap();
    sl_max_out_rows_ = std::max(sl_max_rows_, std::min(logit_cap_, static_cast<size_t>(64)));
    const size_t score_rows = std::min(sl_max_rows_, static_cast<size_t>(sl_batch_chunk_rows()));
    size_t off = 0;
    auto carve = [&](size_t bytes, size_t& out_off) {
      off = align_up(off, 256u);
      out_off = off;
      off += bytes;
    };
    carve(score_rows * static_cast<size_t>(rows) * sizeof(float), sl_scores_off_);
    carve(static_cast<size_t>(sl_k1_) * sizeof(float), sl_scores_k1_off_);
    carve(static_cast<size_t>(sl_k1_) * sizeof(int32_t), sl_cand1_off_);
    carve(sl_max_out_rows_ * static_cast<size_t>(sl_id_stride_) * sizeof(int32_t), sl_out_ids_off_);
    carve(sl_max_out_rows_ * static_cast<size_t>(sl_id_stride_) * sizeof(float), sl_out_logits_off_);
    carve(sl_max_out_rows_ * sizeof(int32_t), sl_out_cnt_off_);
    carve(sl_max_out_rows_ * sizeof(float), sl_out_margin_off_);
    carve(static_cast<size_t>(kLmHeadMaxForceIds) * sizeof(int32_t), sl_force_ids_off_);
    carve(sizeof(int32_t), sl_force_cnt_off_);
    const size_t ss_topk_cap = MuseSoftDraftScratch::kMaxRows * static_cast<size_t>(muse_tree::kMuseMaxSelectorTopK);
    carve(ss_topk_cap * sizeof(float), sl_ss_topk_vals_off_);
    carve(ss_topk_cap * sizeof(int32_t), sl_ss_topk_ids_off_);
    // Keep sl_scratch_buf_ (~34 MiB) in CoherentData VRAM: GPU writes/reads the full
    // vocab score table at GDDR6 speed while CPU reads/writes tiny force_ids/out_ids.
    if (!gpu_alloc(align_up(off, 4096u), 2ull << 20, sl_scratch_buf_, err)) {
      gpu_free(sl_weights_buf_);
      return false;
    }
    sl_ready_ = true;
    return true;
  }

  // In-place host repack of AMUSE001 v2 Had128S4H75 weights into CUDA Q(k)
  // nibble-interleaved MMA-B lane order (`[N/8][K/128][lane]` uint4, pre-XOR'd
  // with 0x88888888u, scales `[N/8][K/128][gid]` uint16_t). Zero extra VRAM,
  // zero disk format change, ~80 KiB scratch per worker thread.
  static bool repack_had128s4_inter_inplace_host(
      uint8_t* item_base,
      size_t sc_off,
      int32_t rows,
      int32_t cols,
      int32_t sc_stride,
      unsigned n_threads,
      std::string& err) {
    if (rows <= 0 || cols <= 0 || (rows & 7) != 0 || (cols & 127) != 0) {
      err = "Had128S4 CUDA repack requires rows % 8 == 0 and cols % 128 == 0";
      return false;
    }
    const size_t n_blk = static_cast<size_t>(rows) / 8u;
    const size_t n_grp = static_cast<size_t>(cols) / 128u;
    const size_t row_bytes = static_cast<size_t>(cols) / 2u;
    const size_t sc_s = static_cast<size_t>(sc_stride);
    if (sc_s < n_grp) {
      err = "Had128S4 CUDA repack: sc_stride < K/128";
      return false;
    }
    uint8_t* w_base = item_base;
    uint16_t* s_base = reinterpret_cast<uint16_t*>(item_base + sc_off);

    auto repack_w_range = [&](size_t nb_beg, size_t nb_end) {
      std::vector<uint8_t> tmp_w(8u * row_bytes);
      for (size_t nb = nb_beg; nb < nb_end; ++nb) {
        uint8_t* blk_ptr = w_base + nb * 8u * row_bytes;
        std::memcpy(tmp_w.data(), blk_ptr, 8u * row_bytes);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(blk_ptr);
        for (size_t g = 0; g < n_grp; ++g) {
          for (size_t gid = 0; gid < 8u; ++gid) {
            const uint8_t* rptr = tmp_w.data() + gid * row_bytes + g * 64u;
            for (size_t tid4 = 0; tid4 < 4u; ++tid4) {
              uint32_t* out4 = dst_u32 + (g * 32u + (gid << 2) + tid4) * 4u;
              for (size_t sb = 0; sb < 4u; ++sb) {
                const uint8_t* lo_b = rptr + sb * 16u + tid4 * 2u;
                const uint8_t* hi_b = lo_b + 8u;
                const uint32_t lo_w =
                    (static_cast<uint32_t>(lo_b[0]) | (static_cast<uint32_t>(lo_b[1]) << 8u)) ^ 0x8888u;
                const uint32_t hi_w =
                    (static_cast<uint32_t>(hi_b[0]) | (static_cast<uint32_t>(hi_b[1]) << 8u)) ^ 0x8888u;
                out4[sb] =
                    ((lo_w & 0x000Fu)        | ((hi_w & 0x000Fu) << 4u))  |
                    (((lo_w & 0x00F0u) << 4u) | ((hi_w & 0x00F0u) << 8u))  |
                    (((lo_w & 0x0F00u) << 8u) | ((hi_w & 0x0F00u) << 12u)) |
                    (((lo_w & 0xF000u) << 12u) | ((hi_w & 0xF000u) << 16u));
              }
            }
          }
        }
      }
    };

    if (n_blk >= 32u && n_threads > 1u) {
      std::vector<std::thread> workers;
      workers.reserve(n_threads);
      const size_t chunk = (n_blk + n_threads - 1u) / n_threads;
      for (unsigned t = 0; t < n_threads; ++t) {
        const size_t b0 = t * chunk;
        const size_t b1 = std::min(n_blk, b0 + chunk);
        if (b0 < b1) workers.emplace_back(repack_w_range, b0, b1);
      }
      for (auto& th : workers) th.join();
    } else {
      repack_w_range(0, n_blk);
    }

    std::vector<uint16_t> tmp_s(static_cast<size_t>(rows) * n_grp);
    for (size_t nb = 0; nb < n_blk; ++nb) {
      for (size_t g = 0; g < n_grp; ++g) {
        uint16_t* dst = tmp_s.data() + (nb * n_grp + g) * 8u;
        for (size_t gid = 0; gid < 8u; ++gid) {
          dst[gid] = s_base[(nb * 8u + gid) * sc_s + g];
        }
      }
    }
    std::memcpy(s_base, tmp_s.data(), tmp_s.size() * sizeof(uint16_t));
    return true;
  }

  bool read_amuse_slabs_into_gpu(
      std::ifstream& ifs,
      const std::vector<uint64_t>& slab_sizes,
      std::vector<uint64_t>& out_slab_vas,
      std::string& err,
      const AmuseItemMeta* lm_head_meta = nullptr,
      const std::vector<AmuseItemMeta>* item_metas = nullptr) {
    out_slab_vas.clear();
    out_slab_vas.reserve(slab_sizes.size());
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    const unsigned n_threads =
        std::min<unsigned>(16u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
#else
    (void)item_metas;
#endif
    for (size_t sidx = 0; sidx < slab_sizes.size(); ++sidx) {
      const uint64_t alloc_sz = slab_sizes[sidx];
      GpuBuf slab{};
      if (!gpu_alloc_device(static_cast<size_t>(alloc_sz), 2ull << 20, slab, err)) return false;
#if (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA) || \
    (defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE)
      const bool stage_amuse = true;
#else
      const bool stage_amuse = (slab.cpu_ptr == nullptr);
#endif
      if (stage_amuse) {
        std::vector<uint8_t> host_slab(static_cast<size_t>(alloc_sz));
        ifs.read(reinterpret_cast<char*>(host_slab.data()), static_cast<std::streamsize>(alloc_sz));
        if (!ifs) { gpu_free(slab); err = "amuse: truncated slab data"; return false; }
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
        if (item_metas != nullptr) {
          for (const auto& m : *item_metas) {
            if (m.slab_idx == static_cast<uint32_t>(sidx) &&
                m.kind == static_cast<uint32_t>(PackKind::MatrixHad128S4H75)) {
              if (!repack_had128s4_inter_inplace_host(
                      host_slab.data() + m.slab_off, static_cast<size_t>(m.sc_off),
                      m.rows, m.cols, m.sc_stride, n_threads, err)) {
                gpu_free(slab);
                return false;
              }
            }
          }
        }
#endif
        if (!gpu_h2d(slab, 0, host_slab.data(), static_cast<size_t>(alloc_sz), err)) {
          gpu_free(slab);
          return false;
        }
        if (lm_head_meta != nullptr &&
            lm_head_meta->kind == static_cast<uint32_t>(PackKind::MatrixQ8) &&
            lm_head_meta->slab_idx == static_cast<uint32_t>(sidx)) {
          if (!init_lm_head_shortlist_from_q8_host(
                  host_slab.data() + lm_head_meta->slab_off,
                  static_cast<size_t>(lm_head_meta->sc_off),
                  lm_head_meta->rows, lm_head_meta->cols, lm_head_meta->sc_stride, err)) {
            gpu_free(slab);
            return false;
          }
        }
      } else {
        ifs.read(reinterpret_cast<char*>(slab.cpu_bytes()), static_cast<std::streamsize>(alloc_sz));
        if (!ifs) { gpu_free(slab); err = "amuse: truncated slab data"; return false; }
        std::atomic_thread_fence(std::memory_order_release);
        if (lm_head_meta != nullptr &&
            lm_head_meta->kind == static_cast<uint32_t>(PackKind::MatrixQ8) &&
            lm_head_meta->slab_idx == static_cast<uint32_t>(sidx)) {
          if (!init_lm_head_shortlist_from_q8_host(
                  slab.cpu_bytes() + lm_head_meta->slab_off,
                  static_cast<size_t>(lm_head_meta->sc_off),
                  lm_head_meta->rows, lm_head_meta->cols, lm_head_meta->sc_stride, err)) {
            gpu_free(slab);
            return false;
          }
        }
      }
      out_slab_vas.push_back(slab.va);
      weight_slabs_.push_back(slab);
    }
    return true;
  }

  static void bind_amuse_mat(const AmuseItemMeta& m, const std::vector<uint64_t>& slab_vas, DevMatrix& dm) {
    dm.kind = (m.kind == static_cast<uint32_t>(PackKind::MatrixMxfp4))       ? DevMatKind::Mxfp4Soa
            : (m.kind == static_cast<uint32_t>(PackKind::MatrixQ8))          ? DevMatKind::Q8Soa
            : (m.kind == static_cast<uint32_t>(PackKind::MatrixHad128S4H75)) ? DevMatKind::Had128S4H75
            : DevMatKind::Bf16;
    dm.rows = m.rows;
    dm.cols = m.cols;
    dm.sc_stride = m.sc_stride;
    dm.va = slab_vas[m.slab_idx] + m.slab_off;
    dm.sc_va = (dm.kind == DevMatKind::Bf16) ? 0ull : (dm.va + m.sc_off);
  }

  static bool amuse_target_matches_bf16_o_proj(
      const std::filesystem::path& amuse_path,
      const MuseGlimmerArchConfig& arch,
      MuseWeightMode expected_mode,
      const std::vector<uint8_t>& keep_mask,
      bool& out_matches,
      std::string& err) {
    out_matches = false;
    std::ifstream ifs(amuse_path, std::ios::binary);
    if (!ifs) { err = "cannot open " + amuse_path.string(); return false; }
    AmuseTargetHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || std::memcmp(hdr.magic, "AMUSE001", 8) != 0 ||
        (hdr.version != 1 && hdr.version != 2) ||
        hdr.weight_mode != static_cast<uint32_t>(expected_mode)) {
      err = "invalid muse_target.amuse header";
      return false;
    }
    const size_t expected_items = 3u + static_cast<size_t>(arch.n_layers) * 8u;
    if (hdr.n_layers != static_cast<uint32_t>(arch.n_layers) || hdr.n_items != expected_items) {
      err = "muse_target.amuse arch mismatch";
      return false;
    }
    std::vector<AmuseItemMeta> metas(hdr.n_items);
    ifs.read(reinterpret_cast<char*>(metas.data()), static_cast<std::streamsize>(metas.size() * sizeof(AmuseItemMeta)));
    if (!ifs) { err = "muse_target.amuse truncated metadata"; return false; }
    for (int32_t i = 0; i < arch.n_layers; ++i) {
      if (keep_mask[static_cast<size_t>(i)]) {
        const size_t o_idx = 3u + static_cast<size_t>(i) * 8u + 5u;
        if (metas[o_idx].kind != static_cast<uint32_t>(PackKind::MatrixBf16)) {
          out_matches = false;
          return true;
        }
      }
    }
    out_matches = true;
    return true;
  }

  bool load_target_amuse_aql(const std::filesystem::path& amuse_path, const MuseGlimmerArchConfig& arch, std::string& err) {
    std::ifstream ifs(amuse_path, std::ios::binary);
    if (!ifs) { err = "cannot open " + amuse_path.string(); return false; }
    AmuseTargetHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || std::memcmp(hdr.magic, "AMUSE001", 8) != 0 ||
        (hdr.version != 1 && hdr.version != 2) ||
        hdr.weight_mode != static_cast<uint32_t>(opts_.weight_mode)) {
      err = "invalid muse_target.amuse header";
      return false;
    }
    const size_t expected_items = 3u + static_cast<size_t>(arch.n_layers) * 8u;
    if (hdr.n_layers != static_cast<uint32_t>(arch.n_layers) || hdr.n_items != expected_items) {
      err = "muse_target.amuse arch mismatch";
      return false;
    }
    std::vector<AmuseItemMeta> metas(hdr.n_items);
    std::vector<uint64_t> slab_sizes(hdr.n_slabs);
    ifs.read(reinterpret_cast<char*>(metas.data()), static_cast<std::streamsize>(metas.size() * sizeof(AmuseItemMeta)));
    ifs.read(reinterpret_cast<char*>(slab_sizes.data()), static_cast<std::streamsize>(slab_sizes.size() * sizeof(uint64_t)));
    if (!ifs) { err = "muse_target.amuse truncated metadata"; return false; }

    std::vector<uint64_t> slab_vas;
    if (!read_amuse_slabs_into_gpu(ifs, slab_sizes, slab_vas, err, &metas[2], &metas)) return false;

    size_t k = 0;
    bind_amuse_mat(metas[k++], slab_vas, dev_embed_);
    dev_final_norm_ = slab_vas[metas[k].slab_idx] + metas[k].slab_off; ++k;
    bind_amuse_mat(metas[k++], slab_vas, dev_lm_head_);
    dev_layers_.resize(static_cast<size_t>(arch.n_layers));
    for (int32_t i = 0; i < arch.n_layers; ++i) {
      auto& dl = dev_layers_[static_cast<size_t>(i)];
      dl.input_ln = slab_vas[metas[k].slab_idx] + metas[k].slab_off; ++k;
      dl.post_attn_ln = slab_vas[metas[k].slab_idx] + metas[k].slab_off; ++k;
      dl.pre_ffn_ln = slab_vas[metas[k].slab_idx] + metas[k].slab_off; ++k;
      dl.post_ffn_ln = slab_vas[metas[k].slab_idx] + metas[k].slab_off; ++k;
      bind_amuse_mat(metas[k++], slab_vas, dl.qkvg);
      bind_amuse_mat(metas[k++], slab_vas, dl.o_proj);
      bind_amuse_mat(metas[k++], slab_vas, dl.mlp_gu);
      bind_amuse_mat(metas[k++], slab_vas, dl.mlp_down);
    }

    arch_ = arch;
    if (!configure_kv_layer_maps(err)) return false;
    if (!init_kv_visits_and_loop_sidecar_aql(err)) return false;
    if (!alloc_runtime_state_aql(err)) return false;
    if (!build_mlp_down_transpose_gpu(err)) return false;
    model_loaded_ = true;
    return true;
  }

  bool load_mixa_gguf_aql(
      const std::filesystem::path& gguf_path,
      const MuseGlimmerArchConfig& arch,
      std::string& err) {
    muse_exl3::MixAGgufFile gf;
    if (!gf.open(gguf_path.string(), err)) return false;

    const int32_t D = arch.dim;
    const int32_t H = arch.intermediate_size;
    const int32_t qdim = arch.n_heads * arch.head_dim;
    const int32_t kvdim = arch.n_kv_heads * arch.head_dim;
    const int32_t V = arch.vocab_size;

    struct MixASlabJob {
      enum Kind : uint8_t { NormF32 = 0, Exl3 = 1, Q8Single = 2, Q8FusedKv = 3, Exl3I8 = 4, Fitq2 = 5 };
      Kind kind = NormF32;
      const muse_exl3::MixAGgufTensor* t0 = nullptr;
      const muse_exl3::MixAGgufTensor* t1 = nullptr;
      muse_exl3::Exl3ParsedHeader exl{};
      muse_fitq2::Fitq2TensorHeader fq2{};
      muse_fitq2::Fitq2BlobLayout fq2_lay{};
      bool unshift_norm = false;
      int32_t logical_rows = 0;
      int32_t logical_cols = 0;
      size_t bytes = 0;
      size_t sc_off = 0;
      size_t sc_stride = 0;
      size_t suh_off = 0;
      size_t svh_off = 0;
      uint64_t* dst_norm_va = nullptr;
      DevMatrix* dst_mat = nullptr;
      bool is_lm_head = false;
    };

    std::vector<MixASlabJob> jobs;
    jobs.reserve(3u + static_cast<size_t>(arch.n_layers) * 11u);

    auto req_tensor = [&](const std::string& name) -> const muse_exl3::MixAGgufTensor* {
      const auto* t = gf.find_tensor(name);
      if (!t) err = "Mix-A GGUF missing tensor: " + name;
      return t;
    };

    auto add_norm = [&](const std::string& name, bool unshift, uint64_t* dst_va) -> bool {
      const auto* t = req_tensor(name);
      if (!t) return false;
      if (t->gguf_type != muse_exl3::kGgufTypeF32 || static_cast<int32_t>(t->ne[0]) < D) {
        err = "Mix-A GGUF invalid F32 norm shape/type on " + name;
        return false;
      }
      MixASlabJob jb{};
      jb.kind = MixASlabJob::NormF32;
      jb.t0 = t;
      jb.unshift_norm = unshift;
      jb.logical_cols = D;
      jb.bytes = static_cast<size_t>(D) * sizeof(float);
      jb.dst_norm_va = dst_va;
      jobs.push_back(jb);
      return true;
    };

    size_t n_exl3 = 0, n_exl3_i8 = 0, n_fitq2 = 0, n_q8 = 0, n_q6k = 0, n_padded = 0;
    auto add_mat = [&](const std::string& name, int32_t l_rows, int32_t l_cols,
                       DevMatrix& dm, bool is_lm_head = false) -> bool {
      const auto* t = req_tensor(name);
      if (!t) return false;
      MixASlabJob jb{};
      jb.t0 = t;
      jb.logical_rows = l_rows;
      jb.logical_cols = l_cols;
      jb.dst_mat = &dm;
      jb.is_lm_head = is_lm_head;
      if (t->gguf_type == muse_exl3::kGgufTypeI8) {
        if (is_lm_head) {
          err = "Mix-A GGUF lm_head must be Q8_0 or Q6_K for GPU shortlist & DFlash-2";
          return false;
        }
        if (t->n_bytes >= 4u && std::memcmp(t->data, "FTQ2", 4u) == 0) {
          if (!muse_fitq2::parse_fitq2_header(t->data, t->n_bytes, jb.fq2, jb.fq2_lay)) {
            err = name + ": invalid FTQ2 tensor header or truncated payload";
            return false;
          }
          if (static_cast<int32_t>(jb.fq2.rows) < l_rows || static_cast<int32_t>(jb.fq2.cols) < l_cols) {
            err = "FITQ2 padded dims smaller than logical dims on " + name;
            return false;
          }
          if (static_cast<int32_t>(jb.fq2.rows) != l_rows || static_cast<int32_t>(jb.fq2.cols) != l_cols) {
            ++n_padded;
          }
          jb.kind = MixASlabJob::Fitq2;
          const size_t tiles_aligned = align_up(jb.fq2_lay.tiles_bytes, 64u);
          const size_t scales_aligned = align_up(jb.fq2_lay.scales_bytes, 64u);
          jb.sc_off = tiles_aligned;
          jb.suh_off = tiles_aligned + scales_aligned;
          jb.bytes = jb.suh_off + align_up(jb.fq2_lay.suh_bytes, 64u);
          dm.kind = DevMatKind::Fitq2;
          dm.rows = static_cast<int32_t>(jb.fq2.rows);
          dm.cols = static_cast<int32_t>(jb.fq2.cols);
          dm.logical_rows = l_rows;
          dm.logical_cols = l_cols;
          dm.exl3_b_bits = jb.fq2.code_id;
          dm.exl3_l_bits = jb.fq2.L;
          dm.exl3_had_in = ((jb.fq2.flags & muse_fitq2::kFitq2FlagHasSuhHad128) != 0u) ? 128u : 0u;
          dm.exl3_had_out = 0u;
          ++n_fitq2;
          jobs.push_back(jb);
          return true;
        }
        const bool is_i8_fmt = muse_exl3::is_exl3i8_magic(t->data, t->n_bytes);
        if (is_i8_fmt) {
          if (!muse_exl3::parse_exl3i8_header(t->data, t->n_bytes, jb.exl, err)) {
            err = name + ": " + err;
            return false;
          }
        } else if (!muse_exl3::parse_exl3t16_header(t->data, t->n_bytes, jb.exl, err)) {
          err = name + ": " + err;
          return false;
        }
        if (jb.exl.out_dim < l_rows || jb.exl.in_dim < l_cols) {
          err = std::string("Mix-A ") + (is_i8_fmt ? "EXL3I8" : "EXL3T16") +
                " padded dims smaller than logical dims on " + name;
          return false;
        }
        if (jb.exl.out_dim != l_rows || jb.exl.in_dim != l_cols) ++n_padded;
        jb.kind = is_i8_fmt ? MixASlabJob::Exl3I8 : MixASlabJob::Exl3;
        const size_t tiles_aligned = align_up(jb.exl.repacked_tiles_bytes, 64u);
        const size_t suh_aligned = align_up(jb.exl.suh_bytes, 64u);
        jb.suh_off = tiles_aligned;
        jb.svh_off = align_up(tiles_aligned + suh_aligned, is_i8_fmt ? 256u : 64u);
        const size_t svh_store_b = is_i8_fmt ? jb.exl.row_scale_bytes : jb.exl.svh_bytes;
        jb.bytes = jb.svh_off + align_up(svh_store_b, 64u);
        dm.kind = is_i8_fmt ? DevMatKind::Exl3I8 : DevMatKind::Exl3T16;
        dm.rows = jb.exl.out_dim;
        dm.cols = jb.exl.in_dim;
        dm.logical_rows = l_rows;
        dm.logical_cols = l_cols;
        dm.exl3_b_bits = jb.exl.b_bits;
        dm.exl3_l_bits = jb.exl.l_bits;
        dm.exl3_had_in = jb.exl.had_in_blk;
        dm.exl3_had_out = jb.exl.had_out_blk;
        if (is_i8_fmt) ++n_exl3_i8; else ++n_exl3;
        jobs.push_back(jb);
        return true;
      }
      if (t->gguf_type == muse_exl3::kGgufTypeQ8_0 || t->gguf_type == muse_exl3::kGgufTypeQ6_K) {
        const int32_t pad_cols = static_cast<int32_t>(t->ne[0]);
        const int32_t pad_rows = static_cast<int32_t>(t->ne[1]);
        if (pad_cols < l_cols || pad_rows < l_rows || (l_cols % 32) != 0) {
          err = "Mix-A Q8_0/Q6_K invalid padded shape on " + name;
          return false;
        }
        if (pad_cols != l_cols || pad_rows != l_rows) ++n_padded;
        if (t->gguf_type == muse_exl3::kGgufTypeQ8_0) ++n_q8; else ++n_q6k;
        jb.kind = MixASlabJob::Q8Single;
        const size_t nblk = static_cast<size_t>(l_cols) / 32u;
        jb.sc_stride = align_up(nblk, 16u);
        const size_t qs_b = static_cast<size_t>(l_rows) * static_cast<size_t>(l_cols);
        jb.sc_off = align_up(qs_b, 256u);
        jb.bytes = jb.sc_off + static_cast<size_t>(l_rows) * jb.sc_stride * sizeof(uint16_t);
        dm.kind = DevMatKind::Q8Soa;
        dm.rows = l_rows;
        dm.cols = l_cols;
        dm.logical_rows = l_rows;
        dm.logical_cols = l_cols;
        dm.sc_stride = static_cast<int32_t>(jb.sc_stride);
        jobs.push_back(jb);
        return true;
      }
      err = "Mix-A GGUF unsupported tensor type " + std::to_string(t->gguf_type) + " on " + name;
      return false;
    };

    auto add_fused_kv = [&](int32_t l, DevMatrix& dm) -> bool {
      const std::string kn = "blk." + std::to_string(l) + ".attn_k.weight";
      const std::string vn = "blk." + std::to_string(l) + ".attn_v.weight";
      const auto* tk = req_tensor(kn);
      const auto* tv = req_tensor(vn);
      if (!tk || !tv) return false;
      if ((tk->gguf_type != muse_exl3::kGgufTypeQ8_0 && tk->gguf_type != muse_exl3::kGgufTypeQ6_K) ||
          (tv->gguf_type != muse_exl3::kGgufTypeQ8_0 && tv->gguf_type != muse_exl3::kGgufTypeQ6_K)) {
        err = "Mix-A GGUF expected Q8_0/Q6_K attn_k/v on layer " + std::to_string(l);
        return false;
      }
      if (static_cast<int32_t>(tk->ne[0]) < D || static_cast<int32_t>(tk->ne[1]) < kvdim ||
          static_cast<int32_t>(tv->ne[0]) < D || static_cast<int32_t>(tv->ne[1]) < kvdim) {
        err = "Mix-A GGUF attn_k/v shape mismatch on layer " + std::to_string(l);
        return false;
      }
      if (static_cast<int32_t>(tk->ne[0]) != D || static_cast<int32_t>(tk->ne[1]) != kvdim) ++n_padded;
      if (static_cast<int32_t>(tv->ne[0]) != D || static_cast<int32_t>(tv->ne[1]) != kvdim) ++n_padded;
      n_q8 += (tk->gguf_type == muse_exl3::kGgufTypeQ8_0 ? 1u : 0u) +
              (tv->gguf_type == muse_exl3::kGgufTypeQ8_0 ? 1u : 0u);
      n_q6k += (tk->gguf_type == muse_exl3::kGgufTypeQ6_K ? 1u : 0u) +
               (tv->gguf_type == muse_exl3::kGgufTypeQ6_K ? 1u : 0u);
      MixASlabJob jb{};
      jb.kind = MixASlabJob::Q8FusedKv;
      jb.t0 = tk;
      jb.t1 = tv;
      jb.logical_rows = 2 * kvdim;
      jb.logical_cols = D;
      jb.dst_mat = &dm;
      const size_t nblk = static_cast<size_t>(D) / 32u;
      jb.sc_stride = align_up(nblk, 16u);
      const size_t qs_b = static_cast<size_t>(2 * kvdim) * static_cast<size_t>(D);
      jb.sc_off = align_up(qs_b, 256u);
      jb.bytes = jb.sc_off + static_cast<size_t>(2 * kvdim) * jb.sc_stride * sizeof(uint16_t);
      dm.kind = DevMatKind::Q8Soa;
      dm.rows = 2 * kvdim;
      dm.cols = D;
      dm.logical_rows = 2 * kvdim;
      dm.logical_cols = D;
      dm.sc_stride = static_cast<int32_t>(jb.sc_stride);
      jobs.push_back(jb);
      return true;
    };

    if (!add_mat("token_embd.weight", V, D, dev_embed_, false) ||
        !add_norm("output_norm.weight", /*unshift=*/false, &dev_final_norm_) ||
        !add_mat("output.weight", V, D, dev_lm_head_, /*is_lm_head=*/true)) {
      return false;
    }
    dev_layers_.assign(static_cast<size_t>(arch.n_layers), DevLayer{});
    for (int32_t l = 0; l < arch.n_layers; ++l) {
      auto& dl = dev_layers_[static_cast<size_t>(l)];
      dl.is_mixa_split = true;
      dl.qkvg.kind = DevMatKind::Exl3T16;
      dl.mlp_gu.kind = DevMatKind::Exl3T16;
      const std::string p = "blk." + std::to_string(l) + ".";
      if (!add_norm(p + "attn_norm.weight", /*unshift=*/true, &dl.input_ln) ||
          !add_norm(p + "post_attention_norm.weight", /*unshift=*/true, &dl.post_attn_ln) ||
          !add_norm(p + "ffn_norm.weight", /*unshift=*/true, &dl.pre_ffn_ln) ||
          !add_norm(p + "post_ffw_norm.weight", /*unshift=*/true, &dl.post_ffn_ln) ||
          !add_mat(p + "attn_q.weight", qdim, D, dl.mixa_q) ||
          !add_mat(p + "attn_gate.weight", qdim, D, dl.mixa_gate) ||
          !add_fused_kv(l, dl.mixa_kv) ||
          !add_mat(p + "attn_output.weight", D, qdim, dl.o_proj) ||
          !add_mat(p + "ffn_gate.weight", H, D, dl.mixa_ffn_gate) ||
          !add_mat(p + "ffn_up.weight", H, D, dl.mixa_ffn_up) ||
          !add_mat(p + "ffn_down.weight", D, H, dl.mlp_down)) {
        return false;
      }
    }

    constexpr size_t kSlabCap = 2ull << 30;
    const unsigned n_threads =
        std::min<unsigned>(16u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
    auto write_q8_rows = [&](const muse_exl3::MixAGgufTensor* t, int32_t row_dst_off,
                             int32_t n_rows, int32_t l_cols, size_t sc_off,
                             size_t sc_stride, uint8_t* dst_base) {
      const size_t pad_cols = static_cast<size_t>(t->ne[0]);
      const bool is_q8 = (t->gguf_type == muse_exl3::kGgufTypeQ8_0);
      const size_t raw_row_b = is_q8 ? ((pad_cols / 32u) * 34u) : ((pad_cols / 256u) * 210u);
      auto worker = [&](int32_t r0, int32_t r1) {
        std::vector<float> tmp(is_q8 ? 0u : pad_cols, 0.0f);
        for (int32_t r = r0; r < r1; ++r) {
          const uint8_t* src_r = t->data + static_cast<size_t>(r) * raw_row_b;
          int8_t* dst_qs = reinterpret_cast<int8_t*>(dst_base) +
                           static_cast<size_t>(row_dst_off + r) * static_cast<size_t>(l_cols);
          uint16_t* dst_sc = reinterpret_cast<uint16_t*>(dst_base + sc_off) +
                             static_cast<size_t>(row_dst_off + r) * sc_stride;
          if (is_q8) {
            muse_exl3::unpack_gguf_q8_0_row_to_soa(
                src_r, static_cast<size_t>(l_cols), dst_qs, dst_sc, sc_stride);
          } else {
            muse_exl3::dequant_gguf_q6_k_row(src_r, pad_cols, tmp.data());
            quant_row_q8_soa(tmp.data(), static_cast<size_t>(l_cols), dst_qs, dst_sc);
            const size_t nblk = static_cast<size_t>(l_cols) / 32u;
            if (sc_stride > nblk) {
              std::memset(dst_sc + nblk, 0, (sc_stride - nblk) * sizeof(uint16_t));
            }
          }
        }
      };
      if (n_rows >= 512 && n_threads > 1u) {
        std::vector<std::thread> ths;
        const int32_t chunk = (n_rows + static_cast<int32_t>(n_threads) - 1) / static_cast<int32_t>(n_threads);
        for (unsigned ti = 0; ti < n_threads; ++ti) {
          const int32_t b0 = static_cast<int32_t>(ti) * chunk;
          const int32_t b1 = std::min(n_rows, b0 + chunk);
          if (b0 < b1) ths.emplace_back(worker, b0, b1);
        }
        for (auto& th : ths) th.join();
      } else {
        worker(0, n_rows);
      }
    };

    size_t jidx = 0;
    while (jidx < jobs.size()) {
      size_t slab_sz = 0;
      size_t jend = jidx;
      while (jend < jobs.size()) {
        const size_t nxt = align_up(slab_sz, 256u) + jobs[jend].bytes;
        if (jend > jidx && nxt > kSlabCap) break;
        slab_sz = nxt;
        ++jend;
      }
      const size_t alloc_sz = std::max<size_t>(4096u, align_up(slab_sz, 4096u));
      GpuBuf slab{};
      if (!gpu_alloc_device(alloc_sz, 2ull << 20, slab, err)) return false;
#if (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA) || \
    (defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE)
      std::vector<uint8_t> host_buf(alloc_sz, 0u);
      uint8_t* slab_ptr = host_buf.data();
#elif defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      const bool stage_host = (slab.cpu_ptr == nullptr) || (kfd_ != nullptr && kfd_->is_discrete_vram());
      std::vector<uint8_t> host_buf(stage_host ? alloc_sz : 0u, 0u);
      if (!stage_host) std::memset(slab.cpu_bytes(), 0, alloc_sz);
      uint8_t* slab_ptr = stage_host ? host_buf.data() : slab.cpu_bytes();
#else
      std::memset(slab.cpu_bytes(), 0, alloc_sz);
      uint8_t* slab_ptr = slab.cpu_bytes();
#endif
      size_t off = 0;
      const MixASlabJob* lm_job = nullptr;
      size_t lm_off = 0;
      for (size_t i = jidx; i < jend; ++i) {
        off = align_up(off, 256u);
        auto& jb = jobs[i];
        uint8_t* dst = slab_ptr + off;
        const uint64_t item_va = slab.va + off;
        if (jb.kind == MixASlabJob::NormF32) {
          const float* src = reinterpret_cast<const float*>(jb.t0->data);
          float* out = reinterpret_cast<float*>(dst);
          for (int32_t c = 0; c < jb.logical_cols; ++c) {
            out[c] = jb.unshift_norm ? (src[c] - 1.0f) : src[c];
          }
          *jb.dst_norm_va = item_va;
        } else if (jb.kind == MixASlabJob::Exl3 || jb.kind == MixASlabJob::Exl3I8) {
          const int32_t tiles_r = jb.exl.out_dim >> 4;
          const uint8_t* src_tiles = jb.t0->data + jb.exl.tiles_off;
          const auto repack_fn = jb.exl.is_i8 ? muse_exl3::repack_exl3i8_simd32_k8_rows
                                              : muse_exl3::repack_exl3t16_simd32_k8_rows;
          if (tiles_r >= 32 && n_threads > 1u) {
            std::vector<std::thread> ths;
            const int32_t chunk = (tiles_r + static_cast<int32_t>(n_threads) - 1) / static_cast<int32_t>(n_threads);
            for (unsigned ti = 0; ti < n_threads; ++ti) {
              const int32_t tr0 = static_cast<int32_t>(ti) * chunk;
              const int32_t tr1 = std::min(tiles_r, tr0 + chunk);
              if (tr0 < tr1) {
                ths.emplace_back(repack_fn, src_tiles, dst, jb.exl.in_dim, jb.exl.b_bits, tr0, tr1);
              }
            }
            for (auto& th : ths) th.join();
          } else {
            repack_fn(src_tiles, dst, jb.exl.in_dim, jb.exl.b_bits, 0, tiles_r);
          }
          std::memcpy(dst + jb.suh_off, jb.t0->data + jb.exl.suh_off, jb.exl.suh_bytes);
          if (jb.exl.is_i8) {
            muse_exl3::fold_exl3i8_svh_scale_f32(
                jb.t0->data + jb.exl.svh_off,
                jb.t0->data + jb.exl.row_scale_off,
                jb.exl.out_dim,
                reinterpret_cast<float*>(dst + jb.svh_off));
          } else {
            std::memcpy(dst + jb.svh_off, jb.t0->data + jb.exl.svh_off, jb.exl.svh_bytes);
          }
          jb.dst_mat->va = item_va;
          jb.dst_mat->suh_va = item_va + jb.suh_off;
          jb.dst_mat->svh_va = item_va + jb.svh_off;
        } else if (jb.kind == MixASlabJob::Fitq2) {
          std::memcpy(dst, jb.t0->data + jb.fq2_lay.tiles_off, jb.fq2_lay.tiles_bytes);
          std::memcpy(dst + jb.sc_off, jb.t0->data + jb.fq2_lay.scales_off, jb.fq2_lay.scales_bytes);
          if (jb.fq2_lay.suh_bytes > 0u) {
            std::memcpy(dst + jb.suh_off, jb.t0->data + jb.fq2_lay.suh_off, jb.fq2_lay.suh_bytes);
          }
          jb.dst_mat->va = item_va;
          jb.dst_mat->sc_va = item_va + jb.sc_off;
          jb.dst_mat->suh_va = (jb.fq2_lay.suh_bytes > 0u) ? (item_va + jb.suh_off) : 0ull;
          jb.dst_mat->svh_va = 0ull;
        } else if (jb.kind == MixASlabJob::Q8Single) {
          write_q8_rows(jb.t0, 0, jb.logical_rows, jb.logical_cols, jb.sc_off, jb.sc_stride, dst);
          jb.dst_mat->va = item_va;
          jb.dst_mat->sc_va = item_va + jb.sc_off;
          if (jb.is_lm_head) {
            lm_job = &jb;
            lm_off = off;
          }
        } else if (jb.kind == MixASlabJob::Q8FusedKv) {
          write_q8_rows(jb.t0, 0, kvdim, jb.logical_cols, jb.sc_off, jb.sc_stride, dst);
          write_q8_rows(jb.t1, kvdim, kvdim, jb.logical_cols, jb.sc_off, jb.sc_stride, dst);
          jb.dst_mat->va = item_va;
          jb.dst_mat->sc_va = item_va + jb.sc_off;
        }
        off += jb.bytes;
      }
#if (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA) || \
    (defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE)
      if (!gpu_h2d(slab, 0, host_buf.data(), alloc_sz, err)) {
        gpu_free(slab);
        return false;
      }
#elif defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      if (stage_host) {
        if (!gpu_h2d(slab, 0, host_buf.data(), alloc_sz, err)) {
          gpu_free(slab);
          return false;
        }
      } else {
        std::atomic_thread_fence(std::memory_order_release);
      }
#else
      std::atomic_thread_fence(std::memory_order_release);
#endif
      if (lm_job != nullptr) {
        if (!init_lm_head_shortlist_from_q8_host(
                slab_ptr + lm_off, lm_job->sc_off,
                lm_job->logical_rows, lm_job->logical_cols,
                static_cast<int32_t>(lm_job->sc_stride), err)) {
          gpu_free(slab);
          return false;
        }
      }
      weight_slabs_.push_back(slab);
      jidx = jend;
    }

    if (n_exl3 > 0 && !exl3_kernels_ready_ && !exl3_cb12i8_kernels_ready_) {
      err = "MuseGlimmerEngine: Mix-A GGUF has EXL3T16 tensors but GPU module lacks k_muse_exl3_*";
      return false;
    }
    if (n_exl3 > 0 && opts_.exl3_fp16 && !exl3_kernels_ready_) {
      err = "MuseGlimmerEngine: --exl3-fp16 requested but GPU module lacks legacy FP16 k_muse_exl3_*";
      return false;
    }
    if (n_exl3_i8 > 0 && !exl3i8_kernels_ready_) {
      err = "MuseGlimmerEngine: Mix-A GGUF has EXL3I8 tensors but GPU module lacks k_muse_exl3i8_*";
      return false;
    }
    if (n_fitq2 > 0 && !fitq2_kernels_ready_) {
      err = "MuseGlimmerEngine: GGUF has FTQ2 tensors but GPU module lacks k_muse_fitq2_*";
      return false;
    }
    if (n_fitq2 > 0) {
      auto dedup_pair_suh = [&](const std::string& n0, DevMatrix& m0,
                                const std::string& n1, DevMatrix& m1) {
        if (m0.kind != DevMatKind::Fitq2 || m1.kind != DevMatKind::Fitq2 ||
            m0.suh_va == 0ull || m1.suh_va == 0ull || m0.cols != m1.cols) return;
        const auto* t0 = gf.find_tensor(n0);
        const auto* t1 = gf.find_tensor(n1);
        if (!t0 || !t1) return;
        muse_fitq2::Fitq2TensorHeader h0{}, h1{};
        muse_fitq2::Fitq2BlobLayout l0{}, l1{};
        if (muse_fitq2::parse_fitq2_header(t0->data, t0->n_bytes, h0, l0) &&
            muse_fitq2::parse_fitq2_header(t1->data, t1->n_bytes, h1, l1) &&
            l0.suh_bytes > 0u && l0.suh_bytes == l1.suh_bytes &&
            std::memcmp(t0->data + l0.suh_off, t1->data + l1.suh_off, l0.suh_bytes) == 0) {
          m1.suh_va = m0.suh_va;
        }
      };
      for (int32_t l = 0; l < arch.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto& dl = dev_layers_[static_cast<size_t>(l)];
        dedup_pair_suh(p + "attn_q.weight", dl.mixa_q, p + "attn_gate.weight", dl.mixa_gate);
        dedup_pair_suh(p + "ffn_gate.weight", dl.mixa_ffn_gate, p + "ffn_up.weight", dl.mixa_ffn_up);
      }
    }
    if (n_exl3 > 0) {
      std::vector<float> cb_host;
      muse_exl3::build_t16_codebook_f32x2(cb_host);
      if (!gpu_alloc_device(cb_host.size() * sizeof(float), 4096u, exl3_cb_buf_, err) ||
          !gpu_h2d(exl3_cb_buf_, 0, cb_host.data(), cb_host.size() * sizeof(float), err)) {
        return false;
      }
    }

    int32_t max_pad_dim = static_cast<int32_t>(align_up(static_cast<size_t>(std::max({D, H, qdim, 2 * kvdim})), 256u));
    for (const auto& dl : dev_layers_) {
      max_pad_dim = std::max({max_pad_dim, dl.mixa_q.rows, dl.mixa_q.cols,
                              dl.o_proj.rows, dl.o_proj.cols,
                              dl.mixa_ffn_gate.rows, dl.mixa_ffn_gate.cols,
                              dl.mlp_down.rows, dl.mlp_down.cols});
    }
    const size_t max_m = static_cast<size_t>(std::max<int32_t>({opts_.max_batch, 128}));
    size_t es_off = 0;
    auto carve_es = [&](size_t b, size_t& out_o) {
      es_off = align_up(es_off, 256u);
      out_o = es_off;
      es_off += b;
    };
    // Keep exl3_y_rot_f32_off_ last so any fallback Split-K slice never overlaps *_1_off_.
    carve_es(max_m * static_cast<size_t>(max_pad_dim) * sizeof(float), exl3_x_rot_f32_off_);
    carve_es(max_m * static_cast<size_t>(max_pad_dim) * sizeof(float), exl3_x_rot_f32_1_off_);
    carve_es(max_m * static_cast<size_t>(max_pad_dim) * sizeof(uint16_t), exl3_x_rot_f16_off_);
    carve_es(max_m * static_cast<size_t>(max_pad_dim) * sizeof(uint16_t), exl3_x_rot_f16_1_off_);
    const bool need_exl3i8_scratch =
        (n_exl3_i8 > 0) || (n_fitq2 > 0) ||
        (n_exl3 > 0 && !opts_.exl3_fp16 && exl3_cb12i8_kernels_ready_);
    if (need_exl3i8_scratch) {
      const size_t xd_elem_bytes = (n_fitq2 > 0) ? (2u * sizeof(float)) : sizeof(float);
      carve_es(max_m * static_cast<size_t>(max_pad_dim) * sizeof(int8_t), exl3i8_x_q8_off_);
      carve_es(max_m * static_cast<size_t>(max_pad_dim) * sizeof(int8_t), exl3i8_x_q8_1_off_);
      carve_es(max_m * static_cast<size_t>((max_pad_dim + 127) / 128) * xd_elem_bytes, exl3i8_x_d_off_);
      carve_es(max_m * static_cast<size_t>((max_pad_dim + 127) / 128) * xd_elem_bytes, exl3i8_x_d_1_off_);
    }
    carve_es(max_m * static_cast<size_t>(max_pad_dim) * sizeof(float), exl3_y_rot_f32_1_off_);
    carve_es(max_m * static_cast<size_t>(max_pad_dim) * sizeof(float), exl3_y_rot_f32_off_);
    if (!gpu_alloc_device(align_up(es_off, 4096u), 2ull << 20, exl3_scratch_buf_, err)) {
      return false;
    }

    arch_ = arch;
    if (!configure_kv_layer_maps(err)) return false;
    if (!init_kv_visits_and_loop_sidecar_aql(err)) return false;
    if (!alloc_runtime_state_aql(err)) return false;
    if (!build_mlp_down_transpose_gpu(err)) return false;
    const auto v_pad = gf.kv_u64("muse_glimmer.vocab_size_padded").value_or(static_cast<uint64_t>(V));
    const auto pad_blk = gf.kv_u64("kps.pad.block").value_or(256ull);
    const char* t16_mode = (n_exl3 == 0) ? "none"
        : ((!opts_.exl3_fp16 && exl3_cb12i8_kernels_ready_) ? "cb12_i8" : "fp16");
    std::fprintf(stderr,
        "[annul_muse] Mix-A GGUF poured: %s (fitq2=%zu exl3_t16=%zu[%s] exl3_i8=%zu q8_0=%zu q6_k=%zu pad_sliced=%zu pad_blk=%llu vocab=%d/%llu)\n",
        gguf_path.filename().string().c_str(), n_fitq2, n_exl3, t16_mode, n_exl3_i8, n_q8, n_q6k, n_padded,
        static_cast<unsigned long long>(pad_blk), V, static_cast<unsigned long long>(v_pad));
    gf.advise_dontneed();
    model_loaded_ = true;
    return true;
  }

  struct MuseLoopVisitSpec {
    int32_t kv_visit_idx = 0;
    int32_t layer = 0;
    int32_t pass = 0;
    int32_t swa_slot = -1;
    int32_t full_slot = -1;
    int32_t full_pool_slot = -1;
    bool is_swa = false;
    bool is_hi = false;
    bool is_tq4 = false;
    bool save_prelude = false;
    bool reload_prelude = false;
    bool use_ctrl = false;
    bool record_state = false;
    int32_t state_idx = -1;
    bool swap_states = false;
    bool capture_tap = true;
  };

  struct DevLoopLayer {
    uint64_t query_va = 0;                 // [4, D] F32
    std::array<uint64_t, 4> down_va{};     // [R, 2*D] F32
    std::array<uint64_t, 4> gain_va{};     // [D, R] F32
    std::array<uint64_t, 4> forget_va{};   // [D, R] F32
  };

  [[nodiscard]] int32_t kv_visit_count() const noexcept {
    return (n_kv_visits_ > 0) ? n_kv_visits_ : arch_.n_layers;
  }

  static DevMatrix slice_dev_matrix_rows(const DevMatrix& src, int32_t row_off, int32_t sub_rows) noexcept {
    DevMatrix out = src;
    out.rows = sub_rows;
    out.logical_rows = sub_rows;
    out.q4_va = 0;
    out.q4d_va = 0;
    if (src.kind == DevMatKind::Had128S4H75) {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      const size_t n_grp = static_cast<size_t>(src.cols) / 128u;
      out.va = src.va + (static_cast<size_t>(row_off) / 8u) * n_grp * 512u;
      out.sc_va = src.sc_va + (static_cast<size_t>(row_off) / 8u) * n_grp * 8u * sizeof(uint16_t);
#else
      out.va = src.va + static_cast<size_t>(row_off) * (static_cast<size_t>(src.cols) / 2u);
      out.sc_va = src.sc_va + static_cast<size_t>(row_off) * static_cast<size_t>(src.sc_stride) * sizeof(uint16_t);
#endif
    } else if (src.kind == DevMatKind::Mxfp4Soa) {
      out.va = src.va + static_cast<size_t>(row_off) * (static_cast<size_t>(src.cols) / 2u);
      out.sc_va = src.sc_va + static_cast<size_t>(row_off) * static_cast<size_t>(src.sc_stride);
    } else if (src.kind == DevMatKind::Q8Soa) {
      out.va = src.va + static_cast<size_t>(row_off) * static_cast<size_t>(src.cols);
      out.sc_va = src.sc_va + static_cast<size_t>(row_off) * static_cast<size_t>(src.sc_stride) * sizeof(uint16_t);
    } else if (src.kind == DevMatKind::Bf16) {
      out.va = src.va + static_cast<size_t>(row_off) * static_cast<size_t>(src.cols) * sizeof(uint16_t);
    }
    return out;
  }

  bool init_kv_visits_and_loop_sidecar_aql(std::string& err) {
    gpu_free(loop_weight_slab_);
    gpu_free(loop_scratch_buf_);
    dev_loop_layers_.clear();
    visits_.clear();
    loop_sidecar_loaded_ = false;
    loop_start_ = 0;
    loop_end_ = 0;
    loop_passes_ = 1;
    loop_rank_ = 0;
    n_kv_visits_ = 0;

    if (!opts_.loop_sidecar_path.empty() && opts_.loop_sidecar_path != "off") {
      if (!loop_kernels_ready_) {
        err = "MuseGlimmerEngine: GPU module missing loop sidecar kernels (k_muse_loop_* / k_muse_copy_cols_f32)";
        return false;
      }
      muse_exl3::MixAGgufFile lgf;
      if (!lgf.open(opts_.loop_sidecar_path, err)) return false;
      const std::string_view gtype = lgf.kv_str("general.type").value_or("");
      if (gtype != "loop") {
        err = "Loop sidecar " + opts_.loop_sidecar_path + " has general.type!='loop'";
        return false;
      }
      const std::string arch_name(lgf.kv_str("general.architecture").value_or("muse_glimmer"));
      auto req_i32 = [&](const std::string& key, int32_t& dst) -> bool {
        const auto v = lgf.kv_u64(key);
        if (!v.has_value()) {
          err = "Loop sidecar missing metadata key: " + key;
          return false;
        }
        dst = static_cast<int32_t>(*v);
        return true;
      };
      int32_t start = 0, end = 0, def_passes = 1, rank = 0;
      if (!req_i32(arch_name + ".loop.start", start) ||
          !req_i32(arch_name + ".loop.end", end) ||
          !req_i32(arch_name + ".loop.count", def_passes) ||
          !req_i32(arch_name + ".loop.gate_rank", rank)) {
        return false;
      }
      const int32_t eff_passes = (opts_.loop_passes > 0) ? opts_.loop_passes : def_passes;
      if (start < 0 || end <= start || end > arch_.n_layers || (end - start) > 32) {
        err = "Loop sidecar invalid layer range [" + std::to_string(start) + ".." + std::to_string(end) + ")";
        return false;
      }
      if (rank <= 0 || rank > 512 || eff_passes < 1 || eff_passes > 16) {
        err = "Loop sidecar invalid rank/passes";
        return false;
      }

      const uint64_t D = static_cast<uint64_t>(arch_.dim);
      const uint64_t R = static_cast<uint64_t>(rank);
      const int32_t span = end - start;
      struct LoopCopyJob {
        const muse_exl3::MixAGgufTensor* t = nullptr;
        size_t count = 0;
        size_t off = 0;
        uint64_t* dst_va = nullptr;
      };
      std::vector<LoopCopyJob> cjobs;
      cjobs.reserve(static_cast<size_t>(span) * 13u);
      dev_loop_layers_.assign(static_cast<size_t>(span), DevLoopLayer{});
      size_t slab_bytes = 0;
      auto add_t = [&](const std::string& tname, uint64_t ne0, uint64_t ne1, uint64_t* dst_va) -> bool {
        const auto* t = lgf.find_tensor(tname);
        if (!t) {
          err = "Loop sidecar missing tensor: " + tname;
          return false;
        }
        if (t->n_dims != 2 || t->ne[0] != ne0 || t->ne[1] != ne1) {
          err = "Loop sidecar tensor shape mismatch on " + tname;
          return false;
        }
        if (t->gguf_type != muse_exl3::kGgufTypeF32 &&
            t->gguf_type != muse_exl3::kGgufTypeF16 &&
            t->gguf_type != muse_exl3::kGgufTypeBF16) {
          err = "Loop sidecar unsupported tensor dtype on " + tname;
          return false;
        }
        slab_bytes = align_up(slab_bytes, 256u);
        const size_t cnt = static_cast<size_t>(ne0) * static_cast<size_t>(ne1);
        cjobs.push_back(LoopCopyJob{t, cnt, slab_bytes, dst_va});
        slab_bytes += cnt * sizeof(float);
        return true;
      };
      static constexpr std::array<const char*, 4> kSites{"q", "k", "v", "ffn"};
      for (int32_t il = start; il < end; ++il) {
        auto& dl = dev_loop_layers_[static_cast<size_t>(il - start)];
        const std::string pfx = "blk." + std::to_string(il) + ".";
        if (!add_t(pfx + "loop_msg_query.weight", D, 4u, &dl.query_va)) return false;
        for (size_t c = 0; c < 4u; ++c) {
          const std::string sp = pfx + "loop_" + kSites[c] + "_ctrl_";
          if (!add_t(sp + "down.weight", 2u * D, R, &dl.down_va[c]) ||
              !add_t(sp + "gain.weight", R, D, &dl.gain_va[c]) ||
              !add_t(sp + "forget.weight", R, D, &dl.forget_va[c])) {
            return false;
          }
        }
      }
      const size_t alloc_sz = std::max<size_t>(4096u, align_up(slab_bytes, 4096u));
      if (!gpu_alloc_device(alloc_sz, 2ull << 20, loop_weight_slab_, err)) return false;
      std::vector<uint8_t> host_buf;
      uint8_t* dst_base = nullptr;
#if (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA) || \
    (defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE)
      host_buf.assign(alloc_sz, 0u);
      dst_base = host_buf.data();
#elif defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      const bool stage_host = (loop_weight_slab_.cpu_ptr == nullptr) || (kfd_ != nullptr && kfd_->is_discrete_vram());
      if (stage_host) host_buf.assign(alloc_sz, 0u);
      else std::memset(loop_weight_slab_.cpu_bytes(), 0, alloc_sz);
      dst_base = stage_host ? host_buf.data() : loop_weight_slab_.cpu_bytes();
#else
      std::memset(loop_weight_slab_.cpu_bytes(), 0, alloc_sz);
      dst_base = loop_weight_slab_.cpu_bytes();
#endif
      for (const auto& jb : cjobs) {
        float* out = reinterpret_cast<float*>(dst_base + jb.off);
        if (jb.t->gguf_type == muse_exl3::kGgufTypeF32) {
          std::memcpy(out, jb.t->data, jb.count * sizeof(float));
        } else if (jb.t->gguf_type == muse_exl3::kGgufTypeF16) {
          const uint16_t* s16 = reinterpret_cast<const uint16_t*>(jb.t->data);
          for (size_t i = 0; i < jb.count; ++i) out[i] = f16_to_f32_host(s16[i]);
        } else {
          const uint16_t* b16 = reinterpret_cast<const uint16_t*>(jb.t->data);
          for (size_t i = 0; i < jb.count; ++i) out[i] = bf16_to_f32_host(b16[i]);
        }
        *jb.dst_va = loop_weight_slab_.va + jb.off;
      }
#if (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA) || \
    (defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE)
      if (!gpu_h2d(loop_weight_slab_, 0, host_buf.data(), alloc_sz, err)) return false;
#elif defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      if (stage_host) {
        if (!gpu_h2d(loop_weight_slab_, 0, host_buf.data(), alloc_sz, err)) return false;
      } else {
        std::atomic_thread_fence(std::memory_order_release);
      }
#else
      std::atomic_thread_fence(std::memory_order_release);
#endif
      lgf.advise_dontneed();
      loop_sidecar_loaded_ = true;
      loop_start_ = start;
      loop_end_ = end;
      loop_passes_ = eff_passes;
      loop_rank_ = rank;
      std::fprintf(stderr,
          "[annul_muse] Loop sidecar poured: %s (layers=[%d..%d) passes=%d rank=%d slab=%.1f MiB)\n",
          std::filesystem::path(opts_.loop_sidecar_path).filename().string().c_str(),
          loop_start_, loop_end_, loop_passes_, loop_rank_,
          static_cast<double>(alloc_sz) / (1024.0 * 1024.0));
    }

    if (loop_sidecar_loaded_ && loop_passes_ > 1) {
      for (int32_t l = 0; l < loop_start_; ++l) {
        MuseLoopVisitSpec v{};
        v.layer = l;
        v.pass = 0;
        v.capture_tap = true;
        visits_.push_back(v);
      }
      for (int32_t p = 1; p <= loop_passes_; ++p) {
        for (int32_t l = loop_start_; l < loop_end_; ++l) {
          MuseLoopVisitSpec v{};
          v.layer = l;
          v.pass = p;
          v.save_prelude = (l == loop_start_ && p == 1);
          v.reload_prelude = (l == loop_start_ && p >= 2);
          v.use_ctrl = (p >= 2);
          v.record_state = (p < loop_passes_);
          v.state_idx = v.record_state ? (loop_end_ - 1 - l) : -1;
          v.swap_states = (l == loop_end_ - 1 && p < loop_passes_);
          v.capture_tap = (p == loop_passes_);
          visits_.push_back(v);
        }
      }
      for (int32_t l = loop_end_; l < arch_.n_layers; ++l) {
        MuseLoopVisitSpec v{};
        v.layer = l;
        v.pass = 0;
        v.capture_tap = true;
        visits_.push_back(v);
      }
    } else {
      visits_.reserve(static_cast<size_t>(arch_.n_layers));
      for (int32_t l = 0; l < arch_.n_layers; ++l) {
        MuseLoopVisitSpec v{};
        v.layer = l;
        v.pass = 0;
        v.capture_tap = true;
        visits_.push_back(v);
      }
    }

    swa_map_.assign(static_cast<size_t>(arch_.n_layers), -1);
    full_map_.assign(static_cast<size_t>(arch_.n_layers), -1);
    compact_tq4_layers_.clear();
    compact_f16_layers_.clear();
    n_swa_layers_ = 0;
    n_full_layers_ = 0;
    n_full_lo_layers_ = 0;
    n_full_hi_layers_ = 0;
    for (size_t vi = 0; vi < visits_.size(); ++vi) {
      auto& v = visits_[vi];
      const size_t ul = static_cast<size_t>(v.layer);
      v.kv_visit_idx = static_cast<int32_t>(vi);
      v.is_swa = arch_.is_sliding[ul];
      v.is_tq4 = (ul < layer_is_tq4_.size()) ? (layer_is_tq4_[ul] != 0u) : use_tq4_kv();
      if (v.is_swa) {
        v.swa_slot = n_swa_layers_++;
        if (swa_map_[ul] < 0) swa_map_[ul] = v.swa_slot;
      } else {
        v.full_slot = n_full_layers_++;
        v.is_hi = (ul < full_is_hi_.size()) && (full_is_hi_[ul] != 0u);
        v.full_pool_slot = v.is_hi ? (n_full_hi_layers_++) : (n_full_lo_layers_++);
        if (full_map_[ul] < 0) full_map_[ul] = v.full_slot;
      }
      if (v.is_tq4) compact_tq4_layers_.push_back(static_cast<int32_t>(vi));
      else compact_f16_layers_.push_back(static_cast<int32_t>(vi));
    }
    n_kv_visits_ = static_cast<int32_t>(visits_.size());
    return true;
  }

#if (!defined(ANNUL_HAS_CATALYST_CUDA) || !ANNUL_HAS_CATALYST_CUDA) && \
    (!defined(ANNUL_HAS_CATALYST_ZE) || !ANNUL_HAS_CATALYST_ZE)
  const uint8_t* weight_va_to_cpu_ptr(uint64_t va, size_t bytes = 1u) const noexcept {
    for (const auto& sl : weight_slabs_) {
      if (sl.cpu_ptr != nullptr && va >= sl.va && bytes <= sl.size &&
          (va - sl.va) <= (sl.size - bytes)) {
        return sl.cpu_bytes() + (va - sl.va);
      }
    }
    return nullptr;
  }
#endif

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  static constexpr int32_t kMlpSparsePartials = 64;
  static constexpr int32_t kDraftSparseMaxM = 16;
  static constexpr int32_t kDraftSparsePartials = 8;
#else
  // 246 = 3 * 82 SMs (RTX 3090) and ~6 * 40 CUs (gfx1151), saturating DRAM BW.
  static constexpr int32_t kMlpSparsePartials = 246;
#endif
  const uint8_t* slab_va_to_cpu_ptr(uint64_t va) const noexcept {
#if (!defined(ANNUL_HAS_CATALYST_CUDA) || !ANNUL_HAS_CATALYST_CUDA) && \
    (!defined(ANNUL_HAS_CATALYST_ZE) || !ANNUL_HAS_CATALYST_ZE)
    return weight_va_to_cpu_ptr(va);
#else
    (void)va;
    return nullptr;
#endif
  }

  bool build_mlp_down_transpose_gpu(std::string& err) {
    mlp_sparse_ready_ = false;
    mlp_sparse_k_ = 0;
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    draft_sparse_ready_ = false;
    draft_sparse_k_ = 0;
#endif
    mlp_sparse_bytes_ = 0u;
    for (auto& sl : mlp_down_t_slabs_) gpu_free(sl);
    mlp_down_t_slabs_.clear();
    gpu_free(mlp_sparse_buf_);
    const bool want_m1 = (opts_.mlp_sparse_keep > 0.0f && opts_.mlp_sparse_keep < 1.0f);
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    const bool want_draft = (opts_.solospec_sparse_draft > 0.0f && opts_.solospec_sparse_draft < 1.0f);
#else
    const bool want_draft = false;
#endif
    if (opts_.weight_mode != MuseWeightMode::Mxfp4 || (!want_m1 && !want_draft)) {
      return true;
    }
    if (want_m1 && (!k_.mlp_gate_m1 || !k_.mlp_sparse_select || !k_.mlp_up_sparse_m1 ||
                    !k_.mlp_down_sparse_m1 || !k_.mlp_down_sparse_reduce)) {
      err = "MuseGlimmerEngine: GPU module missing exact-gate sparse MLP kernels";
      return false;
    }
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (want_draft && (!k_.mlp_gate_wmma_m8 || !k_.mlp_gate_wmma_m16 || !k_.mlp_sparse_compact ||
                       !k_.mlp_up_sparse_wmma_m8 || !k_.mlp_up_sparse_wmma_m16 ||
                       !k_.mlp_down_sparse_k32_m8 || !k_.mlp_down_sparse_k32_m16 ||
                       !k_.mlp_down_sparse_reduce_mn)) {
      err = "MuseGlimmerEngine: Metal library missing block-shared SoloSpec sparse draft MLP kernels";
      return false;
    }
#endif
    const int32_t D = arch_.dim;
    const int32_t H = arch_.intermediate_size;
    if (D <= 0 || H <= 0 || (D % 32) != 0 || (H % 32) != 0) {
      err = "MuseGlimmerEngine: mlp_sparse requires D and H divisible by 32";
      return false;
    }
    for (const auto& dl : dev_layers_) {
      if (dl.mlp_gu.kind != DevMatKind::Mxfp4Soa || dl.mlp_down.kind != DevMatKind::Mxfp4Soa) {
        err = "MuseGlimmerEngine: mlp_sparse requires MXFP4 MLP layers";
        return false;
      }
    }
    const int32_t k_keep = want_m1
        ? std::clamp<int32_t>(
              static_cast<int32_t>(std::llround(static_cast<double>(H) * static_cast<double>(opts_.mlp_sparse_keep))),
              1, H)
        : 0;
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    const int32_t k_draft = want_draft
        ? std::clamp<int32_t>(
              static_cast<int32_t>(
                  std::llround(static_cast<double>(H) * static_cast<double>(opts_.solospec_sparse_draft))),
              1, H)
        : 0;
#endif
    const size_t nblk_h = static_cast<size_t>(H) / 32u;
    const size_t nblk_d = static_cast<size_t>(D) / 32u;
    const size_t sc_stride_t = align_up(nblk_d, 16u);
    const size_t qs_bytes_t = static_cast<size_t>(H) * nblk_d * 16u;
    const size_t sc_off_t = align_up(qs_bytes_t, 256u);
    const size_t layer_bytes = align_up(sc_off_t + static_cast<size_t>(H) * sc_stride_t, 256u);

    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const unsigned n_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<float> tmp_dh(static_cast<size_t>(D) * static_cast<size_t>(H));
    std::vector<uint8_t> host_src_qs;
    std::vector<uint8_t> host_src_sc;
    std::vector<uint8_t> host_dst_layer;
    auto find_weight_slab = [&](uint64_t va, const GpuBuf*& out_sl, size_t& out_off) -> bool {
      for (const auto& sl : weight_slabs_) {
        if (va >= sl.va && va < sl.va + sl.size) {
          out_sl = &sl;
          out_off = static_cast<size_t>(va - sl.va);
          return true;
        }
      }
      return false;
    };

    constexpr size_t kSlabCap = 2ull << 30;
    size_t l = 0;
    while (l < static_cast<size_t>(arch_.n_layers)) {
      size_t end = l;
      size_t slab_sz = 0;
      while (end < static_cast<size_t>(arch_.n_layers) &&
             (end == l || slab_sz + layer_bytes <= kSlabCap)) {
        slab_sz += layer_bytes;
        ++end;
      }
      GpuBuf slab{};
      if (!gpu_alloc_device(slab_sz, 2ull << 20, slab, err)) return false;
      const bool stage_dst = (slab.cpu_ptr == nullptr);
      if (stage_dst && host_dst_layer.size() < layer_bytes) host_dst_layer.assign(layer_bytes, 0u);
      size_t off = 0;
      for (size_t li = l; li < end; ++li) {
        auto& dl = dev_layers_[li];
        const int32_t src_ss = dl.mlp_down.sc_stride;
        const uint8_t* src_qs = slab_va_to_cpu_ptr(dl.mlp_down.va);
        const uint8_t* src_sc = slab_va_to_cpu_ptr(dl.mlp_down.sc_va);
        if (!src_qs || !src_sc) {
          const GpuBuf* qs_sl = nullptr;
          const GpuBuf* sc_sl = nullptr;
          size_t qs_off = 0u, sc_off = 0u;
          const size_t src_qs_bytes = static_cast<size_t>(D) * nblk_h * 16u;
          const size_t src_sc_bytes = static_cast<size_t>(D) * static_cast<size_t>(src_ss);
          if (!find_weight_slab(dl.mlp_down.va, qs_sl, qs_off) ||
              !find_weight_slab(dl.mlp_down.sc_va, sc_sl, sc_off)) {
            gpu_free(slab);
            err = "MuseGlimmerEngine: cannot locate mlp_down slab for transpose";
            return false;
          }
          host_src_qs.resize(src_qs_bytes);
          host_src_sc.resize(src_sc_bytes);
          if (!gpu_d2h(host_src_qs.data(), *qs_sl, qs_off, src_qs_bytes, err) ||
              !gpu_d2h(host_src_sc.data(), *sc_sl, sc_off, src_sc_bytes, err)) {
            gpu_free(slab);
            return false;
          }
          src_qs = host_src_qs.data();
          src_sc = host_src_sc.data();
        }
        uint8_t* base_dst = stage_dst ? host_dst_layer.data() : (slab.cpu_bytes() + off);
        auto decode_rows = [&](int32_t r0, int32_t r1) {
          for (int32_t r = r0; r < r1; ++r) {
            const uint8_t* rq = src_qs + static_cast<size_t>(r) * nblk_h * 16u;
            const uint8_t* rs = src_sc + static_cast<size_t>(r) * static_cast<size_t>(src_ss);
            float* dst = tmp_dh.data() + static_cast<size_t>(r) * static_cast<size_t>(H);
            for (size_t b = 0; b < nblk_h; ++b) {
              const uint8_t e = rs[b];
              float sc = 0.0f;
              if (e != 0u) {
                const uint32_t bits = static_cast<uint32_t>(e) << 23u;
                std::memcpy(&sc, &bits, sizeof(float));
              }
              const uint8_t* qb = rq + b * 16u;
              float* ob = dst + b * 32u;
              for (size_t i = 0; i < 16u; ++i) {
                ob[2u * i + 0u] = kE2M1[qb[i] & 0x0Fu] * sc;
                ob[2u * i + 1u] = kE2M1[(qb[i] >> 4u) & 0x0Fu] * sc;
              }
            }
          }
        };
        auto encode_cols = [&](int32_t h0, int32_t h1) {
          std::vector<float> row_d(static_cast<size_t>(D));
          for (int32_t h = h0; h < h1; ++h) {
            for (int32_t d = 0; d < D; ++d) {
              row_d[static_cast<size_t>(d)] = tmp_dh[static_cast<size_t>(d) * static_cast<size_t>(H) + static_cast<size_t>(h)];
            }
            uint8_t* dq = base_dst + static_cast<size_t>(h) * nblk_d * 16u;
            uint8_t* ds = base_dst + sc_off_t + static_cast<size_t>(h) * sc_stride_t;
            quant_row_mxfp4_soa(row_d.data(), static_cast<size_t>(D), dq, ds);
            if (sc_stride_t > nblk_d) std::memset(ds + nblk_d, 0, sc_stride_t - nblk_d);
          }
        };
        auto run_par = [&](int32_t total, auto&& fn) {
          if (n_threads <= 1u || total < 64) { fn(0, total); return; }
          const int32_t chunk = (total + static_cast<int32_t>(n_threads) - 1) / static_cast<int32_t>(n_threads);
          std::vector<std::thread> ts;
          ts.reserve(n_threads);
          for (unsigned t = 0; t < n_threads; ++t) {
            const int32_t a = static_cast<int32_t>(t) * chunk;
            const int32_t b = std::min(total, a + chunk);
            if (a < b) ts.emplace_back(fn, a, b);
          }
          for (auto& th : ts) th.join();
        };
        run_par(D, decode_rows);
        run_par(H, encode_cols);
        if (stage_dst && !gpu_h2d(slab, off, base_dst, layer_bytes, err)) {
          gpu_free(slab);
          return false;
        }
        dl.mlp_down_t.kind = DevMatKind::Mxfp4Soa;
        dl.mlp_down_t.rows = H;
        dl.mlp_down_t.cols = D;
        dl.mlp_down_t.sc_stride = static_cast<int32_t>(sc_stride_t);
        dl.mlp_down_t.va = slab.va + off;
        dl.mlp_down_t.sc_va = dl.mlp_down_t.va + sc_off_t;
        off += layer_bytes;
      }
      std::atomic_thread_fence(std::memory_order_release);
      mlp_down_t_slabs_.push_back(slab);
      mlp_sparse_bytes_ += slab_sz;
      l = end;
    }

    // Allocate shared scratch workspace for M=1 sparse MLP and/or M<=16 SoloSpec sparse draft.
    size_t so = 0;
    auto carve = [&](size_t bytes, size_t& out_off) {
      so = align_up(so, 256u);
      out_off = so;
      so += bytes;
    };
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    const size_t gate_elems = want_draft ? (static_cast<size_t>(kDraftSparseMaxM) * static_cast<size_t>(H))
                                         : static_cast<size_t>(H);
    const size_t part_elems = std::max(
        want_m1 ? (static_cast<size_t>(kMlpSparsePartials) * static_cast<size_t>(D)) : 0u,
        want_draft ? (static_cast<size_t>(kDraftSparsePartials) * static_cast<size_t>(kDraftSparseMaxM) *
                      static_cast<size_t>(D))
                   : 0u);
#else
    const size_t gate_elems = static_cast<size_t>(H);
    const size_t part_elems = static_cast<size_t>(kMlpSparsePartials) * static_cast<size_t>(D);
#endif
    carve(gate_elems * sizeof(float), mlp_sp_gate_off_);
    carve(512u * sizeof(uint32_t), mlp_sp_hist_off_);
    carve(want_draft ? (static_cast<size_t>(H) * sizeof(int32_t)) : 16u, mlp_sp_ids_off_);
    carve(static_cast<size_t>(H) * sizeof(float), mlp_sp_act_off_);
    carve(part_elems * sizeof(float), mlp_sp_part_off_);
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (want_draft) {
      carve(static_cast<size_t>(H) * sizeof(float), draft_sp_score_off_);
      carve(static_cast<size_t>(kDraftSparseMaxM) * static_cast<size_t>(H) * sizeof(uint16_t), draft_sp_act_f16_off_);
      carve(static_cast<size_t>(kDraftSparseMaxM) * static_cast<size_t>(H) * sizeof(float), draft_sp_gate_raw_off_);
    }
#endif
    if (!gpu_alloc_device(align_up(so, 4096u), 4096u, mlp_sparse_buf_, err)) return false;
    if (!gpu_zero(mlp_sparse_buf_, err)) return false;
    mlp_sparse_k_ = k_keep;
    mlp_sparse_ready_ = want_m1;
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    draft_sparse_k_ = k_draft;
    draft_sparse_ready_ = want_draft;
#endif
    return true;
  }

  bool load_dflash2_amuse_aql(const std::filesystem::path& amuse_path, const MuseDFlash2Config& dcfg, std::string& err) {
    std::ifstream ifs(amuse_path, std::ios::binary);
    if (!ifs) { err = "cannot open " + amuse_path.string(); return false; }
    AmuseDFlash2Header hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || std::memcmp(hdr.magic, "AMUSDF01", 8) != 0 || hdr.version != 1 ||
        hdr.n_layers != static_cast<uint32_t>(dcfg.n_layers)) {
      err = "invalid muse_dflash2.amuse header";
      return false;
    }
    std::vector<uint32_t> lflags(hdr.n_layers);
    std::vector<AmuseItemMeta> metas(hdr.n_items);
    std::vector<uint64_t> slab_sizes(hdr.n_slabs);
    ifs.read(reinterpret_cast<char*>(lflags.data()), static_cast<std::streamsize>(lflags.size() * sizeof(uint32_t)));
    ifs.read(reinterpret_cast<char*>(metas.data()), static_cast<std::streamsize>(metas.size() * sizeof(AmuseItemMeta)));
    ifs.read(reinterpret_cast<char*>(slab_sizes.data()), static_cast<std::streamsize>(slab_sizes.size() * sizeof(uint64_t)));
    df_sel_pred_bf16_.resize(static_cast<size_t>(hdr.pred_bytes / sizeof(uint16_t)));
    df_sel_succ_bf16_.resize(static_cast<size_t>(hdr.succ_bytes / sizeof(uint16_t)));
    if (hdr.pred_bytes) ifs.read(reinterpret_cast<char*>(df_sel_pred_bf16_.data()), static_cast<std::streamsize>(hdr.pred_bytes));
    if (hdr.succ_bytes) ifs.read(reinterpret_cast<char*>(df_sel_succ_bf16_.data()), static_cast<std::streamsize>(hdr.succ_bytes));
    if (!ifs) { err = "muse_dflash2.amuse truncated metadata"; return false; }

    std::vector<uint64_t> slab_vas;
    if (!read_amuse_slabs_into_gpu(ifs, slab_sizes, slab_vas, err, &metas[2], &metas)) return false;

    size_t k = 0;
    bind_amuse_mat(metas[k++], slab_vas, df_fc_);
    const bool has_mxfp4_kernels =
        (k_.mxfp4_gemv_m1 != nullptr && k_.mxfp4_wmma16 != nullptr && k_.mxfp4_wmma64 != nullptr);
    if (df_fc_.kind == DevMatKind::Mxfp4Soa && !has_mxfp4_kernels) {
      err = "muse_dflash2.amuse uses MXFP4 weights, which this backend does not support; load from safetensors instead";
      return false;
    }
    df_hidden_norm_ = slab_vas[metas[k].slab_idx] + metas[k].slab_off; ++k;
    df_final_norm_ = slab_vas[metas[k].slab_idx] + metas[k].slab_off; ++k;
    df_layers_.resize(static_cast<size_t>(dcfg.n_layers));
    for (int32_t i = 0; i < dcfg.n_layers; ++i) {
      auto& dl = df_layers_[static_cast<size_t>(i)];
      const uint32_t fl = lflags[static_cast<size_t>(i)];
      dl.input_ln = slab_vas[metas[k].slab_idx] + metas[k].slab_off; ++k;
      dl.post_attn_ln = slab_vas[metas[k].slab_idx] + metas[k].slab_off; ++k;
      dl.q_norm = slab_vas[metas[k].slab_idx] + metas[k].slab_off; ++k;
      dl.k_norm = slab_vas[metas[k].slab_idx] + metas[k].slab_off; ++k;
      if (fl & 1u) { dl.attn_conv_base = slab_vas[metas[k].slab_idx] + metas[k].slab_off; ++k; }
      if (fl & 2u) { dl.mlp_conv_base = slab_vas[metas[k].slab_idx] + metas[k].slab_off; ++k; }
      if (fl & 4u) bind_amuse_mat(metas[k++], slab_vas, dl.attn_conv_proj);
      if (fl & 8u) bind_amuse_mat(metas[k++], slab_vas, dl.mlp_conv_proj);
      bind_amuse_mat(metas[k++], slab_vas, dl.q_proj);
      bind_amuse_mat(metas[k++], slab_vas, dl.k_proj);
      bind_amuse_mat(metas[k++], slab_vas, dl.v_proj);
      bind_amuse_mat(metas[k++], slab_vas, dl.o_proj);
      bind_amuse_mat(metas[k++], slab_vas, dl.mlp_gu);
      bind_amuse_mat(metas[k++], slab_vas, dl.mlp_down);
    }
    df_has_selector_ = (hdr.has_selector != 0);
    if (df_has_selector_) {
      bind_amuse_mat(metas[k++], slab_vas, df_sel_hproj_dev_);
      if (!upload_dflash2_selector_codebooks_gpu(err)) return false;
    }
    df_cfg_ = dcfg;
    df_tap_index_.assign(static_cast<size_t>(arch_.n_layers), -1);
    for (size_t i = 0; i < df_cfg_.target_layer_ids.size(); ++i) {
      const int32_t lid = df_cfg_.target_layer_ids[i];
      if (lid >= 0 && lid < arch_.n_layers) df_tap_index_[static_cast<size_t>(lid)] = static_cast<int32_t>(i);
    }
    if (!alloc_dflash2_scratch_aql(err)) return false;
    dflash2_loaded_ = true;
    reconcile_kv_pool_limit_after_dflash2();
    return true;
  }

  bool pack_items_into_slabs_aql(
      const std::vector<PackItem>& items,
      MuseSafetensorsArchive& archive,
      std::string& err) {
    constexpr size_t kSlabCap = 2ull << 30;
    constexpr size_t kAlign = 256u;
    size_t idx = 0;
    const unsigned n_threads = std::min<unsigned>(16u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));

    while (idx < items.size()) {
      size_t slab_sz = 0;
      size_t end = idx;
      while (end < items.size()) {
        const size_t nxt = align_up(slab_sz, kAlign) + items[end].bytes;
        if (end > idx && nxt > kSlabCap) break;
        slab_sz = nxt;
        ++end;
      }
      const size_t alloc_sz = std::max<size_t>(4096u, slab_sz);
      GpuBuf slab{};
      if (!gpu_alloc_device(alloc_sz, 2ull << 20, slab, err)) {
        return false;
      }
      std::vector<size_t> offs(end - idx);
      size_t off = 0;
      for (size_t i = idx; i < end; ++i) {
        off = align_up(off, kAlign);
        offs[i - idx] = off;
        *items[i].dst_va = slab.va + off;
        if (items[i].dst_sc_va) *items[i].dst_sc_va = slab.va + off + items[i].sc_off;
        off += items[i].bytes;
      }

#if (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA) || \
    (defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE)
      const bool stage_up = true;
#else
      const bool stage_up = (slab.cpu_ptr == nullptr);
#endif
      std::vector<uint8_t> host_slab(stage_up ? alloc_sz : 0u, 0u);
      uint8_t* slab_cpu_base = stage_up ? host_slab.data() : slab.cpu_bytes();

      for (size_t li = 0; li < end - idx; ++li) {
        pack_item_to_buffer(items[idx + li], slab_cpu_base + offs[li], n_threads);
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
        if (items[idx + li].kind == PackKind::MatrixHad128S4H75) {
          if (!repack_had128s4_inter_inplace_host(
                  slab_cpu_base + offs[li],
                  items[idx + li].sc_off,
                  static_cast<int32_t>(items[idx + li].total_rows),
                  static_cast<int32_t>(items[idx + li].cols),
                  static_cast<int32_t>(items[idx + li].sc_stride),
                  n_threads, err)) {
            gpu_free(slab);
            return false;
          }
        }
#endif
        if (items[idx + li].dst_va == &dev_lm_head_.va &&
            items[idx + li].kind == PackKind::MatrixQ8) {
          if (!init_lm_head_shortlist_from_q8_host(
                  slab_cpu_base + offs[li],
                  items[idx + li].sc_off,
                  static_cast<int32_t>(items[idx + li].total_rows),
                  static_cast<int32_t>(items[idx + li].cols),
                  static_cast<int32_t>(items[idx + li].sc_stride),
                  err)) {
            gpu_free(slab);
            return false;
          }
        }
      }
      if (stage_up) {
        if (!gpu_h2d(slab, 0, host_slab.data(), alloc_sz, err)) {
          gpu_free(slab);
          return false;
        }
      } else {
        std::atomic_thread_fence(std::memory_order_release);
      }
      weight_slabs_.push_back(slab);
      archive.advise_dontneed_all();
      idx = end;
    }
    return true;
  }

  bool upload_weights_aql(const MuseModelWeights& w, MuseSafetensorsArchive& archive, std::string& err) {
    std::vector<PackItem> items;
    items.reserve(static_cast<size_t>(arch_.n_layers) * 8u + 8u);
    const DevMatKind block_kind =
        (opts_.weight_mode == MuseWeightMode::Mxfp4)    ? DevMatKind::Mxfp4Soa
      : (opts_.weight_mode == MuseWeightMode::Had128S4) ? DevMatKind::Had128S4H75
                                                        : DevMatKind::Bf16;
    const DevMatKind head_kind =
        (opts_.weight_mode == MuseWeightMode::Mxfp4 || opts_.weight_mode == MuseWeightMode::Had128S4)
            ? DevMatKind::Q8Soa
            : DevMatKind::Bf16;
    if (block_kind == DevMatKind::Had128S4H75) {
      const int32_t qdim = arch_.n_heads * arch_.head_dim;
      if ((arch_.dim % 128) != 0 || (qdim % 128) != 0 || (arch_.intermediate_size % 128) != 0) {
        err = "MuseGlimmerEngine: Had128S4 requires dim, n_heads*head_dim, and intermediate_size % 128 == 0";
        return false;
      }
    }

    append_matrix_item(items, {w.embed_tokens}, head_kind, dev_embed_);
    append_vec_f32_item(items, w.final_norm, &dev_final_norm_);
    append_matrix_item(items, {w.lm_head}, head_kind, dev_lm_head_);

    std::vector<uint8_t> keep_bf16_o_mask;
    if (!parse_muse_layer_spec(opts_.keep_bf16_o_proj, arch_.n_layers, keep_bf16_o_mask, err)) {
      return false;
    }
    dev_layers_.resize(static_cast<size_t>(arch_.n_layers));
    for (int32_t i = 0; i < arch_.n_layers; ++i) {
      const auto& sl = w.layers[static_cast<size_t>(i)];
      auto& dl = dev_layers_[static_cast<size_t>(i)];
      const DevMatKind o_kind =
          ((opts_.weight_mode == MuseWeightMode::Mxfp4 || opts_.weight_mode == MuseWeightMode::Had128S4) &&
           keep_bf16_o_mask[static_cast<size_t>(i)])
              ? DevMatKind::Bf16
              : block_kind;
      append_vec_f32_item(items, sl.input_layernorm, &dl.input_ln);
      append_vec_f32_item(items, sl.post_attention_layernorm, &dl.post_attn_ln);
      append_vec_f32_item(items, sl.pre_feedforward_layernorm, &dl.pre_ffn_ln);
      append_vec_f32_item(items, sl.post_feedforward_layernorm, &dl.post_ffn_ln);
      append_matrix_item(items, {sl.q_proj, sl.gate_proj, sl.k_proj, sl.v_proj}, block_kind, dl.qkvg);
      append_matrix_item(items, {sl.o_proj}, o_kind, dl.o_proj);
      append_matrix_item(items, {sl.mlp_gate_proj, sl.mlp_up_proj}, block_kind, dl.mlp_gu);
      append_matrix_item(items, {sl.mlp_down_proj}, block_kind, dl.mlp_down);
    }
    return pack_items_into_slabs_aql(items, archive, err);
  }

  bool upload_dflash2_weights_aql(const MuseDFlash2Weights& dw, MuseSafetensorsArchive& archive, std::string& err) {
    std::vector<PackItem> items;
    items.reserve(static_cast<size_t>(df_cfg_.n_layers) * 14u + 6u);
    const bool has_mxfp4_kernels =
        (k_.mxfp4_gemv_m1 != nullptr && k_.mxfp4_wmma16 != nullptr && k_.mxfp4_wmma64 != nullptr);
    const DevMatKind block_kind =
        (opts_.weight_mode == MuseWeightMode::Bf16) ? DevMatKind::Bf16
        : has_mxfp4_kernels                         ? DevMatKind::Mxfp4Soa
                                                    : DevMatKind::Q8Soa;

    append_matrix_item(items, {dw.fc}, block_kind, df_fc_);
    append_vec_f32_item(items, dw.hidden_norm, &df_hidden_norm_);
    append_vec_f32_item(items, dw.norm, &df_final_norm_);

    df_layers_.resize(static_cast<size_t>(df_cfg_.n_layers));
    for (int32_t i = 0; i < df_cfg_.n_layers; ++i) {
      const auto& sl = dw.layers[static_cast<size_t>(i)];
      auto& dl = df_layers_[static_cast<size_t>(i)];
      append_vec_f32_item(items, sl.input_layernorm, &dl.input_ln);
      append_vec_f32_item(items, sl.post_attention_layernorm, &dl.post_attn_ln);
      append_vec_f32_item(items, sl.q_norm, &dl.q_norm);
      append_vec_f32_item(items, sl.k_norm, &dl.k_norm);
      if (sl.attn_conv_base.valid()) append_vec_f32_item(items, sl.attn_conv_base, &dl.attn_conv_base);
      if (sl.mlp_conv_base.valid()) append_vec_f32_item(items, sl.mlp_conv_base, &dl.mlp_conv_base);
      if (sl.attn_conv_proj.valid()) append_matrix_item(items, {sl.attn_conv_proj}, block_kind, dl.attn_conv_proj);
      if (sl.mlp_conv_proj.valid()) append_matrix_item(items, {sl.mlp_conv_proj}, block_kind, dl.mlp_conv_proj);
      append_matrix_item(items, {sl.q_proj}, block_kind, dl.q_proj);
      append_matrix_item(items, {sl.k_proj}, block_kind, dl.k_proj);
      append_matrix_item(items, {sl.v_proj}, block_kind, dl.v_proj);
      append_matrix_item(items, {sl.o_proj}, block_kind, dl.o_proj);
      append_matrix_item(items, {sl.mlp_gate_proj, sl.mlp_up_proj}, block_kind, dl.mlp_gu);
      append_matrix_item(items, {sl.mlp_down_proj}, block_kind, dl.mlp_down);
    }

    // Upload CandidateSelector hidden_projection to GPU (3.4 MiB BF16 -> 0.05 ms GPU projection!)
    // and keep pred/succ codebooks in host RAM (61K ops = 0.03 ms CPU transition scoring!).
    df_has_selector_ = false;
    if (dw.selector_hidden_proj.valid() && dw.selector_pred_cb.valid() && dw.selector_succ_cb.valid()) {
      append_matrix_item(items, {dw.selector_hidden_proj}, DevMatKind::Bf16, df_sel_hproj_dev_);
      const size_t R = static_cast<size_t>(df_cfg_.selector_rank);
      const size_t V = static_cast<size_t>(df_cfg_.vocab_size);
      df_sel_pred_bf16_.resize(V * R);
      df_sel_succ_bf16_.resize(V * R);
      if (dw.selector_pred_cb.dtype == MuseTensorDtype::BF16) {
        std::memcpy(df_sel_pred_bf16_.data(), dw.selector_pred_cb.data, V * R * 2u);
      } else {
        std::vector<float> tmp(R);
        for (size_t v = 0; v < V; ++v) {
          read_tensor_row_f32(dw.selector_pred_cb, v, tmp.data(), R);
          for (size_t r = 0; r < R; ++r) df_sel_pred_bf16_[v * R + r] = f32_to_bf16_host(tmp[r]);
        }
      }
      if (dw.selector_succ_cb.dtype == MuseTensorDtype::BF16) {
        std::memcpy(df_sel_succ_bf16_.data(), dw.selector_succ_cb.data, V * R * 2u);
      } else {
        std::vector<float> tmp(R);
        for (size_t v = 0; v < V; ++v) {
          read_tensor_row_f32(dw.selector_succ_cb, v, tmp.data(), R);
          for (size_t r = 0; r < R; ++r) df_sel_succ_bf16_[v * R + r] = f32_to_bf16_host(tmp[r]);
        }
      }
      df_has_selector_ = true;
    }

    // Build target_layer_id -> tap_index [0..4] map
    df_tap_index_.assign(static_cast<size_t>(arch_.n_layers), -1);
    for (size_t i = 0; i < df_cfg_.target_layer_ids.size(); ++i) {
      const int32_t lid = df_cfg_.target_layer_ids[i];
      if (lid >= 0 && lid < arch_.n_layers) df_tap_index_[static_cast<size_t>(lid)] = static_cast<int32_t>(i);
    }
    if (!pack_items_into_slabs_aql(items, archive, err)) return false;
    if (df_has_selector_ && !upload_dflash2_selector_codebooks_gpu(err)) return false;
    return true;
  }

  bool upload_dflash2_selector_codebooks_gpu(std::string& err) {
    gpu_free(df_sel_pred_dev_);
    gpu_free(df_sel_succ_dev_);
    const size_t pb = df_sel_pred_bf16_.size() * sizeof(uint16_t);
    const size_t sb = df_sel_succ_bf16_.size() * sizeof(uint16_t);
    if (pb == 0 || sb == 0) return true;
    if (!gpu_alloc_device(align_up(pb, 4096u), 2ull << 20, df_sel_pred_dev_, err)) return false;
    if (!gpu_alloc_device(align_up(sb, 4096u), 2ull << 20, df_sel_succ_dev_, err)) {
      gpu_free(df_sel_pred_dev_);
      return false;
    }
    if (!gpu_h2d(df_sel_pred_dev_, 0, df_sel_pred_bf16_.data(), pb, err) ||
        !gpu_h2d(df_sel_succ_dev_, 0, df_sel_succ_bf16_.data(), sb, err)) {
      gpu_free(df_sel_pred_dev_);
      gpu_free(df_sel_succ_dev_);
      return false;
    }
    return true;
  }

  bool alloc_dflash2_scratch_aql(std::string& err) {
    const size_t max_m = static_cast<size_t>(std::max<int32_t>({opts_.max_batch, df_cfg_.block_size, 128}));
    const size_t n_taps = std::max<size_t>(1u, df_cfg_.target_layer_ids.size());
    const size_t D = static_cast<size_t>(df_cfg_.dim);
    const size_t H = static_cast<size_t>(df_cfg_.intermediate_size);
    // Size draft scratch for batched C=1..8 streams x block_size(16) = 128 rows.
    const size_t B = static_cast<size_t>(std::max<int32_t>(df_cfg_.block_size, 8 * std::max<int32_t>(1, df_cfg_.block_size)));
    const size_t qdim = static_cast<size_t>(df_cfg_.n_heads) * df_cfg_.head_dim;
    const size_t kvdim = static_cast<size_t>(df_cfg_.n_kv_heads) * df_cfg_.head_dim;
    const size_t dyn_dim = 4u * (D / static_cast<size_t>(std::max(1, df_cfg_.conv_group_size)));

    const int32_t df_min_cap = df_cfg_.sliding_window + std::max<int32_t>(opts_.max_batch, df_cfg_.block_size);
    const int32_t df_target = (opts_.swa_ring_cap > 0) ? opts_.swa_ring_cap : 4096;
    df_swa_ring_cap_ = (df_cfg_.sliding_window >= 256) ? std::max<int32_t>(df_min_cap, df_target) : df_min_cap;
    df_kv_layer_bytes_ = static_cast<size_t>(df_swa_ring_cap_) * kvdim * sizeof(uint16_t);

    // Tap capture buffer: [max_m, n_taps * D] F32 + [max_m, n_taps * D] FP16 + [max_m, n_taps * D] BF16
    size_t tap_off = 0;
    auto carve_tap = [&](size_t bytes, size_t& out_o) {
      tap_off = align_up(tap_off, 256u);
      out_o = tap_off;
      tap_off += bytes;
    };
    carve_tap(max_m * n_taps * D * sizeof(float), df_sc_.tap_f32_off);
    carve_tap(max_m * n_taps * D * sizeof(uint16_t), df_sc_.tap_f16_off);
    carve_tap(max_m * n_taps * D * sizeof(uint16_t), df_sc_.tap_bf16_off);
    if (!gpu_alloc_device(align_up(tap_off, 4096u), 2ull << 20, df_tap_buf_, err)) return false;

    // Compacted accepted-path tap buffer (up to 64 total rows for batched C=1..8 M<=64 verify!)
    size_t ctap_off = 0;
    auto carve_ctap = [&](size_t bytes, size_t& out_o) {
      ctap_off = align_up(ctap_off, 256u);
      out_o = ctap_off;
      ctap_off += bytes;
    };
    carve_ctap(static_cast<size_t>(kMaxTreeGraphTokens) * n_taps * D * sizeof(float), df_sc_.ctap_f32_off);
    carve_ctap(static_cast<size_t>(kMaxTreeGraphTokens) * n_taps * D * sizeof(uint16_t), df_sc_.ctap_f16_off);
    if (!gpu_alloc_device(align_up(ctap_off, 4096u), 2ull << 20, df_tap_compact_buf_, err)) return false;
    const size_t lptr_bytes = align_up(static_cast<size_t>(std::max(1, df_cfg_.n_layers)) * 8u * sizeof(uint64_t), 4096u);
    if (!gpu_alloc_host(lptr_bytes, 4096u, df_layer_kptrs_buf_, err) ||
        !gpu_alloc_host(lptr_bytes, 4096u, df_layer_vptrs_buf_, err)) {
      return false;
    }

    // Draft & context-commit scratch buffer
    size_t off = 0;
    auto carve = [&](size_t bytes, size_t& out_o) {
      off = align_up(off, 256u);
      out_o = off;
      off += bytes;
    };
    carve(B * sizeof(int32_t), df_sc_.tok_off);
    carve(max_m * D * sizeof(float), df_sc_.ctx_proj_off);
    carve(max_m * D * sizeof(float), df_sc_.ctx_norm_f32_off);
    carve(max_m * D * sizeof(uint16_t), df_sc_.ctx_norm_f16_off);
    carve(max_m * D * sizeof(uint16_t), df_sc_.ctx_norm_bf16_off);
    carve(max_m * kvdim * sizeof(float), df_sc_.ctx_k_tmp_off);
    carve(max_m * kvdim * sizeof(float), df_sc_.ctx_v_tmp_off);
    carve(B * D * sizeof(float), df_sc_.h_off);
    carve(B * D * sizeof(float), df_sc_.norm_f32_off);
    carve(B * std::max({D, H, qdim}) * sizeof(uint16_t), df_sc_.act_f16_off);
    carve(B * std::max({D, H, qdim}) * sizeof(uint16_t), df_sc_.act_bf16_off);
    const size_t q8_max_elems = std::max(B * std::max({D, H, qdim}), max_m * D);
    carve(q8_max_elems * sizeof(int8_t), df_sc_.x_qs_off);
    carve((q8_max_elems / 32u) * sizeof(float), df_sc_.x_qd_off);
    carve(B * D * sizeof(float), df_sc_.conv_f32_off);
    carve(B * dyn_dim * sizeof(float), df_sc_.dyn_off);
    carve(B * qdim * sizeof(float), df_sc_.q_off);
    carve(B * kvdim * sizeof(float), df_sc_.k_off);
    carve(B * kvdim * sizeof(float), df_sc_.v_off);
    carve(B * kvdim * sizeof(uint16_t), df_sc_.blk_k_f16_off);
    carve(B * kvdim * sizeof(uint16_t), df_sc_.blk_v_f16_off);
    carve(B * qdim * sizeof(float), df_sc_.attn_out_off);
    carve(B * D * sizeof(float), df_sc_.delta_off);
    carve(B * 2u * H * sizeof(float), df_sc_.mlp_gu_off);
    carve(B * H * sizeof(float), df_sc_.mlp_h_off);
    carve(B * static_cast<size_t>(std::max(1, df_cfg_.selector_top_k)) * sizeof(float), df_sc_.topk_vals_off);
    carve(B * static_cast<size_t>(std::max(1, df_cfg_.selector_top_k)) * sizeof(int32_t), df_sc_.topk_ids_off);
    carve(B * static_cast<size_t>(std::max(1, df_cfg_.selector_rank)) * sizeof(float), df_sc_.hproj_out_off);
    return gpu_alloc(align_up(off, 4096u), 2ull << 20, df_scratch_buf_, err);
  }

  struct FullKvPoolGeom {
    int32_t n_layers = 0;
    size_t row_bytes = 0;
    size_t layer_bytes = 0;
    size_t page_tokens = 16;
    size_t page_bytes = 0;
    size_t page_layer_bytes = 0;
    size_t pages = 0;
    size_t band_pages = 256;
  };

  struct FullKvPoolState {
    GpuBuf k_buf{};
    GpuBuf v_buf{};
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    catalyst::KvBands kv_bands{};
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    catalyst_cuda::CudaElasticKvBand kv_vmm{};
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    size_t reserved_bytes = 0;
    size_t resident_bytes = 0;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    GpuBuf k_ptrs_buf{};
    GpuBuf v_ptrs_buf{};
    std::vector<GpuBuf> k_pages{};
    std::vector<GpuBuf> v_pages{};
    size_t reserved_bytes = 0;
    size_t resident_bytes = 0;
#endif
    size_t backed_pages = 0;
  };

  struct MuseSlotState {
    int32_t pos = 0;
    int32_t max_written_pos = 0;
    int32_t swa_from = 0;  // where its sliding rows begin; above 0 after a clone, which copies one window
    uint64_t kv_generation = 1;
    bool in_use = false;
    bool touched = false;
    std::chrono::steady_clock::time_point last_used{};
    uint64_t last_used_seq = 0;
    std::vector<int32_t> cached_tokens;

    // SWA layers: lazily allocated when slot becomes active (0 MiB idle!)
    GpuBuf swa_k_buf{};
    GpuBuf swa_v_buf{};
    // Full-Attention NoPE layers: base pool (TQ4 or FP16) + optional BlendQ promoted FP16 pool
    FullKvPoolState full_lo{};
    FullKvPoolState full_hi{};
    // Optional 64-tok NoPE page-centroid index for O(L) sparse full-attn prefill (~1.8 MiB @ 32k)
    GpuBuf full_k_centroids_buf{};

    // DFlash-2 5-layer SWA context KV cache (lazily allocated, 0 MiB idle!)
    GpuBuf df_ctx_k_buf{};
    GpuBuf df_ctx_v_buf{};
    int32_t df_ctx_pos = 0;
    int32_t df_from = 0;  // where its unbroken history begins; above 0 after a gap

    // House Tail Hidden-Fusion SoloSpec last-token tap [K * D] F32 (allocated only when tail_fusion loaded)
    GpuBuf ss_last_tap{};
    int32_t last_lv_tap_row_off = -1;
    // Cross-tick on-policy soft prediction carry for GPU tree SoloSpec (0 VRAM, matches glimmer-solospec-sit).
    solospec::SoloSpecCarryState ss_tree_carry{};
    int32_t ss_tree_carry_pos = -1;
    int32_t ss_tree_carry_acc = 0;
  };

  struct PrefixSnapshot {
    std::vector<int32_t> tokens;
    uint64_t head_hash = 0;
    uint64_t last_used_seq = 0;
    size_t bytes = 0;
    int32_t full_tokens = 0;
    int32_t swa_start = 0;
    int32_t swa_count = 0;
    int32_t df_start = 0;
    int32_t df_count = 0;
    bool has_df = false;
    GpuBuf full_k{};
    GpuBuf full_v{};
    GpuBuf full_hi_k{};
    GpuBuf full_hi_v{};
    GpuBuf swa_k{};
    GpuBuf swa_v{};
    GpuBuf df_k{};
    GpuBuf df_v{};
  };

  std::vector<PrefixSnapshot> prefix_pool_;
  size_t prefix_pool_bytes_ = 0;
  [[maybe_unused]] uint64_t prefix_pool_seq_ = 0;
  double last_prefix_clone_ms_ = 0.0;

  static uint64_t hash_prefix_head(std::span<const int32_t> toks) noexcept {
    uint64_t h = 14695981039346656037ull;
    const size_t n = std::min<size_t>(toks.size(), 64u);
    for (size_t i = 0; i < n; ++i) {
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(toks[i]));
      h *= 1099511628211ull;
    }
    return h;
  }

  void free_prefix_snapshot(PrefixSnapshot& ps) noexcept {
    gpu_free(ps.full_k);
    gpu_free(ps.full_v);
    gpu_free(ps.full_hi_k);
    gpu_free(ps.full_hi_v);
    gpu_free(ps.swa_k);
    gpu_free(ps.swa_v);
    gpu_free(ps.df_k);
    gpu_free(ps.df_v);
    prefix_pool_bytes_ = (prefix_pool_bytes_ >= ps.bytes) ? (prefix_pool_bytes_ - ps.bytes) : 0u;
    ps.bytes = 0u;
  }

  void clear_prefix_pool() noexcept {
    for (auto& ps : prefix_pool_) free_prefix_snapshot(ps);
    prefix_pool_.clear();
    prefix_pool_bytes_ = 0u;
  }

  bool evict_one_prefix_snapshot(int32_t* pinned = nullptr) noexcept {
    const size_t victim = muse_kv::snapshot_victim(prefix_pool_, pinned);
    if (victim >= prefix_pool_.size()) return false;
    free_prefix_snapshot(prefix_pool_[victim]);
    prefix_pool_.erase(prefix_pool_.begin() + static_cast<ptrdiff_t>(victim));
    if (pinned && static_cast<size_t>(*pinned) > victim) --(*pinned);
    return true;
  }

  [[nodiscard]] PageReuse find_best_external_prefix(
      int32_t dst_slot,
      std::span<const int32_t> tokens,
      bool may_draft,
      int32_t& out_donor_slot,
      int32_t& out_snap_idx) const noexcept {
    out_donor_slot = -1;
    out_snap_idx = -1;
    PageReuse best{};
    // 1. Check ALL other slots (both ACTIVE decoding slots and IDLE slots!).
    for (int32_t d = 0; d < static_cast<int32_t>(slots_.size()); ++d) {
      if (d == dst_slot) continue;
      const PageReuse r = page_reuse(d, tokens, may_draft);
      if (r.tokens > best.tokens) {
        best = r;
        out_donor_slot = d;
        out_snap_idx = -1;
      }
    }
    // 2. Check pinned GPU prefix snapshots (survive even after donor's SWA ring wraps or slot evicts!).
    const uint64_t hh = hash_prefix_head(tokens);
    const size_t tgt_w = static_cast<size_t>(arch_.sliding_window);
    const size_t df_w = (dflash2_loaded_ && df_cfg_.sliding_window > 0)
        ? static_cast<size_t>(df_cfg_.sliding_window) : 0u;
    for (size_t i = 0; i < prefix_pool_.size(); ++i) {
      const auto& ps = prefix_pool_[i];
      if (ps.tokens.empty() || ps.head_hash != hh) continue;
      if (dflash2_loaded_ && !ps.has_df) continue;
      const size_t lim = std::min(ps.tokens.size(), tokens.size());
      size_t common = 0;
      while (common < lim && ps.tokens[common] == tokens[common]) ++common;
      if (common == tokens.size() && common > 0) --common;
      if (static_cast<int32_t>(common) <= best.tokens) continue;
      const size_t swa_lo = (tgt_w > 0 && common > tgt_w) ? (common - tgt_w) : 0u;
      if (n_swa_layers_ > 0 && (swa_lo < static_cast<size_t>(ps.swa_start) ||
                                common > static_cast<size_t>(ps.swa_start + ps.swa_count))) {
        continue;
      }
      if (dflash2_loaded_ && df_w > 0) {
        const size_t df_lo = (common > df_w) ? (common - df_w) : 0u;
        if (df_lo < static_cast<size_t>(ps.df_start) ||
            common > static_cast<size_t>(ps.df_start + ps.df_count)) {
          continue;
        }
      }
      best = {static_cast<int32_t>(common), ps.has_df ? Drafter::Rides : Drafter::Starts};
      out_donor_slot = -1;
      out_snap_idx = static_cast<int32_t>(i);
    }
    return best;
  }

  bool clone_kv_prefix_to_slot(
      int32_t dst_slot,
      int32_t donor_slot,
      int32_t snap_idx,
      bool need_df,
      std::span<const int32_t> prefix_tokens,
      std::string& err) {
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
    const int32_t n_tok = static_cast<int32_t>(prefix_tokens.size());
    if (n_tok <= 0) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const bool from_snap = (snap_idx >= 0);
    const muse_kv::Hold hold{.donor = donor_slot, .snapshot = from_snap ? &snap_idx : nullptr};
    if (!ensure_slot_backed(dst_slot, n_tok, err, hold)) return false;

    auto& dst = slots_[static_cast<size_t>(dst_slot)];
    if (need_df && !ensure_dflash2_slot_backed(dst_slot, err, hold)) return false;

    const int32_t swa_w = (arch_.sliding_window > 0) ? arch_.sliding_window : 0;
    const int32_t swa_start = (swa_w > 0 && n_tok > swa_w) ? (n_tok - swa_w) : 0;
    const int32_t swa_count = n_tok - swa_start;
    const int32_t df_w = (dflash2_loaded_ && df_cfg_.sliding_window > 0) ? df_cfg_.sliding_window : 0;
    const int32_t df_start = (df_w > 0 && n_tok > df_w) ? (n_tok - df_w) : 0;
    const int32_t df_count = n_tok - df_start;
    const int32_t df_row_b = static_cast<int32_t>(df_cfg_.n_kv_heads) * df_cfg_.head_dim * static_cast<int32_t>(sizeof(uint16_t));

    GpuBurst burst(this, 8u);
    auto emit_2d = [&](uint64_t d_va, uint64_t s_va, uint64_t d_st, uint64_t s_st,
                       int32_t rb, int32_t nl, int32_t nr) -> bool {
      if (nl <= 0 || nr <= 0) return true;
      return burst.emit(k_.kv_clone_2d, static_cast<uint32_t>((nr + 15) / 16), static_cast<uint32_t>(nl), 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(d_va, err) && kp.push_ptr(s_va, err) &&
                                 kp.push<uint64_t>(d_st, err) && kp.push<uint64_t>(s_st, err) &&
                                 kp.push<int32_t>(rb, err) && kp.push<int32_t>(nl, err) &&
                                 kp.push<int32_t>(nr, err);
                        }, err);
    };
    auto emit_ring = [&](uint64_t d_va, uint64_t s_va, uint64_t d_st, uint64_t s_st,
                         int32_t rb, int32_t nl, int32_t p0, int32_t nr, int32_t d_cap, int32_t s_cap) -> bool {
      if (nl <= 0 || nr <= 0) return true;
      return burst.emit(k_.kv_clone_ring, static_cast<uint32_t>((nr + 15) / 16), static_cast<uint32_t>(nl), 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(d_va, err) && kp.push_ptr(s_va, err) &&
                                 kp.push<uint64_t>(d_st, err) && kp.push<uint64_t>(s_st, err) &&
                                 kp.push<int32_t>(rb, err) && kp.push<int32_t>(nl, err) &&
                                 kp.push<int32_t>(p0, err) && kp.push<int32_t>(nr, err) &&
                                 kp.push<int32_t>(d_cap, err) && kp.push<int32_t>(s_cap, err);
                        }, err);
    };

    if (from_snap) {
      auto& ps = prefix_pool_[static_cast<size_t>(snap_idx)];
      ps.last_used_seq = ++prefix_pool_seq_;
      const uint64_t ps_full_st = static_cast<uint64_t>(ps.full_tokens) * full_lo_geom_.row_bytes;
      const uint64_t ps_full_hi_st = static_cast<uint64_t>(ps.full_tokens) * full_hi_geom_.row_bytes;
      const uint64_t ps_swa_st = static_cast<uint64_t>(ps.swa_count) * swa_kv_row_bytes_;
      const uint64_t ps_swa_off = static_cast<uint64_t>(swa_start - ps.swa_start) * swa_kv_row_bytes_;
      if (!emit_2d(dst.full_lo.k_buf.va, ps.full_k.va, full_lo_geom_.layer_bytes, ps_full_st,
                   static_cast<int32_t>(full_lo_geom_.row_bytes), full_lo_geom_.n_layers, n_tok) ||
          !emit_2d(dst.full_lo.v_buf.va, ps.full_v.va, full_lo_geom_.layer_bytes, ps_full_st,
                   static_cast<int32_t>(full_lo_geom_.row_bytes), full_lo_geom_.n_layers, n_tok) ||
          !emit_2d(dst.full_hi.k_buf.va, ps.full_hi_k.va, full_hi_geom_.layer_bytes, ps_full_hi_st,
                   static_cast<int32_t>(full_hi_geom_.row_bytes), full_hi_geom_.n_layers, n_tok) ||
          !emit_2d(dst.full_hi.v_buf.va, ps.full_hi_v.va, full_hi_geom_.layer_bytes, ps_full_hi_st,
                   static_cast<int32_t>(full_hi_geom_.row_bytes), full_hi_geom_.n_layers, n_tok) ||
          !emit_ring(dst.swa_k_buf.va, ps.swa_k.va + ps_swa_off, swa_kv_layer_bytes_, ps_swa_st,
                     static_cast<int32_t>(swa_kv_row_bytes_), n_swa_layers_, swa_start, swa_count, swa_ring_cap_, 0) ||
          !emit_ring(dst.swa_v_buf.va, ps.swa_v.va + ps_swa_off, swa_kv_layer_bytes_, ps_swa_st,
                     static_cast<int32_t>(swa_kv_row_bytes_), n_swa_layers_, swa_start, swa_count, swa_ring_cap_, 0)) {
        return false;
      }
      if (need_df && df_count > 0) {
        const uint64_t ps_df_st = static_cast<uint64_t>(ps.df_count) * static_cast<uint64_t>(df_row_b);
        const uint64_t ps_df_off = static_cast<uint64_t>(df_start - ps.df_start) * static_cast<uint64_t>(df_row_b);
        if (!emit_ring(dst.df_ctx_k_buf.va, ps.df_k.va + ps_df_off, df_kv_layer_bytes_, ps_df_st,
                       df_row_b, df_cfg_.n_layers, df_start, df_count, df_swa_ring_cap_, 0) ||
            !emit_ring(dst.df_ctx_v_buf.va, ps.df_v.va + ps_df_off, df_kv_layer_bytes_, ps_df_st,
                       df_row_b, df_cfg_.n_layers, df_start, df_count, df_swa_ring_cap_, 0)) {
          return false;
        }
      }
    } else {
      const auto& src = slots_[static_cast<size_t>(donor_slot)];
      if (!emit_2d(dst.full_lo.k_buf.va, src.full_lo.k_buf.va, full_lo_geom_.layer_bytes, full_lo_geom_.layer_bytes,
                   static_cast<int32_t>(full_lo_geom_.row_bytes), full_lo_geom_.n_layers, n_tok) ||
          !emit_2d(dst.full_lo.v_buf.va, src.full_lo.v_buf.va, full_lo_geom_.layer_bytes, full_lo_geom_.layer_bytes,
                   static_cast<int32_t>(full_lo_geom_.row_bytes), full_lo_geom_.n_layers, n_tok) ||
          !emit_2d(dst.full_hi.k_buf.va, src.full_hi.k_buf.va, full_hi_geom_.layer_bytes, full_hi_geom_.layer_bytes,
                   static_cast<int32_t>(full_hi_geom_.row_bytes), full_hi_geom_.n_layers, n_tok) ||
          !emit_2d(dst.full_hi.v_buf.va, src.full_hi.v_buf.va, full_hi_geom_.layer_bytes, full_hi_geom_.layer_bytes,
                   static_cast<int32_t>(full_hi_geom_.row_bytes), full_hi_geom_.n_layers, n_tok) ||
          !emit_ring(dst.swa_k_buf.va, src.swa_k_buf.va, swa_kv_layer_bytes_, swa_kv_layer_bytes_,
                     static_cast<int32_t>(swa_kv_row_bytes_), n_swa_layers_, swa_start, swa_count, swa_ring_cap_, swa_ring_cap_) ||
          !emit_ring(dst.swa_v_buf.va, src.swa_v_buf.va, swa_kv_layer_bytes_, swa_kv_layer_bytes_,
                     static_cast<int32_t>(swa_kv_row_bytes_), n_swa_layers_, swa_start, swa_count, swa_ring_cap_, swa_ring_cap_)) {
        return false;
      }
      if (need_df && df_count > 0) {
        if (!emit_ring(dst.df_ctx_k_buf.va, src.df_ctx_k_buf.va, df_kv_layer_bytes_, df_kv_layer_bytes_,
                       df_row_b, df_cfg_.n_layers, df_start, df_count, df_swa_ring_cap_, df_swa_ring_cap_) ||
            !emit_ring(dst.df_ctx_v_buf.va, src.df_ctx_v_buf.va, df_kv_layer_bytes_, df_kv_layer_bytes_,
                       df_row_b, df_cfg_.n_layers, df_start, df_count, df_swa_ring_cap_, df_swa_ring_cap_)) {
          return false;
        }
      }
    }
    if (!burst.flush(err)) return false;

    if (opts_.prefill_sparse_pages > 0 && use_tq4_kv() && full_lo_geom_.n_layers > 0 &&
        dst.full_k_centroids_buf.va != 0ull && k_.build_kv_page_centroids_tq4 != nullptr) {
      const int32_t n_pages = n_tok >> 6;
      if (n_pages > 0) {
        const size_t max_pages = (static_cast<size_t>(opts_.max_ctx) + 63u) / 64u;
        const size_t cent_layer_b = max_pages * static_cast<size_t>(arch_.n_kv_heads) * 144u;
        GpuBurst cburst(this, static_cast<size_t>(full_lo_geom_.n_layers) + 2u);
        for (int32_t fi = 0; fi < full_lo_geom_.n_layers; ++fi) {
          const uint64_t kc_va = dst.full_lo.k_buf.va + static_cast<size_t>(fi) * full_lo_geom_.layer_bytes;
          const uint64_t cent_va = dst.full_k_centroids_buf.va + static_cast<size_t>(fi) * cent_layer_b;
          if (!cburst.emit(k_.build_kv_page_centroids_tq4,
                           static_cast<uint32_t>(n_pages),
                           static_cast<uint32_t>(arch_.n_kv_heads), 1, 128, 1, 1,
                           [&](GpuArgPacker& kp) {
                             return kp.push_ptr(kc_va, err) && kp.push_ptr(cent_va, err) &&
                                    kp.push<int32_t>(0, err) && kp.push<int32_t>(n_pages, err) &&
                                    kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                    kp.push<int32_t>(static_cast<int32_t>(full_lo_geom_.row_bytes), err);
                           }, err)) {
            return false;
          }
        }
        if (!cburst.flush(err)) return false;
      }
    }

    dst.pos = n_tok;
    dst.max_written_pos = n_tok;
    dst.swa_from = swa_start;
    dst.df_ctx_pos = need_df ? n_tok : 0;
    dst.df_from = need_df ? std::max(df_start, from_snap ? 0 : slots_[static_cast<size_t>(donor_slot)].df_from) : 0;
    dst.cached_tokens.assign(prefix_tokens.begin(), prefix_tokens.end());
    ++dst.kv_generation;
    touch_slot_state(dst);
    last_prefix_clone_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
#else
    (void)dst_slot; (void)donor_slot; (void)snap_idx; (void)need_df; (void)prefix_tokens; (void)err;
    return false;
#endif
  }

  void maybe_save_prefix_snapshot(int32_t src_slot) {
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
    if (src_slot < 0 || src_slot >= static_cast<int32_t>(slots_.size())) return;
    const auto& src = slots_[static_cast<size_t>(src_slot)];
    const int32_t n_tok = static_cast<int32_t>(src.cached_tokens.size());
    if (opts_.prefix_snapshots <= 0 || n_tok < 256 || src.pos != n_tok) return;
    const uint64_t hh = hash_prefix_head(src.cached_tokens);
    for (auto& ps : prefix_pool_) {
      if (ps.head_hash == hh && ps.tokens == src.cached_tokens) {
        ps.last_used_seq = ++prefix_pool_seq_;
        return;
      }
    }
    // Budget: at most prefix_snapshots of them, and min(2 GiB, kv_pool_limit / 4).
    const size_t cap_bytes = (kv_pool_limit_bytes_ > 0u)
        ? std::min<size_t>(2ull << 30, kv_pool_limit_bytes_ / 4u)
        : (512ull << 20);
    const int32_t swa_w = (arch_.sliding_window > 0) ? arch_.sliding_window : 0;
    const int32_t swa_start = (swa_w > 0 && n_tok > swa_w) ? (n_tok - swa_w) : 0;
    const int32_t swa_count = n_tok - swa_start;
    const bool has_df = slot_dflash2_synced(src_slot);
    if (dflash2_loaded_ && !has_df) return;  // no one could draft from it
    const int32_t df_w = (has_df && df_cfg_.sliding_window > 0) ? df_cfg_.sliding_window : 0;
    const int32_t df_start = (df_w > 0 && n_tok > df_w) ? (n_tok - df_w) : 0;
    const int32_t df_count = has_df ? (n_tok - df_start) : 0;
    const int32_t df_row_b = has_df ? (static_cast<int32_t>(df_cfg_.n_kv_heads) * df_cfg_.head_dim * static_cast<int32_t>(sizeof(uint16_t))) : 0;

    const size_t full_layer_b = static_cast<size_t>(n_tok) * full_lo_geom_.row_bytes;
    const size_t full_tot = static_cast<size_t>(full_lo_geom_.n_layers) * full_layer_b;
    const size_t full_hi_layer_b = static_cast<size_t>(n_tok) * full_hi_geom_.row_bytes;
    const size_t full_hi_tot = static_cast<size_t>(full_hi_geom_.n_layers) * full_hi_layer_b;
    const size_t swa_layer_b = static_cast<size_t>(swa_count) * swa_kv_row_bytes_;
    const size_t swa_tot = static_cast<size_t>(n_swa_layers_) * swa_layer_b;
    const size_t df_layer_b = static_cast<size_t>(df_count) * static_cast<size_t>(df_row_b);
    const size_t df_tot = has_df ? (static_cast<size_t>(df_cfg_.n_layers) * df_layer_b) : 0u;
    const size_t need_bytes = 2u * (full_tot + full_hi_tot + swa_tot + df_tot);
    if (need_bytes == 0u || need_bytes > cap_bytes) return;
    if (kv_pool_limit_bytes_ > 0u && kv_resident_bytes() + need_bytes > kv_pool_limit_bytes_) return;

    while ((prefix_pool_.size() >= static_cast<size_t>(opts_.prefix_snapshots) || prefix_pool_bytes_ + need_bytes > cap_bytes) &&
           evict_one_prefix_snapshot()) {}
    if (prefix_pool_bytes_ + need_bytes > cap_bytes) return;

    PrefixSnapshot ps{};
    std::string serr;
    bool ok = true;
    if (full_tot > 0u) {
      ok = gpu_alloc_device(align_up(full_tot, 4096u), 4096u, ps.full_k, serr) &&
           gpu_alloc_device(align_up(full_tot, 4096u), 4096u, ps.full_v, serr);
    }
    if (ok && full_hi_tot > 0u) {
      ok = gpu_alloc_device(align_up(full_hi_tot, 4096u), 4096u, ps.full_hi_k, serr) &&
           gpu_alloc_device(align_up(full_hi_tot, 4096u), 4096u, ps.full_hi_v, serr);
    }
    if (ok && swa_tot > 0u) {
      ok = gpu_alloc_device(align_up(swa_tot, 4096u), 4096u, ps.swa_k, serr) &&
           gpu_alloc_device(align_up(swa_tot, 4096u), 4096u, ps.swa_v, serr);
    }
    if (ok && df_tot > 0u) {
      ok = gpu_alloc_device(align_up(df_tot, 4096u), 4096u, ps.df_k, serr) &&
           gpu_alloc_device(align_up(df_tot, 4096u), 4096u, ps.df_v, serr);
    }
    if (!ok) {
      free_prefix_snapshot(ps);
      return;
    }

    GpuBurst burst(this, 10u);
    auto emit_2d = [&](uint64_t d_va, uint64_t s_va, uint64_t d_st, uint64_t s_st,
                       int32_t rb, int32_t nl, int32_t nr) -> bool {
      if (nl <= 0 || nr <= 0) return true;
      return burst.emit(k_.kv_clone_2d, static_cast<uint32_t>((nr + 15) / 16), static_cast<uint32_t>(nl), 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(d_va, serr) && kp.push_ptr(s_va, serr) &&
                                 kp.push<uint64_t>(d_st, serr) && kp.push<uint64_t>(s_st, serr) &&
                                 kp.push<int32_t>(rb, serr) && kp.push<int32_t>(nl, serr) &&
                                 kp.push<int32_t>(nr, serr);
                        }, serr);
    };
    auto emit_ring = [&](uint64_t d_va, uint64_t s_va, uint64_t d_st, uint64_t s_st,
                         int32_t rb, int32_t nl, int32_t p0, int32_t nr, int32_t d_cap, int32_t s_cap) -> bool {
      if (nl <= 0 || nr <= 0) return true;
      return burst.emit(k_.kv_clone_ring, static_cast<uint32_t>((nr + 15) / 16), static_cast<uint32_t>(nl), 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(d_va, serr) && kp.push_ptr(s_va, serr) &&
                                 kp.push<uint64_t>(d_st, serr) && kp.push<uint64_t>(s_st, serr) &&
                                 kp.push<int32_t>(rb, serr) && kp.push<int32_t>(nl, serr) &&
                                 kp.push<int32_t>(p0, serr) && kp.push<int32_t>(nr, serr) &&
                                 kp.push<int32_t>(d_cap, serr) && kp.push<int32_t>(s_cap, serr);
                        }, serr);
    };
    ok = emit_2d(ps.full_k.va, src.full_lo.k_buf.va, full_layer_b, full_lo_geom_.layer_bytes,
                 static_cast<int32_t>(full_lo_geom_.row_bytes), full_lo_geom_.n_layers, n_tok) &&
         emit_2d(ps.full_v.va, src.full_lo.v_buf.va, full_layer_b, full_lo_geom_.layer_bytes,
                 static_cast<int32_t>(full_lo_geom_.row_bytes), full_lo_geom_.n_layers, n_tok) &&
         emit_2d(ps.full_hi_k.va, src.full_hi.k_buf.va, full_hi_layer_b, full_hi_geom_.layer_bytes,
                 static_cast<int32_t>(full_hi_geom_.row_bytes), full_hi_geom_.n_layers, n_tok) &&
         emit_2d(ps.full_hi_v.va, src.full_hi.v_buf.va, full_hi_layer_b, full_hi_geom_.layer_bytes,
                 static_cast<int32_t>(full_hi_geom_.row_bytes), full_hi_geom_.n_layers, n_tok) &&
         emit_ring(ps.swa_k.va, src.swa_k_buf.va, swa_layer_b, swa_kv_layer_bytes_,
                   static_cast<int32_t>(swa_kv_row_bytes_), n_swa_layers_, swa_start, swa_count, 0, swa_ring_cap_) &&
         emit_ring(ps.swa_v.va, src.swa_v_buf.va, swa_layer_b, swa_kv_layer_bytes_,
                   static_cast<int32_t>(swa_kv_row_bytes_), n_swa_layers_, swa_start, swa_count, 0, swa_ring_cap_);
    if (ok && has_df && df_count > 0) {
      ok = emit_ring(ps.df_k.va, src.df_ctx_k_buf.va, df_layer_b, df_kv_layer_bytes_,
                     df_row_b, df_cfg_.n_layers, df_start, df_count, 0, df_swa_ring_cap_) &&
           emit_ring(ps.df_v.va, src.df_ctx_v_buf.va, df_layer_b, df_kv_layer_bytes_,
                     df_row_b, df_cfg_.n_layers, df_start, df_count, 0, df_swa_ring_cap_);
    }
    if (!ok || !burst.flush(serr)) {
      free_prefix_snapshot(ps);
      return;
    }
    ps.tokens = src.cached_tokens;
    ps.head_hash = hh;
    ps.last_used_seq = ++prefix_pool_seq_;
    ps.full_tokens = n_tok;
    ps.swa_start = swa_start;
    ps.swa_count = swa_count;
    ps.df_start = df_start;
    ps.df_count = df_count;
    ps.has_df = has_df;
    ps.bytes = ps.full_k.size + ps.full_v.size + ps.full_hi_k.size + ps.full_hi_v.size +
               ps.swa_k.size + ps.swa_v.size + ps.df_k.size + ps.df_v.size;
    prefix_pool_bytes_ += ps.bytes;
    prefix_pool_.push_back(std::move(ps));
#else
    (void)src_slot;
#endif
  }

  static size_t pool_reserved_bytes(const FullKvPoolState& p) noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return p.kv_bands.reserved_bytes();
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    return p.kv_vmm.reserved_bytes();
#elif (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL) || \
      (defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE)
    return p.reserved_bytes;
#endif
  }

  static size_t pool_resident_bytes(const FullKvPoolState& p) noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return p.kv_bands.resident_bytes();
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    return p.kv_vmm.resident_bytes();
#elif (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL) || \
      (defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE)
    return p.resident_bytes;
#endif
  }

  static size_t slot_full_reserved_bytes(const MuseSlotState& s) noexcept {
    return pool_reserved_bytes(s.full_lo) + pool_reserved_bytes(s.full_hi);
  }

  static size_t slot_full_resident_bytes(const MuseSlotState& s) noexcept {
    return pool_resident_bytes(s.full_lo) + pool_resident_bytes(s.full_hi);
  }

  [[nodiscard]] size_t estimate_full_pool_bytes(const FullKvPoolGeom& g, int32_t clamped) const noexcept {
    if (g.n_layers <= 0) return 0u;
    if (!opts_.elastic_kv) return static_cast<size_t>(g.n_layers) * 2u * g.layer_bytes;
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    const size_t need_bytes = static_cast<size_t>(clamped) * g.row_bytes;
    const size_t need_pages = (g.page_bytes > 0u) ? ((need_bytes + g.page_bytes - 1u) / g.page_bytes) : 0u;
    return static_cast<size_t>(g.n_layers) * 2u * need_pages * g.page_bytes;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    const size_t need_pages = (g.page_tokens > 0u)
                                  ? ((static_cast<size_t>(clamped) + g.page_tokens - 1u) / g.page_tokens)
                                  : 0u;
    return static_cast<size_t>(g.n_layers) * 2u * need_pages * g.page_layer_bytes;
#else
    const size_t need_pages = (g.page_tokens > 0u)
                                  ? ((static_cast<size_t>(clamped) + g.page_tokens - 1u) / g.page_tokens)
                                  : 0u;
    const size_t bp = std::max<size_t>(1u, g.band_pages);
    const size_t need_bands = (need_pages + bp - 1u) / bp;
    const size_t backed_pages = std::min(g.pages, need_bands * bp);
    return static_cast<size_t>(g.n_layers) * 2u * backed_pages * g.page_bytes;
#endif
  }

  [[nodiscard]] std::pair<uint64_t, uint64_t> slot_layer_kv_vas(const MuseSlotState& s, int32_t l) const noexcept {
    if (arch_.is_sliding[static_cast<size_t>(l)]) {
      const size_t l_off = static_cast<size_t>(swa_map_[static_cast<size_t>(l)]) * swa_kv_layer_bytes_;
      return {s.swa_k_buf.va + l_off, s.swa_v_buf.va + l_off};
    }
    const bool hi = (full_is_hi_[static_cast<size_t>(l)] != 0u);
    const auto& pool = hi ? s.full_hi : s.full_lo;
    const auto& geom = hi ? full_hi_geom_ : full_lo_geom_;
    const size_t l_off = static_cast<size_t>(full_pool_idx_[static_cast<size_t>(l)]) * geom.layer_bytes;
    return {pool.k_buf.va + l_off, pool.v_buf.va + l_off};
  }

  [[nodiscard]] std::pair<uint64_t, uint64_t> slot_visit_kv_vas(const MuseSlotState& s, int32_t vi) const noexcept {
    if (visits_.empty()) return slot_layer_kv_vas(s, vi);
    const auto& v = visits_[static_cast<size_t>(vi)];
    if (v.is_swa) {
      const size_t l_off = static_cast<size_t>(v.swa_slot) * swa_kv_layer_bytes_;
      return {s.swa_k_buf.va + l_off, s.swa_v_buf.va + l_off};
    }
    const auto& pool = v.is_hi ? s.full_hi : s.full_lo;
    const auto& geom = v.is_hi ? full_hi_geom_ : full_lo_geom_;
    const size_t l_off = static_cast<size_t>(v.full_pool_slot) * geom.layer_bytes;
    return {pool.k_buf.va + l_off, pool.v_buf.va + l_off};
  }

  [[nodiscard]] size_t dflash2_kv_buffer_bytes() const noexcept {
    return dflash2_loaded_ ? static_cast<size_t>(df_cfg_.n_layers) * df_kv_layer_bytes_ : 0u;
  }
  [[nodiscard]] size_t per_slot_fixed_kv_bytes() const noexcept {
    return static_cast<size_t>(n_swa_layers_) * 2u * swa_kv_layer_bytes_ +
           2u * dflash2_kv_buffer_bytes();
  }
  [[nodiscard]] size_t query_avail_kv_memory_bytes() const noexcept {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    return cuda_ ? cuda_->query_free_vram_bytes() : 0u;
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    return ze_ ? ze_->query_free_vram_bytes() : 0u;
#elif defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (kfd_ != nullptr && kfd_->is_discrete_vram()) {
      return static_cast<size_t>(kfd_->read_vram_free_bytes());
    }
    return query_host_avail_ram_bytes();
#else
    return query_host_avail_ram_bytes();
#endif
  }
  void update_kv_pool_limit_bytes(bool include_resident_kv) noexcept {
#if (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA) || \
    (defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE)
    const bool is_discrete_gpu = true;
    const int32_t min_free_mib = opts_.min_free_ram_mib;
#elif defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    const bool is_discrete_gpu = (kfd_ != nullptr && kfd_->is_discrete_vram());
    const int32_t min_free_mib = is_discrete_gpu
        ? std::min<int32_t>(2048, opts_.min_free_ram_mib)
        : opts_.min_free_ram_mib;
#else
    const bool is_discrete_gpu = false;
    const int32_t min_free_mib = opts_.min_free_ram_mib;
#endif
    const size_t raw_avail = query_avail_kv_memory_bytes();
    const size_t avail = (include_resident_kv && raw_avail > 0u)
                             ? (raw_avail + kv_resident_bytes())
                             : raw_avail;
    kv_pool_limit_bytes_ = compute_kv_pool_limit_bytes(
        opts_.kv_pool_bytes, opts_.kv_pool_tokens, opts_.elastic_kv,
        min_free_mib, opts_.max_slots, opts_.max_ctx,
        full_kv_bytes_per_token(), per_slot_fixed_kv_bytes(),
        avail, is_discrete_gpu);
  }
  void reconcile_kv_pool_limit_after_dflash2() noexcept {
    update_kv_pool_limit_bytes(/*include_resident_kv=*/true);
  }
  // Under auto elastic-KV headroom, re-probe live free VRAM/RAM right before
  // eviction so transient boot-time VRAM consumers never lock in an artificially
  // small pool cap for the lifetime of the server.
  void refresh_auto_kv_pool_limit_if_needed(size_t extra_bytes) noexcept {
    if (!opts_.elastic_kv || opts_.kv_pool_bytes > 0u || opts_.kv_pool_tokens > 0 ||
        opts_.min_free_ram_mib <= 0 || kv_pool_limit_bytes_ == 0u) {
      return;
    }
    if (kv_resident_bytes() + extra_bytes > kv_pool_limit_bytes_) {
      update_kv_pool_limit_bytes(/*include_resident_kv=*/true);
    }
  }
  size_t slot_total_kv_resident_bytes(const MuseSlotState& s) const noexcept {
    const size_t full_b = opts_.elastic_kv
                              ? slot_full_resident_bytes(s)
                              : (s.full_lo.k_buf.size + s.full_lo.v_buf.size +
                                 s.full_hi.k_buf.size + s.full_hi.v_buf.size);
    return s.swa_k_buf.size + s.swa_v_buf.size + s.df_ctx_k_buf.size + s.df_ctx_v_buf.size + full_b;
  }

  static size_t query_host_avail_ram_bytes() noexcept {
#if defined(__linux__)
    std::ifstream ifs("/proc/meminfo");
    std::string key, unit;
    uint64_t kb = 0;
    while (ifs >> key >> kb >> unit) {
      if (key == "MemAvailable:" && unit == "kB") return static_cast<size_t>(kb * 1024ull);
    }
#elif defined(__APPLE__)
    const mach_port_t host = mach_host_self();
    vm_size_t page_size = 0;
    vm_statistics64_data_t vm_stat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const bool ok =
        host_page_size(host, &page_size) == KERN_SUCCESS &&
        host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS;
    mach_port_deallocate(mach_task_self(), host);
    if (ok) {
      return (static_cast<size_t>(vm_stat.free_count) + static_cast<size_t>(vm_stat.inactive_count)) *
             static_cast<size_t>(page_size);
    }
#endif
    return 0;
  }

  bool slot_acquire_full_pool_page(FullKvPoolState& p, const FullKvPoolGeom& g, size_t page_idx, std::string& err) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    (void)g;
    return p.kv_bands.acquire(page_idx, err);
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    (void)g;
    return p.kv_vmm.ensure_page(page_idx, err);
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    if (page_idx != 0u) {
      err = "Muse Catalyst-ZE elastic KV page outside single-slab reservation";
      return false;
    }
    const size_t tot = static_cast<size_t>(g.n_layers) * g.layer_bytes;
    if (!gpu_alloc_device(tot, 2ull << 20, p.k_buf, err)) return false;
    if (!gpu_alloc_device(tot, 2ull << 20, p.v_buf, err)) {
      gpu_free(p.k_buf);
      return false;
    }
    p.resident_bytes = p.k_buf.size + p.v_buf.size;
    return true;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (page_idx >= g.pages) {
      err = "Muse Metal elastic KV page outside reservation";
      return false;
    }
    const size_t slab_bytes = static_cast<size_t>(g.n_layers) * g.page_layer_bytes;
    GpuBuf kp{}, vp{};
    if (!gpu_alloc(slab_bytes, 4096u, kp, err)) return false;
    if (!gpu_alloc(slab_bytes, 4096u, vp, err)) {
      gpu_free(kp);
      return false;
    }
    auto* ktbl = reinterpret_cast<uint64_t*>(p.k_ptrs_buf.cpu_ptr);
    auto* vtbl = reinterpret_cast<uint64_t*>(p.v_ptrs_buf.cpu_ptr);
    for (int32_t fi = 0; fi < g.n_layers; ++fi) {
      ktbl[static_cast<size_t>(fi) * g.pages + page_idx] = kp.va + static_cast<size_t>(fi) * g.page_layer_bytes;
      vtbl[static_cast<size_t>(fi) * g.pages + page_idx] = vp.va + static_cast<size_t>(fi) * g.page_layer_bytes;
    }
    std::atomic_thread_fence(std::memory_order_release);
    p.k_pages.push_back(kp);
    p.v_pages.push_back(vp);
    p.resident_bytes += kp.size + vp.size;
    return true;
#endif
  }

  void slot_release_full_pool_page(FullKvPoolState& p, const FullKvPoolGeom& g, size_t page_idx) noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    (void)g;
    p.kv_bands.release(page_idx);
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    (void)g;
    p.kv_vmm.release(page_idx);
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    (void)g;
    if (page_idx == 0u) {
      gpu_free(p.k_buf);
      gpu_free(p.v_buf);
      p.resident_bytes = 0u;
    }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (page_idx < p.k_pages.size()) {
      auto* ktbl = reinterpret_cast<uint64_t*>(p.k_ptrs_buf.cpu_ptr);
      auto* vtbl = reinterpret_cast<uint64_t*>(p.v_ptrs_buf.cpu_ptr);
      if (ktbl && vtbl) {
        for (int32_t fi = 0; fi < g.n_layers; ++fi) {
          ktbl[static_cast<size_t>(fi) * g.pages + page_idx] = 0ull;
          vtbl[static_cast<size_t>(fi) * g.pages + page_idx] = 0ull;
        }
      }
      const size_t freed = p.k_pages[page_idx].size + p.v_pages[page_idx].size;
      p.resident_bytes = (p.resident_bytes >= freed) ? (p.resident_bytes - freed) : 0u;
      gpu_free(p.k_pages[page_idx]);
      gpu_free(p.v_pages[page_idx]);
      if (page_idx + 1u == p.k_pages.size()) {
        p.k_pages.pop_back();
        p.v_pages.pop_back();
      }
    }
#endif
  }

  void reset_slot_full_pool(FullKvPoolState& p, const FullKvPoolGeom& g) noexcept {
    while (p.backed_pages > 0) {
      --p.backed_pages;
      slot_release_full_pool_page(p, g, p.backed_pages);
    }
  }

  void slot_shutdown_full_pool(FullKvPoolState& p) noexcept {
    p.backed_pages = 0;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    p.kv_bands.shutdown();
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    p.kv_vmm.shutdown();
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    gpu_free(p.k_buf);
    gpu_free(p.v_buf);
    p.reserved_bytes = 0u;
    p.resident_bytes = 0u;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    for (auto& pg : p.k_pages) gpu_free(pg);
    for (auto& pg : p.v_pages) gpu_free(pg);
    p.k_pages.clear();
    p.v_pages.clear();
    gpu_free(p.k_ptrs_buf);
    gpu_free(p.v_ptrs_buf);
    p.k_buf.va = 0;
    p.v_buf.va = 0;
    p.reserved_bytes = 0;
    p.resident_bytes = 0;
#endif
  }

  FullKvPoolGeom init_full_pool_geom(int32_t n_layers, size_t row_bytes) const noexcept {
    FullKvPoolGeom g{};
    g.n_layers = n_layers;
    g.row_bytes = row_bytes;
    if (n_layers <= 0) return g;
    if (opts_.elastic_kv) {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      const size_t gran = cuda_->vmm_available() ? cuda_->vmm_granularity() : (2ull << 20);
      const size_t raw_layer = static_cast<size_t>(opts_.max_ctx) * row_bytes;
      const size_t page_bytes = std::max(gran, static_cast<size_t>(2ull << 20));
      g.page_bytes = page_bytes;
      g.page_tokens = page_bytes / row_bytes;
      g.layer_bytes = align_up(raw_layer, page_bytes);
      g.pages = g.layer_bytes / page_bytes;
      g.band_pages = 1u;
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
      g.page_tokens = static_cast<size_t>(std::max<int32_t>(1, opts_.max_ctx));
      g.layer_bytes = align_up(g.page_tokens * row_bytes, 4096u);
      g.page_bytes = g.layer_bytes;
      g.pages = 1u;
      g.band_pages = 1u;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      g.page_tokens = (opts_.max_ctx >= 4096) ? 4096u : 16u;
      g.page_layer_bytes = align_up(g.page_tokens * row_bytes, 4096u);
      g.page_bytes = g.page_layer_bytes;
      g.pages = (static_cast<size_t>(opts_.max_ctx) + g.page_tokens - 1u) / g.page_tokens;
      g.layer_bytes = g.pages * sizeof(uint64_t);
      g.band_pages = 1u;
#else
      size_t page_toks = 1;
      while ((page_toks * row_bytes) % 4096u != 0u) ++page_toks;
      g.page_tokens = page_toks;
      g.page_bytes = g.page_tokens * row_bytes;
      g.pages = (static_cast<size_t>(opts_.max_ctx) + g.page_tokens - 1u) / g.page_tokens;
      g.layer_bytes = g.pages * g.page_bytes;
      g.band_pages = std::max<size_t>(1u, 4096u / g.page_tokens);
#endif
    } else {
      g.layer_bytes = static_cast<size_t>(opts_.max_ctx) * row_bytes;
    }
    return g;
  }

  bool init_slot_full_pool(FullKvPoolState& p, FullKvPoolGeom& g, std::string& err) {
    if (g.n_layers <= 0) return true;
    if (opts_.elastic_kv) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      if (!p.kv_bands.init(*kfd_, p.k_buf, p.v_buf,
                           static_cast<size_t>(g.n_layers),
                           g.pages, g.page_bytes, err, g.band_pages)) {
        return false;
      }
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (!p.kv_vmm.init(cuda_.get(), static_cast<size_t>(g.n_layers),
                         g.layer_bytes, g.page_bytes, err)) {
        return false;
      }
      p.k_buf.va = p.kv_vmm.k_va();
      p.v_buf.va = p.kv_vmm.v_va();
      g.layer_bytes = p.kv_vmm.layer_stride();
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
      p.reserved_bytes = 2u * static_cast<size_t>(g.n_layers) * g.layer_bytes;
      p.resident_bytes = 0u;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      const size_t tbl_bytes = static_cast<size_t>(g.n_layers) * g.pages * sizeof(uint64_t);
      if (!gpu_alloc(tbl_bytes, 256u, p.k_ptrs_buf, err) ||
          !gpu_alloc(tbl_bytes, 256u, p.v_ptrs_buf, err)) {
        return false;
      }
      if (!gpu_zero(p.k_ptrs_buf, err) || !gpu_zero(p.v_ptrs_buf, err)) {
        return false;
      }
      p.k_buf.va = p.k_ptrs_buf.va;
      p.v_buf.va = p.v_ptrs_buf.va;
      p.reserved_bytes = 2u * static_cast<size_t>(g.n_layers) * g.pages * g.page_layer_bytes;
      p.resident_bytes = 0;
#endif
    } else {
      const size_t f_tot = static_cast<size_t>(g.n_layers) * g.layer_bytes;
      if (!gpu_alloc_device(f_tot, 2ull << 20, p.k_buf, err) ||
          !gpu_alloc_device(f_tot, 2ull << 20, p.v_buf, err)) {
        return false;
      }
    }
    return true;
  }

  bool alloc_runtime_state_aql(std::string& err) {
    const bool tq4 = use_tq4_kv();
    f16_kv_row_bytes_ = static_cast<size_t>(arch_.n_kv_heads) * arch_.head_dim * sizeof(uint16_t);
    tq4_kv_row_bytes_ = tq4 ? align_up(static_cast<size_t>(arch_.n_kv_heads) *
                                           tq_kv::kv_head_total_bytes(tq_kv::VellumKvQuantMode::TQ4, 128),
                                       16u)
                            : 0u;
    kv_row_bytes_ = tq4 ? tq4_kv_row_bytes_ : f16_kv_row_bytes_;
    swa_kv_row_bytes_ = swa_kv_tq4() ? tq4_kv_row_bytes_ : f16_kv_row_bytes_;
    const int32_t swa_min_cap = arch_.sliding_window + opts_.max_batch;
    const int32_t swa_target = (opts_.swa_ring_cap > 0) ? opts_.swa_ring_cap : 4096;
    swa_ring_cap_ = (n_swa_layers_ > 0 && arch_.sliding_window > 0)
                        ? ((arch_.sliding_window >= 256) ? std::max<int32_t>(swa_min_cap, swa_target) : swa_min_cap)
                        : 0;
    swa_kv_layer_bytes_ = static_cast<size_t>(swa_ring_cap_) * swa_kv_row_bytes_;

    full_lo_geom_ = init_full_pool_geom(n_full_lo_layers_, kv_row_bytes_);
    full_hi_geom_ = init_full_pool_geom(n_full_hi_layers_, f16_kv_row_bytes_);
    full_kv_layer_bytes_ = full_lo_geom_.layer_bytes;
    full_kv_page_tokens_ = full_lo_geom_.page_tokens;
    full_kv_page_bytes_ = full_lo_geom_.page_bytes;
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    full_page_layer_bytes_ = full_lo_geom_.page_layer_bytes;
#endif
    full_kv_pages_ = full_lo_geom_.pages;
    full_kv_band_pages_ = full_lo_geom_.band_pages;

    slots_.clear();
    slots_.resize(static_cast<size_t>(opts_.max_slots));
    for (int32_t i = 0; i < opts_.max_slots; ++i) {
      auto& s = slots_[static_cast<size_t>(i)];
      if (!init_slot_full_pool(s.full_lo, full_lo_geom_, err) ||
          !init_slot_full_pool(s.full_hi, full_hi_geom_, err)) {
        return false;
      }
      if (!opts_.elastic_kv && n_swa_layers_ > 0) {
        const size_t swa_tot = static_cast<size_t>(n_swa_layers_) * swa_kv_layer_bytes_;
        if (!gpu_alloc_device(swa_tot, 2ull << 20, s.swa_k_buf, err) ||
            !gpu_alloc_device(swa_tot, 2ull << 20, s.swa_v_buf, err)) {
          return false;
        }
      }
      if (!opts_.elastic_kv && opts_.prefill_sparse_pages > 0 && use_tq4_kv() && full_lo_geom_.n_layers > 0) {
        const size_t max_pages = (static_cast<size_t>(opts_.max_ctx) + 63u) / 64u;
        const size_t layer_b = max_pages * static_cast<size_t>(arch_.n_kv_heads) * 144u;
        const size_t tot_b = align_up(static_cast<size_t>(full_lo_geom_.n_layers) * layer_b, 4096u);
        if (!gpu_alloc_device(tot_b, 4096u, s.full_k_centroids_buf, err)) {
          return false;
        }
      }
    }

    // Scratch buffers sized for max_batch
    const size_t M = static_cast<size_t>(opts_.max_batch);
    const size_t D = static_cast<size_t>(arch_.dim);
    const size_t H = static_cast<size_t>(arch_.intermediate_size);
    const size_t qdim = static_cast<size_t>(arch_.n_heads) * arch_.head_dim;
    const size_t kvdim = static_cast<size_t>(arch_.n_kv_heads) * arch_.head_dim;
    const size_t qkvg_dim = 2u * qdim + 2u * kvdim;
    const size_t max_act = std::max({D, H, qdim});

    size_t off = 0;
    auto carve = [&](size_t bytes, size_t& out_off) {
      off = align_up(off, 256u);
      out_off = off;
      off += bytes;
    };
    carve(M * sizeof(int32_t), sc_.tok_off);
    carve(M * D * sizeof(float), sc_.h_off);
    carve(M * D * sizeof(float), sc_.norm_f32_off);
    carve(M * max_act * sizeof(uint16_t), sc_.act_f16_off);
    if (opts_.weight_mode == MuseWeightMode::Had128S4) {
      carve(M * max_act * sizeof(uint16_t), sc_.had_x_f16_off);
    }
    carve(M * max_act * sizeof(uint16_t), sc_.act_bf16_off);
    carve(M * max_act * sizeof(int8_t), sc_.x_qs_off);
    carve(M * (max_act / 32u) * sizeof(float), sc_.x_qd_off);
    sc_.act_q8_qs_off = sc_.x_qs_off;
    sc_.act_q8_d_off = sc_.x_qd_off;
    carve(M * qkvg_dim * sizeof(float), sc_.qkvg_off);
    carve(M * qdim * sizeof(float), sc_.attn_out_off);
    carve(M * D * sizeof(float), sc_.delta_off);
    carve(M * 2u * H * sizeof(float), sc_.mlp_gu_off);
    carve(M * H * sizeof(float), sc_.mlp_h_off);
    carve(M * H * sizeof(int8_t), sc_.mlp_q8_qs_off);
    carve(M * (H / 32u) * sizeof(float), sc_.mlp_q8_d_off);
    carve(M * 256u * sizeof(float), sc_.lora_z_off);
    carve(sizeof(MuseSoftDraftScratch), sc_.soft_tok_off);
    sc_.soft_prob_off = sc_.soft_tok_off + offsetof(MuseSoftDraftScratch, probabilities);
    sc_.soft_cnt_off = sc_.soft_tok_off + offsetof(MuseSoftDraftScratch, counts);
    carve(M * sizeof(int32_t), sc_.argmax_off);
    // FlashDecoding Split-K partial workspace: M * n_splits <= kFlashSplitSlots (256);
    // full-tree verify partials need 64 * kMuseVerifyKvSplits slots.
    const size_t flash_heads =
        static_cast<size_t>(std::max<int32_t>(kFlashSplitSlots, 64 * kMuseVerifyKvSplits)) *
        static_cast<size_t>(arch_.n_heads);
    carve(flash_heads * static_cast<size_t>(arch_.head_dim) * sizeof(float), sc_.flash_o_off);
    carve(flash_heads * sizeof(float), sc_.flash_m_off);
    carve(flash_heads * sizeof(float), sc_.flash_l_off);

    if (!gpu_alloc(align_up(off, 4096u), 2ull << 20, scratch_buf_, err)) return false;
    logit_cap_ = compute_logit_cap();
    if (!gpu_alloc_device(logit_cap_ * static_cast<size_t>(arch_.vocab_size) * sizeof(float),
                          2ull << 20, logits_buf_, err)) {
      return false;
    }
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (!gpu_alloc_host(8ull << 20, 2ull << 20, kernarg_buf_, err)) return false;
#endif
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
    if (!init_prefill_iu4_shadow_aql(err)) return false;
#endif
    if (loop_sidecar_loaded_ && loop_passes_ > 1) {
      const size_t lm = std::max<size_t>(M, 64u);
      const size_t ls = static_cast<size_t>(loop_end_ - loop_start_);
      const size_t lr = static_cast<size_t>(loop_rank_);
      size_t loff = 0;
      auto carve_l = [&](size_t b, size_t& out_o) {
        loff = align_up(loff, 256u);
        out_o = loff;
        loff += b;
      };
      carve_l(lm * D * sizeof(float), loop_prelude_off_);
      carve_l(ls * lm * D * sizeof(float), loop_state_a_off_);
      carve_l(ls * lm * D * sizeof(float), loop_state_b_off_);
      carve_l(4u * lm * D * sizeof(float), loop_msgs_off_);
      carve_l(lm * 2u * D * sizeof(float), loop_cat_off_);
      carve_l(lm * lr * sizeof(float), loop_z_off_);
      carve_l(lm * D * sizeof(float), loop_ctrl_x_off_);
      if (!gpu_alloc_device(align_up(loff, 4096u), 2ull << 20, loop_scratch_buf_, err)) return false;
    }

    // Per-visit batched slot pointer/pos metadata buffer for decode_slots_batch:
    const size_t n_kv = static_cast<size_t>(kv_visit_count());
    const size_t meta_rows = static_cast<size_t>(std::max({kMaxTreeGraphTokens, opts_.max_slots,
                                                         std::min(opts_.max_batch, MuseSoftDraftScratch::kMaxRows)}));
    const MuseSlotMetaLayout layout(n_kv, meta_rows, true);
    slot_meta_stride_ = align_up(layout.bytes, 4096u);
    if (!gpu_alloc_host(2u * slot_meta_stride_, 4096u, slot_meta_buf_, err)) return false;

    // Graph metadata + tree KV compaction visit tables (static VA across all steps!)
    const size_t gmeta_base = align_up(sizeof(GraphMetaHost), 256u);
    compact_k_ptrs_off_ = gmeta_base;
    compact_v_ptrs_off_ = compact_k_ptrs_off_ + align_up(n_kv * sizeof(uint64_t), 64u);
    compact_ring_caps_off_ = compact_v_ptrs_off_ + align_up(n_kv * sizeof(uint64_t), 64u);
    verify_summary_off_ = compact_ring_caps_off_ + align_up(n_kv * sizeof(int32_t), 64u);
    verify_plan_args_off_ = verify_summary_off_ + align_up(sizeof(SparseVerifySummary), 64u);
    verify_summary64_off_ = verify_plan_args_off_ + align_up(sizeof(SparseVerifyPlanHost), 64u);
    verify_plan64_args_off_ = verify_summary64_off_ + align_up(8u * sizeof(muse_tree::MuseTreeVerifySummary), 64u);
    df_tree_build_args_off_ = verify_plan64_args_off_ + align_up(8u * sizeof(muse_tree::MuseTreeVerifyPlanDev), 64u);
    df_batch_kptrs_off_ = df_tree_build_args_off_ + align_up(8u * sizeof(muse_tree::MuseDFlash2TreeBuildArgs), 64u);
    df_batch_vptrs_off_ = df_batch_kptrs_off_ + align_up(8u * sizeof(uint64_t), 64u);
    df_batch_ctxlens_off_ = df_batch_vptrs_off_ + align_up(8u * sizeof(uint64_t), 64u);
    df_batch_posbases_off_ = df_batch_ctxlens_off_ + align_up(8u * sizeof(int32_t), 64u);
    compact_batch_k_off_ = df_batch_posbases_off_ + align_up(8u * sizeof(int32_t), 64u);
    compact_batch_v_off_ = compact_batch_k_off_ + align_up(8u * n_kv * sizeof(uint64_t), 64u);
    const size_t gmeta_tot = compact_batch_v_off_ + align_up(8u * n_kv * sizeof(uint64_t), 64u);
    if (!gpu_alloc_host(align_up(gmeta_tot, 4096u), 4096u, graph_meta_buf_, err)) return false;
    if (!gpu_zero(graph_meta_buf_, err)) return false;

    update_kv_pool_limit_bytes(/*include_resident_kv=*/false);
    return true;
  }

  bool emit_iu4_pack_weight(
      GpuBurst& burst,
      bool want_iu4,
      const DevMatrix& mat,
      uint64_t out_q_va,
      uint64_t out_d_va,
      float clip,
      std::string& err) {
    const uint32_t gx = static_cast<uint32_t>(want_iu4 ? (mat.cols >> 7) : (mat.cols >> 8));
    const uint32_t gy = static_cast<uint32_t>((mat.rows + 7) / 8);
    if (want_iu4) {
      return burst.emit(k_.pack_mxfp4_had128_q4, gx, gy, 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                 kp.push<int32_t>(mat.sc_stride, err) &&
                                 kp.push_ptr(out_q_va, err) && kp.push_ptr(out_d_va, err) &&
                                 kp.push<int32_t>(mat.rows, err) && kp.push<int32_t>(mat.cols, err) &&
                                 kp.push<float>(clip, err);
                        },
                        err);
    }
    return burst.emit(k_.pack_mxfp4_had128_q8_g256, gx, gy, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                               kp.push<int32_t>(mat.sc_stride, err) &&
                               kp.push_ptr(out_q_va, err) && kp.push_ptr(out_d_va, err) &&
                               kp.push<int32_t>(mat.rows, err) && kp.push<int32_t>(mat.cols, err);
                      },
                      err);
  }

  bool init_prefill_iu4_shadow_aql(std::string& err) {
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
    prefill_iu4_ready_ = false;
    prefill_iu8_ready_ = false;
    prefill_shadow_stream_ = false;
    stream_q_va_ = 0u;
    stream_d_va_ = 0u;
    iu4_bytes_ = 0u;
    iu8_bytes_ = 0u;
    MusePrefillQuantMode req = opts_.prefill_mode;
    if (opts_.prefill_iu4 && req == MusePrefillQuantMode::Exact) {
      req = MusePrefillQuantMode::Had128Iu4G128;
    }
    if (req == MusePrefillQuantMode::Exact ||
        opts_.weight_mode != MuseWeightMode::Mxfp4 || arch_.n_layers < 3) {
      return true;
    }
    const bool want_iu4 = (req == MusePrefillQuantMode::Had128Iu4G128);
    if (want_iu4 && !iu4_kernels_ready_) return true;
    if (!want_iu4 && !iu8_g256_kernels_ready_) return true;

    constexpr size_t kSlabCap = 2ull << 30;
    constexpr size_t kAlign = 256u;
    const int32_t col_align = want_iu4 ? 128 : 256;
    struct PendingPack {
      DevMatrix* mat = nullptr;
      size_t q_bytes = 0;
      size_t d_off = 0;
      size_t total_bytes = 0;
    };
    std::vector<PendingPack> packs;
    packs.reserve(static_cast<size_t>(arch_.n_layers - 2) * 4u);
    size_t est_persistent_bytes = 0u;
    size_t max_d_off = 0u;
    size_t max_single_bytes = 0u;
    auto maybe_add = [&](DevMatrix& mat) {
      if (mat.kind != DevMatKind::Mxfp4Soa || mat.va == 0ull || mat.sc_va == 0ull ||
          mat.rows <= 0 || mat.cols <= 0 || (mat.cols % col_align) != 0) {
        return;
      }
      const size_t q_b = want_iu4
          ? (static_cast<size_t>(mat.rows) * static_cast<size_t>(mat.cols >> 1))
          : (static_cast<size_t>(mat.rows) * static_cast<size_t>(mat.cols));
      const size_t d_b = static_cast<size_t>(mat.rows) *
                         static_cast<size_t>(want_iu4 ? (mat.cols >> 7) : (mat.cols >> 8)) * sizeof(float);
      const size_t d_off = align_up(q_b, kAlign);
      const size_t tot = d_off + d_b;
      est_persistent_bytes = align_up(est_persistent_bytes, kAlign) + tot;
      if (tot > max_single_bytes) {
        max_d_off = d_off;
        max_single_bytes = tot;
      }
      packs.push_back(PendingPack{&mat, q_b, d_off, tot});
    };
    // Keep layer 0 and final layer on untouched lossless iu8/MXFP4.
    for (int32_t l = 1; l < arch_.n_layers - 1; ++l) {
      auto& dl = dev_layers_[static_cast<size_t>(l)];
      maybe_add(dl.qkvg);
      maybe_add(dl.o_proj);
      maybe_add(dl.mlp_gu);
      maybe_add(dl.mlp_down);
    }
    if (packs.empty()) return true;

    bool use_stream = (opts_.prefill_shadow == MusePrefillShadowMode::Stream);
    if (opts_.prefill_shadow == MusePrefillShadowMode::Auto) {
      const size_t avail = query_avail_kv_memory_bytes();
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      constexpr size_t kCudaHeadroom = 4ull << 30;
      if (avail > 0u && avail < est_persistent_bytes + kCudaHeadroom) {
        use_stream = true;
      }
#else
      const size_t headroom = std::max<size_t>(
          10ull << 30, static_cast<size_t>(std::max<int32_t>(0, opts_.min_free_ram_mib)) << 20);
      if (avail > 0u && avail < est_persistent_bytes + headroom) {
        use_stream = true;
      }
#endif
    }

    if (use_stream) {
      // Single reusable scratch sized to the largest eligible projection (e.g., mlp_gu: 127-254 MiB).
      GpuBuf scratch{};
      if (!gpu_alloc_device(std::max<size_t>(4096u, align_up(max_single_bytes, 4096u)), 2ull << 20, scratch, err)) {
        return false;
      }
      stream_q_va_ = scratch.va;
      stream_d_va_ = scratch.va + max_d_off;
      const size_t alloc_sz = scratch.size;
      iu4_slabs_.push_back(std::move(scratch));
      prefill_shadow_stream_ = true;
      if (want_iu4) {
        iu4_bytes_ = alloc_sz;
        prefill_iu4_ready_ = true;
      } else {
        iu8_bytes_ = alloc_sz;
        prefill_iu8_ready_ = true;
      }
      return true;
    }

    size_t idx = 0;
    size_t total_alloc = 0u;
    while (idx < packs.size()) {
      size_t slab_sz = 0;
      size_t end = idx;
      while (end < packs.size()) {
        const size_t nxt = align_up(slab_sz, kAlign) + packs[end].total_bytes;
        if (end > idx && nxt > kSlabCap) break;
        slab_sz = nxt;
        ++end;
      }
      GpuBuf slab{};
      if (!gpu_alloc_device(std::max<size_t>(4096u, slab_sz), 2ull << 20, slab, err)) {
        return false;
      }
      size_t off = 0;
      for (size_t i = idx; i < end; ++i) {
        off = align_up(off, kAlign);
        packs[i].mat->q4_va = slab.va + off;
        packs[i].mat->q4d_va = slab.va + off + packs[i].d_off;
        off += packs[i].total_bytes;
      }
      total_alloc += slab.size;
      iu4_slabs_.push_back(std::move(slab));
      idx = end;
    }

    const float clip = (opts_.prefill_iu4_clip > 0.0f) ? opts_.prefill_iu4_clip : 0.90f;
    GpuBurst burst(this, packs.size());
    for (const auto& p : packs) {
      if (!emit_iu4_pack_weight(burst, want_iu4, *p.mat, p.mat->q4_va, p.mat->q4d_va, clip, err)) {
        return false;
      }
    }
    if (!burst.flush(err)) return false;
    if (want_iu4) {
      iu4_bytes_ = total_alloc;
      prefill_iu4_ready_ = true;
    } else {
      iu8_bytes_ = total_alloc;
      prefill_iu8_ready_ = true;
    }
    return true;
#else
    (void)err;
    return true;
#endif
  }

  bool reclaim_idle_kv(int32_t slot_id, muse_kv::Hold hold) {
    if (!opts_.elastic_kv) return false;
    if (evict_one_prefix_snapshot(hold.snapshot)) return true;  // a copy goes before any slot's own page
    int32_t victim = -1;
    auto oldest = std::chrono::steady_clock::time_point::max();
    for (int32_t i = 0; i < static_cast<int32_t>(slots_.size()); ++i) {
      const auto& c = slots_[static_cast<size_t>(i)];
      if (i == slot_id || hold.keeps(i) || c.in_use || !slot_total_kv_resident_bytes(c)) continue;
      if (c.last_used < oldest) { oldest = c.last_used; victim = i; }
    }
    if (victim < 0) return false;
    reset_slot(victim);
    return true;
  }

  bool back_kv_pair(int32_t sid, muse_kv::Hold hold, size_t bytes,
                    GpuBuf& k, GpuBuf& v, std::string& err) {
    refresh_auto_kv_pool_limit_if_needed(2u * bytes);
    return muse_kv::back_pair(bytes, opts_.elastic_kv ? kv_pool_limit_bytes_ : 0u, k, v,
        [this] { return kv_resident_bytes(); },
        [&] { return reclaim_idle_kv(sid, hold); },
        [this](size_t n, GpuBuf& buf, std::string& why) { return gpu_alloc_device(n, 2ull << 20, buf, why); },
        [this](GpuBuf& buf) { gpu_free(buf); }, err);
  }

  bool ensure_slot_full_pool_backed(
      int32_t slot_id,
      FullKvPoolState& p,
      const FullKvPoolGeom& g,
      int32_t needed_tokens,
      muse_kv::Hold hold,
      std::string& err) {
    if (g.n_layers <= 0 || needed_tokens <= 0) return true;
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    const size_t need_bytes = static_cast<size_t>(needed_tokens) * g.row_bytes;
    const size_t need_pages = (need_bytes + g.page_bytes - 1u) / g.page_bytes;
#else
    const size_t need_pages =
        (static_cast<size_t>(needed_tokens) + g.page_tokens - 1u) / g.page_tokens;
#endif
    if (need_pages > g.pages) {
      err = "Muse elastic KV page outside reservation";
      return false;
    }
    while (p.backed_pages < need_pages) {
      size_t page_delta = 0u;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      const size_t bp = std::max<size_t>(1u, g.band_pages);
      if ((p.backed_pages % bp) == 0u) {
        const size_t pages_in_band = std::min(bp, g.pages - p.backed_pages);
        page_delta = 2u * static_cast<size_t>(g.n_layers) * pages_in_band * g.page_bytes;
      }
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      page_delta = 2u * static_cast<size_t>(g.n_layers) * g.page_bytes;
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
      page_delta = 2u * static_cast<size_t>(g.n_layers) * g.layer_bytes;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      page_delta = 2u * static_cast<size_t>(g.n_layers) * g.page_layer_bytes;
#endif
      refresh_auto_kv_pool_limit_if_needed(page_delta);
      auto reclaim = [&] { return reclaim_idle_kv(slot_id, hold); };
      if (!muse_kv::reserve(page_delta, kv_pool_limit_bytes_,
                            [this] { return kv_resident_bytes(); }, reclaim, err)) return false;
      while (!slot_acquire_full_pool_page(p, g, p.backed_pages, err)) {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
        if (!muse_kv::is_oom_error(err)) return false;
#endif
        if (!reclaim()) return false;
        err.clear();
      }
      ++p.backed_pages;
    }
    return true;
  }

  bool ensure_slot_backed(int32_t slot_id, int32_t needed_tokens, std::string& err,
                          muse_kv::Hold hold = {}) {
    auto& s = slots_[static_cast<size_t>(slot_id)];
    // Allocate the assistant before advancing the target. A failed allocation
    // must never leave an accepted target prefix with a missing assistant ring.
    if (dflash2_loaded_ && !ensure_dflash2_slot_backed(slot_id, err, hold)) return false;
    if (!opts_.elastic_kv) return true;

    if (n_swa_layers_ > 0 && s.swa_k_buf.size == 0) {
      const size_t swa_tot = static_cast<size_t>(n_swa_layers_) * swa_kv_layer_bytes_;
      if (!back_kv_pair(slot_id, hold, swa_tot, s.swa_k_buf, s.swa_v_buf, err)) return false;
      ++s.kv_generation;
    }
    if (opts_.prefill_sparse_pages > 0 && use_tq4_kv() && full_lo_geom_.n_layers > 0 &&
        s.full_k_centroids_buf.size == 0) {
      const size_t max_pages = (static_cast<size_t>(opts_.max_ctx) + 63u) / 64u;
      const size_t layer_b = max_pages * static_cast<size_t>(arch_.n_kv_heads) * 144u;
      const size_t tot_b = align_up(static_cast<size_t>(full_lo_geom_.n_layers) * layer_b, 4096u);
      if (!gpu_alloc_device(tot_b, 4096u, s.full_k_centroids_buf, err)) return false;
    }
    return ensure_slot_full_pool_backed(slot_id, s.full_lo, full_lo_geom_, needed_tokens, hold, err) &&
           ensure_slot_full_pool_backed(slot_id, s.full_hi, full_hi_geom_, needed_tokens, hold, err);
  }

  int32_t sl_batch_chunk_rows() const noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (k_.lm_head_2b_score_batch_m32 != nullptr) return 32;
#else
    if (k_.q8_wmma32_int8 != nullptr) return 32;
#endif
    return kLmHeadBatchChunkRows;
  }

  bool emit_lm_head_shortlist_aql(
      GpuBurst& burst,
      uint64_t ln_f16_va,
      uint64_t ln_qs_va,
      uint64_t ln_qd_va,
      int32_t n_logit_rows,
      uint64_t force_ids_va,
      uint64_t dev_n_force_va,
      bool sparse_only,
      std::string& err,
      bool apply_softcap = true,
      int32_t k_override = 0) {
    const int32_t V = arch_.vocab_size;
    const int32_t D = arch_.dim;
    const int32_t wpr = sl_layout_.words_per_row;
    const int32_t eff_k2 = (k_override > 0 && k_override < sl_k2_ && force_ids_va == 0ull) ? k_override : sl_k2_;
    const int32_t eff_gather_k = (k_override > 0 && k_override < sl_id_stride_ && force_ids_va == 0ull)
        ? eff_k2
        : sl_id_stride_;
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
    const int32_t total_logits = n_logit_rows * V;

    if (!sparse_only) {
      if (!burst.emit(k_.fill_f32, static_cast<uint32_t>((total_logits + 1023) / 1024), 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(logits_buf_.va, err) &&
                               kp.push<int32_t>(total_logits, err) &&
                               kp.push<float>(kLmHeadShortlistSentinel, err);
                      }, err)) {
        return false;
      }
    }

    const bool use_1b2b =
        (n_logit_rows == 1) && (opts_.lm_head_shortlist_mode != MuseLmHeadShortlistMode::TwoBit);
    if (use_1b2b) {
      const int32_t n_k1 = std::min(V, sl_k1_);
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      const uint32_t sl1b_gx = static_cast<uint32_t>((V + 15) / 16);
      const uint16_t sl1b_bx = 128;
#else
      const uint32_t sl1b_gx = static_cast<uint32_t>((V + 255) / 256);
      const uint16_t sl1b_bx = 256;
#endif
      if (!burst.emit(k_.lm_head_1b_score, sl1b_gx, 1, 1, sl1b_bx, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(p0_va, err) && kp.push_ptr(rs_va, err) &&
                               kp.push<int32_t>(wpr, err) && kp.push_ptr(ln_f16_va, err) &&
                               kp.push_ptr(scores_va, err) && kp.push<int32_t>(V, err);
                      }, err) ||
          !burst.emit(k_.lm_head_topk_radix, 1, 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(scores_va, err) && kp.push_ptr(0ull, err) &&
                               kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                               kp.push<int32_t>(0, err) && kp.push_ptr(cand1_va, err) &&
                               kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                               kp.push<int32_t>(1, err) && kp.push<int32_t>(V, err) &&
                               kp.push<int32_t>(n_k1, err) && kp.push<int32_t>(n_k1, err) &&
                               kp.push<int32_t>(V, err);
                      }, err) ||
          !burst.emit(k_.lm_head_2b_score_gather, static_cast<uint32_t>((n_k1 + 3) / 4), 1, 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(p0_va, err) && kp.push_ptr(p1_va, err) &&
                               kp.push_ptr(rs_va, err) && kp.push<int32_t>(wpr, err) &&
                               kp.push_ptr(cand1_va, err) && kp.push_ptr(ln_f16_va, err) &&
                               kp.push_ptr(scores_k1_va, err) && kp.push<int32_t>(n_k1, err);
                      }, err) ||
          !burst.emit(k_.lm_head_topk_radix, 1, 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(scores_k1_va, err) && kp.push_ptr(cand1_va, err) &&
                               kp.push_ptr(force_ids_va, err) && kp.push_ptr(dev_n_force_va, err) &&
                               kp.push<int32_t>(0, err) && kp.push_ptr(out_ids_va, err) &&
                               kp.push_ptr(out_cnt_va, err) && kp.push_ptr(out_margin_va, err) &&
                               kp.push<int32_t>(1, err) && kp.push<int32_t>(n_k1, err) &&
                               kp.push<int32_t>(sl_k2_, err) && kp.push<int32_t>(sl_id_stride_, err) &&
                               kp.push<int32_t>(V, err);
                      }, err)) {
        return false;
      }
    } else {
      const size_t x_f16_stride = static_cast<size_t>(D) * sizeof(uint16_t);
      const int32_t chunk_rows = sl_batch_chunk_rows();
      for (int32_t m0 = 0; m0 < n_logit_rows; m0 += chunk_rows) {
        const int32_t mc = std::min(chunk_rows, n_logit_rows - m0);
        const uint64_t xf_m = ln_f16_va + static_cast<size_t>(m0) * x_f16_stride;
        const uint64_t oi_m = out_ids_va + static_cast<size_t>(m0) * static_cast<size_t>(sl_id_stride_) * sizeof(int32_t);
        const uint64_t oc_m = out_cnt_va + static_cast<size_t>(m0) * sizeof(int32_t);
        const uint64_t om_m = out_margin_va + static_cast<size_t>(m0) * sizeof(float);
        const GpuKernelInfo* sl_2b_k = k_.lm_head_2b_score_batch;
        uint32_t sl_gx = static_cast<uint32_t>((V + 63) / 64);
        uint16_t sl_bx = 128;
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
        if (mc <= 8 && k_.lm_head_2b_score_batch_1sg_m8 != nullptr) {
          sl_2b_k = k_.lm_head_2b_score_batch_1sg_m8;
          sl_gx = static_cast<uint32_t>((V + 15) / 16);
          sl_bx = 32;
        } else if (mc <= 16 && k_.lm_head_2b_score_batch_1sg_m16 != nullptr) {
          sl_2b_k = k_.lm_head_2b_score_batch_1sg_m16;
          sl_gx = static_cast<uint32_t>((V + 15) / 16);
          sl_bx = 32;
        } else if (mc > 8 && k_.lm_head_2b_score_batch_m32 != nullptr) {
          sl_2b_k = k_.lm_head_2b_score_batch_m32;
        }
#endif
        if (!burst.emit(sl_2b_k, sl_gx, 1, 1, sl_bx, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(p0_va, err) && kp.push_ptr(p1_va, err) &&
                                 kp.push_ptr(rs_va, err) && kp.push<int32_t>(wpr, err) &&
                                 kp.push_ptr(xf_m, err) && kp.push_ptr(scores_va, err) &&
                                 kp.push<int32_t>(mc, err) && kp.push<int32_t>(V, err);
                        }, err) ||
            !burst.emit(k_.lm_head_topk_radix, static_cast<uint32_t>(mc), 1, 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(scores_va, err) && kp.push_ptr(0ull, err) &&
                                 kp.push_ptr(force_ids_va, err) && kp.push_ptr(dev_n_force_va, err) &&
                                 kp.push<int32_t>(0, err) && kp.push_ptr(oi_m, err) &&
                                 kp.push_ptr(oc_m, err) && kp.push_ptr(om_m, err) &&
                                 kp.push<int32_t>(mc, err) && kp.push<int32_t>(V, err) &&
                                 kp.push<int32_t>(eff_k2, err) && kp.push<int32_t>(sl_id_stride_, err) &&
                                 kp.push<int32_t>(V, err);
                        }, err)) {
          return false;
        }
      }
    }

    const uint64_t dst_dense_va = sparse_only ? 0ull : logits_buf_.va;
    const uint64_t dst_compact_va = sparse_only ? out_logits_va : 0ull;
    return burst.emit(k_.q8_gemv_gather, static_cast<uint32_t>((eff_gather_k + 3) / 4),
                      static_cast<uint32_t>(n_logit_rows), 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(dev_lm_head_.va, err) &&
                               kp.push_ptr(dev_lm_head_.sc_va, err) &&
                               kp.push<int32_t>(dev_lm_head_.sc_stride, err) &&
                               kp.push_ptr(out_ids_va, err) &&
                               kp.push_ptr(out_cnt_va, err) &&
                               kp.push<int32_t>(sl_id_stride_, err) &&
                               kp.push_ptr(ln_qs_va, err) && kp.push_ptr(ln_qd_va, err) &&
                               kp.push_ptr(dst_dense_va, err) &&
                               kp.push_ptr(dst_compact_va, err) &&
                               kp.push<int32_t>(n_logit_rows, err) && kp.push<int32_t>(V, err) &&
                               kp.push<int32_t>(D, err) && kp.push<int32_t>(apply_softcap ? 1 : 0, err) &&
                               kp.push<float>(arch_.output_multiplier, err) &&
                               kp.push<float>(arch_.final_logit_softcapping, err);
                      }, err);
  }

  static uint32_t exl3_balanced_persistent_gx(uint32_t raw_gx, uint32_t max_slots) noexcept {
    if (raw_gx <= max_slots) return raw_gx;
    const uint32_t k_iters = (raw_gx + max_slots - 1u) / max_slots;
    return (raw_gx + k_iters - 1u) / k_iters;
  }

  static uint32_t exl3_regb_gx(uint32_t raw_gx, uint32_t gy) noexcept {
    const uint32_t max_gx = std::max<uint32_t>(1u, 80u / gy);
    return (raw_gx <= (max_gx * 2u)) ? raw_gx : exl3_balanced_persistent_gx(raw_gx, max_gx);
  }

  bool emit_exl3_linear_prepared_strided(
      GpuBurst& burst,
      const DevMatrix& mat,
      uint64_t xr_f32,
      uint64_t xr_f16,
      uint64_t yr_f32,
      uint64_t y_va,
      int32_t M,
      int32_t dst_col_off,
      int32_t dst_stride,
      int32_t add_res,
      std::string& err) {
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
    const int32_t N_pad = mat.rows;
    const int32_t K_pad = mat.cols;
    const int32_t logical_N = (mat.logical_rows > 0) ? mat.logical_rows : N_pad;
    const int32_t b_bits = static_cast<int32_t>(mat.exl3_b_bits);
    const int32_t l_bits = static_cast<int32_t>(mat.exl3_l_bits);
    const int32_t bi = (b_bits >= 4 && b_bits <= 7) ? (b_bits - 4) : -1;
    const bool use_m1_l12 = (M == 1 && l_bits == 12 && k_.exl3_gemv_m1_l12 != nullptr);
    int32_t k_splits = 1;
    if (M == 1) {
      const GpuKernelInfo* gemv_ki = use_m1_l12
          ? ((bi >= 0 && k_.exl3_b_gemv_m1_l12[bi] != nullptr) ? k_.exl3_b_gemv_m1_l12[bi] : k_.exl3_gemv_m1_l12)
          : k_.exl3_gemv_m1;
      const uint64_t xr_m1 = use_m1_l12 ? xr_f16 : xr_f32;
      const uint32_t gx = exl3_balanced_persistent_gx(static_cast<uint32_t>((N_pad + 31) / 32), 120u);
      if (!burst.emit(gemv_ki, gx, 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) &&
                               kp.push_ptr(exl3_cb_buf_.va, err) &&
                               kp.push_ptr(xr_m1, err) &&
                               kp.push_ptr(yr_f32, err) &&
                               kp.push<int32_t>(N_pad, err) &&
                               kp.push<int32_t>(K_pad, err) &&
                               kp.push<int32_t>(b_bits, err) &&
                               kp.push<int32_t>(l_bits, err);
                      }, err)) {
        return false;
      }
    } else if (M <= 16 && k_.exl3_wmma16 != nullptr) {
      const GpuKernelInfo* w16_ki = (l_bits == 12 && k_.exl3_wmma16_l12 != nullptr)
          ? ((bi >= 0 && k_.exl3_b_wmma16_l12[bi] != nullptr) ? k_.exl3_b_wmma16_l12[bi] : k_.exl3_wmma16_l12)
          : k_.exl3_wmma16;
      const uint32_t gx = exl3_balanced_persistent_gx(static_cast<uint32_t>((N_pad + 63) / 64), 120u);
      if (!burst.emit(w16_ki,
                      gx,
                      static_cast<uint32_t>((M + 15) / 16), 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) &&
                               kp.push_ptr(exl3_cb_buf_.va, err) &&
                               kp.push_ptr(xr_f16, err) &&
                               kp.push_ptr(yr_f32, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(N_pad, err) &&
                               kp.push<int32_t>(K_pad, err) &&
                               kp.push<int32_t>(b_bits, err) &&
                               kp.push<int32_t>(l_bits, err);
                      }, err)) {
        return false;
      }
    } else if (l_bits == 12 && k_.exl3_wmma64_regb_l12 != nullptr) {
      const GpuKernelInfo* wr_ki =
          (bi >= 0 && k_.exl3_b_wmma64_regb_l12[bi] != nullptr) ? k_.exl3_b_wmma64_regb_l12[bi]
                                                                : k_.exl3_wmma64_regb_l12;
      const uint32_t gy = static_cast<uint32_t>((M + 63) / 64);
      const uint32_t gx = exl3_regb_gx(static_cast<uint32_t>((N_pad + 63) / 64), gy);
      if (!burst.emit(wr_ki, gx, gy, 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) &&
                               kp.push_ptr(exl3_cb_buf_.va, err) &&
                               kp.push_ptr(xr_f16, err) &&
                               kp.push_ptr(yr_f32, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(N_pad, err) &&
                               kp.push<int32_t>(K_pad, err) &&
                               kp.push<int32_t>(b_bits, err) &&
                               kp.push<int32_t>(l_bits, err);
                      }, err)) {
        return false;
      }
    } else if (M <= 64 && k_.exl3_wmma64_sk != nullptr) {
      const GpuKernelInfo* wsk_ki = (l_bits == 12 && k_.exl3_wmma64_sk_l12 != nullptr)
          ? ((bi >= 0 && k_.exl3_b_wmma64_sk_l12[bi] != nullptr) ? k_.exl3_b_wmma64_sk_l12[bi] : k_.exl3_wmma64_sk_l12)
          : k_.exl3_wmma64_sk;
      const uint32_t raw_gx = static_cast<uint32_t>((N_pad + 127) / 128);
      const int32_t n_ksup = K_pad >> 7;
      int32_t want_splits = 1;
      if (raw_gx <= 32u && n_ksup >= 32) {
        want_splits = 2;
      } else if (raw_gx > 32u && raw_gx <= 56u && n_ksup >= 24) {
        want_splits = 3;
      }
      const size_t slice_bytes = static_cast<size_t>(M) * static_cast<size_t>(N_pad) * sizeof(float);
      const size_t avail_bytes = (exl3_scratch_buf_.size > exl3_y_rot_f32_off_)
          ? (exl3_scratch_buf_.size - exl3_y_rot_f32_off_)
          : slice_bytes;
      const int32_t max_splits =
          static_cast<int32_t>(std::max<size_t>(1u, avail_bytes / std::max<size_t>(1u, slice_bytes)));
      k_splits = std::clamp(want_splits, 1, max_splits);
      const uint32_t gx = (k_splits > 1) ? raw_gx : exl3_balanced_persistent_gx(raw_gx, 80u);
      if (!burst.emit(wsk_ki,
                      gx,
                      static_cast<uint32_t>((M + 63) / 64),
                      static_cast<uint32_t>(k_splits),
                      256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) &&
                               kp.push_ptr(exl3_cb_buf_.va, err) &&
                               kp.push_ptr(xr_f16, err) &&
                               kp.push_ptr(yr_f32, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(N_pad, err) &&
                               kp.push<int32_t>(K_pad, err) &&
                               kp.push<int32_t>(b_bits, err) &&
                               kp.push<int32_t>(l_bits, err);
                      }, err)) {
        return false;
      }
    } else {
      const GpuKernelInfo* w64_ki = (l_bits == 12 && k_.exl3_wmma64_l12 != nullptr)
          ? ((bi >= 0 && k_.exl3_b_wmma64_l12[bi] != nullptr) ? k_.exl3_b_wmma64_l12[bi] : k_.exl3_wmma64_l12)
          : k_.exl3_wmma64;
      const uint32_t gy = static_cast<uint32_t>((M + 63) / 64);
      const uint32_t max_gx = std::max<uint32_t>(1u, 80u / gy);
      const uint32_t gx = exl3_balanced_persistent_gx(static_cast<uint32_t>((N_pad + 127) / 128), max_gx);
      if (!burst.emit(w64_ki,
                      gx,
                      gy, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) &&
                               kp.push_ptr(exl3_cb_buf_.va, err) &&
                               kp.push_ptr(xr_f16, err) &&
                               kp.push_ptr(yr_f32, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(N_pad, err) &&
                               kp.push<int32_t>(K_pad, err) &&
                               kp.push<int32_t>(b_bits, err) &&
                               kp.push<int32_t>(l_bits, err);
                      }, err)) {
        return false;
      }
    }
    const uint32_t unrot_gx = static_cast<uint32_t>(((N_pad >> 7) + 7) / 8);
    return burst.emit(k_.exl3_unrot_y, unrot_gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(yr_f32, err) &&
                               kp.push_ptr(mat.svh_va, err) &&
                               kp.push_ptr(y_va, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(logical_N, err) &&
                               kp.push<int32_t>(N_pad, err) &&
                               kp.push<int32_t>(dst_col_off, err) &&
                               kp.push<int32_t>(dst_stride, err) &&
                               kp.push<int32_t>(add_res, err) &&
                               kp.push<int32_t>(k_splits, err);
                      }, err);
#else
    (void)burst; (void)mat; (void)xr_f32; (void)xr_f16; (void)yr_f32; (void)y_va; (void)M;
    (void)dst_col_off; (void)dst_stride; (void)add_res;
    err = "EXL3T16 kernels require Catalyst-AQL or Catalyst-CUDA";
    return false;
#endif
  }

  [[nodiscard]] bool use_exl3_cb12i8_for(const DevMatrix& mat) const noexcept {
    return !opts_.exl3_fp16 &&
           mat.kind == DevMatKind::Exl3T16 &&
           mat.exl3_l_bits == 12 &&
           exl3_cb12i8_kernels_ready_;
  }

  bool emit_exl3_cb12i8_linear_prepared_strided(
      GpuBurst& burst,
      const DevMatrix& mat,
      uint64_t x_q8_va,
      uint64_t x_d_va,
      uint64_t yr_f32,
      uint64_t y_va,
      int32_t M,
      int32_t dst_col_off,
      int32_t dst_stride,
      int32_t add_res,
      std::string& err) {
    const int32_t N_pad = mat.rows;
    const int32_t K_pad = mat.cols;
    const int32_t logical_N = (mat.logical_rows > 0) ? mat.logical_rows : N_pad;
    const int32_t b_bits = static_cast<int32_t>(mat.exl3_b_bits);
    const int32_t bi = (b_bits >= 4 && b_bits <= 7) ? (b_bits - 4) : -1;
    int32_t k_splits = 1;
    auto choose_cb12i8_ksplits = [&](uint32_t raw_gx, uint32_t gy) -> int32_t {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      (void)raw_gx; (void)gy;
      return 1;
#else
      if (gy != 1u || raw_gx > 128u || yr_f32 != (exl3_scratch_buf_.va + exl3_y_rot_f32_off_)) {
        return 1;
      }
      const int32_t n_ksup = K_pad >> 7;
      int32_t ks = (n_ksup >= 96) ? 3 : ((n_ksup >= 32) ? 2 : 1);
      const size_t avail = (exl3_scratch_buf_.size > exl3_y_rot_f32_off_)
                               ? (exl3_scratch_buf_.size - exl3_y_rot_f32_off_)
                               : 0u;
      const size_t slice_b = static_cast<size_t>(M) * static_cast<size_t>(N_pad) * sizeof(float);
      while (ks > 1 && static_cast<size_t>(ks) * slice_b > avail) --ks;
      return ks;
#endif
    };
    if (M == 1) {
      const GpuKernelInfo* gemv_ki =
          (bi >= 0 && k_.exl3_b_gemv_m1_cb12i8[bi] != nullptr) ? k_.exl3_b_gemv_m1_cb12i8[bi]
                                                               : k_.exl3_gemv_m1_cb12i8;
      const uint32_t gx =
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
          static_cast<uint32_t>((N_pad + 31) / 32);
#else
          exl3_balanced_persistent_gx(static_cast<uint32_t>((N_pad + 31) / 32), 256u);
#endif
      if (!burst.emit(gemv_ki, gx, 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) &&
                               kp.push_ptr(exl3_cb_buf_.va, err) &&
                               kp.push_ptr(x_q8_va, err) &&
                               kp.push_ptr(x_d_va, err) &&
                               kp.push_ptr(yr_f32, err) &&
                               kp.push<int32_t>(N_pad, err) &&
                               kp.push<int32_t>(K_pad, err) &&
                               kp.push<int32_t>(b_bits, err);
                      }, err)) {
        return false;
      }
    } else if (M <= 16) {
      const GpuKernelInfo* w16_ki =
          (bi >= 0 && k_.exl3_b_wmma16_cb12i8[bi] != nullptr) ? k_.exl3_b_wmma16_cb12i8[bi]
                                                              : k_.exl3_wmma16_cb12i8;
      const uint32_t raw_gx = static_cast<uint32_t>((N_pad + 63) / 64);
      const uint32_t gy = static_cast<uint32_t>((M + 15) / 16);
      k_splits = choose_cb12i8_ksplits(raw_gx, gy);
      const uint32_t gx =
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
          raw_gx;
#else
          (k_splits > 1) ? raw_gx : exl3_balanced_persistent_gx(raw_gx, 256u);
#endif
      if (!burst.emit(w16_ki, gx, gy, static_cast<uint32_t>(k_splits), 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) &&
                               kp.push_ptr(exl3_cb_buf_.va, err) &&
                               kp.push_ptr(x_q8_va, err) &&
                               kp.push_ptr(x_d_va, err) &&
                               kp.push_ptr(yr_f32, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(N_pad, err) &&
                               kp.push<int32_t>(K_pad, err) &&
                               kp.push<int32_t>(b_bits, err);
                      }, err)) {
        return false;
      }
    } else if (M <= 32 && k_.exl3_wmma32_regb_cb12i8 != nullptr) {
      const GpuKernelInfo* w32_ki =
          (bi >= 0 && k_.exl3_b_wmma32_regb_cb12i8[bi] != nullptr) ? k_.exl3_b_wmma32_regb_cb12i8[bi]
                                                                   : k_.exl3_wmma32_regb_cb12i8;
      const uint32_t raw_gx = static_cast<uint32_t>((N_pad + 63) / 64);
      k_splits = choose_cb12i8_ksplits(raw_gx, 1u);
      const uint32_t gx =
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
          raw_gx;
#else
          (k_splits > 1) ? raw_gx : exl3_balanced_persistent_gx(raw_gx, 256u);
#endif
      if (!burst.emit(w32_ki, gx, 1, static_cast<uint32_t>(k_splits), 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) &&
                               kp.push_ptr(exl3_cb_buf_.va, err) &&
                               kp.push_ptr(x_q8_va, err) &&
                               kp.push_ptr(x_d_va, err) &&
                               kp.push_ptr(yr_f32, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(N_pad, err) &&
                               kp.push<int32_t>(K_pad, err) &&
                               kp.push<int32_t>(b_bits, err);
                      }, err)) {
        return false;
      }
    } else {
      const GpuKernelInfo* wr_ki =
          (bi >= 0 && k_.exl3_b_wmma64_regb_cb12i8[bi] != nullptr) ? k_.exl3_b_wmma64_regb_cb12i8[bi]
                                                                   : k_.exl3_wmma64_regb_cb12i8;
      const uint32_t gy = static_cast<uint32_t>((M + 63) / 64);
      const uint32_t raw_gx = static_cast<uint32_t>((N_pad + 63) / 64);
      k_splits = choose_cb12i8_ksplits(raw_gx, gy);
      const uint32_t gx =
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
          raw_gx;
#else
          (k_splits > 1) ? raw_gx : exl3_balanced_persistent_gx(raw_gx, std::max<uint32_t>(1u, 256u / gy));
#endif
      if (!burst.emit(wr_ki, gx, gy, static_cast<uint32_t>(k_splits), 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) &&
                               kp.push_ptr(exl3_cb_buf_.va, err) &&
                               kp.push_ptr(x_q8_va, err) &&
                               kp.push_ptr(x_d_va, err) &&
                               kp.push_ptr(yr_f32, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(N_pad, err) &&
                               kp.push<int32_t>(K_pad, err) &&
                               kp.push<int32_t>(b_bits, err);
                      }, err)) {
        return false;
      }
    }
    const uint32_t unrot_gx = static_cast<uint32_t>(((N_pad >> 7) + 7) / 8);
    return burst.emit(k_.exl3_unrot_y, unrot_gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(yr_f32, err) &&
                               kp.push_ptr(mat.svh_va, err) &&
                               kp.push_ptr(y_va, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(logical_N, err) &&
                               kp.push<int32_t>(N_pad, err) &&
                               kp.push<int32_t>(dst_col_off, err) &&
                               kp.push<int32_t>(dst_stride, err) &&
                               kp.push<int32_t>(add_res, err) &&
                               kp.push<int32_t>(k_splits, err);
                      }, err);
  }

  bool emit_exl3_linear_strided(
      GpuBurst& burst,
      const DevMatrix& mat,
      uint64_t x_f32_va,
      uint64_t y_va,
      int32_t M,
      int32_t dst_col_off,
      int32_t dst_stride,
      int32_t add_res,
      std::string& err) {
    if (use_exl3_cb12i8_for(mat)) {
      const int32_t K_pad = mat.cols;
      const int32_t logical_K = (mat.logical_cols > 0) ? mat.logical_cols : K_pad;
      const uint64_t x_q8 = exl3_scratch_buf_.va + exl3i8_x_q8_off_;
      const uint64_t x_d = exl3_scratch_buf_.va + exl3i8_x_d_off_;
      const uint64_t yr_f32 = exl3_scratch_buf_.va + exl3_y_rot_f32_off_;
      const uint32_t prep_gx = static_cast<uint32_t>(((K_pad >> 7) + 7) / 8);
      if (!burst.emit(k_.exl3i8_prep_x, prep_gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(x_f32_va, err) &&
                               kp.push_ptr(mat.suh_va, err) &&
                               kp.push_ptr(x_q8, err) &&
                               kp.push_ptr(x_d, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(logical_K, err) &&
                               kp.push<int32_t>(K_pad, err);
                      }, err)) {
        return false;
      }
      return emit_exl3_cb12i8_linear_prepared_strided(
          burst, mat, x_q8, x_d, yr_f32, y_va, M, dst_col_off, dst_stride, add_res, err);
    }
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
    const int32_t K_pad = mat.cols;
    const int32_t logical_K = (mat.logical_cols > 0) ? mat.logical_cols : K_pad;
    const int32_t l_bits = static_cast<int32_t>(mat.exl3_l_bits);
    const bool use_m1_l12 = (M == 1 && l_bits == 12 && k_.exl3_gemv_m1_l12 != nullptr);
    const uint64_t xr_f32 = (M == 1 && !use_m1_l12) ? (exl3_scratch_buf_.va + exl3_x_rot_f32_off_) : 0ull;
    const uint64_t xr_f16 = (M > 1 || use_m1_l12)   ? (exl3_scratch_buf_.va + exl3_x_rot_f16_off_) : 0ull;
    const uint64_t yr_f32 = exl3_scratch_buf_.va + exl3_y_rot_f32_off_;
    const uint32_t prep_gx = static_cast<uint32_t>(((K_pad >> 7) + 7) / 8);
    if (!burst.emit(k_.exl3_prep_x, prep_gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(x_f32_va, err) &&
                             kp.push_ptr(mat.suh_va, err) &&
                             kp.push_ptr(xr_f32, err) &&
                             kp.push_ptr(xr_f16, err) &&
                             kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(logical_K, err) &&
                             kp.push<int32_t>(K_pad, err);
                    }, err)) {
      return false;
    }
    return emit_exl3_linear_prepared_strided(
        burst, mat, xr_f32, xr_f16, yr_f32, y_va, M, dst_col_off, dst_stride, add_res, err);
#else
    (void)burst; (void)mat; (void)x_f32_va; (void)y_va; (void)M;
    (void)dst_col_off; (void)dst_stride; (void)add_res;
    err = "EXL3T16 kernels require Catalyst-AQL or Catalyst-CUDA";
    return false;
#endif
  }

  bool emit_exl3i8_linear_prepared_strided(
      GpuBurst& burst,
      const DevMatrix& mat,
      uint64_t x_q8_va,
      uint64_t x_d_va,
      uint64_t yr_f32,
      uint64_t y_va,
      int32_t M,
      int32_t dst_col_off,
      int32_t dst_stride,
      int32_t add_res,
      std::string& err) {
    const int32_t N_pad = mat.rows;
    const int32_t K_pad = mat.cols;
    const int32_t logical_N = (mat.logical_rows > 0) ? mat.logical_rows : N_pad;
    const int32_t b_bits = static_cast<int32_t>(mat.exl3_b_bits);
    const int32_t bi = (b_bits >= 4 && b_bits <= 8) ? (b_bits - 4) : -1;
    if (M == 1) {
      const GpuKernelInfo* gemv_ki =
          (bi >= 0 && k_.exl3i8_b_gemv_m1[bi] != nullptr) ? k_.exl3i8_b_gemv_m1[bi] : k_.exl3i8_gemv_m1;
      const uint32_t gx =
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
          static_cast<uint32_t>((N_pad + 31) / 32);
#else
          exl3_balanced_persistent_gx(static_cast<uint32_t>((N_pad + 31) / 32), 160u);
#endif
      if (!burst.emit(gemv_ki, gx, 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) &&
                               kp.push_ptr(x_q8_va, err) &&
                               kp.push_ptr(x_d_va, err) &&
                               kp.push_ptr(yr_f32, err) &&
                               kp.push<int32_t>(N_pad, err) &&
                               kp.push<int32_t>(K_pad, err) &&
                               kp.push<int32_t>(b_bits, err);
                      }, err)) {
        return false;
      }
    } else if (M <= 16) {
      const GpuKernelInfo* w16_ki =
          (bi >= 0 && k_.exl3i8_b_wmma16[bi] != nullptr) ? k_.exl3i8_b_wmma16[bi] : k_.exl3i8_wmma16;
      const uint32_t gx = static_cast<uint32_t>((N_pad + 63) / 64);
      if (!burst.emit(w16_ki, gx, static_cast<uint32_t>((M + 15) / 16), 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) &&
                               kp.push_ptr(x_q8_va, err) &&
                               kp.push_ptr(x_d_va, err) &&
                               kp.push_ptr(yr_f32, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(N_pad, err) &&
                               kp.push<int32_t>(K_pad, err) &&
                               kp.push<int32_t>(b_bits, err);
                      }, err)) {
        return false;
      }
    } else if (M <= 32 && k_.exl3i8_wmma32_regb != nullptr) {
      const GpuKernelInfo* w32_ki =
          (bi >= 0 && k_.exl3i8_b_wmma32_regb[bi] != nullptr) ? k_.exl3i8_b_wmma32_regb[bi]
                                                              : k_.exl3i8_wmma32_regb;
      const uint32_t gx = static_cast<uint32_t>((N_pad + 63) / 64);
      if (!burst.emit(w32_ki, gx, 1, 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) &&
                               kp.push_ptr(x_q8_va, err) &&
                               kp.push_ptr(x_d_va, err) &&
                               kp.push_ptr(yr_f32, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(N_pad, err) &&
                               kp.push<int32_t>(K_pad, err) &&
                               kp.push<int32_t>(b_bits, err);
                      }, err)) {
        return false;
      }
    } else {
      const GpuKernelInfo* wr_ki =
          (bi >= 0 && k_.exl3i8_b_wmma64_regb[bi] != nullptr) ? k_.exl3i8_b_wmma64_regb[bi]
                                                              : k_.exl3i8_wmma64_regb;
      const uint32_t gy = static_cast<uint32_t>((M + 63) / 64);
      const uint32_t gx = static_cast<uint32_t>((N_pad + 63) / 64);
      if (!burst.emit(wr_ki, gx, gy, 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) &&
                               kp.push_ptr(x_q8_va, err) &&
                               kp.push_ptr(x_d_va, err) &&
                               kp.push_ptr(yr_f32, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(N_pad, err) &&
                               kp.push<int32_t>(K_pad, err) &&
                               kp.push<int32_t>(b_bits, err);
                      }, err)) {
        return false;
      }
    }
    const uint32_t unrot_gx = static_cast<uint32_t>(((N_pad >> 7) + 7) / 8);
    return burst.emit(k_.exl3i8_unrot_y, unrot_gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(yr_f32, err) &&
                               kp.push_ptr(mat.svh_va, err) &&
                               kp.push_ptr(y_va, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(logical_N, err) &&
                               kp.push<int32_t>(N_pad, err) &&
                               kp.push<int32_t>(dst_col_off, err) &&
                               kp.push<int32_t>(dst_stride, err) &&
                               kp.push<int32_t>(add_res, err);
                      }, err);
  }

  bool emit_fitq2_linear_prepared_strided(
      GpuBurst& burst,
      const DevMatrix& mat,
      uint64_t x_q8_va,
      uint64_t x_ds_va,
      uint64_t split_tmp_va,
      uint64_t y_va,
      int32_t M,
      int32_t dst_col_off,
      int32_t dst_stride,
      int32_t add_res,
      std::string& err,
      bool use_iu4 = false) {
    const int32_t N = mat.rows;
    const int32_t logical_N = (mat.logical_rows > 0) ? mat.logical_rows : N;
    const int32_t K_pad = mat.cols;
    const int32_t cid = static_cast<int32_t>(mat.exl3_b_bits);
    if (M == 1) {
      const GpuKernelInfo* gk = k_.fitq2_gemv_m1;
      bool specialized = false;
      if (cid == 2 && k_.fitq2_t3_gemv_m1 != nullptr) { gk = k_.fitq2_t3_gemv_m1; specialized = true; }
      else if (cid == 3 && k_.fitq2_t3p5_gemv_m1 != nullptr) { gk = k_.fitq2_t3p5_gemv_m1; specialized = true; }
#if defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
      const uint32_t gx = static_cast<uint32_t>((logical_N + 31) / 32);
      const uint16_t gemv_bx = 128u;
      const bool push_cid = true;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      const uint32_t gx = static_cast<uint32_t>((logical_N + 15) / 16);
      const uint16_t gemv_bx = 128u;
      const bool push_cid = !specialized;
#else
      const uint32_t gx = static_cast<uint32_t>((logical_N + 31) / 32);
      const uint16_t gemv_bx = 256u;
      const bool push_cid = !specialized;
#endif
      return burst.emit(gk, gx, 1, 1, gemv_bx, 1, 1,
                        [&](GpuArgPacker& kp) {
                          bool ok = kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                    kp.push_ptr(x_q8_va, err) && kp.push_ptr(x_ds_va, err) &&
                                    kp.push_ptr(y_va, err) &&
                                    kp.push<int32_t>(logical_N, err) &&
                                    kp.push<int32_t>(K_pad, err) &&
                                    kp.push<int32_t>(dst_col_off, err);
                          if (push_cid) ok = ok && kp.push<int32_t>(cid, err);
                          return ok && kp.push<int32_t>(add_res, err);
                        }, err);
    }

#if defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    if (fitq2_ze_cur_iu4_ && M >= 128 && k_.fitq2_dpas32_iu4 != nullptr) {
      const bool use_iu4_m64 = (cid == 2 && k_.fitq2_t3_dpas64_iu4 != nullptr);
      const GpuKernelInfo* ik = use_iu4_m64
          ? k_.fitq2_t3_dpas64_iu4
          : ((cid == 2 && k_.fitq2_t3_dpas32_iu4 != nullptr)
                 ? k_.fitq2_t3_dpas32_iu4
                 : ((cid == 3 && k_.fitq2_t3p5_dpas32_iu4 != nullptr)
                        ? k_.fitq2_t3p5_dpas32_iu4
                        : k_.fitq2_dpas32_iu4));
      const int32_t m_tile_iu4 = use_iu4_m64 ? 64 : 32;
      const uint32_t gx_iu4 = static_cast<uint32_t>((logical_N + 63) / 64);
      const uint32_t gy_iu4 = static_cast<uint32_t>((M + m_tile_iu4 - 1) / m_tile_iu4);
      return burst.emit(ik, gx_iu4, gy_iu4, 1, 64, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                 kp.push_ptr(x_q8_va, err) && kp.push_ptr(x_ds_va, err) &&
                                 kp.push_ptr(y_va, err) &&
                                 kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(logical_N, err) &&
                                 kp.push<int32_t>(K_pad, err) &&
                                 kp.push<int32_t>(dst_col_off, err) &&
                                 kp.push<int32_t>(dst_stride, err) &&
                                 kp.push<int32_t>(cid, err) &&
                                 kp.push<int32_t>(add_res, err);
                        }, err);
    }
#endif
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    const bool use_iu4_m128 = (use_iu4 && M >= 128 && k_.fitq2_wmma128_iu4 != nullptr);
    const bool use_m128x64 = (!use_iu4_m128 && M >= 128 && k_.fitq2_wmma128x64_prefill != nullptr);
    const bool use_m128 = (!use_iu4_m128 && !use_m128x64 && M >= 64 && k_.fitq2_wmma128_prefill != nullptr);
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    const bool use_iu4_m128 = (use_iu4 && M >= 128 && k_.fitq2_wmma128_iu4 != nullptr);
    const bool use_m128x64 = false;
    const bool use_m128 = (!use_iu4_m128 && M >= 128 && k_.fitq2_wmma128_prefill != nullptr);
#else
    (void)use_iu4;
    const bool use_iu4_m128 = false;
    const bool use_m128x64 = false;
    const bool use_m128 = (M >= 128 && k_.fitq2_wmma128_prefill != nullptr);
#endif
    const bool use_m32 = (M > 16 && M <= 32 && k_.fitq2_wmma32_regb != nullptr);
    const bool use_m16 = (M <= 16);
    const GpuKernelInfo* wk = use_iu4_m128
        ? k_.fitq2_wmma128_iu4
        : (use_m128x64
            ? k_.fitq2_wmma128x64_prefill
            : (use_m128 ? k_.fitq2_wmma128_prefill
                        : (use_m16 ? k_.fitq2_wmma16 : (use_m32 ? k_.fitq2_wmma32_regb : k_.fitq2_wmma64_regb))));
    if (use_iu4_m128) {
      if (cid == 2 && k_.fitq2_t3_wmma128_iu4 != nullptr) wk = k_.fitq2_t3_wmma128_iu4;
      else if (cid == 3 && k_.fitq2_t3p5_wmma128_iu4 != nullptr) wk = k_.fitq2_t3p5_wmma128_iu4;
    } else if (use_m128x64) {
      if (cid == 2 && k_.fitq2_t3_wmma128x64_prefill != nullptr) wk = k_.fitq2_t3_wmma128x64_prefill;
      else if (cid == 3 && k_.fitq2_t3p5_wmma128x64_prefill != nullptr) wk = k_.fitq2_t3p5_wmma128x64_prefill;
    } else if (use_m128) {
      if (cid == 2 && k_.fitq2_t3_wmma128_prefill != nullptr) wk = k_.fitq2_t3_wmma128_prefill;
      else if (cid == 3 && k_.fitq2_t3p5_wmma128_prefill != nullptr) wk = k_.fitq2_t3p5_wmma128_prefill;
    } else if (use_m16) {
      if (cid == 2 && k_.fitq2_t3_wmma16 != nullptr) wk = k_.fitq2_t3_wmma16;
      else if (cid == 3 && k_.fitq2_t3p5_wmma16 != nullptr) wk = k_.fitq2_t3p5_wmma16;
    } else if (use_m32) {
      if (cid == 2 && k_.fitq2_t3_wmma32_regb != nullptr) wk = k_.fitq2_t3_wmma32_regb;
      else if (cid == 3 && k_.fitq2_t3p5_wmma32_regb != nullptr) wk = k_.fitq2_t3p5_wmma32_regb;
    } else {
      if (cid == 2 && k_.fitq2_t3_wmma64_regb != nullptr) wk = k_.fitq2_t3_wmma64_regb;
      else if (cid == 3 && k_.fitq2_t3p5_wmma64_regb != nullptr) wk = k_.fitq2_t3p5_wmma64_regb;
    }
#if defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    const int32_t m_tile = use_m16 ? 16 : 32;
    const uint16_t wmma_bx = use_m16 ? 128u : 64u;
    const uint32_t raw_gx = static_cast<uint32_t>((logical_N + 15) / 16);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    const int32_t m_tile = use_m16 ? 16 : 32;
    const uint16_t wmma_bx = use_m16 ? 128u : 256u;
    const uint32_t raw_gx = static_cast<uint32_t>((logical_N + 63) / 64);
#else
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    const int32_t m_tile = (use_iu4_m128 || use_m128x64) ? 128 : (use_m128 ? 64 : (use_m16 ? 16 : (use_m32 ? 32 : 64)));
    const uint16_t wmma_bx = use_iu4_m128 ? 512u : ((use_m128x64 || use_m128) ? 256u : 128u);
    const uint32_t raw_gx = (use_iu4_m128 || use_m128)
        ? static_cast<uint32_t>((logical_N + 127) / 128)
        : static_cast<uint32_t>((logical_N + 63) / 64);
#else
    const int32_t m_tile = (use_iu4_m128 || use_m128) ? 128 : (use_m16 ? 16 : (use_m32 ? 32 : 64));
    const uint16_t wmma_bx = (use_iu4_m128 || use_m128) ? 256u : 128u;
    const uint32_t raw_gx = (use_iu4_m128 || use_m128)
        ? static_cast<uint32_t>((logical_N + 127) / 128)
        : static_cast<uint32_t>((logical_N + 63) / 64);
#endif
#endif
    const uint32_t gy = static_cast<uint32_t>((M + m_tile - 1) / m_tile);
    auto choose_fitq2_ksplits = [&]() -> int32_t {
#if defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
      return 1;
#else
      if (k_.fitq2_reduce_splitk == nullptr || gy != 1u || raw_gx > 128u ||
          split_tmp_va != (exl3_scratch_buf_.va + exl3_y_rot_f32_off_)) {
        return 1;
      }
      const int32_t n_ksup = K_pad >> 7;
      int32_t ks = (n_ksup >= 96) ? 3 : ((n_ksup >= 32) ? 2 : 1);
      const size_t avail = (exl3_scratch_buf_.size > exl3_y_rot_f32_off_)
                               ? (exl3_scratch_buf_.size - exl3_y_rot_f32_off_)
                               : 0u;
      const size_t slice_b =
          static_cast<size_t>(M) * static_cast<size_t>(logical_N) * sizeof(float);
      while (ks > 1 && static_cast<size_t>(ks) * slice_b > avail) --ks;
      return ks;
#endif
    };
    const int32_t k_splits = choose_fitq2_ksplits();
#if (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL) || \
    (defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE)
    const uint32_t gx = raw_gx;
#else
    const uint32_t gx = (k_splits > 1) ? raw_gx : exl3_balanced_persistent_gx(raw_gx, 160u);
#endif
    const uint64_t dst_va = (k_splits > 1) ? split_tmp_va : y_va;
    if (!burst.emit(wk, gx, gy, static_cast<uint32_t>(k_splits), wmma_bx, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                             kp.push_ptr(x_q8_va, err) && kp.push_ptr(x_ds_va, err) &&
                             kp.push_ptr(dst_va, err) &&
                             kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(logical_N, err) &&
                             kp.push<int32_t>(K_pad, err) &&
                             kp.push<int32_t>(dst_col_off, err) &&
                             kp.push<int32_t>(dst_stride, err) &&
                             kp.push<int32_t>(cid, err) &&
                             kp.push<int32_t>(add_res, err);
                    }, err)) {
      return false;
    }
    if (k_splits > 1) {
      return burst.emit(k_.fitq2_reduce_splitk,
                        static_cast<uint32_t>((logical_N + 255) / 256),
                        static_cast<uint32_t>(M), 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(split_tmp_va, err) &&
                                 kp.push_ptr(mat.sc_va, err) &&
                                 kp.push_ptr(y_va, err) &&
                                 kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(logical_N, err) &&
                                 kp.push<int32_t>(dst_col_off, err) &&
                                 kp.push<int32_t>(dst_stride, err) &&
                                 kp.push<int32_t>(k_splits, err) &&
                                 kp.push<int32_t>(add_res, err);
                        }, err);
    }
    return true;
  }

  bool emit_fitq2_linear_strided(
      GpuBurst& burst,
      const DevMatrix& mat,
      uint64_t x_f32_va,
      uint64_t y_va,
      int32_t M,
      int32_t dst_col_off,
      int32_t dst_stride,
      int32_t add_res,
      std::string& err) {
    const int32_t K_pad = mat.cols;
    const int32_t logical_K = (mat.logical_cols > 0) ? mat.logical_cols : K_pad;
    const uint64_t x_q8 = exl3_scratch_buf_.va + exl3i8_x_q8_off_;
    const uint64_t x_ds = exl3_scratch_buf_.va + exl3i8_x_d_off_;
    const uint64_t split_tmp = exl3_scratch_buf_.va + exl3_y_rot_f32_off_;
    const uint32_t prep_gx = static_cast<uint32_t>(((K_pad >> 7) + 7) / 8);
#if defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    constexpr uint16_t kFitq2PrepBx = 128u;
    if (fitq2_ze_cur_iu4_ && M >= 128 && k_.fitq2_prep_x_s4 != nullptr) {
      const float clip = (opts_.prefill_iu4_clip > 0.0f) ? opts_.prefill_iu4_clip : 0.90f;
      if (!burst.emit(k_.fitq2_prep_x_s4, prep_gx, static_cast<uint32_t>(M), 1, kFitq2PrepBx, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(x_f32_va, err) &&
                               kp.push_ptr(mat.suh_va, err) &&
                               kp.push_ptr(x_q8, err) &&
                               kp.push_ptr(x_ds, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(logical_K, err) &&
                               kp.push<int32_t>(K_pad, err) &&
                               kp.push<float>(clip, err);
                      }, err)) {
        return false;
      }
      return emit_fitq2_linear_prepared_strided(
          burst, mat, x_q8, x_ds, split_tmp, y_va, M, dst_col_off, dst_stride, add_res, err);
    }
#else
    constexpr uint16_t kFitq2PrepBx = 256u;
#endif
    if (!burst.emit(k_.fitq2_prep_x, prep_gx, static_cast<uint32_t>(M), 1, kFitq2PrepBx, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(x_f32_va, err) &&
                             kp.push_ptr(mat.suh_va, err) &&
                             kp.push_ptr(x_q8, err) &&
                             kp.push_ptr(x_ds, err) &&
                             kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(logical_K, err) &&
                             kp.push<int32_t>(K_pad, err);
                    }, err)) {
      return false;
    }
    return emit_fitq2_linear_prepared_strided(
        burst, mat, x_q8, x_ds, split_tmp, y_va, M, dst_col_off, dst_stride, add_res, err);
  }

  bool emit_exl3i8_linear_strided(
      GpuBurst& burst,
      const DevMatrix& mat,
      uint64_t x_f32_va,
      uint64_t y_va,
      int32_t M,
      int32_t dst_col_off,
      int32_t dst_stride,
      int32_t add_res,
      std::string& err) {
    const int32_t K_pad = mat.cols;
    const int32_t logical_K = (mat.logical_cols > 0) ? mat.logical_cols : K_pad;
    const uint64_t x_q8 = exl3_scratch_buf_.va + exl3i8_x_q8_off_;
    const uint64_t x_d = exl3_scratch_buf_.va + exl3i8_x_d_off_;
    const uint64_t yr_f32 = exl3_scratch_buf_.va + exl3_y_rot_f32_off_;
    const uint32_t prep_gx = static_cast<uint32_t>(((K_pad >> 7) + 7) / 8);
    if (!burst.emit(k_.exl3i8_prep_x, prep_gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(x_f32_va, err) &&
                             kp.push_ptr(mat.suh_va, err) &&
                             kp.push_ptr(x_q8, err) &&
                             kp.push_ptr(x_d, err) &&
                             kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(logical_K, err) &&
                             kp.push<int32_t>(K_pad, err);
                    }, err)) {
      return false;
    }
    return emit_exl3i8_linear_prepared_strided(
        burst, mat, x_q8, x_d, yr_f32, y_va, M, dst_col_off, dst_stride, add_res, err);
  }

  bool emit_mixa_proj_pair_strided(
      GpuBurst& burst,
      const DevMatrix& mat0,
      const DevMatrix& mat1,
      uint64_t x_f32_va,
      uint64_t x_f16_va,
      uint64_t x_bf16_va,
      uint64_t x_qs_va,
      uint64_t x_qd_va,
      uint64_t y_va,
      int32_t M,
      int32_t dst_col_off0,
      int32_t dst_col_off1,
      int32_t dst_stride,
      std::string& err,
      bool fitq2_prequant_ready = false,
      bool fitq2_use_iu4 = false,
      float fitq2_iu4_clip = 0.90f) {
    const bool fitq2_pair_ok =
        mat0.kind == DevMatKind::Fitq2 && mat1.kind == DevMatKind::Fitq2 &&
        mat0.cols == mat1.cols && mat0.logical_cols == mat1.logical_cols &&
        mat0.suh_va == mat1.suh_va && k_.fitq2_prep_x != nullptr;
    if (fitq2_pair_ok) {
      const int32_t K_pad = mat0.cols;
      const int32_t logical_K = (mat0.logical_cols > 0) ? mat0.logical_cols : K_pad;
      const int32_t N0 = (mat0.logical_rows > 0) ? mat0.logical_rows : mat0.rows;
      const int32_t N1 = (mat1.logical_rows > 0) ? mat1.logical_rows : mat1.rows;
      const int32_t cid0 = static_cast<int32_t>(mat0.exl3_b_bits);
      const int32_t cid1 = static_cast<int32_t>(mat1.exl3_b_bits);
      const uint64_t x_q8 = exl3_scratch_buf_.va + exl3i8_x_q8_off_;
      const uint64_t x_ds = exl3_scratch_buf_.va + exl3i8_x_d_off_;
      const uint64_t split_tmp = exl3_scratch_buf_.va + exl3_y_rot_f32_off_;
      const uint32_t prep_gx = static_cast<uint32_t>(((K_pad >> 7) + 7) / 8);
#if defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
      constexpr uint16_t kFitq2PairPrepBx = 128u;
      constexpr uint16_t kFitq2PairGemvBx = 128u;
      constexpr uint16_t kFitq2PairWmmaBx = 64u;
      if (fitq2_ze_cur_iu4_ && M >= 128 && k_.fitq2_prep_x_s4 != nullptr) {
        const float clip = (opts_.prefill_iu4_clip > 0.0f) ? opts_.prefill_iu4_clip : 0.90f;
        if (!fitq2_prequant_ready &&
            !burst.emit(k_.fitq2_prep_x_s4, prep_gx, static_cast<uint32_t>(M), 1, kFitq2PairPrepBx, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(x_f32_va, err) &&
                                 kp.push_ptr(mat0.suh_va, err) &&
                                 kp.push_ptr(x_q8, err) &&
                                 kp.push_ptr(x_ds, err) &&
                                 kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(logical_K, err) &&
                                 kp.push<int32_t>(K_pad, err) &&
                                 kp.push<float>(clip, err);
                        }, err)) {
          return false;
        }
        return emit_fitq2_linear_prepared_strided(burst, mat0, x_q8, x_ds, split_tmp, y_va, M, dst_col_off0, dst_stride, 0, err) &&
               emit_fitq2_linear_prepared_strided(burst, mat1, x_q8, x_ds, split_tmp, y_va, M, dst_col_off1, dst_stride, 0, err);
      }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      constexpr uint16_t kFitq2PairPrepBx = 256u;
      constexpr uint16_t kFitq2PairGemvBx = 128u;
#else
      constexpr uint16_t kFitq2PairPrepBx = 256u;
      constexpr uint16_t kFitq2PairGemvBx = 256u;
      constexpr uint16_t kFitq2PairWmmaBx = 128u;
#endif
      const bool use_s4_pair = fitq2_use_iu4 && M >= 128 &&
                               k_.fitq2_prep_x_s4 != nullptr &&
                               k_.fitq2_wmma128_iu4 != nullptr;
      if (!fitq2_prequant_ready &&
          !burst.emit(use_s4_pair ? k_.fitq2_prep_x_s4 : k_.fitq2_prep_x,
                      prep_gx, static_cast<uint32_t>(M), 1, kFitq2PairPrepBx, 1, 1,
                      [&](GpuArgPacker& kp) {
                        bool ok = kp.push_ptr(x_f32_va, err) &&
                                  kp.push_ptr(mat0.suh_va, err) &&
                                  kp.push_ptr(x_q8, err) &&
                                  kp.push_ptr(x_ds, err) &&
                                  kp.push<int32_t>(M, err) &&
                                  kp.push<int32_t>(logical_K, err) &&
                                  kp.push<int32_t>(K_pad, err);
                        if (use_s4_pair) ok = ok && kp.push<float>(fitq2_iu4_clip, err);
                        return ok;
                      }, err)) {
        return false;
      }
      if (M == 1 && k_.fitq2_gemv_m1_pair != nullptr) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
        const uint32_t gx = static_cast<uint32_t>((N0 + 15) / 16 + (N1 + 15) / 16);
#else
        const uint32_t gx = static_cast<uint32_t>((N0 + 31) / 32 + (N1 + 31) / 32);
#endif
        return burst.emit(k_.fitq2_gemv_m1_pair, gx, 1, 1, kFitq2PairGemvBx, 1, 1,
                          [&](GpuArgPacker& kp) {
                            return kp.push_ptr(mat0.va, err) && kp.push_ptr(mat0.sc_va, err) &&
                                   kp.push_ptr(mat1.va, err) && kp.push_ptr(mat1.sc_va, err) &&
                                   kp.push_ptr(x_q8, err) && kp.push_ptr(x_ds, err) &&
                                   kp.push_ptr(y_va, err) &&
                                   kp.push<int32_t>(N0, err) && kp.push<int32_t>(N1, err) &&
                                   kp.push<int32_t>(K_pad, err) &&
                                   kp.push<int32_t>(dst_col_off0, err) && kp.push<int32_t>(dst_col_off1, err) &&
                                   kp.push<int32_t>(cid0, err) && kp.push<int32_t>(cid1, err);
                          }, err);
      }
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      if (M > 1 && !use_s4_pair && !(M >= 64 && k_.fitq2_wmma128_prefill != nullptr)) {
#else
      if (M > 1 && !use_s4_pair && !(M >= 128 && k_.fitq2_wmma128_prefill != nullptr)) {
#endif
        const bool both_t3 = (cid0 == 2 && cid1 == 2);
        const GpuKernelInfo* pk = nullptr;
        if (M <= 16) {
          pk = (both_t3 && k_.fitq2_t3_wmma16_pair != nullptr) ? k_.fitq2_t3_wmma16_pair
                                                               : k_.fitq2_wmma16_pair;
        } else if (M <= 32 && k_.fitq2_wmma32_regb_pair != nullptr) {
          pk = (both_t3 && k_.fitq2_t3_wmma32_regb_pair != nullptr) ? k_.fitq2_t3_wmma32_regb_pair
                                                                    : k_.fitq2_wmma32_regb_pair;
        } else {
          pk = (both_t3 && k_.fitq2_t3_wmma64_regb_pair != nullptr) ? k_.fitq2_t3_wmma64_regb_pair
                                                                    : k_.fitq2_wmma64_regb_pair;
        }
        if (pk != nullptr) {
#if defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
          const int32_t mt = (M <= 16) ? 16 : 32;
          const uint32_t gx = static_cast<uint32_t>((N0 + 15) / 16 + (N1 + 15) / 16);
          const uint16_t pair_bx = (M <= 16) ? 128u : 64u;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
          const int32_t mt = (M <= 16) ? 16 : 32;
          const uint32_t gx = static_cast<uint32_t>((N0 + 63) / 64 + (N1 + 63) / 64);
          const uint16_t pair_bx = (M <= 16) ? 128u : 256u;
#else
          const int32_t mt = (M <= 16) ? 16 : ((M <= 32 && k_.fitq2_wmma32_regb_pair != nullptr) ? 32 : 64);
          const uint32_t gx = static_cast<uint32_t>((N0 + 63) / 64 + (N1 + 63) / 64);
          const uint16_t pair_bx = kFitq2PairWmmaBx;
#endif
          return burst.emit(pk, gx, static_cast<uint32_t>((M + mt - 1) / mt), 1, pair_bx, 1, 1,
                            [&](GpuArgPacker& kp) {
                              return kp.push_ptr(mat0.va, err) && kp.push_ptr(mat0.sc_va, err) &&
                                     kp.push_ptr(mat1.va, err) && kp.push_ptr(mat1.sc_va, err) &&
                                     kp.push_ptr(x_q8, err) && kp.push_ptr(x_ds, err) &&
                                     kp.push_ptr(y_va, err) &&
                                     kp.push<int32_t>(M, err) &&
                                     kp.push<int32_t>(N0, err) && kp.push<int32_t>(N1, err) &&
                                     kp.push<int32_t>(K_pad, err) &&
                                     kp.push<int32_t>(dst_col_off0, err) && kp.push<int32_t>(dst_col_off1, err) &&
                                     kp.push<int32_t>(dst_stride, err) &&
                                     kp.push<int32_t>(cid0, err) && kp.push<int32_t>(cid1, err);
                            }, err);
        }
      }
      return emit_fitq2_linear_prepared_strided(burst, mat0, x_q8, x_ds, split_tmp, y_va, M, dst_col_off0, dst_stride, 0, err, use_s4_pair) &&
             emit_fitq2_linear_prepared_strided(burst, mat1, x_q8, x_ds, split_tmp, y_va, M, dst_col_off1, dst_stride, 0, err, use_s4_pair);
    }

    const bool i8_pair_ok =
        mat0.kind == DevMatKind::Exl3I8 && mat1.kind == DevMatKind::Exl3I8 &&
        mat0.cols == mat1.cols && mat0.logical_cols == mat1.logical_cols &&
        k_.exl3i8_prep_x_pair != nullptr && k_.exl3i8_unrot_y_pair != nullptr &&
        ((M == 1 && k_.exl3i8_gemv_m1_pair != nullptr) ||
         (M > 1 && M <= 16 && k_.exl3i8_wmma16_pair != nullptr) ||
         (M > 16 && k_.exl3i8_wmma64_regb_pair != nullptr));
    if (i8_pair_ok) {
      const int32_t K_pad = mat0.cols;
      const int32_t logical_K = (mat0.logical_cols > 0) ? mat0.logical_cols : K_pad;
      const int32_t N_pad0 = mat0.rows;
      const int32_t N_pad1 = mat1.rows;
      const int32_t logical_N0 = (mat0.logical_rows > 0) ? mat0.logical_rows : N_pad0;
      const int32_t logical_N1 = (mat1.logical_rows > 0) ? mat1.logical_rows : N_pad1;
      const int32_t b_bits0 = static_cast<int32_t>(mat0.exl3_b_bits);
      const int32_t b_bits1 = static_cast<int32_t>(mat1.exl3_b_bits);
      const bool same_suh = (mat0.suh_va == mat1.suh_va);
      const uint64_t xq0 = exl3_scratch_buf_.va + exl3i8_x_q8_off_;
      const uint64_t xd0 = exl3_scratch_buf_.va + exl3i8_x_d_off_;
      const uint64_t xq1_arg = same_suh ? 0ull : (exl3_scratch_buf_.va + exl3i8_x_q8_1_off_);
      const uint64_t xd1_arg = same_suh ? 0ull : (exl3_scratch_buf_.va + exl3i8_x_d_1_off_);
      const uint64_t xq1_use = same_suh ? xq0 : xq1_arg;
      const uint64_t xd1_use = same_suh ? xd0 : xd1_arg;
      const uint64_t yr0 = exl3_scratch_buf_.va + exl3_y_rot_f32_off_;
      const uint64_t yr1 = exl3_scratch_buf_.va + exl3_y_rot_f32_1_off_;
      const uint32_t prep_gx = static_cast<uint32_t>(((K_pad >> 7) + 7) / 8);
      if (!burst.emit(k_.exl3i8_prep_x_pair, prep_gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(x_f32_va, err) &&
                               kp.push_ptr(mat0.suh_va, err) &&
                               kp.push_ptr(mat1.suh_va, err) &&
                               kp.push_ptr(xq0, err) && kp.push_ptr(xd0, err) &&
                               kp.push_ptr(xq1_arg, err) && kp.push_ptr(xd1_arg, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(logical_K, err) &&
                               kp.push<int32_t>(K_pad, err);
                      }, err)) {
        return false;
      }
      if (M == 1) {
        const uint32_t raw_gx = static_cast<uint32_t>((N_pad0 + 31) / 32 + (N_pad1 + 31) / 32);
        const uint32_t gx = exl3_balanced_persistent_gx(raw_gx, 160u);
        if (!burst.emit(k_.exl3i8_gemv_m1_pair, gx, 1, 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat0.va, err) && kp.push_ptr(mat1.va, err) &&
                                 kp.push_ptr(xq0, err) && kp.push_ptr(xd0, err) &&
                                 kp.push_ptr(xq1_use, err) && kp.push_ptr(xd1_use, err) &&
                                 kp.push_ptr(yr0, err) && kp.push_ptr(yr1, err) &&
                                 kp.push<int32_t>(N_pad0, err) && kp.push<int32_t>(N_pad1, err) &&
                                 kp.push<int32_t>(K_pad, err) &&
                                 kp.push<int32_t>(b_bits0, err) && kp.push<int32_t>(b_bits1, err);
                        }, err)) {
          return false;
        }
      } else if (M <= 16) {
        const uint32_t gx = static_cast<uint32_t>((N_pad0 + 63) / 64 + (N_pad1 + 63) / 64);
        if (!burst.emit(k_.exl3i8_wmma16_pair, gx, static_cast<uint32_t>((M + 15) / 16), 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat0.va, err) && kp.push_ptr(mat1.va, err) &&
                                 kp.push_ptr(xq0, err) && kp.push_ptr(xd0, err) &&
                                 kp.push_ptr(xq1_use, err) && kp.push_ptr(xd1_use, err) &&
                                 kp.push_ptr(yr0, err) && kp.push_ptr(yr1, err) &&
                                 kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(N_pad0, err) && kp.push<int32_t>(N_pad1, err) &&
                                 kp.push<int32_t>(K_pad, err) &&
                                 kp.push<int32_t>(b_bits0, err) && kp.push<int32_t>(b_bits1, err);
                        }, err)) {
          return false;
        }
      } else if (M <= 32 && k_.exl3i8_wmma32_regb_pair != nullptr) {
        const uint32_t gx = static_cast<uint32_t>((N_pad0 + 63) / 64 + (N_pad1 + 63) / 64);
        if (!burst.emit(k_.exl3i8_wmma32_regb_pair, gx, 1, 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat0.va, err) && kp.push_ptr(mat1.va, err) &&
                                 kp.push_ptr(xq0, err) && kp.push_ptr(xd0, err) &&
                                 kp.push_ptr(xq1_use, err) && kp.push_ptr(xd1_use, err) &&
                                 kp.push_ptr(yr0, err) && kp.push_ptr(yr1, err) &&
                                 kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(N_pad0, err) && kp.push<int32_t>(N_pad1, err) &&
                                 kp.push<int32_t>(K_pad, err) &&
                                 kp.push<int32_t>(b_bits0, err) && kp.push<int32_t>(b_bits1, err);
                        }, err)) {
          return false;
        }
      } else {
        const uint32_t gy = static_cast<uint32_t>((M + 63) / 64);
        const uint32_t gx = static_cast<uint32_t>((N_pad0 + 63) / 64 + (N_pad1 + 63) / 64);
        if (!burst.emit(k_.exl3i8_wmma64_regb_pair, gx, gy, 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat0.va, err) && kp.push_ptr(mat1.va, err) &&
                                 kp.push_ptr(xq0, err) && kp.push_ptr(xd0, err) &&
                                 kp.push_ptr(xq1_use, err) && kp.push_ptr(xd1_use, err) &&
                                 kp.push_ptr(yr0, err) && kp.push_ptr(yr1, err) &&
                                 kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(N_pad0, err) && kp.push<int32_t>(N_pad1, err) &&
                                 kp.push<int32_t>(K_pad, err) &&
                                 kp.push<int32_t>(b_bits0, err) && kp.push<int32_t>(b_bits1, err);
                        }, err)) {
          return false;
        }
      }
      const uint32_t unrot_gx =
          std::max(static_cast<uint32_t>(((N_pad0 >> 7) + 7) / 8),
                   static_cast<uint32_t>(((N_pad1 >> 7) + 7) / 8));
      return burst.emit(k_.exl3i8_unrot_y_pair, unrot_gx, static_cast<uint32_t>(M), 2, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(yr0, err) && kp.push_ptr(yr1, err) &&
                                 kp.push_ptr(mat0.svh_va, err) && kp.push_ptr(mat1.svh_va, err) &&
                                 kp.push_ptr(y_va, err) &&
                                 kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(logical_N0, err) && kp.push<int32_t>(N_pad0, err) &&
                                 kp.push<int32_t>(dst_col_off0, err) &&
                                 kp.push<int32_t>(logical_N1, err) && kp.push<int32_t>(N_pad1, err) &&
                                 kp.push<int32_t>(dst_col_off1, err) &&
                                 kp.push<int32_t>(dst_stride, err) &&
                                 kp.push<int32_t>(0, err);
                        }, err);
    }
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
    const bool cb12i8_pair_ok =
        use_exl3_cb12i8_for(mat0) && use_exl3_cb12i8_for(mat1) &&
        mat0.cols == mat1.cols && mat0.logical_cols == mat1.logical_cols &&
        k_.exl3i8_prep_x_pair != nullptr && k_.exl3_unrot_y_pair != nullptr &&
        ((M == 1 && k_.exl3_gemv_m1_cb12i8_pair != nullptr) ||
         (M > 1 && M <= 16 && k_.exl3_wmma16_cb12i8_pair != nullptr) ||
         (M > 16 && k_.exl3_wmma64_regb_cb12i8_pair != nullptr));
    if (cb12i8_pair_ok) {
      const int32_t K_pad = mat0.cols;
      const int32_t logical_K = (mat0.logical_cols > 0) ? mat0.logical_cols : K_pad;
      const int32_t N_pad0 = mat0.rows;
      const int32_t N_pad1 = mat1.rows;
      const int32_t logical_N0 = (mat0.logical_rows > 0) ? mat0.logical_rows : N_pad0;
      const int32_t logical_N1 = (mat1.logical_rows > 0) ? mat1.logical_rows : N_pad1;
      const int32_t b_bits0 = static_cast<int32_t>(mat0.exl3_b_bits);
      const int32_t b_bits1 = static_cast<int32_t>(mat1.exl3_b_bits);
      const bool same_suh = (mat0.suh_va == mat1.suh_va);
      const uint64_t xq0 = exl3_scratch_buf_.va + exl3i8_x_q8_off_;
      const uint64_t xd0 = exl3_scratch_buf_.va + exl3i8_x_d_off_;
      const uint64_t xq1_arg = same_suh ? 0ull : (exl3_scratch_buf_.va + exl3i8_x_q8_1_off_);
      const uint64_t xd1_arg = same_suh ? 0ull : (exl3_scratch_buf_.va + exl3i8_x_d_1_off_);
      const uint64_t xq1_use = same_suh ? xq0 : xq1_arg;
      const uint64_t xd1_use = same_suh ? xd0 : xd1_arg;
      const uint64_t yr0 = exl3_scratch_buf_.va + exl3_y_rot_f32_off_;
      const uint64_t yr1 = exl3_scratch_buf_.va + exl3_y_rot_f32_1_off_;
      const uint32_t prep_gx = static_cast<uint32_t>(((K_pad >> 7) + 7) / 8);
      if (!burst.emit(k_.exl3i8_prep_x_pair, prep_gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(x_f32_va, err) &&
                               kp.push_ptr(mat0.suh_va, err) &&
                               kp.push_ptr(mat1.suh_va, err) &&
                               kp.push_ptr(xq0, err) && kp.push_ptr(xd0, err) &&
                               kp.push_ptr(xq1_arg, err) && kp.push_ptr(xd1_arg, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(logical_K, err) &&
                               kp.push<int32_t>(K_pad, err);
                      }, err)) {
        return false;
      }
      if (M == 1) {
        const uint32_t raw_gx = static_cast<uint32_t>((N_pad0 + 31) / 32 + (N_pad1 + 31) / 32);
        const uint32_t gx = exl3_balanced_persistent_gx(raw_gx, 256u);
        if (!burst.emit(k_.exl3_gemv_m1_cb12i8_pair, gx, 1, 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat0.va, err) && kp.push_ptr(mat1.va, err) &&
                                 kp.push_ptr(exl3_cb_buf_.va, err) &&
                                 kp.push_ptr(xq0, err) && kp.push_ptr(xd0, err) &&
                                 kp.push_ptr(xq1_use, err) && kp.push_ptr(xd1_use, err) &&
                                 kp.push_ptr(yr0, err) && kp.push_ptr(yr1, err) &&
                                 kp.push<int32_t>(N_pad0, err) && kp.push<int32_t>(N_pad1, err) &&
                                 kp.push<int32_t>(K_pad, err) &&
                                 kp.push<int32_t>(b_bits0, err) && kp.push<int32_t>(b_bits1, err);
                        }, err)) {
          return false;
        }
      } else if (M <= 16) {
        const uint32_t gx = static_cast<uint32_t>((N_pad0 + 63) / 64 + (N_pad1 + 63) / 64);
        if (!burst.emit(k_.exl3_wmma16_cb12i8_pair, gx, static_cast<uint32_t>((M + 15) / 16), 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat0.va, err) && kp.push_ptr(mat1.va, err) &&
                                 kp.push_ptr(exl3_cb_buf_.va, err) &&
                                 kp.push_ptr(xq0, err) && kp.push_ptr(xd0, err) &&
                                 kp.push_ptr(xq1_use, err) && kp.push_ptr(xd1_use, err) &&
                                 kp.push_ptr(yr0, err) && kp.push_ptr(yr1, err) &&
                                 kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(N_pad0, err) && kp.push<int32_t>(N_pad1, err) &&
                                 kp.push<int32_t>(K_pad, err) &&
                                 kp.push<int32_t>(b_bits0, err) && kp.push<int32_t>(b_bits1, err);
                        }, err)) {
          return false;
        }
      } else if (M <= 32 && k_.exl3_wmma32_regb_cb12i8_pair != nullptr) {
        const uint32_t gx = static_cast<uint32_t>((N_pad0 + 63) / 64 + (N_pad1 + 63) / 64);
        if (!burst.emit(k_.exl3_wmma32_regb_cb12i8_pair, gx, 1, 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat0.va, err) && kp.push_ptr(mat1.va, err) &&
                                 kp.push_ptr(exl3_cb_buf_.va, err) &&
                                 kp.push_ptr(xq0, err) && kp.push_ptr(xd0, err) &&
                                 kp.push_ptr(xq1_use, err) && kp.push_ptr(xd1_use, err) &&
                                 kp.push_ptr(yr0, err) && kp.push_ptr(yr1, err) &&
                                 kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(N_pad0, err) && kp.push<int32_t>(N_pad1, err) &&
                                 kp.push<int32_t>(K_pad, err) &&
                                 kp.push<int32_t>(b_bits0, err) && kp.push<int32_t>(b_bits1, err);
                        }, err)) {
          return false;
        }
      } else {
        const uint32_t gy = static_cast<uint32_t>((M + 63) / 64);
        const uint32_t gx = static_cast<uint32_t>((N_pad0 + 63) / 64 + (N_pad1 + 63) / 64);
        if (!burst.emit(k_.exl3_wmma64_regb_cb12i8_pair, gx, gy, 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat0.va, err) && kp.push_ptr(mat1.va, err) &&
                                 kp.push_ptr(exl3_cb_buf_.va, err) &&
                                 kp.push_ptr(xq0, err) && kp.push_ptr(xd0, err) &&
                                 kp.push_ptr(xq1_use, err) && kp.push_ptr(xd1_use, err) &&
                                 kp.push_ptr(yr0, err) && kp.push_ptr(yr1, err) &&
                                 kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(N_pad0, err) && kp.push<int32_t>(N_pad1, err) &&
                                 kp.push<int32_t>(K_pad, err) &&
                                 kp.push<int32_t>(b_bits0, err) && kp.push<int32_t>(b_bits1, err);
                        }, err)) {
          return false;
        }
      }
      const uint32_t unrot_gx =
          std::max(static_cast<uint32_t>(((N_pad0 >> 7) + 7) / 8),
                   static_cast<uint32_t>(((N_pad1 >> 7) + 7) / 8));
      return burst.emit(k_.exl3_unrot_y_pair, unrot_gx, static_cast<uint32_t>(M), 2, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(yr0, err) && kp.push_ptr(yr1, err) &&
                                 kp.push_ptr(mat0.svh_va, err) && kp.push_ptr(mat1.svh_va, err) &&
                                 kp.push_ptr(y_va, err) &&
                                 kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(logical_N0, err) && kp.push<int32_t>(N_pad0, err) &&
                                 kp.push<int32_t>(dst_col_off0, err) &&
                                 kp.push<int32_t>(logical_N1, err) && kp.push<int32_t>(N_pad1, err) &&
                                 kp.push<int32_t>(dst_col_off1, err) &&
                                 kp.push<int32_t>(dst_stride, err) &&
                                 kp.push<int32_t>(0, err);
                        }, err);
    }
    const bool pair_ok =
        !use_exl3_cb12i8_for(mat0) && !use_exl3_cb12i8_for(mat1) &&
        mat0.kind == DevMatKind::Exl3T16 && mat1.kind == DevMatKind::Exl3T16 &&
        mat0.exl3_l_bits == 12 && mat1.exl3_l_bits == 12 &&
        mat0.cols == mat1.cols && mat0.logical_cols == mat1.logical_cols &&
        k_.exl3_prep_x_pair != nullptr && k_.exl3_unrot_y_pair != nullptr &&
        ((M == 1 && k_.exl3_gemv_m1_l12_pair != nullptr) ||
         (M > 1 && M <= 16 && k_.exl3_wmma16_l12_pair != nullptr) ||
         (M > 16 && k_.exl3_wmma64_regb_l12_pair != nullptr));
    if (pair_ok) {
      const int32_t K_pad = mat0.cols;
      const int32_t logical_K = (mat0.logical_cols > 0) ? mat0.logical_cols : K_pad;
      const int32_t N_pad0 = mat0.rows;
      const int32_t N_pad1 = mat1.rows;
      const int32_t logical_N0 = (mat0.logical_rows > 0) ? mat0.logical_rows : N_pad0;
      const int32_t logical_N1 = (mat1.logical_rows > 0) ? mat1.logical_rows : N_pad1;
      const int32_t b_bits0 = static_cast<int32_t>(mat0.exl3_b_bits);
      const int32_t b_bits1 = static_cast<int32_t>(mat1.exl3_b_bits);
      const bool same_suh = (mat0.suh_va == mat1.suh_va);
      const uint64_t xr_f16_0 = exl3_scratch_buf_.va + exl3_x_rot_f16_off_;
      const uint64_t xr_f16_1_arg = same_suh ? 0ull : (exl3_scratch_buf_.va + exl3_x_rot_f16_1_off_);
      const uint64_t xr_f16_1_use = same_suh ? xr_f16_0 : xr_f16_1_arg;
      const uint64_t yr_f32_0 = exl3_scratch_buf_.va + exl3_y_rot_f32_off_;
      const uint64_t yr_f32_1 = exl3_scratch_buf_.va + exl3_y_rot_f32_1_off_;
      const uint32_t prep_gx = static_cast<uint32_t>(((K_pad >> 7) + 7) / 8);
      if (!burst.emit(k_.exl3_prep_x_pair, prep_gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(x_f32_va, err) &&
                               kp.push_ptr(mat0.suh_va, err) &&
                               kp.push_ptr(mat1.suh_va, err) &&
                               kp.push_ptr(0ull, err) &&
                               kp.push_ptr(xr_f16_0, err) &&
                               kp.push_ptr(0ull, err) &&
                               kp.push_ptr(xr_f16_1_arg, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(logical_K, err) &&
                               kp.push<int32_t>(K_pad, err);
                      }, err)) {
        return false;
      }
      if (M == 1) {
        const uint32_t raw_gx = static_cast<uint32_t>((N_pad0 + 31) / 32 + (N_pad1 + 31) / 32);
        const uint32_t gx = exl3_balanced_persistent_gx(raw_gx, 120u);
        if (!burst.emit(k_.exl3_gemv_m1_l12_pair, gx, 1, 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat0.va, err) &&
                                 kp.push_ptr(mat1.va, err) &&
                                 kp.push_ptr(exl3_cb_buf_.va, err) &&
                                 kp.push_ptr(xr_f16_0, err) &&
                                 kp.push_ptr(xr_f16_1_use, err) &&
                                 kp.push_ptr(yr_f32_0, err) &&
                                 kp.push_ptr(yr_f32_1, err) &&
                                 kp.push<int32_t>(N_pad0, err) &&
                                 kp.push<int32_t>(N_pad1, err) &&
                                 kp.push<int32_t>(K_pad, err) &&
                                 kp.push<int32_t>(b_bits0, err) &&
                                 kp.push<int32_t>(b_bits1, err);
                        }, err)) {
          return false;
        }
      } else if (M <= 16) {
        const uint32_t raw_gx = static_cast<uint32_t>((N_pad0 + 63) / 64 + (N_pad1 + 63) / 64);
        const uint32_t gx = exl3_balanced_persistent_gx(raw_gx, 120u);
        if (!burst.emit(k_.exl3_wmma16_l12_pair, gx, static_cast<uint32_t>((M + 15) / 16), 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat0.va, err) &&
                                 kp.push_ptr(mat1.va, err) &&
                                 kp.push_ptr(exl3_cb_buf_.va, err) &&
                                 kp.push_ptr(xr_f16_0, err) &&
                                 kp.push_ptr(xr_f16_1_use, err) &&
                                 kp.push_ptr(yr_f32_0, err) &&
                                 kp.push_ptr(yr_f32_1, err) &&
                                 kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(N_pad0, err) &&
                                 kp.push<int32_t>(N_pad1, err) &&
                                 kp.push<int32_t>(K_pad, err) &&
                                 kp.push<int32_t>(b_bits0, err) &&
                                 kp.push<int32_t>(b_bits1, err);
                        }, err)) {
          return false;
        }
      } else {
        const uint32_t gy = static_cast<uint32_t>((M + 63) / 64);
        const uint32_t raw_gx = static_cast<uint32_t>((N_pad0 + 63) / 64 + (N_pad1 + 63) / 64);
        const uint32_t gx = exl3_regb_gx(raw_gx, gy);
        if (!burst.emit(k_.exl3_wmma64_regb_l12_pair, gx, gy, 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat0.va, err) &&
                                 kp.push_ptr(mat1.va, err) &&
                                 kp.push_ptr(exl3_cb_buf_.va, err) &&
                                 kp.push_ptr(xr_f16_0, err) &&
                                 kp.push_ptr(xr_f16_1_use, err) &&
                                 kp.push_ptr(yr_f32_0, err) &&
                                 kp.push_ptr(yr_f32_1, err) &&
                                 kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(N_pad0, err) &&
                                 kp.push<int32_t>(N_pad1, err) &&
                                 kp.push<int32_t>(K_pad, err) &&
                                 kp.push<int32_t>(b_bits0, err) &&
                                 kp.push<int32_t>(b_bits1, err);
                        }, err)) {
          return false;
        }
      }
      const uint32_t unrot_gx =
          std::max(static_cast<uint32_t>(((N_pad0 >> 7) + 7) / 8),
                   static_cast<uint32_t>(((N_pad1 >> 7) + 7) / 8));
      return burst.emit(k_.exl3_unrot_y_pair, unrot_gx, static_cast<uint32_t>(M), 2, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(yr_f32_0, err) &&
                                 kp.push_ptr(yr_f32_1, err) &&
                                 kp.push_ptr(mat0.svh_va, err) &&
                                 kp.push_ptr(mat1.svh_va, err) &&
                                 kp.push_ptr(y_va, err) &&
                                 kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(logical_N0, err) &&
                                 kp.push<int32_t>(N_pad0, err) &&
                                 kp.push<int32_t>(dst_col_off0, err) &&
                                 kp.push<int32_t>(logical_N1, err) &&
                                 kp.push<int32_t>(N_pad1, err) &&
                                 kp.push<int32_t>(dst_col_off1, err) &&
                                 kp.push<int32_t>(dst_stride, err) &&
                                 kp.push<int32_t>(0, err);
                        }, err);
    }
#endif
    return emit_mixa_proj_strided(burst, mat0, x_f32_va, x_f16_va, x_bf16_va, x_qs_va, x_qd_va,
                                  y_va, M, dst_col_off0, dst_stride, err) &&
           emit_mixa_proj_strided(burst, mat1, x_f32_va, x_f16_va, x_bf16_va, x_qs_va, x_qd_va,
                                  y_va, M, dst_col_off1, dst_stride, err);
  }

  bool emit_mixa_proj_strided(
      GpuBurst& burst,
      const DevMatrix& mat,
      uint64_t x_f32_va,
      uint64_t x_f16_va,
      uint64_t x_bf16_va,
      uint64_t x_qs_va,
      uint64_t x_qd_va,
      uint64_t y_va,
      int32_t M,
      int32_t dst_col_off,
      int32_t dst_stride,
      std::string& err) {
    if (mat.kind == DevMatKind::Fitq2) {
      return emit_fitq2_linear_strided(burst, mat, x_f32_va, y_va, M, dst_col_off, dst_stride, 0, err);
    }
    if (mat.kind == DevMatKind::Exl3I8) {
      return emit_exl3i8_linear_strided(burst, mat, x_f32_va, y_va, M, dst_col_off, dst_stride, 0, err);
    }
    if (mat.kind == DevMatKind::Exl3T16) {
      return emit_exl3_linear_strided(burst, mat, x_f32_va, y_va, M, dst_col_off, dst_stride, 0, err);
    }
    if (M == 1) {
      return emit_linear_aql(burst, mat, x_f32_va, x_f16_va, x_bf16_va, x_qs_va, x_qd_va,
                             y_va + static_cast<size_t>(dst_col_off) * sizeof(float), 1, 0, err);
    }
    const int32_t l_rows = (mat.logical_rows > 0) ? mat.logical_rows : mat.rows;
    const uint64_t tmp_va = exl3_scratch_buf_.va + exl3_y_rot_f32_off_;
    return emit_linear_aql(burst, mat, x_f32_va, x_f16_va, x_bf16_va, x_qs_va, x_qd_va, tmp_va, M, 0, err) &&
           burst.emit(k_.copy_cols_f32,
                      static_cast<uint32_t>((l_rows + 255) / 256),
                      static_cast<uint32_t>(M), 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(tmp_va, err) &&
                               kp.push_ptr(y_va, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(l_rows, err) &&
                               kp.push<int32_t>(dst_col_off, err) &&
                               kp.push<int32_t>(dst_stride, err);
                      }, err);
  }

  bool emit_linear_aql(
      GpuBurst& burst,
      const DevMatrix& mat,
      uint64_t x_f32_va,
      uint64_t x_f16_va,
      uint64_t x_bf16_va,
      uint64_t x_qs_va,
      uint64_t x_qd_va,
      uint64_t y_va,
      int32_t M,
      int32_t add_res,
      std::string& err) {
    if (mat.kind == DevMatKind::Fitq2) {
      const int32_t l_rows = (mat.logical_rows > 0) ? mat.logical_rows : mat.rows;
      return emit_fitq2_linear_strided(burst, mat, x_f32_va, y_va, M, 0, l_rows, add_res, err);
    }
    if (mat.kind == DevMatKind::Exl3I8) {
      const int32_t l_rows = (mat.logical_rows > 0) ? mat.logical_rows : mat.rows;
      return emit_exl3i8_linear_strided(burst, mat, x_f32_va, y_va, M, 0, l_rows, add_res, err);
    }
    if (mat.kind == DevMatKind::Exl3T16) {
      const int32_t l_rows = (mat.logical_rows > 0) ? mat.logical_rows : mat.rows;
      return emit_exl3_linear_strided(burst, mat, x_f32_va, y_va, M, 0, l_rows, add_res, err);
    }
    auto emit_one = [&](const GpuKernelInfo* ki,
                        uint32_t gx, uint32_t gy, uint32_t gz,
                        uint16_t bx, uint16_t by, uint16_t bz,
                        auto&& pack_fn) -> bool {
      return burst.emit(ki, gx, gy, gz, bx, by, bz, pack_fn, err);
    };

    const int32_t N = mat.rows;
    const int32_t K = mat.cols;
    if (mat.kind == DevMatKind::Mxfp4Soa) {
#if !defined(ANNUL_HAS_CATALYST_METAL) || !ANNUL_HAS_CATALYST_METAL
      if (x_qs_va != 0ull && x_qd_va != 0ull) {
        if (M == 1) {
          return emit_one(k_.mxfp4_gemv_m1_q8, static_cast<uint32_t>((N + 3) / 4), 1, 1, 128, 1, 1,
                          [&](GpuArgPacker& kp) {
                            return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                   kp.push<int32_t>(mat.sc_stride, err) &&
                                   kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                   kp.push_ptr(y_va, err) && kp.push<int32_t>(N, err) &&
                                   kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                          });
        }
        if (M <= 16) {
          return emit_one(k_.mxfp4_wmma16_int8, static_cast<uint32_t>((N + 63) / 64), 1, 1, 128, 1, 1,
                          [&](GpuArgPacker& kp) {
                            return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                   kp.push<int32_t>(mat.sc_stride, err) &&
                                   kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                   kp.push_ptr(y_va, err) && kp.push<int32_t>(M, err) &&
                                   kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                   kp.push<int32_t>(add_res, err);
                          });
        }
        if (M <= 32 && k_.mxfp4_wmma32_int8 != nullptr) {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
          const uint32_t gx_w32 = static_cast<uint32_t>((N + 31) / 32);
          const uint16_t bx_w32 = 128;
#else
          const uint32_t gx_w32 = static_cast<uint32_t>((N + 63) / 64);
          const uint16_t bx_w32 = 256;
#endif
          return emit_one(k_.mxfp4_wmma32_int8, gx_w32, 1, 1, bx_w32, 1, 1,
                          [&](GpuArgPacker& kp) {
                            return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                   kp.push<int32_t>(mat.sc_stride, err) &&
                                   kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                   kp.push_ptr(y_va, err) && kp.push<int32_t>(M, err) &&
                                   kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                   kp.push<int32_t>(add_res, err);
                          });
        }
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
        const int32_t w128x64_min_m = 128;
#else
        const int32_t w128x64_min_m = 256;
#endif
        if (M >= w128x64_min_m && k_.mxfp4_wmma128x64_int8 != nullptr) {
          return emit_one(k_.mxfp4_wmma128x64_int8, static_cast<uint32_t>((N + 63) / 64),
                          static_cast<uint32_t>((M + 127) / 128), 1, 256, 1, 1,
                          [&](GpuArgPacker& kp) {
                            return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                   kp.push<int32_t>(mat.sc_stride, err) &&
                                   kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                   kp.push_ptr(y_va, err) && kp.push<int32_t>(M, err) &&
                                   kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                   kp.push<int32_t>(add_res, err);
                          });
        }
        return emit_one(k_.mxfp4_wmma64_int8, static_cast<uint32_t>((N + 127) / 128),
                        static_cast<uint32_t>((M + 63) / 64), 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                 kp.push<int32_t>(mat.sc_stride, err) &&
                                 kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                 kp.push_ptr(y_va, err) && kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                 kp.push<int32_t>(add_res, err);
                        });
      }
#endif
      if (M == 1) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
        const uint32_t gx_m1 = static_cast<uint32_t>((N + 7) / 8);
#else
        const uint32_t gx_m1 = static_cast<uint32_t>((N + 3) / 4);
#endif
        return emit_one(k_.mxfp4_gemv_m1, gx_m1, 1, 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                 kp.push<int32_t>(mat.sc_stride, err) &&
                                 kp.push_ptr(x_f16_va, err) && kp.push_ptr(y_va, err) &&
                                 kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                 kp.push<int32_t>(add_res, err);
                        });
      }
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      const bool mpp_shape_ok =
          (N & 63) == 0 && (K & 31) == 0 && mat.sc_stride == (K >> 5);
      auto emit_mxfp4_args = [&](GpuArgPacker& kp) {
        return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
               kp.push<int32_t>(mat.sc_stride, err) &&
               kp.push_ptr(x_f16_va, err) && kp.push_ptr(y_va, err) &&
               kp.push<int32_t>(M, err) && kp.push<int32_t>(N, err) &&
               kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
      };
      if (mpp_shape_ok && M >= 6 && M <= 16 && k_.mxfp4_mpp_m16 != nullptr) {
        return emit_one(k_.mxfp4_mpp_m16, static_cast<uint32_t>(N >> 6),
                        1, 1, 64, 1, 1, emit_mxfp4_args);
      }
      if (mpp_shape_ok && M >= 17 && M <= 32 && k_.mxfp4_mpp_m32 != nullptr) {
        return emit_one(k_.mxfp4_mpp_m32, static_cast<uint32_t>(N >> 6),
                        1, 1, 64, 1, 1, emit_mxfp4_args);
      }
      if (mpp_shape_ok && M >= 33 && k_.mxfp4_mpp64 != nullptr) {
        return emit_one(k_.mxfp4_mpp64, static_cast<uint32_t>(N >> 6),
                        static_cast<uint32_t>((M + 63) >> 6), 1, 128, 1, 1, emit_mxfp4_args);
      }
      if (M <= 6) {
        const GpuKernelInfo* mk = (M == 2) ? k_.mxfp4_gemv_m2
                                : (M == 3) ? k_.mxfp4_gemv_m3
                                : (M == 4) ? k_.mxfp4_gemv_m4
                                : (M == 5) ? k_.mxfp4_gemv_m5
                                           : k_.mxfp4_gemv_m6;
        const bool fast_m = (mk != nullptr);
        const GpuKernelInfo* fallback_k =
            (M >= 5 && k_.mxfp4_wmma_1sg_n16_m8 != nullptr) ? k_.mxfp4_wmma_1sg_n16_m8
                                                            : k_.mxfp4_wmma16;
        const bool fb_1sg = (!fast_m && fallback_k == k_.mxfp4_wmma_1sg_n16_m8);
        const uint32_t gx_m = fast_m ? static_cast<uint32_t>((N + 7) / 8)
                            : fb_1sg ? static_cast<uint32_t>((N + 15) / 16)
                                     : static_cast<uint32_t>((N + 3) / 4);
        const uint16_t bx_m = fb_1sg ? 32 : 128;
        return emit_one(fast_m ? mk : fallback_k, gx_m, 1, 1, bx_m, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                 kp.push<int32_t>(mat.sc_stride, err) &&
                                 kp.push_ptr(x_f16_va, err) && kp.push_ptr(y_va, err) &&
                                 kp.push<int32_t>(M, err) && kp.push<int32_t>(N, err) &&
                                 kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                        });
      }
      if (M <= 16) {
        const GpuKernelInfo* w16_k =
            (M <= 8 && k_.mxfp4_wmma_1sg_n16_m8 != nullptr) ? k_.mxfp4_wmma_1sg_n16_m8
            : (k_.mxfp4_wmma_1sg_n16_m16 != nullptr)        ? k_.mxfp4_wmma_1sg_n16_m16
                                                            : k_.mxfp4_wmma16_hw;
        const bool use_1sg = (w16_k != k_.mxfp4_wmma16_hw);
        const uint32_t gx_16 = use_1sg ? static_cast<uint32_t>((N + 15) / 16)
                                       : static_cast<uint32_t>((N + 63) / 64);
        const uint16_t bx_16 = use_1sg ? 32 : 128;
        return emit_one(w16_k, gx_16, 1, 1, bx_16, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                 kp.push<int32_t>(mat.sc_stride, err) &&
                                 kp.push_ptr(x_f16_va, err) && kp.push_ptr(y_va, err) &&
                                 kp.push<int32_t>(M, err) && kp.push<int32_t>(N, err) &&
                                 kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                        });
      }
      if (M <= 32 && (k_.mxfp4_wmma32x64_bk128 != nullptr || k_.mxfp4_wmma32 != nullptr)) {
        const GpuKernelInfo* w32_k =
            (k_.mxfp4_wmma32x64_bk128 != nullptr) ? k_.mxfp4_wmma32x64_bk128 : k_.mxfp4_wmma32;
        return emit_one(w32_k, static_cast<uint32_t>((N + 63) / 64), 1, 1, 128, 1, 1,
                        emit_mxfp4_args);
      }
#else
      if (M <= 4) {
        return emit_one(k_.mxfp4_wmma16, static_cast<uint32_t>((N + 3) / 4),
                        static_cast<uint32_t>((M + 7) / 8), 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                 kp.push<int32_t>(mat.sc_stride, err) &&
                                 kp.push_ptr(x_f16_va, err) && kp.push_ptr(y_va, err) &&
                                 kp.push<int32_t>(M, err) && kp.push<int32_t>(N, err) &&
                                 kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                        });
      }
      if (M <= 16) {
        return emit_one(k_.mxfp4_wmma16_hw, static_cast<uint32_t>((N + 63) / 64), 1, 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                 kp.push<int32_t>(mat.sc_stride, err) &&
                                 kp.push_ptr(x_f16_va, err) && kp.push_ptr(y_va, err) &&
                                 kp.push<int32_t>(M, err) && kp.push<int32_t>(N, err) &&
                                 kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                        });
      }
#endif
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      if (k_.mxfp4_wmma32x64_bk128 != nullptr) {
        return emit_one(k_.mxfp4_wmma32x64_bk128, static_cast<uint32_t>((N + 63) / 64),
                        static_cast<uint32_t>((M + 31) / 32), 1, 128, 1, 1, emit_mxfp4_args);
      }
      const uint16_t bx_wmma64 = 256;
#else
      const uint16_t bx_wmma64 = 128;
#endif
      return emit_one(k_.mxfp4_wmma64, static_cast<uint32_t>((N + 63) / 64),
                      static_cast<uint32_t>((M + 63) / 64), 1, bx_wmma64, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                               kp.push<int32_t>(mat.sc_stride, err) &&
                               kp.push_ptr(x_f16_va, err) && kp.push_ptr(y_va, err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(N, err) &&
                               kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                      });
    }
    if (mat.kind == DevMatKind::Q8Soa) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      if (M == 1) {
        return emit_one(k_.muse_q8_gemv_m1, static_cast<uint32_t>((N + 15) / 16), 1, 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                 kp.push<int32_t>(mat.sc_stride, err) && kp.push_ptr(0ull, err) &&
                                 kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                 kp.push_ptr(y_va, err) && kp.push<int32_t>(N, err) &&
                                 kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                        });
      }
#else
      if (M == 1 && x_qs_va != 0ull && x_qd_va != 0ull && k_.q8_gemv_m1_q8 != nullptr) {
        return emit_one(k_.q8_gemv_m1_q8, static_cast<uint32_t>((N + 7) / 8), 1, 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                 kp.push<int32_t>(mat.sc_stride, err) &&
                                 kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                 kp.push_ptr(y_va, err) && kp.push<int32_t>(N, err) &&
                                 kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                        });
      }
      if (M == 1 && x_qs_va != 0ull && x_qd_va != 0ull && k_.q8_gemv_m1 != nullptr) {
        return emit_one(k_.q8_gemv_m1, static_cast<uint32_t>((N + 7) / 8), 1, 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                 kp.push<int32_t>(mat.sc_stride, err) && kp.push_ptr(0ull, err) &&
                                 kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                 kp.push_ptr(y_va, err) && kp.push<int32_t>(N, err) &&
                                 kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                        });
      }
#endif
      if (M <= 16) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
        const bool q8_1sg = (k_.q8_wmma_1sg_n16_m16 != nullptr);
        return emit_one(q8_1sg ? k_.q8_wmma_1sg_n16_m16 : k_.q8_wmma16,
                        q8_1sg ? static_cast<uint32_t>((N + 15) / 16)
                               : static_cast<uint32_t>((N + 63) / 64),
                        1, 1, q8_1sg ? 32 : 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                 kp.push<int32_t>(mat.sc_stride, err) &&
                                 kp.push_ptr(x_f16_va, err) && kp.push_ptr(y_va, err) &&
                                 kp.push<int32_t>(M, err) && kp.push<int32_t>(N, err) &&
                                 kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                        });
#else
        if (x_qs_va != 0ull && x_qd_va != 0ull && k_.q8_wmma16_int8 != nullptr) {
          return emit_one(k_.q8_wmma16_int8, static_cast<uint32_t>((N + 63) / 64), 1, 1, 128, 1, 1,
                          [&](GpuArgPacker& kp) {
                            return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                   kp.push<int32_t>(mat.sc_stride, err) &&
                                   kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                   kp.push_ptr(y_va, err) && kp.push<int32_t>(M, err) &&
                                   kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                   kp.push<int32_t>(add_res, err);
                          });
        }
        return emit_one(k_.q8_wmma16, static_cast<uint32_t>((N + 63) / 64), 1, 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                 kp.push<int32_t>(mat.sc_stride, err) &&
                                 kp.push_ptr(x_f16_va, err) && kp.push_ptr(y_va, err) &&
                                 kp.push<int32_t>(M, err) && kp.push<int32_t>(N, err) &&
                                 kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                        });
#endif
      }
#if !defined(ANNUL_HAS_CATALYST_METAL) || !ANNUL_HAS_CATALYST_METAL
      if (x_qs_va != 0ull && x_qd_va != 0ull) {
        if (M <= 32 && k_.q8_wmma32_int8 != nullptr) {
          return emit_one(k_.q8_wmma32_int8, static_cast<uint32_t>((N + 63) / 64), 1, 1, 256, 1, 1,
                          [&](GpuArgPacker& kp) {
                            return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                   kp.push<int32_t>(mat.sc_stride, err) &&
                                   kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                   kp.push_ptr(y_va, err) && kp.push<int32_t>(M, err) &&
                                   kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                   kp.push<int32_t>(add_res, err);
                          });
        }
        if (k_.q8_wmma64_int8 != nullptr) {
          return emit_one(k_.q8_wmma64_int8, static_cast<uint32_t>((N + 63) / 64),
                          static_cast<uint32_t>((M + 63) / 64), 1, 128, 1, 1,
                          [&](GpuArgPacker& kp) {
                            return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                   kp.push<int32_t>(mat.sc_stride, err) &&
                                   kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                   kp.push_ptr(y_va, err) && kp.push<int32_t>(M, err) &&
                                   kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                   kp.push<int32_t>(add_res, err);
                          });
        }
        if (k_.q8_wmma32_int8 != nullptr) {
          return emit_one(k_.q8_wmma32_int8, static_cast<uint32_t>((N + 63) / 64),
                          static_cast<uint32_t>((M + 31) / 32), 1, 256, 1, 1,
                          [&](GpuArgPacker& kp) {
                            return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                   kp.push<int32_t>(mat.sc_stride, err) &&
                                   kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                   kp.push_ptr(y_va, err) && kp.push<int32_t>(M, err) &&
                                   kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                   kp.push<int32_t>(add_res, err);
                          });
        }
      }
#endif
      return emit_one(k_.q8_wmma64, static_cast<uint32_t>((N + 63) / 64),
                      static_cast<uint32_t>((M + 63) / 64), 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                               kp.push<int32_t>(mat.sc_stride, err) && kp.push_ptr(0ull, err) &&
                               kp.push_ptr(x_bf16_va, err) && kp.push_ptr(y_va, err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(N, err) &&
                               kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                      });
    }
    // BF16
    if (M == 1) {
      return emit_one(k_.bf16_gemv_m1, static_cast<uint32_t>((N + 7) / 8), 1, 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) && kp.push_ptr(0ull, err) &&
                               kp.push_ptr(x_f32_va, err) && kp.push_ptr(y_va, err) &&
                               kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                               kp.push<int32_t>(add_res, err);
                      });
    }
    if (M <= 16) {
      return emit_one(k_.bf16_gemv_multi, static_cast<uint32_t>((N + 7) / 8),
                      static_cast<uint32_t>((M + 7) / 8), 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) && kp.push_ptr(0ull, err) &&
                               kp.push_ptr(x_f32_va, err) && kp.push_ptr(y_va, err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(N, err) &&
                               kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                      });
    }
    return emit_one(k_.bf16_wmma64, static_cast<uint32_t>((N + 63) / 64),
                    static_cast<uint32_t>((M + 63) / 64), 1, 128, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(mat.va, err) && kp.push_ptr(0ull, err) &&
                             kp.push_ptr(x_bf16_va, err) && kp.push_ptr(y_va, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(N, err) &&
                             kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                    });
  }

  void destroy_graph_entry(CachedGraphEntry& e) noexcept {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    if (cuda_) cuda_->destroy_sequence(e.cuda_seq);
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
    if (ze_) ze_->destroy_sequence(e.ze_seq);
#elif defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (kfd_) kfd_->free_buffer(e.aql_seq.owned_kernarg_slab);
    e.aql_seq.dispatches.clear();
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    e.metal_seq.clear();
#endif
  }

  void clear_graph_cache() noexcept {
    for (auto& e : graph_cache_) destroy_graph_entry(e);
    graph_cache_.clear();
  }

  bool upload_solospec_adapter_gpu(const solospec::SoloSpecAdapter& adapter, std::string& err) {
    struct LoraCopyItem {
      const void* data = nullptr;
      size_t bytes = 0;
      uint64_t* dst_va = nullptr;
    };
    std::vector<LoraCopyItem> items;
    size_t total_bytes = 0;
    const int32_t nl = arch_.n_layers;
    for (int32_t l = 0; l < nl && static_cast<size_t>(l) < adapter.layers.size(); ++l) {
      const auto& src_l = adapter.layers[static_cast<size_t>(l)];
      auto& dst_l = solospec_dev_layers_[static_cast<size_t>(l)];
      auto reg = [&](solospec::LoraTargetProj proj, DevLoraSite& dst_site) -> bool {
        const auto& src = src_l.projs[static_cast<size_t>(proj)];
        if (!src.complete()) return true;
        if (src.rank > 256) {
          err = "MuseGlimmerEngine: SoloSpec LoRA rank > 256 not supported on GPU scratch";
          return false;
        }
        if (src.a_dtype != solospec::LoraWeightDtype::F16 || src.b_dtype != solospec::LoraWeightDtype::F16) {
          err = "MuseGlimmerEngine: expected FP16-converted SoloSpec weights";
          return false;
        }
        dst_site.rank = src.rank;
        dst_site.in_dim = src.in_dim;
        dst_site.out_dim = src.out_dim;
        dst_site.scale = (src.scale != 0.0f) ? src.scale : adapter.peft.scale();
        total_bytes = align_up(total_bytes, 256u);
        items.push_back({src.a_data, src.a_bytes, &dst_site.a_va});
        total_bytes += src.a_bytes;
        total_bytes = align_up(total_bytes, 256u);
        items.push_back({src.b_data, src.b_bytes, &dst_site.b_va});
        total_bytes += src.b_bytes;
        return true;
      };
      if (!reg(solospec::LoraTargetProj::Q, dst_l.q) ||
          !reg(solospec::LoraTargetProj::K, dst_l.k) ||
          !reg(solospec::LoraTargetProj::V, dst_l.v) ||
          !reg(solospec::LoraTargetProj::O, dst_l.o) ||
          !reg(solospec::LoraTargetProj::Gate, dst_l.gate) ||
          !reg(solospec::LoraTargetProj::FfnGate, dst_l.ffn_gate) ||
          !reg(solospec::LoraTargetProj::FfnUp, dst_l.ffn_up) ||
          !reg(solospec::LoraTargetProj::FfnDown, dst_l.ffn_down)) {
        return false;
      }
    }
    if (total_bytes == 0u) return true;
    if (!gpu_alloc_device(align_up(total_bytes, 4096u), 2ull << 20, solospec_slab_, err)) return false;

    std::vector<uint8_t> staging(align_up(total_bytes, 256u), 0u);
    size_t off = 0;
    for (const auto& it : items) {
      off = align_up(off, 256u);
      std::memcpy(staging.data() + off, it.data, it.bytes);
      *it.dst_va = solospec_slab_.va + off;
      off += it.bytes;
    }
    return gpu_h2d(solospec_slab_, 0, staging.data(), off, err);
  }

  bool upload_solospec_tail_fusion_gpu(const solospec::TailFusionWeights& tf, std::string& err) {
    if (!k_.tf_norm || !k_.tf_gemv || !k_.tf_norm_inject || !k_.tf_copy) {
      err = "MuseGlimmerEngine: loaded GPU module is missing k_muse_tail_fusion_* kernels (rebuild module for tail_fusion SoloSpec)";
      return false;
    }
    struct VecCopy {
      const std::vector<float>* src = nullptr;
      uint64_t* dst_va = nullptr;
      bool as_bf16 = false;
    };
    const bool use_bf16_fc = (k_.tf_gemv_bf16 != nullptr);
    size_t total_bytes = 0;
    std::vector<VecCopy> items = {
        {&tf.tap_norm_w, &dev_tf_.tap_norm_w, false},
        {&tf.fc_down, &dev_tf_.fc_down, use_bf16_fc},
        {&tf.fc_up, &dev_tf_.fc_up, use_bf16_fc},
        {&tf.out_norm_w, &dev_tf_.out_norm_w, false},
        {&tf.pos_emb, &dev_tf_.pos_emb, false},
        {&tf.slot_gate, &dev_tf_.slot_gate, false},
    };
    dev_tf_.slot_conv_w = 0ull;
    if (!tf.slot_conv_w.empty()) {
      items.push_back({&tf.slot_conv_w, &dev_tf_.slot_conv_w, false});
    }
    dev_tf_.layer_slot_conv_w = 0ull;
    dev_tf_.layer_ctx_gate = 0ull;
    if (tf.has_layer_mix()) {
      if (!k_.tf_layer_mix) {
        err = "MuseGlimmerEngine: loaded GPU module is missing k_muse_tail_fusion_layer_mix (rebuild module)";
        return false;
      }
      items.push_back({&tf.layer_slot_conv_w, &dev_tf_.layer_slot_conv_w, false});
      items.push_back({&tf.layer_ctx_gate, &dev_tf_.layer_ctx_gate, false});
    }
    dev_tf_.bridge_norm_w = 0ull;
    dev_tf_.bridge_down = 0ull;
    dev_tf_.bridge_up = 0ull;
    if (tf.has_bridge()) {
      if (!k_.tf_bridge_rmsnorm || !k_.tf_gemm_m) {
        err = "MuseGlimmerEngine: loaded GPU module is missing k_muse_tail_fusion_bridge_rmsnorm / k_muse_tail_fusion_gemm_m (rebuild module)";
        return false;
      }
      items.push_back({&tf.bridge_norm_w, &dev_tf_.bridge_norm_w, false});
      items.push_back({&tf.bridge_down, &dev_tf_.bridge_down, false});
      items.push_back({&tf.bridge_up, &dev_tf_.bridge_up, false});
    }
    for (const auto& it : items) {
      const size_t elem_b = it.as_bf16 ? sizeof(uint16_t) : sizeof(float);
      total_bytes = align_up(total_bytes, 256u) + it.src->size() * elem_b;
    }
    if (!gpu_alloc_device(align_up(total_bytes, 4096u), 2ull << 20, solospec_tf_slab_, err)) return false;

    std::vector<uint8_t> staging(align_up(total_bytes, 256u), 0u);
    size_t off = 0;
    for (const auto& it : items) {
      off = align_up(off, 256u);
      if (it.as_bf16) {
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(staging.data() + off);
        const size_t n = it.src->size();
        for (size_t i = 0; i < n; ++i) dst16[i] = f32_to_bf16_host((*it.src)[i]);
        *it.dst_va = solospec_tf_slab_.va + off;
        off += n * sizeof(uint16_t);
      } else {
        const size_t bytes = it.src->size() * sizeof(float);
        std::memcpy(staging.data() + off, it.src->data(), bytes);
        *it.dst_va = solospec_tf_slab_.va + off;
        off += bytes;
      }
    }
    if (!gpu_h2d(solospec_tf_slab_, 0, staging.data(), off, err)) return false;

    dev_tf_.num_taps = tf.num_taps;
    dev_tf_.hidden_size = tf.hidden_size;
    dev_tf_.fusion_dim = tf.fusion_dim;
    dev_tf_.block_size = tf.block_size;
    dev_tf_.num_draft_layers = tf.num_draft_layers;
    dev_tf_.bridge_layer_idx = tf.bridge_layer_idx;
    dev_tf_.bridge_dim = tf.bridge_dim;
    dev_tf_.eps = tf.eps;

    const size_t in_d = static_cast<size_t>(tf.in_dim());
    const size_t r = static_cast<size_t>(tf.fusion_dim);
    const size_t d = static_cast<size_t>(tf.hidden_size);
    const size_t max_rows = static_cast<size_t>(std::max<int32_t>(kMaxTreeGraphTokens, opts_.max_batch));
    const size_t max_segs = static_cast<size_t>(std::max<int32_t>(8, opts_.max_batch));
    size_t sc_off = 0;
    auto carve = [&](size_t bytes, size_t& out_off) {
      sc_off = align_up(sc_off, 256u);
      out_off = sc_off;
      sc_off += bytes;
    };
    carve(in_d * sizeof(float), dev_tf_.normed_taps_off);
    carve(r * sizeof(float), dev_tf_.h_act_off);
    carve(d * sizeof(float), dev_tf_.ctx_raw_off);
    carve(max_segs * d * sizeof(float), dev_tf_.fused_ctx_off);
    if (tf.has_bridge()) {
      carve(max_rows * d * sizeof(float), dev_tf_.bridge_norm_off);
      carve(max_rows * static_cast<size_t>(tf.bridge_dim) * sizeof(float), dev_tf_.bridge_h_off);
    } else {
      dev_tf_.bridge_norm_off = 0;
      dev_tf_.bridge_h_off = 0;
    }
    carve(max_rows * in_d * sizeof(float), dev_tf_.tap_scratch_off);
    if (!gpu_alloc_device(align_up(sc_off, 4096u), 2ull << 20, ss_tf_scratch_, err)) return false;

    const size_t slot_bytes = align_up(in_d * sizeof(float), 256u);
    for (auto& s : slots_) {
      if (!gpu_alloc_device(slot_bytes, 4096u, s.ss_last_tap, err)) return false;
      if (!gpu_zero(s.ss_last_tap, err)) return false;
    }
    return true;
  }

  bool upload_runtime_loras_gpu(
      const std::vector<RuntimeLoraLayer>& host_layers,
      GpuBuf& out_slab,
      std::vector<RuntimeDevLoraLayer>& out_dev_layers,
      std::string& err) {
#if !defined(ANNUL_HAS_CATALYST_METAL) || !ANNUL_HAS_CATALYST_METAL
    if (k_.lora_down_f32 == nullptr || k_.lora_up_add_f32 == nullptr) {
      err = "MuseGlimmerEngine: loaded GPU module is missing k_muse_lora_down_f32 / k_muse_lora_up_add_f32 (rebuild module for runtime FP32 --lora)";
      return false;
    }
#endif
    struct CopyItem {
      const float* data = nullptr;
      size_t bytes = 0;
      uint64_t* dst_va = nullptr;
    };
    out_dev_layers.assign(host_layers.size(), RuntimeDevLoraLayer{});
    std::vector<CopyItem> items;
    size_t total_bytes = 0;
    for (size_t l = 0; l < host_layers.size(); ++l) {
      const auto& hl = host_layers[l];
      auto& dl = out_dev_layers[l];
      dl.has_any = hl.has_any;
      dl.has_mlp_gu = hl.has_mlp_gu;
      dl.has_mlp_down = hl.has_mlp_down;
      for (size_t p = 0; p < kMuseRuntimeLoraProjCount; ++p) {
        dl.projs[p].resize(hl.projs[p].size());
        for (size_t i = 0; i < hl.projs[p].size(); ++i) {
          const auto& src = hl.projs[p][i];
          auto& dst = dl.projs[p][i];
          dst.rank = src.rank;
          dst.in_dim = src.in_dim;
          dst.out_dim = src.out_dim;
          dst.scale = src.scale;
          dst.w_fmt = 2u;  // FP32
          const size_t a_bytes = src.a_f32.size() * sizeof(float);
          const size_t b_bytes = src.b_f32.size() * sizeof(float);
          total_bytes = align_up(total_bytes, 256u);
          items.push_back({src.a_f32.data(), a_bytes, &dst.a_va});
          total_bytes += a_bytes;
          total_bytes = align_up(total_bytes, 256u);
          items.push_back({src.b_f32.data(), b_bytes, &dst.b_va});
          total_bytes += b_bytes;
        }
      }
    }
    if (total_bytes == 0u) return true;
    if (!gpu_alloc_device(align_up(total_bytes, 4096u), 2ull << 20, out_slab, err)) return false;

    std::vector<uint8_t> staging(align_up(total_bytes, 256u), 0u);
    size_t off = 0;
    for (const auto& it : items) {
      off = align_up(off, 256u);
      std::memcpy(staging.data() + off, it.data, it.bytes);
      *it.dst_va = out_slab.va + off;
      off += it.bytes;
    }
    return gpu_h2d(out_slab, 0, staging.data(), off, err);
  }

  bool emit_runtime_lora_sites(
      GpuBurst& burst,
      const RuntimeDevLoraLayer* layer,
      MuseRuntimeLoraProj proj,
      uint64_t x_f32_va,
      uint64_t x_f16_va,
      uint64_t y_va,
      int32_t y_stride,
      int32_t M,
      std::string& err) {
    if (!layer || M <= 0) return true;
    for (const auto& site : layer->projs[static_cast<size_t>(proj)]) {
      if (!emit_lora_add(burst, site, x_f32_va, x_f16_va, y_va, y_stride, M, err)) {
        return false;
      }
    }
    return true;
  }

  bool emit_lora_add(
      GpuBurst& burst,
      const DevLoraSite& site,
      uint64_t x_f32_va,
      uint64_t x_f16_va,
      uint64_t y_va,
      int32_t y_stride,
      int32_t M,
      std::string& err) {
    if (!site.valid()) return true;
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    (void)x_f16_va;
    if (k_.lora_down != nullptr && site.rank <= 256) {
      const uint64_t z_va = scratch_buf_.va + sc_.lora_z_off;
      return burst.emit(k_.lora_down,
                        static_cast<uint32_t>((site.rank + 7) / 8),
                        static_cast<uint32_t>((M + 7) / 8), 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(x_f32_va, err) &&
                                 kp.push_ptr(site.a_va, err) &&
                                 kp.push_ptr(z_va, err) &&
                                 kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(site.in_dim, err) &&
                                 kp.push<int32_t>(site.rank, err) &&
                                 kp.push<int32_t>(static_cast<int32_t>(site.w_fmt), err);
                        },
                        err) &&
             burst.emit(k_.lora_up_add, static_cast<uint32_t>((site.out_dim + 255) / 256), 1, 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(0ull, err) &&
                                 kp.push_ptr(0ull, err) &&
                                 kp.push_ptr(site.b_va, err) &&
                                 kp.push_ptr(z_va, err) &&
                                 kp.push_ptr(y_va, err) &&
                                 kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(site.in_dim, err) &&
                                 kp.push<int32_t>(site.out_dim, err) &&
                                 kp.push<int32_t>(site.rank, err) &&
                                 kp.push<int32_t>(y_stride, err) &&
                                 kp.push<float>(site.scale, err) &&
                                 kp.push<int32_t>(static_cast<int32_t>(site.w_fmt), err);
                        },
                        err);
    }
    return burst.emit(k_.lora_up_add, static_cast<uint32_t>((site.out_dim + 255) / 256), 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(x_f32_va, err) &&
                               kp.push_ptr(site.a_va, err) &&
                               kp.push_ptr(site.b_va, err) &&
                               kp.push_ptr(0ull, err) &&
                               kp.push_ptr(y_va, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(site.in_dim, err) &&
                               kp.push<int32_t>(site.out_dim, err) &&
                               kp.push<int32_t>(site.rank, err) &&
                               kp.push<int32_t>(y_stride, err) &&
                               kp.push<float>(site.scale, err) &&
                               kp.push<int32_t>(static_cast<int32_t>(site.w_fmt), err);
                      },
                      err);
#else
    const bool use_wmma = (site.w_fmt == 0u) && (M >= 16) && (M <= 64) &&
                          (site.rank > 0) && (site.rank <= 256) &&
                          ((site.rank & 15) == 0) && ((site.in_dim & 15) == 0) &&
                          ((site.out_dim & 15) == 0) &&
                          (k_.lora_down_wmma != nullptr) && (k_.lora_up_add_wmma != nullptr);
    const bool use_m16 = !use_wmma && (site.w_fmt != 2u) && (M > 8) && (site.rank <= 256) &&
                         (k_.lora_down_m16 != nullptr) && (k_.lora_up_add_m16 != nullptr);
    const GpuKernelInfo* k_down = use_wmma
                                      ? k_.lora_down_wmma
                                      : (use_m16 ? k_.lora_down_m16
                                                 : ((site.w_fmt == 2u) ? k_.lora_down_f32 : k_.lora_down));
    const GpuKernelInfo* k_up = use_wmma
                                    ? k_.lora_up_add_wmma
                                    : (use_m16 ? k_.lora_up_add_m16
                                               : ((site.w_fmt == 2u) ? k_.lora_up_add_f32 : k_.lora_up_add));
    const uint32_t down_gx = use_wmma ? static_cast<uint32_t>(site.rank / 16)
                                      : static_cast<uint32_t>(site.rank);
    const uint32_t up_gx = use_wmma ? static_cast<uint32_t>((site.out_dim + 31) / 32)
                                    : static_cast<uint32_t>((site.out_dim + 15) / 16);
    const uint32_t m_tiles = use_wmma ? 1u
                                      : (use_m16 ? static_cast<uint32_t>((M + 15) / 16)
                                                 : static_cast<uint32_t>((M + 7) / 8));
    const uint16_t up_bx = use_wmma ? 256u : 128u;
    return burst.emit(k_down, down_gx, m_tiles, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(x_f32_va, err) &&
                               kp.push_ptr(x_f16_va, err) &&
                               kp.push_ptr(site.a_va, err) &&
                               kp.push_ptr(scratch_buf_.va + sc_.lora_z_off, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(site.in_dim, err) &&
                               kp.push<int32_t>(site.rank, err);
                      },
                      err) &&
           burst.emit(k_up, up_gx, m_tiles, 1, up_bx, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(scratch_buf_.va + sc_.lora_z_off, err) &&
                               kp.push_ptr(site.b_va, err) &&
                               kp.push_ptr(y_va, err) &&
                               kp.push<int32_t>(y_stride, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(site.out_dim, err) &&
                               kp.push<int32_t>(site.rank, err) &&
                               kp.push<float>(site.scale, err);
                      },
                      err);
#endif
  }

  struct FusedVerifySpec {
    const solospec::VellumTreePlan* plan = nullptr;
    const SparseVerifySampling* sampling = nullptr;
    SparseVerifySummary* out_summary = nullptr;
    const muse_tree::MuseTreePlan* plan64 = nullptr;
    const muse_tree::MuseTreeVerifySampling* sampling64 = nullptr;
    muse_tree::MuseTreeVerifySummary* out_summary64 = nullptr;
    // Batched multi-stream GPU-built tree verify (DFlash-2):
    int32_t n_streams = 0;
    int32_t per_stream_rows = 0;
    std::array<int32_t, 8> stream_slots{};
    std::array<int32_t, 8> stream_base_pos{};
    std::array<int32_t, 8> stream_max_nodes{};
    muse_tree::MuseTreeVerifySummary* out_batch_summaries = nullptr;
  };

  bool prepare_tree_coupled_verify_args(
      int32_t plan_slot,
      int32_t row_offset,
      uint64_t ids_va,
      uint64_t logits_va,
      uint64_t cnt_va,
      int32_t id_stride,
      const muse_tree::MuseTreePlan* plan,  // nullable when k_muse_dflash2_build_tree populates on GPU
      const muse_tree::MuseTreeVerifySampling& sampling,
      uint64_t out_keep_va,
      uint64_t out_path_va,
      uint64_t out_summary_va,
      std::string& err) {
    muse_tree::MuseTreeVerifyPlanDev args{};
    args.ids = ids_va;
    args.logits = logits_va;
    args.counts = cnt_va;
    args.out_keep = out_keep_va;
    args.out_path = out_path_va;
    args.out_summary = out_summary_va;
    args.gumbel_seed = sampling.gumbel_seed;
    args.id_stride = id_stride;
    args.eos_id = sampling.eos_token_id;
    args.eot_id = sampling.eot_token_id;
    args.max_accept = std::clamp<int32_t>(sampling.max_accept, 1, muse_tree::kMuseMaxTreeNodes);
    args.carry_top_k = std::clamp<int32_t>(sampling.carry_top_k, 0, muse_tree::kMuseTreeCarryTopK);
    args.temperature = sampling.temperature;
    args.top_p = sampling.top_p;
    args.min_p = sampling.min_p;
    args.top_k = (sampling.top_k > 0) ? sampling.top_k : 256;
    args.greedy = sampling.greedy ? 1 : 0;
    args.coupled_gumbel = sampling.coupled_gumbel ? 1 : 0;
    args.row_offset = row_offset;
    if (plan != nullptr) {
      args.n_nodes = plan->n_nodes;
      for (int32_t i = 0; i < muse_tree::kMuseMaxTreeNodes; ++i) {
        args.parent[i] = (i < plan->n_nodes) ? plan->parent_idx[static_cast<size_t>(i)] : -1;
        args.token_ids[i] = (i < plan->n_nodes) ? plan->token_ids[static_cast<size_t>(i)] : -1;
        args.logical_pos[i] = (i < plan->n_nodes) ? plan->logical_pos[static_cast<size_t>(i)] : 0;
        args.pre_u[i] = sampling.pre_u[static_cast<size_t>(i)];
      }
    } else {
      for (int32_t i = 0; i < muse_tree::kMuseMaxTreeNodes; ++i) {
        args.parent[i] = -1;
        args.token_ids[i] = -1;
        args.pre_u[i] = sampling.pre_u[static_cast<size_t>(i)];
      }
    }
    const size_t off = verify_plan64_args_off_ +
                       static_cast<size_t>(plan_slot) * sizeof(muse_tree::MuseTreeVerifyPlanDev);
    return gpu_h2d(graph_meta_buf_, off, &args, sizeof(args), err);
  }

  bool emit_tree_coupled_verify(GpuBurst& burst, int32_t plan_slot, std::string& err) {
    const uint64_t dev_args = graph_meta_buf_.va + verify_plan64_args_off_ +
                              static_cast<size_t>(plan_slot) * sizeof(muse_tree::MuseTreeVerifyPlanDev);
    return burst.emit(
        k_.tree_coupled_verify, 1, 1, 1, 256, 1, 1,
        [&](GpuArgPacker& kp) { return kp.push_ptr(dev_args, err); },
        err);
  }

  bool emit_kv_tree_compact64_one(
      GpuBurst& burst,
      bool is_tq4,
      uint64_t dev_kptrs,
      uint64_t dev_vptrs,
      uint64_t dev_caps,
      uint64_t dev_path,
      uint64_t dev_bp,
      uint64_t dev_kp,
      int32_t base_pos,
      int32_t keep,
      int32_t nl,
      int32_t full_page_toks,
      std::string& err) {
    if (nl <= 0) return true;
    const int32_t tq4_row_b = static_cast<int32_t>(tq4_kv_row_bytes_);
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    const uint16_t bx = is_tq4 ? 64 : 128;
    const GpuKernelInfo* ki = is_tq4 ? k_.kv_tree_compact64_tq4 : k_.kv_tree_compact64;
    return burst.emit(ki, static_cast<uint32_t>(arch_.n_kv_heads), static_cast<uint32_t>(nl), 1, bx, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                               kp.push_ptr(dev_kptrs, err) && kp.push_ptr(dev_vptrs, err) &&
                               kp.push_ptr(dev_caps, err) && kp.push_ptr(dev_path, err) &&
                               kp.push_ptr(dev_bp, err) && kp.push_ptr(dev_kp, err) &&
                               kp.push<int32_t>(base_pos, err) && kp.push<int32_t>(keep, err) &&
                               kp.push<int32_t>(nl, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                               kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_ring_cap_, err) &&
                               kp.push<int32_t>(tq4_row_b, err) && kp.push<int32_t>(full_page_toks, err);
                      },
                      err);
#else
    (void)full_page_toks;
    if (is_tq4) {
      return burst.emit(k_.kv_tree_compact64_tq4, static_cast<uint32_t>(arch_.n_kv_heads),
                        static_cast<uint32_t>(nl), 1, 64, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                                 kp.push_ptr(dev_kptrs, err) && kp.push_ptr(dev_vptrs, err) &&
                                 kp.push_ptr(dev_caps, err) && kp.push_ptr(dev_path, err) &&
                                 kp.push_ptr(dev_bp, err) && kp.push_ptr(dev_kp, err) &&
                                 kp.push<int32_t>(base_pos, err) && kp.push<int32_t>(keep, err) &&
                                 kp.push<int32_t>(nl, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                 kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_ring_cap_, err) &&
                                 kp.push<int32_t>(tq4_row_b, err);
                        },
                        err);
    }
    return burst.emit(k_.kv_tree_compact64, static_cast<uint32_t>(arch_.n_kv_heads),
                      static_cast<uint32_t>(nl), 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                               kp.push_ptr(dev_kptrs, err) && kp.push_ptr(dev_vptrs, err) &&
                               kp.push_ptr(dev_caps, err) && kp.push_ptr(dev_path, err) &&
                               kp.push_ptr(dev_bp, err) && kp.push_ptr(dev_kp, err) &&
                               kp.push<int32_t>(base_pos, err) && kp.push<int32_t>(keep, err) &&
                               kp.push<int32_t>(nl, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                               kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_ring_cap_, err);
                      },
                      err);
#endif
  }

  bool emit_kv_tree_compact64(
      GpuBurst& burst,
      uint64_t dev_kptrs,
      uint64_t dev_vptrs,
      uint64_t dev_caps,
      uint64_t dev_path,
      uint64_t dev_bp,
      uint64_t dev_kp,
      int32_t base_pos,
      int32_t keep,
      std::string& err) {
    const int32_t lo_page_toks = opts_.elastic_kv ? static_cast<int32_t>(full_lo_geom_.page_tokens) : 0;
    const int32_t hi_page_toks = opts_.elastic_kv ? static_cast<int32_t>(full_hi_geom_.page_tokens) : 0;
    if (uses_mixed_kv()) {
      if (k_.kv_tree_compact64_tq4 == nullptr || k_.kv_tree_compact64 == nullptr) {
        return emit_kv_tree_compact(burst, dev_kptrs, dev_vptrs, dev_caps, dev_path, dev_bp, dev_kp, base_pos, keep, err);
      }
      const int32_t n_tq4 = static_cast<int32_t>(compact_tq4_layers_.size());
      const int32_t n_f16 = static_cast<int32_t>(compact_f16_layers_.size());
      return emit_kv_tree_compact64_one(burst, true, dev_kptrs, dev_vptrs, dev_caps,
                                        dev_path, dev_bp, dev_kp, base_pos, keep, n_tq4, lo_page_toks, err) &&
             emit_kv_tree_compact64_one(burst, false,
                                        dev_kptrs + static_cast<size_t>(n_tq4) * sizeof(uint64_t),
                                        dev_vptrs + static_cast<size_t>(n_tq4) * sizeof(uint64_t),
                                        dev_caps + static_cast<size_t>(n_tq4) * sizeof(int32_t),
                                        dev_path, dev_bp, dev_kp, base_pos, keep, n_f16, hi_page_toks, err);
    }
    const bool tq4 = use_tq4_kv();
    if ((tq4 ? k_.kv_tree_compact64_tq4 : k_.kv_tree_compact64) != nullptr) {
      return emit_kv_tree_compact64_one(burst, tq4, dev_kptrs, dev_vptrs, dev_caps,
                                        dev_path, dev_bp, dev_kp, base_pos, keep, kv_visit_count(), lo_page_toks, err);
    }
    return emit_kv_tree_compact(burst, dev_kptrs, dev_vptrs, dev_caps, dev_path, dev_bp, dev_kp, base_pos, keep, err);
  }

  void fill_compact_layer_order(std::vector<int32_t>& out_layers) const {
    const int32_t nl = kv_visit_count();
    out_layers.clear();
    out_layers.reserve(static_cast<size_t>(nl));
    if (uses_mixed_kv()) {
      out_layers.insert(out_layers.end(), compact_tq4_layers_.begin(), compact_tq4_layers_.end());
      out_layers.insert(out_layers.end(), compact_f16_layers_.begin(), compact_f16_layers_.end());
    } else {
      for (int32_t vi = 0; vi < nl; ++vi) out_layers.push_back(vi);
    }
  }

  bool upload_compact_batch_tables(std::span<const int32_t> slot_ids, std::string& err) {
    const int32_t nl = kv_visit_count();
    const size_t n_s = slot_ids.size();
    std::vector<int32_t> order;
    fill_compact_layer_order(order);
    std::vector<int32_t> ring_caps(static_cast<size_t>(nl), 0);
    std::vector<uint64_t> k_all(n_s * static_cast<size_t>(nl), 0ull);
    std::vector<uint64_t> v_all(n_s * static_cast<size_t>(nl), 0ull);
    for (int32_t idx = 0; idx < nl; ++idx) {
      const int32_t vi = order[static_cast<size_t>(idx)];
      const bool swa = !visits_.empty() ? visits_[static_cast<size_t>(vi)].is_swa
                                        : arch_.is_sliding[static_cast<size_t>(vi)];
      ring_caps[static_cast<size_t>(idx)] = swa ? swa_ring_cap_ : 0;
    }
    for (size_t b = 0; b < n_s; ++b) {
      const auto& s = slots_[static_cast<size_t>(slot_ids[b])];
      for (int32_t idx = 0; idx < nl; ++idx) {
        const int32_t vi = order[static_cast<size_t>(idx)];
        const auto [kva, vva] = slot_visit_kv_vas(s, vi);
        k_all[b * static_cast<size_t>(nl) + static_cast<size_t>(idx)] = kva;
        v_all[b * static_cast<size_t>(nl) + static_cast<size_t>(idx)] = vva;
      }
    }
    return gpu_h2d(graph_meta_buf_, compact_ring_caps_off_, ring_caps.data(), ring_caps.size() * sizeof(int32_t), err) &&
           gpu_h2d(graph_meta_buf_, compact_batch_k_off_, k_all.data(), k_all.size() * sizeof(uint64_t), err) &&
           gpu_h2d(graph_meta_buf_, compact_batch_v_off_, v_all.data(), v_all.size() * sizeof(uint64_t), err);
  }

  bool prepare_solospec_sparse_verify_args(
      uint64_t ids_va,
      uint64_t logits_va,
      uint64_t cnt_va,
      int32_t id_stride,
      const solospec::VellumTreePlan& plan,
      const SparseVerifySampling& sampling,
      uint64_t out_keep_va,
      uint64_t out_path_va,
      uint64_t out_summary_va,
      std::string& err) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    (void)ids_va; (void)logits_va; (void)cnt_va; (void)id_stride;
    (void)plan; (void)sampling; (void)out_keep_va; (void)out_path_va; (void)out_summary_va; (void)err;
    return true;
#else
    SparseVerifyPlanHost args{};
    args.ids = ids_va;
    args.logits = logits_va;
    args.counts = cnt_va;
    args.out_keep = out_keep_va;
    args.out_path = out_path_va;
    args.out_summary = out_summary_va;
    args.id_stride = id_stride;
    args.n_nodes = plan.n_nodes;
    args.eos_id = sampling.eos_token_id;
    args.eot_id = sampling.eot_token_id;
    args.max_accept = std::min<int32_t>(sampling.max_accept, solospec::kMaxTreeNodes);
    args.carry_top_k = std::clamp<int32_t>(sampling.carry_top_k, 0, 16);
    args.temperature = sampling.temperature;
    args.top_p = sampling.top_p;
    args.min_p = sampling.min_p;
    args.top_k = sampling.top_k;
    args.greedy = sampling.greedy ? 1 : 0;
    for (int32_t i = 0; i < 32; ++i) {
      args.parent[i] = (i < plan.n_nodes) ? plan.parent_idx[static_cast<size_t>(i)] : -1;
      args.token_ids[i] = (i < plan.n_nodes) ? plan.token_ids[static_cast<size_t>(i)] : -1;
      args.pre_u[i] = sampling.pre_u[i];
    }
    return gpu_h2d(graph_meta_buf_, verify_plan_args_off_, &args, sizeof(args), err);
#endif
  }

  bool emit_solospec_sparse_verify(
      GpuBurst& burst,
      uint64_t ids_va,
      uint64_t logits_va,
      uint64_t cnt_va,
      int32_t id_stride,
      const solospec::VellumTreePlan& plan,
      const SparseVerifySampling& sampling,
      uint64_t out_keep_va,
      uint64_t out_path_va,
      uint64_t out_summary_va,
      std::string& err) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return burst.emit(
        k_.solospec_sparse_verify, 1, 1, 1, 256, 1, 1,
        [&](GpuArgPacker& kp) {
          bool ok = kp.push_ptr(ids_va, err) && kp.push_ptr(logits_va, err) &&
                    kp.push_ptr(cnt_va, err) && kp.push_ptr(out_keep_va, err) &&
                    kp.push_ptr(out_path_va, err) && kp.push_ptr(out_summary_va, err) &&
                    kp.push<int32_t>(id_stride, err) &&
                    kp.push<int32_t>(plan.n_nodes, err) &&
                    kp.push<int32_t>(sampling.eos_token_id, err) &&
                    kp.push<int32_t>(sampling.eot_token_id, err) &&
                    kp.push<int32_t>(std::min<int32_t>(sampling.max_accept, solospec::kMaxTreeNodes), err) &&
                    kp.push<int32_t>(std::clamp<int32_t>(sampling.carry_top_k, 0, 16), err) &&
                    kp.push<float>(sampling.temperature, err) &&
                    kp.push<float>(sampling.top_p, err) &&
                    kp.push<float>(sampling.min_p, err) &&
                    kp.push<int32_t>(sampling.top_k, err) &&
                    kp.push<int32_t>(sampling.greedy ? 1 : 0, err) &&
                    kp.push<int32_t>(0, err);
          if (!ok) return false;
          for (int32_t i = 0; i < 32; ++i) {
            const int32_t p = (i < plan.n_nodes) ? plan.parent_idx[static_cast<size_t>(i)] : -1;
            if (!kp.push<int32_t>(p, err)) return false;
          }
          for (int32_t i = 0; i < 32; ++i) {
            const int32_t t = (i < plan.n_nodes) ? plan.token_ids[static_cast<size_t>(i)] : -1;
            if (!kp.push<int32_t>(t, err)) return false;
          }
          for (int32_t i = 0; i < 32; ++i) {
            if (!kp.push<float>(sampling.pre_u[i], err)) return false;
          }
          return true;
        },
        err);
#else
    (void)ids_va; (void)logits_va; (void)cnt_va; (void)id_stride;
    (void)plan; (void)sampling; (void)out_keep_va; (void)out_path_va; (void)out_summary_va;
    const uint64_t dev_args = graph_meta_buf_.va + verify_plan_args_off_;
    return burst.emit(
        k_.solospec_sparse_verify, 1, 1, 1, 256, 1, 1,
        [&](GpuArgPacker& kp) { return kp.push_ptr(dev_args, err); },
        err);
#endif
  }

  bool emit_kv_tree_compact_one(
      GpuBurst& burst,
      bool is_tq4,
      uint64_t dev_kptrs,
      uint64_t dev_vptrs,
      uint64_t dev_caps,
      uint64_t dev_path,
      uint64_t dev_bp,
      uint64_t dev_kp,
      int32_t base_pos,
      int32_t keep,
      int32_t nl,
      int32_t full_page_toks,
      std::string& err) {
    if (nl <= 0) return true;
    const int32_t tq4_row_b = static_cast<int32_t>(tq4_kv_row_bytes_);
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    const uint16_t bx = is_tq4 ? 32 : 128;
    const GpuKernelInfo* ki = is_tq4 ? k_.kv_tree_compact_tq4 : k_.kv_tree_compact;
    return burst.emit(ki, static_cast<uint32_t>(arch_.n_kv_heads), static_cast<uint32_t>(nl), 1, bx, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                               kp.push_ptr(dev_kptrs, err) && kp.push_ptr(dev_vptrs, err) &&
                               kp.push_ptr(dev_caps, err) && kp.push_ptr(dev_path, err) &&
                               kp.push_ptr(dev_bp, err) && kp.push_ptr(dev_kp, err) &&
                               kp.push<int32_t>(base_pos, err) && kp.push<int32_t>(keep, err) &&
                               kp.push<int32_t>(nl, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                               kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_ring_cap_, err) &&
                               kp.push<int32_t>(tq4_row_b, err) && kp.push<int32_t>(full_page_toks, err);
                      },
                      err);
#else
    (void)full_page_toks;
    if (is_tq4) {
      return burst.emit(k_.kv_tree_compact_tq4, static_cast<uint32_t>(arch_.n_kv_heads),
                        static_cast<uint32_t>(nl), 1, 64, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                                 kp.push_ptr(dev_kptrs, err) && kp.push_ptr(dev_vptrs, err) &&
                                 kp.push_ptr(dev_caps, err) && kp.push_ptr(dev_path, err) &&
                                 kp.push_ptr(dev_bp, err) && kp.push_ptr(dev_kp, err) &&
                                 kp.push<int32_t>(base_pos, err) && kp.push<int32_t>(keep, err) &&
                                 kp.push<int32_t>(nl, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                 kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_ring_cap_, err) &&
                                 kp.push<int32_t>(tq4_row_b, err);
                        },
                        err);
    }
    return burst.emit(k_.kv_tree_compact, static_cast<uint32_t>(arch_.n_kv_heads),
                      static_cast<uint32_t>(nl), 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                               kp.push_ptr(dev_kptrs, err) && kp.push_ptr(dev_vptrs, err) &&
                               kp.push_ptr(dev_caps, err) && kp.push_ptr(dev_path, err) &&
                               kp.push_ptr(dev_bp, err) && kp.push_ptr(dev_kp, err) &&
                               kp.push<int32_t>(base_pos, err) && kp.push<int32_t>(keep, err) &&
                               kp.push<int32_t>(nl, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                               kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_ring_cap_, err);
                      },
                      err);
#endif
  }

  bool emit_kv_tree_compact(
      GpuBurst& burst,
      uint64_t dev_kptrs,
      uint64_t dev_vptrs,
      uint64_t dev_caps,
      uint64_t dev_path,
      uint64_t dev_bp,
      uint64_t dev_kp,
      int32_t base_pos,
      int32_t keep,
      std::string& err) {
    const int32_t lo_page_toks = opts_.elastic_kv ? static_cast<int32_t>(full_lo_geom_.page_tokens) : 0;
    const int32_t hi_page_toks = opts_.elastic_kv ? static_cast<int32_t>(full_hi_geom_.page_tokens) : 0;
    if (uses_mixed_kv()) {
      const int32_t n_tq4 = static_cast<int32_t>(compact_tq4_layers_.size());
      const int32_t n_f16 = static_cast<int32_t>(compact_f16_layers_.size());
      return emit_kv_tree_compact_one(burst, true, dev_kptrs, dev_vptrs, dev_caps,
                                      dev_path, dev_bp, dev_kp, base_pos, keep, n_tq4, lo_page_toks, err) &&
             emit_kv_tree_compact_one(burst, false,
                                      dev_kptrs + static_cast<size_t>(n_tq4) * sizeof(uint64_t),
                                      dev_vptrs + static_cast<size_t>(n_tq4) * sizeof(uint64_t),
                                      dev_caps + static_cast<size_t>(n_tq4) * sizeof(int32_t),
                                      dev_path, dev_bp, dev_kp, base_pos, keep, n_f16, hi_page_toks, err);
    }
    return emit_kv_tree_compact_one(burst, use_tq4_kv(), dev_kptrs, dev_vptrs, dev_caps,
                                    dev_path, dev_bp, dev_kp, base_pos, keep, kv_visit_count(), lo_page_toks, err);
  }

  bool upload_compact_layer_tables(int32_t slot_id, std::string& err) {
    const auto& s = slots_[static_cast<size_t>(slot_id)];
    const int32_t nl = kv_visit_count();
    std::vector<int32_t> order;
    fill_compact_layer_order(order);
    std::vector<uint64_t> k_ptrs(static_cast<size_t>(nl), 0ull);
    std::vector<uint64_t> v_ptrs(static_cast<size_t>(nl), 0ull);
    std::vector<int32_t> ring_caps(static_cast<size_t>(nl), 0);
    for (int32_t idx = 0; idx < nl; ++idx) {
      const int32_t vi = order[static_cast<size_t>(idx)];
      const auto [kva, vva] = slot_visit_kv_vas(s, vi);
      k_ptrs[static_cast<size_t>(idx)] = kva;
      v_ptrs[static_cast<size_t>(idx)] = vva;
      const bool swa = !visits_.empty() ? visits_[static_cast<size_t>(vi)].is_swa
                                        : arch_.is_sliding[static_cast<size_t>(vi)];
      ring_caps[static_cast<size_t>(idx)] = swa ? swa_ring_cap_ : 0;
    }
    return gpu_h2d(graph_meta_buf_, compact_k_ptrs_off_, k_ptrs.data(), k_ptrs.size() * sizeof(uint64_t), err) &&
           gpu_h2d(graph_meta_buf_, compact_v_ptrs_off_, v_ptrs.data(), v_ptrs.size() * sizeof(uint64_t), err) &&
           gpu_h2d(graph_meta_buf_, compact_ring_caps_off_, ring_caps.data(), ring_caps.size() * sizeof(int32_t), err);
  }

  bool run_forward_aql(
      std::span<const int32_t> tokens,
      int32_t single_slot_id,                  // >= 0 for single-slot contiguous prefill/decode, -1 for batched slots
      std::span<const int32_t> batch_slots,    // used when single_slot_id < 0
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_logits,
      std::string& err,
      ForwardMode mode = ForwardMode::Standard,
      const solospec::VellumTreePlan* tree_plan = nullptr,
      std::vector<float>* out_hidden = nullptr,
      const TreeVerifyCarrySpec* carry_spec = nullptr,
      bool use_soft_embed = false,
      SparseLogitsBatch* out_sparse = nullptr,
      const FusedVerifySpec* fused_verify = nullptr,
      std::span<const int32_t> batch_row_pos = {},
      std::span<const int32_t> batch_bidir_end = {},
      const muse_tree::MuseTreePlan* tree_plan64 = nullptr,
      bool prepopulated_gpu_tree = false,
      int32_t prepopulated_max_seq = 0,
      int32_t prepopulated_M = 0,
      bool skip_sparse_d2h = false,
      DFlashTaps taps = DFlashTaps::Default,
      bool async_stage1 = false) {
    const bool capture_df = dflash2_loaded_ && taps != DFlashTaps::DiscardOverwritten &&
                            (mode == ForwardMode::Standard ||
                             mode == ForwardMode::TreeVerify ||
                             mode == ForwardMode::LinearVerify);
    const bool is_batched = (single_slot_id < 0);
    const int32_t M = prepopulated_gpu_tree
                          ? prepopulated_M
                          : ((mode == ForwardMode::SoloSpecDraft)
                                 ? (is_batched ? static_cast<int32_t>(batch_slots.size())
                                               : solospec_adapter_.config.block_size)
                                 : static_cast<int32_t>(tokens.size()));
    const int32_t D = arch_.dim;
    const int32_t H = arch_.intermediate_size;
    const int32_t qdim = arch_.n_heads * arch_.head_dim;
    const int32_t kvdim = arch_.n_kv_heads * arch_.head_dim;
    const int32_t pos0 = is_batched ? 0 : slots_[static_cast<size_t>(single_slot_id)].pos;
    const bool is_batched_bidir = is_batched && mode == ForwardMode::SoloSpecDraft;
    if (is_batched_bidir &&
        (M <= 0 || M > opts_.max_batch || M > MuseSoftDraftScratch::kMaxRows ||
         batch_row_pos.size() != batch_slots.size() || batch_bidir_end.size() != batch_slots.size())) {
      err = "MuseGlimmerEngine: invalid batched SoloSpec row metadata";
      return false;
    }
    if (!prepopulated_gpu_tree) {
      if (!is_batched) {
        if (!ensure_slot_backed(single_slot_id, pos0 + M, err)) return false;
      } else {
        for (int32_t b = 0; b < M; ++b) {
          const int32_t sid = batch_slots[static_cast<size_t>(b)];
          if (sid < 0 || sid >= static_cast<int32_t>(slots_.size())) {
            err = "MuseGlimmerEngine: invalid slot in batch";
            return false;
          }
          const int32_t rpos = batch_row_pos.empty()
                                   ? slots_[static_cast<size_t>(sid)].pos
                                   : batch_row_pos[static_cast<size_t>(b)];
          if (rpos < 0 || rpos >= opts_.max_ctx ||
              (is_batched_bidir && (batch_bidir_end[b] <= rpos || batch_bidir_end[b] > opts_.max_ctx))) {
            err = "MuseGlimmerEngine: batch slot exceeded max_ctx";
            return false;
          }
          if (!ensure_slot_backed(sid, rpos + 1, err, {.peers = batch_slots})) return false;
        }
      }
      if (mode != ForwardMode::SoloSpecDraft) {
        if (!gpu_h2d(scratch_buf_, sc_.tok_off, tokens.data(), static_cast<size_t>(M) * sizeof(int32_t), err)) {
          return false;
        }
      }
    }

    uint64_t slot_k_base_va = 0, slot_v_base_va = 0, slot_pos_va = 0, slot_end_va = 0;
    int32_t max_batch_pos = pos0 + M - 1;
    if (is_batched) {
      max_batch_pos = 0;
      const int32_t n_kv = kv_visit_count();
      const size_t n_l = static_cast<size_t>(n_kv);
      const size_t n_s = static_cast<size_t>(M);
      const MuseSlotMetaLayout layout(n_l, n_s, is_batched_bidir);
      std::vector<uint8_t> meta_host(layout.bytes, 0u);
      uint64_t* kp = reinterpret_cast<uint64_t*>(meta_host.data());
      uint64_t* vp = reinterpret_cast<uint64_t*>(meta_host.data() + layout.v_offset);
      int32_t* pp = reinterpret_cast<int32_t*>(meta_host.data() + layout.pos_offset);
      for (int32_t vi = 0; vi < n_kv; ++vi) {
        for (int32_t b = 0; b < M; ++b) {
          const auto& s = slots_[static_cast<size_t>(batch_slots[static_cast<size_t>(b)])];
          const auto [kva, vva] = slot_visit_kv_vas(s, vi);
          kp[static_cast<size_t>(vi) * n_s + b] = kva;
          vp[static_cast<size_t>(vi) * n_s + b] = vva;
        }
      }
      for (int32_t b = 0; b < M; ++b) {
        const auto& s = slots_[static_cast<size_t>(batch_slots[static_cast<size_t>(b)])];
        const int32_t rpos = batch_row_pos.empty() ? s.pos : batch_row_pos[static_cast<size_t>(b)];
        pp[b] = rpos;
        const int32_t end_pos = batch_bidir_end.empty() ? rpos : (batch_bidir_end[static_cast<size_t>(b)] - 1);
        if (end_pos > max_batch_pos) max_batch_pos = end_pos;
      }
      if (is_batched_bidir) {
        std::memcpy(meta_host.data() + layout.end_offset, batch_bidir_end.data(), batch_bidir_end.size_bytes());
        slot_end_va = slot_meta_buf_.va + layout.end_offset;
      }
      // Keep prepopulated batched TreeVerify metadata disjoint from in-flight async Stage 1a SoloSpecDraft metadata.
      const size_t slot_meta_off = (is_batched && prepopulated_gpu_tree) ? slot_meta_stride_ : 0u;
      if (!gpu_h2d(slot_meta_buf_, slot_meta_off, meta_host.data(), layout.bytes, err)) return false;
      slot_k_base_va = slot_meta_buf_.va + slot_meta_off;
      slot_v_base_va = slot_meta_buf_.va + slot_meta_off + layout.v_offset;
      slot_pos_va = slot_meta_buf_.va + slot_meta_off + layout.pos_offset;
    }

    last_lm_head_fell_back_ = false;
    const bool is_linear = (mode == ForwardMode::Standard || mode == ForwardMode::LinearVerify);
    const bool sl_row_ok =
        (n_logit_rows <= static_cast<int32_t>(sl_max_rows_)) ||
        (out_sparse != nullptr && n_logit_rows <= static_cast<int32_t>(sl_max_out_rows_));
    const bool want_shortlist =
        sl_ready_ &&
        n_logit_rows > 0 &&
        sl_row_ok &&
        dev_lm_head_.kind == DevMatKind::Q8Soa &&
        force_exact_lm_head_depth_ == 0 &&
        opts_.lm_head_shortlist_mode != MuseLmHeadShortlistMode::Off &&
        (is_linear || mode == ForwardMode::TreeVerify || mode == ForwardMode::SoloSpecDraft);
    const bool sparse_only = want_shortlist && (out_sparse != nullptr);
    const bool has_margin_guard = want_shortlist && (opts_.lm_head_shortlist_margin_min > 0.0f);
    const bool use_wmma_attn = (arch_.head_dim == 128 && (arch_.n_heads / arch_.n_kv_heads) <= 16);
    const bool base_tq4 = use_tq4_kv();
    const bool is_prefill_fa2 = (!is_batched && is_linear && M > 16 && use_wmma_attn);
    const bool has_tree64 = (tree_plan64 != nullptr) || prepopulated_gpu_tree;
    bool batched_bidir_shared_ok = false;
    if (is_batched_bidir && M >= 8 && M <= kMaxTreeGraphTokens) {
      batched_bidir_shared_ok = true;
      int32_t seg_start = 0;
      while (seg_start < M) {
        const int32_t sid = batch_slots[static_cast<size_t>(seg_start)];
        int32_t seg_end = seg_start + 1;
        while (seg_end < M && batch_slots[static_cast<size_t>(seg_end)] == sid) ++seg_end;
        const int32_t seg_w = seg_end - seg_start;
        if (seg_w < 8 || (seg_w % 8) != 0) {
          batched_bidir_shared_ok = false;
          break;
        }
        seg_start = seg_end;
      }
    }
    const bool shared_tree_kernels_ok =
        (!has_any_tq4_kv() || k_.gqa16_tree_shared_tq4 != nullptr) &&
        (!has_any_fp16_kv() || k_.gqa16_tree_shared != nullptr);
    const bool use_shared_tree64 =
        shared_tree_kernels_ok &&
        (mode == ForwardMode::TreeVerify || mode == ForwardMode::SoloSpecDraft) &&
        M >= 4 && M <= kMaxTreeGraphTokens &&
        use_wmma_attn && !is_prefill_fa2 &&
        (!is_batched ||
         (mode == ForwardMode::TreeVerify && prepopulated_gpu_tree && fused_verify != nullptr &&
          (fused_verify->per_stream_rows >= 8) && ((fused_verify->per_stream_rows % 8) == 0)) ||
         batched_bidir_shared_ok);
    const bool use_graph_meta = (M <= kMaxGraphTokens || has_tree64 || is_batched_bidir) && !is_prefill_fa2;
    const bool graph_eligible =
        opts_.use_graphs && !opts_.profile_phases && !has_margin_guard &&
        ((M <= kMaxGraphTokens) || has_tree64 || (is_batched_bidir && M <= kMaxTreeGraphTokens)) &&
        use_wmma_attn && !is_prefill_fa2;

    // Compute runtime n_splits and bucket for graph capture / dynamic dispatch.
    int32_t max_possible_seq = prepopulated_gpu_tree ? prepopulated_max_seq : (max_batch_pos + 1);
    if (!is_batched && mode == ForwardMode::TreeVerify && tree_plan64 != nullptr) {
      int32_t max_lpos = pos0;
      for (int32_t m = 0; m < tree_plan64->n_nodes && m < M; ++m) {
        max_lpos = std::max(max_lpos, tree_plan64->logical_pos[static_cast<size_t>(m)]);
      }
      max_possible_seq = max_lpos + 1;
    } else if (!is_batched && mode == ForwardMode::TreeVerify && tree_plan) {
      int32_t max_lpos = pos0;
      const int32_t n_ver = tree_plan->n_nodes;
      for (int32_t m = 0; m < n_ver && m < M; ++m) {
        max_lpos = std::max(max_lpos, tree_plan->logical_pos[static_cast<size_t>(m)]);
      }
      if (carry_spec != nullptr) {
        for (int32_t c = 0; c < carry_spec->n_nodes && (n_ver + c) < M; ++c) {
          max_lpos = std::max(max_lpos, carry_spec->logical_pos[static_cast<size_t>(c)]);
        }
      }
      max_possible_seq = max_lpos + 1;
    }
    const int32_t min_toks_per_split = (M <= 4) ? 64 : ((M > 32) ? 256 : 128);
    int32_t runtime_n_splits = 1;
    if (use_wmma_attn && (M <= 32 || use_shared_tree64) && max_possible_seq >= 2 * min_toks_per_split) {
      const int32_t cap_splits = std::min<int32_t>(use_shared_tree64 ? 4 : 64, kFlashSplitSlots / M);
      const int32_t by_len = (max_possible_seq + min_toks_per_split - 1) / min_toks_per_split;
      runtime_n_splits = std::min(cap_splits, by_len);
      if (runtime_n_splits < 2) runtime_n_splits = 1;
    }

    int32_t n_splits_launch = runtime_n_splits;
    if (graph_eligible && use_graph_meta && runtime_n_splits > 1) {
      const int32_t cap_splits = std::min<int32_t>(use_shared_tree64 ? 4 : 64, kFlashSplitSlots / M);
      int32_t p2 = 2;
      while (p2 < runtime_n_splits && p2 * 2 <= cap_splits) p2 *= 2;
      n_splits_launch = std::min(cap_splits, std::max(p2, runtime_n_splits));
    }
    int32_t full_tree_n_splits = n_splits_launch;
    if (kMuseVerifyKvSplits > 4 && use_shared_tree64 && M <= 64 && max_possible_seq >= 8192) {
      if (M <= 32) {
        // M<=32 launches <=8 WGs/split (gx=2, gy<=4); 8..16 splits fill all 40 CUs
        // while keeping split-K partial traffic small (~0.5..1 ms across 13 full layers).
        const int32_t want = (max_possible_seq >= 32768) ? 16 : 8;
        full_tree_n_splits = std::min<int32_t>(kMuseVerifyKvSplits, want);
      } else if (max_possible_seq >= 32768) {
        // M=64 launches 16 WGs/split; cap at 8 splits (128 WGs) to avoid L2/o_part thrashing.
        full_tree_n_splits = std::min<int32_t>(kMuseVerifyKvSplits, 8);
      }
    }

    // Populate graph_meta_buf_ whenever unified tree/meta kernels are active.
    // When prepopulated_gpu_tree is true, n_splits was uploaded prior to Stage 1
    // so zero CPU writes race with the in-flight async Stage 1 burst.
    if (prepopulated_gpu_tree) {
    } else if (use_graph_meta && !is_prefill_fa2) {
      GraphMetaHost gm{};
      gm.base_pos = pos0;
      gm.keep = 0;
      gm.seq_len = max_possible_seq;
      gm.n_splits = runtime_n_splits;
      if (mode == ForwardMode::TreeVerify && tree_plan64 != nullptr) {
        const int32_t n_ver = tree_plan64->n_nodes;
        for (int32_t m = 0; m < n_ver && m < M; ++m) {
          gm.rope_pos[m] = tree_plan64->logical_pos[static_cast<size_t>(m)];
          gm.kv_write_pos[m] = pos0 + m;
          gm.ancestry_mask64[m] = tree_plan64->ancestry_mask[static_cast<size_t>(m)];
          if (m < kMaxGraphTokens) {
            gm.ancestry_mask[m] = static_cast<uint32_t>(gm.ancestry_mask64[m] & 0xFFFFFFFFull);
          }
          gm.row_base_pos[m] = pos0;
          gm.row_tail_off[m] = 0;
          gm.row_tail_len[m] = n_ver;
        }
      } else if (mode == ForwardMode::TreeVerify && tree_plan) {
        const int32_t n_ver = tree_plan->n_nodes;
        for (int32_t m = 0; m < n_ver && m < M; ++m) {
          gm.rope_pos[m] = tree_plan->logical_pos[static_cast<size_t>(m)];
          gm.kv_write_pos[m] = pos0 + m;
          gm.ancestry_mask[m] = tree_plan->ancestry_mask[static_cast<size_t>(m)];
          gm.ancestry_mask64[m] = static_cast<uint64_t>(tree_plan->ancestry_mask[static_cast<size_t>(m)]);
          gm.row_base_pos[m] = pos0;
          gm.row_tail_off[m] = 0;
          gm.row_tail_len[m] = M;
        }
        if (carry_spec != nullptr) {
          for (int32_t c = 0; c < carry_spec->n_nodes && (n_ver + c) < M; ++c) {
            const int32_t dst = n_ver + c;
            gm.rope_pos[dst] = carry_spec->logical_pos[static_cast<size_t>(c)];
            gm.kv_write_pos[dst] = pos0 + dst;
            gm.ancestry_mask[dst] = carry_spec->ancestry_mask[static_cast<size_t>(c)];
            gm.ancestry_mask64[dst] = static_cast<uint64_t>(carry_spec->ancestry_mask[static_cast<size_t>(c)]);
            gm.row_base_pos[dst] = pos0;
            gm.row_tail_off[dst] = 0;
            gm.row_tail_len[dst] = M;
          }
        }
      } else if (batched_bidir_shared_ok) {
        int32_t seg_start = 0;
        while (seg_start < M) {
          const int32_t sid = batch_slots[static_cast<size_t>(seg_start)];
          int32_t seg_end = seg_start + 1;
          while (seg_end < M && batch_slots[static_cast<size_t>(seg_end)] == sid) ++seg_end;
          const int32_t seg_w = seg_end - seg_start;
          const int32_t seg_bp = batch_row_pos[static_cast<size_t>(seg_start)];
          for (int32_t m = seg_start; m < seg_end; ++m) {
            gm.row_base_pos[m] = seg_bp;
            gm.row_tail_off[m] = seg_start;
            gm.row_tail_len[m] = seg_w;
          }
          seg_start = seg_end;
        }
      } else if (!is_batched) {
        for (int32_t m = 0; m < M; ++m) {
          gm.rope_pos[m] = pos0 + m;
          gm.kv_write_pos[m] = pos0 + m;
        }
      }
      if (!gpu_h2d(graph_meta_buf_, 0, &gm, sizeof(gm), err)) return false;
    }

    uint64_t sl_force_ids_va = 0ull, sl_dev_n_force_va = 0ull;
    if (want_shortlist && mode == ForwardMode::TreeVerify && prepopulated_gpu_tree) {
      sl_force_ids_va = sl_scratch_buf_.va + sl_force_ids_off_;
      sl_dev_n_force_va = sl_scratch_buf_.va + sl_force_cnt_off_;
    } else if (want_shortlist && mode == ForwardMode::TreeVerify && tree_plan64 != nullptr) {
      int32_t raw_force[kMaxTreeGraphTokens]{};
      int32_t n_raw = 0;
      for (int32_t m = 0; m < tree_plan64->n_nodes && n_raw < kMaxTreeGraphTokens; ++m) {
        raw_force[n_raw++] = tree_plan64->token_ids[static_cast<size_t>(m)];
      }
      int32_t uniq_force[kLmHeadMaxForceIds]{};
      const int32_t n_uniq = lm_head_sl::dedup_force_ids(raw_force, n_raw, arch_.vocab_size, uniq_force);
      if (n_uniq > 0 && !gpu_h2d(sl_scratch_buf_, sl_force_ids_off_, uniq_force,
                                 static_cast<size_t>(n_uniq) * sizeof(int32_t), err)) {
        return false;
      }
      if (!gpu_h2d(sl_scratch_buf_, sl_force_cnt_off_, &n_uniq, sizeof(int32_t), err)) return false;
      sl_force_ids_va = sl_scratch_buf_.va + sl_force_ids_off_;
      sl_dev_n_force_va = sl_scratch_buf_.va + sl_force_cnt_off_;
    } else if (want_shortlist && mode == ForwardMode::TreeVerify && tree_plan != nullptr) {
      int32_t raw_force[kMaxGraphTokens]{};
      int32_t n_raw = 0;
      for (int32_t m = 0; m < tree_plan->n_nodes && n_raw < kMaxGraphTokens; ++m) {
        raw_force[n_raw++] = tree_plan->token_ids[static_cast<size_t>(m)];
      }
      if (carry_spec != nullptr) {
        for (int32_t c = 0; c < carry_spec->n_nodes && n_raw < kMaxGraphTokens; ++c) {
          if (carry_spec->token_ids[static_cast<size_t>(c)] >= 0) {
            raw_force[n_raw++] = carry_spec->token_ids[static_cast<size_t>(c)];
          }
        }
      }
      int32_t uniq_force[kLmHeadMaxForceIds]{};
      const int32_t n_uniq = lm_head_sl::dedup_force_ids(raw_force, n_raw, arch_.vocab_size, uniq_force);
      if (n_uniq > 0 && !gpu_h2d(sl_scratch_buf_, sl_force_ids_off_, uniq_force,
                                 static_cast<size_t>(n_uniq) * sizeof(int32_t), err)) {
        return false;
      }
      if (!gpu_h2d(sl_scratch_buf_, sl_force_cnt_off_, &n_uniq, sizeof(int32_t), err)) return false;
      sl_force_ids_va = sl_scratch_buf_.va + sl_force_ids_off_;
      sl_dev_n_force_va = sl_scratch_buf_.va + sl_force_cnt_off_;
    }

    auto gm_va = [&](size_t field_off) -> uint64_t { return graph_meta_buf_.va + field_off; };
    const uint64_t dev_rope_va =
        (is_batched && !prepopulated_gpu_tree) ? slot_pos_va
                                               : (use_graph_meta ? gm_va(offsetof(GraphMetaHost, rope_pos)) : 0ull);
    const uint64_t dev_kv_va =
        (is_batched && !prepopulated_gpu_tree) ? slot_pos_va
                                               : (use_graph_meta ? gm_va(offsetof(GraphMetaHost, kv_write_pos)) : 0ull);
    const uint64_t dev_base_va = is_batched ? 0ull : (use_graph_meta ? gm_va(offsetof(GraphMetaHost, base_pos)) : 0ull);
    const uint64_t dev_mask_va =
        (mode == ForwardMode::TreeVerify) ? gm_va(offsetof(GraphMetaHost, ancestry_mask)) : slot_end_va;
    const uint64_t dev_mask64_va =
        (mode == ForwardMode::TreeVerify) ? gm_va(offsetof(GraphMetaHost, ancestry_mask64)) : 0ull;
    const uint64_t dev_rbp_va =
        ((is_batched && prepopulated_gpu_tree) || batched_bidir_shared_ok)
            ? gm_va(offsetof(GraphMetaHost, row_base_pos))
            : 0ull;
    const uint64_t dev_rto_va =
        ((is_batched && prepopulated_gpu_tree) || batched_bidir_shared_ok)
            ? gm_va(offsetof(GraphMetaHost, row_tail_off))
            : 0ull;
    const uint64_t dev_rtl_va =
        ((is_batched && prepopulated_gpu_tree) || batched_bidir_shared_ok)
            ? gm_va(offsetof(GraphMetaHost, row_tail_len))
            : 0ull;
    const uint64_t dev_nsplits_va = use_graph_meta ? gm_va(offsetof(GraphMetaHost, n_splits)) : 0ull;

#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    const bool want_mxfp4_q8 = true;
#elif defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    const bool want_mxfp4_q8 = (M > 16);
#else
    const bool want_mxfp4_q8 = false;
#endif

    const bool apply_lora =
        solospec_loaded_ &&
        ((mode == ForwardMode::SoloSpecDraft) ||
         (mode == ForwardMode::TreeVerify && carry_spec != nullptr && carry_spec->n_nodes > 0 &&
          carry_spec->apply_lora));
    const int32_t lora_start_row =
        (mode == ForwardMode::SoloSpecDraft)
            ? 0
            : ((apply_lora && tree_plan != nullptr) ? tree_plan->n_nodes : M);
    const int32_t M_lora = (apply_lora && lora_start_row < M) ? (M - lora_start_row) : 0;
    const bool use_soft = (mode == ForwardMode::SoloSpecDraft) || use_soft_embed;
    const bool use_tf_draft = (mode == ForwardMode::SoloSpecDraft) && solospec_tail_fusion_loaded_;
    const bool capture_tc_tap = (tc_active_ != nullptr) && (mode == ForwardMode::Standard);
    const bool capture_ss_tap =
        (solospec_tail_fusion_loaded_ && (mode != ForwardMode::SoloSpecDraft)) || capture_tc_tap;

    struct TfDraftSeg {
      int32_t slot_id = -1;
      int32_t row_off = 0;
      int32_t width = 0;
    };
    std::vector<TfDraftSeg> tf_segs;
    uint64_t tf_shape_hash = 0;
    if (use_tf_draft && is_batched) {
      for (int32_t i = 0; i < M;) {
        const int32_t sid = batch_slots[static_cast<size_t>(i)];
        int32_t j = i + 1;
        while (j < M && batch_slots[static_cast<size_t>(j)] == sid) ++j;
        tf_segs.push_back(TfDraftSeg{sid, i, j - i});
        i = j;
      }
      const int32_t in_d = dev_tf_.num_taps * D;
      const size_t max_rows = static_cast<size_t>(std::max<int32_t>(kMaxGraphTokens, opts_.max_batch));
      if (tf_segs.size() > max_rows || ss_tf_scratch_.va == 0ull) {
        err = "MuseGlimmerEngine: batched tail-fusion segment count exceeds tap scratch capacity";
        return false;
      }
      for (const auto& seg : tf_segs) {
        if (seg.width <= 0 || seg.width > dev_tf_.block_size) {
          err = "MuseGlimmerEngine: batched tail-fusion segment width out of [1, block_size]";
          return false;
        }
        if (slots_[static_cast<size_t>(seg.slot_id)].ss_last_tap.va == 0ull) {
          err = "MuseGlimmerEngine: batched tail-fusion slot tap buffer is not allocated";
          return false;
        }
      }
      // Hash segment layout (row_off, width) — NOT slot_id — so captured graphs stay
      // reusable across any slot IDs via the static tap staging buffer below.
      uint64_t h = 14695981039346656037ull;
      auto mix_u32 = [&](uint32_t v) {
        h ^= static_cast<uint64_t>(v);
        h *= 1099511628211ull;
      };
      mix_u32(static_cast<uint32_t>(tf_segs.size()));
      for (const auto& seg : tf_segs) {
        mix_u32(static_cast<uint32_t>(seg.row_off));
        mix_u32(static_cast<uint32_t>(seg.width));
      }
      tf_shape_hash = h;

      // Stage each segment's last tap into static ss_tf_scratch_ before graph lookup/replay
      // (capture_ss_tap is false in SoloSpecDraft, so tap_scratch_off is unused here).
      const uint64_t dst_base = ss_tf_scratch_.va + dev_tf_.tap_scratch_off;
      GpuBurst tap_burst(this, tf_segs.size() + 1u);
      for (size_t b = 0; b < tf_segs.size(); ++b) {
        const uint64_t src_va = slots_[static_cast<size_t>(tf_segs[b].slot_id)].ss_last_tap.va;
        const uint64_t dst_va = dst_base + b * static_cast<size_t>(in_d) * sizeof(float);
        if (!tap_burst.emit(k_.tf_copy, static_cast<uint32_t>((in_d + 255) / 256), 1, 1, 256, 1, 1,
                            [&](GpuArgPacker& kp) {
                              return kp.push_ptr(src_va, err) && kp.push_ptr(dst_va, err) &&
                                     kp.push<int32_t>(0, err) && kp.push<int32_t>(in_d, err);
                            }, err)) {
          return false;
        }
      }
      if (!tap_burst.flush(err)) return false;
    }

    // Check Graph Cache hit when eligible
    GraphCacheKey cache_key{};
    CachedGraphEntry pending_entry{};
    bool pending_armed = false;
    bool pending_committed = false;
    struct PendingGraphGuard {
      MuseGlimmerEngine* eng = nullptr;
      CachedGraphEntry* entry = nullptr;
      bool* armed = nullptr;
      bool* committed = nullptr;
      ~PendingGraphGuard() {
        if (eng && entry && armed && *armed && committed && !*committed) {
          eng->destroy_graph_entry(*entry);
        }
      }
    } pending_guard{this, &pending_entry, &pending_armed, &pending_committed};

    if (graph_eligible) {
      cache_key.single_slot_id = single_slot_id;
      // Batched graphs read per-slot K/V pointers and positions dynamically from
      // static slot_meta_buf_ (updated before every replay), so no single-slot VA
      // is baked in and Elastic KV page growth / slot churn can reuse the graph.
      cache_key.kv_generation =
          is_batched ? 0ull : slots_[static_cast<size_t>(single_slot_id)].kv_generation;
      cache_key.solospec_generation = apply_lora ? solospec_generation_ : 0ull;
      cache_key.runtime_lora_generation =
          (runtime_lora_loaded_ ? runtime_lora_generation_ : 0ull) ^
          ((loop_sidecar_loaded_ && loop_passes_ > 1) ? (0x9E3779B97F4A7C15ull * static_cast<uint64_t>(loop_passes_)) : 0ull);
      cache_key.tf_shape_hash = tf_shape_hash;
      cache_key.M = M;
      cache_key.forward_mode = static_cast<int32_t>(mode);
      cache_key.n_logit_rows = n_logit_rows;
      cache_key.n_splits_bucket = full_tree_n_splits;
      cache_key.use_tq4 = static_cast<uint8_t>((base_tq4 ? 1u : 0u) |
                                               (blendq_swa_f16_ ? 2u : 0u) |
                                               (n_full_hi_layers_ > 0 ? 4u : 0u));
      cache_key.dflash_tap = capture_df ? 1u : 0u;
      cache_key.has_lora = apply_lora ? 1u : 0u;
      cache_key.lora_start_row = static_cast<uint8_t>(std::min<int32_t>(255, std::max<int32_t>(0, lora_start_row)));
      cache_key.soft_embed = use_soft ? 1u : 0u;
      cache_key.pad = static_cast<uint8_t>((want_mxfp4_q8 ? 1u : 0u) |
                                           (want_shortlist ? 2u : 0u) |
                                           (sparse_only ? 4u : 0u) |
                                           ((capture_ss_tap || use_tf_draft) ? 8u : 0u) |
                                           (use_shared_tree64 ? 16u : 0u) |
                                           ((is_batched && prepopulated_gpu_tree) ? 32u : 0u));

      const bool wait_fwd = (fused_verify == nullptr) && !async_stage1;
      for (auto& e : graph_cache_) {
        if (e.key == cache_key) {
          e.lru_tick = ++graph_lru_clock_;
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
          if (!cuda_->replay_sequence(e.cuda_seq, /*wait_completion=*/wait_fwd, err)) return false;
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
          if (!ze_->replay_sequence(e.ze_seq, /*wait_completion=*/wait_fwd, err)) return false;
#elif defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
          if (!kfd_->submit_prebaked(e.aql_seq, /*wait_completion=*/wait_fwd, err)) return false;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
          if (!metal_->replay_sequence(e.metal_seq, /*wait_completion=*/wait_fwd, err)) return false;
#endif
          goto readback_outputs;
        }
      }

      pending_armed = true;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      if (!gpu_alloc_host(2ull << 20, 4096u, pending_entry.aql_seq.owned_kernarg_slab, err)) {
        return false;
      }
      pending_entry.aql_seq.bind_external_slab(
          pending_entry.aql_seq.owned_kernarg_slab.cpu_ptr,
          pending_entry.aql_seq.owned_kernarg_slab.va,
          pending_entry.aql_seq.owned_kernarg_slab.size);
#endif
    }

    {
      const auto t_step0 = std::chrono::steady_clock::now();
      double prof_attn = 0.0, prof_mlp = 0.0, prof_lm = 0.0;
      auto sc_va = [&](size_t o) -> uint64_t { return scratch_buf_.va + o; };
      const bool use_loop_schedule = loop_sidecar_loaded_ && loop_passes_ > 1 && mode != ForwardMode::SoloSpecDraft;
      GpuBurst burst(this, use_loop_schedule ? 1536u : 1024u);
      if (pending_armed) {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
        burst.record_cuda_seq = &pending_entry.cuda_seq;
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
        burst.record_ze_seq = &pending_entry.ze_seq;
#elif defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
        burst.record_aql_seq = &pending_entry.aql_seq;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
        burst.record_metal_seq = &pending_entry.metal_seq;
#endif
      }
      auto emit = [&](const GpuKernelInfo* ki,
                      uint32_t gx, uint32_t gy, uint32_t gz,
                      uint16_t bx, uint16_t by, uint16_t bz,
                      auto&& pack_fn) -> bool {
        return burst.emit(ki, gx, gy, gz, bx, by, bz, pack_fn, err);
      };

      std::vector<MuseLoopVisitSpec> custom_visits;
      const std::vector<MuseLoopVisitSpec>* active_visits = &visits_;
      if (mode == ForwardMode::SoloSpecDraft && !solospec_active_layers_.empty()) {
        custom_visits.reserve(solospec_active_layers_.size());
        for (int32_t sl : solospec_active_layers_) {
          MuseLoopVisitSpec cv{};
          cv.layer = sl;
          cv.kv_visit_idx = sl;
          cv.is_swa = arch_.is_sliding[static_cast<size_t>(sl)];
          cv.swa_slot = swa_map_[static_cast<size_t>(sl)];
          cv.full_slot = full_map_[static_cast<size_t>(sl)];
          cv.capture_tap = true;
          custom_visits.push_back(cv);
        }
        active_visits = &custom_visits;
      } else if (visits_.empty()) {
        custom_visits.reserve(static_cast<size_t>(arch_.n_layers));
        for (int32_t sl = 0; sl < arch_.n_layers; ++sl) {
          MuseLoopVisitSpec cv{};
          cv.layer = sl;
          cv.kv_visit_idx = sl;
          cv.is_swa = arch_.is_sliding[static_cast<size_t>(sl)];
          cv.swa_slot = swa_map_[static_cast<size_t>(sl)];
          cv.full_slot = full_map_[static_cast<size_t>(sl)];
          cv.capture_tap = true;
          custom_visits.push_back(cv);
        }
        active_visits = &custom_visits;
      }
      const int32_t n_active = static_cast<int32_t>(active_visits->size());
      const int32_t first_l = (*active_visits)[0].layer;

      // 1. Entry Embedding + Weightless RMSNorm -> h_off
      const int32_t emb_fmt = (dev_embed_.kind == DevMatKind::Q8Soa) ? 0 : 1;
      if (use_soft) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
        if (!emit(k_.solospec_soft_embed, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(dev_embed_.va, err) &&
                           kp.push_ptr(dev_embed_.sc_va, err) &&
                           kp.push<int32_t>(dev_embed_.sc_stride, err) &&
                           kp.push_ptr(0ull, err) &&
                           kp.push_ptr(sc_va(sc_.soft_cnt_off), err) &&
                           kp.push_ptr(sc_va(sc_.soft_tok_off), err) &&
                           kp.push_ptr(sc_va(sc_.soft_prob_off), err) &&
                           kp.push_ptr(sc_va(sc_.h_off), err) &&
                           kp.push_ptr(0ull, err) &&
                           kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(emb_fmt, err) &&
                           kp.push<int32_t>(solospec::kMaxCarryTopK, err) &&
                           kp.push<int32_t>(solospec_adapter_.config.mask_token_id, err) &&
                           kp.push<float>(arch_.rms_norm_eps, err);
                  })) {
          return false;
        }
#else
        if (!emit(k_.solospec_soft_embed, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(dev_embed_.va, err) &&
                           kp.push_ptr(dev_embed_.sc_va, err) &&
                           kp.push<int32_t>(dev_embed_.sc_stride, err) &&
                           kp.push_ptr(sc_va(sc_.soft_tok_off), err) &&
                           kp.push_ptr(sc_va(sc_.soft_prob_off), err) &&
                           kp.push_ptr(sc_va(sc_.soft_cnt_off), err) &&
                           kp.push_ptr(sc_va(sc_.h_off), err) &&
                           kp.push_ptr(0ull, err) &&
                           kp.push<int32_t>(M, err) &&
                           kp.push<int32_t>(solospec::kMaxCarryTopK, err) &&
                           kp.push<int32_t>(D, err) && kp.push<int32_t>(emb_fmt, err) &&
                           kp.push<float>(arch_.rms_norm_eps, err);
                  })) {
          return false;
        }
#endif
      } else {
        if (!emit(k_.embed_norm, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(dev_embed_.va, err) &&
                           kp.push_ptr(dev_embed_.sc_va, err) &&
                           kp.push<int32_t>(dev_embed_.sc_stride, err) &&
                           kp.push_ptr(sc_va(sc_.tok_off), err) &&
                           kp.push_ptr(sc_va(sc_.h_off), err) &&
                           kp.push_ptr(0ull, err) &&
                           kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(emb_fmt, err) && kp.push<float>(arch_.rms_norm_eps, err);
                  })) {
          return false;
        }
      }

      // 1b. House Tail Hidden-Fusion SoloSpec injection onto block embeddings before draft_layers[0]
      if (use_tf_draft) {
        const uint64_t normed_va = ss_tf_scratch_.va + dev_tf_.normed_taps_off;
        const uint64_t h_act_va = ss_tf_scratch_.va + dev_tf_.h_act_off;
        const uint64_t ctx_raw_va = ss_tf_scratch_.va + dev_tf_.ctx_raw_off;
        const uint64_t fused_ctx_base_va = ss_tf_scratch_.va + dev_tf_.fused_ctx_off;
        const int32_t tf_k = dev_tf_.num_taps;
        const int32_t tf_r = dev_tf_.fusion_dim;
        const int32_t tf_in = tf_k * D;
        auto emit_tf_seg = [&](uint64_t raw_tap_va, size_t seg_idx, int32_t row_off, int32_t width) -> bool {
          const uint64_t h_seg_va =
              sc_va(sc_.h_off) + static_cast<size_t>(row_off) * static_cast<size_t>(D) * sizeof(float);
          const uint64_t fc_out_va =
              dev_tf_.has_layer_mix()
                  ? (fused_ctx_base_va + seg_idx * static_cast<size_t>(D) * sizeof(float))
                  : 0ull;
          const GpuKernelInfo* k_tf_fc = (k_.tf_gemv_bf16 != nullptr) ? k_.tf_gemv_bf16 : k_.tf_gemv;
          return emit(k_.tf_norm, static_cast<uint32_t>(tf_k), 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(raw_tap_va, err) &&
                               kp.push_ptr(dev_tf_.tap_norm_w, err) &&
                               kp.push_ptr(normed_va, err) &&
                               kp.push<int32_t>(tf_k, err) &&
                               kp.push<int32_t>(D, err) &&
                               kp.push<float>(dev_tf_.eps, err);
                      }) &&
                 emit(k_tf_fc, static_cast<uint32_t>((tf_r + 3) / 4), 1, 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(dev_tf_.fc_down, err) &&
                               kp.push_ptr(normed_va, err) &&
                               kp.push_ptr(h_act_va, err) &&
                               kp.push<int32_t>(tf_r, err) &&
                               kp.push<int32_t>(tf_in, err) &&
                               kp.push<int32_t>(1, err);
                      }) &&
                 emit(k_tf_fc, static_cast<uint32_t>((D + 3) / 4), 1, 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(dev_tf_.fc_up, err) &&
                               kp.push_ptr(h_act_va, err) &&
                               kp.push_ptr(ctx_raw_va, err) &&
                               kp.push<int32_t>(D, err) &&
                               kp.push<int32_t>(tf_r, err) &&
                               kp.push<int32_t>(0, err);
                      }) &&
                 emit(k_.tf_norm_inject, 1, 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(ctx_raw_va, err) &&
                               kp.push_ptr(dev_tf_.out_norm_w, err) &&
                               kp.push_ptr(dev_tf_.pos_emb, err) &&
                               kp.push_ptr(dev_tf_.slot_gate, err) &&
                               kp.push_ptr(dev_tf_.slot_conv_w, err) &&
                               kp.push_ptr(fc_out_va, err) &&
                               kp.push_ptr(h_seg_va, err) &&
                               kp.push<int32_t>(width, err) &&
                               kp.push<int32_t>(D, err) &&
                               kp.push<float>(dev_tf_.eps, err);
                      });
        };
        if (!is_batched) {
          if (!emit_tf_seg(slots_[static_cast<size_t>(single_slot_id)].ss_last_tap.va, 0, 0, M)) {
            return false;
          }
        } else {
          const uint64_t staged_base = ss_tf_scratch_.va + dev_tf_.tap_scratch_off;
          for (size_t b = 0; b < tf_segs.size(); ++b) {
            const uint64_t raw_tap_va =
                staged_base + b * static_cast<size_t>(tf_in) * sizeof(float);
            if (!emit_tf_seg(raw_tap_va, b, tf_segs[b].row_off, tf_segs[b].width)) {
              return false;
            }
          }
        }
      }

      // 2. First active layer pre-attention centered RMSNorm (+ Q8_1 or fused Had128 quant)
      const float iu4_clip = (opts_.prefill_iu4_clip > 0.0f) ? opts_.prefill_iu4_clip : 0.90f;
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
      static const int32_t env_had128_iu4_min_m = []() -> int32_t {
        if (const char* v = std::getenv("ANNUL_HAD128_IU4_MIN_M"); v && *v) {
          return std::atoi(v);
        }
        if (const char* v = std::getenv("ANNUL_TREE_IU4_ROWS"); v && *v) {
          return std::atoi(v);
        }
        return 0;
      }();
#endif
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      static const int32_t env_had128_splitk = []() -> int32_t {
        if (const char* v = std::getenv("ANNUL_HAD128_SPLITK"); v && *v) {
          return std::atoi(v);
        }
        return -1;
      }();
#endif
      auto can_had128_iu4 = [&](int32_t K_dim, bool has_lora) -> bool {
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
        // PR #128's exact-INT8 64x128 Had128S4 kernels win on Strix (gfx1151), but on RDNA4
        // (gfx12+) k_muse_had128s4_mlp_gu_swiglu64_i8 spills 7 VGPRs and adds +25 ms at M=64
        // compared to native IU4 WMMA. Keep tree_min_m=64 on gfx12+ unless overridden.
        const bool prefer_iu4_m64 =
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
            (kfd_ != nullptr && kfd_->node().gfx_target_version >= 120000u) ||
#endif
            (k_.had128s4_wmma64x128_i8 == nullptr);
        const int32_t tree_min_m = (env_had128_iu4_min_m > 0)
            ? env_had128_iu4_min_m
            : (prefer_iu4_m64 ? 64 : 128);
        const int32_t std_min_m = (env_had128_iu4_min_m > 128) ? env_had128_iu4_min_m : 128;
        return had128s4_iu4_kernels_ready_ &&
               (mode == ForwardMode::Standard || mode == ForwardMode::TreeVerify) &&
               M >= (mode == ForwardMode::TreeVerify ? tree_min_m : std_min_m) &&
               (K_dim % 128 == 0) && !has_lora;
#else
        (void)K_dim; (void)has_lora;
        return false;
#endif
      };
      auto can_fitq2_iu4 = [&](int32_t K_dim, bool has_lora) -> bool {
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
        return fitq2_native_iu4_ready() &&
               (mode == ForwardMode::Standard) &&
               (M >= 128) && ((K_dim % 128) == 0) && !has_lora;
#else
        (void)K_dim; (void)has_lora;
        return false;
#endif
      };
      bool had128_norm_ready = false;
      bool fitq2_norm_ready = false;
      bool fitq2_norm_is_s4 = false;
      const auto can_fitq2_attn_norm_fuse = [&](const DevLayer& lay) -> bool {
        const bool has_q8_wmma =
            (k_.q8_wmma16_int8 != nullptr && (k_.q8_wmma32_int8 != nullptr || k_.q8_wmma64_int8 != nullptr));
        return lay.is_mixa_split &&
               lay.mixa_q.kind == DevMatKind::Fitq2 &&
               lay.mixa_gate.kind == DevMatKind::Fitq2 &&
               lay.mixa_kv.kind == DevMatKind::Q8Soa &&
               lay.mixa_q.cols == D && lay.mixa_gate.cols == D &&
               ((lay.mixa_q.logical_cols == 0) || (lay.mixa_q.logical_cols == D)) &&
               ((lay.mixa_gate.logical_cols == 0) || (lay.mixa_gate.logical_cols == D)) &&
               lay.mixa_q.suh_va == lay.mixa_gate.suh_va &&
               has_q8_wmma && (D % 128 == 0) &&
               k_.centered_rmsnorm_fitq2_prep_x != nullptr &&
               k_.post_res_pre_norm_fitq2_prep_x != nullptr;
      };
      auto emit_input_norm_for_layer = [&](int32_t target_l) -> bool {
        had128_norm_ready = false;
        fitq2_norm_ready = false;
        fitq2_norm_is_s4 = false;
        const bool l_has_lora =
            (runtime_lora_loaded_ && static_cast<size_t>(target_l) < runtime_lora_dev_layers_.size() &&
             runtime_lora_dev_layers_[static_cast<size_t>(target_l)].has_any) ||
            (M_lora > 0);
        const bool l_want_had128 =
            (dev_layers_[static_cast<size_t>(target_l)].qkvg.kind == DevMatKind::Had128S4H75) &&
            (k_.centered_rmsnorm_had128 != nullptr) &&
            (k_.post_res_pre_norm_had128 != nullptr) &&
            (D % 128 == 0);
        const bool l_want_fitq2 = can_fitq2_attn_norm_fuse(dev_layers_[static_cast<size_t>(target_l)]);
        const bool l_want_q8 =
            dev_layers_[static_cast<size_t>(target_l)].is_mixa_split ||
            (want_mxfp4_q8 && (dev_layers_[static_cast<size_t>(target_l)].qkvg.kind == DevMatKind::Mxfp4Soa));
#if !defined(ANNUL_HAS_CATALYST_METAL) || !ANNUL_HAS_CATALYST_METAL
        if (l_want_had128) {
          const bool use_iu4_0 = can_had128_iu4(D, l_has_lora);
          const uint64_t out_f32_0 = l_has_lora ? sc_va(sc_.norm_f32_off) : 0ull;
          const uint64_t x_gs_0 = sc_va(sc_.act_q8_d_off) +
                                  static_cast<size_t>(M) * static_cast<size_t>(D >> 7) * sizeof(float);
          if (!emit(k_.centered_rmsnorm_had128, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.h_off), err) &&
                             kp.push_ptr(dev_layers_[static_cast<size_t>(target_l)].input_ln, err) &&
                             kp.push_ptr(out_f32_0, err) &&
                             kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                             kp.push_ptr(x_gs_0, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                             kp.push<float>(arch_.rms_norm_eps, err) &&
                             kp.push<int32_t>(use_iu4_0 ? 1 : 0, err) &&
                             kp.push<float>(iu4_clip, err);
                    })) {
            return false;
          }
          had128_norm_ready = true;
          return true;
        }
        if (l_want_fitq2) {
          const bool use_fq_s4_0 = can_fitq2_iu4(D, l_has_lora) &&
                                   (k_.centered_rmsnorm_fitq2_prep_x_s4 != nullptr);
          const uint64_t out_f32_0 = l_has_lora ? sc_va(sc_.norm_f32_off) : 0ull;
          const uint64_t x_fq8_0 = exl3_scratch_buf_.va + exl3i8_x_q8_off_;
          const uint64_t x_fds_0 = exl3_scratch_buf_.va + exl3i8_x_d_off_;
          if (!emit(use_fq_s4_0 ? k_.centered_rmsnorm_fitq2_prep_x_s4 : k_.centered_rmsnorm_fitq2_prep_x,
                    static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      bool ok = kp.push_ptr(sc_va(sc_.h_off), err) &&
                                kp.push_ptr(dev_layers_[static_cast<size_t>(target_l)].input_ln, err) &&
                                kp.push_ptr(dev_layers_[static_cast<size_t>(target_l)].mixa_q.suh_va, err) &&
                                kp.push_ptr(out_f32_0, err) &&
                                kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                                kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                                kp.push_ptr(x_fq8_0, err) &&
                                kp.push_ptr(x_fds_0, err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                                kp.push<float>(arch_.rms_norm_eps, err);
                      if (use_fq_s4_0) ok = ok && kp.push<float>(iu4_clip, err);
                      return ok;
                    })) {
            return false;
          }
          fitq2_norm_ready = true;
          fitq2_norm_is_s4 = use_fq_s4_0;
          return true;
        }
        if (l_want_q8) {
          const bool has_q8_int8_wmma =
              (k_.q8_wmma16_int8 != nullptr && (k_.q8_wmma32_int8 != nullptr || k_.q8_wmma64_int8 != nullptr));
          const bool l_skip_f16 =
              dev_layers_[static_cast<size_t>(target_l)].is_mixa_split && !l_has_lora && has_q8_int8_wmma;
          return emit(k_.centered_rmsnorm_q8, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.h_off), err) &&
                               kp.push_ptr(dev_layers_[static_cast<size_t>(target_l)].input_ln, err) &&
                               kp.push_ptr(sc_va(sc_.norm_f32_off), err) &&
                               kp.push_ptr(l_skip_f16 ? 0ull : sc_va(sc_.act_f16_off), err) &&
                               kp.push_ptr(l_skip_f16 ? 0ull : sc_va(sc_.act_bf16_off), err) &&
                               kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                               kp.push<float>(arch_.rms_norm_eps, err);
                      });
        }
#endif
        (void)can_had128_iu4;
        (void)l_want_q8;
        (void)l_want_had128;
        (void)l_want_fitq2;
        (void)l_has_lora;
        return emit(k_.centered_rmsnorm, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.h_off), err) &&
                             kp.push_ptr(dev_layers_[static_cast<size_t>(target_l)].input_ln, err) &&
                             kp.push_ptr(sc_va(sc_.norm_f32_off), err) &&
                             kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                             kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                             kp.push<float>(arch_.rms_norm_eps, err);
                    });
      };
      if (!emit_input_norm_for_layer(first_l)) {
        return false;
      }

      const bool fast_iu4 = prefill_iu4_ready_;
      const bool fast_iu8 = prefill_iu8_ready_;
      const int32_t fast_col_align = fast_iu4 ? 128 : 256;
      auto can_iu4 = [&](int32_t layer_idx, const DevMatrix& mat, bool has_lora) -> bool {
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
        const bool weights_ready = prefill_shadow_stream_
            ? (mat.va != 0ull && mat.sc_va != 0ull && stream_q_va_ != 0ull && stream_d_va_ != 0ull)
            : (mat.q4_va != 0ull && mat.q4d_va != 0ull);
        // Streaming mode repacks 50 layers on the fly (~258-306 ms on Strix Halo); require
        // larger M so repack cost stays strictly below GEMM savings.
        const int32_t min_m = prefill_shadow_stream_ ? (fast_iu4 ? 256 : 384) : 128;
        return (fast_iu4 || fast_iu8) && want_mxfp4_q8 && mode == ForwardMode::Standard &&
               M >= min_m && layer_idx > 0 && layer_idx < arch_.n_layers - 1 &&
               mat.kind == DevMatKind::Mxfp4Soa && weights_ready &&
               (mat.cols % fast_col_align == 0) && !has_lora;
#else
        (void)layer_idx; (void)mat; (void)has_lora;
        return false;
#endif
      };
      auto emit_iu4_quant = [&](uint64_t x_f32_va, uint64_t out_q_va, uint64_t out_d_va, int32_t K_dim) -> bool {
        if (fast_iu4) {
          return emit(k_.quant_x_had128_q4, static_cast<uint32_t>(((K_dim >> 7) + 7) / 8),
                      static_cast<uint32_t>(M), 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(x_f32_va, err) && kp.push_ptr(out_q_va, err) &&
                               kp.push_ptr(out_d_va, err) && kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(K_dim, err) && kp.push<float>(iu4_clip, err);
                      });
        }
        return emit(k_.quant_x_had128_q8_g256, static_cast<uint32_t>(((K_dim >> 8) + 7) / 8),
                    static_cast<uint32_t>(M), 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(x_f32_va, err) && kp.push_ptr(out_q_va, err) &&
                             kp.push_ptr(out_d_va, err) && kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(K_dim, err);
                    });
      };
      auto emit_iu4_gemm = [&](const DevMatrix& mat, uint64_t x_q_va, uint64_t x_d_va,
                               uint64_t y_va, int32_t add_res) -> bool {
        const uint64_t w_q_va = prefill_shadow_stream_ ? stream_q_va_ : mat.q4_va;
        const uint64_t w_d_va = prefill_shadow_stream_ ? stream_d_va_ : mat.q4d_va;
        if (prefill_shadow_stream_) {
          if (!emit_iu4_pack_weight(burst, fast_iu4, mat, w_q_va, w_d_va, iu4_clip, err)) {
            return false;
          }
        }
        const GpuKernelInfo* gk = fast_iu4 ? k_.mxfp4_wmma128x128_iu4 : k_.mxfp4_wmma128x128_iu8_g256;
        return emit(gk,
                    static_cast<uint32_t>((mat.rows + 127) / 128),
                    static_cast<uint32_t>((M + 63) / 64), 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(w_q_va, err) && kp.push_ptr(w_d_va, err) &&
                             kp.push_ptr(x_q_va, err) && kp.push_ptr(x_d_va, err) &&
                             kp.push_ptr(y_va, err) && kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(mat.rows, err) && kp.push<int32_t>(mat.cols, err) &&
                             kp.push<int32_t>(add_res, err);
                    });
      };
      (void)iu4_clip; (void)fast_iu4; (void)fast_iu8; (void)fast_col_align;
      (void)can_iu4; (void)emit_iu4_quant; (void)emit_iu4_gemm;

      auto emit_had128s4_gemm = [&](const DevMatrix& mat, bool use_iu4,
                                    uint64_t x_q_va, uint64_t x_d_va, uint64_t x_gs_va,
                                    uint64_t y_va, int32_t add_res,
                                    uint64_t splitk_buf_va = 0ull) -> bool {
        const int32_t N_dim = mat.rows;
        const int32_t K_dim = mat.cols;
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
        auto push_m_args_to = [&](GpuArgPacker& kp, uint64_t dst_va, int32_t dst_add_res) {
          return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                 kp.push<int32_t>(mat.sc_stride, err) &&
                 kp.push_ptr(x_q_va, err) && kp.push_ptr(x_d_va, err) &&
                 kp.push_ptr(x_gs_va, err) && kp.push_ptr(dst_va, err) &&
                 kp.push<int32_t>(M, err) && kp.push<int32_t>(N_dim, err) &&
                 kp.push<int32_t>(K_dim, err) && kp.push<int32_t>(dst_add_res, err);
        };
        auto push_m_args = [&](GpuArgPacker& kp) {
          return push_m_args_to(kp, y_va, add_res);
        };
        if (use_iu4) {
          const uint32_t gx_iu4 = static_cast<uint32_t>((N_dim + 127) / 128);
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
          const int32_t iu4_splits =
              (M <= 64 && splitk_buf_va != 0ull && add_res == 0 && k_.had128s4_splitk_reduce != nullptr &&
               (K_dim >> 7) >= 24)
                  ? ((N_dim <= 6656 && K_dim >= 16384 && static_cast<size_t>(2 * H) >= 3u * static_cast<size_t>(N_dim))
                         ? 3
                         : ((N_dim <= 8704 && static_cast<size_t>(2 * H) >= 2u * static_cast<size_t>(N_dim)) ? 2 : 1))
                  : 1;
          if (iu4_splits > 1) {
            const int32_t total = M * N_dim;
            return emit(k_.had128s4_wmma128x128_iu4, gx_iu4, static_cast<uint32_t>((M + 63) / 64),
                        static_cast<uint32_t>(iu4_splits), 256, 1, 1,
                        [&](GpuArgPacker& kp) { return push_m_args_to(kp, splitk_buf_va, 0); }) &&
                   emit(k_.had128s4_splitk_reduce,
                        static_cast<uint32_t>(((total + 3) / 4 + 255) / 256), 1, 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(splitk_buf_va, err) && kp.push_ptr(y_va, err) &&
                                 kp.push<int32_t>(total, err) && kp.push<int32_t>(iu4_splits, err);
                        });
          }
          return emit(k_.had128s4_wmma128x128_iu4,
                      gx_iu4, static_cast<uint32_t>((M + 63) / 64), 1, 256, 1, 1, push_m_args);
#else
          if (M <= 64 && k_.had128s4_wmma64x128_iu4 != nullptr) {
            return emit(k_.had128s4_wmma64x128_iu4,
                        gx_iu4, static_cast<uint32_t>((M + 63) / 64), 1, 256, 1, 1, push_m_args);
          }
          return emit(k_.had128s4_wmma128x128_iu4,
                      gx_iu4, static_cast<uint32_t>((M + 127) / 128), 1, 512, 1, 1, push_m_args);
#endif
        }
        if (M == 1) {
          const uint32_t gemv_gx = static_cast<uint32_t>((N_dim + 7) / 8);
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
          const uint16_t gemv_bx = 128;
#else
          const uint16_t gemv_bx = 256;
#endif
          return emit(k_.had128s4_gemv_m1_q8,
                      gemv_gx, 1, 1, gemv_bx, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                               kp.push<int32_t>(mat.sc_stride, err) &&
                               kp.push_ptr(x_q_va, err) && kp.push_ptr(x_d_va, err) &&
                               kp.push_ptr(x_gs_va, err) && kp.push_ptr(y_va, err) &&
                               kp.push<int32_t>(N_dim, err) && kp.push<int32_t>(K_dim, err) &&
                               kp.push<int32_t>(add_res, err);
                      });
        }
        if (M <= 32) {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
          if (M > 16 && k_.had128s4_wmma32_wide != nullptr && N_dim >= 20000 && add_res == 0) {
            return emit(k_.had128s4_wmma32_wide,
                        static_cast<uint32_t>((N_dim + 127) / 128), 1, 1, 128, 1, 1, push_m_args);
          }
          const GpuKernelInfo* kern = (M <= 16) ? k_.had128s4_wmma16_int8 : k_.had128s4_wmma32_int8;
          const uint32_t gx = static_cast<uint32_t>((N_dim + 63) / 64);
          const uint32_t bx = (M <= 16) ? 256u : 128u;
          // Deterministic 2-stage Split-K for narrow N (o_proj/mlp_down, N <= 6656)
          // reusing dead sc_.mlp_gu_off (size M * 2*H * 4B >= 3 * M * N * 4B).
          const int32_t k_splits = (M > 16 && K_dim <= 4096) ? 2 : 3;
          const bool use_sk = (k_.had128s4_splitk_reduce != nullptr) &&
                              (splitk_buf_va != 0ull) &&
                              (add_res == 0) &&
                              (N_dim <= 6656) &&
                              ((K_dim >> 7) >= 24) &&
                              (static_cast<size_t>(2 * H) >= static_cast<size_t>(k_splits) * static_cast<size_t>(N_dim));
          if (use_sk) {
            const int32_t total = M * N_dim;
            return emit(kern, gx, static_cast<uint32_t>(k_splits), 1, bx, 1, 1,
                        [&](GpuArgPacker& kp) { return push_m_args_to(kp, splitk_buf_va, 0); }) &&
                   emit(k_.had128s4_splitk_reduce,
                        static_cast<uint32_t>(((total + 3) / 4 + 255) / 256), 1, 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(splitk_buf_va, err) && kp.push_ptr(y_va, err) &&
                                 kp.push<int32_t>(total, err) && kp.push<int32_t>(k_splits, err);
                        });
          }
          return emit(kern, gx, 1, 1, bx, 1, 1, push_m_args);
#else
          const GpuKernelInfo* kern = (M <= 16) ? k_.had128s4_wmma16_int8 : k_.had128s4_wmma32_int8;
          const uint32_t gx = static_cast<uint32_t>((N_dim + 63) / 64);
          (void)splitk_buf_va;
          const uint32_t bx = (M <= 16) ? 128u : 256u;
          return emit(kern, gx, 1, 1, bx, 1, 1, push_m_args);
#endif
        }
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
        if (k_.had128s4_wmma64x128_i8 != nullptr) {
          const uint32_t gx = static_cast<uint32_t>((N_dim + 127) / 128);
          const uint32_t gy = static_cast<uint32_t>((M + 63) / 64);
          const int32_t req_splits = (env_had128_splitk >= 0) ? env_had128_splitk : 0;
          const bool can_sk = (req_splits > 1) &&
                              (M <= 64) &&
                              (k_.had128s4_splitk_reduce != nullptr) &&
                              (splitk_buf_va != 0ull) &&
                              (add_res == 0) &&
                              (N_dim <= 6656) &&
                              ((K_dim >> 7) >= 48) &&
                              (static_cast<size_t>(2 * H) >=
                               static_cast<size_t>(req_splits) * static_cast<size_t>(N_dim));
          if (can_sk) {
            const int32_t total = M * N_dim;
            return emit(k_.had128s4_wmma64x128_i8, gx, gy,
                        static_cast<uint32_t>(req_splits), 256, 1, 1,
                        [&](GpuArgPacker& kp) { return push_m_args_to(kp, splitk_buf_va, 0); }) &&
                   emit(k_.had128s4_splitk_reduce,
                        static_cast<uint32_t>(((total + 3) / 4 + 255) / 256), 1, 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(splitk_buf_va, err) && kp.push_ptr(y_va, err) &&
                                 kp.push<int32_t>(total, err) &&
                                 kp.push<int32_t>(req_splits, err);
                        });
          }
          return emit(k_.had128s4_wmma64x128_i8, gx, gy, 1, 256, 1, 1, push_m_args);
        }
#endif
        return emit(k_.had128s4_wmma64_int8,
                    static_cast<uint32_t>((N_dim + 127) / 128),
                    static_cast<uint32_t>((M + 63) / 64), 1, 256, 1, 1, push_m_args);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
        (void)use_iu4; (void)x_d_va; (void)x_gs_va; (void)splitk_buf_va;
        if (M == 1) {
          return emit(k_.had128s4_gemv_m1,
                      static_cast<uint32_t>((N_dim + 7) / 8), 1, 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                               kp.push<int32_t>(mat.sc_stride, err) &&
                               kp.push_ptr(x_q_va, err) && kp.push_ptr(y_va, err) &&
                               kp.push<int32_t>(N_dim, err) && kp.push<int32_t>(K_dim, err) &&
                               kp.push<int32_t>(add_res, err);
                      });
        }
        auto push_m_metal = [&](GpuArgPacker& kp) {
          return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                 kp.push<int32_t>(mat.sc_stride, err) &&
                 kp.push_ptr(x_q_va, err) && kp.push_ptr(y_va, err) &&
                 kp.push<int32_t>(M, err) && kp.push<int32_t>(N_dim, err) &&
                 kp.push<int32_t>(K_dim, err) && kp.push<int32_t>(add_res, err);
        };
        if (M <= 6) {
          const GpuKernelInfo* ki_g =
              (M == 2) ? k_.had128s4_gemv_m2 :
              (M == 3) ? k_.had128s4_gemv_m3 :
              (M == 4) ? k_.had128s4_gemv_m4 :
              (M == 5) ? k_.had128s4_gemv_m5 : k_.had128s4_gemv_m6;
          return emit(ki_g, static_cast<uint32_t>((N_dim + 7) / 8), 1, 1, 128, 1, 1, push_m_metal);
        }
        if (M <= 8) {
          return emit(k_.had128s4_wmma_1sg_n16_m8,
                      static_cast<uint32_t>((N_dim + 15) / 16), 1, 1, 32, 1, 1, push_m_metal);
        }
        if (M <= 16) {
          return emit(k_.had128s4_wmma_1sg_n16_m16,
                      static_cast<uint32_t>((N_dim + 15) / 16), 1, 1, 32, 1, 1, push_m_metal);
        }
        const GpuKernelInfo* ki_32x64 =
            (k_.had128s4_wmma32x64_bk64 != nullptr) ? k_.had128s4_wmma32x64_bk64
                                                    : k_.had128s4_wmma32x64_bk128;
        return emit(ki_32x64,
                    static_cast<uint32_t>((N_dim + 63) / 64),
                    static_cast<uint32_t>((M + 31) / 32), 1, 128, 1, 1, push_m_metal);
#else
        (void)mat; (void)use_iu4; (void)x_q_va; (void)x_d_va; (void)x_gs_va;
        (void)y_va; (void)add_res; (void)splitk_buf_va;
        err = "Had128S4 kernels require a GPU backend";
        return false;
#endif
      };
      auto emit_had128s4_linear = [&](const DevMatrix& mat, uint64_t x_f32_va,
                                      uint64_t x_q_va, uint64_t x_d_va,
                                      uint64_t y_va, int32_t add_res, bool has_lora,
                                      uint64_t splitk_buf_va = 0ull,
                                      bool prequant_ready = false) -> bool {
        const int32_t K_dim = mat.cols;
        const uint32_t gx = static_cast<uint32_t>(((K_dim >> 7) + 7) / 8);
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
        const uint64_t x_gs_va = x_d_va + static_cast<size_t>(M) * static_cast<size_t>(K_dim >> 7) * sizeof(float);
        const bool use_iu4 = can_had128_iu4(K_dim, has_lora);
        const bool q_ok = prequant_ready ? true : (use_iu4
            ? emit(k_.quant_x_had128_s4_gsum, gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                   [&](GpuArgPacker& kp) {
                     return kp.push_ptr(x_f32_va, err) && kp.push_ptr(x_q_va, err) &&
                            kp.push_ptr(x_d_va, err) && kp.push_ptr(x_gs_va, err) &&
                            kp.push<int32_t>(M, err) && kp.push<int32_t>(K_dim, err) &&
                            kp.push<float>(iu4_clip, err);
                   })
            : emit(k_.quant_x_had128_q8_gsum, gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                   [&](GpuArgPacker& kp) {
                     return kp.push_ptr(x_f32_va, err) && kp.push_ptr(x_q_va, err) &&
                            kp.push_ptr(x_d_va, err) && kp.push_ptr(x_gs_va, err) &&
                            kp.push<int32_t>(M, err) && kp.push<int32_t>(K_dim, err);
                   }));
        return q_ok && emit_had128s4_gemm(mat, use_iu4, x_q_va, x_d_va, x_gs_va, y_va, add_res, splitk_buf_va);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
        (void)x_q_va; (void)x_d_va; (void)has_lora; (void)splitk_buf_va; (void)prequant_ready;
        const uint64_t x_rot_va = sc_va(sc_.had_x_f16_off);
        const bool q_ok = emit(k_.fwht128_f16, gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                               [&](GpuArgPacker& kp) {
                                 return kp.push_ptr(x_f32_va, err) && kp.push_ptr(x_rot_va, err) &&
                                        kp.push<int32_t>(M, err) && kp.push<int32_t>(K_dim, err);
                               });
        return q_ok && emit_had128s4_gemm(mat, false, x_rot_va, 0ull, 0ull, y_va, add_res);
#else
        (void)mat; (void)x_f32_va; (void)x_q_va; (void)x_d_va; (void)y_va; (void)add_res; (void)has_lora; (void)splitk_buf_va;
        err = "Had128S4 kernels require a GPU backend";
        return false;
#endif
      };
      (void)emit_had128s4_gemm;
      (void)emit_had128s4_linear;

      uint64_t loop_prev_states_va = loop_scratch_buf_.va + loop_state_a_off_;
      uint64_t loop_cur_states_va = loop_scratch_buf_.va + loop_state_b_off_;
      const uint64_t loop_prelude_va = loop_scratch_buf_.va + loop_prelude_off_;
      const uint64_t loop_msgs_va = loop_scratch_buf_.va + loop_msgs_off_;
      const uint64_t loop_cat_va = loop_scratch_buf_.va + loop_cat_off_;
      const uint64_t loop_z_va = loop_scratch_buf_.va + loop_z_off_;
      const uint64_t loop_ctrl_x_va = loop_scratch_buf_.va + loop_ctrl_x_off_;
      constexpr float kLoopCtrlEps = 1e-6f;

      auto emit_loop_ctrl_site = [&](const DevLoopLayer& lcl, uint64_t x_in_va, int32_t site_idx, uint64_t x_out_va) -> bool {
        const uint64_t msg_c_va =
            loop_msgs_va + static_cast<size_t>(site_idx) * static_cast<size_t>(M) * static_cast<size_t>(D) * sizeof(float);
        return emit(k_.loop_ctrl_prep, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(x_in_va, err) && kp.push_ptr(msg_c_va, err) &&
                             kp.push_ptr(loop_cat_va, err) && kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(D, err) && kp.push<float>(kLoopCtrlEps, err);
                    }) &&
               emit(k_.loop_ctrl_down, static_cast<uint32_t>(loop_rank_), static_cast<uint32_t>(M), 1, 128, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(loop_cat_va, err) &&
                             kp.push_ptr(lcl.down_va[static_cast<size_t>(site_idx)], err) &&
                             kp.push_ptr(loop_z_va, err) && kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(loop_rank_, err) && kp.push<int32_t>(2 * D, err);
                    }) &&
               emit(k_.loop_ctrl_apply, static_cast<uint32_t>((D + 3) / 4), static_cast<uint32_t>(M), 1, 128, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(x_in_va, err) && kp.push_ptr(msg_c_va, err) &&
                             kp.push_ptr(loop_z_va, err) &&
                             kp.push_ptr(lcl.gain_va[static_cast<size_t>(site_idx)], err) &&
                             kp.push_ptr(lcl.forget_va[static_cast<size_t>(site_idx)], err) &&
                             kp.push_ptr(x_out_va, err) && kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(D, err) && kp.push<int32_t>(loop_rank_, err);
                    });
      };

      auto emit_norm_and_qkvg_subproj = [&](uint64_t x_unnorm_va,
                                            uint64_t ln_w_va,
                                            const DevMatrix& sub_mat,
                                            int32_t dst_col_off,
                                            int32_t dst_stride,
                                            bool has_lora_sub) -> bool {
        bool sub_had_preq = false;
#if !defined(ANNUL_HAS_CATALYST_METAL) || !ANNUL_HAS_CATALYST_METAL
        if (sub_mat.kind == DevMatKind::Had128S4H75 && k_.centered_rmsnorm_had128 != nullptr && (D % 128 == 0)) {
          const bool use_iu4_s = can_had128_iu4(D, has_lora_sub);
          const uint64_t out_f32_s = has_lora_sub ? sc_va(sc_.norm_f32_off) : 0ull;
          const uint64_t x_gs_s = sc_va(sc_.act_q8_d_off) +
                                  static_cast<size_t>(M) * static_cast<size_t>(D >> 7) * sizeof(float);
          if (!emit(k_.centered_rmsnorm_had128, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(x_unnorm_va, err) && kp.push_ptr(ln_w_va, err) &&
                             kp.push_ptr(out_f32_s, err) && kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.act_q8_d_off), err) && kp.push_ptr(x_gs_s, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                             kp.push<float>(arch_.rms_norm_eps, err) &&
                             kp.push<int32_t>(use_iu4_s ? 1 : 0, err) &&
                             kp.push<float>(iu4_clip, err);
                    })) {
            return false;
          }
          sub_had_preq = true;
        } else if (sub_mat.kind == DevMatKind::Q8Soa ||
                   (want_mxfp4_q8 && sub_mat.kind == DevMatKind::Mxfp4Soa)) {
          const bool has_q8_int8_wmma =
              (k_.q8_wmma16_int8 != nullptr && (k_.q8_wmma32_int8 != nullptr || k_.q8_wmma64_int8 != nullptr));
          const bool skip_sub_f16 =
              (sub_mat.kind == DevMatKind::Q8Soa && !has_lora_sub && has_q8_int8_wmma);
          if (!emit(k_.centered_rmsnorm_q8, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(x_unnorm_va, err) && kp.push_ptr(ln_w_va, err) &&
                             kp.push_ptr(sc_va(sc_.norm_f32_off), err) &&
                             kp.push_ptr(skip_sub_f16 ? 0ull : sc_va(sc_.act_f16_off), err) &&
                             kp.push_ptr(skip_sub_f16 ? 0ull : sc_va(sc_.act_bf16_off), err) &&
                             kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                             kp.push<float>(arch_.rms_norm_eps, err);
                    })) {
            return false;
          }
        } else
#endif
        {
          if (!emit(k_.centered_rmsnorm, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(x_unnorm_va, err) && kp.push_ptr(ln_w_va, err) &&
                             kp.push_ptr(sc_va(sc_.norm_f32_off), err) &&
                             kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                             kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                             kp.push<float>(arch_.rms_norm_eps, err);
                    })) {
            return false;
          }
        }

        if (sub_mat.kind == DevMatKind::Fitq2) {
          return emit_fitq2_linear_strided(burst, sub_mat, sc_va(sc_.norm_f32_off), sc_va(sc_.qkvg_off),
                                           M, dst_col_off, dst_stride, 0, err);
        }
        if (sub_mat.kind == DevMatKind::Exl3I8) {
          return emit_exl3i8_linear_strided(burst, sub_mat, sc_va(sc_.norm_f32_off), sc_va(sc_.qkvg_off),
                                            M, dst_col_off, dst_stride, 0, err);
        }
        if (sub_mat.kind == DevMatKind::Exl3T16) {
          return emit_exl3_linear_strided(burst, sub_mat, sc_va(sc_.norm_f32_off), sc_va(sc_.qkvg_off),
                                          M, dst_col_off, dst_stride, 0, err);
        }
        const int32_t l_rows = (sub_mat.logical_rows > 0) ? sub_mat.logical_rows : sub_mat.rows;
        const uint64_t dst_va = (M == 1)
            ? (sc_va(sc_.qkvg_off) + static_cast<size_t>(dst_col_off) * sizeof(float))
            : sc_va(sc_.mlp_gu_off);
        bool proj_ok = false;
        if (sub_mat.kind == DevMatKind::Had128S4H75) {
          proj_ok = emit_had128s4_linear(sub_mat, sc_va(sc_.norm_f32_off),
                                         sc_va(sc_.act_q8_qs_off), sc_va(sc_.act_q8_d_off),
                                         dst_va, 0, has_lora_sub, 0ull, sub_had_preq);
        } else {
#if !defined(ANNUL_HAS_CATALYST_METAL) || !ANNUL_HAS_CATALYST_METAL
          const uint64_t sub_qs =
              (sub_mat.kind == DevMatKind::Q8Soa || (want_mxfp4_q8 && sub_mat.kind == DevMatKind::Mxfp4Soa))
                  ? sc_va(sc_.act_q8_qs_off)
                  : 0ull;
          const uint64_t sub_qd = (sub_qs != 0ull) ? sc_va(sc_.act_q8_d_off) : 0ull;
#else
          const uint64_t sub_qs = 0ull, sub_qd = 0ull;
#endif
          proj_ok = emit_linear_aql(burst, sub_mat,
                                    sc_va(sc_.norm_f32_off), sc_va(sc_.act_f16_off), sc_va(sc_.act_bf16_off),
                                    sub_qs, sub_qd, dst_va, M, 0, err);
        }
        if (!proj_ok) return false;
        if (M > 1) {
          return emit(k_.copy_cols_f32,
                      static_cast<uint32_t>((l_rows + 255) / 256),
                      static_cast<uint32_t>(M), 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(dst_va, err) &&
                               kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(l_rows, err) &&
                               kp.push<int32_t>(dst_col_off, err) &&
                               kp.push<int32_t>(dst_stride, err);
                      });
        }
        return true;
      };

      // 3. Active transformer layer visits (52 bare or 76 with 3-pass L20..32 GlimmerLoopCtrls)
#if defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
      fitq2_ze_cur_iu4_ = false;
#endif
      for (int32_t li = 0; li < n_active; ++li) {
        const auto& vspec = (*active_visits)[static_cast<size_t>(li)];
        const int32_t l = vspec.layer;
#if defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
        fitq2_ze_cur_iu4_ = fitq2_ze_iu4_layer_enabled(l, M);
#endif
        const auto& dl = dev_layers_[static_cast<size_t>(l)];
        const RuntimeDevLoraLayer* rt_l =
            (runtime_lora_loaded_ && static_cast<size_t>(l) < runtime_lora_dev_layers_.size() &&
             runtime_lora_dev_layers_[static_cast<size_t>(l)].has_any)
                ? &runtime_lora_dev_layers_[static_cast<size_t>(l)]
                : nullptr;
        const bool swa = vspec.is_swa;
        const bool tq4 = layer_kv_tq4(l);
        const int32_t swa_win = swa ? arch_.sliding_window : 0;
        const int32_t swa_cap = swa ? swa_ring_cap_ : 0;
        const float theta = arch_.layer_rope_theta[static_cast<size_t>(l)];
        const int32_t full_page_toks =
            (swa || !opts_.elastic_kv)
                ? 0
                : static_cast<int32_t>((full_is_hi_[static_cast<size_t>(l)] != 0u)
                                           ? full_hi_geom_.page_tokens
                                           : full_lo_geom_.page_tokens);
        (void)full_page_toks;
        const int32_t tq4_row_b = static_cast<int32_t>(tq4 ? tq4_kv_row_bytes_ : 0u);
        const int32_t is_bidir = (mode == ForwardMode::SoloSpecDraft) ? 1 : 0;

        uint64_t kc_single = 0, vc_single = 0, kp_batched = 0, vp_batched = 0;
        if (!is_batched) {
          const auto& s = slots_[static_cast<size_t>(single_slot_id)];
          const auto [kva, vva] = slot_visit_kv_vas(s, vspec.kv_visit_idx);
          kc_single = kva;
          vc_single = vva;
        } else {
          kp_batched = slot_k_base_va + static_cast<size_t>(vspec.kv_visit_idx) * static_cast<size_t>(M) * sizeof(uint64_t);
          vp_batched = slot_v_base_va + static_cast<size_t>(vspec.kv_visit_idx) * static_cast<size_t>(M) * sizeof(uint64_t);
        }

        std::chrono::steady_clock::time_point tp0{};
        if (opts_.profile_phases) {
          if (!burst.flush(err)) return false;
          tp0 = std::chrono::steady_clock::now();
        }

        if (vspec.save_prelude) {
          if (!emit(k_.loop_copy_rms, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.h_off), err) &&
                             kp.push_ptr(loop_prelude_va, err) &&
                             kp.push_ptr(0ull, err) &&
                             kp.push<int32_t>(0, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                             kp.push<float>(kLoopCtrlEps, err);
                    })) {
            return false;
          }
        }
        if (vspec.reload_prelude) {
          had128_norm_ready = false;
          fitq2_norm_ready = false;
          fitq2_norm_is_s4 = false;
          if (!emit(k_.loop_copy_rms, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(loop_prelude_va, err) &&
                             kp.push_ptr(sc_va(sc_.h_off), err) &&
                             kp.push_ptr(0ull, err) &&
                             kp.push<int32_t>(0, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                             kp.push<float>(kLoopCtrlEps, err);
                    })) {
            return false;
          }
        }

        // 3a. Fused Q + Gate + K + V projection (+ optional 4-site GlimmerLoopCtrls on pass >= 2)
        const bool layer_has_lora = (rt_l != nullptr) || (M_lora > 0);
        if (vspec.use_ctrl) {
          had128_norm_ready = false;
          fitq2_norm_ready = false;
          fitq2_norm_is_s4 = false;
          const auto& lcl = dev_loop_layers_[static_cast<size_t>(l - loop_start_)];
          const int32_t loop_span = loop_end_ - loop_start_;
          const int32_t qkvg_stride = 2 * qdim + 2 * kvdim;
          if (!emit(k_.loop_messages, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(loop_prev_states_va, err) &&
                             kp.push_ptr(lcl.query_va, err) &&
                             kp.push_ptr(loop_msgs_va, err) &&
                             kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(loop_span, err) &&
                             kp.push<int32_t>(D, err);
                    })) {
            return false;
          }
          const DevMatrix sub_q = dl.is_mixa_split ? dl.mixa_q : slice_dev_matrix_rows(dl.qkvg, 0, qdim);
          const DevMatrix sub_gate = dl.is_mixa_split ? dl.mixa_gate : slice_dev_matrix_rows(dl.qkvg, qdim, qdim);
          const DevMatrix sub_k = dl.is_mixa_split ? slice_dev_matrix_rows(dl.mixa_kv, 0, kvdim)
                                                   : slice_dev_matrix_rows(dl.qkvg, 2 * qdim, kvdim);
          const DevMatrix sub_v = dl.is_mixa_split ? slice_dev_matrix_rows(dl.mixa_kv, kvdim, kvdim)
                                                   : slice_dev_matrix_rows(dl.qkvg, 2 * qdim + kvdim, kvdim);
          if (!emit_loop_ctrl_site(lcl, sc_va(sc_.h_off), 0, loop_ctrl_x_va) ||
              !emit_norm_and_qkvg_subproj(loop_ctrl_x_va, dl.input_ln, sub_q, 0, qkvg_stride, layer_has_lora) ||
              !emit_norm_and_qkvg_subproj(sc_va(sc_.h_off), dl.input_ln, sub_gate, qdim, qkvg_stride, layer_has_lora) ||
              !emit_loop_ctrl_site(lcl, sc_va(sc_.h_off), 1, loop_ctrl_x_va) ||
              !emit_norm_and_qkvg_subproj(loop_ctrl_x_va, dl.input_ln, sub_k, 2 * qdim, qkvg_stride, layer_has_lora) ||
              !emit_loop_ctrl_site(lcl, sc_va(sc_.h_off), 2, loop_ctrl_x_va) ||
              !emit_norm_and_qkvg_subproj(loop_ctrl_x_va, dl.input_ln, sub_v, 2 * qdim + kvdim, qkvg_stride, layer_has_lora)) {
            return false;
          }
        } else if (dl.qkvg.kind == DevMatKind::Had128S4H75) {
          const bool qkvg_preq = had128_norm_ready;
          had128_norm_ready = false;
          if (!emit_had128s4_linear(dl.qkvg, sc_va(sc_.norm_f32_off),
                                    sc_va(sc_.act_q8_qs_off), sc_va(sc_.act_q8_d_off),
                                    sc_va(sc_.qkvg_off), 0, layer_has_lora, sc_va(sc_.mlp_gu_off), qkvg_preq)) {
            return false;
          }
        } else if (can_iu4(l, dl.qkvg, layer_has_lora)) {
          if (!emit_iu4_quant(sc_va(sc_.norm_f32_off), sc_va(sc_.act_q8_qs_off),
                              sc_va(sc_.act_q8_d_off), D) ||
              !emit_iu4_gemm(dl.qkvg, sc_va(sc_.act_q8_qs_off), sc_va(sc_.act_q8_d_off),
                             sc_va(sc_.qkvg_off), 0)) {
            return false;
          }
        } else if (dl.is_mixa_split) {
          const int32_t qkvg_stride = 2 * qdim + 2 * kvdim;
          const bool want_qg_iu4 = can_fitq2_iu4(D, layer_has_lora);
          const bool qg_fitq2_preq = fitq2_norm_ready && (fitq2_norm_is_s4 == want_qg_iu4);
          fitq2_norm_ready = false;
          fitq2_norm_is_s4 = false;
          if (!emit_mixa_proj_pair_strided(burst, dl.mixa_q, dl.mixa_gate,
                                           sc_va(sc_.norm_f32_off), sc_va(sc_.act_f16_off), sc_va(sc_.act_bf16_off),
                                           sc_va(sc_.act_q8_qs_off), sc_va(sc_.act_q8_d_off),
                                           sc_va(sc_.qkvg_off), M, 0, qdim, qkvg_stride, err,
                                           qg_fitq2_preq, want_qg_iu4, iu4_clip) ||
              !emit_mixa_proj_strided(burst, dl.mixa_kv,
                                      sc_va(sc_.norm_f32_off), sc_va(sc_.act_f16_off), sc_va(sc_.act_bf16_off),
                                      sc_va(sc_.act_q8_qs_off), sc_va(sc_.act_q8_d_off),
                                      sc_va(sc_.qkvg_off), M, 2 * qdim, qkvg_stride, err)) {
            return false;
          }
        } else {
#if !defined(ANNUL_HAS_CATALYST_METAL) || !ANNUL_HAS_CATALYST_METAL
          const uint64_t qkvg_qs =
              (want_mxfp4_q8 && dl.qkvg.kind == DevMatKind::Mxfp4Soa) ? sc_va(sc_.act_q8_qs_off) : 0ull;
          const uint64_t qkvg_qd =
              (want_mxfp4_q8 && dl.qkvg.kind == DevMatKind::Mxfp4Soa) ? sc_va(sc_.act_q8_d_off) : 0ull;
#else
          const uint64_t qkvg_qs = 0ull, qkvg_qd = 0ull;
#endif
          if (!emit_linear_aql(burst, dl.qkvg,
                               sc_va(sc_.norm_f32_off), sc_va(sc_.act_f16_off), sc_va(sc_.act_bf16_off),
                               qkvg_qs, qkvg_qd, sc_va(sc_.qkvg_off), M, 0, err)) {
            return false;
          }
        }
        if (rt_l) {
          const int32_t qkvg_stride = 2 * qdim + 2 * kvdim;
          const uint64_t x_f32_rt = sc_va(sc_.norm_f32_off);
          const uint64_t x_f16_rt = sc_va(sc_.act_f16_off);
          const uint64_t y_qkvg_rt = sc_va(sc_.qkvg_off);
          if (!emit_runtime_lora_sites(burst, rt_l, MuseRuntimeLoraProj::Q, x_f32_rt, x_f16_rt,
                                       y_qkvg_rt, qkvg_stride, M, err) ||
              !emit_runtime_lora_sites(burst, rt_l, MuseRuntimeLoraProj::AttnGate, x_f32_rt, x_f16_rt,
                                       y_qkvg_rt + static_cast<size_t>(qdim) * sizeof(float), qkvg_stride, M, err) ||
              !emit_runtime_lora_sites(burst, rt_l, MuseRuntimeLoraProj::K, x_f32_rt, x_f16_rt,
                                       y_qkvg_rt + static_cast<size_t>(2 * qdim) * sizeof(float), qkvg_stride, M, err) ||
              !emit_runtime_lora_sites(burst, rt_l, MuseRuntimeLoraProj::V, x_f32_rt, x_f16_rt,
                                       y_qkvg_rt + static_cast<size_t>(2 * qdim + kvdim) * sizeof(float), qkvg_stride, M, err)) {
            return false;
          }
        }
        if (M_lora > 0 && static_cast<size_t>(l) < solospec_dev_layers_.size()) {
          const auto& ll = solospec_dev_layers_[static_cast<size_t>(l)];
          const int32_t qkvg_stride = 2 * qdim + 2 * kvdim;
          const uint64_t x_f32_lora =
              sc_va(sc_.norm_f32_off) + static_cast<size_t>(lora_start_row) * D * sizeof(float);
          const uint64_t x_f16_lora =
              sc_va(sc_.act_f16_off) + static_cast<size_t>(lora_start_row) * D * sizeof(uint16_t);
          const uint64_t y_qkvg_lora =
              sc_va(sc_.qkvg_off) + static_cast<size_t>(lora_start_row) * qkvg_stride * sizeof(float);
          if (!emit_lora_add(burst, ll.q, x_f32_lora, x_f16_lora, y_qkvg_lora, qkvg_stride, M_lora, err) ||
              !emit_lora_add(burst, ll.gate, x_f32_lora, x_f16_lora,
                             y_qkvg_lora + static_cast<size_t>(qdim) * sizeof(float), qkvg_stride, M_lora, err) ||
              !emit_lora_add(burst, ll.k, x_f32_lora, x_f16_lora,
                             y_qkvg_lora + static_cast<size_t>(2 * qdim) * sizeof(float), qkvg_stride, M_lora, err) ||
              !emit_lora_add(burst, ll.v, x_f32_lora, x_f16_lora,
                             y_qkvg_lora + static_cast<size_t>(2 * qdim + kvdim) * sizeof(float), qkvg_stride, M_lora, err)) {
            return false;
          }
        }

        // 3b. QK-Norm + RoPE/NoPE + KV write (Tree/Meta vs Contiguous/Legacy)
        if (use_graph_meta && !is_prefill_fa2) {
          if (tq4) {
            if (!emit(k_.qk_norm_rope_kv_tree_tq4,
                      static_cast<uint32_t>(arch_.n_heads + arch_.n_kv_heads),
                      static_cast<uint32_t>(M), 1, 32, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                               kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                               kp.push_ptr(kp_batched, err) && kp.push_ptr(vp_batched, err) &&
                               kp.push_ptr(dev_rope_va, err) && kp.push_ptr(dev_kv_va, err) &&
                               kp.push_ptr(dev_base_va, err) &&
                               kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                               kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_cap, err) &&
                               kp.push<int32_t>(tq4_row_b, err) &&
                               kp.push<float>(theta, err) && kp.push<float>(arch_.rms_norm_eps, err) &&
                               kp.push<float>(arch_.qk_scale_factor, err)
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
                               && kp.push<int32_t>(full_page_toks, err)
#endif
                            ;
                      })) {
              return false;
            }
          } else {
            if (!emit(k_.qk_norm_rope_kv_tree,
                      static_cast<uint32_t>(arch_.n_heads + arch_.n_kv_heads),
                      static_cast<uint32_t>(M), 1, 64, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                               kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                               kp.push_ptr(kp_batched, err) && kp.push_ptr(vp_batched, err) &&
                               kp.push_ptr(dev_rope_va, err) && kp.push_ptr(dev_kv_va, err) &&
                               kp.push_ptr(dev_base_va, err) &&
                               kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                               kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_cap, err) &&
                               kp.push<float>(theta, err) && kp.push<float>(arch_.rms_norm_eps, err) &&
                               kp.push<float>(arch_.qk_scale_factor, err)
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
                               && kp.push<int32_t>(full_page_toks, err)
#endif
                            ;
                      })) {
              return false;
            }
          }
        } else if (tq4) {
          if (!emit(k_.qk_norm_rope_kv_tq4, static_cast<uint32_t>(arch_.n_heads + arch_.n_kv_heads),
                    static_cast<uint32_t>(M), 1, 32, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                             kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                             kp.push_ptr(kp_batched, err) && kp.push_ptr(vp_batched, err) &&
                             kp.push_ptr(slot_pos_va, err) &&
                             kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                             kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_cap, err) &&
                             kp.push<int32_t>(tq4_row_b, err) &&
                             kp.push<float>(theta, err) && kp.push<float>(arch_.rms_norm_eps, err) &&
                             kp.push<float>(arch_.qk_scale_factor, err)
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
                             && kp.push<int32_t>(full_page_toks, err)
#endif
                          ;
                    })) {
            return false;
          }
        } else {
          if (!emit(k_.qk_norm_rope_kv, static_cast<uint32_t>(arch_.n_heads + arch_.n_kv_heads),
                    static_cast<uint32_t>(M), 1, 64, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                             kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                             kp.push_ptr(kp_batched, err) && kp.push_ptr(vp_batched, err) &&
                             kp.push_ptr(slot_pos_va, err) &&
                             kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                             kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_cap, err) &&
                             kp.push<float>(theta, err) && kp.push<float>(arch_.rms_norm_eps, err) &&
                             kp.push<float>(arch_.qk_scale_factor, err)
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
                             && kp.push<int32_t>(full_page_toks, err)
#endif
                          ;
                    })) {
            return false;
          }
        }

        // Update 64-token NoPE page centroids for full-attention layers when sparse prefill is enabled.
        [[maybe_unused]] uint64_t k_cent_va = 0ull;
        [[maybe_unused]] int32_t n_valid_cent_pages = 0;
        if (!is_batched && !swa && tq4 && opts_.prefill_sparse_pages > 0 &&
            k_.build_kv_page_centroids_tq4 != nullptr) {
          const auto& s = slots_[static_cast<size_t>(single_slot_id)];
          if (s.full_k_centroids_buf.va != 0ull) {
            const size_t max_pages = (static_cast<size_t>(opts_.max_ctx) + 63u) / 64u;
            const size_t cent_layer_b = max_pages * static_cast<size_t>(arch_.n_kv_heads) * 144u;
            k_cent_va = s.full_k_centroids_buf.va + static_cast<size_t>(vspec.full_pool_slot) * cent_layer_b;
            const int32_t p_beg = pos0 >> 6;
            const int32_t p_end = (pos0 + M) >> 6;
            n_valid_cent_pages = p_end;
            if (p_end > p_beg) {
              if (!emit(k_.build_kv_page_centroids_tq4,
                        static_cast<uint32_t>(p_end - p_beg),
                        static_cast<uint32_t>(arch_.n_kv_heads), 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(kc_single, err) &&
                                 kp.push_ptr(k_cent_va, err) &&
                                 kp.push<int32_t>(p_beg, err) &&
                                 kp.push<int32_t>(p_end - p_beg, err) &&
                                 kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                 kp.push<int32_t>(tq4_row_b, err);
                        })) {
                return false;
              }
            }
          }
        }

        // Exact Layer-51 Tail-Only Skip: on non-final prefill chunks (n_logit_rows == 0),
        // once the last layer's K/V are written above, no downstream layer or lm_head reads its
        // attention/o_proj/MLP output, so skipping 3c..3g is 100% mathematically bit-exact.
        if ((li + 1 == n_active) && (n_logit_rows == 0) && !is_batched &&
            (mode == ForwardMode::Standard) && !capture_ss_tap &&
            (!dflash2_loaded_ || static_cast<size_t>(l) >= df_tap_index_.size() ||
             df_tap_index_[static_cast<size_t>(l)] < 0)) {
          if (opts_.profile_phases) {
            if (!burst.flush(err)) return false;
            prof_attn += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
          }
          continue;
        }

        // 3c. GQA Attention + Fused * sigmoid(gate) -> attn_out + act_f16/bf16 (or fused Had128/FITQ2)
        bool attn_had128_preq = false;
        bool attn_fitq2_preq = false;
        bool attn_fitq2_is_s4 = false;
        if (use_wmma_attn) {
          if (is_prefill_fa2) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
            const int32_t G = arch_.n_heads / arch_.n_kv_heads;
            const GpuKernelInfo* fa2_mpp = tq4 ? k_.gqa16_prefill_fa2_mpp_tq4 : k_.gqa16_prefill_fa2_mpp;
            const int32_t M_pad = (M + 3) & ~3;
            const size_t q_f16_bytes = static_cast<size_t>(M_pad) * static_cast<size_t>(arch_.n_heads) * 128u * 2u;
            const size_t delta_bytes = static_cast<size_t>(M) * static_cast<size_t>(arch_.dim) * sizeof(float);
            if (fa2_mpp != nullptr && k_.pack_q_f16 != nullptr &&
                G == 16 && arch_.head_dim == 128 && q_f16_bytes <= delta_bytes) {
              const uint64_t q_f16_va = sc_va(sc_.delta_off);
              const uint32_t q_blocks = static_cast<uint32_t>(M_pad >> 2);
              if (!emit(k_.pack_q_f16, static_cast<uint32_t>(arch_.n_kv_heads) * q_blocks,
                        1, 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                 kp.push_ptr(q_f16_va, err) &&
                                 kp.push<int32_t>(M, err) && kp.push<int32_t>(M_pad, err) &&
                                 kp.push<int32_t>(arch_.n_heads, err) &&
                                 kp.push<int32_t>(arch_.n_kv_heads, err);
                        }) ||
                  !emit(fa2_mpp, static_cast<uint32_t>(arch_.n_kv_heads),
                        q_blocks, 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                 kp.push_ptr(q_f16_va, err) &&
                                 kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                 kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                                 kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(M_pad, err) &&
                                 kp.push<int32_t>(arch_.n_heads, err) &&
                                 kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                 kp.push<int32_t>(arch_.head_dim, err) &&
                                 kp.push<int32_t>(swa_win, err) &&
                                 kp.push<int32_t>(swa_cap, err) &&
                                 kp.push<int32_t>(tq4 ? tq4_row_b : 0, err) &&
                                 kp.push<int32_t>(full_page_toks, err);
                        })) {
                return false;
              }
            } else {
              const uint32_t gx_fa2 = static_cast<uint32_t>(arch_.n_kv_heads * ((G + 1) / 2));
              const uint32_t gy_fa2 = static_cast<uint32_t>((M + 15) / 16);
              if (tq4) {
                if (!emit(k_.gqa16_prefill_fa2_tq4, gx_fa2, gy_fa2, 1, 256, 1, 1,
                          [&](GpuArgPacker& kp) {
                            return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                   kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                   kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                                   kp.push_ptr(0ull, err) &&
                                   kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                                   kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                                   kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                                   kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                   kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                   kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                   kp.push<int32_t>(swa_cap, err) && kp.push<int32_t>(tq4_row_b, err) &&
                                   kp.push<int32_t>(full_page_toks, err);
                          })) {
                  return false;
                }
              } else {
                if (!emit(k_.gqa16_prefill_fa2, gx_fa2, gy_fa2, 1, 256, 1, 1,
                          [&](GpuArgPacker& kp) {
                            return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                   kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                   kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                                   kp.push_ptr(0ull, err) &&
                                   kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                                   kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                                   kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                                   kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                   kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                   kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                   kp.push<int32_t>(swa_cap, err) && kp.push<int32_t>(full_page_toks, err);
                          })) {
                  return false;
                }
              }
            }
#else
            const int32_t G = arch_.n_heads / arch_.n_kv_heads;
            const uint32_t gx_fa2 = static_cast<uint32_t>(arch_.n_kv_heads * ((G + 3) / 4));
            const uint32_t gy_fa2 = static_cast<uint32_t>((M + 15) / 16);
            if (tq4) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
              const bool use_sparse_fa2 =
                  (!swa) && (opts_.prefill_sparse_pages > 0) &&
                  (k_.gqa16_prefill_fa2_tq4_w8_sparse != nullptr) &&
                  (k_.select_sparse_pages_tq4 != nullptr) &&
                  (k_cent_va != 0ull) &&
                  (n_valid_cent_pages > 18 + opts_.prefill_sparse_pages) &&
                  ((pos0 + M) > (18 + opts_.prefill_sparse_pages) * 64);
              if (use_sparse_fa2) {
                const uint32_t gx_sp = static_cast<uint32_t>(arch_.n_kv_heads * ((G + 7) / 8));
                // Reuse idle sc_.delta_off scratch (M*D*4 >= 54 MiB at M=2048) for WG block lists (~320 KiB).
                const size_t n_wgs = static_cast<size_t>(gx_sp) * static_cast<size_t>(gy_fa2);
                const uint64_t sel_blks_va = sc_va(sc_.delta_off);
                const uint64_t sel_cnts_va = sel_blks_va + align_up(n_wgs * 320u * sizeof(uint16_t), 256u);
                if (!emit(k_.select_sparse_pages_tq4, gx_sp, gy_fa2, 1, 256u, 1, 1,
                          [&](GpuArgPacker& kp) {
                            return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                   kp.push_ptr(k_cent_va, err) &&
                                   kp.push_ptr(sel_blks_va, err) &&
                                   kp.push_ptr(sel_cnts_va, err) &&
                                   kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                   kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                   kp.push<int32_t>(n_valid_cent_pages, err) &&
                                   kp.push<int32_t>(opts_.prefill_sparse_pages, err);
                          }) ||
                    !emit(k_.gqa16_prefill_fa2_tq4_w8_sparse, gx_sp, gy_fa2, 1, 256u, 1, 1,
                          [&](GpuArgPacker& kp) {
                            return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                   kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                   kp.push_ptr(sel_blks_va, err) &&
                                   kp.push_ptr(sel_cnts_va, err) &&
                                   kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                                   kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                                   kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                                   kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                   kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                   kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(tq4_row_b, err);
                          })) {
                  return false;
                }
              } else {
#endif
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
              const bool use_w8_hads4 =
                  (k_.gqa16_prefill_fa2_tq4_w8_hads4 != nullptr) &&
                  (dl.o_proj.kind == DevMatKind::Had128S4H75) &&
                  !layer_has_lora &&
                  can_had128_iu4(dl.o_proj.cols, layer_has_lora) &&
                  (dl.o_proj.cols == qdim) &&
                  (arch_.head_dim == 128);
              if (use_w8_hads4) {
                const uint32_t gx_w8 = static_cast<uint32_t>(arch_.n_kv_heads * ((G + 7) / 8));
                const uint64_t o_x_gs_va = sc_va(sc_.act_q8_d_off) +
                    static_cast<size_t>(M) * static_cast<size_t>(qdim >> 7) * sizeof(float);
                if (!emit(k_.gqa16_prefill_fa2_tq4_w8_hads4, gx_w8, gy_fa2, 1, 256u, 1, 1,
                          [&](GpuArgPacker& kp) {
                            return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                   kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                   kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                                   kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                                   kp.push_ptr(o_x_gs_va, err) &&
                                   kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                   kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                   kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                   kp.push<int32_t>(swa_cap, err) && kp.push<int32_t>(tq4_row_b, err) &&
                                   kp.push<float>(iu4_clip, err);
                          })) {
                  return false;
                }
                attn_had128_preq = true;
              } else if ((dl.o_proj.kind == DevMatKind::Fitq2) &&
                         !layer_has_lora &&
                         (dl.o_proj.cols == qdim) &&
                         ((dl.o_proj.logical_cols == 0) || (dl.o_proj.logical_cols == qdim)) &&
                         (arch_.head_dim == 128) &&
                         ((can_fitq2_iu4(qdim, layer_has_lora) && k_.gqa16_prefill_fa2_tq4_w8_fitq2_s4 != nullptr) ||
                          (k_.gqa16_prefill_fa2_tq4_w8_fitq2 != nullptr))) {
                const bool use_o_s4 = can_fitq2_iu4(qdim, layer_has_lora) &&
                                      (k_.gqa16_prefill_fa2_tq4_w8_fitq2_s4 != nullptr);
                const uint32_t gx_w8 = static_cast<uint32_t>(arch_.n_kv_heads * ((G + 7) / 8));
                const uint64_t o_x_fq8 = exl3_scratch_buf_.va + exl3i8_x_q8_off_;
                const uint64_t o_x_fds = exl3_scratch_buf_.va + exl3i8_x_d_off_;
                if (!emit(use_o_s4 ? k_.gqa16_prefill_fa2_tq4_w8_fitq2_s4 : k_.gqa16_prefill_fa2_tq4_w8_fitq2,
                          gx_w8, gy_fa2, 1, 256u, 1, 1,
                          [&](GpuArgPacker& kp) {
                            bool ok = kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                      kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                      kp.push_ptr(dl.o_proj.suh_va, err) &&
                                      kp.push_ptr(o_x_fq8, err) && kp.push_ptr(o_x_fds, err) &&
                                      kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                      kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                      kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                      kp.push<int32_t>(swa_cap, err) && kp.push<int32_t>(tq4_row_b, err);
                            if (use_o_s4) ok = ok && kp.push<float>(iu4_clip, err);
                            return ok;
                          })) {
                  return false;
                }
                attn_fitq2_preq = true;
                attn_fitq2_is_s4 = use_o_s4;
              } else {
              const bool use_w8 = (k_.gqa16_prefill_fa2_tq4_w8 != nullptr);
              const GpuKernelInfo* fa2_k = use_w8 ? k_.gqa16_prefill_fa2_tq4_w8 : k_.gqa16_prefill_fa2_tq4;
              const uint32_t gx_tq4 = use_w8 ? static_cast<uint32_t>(arch_.n_kv_heads * ((G + 7) / 8)) : gx_fa2;
              const uint16_t bx_tq4 = use_w8 ? 256u : 128u;
#else
              const GpuKernelInfo* fa2_k = k_.gqa16_prefill_fa2_tq4;
              const uint32_t gx_tq4 = gx_fa2;
              const uint16_t bx_tq4 = 128u;
#endif
              if (!emit(fa2_k, gx_tq4, gy_fa2, 1, bx_tq4, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                 kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                 kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                                 kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                 kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                 kp.push<int32_t>(swa_cap, err) && kp.push<int32_t>(tq4_row_b, err);
                        })) {
                return false;
              }
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
              }
#endif
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
              }
#endif
            } else {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
              if ((k_.gqa16_prefill_fa2_f16_fitq2_s4 != nullptr) &&
                  (dl.o_proj.kind == DevMatKind::Fitq2) &&
                  can_fitq2_iu4(qdim, layer_has_lora) &&
                  (dl.o_proj.cols == qdim) &&
                  ((dl.o_proj.logical_cols == 0) || (dl.o_proj.logical_cols == qdim)) &&
                  (arch_.head_dim == 128)) {
                const uint64_t o_x_fq4 = exl3_scratch_buf_.va + exl3i8_x_q8_off_;
                const uint64_t o_x_fds = exl3_scratch_buf_.va + exl3i8_x_d_off_;
                if (!emit(k_.gqa16_prefill_fa2_f16_fitq2_s4, gx_fa2, gy_fa2, 1, 128, 1, 1,
                          [&](GpuArgPacker& kp) {
                            return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                   kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                   kp.push_ptr(dl.o_proj.suh_va, err) &&
                                   kp.push_ptr(o_x_fq4, err) && kp.push_ptr(o_x_fds, err) &&
                                   kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                   kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                   kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                   kp.push<int32_t>(swa_cap, err) && kp.push<float>(iu4_clip, err);
                          })) {
                  return false;
                }
                attn_fitq2_preq = true;
                attn_fitq2_is_s4 = true;
              } else
#endif
              if (!emit(k_.gqa16_prefill_fa2, gx_fa2, gy_fa2, 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                 kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                 kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                                 kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                 kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                 kp.push<int32_t>(swa_cap, err);
                        })) {
                return false;
              }
            }
#endif
          } else if (use_graph_meta) {
            if (use_shared_tree64) {
              const int32_t full_n_splits = (swa_win == 0) ? full_tree_n_splits : n_splits_launch;
              const uint64_t dev_nsplits_wide_va =
                  (full_n_splits != n_splits_launch) ? 0ull : dev_nsplits_va;
              const bool use_sp = (full_n_splits > 1);
              const uint64_t op_va = use_sp ? sc_va(sc_.flash_o_off) : 0ull;
              const uint64_t mp_va = use_sp ? sc_va(sc_.flash_m_off) : 0ull;
              const uint64_t lp_va = use_sp ? sc_va(sc_.flash_l_off) : 0ull;
              const bool ok_sh = emit(
                  tq4 ? k_.gqa16_tree_shared_tq4 : k_.gqa16_tree_shared,
                  static_cast<uint32_t>(arch_.n_kv_heads),
                  static_cast<uint32_t>((M + 7) / 8),
                  static_cast<uint32_t>(full_n_splits),
                  256, 1, 1,
                  [&](GpuArgPacker& kp) {
                    bool ok = kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                              kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                              kp.push_ptr(kp_batched, err) && kp.push_ptr(vp_batched, err) &&
                              kp.push_ptr(dev_rope_va, err) && kp.push_ptr(dev_base_va, err) &&
                              kp.push_ptr(dev_mask64_va, err) &&
                              kp.push_ptr(dev_rbp_va, err) && kp.push_ptr(dev_rto_va, err) &&
                              kp.push_ptr(dev_rtl_va, err) && kp.push_ptr(dev_nsplits_wide_va, err) &&
                              kp.push_ptr(use_sp ? 0ull : sc_va(sc_.attn_out_off), err) &&
                              kp.push_ptr(use_sp ? 0ull : sc_va(sc_.act_f16_off), err) &&
                              kp.push_ptr(use_sp ? 0ull : sc_va(sc_.act_bf16_off), err) &&
                              kp.push_ptr(op_va, err) && kp.push_ptr(mp_va, err) && kp.push_ptr(lp_va, err) &&
                              kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                              kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                              kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                              kp.push<int32_t>(swa_cap, err);
                    if (tq4) ok = ok && kp.push<int32_t>(tq4_row_b, err);
                    return ok && kp.push<int32_t>(full_n_splits, err) && kp.push<int32_t>(is_bidir, err)
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
                           && kp.push<int32_t>(full_page_toks, err)
#endif
                        ;
                  });
              if (!ok_sh) return false;
              if (use_sp &&
                  !emit(k_.gqa16_flash_reduce_gate_meta, static_cast<uint32_t>(arch_.n_heads),
                        static_cast<uint32_t>(M), 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                 kp.push_ptr(sc_va(sc_.flash_o_off), err) &&
                                 kp.push_ptr(sc_va(sc_.flash_m_off), err) &&
                                 kp.push_ptr(sc_va(sc_.flash_l_off), err) &&
                                 kp.push_ptr(dev_nsplits_wide_va, err) &&
                                 kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                                 kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                                 kp.push<int32_t>(arch_.n_kv_heads, err) && kp.push<int32_t>(arch_.head_dim, err) &&
                                 kp.push<int32_t>(full_n_splits, err) &&
                                 kp.push<int32_t>(tq4 ? 1 : 0, err);
                        })) {
                return false;
              }
            } else
            if (n_splits_launch > 1) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
              const bool split_ok =
                  tq4 ? emit(k_.gqa16_flash_split_tree_tq4, static_cast<uint32_t>(arch_.n_kv_heads),
                             static_cast<uint32_t>(M), static_cast<uint32_t>(n_splits_launch), 128, 1, 1,
                             [&](GpuArgPacker& kp) {
                               return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                      kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                      kp.push_ptr(kp_batched, err) && kp.push_ptr(vp_batched, err) &&
                                      kp.push_ptr(dev_rope_va, err) && kp.push_ptr(dev_mask_va, err) &&
                                      kp.push_ptr(dev_base_va, err) &&
                                      kp.push_ptr(sc_va(sc_.flash_o_off), err) &&
                                      kp.push_ptr(sc_va(sc_.flash_m_off), err) &&
                                      kp.push_ptr(sc_va(sc_.flash_l_off), err) &&
                                      kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                      kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                      kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                      kp.push<int32_t>(swa_cap, err) && kp.push<int32_t>(tq4_row_b, err) &&
                                      kp.push<int32_t>(n_splits_launch, err) &&
                                      kp.push<int32_t>(full_page_toks, err) && kp.push<int32_t>(is_bidir, err);
                             })
                      : emit(k_.gqa16_flash_split_tree, static_cast<uint32_t>(arch_.n_kv_heads),
                             static_cast<uint32_t>(M), static_cast<uint32_t>(n_splits_launch), 128, 1, 1,
                             [&](GpuArgPacker& kp) {
                               return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                      kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                      kp.push_ptr(kp_batched, err) && kp.push_ptr(vp_batched, err) &&
                                      kp.push_ptr(dev_rope_va, err) && kp.push_ptr(dev_mask_va, err) &&
                                      kp.push_ptr(dev_base_va, err) &&
                                      kp.push_ptr(sc_va(sc_.flash_o_off), err) &&
                                      kp.push_ptr(sc_va(sc_.flash_m_off), err) &&
                                      kp.push_ptr(sc_va(sc_.flash_l_off), err) &&
                                      kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                      kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                      kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                      kp.push<int32_t>(swa_cap, err) && kp.push<int32_t>(n_splits_launch, err) &&
                                      kp.push<int32_t>(full_page_toks, err) && kp.push<int32_t>(is_bidir, err);
                             });
              if (!split_ok ||
                  !emit(k_.gqa16_flash_reduce_gate, static_cast<uint32_t>(arch_.n_heads),
                        static_cast<uint32_t>(M), 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                 kp.push_ptr(sc_va(sc_.flash_o_off), err) &&
                                 kp.push_ptr(sc_va(sc_.flash_m_off), err) &&
                                 kp.push_ptr(sc_va(sc_.flash_l_off), err) &&
                                 kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                                 kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                                 kp.push<int32_t>(arch_.n_kv_heads, err) && kp.push<int32_t>(arch_.head_dim, err) &&
                                 kp.push<int32_t>(n_splits_launch, err) &&
                                 kp.push<int32_t>(tq4 ? 1 : 0, err);
                        })) {
                return false;
              }
#else
              const bool split_ok =
                  tq4 ? emit(k_.gqa16_flash_split_tree_tq4, static_cast<uint32_t>(arch_.n_kv_heads),
                             static_cast<uint32_t>(M), static_cast<uint32_t>(n_splits_launch), 128, 1, 1,
                             [&](GpuArgPacker& kp) {
                               return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                      kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                      kp.push_ptr(kp_batched, err) && kp.push_ptr(vp_batched, err) &&
                                      kp.push_ptr(dev_rope_va, err) && kp.push_ptr(dev_base_va, err) &&
                                      kp.push_ptr(dev_mask_va, err) && kp.push_ptr(dev_nsplits_va, err) &&
                                      kp.push_ptr(sc_va(sc_.flash_o_off), err) &&
                                      kp.push_ptr(sc_va(sc_.flash_m_off), err) &&
                                      kp.push_ptr(sc_va(sc_.flash_l_off), err) &&
                                      kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                      kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                      kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                      kp.push<int32_t>(swa_cap, err) && kp.push<int32_t>(tq4_row_b, err) &&
                                      kp.push<int32_t>(n_splits_launch, err) && kp.push<int32_t>(is_bidir, err);
                             })
                      : emit(k_.gqa16_flash_split_tree, static_cast<uint32_t>(arch_.n_kv_heads),
                             static_cast<uint32_t>(M), static_cast<uint32_t>(n_splits_launch), 128, 1, 1,
                             [&](GpuArgPacker& kp) {
                               return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                      kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                      kp.push_ptr(kp_batched, err) && kp.push_ptr(vp_batched, err) &&
                                      kp.push_ptr(dev_rope_va, err) && kp.push_ptr(dev_base_va, err) &&
                                      kp.push_ptr(dev_mask_va, err) && kp.push_ptr(dev_nsplits_va, err) &&
                                      kp.push_ptr(sc_va(sc_.flash_o_off), err) &&
                                      kp.push_ptr(sc_va(sc_.flash_m_off), err) &&
                                      kp.push_ptr(sc_va(sc_.flash_l_off), err) &&
                                      kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                      kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                      kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                      kp.push<int32_t>(swa_cap, err) && kp.push<int32_t>(n_splits_launch, err) &&
                                      kp.push<int32_t>(is_bidir, err);
                             });
              if (!split_ok ||
                  !emit(k_.gqa16_flash_reduce_gate_meta, static_cast<uint32_t>(arch_.n_heads),
                        static_cast<uint32_t>(M), 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                 kp.push_ptr(sc_va(sc_.flash_o_off), err) &&
                                 kp.push_ptr(sc_va(sc_.flash_m_off), err) &&
                                 kp.push_ptr(sc_va(sc_.flash_l_off), err) &&
                                 kp.push_ptr(dev_nsplits_va, err) &&
                                 kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                                 kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                                 kp.push<int32_t>(arch_.n_kv_heads, err) && kp.push<int32_t>(arch_.head_dim, err) &&
                                 kp.push<int32_t>(n_splits_launch, err) &&
                                 kp.push<int32_t>(tq4 ? 1 : 0, err);
                        })) {
                return false;
              }
#endif
            } else if (tq4) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
              if (!emit(k_.gqa16_tree_attn_gate_tq4, static_cast<uint32_t>(arch_.n_kv_heads),
                        static_cast<uint32_t>(M), 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                 kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                 kp.push_ptr(kp_batched, err) && kp.push_ptr(vp_batched, err) &&
                                 kp.push_ptr(dev_rope_va, err) && kp.push_ptr(dev_mask_va, err) &&
                                 kp.push_ptr(dev_base_va, err) &&
                                 kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                                 kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                 kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                 kp.push<int32_t>(swa_cap, err) && kp.push<int32_t>(tq4_row_b, err) &&
                                 kp.push<int32_t>(full_page_toks, err) && kp.push<int32_t>(is_bidir, err);
                        })) {
                return false;
              }
#else
              if (!emit(k_.gqa16_tree_attn_gate_tq4, static_cast<uint32_t>(arch_.n_kv_heads),
                        static_cast<uint32_t>(M), 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                 kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                 kp.push_ptr(kp_batched, err) && kp.push_ptr(vp_batched, err) &&
                                 kp.push_ptr(dev_rope_va, err) && kp.push_ptr(dev_base_va, err) &&
                                 kp.push_ptr(dev_mask_va, err) &&
                                 kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                                 kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                 kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                 kp.push<int32_t>(swa_cap, err) && kp.push<int32_t>(tq4_row_b, err) &&
                                 kp.push<int32_t>(is_bidir, err);
                        })) {
                return false;
              }
#endif
            } else {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
              if (!emit(k_.gqa16_tree_attn_gate, static_cast<uint32_t>(arch_.n_kv_heads),
                        static_cast<uint32_t>(M), 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                 kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                 kp.push_ptr(kp_batched, err) && kp.push_ptr(vp_batched, err) &&
                                 kp.push_ptr(dev_rope_va, err) && kp.push_ptr(dev_mask_va, err) &&
                                 kp.push_ptr(dev_base_va, err) &&
                                 kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                                 kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                 kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                 kp.push<int32_t>(swa_cap, err) && kp.push<int32_t>(full_page_toks, err) &&
                                 kp.push<int32_t>(is_bidir, err);
                        })) {
                return false;
              }
#else
              if (!emit(k_.gqa16_tree_attn_gate, static_cast<uint32_t>(arch_.n_kv_heads),
                        static_cast<uint32_t>(M), 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                 kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                 kp.push_ptr(kp_batched, err) && kp.push_ptr(vp_batched, err) &&
                                 kp.push_ptr(dev_rope_va, err) && kp.push_ptr(dev_base_va, err) &&
                                 kp.push_ptr(dev_mask_va, err) &&
                                 kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                                 kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                 kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                 kp.push<int32_t>(swa_cap, err) && kp.push<int32_t>(is_bidir, err);
                        })) {
                return false;
              }
#endif
            }
          } else {
            // Un-graphed batched or non-FA2 <=16 path (preserved)
            if (runtime_n_splits > 1) {
              const bool split_ok =
                  tq4 ? emit(k_.gqa16_flash_split_tq4, static_cast<uint32_t>(arch_.n_kv_heads),
                             static_cast<uint32_t>(M), static_cast<uint32_t>(runtime_n_splits), 128, 1, 1,
                             [&](GpuArgPacker& kp) {
                               return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                      kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                      kp.push_ptr(kp_batched, err) && kp.push_ptr(vp_batched, err) &&
                                      kp.push_ptr(slot_pos_va, err) &&
                                      kp.push_ptr(sc_va(sc_.flash_o_off), err) &&
                                      kp.push_ptr(sc_va(sc_.flash_m_off), err) &&
                                      kp.push_ptr(sc_va(sc_.flash_l_off), err) &&
                                      kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                      kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                      kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                      kp.push<int32_t>(swa_cap, err) && kp.push<int32_t>(tq4_row_b, err) &&
                                      kp.push<int32_t>(runtime_n_splits, err)
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
                                      && kp.push<int32_t>(full_page_toks, err)
#endif
                                   ;
                             })
                      : emit(k_.gqa16_flash_split, static_cast<uint32_t>(arch_.n_kv_heads),
                             static_cast<uint32_t>(M), static_cast<uint32_t>(runtime_n_splits), 128, 1, 1,
                             [&](GpuArgPacker& kp) {
                               return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                      kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                      kp.push_ptr(kp_batched, err) && kp.push_ptr(vp_batched, err) &&
                                      kp.push_ptr(slot_pos_va, err) &&
                                      kp.push_ptr(sc_va(sc_.flash_o_off), err) &&
                                      kp.push_ptr(sc_va(sc_.flash_m_off), err) &&
                                      kp.push_ptr(sc_va(sc_.flash_l_off), err) &&
                                      kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                      kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                      kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                      kp.push<int32_t>(swa_cap, err) && kp.push<int32_t>(runtime_n_splits, err)
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
                                      && kp.push<int32_t>(full_page_toks, err)
#endif
                                   ;
                             });
              if (!split_ok ||
                  !emit(k_.gqa16_flash_reduce_gate, static_cast<uint32_t>(arch_.n_heads),
                        static_cast<uint32_t>(M), 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                 kp.push_ptr(sc_va(sc_.flash_o_off), err) &&
                                 kp.push_ptr(sc_va(sc_.flash_m_off), err) &&
                                 kp.push_ptr(sc_va(sc_.flash_l_off), err) &&
                                 kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                                 kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                                 kp.push<int32_t>(arch_.n_kv_heads, err) && kp.push<int32_t>(arch_.head_dim, err) &&
                                 kp.push<int32_t>(runtime_n_splits, err) &&
                                 kp.push<int32_t>(tq4 ? 1 : 0, err);
                        })) {
                return false;
              }
            } else if (tq4) {
              if (!emit(k_.gqa16_wmma_attn_gate_tq4, static_cast<uint32_t>(arch_.n_kv_heads),
                        static_cast<uint32_t>(M), 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                 kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                 kp.push_ptr(kp_batched, err) && kp.push_ptr(vp_batched, err) &&
                                 kp.push_ptr(slot_pos_va, err) &&
                                 kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                                 kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                 kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                 kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                 kp.push<int32_t>(swa_cap, err) && kp.push<int32_t>(tq4_row_b, err)
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
                                 && kp.push<int32_t>(full_page_toks, err)
#endif
                              ;
                        })) {
                return false;
              }
            } else if (!emit(k_.gqa16_wmma_attn_gate, static_cast<uint32_t>(arch_.n_kv_heads),
                             static_cast<uint32_t>(M), 1, 128, 1, 1,
                             [&](GpuArgPacker& kp) {
                               return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                                      kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                                      kp.push_ptr(kp_batched, err) && kp.push_ptr(vp_batched, err) &&
                                      kp.push_ptr(slot_pos_va, err) &&
                                      kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                                      kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                                      kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                                      kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                      kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                                      kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                                      kp.push<int32_t>(swa_cap, err)
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
                                      && kp.push<int32_t>(full_page_toks, err)
#endif
                                   ;
                             })) {
              return false;
            }
          }
        } else {
          if (!is_linear) {
            err = "MuseGlimmerEngine: SoloSpec tree/draft requires GQA16 head_dim=128";
            return false;
          }
          if (!emit(k_.gqa_generic_attn_gate, static_cast<uint32_t>(arch_.n_heads),
                    static_cast<uint32_t>(M), 1, 128, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.qkvg_off), err) &&
                             kp.push_ptr(kc_single, err) && kp.push_ptr(vc_single, err) &&
                             kp.push_ptr(kp_batched, err) && kp.push_ptr(vp_batched, err) &&
                             kp.push_ptr(slot_pos_va, err) &&
                             kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                             kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                             kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                             kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(arch_.n_heads, err) && kp.push<int32_t>(arch_.n_kv_heads, err) &&
                             kp.push<int32_t>(arch_.head_dim, err) && kp.push<int32_t>(swa_win, err) &&
                             kp.push<int32_t>(swa_cap, err)
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
                             && kp.push<int32_t>(full_page_toks, err)
#endif
                          ;
                    })) {
            return false;
          }
        }

        // 3d. Quantize attn_out -> Had128+g128 Q4 (iu4) or Q8_1 + o_proj (+ optional LoRA O) -> delta_off
        if (dl.o_proj.kind == DevMatKind::Fitq2 &&
            (attn_fitq2_preq || can_fitq2_iu4(dl.o_proj.cols, layer_has_lora))) {
          const int32_t l_rows = (dl.o_proj.logical_rows > 0) ? dl.o_proj.logical_rows : dl.o_proj.rows;
          const int32_t K_pad_o = dl.o_proj.cols;
          const int32_t logical_K_o = (dl.o_proj.logical_cols > 0) ? dl.o_proj.logical_cols : K_pad_o;
          const uint64_t o_x_fq = exl3_scratch_buf_.va + exl3i8_x_q8_off_;
          const uint64_t o_x_fds = exl3_scratch_buf_.va + exl3i8_x_d_off_;
          const uint64_t o_split_tmp = exl3_scratch_buf_.va + exl3_y_rot_f32_off_;
          const bool use_o_iu4 = attn_fitq2_preq ? attn_fitq2_is_s4 : can_fitq2_iu4(K_pad_o, layer_has_lora);
          if (!attn_fitq2_preq) {
            const uint32_t o_prep_gx = static_cast<uint32_t>(((K_pad_o >> 7) + 7) / 8);
            if (!emit(use_o_iu4 ? k_.fitq2_prep_x_s4 : k_.fitq2_prep_x,
                      o_prep_gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        bool ok = kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                                  kp.push_ptr(dl.o_proj.suh_va, err) &&
                                  kp.push_ptr(o_x_fq, err) && kp.push_ptr(o_x_fds, err) &&
                                  kp.push<int32_t>(M, err) && kp.push<int32_t>(logical_K_o, err) &&
                                  kp.push<int32_t>(K_pad_o, err);
                        if (use_o_iu4) ok = ok && kp.push<float>(iu4_clip, err);
                        return ok;
                      })) {
              return false;
            }
          }
          if (!emit_fitq2_linear_prepared_strided(
                  burst, dl.o_proj, o_x_fq, o_x_fds, o_split_tmp,
                  sc_va(sc_.delta_off), M, 0, l_rows, 0, err, use_o_iu4)) {
            return false;
          }
        } else if (dl.o_proj.kind == DevMatKind::Had128S4H75) {
          if (!emit_had128s4_linear(dl.o_proj, sc_va(sc_.attn_out_off),
                                    sc_va(sc_.act_q8_qs_off), sc_va(sc_.act_q8_d_off),
                                    sc_va(sc_.delta_off), 0, layer_has_lora,
                                    sc_va(sc_.mlp_gu_off), attn_had128_preq)) {
            return false;
          }
        } else if (can_iu4(l, dl.o_proj, layer_has_lora)) {
          if (!emit_iu4_quant(sc_va(sc_.attn_out_off), sc_va(sc_.act_q8_qs_off),
                              sc_va(sc_.act_q8_d_off), qdim) ||
              !emit_iu4_gemm(dl.o_proj, sc_va(sc_.act_q8_qs_off), sc_va(sc_.act_q8_d_off),
                             sc_va(sc_.delta_off), 0)) {
            return false;
          }
        } else {
          uint64_t o_qs = 0ull, o_qd = 0ull;
#if !defined(ANNUL_HAS_CATALYST_METAL) || !ANNUL_HAS_CATALYST_METAL
          if ((want_mxfp4_q8 && dl.o_proj.kind == DevMatKind::Mxfp4Soa) || dl.o_proj.kind == DevMatKind::Q8Soa) {
            if (!emit(k_.quant_x_q8_1, static_cast<uint32_t>((qdim / 32 + 7) / 8),
                      static_cast<uint32_t>(M), 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                               kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(qdim, err);
                      })) {
              return false;
            }
            o_qs = sc_va(sc_.act_q8_qs_off);
            o_qd = sc_va(sc_.act_q8_d_off);
          }
#endif
          if (!emit_linear_aql(burst, dl.o_proj,
                               sc_va(sc_.attn_out_off), sc_va(sc_.act_f16_off), sc_va(sc_.act_bf16_off),
                               o_qs, o_qd, sc_va(sc_.delta_off), M, 0, err)) {
            return false;
          }
        }
        if (rt_l) {
          if (!emit_runtime_lora_sites(burst, rt_l, MuseRuntimeLoraProj::O,
                                       sc_va(sc_.attn_out_off), sc_va(sc_.act_f16_off),
                                       sc_va(sc_.delta_off), D, M, err)) {
            return false;
          }
        }
        if (M_lora > 0 && static_cast<size_t>(l) < solospec_dev_layers_.size()) {
          const uint64_t x_f32_o =
              sc_va(sc_.attn_out_off) + static_cast<size_t>(lora_start_row) * qdim * sizeof(float);
          const uint64_t x_f16_o =
              sc_va(sc_.act_f16_off) + static_cast<size_t>(lora_start_row) * qdim * sizeof(uint16_t);
          const uint64_t y_delta_o =
              sc_va(sc_.delta_off) + static_cast<size_t>(lora_start_row) * D * sizeof(float);
          if (!emit_lora_add(burst, solospec_dev_layers_[static_cast<size_t>(l)].o,
                             x_f32_o, x_f16_o, y_delta_o, D, M_lora, err)) {
            return false;
          }
        }

        // 3e. FUSED post_attention_layernorm + residual + pre_feedforward_layernorm (+ Had128 or Q8_1)
        const bool rt_has_mlp_gu_pre = (rt_l != nullptr && rt_l->has_mlp_gu);
        const DevLoraLayer* ss_l_pre =
            (M_lora > 0 && static_cast<size_t>(l) < solospec_dev_layers_.size())
                ? &solospec_dev_layers_[static_cast<size_t>(l)]
                : nullptr;
        const bool ss_has_mlp_gu_pre =
            (ss_l_pre != nullptr && (ss_l_pre->ffn_gate.valid() || ss_l_pre->ffn_up.valid()));
        const bool mlp_gu_has_lora = rt_has_mlp_gu_pre || ss_has_mlp_gu_pre;
        (void)mlp_gu_has_lora;
        const bool use_iu4_mlp_gu = can_iu4(l, dl.mlp_gu, rt_has_mlp_gu_pre);
#if !defined(ANNUL_HAS_CATALYST_METAL) || !ANNUL_HAS_CATALYST_METAL
        const bool has_q8_int8_wmma_pf =
            (k_.q8_wmma16_int8 != nullptr && (k_.q8_wmma32_int8 != nullptr || k_.q8_wmma64_int8 != nullptr));
        const bool skip_pf_f16 = use_iu4_mlp_gu ||
            (dl.mlp_gu.kind == DevMatKind::Had128S4H75 && !rt_has_mlp_gu_pre) ||
            (dl.is_mixa_split && !mlp_gu_has_lora && has_q8_int8_wmma_pf);
#else
        const bool skip_pf_f16 = use_iu4_mlp_gu ||
            (dl.mlp_gu.kind == DevMatKind::Had128S4H75 && !rt_has_mlp_gu_pre);
#endif
        uint64_t pre_ffn_qs = 0ull, pre_ffn_qd = 0ull;
        bool had128_mlp_ready = false;
        bool fitq2_mlp_ready = false;
        bool fitq2_mlp_is_s4 = false;
        const bool mlp_want_fitq2 =
            dl.is_mixa_split &&
            dl.mixa_ffn_gate.kind == DevMatKind::Fitq2 &&
            dl.mixa_ffn_up.kind == DevMatKind::Fitq2 &&
            dl.mixa_ffn_gate.cols == D && dl.mixa_ffn_up.cols == D &&
            ((dl.mixa_ffn_gate.logical_cols == 0) || (dl.mixa_ffn_gate.logical_cols == D)) &&
            ((dl.mixa_ffn_up.logical_cols == 0) || (dl.mixa_ffn_up.logical_cols == D)) &&
            dl.mixa_ffn_gate.suh_va == dl.mixa_ffn_up.suh_va &&
            (D % 128 == 0) &&
            k_.centered_rmsnorm_fitq2_prep_x != nullptr &&
            k_.post_res_pre_norm_fitq2_prep_x != nullptr;
        (void)mlp_want_fitq2;
        if (vspec.use_ctrl) {
          const auto& lcl = dev_loop_layers_[static_cast<size_t>(l - loop_start_)];
          if (!emit(k_.post_res_pre_norm, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.h_off), err) &&
                             kp.push_ptr(sc_va(sc_.delta_off), err) &&
                             kp.push_ptr(dl.post_attn_ln, err) &&
                             kp.push_ptr(0ull, err) &&
                             kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                             kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                             kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                             kp.push<int32_t>(0, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                             kp.push<float>(arch_.post_norm_eps, err) &&
                             kp.push<float>(arch_.rms_norm_eps, err) &&
                             kp.push<int32_t>(1, err);
                    }) ||
              !emit_loop_ctrl_site(lcl, sc_va(sc_.h_off), 3, loop_ctrl_x_va)) {
            return false;
          }
#if !defined(ANNUL_HAS_CATALYST_METAL) || !ANNUL_HAS_CATALYST_METAL
          if (dl.mlp_gu.kind == DevMatKind::Had128S4H75 &&
              k_.centered_rmsnorm_had128 != nullptr && (D % 128 == 0)) {
            const bool use_iu4_m = can_had128_iu4(D, mlp_gu_has_lora);
            const uint64_t pf_f32 = mlp_gu_has_lora ? sc_va(sc_.norm_f32_off) : 0ull;
            const uint64_t x_gs_m = sc_va(sc_.act_q8_d_off) +
                                    static_cast<size_t>(M) * static_cast<size_t>(D >> 7) * sizeof(float);
            if (!emit(k_.centered_rmsnorm_had128, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(loop_ctrl_x_va, err) &&
                               kp.push_ptr(dl.pre_ffn_ln, err) &&
                               kp.push_ptr(pf_f32, err) &&
                               kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                               kp.push_ptr(x_gs_m, err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                               kp.push<float>(arch_.rms_norm_eps, err) &&
                               kp.push<int32_t>(use_iu4_m ? 1 : 0, err) &&
                               kp.push<float>(iu4_clip, err);
                      })) {
              return false;
            }
            had128_mlp_ready = true;
          } else if (mlp_want_fitq2) {
            const bool use_fq_s4_m = can_fitq2_iu4(D, mlp_gu_has_lora) &&
                                     (k_.centered_rmsnorm_fitq2_prep_x_s4 != nullptr);
            const uint64_t pf_f32 = mlp_gu_has_lora ? sc_va(sc_.norm_f32_off) : 0ull;
            const uint64_t x_fq8_m = exl3_scratch_buf_.va + exl3i8_x_q8_off_;
            const uint64_t x_fds_m = exl3_scratch_buf_.va + exl3i8_x_d_off_;
            if (!emit(use_fq_s4_m ? k_.centered_rmsnorm_fitq2_prep_x_s4 : k_.centered_rmsnorm_fitq2_prep_x,
                      static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        bool ok = kp.push_ptr(loop_ctrl_x_va, err) &&
                                  kp.push_ptr(dl.pre_ffn_ln, err) &&
                                  kp.push_ptr(dl.mixa_ffn_gate.suh_va, err) &&
                                  kp.push_ptr(pf_f32, err) &&
                                  kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(x_fq8_m, err) &&
                                  kp.push_ptr(x_fds_m, err) &&
                                  kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                                  kp.push<float>(arch_.rms_norm_eps, err);
                        if (use_fq_s4_m) ok = ok && kp.push<float>(iu4_clip, err);
                        return ok;
                      })) {
              return false;
            }
            fitq2_mlp_ready = true;
            fitq2_mlp_is_s4 = use_fq_s4_m;
          } else if ((!dl.is_mixa_split && !use_iu4_mlp_gu && want_mxfp4_q8 && dl.mlp_gu.kind == DevMatKind::Mxfp4Soa) ||
                     (dl.is_mixa_split && (dl.mixa_ffn_gate.kind == DevMatKind::Q8Soa ||
                                           dl.mixa_ffn_up.kind == DevMatKind::Q8Soa))) {
            pre_ffn_qs = sc_va(sc_.act_q8_qs_off);
            pre_ffn_qd = sc_va(sc_.act_q8_d_off);
            if (!emit(k_.centered_rmsnorm_q8, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(loop_ctrl_x_va, err) &&
                               kp.push_ptr(dl.pre_ffn_ln, err) &&
                               kp.push_ptr(sc_va(sc_.norm_f32_off), err) &&
                               kp.push_ptr(skip_pf_f16 ? 0ull : sc_va(sc_.act_f16_off), err) &&
                               kp.push_ptr(skip_pf_f16 ? 0ull : sc_va(sc_.act_bf16_off), err) &&
                               kp.push_ptr(pre_ffn_qs, err) &&
                               kp.push_ptr(pre_ffn_qd, err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                               kp.push<float>(arch_.rms_norm_eps, err);
                      })) {
              return false;
            }
          } else
#endif
          {
            if (!emit(k_.centered_rmsnorm, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(loop_ctrl_x_va, err) &&
                               kp.push_ptr(dl.pre_ffn_ln, err) &&
                               kp.push_ptr(sc_va(sc_.norm_f32_off), err) &&
                               kp.push_ptr(skip_pf_f16 ? 0ull : sc_va(sc_.act_f16_off), err) &&
                               kp.push_ptr(skip_pf_f16 ? 0ull : sc_va(sc_.act_bf16_off), err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                               kp.push<float>(arch_.rms_norm_eps, err);
                      })) {
              return false;
            }
          }
        } else {
#if !defined(ANNUL_HAS_CATALYST_METAL) || !ANNUL_HAS_CATALYST_METAL
        if (dl.mlp_gu.kind == DevMatKind::Had128S4H75 &&
            k_.post_res_pre_norm_had128 != nullptr && (D % 128 == 0)) {
          const bool use_iu4_m = can_had128_iu4(D, mlp_gu_has_lora);
          const uint64_t pf_f32 = mlp_gu_has_lora ? sc_va(sc_.norm_f32_off) : 0ull;
          const uint64_t x_gs_m = sc_va(sc_.act_q8_d_off) +
                                  static_cast<size_t>(M) * static_cast<size_t>(D >> 7) * sizeof(float);
          if (!emit(k_.post_res_pre_norm_had128, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.h_off), err) &&
                             kp.push_ptr(sc_va(sc_.delta_off), err) &&
                             kp.push_ptr(dl.post_attn_ln, err) &&
                             kp.push_ptr(dl.pre_ffn_ln, err) &&
                             kp.push_ptr(pf_f32, err) &&
                             kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                             kp.push_ptr(x_gs_m, err) &&
                             kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                             kp.push<int32_t>(0, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                             kp.push<float>(arch_.post_norm_eps, err) &&
                             kp.push<float>(arch_.rms_norm_eps, err) &&
                             kp.push<int32_t>(1, err) &&
                             kp.push<int32_t>(use_iu4_m ? 1 : 0, err) &&
                             kp.push<float>(iu4_clip, err);
                    })) {
            return false;
          }
          had128_mlp_ready = true;
        } else if (mlp_want_fitq2) {
          const bool use_fq_s4_m = can_fitq2_iu4(D, mlp_gu_has_lora) &&
                                   (k_.post_res_pre_norm_fitq2_prep_x_s4 != nullptr);
          const uint64_t pf_f32 = mlp_gu_has_lora ? sc_va(sc_.norm_f32_off) : 0ull;
          const uint64_t x_fq8_m = exl3_scratch_buf_.va + exl3i8_x_q8_off_;
          const uint64_t x_fds_m = exl3_scratch_buf_.va + exl3i8_x_d_off_;
          if (!emit(use_fq_s4_m ? k_.post_res_pre_norm_fitq2_prep_x_s4 : k_.post_res_pre_norm_fitq2_prep_x,
                    static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      bool ok = kp.push_ptr(sc_va(sc_.h_off), err) &&
                                kp.push_ptr(sc_va(sc_.delta_off), err) &&
                                kp.push_ptr(dl.post_attn_ln, err) &&
                                kp.push_ptr(dl.pre_ffn_ln, err) &&
                                kp.push_ptr(dl.mixa_ffn_gate.suh_va, err) &&
                                kp.push_ptr(pf_f32, err) &&
                                kp.push_ptr(0ull, err) &&
                                kp.push_ptr(0ull, err) &&
                                kp.push_ptr(x_fq8_m, err) &&
                                kp.push_ptr(x_fds_m, err) &&
                                kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                                kp.push<int32_t>(0, err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                                kp.push<float>(arch_.post_norm_eps, err) &&
                                kp.push<float>(arch_.rms_norm_eps, err) &&
                                kp.push<int32_t>(1, err);
                      if (use_fq_s4_m) ok = ok && kp.push<float>(iu4_clip, err);
                      return ok;
                    })) {
            return false;
          }
          fitq2_mlp_ready = true;
          fitq2_mlp_is_s4 = use_fq_s4_m;
        } else {
          if ((!dl.is_mixa_split && !use_iu4_mlp_gu && want_mxfp4_q8 && dl.mlp_gu.kind == DevMatKind::Mxfp4Soa) ||
              (dl.is_mixa_split && (dl.mixa_ffn_gate.kind == DevMatKind::Q8Soa ||
                                    dl.mixa_ffn_up.kind == DevMatKind::Q8Soa))) {
            pre_ffn_qs = sc_va(sc_.act_q8_qs_off);
            pre_ffn_qd = sc_va(sc_.act_q8_d_off);
          }
#endif
          if (!emit(k_.post_res_pre_norm, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      const uint64_t pf_f16 = skip_pf_f16 ? 0ull : sc_va(sc_.act_f16_off);
                      const uint64_t pf_bf16 = skip_pf_f16 ? 0ull : sc_va(sc_.act_bf16_off);
                      return kp.push_ptr(sc_va(sc_.h_off), err) &&
                             kp.push_ptr(sc_va(sc_.delta_off), err) &&
                             kp.push_ptr(dl.post_attn_ln, err) &&
                             kp.push_ptr(dl.pre_ffn_ln, err) &&
                             kp.push_ptr(sc_va(sc_.norm_f32_off), err) &&
                             kp.push_ptr(pf_f16, err) &&
                             kp.push_ptr(pf_bf16, err) &&
                             kp.push_ptr(pre_ffn_qs, err) && kp.push_ptr(pre_ffn_qd, err) &&
                             kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                             kp.push<int32_t>(0, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                             kp.push<float>(arch_.post_norm_eps, err) &&
                             kp.push<float>(arch_.rms_norm_eps, err) &&
                             kp.push<int32_t>(1, err);
                    })) {
            return false;
          }
#if !defined(ANNUL_HAS_CATALYST_METAL) || !ANNUL_HAS_CATALYST_METAL
        }
#endif
        }
        if (opts_.profile_phases) {
          if (!burst.flush(err)) return false;
          const auto tp1 = std::chrono::steady_clock::now();
          prof_attn += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
          tp0 = tp1;
        }

        // 3f. MLP [gate, up] -> SwiGLU -> down_proj (Fused M=1 on MXFP4 / Had128S4H75 unless runtime/SoloSpec gate/up LoRA is active!)
        const bool rt_has_mlp_gu = (rt_l != nullptr && rt_l->has_mlp_gu);
        const bool rt_has_mlp_down = (rt_l != nullptr && rt_l->has_mlp_down);
        const DevLoraLayer* ss_l =
            (M_lora > 0 && static_cast<size_t>(l) < solospec_dev_layers_.size())
                ? &solospec_dev_layers_[static_cast<size_t>(l)]
                : nullptr;
        const bool ss_has_mlp_gu = (ss_l != nullptr && (ss_l->ffn_gate.valid() || ss_l->ffn_up.valid()));
        const bool ss_has_mlp_down = (ss_l != nullptr && ss_l->ffn_down.valid());
        if (M == 1 && dl.mlp_gu.kind == DevMatKind::Had128S4H75 &&
            dl.mlp_down.kind == DevMatKind::Had128S4H75 && !rt_has_mlp_gu && !ss_has_mlp_gu) {
          const uint64_t sw_f32 = (rt_has_mlp_down || ss_has_mlp_down) ? sc_va(sc_.mlp_h_off) : 0ull;
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
          const uint64_t x_gs_va = sc_va(sc_.act_q8_d_off) + static_cast<size_t>(D >> 7) * sizeof(float);
          const uint64_t mlp_gs_va = sc_va(sc_.mlp_q8_d_off) + static_cast<size_t>(H >> 7) * sizeof(float);
          if ((!had128_mlp_ready &&
               !emit(k_.quant_x_had128_q8_gsum, static_cast<uint32_t>(((D >> 7) + 7) / 8), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.norm_f32_off), err) &&
                             kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                             kp.push_ptr(x_gs_va, err) &&
                             kp.push<int32_t>(1, err) && kp.push<int32_t>(D, err);
                    })) ||
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
              !emit(k_.had128s4_mlp_gu_swiglu_m1_q8, static_cast<uint32_t>((H + 127) / 128), 1, 1, 256, 1, 1,
#else
              !emit(k_.had128s4_mlp_gu_swiglu_m1_q8, static_cast<uint32_t>((H + 127) / 128), 1, 1, 128, 1, 1,
#endif
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(dl.mlp_gu.va, err) &&
                             kp.push_ptr(dl.mlp_gu.sc_va, err) &&
                             kp.push<int32_t>(dl.mlp_gu.sc_stride, err) &&
                             kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                             kp.push_ptr(x_gs_va, err) &&
                             kp.push_ptr(sw_f32, err) &&
                             kp.push_ptr(sc_va(sc_.mlp_q8_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.mlp_q8_d_off), err) &&
                             kp.push_ptr(mlp_gs_va, err) &&
                             kp.push<int32_t>(H, err) && kp.push<int32_t>(D, err);
                    }) ||
              !emit_had128s4_gemm(dl.mlp_down, false,
                                  sc_va(sc_.mlp_q8_qs_off), sc_va(sc_.mlp_q8_d_off), mlp_gs_va,
                                  sc_va(sc_.delta_off), 0)) {
            return false;
          }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
          const uint64_t x_rot_va = sc_va(sc_.had_x_f16_off);
          const uint64_t out_rot_va = sc_va(sc_.act_f16_off);
          if (!emit(k_.fwht128_f16, static_cast<uint32_t>(((D >> 7) + 7) / 8), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.norm_f32_off), err) &&
                             kp.push_ptr(x_rot_va, err) &&
                             kp.push<int32_t>(1, err) && kp.push<int32_t>(D, err);
                    }) ||
              !emit(k_.had128s4_mlp_gu_swiglu_m1, static_cast<uint32_t>(H / 128), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(dl.mlp_gu.va, err) &&
                             kp.push_ptr(dl.mlp_gu.sc_va, err) &&
                             kp.push<int32_t>(dl.mlp_gu.sc_stride, err) &&
                             kp.push_ptr(x_rot_va, err) &&
                             kp.push_ptr(sw_f32, err) &&
                             kp.push_ptr(out_rot_va, err) &&
                             kp.push<int32_t>(H, err) && kp.push<int32_t>(D, err);
                    }) ||
              !emit_had128s4_gemm(dl.mlp_down, false, out_rot_va, 0ull, 0ull, sc_va(sc_.delta_off), 0)) {
            return false;
          }
#else
          (void)sw_f32;
          err = "Had128S4 kernels require a GPU backend";
          return false;
#endif
        } else if (!dl.is_mixa_split && M == 1 && dl.mlp_gu.kind == DevMatKind::Mxfp4Soa && !rt_has_mlp_gu && !ss_has_mlp_gu) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
          if (mlp_sparse_ready_ && dl.mlp_down_t.va != 0ull && !rt_has_mlp_down) {
            const uint64_t g_va = mlp_sparse_buf_.va + mlp_sp_gate_off_;
            const uint64_t h_va = (mlp_sparse_k_ < H) ? (mlp_sparse_buf_.va + mlp_sp_hist_off_) : 0ull;
            const uint64_t h_req_va = mlp_sparse_buf_.va + mlp_sp_hist_off_;
            const uint64_t id_va = mlp_sparse_buf_.va + mlp_sp_ids_off_;
            const uint64_t av_va = mlp_sparse_buf_.va + mlp_sp_act_off_;
            const uint64_t pt_va = mlp_sparse_buf_.va + mlp_sp_part_off_;
            if (!emit(k_.mlp_gate_m1, static_cast<uint32_t>((H + 15) / 16), 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(dl.mlp_gu.va, err) &&
                               kp.push_ptr(dl.mlp_gu.sc_va, err) &&
                               kp.push<int32_t>(dl.mlp_gu.sc_stride, err) &&
                               kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                               kp.push_ptr(g_va, err) &&
                               kp.push_ptr(h_va, err) &&
                               kp.push<int32_t>(H, err) && kp.push<int32_t>(D, err);
                      }) ||
                !emit(k_.mlp_sparse_select, 1, 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(g_va, err) &&
                               kp.push_ptr(h_req_va, err) &&
                               kp.push_ptr(id_va, err) &&
                               kp.push<int32_t>(H, err) && kp.push<int32_t>(mlp_sparse_k_, err);
                      }) ||
                !emit(k_.mlp_up_sparse_m1, static_cast<uint32_t>((H + 15) / 16), 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(dl.mlp_gu.va, err) &&
                               kp.push_ptr(dl.mlp_gu.sc_va, err) &&
                               kp.push<int32_t>(dl.mlp_gu.sc_stride, err) &&
                               kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                               kp.push_ptr(g_va, err) &&
                               kp.push_ptr(id_va, err) &&
                               kp.push_ptr(av_va, err) &&
                               kp.push<int32_t>(H, err) && kp.push<int32_t>(D, err) &&
                               kp.push<int32_t>(mlp_sparse_k_, err);
                      }) ||
                !emit(k_.mlp_down_sparse_m1, static_cast<uint32_t>(kMlpSparsePartials), 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(dl.mlp_down_t.va, err) &&
                               kp.push_ptr(dl.mlp_down_t.sc_va, err) &&
                               kp.push<int32_t>(dl.mlp_down_t.sc_stride, err) &&
                               kp.push_ptr(av_va, err) &&
                               kp.push_ptr(pt_va, err) &&
                               kp.push<int32_t>(H, err) && kp.push<int32_t>(D, err) &&
                               kp.push<int32_t>(kMlpSparsePartials, err);
                      }) ||
                !emit(k_.mlp_down_sparse_reduce, static_cast<uint32_t>((D + 255) / 256), 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(pt_va, err) &&
                               kp.push_ptr(sc_va(sc_.delta_off), err) &&
                               kp.push<int32_t>(D, err) && kp.push<int32_t>(kMlpSparsePartials, err);
                      })) {
              return false;
            }
          } else if (!emit(k_.mxfp4_mlp_gu_swiglu_m1, static_cast<uint32_t>((H + 15) / 16), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(dl.mlp_gu.va, err) &&
                             kp.push_ptr(dl.mlp_gu.sc_va, err) &&
                             kp.push<int32_t>(dl.mlp_gu.sc_stride, err) &&
                             kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                             kp.push_ptr(sc_va(sc_.mlp_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.mlp_gu_off), err) &&
                             kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                             kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                             kp.push<int32_t>(H, err) && kp.push<int32_t>(D, err);
                    }) ||
              !emit_linear_aql(burst, dl.mlp_down,
                               sc_va(sc_.mlp_h_off), sc_va(sc_.mlp_gu_off), sc_va(sc_.act_bf16_off),
                               0ull, 0ull, sc_va(sc_.delta_off), 1, 0, err)) {
            return false;
          }
#else
          if (want_mxfp4_q8) {
            if (mlp_sparse_ready_ && dl.mlp_down_t.va != 0ull && !rt_has_mlp_down) {
              const uint64_t g_va = mlp_sparse_buf_.va + mlp_sp_gate_off_;
              const uint64_t h_va = (mlp_sparse_k_ < H) ? (mlp_sparse_buf_.va + mlp_sp_hist_off_) : 0ull;
              const uint64_t h_req_va = mlp_sparse_buf_.va + mlp_sp_hist_off_;
              const uint64_t tau_va = mlp_sparse_buf_.va + mlp_sp_ids_off_;
              const uint64_t av_va = mlp_sparse_buf_.va + mlp_sp_act_off_;
              const uint64_t pt_va = mlp_sparse_buf_.va + mlp_sp_part_off_;
              if (!emit(k_.mlp_gate_m1, static_cast<uint32_t>((H + 3) / 4), 1, 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(dl.mlp_gu.va, err) &&
                                 kp.push_ptr(dl.mlp_gu.sc_va, err) &&
                                 kp.push<int32_t>(dl.mlp_gu.sc_stride, err) &&
                                 kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                                 kp.push_ptr(g_va, err) &&
                                 kp.push_ptr(h_va, err) &&
                                 kp.push<int32_t>(H, err) && kp.push<int32_t>(D, err);
                        }) ||
                  !emit(k_.mlp_sparse_select, 1, 1, 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(g_va, err) &&
                                 kp.push_ptr(h_req_va, err) &&
                                 kp.push_ptr(tau_va, err) &&
                                 kp.push<int32_t>(H, err) && kp.push<int32_t>(mlp_sparse_k_, err);
                        }) ||
                  !emit(k_.mlp_up_sparse_m1, static_cast<uint32_t>((H + 3) / 4), 1, 1, 128, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(dl.mlp_gu.va, err) &&
                                 kp.push_ptr(dl.mlp_gu.sc_va, err) &&
                                 kp.push<int32_t>(dl.mlp_gu.sc_stride, err) &&
                                 kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                                 kp.push_ptr(g_va, err) &&
                                 kp.push_ptr(tau_va, err) &&
                                 kp.push_ptr(av_va, err) &&
                                 kp.push<int32_t>(H, err) && kp.push<int32_t>(D, err) &&
                                 kp.push<int32_t>(mlp_sparse_k_, err);
                        }) ||
                  !emit(k_.mlp_down_sparse_m1, static_cast<uint32_t>(kMlpSparsePartials), 1, 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(dl.mlp_down_t.va, err) &&
                                 kp.push_ptr(dl.mlp_down_t.sc_va, err) &&
                                 kp.push<int32_t>(dl.mlp_down_t.sc_stride, err) &&
                                 kp.push_ptr(av_va, err) &&
                                 kp.push_ptr(pt_va, err) &&
                                 kp.push<int32_t>(H, err) && kp.push<int32_t>(D, err) &&
                                 kp.push<int32_t>(kMlpSparsePartials, err);
                        }) ||
                  !emit(k_.mlp_down_sparse_reduce, static_cast<uint32_t>((D + 255) / 256), 1, 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(pt_va, err) &&
                                 kp.push_ptr(sc_va(sc_.delta_off), err) &&
                                 kp.push<int32_t>(D, err) && kp.push<int32_t>(kMlpSparsePartials, err);
                        })) {
                return false;
              }
            } else if (!emit(k_.mxfp4_mlp_gu_swiglu_m1_q8, static_cast<uint32_t>((H + 31) / 32), 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(dl.mlp_gu.va, err) &&
                               kp.push_ptr(dl.mlp_gu.sc_va, err) &&
                               kp.push<int32_t>(dl.mlp_gu.sc_stride, err) &&
                               kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                               kp.push_ptr(sc_va(sc_.mlp_h_off), err) &&
                               kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                               kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                               kp.push_ptr(sc_va(sc_.mlp_q8_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.mlp_q8_d_off), err) &&
                               kp.push<int32_t>(H, err) && kp.push<int32_t>(D, err);
                      }) ||
                !emit_linear_aql(burst, dl.mlp_down,
                                 sc_va(sc_.mlp_h_off), sc_va(sc_.act_f16_off), sc_va(sc_.act_bf16_off),
                                 sc_va(sc_.mlp_q8_qs_off), sc_va(sc_.mlp_q8_d_off),
                                 sc_va(sc_.delta_off), 1, 0, err)) {
              return false;
            }
          } else {
            if (!emit(k_.mxfp4_mlp_gu_swiglu_m1, static_cast<uint32_t>((H + 3) / 4), 1, 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(dl.mlp_gu.va, err) &&
                               kp.push_ptr(dl.mlp_gu.sc_va, err) &&
                               kp.push<int32_t>(dl.mlp_gu.sc_stride, err) &&
                               kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                               kp.push_ptr(sc_va(sc_.mlp_h_off), err) &&
                               kp.push_ptr(sc_va(sc_.mlp_gu_off), err) &&
                               kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                               kp.push<int32_t>(H, err) && kp.push<int32_t>(D, err);
                      }) ||
                !emit_linear_aql(burst, dl.mlp_down,
                                 sc_va(sc_.mlp_h_off), sc_va(sc_.mlp_gu_off), sc_va(sc_.act_bf16_off),
                                 0ull, 0ull, sc_va(sc_.delta_off), 1, 0, err)) {
              return false;
            }
          }
#endif
        } else if (
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
            mode == ForwardMode::SoloSpecDraft && draft_sparse_ready_ &&
            dl.mlp_gu.kind == DevMatKind::Mxfp4Soa && dl.mlp_down_t.va != 0ull &&
            !rt_has_mlp_gu && !rt_has_mlp_down && M >= 2 && M <= kDraftSparseMaxM &&
            (M <= 8 || k_.mxfp4_mpp_m16 == nullptr || opts_.solospec_sparse_draft <= 0.35f)
#else
            false
#endif
        ) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
          const bool use_m16 = (M > 8);
          const bool use_mpp_gate = use_m16 && k_.mxfp4_mpp_m16 != nullptr &&
                                    k_.mlp_gate_score != nullptr &&
                                    (H & 63) == 0 && (D & 31) == 0 &&
                                    dl.mlp_gu.sc_stride == (D >> 5);
          const uint64_t g_va = mlp_sparse_buf_.va + mlp_sp_gate_off_;
          const uint64_t gr_va = mlp_sparse_buf_.va + draft_sp_gate_raw_off_;
          const uint64_t sc_s_va = mlp_sparse_buf_.va + draft_sp_score_off_;
          const uint64_t h_va = (draft_sparse_k_ < H) ? (mlp_sparse_buf_.va + mlp_sp_hist_off_) : 0ull;
          const uint64_t h_req_va = mlp_sparse_buf_.va + mlp_sp_hist_off_;
          const uint64_t id_va = mlp_sparse_buf_.va + mlp_sp_ids_off_;
          const uint64_t af_va = mlp_sparse_buf_.va + draft_sp_act_f16_off_;
          const uint64_t pt_va = mlp_sparse_buf_.va + mlp_sp_part_off_;
          const bool gate_ok = use_mpp_gate
              ? (emit(k_.mxfp4_mpp_m16, static_cast<uint32_t>(H >> 6), 1, 1, 64, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(dl.mlp_gu.va, err) && kp.push_ptr(dl.mlp_gu.sc_va, err) &&
                               kp.push<int32_t>(dl.mlp_gu.sc_stride, err) &&
                               kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                               kp.push_ptr(gr_va, err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(H, err) &&
                               kp.push<int32_t>(D, err) && kp.push<int32_t>(0, err);
                      }) &&
                 emit(k_.mlp_gate_score, static_cast<uint32_t>((H + 255) / 256), 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(gr_va, err) && kp.push_ptr(g_va, err) &&
                               kp.push_ptr(sc_s_va, err) && kp.push_ptr(h_va, err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(H, err);
                      }))
              : emit(use_m16 ? k_.mlp_gate_wmma_m16 : k_.mlp_gate_wmma_m8,
                     static_cast<uint32_t>((H + 15) / 16), 1, 1,
                     use_m16 ? static_cast<uint16_t>(64) : static_cast<uint16_t>(32), 1, 1,
                     [&](GpuArgPacker& kp) {
                       return kp.push_ptr(dl.mlp_gu.va, err) && kp.push_ptr(dl.mlp_gu.sc_va, err) &&
                              kp.push<int32_t>(dl.mlp_gu.sc_stride, err) &&
                              kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                              kp.push_ptr(g_va, err) && kp.push_ptr(sc_s_va, err) &&
                              kp.push_ptr(h_va, err) &&
                              kp.push<int32_t>(M, err) && kp.push<int32_t>(H, err) &&
                              kp.push<int32_t>(D, err);
                     });
          if (!gate_ok ||
              !emit(k_.mlp_sparse_compact, 1, 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(sc_s_va, err) && kp.push_ptr(h_req_va, err) &&
                             kp.push_ptr(id_va, err) &&
                             kp.push<int32_t>(H, err) && kp.push<int32_t>(draft_sparse_k_, err);
                    }) ||
              !emit(use_m16 ? k_.mlp_up_sparse_wmma_m16 : k_.mlp_up_sparse_wmma_m8,
                    static_cast<uint32_t>((draft_sparse_k_ + 15) / 16), 1, 1,
                    use_m16 ? static_cast<uint16_t>(64) : static_cast<uint16_t>(32), 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(dl.mlp_gu.va, err) && kp.push_ptr(dl.mlp_gu.sc_va, err) &&
                             kp.push<int32_t>(dl.mlp_gu.sc_stride, err) &&
                             kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                             kp.push_ptr(g_va, err) && kp.push_ptr(id_va, err) &&
                             kp.push_ptr(af_va, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(H, err) &&
                             kp.push<int32_t>(D, err) && kp.push<int32_t>(draft_sparse_k_, err);
                    }) ||
              !emit(use_m16 ? k_.mlp_down_sparse_k32_m16 : k_.mlp_down_sparse_k32_m8,
                    static_cast<uint32_t>((D + 127) / 128), static_cast<uint32_t>(kDraftSparsePartials), 1,
                    use_m16 ? static_cast<uint16_t>(256) : static_cast<uint16_t>(128), 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(dl.mlp_down_t.va, err) && kp.push_ptr(dl.mlp_down_t.sc_va, err) &&
                             kp.push<int32_t>(dl.mlp_down_t.sc_stride, err) &&
                             kp.push_ptr(af_va, err) && kp.push_ptr(id_va, err) &&
                             kp.push_ptr(pt_va, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                             kp.push<int32_t>(draft_sparse_k_, err) &&
                             kp.push<int32_t>(kDraftSparsePartials, err);
                    }) ||
              !emit(k_.mlp_down_sparse_reduce_mn, static_cast<uint32_t>((D + 255) / 256),
                    static_cast<uint32_t>(M), 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(pt_va, err) && kp.push_ptr(sc_va(sc_.delta_off), err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                             kp.push<int32_t>(kDraftSparsePartials, err);
                    })) {
            return false;
          }
#endif
        } else {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
          const bool mlp_can_fuse_base =
              (dl.mlp_gu.kind == DevMatKind::Had128S4H75) &&
              (dl.mlp_down.kind == DevMatKind::Had128S4H75) &&
              !rt_has_mlp_gu && !ss_has_mlp_gu &&
              !rt_has_mlp_down && !ss_has_mlp_down &&
              (H % 128 == 0) && ((D % 128) == 0);
          const bool use_fused_gu_swiglu =
              mlp_can_fuse_base &&
              (k_.had128s4_mlp_gu_swiglu_iu4 != nullptr) &&
              can_had128_iu4(D, false);
          const bool use_fused_gu_swiglu_i8 =
              !use_fused_gu_swiglu &&
              mlp_can_fuse_base &&
              (M > 32) &&
              (static_cast<uint64_t>(H) * static_cast<uint64_t>(D) < (1ull << 32)) &&
              (static_cast<uint64_t>(M) * static_cast<uint64_t>(D) < (1ull << 32)) &&
              (2ull * static_cast<uint64_t>(H) * static_cast<uint64_t>(dl.mlp_gu.sc_stride) < (1ull << 32)) &&
              (k_.had128s4_mlp_gu_swiglu64_i8 != nullptr);
          if (use_fused_gu_swiglu) {
            const uint64_t x_gs_va = sc_va(sc_.act_q8_d_off) +
                                     static_cast<size_t>(M) * static_cast<size_t>(D >> 7) * sizeof(float);
            const uint64_t mlp_gs_va = sc_va(sc_.mlp_q8_d_off) +
                                       static_cast<size_t>(M) * static_cast<size_t>(H >> 7) * sizeof(float);
            const uint32_t qgx = static_cast<uint32_t>(((D >> 7) + 7) / 8);
            const bool q_ok = had128_mlp_ready ? true :
                emit(k_.quant_x_had128_s4_gsum, qgx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                     [&](GpuArgPacker& kp) {
                       return kp.push_ptr(sc_va(sc_.norm_f32_off), err) &&
                              kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                              kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                              kp.push_ptr(x_gs_va, err) &&
                              kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                              kp.push<float>(iu4_clip, err);
                     });
            const bool use_gu64 = (M <= 64 && k_.had128s4_mlp_gu_swiglu64_iu4 != nullptr);
            if (!q_ok ||
                !emit(use_gu64 ? k_.had128s4_mlp_gu_swiglu64_iu4 : k_.had128s4_mlp_gu_swiglu_iu4,
                      static_cast<uint32_t>(H / 128),
                      static_cast<uint32_t>(use_gu64 ? ((M + 63) / 64) : ((M + 127) / 128)), 1,
                      512, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(dl.mlp_gu.va, err) &&
                               kp.push_ptr(dl.mlp_gu.sc_va, err) &&
                               kp.push<int32_t>(dl.mlp_gu.sc_stride, err) &&
                               kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                               kp.push_ptr(x_gs_va, err) &&
                               kp.push_ptr(sc_va(sc_.mlp_q8_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.mlp_q8_d_off), err) &&
                               kp.push_ptr(mlp_gs_va, err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(H, err) &&
                               kp.push<int32_t>(D, err) && kp.push<float>(iu4_clip, err);
                      }) ||
                !emit_had128s4_gemm(dl.mlp_down, /*use_iu4=*/true,
                                    sc_va(sc_.mlp_q8_qs_off), sc_va(sc_.mlp_q8_d_off), mlp_gs_va,
                                    sc_va(sc_.delta_off), 0, sc_va(sc_.mlp_gu_off))) {
              return false;
            }
          } else if (use_fused_gu_swiglu_i8) {
            const uint64_t x_gs_va = sc_va(sc_.act_q8_d_off) +
                                     static_cast<size_t>(M) * static_cast<size_t>(D >> 7) * sizeof(float);
            const uint64_t mlp_gs_va = sc_va(sc_.mlp_q8_d_off) +
                                       static_cast<size_t>(M) * static_cast<size_t>(H >> 7) * sizeof(float);
            const uint32_t qgx = static_cast<uint32_t>(((D >> 7) + 7) / 8);
            const bool q_ok = had128_mlp_ready ? true :
                emit(k_.quant_x_had128_q8_gsum, qgx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                     [&](GpuArgPacker& kp) {
                       return kp.push_ptr(sc_va(sc_.norm_f32_off), err) &&
                              kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                              kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                              kp.push_ptr(x_gs_va, err) &&
                              kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err);
                     });
            if (!q_ok ||
                !emit(k_.had128s4_mlp_gu_swiglu64_i8,
                      static_cast<uint32_t>(H / 128),
                      static_cast<uint32_t>((M + 63) / 64), 1,
                      256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(dl.mlp_gu.va, err) &&
                               kp.push_ptr(dl.mlp_gu.sc_va, err) &&
                               kp.push<int32_t>(dl.mlp_gu.sc_stride, err) &&
                               kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                               kp.push_ptr(x_gs_va, err) &&
                               kp.push_ptr(sc_va(sc_.mlp_q8_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.mlp_q8_d_off), err) &&
                               kp.push_ptr(mlp_gs_va, err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(H, err) &&
                               kp.push<int32_t>(D, err);
                      }) ||
                !emit_had128s4_gemm(dl.mlp_down, /*use_iu4=*/false,
                                    sc_va(sc_.mlp_q8_qs_off), sc_va(sc_.mlp_q8_d_off), mlp_gs_va,
                                    sc_va(sc_.delta_off), 0, sc_va(sc_.mlp_gu_off))) {
              return false;
            }
          } else
#endif
#if defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
          if (fitq2_ze_cur_iu4_ && M >= 128 &&
              k_.fitq2_prep_x_s4 != nullptr &&
              k_.fitq2_t3_mlp_gu_swiglu_prep_x_m32_iu4 != nullptr &&
              dl.is_mixa_split &&
              dl.mixa_ffn_gate.kind == DevMatKind::Fitq2 &&
              dl.mixa_ffn_up.kind == DevMatKind::Fitq2 &&
              dl.mlp_down.kind == DevMatKind::Fitq2 &&
              dl.mixa_ffn_gate.exl3_b_bits == 2 &&
              dl.mixa_ffn_up.exl3_b_bits == 2 &&
              dl.mixa_ffn_gate.rows == H && dl.mixa_ffn_up.rows == H &&
              dl.mixa_ffn_gate.cols == dl.mixa_ffn_up.cols &&
              dl.mixa_ffn_gate.logical_cols == dl.mixa_ffn_up.logical_cols &&
              dl.mixa_ffn_gate.suh_va == dl.mixa_ffn_up.suh_va &&
              !rt_has_mlp_gu && !ss_has_mlp_gu &&
              !rt_has_mlp_down && !ss_has_mlp_down &&
              (H % 128 == 0) && dl.mlp_down.cols == H) {
            const int32_t K_pad = dl.mixa_ffn_gate.cols;
            const int32_t logical_K = (dl.mixa_ffn_gate.logical_cols > 0) ? dl.mixa_ffn_gate.logical_cols : K_pad;
            const uint64_t x_q4_in = exl3_scratch_buf_.va + exl3i8_x_q8_off_;
            const uint64_t x_ds_in = exl3_scratch_buf_.va + exl3i8_x_d_off_;
            const uint64_t split_tmp_dn = exl3_scratch_buf_.va + exl3_y_rot_f32_off_;
            const uint64_t x_q4_dn = sc_va(sc_.mlp_gu_off);
            const uint64_t x_ds_dn = x_q4_dn +
                ((((static_cast<size_t>(M) * static_cast<size_t>(H)) >> 1) + 255u) & ~size_t{255u});
            const uint32_t prep_gx = static_cast<uint32_t>(((K_pad >> 7) + 7) / 8);
            if (!emit(k_.fitq2_prep_x_s4, prep_gx, static_cast<uint32_t>(M), 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.norm_f32_off), err) &&
                               kp.push_ptr(dl.mixa_ffn_gate.suh_va, err) &&
                               kp.push_ptr(x_q4_in, err) &&
                               kp.push_ptr(x_ds_in, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(logical_K, err) &&
                               kp.push<int32_t>(K_pad, err) &&
                               kp.push<float>(iu4_clip, err);
                      }) ||
                !emit(k_.fitq2_t3_mlp_gu_swiglu_prep_x_m32_iu4,
                      static_cast<uint32_t>(H / 128),
                      static_cast<uint32_t>((M + 31) / 32), 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(dl.mixa_ffn_gate.va, err) &&
                               kp.push_ptr(dl.mixa_ffn_gate.sc_va, err) &&
                               kp.push_ptr(dl.mixa_ffn_up.va, err) &&
                               kp.push_ptr(dl.mixa_ffn_up.sc_va, err) &&
                               kp.push_ptr(x_q4_in, err) &&
                               kp.push_ptr(x_ds_in, err) &&
                               kp.push_ptr(dl.mlp_down.suh_va, err) &&
                               kp.push_ptr(x_q4_dn, err) &&
                               kp.push_ptr(x_ds_dn, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(H, err) &&
                               kp.push<int32_t>(K_pad, err) &&
                               kp.push<float>(iu4_clip, err);
                      }) ||
                !emit_fitq2_linear_prepared_strided(
                    burst, dl.mlp_down, x_q4_dn, x_ds_dn, split_tmp_dn,
                    sc_va(sc_.delta_off), M, 0, D, 0, err)) {
              return false;
            }
          } else
#endif
          if (((M == 1 && k_.fitq2_t3_mlp_gu_swiglu_m1 != nullptr) ||
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
               (M > 1 && M <= 16 && k_.fitq2_t3_mlp_gu_swiglu_prep_x_m16 != nullptr)
#else
               (M > 1 && k_.fitq2_t3_mlp_gu_swiglu_prep_x_m16 != nullptr)
#endif
              ) && dl.is_mixa_split &&
              dl.mixa_ffn_gate.kind == DevMatKind::Fitq2 &&
              dl.mixa_ffn_up.kind == DevMatKind::Fitq2 &&
              dl.mlp_down.kind == DevMatKind::Fitq2 &&
              dl.mixa_ffn_gate.exl3_b_bits == 2 &&
              dl.mixa_ffn_up.exl3_b_bits == 2 &&
              dl.mixa_ffn_gate.rows == H && dl.mixa_ffn_up.rows == H &&
              dl.mixa_ffn_gate.cols == dl.mixa_ffn_up.cols &&
              dl.mixa_ffn_gate.logical_cols == dl.mixa_ffn_up.logical_cols &&
              dl.mixa_ffn_gate.suh_va == dl.mixa_ffn_up.suh_va &&
              !rt_has_mlp_gu && !ss_has_mlp_gu &&
              !rt_has_mlp_down && !ss_has_mlp_down &&
              (H % 128 == 0) && dl.mlp_down.cols == H &&
              k_.fitq2_prep_x != nullptr) {
            const int32_t K_pad = dl.mixa_ffn_gate.cols;
            const int32_t logical_K = (dl.mixa_ffn_gate.logical_cols > 0) ? dl.mixa_ffn_gate.logical_cols : K_pad;
            const uint64_t x_q8_in = exl3_scratch_buf_.va + exl3i8_x_q8_off_;
            const uint64_t x_ds_in = exl3_scratch_buf_.va + exl3i8_x_d_off_;
            const uint64_t split_tmp_dn = exl3_scratch_buf_.va + exl3_y_rot_f32_off_;
            const uint64_t x_q8_dn = sc_va(sc_.mlp_gu_off);
            const uint64_t x_ds_dn = x_q8_dn +
                ((static_cast<size_t>(M) * static_cast<size_t>(H) + 255u) & ~size_t{255u});
            const uint32_t prep_gx = static_cast<uint32_t>(((K_pad >> 7) + 7) / 8);
            const bool use_mlp_iu4 = can_fitq2_iu4(K_pad, false) &&
                                     (k_.fitq2_t3_mlp_gu_swiglu_prep_x_m128_iu4 != nullptr ||
                                      k_.fitq2_t3_mlp_gu_swiglu_prep_x_m64_iu4 != nullptr);
            const GpuKernelInfo* fk = (M == 1) ? k_.fitq2_t3_mlp_gu_swiglu_m1
                                               : k_.fitq2_t3_mlp_gu_swiglu_prep_x_m16;
            int32_t fm_tile = (M == 1) ? 1 : 16;
            uint16_t f_bx = 256u;
            if (use_mlp_iu4) {
              if (k_.fitq2_t3_mlp_gu_swiglu_prep_x_m128_iu4 != nullptr) {
                fk = k_.fitq2_t3_mlp_gu_swiglu_prep_x_m128_iu4;
                fm_tile = 128;
                f_bx = 512u;
              } else {
                fk = k_.fitq2_t3_mlp_gu_swiglu_prep_x_m64_iu4;
                fm_tile = 64;
                f_bx = 256u;
              }
            } else if (M >= 128 && k_.fitq2_t3_mlp_gu_swiglu_prep_x_m128 != nullptr) {
              fk = k_.fitq2_t3_mlp_gu_swiglu_prep_x_m128;
              fm_tile = 128;
              f_bx = 512u;
            } else if (M > 32 && k_.fitq2_t3_mlp_gu_swiglu_prep_x_m64 != nullptr) {
              fk = k_.fitq2_t3_mlp_gu_swiglu_prep_x_m64;
              fm_tile = 64;
            } else if (M > 16 && k_.fitq2_t3_mlp_gu_swiglu_prep_x_m32 != nullptr) {
              fk = k_.fitq2_t3_mlp_gu_swiglu_prep_x_m32;
              fm_tile = 32;
            }
            const bool mlp_preq_ok = fitq2_mlp_ready && (fitq2_mlp_is_s4 == use_mlp_iu4);
            if ((!mlp_preq_ok &&
                 !emit(use_mlp_iu4 ? k_.fitq2_prep_x_s4 : k_.fitq2_prep_x,
                       prep_gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                       [&](GpuArgPacker& kp) {
                         bool ok = kp.push_ptr(sc_va(sc_.norm_f32_off), err) &&
                                   kp.push_ptr(dl.mixa_ffn_gate.suh_va, err) &&
                                   kp.push_ptr(x_q8_in, err) &&
                                   kp.push_ptr(x_ds_in, err) &&
                                   kp.push<int32_t>(M, err) &&
                                   kp.push<int32_t>(logical_K, err) &&
                                   kp.push<int32_t>(K_pad, err);
                         if (use_mlp_iu4) ok = ok && kp.push<float>(iu4_clip, err);
                         return ok;
                       })) ||
                !emit(fk, static_cast<uint32_t>(H / 128),
                      static_cast<uint32_t>((M + fm_tile - 1) / fm_tile), 1, f_bx, 1, 1,
                      [&](GpuArgPacker& kp) {
                        bool ok = kp.push_ptr(dl.mixa_ffn_gate.va, err) &&
                                  kp.push_ptr(dl.mixa_ffn_gate.sc_va, err) &&
                                  kp.push_ptr(dl.mixa_ffn_up.va, err) &&
                                  kp.push_ptr(dl.mixa_ffn_up.sc_va, err) &&
                                  kp.push_ptr(x_q8_in, err) &&
                                  kp.push_ptr(x_ds_in, err) &&
                                  kp.push_ptr(dl.mlp_down.suh_va, err) &&
                                  kp.push_ptr(x_q8_dn, err) &&
                                  kp.push_ptr(x_ds_dn, err) &&
                                  kp.push<int32_t>(M, err) &&
                                  kp.push<int32_t>(H, err) &&
                                  kp.push<int32_t>(K_pad, err);
                        if (use_mlp_iu4) ok = ok && kp.push<float>(iu4_clip, err);
                        return ok;
                      }) ||
                !emit_fitq2_linear_prepared_strided(
                    burst, dl.mlp_down, x_q8_dn, x_ds_dn, split_tmp_dn,
                    sc_va(sc_.delta_off), M, 0, D, 0, err, use_mlp_iu4)) {
              return false;
            }
          } else {
          if (dl.mlp_gu.kind == DevMatKind::Had128S4H75) {
            if (!emit_had128s4_linear(dl.mlp_gu, sc_va(sc_.norm_f32_off),
                                      sc_va(sc_.act_q8_qs_off), sc_va(sc_.act_q8_d_off),
                                      sc_va(sc_.mlp_gu_off), 0, rt_has_mlp_gu, 0ull,
                                      had128_mlp_ready)) {
              return false;
            }
          } else if (use_iu4_mlp_gu) {
            if (!emit_iu4_quant(sc_va(sc_.norm_f32_off), sc_va(sc_.act_q8_qs_off),
                                sc_va(sc_.act_q8_d_off), D) ||
                !emit_iu4_gemm(dl.mlp_gu, sc_va(sc_.act_q8_qs_off), sc_va(sc_.act_q8_d_off),
                               sc_va(sc_.mlp_gu_off), 0)) {
              return false;
            }
          } else if (dl.is_mixa_split) {
            const bool want_gu_iu4 = can_fitq2_iu4(D, rt_has_mlp_gu || ss_has_mlp_gu);
            const bool gu_preq_ok = fitq2_mlp_ready && (fitq2_mlp_is_s4 == want_gu_iu4);
            if (!emit_mixa_proj_pair_strided(burst, dl.mixa_ffn_gate, dl.mixa_ffn_up,
                                             sc_va(sc_.norm_f32_off), sc_va(sc_.act_f16_off), sc_va(sc_.act_bf16_off),
                                             pre_ffn_qs, pre_ffn_qd, sc_va(sc_.mlp_gu_off), M, 0, H, 2 * H, err,
                                             gu_preq_ok, want_gu_iu4, iu4_clip)) {
              return false;
            }
          } else if (!emit_linear_aql(burst, dl.mlp_gu,
                                      sc_va(sc_.norm_f32_off), sc_va(sc_.act_f16_off), sc_va(sc_.act_bf16_off),
                                      pre_ffn_qs, pre_ffn_qd, sc_va(sc_.mlp_gu_off), M, 0, err)) {
            return false;
          }
          if (rt_has_mlp_gu) {
            if (!emit_runtime_lora_sites(burst, rt_l, MuseRuntimeLoraProj::MlpGate,
                                         sc_va(sc_.norm_f32_off), sc_va(sc_.act_f16_off),
                                         sc_va(sc_.mlp_gu_off), 2 * H, M, err) ||
                !emit_runtime_lora_sites(burst, rt_l, MuseRuntimeLoraProj::MlpUp,
                                         sc_va(sc_.norm_f32_off), sc_va(sc_.act_f16_off),
                                         sc_va(sc_.mlp_gu_off) + static_cast<size_t>(H) * sizeof(float),
                                         2 * H, M, err)) {
              return false;
            }
          }
          if (ss_has_mlp_gu) {
            const uint64_t x_f32_ss =
                sc_va(sc_.norm_f32_off) + static_cast<size_t>(lora_start_row) * D * sizeof(float);
            const uint64_t x_f16_ss =
                sc_va(sc_.act_f16_off) + static_cast<size_t>(lora_start_row) * D * sizeof(uint16_t);
            const uint64_t y_gu_ss =
                sc_va(sc_.mlp_gu_off) + static_cast<size_t>(lora_start_row) * static_cast<size_t>(2 * H) * sizeof(float);
            if (!emit_lora_add(burst, ss_l->ffn_gate, x_f32_ss, x_f16_ss, y_gu_ss, 2 * H, M_lora, err) ||
                !emit_lora_add(burst, ss_l->ffn_up, x_f32_ss, x_f16_ss,
                               y_gu_ss + static_cast<size_t>(H) * sizeof(float), 2 * H, M_lora, err)) {
              return false;
            }
          }
          if (dl.mlp_down.kind == DevMatKind::Had128S4H75) {
            const uint64_t sw_f32 = (rt_has_mlp_down || ss_has_mlp_down) ? sc_va(sc_.mlp_h_off) : 0ull;
            const uint32_t gx = static_cast<uint32_t>(((H >> 7) + 7) / 8);
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
            const uint64_t mlp_gs_va = sc_va(sc_.mlp_q8_d_off) +
                                       static_cast<size_t>(M) * static_cast<size_t>(H >> 7) * sizeof(float);
            const bool use_iu4_dn = can_had128_iu4(H, rt_has_mlp_down || ss_has_mlp_down);
            const bool sw_ok = use_iu4_dn
                ? emit(k_.swiglu_had128_s4_gsum, gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                       [&](GpuArgPacker& kp) {
                         return kp.push_ptr(sc_va(sc_.mlp_gu_off), err) &&
                                kp.push_ptr(sw_f32, err) &&
                                kp.push_ptr(sc_va(sc_.mlp_q8_qs_off), err) &&
                                kp.push_ptr(sc_va(sc_.mlp_q8_d_off), err) &&
                                kp.push_ptr(mlp_gs_va, err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(H, err) &&
                                kp.push<float>(iu4_clip, err);
                       })
                : emit(k_.swiglu_had128_q8_gsum, gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                       [&](GpuArgPacker& kp) {
                         return kp.push_ptr(sc_va(sc_.mlp_gu_off), err) &&
                                kp.push_ptr(sw_f32, err) &&
                                kp.push_ptr(sc_va(sc_.mlp_q8_qs_off), err) &&
                                kp.push_ptr(sc_va(sc_.mlp_q8_d_off), err) &&
                                kp.push_ptr(mlp_gs_va, err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(H, err);
                       });
            if (!sw_ok ||
                !emit_had128s4_gemm(dl.mlp_down, use_iu4_dn,
                                    sc_va(sc_.mlp_q8_qs_off), sc_va(sc_.mlp_q8_d_off), mlp_gs_va,
                                    sc_va(sc_.delta_off), 0, sc_va(sc_.mlp_gu_off))) {
              return false;
            }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
            const uint64_t x_rot_va = sc_va(sc_.had_x_f16_off);
            if (!emit(k_.swiglu_fwht128_f16, gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.mlp_gu_off), err) &&
                               kp.push_ptr(sw_f32, err) &&
                               kp.push_ptr(x_rot_va, err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(H, err);
                      }) ||
                !emit_had128s4_gemm(dl.mlp_down, false, x_rot_va, 0ull, 0ull, sc_va(sc_.delta_off), 0)) {
              return false;
            }
#else
            (void)sw_f32; (void)gx;
            err = "Had128S4 kernels require a GPU backend";
            return false;
#endif
          } else if (can_iu4(l, dl.mlp_down, rt_has_mlp_down || ss_has_mlp_down)) {
            const uint64_t sw_f32 = (rt_has_mlp_down || ss_has_mlp_down) ? sc_va(sc_.mlp_h_off) : 0ull;
            const bool sw_ok = fast_iu4
                ? emit(k_.swiglu_had128_q4, static_cast<uint32_t>(((H >> 7) + 7) / 8),
                       static_cast<uint32_t>(M), 1, 256, 1, 1,
                       [&](GpuArgPacker& kp) {
                         return kp.push_ptr(sc_va(sc_.mlp_gu_off), err) &&
                                kp.push_ptr(sw_f32, err) &&
                                kp.push_ptr(sc_va(sc_.mlp_q8_qs_off), err) &&
                                kp.push_ptr(sc_va(sc_.mlp_q8_d_off), err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(H, err) &&
                                kp.push<float>(iu4_clip, err);
                       })
                : emit(k_.swiglu_had128_q8_g256, static_cast<uint32_t>(((H >> 8) + 7) / 8),
                       static_cast<uint32_t>(M), 1, 256, 1, 1,
                       [&](GpuArgPacker& kp) {
                         return kp.push_ptr(sc_va(sc_.mlp_gu_off), err) &&
                                kp.push_ptr(sw_f32, err) &&
                                kp.push_ptr(sc_va(sc_.mlp_q8_qs_off), err) &&
                                kp.push_ptr(sc_va(sc_.mlp_q8_d_off), err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(H, err);
                       });
            if (!sw_ok ||
                !emit_iu4_gemm(dl.mlp_down, sc_va(sc_.mlp_q8_qs_off), sc_va(sc_.mlp_q8_d_off),
                               sc_va(sc_.delta_off), 0)) {
              return false;
            }
          } else if (dl.mlp_down.kind == DevMatKind::Fitq2 && k_.fitq2_swiglu_prep_x != nullptr) {
            const int32_t H_pad = dl.mlp_down.cols;
            const uint64_t sw_f32 = (rt_has_mlp_down || ss_has_mlp_down) ? sc_va(sc_.mlp_h_off) : 0ull;
            const uint64_t x_q8_dn = exl3_scratch_buf_.va + exl3i8_x_q8_off_;
            const uint64_t x_ds_dn = exl3_scratch_buf_.va + exl3i8_x_d_off_;
            const uint64_t split_tmp_dn = exl3_scratch_buf_.va + exl3_y_rot_f32_off_;
            const uint32_t prep_gx = static_cast<uint32_t>(((H_pad >> 7) + 7) / 8);
#if defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
            constexpr uint16_t kFitq2SwigluBx = 128u;
            const bool ze_sw_iu4 = fitq2_ze_cur_iu4_ && M >= 128 && k_.fitq2_swiglu_prep_x_s4 != nullptr;
            const bool sw_prep_ok = ze_sw_iu4
                ? emit(k_.fitq2_swiglu_prep_x_s4, prep_gx, static_cast<uint32_t>(M), 1, kFitq2SwigluBx, 1, 1,
                       [&](GpuArgPacker& kp) {
                         return kp.push_ptr(sc_va(sc_.mlp_gu_off), err) &&
                                kp.push_ptr(dl.mlp_down.suh_va, err) &&
                                kp.push_ptr(sw_f32, err) &&
                                kp.push_ptr(x_q8_dn, err) &&
                                kp.push_ptr(x_ds_dn, err) &&
                                kp.push<int32_t>(M, err) &&
                                kp.push<int32_t>(H, err) &&
                                kp.push<int32_t>(H_pad, err) &&
                                kp.push<float>(iu4_clip, err);
                       })
                : emit(k_.fitq2_swiglu_prep_x, prep_gx, static_cast<uint32_t>(M), 1, kFitq2SwigluBx, 1, 1,
                       [&](GpuArgPacker& kp) {
                         return kp.push_ptr(sc_va(sc_.mlp_gu_off), err) &&
                                kp.push_ptr(dl.mlp_down.suh_va, err) &&
                                kp.push_ptr(sw_f32, err) &&
                                kp.push_ptr(x_q8_dn, err) &&
                                kp.push_ptr(x_ds_dn, err) &&
                                kp.push<int32_t>(M, err) &&
                                kp.push<int32_t>(H, err) &&
                                kp.push<int32_t>(H_pad, err);
                       });
            if (!sw_prep_ok ||
#else
            constexpr uint16_t kFitq2SwigluBx = 256u;
            if (!emit(k_.fitq2_swiglu_prep_x, prep_gx, static_cast<uint32_t>(M), 1, kFitq2SwigluBx, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.mlp_gu_off), err) &&
                               kp.push_ptr(dl.mlp_down.suh_va, err) &&
                               kp.push_ptr(sw_f32, err) &&
                               kp.push_ptr(x_q8_dn, err) &&
                               kp.push_ptr(x_ds_dn, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(H, err) &&
                               kp.push<int32_t>(H_pad, err);
                      }) ||
#endif
                !emit_fitq2_linear_prepared_strided(
                    burst, dl.mlp_down, x_q8_dn, x_ds_dn, split_tmp_dn,
                    sc_va(sc_.delta_off), M, 0, D, 0, err)) {
              return false;
            }
          } else if (dl.mlp_down.kind == DevMatKind::Exl3I8 && k_.exl3i8_swiglu_prep_x != nullptr) {
            const int32_t H_pad = dl.mlp_down.cols;
            const uint64_t sw_f32 = (rt_has_mlp_down || ss_has_mlp_down) ? sc_va(sc_.mlp_h_off) : 0ull;
            const uint64_t x_q8_dn = exl3_scratch_buf_.va + exl3i8_x_q8_off_;
            const uint64_t x_d_dn = exl3_scratch_buf_.va + exl3i8_x_d_off_;
            const uint64_t yr_f32_dn = exl3_scratch_buf_.va + exl3_y_rot_f32_off_;
            const uint32_t prep_gx = static_cast<uint32_t>(((H_pad >> 7) + 7) / 8);
            if (!emit(k_.exl3i8_swiglu_prep_x, prep_gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.mlp_gu_off), err) &&
                               kp.push_ptr(dl.mlp_down.suh_va, err) &&
                               kp.push_ptr(sw_f32, err) &&
                               kp.push_ptr(x_q8_dn, err) &&
                               kp.push_ptr(x_d_dn, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(H, err) &&
                               kp.push<int32_t>(H_pad, err);
                      }) ||
                !emit_exl3i8_linear_prepared_strided(
                    burst, dl.mlp_down, x_q8_dn, x_d_dn, yr_f32_dn,
                    sc_va(sc_.delta_off), M, 0, D, 0, err)) {
              return false;
            }
          } else if (use_exl3_cb12i8_for(dl.mlp_down) && k_.exl3i8_swiglu_prep_x != nullptr) {
            const int32_t H_pad = dl.mlp_down.cols;
            const uint64_t sw_f32 = (rt_has_mlp_down || ss_has_mlp_down) ? sc_va(sc_.mlp_h_off) : 0ull;
            const uint64_t x_q8_dn = exl3_scratch_buf_.va + exl3i8_x_q8_off_;
            const uint64_t x_d_dn = exl3_scratch_buf_.va + exl3i8_x_d_off_;
            const uint64_t yr_f32_dn = exl3_scratch_buf_.va + exl3_y_rot_f32_off_;
            const uint32_t prep_gx = static_cast<uint32_t>(((H_pad >> 7) + 7) / 8);
            if (!emit(k_.exl3i8_swiglu_prep_x, prep_gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.mlp_gu_off), err) &&
                               kp.push_ptr(dl.mlp_down.suh_va, err) &&
                               kp.push_ptr(sw_f32, err) &&
                               kp.push_ptr(x_q8_dn, err) &&
                               kp.push_ptr(x_d_dn, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(H, err) &&
                               kp.push<int32_t>(H_pad, err);
                      }) ||
                !emit_exl3_cb12i8_linear_prepared_strided(
                    burst, dl.mlp_down, x_q8_dn, x_d_dn, yr_f32_dn,
                    sc_va(sc_.delta_off), M, 0, D, 0, err)) {
              return false;
            }
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
          } else if (dl.mlp_down.kind == DevMatKind::Exl3T16 && k_.exl3_swiglu_prep_x != nullptr) {
            const int32_t H_pad = dl.mlp_down.cols;
            const int32_t l_bits_dn = static_cast<int32_t>(dl.mlp_down.exl3_l_bits);
            const bool use_m1_l12_dn = (M == 1 && l_bits_dn == 12 && k_.exl3_gemv_m1_l12 != nullptr);
            const uint64_t sw_f32 = (rt_has_mlp_down || ss_has_mlp_down) ? sc_va(sc_.mlp_h_off) : 0ull;
            const uint64_t xr_f32_dn = (M == 1 && !use_m1_l12_dn) ? (exl3_scratch_buf_.va + exl3_x_rot_f32_off_) : 0ull;
            const uint64_t xr_f16_dn = (M > 1 || use_m1_l12_dn)   ? (exl3_scratch_buf_.va + exl3_x_rot_f16_off_) : 0ull;
            const uint64_t yr_f32_dn = exl3_scratch_buf_.va + exl3_y_rot_f32_off_;
            const uint32_t prep_gx = static_cast<uint32_t>(((H_pad >> 7) + 7) / 8);
            if (!emit(k_.exl3_swiglu_prep_x, prep_gx, static_cast<uint32_t>(M), 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.mlp_gu_off), err) &&
                               kp.push_ptr(dl.mlp_down.suh_va, err) &&
                               kp.push_ptr(sw_f32, err) &&
                               kp.push_ptr(xr_f32_dn, err) &&
                               kp.push_ptr(xr_f16_dn, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(H, err) &&
                               kp.push<int32_t>(H_pad, err);
                      }) ||
                !emit_exl3_linear_prepared_strided(
                    burst, dl.mlp_down, xr_f32_dn, xr_f16_dn, yr_f32_dn,
                    sc_va(sc_.delta_off), M, 0, D, 0, err)) {
              return false;
            }
#endif
          } else {
            uint64_t down_qs = 0ull, down_qd = 0ull;
#if !defined(ANNUL_HAS_CATALYST_METAL) || !ANNUL_HAS_CATALYST_METAL
            if ((want_mxfp4_q8 && dl.mlp_down.kind == DevMatKind::Mxfp4Soa) || dl.mlp_down.kind == DevMatKind::Q8Soa) {
              const uint64_t sw_f32 = (rt_has_mlp_down || ss_has_mlp_down) ? sc_va(sc_.mlp_h_off) : 0ull;
              if (!emit(k_.swiglu_q8, static_cast<uint32_t>((H / 32 + 7) / 8),
                        static_cast<uint32_t>(M), 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(sc_va(sc_.mlp_gu_off), err) &&
                                 kp.push_ptr(sw_f32, err) && kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                                 kp.push_ptr(sc_va(sc_.mlp_q8_qs_off), err) &&
                                 kp.push_ptr(sc_va(sc_.mlp_q8_d_off), err) &&
                                 kp.push<int32_t>(M, err) && kp.push<int32_t>(H, err);
                        })) {
                return false;
              }
              down_qs = sc_va(sc_.mlp_q8_qs_off);
              down_qd = sc_va(sc_.mlp_q8_d_off);
            } else
#endif
            {
              if (!emit(k_.swiglu, static_cast<uint32_t>((H + 255) / 256), static_cast<uint32_t>(M), 1, 256, 1, 1,
                        [&](GpuArgPacker& kp) {
                          return kp.push_ptr(sc_va(sc_.mlp_gu_off), err) &&
                                 kp.push_ptr(sc_va(sc_.mlp_h_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_f16_off), err) &&
                                 kp.push_ptr(sc_va(sc_.act_bf16_off), err) &&
                                 kp.push<int32_t>(M, err) && kp.push<int32_t>(H, err);
                        })) {
                return false;
              }
            }
            if (!emit_linear_aql(burst, dl.mlp_down,
                                 sc_va(sc_.mlp_h_off), sc_va(sc_.act_f16_off), sc_va(sc_.act_bf16_off),
                                 down_qs, down_qd, sc_va(sc_.delta_off), M, 0, err)) {
              return false;
            }
          }
          }
        }
        if (rt_has_mlp_down) {
          if (!emit_runtime_lora_sites(burst, rt_l, MuseRuntimeLoraProj::MlpDown,
                                       sc_va(sc_.mlp_h_off), 0ull,
                                       sc_va(sc_.delta_off), D, M, err)) {
            return false;
          }
        }
        if (ss_has_mlp_down) {
          const uint64_t x_f32_dn =
              sc_va(sc_.mlp_h_off) + static_cast<size_t>(lora_start_row) * H * sizeof(float);
          const uint64_t y_dn =
              sc_va(sc_.delta_off) + static_cast<size_t>(lora_start_row) * D * sizeof(float);
          if (!emit_lora_add(burst, ss_l->ffn_down, x_f32_dn, 0ull, y_dn, D, M_lora, err)) {
            return false;
          }
        }

        // 3g. FUSED post_feedforward_layernorm + residual + (next_active.input_ln OR final_norm) + DFlash-2 tap
        const bool is_last_active = (li + 1 == n_active);
        const MuseLoopVisitSpec* next_v = is_last_active ? nullptr : &(*active_visits)[static_cast<size_t>(li + 1)];
        const bool next_skip_prenorm = (next_v != nullptr) && (next_v->reload_prelude || next_v->use_ctrl);
        const int32_t next_l = is_last_active ? -1 : next_v->layer;
        const uint64_t next_norm_w = next_skip_prenorm
            ? 0ull
            : (is_last_active ? dev_final_norm_ : dev_layers_[static_cast<size_t>(next_l)].input_ln);
        const int32_t next_centered = is_last_active ? 0 : 1;
        bool write_next_q8 = (!next_skip_prenorm && is_last_active && dev_lm_head_.kind == DevMatKind::Q8Soa);
        bool skip_next_f16 = next_skip_prenorm;
#if !defined(ANNUL_HAS_CATALYST_METAL) || !ANNUL_HAS_CATALYST_METAL
        if (!is_last_active && !next_skip_prenorm &&
            dev_layers_[static_cast<size_t>(next_l)].qkvg.kind == DevMatKind::Had128S4H75) {
          const bool next_has_lora =
              (runtime_lora_loaded_ && static_cast<size_t>(next_l) < runtime_lora_dev_layers_.size() &&
               runtime_lora_dev_layers_[static_cast<size_t>(next_l)].has_any) ||
              (M_lora > 0);
          skip_next_f16 = !next_has_lora;
        } else if (!is_last_active && !next_skip_prenorm && dev_layers_[static_cast<size_t>(next_l)].is_mixa_split) {
          const bool next_has_lora =
              (runtime_lora_loaded_ && static_cast<size_t>(next_l) < runtime_lora_dev_layers_.size() &&
               runtime_lora_dev_layers_[static_cast<size_t>(next_l)].has_any) ||
              (M_lora > 0);
          const bool has_q8_int8_wmma_nxt =
              (k_.q8_wmma16_int8 != nullptr && (k_.q8_wmma32_int8 != nullptr || k_.q8_wmma64_int8 != nullptr));
          skip_next_f16 = !next_has_lora && has_q8_int8_wmma_nxt;
          write_next_q8 = true;
        } else if (want_mxfp4_q8 && !is_last_active && !next_skip_prenorm &&
                   dev_layers_[static_cast<size_t>(next_l)].qkvg.kind == DevMatKind::Mxfp4Soa) {
          const bool next_has_lora =
              (runtime_lora_loaded_ && static_cast<size_t>(next_l) < runtime_lora_dev_layers_.size() &&
               runtime_lora_dev_layers_[static_cast<size_t>(next_l)].has_any) ||
              (M_lora > 0);
          if (can_iu4(next_l, dev_layers_[static_cast<size_t>(next_l)].qkvg, next_has_lora)) {
            skip_next_f16 = true;
          } else {
            write_next_q8 = true;
          }
        }
#endif
        const uint64_t next_f16 = skip_next_f16 ? 0ull : sc_va(sc_.act_f16_off);
        const uint64_t next_bf16 = skip_next_f16 ? 0ull : sc_va(sc_.act_bf16_off);
        const uint64_t out_qs = write_next_q8 ? sc_va(sc_.act_q8_qs_off) : 0ull;
        const uint64_t out_qd = write_next_q8 ? sc_va(sc_.act_q8_d_off) : 0ull;
        uint64_t tap_va = 0ull, tap_f16_va = 0ull;
        int32_t tap_stride = 0;
        if (vspec.capture_tap) {
          if (capture_tc_tap && static_cast<size_t>(l) < tc_active_->tap_index.size()) {
            const int32_t ti = tc_active_->tap_index[static_cast<size_t>(l)];
            if (ti >= 0) {
              tap_va = tc_tap_buf_.va + static_cast<size_t>(ti) * static_cast<size_t>(D) * sizeof(float);
              tap_stride = static_cast<int32_t>(tc_active_->tap_layers.size()) * D;
            }
          } else if (capture_ss_tap && !capture_tc_tap && static_cast<size_t>(l) < ss_tap_index_.size()) {
            const int32_t ti = ss_tap_index_[static_cast<size_t>(l)];
            if (ti >= 0) {
              const uint64_t base_va =
                  (mode == ForwardMode::Standard && !is_batched && M == 1)
                      ? slots_[static_cast<size_t>(single_slot_id)].ss_last_tap.va
                      : (ss_tf_scratch_.va + dev_tf_.tap_scratch_off);
              tap_va = base_va + static_cast<size_t>(ti) * static_cast<size_t>(D) * sizeof(float);
              tap_stride = dev_tf_.num_taps * D;
            }
          } else if (capture_df && static_cast<size_t>(l) < df_tap_index_.size()) {
            const int32_t ti = df_tap_index_[static_cast<size_t>(l)];
            if (ti >= 0) {
              tap_va = df_tap_buf_.va + df_sc_.tap_f32_off + static_cast<size_t>(ti) * D * sizeof(float);
              tap_f16_va = df_tap_buf_.va + df_sc_.tap_f16_off + static_cast<size_t>(ti) * D * sizeof(uint16_t);
              tap_stride = static_cast<int32_t>(df_cfg_.target_layer_ids.size()) * D;
            }
          }
        }
        const bool next_has_lora_had =
            !is_last_active && !next_skip_prenorm &&
            ((runtime_lora_loaded_ && static_cast<size_t>(next_l) < runtime_lora_dev_layers_.size() &&
              runtime_lora_dev_layers_[static_cast<size_t>(next_l)].has_any) ||
             (M_lora > 0));
        const bool next_want_had128 =
            !is_last_active && !next_skip_prenorm &&
            (dev_layers_[static_cast<size_t>(next_l)].qkvg.kind == DevMatKind::Had128S4H75) &&
            (k_.post_res_pre_norm_had128 != nullptr) && (D % 128 == 0);
        const bool next_want_fitq2_attn =
            !is_last_active && !next_skip_prenorm &&
            can_fitq2_attn_norm_fuse(dev_layers_[static_cast<size_t>(next_l)]);
#if !defined(ANNUL_HAS_CATALYST_METAL) || !ANNUL_HAS_CATALYST_METAL
        if (next_want_had128) {
          const bool use_iu4_n = can_had128_iu4(D, next_has_lora_had);
          const uint64_t next_f32 = next_has_lora_had ? sc_va(sc_.norm_f32_off) : 0ull;
          const uint64_t x_gs_n = sc_va(sc_.act_q8_d_off) +
                                  static_cast<size_t>(M) * static_cast<size_t>(D >> 7) * sizeof(float);
          if (!emit(k_.post_res_pre_norm_had128, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.h_off), err) &&
                             kp.push_ptr(sc_va(sc_.delta_off), err) &&
                             kp.push_ptr(dl.post_ffn_ln, err) &&
                             kp.push_ptr(next_norm_w, err) &&
                             kp.push_ptr(next_f32, err) &&
                             kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                             kp.push_ptr(x_gs_n, err) &&
                             kp.push_ptr(tap_va, err) &&
                             kp.push_ptr(tap_f16_va, err) &&
                             kp.push<int32_t>(tap_stride, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                             kp.push<float>(arch_.post_norm_eps, err) &&
                             kp.push<float>(arch_.rms_norm_eps, err) &&
                             kp.push<int32_t>(next_centered, err) &&
                             kp.push<int32_t>(use_iu4_n ? 1 : 0, err) &&
                             kp.push<float>(iu4_clip, err);
                    })) {
            return false;
          }
          had128_norm_ready = true;
          fitq2_norm_ready = false;
          fitq2_norm_is_s4 = false;
        } else if (next_want_fitq2_attn) {
          const bool use_fq_s4_n = can_fitq2_iu4(D, next_has_lora_had) &&
                                   (k_.post_res_pre_norm_fitq2_prep_x_s4 != nullptr);
          const uint64_t next_f32 = next_has_lora_had ? sc_va(sc_.norm_f32_off) : 0ull;
          const uint64_t x_fq8_n = exl3_scratch_buf_.va + exl3i8_x_q8_off_;
          const uint64_t x_fds_n = exl3_scratch_buf_.va + exl3i8_x_d_off_;
          if (!emit(use_fq_s4_n ? k_.post_res_pre_norm_fitq2_prep_x_s4 : k_.post_res_pre_norm_fitq2_prep_x,
                    static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      bool ok = kp.push_ptr(sc_va(sc_.h_off), err) &&
                                kp.push_ptr(sc_va(sc_.delta_off), err) &&
                                kp.push_ptr(dl.post_ffn_ln, err) &&
                                kp.push_ptr(next_norm_w, err) &&
                                kp.push_ptr(dev_layers_[static_cast<size_t>(next_l)].mixa_q.suh_va, err) &&
                                kp.push_ptr(next_f32, err) &&
                                kp.push_ptr(sc_va(sc_.act_q8_qs_off), err) &&
                                kp.push_ptr(sc_va(sc_.act_q8_d_off), err) &&
                                kp.push_ptr(x_fq8_n, err) &&
                                kp.push_ptr(x_fds_n, err) &&
                                kp.push_ptr(tap_va, err) &&
                                kp.push_ptr(tap_f16_va, err) &&
                                kp.push<int32_t>(tap_stride, err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                                kp.push<float>(arch_.post_norm_eps, err) &&
                                kp.push<float>(arch_.rms_norm_eps, err) &&
                                kp.push<int32_t>(next_centered, err);
                      if (use_fq_s4_n) ok = ok && kp.push<float>(iu4_clip, err);
                      return ok;
                    })) {
            return false;
          }
          had128_norm_ready = false;
          fitq2_norm_ready = true;
          fitq2_norm_is_s4 = use_fq_s4_n;
        } else
#endif
        {
          (void)next_want_had128;
          (void)next_want_fitq2_attn;
          (void)next_has_lora_had;
          had128_norm_ready = false;
          fitq2_norm_ready = false;
          fitq2_norm_is_s4 = false;
          const uint64_t next_norm_f32 = next_skip_prenorm ? 0ull : sc_va(sc_.norm_f32_off);
          if (!emit(k_.post_res_pre_norm, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.h_off), err) &&
                             kp.push_ptr(sc_va(sc_.delta_off), err) &&
                             kp.push_ptr(dl.post_ffn_ln, err) &&
                             kp.push_ptr(next_norm_w, err) &&
                             kp.push_ptr(next_norm_f32, err) &&
                             kp.push_ptr(next_f16, err) &&
                             kp.push_ptr(next_bf16, err) &&
                             kp.push_ptr(out_qs, err) && kp.push_ptr(out_qd, err) &&
                             kp.push_ptr(tap_va, err) &&
                             kp.push_ptr(tap_f16_va, err) &&
                             kp.push<int32_t>(tap_stride, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                             kp.push<float>(arch_.post_norm_eps, err) &&
                             kp.push<float>(arch_.rms_norm_eps, err) &&
                             kp.push<int32_t>(next_centered, err);
                    })) {
            return false;
          }
        }
        // 3h. Optional SoloSpec Core->Readout bridge + per-layer slot conv / context re-injection before next draft layer.
        if (!is_last_active && use_tf_draft) {
          const int32_t next_li = li + 1;
          const bool run_bridge = dev_tf_.has_bridge() && (next_li == dev_tf_.bridge_layer_idx);
          const bool run_lmix = dev_tf_.has_layer_mix() && (next_li < dev_tf_.num_draft_layers);
          if (run_bridge) {
            const uint64_t bn_va = ss_tf_scratch_.va + dev_tf_.bridge_norm_off;
            const uint64_t bh_va = ss_tf_scratch_.va + dev_tf_.bridge_h_off;
            const int32_t br = dev_tf_.bridge_dim;
            if (!emit(k_.tf_bridge_rmsnorm, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.h_off), err) &&
                               kp.push_ptr(dev_tf_.bridge_norm_w, err) &&
                               kp.push_ptr(bn_va, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(D, err) &&
                               kp.push<float>(dev_tf_.eps, err);
                      }) ||
                !emit(k_.tf_gemm_m, static_cast<uint32_t>((br + 3) / 4), static_cast<uint32_t>(M), 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(dev_tf_.bridge_down, err) &&
                               kp.push_ptr(bn_va, err) &&
                               kp.push_ptr(bh_va, err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(br, err) &&
                               kp.push<int32_t>(D, err) &&
                               kp.push<int32_t>(1, err) &&
                               kp.push<int32_t>(0, err);
                      }) ||
                !emit(k_.tf_gemm_m, static_cast<uint32_t>((D + 3) / 4), static_cast<uint32_t>(M), 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(dev_tf_.bridge_up, err) &&
                               kp.push_ptr(bh_va, err) &&
                               kp.push_ptr(sc_va(sc_.h_off), err) &&
                               kp.push<int32_t>(M, err) &&
                               kp.push<int32_t>(D, err) &&
                               kp.push<int32_t>(br, err) &&
                               kp.push<int32_t>(0, err) &&
                               kp.push<int32_t>(1, err);
                      })) {
              return false;
            }
          }
          if (run_lmix) {
            const uint64_t lconv_va =
                dev_tf_.layer_slot_conv_w +
                static_cast<size_t>(next_li) * 3u * static_cast<size_t>(D) * sizeof(float);
            const uint64_t lgate_va =
                dev_tf_.layer_ctx_gate +
                static_cast<size_t>(next_li) * static_cast<size_t>(dev_tf_.block_size) *
                    static_cast<size_t>(D) * sizeof(float);
            const uint64_t fc_base_va = ss_tf_scratch_.va + dev_tf_.fused_ctx_off;
            auto emit_lmix_seg = [&](size_t seg_idx, int32_t row_off, int32_t width) -> bool {
              const uint64_t fc_va = fc_base_va + seg_idx * static_cast<size_t>(D) * sizeof(float);
              const uint64_t h_seg_va =
                  sc_va(sc_.h_off) + static_cast<size_t>(row_off) * static_cast<size_t>(D) * sizeof(float);
              return emit(k_.tf_layer_mix, 1, 1, 1, 256, 1, 1,
                          [&](GpuArgPacker& kp) {
                            return kp.push_ptr(fc_va, err) &&
                                   kp.push_ptr(lconv_va, err) &&
                                   kp.push_ptr(lgate_va, err) &&
                                   kp.push_ptr(h_seg_va, err) &&
                                   kp.push<int32_t>(width, err) &&
                                   kp.push<int32_t>(D, err);
                          });
            };
            if (!is_batched) {
              if (!emit_lmix_seg(0, 0, M)) return false;
            } else {
              for (size_t b = 0; b < tf_segs.size(); ++b) {
                if (!emit_lmix_seg(b, tf_segs[b].row_off, tf_segs[b].width)) return false;
              }
            }
          }
          if (run_bridge || run_lmix) {
            if (!emit_input_norm_for_layer(next_l)) return false;
          }
        }
        if (vspec.record_state) {
          if (!emit(k_.loop_copy_rms, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.h_off), err) &&
                             kp.push_ptr(0ull, err) &&
                             kp.push_ptr(loop_cur_states_va, err) &&
                             kp.push<int32_t>(vspec.state_idx, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                             kp.push<float>(kLoopCtrlEps, err);
                    })) {
            return false;
          }
        }
        if (vspec.swap_states) {
          std::swap(loop_prev_states_va, loop_cur_states_va);
        }
        if (opts_.profile_phases) {
          if (!burst.flush(err)) return false;
          prof_mlp += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        }
      }
#if defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
      fitq2_ze_cur_iu4_ = false;
#endif

      // 4. LM Head + output_multiplier + final_logit_softcapping + argmax (only for last n_logit_rows!)
      std::chrono::steady_clock::time_point tlm0{};
      if (opts_.profile_phases && n_logit_rows > 0) {
        tlm0 = std::chrono::steady_clock::now();
      }
      if (n_logit_rows > 0) {
        const int32_t row_off = M - n_logit_rows;
        const uint64_t ln_f32 = sc_va(sc_.norm_f32_off) + static_cast<size_t>(row_off) * D * sizeof(float);
        const uint64_t ln_f16 = sc_va(sc_.act_f16_off) + static_cast<size_t>(row_off) * D * sizeof(uint16_t);
        const uint64_t ln_bf16 = sc_va(sc_.act_bf16_off) + static_cast<size_t>(row_off) * D * sizeof(uint16_t);
        const uint64_t ln_qs = sc_va(sc_.act_q8_qs_off) + static_cast<size_t>(row_off) * D;
        const uint64_t ln_qd = sc_va(sc_.act_q8_d_off) + static_cast<size_t>(row_off) * (D / 32) * sizeof(float);
        if (want_shortlist) {
          if (!emit_lm_head_shortlist_aql(burst, ln_f16, ln_qs, ln_qd, n_logit_rows,
                                          sl_force_ids_va, sl_dev_n_force_va, sparse_only, err)) {
            return false;
          }
        } else {
          if (!emit_linear_aql(burst, dev_lm_head_,
                               ln_f32, ln_f16, ln_bf16, ln_qs, ln_qd, logits_buf_.va, n_logit_rows, 0, err) ||
              !emit(k_.logit_softcap, static_cast<uint32_t>((arch_.vocab_size + 255) / 256),
                    static_cast<uint32_t>(n_logit_rows), 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(logits_buf_.va, err) &&
                             kp.push<int32_t>(n_logit_rows, err) &&
                             kp.push<int32_t>(arch_.vocab_size, err) &&
                             kp.push<float>(arch_.output_multiplier, err) &&
                             kp.push<float>(arch_.final_logit_softcapping, err);
                    })) {
            return false;
          }
        }
        if (!sparse_only) {
          if (!emit(k_.argmax_f32, static_cast<uint32_t>(n_logit_rows), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(logits_buf_.va, err) &&
                             kp.push_ptr(sc_va(sc_.argmax_off), err) &&
                             kp.push<int32_t>(n_logit_rows, err) &&
                             kp.push<int32_t>(arch_.vocab_size, err);
                    })) {
            return false;
          }
        }
      }

      const bool wait_main = !async_stage1 && (fused_verify == nullptr || has_margin_guard);
      if (!burst.flush(err, /*wait_completion=*/wait_main)) return false;
      if (has_margin_guard) {
        std::vector<float> margins(static_cast<size_t>(n_logit_rows), 0.0f);
        if (!gpu_d2h(margins.data(), sl_scratch_buf_, sl_out_margin_off_,
                     static_cast<size_t>(n_logit_rows) * sizeof(float), err)) {
          return false;
        }
        bool need_fallback = false;
        for (float mg : margins) {
          if (mg < opts_.lm_head_shortlist_margin_min) {
            need_fallback = true;
            break;
          }
        }
        if (need_fallback) {
          last_lm_head_fell_back_ = true;
          const int32_t row_off = M - n_logit_rows;
          const uint64_t ln_f32 = sc_va(sc_.norm_f32_off) + static_cast<size_t>(row_off) * D * sizeof(float);
          const uint64_t ln_f16 = sc_va(sc_.act_f16_off) + static_cast<size_t>(row_off) * D * sizeof(uint16_t);
          const uint64_t ln_bf16 = sc_va(sc_.act_bf16_off) + static_cast<size_t>(row_off) * D * sizeof(uint16_t);
          const uint64_t ln_qs = sc_va(sc_.act_q8_qs_off) + static_cast<size_t>(row_off) * D;
          const uint64_t ln_qd = sc_va(sc_.act_q8_d_off) + static_cast<size_t>(row_off) * (D / 32) * sizeof(float);
          GpuBurst fb_burst(this, 16u);
          if (!emit_linear_aql(fb_burst, dev_lm_head_, ln_f32, ln_f16, ln_bf16, ln_qs, ln_qd,
                               logits_buf_.va, n_logit_rows, 0, err) ||
              !fb_burst.emit(k_.logit_softcap, static_cast<uint32_t>((arch_.vocab_size + 255) / 256),
                             static_cast<uint32_t>(n_logit_rows), 1, 256, 1, 1,
                             [&](GpuArgPacker& kp) {
                               return kp.push_ptr(logits_buf_.va, err) &&
                                      kp.push<int32_t>(n_logit_rows, err) &&
                                      kp.push<int32_t>(arch_.vocab_size, err) &&
                                      kp.push<float>(arch_.output_multiplier, err) &&
                                      kp.push<float>(arch_.final_logit_softcapping, err);
                             }, err) ||
              !fb_burst.emit(k_.argmax_f32, static_cast<uint32_t>(n_logit_rows), 1, 1, 256, 1, 1,
                             [&](GpuArgPacker& kp) {
                               return kp.push_ptr(logits_buf_.va, err) &&
                                      kp.push_ptr(sc_va(sc_.argmax_off), err) &&
                                      kp.push<int32_t>(n_logit_rows, err) &&
                                      kp.push<int32_t>(arch_.vocab_size, err);
                             }, err) ||
              !fb_burst.flush(err)) {
            return false;
          }
        }
      }
      if (pending_armed) {
        pending_entry.key = cache_key;
        pending_entry.lru_tick = ++graph_lru_clock_;
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
        constexpr size_t kMaxCache = 256u;
#else
        constexpr size_t kMaxCache = 64u;
#endif
        if (graph_cache_.size() >= kMaxCache) {
          size_t victim = 0;
          for (size_t i = 1; i < graph_cache_.size(); ++i) {
            if (graph_cache_[i].lru_tick < graph_cache_[victim].lru_tick) victim = i;
          }
          destroy_graph_entry(graph_cache_[victim]);
          graph_cache_[victim] = std::move(pending_entry);
        } else {
          graph_cache_.push_back(std::move(pending_entry));
        }
        pending_committed = true;
      }
      if (opts_.profile_phases) {
        const auto tnow = std::chrono::steady_clock::now();
        if (n_logit_rows > 0) prof_lm = std::chrono::duration<double, std::milli>(tnow - tlm0).count();
        last_phase_timings_.attn_ms = prof_attn;
        last_phase_timings_.mlp_ms = prof_mlp;
        last_phase_timings_.lm_head_ms = prof_lm;
        last_phase_timings_.total_ms = std::chrono::duration<double, std::milli>(tnow - t_step0).count();
      }
    }

  readback_outputs:
    if (fused_verify != nullptr && fused_verify->out_batch_summaries != nullptr &&
        fused_verify->sampling64 != nullptr && fused_verify->n_streams > 0) {
      const int32_t C = fused_verify->n_streams;
      const int32_t V_b = fused_verify->per_stream_rows;
      const int32_t nl = kv_visit_count();
      const int32_t tap_dim = static_cast<int32_t>(df_cfg_.target_layer_ids.size()) * D;
      GpuBurst tail(this, static_cast<size_t>(C) * 4u, /*is_tail=*/true);
      const uint64_t dev_caps = graph_meta_buf_.va + compact_ring_caps_off_;
      for (int32_t b = 0; b < C; ++b) {
        const uint64_t dev_kp = graph_meta_buf_.va + offsetof(GraphMetaHost, batch_keep) +
                                static_cast<size_t>(b) * sizeof(int32_t);
        const uint64_t dev_path = graph_meta_buf_.va + offsetof(GraphMetaHost, batch_path) +
                                  static_cast<size_t>(b) * static_cast<size_t>(kMaxTreeGraphTokens) * sizeof(int32_t);
        const uint64_t dev_kptrs = graph_meta_buf_.va + compact_batch_k_off_ +
                                   static_cast<size_t>(b) * static_cast<size_t>(nl) * sizeof(uint64_t);
        const uint64_t dev_vptrs = graph_meta_buf_.va + compact_batch_v_off_ +
                                   static_cast<size_t>(b) * static_cast<size_t>(nl) * sizeof(uint64_t);
        if (!emit_tree_coupled_verify(tail, b, err) ||
            !emit_kv_tree_compact64(tail, dev_kptrs, dev_vptrs, dev_caps, dev_path,
                                    /*dev_bp=*/0ull, dev_kp,
                                    fused_verify->stream_base_pos[static_cast<size_t>(b)], 1, err)) {
          return false;
        }
        if (solospec_tail_fusion_loaded_ && ss_tf_scratch_.va != 0ull && k_.tf_copy_from_path != nullptr) {
          const int32_t sid = fused_verify->stream_slots[static_cast<size_t>(b)];
          const auto& s_tf = slots_[static_cast<size_t>(sid)];
          if (s_tf.ss_last_tap.va != 0ull) {
            const int32_t in_d = dev_tf_.num_taps * D;
            const uint64_t src_va = ss_tf_scratch_.va + dev_tf_.tap_scratch_off;
            if (!tail.emit(k_.tf_copy_from_path, static_cast<uint32_t>((in_d + 255) / 256), 1, 1, 256, 1, 1,
                           [&](GpuArgPacker& kp) {
                             return kp.push_ptr(src_va, err) && kp.push_ptr(s_tf.ss_last_tap.va, err) &&
                                    kp.push_ptr(dev_path, err) && kp.push_ptr(dev_kp, err) &&
                                    kp.push<int32_t>(b * V_b, err) && kp.push<int32_t>(V_b, err) &&
                                    kp.push<int32_t>(in_d, err);
                           }, err)) {
              return false;
            }
          }
        }
        if (dflash2_loaded_ && C == 1 && k_.dflash2_compact_taps != nullptr) {
          const uint64_t src_f16 = df_tap_buf_.va + df_sc_.tap_f16_off;
          const uint64_t src_f32 = (df_fc_.kind == DevMatKind::Mxfp4Soa) ? 0ull : (df_tap_buf_.va + df_sc_.tap_f32_off);
          const uint64_t dst_f16 = df_tap_compact_buf_.va + df_sc_.ctap_f16_off;
          const uint64_t dst_f32 = (df_fc_.kind == DevMatKind::Mxfp4Soa) ? 0ull : (df_tap_compact_buf_.va + df_sc_.ctap_f32_off);
          if (!tail.emit(k_.dflash2_compact_taps,
                         static_cast<uint32_t>((tap_dim + 255) / 256),
                         static_cast<uint32_t>(V_b), 1, 256, 1, 1,
                         [&](GpuArgPacker& kp) {
                           return kp.push_ptr(src_f16, err) && kp.push_ptr(src_f32, err) &&
                                  kp.push_ptr(dst_f16, err) && kp.push_ptr(dst_f32, err) &&
                                  kp.push_ptr(dev_path, err) && kp.push_ptr(dev_kp, err) &&
                                  kp.push<int32_t>(0, err) && kp.push<int32_t>(0, err) &&
                                  kp.push<int32_t>(tap_dim, err) && kp.push<int32_t>(V_b, err);
                         }, err)) {
            return false;
          }
        }
      }
      if (!tail.flush(err, /*wait_completion=*/true) ||
          !gpu_d2h(fused_verify->out_batch_summaries, graph_meta_buf_, verify_summary64_off_,
                   static_cast<size_t>(C) * sizeof(muse_tree::MuseTreeVerifySummary), err)) {
        return false;
      }
      return true;
    }
    if (fused_verify != nullptr && fused_verify->plan64 != nullptr &&
        fused_verify->sampling64 != nullptr && fused_verify->out_summary64 != nullptr) {
      GpuBurst tail(this, 2u, /*is_tail=*/true);
      const uint64_t dev_kp = graph_meta_buf_.va + offsetof(GraphMetaHost, keep);
      const uint64_t dev_path = graph_meta_buf_.va + offsetof(GraphMetaHost, accepted_path);
      const uint64_t dev_kptrs = graph_meta_buf_.va + compact_k_ptrs_off_;
      const uint64_t dev_vptrs = graph_meta_buf_.va + compact_v_ptrs_off_;
      const uint64_t dev_caps = graph_meta_buf_.va + compact_ring_caps_off_;
      if (!emit_tree_coupled_verify(tail, 0, err) ||
          !emit_kv_tree_compact64(tail, dev_kptrs, dev_vptrs, dev_caps, dev_path,
                                  /*dev_bp=*/0ull, dev_kp, fused_verify->plan64->base_pos, 1, err) ||
          !tail.flush(err, /*wait_completion=*/true) ||
          !gpu_d2h(fused_verify->out_summary64, graph_meta_buf_, verify_summary64_off_,
                   sizeof(muse_tree::MuseTreeVerifySummary), err)) {
        return false;
      }
      return true;
    }
    if (fused_verify != nullptr && fused_verify->plan != nullptr &&
        fused_verify->sampling != nullptr && fused_verify->out_summary != nullptr) {
      // Compact layer tables & verify plan args were uploaded prior to TreeVerify launch.
      GpuBurst tail(this, 2u, /*is_tail=*/true);
      const uint64_t dev_kp = graph_meta_buf_.va + offsetof(GraphMetaHost, keep);
      const uint64_t dev_path = graph_meta_buf_.va + offsetof(GraphMetaHost, accepted_path);
      const uint64_t dev_sum = graph_meta_buf_.va + verify_summary_off_;
      const uint64_t dev_kptrs = graph_meta_buf_.va + compact_k_ptrs_off_;
      const uint64_t dev_vptrs = graph_meta_buf_.va + compact_v_ptrs_off_;
      const uint64_t dev_caps = graph_meta_buf_.va + compact_ring_caps_off_;
      if (!emit_solospec_sparse_verify(
              tail,
              sl_scratch_buf_.va + sl_out_ids_off_,
              sl_scratch_buf_.va + sl_out_logits_off_,
              sl_scratch_buf_.va + sl_out_cnt_off_,
              sl_id_stride_,
              *fused_verify->plan,
              *fused_verify->sampling,
              dev_kp, dev_path, dev_sum, err) ||
          !emit_kv_tree_compact(
              tail, dev_kptrs, dev_vptrs, dev_caps, dev_path,
              /*dev_bp=*/0ull, dev_kp, fused_verify->plan->base_pos, 1, err) ||
          !tail.flush(err, /*wait_completion=*/true) ||
          !gpu_d2h(fused_verify->out_summary, graph_meta_buf_, verify_summary_off_,
                   sizeof(SparseVerifySummary), err)) {
        return false;
      }
      return true;
    }
    out_argmax.resize(static_cast<size_t>(n_logit_rows));
    if (n_logit_rows > 0) {
      if (sparse_only && !last_lm_head_fell_back_) {
        if (skip_sparse_d2h) {
          return true;
        }
        const size_t n_elems = static_cast<size_t>(n_logit_rows) * static_cast<size_t>(sl_id_stride_);
        out_sparse->n_rows = n_logit_rows;
        out_sparse->id_stride = sl_id_stride_;
        out_sparse->ids.resize(n_elems);
        out_sparse->logits.resize(n_elems);
        out_sparse->counts.resize(static_cast<size_t>(n_logit_rows));
        if (!gpu_d2h(out_sparse->ids.data(), sl_scratch_buf_, sl_out_ids_off_,
                     n_elems * sizeof(int32_t), err) ||
            !gpu_d2h(out_sparse->logits.data(), sl_scratch_buf_, sl_out_logits_off_,
                     n_elems * sizeof(float), err) ||
            !gpu_d2h(out_sparse->counts.data(), sl_scratch_buf_, sl_out_cnt_off_,
                     static_cast<size_t>(n_logit_rows) * sizeof(int32_t), err)) {
          return false;
        }
        for (int32_t m = 0; m < n_logit_rows; ++m) {
          const auto rw = out_sparse->row(m);
          const int32_t cnt = std::max(0, std::min(rw.count, sl_id_stride_));
          int32_t best = 0;
          float best_v = -std::numeric_limits<float>::infinity();
          bool have = false;
          for (int32_t i = 0; i < cnt; ++i) {
            const float v = rw.logits[i];
            const int32_t id = rw.ids[i];
            if (std::isfinite(v) && (!have || v > best_v || (v == best_v && id < best))) {
              best_v = v;
              best = id;
              have = true;
            }
          }
          out_argmax[static_cast<size_t>(m)] = best;
        }
      } else {
        if (out_sparse) out_sparse->clear();
        if (!gpu_d2h(out_argmax.data(), scratch_buf_, sc_.argmax_off,
                     static_cast<size_t>(n_logit_rows) * sizeof(int32_t), err)) {
          return false;
        }
        if (out_logits) {
          const size_t n_floats = static_cast<size_t>(n_logit_rows) * arch_.vocab_size;
          out_logits->resize(n_floats);
          if (!gpu_d2h(out_logits->data(), logits_buf_, 0, n_floats * sizeof(float), err)) {
            return false;
          }
        }
      }
    }
    if (out_hidden) {
      const size_t n_h = static_cast<size_t>(M) * D;
      out_hidden->resize(n_h);
      if (!gpu_d2h(out_hidden->data(), scratch_buf_, sc_.norm_f32_off, n_h * sizeof(float), err)) {
        return false;
      }
    }

    if (capture_ss_tap && !capture_tc_tap && mode == ForwardMode::Standard && ((!is_batched && M > 1) || is_batched)) {
      const int32_t in_d = dev_tf_.num_taps * D;
      const uint64_t src_va = ss_tf_scratch_.va + dev_tf_.tap_scratch_off;
      GpuBurst tap_burst(this, static_cast<size_t>(is_batched ? M : 1) + 1u);
      if (!is_batched) {
        const int32_t src_off = (M - 1) * in_d;
        const uint64_t dst_va = slots_[static_cast<size_t>(single_slot_id)].ss_last_tap.va;
        if (!tap_burst.emit(k_.tf_copy, static_cast<uint32_t>((in_d + 255) / 256), 1, 1, 256, 1, 1,
                            [&](GpuArgPacker& kp) {
                              return kp.push_ptr(src_va, err) && kp.push_ptr(dst_va, err) &&
                                     kp.push<int32_t>(src_off, err) && kp.push<int32_t>(in_d, err);
                            }, err) ||
            !tap_burst.flush(err)) {
          return false;
        }
      } else {
        for (int32_t b = 0; b < M; ++b) {
          const int32_t src_off = b * in_d;
          const uint64_t dst_va = slots_[static_cast<size_t>(batch_slots[static_cast<size_t>(b)])].ss_last_tap.va;
          if (!tap_burst.emit(k_.tf_copy, static_cast<uint32_t>((in_d + 255) / 256), 1, 1, 256, 1, 1,
                              [&](GpuArgPacker& kp) {
                                return kp.push_ptr(src_va, err) && kp.push_ptr(dst_va, err) &&
                                       kp.push<int32_t>(src_off, err) && kp.push<int32_t>(in_d, err);
                              }, err)) {
            return false;
          }
        }
        if (!tap_burst.flush(err)) return false;
      }
    }

    if (mode == ForwardMode::Standard) {
      if (!is_batched) {
        auto& s = slots_[static_cast<size_t>(single_slot_id)];
        s.pos += M;
        s.max_written_pos = std::max(s.max_written_pos, s.pos);
      } else {
        // A plain tick may be followed by a smaller tree cohort. Commit its
        // rows in the same slot order before publishing the target positions.
        if (taps == DFlashTaps::ResumeSampled && capture_df && !capture_ss_tap &&
            std::all_of(batch_slots.begin(), batch_slots.end(), [&](int32_t sid) {
              return slots_[static_cast<size_t>(sid)].df_ctx_pos == slots_[static_cast<size_t>(sid)].pos;
            })) {
          if (!commit_dflash2_taps_batch_aql(batch_slots, {}, {}, 0, M, err)) {
            for (int32_t sid : batch_slots) reset_slot(sid);
            return false;
          }
        }
        const auto now = std::chrono::steady_clock::now();
        for (int32_t b = 0; b < M; ++b) {
          auto& s = slots_[static_cast<size_t>(batch_slots[static_cast<size_t>(b)])];
          s.pos += 1;
          s.max_written_pos = std::max(s.max_written_pos, s.pos);
          s.cached_tokens.push_back(tokens[static_cast<size_t>(b)]);
          touch_slot_state(s, /*set_touched=*/true, now);
        }
      }
    } else if (!is_batched) {
      auto& s = slots_[static_cast<size_t>(single_slot_id)];
      s.max_written_pos = std::max(s.max_written_pos, pos0 + M);
    } else {
      for (int32_t b = 0; b < M; ++b) {
        auto& s = slots_[static_cast<size_t>(batch_slots[static_cast<size_t>(b)])];
        const int32_t rpos = batch_row_pos.empty() ? s.pos : batch_row_pos[static_cast<size_t>(b)];
        s.max_written_pos = std::max(s.max_written_pos, rpos + 1);
      }
    }
    return true;
  }

  bool emit_solospec_refine_step_gpu(
      int32_t C,
      int32_t B_blk,
      int32_t Kcarry,
      std::string& err) {
    if (!k_.topk_sparse_f32 || !k_.solospec_refine_soft_carry) {
      err = "MuseGlimmerEngine: GPU module missing k_muse_solospec_refine_soft_carry (rebuild module)";
      return false;
    }
    if (C <= 0 || B_blk <= 1) return true;
    const int32_t M_ss = C * B_blk;
    const int32_t Kref = std::clamp<int32_t>(Kcarry, 1, muse_tree::kMuseMaxSelectorTopK);
    const uint64_t topk_vals_va = sl_scratch_buf_.va + sl_ss_topk_vals_off_;
    const uint64_t topk_ids_va = sl_scratch_buf_.va + sl_ss_topk_ids_off_;
    GpuBurst burst(this, 4u);
    return burst.emit(k_.topk_sparse_f32, static_cast<uint32_t>(M_ss), 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(sl_scratch_buf_.va + sl_out_ids_off_, err) &&
                               kp.push_ptr(sl_scratch_buf_.va + sl_out_logits_off_, err) &&
                               kp.push_ptr(sl_scratch_buf_.va + sl_out_cnt_off_, err) &&
                               kp.push<int32_t>(sl_id_stride_, err) &&
                               kp.push_ptr(topk_vals_va, err) &&
                               kp.push_ptr(topk_ids_va, err) &&
                               kp.push<int32_t>(M_ss, err) && kp.push<int32_t>(0, err) &&
                               kp.push<int32_t>(Kref, err);
                      }, err) &&
           burst.emit(k_.solospec_refine_soft_carry, static_cast<uint32_t>(C * (B_blk - 1)), 1, 1, 32, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(topk_vals_va, err) &&
                               kp.push_ptr(topk_ids_va, err) &&
                               kp.push_ptr(scratch_buf_.va + sc_.soft_tok_off, err) &&
                               kp.push_ptr(scratch_buf_.va + sc_.soft_prob_off, err) &&
                               kp.push_ptr(scratch_buf_.va + sc_.soft_cnt_off, err) &&
                               kp.push<int32_t>(B_blk, err) &&
                               kp.push<int32_t>(Kref, err) &&
                               kp.push<int32_t>(Kref, err) &&
                               kp.push<int32_t>(solospec::kMaxCarryTopK, err);
                      }, err) &&
           burst.flush(err, /*wait_completion=*/false);
  }

  bool upload_soft_draft(std::span<const int32_t> tokens, std::span<const float> probs,
                         std::span<const int32_t> counts, std::string& err) {
    if (!MuseSoftDraftScratch::validate(tokens, probs, counts, arch_.vocab_size, err)) return false;
    return gpu_h2d(scratch_buf_, sc_.soft_tok_off, tokens.data(), tokens.size_bytes(), err) &&
           gpu_h2d(scratch_buf_, sc_.soft_prob_off, probs.data(), probs.size_bytes(), err) &&
           gpu_h2d(scratch_buf_, sc_.soft_cnt_off, counts.data(), counts.size_bytes(), err);
  }
  bool forward_solospec_draft_impl(
      int32_t slot_id,
      int32_t pending_tok,
      int32_t committed_count,
      const solospec::SoloSpecCarryState* carry,
      std::vector<float>* out_logits,
      SparseLogitsBatch* out_sparse,
      std::vector<float>* out_hidden,
      std::string& err) {
    const int32_t B = solospec_adapter_.config.block_size;
    const int32_t mask_id = solospec_adapter_.config.mask_token_id;
    constexpr int32_t Kmax = solospec::kMaxCarryTopK;
    std::vector<int32_t> soft_toks(static_cast<size_t>(B) * Kmax, 0);
    std::vector<float> soft_probs(static_cast<size_t>(B) * Kmax, 0.0f);
    std::vector<int32_t> soft_cnts(static_cast<size_t>(B), 1);
    fill_soft_draft_rows(0, B, pending_tok, committed_count, mask_id, carry, soft_toks, soft_probs, soft_cnts);
    if (!upload_soft_draft(soft_toks, soft_probs, soft_cnts, err)) return false;

    std::vector<int32_t> argmax_dummy;
    const int32_t n_refine = opts_.solospec_refine_passes;
    if (n_refine <= 0) {
      return run_forward_aql({}, slot_id, {}, B, argmax_dummy, out_logits, err,
                             ForwardMode::SoloSpecDraft, nullptr, out_hidden, nullptr, false, out_sparse);
    }
    const int32_t Kref = std::clamp<int32_t>(opts_.solospec_refine_carry_k, 1, Kmax);
    for (int32_t rp = 0; rp <= n_refine; ++rp) {
      const bool is_last = (rp == n_refine);
      const bool gpu_sparse_mid = (!is_last && out_sparse != nullptr && sl_ready_ &&
                                   k_.topk_sparse_f32 != nullptr && k_.solospec_refine_soft_carry != nullptr);
      std::vector<float> tmp_logits;
      std::vector<float>* pass_logits = is_last ? out_logits : (gpu_sparse_mid ? nullptr : &tmp_logits);
      SparseLogitsBatch sp_mid;
      SparseLogitsBatch* pass_sparse = is_last ? out_sparse : (gpu_sparse_mid ? &sp_mid : nullptr);
      if (!run_forward_aql({}, slot_id, {}, B, argmax_dummy, pass_logits, err,
                           ForwardMode::SoloSpecDraft, nullptr, is_last ? out_hidden : nullptr,
                           nullptr, false, pass_sparse, nullptr, {}, {}, nullptr, false, 0, 0,
                           /*skip_sparse_d2h=*/gpu_sparse_mid)) {
        return false;
      }
      if (is_last) break;
      if (gpu_sparse_mid && !last_lm_head_fell_back_) {
        if (!emit_solospec_refine_step_gpu(1, B, Kref, err)) return false;
      } else {
        const int32_t V = arch_.vocab_size;
        if (static_cast<int32_t>(tmp_logits.size()) < B * V) {
          err = "MuseGlimmerEngine: dense refine pass missing logits";
          return false;
        }
        solospec::SoloSpecCarryState ref_carry{};
        build_dense_refine_carry(tmp_logits.data(), B, V, Kref, ref_carry);
        fill_soft_draft_rows(0, B, pending_tok, 0, mask_id, &ref_carry, soft_toks, soft_probs, soft_cnts);
        if (!gpu_h2d(scratch_buf_, sc_.soft_tok_off, soft_toks.data(), soft_toks.size() * sizeof(int32_t), err) ||
            !gpu_h2d(scratch_buf_, sc_.soft_prob_off, soft_probs.data(), soft_probs.size() * sizeof(float), err) ||
            !gpu_h2d(scratch_buf_, sc_.soft_cnt_off, soft_cnts.data(), soft_cnts.size() * sizeof(int32_t), err)) {
          return false;
        }
      }
    }
    return true;
  }

  bool forward_solospec_draft_batch_impl(
      std::span<const BatchedDraftSlot> reqs,
      int32_t total_m,
      std::vector<float>* out_logits,
      SparseLogitsBatch* out_sparse,
      std::vector<float>* out_hidden,
      std::string& err) {
    const int32_t mask_id = solospec_adapter_.config.mask_token_id;
    constexpr int32_t Kmax = solospec::kMaxCarryTopK;
    std::vector<int32_t> soft_toks(static_cast<size_t>(total_m) * Kmax, 0);
    std::vector<float> soft_probs(static_cast<size_t>(total_m) * Kmax, 0.0f);
    std::vector<int32_t> soft_cnts(static_cast<size_t>(total_m), 1);
    std::vector<int32_t> batch_slots(static_cast<size_t>(total_m), 0);
    std::vector<int32_t> batch_row_pos(static_cast<size_t>(total_m), 0);
    std::vector<int32_t> batch_bidir_end(static_cast<size_t>(total_m), 0);

    int32_t off = 0;
    for (const auto& r : reqs) {
      const int32_t base_p = slots_[static_cast<size_t>(r.slot_id)].pos;
      fill_soft_draft_rows(off, r.width, r.pending_tok, r.committed_count, mask_id, r.carry,
                           soft_toks, soft_probs, soft_cnts);
      for (int32_t j = 0; j < r.width; ++j) {
        batch_slots[static_cast<size_t>(off + j)] = r.slot_id;
        batch_row_pos[static_cast<size_t>(off + j)] = base_p + j;
        batch_bidir_end[static_cast<size_t>(off + j)] = base_p + r.width;
      }
      off += r.width;
    }
    if (!upload_soft_draft(soft_toks, soft_probs, soft_cnts, err)) return false;
    std::vector<int32_t> argmax_dummy;
    return run_forward_aql({}, -1, batch_slots, total_m, argmax_dummy, out_logits, err,
                           ForwardMode::SoloSpecDraft, nullptr, out_hidden, nullptr, false,
                           out_sparse, nullptr, batch_row_pos, batch_bidir_end);
  }

  bool forward_linear_verify_batch_impl(
      std::span<const BatchedLinearVerifySlot> reqs,
      int32_t total_m,
      std::vector<float>* out_logits,
      SparseLogitsBatch* out_sparse,
      std::vector<int32_t>* out_argmax,
      std::string& err) {
    std::vector<int32_t> flat_toks(static_cast<size_t>(total_m), 0);
    std::vector<int32_t> batch_slots(static_cast<size_t>(total_m), 0);
    std::vector<int32_t> batch_row_pos(static_cast<size_t>(total_m), 0);
    int32_t off = 0;
    for (const auto& r : reqs) {
      const int32_t base_p = slots_[static_cast<size_t>(r.slot_id)].pos;
      const int32_t L = static_cast<int32_t>(r.tokens.size());
      for (int32_t j = 0; j < L; ++j) {
        flat_toks[static_cast<size_t>(off + j)] = r.tokens[static_cast<size_t>(j)];
        batch_slots[static_cast<size_t>(off + j)] = r.slot_id;
        batch_row_pos[static_cast<size_t>(off + j)] = base_p + j;
      }
      off += L;
    }
    std::vector<int32_t> argmax_local;
    auto* dst_am = out_argmax ? out_argmax : &argmax_local;
    if (!run_forward_aql(flat_toks, -1, batch_slots, total_m, *dst_am, out_logits, err,
                         ForwardMode::LinearVerify, nullptr, nullptr, nullptr, false,
                         out_sparse, nullptr, batch_row_pos, {})) {
      return false;
    }
    if (solospec_tail_fusion_loaded_ || dflash2_loaded_) {
      int32_t tap_off = 0;
      for (const auto& r : reqs) {
        slots_[static_cast<size_t>(r.slot_id)].last_lv_tap_row_off = tap_off;
        tap_off += static_cast<int32_t>(r.tokens.size());
      }
    }
    return true;
  }

  bool forward_tree_verify_impl(
      int32_t slot_id,
      const solospec::VellumTreePlan& plan,
      const TreeVerifyCarrySpec* carry,
      std::vector<float>* out_logits,
      SparseLogitsBatch* out_sparse,
      std::string& err) {
    const int32_t V = plan.n_nodes;
    const int32_t C = (carry != nullptr) ? carry->n_nodes : 0;
    const int32_t M = V + C;
    std::vector<int32_t> toks(static_cast<size_t>(M), 0);
    for (int32_t m = 0; m < V; ++m) toks[static_cast<size_t>(m)] = plan.token_ids[static_cast<size_t>(m)];
    bool any_soft = false;
    for (int32_t c = 0; c < C; ++c) {
      if (carry->soft_slots[static_cast<size_t>(c)].count > 0) {
        any_soft = true;
      } else {
        const int32_t t = carry->token_ids[static_cast<size_t>(c)];
        toks[static_cast<size_t>(V + c)] = (t >= 0) ? t : solospec_adapter_.config.mask_token_id;
      }
    }
    if (any_soft) {
      constexpr int32_t Kmax = solospec::kMaxCarryTopK;
      std::vector<int32_t> soft_toks(static_cast<size_t>(M) * Kmax, 0);
      std::vector<float> soft_probs(static_cast<size_t>(M) * Kmax, 0.0f);
      std::vector<int32_t> soft_cnts(static_cast<size_t>(M), 1);
      for (int32_t m = 0; m < V; ++m) {
        soft_toks[static_cast<size_t>(m) * Kmax] = toks[static_cast<size_t>(m)];
        soft_probs[static_cast<size_t>(m) * Kmax] = 1.0f;
        soft_cnts[static_cast<size_t>(m)] = 1;
      }
      for (int32_t c = 0; c < C; ++c) {
        const int32_t dst = V + c;
        const auto& sl = carry->soft_slots[static_cast<size_t>(c)];
        if (sl.count > 0) {
          const int32_t cnt = sl.count;
          soft_cnts[static_cast<size_t>(dst)] = cnt;
          for (int32_t k = 0; k < cnt; ++k) {
            soft_toks[static_cast<size_t>(dst) * Kmax + k] = sl.entries[static_cast<size_t>(k)].token_id;
            soft_probs[static_cast<size_t>(dst) * Kmax + k] = sl.entries[static_cast<size_t>(k)].prob;
          }
        } else {
          soft_cnts[static_cast<size_t>(dst)] = 1;
          soft_toks[static_cast<size_t>(dst) * Kmax] = toks[static_cast<size_t>(dst)];
          soft_probs[static_cast<size_t>(dst) * Kmax] = 1.0f;
        }
      }
      if (!upload_soft_draft(soft_toks, soft_probs, soft_cnts, err)) return false;
    }
    std::vector<int32_t> argmax_dummy;
    return run_forward_aql(toks, slot_id, {}, M, argmax_dummy, out_logits, err,
                           ForwardMode::TreeVerify, &plan, nullptr, carry, any_soft, out_sparse);
  }

  bool compact_tree_kv_impl(
      int32_t slot_id,
      int32_t base_pos,
      int32_t n_nodes,
      std::span<const int32_t> accepted_path,
      std::span<const int32_t> accepted_tokens,
      std::string& err) {
    auto& s = slots_[static_cast<size_t>(slot_id)];
    const int32_t keep = static_cast<int32_t>(accepted_path.size());

    GraphMetaHost gm{};
    gm.base_pos = base_pos;
    gm.keep = keep;
    gm.seq_len = base_pos + n_nodes;
    gm.n_splits = 1;
    for (int32_t i = 0; i < keep; ++i) {
      gm.accepted_path[i] = accepted_path[static_cast<size_t>(i)];
    }

    if (!gpu_h2d(graph_meta_buf_, 0, &gm, sizeof(gm), err) ||
        !upload_compact_layer_tables(slot_id, err)) {
      return false;
    }

    GpuBurst burst(this, 4u);
    const uint64_t dev_bp = graph_meta_buf_.va + offsetof(GraphMetaHost, base_pos);
    const uint64_t dev_kp = graph_meta_buf_.va + offsetof(GraphMetaHost, keep);
    const uint64_t dev_path = graph_meta_buf_.va + offsetof(GraphMetaHost, accepted_path);
    const uint64_t dev_kptrs = graph_meta_buf_.va + compact_k_ptrs_off_;
    const uint64_t dev_vptrs = graph_meta_buf_.va + compact_v_ptrs_off_;
    const uint64_t dev_caps = graph_meta_buf_.va + compact_ring_caps_off_;
    if (!emit_kv_tree_compact(burst, dev_kptrs, dev_vptrs, dev_caps, dev_path, dev_bp, dev_kp,
                              base_pos, keep, err)) {
      return false;
    }
    if (solospec_tail_fusion_loaded_ && keep > 0 && k_.tf_copy &&
        ss_tf_scratch_.va != 0ull && s.ss_last_tap.va != 0ull) {
      const int32_t last_node = accepted_path[static_cast<size_t>(keep - 1)];
      const int32_t in_d = dev_tf_.num_taps * arch_.dim;
      const uint64_t src_va = ss_tf_scratch_.va + dev_tf_.tap_scratch_off;
      if (!burst.emit(k_.tf_copy, static_cast<uint32_t>((in_d + 255) / 256), 1, 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(src_va, err) && kp.push_ptr(s.ss_last_tap.va, err) &&
                               kp.push<int32_t>(last_node * in_d, err) && kp.push<int32_t>(in_d, err);
                      }, err)) {
        return false;
      }
    }
    if (!burst.flush(err)) return false;

    s.pos = base_pos + keep;
    s.max_written_pos = std::max(s.max_written_pos, base_pos + n_nodes);
    s.cached_tokens.insert(s.cached_tokens.end(), accepted_tokens.begin(), accepted_tokens.end());
    touch_slot_state(s);
    return true;
  }

  // The assistant attends a window of its own history. After a gap it may draft only once a whole one is rebuilt.
  [[nodiscard]] bool dflash2_window_whole(const MuseSlotState& s, int32_t end) const noexcept {
    return s.df_from == 0 || (df_cfg_.sliding_window > 0 && end - s.df_from >= df_cfg_.sliding_window);
  }

  // Whether a page whose assistant stopped behind it can still step back to a whole window there.
  [[nodiscard]] bool dflash2_in_reach(const MuseSlotState& s) const noexcept {
    const int32_t past = std::max(s.pos, s.max_written_pos) - s.df_ctx_pos;
    return s.df_ctx_pos > 0 && past > 0 && window_whole(s.df_from, s.df_ctx_pos, df_cfg_.sliding_window) &&
           past <= swa_ring_cap_ - arch_.sliding_window && past <= df_swa_ring_cap_ - df_cfg_.sliding_window;
  }

  // Every drafting entry passes here first, before it allocates or touches the GPU.
  bool dflash2_may_draft(int32_t slot_id, std::string& err) const {
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) {
      err = "MuseGlimmerEngine: invalid slot_id";
      return false;
    }
    if (!slot_dflash2_synced(slot_id)) {
      err = "MuseGlimmerEngine: slot DFlash-2 KV not synced with target KV";
      return false;
    }
    return true;
  }

  bool ensure_dflash2_slot_backed(int32_t slot_id, std::string& err, muse_kv::Hold hold = {}) {
    auto& s = slots_[static_cast<size_t>(slot_id)];
    if (s.df_ctx_k_buf.size && s.df_ctx_v_buf.size) return true;
    if (!back_kv_pair(slot_id, hold, dflash2_kv_buffer_bytes(),
                      s.df_ctx_k_buf, s.df_ctx_v_buf, err)) return false;
    ++s.kv_generation;
    return true;
  }

  // Project the first `n_commit` rows in df_tap_buf_ through fc + hidden_norm and append to slot's 5-layer DFlash-2 KV cache!
  bool emit_df_q8_quant(GpuBurst& burst, uint64_t x_f32_va, int32_t M_rows, int32_t K_dim, std::string& err) {
    return burst.emit(k_.quant_x_q8_1,
                      static_cast<uint32_t>((K_dim / 32 + 7) / 8),
                      static_cast<uint32_t>(M_rows), 1, 256, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(x_f32_va, err) &&
                               kp.push_ptr(df_scratch_buf_.va + df_sc_.x_qs_off, err) &&
                               kp.push_ptr(df_scratch_buf_.va + df_sc_.x_qd_off, err) &&
                               kp.push<int32_t>(M_rows, err) && kp.push<int32_t>(K_dim, err);
                      },
                      err);
  }

  bool df_use_q8_int8() const noexcept {
#if !defined(ANNUL_HAS_CATALYST_METAL) || !ANNUL_HAS_CATALYST_METAL
    const bool has_q8_int8_mm =
        (df_fc_.kind == DevMatKind::Mxfp4Soa)
            ? (k_.mxfp4_wmma16_int8 != nullptr && k_.mxfp4_wmma64_int8 != nullptr)
            : (df_fc_.kind == DevMatKind::Q8Soa)
                  ? (k_.q8_wmma16_int8 != nullptr && k_.q8_wmma64_int8 != nullptr)
                  : false;
    return (k_.quant_x_q8_1 != nullptr && k_.swiglu_q8 != nullptr && has_q8_int8_mm);
#else
    return false;
#endif
  }

  bool commit_dflash2_taps_aql(int32_t slot_id, int32_t n_commit, std::string& err,
                                int32_t skipped = 0, int32_t tap_row_off = 0) {
    if (!dflash2_loaded_ || n_commit <= 0) return true;
    if (!ensure_dflash2_slot_backed(slot_id, err)) return false;
    auto& s = slots_[static_cast<size_t>(slot_id)];
    const int32_t D = df_cfg_.dim;
    const int32_t concat_dim = static_cast<int32_t>(df_cfg_.target_layer_ids.size()) * D;
    const size_t row_elems = static_cast<size_t>(std::max(0, tap_row_off)) * static_cast<size_t>(concat_dim);
    const size_t tap_f32_src_off = df_sc_.tap_f32_off + row_elems * sizeof(float);
    const size_t tap_f16_src_off = df_sc_.tap_f16_off + row_elems * sizeof(uint16_t);

    // tap_f16_off was written directly on GPU inside k_muse_post_res_pre_norm (zero CPU copy for MXFP4!).
    if (df_fc_.kind != DevMatKind::Mxfp4Soa) {
      const size_t total = static_cast<size_t>(n_commit) * static_cast<size_t>(concat_dim);
      std::vector<float> tmp_f32(total);
      std::vector<uint16_t> tmp_bf16(total);
      if (!gpu_d2h(tmp_f32.data(), df_tap_buf_, tap_f32_src_off, total * sizeof(float), err)) return false;
      for (size_t i = 0; i < total; ++i) tmp_bf16[i] = f32_to_bf16_host(tmp_f32[i]);
      if (!gpu_h2d(df_tap_buf_, df_sc_.tap_bf16_off, tmp_bf16.data(), total * sizeof(uint16_t), err)) return false;
    }

    auto df_va = [&](size_t o) -> uint64_t { return df_scratch_buf_.va + o; };
    auto tap_va = [&](size_t o) -> uint64_t { return df_tap_buf_.va + o; };
    GpuBurst burst(this, 64u);
    auto emit = [&](const GpuKernelInfo* ki,
                    uint32_t gx, uint32_t gy, uint32_t gz,
                    uint16_t bx, uint16_t by, uint16_t bz,
                    auto&& pack_fn) -> bool {
      return burst.emit(ki, gx, gy, gz, bx, by, bz, pack_fn, err);
    };

    // 1. ctx_proj = fc(tap_concat) -> hidden_norm (+ Q8_1 for INT8 Tensor Core k_proj/v_proj)
    const bool use_q8 = df_use_q8_int8();
    const uint64_t ctx_qs = use_q8 ? df_va(df_sc_.x_qs_off) : 0ull;
    const uint64_t ctx_qd = use_q8 ? df_va(df_sc_.x_qd_off) : 0ull;
    if (!emit_linear_aql(burst, df_fc_,
                         tap_va(tap_f32_src_off), tap_va(tap_f16_src_off), tap_va(df_sc_.tap_bf16_off),
                         0ull, 0ull, df_va(df_sc_.ctx_proj_off), n_commit, 0, err) ||
        !emit(k_.rmsnorm, static_cast<uint32_t>(n_commit), 1, 1, 256, 1, 1,
              [&](GpuArgPacker& kp) {
                return kp.push_ptr(df_va(df_sc_.ctx_proj_off), err) &&
                       kp.push_ptr(df_hidden_norm_, err) &&
                       kp.push_ptr(df_va(df_sc_.ctx_norm_f32_off), err) &&
                       kp.push_ptr(df_va(df_sc_.ctx_norm_f16_off), err) &&
                       kp.push_ptr(df_va(df_sc_.ctx_norm_bf16_off), err) &&
                       kp.push_ptr(ctx_qs, err) && kp.push_ptr(ctx_qd, err) &&
                       kp.push<int32_t>(n_commit, err) && kp.push<int32_t>(D, err) &&
                       kp.push<float>(df_cfg_.rms_norm_eps, err);
              })) {
      return false;
    }

    // 2. For all 5 DFlash-2 layers, project ctx_norm -> K, V, apply k_norm + RoPE, store in SWA ring!
    const int32_t pos0 = s.df_ctx_pos + skipped;
    for (int32_t l = 0; l < df_cfg_.n_layers; ++l) {
      const auto& dl = df_layers_[static_cast<size_t>(l)];
      const uint64_t kc = s.df_ctx_k_buf.va + static_cast<size_t>(l) * df_kv_layer_bytes_;
      const uint64_t vc = s.df_ctx_v_buf.va + static_cast<size_t>(l) * df_kv_layer_bytes_;
      if (!emit_linear_aql(burst, dl.k_proj,
                           df_va(df_sc_.ctx_norm_f32_off), df_va(df_sc_.ctx_norm_f16_off),
                           df_va(df_sc_.ctx_norm_bf16_off), ctx_qs, ctx_qd, df_va(df_sc_.ctx_k_tmp_off),
                           n_commit, 0, err) ||
          !emit_linear_aql(burst, dl.v_proj,
                           df_va(df_sc_.ctx_norm_f32_off), df_va(df_sc_.ctx_norm_f16_off),
                           df_va(df_sc_.ctx_norm_bf16_off), ctx_qs, ctx_qd, df_va(df_sc_.ctx_v_tmp_off),
                           n_commit, 0, err) ||
          !emit(k_.dflash_qk_norm_rope, static_cast<uint32_t>(df_cfg_.n_kv_heads),
                static_cast<uint32_t>(n_commit), 1, 64, 1, 1,
                [&](GpuArgPacker& kp) {
                  return kp.push_ptr(df_va(df_sc_.ctx_k_tmp_off), err) &&
                         kp.push_ptr(df_va(df_sc_.ctx_v_tmp_off), err) &&
                         kp.push_ptr(dl.k_norm, err) &&
                         kp.push_ptr(kc, err) && kp.push_ptr(vc, err) &&
                         kp.push<int32_t>(pos0, err) && kp.push<int32_t>(n_commit, err) &&
                         kp.push<int32_t>(df_cfg_.n_kv_heads, err) &&
                         kp.push<int32_t>(df_cfg_.head_dim, err) &&
                         kp.push<int32_t>(df_swa_ring_cap_, err) &&
                         kp.push<int32_t>(0, err) &&
                         kp.push<float>(df_cfg_.rope_theta, err) &&
                         kp.push<float>(df_cfg_.rms_norm_eps, err);
                })) {
        return false;
      }
    }
    if (!burst.flush(err)) return false;
    s.df_ctx_pos = pos0 + n_commit;
    return true;
  }

  bool run_dflash2_step_aql(
      int32_t slot_id,
      int32_t anchor_tok,
      int32_t n_draft_override,
      DFlash2StepResult& out,
      std::string& err) {
    out = DFlash2StepResult{};
    if (!ensure_dflash2_slot_backed(slot_id, err)) return false;
    auto& s = slots_[static_cast<size_t>(slot_id)];
    const int32_t max_draft = std::max(1, df_cfg_.block_size - 1);
    const int32_t n_draft = (n_draft_override > 0 && n_draft_override <= max_draft)
                                ? n_draft_override
                                : max_draft;
    const int32_t B_blk = n_draft + 1;
    const int32_t D = df_cfg_.dim;
    const int32_t H = df_cfg_.intermediate_size;
    const int32_t V = arch_.vocab_size;

    if (s.pos + B_blk > opts_.max_ctx) {
      // Near context ceiling: fall back to single-token exact decode
      int32_t nt = 0;
      const int32_t one[1] = {anchor_tok};
      if (!prefill_slot(slot_id, one, nt, nullptr, err)) return false;
      out.committed_tokens = {nt};
      out.next_anchor = nt;
      return true;
    }

    const auto td0 = std::chrono::steady_clock::now();

    // 1. Build draft token block: [anchor_tok, mask_token_id x n_draft]
    std::vector<int32_t> draft_tok_in(static_cast<size_t>(B_blk), df_cfg_.mask_token_id);
    draft_tok_in[0] = anchor_tok;
    if (!gpu_h2d(df_scratch_buf_, df_sc_.tok_off, draft_tok_in.data(),
                 static_cast<size_t>(B_blk) * sizeof(int32_t), err)) {
      return false;
    }

    auto df_va = [&](size_t o) -> uint64_t { return df_scratch_buf_.va + o; };
    GpuBurst burst(this, 256u);
    auto emit = [&](const GpuKernelInfo* ki,
                    uint32_t gx, uint32_t gy, uint32_t gz,
                    uint16_t bx, uint16_t by, uint16_t bz,
                    auto&& pack_fn) -> bool {
      return burst.emit(ki, gx, gy, gz, bx, by, bz, pack_fn, err);
    };

    // 2. Embed draft block using shared target embed_tokens WITHOUT weightless RMSNorm
    // (per MuseGlimmerTextNormedEmbedding: DFlash-2 consumes raw unnormed embeddings!).
    const int32_t emb_fmt = (dev_embed_.kind == DevMatKind::Q8Soa) ? 0 : 1;
    if (!emit(k_.embed_norm, static_cast<uint32_t>(B_blk), 1, 1, 256, 1, 1,
              [&](GpuArgPacker& kp) {
                return kp.push_ptr(dev_embed_.va, err) &&
                       kp.push_ptr(dev_embed_.sc_va, err) &&
                       kp.push<int32_t>(dev_embed_.sc_stride, err) &&
                       kp.push_ptr(df_va(df_sc_.tok_off), err) &&
                       kp.push_ptr(df_va(df_sc_.delta_off), err) &&
                       kp.push_ptr(df_va(df_sc_.h_off), err) &&
                       kp.push<int32_t>(B_blk, err) && kp.push<int32_t>(D, err) &&
                       kp.push<int32_t>(emb_fmt, err) && kp.push<float>(arch_.rms_norm_eps, err);
              })) {
      return false;
    }

    // 3. Run all 5 DFlash-2 decoder layers (with GroupedDynamicCausalConv + bidirectional block attention!)
    const int32_t ctx_len = s.df_ctx_pos;
    const bool use_q8 = df_use_q8_int8();
    const uint64_t q8_qs = use_q8 ? df_va(df_sc_.x_qs_off) : 0ull;
    const uint64_t q8_qd = use_q8 ? df_va(df_sc_.x_qd_off) : 0ull;
    const int32_t qdim_df = df_cfg_.n_heads * df_cfg_.head_dim;
    for (int32_t l = 0; l < df_cfg_.n_layers; ++l) {
      const auto& dl = df_layers_[static_cast<size_t>(l)];
      const uint64_t ctx_k = s.df_ctx_k_buf.va + static_cast<size_t>(l) * df_kv_layer_bytes_;
      const uint64_t ctx_v = s.df_ctx_v_buf.va + static_cast<size_t>(l) * df_kv_layer_bytes_;

      // 3a. input_layernorm
      if (!emit(k_.rmsnorm, static_cast<uint32_t>(B_blk), 1, 1, 256, 1, 1,
                [&](GpuArgPacker& kp) {
                  return kp.push_ptr(df_va(df_sc_.h_off), err) &&
                         kp.push_ptr(dl.input_ln, err) &&
                         kp.push_ptr(df_va(df_sc_.norm_f32_off), err) &&
                         kp.push_ptr(df_va(df_sc_.act_f16_off), err) &&
                         kp.push_ptr(df_va(df_sc_.act_bf16_off), err) &&
                         kp.push_ptr(q8_qs, err) && kp.push_ptr(q8_qd, err) &&
                         kp.push<int32_t>(B_blk, err) && kp.push<int32_t>(D, err) &&
                         kp.push<float>(df_cfg_.rms_norm_eps, err);
                })) {
        return false;
      }

      // 3b. Optional attention_conv.prepare
      uint64_t attn_in_f32 = df_va(df_sc_.norm_f32_off);
      if (dl.attn_conv_base && dl.attn_conv_proj.va) {
        if (!emit_linear_aql(burst, dl.attn_conv_proj,
                             df_va(df_sc_.norm_f32_off), df_va(df_sc_.act_f16_off), df_va(df_sc_.act_bf16_off),
                             q8_qs, q8_qd, df_va(df_sc_.dyn_off), B_blk, 0, err) ||
            !emit(k_.dflash_conv, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(B_blk), 1,
                  256, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(df_va(df_sc_.norm_f32_off), err) &&
                           kp.push_ptr(dl.attn_conv_base, err) &&
                           kp.push_ptr(df_va(df_sc_.dyn_off), err) &&
                           kp.push_ptr(0ull, err) &&
                           kp.push_ptr(df_va(df_sc_.conv_f32_off), err) &&
                           kp.push_ptr(df_va(df_sc_.act_f16_off), err) &&
                           kp.push_ptr(df_va(df_sc_.act_bf16_off), err) &&
                           kp.push<int32_t>(B_blk, err) && kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(df_cfg_.conv_group_size, err) &&
                           kp.push<int32_t>(0, err) && kp.push<int32_t>(0, err);
                  }) ||
            (use_q8 && !emit_df_q8_quant(burst, df_va(df_sc_.conv_f32_off), B_blk, D, err))) {
          return false;
        }
        attn_in_f32 = df_va(df_sc_.conv_f32_off);
      }

      // 3c. Q, K, V projections for draft block -> QK norm + RoPE(ctx_len..ctx_len+B_blk-1) -> bidir attention -> o_proj
      if (!emit_linear_aql(burst, dl.q_proj,
                           attn_in_f32, df_va(df_sc_.act_f16_off), df_va(df_sc_.act_bf16_off),
                           q8_qs, q8_qd, df_va(df_sc_.q_off), B_blk, 0, err) ||
          !emit_linear_aql(burst, dl.k_proj,
                           attn_in_f32, df_va(df_sc_.act_f16_off), df_va(df_sc_.act_bf16_off),
                           q8_qs, q8_qd, df_va(df_sc_.k_off), B_blk, 0, err) ||
          !emit_linear_aql(burst, dl.v_proj,
                           attn_in_f32, df_va(df_sc_.act_f16_off), df_va(df_sc_.act_bf16_off),
                           q8_qs, q8_qd, df_va(df_sc_.v_off), B_blk, 0, err) ||
          !emit(k_.dflash_qk_norm_rope, static_cast<uint32_t>(df_cfg_.n_heads), static_cast<uint32_t>(B_blk),
                1, 64, 1, 1,
                [&](GpuArgPacker& kp) {
                  return kp.push_ptr(df_va(df_sc_.q_off), err) &&
                         kp.push_ptr(0ull, err) && kp.push_ptr(dl.q_norm, err) &&
                         kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                         kp.push<int32_t>(ctx_len, err) && kp.push<int32_t>(B_blk, err) &&
                         kp.push<int32_t>(df_cfg_.n_heads, err) && kp.push<int32_t>(df_cfg_.head_dim, err) &&
                         kp.push<int32_t>(0, err) && kp.push<int32_t>(1, err) &&
                         kp.push<float>(df_cfg_.rope_theta, err) && kp.push<float>(df_cfg_.rms_norm_eps, err);
                }) ||
          !emit(k_.dflash_qk_norm_rope, static_cast<uint32_t>(df_cfg_.n_kv_heads), static_cast<uint32_t>(B_blk),
                1, 64, 1, 1,
                [&](GpuArgPacker& kp) {
                  return kp.push_ptr(df_va(df_sc_.k_off), err) &&
                         kp.push_ptr(df_va(df_sc_.v_off), err) && kp.push_ptr(dl.k_norm, err) &&
                         kp.push_ptr(df_va(df_sc_.blk_k_f16_off), err) &&
                         kp.push_ptr(df_va(df_sc_.blk_v_f16_off), err) &&
                         kp.push<int32_t>(ctx_len, err) && kp.push<int32_t>(B_blk, err) &&
                         kp.push<int32_t>(df_cfg_.n_kv_heads, err) && kp.push<int32_t>(df_cfg_.head_dim, err) &&
                         kp.push<int32_t>(0, err) && kp.push<int32_t>(0, err) &&
                         kp.push<float>(df_cfg_.rope_theta, err) && kp.push<float>(df_cfg_.rms_norm_eps, err);
                }) ||
          !emit(k_.dflash_bidir_attn, static_cast<uint32_t>(df_cfg_.n_heads), static_cast<uint32_t>(B_blk),
                1, 128, 1, 1,
                [&](GpuArgPacker& kp) {
                  return kp.push_ptr(df_va(df_sc_.q_off), err) &&
                         kp.push_ptr(ctx_k, err) && kp.push_ptr(ctx_v, err) &&
                         kp.push_ptr(df_va(df_sc_.blk_k_f16_off), err) &&
                         kp.push_ptr(df_va(df_sc_.blk_v_f16_off), err) &&
                         kp.push_ptr(df_va(df_sc_.attn_out_off), err) &&
                         kp.push_ptr(df_va(df_sc_.act_f16_off), err) &&
                         kp.push<int32_t>(ctx_len, err) && kp.push<int32_t>(B_blk, err) &&
                         kp.push<int32_t>(df_cfg_.n_heads, err) && kp.push<int32_t>(df_cfg_.n_kv_heads, err) &&
                         kp.push<int32_t>(df_cfg_.head_dim, err) &&
                         kp.push<int32_t>(df_cfg_.sliding_window, err) &&
                         kp.push<int32_t>(df_swa_ring_cap_, err);
                })) {
        return false;
      }

      // 3d. o_proj + attention_conv.finish + residual add into df_h!
      const int32_t o_add_res = (dl.attn_conv_base && dl.attn_conv_proj.va) ? 0 : 1;
      const uint64_t o_dst = o_add_res ? df_va(df_sc_.h_off) : df_va(df_sc_.delta_off);
      if ((use_q8 && !emit_df_q8_quant(burst, df_va(df_sc_.attn_out_off), B_blk, qdim_df, err)) ||
          !emit_linear_aql(burst, dl.o_proj,
                           df_va(df_sc_.attn_out_off), df_va(df_sc_.act_f16_off), df_va(df_sc_.act_bf16_off),
                           q8_qs, q8_qd, o_dst, B_blk, o_add_res, err)) {
        return false;
      }
      if (!o_add_res) {
        if (!emit(k_.dflash_conv, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(B_blk), 1,
                  256, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(df_va(df_sc_.delta_off), err) &&
                           kp.push_ptr(dl.attn_conv_base, err) &&
                           kp.push_ptr(df_va(df_sc_.dyn_off), err) &&
                           kp.push_ptr(df_va(df_sc_.h_off), err) &&
                           kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                           kp.push<int32_t>(B_blk, err) && kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(df_cfg_.conv_group_size, err) &&
                           kp.push<int32_t>(1, err) && kp.push<int32_t>(1, err);
                  })) {
          return false;
        }
      }

      // 3e. post_attention_layernorm -> optional mlp_conv.prepare -> SwiGLU -> mlp_down -> mlp_conv.finish + res
      if (!emit(k_.rmsnorm, static_cast<uint32_t>(B_blk), 1, 1, 256, 1, 1,
                [&](GpuArgPacker& kp) {
                  return kp.push_ptr(df_va(df_sc_.h_off), err) &&
                         kp.push_ptr(dl.post_attn_ln, err) &&
                         kp.push_ptr(df_va(df_sc_.norm_f32_off), err) &&
                         kp.push_ptr(df_va(df_sc_.act_f16_off), err) &&
                         kp.push_ptr(df_va(df_sc_.act_bf16_off), err) &&
                         kp.push_ptr(q8_qs, err) && kp.push_ptr(q8_qd, err) &&
                         kp.push<int32_t>(B_blk, err) && kp.push<int32_t>(D, err) &&
                         kp.push<float>(df_cfg_.rms_norm_eps, err);
                })) {
        return false;
      }
      uint64_t mlp_in_f32 = df_va(df_sc_.norm_f32_off);
      if (dl.mlp_conv_base && dl.mlp_conv_proj.va) {
        if (!emit_linear_aql(burst, dl.mlp_conv_proj,
                             df_va(df_sc_.norm_f32_off), df_va(df_sc_.act_f16_off), df_va(df_sc_.act_bf16_off),
                             q8_qs, q8_qd, df_va(df_sc_.dyn_off), B_blk, 0, err) ||
            !emit(k_.dflash_conv, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(B_blk), 1,
                  256, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(df_va(df_sc_.norm_f32_off), err) &&
                           kp.push_ptr(dl.mlp_conv_base, err) &&
                           kp.push_ptr(df_va(df_sc_.dyn_off), err) &&
                           kp.push_ptr(0ull, err) &&
                           kp.push_ptr(df_va(df_sc_.conv_f32_off), err) &&
                           kp.push_ptr(df_va(df_sc_.act_f16_off), err) &&
                           kp.push_ptr(df_va(df_sc_.act_bf16_off), err) &&
                           kp.push<int32_t>(B_blk, err) && kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(df_cfg_.conv_group_size, err) &&
                           kp.push<int32_t>(0, err) && kp.push<int32_t>(0, err);
                  }) ||
            (use_q8 && !emit_df_q8_quant(burst, df_va(df_sc_.conv_f32_off), B_blk, D, err))) {
          return false;
        }
        mlp_in_f32 = df_va(df_sc_.conv_f32_off);
      }
      const int32_t d_add_res = (dl.mlp_conv_base && dl.mlp_conv_proj.va) ? 0 : 1;
      const uint64_t d_dst = d_add_res ? df_va(df_sc_.h_off) : df_va(df_sc_.delta_off);
      const bool sw_q8_ok = use_q8 && ((H & 31) == 0);
      const uint64_t sw_bf16 = (dl.mlp_down.kind == DevMatKind::Mxfp4Soa) ? 0ull : df_va(df_sc_.act_bf16_off);
      if (!emit_linear_aql(burst, dl.mlp_gu,
                           mlp_in_f32, df_va(df_sc_.act_f16_off), df_va(df_sc_.act_bf16_off),
                           q8_qs, q8_qd, df_va(df_sc_.mlp_gu_off), B_blk, 0, err) ||
          !(sw_q8_ok
                ? emit(k_.swiglu_q8, static_cast<uint32_t>((H / 32 + 7) / 8), static_cast<uint32_t>(B_blk), 1,
                       256, 1, 1,
                       [&](GpuArgPacker& kp) {
                         return kp.push_ptr(df_va(df_sc_.mlp_gu_off), err) &&
                                kp.push_ptr(0ull, err) &&
                                kp.push_ptr(0ull, err) &&
                                kp.push_ptr(sw_bf16, err) &&
                                kp.push_ptr(q8_qs, err) &&
                                kp.push_ptr(q8_qd, err) &&
                                kp.push<int32_t>(B_blk, err) && kp.push<int32_t>(H, err);
                       })
                : emit(k_.swiglu, static_cast<uint32_t>((H + 255) / 256), static_cast<uint32_t>(B_blk), 1,
                       256, 1, 1,
                       [&](GpuArgPacker& kp) {
                         return kp.push_ptr(df_va(df_sc_.mlp_gu_off), err) &&
                                kp.push_ptr(df_va(df_sc_.mlp_h_off), err) &&
                                kp.push_ptr(df_va(df_sc_.act_f16_off), err) &&
                                kp.push_ptr(df_va(df_sc_.act_bf16_off), err) &&
                                kp.push<int32_t>(B_blk, err) && kp.push<int32_t>(H, err);
                       })) ||
          !emit_linear_aql(burst, dl.mlp_down,
                           df_va(df_sc_.mlp_h_off), df_va(df_sc_.act_f16_off), df_va(df_sc_.act_bf16_off),
                           sw_q8_ok ? q8_qs : 0ull, sw_q8_ok ? q8_qd : 0ull, d_dst, B_blk, d_add_res, err)) {
        return false;
      }
      if (!d_add_res) {
        if (!emit(k_.dflash_conv, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(B_blk), 1,
                  256, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(df_va(df_sc_.delta_off), err) &&
                           kp.push_ptr(dl.mlp_conv_base, err) &&
                           kp.push_ptr(df_va(df_sc_.dyn_off), err) &&
                           kp.push_ptr(df_va(df_sc_.h_off), err) &&
                           kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                           kp.push<int32_t>(B_blk, err) && kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(df_cfg_.conv_group_size, err) &&
                           kp.push<int32_t>(1, err) && kp.push<int32_t>(1, err);
                  })) {
          return false;
        }
      }
    }

    // 4. Final assistant norm + shared target lm_head (raw un-softcapped logits for CandidateSelector)
    //    + GPU top-K + GPU hidden_projection (all in ONE AQL burst, < 0.2 ms selector overhead!).
    const uint64_t out_qs = (dev_lm_head_.kind == DevMatKind::Q8Soa) ? df_va(df_sc_.x_qs_off) : 0ull;
    const uint64_t out_qd = (dev_lm_head_.kind == DevMatKind::Q8Soa) ? df_va(df_sc_.x_qd_off) : 0ull;
    const uint64_t h_fin_f32 = df_va(df_sc_.norm_f32_off) + static_cast<size_t>(D) * sizeof(float);
    const uint64_t h_fin_f16 = df_va(df_sc_.act_f16_off) + static_cast<size_t>(D) * sizeof(uint16_t);
    const uint64_t h_fin_bf16 = df_va(df_sc_.act_bf16_off) + static_cast<size_t>(D) * sizeof(uint16_t);
    if (!emit(k_.rmsnorm, static_cast<uint32_t>(B_blk), 1, 1, 256, 1, 1,
              [&](GpuArgPacker& kp) {
                return kp.push_ptr(df_va(df_sc_.h_off), err) &&
                       kp.push_ptr(df_final_norm_, err) &&
                       kp.push_ptr(df_va(df_sc_.norm_f32_off), err) &&
                       kp.push_ptr(df_va(df_sc_.act_f16_off), err) &&
                       kp.push_ptr(df_va(df_sc_.act_bf16_off), err) &&
                       kp.push_ptr(out_qs, err) && kp.push_ptr(out_qd, err) &&
                       kp.push<int32_t>(B_blk, err) && kp.push<int32_t>(D, err) &&
                       kp.push<float>(df_cfg_.rms_norm_eps, err);
              }) ||
        !emit_linear_aql(burst, dev_lm_head_,
                         h_fin_f32, h_fin_f16, h_fin_bf16,
                         out_qs ? (out_qs + static_cast<size_t>(D)) : 0ull,
                         out_qd ? (out_qd + static_cast<size_t>(D / 32) * sizeof(float)) : 0ull,
                         logits_buf_.va, n_draft, 0, err)) {
      return false;
    }
    if (df_has_selector_) {
      const int32_t Ktop = std::max(1, df_cfg_.selector_top_k);
      if (!emit(k_.topk_f32, static_cast<uint32_t>(n_draft), 1, 1, 256, 1, 1,
                [&](GpuArgPacker& kp) {
                  return kp.push_ptr(logits_buf_.va, err) &&
                         kp.push_ptr(df_va(df_sc_.topk_vals_off), err) &&
                         kp.push_ptr(df_va(df_sc_.topk_ids_off), err) &&
                         kp.push<int32_t>(n_draft, err) && kp.push<int32_t>(V, err) &&
                         kp.push<int32_t>(Ktop, err);
                }) ||
          !emit_linear_aql(burst, df_sel_hproj_dev_,
                           h_fin_f32, h_fin_f16, h_fin_bf16,
                           0ull, 0ull, df_va(df_sc_.hproj_out_off), n_draft, 0, err)) {
        return false;
      }
    } else {
      if (!emit(k_.argmax_f32, static_cast<uint32_t>(n_draft), 1, 1, 256, 1, 1,
                [&](GpuArgPacker& kp) {
                  return kp.push_ptr(logits_buf_.va, err) &&
                         kp.push_ptr(scratch_buf_.va + sc_.argmax_off, err) &&
                         kp.push<int32_t>(n_draft, err) && kp.push<int32_t>(V, err);
                })) {
        return false;
      }
    }
    if (!burst.flush(err)) return false;

    // 5. Ultra-fast CandidateSelector transition scoring on host (61K ops = 0.03 ms!)
    std::vector<int32_t> verify_block(static_cast<size_t>(B_blk));
    verify_block[0] = anchor_tok;
    if (!df_has_selector_) {
      if (!gpu_d2h(verify_block.data() + 1, scratch_buf_, sc_.argmax_off,
                   static_cast<size_t>(n_draft) * sizeof(int32_t), err)) {
        return false;
      }
    } else {
      const int32_t R = df_cfg_.selector_rank;
      const int32_t Ktop = std::max(1, df_cfg_.selector_top_k);
      std::vector<float> top_vals_vec(static_cast<size_t>(n_draft) * static_cast<size_t>(Ktop));
      std::vector<int32_t> top_ids_vec(static_cast<size_t>(n_draft) * static_cast<size_t>(Ktop));
      std::vector<float> hproj_vec(static_cast<size_t>(n_draft) * static_cast<size_t>(R));
      if (!gpu_d2h(top_vals_vec.data(), df_scratch_buf_, df_sc_.topk_vals_off,
                   top_vals_vec.size() * sizeof(float), err) ||
          !gpu_d2h(top_ids_vec.data(), df_scratch_buf_, df_sc_.topk_ids_off,
                   top_ids_vec.size() * sizeof(int32_t), err) ||
          !gpu_d2h(hproj_vec.data(), df_scratch_buf_, df_sc_.hproj_out_off,
                   hproj_vec.size() * sizeof(float), err)) {
        return false;
      }
      const float* top_vals = top_vals_vec.data();
      const int32_t* top_ids = top_ids_vec.data();
      const float* hproj_all = hproj_vec.data();
      std::vector<float> gated(static_cast<size_t>(R));

      int32_t prev_tok = anchor_tok;
      for (int32_t t = 0; t < n_draft; ++t) {
        const float* hp = hproj_all + static_cast<size_t>(t) * static_cast<size_t>(R);
        const uint16_t* pred_row = df_sel_pred_bf16_.data() + static_cast<size_t>(prev_tok) * static_cast<size_t>(R);
        for (int32_t r = 0; r < R; ++r) {
          gated[static_cast<size_t>(r)] = hp[r] * bf16_to_f32_host(pred_row[static_cast<size_t>(r)]);
        }
        const float* tv = top_vals + static_cast<size_t>(t) * static_cast<size_t>(Ktop);
        const int32_t* ti = top_ids + static_cast<size_t>(t) * static_cast<size_t>(Ktop);
        int32_t best_tok = ti[0];
        float best_sc = -1e30f;
        for (int32_t k = 0; k < Ktop; ++k) {
          const int32_t cand = ti[k];
          if (cand < 0 || cand >= V) continue;
          const uint16_t* succ_row = df_sel_succ_bf16_.data() + static_cast<size_t>(cand) * static_cast<size_t>(R);
          float trans = 0.0f;
          for (int32_t r = 0; r < R; ++r) trans += gated[static_cast<size_t>(r)] * bf16_to_f32_host(succ_row[static_cast<size_t>(r)]);
          const float sc = tv[k] + trans;
          if (sc > best_sc) { best_sc = sc; best_tok = cand; }
        }
        verify_block[static_cast<size_t>(t + 1)] = best_tok;
        prev_tok = best_tok;
      }
    }
    const auto td1 = std::chrono::steady_clock::now();
    out.draft_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    out.n_drafted = n_draft;

    // 6. Verify all B_blk tokens in ONE parallel 30B Target forward pass!
    const int32_t pos_start = s.pos;
    std::vector<int32_t> target_argmax;
    if (!run_forward_aql(verify_block, slot_id, {}, B_blk, target_argmax, nullptr, err)) return false;

    int32_t accepted = 0;
    while (accepted < n_draft && target_argmax[static_cast<size_t>(accepted)] == verify_block[static_cast<size_t>(accepted + 1)]) {
      ++accepted;
    }
    const int32_t bonus_tok = target_argmax[static_cast<size_t>(accepted)];
    const int32_t n_commit = accepted + 1;

    // Publish only after the assistant has caught up with the accepted target rows.
    if (!commit_dflash2_taps_aql(slot_id, n_commit, err)) {
      reset_slot(slot_id);
      return false;
    }
    s.pos = pos_start + n_commit;
    for (int32_t i = 0; i < n_commit; ++i) {
      s.cached_tokens.push_back(verify_block[static_cast<size_t>(i)]);
    }
    touch_slot_state(s);

    const auto td2 = std::chrono::steady_clock::now();
    out.verify_ms = std::chrono::duration<double, std::milli>(td2 - td1).count();
    out.n_accepted = accepted;
    out.committed_tokens.reserve(static_cast<size_t>(n_commit));
    for (int32_t i = 1; i <= accepted; ++i) out.committed_tokens.push_back(verify_block[static_cast<size_t>(i)]);
    out.committed_tokens.push_back(bonus_tok);
    out.next_anchor = bonus_tok;
    return true;
  }

  // Batched GPU-resident DFlash-2 tree speculation (C=1..8 streams sharing ONE M<=64 verify pass).
  // Zero CPU round-trip between draft -> tree build -> verify -> Coupled Gumbel-Max -> KV/tap compact.
  bool run_dflash2_tree_batch_aql(
      std::span<const DFlash2TreeBatchReq> reqs,
      const muse_tree::MuseTreeVerifySampling& sampling,
      std::vector<DFlash2TreeStepResult>& outs,
      std::string& err) {
    const int32_t C = static_cast<int32_t>(reqs.size());
    if (C <= 0 || C > 8) {
      err = "MuseGlimmerEngine: dflash2_tree_decode_batch requires 1 <= C <= 8";
      return false;
    }
    if (!has_dflash2_gpu_tree()) {
      err = "MuseGlimmerEngine: DFlash-2 GPU tree kernels unavailable";
      return false;
    }
    if (!sampling.greedy && sampling.temperature > 1e-6f && sampling.top_k > 256) {
      err = "MuseGlimmerEngine: top_k > 256 unsupported by GPU coupled verifier";
      return false;
    }

    int32_t max_nodes_req = 64;
    for (int32_t b = 0; b < C; ++b) {
      const auto& r = reqs[static_cast<size_t>(b)];
      if (!dflash2_may_draft(r.slot_id, err)) return false;
      max_nodes_req = std::min(max_nodes_req, std::clamp<int32_t>(r.max_nodes, 1, 64));
    }

    const int32_t B_blk = std::max(2, df_cfg_.block_size);
    const int32_t n_draft = B_blk - 1;
    const int32_t D = df_cfg_.dim;
    const int32_t H = df_cfg_.intermediate_size;
    const int32_t V = arch_.vocab_size;
    const int32_t Ktop = std::clamp<int32_t>(df_cfg_.selector_top_k, 1, muse_tree::kMuseMaxSelectorTopK);
    const int32_t sel_rank = df_has_selector_ ? std::clamp<int32_t>(df_cfg_.selector_rank, 0, 256) : 0;

    int32_t V_b = 0;
    int32_t total_M = 0;
    if (C == 1) {
      V_b = max_nodes_req;
      total_M = V_b;
    } else {
      const auto layout = muse_tree::plan_batched_tree_layout(C, max_nodes_req, 64);
      if (layout.per_stream_nodes < 1 || layout.total_rows > 64) {
        err = "MuseGlimmerEngine: invalid batched tree layout";
        return false;
      }
      V_b = layout.per_stream_nodes;
      total_M = layout.total_rows;
    }

    std::vector<int32_t> batch_slots(static_cast<size_t>(total_M), 0);
    std::vector<int32_t> base_pos_b(static_cast<size_t>(C), 0);
    std::vector<int32_t> compact_sids(static_cast<size_t>(C), 0);
    int32_t max_seq_len = 0;
    for (size_t b = 0; b < reqs.size(); ++b) compact_sids[b] = reqs[b].slot_id;
    for (int32_t b = 0; b < C; ++b) {
      const int32_t sid = compact_sids[static_cast<size_t>(b)];
      auto& s = slots_[static_cast<size_t>(sid)];
      if (s.pos + V_b > opts_.max_ctx) {
        err = "MuseGlimmerEngine: slot exceeds max_ctx for DFlash-2 tree verify";
        return false;
      }
      if (!ensure_slot_backed(sid, s.pos + V_b, err, {.peers = compact_sids})) return false;
      base_pos_b[static_cast<size_t>(b)] = s.pos;
      max_seq_len = std::max(max_seq_len, s.pos + n_draft + 1);
      for (int32_t r = 0; r < V_b; ++r) {
        batch_slots[static_cast<size_t>(b * V_b + r)] = sid;
      }
    }

    // Upload DFlash-2 draft tokens + context pointers + verify compact tables BEFORE Stage 1
    // so Stage 1 (draft + GPU tree build) and Stage 2 (M<=64 verify + coupled Gumbel + compact)
    // execute back-to-back with ZERO mid-flight host wait!
    const int32_t M_df = C * B_blk;
    std::vector<int32_t> draft_toks(static_cast<size_t>(M_df), df_cfg_.mask_token_id);
    std::vector<uint64_t> df_kptrs(static_cast<size_t>(C), 0ull);
    std::vector<uint64_t> df_vptrs(static_cast<size_t>(C), 0ull);
    std::vector<int32_t> df_ctxlens(static_cast<size_t>(C), 0);
    std::vector<int32_t> df_posbases(static_cast<size_t>(C), 0);
    for (int32_t b = 0; b < C; ++b) {
      const auto& s = slots_[static_cast<size_t>(reqs[static_cast<size_t>(b)].slot_id)];
      draft_toks[static_cast<size_t>(b * B_blk)] = reqs[static_cast<size_t>(b)].anchor_tok;
      df_kptrs[static_cast<size_t>(b)] = s.df_ctx_k_buf.va;
      df_vptrs[static_cast<size_t>(b)] = s.df_ctx_v_buf.va;
      df_ctxlens[static_cast<size_t>(b)] = s.df_ctx_pos;
      df_posbases[static_cast<size_t>(b)] = s.df_ctx_pos;
    }

    if (!gpu_h2d(df_scratch_buf_, df_sc_.tok_off, draft_toks.data(), draft_toks.size() * sizeof(int32_t), err) ||
        !gpu_h2d(graph_meta_buf_, df_batch_kptrs_off_, df_kptrs.data(), df_kptrs.size() * sizeof(uint64_t), err) ||
        !gpu_h2d(graph_meta_buf_, df_batch_vptrs_off_, df_vptrs.data(), df_vptrs.size() * sizeof(uint64_t), err) ||
        !gpu_h2d(graph_meta_buf_, df_batch_ctxlens_off_, df_ctxlens.data(), df_ctxlens.size() * sizeof(int32_t), err) ||
        !gpu_h2d(graph_meta_buf_, df_batch_posbases_off_, df_posbases.data(), df_posbases.size() * sizeof(int32_t), err) ||
        !upload_compact_batch_tables(compact_sids, err)) {
      return false;
    }
    {
      std::vector<uint64_t> lkp_all(static_cast<size_t>(df_cfg_.n_layers) * 8u, 0ull);
      std::vector<uint64_t> lvp_all(static_cast<size_t>(df_cfg_.n_layers) * 8u, 0ull);
      for (int32_t l = 0; l < df_cfg_.n_layers; ++l) {
        for (int32_t b = 0; b < C; ++b) {
          lkp_all[static_cast<size_t>(l) * 8u + b] = df_kptrs[static_cast<size_t>(b)] +
                                                     static_cast<size_t>(l) * df_kv_layer_bytes_;
          lvp_all[static_cast<size_t>(l) * 8u + b] = df_vptrs[static_cast<size_t>(b)] +
                                                     static_cast<size_t>(l) * df_kv_layer_bytes_;
        }
      }
      if (!gpu_h2d(df_layer_kptrs_buf_, 0, lkp_all.data(), lkp_all.size() * sizeof(uint64_t), err) ||
          !gpu_h2d(df_layer_vptrs_buf_, 0, lvp_all.data(), lvp_all.size() * sizeof(uint64_t), err)) {
        return false;
      }
    }

    // Prepare all C verify plan structs + tree builder args on host and upload before Stage 1.
    const bool use_coupled = (!sampling.greedy && sampling.temperature > 1e-6f && sampling.coupled_gumbel);
    auto df_va = [&](size_t o) -> uint64_t { return df_scratch_buf_.va + o; };
    auto gm_va = [&](size_t o) -> uint64_t { return graph_meta_buf_.va + o; };

    const bool use_pack_lm = (k_.dflash2_pack_lm_rows != nullptr && V_b >= 2);
    const int32_t eff_draft = use_pack_lm ? std::max<int32_t>(1, std::min(n_draft, V_b - 1)) : n_draft;

    std::vector<muse_tree::MuseDFlash2TreeBuildArgs> build_args(static_cast<size_t>(C));
    for (int32_t b = 0; b < C; ++b) {
      const auto& r = reqs[static_cast<size_t>(b)];
      muse_tree::MuseTreeVerifySampling sv = sampling;
      sv.gumbel_seed = (r.gumbel_seed != 0ull) ? r.gumbel_seed : sampling.gumbel_seed;
      sv.max_accept = std::clamp<int32_t>(r.max_accept, 1, V_b);
      const uint64_t dev_kp = gm_va(offsetof(GraphMetaHost, batch_keep) + static_cast<size_t>(b) * sizeof(int32_t));
      const uint64_t dev_path = gm_va(offsetof(GraphMetaHost, batch_path) +
                                      static_cast<size_t>(b) * static_cast<size_t>(kMaxTreeGraphTokens) * sizeof(int32_t));
      const uint64_t dev_sum = gm_va(verify_summary64_off_ +
                                     static_cast<size_t>(b) * sizeof(muse_tree::MuseTreeVerifySummary));
      if (!prepare_tree_coupled_verify_args(
              b, b * V_b,
              sl_scratch_buf_.va + sl_out_ids_off_,
              sl_scratch_buf_.va + sl_out_logits_off_,
              sl_scratch_buf_.va + sl_out_cnt_off_,
              sl_id_stride_, nullptr, sv, dev_kp, dev_path, dev_sum, err)) {
        return false;
      }

      auto& ba = build_args[static_cast<size_t>(b)];
      ba.topk_vals = df_va(df_sc_.topk_vals_off);
      ba.topk_ids = df_va(df_sc_.topk_ids_off);
      ba.hproj = df_has_selector_ ? df_va(df_sc_.hproj_out_off) : 0ull;
      ba.pred_cb_bf16 = df_has_selector_ ? df_sel_pred_dev_.va : 0ull;
      ba.succ_cb_bf16 = df_has_selector_ ? df_sel_succ_dev_.va : 0ull;
      ba.out_tok_ids = scratch_buf_.va + sc_.tok_off;
      ba.out_rope_pos = gm_va(offsetof(GraphMetaHost, rope_pos));
      ba.out_kv_write_pos = gm_va(offsetof(GraphMetaHost, kv_write_pos));
      ba.out_ancestry = gm_va(offsetof(GraphMetaHost, ancestry_mask64));
      ba.out_row_base_pos = gm_va(offsetof(GraphMetaHost, row_base_pos));
      ba.out_row_tail_off = gm_va(offsetof(GraphMetaHost, row_tail_off));
      ba.out_row_tail_len = gm_va(offsetof(GraphMetaHost, row_tail_len));
      ba.out_gm_base_pos = (C == 1) ? gm_va(offsetof(GraphMetaHost, base_pos)) : 0ull;
      ba.out_gm_seq_len = (C == 1) ? gm_va(offsetof(GraphMetaHost, seq_len)) : 0ull;
      ba.out_verify_plan = gm_va(verify_plan64_args_off_ +
                                 static_cast<size_t>(b) * sizeof(muse_tree::MuseTreeVerifyPlanDev));
      ba.out_force_ids = 0ull;
      ba.out_n_force = 0ull;
      ba.out_gm_n_splits = 0ull;
      ba.gumbel_seed = sv.gumbel_seed;
      ba.anchor_tok = r.anchor_tok;
      ba.base_pos = base_pos_b[static_cast<size_t>(b)];
      ba.n_draft = eff_draft;
      ba.draft_row_offset = use_pack_lm ? (b * eff_draft) : (b * B_blk + 1);
      ba.k_top = Ktop;
      ba.sel_rank = sel_rank;
      ba.vocab_size = V;
      ba.max_nodes = std::clamp<int32_t>(r.max_nodes, 1, V_b);
      ba.slot_rows = V_b;
      ba.row_offset = b * V_b;
      ba.greedy = (sampling.greedy || sampling.temperature <= 1e-6f) ? 1 : 0;
      ba.coupled_gumbel = use_coupled ? 1 : 0;
      ba.temperature = sampling.temperature;
      ba.edge_sigma = muse_tree::kMuseDefaultGumbelEdgeSigma;
      ba.max_depth = eff_draft;
      // bit 0: write single-slot scalars; bit 1: reserve deep spine before global best-first expansion.
      ba.write_scalars = ((C == 1 && b == 0) ? 1 : 0) | 2;
      ba.top_p = use_coupled ? sampling.top_p : 1.0f;
      ba.min_p = use_coupled ? ((sampling.min_p > 0.0f) ? sampling.min_p : 0.01f) : 0.0f;
    }
    // Compute runtime_n_splits identically to run_forward_aql and upload BEFORE Stage 1.
    const int32_t min_toks_per_split = (total_M <= 4) ? 64 : ((total_M > 32) ? 256 : 128);
    int32_t st1_n_splits = 1;
    if (max_seq_len >= 2 * min_toks_per_split) {
      const int32_t cap_splits = std::min<int32_t>(4, kFlashSplitSlots / total_M);
      const int32_t by_len = (max_seq_len + min_toks_per_split - 1) / min_toks_per_split;
      st1_n_splits = std::max(1, std::min(cap_splits, by_len));
      if (st1_n_splits < 2) st1_n_splits = 1;
    }
    for (auto& ba : build_args) ba.verify_n_splits = st1_n_splits;
    if (!gpu_h2d(graph_meta_buf_, offsetof(GraphMetaHost, n_splits), &st1_n_splits, sizeof(int32_t), err) ||
        !gpu_h2d(graph_meta_buf_, df_tree_build_args_off_, build_args.data(),
                 build_args.size() * sizeof(muse_tree::MuseDFlash2TreeBuildArgs), err)) {
      return false;
    }

    const auto td0 = std::chrono::steady_clock::now();
    // Isolated Stage1 kernarg lane prevents Stage 2 from overwriting live Stage 1 kernargs.
    GpuBurst burst(this, 512u, /*is_tail=*/false, /*is_stage1=*/true);
    auto emit = [&](const GpuKernelInfo* ki,
                    uint32_t gx, uint32_t gy, uint32_t gz,
                    uint16_t bx, uint16_t by, uint16_t bz,
                    auto&& pack_fn) -> bool {
      return burst.emit(ki, gx, gy, gz, bx, by, bz, pack_fn, err);
    };

    // 1. Raw unnormed embed for all C * B_blk tokens.
    const int32_t emb_fmt = (dev_embed_.kind == DevMatKind::Q8Soa) ? 0 : 1;
    if (!emit(k_.embed_norm, static_cast<uint32_t>(M_df), 1, 1, 256, 1, 1,
              [&](GpuArgPacker& kp) {
                return kp.push_ptr(dev_embed_.va, err) &&
                       kp.push_ptr(dev_embed_.sc_va, err) &&
                       kp.push<int32_t>(dev_embed_.sc_stride, err) &&
                       kp.push_ptr(df_va(df_sc_.tok_off), err) &&
                       kp.push_ptr(df_va(df_sc_.delta_off), err) &&
                       kp.push_ptr(df_va(df_sc_.h_off), err) &&
                       kp.push<int32_t>(M_df, err) && kp.push<int32_t>(D, err) &&
                       kp.push<int32_t>(emb_fmt, err) && kp.push<float>(arch_.rms_norm_eps, err);
              })) {
      return false;
    }

    const bool use_conv_batch = (C > 1 && k_.dflash_conv_batch != nullptr);
    const bool use_rope_batch = (C > 1 && k_.dflash_qk_norm_rope_batch != nullptr);
    const bool use_tiled_attn = (k_.dflash_bidir_attn_tiled != nullptr);
    if (C > 1 && (!use_conv_batch || !use_rope_batch || !use_tiled_attn)) {
      err = "MuseGlimmerEngine: batched DFlash-2 requires conv_batch/qk_norm_rope_batch/bidir_attn_tiled kernels";
      return false;
    }
    const uint64_t df_kp_va = gm_va(df_batch_kptrs_off_);
    const uint64_t df_vp_va = gm_va(df_batch_vptrs_off_);
    const uint64_t df_cl_va = gm_va(df_batch_ctxlens_off_);
    const uint64_t df_pb_va = gm_va(df_batch_posbases_off_);

    auto emit_conv = [&](uint64_t x_va, uint64_t bk_va, uint64_t res_va,
                         uint64_t out_f32, uint64_t out_f16, uint64_t out_bf16,
                         int32_t side, int32_t add_res) -> bool {
      if (use_conv_batch) {
        return emit(k_.dflash_conv_batch, static_cast<uint32_t>((D + 255) / 256),
                    static_cast<uint32_t>(M_df), 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(x_va, err) && kp.push_ptr(bk_va, err) &&
                             kp.push_ptr(df_va(df_sc_.dyn_off), err) &&
                             kp.push_ptr(res_va, err) && kp.push_ptr(out_f32, err) &&
                             kp.push_ptr(out_f16, err) && kp.push_ptr(out_bf16, err) &&
                             kp.push<int32_t>(M_df, err) && kp.push<int32_t>(B_blk, err) &&
                             kp.push<int32_t>(D, err) && kp.push<int32_t>(df_cfg_.conv_group_size, err) &&
                             kp.push<int32_t>(side, err) && kp.push<int32_t>(add_res, err);
                    });
      }
      return emit(k_.dflash_conv, static_cast<uint32_t>((D + 255) / 256),
                  static_cast<uint32_t>(M_df), 1, 256, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(x_va, err) && kp.push_ptr(bk_va, err) &&
                           kp.push_ptr(df_va(df_sc_.dyn_off), err) &&
                           kp.push_ptr(res_va, err) && kp.push_ptr(out_f32, err) &&
                           kp.push_ptr(out_f16, err) && kp.push_ptr(out_bf16, err) &&
                           kp.push<int32_t>(M_df, err) && kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(df_cfg_.conv_group_size, err) &&
                           kp.push<int32_t>(side, err) && kp.push<int32_t>(add_res, err);
                  });
    };

    // 2. Run all 5 DFlash-2 decoder layers batched across M_df = C * 16 tokens (INT8 Q8_1 Tensor Cores on AMD/CUDA).
    (void)df_kp_va; (void)df_vp_va;
    const bool use_q8 = df_use_q8_int8();
    const uint64_t q8_qs = use_q8 ? df_va(df_sc_.x_qs_off) : 0ull;
    const uint64_t q8_qd = use_q8 ? df_va(df_sc_.x_qd_off) : 0ull;
    const int32_t qdim_df = df_cfg_.n_heads * df_cfg_.head_dim;
    for (int32_t l = 0; l < df_cfg_.n_layers; ++l) {
      const auto& dl = df_layers_[static_cast<size_t>(l)];
      if (!emit(k_.rmsnorm, static_cast<uint32_t>(M_df), 1, 1, 256, 1, 1,
                [&](GpuArgPacker& kp) {
                  return kp.push_ptr(df_va(df_sc_.h_off), err) &&
                         kp.push_ptr(dl.input_ln, err) &&
                         kp.push_ptr(df_va(df_sc_.norm_f32_off), err) &&
                         kp.push_ptr(df_va(df_sc_.act_f16_off), err) &&
                         kp.push_ptr(df_va(df_sc_.act_bf16_off), err) &&
                         kp.push_ptr(q8_qs, err) && kp.push_ptr(q8_qd, err) &&
                         kp.push<int32_t>(M_df, err) && kp.push<int32_t>(D, err) &&
                         kp.push<float>(df_cfg_.rms_norm_eps, err);
                })) {
        return false;
      }
      uint64_t attn_in_f32 = df_va(df_sc_.norm_f32_off);
      if (dl.attn_conv_base && dl.attn_conv_proj.va) {
        if (!emit_linear_aql(burst, dl.attn_conv_proj,
                             df_va(df_sc_.norm_f32_off), df_va(df_sc_.act_f16_off), df_va(df_sc_.act_bf16_off),
                             q8_qs, q8_qd, df_va(df_sc_.dyn_off), M_df, 0, err) ||
            !emit_conv(df_va(df_sc_.norm_f32_off), dl.attn_conv_base, 0ull,
                       df_va(df_sc_.conv_f32_off), df_va(df_sc_.act_f16_off), df_va(df_sc_.act_bf16_off), 0, 0) ||
            (use_q8 && !emit_df_q8_quant(burst, df_va(df_sc_.conv_f32_off), M_df, D, err))) {
          return false;
        }
        attn_in_f32 = df_va(df_sc_.conv_f32_off);
      }
      if (!emit_linear_aql(burst, dl.q_proj, attn_in_f32, df_va(df_sc_.act_f16_off), df_va(df_sc_.act_bf16_off),
                           q8_qs, q8_qd, df_va(df_sc_.q_off), M_df, 0, err) ||
          !emit_linear_aql(burst, dl.k_proj, attn_in_f32, df_va(df_sc_.act_f16_off), df_va(df_sc_.act_bf16_off),
                           q8_qs, q8_qd, df_va(df_sc_.k_off), M_df, 0, err) ||
          !emit_linear_aql(burst, dl.v_proj, attn_in_f32, df_va(df_sc_.act_f16_off), df_va(df_sc_.act_bf16_off),
                           q8_qs, q8_qd, df_va(df_sc_.v_off), M_df, 0, err)) {
        return false;
      }
      if (use_rope_batch) {
        if (!emit(k_.dflash_qk_norm_rope_batch, static_cast<uint32_t>(df_cfg_.n_heads), static_cast<uint32_t>(M_df),
                  1, 64, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(df_va(df_sc_.q_off), err) &&
                           kp.push_ptr(0ull, err) && kp.push_ptr(dl.q_norm, err) &&
                           kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                           kp.push_ptr(df_pb_va, err) &&
                           kp.push<int32_t>(B_blk, err) && kp.push<int32_t>(M_df, err) &&
                           kp.push<int32_t>(df_cfg_.n_heads, err) && kp.push<int32_t>(df_cfg_.head_dim, err) &&
                           kp.push<int32_t>(1, err) && kp.push<float>(df_cfg_.rope_theta, err) &&
                           kp.push<float>(df_cfg_.rms_norm_eps, err);
                  }) ||
            !emit(k_.dflash_qk_norm_rope_batch, static_cast<uint32_t>(df_cfg_.n_kv_heads), static_cast<uint32_t>(M_df),
                  1, 64, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(df_va(df_sc_.k_off), err) &&
                           kp.push_ptr(df_va(df_sc_.v_off), err) && kp.push_ptr(dl.k_norm, err) &&
                           kp.push_ptr(df_va(df_sc_.blk_k_f16_off), err) &&
                           kp.push_ptr(df_va(df_sc_.blk_v_f16_off), err) &&
                           kp.push_ptr(df_pb_va, err) &&
                           kp.push<int32_t>(B_blk, err) && kp.push<int32_t>(M_df, err) &&
                           kp.push<int32_t>(df_cfg_.n_kv_heads, err) && kp.push<int32_t>(df_cfg_.head_dim, err) &&
                           kp.push<int32_t>(0, err) && kp.push<float>(df_cfg_.rope_theta, err) &&
                           kp.push<float>(df_cfg_.rms_norm_eps, err);
                  })) {
          return false;
        }
      } else {
        if (!emit(k_.dflash_qk_norm_rope, static_cast<uint32_t>(df_cfg_.n_heads), static_cast<uint32_t>(B_blk),
                  1, 64, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(df_va(df_sc_.q_off), err) &&
                           kp.push_ptr(0ull, err) && kp.push_ptr(dl.q_norm, err) &&
                           kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                           kp.push<int32_t>(df_ctxlens[0], err) && kp.push<int32_t>(B_blk, err) &&
                           kp.push<int32_t>(df_cfg_.n_heads, err) && kp.push<int32_t>(df_cfg_.head_dim, err) &&
                           kp.push<int32_t>(0, err) && kp.push<int32_t>(1, err) &&
                           kp.push<float>(df_cfg_.rope_theta, err) && kp.push<float>(df_cfg_.rms_norm_eps, err);
                  }) ||
            !emit(k_.dflash_qk_norm_rope, static_cast<uint32_t>(df_cfg_.n_kv_heads), static_cast<uint32_t>(B_blk),
                  1, 64, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(df_va(df_sc_.k_off), err) &&
                           kp.push_ptr(df_va(df_sc_.v_off), err) && kp.push_ptr(dl.k_norm, err) &&
                           kp.push_ptr(df_va(df_sc_.blk_k_f16_off), err) &&
                           kp.push_ptr(df_va(df_sc_.blk_v_f16_off), err) &&
                           kp.push<int32_t>(df_ctxlens[0], err) && kp.push<int32_t>(B_blk, err) &&
                           kp.push<int32_t>(df_cfg_.n_kv_heads, err) && kp.push<int32_t>(df_cfg_.head_dim, err) &&
                           kp.push<int32_t>(0, err) && kp.push<int32_t>(0, err) &&
                           kp.push<float>(df_cfg_.rope_theta, err) && kp.push<float>(df_cfg_.rms_norm_eps, err);
                  })) {
          return false;
        }
      }
      if (use_tiled_attn) {
        const uint64_t layer_kp_va = df_layer_kptrs_buf_.va + static_cast<size_t>(l) * 8u * sizeof(uint64_t);
        const uint64_t layer_vp_va = df_layer_vptrs_buf_.va + static_cast<size_t>(l) * 8u * sizeof(uint64_t);
        if (!emit(k_.dflash_bidir_attn_tiled, static_cast<uint32_t>(df_cfg_.n_kv_heads),
                  static_cast<uint32_t>(M_df), 1, 128, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(df_va(df_sc_.q_off), err) &&
                           kp.push_ptr(layer_kp_va, err) && kp.push_ptr(layer_vp_va, err) &&
                           kp.push_ptr(df_cl_va, err) &&
                           kp.push_ptr(df_va(df_sc_.blk_k_f16_off), err) &&
                           kp.push_ptr(df_va(df_sc_.blk_v_f16_off), err) &&
                           kp.push_ptr(df_va(df_sc_.attn_out_off), err) &&
                           kp.push_ptr(df_va(df_sc_.act_f16_off), err) &&
                           kp.push<int32_t>(B_blk, err) && kp.push<int32_t>(df_cfg_.n_heads, err) &&
                           kp.push<int32_t>(df_cfg_.n_kv_heads, err) && kp.push<int32_t>(df_cfg_.head_dim, err) &&
                           kp.push<int32_t>(df_cfg_.sliding_window, err) &&
                           kp.push<int32_t>(df_swa_ring_cap_, err);
                  })) {
          return false;
        }
      }
      const int32_t o_add_res = (dl.attn_conv_base && dl.attn_conv_proj.va) ? 0 : 1;
      const uint64_t o_dst = o_add_res ? df_va(df_sc_.h_off) : df_va(df_sc_.delta_off);
      if ((use_q8 && !emit_df_q8_quant(burst, df_va(df_sc_.attn_out_off), M_df, qdim_df, err)) ||
          !emit_linear_aql(burst, dl.o_proj, df_va(df_sc_.attn_out_off), df_va(df_sc_.act_f16_off),
                           df_va(df_sc_.act_bf16_off), q8_qs, q8_qd, o_dst, M_df, o_add_res, err)) {
        return false;
      }
      if (!o_add_res) {
        if (!emit_conv(df_va(df_sc_.delta_off), dl.attn_conv_base, df_va(df_sc_.h_off), 0ull, 0ull, 0ull, 1, 1)) {
          return false;
        }
      }
      if (!emit(k_.rmsnorm, static_cast<uint32_t>(M_df), 1, 1, 256, 1, 1,
                [&](GpuArgPacker& kp) {
                  return kp.push_ptr(df_va(df_sc_.h_off), err) &&
                         kp.push_ptr(dl.post_attn_ln, err) &&
                         kp.push_ptr(df_va(df_sc_.norm_f32_off), err) &&
                         kp.push_ptr(df_va(df_sc_.act_f16_off), err) &&
                         kp.push_ptr(df_va(df_sc_.act_bf16_off), err) &&
                         kp.push_ptr(q8_qs, err) && kp.push_ptr(q8_qd, err) &&
                         kp.push<int32_t>(M_df, err) && kp.push<int32_t>(D, err) &&
                         kp.push<float>(df_cfg_.rms_norm_eps, err);
                })) {
        return false;
      }
      uint64_t mlp_in_f32 = df_va(df_sc_.norm_f32_off);
      if (dl.mlp_conv_base && dl.mlp_conv_proj.va) {
        if (!emit_linear_aql(burst, dl.mlp_conv_proj, df_va(df_sc_.norm_f32_off), df_va(df_sc_.act_f16_off),
                             df_va(df_sc_.act_bf16_off), q8_qs, q8_qd, df_va(df_sc_.dyn_off), M_df, 0, err) ||
            !emit_conv(df_va(df_sc_.norm_f32_off), dl.mlp_conv_base, 0ull,
                       df_va(df_sc_.conv_f32_off), df_va(df_sc_.act_f16_off), df_va(df_sc_.act_bf16_off), 0, 0) ||
            (use_q8 && !emit_df_q8_quant(burst, df_va(df_sc_.conv_f32_off), M_df, D, err))) {
          return false;
        }
        mlp_in_f32 = df_va(df_sc_.conv_f32_off);
      }
      const int32_t d_add_res = (dl.mlp_conv_base && dl.mlp_conv_proj.va) ? 0 : 1;
      const uint64_t d_dst = d_add_res ? df_va(df_sc_.h_off) : df_va(df_sc_.delta_off);
      const bool sw_q8_ok = use_q8 && ((H & 31) == 0);
      const uint64_t sw_bf16 = (dl.mlp_down.kind == DevMatKind::Mxfp4Soa) ? 0ull : df_va(df_sc_.act_bf16_off);
      if (!emit_linear_aql(burst, dl.mlp_gu, mlp_in_f32, df_va(df_sc_.act_f16_off), df_va(df_sc_.act_bf16_off),
                           q8_qs, q8_qd, df_va(df_sc_.mlp_gu_off), M_df, 0, err) ||
          !(sw_q8_ok
                ? emit(k_.swiglu_q8, static_cast<uint32_t>((H / 32 + 7) / 8), static_cast<uint32_t>(M_df), 1,
                       256, 1, 1,
                       [&](GpuArgPacker& kp) {
                         return kp.push_ptr(df_va(df_sc_.mlp_gu_off), err) &&
                                kp.push_ptr(0ull, err) &&
                                kp.push_ptr(0ull, err) &&
                                kp.push_ptr(sw_bf16, err) &&
                                kp.push_ptr(q8_qs, err) &&
                                kp.push_ptr(q8_qd, err) &&
                                kp.push<int32_t>(M_df, err) && kp.push<int32_t>(H, err);
                       })
                : emit(k_.swiglu, static_cast<uint32_t>((H + 255) / 256), static_cast<uint32_t>(M_df), 1,
                       256, 1, 1,
                       [&](GpuArgPacker& kp) {
                         return kp.push_ptr(df_va(df_sc_.mlp_gu_off), err) &&
                                kp.push_ptr(df_va(df_sc_.mlp_h_off), err) &&
                                kp.push_ptr(df_va(df_sc_.act_f16_off), err) &&
                                kp.push_ptr(df_va(df_sc_.act_bf16_off), err) &&
                                kp.push<int32_t>(M_df, err) && kp.push<int32_t>(H, err);
                       })) ||
          !emit_linear_aql(burst, dl.mlp_down, df_va(df_sc_.mlp_h_off), df_va(df_sc_.act_f16_off),
                           df_va(df_sc_.act_bf16_off), sw_q8_ok ? q8_qs : 0ull, sw_q8_ok ? q8_qd : 0ull,
                           d_dst, M_df, d_add_res, err)) {
        return false;
      }
      if (!d_add_res) {
        if (!emit_conv(df_va(df_sc_.delta_off), dl.mlp_conv_base, df_va(df_sc_.h_off), 0ull, 0ull, 0ull, 1, 1)) {
          return false;
        }
      }
    }

    // 3. Final norm + 2-bit lm_head shortlist (raw un-softcapped!) + sparse top-K + hproj.
    const uint64_t out_qs = df_va(df_sc_.x_qs_off);
    const uint64_t out_qd = df_va(df_sc_.x_qd_off);
    if (!emit(k_.rmsnorm, static_cast<uint32_t>(M_df), 1, 1, 256, 1, 1,
              [&](GpuArgPacker& kp) {
                return kp.push_ptr(df_va(df_sc_.h_off), err) &&
                       kp.push_ptr(df_final_norm_, err) &&
                       kp.push_ptr(df_va(df_sc_.norm_f32_off), err) &&
                       kp.push_ptr(df_va(df_sc_.act_f16_off), err) &&
                       kp.push_ptr(df_va(df_sc_.act_bf16_off), err) &&
                       kp.push_ptr(out_qs, err) && kp.push_ptr(out_qd, err) &&
                       kp.push<int32_t>(M_df, err) && kp.push<int32_t>(D, err) &&
                       kp.push<float>(df_cfg_.rms_norm_eps, err);
              })) {
      return false;
    }

    if (use_pack_lm) {
      // Reuse dead df_sc_.mlp_gu_off (20 MiB > 7.3 MiB needed for 120 rows) to pack only
      // active draft rows [b*B_blk + 1 .. b*B_blk + eff_draft] (saves 56% lm_head/hproj on C=8).
      const int32_t n_pack = C * eff_draft;
      const size_t p_f32_bytes = align_up(static_cast<size_t>(n_pack) * D * sizeof(float), 256u);
      const size_t p_f16_bytes = align_up(static_cast<size_t>(n_pack) * D * sizeof(uint16_t), 256u);
      const size_t p_bf16_bytes = align_up(static_cast<size_t>(n_pack) * D * sizeof(uint16_t), 256u);
      const size_t p_qs_bytes = align_up(static_cast<size_t>(n_pack) * D, 256u);
      const uint64_t p_f32 = df_va(df_sc_.mlp_gu_off);
      const uint64_t p_f16 = p_f32 + p_f32_bytes;
      const uint64_t p_bf16 = p_f16 + p_f16_bytes;
      const uint64_t p_qs = p_bf16 + p_bf16_bytes;
      const uint64_t p_qd = p_qs + p_qs_bytes;
      if (!emit(k_.dflash2_pack_lm_rows, static_cast<uint32_t>((D + 255) / 256),
                static_cast<uint32_t>(n_pack), 1, 256, 1, 1,
                [&](GpuArgPacker& kp) {
                  return kp.push_ptr(df_va(df_sc_.norm_f32_off), err) &&
                         kp.push_ptr(df_va(df_sc_.act_f16_off), err) &&
                         kp.push_ptr(df_va(df_sc_.act_bf16_off), err) &&
                         kp.push_ptr(out_qs, err) && kp.push_ptr(out_qd, err) &&
                         kp.push_ptr(p_f32, err) && kp.push_ptr(p_f16, err) &&
                         kp.push_ptr(p_bf16, err) && kp.push_ptr(p_qs, err) && kp.push_ptr(p_qd, err) &&
                         kp.push<int32_t>(B_blk, err) && kp.push<int32_t>(eff_draft, err) &&
                         kp.push<int32_t>(D, err);
                })) {
        return false;
      }
      const int32_t max_sl_rows = std::max<int32_t>(16, static_cast<int32_t>(sl_max_out_rows_));
      for (int32_t row0 = 0; row0 < n_pack; row0 += max_sl_rows) {
        const int32_t mc = std::min(max_sl_rows, n_pack - row0);
        if (!emit_lm_head_shortlist_aql(
                burst,
                p_f16 + static_cast<size_t>(row0) * D * sizeof(uint16_t),
                p_qs + static_cast<size_t>(row0) * D,
                p_qd + static_cast<size_t>(row0) * (D / 32) * sizeof(float),
                mc, 0ull, 0ull, /*sparse_only=*/true, err, /*apply_softcap=*/false) ||
            !emit(k_.topk_sparse_f32, static_cast<uint32_t>(mc), 1, 1, 256, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(sl_scratch_buf_.va + sl_out_ids_off_, err) &&
                           kp.push_ptr(sl_scratch_buf_.va + sl_out_logits_off_, err) &&
                           kp.push_ptr(sl_scratch_buf_.va + sl_out_cnt_off_, err) &&
                           kp.push<int32_t>(sl_id_stride_, err) &&
                           kp.push_ptr(df_va(df_sc_.topk_vals_off), err) &&
                           kp.push_ptr(df_va(df_sc_.topk_ids_off), err) &&
                           kp.push<int32_t>(mc, err) && kp.push<int32_t>(row0, err) &&
                           kp.push<int32_t>(Ktop, err);
                  })) {
          return false;
        }
      }
      if (df_has_selector_) {
        if (!emit_linear_aql(burst, df_sel_hproj_dev_, p_f32, p_f16, p_bf16,
                             0ull, 0ull, df_va(df_sc_.hproj_out_off), n_pack, 0, err)) {
          return false;
        }
      }
    } else {
      const int32_t max_sl_rows = std::max<int32_t>(16, static_cast<int32_t>(sl_max_out_rows_));
      const int32_t blocks_per_chunk = std::max<int32_t>(1, max_sl_rows / B_blk);
      for (int32_t b0 = 0; b0 < C; b0 += blocks_per_chunk) {
        const int32_t cb = std::min(blocks_per_chunk, C - b0);
        const int32_t row0 = b0 * B_blk;
        const int32_t mc = cb * B_blk;
        if (!emit_lm_head_shortlist_aql(
                burst,
                df_va(df_sc_.act_f16_off) + static_cast<size_t>(row0) * D * sizeof(uint16_t),
                df_va(df_sc_.x_qs_off) + static_cast<size_t>(row0) * D,
                df_va(df_sc_.x_qd_off) + static_cast<size_t>(row0) * (D / 32) * sizeof(float),
                mc, 0ull, 0ull, /*sparse_only=*/true, err, /*apply_softcap=*/false) ||
            !emit(k_.topk_sparse_f32, static_cast<uint32_t>(mc), 1, 1, 256, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(sl_scratch_buf_.va + sl_out_ids_off_, err) &&
                           kp.push_ptr(sl_scratch_buf_.va + sl_out_logits_off_, err) &&
                           kp.push_ptr(sl_scratch_buf_.va + sl_out_cnt_off_, err) &&
                           kp.push<int32_t>(sl_id_stride_, err) &&
                           kp.push_ptr(df_va(df_sc_.topk_vals_off), err) &&
                           kp.push_ptr(df_va(df_sc_.topk_ids_off), err) &&
                           kp.push<int32_t>(mc, err) && kp.push<int32_t>(row0, err) &&
                           kp.push<int32_t>(Ktop, err);
                  })) {
          return false;
        }
      }
      if (df_has_selector_) {
        if (!emit_linear_aql(burst, df_sel_hproj_dev_,
                             df_va(df_sc_.norm_f32_off), df_va(df_sc_.act_f16_off), df_va(df_sc_.act_bf16_off),
                             0ull, 0ull, df_va(df_sc_.hproj_out_off), M_df, 0, err)) {
          return false;
        }
      }
    }

    // 4. Parallel GPU-resident 63/64-node tree builder across all C streams + dedup force IDs.
    if (!emit(k_.dflash2_build_tree, static_cast<uint32_t>(C), 1, 1, 256, 1, 1,
              [&](GpuArgPacker& kp) { return kp.push_ptr(gm_va(df_tree_build_args_off_), err); })) {
      return false;
    }
    if (!emit(k_.dedup_force_ids, 1, 1, 1, 32, 1, 1,
              [&](GpuArgPacker& kp) {
                return kp.push_ptr(scratch_buf_.va + sc_.tok_off, err) &&
                       kp.push<int32_t>(total_M, err) &&
                       kp.push<int32_t>(V, err) &&
                       kp.push<int32_t>(kLmHeadMaxForceIds, err) &&
                       kp.push_ptr(sl_scratch_buf_.va + sl_force_ids_off_, err) &&
                       kp.push_ptr(sl_scratch_buf_.va + sl_force_cnt_off_, err);
              })) {
      return false;
    }

    if (!burst.flush(err, /*wait_completion=*/opts_.profile_phases)) return false;
    const auto td1 = std::chrono::steady_clock::now();

    // 5. Shared ONE M<=64 30B TreeVerify + Coupled Gumbel-Max + KV compact + tap compact!
    std::vector<muse_tree::MuseTreeVerifySummary> summaries(static_cast<size_t>(C));
    FusedVerifySpec fv{};
    fv.sampling64 = &sampling;
    fv.n_streams = C;
    fv.per_stream_rows = V_b;
    for (int32_t b = 0; b < C; ++b) {
      fv.stream_slots[static_cast<size_t>(b)] = reqs[static_cast<size_t>(b)].slot_id;
      fv.stream_base_pos[static_cast<size_t>(b)] = base_pos_b[static_cast<size_t>(b)];
      fv.stream_max_nodes[static_cast<size_t>(b)] = std::clamp<int32_t>(reqs[static_cast<size_t>(b)].max_nodes, 1, V_b);
    }
    fv.out_batch_summaries = summaries.data();

    SparseLogitsBatch sp_dummy;
    std::vector<int32_t> argmax_dummy;
    if (!run_forward_aql({}, (C == 1) ? reqs[0].slot_id : -1,
                           (C == 1) ? std::span<const int32_t>{} : std::span<const int32_t>(batch_slots),
                           total_M, argmax_dummy, nullptr, err,
                           ForwardMode::TreeVerify, nullptr, nullptr, nullptr, false,
                           &sp_dummy, &fv, {}, {}, nullptr,
                           /*prepopulated_gpu_tree=*/true,
                           /*prepopulated_max_seq=*/max_seq_len,
                           /*prepopulated_M=*/total_M)) {
      return false;
    }

    // 6. Batched DFlash-2 tap commit (ONE df_fc + k_proj + v_proj pass across sum(keep_b) accepted rows!).
    int32_t sum_keep = 0;
    std::vector<int32_t> keeps(static_cast<size_t>(C), 1);
    std::vector<int32_t> tight_offs(static_cast<size_t>(C), 0);
    for (int32_t b = 0; b < C; ++b) {
      keeps[static_cast<size_t>(b)] = std::clamp<int32_t>(summaries[static_cast<size_t>(b)].keep_count, 1, V_b);
      tight_offs[static_cast<size_t>(b)] = sum_keep;
      sum_keep += keeps[static_cast<size_t>(b)];
    }
    if (!commit_dflash2_taps_batch_aql(compact_sids, keeps, tight_offs, V_b, sum_keep, err)) {
      for (const auto& request : reqs) reset_slot(request.slot_id);
      return false;
    }

    const auto td2 = std::chrono::steady_clock::now();
    const double d_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    const double v_ms = std::chrono::duration<double, std::milli>(td2 - td1).count();
    for (int32_t b = 0; b < C; ++b) {
      const auto& r = reqs[static_cast<size_t>(b)];
      const auto& sum = summaries[static_cast<size_t>(b)];
      const int32_t keep = keeps[static_cast<size_t>(b)];
      auto& s = slots_[static_cast<size_t>(r.slot_id)];
      s.pos = base_pos_b[static_cast<size_t>(b)] + keep;
      s.max_written_pos = std::max(s.max_written_pos, base_pos_b[static_cast<size_t>(b)] + V_b);
      for (int32_t i = 0; i < keep; ++i) {
        s.cached_tokens.push_back(i == 0 ? r.anchor_tok : sum.emitted_tokens[i - 1]);
      }
      touch_slot_state(s);

      auto& o = outs[static_cast<size_t>(b)];
      o.n_nodes = std::clamp<int32_t>(r.max_nodes, 1, V_b);
      o.n_accepted = std::max(0, sum.n_accepted);
      o.keep_count = keep;
      o.finished_eos = (sum.finished_eos != 0);
      o.draft_ms = d_ms;
      o.verify_ms = v_ms;
      const int32_t ns = std::clamp<int32_t>(sum.n_sampled, 1, V_b);
      o.committed_tokens.assign(sum.emitted_tokens, sum.emitted_tokens + ns);
      o.next_anchor = o.committed_tokens.back();
    }
    return true;
  }

  bool run_solospec_tree_batch_aql(
      std::span<const DFlash2TreeBatchReq> reqs,
      const muse_tree::MuseTreeVerifySampling& sampling,
      std::vector<DFlash2TreeStepResult>& outs,
      std::string& err) {
    if (!has_solospec_gpu_tree()) {
      err = "MuseGlimmerEngine: SoloSpec GPU tree path unavailable";
      return false;
    }
    const int32_t C = static_cast<int32_t>(reqs.size());
    if (C < 1 || C > 8) {
      err = "MuseGlimmerEngine: SoloSpec GPU tree batch size must be 1..8";
      return false;
    }
    const int32_t B_blk = solospec_adapter_.config.block_size;
    if (B_blk < 2 || B_blk > MuseSoftDraftScratch::kMaxRows / C ||
        solospec_adapter_.config.mask_token_id < 0 || solospec_adapter_.config.mask_token_id >= arch_.vocab_size) {
      err = "MuseGlimmerEngine: invalid SoloSpec GPU tree block or mask token";
      return false;
    }
    const int32_t n_draft = std::min<int32_t>(B_blk - 1, 15);
    const int32_t M_ss = C * B_blk;
    int32_t max_nodes_req = 1;
    for (int32_t b = 0; b < C; ++b) {
      const auto& r = reqs[static_cast<size_t>(b)];
      if (r.slot_id < 0 || r.slot_id >= static_cast<int32_t>(slots_.size())) {
        err = "MuseGlimmerEngine: invalid slot_id in SoloSpec GPU tree batch";
        return false;
      }
      if (r.anchor_tok < 0 || r.anchor_tok >= arch_.vocab_size) {
        err = "MuseGlimmerEngine: SoloSpec GPU tree anchor out of vocab range";
        return false;
      }
      for (int32_t j = 0; j < b; ++j) {
        if (reqs[static_cast<size_t>(j)].slot_id == r.slot_id) {
          err = "MuseGlimmerEngine: duplicate slot_id in SoloSpec GPU tree batch";
          return false;
        }
      }
      max_nodes_req = std::max(max_nodes_req, std::clamp<int32_t>(r.max_nodes, 1, 64));
    }

    const int32_t V = arch_.vocab_size;
    const int32_t Ktop = std::clamp<int32_t>(16, 1, muse_tree::kMuseMaxSelectorTopK);

    int32_t V_b = 0;
    int32_t total_M = 0;
    if (C == 1) {
      V_b = max_nodes_req;
      total_M = V_b;
    } else {
      const auto layout = muse_tree::plan_batched_tree_layout(C, max_nodes_req, 64);
      if (layout.per_stream_nodes < 1 || layout.total_rows > 64) {
        err = "MuseGlimmerEngine: invalid SoloSpec batched tree layout";
        return false;
      }
      V_b = layout.per_stream_nodes;
      total_M = layout.total_rows;
    }
    if (!MuseSoftDraftScratch::fits_tree(M_ss, total_M, opts_.max_batch, lm_head_shortlist_max_sparse_rows())) {
      err = "MuseGlimmerEngine: SoloSpec GPU draft or verification exceeds row capacity";
      return false;
    }
    std::vector<int32_t> verify_slots(static_cast<size_t>(total_M), 0);
    std::vector<int32_t> base_pos_b(static_cast<size_t>(C), 0);
    std::vector<int32_t> compact_sids(static_cast<size_t>(C), 0);
    int32_t max_seq_len = 0;
    const int32_t need_span = std::max(B_blk, V_b);
    for (size_t b = 0; b < reqs.size(); ++b) compact_sids[b] = reqs[b].slot_id;
    for (int32_t b = 0; b < C; ++b) {
      const int32_t sid = compact_sids[static_cast<size_t>(b)];
      auto& s = slots_[static_cast<size_t>(sid)];
      if (need_span > opts_.max_ctx - s.pos) {
        err = "MuseGlimmerEngine: slot exceeds max_ctx for SoloSpec GPU tree verify";
        return false;
      }
      base_pos_b[static_cast<size_t>(b)] = s.pos;
      max_seq_len = std::max(max_seq_len, s.pos + n_draft + 1);
      for (int32_t r = 0; r < V_b; ++r) {
        verify_slots[static_cast<size_t>(b * V_b + r)] = sid;
      }
    }
    for (const int32_t sid : compact_sids) {
      auto& s = slots_[static_cast<size_t>(sid)];
      if (!ensure_slot_backed(sid, s.pos + need_span, err, {.peers = compact_sids})) return false;
    }
    // Prepare Stage 1b/2 tables + verify plan + tree builder args BEFORE Stage 1a so zero
    // host writes or stalls occur between Stage 1a (SoloSpecDraft) -> Stage 1b -> Stage 2.
    const bool use_coupled = (!sampling.greedy && sampling.temperature > 1e-6f && sampling.coupled_gumbel);
    auto gm_va = [&](size_t o) -> uint64_t { return graph_meta_buf_.va + o; };
    const uint64_t topk_vals_va = sl_scratch_buf_.va + sl_ss_topk_vals_off_;
    const uint64_t topk_ids_va = sl_scratch_buf_.va + sl_ss_topk_ids_off_;
    const int32_t eff_draft = std::max<int32_t>(1, std::min(n_draft, V_b - 1));

    if (!upload_compact_batch_tables(compact_sids, err)) return false;

    const int32_t min_toks_per_split = (total_M <= 4) ? 64 : ((total_M > 32) ? 256 : 128);
    int32_t st1_n_splits = 1;
    if (max_seq_len >= 2 * min_toks_per_split) {
      const int32_t cap_splits = std::min<int32_t>(4, kFlashSplitSlots / total_M);
      const int32_t by_len = (max_seq_len + min_toks_per_split - 1) / min_toks_per_split;
      st1_n_splits = std::max(1, std::min(cap_splits, by_len));
      if (st1_n_splits < 2) st1_n_splits = 1;
    }

    std::vector<muse_tree::MuseDFlash2TreeBuildArgs> build_args(static_cast<size_t>(C));
    for (int32_t b = 0; b < C; ++b) {
      const auto& r = reqs[static_cast<size_t>(b)];
      muse_tree::MuseTreeVerifySampling sv = sampling;
      sv.gumbel_seed = (r.gumbel_seed != 0ull) ? r.gumbel_seed : sampling.gumbel_seed;
      sv.max_accept = std::clamp<int32_t>(r.max_accept, 1, V_b);
      const uint64_t dev_kp = gm_va(offsetof(GraphMetaHost, batch_keep) + static_cast<size_t>(b) * sizeof(int32_t));
      const uint64_t dev_path = gm_va(offsetof(GraphMetaHost, batch_path) +
                                      static_cast<size_t>(b) * static_cast<size_t>(kMaxTreeGraphTokens) * sizeof(int32_t));
      const uint64_t dev_sum = gm_va(verify_summary64_off_ +
                                     static_cast<size_t>(b) * sizeof(muse_tree::MuseTreeVerifySummary));
      if (!prepare_tree_coupled_verify_args(
              b, b * V_b,
              sl_scratch_buf_.va + sl_out_ids_off_,
              sl_scratch_buf_.va + sl_out_logits_off_,
              sl_scratch_buf_.va + sl_out_cnt_off_,
              sl_id_stride_, nullptr, sv, dev_kp, dev_path, dev_sum, err)) {
        return false;
      }

      auto& ba = build_args[static_cast<size_t>(b)];
      ba.topk_vals = topk_vals_va;
      ba.topk_ids = topk_ids_va;
      ba.hproj = (ss_lt_ready_ && ss_lt_has_ctx_) ? ss_lt_hproj_.va : 0ull;
      ba.pred_cb_bf16 = ss_lt_ready_ ? ss_lt_pred_cb_.va : 0ull;
      ba.succ_cb_bf16 = ss_lt_ready_ ? ss_lt_succ_cb_.va : 0ull;
      ba.out_tok_ids = scratch_buf_.va + sc_.tok_off;
      ba.out_rope_pos = gm_va(offsetof(GraphMetaHost, rope_pos));
      ba.out_kv_write_pos = gm_va(offsetof(GraphMetaHost, kv_write_pos));
      ba.out_ancestry = gm_va(offsetof(GraphMetaHost, ancestry_mask64));
      ba.out_row_base_pos = gm_va(offsetof(GraphMetaHost, row_base_pos));
      ba.out_row_tail_off = gm_va(offsetof(GraphMetaHost, row_tail_off));
      ba.out_row_tail_len = gm_va(offsetof(GraphMetaHost, row_tail_len));
      ba.out_gm_base_pos = (C == 1) ? gm_va(offsetof(GraphMetaHost, base_pos)) : 0ull;
      ba.out_gm_seq_len = (C == 1) ? gm_va(offsetof(GraphMetaHost, seq_len)) : 0ull;
      ba.out_verify_plan = gm_va(verify_plan64_args_off_ +
                                 static_cast<size_t>(b) * sizeof(muse_tree::MuseTreeVerifyPlanDev));
      ba.out_force_ids = 0ull;
      ba.out_n_force = 0ull;
      // Written on GPU after Stage 1a finishes so SoloSpecDraft's n_splits never collides with TreeVerify.
      ba.out_gm_n_splits = (b == 0) ? gm_va(offsetof(GraphMetaHost, n_splits)) : 0ull;
      ba.gumbel_seed = sv.gumbel_seed;
      ba.anchor_tok = r.anchor_tok;
      ba.base_pos = base_pos_b[static_cast<size_t>(b)];
      ba.n_draft = eff_draft;
      // SoloSpec shifted LM head: row b*B_blk (anchor) predicts depth 1, row b*B_blk+j predicts depth j+1.
      ba.draft_row_offset = b * B_blk;
      ba.k_top = Ktop;
      ba.sel_rank = ss_lt_ready_ ? ss_lt_rank_ : 0;
      ba.vocab_size = V;
      ba.max_nodes = std::clamp<int32_t>(r.max_nodes, 1, V_b);
      ba.slot_rows = V_b;
      ba.row_offset = b * V_b;
      ba.greedy = (sampling.greedy || sampling.temperature <= 1e-6f) ? 1 : 0;
      ba.coupled_gumbel = use_coupled ? 1 : 0;
      ba.temperature = sampling.temperature;
      ba.edge_sigma = muse_tree::kMuseDefaultGumbelEdgeSigma;
      ba.max_depth = eff_draft;
      // bit 0: single-slot scalars; bit 1: reserve deep spine; bit 2: lt_additive; bit 3: lt_skip_d0.
      ba.write_scalars = ((C == 1 && b == 0) ? 1 : 0) | 2 |
                         ((ss_lt_ready_ && !ss_lt_multiplicative_) ? 4 : 0) |
                         (ss_lt_ready_ ? 8 : 0);
      ba.top_p = use_coupled ? sampling.top_p : 1.0f;
      ba.min_p = use_coupled ? ((sampling.min_p > 0.0f) ? sampling.min_p : 0.01f) : 0.0f;
      ba.verify_n_splits = st1_n_splits;
    }
    if (!gpu_h2d(graph_meta_buf_, df_tree_build_args_off_, build_args.data(),
                 build_args.size() * sizeof(muse_tree::MuseDFlash2TreeBuildArgs), err)) {
      return false;
    }

    // Stage 1a: Run batched SoloSpecDraft (tail layers + TailFusion) keeping sparse logits in GPU VRAM.
    const auto td0 = std::chrono::steady_clock::now();
    const int32_t mask_id = solospec_adapter_.config.mask_token_id;
    constexpr int32_t Kmax = solospec::kMaxCarryTopK;
    std::vector<int32_t> soft_toks(static_cast<size_t>(M_ss) * Kmax, 0);
    std::vector<float> soft_probs(static_cast<size_t>(M_ss) * Kmax, 0.0f);
    std::vector<int32_t> soft_cnts(static_cast<size_t>(M_ss), 1);
    std::vector<int32_t> draft_slots;
    std::vector<int32_t> draft_row_pos;
    std::vector<int32_t> draft_bidir_end;
    if (C > 1) {
      draft_slots.resize(static_cast<size_t>(M_ss), 0);
      draft_row_pos.resize(static_cast<size_t>(M_ss), 0);
      draft_bidir_end.resize(static_cast<size_t>(M_ss), 0);
    }
    for (int32_t b = 0; b < C; ++b) {
      const int32_t off = b * B_blk;
      const auto& sl_st = slots_[static_cast<size_t>(reqs[static_cast<size_t>(b)].slot_id)];
      const bool use_prev_carry = (solospec_adapter_.config.carry_top_k > 0) &&
                                  (sl_st.ss_tree_carry_pos == base_pos_b[static_cast<size_t>(b)]) &&
                                  (sl_st.ss_tree_carry.valid_len > 0);
      fill_soft_draft_rows(off, B_blk, reqs[static_cast<size_t>(b)].anchor_tok,
                           use_prev_carry ? sl_st.ss_tree_carry_acc : 0,
                           mask_id,
                           use_prev_carry ? &sl_st.ss_tree_carry : nullptr,
                           soft_toks, soft_probs, soft_cnts);
      if (C > 1) {
        const int32_t sid = reqs[static_cast<size_t>(b)].slot_id;
        const int32_t bp = base_pos_b[static_cast<size_t>(b)];
        for (int32_t j = 0; j < B_blk; ++j) {
          draft_slots[static_cast<size_t>(off + j)] = sid;
          draft_row_pos[static_cast<size_t>(off + j)] = bp + j;
          draft_bidir_end[static_cast<size_t>(off + j)] = bp + B_blk;
        }
      }
    }
    if (!upload_soft_draft(soft_toks, soft_probs, soft_cnts, err)) return false;

    const bool use_wmma_attn = (arch_.head_dim == 128 && (arch_.n_heads / arch_.n_kv_heads) <= 16);
    SparseLogitsBatch sp_dummy;
    std::vector<int32_t> argmax_dummy;
    for (int32_t rp = 0; rp <= opts_.solospec_refine_passes; ++rp) {
      const bool async_st1 = !opts_.profile_phases && opts_.use_graphs && use_wmma_attn &&
                             (opts_.lm_head_shortlist_margin_min <= 0.0f) &&
                             (rp == opts_.solospec_refine_passes);
      if (!run_forward_aql({}, (C == 1) ? reqs[0].slot_id : -1,
                           (C == 1) ? std::span<const int32_t>{} : std::span<const int32_t>(draft_slots),
                           M_ss, argmax_dummy, nullptr, err,
                           ForwardMode::SoloSpecDraft, nullptr, nullptr, nullptr, false,
                           &sp_dummy, nullptr, draft_row_pos, draft_bidir_end, nullptr,
                           false, 0, 0, /*skip_sparse_d2h=*/true,
                           DFlashTaps::Default, /*async_stage1=*/async_st1)) {
        return false;
      }
      if (last_lm_head_fell_back_) {
        err = "MuseGlimmerEngine: SoloSpec GPU tree requires sparse shortlist draft logits";
        return false;
      }
      if (rp < opts_.solospec_refine_passes) {
        if (!emit_solospec_refine_step_gpu(C, B_blk, opts_.solospec_refine_carry_k, err)) {
          return false;
        }
      }
    }

    // Stage 1b: Build 63/64-node Coupled Gumbel-Max tree directly on GPU from SoloSpec top-K.
    GpuBurst burst(this, 16u, /*is_tail=*/false, /*is_stage1=*/true);
    if (ss_lt_ready_ && ss_lt_has_ctx_) {
      if (!burst.emit(k_.litetree_ctx_proj, static_cast<uint32_t>((ss_lt_rank_ + 3) / 4),
                      static_cast<uint32_t>(M_ss), 1, 128, 1, 1,
                      [&](GpuArgPacker& kp) {
                        return kp.push_ptr(scratch_buf_.va + sc_.norm_f32_off, err) &&
                               kp.push_ptr(ss_lt_w_ctx_.va, err) &&
                               kp.push_ptr(ss_lt_b_ctx_.va, err) &&
                               kp.push_ptr(ss_lt_hproj_.va, err) &&
                               kp.push<int32_t>(M_ss, err) &&
                               kp.push<int32_t>(ss_lt_rank_, err) &&
                               kp.push<int32_t>(arch_.dim, err) &&
                               kp.push<float>(ss_lt_multiplicative_ ? 1.0f : ss_lt_inv_tau_, err);
                      }, err)) {
        return false;
      }
    }
    if (!burst.emit(k_.topk_sparse_f32, static_cast<uint32_t>(M_ss), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(sl_scratch_buf_.va + sl_out_ids_off_, err) &&
                             kp.push_ptr(sl_scratch_buf_.va + sl_out_logits_off_, err) &&
                             kp.push_ptr(sl_scratch_buf_.va + sl_out_cnt_off_, err) &&
                             kp.push<int32_t>(sl_id_stride_, err) &&
                             kp.push_ptr(topk_vals_va, err) &&
                             kp.push_ptr(topk_ids_va, err) &&
                             kp.push<int32_t>(M_ss, err) && kp.push<int32_t>(0, err) &&
                             kp.push<int32_t>(Ktop, err);
                    }, err) ||
        !burst.emit(k_.dflash2_build_tree, static_cast<uint32_t>(C), 1, 1, 256, 1, 1,
                    [&](GpuArgPacker& kp) { return kp.push_ptr(gm_va(df_tree_build_args_off_), err); }, err) ||
        !burst.emit(k_.dedup_force_ids, 1, 1, 1, 32, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(scratch_buf_.va + sc_.tok_off, err) &&
                             kp.push<int32_t>(total_M, err) &&
                             kp.push<int32_t>(V, err) &&
                             kp.push<int32_t>(kLmHeadMaxForceIds, err) &&
                             kp.push_ptr(sl_scratch_buf_.va + sl_force_ids_off_, err) &&
                             kp.push_ptr(sl_scratch_buf_.va + sl_force_cnt_off_, err);
                    }, err) ||
        !burst.flush(err, /*wait_completion=*/opts_.profile_phases)) {
      return false;
    }
    const auto td1 = std::chrono::steady_clock::now();

    // Stage 2: Shared ONE M<=64 30B TreeVerify + Coupled Gumbel-Max + KV compact + TailFusion tap capture.
    std::vector<muse_tree::MuseTreeVerifySummary> summaries(static_cast<size_t>(C));
    FusedVerifySpec fv{};
    fv.sampling64 = &sampling;
    fv.n_streams = C;
    fv.per_stream_rows = V_b;
    for (int32_t b = 0; b < C; ++b) {
      fv.stream_slots[static_cast<size_t>(b)] = reqs[static_cast<size_t>(b)].slot_id;
      fv.stream_base_pos[static_cast<size_t>(b)] = base_pos_b[static_cast<size_t>(b)];
      fv.stream_max_nodes[static_cast<size_t>(b)] = std::clamp<int32_t>(reqs[static_cast<size_t>(b)].max_nodes, 1, V_b);
    }
    fv.out_batch_summaries = summaries.data();

    if (!run_forward_aql({}, (C == 1) ? reqs[0].slot_id : -1,
                           (C == 1) ? std::span<const int32_t>{} : std::span<const int32_t>(verify_slots),
                           total_M, argmax_dummy, nullptr, err,
                           ForwardMode::TreeVerify, nullptr, nullptr, nullptr, false,
                           &sp_dummy, &fv, {}, {}, nullptr,
                           /*prepopulated_gpu_tree=*/true,
                           /*prepopulated_max_seq=*/max_seq_len,
                           /*prepopulated_M=*/total_M)) {
      return false;
    }

    // Stage 3: Fallback accepted tail-fusion tap copy when module lacks fused k_muse_tail_fusion_copy_from_path.
    if (solospec_tail_fusion_loaded_ && ss_tf_scratch_.va != 0ull &&
        k_.tf_copy_from_path == nullptr && k_.tf_copy != nullptr) {
      const int32_t in_d = dev_tf_.num_taps * arch_.dim;
      const uint64_t src_va = ss_tf_scratch_.va + dev_tf_.tap_scratch_off;
      GpuBurst tap_burst(this, static_cast<size_t>(C) + 1u);
      for (int32_t b = 0; b < C; ++b) {
        const auto& s = slots_[static_cast<size_t>(reqs[static_cast<size_t>(b)].slot_id)];
        if (s.ss_last_tap.va == 0ull) continue;
        const int32_t keep = std::clamp<int32_t>(summaries[static_cast<size_t>(b)].keep_count, 1, V_b);
        const int32_t last_node = std::clamp<int32_t>(
            summaries[static_cast<size_t>(b)].accepted_path[static_cast<size_t>(keep - 1)], 0, V_b - 1);
        const int32_t src_off = (b * V_b + last_node) * in_d;
        if (!tap_burst.emit(k_.tf_copy, static_cast<uint32_t>((in_d + 255) / 256), 1, 1, 256, 1, 1,
                            [&](GpuArgPacker& kp) {
                              return kp.push_ptr(src_va, err) && kp.push_ptr(s.ss_last_tap.va, err) &&
                                     kp.push<int32_t>(src_off, err) && kp.push<int32_t>(in_d, err);
                            }, err)) {
          return false;
        }
      }
      if (!tap_burst.flush(err)) return false;
    }

    const auto td2 = std::chrono::steady_clock::now();
    const double d_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    const double v_ms = std::chrono::duration<double, std::milli>(td2 - td1).count();

    // Save cross-tick on-policy soft carry only when explicitly opted in (--solospec-carry).
    // Live V=64 tree decode beats cross-tick carry by +1.3..+2.5 tok/s using pure MASK slots
    // because any rejected step's bonus token disagrees with the previous tick's carry condition.
    const int32_t carry_k = (opts_.solospec_tree_carry > 0)
        ? std::min<int32_t>({solospec_adapter_.config.carry_top_k, Ktop, solospec::kMaxCarryTopK})
        : 0;
    std::vector<float> host_tk_vals;
    std::vector<int32_t> host_tk_ids;
    bool have_tk = false;
    if (carry_k > 0) {
      host_tk_vals.resize(static_cast<size_t>(M_ss) * static_cast<size_t>(Ktop));
      host_tk_ids.resize(static_cast<size_t>(M_ss) * static_cast<size_t>(Ktop));
      std::string cerr;
      have_tk = gpu_d2h(host_tk_vals.data(), sl_scratch_buf_, sl_ss_topk_vals_off_,
                        host_tk_vals.size() * sizeof(float), cerr) &&
                gpu_d2h(host_tk_ids.data(), sl_scratch_buf_, sl_ss_topk_ids_off_,
                        host_tk_ids.size() * sizeof(int32_t), cerr);
    }

    for (int32_t b = 0; b < C; ++b) {
      const auto& r = reqs[static_cast<size_t>(b)];
      const auto& sum = summaries[static_cast<size_t>(b)];
      const int32_t keep = std::clamp<int32_t>(sum.keep_count, 1, V_b);
      auto& s = slots_[static_cast<size_t>(r.slot_id)];
      s.pos = base_pos_b[static_cast<size_t>(b)] + keep;
      s.max_written_pos = std::max(s.max_written_pos, base_pos_b[static_cast<size_t>(b)] + V_b);
      for (int32_t i = 0; i < keep; ++i) {
        s.cached_tokens.push_back(i == 0 ? r.anchor_tok : sum.emitted_tokens[i - 1]);
      }
      touch_slot_state(s);

      bool carry_on_policy = have_tk && (opts_.solospec_tree_carry > 0);
      if (have_tk && opts_.solospec_tree_carry < 0) {
        carry_on_policy = true;
        const int32_t n_chk = std::min<int32_t>(std::max(0, sum.n_accepted), B_blk - 1);
        for (int32_t j = 0; j < n_chk; ++j) {
          const int32_t pred_top1 = host_tk_ids[static_cast<size_t>(b * B_blk + j) * static_cast<size_t>(Ktop)];
          if (sum.emitted_tokens[j] != pred_top1) {
            carry_on_policy = false;
            break;
          }
        }
      }
      if (carry_on_policy) {
        s.ss_tree_carry.clear();
        const int32_t lim_b = std::min<int32_t>(B_blk, solospec::kMaxBlockSize);
        s.ss_tree_carry.valid_len = lim_b;
        for (int32_t row_j = 0; row_j < lim_b; ++row_j) {
          const size_t base = static_cast<size_t>(b * B_blk + row_j) * static_cast<size_t>(Ktop);
          float max_l = -std::numeric_limits<float>::infinity();
          int32_t n_valid = 0;
          for (int32_t k = 0; k < carry_k; ++k) {
            const float lv = host_tk_vals[base + static_cast<size_t>(k)];
            const int32_t tid = host_tk_ids[base + static_cast<size_t>(k)];
            if (tid >= 0 && tid < V && std::isfinite(lv)) {
              if (lv > max_l) max_l = lv;
              ++n_valid;
            }
          }
          auto& dst = s.ss_tree_carry.slots[static_cast<size_t>(row_j)];
          dst.count = 0;
          if (n_valid > 0) {
            double sum_p = 0.0;
            for (int32_t k = 0; k < carry_k; ++k) {
              const float lv = host_tk_vals[base + static_cast<size_t>(k)];
              const int32_t tid = host_tk_ids[base + static_cast<size_t>(k)];
              if (tid >= 0 && tid < V && std::isfinite(lv)) {
                const double p = std::exp(static_cast<double>(lv - max_l));
                dst.entries[static_cast<size_t>(dst.count)] = {tid, static_cast<float>(p)};
                ++dst.count;
                sum_p += p;
              }
            }
            if (sum_p > 0.0) {
              const float inv = static_cast<float>(1.0 / sum_p);
              for (int32_t k = 0; k < dst.count; ++k) {
                dst.entries[static_cast<size_t>(k)].prob *= inv;
              }
            }
          }
        }
        s.ss_tree_carry_acc = std::max(0, sum.n_accepted);
        s.ss_tree_carry_pos = s.pos;
      } else {
        s.ss_tree_carry.clear();
        s.ss_tree_carry_pos = -1;
        s.ss_tree_carry_acc = 0;
      }

      auto& o = outs[static_cast<size_t>(b)];
      o.n_nodes = std::clamp<int32_t>(r.max_nodes, 1, V_b);
      o.n_accepted = std::max(0, sum.n_accepted);
      o.keep_count = keep;
      o.finished_eos = (sum.finished_eos != 0);
      o.draft_ms = d_ms;
      o.verify_ms = v_ms;
      const int32_t ns = std::clamp<int32_t>(sum.n_sampled, 1, V_b);
      o.committed_tokens.assign(sum.emitted_tokens, sum.emitted_tokens + ns);
      o.next_anchor = o.committed_tokens.back();
    }
    return true;
  }

  bool commit_dflash2_taps_batch_aql(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> keeps,
      std::span<const int32_t> tight_offs,
      int32_t V_b,
      int32_t sum_keep,
      std::string& err) {
    if (!dflash2_loaded_ || sum_keep <= 0) return true;
    const int32_t C = static_cast<int32_t>(slot_ids.size());
    const bool direct = V_b == 0;
    if (direct ? (C != sum_keep || C > opts_.max_batch || !keeps.empty() || !tight_offs.empty())
               : (C > 8 || keeps.size() != slot_ids.size() || tight_offs.size() != slot_ids.size() ||
                  sum_keep > kMaxTreeGraphTokens)) {
      err = "MuseGlimmerEngine: invalid DFlash commit geometry";
      return false;
    }
    auto count = [&](size_t i) { return direct ? 1 : keeps[i]; };
    auto offset = [&](size_t i) { return direct ? i : static_cast<size_t>(tight_offs[i]); };
    const int32_t D = df_cfg_.dim;
    const int32_t tap_dim = static_cast<int32_t>(df_cfg_.target_layer_ids.size()) * D;
    const bool need_bf16 = (df_fc_.kind != DevMatKind::Mxfp4Soa);
    auto df_va = [&](size_t o) -> uint64_t { return df_scratch_buf_.va + o; };
    auto gm_va = [&](size_t o) -> uint64_t { return graph_meta_buf_.va + o; };

    GpuBurst burst(this, 64u + static_cast<size_t>(C) * 8u);
    auto emit = [&](const GpuKernelInfo* ki,
                    uint32_t gx, uint32_t gy, uint32_t gz,
                    uint16_t bx, uint16_t by, uint16_t bz,
                    auto&& pack_fn) -> bool {
      return burst.emit(ki, gx, gy, gz, bx, by, bz, pack_fn, err);
    };

    // Pack all C streams' accepted taps tightly into df_tap_compact_buf_[0..sum_keep-1] when C > 1.
    if (!direct && C > 1) {
      const uint64_t src_f16 = df_tap_buf_.va + df_sc_.tap_f16_off;
      const uint64_t src_f32 = need_bf16 ? (df_tap_buf_.va + df_sc_.tap_f32_off) : 0ull;
      const uint64_t dst_f16 = df_tap_compact_buf_.va + df_sc_.ctap_f16_off;
      const uint64_t dst_f32 = need_bf16 ? (df_tap_compact_buf_.va + df_sc_.ctap_f32_off) : 0ull;
      for (int32_t b = 0; b < C; ++b) {
        const uint64_t dev_kp = gm_va(offsetof(GraphMetaHost, batch_keep) + static_cast<size_t>(b) * sizeof(int32_t));
        const uint64_t dev_path = gm_va(offsetof(GraphMetaHost, batch_path) +
                                        static_cast<size_t>(b) * static_cast<size_t>(kMaxTreeGraphTokens) * sizeof(int32_t));
        if (!emit(k_.dflash2_compact_taps,
                  static_cast<uint32_t>((tap_dim + 255) / 256),
                  static_cast<uint32_t>(keeps[static_cast<size_t>(b)]), 1, 256, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(src_f16, err) && kp.push_ptr(src_f32, err) &&
                           kp.push_ptr(dst_f16, err) && kp.push_ptr(dst_f32, err) &&
                           kp.push_ptr(dev_path, err) && kp.push_ptr(dev_kp, err) &&
                           kp.push<int32_t>(b * V_b, err) && kp.push<int32_t>(tight_offs[static_cast<size_t>(b)], err) &&
                           kp.push<int32_t>(tap_dim, err) && kp.push<int32_t>(keeps[static_cast<size_t>(b)], err);
                  })) {
          return false;
        }
      }
    }

    const auto& tap_source = direct ? df_tap_buf_ : df_tap_compact_buf_;
    const size_t f32_off = direct ? df_sc_.tap_f32_off : df_sc_.ctap_f32_off;
    const uint64_t tap_f16_va = tap_source.va + (direct ? df_sc_.tap_f16_off : df_sc_.ctap_f16_off);
    const uint64_t tap_f32_va = tap_source.va + f32_off;
    const uint64_t tap_bf16_va = df_tap_buf_.va + df_sc_.tap_bf16_off;
    if (need_bf16) {
      if (!burst.flush(err)) return false;
      const size_t total = static_cast<size_t>(sum_keep) * static_cast<size_t>(tap_dim);
      std::vector<float> tmp_f32(total);
      std::vector<uint16_t> tmp_bf16(total);
      if (!gpu_d2h(tmp_f32.data(), tap_source, f32_off, total * sizeof(float), err)) return false;
      for (size_t i = 0; i < total; ++i) tmp_bf16[i] = f32_to_bf16_host(tmp_f32[i]);
      if (!gpu_h2d(df_tap_buf_, df_sc_.tap_bf16_off, tmp_bf16.data(), total * sizeof(uint16_t), err)) return false;
    }

    const bool use_q8 = df_use_q8_int8();
    const uint64_t ctx_qs = use_q8 ? df_va(df_sc_.x_qs_off) : 0ull;
    const uint64_t ctx_qd = use_q8 ? df_va(df_sc_.x_qd_off) : 0ull;
    if (!emit_linear_aql(burst, df_fc_, tap_f32_va, tap_f16_va, tap_bf16_va,
                         0ull, 0ull, df_va(df_sc_.ctx_proj_off), sum_keep, 0, err) ||
        !emit(k_.rmsnorm, static_cast<uint32_t>(sum_keep), 1, 1, 256, 1, 1,
              [&](GpuArgPacker& kp) {
                return kp.push_ptr(df_va(df_sc_.ctx_proj_off), err) &&
                       kp.push_ptr(df_hidden_norm_, err) &&
                       kp.push_ptr(df_va(df_sc_.ctx_norm_f32_off), err) &&
                       kp.push_ptr(df_va(df_sc_.ctx_norm_f16_off), err) &&
                       kp.push_ptr(df_va(df_sc_.ctx_norm_bf16_off), err) &&
                       kp.push_ptr(ctx_qs, err) && kp.push_ptr(ctx_qd, err) &&
                       kp.push<int32_t>(sum_keep, err) && kp.push<int32_t>(D, err) &&
                       kp.push<float>(df_cfg_.rms_norm_eps, err);
              })) {
      return false;
    }

    const size_t kvdim = static_cast<size_t>(df_cfg_.n_kv_heads) * static_cast<size_t>(df_cfg_.head_dim);
    for (int32_t l = 0; l < df_cfg_.n_layers; ++l) {
      const auto& dl = df_layers_[static_cast<size_t>(l)];
      if (!emit_linear_aql(burst, dl.k_proj, df_va(df_sc_.ctx_norm_f32_off), df_va(df_sc_.ctx_norm_f16_off),
                           df_va(df_sc_.ctx_norm_bf16_off), ctx_qs, ctx_qd, df_va(df_sc_.ctx_k_tmp_off),
                           sum_keep, 0, err) ||
          !emit_linear_aql(burst, dl.v_proj, df_va(df_sc_.ctx_norm_f32_off), df_va(df_sc_.ctx_norm_f16_off),
                           df_va(df_sc_.ctx_norm_bf16_off), ctx_qs, ctx_qd, df_va(df_sc_.ctx_v_tmp_off),
                           sum_keep, 0, err)) {
        return false;
      }
      for (int32_t b = 0; b < C; ++b) {
        const auto& s = slots_[static_cast<size_t>(slot_ids[b])];
        const int32_t kb = count(b);
        const size_t row_off = offset(b) * kvdim * sizeof(float);
        const uint64_t kc = s.df_ctx_k_buf.va + static_cast<size_t>(l) * df_kv_layer_bytes_;
        const uint64_t vc = s.df_ctx_v_buf.va + static_cast<size_t>(l) * df_kv_layer_bytes_;
        if (!emit(k_.dflash_qk_norm_rope, static_cast<uint32_t>(df_cfg_.n_kv_heads),
                  static_cast<uint32_t>(kb), 1, 64, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(df_va(df_sc_.ctx_k_tmp_off) + row_off, err) &&
                           kp.push_ptr(df_va(df_sc_.ctx_v_tmp_off) + row_off, err) &&
                           kp.push_ptr(dl.k_norm, err) &&
                           kp.push_ptr(kc, err) && kp.push_ptr(vc, err) &&
                           kp.push<int32_t>(s.df_ctx_pos, err) && kp.push<int32_t>(kb, err) &&
                           kp.push<int32_t>(df_cfg_.n_kv_heads, err) &&
                           kp.push<int32_t>(df_cfg_.head_dim, err) &&
                           kp.push<int32_t>(df_swa_ring_cap_, err) &&
                           kp.push<int32_t>(0, err) &&
                           kp.push<float>(df_cfg_.rope_theta, err) &&
                           kp.push<float>(df_cfg_.rms_norm_eps, err);
                  })) {
          return false;
        }
      }
    }
    if (!burst.flush(err)) return false;
    for (int32_t b = 0; b < C; ++b) {
      slots_[static_cast<size_t>(slot_ids[b])].df_ctx_pos += count(b);
    }
    return true;
  }

  bool forward_single_slot_chunk(
      int32_t slot_id,
      std::span<const int32_t> tokens,
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_last_logits,
      std::string& err,
      SparseLogitsBatch* sparse = nullptr,
      bool discard_taps = false,
      int32_t skipped = 0) {
    if (!run_forward_aql(tokens, slot_id, {}, n_logit_rows, out_argmax, out_last_logits, err,
                         ForwardMode::Standard, nullptr, nullptr, nullptr, false, sparse,
                         nullptr, {}, {}, nullptr, false, 0, 0, false,
                         discard_taps ? DFlashTaps::DiscardOverwritten : DFlashTaps::Default)) return false;
    if (!dflash2_loaded_ || discard_taps) return true;
    auto& s = slots_[static_cast<size_t>(slot_id)];
    const int32_t n = static_cast<int32_t>(tokens.size());
    if (s.df_ctx_pos + skipped != s.pos - n) {
      if (skipped) {
        err = "MuseGlimmerEngine: DFlash prefix changed during prefill";
        return false;
      }
      if (dflash2_in_reach(s)) return true;
      s.df_ctx_pos = s.df_from = s.pos - n;  // its old window is out of reach: a new one starts with these rows
    }
    return commit_dflash2_taps_aql(slot_id, n, err, skipped);
  }

  bool forward_decode_slots_impl(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> tokens,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_all_logits,
      std::string& err, bool resume_sampled, SparseLogitsBatch* sparse = nullptr) {
    const auto taps = resume_sampled ? DFlashTaps::ResumeSampled : DFlashTaps::Default;
    return run_forward_aql(tokens, -1, slot_ids, static_cast<int32_t>(slot_ids.size()),
                           out_argmax, out_all_logits, err, ForwardMode::Standard, nullptr, nullptr,
                           nullptr, false, sparse, nullptr, {}, {}, nullptr, false, 0, 0, false, taps);
  }

  static constexpr int32_t kFlashSplitSlots = 256;
  #if ((defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
       (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)) && \
      defined(ANNUL_MUSE_VERIFY_KV_SPLITS)
    static constexpr int32_t kMuseVerifyKvSplits = ANNUL_MUSE_VERIFY_KV_SPLITS;
  #elif (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
        (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
    static constexpr int32_t kMuseVerifyKvSplits = 16;
  #else
    static constexpr int32_t kMuseVerifyKvSplits = 4;
  #endif
    static_assert(kMuseVerifyKvSplits == 4 || kMuseVerifyKvSplits == 8 || kMuseVerifyKvSplits == 16 ||
                      kMuseVerifyKvSplits == 32 || kMuseVerifyKvSplits == 64,
                  "ANNUL_MUSE_VERIFY_KV_SPLITS must be 4, 8, 16, 32 or 64");

  struct ScratchOffsets {
    size_t tok_off = 0, h_off = 0, norm_f32_off = 0;
    size_t act_f16_off = 0, had_x_f16_off = 0, act_bf16_off = 0, x_qs_off = 0, x_qd_off = 0;
    size_t act_q8_qs_off = 0, act_q8_d_off = 0;
    size_t qkvg_off = 0, attn_out_off = 0, delta_off = 0;
    size_t mlp_gu_off = 0, mlp_h_off = 0, mlp_q8_qs_off = 0, mlp_q8_d_off = 0;
    size_t lora_z_off = 0, soft_tok_off = 0, soft_prob_off = 0, soft_cnt_off = 0;
    size_t argmax_off = 0;
    size_t flash_o_off = 0, flash_m_off = 0, flash_l_off = 0;
  };

  struct DFlash2ScratchOffsets {
    size_t tap_f32_off = 0, tap_f16_off = 0, tap_bf16_off = 0;
    size_t ctap_f32_off = 0, ctap_f16_off = 0;
    size_t tok_off = 0, ctx_proj_off = 0, ctx_norm_f32_off = 0, ctx_norm_f16_off = 0, ctx_norm_bf16_off = 0;
    size_t ctx_k_tmp_off = 0, ctx_v_tmp_off = 0;
    size_t h_off = 0, norm_f32_off = 0, act_f16_off = 0, act_bf16_off = 0, x_qs_off = 0, x_qd_off = 0;
    size_t conv_f32_off = 0, dyn_off = 0;
    size_t q_off = 0, k_off = 0, v_off = 0, blk_k_f16_off = 0, blk_v_f16_off = 0;
    size_t attn_out_off = 0, delta_off = 0, mlp_gu_off = 0, mlp_h_off = 0;
    size_t topk_vals_off = 0, topk_ids_off = 0, hproj_out_off = 0;
  };

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  std::unique_ptr<catalyst::KfdRuntime> kfd_;
  catalyst::HsacoModule hsaco_{};
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  std::unique_ptr<catalyst_cuda::CudaRuntime> cuda_;
  catalyst_cuda::CudaModule cubin_{};
#elif defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
  std::unique_ptr<catalyst_ze::ZeRuntime> ze_;
  catalyst_ze::ZeModule ze_mod_{};
  catalyst_ze::ZeCommandList ze_burst_cl_{};
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  std::unique_ptr<catalyst_metal::MetalDevice> metal_;
  catalyst_metal::MetalModule metal_mod_{};
  size_t full_page_layer_bytes_ = 0;
#endif
  KernelTable k_{};
  std::vector<GpuBuf> weight_slabs_;
#if ANNUL_MUSE_HAS_GPU
  std::vector<GpuBuf> mlp_down_t_slabs_;
  GpuBuf mlp_sparse_buf_{};
  size_t mlp_sp_gate_off_ = 0;
  size_t mlp_sp_hist_off_ = 0;
  size_t mlp_sp_ids_off_ = 0;
  size_t mlp_sp_act_off_ = 0;
  size_t mlp_sp_part_off_ = 0;
  size_t draft_sp_score_off_ = 0;
  size_t draft_sp_act_f16_off_ = 0;
  size_t draft_sp_gate_raw_off_ = 0;
  size_t mlp_sparse_bytes_ = 0;
  int32_t mlp_sparse_k_ = 0;
  bool mlp_sparse_ready_ = false;
  int32_t draft_sparse_k_ = 0;
  bool draft_sparse_ready_ = false;
#endif
  [[nodiscard]] bool had128s4_native_iu4_ready() const noexcept {
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
    return had128s4_iu4_kernels_ready_;
#else
    return false;
#endif
  }

  std::vector<GpuBuf> iu4_slabs_;
#if ANNUL_MUSE_HAS_GPU
  bool had128s4_kernels_ready_ = false;
#endif
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
  bool had128s4_iu4_kernels_ready_ = false;
  bool fitq2_iu4_kernels_ready_ = false;
  bool iu4_kernels_ready_ = false;
  bool iu8_g256_kernels_ready_ = false;
#endif
#if defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
  [[nodiscard]] bool fitq2_ze_iu4_ready() const noexcept {
    const bool want_iu4 =
        opts_.prefill_iu4 || (opts_.prefill_mode == MusePrefillQuantMode::Had128Iu4G128);
    return want_iu4 && fitq2_kernels_ready_ &&
           k_.fitq2_prep_x_s4 != nullptr &&
           k_.fitq2_dpas32_iu4 != nullptr;
  }
  [[nodiscard]] bool fitq2_ze_iu4_layer_enabled(int32_t l, int32_t M) const noexcept {
    if (!fitq2_ze_iu4_ready() || M < 128) return false;
    static const bool all_layers = []() -> bool {
      if (const char* v = std::getenv("ANNUL_FITQ2_IU4_ALL_LAYERS"); v && *v) {
        return std::atoi(v) != 0;
      }
      return false;
    }();
    if (all_layers) return true;
    // BlendQ: protect layer 0 and final layer on lossless i8 DPAS.
    return (l > 0) && (l + 1 < arch_.n_layers);
  }
  bool fitq2_ze_cur_iu4_ = false;
#endif
  bool prefill_iu4_ready_ = false;
  bool prefill_iu8_ready_ = false;
  bool prefill_shadow_stream_ = false;
  uint64_t stream_q_va_ = 0u;
  uint64_t stream_d_va_ = 0u;
  size_t iu4_bytes_ = 0u;
  size_t iu8_bytes_ = 0u;
  DevMatrix dev_embed_{}, dev_lm_head_{};
  uint64_t dev_final_norm_ = 0;
  std::vector<DevLayer> dev_layers_;
  std::deque<MuseSlotState> slots_;
  [[nodiscard]] size_t compute_logit_cap() const noexcept {
    const int32_t tree_floor = (opts_.max_batch >= 64) ? 64 : 32;
    return static_cast<size_t>(std::max<int32_t>(
        {tree_floor, opts_.max_slots, std::min(opts_.max_batch, std::max<int32_t>(0, opts_.max_logit_rows))}));
  }

  GpuBuf scratch_buf_{}, logits_buf_{}, kernarg_buf_{}, slot_meta_buf_{}, graph_meta_buf_{};
  size_t slot_meta_stride_ = 0;
  size_t logit_cap_ = 32u;
  GpuBuf sl_weights_buf_{}, sl_scratch_buf_{};
  lm_head_sl::BitPlaneLayout sl_layout_{};
  bool sl_kernels_ready_ = false;
  int32_t sl_k1_ = kLmHeadDefaultShortlistK1;
  int32_t sl_id_stride_ = 0;
  size_t sl_max_rows_ = 32u, sl_max_out_rows_ = 32u;
  size_t sl_scores_off_ = 0, sl_scores_k1_off_ = 0, sl_cand1_off_ = 0;
  size_t sl_out_ids_off_ = 0, sl_out_logits_off_ = 0, sl_out_cnt_off_ = 0, sl_out_margin_off_ = 0;
  size_t sl_force_ids_off_ = 0, sl_force_cnt_off_ = 0;
  void free_solospec_litetree_gpu() {
    gpu_free(ss_lt_pred_cb_);
    gpu_free(ss_lt_succ_cb_);
    gpu_free(ss_lt_w_ctx_);
    gpu_free(ss_lt_b_ctx_);
    gpu_free(ss_lt_hproj_);
    ss_lt_ready_ = false;
    ss_lt_has_ctx_ = false;
    ss_lt_rank_ = 0;
    ss_lt_inv_tau_ = 1.0f;
    ss_lt_multiplicative_ = false;
  }

  GpuBuf ss_lt_pred_cb_{};
  GpuBuf ss_lt_succ_cb_{};
  GpuBuf ss_lt_w_ctx_{};
  GpuBuf ss_lt_b_ctx_{};
  GpuBuf ss_lt_hproj_{};
  bool ss_lt_ready_ = false;
  bool ss_lt_has_ctx_ = false;
  int32_t ss_lt_rank_ = 0;
  float ss_lt_inv_tau_ = 1.0f;
  bool ss_lt_multiplicative_ = false;

  size_t sl_ss_topk_vals_off_ = 0, sl_ss_topk_ids_off_ = 0;
  ScratchOffsets sc_{};
  size_t compact_k_ptrs_off_ = 0, compact_v_ptrs_off_ = 0, compact_ring_caps_off_ = 0;
  size_t verify_summary_off_ = 0;
  size_t verify_plan_args_off_ = 0;
  size_t verify_summary64_off_ = 0;
  size_t verify_plan64_args_off_ = 0;
  size_t df_tree_build_args_off_ = 0;
  size_t df_batch_kptrs_off_ = 0, df_batch_vptrs_off_ = 0;
  size_t df_batch_ctxlens_off_ = 0, df_batch_posbases_off_ = 0;
  size_t compact_batch_k_off_ = 0, compact_batch_v_off_ = 0;
  std::vector<CachedGraphEntry> graph_cache_;
  uint64_t graph_lru_clock_ = 0;
  GpuBuf solospec_slab_{};
  GpuBuf solospec_tf_slab_{};
  GpuBuf ss_tf_scratch_{};
  struct TeacherCaptureCtx {
    std::vector<int32_t> tap_layers{};
    std::vector<int32_t> tap_index{};
  };
  const TeacherCaptureCtx* tc_active_ = nullptr;
  GpuBuf tc_tap_buf_{};
  DevTailFusion dev_tf_{};
  std::vector<DevLoraLayer> solospec_dev_layers_;
  GpuBuf runtime_lora_slab_{};
  std::vector<RuntimeDevLoraLayer> runtime_lora_dev_layers_;

  // DFlash-2 state
  DevMatrix df_fc_{};
  uint64_t df_hidden_norm_ = 0, df_final_norm_ = 0;
  std::vector<DevDFlash2Layer> df_layers_;
  std::vector<int32_t> df_tap_index_;
  GpuBuf df_tap_buf_{}, df_tap_compact_buf_{}, df_layer_kptrs_buf_{}, df_layer_vptrs_buf_{}, df_scratch_buf_{};
  DFlash2ScratchOffsets df_sc_{};
  int32_t df_swa_ring_cap_ = 0;
  size_t df_kv_layer_bytes_ = 0;
  bool df_has_selector_ = false;
  DevMatrix df_sel_hproj_dev_{};
  GpuBuf df_sel_pred_dev_{}, df_sel_succ_dev_{};
  std::vector<uint16_t> df_sel_pred_bf16_, df_sel_succ_bf16_;
  FullKvPoolGeom full_lo_geom_{};
  FullKvPoolGeom full_hi_geom_{};
  int32_t swa_ring_cap_ = 0;
  size_t kv_row_bytes_ = 0;
  size_t tq4_kv_row_bytes_ = 0;
  size_t f16_kv_row_bytes_ = 0;
  size_t swa_kv_row_bytes_ = 0;
  size_t swa_kv_layer_bytes_ = 0;
  size_t full_kv_layer_bytes_ = 0;
  size_t full_kv_page_tokens_ = 16;
  size_t full_kv_page_bytes_ = 0;
  size_t full_kv_pages_ = 0;
  size_t full_kv_band_pages_ = 256;
  bool exl3_kernels_ready_ = false;
  bool exl3i8_kernels_ready_ = false;
  bool exl3_cb12i8_kernels_ready_ = false;
  bool fitq2_kernels_ready_ = false;
  GpuBuf exl3_cb_buf_{}, exl3_scratch_buf_{}, vram_stage_buf_{};
  size_t exl3_x_rot_f32_off_ = 0;
  size_t exl3_x_rot_f32_1_off_ = 0;
  size_t exl3_x_rot_f16_off_ = 0;
  size_t exl3_x_rot_f16_1_off_ = 0;
  size_t exl3i8_x_q8_off_ = 0;
  size_t exl3i8_x_q8_1_off_ = 0;
  size_t exl3i8_x_d_off_ = 0;
  size_t exl3i8_x_d_1_off_ = 0;
  size_t exl3_y_rot_f32_1_off_ = 0;
  size_t exl3_y_rot_f32_off_ = 0;
  bool loop_kernels_ready_ = false;
  bool loop_sidecar_loaded_ = false;
  int32_t loop_start_ = 0, loop_end_ = 0, loop_passes_ = 1, loop_rank_ = 0;
  int32_t n_kv_visits_ = 0;
  std::vector<MuseLoopVisitSpec> visits_;
  std::vector<DevLoopLayer> dev_loop_layers_;
  GpuBuf loop_weight_slab_{}, loop_scratch_buf_{};
  size_t loop_prelude_off_ = 0, loop_state_a_off_ = 0, loop_state_b_off_ = 0;
  size_t loop_msgs_off_ = 0, loop_cat_off_ = 0, loop_z_off_ = 0, loop_ctrl_x_off_ = 0;

#else
  // -------------------------------------------------------------------------
  // Clean-room C++20 host reference implementation (macOS / Linux host tests)
  // -------------------------------------------------------------------------
  struct MuseSlotState {
    int32_t pos = 0;
    int32_t max_written_pos = 0;
    int32_t swa_from = 0;  // where its sliding rows begin; above 0 after a clone, which copies one window
    uint64_t kv_generation = 1;
    bool in_use = false;
    bool touched = false;
    std::chrono::steady_clock::time_point last_used{};
    uint64_t last_used_seq = 0;
    std::vector<int32_t> cached_tokens;
    std::vector<std::vector<float>> host_k;  // [n_layers][cap * n_kv * head_dim]
    std::vector<std::vector<float>> host_v;
    std::vector<float> host_ss_last_tap;     // [K * D] when tail_fusion SoloSpec loaded
    int32_t last_lv_tap_row_off = -1;
  };

  void alloc_runtime_state_host() {
    slots_.clear();
    slots_.resize(static_cast<size_t>(opts_.max_slots));
    const int32_t swa_min_cap = arch_.sliding_window + opts_.max_batch;
    const int32_t swa_target = (opts_.swa_ring_cap > 0) ? opts_.swa_ring_cap : swa_min_cap;
    host_swa_ring_cap_ = (n_swa_layers_ > 0 && arch_.sliding_window > 0)
                             ? std::max<int32_t>(swa_min_cap, swa_target)
                             : 0;
    const size_t kvdim = static_cast<size_t>(arch_.n_kv_heads) * arch_.head_dim;
    for (auto& s : slots_) {
      s.host_k.resize(static_cast<size_t>(arch_.n_layers));
      s.host_v.resize(static_cast<size_t>(arch_.n_layers));
      for (int32_t l = 0; l < arch_.n_layers; ++l) {
        const size_t cap = arch_.is_sliding[static_cast<size_t>(l)]
                               ? static_cast<size_t>(host_swa_ring_cap_)
                               : static_cast<size_t>(opts_.max_ctx);
        s.host_k[static_cast<size_t>(l)].assign(cap * kvdim, 0.0f);
        s.host_v[static_cast<size_t>(l)].assign(cap * kvdim, 0.0f);
      }
    }
  }

  static void host_rmsnorm(const float* x, const float* w, bool centered, float* y, int32_t D, float eps) {
    float ss = 0.0f;
    for (int32_t i = 0; i < D; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
    for (int32_t i = 0; i < D; ++i) {
      const float mult = w ? (centered ? (1.0f + w[i]) : w[i]) : 1.0f;
      y[i] = x[i] * inv * mult;
    }
  }

  static void host_matvec(const MuseTensorView& tv, const float* x, float* y, int32_t M) {
    const int32_t N = static_cast<int32_t>(tv.rows());
    const int32_t K = static_cast<int32_t>(tv.cols());
    std::vector<float> wrow(static_cast<size_t>(K));
    for (int32_t n = 0; n < N; ++n) {
      read_tensor_row_f32(tv, static_cast<size_t>(n), wrow.data(), static_cast<size_t>(K));
      for (int32_t m = 0; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * K;
        float acc = 0.0f;
        for (int32_t k = 0; k < K; ++k) acc += wrow[static_cast<size_t>(k)] * xm[k];
        y[static_cast<size_t>(m) * N + n] = acc;
      }
    }
  }

  bool forward_single_slot_chunk(
      int32_t slot_id,
      std::span<const int32_t> tokens,
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_last_logits,
      std::string& err,
      bool advance_pos = true,
      std::vector<float>* out_all_logits = nullptr) {
    (void)err;
    auto& s = slots_[static_cast<size_t>(slot_id)];
    const int32_t M = static_cast<int32_t>(tokens.size());
    const int32_t D = arch_.dim;
    const int32_t H = arch_.intermediate_size;
    const int32_t nh = arch_.n_heads;
    const int32_t nkv = arch_.n_kv_heads;
    const int32_t hd = arch_.head_dim;
    const int32_t G = nh / nkv;
    const int32_t pos0 = s.pos;

    std::vector<float> h(static_cast<size_t>(M) * D);
    for (int32_t m = 0; m < M; ++m) {
      float* hm = h.data() + static_cast<size_t>(m) * D;
      read_tensor_row_f32(host_weights_.embed_tokens, static_cast<size_t>(tokens[static_cast<size_t>(m)]),
                          hm, static_cast<size_t>(D));
      host_rmsnorm(hm, nullptr, false, hm, D, arch_.rms_norm_eps);
    }

    std::vector<float> wn(static_cast<size_t>(D)), xn(static_cast<size_t>(M) * D);
    std::vector<float> Q(static_cast<size_t>(M) * nh * hd), Gate(static_cast<size_t>(M) * nh * hd);
    std::vector<float> K(static_cast<size_t>(M) * nkv * hd), V(static_cast<size_t>(M) * nkv * hd);
    std::vector<float> aout(static_cast<size_t>(M) * nh * hd), delta(static_cast<size_t>(M) * D);
    std::vector<float> mg(static_cast<size_t>(M) * H), mu(static_cast<size_t>(M) * H);

    for (int32_t l = 0; l < arch_.n_layers; ++l) {
      const auto& L = host_weights_.layers[static_cast<size_t>(l)];
      const bool swa = arch_.is_sliding[static_cast<size_t>(l)];
      const int32_t swa_win = swa ? arch_.sliding_window : 0;
      const float theta = arch_.layer_rope_theta[static_cast<size_t>(l)];

      read_tensor_row_f32(L.input_layernorm, 0, wn.data(), static_cast<size_t>(D));
      for (int32_t m = 0; m < M; ++m) {
        host_rmsnorm(h.data() + static_cast<size_t>(m) * D, wn.data(), true,
                     xn.data() + static_cast<size_t>(m) * D, D, arch_.rms_norm_eps);
      }

      host_matvec(L.q_proj, xn.data(), Q.data(), M);
      host_matvec(L.gate_proj, xn.data(), Gate.data(), M);
      host_matvec(L.k_proj, xn.data(), K.data(), M);
      host_matvec(L.v_proj, xn.data(), V.data(), M);
      if (runtime_lora_loaded_) {
        apply_runtime_lora_sites_host(l, MuseRuntimeLoraProj::Q, xn.data(), Q.data(), M, D, nh * hd);
        apply_runtime_lora_sites_host(l, MuseRuntimeLoraProj::AttnGate, xn.data(), Gate.data(), M, D, nh * hd);
        apply_runtime_lora_sites_host(l, MuseRuntimeLoraProj::K, xn.data(), K.data(), M, D, nkv * hd);
        apply_runtime_lora_sites_host(l, MuseRuntimeLoraProj::V, xn.data(), V.data(), M, D, nkv * hd);
      }

      auto& kc = s.host_k[static_cast<size_t>(l)];
      auto& vc = s.host_v[static_cast<size_t>(l)];
      const int32_t half_hd = hd / 2;
      for (int32_t m = 0; m < M; ++m) {
        const int32_t pos = pos0 + m;
        for (int32_t qh = 0; qh < nh; ++qh) {
          float* qv = Q.data() + (static_cast<size_t>(m) * nh + qh) * hd;
          host_rmsnorm(qv, nullptr, false, qv, hd, arch_.rms_norm_eps);
          for (int32_t d = 0; d < hd; ++d) qv[d] *= arch_.qk_scale_factor;
          if (theta > 0.0f) {
            for (int32_t d = 0; d < half_hd; ++d) {
              const float freq = static_cast<float>(pos) * std::pow(theta, -static_cast<float>(2 * d) / hd);
              const float c = std::cos(freq), sn = std::sin(freq);
              const float r0 = qv[d] * c - qv[d + half_hd] * sn;
              const float r1 = qv[d + half_hd] * c + qv[d] * sn;
              qv[d] = r0;
              qv[d + half_hd] = r1;
            }
          }
        }
        const int32_t swa_rc = swa ? host_swa_ring_cap_ : 0;
        const int32_t wpos = swa ? (pos % swa_rc) : pos;
        for (int32_t kh = 0; kh < nkv; ++kh) {
          float* kv = K.data() + (static_cast<size_t>(m) * nkv + kh) * hd;
          host_rmsnorm(kv, nullptr, false, kv, hd, arch_.rms_norm_eps);
          if (theta > 0.0f) {
            for (int32_t d = 0; d < half_hd; ++d) {
              const float freq = static_cast<float>(pos) * std::pow(theta, -static_cast<float>(2 * d) / hd);
              const float c = std::cos(freq), sn = std::sin(freq);
              const float r0 = kv[d] * c - kv[d + half_hd] * sn;
              const float r1 = kv[d + half_hd] * c + kv[d] * sn;
              kv[d] = r0;
              kv[d + half_hd] = r1;
            }
          }
          const size_t koff = (static_cast<size_t>(wpos) * nkv + kh) * hd;
          float* k_dst = kc.data() + koff;
          float* v_dst = vc.data() + koff;
          std::memcpy(k_dst, kv, static_cast<size_t>(hd) * sizeof(float));
          std::memcpy(v_dst, V.data() + (static_cast<size_t>(m) * nkv + kh) * hd,
                      static_cast<size_t>(hd) * sizeof(float));
          host_kv_roundtrip_if_tq4(l, k_dst, v_dst, hd);
        }

        const int32_t t_end = pos + 1;
        const int32_t t_start = (swa && t_end > swa_win) ? (t_end - swa_win) : 0;
        const float sc = 1.0f / std::sqrt(static_cast<float>(hd));
        for (int32_t qh = 0; qh < nh; ++qh) {
          const int32_t kh = qh / G;
          const float* qv = Q.data() + (static_cast<size_t>(m) * nh + qh) * hd;
          const float* gv = Gate.data() + (static_cast<size_t>(m) * nh + qh) * hd;
          float* ov = aout.data() + (static_cast<size_t>(m) * nh + qh) * hd;
          std::fill(ov, ov + hd, 0.0f);
          std::vector<float> scores(static_cast<size_t>(t_end - t_start));
          float mx = -1e30f;
          for (int32_t t = t_start; t < t_end; ++t) {
            const int32_t st = swa ? (t % swa_rc) : t;
            const float* kt = kc.data() + (static_cast<size_t>(st) * nkv + kh) * hd;
            float dot = 0.0f;
            for (int32_t d = 0; d < hd; ++d) dot += qv[d] * kt[d];
            scores[static_cast<size_t>(t - t_start)] = dot * sc;
            mx = std::max(mx, dot * sc);
          }
          float sm = 0.0f;
          for (auto& v : scores) { v = std::exp(v - mx); sm += v; }
          for (int32_t t = t_start; t < t_end; ++t) {
            const float p = scores[static_cast<size_t>(t - t_start)] / sm;
            const int32_t st = swa ? (t % swa_rc) : t;
            const float* vt = vc.data() + (static_cast<size_t>(st) * nkv + kh) * hd;
            for (int32_t d = 0; d < hd; ++d) ov[d] += p * vt[d];
          }
          for (int32_t d = 0; d < hd; ++d) ov[d] *= (1.0f / (1.0f + std::exp(-gv[d])));
        }
      }

      host_matvec(L.o_proj, aout.data(), delta.data(), M);
      if (runtime_lora_loaded_) {
        apply_runtime_lora_sites_host(l, MuseRuntimeLoraProj::O, aout.data(), delta.data(), M, nh * hd, D);
      }
      read_tensor_row_f32(L.post_attention_layernorm, 0, wn.data(), static_cast<size_t>(D));
      for (int32_t m = 0; m < M; ++m) {
        std::vector<float> pn(static_cast<size_t>(D));
        host_rmsnorm(delta.data() + static_cast<size_t>(m) * D, wn.data(), true, pn.data(), D, arch_.post_norm_eps);
        for (int32_t c = 0; c < D; ++c) h[static_cast<size_t>(m) * D + c] += pn[static_cast<size_t>(c)];
      }

      read_tensor_row_f32(L.pre_feedforward_layernorm, 0, wn.data(), static_cast<size_t>(D));
      for (int32_t m = 0; m < M; ++m) {
        host_rmsnorm(h.data() + static_cast<size_t>(m) * D, wn.data(), true,
                     xn.data() + static_cast<size_t>(m) * D, D, arch_.rms_norm_eps);
      }
      host_matvec(L.mlp_gate_proj, xn.data(), mg.data(), M);
      host_matvec(L.mlp_up_proj, xn.data(), mu.data(), M);
      if (runtime_lora_loaded_) {
        apply_runtime_lora_sites_host(l, MuseRuntimeLoraProj::MlpGate, xn.data(), mg.data(), M, D, H);
        apply_runtime_lora_sites_host(l, MuseRuntimeLoraProj::MlpUp, xn.data(), mu.data(), M, D, H);
      }
      for (size_t i = 0; i < mg.size(); ++i) mg[i] = (mg[i] / (1.0f + std::exp(-mg[i]))) * mu[i];
      host_matvec(L.mlp_down_proj, mg.data(), delta.data(), M);
      if (runtime_lora_loaded_) {
        apply_runtime_lora_sites_host(l, MuseRuntimeLoraProj::MlpDown, mg.data(), delta.data(), M, H, D);
      }
      read_tensor_row_f32(L.post_feedforward_layernorm, 0, wn.data(), static_cast<size_t>(D));
      for (int32_t m = 0; m < M; ++m) {
        std::vector<float> pn(static_cast<size_t>(D));
        host_rmsnorm(delta.data() + static_cast<size_t>(m) * D, wn.data(), true, pn.data(), D, arch_.post_norm_eps);
        for (int32_t c = 0; c < D; ++c) h[static_cast<size_t>(m) * D + c] += pn[static_cast<size_t>(c)];
      }
      if (solospec_tail_fusion_loaded_ && static_cast<size_t>(l) < ss_tap_index_.size()) {
        const int32_t ti = ss_tap_index_[static_cast<size_t>(l)];
        if (ti >= 0) {
          if (advance_pos) {
            std::memcpy(s.host_ss_last_tap.data() + static_cast<size_t>(ti) * static_cast<size_t>(D),
                        h.data() + static_cast<size_t>(M - 1) * static_cast<size_t>(D),
                        static_cast<size_t>(D) * sizeof(float));
          } else {
            const size_t in_d = static_cast<size_t>(solospec_adapter_.tail_fusion.in_dim());
            if (host_ss_tap_scratch_.size() != static_cast<size_t>(M) * in_d) {
              host_ss_tap_scratch_.assign(static_cast<size_t>(M) * in_d, 0.0f);
            }
            for (int32_t m = 0; m < M; ++m) {
              std::memcpy(host_ss_tap_scratch_.data() + static_cast<size_t>(m) * in_d + static_cast<size_t>(ti) * D,
                          h.data() + static_cast<size_t>(m) * static_cast<size_t>(D),
                          static_cast<size_t>(D) * sizeof(float));
            }
          }
        }
      }
    }

    if (advance_pos) {
      s.pos += M;
      s.max_written_pos = std::max(s.max_written_pos, s.pos);
    } else {
      s.max_written_pos = std::max(s.max_written_pos, pos0 + M);
    }
    out_argmax.resize(static_cast<size_t>(n_logit_rows));
    if (n_logit_rows > 0) {
      read_tensor_row_f32(host_weights_.final_norm, 0, wn.data(), static_cast<size_t>(D));
      std::vector<float> fh(static_cast<size_t>(n_logit_rows) * D);
      for (int32_t r = 0; r < n_logit_rows; ++r) {
        const int32_t src_m = M - n_logit_rows + r;
        host_rmsnorm(h.data() + static_cast<size_t>(src_m) * D, wn.data(), false,
                     fh.data() + static_cast<size_t>(r) * D, D, arch_.rms_norm_eps);
      }
      std::vector<float> logits(static_cast<size_t>(n_logit_rows) * arch_.vocab_size);
      host_matvec(host_weights_.lm_head, fh.data(), logits.data(), n_logit_rows);
      for (float& x : logits) {
        x *= arch_.output_multiplier;
        if (arch_.final_logit_softcapping > 0.0f) {
          x = arch_.final_logit_softcapping * std::tanh(x / arch_.final_logit_softcapping);
        }
      }
      for (int32_t r = 0; r < n_logit_rows; ++r) {
        const float* row = logits.data() + static_cast<size_t>(r) * arch_.vocab_size;
        int32_t best = 0;
        for (int32_t v = 1; v < arch_.vocab_size; ++v) if (row[v] > row[best]) best = v;
        out_argmax[static_cast<size_t>(r)] = best;
      }
      if (out_all_logits) {
        *out_all_logits = std::move(logits);
      } else if (out_last_logits) {
        out_last_logits->assign(logits.end() - arch_.vocab_size, logits.end());
      }
    }
    return true;
  }

  bool forward_decode_slots_impl(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> tokens,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_all_logits,
      std::string& err, bool /*resume_sampled*/) {
    const int32_t B = static_cast<int32_t>(slot_ids.size());
    out_argmax.resize(static_cast<size_t>(B));
    if (out_all_logits) out_all_logits->clear();
    for (int32_t b = 0; b < B; ++b) {
      int32_t nt = 0;
      std::vector<float> lg;
      const int32_t one[1] = {tokens[static_cast<size_t>(b)]};
      if (!prefill_slot(slot_ids[static_cast<size_t>(b)], one, nt, out_all_logits ? &lg : nullptr, err)) {
        return false;
      }
      out_argmax[static_cast<size_t>(b)] = nt;
      if (out_all_logits) out_all_logits->insert(out_all_logits->end(), lg.begin(), lg.end());
    }
    return true;
  }

  bool forward_host_unified(
      int32_t slot_id,
      int32_t base_pos,
      int32_t M,
      const std::vector<float>& init_h,
      const std::vector<int32_t>& rope_pos,
      const std::vector<int32_t>& kv_write_pos,
      const std::vector<uint32_t>* ancestry_mask,
      bool is_bidir,
      std::span<const int32_t> active_layers,
      bool apply_lora,
      std::vector<float>& out_logits,
      std::vector<float>* out_hidden,
      std::string& err,
      int32_t lora_start_row = 0,
      bool capture_ss_tap = false,
      const float* host_tf_fused_ctx = nullptr) {
    auto& s = slots_[static_cast<size_t>(slot_id)];
    const int32_t D = arch_.dim;
    const int32_t H = arch_.intermediate_size;
    const int32_t nh = arch_.n_heads;
    const int32_t nkv = arch_.n_kv_heads;
    const int32_t hd = arch_.head_dim;
    const int32_t G = nh / nkv;
    const int32_t half_hd = hd / 2;
    if (capture_ss_tap && solospec_tail_fusion_loaded_) {
      host_ss_tap_scratch_.assign(
          static_cast<size_t>(M) * static_cast<size_t>(solospec_adapter_.tail_fusion.in_dim()), 0.0f);
    }

    std::vector<float> h = init_h;
    std::vector<float> wn(static_cast<size_t>(D)), xn(static_cast<size_t>(M) * D);
    std::vector<float> Q(static_cast<size_t>(M) * nh * hd), Gate(static_cast<size_t>(M) * nh * hd);
    std::vector<float> K(static_cast<size_t>(M) * nkv * hd), V(static_cast<size_t>(M) * nkv * hd);
    std::vector<float> aout(static_cast<size_t>(M) * nh * hd), delta(static_cast<size_t>(M) * D);
    std::vector<float> mg(static_cast<size_t>(M) * H), mu(static_cast<size_t>(M) * H);

    for (size_t li = 0; li < active_layers.size(); ++li) {
      const int32_t l = active_layers[li];
      if (is_bidir && solospec_tail_fusion_loaded_) {
        const auto& tf = solospec_adapter_.tail_fusion;
        if (tf.has_bridge() && static_cast<int32_t>(li) == tf.bridge_layer_idx) {
          tf.apply_bridge_host(h.data(), M);
        }
        if (tf.has_layer_mix() && li > 0 && static_cast<int32_t>(li) < tf.num_draft_layers &&
            host_tf_fused_ctx != nullptr) {
          tf.apply_layer_mix_host(static_cast<int32_t>(li), host_tf_fused_ctx, h.data(), M);
        }
      }
      const auto& L = host_weights_.layers[static_cast<size_t>(l)];
      const bool swa = arch_.is_sliding[static_cast<size_t>(l)];
      const int32_t swa_win = swa ? arch_.sliding_window : 0;
      const int32_t swa_rc = swa ? host_swa_ring_cap_ : 0;
      const float theta = arch_.layer_rope_theta[static_cast<size_t>(l)];

      read_tensor_row_f32(L.input_layernorm, 0, wn.data(), static_cast<size_t>(D));
      for (int32_t m = 0; m < M; ++m) {
        host_rmsnorm(h.data() + static_cast<size_t>(m) * D, wn.data(), true,
                     xn.data() + static_cast<size_t>(m) * D, D, arch_.rms_norm_eps);
      }

      host_matvec(L.q_proj, xn.data(), Q.data(), M);
      host_matvec(L.gate_proj, xn.data(), Gate.data(), M);
      host_matvec(L.k_proj, xn.data(), K.data(), M);
      host_matvec(L.v_proj, xn.data(), V.data(), M);
      if (runtime_lora_loaded_) {
        apply_runtime_lora_sites_host(l, MuseRuntimeLoraProj::Q, xn.data(), Q.data(), M, D, nh * hd);
        apply_runtime_lora_sites_host(l, MuseRuntimeLoraProj::AttnGate, xn.data(), Gate.data(), M, D, nh * hd);
        apply_runtime_lora_sites_host(l, MuseRuntimeLoraProj::K, xn.data(), K.data(), M, D, nkv * hd);
        apply_runtime_lora_sites_host(l, MuseRuntimeLoraProj::V, xn.data(), V.data(), M, D, nkv * hd);
      }

      if (apply_lora && lora_start_row < M) {
        const int32_t m_lora = M - lora_start_row;
        auto maybe_lora = [&](solospec::LoraTargetProj proj, float* y_dst, int32_t out_d) -> bool {
          if (const auto* site = solospec_adapter_.find_site(l, proj)) {
            if (!solospec::apply_lora_host(
                    xn.data() + static_cast<size_t>(lora_start_row) * D,
                    y_dst + static_cast<size_t>(lora_start_row) * out_d,
                    m_lora, D, out_d, *site)) {
              err = "Host SoloSpec apply_lora_host failed";
              return false;
            }
          }
          return true;
        };
        if (!maybe_lora(solospec::LoraTargetProj::Q, Q.data(), nh * hd) ||
            !maybe_lora(solospec::LoraTargetProj::Gate, Gate.data(), nh * hd) ||
            !maybe_lora(solospec::LoraTargetProj::K, K.data(), nkv * hd) ||
            !maybe_lora(solospec::LoraTargetProj::V, V.data(), nkv * hd)) {
          return false;
        }
      }

      auto& kc = s.host_k[static_cast<size_t>(l)];
      auto& vc = s.host_v[static_cast<size_t>(l)];
      for (int32_t m = 0; m < M; ++m) {
        const int32_t rpos = rope_pos[static_cast<size_t>(m)];
        const int32_t wpos_abs = kv_write_pos[static_cast<size_t>(m)];
        for (int32_t qh = 0; qh < nh; ++qh) {
          float* qv = Q.data() + (static_cast<size_t>(m) * nh + qh) * hd;
          host_rmsnorm(qv, nullptr, false, qv, hd, arch_.rms_norm_eps);
          for (int32_t d = 0; d < hd; ++d) qv[d] *= arch_.qk_scale_factor;
          if (theta > 0.0f) {
            for (int32_t d = 0; d < half_hd; ++d) {
              const float freq = static_cast<float>(rpos) * std::pow(theta, -static_cast<float>(2 * d) / hd);
              const float c = std::cos(freq), sn = std::sin(freq);
              const float r0 = qv[d] * c - qv[d + half_hd] * sn;
              const float r1 = qv[d + half_hd] * c + qv[d] * sn;
              qv[d] = r0;
              qv[d + half_hd] = r1;
            }
          }
        }
        const int32_t wpos = swa ? (wpos_abs % swa_rc) : wpos_abs;
        for (int32_t kh = 0; kh < nkv; ++kh) {
          float* kv = K.data() + (static_cast<size_t>(m) * nkv + kh) * hd;
          host_rmsnorm(kv, nullptr, false, kv, hd, arch_.rms_norm_eps);
          if (theta > 0.0f) {
            for (int32_t d = 0; d < half_hd; ++d) {
              const float freq = static_cast<float>(rpos) * std::pow(theta, -static_cast<float>(2 * d) / hd);
              const float c = std::cos(freq), sn = std::sin(freq);
              const float r0 = kv[d] * c - kv[d + half_hd] * sn;
              const float r1 = kv[d + half_hd] * c + kv[d] * sn;
              kv[d] = r0;
              kv[d + half_hd] = r1;
            }
          }
          const size_t koff = (static_cast<size_t>(wpos) * nkv + kh) * hd;
          float* k_dst = kc.data() + koff;
          float* v_dst = vc.data() + koff;
          std::memcpy(k_dst, kv, static_cast<size_t>(hd) * sizeof(float));
          std::memcpy(v_dst, V.data() + (static_cast<size_t>(m) * nkv + kh) * hd,
                      static_cast<size_t>(hd) * sizeof(float));
          host_kv_roundtrip_if_tq4(l, k_dst, v_dst, hd);
        }
      }

      const float sc = 1.0f / std::sqrt(static_cast<float>(hd));
      for (int32_t m = 0; m < M; ++m) {
        const int32_t q_lpos = rope_pos[static_cast<size_t>(m)];
        const int32_t t_start =
            (swa && (q_lpos + 1) > swa_win) ? std::min(base_pos, std::max(0, q_lpos + 1 - swa_win)) : 0;
        std::vector<int32_t> key_slots;
        key_slots.reserve(static_cast<size_t>(std::max(0, base_pos - t_start) + M));
        for (int32_t t = t_start; t < base_pos; ++t) {
          key_slots.push_back(swa ? (t % swa_rc) : t);
        }
        const uint32_t mask_m = (ancestry_mask && static_cast<size_t>(m) < ancestry_mask->size())
                                    ? (*ancestry_mask)[static_cast<size_t>(m)]
                                    : 0u;
        for (int32_t j = 0; j < M; ++j) {
          bool vis = is_bidir ? true : (ancestry_mask ? ((mask_m & (1u << j)) != 0u) : (j <= m));
          if (vis && swa && !is_bidir) {
            if ((q_lpos - rope_pos[static_cast<size_t>(j)]) >= swa_win) vis = false;
          }
          if (vis) {
            const int32_t wabs = kv_write_pos[static_cast<size_t>(j)];
            key_slots.push_back(swa ? (wabs % swa_rc) : wabs);
          }
        }
        for (int32_t qh = 0; qh < nh; ++qh) {
          const int32_t kh = qh / G;
          const float* qv = Q.data() + (static_cast<size_t>(m) * nh + qh) * hd;
          const float* gv = Gate.data() + (static_cast<size_t>(m) * nh + qh) * hd;
          float* ov = aout.data() + (static_cast<size_t>(m) * nh + qh) * hd;
          std::fill(ov, ov + hd, 0.0f);
          std::vector<float> scores(key_slots.size());
          float mx = -1e30f;
          for (size_t idx = 0; idx < key_slots.size(); ++idx) {
            const float* kt = kc.data() + (static_cast<size_t>(key_slots[idx]) * nkv + kh) * hd;
            float dot = 0.0f;
            for (int32_t d = 0; d < hd; ++d) dot += qv[d] * kt[d];
            scores[idx] = dot * sc;
            mx = std::max(mx, scores[idx]);
          }
          float sm = 0.0f;
          for (auto& v : scores) { v = std::exp(v - mx); sm += v; }
          for (size_t idx = 0; idx < key_slots.size(); ++idx) {
            const float p = (sm > 0.0f) ? (scores[idx] / sm) : 0.0f;
            const float* vt = vc.data() + (static_cast<size_t>(key_slots[idx]) * nkv + kh) * hd;
            for (int32_t d = 0; d < hd; ++d) ov[d] += p * vt[d];
          }
          for (int32_t d = 0; d < hd; ++d) ov[d] *= (1.0f / (1.0f + std::exp(-gv[d])));
        }
      }

      host_matvec(L.o_proj, aout.data(), delta.data(), M);
      if (runtime_lora_loaded_) {
        apply_runtime_lora_sites_host(l, MuseRuntimeLoraProj::O, aout.data(), delta.data(), M, nh * hd, D);
      }
      if (apply_lora && lora_start_row < M) {
        const int32_t m_lora = M - lora_start_row;
        if (const auto* site = solospec_adapter_.find_site(l, solospec::LoraTargetProj::O)) {
          if (!solospec::apply_lora_host(
                  aout.data() + static_cast<size_t>(lora_start_row) * (nh * hd),
                  delta.data() + static_cast<size_t>(lora_start_row) * D,
                  m_lora, nh * hd, D, *site)) {
            err = "Host SoloSpec apply_lora_host(O) failed";
            return false;
          }
        }
      }
      read_tensor_row_f32(L.post_attention_layernorm, 0, wn.data(), static_cast<size_t>(D));
      for (int32_t m = 0; m < M; ++m) {
        std::vector<float> pn(static_cast<size_t>(D));
        host_rmsnorm(delta.data() + static_cast<size_t>(m) * D, wn.data(), true, pn.data(), D, arch_.post_norm_eps);
        for (int32_t c = 0; c < D; ++c) h[static_cast<size_t>(m) * D + c] += pn[static_cast<size_t>(c)];
      }

      read_tensor_row_f32(L.pre_feedforward_layernorm, 0, wn.data(), static_cast<size_t>(D));
      for (int32_t m = 0; m < M; ++m) {
        host_rmsnorm(h.data() + static_cast<size_t>(m) * D, wn.data(), true,
                     xn.data() + static_cast<size_t>(m) * D, D, arch_.rms_norm_eps);
      }
      host_matvec(L.mlp_gate_proj, xn.data(), mg.data(), M);
      host_matvec(L.mlp_up_proj, xn.data(), mu.data(), M);
      if (runtime_lora_loaded_) {
        apply_runtime_lora_sites_host(l, MuseRuntimeLoraProj::MlpGate, xn.data(), mg.data(), M, D, H);
        apply_runtime_lora_sites_host(l, MuseRuntimeLoraProj::MlpUp, xn.data(), mu.data(), M, D, H);
      }
      if (apply_lora && lora_start_row < M) {
        const int32_t m_lora = M - lora_start_row;
        if (const auto* site = solospec_adapter_.find_site(l, solospec::LoraTargetProj::FfnGate)) {
          if (!solospec::apply_lora_host(
                  xn.data() + static_cast<size_t>(lora_start_row) * D,
                  mg.data() + static_cast<size_t>(lora_start_row) * H,
                  m_lora, D, H, *site)) {
            err = "Host SoloSpec apply_lora_host(FfnGate) failed";
            return false;
          }
        }
        if (const auto* site = solospec_adapter_.find_site(l, solospec::LoraTargetProj::FfnUp)) {
          if (!solospec::apply_lora_host(
                  xn.data() + static_cast<size_t>(lora_start_row) * D,
                  mu.data() + static_cast<size_t>(lora_start_row) * H,
                  m_lora, D, H, *site)) {
            err = "Host SoloSpec apply_lora_host(FfnUp) failed";
            return false;
          }
        }
      }
      for (size_t i = 0; i < mg.size(); ++i) mg[i] = (mg[i] / (1.0f + std::exp(-mg[i]))) * mu[i];
      host_matvec(L.mlp_down_proj, mg.data(), delta.data(), M);
      if (runtime_lora_loaded_) {
        apply_runtime_lora_sites_host(l, MuseRuntimeLoraProj::MlpDown, mg.data(), delta.data(), M, H, D);
      }
      if (apply_lora && lora_start_row < M) {
        const int32_t m_lora = M - lora_start_row;
        if (const auto* site = solospec_adapter_.find_site(l, solospec::LoraTargetProj::FfnDown)) {
          if (!solospec::apply_lora_host(
                  mg.data() + static_cast<size_t>(lora_start_row) * H,
                  delta.data() + static_cast<size_t>(lora_start_row) * D,
                  m_lora, H, D, *site)) {
            err = "Host SoloSpec apply_lora_host(FfnDown) failed";
            return false;
          }
        }
      }
      read_tensor_row_f32(L.post_feedforward_layernorm, 0, wn.data(), static_cast<size_t>(D));
      for (int32_t m = 0; m < M; ++m) {
        std::vector<float> pn(static_cast<size_t>(D));
        host_rmsnorm(delta.data() + static_cast<size_t>(m) * D, wn.data(), true, pn.data(), D, arch_.post_norm_eps);
        for (int32_t c = 0; c < D; ++c) h[static_cast<size_t>(m) * D + c] += pn[static_cast<size_t>(c)];
      }
      if (capture_ss_tap && solospec_tail_fusion_loaded_ && static_cast<size_t>(l) < ss_tap_index_.size()) {
        const int32_t ti = ss_tap_index_[static_cast<size_t>(l)];
        if (ti >= 0) {
          const size_t in_d = static_cast<size_t>(solospec_adapter_.tail_fusion.in_dim());
          for (int32_t m = 0; m < M; ++m) {
            std::memcpy(host_ss_tap_scratch_.data() + static_cast<size_t>(m) * in_d + static_cast<size_t>(ti) * D,
                        h.data() + static_cast<size_t>(m) * D,
                        static_cast<size_t>(D) * sizeof(float));
          }
        }
      }
    }

    s.max_written_pos = std::max(s.max_written_pos, base_pos + M);
    read_tensor_row_f32(host_weights_.final_norm, 0, wn.data(), static_cast<size_t>(D));
    std::vector<float> fh(static_cast<size_t>(M) * D);
    for (int32_t m = 0; m < M; ++m) {
      host_rmsnorm(h.data() + static_cast<size_t>(m) * D, wn.data(), false,
                   fh.data() + static_cast<size_t>(m) * D, D, arch_.rms_norm_eps);
    }
    if (out_hidden) *out_hidden = fh;

    out_logits.resize(static_cast<size_t>(M) * arch_.vocab_size);
    host_matvec(host_weights_.lm_head, fh.data(), out_logits.data(), M);
    for (float& x : out_logits) {
      x *= arch_.output_multiplier;
      if (arch_.final_logit_softcapping > 0.0f) {
        x = arch_.final_logit_softcapping * std::tanh(x / arch_.final_logit_softcapping);
      }
    }
    return true;
  }

  bool forward_solospec_draft_impl(
      int32_t slot_id,
      int32_t pending_tok,
      int32_t committed_count,
      const solospec::SoloSpecCarryState* carry,
      std::vector<float>* out_logits,
      SparseLogitsBatch* out_sparse,
      std::vector<float>* out_hidden,
      std::string& err) {
    if (out_sparse) out_sparse->clear();
    if (!out_logits) {
      err = "MuseGlimmerEngine: host draft logits output is null";
      return false;
    }
    const auto& s = slots_[static_cast<size_t>(slot_id)];
    const int32_t B = solospec_adapter_.config.block_size;
    const int32_t mask_id = solospec_adapter_.config.mask_token_id;
    const int32_t D = arch_.dim;
    const int32_t base_pos = s.pos;

    std::vector<int32_t> rpos(static_cast<size_t>(B));
    std::vector<int32_t> wpos(static_cast<size_t>(B));
    for (int32_t j = 0; j < B; ++j) {
      rpos[static_cast<size_t>(j)] = base_pos + j;
      wpos[static_cast<size_t>(j)] = base_pos + j;
    }

    auto run_one_host_draft = [&](const solospec::SoloSpecCarryState* cur_carry,
                                  int32_t cur_committed,
                                  std::vector<float>* cur_hidden) -> bool {
      std::vector<float> init_h(static_cast<size_t>(B) * D, 0.0f);
      std::vector<float> tmp_row(static_cast<size_t>(D), 0.0f);
      read_tensor_row_f32(host_weights_.embed_tokens, static_cast<size_t>(pending_tok), init_h.data(), static_cast<size_t>(D));
      host_rmsnorm(init_h.data(), nullptr, false, init_h.data(), D, arch_.rms_norm_eps);

      const int32_t carry_limit = std::max(1, B - std::max(0, cur_committed));
      for (int32_t j = 1; j < B; ++j) {
        float* dst = init_h.data() + static_cast<size_t>(j) * D;
        const int32_t src_idx = cur_committed + j;
        const bool use_carry = (cur_carry != nullptr) && (j < carry_limit) &&
                               (src_idx >= 0) && (src_idx < cur_carry->valid_len) &&
                               (src_idx < solospec::kMaxBlockSize) &&
                               (cur_carry->slots[static_cast<size_t>(src_idx)].count > 0);
        if (use_carry) {
          const auto& sl = cur_carry->slots[static_cast<size_t>(src_idx)];
          const int32_t cnt = std::min(sl.count, solospec::kMaxCarryTopK);
          std::fill_n(dst, D, 0.0f);
          for (int32_t k = 0; k < cnt; ++k) {
            const int32_t tid = sl.entries[static_cast<size_t>(k)].token_id;
            const float prob = sl.entries[static_cast<size_t>(k)].prob;
            if (prob == 0.0f || tid < 0 || tid >= arch_.vocab_size) continue;
            read_tensor_row_f32(host_weights_.embed_tokens, static_cast<size_t>(tid), tmp_row.data(), static_cast<size_t>(D));
            for (int32_t c = 0; c < D; ++c) dst[c] += prob * tmp_row[static_cast<size_t>(c)];
          }
        } else {
          read_tensor_row_f32(host_weights_.embed_tokens, static_cast<size_t>(mask_id), dst, static_cast<size_t>(D));
        }
        host_rmsnorm(dst, nullptr, false, dst, D, arch_.rms_norm_eps);
      }

      std::vector<float> host_fused_ctx;
      if (solospec_tail_fusion_loaded_) {
        if (!solospec_adapter_.tail_fusion.apply_host(
                s.host_ss_last_tap.data(), init_h.data(), B, &host_fused_ctx)) {
          err = "Host SoloSpec tail_fusion apply_host failed";
          return false;
        }
      }
      return forward_host_unified(
          slot_id, base_pos, B, init_h, rpos, wpos, nullptr, true,
          solospec_active_layers_, true, *out_logits, cur_hidden, err, 0, false,
          host_fused_ctx.empty() ? nullptr : host_fused_ctx.data());
    };

    const solospec::SoloSpecCarryState* cur_carry = carry;
    int32_t cur_committed = committed_count;
    solospec::SoloSpecCarryState ref_carry{};
    const int32_t n_refine = opts_.solospec_refine_passes;
    for (int32_t rp = 0; rp <= n_refine; ++rp) {
      const bool is_last = (rp == n_refine);
      if (!run_one_host_draft(cur_carry, cur_committed, is_last ? out_hidden : nullptr)) {
        return false;
      }
      if (!is_last) {
        build_dense_refine_carry(out_logits->data(), B, arch_.vocab_size, opts_.solospec_refine_carry_k, ref_carry);
        cur_carry = &ref_carry;
        cur_committed = 0;
      }
    }
    return true;
  }

  bool forward_solospec_draft_batch_impl(
      std::span<const BatchedDraftSlot> reqs,
      int32_t total_m,
      std::vector<float>* out_logits,
      SparseLogitsBatch*,
      std::vector<float>* out_hidden,
      std::string& err) {
    const int32_t D = arch_.dim;
    const int32_t V = arch_.vocab_size;
    const int32_t mask_id = solospec_adapter_.config.mask_token_id;
    constexpr int32_t Kmax = solospec::kMaxCarryTopK;
    out_logits->resize(static_cast<size_t>(total_m) * static_cast<size_t>(V));
    if (out_hidden) out_hidden->resize(static_cast<size_t>(total_m) * static_cast<size_t>(D));

    int32_t off = 0;
    std::vector<int32_t> soft_toks, soft_cnts, rpos, wpos;
    std::vector<float> soft_probs, init_h, tmp_row, slot_lg, slot_h;
    tmp_row.resize(static_cast<size_t>(D));
    for (const auto& r : reqs) {
      const int32_t B = r.width;
      const int32_t base_pos = slots_[static_cast<size_t>(r.slot_id)].pos;
      soft_toks.assign(static_cast<size_t>(B) * Kmax, 0);
      soft_probs.assign(static_cast<size_t>(B) * Kmax, 0.0f);
      soft_cnts.assign(static_cast<size_t>(B), 1);
      fill_soft_draft_rows(0, B, r.pending_tok, r.committed_count, mask_id, r.carry,
                           soft_toks, soft_probs, soft_cnts);
      init_h.assign(static_cast<size_t>(B) * D, 0.0f);
      rpos.resize(static_cast<size_t>(B));
      wpos.resize(static_cast<size_t>(B));
      for (int32_t j = 0; j < B; ++j) {
        float* dst = init_h.data() + static_cast<size_t>(j) * D;
        const int32_t cnt = soft_cnts[static_cast<size_t>(j)];
        for (int32_t k = 0; k < cnt; ++k) {
          const int32_t tid = soft_toks[static_cast<size_t>(j) * Kmax + k];
          const float prob = soft_probs[static_cast<size_t>(j) * Kmax + k];
          if (prob == 0.0f || tid < 0 || tid >= V) continue;
          read_tensor_row_f32(host_weights_.embed_tokens, static_cast<size_t>(tid), tmp_row.data(), static_cast<size_t>(D));
          for (int32_t c = 0; c < D; ++c) dst[c] += prob * tmp_row[static_cast<size_t>(c)];
        }
        host_rmsnorm(dst, nullptr, false, dst, D, arch_.rms_norm_eps);
        rpos[static_cast<size_t>(j)] = base_pos + j;
        wpos[static_cast<size_t>(j)] = base_pos + j;
      }
      std::vector<float> host_fused_ctx;
      if (solospec_tail_fusion_loaded_) {
        if (!solospec_adapter_.tail_fusion.apply_host(
                slots_[static_cast<size_t>(r.slot_id)].host_ss_last_tap.data(),
                init_h.data(), B, &host_fused_ctx)) {
          err = "Host SoloSpec tail_fusion apply_host failed";
          return false;
        }
      }
      slot_lg.clear();
      slot_h.clear();
      if (!forward_host_unified(
              r.slot_id, base_pos, B, init_h, rpos, wpos, nullptr, true,
              solospec_active_layers_, true, slot_lg, out_hidden ? &slot_h : nullptr, err, 0, false,
              host_fused_ctx.empty() ? nullptr : host_fused_ctx.data())) {
        return false;
      }
      std::copy(slot_lg.begin(), slot_lg.end(),
                out_logits->begin() + static_cast<ptrdiff_t>(static_cast<size_t>(off) * static_cast<size_t>(V)));
      if (out_hidden) {
        std::copy(slot_h.begin(), slot_h.end(),
                  out_hidden->begin() + static_cast<ptrdiff_t>(static_cast<size_t>(off) * static_cast<size_t>(D)));
      }
      off += B;
    }
    return true;
  }

  bool forward_linear_verify_batch_impl(
      std::span<const BatchedLinearVerifySlot> reqs,
      int32_t total_m,
      std::vector<float>* out_logits,
      SparseLogitsBatch*,
      std::vector<int32_t>* out_argmax,
      std::string& err) {
    const int32_t V = arch_.vocab_size;
    if (out_logits) out_logits->resize(static_cast<size_t>(total_m) * static_cast<size_t>(V));
    if (out_argmax) out_argmax->resize(static_cast<size_t>(total_m));
    std::vector<int32_t> full_layers(static_cast<size_t>(arch_.n_layers));
    std::iota(full_layers.begin(), full_layers.end(), 0);
    const size_t in_d = solospec_tail_fusion_loaded_
                            ? static_cast<size_t>(solospec_adapter_.tail_fusion.in_dim())
                            : 0u;
    std::vector<float> batch_tap_scratch;
    if (solospec_tail_fusion_loaded_) {
      batch_tap_scratch.assign(static_cast<size_t>(total_m) * in_d, 0.0f);
    }
    int32_t off = 0;
    std::vector<float> init_h, slot_lg;
    std::vector<int32_t> rpos, wpos;
    for (const auto& r : reqs) {
      const int32_t L = static_cast<int32_t>(r.tokens.size());
      const int32_t base_pos = slots_[static_cast<size_t>(r.slot_id)].pos;
      init_h.assign(static_cast<size_t>(L) * arch_.dim, 0.0f);
      rpos.resize(static_cast<size_t>(L));
      wpos.resize(static_cast<size_t>(L));
      for (int32_t j = 0; j < L; ++j) {
        float* dst = init_h.data() + static_cast<size_t>(j) * arch_.dim;
        read_tensor_row_f32(host_weights_.embed_tokens, static_cast<size_t>(r.tokens[static_cast<size_t>(j)]),
                            dst, static_cast<size_t>(arch_.dim));
        host_rmsnorm(dst, nullptr, false, dst, arch_.dim, arch_.rms_norm_eps);
        rpos[static_cast<size_t>(j)] = base_pos + j;
        wpos[static_cast<size_t>(j)] = base_pos + j;
      }
      slot_lg.clear();
      if (!forward_host_unified(
              r.slot_id, base_pos, L, init_h, rpos, wpos, nullptr, false,
              full_layers, false, slot_lg, nullptr, err, 0, solospec_tail_fusion_loaded_)) {
        return false;
      }
      if (solospec_tail_fusion_loaded_) {
        const size_t slot_elems = static_cast<size_t>(L) * in_d;
        if (host_ss_tap_scratch_.size() >= slot_elems) {
          std::memcpy(batch_tap_scratch.data() + static_cast<size_t>(off) * in_d,
                      host_ss_tap_scratch_.data(),
                      slot_elems * sizeof(float));
        }
      }
      if (out_logits) {
        std::copy(slot_lg.begin(), slot_lg.end(),
                  out_logits->begin() + static_cast<ptrdiff_t>(static_cast<size_t>(off) * static_cast<size_t>(V)));
      }
      if (out_argmax) {
        for (int32_t j = 0; j < L; ++j) {
          const float* row = slot_lg.data() + static_cast<size_t>(j) * static_cast<size_t>(V);
          (*out_argmax)[static_cast<size_t>(off + j)] =
              static_cast<int32_t>(std::max_element(row, row + V) - row);
        }
      }
      off += L;
    }
    if (solospec_tail_fusion_loaded_) {
      host_ss_tap_scratch_.swap(batch_tap_scratch);
      int32_t tap_off = 0;
      for (const auto& r : reqs) {
        slots_[static_cast<size_t>(r.slot_id)].last_lv_tap_row_off = tap_off;
        tap_off += static_cast<int32_t>(r.tokens.size());
      }
    }
    return true;
  }

  bool forward_tree_verify_impl(
      int32_t slot_id,
      const solospec::VellumTreePlan& plan,
      const TreeVerifyCarrySpec* carry,
      std::vector<float>* out_logits,
      SparseLogitsBatch* out_sparse,
      std::string& err) {
    if (out_sparse) out_sparse->clear();
    if (!out_logits) {
      err = "MuseGlimmerEngine: host tree verify logits output is null";
      return false;
    }
    const int32_t V = plan.n_nodes;
    const int32_t C = (carry != nullptr) ? carry->n_nodes : 0;
    const int32_t M = V + C;
    const int32_t D = arch_.dim;
    std::vector<float> init_h(static_cast<size_t>(M) * D, 0.0f);
    std::vector<float> tmp_row(static_cast<size_t>(D), 0.0f);
    for (int32_t m = 0; m < V; ++m) {
      float* hm = init_h.data() + static_cast<size_t>(m) * D;
      read_tensor_row_f32(host_weights_.embed_tokens, static_cast<size_t>(plan.token_ids[static_cast<size_t>(m)]),
                          hm, static_cast<size_t>(D));
      host_rmsnorm(hm, nullptr, false, hm, D, arch_.rms_norm_eps);
    }
    for (int32_t c = 0; c < C; ++c) {
      float* hm = init_h.data() + static_cast<size_t>(V + c) * D;
      const auto& sl = carry->soft_slots[static_cast<size_t>(c)];
      if (sl.count > 0) {
        const int32_t cnt = std::min(sl.count, solospec::kMaxCarryTopK);
        std::fill_n(hm, D, 0.0f);
        for (int32_t k = 0; k < cnt; ++k) {
          const int32_t tid = sl.entries[static_cast<size_t>(k)].token_id;
          const float prob = sl.entries[static_cast<size_t>(k)].prob;
          if (prob == 0.0f || tid < 0 || tid >= arch_.vocab_size) continue;
          read_tensor_row_f32(host_weights_.embed_tokens, static_cast<size_t>(tid), tmp_row.data(), static_cast<size_t>(D));
          for (int32_t col = 0; col < D; ++col) hm[col] += prob * tmp_row[static_cast<size_t>(col)];
        }
      } else {
        const int32_t t = carry->token_ids[static_cast<size_t>(c)];
        const int32_t tid = (t >= 0) ? t : solospec_adapter_.config.mask_token_id;
        read_tensor_row_f32(host_weights_.embed_tokens, static_cast<size_t>(tid), hm, static_cast<size_t>(D));
      }
      host_rmsnorm(hm, nullptr, false, hm, D, arch_.rms_norm_eps);
    }
    std::vector<int32_t> rpos(static_cast<size_t>(M));
    std::vector<int32_t> wpos(static_cast<size_t>(M));
    std::vector<uint32_t> amask(static_cast<size_t>(M));
    std::vector<int32_t> all_layers(static_cast<size_t>(arch_.n_layers));
    std::iota(all_layers.begin(), all_layers.end(), 0);
    for (int32_t m = 0; m < V; ++m) {
      rpos[static_cast<size_t>(m)] = plan.logical_pos[static_cast<size_t>(m)];
      wpos[static_cast<size_t>(m)] = plan.base_pos + m;
      amask[static_cast<size_t>(m)] = plan.ancestry_mask[static_cast<size_t>(m)];
    }
    for (int32_t c = 0; c < C; ++c) {
      const int32_t dst = V + c;
      rpos[static_cast<size_t>(dst)] = carry->logical_pos[static_cast<size_t>(c)];
      wpos[static_cast<size_t>(dst)] = plan.base_pos + dst;
      amask[static_cast<size_t>(dst)] = carry->ancestry_mask[static_cast<size_t>(c)];
    }
    const bool apply_carry_lora = (C > 0 && carry->apply_lora && solospec_loaded_);
    return forward_host_unified(
        slot_id, plan.base_pos, M, init_h, rpos, wpos, &amask, false,
        all_layers, apply_carry_lora, *out_logits, nullptr, err, V, solospec_tail_fusion_loaded_);
  }

  bool compact_tree_kv_impl(
      int32_t slot_id,
      int32_t base_pos,
      int32_t n_nodes,
      std::span<const int32_t> accepted_path,
      std::span<const int32_t> accepted_tokens,
      std::string& err) {
    (void)err;
    auto& s = slots_[static_cast<size_t>(slot_id)];
    const int32_t keep = static_cast<int32_t>(accepted_path.size());
    const size_t kvdim = static_cast<size_t>(arch_.n_kv_heads) * arch_.head_dim;
    std::vector<float> tmp_k(static_cast<size_t>(keep) * kvdim);
    std::vector<float> tmp_v(static_cast<size_t>(keep) * kvdim);
    for (int32_t l = 0; l < arch_.n_layers; ++l) {
      const bool swa = arch_.is_sliding[static_cast<size_t>(l)];
      const int32_t rc = swa ? host_swa_ring_cap_ : 0;
      auto& kc = s.host_k[static_cast<size_t>(l)];
      auto& vc = s.host_v[static_cast<size_t>(l)];
      for (int32_t i = 0; i < keep; ++i) {
        const int32_t spos_abs = base_pos + accepted_path[static_cast<size_t>(i)];
        const int32_t spos = swa ? (spos_abs % rc) : spos_abs;
        std::memcpy(tmp_k.data() + static_cast<size_t>(i) * kvdim,
                    kc.data() + static_cast<size_t>(spos) * kvdim, kvdim * sizeof(float));
        std::memcpy(tmp_v.data() + static_cast<size_t>(i) * kvdim,
                    vc.data() + static_cast<size_t>(spos) * kvdim, kvdim * sizeof(float));
      }
      for (int32_t i = 0; i < keep; ++i) {
        const int32_t dpos_abs = base_pos + i;
        const int32_t dpos = swa ? (dpos_abs % rc) : dpos_abs;
        std::memcpy(kc.data() + static_cast<size_t>(dpos) * kvdim,
                    tmp_k.data() + static_cast<size_t>(i) * kvdim, kvdim * sizeof(float));
        std::memcpy(vc.data() + static_cast<size_t>(dpos) * kvdim,
                    tmp_v.data() + static_cast<size_t>(i) * kvdim, kvdim * sizeof(float));
      }
    }
    if (solospec_tail_fusion_loaded_ && keep > 0 && !host_ss_tap_scratch_.empty()) {
      const int32_t last_node = accepted_path[static_cast<size_t>(keep - 1)];
      const size_t in_d = static_cast<size_t>(solospec_adapter_.tail_fusion.in_dim());
      const size_t off = static_cast<size_t>(last_node) * in_d;
      if (off + in_d <= host_ss_tap_scratch_.size() && s.host_ss_last_tap.size() == in_d) {
        std::memcpy(s.host_ss_last_tap.data(), host_ss_tap_scratch_.data() + off, in_d * sizeof(float));
      }
    }
    s.pos = base_pos + keep;
    s.max_written_pos = std::max(s.max_written_pos, base_pos + n_nodes);
    s.cached_tokens.insert(s.cached_tokens.end(), accepted_tokens.begin(), accepted_tokens.end());
    touch_slot_state(s);
    return true;
  }

  std::unique_ptr<MuseSafetensorsArchive> host_archive_;
  MuseModelWeights host_weights_{};
  std::deque<MuseSlotState> slots_;
  std::vector<float> host_ss_tap_scratch_;
  int32_t host_swa_ring_cap_ = 0;
#endif

  void touch_slot_state(
      MuseSlotState& s,
      bool set_touched = true,
      std::chrono::steady_clock::time_point now = {}) noexcept {
    s.last_used = (now == std::chrono::steady_clock::time_point{}) ? std::chrono::steady_clock::now() : now;
    s.last_used_seq = ++slot_use_clock_;
    if (set_touched) s.touched = true;
  }

  void apply_runtime_lora_sites_host(
      int32_t layer,
      MuseRuntimeLoraProj proj,
      const float* x,
      float* y,
      int32_t M,
      int32_t in_dim,
      int32_t out_dim) const {
    if (!runtime_lora_loaded_ || M <= 0 || static_cast<size_t>(layer) >= runtime_lora_layers_.size()) {
      return;
    }
    const auto& sites = runtime_lora_layers_[static_cast<size_t>(layer)].projs[static_cast<size_t>(proj)];
    if (sites.empty()) return;
    std::vector<double> mid;
    for (const auto& site : sites) {
      if (site.in_dim != in_dim || site.out_dim != out_dim || site.rank <= 0) continue;
      mid.assign(static_cast<size_t>(site.rank), 0.0);
      const double sc = static_cast<double>(site.scale);
      for (int32_t m = 0; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * static_cast<size_t>(in_dim);
        for (int32_t r = 0; r < site.rank; ++r) {
          const float* ar = site.a_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
          double acc = 0.0;
          for (int32_t k = 0; k < in_dim; ++k) {
            acc += static_cast<double>(xm[k]) * static_cast<double>(ar[k]);
          }
          mid[static_cast<size_t>(r)] = acc;
        }
        float* ym = y + static_cast<size_t>(m) * static_cast<size_t>(out_dim);
        for (int32_t o = 0; o < out_dim; ++o) {
          const float* bo = site.b_f32.data() + static_cast<size_t>(o) * static_cast<size_t>(site.rank);
          double acc = 0.0;
          for (int32_t r = 0; r < site.rank; ++r) {
            acc += mid[static_cast<size_t>(r)] * static_cast<double>(bo[r]);
          }
          ym[o] += static_cast<float>(sc * acc);
        }
      }
    }
  }

  [[nodiscard]] size_t host_kv_row_bytes(bool is_tq4) const noexcept {
    if (is_tq4 && arch_.head_dim == 128) {
      const size_t raw = static_cast<size_t>(arch_.n_kv_heads) *
                         tq_kv::kv_head_total_bytes(tq_kv::VellumKvQuantMode::TQ4, 128);
      return (raw + 15u) & ~size_t{15u};
    }
    return static_cast<size_t>(arch_.n_kv_heads) * static_cast<size_t>(arch_.head_dim) * sizeof(uint16_t);
  }

  void host_kv_roundtrip_if_tq4(int32_t layer, float* kv, float* vv, int32_t hd) const noexcept {
    if (hd != 128 || !layer_kv_tq4(layer)) return;
    uint8_t q64[64];
    uint16_t sc = 0;
    tq_kv::tq4_quantize_128_host(kv, /*is_key=*/true, q64, &sc);
    tq_kv::tq4_dequantize_128_host(q64, sc, kv);
    tq_kv::fwht128_host(kv, /*inverse=*/true);
    tq_kv::tq4_quantize_128_host(vv, /*is_key=*/false, q64, &sc);
    tq_kv::tq4_dequantize_128_host(q64, sc, vv);
    tq_kv::fwht128_host(vv, /*inverse=*/true);
  }

  bool configure_kv_layer_maps(std::string& err) {
    const size_t nl = static_cast<size_t>(arch_.n_layers);
    swa_map_.assign(nl, -1);
    full_map_.assign(nl, -1);
    n_swa_layers_ = 0;
    n_full_layers_ = 0;
    for (int32_t i = 0; i < arch_.n_layers; ++i) {
      if (arch_.is_sliding[static_cast<size_t>(i)]) swa_map_[static_cast<size_t>(i)] = n_swa_layers_++;
      else full_map_[static_cast<size_t>(i)] = n_full_layers_++;
    }
    bool req_swa_f16 = false;
    std::vector<uint8_t> req_full_hi;
    if (!parse_muse_kv_blendq_spec(opts_.kv_blendq, n_full_layers_, req_swa_f16, req_full_hi, err)) {
      return false;
    }
    const bool base_tq4 = use_tq4_kv();
    blendq_swa_f16_ = base_tq4 && req_swa_f16 && (n_swa_layers_ > 0);
    full_is_hi_.assign(nl, 0u);
    full_pool_idx_.assign(nl, -1);
    layer_is_tq4_.assign(nl, 0u);
    compact_tq4_layers_.clear();
    compact_f16_layers_.clear();
    n_full_lo_layers_ = 0;
    n_full_hi_layers_ = 0;
    for (int32_t i = 0; i < arch_.n_layers; ++i) {
      const size_t ui = static_cast<size_t>(i);
      const bool swa = arch_.is_sliding[ui];
      bool is_tq4 = false;
      if (swa) {
        is_tq4 = base_tq4 && !blendq_swa_f16_;
      } else {
        const int32_t fi = full_map_[ui];
        const bool hi = base_tq4 && (fi >= 0 && static_cast<size_t>(fi) < req_full_hi.size() &&
                                     req_full_hi[static_cast<size_t>(fi)] != 0u);
        if (hi) {
          full_is_hi_[ui] = 1u;
          full_pool_idx_[ui] = n_full_hi_layers_++;
          is_tq4 = false;
        } else {
          full_pool_idx_[ui] = n_full_lo_layers_++;
          is_tq4 = base_tq4;
        }
      }
      layer_is_tq4_[ui] = is_tq4 ? 1u : 0u;
      if (is_tq4) compact_tq4_layers_.push_back(i);
      else compact_f16_layers_.push_back(i);
    }
    return true;
  }

  MuseInitOptions opts_{};
  MuseGlimmerArchConfig arch_{};
  MuseDFlash2Config df_cfg_{};
  std::vector<int32_t> swa_map_, full_map_;
  std::vector<int32_t> full_pool_idx_;
  std::vector<uint8_t> full_is_hi_, layer_is_tq4_;
  std::vector<int32_t> compact_tq4_layers_, compact_f16_layers_;
  int32_t n_swa_layers_ = 0, n_full_layers_ = 0;
  int32_t n_full_lo_layers_ = 0, n_full_hi_layers_ = 0;
  bool blendq_swa_f16_ = false;
  size_t kv_pool_limit_bytes_ = 0;
  uint64_t slot_use_clock_ = 0;
  bool initialized_ = false;
  bool model_loaded_ = false;
  bool dflash2_loaded_ = false;
  bool solospec_loaded_ = false;
  bool solospec_tail_fusion_loaded_ = false;
  bool runtime_lora_loaded_ = false;
  bool sl_ready_ = false;
  int32_t sl_k2_ = kLmHeadDefaultShortlistK;
  int32_t force_exact_lm_head_depth_ = 0;
  bool last_lm_head_fell_back_ = false;
  uint64_t solospec_generation_ = 0;
  uint64_t runtime_lora_generation_ = 0;
  solospec::SoloSpecAdapter solospec_adapter_{};
  std::vector<int32_t> solospec_active_layers_;
  std::vector<int32_t> ss_tap_index_;
  std::vector<RuntimeLoraLayer> runtime_lora_layers_;
  std::vector<MuseRuntimeLoraInfo> runtime_lora_infos_;
  MusePhaseTimings last_phase_timings_{};
};

}  // namespace kps::keel
