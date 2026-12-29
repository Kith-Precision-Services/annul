// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Pure-CPU pipeline-parallel (PP) stage planning & math helpers shared across
// MuseGlimmerEngine, annul_muse_serve, and host unit tests.

#pragma once

#include "kps/keel/muse_tree_spec.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::muse_pp {

inline constexpr int32_t kMaxPpTreeCohorts = 16;

struct MusePpStageSpec {
  int32_t stage_idx = 0;
  int32_t layer_start = 0;          // Inclusive global layer index
  int32_t layer_end = 0;            // Exclusive global layer index
  bool has_embed = false;
  bool has_lm_head = false;
  bool has_dflash2 = false;
  std::string pci_bdf;
  std::vector<int32_t> tap_layers;          // Owned global DFlash-2 tap layer IDs
  std::vector<int32_t> tap_global_indices;  // Matching index in full tap list [0..K-1]

  [[nodiscard]] constexpr int32_t layer_count() const noexcept {
    return layer_end - layer_start;
  }
};

struct MusePpMicroBatch {
  int32_t offset = 0;
  int32_t count = 0;
};

[[nodiscard]] inline std::string_view trim_ascii(std::string_view sv) noexcept {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                         sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                         sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1);
  }
  return sv;
}

inline bool parse_pp_devices(
    std::string_view csv,
    std::vector<std::string>& out,
    std::string& err) {
  out.clear();
  csv = trim_ascii(csv);
  if (csv.empty()) {
    err = "pp-devices must not be empty";
    return false;
  }
  size_t pos = 0;
  while (pos <= csv.size()) {
    const size_t comma = csv.find(',', pos);
    const std::string_view tok = trim_ascii(
        (comma == std::string_view::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos));
    if (tok.empty()) {
      err = "pp-devices contains an empty entry";
      return false;
    }
    out.emplace_back(tok);
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return true;
}

inline bool parse_pci_bdf_tuple(std::string_view s, uint32_t out[4]) noexcept {
  s = trim_ascii(s);
  // Accept "0000:05:00.0" or shorthand "05:00.0".
  auto parse_hex = [](std::string_view sv, uint32_t& val) noexcept -> bool {
    if (sv.empty() || sv.size() > 8u) return false;
    uint32_t acc = 0;
    for (char c : sv) {
      uint32_t d = 0;
      if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
      else return false;
      acc = (acc << 4) | d;
    }
    val = acc;
    return true;
  };
  const size_t dot = s.rfind('.');
  if (dot == std::string_view::npos) return false;
  if (!parse_hex(s.substr(dot + 1u), out[3])) return false;
  const std::string_view head = s.substr(0u, dot);
  const size_t c1 = head.rfind(':');
  if (c1 == std::string_view::npos) return false;
  if (!parse_hex(head.substr(c1 + 1u), out[2])) return false;
  const std::string_view head2 = head.substr(0u, c1);
  const size_t c0 = head2.rfind(':');
  if (c0 == std::string_view::npos) {
    out[0] = 0u;
    return parse_hex(head2, out[1]);
  }
  return parse_hex(head2.substr(0u, c0), out[0]) &&
         parse_hex(head2.substr(c0 + 1u), out[1]);
}

[[nodiscard]] inline bool pp_bdf_equal(std::string_view a, std::string_view b) noexcept {
  uint32_t ta[4]{}, tb[4]{};
  if (parse_pci_bdf_tuple(a, ta) && parse_pci_bdf_tuple(b, tb)) {
    return ta[0] == tb[0] && ta[1] == tb[1] && ta[2] == tb[2] && ta[3] == tb[3];
  }
  return trim_ascii(a) == trim_ascii(b);
}

inline bool format_canonical_pci_bdf(std::string_view s, std::string& out_bdf) {
  out_bdf.clear();
  uint32_t t[4]{};
  if (!parse_pci_bdf_tuple(s, t)) return false;
  char buf[32]{};
  std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", t[0], t[1], t[2], t[3]);
  out_bdf = buf;
  return true;
}

enum class PpCudaDeviceKind : uint8_t {
  Invalid = 0,
  Ordinal = 1,
  PciBdf = 2,
};

struct PpCudaDeviceSpec {
  PpCudaDeviceKind kind = PpCudaDeviceKind::Invalid;
  int32_t ordinal = -1;
  std::string canonical_bdf;
};

// Parses a Catalyst-CUDA --pp-devices entry: either a non-negative integer GPU
// ordinal ("0", "1") or a PCIe BDF ("01:00.0" or "0000:01:00.0").
inline bool parse_pp_cuda_device_spec(
    std::string_view raw,
    PpCudaDeviceSpec& out,
    std::string& err) {
  out = {};
  const std::string_view sv = trim_ascii(raw);
  if (sv.empty()) {
    err = "PP CUDA: empty device selector";
    return false;
  }
  bool all_digits = true;
  for (char ch : sv) {
    if (ch < '0' || ch > '9') {
      all_digits = false;
      break;
    }
  }
  if (all_digits) {
    int64_t val = 0;
    for (char ch : sv) {
      val = val * 10 + (ch - '0');
      if (val > 1024) {
        err = "PP CUDA: device ordinal out of range: " + std::string(sv);
        return false;
      }
    }
    out.kind = PpCudaDeviceKind::Ordinal;
    out.ordinal = static_cast<int32_t>(val);
    return true;
  }
  std::string canon;
  if (format_canonical_pci_bdf(sv, canon)) {
    out.kind = PpCudaDeviceKind::PciBdf;
    out.canonical_bdf = std::move(canon);
    return true;
  }
  err = "PP CUDA: invalid device selector '" + std::string(sv) +
        "' (expected numeric ordinal like '0' or PCIe BDF like '01:00.0' / '0000:01:00.0')";
  return false;
}

inline bool validate_pp_cuda_devices(
    const std::vector<std::string>& devices,
    std::string& err) {
  if (devices.size() < 2u) {
    err = "PP CUDA: requires at least 2 devices in --pp-devices";
    return false;
  }
  for (const auto& d : devices) {
    PpCudaDeviceSpec spec{};
    if (!parse_pp_cuda_device_spec(d, spec, err)) return false;
  }
  return true;
}

inline bool parse_pp_layers(
    std::string_view csv,
    std::vector<int32_t>& out,
    std::string& err) {
  out.clear();
  csv = trim_ascii(csv);
  if (csv.empty()) {
    err = "pp-layers must not be empty";
    return false;
  }
  size_t pos = 0;
  while (pos <= csv.size()) {
    const size_t comma = csv.find(',', pos);
    const std::string_view tok = trim_ascii(
        (comma == std::string_view::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos));
    if (tok.empty()) {
      err = "pp-layers contains an empty entry";
      return false;
    }
    int64_t val = 0;
    for (char ch : tok) {
      if (ch < '0' || ch > '9') {
        err = "pp-layers entry must be a positive integer: " + std::string(tok);
        return false;
      }
      val = val * 10 + (ch - '0');
      if (val > 4096) {
        err = "pp-layers entry out of range: " + std::string(tok);
        return false;
      }
    }
    if (val <= 0) {
      err = "pp-layers entries must be >= 1";
      return false;
    }
    out.push_back(static_cast<int32_t>(val));
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return true;
}

// Builds validated contiguous stage specs for N >= 2 devices and assigns each
// global DFlash-2 tap layer to its owning stage in monotonic global order.
inline bool build_pp_stage_specs(
    const std::vector<std::string>& devices,
    const std::vector<int32_t>& layer_counts,
    int32_t total_layers,
    const std::vector<int32_t>& dflash2_tap_layers,
    bool has_dflash2,
    std::vector<MusePpStageSpec>& out_stages,
    std::string& err) {
  out_stages.clear();
  if (total_layers <= 0) {
    err = "PP: total_layers must be > 0";
    return false;
  }
  if (devices.size() < 2u) {
    err = "PP: requires at least 2 devices in --pp-devices";
    return false;
  }
  if (layer_counts.empty()) {
    err = "PP: --pp-layers is required when --pp-devices is set";
    return false;
  }
  if (devices.size() != layer_counts.size()) {
    err = "PP: --pp-devices count (" + std::to_string(devices.size()) +
          ") must match --pp-layers count (" + std::to_string(layer_counts.size()) + ")";
    return false;
  }
  int64_t sum = 0;
  for (int32_t c : layer_counts) {
    if (c <= 0) {
      err = "PP: every stage must own at least 1 layer";
      return false;
    }
    sum += c;
  }
  if (sum != total_layers) {
    err = "PP: sum(--pp-layers) = " + std::to_string(sum) +
          " does not equal model n_layers = " + std::to_string(total_layers);
    return false;
  }

  const size_t n_stages = devices.size();
  out_stages.resize(n_stages);
  int32_t cursor = 0;
  for (size_t i = 0; i < n_stages; ++i) {
    auto& st = out_stages[i];
    st.stage_idx = static_cast<int32_t>(i);
    st.layer_start = cursor;
    st.layer_end = cursor + layer_counts[i];
    cursor = st.layer_end;
    st.has_embed = (i == 0u);
    st.has_lm_head = (i + 1u == n_stages);
    st.has_dflash2 = has_dflash2 && (i + 1u == n_stages);
    st.pci_bdf = devices[i];
  }

  for (size_t ti = 0; ti < dflash2_tap_layers.size(); ++ti) {
    const int32_t lid = dflash2_tap_layers[ti];
    if (lid < 0 || lid >= total_layers) {
      err = "PP: DFlash-2 tap layer " + std::to_string(lid) + " out of [0, " +
            std::to_string(total_layers) + ")";
      return false;
    }
    for (auto& st : out_stages) {
      if (lid >= st.layer_start && lid < st.layer_end) {
        st.tap_layers.push_back(lid);
        st.tap_global_indices.push_back(static_cast<int32_t>(ti));
        break;
      }
    }
  }
  return true;
}

// Re-assigns global DFlash-2 tap layer IDs onto existing stage specs (e.g. after
// assistant/config.json is loaded on the final stage).
inline bool assign_pp_dflash2_taps(
    std::vector<MusePpStageSpec>& stages,
    const std::vector<int32_t>& dflash2_tap_layers,
    int32_t total_layers,
    std::string& err) {
  for (auto& st : stages) {
    st.tap_layers.clear();
    st.tap_global_indices.clear();
  }
  for (size_t ti = 0; ti < dflash2_tap_layers.size(); ++ti) {
    const int32_t lid = dflash2_tap_layers[ti];
    if (lid < 0 || lid >= total_layers) {
      err = "PP: DFlash-2 tap layer " + std::to_string(lid) + " out of [0, " +
            std::to_string(total_layers) + ")";
      return false;
    }
    bool placed = false;
    for (auto& st : stages) {
      if (lid >= st.layer_start && lid < st.layer_end) {
        st.tap_layers.push_back(lid);
        st.tap_global_indices.push_back(static_cast<int32_t>(ti));
        placed = true;
        break;
      }
    }
    if (!placed) {
      err = "PP: DFlash-2 tap layer " + std::to_string(lid) + " matched no stage";
      return false;
    }
  }
  return true;
}

// Computes exact bottleneck KV token capacity across all stages so no stage OOMs.
[[nodiscard]] inline int64_t compute_pp_bottleneck_kv_tokens(
    const std::vector<size_t>& stage_pool_limit_bytes,
    const std::vector<size_t>& stage_fixed_per_slot_bytes,
    const std::vector<size_t>& stage_full_kv_per_tok_bytes,
    int32_t max_slots) noexcept {
  const size_t n = stage_pool_limit_bytes.size();
  if (n == 0u || stage_fixed_per_slot_bytes.size() != n ||
      stage_full_kv_per_tok_bytes.size() != n) {
    return 0;
  }
  const size_t slots = (max_slots > 0) ? static_cast<size_t>(max_slots) : 0u;
  int64_t best = std::numeric_limits<int64_t>::max();
  for (size_t i = 0; i < n; ++i) {
    const size_t per_tok = stage_full_kv_per_tok_bytes[i];
    if (per_tok == 0u) continue;
    const size_t fixed_res = slots * stage_fixed_per_slot_bytes[i];
    const int64_t cap = (stage_pool_limit_bytes[i] > fixed_res)
                            ? static_cast<int64_t>((stage_pool_limit_bytes[i] - fixed_res) / per_tok)
                            : 0;
    best = std::min(best, cap);
  }
  return (best == std::numeric_limits<int64_t>::max()) ? 0 : best;
}

struct PpStageKvBudget {
  size_t limit_bytes = 0;
  size_t resident_bytes = 0;
  size_t fixed_per_slot_bytes = 0;
  size_t full_per_tok_bytes = 0;
};

struct PpPendingPrefillKv {
  int32_t cur_pos = 0;
  int32_t need_tokens = 0;
};

[[nodiscard]] inline size_t estimate_pp_stage_slot_kv_bytes(
    const PpStageKvBudget& st,
    int32_t n_tokens) noexcept {
  if (n_tokens <= 0) return 0u;
  return st.fixed_per_slot_bytes + static_cast<size_t>(n_tokens) * st.full_per_tok_bytes;
}

[[nodiscard]] inline size_t estimate_pp_stage_unbacked_prefill_bytes(
    const PpStageKvBudget& st,
    std::span<const PpPendingPrefillKv> pending_prefills) noexcept {
  size_t extra = 0u;
  for (const auto& p : pending_prefills) {
    if (p.need_tokens <= 0) continue;
    if (p.cur_pos <= 0) {
      extra += estimate_pp_stage_slot_kv_bytes(st, p.need_tokens);
    } else if (p.need_tokens > p.cur_pos) {
      extra += static_cast<size_t>(p.need_tokens - p.cur_pos) * st.full_per_tok_bytes;
    }
  }
  return extra;
}

// Returns true if a single slot of `n_tokens` by itself exceeds ANY stage's KV pool limit.
[[nodiscard]] inline bool pp_slot_exceeds_any_stage_limit(
    std::span<const PpStageKvBudget> stages,
    int32_t n_tokens) noexcept {
  if (n_tokens <= 0) return false;
  for (const auto& st : stages) {
    if (st.limit_bytes == 0u) continue;
    if (estimate_pp_stage_slot_kv_bytes(st, n_tokens) > st.limit_bytes) return true;
  }
  return false;
}

// Returns true iff EVERY PP stage has sufficient elastic KV headroom to admit `n_tokens`
// onto a slot currently holding `cur_slot_pos` tokens (with prefix reuse or reset),
// accounting for already-admitted prefilling slots whose KV has not been backed yet.
[[nodiscard]] inline bool pp_stages_can_admit_slot(
    std::span<const PpStageKvBudget> stages,
    int32_t n_tokens,
    int32_t cur_slot_pos,
    bool reuse,
    std::span<const PpPendingPrefillKv> pending_prefills = {}) noexcept {
  if (n_tokens <= 0) return true;
  for (const auto& st : stages) {
    if (st.limit_bytes == 0u) continue;
    const size_t want = estimate_pp_stage_slot_kv_bytes(st, n_tokens);
    const size_t cur = (cur_slot_pos > 0) ? estimate_pp_stage_slot_kv_bytes(st, cur_slot_pos) : 0u;
    const size_t add = reuse ? ((want > cur) ? (want - cur) : 0u) : want;
    const size_t freed = reuse ? 0u : cur;
    const size_t projected =
        st.resident_bytes + estimate_pp_stage_unbacked_prefill_bytes(st, pending_prefills);
    const size_t base = (projected >= freed) ? (projected - freed) : 0u;
    if (add > st.limit_bytes || base > st.limit_bytes - add) return false;
  }
  return true;
}

// Partitions `batch_size` into up to `n_stages` contiguous non-empty micro-batches
// for overlapped pipeline decode execution.
[[nodiscard]] inline std::vector<MusePpMicroBatch> compute_pp_micro_batches(
    int32_t batch_size,
    int32_t n_stages) {
  std::vector<MusePpMicroBatch> out;
  if (batch_size <= 0 || n_stages <= 0) return out;
  const int32_t n_mb = std::min(batch_size, n_stages);
  out.reserve(static_cast<size_t>(n_mb));
  const int32_t base = batch_size / n_mb;
  const int32_t rem = batch_size % n_mb;
  int32_t off = 0;
  for (int32_t i = 0; i < n_mb; ++i) {
    const int32_t cnt = base + (i < rem ? 1 : 0);
    out.push_back(MusePpMicroBatch{off, cnt});
    off += cnt;
  }
  return out;
}

// Scatters stage-local row-major [M, k_local * D] taps into global [M, k_total * D] rows.
template <typename T>
inline void scatter_pp_taps_rows(
    const T* src,
    T* dst,
    int32_t n_rows,
    int32_t dim,
    int32_t total_taps,
    const std::vector<int32_t>& local_to_global_idx) noexcept {
  if (!src || !dst || n_rows <= 0 || dim <= 0 || total_taps <= 0 || local_to_global_idx.empty()) {
    return;
  }
  const int32_t k_local = static_cast<int32_t>(local_to_global_idx.size());
  const size_t row_d = static_cast<size_t>(dim);
  const size_t src_stride = static_cast<size_t>(k_local) * row_d;
  const size_t dst_stride = static_cast<size_t>(total_taps) * row_d;
  for (int32_t r = 0; r < n_rows; ++r) {
    const T* sr = src + static_cast<size_t>(r) * src_stride;
    T* dr = dst + static_cast<size_t>(r) * dst_stride;
    for (int32_t li = 0; li < k_local; ++li) {
      const int32_t gi = local_to_global_idx[static_cast<size_t>(li)];
      if (gi < 0 || gi >= total_taps) continue;
      std::copy_n(sr + static_cast<size_t>(li) * row_d, row_d,
                  dr + static_cast<size_t>(gi) * row_d);
    }
  }
}

// Returns true iff a batched PP decode cohort needs cross-stage DFlash-2 tap
// transport. Stage N-1 only commits ResumeSampled taps when every slot in the
// microbatch is DFlash-2 synced, so skipping tap capture and /dev/shm bounces
// whenever any peer is unsynced (or DFlash-2 / resume_sampled is off) is
// lossless and avoids per-step D2H/H2D stalls on plain high-concurrency waves.
template <typename SyncedFn>
[[nodiscard]] inline bool pp_cohort_wants_resume_taps(
    bool has_dflash2,
    bool resume_sampled,
    std::span<const int32_t> cohort_sids,
    SyncedFn&& is_slot_synced) noexcept {
  if (!has_dflash2 || !resume_sampled || cohort_sids.empty()) return false;
  for (int32_t sid : cohort_sids) {
    if (!is_slot_synced(sid)) return false;
  }
  return true;
}

// Ownership classification of a recurrent loop-sidecar span [loop_start, loop_end)
// relative to a PP stage's owned global layer interval [stage_start, stage_end).
enum class PpLoopOwnership : uint8_t {
  None = 0,       // Loop inactive or strictly outside [stage_start, stage_end)
  Owned = 1,      // Entire loop span lies within [stage_start, stage_end)
  Straddling = 2, // Partial overlap across a stage boundary (unsupported in PP)
};

[[nodiscard]] inline PpLoopOwnership classify_pp_loop_span(
    int32_t stage_start,
    int32_t stage_end,
    int32_t loop_start,
    int32_t loop_end,
    int32_t loop_passes,
    std::string* err = nullptr) {
  if (loop_passes <= 1 || loop_end <= loop_start || stage_end <= stage_start) {
    return PpLoopOwnership::None;
  }
  if (loop_start >= stage_start && loop_end <= stage_end) {
    return PpLoopOwnership::Owned;
  }
  if (loop_end <= stage_start || loop_start >= stage_end) {
    return PpLoopOwnership::None;
  }
  if (err != nullptr) {
    *err = "MuseGlimmerEngine: loop sidecar layer span [" + std::to_string(loop_start) + ".." +
           std::to_string(loop_end) + ") straddles PP stage layer range [" +
           std::to_string(stage_start) + ".." + std::to_string(stage_end) +
           "); adjust --pp-layers so the full loop span resides on one stage";
  }
  return PpLoopOwnership::Straddling;
}

// Stage-local KV visit index for (global layer, pass) on a stage owning
// [stage_start, stage_end). Returns -1 if out of range.
[[nodiscard]] inline int32_t compute_stage_loop_visit_idx(
    int32_t stage_start,
    int32_t stage_end,
    bool loop_active_on_stage,
    int32_t loop_start,
    int32_t loop_end,
    int32_t loop_passes,
    int32_t layer,
    int32_t pass) noexcept {
  if (layer < stage_start || layer >= stage_end) return -1;
  if (!loop_active_on_stage || loop_passes <= 1) return layer - stage_start;
  if (layer < loop_start) return layer - stage_start;
  const int32_t span = loop_end - loop_start;
  if (layer < loop_end && pass >= 1 && pass <= loop_passes) {
    return (loop_start - stage_start) + (pass - 1) * span + (layer - loop_start);
  }
  if (layer >= loop_end) {
    return (loop_start - stage_start) + loop_passes * span + (layer - loop_end);
  }
  return -1;
}

// Stage-local index of the first post-loop visit inside visits_.
[[nodiscard]] inline int32_t compute_stage_first_post_loop_vi(
    int32_t stage_start,
    bool loop_active_on_stage,
    int32_t loop_start,
    int32_t loop_end,
    int32_t loop_passes) noexcept {
  if (!loop_active_on_stage || loop_passes <= 1) return 0;
  return (loop_start - stage_start) + loop_passes * (loop_end - loop_start);
}

// Computes an optimal contiguous non-straddling PP stage layer split for
// `total_layers` across `n_stages` devices, weighting each layer in
// `[loop_start, loop_end)` by `loop_passes` plus loop-controller overhead,
// and accounting for final-stage tail work (LM head + optional DFlash-2 draft
// + verify) while treating the loop span as an indivisible block so
// classify_pp_loop_span() is guaranteed Owned, never Straddling. Minimizes the
// maximum per-stage weighted cost (breaking ties by variance).
[[nodiscard]] inline bool compute_visit_weighted_pp_layers(
    int32_t total_layers,
    int32_t n_stages,
    int32_t loop_start,
    int32_t loop_end,
    int32_t loop_passes,
    std::vector<int32_t>& out_layers,
    std::string& err,
    bool has_dflash2 = false,
    int32_t loop_min_passes = 0,
    float loop_exit_eps = 0.0f,
    int32_t stage0_max_layers = 0,
    int32_t tail_tenths = -1) {  // what the last stage does besides its layers, where it was measured
  out_layers.clear();
  if (total_layers <= 0) {
    err = "PP auto-split: total_layers must be > 0";
    return false;
  }
  if (n_stages < 2) {
    err = "PP auto-split: requires at least 2 stages";
    return false;
  }
  const bool has_loop = (loop_passes > 1 && loop_end > loop_start);
  if (has_loop && (loop_start < 0 || loop_end > total_layers)) {
    err = "PP auto-split: loop span out of [0, total_layers)";
    return false;
  }
  const int32_t max_possible_stages =
      has_loop ? (total_layers - (loop_end - loop_start) + 1) : total_layers;
  if (n_stages > max_possible_stages) {
    err = "PP auto-split: n_stages exceeds indivisible layer blocks";
    return false;
  }

  // Fixed-point tenths (10 == 1 standard layer visit):
  // - When adaptive early-exit is active (loop_exit_eps > 0 && loop_min_passes < loop_passes),
  //   weight loop layers by realistic blended realized passes (~loop_min_passes + 0.4, matching
  //   measured batched decode ~2.4 passes and prefill pressure) plus loop-controller overhead.
  // - Without early-exit, weight by full loop_passes * 10 + (loop_passes - 1) * 2.
  // - Always weight Stage N-1 for 202k-vocab LM-head + shortlist overhead when a loop sidecar
  //   is active (30 tenths), plus amortized DFlash-2 tail work. On PP>=4 with adaptive loop +
  //   DFlash-2, the fixed 202k LM-head + 5-layer DFlash-2 draft/verify cadence runs against
  //   fewer trunk layers per stage, so tail_extra=170 keeps Stage N-1 from saturating at 94%+
  //   while Stages 0..N-2 sit underutilized (measured +23..26% on 4x RTX 3080 PP=4).
  const int32_t eff_min_passes =
      (loop_min_passes > 0) ? std::max<int32_t>(2, loop_min_passes) : 0;
  const bool adaptive_early_exit =
      has_loop && (loop_exit_eps > 0.0f) && (eff_min_passes > 0) && (eff_min_passes < loop_passes);
  const int32_t eff_passes_tenths =
      adaptive_early_exit ? std::min<int32_t>(loop_passes * 10, eff_min_passes * 10 + 4)
                          : (loop_passes * 10);
  const int32_t ctrl_tenths =
      has_loop ? std::max<int32_t>(0, ((eff_passes_tenths - 10) * 2 + 5) / 10) : 0;
  const int32_t loop_layer_weight = has_loop ? (eff_passes_tenths + ctrl_tenths) : 10;
  // - Without a loop the last stage drafts and scores as much as with one. Measured on six RTX 3060 Ti with eight callers
  //   who read and write: a layer takes 7.0 of 100 parts of a card's time, drafting and scoring 69 to 75, so ten layers.
  //   With 20 tenths the last of six stages got 7 layers and was busy 93% of the time while the others waited for half of
  //   theirs: first tokens after 8.8 s, with 1 or 2 layers after 2.0.
  const int32_t tail_extra =
      (tail_tenths >= 0) ? tail_tenths
      : has_loop
          ? (has_dflash2 ? (adaptive_early_exit ? ((n_stages >= 4) ? 170 : 95) : 40) : 30)
          : (has_dflash2 ? ((n_stages >= 4) ? 100 : 20) : 0);

  // Prefix sum of weighted layer cost[0..L).
  std::vector<int32_t> pref(static_cast<size_t>(total_layers) + 1u, 0);
  for (int32_t l = 0; l < total_layers; ++l) {
    const int32_t w = (has_loop && l >= loop_start && l < loop_end) ? loop_layer_weight : 10;
    pref[static_cast<size_t>(l + 1)] = pref[static_cast<size_t>(l)] + w;
  }
  // Cut point `c` in (0, total_layers) is forbidden if it falls strictly inside (loop_start, loop_end).
  auto cut_valid = [&](int32_t c) noexcept -> bool {
    return !has_loop || c <= loop_start || c >= loop_end;
  };
  const int32_t min_stage0_end = (has_loop && loop_start == 0) ? loop_end : 1;
  const int32_t eff_stage0_cap = (stage0_max_layers > 0)
      ? std::clamp<int32_t>(stage0_max_layers, min_stage0_end, total_layers - (n_stages - 1))
      : 0;

  struct State {
    int32_t max_visits = std::numeric_limits<int32_t>::max();
    int64_t sum_sq_visits = std::numeric_limits<int64_t>::max();
    int32_t prev_cut = -1;
  };
  const int32_t L = total_layers;
  std::vector<std::vector<State>> dp(
      static_cast<size_t>(n_stages) + 1u,
      std::vector<State>(static_cast<size_t>(L) + 1u));
  dp[0][0] = State{0, 0, -1};

  for (int32_t s = 1; s <= n_stages; ++s) {
    const int32_t stage_extra = (s == n_stages) ? tail_extra : 0;
    for (int32_t e = s; e <= L; ++e) {
      if (e < L && !cut_valid(e)) continue;
      if (s == 1 && eff_stage0_cap > 0 && e > eff_stage0_cap) continue;
      State best{};
      for (int32_t p = s - 1; p < e; ++p) {
        if (p > 0 && !cut_valid(p)) continue;
        const State& prev = dp[static_cast<size_t>(s - 1)][static_cast<size_t>(p)];
        if (prev.max_visits == std::numeric_limits<int32_t>::max()) continue;
        const int32_t v = (pref[static_cast<size_t>(e)] - pref[static_cast<size_t>(p)]) + stage_extra;
        const int32_t mv = std::max(prev.max_visits, v);
        const int64_t sq = prev.sum_sq_visits + static_cast<int64_t>(v) * static_cast<int64_t>(v);
        if (mv < best.max_visits || (mv == best.max_visits && sq < best.sum_sq_visits)) {
          best.max_visits = mv;
          best.sum_sq_visits = sq;
          best.prev_cut = p;
        }
      }
      dp[static_cast<size_t>(s)][static_cast<size_t>(e)] = best;
    }
  }

  if (dp[static_cast<size_t>(n_stages)][static_cast<size_t>(L)].max_visits ==
      std::numeric_limits<int32_t>::max()) {
    err = "PP auto-split: failed to find valid non-straddling stage partition";
    return false;
  }

  out_layers.assign(static_cast<size_t>(n_stages), 0);
  int32_t cur = L;
  for (int32_t s = n_stages; s >= 1; --s) {
    const int32_t prev = dp[static_cast<size_t>(s)][static_cast<size_t>(cur)].prev_cut;
    out_layers[static_cast<size_t>(s - 1)] = cur - prev;
    cur = prev;
  }
  return true;
}

// Whose piece card 1 takes next. `left` holds how many pieces each reader still has to send, in the order they came; -1 when
// nobody has any. By arrival (0) one reader is read to his end before the next begins, so everybody behind a prompt of
// 25,000 tokens waits ten seconds for it. With two lanes (1) every other piece is the first comer's, and the ones between go
// to whoever has least left: he keeps at least half of the reading, and short prompts pass him.
enum class PpReadOrder : int32_t { kArrival = 0, kTwoLanes = 1 };
[[nodiscard]] inline int32_t pp_next_reader(std::span<const int32_t> left, PpReadOrder order, int64_t pieces_sent) noexcept {
  int32_t first = -1, shortest = -1;
  for (int32_t i = 0; i < static_cast<int32_t>(left.size()); ++i) {
    if (left[static_cast<size_t>(i)] <= 0) continue;
    if (first < 0) first = i;
    if (shortest < 0 || left[static_cast<size_t>(i)] < left[static_cast<size_t>(shortest)]) shortest = i;
  }
  return (order == PpReadOrder::kTwoLanes && (pieces_sent & 1) != 0) ? shortest : first;
}

// The split the cards themselves ask for. `busy_ms` is how long each stage worked, all kinds of work together, over the same
// stretch. A layer's price comes from the middle one of the stages before the last; what the last one worked beyond its
// layers is its drafting and scoring. Returns the split with that price, or nothing where a stage has not worked.
struct PpAskedSplit {
  std::vector<int32_t> layers;
  int32_t tail_tenths = 0;
  double busiest_now = 0.0, busiest_then = 0.0;  // the busiest stage's share of the time the busiest stage takes now
};
[[nodiscard]] inline std::optional<PpAskedSplit> pp_split_by_work(
    std::span<const int32_t> layers, std::span<const double> busy_ms,
    int32_t loop_start = 0, int32_t loop_end = 0, int32_t loop_layer_tenths = 10,
    int32_t loop_passes = 1, int32_t loop_min_passes = 0, float loop_exit_eps = 0.0f) {
  const size_t n = layers.size();
  if (n < 2 || busy_ms.size() != n) return std::nullopt;
  std::vector<double> tenths(n, 0.0);
  int32_t at = 0;
  for (size_t s = 0; s < n; ++s) {
    for (int32_t l = at; l < at + layers[s]; ++l) tenths[s] += (l >= loop_start && l < loop_end) ? loop_layer_tenths : 10;
    at += layers[s];
    if (!(busy_ms[s] > 0.0) || !(tenths[s] > 0.0)) return std::nullopt;
  }
  std::vector<double> price;
  for (size_t s = 0; s + 1 < n; ++s) price.push_back(busy_ms[s] / tenths[s]);
  std::nth_element(price.begin(), price.begin() + static_cast<ptrdiff_t>(price.size() / 2), price.end());
  const double tenth_ms = price[price.size() / 2];
  PpAskedSplit out;
  out.tail_tenths = static_cast<int32_t>(std::max(0.0, busy_ms[n - 1] / tenth_ms - tenths[n - 1]) + 0.5);
  std::string err;
  if (!compute_visit_weighted_pp_layers(at, static_cast<int32_t>(n), loop_start, loop_end, loop_passes, out.layers, err,
                                        /*has_dflash2=*/true, loop_min_passes, loop_exit_eps, 0, out.tail_tenths)) {
    return std::nullopt;
  }
  const auto busiest = [&](std::span<const int32_t> split) {
    double most = 0.0;
    int32_t from = 0;
    for (size_t s = 0; s < n; ++s) {
      double t = (s + 1 == n) ? out.tail_tenths : 0.0;
      for (int32_t l = from; l < from + split[s]; ++l) t += (l >= loop_start && l < loop_end) ? loop_layer_tenths : 10;
      from += split[s];
      most = std::max(most, t);
    }
    return most;
  };
  const double now = busiest(layers);
  out.busiest_now = 1.0;
  out.busiest_then = busiest(out.layers) / now;
  return out;
}

// Resolves how a target-model prefill chunk ending at `slot_pos` (length `chunk_n`,
// with `skipped` discarded leading rows under --dflash-live-tail) should update
// DFlash-2's context cursor and commit taps. Shared by single-GPU and PP tail stage.
enum class DFlashPrefillCommitAction : uint8_t {
  Commit = 0,
  Skip = 1,
  Error = 2,
};

struct DFlashPrefillCommitPlan {
  DFlashPrefillCommitAction action = DFlashPrefillCommitAction::Commit;
  int32_t next_df_ctx_pos = 0;
  int32_t next_df_from = 0;
  int32_t commit_skipped = 0;
};

[[nodiscard]] inline DFlashPrefillCommitPlan resolve_dflash_prefill_commit(
    int32_t df_ctx_pos,
    int32_t df_from,
    int32_t slot_pos,
    int32_t chunk_n,
    int32_t skipped,
    bool in_reach) noexcept {
  const int32_t chunk_start = slot_pos - chunk_n;
  const int64_t expected_pos = static_cast<int64_t>(df_ctx_pos) + static_cast<int64_t>(skipped);
  if (expected_pos == static_cast<int64_t>(chunk_start)) {
    return DFlashPrefillCommitPlan{
        DFlashPrefillCommitAction::Commit,
        df_ctx_pos,
        (skipped > 0) ? std::max(df_from, chunk_start) : df_from,
        skipped,
    };
  }
  if (expected_pos < static_cast<int64_t>(chunk_start)) {
    if (skipped > 0 || !in_reach) {
      return DFlashPrefillCommitPlan{
          DFlashPrefillCommitAction::Commit,
          chunk_start,
          chunk_start,
          0,
      };
    }
    return DFlashPrefillCommitPlan{
        DFlashPrefillCommitAction::Skip,
        df_ctx_pos,
        df_from,
        0,
    };
  }
  return DFlashPrefillCommitPlan{
      DFlashPrefillCommitAction::Error,
      df_ctx_pos,
      df_from,
      0,
  };
}

// Formats a PP stage failure message, preferring the first failing stage that
// reported a non-empty root-cause error over peer stages aborted by cascade.
[[nodiscard]] inline std::string format_pp_stage_failure(
    std::string_view prefix,
    const std::vector<uint8_t>& stage_ok,  // one byte per stage: stages write their own from their own thread
    const std::vector<std::string>& stage_errs) {
  const size_t n = std::min(stage_ok.size(), stage_errs.size());
  for (size_t si = 0u; si < n; ++si) {
    if (!stage_ok[si] && !stage_errs[si].empty()) {
      return std::string(prefix) + " " + std::to_string(si) + ": " + stage_errs[si];
    }
  }
  for (size_t si = 0u; si < n; ++si) {
    if (!stage_ok[si]) {
      return std::string(prefix) + " " + std::to_string(si) + ": aborted by peer stage";
    }
  }
  return {};
}

// Plans whether a PP prefix snapshot should be saved on `src_slot`.
// Unsynced DFlash-2 slots still save trunk KV (`out_save_df = false`) so tool-constrained
// and high-concurrency sessions keep their multi-turn trunk prefix cache across evictions.
[[nodiscard]] inline bool should_save_pp_prefix_snapshot(
    bool pp_active,
    int32_t prefix_snapshots,
    int32_t n_tok,
    int32_t slot_pos,
    bool slot_df_synced,
    bool& out_save_df) noexcept {
  out_save_df = false;
  if (!pp_active || prefix_snapshots <= 0 || n_tok < 256 || slot_pos != n_tok) return false;
  out_save_df = slot_df_synced;
  return true;
}

struct PrefixSnapshotReusePlan {
  int32_t tokens = 0;
  bool rides_df = false;
};

// Computes how many prefix tokens can be cloned from a GPU prefix snapshot (both synced
// `shas_df == true` and trunk-only `shas_df == false`) without violating SWA or DFlash-2
// ring bounds. When `!shas_df`:
//   - `!may_draft`: reuses full `common` trunk KV with zero step-back (`rides_df = false`).
//   - `may_draft && df_on && df_w > 0`: steps back to `min(common, prompt_len - df_w)` so
//     the trailing `df_w` tokens rebuild DFlash-2 SWA while preserving trunk KV.
[[nodiscard]] inline PrefixSnapshotReusePlan plan_prefix_snapshot_reuse(
    int32_t common,
    int32_t prompt_len,
    int32_t n_swa_layers,
    int32_t tgt_w,
    int32_t swa_start,
    int32_t swa_count,
    bool df_on,
    bool shas_df,
    bool may_draft,
    int32_t df_w,
    int32_t df_start,
    int32_t df_count) noexcept {
  if (common <= 0) return {};
  auto swa_ok = [&](int32_t keep) noexcept -> bool {
    if (n_swa_layers <= 0 || keep <= 0) return true;
    const int32_t swa_lo = (tgt_w > 0 && keep > tgt_w) ? (keep - tgt_w) : 0;
    return swa_lo >= swa_start && keep <= (swa_start + swa_count);
  };
  if (df_on && shas_df) {
    const int32_t df_lo = (df_w > 0 && common > df_w) ? (common - df_w) : 0;
    const bool df_ok = (df_w <= 0) || (df_lo >= df_start && common <= (df_start + df_count));
    if (df_ok && swa_ok(common)) {
      return PrefixSnapshotReusePlan{common, /*rides_df=*/true};
    }
  }
  if (!df_on || !may_draft || df_w <= 0) {
    return swa_ok(common) ? PrefixSnapshotReusePlan{common, /*rides_df=*/false}
                          : PrefixSnapshotReusePlan{};
  }
  const int32_t window_back = std::min<int32_t>(common, std::max<int32_t>(0, prompt_len - df_w));
  if (window_back <= 0 || !swa_ok(window_back)) return {};
  return PrefixSnapshotReusePlan{window_back, /*rides_df=*/false};
}

struct MusePpDFlash2CohortPlan {
  std::vector<MusePpMicroBatch> cohorts;
  int32_t max_cohort_streams = 0;
  int32_t per_stream_nodes = 0;
  int32_t max_cohort_rows = 0;
};

// Splits `n_streams` active DFlash-2 slots into K = min(n_streams, min(n_stages + 1, kMaxPpTreeCohorts))
// balanced pipeline cohorts and selects a uniform per-stream tree width V_b (>= 2) so every
// cohort fits inside `verify_bucket` and circulates through all PP stages + tail DFlash-2 draft
// without Little's-Law pipeline bubbles (K = N + 1 keeps Stages 0..N-1 100% fed while one
// cohort is in tail draft/compact!).
[[nodiscard]] inline MusePpDFlash2CohortPlan plan_pp_dflash2_cohorts(
    int32_t n_streams,
    int32_t n_stages,
    int32_t max_nodes_per_stream,
    int32_t verify_bucket,
    int32_t max_cohort_streams = 32) noexcept {
  MusePpDFlash2CohortPlan out{};
  if (n_streams <= 0 || n_stages <= 0 || max_nodes_per_stream <= 0 || max_cohort_streams <= 0) {
    return out;
  }
  const int32_t target_cohorts =
      (n_stages >= 2 && n_streams >= n_stages + 1) ? (n_stages + 1) : n_stages;
  const int32_t eff_stages = std::min<int32_t>(target_cohorts, kMaxPpTreeCohorts);
  const auto mbs = compute_pp_micro_batches(n_streams, eff_stages);
  if (mbs.empty()) return out;
  int32_t max_c = 0;
  for (const auto& mb : mbs) max_c = std::max(max_c, mb.count);
  if (max_c <= 0 || max_c > max_cohort_streams) return out;
  const int32_t tgt_bucket = (verify_bucket > 0) ? verify_bucket : 64;
  // At >= 3 streams/cohort (e.g. C=12..16 on PP=3), cap per-stream verify tree at 8 nodes
  // so each stream stays inside one 8-row shared-KV workgroup (1x KV read instead of 2x)
  // and keeps total cohort rows inside the fast M<=32 MLP/attention tile regime.
  const int32_t eff_max_nodes =
      (max_c >= 3) ? std::min<int32_t>(max_nodes_per_stream, 8) : max_nodes_per_stream;
  const auto layout = muse_tree::plan_batched_tree_layout(max_c, eff_max_nodes, tgt_bucket);
  if (layout.per_stream_nodes < 2) return out;
  out.cohorts = mbs;
  out.max_cohort_streams = max_c;
  out.per_stream_nodes = layout.per_stream_nodes;
  out.max_cohort_rows = max_c * layout.per_stream_nodes;
  return out;
}

// Adaptive DFlash-2 tree-speculation vs batched-AR crossover policy.
// At high concurrency where per-stream tree width collapses (e.g. V_b <= 3 on single-GPU
// or V_b <= 4 / C > 8*N on PP=N), speculative verification + DFlash-2 draft + KV compact
// yield <1 token per trunk GEMM row while pure batched AR yields 1.0 token/row with zero
// draft/compact overhead. Defined once here and composed by serve + tests.
struct SpecCrossoverPolicy {
  int32_t spec_min_verify_nodes = 0;  // 0 = auto (2); >=2 explicit floor
  int32_t pp_spec_max_conc = -1;      // -1 = auto (0 / uncapped on PP); >0 explicit cap
};

struct SpecCrossoverDecision {
  bool allow_tree_spec = false;
  int32_t effective_min_verify_nodes = 2;
  int32_t effective_pp_max_conc = 0;  // 0 = uncapped / N/A
};

[[nodiscard]] inline constexpr SpecCrossoverDecision evaluate_dflash2_spec_crossover(
    int32_t active_streams,
    int32_t per_stream_nodes,
    bool pp_active,
    const SpecCrossoverPolicy& policy,
    int32_t pp_stages = 3) noexcept {
  SpecCrossoverDecision d{};
  d.effective_min_verify_nodes = (policy.spec_min_verify_nodes > 0)
      ? ((policy.spec_min_verify_nodes < 2) ? 2 : policy.spec_min_verify_nodes)
      : 2;
  (void)pp_stages;
  if (pp_active) {
    d.effective_pp_max_conc = (policy.pp_spec_max_conc < 0) ? 0 : policy.pp_spec_max_conc;
  }
  const bool conc_ok =
      !pp_active || (d.effective_pp_max_conc == 0) || (active_streams <= d.effective_pp_max_conc);
  d.allow_tree_spec =
      (active_streams >= 2) && conc_ok && (per_stream_nodes >= d.effective_min_verify_nodes);
  return d;
}

// Reads in the decode ring. A read piece goes ahead of a waiting tree, but only so many
// times in a row. The limit is a count and not the number of pieces in flight: the pipeline backs up behind its
// slowest stage before it is full, and a tree waiting for it to fill would wait until every read is over.
inline constexpr int32_t kPpRingReadsPerTree = 16;
// How many read pieces may pass the writer who waits. fixed > 0: so many. 0: one for each reader in line. -N: as many as
// bring the oldest read through within N of the writers' rounds, so it is never held longer and never takes them all.
[[nodiscard]] inline constexpr int32_t pp_ring_reads_per_tree(int32_t fixed, size_t readers_waiting, size_t oldest_pieces) noexcept {
  if (fixed > 0) return fixed;
  const size_t want = fixed == 0 ? readers_waiting : (oldest_pieces + static_cast<size_t>(-fixed) - 1u) / static_cast<size_t>(-fixed);
  return static_cast<int32_t>(std::clamp<size_t>(want, 1u, 16u));
}
[[nodiscard]] inline constexpr bool pp_ring_tree_goes_first(int32_t pieces_since_tree, int32_t reads_per_tree) noexcept {
  return pieces_since_tree >= reads_per_tree;
}

// Rows per read piece. A stage should finish a piece about as fast as a tree, or everything behind it waits
// at every stage; below 32 rows a stage's fixed cost is spread too thin. Below 64 rows a piece also keeps
// the exact INT8 activations.
[[nodiscard]] inline constexpr int32_t pp_ring_read_rows(int32_t max_cohort_rows) noexcept {
  return std::clamp<int32_t>(max_cohort_rows, 32, 48);
}

// On the PP DFlash-2 tail stage, prefer drafting while the pipeline is still priming
// (in_flight < n_stages) so Stages 0..N-2 never starve, and prefer verifying once the
// pipeline is full (in_flight >= n_stages) or the inbound edge queue is full (>= 2) so
// Stage N-2 never stalls on backpressure behind a DFlash-2 draft pass.
[[nodiscard]] inline constexpr bool should_pp_tail_verify_first(
    size_t inbound_verify_q_size,
    int32_t in_flight,
    int32_t n_stages,
    bool draft_q_empty,
    bool drain_req) noexcept {
  if (inbound_verify_q_size == 0u) return false;
  if (drain_req || draft_q_empty) return true;
  return (inbound_verify_q_size >= 2u) || (in_flight >= n_stages);
}

// Computes an upper bound on Stage 0's trunk layer count when a GPU-resident
// BF16 vision tower shares Stage 0 VRAM with token embeddings and KV cache.
// Returns 0 (unconstrained) whenever Stage 0 has plenty of VRAM (e.g. >=24 GiB)
// or inputs are unset; on constrained GPUs (e.g. 10-12 GiB RTX 3080), reserves
// space for vision + embeddings/context + KV headroom so `--pp-layers auto`
// does not starve Stage 0 down to bottleneck_kv_tokens == 0.
[[nodiscard]] inline constexpr int32_t compute_pp_stage0_max_layers_for_vision(
    size_t stage0_vram_bytes,
    size_t vision_weights_bytes,
    size_t approx_embed_and_overhead_bytes,
    size_t approx_layer_bytes,
    int32_t total_layers,
    int32_t n_stages,
    size_t min_kv_headroom_bytes = (2560ull << 20)) noexcept {
  if (stage0_vram_bytes == 0u || vision_weights_bytes == 0u || approx_layer_bytes == 0u ||
      total_layers <= 1 || n_stages < 2 || n_stages > total_layers) {
    return 0;
  }
  const size_t fixed_bytes =
      vision_weights_bytes + approx_embed_and_overhead_bytes + min_kv_headroom_bytes;
  if (stage0_vram_bytes <= fixed_bytes) return 1;
  const size_t avail_for_layers = stage0_vram_bytes - fixed_bytes;
  const size_t fit_layers = avail_for_layers / approx_layer_bytes;
  if (fit_layers >= static_cast<size_t>(total_layers)) return 0;
  const int32_t max_allowed = total_layers - (n_stages - 1);
  return std::clamp<int32_t>(static_cast<int32_t>(fit_layers), 1, max_allowed);
}

// Selects the optimal verify row bucket per cohort on PP>=4 DFlash-2 rings:
//  - C=1 (auto bucket): M<=32 keeps fast sm_86 verify tiles and halves inter-stage
//    PCIe activation + tap hops (+78% measured on 4x RTX 3080 PCIe x1)
//  - 2 <= B <= 32 with compact draft_block<=8: stay in M<=32 fast verify tiles
//    (up to 8 cohorts of c=4 x V_b=8 at B=32 on PP=4, +50% at C=8 and +3% at C=32)
//  - B > 32 (e.g. B=48..64 on PP8): pack up to 8 streams/cohort at V_b=8 (M=48..64)
//    so tail DFlash-2 draft + 202k lm_head weight reads amortize across 6..8 streams per cohort!
[[nodiscard]] inline constexpr int32_t effective_pp_dflash2_verify_bucket(
    int32_t n_streams, int32_t n_stages, int32_t verify_bucket, int32_t draft_block) noexcept {
  const int32_t tgt_b = (verify_bucket > 0) ? verify_bucket : 64;
  if (n_stages >= 4 && tgt_b == 64) {
    if (n_streams == 1) return 32;
    if (draft_block > 0 && draft_block <= 8 && n_streams > 1 && n_streams <= 32) {
      return 32;
    }
  }
  return tgt_b;
}

// Computes the effective stage argument passed to plan_pp_dflash2_cohorts (which adds +1
// for Little's-Law tail draft overlap up to kMaxPpTreeCohorts). Returns n_stages whenever
// K = min(n_stages + 1, kMaxPpTreeCohorts) cohorts can hold n_streams at <= max_c_target
// streams/cohort, and scales up to kMaxPpTreeCohorts above that.
[[nodiscard]] inline constexpr int32_t target_pp_dflash2_ring_cohorts(
    int32_t n_streams, int32_t n_stages, int32_t eff_verify_bucket) noexcept {
  if (n_stages < 4 || n_streams <= 0) return n_stages;
  const int32_t tgt_b = (eff_verify_bucket > 0) ? eff_verify_bucket : 64;
  const int32_t max_c_target = std::clamp<int32_t>(tgt_b / 8, 1, 8);
  const int32_t base_cohorts = std::min<int32_t>(n_stages + 1, kMaxPpTreeCohorts);
  if (n_streams <= base_cohorts * max_c_target) return n_stages;
  const int32_t needed = (n_streams + max_c_target - 1) / max_c_target;
  return std::clamp<int32_t>(needed - 1, n_stages, kMaxPpTreeCohorts);
}

// Rows a caller may write in `rounds` rounds of a ring: at most one tree a round, never past its own last word by more
// than the tree that lands it, never past the context.
[[nodiscard]] inline constexpr int32_t ring_rows_to_hold(
    int32_t rounds, int32_t tree_rows, int32_t words_left, int32_t context_left) noexcept {
  const int64_t rows = static_cast<int64_t>(std::max(1, rounds)) * std::max(1, tree_rows);
  const int64_t to_end = static_cast<int64_t>(std::max(0, words_left)) + std::max(1, tree_rows);
  return static_cast<int32_t>(std::max<int64_t>(1, std::min({rows, to_end, static_cast<int64_t>(context_left)})));
}

// How a ring seats its callers: how many groups travel, and how wide each caller's tree is.
// groups > 0 fixes the number of groups; 0 follows the stage count (N + 1). When the last card does more work per
// group than the others (it drafts, checks and scores), fewer and larger groups spread its fixed cost over more callers.
// Four to eight cards: one of them, mostly the last, which checks and drafts for every group, sets the pace. A round takes
// about as many of its visits as there are cards, up to six, and each group past that only stands in line. Callers share
// groups instead: the smallest size of 1, 2, 4 or 8, the row counts the kernels are cut for, that keeps the ring short.
// Two more groups are worth their wait where a larger group would cut each caller's tree from 16 nodes to 8.
inline constexpr int32_t kPpRingGroupsFit = -1;
[[nodiscard]] inline constexpr int32_t pp_ring_groups_that_fit(int32_t n_streams, int32_t n_stages) noexcept {
  if (n_streams <= 1 || n_stages < 4) return std::max<int32_t>(1, n_streams);
  // On deep pipelines (PP >= 6, e.g. PP8 tail1), Stage N-1's fixed per-visit DFlash-2 draft +
  // 202k lm_head work (~10 trunk-layer equivalents) saturates past 4..6 cohort visits per round:
  //   C=1..4   -> size=1 (1..4 groups, V_b=16..32)
  //   C=5..8   -> size=2 (3..4 groups of c=2, V_b=16, M=32)
  //   C=9..24  -> size=4 (3..6 groups of c=3..4, V_b=8, M=24..32)
  //   C=25..64 -> size=8 (4..8 groups of c=6..8, V_b=8, M=48..64)
  // For PP=4..5, preserve the exact prior caps (alone=n_stages, shared=n_stages+2).
  const int32_t cap_s1 = (n_stages >= 6) ? 4 : std::min<int32_t>(n_stages, 6);
  const int32_t cap_s2 = (n_stages >= 6) ? 4 : std::min<int32_t>(n_stages + 2, 8);
  const int32_t cap_s4 = (n_stages >= 6) ? 6 : std::min<int32_t>(n_stages + 2, 8);
  int32_t size = 1;
  if ((n_streams + size - 1) / size > cap_s1) size = 2;
  if ((n_streams + size - 1) / size > cap_s2) size = 4;
  if ((n_streams + size - 1) / size > cap_s4) size = 8;
  return std::max<int32_t>(1, (n_streams + size - 1) / size);
}

// Nodes of each caller's tree in a group of `callers`, so that a visit carries about 32 rows. A card pays 10 to 12 ms for
// any visit (it reads its share of the weights once), next to nothing more up to 32 rows, and 0.3 ms a row past them.
[[nodiscard]] inline constexpr int32_t pp_ring_tree_nodes(int32_t callers) noexcept { return callers <= 2 ? 16 : callers <= 4 ? 8 : 4; }

// groups > 0 asks for that many, kPpRingGroupsFit for the rule above, 0 for one group a stage and one more.
[[nodiscard]] inline MusePpDFlash2CohortPlan plan_pp_dflash2_ring(
    int32_t n_streams, int32_t n_stages, int32_t max_nodes_per_stream, int32_t verify_bucket,
    int32_t draft_block, int32_t groups, int32_t max_cohort_streams) noexcept {
  if (groups == kPpRingGroupsFit) groups = (n_stages >= 4 && n_stages <= 8) ? pp_ring_groups_that_fit(n_streams, n_stages) : 0;
  const int32_t bucket = effective_pp_dflash2_verify_bucket(n_streams, n_stages, verify_bucket, draft_block);
  if (groups <= 0 || n_streams < 2) {
    return plan_pp_dflash2_cohorts(n_streams, target_pp_dflash2_ring_cohorts(n_streams, n_stages, bucket),
                                   max_nodes_per_stream, bucket, max_cohort_streams);
  }
  const int32_t k = std::clamp<int32_t>(groups, 1, std::min<int32_t>(n_streams, kMaxPpTreeCohorts));
  const int32_t per_group = (n_streams + k - 1) / k;
  const int32_t rows = std::max<int32_t>(bucket, muse_tree::verify_bucket_for_nodes(std::min<int32_t>(per_group * 8, 256)));
  // plan_pp_dflash2_cohorts seats one group more than the stage count it is given, once there are three or more.
  return plan_pp_dflash2_cohorts(n_streams, (k >= 3) ? k - 1 : k, max_nodes_per_stream, rows, max_cohort_streams);
}

}  // namespace kps::keel::muse_pp
