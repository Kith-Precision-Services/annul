// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Pure-CPU pipeline-parallel (PP) stage planning & math helpers shared across
// MuseGlimmerEngine, annul_muse_serve, and host unit tests.

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::muse_pp {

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

}  // namespace kps::keel::muse_pp
