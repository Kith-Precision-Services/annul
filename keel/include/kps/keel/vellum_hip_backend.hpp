// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Clean-Room Vellum HIP Backend ABI.
//
// Defines the backend boundary for Vellum (Inkling-2-Mini 24->48 looped MoE +
// DSpark Block-8 Recurrent Markov drafter) on AMD ROCm/HIP UMA devices.
// Shaped natively for:
//   - Multi-owner mixed prefill + decode in a single GPU dispatch
//     (K_d = 0..8 decode/verify owners + K_p = 0..8 aligned prefill owners)
//   - Batched multi-owner DSpark proposals (`dspark_draft_many` for K = 1..8)
//   - Explicit per-slot KV / ShortConv snapshot, commit, rollback, and
//     monotonic 64-bit scope fencing
//   - Mix-a padded-down MoE expert contract (logical_inter=1152, stored=1280)

#pragma once

#include "kps/keel/ring_rows.hpp"
#include "kps/keel/turboquant_kv.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel {

inline constexpr int32_t kVellumMaxSlots = 64;
inline constexpr int32_t kVellumMaxDecodeOwners = 64;
inline constexpr int32_t kVellumMaxPrefillOwners = 16;
inline constexpr int32_t kVellumMaxDecodeRowsPerOwner = 16;
inline constexpr size_t kVellumSconvTraceSlots =
    static_cast<size_t>(kVellumMaxDecodeRowsPerOwner) + 1u;
inline constexpr int32_t kVellumMaxSoloSpecBlock = 16;
inline constexpr int32_t kVellumMaxSoloSpecCarryK = 8;

// Optional draft fusion must leave room for the OS, arena slab rounding
// and worker scratch. Missing memory information cannot authorize a copy.
[[nodiscard]] constexpr bool solospec_merge_fits(uint64_t available, uint64_t slab,
                                                 uint64_t output, uint64_t workers) noexcept {
  constexpr uint64_t reserve = 2ull << 30;
  if (!slab || available <= reserve) return false;
  available -= reserve;
  if (slab >= available) return false;
  available -= slab;
  return workers < available && output <= available - workers;
}
inline constexpr int32_t kVellumMaxSoloSpecTopK = 20;
inline constexpr int32_t kVellumPrefillAlign = 128;
inline constexpr int32_t kVellumMaxPurePrefillRows = 8192;
inline constexpr int32_t kVellumMaxMixedPrefillRows = 2048;
// Share the projection budget, never the owners' resident SWA histories.
[[nodiscard]] constexpr int32_t inkwell_group_rows(int32_t capacity, int32_t owners,
                                                   int32_t guard) noexcept {
  if (owners < 2 || owners > 4 || capacity < owners * kVellumPrefillAlign || guard <= 0)
    return 0;
  return std::min({kVellumMaxMixedPrefillRows, guard, capacity / owners}) /
         kVellumPrefillAlign * kVellumPrefillAlign;
}
inline constexpr int32_t kVellumMaxDSparkDraft = 7;
inline constexpr int32_t kVellumDSparkBlockSize = 8;
inline constexpr int32_t kVellumDSparkTapCount = 4;
inline constexpr int32_t kVellumMaxPhysLayers = 48;
inline constexpr int32_t kVellumMaxExperts = 256;
inline constexpr int32_t kVellumMaxDSparkLayers = 8;
inline constexpr int32_t kVellumMaxDSparkTaps = 8;

// GGUF numeric quantization format IDs used by Vellum checkpoints.
enum class VellumQuantFormat : uint32_t {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q8_0 = 8,
  IQ2_XXS = 16,
  IQ3_S = 21,
  IQ2_S = 22,
  BF16 = 30,
  MXFP4 = 39,
};

[[nodiscard]] constexpr bool is_iq_expert_format(VellumQuantFormat fmt) noexcept {
  return fmt == VellumQuantFormat::IQ2_XXS || fmt == VellumQuantFormat::IQ2_S ||
         fmt == VellumQuantFormat::IQ3_S;
}

[[nodiscard]] constexpr size_t quant_block_elements(VellumQuantFormat fmt) noexcept {
  switch (fmt) {
    case VellumQuantFormat::F32:
    case VellumQuantFormat::F16:
    case VellumQuantFormat::BF16:
      return 1;
    case VellumQuantFormat::Q4_0:
    case VellumQuantFormat::Q8_0:
    case VellumQuantFormat::MXFP4:
      return 32;
    case VellumQuantFormat::IQ2_XXS:
    case VellumQuantFormat::IQ3_S:
    case VellumQuantFormat::IQ2_S:
      return 256;
  }
  return 0;
}

[[nodiscard]] constexpr size_t quant_block_bytes(VellumQuantFormat fmt) noexcept {
  switch (fmt) {
    case VellumQuantFormat::F32:
      return 4;
    case VellumQuantFormat::F16:
    case VellumQuantFormat::BF16:
      return 2;
    case VellumQuantFormat::Q4_0:
      return 18;
    case VellumQuantFormat::Q8_0:
      return 34;
    case VellumQuantFormat::MXFP4:
      return 17;
    case VellumQuantFormat::IQ2_XXS:
      return 66;
    case VellumQuantFormat::IQ3_S:
      return 110;
    case VellumQuantFormat::IQ2_S:
      return 82;
  }
  return 0;
}

[[nodiscard]] constexpr size_t quant_row_bytes(VellumQuantFormat fmt, size_t cols) noexcept {
  const size_t blk_elems = quant_block_elements(fmt);
  const size_t blk_bytes = quant_block_bytes(fmt);
  if (blk_elems == 0 || (cols % blk_elems) != 0) return 0;
  return (cols / blk_elems) * blk_bytes;
}

// Explicit Vellum Mix-a padded-down MoE contract:
// Logical intermediate width is 1152 (not divisible by IQ's 256-element superblock),
// so down-projection rows are zero-padded to 1280 (5 x 256 superblocks) on disk.
struct VellumMixADownContract {
  int32_t hidden = 2304;
  int32_t logical_inter = 1152;
  int32_t stored_inter = 1280;
  int32_t n_experts = 128;

  [[nodiscard]] constexpr bool matches_down_tensor(
      VellumQuantFormat gu_fmt,
      VellumQuantFormat dn_fmt,
      uint64_t ne0_stored_inter,
      uint64_t ne1_hidden,
      uint64_t ne2_experts,
      size_t expert_dn_stride_bytes) const noexcept {
    if (!is_iq_expert_format(gu_fmt) || !is_iq_expert_format(dn_fmt)) return false;
    if (ne0_stored_inter != static_cast<uint64_t>(stored_inter)) return false;
    if (ne1_hidden != static_cast<uint64_t>(hidden)) return false;
    if (ne2_experts != static_cast<uint64_t>(n_experts)) return false;
    const size_t expected_stride =
        static_cast<size_t>(hidden) * quant_row_bytes(dn_fmt, static_cast<size_t>(stored_inter));
    return expert_dn_stride_bytes == expected_stride;
  }
};

// Target model architecture geometry (Inkling-2-Mini 24 physical -> 48 looped visits).
struct VellumArchConfig {
  int32_t n_phys_layers = 24;
  int32_t n_visits = 48;
  int32_t loop_start = 4;
  int32_t loop_end = 20;
  int32_t loop_repeats = 3;
  int32_t hidden = 2304;
  int32_t inter = 1152;
  int32_t stored_down_inter = 1280;
  int32_t n_experts = 128;
  int32_t top_k = 8;
  int32_t n_q_heads = 24;
  int32_t n_kv_heads = 8;
  int32_t head_dim = 128;
  int32_t d_rel = 16;
  int32_t rel_extent = 1024;
  int32_t swa_window = 1024;
  int32_t swa_ring = 1024;
  int32_t shortconv_taps = 4;
  int32_t vocab_size = 200058;
  int32_t eos_token_id = 0;
  float rms_eps = 1e-6f;
  float qk_l2_clip = 22.627417f;
  float rel_l2_clip = 8.0f;
  float logit_softcap = 30.0f;
  float route_scale = 1.0f;
  bool mixa_padded_down = false;
  bool is_looped = true;
  int32_t attn_res_block_size = 6;
  int32_t vocab_padded = 201024;
  int32_t vocab_unpadded = 200058;
  uint32_t log_scale_floor = 8192;
  float log_scale_alpha = 0.1f;
  float situ_beta = 4.0f;
  float situ_linear_beta = 25.0f;
  bool has_ragged_experts = false;
  std::array<int32_t, kVellumMaxPhysLayers> layer_n_experts{};
  std::array<int32_t, kVellumMaxPhysLayers> layer_inter{};
  std::array<int32_t, kVellumMaxPhysLayers> layer_n_q_heads{};
  std::array<int32_t, kVellumMaxPhysLayers> layer_n_kv_heads{};
  std::array<bool, kVellumMaxPhysLayers> layer_is_swa{};

  [[nodiscard]] constexpr int32_t experts_for_layer(int32_t layer) const noexcept {
    if (layer >= 0 && layer < kVellumMaxPhysLayers &&
        layer_n_experts[static_cast<size_t>(layer)] > 0) {
      return layer_n_experts[static_cast<size_t>(layer)];
    }
    return n_experts;
  }

  [[nodiscard]] constexpr int32_t inter_for_layer(int32_t layer) const noexcept {
    if (layer >= 0 && layer < kVellumMaxPhysLayers &&
        layer_inter[static_cast<size_t>(layer)] > 0) {
      return layer_inter[static_cast<size_t>(layer)];
    }
    return inter;
  }

  [[nodiscard]] constexpr bool valid() const noexcept {
    if (n_phys_layers <= 0 || n_phys_layers > kVellumMaxPhysLayers) return false;
    if (is_looped ? (n_visits < n_phys_layers) : (n_visits != n_phys_layers)) return false;
    if (hidden <= 0 || inter <= 0 || stored_down_inter < inter) return false;
    if (n_experts <= 0 || n_experts > kVellumMaxExperts || top_k <= 0 || top_k > n_experts) {
      return false;
    }
    if (has_ragged_experts) {
      for (int32_t l = 0; l < n_phys_layers; ++l) {
        const int32_t e = layer_n_experts[static_cast<size_t>(l)];
        if (e < top_k || e > n_experts || e > kVellumMaxExperts) return false;
      }
    }
    if (n_q_heads <= 0 || n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0) return false;
    if (head_dim <= 0 || vocab_size <= 0 || attn_res_block_size <= 0) return false;
    if (vocab_padded > 0 && vocab_unpadded > 0 && vocab_unpadded > vocab_padded) return false;
    if (swa_window <= 0 || swa_ring < swa_window || (swa_ring % 64) != 0) return false;
    return true;
  }
};

// DSpark Block-8 Recurrent Markov drafter geometry (supports Vellum v1/v2 and Inkwell v2).
struct VellumDSparkConfig {
  int32_t n_layers = 3;
  int32_t hidden = 2304;
  int32_t inter = 9216;
  int32_t n_q_heads = 24;
  int32_t n_kv_heads = 8;
  int32_t head_dim = 128;
  int32_t block_size = kVellumDSparkBlockSize;
  int32_t markov_rank = 256;
  int32_t swa_window = 1024;
  float rope_theta = 10000.0f;
  std::array<int32_t, kVellumDSparkTapCount> tap_visits{5, 23, 41, 47};
  std::array<bool, 3> layer_is_swa{true, false, true};

  // Extended Inkwell DSpark v2 metadata (5 layers, 8 taps, full RoPE 128, Markov head).
  bool is_inkwell_v2 = false;
  bool has_markov_context = false;
  bool has_confidence_head = false;
  bool sample_from_anchor = false;
  int32_t rope_dims = 64;
  int32_t n_taps = kVellumDSparkTapCount;
  std::array<int32_t, kVellumMaxDSparkTaps> target_taps{5, 23, 41, 47};
  std::array<bool, kVellumMaxDSparkLayers> all_layer_is_swa{true, false, true};
  int32_t vocab_padded = 201024;
  int32_t vocab_unpadded = 200058;
  float logit_softcap = 30.0f;

  [[nodiscard]] constexpr bool is_swa_layer(int32_t l) const noexcept {
    if (l < 0 || l >= n_layers || l >= kVellumMaxDSparkLayers) return false;
    if (!is_inkwell_v2 && n_layers <= 3) return layer_is_swa[static_cast<size_t>(l)];
    return all_layer_is_swa[static_cast<size_t>(l)];
  }
};

// Optional precompiled Apache-2.0 Loom attention HSACO module paths.
struct VellumLoomAttentionPaths {
  std::string far_low_hsaco;
  std::string far_high_hsaco;
  std::string near_merge_hsaco;
  std::string swa_hsaco;
};

struct VellumHipInitOptions {
  int32_t device_ordinal = 0;
  int32_t max_slots = 8;
  int32_t max_ctx_per_slot = 1048576;
  uint32_t kv_pool_tokens = 0;  // 0 = default sizing from max_ctx_per_slot; >0 = shared global KV pool token override
  int32_t kv_page_tokens = 64;
  int32_t swa_ring_tokens = 1024;
  // Optional explicit shared Global KV pool capacity in tokens across all active lanes.
  // 0 = auto-size from max_slots * compute_glob_ctx_cap(global_kv_quant).
  int64_t total_global_kv_tokens = 0;
#if defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_CUDA_KV_VMM) || defined(ANNUL_HAS_CATALYST_METAL)
  bool elastic_global_kv = true;
#else
  bool elastic_global_kv = false;
#endif
  size_t uma_slab_bytes = 256ull * 1024ull * 1024ull;
  bool enable_hip_graphs = true;
  bool allow_mixa_padded_down = true;
  bool enable_dspark = true;
  bool deterministic_math = false;
  tq_kv::VellumKvQuantMode global_kv_quant = tq_kv::VellumKvQuantMode::FP16;
  VellumLoomAttentionPaths loom_paths{};
  std::string catalyst_hsaco_path{};
  int32_t ink_prefill_rows = 0;
};

struct VellumHipDeviceInfo {
  int32_t device_ordinal = 0;
  std::string gcn_arch_name;
  int32_t compute_units = 0;
  int32_t wavefront_size = 32;
  bool is_uma = false;
  uint64_t total_vram_bytes = 0;
  uint64_t free_vram_bytes = 0;
};

struct VellumSlotState {
  bool allocated = false;
  uint64_t scope_id = 0;
  int32_t seq_len = 0;
  int32_t max_ctx = 0;
  bool has_snapshot = false;
  int32_t snap_seq_len = 0;
  int32_t dspark_ctx_len = 0;
  uint64_t kv_generation = 0;
  uint32_t kv_pages_resident = 0;
  RingRows swa{};
};

// One decode or speculative-verify owner span inside a mixed GPU frame.
struct VellumDecodeSpan {
  int32_t slot = -1;
  int32_t first_pos = 0;
  int32_t n_rows = 0;
  std::span<const int32_t> tokens{};
  bool speculative_verify = false;
  // Optional SoloSpec tree-verification topology (active only when is_tree == true).
  // Node 0 is always the pending root (tree_parent[0] = -1, tree_pos[0] = first_pos,
  // tree_ancestry[0] = 1u). Every node u > 0 has tree_parent[u] in [0, u - 1].
  bool is_tree = false;
  std::array<int8_t, kVellumMaxDecodeRowsPerOwner> tree_parent{};
  std::array<int32_t, kVellumMaxDecodeRowsPerOwner> tree_pos{};
  std::array<uint32_t, kVellumMaxDecodeRowsPerOwner> tree_ancestry{};
  bool prompt_reuse = false;

  [[nodiscard]] constexpr bool linear_prompt_chain() const noexcept {
    if (!prompt_reuse || !is_tree || !speculative_verify || n_rows < 1 ||
        n_rows > kVellumMaxDecodeRowsPerOwner) return false;
    for (int32_t i = 0; i < n_rows; ++i) {
      if (tree_parent[i] != i - 1 || int64_t(tree_pos[i]) != int64_t(first_pos) + i ||
          tree_ancestry[i] != (1u << (i + 1)) - 1u) return false;
    }
    return true;
  }
};

// One 128-aligned prefill owner span inside a mixed GPU frame.
struct VellumPrefillSpan {
  int32_t slot = -1;
  int32_t first_pos = 0;
  int32_t n_rows = 0;
  std::span<const int32_t> tokens{};
  bool emit_last_logit = false;
};

// Unified single-dispatch GPU frame supporting:
//   - Pure multi-owner decode / DSpark verify: K_d in 1..8, K_p == 0
//   - Pure multi-owner prefill:               K_d == 0,     K_p in 1..8 (<= 8192 rows)
//   - Mixed decode + multi-prefill:           K_d in 1..8,  K_p in 1..8 (prefill <= 2048 rows)
struct VellumMixedFrame {
  int32_t decode_owners = 0;
  int32_t prefill_owners = 0;
  std::array<VellumDecodeSpan, kVellumMaxDecodeOwners> decode{};
  std::array<VellumPrefillSpan, kVellumMaxPrefillOwners> prefill{};

  [[nodiscard]] constexpr int32_t total_decode_rows() const noexcept {
    int32_t total = 0;
    for (int32_t i = 0; i < decode_owners && i < kVellumMaxDecodeOwners; ++i) {
      total += decode[static_cast<size_t>(i)].n_rows;
    }
    return total;
  }

  [[nodiscard]] constexpr int32_t total_prefill_rows() const noexcept {
    int32_t total = 0;
    for (int32_t i = 0; i < prefill_owners && i < kVellumMaxPrefillOwners; ++i) {
      total += prefill[static_cast<size_t>(i)].n_rows;
    }
    return total;
  }

  [[nodiscard]] constexpr int32_t total_logit_rows() const noexcept {
    int32_t total = total_decode_rows();
    for (int32_t i = 0; i < prefill_owners && i < kVellumMaxPrefillOwners; ++i) {
      if (prefill[static_cast<size_t>(i)].emit_last_logit) ++total;
    }
    return total;
  }

  [[nodiscard]] constexpr bool validate(int32_t max_slots) const noexcept {
    if (max_slots <= 0 || max_slots > kVellumMaxSlots) return false;
    if (decode_owners < 0 || decode_owners > kVellumMaxDecodeOwners) return false;
    if (prefill_owners < 0 || prefill_owners > kVellumMaxPrefillOwners) return false;
    if (decode_owners == 0 && prefill_owners == 0) return false;

    uint64_t used_slot_mask = 0;
    bool any_proposal = false;
    for (int32_t i = 0; i < decode_owners; ++i) {
      const auto& d = decode[static_cast<size_t>(i)];
      if (d.slot < 0 || d.slot >= max_slots) return false;
      const uint64_t bit = 1ull << static_cast<uint64_t>(d.slot);
      if ((used_slot_mask & bit) != 0) return false;
      used_slot_mask |= bit;
      if (d.first_pos < 0 || d.n_rows < 1 || d.n_rows > kVellumMaxDecodeRowsPerOwner) {
        return false;
      }
      if (d.tokens.size() != static_cast<size_t>(d.n_rows)) return false;
      if (d.prompt_reuse != decode[0].prompt_reuse) return false;
      if (d.prompt_reuse) {
        if (decode_owners > 4 || !d.linear_prompt_chain() ||
            (decode_owners > 1 && prefill_owners != 0)) return false;
        any_proposal |= d.n_rows > 1;
      } else if (d.n_rows != decode[0].n_rows) {
        return false;
      }
    }
    if (decode_owners && decode[0].prompt_reuse && !any_proposal) return false;

    const bool pure_prefill = (decode_owners == 0);
    int32_t prefill_total = 0;
    for (int32_t i = 0; i < prefill_owners; ++i) {
      const auto& p = prefill[static_cast<size_t>(i)];
      if (p.slot < 0 || p.slot >= max_slots) return false;
      const uint64_t bit = 1ull << static_cast<uint64_t>(p.slot);
      if ((used_slot_mask & bit) != 0) return false;
      used_slot_mask |= bit;
      if (p.first_pos < 0 || p.n_rows < 1) return false;
      if (!pure_prefill) {
        if (p.n_rows < kVellumPrefillAlign || (p.n_rows % kVellumPrefillAlign) != 0) return false;
      }
      if (p.tokens.size() != static_cast<size_t>(p.n_rows)) return false;
      prefill_total += p.n_rows;
    }

    const int32_t prefill_cap =
        (decode_owners > 0) ? kVellumMaxMixedPrefillRows : kVellumMaxPurePrefillRows;
    if (prefill_total > prefill_cap) return false;
    return true;
  }
};

struct VellumForwardOutput {
  // Row-major [total_logit_rows(), vocab_size] FP32 logits written by backend.
  // May point to device-mapped pinned memory to avoid extra host copies.
  std::span<float> logits{};
  bool capture_dspark_taps = true;
  double gpu_ms = 0.0;
  bool graph_replayed = false;
  // Optional [total_logit_rows()] device-computed argmax token IDs over [0, vocab_unpadded).
  std::span<int32_t> argmax_ids{};
  bool skip_logits_d2h = false;
  bool argmax_ready = false;
  // Optional GPU-computed top-K soft-carry for SoloSpec verify rows (eliminates both
  // greedy hard-carry poisoning and host full-vocab scans in sampled mode).
  int32_t carry_top_k_req = 0;
  std::span<int32_t> carry_tok_ids{};
  std::span<float> carry_logprobs{};
  bool carry_topk_ready = false;
};

struct VellumSlotCommit {
  int32_t slot = -1;
  int32_t accepted_tokens = 0;
  // Optional tree-verify commit metadata:
  //   commit_trace_idx < 0 => linear chain (trace slot == accepted_tokens)
  //   commit_trace_idx >= 0 => tree node trace slot (0 = rollback, 1 + node_idx)
  //   path_len > 0 => compact KV entries from snap_seq_len + path_nodes[d] to snap_seq_len + d
  //   spec_rows_written > 0 => restore SWA rollback across [accepted_tokens, spec_rows_written)
  int32_t commit_trace_idx = -1;
  int32_t path_len = 0;
  int32_t spec_rows_written = 0;
  std::array<int8_t, kVellumMaxDecodeRowsPerOwner> path_nodes{};
};

// Clean-room SoloSpec self-speculative diffusion draft request/result ABI.
struct VellumSoloSpecOwnerRequest {
  int32_t slot = -1;
  int32_t anchor_token = 0;
  int32_t anchor_pos = 0;
  int32_t block_size = kVellumMaxSoloSpecBlock;
  int32_t mask_token_id = 0;
  int32_t top_k_return = kVellumMaxSoloSpecTopK;
  // Optional verifier prediction carry for local rows 1 .. carry_rows (each up to carry_k entries).
  int32_t carry_rows = 0;
  int32_t carry_k = 0;
  std::array<int32_t, (kVellumMaxSoloSpecBlock - 1) * kVellumMaxSoloSpecCarryK> carry_token_ids{};
  std::array<float, (kVellumMaxSoloSpecBlock - 1) * kVellumMaxSoloSpecCarryK> carry_probs{};
};

struct VellumSoloSpecOwnerResult {
  int32_t slot = -1;
  int32_t block_size = 0;
  int32_t top_k = 0;
  bool valid = false;
  // Top-1 argmax token for each row 0..block_size-1 (row 0 predicts pos+1, row j predicts pos+j+1).
  std::array<int32_t, kVellumMaxSoloSpecBlock> top1_tokens{};
  // Top-K candidate token IDs & log-probabilities per row [block_size * top_k].
  std::array<int32_t, kVellumMaxSoloSpecBlock * kVellumMaxSoloSpecTopK> cand_tokens{};
  std::array<float, kVellumMaxSoloSpecBlock * kVellumMaxSoloSpecTopK> cand_logprobs{};
};

struct VellumSoloSpecBatchRequest {
  int32_t count = 0;
  bool return_final_hidden = false;
  std::array<VellumSoloSpecOwnerRequest, kVellumMaxDecodeOwners> owners{};

  [[nodiscard]] constexpr bool validate(int32_t max_slots) const noexcept {
    if (max_slots <= 0 || max_slots > kVellumMaxSlots) return false;
    if (count < 1 || count > kVellumMaxDecodeOwners) return false;
    uint64_t used_slot_mask = 0;
    int32_t uniform_block = 0;
    for (int32_t i = 0; i < count; ++i) {
      const auto& o = owners[static_cast<size_t>(i)];
      if (o.slot < 0 || o.slot >= max_slots) return false;
      const uint64_t bit = 1ull << static_cast<uint64_t>(o.slot);
      if ((used_slot_mask & bit) != 0) return false;
      used_slot_mask |= bit;
      if (o.anchor_pos < 0 || o.block_size < 2 || o.block_size > kVellumMaxSoloSpecBlock) {
        return false;
      }
      if (o.carry_rows < 0 || o.carry_rows >= o.block_size) return false;
      if (o.carry_k < 0 || o.carry_k > kVellumMaxSoloSpecCarryK) return false;
      if (o.top_k_return < 1 || o.top_k_return > kVellumMaxSoloSpecTopK) return false;
      if (i == 0) {
        uniform_block = o.block_size;
      } else if (o.block_size != uniform_block) {
        return false;
      }
    }
    return true;
  }
};

struct VellumSoloSpecBatchResult {
  int32_t count = 0;
  std::array<VellumSoloSpecOwnerResult, kVellumMaxDecodeOwners> owners{};
  // Optional packed final hidden states [count * block_size * hidden] when requested for LiteTree.
  std::vector<float> final_hidden{};
  double gpu_ms = 0.0;
};

// Per-owner DSpark sampling control for stochastic or greedy screened draws.
struct VellumDSparkDrawControl {
  bool greedy = true;
  float temperature = 0.0f;
  int32_t screen_candidates = 512;
  std::array<double, kVellumMaxDSparkDraft> uniforms{};
};

struct VellumDSparkOwnerRequest {
  int32_t slot = -1;
  int32_t anchor_token = 0;
  int32_t anchor_pos = 0;
  int32_t max_draft = 2;
  VellumDSparkDrawControl draw{};
};

struct VellumDSparkOwnerResult {
  int32_t slot = -1;
  int32_t n_drafted = 0;
  std::array<int32_t, kVellumMaxDSparkDraft> tokens{};
  bool valid = false;
};

// Slot-permutation-invariant batched DSpark proposal request (K = 1..8 owners).
// Shares 3-layer DSpark BF16/Q8 weights and unembed screen bandwidth across all K slots.
struct VellumDSparkBatchRequest {
  int32_t count = 0;
  std::array<VellumDSparkOwnerRequest, kVellumMaxDecodeOwners> owners{};

  [[nodiscard]] constexpr bool validate(int32_t max_slots) const noexcept {
    if (max_slots <= 0 || max_slots > kVellumMaxSlots) return false;
    if (count < 1 || count > kVellumMaxDecodeOwners) return false;
    uint64_t used_slot_mask = 0;
    for (int32_t i = 0; i < count; ++i) {
      const auto& o = owners[static_cast<size_t>(i)];
      if (o.slot < 0 || o.slot >= max_slots) return false;
      const uint64_t bit = 1ull << static_cast<uint64_t>(o.slot);
      if ((used_slot_mask & bit) != 0) return false;
      used_slot_mask |= bit;
      if (o.anchor_pos < 0 || o.max_draft < 1 || o.max_draft > kVellumMaxDSparkDraft) {
        return false;
      }
      if (!o.draw.greedy && o.draw.temperature <= 0.0f) return false;
    }
    return true;
  }
};

struct VellumDSparkBatchResult {
  int32_t count = 0;
  std::array<VellumDSparkOwnerResult, kVellumMaxDecodeOwners> owners{};
  double gpu_ms = 0.0;
  bool graph_replayed = false;
};

// Clean-room abstract HIP execution backend for Vellum.
class VellumHipBackend {
 public:
  virtual ~VellumHipBackend() = default;

  virtual bool init(const VellumHipInitOptions& options, std::string& err) = 0;
  virtual bool load_model(std::string_view gguf_path, std::string& err) = 0;
  virtual bool load_dspark(std::string_view dspark_gguf_path, std::string& err) = 0;
  virtual bool load_solospec(
      std::string_view adapter_path,
      std::string_view litetree_path,
      std::string& err) {
    (void)adapter_path;
    (void)litetree_path;
    err = "VellumHipBackend::load_solospec: not supported by backend";
    return false;
  }
  virtual void shutdown() noexcept = 0;

  [[nodiscard]] virtual const VellumArchConfig& arch() const noexcept = 0;
  // Temporary capacity is never rollback history or a mixed-frame allowance.
  [[nodiscard]] virtual int32_t solo_prefill_workspace_rows() const noexcept { return 0; }
  [[nodiscard]] virtual const VellumDSparkConfig& dspark_arch() const noexcept = 0;
  [[nodiscard]] virtual const VellumHipDeviceInfo& device_info() const noexcept = 0;
  [[nodiscard]] virtual bool dspark_ready() const noexcept = 0;
  [[nodiscard]] virtual bool solospec_ready() const noexcept { return false; }
  [[nodiscard]] virtual bool read_token_embedding_f32(
      int32_t token_id, std::span<float> dst) const noexcept {
    (void)token_id;
    (void)dst;
    return false;
  }

  // Slot lifecycle with explicit monotonic 64-bit scope fencing.
  virtual bool alloc_slot(int32_t slot, int32_t max_ctx, uint64_t scope_id, std::string& err) = 0;
  virtual bool reset_slot(int32_t slot, uint64_t new_scope_id, std::string& err) = 0;
  virtual void free_slot(int32_t slot) noexcept = 0;
  [[nodiscard]] virtual bool elastic_global_kv_active() const noexcept { return false; }
  [[nodiscard]] virtual uint64_t global_payload_reserved_bytes() const noexcept { return 0; }
  [[nodiscard]] virtual uint64_t global_payload_backed_bytes() const noexcept { return 0; }
  [[nodiscard]] virtual uint64_t global_scale_reserved_bytes() const noexcept { return 0; }
  [[nodiscard]] virtual uint64_t global_scale_backed_bytes() const noexcept { return 0; }
  [[nodiscard]] virtual VellumSlotState slot_state(int32_t slot) const noexcept = 0;

  // Speculative KV + ShortConv state custody.
  virtual bool snapshot_slot(int32_t slot, std::string& err) = 0;
  virtual bool commit_slot(int32_t slot, int32_t accepted_tokens, std::string& err) = 0;
  virtual bool commit_slots_many(std::span<const VellumSlotCommit> commits, std::string& err) {
    for (const auto& c : commits) {
      if (!commit_slot(c.slot, c.accepted_tokens, err)) return false;
    }
    return true;
  }
  virtual bool read_logits_row(int32_t row_idx, std::span<float> dst, std::string& err) {
    (void)row_idx;
    (void)dst;
    err = "VellumHipBackend::read_logits_row: not supported by backend";
    return false;
  }
  virtual bool rollback_slot(int32_t slot, int32_t target_seq_len, std::string& err) = 0;
  virtual bool has_sealed_window(int32_t, int32_t) const noexcept { return false; }
  virtual bool save_seal_checkpoint(int32_t slot, int32_t seq_len, std::string& err) {
    (void)slot;
    (void)seq_len;
    (void)err;
    return true;
  }

  // Unified single-dispatch forward for pure prefill, pure decode/verify, or mixed frames.
  virtual bool forward_mixed_frame(
      const VellumMixedFrame& frame,
      VellumForwardOutput& out,
      std::string& err) = 0;

  // Batched multi-owner DSpark proposal sharing draft weights & unembed across K = 1..8 slots.
  virtual bool dspark_draft_many(
      const VellumDSparkBatchRequest& req,
      VellumDSparkBatchResult& out,
      std::string& err) = 0;

  // Batched multi-owner SoloSpec self-speculative diffusion draft pass (LoRA ON, 1-loop lossy
  // on looped models, bidirectional block attention, block-shared top-8 MoE routing, top-8 carry).
  virtual bool solospec_draft_many(
      const VellumSoloSpecBatchRequest& req,
      VellumSoloSpecBatchResult& out,
      std::string& err) {
    (void)req;
    (void)out;
    err = "VellumHipBackend::solospec_draft_many: not supported by backend";
    return false;
  }

  // Convenience single-owner wrapper over dspark_draft_many.
  bool dspark_draft_one(
      const VellumDSparkOwnerRequest& owner_req,
      VellumDSparkOwnerResult& owner_out,
      std::string& err) {
    VellumDSparkBatchRequest batch_req{};
    batch_req.count = 1;
    batch_req.owners[0] = owner_req;
    VellumDSparkBatchResult batch_out{};
    if (!dspark_draft_many(batch_req, batch_out, err)) return false;
    owner_out = batch_out.owners[0];
    return owner_out.valid;
  }

  virtual void invalidate_graphs() noexcept = 0;
  virtual bool repack_kv(std::string& err) {
    (void)err;
    return true;
  }
  virtual bool synchronize(std::string& err) = 0;
};

}  // namespace kps::keel
