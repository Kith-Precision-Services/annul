// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Shared 64-Node Speculative Tree & Coupled Gumbel-Max Header.
//
// Single source of truth shared by:
//   - Official DFlash-2 assistant tree drafting & GPU tree builder
//   - House SoloSpec tree drafting & verification
//   - Shared 64-bit ancestry-mask GPU TreeVerify (C=1 up to 64 nodes, or C=1..8 batched into M<=64)
//   - Host reference builder/verifier for exact parity testing
//
// Coupled Gumbel-Max invariance:
//   For every logical output position pos = logical_pos[node] + 1, define a deterministic
//   i.i.d. Gumbel(0, 1) field G(seed, pos, v) = -log(-log(u(seed, pos, v))).
//   Both the drafter's branching score and the target verifier's decision share the same
//   keyed field G, while the target verifier applies exact temperature/top_k/min_p/top_p
//   truncation and chooses argmax_{v in S_target} [(logit[v] - max_l)/T + G(seed, pos, v)].
//   By the Gumbel-Max theorem this yields the exact target marginal distribution with zero
//   bias and reduces identically to exact argmax when T <= 1e-6.

#pragma once

#include <cstddef>
#include <cstdint>
#include <math.h>

#if !defined(__HIPCC__) && !defined(__CUDACC__)
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <queue>
#include <span>
#include <vector>
#include "kps/keel/vellum_solospec.hpp"
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)
#define MUSE_TREE_HD __host__ __device__ __forceinline__
#define MUSE_TREE_ISFINITE(x) isfinite(x)
#else
#define MUSE_TREE_HD inline
#define MUSE_TREE_ISFINITE(x) std::isfinite(x)
#endif

namespace kps::keel::muse_tree {

inline constexpr int32_t kMuseMaxTreeNodes = 64;        // root + up to 63 draft nodes per stream
inline constexpr int32_t kMuseDefaultTreeNodes = 64;    // 63 draft nodes + 1 root
inline constexpr int32_t kMuseMaxTreeStreams = 64;      // max single-GPU batched tree streams
inline constexpr int32_t kMuseMaxVerifyRows = 256;      // max total verify rows (e.g., 64x4 or 32x8)
inline constexpr int32_t kMuseTreeCarryTopK = 16;
inline constexpr int32_t kMuseMaxDFlashDraftSteps = 15; // block_size(16) - 1
inline constexpr int32_t kMuseMaxSelectorTopK = 32;
inline constexpr float   kMuseDefaultGumbelEdgeSigma = 1.0f;

// ---------------------------------------------------------------------------
// 1. Deterministic Keyed Gumbel(0, 1) Noise (identical on host, HIP, CUDA)
// ---------------------------------------------------------------------------

MUSE_TREE_HD uint64_t muse_splitmix64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27u)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31u);
}

MUSE_TREE_HD double muse_keyed_gumbel_noise_f64(
    uint64_t seed,
    int32_t pos,
    int32_t token_id) noexcept {
  uint64_t h = seed ^ 0x517cc1b727220a95ull;
  h = muse_splitmix64(
      h ^ (static_cast<uint64_t>(static_cast<uint32_t>(pos)) * 0x9e3779b97f4a7c15ull));
  h = muse_splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(token_id)));
  const double u = (static_cast<double>(h >> 11u) + 0.5) / static_cast<double>(1ull << 53u);
  return -log(-log(u));
}

MUSE_TREE_HD float muse_keyed_gumbel_noise_f32(
    uint64_t seed,
    int32_t pos,
    int32_t token_id) noexcept {
  return static_cast<float>(muse_keyed_gumbel_noise_f64(seed, pos, token_id));
}

static_assert(kMuseMaxSelectorTopK <= 32, "nucleus keep mask assumes k_top <= 32");

MUSE_TREE_HD bool muse_tree_should_filter_nucleus(float top_p, float min_p) noexcept {
  return (top_p > 0.0f && top_p < 0.9999f) || (min_p > 0.0f);
}

// Sorts [0..count) descending by (score, -token_id) into ord_buf[0..count), applies
// min_p then top_p over p_i = exp_vals[i] / sum_e, and returns kept count (>= 1 if count > 0).
// Callers on GPU pass LDS for ord_buf to avoid private-memory scratch spills.
MUSE_TREE_HD int32_t muse_tree_nucleus_sort_and_cutoff(
    const float* scores,
    const int32_t* toks,
    const double* exp_vals,
    double sum_e,
    int32_t count,
    float top_p,
    float min_p,
    int32_t* ord_buf) noexcept {
  if (count <= 0) return 0;
  for (int32_t i = 0; i < count; ++i) {
    int32_t pos = i;
    while (pos > 0) {
      const int32_t prev = ord_buf[pos - 1];
      const bool better = (scores[i] > scores[prev]) ||
                          (scores[i] == scores[prev] && toks[i] < toks[prev]);
      if (!better) break;
      ord_buf[pos] = prev;
      --pos;
    }
    ord_buf[pos] = i;
  }
  if (count == 1 || !(sum_e > 0.0) || !muse_tree_should_filter_nucleus(top_p, min_p)) {
    return count;
  }
  int32_t keep_k = count;
  const double inv_sum_e = 1.0 / sum_e;
  const double p_max = exp_vals[ord_buf[0]] * inv_sum_e;
  if (min_p > 0.0f && keep_k > 1) {
    const double thresh = static_cast<double>(min_p) * p_max;
    int32_t mp = 1;
    while (mp < keep_k && (exp_vals[ord_buf[mp]] * inv_sum_e) >= thresh) ++mp;
    keep_k = mp;
  }
  if (top_p > 0.0f && top_p < 0.9999f && keep_k > 1) {
    double ktot = 0.0;
    for (int32_t i = 0; i < keep_k; ++i) ktot += exp_vals[ord_buf[i]] * inv_sum_e;
    const double inv_ktot = 1.0 / ((ktot > 1e-300) ? ktot : 1e-300);
    double cum = 0.0;
    for (int32_t i = 0; i < keep_k; ++i) {
      cum += (exp_vals[ord_buf[i]] * inv_sum_e) * inv_ktot;
      if (cum >= static_cast<double>(top_p)) {
        keep_k = i + 1;
        break;
      }
    }
  }
  return keep_k;
}

MUSE_TREE_HD uint32_t muse_tree_nucleus_keep_mask(
    const float* scores,
    const int32_t* toks,
    const double* exp_vals,
    double sum_e,
    int32_t count,
    float top_p,
    float min_p,
    int32_t* ord_buf) noexcept {
  if (count <= 0) return 0u;
  if (count == 1 || !(sum_e > 0.0) || !muse_tree_should_filter_nucleus(top_p, min_p)) {
    return (count >= 32) ? 0xFFFFFFFFu : ((1u << static_cast<uint32_t>(count)) - 1u);
  }
  const int32_t keep_k = muse_tree_nucleus_sort_and_cutoff(
      scores, toks, exp_vals, sum_e, count, top_p, min_p, ord_buf);
  uint32_t mask = 0u;
  for (int32_t i = 0; i < keep_k; ++i) {
    mask |= (1u << static_cast<uint32_t>(ord_buf[i]));
  }
  return mask;
}

MUSE_TREE_HD float muse_tree_effective_lt_tau(float lt_tau) noexcept {
  return (lt_tau > 0.0f && MUSE_TREE_ISFINITE(lt_tau)) ? lt_tau : 1.0f;
}

MUSE_TREE_HD int32_t muse_tree_initial_spine_rem(
    bool use_spine,
    int32_t max_nodes,
    int32_t max_depth,
    int32_t spine_max_depth) noexcept {
  if (!use_spine || spine_max_depth < 0 || max_nodes <= 1 || max_depth <= 0) return 0;
  int32_t sp_want = (max_nodes >= 32) ? max_depth : (max_nodes / 2);
  if (spine_max_depth > 0 && spine_max_depth < sp_want) sp_want = spine_max_depth;
  return (sp_want < max_nodes - 1) ? sp_want : (max_nodes - 1);
}

MUSE_TREE_HD int32_t muse_tree_max_seed_spine_len(
    int32_t max_nodes,
    int32_t max_depth) noexcept {
  if (max_nodes <= 1 || max_depth <= 0) return 0;
  // Reserve at least half the tree (or >= 5 backup nodes on V_b >= 16) for DFlash-2 branches.
  const int32_t half_cap = (max_nodes >= 16) ? 10 : (max_nodes / 2);
  int32_t cap = ((max_nodes - 1) < half_cap) ? (max_nodes - 1) : half_cap;
  if (max_depth < cap) cap = max_depth;
  if (kMuseMaxDFlashDraftSteps < cap) cap = kMuseMaxDFlashDraftSteps;
  return (cap > 0) ? cap : 0;
}

MUSE_TREE_HD bool muse_tree_spine_gate_stops(
    float base_cum,
    float best_edge_lp,
    int32_t best_edge_idx,
    float spine_min_cum_logp) noexcept {
  return (spine_min_cum_logp > -1e20f) &&
         (best_edge_idx < 0 || (base_cum + best_edge_lp) < spine_min_cum_logp);
}

// ---------------------------------------------------------------------------
// 2. Shared Flat-Bucket & Batched Multi-Stream Tree Layout Helpers
// ---------------------------------------------------------------------------

inline constexpr int32_t verify_bucket_for_nodes(int32_t n) noexcept {
  if (n <= 1) return 1;
  if (n <= 16) return 16;
  if (n <= 32) return 32;
  if (n <= 64) return 64;
  if (n <= 128) return 128;
  return 256;
}

// Parts to split the drafter's look-back into, so its groups fill the card once (four fit an SM) and no more. A split walk
// joins in 16-row pieces, so a longer draft is not split.
inline constexpr int32_t drafter_attention_splits(int32_t sm_count, int32_t groups, int32_t draft_rows) noexcept {
  if (groups <= 0 || draft_rows > 16) return 1;
  return std::clamp<int32_t>(sm_count * 4 / groups, 1, 4);
}

inline constexpr int32_t clamp_verify_bucket_to_batch(
    int32_t verify_bucket, int32_t max_batch) noexcept {
  const int32_t raw = (verify_bucket > 0) ? verify_bucket : kMuseMaxTreeNodes;
  if (max_batch <= 0) return raw;
  return (raw < max_batch) ? raw : max_batch;
}

// Workgroups per piece that stay busy for a whole piece when `streams` walks of unlike depth share a batch, each
// launching `groups_per_stream`. Equal walks keep them all busy; one long walk among short ones keeps only its own.
// Steps by halves so few distinct piece counts, and cached command lists, result.
[[nodiscard]] inline constexpr int32_t lookback_walk_groups(
    int32_t groups_per_stream, int32_t streams, int64_t sum_depth, int64_t longest_depth) noexcept {
  int32_t g = groups_per_stream * (streams > 1 ? streams : 1);
  if (streams <= 1 || longest_depth <= 0) return g;
  while (g > groups_per_stream && 10 * g * longest_depth > 11 * groups_per_stream * sum_depth) {
    g = ((g + 1) / 2 > groups_per_stream) ? (g + 1) / 2 : groups_per_stream;
  }
  return g;
}

// Pieces to cut a long look-back into, when each piece launches `wgs_per_piece` workgroups on a card that holds
// `card_wgs` at once: as many as fit in one round, or more rounds only when the fill improves by a tenth. Every
// piece is one more partial for the reduce to read.
[[nodiscard]] inline constexpr int32_t lookback_pieces(
    int32_t wgs_per_piece, int32_t card_wgs, int32_t max_pieces) noexcept {
  if (wgs_per_piece <= 0 || card_wgs <= 0 || max_pieces <= 1) return 1;
  const auto rounds = [&](int32_t p) { return (wgs_per_piece * p + card_wgs - 1) / card_wgs; };
  int32_t best = card_wgs / wgs_per_piece;
  best = (best < 1) ? 1 : (best > max_pieces ? max_pieces : best);
  for (int32_t p = best + 1; p <= max_pieces; ++p) {
    if (10 * rounds(p) * best <= 9 * rounds(best) * p) best = p;
  }
  return best;
}

struct BatchedTreeLayout {
  int32_t per_stream_nodes = 0;  // V_b per stream (multiple of 8 when >=8, 4 when 4..7, or 2..3)
  int32_t total_rows = 0;        // M = C * per_stream_nodes (<= target_bucket <= kMuseMaxVerifyRows)
  int32_t bucket = 0;            // 16 / 32 / 64 / 128 / 256
};

// Plans uniform aligned per-stream tree budgets so every shared-KV attention WG
// stays strictly inside one stream (wg_stride = 8 when V_b % 8 == 0, else V_b in 2..7):
//   bucket=64:  C=1->64, C=2->32, C=4->16, C=8->8, C=9..16->4, C=17..32->2
//   bucket=128: C=1..2->64, C=4->32, C=8->16, C=9..16->8, C=17..32->4, C=33..64->2
//   bucket=256: C=1..4->64, C=8->32, C=9..16->16, C=17..32->8, C=33..64->4
inline constexpr BatchedTreeLayout plan_batched_tree_layout(
    int32_t n_streams,
    int32_t max_nodes_per_stream,
    int32_t target_bucket = 64) noexcept {
  BatchedTreeLayout out{};
  if (n_streams <= 0 || n_streams > kMuseMaxTreeStreams || max_nodes_per_stream <= 0) return out;
  const int32_t cap = (target_bucket > 0 && target_bucket <= kMuseMaxVerifyRows)
                          ? target_bucket
                          : kMuseMaxTreeNodes;
  int32_t v = cap / n_streams;
  const int32_t stream_cap = (max_nodes_per_stream < kMuseMaxTreeNodes)
                                 ? max_nodes_per_stream
                                 : kMuseMaxTreeNodes;
  if (v > stream_cap) v = stream_cap;
  if (n_streams >= 2 && v >= 8) {
    v = (v / 8) * 8;
  } else if (n_streams >= 2 && v >= 4) {
    v = 4;
  } else if (n_streams == 1 && v >= 16 && target_bucket <= 0) {
    v = (v >= 64) ? 64 : ((v >= 32) ? 32 : 16);
  }
  if (v < 1) return out;
  out.per_stream_nodes = v;
  out.total_rows = n_streams * v;
  out.bucket = verify_bucket_for_nodes(out.total_rows);
  return out;
}

// Resolves the DFlash-2 draft block for one tree-decode step. The compact
// --dflash-draft-block clamp only applies to narrow verify buckets (V_b < 16):
// a wide bucket already pays for full tree depth, so the option is ignored
// there and B_blk is exactly what it would be with the option at 0. C == 1
// never compacts. The use_pack_lm branch keeps its own option == 0 default.
inline constexpr int32_t dflash2_effective_draft_block(
    int32_t n_streams, int32_t per_stream_nodes, int32_t block_size_full,
    int32_t draft_block, bool use_pack_lm) noexcept {
  if (n_streams <= 1) return block_size_full;
  const int32_t max_eff_blk =
      std::clamp<int32_t>(std::min(block_size_full, per_stream_nodes), 2, block_size_full);
  if (draft_block <= 0 || per_stream_nodes >= 16) return use_pack_lm ? max_eff_blk : block_size_full;
  return use_pack_lm ? std::clamp<int32_t>(std::min(draft_block, max_eff_blk), 2, block_size_full)
                     : std::clamp<int32_t>(draft_block, 2, max_eff_blk);
}

// Total FlashDecoding Split-K partial workspace slots (`M * n_splits <= slots`).
// Capped at 2048 slots on GPU builds (32.5 MiB for 32 heads x 128 dim): covers M<=32 up to
// 64 splits, M=64 up to 32 splits, M=128 up to 16 splits, and M=256 up to 8 splits without
// bloating VRAM when verify_kv_splits == 64.
inline constexpr int32_t flash_verify_split_slots(
    int32_t base_split_slots,
    int32_t verify_kv_splits) noexcept {
  if (verify_kv_splits <= 4) return base_split_slots;
  const int32_t cap = (verify_kv_splits < 16) ? (128 * verify_kv_splits) : 2048;
  return (base_split_slots > cap) ? base_split_slots : cap;
}

// How many pieces to cut a look-back into so that every compute unit gets the same number of workgroups. One piece is
// `n_kv_heads * row_groups` groups. Uneven, the whole card waits for its fullest units: gfx1151's 40 at eight pieces had 64
// groups, two on 24 units and one on 16, and the long look-back took 866 us; at ten pieces, two everywhere, 709.
// `groups_a_unit` is how many each unit should get, or a multiple of it. 0 when no count of at least `at_least` divides evenly.
inline constexpr int32_t splits_that_fill(
    int32_t compute_units, int32_t groups_a_unit, int32_t n_kv_heads, int32_t row_groups, int32_t at_least) noexcept {
  const int32_t a_piece = n_kv_heads * row_groups;
  if (compute_units <= 0 || groups_a_unit <= 0 || a_piece <= 0) return 0;
  for (int32_t each = groups_a_unit; each <= 4 * groups_a_unit; each += groups_a_unit) {
    const int32_t groups = compute_units * each;
    if (groups % a_piece == 0 && groups / a_piece >= at_least) return groups / a_piece;
  }
  return 0;
}

struct FullTreeSplitParams {
  int32_t M = 1;                  // total rows in this verify/tree batch
  int32_t stream_rows = 1;        // rows belonging to the longest walk (== M solo, per_stream_rows batched)
  int32_t wg_stride = 8;          // query rows per workgroup (<= 8)
  int32_t n_kv_heads = 2;         // KV heads (gridDim.x)
  int32_t max_possible_seq = 0;   // longest walk's KV length
  int32_t base_splits = 1;        // n_splits_launch floor (never drop below this)
  int32_t verify_kv_splits = 64;  // hard split ceiling (<= 64, matching s_m[64] in reduce_gate_meta)
  int32_t workspace_slots = 2048; // flash_verify_split_slots (guarantees M * result <= workspace_slots)
  int32_t compute_units = 0;      // GPU CUs/SMs/Xe-cores from driver topology (0 => fallback 40)
  int32_t wgs_per_cu = 1;         // resident WGs/CU (2 on AQL when kernel VGPR <= 192, else 1)
  bool even_fill = false;         // 32 to 64 rows: only counts that load every unit alike (measured on AQL alone)
};

// Full-attention shared-tree Split-K count (`swa_win == 0`) for every M=1..kMuseMaxVerifyRows.
// Sizes splits from driver topology (2 full waves of the longest walk across resident CU slots)
// balanced against k_muse_gqa16_flash_reduce_gate_meta partial traffic (min_toks = max(2048, M*64)),
// quantized to powers of 2 plus exact cu_cap to keep graph cache buckets compact.
// Guarantees `result >= legacy floor` and `result * M <= workspace_slots`.
inline constexpr int32_t compute_full_tree_verify_n_splits(
    const FullTreeSplitParams& p) noexcept {
  if (p.M <= 0 || p.M > kMuseMaxVerifyRows || p.verify_kv_splits <= 4 || p.max_possible_seq < 8192) {
    return p.base_splits;
  }
  const int32_t ws_cap = (p.workspace_slots > 0) ? (p.workspace_slots / p.M) : 1;
  int32_t max_safe = (p.verify_kv_splits < ws_cap) ? p.verify_kv_splits : ws_cap;
  if (max_safe < 1) max_safe = 1;

  // Never drop below legacy M<=64 split counts.
  int32_t floor_splits = p.base_splits;
  if (p.M <= 32) {
    const int32_t legacy = (p.max_possible_seq >= 32768) ? 16 : 8;
    if (legacy > floor_splits) floor_splits = legacy;
  } else if (p.M <= 64 && p.max_possible_seq >= 16384) {
    if (8 > floor_splits) floor_splits = 8;
  }
  if (floor_splits > max_safe) floor_splits = max_safe;

  // Resident WG slots from driver topology and kernel occupancy; longest walk sets straggler WGs.
  const int32_t cus = (p.compute_units > 0) ? p.compute_units : 40;
  const int32_t occ = (p.wgs_per_cu > 0) ? p.wgs_per_cu : 1;
  const int32_t resident_slots = cus * occ;
  const int32_t stride = (p.wg_stride > 0) ? p.wg_stride : 8;
  const int32_t s_rows = (p.stream_rows > 0 && p.stream_rows <= p.M) ? p.stream_rows : p.M;
  const int32_t stream_gy = (s_rows + stride - 1) / stride;
  const int32_t n_kv = (p.n_kv_heads > 0) ? p.n_kv_heads : 2;
  const int32_t stream_groups = n_kv * stream_gy;
  int32_t cu_cap = (2 * resident_slots) / stream_groups;
  if (cu_cap < 1) cu_cap = 1;
  if (cu_cap > p.verify_kv_splits) cu_cap = p.verify_kv_splits;

  // Balance split-K parallelism against reduce_gate_meta partial bytes (proportional to M * splits):
  // 2048 tokens/split at M<=32 (32k->16, 100k->40 on 40-CU 2-WG/CU Strix); M*64 for M>32 keeps
  // reduce traffic <=8 MiB below 32k, <=16 MiB at 64k, and <=32 MiB at 128k+ stragglers.
  const int32_t min_toks_per_split = (p.M * 64 > 2048) ? (p.M * 64) : 2048;
  const int32_t by_len = p.max_possible_seq / min_toks_per_split;
  const int32_t raw = (by_len < cu_cap) ? by_len : cu_cap;

  // Quantize to powers of 2 (plus exact cu_cap when <= max_safe) so graph cache buckets stay compact.
  int32_t want = 1;
  if (cu_cap <= max_safe && raw >= cu_cap) {
    want = cu_cap;
  } else if (raw >= 2) {
    want = 2;
    while (want * 2 <= raw && want * 2 <= max_safe) want *= 2;
  }
  if (want > max_safe) want = max_safe;
  if (p.even_fill && p.M >= 32 && p.M <= 64) {
    // From 16k words a unit is given all the groups it can hold, before that one. A longer walk doubles the count.
    int32_t even = splits_that_fill(cus, (p.max_possible_seq >= 16384) ? occ : 1, n_kv, (p.M + stride - 1) / stride, 8);
    while (even > 0 && even * 2 <= raw && even * 2 <= max_safe) even *= 2;
    if (even >= p.base_splits && even > 0 && even <= max_safe) return even;
  }
  return (want > floor_splits) ? want : floor_splits;
}

// ---------------------------------------------------------------------------
// 3. Shared GPU Kernel ABIs (64-node verifier + GPU DFlash-2 tree builder)
// ---------------------------------------------------------------------------

// Single-pointer kernarg for k_muse_tree_coupled_verify (Grid=(1,1,1), Block=256).
struct MuseTreeVerifyPlanDev {
  uint64_t ids;          // const int32_t* [M, id_stride] (nullable when dense_logits != 0)
  uint64_t logits;       // const float*   [M, id_stride] (or [M, vocab_size] if dense)
  uint64_t counts;       // const int32_t* [M] (nullable when dense)
  uint64_t out_keep;     // int32_t*       -> GraphMetaHost::keep or slot keep
  uint64_t out_path;     // int32_t*       -> accepted_path[64]
  uint64_t out_summary;  // int32_t*       -> MuseTreeVerifySummary (166 ints = 664 B)
  uint64_t gumbel_seed;  // deterministic RNG seed for Coupled Gumbel-Max
  int32_t  id_stride;
  int32_t  n_nodes;      // 1..64
  int32_t  eos_id;
  int32_t  eot_id;
  int32_t  max_accept;   // 1..64
  int32_t  carry_top_k;  // 0..16
  float    temperature;
  float    top_p;
  float    min_p;
  int32_t  top_k;           // 1..256 (0 -> 256)
  int32_t  greedy;          // 1 = argmax, 0 = stochastic
  int32_t  coupled_gumbel;  // 1 = Coupled Gumbel-Max, 0 = legacy CDF via pre_u[]
  int32_t  row_offset;      // row offset inside batched ids/logits/counts (0 for single-slot)
  int32_t  _pad0;
  int32_t  parent[kMuseMaxTreeNodes];
  int32_t  token_ids[kMuseMaxTreeNodes];
  int32_t  logical_pos[kMuseMaxTreeNodes];
  float    pre_u[kMuseMaxTreeNodes];
};
static_assert(sizeof(MuseTreeVerifyPlanDev) == 1136u, "MuseTreeVerifyPlanDev ABI mismatch");

// Compact GPU -> host summary written by k_muse_tree_coupled_verify (166 ints = 664 B).
struct MuseTreeVerifySummary {
  int32_t keep_count = 0;                                // [0]
  int32_t n_accepted = 0;                                // [1]
  int32_t last_node = 0;                                 // [2]
  int32_t n_sampled = 0;                                 // [3]
  int32_t finished_eos = 0;                              // [4]
  int32_t carry_count = 0;                               // [5]
  int32_t accepted_path[kMuseMaxTreeNodes]{};            // [6..69]
  int32_t emitted_tokens[kMuseMaxTreeNodes]{};           // [70..133]
  int32_t carry_ids[kMuseTreeCarryTopK]{};               // [134..149]
  float   carry_logits[kMuseTreeCarryTopK]{};            // [150..165]
};
static_assert(sizeof(MuseTreeVerifySummary) == 664u, "MuseTreeVerifySummary ABI mismatch");

// Single-pointer kernarg for k_muse_dflash2_build_tree (Grid=(1,1,1), Block=256).
// Runs best-first 63/64-node tree construction entirely on GPU and writes GraphMeta,
// token IDs, and MuseTreeVerifyPlanDev metadata with zero CPU round-trip.
struct MuseDFlash2TreeBuildArgs {
  uint64_t topk_vals;        // const float*    [n_draft_rows, k_top]
  uint64_t topk_ids;         // const int32_t*  [n_draft_rows, k_top]
  uint64_t hproj;            // const float*    [n_draft_rows, sel_rank] (0 if no selector)
  uint64_t pred_cb_bf16;     // const uint16_t* [vocab_size, sel_rank]   (0 if no selector)
  uint64_t succ_cb_bf16;     // const uint16_t* [vocab_size, sel_rank]   (0 if no selector)
  uint64_t out_tok_ids;      // int32_t*        target tok_buf base (writes at [row_offset..])
  uint64_t out_rope_pos;     // int32_t*        GraphMetaHost::rope_pos base
  uint64_t out_kv_write_pos; // int32_t*        GraphMetaHost::kv_write_pos base
  uint64_t out_ancestry;     // uint64_t*       GraphMetaHost::ancestry_mask base
  uint64_t out_row_base_pos; // int32_t*        nullable: per-row base_pos[M] for batched verify
  uint64_t out_row_tail_off; // int32_t*        nullable: per-row tail row0[M]
  uint64_t out_row_tail_len; // int32_t*        nullable: per-row tree node count[M]
  uint64_t out_gm_base_pos;  // int32_t*        nullable (single-slot scalar)
  uint64_t out_gm_seq_len;   // int32_t*        nullable (single-slot scalar)
  uint64_t out_verify_plan;  // MuseTreeVerifyPlanDev* (populates n_nodes, parent, token_ids, logical_pos)
  uint64_t out_force_ids;    // int32_t*        nullable (deduped force IDs for 2-bit shortlist)
  uint64_t out_n_force;      // int32_t*        nullable
  uint64_t out_gm_n_splits;  // int32_t*        nullable (writes verify_n_splits on GPU)
  uint64_t gumbel_seed;
  int32_t  anchor_tok;
  int32_t  base_pos;
  int32_t  n_draft;          // 1..15 (rows read from topk_vals/ids/hproj)
  int32_t  draft_row_offset; // row offset into topk_vals/ids/hproj (for batched DFlash-2 draft!)
  int32_t  k_top;            // 1..32
  int32_t  sel_rank;         // 0..256 (0 disables selector)
  int32_t  vocab_size;
  int32_t  max_nodes;        // 1..64 (e.g. 64 for C=1, 32 for C=2, 16 for C=4, 8 for C=8)
  int32_t  slot_rows;        // padded rows reserved for this stream (>= max_nodes)
  int32_t  row_offset;       // row offset into out_tok_ids/rope_pos/kv_write_pos/ancestry
  int32_t  greedy;           // 1 = greedy log_softmax, 0 = Coupled Gumbel-Max
  int32_t  coupled_gumbel;   // 1 = apply G(seed, pos, cand) in tree expansion
  float    temperature;      // > 0 when !greedy
  float    edge_sigma;       // default 1.0f
  int32_t  max_depth;        // 0 = n_draft
  int32_t  write_scalars;    // bit0: out_gm_base_pos/seq_len; bit1: reserve deep spine; bit2: lt_additive; bit3: lt_skip_d0
  float    top_p;            // nucleus cutoff when coupled (<= 0 or >= 0.9999 disables)
  float    min_p;            // min_p relative to p_max when coupled (<= 0 disables)
  int32_t  verify_n_splits;  // value written to *out_gm_n_splits when non-null
  float    lt_tau = 1.0f;    // LiteTree log_q temperature scale (<= 0 defaults to 1.0f)
  int32_t  spine_max_depth = 0;        // 0 = default heuristic, > 0 = cap sp_want, < 0 = disable spine
  float    spine_min_cum_logp = -1e30f; // <= -1e20f = disabled; else stop spine if base_cum + best_edge_lp < thresh
  int32_t  seed_spine_len = 0;         // offset 240: 0 = off; 1..15 = pre-seeded spine [1..L]
  int32_t  seed_spine_toks[kMuseMaxDFlashDraftSteps]{};  // offset 244..303: token IDs for depths 1..seed_spine_len
};
static_assert(sizeof(MuseDFlash2TreeBuildArgs) == 304u, "MuseDFlash2TreeBuildArgs ABI mismatch");
static_assert(offsetof(MuseDFlash2TreeBuildArgs, lt_tau) == 228u, "lt_tau offset mismatch");
static_assert(offsetof(MuseDFlash2TreeBuildArgs, spine_max_depth) == 232u, "spine_max_depth offset mismatch");
static_assert(offsetof(MuseDFlash2TreeBuildArgs, spine_min_cum_logp) == 236u, "spine_min_cum_logp offset mismatch");
static_assert(offsetof(MuseDFlash2TreeBuildArgs, seed_spine_len) == 240u, "seed_spine_len offset mismatch");
static_assert(offsetof(MuseDFlash2TreeBuildArgs, seed_spine_toks) == 244u, "seed_spine_toks offset mismatch");

// ---------------------------------------------------------------------------
// 4. Host 64-Node Tree Plan, Best-First Builder & Lossless Verifier
// ---------------------------------------------------------------------------

#if !defined(__HIPCC__) && !defined(__CUDACC__)

struct MuseTreePlan {
  static constexpr int32_t kMaxNodes = kMuseMaxTreeNodes;

  int32_t n_nodes = 0;
  int32_t base_pos = 0;
  std::array<int32_t, kMaxNodes> token_ids{};
  std::array<int32_t, kMaxNodes> parent_idx{};
  std::array<int32_t, kMaxNodes> depth{};
  std::array<int32_t, kMaxNodes> logical_pos{};
  std::array<uint64_t, kMaxNodes> ancestry_mask{};
  std::array<int32_t, kMaxNodes> child_count{};
  std::array<std::array<int32_t, kMaxNodes>, kMaxNodes> children{};

  static MuseTreePlan from_vellum_plan(const solospec::VellumTreePlan& vp) noexcept {
    MuseTreePlan mp{};
    mp.n_nodes = std::clamp<int32_t>(vp.n_nodes, 0, kMaxNodes);
    mp.base_pos = vp.base_pos;
    for (int32_t u = 0; u < mp.n_nodes; ++u) {
      mp.token_ids[static_cast<size_t>(u)] = vp.token_ids[static_cast<size_t>(u)];
      mp.parent_idx[static_cast<size_t>(u)] = vp.parent_idx[static_cast<size_t>(u)];
      mp.depth[static_cast<size_t>(u)] = vp.depth[static_cast<size_t>(u)];
      mp.logical_pos[static_cast<size_t>(u)] = vp.logical_pos[static_cast<size_t>(u)];
      mp.ancestry_mask[static_cast<size_t>(u)] =
          static_cast<uint64_t>(vp.ancestry_mask[static_cast<size_t>(u)]);
      mp.child_count[static_cast<size_t>(u)] = vp.child_count[static_cast<size_t>(u)];
      for (int32_t c = 0; c < vp.child_count[static_cast<size_t>(u)]; ++c) {
        mp.children[static_cast<size_t>(u)][static_cast<size_t>(c)] =
            vp.children[static_cast<size_t>(u)][static_cast<size_t>(c)];
      }
    }
    return mp;
  }

  bool rebuild_metadata() noexcept {
    if (n_nodes < 1 || n_nodes > kMaxNodes) return false;
    child_count.fill(0);
    for (int32_t u = 0; u < n_nodes; ++u) {
      const int32_t p = parent_idx[static_cast<size_t>(u)];
      if (u == 0) {
        if (p != -1) return false;
        depth[0] = 0;
        logical_pos[0] = base_pos;
        ancestry_mask[0] = 1ull;
      } else {
        if (p < 0 || p >= u) return false;
        depth[static_cast<size_t>(u)] = depth[static_cast<size_t>(p)] + 1;
        logical_pos[static_cast<size_t>(u)] = base_pos + depth[static_cast<size_t>(u)];
        ancestry_mask[static_cast<size_t>(u)] =
            ancestry_mask[static_cast<size_t>(p)] | (1ull << static_cast<uint32_t>(u));
        const int32_t cc = child_count[static_cast<size_t>(p)];
        if (cc >= kMaxNodes) return false;
        children[static_cast<size_t>(p)][static_cast<size_t>(cc)] = u;
        child_count[static_cast<size_t>(p)] = cc + 1;
      }
    }
    return true;
  }

  [[nodiscard]] bool validate() const noexcept {
    if (n_nodes < 1 || n_nodes > kMaxNodes || base_pos < 0) return false;
    if (parent_idx[0] != -1 || depth[0] != 0 || logical_pos[0] != base_pos ||
        ancestry_mask[0] != 1ull) {
      return false;
    }
    std::array<int32_t, kMaxNodes> expected_cc{};
    for (int32_t u = 1; u < n_nodes; ++u) {
      const int32_t p = parent_idx[static_cast<size_t>(u)];
      if (p < 0 || p >= u) return false;
      if (depth[static_cast<size_t>(u)] != depth[static_cast<size_t>(p)] + 1) return false;
      if (logical_pos[static_cast<size_t>(u)] != base_pos + depth[static_cast<size_t>(u)]) {
        return false;
      }
      const uint64_t exp_mask =
          ancestry_mask[static_cast<size_t>(p)] | (1ull << static_cast<uint32_t>(u));
      if (ancestry_mask[static_cast<size_t>(u)] != exp_mask) return false;
      ++expected_cc[static_cast<size_t>(p)];
    }
    for (int32_t u = 0; u < n_nodes; ++u) {
      const int32_t cc = child_count[static_cast<size_t>(u)];
      if (cc != expected_cc[static_cast<size_t>(u)] || cc < 0 || cc > kMaxNodes) return false;
      for (int32_t i = 0; i < cc; ++i) {
        const int32_t c = children[static_cast<size_t>(u)][static_cast<size_t>(i)];
        if (c <= u || c >= n_nodes || parent_idx[static_cast<size_t>(c)] != u) return false;
        for (int32_t j = i + 1; j < cc; ++j) {
          const int32_t c2 = children[static_cast<size_t>(u)][static_cast<size_t>(j)];
          if (c == c2 || token_ids[static_cast<size_t>(c)] == token_ids[static_cast<size_t>(c2)]) {
            return false;
          }
        }
      }
    }
    return true;
  }

  [[nodiscard]] int32_t find_child_by_token(int32_t parent, int32_t token_id) const noexcept {
    if (parent < 0 || parent >= n_nodes) return -1;
    const int32_t cc = child_count[static_cast<size_t>(parent)];
    for (int32_t i = 0; i < cc; ++i) {
      const int32_t c = children[static_cast<size_t>(parent)][static_cast<size_t>(i)];
      if (token_ids[static_cast<size_t>(c)] == token_id) return c;
    }
    return -1;
  }
};

// Hardware profile for adaptive probability-pruned DFlash-2 branching trees.
enum class AdaptiveTreeProfile : uint8_t {
  Off = 0,        // Fixed max_nodes (legacy behavior, 100% unchanged)
  CatalystMetal,  // Apple M3 Ultra: m8 AMX fast path [3..8], burst [11..16] on high spine confidence
  CatalystAql,    // Strix Halo gfx1151: single 16-row WMMA16 wave [4..16] smooth MoE roofline
};

struct AdaptiveTreeConfig {
  AdaptiveTreeProfile profile = AdaptiveTreeProfile::Off;
  int32_t min_nodes = 3;             // floor node count (root + drafts), clamped to built nodes
  int32_t base_max_nodes = 8;        // preferred tile cap (m8 AMX on Metal; 16 on AQL)
  int32_t burst_max_nodes = 16;      // high-confidence ceiling (m16 AMX / WMMA16)
  float   min_node_prob = 0.0f;      // optional marginal path probability floor (0 = roofline only)
  float   fixed_cost_experts = 75.0f; // fixed step overhead in MoE unique-expert units
  float   tile_jump_experts = 0.0f;  // discrete tile step penalty crossing base_max_nodes
  int32_t n_experts = 512;           // MoE pool size (Nano: 512)
  int32_t top_k = 10;                // MoE active experts per token (Nano: 10)
  int32_t min_burst_nodes = 11;      // minimum size when crossing base_max_nodes into burst tile
};

// Expected unique MoE experts touched for M verify rows: E * (1 - ((E - K) / E)^M).
[[nodiscard]] inline double expected_unique_moe_experts(
    int32_t m, int32_t n_experts, int32_t top_k) noexcept {
  if (m <= 0 || n_experts <= 0 || top_k <= 0) return 0.0;
  if (top_k >= n_experts) return static_cast<double>(n_experts);
  const double miss = static_cast<double>(n_experts - top_k) / static_cast<double>(n_experts);
  return static_cast<double>(n_experts) * (1.0 - std::pow(miss, static_cast<double>(m)));
}

[[nodiscard]] inline double adaptive_tree_step_cost(
    int32_t m, const AdaptiveTreeConfig& cfg) noexcept {
  const double moe = expected_unique_moe_experts(m, cfg.n_experts, cfg.top_k);
  const double tile = (cfg.tile_jump_experts > 0.0f && m > cfg.base_max_nodes)
                          ? static_cast<double>(cfg.tile_jump_experts)
                          : 0.0;
  return static_cast<double>(cfg.fixed_cost_experts) + moe + tile;
}

// Single source of truth for hardware-calibrated adaptive tree roofline parameters.
// Normalizes tiny synthetic test fixtures (<32 experts) to the 512x10 Nano MoE roofline.
[[nodiscard]] inline AdaptiveTreeConfig adaptive_tree_config_for_backend(
    AdaptiveTreeProfile profile,
    int32_t n_experts = 512,
    int32_t top_k = 10,
    float min_node_prob = 0.0f) noexcept {
  AdaptiveTreeConfig cfg{};
  cfg.profile = profile;
  const bool use_model_moe = (n_experts >= 32 && top_k > 0 && top_k < n_experts);
  cfg.n_experts = use_model_moe ? n_experts : 512;
  cfg.top_k = use_model_moe ? top_k : 10;
  cfg.min_node_prob = (min_node_prob > 0.0f && min_node_prob < 1.0f) ? min_node_prob : 0.0f;
  const float scale = static_cast<float>(cfg.top_k) / 10.0f;
  if (profile == AdaptiveTreeProfile::CatalystMetal) {
    cfg.min_nodes = 3;
    cfg.base_max_nodes = 8;
    cfg.burst_max_nodes = 16;
    cfg.fixed_cost_experts = 94.0f * scale;
    cfg.tile_jump_experts = 24.0f * scale;
    cfg.min_burst_nodes = 11;
  } else if (profile == AdaptiveTreeProfile::CatalystAql) {
    cfg.min_nodes = 4;
    cfg.base_max_nodes = 16;
    cfg.burst_max_nodes = 16;
    cfg.fixed_cost_experts = 130.0f * scale;
    cfg.tile_jump_experts = 0.0f;
    cfg.min_burst_nodes = 16;
  }
  return cfg;
}

// Adaptive DFlash-2 draft horizon (tree budget cap) gated by recent accepted-length EMA.
// On Catalyst-Metal (base=8, burst=16), keeps DFlash-2 drafting inside the 4.0 ms m8 AMX
// tile (n_draft=7, M_df=8) when df_al_ema < 4.5, expanding to m16 (n_draft=15) only during
// high-confidence streaks where 8->16 bursts pay off. On Catalyst-AQL, drafts 11 tokens
// below df_al_ema=4.0 and 15 tokens at >=4.0.
[[nodiscard]] inline int32_t adaptive_tree_draft_budget(
    const AdaptiveTreeConfig& cfg,
    double df_al_ema,
    bool post_think_burst = false) noexcept {
  if (cfg.profile == AdaptiveTreeProfile::CatalystMetal &&
      cfg.base_max_nodes < cfg.burst_max_nodes) {
    return (post_think_burst || df_al_ema >= 4.5) ? cfg.burst_max_nodes : cfg.base_max_nodes;
  }
  if (cfg.profile == AdaptiveTreeProfile::CatalystAql && cfg.burst_max_nodes > 12) {
    return (post_think_burst || df_al_ema >= 4.0) ? cfg.burst_max_nodes : 12;
  }
  return cfg.burst_max_nodes;
}

struct MuseTreeBuildParams {
  int32_t max_nodes = kMuseDefaultTreeNodes;
  bool greedy = true;
  bool coupled_gumbel = true;
  float temperature = 1.0f;
  float edge_sigma = kMuseDefaultGumbelEdgeSigma;
  float top_p = 1.0f;
  float min_p = 0.0f;
  uint64_t gumbel_seed = 0;
  bool reserve_spine = false;
  int32_t spine_max_depth = 0;
  float spine_min_cum_logp = -1e30f;
  int32_t seed_spine_len = 0;
  std::array<int32_t, kMuseMaxDFlashDraftSteps> seed_spine_toks{};
  int32_t vocab_size = 0;
  AdaptiveTreeConfig adaptive{};
};

// Shared best-first 64-node tree builder (host reference matching k_muse_dflash2_build_tree).
// `edge_logits_fn(depth, parent_tok, cand_tokens, base_scores, out_scores)` allows plugging in
// either DFlash-2 CandidateSelector transition bias or LiteTree / identity.
// When `params.adaptive.profile != Off` (or `params.adaptive.min_node_prob > 0`), computes
// each node's calibrated path acceptance probability and selects the globally optimal prefix
// M* maximizing expected emitted tokens per unit hardware cost (0.0000 KLD — pruning occurs
// strictly before target verification).
template <typename EdgeLogitFn>
[[nodiscard]] inline bool build_muse_tree_host(
    int32_t anchor_tok,
    int32_t base_pos,
    std::span<const solospec::DraftDepthCandidates> depth_candidates,
    const MuseTreeBuildParams& params,
    EdgeLogitFn&& edge_logits_fn,
    MuseTreePlan& out_plan) {
  if (params.max_nodes < 1 || params.max_nodes > kMuseMaxTreeNodes || base_pos < 0) return false;

  const bool use_adaptive_profile = (params.adaptive.profile != AdaptiveTreeProfile::Off);
  const bool use_prob_prune =
      use_adaptive_profile || (params.adaptive.min_node_prob > 0.0f && params.adaptive.min_node_prob < 1.0f);
  const int32_t build_cap = use_adaptive_profile
                                ? std::clamp<int32_t>(
                                      std::min(params.max_nodes, params.adaptive.burst_max_nodes),
                                      1, kMuseMaxTreeNodes)
                                : params.max_nodes;

  out_plan = MuseTreePlan{};
  out_plan.base_pos = base_pos;
  out_plan.n_nodes = 1;
  out_plan.token_ids[0] = anchor_tok;
  out_plan.parent_idx[0] = -1;
  out_plan.depth[0] = 0;
  out_plan.logical_pos[0] = base_pos;
  out_plan.ancestry_mask[0] = 1ull;

  const int32_t max_depth = static_cast<int32_t>(depth_candidates.size());
  const bool use_coupled = (!params.greedy && params.coupled_gumbel && params.temperature > 1e-6f);
  const float inv_t = use_coupled ? (1.0f / params.temperature) : 1.0f;
  const float inv_sig = (params.edge_sigma > 1e-4f) ? (1.0f / params.edge_sigma) : 1.0f;

  struct ExpansionCand {
    double cum_score;
    double path_prob;
    int32_t parent_node;
    int32_t depth;
    int32_t token_id;
  };
  struct CandCmp {
    bool operator()(const ExpansionCand& a, const ExpansionCand& b) const noexcept {
      if (a.cum_score != b.cum_score) return a.cum_score < b.cum_score;
      if (a.depth != b.depth) return a.depth > b.depth;
      if (a.parent_node != b.parent_node) return a.parent_node > b.parent_node;
      return a.token_id > b.token_id;
    }
  };

  std::priority_queue<ExpansionCand, std::vector<ExpansionCand>, CandCmp> pq;
  std::array<double, kMuseMaxTreeNodes> node_cum{};
  std::array<double, kMuseMaxTreeNodes> node_path_prob{};
  node_cum[0] = 0.0;
  node_path_prob[0] = 1.0;

  const int32_t max_seed_cap = muse_tree_max_seed_spine_len(build_cap, max_depth);
  const int32_t req_seed = std::clamp<int32_t>(params.seed_spine_len, 0, max_seed_cap);
  int32_t seed_len = 0;
  for (int32_t u = 1; u <= req_seed; ++u) {
    const int32_t tok = params.seed_spine_toks[static_cast<size_t>(u - 1)];
    if (tok < 0 || (params.vocab_size > 0 && tok >= params.vocab_size)) break;
    out_plan.token_ids[static_cast<size_t>(u)] = tok;
    out_plan.parent_idx[static_cast<size_t>(u)] = u - 1;
    out_plan.depth[static_cast<size_t>(u)] = u;
    out_plan.logical_pos[static_cast<size_t>(u)] = base_pos + u;
    out_plan.ancestry_mask[static_cast<size_t>(u)] =
        out_plan.ancestry_mask[static_cast<size_t>(u - 1)] | (1ull << static_cast<uint32_t>(u));
    node_cum[static_cast<size_t>(u)] = static_cast<double>(-0.05f * static_cast<float>(u));
    node_path_prob[static_cast<size_t>(u)] = 1.0;
    seed_len = u;
  }
  out_plan.n_nodes = 1 + seed_len;

  std::vector<int32_t> uniq_toks;
  std::vector<float> uniq_base, cond_scores, edge_lps;
  std::vector<double> edge_log_probs;
  int32_t spine_rem = (use_adaptive_profile || seed_len > 0)
                          ? 0
                          : muse_tree_initial_spine_rem(
                                params.reserve_spine, build_cap, max_depth, params.spine_max_depth);
  bool has_spine_cand = false;
  ExpansionCand spine_cand{};

  const auto expand_node = [&](int32_t parent_u) {
    has_spine_cand = false;
    const int32_t d = out_plan.depth[static_cast<size_t>(parent_u)];
    if (d >= max_depth) return;
    const auto& dc = depth_candidates[static_cast<size_t>(d)];
    const size_t K = std::min(dc.token_ids.size(), dc.log_probs.size());
    if (K == 0) return;

    uniq_toks.clear();
    uniq_base.clear();
    for (size_t i = 0; i < K; ++i) {
      const int32_t tid = dc.token_ids[i];
      const float sc = dc.log_probs[i];
      bool dup = false;
      for (size_t j = 0; j < uniq_toks.size(); ++j) {
        if (uniq_toks[j] == tid) {
          if (sc > uniq_base[j]) uniq_base[j] = sc;
          dup = true;
          break;
        }
      }
      if (!dup) {
        uniq_toks.push_back(tid);
        uniq_base.push_back(sc);
      }
    }
    const size_t U = uniq_toks.size();
    cond_scores = uniq_base;
    edge_logits_fn(d, out_plan.token_ids[static_cast<size_t>(parent_u)], uniq_toks, uniq_base, cond_scores);

    double max_s = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < U; ++i) {
      max_s = std::max(max_s, static_cast<double>(cond_scores[i]));
    }
    if (!std::isfinite(max_s)) return;
    double sum_e = 0.0;
    std::vector<double> exp_vals(U, 0.0);
    for (size_t i = 0; i < U; ++i) {
      const double ev = std::exp((static_cast<double>(cond_scores[i]) - max_s) * static_cast<double>(inv_t));
      exp_vals[i] = ev;
      sum_e += ev;
    }

    std::vector<uint8_t> keep(U, 1u);
    if (use_coupled && U > 1u && muse_tree_should_filter_nucleus(params.top_p, params.min_p)) {
      std::vector<int32_t> ord(U, 0);
      const int32_t keep_k = muse_tree_nucleus_sort_and_cutoff(
          cond_scores.data(), uniq_toks.data(), exp_vals.data(), sum_e,
          static_cast<int32_t>(U), params.top_p, params.min_p, ord.data());
      std::fill(keep.begin(), keep.end(), static_cast<uint8_t>(0u));
      sum_e = 0.0;
      for (int32_t i = 0; i < keep_k; ++i) {
        const size_t idx = static_cast<size_t>(ord[static_cast<size_t>(i)]);
        keep[idx] = 1u;
        sum_e += exp_vals[idx];
      }
    }
    const double lse = max_s * static_cast<double>(inv_t) + std::log(std::max(sum_e, 1e-300));

    edge_lps.resize(U);
    if (use_prob_prune) edge_log_probs.assign(U, -1e30);
    if (use_coupled) {
      const int32_t next_pos = base_pos + d + 1;
      double max_z = -std::numeric_limits<double>::infinity();
      bool have_z = false;
      for (size_t i = 0; i < U; ++i) {
        if (!keep[i]) continue;
        const double log_q = static_cast<double>(cond_scores[i]) * static_cast<double>(inv_t) - lse;
        const double z = log_q + muse_keyed_gumbel_noise_f64(params.gumbel_seed, next_pos, uniq_toks[i]);
        edge_lps[i] = static_cast<float>(z);
        if (use_prob_prune) edge_log_probs[i] = z;
        if (!have_z || z > max_z) {
          max_z = z;
          have_z = true;
        }
      }
      double sum_z = 0.0;
      double sum_z1 = 0.0;
      for (size_t i = 0; i < U; ++i) {
        if (!keep[i]) continue;
        sum_z += std::exp((static_cast<double>(edge_lps[i]) - max_z) * static_cast<double>(inv_sig));
        if (use_prob_prune) sum_z1 += std::exp(edge_log_probs[i] - max_z);
      }
      const double lse_z = max_z * static_cast<double>(inv_sig) + std::log(std::max(sum_z, 1e-300));
      const double lse_z1 = use_prob_prune ? (max_z + std::log(std::max(sum_z1, 1e-300))) : 0.0;
      for (size_t i = 0; i < U; ++i) {
        if (!keep[i]) continue;
        if (use_prob_prune) {
          // Geometric mean of draft prior q_i and sigma=1 Gumbel posterior p_gumbel(i):
          // Cauchy-Schwarz guarantees sum_i sqrt(q_i * p_gumbel(i)) <= 1 and keeps pruning
          // calibrated independently of edge_sigma while suppressing lucky Gumbel spikes on flat vocab.
          const double log_q = static_cast<double>(cond_scores[i]) * static_cast<double>(inv_t) - lse;
          const double log_pg = edge_log_probs[i] - lse_z1;
          edge_log_probs[i] = 0.5 * (log_q + log_pg);
        }
        edge_lps[i] = static_cast<float>(static_cast<double>(edge_lps[i]) * static_cast<double>(inv_sig) - lse_z);
      }
    } else {
      for (size_t i = 0; i < U; ++i) {
        const double lq = static_cast<double>(cond_scores[i]) * static_cast<double>(inv_t) - lse;
        edge_lps[i] = static_cast<float>(lq);
        if (use_prob_prune) edge_log_probs[i] = lq;
      }
    }

    const double base_sc = node_cum[static_cast<size_t>(parent_u)];
    const double base_prob = node_path_prob[static_cast<size_t>(parent_u)];
    const float base_cum_f = static_cast<float>(base_sc);
    int32_t best_edge_i = -1;
    float best_edge_lp = -std::numeric_limits<float>::infinity();
    int32_t best_edge_tok = 0;
    if (spine_rem > 0) {
      for (size_t i = 0; i < U; ++i) {
        if (!keep[i]) continue;
        const float lp = edge_lps[i];
        const int32_t tok = uniq_toks[i];
        if (best_edge_i < 0 || lp > best_edge_lp ||
            (lp == best_edge_lp && tok < best_edge_tok)) {
          best_edge_i = static_cast<int32_t>(i);
          best_edge_lp = lp;
          best_edge_tok = tok;
        }
      }
      if (muse_tree_spine_gate_stops(
              base_cum_f, best_edge_lp, best_edge_i, params.spine_min_cum_logp)) {
        spine_rem = 0;
        best_edge_i = -1;
      }
    }
    for (size_t i = 0; i < U; ++i) {
      if (!keep[i]) continue;
      if (parent_u < seed_len &&
          uniq_toks[i] == out_plan.token_ids[static_cast<size_t>(parent_u + 1)]) {
        continue;
      }
      const double p_path = use_prob_prune
                                ? (base_prob * std::exp(std::min(0.0, edge_log_probs[i])))
                                : 0.0;
      ExpansionCand ec{
          base_sc + static_cast<double>(edge_lps[i]),
          p_path,
          parent_u,
          d + 1,
          uniq_toks[i],
      };
      if (spine_rem > 0 && static_cast<int32_t>(i) == best_edge_i) {
        spine_cand = ec;
        has_spine_cand = true;
      } else {
        pq.push(ec);
      }
    }
  };

  if (out_plan.n_nodes < build_cap) {
    for (int32_t pu = 0; pu <= seed_len; ++pu) {
      expand_node(pu);
    }
  }
  while (out_plan.n_nodes < build_cap) {
    ExpansionCand top{};
    if (spine_rem > 0 && has_spine_cand) {
      top = spine_cand;
      --spine_rem;
      has_spine_cand = false;
    } else {
      if (spine_rem > 0) {
        spine_rem = 0;
        has_spine_cand = false;
      }
      if (pq.empty()) break;
      top = pq.top();
      pq.pop();
    }
    const int32_t u = out_plan.n_nodes++;
    out_plan.token_ids[static_cast<size_t>(u)] = top.token_id;
    out_plan.parent_idx[static_cast<size_t>(u)] = top.parent_node;
    out_plan.depth[static_cast<size_t>(u)] = top.depth;
    out_plan.logical_pos[static_cast<size_t>(u)] = base_pos + top.depth;
    node_cum[static_cast<size_t>(u)] = top.cum_score;
    node_path_prob[static_cast<size_t>(u)] = top.path_prob;
    if (out_plan.n_nodes < build_cap) expand_node(u);
  }

  if (use_prob_prune && out_plan.n_nodes > 1) {
    const int32_t built_n = out_plan.n_nodes;
    const int32_t eff_min = std::clamp<int32_t>(params.adaptive.min_nodes, 1, built_n);
    if (use_adaptive_profile) {
      int32_t prob_cap = built_n;
      if (params.adaptive.min_node_prob > 0.0f) {
        prob_cap = eff_min;
        while (prob_cap < built_n &&
               node_path_prob[static_cast<size_t>(prob_cap)] >=
                   static_cast<double>(params.adaptive.min_node_prob)) {
          ++prob_cap;
        }
      }
      double exp_tok = 1.0;
      for (int32_t u = 1; u < eff_min; ++u) {
        exp_tok += node_path_prob[static_cast<size_t>(u)];
      }
      int32_t best_m = eff_min;
      double best_rate = exp_tok / adaptive_tree_step_cost(eff_min, params.adaptive);
      const int32_t base_cap = std::min(prob_cap, std::max(eff_min, params.adaptive.base_max_nodes));
      double cur_exp = exp_tok;
      for (int32_t m = eff_min + 1; m <= prob_cap; ++m) {
        cur_exp += node_path_prob[static_cast<size_t>(m - 1)];
        if (m > base_cap && m < params.adaptive.min_burst_nodes) {
          continue;
        }
        const double rate = cur_exp / adaptive_tree_step_cost(m, params.adaptive);
        if (rate > best_rate) {
          best_rate = rate;
          best_m = m;
        }
      }
      out_plan.n_nodes = best_m;
    } else {
      int32_t keep_n = eff_min;
      while (keep_n < built_n &&
             node_path_prob[static_cast<size_t>(keep_n)] >=
                 static_cast<double>(params.adaptive.min_node_prob)) {
        ++keep_n;
      }
      out_plan.n_nodes = keep_n;
    }
  }
  return out_plan.rebuild_metadata() && out_plan.validate();
}

struct MuseTreeVerifySampling {
  int32_t eos_token_id = -1;
  int32_t eot_token_id = -1;
  int32_t max_accept = kMuseMaxTreeNodes;
  int32_t carry_top_k = 0;
  float temperature = 0.0f;
  float top_p = 0.95f;
  float min_p = 0.0f;
  int32_t top_k = 64;
  bool greedy = true;
  bool coupled_gumbel = true;
  uint64_t gumbel_seed = 0;
  std::array<float, kMuseMaxTreeNodes> pre_u{};
};

// Host reference verifier matching k_muse_tree_coupled_verify exactly (sparse shortlist rows).
[[nodiscard]] inline bool verify_muse_tree_sparse_host(
    const MuseTreePlan& plan,
    const int32_t* ids,
    const float* logits,
    const int32_t* counts,
    int32_t id_stride,
    const MuseTreeVerifySampling& sampling,
    MuseTreeVerifySummary& out) {
  if (!plan.validate() || !ids || !logits || !counts || id_stride <= 0) return false;
  out = MuseTreeVerifySummary{};
  const bool is_greedy = (sampling.greedy || sampling.temperature <= 1e-6f);
  const float inv_t = is_greedy ? 0.0f : (1.0f / sampling.temperature);
  const int32_t max_acc = std::clamp<int32_t>(sampling.max_accept, 1, kMuseMaxTreeNodes);

  auto better = [](float av, int32_t aid, float bv, int32_t bid) noexcept {
    return (av != bv) ? (av > bv) : (aid < bid);
  };

  int32_t cur = 0;
  out.accepted_path[0] = 0;
  out.keep_count = 1;
  out.last_node = 0;

  while (true) {
    const int32_t cnt = std::clamp<int32_t>(counts[cur], 0, id_stride);
    const int32_t* r_ids = ids + static_cast<size_t>(cur) * static_cast<size_t>(id_stride);
    const float* r_lg = logits + static_cast<size_t>(cur) * static_cast<size_t>(id_stride);

    int32_t sampled_tok = 0;
    if (is_greedy || cnt <= 0) {
      float bv = -std::numeric_limits<float>::infinity();
      int32_t bi = 0;
      bool have = false;
      for (int32_t i = 0; i < cnt; ++i) {
        const float v = r_lg[i];
        const int32_t id = r_ids[i];
        if (std::isfinite(v) && (!have || better(v, id, bv, bi))) {
          bv = v;
          bi = id;
          have = true;
        }
      }
      sampled_tok = have ? bi : 0;
    } else {
      const int32_t k_lim = std::clamp<int32_t>(
          (sampling.top_k > 0) ? sampling.top_k : 256, 1, std::min<int32_t>(cnt, 256));
      std::vector<std::pair<float, int32_t>> cands;
      cands.reserve(static_cast<size_t>(cnt));
      for (int32_t i = 0; i < cnt; ++i) {
        if (std::isfinite(r_lg[i])) cands.emplace_back(r_lg[i], r_ids[i]);
      }
      if (cands.empty()) {
        sampled_tok = 0;
      } else {
        std::sort(cands.begin(), cands.end(), [&](const auto& a, const auto& b) {
          return better(a.first, a.second, b.first, b.second);
        });
        const float max_l = cands[0].first;
        int32_t n_top = 1;
        while (n_top < k_lim && n_top < static_cast<int32_t>(cands.size())) {
          if (((cands[static_cast<size_t>(n_top)].first - max_l) * inv_t) <= -20.0f) break;
          ++n_top;
        }
        std::vector<float> probs(static_cast<size_t>(n_top), 0.0f);
        float sum = 0.0f;
        for (int32_t i = 0; i < n_top; ++i) {
          probs[static_cast<size_t>(i)] =
              std::exp((cands[static_cast<size_t>(i)].first - max_l) * inv_t);
          sum += probs[static_cast<size_t>(i)];
        }
        if (!(sum > 0.0f) || !std::isfinite(sum)) {
          sampled_tok = cands[0].second;
        } else {
          int32_t keep_k = n_top;
          if (sampling.min_p > 0.0f && keep_k > 1) {
            const float thresh = sampling.min_p * probs[0];
            int32_t mp = 1;
            while (mp < keep_k && probs[static_cast<size_t>(mp)] >= thresh) ++mp;
            keep_k = mp;
          }
          if (sampling.top_p > 0.0f && sampling.top_p < 1.0f && keep_k > 1) {
            float ktot = 0.0f;
            for (int32_t i = 0; i < keep_k; ++i) ktot += probs[static_cast<size_t>(i)];
            const float inv_ktot = 1.0f / std::max(ktot, 1e-30f);
            float cum = 0.0f;
            for (int32_t i = 0; i < keep_k; ++i) {
              cum += probs[static_cast<size_t>(i)] * inv_ktot;
              if (cum >= sampling.top_p) {
                keep_k = i + 1;
                break;
              }
            }
          }
          if (sampling.coupled_gumbel) {
            const int32_t next_pos = plan.logical_pos[static_cast<size_t>(cur)] + 1;
            double best_z = -std::numeric_limits<double>::infinity();
            int32_t best_id = cands[0].second;
            for (int32_t i = 0; i < keep_k; ++i) {
              const int32_t tid = cands[static_cast<size_t>(i)].second;
              const double z =
                  static_cast<double>(cands[static_cast<size_t>(i)].first - max_l) * static_cast<double>(inv_t) +
                  muse_keyed_gumbel_noise_f64(sampling.gumbel_seed, next_pos, tid);
              if (z > best_z || (z == best_z && tid < best_id)) {
                best_z = z;
                best_id = tid;
              }
            }
            sampled_tok = best_id;
          } else {
            float ksum = 0.0f;
            for (int32_t i = 0; i < keep_k; ++i) ksum += probs[static_cast<size_t>(i)];
            float r = sampling.pre_u[static_cast<size_t>(out.n_sampled)] * ksum;
            sampled_tok = cands[static_cast<size_t>(keep_k - 1)].second;
            for (int32_t i = 0; i < keep_k; ++i) {
              r -= probs[static_cast<size_t>(i)];
              if (r <= 0.0f) {
                sampled_tok = cands[static_cast<size_t>(i)].second;
                break;
              }
            }
          }
        }
      }
    }

    const int32_t ns = out.n_sampled;
    out.emitted_tokens[static_cast<size_t>(ns)] = sampled_tok;
    out.n_sampled = ns + 1;
    if (sampled_tok == sampling.eos_token_id || sampled_tok == sampling.eot_token_id) {
      out.finished_eos = 1;
      break;
    }
    if (ns + 1 >= max_acc) break;
    const int32_t child = plan.find_child_by_token(cur, sampled_tok);
    if (child >= 0 && out.keep_count < kMuseMaxTreeNodes) {
      out.accepted_path[static_cast<size_t>(out.keep_count++)] = child;
      out.n_accepted++;
      cur = child;
      out.last_node = child;
    } else {
      break;
    }
  }
  return true;
}

#endif  // !defined(__HIPCC__) && !defined(__CUDACC__)

}  // namespace kps::keel::muse_tree
