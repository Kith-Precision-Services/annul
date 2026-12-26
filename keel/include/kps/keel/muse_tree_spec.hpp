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

inline constexpr int32_t clamp_verify_bucket_to_batch(
    int32_t verify_bucket, int32_t max_batch) noexcept {
  const int32_t raw = (verify_bucket > 0) ? verify_bucket : kMuseMaxTreeNodes;
  if (max_batch <= 0) return raw;
  return (raw < max_batch) ? raw : max_batch;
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
};
static_assert(sizeof(MuseDFlash2TreeBuildArgs) == 240u, "MuseDFlash2TreeBuildArgs ABI mismatch");
static_assert(offsetof(MuseDFlash2TreeBuildArgs, lt_tau) == 228u, "lt_tau offset mismatch");
static_assert(offsetof(MuseDFlash2TreeBuildArgs, spine_max_depth) == 232u, "spine_max_depth offset mismatch");
static_assert(offsetof(MuseDFlash2TreeBuildArgs, spine_min_cum_logp) == 236u, "spine_min_cum_logp offset mismatch");

// ---------------------------------------------------------------------------
// 3B. SoloSpec-AR Autoregressive Depth Schedule & GPU Expand Kernel ABI
// ---------------------------------------------------------------------------

inline constexpr int32_t kMuseArMaxDepth = 7;
inline constexpr int32_t kMuseArMaxWidthPerStream = 16;
inline constexpr int32_t kMuseArMaxDraftBatch = 128;
inline constexpr int32_t kMuseArMaxCands = 256;

struct SoloSpecArDepthSchedule {
  int32_t n_depths = 0;                               // 1..kMuseArMaxDepth
  int32_t per_stream_nodes = 0;                       // total nodes per stream including root
  int32_t input_width[kMuseArMaxDepth]{};             // active parent rows per stream at depth d
  int32_t expand_count[kMuseArMaxDepth]{};            // beam/child nodes expanded per stream after depth d
};

// Shared single-source-of-truth AR tree expansion schedule (supports C=1..64, V=2..64, D=1..7):
//   C=1, V=64, D=7 -> input_width={1,8,8,8,8,8,8}, expand_count={8,8,8,8,8,8,15} (49 KV nodes, M<=8)
//   C=1, V=64, D=6 -> input_width={1,8,8,10,10,10}, expand_count={8,8,10,10,10,17} (47 KV nodes, M<=10)
//   C=1, V=64, D=5 -> input_width={1,6,12,16,16},   expand_count={6,12,16,16,13} (= 64)
//   C=1, V=32, D=7 -> input_width={1,6,8,6,4,3,2},  expand_count={6,8,6,4,3,2,2} (= 32)
//   C=1, V=32, D=6 -> input_width={1,6,8,8,4,3},    expand_count={6,8,8,4,3,2}   (= 32)
//   C=1, V=32, D=5 -> input_width={1,4,8,8,6},      expand_count={4,8,8,6,5}     (= 32)
//   C=2, V=32, D=7 -> input_width={1,4,6,6,6,4,3},  expand_count={4,6,6,6,4,3,2} (= 32/stream, M<=12)
//   C=2, V=16, D=5 -> input_width={1,3,4,4,3},      expand_count={3,4,4,3,1}     (= 16/stream, M<=8)
//   C=4, V=16, D=5 -> input_width={1,3,4,4,3},      expand_count={3,4,4,3,1}     (= 16/stream, M<=16)
//   C=4, V=8,  D>=4-> input_width={1,2,2,2},        expand_count={2,2,2,1}       (= 8/stream,  M<=8)
//   C=8..32, V=8   -> input_width={1,2,2,2},        expand_count={2,2,2,1}       (= 8/stream,  M<=64)
//   C=12..64, V=4  -> input_width={1,1,1},          expand_count={1,1,1}         (D=3 chain,   M<=64)
//   C=12..64, V=2  -> input_width={1},              expand_count={1}             (D=1 step,    M<=64)
// Guarantees:
//   - C * input_width[d] <= kMuseArMaxDraftBatch (128)
//   - 1 + sum_{d=0}^{n_depths-2} expand_count[d] <= kMuseMaxTreeNodes (64)
//   - For C >= 2: input_width[d] <= 8 so batched k_muse_gqa16_tree_shared executes in 1 dispatch!
MUSE_TREE_HD SoloSpecArDepthSchedule plan_ar_tree_schedule(
    int32_t n_streams,
    int32_t per_stream_nodes,
    int32_t max_depth) noexcept {
  SoloSpecArDepthSchedule s{};
  if (n_streams <= 0 || n_streams > kMuseMaxTreeStreams || per_stream_nodes < 2 || max_depth < 1) return s;
  const int32_t D = (max_depth > kMuseArMaxDepth) ? kMuseArMaxDepth : max_depth;
  const int32_t V = (per_stream_nodes > kMuseMaxTreeNodes) ? kMuseMaxTreeNodes : per_stream_nodes;
  s.per_stream_nodes = V;

  auto assign = [&](int32_t nd, const int32_t* exp_arr) noexcept {
    int32_t total = 1;
    for (int32_t d = 0; d < nd; ++d) {
      s.input_width[d] = (d == 0) ? 1 : exp_arr[d - 1];
      s.expand_count[d] = exp_arr[d];
      total += exp_arr[d];
    }
    s.n_depths = nd;
    s.per_stream_nodes = total;
  };

  if (n_streams == 1 && V == 64 && D == 7) {
    const int32_t e[7] = {8, 8, 8, 8, 8, 8, 15};
    assign(7, e);
    return s;
  }
  if (n_streams == 1 && V == 64 && D == 6) {
    const int32_t e[6] = {8, 8, 10, 10, 10, 17};
    assign(6, e);
    return s;
  }
  if (n_streams == 1 && V == 64 && D == 5) {
    const int32_t e[5] = {6, 12, 16, 16, 13};
    assign(5, e);
    return s;
  }
  if (n_streams == 1 && V == 32 && D == 7) {
    const int32_t e[7] = {6, 8, 6, 4, 3, 2, 2};
    assign(7, e);
    return s;
  }
  if (n_streams == 1 && V == 32 && D == 6) {
    const int32_t e[6] = {6, 8, 8, 4, 3, 2};
    assign(6, e);
    return s;
  }
  if (n_streams == 1 && V == 32 && D == 5) {
    const int32_t e[5] = {4, 8, 8, 6, 5};
    assign(5, e);
    return s;
  }
  if (n_streams == 2 && V == 32 && D == 7) {
    const int32_t e[7] = {4, 6, 6, 6, 4, 3, 2};
    assign(7, e);
    return s;
  }
  if (n_streams == 2 && V == 32 && D == 6) {
    const int32_t e[6] = {4, 6, 6, 6, 5, 4};
    assign(6, e);
    return s;
  }
  if (n_streams == 2 && V == 16 && D == 5) {
    const int32_t e[5] = {3, 4, 4, 3, 1};
    assign(5, e);
    return s;
  }
  if (n_streams == 4 && V == 16 && D >= 5) {
    const int32_t e[5] = {3, 4, 4, 3, 1};
    assign(5, e);
    return s;
  }
  if (n_streams >= 4 && n_streams <= 32 && V == 8 && D >= 4) {
    const int32_t e[4] = {2, 2, 2, 1};
    assign(4, e);
    return s;
  }
  if (V == 4 && D >= 3) {
    const int32_t e[3] = {1, 1, 1};
    assign(3, e);
    return s;
  }
  if (V == 2) {
    const int32_t e[1] = {1};
    assign(1, e);
    return s;
  }

  int32_t rem = V - 1;
  int32_t cap_w = kMuseArMaxWidthPerStream;
  if (n_streams > 1) {
    int32_t by_c = kMuseArMaxDraftBatch / n_streams;
    if (by_c > 8) by_c = 8;
    if (by_c < 1) by_c = 1;
    cap_w = by_c;
  }
  int32_t d = 0;
  for (; d < D && rem > 0; ++d) {
    s.input_width[d] = (d == 0) ? 1 : s.expand_count[d - 1];
    const int32_t left = D - d;
    int32_t want = (rem + left - 1) / left;
    if (d == 0 && want > 4 && V <= 32) want = 4;
    // Last depth emits leaf candidates and does not feed a next depth, so only non-last depths
    // need width <= cap_w.
    if (left > 1 && want > cap_w) want = cap_w;
    if (want > rem) want = rem;
    if (want < 1) want = 1;
    s.expand_count[d] = want;
    rem -= want;
  }
  s.n_depths = d;
  s.per_stream_nodes = V - rem;
  return s;
}

struct SoloSpecArCohortPlan {
  static constexpr int32_t kMaxCohorts = 8;
  int32_t n_cohorts = 0;
  int32_t per_stream_nodes = 0;
  int32_t cohort_size[kMaxCohorts]{};
};

// Plans 1..kMaxCohorts balanced speculative cohorts for C=1..96+ lanes so high-concurrency
// serves (e.g. 96 lanes -> 48+48 at V=4 or V=2) NEVER drop to non-speculative 1.0 tok/step.
inline constexpr SoloSpecArCohortPlan plan_ar_tree_cohorts(
    int32_t n_streams,
    int32_t max_nodes_per_stream,
    int32_t target_bucket = 64,
    int32_t max_streams_per_cohort = kMuseMaxTreeStreams) noexcept {
  SoloSpecArCohortPlan out{};
  if (n_streams <= 0 || max_nodes_per_stream < 2) return out;
  const int32_t cap_b = (target_bucket > 0 && target_bucket <= kMuseMaxVerifyRows)
                            ? target_bucket
                            : kMuseMaxTreeNodes;
  int32_t max_c = cap_b / 2;
  if (max_c > max_streams_per_cohort) max_c = max_streams_per_cohort;
  if (max_c > kMuseMaxTreeStreams) max_c = kMuseMaxTreeStreams;
  if (max_c < 1) return out;

  const int32_t nc = (n_streams + max_c - 1) / max_c;
  if (nc > SoloSpecArCohortPlan::kMaxCohorts) return out;
  const int32_t base = n_streams / nc;
  const int32_t extra = n_streams % nc;
  const int32_t largest = base + ((extra > 0) ? 1 : 0);
  const auto layout = plan_batched_tree_layout(largest, max_nodes_per_stream, cap_b);
  if (layout.per_stream_nodes < 2) return out;
  out.n_cohorts = nc;
  out.per_stream_nodes = layout.per_stream_nodes;
  for (int32_t i = 0; i < nc; ++i) {
    out.cohort_size[i] = base + ((i < extra) ? 1 : 0);
  }
  return out;
}

// Per-stream GPU-resident autoregressive tree expansion state (6736 B/stream).
// Tracks both the live draft KV beam tree (up to 64 nodes) and the accumulated
// global candidate edge pool (up to 256 edges) for EAGLE-2/3 best-first post-pruning.
struct MuseArTreeStateDev {
  int32_t  n_nodes;
  int32_t  early_stopped;
  int32_t  active_count;
  int32_t  cand_count;
  int32_t  row_tail_len[kMuseArMaxWidthPerStream];
  int32_t  active_node_ids[kMuseArMaxWidthPerStream];
  int32_t  active_cand_ids[kMuseArMaxWidthPerStream];
  float    active_cum_score[kMuseArMaxWidthPerStream];
  float    active_cum_log_q[kMuseArMaxWidthPerStream];
  int32_t  node_parent[kMuseMaxTreeNodes];
  int32_t  node_tok[kMuseMaxTreeNodes];
  int32_t  node_depth[kMuseMaxTreeNodes];
  uint64_t node_mask[kMuseMaxTreeNodes];
  int32_t  cand_parent[kMuseArMaxCands];
  int32_t  cand_tok[kMuseArMaxCands];
  int32_t  cand_depth[kMuseArMaxCands];
  float    cand_cum_score[kMuseArMaxCands];
  float    cand_cum_log_q[kMuseArMaxCands];
};
static_assert(sizeof(MuseArTreeStateDev) == 6736u, "MuseArTreeStateDev ABI mismatch");

inline constexpr int32_t kArExpandWriteVerifySlots = 1;
inline constexpr int32_t kArExpandWriteSingleScalars = 2;
inline constexpr int32_t kArExpandInputsRawLogits = 4;
inline constexpr int32_t kArExpandPostPrune = 8;

// Single-pointer kernarg for k_muse_ar_tree_expand_step (Grid=(C,1,1), Block=256).
// Runs after each depth d=0..D-1 with zero host sync between depths.
struct MuseArTreeExpandArgs {
  uint64_t state;                  // MuseArTreeStateDev* [C]
  uint64_t topk_log_q;             // const float*    [M_in_total, k_top] (full-vocab log_q at T=1.0)
  uint64_t topk_ids;               // const int32_t*  [M_in_total, k_top] (full-vocab IDs, d2t-remapped)
  uint64_t in_h_draft;             // const float*    [M_in_total, D]     (nullable on final depth)
  uint64_t out_next_h_ctx;         // float*          [M_next_total, D]   (nullable on final depth)
  uint64_t out_next_tokens;        // int32_t*        [M_next_total]      (nullable on final depth)
  uint64_t out_next_rope_pos;      // int32_t*        [M_next_total]      (nullable on final depth)
  uint64_t out_next_kv_pos;        // int32_t*        [M_next_total]      (nullable on final depth)
  uint64_t out_next_ancestry;      // uint64_t*       [M_next_total]      (nullable on final depth)
  uint64_t out_tok_ids;            // int32_t*        verify tok_buf base
  uint64_t out_rope_pos;           // int32_t*        GraphMetaHost::rope_pos base
  uint64_t out_kv_write_pos;       // int32_t*        GraphMetaHost::kv_write_pos base
  uint64_t out_ancestry;           // uint64_t*       GraphMetaHost::ancestry_mask64 base
  uint64_t out_row_base_pos;       // int32_t*        nullable: per-row base_pos[M]
  uint64_t out_row_tail_off;       // int32_t*        nullable: per-row tail row0[M]
  uint64_t out_row_tail_len;       // int32_t*        nullable: per-row tree node count[M]
  uint64_t out_gm_base_pos;        // int32_t*        nullable (single-slot scalar)
  uint64_t out_gm_seq_len;         // int32_t*        nullable (single-slot scalar)
  uint64_t out_gm_n_splits;        // int32_t*        nullable
  uint64_t out_verify_plan;        // MuseTreeVerifyPlanDev*
  uint64_t out_early_stop_v16;     // int32_t*        nullable (written >0 if early stop fires)
  uint64_t gumbel_seed;
  uint64_t out_tail_pos;           // int32_t*        nullable: [64] per-KV-slot shifted pos (base_pos+kv_pos_bias+depth)
  uint64_t out_next_gqa_tail_len;  // int32_t*        nullable: [M_next_total] next-depth GQA row_tail_len
  uint64_t out_alive;              // int32_t*        nullable: device-side alive_m guard (set 0 on early stop)
  int32_t  anchor_tok;
  int32_t  base_pos;               // logical verifier position (RoPE base)
  int32_t  kv_pos_bias;            // added to kv_write_pos (typically -1 so prefix q>=1 maps to ring q-1)
  int32_t  depth;                  // 0..D-1
  int32_t  in_row_off;             // row offset into topk_log_q/topk_ids/in_h_draft for stream b
  int32_t  m_in;                   // active parent rows for stream b at this depth
  int32_t  k_top;                  // 1..32
  int32_t  next_row_off;           // row offset into out_next_* for stream b
  int32_t  n_expand;               // target beam nodes to select for this depth
  int32_t  max_nodes;              // max tree nodes for stream b (<= 64)
  int32_t  slot_rows;              // padded verify rows reserved for stream b (>= max_nodes)
  int32_t  verify_row_off;         // row offset into verify buffers for stream b
  int32_t  hidden_dim;             // D for gathering winning parent h_draft rows
  int32_t  vocab_size;             // full target vocab size for token validation
  int32_t  greedy;                 // 1 = greedy log_q, 0 = Coupled Gumbel-Max
  int32_t  coupled_gumbel;         // 1 = apply G(seed, base_pos+depth+1, v)
  int32_t  early_stop_depth;       // -1 disables; default 2 (check at depth >= early_stop_depth)
  int32_t  write_verify_meta;      // bit0: finalize verify slots; bit1: scalars; bit2: raw logits; bit3: post-prune
  int32_t  verify_n_splits;
  int32_t  post_prune_keep;        // edges appended to global cand pool per depth (0 -> max(n_expand, 24))
  float    temperature;
  float    edge_sigma;
  float    top_p;
  float    min_p;
  float    early_stop_thresh;      // e.g. 0.04f (<= 0 disables)
  int32_t  _pad_ar;
};
static_assert(sizeof(MuseArTreeExpandArgs) == 304u, "MuseArTreeExpandArgs ABI mismatch");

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
};

// Shared best-first 64-node tree builder (host reference matching k_muse_dflash2_build_tree).
// `edge_logits_fn(depth, parent_tok, cand_tokens, base_scores, out_scores)` allows plugging in
// either DFlash-2 CandidateSelector transition bias or LiteTree / identity.
template <typename EdgeLogitFn>
[[nodiscard]] inline bool build_muse_tree_host(
    int32_t anchor_tok,
    int32_t base_pos,
    std::span<const solospec::DraftDepthCandidates> depth_candidates,
    const MuseTreeBuildParams& params,
    EdgeLogitFn&& edge_logits_fn,
    MuseTreePlan& out_plan) {
  if (params.max_nodes < 1 || params.max_nodes > kMuseMaxTreeNodes || base_pos < 0) return false;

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
  node_cum[0] = 0.0;

  std::vector<int32_t> uniq_toks;
  std::vector<float> uniq_base, cond_scores, edge_lps;
  int32_t spine_rem = muse_tree_initial_spine_rem(
      params.reserve_spine, params.max_nodes, max_depth, params.spine_max_depth);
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
    if (use_coupled) {
      const int32_t next_pos = base_pos + d + 1;
      double max_z = -std::numeric_limits<double>::infinity();
      bool have_z = false;
      for (size_t i = 0; i < U; ++i) {
        if (!keep[i]) continue;
        const double log_q = static_cast<double>(cond_scores[i]) * static_cast<double>(inv_t) - lse;
        const double z = log_q + muse_keyed_gumbel_noise_f64(params.gumbel_seed, next_pos, uniq_toks[i]);
        edge_lps[i] = static_cast<float>(z);
        if (!have_z || z > max_z) {
          max_z = z;
          have_z = true;
        }
      }
      double sum_z = 0.0;
      for (size_t i = 0; i < U; ++i) {
        if (!keep[i]) continue;
        sum_z += std::exp((static_cast<double>(edge_lps[i]) - max_z) * static_cast<double>(inv_sig));
      }
      const double lse_z = max_z * static_cast<double>(inv_sig) + std::log(std::max(sum_z, 1e-300));
      for (size_t i = 0; i < U; ++i) {
        if (!keep[i]) continue;
        edge_lps[i] = static_cast<float>(static_cast<double>(edge_lps[i]) * static_cast<double>(inv_sig) - lse_z);
      }
    } else {
      for (size_t i = 0; i < U; ++i) {
        edge_lps[i] = static_cast<float>(static_cast<double>(cond_scores[i]) * static_cast<double>(inv_t) - lse);
      }
    }

    const double base_sc = node_cum[static_cast<size_t>(parent_u)];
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
      ExpansionCand ec{
          base_sc + static_cast<double>(edge_lps[i]),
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

  expand_node(0);
  while (out_plan.n_nodes < params.max_nodes) {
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
    if (out_plan.n_nodes < params.max_nodes) expand_node(u);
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
