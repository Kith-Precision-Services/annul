// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Clean-Room Batched Multi-Owner DSpark Block-8 Recurrent Markov Drafter.
//
// Dual host-reference (C++20, ASan+UBSan verifiable) + AMD ROCm/HIP RDNA3.5 (gfx1151)
// kernels designed natively for batched `dspark_draft_many(K = 1..8 slots)`:
//   1. 4-tap context scatter to per-slot BF16 KV ring + batched anchor/mask interleave
//      (`B_owner = 8`, `B_tot = K * 8`).
//   2. 3-layer non-causal DSpark transformer (L0 SWA-1024, L1 Full Split-KV with NO
//      returned-prefix gate, L2 SWA-1024), Half-RoPE, shared BF16 GEMMs at M = K * 8,
//      and owner-local split-KV pair attention (`Splits = 1, 4, 8, 16`) + reduce.
//   3. Single-pass shared BF16 top-512 unembed screen (`M_scr = K * n_draft`),
//      rank-256 Markov RNN hidden update, 512-candidate rescore, and per-owner
//      greedy / stochastic screened draw (`VellumDSparkDrawControl`, `sum(q) == 1`).
//   4. Slot-permutation-invariant `VellumGraphCache` keying `(K, n_draft, mode)`.

#pragma once

#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/turboquant_kv.hpp"
#include "kps/keel/vellum_hip_arena.hpp"
#include "kps/keel/vellum_hip_backend.hpp"
#include "kps/keel/vellum_hip_gemm_moe.hpp"
#include "kps/keel/vellum_hip_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)
#include "kps/keel/gpu_compat.hpp"
#endif

namespace kps::keel::hip_dspark {

inline constexpr int32_t kDSparkLayers = 3;
inline constexpr int32_t kMaxDSparkLayers = kVellumMaxDSparkLayers;  // 8
inline constexpr int32_t kDSparkBlockSize = kVellumDSparkBlockSize;  // 8 (anchor + 7 masks)
inline constexpr int32_t kDSparkMaxScreenCand = 512;
inline constexpr int32_t kDSparkV2TopK = 64;
inline constexpr int32_t kDSparkDefaultSwaRingCap = 2048;
inline constexpr int32_t kDSparkGlobalPageSize = 64;
inline constexpr int32_t kDSparkDefaultGlobalPoolTokens = 499968;  // 7812 * 64
inline constexpr uint8_t kDSparkGraphTag = 0xD5u;
inline constexpr int32_t kDSparkDefaultSplitThreshold = 16384;

struct DSparkTapPtrs {
  const float* p[kVellumMaxDSparkTaps]{};
};

struct DSparkTapWeights {
  float w[kVellumMaxDSparkTaps]{};
};

// Choose Layer-1 Full-Attention split count purely from (K, max_pos) — NO
// returned-prefix gate so cold Turn-1 contexts also get split-KV acceleration!
[[nodiscard]] constexpr int32_t select_dspark_full_splits(
    int32_t k_owners,
    int32_t max_anchor_pos,
    int32_t split_threshold = kDSparkDefaultSplitThreshold) noexcept {
  if (max_anchor_pos < split_threshold) return 1;
  if (k_owners <= 2) return 16;
  if (k_owners <= 4) return 8;
  return 4;
}

// Slot-permutation-invariant graph cache key for batched DSpark proposals.
[[nodiscard]] constexpr hip_arena::VellumGraphKey make_dspark_graph_key(
    int32_t k_owners,
    int32_t n_draft,
    bool any_stochastic,
    int32_t full_splits) noexcept {
  hip_arena::VellumGraphMode mode = hip_arena::VellumGraphMode::Greedy;
  if (full_splits >= 16) {
    mode = hip_arena::VellumGraphMode::SplitKv16;
  } else if (full_splits >= 8) {
    mode = hip_arena::VellumGraphMode::SplitKv8;
  } else if (full_splits >= 4) {
    mode = hip_arena::VellumGraphMode::SplitKv4;
  } else if (any_stochastic) {
    mode = hip_arena::VellumGraphMode::Sampled;
  }
  return hip_arena::VellumGraphKey{
      static_cast<uint8_t>(k_owners),
      static_cast<uint8_t>(n_draft),
      mode,
      kDSparkGraphTag,
  };
}

// ---------------------------------------------------------------------------
// 1. DSpark Weight & Per-Slot Context Data Structures
// ---------------------------------------------------------------------------

struct DSparkLayerWeights {
  // All BF16 dense matrices are row-major [N_out, K_in].
  const uint16_t* w_qkv = nullptr;     // v1: [(H + 2*KV)*hd, D]; v2 optional split q/k/v below
  const uint16_t* w_o = nullptr;       // [D, H*hd]
  const uint16_t* w_gate = nullptr;    // [inter, D]
  const uint16_t* w_up = nullptr;      // [inter, D]
  const uint16_t* w_down = nullptr;    // [D, inter]
  const float* attn_norm = nullptr;    // [D]
  const float* ffn_norm = nullptr;     // [D]
  const float* q_norm = nullptr;       // [hd]
  const float* k_norm = nullptr;       // [hd]
  // Inkwell DSpark v2 optional split Q/K/V and context projections:
  const uint16_t* w_q = nullptr;       // v2: [H*hd, D]
  const uint16_t* w_k = nullptr;       // v2: [KV*hd, D]
  const uint16_t* w_v = nullptr;       // v2: [KV*hd, D]
  const uint16_t* w_k_ctx = nullptr;   // v2: [KV*hd, D]
  const uint16_t* w_v_ctx = nullptr;   // v2: [KV*hd, D]
  const float* k_ctx_norm = nullptr;   // v2: [hd]
  const float* ctx_mix = nullptr;      // v2: [n_taps] (raw linear combination, no softmax)
  const float* ctx_norm = nullptr;     // v2: [D]
};

struct DSparkWeightsView {
  VellumDSparkConfig cfg{};
  int32_t vocab_size = 0;
  float rms_eps = 1e-6f;
  int32_t split_kv_threshold = kDSparkDefaultSplitThreshold;

  // Target embedding & unembedding (BF16 [vocab_size, D]) + mask token row [D] (or [(block-1)*D] in v2).
  const uint16_t* embed_bf16 = nullptr;
  const uint16_t* unembed_bf16 = nullptr;
  const float* mask_embed = nullptr;       // v1: [D]; v2: [(block_size - 1) * D]
  const float* token_embd_norm = nullptr;  // v2: [D] DSpark's own anchor embedding RMSNorm
  const float* final_norm = nullptr;       // [D]

  // v1 4-tap context projection weights (BF16 [D, 4*D] -> RMSNorm [D] -> per-layer K/V).
  const uint16_t* ctx_fc_bf16 = nullptr;  // [D, 4*D]
  const float* ctx_norm = nullptr;        // [D]

  // v2 Markov context projection weights.
  const float* markov_ctx_mix = nullptr;   // [n_taps] (raw linear combination, no softmax)
  const float* markov_ctx_norm = nullptr;  // [D]

  std::array<DSparkLayerWeights, kMaxDSparkLayers> layers{};

  // v1 Rank-R Markov RNN head weights (BF16).
  const uint16_t* markov_in_bf16 = nullptr;   // [R, D]
  const uint16_t* markov_h_bf16 = nullptr;    // [R, R]
  const float* markov_bias = nullptr;         // [R] (optional)
  const uint16_t* markov_out_bf16 = nullptr;  // [D, R]

  // v2 Inkwell DSpark Markov GRU + vocab logit bias head weights.
  const uint16_t* joint_proj_bf16 = nullptr;  // [3*R, 2*R + 2*D]
  const float* joint_proj_bias = nullptr;     // [3*R]
  const uint16_t* markov_w1_bf16 = nullptr;   // [V_w1, R] (markov_w1.weight)
  const uint16_t* markov_w2_bf16 = nullptr;   // [V_w2, R] (markov_w2.weight)
  const float* markov_w2_bias = nullptr;      // [V_w2]    (markov_w2.bias)
  int32_t markov_w2_vocab = 0;                // Defaults to vocab_size if 0
};

// Shared paged BF16 / TQ8 / TQ4 global KV pool for DSpark global attention layers (e.g., layer 2 in [1,1,0,1,1]).
struct DSparkGlobalKvPool {
  int32_t kv_dim = 0;
  int32_t head_dim = 128;
  int32_t page_size = kDSparkGlobalPageSize;
  int32_t total_pages = 0;
  tq_kv::VellumKvQuantMode kv_quant = tq_kv::VellumKvQuantMode::FP16;
  std::vector<uint16_t> k_pool_bf16{};
  std::vector<uint16_t> v_pool_bf16{};
  std::vector<uint8_t> k_pool_tq{};
  std::vector<uint8_t> v_pool_tq{};
  std::vector<uint16_t> k_scale_tq{};
  std::vector<uint16_t> v_scale_tq{};
  std::vector<int32_t> free_pages{};

  void allocate(int32_t total_tokens = kDSparkDefaultGlobalPoolTokens,
                int32_t kv_width = 0,
                int32_t page_sz = kDSparkGlobalPageSize,
                tq_kv::VellumKvQuantMode mode = tq_kv::VellumKvQuantMode::FP16,
                int32_t hd = 128) {
    kv_dim = kv_width;
    head_dim = (hd > 0) ? hd : 128;
    page_size = std::max(1, page_sz);
    kv_quant = (mode != tq_kv::VellumKvQuantMode::FP16 &&
                head_dim == 128 && (kv_dim % 128) == 0)
                   ? mode
                   : tq_kv::VellumKvQuantMode::FP16;
    total_pages = (total_tokens > 0 && kv_dim > 0) ? (total_tokens / page_size) : 0;
    if (kv_quant != tq_kv::VellumKvQuantMode::FP16) {
      const int32_t n_kv = kv_dim / 128;
      const size_t n_heads_tot =
          static_cast<size_t>(total_pages) * static_cast<size_t>(page_size) *
          static_cast<size_t>(n_kv);
      const size_t head_bytes = tq_kv::kv_head_payload_bytes(kv_quant, 128);
      k_pool_tq.assign(n_heads_tot * head_bytes, 0u);
      v_pool_tq.assign(n_heads_tot * head_bytes, 0u);
      k_scale_tq.assign(n_heads_tot, 0u);
      v_scale_tq.assign(n_heads_tot, 0u);
      k_pool_bf16.clear();
      v_pool_bf16.clear();
    } else {
      const size_t elems = static_cast<size_t>(total_pages) * static_cast<size_t>(page_size) *
                           static_cast<size_t>(kv_dim);
      k_pool_bf16.assign(elems, 0u);
      v_pool_bf16.assign(elems, 0u);
      k_pool_tq.clear();
      v_pool_tq.clear();
      k_scale_tq.clear();
      v_scale_tq.clear();
    }
    free_pages.resize(static_cast<size_t>(total_pages));
    for (int32_t i = 0; i < total_pages; ++i) {
      free_pages[static_cast<size_t>(i)] = total_pages - 1 - i;
    }
  }

  [[nodiscard]] int32_t alloc_page() noexcept {
    if (free_pages.empty()) return -1;
    const int32_t pid = free_pages.back();
    free_pages.pop_back();
    return pid;
  }

  void free_page(int32_t pid) noexcept {
    if (pid >= 0 && pid < total_pages) {
      free_pages.push_back(pid);
    }
  }

  [[nodiscard]] int32_t free_page_count() const noexcept {
    return static_cast<int32_t>(free_pages.size());
  }
};

struct DSparkSlotContext {
  int32_t max_ctx = 0;
  int32_t ctx_len = 0;
  int32_t kv_dim = 0;  // n_kv_heads * head_dim
  int32_t head_dim = 128;
  int32_t hidden = 0;
  int32_t n_layers = kDSparkLayers;
  int32_t swa_ring_cap = 0;   // 0 = dense [0..max_ctx), >0 = SWA circular ring
  int32_t frnn_ring_cap = 0;  // 0 = disabled, >0 = circular BF16 f_rnn[pos % frnn_ring_cap, D]
  int32_t page_size = kDSparkGlobalPageSize;
  tq_kv::VellumKvQuantMode kv_quant = tq_kv::VellumKvQuantMode::FP16;
  std::array<bool, kMaxDSparkLayers> layer_is_swa{};
  std::array<std::vector<uint16_t>, kMaxDSparkLayers> ctx_k_bf16{};
  std::array<std::vector<uint16_t>, kMaxDSparkLayers> ctx_v_bf16{};
  std::array<std::vector<int32_t>, kMaxDSparkLayers> global_page_tables{};
  DSparkGlobalKvPool* global_pool = nullptr;
  std::vector<uint16_t> frnn_ring_bf16{};
  // Initial rank-R Markov RNN hidden state for this slot.
  std::vector<float> frnn_init{};

  // v1 dense allocation (retained for backwards compatibility with existing v1 callers/tests).
  void allocate(int32_t max_ctx_tokens, int32_t kv_width, int32_t markov_rank) {
    max_ctx = max_ctx_tokens;
    ctx_len = 0;
    kv_dim = kv_width;
    head_dim = 128;
    hidden = 0;
    n_layers = kDSparkLayers;
    swa_ring_cap = 0;
    frnn_ring_cap = 0;
    kv_quant = tq_kv::VellumKvQuantMode::FP16;
    global_pool = nullptr;
    layer_is_swa.fill(false);
    const size_t elems = static_cast<size_t>(max_ctx) * static_cast<size_t>(kv_dim);
    for (int32_t l = 0; l < kMaxDSparkLayers; ++l) {
      global_page_tables[static_cast<size_t>(l)].clear();
      if (l < kDSparkLayers) {
        ctx_k_bf16[static_cast<size_t>(l)].assign(elems, 0u);
        ctx_v_bf16[static_cast<size_t>(l)].assign(elems, 0u);
      } else {
        ctx_k_bf16[static_cast<size_t>(l)].clear();
        ctx_v_bf16[static_cast<size_t>(l)].clear();
      }
    }
    frnn_ring_bf16.clear();
    frnn_init.assign(static_cast<size_t>(markov_rank), 0.0f);
  }

  // v2 bounded-memory allocation: SWA layers + f_rnn use O(swa_cap) BF16 rings; global layers use shared pool!
  void allocate_v2(int32_t max_ctx_tokens,
                   int32_t swa_cap,
                   int32_t kv_width,
                   int32_t hidden_d,
                   int32_t markov_rank,
                   int32_t num_layers,
                   std::span<const bool> is_swa,
                   DSparkGlobalKvPool* pool,
                   tq_kv::VellumKvQuantMode mode = tq_kv::VellumKvQuantMode::FP16,
                   int32_t hd = 128) {
    max_ctx = max_ctx_tokens;
    ctx_len = 0;
    kv_dim = kv_width;
    head_dim = (hd > 0) ? hd : 128;
    hidden = hidden_d;
    n_layers = std::min(num_layers, kMaxDSparkLayers);
    swa_ring_cap = std::max(1, swa_cap);
    frnn_ring_cap = swa_ring_cap;
    global_pool = pool;
    page_size = pool ? std::max(1, pool->page_size) : kDSparkGlobalPageSize;
    kv_quant = (mode != tq_kv::VellumKvQuantMode::FP16 &&
                head_dim == 128 && (kv_dim % 128) == 0 && pool && pool->kv_quant == mode)
                   ? mode
                   : tq_kv::VellumKvQuantMode::FP16;
    layer_is_swa.fill(true);
    for (int32_t l = 0; l < n_layers; ++l) {
      layer_is_swa[static_cast<size_t>(l)] =
          (static_cast<size_t>(l) < is_swa.size()) ? is_swa[static_cast<size_t>(l)] : true;
    }
    for (int32_t l = 0; l < kMaxDSparkLayers; ++l) {
      global_page_tables[static_cast<size_t>(l)].clear();
      if (l < n_layers && (layer_is_swa[static_cast<size_t>(l)] || pool == nullptr)) {
        const size_t tok_cap = layer_is_swa[static_cast<size_t>(l)]
                                   ? static_cast<size_t>(swa_ring_cap)
                                   : static_cast<size_t>(max_ctx);
        const size_t elems = tok_cap * static_cast<size_t>(kv_dim);
        ctx_k_bf16[static_cast<size_t>(l)].assign(elems, 0u);
        ctx_v_bf16[static_cast<size_t>(l)].assign(elems, 0u);
      } else {
        ctx_k_bf16[static_cast<size_t>(l)].clear();
        ctx_v_bf16[static_cast<size_t>(l)].clear();
      }
    }
    frnn_ring_bf16.assign(static_cast<size_t>(frnn_ring_cap) * static_cast<size_t>(hidden_d), 0u);
    frnn_init.assign(static_cast<size_t>(markov_rank), 0.0f);
  }

  void trim_and_free_pages(int32_t keep_len) noexcept {
    const int32_t clamped = std::max(0, std::min(keep_len, ctx_len));
    if (global_pool) {
      const int32_t keep_pages = (clamped + page_size - 1) / page_size;
      for (int32_t l = 0; l < n_layers; ++l) {
        auto& pt = global_page_tables[static_cast<size_t>(l)];
        while (static_cast<int32_t>(pt.size()) > keep_pages) {
          global_pool->free_page(pt.back());
          pt.pop_back();
        }
      }
    }
    ctx_len = clamped;
  }

  [[nodiscard]] const uint16_t* kv_row_k(int32_t layer_idx, int32_t pos) const noexcept {
    if (pos < 0 || layer_idx < 0 || layer_idx >= n_layers) return nullptr;
    if (!layer_is_swa[static_cast<size_t>(layer_idx)] && global_pool) {
      const int32_t lp = pos / page_size;
      const auto& pt = global_page_tables[static_cast<size_t>(layer_idx)];
      if (lp >= static_cast<int32_t>(pt.size()) || pt[static_cast<size_t>(lp)] < 0) return nullptr;
      const size_t slot_idx =
          static_cast<size_t>(pt[static_cast<size_t>(lp)]) * static_cast<size_t>(page_size) +
          static_cast<size_t>(pos % page_size);
      return global_pool->k_pool_bf16.data() + slot_idx * static_cast<size_t>(kv_dim);
    }
    const auto& vec = ctx_k_bf16[static_cast<size_t>(layer_idx)];
    if (vec.empty()) return nullptr;
    const int32_t rpos = (layer_is_swa[static_cast<size_t>(layer_idx)] && swa_ring_cap > 0)
                             ? (pos % swa_ring_cap)
                             : pos;
    return vec.data() + static_cast<size_t>(rpos) * static_cast<size_t>(kv_dim);
  }

  [[nodiscard]] const uint16_t* kv_row_v(int32_t layer_idx, int32_t pos) const noexcept {
    if (pos < 0 || layer_idx < 0 || layer_idx >= n_layers) return nullptr;
    if (!layer_is_swa[static_cast<size_t>(layer_idx)] && global_pool) {
      const int32_t lp = pos / page_size;
      const auto& pt = global_page_tables[static_cast<size_t>(layer_idx)];
      if (lp >= static_cast<int32_t>(pt.size()) || pt[static_cast<size_t>(lp)] < 0) return nullptr;
      const size_t slot_idx =
          static_cast<size_t>(pt[static_cast<size_t>(lp)]) * static_cast<size_t>(page_size) +
          static_cast<size_t>(pos % page_size);
      return global_pool->v_pool_bf16.data() + slot_idx * static_cast<size_t>(kv_dim);
    }
    const auto& vec = ctx_v_bf16[static_cast<size_t>(layer_idx)];
    if (vec.empty()) return nullptr;
    const int32_t rpos = (layer_is_swa[static_cast<size_t>(layer_idx)] && swa_ring_cap > 0)
                             ? (pos % swa_ring_cap)
                             : pos;
    return vec.data() + static_cast<size_t>(rpos) * static_cast<size_t>(kv_dim);
  }

  [[nodiscard]] int64_t global_tq_head_index(int32_t layer_idx, int32_t pos, int32_t kvh) const noexcept {
    if (pos < 0 || layer_idx < 0 || layer_idx >= n_layers ||
        layer_is_swa[static_cast<size_t>(layer_idx)] || !global_pool ||
        kv_quant == tq_kv::VellumKvQuantMode::FP16) {
      return -1;
    }
    const int32_t lp = pos / page_size;
    const auto& pt = global_page_tables[static_cast<size_t>(layer_idx)];
    if (lp >= static_cast<int32_t>(pt.size()) || pt[static_cast<size_t>(lp)] < 0) return -1;
    const int64_t slot_idx =
        static_cast<int64_t>(pt[static_cast<size_t>(lp)]) * static_cast<int64_t>(page_size) +
        static_cast<int64_t>(pos % page_size);
    const int32_t n_kv = kv_dim / 128;
    return slot_idx * static_cast<int64_t>(n_kv) + static_cast<int64_t>(kvh);
  }

  void reset() noexcept {
    trim_and_free_pages(0);
    for (int32_t l = 0; l < kMaxDSparkLayers; ++l) {
      auto& k = ctx_k_bf16[static_cast<size_t>(l)];
      auto& v = ctx_v_bf16[static_cast<size_t>(l)];
      if (!k.empty()) std::memset(k.data(), 0, k.size() * sizeof(uint16_t));
      if (!v.empty()) std::memset(v.data(), 0, v.size() * sizeof(uint16_t));
    }
    if (!frnn_ring_bf16.empty()) {
      std::memset(frnn_ring_bf16.data(), 0, frnn_ring_bf16.size() * sizeof(uint16_t));
    }
    if (!frnn_init.empty()) std::memset(frnn_init.data(), 0, frnn_init.size() * sizeof(float));
  }
};

struct DSparkCandidateDist {
  int32_t n_cand = 0;
  std::vector<int32_t> cand_ids{};
  std::vector<float> probs{};  // Normalized q over cand_ids (sum(probs) == 1.0)
};

// ---------------------------------------------------------------------------
// 2. Host Reference Primitives (Exact Non-Causal Block-8 & Split-KV Math)
// ---------------------------------------------------------------------------

inline void host_rmsnorm_row(
    const float* x, const float* w, float* y, int32_t dim, float eps) noexcept {
  float ss = 0.0f;
  for (int32_t i = 0; i < dim; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
  for (int32_t i = 0; i < dim; ++i) {
    y[i] = x[i] * inv * (w ? w[i] : 1.0f);
  }
}

// Split-half (NEOX) RoPE on first `rot_dim` coordinates (`rot_dim = head_dim` for full RoPE, `head_dim/2` for half).
inline void host_rope_head(
    float* head, int32_t head_dim, int32_t rot_dim, int32_t pos, float theta) noexcept {
  const int32_t rdim = (rot_dim > 0 && rot_dim <= head_dim) ? rot_dim : head_dim;
  const int32_t half_rot = rdim / 2;
  for (int32_t i = 0; i < half_rot; ++i) {
    const float exponent = -2.0f * static_cast<float>(i) / static_cast<float>(rdim);
    const float freq = std::pow(theta, exponent);
    const float angle = static_cast<float>(pos) * freq;
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    const float x0 = head[i];
    const float x1 = head[i + half_rot];
    head[i] = x0 * c - x1 * s;
    head[i + half_rot] = x0 * s + x1 * c;
  }
}

inline void host_half_rope_head(
    float* head, int32_t head_dim, int32_t pos, float theta) noexcept {
  host_rope_head(head, head_dim, head_dim / 2, pos, theta);
}

// Scatter v2 Inkwell target taps [n_taps, D] -> f_rnn[pos % ring] and per-layer K/V (SWA ring or paged global).
inline bool host_scatter_dspark_context_v2(
    const DSparkWeightsView& w,
    DSparkSlotContext& slot_ctx,
    int32_t pos,
    std::span<const float* const> taps) noexcept {
  const int32_t D = w.cfg.hidden;
  const int32_t KV = w.cfg.n_kv_heads;
  const int32_t hd = w.cfg.head_dim;
  const int32_t kv_dim = KV * hd;
  const int32_t n_taps = w.cfg.n_taps;
  const int32_t n_layers = w.cfg.n_layers;
  const int32_t rope_dim = (w.cfg.rope_dims > 0) ? w.cfg.rope_dims : hd;
  if (pos < 0 || pos >= slot_ctx.max_ctx || n_taps <= 0 ||
      static_cast<int32_t>(taps.size()) < n_taps || n_layers <= 0 || n_layers > kMaxDSparkLayers) {
    return false;
  }
  for (int32_t t = 0; t < n_taps; ++t) {
    if (!taps[static_cast<size_t>(t)]) return false;
  }

  std::vector<float> mixed(static_cast<size_t>(D), 0.0f);
  std::vector<float> normed(static_cast<size_t>(D), 0.0f);

  // 1. Update Markov f_rnn[pos % frnn_ring_cap] if markov_ctx_mix is present.
  if (w.markov_ctx_mix && slot_ctx.frnn_ring_cap > 0 &&
      slot_ctx.frnn_ring_bf16.size() >= static_cast<size_t>(slot_ctx.frnn_ring_cap) * static_cast<size_t>(D)) {
    std::fill(mixed.begin(), mixed.end(), 0.0f);
    for (int32_t t = 0; t < n_taps; ++t) {
      const float wt = w.markov_ctx_mix[t];
      const float* tp = taps[static_cast<size_t>(t)];
      for (int32_t d = 0; d < D; ++d) mixed[static_cast<size_t>(d)] += wt * tp[d];
    }
    host_rmsnorm_row(mixed.data(), w.markov_ctx_norm, normed.data(), D, w.rms_eps);
    const int32_t rpos = pos % slot_ctx.frnn_ring_cap;
    uint16_t* dst_frnn = slot_ctx.frnn_ring_bf16.data() + static_cast<size_t>(rpos) * static_cast<size_t>(D);
    for (int32_t d = 0; d < D; ++d) dst_frnn[d] = quant::f32_to_bf16(normed[static_cast<size_t>(d)]);
  }

  // 2. Per-layer raw linear mix -> ctx_norm -> attn_k_ctx / attn_v_ctx -> k_ctx_norm + RoPE -> KV store.
  std::vector<float> k_ctx(static_cast<size_t>(kv_dim), 0.0f);
  std::vector<float> v_ctx(static_cast<size_t>(kv_dim), 0.0f);
  for (int32_t l = 0; l < n_layers; ++l) {
    const auto& lw = w.layers[static_cast<size_t>(l)];
    if (!lw.ctx_mix || !lw.w_k_ctx || !lw.w_v_ctx) return false;
    std::fill(mixed.begin(), mixed.end(), 0.0f);
    for (int32_t t = 0; t < n_taps; ++t) {
      const float wt = lw.ctx_mix[t];
      const float* tp = taps[static_cast<size_t>(t)];
      for (int32_t d = 0; d < D; ++d) mixed[static_cast<size_t>(d)] += wt * tp[d];
    }
    host_rmsnorm_row(mixed.data(), lw.ctx_norm, normed.data(), D, w.rms_eps);
    hip_gemm_moe::host_bf16_linear(lw.w_k_ctx, normed.data(), nullptr, k_ctx.data(), 1, kv_dim, D);
    hip_gemm_moe::host_bf16_linear(lw.w_v_ctx, normed.data(), nullptr, v_ctx.data(), 1, kv_dim, D);
    for (int32_t h = 0; h < KV; ++h) {
      float* kh = k_ctx.data() + static_cast<size_t>(h * hd);
      host_rmsnorm_row(kh, lw.k_ctx_norm, kh, hd, w.rms_eps);
      host_rope_head(kh, hd, rope_dim, pos, w.cfg.rope_theta);
    }

    const bool is_swa = (l < static_cast<int32_t>(w.cfg.all_layer_is_swa.size()))
                            ? w.cfg.all_layer_is_swa[static_cast<size_t>(l)]
                            : w.cfg.layer_is_swa[static_cast<size_t>(l)];
    if (!is_swa && slot_ctx.global_pool &&
        slot_ctx.kv_quant != tq_kv::VellumKvQuantMode::FP16 && hd == 128) {
      const int32_t lp = pos / slot_ctx.page_size;
      auto& pt = slot_ctx.global_page_tables[static_cast<size_t>(l)];
      while (static_cast<int32_t>(pt.size()) <= lp) {
        const int32_t pid = slot_ctx.global_pool->alloc_page();
        if (pid < 0) return false;
        pt.push_back(pid);
      }
      const size_t slot_idx =
          static_cast<size_t>(pt[static_cast<size_t>(lp)]) * static_cast<size_t>(slot_ctx.page_size) +
          static_cast<size_t>(pos % slot_ctx.page_size);
      const size_t head_bytes = tq_kv::kv_head_payload_bytes(slot_ctx.kv_quant, 128);
      for (int32_t h = 0; h < KV; ++h) {
        const size_t h_idx = slot_idx * static_cast<size_t>(KV) + static_cast<size_t>(h);
        uint8_t* dst_k = slot_ctx.global_pool->k_pool_tq.data() + h_idx * head_bytes;
        uint8_t* dst_v = slot_ctx.global_pool->v_pool_tq.data() + h_idx * head_bytes;
        if (slot_ctx.kv_quant == tq_kv::VellumKvQuantMode::TQ4) {
          tq_kv::tq4_quantize_128_host(
              k_ctx.data() + static_cast<size_t>(h * hd), /*is_key=*/true,
              dst_k, &slot_ctx.global_pool->k_scale_tq[h_idx]);
          tq_kv::tq4_quantize_128_host(
              v_ctx.data() + static_cast<size_t>(h * hd), /*is_key=*/false,
              dst_v, &slot_ctx.global_pool->v_scale_tq[h_idx]);
        } else {
          tq_kv::tq8_quantize_128_host(
              k_ctx.data() + static_cast<size_t>(h * hd),
              reinterpret_cast<int8_t*>(dst_k), &slot_ctx.global_pool->k_scale_tq[h_idx]);
          tq_kv::tq8_quantize_128_host(
              v_ctx.data() + static_cast<size_t>(h * hd),
              reinterpret_cast<int8_t*>(dst_v), &slot_ctx.global_pool->v_scale_tq[h_idx]);
        }
      }
      continue;
    }
    uint16_t* dst_k = nullptr;
    uint16_t* dst_v = nullptr;
    if (!is_swa && slot_ctx.global_pool) {
      const int32_t lp = pos / slot_ctx.page_size;
      auto& pt = slot_ctx.global_page_tables[static_cast<size_t>(l)];
      while (static_cast<int32_t>(pt.size()) <= lp) {
        const int32_t pid = slot_ctx.global_pool->alloc_page();
        if (pid < 0) return false;
        pt.push_back(pid);
      }
      const size_t slot_idx =
          static_cast<size_t>(pt[static_cast<size_t>(lp)]) * static_cast<size_t>(slot_ctx.page_size) +
          static_cast<size_t>(pos % slot_ctx.page_size);
      dst_k = slot_ctx.global_pool->k_pool_bf16.data() + slot_idx * static_cast<size_t>(kv_dim);
      dst_v = slot_ctx.global_pool->v_pool_bf16.data() + slot_idx * static_cast<size_t>(kv_dim);
    } else {
      const int32_t rpos = (is_swa && slot_ctx.swa_ring_cap > 0) ? (pos % slot_ctx.swa_ring_cap) : pos;
      dst_k = slot_ctx.ctx_k_bf16[static_cast<size_t>(l)].data() +
              static_cast<size_t>(rpos) * static_cast<size_t>(kv_dim);
      dst_v = slot_ctx.ctx_v_bf16[static_cast<size_t>(l)].data() +
              static_cast<size_t>(rpos) * static_cast<size_t>(kv_dim);
    }
    for (int32_t i = 0; i < kv_dim; ++i) {
      dst_k[i] = quant::f32_to_bf16(k_ctx[static_cast<size_t>(i)]);
      dst_v[i] = quant::f32_to_bf16(v_ctx[static_cast<size_t>(i)]);
    }
  }
  if (pos + 1 > slot_ctx.ctx_len) slot_ctx.ctx_len = pos + 1;
  return true;
}

// Scatter 4 target taps [4, D] -> fused context -> per-layer BF16 K/V ring at `pos`.
inline bool host_scatter_dspark_context(
    const DSparkWeightsView& w,
    DSparkSlotContext& slot_ctx,
    int32_t pos,
    std::array<const float*, kVellumDSparkTapCount> taps) noexcept {
  const int32_t D = w.cfg.hidden;
  const int32_t H = w.cfg.n_q_heads;
  const int32_t KV = w.cfg.n_kv_heads;
  const int32_t hd = w.cfg.head_dim;
  if (pos < 0 || pos >= slot_ctx.max_ctx || !w.ctx_fc_bf16) return false;

  std::vector<float> cat(static_cast<size_t>(4 * D));
  for (int32_t t = 0; t < kVellumDSparkTapCount; ++t) {
    if (!taps[static_cast<size_t>(t)]) return false;
    std::memcpy(cat.data() + static_cast<size_t>(t * D),
                taps[static_cast<size_t>(t)], static_cast<size_t>(D) * sizeof(float));
  }
  std::vector<float> fused(static_cast<size_t>(D), 0.0f);
  hip_gemm_moe::host_bf16_linear(w.ctx_fc_bf16, cat.data(), nullptr, fused.data(), 1, D, 4 * D);
  host_rmsnorm_row(fused.data(), w.ctx_norm, fused.data(), D, w.rms_eps);

  const int32_t qkv_dim = (H + 2 * KV) * hd;
  const int32_t q_dim = H * hd;
  const int32_t kv_dim = KV * hd;
  std::vector<float> qkv(static_cast<size_t>(qkv_dim), 0.0f);

  for (int32_t l = 0; l < kDSparkLayers; ++l) {
    const auto& lw = w.layers[static_cast<size_t>(l)];
    hip_gemm_moe::host_bf16_linear(lw.w_qkv, fused.data(), nullptr, qkv.data(), 1, qkv_dim, D);
    float* k_ptr = qkv.data() + q_dim;
    const float* v_ptr = qkv.data() + q_dim + kv_dim;
    for (int32_t h = 0; h < KV; ++h) {
      float* kh = k_ptr + static_cast<size_t>(h * hd);
      host_rmsnorm_row(kh, lw.k_norm, kh, hd, w.rms_eps);
      host_half_rope_head(kh, hd, pos, w.cfg.rope_theta);
    }
    uint16_t* dst_k = slot_ctx.ctx_k_bf16[static_cast<size_t>(l)].data() +
                      static_cast<size_t>(pos) * static_cast<size_t>(kv_dim);
    uint16_t* dst_v = slot_ctx.ctx_v_bf16[static_cast<size_t>(l)].data() +
                      static_cast<size_t>(pos) * static_cast<size_t>(kv_dim);
    for (int32_t i = 0; i < kv_dim; ++i) {
      dst_k[i] = quant::f32_to_bf16(k_ptr[i]);
      dst_v[i] = quant::f32_to_bf16(v_ptr[i]);
    }
  }
  if (pos + 1 > slot_ctx.ctx_len) slot_ctx.ctx_len = pos + 1;
  return true;
}

// Build [K * block_rows, D] input matrix:
// row si*block_rows+0 = anchor embed (RMSNorm'd by token_embd_norm in v2),
// rows si*block_rows+1..block_rows-1 = mask embed (per-row in v2, single row in v1).
inline void host_interleave_anchor_masks(
    const DSparkWeightsView& w,
    const VellumDSparkBatchRequest& req,
    float* x_out,
    int32_t block_rows = kDSparkBlockSize) noexcept {
  const int32_t D = w.cfg.hidden;
  for (int32_t si = 0; si < req.count; ++si) {
    const int32_t tok = req.owners[static_cast<size_t>(si)].anchor_token;
    const uint16_t* emb_row =
        w.embed_bf16 + static_cast<size_t>(tok) * static_cast<size_t>(D);
    float* dst0 = x_out + static_cast<size_t>(si * block_rows) * static_cast<size_t>(D);
    for (int32_t d = 0; d < D; ++d) dst0[d] = quant::bf16_to_f32(emb_row[d]);
    if (w.cfg.is_inkwell_v2 && w.token_embd_norm) {
      host_rmsnorm_row(dst0, w.token_embd_norm, dst0, D, w.rms_eps);
    }
    for (int32_t r = 1; r < block_rows; ++r) {
      float* dst = x_out + static_cast<size_t>(si * block_rows + r) * static_cast<size_t>(D);
      const float* msrc = w.cfg.is_inkwell_v2
                              ? (w.mask_embed + static_cast<size_t>(r - 1) * static_cast<size_t>(D))
                              : w.mask_embed;
      std::memcpy(dst, msrc, static_cast<size_t>(D) * sizeof(float));
    }
  }
}

// Owner-local non-causal Block split-KV attention for one layer across K owners.
// Each owner si attends over its own ctx_k/ctx_v [k_start .. anchor_pos - 1] PLUS
// its own `block_rows` current draft block rows, completely isolated from other owners.
inline void host_dspark_pair_attn_multi(
    const DSparkWeightsView& w,
    int32_t layer_idx,
    const VellumDSparkBatchRequest& req,
    std::span<const DSparkSlotContext> slot_ctxs,
    const float* Q,        // [K*block_rows, H*hd]
    const float* drf_K,    // [K*block_rows, KV*hd]
    const float* drf_V,    // [K*block_rows, KV*hd]
    float* out,            // [K*block_rows, H*hd]
    int32_t splits,
    int32_t block_rows = kDSparkBlockSize) noexcept {
  const int32_t H = w.cfg.n_q_heads;
  const int32_t KV = w.cfg.n_kv_heads;
  const int32_t hd = w.cfg.head_dim;
  const int32_t gqa = H / KV;
  const bool is_swa = (layer_idx < static_cast<int32_t>(w.cfg.all_layer_is_swa.size()) &&
                       w.cfg.is_inkwell_v2)
                          ? w.cfg.all_layer_is_swa[static_cast<size_t>(layer_idx)]
                          : w.cfg.layer_is_swa[static_cast<size_t>(layer_idx)];
  const int32_t swa_win = is_swa ? w.cfg.swa_window : 0;
  const int32_t eff_swa = (w.cfg.is_inkwell_v2 && swa_win > 0) ? (swa_win - 1) : swa_win;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const int32_t eff_splits = std::max(1, splits);

  std::vector<float> part_m(static_cast<size_t>(eff_splits));
  std::vector<float> part_l(static_cast<size_t>(eff_splits));
  std::vector<float> part_o(static_cast<size_t>(eff_splits) * static_cast<size_t>(hd));

  for (int32_t si = 0; si < req.count; ++si) {
    const int32_t slot = req.owners[static_cast<size_t>(si)].slot;
    const int32_t anchor_pos = req.owners[static_cast<size_t>(si)].anchor_pos;
    const auto& sctx = slot_ctxs[static_cast<size_t>(slot)];

    const int32_t k_avail = std::min(anchor_pos, sctx.ctx_len);
    const int32_t k_start = (eff_swa > 0 && k_avail > eff_swa) ? (k_avail - eff_swa) : 0;
    const int32_t ctx_span = k_avail - k_start;

    for (int32_t r = 0; r < block_rows; ++r) {
      const int32_t row_idx = si * block_rows + r;
      const int32_t q_pos = anchor_pos + r;
      for (int32_t h = 0; h < H; ++h) {
        const int32_t kvh = h / gqa;
        const float* qh = Q + (static_cast<size_t>(row_idx) * H + h) * hd;

        // Stage 1: Independent split-KV online softmax partitions.
        for (int32_t sp = 0; sp < eff_splits; ++sp) {
          float m_val = -std::numeric_limits<float>::infinity();
          float l_val = 0.0f;
          float* o_sp = part_o.data() + static_cast<size_t>(sp * hd);
          std::memset(o_sp, 0, static_cast<size_t>(hd) * sizeof(float));

          const int32_t beg = k_start + (ctx_span * sp) / eff_splits;
          const int32_t end = k_start + (ctx_span * (sp + 1)) / eff_splits;
          const bool use_global_tq =
              (!is_swa && sctx.global_pool &&
               sctx.kv_quant != tq_kv::VellumKvQuantMode::FP16 && hd == 128);
          std::array<float, 128> qh_rot{};
          std::array<float, 128> kh_tmp{};
          std::array<float, 128> vh_tmp{};
          if (use_global_tq) {
            std::memcpy(qh_rot.data(), qh, 128 * sizeof(float));
            tq_kv::fwht128_host(qh_rot.data(), /*inverse=*/false);
          }
          for (int32_t p = beg; p < end; ++p) {
            if (w.cfg.is_inkwell_v2 && swa_win > 0 && (q_pos - p) >= swa_win) continue;
            float dot = 0.0f;
            if (use_global_tq) {
              const int64_t h_idx = sctx.global_tq_head_index(layer_idx, p, kvh);
              if (h_idx < 0) continue;
              const size_t head_bytes = tq_kv::kv_head_payload_bytes(sctx.kv_quant, 128);
              const uint8_t* kp =
                  sctx.global_pool->k_pool_tq.data() + static_cast<size_t>(h_idx) * head_bytes;
              const uint8_t* vp =
                  sctx.global_pool->v_pool_tq.data() + static_cast<size_t>(h_idx) * head_bytes;
              const uint16_t ks = sctx.global_pool->k_scale_tq[static_cast<size_t>(h_idx)];
              const uint16_t vs = sctx.global_pool->v_scale_tq[static_cast<size_t>(h_idx)];
              if (sctx.kv_quant == tq_kv::VellumKvQuantMode::TQ4) {
                tq_kv::tq4_dequantize_128_host(kp, ks, kh_tmp.data());
                tq_kv::tq4_dequantize_128_host(vp, vs, vh_tmp.data());
              } else {
                tq_kv::tq8_dequantize_128_host(
                    reinterpret_cast<const int8_t*>(kp), ks, kh_tmp.data());
                tq_kv::tq8_dequantize_128_host(
                    reinterpret_cast<const int8_t*>(vp), vs, vh_tmp.data());
              }
              for (int32_t d = 0; d < 128; ++d) {
                dot += qh_rot[static_cast<size_t>(d)] * kh_tmp[static_cast<size_t>(d)];
              }
              const float s = dot * scale;
              const float m_new = std::max(m_val, s);
              const float alpha = std::isfinite(m_val) ? std::exp(m_val - m_new) : 0.0f;
              const float beta = std::exp(s - m_new);
              l_val = l_val * alpha + beta;
              for (int32_t d = 0; d < 128; ++d) {
                o_sp[d] = o_sp[d] * alpha + beta * vh_tmp[static_cast<size_t>(d)];
              }
              m_val = m_new;
              continue;
            }
            const uint16_t* k_row = sctx.kv_row_k(layer_idx, p);
            const uint16_t* v_row = sctx.kv_row_v(layer_idx, p);
            if (!k_row || !v_row) continue;
            const uint16_t* kh = k_row + static_cast<size_t>(kvh) * static_cast<size_t>(hd);
            const uint16_t* vh = v_row + static_cast<size_t>(kvh) * static_cast<size_t>(hd);
            for (int32_t d = 0; d < hd; ++d) dot += qh[d] * quant::bf16_to_f32(kh[d]);
            const float s = dot * scale;
            const float m_new = std::max(m_val, s);
            const float alpha = std::isfinite(m_val) ? std::exp(m_val - m_new) : 0.0f;
            const float beta = std::exp(s - m_new);
            l_val = l_val * alpha + beta;
            for (int32_t d = 0; d < hd; ++d) {
              o_sp[d] = o_sp[d] * alpha + beta * quant::bf16_to_f32(vh[d]);
            }
            m_val = m_new;
          }
          if (use_global_tq && l_val > 0.0f) {
            tq_kv::fwht128_host(o_sp, /*inverse=*/true);
          }

          // Last split appends all `block_rows` non-causal draft block keys/values of owner si.
          if (sp == eff_splits - 1) {
            for (int32_t dr = 0; dr < block_rows; ++dr) {
              const int32_t drow = si * block_rows + dr;
              const float* kh = drf_K + (static_cast<size_t>(drow) * KV + kvh) * hd;
              const float* vh = drf_V + (static_cast<size_t>(drow) * KV + kvh) * hd;
              float dot = 0.0f;
              for (int32_t d = 0; d < hd; ++d) dot += qh[d] * kh[d];
              const float s = dot * scale;
              const float m_new = std::max(m_val, s);
              const float alpha = std::isfinite(m_val) ? std::exp(m_val - m_new) : 0.0f;
              const float beta = std::exp(s - m_new);
              l_val = l_val * alpha + beta;
              for (int32_t d = 0; d < hd; ++d) o_sp[d] = o_sp[d] * alpha + beta * vh[d];
              m_val = m_new;
            }
          }
          part_m[static_cast<size_t>(sp)] = m_val;
          part_l[static_cast<size_t>(sp)] = l_val;
        }

        // Stage 2: Exact log-sum-exp combine across all splits.
        float g_max = -std::numeric_limits<float>::infinity();
        for (int32_t sp = 0; sp < eff_splits; ++sp) {
          if (part_l[static_cast<size_t>(sp)] > 0.0f && part_m[static_cast<size_t>(sp)] > g_max) {
            g_max = part_m[static_cast<size_t>(sp)];
          }
        }
        float* dst_o = out + (static_cast<size_t>(row_idx) * H + h) * hd;
        std::memset(dst_o, 0, static_cast<size_t>(hd) * sizeof(float));
        float g_l = 0.0f;
        for (int32_t sp = 0; sp < eff_splits; ++sp) {
          if (part_l[static_cast<size_t>(sp)] <= 0.0f) continue;
          const float fac = std::exp(part_m[static_cast<size_t>(sp)] - g_max);
          g_l += part_l[static_cast<size_t>(sp)] * fac;
          const float* o_sp = part_o.data() + static_cast<size_t>(sp * hd);
          for (int32_t d = 0; d < hd; ++d) dst_o[d] += o_sp[d] * fac;
        }
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        for (int32_t d = 0; d < hd; ++d) dst_o[d] *= inv_l;
      }
    }
  }
}

// Single-pass shared BF16 unembed screen over M_scr = K * n_draft rows, returning
// top-C (C <= 512) candidate token IDs & base logits per (owner, draft_step).
inline void host_dspark_unembed_screen_multi(
    const DSparkWeightsView& w,
    const float* hidden_normed,  // [K * n_draft, D]
    int32_t m_scr,
    int32_t n_cand,
    std::vector<int32_t>& cand_ids,    // [m_scr * n_cand]
    std::vector<float>& cand_logits) {  // [m_scr * n_cand]
  const int32_t D = w.cfg.hidden;
  const int32_t V = w.vocab_size;
  const int32_t C = std::min(n_cand, V);
  cand_ids.assign(static_cast<size_t>(m_scr * C), 0);
  cand_logits.assign(static_cast<size_t>(m_scr * C), -std::numeric_limits<float>::infinity());

  std::vector<std::vector<std::pair<float, int32_t>>> all_scores(static_cast<size_t>(m_scr));
  for (int32_t r = 0; r < m_scr; ++r) all_scores[static_cast<size_t>(r)].resize(static_cast<size_t>(V));

  // Single weight pass over unembed_bf16[V, D] shared across all M_scr rows!
  std::vector<float> u_row(static_cast<size_t>(D));
  for (int32_t v = 0; v < V; ++v) {
    const uint16_t* u_bf16 = w.unembed_bf16 + static_cast<size_t>(v) * static_cast<size_t>(D);
    for (int32_t d = 0; d < D; ++d) u_row[static_cast<size_t>(d)] = quant::bf16_to_f32(u_bf16[d]);
    for (int32_t r = 0; r < m_scr; ++r) {
      const float* hr = hidden_normed + static_cast<size_t>(r * D);
      float dot = 0.0f;
      for (int32_t d = 0; d < D; ++d) dot += u_row[static_cast<size_t>(d)] * hr[d];
      all_scores[static_cast<size_t>(r)][static_cast<size_t>(v)] = {dot, v};
    }
  }

  auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;  // Deterministic smallest-ID tie-break
  };
  for (int32_t r = 0; r < m_scr; ++r) {
    auto& vec = all_scores[static_cast<size_t>(r)];
    std::partial_sort(vec.begin(), vec.begin() + C, vec.end(), cmp);
    for (int32_t c = 0; c < C; ++c) {
      cand_logits[static_cast<size_t>(r * C + c)] = vec[static_cast<size_t>(c)].first;
      cand_ids[static_cast<size_t>(r * C + c)] = vec[static_cast<size_t>(c)].second;
    }
  }
}

// Per-owner screened draw over top-C rescored logits (greedy or temperature softmax).
inline int32_t host_draw_screened_candidates(
    std::span<const int32_t> ids,
    std::span<const float> logits,
    const VellumDSparkDrawControl& draw,
    int32_t step_idx,
    DSparkCandidateDist* dist_out = nullptr) noexcept {
  const size_t C = ids.size();
  if (C == 0 || logits.size() != C) return 0;

  if (draw.greedy || draw.temperature <= 0.0f) {
    size_t best = 0;
    for (size_t i = 1; i < C; ++i) {
      if (logits[i] > logits[best] || (logits[i] == logits[best] && ids[i] < ids[best])) {
        best = i;
      }
    }
    if (dist_out) {
      dist_out->n_cand = static_cast<int32_t>(C);
      dist_out->cand_ids.assign(ids.begin(), ids.end());
      dist_out->probs.assign(C, 0.0f);
      dist_out->probs[best] = 1.0f;
    }
    return ids[best];
  }

  float max_l = logits[0];
  for (size_t i = 1; i < C; ++i) {
    if (logits[i] > max_l) max_l = logits[i];
  }
  const float inv_t = 1.0f / draw.temperature;
  std::vector<float> q(C, 0.0f);
  double z = 0.0;
  for (size_t i = 0; i < C; ++i) {
    const double e = std::exp(static_cast<double>(logits[i] - max_l) * static_cast<double>(inv_t));
    q[i] = static_cast<float>(e);
    z += e;
  }
  const double inv_z = (z > 0.0) ? (1.0 / z) : 0.0;
  for (size_t i = 0; i < C; ++i) {
    q[i] = static_cast<float>(static_cast<double>(q[i]) * inv_z);
  }

  double u = draw.uniforms[static_cast<size_t>(step_idx)];
  if (!(u >= 0.0)) u = 0.0;
  if (u >= 1.0) u = std::nextafter(1.0, 0.0);
  double cdf = 0.0;
  size_t picked = C - 1u;
  for (size_t i = 0; i < C; ++i) {
    cdf += static_cast<double>(q[i]);
    if (u < cdf) {
      picked = i;
      break;
    }
  }
  if (dist_out) {
    dist_out->n_cand = static_cast<int32_t>(C);
    dist_out->cand_ids.assign(ids.begin(), ids.end());
    dist_out->probs = std::move(q);
  }
  return ids[picked];
}

// ---------------------------------------------------------------------------
// 3. Complete Batched Multi-Owner DSpark Runner with Slot-Invariant Graph Cache
// ---------------------------------------------------------------------------

class DSparkBatchRunner {
 public:
  explicit DSparkBatchRunner(size_t max_graph_entries = 64)
      : graph_cache_(max_graph_entries) {}

  void set_ptr_gen(uint64_t ptr_gen) noexcept { ptr_gen_ = ptr_gen; }
  [[nodiscard]] uint64_t ptr_gen() const noexcept { return ptr_gen_; }
  [[nodiscard]] const hip_arena::VellumGraphCacheStats& graph_stats() const noexcept {
    return graph_cache_.stats();
  }

  // Batched multi-owner DSpark proposal (K = 1..8 slots, heterogeneous anchor_pos).
  // Produces bitwise-identical results to K independent solo `dspark_draft_one` calls
  // when `exact_split_override == 1` (single-split exact reference) or matching Splits.
  [[nodiscard]] bool dspark_draft_many(
      const DSparkWeightsView& w,
      std::span<const DSparkSlotContext> slot_ctxs,
      const VellumDSparkBatchRequest& req,
      VellumDSparkBatchResult& out,
      std::string& err,
      std::vector<std::vector<DSparkCandidateDist>>* dists_out = nullptr,
      int32_t exact_split_override = 0) {
    const int32_t max_slots = static_cast<int32_t>(slot_ctxs.size());
    if (!req.validate(max_slots)) {
      err = "dspark_draft_many: invalid batch request";
      return false;
    }
    const int32_t K = req.count;
    const int32_t D = w.cfg.hidden;
    const int32_t H = w.cfg.n_q_heads;
    const int32_t KV = w.cfg.n_kv_heads;
    const int32_t hd = w.cfg.head_dim;
    const int32_t inter = w.cfg.inter;
    const int32_t R = w.cfg.markov_rank;

    int32_t max_draft = 0;
    int32_t max_pos = 0;
    bool any_stochastic = false;
    int32_t max_screen = 1;
    for (int32_t si = 0; si < K; ++si) {
      const auto& o = req.owners[static_cast<size_t>(si)];
      if (o.max_draft > max_draft) max_draft = o.max_draft;
      if (o.anchor_pos > max_pos) max_pos = o.anchor_pos;
      if (!o.draw.greedy && o.draw.temperature > 0.0f) any_stochastic = true;
      if (o.draw.screen_candidates > max_screen) max_screen = o.draw.screen_candidates;
    }
    const int32_t full_splits =
        (exact_split_override > 0)
            ? exact_split_override
            : select_dspark_full_splits(K, max_pos, w.split_kv_threshold);

    if (w.cfg.is_inkwell_v2) {
      return dspark_draft_many_v2(w, slot_ctxs, req, out, err, dists_out, exact_split_override);
    }

    // Slot-permutation-invariant graph cache lookup / capture accounting.
    const auto gkey = make_dspark_graph_key(K, max_draft, any_stochastic, full_splits);
    auto ghit = graph_cache_.lookup(gkey, ptr_gen_);
    out.graph_replayed = ghit.has_value();
    if (!ghit.has_value()) {
      graph_cache_.insert(gkey, reinterpret_cast<void*>(++next_graph_id_), ptr_gen_);
    }

    const int32_t B_tot = K * kDSparkBlockSize;
    std::vector<float> x(static_cast<size_t>(B_tot * D), 0.0f);
    std::vector<float> x_norm(static_cast<size_t>(B_tot * D), 0.0f);
    host_interleave_anchor_masks(w, req, x.data());

    const int32_t q_dim = H * hd;
    const int32_t kv_dim = KV * hd;
    const int32_t qkv_dim = q_dim + 2 * kv_dim;
    std::vector<float> qkv(static_cast<size_t>(B_tot * qkv_dim), 0.0f);
    std::vector<float> Q(static_cast<size_t>(B_tot * q_dim), 0.0f);
    std::vector<float> drf_K(static_cast<size_t>(B_tot * kv_dim), 0.0f);
    std::vector<float> drf_V(static_cast<size_t>(B_tot * kv_dim), 0.0f);
    std::vector<float> attn_out(static_cast<size_t>(B_tot * q_dim), 0.0f);
    std::vector<float> proj_out(static_cast<size_t>(B_tot * D), 0.0f);
    std::vector<float> gate(static_cast<size_t>(B_tot * inter), 0.0f);
    std::vector<float> up(static_cast<size_t>(B_tot * inter), 0.0f);
    std::vector<float> ffn_mid(static_cast<size_t>(B_tot * inter), 0.0f);

    // 3-layer non-causal DSpark transformer sharing weights across all K * 8 rows!
    for (int32_t l = 0; l < kDSparkLayers; ++l) {
      const auto& lw = w.layers[static_cast<size_t>(l)];
      for (int32_t b = 0; b < B_tot; ++b) {
        host_rmsnorm_row(x.data() + static_cast<size_t>(b * D), lw.attn_norm,
                         x_norm.data() + static_cast<size_t>(b * D), D, w.rms_eps);
      }
      hip_gemm_moe::host_bf16_linear(
          lw.w_qkv, x_norm.data(), nullptr, qkv.data(), B_tot, qkv_dim, D);

      for (int32_t si = 0; si < K; ++si) {
        const int32_t base_pos = req.owners[static_cast<size_t>(si)].anchor_pos;
        for (int32_t r = 0; r < kDSparkBlockSize; ++r) {
          const int32_t b = si * kDSparkBlockSize + r;
          const float* src = qkv.data() + static_cast<size_t>(b * qkv_dim);
          float* qb = Q.data() + static_cast<size_t>(b * q_dim);
          float* kb = drf_K.data() + static_cast<size_t>(b * kv_dim);
          float* vb = drf_V.data() + static_cast<size_t>(b * kv_dim);
          std::memcpy(qb, src, static_cast<size_t>(q_dim) * sizeof(float));
          std::memcpy(kb, src + q_dim, static_cast<size_t>(kv_dim) * sizeof(float));
          std::memcpy(vb, src + q_dim + kv_dim, static_cast<size_t>(kv_dim) * sizeof(float));
          for (int32_t h = 0; h < H; ++h) {
            float* qh = qb + static_cast<size_t>(h * hd);
            host_rmsnorm_row(qh, lw.q_norm, qh, hd, w.rms_eps);
            host_half_rope_head(qh, hd, base_pos + r, w.cfg.rope_theta);
          }
          for (int32_t h = 0; h < KV; ++h) {
            float* kh = kb + static_cast<size_t>(h * hd);
            host_rmsnorm_row(kh, lw.k_norm, kh, hd, w.rms_eps);
            host_half_rope_head(kh, hd, base_pos + r, w.cfg.rope_theta);
          }
        }
      }

      const int32_t layer_splits = w.cfg.layer_is_swa[static_cast<size_t>(l)] ? 1 : full_splits;
      host_dspark_pair_attn_multi(
          w, l, req, slot_ctxs, Q.data(), drf_K.data(), drf_V.data(),
          attn_out.data(), layer_splits);

      hip_gemm_moe::host_bf16_linear(
          lw.w_o, attn_out.data(), nullptr, proj_out.data(), B_tot, D, q_dim);
      for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];

      // FFN: RMSNorm -> SwiGLU -> Down -> Residual.
      for (int32_t b = 0; b < B_tot; ++b) {
        host_rmsnorm_row(x.data() + static_cast<size_t>(b * D), lw.ffn_norm,
                         x_norm.data() + static_cast<size_t>(b * D), D, w.rms_eps);
      }
      hip_gemm_moe::host_bf16_linear(
          lw.w_gate, x_norm.data(), nullptr, gate.data(), B_tot, inter, D);
      hip_gemm_moe::host_bf16_linear(
          lw.w_up, x_norm.data(), nullptr, up.data(), B_tot, inter, D);
      for (size_t i = 0; i < ffn_mid.size(); ++i) {
        const float g = gate[i];
        const float silu_g = g / (1.0f + std::exp(-g));
        ffn_mid[i] = silu_g * up[i];
      }
      hip_gemm_moe::host_bf16_linear(
          lw.w_down, ffn_mid.data(), nullptr, proj_out.data(), B_tot, D, inter);
      for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];
    }

    // Gather & final-norm draft rows [si*8 + 1 .. si*8 + max_draft] -> shared top-C screen!
    const int32_t m_scr = K * max_draft;
    std::vector<float> scr_hid(static_cast<size_t>(m_scr * D), 0.0f);
    for (int32_t si = 0; si < K; ++si) {
      for (int32_t t = 0; t < max_draft; ++t) {
        const float* src = x.data() + static_cast<size_t>((si * kDSparkBlockSize + 1 + t) * D);
        float* dst = scr_hid.data() + static_cast<size_t>((si * max_draft + t) * D);
        host_rmsnorm_row(src, w.final_norm, dst, D, w.rms_eps);
      }
    }

    const int32_t C = std::min({max_screen, kDSparkMaxScreenCand, w.vocab_size});
    std::vector<int32_t> cand_ids;
    std::vector<float> cand_base;
    host_dspark_unembed_screen_multi(w, scr_hid.data(), m_scr, C, cand_ids, cand_base);

    // Rank-R Markov RNN update + C-candidate rescore + per-owner screened draw.
    out.count = K;
    if (dists_out) dists_out->assign(static_cast<size_t>(K), {});
    std::vector<float> h_rnn(static_cast<size_t>(R));
    std::vector<float> emb_f32(static_cast<size_t>(D));
    std::vector<float> rnn_in(static_cast<size_t>(R));
    std::vector<float> rnn_rec(static_cast<size_t>(R));
    std::vector<float> corr(static_cast<size_t>(D));
    std::vector<float> rescored(static_cast<size_t>(C));

    for (int32_t si = 0; si < K; ++si) {
      const auto& o = req.owners[static_cast<size_t>(si)];
      auto& res = out.owners[static_cast<size_t>(si)];
      res = {};
      res.slot = o.slot;
      res.n_drafted = o.max_draft;
      res.valid = true;

      const auto& sctx = slot_ctxs[static_cast<size_t>(o.slot)];
      std::memcpy(h_rnn.data(), sctx.frnn_init.data(), static_cast<size_t>(R) * sizeof(float));
      if (dists_out) (*dists_out)[static_cast<size_t>(si)].resize(static_cast<size_t>(o.max_draft));

      int32_t prev_tok = o.anchor_token;
      for (int32_t t = 0; t < o.max_draft; ++t) {
        const uint16_t* erow =
            w.embed_bf16 + static_cast<size_t>(prev_tok) * static_cast<size_t>(D);
        for (int32_t d = 0; d < D; ++d) emb_f32[static_cast<size_t>(d)] = quant::bf16_to_f32(erow[d]);

        hip_gemm_moe::host_bf16_linear(
            w.markov_in_bf16, emb_f32.data(), w.markov_bias, rnn_in.data(), 1, R, D);
        hip_gemm_moe::host_bf16_linear(
            w.markov_h_bf16, h_rnn.data(), nullptr, rnn_rec.data(), 1, R, R);
        for (int32_t r = 0; r < R; ++r) {
          h_rnn[static_cast<size_t>(r)] =
              std::tanh(rnn_in[static_cast<size_t>(r)] + rnn_rec[static_cast<size_t>(r)]);
        }
        hip_gemm_moe::host_bf16_linear(
            w.markov_out_bf16, h_rnn.data(), nullptr, corr.data(), 1, D, R);

        const size_t base_off = static_cast<size_t>((si * max_draft + t) * C);
        for (int32_t c = 0; c < C; ++c) {
          const int32_t tid = cand_ids[base_off + static_cast<size_t>(c)];
          const uint16_t* urow = w.unembed_bf16 + static_cast<size_t>(tid) * static_cast<size_t>(D);
          float delta = 0.0f;
          for (int32_t d = 0; d < D; ++d) {
            delta += quant::bf16_to_f32(urow[d]) * corr[static_cast<size_t>(d)];
          }
          rescored[static_cast<size_t>(c)] = cand_base[base_off + static_cast<size_t>(c)] + delta;
        }

        const int32_t owner_c = std::min(o.draw.screen_candidates, C);
        DSparkCandidateDist* dptr =
            dists_out ? &(*dists_out)[static_cast<size_t>(si)][static_cast<size_t>(t)] : nullptr;
        const int32_t picked = host_draw_screened_candidates(
            std::span<const int32_t>(cand_ids.data() + base_off, static_cast<size_t>(owner_c)),
            std::span<const float>(rescored.data(), static_cast<size_t>(owner_c)),
            o.draw, t, dptr);
        res.tokens[static_cast<size_t>(t)] = picked;
        prev_tok = picked;
      }
    }
    return true;
  }

 private:
  [[nodiscard]] bool dspark_draft_many_v2(
      const DSparkWeightsView& w,
      std::span<const DSparkSlotContext> slot_ctxs,
      const VellumDSparkBatchRequest& req,
      VellumDSparkBatchResult& out,
      std::string& err,
      std::vector<std::vector<DSparkCandidateDist>>* dists_out,
      int32_t exact_split_override) {
    const int32_t K = req.count;
    const int32_t D = w.cfg.hidden;
    const int32_t H = w.cfg.n_q_heads;
    const int32_t KV = w.cfg.n_kv_heads;
    const int32_t hd = w.cfg.head_dim;
    const int32_t inter = w.cfg.inter;
    const int32_t R = w.cfg.markov_rank;
    const int32_t n_layers = w.cfg.n_layers;
    if (n_layers <= 0 || n_layers > kMaxDSparkLayers) {
      err = "dspark_draft_many_v2: invalid n_layers";
      return false;
    }

    int32_t max_draft = 0;
    int32_t max_pos = 0;
    bool any_stochastic = false;
    for (int32_t si = 0; si < K; ++si) {
      const auto& o = req.owners[static_cast<size_t>(si)];
      if (o.max_draft > max_draft) max_draft = o.max_draft;
      if (o.anchor_pos > max_pos) max_pos = o.anchor_pos;
      if (!o.draw.greedy && o.draw.temperature > 0.0f) any_stochastic = true;
    }
    const int32_t block_rows = 1 + max_draft;
    const int32_t full_splits =
        (exact_split_override > 0)
            ? exact_split_override
            : select_dspark_full_splits(K, max_pos, w.split_kv_threshold);

    const auto gkey = make_dspark_graph_key(K, max_draft, any_stochastic, full_splits);
    auto ghit = graph_cache_.lookup(gkey, ptr_gen_);
    out.graph_replayed = ghit.has_value();
    if (!ghit.has_value()) {
      graph_cache_.insert(gkey, reinterpret_cast<void*>(++next_graph_id_), ptr_gen_);
    }

    const int32_t B_tot = K * block_rows;
    std::vector<float> x(static_cast<size_t>(B_tot * D), 0.0f);
    std::vector<float> x_norm(static_cast<size_t>(B_tot * D), 0.0f);
    host_interleave_anchor_masks(w, req, x.data(), block_rows);

    const int32_t q_dim = H * hd;
    const int32_t kv_dim = KV * hd;
    const int32_t qkv_dim = q_dim + 2 * kv_dim;
    const int32_t rope_dim = (w.cfg.rope_dims > 0) ? w.cfg.rope_dims : hd;
    std::vector<float> qkv(static_cast<size_t>(B_tot * qkv_dim), 0.0f);
    std::vector<float> Q(static_cast<size_t>(B_tot * q_dim), 0.0f);
    std::vector<float> drf_K(static_cast<size_t>(B_tot * kv_dim), 0.0f);
    std::vector<float> drf_V(static_cast<size_t>(B_tot * kv_dim), 0.0f);
    std::vector<float> attn_out(static_cast<size_t>(B_tot * q_dim), 0.0f);
    std::vector<float> proj_out(static_cast<size_t>(B_tot * D), 0.0f);
    std::vector<float> gate(static_cast<size_t>(B_tot * inter), 0.0f);
    std::vector<float> up(static_cast<size_t>(B_tot * inter), 0.0f);
    std::vector<float> ffn_mid(static_cast<size_t>(B_tot * inter), 0.0f);

    for (int32_t l = 0; l < n_layers; ++l) {
      const auto& lw = w.layers[static_cast<size_t>(l)];
      for (int32_t b = 0; b < B_tot; ++b) {
        host_rmsnorm_row(x.data() + static_cast<size_t>(b * D), lw.attn_norm,
                         x_norm.data() + static_cast<size_t>(b * D), D, w.rms_eps);
      }
      if (lw.w_qkv) {
        hip_gemm_moe::host_bf16_linear(
            lw.w_qkv, x_norm.data(), nullptr, qkv.data(), B_tot, qkv_dim, D);
        for (int32_t b = 0; b < B_tot; ++b) {
          const float* src = qkv.data() + static_cast<size_t>(b * qkv_dim);
          std::memcpy(Q.data() + static_cast<size_t>(b * q_dim), src,
                      static_cast<size_t>(q_dim) * sizeof(float));
          std::memcpy(drf_K.data() + static_cast<size_t>(b * kv_dim), src + q_dim,
                      static_cast<size_t>(kv_dim) * sizeof(float));
          std::memcpy(drf_V.data() + static_cast<size_t>(b * kv_dim), src + q_dim + kv_dim,
                      static_cast<size_t>(kv_dim) * sizeof(float));
        }
      } else {
        hip_gemm_moe::host_bf16_linear(lw.w_q, x_norm.data(), nullptr, Q.data(), B_tot, q_dim, D);
        hip_gemm_moe::host_bf16_linear(lw.w_k, x_norm.data(), nullptr, drf_K.data(), B_tot, kv_dim, D);
        hip_gemm_moe::host_bf16_linear(lw.w_v, x_norm.data(), nullptr, drf_V.data(), B_tot, kv_dim, D);
      }

      for (int32_t si = 0; si < K; ++si) {
        const int32_t base_pos = req.owners[static_cast<size_t>(si)].anchor_pos;
        for (int32_t r = 0; r < block_rows; ++r) {
          const int32_t b = si * block_rows + r;
          float* qb = Q.data() + static_cast<size_t>(b * q_dim);
          float* kb = drf_K.data() + static_cast<size_t>(b * kv_dim);
          for (int32_t h = 0; h < H; ++h) {
            float* qh = qb + static_cast<size_t>(h * hd);
            host_rmsnorm_row(qh, lw.q_norm, qh, hd, w.rms_eps);
            host_rope_head(qh, hd, rope_dim, base_pos + r, w.cfg.rope_theta);
          }
          for (int32_t h = 0; h < KV; ++h) {
            float* kh = kb + static_cast<size_t>(h * hd);
            host_rmsnorm_row(kh, lw.k_norm, kh, hd, w.rms_eps);
            host_rope_head(kh, hd, rope_dim, base_pos + r, w.cfg.rope_theta);
          }
        }
      }

      const bool is_swa = w.cfg.all_layer_is_swa[static_cast<size_t>(l)];
      const int32_t layer_splits = is_swa ? 1 : full_splits;
      host_dspark_pair_attn_multi(
          w, l, req, slot_ctxs, Q.data(), drf_K.data(), drf_V.data(),
          attn_out.data(), layer_splits, block_rows);

      hip_gemm_moe::host_bf16_linear(
          lw.w_o, attn_out.data(), nullptr, proj_out.data(), B_tot, D, q_dim);
      for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];

      for (int32_t b = 0; b < B_tot; ++b) {
        host_rmsnorm_row(x.data() + static_cast<size_t>(b * D), lw.ffn_norm,
                         x_norm.data() + static_cast<size_t>(b * D), D, w.rms_eps);
      }
      hip_gemm_moe::host_bf16_linear(
          lw.w_gate, x_norm.data(), nullptr, gate.data(), B_tot, inter, D);
      hip_gemm_moe::host_bf16_linear(
          lw.w_up, x_norm.data(), nullptr, up.data(), B_tot, inter, D);
      for (size_t i = 0; i < ffn_mid.size(); ++i) {
        const float g = gate[i];
        const float silu_g = g / (1.0f + std::exp(-g));
        ffn_mid[i] = silu_g * up[i];
      }
      hip_gemm_moe::host_bf16_linear(
          lw.w_down, ffn_mid.data(), nullptr, proj_out.data(), B_tot, D, inter);
      for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];
    }

    // Gather & final-norm draft rows [si*block_rows + 1 .. si*block_rows + max_draft].
    const int32_t m_scr = K * max_draft;
    std::vector<float> cur_hid(static_cast<size_t>(m_scr * D), 0.0f);
    for (int32_t si = 0; si < K; ++si) {
      for (int32_t t = 0; t < max_draft; ++t) {
        const float* src = x.data() + static_cast<size_t>((si * block_rows + 1 + t) * D);
        float* dst = cur_hid.data() + static_cast<size_t>((si * max_draft + t) * D);
        host_rmsnorm_row(src, w.final_norm, dst, D, w.rms_eps);
      }
    }

    // Full unsoftcapped base logits = unembed_bf16[0..V_eff-1] @ cur_hid (no 512 pre-screen).
    int32_t V_eff = w.vocab_size;
    if (w.cfg.vocab_unpadded > 0 && w.cfg.vocab_unpadded < V_eff) V_eff = w.cfg.vocab_unpadded;
    if (w.markov_w2_vocab > 0 && w.markov_w2_vocab < V_eff) V_eff = w.markov_w2_vocab;
    if (V_eff <= 0) {
      err = "dspark_draft_many_v2: empty vocabulary";
      return false;
    }

    std::vector<float> base_logits(static_cast<size_t>(m_scr) * static_cast<size_t>(V_eff), 0.0f);
    hip_gemm_moe::host_bf16_linear(
        w.unembed_bf16, cur_hid.data(), nullptr, base_logits.data(), m_scr, V_eff, D);

    const float softcap = w.cfg.logit_softcap;
    const int32_t top_k = std::min(kDSparkV2TopK, V_eff);
    const int32_t in_dim = 2 * R + 2 * D;

    out.count = K;
    if (dists_out) dists_out->assign(static_cast<size_t>(K), {});
    std::vector<float> state(static_cast<size_t>(R), 0.0f);
    std::vector<float> frnn(static_cast<size_t>(D), 0.0f);
    std::vector<float> in_vec(static_cast<size_t>(in_dim), 0.0f);
    std::vector<float> proj(static_cast<size_t>(3 * R), 0.0f);
    std::vector<float> latent(static_cast<size_t>(R), 0.0f);
    std::vector<float> bias(static_cast<size_t>(V_eff), 0.0f);
    std::vector<std::pair<float, int32_t>> scored(static_cast<size_t>(V_eff));
    std::vector<int32_t> top_ids(static_cast<size_t>(top_k));
    std::vector<float> top_vals(static_cast<size_t>(top_k));

    auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
      if (a.first != b.first) return a.first > b.first;
      return a.second < b.second;
    };

    for (int32_t si = 0; si < K; ++si) {
      const auto& o = req.owners[static_cast<size_t>(si)];
      auto& res = out.owners[static_cast<size_t>(si)];
      res = {};
      res.slot = o.slot;
      res.n_drafted = o.max_draft;
      res.valid = true;

      std::fill(state.begin(), state.end(), 0.0f);
      const auto& sctx = slot_ctxs[static_cast<size_t>(o.slot)];
      std::fill(frnn.begin(), frnn.end(), 0.0f);
      const int32_t fpos = o.anchor_pos - 1;
      if (fpos >= 0 && sctx.frnn_ring_cap > 0 &&
          sctx.frnn_ring_bf16.size() >= static_cast<size_t>(sctx.frnn_ring_cap) * static_cast<size_t>(D)) {
        const uint16_t* fp = sctx.frnn_ring_bf16.data() +
                             static_cast<size_t>(fpos % sctx.frnn_ring_cap) * static_cast<size_t>(D);
        for (int32_t d = 0; d < D; ++d) frnn[static_cast<size_t>(d)] = quant::bf16_to_f32(fp[d]);
      } else if (sctx.frnn_init.size() == static_cast<size_t>(D)) {
        std::memcpy(frnn.data(), sctx.frnn_init.data(), static_cast<size_t>(D) * sizeof(float));
      }

      if (dists_out) (*dists_out)[static_cast<size_t>(si)].resize(static_cast<size_t>(o.max_draft));

      int32_t prev_tok = o.anchor_token;
      for (int32_t t = 0; t < o.max_draft; ++t) {
        std::memcpy(in_vec.data(), state.data(), static_cast<size_t>(R) * sizeof(float));
        const uint16_t* w1_row = w.markov_w1_bf16 + static_cast<size_t>(prev_tok) * static_cast<size_t>(R);
        for (int32_t r = 0; r < R; ++r) {
          in_vec[static_cast<size_t>(R + r)] = quant::bf16_to_f32(w1_row[r]);
        }
        const float* cur_row = cur_hid.data() + static_cast<size_t>((si * max_draft + t) * D);
        std::memcpy(in_vec.data() + static_cast<size_t>(2 * R), cur_row, static_cast<size_t>(D) * sizeof(float));
        std::memcpy(in_vec.data() + static_cast<size_t>(2 * R + D), frnn.data(), static_cast<size_t>(D) * sizeof(float));

        hip_gemm_moe::host_bf16_linear(
            w.joint_proj_bf16, in_vec.data(), w.joint_proj_bias, proj.data(), 1, 3 * R, in_dim);
        for (int32_t r = 0; r < R; ++r) {
          const float g = 1.0f / (1.0f + std::exp(-proj[static_cast<size_t>(r)]));
          const float cand = std::tanh(proj[static_cast<size_t>(R + r)]);
          state[static_cast<size_t>(r)] = g * state[static_cast<size_t>(r)] + (1.0f - g) * cand;
          latent[static_cast<size_t>(r)] = std::tanh(proj[static_cast<size_t>(2 * R + r)]);
        }

        hip_gemm_moe::host_bf16_linear(
            w.markov_w2_bf16, latent.data(), w.markov_w2_bias, bias.data(), 1, V_eff, R);

        const float* b_row = base_logits.data() + static_cast<size_t>((si * max_draft + t) * V_eff);
        for (int32_t v = 0; v < V_eff; ++v) {
          const float raw = b_row[v] + bias[static_cast<size_t>(v)];
          const float val = (softcap > 0.0f) ? (softcap * std::tanh(raw / softcap)) : raw;
          scored[static_cast<size_t>(v)] = {val, v};
        }
        std::partial_sort(scored.begin(), scored.begin() + top_k, scored.end(), cmp);
        for (int32_t k = 0; k < top_k; ++k) {
          top_vals[static_cast<size_t>(k)] = scored[static_cast<size_t>(k)].first;
          top_ids[static_cast<size_t>(k)] = scored[static_cast<size_t>(k)].second;
        }

        DSparkCandidateDist* dptr =
            dists_out ? &(*dists_out)[static_cast<size_t>(si)][static_cast<size_t>(t)] : nullptr;
        const int32_t picked = host_draw_screened_candidates(
            std::span<const int32_t>(top_ids.data(), static_cast<size_t>(top_k)),
            std::span<const float>(top_vals.data(), static_cast<size_t>(top_k)),
            o.draw, t, dptr);
        res.tokens[static_cast<size_t>(t)] = picked;
        prev_tok = picked;
      }
    }
    return true;
  }

  hip_arena::VellumGraphCache<void*> graph_cache_;
  uint64_t ptr_gen_ = 1;
  uintptr_t next_graph_id_ = 1;
};

// ---------------------------------------------------------------------------
// 4. AMD ROCm/HIP RDNA3.5 (gfx1151) Batched DSpark Kernels
// ---------------------------------------------------------------------------

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

namespace hip_kernels {

__device__ __forceinline__ float ds_bf16_to_f32(uint16_t b) noexcept {
  return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ uint16_t ds_f32_to_bf16(float f) noexcept {
  const uint32_t bits = __float_as_uint(f);
  const uint32_t bias = 0x7fffu + ((bits >> 16u) & 1u);
  return static_cast<uint16_t>((bits + bias) >> 16u);
}

__device__ __forceinline__ float ds_f16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
  const uint32_t exp = (h >> 10u) & 0x1fu;
  const uint32_t mant = h & 0x03ffu;
  if (exp == 0u) {
    if (mant == 0u) return __uint_as_float(sign);
    return __uint_as_float(sign) +
           static_cast<float>(mant) * (sign ? -5.9604644775390625e-8f : 5.9604644775390625e-8f);
  }
  if (exp == 31u) return __uint_as_float(sign | 0x7f800000u | (mant << 13u));
  return __uint_as_float(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

__device__ __forceinline__ float ds_warp_sum32(float v) noexcept {
  for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
  return v;
}

// 4A. Batched context scatter: packs [B, kv_dim] FP32 -> per-slot BF16 ring at pos[b].
__global__ void __launch_bounds__(256) k_dspark_scatter_ctx_bf16(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    uint16_t* const* __restrict__ slot_ctx_k,
    uint16_t* const* __restrict__ slot_ctx_v,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    int32_t B,
    int32_t kv_dim) {
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (b >= B || d >= kv_dim) return;
  const int32_t sl = slots[b];
  const int32_t pos = positions[b];
  const size_t src_off = static_cast<size_t>(b) * static_cast<size_t>(kv_dim) + d;
  const size_t dst_off = static_cast<size_t>(pos) * static_cast<size_t>(kv_dim) + d;
  slot_ctx_k[sl][dst_off] = ds_f32_to_bf16(k_src[src_off]);
  slot_ctx_v[sl][dst_off] = ds_f32_to_bf16(v_src[src_off]);
}

// 4A2. Fuse 4 target tap hidden tensors [M, D] with softmax weights (w0..w3) + RMSNorm -> [M, D].
// Grid: (M,), Block: 256
__global__ void __launch_bounds__(256) k_dspark_fuse_taps_rmsnorm_f32(
    const float* __restrict__ tap0,
    const float* __restrict__ tap1,
    const float* __restrict__ tap2,
    const float* __restrict__ tap3,
    float w0, float w1, float w2, float w3,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    int32_t M,
    int32_t D,
    float rms_eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (m >= M) return;
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float* t0 = tap0 + row_off;
  const float* t1 = tap1 + row_off;
  const float* t2 = tap2 + row_off;
  const float* t3 = tap3 + row_off;
  float* dst = out + row_off;

  float ss = 0.0f;
  for (int32_t d = tid; d < D; d += 256) {
    const float v = fmaf(w0, t0[d], fmaf(w1, t1[d], fmaf(w2, t2[d], w3 * t3[d])));
    dst[d] = v;
    ss = fmaf(v, v, ss);
  }
  ss = ds_warp_sum32(ss);
  __shared__ float s_w[8];
  if ((tid & 31) == 0) s_w[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.0f;
  for (int32_t i = 0; i < 8; ++i) tot += s_w[i];
  const float inv = rsqrtf(tot / static_cast<float>(D) + rms_eps);
  for (int32_t d = tid; d < D; d += 256) {
    dst[d] = dst[d] * inv * (norm_w ? norm_w[d] : 1.0f);
  }
}

// 4A3. Fuse 4 target taps + dspark_norm -> scatter BF16 f_rnn[slot][pos % ring_cap, D].
// Grid: (M,), Block: 256
__global__ void __launch_bounds__(256) k_dspark_fuse_taps_scatter_frnn_bf16(
    const float* __restrict__ tap0,
    const float* __restrict__ tap1,
    const float* __restrict__ tap2,
    const float* __restrict__ tap3,
    float w0, float w1, float w2, float w3,
    const float* __restrict__ norm_w,
    uint16_t* const* __restrict__ frnn_ptrs,
    const int32_t* __restrict__ row_slot_pos_pairs,  // packed [slot, pos] pairs (QrkvRowMeta layout)
    int32_t M,
    int32_t D,
    int32_t ring_cap,
    float rms_eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (m >= M) return;
  const int32_t sl = row_slot_pos_pairs[m * 2 + 0];
  const int32_t pos = row_slot_pos_pairs[m * 2 + 1];
  if (sl < 0 || pos < 0 || ring_cap <= 0) return;

  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float* t0 = tap0 + row_off;
  const float* t1 = tap1 + row_off;
  const float* t2 = tap2 + row_off;
  const float* t3 = tap3 + row_off;

  // Compute fused values once into LDS (D <= 4096 -> <= 16 KB LDS).
  __shared__ float s_x[4096];
  float ss = 0.0f;
  for (int32_t d = tid; d < D; d += 256) {
    const float v = fmaf(w0, t0[d], fmaf(w1, t1[d], fmaf(w2, t2[d], w3 * t3[d])));
    s_x[d] = v;
    ss = fmaf(v, v, ss);
  }
  ss = ds_warp_sum32(ss);
  __shared__ float s_w[8];
  if ((tid & 31) == 0) s_w[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.0f;
  for (int32_t i = 0; i < 8; ++i) tot += s_w[i];
  const float inv = rsqrtf(tot / static_cast<float>(D) + rms_eps);
  const int32_t rpos = pos % ring_cap;
  uint16_t* dst = frnn_ptrs[sl] + static_cast<size_t>(rpos) * static_cast<size_t>(D);
  for (int32_t d = tid; d < D; d += 256) {
    dst[d] = ds_f32_to_bf16(s_x[d] * inv * (norm_w ? norm_w[d] : 1.0f));
  }
}

// 4A3b. Inkwell v2: linear mix over n_taps [M, D] (no softmax) + RMSNorm -> [M, D].
// Grid: (M,), Block: 256
__global__ void __launch_bounds__(256) k_dspark_v2_mix_taps_rmsnorm_f32(
    DSparkTapPtrs taps,
    DSparkTapWeights weights,
    int32_t n_taps,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    int32_t M,
    int32_t D,
    float rms_eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (m >= M) return;
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  float* dst = out + row_off;

  float ss = 0.0f;
  for (int32_t d = tid; d < D; d += 256) {
    float v = 0.0f;
    for (int32_t t = 0; t < n_taps; ++t) {
      v = fmaf(weights.w[t], taps.p[t][row_off + d], v);
    }
    dst[d] = v;
    ss = fmaf(v, v, ss);
  }
  ss = ds_warp_sum32(ss);
  __shared__ float s_w[8];
  if ((tid & 31) == 0) s_w[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.0f;
  for (int32_t i = 0; i < 8; ++i) tot += s_w[i];
  const float inv = rsqrtf(tot / static_cast<float>(D) + rms_eps);
  for (int32_t d = tid; d < D; d += 256) {
    dst[d] = dst[d] * inv * (norm_w ? norm_w[d] : 1.0f);
  }
}

// 4A3c. Inkwell v2: linear mix over n_taps + markov_ctx_norm -> scatter BF16 f_rnn[slot][pos % ring_cap, D].
// Grid: (M,), Block: 256
__global__ void __launch_bounds__(256) k_dspark_v2_mix_taps_scatter_frnn_bf16(
    DSparkTapPtrs taps,
    DSparkTapWeights weights,
    int32_t n_taps,
    const float* __restrict__ norm_w,
    uint16_t* const* __restrict__ frnn_ptrs,
    const int32_t* __restrict__ row_slot_pos_pairs,
    int32_t M,
    int32_t D,
    int32_t ring_cap,
    float rms_eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (m >= M) return;
  const int32_t sl = row_slot_pos_pairs[m * 2 + 0];
  const int32_t pos = row_slot_pos_pairs[m * 2 + 1];
  if (sl < 0 || pos < 0 || ring_cap <= 0) return;

  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  __shared__ float s_x[5120];
  float ss = 0.0f;
  for (int32_t d = tid; d < D; d += 256) {
    float v = 0.0f;
    for (int32_t t = 0; t < n_taps; ++t) {
      v = fmaf(weights.w[t], taps.p[t][row_off + d], v);
    }
    s_x[d] = v;
    ss = fmaf(v, v, ss);
  }
  ss = ds_warp_sum32(ss);
  __shared__ float s_w[8];
  if ((tid & 31) == 0) s_w[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.0f;
  for (int32_t i = 0; i < 8; ++i) tot += s_w[i];
  const float inv = rsqrtf(tot / static_cast<float>(D) + rms_eps);
  const int32_t rpos = pos % ring_cap;
  uint16_t* dst = frnn_ptrs[sl] + static_cast<size_t>(rpos) * static_cast<size_t>(D);
  for (int32_t d = tid; d < D; d += 256) {
    dst[d] = ds_f32_to_bf16(s_x[d] * inv * (norm_w ? norm_w[d] : 1.0f));
  }
}

// 4A4. Split fused [K_ctx, V_ctx] ([M, 2*KV*hd]) -> K_ctx RMSNorm + RoPE -> scatter BF16 into per-slot KV ring.
// Grid: (2 * KV, M), Block: 128 (hd <= 128)
__global__ void __launch_bounds__(128) k_dspark_ctx_kv_norm_rope_scatter_bf16(
    const float* __restrict__ kv_src,
    const float* __restrict__ k_ctx_norm,
    uint16_t* const* __restrict__ slot_ctx_k,
    uint16_t* const* __restrict__ slot_ctx_v,
    const int32_t* __restrict__ row_slot_pos_pairs,
    int32_t M,
    int32_t KV,
    int32_t hd,
    int32_t ring_cap,
    int32_t rope_dim,
    float rms_eps,
    float rope_theta) {
  const int32_t h_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (m >= M || tid >= hd || ring_cap <= 0) return;

  const int32_t sl = row_slot_pos_pairs[m * 2 + 0];
  const int32_t pos = row_slot_pos_pairs[m * 2 + 1];
  if (sl < 0 || pos < 0) return;
  const int32_t rpos = (ring_cap > 0) ? (pos % ring_cap) : pos;
  const int32_t kv_dim = KV * hd;
  const float x = kv_src[static_cast<size_t>(m) * static_cast<size_t>(2 * kv_dim) +
                         static_cast<size_t>(h_idx * hd + tid)];

  if (h_idx >= KV) {
    const int32_t vh = h_idx - KV;
    slot_ctx_v[sl][(static_cast<size_t>(rpos) * KV + vh) * hd + tid] = ds_f32_to_bf16(x);
    return;
  }

  __shared__ float s_buf[128];
  __shared__ float s_sum[4];
  float wsum = ds_warp_sum32(x * x);
  if ((tid & 31) == 0) s_sum[tid >> 5] = wsum;
  __syncthreads();
  const float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
  const float inv = rsqrtf(tot / static_cast<float>(hd) + rms_eps);
  s_buf[tid] = x * inv * (k_ctx_norm ? k_ctx_norm[tid] : 1.0f);
  __syncthreads();

  const int32_t rot_dim = (rope_dim > 0 && rope_dim <= hd) ? rope_dim : hd;
  const int32_t half_rot = rot_dim >> 1;
  float out_v = s_buf[tid];
  if (tid < rot_dim) {
    const int32_t pair_i = (tid < half_rot) ? tid : (tid - half_rot);
    const float freq =
        __powf(rope_theta, -2.0f * static_cast<float>(pair_i) / static_cast<float>(rot_dim));
    float s_a = 0.0f;
    float c_a = 1.0f;
    __sincosf(static_cast<float>(pos) * freq, &s_a, &c_a);
    const float a0 = s_buf[pair_i];
    const float a1 = s_buf[pair_i + half_rot];
    out_v = (tid < half_rot) ? (a0 * c_a - a1 * s_a) : (a0 * s_a + a1 * c_a);
  }
  slot_ctx_k[sl][(static_cast<size_t>(rpos) * KV + h_idx) * hd + tid] = ds_f32_to_bf16(out_v);
}

// 4A4b. Paged global KV scatter: [K_ctx, V_ctx] -> K_ctx RMSNorm + RoPE -> global pool via page_tables.
// Grid: (2 * KV, M), Block: 128 (hd <= 128)
__global__ void __launch_bounds__(128) k_dspark_ctx_kv_norm_rope_scatter_paged_bf16(
    const float* __restrict__ kv_src,
    const float* __restrict__ k_ctx_norm,
    uint16_t* __restrict__ pool_k,
    uint16_t* __restrict__ pool_v,
    const int32_t* const* __restrict__ page_tables,
    const int32_t* __restrict__ row_slot_pos_pairs,
    int32_t M,
    int32_t KV,
    int32_t hd,
    int32_t page_size,
    int32_t rope_dim,
    float rms_eps,
    float rope_theta) {
  const int32_t h_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (m >= M || tid >= hd || page_size <= 0) return;

  const int32_t sl = row_slot_pos_pairs[m * 2 + 0];
  const int32_t pos = row_slot_pos_pairs[m * 2 + 1];
  if (sl < 0 || pos < 0) return;
  const int32_t pid = page_tables[sl][pos / page_size];
  if (pid < 0) return;
  const size_t slot_idx =
      static_cast<size_t>(pid) * static_cast<size_t>(page_size) + static_cast<size_t>(pos % page_size);
  const int32_t kv_dim = KV * hd;
  const float x = kv_src[static_cast<size_t>(m) * static_cast<size_t>(2 * kv_dim) +
                         static_cast<size_t>(h_idx * hd + tid)];

  if (h_idx >= KV) {
    const int32_t vh = h_idx - KV;
    pool_v[(slot_idx * KV + vh) * hd + tid] = ds_f32_to_bf16(x);
    return;
  }

  __shared__ float s_buf[128];
  __shared__ float s_sum[4];
  float wsum = ds_warp_sum32(x * x);
  if ((tid & 31) == 0) s_sum[tid >> 5] = wsum;
  __syncthreads();
  const float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
  const float inv = rsqrtf(tot / static_cast<float>(hd) + rms_eps);
  s_buf[tid] = x * inv * (k_ctx_norm ? k_ctx_norm[tid] : 1.0f);
  __syncthreads();

  const int32_t rot_dim = (rope_dim > 0 && rope_dim <= hd) ? rope_dim : hd;
  const int32_t half_rot = rot_dim >> 1;
  float out_v = s_buf[tid];
  if (tid < rot_dim) {
    const int32_t pair_i = (tid < half_rot) ? tid : (tid - half_rot);
    const float freq =
        __powf(rope_theta, -2.0f * static_cast<float>(pair_i) / static_cast<float>(rot_dim));
    float s_a = 0.0f;
    float c_a = 1.0f;
    __sincosf(static_cast<float>(pos) * freq, &s_a, &c_a);
    const float a0 = s_buf[pair_i];
    const float a1 = s_buf[pair_i + half_rot];
    out_v = (tid < half_rot) ? (a0 * c_a - a1 * s_a) : (a0 * s_a + a1 * c_a);
  }
  pool_k[(slot_idx * KV + h_idx) * hd + tid] = ds_f32_to_bf16(out_v);
}

// 4A4c-tq. Paged global zero-upcode FWHT-TurboQuant (kKvBits = 4 or 8) KV scatter.
// Uses unified tq_kv:: helpers from turboquant_kv.hpp (64B+2B TQ4 or 128B+2B TQ8 per head).
// Grid: (KV, M, 1), Block: 128.
template <int32_t kKvBits>
__global__ void __launch_bounds__(128) k_dspark_ctx_kv_norm_rope_scatter_paged_tq(
    const float* __restrict__ kv_src,
    const float* __restrict__ k_ctx_norm,
    uint8_t* __restrict__ pool_k,
    uint8_t* __restrict__ pool_v,
    uint16_t* __restrict__ scale_k,
    uint16_t* __restrict__ scale_v,
    const int32_t* const* __restrict__ page_tables,
    const int32_t* __restrict__ row_slot_pos_pairs,
    int32_t M,
    int32_t KV,
    int32_t hd,
    int32_t page_size,
    int32_t rope_dim,
    float rms_eps,
    float rope_theta) {
  static_assert(kKvBits == 4 || kKvBits == 8, "kKvBits must be 4 or 8");
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (h >= KV || m >= M || hd != 128 || tid >= 128 || page_size <= 0) return;

  const int32_t sl = row_slot_pos_pairs[m * 2];
  const int32_t pos = row_slot_pos_pairs[m * 2 + 1];
  if (sl < 0 || pos < 0) return;
  const int32_t pid = page_tables[sl][pos / page_size];
  if (pid < 0) return;
  const size_t tok_slot =
      static_cast<size_t>(pid) * static_cast<size_t>(page_size) +
      static_cast<size_t>(pos % page_size);

  const int32_t kv_dim = KV * 128;
  const size_t row_base = static_cast<size_t>(m) * static_cast<size_t>(2 * kv_dim);
  const float x = kv_src[row_base + static_cast<size_t>(h * 128 + tid)];

  alignas(16) __shared__ float s_buf[128];
  __shared__ float s_sum[4];
  const float wsum = ds_warp_sum32(x * x);
  if ((tid & 31) == 0) s_sum[tid >> 5] = wsum;
  __syncthreads();
  const float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
  const float inv = rsqrtf(tot * (1.0f / 128.0f) + rms_eps);
  s_buf[tid] = x * inv * (k_ctx_norm ? k_ctx_norm[tid] : 1.0f);
  __syncthreads();

  const int32_t rot_dim = (rope_dim > 0 && rope_dim <= 128) ? rope_dim : 128;
  const int32_t half_rot = rot_dim >> 1;
  float out_v = s_buf[tid];
  if (tid < rot_dim) {
    const int32_t pair_i = (tid < half_rot) ? tid : (tid - half_rot);
    const float freq =
        __powf(rope_theta, -2.0f * static_cast<float>(pair_i) / static_cast<float>(rot_dim));
    float s_a = 0.0f;
    float c_a = 1.0f;
    __sincosf(static_cast<float>(pos) * freq, &s_a, &c_a);
    const float a0 = s_buf[pair_i];
    const float a1 = s_buf[pair_i + half_rot];
    out_v = (tid < half_rot) ? (a0 * c_a - a1 * s_a) : (a0 * s_a + a1 * c_a);
  }
  __syncthreads();
  s_buf[tid] = out_v;
  __syncthreads();

  if (tid < 32) {
    const int32_t lane = tid;
    const size_t head_idx = tok_slot * static_cast<size_t>(KV) + static_cast<size_t>(h);
    const size_t v_base = row_base + static_cast<size_t>((KV + h) * 128);
    float4 kv = *reinterpret_cast<const float4*>(s_buf + lane * 4);
    float4 vv = *reinterpret_cast<const float4*>(kv_src + v_base + static_cast<size_t>(lane * 4));
    tq_kv::dev_fwht128_wave32_contig(kv, lane, /*inverse=*/false);
    tq_kv::dev_fwht128_wave32_contig(vv, lane, /*inverse=*/false);

    if constexpr (kKvBits == 4) {
      // K: 4-bit Lloyd-Max + inner-product-unbiased scale alpha_K = ||u||^2 / <u, z_hat>.
      const float k_uu = ds_warp_sum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
      const float k_rms = sqrtf(k_uu * (1.0f / 128.0f));
      if (k_rms > 1e-12f) {
        const float k_inv = 1.0f / k_rms;
        const uint32_t q0 = tq_kv::dev_tq4_quantize(kv.x * k_inv);
        const uint32_t q1 = tq_kv::dev_tq4_quantize(kv.y * k_inv);
        const uint32_t q2 = tq_kv::dev_tq4_quantize(kv.z * k_inv);
        const uint32_t q3 = tq_kv::dev_tq4_quantize(kv.w * k_inv);
        const float k_uz = ds_warp_sum32(
            kv.x * tq_kv::dev_tq4_centroid(q0) + kv.y * tq_kv::dev_tq4_centroid(q1) +
            kv.z * tq_kv::dev_tq4_centroid(q2) + kv.w * tq_kv::dev_tq4_centroid(q3));
        const float alpha_k = (k_uz > 1e-12f) ? (k_uu / k_uz) : k_rms;
        const uint16_t p4 = static_cast<uint16_t>(q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u));
        *reinterpret_cast<uint16_t*>(pool_k + head_idx * 64u + static_cast<size_t>(lane * 2)) = p4;
        if (lane == 0) {
          const __half sh = __float2half_rn(alpha_k);
          scale_k[head_idx] = *reinterpret_cast<const uint16_t*>(&sh);
        }
      } else {
        *reinterpret_cast<uint16_t*>(pool_k + head_idx * 64u + static_cast<size_t>(lane * 2)) = 0u;
        if (lane == 0) scale_k[head_idx] = 0u;
      }

      // V: 4-bit Lloyd-Max + MSE-optimal scale alpha_V = <u, z_hat> / ||z_hat||^2.
      const float v_uu = ds_warp_sum32(vv.x * vv.x + vv.y * vv.y + vv.z * vv.z + vv.w * vv.w);
      const float v_rms = sqrtf(v_uu * (1.0f / 128.0f));
      if (v_rms > 1e-12f) {
        const float v_inv = 1.0f / v_rms;
        const uint32_t q0 = tq_kv::dev_tq4_quantize(vv.x * v_inv);
        const uint32_t q1 = tq_kv::dev_tq4_quantize(vv.y * v_inv);
        const uint32_t q2 = tq_kv::dev_tq4_quantize(vv.z * v_inv);
        const uint32_t q3 = tq_kv::dev_tq4_quantize(vv.w * v_inv);
        const float c0 = tq_kv::dev_tq4_centroid(q0);
        const float c1 = tq_kv::dev_tq4_centroid(q1);
        const float c2 = tq_kv::dev_tq4_centroid(q2);
        const float c3 = tq_kv::dev_tq4_centroid(q3);
        const float v_uz = ds_warp_sum32(vv.x * c0 + vv.y * c1 + vv.z * c2 + vv.w * c3);
        const float v_zz = ds_warp_sum32(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);
        const float alpha_v = (v_zz > 1e-12f) ? (v_uz / v_zz) : v_rms;
        const uint16_t p4 = static_cast<uint16_t>(q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u));
        *reinterpret_cast<uint16_t*>(pool_v + head_idx * 64u + static_cast<size_t>(lane * 2)) = p4;
        if (lane == 0) {
          const __half sh = __float2half_rn(alpha_v);
          scale_v[head_idx] = *reinterpret_cast<const uint16_t*>(&sh);
        }
      } else {
        *reinterpret_cast<uint16_t*>(pool_v + head_idx * 64u + static_cast<size_t>(lane * 2)) = 0u;
        if (lane == 0) scale_v[head_idx] = 0u;
      }
    } else {
      // TQ8: FWHT-preconditioned symmetric int8 (128 B + 2 B FP16 scale).
      float k_am = fmaxf(fmaxf(fabsf(kv.x), fabsf(kv.y)), fmaxf(fabsf(kv.z), fabsf(kv.w)));
      float v_am = fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w)));
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) {
        k_am = fmaxf(k_am, __shfl_xor(k_am, off, 32));
        v_am = fmaxf(v_am, __shfl_xor(v_am, off, 32));
      }
      auto q8 = [](float x, float inv_s) -> uint32_t {
        int32_t qi = __float2int_rn(x * inv_s);
        if (qi < -127) qi = -127;
        if (qi > 127) qi = 127;
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
      };
      const float k_inv = (k_am > 1e-12f) ? (127.0f / k_am) : 0.0f;
      const float v_inv = (v_am > 1e-12f) ? (127.0f / v_am) : 0.0f;
      *reinterpret_cast<uint32_t*>(pool_k + head_idx * 128u + static_cast<size_t>(lane * 4)) =
          q8(kv.x, k_inv) | (q8(kv.y, k_inv) << 8u) | (q8(kv.z, k_inv) << 16u) | (q8(kv.w, k_inv) << 24u);
      *reinterpret_cast<uint32_t*>(pool_v + head_idx * 128u + static_cast<size_t>(lane * 4)) =
          q8(vv.x, v_inv) | (q8(vv.y, v_inv) << 8u) | (q8(vv.z, v_inv) << 16u) | (q8(vv.w, v_inv) << 24u);
      if (lane == 0) {
        const __half kh_sc = __float2half_rn(k_am * (1.0f / 127.0f));
        const __half vh_sc = __float2half_rn(v_am * (1.0f / 127.0f));
        scale_k[head_idx] = (k_am > 1e-12f) ? *reinterpret_cast<const uint16_t*>(&kh_sc) : 0u;
        scale_v[head_idx] = (v_am > 1e-12f) ? *reinterpret_cast<const uint16_t*>(&vh_sc) : 0u;
      }
    }
  }
}

// 4B. Interleave K anchor token embeddings + 7 mask rows each into [K*8, D].
__global__ void __launch_bounds__(256) k_embed_interleave_masks_multi(
    const uint16_t* __restrict__ embed_bf16,
    const float* __restrict__ mask_embed,
    const int32_t* __restrict__ anchor_tokens,
    float* __restrict__ x_out,
    int32_t K,
    int32_t D) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (row >= K * kDSparkBlockSize || d >= D) return;
  const int32_t si = row / kDSparkBlockSize;
  const int32_t r = row % kDSparkBlockSize;
  float val = 0.0f;
  if (r == 0) {
    const int32_t tok = anchor_tokens[si];
    val = ds_bf16_to_f32(embed_bf16[static_cast<size_t>(tok) * static_cast<size_t>(D) + d]);
  } else {
    val = mask_embed[d];
  }
  x_out[static_cast<size_t>(row) * static_cast<size_t>(D) + d] = val;
}

// 4B2. Real Q8_0 / BF16 / F32 anchor embedding + token_embd_norm + (block_rows - 1) mask rows -> [K*block_rows, D].
// Grid: (K * block_rows,), Block: 256
__global__ void __launch_bounds__(256) k_dspark_embed_interleave_norm_multi(
    const uint8_t* __restrict__ embed_raw,
    uint32_t embd_fmt,  // 8=Q8_0, 30=BF16, 0=F32
    const float* __restrict__ embed_norm_w,
    const float* __restrict__ mask_embed,
    const int32_t* __restrict__ anchor_tokens,
    float* __restrict__ x_out,
    int32_t K,
    int32_t block_rows,
    int32_t D,
    bool per_row_mask,
    float rms_eps) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (row >= K * block_rows) return;
  const int32_t si = row / block_rows;
  const int32_t r = row - si * block_rows;
  float* dst = x_out + static_cast<size_t>(row) * static_cast<size_t>(D);

  if (r > 0) {
    const float* msrc = per_row_mask ? (mask_embed + static_cast<size_t>(r - 1) * static_cast<size_t>(D))
                                     : mask_embed;
    for (int32_t d = tid; d < D; d += 256) dst[d] = msrc[d];
    return;
  }

  const int32_t tok = anchor_tokens[si];
  const size_t n_blocks = static_cast<size_t>(D / 32);
  float ss = 0.0f;
  for (int32_t d = tid; d < D; d += 256) {
    float v = 0.0f;
    if (embd_fmt == 8u) {
      const size_t blk = static_cast<size_t>(d >> 5);
      const int32_t q_i = d & 31;
      const uint8_t* bp = embed_raw + (static_cast<size_t>(tok) * n_blocks + blk) * 34u;
      const uint16_t d16 = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8u);
      v = ds_f16_to_f32(d16) * static_cast<float>(static_cast<int8_t>(bp[2 + q_i]));
    } else if (embd_fmt == 0u) {
      v = reinterpret_cast<const float*>(embed_raw)[static_cast<size_t>(tok) * static_cast<size_t>(D) + d];
    } else {
      v = ds_bf16_to_f32(
          reinterpret_cast<const uint16_t*>(embed_raw)[static_cast<size_t>(tok) * static_cast<size_t>(D) + d]);
    }
    dst[d] = v;
    ss = fmaf(v, v, ss);
  }
  if (!embed_norm_w) return;
  ss = ds_warp_sum32(ss);
  __shared__ float s_w[8];
  if ((tid & 31) == 0) s_w[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.0f;
  for (int32_t i = 0; i < 8; ++i) tot += s_w[i];
  const float inv = rsqrtf(tot / static_cast<float>(D) + rms_eps);
  for (int32_t d = tid; d < D; d += 256) {
    dst[d] = dst[d] * inv * embed_norm_w[d];
  }
}

// 4C. Fused QKV split + Q/K RMSNorm + RoPE (half or full rope_dim) for K * block_rows rows.
// Grid: (H + 2*KV, K * block_rows), Block: 128 (head_dim <= 128).
__global__ void __launch_bounds__(128) k_dspark_split_qkv_norm_rope_multi(
    const float* __restrict__ qkv,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const int32_t* __restrict__ anchor_pos,
    float* __restrict__ Q,
    float* __restrict__ drf_K,
    float* __restrict__ drf_V,
    int32_t block_rows,
    int32_t H,
    int32_t KV,
    int32_t hd,
    int32_t rope_dim,
    float rms_eps,
    float rope_theta) {
  const int32_t head_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid >= hd) return;

  const int32_t si = row / block_rows;
  const int32_t r = row - si * block_rows;
  const int32_t pos = anchor_pos[si] + r;
  const int32_t qkv_dim = (H + 2 * KV) * hd;
  const float x = qkv[static_cast<size_t>(row) * static_cast<size_t>(qkv_dim) +
                      static_cast<size_t>(head_idx * hd + tid)];

  if (head_idx >= H + KV) {
    const int32_t vh = head_idx - (H + KV);
    drf_V[(static_cast<size_t>(row) * KV + vh) * hd + tid] = x;
    return;
  }

  __shared__ float s_buf[128];
  __shared__ float s_sum[4];
  const float sq = x * x;
  float wsum = sq;
  for (int32_t off = 16; off > 0; off >>= 1) wsum += __shfl_xor(wsum, off, 32);
  if ((tid & 31) == 0) s_sum[tid >> 5] = wsum;
  __syncthreads();
  const float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
  const float inv = rsqrtf(tot / static_cast<float>(hd) + rms_eps);
  const float* nw = (head_idx < H) ? q_norm : k_norm;
  s_buf[tid] = x * inv * (nw ? nw[tid] : 1.0f);
  __syncthreads();

  const int32_t rot_dim = (rope_dim > 0 && rope_dim <= hd) ? rope_dim : hd;
  const int32_t half_rot = rot_dim >> 1;
  float out_v = s_buf[tid];
  if (tid < rot_dim) {
    const int32_t pair_i = (tid < half_rot) ? tid : (tid - half_rot);
    const float freq = __powf(rope_theta, -2.0f * static_cast<float>(pair_i) / static_cast<float>(rot_dim));
    float s_a = 0.0f;
    float c_a = 1.0f;
    __sincosf(static_cast<float>(pos) * freq, &s_a, &c_a);
    const float a0 = s_buf[pair_i];
    const float a1 = s_buf[pair_i + half_rot];
    out_v = (tid < half_rot) ? (a0 * c_a - a1 * s_a) : (a0 * s_a + a1 * c_a);
  }

  if (head_idx < H) {
    Q[(static_cast<size_t>(row) * H + head_idx) * hd + tid] = out_v;
  } else {
    const int32_t kh = head_idx - H;
    drf_K[(static_cast<size_t>(row) * KV + kh) * hd + tid] = out_v;
  }
}

// 4D. Owner-Local Split-KV Pair Attention (2 query rows per WG, SWA ring OR paged global BF16 KV).
// Grid: (H * Splits, K * ((block_rows + 1) / 2)), Block: 128 (hd == 128).
template <int Splits>
__global__ void __launch_bounds__(128) k_dspark_pair_attn_multi(
    const float* __restrict__ Q,
    uint16_t* const* __restrict__ ctx_k_ptrs,
    uint16_t* const* __restrict__ ctx_v_ptrs,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const int32_t* const* __restrict__ page_tables,
    const float* __restrict__ drf_K,
    const float* __restrict__ drf_V,
    const int32_t* __restrict__ slot_arr,
    const int32_t* __restrict__ anchor_pos,
    float* __restrict__ part_m,  // [K*block_rows, H, Splits]
    float* __restrict__ part_l,  // [K*block_rows, H, Splits]
    float* __restrict__ part_o,  // [K*block_rows, H, Splits, hd]
    int32_t block_rows,
    int32_t H,
    int32_t KV,
    int32_t swa_win,
    int32_t ring_cap,
    int32_t page_size,
    bool is_inkwell_v2) {
  constexpr int32_t kHd = 128;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.x) / Splits;
  const int32_t sp = static_cast<int32_t>(blockIdx.x) % Splits;
  const int32_t pairs_per_owner = (block_rows + 1) >> 1;
  const int32_t si = static_cast<int32_t>(blockIdx.y) / pairs_per_owner;
  const int32_t pair = static_cast<int32_t>(blockIdx.y) - si * pairs_per_owner;
  const int32_t r0_local = pair * 2;
  const int32_t r1_local = r0_local + 1;
  const bool has_r1 = (r1_local < block_rows);
  const int32_t r0 = si * block_rows + r0_local;
  const int32_t r1 = r0 + 1;
  const int32_t sl = slot_arr[si];
  const int32_t apos = anchor_pos[si];
  const int32_t kvh = h / (H / KV);
  const float scale = rsqrtf(static_cast<float>(kHd));

  const float q0 = Q[(static_cast<size_t>(r0) * H + h) * kHd + tid];
  const float q1 = has_r1 ? Q[(static_cast<size_t>(r1) * H + h) * kHd + tid] : 0.0f;

  const int32_t eff_swa = (is_inkwell_v2 && swa_win > 0) ? (swa_win - 1) : swa_win;
  const int32_t k_start = (eff_swa > 0 && apos > eff_swa) ? (apos - eff_swa) : 0;
  const int32_t span = (apos > k_start) ? (apos - k_start) : 0;
  const int32_t beg = k_start + (span * sp) / Splits;
  const int32_t end = k_start + (span * (sp + 1)) / Splits;

  const bool use_paged = (pool_k != nullptr && page_tables != nullptr && page_size > 0);
  const uint16_t* ck_bf16 = (!use_paged) ? ctx_k_ptrs[sl] : nullptr;
  const uint16_t* cv_bf16 = (!use_paged) ? ctx_v_ptrs[sl] : nullptr;
  const int32_t* pt = use_paged ? page_tables[sl] : nullptr;

  float m0 = -1e30f, l0 = 0.0f, o0 = 0.0f;
  float m1 = -1e30f, l1 = 0.0f, o1 = 0.0f;
  __shared__ float s_red[4][2];

  auto step_kv = [&](float kv_k, float kv_v, bool mask0, bool mask1) {
    float d0 = q0 * kv_k;
    float d1 = q1 * kv_k;
    for (int32_t off = 16; off > 0; off >>= 1) {
      d0 += __shfl_xor(d0, off, 32);
      d1 += __shfl_xor(d1, off, 32);
    }
    if ((tid & 31) == 0) {
      s_red[tid >> 5][0] = d0;
      s_red[tid >> 5][1] = d1;
    }
    __syncthreads();
    const float sc0 = (s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0]) * scale;
    const float sc1 = (s_red[0][1] + s_red[1][1] + s_red[2][1] + s_red[3][1]) * scale;
    __syncthreads();

    if (!mask0) {
      const float nm0 = fmaxf(m0, sc0);
      const float a0 = (l0 > 0.0f) ? __expf(m0 - nm0) : 0.0f;
      const float b0 = __expf(sc0 - nm0);
      l0 = l0 * a0 + b0;
      o0 = o0 * a0 + b0 * kv_v;
      m0 = nm0;
    }
    if (has_r1 && !mask1) {
      const float nm1 = fmaxf(m1, sc1);
      const float a1 = (l1 > 0.0f) ? __expf(m1 - nm1) : 0.0f;
      const float b1 = __expf(sc1 - nm1);
      l1 = l1 * a1 + b1;
      o1 = o1 * a1 + b1 * kv_v;
      m1 = nm1;
    }
  };

  for (int32_t p = beg; p < end; ++p) {
    const bool m0_mask = (is_inkwell_v2 && swa_win > 0 && ((apos + r0_local - p) >= swa_win));
    const bool m1_mask = (!has_r1) || (is_inkwell_v2 && swa_win > 0 && ((apos + r1_local - p) >= swa_win));
    if (use_paged) {
      const int32_t pid = pt[p / page_size];
      const size_t slot_idx =
          static_cast<size_t>(pid) * static_cast<size_t>(page_size) + static_cast<size_t>(p % page_size);
      const size_t off = (slot_idx * KV + kvh) * kHd + tid;
      step_kv(ds_bf16_to_f32(pool_k[off]), ds_bf16_to_f32(pool_v[off]), m0_mask, m1_mask);
    } else {
      const int32_t rp = (ring_cap > 0) ? (p % ring_cap) : p;
      const size_t off = (static_cast<size_t>(rp) * KV + kvh) * kHd + tid;
      step_kv(ds_bf16_to_f32(ck_bf16[off]), ds_bf16_to_f32(cv_bf16[off]), m0_mask, m1_mask);
    }
  }
  if (sp == Splits - 1) {
    for (int32_t dr = 0; dr < block_rows; ++dr) {
      const size_t off = (static_cast<size_t>(si * block_rows + dr) * KV + kvh) * kHd + tid;
      step_kv(drf_K[off], drf_V[off], false, !has_r1);
    }
  }

  const size_t idx0 = (static_cast<size_t>(r0) * H + h) * Splits + sp;
  if (tid == 0) {
    part_m[idx0] = m0;
    part_l[idx0] = l0;
  }
  part_o[idx0 * kHd + tid] = o0;
  if (has_r1) {
    const size_t idx1 = (static_cast<size_t>(r1) * H + h) * Splits + sp;
    if (tid == 0) {
      part_m[idx1] = m1;
      part_l[idx1] = l1;
    }
    part_o[idx1 * kHd + tid] = o1;
  }
}

// 4D-tq. Owner-Local Split-KV Pair Attention over paged Global FWHT-TurboQuant KV (kKvBits = 4 or 8).
// Zero per-token un-rotation: rotates Q once via tq_kv::dev_fwht128_wave32_contig and inverse-rotates O once!
// Grid: (H * Splits, K * ((block_rows + 1) / 2)), Block: 128 (4 Wave32 warps processing 4 KV tokens in parallel).
template <int Splits, int32_t kKvBits>
__global__ void __launch_bounds__(128) k_dspark_pair_attn_multi_tq(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ pool_k,
    const uint8_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const int32_t* const* __restrict__ page_tables,
    const float* __restrict__ drf_K,
    const float* __restrict__ drf_V,
    const int32_t* __restrict__ slot_arr,
    const int32_t* __restrict__ anchor_pos,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t block_rows,
    int32_t H,
    int32_t KV,
    int32_t swa_win,
    int32_t page_size,
    bool is_inkwell_v2) {
  static_assert(kKvBits == 4 || kKvBits == 8, "kKvBits must be 4 or 8");
  constexpr int32_t kHd = 128;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t w = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t h = static_cast<int32_t>(blockIdx.x) / Splits;
  const int32_t sp = static_cast<int32_t>(blockIdx.x) % Splits;
  const int32_t pairs_per_owner = (block_rows + 1) >> 1;
  const int32_t si = static_cast<int32_t>(blockIdx.y) / pairs_per_owner;
  const int32_t pair = static_cast<int32_t>(blockIdx.y) - si * pairs_per_owner;
  const int32_t r0_local = pair * 2;
  const int32_t r1_local = r0_local + 1;
  const bool has_r1 = (r1_local < block_rows);
  const int32_t r0 = si * block_rows + r0_local;
  const int32_t r1 = r0 + 1;
  const int32_t sl = slot_arr[si];
  const int32_t apos = anchor_pos[si];
  const int32_t kvh = h / (H / KV);
  const float scale = rsqrtf(static_cast<float>(kHd));

  const int32_t eff_swa = (is_inkwell_v2 && swa_win > 0) ? (swa_win - 1) : swa_win;
  const int32_t k_start = (eff_swa > 0 && apos > eff_swa) ? (apos - eff_swa) : 0;
  const int32_t span = (apos > k_start) ? (apos - k_start) : 0;
  const int32_t beg = k_start + (span * sp) / Splits;
  const int32_t end = k_start + (span * (sp + 1)) / Splits;

  const size_t q0_base = (static_cast<size_t>(r0) * static_cast<size_t>(H) + static_cast<size_t>(h)) * kHd;
  const size_t q1_base = (static_cast<size_t>(r1) * static_cast<size_t>(H) + static_cast<size_t>(h)) * kHd;
  const float4 q0_u = *reinterpret_cast<const float4*>(Q + q0_base + static_cast<size_t>(lane * 4));
  float4 q0_rot = q0_u;
  tq_kv::dev_fwht128_wave32_contig(q0_rot, lane, /*inverse=*/false);
  float4 q1_u = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 q1_rot = q1_u;
  if (has_r1) {
    q1_u = *reinterpret_cast<const float4*>(Q + q1_base + static_cast<size_t>(lane * 4));
    q1_rot = q1_u;
    tq_kv::dev_fwht128_wave32_contig(q1_rot, lane, /*inverse=*/false);
  }

  const int32_t* pt = page_tables[sl];
  float m0 = -1e30f, l0 = 0.0f;
  float4 o0_rot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float m1 = -1e30f, l1 = 0.0f;
  float4 o1_rot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  for (int32_t p = beg + w; p < end; p += 4) {
    const int32_t pid = pt[p / page_size];
    if (pid < 0) continue;
    const size_t slot_idx =
        static_cast<size_t>(pid) * static_cast<size_t>(page_size) +
        static_cast<size_t>(p % page_size);
    const size_t head_idx = slot_idx * static_cast<size_t>(KV) + static_cast<size_t>(kvh);
    const float sc_k = ds_f16_to_f32(scale_k[head_idx]);
    const float sc_v = ds_f16_to_f32(scale_v[head_idx]);
    float4 kv_f, vv_f;
    if constexpr (kKvBits == 4) {
      const uint16_t pk = *reinterpret_cast<const uint16_t*>(
          pool_k + head_idx * 64u + static_cast<size_t>(lane * 2));
      const uint16_t pv = *reinterpret_cast<const uint16_t*>(
          pool_v + head_idx * 64u + static_cast<size_t>(lane * 2));
      kv_f = tq_kv::dev_tq4_unpack4_f32(pk, sc_k);
      vv_f = tq_kv::dev_tq4_unpack4_f32(pv, sc_v);
    } else {
      const uint32_t pk = *reinterpret_cast<const uint32_t*>(
          pool_k + head_idx * 128u + static_cast<size_t>(lane * 4));
      const uint32_t pv = *reinterpret_cast<const uint32_t*>(
          pool_v + head_idx * 128u + static_cast<size_t>(lane * 4));
      kv_f = tq_kv::dev_tq8_unpack4_f32(pk, sc_k);
      vv_f = tq_kv::dev_tq8_unpack4_f32(pv, sc_v);
    }

    const bool m0_mask = (is_inkwell_v2 && swa_win > 0 && ((apos + r0_local - p) >= swa_win));
    const bool m1_mask = (!has_r1) || (is_inkwell_v2 && swa_win > 0 && ((apos + r1_local - p) >= swa_win));
    if (!m0_mask) {
      const float d0 = fmaf(q0_rot.x, kv_f.x, fmaf(q0_rot.y, kv_f.y, fmaf(q0_rot.z, kv_f.z, q0_rot.w * kv_f.w)));
      const float sc0 = ds_warp_sum32(d0) * scale;
      const float nm0 = fmaxf(m0, sc0);
      const float a0 = (l0 > 0.0f) ? __expf(m0 - nm0) : 0.0f;
      const float b0 = __expf(sc0 - nm0);
      l0 = l0 * a0 + b0;
      o0_rot.x = fmaf(o0_rot.x, a0, b0 * vv_f.x);
      o0_rot.y = fmaf(o0_rot.y, a0, b0 * vv_f.y);
      o0_rot.z = fmaf(o0_rot.z, a0, b0 * vv_f.z);
      o0_rot.w = fmaf(o0_rot.w, a0, b0 * vv_f.w);
      m0 = nm0;
    }
    if (!m1_mask) {
      const float d1 = fmaf(q1_rot.x, kv_f.x, fmaf(q1_rot.y, kv_f.y, fmaf(q1_rot.z, kv_f.z, q1_rot.w * kv_f.w)));
      const float sc1 = ds_warp_sum32(d1) * scale;
      const float nm1 = fmaxf(m1, sc1);
      const float a1 = (l1 > 0.0f) ? __expf(m1 - nm1) : 0.0f;
      const float b1 = __expf(sc1 - nm1);
      l1 = l1 * a1 + b1;
      o1_rot.x = fmaf(o1_rot.x, a1, b1 * vv_f.x);
      o1_rot.y = fmaf(o1_rot.y, a1, b1 * vv_f.y);
      o1_rot.z = fmaf(o1_rot.z, a1, b1 * vv_f.z);
      o1_rot.w = fmaf(o1_rot.w, a1, b1 * vv_f.w);
      m1 = nm1;
    }
  }

  __shared__ float s_m[4][2];
  __shared__ float s_l[4][2];
  alignas(16) __shared__ float4 s_o[4][2][32];
  if (lane == 0) {
    s_m[w][0] = m0;
    s_l[w][0] = l0;
    s_m[w][1] = m1;
    s_l[w][1] = l1;
  }
  s_o[w][0][lane] = o0_rot;
  s_o[w][1][lane] = o1_rot;
  __syncthreads();

  if (w == 0) {
    m0 = -1e30f; l0 = 0.0f;
    m1 = -1e30f; l1 = 0.0f;
    for (int32_t ww = 0; ww < 4; ++ww) {
      if (s_l[ww][0] > 0.0f) m0 = fmaxf(m0, s_m[ww][0]);
      if (has_r1 && s_l[ww][1] > 0.0f) m1 = fmaxf(m1, s_m[ww][1]);
    }
    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int32_t ww = 0; ww < 4; ++ww) {
      if (s_l[ww][0] > 0.0f) {
        const float fac0 = __expf(s_m[ww][0] - m0);
        l0 += s_l[ww][0] * fac0;
        const float4 ov = s_o[ww][0][lane];
        o0.x += ov.x * fac0; o0.y += ov.y * fac0; o0.z += ov.z * fac0; o0.w += ov.w * fac0;
      }
      if (has_r1 && s_l[ww][1] > 0.0f) {
        const float fac1 = __expf(s_m[ww][1] - m1);
        l1 += s_l[ww][1] * fac1;
        const float4 ov = s_o[ww][1][lane];
        o1.x += ov.x * fac1; o1.y += ov.y * fac1; o1.z += ov.z * fac1; o1.w += ov.w * fac1;
      }
    }
    if (l0 > 0.0f) tq_kv::dev_fwht128_wave32_contig(o0, lane, /*inverse=*/true);
    if (has_r1 && l1 > 0.0f) tq_kv::dev_fwht128_wave32_contig(o1, lane, /*inverse=*/true);

    if (sp == Splits - 1) {
      for (int32_t dr = 0; dr < block_rows; ++dr) {
        const size_t base_off = (static_cast<size_t>(si * block_rows + dr) * KV + kvh) * kHd;
        const float4 dk = *reinterpret_cast<const float4*>(drf_K + base_off + static_cast<size_t>(lane * 4));
        const float4 dv = *reinterpret_cast<const float4*>(drf_V + base_off + static_cast<size_t>(lane * 4));
        const float d0 = fmaf(q0_u.x, dk.x, fmaf(q0_u.y, dk.y, fmaf(q0_u.z, dk.z, q0_u.w * dk.w)));
        const float sc0 = ds_warp_sum32(d0) * scale;
        const float nm0 = fmaxf(m0, sc0);
        const float a0 = (l0 > 0.0f) ? __expf(m0 - nm0) : 0.0f;
        const float b0 = __expf(sc0 - nm0);
        l0 = l0 * a0 + b0;
        o0.x = fmaf(o0.x, a0, b0 * dv.x);
        o0.y = fmaf(o0.y, a0, b0 * dv.y);
        o0.z = fmaf(o0.z, a0, b0 * dv.z);
        o0.w = fmaf(o0.w, a0, b0 * dv.w);
        m0 = nm0;
        if (has_r1) {
          const float d1 = fmaf(q1_u.x, dk.x, fmaf(q1_u.y, dk.y, fmaf(q1_u.z, dk.z, q1_u.w * dk.w)));
          const float sc1 = ds_warp_sum32(d1) * scale;
          const float nm1 = fmaxf(m1, sc1);
          const float a1 = (l1 > 0.0f) ? __expf(m1 - nm1) : 0.0f;
          const float b1 = __expf(sc1 - nm1);
          l1 = l1 * a1 + b1;
          o1.x = fmaf(o1.x, a1, b1 * dv.x);
          o1.y = fmaf(o1.y, a1, b1 * dv.y);
          o1.z = fmaf(o1.z, a1, b1 * dv.z);
          o1.w = fmaf(o1.w, a1, b1 * dv.w);
          m1 = nm1;
        }
      }
    }

    const size_t idx0 = (static_cast<size_t>(r0) * H + h) * Splits + sp;
    if (lane == 0) {
      part_m[idx0] = m0;
      part_l[idx0] = l0;
    }
    *reinterpret_cast<float4*>(part_o + idx0 * kHd + static_cast<size_t>(lane * 4)) = o0;
    if (has_r1) {
      const size_t idx1 = (static_cast<size_t>(r1) * H + h) * Splits + sp;
      if (lane == 0) {
        part_m[idx1] = m1;
        part_l[idx1] = l1;
      }
      *reinterpret_cast<float4*>(part_o + idx1 * kHd + static_cast<size_t>(lane * 4)) = o1;
    }
  }
}

template <int Splits>
__global__ void __launch_bounds__(128) k_dspark_pair_attn_reduce(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    float* __restrict__ out,
    int32_t H) {
  constexpr int32_t kHd = 128;
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const size_t base = (static_cast<size_t>(row) * H + h) * Splits;

  float gm = -1e30f;
  for (int32_t sp = 0; sp < Splits; ++sp) {
    if (part_l[base + sp] > 0.0f) gm = fmaxf(gm, part_m[base + sp]);
  }
  float gl = 0.0f;
  float go = 0.0f;
  for (int32_t sp = 0; sp < Splits; ++sp) {
    const float pl = part_l[base + sp];
    if (pl <= 0.0f) continue;
    const float fac = __expf(part_m[base + sp] - gm);
    gl += pl * fac;
    go += part_o[(base + sp) * kHd + tid] * fac;
  }
  out[(static_cast<size_t>(row) * H + h) * kHd + tid] = (gl > 0.0f) ? (go / gl) : 0.0f;
}

// 4E0. Gather draft hidden rows cur[si*block_rows + 1 + t, D] -> scr_cur[si*n_draft + t, D].
__global__ void __launch_bounds__(256) k_dspark_gather_draft_rows(
    const float* __restrict__ cur,
    float* __restrict__ dst,
    int32_t K,
    int32_t block_rows,
    int32_t n_draft,
    int32_t D) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t tot = K * n_draft * D;
  if (idx >= tot) return;
  const int32_t row = idx / D;
  const int32_t d = idx - row * D;
  const int32_t si = row / n_draft;
  const int32_t t = row - si * n_draft;
  dst[idx] = cur[static_cast<size_t>(si * block_rows + 1 + t) * static_cast<size_t>(D) + d];
}

// 4E1. Load f_rnn[slot][(anchor_pos - 1) % ring_cap] + zero Markov state + init prev_tok = anchor.
// Grid: (ceil(max(D, rank)/256), K), Block: 256
__global__ void __launch_bounds__(256) k_dspark_init_markov_state(
    uint16_t* const* __restrict__ frnn_ptrs,
    const int32_t* __restrict__ slot_arr,
    const int32_t* __restrict__ anchor_pos,
    const int32_t* __restrict__ anchor_toks,
    float* __restrict__ dst_frnn,
    float* __restrict__ dst_state,
    int32_t* __restrict__ dst_prev_tok,
    int32_t K,
    int32_t D,
    int32_t rank,
    int32_t ring_cap) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t si = static_cast<int32_t>(blockIdx.y);
  if (si >= K) return;
  if (i == 0) dst_prev_tok[si] = anchor_toks[si];
  if (i < rank) dst_state[static_cast<size_t>(si) * static_cast<size_t>(rank) + i] = 0.0f;
  if (i < D) {
    const int32_t sl = slot_arr[si];
    const int32_t p = anchor_pos[si] - 1;
    if (p >= 0 && ring_cap > 0) {
      const int32_t rp = p % ring_cap;
      dst_frnn[static_cast<size_t>(si) * static_cast<size_t>(D) + i] =
          ds_bf16_to_f32(frnn_ptrs[sl][static_cast<size_t>(rp) * static_cast<size_t>(D) + i]);
    } else {
      dst_frnn[static_cast<size_t>(si) * static_cast<size_t>(D) + i] = 0.0f;
    }
  }
}

// 4E2. Single-pass Q8_0 Top-2-per-WG Base Unembed Screen (256 WGs -> 512 exact candidates/row!).
// Reads 491 MB Q8_0 output_weight ONCE across up to TMax (<= 8) draft rows simultaneously!
// Grid: (256,), Block: 256 (8 Wave32 warps).
template <int TMax>
__global__ void __launch_bounds__(256) k_dspark_unembed_screen_q8_0_multi(
    const uint8_t* __restrict__ unembed_q8,
    const float* __restrict__ cur_rows,   // [n_rows, D]
    float* __restrict__ cand_base,        // [n_rows, gridDim.x * 2]
    int32_t* __restrict__ cand_ids,       // [n_rows, gridDim.x * 2]
    int32_t n_rows,
    int32_t D,
    int32_t V) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  union ScreenLds {
    uint16_t cur_bf16[TMax * 2304];
    struct {
      float v[TMax * 16];
      int32_t id[TMax * 16];
    } red;
  };
  alignas(16) __shared__ ScreenLds smem;

  const int32_t tot_act = n_rows * D;
  for (int32_t idx = tid; idx < tot_act; idx += 256) {
    smem.cur_bf16[idx] = ds_f32_to_bf16(cur_rows[idx]);
  }
  __syncthreads();

  float b1_v[TMax], b2_v[TMax];
  int32_t b1_i[TMax], b2_i[TMax];
#pragma unroll
  for (int32_t t = 0; t < TMax; ++t) {
    b1_v[t] = -1e30f;
    b2_v[t] = -1e30f;
    b1_i[t] = V;
    b2_i[t] = V;
  }

  const int32_t n_blocks = D >> 5;
  const size_t row_bytes = static_cast<size_t>(n_blocks) * 34u;
  const int32_t v_stride = static_cast<int32_t>(gridDim.x) * 8;
  // 4 blocks in parallel per Wave32 (8 lanes/block x 4 elems/lane = 32 elems/block, 2x wider coalesced loads!).
  const int32_t blk_sub = lane >> 3;   // 0..3 -> 4 Q8_0 blocks in parallel
  const int32_t q4 = lane & 7;         // 0..7 -> 4 int8 weights per thread

  for (int32_t v = static_cast<int32_t>(blockIdx.x) * 8 + wave; v < V; v += v_stride) {
    const uint8_t* w_row = unembed_q8 + static_cast<size_t>(v) * row_bytes;
    float acc[TMax];
#pragma unroll
    for (int32_t t = 0; t < TMax; ++t) acc[t] = 0.0f;

    for (int32_t b0 = 0; b0 < n_blocks; b0 += 4) {
      const int32_t b = b0 + blk_sub;
      if (b < n_blocks) {
        const uint8_t* bp = w_row + static_cast<size_t>(b) * 34u;
        const uint16_t d16 = *reinterpret_cast<const uint16_t*>(bp);
        const float scale = ds_f16_to_f32(d16);
        const uint16_t q01 = *reinterpret_cast<const uint16_t*>(bp + 2 + q4 * 4);
        const uint16_t q23 = *reinterpret_cast<const uint16_t*>(bp + 4 + q4 * 4);
        const float w0 = scale * static_cast<float>(static_cast<int8_t>(q01 & 0xffu));
        const float w1 = scale * static_cast<float>(static_cast<int8_t>(q01 >> 8u));
        const float w2 = scale * static_cast<float>(static_cast<int8_t>(q23 & 0xffu));
        const float w3 = scale * static_cast<float>(static_cast<int8_t>(q23 >> 8u));
        const int32_t col = (b << 5) + q4 * 4;
#pragma unroll
        for (int32_t t = 0; t < TMax; ++t) {
          if (t < n_rows) {
            const uint2 x4 = *reinterpret_cast<const uint2*>(smem.cur_bf16 + t * D + col);
            float a = acc[t];
            a = fmaf(w0, ds_bf16_to_f32(static_cast<uint16_t>(x4.x & 0xffffu)), a);
            a = fmaf(w1, ds_bf16_to_f32(static_cast<uint16_t>(x4.x >> 16u)), a);
            a = fmaf(w2, ds_bf16_to_f32(static_cast<uint16_t>(x4.y & 0xffffu)), a);
            a = fmaf(w3, ds_bf16_to_f32(static_cast<uint16_t>(x4.y >> 16u)), a);
            acc[t] = a;
          }
        }
      }
    }
#pragma unroll
    for (int32_t t = 0; t < TMax; ++t) {
      if (t < n_rows) {
        const float z = ds_warp_sum32(acc[t]);
        if (lane == 0) {
          if (z > b1_v[t] || (z == b1_v[t] && v < b1_i[t])) {
            b2_v[t] = b1_v[t];
            b2_i[t] = b1_i[t];
            b1_v[t] = z;
            b1_i[t] = v;
          } else if (z > b2_v[t] || (z == b2_v[t] && v < b2_i[t])) {
            b2_v[t] = z;
            b2_i[t] = v;
          }
        }
      }
    }
  }

  __syncthreads();
  if (lane == 0) {
    for (int32_t t = 0; t < n_rows; ++t) {
      smem.red.v[t * 16 + wave * 2 + 0] = b1_v[t];
      smem.red.id[t * 16 + wave * 2 + 0] = b1_i[t];
      smem.red.v[t * 16 + wave * 2 + 1] = b2_v[t];
      smem.red.id[t * 16 + wave * 2 + 1] = b2_i[t];
    }
  }
  __syncthreads();
  if (tid < n_rows) {
    const int32_t t = tid;
    float best1 = -1e30f, best2 = -1e30f;
    int32_t id1 = V, id2 = V;
    for (int32_t k = 0; k < 16; ++k) {
      const float val = smem.red.v[t * 16 + k];
      const int32_t id = smem.red.id[t * 16 + k];
      if (val > best1 || (val == best1 && id < id1)) {
        best2 = best1;
        id2 = id1;
        best1 = val;
        id1 = id;
      } else if (val > best2 || (val == best2 && id < id2)) {
        best2 = val;
        id2 = id;
      }
    }
    const int32_t out_stride = static_cast<int32_t>(gridDim.x) * 2;
    cand_base[static_cast<size_t>(t) * out_stride + static_cast<size_t>(blockIdx.x) * 2u + 0u] = best1;
    cand_ids[static_cast<size_t>(t) * out_stride + static_cast<size_t>(blockIdx.x) * 2u + 0u] = id1;
    cand_base[static_cast<size_t>(t) * out_stride + static_cast<size_t>(blockIdx.x) * 2u + 1u] = best2;
    cand_ids[static_cast<size_t>(t) * out_stride + static_cast<size_t>(blockIdx.x) * 2u + 1u] = id2;
  }
}

// 4E2b. Single-pass FP16 Tensor-Core / Wave32-WMMA Q8_0 Top-2-per-WG Base Unembed Screen.
// Reads 491 MB Q8_0 output_weight ONCE across up to kBm (16 or 32) draft rows simultaneously!
// Grid: (256,), Block: 128 (4 warps). Requires (D & 63) == 0.
template <int32_t kBm>
__global__ void __launch_bounds__(128) k_dspark_unembed_screen_q8_0_wmma(
    const uint8_t* __restrict__ unembed_q8,
    const float* __restrict__ cur_rows,   // [n_rows, D]
    float* __restrict__ cand_base,        // [n_rows, gridDim.x * 2]
    int32_t* __restrict__ cand_ids,       // [n_rows, gridDim.x * 2]
    int32_t n_rows,
    int32_t D,
    int32_t V) {
  static_assert(kBm == 16 || kBm == 32, "kBm must be 16 or 32");
  using fp16_t = kps::keel::gpu_compat::fp16_t;
  using half16 = kps::keel::gpu_compat::fp16_vec16_t;
  using float8 = kps::keel::gpu_compat::f32_vec8_t;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t col = lane & 15;
  const int32_t half_wave = lane >> 4;
  const int32_t n_blocks = D >> 5;
  const size_t row_bytes = static_cast<size_t>(n_blocks) * quant::kQ8_0BlockBytes;

  __shared__ alignas(16) fp16_t sH[kBm][64 + 8];
  __shared__ alignas(16) fp16_t sW[32][64 + 8];
  __shared__ alignas(16) float sScores[kBm][32];
  __shared__ float sRed[kBm == 16 ? 2 : 1][16][16];
  __shared__ float sTopV1[128];
  __shared__ float sTopV2[128];
  __shared__ int32_t sTopI1[128];
  __shared__ int32_t sTopI2[128];

  // Top-2 reduction geometry: 128 threads split across kBm rows.
  constexpr int32_t kThPerRow = 128 / kBm;  // 8 for kBm=16, 4 for kBm=32
  constexpr int32_t kColsPerTh = 32 / kThPerRow;  // 4 for kBm=16, 8 for kBm=32
  const int32_t my_row = tid / kThPerRow;
  const int32_t my_sub = tid - my_row * kThPerRow;

  sTopV1[tid] = -1e30f;
  sTopV2[tid] = -1e30f;
  sTopI1[tid] = V;
  sTopI2[tid] = V;

  const int32_t wr_idx = tid >> 2;          // 0..31
  const int32_t wb = (tid >> 1) & 1;        // 0 or 1
  const int32_t wh = (tid & 1) << 4;        // 0 or 16
  const int32_t v_stride = static_cast<int32_t>(gridDim.x) * 32;

  auto pack_f16x4 = [](float a, float b, float c, float d) __attribute__((always_inline)) -> uint2 {
    const fp16_t h0 = static_cast<fp16_t>(a);
    const fp16_t h1 = static_cast<fp16_t>(b);
    const fp16_t h2 = static_cast<fp16_t>(c);
    const fp16_t h3 = static_cast<fp16_t>(d);
    uint16_t b0, b1, b2, b3;
    __builtin_memcpy(&b0, &h0, 2);
    __builtin_memcpy(&b1, &h1, 2);
    __builtin_memcpy(&b2, &h2, 2);
    __builtin_memcpy(&b3, &h3, 2);
    return make_uint2(static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u),
                      static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16u));
  };

  for (int32_t v0 = static_cast<int32_t>(blockIdx.x) * 32; v0 < V; v0 += v_stride) {
    float8 acc{};
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) acc[i] = 0.0f;

    const uint8_t* w_row =
        (v0 + wr_idx < V) ? (unembed_q8 + static_cast<size_t>(v0 + wr_idx) * row_bytes) : nullptr;

    for (int32_t b0 = 0; b0 < n_blocks; b0 += 2) {
      const int32_t k_off = b0 << 5;
      if constexpr (kBm == 32) {
        const int32_t hr = tid >> 2;
        const int32_t hc = (tid & 3) << 4;
        if (hr < n_rows) {
          const float* hp = cur_rows + static_cast<size_t>(hr) * static_cast<size_t>(D) +
                            static_cast<size_t>(k_off + hc);
          const float4 h0 = *reinterpret_cast<const float4*>(hp);
          const float4 h1 = *reinterpret_cast<const float4*>(hp + 4);
          const float4 h2 = *reinterpret_cast<const float4*>(hp + 8);
          const float4 h3 = *reinterpret_cast<const float4*>(hp + 12);
          const uint2 p0 = pack_f16x4(h0.x, h0.y, h0.z, h0.w);
          const uint2 p1 = pack_f16x4(h1.x, h1.y, h1.z, h1.w);
          const uint2 p2 = pack_f16x4(h2.x, h2.y, h2.z, h2.w);
          const uint2 p3 = pack_f16x4(h3.x, h3.y, h3.z, h3.w);
          *reinterpret_cast<uint4*>(&sH[hr][hc]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
          *reinterpret_cast<uint4*>(&sH[hr][hc + 8]) = make_uint4(p2.x, p2.y, p3.x, p3.y);
        } else {
          *reinterpret_cast<uint4*>(&sH[hr][hc]) = make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(&sH[hr][hc + 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
      } else {
        const int32_t hr = tid >> 3;
        const int32_t hc = (tid & 7) << 3;
        if (hr < n_rows) {
          const float* hp = cur_rows + static_cast<size_t>(hr) * static_cast<size_t>(D) +
                            static_cast<size_t>(k_off + hc);
          const float4 h0 = *reinterpret_cast<const float4*>(hp);
          const float4 h1 = *reinterpret_cast<const float4*>(hp + 4);
          const uint2 p0 = pack_f16x4(h0.x, h0.y, h0.z, h0.w);
          const uint2 p1 = pack_f16x4(h1.x, h1.y, h1.z, h1.w);
          *reinterpret_cast<uint4*>(&sH[hr][hc]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
        } else {
          *reinterpret_cast<uint4*>(&sH[hr][hc]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }

      {
        fp16_t* wdst = &sW[wr_idx][(wb << 5) + wh];
        if (w_row) {
          const uint8_t* blk = w_row + static_cast<size_t>(b0 + wb) * quant::kQ8_0BlockBytes;
          const uint16_t d_bits = kps::keel::gpu_compat::dev_ld_q8_0_u16(blk);
          const float scale = ds_f16_to_f32(d_bits);
          uint32_t w0, w1, w2, w3;
          const uint8_t* qp = blk + 2 + wh;
          if ((reinterpret_cast<uintptr_t>(qp) & 3u) == 0u) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(qp);
            w0 = p32[0]; w1 = p32[1]; w2 = p32[2]; w3 = p32[3];
          } else {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(qp - 2);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(qp + 2);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(qp + 6);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(qp + 10);
            const uint32_t h4 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(qp + 14));
            w0 = (a0 >> 16u) | (a1 << 16u);
            w1 = (a1 >> 16u) | (a2 << 16u);
            w2 = (a2 >> 16u) | (a3 << 16u);
            w3 = (a3 >> 16u) | (h4 << 16u);
          }
          auto pack_w4 = [&](uint32_t w) __attribute__((always_inline)) -> uint2 {
            return pack_f16x4(
                scale * static_cast<float>(static_cast<int8_t>(w & 0xffu)),
                scale * static_cast<float>(static_cast<int8_t>((w >> 8u) & 0xffu)),
                scale * static_cast<float>(static_cast<int8_t>((w >> 16u) & 0xffu)),
                scale * static_cast<float>(static_cast<int8_t>(w >> 24u)));
          };
          const uint2 p0 = pack_w4(w0);
          const uint2 p1 = pack_w4(w1);
          const uint2 p2 = pack_w4(w2);
          const uint2 p3 = pack_w4(w3);
          *reinterpret_cast<uint4*>(wdst) = make_uint4(p0.x, p0.y, p1.x, p1.y);
          *reinterpret_cast<uint4*>(wdst + 8) = make_uint4(p2.x, p2.y, p3.x, p3.y);
        } else {
          *reinterpret_cast<uint4*>(wdst) = make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(wdst + 8) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      auto wmma_step = [&](int32_t wm, int32_t wn, int32_t ks) __attribute__((always_inline)) {
#if defined(__CUDACC__)
        const auto fa = kps::keel::gpu_compat::ld_ampere_a_strided(&sH[0][0], 72, wm, ks, lane);
        const auto fb = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], 72, wn, ks, lane);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<false>(fa, fb, acc);
#else
        half16 a_frag, b_frag;
        const uint4 alo = *reinterpret_cast<const uint4*>(&sH[wm + col][ks]);
        const uint4 ahi = *reinterpret_cast<const uint4*>(&sH[wm + col][ks + 8]);
        const uint4 blo = *reinterpret_cast<const uint4*>(&sW[wn + col][ks]);
        const uint4 bhi = *reinterpret_cast<const uint4*>(&sW[wn + col][ks + 8]);
        __builtin_memcpy(&a_frag, &alo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&a_frag) + 16, &ahi, 16);
        __builtin_memcpy(&b_frag, &blo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &bhi, 16);
#if ANNUL_HAS_WMMA_W32
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
#else
        (void)a_frag;
        (void)b_frag;
#endif
#endif
      };

      if constexpr (kBm == 32) {
        const int32_t wm = (wave >> 1) * 16;
        const int32_t wn = (wave & 1) * 16;
#pragma unroll
        for (int32_t ks = 0; ks < 64; ks += 16) {
          wmma_step(wm, wn, ks);
          __builtin_amdgcn_sched_barrier(0);
        }
      } else {
        const int32_t wn = (wave & 1) * 16;
        const int32_t wk = (wave >> 1) * 32;
        wmma_step(0, wn, wk);
        wmma_step(0, wn, wk + 16);
      }
      __syncthreads();
    }

    // Write tile scores [kBm][32] to sScores.
    if constexpr (kBm == 32) {
      const int32_t wm = (wave >> 1) * 16;
      const int32_t wn = (wave & 1) * 16;
#if defined(__CUDACC__)
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t r = wm + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t c = wn + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        sScores[r][c] = acc.v[i];
      }
#else
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        sScores[wm + i * 2 + half_wave][wn + col] = acc[i];
      }
#endif
    } else {
      const int32_t wn_idx = wave & 1;
      const int32_t wn = wn_idx * 16;
      const int32_t wk = (wave >> 1) * 32;
#if defined(__CUDACC__)
      if (wk != 0) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          sRed[wn_idx][kps::keel::gpu_compat::ampere_d_row_off(lane, i)]
              [kps::keel::gpu_compat::ampere_d_col_off(lane, i)] = acc.v[i];
        }
      }
      __syncthreads();
      if (wk == 0) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t r = kps::keel::gpu_compat::ampere_d_row_off(lane, i);
          const int32_t c = kps::keel::gpu_compat::ampere_d_col_off(lane, i);
          sScores[r][wn + c] = acc.v[i] + sRed[wn_idx][r][c];
        }
      }
#else
      if (wk != 0) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          sRed[wn_idx][i * 2 + half_wave][col] = acc[i];
        }
      }
      __syncthreads();
      if (wk == 0) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t r = i * 2 + half_wave;
          sScores[r][wn + col] = acc[i] + sRed[wn_idx][r][col];
        }
      }
#endif
    }
    __syncthreads();

    // Update per-thread running top-2 over its kColsPerTh columns of my_row.
    if (my_row < n_rows) {
      float b1_v = sTopV1[tid];
      float b2_v = sTopV2[tid];
      int32_t b1_i = sTopI1[tid];
      int32_t b2_i = sTopI2[tid];
      const int32_t c0 = my_sub * kColsPerTh;
#pragma unroll
      for (int32_t j = 0; j < kColsPerTh; ++j) {
        const int32_t vid = v0 + c0 + j;
        if (vid < V) {
          const float z = sScores[my_row][c0 + j];
          if (z > b1_v || (z == b1_v && vid < b1_i)) {
            b2_v = b1_v;
            b2_i = b1_i;
            b1_v = z;
            b1_i = vid;
          } else if (z > b2_v || (z == b2_v && vid < b2_i)) {
            b2_v = z;
            b2_i = vid;
          }
        }
      }
      sTopV1[tid] = b1_v;
      sTopV2[tid] = b2_v;
      sTopI1[tid] = b1_i;
      sTopI2[tid] = b2_i;
    }
    __syncthreads();
  }

  // Final intra-row warp-shuffle top-2 reduction across kThPerRow contiguous lanes.
  float b1_v = sTopV1[tid];
  float b2_v = sTopV2[tid];
  int32_t b1_i = sTopI1[tid];
  int32_t b2_i = sTopI2[tid];
#pragma unroll
  for (int32_t off = kThPerRow >> 1; off > 0; off >>= 1) {
    const float o1_v = __shfl_xor(b1_v, off, 32);
    const int32_t o1_i = __shfl_xor(b1_i, off, 32);
    const float o2_v = __shfl_xor(b2_v, off, 32);
    const int32_t o2_i = __shfl_xor(b2_i, off, 32);
    if (o1_i != b1_i && o1_i != b2_i) {
      const bool beat1 = (o1_v > b1_v) || (o1_v == b1_v && o1_i < b1_i);
      const bool beat2 = !beat1 && ((o1_v > b2_v) || (o1_v == b2_v && o1_i < b2_i));
      b2_v = beat1 ? b1_v : (beat2 ? o1_v : b2_v);
      b2_i = beat1 ? b1_i : (beat2 ? o1_i : b2_i);
      b1_v = beat1 ? o1_v : b1_v;
      b1_i = beat1 ? o1_i : b1_i;
    }
    if (o2_i != b1_i && o2_i != b2_i) {
      const bool beat1 = (o2_v > b1_v) || (o2_v == b1_v && o2_i < b1_i);
      const bool beat2 = !beat1 && ((o2_v > b2_v) || (o2_v == b2_v && o2_i < b2_i));
      b2_v = beat1 ? b1_v : (beat2 ? o2_v : b2_v);
      b2_i = beat1 ? b1_i : (beat2 ? o2_i : b2_i);
      b1_v = beat1 ? o2_v : b1_v;
      b1_i = beat1 ? o2_i : b1_i;
    }
  }

  if (my_row < n_rows && my_sub == 0) {
    const int32_t out_stride = static_cast<int32_t>(gridDim.x) * 2;
    cand_base[static_cast<size_t>(my_row) * out_stride + static_cast<size_t>(blockIdx.x) * 2u + 0u] = b1_v;
    cand_ids[static_cast<size_t>(my_row) * out_stride + static_cast<size_t>(blockIdx.x) * 2u + 0u] = b1_i;
    cand_base[static_cast<size_t>(my_row) * out_stride + static_cast<size_t>(blockIdx.x) * 2u + 1u] = b2_v;
    cand_ids[static_cast<size_t>(my_row) * out_stride + static_cast<size_t>(blockIdx.x) * 2u + 1u] = b2_i;
  }
}

// 4E3. Batched Rank-R Markov GRU step (reads joint_proj.weight [3*R, 2*R+2*D] BF16 ONCE across K owners!).
// Grid: (ceil(rank / 8),), Block: 256 (8 Wave32 warps).
__global__ void __launch_bounds__(256) k_dspark_markov_gru_step_bf16(
    const int32_t* __restrict__ prev_toks,    // [K]
    const float* __restrict__ state_in,       // [K, rank]
    float* __restrict__ state_out,            // [K, rank]
    float* __restrict__ latent_out,           // [K, rank]
    const float* __restrict__ cur_batch,      // [K * 8, D] (final-normed draft hidden)
    const float* __restrict__ frnn_batch,     // [K, D]
    const uint16_t* __restrict__ markov_w1_bf16,  // [V, rank] BF16
    const uint16_t* __restrict__ rnn_proj_w,      // [3 * rank, 2 * rank + 2 * D] BF16
    const float* __restrict__ rnn_proj_b,         // [3 * rank] F32
    int32_t K,
    int32_t step,           // 1..max_draft
    int32_t cur_row_stride, // block_rows (if cur_batch is block) or n_draft (if cur_batch is gathered draft rows)
    int32_t cur_row_off,    // step (if block) or step - 1 (if gathered)
    int32_t D,
    int32_t rank) {
  (void)step;
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t r = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  if (r >= rank) return;

  const int32_t in_dim = 2 * rank + 2 * D;
  const uint16_t* w0 = rnn_proj_w + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
  const uint16_t* w1 = rnn_proj_w + static_cast<size_t>(rank + r) * static_cast<size_t>(in_dim);
  const uint16_t* w2 = rnn_proj_w + static_cast<size_t>(2 * rank + r) * static_cast<size_t>(in_dim);

  const uint16_t* mw_rows[8];
  for (int32_t si = 0; si < K; ++si) {
    const int32_t ptok = prev_toks[si];
    mw_rows[si] = markov_w1_bf16 + static_cast<size_t>(ptok) * static_cast<size_t>(rank);
  }

  float d0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float d1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float d2[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  auto dot4_f32 = [](uint2 w4, float4 xv, float acc) -> float {
    acc = fmaf(ds_bf16_to_f32(static_cast<uint16_t>(w4.x & 0xffffu)), xv.x, acc);
    acc = fmaf(ds_bf16_to_f32(static_cast<uint16_t>(w4.x >> 16u)),    xv.y, acc);
    acc = fmaf(ds_bf16_to_f32(static_cast<uint16_t>(w4.y & 0xffffu)), xv.z, acc);
    acc = fmaf(ds_bf16_to_f32(static_cast<uint16_t>(w4.y >> 16u)),    xv.w, acc);
    return acc;
  };
  auto dot4_bf16 = [](uint2 w4, uint2 x4, float acc) -> float {
    acc = fmaf(ds_bf16_to_f32(static_cast<uint16_t>(w4.x & 0xffffu)),
               ds_bf16_to_f32(static_cast<uint16_t>(x4.x & 0xffffu)), acc);
    acc = fmaf(ds_bf16_to_f32(static_cast<uint16_t>(w4.x >> 16u)),
               ds_bf16_to_f32(static_cast<uint16_t>(x4.x >> 16u)), acc);
    acc = fmaf(ds_bf16_to_f32(static_cast<uint16_t>(w4.y & 0xffffu)),
               ds_bf16_to_f32(static_cast<uint16_t>(x4.y & 0xffffu)), acc);
    acc = fmaf(ds_bf16_to_f32(static_cast<uint16_t>(w4.y >> 16u)),
               ds_bf16_to_f32(static_cast<uint16_t>(x4.y >> 16u)), acc);
    return acc;
  };

  for (int32_t i = lane * 4; i < rank; i += 128) {
    const uint2 a0 = *reinterpret_cast<const uint2*>(w0 + i);
    const uint2 b0 = *reinterpret_cast<const uint2*>(w0 + rank + i);
    const uint2 a1 = *reinterpret_cast<const uint2*>(w1 + i);
    const uint2 b1 = *reinterpret_cast<const uint2*>(w1 + rank + i);
    const uint2 a2 = *reinterpret_cast<const uint2*>(w2 + i);
    const uint2 b2 = *reinterpret_cast<const uint2*>(w2 + rank + i);
    for (int32_t si = 0; si < K; ++si) {
      const float4 sv = *reinterpret_cast<const float4*>(state_in + static_cast<size_t>(si) * rank + i);
      const uint2 mv = *reinterpret_cast<const uint2*>(mw_rows[si] + i);
      d0[si] = dot4_f32(a0, sv, dot4_bf16(b0, mv, d0[si]));
      d1[si] = dot4_f32(a1, sv, dot4_bf16(b1, mv, d1[si]));
      d2[si] = dot4_f32(a2, sv, dot4_bf16(b2, mv, d2[si]));
    }
  }
  const int32_t off_h = 2 * rank;
  const int32_t off_c = 2 * rank + D;
  for (int32_t i = lane * 4; i < D; i += 128) {
    const uint2 a0 = *reinterpret_cast<const uint2*>(w0 + off_h + i);
    const uint2 b0 = *reinterpret_cast<const uint2*>(w0 + off_c + i);
    const uint2 a1 = *reinterpret_cast<const uint2*>(w1 + off_h + i);
    const uint2 b1 = *reinterpret_cast<const uint2*>(w1 + off_c + i);
    const uint2 a2 = *reinterpret_cast<const uint2*>(w2 + off_h + i);
    const uint2 b2 = *reinterpret_cast<const uint2*>(w2 + off_c + i);
    for (int32_t si = 0; si < K; ++si) {
      const float4 hv =
          *reinterpret_cast<const float4*>(cur_batch + static_cast<size_t>(si * cur_row_stride + cur_row_off) * D + i);
      const float4 cv =
          *reinterpret_cast<const float4*>(frnn_batch + static_cast<size_t>(si) * D + i);
      d0[si] = dot4_f32(a0, hv, dot4_f32(b0, cv, d0[si]));
      d1[si] = dot4_f32(a1, hv, dot4_f32(b1, cv, d1[si]));
      d2[si] = dot4_f32(a2, hv, dot4_f32(b2, cv, d2[si]));
    }
  }

  const float rb0 = rnn_proj_b ? rnn_proj_b[r] : 0.0f;
  const float rb1 = rnn_proj_b ? rnn_proj_b[rank + r] : 0.0f;
  const float rb2 = rnn_proj_b ? rnn_proj_b[2 * rank + r] : 0.0f;
  for (int32_t si = 0; si < K; ++si) {
    const float s0 = ds_warp_sum32(d0[si]) + rb0;
    const float s1 = ds_warp_sum32(d1[si]) + rb1;
    const float s2 = ds_warp_sum32(d2[si]) + rb2;
    if (lane == 0) {
      const float gate = 1.0f / (1.0f + __expf(-s0));
      const float cand = tanhf(s1);
      const size_t idx = static_cast<size_t>(si) * static_cast<size_t>(rank) + r;
      state_out[idx] = fmaf(gate, state_in[idx] - cand, cand);
      latent_out[idx] = tanhf(s2);
    }
  }
}

// 4E4. Batched Markov hidden_out projection: corr[K, D] = hidden_out_w @ latent[K, R] + bias.
// Grid: (ceil(D / 8),), Block: 256 (8 Wave32 warps).
__global__ void __launch_bounds__(256) k_dspark_markov_hidden_out_bf16(
    const float* __restrict__ latent_batch,  // [K, rank]
    const uint16_t* __restrict__ hidden_out_w,  // [D, rank] BF16
    const float* __restrict__ hidden_out_b,     // [D] F32
    float* __restrict__ corr_batch,             // [K, D]
    int32_t K,
    int32_t D,
    int32_t rank) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  if (d >= D) return;
  const uint16_t* wh = hidden_out_w + static_cast<size_t>(d) * static_cast<size_t>(rank);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int32_t r = lane * 8; r < rank; r += 256) {
    const uint4 w8 = *reinterpret_cast<const uint4*>(wh + r);
    const float w0 = ds_bf16_to_f32(static_cast<uint16_t>(w8.x & 0xffffu));
    const float w1 = ds_bf16_to_f32(static_cast<uint16_t>(w8.x >> 16u));
    const float w2 = ds_bf16_to_f32(static_cast<uint16_t>(w8.y & 0xffffu));
    const float w3 = ds_bf16_to_f32(static_cast<uint16_t>(w8.y >> 16u));
    const float w4 = ds_bf16_to_f32(static_cast<uint16_t>(w8.z & 0xffffu));
    const float w5 = ds_bf16_to_f32(static_cast<uint16_t>(w8.z >> 16u));
    const float w6 = ds_bf16_to_f32(static_cast<uint16_t>(w8.w & 0xffffu));
    const float w7 = ds_bf16_to_f32(static_cast<uint16_t>(w8.w >> 16u));
    for (int32_t si = 0; si < K; ++si) {
      const float* lat = latent_batch + static_cast<size_t>(si) * static_cast<size_t>(rank);
      const float4 l0 = *reinterpret_cast<const float4*>(lat + r);
      const float4 l1 = *reinterpret_cast<const float4*>(lat + r + 4);
      float a = acc[si];
      a = fmaf(w0, l0.x, fmaf(w1, l0.y, fmaf(w2, l0.z, fmaf(w3, l0.w, a))));
      a = fmaf(w4, l1.x, fmaf(w5, l1.y, fmaf(w6, l1.z, fmaf(w7, l1.w, a))));
      acc[si] = a;
    }
  }
  const float hb = hidden_out_b ? hidden_out_b[d] : 0.0f;
  for (int32_t si = 0; si < K; ++si) {
    const float v = ds_warp_sum32(acc[si]) + hb;
    if (lane == 0) corr_batch[static_cast<size_t>(si) * static_cast<size_t>(D) + d] = v;
  }
}

// 4E. Shared BF16 Unembed Screen Tile Kernel (reads each unembed row once for T_TILE draft rows).
template <int TTile>
__global__ void __launch_bounds__(256) k_dspark_unembed_screen_multi(
    const uint16_t* __restrict__ unembed_bf16,
    const float* __restrict__ hidden_tile,  // [TTile, D]
    float* __restrict__ logits_out,         // [TTile, V]
    int32_t V,
    int32_t D) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t v = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  if (v >= V) return;

  const uint16_t* u_row = unembed_bf16 + static_cast<size_t>(v) * static_cast<size_t>(D);
  float acc[TTile];
  for (int32_t t = 0; t < TTile; ++t) acc[t] = 0.0f;
  for (int32_t d = lane; d < D; d += 32) {
    const float uv = ds_bf16_to_f32(u_row[d]);
    for (int32_t t = 0; t < TTile; ++t) {
      acc[t] += uv * hidden_tile[static_cast<size_t>(t * D + d)];
    }
  }
  for (int32_t t = 0; t < TTile; ++t) {
    for (int32_t off = 16; off > 0; off >>= 1) acc[t] += __shfl_xor(acc[t], off, 32);
    if (lane == 0) logits_out[static_cast<size_t>(t) * static_cast<size_t>(V) + v] = acc[t];
  }
}

// 4F. Batched Candidate Rescore & Screened Draw Kernel (one WG per 8 candidates, BF16 or Q8_0).
__global__ void __launch_bounds__(256) k_dspark_cand_rescore_multi(
    const uint16_t* __restrict__ unembed_bf16,
    const int32_t* __restrict__ cand_ids,    // [K, C]
    const float* __restrict__ cand_base,     // [K, C]
    const float* __restrict__ corr,          // [K, D]
    float* __restrict__ cand_out,            // [K, C]
    int32_t K,
    int32_t C,
    int32_t D) {
  const int32_t si = static_cast<int32_t>(blockIdx.y);
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  if (si >= K || c >= C) return;

  const size_t ci = static_cast<size_t>(si * C + c);
  const int32_t tok = cand_ids[ci];
  const uint16_t* u_row = unembed_bf16 + static_cast<size_t>(tok) * static_cast<size_t>(D);
  const float* cr = corr + static_cast<size_t>(si * D);
  float dot = 0.0f;
  for (int32_t d = lane; d < D; d += 32) dot += ds_bf16_to_f32(u_row[d]) * cr[d];
  for (int32_t off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
  if (lane == 0) cand_out[ci] = cand_base[ci] + dot;
}

// 4F2. Batched Q8_0 Candidate Rescore for step_idx in [0..n_draft-1].
// Grid: (ceil(C / 8), K), Block: 256.
__global__ void __launch_bounds__(256) k_dspark_cand_rescore_q8_0_multi(
    const uint8_t* __restrict__ unembed_q8,
    const int32_t* __restrict__ cand_ids,    // [K * n_draft, C]
    const float* __restrict__ cand_base,     // [K * n_draft, C]
    const float* __restrict__ corr,          // [K, D]
    float* __restrict__ cand_out,            // [K, C]
    int32_t K,
    int32_t n_draft,
    int32_t step_idx,
    int32_t C,
    int32_t D,
    int32_t V) {
  const int32_t si = static_cast<int32_t>(blockIdx.y);
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  if (si >= K || c >= C) return;

  const size_t row_off = static_cast<size_t>(si * n_draft + step_idx) * static_cast<size_t>(C);
  const int32_t tok = cand_ids[row_off + c];
  if (tok < 0 || tok >= V) {
    if (lane == 0) cand_out[static_cast<size_t>(si) * static_cast<size_t>(C) + c] = -1e30f;
    return;
  }

  const int32_t n_blocks = D >> 5;
  const uint8_t* w_row = unembed_q8 + static_cast<size_t>(tok) * static_cast<size_t>(n_blocks) * 34u;
  const float* cr = corr + static_cast<size_t>(si) * static_cast<size_t>(D);
  const int32_t blk_pair = lane >> 4;
  const int32_t sub = lane & 15;
  float dot = 0.0f;
  for (int32_t b0 = 0; b0 < n_blocks; b0 += 2) {
    const int32_t b = b0 + blk_pair;
    if (b < n_blocks) {
      const uint8_t* bp = w_row + static_cast<size_t>(b) * 34u;
      const uint16_t d16 = *reinterpret_cast<const uint16_t*>(bp);
      const float scale = ds_f16_to_f32(d16);
      const uint16_t q2 = *reinterpret_cast<const uint16_t*>(bp + 2 + sub * 2);
      const int32_t col = (b << 5) + sub * 2;
      dot = fmaf(scale * static_cast<float>(static_cast<int8_t>(q2 & 0xffu)), cr[col], dot);
      dot = fmaf(scale * static_cast<float>(static_cast<int8_t>(q2 >> 8u)), cr[col + 1], dot);
    }
  }
  dot = ds_warp_sum32(dot);
  if (lane == 0) {
    cand_out[static_cast<size_t>(si) * static_cast<size_t>(C) + c] = cand_base[row_off + c] + dot;
  }
}

// 4G. Parallel Greedy / Screened Softmax Pick over C <= 512 candidates; updates prev_tok[si] & out_tokens!
// Grid: (K,), Block: 256.
__global__ void __launch_bounds__(256) k_dspark_pick_step_multi(
    const int32_t* __restrict__ cand_ids,    // [K * n_draft, C]
    const float* __restrict__ cand_logits,   // [K, C]
    const float* __restrict__ temps,         // [K]
    const double* __restrict__ uniforms,     // [K * 7]
    int32_t* __restrict__ prev_toks,         // [K]
    int32_t* __restrict__ out_tokens,        // [K * n_draft]
    int32_t K,
    int32_t n_draft,
    int32_t step_idx,
    int32_t C,
    float softcap) {
  const int32_t si = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (si >= K) return;

  const size_t id_off = static_cast<size_t>(si * n_draft + step_idx) * static_cast<size_t>(C);
  const int32_t* ids = cand_ids + id_off;
  const float* lgs = cand_logits + static_cast<size_t>(si) * static_cast<size_t>(C);
  const float temp = temps[si];

  if (temp <= 0.0f) {
    float bv = -1e30f;
    int32_t bi = 0x7fffffff;
    for (int32_t c = tid; c < C; c += 256) {
      const float v = lgs[c];
      const int32_t id = ids[c];
      if (v > bv || (v == bv && id < bi)) {
        bv = v;
        bi = id;
      }
    }
    __shared__ float sv[256];
    __shared__ int32_t si_buf[256];
    sv[tid] = bv;
    si_buf[tid] = bi;
    __syncthreads();
    for (int32_t s = 128; s > 0; s >>= 1) {
      if (tid < s) {
        if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si_buf[tid + s] < si_buf[tid])) {
          sv[tid] = sv[tid + s];
          si_buf[tid] = si_buf[tid + s];
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int32_t picked = si_buf[0];
      out_tokens[static_cast<size_t>(si * n_draft + step_idx)] = picked;
      prev_toks[si] = picked;
    }
    return;
  }

  // Stochastic draw (thread 0 over C <= 512 with optional softcap + double accumulation).
  if (tid != 0) return;
  float mx = -1e30f;
  for (int32_t c = 0; c < C; ++c) {
    float v = lgs[c];
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    if (v > mx) mx = v;
  }
  const double inv_t = 1.0 / static_cast<double>(temp);
  double z = 0.0;
  for (int32_t c = 0; c < C; ++c) {
    float v = lgs[c];
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    z += exp(static_cast<double>(v - mx) * inv_t);
  }
  const double u = uniforms[static_cast<size_t>(si * kVellumMaxDSparkDraft + step_idx)];
  double cdf = 0.0;
  int32_t picked = ids[C - 1];
  for (int32_t c = 0; c < C; ++c) {
    float v = lgs[c];
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    cdf += exp(static_cast<double>(v - mx) * inv_t) / z;
    if (u < cdf) {
      picked = ids[c];
      break;
    }
  }
  out_tokens[static_cast<size_t>(si * n_draft + step_idx)] = picked;
  prev_toks[si] = picked;
}

// 4H1. Inkwell v2: single-pass markov_w2 @ latent[K, R] + markov_w2_bias + base_logits -> softcap(base + bias).
// Reads markov_w2.weight[V, R] BF16 ONCE across all K owners!
// Grid: (ceil(V / 8),), Block: 256 (8 Wave32 warps).
__global__ void __launch_bounds__(256) k_dspark_v2_add_markov_bias_softcap_bf16(
    const float* __restrict__ latent_batch,     // [K, rank]
    const uint16_t* __restrict__ markov_w2_bf16, // [V, rank]
    const float* __restrict__ markov_w2_bias,   // [V]
    const float* __restrict__ base_logits,      // [K * n_draft, V] (full unsoftcapped)
    float* __restrict__ final_logits,           // [K, V]
    int32_t K,
    int32_t n_draft,
    int32_t step_idx,
    int32_t V,
    int32_t rank,
    float softcap) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t v = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  if (v >= V) return;

  const uint16_t* w_row = markov_w2_bf16 + static_cast<size_t>(v) * static_cast<size_t>(rank);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int32_t r = lane * 8; r < rank; r += 256) {
    const uint4 w8 = *reinterpret_cast<const uint4*>(w_row + r);
    const float w0 = ds_bf16_to_f32(static_cast<uint16_t>(w8.x & 0xffffu));
    const float w1 = ds_bf16_to_f32(static_cast<uint16_t>(w8.x >> 16u));
    const float w2 = ds_bf16_to_f32(static_cast<uint16_t>(w8.y & 0xffffu));
    const float w3 = ds_bf16_to_f32(static_cast<uint16_t>(w8.y >> 16u));
    const float w4 = ds_bf16_to_f32(static_cast<uint16_t>(w8.z & 0xffffu));
    const float w5 = ds_bf16_to_f32(static_cast<uint16_t>(w8.z >> 16u));
    const float w6 = ds_bf16_to_f32(static_cast<uint16_t>(w8.w & 0xffffu));
    const float w7 = ds_bf16_to_f32(static_cast<uint16_t>(w8.w >> 16u));
    for (int32_t si = 0; si < K; ++si) {
      const float* lat = latent_batch + static_cast<size_t>(si) * static_cast<size_t>(rank);
      const float4 l0 = *reinterpret_cast<const float4*>(lat + r);
      const float4 l1 = *reinterpret_cast<const float4*>(lat + r + 4);
      float a = acc[si];
      a = fmaf(w0, l0.x, fmaf(w1, l0.y, fmaf(w2, l0.z, fmaf(w3, l0.w, a))));
      a = fmaf(w4, l1.x, fmaf(w5, l1.y, fmaf(w6, l1.z, fmaf(w7, l1.w, a))));
      acc[si] = a;
    }
  }
  const float mb = markov_w2_bias ? markov_w2_bias[v] : 0.0f;
  const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
  for (int32_t si = 0; si < K; ++si) {
    const float bias = ds_warp_sum32(acc[si]) + mb;
    if (lane == 0) {
      const size_t base_idx = static_cast<size_t>(si * n_draft + step_idx) * static_cast<size_t>(V) + v;
      const float raw = base_logits[base_idx] + bias;
      const float out_v = (softcap > 0.0f) ? (softcap * tanhf(raw * inv_cap)) : raw;
      final_logits[static_cast<size_t>(si) * static_cast<size_t>(V) + v] = out_v;
    }
  }
}

__device__ __forceinline__ uint32_t ds_float_to_sortable_asc(float f) noexcept {
  if (isnan(f)) f = -1e30f;
  const uint32_t bits = __float_as_uint(f);
  return (bits & 0x80000000u) ? (~bits) : (bits | 0x80000000u);
}

// 4H2. Inkwell v2: Exact full-vocab Top-64 (or fast argmax when temp <= 0) + softmax(vals / temp) draw.
// Grid: (K,), Block: 256.
__global__ void __launch_bounds__(256) k_dspark_v2_top64_draw(
    const float* __restrict__ final_logits,  // [K, V]
    const float* __restrict__ temps,         // [K]
    const double* __restrict__ uniforms,     // [K * 7]
    int32_t* __restrict__ prev_toks,         // [K]
    int32_t* __restrict__ out_tokens,        // [K * n_draft]
    int32_t K,
    int32_t n_draft,
    int32_t step_idx,
    int32_t V,
    int32_t top_k_cfg) {
  const int32_t si = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (si >= K || V <= 0) return;

  const float* lgs = final_logits + static_cast<size_t>(si) * static_cast<size_t>(V);
  const float temp = temps[si];

  if (temp <= 0.0f) {
    float bv = -1e30f;
    int32_t bi = 0x7fffffff;
    for (int32_t v = tid; v < V; v += 256) {
      const float val = lgs[v];
      if (val > bv || (val == bv && v < bi)) {
        bv = val;
        bi = v;
      }
    }
    __shared__ float sv[256];
    __shared__ int32_t sid[256];
    sv[tid] = bv;
    sid[tid] = bi;
    __syncthreads();
    for (int32_t s = 128; s > 0; s >>= 1) {
      if (tid < s) {
        if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && sid[tid + s] < sid[tid])) {
          sv[tid] = sv[tid + s];
          sid[tid] = sid[tid + s];
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int32_t picked = sid[0];
      out_tokens[static_cast<size_t>(si * n_draft + step_idx)] = picked;
      prev_toks[si] = picked;
    }
    return;
  }

  const int32_t top_k = (top_k_cfg > 0 && top_k_cfg <= kDSparkV2TopK)
                            ? ((top_k_cfg < V) ? top_k_cfg : V)
                            : ((kDSparkV2TopK < V) ? kDSparkV2TopK : V);

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_mask;
  __shared__ int32_t s_rem;
  __shared__ int32_t s_cnt;
  __shared__ float s_vals[kDSparkV2TopK];
  __shared__ int32_t s_ids[kDSparkV2TopK];
  __shared__ uint8_t s_eq_flag[256];

  if (tid == 0) {
    s_prefix = 0u;
    s_mask = 0u;
    s_rem = top_k;
    s_cnt = 0;
  }
  __syncthreads();

  for (int32_t shift = 24; shift >= 0; shift -= 8) {
    s_hist[tid] = 0u;
    __syncthreads();
    const uint32_t cur_pref = s_prefix;
    const uint32_t cur_mask = s_mask;
    for (int32_t v = tid; v < V; v += 256) {
      const uint32_t u = ds_float_to_sortable_asc(lgs[v]);
      if ((u & cur_mask) == cur_pref) {
        atomicAdd(&s_hist[(u >> shift) & 0xffu], 1u);
      }
    }
    __syncthreads();
    if (tid == 0) {
      int32_t cum = 0;
      const int32_t rem = s_rem;
      uint32_t win_b = 0;
      for (int32_t b = 255; b >= 0; --b) {
        const int32_t c = static_cast<int32_t>(s_hist[b]);
        if (cum + c >= rem) {
          win_b = static_cast<uint32_t>(b);
          s_rem = rem - cum;
          break;
        }
        cum += c;
      }
      s_prefix = cur_pref | (win_b << shift);
      s_mask = cur_mask | (0xffu << shift);
    }
    __syncthreads();
  }

  const uint32_t thresh = s_prefix;
  for (int32_t v = tid; v < V; v += 256) {
    const float val = lgs[v];
    if (ds_float_to_sortable_asc(val) > thresh) {
      const int32_t idx = atomicAdd(&s_cnt, 1);
      if (idx < top_k) {
        s_vals[idx] = val;
        s_ids[idx] = v;
      }
    }
  }
  __syncthreads();

  for (int32_t v0 = 0; v0 < V; v0 += 256) {
    if (s_cnt >= top_k) break;
    const int32_t v = v0 + tid;
    const uint8_t eq = (v < V && ds_float_to_sortable_asc(lgs[v]) == thresh) ? 1u : 0u;
    s_eq_flag[tid] = eq;
    const int32_t any_eq = __syncthreads_or(static_cast<int32_t>(eq));
    if (any_eq != 0) {
      if (tid == 0) {
        for (int32_t j = 0; j < 256 && s_cnt < top_k; ++j) {
          if (s_eq_flag[j] != 0u) {
            const int32_t vj = v0 + j;
            const int32_t idx = s_cnt++;
            s_vals[idx] = lgs[vj];
            s_ids[idx] = vj;
          }
        }
      }
      __syncthreads();
    }
  }

  if (tid != 0) return;
  const int32_t n = (s_cnt < top_k) ? s_cnt : top_k;
  for (int32_t i = 0; i < n; ++i) {
    int32_t best = i;
    for (int32_t j = i + 1; j < n; ++j) {
      if (s_vals[j] > s_vals[best] || (s_vals[j] == s_vals[best] && s_ids[j] < s_ids[best])) {
        best = j;
      }
    }
    if (best != i) {
      const float tv = s_vals[i];
      const int32_t ti = s_ids[i];
      s_vals[i] = s_vals[best];
      s_ids[i] = s_ids[best];
      s_vals[best] = tv;
      s_ids[best] = ti;
    }
  }

  const float max_v = s_vals[0];
  const double inv_t = 1.0 / static_cast<double>(temp);
  double z = 0.0;
  for (int32_t i = 0; i < n; ++i) {
    z += exp(static_cast<double>(s_vals[i] - max_v) * inv_t);
  }
  const double inv_z = (z > 0.0) ? (1.0 / z) : 0.0;
  double u = uniforms[static_cast<size_t>(si * kVellumMaxDSparkDraft + step_idx)];
  if (!(u >= 0.0)) u = 0.0;
  double cdf = 0.0;
  int32_t picked = s_ids[n - 1];
  for (int32_t i = 0; i < n; ++i) {
    cdf += exp(static_cast<double>(s_vals[i] - max_v) * inv_t) * inv_z;
    if (u < cdf) {
      picked = s_ids[i];
      break;
    }
  }
  out_tokens[static_cast<size_t>(si * n_draft + step_idx)] = picked;
  prev_toks[si] = picked;
}

}  // namespace hip_kernels
#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

}  // namespace kps::keel::hip_dspark
