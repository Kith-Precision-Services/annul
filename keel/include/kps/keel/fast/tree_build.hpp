// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// The draft tree of k_muse_dflash2_build_tree in two kernels with the same choices and outputs. The first scores every (depth, parent
// candidate, candidate) at once, the second only picks: per node the best edge not taken yet, per round the best of all nodes.
#pragma once

namespace kps::keel::muse_kernels {
struct TreeBuildCfg {
  int32_t max_nodes, k_top, n_draft, max_depth, rank;
  bool additive, skip_d0, has_sel, coupled, nuc;
  float inv_t, inv_sig, tau;
  __device__ __forceinline__ explicit TreeBuildCfg(const kps::keel::muse_tree::MuseDFlash2TreeBuildArgs& a) noexcept {
    max_nodes = muse_sv_clamp_i32(a.max_nodes, 1, kps::keel::muse_tree::kMuseMaxTreeNodes);
    k_top = muse_sv_clamp_i32(a.k_top, 1, kps::keel::muse_tree::kMuseMaxSelectorTopK);
    n_draft = muse_sv_clamp_i32(a.n_draft, 0, 15);
    max_depth = (a.max_depth > 0 && a.max_depth < n_draft) ? a.max_depth : n_draft;
    rank = muse_sv_clamp_i32(a.sel_rank, 0, 256);
    additive = (a.write_scalars & 4) != 0;
    skip_d0 = (a.write_scalars & 8) != 0;
    has_sel = rank > 0 && a.pred_cb_bf16 != 0ull && a.succ_cb_bf16 != 0ull && (a.hproj != 0ull || additive);
    coupled = a.greedy == 0 && a.coupled_gumbel != 0 && a.temperature > 1e-6f;
    nuc = coupled && kps::keel::muse_tree::muse_tree_should_filter_nucleus(a.top_p, a.min_p);
    inv_t = coupled ? (1.0f / a.temperature) : 1.0f;
    inv_sig = (a.edge_sigma > 1e-4f) ? (1.0f / a.edge_sigma) : 1.0f;
    tau = kps::keel::muse_tree::muse_tree_effective_lt_tau(a.lt_tau);
  }
};
// Nodes given ahead of the drafter (seed_spine_toks), a chain below the anchor.
__device__ __forceinline__ int32_t tree_seeds(const kps::keel::muse_tree::MuseDFlash2TreeBuildArgs& a, const TreeBuildCfg& c) noexcept {
  const int32_t cap = muse_sv_clamp_i32(a.seed_spine_len, 0, kps::keel::muse_tree::muse_tree_max_seed_spine_len(c.max_nodes, c.max_depth));
  int32_t n = 0;
  while (n < cap && a.seed_spine_toks[n] >= 0 && a.seed_spine_toks[n] < a.vocab_size) ++n;
  return n;
}
template <class T>
__device__ __forceinline__ T wsum_f64(T v) noexcept {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

// Grid (callers, 15), block 256. lp[caller][depth][parent candidate][candidate] = log probability of the edge, minus infinity if it is left
// out. A seeded node need not be a candidate, so it has a row of its own as a parent: k_top (seeds need k_top < 32).
__device__ __forceinline__ void tree_edges(const kps::keel::muse_tree::MuseDFlash2TreeBuildArgs* __restrict__ args,
                                           float* __restrict__ lp_out) noexcept {
  using kps::keel::muse_tree::muse_keyed_gumbel_noise_f64;
  const auto& a = args[blockIdx.x];
  const TreeBuildCfg c(a);
  const int32_t d = static_cast<int32_t>(blockIdx.y), tid = threadIdx.x, lane = tid & 31, sg = tid >> 5, K = c.k_top;
  if (d >= c.max_depth || c.max_nodes <= 1) return;
  const float neg_inf = __int_as_float(0xff800000);
  const int32_t row = a.draft_row_offset + d;
  const float* __restrict__ tv = reinterpret_cast<const float*>(a.topk_vals) + static_cast<size_t>(row) * K;
  const int32_t* __restrict__ ti = reinterpret_cast<const int32_t*>(a.topk_ids) + static_cast<size_t>(row) * K;
  const int32_t* __restrict__ pi = ti - K;  // the candidates one position earlier are the possible parents
  const bool seeded = d > 0 && d <= tree_seeds(a, c);
  const int32_t n_par = d == 0 ? 1 : K + (seeded ? 1 : 0);
  const bool sel = c.has_sel && ((!c.additive && !c.skip_d0) || d >= 1);
  __shared__ float s_g[32][256];  // hproj combined with the vector of each parent
  __shared__ float s_sc[32][32];
  __shared__ double s_gum[32];
  float* __restrict__ out = lp_out + (static_cast<size_t>(blockIdx.x) * 15u + d) * 1024u;
  if (sel) {
    const float* hproj = reinterpret_cast<const float*>(a.hproj);
    const uint16_t* pred = reinterpret_cast<const uint16_t*>(a.pred_cb_bf16);
    const uint16_t* succ = reinterpret_cast<const uint16_t*>(a.succ_cb_bf16);
    const float hp = (hproj != nullptr && tid < c.rank) ? hproj[static_cast<size_t>(row) * c.rank + tid] : 0.0f;
#pragma unroll 8
    for (int32_t j = 0; j < 32; ++j) {
      const int32_t tok = j < n_par ? (d == 0 ? a.anchor_tok : j == K ? a.seed_spine_toks[d - 1] : pi[j]) : -1;
      float g = 0.0f;
      if (tid < c.rank && tok >= 0 && tok < a.vocab_size) {
        const float p = muse_bf16_to_f32_dev(pred[static_cast<size_t>(tok) * c.rank + tid]);
        g = c.additive ? (hp + p) : (hp * p);
      }
      s_g[j][tid] = g;
    }
    __syncthreads();
    for (int32_t k = sg; k < K; k += 8) {
      const int32_t cand = ti[k];
      const float base = c.tau * tv[k];
      const bool ok = cand >= 0 && cand < a.vocab_size;
      float w[8];
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t r = lane * 8 + i;
        w[i] = (ok && r < c.rank && c.rank == 256) ? muse_bf16_to_f32_dev(succ[static_cast<size_t>(cand) * c.rank + r]) : 0.0f;
      }
      if (c.rank != 256) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t r = lane + i * 32;
          w[i] = (ok && r < c.rank) ? muse_bf16_to_f32_dev(succ[static_cast<size_t>(cand) * c.rank + r]) : 0.0f;
        }
      }
      const int32_t r0 = c.rank == 256 ? lane * 8 : lane, dr = c.rank == 256 ? 1 : 32;
      for (int32_t j = 0; j < n_par; ++j) {
        float part = 0.0f;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) part = fmaf(s_g[j][r0 + i * dr], w[i], part);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) part += muse_sv_shfl_down_f32(part, off);
        if (lane == 0) s_sc[j][k] = base + part;
      }
    }
  } else if (tid < K) {
    const float v = tv[tid];
#pragma unroll 8
    for (int32_t j = 0; j < n_par; ++j) s_sc[j][tid] = v;
  }
  if (c.coupled && tid >= 224 && lane < K) s_gum[lane] = muse_keyed_gumbel_noise_f64(a.gumbel_seed, a.base_pos + d + 1, ti[lane]);
  __syncthreads();
  // One warp a parent, one lane a candidate. A token that stands twice counts once, at its first place, with the better score.
  const int32_t tok = lane < K ? ti[lane] : -1;
  const bool in_range = tok >= 0 && tok < a.vocab_size;
  for (int32_t j = sg; j < n_par; j += 8) {
    float sc = lane < K ? s_sc[j][lane] : neg_inf;
    bool ok = in_range && isfinite(sc);
    bool first = ok;
    float best = sc;
#pragma unroll 8
    for (int32_t k = 0; k < 32; ++k) {
      const int32_t tk = __shfl_sync(0xffffffffu, ok ? tok : -1, k);
      const float sk = __shfl_sync(0xffffffffu, sc, k);
      if (ok && tk == tok) {
        if (k < lane) first = false;
        if (sk > best) best = sk;
      }
    }
    ok = first;
    sc = best;
    float mx = ok ? sc : neg_inf;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    float lp = neg_inf;
    if (mx > neg_inf) {
      const int32_t cnt = __popc(__ballot_sync(0xffffffffu, ok));
      const double e = ok ? exp(static_cast<double>(sc - mx) * static_cast<double>(c.inv_t)) : 0.0;
      double sum = wsum_f64(e);
      bool keep = ok;
      if (c.nuc && cnt > 1 && sum > 0.0) {
        const double inv = 1.0 / sum, p = e * inv;  // the best candidate has e = 1
        {                                           // the very best (lowest token among equals) always stays, equals only by the rule
          const int32_t lowest = [&] {
            int32_t t = (ok && sc == mx) ? tok : 0x7fffffff;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) t = min(t, __shfl_xor_sync(0xffffffffu, t, off));
            return t;
          }();
          if (a.min_p > 0.0f) keep = ok && (tok == lowest || p >= static_cast<double>(a.min_p) * inv);
          if (a.top_p > 0.0f && a.top_p < 0.9999f && __popc(__ballot_sync(0xffffffffu, keep)) > 1) {
            const double kt = wsum_f64(keep ? p : 0.0), ik = 1.0 / ((kt > 1e-300) ? kt : 1e-300);
            double before = 0.0;  // share of the candidates ahead of this one
            for (int32_t k = 0; k < 32; ++k) {
              const float sk = __shfl_sync(0xffffffffu, sc, k);
              const int32_t tk = __shfl_sync(0xffffffffu, tok, k);
              const double pk = __shfl_sync(0xffffffffu, keep ? p : 0.0, k);
              if (sk > sc || (sk == sc && tk < tok)) before += pk * ik;
            }
            keep = keep && (tok == lowest || before < static_cast<double>(a.top_p));
          }
        }
        sum = wsum_f64(keep ? e : 0.0);
      }
      const double lse = static_cast<double>(mx) * static_cast<double>(c.inv_t) + log((sum > 1e-300) ? sum : 1e-300);
      const double lq = static_cast<double>(sc) * static_cast<double>(c.inv_t) - lse;
      if (c.coupled) {
        const double z = keep ? lq + s_gum[lane] : -1e300;
        double mz = z;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) mz = fmax(mz, __shfl_xor_sync(0xffffffffu, mz, off));
        const double sz = wsum_f64(keep ? exp((z - mz) * static_cast<double>(c.inv_sig)) : 0.0);
        if (keep)
          lp = static_cast<float>(z * static_cast<double>(c.inv_sig) -
                                  (mz * static_cast<double>(c.inv_sig) + log((sz > 1e-300) ? sz : 1e-300)));
      } else if (keep) lp = static_cast<float>(lq);
    }
    out[j * 32 + lane] = lp;
  }
}

template <class F>
__device__ __forceinline__ void tree_best(float& v, uint32_t& key, int32_t& at,
                                          F) noexcept {  // higher value, then lower key; at < 0 = none
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, off);
    const uint32_t ok = __shfl_xor_sync(0xffffffffu, key, off);
    const int32_t oa = __shfl_xor_sync(0xffffffffu, at, off);
    if (oa >= 0 && (at < 0 || ov > v || (ov == v && ok < key))) {
      v = ov;
      key = ok;
      at = oa;
    }
  }
}

// Grid (callers), block 256: the whole table in shared memory, one warp picks.
struct alignas(128) TreePickShared {
  float lp[15][32][32];
};
__device__ __forceinline__ void tree_pick(TreePickShared& sm, const kps::keel::muse_tree::MuseDFlash2TreeBuildArgs* __restrict__ args,
                                          const float* __restrict__ lp_in) noexcept {
  const auto& a = args[blockIdx.x];
  const TreeBuildCfg c(a);
  const int32_t tid = threadIdx.x, lane = tid & 31, K = c.k_top;
  const float neg_inf = __int_as_float(0xff800000);
  __shared__ int32_t s_tok[64], s_par[64], s_dep[64], s_n;
  __shared__ uint64_t s_mask[64];
  const int32_t nd = c.max_nodes > 1 ? c.max_depth : 0;
  const float4* __restrict__ src = reinterpret_cast<const float4*>(lp_in + static_cast<size_t>(blockIdx.x) * 15360u);
#pragma unroll 4
  for (int32_t i = tid; i < nd * 256; i += 256) reinterpret_cast<float4*>(sm.lp)[i] = src[i];
  __syncthreads();
  if (tid < 32) {
    const int32_t* __restrict__ ids = reinterpret_cast<const int32_t*>(a.topk_ids) + static_cast<size_t>(a.draft_row_offset) * K;
    int32_t cand[15];  // this lane's candidate at every depth
#pragma unroll
    for (int32_t d = 0; d < 15; ++d) cand[d] = (d < nd && lane < K) ? ids[static_cast<size_t>(d) * K + lane] : -1;
    __shared__ int32_t s_cand[15][32];
#pragma unroll
    for (int32_t d = 0; d < 15; ++d) s_cand[d][lane] = cand[d];
    __syncwarp();
    // Lane l keeps nodes l and l + 32: sum so far, place in the table, edges already taken, best edge left (value, key, candidate).
    float cum[2], bv[2] = {neg_inf, neg_inf};
    int32_t dep[2], pc[2], bk[2] = {-1, -1};
    uint32_t taken[2] = {0u, 0u}, key[2] = {0u, 0u};
    auto rescan = [&](int32_t u, float base, int32_t d, int32_t p, uint32_t used, float& v, uint32_t& kk, int32_t& at)
                      __attribute__((always_inline)) {
                        const float e = sm.lp[d][p][lane];
                        const float s = base + e;
                        const int32_t t = s_cand[d][lane];
                        const bool ok = e > neg_inf && isfinite(s) && !((used >> lane) & 1u);
                        v = ok ? s : neg_inf;
                        kk = static_cast<uint32_t>(t);
                        at = ok ? lane : -1;
                        tree_best(v, kk, at, 0);
                        kk = (static_cast<uint32_t>(d + 1) << 27) | (static_cast<uint32_t>(u) << 21) | (kk & 0x1fffffu);
                      };
    const int32_t seeds = tree_seeds(a, c);
    int32_t n = 1 + seeds, spine = seeds > 0 ? 0
                                             : kps::keel::muse_tree::muse_tree_initial_spine_rem((a.write_scalars & 2) != 0, c.max_nodes,
                                                                                                 c.max_depth, a.spine_max_depth);
    if (lane == 0) {
      s_tok[0] = a.anchor_tok;
      s_par[0] = -1;
      s_dep[0] = 0;
      s_mask[0] = 1ull;
      for (int32_t i = 1; i <= seeds; ++i) {
        s_tok[i] = a.seed_spine_toks[i - 1];
        s_par[i] = i - 1;
        s_dep[i] = i;
        s_mask[i] = (2ull << i) - 1ull;
      }
    }
    for (int32_t i = 0; i < seeds; ++i) {  // the edge to the next seed is taken from the start
      const uint32_t used = __ballot_sync(0xffffffffu, s_cand[i][lane] == a.seed_spine_toks[i]);
      const float c0 = -0.05f * static_cast<float>(i);
      float v;
      uint32_t k;
      int32_t at;
      rescan(i, c0, i, i == 0 ? 0 : K, used, v, k, at);
      if (lane == i) {
        cum[0] = c0;
        dep[0] = i;
        pc[0] = i == 0 ? 0 : K;
        taken[0] = used;
        bv[0] = v;
        key[0] = k;
        bk[0] = at;
      }
    }
    int32_t u = seeds, ud = seeds, up = seeds > 0 ? K : 0;
    float uc = -0.05f * static_cast<float>(seeds);  // the newest node: number, depth, place in the table row of its depth, sum
    while (nd > 0 && n < c.max_nodes) {
      int32_t sk = -1;
      float sv = neg_inf;  // the newest node's best edge, for the spine
      {
        float v = neg_inf;
        uint32_t k = 0u;
        int32_t at = -1;
        if (ud < nd) {
          rescan(u, uc, ud, up, 0u, v, k, at);
          if (spine > 0) {
            float e = sm.lp[ud][up][lane];
            uint32_t t = static_cast<uint32_t>(s_cand[ud][lane]);
            int32_t x = e > neg_inf ? lane : -1;
            const bool any = __any_sync(0xffffffffu, x >= 0);
            tree_best(e, t, x, 0);
            sk = x;
            sv = e;
            if (any && kps::keel::muse_tree::muse_tree_spine_gate_stops(uc, sv, sk, a.spine_min_cum_logp)) {
              spine = 0;
              sk = -1;
            }
          }
        }
        if (lane == (u & 31)) {
          const int32_t h = u >> 5;
          cum[h] = uc;
          dep[h] = ud;
          pc[h] = up;
          taken[h] = 0u;
          bv[h] = v;
          key[h] = k;
          bk[h] = at;
        }
      }
      // best of all nodes
      float v = bv[0];
      uint32_t k = key[0];
      int32_t at = bk[0] >= 0 ? lane * 32 + bk[0] : -1;
      if (bk[1] >= 0 && (at < 0 || bv[1] > v || (bv[1] == v && key[1] < k))) {
        v = bv[1];
        k = key[1];
        at = (lane + 32) * 32 + bk[1];
      }
      tree_best(v, k, at, 0);
      int32_t from = at >> 5, ck = at & 31;
      if (spine > 0) {
        if (sk >= 0) {
          from = u;
          ck = sk;
          at = 0;
          v = uc + sv;
          --spine;
        } else spine = 0;
      }
      if (at < 0) break;
      const int32_t h = from >> 5, own = from & 31;
      const int32_t pd = __shfl_sync(0xffffffffu, dep[h], own), pp = __shfl_sync(0xffffffffu, pc[h], own);
      const uint32_t used = __shfl_sync(0xffffffffu, taken[h], own) | (1u << ck);
      const float pcum = __shfl_sync(0xffffffffu, cum[h], own);
      {
        float nv;
        uint32_t nk;
        int32_t na;
        rescan(from, pcum, pd, pp, used, nv, nk, na);
        if (lane == own) {
          taken[h] = used;
          bv[h] = nv;
          key[h] = nk;
          bk[h] = na;
        }
      }
      u = n;
      ud = pd + 1;
      up = ck;
      uc = v;
      if (lane == 0) {
        s_tok[u] = s_cand[pd][ck];
        s_par[u] = from;
        s_dep[u] = ud;
        s_mask[u] = s_mask[from] | (1ull << u);
      }
      __syncwarp();
      ++n;
    }
    if (lane == 0) s_n = n;
  }
  __syncthreads();
  // Same outputs as the original.
  const int32_t n_nodes = s_n, slot_rows = (a.slot_rows > n_nodes) ? a.slot_rows : n_nodes;
  int32_t* __restrict__ out_tok = reinterpret_cast<int32_t*>(a.out_tok_ids);
  int32_t* __restrict__ out_rope = reinterpret_cast<int32_t*>(a.out_rope_pos);
  int32_t* __restrict__ out_kv = reinterpret_cast<int32_t*>(a.out_kv_write_pos);
  uint64_t* __restrict__ out_mask = reinterpret_cast<uint64_t*>(a.out_ancestry);
  int32_t* __restrict__ out_rbp = reinterpret_cast<int32_t*>(a.out_row_base_pos);
  int32_t* __restrict__ out_rto = reinterpret_cast<int32_t*>(a.out_row_tail_off);
  int32_t* __restrict__ out_rtl = reinterpret_cast<int32_t*>(a.out_row_tail_len);
  auto* __restrict__ vp = reinterpret_cast<kps::keel::muse_tree::MuseTreeVerifyPlanDev*>(a.out_verify_plan);
  for (int32_t r = tid; r < slot_rows; r += 256) {
    const int32_t dst = a.row_offset + r;
    const bool live = r < n_nodes;
    const int32_t tok = live ? s_tok[r] : a.anchor_tok, lp = live ? (a.base_pos + s_dep[r]) : a.base_pos;
    if (out_tok) out_tok[dst] = tok;
    if (out_rope) out_rope[dst] = lp;
    if (out_kv) out_kv[dst] = a.base_pos + r;
    if (out_mask) out_mask[dst] = live ? s_mask[r] : 1ull;
    if (out_rbp) out_rbp[dst] = a.base_pos;
    if (out_rto) out_rto[dst] = a.row_offset;
    if (out_rtl) out_rtl[dst] = n_nodes;
    if (vp != nullptr && live) {
      vp->parent[r] = s_par[r];
      vp->token_ids[r] = tok;
      vp->logical_pos[r] = lp;
    }
  }
  // Tokens of the tree, each once, in the order of the nodes.
  __shared__ uint32_t s_new[2];
  if (tid < 2) s_new[tid] = 0u;
  __syncthreads();
  bool fresh = tid < n_nodes && s_tok[tid & 63] >= 0 && s_tok[tid & 63] < a.vocab_size;
  if (fresh)
    for (int32_t j = 0; j < tid; ++j)
      if (s_tok[j] == s_tok[tid]) {
        fresh = false;
        break;
      }
  if (fresh) atomicOr(&s_new[tid >> 5], 1u << lane);
  __syncthreads();
  if (a.out_force_ids != 0ull && a.out_n_force != 0ull) {
    if (fresh)
      reinterpret_cast<int32_t*>(a.out_force_ids)[(tid >> 5 ? __popc(s_new[0]) : 0) + __popc(s_new[tid >> 5] & ((1u << lane) - 1u))] =
          s_tok[tid];
    if (tid == 0) *reinterpret_cast<int32_t*>(a.out_n_force) = __popc(s_new[0]) + __popc(s_new[1]);
  }
  if (tid == 0) {
    int32_t max_d = 0;
    for (int32_t r = 0; r < n_nodes; ++r) max_d = max(max_d, s_dep[r]);
    if (vp != nullptr) vp->n_nodes = n_nodes;
    if (a.out_gm_n_splits != 0ull) *reinterpret_cast<int32_t*>(a.out_gm_n_splits) = a.verify_n_splits;
    if ((a.write_scalars & 1) != 0) {
      if (a.out_gm_base_pos != 0ull) *reinterpret_cast<int32_t*>(a.out_gm_base_pos) = a.base_pos;
      if (a.out_gm_seq_len != 0ull) *reinterpret_cast<int32_t*>(a.out_gm_seq_len) = a.base_pos + max_d + 1;
    }
  }
}

// k_muse_dedup_force_ids with one thread for each of up to 256 tokens
__device__ __forceinline__ void dedup_fast(const int32_t* __restrict__ in, int32_t n_in, int32_t vocab, int32_t max_out,
                                           int32_t* __restrict__ out, int32_t* __restrict__ out_n) noexcept {
  const int32_t tid = threadIdx.x, lane = tid & 31;
  __shared__ int32_t s[256];
  __shared__ uint32_t s_new[8];
  const int32_t t = tid < n_in ? in[tid] : -1;
  s[tid] = (t >= 0 && t < vocab) ? t : -1;
  if (tid < 8) s_new[tid] = 0u;
  __syncthreads();
  bool fresh = s[tid] >= 0;
  if (fresh)
    for (int32_t j = 0; j < tid; ++j)
      if (s[j] == t) {
        fresh = false;
        break;
      }
  if (fresh) atomicOr(&s_new[tid >> 5], 1u << lane);
  __syncthreads();
  int32_t at = __popc(s_new[tid >> 5] & ((1u << lane) - 1u)), all = 0;
#pragma unroll
  for (int32_t w = 0; w < 8; ++w) {
    const int32_t p = __popc(s_new[w]);
    all += p;
    if (w < (tid >> 5)) at += p;
  }
  if (fresh && at < max_out) out[at] = t;
  if (tid == 0) out_n[0] = min(all, max_out);
}
}  // namespace kps::keel::muse_kernels
