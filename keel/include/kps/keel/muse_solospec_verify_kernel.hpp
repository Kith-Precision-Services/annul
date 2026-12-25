// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — GPU-Resident Sparse SoloSpec Tree Verify Kernel (HIP/CUDA Wave32).
//
// Reads shortlist outputs (sl_out_ids, sl_out_logits, sl_out_counts) directly
// in GPU memory, walks up to 32 tree nodes matching sample_shortlist_span():
//   - greedy (temperature <= 1e-6): exact argmax with smallest-id tie-break
//   - stochastic (top_k <= 256): exact descending top-K selection + exp +
//     min_p + top_p + pre-drawn canonical u[depth] CDF pick
// Writes gm.keep and gm.accepted_path into graph_meta_buf_ so
// k_muse_kv_tree_compact[_tq4] runs immediately in the same queue/stream with
// zero intermediate host sync, plus a compact 408 B summary struct.
//
// Grid: (1, 1, 1), Block: 256 (8 Wave32s). Shared memory: ~19 KiB.
// Single pointer kernarg (const MuseSparseVerifyPlanDev*) so CUDA/AQL keep
// tiny kernarg segments and zero mid-flight H2D sync.

#pragma once

#if defined(__HIPCC__) || defined(__CUDACC__)

#include <cstdint>
#include <math.h>

#include "kps/keel/muse_tree_spec.hpp"

namespace kps::keel::muse_kernels {

struct MuseSparseVerifyPlanDev {
  uint64_t ids;          // const int32_t*   [M, id_stride]
  uint64_t logits;       // const float*     [M, id_stride]
  uint64_t counts;       // const int32_t*   [M]
  uint64_t out_keep;     // int32_t*         -> GraphMetaHost::keep
  uint64_t out_path;     // int32_t*         -> GraphMetaHost::accepted_path[32]
  uint64_t out_summary;  // int32_t*         -> SparseVerifySummary (102 ints = 408 B)
  int32_t  id_stride;
  int32_t  n_nodes;
  int32_t  eos_id;
  int32_t  eot_id;
  int32_t  max_accept;
  int32_t  carry_top_k;  // 0..16
  float    temperature;
  float    top_p;
  float    min_p;
  int32_t  top_k;        // 1..256 (stochastic)
  int32_t  greedy;       // 1 = argmax, 0 = stochastic
  int32_t  _pad0;
  int32_t  parent[32];
  int32_t  token_ids[32];
  float    pre_u[32];    // canonical u in [0, 1) per depth
};
static_assert(sizeof(MuseSparseVerifyPlanDev) == 480u, "MuseSparseVerifyPlanDev ABI mismatch");

__device__ __forceinline__ float muse_sv_shfl_down_f32(float v, int off) noexcept {
#if defined(__CUDACC__)
  return __shfl_down_sync(0xffffffffu, v, off, 32);
#else
  return __shfl_down(v, off, 32);
#endif
}

__device__ __forceinline__ int32_t muse_sv_shfl_down_i32(int32_t v, int off) noexcept {
#if defined(__CUDACC__)
  return __shfl_down_sync(0xffffffffu, v, off, 32);
#else
  return __shfl_down(v, off, 32);
#endif
}

__device__ __forceinline__ double muse_sv_shfl_down_f64(double v, int off) noexcept {
  uint64_t bits = 0ull;
  __builtin_memcpy(&bits, &v, sizeof(bits));
  const int32_t lo = static_cast<int32_t>(bits & 0xffffffffull);
  const int32_t hi = static_cast<int32_t>(bits >> 32u);
  const uint32_t olo = static_cast<uint32_t>(muse_sv_shfl_down_i32(lo, off));
  const uint32_t ohi = static_cast<uint32_t>(muse_sv_shfl_down_i32(hi, off));
  const uint64_t nbits = (static_cast<uint64_t>(ohi) << 32u) | static_cast<uint64_t>(olo);
  double out = 0.0;
  __builtin_memcpy(&out, &nbits, sizeof(out));
  return out;
}

__device__ __forceinline__ bool muse_sv_better(
    float av, int32_t aid, float bv, int32_t bid) noexcept {
  return (av != bv) ? (av > bv) : (aid < bid);
}

__device__ __forceinline__ int32_t muse_sv_clamp_i32(
    int32_t v, int32_t lo, int32_t hi) noexcept {
  return (v < lo) ? lo : ((v > hi) ? hi : v);
}

__device__ __forceinline__ void muse_sv_pick_best(
    float& bv, int32_t& bi, int32_t& bidx, int32_t& bhave,
    float* s_rv, int32_t* s_ri, int32_t* s_rx, int32_t* s_rh,
    uint32_t tid, uint32_t lane, uint32_t sg) noexcept {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = muse_sv_shfl_down_f32(bv, off);
    const int32_t oi = muse_sv_shfl_down_i32(bi, off);
    const int32_t ox = muse_sv_shfl_down_i32(bidx, off);
    const int32_t oh = muse_sv_shfl_down_i32(bhave, off);
    if (oh != 0 && (bhave == 0 || muse_sv_better(ov, oi, bv, bi))) {
      bv = ov;
      bi = oi;
      bidx = ox;
      bhave = 1;
    }
  }
  if (lane == 0u) {
    s_rv[sg] = bv;
    s_ri[sg] = bi;
    s_rx[sg] = bidx;
    s_rh[sg] = bhave;
  }
  __syncthreads();
  if (tid == 0u) {
    bv = __int_as_float(0xff800000);  // -inf
    bi = 0;
    bidx = 0;
    bhave = 0;
    for (uint32_t s = 0u; s < 8u; ++s) {
      if (s_rh[s] != 0 && (bhave == 0 || muse_sv_better(s_rv[s], s_ri[s], bv, bi))) {
        bv = s_rv[s];
        bi = s_ri[s];
        bidx = s_rx[s];
        bhave = 1;
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) k_muse_solospec_sparse_verify(
    const MuseSparseVerifyPlanDev* __restrict__ args) {
  __shared__ float   s_v[2048];      // 8 KiB
  __shared__ int32_t s_id[2048];     // 8 KiB
  __shared__ float   s_top_v[256];   // 1 KiB
  __shared__ int32_t s_top_id[256];  // 1 KiB
  __shared__ float   s_rv[8];
  __shared__ int32_t s_ri[8];
  __shared__ int32_t s_rx[8];
  __shared__ int32_t s_rh[8];
  __shared__ int32_t s_cur_node;
  __shared__ int32_t s_keep;
  __shared__ int32_t s_n_acc;
  __shared__ int32_t s_last_node;
  __shared__ int32_t s_n_samp;
  __shared__ int32_t s_fin_eos;
  __shared__ int32_t s_done;
  __shared__ int32_t s_stop_sel;
  __shared__ int32_t s_n_top;
  __shared__ float   s_max_l;
  __shared__ int32_t s_path[32];
  __shared__ int32_t s_emit[32];

  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & 31u;
  const uint32_t sg = tid >> 5u;

  const MuseSparseVerifyPlanDev& a = *args;
  const int32_t* __restrict__ ids = reinterpret_cast<const int32_t*>(a.ids);
  const float* __restrict__ logits = reinterpret_cast<const float*>(a.logits);
  const int32_t* __restrict__ counts = reinterpret_cast<const int32_t*>(a.counts);
  int32_t* __restrict__ out_keep = reinterpret_cast<int32_t*>(a.out_keep);
  int32_t* __restrict__ out_path = reinterpret_cast<int32_t*>(a.out_path);
  int32_t* __restrict__ out_summary = reinterpret_cast<int32_t*>(a.out_summary);

  const float neg_inf = __int_as_float(0xff800000);
  const float qnan = __int_as_float(0x7fc00000);

  if (tid == 0u) {
    s_cur_node = 0;
    s_keep = 1;
    s_n_acc = 0;
    s_last_node = 0;
    s_n_samp = 0;
    s_fin_eos = 0;
    s_done = (a.n_nodes <= 0 || a.max_accept <= 0 || a.id_stride <= 0 || a.id_stride > 2048) ? 1 : 0;
    s_path[0] = 0;
  }
  __syncthreads();

  const bool is_greedy = (a.greedy != 0 || a.temperature <= 1e-6f);
  const float inv_t = is_greedy ? 0.0f : (1.0f / a.temperature);

  while (s_done == 0) {
    const int32_t cur = s_cur_node;
    const int32_t cnt = muse_sv_clamp_i32(counts[cur], 0, a.id_stride);
    const size_t row_off = static_cast<size_t>(cur) * static_cast<size_t>(a.id_stride);
    const int32_t* r_ids = ids + row_off;
    const float* r_lg = logits + row_off;

    int32_t sampled_tok = 0;
    if (is_greedy || cnt <= 0) {
      float bv = neg_inf;
      int32_t bi = 0;
      int32_t bidx = 0;
      int32_t bhave = 0;
      for (int32_t i = static_cast<int32_t>(tid); i < cnt; i += 256) {
        const float v = r_lg[i];
        const int32_t id = r_ids[i];
        if (isfinite(v) && (bhave == 0 || muse_sv_better(v, id, bv, bi))) {
          bv = v;
          bi = id;
          bidx = i;
          bhave = 1;
        }
      }
      muse_sv_pick_best(bv, bi, bidx, bhave, s_rv, s_ri, s_rx, s_rh, tid, lane, sg);
      if (tid == 0u) sampled_tok = (bhave != 0) ? bi : 0;
    } else {
      for (int32_t i = static_cast<int32_t>(tid); i < cnt; i += 256) {
        s_v[i] = r_lg[i];
        s_id[i] = r_ids[i];
      }
      if (tid == 0u) {
        s_stop_sel = 0;
        s_n_top = 0;
        s_max_l = neg_inf;
      }
      __syncthreads();

      const int32_t k_lim = muse_sv_clamp_i32(a.top_k, 1, (cnt < 256) ? cnt : 256);
      for (int32_t rank = 0; rank < k_lim; ++rank) {
        float bv = neg_inf;
        int32_t bi = 0;
        int32_t bidx = 0;
        int32_t bhave = 0;
        for (int32_t i = static_cast<int32_t>(tid); i < cnt; i += 256) {
          const float v = s_v[i];
          const int32_t id = s_id[i];
          if (isfinite(v) && (bhave == 0 || muse_sv_better(v, id, bv, bi))) {
            bv = v;
            bi = id;
            bidx = i;
            bhave = 1;
          }
        }
        muse_sv_pick_best(bv, bi, bidx, bhave, s_rv, s_ri, s_rx, s_rh, tid, lane, sg);
        if (tid == 0u) {
          if (bhave == 0) {
            s_stop_sel = 1;
          } else if (rank == 0) {
            s_max_l = bv;
            s_top_v[0] = bv;
            s_top_id[0] = bi;
            s_v[bidx] = qnan;
            s_n_top = 1;
          } else if (((bv - s_max_l) * inv_t) <= -20.0f) {
            s_stop_sel = 1;
          } else {
            s_top_v[rank] = bv;
            s_top_id[rank] = bi;
            s_v[bidx] = qnan;
            s_n_top = rank + 1;
          }
        }
        __syncthreads();
        if (s_stop_sel != 0) break;
      }

      if (tid == 0u) {
        const int32_t n_top = s_n_top;
        if (n_top <= 0) {
          sampled_tok = 0;
        } else {
          const int32_t best_id = s_top_id[0];
          const float max_l = s_max_l;
          float sum = 0.0f;
          for (int32_t i = 0; i < n_top; ++i) {
            const float p = expf((s_top_v[i] - max_l) * inv_t);
            s_top_v[i] = p;
            sum += p;
          }
          if (!(sum > 0.0f) || !isfinite(sum)) {
            sampled_tok = best_id;
          } else {
            int32_t keep_k = n_top;
            if (a.min_p > 0.0f && keep_k > 1) {
              const float thresh = a.min_p * s_top_v[0];
              int32_t mp = 1;
              while (mp < keep_k && s_top_v[mp] >= thresh) ++mp;
              keep_k = mp;
            }
            if (a.top_p > 0.0f && a.top_p < 1.0f && keep_k > 1) {
              float ktot = 0.0f;
              for (int32_t i = 0; i < keep_k; ++i) ktot += s_top_v[i];
              const float denom = (ktot > 1e-30f) ? ktot : 1e-30f;
              const float inv_ktot = 1.0f / denom;
              float cum = 0.0f;
              for (int32_t i = 0; i < keep_k; ++i) {
                cum += s_top_v[i] * inv_ktot;
                if (cum >= a.top_p) {
                  keep_k = i + 1;
                  break;
                }
              }
            }
            float ksum = 0.0f;
            for (int32_t i = 0; i < keep_k; ++i) ksum += s_top_v[i];
            float r = a.pre_u[s_n_samp] * ksum;
            sampled_tok = s_top_id[keep_k - 1];
            for (int32_t i = 0; i < keep_k; ++i) {
              r -= s_top_v[i];
              if (r <= 0.0f) {
                sampled_tok = s_top_id[i];
                break;
              }
            }
          }
        }
      }
    }

    if (tid == 0u) {
      const int32_t ns = s_n_samp;
      s_emit[ns] = sampled_tok;
      s_n_samp = ns + 1;
      if (sampled_tok == a.eos_id || sampled_tok == a.eot_id) {
        s_fin_eos = 1;
        s_done = 1;
      } else if (ns + 1 >= a.max_accept) {
        s_done = 1;
      } else {
        int32_t child = -1;
        for (int32_t c = 1; c < a.n_nodes; ++c) {
          if (a.parent[c] == cur && a.token_ids[c] == sampled_tok) {
            child = c;
            break;
          }
        }
        if (child >= 0 && s_keep < 32) {
          s_path[s_keep] = child;
          s_keep = s_keep + 1;
          s_n_acc = s_n_acc + 1;
          s_cur_node = child;
          s_last_node = child;
        } else {
          s_done = 1;
        }
      }
    }
    __syncthreads();
  }

  // Optional top-K carry extraction from accepted last_node.
  int32_t carry_cnt = 0;
  if (a.carry_top_k > 0 && s_fin_eos == 0 && a.n_nodes > 0 && a.id_stride <= 2048) {
    const int32_t ln = s_last_node;
    const int32_t cnt = muse_sv_clamp_i32(counts[ln], 0, a.id_stride);
    const size_t row_off = static_cast<size_t>(ln) * static_cast<size_t>(a.id_stride);
    const int32_t* r_ids = ids + row_off;
    const float* r_lg = logits + row_off;
    for (int32_t i = static_cast<int32_t>(tid); i < cnt; i += 256) {
      s_v[i] = r_lg[i];
      s_id[i] = r_ids[i];
    }
    if (tid == 0u) s_stop_sel = 0;
    __syncthreads();
    const int32_t ck_lim = (a.carry_top_k < 16) ? a.carry_top_k : 16;
    const int32_t ck = (ck_lim < cnt) ? ck_lim : cnt;
    for (int32_t rank = 0; rank < ck; ++rank) {
      float bv = neg_inf;
      int32_t bi = 0;
      int32_t bidx = 0;
      int32_t bhave = 0;
      for (int32_t i = static_cast<int32_t>(tid); i < cnt; i += 256) {
        const float v = s_v[i];
        const int32_t id = s_id[i];
        if (isfinite(v) && (bhave == 0 || muse_sv_better(v, id, bv, bi))) {
          bv = v;
          bi = id;
          bidx = i;
          bhave = 1;
        }
      }
      muse_sv_pick_best(bv, bi, bidx, bhave, s_rv, s_ri, s_rx, s_rh, tid, lane, sg);
      if (tid == 0u) {
        if (bhave == 0) {
          s_stop_sel = 1;
        } else {
          s_top_v[rank] = bv;
          s_top_id[rank] = bi;
          s_v[bidx] = qnan;
          carry_cnt = rank + 1;
        }
      }
      __syncthreads();
      if (s_stop_sel != 0) break;
    }
  }

  if (tid == 0u) {
    const int32_t keep = s_keep;
    const int32_t ns = s_n_samp;
    if (out_keep != nullptr) out_keep[0] = keep;
    if (out_path != nullptr) {
      for (int32_t i = 0; i < keep; ++i) out_path[i] = s_path[i];
    }
    // Layout matches MuseGlimmerEngine::SparseVerifySummary (102 ints = 408 B).
    if (out_summary != nullptr) {
      out_summary[0] = keep;
      out_summary[1] = s_n_acc;
      out_summary[2] = s_last_node;
      out_summary[3] = ns;
      out_summary[4] = s_fin_eos;
      out_summary[5] = carry_cnt;
      for (int32_t i = 0; i < 32; ++i) out_summary[6 + i] = (i < keep) ? s_path[i] : 0;
      for (int32_t i = 0; i < 32; ++i) out_summary[38 + i] = (i < ns) ? s_emit[i] : 0;
      for (int32_t i = 0; i < 16; ++i) {
        out_summary[70 + i] = (i < carry_cnt) ? s_top_id[i] : 0;
        out_summary[86 + i] = (i < carry_cnt) ? __float_as_int(s_top_v[i]) : 0;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 64-Node Lossless Coupled Gumbel-Max Tree Verifier (DFlash-2 & SoloSpec).
// Grid: (1, 1, 1), Block: 256. Shared memory: ~20 KiB.
// Single pointer kernarg (const MuseTreeVerifyPlanDev*).
// ---------------------------------------------------------------------------

__device__ __forceinline__ float muse_bf16_to_f32_dev(uint16_t b) noexcept {
  return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ float muse_sv_shfl_xor_f32(float v, int mask) noexcept {
#if defined(__CUDACC__)
  return __shfl_xor_sync(0xffffffffu, v, mask, 32);
#else
  return __shfl_xor(v, mask, 32);
#endif
}

__device__ __forceinline__ bool muse_sv_better_f64(
    double av, int32_t aid, double bv, int32_t bid) noexcept {
  return (av != bv) ? (av > bv) : (aid < bid);
}

extern "C" __global__ void __launch_bounds__(256) k_muse_tree_coupled_verify(
    const kps::keel::muse_tree::MuseTreeVerifyPlanDev* __restrict__ args) {
  using kps::keel::muse_tree::kMuseMaxTreeNodes;
  using kps::keel::muse_tree::kMuseTreeCarryTopK;
  using kps::keel::muse_tree::muse_keyed_gumbel_noise_f64;

  __shared__ float   s_v[2048];
  __shared__ int32_t s_id[2048];
  __shared__ float   s_top_v[256];
  __shared__ float   s_raw_diff[256];
  __shared__ double  s_gumbel_z[256];
  __shared__ int32_t s_top_id[256];
  __shared__ float   s_rv[8];
  __shared__ int32_t s_ri[8];
  __shared__ int32_t s_rx[8];
  __shared__ int32_t s_rh[8];
  __shared__ int32_t s_cur_node;
  __shared__ int32_t s_keep;
  __shared__ int32_t s_n_acc;
  __shared__ int32_t s_last_node;
  __shared__ int32_t s_n_samp;
  __shared__ int32_t s_fin_eos;
  __shared__ int32_t s_done;
  __shared__ int32_t s_stop_sel;
  __shared__ int32_t s_n_top;
  __shared__ float   s_max_l;
  __shared__ int32_t s_path[kMuseMaxTreeNodes];
  __shared__ int32_t s_emit[kMuseMaxTreeNodes];

  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & 31u;
  const uint32_t sg = tid >> 5u;

  const auto& a = *args;
  const int32_t* __restrict__ ids = reinterpret_cast<const int32_t*>(a.ids);
  const float* __restrict__ logits = reinterpret_cast<const float*>(a.logits);
  const int32_t* __restrict__ counts = reinterpret_cast<const int32_t*>(a.counts);
  int32_t* __restrict__ out_keep = reinterpret_cast<int32_t*>(a.out_keep);
  int32_t* __restrict__ out_path = reinterpret_cast<int32_t*>(a.out_path);
  int32_t* __restrict__ out_summary = reinterpret_cast<int32_t*>(a.out_summary);

  const float neg_inf = __int_as_float(0xff800000);
  const float qnan = __int_as_float(0x7fc00000);

  const int32_t n_nodes = muse_sv_clamp_i32(a.n_nodes, 0, kMuseMaxTreeNodes);
  const int32_t max_acc = muse_sv_clamp_i32(a.max_accept, 0, kMuseMaxTreeNodes);

  if (tid == 0u) {
    s_cur_node = 0;
    s_keep = 1;
    s_n_acc = 0;
    s_last_node = 0;
    s_n_samp = 0;
    s_fin_eos = 0;
    s_done = (n_nodes <= 0 || max_acc <= 0 || a.id_stride <= 0 || a.id_stride > 2048 ||
              ids == nullptr || counts == nullptr) ? 1 : 0;
    s_path[0] = 0;
  }
  __syncthreads();

  const bool is_greedy = (a.greedy != 0 || a.temperature <= 1e-6f);
  const float inv_t = is_greedy ? 0.0f : (1.0f / a.temperature);

  while (s_done == 0) {
    const int32_t cur = s_cur_node;
    const int32_t abs_row = a.row_offset + cur;
    const int32_t cnt = muse_sv_clamp_i32(counts[abs_row], 0, a.id_stride);
    const size_t row_off = static_cast<size_t>(abs_row) * static_cast<size_t>(a.id_stride);
    const int32_t* r_ids = ids + row_off;
    const float* r_lg = logits + row_off;

    int32_t sampled_tok = 0;
    if (is_greedy || cnt <= 0) {
      float bv = neg_inf;
      int32_t bi = 0;
      int32_t bidx = 0;
      int32_t bhave = 0;
      for (int32_t i = static_cast<int32_t>(tid); i < cnt; i += 256) {
        const float v = r_lg[i];
        const int32_t id = r_ids[i];
        if (isfinite(v) && (bhave == 0 || muse_sv_better(v, id, bv, bi))) {
          bv = v;
          bi = id;
          bidx = i;
          bhave = 1;
        }
      }
      muse_sv_pick_best(bv, bi, bidx, bhave, s_rv, s_ri, s_rx, s_rh, tid, lane, sg);
      if (tid == 0u) sampled_tok = (bhave != 0) ? bi : 0;
    } else {
      for (int32_t i = static_cast<int32_t>(tid); i < cnt; i += 256) {
        s_v[i] = r_lg[i];
        s_id[i] = r_ids[i];
      }
      if (tid == 0u) {
        s_stop_sel = 0;
        s_n_top = 0;
        s_max_l = neg_inf;
      }
      __syncthreads();

      const int32_t tk_raw = (a.top_k > 0) ? a.top_k : 256;
      const int32_t k_lim = muse_sv_clamp_i32(tk_raw, 1, (cnt < 256) ? cnt : 256);
      for (int32_t rank = 0; rank < k_lim; ++rank) {
        float bv = neg_inf;
        int32_t bi = 0;
        int32_t bidx = 0;
        int32_t bhave = 0;
        for (int32_t i = static_cast<int32_t>(tid); i < cnt; i += 256) {
          const float v = s_v[i];
          const int32_t id = s_id[i];
          if (isfinite(v) && (bhave == 0 || muse_sv_better(v, id, bv, bi))) {
            bv = v;
            bi = id;
            bidx = i;
            bhave = 1;
          }
        }
        muse_sv_pick_best(bv, bi, bidx, bhave, s_rv, s_ri, s_rx, s_rh, tid, lane, sg);
        if (tid == 0u) {
          if (bhave == 0) {
            s_stop_sel = 1;
          } else if (rank == 0) {
            s_max_l = bv;
            s_top_v[0] = bv;
            s_top_id[0] = bi;
            s_v[bidx] = qnan;
            s_n_top = 1;
          } else if (((bv - s_max_l) * inv_t) <= -20.0f) {
            s_stop_sel = 1;
          } else {
            s_top_v[rank] = bv;
            s_top_id[rank] = bi;
            s_v[bidx] = qnan;
            s_n_top = rank + 1;
          }
        }
        __syncthreads();
        if (s_stop_sel != 0) break;
      }

      if (a.coupled_gumbel != 0 && static_cast<int32_t>(tid) < s_n_top) {
        const int32_t next_pos = a.logical_pos[cur] + 1;
        const float diff_t = (s_top_v[tid] - s_max_l) * inv_t;
        s_gumbel_z[tid] = static_cast<double>(diff_t) +
                          muse_keyed_gumbel_noise_f64(a.gumbel_seed, next_pos, s_top_id[tid]);
      }
      __syncthreads();

      if (tid == 0u) {
        const int32_t n_top = s_n_top;
        if (n_top <= 0) {
          sampled_tok = 0;
        } else {
          const int32_t best_id = s_top_id[0];
          const float max_l = s_max_l;
          float sum = 0.0f;
          for (int32_t i = 0; i < n_top; ++i) {
            const float diff = (s_top_v[i] - max_l) * inv_t;
            s_raw_diff[i] = diff;
            const float p = expf(diff);
            s_top_v[i] = p;
            sum += p;
          }
          if (!(sum > 0.0f) || !isfinite(sum)) {
            sampled_tok = best_id;
          } else {
            int32_t keep_k = n_top;
            if (a.min_p > 0.0f && keep_k > 1) {
              const float thresh = a.min_p * s_top_v[0];
              int32_t mp = 1;
              while (mp < keep_k && s_top_v[mp] >= thresh) ++mp;
              keep_k = mp;
            }
            if (a.top_p > 0.0f && a.top_p < 1.0f && keep_k > 1) {
              float ktot = 0.0f;
              for (int32_t i = 0; i < keep_k; ++i) ktot += s_top_v[i];
              const float denom = (ktot > 1e-30f) ? ktot : 1e-30f;
              const float inv_ktot = 1.0f / denom;
              float cum = 0.0f;
              for (int32_t i = 0; i < keep_k; ++i) {
                cum += s_top_v[i] * inv_ktot;
                if (cum >= a.top_p) {
                  keep_k = i + 1;
                  break;
                }
              }
            }
            if (a.coupled_gumbel != 0) {
              double best_z = -1e300;
              int32_t win_id = s_top_id[0];
              for (int32_t i = 0; i < keep_k; ++i) {
                const int32_t id = s_top_id[i];
                const double z = s_gumbel_z[i];
                if (i == 0 || muse_sv_better_f64(z, id, best_z, win_id)) {
                  best_z = z;
                  win_id = id;
                }
              }
              sampled_tok = win_id;
            } else {
              float ksum = 0.0f;
              for (int32_t i = 0; i < keep_k; ++i) ksum += s_top_v[i];
              float r = a.pre_u[s_n_samp] * ksum;
              sampled_tok = s_top_id[keep_k - 1];
              for (int32_t i = 0; i < keep_k; ++i) {
                r -= s_top_v[i];
                if (r <= 0.0f) {
                  sampled_tok = s_top_id[i];
                  break;
                }
              }
            }
          }
        }
      }
    }

    if (tid == 0u) {
      const int32_t ns = s_n_samp;
      s_emit[ns] = sampled_tok;
      s_n_samp = ns + 1;
      if (sampled_tok == a.eos_id || sampled_tok == a.eot_id) {
        s_fin_eos = 1;
        s_done = 1;
      } else if (ns + 1 >= max_acc) {
        s_done = 1;
      } else {
        int32_t child = -1;
        for (int32_t c = 1; c < n_nodes; ++c) {
          if (a.parent[c] == cur && a.token_ids[c] == sampled_tok) {
            child = c;
            break;
          }
        }
        if (child >= 0 && s_keep < kMuseMaxTreeNodes) {
          s_path[s_keep] = child;
          s_keep = s_keep + 1;
          s_n_acc = s_n_acc + 1;
          s_cur_node = child;
          s_last_node = child;
        } else {
          s_done = 1;
        }
      }
    }
    __syncthreads();
  }

  int32_t carry_cnt = 0;
  if (a.carry_top_k > 0 && s_fin_eos == 0 && n_nodes > 0 && a.id_stride <= 2048) {
    const int32_t abs_ln = a.row_offset + s_last_node;
    const int32_t cnt = muse_sv_clamp_i32(counts[abs_ln], 0, a.id_stride);
    const size_t row_off = static_cast<size_t>(abs_ln) * static_cast<size_t>(a.id_stride);
    const int32_t* r_ids = ids + row_off;
    const float* r_lg = logits + row_off;
    for (int32_t i = static_cast<int32_t>(tid); i < cnt; i += 256) {
      s_v[i] = r_lg[i];
      s_id[i] = r_ids[i];
    }
    if (tid == 0u) s_stop_sel = 0;
    __syncthreads();
    const int32_t ck_lim = (a.carry_top_k < kMuseTreeCarryTopK) ? a.carry_top_k : kMuseTreeCarryTopK;
    const int32_t ck = (ck_lim < cnt) ? ck_lim : cnt;
    for (int32_t rank = 0; rank < ck; ++rank) {
      float bv = neg_inf;
      int32_t bi = 0;
      int32_t bidx = 0;
      int32_t bhave = 0;
      for (int32_t i = static_cast<int32_t>(tid); i < cnt; i += 256) {
        const float v = s_v[i];
        const int32_t id = s_id[i];
        if (isfinite(v) && (bhave == 0 || muse_sv_better(v, id, bv, bi))) {
          bv = v;
          bi = id;
          bidx = i;
          bhave = 1;
        }
      }
      muse_sv_pick_best(bv, bi, bidx, bhave, s_rv, s_ri, s_rx, s_rh, tid, lane, sg);
      if (tid == 0u) {
        if (bhave == 0) {
          s_stop_sel = 1;
        } else {
          s_top_v[rank] = bv;
          s_top_id[rank] = bi;
          s_v[bidx] = qnan;
          carry_cnt = rank + 1;
        }
      }
      __syncthreads();
      if (s_stop_sel != 0) break;
    }
  }

  if (tid == 0u) {
    const int32_t keep = s_keep;
    const int32_t ns = s_n_samp;
    if (out_keep != nullptr) out_keep[0] = keep;
    if (out_path != nullptr) {
      for (int32_t i = 0; i < keep; ++i) out_path[i] = s_path[i];
    }
    if (out_summary != nullptr) {
      out_summary[0] = keep;
      out_summary[1] = s_n_acc;
      out_summary[2] = s_last_node;
      out_summary[3] = ns;
      out_summary[4] = s_fin_eos;
      out_summary[5] = carry_cnt;
      for (int32_t i = 0; i < kMuseMaxTreeNodes; ++i) {
        out_summary[6 + i] = (i < keep) ? s_path[i] : 0;
        out_summary[70 + i] = (i < ns) ? s_emit[i] : 0;
      }
      for (int32_t i = 0; i < kMuseTreeCarryTopK; ++i) {
        out_summary[134 + i] = (i < carry_cnt) ? s_top_id[i] : 0;
        out_summary[150 + i] = (i < carry_cnt) ? __float_as_int(s_top_v[i]) : 0;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// GPU-Resident DFlash-2 63/64-Node Best-First Tree Builder (Zero CPU Round-Trip).
// Uses DFlash-2 topk_vals/ids + optional BF16 CandidateSelector codebooks +
// optional Coupled Gumbel-Max noise to populate tok_buf, GraphMeta, row meta,
// and MuseTreeVerifyPlanDev directly in GPU memory.
// Grid: (C, 1, 1), Block: 256. Shared memory: ~17 KiB.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 1) k_muse_dflash2_build_tree(
    const kps::keel::muse_tree::MuseDFlash2TreeBuildArgs* __restrict__ args) {
  using kps::keel::muse_tree::kMuseMaxTreeNodes;
  using kps::keel::muse_tree::kMuseMaxSelectorTopK;
  using kps::keel::muse_tree::muse_keyed_gumbel_noise_f64;

#if defined(__CUDACC__)
  // 63 tree node expansions * 32 top-k edges = 2,016 <= 2,048 -> zero eviction scans!
  static constexpr int32_t kPoolCap = 2048;
#else
  static constexpr int32_t kPoolCap = 1024;
#endif
  __shared__ float    s_cand_sc[kPoolCap];
  __shared__ int32_t  s_cand_tok[kPoolCap];
  __shared__ int16_t  s_cand_parent[kPoolCap];
  __shared__ int16_t  s_cand_depth[kPoolCap];
  __shared__ int32_t  s_node_tok[kMuseMaxTreeNodes];
  __shared__ int32_t  s_node_parent[kMuseMaxTreeNodes];
  __shared__ int32_t  s_node_depth[kMuseMaxTreeNodes];
  __shared__ float    s_node_cum[kMuseMaxTreeNodes];
  __shared__ uint64_t s_node_mask[kMuseMaxTreeNodes];
  __shared__ float    s_gated[256];
  __shared__ float    s_wsum[8];
  __shared__ float    s_edge_sc[kMuseMaxSelectorTopK];
  __shared__ float    s_edge_lp[kMuseMaxSelectorTopK];
  __shared__ double   s_z[kMuseMaxSelectorTopK];
  __shared__ double   s_exp[kMuseMaxSelectorTopK];
  __shared__ double   s_gumbel[kMuseMaxSelectorTopK];
  __shared__ int32_t  s_edge_tok[kMuseMaxSelectorTopK];
  __shared__ int32_t  s_ord[kMuseMaxSelectorTopK];
  __shared__ uint32_t s_keep_mask;
  __shared__ int32_t  s_u_cnt;
  __shared__ float    s_max_s;
  __shared__ double   s_max_z;
  __shared__ float    s_rv[8];
  __shared__ int32_t  s_ri[8];
  __shared__ int32_t  s_rd[8];
  __shared__ int32_t  s_rp[8];
  __shared__ int32_t  s_rx[8];
  __shared__ int32_t  s_n_nodes;
  __shared__ int32_t  s_pool_cnt;
  __shared__ int32_t  s_exp_u;
  __shared__ int32_t  s_done;
  __shared__ int32_t  s_spine_rem;
  __shared__ int32_t  s_spine_idx;

  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & 31u;
  const uint32_t sg = tid >> 5u;

  const auto& a = args[blockIdx.x];
  const float* __restrict__ topk_vals = reinterpret_cast<const float*>(a.topk_vals);
  const int32_t* __restrict__ topk_ids = reinterpret_cast<const int32_t*>(a.topk_ids);
  const float* __restrict__ hproj = reinterpret_cast<const float*>(a.hproj);
  const uint16_t* __restrict__ pred_cb = reinterpret_cast<const uint16_t*>(a.pred_cb_bf16);
  const uint16_t* __restrict__ succ_cb = reinterpret_cast<const uint16_t*>(a.succ_cb_bf16);

  const int32_t max_nodes = muse_sv_clamp_i32(a.max_nodes, 1, kMuseMaxTreeNodes);
  const int32_t k_top = muse_sv_clamp_i32(a.k_top, 1, kMuseMaxSelectorTopK);
  const int32_t n_draft = muse_sv_clamp_i32(a.n_draft, 0, 15);
  const int32_t max_depth = (a.max_depth > 0 && a.max_depth < n_draft) ? a.max_depth : n_draft;
  const int32_t sel_rank = muse_sv_clamp_i32(a.sel_rank, 0, 256);
  const bool lt_additive = ((a.write_scalars & 4) != 0);
  const bool lt_skip_d0 = ((a.write_scalars & 8) != 0);
  const bool has_sel = (sel_rank > 0 && pred_cb != nullptr && succ_cb != nullptr &&
                        (hproj != nullptr || lt_additive));
  const bool use_coupled = (a.greedy == 0 && a.coupled_gumbel != 0 && a.temperature > 1e-6f);
  const bool do_nuc = use_coupled && kps::keel::muse_tree::muse_tree_should_filter_nucleus(a.top_p, a.min_p);
  const float inv_t = use_coupled ? (1.0f / a.temperature) : 1.0f;
  const float inv_sig = (a.edge_sigma > 1e-4f) ? (1.0f / a.edge_sigma) : 1.0f;
  const float lt_tau = kps::keel::muse_tree::muse_tree_effective_lt_tau(a.lt_tau);
  const float neg_inf = __int_as_float(0xff800000);

  if (tid == 0u) {
    s_node_tok[0] = a.anchor_tok;
    s_node_parent[0] = -1;
    s_node_depth[0] = 0;
    s_node_cum[0] = 0.0f;
    s_node_mask[0] = 1ull;
    s_n_nodes = 1;
    s_pool_cnt = 0;
    s_exp_u = 0;
    s_spine_rem = kps::keel::muse_tree::muse_tree_initial_spine_rem(
        (a.write_scalars & 2) != 0, max_nodes, max_depth, a.spine_max_depth);
    s_spine_idx = -1;
    s_done = (max_nodes <= 1 || max_depth <= 0) ? 1 : 0;
  }
  __syncthreads();

  while (s_done == 0) {
    const int32_t parent_u = s_exp_u;
    const int32_t d = s_node_depth[parent_u];
    const int32_t parent_tok = s_node_tok[parent_u];

    if (d < max_depth) {
      const int32_t d_row = a.draft_row_offset + d;
      const float* tv = topk_vals + static_cast<size_t>(d_row) * static_cast<size_t>(k_top);
      const int32_t* ti = topk_ids + static_cast<size_t>(d_row) * static_cast<size_t>(k_top);

      if (has_sel && ((!lt_additive && !lt_skip_d0) || d >= 1)) {
        if (static_cast<int32_t>(tid) < sel_rank && parent_tok >= 0 && parent_tok < a.vocab_size) {
          const float hp = (hproj != nullptr) ? hproj[static_cast<size_t>(d_row) * static_cast<size_t>(sel_rank) + tid] : 0.0f;
          const float prf = muse_bf16_to_f32_dev(pred_cb[static_cast<size_t>(parent_tok) * static_cast<size_t>(sel_rank) + tid]);
          s_gated[tid] = lt_additive ? (hp + prf) : (hp * prf);
        } else {
          s_gated[tid] = 0.0f;
        }
        __syncthreads();

        for (int32_t k = static_cast<int32_t>(sg); k < k_top; k += 8) {
          const int32_t cand = ti[k];
          float part = 0.0f;
          if (cand >= 0 && cand < a.vocab_size) {
            const uint16_t* sc_row = succ_cb + static_cast<size_t>(cand) * static_cast<size_t>(sel_rank);
#if defined(__CUDACC__)
            if (sel_rank == 256 && ((reinterpret_cast<uintptr_t>(sc_row) & 15u) == 0u)) {
              const uint4 raw = reinterpret_cast<const uint4*>(sc_row)[lane];
              const int32_t base_r = static_cast<int32_t>(lane) * 8;
              part = fmaf(s_gated[base_r + 0], muse_bf16_to_f32_dev(static_cast<uint16_t>(raw.x & 0xFFFFu)), part);
              part = fmaf(s_gated[base_r + 1], muse_bf16_to_f32_dev(static_cast<uint16_t>(raw.x >> 16u)), part);
              part = fmaf(s_gated[base_r + 2], muse_bf16_to_f32_dev(static_cast<uint16_t>(raw.y & 0xFFFFu)), part);
              part = fmaf(s_gated[base_r + 3], muse_bf16_to_f32_dev(static_cast<uint16_t>(raw.y >> 16u)), part);
              part = fmaf(s_gated[base_r + 4], muse_bf16_to_f32_dev(static_cast<uint16_t>(raw.z & 0xFFFFu)), part);
              part = fmaf(s_gated[base_r + 5], muse_bf16_to_f32_dev(static_cast<uint16_t>(raw.z >> 16u)), part);
              part = fmaf(s_gated[base_r + 6], muse_bf16_to_f32_dev(static_cast<uint16_t>(raw.w & 0xFFFFu)), part);
              part = fmaf(s_gated[base_r + 7], muse_bf16_to_f32_dev(static_cast<uint16_t>(raw.w >> 16u)), part);
            } else
#endif
            for (int32_t c = static_cast<int32_t>(lane); c < sel_rank; c += 32) {
              part = fmaf(s_gated[c], muse_bf16_to_f32_dev(sc_row[c]), part);
            }
          }
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            part += muse_sv_shfl_down_f32(part, off);
          }
          if (lane == 0u) {
            s_edge_tok[k] = cand;
            s_edge_sc[k] = lt_tau * tv[k] + part;
          }
        }
        __syncthreads();
      } else {
        if (static_cast<int32_t>(tid) < k_top) {
          s_edge_tok[tid] = ti[tid];
          s_edge_sc[tid] = tv[tid];
        }
        __syncthreads();
      }

      if (tid == 0u) {
        int32_t u_cnt = 0;
        for (int32_t k = 0; k < k_top; ++k) {
          const int32_t tok = s_edge_tok[k];
          const float sc = s_edge_sc[k];
          if (tok < 0 || tok >= a.vocab_size || !isfinite(sc)) continue;
          bool dup = false;
          for (int32_t j = 0; j < u_cnt; ++j) {
            if (s_edge_tok[j] == tok) {
              if (sc > s_edge_sc[j]) s_edge_sc[j] = sc;
              dup = true;
              break;
            }
          }
          if (!dup) {
            s_edge_tok[u_cnt] = tok;
            s_edge_sc[u_cnt] = sc;
            ++u_cnt;
          }
        }
        s_u_cnt = u_cnt;
        if (u_cnt > 0) {
          float max_s = s_edge_sc[0];
          for (int32_t i = 1; i < u_cnt; ++i) {
            if (s_edge_sc[i] > max_s) max_s = s_edge_sc[i];
          }
          s_max_s = max_s;
        }
      }
      __syncthreads();

      const int32_t u_cnt_par = s_u_cnt;
      if (u_cnt_par > 0) {
        if (static_cast<int32_t>(tid) < u_cnt_par) {
          s_exp[tid] = exp(static_cast<double>(s_edge_sc[tid] - s_max_s) * static_cast<double>(inv_t));
          if (use_coupled) {
            const int32_t next_pos = a.base_pos + d + 1;
            s_gumbel[tid] = muse_keyed_gumbel_noise_f64(a.gumbel_seed, next_pos, s_edge_tok[tid]);
          }
        }
        __syncthreads();

        if (tid == 0u) {
          double sum_e = 0.0;
          for (int32_t i = 0; i < u_cnt_par; ++i) sum_e += s_exp[i];
          const uint32_t keep_mask = do_nuc
              ? kps::keel::muse_tree::muse_tree_nucleus_keep_mask(
                    s_edge_sc, s_edge_tok, s_exp, sum_e, u_cnt_par, a.top_p, a.min_p, s_ord)
              : ((u_cnt_par >= 32) ? 0xFFFFFFFFu : ((1u << static_cast<uint32_t>(u_cnt_par)) - 1u));
          s_keep_mask = keep_mask;
          if (do_nuc) {
            sum_e = 0.0;
            for (int32_t i = 0; i < u_cnt_par; ++i) {
              if ((keep_mask & (1u << static_cast<uint32_t>(i))) != 0u) sum_e += s_exp[i];
            }
          }
          const double lse = static_cast<double>(s_max_s) * static_cast<double>(inv_t) +
                             log((sum_e > 1e-300) ? sum_e : 1e-300);
          if (use_coupled) {
            double max_z = -1e300;
            bool have_z = false;
            for (int32_t i = 0; i < u_cnt_par; ++i) {
              if ((keep_mask & (1u << static_cast<uint32_t>(i))) == 0u) continue;
              const double lq = static_cast<double>(s_edge_sc[i]) * static_cast<double>(inv_t) - lse;
              const double z = lq + s_gumbel[i];
              s_z[i] = z;
              if (!have_z || z > max_z) {
                max_z = z;
                have_z = true;
              }
            }
            s_max_z = max_z;
          } else {
            for (int32_t i = 0; i < u_cnt_par; ++i) {
              s_edge_lp[i] = static_cast<float>(
                  static_cast<double>(s_edge_sc[i]) * static_cast<double>(inv_t) - lse);
            }
          }
        }
        __syncthreads();

        if (use_coupled) {
          const uint32_t keep_mask = s_keep_mask;
          if (static_cast<int32_t>(tid) < u_cnt_par && ((keep_mask & (1u << tid)) != 0u)) {
            s_exp[tid] = exp((s_z[tid] - s_max_z) * static_cast<double>(inv_sig));
          }
          __syncthreads();
          if (tid == 0u) {
            double sum_z = 0.0;
            for (int32_t i = 0; i < u_cnt_par; ++i) {
              if ((keep_mask & (1u << static_cast<uint32_t>(i))) != 0u) sum_z += s_exp[i];
            }
            const double lse_z = s_max_z * static_cast<double>(inv_sig) +
                                 log((sum_z > 1e-300) ? sum_z : 1e-300);
            for (int32_t i = 0; i < u_cnt_par; ++i) {
              if ((keep_mask & (1u << static_cast<uint32_t>(i))) != 0u) {
                s_edge_lp[i] = static_cast<float>(s_z[i] * static_cast<double>(inv_sig) - lse_z);
              }
            }
          }
        }
      }

      if (tid == 0u) {
        const int32_t u_cnt = s_u_cnt;
        if (u_cnt > 0) {
          const uint32_t keep_mask = s_keep_mask;
          const float base_cum = s_node_cum[parent_u];
          int32_t best_edge_pool = -1;
          float best_edge_lp = neg_inf;
          int32_t best_edge_tok = 0;
          for (int32_t i = 0; i < u_cnt; ++i) {
            if ((keep_mask & (1u << static_cast<uint32_t>(i))) == 0u) continue;
            const float lp = s_edge_lp[i];
            const int32_t tok = s_edge_tok[i];
            const float cum = base_cum + lp;
            int32_t placed = -1;
            if (s_pool_cnt < kPoolCap) {
              placed = s_pool_cnt++;
              s_cand_sc[placed] = cum;
              s_cand_tok[placed] = tok;
              s_cand_parent[placed] = static_cast<int16_t>(parent_u);
              s_cand_depth[placed] = static_cast<int16_t>(d + 1);
            } else {
              int32_t worst_i = 0;
              float worst_v = s_cand_sc[0];
              for (int32_t j = 1; j < kPoolCap; ++j) {
                if (s_cand_sc[j] < worst_v) {
                  worst_v = s_cand_sc[j];
                  worst_i = j;
                }
              }
              if (cum > worst_v) {
                placed = worst_i;
                s_cand_sc[worst_i] = cum;
                s_cand_tok[worst_i] = tok;
                s_cand_parent[worst_i] = static_cast<int16_t>(parent_u);
                s_cand_depth[worst_i] = static_cast<int16_t>(d + 1);
              }
            }
            if (s_spine_rem > 0 && placed >= 0 &&
                (best_edge_pool < 0 || lp > best_edge_lp || (lp == best_edge_lp && tok < best_edge_tok))) {
              best_edge_pool = placed;
              best_edge_lp = lp;
              best_edge_tok = tok;
            }
          }
          if (s_spine_rem > 0) {
            if (kps::keel::muse_tree::muse_tree_spine_gate_stops(
                    base_cum, best_edge_lp, best_edge_pool, a.spine_min_cum_logp)) {
              s_spine_rem = 0;
              s_spine_idx = -1;
            } else {
              s_spine_idx = best_edge_pool;
            }
          }
        } else if (s_spine_rem > 0) {
          s_spine_idx = -1;
        }
      }
      __syncthreads();
    } else if (tid == 0u) {
      s_spine_idx = -1;
    }

    // Parallel pick best candidate from frontier pool with exact tie-break
    // (higher cum_score, shallower depth, lower parent_node, lower token_id).
    const int32_t pc = s_pool_cnt;
    float bv = neg_inf;
    int32_t bi = 0;
    int32_t bd = 0;
    int32_t bp = 0;
    int32_t bidx = -1;
    for (int32_t i = static_cast<int32_t>(tid); i < pc; i += 256) {
      const float cv = s_cand_sc[i];
      if (!isfinite(cv)) continue;
      const int32_t ci = s_cand_tok[i];
      const int32_t cd = static_cast<int32_t>(s_cand_depth[i]);
      const int32_t cp = static_cast<int32_t>(s_cand_parent[i]);
      const bool take = (bidx < 0) ||
                        (cv > bv) ||
                        (cv == bv && cd < bd) ||
                        (cv == bv && cd == bd && cp < bp) ||
                        (cv == bv && cd == bd && cp == bp && ci < bi);
      if (take) {
        bv = cv; bi = ci; bd = cd; bp = cp; bidx = i;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = muse_sv_shfl_down_f32(bv, off);
      const int32_t oi = muse_sv_shfl_down_i32(bi, off);
      const int32_t od = muse_sv_shfl_down_i32(bd, off);
      const int32_t op = muse_sv_shfl_down_i32(bp, off);
      const int32_t ox = muse_sv_shfl_down_i32(bidx, off);
      const bool take = (ox >= 0) && (
          (bidx < 0) ||
          (ov > bv) ||
          (ov == bv && od < bd) ||
          (ov == bv && od == bd && op < bp) ||
          (ov == bv && od == bd && op == bp && oi < bi));
      if (take) {
        bv = ov; bi = oi; bd = od; bp = op; bidx = ox;
      }
    }
    if (lane == 0u) {
      s_rv[sg] = bv; s_ri[sg] = bi; s_rd[sg] = bd; s_rp[sg] = bp; s_rx[sg] = bidx;
    }
    __syncthreads();
    if (tid == 0u) {
      int32_t best_x = -1;
      float best_v = neg_inf;
      int32_t best_i = 0, best_d = 0, best_p = 0;
      for (uint32_t w = 0u; w < 8u; ++w) {
        const int32_t ox = s_rx[w];
        if (ox < 0) continue;
        const float ov = s_rv[w];
        const int32_t oi = s_ri[w], od = s_rd[w], op = s_rp[w];
        const bool take = (best_x < 0) ||
                          (ov > best_v) ||
                          (ov == best_v && od < best_d) ||
                          (ov == best_v && od == best_d && op < best_p) ||
                          (ov == best_v && od == best_d && op == best_p && oi < best_i);
        if (take) {
          best_v = ov; best_i = oi; best_d = od; best_p = op; best_x = ox;
        }
      }
      if (s_spine_rem > 0 && s_spine_idx >= 0 && s_spine_idx < s_pool_cnt) {
        best_x = s_spine_idx;
        best_v = s_cand_sc[best_x];
        best_i = s_cand_tok[best_x];
        best_d = static_cast<int32_t>(s_cand_depth[best_x]);
        best_p = static_cast<int32_t>(s_cand_parent[best_x]);
        s_spine_rem = s_spine_rem - 1;
        s_spine_idx = -1;
      } else if (s_spine_rem > 0) {
        s_spine_rem = 0;
        s_spine_idx = -1;
      }
      if (best_x < 0) {
        s_done = 1;
      } else {
        const int32_t u = s_n_nodes;
        s_node_tok[u] = best_i;
        s_node_parent[u] = best_p;
        s_node_depth[u] = best_d;
        s_node_cum[u] = best_v;
        s_node_mask[u] = s_node_mask[best_p] | (1ull << static_cast<uint32_t>(u));
        s_n_nodes = u + 1;
        s_exp_u = u;
        const int32_t last = s_pool_cnt - 1;
        if (best_x < last) {
          s_cand_sc[best_x] = s_cand_sc[last];
          s_cand_tok[best_x] = s_cand_tok[last];
          s_cand_parent[best_x] = s_cand_parent[last];
          s_cand_depth[best_x] = s_cand_depth[last];
        }
        s_pool_cnt = last;
        if (u + 1 >= max_nodes) s_done = 1;
      }
    }
    __syncthreads();
  }

  // Write GraphMeta, target token IDs, row metadata, and verify plan directly in GPU memory!
  const int32_t n_nodes = s_n_nodes;
  const int32_t slot_rows = (a.slot_rows > n_nodes) ? a.slot_rows : n_nodes;
  int32_t* __restrict__ out_tok = reinterpret_cast<int32_t*>(a.out_tok_ids);
  int32_t* __restrict__ out_rope = reinterpret_cast<int32_t*>(a.out_rope_pos);
  int32_t* __restrict__ out_kv = reinterpret_cast<int32_t*>(a.out_kv_write_pos);
  uint64_t* __restrict__ out_mask = reinterpret_cast<uint64_t*>(a.out_ancestry);
  int32_t* __restrict__ out_rbp = reinterpret_cast<int32_t*>(a.out_row_base_pos);
  int32_t* __restrict__ out_rto = reinterpret_cast<int32_t*>(a.out_row_tail_off);
  int32_t* __restrict__ out_rtl = reinterpret_cast<int32_t*>(a.out_row_tail_len);
  auto* __restrict__ vp = reinterpret_cast<kps::keel::muse_tree::MuseTreeVerifyPlanDev*>(a.out_verify_plan);

  for (int32_t r = static_cast<int32_t>(tid); r < slot_rows; r += 256) {
    const int32_t dst = a.row_offset + r;
    const bool live = (r < n_nodes);
    const int32_t tok = live ? s_node_tok[r] : a.anchor_tok;
    const int32_t lp = live ? (a.base_pos + s_node_depth[r]) : a.base_pos;
    if (out_tok) out_tok[dst] = tok;
    if (out_rope) out_rope[dst] = lp;
    if (out_kv) out_kv[dst] = a.base_pos + r;
    if (out_mask) out_mask[dst] = live ? s_node_mask[r] : 1ull;
    if (out_rbp) out_rbp[dst] = a.base_pos;
    if (out_rto) out_rto[dst] = a.row_offset;
    if (out_rtl) out_rtl[dst] = n_nodes;
    if (vp != nullptr && live) {
      vp->parent[r] = s_node_parent[r];
      vp->token_ids[r] = tok;
      vp->logical_pos[r] = lp;
    }
  }
  if (tid == 0u) {
    int32_t max_d = 0;
    for (int32_t r = 0; r < n_nodes; ++r) {
      if (s_node_depth[r] > max_d) max_d = s_node_depth[r];
    }
    if (vp != nullptr) vp->n_nodes = n_nodes;
    if (a.out_gm_n_splits != 0ull) {
      *reinterpret_cast<int32_t*>(a.out_gm_n_splits) = a.verify_n_splits;
    }
    if ((a.write_scalars & 1) != 0) {
      if (a.out_gm_base_pos != 0ull) *reinterpret_cast<int32_t*>(a.out_gm_base_pos) = a.base_pos;
      if (a.out_gm_seq_len != 0ull) *reinterpret_cast<int32_t*>(a.out_gm_seq_len) = a.base_pos + max_d + 1;
    }
    if (a.out_force_ids != 0ull && a.out_n_force != 0ull) {
      int32_t* fi = reinterpret_cast<int32_t*>(a.out_force_ids);
      int32_t nf = 0;
      for (int32_t r = 0; r < n_nodes; ++r) {
        const int32_t tok = s_node_tok[r];
        if (tok < 0 || tok >= a.vocab_size) continue;
        bool seen = false;
        for (int32_t j = 0; j < nf; ++j) {
          if (fi[j] == tok) { seen = true; break; }
        }
        if (!seen) fi[nf++] = tok;
      }
      *reinterpret_cast<int32_t*>(a.out_n_force) = nf;
    }
  }
}

// Tiny single-block dedup of up to 64 token IDs into 2-bit shortlist force_ids.
// Grid: (1, 1, 1), Block: 32.
extern "C" __global__ void __launch_bounds__(32) k_muse_dedup_force_ids(
    const int32_t* __restrict__ in_ids,
    int32_t n_in,
    int32_t vocab_size,
    int32_t max_out,
    int32_t* __restrict__ out_ids,
    int32_t* __restrict__ out_n) {
  if (threadIdx.x != 0u) return;
  int32_t nf = 0;
  for (int32_t i = 0; i < n_in && nf < max_out; ++i) {
    const int32_t tok = in_ids[i];
    if (tok < 0 || tok >= vocab_size) continue;
    bool seen = false;
    for (int32_t j = 0; j < nf; ++j) {
      if (out_ids[j] == tok) { seen = true; break; }
    }
    if (!seen) out_ids[nf++] = tok;
  }
  out_n[0] = nf;
}

// Sparse-shortlist top-K selector (Grid=(M,1,1), Block=256).
// Picks exact descending top-K (smallest-id tie-break) from sl_out_{ids,logits,counts}
// directly into DFlash-2 topk_vals/topk_ids at [dst_row_off + m, K].
extern "C" __global__ void __launch_bounds__(256) k_muse_topk_sparse_f32(
    const int32_t* __restrict__ in_ids,
    const float* __restrict__ in_logits,
    const int32_t* __restrict__ in_counts,
    int32_t id_stride,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    int32_t M,
    int32_t dst_row_off,
    int32_t K) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M || id_stride <= 0 || id_stride > 2048 || K <= 0) return;

  __shared__ float   s_v[2048];
  __shared__ int32_t s_id[2048];
  __shared__ float   s_rv[8];
  __shared__ int32_t s_ri[8];
  __shared__ int32_t s_rx[8];
  __shared__ int32_t s_rh[8];

  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & 31u;
  const uint32_t sg = tid >> 5u;
  const float neg_inf = __int_as_float(0xff800000);
  const float qnan = __int_as_float(0x7fc00000);

  const int32_t cnt = muse_sv_clamp_i32(in_counts[m], 0, id_stride);
  const size_t src_off = static_cast<size_t>(m) * static_cast<size_t>(id_stride);
  for (int32_t i = static_cast<int32_t>(tid); i < cnt; i += 256) {
    s_v[i] = in_logits[src_off + i];
    s_id[i] = in_ids[src_off + i];
  }
  __syncthreads();

  float* ov = out_vals + static_cast<size_t>(dst_row_off + m) * static_cast<size_t>(K);
  int32_t* oi = out_ids + static_cast<size_t>(dst_row_off + m) * static_cast<size_t>(K);
  const int32_t k_lim = (K < cnt) ? K : cnt;
  for (int32_t r = 0; r < k_lim; ++r) {
    float bv = neg_inf;
    int32_t bi = 0;
    int32_t bidx = 0;
    int32_t bhave = 0;
    for (int32_t i = static_cast<int32_t>(tid); i < cnt; i += 256) {
      const float v = s_v[i];
      const int32_t id = s_id[i];
      if (isfinite(v) && (bhave == 0 || muse_sv_better(v, id, bv, bi))) {
        bv = v; bi = id; bidx = i; bhave = 1;
      }
    }
    muse_sv_pick_best(bv, bi, bidx, bhave, s_rv, s_ri, s_rx, s_rh, tid, lane, sg);
    if (tid == 0u) {
      if (bhave != 0) {
        ov[r] = bv;
        oi[r] = bi;
        s_v[bidx] = qnan;
      } else {
        ov[r] = neg_inf;
        oi[r] = 0;
      }
    }
    __syncthreads();
  }
  if (tid == 0u) {
    for (int32_t r = k_lim; r < K; ++r) {
      ov[r] = neg_inf;
      oi[r] = 0;
    }
  }
}

// Packs only active DFlash-2 draft rows [b*B_blk + 1 .. b*B_blk + eff_draft]
// tightly into [0 .. C*eff_draft - 1] so lm_head/hproj/topk skip dead rows.
// Grid: ((D + 255) / 256, C * eff_draft, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_dflash2_pack_lm_rows(
    const float* __restrict__ src_f32,
    const uint16_t* __restrict__ src_f16,
    const uint16_t* __restrict__ src_bf16,
    const int8_t* __restrict__ src_qs,
    const float* __restrict__ src_qd,
    float* __restrict__ dst_f32,
    uint16_t* __restrict__ dst_f16,
    uint16_t* __restrict__ dst_bf16,
    int8_t* __restrict__ dst_qs,
    float* __restrict__ dst_qd,
    int32_t B_blk,
    int32_t eff_draft,
    int32_t D) {
  const int32_t row_out = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t b = row_out / eff_draft;
  const int32_t d = row_out - b * eff_draft;
  const int32_t row_in = b * B_blk + 1 + d;
  if (c < D) {
    const size_t si = static_cast<size_t>(row_in) * static_cast<size_t>(D) + c;
    const size_t di = static_cast<size_t>(row_out) * static_cast<size_t>(D) + c;
    dst_f32[di] = src_f32[si];
    dst_f16[di] = src_f16[si];
    dst_bf16[di] = src_bf16[si];
    dst_qs[di] = src_qs[si];
  }
  const int32_t nb = D >> 5;
  if (c < nb) {
    dst_qd[static_cast<size_t>(row_out) * nb + c] = src_qd[static_cast<size_t>(row_in) * nb + c];
  }
}

// ---------------------------------------------------------------------------
// SoloSpec-AR v2 Full-Vocab Softcapped log_q Top-K + d2t Remap.
// Streaming 3-pass selection (< 256 B LDS) works cleanly for any V_d.
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_ssar_topk_d2t(
    float* __restrict__ raw_logits,
    const int32_t* __restrict__ d2t,  // nullable (identity when null)
    float* __restrict__ out_log_q,
    int32_t* __restrict__ out_ids,
    int32_t M,
    int32_t V_d,
    int32_t dst_row_off,
    int32_t k_top,
    float output_multiplier,
    float softcap) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M || V_d <= 0 || k_top <= 0) return;

  __shared__ float   s_rv[8];
  __shared__ int32_t s_ri[8];
  __shared__ int32_t s_rx[8];
  __shared__ int32_t s_rh[8];
  __shared__ double  s_rd[8];
  __shared__ float   s_max_z;
  __shared__ double  s_lse;
  __shared__ float   s_prev_v;
  __shared__ int32_t s_prev_id;
  __shared__ int32_t s_prev_have;

  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & 31u;
  const uint32_t sg = tid >> 5u;
  const float neg_inf = __int_as_float(0xff800000);
  float* row = raw_logits + static_cast<size_t>(m) * static_cast<size_t>(V_d);

  // Pass 1: apply output_multiplier + softcap once in-place and reduce exact max_z.
  float lmax = neg_inf;
  for (int32_t i = static_cast<int32_t>(tid); i < V_d; i += 256) {
    const float scaled = row[i] * output_multiplier;
    const float z = (softcap > 0.0f) ? (softcap * tanhf(scaled / softcap)) : scaled;
    row[i] = z;
    if (isfinite(z) && z > lmax) lmax = z;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = muse_sv_shfl_down_f32(lmax, off);
    if (ov > lmax) lmax = ov;
  }
  if (lane == 0u) s_rv[sg] = lmax;
  __syncthreads();
  if (tid == 0u) {
    float gmax = s_rv[0];
    for (uint32_t w = 1u; w < 8u; ++w) {
      if (s_rv[w] > gmax) gmax = s_rv[w];
    }
    s_max_z = gmax;
  }
  __syncthreads();

  // Pass 2: exact double-precision logsumexp over full draft vocab.
  const float gmax = s_max_z;
  double lsum = 0.0;
  for (int32_t i = static_cast<int32_t>(tid); i < V_d; i += 256) {
    const float z = row[i];
    if (isfinite(z)) lsum += exp(static_cast<double>(z - gmax));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lsum += muse_sv_shfl_down_f64(lsum, off);
  }
  if (lane == 0u) s_rd[sg] = lsum;
  __syncthreads();
  if (tid == 0u) {
    double gsum = 0.0;
    for (uint32_t w = 0u; w < 8u; ++w) gsum += s_rd[w];
    s_lse = static_cast<double>(gmax) + log((gsum > 1e-300) ? gsum : 1e-300);
    s_prev_v = neg_inf;
    s_prev_id = 0;
    s_prev_have = 0;
  }
  __syncthreads();

  // Pass 3: deterministic cursor-based top-K extraction with d2t remap.
  const double lse = s_lse;
  const int32_t k_lim = (k_top < V_d) ? k_top : V_d;
  float* ov = out_log_q + static_cast<size_t>(dst_row_off + m) * static_cast<size_t>(k_top);
  int32_t* oi = out_ids + static_cast<size_t>(dst_row_off + m) * static_cast<size_t>(k_top);
  for (int32_t r = 0; r < k_lim; ++r) {
    const int32_t has_prev = s_prev_have;
    const float pv = s_prev_v;
    const int32_t pid = s_prev_id;
    float bv = neg_inf;
    int32_t bi = 0;
    int32_t bidx = 0;
    int32_t bhave = 0;
    for (int32_t i = static_cast<int32_t>(tid); i < V_d; i += 256) {
      const float z = row[i];
      if (!isfinite(z)) continue;
      const float lq = static_cast<float>(static_cast<double>(z) - lse);
      const int32_t gid = d2t ? d2t[i] : i;
      if (has_prev != 0 && !muse_sv_better(pv, pid, lq, gid)) continue;
      if (bhave == 0 || muse_sv_better(lq, gid, bv, bi)) {
        bv = lq;
        bi = gid;
        bidx = i;
        bhave = 1;
      }
    }
    muse_sv_pick_best(bv, bi, bidx, bhave, s_rv, s_ri, s_rx, s_rh, tid, lane, sg);
    if (tid == 0u) {
      if (bhave != 0) {
        ov[r] = bv;
        oi[r] = bi;
        s_prev_v = bv;
        s_prev_id = bi;
        s_prev_have = 1;
      } else {
        ov[r] = neg_inf;
        oi[r] = 0;
        s_prev_have = 0;
      }
    }
    __syncthreads();
  }
  if (tid == 0u) {
    for (int32_t r = k_lim; r < k_top; ++r) {
      ov[r] = neg_inf;
      oi[r] = 0;
    }
  }
}

// ---------------------------------------------------------------------------
// GPU-Resident SoloSpec-AR Autoregressive Tree Expansion Step (Zero Host Sync).
// Expands active depth-d parent rows via Coupled Gumbel-Max (keyed only by
// (seed, base_pos+d+1, v)), updates ancestry_mask64, rope_pos, kv_write_pos,
// MuseTreeVerifyPlanDev, gathers winning parent h_draft rows for d+1, and
// triggers V=16 early stop when max cumulative branch prob < early_stop_thresh.
// Grid: (C, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 1) k_muse_ar_tree_expand_step(
    const kps::keel::muse_tree::MuseArTreeExpandArgs* __restrict__ args) {
  using kps::keel::muse_tree::kMuseMaxSelectorTopK;
  using kps::keel::muse_tree::kMuseMaxTreeNodes;
  using kps::keel::muse_tree::kMuseArMaxWidthPerStream;
  using kps::keel::muse_tree::muse_keyed_gumbel_noise_f64;

  static constexpr int32_t kPoolMax = kMuseArMaxWidthPerStream * kMuseMaxSelectorTopK;  // 512
  __shared__ float    s_pool_sc[kPoolMax];
  __shared__ float    s_pool_lq[kPoolMax];
  __shared__ int16_t  s_pool_ps[kPoolMax];
  __shared__ int16_t  s_pool_pn[kPoolMax];
  __shared__ int32_t  s_pool_tok[kPoolMax];
  __shared__ uint8_t  s_pool_used[kPoolMax];
  __shared__ int32_t  s_win_ps[kMuseArMaxWidthPerStream];
  __shared__ float    s_edge_sc[kMuseMaxSelectorTopK];
  __shared__ int32_t  s_edge_tok[kMuseMaxSelectorTopK];
  __shared__ int32_t  s_ord[kMuseMaxSelectorTopK];
  __shared__ double   s_exp_t[kMuseMaxSelectorTopK];
  __shared__ double   s_exp_1[kMuseMaxSelectorTopK];
  __shared__ double   s_z[kMuseMaxSelectorTopK];
  __shared__ int32_t  s_eff_expand;
  __shared__ int32_t  s_cur_n;
  __shared__ int32_t  s_early;
  __shared__ int32_t  s_skip;

  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const auto& a = args[blockIdx.x];
  auto* __restrict__ st = reinterpret_cast<kps::keel::muse_tree::MuseArTreeStateDev*>(a.state) + blockIdx.x;

  if (tid == 0u) {
    s_skip = 0;
    s_early = 0;
    if (a.depth == 0) {
      st->n_nodes = 1;
      st->early_stopped = 0;
      st->active_count = 1;
      for (int32_t r = 0; r < kMuseArMaxWidthPerStream; ++r) st->row_tail_len[r] = 1;
      st->active_node_ids[0] = 0;
      st->active_cum_score[0] = 0.0f;
      st->active_cum_log_q[0] = 0.0f;
      st->node_parent[0] = -1;
      st->node_tok[0] = a.anchor_tok;
      st->node_depth[0] = 0;
      st->node_mask[0] = 1ull;
      if (a.out_early_stop_v16 != 0ull) {
        *reinterpret_cast<int32_t*>(a.out_early_stop_v16) = 0;
      }
    } else if (st->early_stopped != 0) {
      s_skip = 1;
      s_eff_expand = 0;
      const int32_t next_rope = a.base_pos + a.depth + 1;
      const int32_t dummy_kv = a.base_pos + a.kv_pos_bias + a.max_nodes;
      int32_t* __restrict__ next_toks = reinterpret_cast<int32_t*>(a.out_next_tokens);
      int32_t* __restrict__ next_rope_p = reinterpret_cast<int32_t*>(a.out_next_rope_pos);
      int32_t* __restrict__ next_kv_p = reinterpret_cast<int32_t*>(a.out_next_kv_pos);
      uint64_t* __restrict__ next_mask_p = reinterpret_cast<uint64_t*>(a.out_next_ancestry);
      for (int32_t j = 0; j < a.n_expand; ++j) {
        if (next_toks) next_toks[a.next_row_off + j] = a.anchor_tok;
        if (next_rope_p) next_rope_p[a.next_row_off + j] = next_rope;
        if (next_kv_p) next_kv_p[a.next_row_off + j] = dummy_kv;
        if (next_mask_p) next_mask_p[a.next_row_off + j] = 1ull;
      }
    }
    if (s_skip == 0) {
      const int32_t cur_n = st->n_nodes;
      const int32_t m_in = (a.m_in < st->active_count) ? a.m_in : st->active_count;
      const int32_t k_top = muse_sv_clamp_i32(a.k_top, 1, kMuseMaxSelectorTopK);
      const bool raw_logit_in =
          (a.write_verify_meta & kps::keel::muse_tree::kArExpandInputsRawLogits) != 0;
      const bool use_coupled = (a.greedy == 0 && a.coupled_gumbel != 0 && a.temperature > 1e-6f);
      const bool do_nuc = use_coupled &&
                          kps::keel::muse_tree::muse_tree_should_filter_nucleus(a.top_p, a.min_p);
      const float inv_t = use_coupled ? (1.0f / a.temperature) : 1.0f;
      const float inv_sig = (a.edge_sigma > 1e-4f) ? (1.0f / a.edge_sigma) : 1.0f;
      const float* __restrict__ topk_lq = reinterpret_cast<const float*>(a.topk_log_q);
      const int32_t* __restrict__ topk_id = reinterpret_cast<const int32_t*>(a.topk_ids);

      int32_t pool_cnt = 0;
      for (int32_t ps = 0; ps < m_in; ++ps) {
        const int32_t row = a.in_row_off + ps;
        const float* lq_row = topk_lq + static_cast<size_t>(row) * static_cast<size_t>(k_top);
        const int32_t* id_row = topk_id + static_cast<size_t>(row) * static_cast<size_t>(k_top);
        int32_t u_cnt = 0;
        for (int32_t k = 0; k < k_top; ++k) {
          const int32_t tok = id_row[k];
          const float sc = lq_row[k];
          if (tok < 0 || tok >= a.vocab_size || !isfinite(sc)) continue;
          bool dup = false;
          for (int32_t j = 0; j < u_cnt; ++j) {
            if (s_edge_tok[j] == tok) {
              if (sc > s_edge_sc[j]) s_edge_sc[j] = sc;
              dup = true;
              break;
            }
          }
          if (!dup) {
            s_edge_tok[u_cnt] = tok;
            s_edge_sc[u_cnt] = sc;
            ++u_cnt;
          }
        }
        if (u_cnt == 0) continue;
        float max_s = s_edge_sc[0];
        for (int32_t i = 1; i < u_cnt; ++i) {
          if (s_edge_sc[i] > max_s) max_s = s_edge_sc[i];
        }
        double sum_e = 0.0;
        double sum_1 = 0.0;
        for (int32_t i = 0; i < u_cnt; ++i) {
          const double dt = static_cast<double>(s_edge_sc[i] - max_s);
          s_exp_t[i] = exp(dt * static_cast<double>(inv_t));
          s_exp_1[i] = exp(dt);
          sum_e += s_exp_t[i];
          sum_1 += s_exp_1[i];
        }
        const uint32_t keep_mask = do_nuc
            ? kps::keel::muse_tree::muse_tree_nucleus_keep_mask(
                  s_edge_sc, s_edge_tok, s_exp_t, sum_e, u_cnt, a.top_p, a.min_p, s_ord)
            : ((u_cnt >= 32) ? 0xFFFFFFFFu : ((1u << static_cast<uint32_t>(u_cnt)) - 1u));
        if (do_nuc) {
          sum_e = 0.0;
          for (int32_t i = 0; i < u_cnt; ++i) {
            if ((keep_mask & (1u << static_cast<uint32_t>(i))) != 0u) sum_e += s_exp_t[i];
          }
        }
        const double lse_t = static_cast<double>(max_s) * static_cast<double>(inv_t) +
                             log((sum_e > 1e-300) ? sum_e : 1e-300);
        const double lse_1 = static_cast<double>(max_s) + log((sum_1 > 1e-300) ? sum_1 : 1e-300);
        const double log_mass = raw_logit_in
            ? 0.0
            : ((lse_1 < -70.0) ? -70.0 : ((lse_1 > 0.0) ? 0.0 : lse_1));
        double max_z = -1e300;
        if (use_coupled) {
          const int32_t next_pos = a.base_pos + a.depth + 1;
          for (int32_t i = 0; i < u_cnt; ++i) {
            if ((keep_mask & (1u << static_cast<uint32_t>(i))) == 0u) continue;
            const double lq = static_cast<double>(s_edge_sc[i]) * static_cast<double>(inv_t) - lse_t;
            const double z = lq + muse_keyed_gumbel_noise_f64(a.gumbel_seed, next_pos, s_edge_tok[i]);
            s_z[i] = z;
            if (z > max_z) max_z = z;
          }
        }
        double sum_z = 0.0;
        if (use_coupled) {
          for (int32_t i = 0; i < u_cnt; ++i) {
            if ((keep_mask & (1u << static_cast<uint32_t>(i))) != 0u) {
              sum_z += exp((s_z[i] - max_z) * static_cast<double>(inv_sig));
            }
          }
        }
        const double lse_z = max_z * static_cast<double>(inv_sig) +
                             log((sum_z > 1e-300) ? sum_z : 1e-300);
        for (int32_t i = 0; i < u_cnt && pool_cnt < kPoolMax; ++i) {
          if ((keep_mask & (1u << static_cast<uint32_t>(i))) == 0u) continue;
          const float true_lq = raw_logit_in
              ? static_cast<float>(static_cast<double>(s_edge_sc[i]) - lse_1)
              : s_edge_sc[i];
          const float edge_lp = use_coupled
              ? static_cast<float>(s_z[i] * static_cast<double>(inv_sig) - lse_z + log_mass)
              : true_lq;
          s_pool_sc[pool_cnt] = st->active_cum_score[ps] + edge_lp;
          s_pool_lq[pool_cnt] = st->active_cum_log_q[ps] + true_lq;
          s_pool_ps[pool_cnt] = static_cast<int16_t>(ps);
          s_pool_pn[pool_cnt] = static_cast<int16_t>(st->active_node_ids[ps]);
          s_pool_tok[pool_cnt] = s_edge_tok[i];
          s_pool_used[pool_cnt] = 0u;
          ++pool_cnt;
        }
      }

      int32_t eff_expand = a.n_expand;
      if (a.max_nodes - cur_n < eff_expand) eff_expand = a.max_nodes - cur_n;
      if (pool_cnt < eff_expand) eff_expand = pool_cnt;
      if (eff_expand < 0) eff_expand = 0;

      if (a.early_stop_depth >= 0 && a.depth == a.early_stop_depth &&
          a.early_stop_thresh > 0.0f && a.max_nodes > 16) {
        float max_cum_lq = -1e30f;
        for (int32_t i = 0; i < pool_cnt; ++i) {
          if (s_pool_lq[i] > max_cum_lq) max_cum_lq = s_pool_lq[i];
        }
        if (pool_cnt == 0 || expf(max_cum_lq) < a.early_stop_thresh) {
          st->early_stopped = 1;
          s_early = 1;
          const int32_t cap16 = (16 - cur_n > 0) ? (16 - cur_n) : 0;
          if (eff_expand > cap16) eff_expand = cap16;
        }
      }

      const int32_t next_rope = a.base_pos + a.depth + 1;
      int32_t* __restrict__ next_toks = reinterpret_cast<int32_t*>(a.out_next_tokens);
      int32_t* __restrict__ next_rope_p = reinterpret_cast<int32_t*>(a.out_next_rope_pos);
      int32_t* __restrict__ next_kv_p = reinterpret_cast<int32_t*>(a.out_next_kv_pos);
      uint64_t* __restrict__ next_mask_p = reinterpret_cast<uint64_t*>(a.out_next_ancestry);

      for (int32_t j = 0; j < eff_expand; ++j) {
        int32_t best = -1;
        for (int32_t i = 0; i < pool_cnt; ++i) {
          if (s_pool_used[i] != 0u) continue;
          const bool take = (best < 0) ||
              (s_pool_sc[i] > s_pool_sc[best]) ||
              (s_pool_sc[i] == s_pool_sc[best] && s_pool_pn[i] < s_pool_pn[best]) ||
              (s_pool_sc[i] == s_pool_sc[best] && s_pool_pn[i] == s_pool_pn[best] &&
               s_pool_tok[i] < s_pool_tok[best]);
          if (take) best = i;
        }
        s_pool_used[best] = 1u;
        const int32_t u = cur_n + j;
        const int32_t ps = static_cast<int32_t>(s_pool_ps[best]);
        const int32_t pn = static_cast<int32_t>(s_pool_pn[best]);
        const int32_t tok = s_pool_tok[best];
        const uint64_t mask = st->node_mask[pn] | (1ull << static_cast<uint32_t>(u));
        st->node_parent[u] = pn;
        st->node_tok[u] = tok;
        st->node_depth[u] = a.depth + 1;
        st->node_mask[u] = mask;
        st->active_node_ids[j] = u;
        st->active_cum_score[j] = s_pool_sc[best];
        st->active_cum_log_q[j] = s_pool_lq[best];
        s_win_ps[j] = ps;
        if (next_toks) next_toks[a.next_row_off + j] = tok;
        if (next_rope_p) next_rope_p[a.next_row_off + j] = next_rope;
        if (next_kv_p) next_kv_p[a.next_row_off + j] = a.base_pos + a.kv_pos_bias + u;
        if (next_mask_p) next_mask_p[a.next_row_off + j] = mask;
      }
      const int32_t dummy_kv = a.base_pos + a.kv_pos_bias + a.max_nodes;
      for (int32_t j = eff_expand; j < a.n_expand; ++j) {
        if (next_toks) next_toks[a.next_row_off + j] = a.anchor_tok;
        if (next_rope_p) next_rope_p[a.next_row_off + j] = next_rope;
        if (next_kv_p) next_kv_p[a.next_row_off + j] = dummy_kv;
        if (next_mask_p) next_mask_p[a.next_row_off + j] = 1ull;
      }
      const int32_t new_n = (s_early != 0 && cur_n + eff_expand > 16) ? 16 : (cur_n + eff_expand);
      if (s_early != 0 && a.out_early_stop_v16 != 0ull) {
        *reinterpret_cast<int32_t*>(a.out_early_stop_v16) = new_n;
      }
      st->active_count = eff_expand;
      st->n_nodes = new_n;
      for (int32_t r = 0; r < kMuseArMaxWidthPerStream; ++r) st->row_tail_len[r] = new_n;
      s_cur_n = new_n;
      s_eff_expand = eff_expand;
    }
  }
  __syncthreads();
  float* __restrict__ out_h = reinterpret_cast<float*>(a.out_next_h_ctx);
  if (s_skip != 0) {
    if (out_h != nullptr && a.hidden_dim > 0) {
      const int32_t D = a.hidden_dim;
      for (int32_t j = 0; j < a.n_expand; ++j) {
        float* dst = out_h + static_cast<size_t>(a.next_row_off + j) * static_cast<size_t>(D);
        for (int32_t c = static_cast<int32_t>(tid); c < D; c += 256) dst[c] = 0.0f;
      }
    }
    return;
  }

  // Cooperatively gather winning parent h_draft rows for depth d+1 across all 256 threads,
  // and zero-fill any padded inactive rows [s_eff_expand .. a.n_expand) when nucleus pruning shrinks pool.
  const float* __restrict__ in_h = reinterpret_cast<const float*>(a.in_h_draft);
  if (out_h != nullptr && a.hidden_dim > 0) {
    const int32_t D = a.hidden_dim;
    if (in_h != nullptr) {
      for (int32_t j = 0; j < s_eff_expand; ++j) {
        const float* src = in_h + static_cast<size_t>(a.in_row_off + s_win_ps[j]) * static_cast<size_t>(D);
        float* dst = out_h + static_cast<size_t>(a.next_row_off + j) * static_cast<size_t>(D);
        for (int32_t c = static_cast<int32_t>(tid); c < D; c += 256) {
          dst[c] = src[c];
        }
      }
    }
    for (int32_t j = (in_h != nullptr ? s_eff_expand : 0); j < a.n_expand; ++j) {
      float* dst = out_h + static_cast<size_t>(a.next_row_off + j) * static_cast<size_t>(D);
      for (int32_t c = static_cast<int32_t>(tid); c < D; c += 256) {
        dst[c] = 0.0f;
      }
    }
  }

  // Finalize Stage-2 verify metadata on the final depth (or immediately on V=16 early stop).
  if ((a.write_verify_meta & 1) != 0 || s_early != 0) {
    const int32_t n_nodes = s_cur_n;
    const int32_t slot_rows = (a.slot_rows > n_nodes) ? a.slot_rows : n_nodes;
    int32_t* __restrict__ out_tok = reinterpret_cast<int32_t*>(a.out_tok_ids);
    int32_t* __restrict__ out_rope = reinterpret_cast<int32_t*>(a.out_rope_pos);
    int32_t* __restrict__ out_kv = reinterpret_cast<int32_t*>(a.out_kv_write_pos);
    uint64_t* __restrict__ out_mask = reinterpret_cast<uint64_t*>(a.out_ancestry);
    int32_t* __restrict__ out_rbp = reinterpret_cast<int32_t*>(a.out_row_base_pos);
    int32_t* __restrict__ out_rto = reinterpret_cast<int32_t*>(a.out_row_tail_off);
    int32_t* __restrict__ out_rtl = reinterpret_cast<int32_t*>(a.out_row_tail_len);
    auto* __restrict__ vp = reinterpret_cast<kps::keel::muse_tree::MuseTreeVerifyPlanDev*>(a.out_verify_plan);

    for (int32_t r = static_cast<int32_t>(tid); r < slot_rows; r += 256) {
      const int32_t dst = a.verify_row_off + r;
      const bool live = (r < n_nodes);
      const int32_t tok = live ? st->node_tok[r] : a.anchor_tok;
      const int32_t lp = live ? (a.base_pos + st->node_depth[r]) : a.base_pos;
      if (out_tok) out_tok[dst] = tok;
      if (out_rope) out_rope[dst] = lp;
      if (out_kv) out_kv[dst] = a.base_pos + r;
      if (out_mask) out_mask[dst] = live ? st->node_mask[r] : 1ull;
      if (out_rbp) out_rbp[dst] = a.base_pos;
      if (out_rto) out_rto[dst] = a.verify_row_off;
      if (out_rtl) out_rtl[dst] = n_nodes;
      if (vp != nullptr && live) {
        vp->parent[r] = st->node_parent[r];
        vp->token_ids[r] = tok;
        vp->logical_pos[r] = lp;
      }
    }
    if (tid == 0u) {
      int32_t max_d = 0;
      for (int32_t r = 0; r < n_nodes; ++r) {
        if (st->node_depth[r] > max_d) max_d = st->node_depth[r];
      }
      if (vp != nullptr) vp->n_nodes = n_nodes;
      if (a.out_gm_n_splits != 0ull) {
        *reinterpret_cast<int32_t*>(a.out_gm_n_splits) = a.verify_n_splits;
      }
      if ((a.write_verify_meta & 2) != 0) {
        if (a.out_gm_base_pos != 0ull) *reinterpret_cast<int32_t*>(a.out_gm_base_pos) = a.base_pos;
        if (a.out_gm_seq_len != 0ull) *reinterpret_cast<int32_t*>(a.out_gm_seq_len) = a.base_pos + max_d + 1;
      }
    }
  }
}

}  // namespace kps::keel::muse_kernels

#endif  // defined(__HIPCC__) || defined(__CUDACC__)
