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

}  // namespace kps::keel::muse_kernels

#endif  // defined(__HIPCC__) || defined(__CUDACC__)
