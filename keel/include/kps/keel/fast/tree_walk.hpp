// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// The check of the draft trees (k_muse_tree_coupled_verify64) in two kernels: the first draws the word of every row at once, the second
// walks down each caller's tree. Same choices and outputs.
#pragma once

namespace kps::keel::muse_kernels {
extern "C" __global__ void __launch_bounds__(256)
    k_fast_tree_sample(const kps::keel::muse_tree::MuseTreeVerifyPlanDev* __restrict__ args, int32_t* __restrict__ out) {
  using kps::keel::muse_tree::kMuseMaxTreeNodes;
  using kps::keel::muse_tree::kMuseTreeCarryTopK;
  using kps::keel::muse_tree::muse_keyed_gumbel_noise_f64;

  __shared__ float s_v[2048];
  __shared__ int32_t s_id[2048];
  __shared__ float s_top_v[256];
  __shared__ float s_raw_diff[256];
  __shared__ double s_gumbel_z[256];
  __shared__ int32_t s_top_id[256];
  __shared__ float s_rv[8];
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
  __shared__ float s_max_l;
  __shared__ int32_t s_path[kMuseMaxTreeNodes];
  __shared__ int32_t s_emit[kMuseMaxTreeNodes];

  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & 31u;
  const uint32_t sg = tid >> 5u;

  const auto& a = args[blockIdx.x];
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

  if (static_cast<int32_t>(blockIdx.y) >= n_nodes) return;
  if (tid == 0u) {
    s_cur_node = static_cast<int32_t>(blockIdx.y);
    s_keep = 1;
    s_n_acc = 0;
    s_last_node = 0;
    s_n_samp = max(0, a.logical_pos[blockIdx.y] - a.logical_pos[0]);
    s_fin_eos = 0;
    s_done = (n_nodes <= 0 || max_acc <= 0 || a.id_stride <= 0 || a.id_stride > 2048 || ids == nullptr || counts == nullptr) ? 1 : 0;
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
      {
        auto finite = [](float v) { return (__float_as_uint(v) & 0x7f800000u) != 0x7f800000u; };
        int32_t n = 2;
        while (n < cnt) n <<= 1;
        for (int32_t i = static_cast<int32_t>(tid); i < n; i += 256)
          if (i >= cnt || !finite(s_v[i])) {
            s_v[i] = -3.4028235e38f;
            s_id[i] = 0x7fffffff;
          }
        __syncthreads();
        for (int32_t k = 2; k <= n; k <<= 1)
          for (int32_t q = k >> 1; q > 0; q >>= 1) {
            for (int32_t i = static_cast<int32_t>(tid); i < (n >> 1); i += 256) {
              const int32_t lo = ((i & ~(q - 1)) << 1) | (i & (q - 1)), hi = lo + q;
              const float vl = s_v[lo], vh = s_v[hi];
              const int32_t il = s_id[lo], ih = s_id[hi];
              if ((lo & k) ? muse_sv_better(vl, il, vh, ih) : muse_sv_better(vh, ih, vl, il)) {
                s_v[lo] = vh;
                s_v[hi] = vl;
                s_id[lo] = ih;
                s_id[hi] = il;
              }
            }
            __syncthreads();
          }
        if (tid == 0u) s_max_l = (s_id[0] != 0x7fffffff) ? s_v[0] : neg_inf;
        __syncthreads();
        if (static_cast<int32_t>(tid) < k_lim) {
          s_top_v[tid] = s_v[tid];
          s_top_id[tid] = s_id[tid];
        }
        const bool in =
            static_cast<int32_t>(tid) < k_lim && s_id[tid] != 0x7fffffff && (tid == 0u || !(((s_v[tid] - s_max_l) * inv_t) <= -20.0f));
        const int32_t kept = __syncthreads_count(in);
        if (tid == 0u) s_n_top = kept;
        __syncthreads();
      }

      if (a.coupled_gumbel != 0 && static_cast<int32_t>(tid) < s_n_top) {
        const int32_t next_pos = a.logical_pos[cur] + 1;
        const float diff_t = (s_top_v[tid] - s_max_l) * inv_t;
        s_gumbel_z[tid] = static_cast<double>(diff_t) + muse_keyed_gumbel_noise_f64(a.gumbel_seed, next_pos, s_top_id[tid]);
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

    if (tid == 0u) out[static_cast<size_t>(blockIdx.x) * 64u + cur] = sampled_tok;
    return;
  }
}

extern "C" __global__ void __launch_bounds__(256) k_fast_tree_walk(const kps::keel::muse_tree::MuseTreeVerifyPlanDev* __restrict__ args,
                                                                   const int32_t* __restrict__ sampled) {
  __shared__ int32_t s_drawn[64], s_parent[64], s_token[64];
  using kps::keel::muse_tree::kMuseMaxTreeNodes;
  using kps::keel::muse_tree::kMuseTreeCarryTopK;
  using kps::keel::muse_tree::muse_keyed_gumbel_noise_f64;

  __shared__ float s_v[2048];
  __shared__ int32_t s_id[2048];
  __shared__ float s_top_v[256];
  __shared__ float s_raw_diff[256];
  __shared__ double s_gumbel_z[256];
  __shared__ int32_t s_top_id[256];
  __shared__ float s_rv[8];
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
  __shared__ float s_max_l;
  __shared__ int32_t s_path[kMuseMaxTreeNodes];
  __shared__ int32_t s_emit[kMuseMaxTreeNodes];

  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & 31u;
  const uint32_t sg = tid >> 5u;

  const auto& a = args[blockIdx.x];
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

  if (tid < 64u) {
    s_drawn[tid] = sampled[static_cast<size_t>(blockIdx.x) * 64u + tid];
    s_parent[tid] = a.parent[tid];
    s_token[tid] = a.token_ids[tid];
  }
  if (tid == 0u) {
    s_cur_node = 0;
    s_keep = 1;
    s_n_acc = 0;
    s_last_node = 0;
    s_n_samp = 0;
    s_fin_eos = 0;
    s_done = (n_nodes <= 0 || max_acc <= 0 || a.id_stride <= 0 || a.id_stride > 2048 || ids == nullptr || counts == nullptr) ? 1 : 0;
    s_path[0] = 0;
  }
  __syncthreads();

  const bool is_greedy = (a.greedy != 0 || a.temperature <= 1e-6f);
  const float inv_t = is_greedy ? 0.0f : (1.0f / a.temperature);

  while (s_done == 0) {
    const int32_t cur = s_cur_node;
    const int32_t sampled_tok = s_drawn[cur];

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
          if (s_parent[c] == cur && s_token[c] == sampled_tok) {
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
}  // namespace kps::keel::muse_kernels
