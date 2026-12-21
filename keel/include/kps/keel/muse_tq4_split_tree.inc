// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Common per-query split attention. Keep the existing 32-bit entry and its
// argument layout intact. The packed verifier has one independent 64-bit
// ancestry word and a physical row range per owner.
#ifdef ANNUL_MUSE_PACKED_TQ4
extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_flash_split_tree64_tq4(
#else
extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_flash_split_tree_tq4(
#endif
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache_single,
    const uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ dev_rope_pos,
    const int32_t* __restrict__ dev_base_pos,
#ifdef ANNUL_MUSE_PACKED_TQ4
    const uint64_t* __restrict__ dev_ancestry_mask, // nullable [M] (64-bit local mask)
    const int32_t* __restrict__ dev_row_base_pos,   // nullable [M] (batched)
    const int32_t* __restrict__ dev_row_tail_off,   // nullable [M] (batched)
    const int32_t* __restrict__ dev_row_tail_len,   // nullable [M] (batched)
#else
    const uint32_t* __restrict__ dev_ancestry_mask,
#endif
    const int32_t* __restrict__ dev_n_splits_ptr,
    float* __restrict__ o_part,
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t n_splits,
    int32_t is_bidir) {
  const int32_t kvh = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t split_id = static_cast<int32_t>(blockIdx.z);
  const int32_t active_splits = dev_n_splits_ptr ? (*dev_n_splits_ptr) : n_splits;
  if (kvh >= n_kv || m >= M || split_id >= n_splits || head_dim != 128) return;

  const int32_t G = n_heads / n_kv;
  const int32_t q_base = kvh * G;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  bool skip = split_id >= active_splits;
#ifdef ANNUL_MUSE_PACKED_TQ4
  const int32_t offset = dev_row_tail_off ? dev_row_tail_off[m] : 0;
  const int32_t width = dev_row_tail_len ? dev_row_tail_len[m] : M;
  // Padded graph rows are live workgroups but carry a root-only mask.
  // Use this owner's live range for K/V, not the padded physical stride.
  skip |= width <= 0 || width > 64 || offset < 0 || offset > M - width || m < offset;
  skip |= (slot_k_ptrs || slot_v_ptrs) &&
          !(slot_k_ptrs && slot_v_ptrs && dev_row_base_pos && dev_row_tail_off && dev_row_tail_len);
#endif
  if (skip) {
    if (tid < G) {
      const size_t ml_idx = (static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + tid)) * n_splits + split_id;
      m_part[ml_idx] = -1e30f;
      l_part[ml_idx] = 0.0f;
    }
    return;
  }

#ifdef ANNUL_MUSE_PACKED_TQ4
  const int32_t base_p = dev_row_base_pos ? dev_row_base_pos[m] : (dev_base_pos ? *dev_base_pos : pos0);
  const int32_t q_pos = dev_rope_pos ? dev_rope_pos[m] : base_p + (m - offset < width ? m - offset : 0);
  const int32_t prefix_end = base_p;
  const bool tree_or_bidir = true;
#else
  constexpr int32_t offset = 0;
  const int32_t width = M;
  const bool is_batched = (slot_k_ptrs != nullptr);
  const bool batched_bidir = (is_batched && is_bidir != 0 && dev_ancestry_mask != nullptr);
  const int32_t base_p = dev_base_pos ? (*dev_base_pos) : pos0;
  const int32_t q_pos = dev_rope_pos ? dev_rope_pos[m] : (base_p + m);
  const bool tree_or_bidir = (!is_batched && (dev_ancestry_mask != nullptr || is_bidir != 0));
  const int32_t prefix_end = batched_bidir ? static_cast<int32_t>(dev_ancestry_mask[m])
                                           : (tree_or_bidir ? base_p : (q_pos + 1));
#endif
  const int32_t t_start = (swa_window > 0 && (q_pos + 1) > swa_window)
      ? min(prefix_end, max(0, q_pos + 1 - swa_window)) : 0;
  const int32_t seq_len = max(0, prefix_end - t_start);
  const int32_t chunk = (seq_len + active_splits - 1) / max(1, active_splits);
  const int32_t s_lo = split_id * chunk;
  const int32_t s_hi = min(seq_len, s_lo + chunk);
  const int32_t range_len = max(0, s_hi - s_lo);
  const bool do_tail = (split_id == 0 && tree_or_bidir);

  if (range_len <= 0 && !do_tail) {
    if (tid < G) {
      const size_t ml_idx = (static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + tid)) * n_splits + split_id;
      m_part[ml_idx] = -1e30f;
      l_part[ml_idx] = 0.0f;
    }
    return;
  }

  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float* q_ptr = qkvg + static_cast<size_t>(m) * stride + static_cast<size_t>(q_base) * 128u;
  const uint8_t* kc = slot_k_ptrs ? reinterpret_cast<const uint8_t*>(slot_k_ptrs[m]) : k_cache_single;
  const uint8_t* vc = slot_v_ptrs ? reinterpret_cast<const uint8_t*>(slot_v_ptrs[m]) : v_cache_single;
  const auto mask_m = dev_ancestry_mask ? dev_ancestry_mask[m] : 0u;
  const int32_t* tail_rope = dev_rope_pos ? dev_rope_pos + offset : nullptr;

  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t d_base = wave * 32;
  __shared__ MuseGqa16Shared sh;
  muse_gqa16_load_q_init(sh, q_ptr, G, 128, tid);

#if defined(__CUDACC__)
  float o_c[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                     {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  if (range_len > 0) {
    muse_gqa16_attn_range_accum<true>(
        sh, kc, vc, t_start + s_lo, range_len, tq4_row_bytes, n_kv, kvh, swa_ring_cap,
        false, m, M, q_pos, base_p, swa_window, 0, 0u, dev_rope_pos, tid, wave, lane, o_c);
  }
  if (do_tail) {
    muse_gqa16_attn_range_accum<true>(
        sh, kc, vc, base_p, width, tq4_row_bytes, n_kv, kvh, swa_ring_cap,
        true, m - offset, width, q_pos, base_p, swa_window, is_bidir, mask_m, tail_rope, tid, wave, lane, o_c);
  }
  const int32_t gid = lane >> 2;
  const int32_t c0 = (lane & 3) * 2;
#pragma unroll
  for (int32_t t = 0; t < 4; ++t) {
    const int32_t col0 = d_base + t * 8 + c0;
    if (gid < G) {
      const size_t o_base =
          ((static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + gid)) * n_splits + split_id) * 128u;
      o_part[o_base + col0] = o_c[t][0];
      o_part[o_base + col0 + 1] = o_c[t][1];
    }
    if (gid + 8 < G) {
      const size_t o_base =
          ((static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + gid + 8)) * n_splits + split_id) * 128u;
      o_part[o_base + col0] = o_c[t][2];
      o_part[o_base + col0 + 1] = o_c[t][3];
    }
  }
#else
  f32_vec8_t o0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t o1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (range_len > 0) {
    muse_gqa16_attn_range_accum<true>(
        sh, kc, vc, t_start + s_lo, range_len, tq4_row_bytes, n_kv, kvh, swa_ring_cap,
        false, m, M, q_pos, base_p, swa_window, 0, 0u, dev_rope_pos, tid, wave, lane, o0, o1);
  }
  if (do_tail) {
    muse_gqa16_attn_range_accum<true>(
        sh, kc, vc, base_p, width, tq4_row_bytes, n_kv, kvh, swa_ring_cap,
        true, m - offset, width, q_pos, base_p, swa_window, is_bidir, mask_m, tail_rope, tid, wave, lane, o0, o1);
  }
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t gh = kps::keel::gpu_compat::wmma_row_off(lhi, k);
    if (gh < G) {
      const size_t o_base =
          ((static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + gh)) * n_splits + split_id) * 128u;
      o_part[o_base + d_base + l16] = o0[k];
      o_part[o_base + d_base + 16 + l16] = o1[k];
    }
  }
#endif
  if (tid < G) {
    const size_t ml_idx = (static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + tid)) * n_splits + split_id;
    m_part[ml_idx] = sh.s_m[tid];
    l_part[ml_idx] = sh.s_l[tid];
  }
}
