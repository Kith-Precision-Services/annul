// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Intentionally included once per tile size. Keep the same restricted
// kernel arguments on the device entry itself, including the legacy
// eight-wave entry: an inlined forwarding function changes codegen.
#if !defined(ANNUL_MUSE_TREE_NAME) || !defined(ANNUL_MUSE_TREE_ROWS)
#error "include only from muse_aql_kernels.hpp with a named tile geometry"
#endif
extern "C" __global__ void __launch_bounds__(ANNUL_MUSE_TREE_ROWS * 32) ANNUL_MUSE_TREE_NAME(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache_single,
    const uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,       // nullable [M]
    const uint64_t* __restrict__ slot_v_ptrs,       // nullable [M]
    const int32_t* __restrict__ dev_rope_pos,       // nullable [M]
    const int32_t* __restrict__ dev_base_pos,       // nullable scalar (single-slot)
    const uint64_t* __restrict__ dev_ancestry_mask, // nullable [M] (64-bit local mask)
    const int32_t* __restrict__ dev_row_base_pos,   // nullable [M] (batched)
    const int32_t* __restrict__ dev_row_tail_off,   // nullable [M] (batched)
    const int32_t* __restrict__ dev_row_tail_len,   // nullable [M] (batched)
    const int32_t* __restrict__ dev_n_splits_ptr,   // nullable scalar
    float* __restrict__ out_f32,                    // nullable when split-K
    uint16_t* __restrict__ out_f16,                 // nullable
    uint16_t* __restrict__ out_bf16,                // nullable
    float* __restrict__ o_part,                     // nullable when n_splits == 1
    float* __restrict__ m_part,                     // nullable when n_splits == 1
    float* __restrict__ l_part,                     // nullable when n_splits == 1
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
  constexpr int Rows = ANNUL_MUSE_TREE_ROWS;
  static_assert(Rows == 2 || Rows == 4 || Rows == 8);
  if (head_dim != 128 || M <= 0) return;
  const int32_t G = n_heads / n_kv;
  if (G > 16) return;
  const int32_t kvh = static_cast<int32_t>(blockIdx.x);
  const int32_t wg_m = static_cast<int32_t>(blockIdx.y) * Rows;
  const int32_t split_id = static_cast<int32_t>(blockIdx.z);
  const int32_t active_splits = dev_n_splits_ptr ? (*dev_n_splits_ptr) : n_splits;
  if (kvh >= n_kv || wg_m >= M || split_id >= n_splits) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t m_row = wg_m + wave;
  const int32_t q_cnt = min(Rows, M - wg_m);
  const int32_t q_base = kvh * G;
  const bool active_wave = (wave < q_cnt);

  if (split_id >= active_splits) {
    if (m_part != nullptr && l_part != nullptr && active_wave && lane < G) {
      const size_t ml_idx =
          (static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + lane)) * n_splits + split_id;
      m_part[ml_idx] = -1e30f;
      l_part[ml_idx] = 0.0f;
    }
    return;
  }

  const bool is_batched = (slot_k_ptrs != nullptr);
  const uint8_t* kc = is_batched ? reinterpret_cast<const uint8_t*>(slot_k_ptrs[wg_m]) : k_cache_single;
  const uint8_t* vc = is_batched ? reinterpret_cast<const uint8_t*>(slot_v_ptrs[wg_m]) : v_cache_single;
  const int32_t base_p = dev_row_base_pos ? dev_row_base_pos[wg_m] : (dev_base_pos ? (*dev_base_pos) : pos0);
  const int32_t tail_off = dev_row_tail_off ? dev_row_tail_off[wg_m] : 0;
  const int32_t tail_len = dev_row_tail_len ? dev_row_tail_len[wg_m] : M;

  const int32_t q_pos_w = dev_rope_pos ? dev_rope_pos[min(m_row, M - 1)] : (base_p + min(m_row, M - 1));
  const int32_t t_start_w = (swa_window > 0 && (q_pos_w + 1) > swa_window)
      ? min(base_p, max(0, q_pos_w + 1 - swa_window)) : 0;
  int32_t wg_t_start = base_p;
  for (int32_t r = 0; r < q_cnt; ++r) {
    const int32_t qp = dev_rope_pos ? dev_rope_pos[wg_m + r] : (base_p + wg_m + r);
    const int32_t ts = (swa_window > 0 && (qp + 1) > swa_window)
        ? min(base_p, max(0, qp + 1 - swa_window)) : 0;
    if (ts < wg_t_start) wg_t_start = ts;
  }
  const int32_t prefix_len = max(0, base_p - wg_t_start);
  const int32_t chunk = (prefix_len + max(1, active_splits) - 1) / max(1, active_splits);
  const int32_t s_lo = split_id * chunk;
  const int32_t s_hi = min(prefix_len, s_lo + chunk);
  const int32_t range_len = max(0, s_hi - s_lo);
  const bool do_tail = (split_id == 0 && tail_len > 0);
  const bool use_split_out = (o_part != nullptr && m_part != nullptr && l_part != nullptr && n_splits > 1);

  if (range_len <= 0 && !do_tail) {
    if (use_split_out && active_wave && lane < G) {
      const size_t ml_idx =
          (static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + lane)) * n_splits + split_id;
      m_part[ml_idx] = -1e30f;
      l_part[ml_idx] = 0.0f;
    }
    return;
  }

  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float scale = rsqrtf(128.0f);
  const uint64_t mask_w = (dev_ancestry_mask && active_wave) ? dev_ancestry_mask[m_row] : 0ull;

  struct TreeSharedTq4 {
    union {
      uint32_t q_i8[Rows][16][33];
      float o_f32[Rows][128];
    } q_or_o;
    union {
      uint32_t k_i8[32][33];
      uint32_t vt_i8[128][9];
    } kv;
    uint32_t p_u8[Rows][16][9];
    float q_sc[Rows][16];
    float k_sc[32];
    float v_sc[32];
    float p_sc[Rows][16];
  };
  __shared__ TreeSharedTq4 sh;

  // Each wave quantizes its query node's G (16) Q heads -> INT8 in sh.q_or_o.q_i8[wave].
  const float* row_q_ptr = active_wave
      ? (qkvg + static_cast<size_t>(m_row) * stride + static_cast<size_t>(q_base) * 128u)
      : nullptr;
  for (int32_t gh = 0; gh < 16; ++gh) {
    if (active_wave && gh < G) {
      const float4 qv = *reinterpret_cast<const float4*>(row_q_ptr + static_cast<size_t>(gh) * 128u + lane * 4);
      float amax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
      amax = muse_wave_max(amax);
      const float d = amax * (1.0f / 127.0f) * scale;
      const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.x * id))))));
      const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.y * id))))));
      const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.z * id))))));
      const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.w * id))))));
      sh.q_or_o.q_i8[wave][gh][lane] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
      if (lane == 0) sh.q_sc[wave][gh] = d;
    } else {
      sh.q_or_o.q_i8[wave][gh][lane] = 0u;
      if (lane == 0) sh.q_sc[wave][gh] = 0.0f;
    }
  }
  __syncthreads();

#if defined(__CUDACC__)
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  float o_c[16][4];
#pragma unroll
  for (int32_t t = 0; t < 16; ++t) {
    o_c[t][0] = 0.0f; o_c[t][1] = 0.0f; o_c[t][2] = 0.0f; o_c[t][3] = 0.0f;
  }
  float m_lo = -INFINITY, l_lo = 0.0f;
  float m_hi = -INFINITY, l_hi = 0.0f;
#else
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  f32_vec8_t o_acc[8];
#pragma unroll
  for (int32_t db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_cur[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float l_cur[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#endif

  // 32 tokens x 16 words, partitioned exactly once for each group size.
  constexpr int tokens_per_pass = Rows * 2;
  const int32_t ti0 = tid >> 4;
  const int32_t w4 = tid & 15;   // 0..15 (8 dims = 1 uint32_t TQ4 -> 2 uint32_t int8)
  const size_t pay_off = static_cast<size_t>(kvh) * 64u + static_cast<size_t>(w4) * 4u;
  const size_t sc_off = static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u;

  auto run_tile = [&](int32_t kb_abs, int32_t t_cnt, bool is_tail, int32_t tail_tb) {
#pragma unroll
    for (int32_t pass = 0; pass < 32 / tokens_per_pass; ++pass) {
      const int32_t ti = ti0 + pass * tokens_per_pass;
      uint32_t u0 = 0u, u1 = 0u;
      if (ti < t_cnt) {
        const int32_t t_abs = kb_abs + ti;
        const int32_t slot_t = (swa_ring_cap > 0) ? (t_abs % swa_ring_cap) : t_abs;
        const uint8_t* rp = kc + static_cast<size_t>(slot_t) * static_cast<size_t>(tq4_row_bytes);
        const uint32_t pk = *reinterpret_cast<const uint32_t*>(rp + pay_off);
        muse_unpack_tq4x8_i8x2(pk, u0, u1);
      }
      sh.kv.k_i8[ti][w4 * 2 + 0] = u0;
      sh.kv.k_i8[ti][w4 * 2 + 1] = u1;
    }
    if (tid < 32) {
      if (tid < t_cnt) {
        const int32_t t_abs = kb_abs + tid;
        const int32_t slot_t = (swa_ring_cap > 0) ? (t_abs % swa_ring_cap) : t_abs;
        const size_t row_off = static_cast<size_t>(slot_t) * static_cast<size_t>(tq4_row_bytes) + sc_off;
        sh.k_sc[tid] = dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(kc + row_off)) * kMuseTq4I8Scale;
        sh.v_sc[tid] = dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(vc + row_off)) * kMuseTq4I8Scale;
      } else {
        sh.k_sc[tid] = 0.0f;
        sh.v_sc[tid] = 0.0f;
      }
    }
    __syncthreads();

    auto is_vis = [&](int32_t ti_loc) -> bool {
      if (ti_loc >= t_cnt) return false;
      if (!is_tail) {
        const int32_t kp = kb_abs + ti_loc;
        return (kp >= t_start_w) && (kp < base_p);
      }
      const int32_t j = tail_tb + ti_loc;
      if (j >= tail_len) return false;
      bool vis = (is_bidir != 0) ? true : ((mask_w != 0ull) ? (((mask_w >> static_cast<uint32_t>(j)) & 1ull) != 0ull)
                                                             : ((tail_off + j) <= m_row));
      if (vis && swa_window > 0) {
        const int32_t k_pos = (is_bidir == 0 && dev_rope_pos) ? dev_rope_pos[tail_off + j] : (base_p + j);
        if ((q_pos_w - k_pos) >= swa_window) vis = false;
      }
      return vis;
    };

#if defined(__CUDACC__)
    int32_t s_i[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    if (active_wave) {
#pragma unroll
      for (int32_t ks = 0; ks < 4; ++ks) {
        const int32_t xk = ks * 8;
        const uint32_t a0 = sh.q_or_o.q_i8[wave][gid][xk + tid4];
        const uint32_t a1 = sh.q_or_o.q_i8[wave][gid + 8][xk + tid4];
        const uint32_t a2 = sh.q_or_o.q_i8[wave][gid][xk + tid4 + 4];
        const uint32_t a3 = sh.q_or_o.q_i8[wave][gid + 8][xk + tid4 + 4];
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const int32_t kr = t * 8 + gid;
          const uint32_t b0 = sh.kv.k_i8[kr][xk + tid4];
          const uint32_t b1 = sh.kv.k_i8[kr][xk + tid4 + 4];
          muse_cuda_mma_m16n8k32_s32_s8(s_i[t], a0, a1, a2, a3, b0, b1, s_i[t]);
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int32_t pass = 0; pass < 32 / tokens_per_pass; ++pass) {
      const int32_t ti = ti0 + pass * tokens_per_pass;
      uint32_t u0 = 0u, u1 = 0u;
      if (ti < t_cnt) {
        const int32_t t_abs = kb_abs + ti;
        const int32_t slot_t = (swa_ring_cap > 0) ? (t_abs % swa_ring_cap) : t_abs;
        const uint8_t* rp = vc + static_cast<size_t>(slot_t) * static_cast<size_t>(tq4_row_bytes);
        const uint32_t pk = *reinterpret_cast<const uint32_t*>(rp + pay_off);
        muse_unpack_tq4x8_i8x2(pk, u0, u1);
      }
      int8_t* vt_base = reinterpret_cast<int8_t*>(&sh.kv.vt_i8[w4 * 8][0]);
      const int32_t row_st = 36;
      vt_base[0 * row_st + ti] = static_cast<int8_t>(u0 & 0xFFu);
      vt_base[1 * row_st + ti] = static_cast<int8_t>((u0 >> 8u) & 0xFFu);
      vt_base[2 * row_st + ti] = static_cast<int8_t>((u0 >> 16u) & 0xFFu);
      vt_base[3 * row_st + ti] = static_cast<int8_t>((u0 >> 24u) & 0xFFu);
      vt_base[4 * row_st + ti] = static_cast<int8_t>(u1 & 0xFFu);
      vt_base[5 * row_st + ti] = static_cast<int8_t>((u1 >> 8u) & 0xFFu);
      vt_base[6 * row_st + ti] = static_cast<int8_t>((u1 >> 16u) & 0xFFu);
      vt_base[7 * row_st + ti] = static_cast<int8_t>((u1 >> 24u) & 0xFFu);
    }

    if (active_wave) {
      const int32_t c0 = tid4 * 2;
      auto sm_row = [&](int32_t gh_loc, int32_t slot, float& m_r, float& l_r, int32_t o_slot) __attribute__((always_inline)) {
        const float qsc = sh.q_sc[wave][gh_loc];
        float xv[8];
        float tmax = -INFINITY;
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const int32_t kl0 = t * 8 + c0;
          const int32_t kl1 = kl0 + 1;
          const float v0 = (gh_loc < G && is_vis(kl0)) ? (static_cast<float>(s_i[t][slot + 0]) * (qsc * sh.k_sc[kl0])) : -INFINITY;
          const float v1 = (gh_loc < G && is_vis(kl1)) ? (static_cast<float>(s_i[t][slot + 1]) * (qsc * sh.k_sc[kl1])) : -INFINITY;
          xv[t * 2 + 0] = v0; xv[t * 2 + 1] = v1;
          tmax = fmaxf(tmax, fmaxf(v0, v1));
        }
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1, 4));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2, 4));
        uint8_t* pr = reinterpret_cast<uint8_t*>(&sh.p_u8[wave][gh_loc][0]);
        const bool row_valid = isfinite(tmax);
        const float m_new = row_valid ? fmaxf(m_r, tmax) : m_r;
        const float alpha = (row_valid && isfinite(m_r)) ? __expf(m_r - m_new) : 0.0f;
        float pv[8];
        float psum = 0.0f, pt_max = 0.0f;
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const float p0 = (row_valid && isfinite(xv[t * 2 + 0])) ? __expf(xv[t * 2 + 0] - m_new) : 0.0f;
          const float p1 = (row_valid && isfinite(xv[t * 2 + 1])) ? __expf(xv[t * 2 + 1] - m_new) : 0.0f;
          psum += p0 + p1;
          const float pt0 = p0 * sh.v_sc[t * 8 + c0 + 0];
          const float pt1 = p1 * sh.v_sc[t * 8 + c0 + 1];
          pv[t * 2 + 0] = pt0; pv[t * 2 + 1] = pt1;
          pt_max = fmaxf(pt_max, fmaxf(pt0, pt1));
        }
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1, 4);
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2, 4);
        pt_max = fmaxf(pt_max, __shfl_xor_sync(0xFFFFFFFFu, pt_max, 1, 4));
        pt_max = fmaxf(pt_max, __shfl_xor_sync(0xFFFFFFFFu, pt_max, 2, 4));
        if (row_valid) {
          m_r = m_new;
          l_r = l_r * alpha + psum;
#pragma unroll
          for (int32_t tt = 0; tt < 16; ++tt) {
            o_c[tt][o_slot + 0] *= alpha;
            o_c[tt][o_slot + 1] *= alpha;
          }
          const float inv_pt = (pt_max > 0.0f) ? (255.0f / pt_max) : 0.0f;
          if (tid4 == 0) sh.p_sc[wave][gh_loc] = pt_max * (1.0f / 255.0f);
#pragma unroll
          for (int32_t t = 0; t < 4; ++t) {
            pr[t * 8 + c0 + 0] = static_cast<uint8_t>(min(255, max(0, __float2int_rn(pv[t * 2 + 0] * inv_pt))));
            pr[t * 8 + c0 + 1] = static_cast<uint8_t>(min(255, max(0, __float2int_rn(pv[t * 2 + 1] * inv_pt))));
          }
        } else {
          if (tid4 == 0) sh.p_sc[wave][gh_loc] = 0.0f;
#pragma unroll
          for (int32_t t = 0; t < 4; ++t) {
            pr[t * 8 + c0 + 0] = 0u;
            pr[t * 8 + c0 + 1] = 0u;
          }
        }
      };
      sm_row(gid, 0, m_lo, l_lo, 0);
      sm_row(gid + 8, 2, m_hi, l_hi, 2);
    }
    __syncthreads();

    if (active_wave) {
      const uint32_t pa0 = sh.p_u8[wave][gid][tid4];
      const uint32_t pa1 = sh.p_u8[wave][gid + 8][tid4];
      const uint32_t pa2 = sh.p_u8[wave][gid][tid4 + 4];
      const uint32_t pa3 = sh.p_u8[wave][gid + 8][tid4 + 4];
      const float psc0 = sh.p_sc[wave][gid];
      const float psc1 = sh.p_sc[wave][gid + 8];
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        const int32_t d0 = db * 16 + gid;
        const int32_t d1 = d0 + 8;
        int32_t dlo[4] = {0, 0, 0, 0};
        int32_t dhi[4] = {0, 0, 0, 0};
        muse_cuda_mma_m16n8k32_s32_u8_s8(dlo, pa0, pa1, pa2, pa3,
                                         sh.kv.vt_i8[d0][tid4], sh.kv.vt_i8[d0][tid4 + 4], dlo);
        muse_cuda_mma_m16n8k32_s32_u8_s8(dhi, pa0, pa1, pa2, pa3,
                                         sh.kv.vt_i8[d1][tid4], sh.kv.vt_i8[d1][tid4 + 4], dhi);
        o_c[db * 2 + 0][0] = fmaf(psc0, static_cast<float>(dlo[0]), o_c[db * 2 + 0][0]);
        o_c[db * 2 + 0][1] = fmaf(psc0, static_cast<float>(dlo[1]), o_c[db * 2 + 0][1]);
        o_c[db * 2 + 0][2] = fmaf(psc1, static_cast<float>(dlo[2]), o_c[db * 2 + 0][2]);
        o_c[db * 2 + 0][3] = fmaf(psc1, static_cast<float>(dlo[3]), o_c[db * 2 + 0][3]);
        o_c[db * 2 + 1][0] = fmaf(psc0, static_cast<float>(dhi[0]), o_c[db * 2 + 1][0]);
        o_c[db * 2 + 1][1] = fmaf(psc0, static_cast<float>(dhi[1]), o_c[db * 2 + 1][1]);
        o_c[db * 2 + 1][2] = fmaf(psc1, static_cast<float>(dhi[2]), o_c[db * 2 + 1][2]);
        o_c[db * 2 + 1][3] = fmaf(psc1, static_cast<float>(dhi[3]), o_c[db * 2 + 1][3]);
      }
    }
#else
    i32_vec8_t s0 = {0, 0, 0, 0, 0, 0, 0, 0};
    i32_vec8_t s1 = {0, 0, 0, 0, 0, 0, 0, 0};
    if (active_wave) {
#pragma unroll 1
      for (int32_t ks = 0; ks < 8; ++ks) {
        const int32_t xk = ks * 4;
        const i32_vec4_t qa = {static_cast<int32_t>(sh.q_or_o.q_i8[wave][l16][xk + 0]),
                               static_cast<int32_t>(sh.q_or_o.q_i8[wave][l16][xk + 1]),
                               static_cast<int32_t>(sh.q_or_o.q_i8[wave][l16][xk + 2]),
                               static_cast<int32_t>(sh.q_or_o.q_i8[wave][l16][xk + 3])};
        const i32_vec4_t kb0 = {static_cast<int32_t>(sh.kv.k_i8[l16][xk + 0]),
                                static_cast<int32_t>(sh.kv.k_i8[l16][xk + 1]),
                                static_cast<int32_t>(sh.kv.k_i8[l16][xk + 2]),
                                static_cast<int32_t>(sh.kv.k_i8[l16][xk + 3])};
        const i32_vec4_t kb1 = {static_cast<int32_t>(sh.kv.k_i8[16 + l16][xk + 0]),
                                static_cast<int32_t>(sh.kv.k_i8[16 + l16][xk + 1]),
                                static_cast<int32_t>(sh.kv.k_i8[16 + l16][xk + 2]),
                                static_cast<int32_t>(sh.kv.k_i8[16 + l16][xk + 3])};
        s0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(qa, kb0, s0);
        s1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(qa, kb1, s1);
      }
    }
    __syncthreads();

#pragma unroll
    for (int32_t pass = 0; pass < 32 / tokens_per_pass; ++pass) {
      const int32_t ti = ti0 + pass * tokens_per_pass;
      uint32_t u0 = 0u, u1 = 0u;
      if (ti < t_cnt) {
        const int32_t t_abs = kb_abs + ti;
        const int32_t slot_t = (swa_ring_cap > 0) ? (t_abs % swa_ring_cap) : t_abs;
        const uint8_t* rp = vc + static_cast<size_t>(slot_t) * static_cast<size_t>(tq4_row_bytes);
        const uint32_t pk = *reinterpret_cast<const uint32_t*>(rp + pay_off);
        muse_unpack_tq4x8_i8x2(pk, u0, u1);
      }
      int8_t* vt_base = reinterpret_cast<int8_t*>(&sh.kv.vt_i8[w4 * 8][0]);
      const int32_t row_st = 36;
      vt_base[0 * row_st + ti] = static_cast<int8_t>(u0 & 0xFFu);
      vt_base[1 * row_st + ti] = static_cast<int8_t>((u0 >> 8u) & 0xFFu);
      vt_base[2 * row_st + ti] = static_cast<int8_t>((u0 >> 16u) & 0xFFu);
      vt_base[3 * row_st + ti] = static_cast<int8_t>((u0 >> 24u) & 0xFFu);
      vt_base[4 * row_st + ti] = static_cast<int8_t>(u1 & 0xFFu);
      vt_base[5 * row_st + ti] = static_cast<int8_t>((u1 >> 8u) & 0xFFu);
      vt_base[6 * row_st + ti] = static_cast<int8_t>((u1 >> 16u) & 0xFFu);
      vt_base[7 * row_st + ti] = static_cast<int8_t>((u1 >> 24u) & 0xFFu);
    }

    if (active_wave) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t gh_loc = kps::keel::gpu_compat::wmma_row_off(lhi, k);
        const float qsc = sh.q_sc[wave][gh_loc];
        const bool v0 = (gh_loc < G) && is_vis(l16);
        const bool v1 = (gh_loc < G) && is_vis(16 + l16);
        const float x0 = v0 ? (static_cast<float>(s0[k]) * (qsc * sh.k_sc[l16])) : -INFINITY;
        const float x1 = v1 ? (static_cast<float>(s1[k]) * (qsc * sh.k_sc[16 + l16])) : -INFINITY;
        float tmax = fmaxf(x0, x1);
        tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));
        uint8_t* pr = reinterpret_cast<uint8_t*>(&sh.p_u8[wave][gh_loc][0]);
        if (isfinite(tmax)) {
          const float m_prev = m_cur[k];
          const bool need_rescale = isfinite(m_prev) && (tmax > m_prev);
          const float m_new = need_rescale ? tmax : (isfinite(m_prev) ? m_prev : tmax);
          const float alpha = need_rescale ? __expf(m_prev - m_new) : 1.0f;
          const float p0 = v0 ? __expf(x0 - m_new) : 0.0f;
          const float p1 = v1 ? __expf(x1 - m_new) : 0.0f;
          float psum = p0 + p1;
          psum += __shfl_xor(psum, 8, 16);
          psum += __shfl_xor(psum, 4, 16);
          psum += __shfl_xor(psum, 2, 16);
          psum += __shfl_xor(psum, 1, 16);
          const float pt0 = p0 * sh.v_sc[l16];
          const float pt1 = p1 * sh.v_sc[16 + l16];
          float pt_max = fmaxf(pt0, pt1);
          pt_max = fmaxf(pt_max, __shfl_xor(pt_max, 8, 16));
          pt_max = fmaxf(pt_max, __shfl_xor(pt_max, 4, 16));
          pt_max = fmaxf(pt_max, __shfl_xor(pt_max, 2, 16));
          pt_max = fmaxf(pt_max, __shfl_xor(pt_max, 1, 16));
          m_cur[k] = m_new;
          if (need_rescale) {
            l_cur[k] = l_cur[k] * alpha + psum;
#pragma unroll
            for (int32_t db = 0; db < 8; ++db) o_acc[db][k] *= alpha;
          } else {
            l_cur[k] += psum;
          }
          const float inv_pt = (pt_max > 0.0f) ? (255.0f / pt_max) : 0.0f;
          if (l16 == 0) sh.p_sc[wave][gh_loc] = pt_max * (1.0f / 255.0f);
          pr[l16] = static_cast<uint8_t>(min(255, max(0, __float2int_rn(pt0 * inv_pt))));
          pr[16 + l16] = static_cast<uint8_t>(min(255, max(0, __float2int_rn(pt1 * inv_pt))));
        } else {
          if (l16 == 0) sh.p_sc[wave][gh_loc] = 0.0f;
          pr[l16] = 0u;
          pr[16 + l16] = 0u;
        }
      }
    }
    __syncthreads();

    if (active_wave) {
      const i32_vec4_t pa_lo = {static_cast<int32_t>(sh.p_u8[wave][l16][0]), static_cast<int32_t>(sh.p_u8[wave][l16][1]),
                                static_cast<int32_t>(sh.p_u8[wave][l16][2]), static_cast<int32_t>(sh.p_u8[wave][l16][3])};
      const i32_vec4_t pa_hi = {static_cast<int32_t>(sh.p_u8[wave][l16][4]), static_cast<int32_t>(sh.p_u8[wave][l16][5]),
                                static_cast<int32_t>(sh.p_u8[wave][l16][6]), static_cast<int32_t>(sh.p_u8[wave][l16][7])};
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        const int32_t d = db * 16 + l16;
        const i32_vec4_t vb_lo = {static_cast<int32_t>(sh.kv.vt_i8[d][0]), static_cast<int32_t>(sh.kv.vt_i8[d][1]),
                                  static_cast<int32_t>(sh.kv.vt_i8[d][2]), static_cast<int32_t>(sh.kv.vt_i8[d][3])};
        const i32_vec4_t vb_hi = {static_cast<int32_t>(sh.kv.vt_i8[d][4]), static_cast<int32_t>(sh.kv.vt_i8[d][5]),
                                  static_cast<int32_t>(sh.kv.vt_i8[d][6]), static_cast<int32_t>(sh.kv.vt_i8[d][7])};
        i32_vec8_t dpv = {0, 0, 0, 0, 0, 0, 0, 0};
        dpv = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<false, true, false>(pa_lo, vb_lo, dpv);
        dpv = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<false, true, false>(pa_hi, vb_hi, dpv);
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          o_acc[db][k] = fmaf(sh.p_sc[wave][kps::keel::gpu_compat::wmma_row_off(lhi, k)], static_cast<float>(dpv[k]), o_acc[db][k]);
        }
      }
    }
#endif
    __syncthreads();
  };

  for (int32_t kb = s_lo; kb < s_hi; kb += 32) {
    run_tile(wg_t_start + kb, min(32, s_hi - kb), false, 0);
  }
  if (do_tail) {
    for (int32_t tb = 0; tb < tail_len; tb += 32) {
      run_tile(base_p + tb, min(32, tail_len - tb), true, tb);
    }
  }

  if (!active_wave) return;

  if (use_split_out) {
#if defined(__CUDACC__)
    const int32_t c0 = tid4 * 2;
    if (tid4 == 0 && gid < G) {
      const size_t ml = (static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + gid)) * n_splits + split_id;
      m_part[ml] = m_lo; l_part[ml] = l_lo;
    }
    if (tid4 == 0 && gid + 8 < G) {
      const size_t ml = (static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + gid + 8)) * n_splits + split_id;
      m_part[ml] = m_hi; l_part[ml] = l_hi;
    }
#pragma unroll
    for (int32_t t = 0; t < 16; ++t) {
      const int32_t col0 = t * 8 + c0;
      if (gid < G) {
        const size_t ob = ((static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + gid)) * n_splits + split_id) * 128u;
        o_part[ob + col0] = o_c[t][0]; o_part[ob + col0 + 1] = o_c[t][1];
      }
      if (gid + 8 < G) {
        const size_t ob = ((static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + gid + 8)) * n_splits + split_id) * 128u;
        o_part[ob + col0] = o_c[t][2]; o_part[ob + col0 + 1] = o_c[t][3];
      }
    }
#else
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t gh = kps::keel::gpu_compat::wmma_row_off(lhi, k);
      if (gh < G) {
        const size_t ml = (static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + gh)) * n_splits + split_id;
        if (l16 == 0) { m_part[ml] = m_cur[k]; l_part[ml] = l_cur[k]; }
        const size_t ob = ml * 128u;
#pragma unroll
        for (int32_t db = 0; db < 8; ++db) o_part[ob + db * 16 + l16] = o_acc[db][k];
      }
    }
#endif
    return;
  }

  // Fused single-pass epilogue: inverse FWHT-128 per head + * sigmoid(gate)
  const float* g_ptr = qkvg + static_cast<size_t>(m_row) * stride + qdim + static_cast<size_t>(q_base) * 128u;
  float* om = out_f32 + static_cast<size_t>(m_row) * qdim + static_cast<size_t>(q_base) * 128u;
  uint16_t* of = out_f16 ? (out_f16 + static_cast<size_t>(m_row) * qdim + static_cast<size_t>(q_base) * 128u) : nullptr;
  uint16_t* ob = out_bf16 ? (out_bf16 + static_cast<size_t>(m_row) * qdim + static_cast<size_t>(q_base) * 128u) : nullptr;
  const int32_t d4 = lane << 2;
  float* wo = &sh.q_or_o.o_f32[wave][0];

#if defined(__CUDACC__)
  const int32_t c0 = tid4 * 2;
  const float inv0 = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
  const float inv1 = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
  for (int32_t gh = 0; gh < G; ++gh) {
    if (gh < 8) {
      if (gid == gh) {
#pragma unroll
        for (int32_t t = 0; t < 16; ++t) {
          wo[t * 8 + c0 + 0] = o_c[t][0] * inv0;
          wo[t * 8 + c0 + 1] = o_c[t][1] * inv0;
        }
      }
    } else {
      if (gid + 8 == gh) {
#pragma unroll
        for (int32_t t = 0; t < 16; ++t) {
          wo[t * 8 + c0 + 0] = o_c[t][2] * inv1;
          wo[t * 8 + c0 + 1] = o_c[t][3] * inv1;
        }
      }
    }
    __syncwarp();
    float4 ov = *reinterpret_cast<const float4*>(wo + d4);
    tq_kv::dev_fwht128_wave32_contig(ov, lane, /*inverse=*/true);
    const size_t base = static_cast<size_t>(gh) * 128u + d4;
    const float4 gv = *reinterpret_cast<const float4*>(g_ptr + base);
    const float v0 = ov.x * muse_sigmoid(gv.x);
    const float v1 = ov.y * muse_sigmoid(gv.y);
    const float v2 = ov.z * muse_sigmoid(gv.z);
    const float v3 = ov.w * muse_sigmoid(gv.w);
    om[base + 0] = v0; om[base + 1] = v1; om[base + 2] = v2; om[base + 3] = v3;
    if (of) {
      of[base + 0] = dev_f32_to_f16(v0); of[base + 1] = dev_f32_to_f16(v1);
      of[base + 2] = dev_f32_to_f16(v2); of[base + 3] = dev_f32_to_f16(v3);
    }
    if (ob) {
      ob[base + 0] = dev_f32_to_bf16_rn(v0); ob[base + 1] = dev_f32_to_bf16_rn(v1);
      ob[base + 2] = dev_f32_to_bf16_rn(v2); ob[base + 3] = dev_f32_to_bf16_rn(v3);
    }
    __syncwarp();
  }
#else
  // Safe wave32 head-by-head store using exact owner half-wave
  for (int32_t gh = 0; gh < G; ++gh) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      if (kps::keel::gpu_compat::wmma_row_off(lhi, k) == gh) {
        const float inv_l = (l_cur[k] > 0.0f) ? (1.0f / l_cur[k]) : 0.0f;
#pragma unroll
        for (int32_t db = 0; db < 8; ++db) wo[db * 16 + l16] = o_acc[db][k] * inv_l;
      }
    }
    __builtin_amdgcn_wave_barrier();
    float4 ov = *reinterpret_cast<const float4*>(wo + d4);
    tq_kv::dev_fwht128_wave32_contig(ov, lane, /*inverse=*/true);
    const size_t base = static_cast<size_t>(gh) * 128u + d4;
    const float4 gv = *reinterpret_cast<const float4*>(g_ptr + base);
    const float v0 = ov.x * muse_sigmoid(gv.x);
    const float v1 = ov.y * muse_sigmoid(gv.y);
    const float v2 = ov.z * muse_sigmoid(gv.z);
    const float v3 = ov.w * muse_sigmoid(gv.w);
    om[base + 0] = v0; om[base + 1] = v1; om[base + 2] = v2; om[base + 3] = v3;
    if (of) {
      of[base + 0] = dev_f32_to_f16(v0); of[base + 1] = dev_f32_to_f16(v1);
      of[base + 2] = dev_f32_to_f16(v2); of[base + 3] = dev_f32_to_f16(v3);
    }
    if (ob) {
      ob[base + 0] = dev_f32_to_bf16_rn(v0); ob[base + 1] = dev_f32_to_bf16_rn(v1);
      ob[base + 2] = dev_f32_to_bf16_rn(v2); ob[base + 3] = dev_f32_to_bf16_rn(v3);
    }
    __builtin_amdgcn_wave_barrier();
  }
#endif
}

#undef ANNUL_MUSE_TREE_NAME
#undef ANNUL_MUSE_TREE_ROWS
