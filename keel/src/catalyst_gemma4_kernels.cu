// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 NVIDIA CUDA (.cu) Device Kernels for Gemma-4 Text & Multimodal.
// Compiled offline (`nvcc -cubin -arch=sm_86`) and loaded directly via Catalyst-CUDA
// (`libcuda.so.1` cuModuleLoadData + cuLaunchKernel). Zero libcudart, zero libcublas.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stddef.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t h) {
  return __uint_as_float(static_cast<uint32_t>(h) << 16u);
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t h) {
  return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
  __shared__ float s_warp[32];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  val = warp_reduce_sum(val);
  if (lane == 0) s_warp[wid] = val;
  __syncthreads();
  const uint32_t n_warps = (blockDim.x + 31u) >> 5u;
  val = (threadIdx.x < n_warps) ? s_warp[lane] : 0.0f;
  if (wid == 0) val = warp_reduce_sum(val);
  return val;
}


#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gemma4_mma_m16n8k16_f32_bf16(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    const float c[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void gemma4_mma_m16n8k16_f32_f16(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    const float c[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void gemma4_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16;\n"
      :: "r"(smem_addr), "l"(gmem_ptr)
      : "memory");
}

__device__ __forceinline__ void gemma4_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void gemma4_cp_async_wait_all() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
#endif

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint16_t f32_to_fp16_rne(float x) {
  return __half_as_ushort(__float2half_rn(x));
}

// Clean-room FlashAttention-2 FP16 Tensor-Core prefill core (sm_80+: mma.sync.m16n8k16.f32.f16).
// Tile: BR=32 Q-rows x BC=32 K/V-cols, Block=256 (8 warps = 2 along M x 4 along N).
// Exact FP16 K/V, FP32 S/softmax/O accumulation, zero bank conflicts, static SMEM < 41 KiB:
//   HEAD_DIM=256 -> 24.4 KiB SMEM, 32 acc floats/thread (8 m16n8 tiles)
//   HEAD_DIM=512 -> 40.8 KiB SMEM, 64 acc floats/thread (16 m16n8 tiles)
// ROWS: a packed pass. `spans[q_row]` = first and last+1 KV position that query may read, so no
// prompt reads another. Both ends never fall along the pass, as `plan_pack` lays rows out.
template <uint32_t HEAD_DIM, bool ROWS = false>
__device__ __forceinline__ void gemma4_attn_fp16_tc_impl(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_fp16,
    const uint16_t* __restrict__ v_fp16,
    float* __restrict__ out,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t kv_len,
    uint32_t q_pos,
    uint32_t q_rows,
    uint32_t sliding_win,
    uint32_t ring_cap,
    float scale,
    const uint2* __restrict__ spans = nullptr) {
  static_assert(HEAD_DIM == 256u || HEAD_DIM == 512u, "HEAD_DIM must be 256 or 512");
  constexpr uint32_t kDChunks = HEAD_DIM / 64u;
  constexpr uint32_t kOTiles = kDChunks * 2u;

  const uint32_t h = blockIdx.x;
  const uint32_t q_base = blockIdx.y * 32u;
  if (h >= n_q_heads || q_base >= q_rows) return;

  const uint32_t kv_head = h / (n_q_heads / n_kv_heads);
  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;   // 0..7
  const uint32_t lane = tid & 31u;   // 0..31
  const uint32_t gid = lane >> 2u;   // 0..7
  const uint32_t tid4 = lane & 3u;   // 0..3

  const uint32_t wm = (wave >> 2u) * 16u;  // 0 or 16
  const uint32_t wn_idx = wave & 3u;       // 0..3
  const uint32_t wn_s = wn_idx * 8u;       // 0, 8, 16, 24

  __shared__ alignas(16) uint16_t sQ[32][HEAD_DIM + 8u];
  __shared__ alignas(16) union {
    uint16_t kv[32][72];
    float s[32][36];
  } u_kv_s;
  __shared__ alignas(16) uint16_t sP[32][40];
  __shared__ float s_m[32];
  __shared__ float s_l[32];
  __shared__ float s_alpha[32];

  // Cooperative Q[32, HEAD_DIM] F32 -> FP16 load ONCE per CTA (256 threads x 8 elems/chunk).
  const uint32_t lr = tid >> 3u;         // 0..31
  const uint32_t lc = (tid & 7u) * 8u;   // 0, 8, 16, ..., 56
  const bool aligned_q = ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u);
  const bool aligned_k = ((reinterpret_cast<uintptr_t>(k_fp16) & 15u) == 0u);
  const bool aligned_v = ((reinterpret_cast<uintptr_t>(v_fp16) & 15u) == 0u);

  const uint32_t gm_q = q_base + lr;
  if (gm_q < q_rows) {
    const float* q_row_ptr = q + (static_cast<size_t>(gm_q) * n_q_heads + h) * HEAD_DIM;
#pragma unroll
    for (uint32_t dc = 0u; dc < kDChunks; ++dc) {
      const uint32_t d_off = dc * 64u + lc;
      if (aligned_q) {
        const float4 f0 = *reinterpret_cast<const float4*>(q_row_ptr + d_off + 0u);
        const float4 f1 = *reinterpret_cast<const float4*>(q_row_ptr + d_off + 4u);
        sQ[lr][d_off + 0u] = f32_to_fp16_rne(f0.x);
        sQ[lr][d_off + 1u] = f32_to_fp16_rne(f0.y);
        sQ[lr][d_off + 2u] = f32_to_fp16_rne(f0.z);
        sQ[lr][d_off + 3u] = f32_to_fp16_rne(f0.w);
        sQ[lr][d_off + 4u] = f32_to_fp16_rne(f1.x);
        sQ[lr][d_off + 5u] = f32_to_fp16_rne(f1.y);
        sQ[lr][d_off + 6u] = f32_to_fp16_rne(f1.z);
        sQ[lr][d_off + 7u] = f32_to_fp16_rne(f1.w);
      } else {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
          sQ[lr][d_off + j] = f32_to_fp16_rne(q_row_ptr[d_off + j]);
        }
      }
    }
  } else {
#pragma unroll
    for (uint32_t dc = 0u; dc < kDChunks; ++dc) {
      const uint32_t d_off = dc * 64u + lc;
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) sQ[lr][d_off + j] = 0u;
    }
  }

  if (tid < 32u) {
    s_m[tid] = -1.0e30f;
    s_l[tid] = 0.0f;
    s_alpha[tid] = 1.0f;
  }
  __syncthreads();

  float acc[kOTiles][4];
#pragma unroll
  for (uint32_t ti = 0u; ti < kOTiles; ++ti) {
    acc[ti][0] = 0.0f;
    acc[ti][1] = 0.0f;
    acc[ti][2] = 0.0f;
    acc[ti][3] = 0.0f;
  }

  const bool bidir = (sliding_win == 0xFFFFFFFFu);
  const uint32_t q_first_abs = q_pos + q_base;
  const uint32_t q_last_row = ((q_base + 32u) < q_rows) ? (q_base + 31u) : (q_rows - 1u);
  const uint32_t q_last_abs = q_pos + q_last_row;

  uint32_t k_min = 0u;
  if (!bidir && sliding_win > 0u && q_first_abs + 1u > sliding_win) {
    k_min = q_first_abs + 1u - sliding_win;
  }
  uint32_t k_max = bidir ? kv_len
                         : ((kv_len < q_last_abs + 1u) ? kv_len : (q_last_abs + 1u));
  uint2 span0 = make_uint2(0u, 0u), span1 = make_uint2(0u, 0u);  // of the two queries this thread scores
  if (ROWS) {
    k_min = spans[q_base].x;
    k_max = min(spans[q_last_row].y, kv_len);
    if (q_base + wm + gid < q_rows) span0 = spans[q_base + wm + gid];
    if (q_base + wm + gid + 8u < q_rows) span1 = spans[q_base + wm + gid + 8u];
  }

  for (uint32_t k0 = k_min; k0 < k_max; k0 += 32u) {
    // Phase A: S[32, 32] = Q[32, HEAD_DIM] @ K[32, HEAD_DIM]^T
    float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t kt_ld = k0 + lr;
    const bool kt_valid = (kt_ld < k_max);
    const uint32_t phys_ld = kt_valid ? ((ring_cap > 0u) ? (kt_ld % ring_cap) : kt_ld) : 0u;
    const size_t kv_row_base =
        (static_cast<size_t>(phys_ld) * n_kv_heads + kv_head) * HEAD_DIM;

#pragma unroll
    for (uint32_t dc = 0u; dc < kDChunks; ++dc) {
      const uint32_t d0 = dc * 64u;
      if (kt_valid) {
        const uint16_t* kp = k_fp16 + kv_row_base + d0 + lc;
        if (aligned_k) {
          *reinterpret_cast<uint4*>(&u_kv_s.kv[lr][lc]) =
              *reinterpret_cast<const uint4*>(kp);
        } else {
#pragma unroll
          for (uint32_t j = 0u; j < 8u; ++j) u_kv_s.kv[lr][lc + j] = kp[j];
        }
      } else {
        *reinterpret_cast<uint4*>(&u_kv_s.kv[lr][lc]) = make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
      for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
        const uint32_t d2 = ks + tid4 * 2u;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[wm + gid][d0 + d2]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[wm + gid + 8u][d0 + d2]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[wm + gid][d0 + d2 + 8u]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[wm + gid + 8u][d0 + d2 + 8u]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u_kv_s.kv[wn_s + gid][d2]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u_kv_s.kv[wn_s + gid][d2 + 8u]);
        gemma4_mma_m16n8k16_f32_f16(s_acc, a0, a1, a2, a3, b0, b1, s_acc);
      }
#else
      const uint32_t c0 = wn_s + tid4 * 2u;
      for (uint32_t kk = 0u; kk < 64u; ++kk) {
        const float qf0 = fp16_bits_to_f32(sQ[wm + gid][d0 + kk]);
        const float qf1 = fp16_bits_to_f32(sQ[wm + gid + 8u][d0 + kk]);
        const float kf0 = fp16_bits_to_f32(u_kv_s.kv[c0 + 0u][kk]);
        const float kf1 = fp16_bits_to_f32(u_kv_s.kv[c0 + 1u][kk]);
        s_acc[0] = fmaf(qf0, kf0, s_acc[0]);
        s_acc[1] = fmaf(qf0, kf1, s_acc[1]);
        s_acc[2] = fmaf(qf1, kf0, s_acc[2]);
        s_acc[3] = fmaf(qf1, kf1, s_acc[3]);
      }
#endif
      __syncthreads();
    }

    // Phase B: Scale + exact mask -> u_kv_s.s[32][36], then online softmax -> sP[32][40] & s_alpha[32]
    auto mask_score = [&](float raw, uint32_t r_loc, uint32_t c_loc) -> float {
      const uint32_t qr = q_base + r_loc;
      const uint32_t kt = k0 + c_loc;
      bool valid = (qr < q_rows) && (kt < k_max);
      if (ROWS) {
        const uint2 span = (r_loc >= wm + 8u) ? span1 : span0;
        valid = valid && kt >= span.x && kt < span.y;
      } else if (valid && !bidir) {
        const uint32_t abs_q = q_pos + qr;
        if (kt > abs_q) valid = false;
        if (sliding_win > 0u && kt + sliding_win <= abs_q) valid = false;
      }
      return valid ? (raw * scale) : -1.0e30f;
    };

    const uint32_t sc0 = wn_s + tid4 * 2u;
    u_kv_s.s[wm + gid][sc0 + 0u]      = mask_score(s_acc[0], wm + gid,      sc0 + 0u);
    u_kv_s.s[wm + gid][sc0 + 1u]      = mask_score(s_acc[1], wm + gid,      sc0 + 1u);
    u_kv_s.s[wm + gid + 8u][sc0 + 0u] = mask_score(s_acc[2], wm + gid + 8u, sc0 + 0u);
    u_kv_s.s[wm + gid + 8u][sc0 + 1u] = mask_score(s_acc[3], wm + gid + 8u, sc0 + 1u);
    __syncthreads();

    // 8 warps x 4 rows/warp = 32 rows; 32 lanes = BC=32 columns.
#pragma unroll
    for (uint32_t rr = 0u; rr < 4u; ++rr) {
      const uint32_t r = wave * 4u + rr;
      const float sv = u_kv_s.s[r][lane];
      float row_max = sv;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, off));
      }
      if (row_max <= -1.0e29f) {
        sP[r][lane] = 0u;
        if (lane == 0u) s_alpha[r] = 1.0f;
      } else {
        const float m_old = s_m[r];
        const float l_old = s_l[r];
        const float m_new = fmaxf(m_old, row_max);
        const float alpha = (l_old > 0.0f) ? __expf(m_old - m_new) : 0.0f;
        const float p_val = (sv > -1.0e29f) ? __expf(sv - m_new) : 0.0f;
        const float p_sum = warp_reduce_sum(p_val);
        sP[r][lane] = f32_to_fp16_rne(p_val);
        if (lane == 0u) {
          s_m[r] = m_new;
          s_l[r] = fmaf(l_old, alpha, p_sum);
          s_alpha[r] = alpha;
        }
      }
    }
    __syncthreads();

    // Phase C: Rescale O accumulators by s_alpha, then O += P[32, 32] @ V[32, HEAD_DIM]
    const float a0_sc = s_alpha[wm + gid];
    const float a1_sc = s_alpha[wm + gid + 8u];
#pragma unroll
    for (uint32_t ti = 0u; ti < kOTiles; ++ti) {
      acc[ti][0] *= a0_sc;
      acc[ti][1] *= a0_sc;
      acc[ti][2] *= a1_sc;
      acc[ti][3] *= a1_sc;
    }

#pragma unroll
    for (uint32_t dc = 0u; dc < kDChunks; ++dc) {
      const uint32_t d0 = dc * 64u;
      if (kt_valid) {
        const uint16_t* vp = v_fp16 + kv_row_base + d0 + lc;
        if (aligned_v) {
          *reinterpret_cast<uint4*>(&u_kv_s.kv[lr][lc]) =
              *reinterpret_cast<const uint4*>(vp);
        } else {
#pragma unroll
          for (uint32_t j = 0u; j < 8u; ++j) u_kv_s.kv[lr][lc + j] = vp[j];
        }
      } else {
        *reinterpret_cast<uint4*>(&u_kv_s.kv[lr][lc]) = make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
      for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
        const uint32_t c2 = ks + tid4 * 2u;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sP[wm + gid][c2]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sP[wm + gid + 8u][c2]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sP[wm + gid][c2 + 8u]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sP[wm + gid + 8u][c2 + 8u]);
#pragma unroll
        for (uint32_t t = 0u; t < 2u; ++t) {
          const uint32_t vc = wn_idx * 16u + t * 8u + gid;
          const uint32_t b0 = static_cast<uint32_t>(u_kv_s.kv[c2][vc]) |
                              (static_cast<uint32_t>(u_kv_s.kv[c2 + 1u][vc]) << 16u);
          const uint32_t b1 = static_cast<uint32_t>(u_kv_s.kv[c2 + 8u][vc]) |
                              (static_cast<uint32_t>(u_kv_s.kv[c2 + 9u][vc]) << 16u);
          gemma4_mma_m16n8k16_f32_f16(acc[dc * 2u + t], a0, a1, a2, a3, b0, b1,
                                      acc[dc * 2u + t]);
        }
      }
#else
#pragma unroll
      for (uint32_t t = 0u; t < 2u; ++t) {
        const uint32_t vc0 = wn_idx * 16u + t * 8u + tid4 * 2u;
        for (uint32_t cc = 0u; cc < 32u; ++cc) {
          const float pf0 = fp16_bits_to_f32(sP[wm + gid][cc]);
          const float pf1 = fp16_bits_to_f32(sP[wm + gid + 8u][cc]);
          const float vf0 = fp16_bits_to_f32(u_kv_s.kv[cc][vc0 + 0u]);
          const float vf1 = fp16_bits_to_f32(u_kv_s.kv[cc][vc0 + 1u]);
          acc[dc * 2u + t][0] = fmaf(pf0, vf0, acc[dc * 2u + t][0]);
          acc[dc * 2u + t][1] = fmaf(pf0, vf1, acc[dc * 2u + t][1]);
          acc[dc * 2u + t][2] = fmaf(pf1, vf0, acc[dc * 2u + t][2]);
          acc[dc * 2u + t][3] = fmaf(pf1, vf1, acc[dc * 2u + t][3]);
        }
      }
#endif
      __syncthreads();
    }
  }

  // Final epilogue: normalize by 1 / l_run and write FP32 output.
  const uint32_t r0 = wm + gid;
  const uint32_t r1 = r0 + 8u;
  const float inv_l0 = (s_l[r0] > 0.0f) ? (1.0f / s_l[r0]) : 0.0f;
  const float inv_l1 = (s_l[r1] > 0.0f) ? (1.0f / s_l[r1]) : 0.0f;
  const uint32_t gm0 = q_base + r0;
  const uint32_t gm1 = q_base + r1;

#pragma unroll
  for (uint32_t dc = 0u; dc < kDChunks; ++dc) {
#pragma unroll
    for (uint32_t t = 0u; t < 2u; ++t) {
      const uint32_t col0 = dc * 64u + wn_idx * 16u + t * 8u + tid4 * 2u;
      if (gm0 < q_rows) {
        float* op0 = out + (static_cast<size_t>(gm0) * n_q_heads + h) * HEAD_DIM + col0;
        op0[0] = acc[dc * 2u + t][0] * inv_l0;
        op0[1] = acc[dc * 2u + t][1] * inv_l0;
      }
      if (gm1 < q_rows) {
        float* op1 = out + (static_cast<size_t>(gm1) * n_q_heads + h) * HEAD_DIM + col0;
        op1[0] = acc[dc * 2u + t][2] * inv_l1;
        op1[1] = acc[dc * 2u + t][3] * inv_l1;
      }
    }
  }
}

}  // namespace

extern "C" {

// Q8_0 (34 bytes per 32-element block: 2-byte fp16 scale + 32x int8) GEMV/GEMM.
// Grid: (rows, batch, 1), Block: (256, 1, 1).
__global__ void gemma4_gemv_q8_0_f32(const uint8_t* __restrict__ w_q8,
                                      const float* __restrict__ x,
                                      const float* __restrict__ bias,
                                      float* __restrict__ y,
                                      uint32_t rows,
                                      uint32_t cols,
                                      uint32_t batch,
                                      uint32_t out_stride) {
  const uint32_t row = blockIdx.x;
  const uint32_t m = blockIdx.y;
  if (row >= rows || m >= batch) return;

  const uint32_t blocks_per_row = cols >> 5u;
  const size_t row_byte_base = static_cast<size_t>(row) * blocks_per_row * 34ull;
  const float* x_row = x + static_cast<size_t>(m) * cols;

  float acc = 0.0f;
  for (uint32_t b = threadIdx.x; b < blocks_per_row; b += blockDim.x) {
    const uint8_t* blk = w_q8 + row_byte_base + static_cast<size_t>(b) * 34ull;
    const uint16_t d_bits = static_cast<uint16_t>(blk[0]) |
                            (static_cast<uint16_t>(blk[1]) << 8u);
    const float d = fp16_bits_to_f32(d_bits);
    const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
    const float* xb = x_row + (b << 5u);

    float blk_dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      blk_dot = fmaf(static_cast<float>(q[i]), xb[i], blk_dot);
    }
    acc = fmaf(d, blk_dot, acc);
  }

  acc = block_reduce_sum(acc);
  if (threadIdx.x == 0) {
    if (bias != nullptr) acc += bias[row];
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
    y[static_cast<size_t>(m) * stride + row] = acc;
  }
}

// BF16 weight GEMV/GEMM. Grid: (rows, batch, 1), Block: (256, 1, 1).
__global__ void gemma4_gemm_bf16_f32(const uint16_t* __restrict__ w_bf16,
                                     const float* __restrict__ x,
                                     const float* __restrict__ bias,
                                     float* __restrict__ y,
                                     uint32_t rows,
                                     uint32_t cols,
                                     uint32_t batch,
                                     uint32_t out_stride) {
  const uint32_t row = blockIdx.x;
  const uint32_t m = blockIdx.y;
  if (row >= rows || m >= batch) return;

  const uint16_t* w_row = w_bf16 + static_cast<size_t>(row) * cols;
  const float* x_row = x + static_cast<size_t>(m) * cols;

  float acc = 0.0f;
  for (uint32_t k = threadIdx.x; k < cols; k += blockDim.x) {
    acc = fmaf(bf16_bits_to_f32(w_row[k]), x_row[k], acc);
  }
  acc = block_reduce_sum(acc);
  if (threadIdx.x == 0) {
    if (bias != nullptr) acc += bias[row];
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
    y[static_cast<size_t>(m) * stride + row] = acc;
  }
}

// F32 weight GEMV/GEMM. Grid: (rows, batch, 1), Block: (256, 1, 1).
__global__ void gemma4_gemm_f32(const float* __restrict__ w_f32,
                                const float* __restrict__ x,
                                const float* __restrict__ bias,
                                float* __restrict__ y,
                                uint32_t rows,
                                uint32_t cols,
                                uint32_t batch,
                                uint32_t out_stride) {
  const uint32_t row = blockIdx.x;
  const uint32_t m = blockIdx.y;
  if (row >= rows || m >= batch) return;

  const float* w_row = w_f32 + static_cast<size_t>(row) * cols;
  const float* x_row = x + static_cast<size_t>(m) * cols;

  float acc = 0.0f;
  for (uint32_t k = threadIdx.x; k < cols; k += blockDim.x) {
    acc = fmaf(w_row[k], x_row[k], acc);
  }
  acc = block_reduce_sum(acc);
  if (threadIdx.x == 0) {
    if (bias != nullptr) acc += bias[row];
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
    y[static_cast<size_t>(m) * stride + row] = acc;
  }
}

// Tiled FP32 GEMM for batch >= 2 (Engram W_K/W_V & kv_unshare_upper projections).
// Tile: BM=32 x BN=32 x BK=32, Block=(16, 16, 1) -> 2x2 output/thread, 8.4 KiB SMEM, exact FP32.
// Grid: ((rows + 31) / 32, (batch + 31) / 32, 1), Block: (16, 16, 1).
__global__ void __launch_bounds__(256) gemma4_gemm_f32_tiled_f32(
    const float* __restrict__ w_f32,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t out_stride) {
  const uint32_t n_base = blockIdx.x * 32u;
  const uint32_t m_base = blockIdx.y * 32u;
  if (n_base >= rows || m_base >= batch) return;

  const uint32_t tx = threadIdx.x;  // 0..15
  const uint32_t ty = threadIdx.y;  // 0..15

  __shared__ float sA[32][33];  // x tile [BM=32][BK=32]
  __shared__ float sB[32][33];  // w tile [BN=32][BK=32]

  float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

  for (uint32_t k0 = 0u; k0 < cols; k0 += 32u) {
#pragma unroll
    for (uint32_t dm = 0u; dm < 2u; ++dm) {
      const uint32_t rm = ty + dm * 16u;
      const uint32_t gm = m_base + rm;
#pragma unroll
      for (uint32_t dk = 0u; dk < 2u; ++dk) {
        const uint32_t ck = tx + dk * 16u;
        const uint32_t gk = k0 + ck;
        sA[rm][ck] = (gm < batch && gk < cols) ? x[static_cast<size_t>(gm) * cols + gk] : 0.0f;
      }
    }
#pragma unroll
    for (uint32_t dn = 0u; dn < 2u; ++dn) {
      const uint32_t rn = ty + dn * 16u;
      const uint32_t gn = n_base + rn;
#pragma unroll
      for (uint32_t dk = 0u; dk < 2u; ++dk) {
        const uint32_t ck = tx + dk * 16u;
        const uint32_t gk = k0 + ck;
        sB[rn][ck] = (gn < rows && gk < cols) ? w_f32[static_cast<size_t>(gn) * cols + gk] : 0.0f;
      }
    }
    __syncthreads();

#pragma unroll
    for (uint32_t k = 0u; k < 32u; ++k) {
      const float a0 = sA[ty][k];
      const float a1 = sA[ty + 16u][k];
      const float b0 = sB[tx][k];
      const float b1 = sB[tx + 16u][k];
      c00 = fmaf(a0, b0, c00);
      c01 = fmaf(a0, b1, c01);
      c10 = fmaf(a1, b0, c10);
      c11 = fmaf(a1, b1, c11);
    }
    __syncthreads();
  }

  const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
  const uint32_t om0 = m_base + ty;
  const uint32_t om1 = om0 + 16u;
  const uint32_t on0 = n_base + tx;
  const uint32_t on1 = on0 + 16u;
  const float b0 = (bias != nullptr && on0 < rows) ? bias[on0] : 0.0f;
  const float b1 = (bias != nullptr && on1 < rows) ? bias[on1] : 0.0f;
  if (om0 < batch) {
    if (on0 < rows) y[static_cast<size_t>(om0) * stride + on0] = c00 + b0;
    if (on1 < rows) y[static_cast<size_t>(om0) * stride + on1] = c01 + b1;
  }
  if (om1 < batch) {
    if (on0 < rows) y[static_cast<size_t>(om1) * stride + on0] = c10 + b0;
    if (on1 < rows) y[static_cast<size_t>(om1) * stride + on1] = c11 + b1;
  }
}

// Fused Engram context-aware gated residual in-place on GPU hidden states [rows, cols]:
//   inv_rms_h = rsqrt(mean(h^2) + eps)
//   inv_rms_k = rsqrt(mean(k_raw^2) + eps)
//   gate      = sigmoid(dot(h * inv_rms_h * q_norm, k_raw * inv_rms_k * k_norm) * inv_sqrt_h)
//   h        += gate * v_raw
// Grid: (rows, 1, 1), Block: (256, 1, 1).
__global__ void gemma4_engram_gate_f32(float* __restrict__ h_io,
                                       const float* __restrict__ k_raw,
                                       const float* __restrict__ v_raw,
                                       const float* __restrict__ q_norm,
                                       const float* __restrict__ k_norm,
                                       uint32_t rows,
                                       uint32_t cols,
                                       float eps,
                                       float inv_sqrt_h) {
  const uint32_t row = blockIdx.x;
  if (row >= rows) return;

  float* hr = h_io + static_cast<size_t>(row) * cols;
  const float* kr = k_raw + static_cast<size_t>(row) * cols;
  const float* vr = v_raw + static_cast<size_t>(row) * cols;

  float sum_h2 = 0.0f;
  float sum_k2 = 0.0f;
  for (uint32_t j = threadIdx.x; j < cols; j += blockDim.x) {
    const float hv = hr[j];
    const float kv = kr[j];
    sum_h2 = fmaf(hv, hv, sum_h2);
    sum_k2 = fmaf(kv, kv, sum_k2);
  }
  sum_h2 = block_reduce_sum(sum_h2);
  __syncthreads();
  sum_k2 = block_reduce_sum(sum_k2);

  __shared__ float s_inv_rms_h;
  __shared__ float s_inv_rms_k;
  if (threadIdx.x == 0u) {
    s_inv_rms_h = rsqrtf(sum_h2 / static_cast<float>(cols) + eps);
    s_inv_rms_k = rsqrtf(sum_k2 / static_cast<float>(cols) + eps);
  }
  __syncthreads();

  const float inv_rms_h = s_inv_rms_h;
  const float inv_rms_k = s_inv_rms_k;
  float dot = 0.0f;
  for (uint32_t j = threadIdx.x; j < cols; j += blockDim.x) {
    const float qh = hr[j] * inv_rms_h * q_norm[j];
    const float ke = kr[j] * inv_rms_k * k_norm[j];
    dot = fmaf(qh, ke, dot);
  }
  dot = block_reduce_sum(dot);

  __shared__ float s_gate;
  if (threadIdx.x == 0u) {
    const float arg = fminf(fmaxf(-dot * inv_sqrt_h, -80.0f), 80.0f);
    s_gate = 1.0f / (1.0f + expf(arg));
  }
  __syncthreads();

  const float gate = s_gate;
  for (uint32_t j = threadIdx.x; j < cols; j += blockDim.x) {
    hr[j] = fmaf(gate, vr[j], hr[j]);
  }
}

// Fused `engram.v3` context-aware gate + causal depthwise `sconv(k=4)` + `SiLU` + `loop_gamma`
// residual in-place on GPU hidden states [rows, cols]:
//   inv_rms_h   = rsqrt(mean(h^2) + eps)
//   inv_rms_k   = rsqrt(mean(k_raw^2) + eps)
//   scaled_gate = loop_gamma[min(loop_step, 7)] * sigmoid(dot(q_hat, k_hat) * inv_sqrt_h)
//   conv[d]     = sum_{tap=0..3, src=lead+m+tap-3 >= 0} sconv_dw[d*4 + tap] * u_ctx[src, d]
//   h[m, d]    += scaled_gate * silu(conv[d])
// Grid: (rows, 1, 1), Block: (256, 1, 1).
__global__ void gemma4_engram_v3_gate_sconv_f32(
    float* __restrict__ h_io,
    const float* __restrict__ k_raw,
    const float* __restrict__ u_ctx,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ sconv_dw,
    const float* __restrict__ loop_gamma,
    uint32_t rows,
    uint32_t cols,
    uint32_t lead,
    uint32_t k_lead,
    uint32_t loop_step,
    float eps,
    float inv_sqrt_h) {
  const uint32_t row = blockIdx.x;
  if (row >= rows) return;

  float* hr = h_io + static_cast<size_t>(row) * cols;
  const float* kr = k_raw + static_cast<size_t>(k_lead + row) * cols;

  float sum_h2 = 0.0f;
  float sum_k2 = 0.0f;
  for (uint32_t j = threadIdx.x; j < cols; j += blockDim.x) {
    const float hv = hr[j];
    const float kv = kr[j];
    sum_h2 = fmaf(hv, hv, sum_h2);
    sum_k2 = fmaf(kv, kv, sum_k2);
  }
  sum_h2 = block_reduce_sum(sum_h2);
  __syncthreads();
  sum_k2 = block_reduce_sum(sum_k2);

  __shared__ float s_inv_rms_h;
  __shared__ float s_inv_rms_k;
  if (threadIdx.x == 0u) {
    s_inv_rms_h = rsqrtf(sum_h2 / static_cast<float>(cols) + eps);
    s_inv_rms_k = rsqrtf(sum_k2 / static_cast<float>(cols) + eps);
  }
  __syncthreads();

  const float inv_rms_h = s_inv_rms_h;
  const float inv_rms_k = s_inv_rms_k;
  float dot = 0.0f;
  for (uint32_t j = threadIdx.x; j < cols; j += blockDim.x) {
    const float qh = hr[j] * inv_rms_h * q_norm[j];
    const float ke = kr[j] * inv_rms_k * k_norm[j];
    dot = fmaf(qh, ke, dot);
  }
  dot = block_reduce_sum(dot);

  __shared__ float s_scaled_gate;
  if (threadIdx.x == 0u) {
    const float arg = fminf(fmaxf(-dot * inv_sqrt_h, -80.0f), 80.0f);
    const float alpha = 1.0f / (1.0f + expf(arg));
    const uint32_t k_idx = (loop_step < 8u) ? loop_step : 7u;
    s_scaled_gate = loop_gamma[k_idx] * alpha;
  }
  __syncthreads();

  const float scaled_gate = s_scaled_gate;
  const int32_t r = static_cast<int32_t>(lead + row);
  for (uint32_t d = threadIdx.x; d < cols; d += blockDim.x) {
    const float* scw = sconv_dw + static_cast<size_t>(d) * 4u;
    float conv = 0.0f;
#pragma unroll
    for (int32_t tap = 0; tap < 4; ++tap) {
      const int32_t src = r + tap - 3;
      if (src >= 0) {
        conv = fmaf(scw[tap], u_ctx[static_cast<size_t>(src) * cols + d], conv);
      }
    }
    const float carg = fminf(fmaxf(-conv, -80.0f), 80.0f);
    const float silu_v = conv / (1.0f + expf(carg));
    hr[d] = fmaf(scaled_gate, silu_v, hr[d]);
  }
}

// Scaled / unscaled RMSNorm. mode: 0 = F32 weight, 1 = unscaled, 2 = BF16 weight.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
__global__ void gemma4_rmsnorm_f32(const float* __restrict__ x,
                                   const void* __restrict__ w,
                                   float* __restrict__ y,
                                   uint32_t rows,
                                   uint32_t cols,
                                   uint32_t mode,
                                   float eps) {
  const uint32_t row = blockIdx.x;
  if (row >= rows) return;

  const float* xr = x + static_cast<size_t>(row) * cols;
  float* yr = y + static_cast<size_t>(row) * cols;

  float sq = 0.0f;
  for (uint32_t j = threadIdx.x; j < cols; j += blockDim.x) {
    const float v = xr[j];
    sq = fmaf(v, v, sq);
  }
  sq = block_reduce_sum(sq);

  __shared__ float s_inv_rms;
  if (threadIdx.x == 0) {
    s_inv_rms = rsqrtf(sq / static_cast<float>(cols) + eps);
  }
  __syncthreads();

  const float inv_rms = s_inv_rms;
  const float* wf32 = static_cast<const float*>(w);
  const uint16_t* wbf16 = static_cast<const uint16_t*>(w);
  for (uint32_t j = threadIdx.x; j < cols; j += blockDim.x) {
    float scale = 1.0f;
    if (mode == 0u && wf32 != nullptr) scale = wf32[j];
    else if (mode == 2u && wbf16 != nullptr) scale = bf16_bits_to_f32(wbf16[j]);
    yr[j] = xr[j] * inv_rms * scale;
  }
}

// Dual-mode text RoPE + 2D axial vision RoPE.
// mode == 0: default (head_dim=256, rotary_dim=256, theta=10000)
// mode == 1: proportional (head_dim=512, rotary_dim=128, theta=1e6)
// mode == 2: 2D axial H-H-W-W (head_dim=64, rotary_dim=32, theta=100, pos=[2*tok])
// Grid: ((pairs + 127)/128, num_heads, num_tokens), Block: (128, 1, 1).
__global__ void gemma4_rope_f32(float* __restrict__ qk,
                                const int32_t* __restrict__ pos,
                                uint32_t num_tokens,
                                uint32_t num_heads,
                                uint32_t head_dim,
                                uint32_t rotary_dim,
                                uint32_t mode,
                                float theta) {
  const uint32_t pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t head = blockIdx.y;
  const uint32_t tok = blockIdx.z;
  if (tok >= num_tokens || head >= num_heads) return;

  float* base = qk + (static_cast<size_t>(tok) * num_heads + head) * head_dim;

  if (mode == 2u) {
    const uint32_t half_spatial = rotary_dim >> 1u;
    if (pair_idx >= rotary_dim) return;
    const bool is_y = (pair_idx >= half_spatial);
    const uint32_t local_pair = is_y ? (pair_idx - half_spatial) : pair_idx;
    const int32_t raw_coord = is_y ? pos[tok * 2u + 1u] : pos[tok * 2u + 0u];
    const int32_t coord = raw_coord > 0 ? raw_coord : 0;
    const float freq = 1.0f / powf(theta, static_cast<float>(2u * local_pair) /
                                              static_cast<float>(rotary_dim));
    const float angle = static_cast<float>(coord) * freq;
    float s = 0.0f, c = 0.0f;
    sincosf(angle, &s, &c);
    float* seg = base + (is_y ? rotary_dim : 0u);
    const float x0 = seg[local_pair];
    const float x1 = seg[half_spatial + local_pair];
    seg[local_pair] = x0 * c - x1 * s;
    seg[half_spatial + local_pair] = x0 * s + x1 * c;
    return;
  }

  const uint32_t half_rot = rotary_dim >> 1u;
  if (pair_idx >= half_rot) return;
  const float denom = (mode == 1u) ? static_cast<float>(head_dim)
                                   : static_cast<float>(rotary_dim);
  const float freq = 1.0f / powf(theta, static_cast<float>(2u * pair_idx) / denom);
  const float angle = static_cast<float>(pos[tok]) * freq;
  float s = 0.0f, c = 0.0f;
  sincosf(angle, &s, &c);
  const uint32_t half_hd = head_dim >> 1u;
  const float x0 = base[pair_idx];
  const float x1 = base[half_hd + pair_idx];
  base[pair_idx] = x0 * c - x1 * s;
  base[half_hd + pair_idx] = x0 * s + x1 * c;
}

// Dual-head-dim (256 sliding / 512 full) MQA/GQA attention over FP16 KV cache.
// Grid: (n_q_heads, q_rows, 1), Block: (128, 1, 1).
__global__ void gemma4_attn_fp16_f32(const float* __restrict__ q,
                                     const uint16_t* __restrict__ k_fp16,
                                     const uint16_t* __restrict__ v_fp16,
                                     float* __restrict__ out,
                                     uint32_t n_q_heads,
                                     uint32_t n_kv_heads,
                                     uint32_t head_dim,
                                     uint32_t kv_len,
                                     uint32_t q_pos,
                                     uint32_t sliding_win,
                                     uint32_t ring_cap,
                                     float scale) {
  const uint32_t h = blockIdx.x;
  const uint32_t q_row = blockIdx.y;
  if (h >= n_q_heads) return;

  const uint32_t kv_head = h / (n_q_heads / n_kv_heads);
  const float* q_ptr = q + (static_cast<size_t>(q_row) * n_q_heads + h) * head_dim;
  float* out_ptr = out + (static_cast<size_t>(q_row) * n_q_heads + h) * head_dim;
  const uint32_t abs_q_pos = q_pos + q_row;

  // Keep Q and output accumulator in registers (head_dim <= 512, Block=128 -> <= 4 elems/thread!).
  float q_reg[4] = {0.f, 0.f, 0.f, 0.f};
  float acc[4]   = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint32_t d = threadIdx.x + i * 128u;
    if (d < head_dim) q_reg[i] = q_ptr[d] * scale;
  }

  float m_run = -1.0e30f;
  float l_run = 0.0f;

  const bool bidir = (sliding_win == 0xFFFFFFFFu);
  uint32_t k_start = 0u;
  if (!bidir && sliding_win > 0u && abs_q_pos + 1u > sliding_win) {
    k_start = abs_q_pos + 1u - sliding_win;
  }
  const uint32_t k_end = bidir ? kv_len
                               : ((kv_len < abs_q_pos + 1u) ? kv_len : (abs_q_pos + 1u));

  __shared__ float s_score;
  for (uint32_t t = k_start; t < k_end; ++t) {
    const uint32_t phys_t = (ring_cap > 0u) ? (t % ring_cap) : t;
    const size_t kv_base = (static_cast<size_t>(phys_t) * n_kv_heads + kv_head) * head_dim;

    float partial = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      const uint32_t d = threadIdx.x + i * 128u;
      if (d < head_dim) partial = fmaf(q_reg[i], fp16_bits_to_f32(k_fp16[kv_base + d]), partial);
    }
    const float score = block_reduce_sum(partial);
    if (threadIdx.x == 0u) s_score = score;
    __syncthreads();

    const float sc = s_score;
    const float m_new = fmaxf(m_run, sc);
    const float alpha = (l_run > 0.0f) ? __expf(m_run - m_new) : 0.0f;
    const float w = __expf(sc - m_new);
    l_run = fmaf(l_run, alpha, w);
    m_run = m_new;

#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      const uint32_t d = threadIdx.x + i * 128u;
      if (d < head_dim) acc[i] = fmaf(acc[i], alpha, w * fp16_bits_to_f32(v_fp16[kv_base + d]));
    }
  }

  const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
#pragma unroll
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint32_t d = threadIdx.x + i * 128u;
    if (d < head_dim) out_ptr[d] = acc[i] * inv_l;
  }
}

// Zero-barrier warp-per-Q-row MQA/GQA attention over FP16 KV cache (4 warps = 4 Q-rows/CTA).
// Requires even head_dim <= 512 (256 sliding / 512 full). Uses coalesced half2 loads and
// warp_reduce_sum (0 __syncthreads(), 0 SMEM) with exact sliding_win==0xFFFFFFFFu bidir support.
// Grid: (n_q_heads, (q_rows + 3) / 4, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 4) gemma4_attn_fp16_warp_f32(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_fp16,
    const uint16_t* __restrict__ v_fp16,
    float* __restrict__ out,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t kv_len,
    uint32_t q_pos,
    uint32_t q_rows,
    uint32_t sliding_win,
    uint32_t ring_cap,
    float scale) {
  const uint32_t h = blockIdx.x;
  const uint32_t warp_id = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t q_row = blockIdx.y * 4u + warp_id;
  if (h >= n_q_heads || q_row >= q_rows) return;

  const uint32_t kv_head = h / (n_q_heads / n_kv_heads);
  const float* q_ptr = q + (static_cast<size_t>(q_row) * n_q_heads + h) * head_dim;
  float* out_ptr = out + (static_cast<size_t>(q_row) * n_q_heads + h) * head_dim;
  const uint32_t abs_q_pos = q_pos + q_row;
  const uint32_t half_hd = head_dim >> 1u;

  const bool bidir = (sliding_win == 0xFFFFFFFFu);
  uint32_t k_start = 0u;
  if (!bidir && sliding_win > 0u && abs_q_pos + 1u > sliding_win) {
    k_start = abs_q_pos + 1u - sliding_win;
  }
  const uint32_t k_end = bidir ? kv_len
                               : ((kv_len < abs_q_pos + 1u) ? kv_len : (abs_q_pos + 1u));

  float q0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float q1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
  for (uint32_t i = 0u; i < 8u; ++i) {
    const uint32_t p = lane + i * 32u;
    if (p < half_hd) {
      q0[i] = q_ptr[p * 2u + 0u] * scale;
      q1[i] = q_ptr[p * 2u + 1u] * scale;
    }
  }

  float m_run = -1.0e30f;
  float l_run = 0.0f;

  if (head_dim == 512u) {
    for (uint32_t t = k_start; t < k_end; ++t) {
      const uint32_t phys_t = (ring_cap > 0u) ? (t % ring_cap) : t;
      const size_t kv_base = (static_cast<size_t>(phys_t) * n_kv_heads + kv_head) * 512u;
      const __half2* k2 = reinterpret_cast<const __half2*>(k_fp16 + kv_base);
      const __half2* v2 = reinterpret_cast<const __half2*>(v_fp16 + kv_base);

      float partial = 0.0f;
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        const float2 kf = __half22float2(k2[lane + i * 32u]);
        partial = fmaf(q0[i], kf.x, fmaf(q1[i], kf.y, partial));
      }
      const float sc = warp_reduce_sum(partial);
      const float m_new = fmaxf(m_run, sc);
      const float alpha = (l_run > 0.0f) ? __expf(m_run - m_new) : 0.0f;
      const float w = __expf(sc - m_new);
      l_run = fmaf(l_run, alpha, w);
      m_run = m_new;

#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        const float2 vf = __half22float2(v2[lane + i * 32u]);
        acc0[i] = fmaf(acc0[i], alpha, w * vf.x);
        acc1[i] = fmaf(acc1[i], alpha, w * vf.y);
      }
    }
  } else if (head_dim == 256u) {
    for (uint32_t t = k_start; t < k_end; ++t) {
      const uint32_t phys_t = (ring_cap > 0u) ? (t % ring_cap) : t;
      const size_t kv_base = (static_cast<size_t>(phys_t) * n_kv_heads + kv_head) * 256u;
      const __half2* k2 = reinterpret_cast<const __half2*>(k_fp16 + kv_base);
      const __half2* v2 = reinterpret_cast<const __half2*>(v_fp16 + kv_base);

      float partial = 0.0f;
#pragma unroll
      for (uint32_t i = 0u; i < 4u; ++i) {
        const float2 kf = __half22float2(k2[lane + i * 32u]);
        partial = fmaf(q0[i], kf.x, fmaf(q1[i], kf.y, partial));
      }
      const float sc = warp_reduce_sum(partial);
      const float m_new = fmaxf(m_run, sc);
      const float alpha = (l_run > 0.0f) ? __expf(m_run - m_new) : 0.0f;
      const float w = __expf(sc - m_new);
      l_run = fmaf(l_run, alpha, w);
      m_run = m_new;

#pragma unroll
      for (uint32_t i = 0u; i < 4u; ++i) {
        const float2 vf = __half22float2(v2[lane + i * 32u]);
        acc0[i] = fmaf(acc0[i], alpha, w * vf.x);
        acc1[i] = fmaf(acc1[i], alpha, w * vf.y);
      }
    }
  } else {
    for (uint32_t t = k_start; t < k_end; ++t) {
      const uint32_t phys_t = (ring_cap > 0u) ? (t % ring_cap) : t;
      const size_t kv_base = (static_cast<size_t>(phys_t) * n_kv_heads + kv_head) * head_dim;
      const __half2* k2 = reinterpret_cast<const __half2*>(k_fp16 + kv_base);
      const __half2* v2 = reinterpret_cast<const __half2*>(v_fp16 + kv_base);

      float partial = 0.0f;
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t p = lane + i * 32u;
        if (p < half_hd) {
          const float2 kf = __half22float2(k2[p]);
          partial = fmaf(q0[i], kf.x, fmaf(q1[i], kf.y, partial));
        }
      }
      const float sc = warp_reduce_sum(partial);
      const float m_new = fmaxf(m_run, sc);
      const float alpha = (l_run > 0.0f) ? __expf(m_run - m_new) : 0.0f;
      const float w = __expf(sc - m_new);
      l_run = fmaf(l_run, alpha, w);
      m_run = m_new;

#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t p = lane + i * 32u;
        if (p < half_hd) {
          const float2 vf = __half22float2(v2[p]);
          acc0[i] = fmaf(acc0[i], alpha, w * vf.x);
          acc1[i] = fmaf(acc1[i], alpha, w * vf.y);
        }
      }
    }
  }

  const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
#pragma unroll
  for (uint32_t i = 0u; i < 8u; ++i) {
    const uint32_t p = lane + i * 32u;
    if (p < half_hd) {
      out_ptr[p * 2u + 0u] = acc0[i] * inv_l;
      out_ptr[p * 2u + 1u] = acc1[i] * inv_l;
    }
  }
}

// FlashAttention-2 FP16 Tensor-Core prefill entry points (head_dim=256 sliding & 512 full).
// Grid: (n_q_heads, (q_rows + 31) / 32, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 2) gemma4_attn_fp16_tc_d256_f32(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_fp16,
    const uint16_t* __restrict__ v_fp16,
    float* __restrict__ out,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t /*head_dim*/,
    uint32_t kv_len,
    uint32_t q_pos,
    uint32_t q_rows,
    uint32_t sliding_win,
    uint32_t ring_cap,
    float scale) {
  gemma4_attn_fp16_tc_impl<256u>(
      q, k_fp16, v_fp16, out, n_q_heads, n_kv_heads,
      kv_len, q_pos, q_rows, sliding_win, ring_cap, scale);
}

__global__ void __launch_bounds__(256) gemma4_attn_fp16_tc_d512_f32(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_fp16,
    const uint16_t* __restrict__ v_fp16,
    float* __restrict__ out,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t /*head_dim*/,
    uint32_t kv_len,
    uint32_t q_pos,
    uint32_t q_rows,
    uint32_t sliding_win,
    uint32_t ring_cap,
    float scale) {
  gemma4_attn_fp16_tc_impl<512u>(
      q, k_fp16, v_fp16, out, n_q_heads, n_kv_heads,
      kv_len, q_pos, q_rows, sliding_win, ring_cap, scale);
}

// The same tiles for a packed pass: bounds per query instead of a position and a window.
__global__ void __launch_bounds__(256, 2) gemma4_attn_rows_tc_d256_f32(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_fp16,
    const uint16_t* __restrict__ v_fp16,
    const uint2* __restrict__ spans,
    float* __restrict__ out,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t kv_len,
    uint32_t q_rows,
    float scale) {
  gemma4_attn_fp16_tc_impl<256u, true>(
      q, k_fp16, v_fp16, out, n_q_heads, n_kv_heads, kv_len, 0u, q_rows, 0u, 0u, scale, spans);
}

__global__ void __launch_bounds__(256) gemma4_attn_rows_tc_d512_f32(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_fp16,
    const uint16_t* __restrict__ v_fp16,
    const uint2* __restrict__ spans,
    float* __restrict__ out,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t kv_len,
    uint32_t q_rows,
    float scale) {
  gemma4_attn_fp16_tc_impl<512u, true>(
      q, k_fp16, v_fp16, out, n_q_heads, n_kv_heads, kv_len, 0u, q_rows, 0u, 0u, scale, spans);
}

// On-GPU layout & gather helpers (exact mirror of gemma4_layout_ops.comp):
//   mode == 0: PLE transpose [M, n_l, ple_d] -> [n_l, dst_layer_stride]
//              (d0=M, d1=n_l, d2=ple_d, d3=dst_layer_stride)
//   mode == 1: Row gather dst[(dst_row_off + q) * dim + d] = src[idx[q] * dim + d]
//              (d0=Q, d1=dim, d2=dst_row_off)
//   mode == 2: PLE row gather dst[li * dst_layer_stride + (dst_row_off + q) * ple_d + d]
//              = src[(idx[q] * n_l + li) * ple_d + d]
//              (d0=Q, d1=n_l, d2=ple_d, d3=dst_layer_stride, d4=dst_row_off)
// Grid: ((total_elems + 255) / 256, 1, 1), Block: (256, 1, 1).
__global__ void gemma4_layout_ops_f32(const float* __restrict__ src_data,
                                      const uint32_t* __restrict__ idx_data,
                                      float* __restrict__ dst_data,
                                      uint32_t mode,
                                      uint32_t d0,
                                      uint32_t d1,
                                      uint32_t d2,
                                      uint32_t d3,
                                      uint32_t d4) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (mode == 0u) {
    const uint32_t total = d0 * d1 * d2;
    if (i >= total) return;
    const uint32_t d = i % d2;
    const uint32_t tmp = i / d2;
    const uint32_t li = tmp % d1;
    const uint32_t m = tmp / d1;
    dst_data[static_cast<size_t>(li) * d3 + static_cast<size_t>(m) * d2 + d] = src_data[i];
  } else if (mode == 1u) {
    const uint32_t total = d0 * d1;
    if (i >= total) return;
    const uint32_t q = i / d1;
    const uint32_t d = i % d1;
    const uint32_t src_row = idx_data[q];
    dst_data[static_cast<size_t>(d2 + q) * d1 + d] =
        src_data[static_cast<size_t>(src_row) * d1 + d];
  } else if (mode == 2u) {
    const uint32_t total = d0 * d1 * d2;
    if (i >= total) return;
    const uint32_t d = i % d2;
    const uint32_t tmp = i / d2;
    const uint32_t li = tmp % d1;
    const uint32_t q = tmp / d1;
    const uint32_t src_row = idx_data[q];
    dst_data[static_cast<size_t>(li) * d3 + static_cast<size_t>(d4 + q) * d2 + d] =
        src_data[(static_cast<size_t>(src_row) * d1 + li) * d2 + d];
  }
}

// Elementwise GeGLU / SiLU-mul / Scaled residual add / ClippableLinear clamp.
// mode == 0: GeGLU (gelu_tanh(a) * b)
// mode == 1: SiLU-mul (silu(a) * b)
// mode == 2: a + p0 * b
// mode == 3: clamp(a, p0, p1)
__global__ void gemma4_elementwise_f32(const float* __restrict__ a,
                                       const float* __restrict__ b,
                                       float* __restrict__ out,
                                       uint32_t count,
                                       uint32_t mode,
                                       float p0,
                                       float p1) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float av = a[i];
  if (mode == 0u) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float inner = fminf(fmaxf(kSqrt2OverPi * (av + kCoeff * av * av * av), -10.0f), 10.0f);
    const float gelu = 0.5f * av * (1.0f + tanhf(inner));
    out[i] = gelu * b[i];
  } else if (mode == 1u) {
    out[i] = (av / (1.0f + expf(-av))) * b[i];
  } else if (mode == 2u) {
    out[i] = fmaf(p0, b[i], av);
  } else {
    out[i] = fminf(fmaxf(av, p0), p1);
  }
}

// Tiled online-softmax bidirectional vision attention (4 warps/CTA = 4 Q-rows/CTA,
// 32 lanes x 2 dims/lane = 64 head_dim in registers -> 0 bytes stack frame, 0 spills!).
// Grid: ((seq_len + 3)/4, n_heads, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 4) gemma4_vision_attn_tiled_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const uint32_t* __restrict__ valid_mask,
    float* __restrict__ out,
    uint32_t seq_len,
    uint32_t n_heads,
    uint32_t head_dim,
    float scale) {
  const uint32_t h = blockIdx.y;
  if (h >= n_heads || head_dim > 64u) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;   // 0..3 (4 Q rows per CTA)
  const uint32_t lane = tid & 31u;   // 0..31 (2 dims per lane: lane, lane+32)
  const uint32_t q_idx = blockIdx.x * 4u + wave;
  const bool q_active = (q_idx < seq_len) && (valid_mask[q_idx] != 0u);

  const uint32_t d0 = lane;
  const uint32_t d1 = lane + 32u;
  float q0 = 0.0f, q1 = 0.0f;
  float a0 = 0.0f, a1 = 0.0f;
  if (q_active) {
    const size_t qb = (static_cast<size_t>(q_idx) * n_heads + h) * head_dim;
    if (d0 < head_dim) q0 = q[qb + d0];
    if (d1 < head_dim) q1 = q[qb + d1];
  }

  __shared__ float s_k[32][65];
  __shared__ float s_v[32][65];
  __shared__ uint32_t s_m[32];

  float m_run = -1.0e30f;
  float l_run = 0.0f;

  // Cooperative tile load mapping: 128 threads load 32 tokens x 64 dims = 2048 floats (16/thread).
  const uint32_t ld_tok = tid >> 2u;         // 0..31
  const uint32_t ld_d0  = (tid & 3u) * 16u;  // 0, 16, 32, 48

  for (uint32_t k_start = 0u; k_start < seq_len; k_start += 32u) {
    const uint32_t k_idx = k_start + ld_tok;
    const bool k_valid = (k_idx < seq_len) && (valid_mask[k_idx] != 0u);
    if ((tid & 3u) == 0u) s_m[ld_tok] = k_valid ? 1u : 0u;
    if (k_valid) {
      const size_t kb = (static_cast<size_t>(k_idx) * n_heads + h) * head_dim;
      if (head_dim == 64u) {
        const float4 k0 = *reinterpret_cast<const float4*>(k + kb + ld_d0 + 0u);
        const float4 k1 = *reinterpret_cast<const float4*>(k + kb + ld_d0 + 4u);
        const float4 k2 = *reinterpret_cast<const float4*>(k + kb + ld_d0 + 8u);
        const float4 k3 = *reinterpret_cast<const float4*>(k + kb + ld_d0 + 12u);
        const float4 v0 = *reinterpret_cast<const float4*>(v + kb + ld_d0 + 0u);
        const float4 v1 = *reinterpret_cast<const float4*>(v + kb + ld_d0 + 4u);
        const float4 v2 = *reinterpret_cast<const float4*>(v + kb + ld_d0 + 8u);
        const float4 v3 = *reinterpret_cast<const float4*>(v + kb + ld_d0 + 12u);
        s_k[ld_tok][ld_d0 + 0] = k0.x; s_k[ld_tok][ld_d0 + 1] = k0.y; s_k[ld_tok][ld_d0 + 2] = k0.z; s_k[ld_tok][ld_d0 + 3] = k0.w;
        s_k[ld_tok][ld_d0 + 4] = k1.x; s_k[ld_tok][ld_d0 + 5] = k1.y; s_k[ld_tok][ld_d0 + 6] = k1.z; s_k[ld_tok][ld_d0 + 7] = k1.w;
        s_k[ld_tok][ld_d0 + 8] = k2.x; s_k[ld_tok][ld_d0 + 9] = k2.y; s_k[ld_tok][ld_d0 + 10] = k2.z; s_k[ld_tok][ld_d0 + 11] = k2.w;
        s_k[ld_tok][ld_d0 + 12] = k3.x; s_k[ld_tok][ld_d0 + 13] = k3.y; s_k[ld_tok][ld_d0 + 14] = k3.z; s_k[ld_tok][ld_d0 + 15] = k3.w;
        s_v[ld_tok][ld_d0 + 0] = v0.x; s_v[ld_tok][ld_d0 + 1] = v0.y; s_v[ld_tok][ld_d0 + 2] = v0.z; s_v[ld_tok][ld_d0 + 3] = v0.w;
        s_v[ld_tok][ld_d0 + 4] = v1.x; s_v[ld_tok][ld_d0 + 5] = v1.y; s_v[ld_tok][ld_d0 + 6] = v1.z; s_v[ld_tok][ld_d0 + 7] = v1.w;
        s_v[ld_tok][ld_d0 + 8] = v2.x; s_v[ld_tok][ld_d0 + 9] = v2.y; s_v[ld_tok][ld_d0 + 10] = v2.z; s_v[ld_tok][ld_d0 + 11] = v2.w;
        s_v[ld_tok][ld_d0 + 12] = v3.x; s_v[ld_tok][ld_d0 + 13] = v3.y; s_v[ld_tok][ld_d0 + 14] = v3.z; s_v[ld_tok][ld_d0 + 15] = v3.w;
      } else {
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
          const uint32_t dd = ld_d0 + j;
          s_k[ld_tok][dd] = (dd < head_dim) ? k[kb + dd] : 0.0f;
          s_v[ld_tok][dd] = (dd < head_dim) ? v[kb + dd] : 0.0f;
        }
      }
    }
    __syncthreads();

    if (q_active) {
      const uint32_t tile_len = ((seq_len - k_start) < 32u) ? (seq_len - k_start) : 32u;
      for (uint32_t j = 0u; j < tile_len; ++j) {
        if (s_m[j] == 0u) continue;
        float partial = fmaf(q0, s_k[j][d0], q1 * s_k[j][d1]);
        const float dot = warp_reduce_sum(partial);
        const float score = dot * scale;
        const float m_new = fmaxf(m_run, score);
        const float alpha = (l_run > 0.0f) ? __expf(m_run - m_new) : 0.0f;
        const float w = __expf(score - m_new);
        l_run = fmaf(l_run, alpha, w);
        a0 = fmaf(a0, alpha, w * s_v[j][d0]);
        a1 = fmaf(a1, alpha, w * s_v[j][d1]);
        m_run = m_new;
      }
    }
    __syncthreads();
  }

  if (q_idx < seq_len) {
    const size_t ob = (static_cast<size_t>(q_idx) * n_heads + h) * head_dim;
    const float inv_l = (q_active && l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    if (d0 < head_dim) out[ob + d0] = a0 * inv_l;
    if (d1 < head_dim) out[ob + d1] = a1 * inv_l;
  }
}

// Audio conformer causal depthwise 1D convolution (k = 5, left_pad = 4).
// Grid: ((seq_len + 31)/32, (hidden + 7)/8, 1), Block: (32, 8, 1).
__global__ void gemma4_audio_lconv1d_f32(const float* __restrict__ x,
                                         const float* __restrict__ dw_weight,
                                         const uint8_t* __restrict__ valid_mask,
                                         float* __restrict__ out,
                                         uint32_t seq_len,
                                         uint32_t hidden,
                                         uint32_t kernel_size) {
  const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t c = blockIdx.y * blockDim.y + threadIdx.y;
  if (t >= seq_len || c >= hidden) return;

  if (valid_mask != nullptr && valid_mask[t] == 0u) {
    out[static_cast<size_t>(t) * hidden + c] = 0.0f;
    return;
  }

  float sum = 0.0f;
  const uint32_t left_pad = kernel_size - 1u;
  for (uint32_t k = 0u; k < kernel_size; ++k) {
    const int32_t src_t = static_cast<int32_t>(t) - static_cast<int32_t>(left_pad) +
                          static_cast<int32_t>(k);
    if (src_t >= 0 && static_cast<uint32_t>(src_t) < seq_len) {
      if (valid_mask == nullptr || valid_mask[src_t] != 0u) {
        const float xv = x[static_cast<size_t>(src_t) * hidden + c];
        const float wv = dw_weight[static_cast<size_t>(c) * kernel_size + k];
        sum = fmaf(xv, wv, sum);
      }
    }
  }
  out[static_cast<size_t>(t) * hidden + c] = sum;
}


// Vectorized BF16 GEMV for batch == 1 (1 warp/row, 8 rows/CTA, 128-bit coalesced loads).
// Grid: ((rows + 7) / 8, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) gemma4_gemv_bf16_vec_f32(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t out_stride) {
  const uint32_t wave = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 8u + wave;
  if (row >= rows) return;

  const uint16_t* w_row = w_bf16 + static_cast<size_t>(row) * cols;
  float acc = 0.0f;
  const bool vec8 = ((cols & 7u) == 0u) &&
                    (((reinterpret_cast<uintptr_t>(w_row) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u);
  if (vec8) {
    const uint32_t n8 = cols >> 3u;
    const uint4* wv = reinterpret_cast<const uint4*>(w_row);
    const float4* xv = reinterpret_cast<const float4*>(x);
    for (uint32_t i = lane; i < n8; i += 32u) {
      const uint4 w4 = wv[i];
      const float4 x0 = xv[i * 2u + 0u];
      const float4 x1 = xv[i * 2u + 1u];
      acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(w4.x & 0xFFFFu)), x0.x, acc);
      acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(w4.x >> 16u)),    x0.y, acc);
      acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(w4.y & 0xFFFFu)), x0.z, acc);
      acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(w4.y >> 16u)),    x0.w, acc);
      acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(w4.z & 0xFFFFu)), x1.x, acc);
      acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(w4.z >> 16u)),    x1.y, acc);
      acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(w4.w & 0xFFFFu)), x1.z, acc);
      acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(w4.w >> 16u)),    x1.w, acc);
    }
  } else {
    for (uint32_t k = lane; k < cols; k += 32u) {
      acc = fmaf(bf16_bits_to_f32(w_row[k]), x[k], acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) {
    if (bias != nullptr) acc += bias[row];
    (void)out_stride;
    y[row] = acc;
  }
}

// Tiled BF16 Tensor Core GEMM for batch >= 2 (sm_80+: mma.sync.m16n8k16.f32.bf16.bf16.f32).
// Tile: BM=32 x BN=64 x BK=32, Block=128 (4 warps = 2x2 -> 16x32/warp = 1x4 tiles, 0 spills!).
// Grid: ((rows + 63) / 64, (batch + 31) / 32, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 4) gemma4_gemm_bf16_tc_f32(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t out_stride) {
  const uint32_t n_base = blockIdx.x * 64u;
  const uint32_t m_base = blockIdx.y * 32u;
  if (n_base >= rows || m_base >= batch) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;   // 0..3
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2u;   // 0..7
  const uint32_t tid4 = lane & 3u;   // 0..3
  const uint32_t wm = (wave >> 1u) * 16u;  // 0, 16
  const uint32_t wn = (wave & 1u) * 32u;   // 0, 32

  // Padded stride 36 avoids bank conflicts (6.75 KiB static SMEM -> high occupancy).
  __shared__ alignas(16) uint16_t sA[32][36];
  __shared__ alignas(16) uint16_t sB[64][36];

  float acc[4][4] = {
      {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}
  };

  const uint32_t lr = tid >> 2u;       // 0..31
  const uint32_t lc = (tid & 3u) * 8u; // 0, 8, 16, 24
  const bool aligned_x = ((cols & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
  const bool aligned_w = ((cols & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(w_bf16) & 15u) == 0u);

  for (uint32_t k0 = 0u; k0 < cols; k0 += 32u) {
    // Load A[32][32] FP32 -> BF16
    const uint32_t gm = m_base + lr;
    if (gm < batch) {
      const float* xp = x + static_cast<size_t>(gm) * cols + k0 + lc;
      if (aligned_x && (k0 + lc + 8u <= cols)) {
        const float4 f0 = *reinterpret_cast<const float4*>(xp + 0);
        const float4 f1 = *reinterpret_cast<const float4*>(xp + 4);
        sA[lr][lc + 0] = f32_to_bf16_rne(f0.x);
        sA[lr][lc + 1] = f32_to_bf16_rne(f0.y);
        sA[lr][lc + 2] = f32_to_bf16_rne(f0.z);
        sA[lr][lc + 3] = f32_to_bf16_rne(f0.w);
        sA[lr][lc + 4] = f32_to_bf16_rne(f1.x);
        sA[lr][lc + 5] = f32_to_bf16_rne(f1.y);
        sA[lr][lc + 6] = f32_to_bf16_rne(f1.z);
        sA[lr][lc + 7] = f32_to_bf16_rne(f1.w);
      } else {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
          sA[lr][lc + j] = (k0 + lc + j < cols) ? f32_to_bf16_rne(xp[j]) : 0u;
        }
      }
    } else {
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) sA[lr][lc + j] = 0u;
    }

    // Load B[64][32] BF16 (2 passes of 32 rows)
#pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
      const uint32_t rn = lr + p * 32u;
      const uint32_t gn = n_base + rn;
      if (gn < rows) {
        const uint16_t* wp = w_bf16 + static_cast<size_t>(gn) * cols + k0 + lc;
        if (aligned_w && (k0 + lc + 8u <= cols)) {
          const uint4 w4 = *reinterpret_cast<const uint4*>(wp);
          uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sB[rn][lc]);
          dst32[0] = w4.x; dst32[1] = w4.y; dst32[2] = w4.z; dst32[3] = w4.w;
        } else {
#pragma unroll
          for (uint32_t j = 0u; j < 8u; ++j) {
            sB[rn][lc + j] = (k0 + lc + j < cols) ? wp[j] : 0u;
          }
        }
      } else {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) sB[rn][lc + j] = 0u;
      }
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
    for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
      const uint32_t c2 = ks + tid4 * 2u;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[wm + gid][c2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[wm + gid + 8u][c2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[wm + gid][c2 + 8u]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[wm + gid + 8u][c2 + 8u]);
#pragma unroll
      for (uint32_t t = 0u; t < 4u; ++t) {
        const uint32_t br = wn + t * 8u + gid;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[br][c2]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[br][c2 + 8u]);
        gemma4_mma_m16n8k16_f32_bf16(acc[t], a0, a1, a2, a3, b0, b1, acc[t]);
      }
    }
#else
    for (uint32_t t = 0u; t < 4u; ++t) {
      const uint32_t c0 = wn + t * 8u + tid4 * 2u;
      for (uint32_t kk = 0u; kk < 32u; ++kk) {
        const float af0 = bf16_bits_to_f32(sA[wm + gid][kk]);
        const float af1 = bf16_bits_to_f32(sA[wm + gid + 8u][kk]);
        const float bf0 = bf16_bits_to_f32(sB[c0 + 0u][kk]);
        const float bf1 = bf16_bits_to_f32(sB[c0 + 1u][kk]);
        acc[t][0] = fmaf(af0, bf0, acc[t][0]);
        acc[t][1] = fmaf(af0, bf1, acc[t][1]);
        acc[t][2] = fmaf(af1, bf0, acc[t][2]);
        acc[t][3] = fmaf(af1, bf1, acc[t][3]);
      }
    }
#endif
    __syncthreads();
  }

  const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
  const uint32_t om0 = m_base + wm + gid;
  const uint32_t om1 = om0 + 8u;
#pragma unroll
  for (uint32_t t = 0u; t < 4u; ++t) {
    const uint32_t on0 = n_base + wn + t * 8u + tid4 * 2u;
    const uint32_t on1 = on0 + 1u;
    const float b0 = (bias != nullptr && on0 < rows) ? bias[on0] : 0.0f;
    const float b1 = (bias != nullptr && on1 < rows) ? bias[on1] : 0.0f;
    if (om0 < batch) {
      if (on0 < rows) y[static_cast<size_t>(om0) * stride + on0] = acc[t][0] + b0;
      if (on1 < rows) y[static_cast<size_t>(om0) * stride + on1] = acc[t][1] + b1;
    }
    if (om1 < batch) {
      if (on0 < rows) y[static_cast<size_t>(om1) * stride + on0] = acc[t][2] + b0;
      if (on1 < rows) y[static_cast<size_t>(om1) * stride + on1] = acc[t][3] + b1;
    }
  }
}

// Large-tile double-buffered BF16 Tensor-Core GEMM for prefill (batch >= 48 && rows >= 128).
// Tile: BM=64 x BN=128 x BK=32, Block=256 (8 warps = 2x4 -> 32x32/warp = 2x4 m16n8 tiles,
// 32 acc floats/thread, 30.0 KiB static SMEM, cp.async.cg 16B DMA for B, 8-row L2 swizzle).
// Grid: ((rows + 127) / 128, (batch + 63) / 64, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 2) gemma4_gemm_bf16_tc_64x128_f32(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t out_stride) {
  // 8-row CTA L2 swizzle: consecutive CTAs traverse 8 M-tiles per N-tile for B reuse in L2.
  const uint32_t grid_n = gridDim.x;
  const uint32_t grid_m = gridDim.y;
  const uint32_t cta_id = blockIdx.y * grid_n + blockIdx.x;
  constexpr uint32_t kGroupM = 8u;
  const uint32_t group_size = kGroupM * grid_n;
  const uint32_t group_id = cta_id / group_size;
  const uint32_t first_m = group_id * kGroupM;
  const uint32_t rem_m = grid_m - first_m;
  const uint32_t group_m = (rem_m < kGroupM) ? rem_m : kGroupM;
  const uint32_t in_group = cta_id - group_id * group_size;
  const uint32_t tile_m = first_m + (in_group % group_m);
  const uint32_t tile_n = in_group / group_m;

  const uint32_t m_base = tile_m * 64u;
  const uint32_t n_base = tile_n * 128u;
  if (n_base >= rows || m_base >= batch) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;   // 0..7
  const uint32_t lane = tid & 31u;   // 0..31
  const uint32_t gid = lane >> 2u;   // 0..7
  const uint32_t tid4 = lane & 3u;   // 0..3
  const uint32_t wm = (wave >> 2u) * 32u;  // 0, 32
  const uint32_t wn = (wave & 3u) * 32u;   // 0, 32, 64, 96

  // Stride 40 halfs = 80 bytes: 16-byte aligned for every row (cp.async.cg safe!) AND 0 bank conflicts!
  __shared__ alignas(16) uint16_t sA[2][64][40];
  __shared__ alignas(16) uint16_t sB[2][128][40];

  float acc[2][4][4];
#pragma unroll
  for (uint32_t mi = 0u; mi < 2u; ++mi) {
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
      acc[mi][ni][0] = 0.0f;
      acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f;
      acc[mi][ni][3] = 0.0f;
    }
  }

  const uint32_t lr = tid >> 2u;         // 0..63
  const uint32_t lc = (tid & 3u) * 8u;   // 0, 8, 16, 24
  const bool aligned_x = ((cols & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
  const bool aligned_w = ((cols & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(w_bf16) & 15u) == 0u);
  const uint32_t num_tiles = (cols + 31u) / 32u;

  auto load_a_stage = [&](uint32_t st, uint32_t k0) {
    const uint32_t gm = m_base + lr;
    if (gm < batch) {
      const float* xp = x + static_cast<size_t>(gm) * cols + k0 + lc;
      if (aligned_x && (k0 + lc + 8u <= cols)) {
        const float4 f0 = *reinterpret_cast<const float4*>(xp + 0);
        const float4 f1 = *reinterpret_cast<const float4*>(xp + 4);
        sA[st][lr][lc + 0] = f32_to_bf16_rne(f0.x);
        sA[st][lr][lc + 1] = f32_to_bf16_rne(f0.y);
        sA[st][lr][lc + 2] = f32_to_bf16_rne(f0.z);
        sA[st][lr][lc + 3] = f32_to_bf16_rne(f0.w);
        sA[st][lr][lc + 4] = f32_to_bf16_rne(f1.x);
        sA[st][lr][lc + 5] = f32_to_bf16_rne(f1.y);
        sA[st][lr][lc + 6] = f32_to_bf16_rne(f1.z);
        sA[st][lr][lc + 7] = f32_to_bf16_rne(f1.w);
      } else {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
          sA[st][lr][lc + j] = (k0 + lc + j < cols) ? f32_to_bf16_rne(xp[j]) : 0u;
        }
      }
    } else {
      *reinterpret_cast<uint4*>(&sA[st][lr][lc]) = make_uint4(0u, 0u, 0u, 0u);
    }
  };

  auto load_b_stage = [&](uint32_t st, uint32_t k0) {
#pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
      const uint32_t rn = lr + p * 64u;
      const uint32_t gn = n_base + rn;
      if (gn < rows) {
        const uint16_t* wp = w_bf16 + static_cast<size_t>(gn) * cols + k0 + lc;
        if (aligned_w && (k0 + lc + 8u <= cols)) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          gemma4_cp_async_cg_16(&sB[st][rn][lc], wp);
#else
          *reinterpret_cast<uint4*>(&sB[st][rn][lc]) = *reinterpret_cast<const uint4*>(wp);
#endif
        } else {
#pragma unroll
          for (uint32_t j = 0u; j < 8u; ++j) {
            sB[st][rn][lc + j] = (k0 + lc + j < cols) ? wp[j] : 0u;
          }
        }
      } else {
        *reinterpret_cast<uint4*>(&sB[st][rn][lc]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    gemma4_cp_async_commit();
#endif
  };

  if (num_tiles > 0u) {
    // Prologue: issue async B[0] DMA, overlap A[0] FP32->BF16 conversion, then wait.
    load_b_stage(0u, 0u);
    load_a_stage(0u, 0u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    gemma4_cp_async_wait_all();
#endif
    __syncthreads();

    for (uint32_t t_idx = 0u; t_idx < num_tiles; ++t_idx) {
      const uint32_t cur = t_idx & 1u;
      const uint32_t nxt = cur ^ 1u;
      const bool has_next = (t_idx + 1u < num_tiles);

      // Prefetch B[nxt] asynchronously while Tensor Cores compute on stage `cur`!
      if (has_next) {
        load_b_stage(nxt, (t_idx + 1u) * 32u);
      }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
      for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
        const uint32_t c2 = ks + tid4 * 2u;
        uint32_t a_reg[2][4];
#pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
          const uint32_t mr = wm + mi * 16u + gid;
          a_reg[mi][0] = *reinterpret_cast<const uint32_t*>(&sA[cur][mr][c2]);
          a_reg[mi][1] = *reinterpret_cast<const uint32_t*>(&sA[cur][mr + 8u][c2]);
          a_reg[mi][2] = *reinterpret_cast<const uint32_t*>(&sA[cur][mr][c2 + 8u]);
          a_reg[mi][3] = *reinterpret_cast<const uint32_t*>(&sA[cur][mr + 8u][c2 + 8u]);
        }
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
          const uint32_t br = wn + ni * 8u + gid;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[cur][br][c2]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[cur][br][c2 + 8u]);
#pragma unroll
          for (uint32_t mi = 0u; mi < 2u; ++mi) {
            gemma4_mma_m16n8k16_f32_bf16(
                acc[mi][ni], a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                b0, b1, acc[mi][ni]);
          }
        }
      }
#else
      for (uint32_t mi = 0u; mi < 2u; ++mi) {
        const uint32_t mr = wm + mi * 16u + gid;
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
          const uint32_t c0 = wn + ni * 8u + tid4 * 2u;
          for (uint32_t kk = 0u; kk < 32u; ++kk) {
            const float af0 = bf16_bits_to_f32(sA[cur][mr][kk]);
            const float af1 = bf16_bits_to_f32(sA[cur][mr + 8u][kk]);
            const float bf0 = bf16_bits_to_f32(sB[cur][c0 + 0u][kk]);
            const float bf1 = bf16_bits_to_f32(sB[cur][c0 + 1u][kk]);
            acc[mi][ni][0] = fmaf(af0, bf0, acc[mi][ni][0]);
            acc[mi][ni][1] = fmaf(af0, bf1, acc[mi][ni][1]);
            acc[mi][ni][2] = fmaf(af1, bf0, acc[mi][ni][2]);
            acc[mi][ni][3] = fmaf(af1, bf1, acc[mi][ni][3]);
          }
        }
      }
#endif

      if (has_next) {
        load_a_stage(nxt, (t_idx + 1u) * 32u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        gemma4_cp_async_wait_all();
#endif
        __syncthreads();
      }
    }
  }

  const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
#pragma unroll
  for (uint32_t mi = 0u; mi < 2u; ++mi) {
    const uint32_t om0 = m_base + wm + mi * 16u + gid;
    const uint32_t om1 = om0 + 8u;
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
      const uint32_t on0 = n_base + wn + ni * 8u + tid4 * 2u;
      const uint32_t on1 = on0 + 1u;
      const float b0 = (bias != nullptr && on0 < rows) ? bias[on0] : 0.0f;
      const float b1 = (bias != nullptr && on1 < rows) ? bias[on1] : 0.0f;
      if (om0 < batch) {
        if (on0 < rows) y[static_cast<size_t>(om0) * stride + on0] = acc[mi][ni][0] + b0;
        if (on1 < rows) y[static_cast<size_t>(om0) * stride + on1] = acc[mi][ni][1] + b1;
      }
      if (om1 < batch) {
        if (on0 < rows) y[static_cast<size_t>(om1) * stride + on0] = acc[mi][ni][2] + b0;
        if (on1 < rows) y[static_cast<size_t>(om1) * stride + on1] = acc[mi][ni][3] + b1;
      }
    }
  }
}

// Pack F32 K/V activations into FP16 at ring-buffered cache positions (exact match to gemma4_kv_write.comp).
// Grid: (((head_dim / 2) + 127) / 128, n_kv_heads, num_tokens), Block: (128, 1, 1).
__global__ void gemma4_kv_write_fp16(
    const float* __restrict__ k_f32,
    const float* __restrict__ v_f32,
    uint16_t* __restrict__ k_fp16,
    uint16_t* __restrict__ v_fp16,
    uint32_t num_tokens,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t pos_start,
    uint32_t ring_cap) {
  const uint32_t pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t kv_head = blockIdx.y;
  const uint32_t tok = blockIdx.z;
  const uint32_t half_hd = head_dim >> 1u;
  if (tok >= num_tokens || kv_head >= n_kv_heads || pair_idx >= half_hd) return;

  const size_t src_idx = (static_cast<size_t>(tok) * n_kv_heads + kv_head) * head_dim +
                         static_cast<size_t>(pair_idx) * 2u;
  const uint32_t abs_pos = pos_start + tok;
  const uint32_t phys_t = (ring_cap > 0u) ? (abs_pos % ring_cap) : abs_pos;
  const size_t dst_idx = (static_cast<size_t>(phys_t) * n_kv_heads + kv_head) * head_dim +
                         static_cast<size_t>(pair_idx) * 2u;

  k_fp16[dst_idx + 0u] = __half_as_ushort(__float2half_rn(k_f32[src_idx + 0u]));
  k_fp16[dst_idx + 1u] = __half_as_ushort(__float2half_rn(k_f32[src_idx + 1u]));
  v_fp16[dst_idx + 0u] = __half_as_ushort(__float2half_rn(v_f32[src_idx + 0u]));
  v_fp16[dst_idx + 1u] = __half_as_ushort(__float2half_rn(v_f32[src_idx + 1u]));
}

// Final logit softcapping in-place: data[i] = cap * tanhf(data[i] / cap).
// Grid: ((count + 255) / 256, 1, 1), Block: (256, 1, 1).
__global__ void gemma4_softcap_f32(float* __restrict__ data,
                                   uint32_t count,
                                   float cap) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  data[i] = cap * tanhf(data[i] / cap);
}

}  // extern "C"
