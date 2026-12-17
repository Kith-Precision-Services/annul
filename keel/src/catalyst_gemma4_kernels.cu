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

  __shared__ float s_out[512];
  for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
    s_out[d] = 0.0f;
  }
  __syncthreads();

  float m_run = -1.0e30f;
  float l_run = 0.0f;

  uint32_t k_start = 0u;
  if (sliding_win > 0u && abs_q_pos + 1u > sliding_win) {
    k_start = abs_q_pos + 1u - sliding_win;
  }
  const uint32_t k_end = (kv_len < abs_q_pos + 1u) ? kv_len : (abs_q_pos + 1u);

  for (uint32_t t = k_start; t < k_end; ++t) {
    const uint32_t phys_t = (ring_cap > 0u) ? (t % ring_cap) : t;
    const size_t kv_base = (static_cast<size_t>(phys_t) * n_kv_heads + kv_head) * head_dim;

    float partial = 0.0f;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
      partial = fmaf(q_ptr[d], fp16_bits_to_f32(k_fp16[kv_base + d]), partial);
    }
    const float score = block_reduce_sum(partial) * scale;
    __shared__ float s_score;
    if (threadIdx.x == 0) s_score = score;
    __syncthreads();

    const float sc = s_score;
    const float m_new = fmaxf(m_run, sc);
    const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
    const float w = expf(sc - m_new);
    l_run = fmaf(l_run, alpha, w);

    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
      s_out[d] = fmaf(s_out[d], alpha, w * fp16_bits_to_f32(v_fp16[kv_base + d]));
    }
    __syncthreads();
    m_run = m_new;
  }

  const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
  for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
    out_ptr[d] = s_out[d] * inv_l;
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

// Tiled online-softmax bidirectional vision attention (TILE_Q=32, TILE_K=32, head_dim<=64).
// Grid: ((seq_len + 31)/32, n_heads, 1), Block: (32, 1, 1).
__global__ void gemma4_vision_attn_tiled_f32(const float* __restrict__ q,
                                             const float* __restrict__ k,
                                             const float* __restrict__ v,
                                             const uint32_t* __restrict__ valid_mask,
                                             float* __restrict__ out,
                                             uint32_t seq_len,
                                             uint32_t n_heads,
                                             uint32_t head_dim,
                                             float scale) {
  const uint32_t q_tile = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  if (h >= n_heads || head_dim > 64u) return;

  const uint32_t q_idx = q_tile * 32u + tid;
  const bool q_active = (q_idx < seq_len) && (valid_mask[q_idx] != 0u);

  float q_reg[64];
  float acc[64];
  for (uint32_t d = 0u; d < 64u; ++d) {
    q_reg[d] = 0.0f;
    acc[d] = 0.0f;
  }
  if (q_active) {
    const size_t qb = (static_cast<size_t>(q_idx) * n_heads + h) * head_dim;
    for (uint32_t d = 0u; d < head_dim; ++d) q_reg[d] = q[qb + d];
  }

  __shared__ float s_k[32][64];
  __shared__ float s_v[32][64];
  __shared__ uint32_t s_m[32];

  float m_run = -1.0e30f;
  float l_run = 0.0f;

  for (uint32_t k_start = 0u; k_start < seq_len; k_start += 32u) {
    const uint32_t k_idx = k_start + tid;
    const bool k_valid = (k_idx < seq_len) && (valid_mask[k_idx] != 0u);
    s_m[tid] = k_valid ? 1u : 0u;
    if (k_valid) {
      const size_t kb = (static_cast<size_t>(k_idx) * n_heads + h) * head_dim;
      for (uint32_t d = 0u; d < head_dim; ++d) {
        s_k[tid][d] = k[kb + d];
        s_v[tid][d] = v[kb + d];
      }
    }
    __syncthreads();

    if (q_active) {
      const uint32_t tile_len = ((seq_len - k_start) < 32u) ? (seq_len - k_start) : 32u;
      for (uint32_t j = 0u; j < tile_len; ++j) {
        if (s_m[j] == 0u) continue;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < head_dim; ++d) dot = fmaf(q_reg[d], s_k[j][d], dot);
        const float score = dot * scale;
        const float m_new = fmaxf(m_run, score);
        const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        const float w = expf(score - m_new);
        l_run = fmaf(l_run, alpha, w);
        for (uint32_t d = 0u; d < head_dim; ++d) {
          acc[d] = fmaf(acc[d], alpha, w * s_v[j][d]);
        }
        m_run = m_new;
      }
    }
    __syncthreads();
  }

  if (q_idx < seq_len) {
    const size_t ob = (static_cast<size_t>(q_idx) * n_heads + h) * head_dim;
    const float inv_l = (q_active && l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    for (uint32_t d = 0u; d < head_dim; ++d) out[ob + d] = acc[d] * inv_l;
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

}  // extern "C"
