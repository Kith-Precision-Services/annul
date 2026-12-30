// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Annul — Dory 2.0 Sturmian FITQ2 CUDA + Host C++20 GGUF Packer.
//
// Compiles cleanly with zero external library dependencies:
//   nvcc -O3 -std=c++20 -arch=sm_80 -Ikeel/include tools/dory2_fitq2_pack.cu -o dory2_fitq2_pack
//
// Supports:
//   - BF16 / F32 / F16 sharded Safetensors (`--model <dir>`)
//   - Raw per-tensor F32 directory + stock Safetensors fallback (`--weights-f32-dir --stock-fallback`)
//   - Optional activation Hessians (`--hessian-dir`) with Block-16 Reverse-LDLQ + multi-damping
//     Cholesky selection + H-weighted row-scale refit, with clean identity-Hessian fallback
//   - Full Dory 2.0 Sturmian schedule matrix (`greedy`, `ostrowski_sqrt3`, `kolmo_sqrt3`,
//     `elr_loop_sturmian`) and component knobs (`--gqa-mode`, `--loop-adapter-mode`, `--mouth-mode`)
//   - Streaming GGUF v3 output (`general.architecture = "dory2"`, `kps.mixa.format = "fitq2_dory2_v1"`)
//     keeping GPU VRAM strictly <= 4.0 GiB (typically < 1.2 GiB).

#include "kps/keel/dory2_fitq2_codec.hpp"
#include "kps/keel/dory2_natural_forms_fitq2.hpp"
#include "kps/keel/dory2_relu2_equalize_and_sensitivity.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using namespace kps::keel::dory2;
using namespace kps::keel::dory2_fitq2;

namespace {

#define CUDA_CHECK(call)                                                                     \
  do {                                                                                       \
    cudaError_t err__ = (call);                                                              \
    if (err__ != cudaSuccess) {                                                              \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                     \
                   cudaGetErrorString(err__));                                               \
      std::exit(1);                                                                          \
    }                                                                                        \
  } while (0)

// ============================================================================
// 1. CUDA Kernels: Hadamard-128, Tail-Biting Beam Viterbi, Row Refit, Q8/Q6/SGEMM
// ============================================================================

__device__ __forceinline__ std::uint32_t float_to_sortable_u32(float f) noexcept {
  const std::uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float sortable_u32_to_float(std::uint32_t u) noexcept {
  return __uint_as_float((u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u);
}

// Deterministic Viterbi candidate sort key:
//   bits [63:32] = sortable FP32 cost
//   bits [31:10] = deterministic tie-break (j << 12) | (sym & 0xFFF)  (19 bits, unique per step)
//   bits [9:0]   = original candidate buffer index pos (< 512)
__device__ __forceinline__ std::uint64_t pack_viterbi_cand_key(float cost, int j,
                                                               std::uint32_t sym,
                                                               int pos) noexcept {
  const std::uint32_t det_key = (static_cast<std::uint32_t>(j) << 12u) | (sym & 0xFFFu);
  const std::uint32_t low32 = (det_key << 10u) | (static_cast<std::uint32_t>(pos) & 0x3FFu);
  return (static_cast<std::uint64_t>(float_to_sortable_u32(cost)) << 32u) |
         static_cast<std::uint64_t>(low32);
}

__device__ __forceinline__ void block_bitonic_sort_u64(std::uint64_t* arr, int n_pow2, int tid,
                                                       int nthreads) {
  const int lane = tid & 31;
  // Stages k = 2..32 inside warp registers (ZERO __syncthreads()!).
  for (int base = tid & ~31; base < n_pow2; base += nthreads) {
    const int idx = base + lane;
    std::uint64_t v = arr[idx];
    for (int k = 2; k <= 32 && k <= n_pow2; k <<= 1) {
      const bool asc = ((idx & k) == 0);
      for (int j = k >> 1; j > 0; j >>= 1) {
        const std::uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<std::uint32_t>(v), j);
        const std::uint32_t hi =
            __shfl_xor_sync(0xFFFFFFFFu, static_cast<std::uint32_t>(v >> 32u), j);
        const std::uint64_t ov = (static_cast<std::uint64_t>(hi) << 32u) | lo;
        const bool partner_hi = ((lane ^ j) > lane);
        const bool take_min = (partner_hi == asc);
        v = take_min ? ((v < ov) ? v : ov) : ((v > ov) ? v : ov);
      }
    }
    arr[idx] = v;
  }
  __syncthreads();
  for (int k = 64; k <= n_pow2; k <<= 1) {
    for (int j = k >> 1; j >= 32; j >>= 1) {
      for (int i = tid; i < n_pow2; i += nthreads) {
        const int ix = i ^ j;
        if (ix > i) {
          const std::uint64_t a = arr[i];
          const std::uint64_t b = arr[ix];
          if ((a > b) == ((i & k) == 0)) {
            arr[i] = b;
            arr[ix] = a;
          }
        }
      }
      __syncthreads();
    }
    // Tail j = 16..1 inside warp registers (ZERO __syncthreads()!).
    for (int base = tid & ~31; base < n_pow2; base += nthreads) {
      const int idx = base + lane;
      std::uint64_t v = arr[idx];
      const bool asc = ((idx & k) == 0);
      for (int j = 16; j > 0; j >>= 1) {
        const std::uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<std::uint32_t>(v), j);
        const std::uint32_t hi =
            __shfl_xor_sync(0xFFFFFFFFu, static_cast<std::uint32_t>(v >> 32u), j);
        const std::uint64_t ov = (static_cast<std::uint64_t>(hi) << 32u) | lo;
        const bool partner_hi = ((lane ^ j) > lane);
        const bool take_min = (partner_hi == asc);
        v = take_min ? ((v < ov) ? v : ov) : ((v > ov) ? v : ov);
      }
      arr[idx] = v;
    }
    __syncthreads();
  }
}

// Parallel deduplication + top-K beam compaction (supports K_BEAM up to 128 and nt = 128 or 256!).
template <int K_BEAM, int CAND_CAP>
__device__ __forceinline__ int compact_unique_beam(const std::uint64_t* cand_sort,
                                                   const std::uint32_t* cand_g,
                                                   const std::uint32_t* cand_bt, int cnt,
                                                   float* b_cost, std::uint32_t* b_g,
                                                   std::uint32_t* bt_row, int tid, int nt,
                                                   std::uint32_t* s_ord_g, int* s_next_k) {
  constexpr int kMaxCheck = (2 * K_BEAM <= 256) ? (2 * K_BEAM) : 256;
  constexpr int kNumWarps = (kMaxCheck + 31) / 32;  // 4 for K_BEAM<=64, 8 for K_BEAM==128
  const int check_n = (cnt < kMaxCheck) ? cnt : kMaxCheck;

  for (int i = tid; i < check_n; i += nt) {
    const int orig = static_cast<int>(cand_sort[i] & 0x3FFull);
    s_ord_g[i] = cand_g[orig];
  }
  __syncthreads();

  __shared__ std::uint8_t s_uniq[256];
  __shared__ std::uint8_t s_prefix_in_warp[256];
  __shared__ int warp_tot[8];
  const int lane = tid & 31;

  for (int base = 0; base < kMaxCheck; base += nt) {
    const int i = base + tid;
    bool is_uniq = false;
    if (i < check_n) {
      const std::uint32_t my_g = s_ord_g[i];
      is_uniq = true;
      for (int j = 0; j < i; ++j) {
        if (s_ord_g[j] == my_g) {
          is_uniq = false;
          break;
        }
      }
    }
    const unsigned mask = __ballot_sync(0xFFFFFFFFu, is_uniq);
    const int chunk_wid = i >> 5;
    if (i < kMaxCheck) {
      s_uniq[i] = is_uniq ? 1u : 0u;
      s_prefix_in_warp[i] = static_cast<std::uint8_t>(__popc(mask & ((1u << lane) - 1u)));
    }
    if (lane == 31 && chunk_wid < kNumWarps) {
      warp_tot[chunk_wid] = __popc(mask);
    }
  }
  __syncthreads();

  for (int base = 0; base < kMaxCheck; base += nt) {
    const int i = base + tid;
    if (i < check_n && s_uniq[i] != 0u) {
      const int chunk_wid = i >> 5;
      int wbase = 0;
      for (int w = 0; w < chunk_wid; ++w) wbase += warp_tot[w];
      const int out_pos = wbase + static_cast<int>(s_prefix_in_warp[i]);
      if (out_pos < K_BEAM) {
        const std::uint64_t kv = cand_sort[i];
        const int orig = static_cast<int>(kv & 0x3FFull);
        b_cost[out_pos] = sortable_u32_to_float(static_cast<std::uint32_t>(kv >> 32u));
        b_g[out_pos] = s_ord_g[i];
        bt_row[out_pos] = cand_bt[orig];
      }
    }
  }
  if (tid == 0) {
    int tot_u = 0;
    for (int w = 0; w < kNumWarps; ++w) tot_u += warp_tot[w];
    *s_next_k = (tot_u < K_BEAM) ? tot_u : K_BEAM;
  }
  __syncthreads();
  return *s_next_k;
}

__global__ void had128_fwd_kernel(const float* __restrict__ w_in, const float* __restrict__ suh,
                                  float* __restrict__ w_rot, int rows, int cols) {
  __shared__ float s[128];
  const int r = blockIdx.x;
  const int blk = blockIdx.y;
  const int tid = threadIdx.x;
  if (r >= rows) return;
  const int c = blk * 128 + tid;
  const int idx = r * cols + c;
  s[tid] = w_in[idx] * suh[c];
  __syncthreads();

  for (int h = 1; h < 128; h <<= 1) {
    const int partner = tid ^ h;
    const float a = s[tid];
    const float b = s[partner];
    __syncthreads();
    s[tid] = (tid < partner) ? (a + b) : (b - a);
    __syncthreads();
  }
  w_rot[idx] = s[tid] * 0.08838834764831844f;  // 1 / sqrt(128)
}

__global__ void had128_inv_kernel(const float* __restrict__ w_rot, const float* __restrict__ suh,
                                  float* __restrict__ w_out, int rows, int cols) {
  __shared__ float s[128];
  const int r = blockIdx.x;
  const int blk = blockIdx.y;
  const int tid = threadIdx.x;
  if (r >= rows) return;
  const int c = blk * 128 + tid;
  const int idx = r * cols + c;
  s[tid] = w_rot[idx];
  __syncthreads();

  for (int h = 1; h < 128; h <<= 1) {
    const int partner = tid ^ h;
    const float a = s[tid];
    const float b = s[partner];
    __syncthreads();
    s[tid] = (tid < partner) ? (a + b) : (b - a);
    __syncthreads();
  }
  w_out[idx] = s[tid] * 0.08838834764831844f * suh[c];
}

__global__ void compute_row_rms_kernel(const float* __restrict__ w_rot, float* __restrict__ s_row,
                                       int rows, int cols, float gamma) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  double ss = 0.0;
  const float* row = w_rot + static_cast<std::size_t>(r) * cols;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const double v = static_cast<double>(row[c]);
    ss += v * v;
  }
  // Warp reduction
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
  __shared__ double warp_ss[8];
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) warp_ss[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    const int nw = blockDim.x >> 5;
    double tot = (lane < nw) ? warp_ss[lane] : 0.0;
    for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
    if (lane == 0) {
      const float rms = static_cast<float>(sqrt(tot / static_cast<double>(cols)));
      s_row[r] = (rms > 1e-12f && isfinite(rms)) ? (rms * gamma) : 1.0f;
    }
  }
}

__global__ void pack_all_tiles_norm_kernel(const float* __restrict__ w_rot,
                                           const float* __restrict__ s_row,
                                           float* __restrict__ x_tiles, int rows, int cols) {
  const int tr = rows / 16;
  const int tc = cols / 16;
  const int tile_idx = blockIdx.x;
  if (tile_idx >= tr * tc) return;
  const int rt = tile_idx / tc;
  const int ct = tile_idx % tc;
  const int tid = threadIdx.x;  // 0..255
  const int lr = tid >> 4;
  const int lc = tid & 15;
  const int r = rt * 16 + lr;
  const int c = ct * 16 + lc;
  x_tiles[static_cast<std::size_t>(tile_idx) * 256u + tid] =
      w_rot[static_cast<std::size_t>(r) * cols + c] / s_row[r];
}

__global__ void unpack_all_tiles_scale_kernel(const float* __restrict__ dec_tiles,
                                              const float* __restrict__ s_row,
                                              float* __restrict__ q_rot, int rows, int cols) {
  const int tr = rows / 16;
  const int tc = cols / 16;
  const int tile_idx = blockIdx.x;
  if (tile_idx >= tr * tc) return;
  const int rt = tile_idx / tc;
  const int ct = tile_idx % tc;
  const int tid = threadIdx.x;
  const int lr = tid >> 4;
  const int lc = tid & 15;
  const int r = rt * 16 + lr;
  const int c = ct * 16 + lc;
  q_rot[static_cast<std::size_t>(r) * cols + c] =
      dec_tiles[static_cast<std::size_t>(tile_idx) * 256u + tid] * s_row[r];
}

// Block-LDLQ 16-col strip prepare: solve X_b @ U_{b,b} = W_acc[:, c0..c1], output normalized x_strip.
__global__ void ldlq_prep_strip_kernel(const float* __restrict__ w_rot,
                                       const float* __restrict__ w_acc,
                                       const float* __restrict__ u_mat,
                                       const float* __restrict__ s_row,
                                       float* __restrict__ x_strip, int rows, int cols, int c0) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const int rt = r >> 4;
  const int lr = r & 15;
  const float inv_s = 1.0f / s_row[r];
  const float* wr = w_rot + static_cast<std::size_t>(r) * cols + c0;
  const float* ar = w_acc + static_cast<std::size_t>(r) * cols + c0;
  float x16[16];
  for (int j = 0; j < 16; ++j) {
    float v = ar[j];
    for (int i = 0; i < j; ++i) {
      v -= x16[i] * u_mat[static_cast<std::size_t>(c0 + i) * cols + (c0 + j)];
    }
    x16[j] = v;
    x_strip[static_cast<std::size_t>(rt) * 256u + lr * 16 + j] = (wr[j] + v) * inv_s;
  }
}

// Block-LDLQ 16-col strip scatter: store tile words, q_rot, e_panel, and in-panel W_acc update.
__global__ void ldlq_scatter_strip_kernel(const float* __restrict__ w_rot,
                                          const float* __restrict__ dec_strip,
                                          const float* __restrict__ s_row,
                                          const float* __restrict__ u_mat,
                                          float* __restrict__ q_rot, float* __restrict__ w_acc,
                                          float* __restrict__ e_panel, int rows, int cols, int c0,
                                          int p_off, int panel_end, int b_panel) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const int rt = r >> 4;
  const int lr = r & 15;
  const float s = s_row[r];
  const float* wr = w_rot + static_cast<std::size_t>(r) * cols + c0;
  const float* dec = dec_strip + static_cast<std::size_t>(rt) * 256u + lr * 16;
  float* qr = q_rot + static_cast<std::size_t>(r) * cols + c0;
  float* ep = e_panel + static_cast<std::size_t>(r) * b_panel + p_off;
  float e16[16];
  for (int lc = 0; lc < 16; ++lc) {
    const float qv = dec[lc] * s;
    qr[lc] = qv;
    e16[lc] = wr[lc] - qv;
    ep[lc] = e16[lc];
  }
  const int c1 = c0 + 16;
  const int in_panel_rest = panel_end - c1;
  if (in_panel_rest > 0) {
    float* wa = w_acc + static_cast<std::size_t>(r) * cols + c1;
    for (int k = 0; k < 16; ++k) {
      const float ek = e16[k];
      if (ek == 0.0f) continue;
      const float* urow = u_mat + static_cast<std::size_t>(c0 + k) * cols + c1;
      for (int j = 0; j < in_panel_rest; ++j) wa[j] += ek * urow[j];
    }
  }
}

// Block-128 parallel LDLQ strip prepare: all (rows, n_blk) run in parallel for local_ct in 0..7!
__global__ void ldlq_prep_blk128_strip_kernel(const float* __restrict__ w_rot,
                                              const float* __restrict__ w_acc,
                                              const float* __restrict__ u_blk128,
                                              const float* __restrict__ s_row,
                                              float* __restrict__ x_strip, int rows, int cols,
                                              int local_ct) {
  const int n_blk = cols >> 7;
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;
  if (r >= rows || b >= n_blk) return;
  const int rt = r >> 4;
  const int lr = r & 15;
  const int lc0 = local_ct << 4;
  const int c0 = (b << 7) + lc0;
  const float inv_s = 1.0f / s_row[r];
  const float* wr = w_rot + static_cast<std::size_t>(r) * cols + c0;
  const float* ar = w_acc + static_cast<std::size_t>(r) * cols + c0;
  const float* ub = u_blk128 + static_cast<std::size_t>(b) * 16384u;
  float x16[16];
  for (int j = 0; j < 16; ++j) {
    float v = ar[j];
    for (int i = 0; i < j; ++i) v -= x16[i] * ub[(lc0 + i) * 128 + (lc0 + j)];
    x16[j] = v;
    x_strip[static_cast<std::size_t>(rt * n_blk + b) * 256u + lr * 16 + j] = (wr[j] + v) * inv_s;
  }
}

// Block-128 parallel LDLQ strip scatter: stores q_rot and propagates error within each 128-wide block.
__global__ void ldlq_scatter_blk128_strip_kernel(const float* __restrict__ w_rot,
                                                 const float* __restrict__ dec_strip,
                                                 const float* __restrict__ s_row,
                                                 const float* __restrict__ u_blk128,
                                                 float* __restrict__ q_rot,
                                                 float* __restrict__ w_acc, int rows, int cols,
                                                 int local_ct) {
  const int n_blk = cols >> 7;
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;
  if (r >= rows || b >= n_blk) return;
  const int rt = r >> 4;
  const int lr = r & 15;
  const int lc0 = local_ct << 4;
  const int lc1 = lc0 + 16;
  const int c0 = (b << 7) + lc0;
  const float s = s_row[r];
  const float* wr = w_rot + static_cast<std::size_t>(r) * cols + c0;
  const float* dec = dec_strip + static_cast<std::size_t>(rt * n_blk + b) * 256u + lr * 16;
  float* qr = q_rot + static_cast<std::size_t>(r) * cols + c0;
  float e16[16];
  for (int lc = 0; lc < 16; ++lc) {
    const float qv = dec[lc] * s;
    qr[lc] = qv;
    e16[lc] = wr[lc] - qv;
  }
  const int rest = 128 - lc1;
  if (rest > 0) {
    const float* ub = u_blk128 + static_cast<std::size_t>(b) * 16384u;
    float* wa = w_acc + static_cast<std::size_t>(r) * cols + (b << 7) + lc1;
    for (int k = 0; k < 16; ++k) {
      const float ek = e16[k];
      if (ek == 0.0f) continue;
      const float* urow = ub + (lc0 + k) * 128 + lc1;
      for (int j = 0; j < rest; ++j) wa[j] += ek * urow[j];
    }
  }
}

// Block-128 right multiply: Y[r, b*128 + j] = sum_{i=0..127} X[r, b*128 + i] * H_blk[b, i, j].
__global__ void blk128_rmatmul_kernel(const float* __restrict__ X,
                                      const float* __restrict__ H_blk, float* __restrict__ Y,
                                      int rows, int cols) {
  __shared__ float s_x[128];
  const int r = blockIdx.x;
  const int b = blockIdx.y;
  const int j = threadIdx.x;  // 0..127
  if (r >= rows) return;
  const int base = b << 7;
  s_x[j] = X[static_cast<std::size_t>(r) * cols + base + j];
  __syncthreads();
  const float* hb = H_blk + static_cast<std::size_t>(b) * 16384u;
  float acc = 0.0f;
  for (int i = 0; i < 128; ++i) acc = fmaf(s_x[i], hb[i * 128 + j], acc);
  Y[static_cast<std::size_t>(r) * cols + base + j] = acc;
}

// 32x32 shared-memory tiled SGEMM: C[M, N] += A[M, K] @ B[K, N] (or C = A @ B if beta == 0).
__global__ void sgemm_tiled_kernel(const float* __restrict__ A, int lda,
                                   const float* __restrict__ B, int ldb, float* __restrict__ C,
                                   int ldc, int M, int N, int K, float beta) {
  __shared__ float As[32][32];
  __shared__ float Bs[32][32];
  const int row = blockIdx.y * 32 + threadIdx.y;
  const int col = blockIdx.x * 32 + threadIdx.x;
  float acc = 0.0f;
  for (int kt = 0; kt < K; kt += 32) {
    const int ak = kt + threadIdx.x;
    const int bk = kt + threadIdx.y;
    As[threadIdx.y][threadIdx.x] =
        (row < M && ak < K) ? A[static_cast<std::size_t>(row) * lda + ak] : 0.0f;
    Bs[threadIdx.y][threadIdx.x] =
        (bk < K && col < N) ? B[static_cast<std::size_t>(bk) * ldb + col] : 0.0f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 32; ++k) acc = fmaf(As[threadIdx.y][k], Bs[k][threadIdx.x], acc);
    __syncthreads();
  }
  if (row < M && col < N) {
    const std::size_t idx = static_cast<std::size_t>(row) * ldc + col;
    C[idx] = (beta == 0.0f) ? acc : (beta * C[idx] + acc);
  }
}

// Euclidean per-row optimal scale refit + error accumulators (exploits Hadamard-128 orthogonality!).
__global__ void row_refit_euclidean_kernel(const float* __restrict__ w_rot,
                                           const float* __restrict__ q_rot,
                                           const float* __restrict__ s_init,
                                           float* __restrict__ s_final, double* __restrict__ stats3,
                                           int rows, int cols, int do_refit) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const float* wr = w_rot + static_cast<std::size_t>(r) * cols;
  const float* qr = q_rot + static_cast<std::size_t>(r) * cols;
  double num = 0.0, den = 0.0, ww = 0.0, e1 = 0.0;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const double wv = wr[c], qv = qr[c];
    num += wv * qv;
    den += qv * qv;
    ww += wv * wv;
    const double d = wv - qv;
    e1 += d * d;
  }
  for (int off = 16; off > 0; off >>= 1) {
    num += __shfl_down_sync(0xFFFFFFFFu, num, off);
    den += __shfl_down_sync(0xFFFFFFFFu, den, off);
    ww += __shfl_down_sync(0xFFFFFFFFu, ww, off);
    e1 += __shfl_down_sync(0xFFFFFFFFu, e1, off);
  }
  __shared__ double sh[4][8];
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) {
    sh[0][wid] = num;
    sh[1][wid] = den;
    sh[2][wid] = ww;
    sh[3][wid] = e1;
  }
  __syncthreads();
  if (wid == 0) {
    const int nw = blockDim.x >> 5;
    double v0 = (lane < nw) ? sh[0][lane] : 0.0;
    double v1 = (lane < nw) ? sh[1][lane] : 0.0;
    double v2 = (lane < nw) ? sh[2][lane] : 0.0;
    double v3 = (lane < nw) ? sh[3][lane] : 0.0;
    for (int off = 16; off > 0; off >>= 1) {
      v0 += __shfl_down_sync(0xFFFFFFFFu, v0, off);
      v1 += __shfl_down_sync(0xFFFFFFFFu, v1, off);
      v2 += __shfl_down_sync(0xFFFFFFFFu, v2, off);
      v3 += __shfl_down_sync(0xFFFFFFFFu, v3, off);
    }
    if (lane == 0) {
      const double alpha = (do_refit && v1 > 1e-30 && isfinite(v0)) ? (v0 / v1) : 1.0;
      s_final[r] = s_init[r] * static_cast<float>(alpha);
      const double e2 = fmax(0.0, v2 - 2.0 * alpha * v0 + alpha * alpha * v1);
      atomicAdd(&stats3[0], v2);
      atomicAdd(&stats3[1], v3);
      atomicAdd(&stats3[2], e2);
    }
  }
}

// H-weighted per-row optimal scale refit (uses precomputed WH = W@H and QH = Q@H on GPU!).
__global__ void row_refit_hessian_kernel(const float* __restrict__ w_orig,
                                         const float* __restrict__ q_orig,
                                         const float* __restrict__ wh_orig,
                                         const float* __restrict__ qh_orig,
                                         const float* __restrict__ s_init,
                                         float* __restrict__ s_final, double* __restrict__ stats3,
                                         int rows, int cols, int do_refit) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const float* wr = w_orig + static_cast<std::size_t>(r) * cols;
  const float* qr = q_orig + static_cast<std::size_t>(r) * cols;
  const float* wh = wh_orig + static_cast<std::size_t>(r) * cols;
  const float* qh = qh_orig + static_cast<std::size_t>(r) * cols;
  double num = 0.0, den = 0.0, ww = 0.0, e1 = 0.0;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const double wk = wr[c], qk = qr[c], whk = wh[c], qhk = qh[c];
    num += qhk * wk;
    den += qhk * qk;
    ww += whk * wk;
    e1 += (whk - qhk) * (wk - qk);
  }
  for (int off = 16; off > 0; off >>= 1) {
    num += __shfl_down_sync(0xFFFFFFFFu, num, off);
    den += __shfl_down_sync(0xFFFFFFFFu, den, off);
    ww += __shfl_down_sync(0xFFFFFFFFu, ww, off);
    e1 += __shfl_down_sync(0xFFFFFFFFu, e1, off);
  }
  __shared__ double sh[4][8];
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) {
    sh[0][wid] = num;
    sh[1][wid] = den;
    sh[2][wid] = ww;
    sh[3][wid] = e1;
  }
  __syncthreads();
  if (wid == 0) {
    const int nw = blockDim.x >> 5;
    double v0 = (lane < nw) ? sh[0][lane] : 0.0;
    double v1 = (lane < nw) ? sh[1][lane] : 0.0;
    double v2 = (lane < nw) ? sh[2][lane] : 0.0;
    double v3 = (lane < nw) ? sh[3][lane] : 0.0;
    for (int off = 16; off > 0; off >>= 1) {
      v0 += __shfl_down_sync(0xFFFFFFFFu, v0, off);
      v1 += __shfl_down_sync(0xFFFFFFFFu, v1, off);
      v2 += __shfl_down_sync(0xFFFFFFFFu, v2, off);
      v3 += __shfl_down_sync(0xFFFFFFFFu, v3, off);
    }
    if (lane == 0) {
      const double alpha = (do_refit && v1 > 1e-30 && isfinite(v0)) ? (v0 / v1) : 1.0;
      s_final[r] = s_init[r] * static_cast<float>(alpha);
      const double e2 = fmax(0.0, v2 - 2.0 * alpha * v0 + alpha * alpha * v1);
      atomicAdd(&stats3[0], fmax(0.0, v2));
      atomicAdd(&stats3[1], fmax(0.0, v3));
      atomicAdd(&stats3[2], e2);
    }
  }
}

// Persistent-grid CUDA Split-Trellis (T1p5 F_BITS=0, T3p5 F_BITS=2, T5p5 F_BITS=4)
// 2-Pass Tail-Biting Beam Viterbi Kernel!
template <int K_BEAM, int F_BITS>
__global__ void fitq2_split_viterbi_kernel(const float* __restrict__ x_tiles,
                                           std::uint32_t* __restrict__ out_words,
                                           float* __restrict__ out_dec,
                                           std::uint32_t* __restrict__ bt_pool,
                                           int* __restrict__ work_q, int n_tiles,
                                           int out_word_stride, int out_word_base,
                                           int out_word_step) {
  constexpr int kCandCap = (K_BEAM <= 64) ? 256 : 512;
  constexpr std::uint32_t kKs = 6u;
  constexpr std::uint32_t kLg = 18u;
  constexpr std::uint32_t kMaskG = (1u << kLg) - 1u;
  constexpr float kCentre =
      (F_BITS == 4) ? kFitq2CentreT5p5 : ((F_BITS == 2) ? kFitq2CentreT3p5 : kFitq2CentreT1p5);
  constexpr float kUnit =
      (F_BITS == 4) ? kFitq2UnitT5p5 : ((F_BITS == 2) ? kFitq2UnitT3p5 : kFitq2UnitT1p5);
  constexpr float kInvUnit = 1.0f / kUnit;
  constexpr int kTw = (F_BITS == 4) ? 44 : ((F_BITS == 2) ? 28 : 12);

  __shared__ float x_tile[256];
  __shared__ float tab_err[4][32];
  __shared__ float b_cost[K_BEAM];
  __shared__ std::uint32_t b_g[K_BEAM];
  __shared__ std::uint64_t cand_sort[kCandCap];
  __shared__ std::uint32_t cand_g[kCandCap];
  __shared__ std::uint32_t cand_bt[kCandCap];
  __shared__ std::uint32_t s_ord_g[256];
  __shared__ std::uint32_t s_syms[64];
  __shared__ std::uint16_t s_fpack[64];
  __shared__ float s_emin[4];
  __shared__ int s_tile;
  __shared__ int s_cnt;
  __shared__ int s_kcur;
  __shared__ std::uint32_t s_ov;
  __shared__ float s_spread;

  const int tid = threadIdx.x;
  const int nt = blockDim.x;  // 128
  std::uint32_t* bt_my = bt_pool + static_cast<std::size_t>(blockIdx.x) * 64u * K_BEAM;

  for (;;) {
    if (tid == 0) s_tile = atomicAdd(work_q, 1);
    __syncthreads();
    const int tile = s_tile;
    if (tile >= n_tiles) break;

    for (int i = tid; i < 256; i += nt) x_tile[i] = x_tiles[static_cast<std::size_t>(tile) * 256u + i];
    __syncthreads();

    for (int pass = 0; pass < 2; ++pass) {
      const int step_shift = (pass == 0) ? 32 : 0;
      const bool has_cend = (pass == 1);
      const std::uint32_t cstart = (pass == 0) ? 0u : s_ov;
      const std::uint32_t cend = s_ov;

      if (tid == 0) {
        b_cost[0] = 0.0f;
        b_g[0] = cstart & kMaskG;
        s_kcur = 1;
        s_spread = (F_BITS == 4) ? 0.04f : ((F_BITS == 2) ? 0.14f : 0.65f);
      }
      __syncthreads();

      for (int t = 0; t < 64; ++t) {
        const int x_step = (step_shift > 0) ? ((t + step_shift) & 63) : t;
        const std::uint32_t k0 = fitq2_split_k0(static_cast<std::uint32_t>(t));
        // 4 warps = 1 warp per lane (32 threads -> 31 coarse values) + instant warp-min!
        const int wid = tid >> 5;
        const int lane = tid & 31;
        float e_val = 1e30f;
        if (lane <= 30) {
          const float xv = x_tile[x_step * 4 + wid];
          if constexpr (F_BITS == 0) {
            const float d = xv - (static_cast<float>(lane) - kCentre) * kUnit;
            e_val = d * d;
          } else if constexpr (F_BITS == 2) {
#pragma unroll
            for (int f = 0; f < 4; ++f) {
              const float d = xv - (static_cast<float>(lane + 4 * f) - kCentre) * kUnit;
              e_val = fminf(e_val, d * d);
            }
          } else {
            const int best_f = min(
                15, max(0, __float2int_rn((xv * kInvUnit + kCentre - static_cast<float>(lane)) * 0.25f)));
            const float d = xv - (static_cast<float>(lane + 4 * best_f) - kCentre) * kUnit;
            e_val = d * d;
          }
          tab_err[wid][lane] = e_val;
        }
        for (int off = 16; off > 0; off >>= 1) {
          e_val = fminf(e_val, __shfl_down_sync(0xFFFFFFFFu, e_val, off));
        }
        if (lane == 0) s_emin[wid] = e_val;
        __syncthreads();
        const float min_step_e = s_emin[0] + s_emin[1] + s_emin[2] + s_emin[3];

        std::uint32_t cbits = 0u, cmask = 0u, cval = 0u;
        if (has_cend) {
          const std::uint32_t rem = static_cast<std::uint32_t>(63 - t) * kKs;
          if (rem < kLg) {
            cbits = (kKs < (kLg - rem)) ? kKs : (kLg - rem);
            cmask = (1u << cbits) - 1u;
            cval = (cend >> rem) & cmask;
          }
        }

        const int k_cur = s_kcur;
        const int n_syms = (cbits == kKs) ? 1 : 64;
        const int n_trans = k_cur * n_syms;
        const float m_min = b_cost[0];

        float lo_sp = 0.0f;
        float hi_sp = 1e30f;
        float cur_sp = (n_trans <= kCandCap) ? 1e30f : s_spread;
        int cnt = 0;

        for (int attempt = 0; attempt < 16; ++attempt) {
          if (tid == 0) s_cnt = 0;
          __syncthreads();
          const float cut = (cur_sp >= 1e29f) ? 1e30f : (m_min + min_step_e + cur_sp);

          if (n_syms == 1) {
            for (int j = tid; j < k_cur; j += nt) {
              if (b_cost[j] + min_step_e > cut) break;
              const std::uint32_t st = (b_g[j] << kKs) | cval;
              const std::uint32_t a = st * k0;
              const std::uint32_t cw = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu);
              const float cost = b_cost[j] + tab_err[0][cw & 0xFFu] + tab_err[1][(cw >> 8u) & 0xFFu] +
                                 tab_err[2][(cw >> 16u) & 0xFFu] + tab_err[3][(cw >> 24u) & 0xFFu];
              if (cost <= cut) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < kCandCap) {
                  cand_sort[pos] = pack_viterbi_cand_key(cost, j, cval, pos);
                  cand_g[pos] = st & kMaskG;
                  cand_bt[pos] = (static_cast<std::uint32_t>(j) << 16u) | cval;
                }
              }
            }
          } else {
            // Two beams in parallel per 128 threads (sym = tid & 63, j_parity = tid >> 6), ZERO idiv!
            const std::uint32_t sym = static_cast<std::uint32_t>(tid & 63);
            const bool sym_ok = (cbits == 0u) || ((sym & cmask) == cval);
            if (sym_ok) {
              const std::uint32_t sym_prod = sym * k0;
              for (int j = (tid >> 6); j < k_cur; j += 2) {
                const float bj = b_cost[j];
                if (bj + min_step_e > cut) break;  // sorted b_cost -> exact early exit!
                const std::uint32_t st = (b_g[j] << kKs) | sym;
                const std::uint32_t a = ((b_g[j] << kKs) * k0) + sym_prod;
                const std::uint32_t cw = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu);
                const float cost = bj + tab_err[0][cw & 0xFFu] + tab_err[1][(cw >> 8u) & 0xFFu] +
                                   tab_err[2][(cw >> 16u) & 0xFFu] + tab_err[3][(cw >> 24u) & 0xFFu];
                if (cost <= cut) {
                  const int pos = atomicAdd(&s_cnt, 1);
                  if (pos < kCandCap) {
                    cand_sort[pos] = pack_viterbi_cand_key(cost, j, sym, pos);
                    cand_g[pos] = st & kMaskG;
                    cand_bt[pos] = (static_cast<std::uint32_t>(j) << 16u) | sym;
                  }
                }
              }
            }
          }
          __syncthreads();
          cnt = s_cnt;
          const int want_min = (n_trans < K_BEAM) ? n_trans : K_BEAM;
          if (cnt >= want_min && cnt <= kCandCap) break;
          if (cur_sp >= 1e29f) {
            if (cnt > kCandCap) cnt = kCandCap;
            break;
          }
          if (cnt < want_min) {
            lo_sp = cur_sp;
            cur_sp = (hi_sp < 1e29f) ? (0.5f * (lo_sp + hi_sp)) : (cur_sp * 2.2f + 0.03f);
            if (cur_sp > 1e6f) cur_sp = 1e30f;
          } else {
            hi_sp = cur_sp;
            if (hi_sp - lo_sp < 1e-6f * fmaxf(1.0f, hi_sp)) {
              cnt = kCandCap;
              break;
            }
            cur_sp = 0.5f * (lo_sp + hi_sp);
          }
        }

        if (cnt > kCandCap) cnt = kCandCap;
        int p2 = 32;
        while (p2 < cnt) p2 <<= 1;
        if (p2 > kCandCap) p2 = kCandCap;
        for (int i = tid + cnt; i < p2; i += nt) cand_sort[i] = ~0ull;
        __syncthreads();

        block_bitonic_sort_u64(cand_sort, p2, tid, nt);
        const int next_k = compact_unique_beam<K_BEAM, kCandCap>(
            cand_sort, cand_g, cand_bt, cnt, b_cost, b_g, bt_my + t * K_BEAM, tid, nt, s_ord_g,
            &s_kcur);
        if (tid == 0 && n_trans > kCandCap && next_k > 0) {
          float next_sp = cur_sp;
          if (cnt > (kCandCap * 3) / 4) next_sp *= 0.85f;
          else if (cnt < (K_BEAM * 3) / 2) next_sp *= 1.25f;
          constexpr float kMinSp = (F_BITS == 4) ? 0.002f : 0.02f;
          constexpr float kPadSp = (F_BITS == 4) ? 0.02f : 0.12f;
          s_spread = fmaxf(kMinSp, fminf(next_sp, (b_cost[next_k - 1] - b_cost[0]) * 1.6f + kPadSp));
        }
        __syncthreads();
      }

      if (tid == 0) {
        std::uint32_t cur = 0u;
        for (int t = 63; t >= 0; --t) {
          const std::uint32_t pack = bt_my[t * K_BEAM + cur];
          s_syms[t] = pack & 0xFFFFu;
          cur = pack >> 16u;
        }
        if (pass == 0) {
          std::uint32_t g = 0u;
          for (int t = 0; t <= 32; ++t) {
            const std::uint32_t st = (g << kKs) | s_syms[t];
            if (t == 32) s_ov = (st >> kKs) & kMaskG;
            g = st & kMaskG;
          }
        }
      }
      __syncthreads();
    }

    if (tid < 64) {
      std::uint32_t st = 0u;
      for (int k = 3; k >= 0; --k) {
        const int idx = (tid - k + 64) & 63;
        st = (st << 6u) | s_syms[idx];
      }
      const std::uint32_t cw = fitq2_t1p5_decode_u8x4(st, static_cast<std::uint32_t>(tid));
      std::uint16_t fp = 0u;
      std::uint32_t packed = cw;
      if constexpr (F_BITS == 2) {
        packed = 0u;
        for (int lane = 0; lane < 4; ++lane) {
          const std::uint32_t cv = (cw >> (8u * lane)) & 0xFFu;
          const float xv = x_tile[tid * 4 + lane];
          float best_e = 1e30f;
          std::uint32_t best_f = 0u;
          for (std::uint32_t f = 0u; f < 4u; ++f) {
            const float d = xv - (static_cast<float>(cv + 4u * f) - kCentre) * kUnit;
            const float e = d * d;
            if (e < best_e) {
              best_e = e;
              best_f = f;
            }
          }
          fp |= static_cast<std::uint16_t>(best_f << (4u * lane));
          packed |= ((cv + 4u * best_f) << (8u * lane));
        }
        s_fpack[tid] = fp;
      } else if constexpr (F_BITS == 4) {
        packed = 0u;
        for (int lane = 0; lane < 4; ++lane) {
          const std::uint32_t cv = (cw >> (8u * lane)) & 0xFFu;
          const float xv = x_tile[tid * 4 + lane];
          const std::uint32_t best_f = static_cast<std::uint32_t>(
              min(15, max(0, __float2int_rn((xv * kInvUnit + kCentre - static_cast<float>(cv)) * 0.25f))));
          fp |= static_cast<std::uint16_t>(best_f << (4u * lane));
          packed |= ((cv + 4u * best_f) << (8u * lane));
        }
        s_fpack[tid] = fp;
      }
      float* dst_dec = out_dec + static_cast<std::size_t>(tile) * 256u + tid * 4;
      for (int v = 0; v < 4; ++v) {
        const float q = static_cast<float>((packed >> (8u * v)) & 0xFFu);
        dst_dec[v] = (q - kCentre) * kUnit;
      }
    }
    __syncthreads();

    if (tid == 0) {
      std::uint32_t* dst_w =
          out_words + (static_cast<std::size_t>(out_word_base) +
                       static_cast<std::size_t>(tile) * out_word_step) *
                          out_word_stride;
      std::uint32_t tw_local[kTw];
      symbols_to_msb_ring_words_tile(s_syms, 6u, tw_local);
      if constexpr (F_BITS == 2) pack_fine_words_f2_tile(s_fpack, tw_local + 12);
      else if constexpr (F_BITS == 4) pack_fine_words_f4_tile(s_fpack, tw_local + 12);
      for (int i = 0; i < kTw; ++i) dst_w[i] = tw_local[i];
    }
    __syncthreads();
  }
}

// Persistent-grid CUDA SyAv (T2, T2p5, T3) 2-Pass Tail-Biting Beam Viterbi Kernel!
template <int K_BEAM, int KS>
__global__ void fitq2_syav_viterbi_kernel(const float* __restrict__ x_tiles,
                                          std::uint32_t* __restrict__ out_words,
                                          float* __restrict__ out_dec,
                                          std::uint32_t* __restrict__ bt_pool,
                                          int* __restrict__ work_q, int n_tiles,
                                          int out_word_stride, int out_word_base,
                                          int out_word_step) {
  constexpr int kCandCap = (K_BEAM <= 64) ? 256 : 512;
  constexpr int kLg = 32 - KS;
  constexpr std::uint32_t kMaskG = (1u << kLg) - 1u;
  constexpr std::uint32_t kMaskS = (1u << KS) - 1u;
  constexpr int kMHi = 1 << (KS - 8);
  constexpr int kR0Lim = (KS == 8) ? 64 : ((KS == 10) ? 40 : 28);
  constexpr int kTw = (64 * KS) / 32;
  constexpr Fitq2Code kCode = (KS == 8) ? Fitq2Code::T2
                                        : ((KS == 10) ? Fitq2Code::T2p5 : Fitq2Code::T3);
  constexpr float kCentre = kFitq2CentreSyAv;
  constexpr float kUnit = fitq2_unit(kCode);

  __shared__ float x_tile[256];
  __shared__ std::uint64_t r0_sort[256];
  __shared__ std::uint16_t syms_step[512];
  __shared__ float syms_e0[512];
  __shared__ float b_cost[K_BEAM];
  __shared__ std::uint32_t b_g[K_BEAM];
  __shared__ std::uint64_t cand_sort[kCandCap];
  __shared__ std::uint32_t cand_g[kCandCap];
  __shared__ std::uint32_t cand_bt[kCandCap];
  __shared__ std::uint32_t s_ord_g[256];
  __shared__ std::uint32_t s_syms[64];
  __shared__ int s_tile;
  __shared__ int s_cnt;
  __shared__ int s_kcur;
  __shared__ int s_nsyms;
  __shared__ std::uint32_t s_ov;
  __shared__ float s_spread;

  const int tid = threadIdx.x;
  const int nt = blockDim.x;  // 256
  std::uint32_t* bt_my = bt_pool + static_cast<std::size_t>(blockIdx.x) * 64u * K_BEAM;

  for (;;) {
    if (tid == 0) s_tile = atomicAdd(work_q, 1);
    __syncthreads();
    const int tile = s_tile;
    if (tile >= n_tiles) break;

    x_tile[tid] = x_tiles[static_cast<std::size_t>(tile) * 256u + tid];
    __syncthreads();

    for (int pass = 0; pass < 2; ++pass) {
      const int n_steps = (pass == 0) ? 20 : 64;
      const int step_shift = (pass == 0) ? 52 : 0;
      const bool has_cend = (pass == 1);
      const std::uint32_t cstart = (pass == 0) ? 0u : s_ov;
      const std::uint32_t cend = s_ov;

      if (tid == 0) {
        b_cost[0] = 0.0f;
        b_g[0] = cstart & kMaskG;
        s_kcur = 1;
        s_spread = (KS == 8) ? 0.50f : ((KS == 10) ? 0.30f : 0.18f);
      }
      __syncthreads();

      for (int t = 0; t < n_steps; ++t) {
        const int x_step = (step_shift > 0) ? ((t + step_shift) & 63) : t;
        const float x0 = x_tile[x_step * 4 + 0];
        const float x1 = x_tile[x_step * 4 + 1];
        const float x2 = x_tile[x_step * 4 + 2];
        const float x3 = x_tile[x_step * 4 + 3];
        const std::uint32_t kp = fitq2_syav_k(static_cast<std::uint32_t>(t));

        std::uint32_t cbits = 0u, cmask = 0u, cval = 0u;
        if (has_cend) {
          const std::uint32_t rem = static_cast<std::uint32_t>(n_steps - 1 - t) * KS;
          if (rem < static_cast<std::uint32_t>(kLg)) {
            cbits = (KS < (kLg - static_cast<int>(rem))) ? KS : (kLg - static_cast<int>(rem));
            cmask = (1u << cbits) - 1u;
            cval = (cend >> rem) & cmask;
          }
        }

        if (cbits == KS) {
          if (tid == 0) {
            syms_step[0] = static_cast<std::uint16_t>(cval);
            const std::uint32_t w0 = fitq2_syav_decode_u8x4(cval, static_cast<std::uint32_t>(t)) & 0xFFu;
            const float d0 = x0 - (static_cast<float>(w0) - kCentre) * kUnit;
            syms_e0[0] = d0 * d0;
            s_nsyms = 1;
          }
          __syncthreads();
        } else if (cbits > 0u) {
          const int n_free = 1 << (KS - cbits);
          for (int hi = tid; hi < n_free; hi += nt) {
            const std::uint32_t s = (hi << cbits) | cval;
            syms_step[hi] = static_cast<std::uint16_t>(s);
            const std::uint32_t w0 = fitq2_syav_decode_u8x4(s, static_cast<std::uint32_t>(t)) & 0xFFu;
            const float d0 = x0 - (static_cast<float>(w0) - kCentre) * kUnit;
            syms_e0[hi] = d0 * d0;
          }
          if (tid == 0) s_nsyms = n_free;
          __syncthreads();
        } else {
          const std::uint32_t w0 = fitq2_syav_decode_u8x4(static_cast<std::uint32_t>(tid),
                                                          static_cast<std::uint32_t>(t)) &
                                   0xFFu;
          const float d0 = x0 - (static_cast<float>(w0) - kCentre) * kUnit;
          r0_sort[tid] = (static_cast<std::uint64_t>(float_to_sortable_u32(d0 * d0)) << 32u) |
                         static_cast<std::uint64_t>(tid);
          __syncthreads();
          block_bitonic_sort_u64(r0_sort, 256, tid, nt);
          const int tot_s = kR0Lim * kMHi;
          for (int i = tid; i < tot_s; i += nt) {
            const int ri = i / kMHi;
            const int hi = i % kMHi;
            const std::uint32_t lo = static_cast<std::uint32_t>(r0_sort[ri] & 0xFFull);
            syms_step[i] = static_cast<std::uint16_t>((hi << 8) | lo);
            syms_e0[i] = sortable_u32_to_float(static_cast<std::uint32_t>(r0_sort[ri] >> 32u));
          }
          if (tid == 0) s_nsyms = tot_s;
          __syncthreads();
        }

        const int k_cur = s_kcur;
        const int n_syms = s_nsyms;
        const int n_trans = k_cur * n_syms;
        const float m_min = b_cost[0];

        float lo_sp = 0.0f;
        float hi_sp = 1e30f;
        float cur_sp = (n_trans <= kCandCap) ? 1e30f : s_spread;
        int cnt = 0;

        for (int attempt = 0; attempt < 16; ++attempt) {
          if (tid == 0) s_cnt = 0;
          __syncthreads();
          const float cut = (cur_sp >= 1e29f) ? 1e30f : (m_min + cur_sp);

          // Outer loop over sorted beams j with EXACT early break + ZERO integer division!
          for (int j = 0; j < k_cur; ++j) {
            const float bj = b_cost[j];
            if (bj > cut) break;
            const std::uint32_t g_sh = b_g[j] << KS;
            const std::uint32_t g_prod = g_sh * kp;
            for (int si = tid; si < n_syms; si += nt) {
              const float e0 = syms_e0[si];
              if (bj + e0 > cut) continue;
              const std::uint32_t sym = syms_step[si];
              const std::uint32_t r1 = g_prod + sym * kp;
              const std::uint32_t w = (r1 & 0x87878787u) * 0x11u + r1;
              const float d1 = x1 - (static_cast<float>((w >> 8u) & 0xFFu) - kCentre) * kUnit;
              float cost = fmaf(d1, d1, bj + e0);
              if (cost > cut) continue;
              const float d2 = x2 - (static_cast<float>((w >> 16u) & 0xFFu) - kCentre) * kUnit;
              const float d3 = x3 - (static_cast<float>((w >> 24u) & 0xFFu) - kCentre) * kUnit;
              cost = fmaf(d3, d3, fmaf(d2, d2, cost));
              if (cost <= cut) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < kCandCap) {
                  cand_sort[pos] = pack_viterbi_cand_key(cost, j, sym, pos);
                  cand_g[pos] = (g_sh | sym) & kMaskG;
                  cand_bt[pos] = (static_cast<std::uint32_t>(j) << 16u) | sym;
                }
              }
            }
          }
          __syncthreads();
          cnt = s_cnt;
          const int want_min = (n_trans < K_BEAM) ? n_trans : K_BEAM;
          if (cnt >= want_min && cnt <= kCandCap) break;
          if (cur_sp >= 1e29f) {
            if (cnt > kCandCap) cnt = kCandCap;
            break;
          }
          if (cnt < want_min) {
            lo_sp = cur_sp;
            cur_sp = (hi_sp < 1e29f) ? (0.5f * (lo_sp + hi_sp)) : (cur_sp * 2.2f + 0.04f);
            if (cur_sp > 1e6f) cur_sp = 1e30f;
          } else {
            hi_sp = cur_sp;
            if (hi_sp - lo_sp < 1e-6f * fmaxf(1.0f, hi_sp)) {
              cnt = kCandCap;
              break;
            }
            cur_sp = 0.5f * (lo_sp + hi_sp);
          }
        }

        if (cnt > kCandCap) cnt = kCandCap;
        int p2 = 32;
        while (p2 < cnt) p2 <<= 1;
        if (p2 > kCandCap) p2 = kCandCap;
        for (int i = tid + cnt; i < p2; i += nt) cand_sort[i] = ~0ull;
        __syncthreads();

        block_bitonic_sort_u64(cand_sort, p2, tid, nt);
        const int next_k = compact_unique_beam<K_BEAM, kCandCap>(
            cand_sort, cand_g, cand_bt, cnt, b_cost, b_g, bt_my + t * K_BEAM, tid, nt, s_ord_g,
            &s_kcur);
        if (tid == 0 && n_trans > kCandCap && next_k > 0) {
          float next_sp = cur_sp;
          if (cnt > (kCandCap * 3) / 4) next_sp *= 0.85f;
          else if (cnt < (K_BEAM * 3) / 2) next_sp *= 1.25f;
          s_spread = fmaxf(0.03f, fminf(next_sp, (b_cost[next_k - 1] - b_cost[0]) * 1.6f + 0.15f));
        }
        __syncthreads();
      }

      if (tid == 0) {
        std::uint32_t cur = 0u;
        for (int t = n_steps - 1; t >= 0; --t) {
          const std::uint32_t pack = bt_my[t * K_BEAM + cur];
          s_syms[t] = pack & kMaskS;
          cur = pack >> 16u;
        }
        if (pass == 0) {
          std::uint32_t g = 0u;
          for (int t = 0; t <= 12; ++t) {
            const std::uint32_t st = (g << KS) | s_syms[t];
            if (t == 12) s_ov = (st >> KS) & kMaskG;
            g = st & kMaskG;
          }
        }
      }
      __syncthreads();
    }

    __shared__ std::uint32_t tw_local[kTw];
    if (tid == 0) {
      symbols_to_msb_ring_words_tile(s_syms, KS, tw_local);
      std::uint32_t* dst_w =
          out_words + (static_cast<std::size_t>(out_word_base) +
                       static_cast<std::size_t>(tile) * out_word_step) *
                          out_word_stride;
      for (int i = 0; i < kTw; ++i) dst_w[i] = tw_local[i];
    }
    __syncthreads();

    if (tid < 64) {
      const std::uint32_t st =
          extract_msb_ring_state(tw_local, kTw, static_cast<std::uint32_t>(tid), KS, 32u);
      const std::uint32_t packed = fitq2_syav_decode_u8x4(st, static_cast<std::uint32_t>(tid));
      float* dst_dec = out_dec + static_cast<std::size_t>(tile) * 256u + tid * 4;
      for (int v = 0; v < 4; ++v) {
        const float q = static_cast<float>((packed >> (8u * v)) & 0xFFu);
        dst_dec[v] = (q - kCentre) * kUnit;
      }
    }
    __syncthreads();
  }
}

// Fast GPU Q8_0 encoder (1 thread per 32-element block -> ~15 ms for 402M embed weights!).
__global__ void quant_q8_0_kernel(const float* __restrict__ vals, std::uint8_t* __restrict__ out,
                                  double* __restrict__ stats2, std::size_t n_blocks) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= n_blocks) return;
  const float* x = vals + b * 32u;
  std::uint8_t* dst = out + b * 34u;
  float amax = 0.0f;
  for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(x[j]));
  const std::uint16_t d_bits = f32_to_f16_bits(amax / 127.0f);
  const float d = f16_bits_to_f32(d_bits);
  dst[0] = static_cast<std::uint8_t>(d_bits & 0xFFu);
  dst[1] = static_cast<std::uint8_t>(d_bits >> 8u);
  double sig = 0.0, err = 0.0;
  if (d == 0.0f) {
    for (int j = 0; j < 32; ++j) dst[2 + j] = 0u;
  } else {
    const float inv_d = 1.0f / d;
    for (int j = 0; j < 32; ++j) {
      const float qf = fminf(127.0f, fmaxf(-127.0f, rintf(x[j] * inv_d)));
      const auto qi = static_cast<std::int8_t>(qf);
      dst[2 + j] = static_cast<std::uint8_t>(qi);
      const double xv = x[j];
      const double diff = xv - static_cast<double>(qi) * static_cast<double>(d);
      sig += xv * xv;
      err += diff * diff;
    }
  }
  if (stats2 != nullptr) {
    atomicAdd(&stats2[0], sig);
    atomicAdd(&stats2[1], err);
  }
}

// Fast GPU Q6_K encoder (1 thread per 256-element block).
__global__ void quant_q6_k_kernel(const float* __restrict__ vals, std::uint8_t* __restrict__ out,
                                  double* __restrict__ stats2, std::size_t n_blocks) {
  const std::size_t bi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= n_blocks) return;
  const float* x = vals + bi * 256u;
  std::uint8_t* dst = out + bi * 210u;
  float raw_scales[16];
  float max_abs_scale = 0.0f;
  for (int sg = 0; sg < 16; ++sg) {
    float max_x = 0.0f, amax = 0.0f;
    for (int j = 0; j < 16; ++j) {
      const float v = x[sg * 16 + j];
      if (fabsf(v) > amax) {
        amax = fabsf(v);
        max_x = v;
      }
    }
    const float sc = (max_x >= 0.0f) ? (max_x / 31.0f) : (-max_x / 32.0f);
    raw_scales[sg] = sc;
    max_abs_scale = fmaxf(max_abs_scale, fabsf(sc));
  }
  if (max_abs_scale == 0.0f) {
    for (int i = 0; i < 210; ++i) dst[i] = 0u;
    return;
  }
  const std::uint16_t d_bits = f32_to_f16_bits(max_abs_scale / 127.0f);
  const float d = f16_bits_to_f32(d_bits);
  if (d == 0.0f) {
    for (int i = 0; i < 210; ++i) dst[i] = 0u;
    return;
  }
  const float inv_d = 1.0f / d;
  std::uint8_t q_vals[256];
  std::int8_t sc_i8[16];
  double sig = 0.0, err = 0.0;
  for (int sg = 0; sg < 16; ++sg) {
    const auto q_sc = static_cast<std::int8_t>(fminf(127.0f, fmaxf(-127.0f, rintf(raw_scales[sg] * inv_d))));
    sc_i8[sg] = q_sc;
    const float eff_sc = d * static_cast<float>(q_sc);
    if (eff_sc == 0.0f) {
      for (int j = 0; j < 16; ++j) {
        q_vals[sg * 16 + j] = 32u;
        const double xv = x[sg * 16 + j];
        sig += xv * xv;
        err += xv * xv;
      }
    } else {
      const float inv_eff = 1.0f / eff_sc;
      for (int j = 0; j < 16; ++j) {
        const float xv = x[sg * 16 + j];
        const int q = static_cast<int>(fminf(31.0f, fmaxf(-32.0f, rintf(xv * inv_eff))));
        q_vals[sg * 16 + j] = static_cast<std::uint8_t>(q + 32);
        const double diff = static_cast<double>(xv) - static_cast<double>(eff_sc) * static_cast<double>(q);
        sig += static_cast<double>(xv) * xv;
        err += diff * diff;
      }
    }
  }
  std::uint8_t* ql = dst;
  std::uint8_t* qh = dst + 128;
  std::uint8_t* sc_b = dst + 192;
  for (int h = 0; h < 2; ++h) {
    const int q_off = h * 128, ql_off = h * 64, qh_off = h * 32;
    for (int l = 0; l < 32; ++l) {
      const std::uint8_t q1 = q_vals[q_off + l];
      const std::uint8_t q2 = q_vals[q_off + l + 32];
      const std::uint8_t q3 = q_vals[q_off + l + 64];
      const std::uint8_t q4 = q_vals[q_off + l + 96];
      ql[ql_off + l] = static_cast<std::uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4u));
      ql[ql_off + l + 32] = static_cast<std::uint8_t>((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4u));
      qh[qh_off + l] = static_cast<std::uint8_t>(((q1 >> 4u) & 3u) | (((q2 >> 4u) & 3u) << 2u) |
                                                 (((q3 >> 4u) & 3u) << 4u) |
                                                 (((q4 >> 4u) & 3u) << 6u));
    }
  }
  for (int sg = 0; sg < 16; ++sg) sc_b[sg] = static_cast<std::uint8_t>(sc_i8[sg]);
  dst[208] = static_cast<std::uint8_t>(d_bits & 0xFFu);
  dst[209] = static_cast<std::uint8_t>(d_bits >> 8u);
  if (stats2 != nullptr) {
    atomicAdd(&stats2[0], sig);
    atomicAdd(&stats2[1], err);
  }
}

// ============================================================================
// 2. Reusable Bounded-VRAM CUDA Quantizer Context (<= 1.5 GiB Peak!)
// ============================================================================

struct CudaBuf {
  void* ptr = nullptr;
  std::size_t cap = 0u;
  void ensure(std::size_t bytes) {
    if (bytes <= cap) return;
    if (ptr != nullptr) CUDA_CHECK(cudaFree(ptr));
    CUDA_CHECK(cudaMalloc(&ptr, bytes));
    cap = bytes;
  }
  ~CudaBuf() {
    if (ptr != nullptr) cudaFree(ptr);
  }
};

struct CudaFitq2Engine {
  static constexpr int kMaxGrid = 864;
  CudaBuf d_w, d_wrot, d_qrot, d_x, d_dec, d_words, d_suh, d_sinit, d_sfinal, d_bt, d_stats, d_wq;
  // LDLQ scratch (allocated only if --hessian-dir is active)
  CudaBuf d_wacc, d_u, d_epanel, d_h, d_wh, d_qh, d_qorig;
  // Q8/Q6 scratch (chunked <= 16384 rows -> < 256 MiB!)
  CudaBuf d_qsrc, d_qdst;

  std::size_t peak_allocated_bytes() const noexcept {
    return d_w.cap + d_wrot.cap + d_qrot.cap + d_x.cap + d_dec.cap + d_words.cap + d_suh.cap +
           d_sinit.cap + d_sfinal.cap + d_bt.cap + d_stats.cap + d_wq.cap + d_wacc.cap + d_u.cap +
           d_epanel.cap + d_h.cap + d_wh.cap + d_qh.cap + d_qorig.cap + d_qsrc.cap + d_qdst.cap;
  }

  void launch_viterbi(Fitq2Code code, int beam, const float* dx, std::uint32_t* dwords,
                      float* ddec, int n_tiles, int tw, int out_base, int out_step) {
    const int grid = std::min(n_tiles, kMaxGrid);
    const int beam_k = (beam >= 128) ? 128 : 64;
    d_bt.ensure(static_cast<std::size_t>(grid) * 64u * beam_k * sizeof(std::uint32_t));
    d_wq.ensure(sizeof(int));
    CUDA_CHECK(cudaMemset(d_wq.ptr, 0, sizeof(int)));
    auto* bt_p = static_cast<std::uint32_t*>(d_bt.ptr);
    auto* wq_p = static_cast<int*>(d_wq.ptr);

    if (code == Fitq2Code::T5p5) {
      if (beam_k == 128) {
        fitq2_split_viterbi_kernel<128, 4><<<grid, 128>>>(dx, dwords, ddec, bt_p, wq_p, n_tiles,
                                                          tw, out_base, out_step);
      } else {
        fitq2_split_viterbi_kernel<64, 4><<<grid, 128>>>(dx, dwords, ddec, bt_p, wq_p, n_tiles,
                                                         tw, out_base, out_step);
      }
    } else if (code == Fitq2Code::T3p5) {
      if (beam_k == 128) {
        fitq2_split_viterbi_kernel<128, 2><<<grid, 128>>>(dx, dwords, ddec, bt_p, wq_p, n_tiles,
                                                          tw, out_base, out_step);
      } else {
        fitq2_split_viterbi_kernel<64, 2><<<grid, 128>>>(dx, dwords, ddec, bt_p, wq_p, n_tiles,
                                                         tw, out_base, out_step);
      }
    } else if (code == Fitq2Code::T1p5) {
      if (beam_k == 128) {
        fitq2_split_viterbi_kernel<128, 0><<<grid, 128>>>(dx, dwords, ddec, bt_p, wq_p, n_tiles,
                                                          tw, out_base, out_step);
      } else {
        fitq2_split_viterbi_kernel<64, 0><<<grid, 128>>>(dx, dwords, ddec, bt_p, wq_p, n_tiles,
                                                         tw, out_base, out_step);
      }
    } else if (code == Fitq2Code::T2) {
      if (beam_k == 128) {
        fitq2_syav_viterbi_kernel<128, 8><<<grid, 256>>>(dx, dwords, ddec, bt_p, wq_p, n_tiles, tw,
                                                         out_base, out_step);
      } else {
        fitq2_syav_viterbi_kernel<64, 8><<<grid, 256>>>(dx, dwords, ddec, bt_p, wq_p, n_tiles, tw,
                                                        out_base, out_step);
      }
    } else if (code == Fitq2Code::T2p5) {
      if (beam_k == 128) {
        fitq2_syav_viterbi_kernel<128, 10><<<grid, 256>>>(dx, dwords, ddec, bt_p, wq_p, n_tiles, tw,
                                                          out_base, out_step);
      } else {
        fitq2_syav_viterbi_kernel<64, 10><<<grid, 256>>>(dx, dwords, ddec, bt_p, wq_p, n_tiles, tw,
                                                         out_base, out_step);
      }
    } else {
      if (beam_k == 128) {
        fitq2_syav_viterbi_kernel<128, 12><<<grid, 256>>>(dx, dwords, ddec, bt_p, wq_p, n_tiles, tw,
                                                          out_base, out_step);
      } else {
        fitq2_syav_viterbi_kernel<64, 12><<<grid, 256>>>(dx, dwords, ddec, bt_p, wq_p, n_tiles, tw,
                                                         out_base, out_step);
      }
    }
    CUDA_CHECK(cudaGetLastError());
  }

  bool quantize_fitq2_gpu(const float* w_host, std::uint32_t rows, std::uint32_t cols,
                          Fitq2Code code, std::uint64_t suh_seed, const double* h_orig,
                          int beam_width, bool do_refit, const std::vector<double>& damps,
                          Fitq2QuantResult& out, std::string& err) {
    std::vector<float> suh_signs;
    std::vector<std::uint8_t> suh_bits;
    make_suh_signs(cols, suh_seed, suh_signs, suh_bits);

    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    const int tr = static_cast<int>(rows / 16u);
    const int tc = static_cast<int>(cols / 16u);
    const int tw = static_cast<int>(fitq2_tile_words(code));
    const int n_tiles = tr * tc;

    d_w.ensure(n * sizeof(float));
    d_wrot.ensure(n * sizeof(float));
    d_qrot.ensure(n * sizeof(float));
    d_suh.ensure(cols * sizeof(float));
    d_sinit.ensure(rows * sizeof(float));
    d_sfinal.ensure(rows * sizeof(float));
    d_words.ensure(static_cast<std::size_t>(n_tiles) * tw * sizeof(std::uint32_t));
    d_stats.ensure(3u * sizeof(double));

    CUDA_CHECK(cudaMemcpy(d_w.ptr, w_host, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh.ptr, suh_signs.data(), cols * sizeof(float), cudaMemcpyHostToDevice));

    had128_fwd_kernel<<<dim3(rows, cols / 128u), 128>>>(
        static_cast<const float*>(d_w.ptr), static_cast<const float*>(d_suh.ptr),
        static_cast<float*>(d_wrot.ptr), static_cast<int>(rows), static_cast<int>(cols));
    compute_row_rms_kernel<<<rows, 256>>>(static_cast<const float*>(d_wrot.ptr),
                                          static_cast<float*>(d_sinit.ptr), static_cast<int>(rows),
                                          static_cast<int>(cols), fitq2_syav_prescale(code));
    CUDA_CHECK(cudaGetLastError());

    if (h_orig == nullptr) {
      // Identity Hessian fast path: pack & encode ALL tiles in ONE GPU launch!
      d_x.ensure(static_cast<std::size_t>(n_tiles) * 256u * sizeof(float));
      d_dec.ensure(static_cast<std::size_t>(n_tiles) * 256u * sizeof(float));
      pack_all_tiles_norm_kernel<<<n_tiles, 256>>>(
          static_cast<const float*>(d_wrot.ptr), static_cast<const float*>(d_sinit.ptr),
          static_cast<float*>(d_x.ptr), static_cast<int>(rows), static_cast<int>(cols));
      launch_viterbi(code, beam_width, static_cast<const float*>(d_x.ptr),
                     static_cast<std::uint32_t*>(d_words.ptr), static_cast<float*>(d_dec.ptr),
                     n_tiles, tw, 0, 1);
      unpack_all_tiles_scale_kernel<<<n_tiles, 256>>>(
          static_cast<const float*>(d_dec.ptr), static_cast<const float*>(d_sinit.ptr),
          static_cast<float*>(d_qrot.ptr), static_cast<int>(rows), static_cast<int>(cols));

      CUDA_CHECK(cudaMemset(d_stats.ptr, 0, 3u * sizeof(double)));
      row_refit_euclidean_kernel<<<rows, 256>>>(
          static_cast<const float*>(d_wrot.ptr), static_cast<const float*>(d_qrot.ptr),
          static_cast<const float*>(d_sinit.ptr), static_cast<float*>(d_sfinal.ptr),
          static_cast<double*>(d_stats.ptr), static_cast<int>(rows), static_cast<int>(cols),
          do_refit ? 1 : 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      double stats3[3] = {};
      CUDA_CHECK(cudaMemcpy(stats3, d_stats.ptr, 3u * sizeof(double), cudaMemcpyDeviceToHost));
      std::vector<std::uint32_t> tw_host(static_cast<std::size_t>(n_tiles) * tw);
      std::vector<float> s_final_host(rows);
      CUDA_CHECK(cudaMemcpy(tw_host.data(), d_words.ptr, tw_host.size() * sizeof(std::uint32_t),
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(s_final_host.data(), d_sfinal.ptr, rows * sizeof(float),
                            cudaMemcpyDeviceToHost));

      if (!pack_fitq2_matrix(code, rows, cols, tw_host, s_final_host, &suh_bits, out.blob, err)) {
        return false;
      }
      const double rel1 = std::max(1e-16, stats3[1] / std::max(1e-30, stats3[0]));
      const double rel2 = std::max(1e-16, stats3[2] / std::max(1e-30, stats3[0]));
      out.snr_before_refit_db = 10.0 * std::log10(1.0 / rel1);
      out.snr_after_refit_db = 10.0 * std::log10(1.0 / rel2);
      out.rel_err = rel2;
      out.h_err_abs = stats3[2];
      out.selected_damp = 0.0;
      return true;
    }

    // Full Block-16 Reverse-LDLQ + Multi-Damping Cholesky Selection on GPU!
    const std::vector<double> h_rot = had128_fwd_hessian(h_orig, cols, suh_signs.data());
    std::vector<float> h_f32(static_cast<std::size_t>(cols) * cols);
    for (std::size_t i = 0u; i < h_f32.size(); ++i) h_f32[i] = static_cast<float>(h_orig[i]);
    d_h.ensure(h_f32.size() * sizeof(float));
    d_wh.ensure(n * sizeof(float));
    d_qh.ensure(n * sizeof(float));
    d_qorig.ensure(n * sizeof(float));
    d_wacc.ensure(n * sizeof(float));
    d_u.ensure(h_f32.size() * sizeof(float));
    constexpr int kBPanel = 256;
    d_epanel.ensure(static_cast<std::size_t>(rows) * kBPanel * sizeof(float));
    d_x.ensure(static_cast<std::size_t>(tr) * 256u * sizeof(float));
    d_dec.ensure(static_cast<std::size_t>(tr) * 256u * sizeof(float));

    CUDA_CHECK(cudaMemcpy(d_h.ptr, h_f32.data(), h_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
    {
      dim3 blk(32, 32);
      dim3 grd((cols + 31u) / 32u, (rows + 31u) / 32u);
      sgemm_tiled_kernel<<<grd, blk>>>(static_cast<const float*>(d_w.ptr), cols,
                                       static_cast<const float*>(d_h.ptr), cols,
                                       static_cast<float*>(d_wh.ptr), cols, rows, cols, cols, 0.0f);
      CUDA_CHECK(cudaGetLastError());
    }

    const std::vector<double> damp_list = damps.empty() ? std::vector<double>{1e-2} : damps;
    double best_e2 = std::numeric_limits<double>::infinity();
    bool have_best = false;

    for (const double damp : damp_list) {
      std::vector<float> u_host;
      factor_reverse_ldlq_f64(h_rot.data(), cols, damp, u_host);
      CUDA_CHECK(cudaMemcpy(d_u.ptr, u_host.data(), u_host.size() * sizeof(float),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_wacc.ptr, 0, n * sizeof(float)));

      for (int ct = 0; ct < tc; ++ct) {
        const int c0 = ct * 16;
        const int c1 = c0 + 16;
        const int panel_start = (c0 / kBPanel) * kBPanel;
        const int panel_end = std::min<int>(panel_start + kBPanel, static_cast<int>(cols));
        const int p_off = c0 - panel_start;

        ldlq_prep_strip_kernel<<<(rows + 255u) / 256u, 256>>>(
            static_cast<const float*>(d_wrot.ptr), static_cast<const float*>(d_wacc.ptr),
            static_cast<const float*>(d_u.ptr), static_cast<const float*>(d_sinit.ptr),
            static_cast<float*>(d_x.ptr), rows, cols, c0);
        launch_viterbi(code, beam_width, static_cast<const float*>(d_x.ptr),
                       static_cast<std::uint32_t*>(d_words.ptr), static_cast<float*>(d_dec.ptr), tr,
                       tw, ct, tc);
        ldlq_scatter_strip_kernel<<<(rows + 255u) / 256u, 256>>>(
            static_cast<const float*>(d_wrot.ptr), static_cast<const float*>(d_dec.ptr),
            static_cast<const float*>(d_sinit.ptr), static_cast<const float*>(d_u.ptr),
            static_cast<float*>(d_qrot.ptr), static_cast<float*>(d_wacc.ptr),
            static_cast<float*>(d_epanel.ptr), rows, cols, c0, p_off, panel_end, kBPanel);

        if (c1 == panel_end && panel_end < static_cast<int>(cols)) {
          const int pw = panel_end - panel_start;
          const int trail = static_cast<int>(cols) - panel_end;
          dim3 blk(32, 32);
          dim3 grd((trail + 31) / 32, (rows + 31) / 32);
          sgemm_tiled_kernel<<<grd, blk>>>(
              static_cast<const float*>(d_epanel.ptr), kBPanel,
              static_cast<const float*>(d_u.ptr) + static_cast<std::size_t>(panel_start) * cols +
                  panel_end,
              cols, static_cast<float*>(d_wacc.ptr) + panel_end, cols, rows, trail, pw, 1.0f);
        }
      }

      had128_inv_kernel<<<dim3(rows, cols / 128u), 128>>>(
          static_cast<const float*>(d_qrot.ptr), static_cast<const float*>(d_suh.ptr),
          static_cast<float*>(d_qorig.ptr), rows, cols);
      {
        dim3 blk(32, 32);
        dim3 grd((cols + 31u) / 32u, (rows + 31u) / 32u);
        sgemm_tiled_kernel<<<grd, blk>>>(static_cast<const float*>(d_qorig.ptr), cols,
                                         static_cast<const float*>(d_h.ptr), cols,
                                         static_cast<float*>(d_qh.ptr), cols, rows, cols, cols, 0.0f);
      }
      CUDA_CHECK(cudaMemset(d_stats.ptr, 0, 3u * sizeof(double)));
      row_refit_hessian_kernel<<<rows, 256>>>(
          static_cast<const float*>(d_w.ptr), static_cast<const float*>(d_qorig.ptr),
          static_cast<const float*>(d_wh.ptr), static_cast<const float*>(d_qh.ptr),
          static_cast<const float*>(d_sinit.ptr), static_cast<float*>(d_sfinal.ptr),
          static_cast<double*>(d_stats.ptr), rows, cols, do_refit ? 1 : 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      double stats3[3] = {};
      CUDA_CHECK(cudaMemcpy(stats3, d_stats.ptr, 3u * sizeof(double), cudaMemcpyDeviceToHost));
      if (!have_best || stats3[2] < best_e2) {
        have_best = true;
        best_e2 = stats3[2];
        std::vector<std::uint32_t> tw_host(static_cast<std::size_t>(n_tiles) * tw);
        std::vector<float> s_final_host(rows);
        CUDA_CHECK(cudaMemcpy(tw_host.data(), d_words.ptr, tw_host.size() * sizeof(std::uint32_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s_final_host.data(), d_sfinal.ptr, rows * sizeof(float),
                              cudaMemcpyDeviceToHost));
        Fitq2QuantResult cand;
        if (!pack_fitq2_matrix(code, rows, cols, tw_host, s_final_host, &suh_bits, cand.blob, err)) {
          return false;
        }
        const double rel1 = std::max(1e-16, stats3[1] / std::max(1e-30, stats3[0]));
        const double rel2 = std::max(1e-16, stats3[2] / std::max(1e-30, stats3[0]));
        cand.snr_before_refit_db = 10.0 * std::log10(1.0 / rel1);
        cand.snr_after_refit_db = 10.0 * std::log10(1.0 / rel2);
        cand.rel_err = rel2;
        cand.h_err_abs = stats3[2];
        cand.selected_damp = damp;
        out = std::move(cand);
      }
    }
    return have_best;
  }

  // Ultra-fast Block-128 Hessian Reverse-LDLQ + Multi-Damping Cholesky Selection on GPU:
  // Only 8 Viterbi launches per damping (all superblocks in parallel!) & <= 6 MiB Hessian VRAM!
  bool quantize_fitq2_blk128_gpu(const float* w_host, std::uint32_t rows, std::uint32_t cols,
                                 Fitq2Code code, std::uint64_t suh_seed, const double* h_blk128,
                                 int beam_width, bool do_refit, const std::vector<double>& damps,
                                 Fitq2QuantResult& out, std::string& err) {
    std::vector<float> suh_signs;
    std::vector<std::uint8_t> suh_bits;
    make_suh_signs(cols, suh_seed, suh_signs, suh_bits);

    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    const int tr = static_cast<int>(rows / 16u);
    const int tc = static_cast<int>(cols / 16u);
    const int n_blk = static_cast<int>(cols / 128u);
    const int tw = static_cast<int>(fitq2_tile_words(code));
    const int n_tiles = tr * tc;
    const int strip_tiles = tr * n_blk;

    const std::vector<double> h_rot_blk = had128_fwd_hessian_blk128(h_blk128, cols, suh_signs.data());
    std::vector<float> h_blk_f32(static_cast<std::size_t>(n_blk) * 16384u);
    for (std::size_t i = 0u; i < h_blk_f32.size(); ++i) h_blk_f32[i] = static_cast<float>(h_blk128[i]);

    d_w.ensure(n * sizeof(float));
    d_wrot.ensure(n * sizeof(float));
    d_qrot.ensure(n * sizeof(float));
    d_qorig.ensure(n * sizeof(float));
    d_wacc.ensure(n * sizeof(float));
    d_suh.ensure(cols * sizeof(float));
    d_sinit.ensure(rows * sizeof(float));
    d_sfinal.ensure(rows * sizeof(float));
    d_words.ensure(static_cast<std::size_t>(n_tiles) * tw * sizeof(std::uint32_t));
    d_stats.ensure(3u * sizeof(double));
    d_h.ensure(h_blk_f32.size() * sizeof(float));
    d_u.ensure(h_blk_f32.size() * sizeof(float));
    d_wh.ensure(n * sizeof(float));
    d_qh.ensure(n * sizeof(float));
    d_x.ensure(static_cast<std::size_t>(strip_tiles) * 256u * sizeof(float));
    d_dec.ensure(static_cast<std::size_t>(strip_tiles) * 256u * sizeof(float));

    CUDA_CHECK(cudaMemcpy(d_w.ptr, w_host, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh.ptr, suh_signs.data(), cols * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_h.ptr, h_blk_f32.data(), h_blk_f32.size() * sizeof(float),
                          cudaMemcpyHostToDevice));

    had128_fwd_kernel<<<dim3(rows, n_blk), 128>>>(
        static_cast<const float*>(d_w.ptr), static_cast<const float*>(d_suh.ptr),
        static_cast<float*>(d_wrot.ptr), static_cast<int>(rows), static_cast<int>(cols));
    compute_row_rms_kernel<<<rows, 256>>>(static_cast<const float*>(d_wrot.ptr),
                                          static_cast<float*>(d_sinit.ptr), static_cast<int>(rows),
                                          static_cast<int>(cols), fitq2_syav_prescale(code));
    blk128_rmatmul_kernel<<<dim3(rows, n_blk), 128>>>(
        static_cast<const float*>(d_w.ptr), static_cast<const float*>(d_h.ptr),
        static_cast<float*>(d_wh.ptr), static_cast<int>(rows), static_cast<int>(cols));
    CUDA_CHECK(cudaGetLastError());

    const std::vector<double> damp_list = damps.empty() ? std::vector<double>{1e-2} : damps;
    double best_e2 = std::numeric_limits<double>::infinity();
    bool have_best = false;

    for (const double damp : damp_list) {
      std::vector<float> u_blk_host;
      factor_reverse_ldlq_blk128_f64(h_rot_blk.data(), cols, damp, u_blk_host);
      CUDA_CHECK(cudaMemcpy(d_u.ptr, u_blk_host.data(), u_blk_host.size() * sizeof(float),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_wacc.ptr, 0, n * sizeof(float)));

      dim3 blk_grid((rows + 255u) / 256u, static_cast<unsigned>(n_blk));
      for (int local_ct = 0; local_ct < 8; ++local_ct) {
        ldlq_prep_blk128_strip_kernel<<<blk_grid, 256>>>(
            static_cast<const float*>(d_wrot.ptr), static_cast<const float*>(d_wacc.ptr),
            static_cast<const float*>(d_u.ptr), static_cast<const float*>(d_sinit.ptr),
            static_cast<float*>(d_x.ptr), static_cast<int>(rows), static_cast<int>(cols), local_ct);
        launch_viterbi(code, beam_width, static_cast<const float*>(d_x.ptr),
                       static_cast<std::uint32_t*>(d_words.ptr), static_cast<float*>(d_dec.ptr),
                       strip_tiles, tw, local_ct, 8);
        ldlq_scatter_blk128_strip_kernel<<<blk_grid, 256>>>(
            static_cast<const float*>(d_wrot.ptr), static_cast<const float*>(d_dec.ptr),
            static_cast<const float*>(d_sinit.ptr), static_cast<const float*>(d_u.ptr),
            static_cast<float*>(d_qrot.ptr), static_cast<float*>(d_wacc.ptr),
            static_cast<int>(rows), static_cast<int>(cols), local_ct);
      }

      had128_inv_kernel<<<dim3(rows, n_blk), 128>>>(
          static_cast<const float*>(d_qrot.ptr), static_cast<const float*>(d_suh.ptr),
          static_cast<float*>(d_qorig.ptr), static_cast<int>(rows), static_cast<int>(cols));
      blk128_rmatmul_kernel<<<dim3(rows, n_blk), 128>>>(
          static_cast<const float*>(d_qorig.ptr), static_cast<const float*>(d_h.ptr),
          static_cast<float*>(d_qh.ptr), static_cast<int>(rows), static_cast<int>(cols));
      CUDA_CHECK(cudaMemset(d_stats.ptr, 0, 3u * sizeof(double)));
      row_refit_hessian_kernel<<<rows, 256>>>(
          static_cast<const float*>(d_w.ptr), static_cast<const float*>(d_qorig.ptr),
          static_cast<const float*>(d_wh.ptr), static_cast<const float*>(d_qh.ptr),
          static_cast<const float*>(d_sinit.ptr), static_cast<float*>(d_sfinal.ptr),
          static_cast<double*>(d_stats.ptr), static_cast<int>(rows), static_cast<int>(cols),
          do_refit ? 1 : 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      double stats3[3] = {};
      CUDA_CHECK(cudaMemcpy(stats3, d_stats.ptr, 3u * sizeof(double), cudaMemcpyDeviceToHost));
      if (!have_best || stats3[2] < best_e2) {
        have_best = true;
        best_e2 = stats3[2];
        std::vector<std::uint32_t> tw_host(static_cast<std::size_t>(n_tiles) * tw);
        std::vector<float> s_final_host(rows);
        CUDA_CHECK(cudaMemcpy(tw_host.data(), d_words.ptr, tw_host.size() * sizeof(std::uint32_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s_final_host.data(), d_sfinal.ptr, rows * sizeof(float),
                              cudaMemcpyDeviceToHost));
        Fitq2QuantResult cand;
        if (!pack_fitq2_matrix(code, rows, cols, tw_host, s_final_host, &suh_bits, cand.blob, err)) {
          return false;
        }
        const double rel1 = std::max(1e-16, stats3[1] / std::max(1e-30, stats3[0]));
        const double rel2 = std::max(1e-16, stats3[2] / std::max(1e-30, stats3[0]));
        cand.snr_before_refit_db = 10.0 * std::log10(1.0 / rel1);
        cand.snr_after_refit_db = 10.0 * std::log10(1.0 / rel2);
        cand.rel_err = rel2;
        cand.h_err_abs = stats3[2];
        cand.selected_damp = damp;
        out = std::move(cand);
      }
    }
    return have_best;
  }

  // Chunked GPU Q8_0 / Q6_K encoder (keeps VRAM < 256 MiB even for 131072x3072 mouth!).
  bool quantize_block_gpu(const float* vals, std::size_t n, bool is_q6k,
                          std::vector<std::uint8_t>& out, double& out_snr_db, std::string& err,
                          double* out_rel_err = nullptr, double* out_err_abs = nullptr) {
    const std::size_t blk_elems = is_q6k ? 256u : 32u;
    const std::size_t blk_bytes = is_q6k ? 210u : 34u;
    if ((n % blk_elems) != 0u) {
      err = "block quant count not divisible by block size";
      return false;
    }
    out.resize((n / blk_elems) * blk_bytes);
    constexpr std::size_t kChunkElems = 32u * 1024u * 1024u;  // 128 MiB float32 chunk
    d_qsrc.ensure(std::min(n, kChunkElems) * sizeof(float));
    d_qdst.ensure((std::min(n, kChunkElems) / blk_elems) * blk_bytes);
    d_stats.ensure(2u * sizeof(double));
    CUDA_CHECK(cudaMemset(d_stats.ptr, 0, 2u * sizeof(double)));

    std::size_t done = 0u;
    while (done < n) {
      const std::size_t cur = std::min(kChunkElems, n - done);
      const std::size_t cur_blks = cur / blk_elems;
      CUDA_CHECK(cudaMemcpy(d_qsrc.ptr, vals + done, cur * sizeof(float), cudaMemcpyHostToDevice));
      const int grd = static_cast<int>((cur_blks + 255u) / 256u);
      if (is_q6k) {
        quant_q6_k_kernel<<<grd, 256>>>(static_cast<const float*>(d_qsrc.ptr),
                                        static_cast<std::uint8_t*>(d_qdst.ptr),
                                        static_cast<double*>(d_stats.ptr), cur_blks);
      } else {
        quant_q8_0_kernel<<<grd, 256>>>(static_cast<const float*>(d_qsrc.ptr),
                                        static_cast<std::uint8_t*>(d_qdst.ptr),
                                        static_cast<double*>(d_stats.ptr), cur_blks);
      }
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaMemcpy(out.data() + (done / blk_elems) * blk_bytes, d_qdst.ptr,
                            cur_blks * blk_bytes, cudaMemcpyDeviceToHost));
      done += cur;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    double s2[2] = {};
    CUDA_CHECK(cudaMemcpy(s2, d_stats.ptr, 2u * sizeof(double), cudaMemcpyDeviceToHost));
    const double sig = std::max(1e-30, s2[0]);
    const double err2 = std::max(0.0, s2[1]);
    out_snr_db = 10.0 * std::log10(sig / std::max(1e-30, err2));
    if (out_rel_err != nullptr) *out_rel_err = err2 / sig;
    if (out_err_abs != nullptr) *out_err_abs = err2;
    return true;
  }
};

// ============================================================================
// 3. Sharded Safetensors + F32 Directory + Hessian Loader
// ============================================================================

struct StTensorLoc {
  std::string path;
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::uint64_t abs_offset = 0u;
  std::uint64_t byte_len = 0u;
};

struct SafetensorsDir {
  std::map<std::string, StTensorLoc> tensors;

  bool open_file(const std::string& path, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      err = "cannot open safetensors file: " + path;
      return false;
    }
    std::uint64_t hlen = 0u;
    in.read(reinterpret_cast<char*>(&hlen), 8);
    if (!in || hlen == 0u || hlen > 200ull * 1024ull * 1024ull) {
      err = "invalid safetensors header length in " + path;
      return false;
    }
    std::string hdr(static_cast<std::size_t>(hlen), '\0');
    in.read(hdr.data(), static_cast<std::streamsize>(hlen));
    if (!in) {
      err = "short safetensors header in " + path;
      return false;
    }
    // Parse top-level JSON object: "tensor_name": { "dtype": ..., "shape": [...], "data_offsets": [a, b] }
    std::size_t i = 0u;
    auto skip_ws = [&]() {
      while (i < hdr.size() && (hdr[i] == ' ' || hdr[i] == '\n' || hdr[i] == '\r' || hdr[i] == '\t'))
        ++i;
    };
    auto parse_str = [&](std::string& out) -> bool {
      skip_ws();
      if (i >= hdr.size() || hdr[i] != '"') return false;
      ++i;
      out.clear();
      while (i < hdr.size() && hdr[i] != '"') {
        if (hdr[i] == '\\' && i + 1u < hdr.size()) ++i;
        out.push_back(hdr[i++]);
      }
      if (i >= hdr.size()) return false;
      ++i;
      return true;
    };
    auto skip_value = [&]() {
      skip_ws();
      if (i >= hdr.size()) return;
      if (hdr[i] == '"') {
        std::string tmp;
        parse_str(tmp);
      } else if (hdr[i] == '{' || hdr[i] == '[') {
        int depth = 0;
        bool in_s = false;
        while (i < hdr.size()) {
          if (hdr[i] == '"' && (i == 0u || hdr[i - 1u] != '\\')) in_s = !in_s;
          if (!in_s) {
            if (hdr[i] == '{' || hdr[i] == '[') ++depth;
            else if (hdr[i] == '}' || hdr[i] == ']') {
              --depth;
              if (depth == 0) {
                ++i;
                break;
              }
            }
          }
          ++i;
        }
      } else {
        while (i < hdr.size() && hdr[i] != ',' && hdr[i] != '}' && hdr[i] != ']') ++i;
      }
    };

    skip_ws();
    if (i >= hdr.size() || hdr[i] != '{') {
      err = "safetensors header does not start with '{'";
      return false;
    }
    ++i;
    while (i < hdr.size()) {
      skip_ws();
      if (i < hdr.size() && hdr[i] == '}') break;
      std::string key;
      if (!parse_str(key)) break;
      skip_ws();
      if (i >= hdr.size() || hdr[i] != ':') break;
      ++i;
      skip_ws();
      if (key == "__metadata__") {
        skip_value();
      } else if (i < hdr.size() && hdr[i] == '{') {
        const std::size_t obj_start = i;
        skip_value();
        const std::size_t obj_end = i;
        const std::string_view obj(hdr.data() + obj_start, obj_end - obj_start);
        StTensorLoc loc;
        loc.path = path;
        auto find_field = [&](std::string_view field) -> std::string_view {
          const std::string q = "\"" + std::string(field) + "\"";
          const std::size_t p = obj.find(q);
          if (p == std::string_view::npos) return {};
          const std::size_t c = obj.find(':', p + q.size());
          if (c == std::string_view::npos) return {};
          std::size_t s = c + 1u;
          while (s < obj.size() && (obj[s] == ' ' || obj[s] == '\t' || obj[s] == '\n')) ++s;
          if (s >= obj.size()) return {};
          if (obj[s] == '"') {
            const std::size_t e = obj.find('"', s + 1u);
            return (e == std::string_view::npos) ? std::string_view{} : obj.substr(s + 1u, e - s - 1u);
          }
          if (obj[s] == '[') {
            const std::size_t e = obj.find(']', s);
            return (e == std::string_view::npos) ? std::string_view{} : obj.substr(s, e - s + 1u);
          }
          return {};
        };
        auto parse_ints = [](std::string_view sv) {
          std::vector<std::int64_t> v;
          std::size_t p = 0u;
          while (p < sv.size()) {
            if ((sv[p] >= '0' && sv[p] <= '9') || sv[p] == '-') {
              bool neg = (sv[p] == '-');
              if (neg) ++p;
              std::int64_t val = 0;
              while (p < sv.size() && sv[p] >= '0' && sv[p] <= '9') {
                val = val * 10 + (sv[p] - '0');
                ++p;
              }
              v.push_back(neg ? -val : val);
            } else {
              ++p;
            }
          }
          return v;
        };
        loc.dtype = std::string(find_field("dtype"));
        loc.shape = parse_ints(find_field("shape"));
        const auto offs = parse_ints(find_field("data_offsets"));
        if (offs.size() == 2u && offs[1] >= offs[0]) {
          loc.abs_offset = 8ull + hlen + static_cast<std::uint64_t>(offs[0]);
          loc.byte_len = static_cast<std::uint64_t>(offs[1] - offs[0]);
          tensors[key] = std::move(loc);
        }
      } else {
        skip_value();
      }
      skip_ws();
      if (i < hdr.size() && hdr[i] == ',') ++i;
    }
    return true;
  }

  bool open_dir(const std::string& dir, std::string& err) {
    std::vector<std::string> files;
    for (const auto& entry : fs::directory_iterator(dir)) {
      if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
        files.push_back(entry.path().string());
      }
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
      err = "no .safetensors files found in " + dir;
      return false;
    }
    for (const auto& f : files) {
      if (!open_file(f, err)) return false;
    }
    return true;
  }

  bool read_f32(const std::string& name, std::vector<float>& out, std::string& err) const {
    const auto it = tensors.find(name);
    if (it == tensors.end()) {
      err = "tensor not found in safetensors: " + name;
      return false;
    }
    const auto& loc = it->second;
    std::ifstream in(loc.path, std::ios::binary);
    if (!in) {
      err = "cannot open shard: " + loc.path;
      return false;
    }
    in.seekg(static_cast<std::streamoff>(loc.abs_offset), std::ios::beg);
    std::size_t elems = 1u;
    for (std::int64_t d : loc.shape) elems *= static_cast<std::size_t>(d);
    if (loc.dtype == "BF16") {
      std::vector<std::uint16_t> raw(elems);
      in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(elems * 2u));
      if (!in) { err = "short BF16 read: " + name; return false; }
      out.resize(elems);
      for (std::size_t i = 0u; i < elems; ++i) out[i] = bf16_bits_to_f32(raw[i]);
    } else if (loc.dtype == "F16") {
      std::vector<std::uint16_t> raw(elems);
      in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(elems * 2u));
      if (!in) { err = "short F16 read: " + name; return false; }
      out.resize(elems);
      for (std::size_t i = 0u; i < elems; ++i) out[i] = f16_bits_to_f32(raw[i]);
    } else if (loc.dtype == "F32") {
      out.resize(elems);
      in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(elems * 4u));
      if (!in) { err = "short F32 read: " + name; return false; }
    } else {
      err = "unsupported safetensors dtype " + loc.dtype + " for " + name;
      return false;
    }
    return true;
  }
};

struct Dory2WeightSource {
  std::string f32_dir;
  SafetensorsDir stock_st;
  bool has_stock = false;

  bool load_tensor(const std::string& name, std::size_t expected_elems, std::vector<float>& out,
                   std::string& err) const {
    if (!f32_dir.empty()) {
      const fs::path p = fs::path(f32_dir) / (name + ".f32");
      if (fs::is_regular_file(p)) {
        std::ifstream in(p, std::ios::binary);
        if (!in) { err = "cannot open F32 file: " + p.string(); return false; }
        out.resize(expected_elems);
        in.read(reinterpret_cast<char*>(out.data()),
                static_cast<std::streamsize>(expected_elems * sizeof(float)));
        if (!in) { err = "short F32 read: " + p.string(); return false; }
        return true;
      }
    }
    if (has_stock) {
      if (!stock_st.read_f32(name, out, err)) return false;
      if (out.size() != expected_elems) {
        err = "element count mismatch for " + name;
        return false;
      }
      return true;
    }
    err = "tensor not found in F32 dir or stock fallback: " + name;
    return false;
  }
};

enum class HessianKind : std::uint8_t { None = 0, Dense = 1, Blk128 = 2 };

std::string dory2_hessian_space_key(const Dory2TensorPlanEntry& entry) {
  if (entry.name == "lm_head.weight") return "lm_head.in_x";
  if (entry.name == "model.state_update.proj.weight") return "state_update.in_x";
  if (entry.layer >= 0) {
    const std::string pfx = "model.layers." + std::to_string(entry.layer) + ".";
    if (entry.name.find("mixer.down_proj") != std::string::npos) return pfx + "mlp_act";
    if (entry.name.find("mixer.out_proj") != std::string::npos) return pfx + "gdp_out";
    if (entry.name.find("mixer.o_proj") != std::string::npos) return pfx + "attn_out";
    if (entry.name.find("loop_conditioning.down_proj") != std::string::npos) return pfx + "cond_in";
    if (entry.name.find("loop_conditioning.up_proj") != std::string::npos) return pfx + "cond_mid";
    if (entry.name.find("mixer.") != std::string::npos) return pfx + "in_x";
  }
  return entry.name;
}

HessianKind load_optional_hessian(const std::string& hess_dir, const Dory2TensorPlanEntry& entry,
                                  std::size_t cols, std::vector<double>& out_h) {
  if (hess_dir.empty()) return HessianKind::None;
  // 1. Direct dense raw F32 file: <hess_dir>/<tensor_name>.f32 or .h.f32
  for (const char* ext : {".f32", ".h.f32"}) {
    const fs::path p = fs::path(hess_dir) / (entry.name + ext);
    if (fs::is_regular_file(p) && fs::file_size(p) == cols * cols * sizeof(float)) {
      std::ifstream in(p, std::ios::binary);
      std::vector<float> tmp(cols * cols);
      in.read(reinterpret_cast<char*>(tmp.data()),
              static_cast<std::streamsize>(tmp.size() * sizeof(float)));
      if (in) {
        out_h.resize(cols * cols);
        for (std::size_t i = 0u; i < tmp.size(); ++i) out_h[i] = static_cast<double>(tmp[i]);
        return HessianKind::Dense;
      }
    }
  }
  // 2. Native annul_dory2_serve --collect-hessians Block-128 Gram file: <space_key>.blk128.f32
  if ((cols % 128u) == 0u) {
    const std::size_t expect_elems = (cols / 128u) * 128u * 128u;
    const std::string space_key = dory2_hessian_space_key(entry);
    std::vector<std::string> cand_names = {entry.name + ".blk128.f32", space_key + ".blk128.f32"};
    if (entry.layer >= 0 && entry.name.find("loop_conditioning.down_proj") != std::string::npos) {
      // Seamless backward compatibility with older 211-space Hessian dirs lacking cond_in.blk128.f32.
      cand_names.push_back("model.layers." + std::to_string(entry.layer) + ".in_x.blk128.f32");
    }
    for (const std::string& cand_name : cand_names) {
      const fs::path bp = fs::path(hess_dir) / cand_name;
      if (fs::is_regular_file(bp) && fs::file_size(bp) == expect_elems * sizeof(float)) {
        std::ifstream in(bp, std::ios::binary);
        std::vector<float> tmp(expect_elems);
        in.read(reinterpret_cast<char*>(tmp.data()),
                static_cast<std::streamsize>(tmp.size() * sizeof(float)));
        if (in) {
          out_h.resize(expect_elems);
          for (std::size_t i = 0u; i < tmp.size(); ++i) out_h[i] = static_cast<double>(tmp[i]);
          return HessianKind::Blk128;
        }
      }
    }
  }
  // 3. Per-layer safetensors: <hess_dir>/layer_{l:02}.hessian.safetensors
  if (entry.layer >= 0) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "layer_%02d.hessian.safetensors", entry.layer);
    const fs::path lp = fs::path(hess_dir) / buf;
    if (fs::is_regular_file(lp)) {
      SafetensorsDir st;
      std::string err;
      if (st.open_file(lp.string(), err)) {
        std::vector<std::string> keys = {entry.name};
        if (entry.name.find("down_proj") != std::string::npos) keys.push_back("down_in");
        else if (entry.name.find("up_proj") != std::string::npos) keys.push_back("mlp_in");
        else if (entry.name.find("o_proj") != std::string::npos) keys.push_back("o_in");
        else if (entry.name.find("out_proj") != std::string::npos) keys.push_back("gdp_out_in");
        else keys.push_back("attn_in");
        for (const auto& k : keys) {
          std::vector<float> tmp;
          if (st.read_f32(k, tmp, err) && tmp.size() == cols * cols) {
            out_h.resize(cols * cols);
            for (std::size_t i = 0u; i < tmp.size(); ++i) out_h[i] = static_cast<double>(tmp[i]);
            return HessianKind::Dense;
          }
        }
      }
    }
  }
  return HessianKind::None;
}

struct HessianManifestInfo {
  bool loaded = false;
  double fallback_samples = 8192.0;
  std::map<std::string, double> samples_by_key;
};

struct HessianManifestCache {
  std::map<std::string, HessianManifestInfo> by_dir;

  double lookup_samples(const std::string& dir, const std::string& space_key,
                        const std::string& tensor_name) {
    if (dir.empty()) return 8192.0;
    auto& info = by_dir[dir];
    if (!info.loaded) {
      info.loaded = true;
      const fs::path mp = fs::path(dir) / "manifest.json";
      std::ifstream in(mp);
      if (in) {
        std::stringstream buf;
        buf << in.rdbuf();
        const std::string txt = buf.str();
        // Parse per-key `"key": { ... "n_samples": <N> ... }` and top-level `"n_samples"` / `"total_tokens"`.
        auto extract_num_after = [&](std::size_t pos, double& val) -> bool {
          while (pos < txt.size() && (txt[pos] == ' ' || txt[pos] == '\t' || txt[pos] == ':' ||
                                      txt[pos] == '\n' || txt[pos] == '\r')) {
            ++pos;
          }
          if (pos >= txt.size()) return false;
          char* endp = nullptr;
          const double v = std::strtod(txt.c_str() + pos, &endp);
          if (endp == txt.c_str() + pos || !std::isfinite(v) || v <= 0.0) return false;
          val = v;
          return true;
        };
        std::size_t pos = 0u;
        double sum_n = 0.0;
        std::size_t cnt_n = 0u;
        while ((pos = txt.find("\"n_samples\"", pos)) != std::string::npos) {
          double v = 0.0;
          if (extract_num_after(pos + 11u, v)) {
            sum_n += v;
            ++cnt_n;
            // Walk back to enclosing object key `"<key>": { ...`
            const std::size_t brace = txt.rfind('{', pos);
            if (brace != std::string::npos) {
              const std::size_t colon = txt.rfind(':', brace);
              const std::size_t q2 = (colon != std::string::npos) ? txt.rfind('"', colon) : std::string::npos;
              const std::size_t q1 = (q2 != std::string::npos && q2 > 0u) ? txt.rfind('"', q2 - 1u) : std::string::npos;
              if (q1 != std::string::npos && q2 > q1 + 1u) {
                const std::string key = txt.substr(q1 + 1u, q2 - q1 - 1u);
                if (key != "spaces") info.samples_by_key[key] = v;
              }
            }
          }
          pos += 11u;
        }
        if (cnt_n > 0u) {
          info.fallback_samples = sum_n / static_cast<double>(cnt_n);
        } else {
          const std::size_t tp = txt.find("\"total_tokens\"");
          double v = 0.0;
          if (tp != std::string::npos && extract_num_after(tp + 14u, v)) {
            info.fallback_samples = v;
          }
        }
      }
    }
    if (auto it = info.samples_by_key.find(space_key); it != info.samples_by_key.end()) {
      return it->second;
    }
    if (auto it = info.samples_by_key.find(tensor_name); it != info.samples_by_key.end()) {
      return it->second;
    }
    return info.fallback_samples;
  }
};

double hessian_mean_diag(HessianKind kind, std::size_t cols, const std::vector<double>& h) {
  double sum = 0.0;
  if (kind == HessianKind::Blk128 && (cols % 128u) == 0u) {
    const std::size_t n_blk = cols / 128u;
    for (std::size_t b = 0u; b < n_blk; ++b) {
      const double* hb = h.data() + b * 128u * 128u;
      for (std::size_t i = 0u; i < 128u; ++i) sum += std::max(0.0, hb[i * 128u + i]);
    }
  } else if (kind == HessianKind::Dense) {
    for (std::size_t i = 0u; i < cols; ++i) sum += std::max(0.0, h[i * cols + i]);
  }
  return std::max(1e-12, sum / static_cast<double>(std::max<std::size_t>(1u, cols)));
}

void apply_hessian_diag_shrinkage(HessianKind kind, std::size_t cols, double alpha,
                                  std::vector<double>& h) {
  alpha = std::clamp(alpha, 0.0, 1.0);
  if (alpha <= 0.0 || h.empty()) return;
  const double md = hessian_mean_diag(kind, cols, h);
  const double keep = 1.0 - alpha;
  const double add_d = alpha * md;
  for (double& v : h) v *= keep;
  if (kind == HessianKind::Blk128 && (cols % 128u) == 0u) {
    const std::size_t n_blk = cols / 128u;
    for (std::size_t b = 0u; b < n_blk; ++b) {
      double* hb = h.data() + b * 128u * 128u;
      for (std::size_t i = 0u; i < 128u; ++i) hb[i * 128u + i] += add_d;
    }
  } else if (kind == HessianKind::Dense) {
    for (std::size_t i = 0u; i < cols; ++i) h[i * cols + i] += add_d;
  }
}

std::vector<double> dense_hessian_to_blk128(std::size_t cols, const std::vector<double>& h_dense) {
  const std::size_t n_blk = cols / 128u;
  std::vector<double> out(n_blk * 128u * 128u, 0.0);
  for (std::size_t b = 0u; b < n_blk; ++b) {
    const std::size_t base = b * 128u;
    double* dst = out.data() + b * 128u * 128u;
    for (std::size_t i = 0u; i < 128u; ++i) {
      std::memcpy(dst + i * 128u, h_dense.data() + (base + i) * cols + base, 128u * sizeof(double));
    }
  }
  return out;
}

// ============================================================================
// 3b. Cut-Once, Assemble-Many Bank Serialization & Metrics Helpers
// ============================================================================

std::string sanitize_bank_name(std::string_view name) {
  std::string out;
  out.reserve(name.size());
  for (char c : name) {
    if (c == '/' || c == '\\' || c == ' ' || c == ':') out.push_back('_');
    else out.push_back(c);
  }
  return out;
}

fs::path bank_bin_path(const std::string& bank_dir, const std::string& name, Dory2MatFormat fmt) {
  return fs::path(bank_dir) /
         (sanitize_bank_name(name) + "." + dory2_format_short_name(fmt) + ".bin");
}

fs::path bank_json_path(const std::string& bank_dir, const std::string& name, Dory2MatFormat fmt) {
  return fs::path(bank_dir) /
         (sanitize_bank_name(name) + "." + dory2_format_short_name(fmt) + ".json");
}

std::string escape_json_str(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 4u);
  for (char c : s) {
    if (c == '"' || c == '\\') out.push_back('\\');
    out.push_back(c);
  }
  return out;
}

std::string format_bank_metric_json(const Dory2BankMetric& m) {
  std::ostringstream os;
  os << std::setprecision(17)
     << "{\"name\":\"" << escape_json_str(m.name)
     << "\",\"format\":\"" << dory2_format_short_name(m.format)
     << "\",\"rel_err\":" << m.rel_err
     << ",\"h_err_abs\":" << m.h_err_abs
     << ",\"snr_before_db\":" << m.snr_before_db
     << ",\"snr_after_db\":" << m.snr_after_db
     << ",\"selected_damp\":" << m.selected_damp
     << ",\"payload_bytes\":" << m.payload_bytes << "}";
  return os.str();
}

bool parse_bank_metric_json(std::string_view line, Dory2BankMetric& out) {
  auto find_str = [&](std::string_view key, std::string& dst) -> bool {
    const std::string q = "\"" + std::string(key) + "\"";
    const std::size_t p = line.find(q);
    if (p == std::string_view::npos) return false;
    const std::size_t c = line.find(':', p + q.size());
    if (c == std::string_view::npos) return false;
    const std::size_t q1 = line.find('"', c + 1u);
    if (q1 == std::string_view::npos) return false;
    dst.clear();
    std::size_t i = q1 + 1u;
    while (i < line.size() && line[i] != '"') {
      if (line[i] == '\\' && i + 1u < line.size()) ++i;
      dst.push_back(line[i++]);
    }
    return i < line.size();
  };
  auto find_num = [&](std::string_view key, double& dst) -> bool {
    const std::string q = "\"" + std::string(key) + "\"";
    const std::size_t p = line.find(q);
    if (p == std::string_view::npos) return false;
    const std::size_t c = line.find(':', p + q.size());
    if (c == std::string_view::npos) return false;
    std::size_t s = c + 1u;
    while (s < line.size() && (line[s] == ' ' || line[s] == '\t')) ++s;
    if (s >= line.size()) return false;
    std::string tmp(line.substr(s, std::min<std::size_t>(64u, line.size() - s)));
    char* endp = nullptr;
    const double v = std::strtod(tmp.c_str(), &endp);
    if (endp == tmp.c_str() || !std::isfinite(v)) return false;
    dst = v;
    return true;
  };
  auto find_u64 = [&](std::string_view key, std::uint64_t& dst) -> bool {
    const std::string q = "\"" + std::string(key) + "\"";
    const std::size_t p = line.find(q);
    if (p == std::string_view::npos) return false;
    const std::size_t c = line.find(':', p + q.size());
    if (c == std::string_view::npos) return false;
    std::size_t s = c + 1u;
    while (s < line.size() && (line[s] == ' ' || line[s] == '\t')) ++s;
    if (s >= line.size()) return false;
    std::string tmp(line.substr(s, std::min<std::size_t>(32u, line.size() - s)));
    char* endp = nullptr;
    const unsigned long long v = std::strtoull(tmp.c_str(), &endp, 10);
    if (endp == tmp.c_str()) return false;
    dst = static_cast<std::uint64_t>(v);
    return true;
  };

  Dory2BankMetric m{};
  std::string fmt_s;
  if (!find_str("name", m.name) || !find_str("format", fmt_s)) return false;
  const auto fmt_opt = dory2_format_from_name(fmt_s);
  if (!fmt_opt.has_value()) return false;
  m.format = *fmt_opt;
  find_num("rel_err", m.rel_err);
  find_num("h_err_abs", m.h_err_abs);
  find_num("snr_before_db", m.snr_before_db);
  find_num("snr_after_db", m.snr_after_db);
  find_num("selected_damp", m.selected_damp);
  find_u64("payload_bytes", m.payload_bytes);
  out = std::move(m);
  return true;
}

bool write_file_atomic(const fs::path& dst, const void* data, std::size_t nbytes, std::string& err) {
  const fs::path tmp = dst.string() + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
      err = "cannot open temp file for write: " + tmp.string();
      return false;
    }
    if (nbytes > 0u) {
      out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(nbytes));
    }
    out.flush();
    if (!out) {
      err = "I/O error writing temp file: " + tmp.string();
      return false;
    }
  }
  std::error_code ec;
  fs::rename(tmp, dst, ec);
  if (ec) {
    err = "cannot rename " + tmp.string() + " -> " + dst.string() + ": " + ec.message();
    return false;
  }
  return true;
}

bool load_bank_metrics_dir(
    const std::string& bank_dir,
    std::map<std::pair<std::string, Dory2MatFormat>, Dory2BankMetric>& out, std::string& err) {
  if (!fs::is_directory(bank_dir)) {
    err = "bank directory does not exist: " + bank_dir;
    return false;
  }
  const fs::path jsonl_p = fs::path(bank_dir) / "bank_metrics.jsonl";
  if (fs::is_regular_file(jsonl_p)) {
    std::ifstream in(jsonl_p);
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty()) continue;
      Dory2BankMetric m;
      if (parse_bank_metric_json(line, m)) {
        out[{m.name, m.format}] = std::move(m);
      }
    }
  }
  // Per-file .json fallback (picks up resumed or partial banks too).
  for (const auto& entry : fs::directory_iterator(bank_dir)) {
    if (!entry.is_regular_file() || entry.path().extension() != ".json") continue;
    if (entry.path().filename() == "manifest.json") continue;
    std::ifstream in(entry.path());
    if (!in) continue;
    std::stringstream ss;
    ss << in.rdbuf();
    Dory2BankMetric m;
    if (parse_bank_metric_json(ss.str(), m)) {
      const auto key = std::make_pair(m.name, m.format);
      if (out.find(key) == out.end()) out.emplace(key, std::move(m));
    }
  }
  return true;
}

std::vector<Dory2MatFormat> bank_formats_for_entry(
    const Dory2TensorPlanEntry& e, const std::vector<Dory2MatFormat>& trunk_codes) {
  std::vector<Dory2MatFormat> fmts;
  auto add_unique = [&](Dory2MatFormat f) {
    if (is_fitq2_format(f)) {
      if (e.shape.size() != 2u || (e.shape[0] % 16) != 0 || (e.shape[1] % 128) != 0) return;
    }
    if (std::find(fmts.begin(), fmts.end(), f) == fmts.end()) fmts.push_back(f);
  };
  if (e.in_trunk_budget || e.component == Dory2Component::GdpTrunk ||
      e.component == Dory2Component::MlpTrunk) {
    for (Dory2MatFormat f : trunk_codes) add_unique(f);
  } else if (e.component == Dory2Component::GqaAttn) {
    add_unique(Dory2MatFormat::Q8_0);
    add_unique(Dory2MatFormat::BF16);
  } else if (e.component == Dory2Component::LoopAdapter) {
    add_unique(Dory2MatFormat::Q8_0);
    add_unique(Dory2MatFormat::BF16);
    if (std::find(trunk_codes.begin(), trunk_codes.end(), Dory2MatFormat::Fitq2T3p5) !=
            trunk_codes.end() ||
        e.format == Dory2MatFormat::Fitq2T3p5) {
      add_unique(Dory2MatFormat::Fitq2T3p5);
    }
  } else if (e.component == Dory2Component::Mouth) {
    add_unique(Dory2MatFormat::Q8_0);
    add_unique(Dory2MatFormat::Q6_K);
    add_unique(Dory2MatFormat::BF16);
  } else {
    add_unique(e.format);
  }
  return fmts;
}

struct Relu2LayerCache {
  std::vector<double> a;
  std::vector<double> a2;
  kps::keel::dory2_fitq2_gems::Relu2EqualizeStats stats;
};

void apply_relu2_weight_transform(const std::string& name, std::size_t rows, std::size_t cols,
                                  const Relu2LayerCache& rc, std::vector<float>& w_f32) {
  if (name.ends_with(".mixer.up_proj.weight")) {
    for (std::size_t j = 0u; j < rows; ++j) {
      const float aj = static_cast<float>(rc.a[j]);
      float* rowp = w_f32.data() + j * cols;
      for (std::size_t c = 0u; c < cols; ++c) rowp[c] *= aj;
    }
  } else if (name.ends_with(".mixer.down_proj.weight")) {
    for (std::size_t r = 0u; r < rows; ++r) {
      float* rowp = w_f32.data() + r * cols;
      for (std::size_t j = 0u; j < cols; ++j) {
        rowp[j] = static_cast<float>(static_cast<double>(rowp[j]) / rc.a2[j]);
      }
    }
  }
}

void apply_relu2_hessian_congruence(HessianKind hkind, std::size_t cols, const Relu2LayerCache& rc,
                                    std::vector<double>& h_mat) {
  if (hkind == HessianKind::Blk128 && (cols % 128u) == 0u) {
    const std::size_t n_blk = cols / 128u;
    for (std::size_t b = 0u; b < n_blk; ++b) {
      double* hb = h_mat.data() + b * 128u * 128u;
      const double* a2_b = rc.a2.data() + b * 128u;
      for (std::size_t i = 0u; i < 128u; ++i) {
        const double si = a2_b[i];
        for (std::size_t k = 0u; k < 128u; ++k) {
          hb[i * 128u + k] *= (si * a2_b[k]);
        }
      }
    }
  } else if (hkind == HessianKind::Dense) {
    for (std::size_t i = 0u; i < cols; ++i) {
      const double si = rc.a2[i];
      double* hrow = h_mat.data() + i * cols;
      for (std::size_t k = 0u; k < cols; ++k) {
        hrow[k] *= (si * rc.a2[k]);
      }
    }
  }
}

// ============================================================================
// 4. CLI Driver
// ============================================================================

struct CliArgs {
  std::string model_dir;
  std::string weights_f32_dir;
  std::string stock_fallback_dir;
  std::string out_gguf;
  std::string hessian_dir;
  std::string hessian_fresh;
  std::string hessian_broad;
  double phi_k = 192.0;
  double phi_fresh_weight = 0.50;
  std::string cut_bank_dir;
  std::string from_bank_dir;
  std::vector<Dory2MatFormat> bank_codes = {Dory2MatFormat::Fitq2T2p5, Dory2MatFormat::Fitq2T3,
                                            Dory2MatFormat::Fitq2T3p5, Dory2MatFormat::Q8_0};
  double max_err_bar = 0.0;
  std::string trunk_ceiling = "q8_0";
  bool allow_t5p5 = false;
  bool no_measured_errors = false;
  std::string schedule = "elr_loop_sturmian";
  double target_bpw = 3.00;
  double loop_boost = 1.60;
  double sturmian_eps = 0.20;
  std::string gqa_mode = "q8_0";
  std::string loop_adapter_mode = "q8_0";
  std::string mouth_mode = "q8_0";
  std::string embed_mode = "";
  bool gdp_qk_protect = false;
  double hessian_sensitivity = 0.0;
  double relu2_equalize = 0.0;
  double relu2_max_a2 = 16.0;
  std::string trunk_floor = "t2";
  bool ca_relax = false;
  double ca_valley_floor = 3.25;
  int helix_top_k = 0;
  std::uint32_t helix_rank = 32u;
  double helix_max_mib = 12.0;
  int beam_width = 64;
  bool row_scale_refit = true;
  std::vector<double> damps = {1e-3, 1e-2, 5e-2};
  int verify_sample = 4;
};

HessianKind load_active_hessian(const CliArgs& cli, HessianManifestCache& mcache,
                                const Dory2TensorPlanEntry& entry, std::size_t cols,
                                std::vector<double>& out_h) {
  if (cli.hessian_fresh.empty() && cli.hessian_broad.empty()) {
    return load_optional_hessian(cli.hessian_dir, entry, cols, out_h);
  }
  const std::string& fresh_dir =
      !cli.hessian_fresh.empty() ? cli.hessian_fresh : cli.hessian_dir;
  const std::string& broad_dir = cli.hessian_broad;
  std::vector<double> h_f, h_b;
  HessianKind kf = load_optional_hessian(fresh_dir, entry, cols, h_f);
  HessianKind kb = load_optional_hessian(broad_dir, entry, cols, h_b);
  const std::string space_key = dory2_hessian_space_key(entry);

  if (kf != HessianKind::None && kb != HessianKind::None) {
    if (kf != kb) {
      if (kf == HessianKind::Dense && (cols % 128u) == 0u) {
        h_f = dense_hessian_to_blk128(cols, h_f);
        kf = HessianKind::Blk128;
      } else if (kb == HessianKind::Dense && (cols % 128u) == 0u) {
        h_b = dense_hessian_to_blk128(cols, h_b);
        kb = HessianKind::Blk128;
      }
    }
    if (kf == kb && h_f.size() == h_b.size()) {
      const double md_f = hessian_mean_diag(kf, cols, h_f);
      const double md_b = hessian_mean_diag(kb, cols, h_b);
      const double w_f = std::clamp(cli.phi_fresh_weight, 0.0, 1.0);
      const double w_b = 1.0 - w_f;
      out_h.resize(h_f.size());
      for (std::size_t i = 0u; i < h_f.size(); ++i) {
        out_h[i] = w_f * (h_f[i] / md_f) + w_b * (h_b[i] / md_b);
      }
      const double n_f = mcache.lookup_samples(fresh_dir, space_key, entry.name);
      const double n_b = mcache.lookup_samples(broad_dir, space_key, entry.name);
      const double n_eff =
          (w_f >= 1.0 - 1e-12) ? n_f : ((w_f <= 1e-12) ? n_b : (n_f + n_b));
      if (cli.phi_k > 0.0) {
        apply_hessian_diag_shrinkage(kf, cols, cli.phi_k / (n_eff + cli.phi_k), out_h);
      }
      return kf;
    }
  }
  if (kf != HessianKind::None) {
    out_h = std::move(h_f);
    if (cli.phi_k > 0.0) {
      const double n_f = mcache.lookup_samples(fresh_dir, space_key, entry.name);
      apply_hessian_diag_shrinkage(kf, cols, cli.phi_k / (n_f + cli.phi_k), out_h);
    }
    return kf;
  }
  if (kb != HessianKind::None) {
    out_h = std::move(h_b);
    if (cli.phi_k > 0.0) {
      const double n_b = mcache.lookup_samples(broad_dir, space_key, entry.name);
      apply_hessian_diag_shrinkage(kb, cols, cli.phi_k / (n_b + cli.phi_k), out_h);
    }
    return kb;
  }
  return HessianKind::None;
}

void print_usage(const char* prog) {
  std::cerr
      << "Usage: " << prog << " [options]\n"
      << "  --model <dir>                BF16/F32 safetensors model directory\n"
      << "  --weights-f32-dir <dir>      Per-tensor raw .f32 weights directory\n"
      << "  --stock-fallback <dir>       Stock safetensors fallback for missing .f32 files\n"
      << "  --out <path.gguf>            Output canonical FTQ2 GGUF v3 path\n"
      << "  --cut-bank <dir>             Cut reusable multi-rate bank on GPU (resumable; --out optional)\n"
      << "  --bank-codes <csv>           Trunk formats to cut (default t2p5,t3,t3p5,q8_0; supports t5p5)\n"
      << "  --from-bank <dir>            Assemble --out GGUF from cut bank (<2s, zero GPU Viterbi)\n"
      << "  --max-err-bar <f>            Auto-pin trunk mats with measured T3p5 rel_err > bar (default 0.0)\n"
      << "  --trunk-ceiling <m>          t3p5 | t5p5 | q8_0 | bf16 upward ceiling (default q8_0)\n"
      << "  --allow-t5p5                 Enable T5p5 (5.50 bpw) smooth tier above T3p5 (auto on when in bank)\n"
      << "  --no-measured-errors         Ignore bank rel_err metrics in planner (use analytical curve)\n"
      << "  --schedule <name>            greedy | ostrowski_sqrt3 | kolmo_sqrt3 |\n"
      << "                               elr_loop_sturmian | elr_loop_sturmian_emp |\n"
      << "                               bare_uniform | chlorophyll_funnel\n"
      << "  --ca-relax                   Run 1D deterministic CA iso-budget valley relaxation\n"
      << "  --ca-valley-floor <f>        CA valley floor bpw threshold (default 3.25)\n"
      << "  --helix-top-k <N>            Attach DNA Helix BF16 strands to top-N FTQ2 outliers (default 0)\n"
      << "  --helix-rank <r>             DNA Helix strand rank (multiple of 8, <= 64; default 32)\n"
      << "  --helix-max-mib <f>          Max total MiB budget for Helix strands (default 12.0)\n"
      << "  --target-bpw <f>             Target trunk bpw (e.g. 3.50, 3.00, 4.01, 4.50, 5.00)\n"
      << "  --loop-boost <f>             ELR recurrent-ring boost (default 1.60)\n"
      << "  --sturmian-eps <f>           Ostrowski-sqrt(3) phase amplitude (default 0.20)\n"
      << "  --gqa-mode <m>               bf16 | q8_0 | fitq2 (default q8_0)\n"
      << "  --loop-adapter-mode <m>      bf16 | q8_0 | t3p5 (default q8_0)\n"
      << "  --mouth-mode <m>             q8_0 | q6_k | bf16 for lm_head (default q8_0)\n"
      << "  --embed-mode <m>             bf16 | q8_0 | q6_k for embed_tokens (default q8_0)\n"
      << "  --gdp-qk-protect             Raise GDP q_proj/k_proj/v_proj planner weights\n"
      << "  --hessian-sensitivity <g>    Empirical tr(W H W^T) sensitivity exponent (default 0.0)\n"
      << "  --relu2-equalize <alpha>     ReLU^2 degree-2 equalization exponent (default 0.0=off)\n"
      << "  --relu2-max-a2 <f>           ReLU^2 max a_j^2 clamp (default 16.0)\n"
      << "  --trunk-floor <code>         t1p5 | t2 | t2p5 | t3 | t3p5 (default t2)\n"
      << "  --beam <64|128>              CUDA beam Viterbi width (default 64)\n"
      << "  --hessian-dir <dir>          Optional activation Hessian dir (identity fallback)\n"
      << "  --hessian-fresh <dir>        Optional fresh domain Hessian dir for phi-e shrinkage\n"
      << "  --hessian-broad <dir>        Optional broad multi-domain Hessian dir for phi-e shrinkage\n"
      << "  --phi-k <f>                  Empirical phi-e shrinkage pseudo-count (default 192.0)\n"
      << "  --phi-fresh-weight <f>       Trace-normalized fresh blend weight in [0,1] (default 0.50)\n"
      << "  --damps <csv>                Multi-damping Cholesky candidates (default 0.001,0.01,0.05)\n"
      << "  --no-row-refit               Disable post-Viterbi FP32 optimal row scale refit\n"
      << "  --verify-sample <N>          Verify N FTQ2 tensors from written GGUF (default 4)\n";
}

bool parse_cli(int argc, char** argv, CliArgs& a) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    auto need = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << flag << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--model") a.model_dir = need("--model");
    else if (arg == "--weights-f32-dir") a.weights_f32_dir = need("--weights-f32-dir");
    else if (arg == "--stock-fallback") a.stock_fallback_dir = need("--stock-fallback");
    else if (arg == "--out") a.out_gguf = need("--out");
    else if (arg == "--hessian-dir") a.hessian_dir = need("--hessian-dir");
    else if (arg == "--hessian-fresh") a.hessian_fresh = need("--hessian-fresh");
    else if (arg == "--hessian-broad") a.hessian_broad = need("--hessian-broad");
    else if (arg == "--phi-k") a.phi_k = std::stod(need("--phi-k"));
    else if (arg == "--phi-fresh-weight") a.phi_fresh_weight = std::stod(need("--phi-fresh-weight"));
    else if (arg == "--cut-bank") a.cut_bank_dir = need("--cut-bank");
    else if (arg == "--from-bank") a.from_bank_dir = need("--from-bank");
    else if (arg == "--max-err-bar") a.max_err_bar = std::stod(need("--max-err-bar"));
    else if (arg == "--trunk-ceiling") a.trunk_ceiling = need("--trunk-ceiling");
    else if (arg == "--allow-t5p5") a.allow_t5p5 = true;
    else if (arg == "--no-measured-errors") a.no_measured_errors = true;
    else if (arg == "--bank-codes") {
      a.bank_codes.clear();
      std::stringstream ss(need("--bank-codes"));
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        const auto fmt_opt = dory2_format_from_name(tok);
        if (!fmt_opt.has_value()) {
          std::cerr << "Unknown --bank-codes format: " << tok << "\n";
          return false;
        }
        a.bank_codes.push_back(*fmt_opt);
      }
      if (a.bank_codes.empty()) {
        std::cerr << "--bank-codes must specify at least one format\n";
        return false;
      }
    }
    else if (arg == "--schedule") a.schedule = need("--schedule");
    else if (arg == "--target-bpw") a.target_bpw = std::stod(need("--target-bpw"));
    else if (arg == "--loop-boost") a.loop_boost = std::stod(need("--loop-boost"));
    else if (arg == "--sturmian-eps") a.sturmian_eps = std::stod(need("--sturmian-eps"));
    else if (arg == "--gqa-mode") a.gqa_mode = need("--gqa-mode");
    else if (arg == "--loop-adapter-mode") a.loop_adapter_mode = need("--loop-adapter-mode");
    else if (arg == "--mouth-mode") a.mouth_mode = need("--mouth-mode");
    else if (arg == "--embed-mode") a.embed_mode = need("--embed-mode");
    else if (arg == "--gdp-qk-protect") a.gdp_qk_protect = true;
    else if (arg == "--hessian-sensitivity") a.hessian_sensitivity = std::stod(need("--hessian-sensitivity"));
    else if (arg == "--relu2-equalize") a.relu2_equalize = std::stod(need("--relu2-equalize"));
    else if (arg == "--relu2-max-a2") a.relu2_max_a2 = std::stod(need("--relu2-max-a2"));
    else if (arg == "--trunk-floor") a.trunk_floor = need("--trunk-floor");
    else if (arg == "--ca-relax") a.ca_relax = true;
    else if (arg == "--ca-valley-floor") a.ca_valley_floor = std::stod(need("--ca-valley-floor"));
    else if (arg == "--helix-top-k") a.helix_top_k = std::stoi(need("--helix-top-k"));
    else if (arg == "--helix-rank") a.helix_rank = static_cast<std::uint32_t>(std::stoul(need("--helix-rank")));
    else if (arg == "--helix-max-mib") a.helix_max_mib = std::stod(need("--helix-max-mib"));
    else if (arg == "--beam") a.beam_width = std::stoi(need("--beam"));
    else if (arg == "--no-row-refit") a.row_scale_refit = false;
    else if (arg == "--verify-sample") a.verify_sample = std::stoi(need("--verify-sample"));
    else if (arg == "--damps") {
      a.damps.clear();
      std::stringstream ss(need("--damps"));
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) a.damps.push_back(std::stod(tok));
      }
    } else if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      std::exit(0);
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      return false;
    }
  }
  const bool has_weights = (!a.model_dir.empty() || !a.weights_f32_dir.empty());
  if (!a.cut_bank_dir.empty()) {
    if (!has_weights) {
      std::cerr << "--cut-bank requires --model or --weights-f32-dir\n";
      return false;
    }
  } else if (!a.from_bank_dir.empty()) {
    if (a.out_gguf.empty()) {
      std::cerr << "--from-bank requires --out <path.gguf>\n";
      return false;
    }
  } else if (a.out_gguf.empty() || !has_weights) {
    print_usage(argv[0]);
    return false;
  }
  if (a.helix_top_k > 0 && (a.helix_rank == 0u || a.helix_rank > 64u || (a.helix_rank & 7u) != 0u)) {
    std::cerr << "--helix-rank must be a multiple of 8 in [8, 64] (got " << a.helix_rank << ")\n";
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  CliArgs cli;
  if (!parse_cli(argc, argv, cli)) return 2;

  const auto t_start = std::chrono::steady_clock::now();

  const Config cfg = default_dory2_config();
  Dory2PlanOptions opts;
  auto sched_opt = dory2_schedule_from_name(cli.schedule);
  if (!sched_opt.has_value()) {
    std::cerr << "Invalid --schedule: " << cli.schedule << "\n";
    return 2;
  }
  opts.schedule = *sched_opt;
  opts.target_bpw = cli.target_bpw;
  opts.loop_boost = cli.loop_boost;
  opts.sturmian_eps = cli.sturmian_eps;
  opts.gqa_mode = cli.gqa_mode;
  opts.loop_adapter_mode = cli.loop_adapter_mode;
  opts.mouth_mode = cli.mouth_mode;
  opts.embed_mode = cli.embed_mode;
  opts.gdp_qk_protect = cli.gdp_qk_protect;
  opts.max_err_bar = cli.max_err_bar;
  opts.trunk_ceiling = cli.trunk_ceiling;
  opts.allow_t5p5 = cli.allow_t5p5;
  opts.ca_relax = cli.ca_relax;
  opts.ca_valley_floor_bpw = cli.ca_valley_floor;
  if (auto fl = fitq2_code_from_name(cli.trunk_floor)) opts.trunk_floor = *fl;

  std::string err;
  Dory2WeightSource src;
  src.f32_dir = cli.weights_f32_dir;
  const std::string st_dir = !cli.model_dir.empty() ? cli.model_dir : cli.stock_fallback_dir;
  if (!st_dir.empty()) {
    if (!src.stock_st.open_dir(st_dir, err)) {
      std::cerr << "Weight source error: " << err << "\n";
      return 1;
    }
    src.has_stock = true;
  }

  HessianManifestCache manifest_cache;
  const bool has_hessian =
      (!cli.hessian_dir.empty() || !cli.hessian_fresh.empty() || !cli.hessian_broad.empty());

  std::unique_ptr<CudaFitq2Engine> engine_ptr;
  auto get_engine = [&]() -> CudaFitq2Engine& {
    if (!engine_ptr) {
      std::size_t free_before = 0u, total_vram = 0u;
      CUDA_CHECK(cudaMemGetInfo(&free_before, &total_vram));
      engine_ptr = std::make_unique<CudaFitq2Engine>();
    }
    return *engine_ptr;
  };

  Dory2Fitq2Plan plan;
  if (!build_dory2_fitq2_plan(cfg, opts, plan, err)) {
    std::cerr << "Plan error: " << err << "\n";
    return 1;
  }

  std::map<std::int32_t, const Dory2TensorPlanEntry*> mlp_down_by_layer;
  for (const auto& e : plan.entries) {
    if (e.component == Dory2Component::MlpTrunk && e.layer >= 0 &&
        e.name.ends_with(".mixer.down_proj.weight")) {
      mlp_down_by_layer[e.layer] = &e;
    }
  }
  std::map<std::int32_t, Relu2LayerCache> relu2_cache;
  auto ensure_relu2_layer = [&](std::int32_t layer, std::string& rerr) -> const Relu2LayerCache* {
    auto it = relu2_cache.find(layer);
    if (it != relu2_cache.end()) return &it->second;
    const auto dit = mlp_down_by_layer.find(layer);
    if (dit == mlp_down_by_layer.end() || dit->second->shape.size() != 2u) {
      rerr = "missing MLP down_proj plan entry for layer " + std::to_string(layer);
      return nullptr;
    }
    const Dory2TensorPlanEntry& dn = *dit->second;
    const auto rows_d = static_cast<std::size_t>(dn.shape[0]);
    const auto cols_h = static_cast<std::size_t>(dn.shape[1]);
    std::vector<float> w_dn;
    if (!src.load_tensor(dn.name, static_cast<std::size_t>(dn.param_count), w_dn, rerr)) {
      return nullptr;
    }
    std::vector<double> h_dn;
    const HessianKind hk = load_active_hessian(cli, manifest_cache, dn, cols_h, h_dn);
    std::vector<double> h_diag;
    if (hk == HessianKind::Blk128 && (cols_h % 128u) == 0u) {
      h_diag.resize(cols_h);
      const std::size_t n_blk = cols_h / 128u;
      for (std::size_t b = 0u; b < n_blk; ++b) {
        for (std::size_t i = 0u; i < 128u; ++i) {
          h_diag[b * 128u + i] = h_dn[(b * 128u + i) * 128u + i];
        }
      }
    } else if (hk == HessianKind::Dense) {
      h_diag.resize(cols_h);
      for (std::size_t j = 0u; j < cols_h; ++j) h_diag[j] = h_dn[j * cols_h + j];
    }
    kps::keel::dory2_fitq2_gems::Relu2EqualizeOptions eq_opts;
    eq_opts.alpha = cli.relu2_equalize;
    eq_opts.max_a2 = cli.relu2_max_a2;
    Relu2LayerCache rc;
    kps::keel::dory2_fitq2_gems::compute_relu2_equalization_scales(
        w_dn.data(), rows_d, cols_h, h_diag.empty() ? nullptr : h_diag.data(), eq_opts, rc.a,
        rc.a2, &rc.stats);
    auto [ins_it, _] = relu2_cache.emplace(layer, std::move(rc));
    return &ins_it->second;
  };

  auto encode_tensor_format = [&](const Dory2TensorPlanEntry& e, Dory2MatFormat fmt,
                                  const std::vector<float>& w_f32, const HessianKind hkind,
                                  const std::vector<double>& h_mat,
                                  std::vector<std::uint8_t>& payload, Dory2BankMetric& metric,
                                  std::string& eerr) -> bool {
    metric = Dory2BankMetric{};
    metric.name = e.name;
    metric.format = fmt;
    if (is_fitq2_format(fmt)) {
      const auto rows = static_cast<std::uint32_t>(e.shape[0]);
      const auto cols = static_cast<std::uint32_t>(e.shape[1]);
      Fitq2QuantResult res;
      bool ok = false;
      auto& eng = get_engine();
      if (hkind == HessianKind::Blk128) {
        ok = eng.quantize_fitq2_blk128_gpu(w_f32.data(), rows, cols, format_to_fitq2_code(fmt),
                                           e.suh_seed, h_mat.data(), cli.beam_width,
                                           cli.row_scale_refit, cli.damps, res, eerr);
      } else {
        ok = eng.quantize_fitq2_gpu(w_f32.data(), rows, cols, format_to_fitq2_code(fmt),
                                    e.suh_seed,
                                    (hkind == HessianKind::Dense) ? h_mat.data() : nullptr,
                                    cli.beam_width, cli.row_scale_refit, cli.damps, res, eerr);
      }
      if (!ok) return false;
      payload = std::move(res.blob);
      metric.rel_err = res.rel_err;
      metric.h_err_abs = res.h_err_abs;
      metric.snr_before_db = res.snr_before_refit_db;
      metric.snr_after_db = res.snr_after_refit_db;
      metric.selected_damp = res.selected_damp;
      metric.payload_bytes = payload.size();
      return true;
    }
    if (fmt == Dory2MatFormat::Q8_0 || fmt == Dory2MatFormat::Q6_K) {
      double snr_db = 0.0, rel_err = 0.0, err_abs = 0.0;
      if (!get_engine().quantize_block_gpu(w_f32.data(), w_f32.size(),
                                           fmt == Dory2MatFormat::Q6_K, payload, snr_db, eerr,
                                           &rel_err, &err_abs)) {
        return false;
      }
      metric.rel_err = rel_err;
      metric.h_err_abs = err_abs;
      metric.snr_before_db = snr_db;
      metric.snr_after_db = snr_db;
      metric.payload_bytes = payload.size();
      return true;
    }
    if (fmt == Dory2MatFormat::BF16) {
      payload = encode_bf16_bytes(w_f32.data(), w_f32.size());
    } else {
      payload = encode_f32_bytes(w_f32.data(), w_f32.size());
    }
    metric.rel_err = 0.0;
    metric.h_err_abs = 0.0;
    metric.snr_before_db = 99.0;
    metric.snr_after_db = 99.0;
    metric.payload_bytes = payload.size();
    return true;
  };

  // ==========================================================================
  // Mode A: --cut-bank <dir> (Cut-Once Reusable Multi-Rate GPU Bank)
  // ==========================================================================
  if (!cli.cut_bank_dir.empty()) {
    fs::create_directories(cli.cut_bank_dir);
    std::cout << "=== Dory 2.0 FITQ2 Multi-Rate Bank Cutter ===\n"
              << "Bank dir: " << cli.cut_bank_dir << " | Bank trunk codes:";
    for (Dory2MatFormat f : cli.bank_codes) std::cout << " " << dory2_format_short_name(f);
    std::cout << " | beam=" << cli.beam_width << " refit=" << (cli.row_scale_refit ? "on" : "off")
              << " relu2_eq=" << cli.relu2_equalize;
    if (!cli.hessian_fresh.empty() || !cli.hessian_broad.empty()) {
      std::cout << " | phi-e(k=" << cli.phi_k << ", w_fresh=" << cli.phi_fresh_weight << ")";
    } else if (!cli.hessian_dir.empty()) {
      std::cout << " | hessian=" << cli.hessian_dir;
    }
    std::cout << "\n" << std::flush;

    std::map<std::pair<std::string, Dory2MatFormat>, Dory2BankMetric> cut_metrics;
    std::size_t cut_count = 0u;
    std::size_t skip_count = 0u;
    std::size_t hess_hits_bank = 0u;
    std::uint64_t total_bank_bytes = 0u;

    for (std::size_t ei = 0u; ei < plan.entries.size(); ++ei) {
      const auto& e = plan.entries[ei];
      const auto fmts = bank_formats_for_entry(e, cli.bank_codes);

      std::vector<Dory2MatFormat> missing_fmts;
      for (Dory2MatFormat fmt : fmts) {
        const fs::path bin_p = bank_bin_path(cli.cut_bank_dir, e.name, fmt);
        const fs::path json_p = bank_json_path(cli.cut_bank_dir, e.name, fmt);
        const std::uint64_t exp_bytes = dory2_format_payload_bytes(fmt, e.shape);
        bool cached_ok = false;
        if (fs::is_regular_file(bin_p) && fs::is_regular_file(json_p) &&
            fs::file_size(bin_p) == exp_bytes) {
          std::ifstream jin(json_p);
          std::stringstream jss;
          jss << jin.rdbuf();
          Dory2BankMetric m;
          if (parse_bank_metric_json(jss.str(), m) && m.name == e.name && m.format == fmt &&
              m.payload_bytes == exp_bytes) {
            cut_metrics[{e.name, fmt}] = std::move(m);
            ++skip_count;
            total_bank_bytes += exp_bytes;
            cached_ok = true;
          }
        }
        if (!cached_ok) missing_fmts.push_back(fmt);
      }

      if (!missing_fmts.empty()) {
        std::vector<float> w_f32;
        if (!src.load_tensor(e.name, static_cast<std::size_t>(e.param_count), w_f32, err)) {
          std::cerr << "Bank load error for " << e.name << ": " << err << "\n";
          return 1;
        }
        const Relu2LayerCache* active_relu2 = nullptr;
        if (cli.relu2_equalize > 0.0 && e.component == Dory2Component::MlpTrunk && e.layer >= 0 &&
            e.shape.size() == 2u &&
            (e.name.ends_with(".mixer.up_proj.weight") ||
             e.name.ends_with(".mixer.down_proj.weight"))) {
          active_relu2 = ensure_relu2_layer(e.layer, err);
          if (active_relu2 == nullptr) {
            std::cerr << "ReLU^2 equalization error for " << e.name << ": " << err << "\n";
            return 1;
          }
          apply_relu2_weight_transform(e.name, static_cast<std::size_t>(e.shape[0]),
                                       static_cast<std::size_t>(e.shape[1]), *active_relu2, w_f32);
        }

        const bool need_fitq2 =
            std::any_of(missing_fmts.begin(), missing_fmts.end(), is_fitq2_format);
        std::vector<double> h_mat;
        HessianKind hkind = HessianKind::None;
        if (need_fitq2 && has_hessian && e.shape.size() == 2u) {
          const auto cols = static_cast<std::size_t>(e.shape[1]);
          hkind = load_active_hessian(cli, manifest_cache, e, cols, h_mat);
          if (hkind != HessianKind::None) {
            ++hess_hits_bank;
            if (active_relu2 != nullptr && e.name.ends_with(".mixer.down_proj.weight")) {
              apply_relu2_hessian_congruence(hkind, cols, *active_relu2, h_mat);
            }
          }
        }

        for (Dory2MatFormat fmt : missing_fmts) {
          std::vector<std::uint8_t> payload;
          Dory2BankMetric m;
          if (!encode_tensor_format(e, fmt, w_f32, hkind, h_mat, payload, m, err)) {
            std::cerr << "Bank encode error for " << e.name << " (" << dory2_format_short_name(fmt)
                      << "): " << err << "\n";
            return 1;
          }
          const fs::path bin_p = bank_bin_path(cli.cut_bank_dir, e.name, fmt);
          const fs::path json_p = bank_json_path(cli.cut_bank_dir, e.name, fmt);
          if (!write_file_atomic(bin_p, payload.data(), payload.size(), err)) {
            std::cerr << "Bank write error: " << err << "\n";
            return 1;
          }
          const std::string jline = format_bank_metric_json(m) + "\n";
          if (!write_file_atomic(json_p, jline.data(), jline.size(), err)) {
            std::cerr << "Bank metric write error: " << err << "\n";
            return 1;
          }
          total_bank_bytes += payload.size();
          cut_metrics[{e.name, fmt}] = std::move(m);
          ++cut_count;
        }
      }

      if ((ei + 1u) % 100u == 0u || ei + 1u == plan.entries.size()) {
        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::cout << "  bank progress: " << (ei + 1u) << "/" << plan.entries.size()
                  << " tensors (cut=" << cut_count << ", resumed=" << skip_count << ", "
                  << std::fixed << std::setprecision(1) << elapsed << " s)\n"
                  << std::flush;
      }
    }

    // Write consolidated bank_metrics.jsonl atomically.
    std::ostringstream jsonl_buf;
    for (const auto& [key, m] : cut_metrics) {
      (void)key;
      jsonl_buf << format_bank_metric_json(m) << "\n";
    }
    const std::string jsonl_str = jsonl_buf.str();
    const fs::path jsonl_path = fs::path(cli.cut_bank_dir) / "bank_metrics.jsonl";
    if (!write_file_atomic(jsonl_path, jsonl_str.data(), jsonl_str.size(), err)) {
      std::cerr << "Failed writing bank_metrics.jsonl: " << err << "\n";
      return 1;
    }

    // Crisp summary: Top-15 highest rel_err trunk matrices at t3p5 (or highest available FITQ2).
    Dory2MatFormat report_fmt = Dory2MatFormat::Fitq2T3p5;
    std::vector<const Dory2BankMetric*> t3p5_list;
    for (const Dory2MatFormat cand :
         {Dory2MatFormat::Fitq2T3p5, Dory2MatFormat::Fitq2T5p5, Dory2MatFormat::Fitq2T3,
          Dory2MatFormat::Fitq2T2p5, Dory2MatFormat::Fitq2T2, Dory2MatFormat::Fitq2T1p5}) {
      for (const auto& e : plan.entries) {
        if (!e.in_trunk_budget) continue;
        auto it = cut_metrics.find({e.name, cand});
        if (it != cut_metrics.end()) t3p5_list.push_back(&it->second);
      }
      if (!t3p5_list.empty()) {
        report_fmt = cand;
        break;
      }
    }
    std::sort(t3p5_list.begin(), t3p5_list.end(),
              [](const Dory2BankMetric* a, const Dory2BankMetric* b) {
                if (a->rel_err != b->rel_err) return a->rel_err > b->rel_err;
                return a->name < b->name;
              });

    const double wall_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    const double peak_vram_gib =
        engine_ptr ? (static_cast<double>(engine_ptr->peak_allocated_bytes()) /
                      (1024.0 * 1024.0 * 1024.0))
                   : 0.0;
    std::cout << "\n=== Bank Summary (" << cli.cut_bank_dir << ") ===\n"
              << "Cut: " << cut_count << " | Resumed: " << skip_count
              << " | Total entries: " << cut_metrics.size()
              << " | Hessian hits: " << hess_hits_bank
              << " | Bank size: " << std::fixed << std::setprecision(3)
              << (static_cast<double>(total_bank_bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB"
              << " | Wall: " << std::setprecision(2) << wall_s << " s"
              << " | Peak GPU alloc: " << std::setprecision(3) << peak_vram_gib << " GiB\n";
    if (!t3p5_list.empty()) {
      std::size_t n_over_001 = 0u;
      for (const auto* m : t3p5_list) {
        if (m->rel_err > 0.001) ++n_over_001;
      }
      std::cout << "\nTop-15 Highest rel_err Trunk Matrices @ " << dory2_format_short_name(report_fmt)
                << " (" << n_over_001 << "/" << t3p5_list.size() << " > 0.001):\n";
      const std::size_t top_n = std::min<std::size_t>(15u, t3p5_list.size());
      for (std::size_t k = 0u; k < top_n; ++k) {
        const auto* m = t3p5_list[k];
        std::cout << "  " << std::right << std::setw(2) << (k + 1u) << ". " << std::left
                  << std::setw(42) << m->name << " rel_err=" << std::scientific
                  << std::setprecision(4) << m->rel_err << " snr=" << std::fixed
                  << std::setprecision(2) << m->snr_after_db << " dB"
                  << " damp=" << std::setprecision(4) << m->selected_damp
                  << ((m->rel_err > 0.001) ? " [PIN>0.001]" : "") << "\n";
      }
    }
    if (cli.out_gguf.empty()) return 0;
    if (cli.from_bank_dir.empty()) cli.from_bank_dir = cli.cut_bank_dir;
  }

  // ==========================================================================
  // Mode B / C: --from-bank <dir> Fast Assembly OR Direct Pack -> --out GGUF
  // ==========================================================================
  if (!cli.from_bank_dir.empty()) {
    if (!load_bank_metrics_dir(cli.from_bank_dir, opts.bank_metrics, err)) {
      std::cerr << "Bank metrics load error: " << err << "\n";
      return 1;
    }
    opts.use_measured_errors =
        (!cli.no_measured_errors && opts.schedule != Dory2Schedule::BareUniform &&
         !opts.bank_metrics.empty());
    if (!opts.allow_t5p5) {
      for (const auto& [k, _] : opts.bank_metrics) {
        if (k.second == Dory2MatFormat::Fitq2T5p5) {
          opts.allow_t5p5 = true;
          break;
        }
      }
    }
    if (!build_dory2_fitq2_plan(cfg, opts, plan, err)) {
      std::cerr << "Bank plan error: " << err << "\n";
      return 1;
    }
  }

  if (cli.hessian_sensitivity > 0.0 && has_hessian && (src.has_stock || !src.f32_dir.empty())) {
    const auto t_sens0 = std::chrono::steady_clock::now();
    std::vector<std::pair<std::string, double>> energies;
    std::vector<double> e_vals;
    for (const auto& e : plan.entries) {
      if (!e.in_trunk_budget || e.shape.size() != 2u) continue;
      const auto rows = static_cast<std::size_t>(e.shape[0]);
      const auto cols = static_cast<std::size_t>(e.shape[1]);
      std::vector<double> h_mat;
      const HessianKind hk = load_active_hessian(cli, manifest_cache, e, cols, h_mat);
      if (hk != HessianKind::Blk128) continue;
      std::vector<float> w_f32;
      if (!src.load_tensor(e.name, static_cast<std::size_t>(e.param_count), w_f32, err)) {
        std::cerr << "Sensitivity weight load error for " << e.name << ": " << err << "\n";
        return 1;
      }
      const double e_param = kps::keel::dory2_fitq2_gems::compute_per_param_hessian_energy_blk128(
          w_f32.data(), rows, cols, h_mat.data());
      if (std::isfinite(e_param) && e_param > 0.0) {
        energies.emplace_back(e.name, e_param);
        e_vals.push_back(e_param);
      }
    }
    if (!e_vals.empty()) {
      std::sort(e_vals.begin(), e_vals.end());
      const std::size_t mid = e_vals.size() / 2u;
      const double med_e =
          ((e_vals.size() & 1u) != 0u) ? e_vals[mid] : (0.5 * (e_vals[mid - 1u] + e_vals[mid]));
      double min_mul = 4.0, max_mul = 0.25;
      if (med_e > 0.0) {
        for (const auto& [name, e_val] : energies) {
          const double mul =
              std::clamp(std::pow(e_val / med_e, cli.hessian_sensitivity), 0.25, 4.0);
          opts.sensitivity_overrides[name] = mul;
          min_mul = std::min(min_mul, mul);
          max_mul = std::max(max_mul, mul);
        }
      }
      if (!build_dory2_fitq2_plan(cfg, opts, plan, err)) {
        std::cerr << "Empirical sensitivity re-plan error: " << err << "\n";
        return 1;
      }
      const double sens_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sens0).count();
      std::cout << "Empirical Hessian sensitivity: scored=" << energies.size()
                << " gamma=" << std::fixed << std::setprecision(3) << cli.hessian_sensitivity
                << " med_E=" << std::scientific << med_e << std::fixed
                << " mul_range=[" << min_mul << ", " << max_mul << "] ("
                << std::setprecision(2) << sens_s << " s)\n";
    }
  }

  std::cout << "=== Dory 2.0 Sturmian FITQ2 CUDA Packer ===\n"
            << "Schedule: " << dory2_schedule_name(opts.schedule)
            << " | Target trunk bpw: " << std::fixed << std::setprecision(3) << opts.target_bpw
            << " (actual: " << plan.actual_trunk_bpw << " bpw)"
            << " | Loop boost: " << opts.loop_boost << " | eps: " << opts.sturmian_eps
            << " | gdp_qk_protect=" << (plan.options.gdp_qk_protect ? "on" : "off") << "\n"
            << "Modes: gqa=" << opts.gqa_mode << " loop_adapter=" << opts.loop_adapter_mode
            << " mouth=" << opts.mouth_mode << " embed=" << plan.options.embed_mode
            << " ceiling=" << opts.trunk_ceiling
            << " measured_err=" << (plan.options.use_measured_errors ? "on" : "off")
            << " max_err_bar=" << opts.max_err_bar
            << " auto_pinned=" << plan.auto_pinned_count
            << " beam=" << cli.beam_width << " refit=" << (cli.row_scale_refit ? "on" : "off")
            << " relu2_eq=" << cli.relu2_equalize << "\n";
  if (!cli.from_bank_dir.empty()) {
    std::cout << "Bank source: " << cli.from_bank_dir << " (" << opts.bank_metrics.size()
              << " cached metrics loaded)\n";
  }
  if (opts.ca_relax) {
    std::cout << "1D CA relaxation: valleys " << plan.ca_report.valleys_before << " -> "
              << plan.ca_report.valleys_after << " | swaps=" << plan.ca_report.swaps_applied
              << " | trunk_bpw " << std::fixed << std::setprecision(4)
              << plan.ca_report.trunk_bpw_before << " -> " << plan.ca_report.trunk_bpw_after
              << " | compound_err " << std::setprecision(5) << plan.ca_report.compound_err_before
              << " -> " << plan.ca_report.compound_err_after << "\n";
  }

  // Optional Zero-Kernel-Rebuild DNA Helix Rank-r BF16 Residual Strands (--from-bank mode)
  struct AttachedHelixStrand {
    std::string base_name;
    std::uint32_t rows = 0u;
    std::uint32_t cols = 0u;
    std::uint32_t rank = 0u;
    std::vector<std::uint8_t> v_bytes;  // [rank, cols] BF16 -> ne = {cols, rank}
    std::vector<std::uint8_t> u_bytes;  // [rows, rank] BF16 -> ne = {rank, rows}
    double snr_before_db = 0.0;
    double snr_after_db = 0.0;
  };
  std::vector<AttachedHelixStrand> helix_strands;
  std::uint64_t helix_total_bytes = 0u;
  if (!cli.from_bank_dir.empty() && cli.helix_top_k > 0) {
    if (!src.has_stock && src.f32_dir.empty()) {
      std::cerr << "--helix-top-k requires --model or --weights-f32-dir to load w_orig\n";
      return 1;
    }
    std::map<std::string, const Dory2TensorPlanEntry*> entry_by_name;
    std::vector<kps::keel::dory2_natural_forms::HelixOutlierCandidate> pool;
    for (const auto& e : plan.entries) {
      entry_by_name[e.name] = &e;
      if (!e.in_trunk_budget || !is_fitq2_format(e.format) || e.shape.size() != 2u) continue;
      const auto rows = static_cast<std::uint32_t>(e.shape[0]);
      const auto cols = static_cast<std::uint32_t>(e.shape[1]);
      if ((cols % 128u) != 0u) continue;
      const auto it_m = opts.bank_metrics.find({e.name, e.format});
      if (it_m == opts.bank_metrics.end() || !std::isfinite(it_m->second.rel_err)) continue;
      pool.push_back({e.name, rows, cols, it_m->second.rel_err, e.sensitivity, cli.helix_rank,
                      0u, 0u, 0.0});
    }
    const std::size_t max_helix_bytes =
        static_cast<std::size_t>(std::max(0.0, cli.helix_max_mib) * 1024.0 * 1024.0);
    const auto picked = kps::keel::dory2_natural_forms::select_top_helix_outliers(
        pool, static_cast<std::size_t>(cli.helix_top_k), max_helix_bytes);

    double snr_before_sum = 0.0;
    double snr_after_sum = 0.0;
    for (const auto& cand : picked) {
      const Dory2TensorPlanEntry& e = *entry_by_name.at(cand.name);
      std::vector<float> w_orig;
      if (!src.load_tensor(e.name, static_cast<std::size_t>(e.param_count), w_orig, err)) {
        std::cerr << "Helix w_orig load error for " << e.name << ": " << err << "\n";
        return 1;
      }
      const Relu2LayerCache* active_relu2 = nullptr;
      if (cli.relu2_equalize > 0.0 && e.component == Dory2Component::MlpTrunk && e.layer >= 0 &&
          (e.name.ends_with(".mixer.up_proj.weight") ||
           e.name.ends_with(".mixer.down_proj.weight"))) {
        active_relu2 = ensure_relu2_layer(e.layer, err);
        if (active_relu2 == nullptr) {
          std::cerr << "Helix ReLU^2 equalization error for " << e.name << ": " << err << "\n";
          return 1;
        }
        apply_relu2_weight_transform(e.name, cand.rows, cand.cols, *active_relu2, w_orig);
      }

      const fs::path bin_p = bank_bin_path(cli.from_bank_dir, e.name, e.format);
      if (!fs::is_regular_file(bin_p) || fs::file_size(bin_p) != e.payload_bytes) {
        std::cerr << "Helix requires cached bank FTQ2 blob for " << e.name << " ("
                  << dory2_format_short_name(e.format) << ")\n";
        return 1;
      }
      std::vector<std::uint8_t> blob(e.payload_bytes);
      std::ifstream bin_in(bin_p, std::ios::binary);
      if (!bin_in.read(reinterpret_cast<char*>(blob.data()),
                       static_cast<std::streamsize>(blob.size()))) {
        std::cerr << "Helix failed reading bank blob: " << bin_p << "\n";
        return 1;
      }
      std::uint32_t dr = 0u, dc = 0u;
      std::vector<float> w_hat;
      if (!dequantize_matrix_fitq2(blob.data(), blob.size(), dr, dc, w_hat, err) ||
          dr != cand.rows || dc != cand.cols) {
        std::cerr << "Helix FTQ2 dequantize failed for " << e.name << ": " << err << "\n";
        return 1;
      }

      std::vector<double> h_mat;
      HessianKind hkind = HessianKind::None;
      if (has_hessian) {
        hkind = load_active_hessian(cli, manifest_cache, e, cand.cols, h_mat);
        if (hkind != HessianKind::None && active_relu2 != nullptr &&
            e.name.ends_with(".mixer.down_proj.weight")) {
          apply_relu2_hessian_congruence(hkind, cand.cols, *active_relu2, h_mat);
        }
        if (hkind == HessianKind::Dense) {
          h_mat = dense_hessian_to_blk128(cand.cols, h_mat);
          hkind = HessianKind::Blk128;
        }
      }
      const double* h_blk128_ptr = (hkind == HessianKind::Blk128) ? h_mat.data() : nullptr;

      kps::keel::dory2_natural_forms::HelixStrandOptions hopts;
      hopts.rank = cli.helix_rank;
      kps::keel::dory2_natural_forms::HelixStrandResult hres;
      if (!kps::keel::dory2_natural_forms::compute_helix_antiparallel_strand_blk128(
              w_orig.data(), w_hat.data(), cand.rows, cand.cols, h_blk128_ptr, hopts, hres, err)) {
        std::cerr << "Helix strand fit failed for " << e.name << ": " << err << "\n";
        return 1;
      }

      AttachedHelixStrand st;
      st.base_name = e.name;
      st.rows = cand.rows;
      st.cols = cand.cols;
      st.rank = hres.rank;
      st.v_bytes = encode_bf16_bytes(hres.v_bf16.data(), hres.v_bf16.size());
      st.u_bytes = encode_bf16_bytes(hres.u_bf16.data(), hres.u_bf16.size());
      st.snr_before_db = hres.snr_before_db;
      st.snr_after_db = hres.snr_after_db;
      helix_total_bytes += st.v_bytes.size() + st.u_bytes.size();
      snr_before_sum += hres.snr_before_db;
      snr_after_sum += hres.snr_after_db;
      helix_strands.push_back(std::move(st));
    }

    const double mean_before =
        helix_strands.empty() ? 0.0 : (snr_before_sum / static_cast<double>(helix_strands.size()));
    const double mean_after =
        helix_strands.empty() ? 0.0 : (snr_after_sum / static_cast<double>(helix_strands.size()));
    std::cout << "DNA Helix strands: attached=" << helix_strands.size()
              << " (rank=" << cli.helix_rank << ", total=" << std::fixed << std::setprecision(2)
              << (static_cast<double>(helix_total_bytes) / (1024.0 * 1024.0)) << " MiB)"
              << " | mean H-SNR: " << mean_before << " -> " << mean_after << " dB (+"
              << (mean_after - mean_before) << " dB)\n";
  }

  std::cout << "Planned tensors: " << (plan.entries.size() + helix_strands.size() * 2u)
            << " | Projected payload: "
            << (static_cast<double>(plan.total_payload_bytes + helix_total_bytes) /
                (1024.0 * 1024.0 * 1024.0))
            << " GiB (" << plan.total_bpw << " bpw base)\n";

  // Build GGUF v3 metadata KVs & exact pre-computed tensor specs.
  std::vector<GgufKv> kvs = {
      GgufKv::make_str("general.architecture", "dory2"),
      GgufKv::make_str("general.name", "Dory2-4B-FITQ2"),
      GgufKv::make_str("general.quantization_version", "fitq2-v1"),
      GgufKv::make_str("kps.mixa.format", "fitq2_dory2_v1"),
      GgufKv::make_str("kps.fitq2.schedule", dory2_schedule_name(opts.schedule)),
      GgufKv::make_str("kps.fitq2.embed_mode", plan.options.embed_mode),
      GgufKv::make_str("kps.fitq2.mouth_mode", plan.options.mouth_mode),
      GgufKv::make_str("kps.fitq2.trunk_ceiling", plan.options.trunk_ceiling),
      GgufKv::make_bool("kps.fitq2.use_measured_errors", plan.options.use_measured_errors),
      GgufKv::make_f32("kps.fitq2.max_err_bar", static_cast<float>(plan.options.max_err_bar)),
      GgufKv::make_u32("kps.fitq2.auto_pinned_count", static_cast<std::uint32_t>(plan.auto_pinned_count)),
      GgufKv::make_bool("kps.fitq2.gdp_qk_protect", plan.options.gdp_qk_protect),
      GgufKv::make_f32("kps.fitq2.hessian_sensitivity_gamma", static_cast<float>(cli.hessian_sensitivity)),
      GgufKv::make_f32("kps.fitq2.relu2_equalize_alpha", static_cast<float>(cli.relu2_equalize)),
      GgufKv::make_f32("kps.fitq2.target_bpw", static_cast<float>(opts.target_bpw)),
      GgufKv::make_f32("kps.fitq2.actual_trunk_bpw", static_cast<float>(plan.actual_trunk_bpw)),
      GgufKv::make_f32("kps.fitq2.loop_boost", static_cast<float>(opts.loop_boost)),
      GgufKv::make_f32("kps.fitq2.sturmian_eps", static_cast<float>(opts.sturmian_eps)),
      GgufKv::make_bool("kps.fitq2.ca_relax", opts.ca_relax),
      GgufKv::make_u32("kps.fitq2.helix_top_k", static_cast<std::uint32_t>(cli.helix_top_k)),
      GgufKv::make_u32("kps.fitq2.helix_rank", cli.helix_rank),
      GgufKv::make_u32("dory2.vocab_size", static_cast<std::uint32_t>(cfg.vocab_size)),
      GgufKv::make_u32("dory2.hidden_size", static_cast<std::uint32_t>(cfg.hidden_size)),
      GgufKv::make_u32("dory2.intermediate_size", static_cast<std::uint32_t>(cfg.intermediate_size)),
      GgufKv::make_u32("dory2.num_hidden_layers", static_cast<std::uint32_t>(cfg.num_hidden_layers)),
      GgufKv::make_u32("dory2.n_input_layers", static_cast<std::uint32_t>(cfg.n_input_layers)),
      GgufKv::make_u32("dory2.n_recurrent_layers", static_cast<std::uint32_t>(cfg.n_recurrent_layers)),
      GgufKv::make_u32("dory2.n_output_layers", static_cast<std::uint32_t>(cfg.n_output_layers)),
      GgufKv::make_u32("dory2.n_recurrent_loops", static_cast<std::uint32_t>(cfg.n_recurrent_loops)),
      GgufKv::make_u32("dory2.num_attention_heads", static_cast<std::uint32_t>(cfg.num_attention_heads)),
      GgufKv::make_u32("dory2.num_key_value_heads", static_cast<std::uint32_t>(cfg.num_key_value_heads)),
      GgufKv::make_u32("dory2.head_dim", static_cast<std::uint32_t>(cfg.head_dim)),
      GgufKv::make_u32("dory2.linear_num_value_heads", static_cast<std::uint32_t>(cfg.linear_num_value_heads)),
      GgufKv::make_u32("dory2.linear_value_head_dim", static_cast<std::uint32_t>(cfg.linear_value_head_dim)),
      GgufKv::make_u32("dory2.linear_num_key_heads", static_cast<std::uint32_t>(cfg.linear_num_key_heads)),
      GgufKv::make_u32("dory2.linear_key_head_dim", static_cast<std::uint32_t>(cfg.linear_key_head_dim)),
      GgufKv::make_u32("dory2.linear_conv_kernel_dim", static_cast<std::uint32_t>(cfg.linear_conv_kernel_dim)),
      GgufKv::make_u32("dory2.linear_num_householder", static_cast<std::uint32_t>(cfg.linear_num_householder)),
      GgufKv::make_u32("dory2.loop_conditioning_hidden_size", static_cast<std::uint32_t>(cfg.loop_conditioning_hidden_size)),
      GgufKv::make_u32("dory2.loop_adapter_rank", static_cast<std::uint32_t>(cfg.loop_adapter_rank)),
      GgufKv::make_f32("dory2.rms_norm_eps", static_cast<float>(cfg.rms_norm_eps)),
      GgufKv::make_bool("dory2.loop_input_mixing", cfg.loop_input_mixing),
      GgufKv::make_str_array("dory2.layer_types", cfg.layer_types),
  };

  std::vector<GgufTensorSpec> specs;
  specs.reserve(plan.entries.size() + helix_strands.size() * 2u);
  for (const auto& e : plan.entries) {
    GgufTensorSpec sp;
    sp.name = e.name;
    sp.dtype = dory2_format_gguf_dtype(e.format);
    sp.byte_size = e.payload_bytes;
    if (is_fitq2_format(e.format)) {
      sp.ne = {e.payload_bytes};
    } else {
      for (auto it = e.shape.rbegin(); it != e.shape.rend(); ++it) {
        sp.ne.push_back(static_cast<std::uint64_t>(*it));
      }
    }
    specs.push_back(std::move(sp));
  }
  for (const auto& st : helix_strands) {
    GgufTensorSpec sp_v;
    sp_v.name = st.base_name + ".helix_v";
    sp_v.dtype = kGgufTypeBF16;
    sp_v.ne = {static_cast<std::uint64_t>(st.cols), static_cast<std::uint64_t>(st.rank)};
    sp_v.byte_size = st.v_bytes.size();
    specs.push_back(std::move(sp_v));

    GgufTensorSpec sp_u;
    sp_u.name = st.base_name + ".helix_u";
    sp_u.dtype = kGgufTypeBF16;
    sp_u.ne = {static_cast<std::uint64_t>(st.rank), static_cast<std::uint64_t>(st.rows)};
    sp_u.byte_size = st.u_bytes.size();
    specs.push_back(std::move(sp_u));
  }

  const std::string tmp_path = cli.out_gguf + ".tmp";
  GgufStreamingWriter writer;
  if (!writer.begin(tmp_path, kvs, specs, err)) {
    std::cerr << "GGUF begin error: " << err << "\n";
    return 1;
  }

  struct CompStats {
    std::size_t count = 0u;
    std::uint64_t params = 0u;
    std::uint64_t bytes = 0u;
    double snr_sum = 0.0;
    std::size_t snr_n = 0u;
  };
  std::map<Dory2Component, CompStats> comp_stats;
  std::map<std::string, std::size_t> fmt_counts;
  std::vector<std::string> ftq2_sample_names;

  std::size_t hessian_hits = 0u;
  std::size_t bank_hits = 0u;
  std::size_t bank_misses = 0u;
  std::size_t done_count = 0u;

  for (const auto& e : plan.entries) {
    std::vector<std::uint8_t> payload;
    double snr_db = -1.0;
    bool loaded_from_bank = false;

    if (!cli.from_bank_dir.empty()) {
      const fs::path bin_p = bank_bin_path(cli.from_bank_dir, e.name, e.format);
      if (fs::is_regular_file(bin_p) && fs::file_size(bin_p) == e.payload_bytes) {
        std::ifstream in(bin_p, std::ios::binary);
        payload.resize(e.payload_bytes);
        if (e.payload_bytes > 0u) {
          in.read(reinterpret_cast<char*>(payload.data()),
                  static_cast<std::streamsize>(e.payload_bytes));
        }
        if (in) {
          loaded_from_bank = true;
          ++bank_hits;
          auto it_m = opts.bank_metrics.find({e.name, e.format});
          if (it_m != opts.bank_metrics.end() && it_m->second.snr_after_db > 0.0 &&
              e.format != Dory2MatFormat::BF16 && e.format != Dory2MatFormat::F32) {
            snr_db = it_m->second.snr_after_db;
          }
          if (is_fitq2_format(e.format) &&
              static_cast<int>(ftq2_sample_names.size()) < cli.verify_sample) {
            ftq2_sample_names.push_back(e.name);
          }
        }
      }
    }

    if (!loaded_from_bank) {
      if (!cli.from_bank_dir.empty()) ++bank_misses;
      std::vector<float> w_f32;
      if (!src.load_tensor(e.name, static_cast<std::size_t>(e.param_count), w_f32, err)) {
        std::cerr << "Load error for " << e.name
                  << (!cli.from_bank_dir.empty()
                          ? " (missing from bank for format " +
                                std::string(dory2_format_short_name(e.format)) +
                                " and no --model/--weights-f32-dir fallback): "
                          : ": ")
                  << err << "\n";
        return 1;
      }

      const Relu2LayerCache* active_relu2 = nullptr;
      if (cli.relu2_equalize > 0.0 && e.component == Dory2Component::MlpTrunk && e.layer >= 0 &&
          e.shape.size() == 2u &&
          (e.name.ends_with(".mixer.up_proj.weight") ||
           e.name.ends_with(".mixer.down_proj.weight"))) {
        active_relu2 = ensure_relu2_layer(e.layer, err);
        if (active_relu2 == nullptr) {
          std::cerr << "ReLU^2 equalization error for " << e.name << ": " << err << "\n";
          return 1;
        }
        apply_relu2_weight_transform(e.name, static_cast<std::size_t>(e.shape[0]),
                                     static_cast<std::size_t>(e.shape[1]), *active_relu2, w_f32);
      }

      std::vector<double> h_mat;
      HessianKind hkind = HessianKind::None;
      if (is_fitq2_format(e.format) && has_hessian && e.shape.size() == 2u) {
        const auto cols = static_cast<std::size_t>(e.shape[1]);
        hkind = load_active_hessian(cli, manifest_cache, e, cols, h_mat);
        if (hkind != HessianKind::None) {
          ++hessian_hits;
          if (active_relu2 != nullptr && e.name.ends_with(".mixer.down_proj.weight")) {
            // Mandatory in-memory congruence: H_eq = D_{a^2} H D_{a^2} for W_down_eq = W_down D_{a^2}^{-1}.
            apply_relu2_hessian_congruence(hkind, cols, *active_relu2, h_mat);
          }
        }
      }

      Dory2BankMetric m;
      if (!encode_tensor_format(e, e.format, w_f32, hkind, h_mat, payload, m, err)) {
        std::cerr << "Encode error for " << e.name << " (" << dory2_format_short_name(e.format)
                  << "): " << err << "\n";
        return 1;
      }
      if (e.format != Dory2MatFormat::BF16 && e.format != Dory2MatFormat::F32) {
        snr_db = m.snr_after_db;
      }
      if (is_fitq2_format(e.format) &&
          static_cast<int>(ftq2_sample_names.size()) < cli.verify_sample) {
        ftq2_sample_names.push_back(e.name);
      }
    }

    if (!writer.write_next_tensor(e.name, payload.data(), payload.size(), err)) {
      std::cerr << "GGUF write error for " << e.name << ": " << err << "\n";
      return 1;
    }

    auto& cs = comp_stats[e.component];
    cs.count++;
    cs.params += e.param_count;
    cs.bytes += payload.size();
    if (snr_db >= 0.0) {
      cs.snr_sum += snr_db;
      cs.snr_n++;
    }
    fmt_counts[dory2_format_name(e.format)]++;
    ++done_count;
    if (done_count % 100u == 0u || done_count == plan.entries.size()) {
      const double elapsed =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
      std::cout << "  progress: " << done_count << "/" << plan.entries.size()
                << " tensors (" << std::fixed << std::setprecision(1) << elapsed << " s)\n"
                << std::flush;
    }
  }

  for (const auto& st : helix_strands) {
    if (!writer.write_next_tensor(st.base_name + ".helix_v", st.v_bytes.data(), st.v_bytes.size(),
                                  err)) {
      std::cerr << "GGUF write error for " << st.base_name << ".helix_v: " << err << "\n";
      return 1;
    }
    if (!writer.write_next_tensor(st.base_name + ".helix_u", st.u_bytes.data(), st.u_bytes.size(),
                                  err)) {
      std::cerr << "GGUF write error for " << st.base_name << ".helix_u: " << err << "\n";
      return 1;
    }
  }

  if (!writer.finish(err)) {
    std::cerr << "GGUF finish error: " << err << "\n";
    return 1;
  }
  fs::rename(tmp_path, cli.out_gguf);

  const double wall_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  const double peak_vram_gib =
      engine_ptr ? (static_cast<double>(engine_ptr->peak_allocated_bytes()) /
                    (1024.0 * 1024.0 * 1024.0))
                 : 0.0;
  const double file_gib =
      static_cast<double>(fs::file_size(cli.out_gguf)) / (1024.0 * 1024.0 * 1024.0);

  std::cout << "\n=== Per-Component Size & Mean SNR Summary ===\n";
  std::cout << std::left << std::setw(18) << "Component" << std::right << std::setw(8) << "Tensors"
            << std::setw(12) << "Params(M)" << std::setw(12) << "Size(MiB)" << std::setw(10)
            << "AvgBPW" << std::setw(12) << "MeanSNR(dB)" << "\n";
  for (const auto& [comp, cs] : comp_stats) {
    const double pm = static_cast<double>(cs.params) / 1e6;
    const double mib = static_cast<double>(cs.bytes) / (1024.0 * 1024.0);
    const double bpw = (cs.params > 0u) ? (static_cast<double>(cs.bytes) * 8.0 / cs.params) : 0.0;
    std::cout << std::left << std::setw(18) << dory2_component_name(comp) << std::right
              << std::setw(8) << cs.count << std::setw(12) << std::fixed << std::setprecision(2)
              << pm << std::setw(12) << mib << std::setw(10) << bpw << std::setw(12);
    if (cs.snr_n > 0u) std::cout << (cs.snr_sum / static_cast<double>(cs.snr_n));
    else std::cout << "exact";
    std::cout << "\n";
  }

  std::cout << "\nFormat counts:";
  for (const auto& [k, v] : fmt_counts) std::cout << " " << k << "=" << v;
  if (!cli.from_bank_dir.empty()) {
    std::cout << "\nBank assembly: hits=" << bank_hits << " misses=" << bank_misses;
  }
  if (!relu2_cache.empty()) {
    std::size_t tot_active = 0u, tot_dead = 0u;
    double min_a = 1e9, max_a = 0.0, crest_before_sum = 0.0, crest_after_sum = 0.0;
    for (const auto& [_, rc] : relu2_cache) {
      tot_active += rc.stats.active_neurons;
      tot_dead += rc.stats.dead_neurons;
      min_a = std::min(min_a, rc.stats.min_a);
      max_a = std::max(max_a, rc.stats.max_a);
      crest_before_sum += rc.stats.max_col_ratio_before;
      crest_after_sum += rc.stats.max_col_ratio_after;
    }
    const double n_mlp = static_cast<double>(relu2_cache.size());
    std::cout << "\nReLU^2 equalization (" << relu2_cache.size() << " MLP layers, alpha="
              << std::fixed << std::setprecision(3) << cli.relu2_equalize
              << "): active=" << tot_active << " dead=" << tot_dead
              << " a_range=[" << min_a << ", " << max_a << "]"
              << " mean_crest=" << std::setprecision(2) << (crest_before_sum / n_mlp) << " -> "
              << (crest_after_sum / n_mlp);
  }
  std::cout << "\nHessian hits: " << hessian_hits
            << " | Wall time: " << std::fixed << std::setprecision(2) << wall_s << " s"
            << " | Peak GPU alloc: " << std::setprecision(3) << peak_vram_gib << " GiB"
            << " | Final GGUF: " << file_gib << " GiB (" << fs::file_size(cli.out_gguf)
            << " bytes)\n";

  // Optional disk read-back verification of sample FTQ2 tensors.
  if (cli.verify_sample > 0 && !ftq2_sample_names.empty()) {
    GgufParsedFile parsed;
    if (!parse_gguf_header(cli.out_gguf, parsed, err)) {
      std::cerr << "GGUF read-back parse failed: " << err << "\n";
      return 1;
    }
    std::ifstream in(cli.out_gguf, std::ios::binary);
    const bool have_ref = (src.has_stock || !src.f32_dir.empty());
    std::cout << "GGUF read-back verify (" << ftq2_sample_names.size() << " FTQ2 samples): ";
    for (const auto& name : ftq2_sample_names) {
      const auto& sp = parsed.tensors.at(name);
      in.seekg(static_cast<std::streamoff>(parsed.data_start + sp.offset), std::ios::beg);
      std::vector<std::uint8_t> blob(sp.ne[0]);
      in.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
      std::uint32_t dr = 0u, dc = 0u;
      std::vector<float> dq;
      if (!dequantize_matrix_fitq2(blob.data(), blob.size(), dr, dc, dq, err)) {
        std::cerr << "\nFTQ2 verify FAILED on " << name << ": " << err << "\n";
        return 1;
      }
      if (have_ref) {
        std::vector<float> ref;
        if (!src.load_tensor(name, static_cast<std::size_t>(dr) * dc, ref, err)) {
          std::cerr << "\nFTQ2 ref load FAILED on " << name << ": " << err << "\n";
          return 1;
        }
        if (!relu2_cache.empty()) {
          if (auto parsed_l = kps::keel::dory2::parse_layer_suffix(name)) {
            auto it_rc = relu2_cache.find(parsed_l->first);
            if (it_rc != relu2_cache.end()) {
              apply_relu2_weight_transform(name, dr, dc, it_rc->second, ref);
            }
          }
        }
        double sig = 0.0, e2 = 0.0;
        for (std::size_t i = 0u; i < ref.size(); ++i) {
          const double r = ref[i], d = r - dq[i];
          sig += r * r;
          e2 += d * d;
        }
        const double snr = 10.0 * std::log10(sig / std::max(1e-30, e2));
        std::cout << "[" << name << ": " << std::fixed << std::setprecision(2) << snr << " dB] ";
      } else {
        std::cout << "[" << name << ": " << dr << "x" << dc << " decoded] ";
      }
    }
    std::cout << "OK\n";
  }

  return 0;
}
