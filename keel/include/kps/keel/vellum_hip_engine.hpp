// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Concrete Clean-Room Vellum HIP Engine (`VellumHipEngine`).
//
// Composes all 6 clean-room Apache-2.0 pillars behind `kps::keel::VellumHipBackend`:
//   1. GGUF v3 + Mix-a / DSpark weight loader (`vellum_gguf_loader.hpp`)
//   2. Algorithmic E8 / 4D-odd lattice & Q8_0/F16/BF16 quant (`e8_lattice_quant.hpp`)
//   3. UMA slab arena, 64-tok FP16 paged KV, BF16 ShortConv rings & graph cache (`vellum_hip_arena.hpp`)
//   4. Dense BF16/Q8_0 linear, Top-8 router & Mix-a IQ2_S/IQ3_S/MXFP4 MoE (`vellum_hip_gemm_moe.hpp`)
//   5. RMSNorm, AttnRes, rank-64 loop controller, ShortConv4, QRKV & softcap unembed (`vellum_hip_ops.hpp`)
//   6. Wave32 SWA + Global Split-KV FlashAttn-2 (`vellum_hip_attention.hpp`)
//      & Batched Multi-Owner DSpark Block-8 drafter (`vellum_hip_dspark.hpp`)
//
// Dual execution:
//   - Host reference path (C++20, ASan+UBSan verifiable)
//   - Real AMD RDNA3.5 (`gfx1151`) HIP device upload + `hipLaunchKernelGGL` +
//     `hipGraph` capture/replay path under `#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)`
//
// Zero Strata, zero llama.cpp, zero ggml, zero zstd dependencies.

#pragma once

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/vellum_gguf_loader.hpp"
#include "kps/keel/vellum_hip_arena.hpp"
#include "kps/keel/vellum_hip_attention.hpp"
#include "kps/keel/vellum_hip_backend.hpp"
#include "kps/keel/vellum_hip_dspark.hpp"
#include "kps/keel/vellum_hip_gemm_moe.hpp"
#include "kps/keel/vellum_hip_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kps::keel {

// Lightweight descriptor for loading an in-memory synthetic Vellum model
// (used by host ASan+UBSan tests and full-stack loopback verification).
struct VellumSyntheticLayerSpec {
  bool is_swa = true;
  VellumQuantFormat gu_fmt = VellumQuantFormat::IQ3_S;
  VellumQuantFormat dn_fmt = VellumQuantFormat::IQ2_S;
  const float* attn_norm = nullptr;       // [D]
  const uint16_t* w_q = nullptr;          // [H*hd, D] BF16
  const uint16_t* w_k = nullptr;          // [KV*hd, D] BF16
  const uint16_t* w_v = nullptr;          // [KV*hd, D] BF16
  const uint16_t* w_gate = nullptr;       // [H*hd, D] BF16 (optional)
  const uint16_t* w_o = nullptr;          // [D, H*hd] BF16
  const uint16_t* w_rel = nullptr;        // [H*d_rel, D] BF16 (optional)
  const float* rel_bias = nullptr;        // [rel_extent * d_rel] (optional)
  const float* sink_logits = nullptr;     // [H] (optional)
  const float* k_conv = nullptr;          // [KV*hd * 4] (optional)
  const float* v_conv = nullptr;          // [KV*hd * 4] (optional)
  const float* post_attn_conv = nullptr;  // [D * 4] (optional)
  const float* ffn_norm = nullptr;        // [D]
  const uint16_t* w_router = nullptr;     // [n_experts, D] BF16
  const float* router_bias = nullptr;     // [n_experts] (optional)
  const uint8_t* gu_exps = nullptr;       // [n_experts, 2*inter, D] quantized
  size_t gu_expert_stride = 0;
  const uint8_t* dn_exps = nullptr;       // [n_experts, D, stored_dn_inter] quantized
  size_t dn_expert_stride = 0;
  const float* post_ffn_conv = nullptr;   // [D * 4] (optional)
};

struct VellumSyntheticModelSpec {
  VellumArchConfig arch{};
  const uint16_t* token_embd_bf16 = nullptr;  // [vocab_size, D]
  const float* token_embd_norm = nullptr;     // [D] (optional)
  const float* output_norm = nullptr;         // [D]
  const void* output_weight = nullptr;        // [vocab_size, D] in output_fmt
  VellumQuantFormat output_fmt = VellumQuantFormat::BF16;
  std::vector<VellumSyntheticLayerSpec> layers{};
  // Optional visit-to-physical-layer mapping (defaults to 0..layers.size()-1).
  std::vector<int32_t> visit_to_phys{};
};

// Device upload telemetry (populated when GGUF weights are uploaded into UMA slabs).
struct VellumDeviceUploadStats {
  size_t tensors_uploaded = 0;
  size_t bytes_uploaded = 0;
  size_t expert_slab_bytes = 0;
  size_t codebook_bytes = 0;
  bool dspark_uploaded = false;
};

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
namespace engine_hip_kernels {

__device__ __forceinline__ float eng_bf16_to_f32(uint16_t b) noexcept {
  return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ uint16_t eng_f32_to_bf16(float f) noexcept {
  const uint32_t bits = __float_as_uint(f);
  const uint32_t bias = 0x7fffu + ((bits >> 16u) & 1u);
  return static_cast<uint16_t>((bits + bias) >> 16u);
}

__global__ void __launch_bounds__(256) k_engine_embed_lookup_bf16(
    const uint16_t* __restrict__ embd_bf16,
    const int32_t* __restrict__ tokens,
    float* __restrict__ out,
    int32_t M,
    int32_t D) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (m >= M || d >= D) return;
  const int32_t tok = tokens[m];
  out[static_cast<size_t>(m) * static_cast<size_t>(D) + d] =
      eng_bf16_to_f32(embd_bf16[static_cast<size_t>(tok) * static_cast<size_t>(D) + d]);
}

__global__ void __launch_bounds__(256) k_engine_embed_lookup_q8_0(
    const uint8_t* __restrict__ embd_q8,
    const int32_t* __restrict__ tokens,
    float* __restrict__ out,
    int32_t M,
    int32_t D) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (m >= M || d >= D) return;
  const int32_t tok = tokens[m];
  const size_t row_bytes = (static_cast<size_t>(D) / quant::kQ8_0BlockElems) * quant::kQ8_0BlockBytes;
  const uint8_t* blk =
      embd_q8 + static_cast<size_t>(tok) * row_bytes +
      static_cast<size_t>(d >> 5) * quant::kQ8_0BlockBytes;
  const uint16_t dbits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8u);
  const float scale = __half2float(*reinterpret_cast<const __half*>(&dbits));
  const int8_t q = static_cast<int8_t>(blk[2 + (d & 31)]);
  out[static_cast<size_t>(m) * static_cast<size_t>(D) + d] = scale * static_cast<float>(q);
}

__global__ void __launch_bounds__(256) k_engine_f32_to_bf16(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  if (i < n) dst[i] = eng_f32_to_bf16(src[i]);
}

__global__ void __launch_bounds__(256) k_engine_vec_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  if (i < n) dst[i] += src[i];
}

__global__ void __launch_bounds__(256) k_engine_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  if (i < n) {
    const float g = gate[i];
    out[i] = (g / (1.0f + __expf(-g))) * up[i];
  }
}

struct EnginePtrs8 {
  const float* p[8];
};

__device__ __forceinline__ float eng_warp_sum32(float v) noexcept {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
  return v;
}

__global__ void __launch_bounds__(256) k_engine_unit_rmsnorm_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  __shared__ float smem[8];
  const float* xr = src + static_cast<size_t>(m) * static_cast<size_t>(D);
  float* yr = dst + static_cast<size_t>(m) * static_cast<size_t>(D);
  float ss = 0.0f;
  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < D; j += 256) {
    const float v = xr[j];
    ss += v * v;
  }
  ss = eng_warp_sum32(ss);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
  __syncthreads();
  float tot = 0.0f;
  if (threadIdx.x < 8) tot = smem[threadIdx.x];
  tot = eng_warp_sum32(tot);
  if (threadIdx.x == 0) smem[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  __syncthreads();
  const float inv = smem[0];
  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < D; j += 256) {
    yr[j] = xr[j] * inv;
  }
}

// Block-AttnRes depth mix over unit-RMSNormed source blocks (scale = 1/sqrt(D)).
// Grid: (nq, M), Block: 256. Output layout: [nq, M, D].
__global__ void __launch_bounds__(256) k_engine_attnres_depth_mix_f32(
    EnginePtrs8 sources,
    int32_t n_src,
    const float* __restrict__ queries,  // [nq, D]
    float* __restrict__ out,            // [nq, M, D]
    int32_t M,
    int32_t nq,
    int32_t D) {
  const int32_t qi = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (qi >= nq || m >= M || n_src <= 0) return;
  __shared__ float smem[8];
  __shared__ float logits[8];
  const float* q = queries + static_cast<size_t>(qi) * static_cast<size_t>(D);
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float scale = rsqrtf(static_cast<float>(D));

  for (int32_t s = 0; s < n_src; ++s) {
    const float* xs = sources.p[s] + row_off;
    float dot = 0.0f;
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < D; j += 256) {
      dot += xs[j] * q[j];
    }
    dot = eng_warp_sum32(dot);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = dot;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    tot = eng_warp_sum32(tot);
    if (threadIdx.x == 0) logits[s] = tot * scale;
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    float mx = logits[0];
    for (int32_t s = 1; s < n_src; ++s) mx = fmaxf(mx, logits[s]);
    float sum = 0.0f;
    for (int32_t s = 0; s < n_src; ++s) {
      logits[s] = __expf(logits[s] - mx);
      sum += logits[s];
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int32_t s = 0; s < n_src; ++s) logits[s] *= inv;
  }
  __syncthreads();
  float* y = out + (static_cast<size_t>(qi) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                       static_cast<size_t>(D);
  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < D; j += 256) {
    float acc = 0.0f;
    for (int32_t s = 0; s < n_src; ++s) acc += logits[s] * sources.p[s][row_off + j];
    y[j] = acc;
  }
}

// Rank-64 Inkling-2-Mini MessageGate controller:
//   s = concat(unit_rmsnorm(h), unit_rmsnorm(msg))
//   z = w_down @ s (rank=64)
//   f = tanh(w_forget @ z), g = tanh(w_gain @ z)
//   out = (1 - f) * h + g * msg
__global__ void __launch_bounds__(256) k_engine_message_gate_rank64_f32(
    const float* __restrict__ h_cur,
    const float* __restrict__ h_msg,
    const float* __restrict__ w_down,    // [rank, 2*D]
    const float* __restrict__ w_forget,  // [D, rank]
    const float* __restrict__ w_gain,    // [D, rank]
    float* __restrict__ out,
    int32_t M,
    int32_t D,
    int32_t rank,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  __shared__ float smem[8];
  __shared__ float inv_h;
  __shared__ float inv_m;
  __shared__ float z_buf[64];

  const float* hc = h_cur + static_cast<size_t>(m) * static_cast<size_t>(D);
  const float* hm = h_msg + static_cast<size_t>(m) * static_cast<size_t>(D);
  float* yr = out + static_cast<size_t>(m) * static_cast<size_t>(D);

  float ssh = 0.0f;
  float ssm = 0.0f;
  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < D; j += 256) {
    ssh += hc[j] * hc[j];
    ssm += hm[j] * hm[j];
  }
  ssh = eng_warp_sum32(ssh);
  ssm = eng_warp_sum32(ssm);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ssh;
  __syncthreads();
  float th = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
  th = eng_warp_sum32(th);
  if (threadIdx.x == 0) inv_h = rsqrtf(th / static_cast<float>(D) + eps);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ssm;
  __syncthreads();
  float tm = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
  tm = eng_warp_sum32(tm);
  if (threadIdx.x == 0) inv_m = rsqrtf(tm / static_cast<float>(D) + eps);
  __syncthreads();

  const float ih = inv_h;
  const float im = inv_m;
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  for (int32_t k = wave; k < rank; k += 8) {
    const float* wd = w_down + static_cast<size_t>(k) * static_cast<size_t>(2 * D);
    float acc = 0.0f;
    for (int32_t j = lane; j < D; j += 32) {
      acc += wd[j] * (hc[j] * ih) + wd[D + j] * (hm[j] * im);
    }
    acc = eng_warp_sum32(acc);
    if (lane == 0) z_buf[k] = acc;
  }
  __syncthreads();

  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < D; j += 256) {
    const float* wf = w_forget + static_cast<size_t>(j) * static_cast<size_t>(rank);
    const float* wg = w_gain + static_cast<size_t>(j) * static_cast<size_t>(rank);
    float df = 0.0f;
    float dg = 0.0f;
    for (int32_t k = 0; k < rank; ++k) {
      df += wf[k] * z_buf[k];
      dg += wg[k] * z_buf[k];
    }
    yr[j] = (1.0f - tanhf(df)) * hc[j] + tanhf(dg) * hm[j];
  }
}

// Inkling-2-Mini ShortConv4 (static + optional Global per-head dynamic taps):
//   Static:  out = (sum_{tap=0..3} w[c,tap]*x[t-3+tap] + x[t]) / sqrt(5)
//   Dynamic: out = (sum_{tap=0..3} (w[c,tap] + dyn[m,h,3-tap])*x[t-3+tap] + x[t]) / 3.0f
__global__ void __launch_bounds__(256) k_engine_shortconv4_decode_f32(
    const float* __restrict__ x_in,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const float* __restrict__ dyn_w,     // optional [M, n_kv, 4] (lag 0..3)
    int32_t head_dim,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    uint16_t* __restrict__ hist_live,
    uint16_t* __restrict__ hist_trace,
    int32_t n_visits,
    int32_t visit,
    int32_t channels) {
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (sp_idx >= n_spans || c >= channels) return;

  const auto sp = spans[sp_idx];
  const size_t ch = static_cast<size_t>(channels);
  const size_t h_base =
      (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
       static_cast<size_t>(visit)) * 3u * ch;

  uint16_t t0 = hist_live[h_base + 0u * ch + static_cast<size_t>(c)];
  uint16_t t1 = hist_live[h_base + 1u * ch + static_cast<size_t>(c)];
  uint16_t t2 = hist_live[h_base + 2u * ch + static_cast<size_t>(c)];
  const float* wc = weight_c4 + static_cast<size_t>(c) * 4u;
  const int32_t kv_h = (dyn_w && head_dim > 0) ? (c / head_dim) : 0;
  const int32_t n_kv = (dyn_w && head_dim > 0) ? (channels / head_dim) : 0;
  const float inv_norm = dyn_w ? (1.0f / 3.0f) : 0.4472135955f;  // 1/sqrt(9) vs 1/sqrt(5)

  for (int32_t r = 0; r < sp.n_rows; ++r) {
    const int32_t row = sp.row_offset + r;
    const size_t row_off = static_cast<size_t>(row) * ch + static_cast<size_t>(c);
    const float xc = x_in[row_off];
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    if (dyn_w) {
      const float* dw = dyn_w + (static_cast<size_t>(row) * static_cast<size_t>(n_kv) +
                                 static_cast<size_t>(kv_h)) * 4u;
      w3 += dw[0];
      w2 += dw[1];
      w1 += dw[2];
      w0 += dw[3];
    }
    const float conv = w0 * eng_bf16_to_f32(t0) + w1 * eng_bf16_to_f32(t1) +
                       w2 * eng_bf16_to_f32(t2) + w3 * xc;
    y_out[row_off] = (conv + xc) * inv_norm;

    t0 = t1;
    t1 = t2;
    t2 = eng_f32_to_bf16(xc);

    if (hist_trace) {
      const size_t tr_base =
          ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
            static_cast<size_t>(visit)) * 4u + static_cast<size_t>(r)) * 3u * ch;
      hist_trace[tr_base + 0u * ch + static_cast<size_t>(c)] = t0;
      hist_trace[tr_base + 1u * ch + static_cast<size_t>(c)] = t1;
      hist_trace[tr_base + 2u * ch + static_cast<size_t>(c)] = t2;
    }
  }
  hist_live[h_base + 0u * ch + static_cast<size_t>(c)] = t0;
  hist_live[h_base + 1u * ch + static_cast<size_t>(c)] = t1;
  hist_live[h_base + 2u * ch + static_cast<size_t>(c)] = t2;
}

__global__ void __launch_bounds__(256) k_engine_shortconv4_prefill_f32(
    const float* __restrict__ x_in,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const float* __restrict__ dyn_w,     // optional [M, n_kv, 4] (lag 0..3)
    int32_t head_dim,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const uint16_t* __restrict__ hist_in,
    uint16_t* __restrict__ hist_out,
    int32_t n_visits,
    int32_t visit,
    int32_t channels) {
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.z);
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (sp_idx >= n_spans || c >= channels) return;
  const auto sp = spans[sp_idx];
  if (r >= sp.n_rows) return;

  const size_t ch = static_cast<size_t>(channels);
  const size_t h_base =
      (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
       static_cast<size_t>(visit)) * 3u * ch;
  auto tap_val = [&](int32_t rel) -> float {
    if (rel < 0) return eng_bf16_to_f32(hist_in[h_base + static_cast<size_t>(rel + 3) * ch + c]);
    return x_in[static_cast<size_t>(sp.row_offset + rel) * ch + c];
  };
  const float x0 = tap_val(r - 3);
  const float x1 = tap_val(r - 2);
  const float x2 = tap_val(r - 1);
  const float x3 = tap_val(r);

  const float* wc = weight_c4 + static_cast<size_t>(c) * 4u;
  float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
  const float inv_norm = dyn_w ? (1.0f / 3.0f) : 0.4472135955f;
  if (dyn_w && head_dim > 0) {
    const int32_t kv_h = c / head_dim;
    const int32_t n_kv = channels / head_dim;
    const float* dw = dyn_w + (static_cast<size_t>(sp.row_offset + r) * static_cast<size_t>(n_kv) +
                               static_cast<size_t>(kv_h)) * 4u;
    w3 += dw[0];
    w2 += dw[1];
    w1 += dw[2];
    w0 += dw[3];
  }
  y_out[static_cast<size_t>(sp.row_offset + r) * ch + c] =
      (w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + x3) * inv_norm;

  if (r == sp.n_rows - 1) {
    auto out_tap = [&](int32_t rel) -> uint16_t {
      if (rel < 0) return hist_in[h_base + static_cast<size_t>(rel + 3) * ch + c];
      return eng_f32_to_bf16(x_in[static_cast<size_t>(sp.row_offset + rel) * ch + c]);
    };
    hist_out[h_base + 0u * ch + c] = out_tap(sp.n_rows - 3);
    hist_out[h_base + 1u * ch + c] = out_tap(sp.n_rows - 2);
    hist_out[h_base + 2u * ch + c] = out_tap(sp.n_rows - 1);
  }
}

// Exact Inkling-2-Mini QRKV clip + V-norm + tau(Q, R) + FP16 paged KV store.
// One Wave32 per (head, row).
__global__ void __launch_bounds__(32) k_engine_qrkv_clip_store_paged_f32(
    const hip_ops::QrkvRowMeta* __restrict__ rows,
    int32_t n_rows,
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ r_in,
    const float* __restrict__ q_clip_w,
    const float* __restrict__ r_clip_w,
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    uint16_t* __restrict__ kv_pool_k,
    uint16_t* __restrict__ kv_pool_v,
    int32_t page_tokens,
    int32_t swa_ring_tokens,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t d_rel,
    float rms_eps,
    float qk_l2_clip,
    float rel_l2_clip,
    int32_t log_scale_floor,
    float log_scale_alpha) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (row >= n_rows || lane >= 32) return;

  const auto meta = rows[row];
  const bool is_global = (swa_ring_tokens <= 0);
  float tau = 1.0f;
  if (is_global && log_scale_floor > 0 && meta.pos >= log_scale_floor) {
    tau = 1.0f + log_scale_alpha *
                     logf(static_cast<float>(meta.pos + 1) / static_cast<float>(log_scale_floor));
  }

  if (h < n_q_heads) {
    // Q: ScaledL2Clip (NO RMSNorm) * tau
    const size_t q_off = (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                          static_cast<size_t>(h)) * static_cast<size_t>(head_dim);
    const size_t qw_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim);
    float l2_sq = 0.0f;
    for (int32_t j = lane; j < head_dim; j += 32) {
      const float w = q_clip_w ? q_clip_w[qw_off + j] : 1.0f;
      const float v = q_in[q_off + j] * w;
      q_out[q_off + j] = v;
      l2_sq += v * v;
    }
    const float l2 = sqrtf(eng_warp_sum32(l2_sq));
    const float sc = fminf(qk_l2_clip / (l2 + 1e-6f), 1.0f) * tau;
    for (int32_t j = lane; j < head_dim; j += 32) q_out[q_off + j] *= sc;

    // R: ScaledL2Clip (NO RMSNorm) * tau
    if (r_in && r_out && d_rel > 0) {
      const size_t r_off = (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                            static_cast<size_t>(h)) * static_cast<size_t>(d_rel);
      const size_t rw_off = static_cast<size_t>(h) * static_cast<size_t>(d_rel);
      float rv = 0.0f;
      float rl2_sq = 0.0f;
      if (lane < d_rel) {
        const float w = r_clip_w ? r_clip_w[rw_off + lane] : 1.0f;
        rv = r_in[r_off + lane] * w;
        rl2_sq = rv * rv;
      }
      const float rl2 = sqrtf(eng_warp_sum32(rl2_sq));
      const float rsc = fminf(rel_l2_clip / (rl2 + 1e-6f), 1.0f) * tau;
      if (lane < d_rel) r_out[r_off + lane] = rv * rsc;
    }
  }

  if (h < n_kv_heads) {
    const int32_t eff_pos = is_global ? meta.pos : (meta.pos % swa_ring_tokens);
    const int32_t lpage = eff_pos / page_tokens;
    const int32_t in_page = eff_pos % page_tokens;
    const int32_t phys_page = page_table[meta.slot * max_pages_per_slot + lpage];
    if (phys_page < 0) return;

    const size_t kv_src = (static_cast<size_t>(row) * static_cast<size_t>(n_kv_heads) +
                           static_cast<size_t>(h)) * static_cast<size_t>(head_dim);
    const size_t kv_dst =
        ((static_cast<size_t>(phys_page) * static_cast<size_t>(page_tokens) +
          static_cast<size_t>(in_page)) * static_cast<size_t>(n_kv_heads) +
         static_cast<size_t>(h)) * static_cast<size_t>(head_dim);

    // K: L2Clip (NO RMSNorm); V: unweighted RMSNorm (NO L2Clip)
    float kl2_sq = 0.0f;
    float v_sq = 0.0f;
    for (int32_t j = lane; j < head_dim; j += 32) {
      const float kx = k_in[kv_src + j];
      const float vx = v_in[kv_src + j];
      kl2_sq += kx * kx;
      v_sq += vx * vx;
    }
    const float kl2 = sqrtf(eng_warp_sum32(kl2_sq));
    const float ksc = fminf(qk_l2_clip / (kl2 + 1e-6f), 1.0f);
    const float v_inv = rsqrtf(eng_warp_sum32(v_sq) / static_cast<float>(head_dim) + rms_eps);
    for (int32_t j = lane; j < head_dim; j += 32) {
      const __half kh = __float2half_rn(k_in[kv_src + j] * ksc);
      const __half vh = __float2half_rn(v_in[kv_src + j] * v_inv);
      kv_pool_k[kv_dst + j] = *reinterpret_cast<const uint16_t*>(&kh);
      kv_pool_v[kv_dst + j] = *reinterpret_cast<const uint16_t*>(&vh);
    }
  }
}

__global__ void __launch_bounds__(256) k_engine_zero_slot_sconv_f32(
    uint16_t* __restrict__ hist_live,
    int32_t slot,
    int32_t n_visits,
    int32_t channels) {
  const int32_t v = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (v >= n_visits || c >= channels) return;
  const size_t ch = static_cast<size_t>(channels);
  const size_t base =
      (static_cast<size_t>(slot) * static_cast<size_t>(n_visits) + static_cast<size_t>(v)) *
      3u * ch;
  hist_live[base + 0u * ch + c] = 0u;
  hist_live[base + 1u * ch + c] = 0u;
  hist_live[base + 2u * ch + c] = 0u;
}

__global__ void __launch_bounds__(256) k_engine_broadcast_sink_f32(
    const float* __restrict__ sink_head,
    float* __restrict__ sink_all,
    int32_t M,
    int32_t H) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t h = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (m < M && h < H) sink_all[static_cast<size_t>(m) * static_cast<size_t>(H) + h] = sink_head[h];
}

// Wave32 BF16 unembed + softcap(30.0) for want_logits rows.
__global__ void __launch_bounds__(32) k_engine_unembed_softcap_bf16(
    const float* __restrict__ h_norm,
    const uint16_t* __restrict__ w_out_bf16,
    float* __restrict__ logits_out,
    int32_t n_logit_rows,
    int32_t hidden,
    int32_t vocab_unpadded,
    float softcap) {
  const int32_t out_i = static_cast<int32_t>(blockIdx.y);
  const int32_t v = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (out_i >= n_logit_rows || v >= vocab_unpadded || lane >= 32) return;

  const float* hr = h_norm + static_cast<size_t>(out_i) * static_cast<size_t>(hidden);
  const uint16_t* wr = w_out_bf16 + static_cast<size_t>(v) * static_cast<size_t>(hidden);
  float dot = 0.0f;
  for (int32_t j = lane; j < hidden; j += 32) {
    dot += hr[j] * eng_bf16_to_f32(wr[j]);
  }
  for (int32_t off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
  if (lane == 0) {
    logits_out[static_cast<size_t>(out_i) * static_cast<size_t>(vocab_unpadded) + v] =
        (softcap > 0.0f) ? (softcap * tanhf(dot / softcap)) : dot;
  }
}

// Single-WG zero-host-sync GPU expert bucket & striped tile ticket builder.
__global__ void __launch_bounds__(128) k_engine_moe_build_tickets(
    const int32_t* __restrict__ topk_ids,
    int32_t M,
    int32_t n_experts,
    int32_t top_k,
    int32_t tile_rows,
    int32_t max_tickets,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ bucket_token,
    int32_t* __restrict__ bucket_slot,
    hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    int32_t* __restrict__ num_tickets) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const int32_t total = M * top_k;
  for (int32_t e = 0; e <= n_experts; ++e) expert_offsets[e] = 0;
  for (int32_t i = 0; i < total; ++i) {
    const int32_t e = topk_ids[i];
    if (e >= 0 && e < n_experts) expert_offsets[e + 1] += 1;
  }
  for (int32_t e = 0; e < n_experts; ++e) expert_offsets[e + 1] += expert_offsets[e];

  int32_t cursor[128];
  for (int32_t e = 0; e < n_experts && e < 128; ++e) cursor[e] = expert_offsets[e];
  for (int32_t m = 0; m < M; ++m) {
    for (int32_t k = 0; k < top_k; ++k) {
      const int32_t slot = m * top_k + k;
      const int32_t e = topk_ids[slot];
      if (e >= 0 && e < n_experts && e < 128) {
        const int32_t dst = cursor[e]++;
        bucket_token[dst] = m;
        bucket_slot[dst] = slot;
      }
    }
  }
  int32_t nt = 0;
  for (int32_t e = 0; e < n_experts; ++e) {
    const int32_t beg = expert_offsets[e];
    const int32_t end = expert_offsets[e + 1];
    for (int32_t pos = beg; pos < end; pos += tile_rows) {
      const int32_t cnt = ((end - pos) < tile_rows) ? (end - pos) : tile_rows;
      if (nt < max_tickets) {
        tickets[nt++] = hip_gemm_moe::ExpertTileTicket{e, pos, cnt};
      }
    }
  }
  for (int32_t i = nt; i < max_tickets; ++i) {
    tickets[i] = hip_gemm_moe::ExpertTileTicket{0, 0, 0};
  }
  *num_tickets = nt;
}

// Device ShortConv4 trace commit: copies accepted step's 3-tap BF16 ring from
// trace[slot, visit, accepted-1, 0..2, c] back into live[slot, visit, 0..2, c].
__global__ void __launch_bounds__(256) k_engine_shortconv_commit_trace(
    uint16_t* __restrict__ hist_live,
    const uint16_t* __restrict__ hist_trace,
    int32_t slot,
    int32_t n_visits,
    int32_t accepted_idx,
    int32_t channels) {
  const int32_t v = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (v >= n_visits || c >= channels) return;
  const size_t ch = static_cast<size_t>(channels);
  const size_t live_base =
      (static_cast<size_t>(slot) * static_cast<size_t>(n_visits) + static_cast<size_t>(v)) *
      3u * ch;
  const size_t trace_base =
      ((static_cast<size_t>(slot) * static_cast<size_t>(n_visits) + static_cast<size_t>(v)) * 4u +
       static_cast<size_t>(accepted_idx)) * 3u * ch;
  hist_live[live_base + 0u * ch + static_cast<size_t>(c)] =
      hist_trace[trace_base + 0u * ch + static_cast<size_t>(c)];
  hist_live[live_base + 1u * ch + static_cast<size_t>(c)] =
      hist_trace[trace_base + 1u * ch + static_cast<size_t>(c)];
  hist_live[live_base + 2u * ch + static_cast<size_t>(c)] =
      hist_trace[trace_base + 2u * ch + static_cast<size_t>(c)];
}

// Zero-sync per-owner screened greedy/stochastic draw on GPU after candidate rescore.
__global__ void __launch_bounds__(256) k_engine_dspark_screened_draw(
    const int32_t* __restrict__ cand_ids,     // [K, C]
    const float* __restrict__ cand_logits,    // [K, C]
    const float* __restrict__ temps,          // [K] (<= 0 means greedy)
    const double* __restrict__ uniforms,      // [K]
    int32_t* __restrict__ out_tokens,         // [K * max_draft]
    int32_t K,
    int32_t C,
    int32_t step_idx,
    int32_t max_draft) {
  const int32_t si = static_cast<int32_t>(blockIdx.x);
  if (si >= K || threadIdx.x != 0) return;
  const size_t base = static_cast<size_t>(si) * static_cast<size_t>(C);
  const float temp = temps[si];
  int32_t best_idx = 0;
  float best_val = cand_logits[base];
  for (int32_t c = 1; c < C; ++c) {
    const float v = cand_logits[base + c];
    if (v > best_val || (v == best_val && cand_ids[base + c] < cand_ids[base + best_idx])) {
      best_val = v;
      best_idx = c;
    }
  }
  int32_t picked = cand_ids[base + best_idx];
  if (temp > 0.0f) {
    const float inv_t = 1.0f / temp;
    double z = 0.0;
    for (int32_t c = 0; c < C; ++c) {
      z += exp(static_cast<double>((cand_logits[base + c] - best_val) * inv_t));
    }
    double u = uniforms[si];
    if (!(u >= 0.0)) u = 0.0;
    if (u >= 1.0) u = 0.9999999999999999;
    double cdf = 0.0;
    const double inv_z = (z > 0.0) ? (1.0 / z) : 0.0;
    picked = cand_ids[base + C - 1];
    for (int32_t c = 0; c < C; ++c) {
      cdf += exp(static_cast<double>((cand_logits[base + c] - best_val) * inv_t)) * inv_z;
      if (u < cdf) {
        picked = cand_ids[base + c];
        break;
      }
    }
  }
  out_tokens[static_cast<size_t>(si) * static_cast<size_t>(max_draft) + step_idx] = picked;
}

}  // namespace engine_hip_kernels
#endif

class VellumHipEngine final : public VellumHipBackend {
 public:
  VellumHipEngine() = default;
  ~VellumHipEngine() override { shutdown(); }

  VellumHipEngine(const VellumHipEngine&) = delete;
  VellumHipEngine& operator=(const VellumHipEngine&) = delete;

  bool init(const VellumHipInitOptions& options, std::string& err) override {
    if (options.max_slots < 1 || options.max_slots > kVellumMaxSlots) {
      err = "VellumHipEngine::init: max_slots must be in [1, 8]";
      return false;
    }
    if (options.kv_page_tokens <= 0 || (options.swa_ring_tokens % options.kv_page_tokens) != 0) {
      err = "VellumHipEngine::init: swa_ring_tokens must be a positive multiple of kv_page_tokens";
      return false;
    }
    opts_ = options;
    dev_info_ = {};
    dev_info_.device_ordinal = options.device_ordinal;
    dev_info_.wavefront_size = 32;
    upload_stats_ = {};

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) == hipSuccess &&
        options.device_ordinal >= 0 && options.device_ordinal < dev_count) {
      hipDeviceProp_t prop{};
      if (hipSetDevice(options.device_ordinal) == hipSuccess &&
          hipGetDeviceProperties(&prop, options.device_ordinal) == hipSuccess) {
        dev_info_.gcn_arch_name = prop.gcnArchName;
        dev_info_.compute_units = prop.multiProcessorCount;
        dev_info_.wavefront_size = prop.warpSize > 0 ? prop.warpSize : 32;
        dev_info_.is_uma = (prop.integrated != 0);
        dev_info_.total_vram_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
        if (hipStreamCreateWithFlags(&hip_stream_, hipStreamNonBlocking) == hipSuccess) {
          hip_device_active_ = true;
        }
      }
    }
#endif
    if (!hip_device_active_) {
      dev_info_.gcn_arch_name = "host-reference";
      dev_info_.compute_units = 1;
      dev_info_.is_uma = true;
    }

    hip_arena::UmaSlabArenaConfig arena_cfg{};
    arena_cfg.slab_bytes = options.uma_slab_bytes;
    arena_cfg.max_total_bytes = 96ull * 1024ull * 1024ull * 1024ull;
    arena_cfg.coherent_uma = true;
#if defined(__HIP_PLATFORM_AMD__)
    if (hip_device_active_) {
      uma_arena_ = std::make_unique<hip_arena::UmaSlabArena>(
          arena_cfg, hip_arena::make_hip_uma_ops());
    } else {
      arena_cfg.slab_bytes = std::min<size_t>(options.uma_slab_bytes, 64ull * 1024ull * 1024ull);
      uma_arena_ = std::make_unique<hip_arena::UmaSlabArena>(
          arena_cfg, hip_arena::make_host_uma_ops());
    }
#else
    arena_cfg.slab_bytes = std::min<size_t>(options.uma_slab_bytes, 64ull * 1024ull * 1024ull);
    uma_arena_ = std::make_unique<hip_arena::UmaSlabArena>(
        arena_cfg, hip_arena::make_host_uma_ops());
#endif

    initialized_ = true;
    return true;
  }

  // Optional external GGUF IQ2_S/IQ3_S codebook injection (defaults to clean-room
  // algorithmic E8 / 4D-odd lattice codebooks from e8_lattice_quant.hpp).
  void set_iq_codebooks(
      std::span<const uint64_t, quant::kIq2SCodebookSize> iq2s,
      std::span<const uint32_t, quant::kIq3SCodebookSize> iq3s) noexcept {
    iq2s_cb_ = iq2s;
    iq3s_cb_ = iq3s;
  }

  bool load_model(std::string_view gguf_path, std::string& err) override {
    if (!initialized_) {
      err = "VellumHipEngine::load_model: init() must be called first";
      return false;
    }
    try {
      model_doc_ = std::make_unique<GgufDocument>(GgufDocument::open(std::string(gguf_path)));
      gguf_model_ = std::make_unique<VellumModelWeights>(
          bind_vellum_model_weights(*model_doc_));
      arch_ = gguf_model_->config.arch;
      arch_.swa_ring = opts_.swa_ring_tokens;
      synthetic_model_.reset();
      rebuild_visit_table_from_arch();
      if (!init_runtime_pools(false, err)) return false;
      if (!upload_gguf_model_to_arena(*gguf_model_, err)) return false;
      model_loaded_ = true;
      return true;
    } catch (const std::exception& ex) {
      err = std::string("VellumHipEngine::load_model: ") + ex.what();
      return false;
    }
  }

  bool load_dspark(std::string_view dspark_gguf_path, std::string& err) override {
    if (!initialized_) {
      err = "VellumHipEngine::load_dspark: init() must be called first";
      return false;
    }
    try {
      dspark_doc_ = std::make_unique<GgufDocument>(
          GgufDocument::open(std::string(dspark_gguf_path)));
      gguf_dspark_ = std::make_unique<VellumDSparkWeights>(
          bind_vellum_dspark_weights(*dspark_doc_));
      dspark_arch_ = gguf_dspark_->config.arch;
      synthetic_dspark_.reset();
      init_dspark_slots(std::min(opts_.max_ctx_per_slot, 65536));
      if (!upload_gguf_dspark_to_arena(*gguf_dspark_, err)) return false;
      dspark_loaded_ = true;
      return true;
    } catch (const std::exception& ex) {
      err = std::string("VellumHipEngine::load_dspark: ") + ex.what();
      return false;
    }
  }

  // Host-testable synthetic model loader (allocates data-backed FP16 KV pools).
  bool load_synthetic_model(const VellumSyntheticModelSpec& spec, std::string& err) {
    if (!initialized_) {
      err = "VellumHipEngine::load_synthetic_model: init() must be called first";
      return false;
    }
    if (!spec.arch.valid() || spec.layers.empty() || !spec.token_embd_bf16 ||
        !spec.output_weight) {
      err = "VellumHipEngine::load_synthetic_model: invalid model specification";
      return false;
    }
    arch_ = spec.arch;
    synthetic_model_ = spec;
    gguf_model_.reset();
    model_doc_.reset();
    rebuild_visit_table_from_synthetic(spec);
    if (!init_runtime_pools(true, err)) return false;
    model_loaded_ = true;
    return true;
  }

  bool load_synthetic_dspark(
      const hip_dspark::DSparkWeightsView& weights,
      int32_t dspark_slot_max_ctx,
      std::string& err) {
    if (!initialized_) {
      err = "VellumHipEngine::load_synthetic_dspark: init() must be called first";
      return false;
    }
    if (!weights.embed_bf16 || !weights.unembed_bf16 || !weights.mask_embed ||
        !weights.ctx_fc_bf16) {
      err = "VellumHipEngine::load_synthetic_dspark: missing required DSpark weight pointers";
      return false;
    }
    dspark_arch_ = weights.cfg;
    synthetic_dspark_ = weights;
    gguf_dspark_.reset();
    dspark_doc_.reset();
    init_dspark_slots(dspark_slot_max_ctx);
    dspark_loaded_ = true;
    return true;
  }

  void shutdown() noexcept override {
    invalidate_graphs();
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    hip_fwd_graph_cache_.invalidate_all();
    hip_dspark_graph_cache_.invalidate_all();
    if (hip_stream_) {
      (void)hipStreamDestroy(hip_stream_);
      hip_stream_ = nullptr;
    }
    hip_device_active_ = false;
#endif
    dev_model_ = {};
    dev_dspark_ = {};
    dev_scratch_ = {};
    dev_kv_ = {};
    dev_iq2s_cb_ = {};
    dev_iq3s_cb_ = {};
    kv_mgr_.reset();
    sconv_k_.reset();
    sconv_v_.reset();
    sconv_post_attn_.reset();
    sconv_post_ffn_.reset();
    trace_k_.reset();
    trace_v_.reset();
    trace_post_attn_.reset();
    trace_post_ffn_.reset();
    dspark_slots_.clear();
    uma_arena_.reset();
    gguf_model_.reset();
    gguf_dspark_.reset();
    model_doc_.reset();
    dspark_doc_.reset();
    synthetic_model_.reset();
    synthetic_dspark_.reset();
    model_loaded_ = false;
    dspark_loaded_ = false;
    initialized_ = false;
  }

  [[nodiscard]] const VellumArchConfig& arch() const noexcept override { return arch_; }
  [[nodiscard]] const VellumDSparkConfig& dspark_arch() const noexcept override {
    return dspark_arch_;
  }
  [[nodiscard]] const VellumHipDeviceInfo& device_info() const noexcept override {
    return dev_info_;
  }
  [[nodiscard]] bool dspark_ready() const noexcept override { return dspark_loaded_; }
  [[nodiscard]] bool hip_device_active() const noexcept { return hip_device_active_; }
  [[nodiscard]] const VellumDeviceUploadStats& upload_stats() const noexcept {
    return upload_stats_;
  }

  bool alloc_slot(int32_t slot, int32_t max_ctx, uint64_t scope_id, std::string& err) override {
    if (!kv_mgr_) {
      err = "VellumHipEngine::alloc_slot: model not loaded";
      return false;
    }
    if (!kv_mgr_->alloc_slot(slot, max_ctx, scope_id, err)) return false;
    wipe_slot_auxiliary(slot);
    sync_ptr_gen();
    return true;
  }

  bool reset_slot(int32_t slot, uint64_t new_scope_id, std::string& err) override {
    if (!kv_mgr_) {
      err = "VellumHipEngine::reset_slot: model not loaded";
      return false;
    }
    if (!kv_mgr_->reset_slot_for_scope(slot, new_scope_id, err)) return false;
    wipe_slot_auxiliary(slot);
    sync_ptr_gen();
    return true;
  }

  void free_slot(int32_t slot) noexcept override {
    if (!kv_mgr_) return;
    kv_mgr_->free_slot(slot);
    wipe_slot_auxiliary(slot);
    sync_ptr_gen();
  }

  [[nodiscard]] VellumSlotState slot_state(int32_t slot) const noexcept override {
    if (!kv_mgr_) return {};
    return kv_mgr_->slot_state(slot);
  }

  bool snapshot_slot(int32_t slot, std::string& err) override {
    if (!kv_mgr_) {
      err = "VellumHipEngine::snapshot_slot: model not loaded";
      return false;
    }
    if (!kv_mgr_->snapshot_slot(slot, kVellumMaxDecodeRowsPerOwner, err)) return false;
    if (sconv_k_) sconv_k_->snapshot_slot(slot);
    if (sconv_v_) sconv_v_->snapshot_slot(slot);
    if (sconv_post_attn_) sconv_post_attn_->snapshot_slot(slot);
    if (sconv_post_ffn_) sconv_post_ffn_->snapshot_slot(slot);
    return true;
  }

  bool commit_slot(int32_t slot, int32_t accepted_tokens, std::string& err) override {
    if (!kv_mgr_) {
      err = "VellumHipEngine::commit_slot: model not loaded";
      return false;
    }
    const VellumSlotState pre = kv_mgr_->slot_state(slot);
    if (!pre.has_snapshot) {
      err = "VellumHipEngine::commit_slot: no active snapshot on slot";
      return false;
    }
    if (!kv_mgr_->commit_slot(slot, accepted_tokens, err)) return false;
    const auto commit_sc = [&](hip_arena::VellumShortConvHistoryPool* pool,
                               hip_ops::ShortConvVisitTrace* trace) {
      if (!pool) return;
      if (accepted_tokens == 0) {
        (void)pool->rollback_slot(slot);
      } else if (trace) {
        (void)trace->commit_to_pool(slot, accepted_tokens, *pool);
      } else {
        (void)pool->commit_slot(slot, accepted_tokens);
      }
    };
    commit_sc(sconv_k_.get(), trace_k_.get());
    commit_sc(sconv_v_.get(), trace_v_.get());
    commit_sc(sconv_post_attn_.get(), trace_post_attn_.get());
    commit_sc(sconv_post_ffn_.get(), trace_post_ffn_.get());
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    if (hip_device_active_ && dev_kv_.allocated && accepted_tokens > 0 && accepted_tokens <= 4) {
      const int32_t nv = std::max(1, arch_.n_visits);
      const int32_t kv_dim = arch_.n_kv_heads * arch_.head_dim;
      const int32_t D = arch_.hidden;
      const int32_t acc_idx = accepted_tokens - 1;
      auto dev_commit = [&](hip_arena::UmaSlice& live, const hip_arena::UmaSlice& tr, int32_t ch) {
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_shortconv_commit_trace,
            dim3(static_cast<uint32_t>((ch + 255) / 256), static_cast<uint32_t>(nv)),
            dim3(256), 0, hip_stream_,
            static_cast<uint16_t*>(live.dev_ptr),
            static_cast<const uint16_t*>(tr.dev_ptr),
            slot, nv, acc_idx, ch);
      };
      dev_commit(dev_kv_.sconv_k_live, dev_kv_.sconv_k_trace, kv_dim);
      dev_commit(dev_kv_.sconv_v_live, dev_kv_.sconv_v_trace, kv_dim);
      dev_commit(dev_kv_.sconv_pa_live, dev_kv_.sconv_pa_trace, D);
      dev_commit(dev_kv_.sconv_pf_live, dev_kv_.sconv_pf_trace, D);
    }
#endif
    const int32_t committed_len = pre.snap_seq_len + accepted_tokens;
    if (slot >= 0 && static_cast<size_t>(slot) < dspark_slots_.size()) {
      dspark_slots_[static_cast<size_t>(slot)].ctx_len =
          std::min(dspark_slots_[static_cast<size_t>(slot)].ctx_len, committed_len);
    }
    return true;
  }

  bool rollback_slot(int32_t slot, int32_t target_seq_len, std::string& err) override {
    if (!kv_mgr_) {
      err = "VellumHipEngine::rollback_slot: model not loaded";
      return false;
    }
    const VellumSlotState pre = kv_mgr_->slot_state(slot);
    if (pre.has_snapshot && target_seq_len == pre.snap_seq_len) {
      return commit_slot(slot, 0, err);
    }
    if (!kv_mgr_->rollback_slot(slot, target_seq_len, err)) return false;
    if (slot >= 0 && static_cast<size_t>(slot) < dspark_slots_.size()) {
      dspark_slots_[static_cast<size_t>(slot)].ctx_len =
          std::min(dspark_slots_[static_cast<size_t>(slot)].ctx_len, target_seq_len);
    }
    return true;
  }

  bool forward_mixed_frame(
      const VellumMixedFrame& frame,
      VellumForwardOutput& out,
      std::string& err) override {
    if (!model_loaded_ || !kv_mgr_) {
      err = "VellumHipEngine::forward_mixed_frame: model not loaded";
      return false;
    }
    if (!frame.validate(opts_.max_slots)) {
      err = "VellumHipEngine::forward_mixed_frame: invalid VellumMixedFrame";
      return false;
    }
    const int32_t logit_rows = frame.total_logit_rows();
    const size_t need_logits =
        static_cast<size_t>(logit_rows) * static_cast<size_t>(arch_.vocab_size);
    if (out.logits.size() < need_logits) {
      err = "VellumHipEngine::forward_mixed_frame: output logits buffer too small";
      return false;
    }

    // Validate slot positions and ensure global KV capacity for every owner span.
    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      const auto& d = frame.decode[static_cast<size_t>(i)];
      const auto st = kv_mgr_->slot_state(d.slot);
      if (!st.allocated) {
        err = "VellumHipEngine::forward_mixed_frame: decode slot not allocated";
        return false;
      }
      const int32_t expected_pos = d.speculative_verify ? st.snap_seq_len : st.seq_len;
      if (d.speculative_verify && !st.has_snapshot) {
        err = "VellumHipEngine::forward_mixed_frame: verify span requires active snapshot";
        return false;
      }
      if (d.first_pos != expected_pos) {
        err = "VellumHipEngine::forward_mixed_frame: decode first_pos mismatch";
        return false;
      }
      if (!kv_mgr_->ensure_global_capacity(d.slot, d.first_pos + d.n_rows, err)) return false;
    }
    for (int32_t i = 0; i < frame.prefill_owners; ++i) {
      const auto& p = frame.prefill[static_cast<size_t>(i)];
      const auto st = kv_mgr_->slot_state(p.slot);
      if (!st.allocated || st.seq_len != p.first_pos) {
        err = "VellumHipEngine::forward_mixed_frame: prefill slot/pos mismatch";
        return false;
      }
      if (!kv_mgr_->ensure_global_capacity(p.slot, p.first_pos + p.n_rows, err)) return false;
    }

    if (synthetic_model_.has_value()) {
      if (frame.prefill_owners == 0 && frame.decode_owners > 0) {
        const hip_arena::VellumGraphKey gkey{
            static_cast<uint8_t>(frame.decode_owners),
            static_cast<uint8_t>(frame.decode[0].n_rows),
            hip_arena::VellumGraphMode::Greedy,
            0xF0u,
        };
        auto hit = forward_graph_cache_.lookup(gkey, kv_mgr_->ptr_gen());
        out.graph_replayed = hit.has_value();
        if (!hit.has_value()) {
          forward_graph_cache_.insert(
              gkey, reinterpret_cast<void*>(++next_graph_id_), kv_mgr_->ptr_gen());
        }
      } else {
        out.graph_replayed = false;
      }
      return run_synthetic_mixed_frame(*synthetic_model_, frame, out, err);
    }

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    if (hip_device_active_ && dev_model_.uploaded) {
      return run_hip_mixed_frame(frame, out, err);
    }
#endif

    err = "VellumHipEngine::forward_mixed_frame: GGUF forward requires an active AMD HIP device";
    return false;
  }

  bool dspark_draft_many(
      const VellumDSparkBatchRequest& req,
      VellumDSparkBatchResult& out,
      std::string& err) override {
    if (!dspark_loaded_) {
      err = "VellumHipEngine::dspark_draft_many: DSpark drafter not loaded";
      return false;
    }
    if (synthetic_dspark_.has_value()) {
      return dspark_runner_.dspark_draft_many(*synthetic_dspark_, dspark_slots_, req, out, err);
    }
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    if (hip_device_active_ && dev_dspark_.uploaded) {
      return run_hip_dspark_draft_many(req, out, err);
    }
#endif
    err = "VellumHipEngine::dspark_draft_many: GGUF DSpark requires an active AMD HIP device";
    return false;
  }

  void invalidate_graphs() noexcept override {
    forward_graph_cache_.invalidate_all();
    dspark_runner_.set_ptr_gen(dspark_runner_.ptr_gen() + 1u);
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    hip_fwd_graph_cache_.invalidate_all();
    hip_dspark_graph_cache_.invalidate_all();
#endif
  }

  bool synchronize(std::string& err) override {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    if (hip_device_active_) {
      const hipError_t e = hip_stream_ ? hipStreamSynchronize(hip_stream_) : hipDeviceSynchronize();
      if (e != hipSuccess) {
        err = std::string("VellumHipEngine::synchronize: ") + hipGetErrorString(e);
        return false;
      }
    }
#else
    (void)err;
#endif
    return true;
  }

  [[nodiscard]] const hip_arena::VellumGraphCacheStats& dspark_graph_stats() const noexcept {
    return dspark_runner_.graph_stats();
  }
  [[nodiscard]] const hip_arena::VellumGraphCacheStats& forward_graph_stats() const noexcept {
    return forward_graph_cache_.stats();
  }

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  static void verify_hip_kernel_symbols_linked() noexcept {
    (void)&hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm;
    (void)&hip_gemm_moe::hip_kernels::k_vellum_bf16_kv_coissue_wmma;
    (void)&hip_gemm_moe::hip_kernels::k_vellum_bf16_gemv;
    (void)&hip_gemm_moe::hip_kernels::k_vellum_q8_0_gemv;
    (void)&hip_gemm_moe::hip_kernels::k_vellum_router_top8_sigmoid_bias;
    (void)&hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ;
    (void)&hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2;
    (void)&hip_gemm_moe::hip_kernels::k_vellum_moe_weighted_reduce;
    (void)&hip_ops::k_rmsnorm_f32;
    (void)&hip_ops::k_shortconv4_prefill_multi_f32;
    (void)&hip_ops::k_shortconv4_decode_verify_f32;
    (void)&hip_ops::k_qrkv_norm_clip_store_paged_f32;
    (void)&hip_ops::k_relpos_bias_proj_f32;
    (void)&hip_ops::k_final_rmsnorm_gather_f32;
    (void)&hip_ops::k_unembed_softcap_f32;
    (void)&hip_ops::k_unembed_softcap_q8_0;
    (void)&hip_attn::k_flash_attn_swa_wave32_f32;
    (void)&hip_attn::k_flash_attn_global_split_part_wave32_f32;
    (void)&hip_attn::k_flash_attn_global_split_reduce_wave32_f32;
    (void)&hip_attn::k_flash_attn_prefill_wmma_tile16_f16;
    (void)&hip_dspark::hip_kernels::k_dspark_scatter_ctx_bf16;
    (void)&hip_dspark::hip_kernels::k_embed_interleave_masks_multi;
    (void)&hip_dspark::hip_kernels::k_dspark_split_qkv_norm_rope_multi;
    (void)&hip_dspark::hip_kernels::k_dspark_pair_attn_multi<8>;
    (void)&hip_dspark::hip_kernels::k_dspark_pair_attn_reduce<8>;
    (void)&hip_dspark::hip_kernels::k_dspark_unembed_screen_multi<8>;
    (void)&hip_dspark::hip_kernels::k_dspark_cand_rescore_multi;
  }
#endif

 private:
  struct VisitEntry {
    int32_t visit_idx = 0;
    int32_t phys_layer = 0;
    bool is_swa = true;
    int32_t pool_visit_idx = 0;
    int32_t loop_pass = 0;
    bool is_loop = false;
  };

  struct DeviceLayerWeights {
    bool is_swa = true;
    bool has_loop_ctrl = false;
    VellumQuantFormat gu_fmt = VellumQuantFormat::IQ3_S;
    VellumQuantFormat dn_fmt = VellumQuantFormat::IQ2_S;
    VellumQuantFormat dense_fmt = VellumQuantFormat::BF16;
    hip_arena::UmaSlice attn_norm{};
    hip_arena::UmaSlice attn_q_inp_norm{};
    hip_arena::UmaSlice attn_k_inp_norm{};
    hip_arena::UmaSlice attn_v_inp_norm{};
    hip_arena::UmaSlice attn_res_query{};
    hip_arena::UmaSlice ffn_res_query{};
    hip_arena::UmaSlice w_q{};
    hip_arena::UmaSlice w_k{};
    hip_arena::UmaSlice w_v{};
    hip_arena::UmaSlice w_gate{};
    hip_arena::UmaSlice w_o{};
    hip_arena::UmaSlice w_rel{};
    hip_arena::UmaSlice rel_bias{};
    hip_arena::UmaSlice q_clip{};
    hip_arena::UmaSlice rel_clip{};
    hip_arena::UmaSlice sink_proj{};      // BF16 [H, D] linear projection
    hip_arena::UmaSlice k_conv{};
    hip_arena::UmaSlice v_conv{};
    hip_arena::UmaSlice k_conv_proj{};    // Global BF16 [KV*4, D]
    hip_arena::UmaSlice v_conv_proj{};    // Global BF16 [KV*4, D]
    hip_arena::UmaSlice post_attn_conv{};
    hip_arena::UmaSlice ffn_norm{};
    hip_arena::UmaSlice w_router{};
    hip_arena::UmaSlice router_bias{};
    hip_arena::UmaSlice gu_exps{};
    size_t gu_expert_stride = 0;
    hip_arena::UmaSlice dn_exps{};
    size_t dn_expert_stride = 0;
    hip_arena::UmaSlice post_ffn_conv{};
    // Loop controller weights (phys layers 6..17)
    hip_arena::UmaSlice loop_msg_query{};  // F32 [4, D]
    hip_arena::UmaSlice loop_q_down{}, loop_q_forget{}, loop_q_gain{};
    hip_arena::UmaSlice loop_k_down{}, loop_k_forget{}, loop_k_gain{};
    hip_arena::UmaSlice loop_v_down{}, loop_v_forget{}, loop_v_gain{};
    hip_arena::UmaSlice loop_ffn_down{}, loop_ffn_forget{}, loop_ffn_gain{};
  };

  struct DeviceModelWeights {
    bool uploaded = false;
    VellumQuantFormat embd_fmt = VellumQuantFormat::BF16;
    VellumQuantFormat output_fmt = VellumQuantFormat::Q8_0;
    int32_t attn_res_block_size = 6;
    int32_t loop_gate_rank = 64;
    hip_arena::UmaSlice token_embd{};
    hip_arena::UmaSlice token_embd_norm{};
    hip_arena::UmaSlice output_res_query{};
    hip_arena::UmaSlice output_norm{};
    hip_arena::UmaSlice output_weight{};
    std::vector<DeviceLayerWeights> layers{};
  };

  struct DeviceDSparkLayerWeights {
    bool is_swa = true;
    hip_arena::UmaSlice attn_norm{};
    hip_arena::UmaSlice w_qkv{};
    hip_arena::UmaSlice w_o{};
    hip_arena::UmaSlice ffn_norm{};
    hip_arena::UmaSlice w_gate{};
    hip_arena::UmaSlice w_up{};
    hip_arena::UmaSlice w_down{};
    hip_arena::UmaSlice q_norm{};
    hip_arena::UmaSlice k_norm{};
  };

  struct DeviceDSparkWeights {
    bool uploaded = false;
    hip_arena::UmaSlice output_norm{};
    hip_arena::UmaSlice mask_embd{};
    hip_arena::UmaSlice ctx_fc{};
    hip_arena::UmaSlice markov_in{};
    hip_arena::UmaSlice markov_out{};
    std::array<DeviceDSparkLayerWeights, hip_dspark::kDSparkLayers> layers{};
  };

  struct DeviceKvState {
    bool allocated = false;
    uint64_t synced_ptr_gen = 0;
    int32_t max_glob_pages_per_slot = 0;
    hip_arena::UmaSlice swa_pool_k{};
    hip_arena::UmaSlice swa_pool_v{};
    hip_arena::UmaSlice glob_pool_k{};
    hip_arena::UmaSlice glob_pool_v{};
    std::vector<hip_arena::UmaSlice> swa_pt{};
    std::vector<hip_arena::UmaSlice> glob_pt{};
    hip_arena::UmaSlice sconv_k_live{};
    hip_arena::UmaSlice sconv_k_trace{};
    hip_arena::UmaSlice sconv_v_live{};
    hip_arena::UmaSlice sconv_v_trace{};
    hip_arena::UmaSlice sconv_pa_live{};
    hip_arena::UmaSlice sconv_pa_trace{};
    hip_arena::UmaSlice sconv_pf_live{};
    hip_arena::UmaSlice sconv_pf_trace{};
    std::array<hip_arena::UmaSlice, hip_dspark::kDSparkLayers> ds_k_ptrs{};
    std::array<hip_arena::UmaSlice, hip_dspark::kDSparkLayers> ds_v_ptrs{};
    std::array<std::vector<hip_arena::UmaSlice>, hip_dspark::kDSparkLayers> ds_slot_k{};
    std::array<std::vector<hip_arena::UmaSlice>, hip_dspark::kDSparkLayers> ds_slot_v{};
  };

  struct DeviceScratchState {
    int32_t cap_rows = 0;
    int32_t cap_logit_rows = 0;
    hip_arena::UmaSlice tokens{};
    hip_arena::UmaSlice row_meta{};
    hip_arena::UmaSlice attn_rows{};
    hip_arena::UmaSlice want_rows{};
    hip_arena::UmaSlice dec_spans{};
    hip_arena::UmaSlice pf_spans{};
    hip_arena::UmaSlice hidden{};
    hip_arena::UmaSlice prelude_hidden{};
    hip_arena::UmaSlice normed_cur{};
    hip_arena::UmaSlice norm{};
    hip_arena::UmaSlice norm_k{};
    hip_arena::UmaSlice norm_v{};
    hip_arena::UmaSlice attnres_out{};      // [3, M, D]
    hip_arena::UmaSlice msg_out{};          // [4, M, D]
    hip_arena::UmaSlice ctrl_tmp{};         // [3, M, D]
    std::array<hip_arena::UmaSlice, 6> attnres_blocks{};  // completed unit-norm blocks
    std::array<hip_arena::UmaSlice, 2> loop_bank{};       // previous-pass core bank
    hip_arena::UmaSlice k_dyn_w{};          // [M, KV * 4]
    hip_arena::UmaSlice v_dyn_w{};          // [M, KV * 4]
    hip_arena::UmaSlice act_bf16{};
    hip_arena::UmaSlice q_raw{};
    hip_arena::UmaSlice k_raw{};
    hip_arena::UmaSlice v_raw{};
    hip_arena::UmaSlice k_conv{};
    hip_arena::UmaSlice v_conv{};
    hip_arena::UmaSlice q_norm{};
    hip_arena::UmaSlice r_raw{};
    hip_arena::UmaSlice r_clip{};
    hip_arena::UmaSlice rel_bias{};
    hip_arena::UmaSlice gate{};
    hip_arena::UmaSlice sink{};
    hip_arena::UmaSlice attn_out{};
    hip_arena::UmaSlice o_proj{};
    hip_arena::UmaSlice post_conv{};
    hip_arena::UmaSlice router_logits{};
    hip_arena::UmaSlice topk_ids{};
    hip_arena::UmaSlice topk_weights{};
    hip_arena::UmaSlice expert_offsets{};
    hip_arena::UmaSlice bucket_tok{};
    hip_arena::UmaSlice bucket_slot{};
    hip_arena::UmaSlice tickets{};
    hip_arena::UmaSlice num_tickets{};
    hip_arena::UmaSlice moe_mid{};
    hip_arena::UmaSlice moe_slot_out{};
    hip_arena::UmaSlice moe_out{};
    hip_arena::UmaSlice split_m{};
    hip_arena::UmaSlice split_l{};
    hip_arena::UmaSlice split_o{};
    hip_arena::UmaSlice final_norm{};
    hip_arena::UmaSlice logits{};
    // DSpark batch scratch
    hip_arena::UmaSlice ds_slots{};
    hip_arena::UmaSlice ds_anchor_toks{};
    hip_arena::UmaSlice ds_anchor_pos{};
    hip_arena::UmaSlice ds_temps{};
    hip_arena::UmaSlice ds_uniforms{};
    hip_arena::UmaSlice ds_x{};
    hip_arena::UmaSlice ds_x_bf16{};
    hip_arena::UmaSlice ds_qkv{};
    hip_arena::UmaSlice ds_q{};
    hip_arena::UmaSlice ds_k{};
    hip_arena::UmaSlice ds_v{};
    hip_arena::UmaSlice ds_part_m{};
    hip_arena::UmaSlice ds_part_l{};
    hip_arena::UmaSlice ds_part_o{};
    hip_arena::UmaSlice ds_attn{};
    hip_arena::UmaSlice ds_proj{};
    hip_arena::UmaSlice ds_gate{};
    hip_arena::UmaSlice ds_up{};
    hip_arena::UmaSlice ds_mid{};
    hip_arena::UmaSlice ds_scr_logits{};
    hip_arena::UmaSlice ds_cand_ids{};
    hip_arena::UmaSlice ds_cand_base{};
    hip_arena::UmaSlice ds_cand_out{};
    hip_arena::UmaSlice ds_corr{};
    hip_arena::UmaSlice ds_out_tokens{};
  };

  bool copy_bytes_to_slice(
      const void* src, size_t bytes, hip_arena::UmaSlice& dst, std::string& err) {
    auto sl = uma_arena_->allocate(bytes);
    if (!sl.has_value()) {
      err = "VellumHipEngine: UMA slab allocation failed (" + std::to_string(bytes) + " bytes)";
      return false;
    }
    if (sl->host_ptr) {
      std::memcpy(sl->host_ptr, src, bytes);
    } else {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
      const hipError_t e = hipMemcpy(sl->dev_ptr, src, bytes, hipMemcpyHostToDevice);
      if (e != hipSuccess) {
        err = std::string("VellumHipEngine: hipMemcpy H2D failed: ") + hipGetErrorString(e);
        return false;
      }
#else
      err = "VellumHipEngine: non-host-mapped slice unavailable in host mode";
      return false;
#endif
    }
    dst = *sl;
    upload_stats_.tensors_uploaded += 1;
    upload_stats_.bytes_uploaded += bytes;
    return true;
  }

  static size_t tensor_elem_count(const GgufTensorView& tv) noexcept {
    if (!tv.valid() || tv.n_dims == 0) return 0;
    size_t n = 1;
    for (uint32_t d = 0; d < tv.n_dims && d < 4; ++d) {
      n *= static_cast<size_t>(tv.ne[d]);
    }
    return n;
  }

  bool decode_tensor_to_f32(
      const GgufTensorView& tv, std::vector<float>& out, std::string& err) const {
    const size_t total = tensor_elem_count(tv);
    out.assign(total, 0.0f);
    if (total == 0) return true;
    const size_t cols = static_cast<size_t>(tv.ne[0]);
    const size_t rows = total / std::max<size_t>(1, cols);
    const size_t row_bytes = quant_row_bytes(tv.format, cols);
    if (row_bytes == 0 || row_bytes * rows > tv.n_bytes) {
      err = "VellumHipEngine: invalid tensor byte layout: " + tv.name;
      return false;
    }
    for (size_t r = 0; r < rows; ++r) {
      if (!hip_gemm_moe::host_decode_quant_row(
              tv.format, tv.data + r * row_bytes, out.data() + r * cols, cols, iq2s_cb_, iq3s_cb_)) {
        err = "VellumHipEngine: failed decoding tensor: " + tv.name;
        return false;
      }
    }
    return true;
  }

  bool upload_tensor_raw(
      const GgufTensorView& tv, hip_arena::UmaSlice& dst, std::string& err) {
    return copy_bytes_to_slice(tv.data, tv.n_bytes, dst, err);
  }

  bool upload_tensor_as_f32(
      const GgufTensorView& tv, hip_arena::UmaSlice& dst, std::string& err) {
    if (tv.format == VellumQuantFormat::F32) {
      return upload_tensor_raw(tv, dst, err);
    }
    std::vector<float> tmp;
    if (!decode_tensor_to_f32(tv, tmp, err)) return false;
    return copy_bytes_to_slice(tmp.data(), tmp.size() * sizeof(float), dst, err);
  }

  bool upload_tensor_as_bf16(
      const GgufTensorView& tv, hip_arena::UmaSlice& dst, std::string& err) {
    if (tv.format == VellumQuantFormat::BF16) {
      return upload_tensor_raw(tv, dst, err);
    }
    std::vector<float> f32;
    if (!decode_tensor_to_f32(tv, f32, err)) return false;
    std::vector<uint16_t> bf16(f32.size());
    for (size_t i = 0; i < f32.size(); ++i) bf16[i] = quant::f32_to_bf16(f32[i]);
    return copy_bytes_to_slice(bf16.data(), bf16.size() * sizeof(uint16_t), dst, err);
  }

  bool upload_codebooks_to_arena(std::string& err) {
    if (dev_iq2s_cb_.valid && dev_iq3s_cb_.valid) return true;
    const size_t b2 = iq2s_cb_.size_bytes();
    const size_t b3 = iq3s_cb_.size_bytes();
    if (!copy_bytes_to_slice(iq2s_cb_.data(), b2, dev_iq2s_cb_, err)) return false;
    if (!copy_bytes_to_slice(iq3s_cb_.data(), b3, dev_iq3s_cb_, err)) return false;
    upload_stats_.codebook_bytes = b2 + b3;
    return true;
  }

  bool upload_gguf_model_to_arena(const VellumModelWeights& m, std::string& err) {
    if (!hip_device_active_) {
      // In CPU-only host mode, keep zero-copy mmap pointers in gguf_model_ without
      // duplicating 10+ GiB into host RAM.
      return true;
    }
    if (!upload_codebooks_to_arena(err)) return false;

    dev_model_ = {};
    dev_model_.attn_res_block_size = static_cast<int32_t>(m.config.attn_res_block_size);
    dev_model_.loop_gate_rank = static_cast<int32_t>(m.config.loop_gate_rank);
    dev_model_.embd_fmt = m.token_embd.format;
    if (m.token_embd.format == VellumQuantFormat::Q8_0) {
      if (!upload_tensor_raw(m.token_embd, dev_model_.token_embd, err)) return false;
    } else {
      dev_model_.embd_fmt = VellumQuantFormat::BF16;
      if (!upload_tensor_as_bf16(m.token_embd, dev_model_.token_embd, err)) return false;
    }
    if (!upload_tensor_as_f32(m.token_embd_norm, dev_model_.token_embd_norm, err)) return false;
    if (!upload_tensor_as_f32(m.output_res_query, dev_model_.output_res_query, err)) return false;
    if (!upload_tensor_as_f32(m.output_norm, dev_model_.output_norm, err)) return false;
    dev_model_.output_fmt = m.output.format;
    if (m.output.format == VellumQuantFormat::Q8_0 ||
        m.output.format == VellumQuantFormat::BF16 ||
        m.output.format == VellumQuantFormat::F32) {
      if (!upload_tensor_raw(m.output, dev_model_.output_weight, err)) return false;
    } else {
      dev_model_.output_fmt = VellumQuantFormat::BF16;
      if (!upload_tensor_as_bf16(m.output, dev_model_.output_weight, err)) return false;
    }

    dev_model_.layers.resize(m.layers.size());
    for (size_t i = 0; i < m.layers.size(); ++i) {
      const auto& src = m.layers[i];
      auto& dst = dev_model_.layers[i];
      dst.is_swa = src.is_swa;
      dst.gu_fmt = src.ffn_gate_up_exps.format;
      dst.dn_fmt = src.ffn_down_exps.format;
      dst.dense_fmt = VellumQuantFormat::BF16;

      if (src.attn_norm.has_value()) {
        if (!upload_tensor_as_f32(*src.attn_norm, dst.attn_norm, err)) return false;
      }
      if (src.attn_q_inp_norm.has_value()) {
        if (!upload_tensor_as_f32(*src.attn_q_inp_norm, dst.attn_q_inp_norm, err)) return false;
      }
      if (src.attn_k_inp_norm.has_value()) {
        if (!upload_tensor_as_f32(*src.attn_k_inp_norm, dst.attn_k_inp_norm, err)) return false;
      }
      if (src.attn_v_inp_norm.has_value()) {
        if (!upload_tensor_as_f32(*src.attn_v_inp_norm, dst.attn_v_inp_norm, err)) return false;
      }
      if (src.attn_res_query.has_value()) {
        if (!upload_tensor_as_f32(*src.attn_res_query, dst.attn_res_query, err)) return false;
      }
      if (!upload_tensor_as_f32(src.ffn_res_query, dst.ffn_res_query, err)) return false;
      if (!upload_tensor_as_bf16(src.attn_q, dst.w_q, err)) return false;
      if (!upload_tensor_as_bf16(src.attn_k, dst.w_k, err)) return false;
      if (!upload_tensor_as_bf16(src.attn_v, dst.w_v, err)) return false;
      if (!upload_tensor_as_bf16(src.attn_gate, dst.w_gate, err)) return false;
      if (!upload_tensor_as_bf16(src.attn_output, dst.w_o, err)) return false;
      if (!upload_tensor_as_bf16(src.attn_rel, dst.w_rel, err)) return false;
      if (!upload_tensor_as_f32(src.attn_rel_bias, dst.rel_bias, err)) return false;
      if (!upload_tensor_as_f32(src.attn_q_clip, dst.q_clip, err)) return false;
      if (!upload_tensor_as_f32(src.attn_rel_clip, dst.rel_clip, err)) return false;
      if (!upload_tensor_as_bf16(src.attn_sink_proj, dst.sink_proj, err)) return false;
      if (!upload_tensor_as_f32(src.attn_k_conv, dst.k_conv, err)) return false;
      if (!upload_tensor_as_f32(src.attn_v_conv, dst.v_conv, err)) return false;
      if (src.attn_k_conv_proj.has_value()) {
        if (!upload_tensor_as_bf16(*src.attn_k_conv_proj, dst.k_conv_proj, err)) return false;
      }
      if (src.attn_v_conv_proj.has_value()) {
        if (!upload_tensor_as_bf16(*src.attn_v_conv_proj, dst.v_conv_proj, err)) return false;
      }
      if (!upload_tensor_as_f32(src.attn_post_conv, dst.post_attn_conv, err)) return false;
      if (!upload_tensor_as_f32(src.ffn_norm, dst.ffn_norm, err)) return false;
      if (!upload_tensor_as_bf16(src.ffn_gate_inp, dst.w_router, err)) return false;
      if (!upload_tensor_as_f32(src.exp_probs_b, dst.router_bias, err)) return false;
      if (!upload_tensor_as_f32(src.ffn_post_conv, dst.post_ffn_conv, err)) return false;

      if (src.loop_ctrl.has_value()) {
        const auto& lc = *src.loop_ctrl;
        if (!upload_tensor_as_f32(lc.msg_query, dst.loop_msg_query, err) ||
            !upload_tensor_as_f32(lc.q_down, dst.loop_q_down, err) ||
            !upload_tensor_as_f32(lc.q_forget, dst.loop_q_forget, err) ||
            !upload_tensor_as_f32(lc.q_gain, dst.loop_q_gain, err) ||
            !upload_tensor_as_f32(lc.k_down, dst.loop_k_down, err) ||
            !upload_tensor_as_f32(lc.k_forget, dst.loop_k_forget, err) ||
            !upload_tensor_as_f32(lc.k_gain, dst.loop_k_gain, err) ||
            !upload_tensor_as_f32(lc.v_down, dst.loop_v_down, err) ||
            !upload_tensor_as_f32(lc.v_forget, dst.loop_v_forget, err) ||
            !upload_tensor_as_f32(lc.v_gain, dst.loop_v_gain, err) ||
            !upload_tensor_as_f32(lc.ffn_down, dst.loop_ffn_down, err) ||
            !upload_tensor_as_f32(lc.ffn_forget, dst.loop_ffn_forget, err) ||
            !upload_tensor_as_f32(lc.ffn_gain, dst.loop_ffn_gain, err)) {
          return false;
        }
        dst.has_loop_ctrl = true;
      }

      // Upload packed Mix-a IQ2_S / IQ3_S / MXFP4 expert slabs verbatim (zero dequantization!).
      if (!upload_tensor_raw(src.ffn_gate_up_exps, dst.gu_exps, err)) return false;
      if (!upload_tensor_raw(src.ffn_down_exps, dst.dn_exps, err)) return false;
      dst.gu_expert_stride =
          src.ffn_gate_up_exps.n_bytes / static_cast<size_t>(std::max(1, arch_.n_experts));
      dst.dn_expert_stride =
          src.ffn_down_exps.n_bytes / static_cast<size_t>(std::max(1, arch_.n_experts));
      upload_stats_.expert_slab_bytes +=
          src.ffn_gate_up_exps.n_bytes + src.ffn_down_exps.n_bytes;
    }

    dev_model_.uploaded = true;
    return true;
  }

  bool upload_gguf_dspark_to_arena(const VellumDSparkWeights& ds, std::string& err) {
    if (!hip_device_active_) return true;
    dev_dspark_ = {};
    if (!upload_tensor_as_f32(ds.output_norm, dev_dspark_.output_norm, err)) return false;
    if (!upload_tensor_as_f32(ds.mask_embd, dev_dspark_.mask_embd, err)) return false;
    if (!upload_tensor_as_bf16(ds.joint_proj_weight, dev_dspark_.ctx_fc, err)) return false;
    if (!upload_tensor_as_bf16(ds.markov_w1, dev_dspark_.markov_in, err)) return false;
    if (ds.dspark_hidden_out_weight.has_value()) {
      if (!upload_tensor_as_bf16(*ds.dspark_hidden_out_weight, dev_dspark_.markov_out, err)) {
        return false;
      }
    }
    const size_t nl = std::min<size_t>(ds.layers.size(), hip_dspark::kDSparkLayers);
    for (size_t l = 0; l < nl; ++l) {
      const auto& src = ds.layers[l];
      auto& dst = dev_dspark_.layers[l];
      dst.is_swa = src.is_swa;
      if (!upload_tensor_as_f32(src.attn_norm, dst.attn_norm, err)) return false;
      if (!upload_tensor_as_bf16(src.attn_output, dst.w_o, err)) return false;
      if (!upload_tensor_as_f32(src.ffn_norm, dst.ffn_norm, err)) return false;
      if (!upload_tensor_as_bf16(src.ffn_gate, dst.w_gate, err)) return false;
      if (!upload_tensor_as_bf16(src.ffn_up, dst.w_up, err)) return false;
      if (!upload_tensor_as_bf16(src.ffn_down, dst.w_down, err)) return false;
      if (!upload_tensor_as_f32(src.attn_q_norm, dst.q_norm, err)) return false;
      if (!upload_tensor_as_f32(src.attn_k_norm, dst.k_norm, err)) return false;

      // Concatenate Q, K, V BF16 rows into a single fused w_qkv slab for batched M=K*8 GEMM.
      std::vector<float> fq, fk, fv;
      if (!decode_tensor_to_f32(src.attn_q, fq, err) ||
          !decode_tensor_to_f32(src.attn_k, fk, err) ||
          !decode_tensor_to_f32(src.attn_v, fv, err)) {
        return false;
      }
      const size_t nq = fq.size();
      const size_t nk = fk.size();
      const size_t nv = fv.size();
      std::vector<uint16_t> qkv_bf16(nq + nk + nv);
      for (size_t i = 0; i < nq; ++i) qkv_bf16[i] = quant::f32_to_bf16(fq[i]);
      for (size_t i = 0; i < nk; ++i) qkv_bf16[nq + i] = quant::f32_to_bf16(fk[i]);
      for (size_t i = 0; i < nv; ++i) qkv_bf16[nq + nk + i] = quant::f32_to_bf16(fv[i]);
      if (!copy_bytes_to_slice(
              qkv_bf16.data(), qkv_bf16.size() * sizeof(uint16_t), dst.w_qkv, err)) {
        return false;
      }
    }
    dev_dspark_.uploaded = true;
    upload_stats_.dspark_uploaded = true;
    return true;
  }

  void rebuild_visit_table_from_arch() {
    visits_.clear();
    n_swa_visits_ = 0;
    n_global_visits_ = 0;
    if (arch_.n_visits == hip_ops::kInklingTotalVisits) {
      const auto sched = hip_ops::make_inkling2_visit_schedule();
      for (const auto& s : sched) {
        const bool is_swa = !s.is_global;
        const int32_t p_idx = is_swa ? n_swa_visits_++ : n_global_visits_++;
        visits_.push_back(VisitEntry{s.visit, s.phys_layer, is_swa, p_idx, s.loop_pass, s.is_loop});
      }
      return;
    }
    for (int32_t v = 0; v < arch_.n_visits; ++v) {
      const int32_t phys = v % arch_.n_phys_layers;
      const bool is_swa = ((phys + 1) % 6) != 0;
      const int32_t p_idx = is_swa ? n_swa_visits_++ : n_global_visits_++;
      visits_.push_back(VisitEntry{v, phys, is_swa, p_idx, 0, false});
    }
  }

  void rebuild_visit_table_from_synthetic(const VellumSyntheticModelSpec& spec) {
    visits_.clear();
    n_swa_visits_ = 0;
    n_global_visits_ = 0;
    const int32_t nv = spec.visit_to_phys.empty()
                           ? static_cast<int32_t>(spec.layers.size())
                           : static_cast<int32_t>(spec.visit_to_phys.size());
    arch_.n_visits = nv;
    arch_.n_phys_layers = static_cast<int32_t>(spec.layers.size());
    for (int32_t v = 0; v < nv; ++v) {
      const int32_t phys =
          spec.visit_to_phys.empty() ? v : spec.visit_to_phys[static_cast<size_t>(v)];
      const bool is_swa = spec.layers[static_cast<size_t>(phys)].is_swa;
      const int32_t p_idx = is_swa ? n_swa_visits_++ : n_global_visits_++;
      visits_.push_back(VisitEntry{v, phys, is_swa, p_idx, 0, false});
    }
  }

  bool init_runtime_pools(bool data_backed, std::string& err) {
    hip_arena::PagedKvConfig kv_cfg{};
    kv_cfg.max_slots = opts_.max_slots;
    kv_cfg.n_swa_visits = std::max(1, n_swa_visits_);
    kv_cfg.n_global_visits = std::max(1, n_global_visits_);
    kv_cfg.swa_ring_tokens = arch_.swa_ring;
    kv_cfg.page_tokens = opts_.kv_page_tokens;
    kv_cfg.n_kv_heads = arch_.n_kv_heads;
    kv_cfg.head_dim = arch_.head_dim;
    kv_cfg.max_global_ctx = opts_.max_ctx_per_slot;
    const uint32_t swa_pages_each = static_cast<uint32_t>(kv_cfg.swa_pages_per_slot());
    kv_cfg.swa_pool_pages =
        static_cast<uint32_t>(kv_cfg.max_slots) * static_cast<uint32_t>(kv_cfg.n_swa_visits) *
        swa_pages_each;
    const uint32_t max_g_pages_per_slot =
        static_cast<uint32_t>((std::min(opts_.max_ctx_per_slot, data_backed ? 4096 : 65536) +
                               kv_cfg.page_tokens - 1) / kv_cfg.page_tokens);
    kv_cfg.global_pool_pages =
        static_cast<uint32_t>(kv_cfg.max_slots) * static_cast<uint32_t>(kv_cfg.n_global_visits) *
        std::max<uint32_t>(max_g_pages_per_slot, 8u);
    kv_cfg.allocate_data_backing = data_backed;
    kv_mgr_ = std::make_unique<hip_arena::VellumPagedKvManager>(kv_cfg);

    const int32_t nv = std::max(1, arch_.n_visits);
    const int32_t kv_dim = arch_.n_kv_heads * arch_.head_dim;
    const int32_t D = arch_.hidden;
    sconv_k_ = std::make_unique<hip_arena::VellumShortConvHistoryPool>(opts_.max_slots, nv, kv_dim);
    sconv_v_ = std::make_unique<hip_arena::VellumShortConvHistoryPool>(opts_.max_slots, nv, kv_dim);
    sconv_post_attn_ =
        std::make_unique<hip_arena::VellumShortConvHistoryPool>(opts_.max_slots, nv, D);
    sconv_post_ffn_ =
        std::make_unique<hip_arena::VellumShortConvHistoryPool>(opts_.max_slots, nv, D);
    trace_k_ = std::make_unique<hip_ops::ShortConvVisitTrace>(opts_.max_slots, nv, kv_dim);
    trace_v_ = std::make_unique<hip_ops::ShortConvVisitTrace>(opts_.max_slots, nv, kv_dim);
    trace_post_attn_ = std::make_unique<hip_ops::ShortConvVisitTrace>(opts_.max_slots, nv, D);
    trace_post_ffn_ = std::make_unique<hip_ops::ShortConvVisitTrace>(opts_.max_slots, nv, D);
    (void)err;
    return true;
  }

  void init_dspark_slots(int32_t max_ctx_tokens) {
    dspark_slots_.resize(static_cast<size_t>(opts_.max_slots));
    const int32_t kv_dim = dspark_arch_.n_kv_heads * dspark_arch_.head_dim;
    for (auto& sl : dspark_slots_) {
      sl.allocate(max_ctx_tokens, kv_dim, dspark_arch_.markov_rank);
    }
    sync_ptr_gen();
  }

  void wipe_slot_auxiliary(int32_t slot) noexcept {
    if (sconv_k_) sconv_k_->wipe_slot(slot);
    if (sconv_v_) sconv_v_->wipe_slot(slot);
    if (sconv_post_attn_) sconv_post_attn_->wipe_slot(slot);
    if (sconv_post_ffn_) sconv_post_ffn_->wipe_slot(slot);
    if (slot >= 0 && static_cast<size_t>(slot) < dspark_slots_.size()) {
      dspark_slots_[static_cast<size_t>(slot)].reset();
    }
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    if (hip_device_active_ && dev_kv_.allocated && slot >= 0 && slot < opts_.max_slots) {
      const int32_t nv = std::max(1, arch_.n_visits);
      const int32_t kv_dim = arch_.n_kv_heads * arch_.head_dim;
      const int32_t D = arch_.hidden;
      auto dev_zero = [&](hip_arena::UmaSlice& live, int32_t ch) {
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_zero_slot_sconv_f32,
            dim3(static_cast<uint32_t>((ch + 255) / 256), static_cast<uint32_t>(nv)),
            dim3(256), 0, hip_stream_,
            static_cast<uint16_t*>(live.dev_ptr), slot, nv, ch);
      };
      dev_zero(dev_kv_.sconv_k_live, kv_dim);
      dev_zero(dev_kv_.sconv_v_live, kv_dim);
      dev_zero(dev_kv_.sconv_pa_live, D);
      dev_zero(dev_kv_.sconv_pf_live, D);
    }
#endif
  }

  void sync_ptr_gen() noexcept {
    if (kv_mgr_) dspark_runner_.set_ptr_gen(kv_mgr_->ptr_gen());
  }

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  bool alloc_device_slice(size_t bytes, hip_arena::UmaSlice& dst, std::string& err) {
    if (dst.valid) uma_arena_->free(dst);
    auto sl = uma_arena_->allocate(std::max<size_t>(bytes, 256u));
    if (!sl.has_value()) {
      err = "VellumHipEngine: device scratch UMA allocation failed";
      return false;
    }
    dst = *sl;
    return true;
  }

  bool ensure_device_kv_and_scratch(int32_t M, int32_t logit_rows, std::string& err) {
    const int32_t D = arch_.hidden;
    const int32_t H = arch_.n_q_heads;
    const int32_t KV = arch_.n_kv_heads;
    const int32_t hd = arch_.head_dim;
    const int32_t q_dim = H * hd;
    const int32_t kv_dim = KV * hd;
    const int32_t nv = std::max(1, arch_.n_visits);

    if (!dev_kv_.allocated) {
      const int32_t swa_pages_each = arch_.swa_ring / opts_.kv_page_tokens;
      const size_t page_bytes =
          static_cast<size_t>(opts_.kv_page_tokens) * static_cast<size_t>(kv_dim) * sizeof(uint16_t);
      const size_t swa_pages =
          static_cast<size_t>(opts_.max_slots) * static_cast<size_t>(std::max(1, n_swa_visits_)) *
          static_cast<size_t>(swa_pages_each);
      const int32_t glob_pages_per_slot =
          std::max(64, std::min(opts_.max_ctx_per_slot, 65536) / opts_.kv_page_tokens);
      const size_t glob_pages =
          static_cast<size_t>(opts_.max_slots) * static_cast<size_t>(std::max(1, n_global_visits_)) *
          static_cast<size_t>(glob_pages_per_slot);
      dev_kv_.max_glob_pages_per_slot = glob_pages_per_slot;

      if (!alloc_device_slice(swa_pages * page_bytes, dev_kv_.swa_pool_k, err) ||
          !alloc_device_slice(swa_pages * page_bytes, dev_kv_.swa_pool_v, err) ||
          !alloc_device_slice(glob_pages * page_bytes, dev_kv_.glob_pool_k, err) ||
          !alloc_device_slice(glob_pages * page_bytes, dev_kv_.glob_pool_v, err)) {
        return false;
      }
      dev_kv_.swa_pt.resize(static_cast<size_t>(std::max(1, n_swa_visits_)));
      for (auto& pt : dev_kv_.swa_pt) {
        if (!alloc_device_slice(
                static_cast<size_t>(opts_.max_slots) * static_cast<size_t>(swa_pages_each) *
                    sizeof(int32_t),
                pt, err)) {
          return false;
        }
      }
      dev_kv_.glob_pt.resize(static_cast<size_t>(std::max(1, n_global_visits_)));
      for (auto& pt : dev_kv_.glob_pt) {
        if (!alloc_device_slice(
                static_cast<size_t>(opts_.max_slots) * static_cast<size_t>(glob_pages_per_slot) *
                    sizeof(int32_t),
                pt, err)) {
          return false;
        }
      }
      const size_t sc_kv_bytes =
          static_cast<size_t>(opts_.max_slots) * static_cast<size_t>(nv) * 3u *
          static_cast<size_t>(kv_dim) * sizeof(uint16_t);
      const size_t sc_d_bytes =
          static_cast<size_t>(opts_.max_slots) * static_cast<size_t>(nv) * 3u *
          static_cast<size_t>(D) * sizeof(uint16_t);
      if (!alloc_device_slice(sc_kv_bytes, dev_kv_.sconv_k_live, err) ||
          !alloc_device_slice(sc_kv_bytes * 4u, dev_kv_.sconv_k_trace, err) ||
          !alloc_device_slice(sc_kv_bytes, dev_kv_.sconv_v_live, err) ||
          !alloc_device_slice(sc_kv_bytes * 4u, dev_kv_.sconv_v_trace, err) ||
          !alloc_device_slice(sc_d_bytes, dev_kv_.sconv_pa_live, err) ||
          !alloc_device_slice(sc_d_bytes * 4u, dev_kv_.sconv_pa_trace, err) ||
          !alloc_device_slice(sc_d_bytes, dev_kv_.sconv_pf_live, err) ||
          !alloc_device_slice(sc_d_bytes * 4u, dev_kv_.sconv_pf_trace, err)) {
        return false;
      }
      (void)hipMemsetAsync(dev_kv_.sconv_k_live.dev_ptr, 0, sc_kv_bytes, hip_stream_);
      (void)hipMemsetAsync(dev_kv_.sconv_v_live.dev_ptr, 0, sc_kv_bytes, hip_stream_);
      (void)hipMemsetAsync(dev_kv_.sconv_pa_live.dev_ptr, 0, sc_d_bytes, hip_stream_);
      (void)hipMemsetAsync(dev_kv_.sconv_pf_live.dev_ptr, 0, sc_d_bytes, hip_stream_);
      dev_kv_.allocated = true;
    }

    // Sync host KV page tables -> device whenever kv_mgr_->ptr_gen() advances.
    if (dev_kv_.synced_ptr_gen != kv_mgr_->ptr_gen()) {
      const int32_t swa_pages_each = arch_.swa_ring / opts_.kv_page_tokens;
      std::vector<int32_t> pt_host;
      for (int32_t sv = 0; sv < std::max(1, n_swa_visits_); ++sv) {
        pt_host.assign(static_cast<size_t>(opts_.max_slots * swa_pages_each), -1);
        for (int32_t s = 0; s < opts_.max_slots; ++s) {
          for (int32_t p = 0; p < swa_pages_each; ++p) {
            pt_host[static_cast<size_t>(s * swa_pages_each + p)] =
                kv_mgr_->swa_physical_page(s, sv, p * opts_.kv_page_tokens);
          }
        }
        (void)hipMemcpyAsync(
            dev_kv_.swa_pt[static_cast<size_t>(sv)].dev_ptr, pt_host.data(),
            pt_host.size() * sizeof(int32_t), hipMemcpyHostToDevice, hip_stream_);
      }
      for (int32_t gv = 0; gv < std::max(1, n_global_visits_); ++gv) {
        pt_host.assign(
            static_cast<size_t>(opts_.max_slots * dev_kv_.max_glob_pages_per_slot), -1);
        for (int32_t s = 0; s < opts_.max_slots; ++s) {
          for (int32_t p = 0; p < dev_kv_.max_glob_pages_per_slot; ++p) {
            pt_host[static_cast<size_t>(s * dev_kv_.max_glob_pages_per_slot + p)] =
                kv_mgr_->global_physical_page(s, gv, p * opts_.kv_page_tokens);
          }
        }
        (void)hipMemcpyAsync(
            dev_kv_.glob_pt[static_cast<size_t>(gv)].dev_ptr, pt_host.data(),
            pt_host.size() * sizeof(int32_t), hipMemcpyHostToDevice, hip_stream_);
      }
      dev_kv_.synced_ptr_gen = kv_mgr_->ptr_gen();
    }

    if (M <= dev_scratch_.cap_rows && logit_rows <= dev_scratch_.cap_logit_rows) return true;
    const int32_t new_m = std::max(M, std::max(32, dev_scratch_.cap_rows));
    const int32_t new_l = std::max(logit_rows, std::max(32, dev_scratch_.cap_logit_rows));
    const size_t uM = static_cast<size_t>(new_m);
    const size_t uL = static_cast<size_t>(new_l);
    const size_t uMK = uM * static_cast<size_t>(arch_.top_k);
    constexpr size_t kGlobalSplits = 8u;

    if (!alloc_device_slice(uM * sizeof(int32_t), dev_scratch_.tokens, err) ||
        !alloc_device_slice(uM * sizeof(hip_ops::QrkvRowMeta), dev_scratch_.row_meta, err) ||
        !alloc_device_slice(uM * sizeof(hip_attn::AttentionRowDesc), dev_scratch_.attn_rows, err) ||
        !alloc_device_slice(uL * sizeof(int32_t), dev_scratch_.want_rows, err) ||
        !alloc_device_slice(kVellumMaxDecodeOwners * sizeof(hip_ops::ShortConvSpanDesc),
                            dev_scratch_.dec_spans, err) ||
        !alloc_device_slice(kVellumMaxPrefillOwners * sizeof(hip_ops::ShortConvSpanDesc),
                            dev_scratch_.pf_spans, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.hidden, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.prelude_hidden, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.normed_cur, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.norm, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.norm_k, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.norm_v, err) ||
        !alloc_device_slice(3u * uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.attnres_out, err) ||
        !alloc_device_slice(4u * uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.msg_out, err) ||
        !alloc_device_slice(3u * uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.ctrl_tmp, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(KV * 4) * sizeof(float), dev_scratch_.k_dyn_w, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(KV * 4) * sizeof(float), dev_scratch_.v_dyn_w, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(std::max(D, q_dim)) * sizeof(uint16_t),
                            dev_scratch_.act_bf16, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(q_dim) * sizeof(float), dev_scratch_.q_raw, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(kv_dim) * sizeof(float), dev_scratch_.k_raw, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(kv_dim) * sizeof(float), dev_scratch_.v_raw, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(kv_dim) * sizeof(float), dev_scratch_.k_conv, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(kv_dim) * sizeof(float), dev_scratch_.v_conv, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(q_dim) * sizeof(float), dev_scratch_.q_norm, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(H * arch_.d_rel) * sizeof(float),
                            dev_scratch_.r_raw, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(H * arch_.d_rel) * sizeof(float),
                            dev_scratch_.r_clip, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(H * arch_.rel_extent) * sizeof(float),
                            dev_scratch_.rel_bias, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(q_dim) * sizeof(float), dev_scratch_.gate, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(H) * sizeof(float), dev_scratch_.sink, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(q_dim) * sizeof(float),
                            dev_scratch_.attn_out, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.o_proj, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float),
                            dev_scratch_.post_conv, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(arch_.n_experts) * sizeof(float),
                            dev_scratch_.router_logits, err) ||
        !alloc_device_slice(uMK * sizeof(int32_t), dev_scratch_.topk_ids, err) ||
        !alloc_device_slice(uMK * sizeof(float), dev_scratch_.topk_weights, err) ||
        !alloc_device_slice(static_cast<size_t>(arch_.n_experts + 1) * sizeof(int32_t),
                            dev_scratch_.expert_offsets, err) ||
        !alloc_device_slice(uMK * sizeof(int32_t), dev_scratch_.bucket_tok, err) ||
        !alloc_device_slice(uMK * sizeof(int32_t), dev_scratch_.bucket_slot, err) ||
        !alloc_device_slice((uMK + static_cast<size_t>(arch_.n_experts)) *
                                sizeof(hip_gemm_moe::ExpertTileTicket),
                            dev_scratch_.tickets, err) ||
        !alloc_device_slice(sizeof(int32_t), dev_scratch_.num_tickets, err) ||
        !alloc_device_slice(uMK * static_cast<size_t>(arch_.inter) * sizeof(float),
                            dev_scratch_.moe_mid, err) ||
        !alloc_device_slice(uMK * static_cast<size_t>(D) * sizeof(float),
                            dev_scratch_.moe_slot_out, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.moe_out, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(H) * kGlobalSplits * sizeof(float),
                            dev_scratch_.split_m, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(H) * kGlobalSplits * sizeof(float),
                            dev_scratch_.split_l, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(H) * kGlobalSplits * static_cast<size_t>(hd) *
                                sizeof(float),
                            dev_scratch_.split_o, err) ||
        !alloc_device_slice(uL * static_cast<size_t>(D) * sizeof(float),
                            dev_scratch_.final_norm, err) ||
        !alloc_device_slice(uL * static_cast<size_t>(arch_.vocab_size) * sizeof(float),
                            dev_scratch_.logits, err)) {
      return false;
    }
    for (auto& blk : dev_scratch_.attnres_blocks) {
      if (!alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), blk, err)) return false;
    }
    for (auto& lb : dev_scratch_.loop_bank) {
      if (!alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), lb, err)) return false;
    }
    dev_scratch_.cap_rows = new_m;
    dev_scratch_.cap_logit_rows = new_l;
    return true;
  }

  void launch_bf16_linear_hip(
      const uint16_t* d_w_bf16,
      const float* d_x_f32,
      const float* d_bias,
      float* d_y_f32,
      int32_t M,
      int32_t N,
      int32_t K) noexcept {
    if (M >= 16) {
      const size_t total = static_cast<size_t>(M) * static_cast<size_t>(K);
      hipLaunchKernelGGL(
          engine_hip_kernels::k_engine_f32_to_bf16,
          dim3(static_cast<uint32_t>((total + 255u) / 256u)), dim3(256), 0, hip_stream_,
          d_x_f32, static_cast<uint16_t*>(dev_scratch_.act_bf16.dev_ptr), total);
      hipLaunchKernelGGL(
          hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm,
          dim3(static_cast<uint32_t>((N + 31) / 32), static_cast<uint32_t>((M + 31) / 32)),
          dim3(128), 0, hip_stream_,
          d_w_bf16, static_cast<const uint16_t*>(dev_scratch_.act_bf16.dev_ptr),
          d_bias, d_y_f32, M, N, K);
    } else {
      hipLaunchKernelGGL(
          hip_gemm_moe::hip_kernels::k_vellum_bf16_gemv,
          dim3(static_cast<uint32_t>((N + 3) / 4), static_cast<uint32_t>(M)),
          dim3(128), 0, hip_stream_,
          d_w_bf16, d_x_f32, d_bias, d_y_f32, M, N, K);
    }
  }

  bool run_hip_mixed_frame(
      const VellumMixedFrame& frame,
      VellumForwardOutput& out,
      std::string& err) {
    const int32_t M_dec = frame.total_decode_rows();
    const int32_t M_pf = frame.total_prefill_rows();
    const int32_t M = M_dec + M_pf;
    const int32_t logit_rows = frame.total_logit_rows();
    if (!ensure_device_kv_and_scratch(M, logit_rows, err)) return false;

    const int32_t D = arch_.hidden;
    const int32_t H = arch_.n_q_heads;
    const int32_t KV = arch_.n_kv_heads;
    const int32_t hd = arch_.head_dim;
    const int32_t q_dim = H * hd;
    const int32_t kv_dim = KV * hd;
    const int32_t nv = std::max(1, arch_.n_visits);

    std::vector<int32_t> flat_tokens;
    flat_tokens.reserve(static_cast<size_t>(M));
    std::vector<hip_ops::QrkvRowMeta> row_meta;
    row_meta.reserve(static_cast<size_t>(M));
    std::vector<hip_ops::ShortConvSpanDesc> dec_spans;
    std::vector<hip_ops::ShortConvSpanDesc> pf_spans;
    int32_t cursor = 0;
    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      const auto& d = frame.decode[static_cast<size_t>(i)];
      dec_spans.push_back(hip_ops::ShortConvSpanDesc{d.slot, cursor, d.n_rows});
      for (int32_t r = 0; r < d.n_rows; ++r) {
        flat_tokens.push_back(d.tokens[static_cast<size_t>(r)]);
        row_meta.push_back(hip_ops::QrkvRowMeta{d.slot, d.first_pos + r});
      }
      cursor += d.n_rows;
    }
    for (int32_t i = 0; i < frame.prefill_owners; ++i) {
      const auto& p = frame.prefill[static_cast<size_t>(i)];
      pf_spans.push_back(hip_ops::ShortConvSpanDesc{p.slot, cursor, p.n_rows});
      for (int32_t r = 0; r < p.n_rows; ++r) {
        flat_tokens.push_back(p.tokens[static_cast<size_t>(r)]);
        row_meta.push_back(hip_ops::QrkvRowMeta{p.slot, p.first_pos + r});
      }
      cursor += p.n_rows;
    }
    const auto attn_rows = hip_attn::build_attention_rows(frame);
    const auto want_rows = hip_ops::build_want_logits_indices(frame);

    (void)hipMemcpyAsync(dev_scratch_.tokens.dev_ptr, flat_tokens.data(),
                         flat_tokens.size() * sizeof(int32_t), hipMemcpyHostToDevice, hip_stream_);
    (void)hipMemcpyAsync(dev_scratch_.row_meta.dev_ptr, row_meta.data(),
                         row_meta.size() * sizeof(hip_ops::QrkvRowMeta),
                         hipMemcpyHostToDevice, hip_stream_);
    (void)hipMemcpyAsync(dev_scratch_.attn_rows.dev_ptr, attn_rows.data(),
                         attn_rows.size() * sizeof(hip_attn::AttentionRowDesc),
                         hipMemcpyHostToDevice, hip_stream_);
    if (!want_rows.empty()) {
      (void)hipMemcpyAsync(dev_scratch_.want_rows.dev_ptr, want_rows.data(),
                           want_rows.size() * sizeof(int32_t), hipMemcpyHostToDevice, hip_stream_);
    }
    if (!dec_spans.empty()) {
      (void)hipMemcpyAsync(dev_scratch_.dec_spans.dev_ptr, dec_spans.data(),
                           dec_spans.size() * sizeof(hip_ops::ShortConvSpanDesc),
                           hipMemcpyHostToDevice, hip_stream_);
    }
    if (!pf_spans.empty()) {
      (void)hipMemcpyAsync(dev_scratch_.pf_spans.dev_ptr, pf_spans.data(),
                           pf_spans.size() * sizeof(hip_ops::ShortConvSpanDesc),
                           hipMemcpyHostToDevice, hip_stream_);
    }

    auto* d_hidden = static_cast<float*>(dev_scratch_.hidden.dev_ptr);
    auto* d_prelude = static_cast<float*>(dev_scratch_.prelude_hidden.dev_ptr);
    auto* d_normed_cur = static_cast<float*>(dev_scratch_.normed_cur.dev_ptr);
    auto* d_norm = static_cast<float*>(dev_scratch_.norm.dev_ptr);
    auto* d_norm_k = static_cast<float*>(dev_scratch_.norm_k.dev_ptr);
    auto* d_norm_v = static_cast<float*>(dev_scratch_.norm_v.dev_ptr);
    auto* d_ar_out = static_cast<float*>(dev_scratch_.attnres_out.dev_ptr);
    auto* d_msg_out = static_cast<float*>(dev_scratch_.msg_out.dev_ptr);
    auto* d_ctrl_tmp = static_cast<float*>(dev_scratch_.ctrl_tmp.dev_ptr);
    auto* d_k_dyn_w = static_cast<float*>(dev_scratch_.k_dyn_w.dev_ptr);
    auto* d_v_dyn_w = static_cast<float*>(dev_scratch_.v_dyn_w.dev_ptr);
    auto* d_q = static_cast<float*>(dev_scratch_.q_raw.dev_ptr);
    auto* d_k = static_cast<float*>(dev_scratch_.k_raw.dev_ptr);
    auto* d_v = static_cast<float*>(dev_scratch_.v_raw.dev_ptr);
    auto* d_k_conv = static_cast<float*>(dev_scratch_.k_conv.dev_ptr);
    auto* d_v_conv = static_cast<float*>(dev_scratch_.v_conv.dev_ptr);
    auto* d_q_norm = static_cast<float*>(dev_scratch_.q_norm.dev_ptr);
    auto* d_r = static_cast<float*>(dev_scratch_.r_raw.dev_ptr);
    auto* d_r_clip = static_cast<float*>(dev_scratch_.r_clip.dev_ptr);
    auto* d_rel_bias = static_cast<float*>(dev_scratch_.rel_bias.dev_ptr);
    auto* d_gate = static_cast<float*>(dev_scratch_.gate.dev_ptr);
    auto* d_sink = static_cast<float*>(dev_scratch_.sink.dev_ptr);
    auto* d_attn_out = static_cast<float*>(dev_scratch_.attn_out.dev_ptr);
    auto* d_o_proj = static_cast<float*>(dev_scratch_.o_proj.dev_ptr);
    auto* d_post_conv = static_cast<float*>(dev_scratch_.post_conv.dev_ptr);
    auto* d_moe_out = static_cast<float*>(dev_scratch_.moe_out.dev_ptr);

    // 1. Token embedding lookup + token_embd_norm.
    if (dev_model_.embd_fmt == VellumQuantFormat::Q8_0) {
      hipLaunchKernelGGL(
          engine_hip_kernels::k_engine_embed_lookup_q8_0,
          dim3(static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(M)),
          dim3(256), 0, hip_stream_,
          static_cast<const uint8_t*>(dev_model_.token_embd.dev_ptr),
          static_cast<const int32_t*>(dev_scratch_.tokens.dev_ptr),
          d_hidden, M, D);
    } else {
      hipLaunchKernelGGL(
          engine_hip_kernels::k_engine_embed_lookup_bf16,
          dim3(static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(M)),
          dim3(256), 0, hip_stream_,
          static_cast<const uint16_t*>(dev_model_.token_embd.dev_ptr),
          static_cast<const int32_t*>(dev_scratch_.tokens.dev_ptr),
          d_hidden, M, D);
    }
    if (dev_model_.token_embd_norm.valid) {
      hipLaunchKernelGGL(
          hip_ops::k_rmsnorm_f32, dim3(static_cast<uint32_t>(M)), dim3(256), 0, hip_stream_,
          d_hidden, static_cast<const float*>(dev_model_.token_embd_norm.dev_ptr),
          d_hidden, M, D, arch_.rms_eps);
    }

    const int32_t swa_pages_each = arch_.swa_ring / opts_.kv_page_tokens;
    const size_t total_md = static_cast<size_t>(M) * static_cast<size_t>(D);
    const size_t md_bytes = total_md * sizeof(float);
    const int32_t ar_blk_size = std::max(1, dev_model_.attn_res_block_size);
    const int32_t gate_rank = std::max(1, dev_model_.loop_gate_rank);
    constexpr int32_t kGlobalSplits = 8;

    auto launch_sconv_hip = [&](const float* x_in, float* y_out, const float* w_c4,
                                const float* dyn_w, int32_t hd_for_dyn,
                                hip_arena::UmaSlice& live, hip_arena::UmaSlice& trace,
                                int32_t visit_idx, int32_t ch) {
      if (!dec_spans.empty()) {
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_shortconv4_decode_f32,
            dim3(static_cast<uint32_t>((ch + 255) / 256), static_cast<uint32_t>(dec_spans.size())),
            dim3(256), 0, hip_stream_,
            x_in, y_out, w_c4, dyn_w, hd_for_dyn,
            static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.dec_spans.dev_ptr),
            static_cast<int32_t>(dec_spans.size()),
            static_cast<uint16_t*>(live.dev_ptr), static_cast<uint16_t*>(trace.dev_ptr),
            nv, visit_idx, ch);
      }
      if (!pf_spans.empty()) {
        int32_t max_pf_rows = 0;
        for (const auto& sp : pf_spans) max_pf_rows = std::max(max_pf_rows, sp.n_rows);
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_shortconv4_prefill_f32,
            dim3(static_cast<uint32_t>((ch + 255) / 256),
                 static_cast<uint32_t>(max_pf_rows),
                 static_cast<uint32_t>(pf_spans.size())),
            dim3(256), 0, hip_stream_,
            x_in, y_out, w_c4, dyn_w, hd_for_dyn,
            static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.pf_spans.dev_ptr),
            static_cast<int32_t>(pf_spans.size()),
            static_cast<const uint16_t*>(live.dev_ptr), static_cast<uint16_t*>(live.dev_ptr),
            nv, visit_idx, ch);
      }
    };

    int32_t n_blocks = 0;
    int32_t prelude_nb = 0;
    int32_t bank_cnt = 0;
    bool prelude_saved = false;

    // 2. Full 48-visit Inkling-2-Mini looped transformer forward on gfx1151!
    for (const auto& ve : visits_) {
      const auto& dl = dev_model_.layers[static_cast<size_t>(ve.phys_layer)];

      // Looped core state management (save prelude at pass 0 start; build bank & reset on pass > 0).
      if (ve.is_loop && ve.phys_layer == arch_.loop_start) {
        if (ve.loop_pass == 0 && !prelude_saved) {
          (void)hipMemcpyAsync(d_prelude, d_hidden, md_bytes, hipMemcpyDeviceToDevice, hip_stream_);
          prelude_nb = n_blocks;
          prelude_saved = true;
          bank_cnt = 0;
        } else if (ve.loop_pass > 0 && prelude_saved) {
          bank_cnt = 0;
          for (int32_t b = prelude_nb + 1; b < n_blocks && bank_cnt < 1; ++b) {
            (void)hipMemcpyAsync(
                dev_scratch_.loop_bank[static_cast<size_t>(bank_cnt)].dev_ptr,
                dev_scratch_.attnres_blocks[static_cast<size_t>(b)].dev_ptr,
                md_bytes, hipMemcpyDeviceToDevice, hip_stream_);
            ++bank_cnt;
          }
          hipLaunchKernelGGL(
              engine_hip_kernels::k_engine_unit_rmsnorm_f32,
              dim3(static_cast<uint32_t>(M)), dim3(256), 0, hip_stream_,
              d_hidden, static_cast<float*>(dev_scratch_.loop_bank[static_cast<size_t>(bank_cnt)].dev_ptr),
              M, D, arch_.rms_eps);
          ++bank_cnt;
          (void)hipMemcpyAsync(d_hidden, d_prelude, md_bytes, hipMemcpyDeviceToDevice, hip_stream_);
          n_blocks = prelude_nb;
        }
      }

      const bool has_msgs = (ve.is_loop && ve.loop_pass > 0 && dl.has_loop_ctrl && bank_cnt > 0);
      if (has_msgs) {
        engine_hip_kernels::EnginePtrs8 bptrs{};
        for (int32_t s = 0; s < bank_cnt; ++s) {
          bptrs.p[s] = static_cast<const float*>(dev_scratch_.loop_bank[static_cast<size_t>(s)].dev_ptr);
        }
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_attnres_depth_mix_f32,
            dim3(4u, static_cast<uint32_t>(M)), dim3(256), 0, hip_stream_,
            bptrs, bank_cnt, static_cast<const float*>(dl.loop_msg_query.dev_ptr),
            d_msg_out, M, 4, D);
      }

      // Unit-RMSNorm current block residual (used by AttnRes & block boundary commit).
      hipLaunchKernelGGL(
          engine_hip_kernels::k_engine_unit_rmsnorm_f32,
          dim3(static_cast<uint32_t>(M)), dim3(256), 0, hip_stream_,
          d_hidden, d_normed_cur, M, D, arch_.rms_eps);

      // Attention input via BlockAttentionResidual (layers >= 1) + optional rank-64 MessageGate.
      const float* q_src = d_hidden;
      const float* k_src = d_hidden;
      const float* v_src = d_hidden;
      if (ve.phys_layer > 0 && dl.attn_res_query.valid && n_blocks > 0) {
        engine_hip_kernels::EnginePtrs8 aptrs{};
        for (int32_t b = 0; b < n_blocks; ++b) {
          aptrs.p[b] = static_cast<const float*>(dev_scratch_.attnres_blocks[static_cast<size_t>(b)].dev_ptr);
        }
        aptrs.p[n_blocks] = d_normed_cur;
        const int32_t nq = ve.is_swa ? 1 : 3;
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_attnres_depth_mix_f32,
            dim3(static_cast<uint32_t>(nq), static_cast<uint32_t>(M)), dim3(256), 0, hip_stream_,
            aptrs, n_blocks + 1, static_cast<const float*>(dl.attn_res_query.dev_ptr),
            d_ar_out, M, nq, D);
        q_src = d_ar_out;
        k_src = ve.is_swa ? d_ar_out : (d_ar_out + total_md);
        v_src = ve.is_swa ? d_ar_out : (d_ar_out + 2u * total_md);
      }

      if (has_msgs) {
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_message_gate_rank64_f32,
            dim3(static_cast<uint32_t>(M)), dim3(256), 0, hip_stream_,
            q_src, d_msg_out,
            static_cast<const float*>(dl.loop_q_down.dev_ptr),
            static_cast<const float*>(dl.loop_q_forget.dev_ptr),
            static_cast<const float*>(dl.loop_q_gain.dev_ptr),
            d_ctrl_tmp, M, D, gate_rank, arch_.rms_eps);
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_message_gate_rank64_f32,
            dim3(static_cast<uint32_t>(M)), dim3(256), 0, hip_stream_,
            k_src, d_msg_out + total_md,
            static_cast<const float*>(dl.loop_k_down.dev_ptr),
            static_cast<const float*>(dl.loop_k_forget.dev_ptr),
            static_cast<const float*>(dl.loop_k_gain.dev_ptr),
            d_ctrl_tmp + total_md, M, D, gate_rank, arch_.rms_eps);
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_message_gate_rank64_f32,
            dim3(static_cast<uint32_t>(M)), dim3(256), 0, hip_stream_,
            v_src, d_msg_out + 2u * total_md,
            static_cast<const float*>(dl.loop_v_down.dev_ptr),
            static_cast<const float*>(dl.loop_v_forget.dev_ptr),
            static_cast<const float*>(dl.loop_v_gain.dev_ptr),
            d_ctrl_tmp + 2u * total_md, M, D, gate_rank, arch_.rms_eps);
        q_src = d_ctrl_tmp;
        k_src = d_ctrl_tmp + total_md;
        v_src = d_ctrl_tmp + 2u * total_md;
      }

      // Input RMSNorm(s): shared attn_norm on SWA, separate q/k/v_inp_norm on Global.
      const float* w_qnorm = static_cast<const float*>(
          (!ve.is_swa && dl.attn_q_inp_norm.valid) ? dl.attn_q_inp_norm.dev_ptr : dl.attn_norm.dev_ptr);
      const float* w_knorm = static_cast<const float*>(
          (!ve.is_swa && dl.attn_k_inp_norm.valid) ? dl.attn_k_inp_norm.dev_ptr : dl.attn_norm.dev_ptr);
      const float* w_vnorm = static_cast<const float*>(
          (!ve.is_swa && dl.attn_v_inp_norm.valid) ? dl.attn_v_inp_norm.dev_ptr : dl.attn_norm.dev_ptr);

      hipLaunchKernelGGL(
          hip_ops::k_rmsnorm_f32, dim3(static_cast<uint32_t>(M)), dim3(256), 0, hip_stream_,
          q_src, w_qnorm, d_norm, M, D, arch_.rms_eps);
      const bool shared_qkv_in = (ve.is_swa && !has_msgs);
      const float* d_k_in = d_norm;
      const float* d_v_in = d_norm;
      if (!shared_qkv_in) {
        hipLaunchKernelGGL(
            hip_ops::k_rmsnorm_f32, dim3(static_cast<uint32_t>(M)), dim3(256), 0, hip_stream_,
            k_src, w_knorm, d_norm_k, M, D, arch_.rms_eps);
        hipLaunchKernelGGL(
            hip_ops::k_rmsnorm_f32, dim3(static_cast<uint32_t>(M)), dim3(256), 0, hip_stream_,
            v_src, w_vnorm, d_norm_v, M, D, arch_.rms_eps);
        d_k_in = d_norm_k;
        d_v_in = d_norm_v;
      }

      // Q + K/V + Gate + Rel + linear Sink projections (+ Global dynamic ShortConv tap projections).
      launch_bf16_linear_hip(
          static_cast<const uint16_t*>(dl.w_q.dev_ptr), d_norm, nullptr, d_q, M, q_dim, D);
      if (shared_qkv_in && M >= 16) {
        hipLaunchKernelGGL(
            hip_gemm_moe::hip_kernels::k_vellum_bf16_kv_coissue_wmma,
            dim3(static_cast<uint32_t>((kv_dim + 31) / 32), static_cast<uint32_t>((M + 31) / 32)),
            dim3(128), 0, hip_stream_,
            static_cast<const uint16_t*>(dl.w_k.dev_ptr),
            static_cast<const uint16_t*>(dl.w_v.dev_ptr),
            static_cast<const uint16_t*>(dev_scratch_.act_bf16.dev_ptr),
            d_k, d_v, M, kv_dim, D);
      } else {
        launch_bf16_linear_hip(
            static_cast<const uint16_t*>(dl.w_k.dev_ptr), d_k_in, nullptr, d_k, M, kv_dim, D);
        launch_bf16_linear_hip(
            static_cast<const uint16_t*>(dl.w_v.dev_ptr), d_v_in, nullptr, d_v, M, kv_dim, D);
      }
      launch_bf16_linear_hip(
          static_cast<const uint16_t*>(dl.w_gate.dev_ptr), d_norm, nullptr, d_gate, M, q_dim, D);
      launch_bf16_linear_hip(
          static_cast<const uint16_t*>(dl.w_rel.dev_ptr), d_norm, nullptr,
          d_r, M, H * arch_.d_rel, D);
      launch_bf16_linear_hip(
          static_cast<const uint16_t*>(dl.sink_proj.dev_ptr), d_norm, nullptr, d_sink, M, H, D);

      const float* k_dyn_ptr = nullptr;
      const float* v_dyn_ptr = nullptr;
      if (!ve.is_swa && dl.k_conv_proj.valid && dl.v_conv_proj.valid) {
        launch_bf16_linear_hip(
            static_cast<const uint16_t*>(dl.k_conv_proj.dev_ptr), d_k_in, nullptr,
            d_k_dyn_w, M, KV * 4, D);
        launch_bf16_linear_hip(
            static_cast<const uint16_t*>(dl.v_conv_proj.dev_ptr), d_v_in, nullptr,
            d_v_dyn_w, M, KV * 4, D);
        k_dyn_ptr = d_k_dyn_w;
        v_dyn_ptr = d_v_dyn_w;
      }

      // Owner-local ShortConv4 on K and V (static on SWA, dynamic on Global).
      launch_sconv_hip(
          d_k, d_k_conv, static_cast<const float*>(dl.k_conv.dev_ptr), k_dyn_ptr, hd,
          dev_kv_.sconv_k_live, dev_kv_.sconv_k_trace, ve.visit_idx, kv_dim);
      launch_sconv_hip(
          d_v, d_v_conv, static_cast<const float*>(dl.v_conv.dev_ptr), v_dyn_ptr, hd,
          dev_kv_.sconv_v_live, dev_kv_.sconv_v_trace, ve.visit_idx, kv_dim);

      // Exact Inkling-2-Mini QRKV L2-clip + V-norm + tau(Q, R) + FP16 paged KV store + RelPos!
      const int32_t* d_pt = static_cast<const int32_t*>(
          ve.is_swa ? dev_kv_.swa_pt[static_cast<size_t>(ve.pool_visit_idx)].dev_ptr
                    : dev_kv_.glob_pt[static_cast<size_t>(ve.pool_visit_idx)].dev_ptr);
      const int32_t pt_stride = ve.is_swa ? swa_pages_each : dev_kv_.max_glob_pages_per_slot;
      uint16_t* d_pool_k = static_cast<uint16_t*>(
          ve.is_swa ? dev_kv_.swa_pool_k.dev_ptr : dev_kv_.glob_pool_k.dev_ptr);
      uint16_t* d_pool_v = static_cast<uint16_t*>(
          ve.is_swa ? dev_kv_.swa_pool_v.dev_ptr : dev_kv_.glob_pool_v.dev_ptr);

      hipLaunchKernelGGL(
          engine_hip_kernels::k_engine_qrkv_clip_store_paged_f32,
          dim3(static_cast<uint32_t>(H), static_cast<uint32_t>(M)), dim3(32), 0, hip_stream_,
          static_cast<const hip_ops::QrkvRowMeta*>(dev_scratch_.row_meta.dev_ptr), M,
          d_q, d_k_conv, d_v_conv, d_r,
          static_cast<const float*>(dl.q_clip.dev_ptr),
          static_cast<const float*>(dl.rel_clip.dev_ptr),
          d_q_norm, d_r_clip,
          d_pt, pt_stride, d_pool_k, d_pool_v,
          opts_.kv_page_tokens, ve.is_swa ? arch_.swa_ring : 0,
          H, KV, hd, arch_.d_rel, arch_.rms_eps, arch_.qk_l2_clip, arch_.rel_l2_clip,
          hip_ops::kInklingLogScaleFloor, hip_ops::kInklingLogScaleAlpha);

      hipLaunchKernelGGL(
          hip_ops::k_relpos_bias_proj_f32,
          dim3(static_cast<uint32_t>((arch_.rel_extent + 255) / 256),
               static_cast<uint32_t>(H), static_cast<uint32_t>(M)),
          dim3(256), 0, hip_stream_,
          d_r_clip, static_cast<const float*>(dl.rel_bias.dev_ptr),
          d_rel_bias, M, H, arch_.d_rel, arch_.rel_extent);

      // Wave32 SWA / Global Split-KV FlashAttn-2!
      if (ve.is_swa) {
        hipLaunchKernelGGL(
            hip_attn::k_flash_attn_swa_wave32_f32,
            dim3(static_cast<uint32_t>(H), static_cast<uint32_t>(M)), dim3(32), 0, hip_stream_,
            static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr), M,
            d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v,
            d_rel_bias, d_r_clip, static_cast<const float*>(dl.rel_bias.dev_ptr),
            d_sink, d_gate, d_attn_out,
            H, KV, hd, arch_.swa_window, arch_.swa_ring, opts_.kv_page_tokens,
            arch_.d_rel, arch_.rel_extent, true);
      } else {
        hipLaunchKernelGGL(
            hip_attn::k_flash_attn_global_split_part_wave32_f32,
            dim3(static_cast<uint32_t>(H), static_cast<uint32_t>(M),
                 static_cast<uint32_t>(kGlobalSplits)),
            dim3(32), 0, hip_stream_,
            static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr), M,
            d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v,
            d_rel_bias, d_r_clip, static_cast<const float*>(dl.rel_bias.dev_ptr),
            static_cast<float*>(dev_scratch_.split_m.dev_ptr),
            static_cast<float*>(dev_scratch_.split_l.dev_ptr),
            static_cast<float*>(dev_scratch_.split_o.dev_ptr),
            H, KV, hd, opts_.kv_page_tokens, kGlobalSplits,
            arch_.d_rel, arch_.rel_extent, false, false,
            hip_ops::kInklingLogScaleFloor, hip_ops::kInklingLogScaleAlpha);
        hipLaunchKernelGGL(
            hip_attn::k_flash_attn_global_split_reduce_wave32_f32,
            dim3(static_cast<uint32_t>(H), static_cast<uint32_t>(M)), dim3(32), 0, hip_stream_,
            static_cast<const float*>(dev_scratch_.split_m.dev_ptr),
            static_cast<const float*>(dev_scratch_.split_l.dev_ptr),
            static_cast<const float*>(dev_scratch_.split_o.dev_ptr),
            d_sink, d_gate, d_attn_out, M, H, hd, kGlobalSplits);
      }

      // O-proj + post-attn ShortConv4 + BlockAttentionResidual block boundary / residual add.
      launch_bf16_linear_hip(
          static_cast<const uint16_t*>(dl.w_o.dev_ptr), d_attn_out, nullptr, d_o_proj, M, D, q_dim);
      launch_sconv_hip(
          d_o_proj, d_post_conv, static_cast<const float*>(dl.post_attn_conv.dev_ptr), nullptr, 0,
          dev_kv_.sconv_pa_live, dev_kv_.sconv_pa_trace, ve.visit_idx, D);
      if ((ve.phys_layer % ar_blk_size) == 0 && n_blocks < 6) {
        (void)hipMemcpyAsync(
            dev_scratch_.attnres_blocks[static_cast<size_t>(n_blocks)].dev_ptr,
            d_normed_cur, md_bytes, hipMemcpyDeviceToDevice, hip_stream_);
        ++n_blocks;
        (void)hipMemcpyAsync(d_hidden, d_post_conv, md_bytes, hipMemcpyDeviceToDevice, hip_stream_);
      } else {
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_vec_add_f32,
            dim3(static_cast<uint32_t>((total_md + 255u) / 256u)), dim3(256), 0, hip_stream_,
            d_hidden, d_post_conv, total_md);
      }

      // FFN input via BlockAttentionResidual + optional rank-64 MessageGate + RMSNorm.
      const float* ffn_src = d_hidden;
      if (dl.ffn_res_query.valid && n_blocks > 0) {
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_unit_rmsnorm_f32,
            dim3(static_cast<uint32_t>(M)), dim3(256), 0, hip_stream_,
            d_hidden, d_normed_cur, M, D, arch_.rms_eps);
        engine_hip_kernels::EnginePtrs8 fptrs{};
        for (int32_t b = 0; b < n_blocks; ++b) {
          fptrs.p[b] = static_cast<const float*>(dev_scratch_.attnres_blocks[static_cast<size_t>(b)].dev_ptr);
        }
        fptrs.p[n_blocks] = d_normed_cur;
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_attnres_depth_mix_f32,
            dim3(1u, static_cast<uint32_t>(M)), dim3(256), 0, hip_stream_,
            fptrs, n_blocks + 1, static_cast<const float*>(dl.ffn_res_query.dev_ptr),
            d_ar_out, M, 1, D);
        ffn_src = d_ar_out;
      }
      if (has_msgs) {
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_message_gate_rank64_f32,
            dim3(static_cast<uint32_t>(M)), dim3(256), 0, hip_stream_,
            ffn_src, d_msg_out + 3u * total_md,
            static_cast<const float*>(dl.loop_ffn_down.dev_ptr),
            static_cast<const float*>(dl.loop_ffn_forget.dev_ptr),
            static_cast<const float*>(dl.loop_ffn_gain.dev_ptr),
            d_ctrl_tmp, M, D, gate_rank, arch_.rms_eps);
        ffn_src = d_ctrl_tmp;
      }

      // FFN norm + Top-8 router + GPU bucket tickets + Mix-a IQ2_S/IQ3_S/MXFP4 MoE W13->W2->reduce!
      hipLaunchKernelGGL(
          hip_ops::k_rmsnorm_f32, dim3(static_cast<uint32_t>(M)), dim3(256), 0, hip_stream_,
          ffn_src, static_cast<const float*>(dl.ffn_norm.dev_ptr),
          d_norm, M, D, arch_.rms_eps);
      launch_bf16_linear_hip(
          static_cast<const uint16_t*>(dl.w_router.dev_ptr), d_norm, nullptr,
          static_cast<float*>(dev_scratch_.router_logits.dev_ptr), M, arch_.n_experts, D);
      hipLaunchKernelGGL(
          hip_gemm_moe::hip_kernels::k_vellum_router_top8_sigmoid_bias,
          dim3(static_cast<uint32_t>(M)), dim3(128), 0, hip_stream_,
          static_cast<const float*>(dev_scratch_.router_logits.dev_ptr),
          static_cast<const float*>(dl.router_bias.dev_ptr),
          static_cast<int32_t*>(dev_scratch_.topk_ids.dev_ptr),
          static_cast<float*>(dev_scratch_.topk_weights.dev_ptr),
          M, arch_.route_scale);
      const int32_t max_tickets = std::max(
          1, std::min(M * arch_.top_k, arch_.n_experts * ((M + 15) / 16)));
      hipLaunchKernelGGL(
          engine_hip_kernels::k_engine_moe_build_tickets,
          dim3(1), dim3(128), 0, hip_stream_,
          static_cast<const int32_t*>(dev_scratch_.topk_ids.dev_ptr),
          M, arch_.n_experts, arch_.top_k, 16, max_tickets,
          static_cast<int32_t*>(dev_scratch_.expert_offsets.dev_ptr),
          static_cast<int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
          static_cast<int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
          static_cast<hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
          static_cast<int32_t*>(dev_scratch_.num_tickets.dev_ptr));

      hipLaunchKernelGGL(
          hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ,
          dim3(static_cast<uint32_t>((arch_.inter + 3) / 4), static_cast<uint32_t>(max_tickets)),
          dim3(128), 0, hip_stream_,
          static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride,
          static_cast<uint32_t>(dl.gu_fmt), d_norm,
          static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
          static_cast<const int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
          static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
          static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
          static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
          static_cast<float*>(dev_scratch_.moe_mid.dev_ptr),
          D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
          /*interleaved_gu=*/false);
      hipLaunchKernelGGL(
          hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2,
          dim3(static_cast<uint32_t>((D + 3) / 4), static_cast<uint32_t>(max_tickets)),
          dim3(128), 0, hip_stream_,
          static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
          static_cast<uint32_t>(dl.dn_fmt),
          static_cast<const float*>(dev_scratch_.moe_mid.dev_ptr),
          static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
          static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
          static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
          static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
          static_cast<float*>(dev_scratch_.moe_slot_out.dev_ptr),
          D, arch_.inter, arch_.stored_down_inter);
      hipLaunchKernelGGL(
          hip_gemm_moe::hip_kernels::k_vellum_moe_weighted_reduce,
          dim3(static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(M)),
          dim3(256), 0, hip_stream_,
          static_cast<const float*>(dev_scratch_.moe_slot_out.dev_ptr),
          static_cast<const float*>(dev_scratch_.topk_weights.dev_ptr),
          d_moe_out, M, D, arch_.top_k);

      // Post-FFN ShortConv4 + residual add.
      launch_sconv_hip(
          d_moe_out, d_post_conv, static_cast<const float*>(dl.post_ffn_conv.dev_ptr), nullptr, 0,
          dev_kv_.sconv_pf_live, dev_kv_.sconv_pf_trace, ve.visit_idx, D);
      hipLaunchKernelGGL(
          engine_hip_kernels::k_engine_vec_add_f32,
          dim3(static_cast<uint32_t>((total_md + 255u) / 256u)), dim3(256), 0, hip_stream_,
          d_hidden, d_post_conv, total_md);
    }

    // 3. Final BlockAttentionResidual depth mix + Final RMSNorm + want_logits-only softcap unembed!
    if (logit_rows > 0) {
      const float* final_in = d_hidden;
      if (dev_model_.output_res_query.valid && n_blocks > 0) {
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_unit_rmsnorm_f32,
            dim3(static_cast<uint32_t>(M)), dim3(256), 0, hip_stream_,
            d_hidden, d_normed_cur, M, D, arch_.rms_eps);
        engine_hip_kernels::EnginePtrs8 optrs{};
        for (int32_t b = 0; b < n_blocks; ++b) {
          optrs.p[b] = static_cast<const float*>(dev_scratch_.attnres_blocks[static_cast<size_t>(b)].dev_ptr);
        }
        optrs.p[n_blocks] = d_normed_cur;
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_attnres_depth_mix_f32,
            dim3(1u, static_cast<uint32_t>(M)), dim3(256), 0, hip_stream_,
            optrs, n_blocks + 1, static_cast<const float*>(dev_model_.output_res_query.dev_ptr),
            d_ar_out, M, 1, D);
        final_in = d_ar_out;
      }
      hipLaunchKernelGGL(
          hip_ops::k_final_rmsnorm_gather_f32,
          dim3(static_cast<uint32_t>(logit_rows)), dim3(256), 0, hip_stream_,
          final_in, static_cast<const int32_t*>(dev_scratch_.want_rows.dev_ptr),
          static_cast<const float*>(dev_model_.output_norm.dev_ptr),
          static_cast<float*>(dev_scratch_.final_norm.dev_ptr),
          logit_rows, D, arch_.rms_eps);
      if (dev_model_.output_fmt == VellumQuantFormat::Q8_0) {
        hipLaunchKernelGGL(
            hip_ops::k_unembed_softcap_q8_0,
            dim3(static_cast<uint32_t>(arch_.vocab_size), static_cast<uint32_t>(logit_rows)),
            dim3(32), 0, hip_stream_,
            static_cast<const float*>(dev_scratch_.final_norm.dev_ptr),
            static_cast<const uint8_t*>(dev_model_.output_weight.dev_ptr),
            static_cast<float*>(dev_scratch_.logits.dev_ptr),
            logit_rows, D, arch_.vocab_size, arch_.logit_softcap);
      } else if (dev_model_.output_fmt == VellumQuantFormat::F32) {
        hipLaunchKernelGGL(
            hip_ops::k_unembed_softcap_f32,
            dim3(static_cast<uint32_t>(arch_.vocab_size), static_cast<uint32_t>(logit_rows)),
            dim3(32), 0, hip_stream_,
            static_cast<const float*>(dev_scratch_.final_norm.dev_ptr),
            static_cast<const float*>(dev_model_.output_weight.dev_ptr),
            static_cast<float*>(dev_scratch_.logits.dev_ptr),
            logit_rows, D, arch_.vocab_size, arch_.logit_softcap);
      } else {
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_unembed_softcap_bf16,
            dim3(static_cast<uint32_t>(arch_.vocab_size), static_cast<uint32_t>(logit_rows)),
            dim3(32), 0, hip_stream_,
            static_cast<const float*>(dev_scratch_.final_norm.dev_ptr),
            static_cast<const uint16_t*>(dev_model_.output_weight.dev_ptr),
            static_cast<float*>(dev_scratch_.logits.dev_ptr),
            logit_rows, D, arch_.vocab_size, arch_.logit_softcap);
      }
      const size_t copy_bytes =
          static_cast<size_t>(logit_rows) * static_cast<size_t>(arch_.vocab_size) * sizeof(float);
      (void)hipMemcpyAsync(out.logits.data(), dev_scratch_.logits.dev_ptr,
                           copy_bytes, hipMemcpyDeviceToHost, hip_stream_);
    }

    const hipError_t sync_err = hipStreamSynchronize(hip_stream_);
    if (sync_err != hipSuccess) {
      err = std::string("VellumHipEngine::run_hip_mixed_frame sync failed: ") +
            hipGetErrorString(sync_err);
      return false;
    }

    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      const auto& d = frame.decode[static_cast<size_t>(i)];
      if (!kv_mgr_->advance_tokens(d.slot, d.first_pos + d.n_rows, err)) return false;
    }
    for (int32_t i = 0; i < frame.prefill_owners; ++i) {
      const auto& p = frame.prefill[static_cast<size_t>(i)];
      if (!kv_mgr_->advance_tokens(p.slot, p.first_pos + p.n_rows, err)) return false;
    }
    return true;
  }

  template <int S>
  void launch_dspark_pair_attn_hip(
      const float* d_q,
      uint16_t* const* ck_ptrs,
      uint16_t* const* cv_ptrs,
      const float* d_k,
      const float* d_v,
      float* d_attn,
      int32_t K,
      int32_t B_tot,
      int32_t H,
      int32_t KV,
      int32_t swa_w) noexcept {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(hip_dspark::hip_kernels::k_dspark_pair_attn_multi<S>),
        dim3(static_cast<uint32_t>(H * S), static_cast<uint32_t>(K * 4)),
        dim3(128), 0, hip_stream_,
        d_q, ck_ptrs, cv_ptrs, d_k, d_v,
        static_cast<const int32_t*>(dev_scratch_.ds_slots.dev_ptr),
        static_cast<const int32_t*>(dev_scratch_.ds_anchor_pos.dev_ptr),
        static_cast<float*>(dev_scratch_.ds_part_m.dev_ptr),
        static_cast<float*>(dev_scratch_.ds_part_l.dev_ptr),
        static_cast<float*>(dev_scratch_.ds_part_o.dev_ptr),
        H, KV, swa_w);
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(hip_dspark::hip_kernels::k_dspark_pair_attn_reduce<S>),
        dim3(static_cast<uint32_t>(H), static_cast<uint32_t>(B_tot)),
        dim3(128), 0, hip_stream_,
        static_cast<const float*>(dev_scratch_.ds_part_m.dev_ptr),
        static_cast<const float*>(dev_scratch_.ds_part_l.dev_ptr),
        static_cast<const float*>(dev_scratch_.ds_part_o.dev_ptr),
        d_attn, H);
  }

  bool run_hip_dspark_draft_many(
      const VellumDSparkBatchRequest& req,
      VellumDSparkBatchResult& out,
      std::string& err) {
    if (!req.validate(opts_.max_slots)) {
      err = "VellumHipEngine::run_hip_dspark_draft_many: invalid batch request";
      return false;
    }
    const int32_t K = req.count;
    const int32_t D = dspark_arch_.hidden;
    const int32_t H = dspark_arch_.n_q_heads;
    const int32_t KV = dspark_arch_.n_kv_heads;
    const int32_t hd = dspark_arch_.head_dim;
    const int32_t inter = dspark_arch_.inter;
    const int32_t B_tot = K * hip_dspark::kDSparkBlockSize;
    const int32_t q_dim = H * hd;
    const int32_t kv_dim = KV * hd;
    const int32_t qkv_dim = q_dim + 2 * kv_dim;

    int32_t max_draft = 1;
    int32_t max_pos = 0;
    bool any_stochastic = false;
    std::array<int32_t, kVellumMaxDecodeOwners> h_slots{};
    std::array<int32_t, kVellumMaxDecodeOwners> h_toks{};
    std::array<int32_t, kVellumMaxDecodeOwners> h_pos{};
    std::array<float, kVellumMaxDecodeOwners> h_temps{};
    std::array<double, kVellumMaxDecodeOwners> h_unifs{};
    for (int32_t si = 0; si < K; ++si) {
      const auto& o = req.owners[static_cast<size_t>(si)];
      h_slots[static_cast<size_t>(si)] = o.slot;
      h_toks[static_cast<size_t>(si)] = o.anchor_token;
      h_pos[static_cast<size_t>(si)] = o.anchor_pos;
      h_temps[static_cast<size_t>(si)] = o.draw.greedy ? 0.0f : o.draw.temperature;
      h_unifs[static_cast<size_t>(si)] = o.draw.uniforms[0];
      max_draft = std::max(max_draft, o.max_draft);
      max_pos = std::max(max_pos, o.anchor_pos);
      if (!o.draw.greedy && o.draw.temperature > 0.0f) any_stochastic = true;
    }

    if (!dev_scratch_.ds_x.valid) {
      const size_t max_b = static_cast<size_t>(kVellumMaxDecodeOwners * hip_dspark::kDSparkBlockSize);
      constexpr size_t kMaxCand = 512u;
      if (!alloc_device_slice(kVellumMaxDecodeOwners * sizeof(int32_t), dev_scratch_.ds_slots, err) ||
          !alloc_device_slice(kVellumMaxDecodeOwners * sizeof(int32_t), dev_scratch_.ds_anchor_toks, err) ||
          !alloc_device_slice(kVellumMaxDecodeOwners * sizeof(int32_t), dev_scratch_.ds_anchor_pos, err) ||
          !alloc_device_slice(kVellumMaxDecodeOwners * sizeof(float), dev_scratch_.ds_temps, err) ||
          !alloc_device_slice(kVellumMaxDecodeOwners * sizeof(double), dev_scratch_.ds_uniforms, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(D) * sizeof(float), dev_scratch_.ds_x, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(std::max({D, inter, q_dim})) * sizeof(uint16_t),
                              dev_scratch_.ds_x_bf16, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(qkv_dim) * sizeof(float), dev_scratch_.ds_qkv, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(q_dim) * sizeof(float), dev_scratch_.ds_q, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(kv_dim) * sizeof(float), dev_scratch_.ds_k, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(kv_dim) * sizeof(float), dev_scratch_.ds_v, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(H) * 16u * sizeof(float),
                              dev_scratch_.ds_part_m, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(H) * 16u * sizeof(float),
                              dev_scratch_.ds_part_l, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(H) * 16u * static_cast<size_t>(hd) *
                                  sizeof(float),
                              dev_scratch_.ds_part_o, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(q_dim) * sizeof(float), dev_scratch_.ds_attn, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(D) * sizeof(float), dev_scratch_.ds_proj, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(inter) * sizeof(float), dev_scratch_.ds_gate, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(inter) * sizeof(float), dev_scratch_.ds_up, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(inter) * sizeof(float), dev_scratch_.ds_mid, err) ||
          !alloc_device_slice(8u * static_cast<size_t>(arch_.vocab_size) * sizeof(float),
                              dev_scratch_.ds_scr_logits, err) ||
          !alloc_device_slice(kVellumMaxDecodeOwners * kMaxCand * sizeof(int32_t),
                              dev_scratch_.ds_cand_ids, err) ||
          !alloc_device_slice(kVellumMaxDecodeOwners * kMaxCand * sizeof(float),
                              dev_scratch_.ds_cand_base, err) ||
          !alloc_device_slice(kVellumMaxDecodeOwners * kMaxCand * sizeof(float),
                              dev_scratch_.ds_cand_out, err) ||
          !alloc_device_slice(kVellumMaxDecodeOwners * static_cast<size_t>(D) * sizeof(float),
                              dev_scratch_.ds_corr, err) ||
          !alloc_device_slice(kVellumMaxDecodeOwners * kVellumMaxDSparkDraft * sizeof(int32_t),
                              dev_scratch_.ds_out_tokens, err)) {
        return false;
      }
      // Allocate per-slot DSpark BF16 context rings & pointer tables.
      const size_t ring_bytes =
          static_cast<size_t>(std::min(opts_.max_ctx_per_slot, 65536)) *
          static_cast<size_t>(kv_dim) * sizeof(uint16_t);
      for (int32_t l = 0; l < hip_dspark::kDSparkLayers; ++l) {
        const size_t li = static_cast<size_t>(l);
        dev_kv_.ds_slot_k[li].resize(static_cast<size_t>(opts_.max_slots));
        dev_kv_.ds_slot_v[li].resize(static_cast<size_t>(opts_.max_slots));
        std::vector<uint16_t*> kptrs(static_cast<size_t>(opts_.max_slots));
        std::vector<uint16_t*> vptrs(static_cast<size_t>(opts_.max_slots));
        for (int32_t s = 0; s < opts_.max_slots; ++s) {
          if (!alloc_device_slice(ring_bytes, dev_kv_.ds_slot_k[li][static_cast<size_t>(s)], err) ||
              !alloc_device_slice(ring_bytes, dev_kv_.ds_slot_v[li][static_cast<size_t>(s)], err)) {
            return false;
          }
          kptrs[static_cast<size_t>(s)] =
              static_cast<uint16_t*>(dev_kv_.ds_slot_k[li][static_cast<size_t>(s)].dev_ptr);
          vptrs[static_cast<size_t>(s)] =
              static_cast<uint16_t*>(dev_kv_.ds_slot_v[li][static_cast<size_t>(s)].dev_ptr);
        }
        if (!copy_bytes_to_slice(kptrs.data(), kptrs.size() * sizeof(uint16_t*),
                                 dev_kv_.ds_k_ptrs[li], err) ||
            !copy_bytes_to_slice(vptrs.data(), vptrs.size() * sizeof(uint16_t*),
                                 dev_kv_.ds_v_ptrs[li], err)) {
          return false;
        }
      }
    }

    (void)hipMemcpyAsync(dev_scratch_.ds_slots.dev_ptr, h_slots.data(),
                         static_cast<size_t>(K) * sizeof(int32_t), hipMemcpyHostToDevice, hip_stream_);
    (void)hipMemcpyAsync(dev_scratch_.ds_anchor_toks.dev_ptr, h_toks.data(),
                         static_cast<size_t>(K) * sizeof(int32_t), hipMemcpyHostToDevice, hip_stream_);
    (void)hipMemcpyAsync(dev_scratch_.ds_anchor_pos.dev_ptr, h_pos.data(),
                         static_cast<size_t>(K) * sizeof(int32_t), hipMemcpyHostToDevice, hip_stream_);
    (void)hipMemcpyAsync(dev_scratch_.ds_temps.dev_ptr, h_temps.data(),
                         static_cast<size_t>(K) * sizeof(float), hipMemcpyHostToDevice, hip_stream_);
    (void)hipMemcpyAsync(dev_scratch_.ds_uniforms.dev_ptr, h_unifs.data(),
                         static_cast<size_t>(K) * sizeof(double), hipMemcpyHostToDevice, hip_stream_);

    const int32_t full_splits = hip_dspark::select_dspark_full_splits(K, max_pos);
    const auto gkey = hip_dspark::make_dspark_graph_key(K, max_draft, any_stochastic, full_splits);
    const uint64_t pgen = kv_mgr_ ? kv_mgr_->ptr_gen() : 1u;

    auto launch_body = [&]() {
      auto* d_x = static_cast<float*>(dev_scratch_.ds_x.dev_ptr);
      auto* d_x_bf16 = static_cast<uint16_t*>(dev_scratch_.ds_x_bf16.dev_ptr);
      auto* d_qkv = static_cast<float*>(dev_scratch_.ds_qkv.dev_ptr);
      auto* d_q = static_cast<float*>(dev_scratch_.ds_q.dev_ptr);
      auto* d_k = static_cast<float*>(dev_scratch_.ds_k.dev_ptr);
      auto* d_v = static_cast<float*>(dev_scratch_.ds_v.dev_ptr);
      auto* d_attn = static_cast<float*>(dev_scratch_.ds_attn.dev_ptr);
      auto* d_proj = static_cast<float*>(dev_scratch_.ds_proj.dev_ptr);
      auto* d_gate = static_cast<float*>(dev_scratch_.ds_gate.dev_ptr);
      auto* d_up = static_cast<float*>(dev_scratch_.ds_up.dev_ptr);
      auto* d_mid = static_cast<float*>(dev_scratch_.ds_mid.dev_ptr);

      hipLaunchKernelGGL(
          hip_dspark::hip_kernels::k_embed_interleave_masks_multi,
          dim3(static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(B_tot)),
          dim3(256), 0, hip_stream_,
          static_cast<const uint16_t*>(dev_model_.token_embd.dev_ptr),
          static_cast<const float*>(dev_dspark_.mask_embd.dev_ptr),
          static_cast<const int32_t*>(dev_scratch_.ds_anchor_toks.dev_ptr),
          d_x, K, D);

      const size_t total_bd = static_cast<size_t>(B_tot) * static_cast<size_t>(D);
      const size_t total_bi = static_cast<size_t>(B_tot) * static_cast<size_t>(inter);
      for (int32_t l = 0; l < hip_dspark::kDSparkLayers; ++l) {
        const auto& dl = dev_dspark_.layers[static_cast<size_t>(l)];
        hipLaunchKernelGGL(
            hip_ops::k_rmsnorm_f32, dim3(static_cast<uint32_t>(B_tot)), dim3(256), 0, hip_stream_,
            d_x, static_cast<const float*>(dl.attn_norm.dev_ptr), d_proj, B_tot, D, arch_.rms_eps);
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_f32_to_bf16,
            dim3(static_cast<uint32_t>((total_bd + 255u) / 256u)), dim3(256), 0, hip_stream_,
            d_proj, d_x_bf16, total_bd);
        hipLaunchKernelGGL(
            hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm,
            dim3(static_cast<uint32_t>((qkv_dim + 31) / 32),
                 static_cast<uint32_t>((B_tot + 31) / 32)),
            dim3(128), 0, hip_stream_,
            static_cast<const uint16_t*>(dl.w_qkv.dev_ptr), d_x_bf16, nullptr,
            d_qkv, B_tot, qkv_dim, D);
        hipLaunchKernelGGL(
            hip_dspark::hip_kernels::k_dspark_split_qkv_norm_rope_multi,
            dim3(static_cast<uint32_t>(H + 2 * KV), static_cast<uint32_t>(B_tot)),
            dim3(128), 0, hip_stream_,
            d_qkv, static_cast<const float*>(dl.q_norm.dev_ptr),
            static_cast<const float*>(dl.k_norm.dev_ptr),
            static_cast<const int32_t*>(dev_scratch_.ds_anchor_pos.dev_ptr),
            d_q, d_k, d_v, H, KV, hd, arch_.rms_eps, dspark_arch_.rope_theta);

        auto* ck_ptrs = static_cast<uint16_t* const*>(dev_kv_.ds_k_ptrs[static_cast<size_t>(l)].dev_ptr);
        auto* cv_ptrs = static_cast<uint16_t* const*>(dev_kv_.ds_v_ptrs[static_cast<size_t>(l)].dev_ptr);
        const int32_t swa_w = dl.is_swa ? dspark_arch_.swa_window : 0;
        const int32_t sp = dl.is_swa ? 1 : full_splits;
        if (sp == 16) {
          launch_dspark_pair_attn_hip<16>(d_q, ck_ptrs, cv_ptrs, d_k, d_v, d_attn, K, B_tot, H, KV, swa_w);
        } else if (sp == 8) {
          launch_dspark_pair_attn_hip<8>(d_q, ck_ptrs, cv_ptrs, d_k, d_v, d_attn, K, B_tot, H, KV, swa_w);
        } else if (sp == 4) {
          launch_dspark_pair_attn_hip<4>(d_q, ck_ptrs, cv_ptrs, d_k, d_v, d_attn, K, B_tot, H, KV, swa_w);
        } else {
          launch_dspark_pair_attn_hip<1>(d_q, ck_ptrs, cv_ptrs, d_k, d_v, d_attn, K, B_tot, H, KV, swa_w);
        }

        const size_t total_bq = static_cast<size_t>(B_tot) * static_cast<size_t>(q_dim);
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_f32_to_bf16,
            dim3(static_cast<uint32_t>((total_bq + 255u) / 256u)), dim3(256), 0, hip_stream_,
            d_attn, d_x_bf16, total_bq);
        hipLaunchKernelGGL(
            hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm,
            dim3(static_cast<uint32_t>((D + 31) / 32), static_cast<uint32_t>((B_tot + 31) / 32)),
            dim3(128), 0, hip_stream_,
            static_cast<const uint16_t*>(dl.w_o.dev_ptr), d_x_bf16, nullptr,
            d_proj, B_tot, D, q_dim);
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_vec_add_f32,
            dim3(static_cast<uint32_t>((total_bd + 255u) / 256u)), dim3(256), 0, hip_stream_,
            d_x, d_proj, total_bd);

        hipLaunchKernelGGL(
            hip_ops::k_rmsnorm_f32, dim3(static_cast<uint32_t>(B_tot)), dim3(256), 0, hip_stream_,
            d_x, static_cast<const float*>(dl.ffn_norm.dev_ptr), d_proj, B_tot, D, arch_.rms_eps);
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_f32_to_bf16,
            dim3(static_cast<uint32_t>((total_bd + 255u) / 256u)), dim3(256), 0, hip_stream_,
            d_proj, d_x_bf16, total_bd);
        hipLaunchKernelGGL(
            hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm,
            dim3(static_cast<uint32_t>((inter + 31) / 32), static_cast<uint32_t>((B_tot + 31) / 32)),
            dim3(128), 0, hip_stream_,
            static_cast<const uint16_t*>(dl.w_gate.dev_ptr), d_x_bf16, nullptr,
            d_gate, B_tot, inter, D);
        hipLaunchKernelGGL(
            hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm,
            dim3(static_cast<uint32_t>((inter + 31) / 32), static_cast<uint32_t>((B_tot + 31) / 32)),
            dim3(128), 0, hip_stream_,
            static_cast<const uint16_t*>(dl.w_up.dev_ptr), d_x_bf16, nullptr,
            d_up, B_tot, inter, D);
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_swiglu_f32,
            dim3(static_cast<uint32_t>((total_bi + 255u) / 256u)), dim3(256), 0, hip_stream_,
            d_gate, d_up, d_mid, total_bi);
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_f32_to_bf16,
            dim3(static_cast<uint32_t>((total_bi + 255u) / 256u)), dim3(256), 0, hip_stream_,
            d_mid, d_x_bf16, total_bi);
        hipLaunchKernelGGL(
            hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm,
            dim3(static_cast<uint32_t>((D + 31) / 32), static_cast<uint32_t>((B_tot + 31) / 32)),
            dim3(128), 0, hip_stream_,
            static_cast<const uint16_t*>(dl.w_down.dev_ptr), d_x_bf16, nullptr,
            d_proj, B_tot, D, inter);
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_vec_add_f32,
            dim3(static_cast<uint32_t>((total_bd + 255u) / 256u)), dim3(256), 0, hip_stream_,
            d_x, d_proj, total_bd);
      }

      // Shared BF16 unembed screen + candidate rescore + per-owner screened draw.
      hipLaunchKernelGGL(
          HIP_KERNEL_NAME(hip_dspark::hip_kernels::k_dspark_unembed_screen_multi<8>),
          dim3(static_cast<uint32_t>((arch_.vocab_size + 7) / 8)), dim3(256), 0, hip_stream_,
          static_cast<const uint16_t*>(dev_model_.output_weight.dev_ptr),
          d_x, static_cast<float*>(dev_scratch_.ds_scr_logits.dev_ptr),
          arch_.vocab_size, D);
      constexpr int32_t kC = 512;
      for (int32_t step = 0; step < max_draft; ++step) {
        hipLaunchKernelGGL(
            hip_dspark::hip_kernels::k_dspark_cand_rescore_multi,
            dim3(static_cast<uint32_t>((kC + 7) / 8), static_cast<uint32_t>(K)),
            dim3(256), 0, hip_stream_,
            static_cast<const uint16_t*>(dev_model_.output_weight.dev_ptr),
            static_cast<const int32_t*>(dev_scratch_.ds_cand_ids.dev_ptr),
            static_cast<const float*>(dev_scratch_.ds_cand_base.dev_ptr),
            static_cast<const float*>(dev_scratch_.ds_corr.dev_ptr),
            static_cast<float*>(dev_scratch_.ds_cand_out.dev_ptr),
            K, kC, D);
        hipLaunchKernelGGL(
            engine_hip_kernels::k_engine_dspark_screened_draw,
            dim3(static_cast<uint32_t>(K)), dim3(256), 0, hip_stream_,
            static_cast<const int32_t*>(dev_scratch_.ds_cand_ids.dev_ptr),
            static_cast<const float*>(dev_scratch_.ds_cand_out.dev_ptr),
            static_cast<const float*>(dev_scratch_.ds_temps.dev_ptr),
            static_cast<const double*>(dev_scratch_.ds_uniforms.dev_ptr),
            static_cast<int32_t*>(dev_scratch_.ds_out_tokens.dev_ptr),
            K, kC, step, max_draft);
      }
    };

    auto ghit = hip_dspark_graph_cache_.lookup(gkey, pgen);
    if (opts_.enable_hip_graphs && ghit.has_value()) {
      (void)hipGraphLaunch(*ghit, hip_stream_);
      out.graph_replayed = true;
    } else if (opts_.enable_hip_graphs &&
               hipStreamBeginCapture(hip_stream_, hipStreamCaptureModeRelaxed) == hipSuccess) {
      launch_body();
      hipGraph_t g = nullptr;
      if (hipStreamEndCapture(hip_stream_, &g) == hipSuccess && g) {
        hipGraphExec_t exec = nullptr;
        if (hipGraphInstantiate(&exec, g, nullptr, nullptr, 0) == hipSuccess && exec) {
          hip_dspark_graph_cache_.insert(gkey, exec, pgen);
          (void)hipGraphLaunch(exec, hip_stream_);
        }
        (void)hipGraphDestroy(g);
      }
      out.graph_replayed = false;
    } else {
      launch_body();
      out.graph_replayed = false;
    }

    std::vector<int32_t> h_out(static_cast<size_t>(K * max_draft), 0);
    (void)hipMemcpyAsync(h_out.data(), dev_scratch_.ds_out_tokens.dev_ptr,
                         h_out.size() * sizeof(int32_t), hipMemcpyDeviceToHost, hip_stream_);
    const hipError_t sync_err = hipStreamSynchronize(hip_stream_);
    if (sync_err != hipSuccess) {
      err = std::string("VellumHipEngine::run_hip_dspark_draft_many sync failed: ") +
            hipGetErrorString(sync_err);
      return false;
    }

    out.count = K;
    for (int32_t si = 0; si < K; ++si) {
      auto& r = out.owners[static_cast<size_t>(si)];
      r = {};
      r.slot = h_slots[static_cast<size_t>(si)];
      r.n_drafted = req.owners[static_cast<size_t>(si)].max_draft;
      r.valid = true;
      for (int32_t t = 0; t < r.n_drafted; ++t) {
        r.tokens[static_cast<size_t>(t)] =
            h_out[static_cast<size_t>(si * max_draft + t)];
      }
    }
    return true;
  }
#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

  bool run_synthetic_mixed_frame(
      const VellumSyntheticModelSpec& model,
      const VellumMixedFrame& frame,
      VellumForwardOutput& out,
      std::string& err) {
    const int32_t M_dec = frame.total_decode_rows();
    const int32_t M_pf = frame.total_prefill_rows();
    const int32_t M = M_dec + M_pf;
    const int32_t D = arch_.hidden;
    const int32_t H = arch_.n_q_heads;
    const int32_t KV = arch_.n_kv_heads;
    const int32_t hd = arch_.head_dim;
    const int32_t q_dim = H * hd;
    const int32_t kv_dim = KV * hd;

    std::vector<int32_t> flat_tokens;
    flat_tokens.reserve(static_cast<size_t>(M));
    std::vector<hip_ops::QrkvRowMeta> row_meta;
    row_meta.reserve(static_cast<size_t>(M));
    std::vector<hip_ops::ShortConvSpanDesc> dec_spans;
    std::vector<hip_ops::ShortConvSpanDesc> pf_spans;

    int32_t row_cursor = 0;
    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      const auto& d = frame.decode[static_cast<size_t>(i)];
      dec_spans.push_back(hip_ops::ShortConvSpanDesc{d.slot, row_cursor, d.n_rows});
      for (int32_t r = 0; r < d.n_rows; ++r) {
        flat_tokens.push_back(d.tokens[static_cast<size_t>(r)]);
        row_meta.push_back(hip_ops::QrkvRowMeta{d.slot, d.first_pos + r});
      }
      row_cursor += d.n_rows;
    }
    for (int32_t i = 0; i < frame.prefill_owners; ++i) {
      const auto& p = frame.prefill[static_cast<size_t>(i)];
      pf_spans.push_back(hip_ops::ShortConvSpanDesc{p.slot, row_cursor, p.n_rows});
      for (int32_t r = 0; r < p.n_rows; ++r) {
        flat_tokens.push_back(p.tokens[static_cast<size_t>(r)]);
        row_meta.push_back(hip_ops::QrkvRowMeta{p.slot, p.first_pos + r});
      }
      row_cursor += p.n_rows;
    }

    std::vector<float> hidden(static_cast<size_t>(M * D), 0.0f);
    for (int32_t m = 0; m < M; ++m) {
      const int32_t tok = flat_tokens[static_cast<size_t>(m)];
      if (tok < 0 || tok >= arch_.vocab_size) {
        err = "VellumHipEngine: token id out of vocab range";
        return false;
      }
      const uint16_t* erow =
          model.token_embd_bf16 + static_cast<size_t>(tok) * static_cast<size_t>(D);
      float* dst = hidden.data() + static_cast<size_t>(m * D);
      for (int32_t d = 0; d < D; ++d) dst[d] = quant::bf16_to_f32(erow[d]);
    }
    if (model.token_embd_norm) {
      hip_ops::rmsnorm_host(hidden.data(), model.token_embd_norm, hidden.data(), M, D, arch_.rms_eps);
    }

    std::vector<float> norm_buf(static_cast<size_t>(M * D), 0.0f);
    std::vector<float> q_raw(static_cast<size_t>(M * q_dim), 0.0f);
    std::vector<float> k_raw(static_cast<size_t>(M * kv_dim), 0.0f);
    std::vector<float> v_raw(static_cast<size_t>(M * kv_dim), 0.0f);
    std::vector<float> k_conv_out(static_cast<size_t>(M * kv_dim), 0.0f);
    std::vector<float> v_conv_out(static_cast<size_t>(M * kv_dim), 0.0f);
    std::vector<float> q_normed(static_cast<size_t>(M * q_dim), 0.0f);
    std::vector<float> gate_buf(static_cast<size_t>(M * q_dim), 0.0f);
    std::vector<float> r_raw(static_cast<size_t>(M * H * arch_.d_rel), 0.0f);
    std::vector<float> r_clipped(static_cast<size_t>(M * H * arch_.d_rel), 0.0f);
    std::vector<float> attn_out(static_cast<size_t>(M * q_dim), 0.0f);
    std::vector<float> o_proj(static_cast<size_t>(M * D), 0.0f);
    std::vector<float> post_conv(static_cast<size_t>(M * D), 0.0f);
    std::vector<float> router_logits(static_cast<size_t>(M * arch_.n_experts), 0.0f);
    std::vector<int32_t> topk_ids(static_cast<size_t>(M * arch_.top_k), 0);
    std::vector<float> topk_weights(static_cast<size_t>(M * arch_.top_k), 0.0f);
    std::vector<float> moe_out(static_cast<size_t>(M * D), 0.0f);

    std::array<std::vector<float>, kVellumDSparkTapCount> captured_taps;
    std::array<bool, kVellumDSparkTapCount> tap_captured{false, false, false, false};

    for (const auto& ve : visits_) {
      const auto& lw = model.layers[static_cast<size_t>(ve.phys_layer)];

      hip_ops::rmsnorm_host(hidden.data(), lw.attn_norm, norm_buf.data(), M, D, arch_.rms_eps);
      hip_gemm_moe::host_bf16_linear(lw.w_q, norm_buf.data(), nullptr, q_raw.data(), M, q_dim, D);
      hip_gemm_moe::host_bf16_kv_coissue(
          lw.w_k, lw.w_v, norm_buf.data(), k_raw.data(), v_raw.data(), M, kv_dim, kv_dim, D);
      const float* gate_ptr = nullptr;
      if (lw.w_gate) {
        hip_gemm_moe::host_bf16_linear(
            lw.w_gate, norm_buf.data(), nullptr, gate_buf.data(), M, q_dim, D);
        gate_ptr = gate_buf.data();
      }
      const float* r_in_ptr = nullptr;
      float* r_out_ptr = nullptr;
      if (lw.w_rel && lw.rel_bias) {
        hip_gemm_moe::host_bf16_linear(
            lw.w_rel, norm_buf.data(), nullptr, r_raw.data(), M, H * arch_.d_rel, D);
        r_in_ptr = r_raw.data();
        r_out_ptr = r_clipped.data();
      }

      const float* k_for_kv = k_raw.data();
      const float* v_for_kv = v_raw.data();
      if (lw.k_conv && lw.v_conv) {
        if (!dec_spans.empty()) {
          hip_ops::shortconv4_decode_verify_batch_host(
              k_raw.data(), k_conv_out.data(), lw.k_conv, nullptr, kv_dim,
              ve.visit_idx, dec_spans, *sconv_k_, trace_k_.get());
          hip_ops::shortconv4_decode_verify_batch_host(
              v_raw.data(), v_conv_out.data(), lw.v_conv, nullptr, kv_dim,
              ve.visit_idx, dec_spans, *sconv_v_, trace_v_.get());
        }
        if (!pf_spans.empty()) {
          hip_ops::shortconv4_prefill_multi_host(
              k_raw.data(), k_conv_out.data(), lw.k_conv, nullptr, kv_dim,
              ve.visit_idx, pf_spans, *sconv_k_);
          hip_ops::shortconv4_prefill_multi_host(
              v_raw.data(), v_conv_out.data(), lw.v_conv, nullptr, kv_dim,
              ve.visit_idx, pf_spans, *sconv_v_);
        }
        k_for_kv = k_conv_out.data();
        v_for_kv = v_conv_out.data();
      }

      hip_ops::QrkvConfig qrkv_cfg{};
      qrkv_cfg.n_q_heads = H;
      qrkv_cfg.n_kv_heads = KV;
      qrkv_cfg.head_dim = hd;
      qrkv_cfg.d_rel = arch_.d_rel;
      qrkv_cfg.rel_extent = arch_.rel_extent;
      qrkv_cfg.rms_eps = arch_.rms_eps;
      qrkv_cfg.qk_l2_clip = arch_.qk_l2_clip;
      qrkv_cfg.rel_l2_clip = arch_.rel_l2_clip;
      qrkv_cfg.is_global = !ve.is_swa;
      qrkv_cfg.visit_pool_idx = ve.pool_visit_idx;
      hip_ops::qrkv_norm_clip_store_host(
          qrkv_cfg, row_meta, q_raw.data(), k_for_kv, v_for_kv, r_in_ptr,
          nullptr, nullptr, nullptr, nullptr, nullptr,
          q_normed.data(), r_out_ptr, nullptr, kv_mgr_.get());

      hip_attn::VellumAttentionConfig attn_cfg{};
      attn_cfg.n_q_heads = H;
      attn_cfg.n_kv_heads = KV;
      attn_cfg.head_dim = hd;
      attn_cfg.swa_window = arch_.swa_window;
      attn_cfg.swa_ring_tokens = arch_.swa_ring;
      attn_cfg.d_rel = arch_.d_rel;
      attn_cfg.rel_extent = arch_.rel_extent;
      attn_cfg.is_global = !ve.is_swa;
      attn_cfg.visit_pool_idx = ve.pool_visit_idx;
      std::vector<float> sink_all;
      const float* sink_ptr = nullptr;
      if (lw.sink_logits) {
        sink_all.resize(static_cast<size_t>(M * H));
        for (int32_t m = 0; m < M; ++m) {
          std::memcpy(sink_all.data() + static_cast<size_t>(m * H),
                      lw.sink_logits, static_cast<size_t>(H) * sizeof(float));
        }
        sink_ptr = sink_all.data();
      }
      hip_attn::flash_attn_mixed_frame_host(
          attn_cfg, frame, q_normed.data(), *kv_mgr_, nullptr,
          r_out_ptr, lw.rel_bias, sink_ptr, gate_ptr, /*global_splits=*/4, attn_out.data());

      hip_gemm_moe::host_bf16_linear(lw.w_o, attn_out.data(), nullptr, o_proj.data(), M, D, q_dim);
      const float* attn_res_add = o_proj.data();
      if (lw.post_attn_conv) {
        if (!dec_spans.empty()) {
          hip_ops::shortconv4_decode_verify_batch_host(
              o_proj.data(), post_conv.data(), lw.post_attn_conv, nullptr, D,
              ve.visit_idx, dec_spans, *sconv_post_attn_, trace_post_attn_.get());
        }
        if (!pf_spans.empty()) {
          hip_ops::shortconv4_prefill_multi_host(
              o_proj.data(), post_conv.data(), lw.post_attn_conv, nullptr, D,
              ve.visit_idx, pf_spans, *sconv_post_attn_);
        }
        attn_res_add = post_conv.data();
      }
      for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += attn_res_add[i];

      hip_ops::rmsnorm_host(hidden.data(), lw.ffn_norm, norm_buf.data(), M, D, arch_.rms_eps);
      hip_gemm_moe::host_bf16_linear(
          lw.w_router, norm_buf.data(), nullptr, router_logits.data(), M, arch_.n_experts, D);
      if (!hip_gemm_moe::host_router_top8_sigmoid_bias(
              router_logits.data(), lw.router_bias, topk_ids.data(), topk_weights.data(), M,
              hip_gemm_moe::RouterConfig{arch_.n_experts, arch_.top_k, arch_.route_scale})) {
        err = "VellumHipEngine: router failed";
        return false;
      }
      const auto plan = hip_gemm_moe::host_build_expert_buckets(
          topk_ids.data(), M, arch_.n_experts, arch_.top_k, 16);
      hip_gemm_moe::MixAExpertLayerView moe_layer{};
      moe_layer.gu_fmt = lw.gu_fmt;
      moe_layer.dn_fmt = lw.dn_fmt;
      moe_layer.hidden = D;
      moe_layer.logical_inter = arch_.inter;
      moe_layer.stored_dn_inter = arch_.stored_down_inter;
      moe_layer.n_experts = arch_.n_experts;
      moe_layer.top_k = arch_.top_k;
      moe_layer.gu_base = lw.gu_exps;
      moe_layer.gu_expert_stride = lw.gu_expert_stride;
      moe_layer.dn_base = lw.dn_exps;
      moe_layer.dn_expert_stride = lw.dn_expert_stride;
      moe_layer.iq2s_cb = iq2s_cb_;
      moe_layer.iq3s_cb = iq3s_cb_;
      if (!hip_gemm_moe::host_moe_grouped_w13_situ_w2_reduce(
              moe_layer, norm_buf.data(), topk_weights.data(), plan, moe_out.data())) {
        err = "VellumHipEngine: grouped MoE failed";
        return false;
      }
      const float* ffn_res_add = moe_out.data();
      if (lw.post_ffn_conv) {
        if (!dec_spans.empty()) {
          hip_ops::shortconv4_decode_verify_batch_host(
              moe_out.data(), post_conv.data(), lw.post_ffn_conv, nullptr, D,
              ve.visit_idx, dec_spans, *sconv_post_ffn_, trace_post_ffn_.get());
        }
        if (!pf_spans.empty()) {
          hip_ops::shortconv4_prefill_multi_host(
              moe_out.data(), post_conv.data(), lw.post_ffn_conv, nullptr, D,
              ve.visit_idx, pf_spans, *sconv_post_ffn_);
        }
        ffn_res_add = post_conv.data();
      }
      for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += ffn_res_add[i];

      if (dspark_loaded_ && out.capture_dspark_taps && synthetic_dspark_.has_value()) {
        for (size_t ti = 0; ti < kVellumDSparkTapCount; ++ti) {
          const int32_t target_v = dspark_arch_.tap_visits[ti] % std::max(1, arch_.n_visits);
          if (ve.visit_idx == target_v) {
            captured_taps[ti] = hidden;
            tap_captured[ti] = true;
          }
        }
      }
    }

    if (dspark_loaded_ && out.capture_dspark_taps && synthetic_dspark_.has_value() &&
        tap_captured[0] && tap_captured[1] && tap_captured[2] && tap_captured[3]) {
      for (int32_t m = 0; m < M; ++m) {
        const int32_t sl = row_meta[static_cast<size_t>(m)].slot;
        const int32_t pos = row_meta[static_cast<size_t>(m)].pos;
        if (sl >= 0 && static_cast<size_t>(sl) < dspark_slots_.size() &&
            pos < dspark_slots_[static_cast<size_t>(sl)].max_ctx) {
          const size_t off = static_cast<size_t>(m * D);
          (void)hip_dspark::host_scatter_dspark_context(
              *synthetic_dspark_, dspark_slots_[static_cast<size_t>(sl)], pos,
              {captured_taps[0].data() + off, captured_taps[1].data() + off,
               captured_taps[2].data() + off, captured_taps[3].data() + off});
        }
      }
    }

    const auto want_rows = hip_ops::build_want_logits_indices(frame);
    if (!want_rows.empty()) {
      hip_ops::final_norm_unembed_softcap_host(
          hidden.data(), M, want_rows, model.output_norm, model.output_weight,
          model.output_fmt, D, arch_.vocab_size, out.logits.data(),
          arch_.rms_eps, arch_.logit_softcap);
    }

    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      const auto& d = frame.decode[static_cast<size_t>(i)];
      if (!kv_mgr_->advance_tokens(d.slot, d.first_pos + d.n_rows, err)) return false;
    }
    for (int32_t i = 0; i < frame.prefill_owners; ++i) {
      const auto& p = frame.prefill[static_cast<size_t>(i)];
      if (!kv_mgr_->advance_tokens(p.slot, p.first_pos + p.n_rows, err)) return false;
    }
    return true;
  }

  VellumHipInitOptions opts_{};
  VellumArchConfig arch_{};
  VellumDSparkConfig dspark_arch_{};
  VellumHipDeviceInfo dev_info_{};
  VellumDeviceUploadStats upload_stats_{};
  bool initialized_ = false;
  bool hip_device_active_ = false;
  bool model_loaded_ = false;
  bool dspark_loaded_ = false;

  std::span<const uint64_t, quant::kIq2SCodebookSize> iq2s_cb_ =
      quant::gguf_iq2s_format_codebook();
  std::span<const uint32_t, quant::kIq3SCodebookSize> iq3s_cb_ =
      quant::gguf_iq3s_format_codebook();

  std::vector<VisitEntry> visits_{};
  int32_t n_swa_visits_ = 0;
  int32_t n_global_visits_ = 0;

  std::unique_ptr<hip_arena::UmaSlabArena> uma_arena_{};
  std::unique_ptr<hip_arena::VellumPagedKvManager> kv_mgr_{};
  std::unique_ptr<hip_arena::VellumShortConvHistoryPool> sconv_k_{};
  std::unique_ptr<hip_arena::VellumShortConvHistoryPool> sconv_v_{};
  std::unique_ptr<hip_arena::VellumShortConvHistoryPool> sconv_post_attn_{};
  std::unique_ptr<hip_arena::VellumShortConvHistoryPool> sconv_post_ffn_{};
  std::unique_ptr<hip_ops::ShortConvVisitTrace> trace_k_{};
  std::unique_ptr<hip_ops::ShortConvVisitTrace> trace_v_{};
  std::unique_ptr<hip_ops::ShortConvVisitTrace> trace_post_attn_{};
  std::unique_ptr<hip_ops::ShortConvVisitTrace> trace_post_ffn_{};

  hip_arena::VellumGraphCache<void*> forward_graph_cache_{64};
  uintptr_t next_graph_id_ = 1;

  hip_arena::UmaSlice dev_iq2s_cb_{};
  hip_arena::UmaSlice dev_iq3s_cb_{};
  DeviceModelWeights dev_model_{};
  DeviceDSparkWeights dev_dspark_{};
  DeviceKvState dev_kv_{};
  DeviceScratchState dev_scratch_{};

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  hipStream_t hip_stream_ = nullptr;
  hip_arena::VellumGraphCache<hipGraphExec_t> hip_fwd_graph_cache_{
      64, [](hipGraphExec_t e) { if (e) (void)hipGraphExecDestroy(e); }};
  hip_arena::VellumGraphCache<hipGraphExec_t> hip_dspark_graph_cache_{
      64, [](hipGraphExec_t e) { if (e) (void)hipGraphExecDestroy(e); }};
#endif

  std::unique_ptr<GgufDocument> model_doc_{};
  std::unique_ptr<VellumModelWeights> gguf_model_{};

  std::unique_ptr<GgufDocument> dspark_doc_{};
  std::unique_ptr<VellumDSparkWeights> gguf_dspark_{};

  std::optional<VellumSyntheticModelSpec> synthetic_model_{};
  std::optional<hip_dspark::DSparkWeightsView> synthetic_dspark_{};
  std::vector<hip_dspark::DSparkSlotContext> dspark_slots_{};
  hip_dspark::DSparkBatchRunner dspark_runner_{64};
};

[[nodiscard]] inline std::unique_ptr<VellumHipBackend> make_vellum_hip_engine() {
  return std::make_unique<VellumHipEngine>();
}

}  // namespace kps::keel
