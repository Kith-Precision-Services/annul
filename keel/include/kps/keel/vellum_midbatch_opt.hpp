// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Clean-Room Concurrency & Mid-Batch (M = 8..112) Optimization Kernels.
//
// Closes the gfx1151 (Wave32) concurrency scaling cliffs across C = 8..28 slots:
//   1. Batched commit_slots_many kernels (FP16 KV, TQ4/TQ8 KV, 4-buffer ShortConv4)
//      replacing up to 4,144 tiny per-slot/visit/node dispatches with 1..3 launches.
//   2. Mid-batch MessageGate BF16 WMMA kernels (16x64 & 32x64, <= 20 KiB LDS),
//      covering shared-cur SWA, norm+down (1/3 slabs & Split-K), msg_add, and up_combine
//      so M = 8..112 never falls back to multi-pass multirow or hits the M >= 128 cliff.
//   3. Mid-batch QKV & O-proj 32x64 BF16/Q8_0 Fused6 WMMA (direct FP32 or BF16 input,
//      zero standalone f32_to_bf16 launch) + fused 32x64 W_o + ShortConv4 decode (M <= 32).
//   4. Mid-batch MoE M <= 128 Top-8 router+tickets builder + compact 16x64 / 32x64
//      SOA BF16 WMMA W13 (IQ2_S, IQ3_S, IQ2_XXS) & W2 (IQ3_S, IQ2_S) kernels
//      (<= 21 KiB LDS, zero spills, 100% warp efficiency at low per-expert counts).
//
// Host-compilable POD descriptors; device kernels guarded under HIP/CUDA macros.

#pragma once

#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/inkwell_moe_soa_fdot2.hpp"
#include "kps/keel/vellum_hip_backend.hpp"
#include "kps/keel/vellum_hip_gemm_moe.hpp"
#include "kps/keel/vellum_hip_ops.hpp"
#include "kps/keel/vellum_moe_soa.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)
#include "kps/keel/gpu_compat.hpp"
#endif

namespace kps::keel::midbatch_opt {

inline constexpr int32_t kMaxCommitSlotsPerBatch = 32;
inline constexpr int32_t kMaxCommitVisits = 64;

// Compact per-slot commit item packed into inline kernargs (28 B, 4-byte aligned).
struct MidbatchSlotCommitItem {
  int32_t slot = -1;
  int32_t snap_seq_len = 0;
  int8_t trace_idx = -1;  // < 0 => skip ShortConv4 commit; 0..16 => commit trace slot
  int8_t path_len = 0;    // > 1 => compact path_nodes[1 .. path_len - 1]
  std::array<int8_t, kVellumMaxDecodeRowsPerOwner> path_nodes{};
  uint8_t pad[2]{};
};
static_assert(std::is_trivially_copyable_v<MidbatchSlotCommitItem>);
static_assert(sizeof(MidbatchSlotCommitItem) == 28u);

struct MidbatchCommitBatch {
  int32_t count = 0;  // 1..kMaxCommitSlotsPerBatch
  std::array<MidbatchSlotCommitItem, kMaxCommitSlotsPerBatch> items{};
};
static_assert(std::is_trivially_copyable_v<MidbatchCommitBatch>);

struct MidbatchCommitPtTable {
  std::array<const int32_t*, kMaxCommitVisits> pt{};
};
static_assert(std::is_trivially_copyable_v<MidbatchCommitPtTable>);

struct MidbatchMsgGateQkvSlabs {
  const float* h_cur[3]{};
  const uint16_t* h_cur_bf16[3]{};
  const float* h_msg[3]{};
  const uint16_t* h_msg_bf16[3]{};
  const uint16_t* w_down[3]{};
  float* z_out[3]{};
};
static_assert(std::is_trivially_copyable_v<MidbatchMsgGateQkvSlabs>);

struct MidbatchMsgGateUpSlabs {
  const float* h_cur[3]{};
  const uint16_t* h_cur_bf16[3]{};
  const float* h_msg[3]{};
  const uint16_t* h_msg_bf16[3]{};
  const float* z_f32[3]{};
  const uint16_t* w_forget[3]{};
  const uint16_t* w_gain[3]{};
  uint16_t* out_bf16[3]{};
  float* out_f32[3]{};
};
static_assert(std::is_trivially_copyable_v<MidbatchMsgGateUpSlabs>);

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

namespace hip_kernels {

using bf16_vec16_t = kps::keel::gpu_compat::bf16_vec16_t;
using f32_vec8_t = kps::keel::gpu_compat::f32_vec8_t;

// ---------------------------------------------------------------------------
// 0. Shared Device Primitives (defined once, composed downstream)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float mid_bf16_to_f32(uint16_t b) noexcept {
  return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ uint16_t mid_f32_to_bf16(float f) noexcept {
  return hip_gemm_moe::hip_kernels::dev_f32_to_bf16(f);
}

__device__ __forceinline__ uint32_t mid_pack_bf16_pair(float a, float b) noexcept {
  return hip_gemm_moe::hip_kernels::dev_pack_bf16_pair(a, b);
}

__device__ __forceinline__ uint4 mid_pack_bf16_u4(const float4& v0, const float4& v1) noexcept {
  return make_uint4(
      mid_pack_bf16_pair(v0.x, v0.y),
      mid_pack_bf16_pair(v0.z, v0.w),
      mid_pack_bf16_pair(v1.x, v1.y),
      mid_pack_bf16_pair(v1.z, v1.w));
}

__device__ __forceinline__ float mid_f16_to_f32(uint16_t h) noexcept {
  return hip_gemm_moe::hip_kernels::dev_f16_to_f32(h);
}

__device__ __forceinline__ float mid_fast_tanh(float x) noexcept {
  const float e = __expf(-2.0f * x);
  return (1.0f - e) / (1.0f + e);
}

__device__ __forceinline__ float mid_warp_sum32(float v) noexcept {
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    v += __shfl_xor(v, off, 32);
  }
  return v;
}

__device__ __forceinline__ void mid_lds_barrier() noexcept {
  hip_gemm_moe::hip_kernels::lds_wg_barrier();
}

__device__ __forceinline__ bf16_vec16_t mid_ld_frag16(const uint16_t* p) noexcept {
  return hip_gemm_moe::hip_kernels::ld_bf16_frag16(p);
}

__device__ __forceinline__ bf16_vec16_t mid_ld_frag16_2x8(
    const uint16_t* p0, const uint16_t* p1) noexcept {
  return hip_gemm_moe::hip_kernels::ld_bf16_frag16_2x8(p0, p1);
}

__device__ __forceinline__ f32_vec8_t mid_wmma_bf16(
    bf16_vec16_t a, bf16_vec16_t b, f32_vec8_t c) noexcept {
  return hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(a, b, c);
}

__device__ __forceinline__ void mid_acc_ss_bf16(const uint4& u, float& ss) noexcept {
  const float f0 = mid_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
  const float f1 = mid_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
  const float f2 = mid_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
  const float f3 = mid_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
  const float f4 = mid_bf16_to_f32(static_cast<uint16_t>(u.z & 0xffffu));
  const float f5 = mid_bf16_to_f32(static_cast<uint16_t>(u.z >> 16u));
  const float f6 = mid_bf16_to_f32(static_cast<uint16_t>(u.w & 0xffffu));
  const float f7 = mid_bf16_to_f32(static_cast<uint16_t>(u.w >> 16u));
  ss = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, ss))));
  ss = fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, ss))));
}

__device__ __forceinline__ void mid_acc_ss_f32(
    const float4& v0, const float4& v1, float& ss) noexcept {
  ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, ss))));
  ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
}

// Cooperative load + dequantize of (2 * kPairs) Q8_0 rows/wave x 64 K elements
// (each Wave32 loads kPairs*2 rows in kPairs iterations x 2 rows; 16 lanes fetch 17 uint32s/row).
template <int32_t kPairs>
__device__ __forceinline__ void mid_load_q8_w(
    const uint8_t* __restrict__ W_q8,
    int32_t N,
    int32_t tile_n,
    int32_t w_row_base,
    size_t row_bytes,
    int32_t b0,
    int32_t nblk,
    int32_t p,
    int32_t g,
    uint32_t (&wu)[kPairs],
    uint32_t (&wlast)[kPairs]) noexcept {
  const size_t blk_off = static_cast<size_t>(b0) * quant::kQ8_0BlockBytes;
  const bool has_hi_blk = (b0 + 1 < nblk);
  const bool g_in = (g <= 8) || has_hi_blk;
#pragma unroll
  for (int32_t ri = 0; ri < kPairs; ++ri) {
    const int32_t gn_w = tile_n + w_row_base + ri * 2 + p;
    if (gn_w < N && g_in) {
      const uint32_t* w32 = reinterpret_cast<const uint32_t*>(
          W_q8 + static_cast<size_t>(gn_w) * row_bytes + blk_off);
      wu[ri] = w32[g];
      wlast[ri] = (g == 15 && has_hi_blk) ? w32[16] : 0u;
    } else {
      wu[ri] = 0u;
      wlast[ri] = 0u;
    }
  }
}

template <int32_t kStride, int32_t kPairs>
__device__ __forceinline__ void mid_store_q8_w(
    uint16_t (*sW)[kStride],
    int32_t N,
    int32_t tile_n,
    int32_t w_row_base,
    int32_t b0,
    int32_t nblk,
    int32_t p,
    int32_t g,
    int32_t base_pair_lane,
    int32_t next_lane,
    const uint32_t (&wu)[kPairs],
    const uint32_t (&wlast)[kPairs]) noexcept {
  const bool blk_ok = (g < 8) || (b0 + 1 < nblk);
#pragma unroll
  for (int32_t ri = 0; ri < kPairs; ++ri) {
    const int32_t wr = w_row_base + ri * 2 + p;
    const int32_t gn_w = tile_n + wr;
    const uint32_t u = wu[ri];
    const uint32_t u_next_shfl = __shfl(u, next_lane, 32);
    const uint32_t u_next = (g < 15) ? u_next_shfl : wlast[ri];
    const uint32_t d_word0 = __shfl(u, base_pair_lane, 32);
    const uint32_t d_word8 = __shfl(u, base_pair_lane + 8, 32);
    const uint16_t d_bits = (g < 8) ? static_cast<uint16_t>(d_word0 & 0xffffu)
                                    : static_cast<uint16_t>(d_word8 >> 16u);
    const uint32_t q4p = (g < 8) ? ((u >> 16u) | (u_next << 16u)) : u_next;
    const float d = (gn_w < N && blk_ok) ? mid_f16_to_f32(d_bits) : 0.0f;
    *reinterpret_cast<uint2*>(&sW[wr][g << 2]) = make_uint2(
        mid_pack_bf16_pair(d * static_cast<float>(static_cast<int8_t>(q4p & 0xffu)),
                           d * static_cast<float>(static_cast<int8_t>((q4p >> 8u) & 0xffu))),
        mid_pack_bf16_pair(d * static_cast<float>(static_cast<int8_t>((q4p >> 16u) & 0xffu)),
                           d * static_cast<float>(static_cast<int8_t>(q4p >> 24u))));
  }
}

__device__ __forceinline__ void mid_load_q8_w16(
    const uint8_t* __restrict__ W_q8,
    int32_t N,
    int32_t tile_n,
    int32_t w_row_base,
    size_t row_bytes,
    int32_t b0,
    int32_t nblk,
    int32_t p,
    int32_t g,
    uint32_t (&wu)[8],
    uint32_t (&wlast)[8]) noexcept {
  mid_load_q8_w<8>(W_q8, N, tile_n, w_row_base, row_bytes, b0, nblk, p, g, wu, wlast);
}

template <int32_t kStride>
__device__ __forceinline__ void mid_store_q8_w16(
    uint16_t (*sW)[kStride],
    int32_t N,
    int32_t tile_n,
    int32_t w_row_base,
    int32_t b0,
    int32_t nblk,
    int32_t p,
    int32_t g,
    int32_t base_pair_lane,
    int32_t next_lane,
    const uint32_t (&wu)[8],
    const uint32_t (&wlast)[8]) noexcept {
  mid_store_q8_w<kStride, 8>(
      sW, N, tile_n, w_row_base, b0, nblk, p, g, base_pair_lane, next_lane, wu, wlast);
}

template <int32_t kRowsMax>
__device__ __forceinline__ void mid_apply_sconv4_spans(
    const float (*sOut)[kRowsMax],
    int32_t local_c,
    int32_t c,
    int32_t D,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    uint16_t* __restrict__ hist_live,
    uint16_t* __restrict__ hist_trace,
    int32_t n_visits,
    int32_t visit,
    bool add_to_out,
    int32_t sp_start = 0,
    int32_t sp_step = 1) noexcept {
  if (c >= D || !spans || n_spans <= 0 || !hist_live) return;
  const float4 bw = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c) * 4u);
  constexpr float kInvNorm = 0.4472135955f;
  const size_t ch = static_cast<size_t>(D);
  const size_t sc = static_cast<size_t>(c);
  for (int32_t sp_idx = sp_start; sp_idx < n_spans; sp_idx += sp_step) {
    const auto sp = spans[sp_idx];
    if (sp.slot < 0 || sp.n_rows <= 0) continue;
    const size_t sv_idx =
        static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) + static_cast<size_t>(visit);
    const size_t h_base = sv_idx * 3u * ch;
    uint16_t t0 = hist_live[h_base + 0u * ch + sc];
    uint16_t t1 = hist_live[h_base + 1u * ch + sc];
    uint16_t t2 = hist_live[h_base + 2u * ch + sc];
    if (hist_trace) {
      const size_t tr0 = (sv_idx * kVellumSconvTraceSlots + 0u) * 3u * ch;
      hist_trace[tr0 + 0u * ch + sc] = t0;
      hist_trace[tr0 + 1u * ch + sc] = t1;
      hist_trace[tr0 + 2u * ch + sc] = t2;
    }
    for (int32_t r = 0; r < sp.n_rows; ++r) {
      const int32_t row = sp.row_offset + r;
      if (row < 0 || row >= kRowsMax) continue;
      const float xc = sOut[local_c][row];
      const float conv = bw.x * mid_bf16_to_f32(t0) + bw.y * mid_bf16_to_f32(t1) +
                         bw.z * mid_bf16_to_f32(t2) + bw.w * xc + xc;
      const float val = conv * kInvNorm;
      const size_t row_off = static_cast<size_t>(row) * ch + sc;
      if (add_to_out) {
        y_out[row_off] += val;
      } else {
        y_out[row_off] = val;
      }
      t0 = t1;
      t1 = t2;
      t2 = mid_f32_to_bf16(xc);
      if (hist_trace && (r + 1) < kVellumSconvTraceSlots) {
        const size_t tr_base = (sv_idx * kVellumSconvTraceSlots + static_cast<size_t>(r + 1)) * 3u * ch;
        hist_trace[tr_base + 0u * ch + sc] = t0;
        hist_trace[tr_base + 1u * ch + sc] = t1;
        hist_trace[tr_base + 2u * ch + sc] = t2;
      }
    }
    hist_live[h_base + 0u * ch + sc] = t0;
    hist_live[h_base + 1u * ch + sc] = t1;
    hist_live[h_base + 2u * ch + sc] = t2;
  }
}

// ---------------------------------------------------------------------------
// 1. Batched commit_slots_many Kernels (Replaces up to 4,144 tiny launches)
// ---------------------------------------------------------------------------

// Compacts accepted tree KV path across ALL slots & ALL FP16 (SWA or Global) visits in 1 launch.
// Grid: (ceil(kv_dim / 256), n_visits, batch.count), Block: 256.
// Requires swa_ring_tokens >= 0, n_visits <= kMaxCommitVisits, batch.count <= kMaxCommitSlotsPerBatch.
__global__ void __launch_bounds__(256) k_midbatch_commit_slots_kv_f16(
    MidbatchCommitPtTable pts,
    int32_t n_visits,
    int32_t max_pages_per_slot,
    uint16_t* __restrict__ pool_k,
    uint16_t* __restrict__ pool_v,
    MidbatchCommitBatch batch,
    int32_t swa_ring_tokens,
    int32_t page_tokens,
    int32_t kv_dim) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t v = static_cast<int32_t>(blockIdx.y);
  const int32_t ci = static_cast<int32_t>(blockIdx.z);
  if (c >= kv_dim || v < 0 || v >= n_visits || v >= kMaxCommitVisits ||
      ci < 0 || ci >= batch.count || ci >= kMaxCommitSlotsPerBatch || page_tokens <= 0) return;

  const MidbatchSlotCommitItem item = batch.items[ci];
  if (item.slot < 0 || item.snap_seq_len < 0 || item.path_len <= 1) return;
  const int32_t* __restrict__ page_table = pts.pt[v];
  if (!page_table) return;

  const int32_t plen = (item.path_len < kVellumMaxDecodeRowsPerOwner)
                           ? static_cast<int32_t>(item.path_len)
                           : kVellumMaxDecodeRowsPerOwner;
  const size_t pt_base = static_cast<size_t>(item.slot) * static_cast<size_t>(max_pages_per_slot);
  const size_t pt_stride = static_cast<size_t>(page_tokens);
  const size_t kvd = static_cast<size_t>(kv_dim);
  const size_t ch = static_cast<size_t>(c);

  for (int32_t d = 1; d < plen; ++d) {
    const int32_t src_node = static_cast<int32_t>(item.path_nodes[static_cast<size_t>(d)]);
    if (src_node <= d || src_node >= kVellumMaxDecodeRowsPerOwner) continue;
    const int32_t src_pos = item.snap_seq_len + src_node;
    const int32_t dst_pos = item.snap_seq_len + d;
    const int32_t sp = (swa_ring_tokens > 0) ? (src_pos % swa_ring_tokens) : src_pos;
    const int32_t dp = (swa_ring_tokens > 0) ? (dst_pos % swa_ring_tokens) : dst_pos;
    const int32_t s_pg = page_table[pt_base + static_cast<size_t>(sp / page_tokens)];
    const int32_t d_pg = page_table[pt_base + static_cast<size_t>(dp / page_tokens)];
    if (s_pg < 0 || d_pg < 0) continue;
    const size_t s_off = (static_cast<size_t>(s_pg) * pt_stride + static_cast<size_t>(sp % page_tokens)) * kvd + ch;
    const size_t d_off = (static_cast<size_t>(d_pg) * pt_stride + static_cast<size_t>(dp % page_tokens)) * kvd + ch;
    pool_k[d_off] = pool_k[s_off];
    pool_v[d_off] = pool_v[s_off];
  }
}

// Compacts accepted tree KV path across ALL slots & ALL Global TQ4/TQ8 visits in 1 launch.
// Grid: (ceil(max(n_kv_heads * (kKvBits==4 ? 64 : 128), n_kv_heads) / 256), n_visits, batch.count), Block: 256.
template <int32_t kKvBits>
__global__ void __launch_bounds__(256) k_midbatch_commit_slots_kv_tq(
    MidbatchCommitPtTable pts,
    int32_t n_visits,
    int32_t max_pages_per_slot,
    uint8_t* __restrict__ pool_k,
    uint8_t* __restrict__ pool_v,
    uint16_t* __restrict__ scale_k,
    uint16_t* __restrict__ scale_v,
    MidbatchCommitBatch batch,
    int32_t page_tokens,
    int32_t n_kv_heads) {
  static_assert(kKvBits == 4 || kKvBits == 8, "kKvBits must be 4 or 8");
  constexpr int32_t kHeadBytes = (kKvBits == 4) ? 64 : 128;
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t v = static_cast<int32_t>(blockIdx.y);
  const int32_t ci = static_cast<int32_t>(blockIdx.z);
  const int32_t total_bytes = n_kv_heads * kHeadBytes;
  if ((tid >= total_bytes && tid >= n_kv_heads) || v < 0 || v >= n_visits || v >= kMaxCommitVisits ||
      ci < 0 || ci >= batch.count || ci >= kMaxCommitSlotsPerBatch || page_tokens <= 0) return;

  const MidbatchSlotCommitItem item = batch.items[ci];
  if (item.slot < 0 || item.snap_seq_len < 0 || item.path_len <= 1) return;
  const int32_t* __restrict__ page_table = pts.pt[v];
  if (!page_table) return;

  const int32_t plen = (item.path_len < kVellumMaxDecodeRowsPerOwner)
                           ? static_cast<int32_t>(item.path_len)
                           : kVellumMaxDecodeRowsPerOwner;
  const size_t pt_base = static_cast<size_t>(item.slot) * static_cast<size_t>(max_pages_per_slot);
  const size_t pt_stride = static_cast<size_t>(page_tokens);
  const size_t tb = static_cast<size_t>(total_bytes);
  const size_t nh = static_cast<size_t>(n_kv_heads);

  for (int32_t d = 1; d < plen; ++d) {
    const int32_t src_node = static_cast<int32_t>(item.path_nodes[static_cast<size_t>(d)]);
    if (src_node <= d || src_node >= kVellumMaxDecodeRowsPerOwner) continue;
    const int32_t src_pos = item.snap_seq_len + src_node;
    const int32_t dst_pos = item.snap_seq_len + d;
    const int32_t s_pg = page_table[pt_base + static_cast<size_t>(src_pos / page_tokens)];
    const int32_t d_pg = page_table[pt_base + static_cast<size_t>(dst_pos / page_tokens)];
    if (s_pg < 0 || d_pg < 0) continue;
    const size_t s_tok = static_cast<size_t>(s_pg) * pt_stride + static_cast<size_t>(src_pos % page_tokens);
    const size_t d_tok = static_cast<size_t>(d_pg) * pt_stride + static_cast<size_t>(dst_pos % page_tokens);
    if (tid < total_bytes) {
      pool_k[d_tok * tb + static_cast<size_t>(tid)] = pool_k[s_tok * tb + static_cast<size_t>(tid)];
      pool_v[d_tok * tb + static_cast<size_t>(tid)] = pool_v[s_tok * tb + static_cast<size_t>(tid)];
    }
    if (tid < n_kv_heads) {
      scale_k[d_tok * nh + static_cast<size_t>(tid)] = scale_k[s_tok * nh + static_cast<size_t>(tid)];
      scale_v[d_tok * nh + static_cast<size_t>(tid)] = scale_v[s_tok * nh + static_cast<size_t>(tid)];
    }
  }
}

// Commits ALL 4 ShortConv4 trace buffers (K, V, post_attn, post_ffn) across ALL slots & visits in 1 launch.
// Grid: (ceil(max(kv_dim, D) / 256), n_visits, batch.count), Block: 256.
__global__ void __launch_bounds__(256) k_midbatch_commit_slots_sconv(
    uint16_t* __restrict__ k_live,
    const uint16_t* __restrict__ k_trace,
    uint16_t* __restrict__ v_live,
    const uint16_t* __restrict__ v_trace,
    uint16_t* __restrict__ pa_live,
    const uint16_t* __restrict__ pa_trace,
    uint16_t* __restrict__ pf_live,
    const uint16_t* __restrict__ pf_trace,
    MidbatchCommitBatch batch,
    int32_t n_visits,
    int32_t kv_dim,
    int32_t D) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t v = static_cast<int32_t>(blockIdx.y);
  const int32_t ci = static_cast<int32_t>(blockIdx.z);
  if (v < 0 || v >= n_visits || ci < 0 || ci >= batch.count || ci >= kMaxCommitSlotsPerBatch) return;

  const MidbatchSlotCommitItem item = batch.items[ci];
  const int32_t tidx = static_cast<int32_t>(item.trace_idx);
  if (item.slot < 0 || tidx < 0 || tidx > kVellumMaxDecodeRowsPerOwner) return;

  const size_t sv = static_cast<size_t>(item.slot) * static_cast<size_t>(n_visits) + static_cast<size_t>(v);
  const size_t tr_slot = static_cast<size_t>(tidx);
  const size_t sc = static_cast<size_t>(c);

  auto commit_buf = [&](uint16_t* live, const uint16_t* trace, int32_t ch_dim) __attribute__((always_inline)) {
    if (!live || !trace || c >= ch_dim) return;
    const size_t ch = static_cast<size_t>(ch_dim);
    const size_t live_base = sv * 3u * ch + sc;
    const size_t trace_base = (sv * kVellumSconvTraceSlots + tr_slot) * 3u * ch + sc;
    live[live_base + 0u * ch] = trace[trace_base + 0u * ch];
    live[live_base + 1u * ch] = trace[trace_base + 1u * ch];
    live[live_base + 2u * ch] = trace[trace_base + 2u * ch];
  };

  commit_buf(k_live, k_trace, kv_dim);
  commit_buf(v_live, v_trace, kv_dim);
  commit_buf(pa_live, pa_trace, D);
  commit_buf(pf_live, pf_trace, D);
}

// ---------------------------------------------------------------------------
// 2. Mid-Batch MessageGate BF16 WMMA Kernels (M = 8..112, 16x64 & 32x64)
// ---------------------------------------------------------------------------

// Pass 1 (SWA shared h_cur): reads h_cur ONCE across Q, K, V -> z_out[0..2] = z_h * inv_h.
// kBm == 16: 128 threads (1x4 warps), 17.0 KiB LDS; kBm == 32: 256 threads (2x4 warps), 19.0 KiB LDS.
template <int32_t kBm>
__device__ __forceinline__ void mid_msggate_qkv_shared_cur_impl(
    MidbatchMsgGateQkvSlabs slabs,
    int32_t M,
    int32_t D,
    int32_t rank,
    float eps) noexcept {
  static_assert(kBm == 16 || kBm == 32, "kBm must be 16 or 32");
  if (rank <= 0 || rank > 64 || M <= 0 || D <= 0) return;
  constexpr int32_t kBk = 64;
  constexpr int32_t kThreads = (kBm == 16) ? 128 : 256;

  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  if (tile_m >= M) return;

  __shared__ union {
    struct {
      alignas(16) uint16_t sX[kBm][kBk];
      alignas(16) uint16_t sW[3][64][kBk];
    } gemm;
    struct {
      alignas(16) float sInvH[kBm];
    } epi;
  } sm;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (kBm == 16) ? 0 : ((wave >> 2) * 16);
  const int32_t wn = (wave & 3) * 16;
  const int32_t row_in_16 = lane & 15;

  const int32_t ld_r0 = tid >> 3;       // kBm==16: 0..15; kBm==32: 0..31
  const int32_t ld_c = (tid & 7) << 3;  // 0..56 step 8
  const int32_t swz0 = ld_c ^ ((ld_r0 & 7) << 3);
  const int32_t row_swz = (row_in_16 & 7) << 3;
  const size_t w_stride = static_cast<size_t>(2 * D);

  f32_vec8_t acc_h[3]{};
#pragma unroll
  for (int32_t si = 0; si < 3; ++si) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) acc_h[si][i] = 0.0f;
  }

  const float* __restrict__ h_cur = slabs.h_cur[0];
  const uint16_t* __restrict__ h_cur_bf16 = slabs.h_cur_bf16[0];
  float ss = 0.0f;

  for (int32_t k0 = 0; k0 < D; k0 += kBk) {
    const bool k_ok = (k0 + ld_c + 8 <= D);
    {
      const int32_t gm = tile_m + ld_r0;
      uint4 xv = make_uint4(0u, 0u, 0u, 0u);
      if (gm < M && k_ok) {
        if (h_cur_bf16) {
          xv = *reinterpret_cast<const uint4*>(
              h_cur_bf16 + static_cast<size_t>(gm) * static_cast<size_t>(D) + k0 + ld_c);
          mid_acc_ss_bf16(xv, ss);
        } else {
          const float4 a0 = *reinterpret_cast<const float4*>(
              h_cur + static_cast<size_t>(gm) * static_cast<size_t>(D) + k0 + ld_c);
          const float4 a1 = *reinterpret_cast<const float4*>(
              h_cur + static_cast<size_t>(gm) * static_cast<size_t>(D) + k0 + ld_c + 4);
          mid_acc_ss_f32(a0, a1, ss);
          xv = mid_pack_bf16_u4(a0, a1);
        }
      }
      *reinterpret_cast<uint4*>(&sm.gemm.sX[ld_r0][swz0]) = xv;
    }

    constexpr int32_t kWChunks = 64 / (kThreads >> 3);  // 4 for 128t, 2 for 256t
    constexpr int32_t kWRowStep = kThreads >> 3;        // 16 for 128t, 32 for 256t
#pragma unroll
    for (int32_t si = 0; si < 3; ++si) {
      const uint16_t* w_base = slabs.w_down[si];
#pragma unroll
      for (int32_t wp = 0; wp < kWChunks; ++wp) {
        const int32_t wr = ld_r0 + wp * kWRowStep;
        *reinterpret_cast<uint4*>(&sm.gemm.sW[si][wr][swz0]) =
            (k_ok && wr < rank)
                ? *reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(wr) * w_stride + k0 + ld_c)
                : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    mid_lds_barrier();

#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const int32_t ks0 = ks ^ row_swz;
      const int32_t ks1 = (ks + 8) ^ row_swz;
      const bf16_vec16_t fa = mid_ld_frag16_2x8(
          &sm.gemm.sX[wm + row_in_16][ks0], &sm.gemm.sX[wm + row_in_16][ks1]);
#pragma unroll
      for (int32_t si = 0; si < 3; ++si) {
        const bf16_vec16_t fb = mid_ld_frag16_2x8(
            &sm.gemm.sW[si][wn + row_in_16][ks0], &sm.gemm.sW[si][wn + row_in_16][ks1]);
        acc_h[si] = mid_wmma_bf16(fa, fb, acc_h[si]);
      }
#if defined(__HIP_DEVICE_COMPILE__)
      __builtin_amdgcn_sched_barrier(0);
#endif
    }
    mid_lds_barrier();
  }

  ss += __shfl_xor(ss, 1, 8);
  ss += __shfl_xor(ss, 2, 8);
  ss += __shfl_xor(ss, 4, 8);
  if ((tid & 7) == 0) {
    sm.epi.sInvH[ld_r0] = rsqrtf(ss / static_cast<float>(D) + eps);
  }
  mid_lds_barrier();

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn = wn + col;
  if (gn < rank) {
#pragma unroll
    for (int32_t si = 0; si < 3; ++si) {
      float* z_out = slabs.z_out[si];
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t lm = wm + i * 2 + half_off;
        const int32_t gm = tile_m + lm;
        if (gm < M) {
          z_out[static_cast<size_t>(gm) * static_cast<size_t>(rank) + static_cast<size_t>(gn)] =
              acc_h[si][i] * sm.epi.sInvH[lm];
        }
      }
    }
  }
}

// Grid: (1, ceil(M/16), 1), Block: 128 (17.0 KiB LDS). Requires rank <= 64, (D & 7) == 0.
__global__ void __launch_bounds__(128) k_midbatch_msggate_qkv_shared_cur_16x64_wmma(
    MidbatchMsgGateQkvSlabs slabs, int32_t M, int32_t D, int32_t rank, float eps) {
  mid_msggate_qkv_shared_cur_impl<16>(slabs, M, D, rank, eps);
}

// Grid: (1, ceil(M/32), 1), Block: 256 (19.0 KiB LDS). Requires rank <= 64, (D & 7) == 0.
__global__ void __launch_bounds__(256) k_midbatch_msggate_qkv_shared_cur_32x64_wmma(
    MidbatchMsgGateQkvSlabs slabs, int32_t M, int32_t D, int32_t rank, float eps) {
  mid_msggate_qkv_shared_cur_impl<32>(slabs, M, D, rank, eps);
}

// Pass 2 (SWA): reads h_msg[si] across Q, K, V and adds z_m * inv_m to z_out[si].
// Grid: (3 * ceil(rank / 64), ceil(M / kBm), 1), Block: 128.
// LDS: kBm == 16 -> 10.25 KiB; kBm == 32 -> 12.25 KiB.
template <int32_t kBm>
__global__ void __launch_bounds__(128) k_midbatch_msggate_qkv_msg_add_wmma(
    MidbatchMsgGateQkvSlabs slabs,
    int32_t M,
    int32_t D,
    int32_t rank,
    float eps) {
  static_assert(kBm == 16 || kBm == 32, "kBm must be 16 or 32");
  constexpr int32_t kBn = 64;
  constexpr int32_t kBk = 64;

  const int32_t n_tiles = (rank + kBn - 1) / kBn;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t si = bx / n_tiles;
  if (si < 0 || si >= 3 || M <= 0 || D <= 0 || rank <= 0) return;
  const int32_t tile_n = (bx - si * n_tiles) * kBn;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  if (tile_m >= M) return;

  __shared__ union {
    struct {
      alignas(16) uint16_t sX[kBm][kBk];
      alignas(16) uint16_t sW[kBn][kBk];
    } gemm;
    float sInvM[kBm];
  } sm;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (kBm == 16) ? 0 : ((wave >> 1) * 16);
  const int32_t wn = (kBm == 16) ? (wave * 16) : ((wave & 1) * 32);
  constexpr int32_t kWnSub = (kBm == 16) ? 1 : 2;
  const int32_t row_in_16 = lane & 15;

  const int32_t ld_r0 = tid >> 3;       // 0..15
  const int32_t ld_c = (tid & 7) << 3;  // 0..56 step 8
  const int32_t swz0 = ld_c ^ ((ld_r0 & 7) << 3);
  const int32_t row_swz = (row_in_16 & 7) << 3;
  const size_t w_stride = static_cast<size_t>(2 * D);

  const float* __restrict__ h_msg = slabs.h_msg[si];
  const uint16_t* __restrict__ h_msg_bf16 = slabs.h_msg_bf16[si];
  const uint16_t* __restrict__ w_down = slabs.w_down[si] + static_cast<size_t>(D);
  float* __restrict__ z_out = slabs.z_out[si];

  f32_vec8_t acc[kWnSub]{};
#pragma unroll
  for (int32_t in = 0; in < kWnSub; ++in) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) acc[in][i] = 0.0f;
  }

  constexpr int32_t kXChunks = kBm / 16;
  float ss[kXChunks]{};
#pragma unroll
  for (int32_t p = 0; p < kXChunks; ++p) ss[p] = 0.0f;

  for (int32_t k0 = 0; k0 < D; k0 += kBk) {
    const bool k_ok = (k0 + ld_c + 8 <= D);
#pragma unroll
    for (int32_t p = 0; p < kXChunks; ++p) {
      const int32_t lr = ld_r0 + p * 16;
      const int32_t gm = tile_m + lr;
      uint4 xv = make_uint4(0u, 0u, 0u, 0u);
      if (gm < M && k_ok) {
        if (h_msg_bf16) {
          xv = *reinterpret_cast<const uint4*>(
              h_msg_bf16 + static_cast<size_t>(gm) * static_cast<size_t>(D) + k0 + ld_c);
          mid_acc_ss_bf16(xv, ss[p]);
        } else {
          const float4 a0 = *reinterpret_cast<const float4*>(
              h_msg + static_cast<size_t>(gm) * static_cast<size_t>(D) + k0 + ld_c);
          const float4 a1 = *reinterpret_cast<const float4*>(
              h_msg + static_cast<size_t>(gm) * static_cast<size_t>(D) + k0 + ld_c + 4);
          mid_acc_ss_f32(a0, a1, ss[p]);
          xv = mid_pack_bf16_u4(a0, a1);
        }
      }
      *reinterpret_cast<uint4*>(&sm.gemm.sX[lr][swz0]) = xv;
    }
#pragma unroll
    for (int32_t wp = 0; wp < 4; ++wp) {
      const int32_t wr = ld_r0 + wp * 16;
      const int32_t gn = tile_n + wr;
      *reinterpret_cast<uint4*>(&sm.gemm.sW[wr][swz0]) =
          (gn < rank && k_ok)
              ? *reinterpret_cast<const uint4*>(w_down + static_cast<size_t>(gn) * w_stride + k0 + ld_c)
              : make_uint4(0u, 0u, 0u, 0u);
    }
    mid_lds_barrier();

#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const int32_t ks0 = ks ^ row_swz;
      const int32_t ks1 = (ks + 8) ^ row_swz;
      const bf16_vec16_t fa = mid_ld_frag16_2x8(
          &sm.gemm.sX[wm + row_in_16][ks0], &sm.gemm.sX[wm + row_in_16][ks1]);
#pragma unroll
      for (int32_t in = 0; in < kWnSub; ++in) {
        const bf16_vec16_t fb = mid_ld_frag16_2x8(
            &sm.gemm.sW[wn + in * 16 + row_in_16][ks0],
            &sm.gemm.sW[wn + in * 16 + row_in_16][ks1]);
        acc[in] = mid_wmma_bf16(fa, fb, acc[in]);
      }
#if defined(__HIP_DEVICE_COMPILE__)
      __builtin_amdgcn_sched_barrier(0);
#endif
    }
    mid_lds_barrier();
  }

#pragma unroll
  for (int32_t p = 0; p < kXChunks; ++p) {
    ss[p] += __shfl_xor(ss[p], 1, 8);
    ss[p] += __shfl_xor(ss[p], 2, 8);
    ss[p] += __shfl_xor(ss[p], 4, 8);
    if ((tid & 7) == 0) {
      sm.sInvM[ld_r0 + p * 16] = rsqrtf(ss[p] / static_cast<float>(D) + eps);
    }
  }
  mid_lds_barrier();

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < kWnSub; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < rank) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t lm = wm + i * 2 + half_off;
        const int32_t gm = tile_m + lm;
        if (gm < M) {
          z_out[static_cast<size_t>(gm) * static_cast<size_t>(rank) + static_cast<size_t>(gn)] +=
              acc[in][i] * sm.sInvM[lm];
        }
      }
    }
  }
}

// Fused Norm + Down-Proj BF16 WMMA across n_slabs (1 = FFN, 3 = Global Q/K/V) for M = 8..112.
// Grid: (n_slabs * ceil(rank / 64), ceil(M / kBm), 1), Block: 128.
// LDS: kBm == 16 -> 10.3 KiB; kBm == 32 -> 12.4 KiB.
template <int32_t kBm>
__global__ void __launch_bounds__(128) k_midbatch_msggate_qkv_norm_down_wmma(
    MidbatchMsgGateQkvSlabs slabs,
    int32_t M,
    int32_t D,
    int32_t rank,
    int32_t n_slabs,
    float eps) {
  static_assert(kBm == 16 || kBm == 32, "kBm must be 16 or 32");
  constexpr int32_t kBn = 64;
  constexpr int32_t kBk = 64;

  const int32_t n_tiles = (rank + kBn - 1) / kBn;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t si = bx / n_tiles;
  if (n_slabs <= 0 || si < 0 || si >= n_slabs || M <= 0 || D <= 0 || rank <= 0) return;
  const int32_t tile_n = (bx - si * n_tiles) * kBn;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  if (tile_m >= M) return;

  __shared__ alignas(16) uint16_t sX[kBm][kBk];
  __shared__ alignas(16) uint16_t sW[kBn][kBk];
  __shared__ float sInvH[kBm];
  __shared__ float sInvM[kBm];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (kBm == 16) ? 0 : ((wave >> 1) * 16);
  const int32_t wn = (kBm == 16) ? (wave * 16) : ((wave & 1) * 32);
  constexpr int32_t kWnSub = (kBm == 16) ? 1 : 2;
  const int32_t row_in_16 = lane & 15;

  const int32_t ld_r0 = tid >> 3;       // 0..15
  const int32_t ld_c = (tid & 7) << 3;  // 0..56 step 8
  const int32_t swz0 = ld_c ^ ((ld_r0 & 7) << 3);
  const int32_t row_swz = (row_in_16 & 7) << 3;
  const size_t w_stride = static_cast<size_t>(2 * D);
  constexpr int32_t kXChunks = kBm / 16;

  auto run_half = [&](const float* __restrict__ h_src,
                      const uint16_t* __restrict__ h_bf16,
                      size_t w_col_off,
                      f32_vec8_t (&acc)[kWnSub],
                      float* s_inv) __attribute__((always_inline)) {
    const uint16_t* __restrict__ w_base = slabs.w_down[si] + w_col_off;
    float ss[kXChunks]{};
#pragma unroll
    for (int32_t p = 0; p < kXChunks; ++p) ss[p] = 0.0f;

    for (int32_t k0 = 0; k0 < D; k0 += kBk) {
      const bool k_ok = (k0 + ld_c + 8 <= D);
#pragma unroll
      for (int32_t p = 0; p < kXChunks; ++p) {
        const int32_t lr = ld_r0 + p * 16;
        const int32_t gm = tile_m + lr;
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (gm < M && k_ok) {
          if (h_bf16) {
            xv = *reinterpret_cast<const uint4*>(
                h_bf16 + static_cast<size_t>(gm) * static_cast<size_t>(D) + k0 + ld_c);
            mid_acc_ss_bf16(xv, ss[p]);
          } else {
            const float4 a0 = *reinterpret_cast<const float4*>(
                h_src + static_cast<size_t>(gm) * static_cast<size_t>(D) + k0 + ld_c);
            const float4 a1 = *reinterpret_cast<const float4*>(
                h_src + static_cast<size_t>(gm) * static_cast<size_t>(D) + k0 + ld_c + 4);
            mid_acc_ss_f32(a0, a1, ss[p]);
            xv = mid_pack_bf16_u4(a0, a1);
          }
        }
        *reinterpret_cast<uint4*>(&sX[lr][swz0]) = xv;
      }
#pragma unroll
      for (int32_t wp = 0; wp < 4; ++wp) {
        const int32_t wr = ld_r0 + wp * 16;
        const int32_t gn = tile_n + wr;
        *reinterpret_cast<uint4*>(&sW[wr][swz0]) =
            (gn < rank && k_ok)
                ? *reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(gn) * w_stride + k0 + ld_c)
                : make_uint4(0u, 0u, 0u, 0u);
      }
      mid_lds_barrier();

#pragma unroll
      for (int32_t ks = 0; ks < kBk; ks += 16) {
        const int32_t ks0 = ks ^ row_swz;
        const int32_t ks1 = (ks + 8) ^ row_swz;
        const bf16_vec16_t fa = mid_ld_frag16_2x8(
            &sX[wm + row_in_16][ks0], &sX[wm + row_in_16][ks1]);
#pragma unroll
        for (int32_t in = 0; in < kWnSub; ++in) {
          const bf16_vec16_t fb = mid_ld_frag16_2x8(
              &sW[wn + in * 16 + row_in_16][ks0],
              &sW[wn + in * 16 + row_in_16][ks1]);
          acc[in] = mid_wmma_bf16(fa, fb, acc[in]);
        }
  #if defined(__HIP_DEVICE_COMPILE__)
      __builtin_amdgcn_sched_barrier(0);
#endif
      }
      mid_lds_barrier();
    }

#pragma unroll
    for (int32_t p = 0; p < kXChunks; ++p) {
      ss[p] += __shfl_xor(ss[p], 1, 8);
      ss[p] += __shfl_xor(ss[p], 2, 8);
      ss[p] += __shfl_xor(ss[p], 4, 8);
      if ((tid & 7) == 0) {
        s_inv[ld_r0 + p * 16] = rsqrtf(ss[p] / static_cast<float>(D) + eps);
      }
    }
  };

  f32_vec8_t acc_h[kWnSub]{};
  f32_vec8_t acc_m[kWnSub]{};
#pragma unroll
  for (int32_t in = 0; in < kWnSub; ++in) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc_h[in][i] = 0.0f;
      acc_m[in][i] = 0.0f;
    }
  }

  run_half(slabs.h_cur[si], slabs.h_cur_bf16[si], 0u, acc_h, sInvH);
  run_half(slabs.h_msg[si], slabs.h_msg_bf16[si], static_cast<size_t>(D), acc_m, sInvM);
  mid_lds_barrier();

  float* __restrict__ z_out = slabs.z_out[si];
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < kWnSub; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < rank) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t lm = wm + i * 2 + half_off;
        const int32_t gm = tile_m + lm;
        if (gm < M) {
          z_out[static_cast<size_t>(gm) * static_cast<size_t>(rank) + static_cast<size_t>(gn)] =
              acc_h[in][i] * sInvH[lm] + acc_m[in][i] * sInvM[lm];
        }
      }
    }
  }
}

// Split-K Norm + Down-Proj BF16 WMMA across n_slabs (1 or 3) for M = 8..32 (scales CUs!).
// Grid: (n_slabs * split_k * ceil(rank / 64), ceil(M / kBm), 1), Block: 128.
// Partial buffer layout: [2 * total_chunks * M * rank] + [2 * total_chunks * M] floats.
template <int32_t kBm>
__global__ void __launch_bounds__(128) k_midbatch_msggate_qkv_norm_down_splitk_wmma(
    MidbatchMsgGateQkvSlabs slabs,
    float* __restrict__ partial_buf,
    int32_t M,
    int32_t D,
    int32_t rank,
    int32_t n_slabs,
    int32_t split_k) {
  static_assert(kBm == 16 || kBm == 32, "kBm must be 16 or 32");
  constexpr int32_t kBn = 64;
  constexpr int32_t kBk = 64;

  const int32_t n_tiles = (rank + kBn - 1) / kBn;
  const int32_t stride_si = split_k * n_tiles;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t si = bx / stride_si;
  if (n_slabs <= 0 || split_k <= 0 || si < 0 || si >= n_slabs || M <= 0 || D <= 0 || rank <= 0) return;
  const int32_t rem = bx - si * stride_si;
  const int32_t sk = rem / n_tiles;
  const int32_t tile_n = (rem - sk * n_tiles) * kBn;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  if (tile_m >= M) return;

  const int32_t total_kb = (D + kBk - 1) / kBk;
  const int32_t kb_per = (total_kb + split_k - 1) / split_k;
  const int32_t k_beg = sk * kb_per * kBk;
  const int32_t k_end_raw = (sk + 1) * kb_per * kBk;
  const int32_t k_end = (k_end_raw < D) ? k_end_raw : D;

  __shared__ alignas(16) uint16_t sX[kBm][kBk];
  __shared__ alignas(16) uint16_t sW[kBn][kBk];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (kBm == 16) ? 0 : ((wave >> 1) * 16);
  const int32_t wn = (kBm == 16) ? (wave * 16) : ((wave & 1) * 32);
  constexpr int32_t kWnSub = (kBm == 16) ? 1 : 2;
  const int32_t row_in_16 = lane & 15;

  const int32_t ld_r0 = tid >> 3;       // 0..15
  const int32_t ld_c = (tid & 7) << 3;  // 0..56 step 8
  const int32_t swz0 = ld_c ^ ((ld_r0 & 7) << 3);
  const int32_t row_swz = (row_in_16 & 7) << 3;
  const size_t w_stride = static_cast<size_t>(2 * D);
  constexpr int32_t kXChunks = kBm / 16;

  auto run_half_sk = [&](const float* __restrict__ h_src,
                         const uint16_t* __restrict__ h_bf16,
                         size_t w_col_off,
                         f32_vec8_t (&acc)[kWnSub],
                         float* ss_out) __attribute__((always_inline)) {
    const uint16_t* __restrict__ w_base = slabs.w_down[si] + w_col_off;
    float ss[kXChunks]{};
#pragma unroll
    for (int32_t p = 0; p < kXChunks; ++p) ss[p] = 0.0f;

    for (int32_t k0 = k_beg; k0 < k_end; k0 += kBk) {
      const bool k_ok = (k0 + ld_c + 8 <= k_end);
#pragma unroll
      for (int32_t p = 0; p < kXChunks; ++p) {
        const int32_t lr = ld_r0 + p * 16;
        const int32_t gm = tile_m + lr;
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (gm < M && k_ok) {
          if (h_bf16) {
            xv = *reinterpret_cast<const uint4*>(
                h_bf16 + static_cast<size_t>(gm) * static_cast<size_t>(D) + k0 + ld_c);
            mid_acc_ss_bf16(xv, ss[p]);
          } else {
            const float4 a0 = *reinterpret_cast<const float4*>(
                h_src + static_cast<size_t>(gm) * static_cast<size_t>(D) + k0 + ld_c);
            const float4 a1 = *reinterpret_cast<const float4*>(
                h_src + static_cast<size_t>(gm) * static_cast<size_t>(D) + k0 + ld_c + 4);
            mid_acc_ss_f32(a0, a1, ss[p]);
            xv = mid_pack_bf16_u4(a0, a1);
          }
        }
        *reinterpret_cast<uint4*>(&sX[lr][swz0]) = xv;
      }
#pragma unroll
      for (int32_t wp = 0; wp < 4; ++wp) {
        const int32_t wr = ld_r0 + wp * 16;
        const int32_t gn = tile_n + wr;
        *reinterpret_cast<uint4*>(&sW[wr][swz0]) =
            (gn < rank && k_ok)
                ? *reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(gn) * w_stride + k0 + ld_c)
                : make_uint4(0u, 0u, 0u, 0u);
      }
      mid_lds_barrier();

#pragma unroll
      for (int32_t ks = 0; ks < kBk; ks += 16) {
        const int32_t ks0 = ks ^ row_swz;
        const int32_t ks1 = (ks + 8) ^ row_swz;
        const bf16_vec16_t fa = mid_ld_frag16_2x8(
            &sX[wm + row_in_16][ks0], &sX[wm + row_in_16][ks1]);
#pragma unroll
        for (int32_t in = 0; in < kWnSub; ++in) {
          const bf16_vec16_t fb = mid_ld_frag16_2x8(
              &sW[wn + in * 16 + row_in_16][ks0],
              &sW[wn + in * 16 + row_in_16][ks1]);
          acc[in] = mid_wmma_bf16(fa, fb, acc[in]);
        }
  #if defined(__HIP_DEVICE_COMPILE__)
      __builtin_amdgcn_sched_barrier(0);
#endif
      }
      mid_lds_barrier();
    }

#pragma unroll
    for (int32_t p = 0; p < kXChunks; ++p) {
      ss[p] += __shfl_xor(ss[p], 1, 8);
      ss[p] += __shfl_xor(ss[p], 2, 8);
      ss[p] += __shfl_xor(ss[p], 4, 8);
      if ((tid & 7) == 0 && tile_n == 0) {
        const int32_t gm = tile_m + ld_r0 + p * 16;
        if (gm < M) ss_out[gm] = ss[p];
      }
    }
  };

  f32_vec8_t acc_h[kWnSub]{};
  f32_vec8_t acc_m[kWnSub]{};
#pragma unroll
  for (int32_t in = 0; in < kWnSub; ++in) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc_h[in][i] = 0.0f;
      acc_m[in][i] = 0.0f;
    }
  }

  const size_t total_chunks = static_cast<size_t>(n_slabs) * static_cast<size_t>(split_k);
  const size_t chunk_idx = static_cast<size_t>(si) * static_cast<size_t>(split_k) + static_cast<size_t>(sk);
  const size_t mr = static_cast<size_t>(M) * static_cast<size_t>(rank);
  float* __restrict__ ss_h_out =
      partial_buf + 2u * total_chunks * mr + chunk_idx * static_cast<size_t>(M);
  float* __restrict__ ss_m_out =
      partial_buf + 2u * total_chunks * mr + (total_chunks + chunk_idx) * static_cast<size_t>(M);

  run_half_sk(slabs.h_cur[si], slabs.h_cur_bf16[si], 0u, acc_h, ss_h_out);
  run_half_sk(slabs.h_msg[si], slabs.h_msg_bf16[si], static_cast<size_t>(D), acc_m, ss_m_out);

  float* __restrict__ zh_out = partial_buf + chunk_idx * mr;
  float* __restrict__ zm_out = partial_buf + (total_chunks + chunk_idx) * mr;
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < kWnSub; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < rank) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = tile_m + wm + i * 2 + half_off;
        if (gm < M) {
          const size_t off = static_cast<size_t>(gm) * static_cast<size_t>(rank) + static_cast<size_t>(gn);
          zh_out[off] = acc_h[in][i];
          zm_out[off] = acc_m[in][i];
        }
      }
    }
  }
}

// Reduction companion for k_midbatch_msggate_qkv_norm_down_splitk_wmma.
// Grid: (n_slabs * ceil(M / 4), 1, 1), Block: 256. Requires rank <= 64, split_k <= 32.
__global__ void __launch_bounds__(256) k_midbatch_msggate_norm_down_splitk_reduce(
    MidbatchMsgGateQkvSlabs slabs,
    const float* __restrict__ partial_buf,
    int32_t M,
    int32_t D,
    int32_t rank,
    int32_t n_slabs,
    int32_t split_k,
    float eps) {
  if (n_slabs <= 0 || split_k <= 0 || split_k > 32 || M <= 0 || D <= 0 || rank <= 0) return;
  const int32_t rows_blocks = (M + 3) / 4;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t si = bx / rows_blocks;
  if (si >= n_slabs) return;
  const int32_t rb = bx - si * rows_blocks;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t row_in_4 = tid >> 6;
  const int32_t col = tid & 63;
  const int32_t m = rb * 4 + row_in_4;

  __shared__ float sInvH[4];
  __shared__ float sInvM[4];

  const size_t total_chunks = static_cast<size_t>(n_slabs) * static_cast<size_t>(split_k);
  const size_t base_c = static_cast<size_t>(si) * static_cast<size_t>(split_k);
  const size_t mr = static_cast<size_t>(M) * static_cast<size_t>(rank);

  if (col < 32) {
    float sh = 0.0f;
    float sm = 0.0f;
    if (m < M && col < split_k) {
      const size_t c = base_c + static_cast<size_t>(col);
      sh = partial_buf[2u * total_chunks * mr + c * static_cast<size_t>(M) + static_cast<size_t>(m)];
      sm = partial_buf[2u * total_chunks * mr + (total_chunks + c) * static_cast<size_t>(M) + static_cast<size_t>(m)];
    }
    sh = mid_warp_sum32(sh);
    sm = mid_warp_sum32(sm);
    if (col == 0) {
      const float inv_d = 1.0f / static_cast<float>(D);
      sInvH[row_in_4] = rsqrtf(sh * inv_d + eps);
      sInvM[row_in_4] = rsqrtf(sm * inv_d + eps);
    }
  }
  __syncthreads();

  if (m < M && col < rank) {
    float sum_h = 0.0f;
    float sum_m = 0.0f;
    const size_t row_col = static_cast<size_t>(m) * static_cast<size_t>(rank) + static_cast<size_t>(col);
    for (int32_t sk = 0; sk < split_k; ++sk) {
      const size_t c = base_c + static_cast<size_t>(sk);
      sum_h += partial_buf[c * mr + row_col];
      sum_m += partial_buf[(total_chunks + c) * mr + row_col];
    }
    slabs.z_out[si][row_col] = sum_h * sInvH[row_in_4] + sum_m * sInvM[row_in_4];
  }
}

// Up-Proj + Tanh Combine across n_slabs (1 = FFN, 3 = Global Q/K/V) for M = 8..112.
// Grid: (n_slabs * ceil(D / 64), ceil(M / kBm), 1), Block: 128.
// Writes out_bf16[si] and/or out_f32[si] (whichever non-null).
// LDS: kBm == 16 -> 11.25 KiB; kBm == 32 -> 12.5 KiB.
template <int32_t kBm>
__global__ void __launch_bounds__(128) k_midbatch_msggate_qkv_up_combine_bf16_wmma(
    MidbatchMsgGateUpSlabs slabs,
    int32_t M,
    int32_t D,
    int32_t rank,
    int32_t n_slabs) {
  static_assert(kBm == 16 || kBm == 32, "kBm must be 16 or 32");
  constexpr int32_t kBn = 64;
  constexpr int32_t kBk = 32;

  const int32_t n_tiles = (D + kBn - 1) / kBn;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t si = bx / n_tiles;
  if (n_slabs <= 0 || si < 0 || si >= n_slabs || M <= 0 || D <= 0 || rank <= 0) return;
  const int32_t tile_n = (bx - si * n_tiles) * kBn;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  if (tile_m >= M) return;

  const float* __restrict__ h_cur = slabs.h_cur[si];
  const uint16_t* __restrict__ h_cur_bf16 = slabs.h_cur_bf16[si];
  const float* __restrict__ h_msg = slabs.h_msg[si];
  const uint16_t* __restrict__ h_msg_bf16 = slabs.h_msg_bf16[si];
  const float* __restrict__ z_f32 = slabs.z_f32[si];
  const uint16_t* __restrict__ w_forget_bf16 = slabs.w_forget[si];
  const uint16_t* __restrict__ w_gain_bf16 = slabs.w_gain[si];
  uint16_t* __restrict__ out_bf16 = slabs.out_bf16[si];
  float* __restrict__ out_f32 = slabs.out_f32[si];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (kBm == 16) ? 0 : ((wave >> 1) * 16);
  const int32_t wn = (kBm == 16) ? (wave * 16) : ((wave & 1) * 32);
  constexpr int32_t kWnSub = (kBm == 16) ? 1 : 2;
  const int32_t row_in_16 = lane & 15;

  __shared__ alignas(16) uint16_t sZ[kBm][kBk + 8];
  __shared__ alignas(16) uint16_t sWf[kBn][kBk + 8];
  __shared__ alignas(16) uint16_t sWg[kBn][kBk + 8];

  f32_vec8_t acc_f[kWnSub]{};
  f32_vec8_t acc_g[kWnSub]{};
#pragma unroll
  for (int32_t in = 0; in < kWnSub; ++in) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc_f[in][i] = 0.0f;
      acc_g[in][i] = 0.0f;
    }
  }

  const int32_t zr = tid >> 2;        // 0..31
  const int32_t zc = (tid & 3) << 3;  // 0, 8, 16, 24

  for (int32_t k0 = 0; k0 < rank; k0 += kBk) {
    if (zr < kBm) {
      const int32_t gm_z = tile_m + zr;
      if (gm_z < M && (k0 + zc + 7) < rank) {
        const float* zp = z_f32 + static_cast<size_t>(gm_z) * static_cast<size_t>(rank) + k0 + zc;
        *reinterpret_cast<uint4*>(&sZ[zr][zc]) = mid_pack_bf16_u4(
            *reinterpret_cast<const float4*>(zp),
            *reinterpret_cast<const float4*>(zp + 4));
      } else {
        *reinterpret_cast<uint4*>(&sZ[zr][zc]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t lr = zr + p * 32;
      const int32_t gn_w = tile_n + lr;
      if (gn_w < D && (k0 + zc + 7) < rank) {
        const size_t woff = static_cast<size_t>(gn_w) * static_cast<size_t>(rank) + k0 + zc;
        *reinterpret_cast<uint4*>(&sWf[lr][zc]) = *reinterpret_cast<const uint4*>(w_forget_bf16 + woff);
        *reinterpret_cast<uint4*>(&sWg[lr][zc]) = *reinterpret_cast<const uint4*>(w_gain_bf16 + woff);
      } else {
        *reinterpret_cast<uint4*>(&sWf[lr][zc]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sWg[lr][zc]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    mid_lds_barrier();

#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const bf16_vec16_t fa = mid_ld_frag16(&sZ[wm + row_in_16][ks]);
#pragma unroll
      for (int32_t in = 0; in < kWnSub; ++in) {
        const bf16_vec16_t ff = mid_ld_frag16(&sWf[wn + in * 16 + row_in_16][ks]);
        const bf16_vec16_t fg = mid_ld_frag16(&sWg[wn + in * 16 + row_in_16][ks]);
        acc_f[in] = mid_wmma_bf16(fa, ff, acc_f[in]);
        acc_g[in] = mid_wmma_bf16(fa, fg, acc_g[in]);
      }
#if defined(__HIP_DEVICE_COMPILE__)
      __builtin_amdgcn_sched_barrier(0);
#endif
    }
    mid_lds_barrier();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < kWnSub; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < D) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = tile_m + wm + i * 2 + half_off;
        if (gm < M) {
          const size_t off = static_cast<size_t>(gm) * static_cast<size_t>(D) + static_cast<size_t>(gn);
          const float hc = h_cur_bf16 ? mid_bf16_to_f32(h_cur_bf16[off]) : h_cur[off];
          const float hm = h_msg_bf16 ? mid_bf16_to_f32(h_msg_bf16[off]) : h_msg[off];
          const float val = (1.0f - mid_fast_tanh(acc_f[in][i])) * hc +
                            mid_fast_tanh(acc_g[in][i]) * hm;
          if (out_bf16) out_bf16[off] = mid_f32_to_bf16(val);
          if (out_f32) out_f32[off] = val;
        }
      }
    }
  }
}

// 3-slab SWA shared-h_cur Up-Proj + Tanh Combine -> BF16 (16x64 or 32x64, rank == 64, (D & 7) == 0).
// kBm == 16: 128 threads, 18.0 KiB LDS; kBm == 32: 256 threads, 20.0 KiB LDS.
template <int32_t kBm>
__device__ __forceinline__ void mid_msggate_qkv_up_combine_swa_impl(
    MidbatchMsgGateUpSlabs slabs,
    int32_t M,
    int32_t D,
    int32_t rank) noexcept {
  static_assert(kBm == 16 || kBm == 32, "kBm must be 16 or 32");
  if (rank != 64 || M <= 0 || D <= 0) return;
  constexpr int32_t kThreads = (kBm == 16) ? 128 : 256;

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  if (tile_m >= M) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (kBm == 16) ? 0 : ((wave >> 2) * 16);
  const int32_t wn = (wave & 3) * 16;
  const int32_t row_in_16 = lane & 15;

  __shared__ union {
    struct {
      alignas(16) uint16_t sZ[kBm][64];
      alignas(16) uint16_t sWf[64][64];
      alignas(16) uint16_t sWg[64][64];
    } gemm;
    struct {
      alignas(16) float sF[kBm][64];
      alignas(16) float sG[kBm][64];
    } epi;
  } sm;

  f32_vec8_t acc_f[3]{};
  f32_vec8_t acc_g[3]{};
#pragma unroll
  for (int32_t si = 0; si < 3; ++si) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc_f[si][i] = 0.0f;
      acc_g[si][i] = 0.0f;
    }
  }

  const int32_t ld_r0 = tid >> 3;       // 128t: 0..15; 256t: 0..31
  const int32_t ld_c = (tid & 7) << 3;  // 0..56 step 8
  const int32_t swz0 = ld_c ^ ((ld_r0 & 7) << 3);
  const int32_t row_swz = (row_in_16 & 7) << 3;
  const int32_t gm_ld = tile_m + ld_r0;
  const size_t cu_off = static_cast<size_t>(gm_ld) * static_cast<size_t>(D) + static_cast<size_t>(tile_n + ld_c);
  const bool cu_ok = (gm_ld < M && (tile_n + ld_c + 7) < D);

  uint4 cu = make_uint4(0u, 0u, 0u, 0u);
  if (cu_ok) {
    if (slabs.h_cur_bf16[0]) {
      cu = *reinterpret_cast<const uint4*>(slabs.h_cur_bf16[0] + cu_off);
    } else {
      const float* cp = slabs.h_cur[0] + cu_off;
      cu = mid_pack_bf16_u4(
          *reinterpret_cast<const float4*>(cp),
          *reinterpret_cast<const float4*>(cp + 4));
    }
  }

  constexpr int32_t kWChunks = 64 / (kThreads >> 3);  // 4 for 128t, 2 for 256t
  constexpr int32_t kWRowStep = kThreads >> 3;

#pragma unroll
  for (int32_t si = 0; si < 3; ++si) {
    uint4 zv = make_uint4(0u, 0u, 0u, 0u);
    if (gm_ld < M) {
      const float* zp = slabs.z_f32[si] + static_cast<size_t>(gm_ld) * 64u + static_cast<size_t>(ld_c);
      zv = mid_pack_bf16_u4(
          *reinterpret_cast<const float4*>(zp),
          *reinterpret_cast<const float4*>(zp + 4));
    }
    *reinterpret_cast<uint4*>(&sm.gemm.sZ[ld_r0][swz0]) = zv;
#pragma unroll
    for (int32_t wp = 0; wp < kWChunks; ++wp) {
      const int32_t wr = ld_r0 + wp * kWRowStep;
      const int32_t gn = tile_n + wr;
      uint4 wf = make_uint4(0u, 0u, 0u, 0u);
      uint4 wg = make_uint4(0u, 0u, 0u, 0u);
      if (gn < D) {
        const size_t woff = static_cast<size_t>(gn) * 64u + static_cast<size_t>(ld_c);
        wf = *reinterpret_cast<const uint4*>(slabs.w_forget[si] + woff);
        wg = *reinterpret_cast<const uint4*>(slabs.w_gain[si] + woff);
      }
      *reinterpret_cast<uint4*>(&sm.gemm.sWf[wr][swz0]) = wf;
      *reinterpret_cast<uint4*>(&sm.gemm.sWg[wr][swz0]) = wg;
    }
    mid_lds_barrier();

#pragma unroll
    for (int32_t ks = 0; ks < 64; ks += 16) {
      const int32_t ks0 = ks ^ row_swz;
      const int32_t ks1 = (ks + 8) ^ row_swz;
      const bf16_vec16_t fa = mid_ld_frag16_2x8(
          &sm.gemm.sZ[wm + row_in_16][ks0], &sm.gemm.sZ[wm + row_in_16][ks1]);
      const bf16_vec16_t ff = mid_ld_frag16_2x8(
          &sm.gemm.sWf[wn + row_in_16][ks0], &sm.gemm.sWf[wn + row_in_16][ks1]);
      const bf16_vec16_t fg = mid_ld_frag16_2x8(
          &sm.gemm.sWg[wn + row_in_16][ks0], &sm.gemm.sWg[wn + row_in_16][ks1]);
      acc_f[si] = mid_wmma_bf16(fa, ff, acc_f[si]);
      acc_g[si] = mid_wmma_bf16(fa, fg, acc_g[si]);
    }
    mid_lds_barrier();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t ln = wn + col;

  auto unpack_bf16_pair = [&](uint32_t u, float& f0, float& f1) __attribute__((always_inline)) {
    f0 = mid_bf16_to_f32(static_cast<uint16_t>(u & 0xffffu));
    f1 = mid_bf16_to_f32(static_cast<uint16_t>(u >> 16u));
  };
  float c0, c1, c2, c3, c4, c5, c6, c7;
  unpack_bf16_pair(cu.x, c0, c1);
  unpack_bf16_pair(cu.y, c2, c3);
  unpack_bf16_pair(cu.z, c4, c5);
  unpack_bf16_pair(cu.w, c6, c7);

#pragma unroll
  for (int32_t si = 0; si < 3; ++si) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t lm = wm + i * 2 + half_off;
      sm.epi.sF[lm][ln] = mid_fast_tanh(acc_f[si][i]);
      sm.epi.sG[lm][ln] = mid_fast_tanh(acc_g[si][i]);
    }
    mid_lds_barrier();

    if (cu_ok) {
      uint4 mu = make_uint4(0u, 0u, 0u, 0u);
      if (slabs.h_msg_bf16[si]) {
        mu = *reinterpret_cast<const uint4*>(slabs.h_msg_bf16[si] + cu_off);
      } else {
        const float* mp = slabs.h_msg[si] + cu_off;
        mu = mid_pack_bf16_u4(
            *reinterpret_cast<const float4*>(mp),
            *reinterpret_cast<const float4*>(mp + 4));
      }
      float m0, m1, m2, m3, m4, m5, m6, m7;
      unpack_bf16_pair(mu.x, m0, m1);
      unpack_bf16_pair(mu.y, m2, m3);
      unpack_bf16_pair(mu.z, m4, m5);
      unpack_bf16_pair(mu.w, m6, m7);

      const float4 tf0 = *reinterpret_cast<const float4*>(&sm.epi.sF[ld_r0][ld_c]);
      const float4 tf1 = *reinterpret_cast<const float4*>(&sm.epi.sF[ld_r0][ld_c + 4]);
      const float4 tg0 = *reinterpret_cast<const float4*>(&sm.epi.sG[ld_r0][ld_c]);
      const float4 tg1 = *reinterpret_cast<const float4*>(&sm.epi.sG[ld_r0][ld_c + 4]);

      const uint4 out_u4 = make_uint4(
          mid_pack_bf16_pair((1.0f - tf0.x) * c0 + tg0.x * m0,
                             (1.0f - tf0.y) * c1 + tg0.y * m1),
          mid_pack_bf16_pair((1.0f - tf0.z) * c2 + tg0.z * m2,
                             (1.0f - tf0.w) * c3 + tg0.w * m3),
          mid_pack_bf16_pair((1.0f - tf1.x) * c4 + tg1.x * m4,
                             (1.0f - tf1.y) * c5 + tg1.y * m5),
          mid_pack_bf16_pair((1.0f - tf1.z) * c6 + tg1.z * m6,
                             (1.0f - tf1.w) * c7 + tg1.w * m7));
      if (slabs.out_bf16[si]) {
        *reinterpret_cast<uint4*>(slabs.out_bf16[si] + cu_off) = out_u4;
      }
      if (slabs.out_f32[si]) {
        *reinterpret_cast<float4*>(slabs.out_f32[si] + cu_off) = make_float4(
            (1.0f - tf0.x) * c0 + tg0.x * m0, (1.0f - tf0.y) * c1 + tg0.y * m1,
            (1.0f - tf0.z) * c2 + tg0.z * m2, (1.0f - tf0.w) * c3 + tg0.w * m3);
        *reinterpret_cast<float4*>(slabs.out_f32[si] + cu_off + 4) = make_float4(
            (1.0f - tf1.x) * c4 + tg1.x * m4, (1.0f - tf1.y) * c5 + tg1.y * m5,
            (1.0f - tf1.z) * c6 + tg1.z * m6, (1.0f - tf1.w) * c7 + tg1.w * m7);
      }
    }
    if (si < 2) mid_lds_barrier();
  }
}

// Grid: (ceil(D / 64), ceil(M / 16), 1), Block: 128 (18.0 KiB LDS).
__global__ void __launch_bounds__(128) k_midbatch_msggate_qkv_up_combine_swa_16x64_bf16_wmma(
    MidbatchMsgGateUpSlabs slabs, int32_t M, int32_t D, int32_t rank) {
  mid_msggate_qkv_up_combine_swa_impl<16>(slabs, M, D, rank);
}

// Grid: (ceil(D / 64), ceil(M / 32), 1), Block: 256 (20.0 KiB LDS).
__global__ void __launch_bounds__(256) k_midbatch_msggate_qkv_up_combine_swa_32x64_bf16_wmma(
    MidbatchMsgGateUpSlabs slabs, int32_t M, int32_t D, int32_t rank) {
  mid_msggate_qkv_up_combine_swa_impl<32>(slabs, M, D, rank);
}

// ---------------------------------------------------------------------------
// 3. Mid-Batch QKV / O-Proj (M = 8..112) Kernels
// ---------------------------------------------------------------------------

// Compact 32x64x32 BF16 Fused6 WMMA accepting FP32 (kBf16In=false, zero f32_to_bf16 pass)
// or BF16 (kBf16In=true). Closes M = 17..112 gap on is_looped=true and doubles W_o N-tiles.
// Grid: (slabs.off[n_slabs], ceil(M / 32), 1), Block: 128, LDS: 7,680 B (7.5 KiB).
// Requires (K & 31) == 0.
template <bool kBf16In>
__global__ void ANNUL_LAUNCH_BOUNDS(128, 8, 4) k_midbatch_bf16_wmma_32x64_fused6(
    hip_gemm_moe::hip_kernels::FusedGemvSlabs6 slabs,
    const void* __restrict__ X,
    const float* __restrict__ single_bias,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
  constexpr int32_t kBm = 32;
  constexpr int32_t kBn = 64;
  constexpr int32_t kBk = 32;

  const int32_t g_n_tile = static_cast<int32_t>(blockIdx.x);
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  if (n_slabs <= 0 || n_slabs > 6 || g_n_tile < 0 || g_n_tile >= slabs.off[n_slabs] ||
      tile_m >= M || M <= 0 || K <= 0) return;

  int32_t si = 0;
#pragma unroll
  for (int32_t s = 0; s < 6; ++s) {
    if (s < n_slabs && g_n_tile >= slabs.off[s]) si = s;
  }
  const uint16_t* __restrict__ W_bf16 = slabs.w[si];
  float* __restrict__ Y = slabs.y[si];
  const int32_t N = slabs.n[si];
  const int32_t tile_n = (g_n_tile - slabs.off[si]) * kBn;

  __shared__ alignas(16) uint16_t sX[kBm][kBk + 8];  // 2,560 B
  __shared__ alignas(16) uint16_t sW[kBn][kBk + 8];  // 5,120 B -> 7,680 B

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;  // 0 or 16
  const int32_t wn = (wave & 1) * 32;   // 0 or 32
  const int32_t row_in_16 = lane & 15;

  f32_vec8_t acc0{}, acc1{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
  }

  const int32_t ld_r = tid >> 2;        // 0..31
  const int32_t ld_c = (tid & 3) << 3;  // 0, 8, 16, 24
  const int32_t gm_x = tile_m + ld_r;
  const bool xm_ok = (gm_x < M);
  const uint16_t* x_b16_row =
      (kBf16In && xm_ok) ? (reinterpret_cast<const uint16_t*>(X) + static_cast<size_t>(gm_x) * static_cast<size_t>(K))
                         : nullptr;
  const float* x_f32_row =
      (!kBf16In && xm_ok) ? (reinterpret_cast<const float*>(X) + static_cast<size_t>(gm_x) * static_cast<size_t>(K))
                          : nullptr;
  const bool w0_ok = (tile_n + ld_r < N);
  const bool w1_ok = (tile_n + 32 + ld_r < N);
  const uint16_t* w0_row = w0_ok ? (W_bf16 + static_cast<size_t>(tile_n + ld_r) * static_cast<size_t>(K)) : nullptr;
  const uint16_t* w1_row = w1_ok ? (W_bf16 + static_cast<size_t>(tile_n + 32 + ld_r) * static_cast<size_t>(K)) : nullptr;

  auto load_tile = [&](int32_t k0, uint4& xv, uint4& wv0, uint4& wv1) __attribute__((always_inline)) {
    const int32_t gk = k0 + ld_c;
    const bool k_ok = (gk + 7 < K);
    if constexpr (kBf16In) {
      xv = (x_b16_row && k_ok) ? *reinterpret_cast<const uint4*>(x_b16_row + gk) : make_uint4(0u, 0u, 0u, 0u);
    } else {
      if (x_f32_row && k_ok) {
        xv = mid_pack_bf16_u4(
            *reinterpret_cast<const float4*>(x_f32_row + gk),
            *reinterpret_cast<const float4*>(x_f32_row + gk + 4));
      } else {
        xv = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    wv0 = (w0_row && k_ok) ? *reinterpret_cast<const uint4*>(w0_row + gk) : make_uint4(0u, 0u, 0u, 0u);
    wv1 = (w1_row && k_ok) ? *reinterpret_cast<const uint4*>(w1_row + gk) : make_uint4(0u, 0u, 0u, 0u);
  };

  uint4 xv{}, wv0{}, wv1{};
  if (K > 0) {
    load_tile(0, xv, wv0, wv1);
    *reinterpret_cast<uint4*>(&sX[ld_r][ld_c]) = xv;
    *reinterpret_cast<uint4*>(&sW[ld_r][ld_c]) = wv0;
    *reinterpret_cast<uint4*>(&sW[ld_r + 32][ld_c]) = wv1;
    mid_lds_barrier();
  }

  for (int32_t k0 = 0; k0 < K; k0 += kBk) {
    const int32_t k_next = k0 + kBk;
    const bool has_next = (k_next < K);
    uint4 nx{}, nw0{}, nw1{};
    if (has_next) load_tile(k_next, nx, nw0, nw1);

#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const bf16_vec16_t fa = mid_ld_frag16(&sX[wm + row_in_16][ks]);
      const bf16_vec16_t fb0 = mid_ld_frag16(&sW[wn + row_in_16][ks]);
      const bf16_vec16_t fb1 = mid_ld_frag16(&sW[wn + 16 + row_in_16][ks]);
      acc0 = mid_wmma_bf16(fa, fb0, acc0);
      acc1 = mid_wmma_bf16(fa, fb1, acc1);
    }

    if (has_next) {
      mid_lds_barrier();
      *reinterpret_cast<uint4*>(&sX[ld_r][ld_c]) = nx;
      *reinterpret_cast<uint4*>(&sW[ld_r][ld_c]) = nw0;
      *reinterpret_cast<uint4*>(&sW[ld_r + 32][ld_c]) = nw1;
      mid_lds_barrier();
    }
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn0 = tile_n + wn + col;
  const int32_t gn1 = tile_n + wn + 16 + col;
  if (gn0 < N) {
    const float b0 = (n_slabs == 1 && single_bias) ? single_bias[gn0] : 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = tile_m + wm + i * 2 + half_off;
      if (gm < M) Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn0] = acc0[i] + b0;
    }
  }
  if (gn1 < N) {
    const float b1 = (n_slabs == 1 && single_bias) ? single_bias[gn1] : 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = tile_m + wm + i * 2 + half_off;
      if (gm < M) Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn1] = acc1[i] + b1;
    }
  }
}

// Compact 32x64x64 Q8_0 Fused6 WMMA accepting FP32 (kBf16In=false, zero f32_to_bf16 pass)
// or BF16 (kBf16In=true). Doubles N-tiles vs 32x128 for M = 17..112.
// Grid: (slabs.off[n_slabs], ceil(M / 32), 1), Block: 128, LDS: 13,824 B (13.5 KiB).
// Requires (K & 63) == 0.
template <bool kBf16In>
__global__ void __launch_bounds__(128) k_midbatch_q8_0_wmma_32x64_fused6(
    hip_gemm_moe::hip_kernels::FusedQ8Slabs6 slabs,
    const void* __restrict__ X,
    const float* __restrict__ single_bias,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
  constexpr int32_t kBm = 32;
  constexpr int32_t kBn = 64;
  constexpr int32_t kBk = 64;

  const int32_t g_n_tile = static_cast<int32_t>(blockIdx.x);
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  if (n_slabs <= 0 || n_slabs > 6 || g_n_tile < 0 || g_n_tile >= slabs.off[n_slabs] ||
      tile_m >= M || M <= 0 || K <= 0) return;

  int32_t si = 0;
#pragma unroll
  for (int32_t s = 0; s < 6; ++s) {
    if (s < n_slabs && g_n_tile >= slabs.off[s]) si = s;
  }
  const uint8_t* __restrict__ W_q8 = slabs.w[si];
  float* __restrict__ Y = slabs.y[si];
  const int32_t N = slabs.n[si];
  const int32_t tile_n = (g_n_tile - slabs.off[si]) * kBn;

  alignas(16) __shared__ uint16_t sX[kBm][kBk + 8];  // 4,608 B
  alignas(16) __shared__ uint16_t sW[kBn][kBk + 8];  // 9,216 B -> 13,824 B

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;  // 0 or 16
  const int32_t wn = (wave & 1) * 32;   // 0 or 32
  const int32_t row_in_16 = lane & 15;
  const int32_t nblk = K >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * quant::kQ8_0BlockBytes;

  f32_vec8_t acc0{}, acc1{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
  }

  const int32_t x_r = tid >> 3;        // 0..15
  const int32_t x_c = (tid & 7) << 3;  // 0..56 step 8
  const int32_t gm0 = tile_m + x_r;
  const int32_t gm1 = tile_m + x_r + 16;

  const int32_t p = lane >> 4;
  const int32_t g = lane & 15;
  const int32_t base_pair_lane = p << 4;
  const int32_t next_lane = base_pair_lane + ((g < 15) ? (g + 1) : 15);
  const int32_t w_row_base = wave * 16;

  auto load_x_pair = [&](int32_t b0, uint4& xv0, uint4& xv1) __attribute__((always_inline)) {
    const int32_t g_col = (b0 << 5) + x_c;
    const bool k_ok = (g_col + 7 < K);
    if constexpr (kBf16In) {
      const uint16_t* xb = reinterpret_cast<const uint16_t*>(X);
      xv0 = (gm0 < M && k_ok) ? *reinterpret_cast<const uint4*>(xb + static_cast<size_t>(gm0) * static_cast<size_t>(K) + g_col)
                              : make_uint4(0u, 0u, 0u, 0u);
      xv1 = (gm1 < M && k_ok) ? *reinterpret_cast<const uint4*>(xb + static_cast<size_t>(gm1) * static_cast<size_t>(K) + g_col)
                              : make_uint4(0u, 0u, 0u, 0u);
    } else {
      const float* xf = reinterpret_cast<const float*>(X);
      if (gm0 < M && k_ok) {
        const float* p0 = xf + static_cast<size_t>(gm0) * static_cast<size_t>(K) + g_col;
        xv0 = mid_pack_bf16_u4(*reinterpret_cast<const float4*>(p0), *reinterpret_cast<const float4*>(p0 + 4));
      } else {
        xv0 = make_uint4(0u, 0u, 0u, 0u);
      }
      if (gm1 < M && k_ok) {
        const float* p1 = xf + static_cast<size_t>(gm1) * static_cast<size_t>(K) + g_col;
        xv1 = mid_pack_bf16_u4(*reinterpret_cast<const float4*>(p1), *reinterpret_cast<const float4*>(p1 + 4));
      } else {
        xv1 = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  if (nblk > 0) {
    uint4 xv0, xv1;
    uint32_t wu[8], wlast[8];
    load_x_pair(0, xv0, xv1);
    mid_load_q8_w16(W_q8, N, tile_n, w_row_base, row_bytes, 0, nblk, p, g, wu, wlast);
    *reinterpret_cast<uint4*>(&sX[x_r][x_c]) = xv0;
    *reinterpret_cast<uint4*>(&sX[x_r + 16][x_c]) = xv1;
    mid_store_q8_w16<kBk + 8>(sW, N, tile_n, w_row_base, 0, nblk, p, g, base_pair_lane, next_lane, wu, wlast);
    mid_lds_barrier();
  }

  for (int32_t b0 = 0; b0 < nblk; b0 += 2) {
    const int32_t b_next = b0 + 2;
    const bool has_next = (b_next < nblk);
    uint4 nx0{}, nx1{};
    uint32_t nwu[8]{}, nwlast[8]{};
    if (has_next) {
      load_x_pair(b_next, nx0, nx1);
      mid_load_q8_w16(W_q8, N, tile_n, w_row_base, row_bytes, b_next, nblk, p, g, nwu, nwlast);
    }

#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const bf16_vec16_t fa = mid_ld_frag16(&sX[wm + row_in_16][ks]);
      const bf16_vec16_t fb0 = mid_ld_frag16(&sW[wn + row_in_16][ks]);
      const bf16_vec16_t fb1 = mid_ld_frag16(&sW[wn + 16 + row_in_16][ks]);
      acc0 = mid_wmma_bf16(fa, fb0, acc0);
      acc1 = mid_wmma_bf16(fa, fb1, acc1);
    }

    if (has_next) {
      mid_lds_barrier();
      *reinterpret_cast<uint4*>(&sX[x_r][x_c]) = nx0;
      *reinterpret_cast<uint4*>(&sX[x_r + 16][x_c]) = nx1;
      mid_store_q8_w16<kBk + 8>(sW, N, tile_n, w_row_base, b_next, nblk, p, g, base_pair_lane, next_lane, nwu, nwlast);
      mid_lds_barrier();
    }
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn0 = tile_n + wn + col;
  const int32_t gn1 = tile_n + wn + 16 + col;
  if (gn0 < N) {
    const float b0 = (n_slabs == 1 && single_bias) ? single_bias[gn0] : 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = tile_m + wm + i * 2 + half_off;
      if (gm < M) Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn0] = acc0[i] + b0;
    }
  }
  if (gn1 < N) {
    const float b1 = (n_slabs == 1 && single_bias) ? single_bias[gn1] : 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = tile_m + wm + i * 2 + half_off;
      if (gm < M) Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn1] = acc1[i] + b1;
    }
  }
}

// Fused Coalesced 32x64 WMMA BF16 W_o + post_attn ShortConv4 + residual add (+ trace) for M <= 32.
// Grid: (ceil(D / 64), 1, 1), Block: 128, LDS: 8,192 B (8.0 KiB). Requires M <= 32 && (q_dim & 31) == 0.
__global__ void __launch_bounds__(128) k_midbatch_w_o_bf16_wmma_32x64_sconv(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ X,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    uint16_t* __restrict__ hist_live,
    uint16_t* __restrict__ hist_trace,
    int32_t n_visits,
    int32_t visit,
    int32_t M,
    int32_t D,
    int32_t q_dim,
    bool add_to_out) {
  constexpr int32_t kBm = 32;
  constexpr int32_t kBn = 64;
  constexpr int32_t kBk = 32;

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * kBn;
  if (tile_n >= D || M <= 0 || M > kBm || q_dim <= 0) return;

  union SharedUnion {
    struct {
      alignas(16) uint16_t sX[kBm][kBk + 8];
      alignas(16) uint16_t sW[kBn][kBk + 8];
    } gemm;
    alignas(16) float sOut[kBn][kBm];  // 8,192 B
  };
  __shared__ SharedUnion smem;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;
  const int32_t wn = (wave & 1) * 32;
  const int32_t row_in_16 = lane & 15;

  f32_vec8_t acc0{}, acc1{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
  }

  const int32_t ld_r = tid >> 2;
  const int32_t ld_c = (tid & 3) << 3;
  const float* x_row = (ld_r < M) ? (X + static_cast<size_t>(ld_r) * static_cast<size_t>(q_dim)) : nullptr;
  const uint16_t* w0_row =
      (tile_n + ld_r < D) ? (W_bf16 + static_cast<size_t>(tile_n + ld_r) * static_cast<size_t>(q_dim)) : nullptr;
  const uint16_t* w1_row =
      (tile_n + 32 + ld_r < D) ? (W_bf16 + static_cast<size_t>(tile_n + 32 + ld_r) * static_cast<size_t>(q_dim)) : nullptr;

  for (int32_t k0 = 0; k0 < q_dim; k0 += kBk) {
    const int32_t gk = k0 + ld_c;
    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
    if (x_row) {
      xv = mid_pack_bf16_u4(
          *reinterpret_cast<const float4*>(x_row + gk),
          *reinterpret_cast<const float4*>(x_row + gk + 4));
    }
    *reinterpret_cast<uint4*>(&smem.gemm.sX[ld_r][ld_c]) = xv;
    *reinterpret_cast<uint4*>(&smem.gemm.sW[ld_r][ld_c]) =
        w0_row ? *reinterpret_cast<const uint4*>(w0_row + gk) : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&smem.gemm.sW[ld_r + 32][ld_c]) =
        w1_row ? *reinterpret_cast<const uint4*>(w1_row + gk) : make_uint4(0u, 0u, 0u, 0u);
    mid_lds_barrier();

#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const bf16_vec16_t fa = mid_ld_frag16(&smem.gemm.sX[wm + row_in_16][ks]);
      const bf16_vec16_t fb0 = mid_ld_frag16(&smem.gemm.sW[wn + row_in_16][ks]);
      const bf16_vec16_t fb1 = mid_ld_frag16(&smem.gemm.sW[wn + 16 + row_in_16][ks]);
      acc0 = mid_wmma_bf16(fa, fb0, acc0);
      acc1 = mid_wmma_bf16(fa, fb1, acc1);
    }
    mid_lds_barrier();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t gm = wm + i * 2 + half_off;
    if (gm < M) {
      smem.sOut[wn + col][gm] = acc0[i];
      smem.sOut[wn + 16 + col][gm] = acc1[i];
    }
  }
  mid_lds_barrier();

  if (tid < kBn) {
    mid_apply_sconv4_spans<kBm>(
        smem.sOut, tid, tile_n + tid, D, y_out, weight_c4, spans, n_spans,
        hist_live, hist_trace, n_visits, visit, add_to_out);
  }
}

// Fused Coalesced 32x64 WMMA Q8_0 W_o + post_attn ShortConv4 + residual add (+ trace) for M <= 32.
// Grid: (ceil(D / 64), 1, 1), Block: 128, LDS: 13,824 B (13.5 KiB). Requires M <= 32 && (q_dim & 63) == 0.
__global__ void ANNUL_LAUNCH_BOUNDS(128, 8, 4) k_midbatch_w_o_q8_wmma_32x64_sconv(
    const uint8_t* __restrict__ W_q8,
    const float* __restrict__ X,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    uint16_t* __restrict__ hist_live,
    uint16_t* __restrict__ hist_trace,
    int32_t n_visits,
    int32_t visit,
    int32_t M,
    int32_t D,
    int32_t q_dim,
    bool add_to_out) {
  constexpr int32_t kBm = 32;
  constexpr int32_t kBn = 64;
  constexpr int32_t kBk = 64;

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * kBn;
  if (tile_n >= D || M <= 0 || M > kBm || q_dim <= 0) return;

  union SharedUnion {
    struct {
      alignas(16) uint16_t sX[kBm][kBk + 8];  // 4,608 B
      alignas(16) uint16_t sW[kBn][kBk + 8];  // 9,216 B -> 13,824 B
    } gemm;
    alignas(16) float sOut[kBn][kBm];         // 8,192 B
  };
  __shared__ SharedUnion smem;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;
  const int32_t wn = (wave & 1) * 32;
  const int32_t row_in_16 = lane & 15;
  const int32_t nblk = q_dim >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * quant::kQ8_0BlockBytes;

  f32_vec8_t acc0{}, acc1{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
  }

  const int32_t x_r = tid >> 3;        // 0..15
  const int32_t x_c = (tid & 7) << 3;  // 0..56 step 8
  const int32_t p = lane >> 4;
  const int32_t g = lane & 15;
  const int32_t base_pair_lane = p << 4;
  const int32_t next_lane = base_pair_lane + ((g < 15) ? (g + 1) : 15);
  const int32_t w_row_base = wave * 16;

  auto load_x_pair = [&](int32_t b0, uint4& xv0, uint4& xv1) __attribute__((always_inline)) {
    const int32_t g_col = (b0 << 5) + x_c;
    const bool k_ok = (g_col + 7 < q_dim);
    if (x_r < M && k_ok) {
      const float* p0 = X + static_cast<size_t>(x_r) * static_cast<size_t>(q_dim) + g_col;
      xv0 = mid_pack_bf16_u4(*reinterpret_cast<const float4*>(p0), *reinterpret_cast<const float4*>(p0 + 4));
    } else {
      xv0 = make_uint4(0u, 0u, 0u, 0u);
    }
    if ((x_r + 16) < M && k_ok) {
      const float* p1 = X + static_cast<size_t>(x_r + 16) * static_cast<size_t>(q_dim) + g_col;
      xv1 = mid_pack_bf16_u4(*reinterpret_cast<const float4*>(p1), *reinterpret_cast<const float4*>(p1 + 4));
    } else {
      xv1 = make_uint4(0u, 0u, 0u, 0u);
    }
  };

  for (int32_t b0 = 0; b0 < nblk; b0 += 2) {
    uint4 xv0, xv1;
    uint32_t wu[8], wlast[8];
    load_x_pair(b0, xv0, xv1);
    mid_load_q8_w16(W_q8, D, tile_n, w_row_base, row_bytes, b0, nblk, p, g, wu, wlast);
    *reinterpret_cast<uint4*>(&smem.gemm.sX[x_r][x_c]) = xv0;
    *reinterpret_cast<uint4*>(&smem.gemm.sX[x_r + 16][x_c]) = xv1;
    mid_store_q8_w16<kBk + 8>(
        smem.gemm.sW, D, tile_n, w_row_base, b0, nblk, p, g, base_pair_lane, next_lane, wu, wlast);
    mid_lds_barrier();

#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const bf16_vec16_t fa = mid_ld_frag16(&smem.gemm.sX[wm + row_in_16][ks]);
      const bf16_vec16_t fb0 = mid_ld_frag16(&smem.gemm.sW[wn + row_in_16][ks]);
      const bf16_vec16_t fb1 = mid_ld_frag16(&smem.gemm.sW[wn + 16 + row_in_16][ks]);
      acc0 = mid_wmma_bf16(fa, fb0, acc0);
      acc1 = mid_wmma_bf16(fa, fb1, acc1);
    }
    mid_lds_barrier();
  }

  mid_lds_barrier();
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t gm = wm + i * 2 + half_off;
    if (gm < M) {
      smem.sOut[wn + col][gm] = acc0[i];
      smem.sOut[wn + 16 + col][gm] = acc1[i];
    }
  }
  mid_lds_barrier();

  mid_apply_sconv4_spans<kBm>(
      smem.sOut, tid & 63, tile_n + (tid & 63), D, y_out, weight_c4, spans, n_spans,
      hist_live, hist_trace, n_visits, visit, add_to_out, tid >> 6, 2);
}

// High-occupancy software-pipelined 32x32 WMMA BF16 W_o + 4-wave parallel ShortConv4 epilogue.
// 2x more WGs than 32x64 (72 WGs across 40 CUs), half the VGPRs, full 32-lane coalesced spans.
// Grid: (ceil(D / 32), 1, 1), Block: 128 (4 waves), LDS: 5,120 B (5.0 KiB).
__global__ void ANNUL_LAUNCH_BOUNDS(128, 8, 4) k_midbatch_w_o_bf16_wmma_32x32_sconv(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ X,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    uint16_t* __restrict__ hist_live,
    uint16_t* __restrict__ hist_trace,
    int32_t n_visits,
    int32_t visit,
    int32_t M,
    int32_t D,
    int32_t q_dim,
    bool add_to_out) {
  constexpr int32_t kBm = 32;
  constexpr int32_t kBn = 32;
  constexpr int32_t kBk = 32;

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * kBn;
  if (tile_n >= D || M <= 0 || M > kBm || q_dim <= 0) return;

  union SharedUnion {
    struct {
      alignas(16) uint16_t sX[kBm][kBk + 8];  // 2,560 B
      alignas(16) uint16_t sW[kBn][kBk + 8];  // 2,560 B -> 5,120 B
    } gemm;
    alignas(16) float sOut[kBn][kBm];         // 4,096 B
  };
  __shared__ SharedUnion smem;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;  // 0 or 16
  const int32_t wn = (wave & 1) * 16;   // 0 or 16
  const int32_t row_in_16 = lane & 15;

  f32_vec8_t acc{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) acc[i] = 0.0f;

  const int32_t ld_r = tid >> 2;        // 0..31
  const int32_t ld_c = (tid & 3) << 3;  // 0, 8, 16, 24
  const float* x_row = (ld_r < M) ? (X + static_cast<size_t>(ld_r) * static_cast<size_t>(q_dim)) : nullptr;
  const uint16_t* w_row =
      (tile_n + ld_r < D) ? (W_bf16 + static_cast<size_t>(tile_n + ld_r) * static_cast<size_t>(q_dim)) : nullptr;

  auto load_tile = [&](int32_t k0, uint4& xv, uint4& wv) __attribute__((always_inline)) {
    const int32_t gk = k0 + ld_c;
    const bool k_ok = (gk + 7 < q_dim);
    xv = (x_row && k_ok)
             ? mid_pack_bf16_u4(*reinterpret_cast<const float4*>(x_row + gk),
                                *reinterpret_cast<const float4*>(x_row + gk + 4))
             : make_uint4(0u, 0u, 0u, 0u);
    wv = (w_row && k_ok) ? *reinterpret_cast<const uint4*>(w_row + gk) : make_uint4(0u, 0u, 0u, 0u);
  };

  if (q_dim > 0) {
    uint4 xv, wv;
    load_tile(0, xv, wv);
    *reinterpret_cast<uint4*>(&smem.gemm.sX[ld_r][ld_c]) = xv;
    *reinterpret_cast<uint4*>(&smem.gemm.sW[ld_r][ld_c]) = wv;
    mid_lds_barrier();
  }

  for (int32_t k0 = 0; k0 < q_dim; k0 += kBk) {
    const int32_t k_next = k0 + kBk;
    const bool has_next = (k_next < q_dim);
    uint4 nx{}, nw{};
    if (has_next) load_tile(k_next, nx, nw);

#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const bf16_vec16_t fa = mid_ld_frag16(&smem.gemm.sX[wm + row_in_16][ks]);
      const bf16_vec16_t fb = mid_ld_frag16(&smem.gemm.sW[wn + row_in_16][ks]);
      acc = mid_wmma_bf16(fa, fb, acc);
    }

    if (has_next) {
      mid_lds_barrier();
      *reinterpret_cast<uint4*>(&smem.gemm.sX[ld_r][ld_c]) = nx;
      *reinterpret_cast<uint4*>(&smem.gemm.sW[ld_r][ld_c]) = nw;
      mid_lds_barrier();
    }
  }

  mid_lds_barrier();
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t gm = wm + i * 2 + half_off;
    if (gm < M) smem.sOut[wn + col][gm] = acc[i];
  }
  mid_lds_barrier();

  mid_apply_sconv4_spans<kBm>(
      smem.sOut, lane, tile_n + lane, D, y_out, weight_c4, spans, n_spans,
      hist_live, hist_trace, n_visits, visit, add_to_out, wave, 4);
}

// High-occupancy software-pipelined 32x32 WMMA Q8_0 W_o + 4-wave parallel ShortConv4 epilogue.
// 2x more WGs than 32x64 (72 WGs across 40 CUs), ~half VGPRs (kPairs=4), full 32-lane coalesced spans.
// Grid: (ceil(D / 32), 1, 1), Block: 128 (4 waves), LDS: 9,216 B (9.0 KiB).
__global__ void ANNUL_LAUNCH_BOUNDS(128, 6, 4) k_midbatch_w_o_q8_wmma_32x32_sconv(
    const uint8_t* __restrict__ W_q8,
    const float* __restrict__ X,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    uint16_t* __restrict__ hist_live,
    uint16_t* __restrict__ hist_trace,
    int32_t n_visits,
    int32_t visit,
    int32_t M,
    int32_t D,
    int32_t q_dim,
    bool add_to_out) {
  constexpr int32_t kBm = 32;
  constexpr int32_t kBn = 32;
  constexpr int32_t kBk = 64;

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * kBn;
  if (tile_n >= D || M <= 0 || M > kBm || q_dim <= 0) return;

  union SharedUnion {
    struct {
      alignas(16) uint16_t sX[kBm][kBk + 8];  // 4,608 B
      alignas(16) uint16_t sW[kBn][kBk + 8];  // 4,608 B -> 9,216 B
    } gemm;
    alignas(16) float sOut[kBn][kBm];         // 4,096 B
  };
  __shared__ SharedUnion smem;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;  // 0 or 16
  const int32_t wn = (wave & 1) * 16;   // 0 or 16
  const int32_t row_in_16 = lane & 15;
  const int32_t nblk = q_dim >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * quant::kQ8_0BlockBytes;

  f32_vec8_t acc{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) acc[i] = 0.0f;

  const int32_t x_r = tid >> 3;        // 0..15
  const int32_t x_c = (tid & 7) << 3;  // 0..56 step 8
  const int32_t p = lane >> 4;
  const int32_t g = lane & 15;
  const int32_t base_pair_lane = p << 4;
  const int32_t next_lane = base_pair_lane + ((g < 15) ? (g + 1) : 15);
  const int32_t w_row_base = wave * 8;  // 4 waves x 8 rows = 32 rows

  auto load_x_pair = [&](int32_t b0, uint4& xv0, uint4& xv1) __attribute__((always_inline)) {
    const int32_t g_col = (b0 << 5) + x_c;
    const bool k_ok = (g_col + 7 < q_dim);
    if (x_r < M && k_ok) {
      const float* p0 = X + static_cast<size_t>(x_r) * static_cast<size_t>(q_dim) + g_col;
      xv0 = mid_pack_bf16_u4(*reinterpret_cast<const float4*>(p0), *reinterpret_cast<const float4*>(p0 + 4));
    } else {
      xv0 = make_uint4(0u, 0u, 0u, 0u);
    }
    if ((x_r + 16) < M && k_ok) {
      const float* p1 = X + static_cast<size_t>(x_r + 16) * static_cast<size_t>(q_dim) + g_col;
      xv1 = mid_pack_bf16_u4(*reinterpret_cast<const float4*>(p1), *reinterpret_cast<const float4*>(p1 + 4));
    } else {
      xv1 = make_uint4(0u, 0u, 0u, 0u);
    }
  };

  if (nblk > 0) {
    uint4 xv0, xv1;
    uint32_t wu[4], wlast[4];
    load_x_pair(0, xv0, xv1);
    mid_load_q8_w<4>(W_q8, D, tile_n, w_row_base, row_bytes, 0, nblk, p, g, wu, wlast);
    *reinterpret_cast<uint4*>(&smem.gemm.sX[x_r][x_c]) = xv0;
    *reinterpret_cast<uint4*>(&smem.gemm.sX[x_r + 16][x_c]) = xv1;
    mid_store_q8_w<kBk + 8, 4>(
        smem.gemm.sW, D, tile_n, w_row_base, 0, nblk, p, g, base_pair_lane, next_lane, wu, wlast);
    mid_lds_barrier();
  }

  for (int32_t b0 = 0; b0 < nblk; b0 += 2) {
    const int32_t b_next = b0 + 2;
    const bool has_next = (b_next < nblk);
    uint4 nx0{}, nx1{};
    uint32_t nwu[4]{}, nwlast[4]{};
    if (has_next) {
      load_x_pair(b_next, nx0, nx1);
      mid_load_q8_w<4>(W_q8, D, tile_n, w_row_base, row_bytes, b_next, nblk, p, g, nwu, nwlast);
    }

#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const bf16_vec16_t fa = mid_ld_frag16(&smem.gemm.sX[wm + row_in_16][ks]);
      const bf16_vec16_t fb = mid_ld_frag16(&smem.gemm.sW[wn + row_in_16][ks]);
      acc = mid_wmma_bf16(fa, fb, acc);
    }

    if (has_next) {
      mid_lds_barrier();
      *reinterpret_cast<uint4*>(&smem.gemm.sX[x_r][x_c]) = nx0;
      *reinterpret_cast<uint4*>(&smem.gemm.sX[x_r + 16][x_c]) = nx1;
      mid_store_q8_w<kBk + 8, 4>(
          smem.gemm.sW, D, tile_n, w_row_base, b_next, nblk, p, g, base_pair_lane, next_lane, nwu, nwlast);
      mid_lds_barrier();
    }
  }

  mid_lds_barrier();
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t gm = wm + i * 2 + half_off;
    if (gm < M) smem.sOut[wn + col][gm] = acc[i];
  }
  mid_lds_barrier();

  mid_apply_sconv4_spans<kBm>(
      smem.sOut, lane, tile_n + lane, D, y_out, weight_c4, spans, n_spans,
      hist_live, hist_trace, n_visits, visit, add_to_out, wave, 4);
}

// High-CU exact small-N GEMV/GEMM (F32 or BF16 weights x F32 or BF16 acts, e.g. MoE router N=128)
// for M = 9..128. Replaces 2..4 WG WMMA with N*ceil(M/32) = 128..512 WGs, 0 B LDS, 0 barriers.
// Grid: (N, ceil(M / 32), 1), Block: 128 (4 waves x 8 rows/wave). Requires (K & 3) == 0.
template <bool kBf16W, bool kBf16X>
__global__ void __launch_bounds__(128, 8) k_midbatch_gemv_1row_wg_mr32(
    const void* __restrict__ W,
    const void* __restrict__ X,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  const int32_t n = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 32 + wave * 8;
  if (n >= N || m_base >= M || K <= 0) return;

  const int32_t m_lim = (M - m_base < 8) ? (M - m_base) : 8;
  const size_t w_row_off = static_cast<size_t>(n) * static_cast<size_t>(K);

  float acc[8]{};
#pragma unroll
  for (int32_t t = 0; t < 8; ++t) acc[t] = 0.0f;

  for (int32_t k = lane * 4; k < K; k += 128) {
    float4 w4;
    if constexpr (kBf16W) {
      const uint2 wb = *reinterpret_cast<const uint2*>(
          reinterpret_cast<const uint16_t*>(W) + w_row_off + static_cast<size_t>(k));
      w4.x = mid_bf16_to_f32(static_cast<uint16_t>(wb.x & 0xffffu));
      w4.y = mid_bf16_to_f32(static_cast<uint16_t>(wb.x >> 16u));
      w4.z = mid_bf16_to_f32(static_cast<uint16_t>(wb.y & 0xffffu));
      w4.w = mid_bf16_to_f32(static_cast<uint16_t>(wb.y >> 16u));
    } else {
      w4 = *reinterpret_cast<const float4*>(
          reinterpret_cast<const float*>(W) + w_row_off + static_cast<size_t>(k));
    }
#pragma unroll
    for (int32_t t = 0; t < 8; ++t) {
      if (t < m_lim) {
        const size_t xoff = static_cast<size_t>(m_base + t) * static_cast<size_t>(K) + static_cast<size_t>(k);
        if constexpr (kBf16X) {
          const uint2 xb = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(X) + xoff);
          const float x0 = mid_bf16_to_f32(static_cast<uint16_t>(xb.x & 0xffffu));
          const float x1 = mid_bf16_to_f32(static_cast<uint16_t>(xb.x >> 16u));
          const float x2 = mid_bf16_to_f32(static_cast<uint16_t>(xb.y & 0xffffu));
          const float x3 = mid_bf16_to_f32(static_cast<uint16_t>(xb.y >> 16u));
          acc[t] = fmaf(w4.x, x0, fmaf(w4.y, x1, fmaf(w4.z, x2, fmaf(w4.w, x3, acc[t]))));
        } else {
          const float4 x4 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(X) + xoff);
          acc[t] = fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, fmaf(w4.z, x4.z, fmaf(w4.w, x4.w, acc[t]))));
        }
      }
    }
  }

  const float b = bias ? bias[n] : 0.0f;
#pragma unroll
  for (int32_t t = 0; t < 8; ++t) {
    if (t < m_lim) {
      const float s = mid_warp_sum32(acc[t]);
      if (lane == 0) {
        Y[static_cast<size_t>(m_base + t) * static_cast<size_t>(N) + static_cast<size_t>(n)] = s + b;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Mid-Batch MoE (M = 17..112) Kernels
// ---------------------------------------------------------------------------

// Fused Multi-Row (M <= 128) Top-8 Sigmoid+Bias Router + Parallel Bucket & Tile Ticket Builder.
// Eliminates router_top8_sigmoid_bias_ragged + hist + scan + scatter (4 -> 1 dispatch/visit).
// Grid: (1, 1, 1), Block: 256, LDS: 7,240 B (7.1 KiB). Requires M <= 128, 8 <= n_experts <= 256, top_k == 8.
__global__ void __launch_bounds__(256) k_midbatch_router_top8_tickets_multi(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t M,
    int32_t n_experts,
    int32_t tile_rows,
    int32_t max_tickets,
    float route_scale,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ bucket_token,
    int32_t* __restrict__ bucket_slot,
    hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    int32_t* __restrict__ num_tickets,
    int32_t* __restrict__ slot_to_bucket) {
  if (blockIdx.x != 0 || M < 0 || M > 128 || n_experts <= 0 || tile_rows <= 0 || max_tickets <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t total = M * 8;

  __shared__ int32_t s_cnt[256];
  __shared__ int32_t s_off[257];
  __shared__ int32_t s_cur[256];
  __shared__ int32_t s_topk[1024];  // 4,096 B (supports M <= 128 x top_k=8)
  __shared__ int32_t s_wsum[8];
  __shared__ int32_t s_twsum[8];
  __shared__ int32_t s_nt;

  s_cnt[tid] = 0;
  __syncthreads();

  float b_reg[8];
#pragma unroll
  for (int32_t r = 0; r < 8; ++r) {
    const int32_t e = lane + r * 32;
    b_reg[r] = (bias && e < n_experts) ? bias[e] : 0.0f;
  }

  for (int32_t m = wave; m < M; m += 8) {
    const float* row_lg = logits + static_cast<size_t>(m) * static_cast<size_t>(n_experts);
    float p[8];
    float sc[8];
#pragma unroll
    for (int32_t r = 0; r < 8; ++r) {
      const int32_t e = lane + r * 32;
      if (e < n_experts) {
        float pv = 1.0f / (1.0f + __expf(-row_lg[e]));
        if (!(pv == pv)) pv = 0.0f;
        p[r] = pv;
        float s = pv + b_reg[r];
        if (!(s == s)) s = -1e29f;
        sc[r] = s;
      } else {
        p[r] = 0.0f;
        sc[r] = -1e30f;
      }
    }

    float sum_p = 0.0f;
    int32_t my_cid = 0;
    float my_cp = 0.0f;
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      float bv = sc[0];
      int32_t bi = lane;
#pragma unroll
      for (int32_t r = 1; r < 8; ++r) {
        if (sc[r] > bv) {
          bv = sc[r];
          bi = lane + r * 32;
        }
      }
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off, 32);
        const int32_t oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      const int32_t win_lane = bi & 31;
      const int32_t win_r = bi >> 5;
      float local_win_p = 0.0f;
      if (lane == win_lane) {
#pragma unroll
        for (int32_t r = 0; r < 8; ++r) {
          if (r == win_r) {
            local_win_p = p[r];
            sc[r] = -1e30f;
          }
        }
      }
      const float win_p = __shfl(local_win_p, win_lane, 32);
      sum_p += win_p;
      if (lane == k) {
        my_cid = bi;
        my_cp = win_p;
      }
    }
    if (lane < 8) {
      const float inv = (sum_p > 0.0f) ? (route_scale / sum_p) : 0.0f;
      const int32_t slot = m * 8 + lane;
      topk_ids[slot] = my_cid;
      topk_weights[slot] = my_cp * inv;
      s_topk[slot] = my_cid;
      if (my_cid >= 0 && my_cid < n_experts && my_cid < 256) {
        atomicAdd(&s_cnt[my_cid], 1);
      }
    }
  }
  __syncthreads();

  const int32_t c = (tid < n_experts) ? s_cnt[tid] : 0;
  int32_t v = c;
#pragma unroll
  for (int32_t off = 1; off < 32; off <<= 1) {
    const int32_t up = __shfl_up(v, off, 32);
    if (lane >= off) v += up;
  }
  if (lane == 31) s_wsum[wave] = v;
  __syncthreads();

  if (tid == 0) {
    int32_t acc = 0;
#pragma unroll
    for (int32_t w = 0; w < 8; ++w) {
      const int32_t cur = s_wsum[w];
      s_wsum[w] = acc;
      acc += cur;
    }
  }
  __syncthreads();

  const int32_t end = v + s_wsum[wave];
  const int32_t beg = end - c;
  s_cur[tid] = beg;
  s_off[tid] = beg;
  if (tid == 255) s_off[256] = end;

  const int32_t t_cnt = (tid < n_experts && c > 0) ? ((c + tile_rows - 1) / tile_rows) : 0;
  int32_t tv = t_cnt;
#pragma unroll
  for (int32_t off = 1; off < 32; off <<= 1) {
    const int32_t up = __shfl_up(tv, off, 32);
    if (lane >= off) tv += up;
  }
  if (lane == 31) s_twsum[wave] = tv;
  __syncthreads();

  if (tid == 0) {
    int32_t acc = 0;
#pragma unroll
    for (int32_t w = 0; w < 8; ++w) {
      const int32_t cur = s_twsum[w];
      s_twsum[w] = acc;
      acc += cur;
    }
  }
  __syncthreads();

  const int32_t t_end = tv + s_twsum[wave];
  const int32_t t_beg = t_end - t_cnt;
  if (tid == 255) {
    const int32_t nt = (t_end < max_tickets) ? t_end : max_tickets;
    s_nt = nt;
    *num_tickets = nt;
  }
  for (int32_t k = 0; k < t_cnt; ++k) {
    if (t_beg + k < max_tickets) {
      const int32_t pos = beg + k * tile_rows;
      const int32_t cnt = ((end - pos) < tile_rows) ? (end - pos) : tile_rows;
      tickets[t_beg + k] = hip_gemm_moe::ExpertTileTicket{tid, pos, cnt};
    }
  }
  __syncthreads();

  if (tid <= n_experts) expert_offsets[tid] = s_off[tid];
  if (tid == 0 && n_experts == 256) expert_offsets[256] = s_off[256];

  for (int32_t idx = tid; idx < total; idx += 256) {
    const int32_t e = s_topk[idx];
    if (e >= 0 && e < n_experts && e < 256) {
      const int32_t dst = atomicAdd(&s_cur[e], 1);
      bucket_token[dst] = idx >> 3;
      bucket_slot[dst] = idx;
      if (slot_to_bucket) slot_to_bucket[idx] = dst;
    }
  }

  const int32_t nt = s_nt;
  for (int32_t i = nt + tid; i < max_tickets; i += 256) {
    tickets[i] = hip_gemm_moe::ExpertTileTicket{0, 0, 0};
  }
}

// Mid-Batch MoE W13 SOA BF16 WMMA (kBm = 16 or 32, kBn = 64, kBk = 32, Block = 128).
// Supports IQ2_S, IQ3_S, and IQ2_XXS SOA weight layouts.
// Optional direct token gather: pass bucket_token != nullptr with X_in_bf16 = act_bf16 to skip
// scatter_x_bf16 completely, or pass bucket_token == nullptr with X_in_bf16 = X_bucket_bf16.
// Grid: ((logical_inter + 63) / 64, max_tickets, 1), Block: 128.
// LDS: IQ2_S/IQ2_XXS <= 20.8 KiB; IQ3_S <= 14.8 KiB. Expected VGPRs: ~72..96, priv=0, spill=0.
template <uint32_t kFmt, int32_t kBm>
__global__ void __launch_bounds__(128) k_midbatch_moe_w13_soa_wmma_bf16(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const uint16_t* __restrict__ X_in_bf16,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_token,  // optional: nullptr => X_in_bf16 is bucket-ordered
    const uint64_t* __restrict__ iq2s_cb,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* __restrict__ mid_out_bf16,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
  static_assert(kBm == 16 || kBm == 32, "kBm must be 16 or 32");
  static_assert(
      kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S) ||
      kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S) ||
      kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS),
      "kFmt must be IQ2_S, IQ3_S, or IQ2_XXS");

  constexpr bool kIsIq2s = (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S));
  constexpr bool kIsIq3s = (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S));
  constexpr bool kIsIq2xxs = (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS));
  constexpr int32_t kWnSub = (kBm == 16) ? 1 : 2;

  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < kBm) ? tk.count : kBm;
  if (cnt <= 0 || D <= 0 || logical_inter <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (kBm == 16) ? 0 : ((wave >> 1) * 16);
  const int32_t wn = (kBm == 16) ? (wave * 16) : ((wave & 1) * 32);
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t row_in_16 = lane & 15;

  __shared__ int32_t s_tok[kBm];
  __shared__ alignas(16) uint16_t sX[kBm][32 + 8];
  __shared__ alignas(16) uint16_t sWg[64][32 + 8];
  __shared__ alignas(16) uint16_t sWu[64][32 + 8];
  __shared__ alignas(16) uint64_t s_cb2[kIsIq2s ? 1024 : (kIsIq2xxs ? 256 : 1)];
  __shared__ alignas(16) uint32_t s_cb3[kIsIq3s ? 512 : 1];

  if (bucket_token && tid < cnt) s_tok[tid] = bucket_token[tk.bucket_start + tid];
  if constexpr (kIsIq3s) {
    for (int32_t i = tid; i < 512; i += 128) s_cb3[i] = iq3s_cb[i];
  } else if constexpr (kIsIq2s) {
    for (int32_t i = tid; i < 1024; i += 128) s_cb2[i] = iq2s_cb[i];
  } else {
    for (int32_t i = tid; i < 256; i += 128) {
      s_cb2[i] = hip_gemm_moe::hip_kernels::kDevIq2XxsGrid[i];
    }
  }
  __syncthreads();

  const int32_t nb = D >> 8;
  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint16_t* d_slab16 = nullptr;
  const uint4* sub_slab_xxs = nullptr;
  const uint32_t* d_slab_xxs = nullptr;
  if constexpr (kIsIq2s) {
    const size_t blk_slab =
        static_cast<size_t>(2 * logical_inter) * static_cast<size_t>(nb) * vellum_moe_soa::kIq2SW13SoaBlk80Bytes;
    d_slab16 = reinterpret_cast<const uint16_t*>(exp_ptr + blk_slab);
  } else if constexpr (kIsIq3s) {
    const size_t blk_slab =
        static_cast<size_t>(2 * logical_inter) * static_cast<size_t>(nb) * vellum_moe_soa::kIq3SSoaBlk108Bytes;
    d_slab16 = reinterpret_cast<const uint16_t*>(exp_ptr + blk_slab);
  } else {
    sub_slab_xxs = reinterpret_cast<const uint4*>(exp_ptr);
    d_slab_xxs = reinterpret_cast<const uint32_t*>(
        exp_ptr + inkwell_moe_soa::iq2xxs_w13_soa_sub_slab_bytes(D, logical_inter));
  }

  f32_vec8_t acc_g[kWnSub]{};
  f32_vec8_t acc_u[kWnSub]{};
#pragma unroll
  for (int32_t in = 0; in < kWnSub; ++in) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc_g[in][i] = 0.0f;
      acc_u[in][i] = 0.0f;
    }
  }

  const int32_t x_r = tid >> 2;        // 0..31
  const int32_t x_c = (tid & 3) << 3;  // 0, 8, 16, 24
  const uint16_t* x_ptr = nullptr;
  if (x_r < cnt) {
    const int32_t row_idx = bucket_token ? s_tok[x_r] : (tk.bucket_start + x_r);
    x_ptr = X_in_bf16 + static_cast<size_t>(row_idx) * static_cast<size_t>(D);
  }

  // 128 threads = 32 row-pairs (x2 via rp = 0..1 -> 64 rows) x 2 (gate/up) x 2 (k half 0/16).
  const int32_t w_r0 = tid >> 2;         // 0..31
  const int32_t is_up = (tid >> 1) & 1;  // 0 or 1
  const int32_t w_c = (tid & 1) << 4;    // 0 or 16
  const int32_t l0_const = (w_c >> 3) & 2;

  uint4 pf_x = make_uint4(0u, 0u, 0u, 0u);
  uint32_t pf_w0[2]{}, pf_w1[2]{};
  float pf_d[2]{};

  auto prefetch_w = [&](int32_t k0) __attribute__((always_inline)) {
#pragma unroll
    for (int32_t rp = 0; rp < 2; ++rp) {
      const int32_t gr = tile_n + w_r0 + rp * 32;
      const bool w_valid = (gr < logical_inter);
      if constexpr (kIsIq2s) {
        vellum_moe_soa::hip_kernels::dev_prefetch_iq2s_4row_soa_16(
            exp_ptr, d_slab16, gr >> 1, ((gr & 1) << 1) | is_up, nb, k0, l0_const, w_valid,
            pf_w0[rp], pf_w1[rp], pf_d[rp]);
      } else if constexpr (kIsIq3s) {
        vellum_moe_soa::hip_kernels::dev_prefetch_iq3s_4row_soa_16(
            exp_ptr, d_slab16, gr >> 1, ((gr & 1) << 1) | is_up, nb, k0, l0_const, w_valid,
            pf_w0[rp], pf_w1[rp], pf_d[rp]);
      } else {
        uint2 qa{};
        inkwell_moe_soa::hip_kernels::dev_prefetch_w13_iq2xxs_soa_32(
            sub_slab_xxs, d_slab_xxs, gr, nb, is_up, k0, w_valid, qa, pf_d[rp]);
        pf_w0[rp] = qa.x;
        pf_w1[rp] = qa.y;
      }
    }
  };

  if (0 < D) {
    if (x_ptr) pf_x = *reinterpret_cast<const uint4*>(x_ptr + x_c);
    prefetch_w(0);
  }

  for (int32_t k0 = 0; k0 < D; k0 += 32) {
    if (x_r < kBm) {
      *reinterpret_cast<uint4*>(&sX[x_r][x_c]) = pf_x;
    }
#pragma unroll
    for (int32_t rp = 0; rp < 2; ++rp) {
      const int32_t w_r = w_r0 + rp * 32;
      const int32_t gr = tile_n + w_r;
      uint16_t* dst16 = is_up ? &sWu[w_r][w_c] : &sWg[w_r][w_c];
      if (gr < logical_inter) {
        if constexpr (kIsIq2s) {
          hip_gemm_moe::hip_kernels::dev_decode_iq2s_16_bf16_words(
              pf_w0[rp], pf_w1[rp], pf_d[rp], l0_const, s_cb2, dst16);
        } else if constexpr (kIsIq3s) {
          hip_gemm_moe::hip_kernels::dev_decode_iq3s_16_bf16_words(
              pf_w0[rp], pf_w1[rp], pf_d[rp], (k0 >> 5) & 7, l0_const, s_cb3, dst16);
        } else {
          inkwell_moe_soa::hip_kernels::dev_decode_w13_iq2xxs_soa_16(
              make_uint2(pf_w0[rp], pf_w1[rp]), pf_d[rp], l0_const, s_cb2, dst16);
        }
      } else {
        *reinterpret_cast<uint4*>(dst16) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(dst16 + 8) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    mid_lds_barrier();

    if (k0 + 32 < D) {
      if (x_ptr) pf_x = *reinterpret_cast<const uint4*>(x_ptr + k0 + 32 + x_c);
      prefetch_w(k0 + 32);
    }

    if (wm < cnt) {
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const bf16_vec16_t fa = mid_ld_frag16(&sX[wm + row_in_16][ks]);
#pragma unroll
        for (int32_t in = 0; in < kWnSub; ++in) {
          const bf16_vec16_t fg = mid_ld_frag16(&sWg[wn + in * 16 + row_in_16][ks]);
          const bf16_vec16_t fu = mid_ld_frag16(&sWu[wn + in * 16 + row_in_16][ks]);
          acc_g[in] = mid_wmma_bf16(fa, fg, acc_g[in]);
          acc_u[in] = mid_wmma_bf16(fa, fu, acc_u[in]);
        }
  #if defined(__HIP_DEVICE_COMPILE__)
      __builtin_amdgcn_sched_barrier(0);
#endif
      }
    }
    mid_lds_barrier();
  }

  if (wm >= cnt) return;
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < kWnSub; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < logical_inter) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = wm + i * 2 + half_off;
        if (gm < cnt) {
          mid_out_bf16[static_cast<size_t>(tk.bucket_start + gm) * static_cast<size_t>(logical_inter) +
                       static_cast<size_t>(gn)] =
              mid_f32_to_bf16(hip_gemm_moe::situ_f32(acc_g[in][i], acc_u[in][i], situ_beta, situ_lb));
        }
      }
    }
  }
}

// Mid-Batch MoE W2 SOA BF16 WMMA (kBm = 16 or 32, kBn = 64, kBk = 32, Block = 128).
// Supports IQ3_S and IQ2_S 4-row SOA W2 layouts. Doubles N-tiles vs 64x128.
// Grid: ((D + 63) / 64, max_tickets, 1), Block: 128.
// LDS: IQ3_S <= 9.7 KiB; IQ2_S <= 15.7 KiB. Expected VGPRs: ~56..80, priv=0, spill=0.
template <uint32_t kFmt, int32_t kBm>
__global__ void __launch_bounds__(128) k_midbatch_moe_w2_soa_wmma_bf16(
    const uint8_t* __restrict__ dn_soa_base,
    size_t dn_expert_stride,
    const uint16_t* __restrict__ mid_in_bf16,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  static_assert(kBm == 16 || kBm == 32, "kBm must be 16 or 32");
  static_assert(
      kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S) ||
      kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S),
      "kFmt must be IQ3_S or IQ2_S");

  constexpr bool kIsIq2s = (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S));
  constexpr int32_t kWnSub = (kBm == 16) ? 1 : 2;

  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < kBm) ? tk.count : kBm;
  if (cnt <= 0 || D <= 0 || logical_inter <= 0 || stored_dn_inter <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (kBm == 16) ? 0 : ((wave >> 1) * 16);
  const int32_t wn = (kBm == 16) ? (wave * 16) : ((wave & 1) * 32);
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t row_in_16 = lane & 15;

  __shared__ int32_t s_tok_slot[kBm];
  __shared__ alignas(16) uint16_t sX[kBm][32 + 8];
  __shared__ alignas(16) uint16_t sW[64][32 + 8];
  __shared__ alignas(16) uint64_t s_cb2[kIsIq2s ? 1024 : 1];
  __shared__ alignas(16) uint32_t s_cb3[kIsIq2s ? 1 : 512];

  if (tid < cnt) s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
  if constexpr (kIsIq2s) {
    for (int32_t i = tid; i < 1024; i += 128) s_cb2[i] = iq2s_cb[i];
  } else {
    for (int32_t i = tid; i < 512; i += 128) s_cb3[i] = iq3s_cb[i];
  }
  __syncthreads();

  const int32_t nb_stored = stored_dn_inter >> 8;
  const uint8_t* exp_ptr = dn_soa_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const uint16_t* d_slab = reinterpret_cast<const uint16_t*>(
      exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) *
                    (kIsIq2s ? inkwell_moe_soa::kIq2SW2SoaBlk80Bytes
                             : vellum_moe_soa::kIq3SSoaBlk108Bytes));

  f32_vec8_t acc[kWnSub]{};
#pragma unroll
  for (int32_t in = 0; in < kWnSub; ++in) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) acc[in][i] = 0.0f;
  }

  const int32_t x_r = tid >> 2;        // 0..31
  const int32_t x_c = (tid & 3) << 3;  // 0, 8, 16, 24
  const uint16_t* x_ptr =
      (x_r < cnt) ? (mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r) * static_cast<size_t>(logical_inter))
                  : nullptr;

  const int32_t w_r = tid >> 1;        // 0..63
  const int32_t w_c = (tid & 1) << 4;  // 0 or 16
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < D);
  const int32_t l0_const = (w_c >> 3) & 2;

  uint4 pf_x = make_uint4(0u, 0u, 0u, 0u);
  uint32_t pf_w0 = 0u, pf_w1 = 0u;
  float pf_d = 0.0f;

  auto prefetch_w = [&](int32_t k0) __attribute__((always_inline)) {
    if constexpr (kIsIq2s) {
      inkwell_moe_soa::hip_kernels::dev_prefetch_w2_iq2s_soa_16(
          exp_ptr, d_slab, gr, nb_stored, k0, l0_const, w_valid, pf_w0, pf_w1, pf_d);
    } else {
      vellum_moe_soa::hip_kernels::dev_prefetch_iq3s_4row_soa_16(
          exp_ptr, d_slab, gr >> 2, gr & 3, nb_stored, k0, l0_const, w_valid, pf_w0, pf_w1, pf_d);
    }
  };

  if (0 < logical_inter) {
    if (x_ptr) pf_x = *reinterpret_cast<const uint4*>(x_ptr + x_c);
    prefetch_w(0);
  }

  for (int32_t k0 = 0; k0 < logical_inter; k0 += 32) {
    if (x_r < kBm) {
      *reinterpret_cast<uint4*>(&sX[x_r][x_c]) = pf_x;
    }
    if (w_valid) {
      if constexpr (kIsIq2s) {
        hip_gemm_moe::hip_kernels::dev_decode_iq2s_16_bf16_words(
            pf_w0, pf_w1, pf_d, l0_const, s_cb2, &sW[w_r][w_c]);
      } else {
        hip_gemm_moe::hip_kernels::dev_decode_iq3s_16_bf16_words(
            pf_w0, pf_w1, pf_d, (k0 >> 5) & 7, l0_const, s_cb3, &sW[w_r][w_c]);
      }
    } else {
      *reinterpret_cast<uint4*>(&sW[w_r][w_c]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sW[w_r][w_c + 8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    mid_lds_barrier();

    if (k0 + 32 < logical_inter) {
      if (x_ptr) pf_x = *reinterpret_cast<const uint4*>(x_ptr + k0 + 32 + x_c);
      prefetch_w(k0 + 32);
    }

    if (wm < cnt) {
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const bf16_vec16_t fa = mid_ld_frag16(&sX[wm + row_in_16][ks]);
#pragma unroll
        for (int32_t in = 0; in < kWnSub; ++in) {
          const bf16_vec16_t fb = mid_ld_frag16(&sW[wn + in * 16 + row_in_16][ks]);
          acc[in] = mid_wmma_bf16(fa, fb, acc[in]);
        }
  #if defined(__HIP_DEVICE_COMPILE__)
      __builtin_amdgcn_sched_barrier(0);
#endif
      }
    }
    mid_lds_barrier();
  }

  if (wm >= cnt) return;
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < kWnSub; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < D) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = wm + i * 2 + half_off;
        if (gm < cnt) {
          slot_out_bf16[static_cast<size_t>(s_tok_slot[gm]) * static_cast<size_t>(D) +
                        static_cast<size_t>(gn)] = mid_f32_to_bf16(acc[in][i]);
        }
      }
    }
  }
}

}  // namespace hip_kernels

#endif  // __HIP_PLATFORM_AMD__ || __HIPCC__ || __CUDACC__

}  // namespace kps::keel::midbatch_opt
