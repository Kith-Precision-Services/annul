// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Clean-Room Inkling-2-Mini Loop Controller, AttnRes, ShortConv4,
// QRKV Norm/Clip/Paged-KV Store, and Softcap Unembed (Dual Host + HIP Kernels).
//
// Zero borrowed Strata/llama/ggml symbols or headers. Built directly over
// vellum_hip_backend.hpp, vellum_hip_arena.hpp, and e8_lattice_quant.hpp.
// Host-testable with zero ROCm SDK required; AMD RDNA3.5 (gfx1151) Wave32
// HIP kernels enabled when compiled with __HIP_PLATFORM_AMD__.

#pragma once

#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/vellum_hip_arena.hpp"
#include "kps/keel/vellum_hip_backend.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)
#include "kps/keel/gpu_compat.hpp"
#endif

namespace kps::keel::hip_ops {

inline constexpr int32_t kInklingPhysLayers = 24;
inline constexpr int32_t kInklingLoopStart = 6;
inline constexpr int32_t kInklingLoopEnd = 18;
inline constexpr int32_t kInklingLoopCount = 3;
inline constexpr int32_t kInklingTotalVisits = 48;
inline constexpr int32_t kInklingAttnResBlockSize = 6;
inline constexpr int32_t kInklingLoopGateRank = 64;
inline constexpr int32_t kInklingShortConvTaps = 4;
inline constexpr int32_t kInklingRelDim = 16;
inline constexpr int32_t kInklingRelExtent = 1024;
inline constexpr int32_t kInklingLogScaleFloor = 8192;
inline constexpr float kInklingLogScaleAlpha = 0.1f;
inline constexpr float kInklingRmsEps = 1e-6f;
inline constexpr float kInklingQkL2Clip = 22.6274166f;
inline constexpr float kInklingRelL2Clip = 8.0f;
inline constexpr float kInklingFinalSoftcap = 30.0f;
inline constexpr int32_t kInklingVocabUnpadded = 200058;

// ---------------------------------------------------------------------------
// 1. Inkling-2-Mini 24 -> 48 Looped Visit Schedule
// ---------------------------------------------------------------------------

struct VellumVisitInfo {
  int32_t visit = 0;            // 0..47
  int32_t phys_layer = 0;       // 0..23
  int32_t loop_pass = 0;        // 0..2 inside loop, 0 outside
  bool is_loop = false;         // true for visits 6..41 (phys 6..17 x 3)
  bool is_global = false;       // true when phys_layer % 6 == 5 (8 global visits)
  int32_t swa_visit_idx = -1;   // 0..39 for SWA visits, -1 for Global
  int32_t global_visit_idx = -1;// 0..7 for Global visits, -1 for SWA
  int32_t attnres_block = 0;    // visit / 6 (0..7)
};

[[nodiscard]] constexpr std::array<VellumVisitInfo, kInklingTotalVisits>
make_inkling2_visit_schedule() noexcept {
  std::array<VellumVisitInfo, kInklingTotalVisits> sched{};
  int32_t v = 0;
  int32_t swa_i = 0;
  int32_t glob_i = 0;

  auto emit = [&](int32_t phys, int32_t pass, bool in_loop) {
    const bool is_glob = (phys % 6) == 5;
    sched[static_cast<size_t>(v)] = VellumVisitInfo{
        v,
        phys,
        pass,
        in_loop,
        is_glob,
        is_glob ? -1 : swa_i++,
        is_glob ? glob_i++ : -1,
        v / kInklingAttnResBlockSize,
    };
    ++v;
  };

  for (int32_t l = 0; l < kInklingLoopStart; ++l) emit(l, 0, false);
  for (int32_t pass = 0; pass < kInklingLoopCount; ++pass) {
    for (int32_t l = kInklingLoopStart; l < kInklingLoopEnd; ++l) {
      emit(l, pass, true);
    }
  }
  for (int32_t l = kInklingLoopEnd; l < kInklingPhysLayers; ++l) emit(l, 0, false);
  return sched;
}

// ---------------------------------------------------------------------------
// 2. RMSNorm (eps=1e-6), AttnRes Depth Mix (block_size=6), & Rank-64 Loop Ctrl
// ---------------------------------------------------------------------------

inline void rmsnorm_host(
    const float* x,
    const float* weight,
    float* out,
    int32_t n_rows,
    int32_t dim,
    float eps = kInklingRmsEps) {
  if (!x || !out || n_rows < 0 || dim <= 0) {
    throw std::invalid_argument("rmsnorm_host: invalid arguments");
  }
  for (int32_t r = 0; r < n_rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(dim);
    float* yr = out + static_cast<size_t>(r) * static_cast<size_t>(dim);
    double sum_sq = 0.0;
    for (int32_t j = 0; j < dim; ++j) {
      const double v = static_cast<double>(xr[j]);
      sum_sq += v * v;
    }
    const float inv_rms = static_cast<float>(
        1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + static_cast<double>(eps)));
    if (weight) {
      for (int32_t j = 0; j < dim; ++j) {
        yr[j] = xr[j] * inv_rms * weight[j];
      }
    } else {
      for (int32_t j = 0; j < dim; ++j) {
        yr[j] = xr[j] * inv_rms;
      }
    }
  }
}

// Block Attention Residuals (AttnRes) depth mix across S depth sources
// (completed block summaries + current intra-block partial sum).
// For each row r:
//   k_s = unit_rmsnorm(V_s[r], eps)
//   alpha = softmax_s(<query, k_s>)
//   out[r] = sum_s alpha_s * V_s[r]
inline void attnres_depth_mix_host(
    std::span<const float* const> sources,
    const float* query,
    float* out,
    int32_t n_rows,
    int32_t dim,
    float eps = kInklingRmsEps) {
  if (sources.empty() || !query || !out || n_rows < 0 || dim <= 0) {
    throw std::invalid_argument("attnres_depth_mix_host: invalid arguments");
  }
  const size_t n_src = sources.size();
  std::vector<double> logits(n_src);
  std::vector<double> probs(n_src);

  for (int32_t r = 0; r < n_rows; ++r) {
    const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(dim);
    double max_logit = -std::numeric_limits<double>::infinity();
    for (size_t s = 0; s < n_src; ++s) {
      const float* vs = sources[s] + row_off;
      double sum_sq = 0.0;
      double dot = 0.0;
      for (int32_t j = 0; j < dim; ++j) {
        const double v = static_cast<double>(vs[j]);
        sum_sq += v * v;
        dot += static_cast<double>(query[j]) * v;
      }
      const double inv_rms =
          1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + static_cast<double>(eps));
      const double ell = dot * inv_rms;
      logits[s] = ell;
      if (ell > max_logit) max_logit = ell;
    }

    double exp_sum = 0.0;
    for (size_t s = 0; s < n_src; ++s) {
      probs[s] = std::exp(logits[s] - max_logit);
      exp_sum += probs[s];
    }
    const double inv_sum = (exp_sum > 0.0) ? (1.0 / exp_sum) : 0.0;
    for (size_t s = 0; s < n_src; ++s) probs[s] *= inv_sum;

    float* yr = out + row_off;
    for (int32_t j = 0; j < dim; ++j) {
      double acc = 0.0;
      for (size_t s = 0; s < n_src; ++s) {
        acc += probs[s] * static_cast<double>(sources[s][row_off + static_cast<size_t>(j)]);
      }
      yr[j] = static_cast<float>(acc);
    }
  }
}

// Host helper tracking Block-AttnRes (block_size=6) completed blocks + partial sum.
class AttnResBlockAccumulator {
 public:
  AttnResBlockAccumulator(
      int32_t n_rows,
      int32_t dim,
      int32_t block_size = kInklingAttnResBlockSize)
      : n_rows_(n_rows),
        dim_(dim),
        block_size_(std::max(1, block_size)),
        partial_(static_cast<size_t>(std::max(0, n_rows)) * static_cast<size_t>(std::max(1, dim)),
                 0.0f) {
    if (n_rows <= 0 || dim <= 0) {
      throw std::invalid_argument("AttnResBlockAccumulator: invalid shape");
    }
  }

  // Initialize with embedding state as completed block 0 and zero partial sum.
  void init_from_embedding(const float* embd) {
    if (!embd) throw std::invalid_argument("AttnResBlockAccumulator: null embd");
    const size_t total = static_cast<size_t>(n_rows_) * static_cast<size_t>(dim_);
    completed_.clear();
    completed_.emplace_back(embd, embd + total);
    std::fill(partial_.begin(), partial_.end(), 0.0f);
    has_partial_ = false;
    sublayers_in_block_ = 0;
  }

  // Add a sublayer residual delta into the active block partial sum; commit as
  // a new completed block every `block_size_` sublayers.
  void add_sublayer_delta(const float* delta) {
    if (!delta) throw std::invalid_argument("AttnResBlockAccumulator: null delta");
    const size_t total = static_cast<size_t>(n_rows_) * static_cast<size_t>(dim_);
    for (size_t i = 0; i < total; ++i) {
      partial_[i] += delta[i];
    }
    has_partial_ = true;
    ++sublayers_in_block_;
    if (sublayers_in_block_ >= block_size_) {
      completed_.push_back(partial_);
      std::fill(partial_.begin(), partial_.end(), 0.0f);
      has_partial_ = false;
      sublayers_in_block_ = 0;
    }
  }

  void depth_mix(const float* query, float* out, float eps = kInklingRmsEps) const {
    std::vector<const float*> ptrs;
    ptrs.reserve(completed_.size() + (has_partial_ ? 1u : 0u));
    for (const auto& blk : completed_) ptrs.push_back(blk.data());
    if (has_partial_) ptrs.push_back(partial_.data());
    attnres_depth_mix_host(ptrs, query, out, n_rows_, dim_, eps);
  }

  [[nodiscard]] size_t num_completed_blocks() const noexcept { return completed_.size(); }
  [[nodiscard]] bool has_active_partial() const noexcept { return has_partial_; }
  [[nodiscard]] size_t num_sources() const noexcept {
    return completed_.size() + (has_partial_ ? 1u : 0u);
  }

 private:
  int32_t n_rows_ = 0;
  int32_t dim_ = 0;
  int32_t block_size_ = kInklingAttnResBlockSize;
  std::vector<std::vector<float>> completed_{};
  std::vector<float> partial_{};
  bool has_partial_ = false;
  int32_t sublayers_in_block_ = 0;
};

// Rank-64 tanh loop controller (loop_start=6, loop_end=18, loop_count=3).
// Tensor layouts match GGUF contiguous row order:
//   w_down   : [rank, 2 * dim]  (GGUF dims=[4608, 64])
//   w_forget : [dim, rank]      (GGUF dims=[64, 2304])
//   w_gain   : [dim, rank]      (GGUF dims=[64, 2304])
// Per row:
//   z[k]   = tanh(dot(w_down[k, 0..dim-1], h_cur) + dot(w_down[k, dim..2*dim-1], h_msg))
//   f[j]   = sigmoid(dot(w_forget[j], z))
//   g[j]   = tanh(dot(w_gain[j], z))
//   out[j] = f[j] * h_cur[j] + g[j] * h_msg[j]
inline void loop_controller_rank64_host(
    const float* h_cur,
    const float* h_msg,
    const float* w_down,
    const float* w_forget,
    const float* w_gain,
    float* out,
    int32_t n_rows,
    int32_t dim,
    int32_t rank = kInklingLoopGateRank) {
  if (!h_cur || !h_msg || !w_down || !w_forget || !w_gain || !out ||
      n_rows < 0 || dim <= 0 || rank <= 0) {
    throw std::invalid_argument("loop_controller_rank64_host: invalid arguments");
  }
  const size_t d = static_cast<size_t>(dim);
  const size_t rdim = static_cast<size_t>(rank);
  std::vector<float> z(rdim);

  for (int32_t row = 0; row < n_rows; ++row) {
    const float* hc = h_cur + static_cast<size_t>(row) * d;
    const float* hm = h_msg + static_cast<size_t>(row) * d;
    float* y = out + static_cast<size_t>(row) * d;

    for (size_t k = 0; k < rdim; ++k) {
      const float* wd = w_down + k * (2u * d);
      double acc = 0.0;
      for (size_t j = 0; j < d; ++j) {
        acc += static_cast<double>(wd[j]) * static_cast<double>(hc[j]);
        acc += static_cast<double>(wd[d + j]) * static_cast<double>(hm[j]);
      }
      z[k] = static_cast<float>(std::tanh(acc));
    }

    for (size_t j = 0; j < d; ++j) {
      const float* wf = w_forget + j * rdim;
      const float* wg = w_gain + j * rdim;
      double acc_f = 0.0;
      double acc_g = 0.0;
      for (size_t k = 0; k < rdim; ++k) {
        const double zk = static_cast<double>(z[k]);
        acc_f += static_cast<double>(wf[k]) * zk;
        acc_g += static_cast<double>(wg[k]) * zk;
      }
      const double f = 1.0 / (1.0 + std::exp(-acc_f));
      const double g = std::tanh(acc_g);
      y[j] = static_cast<float>(f * static_cast<double>(hc[j]) +
                                g * static_cast<double>(hm[j]));
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Owner-Local 4-Tap Causal ShortConv4 (Prefill K_p=1..8 + Decode K_d=1..8xL)
//    Guaranteed 0-ULP Bitwise Equivalence Between Parallel Prefill and Decode
// ---------------------------------------------------------------------------

struct ShortConvSpanDesc {
  int32_t slot = 0;
  int32_t row_offset = 0;
  int32_t n_rows = 0;
};
static_assert(std::is_trivially_copyable_v<ShortConvSpanDesc>);

// Exact left-to-right non-contracted 4-tap causal evaluation so parallel
// prefill and token-by-token / batched decode agree to 0 ULP (bitwise identical).
[[nodiscard]] inline float shortconv4_eval_exact(
    float h0,
    float h1,
    float h2,
    float x_cur,
    float w0,
    float w1,
    float w2,
    float w3,
    float bias = 0.0f) noexcept {
  const float p0 = w0 * h0;
  const float p1 = w1 * h1;
  const float p2 = w2 * h2;
  const float p3 = w3 * x_cur;
  return (((p0 + p1) + p2) + p3) + bias;
}

// Optional per-visit speculative trace companion for visit-major batched verify
// across all 48 visits (preserves per-(slot, visit, step) 3-tap BF16 rings when
// each visit executes all L=1..4 rows before advancing to the next visit).
class ShortConvVisitTrace {
 public:
  ShortConvVisitTrace(int32_t max_slots, int32_t n_visits, int32_t channels)
      : max_slots_(max_slots),
        n_visits_(n_visits),
        channels_(channels),
        visit_elems_(static_cast<size_t>(hip_arena::kShortConvHistoryTaps) *
                     static_cast<size_t>(channels)) {
    const size_t total = static_cast<size_t>(max_slots_) *
                         static_cast<size_t>(n_visits_) *
                         static_cast<size_t>(kVellumMaxDecodeRowsPerOwner) *
                         visit_elems_;
    trace_.assign(total, 0u);
  }

  void record(int32_t slot, int32_t visit, int32_t step_idx,
              std::span<const uint16_t> ring_3tap) noexcept {
    if (!valid(slot, visit, step_idx) || ring_3tap.size() != visit_elems_) return;
    std::memcpy(trace_.data() + offset(slot, visit, step_idx),
                ring_3tap.data(), visit_elems_ * sizeof(uint16_t));
  }

  [[nodiscard]] std::span<const uint16_t> view(
      int32_t slot, int32_t visit, int32_t step_idx) const noexcept {
    if (!valid(slot, visit, step_idx)) return {};
    return std::span<const uint16_t>(
        trace_.data() + offset(slot, visit, step_idx), visit_elems_);
  }

  // Restore `pool` for `slot` across all visits to exact post-`keep` state:
  //   keep == 0    -> restores pre-batch snapshot via pool.rollback_slot(slot)
  //   keep in 1..4 -> restores step (keep - 1) ring for every visit into pool
  [[nodiscard]] bool commit_to_pool(
      int32_t slot,
      int32_t keep,
      hip_arena::VellumShortConvHistoryPool& pool) const noexcept {
    if (slot < 0 || slot >= max_slots_ || keep < 0 ||
        keep > kVellumMaxDecodeRowsPerOwner) {
      return false;
    }
    if (keep == 0) return pool.rollback_slot(slot);
    if (!pool.rollback_slot(slot)) return false;
    const size_t ch = static_cast<size_t>(channels_);
    for (int32_t v = 0; v < n_visits_; ++v) {
      const auto saved = view(slot, v, keep - 1);
      if (saved.size() != 3u * ch) return false;
      pool.push_step(slot, v, saved.subspan(0, ch));
      pool.push_step(slot, v, saved.subspan(ch, ch));
      pool.push_step(slot, v, saved.subspan(2u * ch, ch));
    }
    return true;
  }

 private:
  [[nodiscard]] bool valid(int32_t slot, int32_t visit, int32_t step_idx) const noexcept {
    return slot >= 0 && slot < max_slots_ && visit >= 0 && visit < n_visits_ &&
           step_idx >= 0 && step_idx < kVellumMaxDecodeRowsPerOwner;
  }
  [[nodiscard]] size_t offset(int32_t slot, int32_t visit, int32_t step_idx) const noexcept {
    return (((static_cast<size_t>(slot) * static_cast<size_t>(n_visits_) +
              static_cast<size_t>(visit)) *
                 static_cast<size_t>(kVellumMaxDecodeRowsPerOwner) +
             static_cast<size_t>(step_idx)) *
            visit_elems_);
  }

  int32_t max_slots_ = 0;
  int32_t n_visits_ = 0;
  int32_t channels_ = 0;
  size_t visit_elems_ = 0;
  std::vector<uint16_t> trace_{};
};

// Parallel multi-owner ShortConv4 prefill (K_p = 1..8 distinct owner spans).
// Weight layout: weight_c4[c * 4 + tap] (GGUF contiguous dims=[4, channels]).
// Every history tap (t-3, t-2, t-1) is BF16-rounded identically to decode so
// parallel prefill and token-by-token decode are 0-ULP bitwise identical.
inline void shortconv4_prefill_multi_host(
    const float* x_in,
    float* y_out,
    const float* weight_c4,
    const float* bias,
    int32_t channels,
    int32_t visit,
    std::span<const ShortConvSpanDesc> spans,
    hip_arena::VellumShortConvHistoryPool& pool) {
  if (!x_in || !y_out || !weight_c4 || channels <= 0) {
    throw std::invalid_argument("shortconv4_prefill_multi_host: invalid arguments");
  }
  const size_t ch = static_cast<size_t>(channels);
  std::vector<uint16_t> init_hist(3u * ch);
  std::vector<uint16_t> push_buf(ch);

  for (const auto& sp : spans) {
    if (sp.n_rows <= 0) continue;
    const auto hist_view = pool.view_visit(sp.slot, visit);
    if (hist_view.size() != 3u * ch) {
      throw std::invalid_argument("shortconv4_prefill_multi_host: invalid slot/visit in pool");
    }
    std::memcpy(init_hist.data(), hist_view.data(), 3u * ch * sizeof(uint16_t));

    const auto tap_f32 = [&](int32_t r_rel, size_t c) -> float {
      if (r_rel < 0) {
        const size_t idx = static_cast<size_t>(3 + r_rel);
        return quant::bf16_to_f32(init_hist[idx * ch + c]);
      }
      const size_t src = static_cast<size_t>(sp.row_offset + r_rel) * ch + c;
      return quant::bf16_to_f32(quant::f32_to_bf16(x_in[src]));
    };

    for (int32_t r = 0; r < sp.n_rows; ++r) {
      const size_t row_base = static_cast<size_t>(sp.row_offset + r) * ch;
      for (size_t c = 0; c < ch; ++c) {
        const float h0 = tap_f32(r - 3, c);
        const float h1 = tap_f32(r - 2, c);
        const float h2 = tap_f32(r - 1, c);
        const float xc = x_in[row_base + c];
        const float* wc = weight_c4 + c * 4u;
        const float b = bias ? bias[c] : 0.0f;
        y_out[row_base + c] =
            shortconv4_eval_exact(h0, h1, h2, xc, wc[0], wc[1], wc[2], wc[3], b);
      }
    }

    // Advance slot's 3-tap BF16 ring with the final min(3, n_rows) rows.
    const int32_t start_push = std::max(0, sp.n_rows - 3);
    for (int32_t r = start_push; r < sp.n_rows; ++r) {
      const size_t row_base = static_cast<size_t>(sp.row_offset + r) * ch;
      for (size_t c = 0; c < ch; ++c) {
        push_buf[c] = quant::f32_to_bf16(x_in[row_base + c]);
      }
      pool.push_step(sp.slot, visit, push_buf);
    }
  }
}

// Batched decode/verify ShortConv4 (K_d = 1..8 owners x L = 1..4 rows).
// Updates BF16 3-tap history ring in `pool` and records per-step speculative
// rollback traces (into `trace` if provided for multi-visit batches, or directly
// via `pool.record_spec_step` for single-visit batches).
inline void shortconv4_decode_verify_batch_host(
    const float* x_in,
    float* y_out,
    const float* weight_c4,
    const float* bias,
    int32_t channels,
    int32_t visit,
    std::span<const ShortConvSpanDesc> spans,
    hip_arena::VellumShortConvHistoryPool& pool,
    ShortConvVisitTrace* trace = nullptr) {
  if (!x_in || !y_out || !weight_c4 || channels <= 0) {
    throw std::invalid_argument("shortconv4_decode_verify_batch_host: invalid arguments");
  }
  const size_t ch = static_cast<size_t>(channels);
  std::vector<uint16_t> push_buf(ch);

  for (const auto& sp : spans) {
    if (sp.n_rows < 1 || sp.n_rows > kVellumMaxDecodeRowsPerOwner) {
      throw std::invalid_argument("shortconv4_decode_verify_batch_host: invalid n_rows");
    }
    for (int32_t r = 0; r < sp.n_rows; ++r) {
      const auto hist_view = pool.view_visit(sp.slot, visit);
      if (hist_view.size() != 3u * ch) {
        throw std::invalid_argument("shortconv4_decode_verify_batch_host: invalid slot/visit");
      }
      const size_t row_base = static_cast<size_t>(sp.row_offset + r) * ch;
      for (size_t c = 0; c < ch; ++c) {
        const float h0 = quant::bf16_to_f32(hist_view[c]);
        const float h1 = quant::bf16_to_f32(hist_view[ch + c]);
        const float h2 = quant::bf16_to_f32(hist_view[2u * ch + c]);
        const float xc = x_in[row_base + c];
        const float* wc = weight_c4 + c * 4u;
        const float b = bias ? bias[c] : 0.0f;
        y_out[row_base + c] =
            shortconv4_eval_exact(h0, h1, h2, xc, wc[0], wc[1], wc[2], wc[3], b);
        push_buf[c] = quant::f32_to_bf16(xc);
      }
      pool.push_step(sp.slot, visit, push_buf);
      if (trace) {
        trace->record(sp.slot, visit, r, pool.view_visit(sp.slot, visit));
      } else {
        pool.record_spec_step(sp.slot, r);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Fused QRKV Norm + L2 Q/K/R Clip + V-Norm + Tau + d_rel=16 + Paged KV
// ---------------------------------------------------------------------------

struct QrkvRowMeta {
  int32_t slot = 0;
  int32_t pos = 0;
};
static_assert(std::is_trivially_copyable_v<QrkvRowMeta>);

// The first plane addresses distinct KV rows. The optional second plane
// addresses the logical path for global Q/R scaling, including siblings.
[[nodiscard]] inline bool append_query_positions(const VellumMixedFrame& frame,
                                                  std::vector<QrkvRowMeta>& rows) {
  const size_t physical = rows.size();
  if (frame.decode_owners < 1 || frame.decode_owners > kVellumMaxDecodeOwners) return false;
  size_t cursor = 0;
  for (int i = 0; i < frame.decode_owners; ++i) {
    const auto& d = frame.decode[i];
    if (d.n_rows < 1 || d.n_rows > kVellumMaxDecodeRowsPerOwner ||
        static_cast<size_t>(d.n_rows) > physical - cursor) return false;
    for (int r = 0; r < d.n_rows; ++r, ++cursor) {
      if (rows[cursor].slot != d.slot || rows[cursor].pos != int64_t(d.first_pos) + r) return false;
      if (!d.is_tree) continue;
      const int p = d.tree_parent[r];
      if (r == 0) {
        if (p != -1 || d.tree_pos[r] != d.first_pos) return false;
      } else if (p < 0 || p >= r || d.tree_pos[r] != int64_t(d.tree_pos[p]) + 1) {
        return false;
      }
    }
  }
  rows.resize(physical * 2);
  std::copy_n(rows.begin(), physical, rows.begin() + physical);
  size_t base = physical;
  for (int i = 0; i < frame.decode_owners; ++i) {
    const auto& span = frame.decode[i];
    if (span.is_tree) {
      for (int r = 0; r < span.n_rows; ++r) rows[base + r].pos = span.tree_pos[r];
    }
    base += span.n_rows;
  }
  return true;
}

struct QrkvConfig {
  int32_t n_q_heads = 24;
  int32_t n_kv_heads = 8;
  int32_t head_dim = 128;
  int32_t d_rel = kInklingRelDim;
  int32_t rel_extent = kInklingRelExtent;
  float rms_eps = kInklingRmsEps;
  float qk_l2_clip = kInklingQkL2Clip;
  float rel_l2_clip = kInklingRelL2Clip;
  int32_t log_scale_floor = kInklingLogScaleFloor;
  float log_scale_alpha = kInklingLogScaleAlpha;
  bool is_global = false;
  int32_t visit_pool_idx = 0;  // swa_visit_idx (0..39) or global_visit_idx (0..7)
};

// Position-dependent log-scale attention temperature tau(pos) for Global visits.
[[nodiscard]] inline float compute_attention_tau(
    int32_t pos,
    bool is_global,
    int32_t log_scale_floor = kInklingLogScaleFloor,
    float log_scale_alpha = kInklingLogScaleAlpha) noexcept {
  if (!is_global || log_scale_floor <= 0 || pos < log_scale_floor) {
    return 1.0f;
  }
  const double ratio = static_cast<double>(pos + 1) / static_cast<double>(log_scale_floor);
  return static_cast<float>(1.0 + static_cast<double>(log_scale_alpha) * std::log(ratio));
}

// Helper: per-head RMSNorm + optional weight + L2 norm clip + optional scale.
inline void head_rmsnorm_l2clip_scale(
    const float* src,
    const float* weight,
    float* dst,
    int32_t dim,
    float eps,
    float l2_clip,
    float post_scale) noexcept {
  double sum_sq = 0.0;
  for (int32_t j = 0; j < dim; ++j) {
    const double v = static_cast<double>(src[j]);
    sum_sq += v * v;
  }
  const double inv_rms =
      1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + static_cast<double>(eps));

  double norm_sq = 0.0;
  for (int32_t j = 0; j < dim; ++j) {
    const double w = weight ? static_cast<double>(weight[j]) : 1.0;
    const double val = static_cast<double>(src[j]) * inv_rms * w;
    dst[j] = static_cast<float>(val);
    norm_sq += val * val;
  }

  double scale = static_cast<double>(post_scale);
  if (l2_clip > 0.0f) {
    const double l2 = std::sqrt(norm_sq);
    if (l2 > static_cast<double>(l2_clip)) {
      scale *= static_cast<double>(l2_clip) / l2;
    }
  }
  if (scale != 1.0) {
    for (int32_t j = 0; j < dim; ++j) {
      dst[j] = static_cast<float>(static_cast<double>(dst[j]) * scale);
    }
  }
}

// Fused QRKV norm + L2 Q/K/R clip + V-norm + tau + optional d_rel=16 relative
// position bias projection + FP16 paged KV store into VellumPagedKvManager.
inline void qrkv_norm_clip_store_host(
    const QrkvConfig& cfg,
    std::span<const QrkvRowMeta> rows,
    const float* q_in,          // [N, n_q_heads * head_dim]
    const float* k_in,          // [N, n_kv_heads * head_dim]
    const float* v_in,          // [N, n_kv_heads * head_dim]
    const float* r_in,          // [N, n_q_heads * d_rel] (optional if nullptr)
    const float* q_clip_w,      // [n_q_heads * head_dim] (optional)
    const float* r_clip_w,      // [n_q_heads * d_rel] (optional)
    const float* k_norm_w,      // [n_kv_heads * head_dim] (optional)
    const float* v_norm_w,      // [n_kv_heads * head_dim] (optional)
    const float* rel_bias_w,    // [d_rel * rel_extent] row-major [rel_extent, d_rel] or [d_rel, rel_extent]
    float* q_out,               // [N, n_q_heads * head_dim]
    float* r_out,               // [N, n_q_heads * d_rel] (optional if r_in == nullptr)
    float* rel_bias_out,        // [N, n_q_heads * rel_extent] (optional)
    hip_arena::VellumPagedKvManager* kv_mgr,
    std::span<const QrkvRowMeta> query_rows = {}) {
  if (!query_rows.empty()) {
    if (query_rows.size() != rows.size()) throw std::invalid_argument("QRKV query count mismatch");
    for (size_t i = 0; i < rows.size(); ++i) {
      if (query_rows[i].slot != rows[i].slot || query_rows[i].pos < 0 ||
          query_rows[i].pos > rows[i].pos)
        throw std::invalid_argument("QRKV invalid logical owner or position");
    }
  }
  if (!q_in || !k_in || !v_in || !q_out || cfg.n_q_heads <= 0 ||
      cfg.n_kv_heads <= 0 || cfg.head_dim <= 0) {
    throw std::invalid_argument("qrkv_norm_clip_store_host: invalid arguments");
  }
  const size_t q_stride = static_cast<size_t>(cfg.n_q_heads) * static_cast<size_t>(cfg.head_dim);
  const size_t kv_stride = static_cast<size_t>(cfg.n_kv_heads) * static_cast<size_t>(cfg.head_dim);
  const size_t r_stride = static_cast<size_t>(cfg.n_q_heads) * static_cast<size_t>(cfg.d_rel);
  const size_t rb_stride =
      static_cast<size_t>(cfg.n_q_heads) * static_cast<size_t>(cfg.rel_extent);

  std::vector<float> k_tmp(kv_stride);
  std::vector<float> v_tmp(kv_stride);

  for (size_t idx = 0; idx < rows.size(); ++idx) {
    const auto& meta = rows[idx];
    const int32_t pos = query_rows.empty() ? meta.pos : query_rows[idx].pos;
    const float tau = compute_attention_tau(pos, cfg.is_global, cfg.log_scale_floor, cfg.log_scale_alpha);

    // 1. Q heads: RMSNorm + q_clip_w + L2 clip + tau(pos)
    for (int32_t h = 0; h < cfg.n_q_heads; ++h) {
      const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(cfg.head_dim);
      head_rmsnorm_l2clip_scale(
          q_in + idx * q_stride + h_off,
          q_clip_w ? (q_clip_w + h_off) : nullptr,
          q_out + idx * q_stride + h_off,
          cfg.head_dim,
          cfg.rms_eps,
          cfg.qk_l2_clip,
          tau);
    }

    // 2. K heads: RMSNorm + L2 clip; V heads: RMSNorm (v-norm)
    for (int32_t h = 0; h < cfg.n_kv_heads; ++h) {
      const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(cfg.head_dim);
      head_rmsnorm_l2clip_scale(
          k_in + idx * kv_stride + h_off,
          k_norm_w ? (k_norm_w + h_off) : nullptr,
          k_tmp.data() + h_off,
          cfg.head_dim,
          cfg.rms_eps,
          cfg.qk_l2_clip,
          1.0f);
      head_rmsnorm_l2clip_scale(
          v_in + idx * kv_stride + h_off,
          v_norm_w ? (v_norm_w + h_off) : nullptr,
          v_tmp.data() + h_off,
          cfg.head_dim,
          cfg.rms_eps,
          0.0f,  // V-norm has no L2 clip
          1.0f);
    }

    // 3. Store FP16 K & V directly into VellumPagedKvManager (SWA ring or Global pool)
    if (kv_mgr) {
      uint16_t* k_dst = cfg.is_global
                            ? kv_mgr->global_token_ptr(meta.slot, cfg.visit_pool_idx, meta.pos, false)
                            : kv_mgr->swa_token_ptr(meta.slot, cfg.visit_pool_idx, meta.pos, false);
      uint16_t* v_dst = cfg.is_global
                            ? kv_mgr->global_token_ptr(meta.slot, cfg.visit_pool_idx, meta.pos, true)
                            : kv_mgr->swa_token_ptr(meta.slot, cfg.visit_pool_idx, meta.pos, true);
      if (!k_dst || !v_dst) {
        throw std::runtime_error("qrkv_norm_clip_store_host: unmapped KV page for (slot, pos)");
      }
      for (size_t j = 0; j < kv_stride; ++j) {
        k_dst[j] = quant::f32_to_f16(k_tmp[j]);
        v_dst[j] = quant::f32_to_f16(v_tmp[j]);
      }
    }

    // 4. R heads (d_rel=16): RMSNorm + r_clip_w + L2 clip + optional rel_bias projection
    //    rel_bias_w layout: [rel_extent, d_rel] (GGUF dims=[16, 1024], d_rel contiguous).
    if (r_in && r_out && cfg.d_rel > 0) {
      for (int32_t h = 0; h < cfg.n_q_heads; ++h) {
        const size_t rh_off = static_cast<size_t>(h) * static_cast<size_t>(cfg.d_rel);
        float* r_dst = r_out + idx * r_stride + rh_off;
        head_rmsnorm_l2clip_scale(
            r_in + idx * r_stride + rh_off,
            r_clip_w ? (r_clip_w + rh_off) : nullptr,
            r_dst,
            cfg.d_rel,
            cfg.rms_eps,
            cfg.rel_l2_clip,
            tau);
        if (rel_bias_w && rel_bias_out && cfg.rel_extent > 0) {
          float* b_dst = rel_bias_out + idx * rb_stride +
                         static_cast<size_t>(h) * static_cast<size_t>(cfg.rel_extent);
          for (int32_t d = 0; d < cfg.rel_extent; ++d) {
            const float* wd =
                rel_bias_w + static_cast<size_t>(d) * static_cast<size_t>(cfg.d_rel);
            double acc = 0.0;
            for (int32_t k = 0; k < cfg.d_rel; ++k) {
              acc += static_cast<double>(r_dst[k]) * static_cast<double>(wd[k]);
            }
            b_dst[d] = static_cast<float>(acc);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Final RMSNorm + want_logits-Indexed Unembedding (200058) + Softcap(30)
// ---------------------------------------------------------------------------

[[nodiscard]] inline float apply_logit_softcap(
    float x, float softcap = kInklingFinalSoftcap) noexcept {
  if (softcap <= 0.0f) return x;
  return softcap * std::tanh(x / softcap);
}

// Build exact compact row-index list for rows with want_logits==true from a
// VellumMixedFrame (all decode/verify rows + only the last row of any prefill
// span with emit_last_logit==true).
[[nodiscard]] inline std::vector<int32_t> build_want_logits_indices(
    const VellumMixedFrame& frame) {
  std::vector<int32_t> indices;
  indices.reserve(static_cast<size_t>(std::max(0, frame.total_logit_rows())));
  int32_t row = 0;
  for (int32_t i = 0; i < frame.decode_owners; ++i) {
    const int32_t n = frame.decode[static_cast<size_t>(i)].n_rows;
    for (int32_t r = 0; r < n; ++r) {
      indices.push_back(row++);
    }
  }
  for (int32_t i = 0; i < frame.prefill_owners; ++i) {
    const auto& p = frame.prefill[static_cast<size_t>(i)];
    if (p.emit_last_logit && p.n_rows > 0) {
      indices.push_back(row + p.n_rows - 1);
    }
    row += p.n_rows;
  }
  return indices;
}

// Final RMSNorm + want_logits-indexed unembedding over vocab_unpadded (200058)
// + final_logit_softcapping (30.0 * tanh(x / 30.0)).
// Supports F32, BF16, F16, and Q8_0 (Vellum's output.weight format) weights.
inline void final_norm_unembed_softcap_host(
    const float* hidden_all,           // [total_rows, hidden]
    int32_t total_rows,
    std::span<const int32_t> want_logits_rows,
    const float* output_norm_w,        // [hidden]
    const void* output_weight,         // [vocab_unpadded, hidden] in `weight_fmt`
    VellumQuantFormat weight_fmt,
    int32_t hidden,
    int32_t vocab_unpadded,
    float* logits_out,                 // [want_logits_rows.size(), vocab_unpadded]
    float rms_eps = kInklingRmsEps,
    float softcap = kInklingFinalSoftcap) {
  if (!hidden_all || !output_weight || !logits_out || total_rows <= 0 ||
      hidden <= 0 || vocab_unpadded <= 0) {
    throw std::invalid_argument("final_norm_unembed_softcap_host: invalid arguments");
  }
  if (weight_fmt != VellumQuantFormat::F32 &&
      weight_fmt != VellumQuantFormat::BF16 &&
      weight_fmt != VellumQuantFormat::F16 &&
      weight_fmt != VellumQuantFormat::Q8_0) {
    throw std::invalid_argument("final_norm_unembed_softcap_host: unsupported weight format");
  }
  const size_t row_bytes =
      quant_row_bytes(weight_fmt, static_cast<size_t>(hidden));
  if (row_bytes == 0) {
    throw std::invalid_argument("final_norm_unembed_softcap_host: invalid hidden for weight format");
  }

  std::vector<float> h_norm(static_cast<size_t>(hidden));
  std::vector<float> w_row(static_cast<size_t>(hidden));
  const auto* w_bytes = static_cast<const uint8_t*>(output_weight);

  for (size_t out_i = 0; out_i < want_logits_rows.size(); ++out_i) {
    const int32_t src_row = want_logits_rows[out_i];
    if (src_row < 0 || src_row >= total_rows) {
      throw std::invalid_argument("final_norm_unembed_softcap_host: want_logits row out of range");
    }
    const float* h_src =
        hidden_all + static_cast<size_t>(src_row) * static_cast<size_t>(hidden);
    rmsnorm_host(h_src, output_norm_w, h_norm.data(), 1, hidden, rms_eps);

    float* dst_row =
        logits_out + out_i * static_cast<size_t>(vocab_unpadded);
    for (int32_t v = 0; v < vocab_unpadded; ++v) {
      const uint8_t* wr = w_bytes + static_cast<size_t>(v) * row_bytes;
      double dot = 0.0;
      if (weight_fmt == VellumQuantFormat::F32) {
        const auto* wf = reinterpret_cast<const float*>(wr);
        for (int32_t j = 0; j < hidden; ++j) {
          dot += static_cast<double>(h_norm[static_cast<size_t>(j)]) *
                 static_cast<double>(wf[j]);
        }
      } else if (weight_fmt == VellumQuantFormat::BF16) {
        const auto* wb = reinterpret_cast<const uint16_t*>(wr);
        for (int32_t j = 0; j < hidden; ++j) {
          dot += static_cast<double>(h_norm[static_cast<size_t>(j)]) *
                 static_cast<double>(quant::bf16_to_f32(wb[j]));
        }
      } else if (weight_fmt == VellumQuantFormat::F16) {
        const auto* wh = reinterpret_cast<const uint16_t*>(wr);
        for (int32_t j = 0; j < hidden; ++j) {
          dot += static_cast<double>(h_norm[static_cast<size_t>(j)]) *
                 static_cast<double>(quant::f16_to_f32(wh[j]));
        }
      } else {
        // Q8_0 (32 elements per 34-byte block)
        const int32_t n_blocks = hidden / 32;
        for (int32_t b = 0; b < n_blocks; ++b) {
          quant::dequant_q8_0_block(wr + static_cast<size_t>(b) * quant::kQ8_0BlockBytes,
                                    w_row.data() + static_cast<size_t>(b) * 32u);
        }
        for (int32_t j = 0; j < hidden; ++j) {
          dot += static_cast<double>(h_norm[static_cast<size_t>(j)]) *
                 static_cast<double>(w_row[static_cast<size_t>(j)]);
        }
      }
      dst_row[v] = apply_logit_softcap(static_cast<float>(dot), softcap);
    }
  }
}

// ---------------------------------------------------------------------------
// 6. Clean-Room AMD RDNA3.5 (gfx1151) Wave32 HIP Kernels
// ---------------------------------------------------------------------------

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

__device__ __forceinline__ float dev_bf16_to_f32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ uint16_t dev_f32_to_bf16_rne(float f) {
  const uint32_t bits = __float_as_uint(f);
  if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u) {
    return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
  }
  const uint32_t rounding = 0x7fffu + ((bits >> 16u) & 1u);
  return static_cast<uint16_t>((bits + rounding) >> 16u);
}

__device__ __forceinline__ float dev_warp_sum32(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset, 32);
  }
  return v;
}

__device__ __forceinline__ float dev_block_sum256(float v, float* smem_8) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  v = dev_warp_sum32(v);
  if (lane == 0) smem_8[warp] = v;
  __syncthreads();
  float total = 0.0f;
  if (warp == 0) {
    total = (lane < 8) ? smem_8[lane] : 0.0f;
    total = dev_warp_sum32(total);
    if (lane == 0) smem_8[0] = total;
  }
  __syncthreads();
  return smem_8[0];
}

// Kernel 1a: Weighted or unit RMSNorm (1 block of 256 threads per row).
__device__ __forceinline__ uint16_t ops_f32_to_bf16(float v) noexcept {
  const uint32_t bits = __float_as_uint(v);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
  }
  const uint32_t lsb = (bits >> 16u) & 1u;
  return static_cast<uint16_t>((bits + 0x7fffu + lsb) >> 16u);
}

__global__ void __launch_bounds__(256) k_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int32_t n_rows,
    int32_t dim,
    float eps,
    uint16_t* __restrict__ out_bf16 = nullptr) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= n_rows) return;
  __shared__ float smem[8];
  const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(dim);
  const float* xr = x + row_off;
  float* yr = out ? (out + row_off) : nullptr;
  uint16_t* ybf = out_bf16 ? (out_bf16 + row_off) : nullptr;
  const bool vec4 = ((dim & 3) == 0);

  float local_sq = 0.0f;
  if (vec4 && dim <= 5120) {
    // Single-pass register-cached path (<= 5 float4/thread -> covers D<=5120 incl. 4608!).
    const int32_t d4 = dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    float4 cv[5];
#pragma unroll
    for (int32_t k = 0; k < 5; ++k) {
      const int32_t j = tid + k * 256;
      if (j < d4) {
        const float4 v = x4[j];
        cv[k] = v;
        local_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, local_sq))));
      }
    }
    const float total_sq = dev_block_sum256(local_sq, smem);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(dim) + eps);
    const float4* w4 = weight ? reinterpret_cast<const float4*>(weight) : nullptr;
    float4* y4 = reinterpret_cast<float4*>(yr);
    uint2* ybf2 = ybf ? reinterpret_cast<uint2*>(ybf) : nullptr;
#pragma unroll
    for (int32_t k = 0; k < 5; ++k) {
      const int32_t j = tid + k * 256;
      if (j < d4) {
        const float4 v = cv[k];
        const float4 w = w4 ? w4[j] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float4 res = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                                       v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        if (ybf2) {
          ybf2[j] = make_uint2(
              static_cast<uint32_t>(ops_f32_to_bf16(res.x)) |
                  (static_cast<uint32_t>(ops_f32_to_bf16(res.y)) << 16u),
              static_cast<uint32_t>(ops_f32_to_bf16(res.z)) |
                  (static_cast<uint32_t>(ops_f32_to_bf16(res.w)) << 16u));
        }
        if (y4) {
          y4[j] = res;
        }
      }
    }
    return;
  }
  if (vec4) {
    const int32_t d4 = dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d4; j += 256) {
      const float4 v = x4[j];
      local_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, local_sq))));
    }
  } else {
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < dim;
         j += static_cast<int32_t>(blockDim.x)) {
      const float v = xr[j];
      local_sq += v * v;
    }
  }
  const float total_sq = dev_block_sum256(local_sq, smem);
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(dim) + eps);

  if (vec4) {
    const int32_t d4 = dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const float4* w4 = weight ? reinterpret_cast<const float4*>(weight) : nullptr;
    float4* y4 = reinterpret_cast<float4*>(yr);
    uint2* ybf2 = ybf ? reinterpret_cast<uint2*>(ybf) : nullptr;
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d4; j += 256) {
      const float4 v = x4[j];
      const float4 w = w4 ? w4[j] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
      const float4 res = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                                     v.z * inv_rms * w.z, v.w * inv_rms * w.w);
      if (ybf2) {
        ybf2[j] = make_uint2(
            static_cast<uint32_t>(ops_f32_to_bf16(res.x)) |
                (static_cast<uint32_t>(ops_f32_to_bf16(res.y)) << 16u),
            static_cast<uint32_t>(ops_f32_to_bf16(res.z)) |
                (static_cast<uint32_t>(ops_f32_to_bf16(res.w)) << 16u));
      }
      if (y4) {
        y4[j] = res;
      }
    }
  } else {
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < dim;
         j += static_cast<int32_t>(blockDim.x)) {
      const float w = weight ? weight[j] : 1.0f;
      const float res = xr[j] * inv_rms * w;
      if (ybf) {
        ybf[j] = ops_f32_to_bf16(res);
      }
      if (yr) {
        yr[j] = res;
      }
    }
  }
}

// Kernel 1b: Fused Block-AttnRes depth mix (up to 16 depth sources per block).
__global__ void k_attnres_depth_mix_f32(
    const float* const* __restrict__ sources,
    int32_t n_sources,
    const float* __restrict__ query,
    float* __restrict__ out,
    int32_t n_rows,
    int32_t dim,
    float eps) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= n_rows || n_sources <= 0 || n_sources > 16) return;
  __shared__ float smem[8];
  __shared__ float s_logits[16];
  __shared__ float s_probs[16];

  const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(dim);
  for (int32_t s = 0; s < n_sources; ++s) {
    const float* vs = sources[s] + row_off;
    float local_sq = 0.0f;
    float local_dot = 0.0f;
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < dim;
         j += static_cast<int32_t>(blockDim.x)) {
      const float v = vs[j];
      local_sq += v * v;
      local_dot += query[j] * v;
    }
    const float sum_sq = dev_block_sum256(local_sq, smem);
    const float sum_dot = dev_block_sum256(local_dot, smem);
    if (threadIdx.x == 0) {
      s_logits[s] = sum_dot * rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    float max_l = s_logits[0];
    for (int32_t s = 1; s < n_sources; ++s) {
      if (s_logits[s] > max_l) max_l = s_logits[s];
    }
    float sum_e = 0.0f;
    for (int32_t s = 0; s < n_sources; ++s) {
      const float e = expf(s_logits[s] - max_l);
      s_probs[s] = e;
      sum_e += e;
    }
    const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    for (int32_t s = 0; s < n_sources; ++s) s_probs[s] *= inv;
  }
  __syncthreads();

  float* yr = out + row_off;
  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < dim;
       j += static_cast<int32_t>(blockDim.x)) {
    float acc = 0.0f;
    for (int32_t s = 0; s < n_sources; ++s) {
      acc += s_probs[s] * sources[s][row_off + static_cast<size_t>(j)];
    }
    yr[j] = acc;
  }
}

// Kernel 1c: Fused rank-64 tanh loop controller (1 block of 256 threads per row).
__global__ void k_loop_ctrl_rank64_f32(
    const float* __restrict__ h_cur,
    const float* __restrict__ h_msg,
    const float* __restrict__ w_down,    // [rank, 2*dim]
    const float* __restrict__ w_forget,  // [dim, rank]
    const float* __restrict__ w_gain,    // [dim, rank]
    float* __restrict__ out,
    int32_t n_rows,
    int32_t dim,
    int32_t rank) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= n_rows || rank <= 0 || rank > kInklingLoopGateRank) return;
  __shared__ float smem[8];
  __shared__ float s_z[kInklingLoopGateRank];

  const size_t d = static_cast<size_t>(dim);
  const float* hc = h_cur + static_cast<size_t>(row) * d;
  const float* hm = h_msg + static_cast<size_t>(row) * d;
  float* y = out + static_cast<size_t>(row) * d;

  for (int32_t k = 0; k < rank; ++k) {
    const float* wd = w_down + static_cast<size_t>(k) * (2u * d);
    float local = 0.0f;
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < dim;
         j += static_cast<int32_t>(blockDim.x)) {
      local += wd[j] * hc[j] + wd[d + static_cast<size_t>(j)] * hm[j];
    }
    const float dot = dev_block_sum256(local, smem);
    if (threadIdx.x == 0) s_z[k] = tanhf(dot);
    __syncthreads();
  }

  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < dim;
       j += static_cast<int32_t>(blockDim.x)) {
    const float* wf = w_forget + static_cast<size_t>(j) * static_cast<size_t>(rank);
    const float* wg = w_gain + static_cast<size_t>(j) * static_cast<size_t>(rank);
    float af = 0.0f;
    float ag = 0.0f;
    for (int32_t k = 0; k < rank; ++k) {
      const float zk = s_z[k];
      af += wf[k] * zk;
      ag += wg[k] * zk;
    }
    const float f = 1.0f / (1.0f + expf(-af));
    const float g = tanhf(ag);
    y[j] = f * hc[j] + g * hm[j];
  }
}

// Kernel 2a: Owner-local parallel ShortConv4 prefill (grid.x = channels/256,
// grid.y = max_span_rows, grid.z = K_p). Uses exact BF16 history rounding and
// non-contracted arithmetic for 0-ULP parity with batched decode.
__global__ void k_shortconv4_prefill_multi_f32(
    const float* __restrict__ x_in,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const float* __restrict__ bias,
    const ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const uint16_t* __restrict__ hist_in,   // [max_slots, n_visits, 3, channels]
    uint16_t* __restrict__ hist_out,        // [max_slots, n_visits, 3, channels]
    int32_t n_visits,
    int32_t visit,
    int32_t channels) {
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.z);
  if (sp_idx >= n_spans) return;
  const ShortConvSpanDesc sp = spans[sp_idx];
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (r >= sp.n_rows || c >= channels) return;

  const size_t ch = static_cast<size_t>(channels);
  const size_t h_base =
      (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
       static_cast<size_t>(visit)) * 3u * ch;

  auto tap = [&](int32_t rel) -> float {
    if (rel < 0) {
      return dev_bf16_to_f32(hist_in[h_base + static_cast<size_t>(3 + rel) * ch + static_cast<size_t>(c)]);
    }
    const float xv = x_in[static_cast<size_t>(sp.row_offset + rel) * ch + static_cast<size_t>(c)];
    return dev_bf16_to_f32(dev_f32_to_bf16_rne(xv));
  };

  const float h0 = tap(r - 3);
  const float h1 = tap(r - 2);
  const float h2 = tap(r - 1);
  const size_t row_off = static_cast<size_t>(sp.row_offset + r) * ch + static_cast<size_t>(c);
  const float xc = x_in[row_off];
  const float* wc = weight_c4 + static_cast<size_t>(c) * 4u;
  const float b = bias ? bias[c] : 0.0f;

  const float p0 = __fmul_rn(wc[0], h0);
  const float p1 = __fmul_rn(wc[1], h1);
  const float p2 = __fmul_rn(wc[2], h2);
  const float p3 = __fmul_rn(wc[3], xc);
  y_out[row_off] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(p0, p1), p2), p3), b);

  // Final row writes updated 3-tap BF16 ring to hist_out.
  if (r == sp.n_rows - 1 && hist_out) {
    auto out_tap = [&](int32_t rel) -> uint16_t {
      if (rel < 0) {
        return hist_in[h_base + static_cast<size_t>(3 + rel) * ch + static_cast<size_t>(c)];
      }
      return dev_f32_to_bf16_rne(
          x_in[static_cast<size_t>(sp.row_offset + rel) * ch + static_cast<size_t>(c)]);
    };
    hist_out[h_base + 0u * ch + static_cast<size_t>(c)] = out_tap(sp.n_rows - 3);
    hist_out[h_base + 1u * ch + static_cast<size_t>(c)] = out_tap(sp.n_rows - 2);
    hist_out[h_base + 2u * ch + static_cast<size_t>(c)] = out_tap(sp.n_rows - 1);
  }
}

// Kernel 2b: Batched decode/verify ShortConv4 (K_d=1..8 x L=1..4) with per-step
// BF16 ring trace writeout for O(1) speculative rollback.
__global__ void k_shortconv4_decode_verify_f32(
    const float* __restrict__ x_in,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const float* __restrict__ bias,
    const ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    uint16_t* __restrict__ hist_live,   // [max_slots, n_visits, 3, channels]
    uint16_t* __restrict__ hist_trace,  // [max_slots, n_visits, 4, 3, channels]
    int32_t n_visits,
    int32_t visit,
    int32_t channels) {
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (sp_idx >= n_spans || c >= channels) return;

  const ShortConvSpanDesc sp = spans[sp_idx];
  const size_t ch = static_cast<size_t>(channels);
  const size_t h_base =
      (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
       static_cast<size_t>(visit)) * 3u * ch;

  uint16_t t0 = hist_live[h_base + 0u * ch + static_cast<size_t>(c)];
  uint16_t t1 = hist_live[h_base + 1u * ch + static_cast<size_t>(c)];
  uint16_t t2 = hist_live[h_base + 2u * ch + static_cast<size_t>(c)];
  const float* wc = weight_c4 + static_cast<size_t>(c) * 4u;
  const float b = bias ? bias[c] : 0.0f;

  for (int32_t r = 0; r < sp.n_rows; ++r) {
    const size_t row_off = static_cast<size_t>(sp.row_offset + r) * ch + static_cast<size_t>(c);
    const float xc = x_in[row_off];
    const float p0 = __fmul_rn(wc[0], dev_bf16_to_f32(t0));
    const float p1 = __fmul_rn(wc[1], dev_bf16_to_f32(t1));
    const float p2 = __fmul_rn(wc[2], dev_bf16_to_f32(t2));
    const float p3 = __fmul_rn(wc[3], xc);
    y_out[row_off] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(p0, p1), p2), p3), b);

    t0 = t1;
    t1 = t2;
    t2 = dev_f32_to_bf16_rne(xc);

    if (hist_trace) {
      const size_t tr_base =
          ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
            static_cast<size_t>(visit)) * 4u +
           static_cast<size_t>(r)) * 3u * ch;
      hist_trace[tr_base + 0u * ch + static_cast<size_t>(c)] = t0;
      hist_trace[tr_base + 1u * ch + static_cast<size_t>(c)] = t1;
      hist_trace[tr_base + 2u * ch + static_cast<size_t>(c)] = t2;
    }
  }

  hist_live[h_base + 0u * ch + static_cast<size_t>(c)] = t0;
  hist_live[h_base + 1u * ch + static_cast<size_t>(c)] = t1;
  hist_live[h_base + 2u * ch + static_cast<size_t>(c)] = t2;
}

// Kernel 3: Fused QRKV norm + L2 clip + V-norm + tau + FP16 paged KV store.
// One Wave32 (32 threads) per (row, head) across Q/K/V/R streams.
__global__ void k_qrkv_norm_clip_store_paged_f32(
    const QrkvRowMeta* __restrict__ rows,
    int32_t n_rows,
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ r_in,
    const float* __restrict__ q_clip_w,
    const float* __restrict__ r_clip_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ v_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    const int32_t* __restrict__ page_table,  // [max_slots, max_pages_per_slot]
    int32_t max_pages_per_slot,
    uint16_t* __restrict__ kv_pool_k,
    uint16_t* __restrict__ kv_pool_v,
    int32_t page_tokens,
    int32_t swa_ring_tokens,                 // >0 for SWA ring modulo, 0 for Global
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

  const QrkvRowMeta meta = rows[row];
  const bool is_global = (swa_ring_tokens <= 0);

  // Q + R heads: h in [0, n_q_heads)
  if (h < n_q_heads) {
    float tau = 1.0f;
    if (is_global && log_scale_floor > 0 && meta.pos >= log_scale_floor) {
      tau = 1.0f + log_scale_alpha *
                       logf(static_cast<float>(meta.pos + 1) /
                            static_cast<float>(log_scale_floor));
    }
    const size_t q_off =
        (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
         static_cast<size_t>(h)) * static_cast<size_t>(head_dim);
    const size_t qw_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim);
    float sq = 0.0f;
    for (int32_t j = lane; j < head_dim; j += 32) {
      const float x = q_in[q_off + static_cast<size_t>(j)];
      sq += x * x;
    }
    const float inv_rms = rsqrtf(dev_warp_sum32(sq) / static_cast<float>(head_dim) + rms_eps);
    float l2_sq = 0.0f;
    for (int32_t j = lane; j < head_dim; j += 32) {
      const float w = q_clip_w ? q_clip_w[qw_off + static_cast<size_t>(j)] : 1.0f;
      const float v = q_in[q_off + static_cast<size_t>(j)] * inv_rms * w;
      q_out[q_off + static_cast<size_t>(j)] = v;
      l2_sq += v * v;
    }
    const float l2 = sqrtf(dev_warp_sum32(l2_sq));
    float sc = tau;
    if (qk_l2_clip > 0.0f && l2 > qk_l2_clip) sc *= (qk_l2_clip / l2);
    for (int32_t j = lane; j < head_dim; j += 32) {
      q_out[q_off + static_cast<size_t>(j)] *= sc;
    }

    if (r_in && r_out && d_rel > 0) {
      const size_t r_off =
          (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
           static_cast<size_t>(h)) * static_cast<size_t>(d_rel);
      const size_t rw_off = static_cast<size_t>(h) * static_cast<size_t>(d_rel);
      float rsq = 0.0f;
      if (lane < d_rel) {
        const float x = r_in[r_off + static_cast<size_t>(lane)];
        rsq = x * x;
      }
      const float r_inv = rsqrtf(dev_warp_sum32(rsq) / static_cast<float>(d_rel) + rms_eps);
      float rl2_sq = 0.0f;
      float rv = 0.0f;
      if (lane < d_rel) {
        const float w = r_clip_w ? r_clip_w[rw_off + static_cast<size_t>(lane)] : 1.0f;
        rv = r_in[r_off + static_cast<size_t>(lane)] * r_inv * w;
        rl2_sq = rv * rv;
      }
      const float rl2 = sqrtf(dev_warp_sum32(rl2_sq));
      const float rsc = (rel_l2_clip > 0.0f && rl2 > rel_l2_clip) ? (rel_l2_clip / rl2) : 1.0f;
      if (lane < d_rel) r_out[r_off + static_cast<size_t>(lane)] = rv * rsc;
    }
  }

  // K + V heads + FP16 paged store: h in [0, n_kv_heads)
  if (h < n_kv_heads && page_table && kv_pool_k && kv_pool_v) {
    const int32_t eff_pos = is_global ? meta.pos : (meta.pos % swa_ring_tokens);
    const int32_t page_idx = eff_pos / page_tokens;
    const int32_t within = eff_pos % page_tokens;
    const int32_t phys =
        page_table[static_cast<size_t>(meta.slot) * static_cast<size_t>(max_pages_per_slot) +
                   static_cast<size_t>(page_idx)];
    if (phys < 0) return;

    const size_t kv_src_off =
        (static_cast<size_t>(row) * static_cast<size_t>(n_kv_heads) +
         static_cast<size_t>(h)) * static_cast<size_t>(head_dim);
    const size_t kw_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim);
    const size_t kv_dst_off =
        ((static_cast<size_t>(phys) * static_cast<size_t>(page_tokens) +
          static_cast<size_t>(within)) * static_cast<size_t>(n_kv_heads) +
         static_cast<size_t>(h)) * static_cast<size_t>(head_dim);

    // K norm + clip -> FP16 store
    float ksq = 0.0f;
    float vsq = 0.0f;
    for (int32_t j = lane; j < head_dim; j += 32) {
      const float kx = k_in[kv_src_off + static_cast<size_t>(j)];
      const float vx = v_in[kv_src_off + static_cast<size_t>(j)];
      ksq += kx * kx;
      vsq += vx * vx;
    }
    const float k_inv = rsqrtf(dev_warp_sum32(ksq) / static_cast<float>(head_dim) + rms_eps);
    const float v_inv = rsqrtf(dev_warp_sum32(vsq) / static_cast<float>(head_dim) + rms_eps);

    float kl2_sq = 0.0f;
    for (int32_t j = lane; j < head_dim; j += 32) {
      const float kw = k_norm_w ? k_norm_w[kw_off + static_cast<size_t>(j)] : 1.0f;
      const float kv = k_in[kv_src_off + static_cast<size_t>(j)] * k_inv * kw;
      kl2_sq += kv * kv;
    }
    const float kl2 = sqrtf(dev_warp_sum32(kl2_sq));
    const float ksc = (qk_l2_clip > 0.0f && kl2 > qk_l2_clip) ? (qk_l2_clip / kl2) : 1.0f;

    for (int32_t j = lane; j < head_dim; j += 32) {
      const float kw = k_norm_w ? k_norm_w[kw_off + static_cast<size_t>(j)] : 1.0f;
      const float vw = v_norm_w ? v_norm_w[kw_off + static_cast<size_t>(j)] : 1.0f;
      const float kf = k_in[kv_src_off + static_cast<size_t>(j)] * k_inv * kw * ksc;
      const float vf = v_in[kv_src_off + static_cast<size_t>(j)] * v_inv * vw;
      const __half kh = __float2half_rn(kf);
      const __half vh = __float2half_rn(vf);
      kv_pool_k[kv_dst_off + static_cast<size_t>(j)] = *reinterpret_cast<const uint16_t*>(&kh);
      kv_pool_v[kv_dst_off + static_cast<size_t>(j)] = *reinterpret_cast<const uint16_t*>(&vh);
    }
  }
}

// Kernel 3b: Relative position bias projection (d_rel=16 -> rel_extent=1024).
__global__ void k_relpos_bias_proj_f32(
    const float* __restrict__ r_clipped,   // [n_rows, n_q_heads, d_rel]
    const float* __restrict__ rel_bias_w,  // [rel_extent, d_rel]
    float* __restrict__ rel_bias_out,      // [n_rows, n_q_heads, rel_extent]
    int32_t n_rows,
    int32_t n_q_heads,
    int32_t d_rel,
    int32_t rel_extent) {
  const int32_t row = static_cast<int32_t>(blockIdx.z);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= n_rows || h >= n_q_heads || d >= rel_extent) return;

  const float* rv = r_clipped + (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                                 static_cast<size_t>(h)) * static_cast<size_t>(d_rel);
  const float* wd = rel_bias_w + static_cast<size_t>(d) * static_cast<size_t>(d_rel);
  float acc = 0.0f;
  for (int32_t k = 0; k < d_rel; ++k) acc += rv[k] * wd[k];
  rel_bias_out[(static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                static_cast<size_t>(h)) * static_cast<size_t>(rel_extent) +
               static_cast<size_t>(d)] = acc;
}

// Kernel 3b-fast: Tiled Relative Position Bias Projection for d_rel == 16.
// Loads rel_bias_w[d, 0..15] ONCE per 32 (row, head) pairs (32x less global weight traffic!).
// Grid: (ceil(rel_extent / 64), ceil(n_rows * n_q_heads / 32), 1), Block: 256.
__global__ void __launch_bounds__(256) k_relpos_bias_proj_tiled16_f32(
    const float* __restrict__ r_clipped,   // [n_rows * n_q_heads, 16]
    const float* __restrict__ rel_bias_w,  // [rel_extent, 16]
    float* __restrict__ rel_bias_out,      // [n_rows * n_q_heads, rel_extent]
    int32_t total_rh,
    int32_t rel_extent) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t rh0 = static_cast<int32_t>(blockIdx.y) * 32;
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 64 + (tid & 63);
  const int32_t rg = tid >> 6;  // 0..3 -> 8 rows per thread

  __shared__ alignas(16) float sR[32][16];
  if (tid < 128) {
    const int32_t lr = tid >> 2;         // 0..31
    const int32_t lc = (tid & 3) << 2;   // 0, 4, 8, 12
    const int32_t gr = rh0 + lr;
    if (gr < total_rh) {
      *reinterpret_cast<float4*>(&sR[lr][lc]) =
          *reinterpret_cast<const float4*>(r_clipped + static_cast<size_t>(gr) * 16u + lc);
    } else {
      *reinterpret_cast<float4*>(&sR[lr][lc]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }
  __syncthreads();

  if (d >= rel_extent) return;
  const float* wd = rel_bias_w + static_cast<size_t>(d) * 16u;
  const float4 w0 = *reinterpret_cast<const float4*>(wd + 0);
  const float4 w1 = *reinterpret_cast<const float4*>(wd + 4);
  const float4 w2 = *reinterpret_cast<const float4*>(wd + 8);
  const float4 w3 = *reinterpret_cast<const float4*>(wd + 12);

#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t lr = rg * 8 + i;
    const int32_t gr = rh0 + lr;
    if (gr < total_rh) {
      const float4 r0 = *reinterpret_cast<const float4*>(&sR[lr][0]);
      const float4 r1 = *reinterpret_cast<const float4*>(&sR[lr][4]);
      const float4 r2 = *reinterpret_cast<const float4*>(&sR[lr][8]);
      const float4 r3 = *reinterpret_cast<const float4*>(&sR[lr][12]);
      float acc = fmaf(r0.x, w0.x, fmaf(r0.y, w0.y, fmaf(r0.z, w0.z, r0.w * w0.w)));
      acc = fmaf(r1.x, w1.x, fmaf(r1.y, w1.y, fmaf(r1.z, w1.z, fmaf(r1.w, w1.w, acc))));
      acc = fmaf(r2.x, w2.x, fmaf(r2.y, w2.y, fmaf(r2.z, w2.z, fmaf(r2.w, w2.w, acc))));
      acc = fmaf(r3.x, w3.x, fmaf(r3.y, w3.y, fmaf(r3.z, w3.z, fmaf(r3.w, w3.w, acc))));
      rel_bias_out[static_cast<size_t>(gr) * static_cast<size_t>(rel_extent) + d] = acc;
    }
  }
}

// Kernel 4a: Final RMSNorm gathered ONLY on want_logits rows.
__global__ void k_final_rmsnorm_gather_f32(
    const float* __restrict__ hidden_all,
    const int32_t* __restrict__ want_logits_rows,
    const float* __restrict__ output_norm_w,
    float* __restrict__ norm_out,
    int32_t n_logit_rows,
    int32_t hidden,
    float eps) {
  const int32_t out_i = static_cast<int32_t>(blockIdx.x);
  if (out_i >= n_logit_rows) return;
  __shared__ float smem[8];
  const int32_t src_row = want_logits_rows[out_i];
  const float* hr = hidden_all + static_cast<size_t>(src_row) * static_cast<size_t>(hidden);
  float* yr = norm_out + static_cast<size_t>(out_i) * static_cast<size_t>(hidden);

  float sq = 0.0f;
  if ((hidden & 3) == 0 && hidden <= 5120) {
    const int32_t h4 = hidden >> 2;
    const float4* h4p = reinterpret_cast<const float4*>(hr);
    const float4* w4p = output_norm_w ? reinterpret_cast<const float4*>(output_norm_w) : nullptr;
    float4* y4p = reinterpret_cast<float4*>(yr);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    float4 cv[5];
#pragma unroll
    for (int32_t k = 0; k < 5; ++k) {
      const int32_t j = tid + k * 256;
      if (j < h4) {
        const float4 v = h4p[j];
        cv[k] = v;
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
      }
    }
    const float inv = rsqrtf(dev_block_sum256(sq, smem) / static_cast<float>(hidden) + eps);
#pragma unroll
    for (int32_t k = 0; k < 5; ++k) {
      const int32_t j = tid + k * 256;
      if (j < h4) {
        const float4 v = cv[k];
        const float4 w = w4p ? w4p[j] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        y4p[j] = make_float4(v.x * inv * w.x, v.y * inv * w.y,
                             v.z * inv * w.z, v.w * inv * w.w);
      }
    }
    return;
  }
  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < hidden;
       j += static_cast<int32_t>(blockDim.x)) {
    const float v = hr[j];
    sq += v * v;
  }
  const float inv = rsqrtf(dev_block_sum256(sq, smem) / static_cast<float>(hidden) + eps);
  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < hidden;
       j += static_cast<int32_t>(blockDim.x)) {
    const float w = output_norm_w ? output_norm_w[j] : 1.0f;
    yr[j] = hr[j] * inv * w;
  }
}

// Kernel 4b: Unembedding over vocab_unpadded (200058) + softcap(30.0) for F32 weights.
// One Wave32 computes one vocab logit per (logit_row, v).
__global__ void k_unembed_softcap_f32(
    const float* __restrict__ h_norm,      // [n_logit_rows, hidden]
    const float* __restrict__ w_out,       // [vocab_unpadded, hidden]
    float* __restrict__ logits_out,        // [n_logit_rows, vocab_unpadded]
    int32_t n_logit_rows,
    int32_t hidden,
    int32_t vocab_unpadded,
    float softcap) {
  const int32_t out_i = static_cast<int32_t>(blockIdx.y);
  const int32_t v = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (out_i >= n_logit_rows || v >= vocab_unpadded || lane >= 32) return;

  const float* hr = h_norm + static_cast<size_t>(out_i) * static_cast<size_t>(hidden);
  const float* wr = w_out + static_cast<size_t>(v) * static_cast<size_t>(hidden);
  float dot = 0.0f;
  for (int32_t j = lane; j < hidden; j += 32) {
    dot += hr[j] * wr[j];
  }
  dot = dev_warp_sum32(dot);
  if (lane == 0) {
    logits_out[static_cast<size_t>(out_i) * static_cast<size_t>(vocab_unpadded) +
               static_cast<size_t>(v)] =
        (softcap > 0.0f) ? (softcap * tanhf(dot / softcap)) : dot;
  }
}

// Kernel 4c: Unembedding over vocab_unpadded (200058) + softcap(30.0) for Q8_0
// weights (34 bytes per 32-element block: FP16 scale + 32 int8 quants).
__global__ void k_unembed_softcap_q8_0(
    const float* __restrict__ h_norm,       // [n_logit_rows, hidden]
    const uint8_t* __restrict__ w_out_q8,   // [vocab_unpadded, (hidden/32)*34]
    float* __restrict__ logits_out,         // [n_logit_rows, vocab_unpadded]
    int32_t n_logit_rows,
    int32_t hidden,
    int32_t vocab_unpadded,
    float softcap) {
  const int32_t out_i = static_cast<int32_t>(blockIdx.y);
  const int32_t v = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (out_i >= n_logit_rows || v >= vocab_unpadded || lane >= 32) return;

  const int32_t n_blocks = hidden / 32;
  const size_t row_bytes = static_cast<size_t>(n_blocks) * quant::kQ8_0BlockBytes;
  const float* hr = h_norm + static_cast<size_t>(out_i) * static_cast<size_t>(hidden);
  const uint8_t* wr = w_out_q8 + static_cast<size_t>(v) * row_bytes;

  float dot = 0.0f;
  for (int32_t b = 0; b < n_blocks; ++b) {
    const uint8_t* blk = wr + static_cast<size_t>(b) * quant::kQ8_0BlockBytes;
    const uint16_t d_bits = static_cast<uint16_t>(blk[0]) |
                            (static_cast<uint16_t>(blk[1]) << 8u);
    const float scale = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    const int8_t q = static_cast<int8_t>(blk[2 + lane]);
    dot += hr[static_cast<size_t>(b) * 32u + static_cast<size_t>(lane)] *
           (scale * static_cast<float>(q));
  }
  dot = dev_warp_sum32(dot);
  if (lane == 0) {
    logits_out[static_cast<size_t>(out_i) * static_cast<size_t>(vocab_unpadded) +
               static_cast<size_t>(v)] =
        (softcap > 0.0f) ? (softcap * tanhf(dot / softcap)) : dot;
  }
}

// Kernel 4c-fast: 4-Wave Multi-Row Q8_0 Unembedding + softcap(30.0).
// Reads each Q8_0 weight row ONCE and dots across all n_logit_rows (1..kMaxRows) simultaneously!
// Grid: (ceil(vocab_unpadded / 4), 1, 1), Block: 128 (4 Wave32 warps).
template <int32_t kMaxRows>
__global__ void __launch_bounds__(128) k_unembed_softcap_q8_0_multirow(
    const float* __restrict__ h_norm,       // [n_logit_rows, hidden]
    const uint8_t* __restrict__ w_out_q8,   // [vocab_unpadded, (hidden/32)*34]
    float* __restrict__ logits_out,         // [n_logit_rows, vocab_unpadded]
    int32_t n_logit_rows,
    int32_t hidden,
    int32_t vocab_unpadded,
    float softcap) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t v = static_cast<int32_t>(blockIdx.x) * 4 + wave;

  const int32_t n_blocks = hidden >> 5;
  const size_t row_bytes = static_cast<size_t>(n_blocks) * quant::kQ8_0BlockBytes;
  const uint8_t* wr = (v < vocab_unpadded) ? (w_out_q8 + static_cast<size_t>(v) * row_bytes) : nullptr;

  // 4 sub-groups of 8 lanes per wave process 4 Q8_0 blocks (128 elements) in parallel per iteration!
  // Each lane loads 4 int8 quants (2x aligned uint16_t) + 1 float4 of h_norm -> 4x fewer iterations!
  const int32_t b_sub = lane >> 3;        // 0..3
  const int32_t q4 = (lane & 7) << 2;     // 0, 4, 8, ..., 28

  __shared__ alignas(16) float sH[kMaxRows > 1 ? kMaxRows : 1][kMaxRows > 1 ? 128 : 1];
  float dot[kMaxRows];
#pragma unroll
  for (int32_t r = 0; r < kMaxRows; ++r) dot[r] = 0.0f;

  for (int32_t b0 = 0; b0 < n_blocks; b0 += 4) {
    if constexpr (kMaxRows > 1) {
      const int32_t tid = static_cast<int32_t>(threadIdx.x);
      const int32_t col_in_128 = (tid & 31) << 2;  // 0, 4, ..., 124 (128 floats = 32 float4)
      const size_t g_col = static_cast<size_t>(b0) * 32u + static_cast<size_t>(col_in_128);
      for (int32_t r = wave; r < n_logit_rows && r < kMaxRows; r += 4) {
        if (g_col + 4u <= static_cast<size_t>(hidden)) {
          *reinterpret_cast<float4*>(&sH[r][col_in_128]) = *reinterpret_cast<const float4*>(
              h_norm + static_cast<size_t>(r) * static_cast<size_t>(hidden) + g_col);
        }
      }
      __syncthreads();
    }
    const int32_t b = b0 + b_sub;
    if (wr && b < n_blocks) {
      const uint8_t* blk = wr + static_cast<size_t>(b) * quant::kQ8_0BlockBytes;
      const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(blk);
      const float scale = __half2float(*reinterpret_cast<const __half*>(&d_bits));
      const uint16_t p0 = *reinterpret_cast<const uint16_t*>(blk + 2 + q4);
      const uint16_t p1 = *reinterpret_cast<const uint16_t*>(blk + 4 + q4);
      const float q0 = static_cast<float>(static_cast<int8_t>(p0 & 0xffu));
      const float q1 = static_cast<float>(static_cast<int8_t>(p0 >> 8u));
      const float q2 = static_cast<float>(static_cast<int8_t>(p1 & 0xffu));
      const float q3 = static_cast<float>(static_cast<int8_t>(p1 >> 8u));
      if constexpr (kMaxRows == 1) {
        const size_t col = static_cast<size_t>(b) * 32u + static_cast<size_t>(q4);
        const float4 hv = *reinterpret_cast<const float4*>(h_norm + col);
        const float idot = fmaf(hv.x, q0, fmaf(hv.y, q1, fmaf(hv.z, q2, hv.w * q3)));
        dot[0] = fmaf(scale, idot, dot[0]);
      } else {
        const float w0 = scale * q0;
        const float w1 = scale * q1;
        const float w2 = scale * q2;
        const float w3 = scale * q3;
        const int32_t loc = b_sub * 32 + q4;
#pragma unroll
        for (int32_t r = 0; r < kMaxRows; ++r) {
          if (r < n_logit_rows) {
            const float4 hv = *reinterpret_cast<const float4*>(&sH[r][loc]);
            dot[r] = fmaf(hv.x, w0, fmaf(hv.y, w1, fmaf(hv.z, w2, fmaf(hv.w, w3, dot[r]))));
          }
        }
      }
    }
    if constexpr (kMaxRows > 1) {
      __syncthreads();
    }
  }
  if (!wr) return;

#pragma unroll
  for (int32_t r = 0; r < kMaxRows; ++r) {
    if (r < n_logit_rows) {
      const float s = dev_warp_sum32(dot[r]);
      if (lane == 0) {
        logits_out[static_cast<size_t>(r) * static_cast<size_t>(vocab_unpadded) +
                   static_cast<size_t>(v)] =
            (softcap > 0.0f) ? (softcap * tanhf(s / softcap)) : s;
      }
    }
  }
}

__device__ __forceinline__ uint32_t dev_pack_f16_pair_u32(float a, float b) noexcept {
#if defined(__CUDACC__)
  const __half2 h2 = __halves2half2(__float2half(a), __float2half(b));
  uint32_t u = 0u;
  __builtin_memcpy(&u, &h2, 4);
  return u;
#else
  const kps::keel::gpu_compat::fp16_vec2_t h2 = {
      static_cast<kps::keel::gpu_compat::fp16_t>(a),
      static_cast<kps::keel::gpu_compat::fp16_t>(b)};
  uint32_t u = 0u;
  __builtin_memcpy(&u, &h2, 4);
  return u;
#endif
}

// Fast RDNA3.5/Ampere FP16-WMMA Q8_0 Softcap Unembed (kBm = 16 or 32, kBn = 32, kBk = 64).
// Uses wave-coalesced 17-uint32 Q8_0 loads (16 lanes load 68B/row, 2 rows/Wave32, 0 scatter!)
// streamed 2 row-pairs at a time via scalar registers (9 KB LDS, zero local arrays -> 0 B spill!).
// Grid: (ceil(vocab_unpadded / 32), 1, 1), Block: 128. Requires (hidden & 63) == 0.
template <int32_t kBm>
__global__ void __launch_bounds__(128) k_unembed_softcap_q8_0_wmma(
    const float* __restrict__ h_norm,       // [n_logit_rows, hidden]
    const uint8_t* __restrict__ w_out_q8,   // [vocab_unpadded, (hidden/32)*34]
    float* __restrict__ logits_out,         // [n_logit_rows, vocab_unpadded]
    int32_t n_logit_rows,
    int32_t hidden,
    int32_t vocab_unpadded,
    float softcap) {
  static_assert(kBm == 16 || kBm == 32 || kBm == 64 || kBm == 128,
                "kBm must be 16, 32, 64, or 128");
  constexpr int32_t kMSub = (kBm >= 32) ? (kBm / 32) : 1;
  using half16 = kps::keel::gpu_compat::fp16_vec16_t;
  using float8 = kps::keel::gpu_compat::f32_vec8_t;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t col = lane & 15;
  const int32_t half_wave = lane >> 4;
  const int32_t v0 = static_cast<int32_t>(blockIdx.x) * 32;
  const int32_t n_blocks = hidden >> 5;
  const size_t row_bytes = static_cast<size_t>(n_blocks) * quant::kQ8_0BlockBytes;
  const bool aligned_68 =
      (((n_blocks & 1) == 0) && ((reinterpret_cast<uintptr_t>(w_out_q8) & 3u) == 0u));

  __shared__ alignas(16) kps::keel::gpu_compat::fp16_t sH[kBm][64 + 8];
  __shared__ alignas(16) kps::keel::gpu_compat::fp16_t sW[32][64 + 8];
  __shared__ float sRed[kBm == 16 ? 2 : 1][16][16];

  float8 acc[kMSub];
#pragma unroll
  for (int32_t ms = 0; ms < kMSub; ++ms) acc[ms] = float8{0, 0, 0, 0, 0, 0, 0, 0};

  // Wave-coalesced W staging: 4 waves x 8 rows/wave (2x2-pair steps); 16 lanes load 17 uint32s/row.
  const int32_t p = lane >> 4;
  const int32_t g = lane & 15;
  const int32_t base_pair_lane = p << 4;
  const int32_t next_lane = base_pair_lane + ((g < 15) ? (g + 1) : 15);
  const int32_t w_row_base = wave * 8;

  for (int32_t b0 = 0; b0 < n_blocks; b0 += 2) {
    const int32_t k_off = b0 << 5;
    if constexpr (kBm >= 32) {
      const int32_t hr0 = tid >> 2;         // 0..31
      const int32_t hc = (tid & 3) << 4;    // 0, 16, 32, 48
#pragma unroll
      for (int32_t ms = 0; ms < kMSub; ++ms) {
        const int32_t hr = ms * 32 + hr0;
        if (hr < n_logit_rows && (k_off + hc + 16) <= hidden) {
          const float* hp = h_norm + static_cast<size_t>(hr) * static_cast<size_t>(hidden) +
                            static_cast<size_t>(k_off + hc);
          const float4 h0 = *reinterpret_cast<const float4*>(hp);
          const float4 h1 = *reinterpret_cast<const float4*>(hp + 4);
          const float4 h2 = *reinterpret_cast<const float4*>(hp + 8);
          const float4 h3 = *reinterpret_cast<const float4*>(hp + 12);
          *reinterpret_cast<uint4*>(&sH[hr][hc]) = make_uint4(
              dev_pack_f16_pair_u32(h0.x, h0.y), dev_pack_f16_pair_u32(h0.z, h0.w),
              dev_pack_f16_pair_u32(h1.x, h1.y), dev_pack_f16_pair_u32(h1.z, h1.w));
          *reinterpret_cast<uint4*>(&sH[hr][hc + 8]) = make_uint4(
              dev_pack_f16_pair_u32(h2.x, h2.y), dev_pack_f16_pair_u32(h2.z, h2.w),
              dev_pack_f16_pair_u32(h3.x, h3.y), dev_pack_f16_pair_u32(h3.z, h3.w));
        } else {
          const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(&sH[hr][hc]) = z4;
          *reinterpret_cast<uint4*>(&sH[hr][hc + 8]) = z4;
        }
      }
    } else {
      const int32_t hr = tid >> 3;          // 0..15
      const int32_t hc = (tid & 7) << 3;    // 0, 8, ..., 56
      if (hr < n_logit_rows && (k_off + hc + 8) <= hidden) {
        const float* hp = h_norm + static_cast<size_t>(hr) * static_cast<size_t>(hidden) +
                          static_cast<size_t>(k_off + hc);
        const float4 h0 = *reinterpret_cast<const float4*>(hp);
        const float4 h1 = *reinterpret_cast<const float4*>(hp + 4);
        *reinterpret_cast<uint4*>(&sH[hr][hc]) = make_uint4(
            dev_pack_f16_pair_u32(h0.x, h0.y), dev_pack_f16_pair_u32(h0.z, h0.w),
            dev_pack_f16_pair_u32(h1.x, h1.y), dev_pack_f16_pair_u32(h1.z, h1.w));
      } else {
        *reinterpret_cast<uint4*>(&sH[hr][hc]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }

#pragma unroll
    for (int32_t r_off = 0; r_off < 8; r_off += 4) {
      const int32_t wr0 = w_row_base + r_off + p;
      const int32_t wr1 = w_row_base + r_off + 2 + p;
      const int32_t gv0 = v0 + wr0;
      const int32_t gv1 = v0 + wr1;
      uint32_t u0 = 0u, l0 = 0u, u1 = 0u, l1 = 0u;
      if (aligned_68) {
        const size_t blk_off = static_cast<size_t>(b0) * quant::kQ8_0BlockBytes;
        if (gv0 < vocab_unpadded) {
          const uint32_t* w32 = reinterpret_cast<const uint32_t*>(
              w_out_q8 + static_cast<size_t>(gv0) * row_bytes + blk_off);
          u0 = w32[g];
          if (g == 15) l0 = w32[16];
        }
        if (gv1 < vocab_unpadded) {
          const uint32_t* w32 = reinterpret_cast<const uint32_t*>(
              w_out_q8 + static_cast<size_t>(gv1) * row_bytes + blk_off);
          u1 = w32[g];
          if (g == 15) l1 = w32[16];
        }
        auto decode_store_w = [&](int32_t wr, int32_t gv, uint32_t u, uint32_t u_last)
            __attribute__((always_inline)) {
          const uint32_t u_next_shfl = __shfl(u, next_lane, 32);
          const uint32_t u_next = (g < 15) ? u_next_shfl : u_last;
          const uint32_t d_word0 = __shfl(u, base_pair_lane, 32);
          const uint32_t d_word8 = __shfl(u, base_pair_lane + 8, 32);
          const uint16_t d_bits = (g < 8) ? static_cast<uint16_t>(d_word0 & 0xffffu)
                                          : static_cast<uint16_t>(d_word8 >> 16u);
          const uint32_t q4p = (g < 8) ? ((u >> 16u) | (u_next << 16u)) : u_next;
          const float scale = (gv < vocab_unpadded)
                                  ? __half2float(*reinterpret_cast<const __half*>(&d_bits))
                                  : 0.0f;
          *reinterpret_cast<uint2*>(&sW[wr][g << 2]) = make_uint2(
              dev_pack_f16_pair_u32(scale * static_cast<float>(static_cast<int8_t>(q4p & 0xffu)),
                                    scale * static_cast<float>(static_cast<int8_t>((q4p >> 8u) & 0xffu))),
              dev_pack_f16_pair_u32(scale * static_cast<float>(static_cast<int8_t>((q4p >> 16u) & 0xffu)),
                                    scale * static_cast<float>(static_cast<int8_t>(q4p >> 24u))));
        };
        decode_store_w(wr0, gv0, u0, l0);
        decode_store_w(wr1, gv1, u1, l1);
      } else {
        const int32_t b_idx = b0 + (g >> 3);
        const int32_t q_off = (g & 7) << 2;
        auto ld_fb = [&](int32_t gv, uint32_t& u_out, uint32_t& d_out) __attribute__((always_inline)) {
          if (gv < vocab_unpadded && b_idx < n_blocks) {
            const uint8_t* blk = w_out_q8 + static_cast<size_t>(gv) * row_bytes +
                                 static_cast<size_t>(b_idx) * quant::kQ8_0BlockBytes;
            d_out = static_cast<uint32_t>(kps::keel::gpu_compat::dev_ld_q8_0_u16(blk));
            const uint8_t* qp = blk + 2 + q_off;
            const uint16_t lo16 = *reinterpret_cast<const uint16_t*>(qp);
            const uint16_t hi16 = *reinterpret_cast<const uint16_t*>(qp + 2);
            u_out = static_cast<uint32_t>(lo16) | (static_cast<uint32_t>(hi16) << 16u);
          }
        };
        ld_fb(gv0, u0, l0);
        ld_fb(gv1, u1, l1);
        auto st_fb = [&](int32_t wr, uint32_t q4p, uint32_t d_raw) __attribute__((always_inline)) {
          const uint16_t d_bits = static_cast<uint16_t>(d_raw);
          const float scale = (d_raw != 0u)
                                  ? __half2float(*reinterpret_cast<const __half*>(&d_bits))
                                  : 0.0f;
          *reinterpret_cast<uint2*>(&sW[wr][g << 2]) = make_uint2(
              dev_pack_f16_pair_u32(scale * static_cast<float>(static_cast<int8_t>(q4p & 0xffu)),
                                    scale * static_cast<float>(static_cast<int8_t>((q4p >> 8u) & 0xffu))),
              dev_pack_f16_pair_u32(scale * static_cast<float>(static_cast<int8_t>((q4p >> 16u) & 0xffu)),
                                    scale * static_cast<float>(static_cast<int8_t>(q4p >> 24u))));
        };
        st_fb(wr0, u0, l0);
        st_fb(wr1, u1, l1);
      }
    }
    __syncthreads();

    auto wmma_step = [&](int32_t wm, int32_t wn, int32_t ks, float8& acc_ref) __attribute__((always_inline)) {
#if defined(__CUDACC__)
      const auto fa = kps::keel::gpu_compat::ld_ampere_a_strided(&sH[0][0], 72, wm, ks, lane);
      const auto fb = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], 72, wn, ks, lane);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<false>(fa, fb, acc_ref);
#else
      half16 a_frag, b_frag;
      const uint4 alo = *reinterpret_cast<const uint4*>(&sH[wm + col][ks]);
      const uint4 ahi = *reinterpret_cast<const uint4*>(&sH[wm + col][ks + 8]);
      const uint4 blo = *reinterpret_cast<const uint4*>(&sW[wn + col][ks]);
      const uint4 bhi = *reinterpret_cast<const uint4*>(&sW[wn + col][ks + 8]);
      __builtin_memcpy(&a_frag, &alo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&a_frag) + 16, &ahi, 16);
      __builtin_memcpy(&b_frag, &blo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &bhi, 16);
#if ANNUL_HAS_WMMA_W32
      acc_ref = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc_ref);
#else
      (void)a_frag;
      (void)b_frag;
      (void)acc_ref;
#endif
#endif
    };

    if constexpr (kBm >= 32) {
      const int32_t wm0 = (wave >> 1) * 16;
      const int32_t wn = (wave & 1) * 16;
#pragma unroll
      for (int32_t ks = 0; ks < 64; ks += 16) {
#pragma unroll
        for (int32_t ms = 0; ms < kMSub; ++ms) {
          wmma_step(ms * 32 + wm0, wn, ks, acc[ms]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    } else {
      const int32_t wn = (wave & 1) * 16;
      const int32_t wk = (wave >> 1) * 32;
      wmma_step(0, wn, wk, acc[0]);
      wmma_step(0, wn, wk + 16, acc[0]);
    }
    __syncthreads();
  }

  if constexpr (kBm >= 32) {
    const int32_t wm0 = (wave >> 1) * 16;
    const int32_t wn = (wave & 1) * 16;
#if defined(__CUDACC__)
#pragma unroll
    for (int32_t ms = 0; ms < kMSub; ++ms) {
      const int32_t wm = ms * 32 + wm0;
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t r = wm + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t v = v0 + wn + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (r < n_logit_rows && v < vocab_unpadded) {
          const float s = acc[ms].v[i];
          logits_out[static_cast<size_t>(r) * static_cast<size_t>(vocab_unpadded) +
                     static_cast<size_t>(v)] =
              (softcap > 0.0f) ? (softcap * tanhf(s / softcap)) : s;
        }
      }
    }
#else
    const int32_t v = v0 + wn + col;
    if (v < vocab_unpadded) {
#pragma unroll
      for (int32_t ms = 0; ms < kMSub; ++ms) {
        const int32_t wm = ms * 32 + wm0;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t r = wm + i * 2 + half_wave;
          if (r < n_logit_rows) {
            const float s = acc[ms][i];
            logits_out[static_cast<size_t>(r) * static_cast<size_t>(vocab_unpadded) +
                       static_cast<size_t>(v)] =
                (softcap > 0.0f) ? (softcap * tanhf(s / softcap)) : s;
          }
        }
      }
    }
#endif
  } else {
    const int32_t wn_idx = wave & 1;
    const int32_t wn = wn_idx * 16;
    const int32_t wk = (wave >> 1) * 32;
#if defined(__CUDACC__)
    if (wk != 0) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        sRed[wn_idx][kps::keel::gpu_compat::ampere_d_row_off(lane, i)]
            [kps::keel::gpu_compat::ampere_d_col_off(lane, i)] = acc[0].v[i];
      }
    }
    __syncthreads();
    if (wk == 0) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t r = kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t c = kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        const int32_t v = v0 + wn + c;
        if (r < n_logit_rows && v < vocab_unpadded) {
          const float s = acc[0].v[i] + sRed[wn_idx][r][c];
          logits_out[static_cast<size_t>(r) * static_cast<size_t>(vocab_unpadded) +
                     static_cast<size_t>(v)] =
              (softcap > 0.0f) ? (softcap * tanhf(s / softcap)) : s;
        }
      }
    }
#else
    if (wk != 0) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        sRed[wn_idx][i * 2 + half_wave][col] = acc[0][i];
      }
    }
    __syncthreads();
    if (wk == 0) {
      const int32_t v = v0 + wn + col;
      if (v < vocab_unpadded) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t r = i * 2 + half_wave;
          if (r < n_logit_rows) {
            const float s = acc[0][i] + sRed[wn_idx][r][col];
            logits_out[static_cast<size_t>(r) * static_cast<size_t>(vocab_unpadded) +
                       static_cast<size_t>(v)] =
                (softcap > 0.0f) ? (softcap * tanhf(s / softcap)) : s;
          }
        }
      }
    }
#endif
  }
}

#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

}  // namespace kps::keel::hip_ops
