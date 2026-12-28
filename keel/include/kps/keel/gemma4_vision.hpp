// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Gemma 4 Vision Encoder (`Gemma4VisionEncoder` + Pooler + `embed_vision`):
//   - Patch embedder: 2 * (px - 0.5) -> input_proj [768, 768] + 2D pos table [2, 10240, 768]
//     with (-1, -1) padding positions unconditionally zeroed
//   - 16 encoder layers (h=768, 12 heads, hd=64, ffn=3072)
//   - 2D axial RoPE (H-H-W-W, theta=100.0, spatial_dim=32) overriding config.json default label
//   - ClippableLinear input/output bounds (fail-closed when use_clipped_linears=true)
//   - Tiled online-softmax attention (tile_q=64, tile_k=64) keeping attention scratch < 2 MB
//   - Gemma4VisionPooler (k=3 spatial average pool, F32 sqrt(768) scaling, mask strip)
//   - embed_vision (unscaled RMSNorm -> [1536, 768] projection)

#pragma once

#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/gemma4_arch.hpp"
#include "kps/keel/gemma4_loader.hpp"
#include "kps/keel/gemma4_preproc.hpp"
#include "kps/keel/vellum_hip_backend.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace kps::keel::gemma4 {

struct MmTensorView {
  const uint8_t* data{nullptr};
  size_t n_bytes{0};
  VellumQuantFormat format{VellumQuantFormat::BF16};
  std::array<uint64_t, 4> dims{1, 1, 1, 1};
  uint32_t ndim{0};

  [[nodiscard]] bool valid() const noexcept { return data != nullptr && n_bytes > 0; }
};

using TensorLookupFn = std::function<bool(std::string_view name, MmTensorView& out)>;

[[nodiscard]] inline bool to_mm_tensor_view(const Gemma4TensorView* src, MmTensorView& out) noexcept {
  if (!src || !src->valid()) return false;
  VellumQuantFormat fmt = VellumQuantFormat::BF16;
  switch (src->dtype) {
    case Gemma4TensorDtype::F32: fmt = VellumQuantFormat::F32; break;
    case Gemma4TensorDtype::F16: fmt = VellumQuantFormat::F16; break;
    case Gemma4TensorDtype::BF16: fmt = VellumQuantFormat::BF16; break;
    case Gemma4TensorDtype::Q8_0: fmt = VellumQuantFormat::Q8_0; break;
    default: return false;
  }
  out.data = src->data;
  out.n_bytes = src->n_bytes;
  out.format = fmt;
  out.ndim = static_cast<uint32_t>(std::min<size_t>(4u, src->shape.size()));
  out.dims = {1, 1, 1, 1};
  for (uint32_t d = 0; d < out.ndim; ++d) {
    out.dims[d] = src->shape[d];
  }
  return true;
}

[[nodiscard]] inline TensorLookupFn make_archive_lookup(const Gemma4ModelArchive& archive) {
  return [&archive](std::string_view name, MmTensorView& out) -> bool {
    return to_mm_tensor_view(archive.find_tensor(name), out);
  };
}

namespace mm_ops {

[[nodiscard]] inline float read_scalar_f32(const MmTensorView& t, bool& ok) noexcept {
  if (!t.valid()) {
    ok = false;
    return 0.0f;
  }
  if (t.format == VellumQuantFormat::F32 && t.n_bytes >= 4u) {
    ok = true;
    uint32_t bits = 0;
    std::memcpy(&bits, t.data, 4u);
    return std::bit_cast<float>(bits);
  }
  if (t.format == VellumQuantFormat::BF16 && t.n_bytes >= 2u) {
    ok = true;
    return quant::bf16_to_f32(quant::load_le16(t.data));
  }
  if (t.format == VellumQuantFormat::F16 && t.n_bytes >= 2u) {
    ok = true;
    return quant::f16_to_f32(quant::load_le16(t.data));
  }
  ok = false;
  return 0.0f;
}

inline void dequant_row_to_f32(const MmTensorView& w, size_t row, size_t cols, float* dst) noexcept {
  const size_t row_bytes = quant_row_bytes(w.format, cols);
  const uint8_t* src = w.data + row * row_bytes;
  switch (w.format) {
    case VellumQuantFormat::F32:
      std::memcpy(dst, src, cols * sizeof(float));
      break;
    case VellumQuantFormat::BF16:
      quant::dequant_bf16_row(src, dst, cols);
      break;
    case VellumQuantFormat::F16:
      quant::dequant_f16_row(src, dst, cols);
      break;
    case VellumQuantFormat::Q8_0:
      (void)quant::dequant_q8_0_row(src, dst, cols);
      break;
    default:
      std::fill(dst, dst + cols, 0.0f);
      break;
  }
}

[[nodiscard]] inline float dot_row_f32(const MmTensorView& w,
                                       size_t row,
                                       const float* x,
                                       size_t cols) noexcept {
  const size_t row_bytes = quant_row_bytes(w.format, cols);
  const uint8_t* src = w.data + row * row_bytes;
  double acc = 0.0;
  switch (w.format) {
    case VellumQuantFormat::F32: {
      const float* wf = reinterpret_cast<const float*>(src);
      for (size_t i = 0; i < cols; ++i) acc += static_cast<double>(wf[i]) * x[i];
      break;
    }
    case VellumQuantFormat::BF16: {
      for (size_t i = 0; i < cols; ++i) {
        const float wi = quant::bf16_to_f32(quant::load_le16(src + 2u * i));
        acc += static_cast<double>(wi) * x[i];
      }
      break;
    }
    case VellumQuantFormat::F16: {
      for (size_t i = 0; i < cols; ++i) {
        const float wi = quant::f16_to_f32(quant::load_le16(src + 2u * i));
        acc += static_cast<double>(wi) * x[i];
      }
      break;
    }
    case VellumQuantFormat::Q8_0: {
      const size_t nb = cols / quant::kQ8_0BlockElems;
      for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * quant::kQ8_0BlockBytes;
        const float d = quant::f16_to_f32(quant::load_le16(blk));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        const float* xb = x + b * quant::kQ8_0BlockElems;
        double sub = 0.0;
        for (size_t i = 0; i < quant::kQ8_0BlockElems; ++i) {
          sub += static_cast<double>(qs[i]) * xb[i];
        }
        acc += static_cast<double>(d) * sub;
      }
      break;
    }
    default:
      break;
  }
  return static_cast<float>(acc);
}

[[nodiscard]] inline float dot_f32_simd(const float* a, const float* b, size_t n) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  size_t i = 0u;
  for (; i + 8u <= n; i += 8u) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4u), vld1q_f32(b + i + 4u));
  }
  acc0 = vaddq_f32(acc0, acc1);
  for (; i + 4u <= n; i += 4u) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
  }
  float sum = vaddvq_f32(acc0);
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
#elif defined(__AVX2__) && defined(__FMA__)
  __m256 acc = _mm256_setzero_ps();
  size_t i = 0u;
  for (; i + 8u <= n; i += 8u) {
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
  }
  __m128 hi = _mm256_extractf128_ps(acc, 1);
  __m128 lo = _mm256_castps256_ps128(acc);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  float sum = _mm_cvtss_f32(s);
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
#else
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  size_t i = 0u;
  for (; i + 4u <= n; i += 4u) {
    s0 += a[i + 0u] * b[i + 0u];
    s1 += a[i + 1u] * b[i + 1u];
    s2 += a[i + 2u] * b[i + 2u];
    s3 += a[i + 3u] * b[i + 3u];
  }
  float sum = (s0 + s1) + (s2 + s3);
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
#endif
}

inline void axpy_f32_simd(float* dst, const float* src, float alpha, size_t n) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
  const float32x4_t va = vdupq_n_f32(alpha);
  size_t i = 0u;
  for (; i + 8u <= n; i += 8u) {
    vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), va));
    vst1q_f32(dst + i + 4u, vfmaq_f32(vld1q_f32(dst + i + 4u), vld1q_f32(src + i + 4u), va));
  }
  for (; i + 4u <= n; i += 4u) {
    vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), va));
  }
  for (; i < n; ++i) dst[i] += alpha * src[i];
#elif defined(__AVX2__) && defined(__FMA__)
  const __m256 va = _mm256_set1_ps(alpha);
  size_t i = 0u;
  for (; i + 8u <= n; i += 8u) {
    _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(_mm256_loadu_ps(src + i), va, _mm256_loadu_ps(dst + i)));
  }
  for (; i < n; ++i) dst[i] += alpha * src[i];
#else
  for (size_t i = 0u; i < n; ++i) dst[i] += alpha * src[i];
#endif
}

struct MmVisionProjDesc {
  const uint8_t* w_data = nullptr;
  size_t w_bytes = 0u;
  bool is_bf16 = true;
  float in_min = -1e30f;
  float in_max = 1e30f;
  float out_min = -1e30f;
  float out_max = 1e30f;
};

struct MmVisionLayerDesc {
  const float* in_ln = nullptr;
  const float* q_norm = nullptr;
  const float* k_norm = nullptr;
  const float* post_attn_ln = nullptr;
  const float* pre_ffn_ln = nullptr;
  const float* post_ffn_ln = nullptr;
  MmVisionProjDesc q{}, k{}, v{}, o{}, gate{}, up{}, down{};
};

struct MmGpuHooks {
  bool (*linear_fn)(void* ctx,
                    const uint8_t* w_data,
                    size_t w_bytes,
                    bool is_bf16,
                    const float* x,
                    const float* bias_f32,
                    float* y,
                    uint32_t out_dim,
                    uint32_t in_dim,
                    uint32_t n_tokens) = nullptr;
  bool (*vision_attn_fn)(void* ctx,
                         const float* q,
                         const float* k,
                         const float* v,
                         const uint32_t* valid_mask,
                         float* out,
                         uint32_t seq_len,
                         uint32_t n_heads,
                         uint32_t head_dim,
                         float scale) = nullptr;
  bool (*vision_layers_fn)(void* ctx,
                           float* hidden_io,
                           const int32_t* pos_xy,
                           const uint32_t* valid_mask,
                           uint32_t n_patches,
                           uint32_t h,
                           uint32_t nh,
                           uint32_t hd,
                           uint32_t ffn,
                           float rms_eps,
                           float rope_theta,
                           bool use_clipped,
                           const MmVisionLayerDesc* layers,
                           uint32_t num_layers) = nullptr;
  void* ctx = nullptr;
};

inline thread_local const MmGpuHooks* g_mm_gpu_hooks = nullptr;

inline const MmGpuHooks* active_mm_gpu_hooks() noexcept { return g_mm_gpu_hooks; }

struct ScopedMmGpuHooks {
  const MmGpuHooks* prev{nullptr};
  explicit ScopedMmGpuHooks(const MmGpuHooks* next) noexcept : prev(g_mm_gpu_hooks) {
    g_mm_gpu_hooks = next;
  }
  ~ScopedMmGpuHooks() noexcept { g_mm_gpu_hooks = prev; }
  ScopedMmGpuHooks(const ScopedMmGpuHooks&) = delete;
  ScopedMmGpuHooks& operator=(const ScopedMmGpuHooks&) = delete;
};

// The processor's threads that all encoders together may use, so that several pictures at once do
// not multiply them and other work on the host keeps its cores. Every caller brings his own thread;
// what a picture adds up to does not depend on how many it gets.
class HostThreads {
 public:
  static void set_most(int n) noexcept { most().store(std::max(1, n), std::memory_order_relaxed); }

  class Share {
   public:
    explicit Share(size_t want) noexcept {
      const int extra = static_cast<int>(std::max<size_t>(1u, want)) - 1;
      int now = busy().load(std::memory_order_relaxed), next = 0;
      do {
        n_ = 1 + std::clamp(most().load(std::memory_order_relaxed) - now - 1, 0, extra);
        next = now + n_;
      } while (!busy().compare_exchange_weak(now, next, std::memory_order_relaxed));
    }
    ~Share() { busy().fetch_sub(n_, std::memory_order_relaxed); }
    Share(const Share&) = delete;
    Share& operator=(const Share&) = delete;
    [[nodiscard]] size_t threads() const noexcept { return static_cast<size_t>(n_); }

   private:
    int n_ = 1;
  };

 private:
  static std::atomic<int>& most() noexcept {
    static std::atomic<int> v{static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u))};
    return v;
  }
  static std::atomic<int>& busy() noexcept {
    static std::atomic<int> v{0};
    return v;
  }
};

inline void linear_f32(const MmTensorView& w,
                       const float* x,
                       size_t n_tokens,
                       size_t in_dim,
                       size_t out_dim,
                       float* y,
                       const float* bias_f32 = nullptr) noexcept {
  if (n_tokens == 0u || out_dim == 0u) return;
  if (const auto* hooks = active_mm_gpu_hooks();
      hooks && hooks->linear_fn && n_tokens >= 8u && in_dim > 0u &&
      (w.format == VellumQuantFormat::BF16 || w.format == VellumQuantFormat::F32)) {
    if (hooks->linear_fn(hooks->ctx, w.data, w.n_bytes, w.format == VellumQuantFormat::BF16,
                         x, bias_f32, y, static_cast<uint32_t>(out_dim),
                         static_cast<uint32_t>(in_dim), static_cast<uint32_t>(n_tokens))) {
      return;
    }
  }
  if (n_tokens <= 3u || in_dim == 0u) {
    for (size_t t = 0; t < n_tokens; ++t) {
      const float* xt = x + t * in_dim;
      float* yt = y + t * out_dim;
      for (size_t o = 0; o < out_dim; ++o) {
        float v = dot_row_f32(w, o, xt, in_dim);
        if (bias_f32) v += bias_f32[o];
        yt[o] = v;
      }
    }
    return;
  }

  auto run_rows = [&](size_t o_begin, size_t o_end) noexcept {
    std::vector<float> w_blk(4u * in_dim);
    size_t o = o_begin;
    for (; o + 4u <= o_end; o += 4u) {
      float* w0 = w_blk.data() + 0u * in_dim;
      float* w1 = w_blk.data() + 1u * in_dim;
      float* w2 = w_blk.data() + 2u * in_dim;
      float* w3 = w_blk.data() + 3u * in_dim;
      dequant_row_to_f32(w, o + 0u, in_dim, w0);
      dequant_row_to_f32(w, o + 1u, in_dim, w1);
      dequant_row_to_f32(w, o + 2u, in_dim, w2);
      dequant_row_to_f32(w, o + 3u, in_dim, w3);
      const float b0 = bias_f32 ? bias_f32[o + 0u] : 0.0f;
      const float b1 = bias_f32 ? bias_f32[o + 1u] : 0.0f;
      const float b2 = bias_f32 ? bias_f32[o + 2u] : 0.0f;
      const float b3 = bias_f32 ? bias_f32[o + 3u] : 0.0f;

      size_t t = 0u;
      for (; t + 4u <= n_tokens; t += 4u) {
        const float* x0 = x + (t + 0u) * in_dim;
        const float* x1 = x + (t + 1u) * in_dim;
        const float* x2 = x + (t + 2u) * in_dim;
        const float* x3 = x + (t + 3u) * in_dim;
#if defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
        float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
        float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
        float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
        size_t i = 0u;
        for (; i + 4u <= in_dim; i += 4u) {
          const float32x4_t vx0 = vld1q_f32(x0 + i);
          const float32x4_t vx1 = vld1q_f32(x1 + i);
          const float32x4_t vx2 = vld1q_f32(x2 + i);
          const float32x4_t vx3 = vld1q_f32(x3 + i);
          const float32x4_t vw0 = vld1q_f32(w0 + i);
          c00 = vfmaq_f32(c00, vx0, vw0); c10 = vfmaq_f32(c10, vx1, vw0);
          c20 = vfmaq_f32(c20, vx2, vw0); c30 = vfmaq_f32(c30, vx3, vw0);
          const float32x4_t vw1 = vld1q_f32(w1 + i);
          c01 = vfmaq_f32(c01, vx0, vw1); c11 = vfmaq_f32(c11, vx1, vw1);
          c21 = vfmaq_f32(c21, vx2, vw1); c31 = vfmaq_f32(c31, vx3, vw1);
          const float32x4_t vw2 = vld1q_f32(w2 + i);
          c02 = vfmaq_f32(c02, vx0, vw2); c12 = vfmaq_f32(c12, vx1, vw2);
          c22 = vfmaq_f32(c22, vx2, vw2); c32 = vfmaq_f32(c32, vx3, vw2);
          const float32x4_t vw3 = vld1q_f32(w3 + i);
          c03 = vfmaq_f32(c03, vx0, vw3); c13 = vfmaq_f32(c13, vx1, vw3);
          c23 = vfmaq_f32(c23, vx2, vw3); c33 = vfmaq_f32(c33, vx3, vw3);
        }
        float r00 = vaddvq_f32(c00), r01 = vaddvq_f32(c01), r02 = vaddvq_f32(c02), r03 = vaddvq_f32(c03);
        float r10 = vaddvq_f32(c10), r11 = vaddvq_f32(c11), r12 = vaddvq_f32(c12), r13 = vaddvq_f32(c13);
        float r20 = vaddvq_f32(c20), r21 = vaddvq_f32(c21), r22 = vaddvq_f32(c22), r23 = vaddvq_f32(c23);
        float r30 = vaddvq_f32(c30), r31 = vaddvq_f32(c31), r32 = vaddvq_f32(c32), r33 = vaddvq_f32(c33);
#elif defined(__AVX2__) && defined(__FMA__)
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
        __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps(), c23 = _mm256_setzero_ps();
        __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps(), c32 = _mm256_setzero_ps(), c33 = _mm256_setzero_ps();
        size_t i = 0u;
        for (; i + 8u <= in_dim; i += 8u) {
          const __m256 vx0 = _mm256_loadu_ps(x0 + i);
          const __m256 vx1 = _mm256_loadu_ps(x1 + i);
          const __m256 vx2 = _mm256_loadu_ps(x2 + i);
          const __m256 vx3 = _mm256_loadu_ps(x3 + i);
          const __m256 vw0 = _mm256_loadu_ps(w0 + i);
          c00 = _mm256_fmadd_ps(vx0, vw0, c00); c10 = _mm256_fmadd_ps(vx1, vw0, c10);
          c20 = _mm256_fmadd_ps(vx2, vw0, c20); c30 = _mm256_fmadd_ps(vx3, vw0, c30);
          const __m256 vw1 = _mm256_loadu_ps(w1 + i);
          c01 = _mm256_fmadd_ps(vx0, vw1, c01); c11 = _mm256_fmadd_ps(vx1, vw1, c11);
          c21 = _mm256_fmadd_ps(vx2, vw1, c21); c31 = _mm256_fmadd_ps(vx3, vw1, c31);
          const __m256 vw2 = _mm256_loadu_ps(w2 + i);
          c02 = _mm256_fmadd_ps(vx0, vw2, c02); c12 = _mm256_fmadd_ps(vx1, vw2, c12);
          c22 = _mm256_fmadd_ps(vx2, vw2, c22); c32 = _mm256_fmadd_ps(vx3, vw2, c32);
          const __m256 vw3 = _mm256_loadu_ps(w3 + i);
          c03 = _mm256_fmadd_ps(vx0, vw3, c03); c13 = _mm256_fmadd_ps(vx1, vw3, c13);
          c23 = _mm256_fmadd_ps(vx2, vw3, c23); c33 = _mm256_fmadd_ps(vx3, vw3, c33);
        }
        auto hsum8 = [](__m256 v) noexcept -> float {
          __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
          s = _mm_hadd_ps(s, s);
          s = _mm_hadd_ps(s, s);
          return _mm_cvtss_f32(s);
        };
        float r00 = hsum8(c00), r01 = hsum8(c01), r02 = hsum8(c02), r03 = hsum8(c03);
        float r10 = hsum8(c10), r11 = hsum8(c11), r12 = hsum8(c12), r13 = hsum8(c13);
        float r20 = hsum8(c20), r21 = hsum8(c21), r22 = hsum8(c22), r23 = hsum8(c23);
        float r30 = hsum8(c30), r31 = hsum8(c31), r32 = hsum8(c32), r33 = hsum8(c33);
#else
        float r00 = 0.0f, r01 = 0.0f, r02 = 0.0f, r03 = 0.0f;
        float r10 = 0.0f, r11 = 0.0f, r12 = 0.0f, r13 = 0.0f;
        float r20 = 0.0f, r21 = 0.0f, r22 = 0.0f, r23 = 0.0f;
        float r30 = 0.0f, r31 = 0.0f, r32 = 0.0f, r33 = 0.0f;
        size_t i = 0u;
#endif
        for (; i < in_dim; ++i) {
          const float a0 = x0[i], a1 = x1[i], a2 = x2[i], a3 = x3[i];
          const float q0 = w0[i], q1 = w1[i], q2 = w2[i], q3 = w3[i];
          r00 += a0 * q0; r01 += a0 * q1; r02 += a0 * q2; r03 += a0 * q3;
          r10 += a1 * q0; r11 += a1 * q1; r12 += a1 * q2; r13 += a1 * q3;
          r20 += a2 * q0; r21 += a2 * q1; r22 += a2 * q2; r23 += a2 * q3;
          r30 += a3 * q0; r31 += a3 * q1; r32 += a3 * q2; r33 += a3 * q3;
        }
        float* y0 = y + (t + 0u) * out_dim + o;
        float* y1 = y + (t + 1u) * out_dim + o;
        float* y2 = y + (t + 2u) * out_dim + o;
        float* y3 = y + (t + 3u) * out_dim + o;
        y0[0] = r00 + b0; y0[1] = r01 + b1; y0[2] = r02 + b2; y0[3] = r03 + b3;
        y1[0] = r10 + b0; y1[1] = r11 + b1; y1[2] = r12 + b2; y1[3] = r13 + b3;
        y2[0] = r20 + b0; y2[1] = r21 + b1; y2[2] = r22 + b2; y2[3] = r23 + b3;
        y3[0] = r30 + b0; y3[1] = r31 + b1; y3[2] = r32 + b2; y3[3] = r33 + b3;
      }
      for (; t < n_tokens; ++t) {
        const float* xt = x + t * in_dim;
        float* yt = y + t * out_dim + o;
        yt[0] = dot_f32_simd(xt, w0, in_dim) + b0;
        yt[1] = dot_f32_simd(xt, w1, in_dim) + b1;
        yt[2] = dot_f32_simd(xt, w2, in_dim) + b2;
        yt[3] = dot_f32_simd(xt, w3, in_dim) + b3;
      }
    }
    for (; o < o_end; ++o) {
      float* w0 = w_blk.data();
      dequant_row_to_f32(w, o, in_dim, w0);
      const float b = bias_f32 ? bias_f32[o] : 0.0f;
      for (size_t t = 0u; t < n_tokens; ++t) {
        y[t * out_dim + o] = dot_f32_simd(x + t * in_dim, w0, in_dim) + b;
      }
    }
  };

  const uint64_t ops = static_cast<uint64_t>(n_tokens) * in_dim * out_dim;
  const HostThreads::Share share((ops >= 2000000ull && out_dim >= 32u) ? 16u : 1u);
  const size_t n_threads = share.threads();
  if (n_threads <= 1u) {
    run_rows(0u, out_dim);
    return;
  }

  std::vector<std::thread> pool;
  pool.reserve(n_threads - 1u);
  const size_t raw_chunk = (out_dim + n_threads - 1u) / n_threads;
  const size_t chunk = ((raw_chunk + 3u) / 4u) * 4u;
  for (size_t tid = 1u; tid < n_threads; ++tid) {
    const size_t ob = tid * chunk;
    if (ob >= out_dim) break;
    const size_t oe = std::min(out_dim, ob + chunk);
    pool.emplace_back(run_rows, ob, oe);
  }
  run_rows(0u, std::min(out_dim, chunk));
  for (auto& th : pool) th.join();
}

struct ClippableLinearWeights {
  MmTensorView weight;
  Gemma4ClippableBounds bounds{};

  inline void forward(const float* x,
                      size_t n_tokens,
                      size_t in_dim,
                      size_t out_dim,
                      float* y,
                      std::vector<float>& clamp_scratch,
                      bool use_clipped) const noexcept {
    const float* x_in = x;
    if (use_clipped) {
      clamp_scratch.resize(n_tokens * in_dim);
      for (size_t i = 0; i < n_tokens * in_dim; ++i) {
        clamp_scratch[i] = std::clamp(x[i], bounds.input_min, bounds.input_max);
      }
      x_in = clamp_scratch.data();
    }
    linear_f32(weight, x_in, n_tokens, in_dim, out_dim, y);
    if (use_clipped) {
      for (size_t i = 0; i < n_tokens * out_dim; ++i) {
        y[i] = std::clamp(y[i], bounds.output_min, bounds.output_max);
      }
    }
  }
};

inline void rms_norm_f32(const float* x,
                         size_t n_tokens,
                         size_t dim,
                         float eps,
                         const float* weight_f32,  // nullptr => unscaled RMSNorm
                         float* y) noexcept {
  for (size_t t = 0; t < n_tokens; ++t) {
    const float* xt = x + t * dim;
    float* yt = y + t * dim;
    double ss = 0.0;
    for (size_t d = 0; d < dim; ++d) {
      ss += static_cast<double>(xt[d]) * xt[d];
    }
    const float inv_rms = static_cast<float>(
        1.0 / std::sqrt(ss / static_cast<double>(dim) + static_cast<double>(eps)));
    if (weight_f32) {
      for (size_t d = 0; d < dim; ++d) {
        yt[d] = xt[d] * inv_rms * weight_f32[d];
      }
    } else {
      for (size_t d = 0; d < dim; ++d) {
        yt[d] = xt[d] * inv_rms;
      }
    }
  }
}

[[nodiscard]] inline float gelu_pytorch_tanh(float x) noexcept {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  const float x3 = x * x * x;
  const float inner = kSqrt2OverPi * (x + 0.044715f * x3);
  return 0.5f * x * (1.0f + std::tanh(inner));
}

[[nodiscard]] inline float silu_f32(float x) noexcept {
  return x / (1.0f + std::exp(-x));
}

[[nodiscard]] inline bool find_first_tensor(const TensorLookupFn& lookup,
                                            std::initializer_list<std::string> candidates,
                                            MmTensorView& out) {
  for (const auto& name : candidates) {
    if (lookup(name, out) && out.valid()) return true;
  }
  return false;
}

[[nodiscard]] inline bool load_f32_vec(const TensorLookupFn& lookup,
                                       std::initializer_list<std::string> candidates,
                                       size_t expected_len,
                                       std::vector<float>& dst,
                                       std::string& err,
                                       std::string_view label) {
  MmTensorView tv;
  if (!find_first_tensor(lookup, candidates, tv)) {
    err = "missing tensor: " + std::string(label);
    return false;
  }
  const size_t min_bytes = quant_row_bytes(tv.format, expected_len);
  if (tv.n_bytes < min_bytes) {
    err = "tensor byte size too small for " + std::string(label);
    return false;
  }
  dst.resize(expected_len);
  dequant_row_to_f32(tv, 0, expected_len, dst.data());
  return true;
}

[[nodiscard]] inline bool load_clippable(const TensorLookupFn& lookup,
                                         std::string_view hf_prefix,
                                         std::string_view gguf_prefix,
                                         bool use_clipped_linears,
                                         ClippableLinearWeights& out,
                                         std::string& err) {
  const std::string hf_w = std::string(hf_prefix) + ".linear.weight";
  const std::string gg_w = std::string(gguf_prefix) + ".weight";
  const std::string hf_w_alt = std::string(hf_prefix) + ".weight";
  if (!find_first_tensor(lookup, {hf_w, gg_w, hf_w_alt}, out.weight)) {
    err = "missing ClippableLinear weight: " + hf_w;
    return false;
  }
  out.bounds = Gemma4ClippableBounds{};
  if (use_clipped_linears) {
    auto load_bound = [&](std::string_view suffix, float& dst_val) -> bool {
      MmTensorView tv;
      const std::string a = std::string(hf_prefix) + "." + std::string(suffix);
      const std::string b = std::string(gguf_prefix) + "." + std::string(suffix);
      if (!find_first_tensor(lookup, {a, b}, tv)) {
        err = "missing required ClippableLinear bound: " + a;
        return false;
      }
      bool ok = false;
      dst_val = read_scalar_f32(tv, ok);
      if (!ok) {
        err = "invalid ClippableLinear scalar bound format: " + a;
        return false;
      }
      return true;
    };
    if (!load_bound("input_min", out.bounds.input_min) ||
        !load_bound("input_max", out.bounds.input_max) ||
        !load_bound("output_min", out.bounds.output_min) ||
        !load_bound("output_max", out.bounds.output_max)) {
      return false;
    }
  }
  return true;
}

}  // namespace mm_ops

struct Gemma4VisionLayerWeights {
  std::vector<float> input_layernorm;
  mm_ops::ClippableLinearWeights q_proj;
  mm_ops::ClippableLinearWeights k_proj;
  mm_ops::ClippableLinearWeights v_proj;
  mm_ops::ClippableLinearWeights o_proj;
  std::vector<float> q_norm;
  std::vector<float> k_norm;
  std::vector<float> post_attention_layernorm;
  std::vector<float> pre_feedforward_layernorm;
  mm_ops::ClippableLinearWeights gate_proj;
  mm_ops::ClippableLinearWeights up_proj;
  mm_ops::ClippableLinearWeights down_proj;
  std::vector<float> post_feedforward_layernorm;
};

struct Gemma4VisionWeights {
  Gemma4VisionConfig config{};
  int32_t text_hidden_size{1536};
  MmTensorView input_proj;               // [768, 768]
  MmTensorView position_embedding_table; // [2, 10240, 768]
  std::vector<float> std_bias;
  std::vector<float> std_scale;
  std::vector<Gemma4VisionLayerWeights> layers;
  MmTensorView embed_vision_proj;        // [1536, 768]

  [[nodiscard]] bool bind_top_level(const TensorLookupFn& lookup,
                                    const Gemma4VisionConfig& cfg,
                                    int32_t text_dim,
                                    std::string& err) {
    config = cfg;
    text_hidden_size = text_dim;
    if (!mm_ops::find_first_tensor(
            lookup,
            {"model.vision_tower.patch_embedder.input_proj.weight",
             "vision.patch_embedder.input_proj.weight"},
            input_proj)) {
      err = "missing vision patch_embedder.input_proj.weight";
      return false;
    }
    if (!mm_ops::find_first_tensor(
            lookup,
            {"model.vision_tower.patch_embedder.position_embedding_table",
             "vision.patch_embedder.position_embedding_table"},
            position_embedding_table)) {
      err = "missing vision patch_embedder.position_embedding_table";
      return false;
    }
    if (!mm_ops::find_first_tensor(
            lookup,
            {"model.embed_vision.embedding_projection.weight",
             "embed_vision.embedding_projection.weight",
             "embed_vision.weight"},
            embed_vision_proj)) {
      err = "missing embed_vision.embedding_projection.weight";
      return false;
    }
    if (cfg.standardize) {
      if (!mm_ops::load_f32_vec(
              lookup,
              {"model.vision_tower.std_bias", "vision.std_bias"},
              static_cast<size_t>(cfg.hidden_size), std_bias, err, "vision.std_bias") ||
          !mm_ops::load_f32_vec(
              lookup,
              {"model.vision_tower.std_scale", "vision.std_scale"},
              static_cast<size_t>(cfg.hidden_size), std_scale, err, "vision.std_scale")) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] static bool bind_layer(const TensorLookupFn& lookup,
                                       const Gemma4VisionConfig& cfg,
                                       int32_t i,
                                       Gemma4VisionLayerWeights& L,
                                       std::string& err) {
    const std::string hp = "model.vision_tower.encoder.layers." + std::to_string(i);
    const std::string gp = "vision.blk." + std::to_string(i);
    const size_t h = static_cast<size_t>(cfg.hidden_size);
    const size_t hd = static_cast<size_t>(cfg.head_dim);
    return mm_ops::load_f32_vec(lookup, {hp + ".input_layernorm.weight", gp + ".input_layernorm.weight"}, h, L.input_layernorm, err, hp + ".input_layernorm.weight") &&
           mm_ops::load_clippable(lookup, hp + ".self_attn.q_proj", gp + ".self_attn.q_proj", cfg.use_clipped_linears, L.q_proj, err) &&
           mm_ops::load_clippable(lookup, hp + ".self_attn.k_proj", gp + ".self_attn.k_proj", cfg.use_clipped_linears, L.k_proj, err) &&
           mm_ops::load_clippable(lookup, hp + ".self_attn.v_proj", gp + ".self_attn.v_proj", cfg.use_clipped_linears, L.v_proj, err) &&
           mm_ops::load_clippable(lookup, hp + ".self_attn.o_proj", gp + ".self_attn.o_proj", cfg.use_clipped_linears, L.o_proj, err) &&
           mm_ops::load_f32_vec(lookup, {hp + ".self_attn.q_norm.weight", gp + ".self_attn.q_norm.weight"}, hd, L.q_norm, err, hp + ".self_attn.q_norm.weight") &&
           mm_ops::load_f32_vec(lookup, {hp + ".self_attn.k_norm.weight", gp + ".self_attn.k_norm.weight"}, hd, L.k_norm, err, hp + ".self_attn.k_norm.weight") &&
           mm_ops::load_f32_vec(lookup, {hp + ".post_attention_layernorm.weight", gp + ".post_attention_layernorm.weight"}, h, L.post_attention_layernorm, err, hp + ".post_attention_layernorm.weight") &&
           mm_ops::load_f32_vec(lookup, {hp + ".pre_feedforward_layernorm.weight", gp + ".pre_feedforward_layernorm.weight"}, h, L.pre_feedforward_layernorm, err, hp + ".pre_feedforward_layernorm.weight") &&
           mm_ops::load_clippable(lookup, hp + ".mlp.gate_proj", gp + ".mlp.gate_proj", cfg.use_clipped_linears, L.gate_proj, err) &&
           mm_ops::load_clippable(lookup, hp + ".mlp.up_proj", gp + ".mlp.up_proj", cfg.use_clipped_linears, L.up_proj, err) &&
           mm_ops::load_clippable(lookup, hp + ".mlp.down_proj", gp + ".mlp.down_proj", cfg.use_clipped_linears, L.down_proj, err) &&
           mm_ops::load_f32_vec(lookup, {hp + ".post_feedforward_layernorm.weight", gp + ".post_feedforward_layernorm.weight"}, h, L.post_feedforward_layernorm, err, hp + ".post_feedforward_layernorm.weight");
  }

  [[nodiscard]] static size_t layer_weight_bytes(const Gemma4VisionLayerWeights& L) noexcept {
    size_t bytes = L.q_proj.weight.n_bytes + L.k_proj.weight.n_bytes +
                   L.v_proj.weight.n_bytes + L.o_proj.weight.n_bytes +
                   L.gate_proj.weight.n_bytes + L.up_proj.weight.n_bytes +
                   L.down_proj.weight.n_bytes;
    bytes += (L.input_layernorm.size() + L.q_norm.size() + L.k_norm.size() +
              L.post_attention_layernorm.size() + L.pre_feedforward_layernorm.size() +
              L.post_feedforward_layernorm.size()) * sizeof(float);
    return bytes;
  }

  [[nodiscard]] size_t top_level_weight_bytes() const noexcept {
    return input_proj.n_bytes + position_embedding_table.n_bytes + embed_vision_proj.n_bytes +
           (std_bias.size() + std_scale.size()) * sizeof(float);
  }

  [[nodiscard]] size_t total_weight_bytes() const noexcept {
    size_t total = top_level_weight_bytes();
    for (const auto& L : layers) total += layer_weight_bytes(L);
    return total;
  }

  void release_transient_weights() noexcept {
    input_proj = MmTensorView{};
    position_embedding_table = MmTensorView{};
    embed_vision_proj = MmTensorView{};
    std::vector<float>().swap(std_bias);
    std::vector<float>().swap(std_scale);
    std::vector<Gemma4VisionLayerWeights>().swap(layers);
  }

  [[nodiscard]] bool bind(const Gemma4ModelArchive& archive, std::string& err) {
    return bind(make_archive_lookup(archive), archive.arch().vision,
                archive.arch().hidden_size, err);
  }

  [[nodiscard]] bool bind(const TensorLookupFn& lookup,
                          const Gemma4VisionConfig& cfg,
                          int32_t text_dim,
                          std::string& err) {
    if (!bind_top_level(lookup, cfg, text_dim, err)) return false;
    layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
    for (int32_t i = 0; i < cfg.num_hidden_layers; ++i) {
      if (!bind_layer(lookup, cfg, i, layers[static_cast<size_t>(i)], err)) return false;
    }
    return true;
  }
};

struct VisionScratchArena {
  static constexpr uint32_t kTileQ = 64u;
  static constexpr uint32_t kTileK = 64u;

  std::vector<float> hidden;
  std::vector<float> residual;
  std::vector<float> norm_buf;
  std::vector<float> q_buf;
  std::vector<float> k_buf;
  std::vector<float> v_buf;
  std::vector<float> attn_out;
  std::vector<float> mlp_gate;
  std::vector<float> mlp_up;
  std::vector<float> mlp_act;
  std::vector<float> clamp_buf;
  std::vector<float> pos_row_tmp;
  std::vector<float> rope_cos;
  std::vector<float> rope_sin;
  std::vector<float> pooled;
  std::vector<float> pooled_normed;

  // Tiled online-softmax scratch (< 2 MB total; ~66 KB active for tile_q=64, tile_k=64).
  std::array<float, kTileQ * kTileK> score_tile{};
  std::array<float, kTileQ> row_m{};
  std::array<float, kTileQ> row_l{};
  std::vector<float> row_acc;  // kTileQ * head_dim

  [[nodiscard]] size_t attn_tile_scratch_bytes() const noexcept {
    return score_tile.size() * sizeof(float) +
           row_m.size() * sizeof(float) +
           row_l.size() * sizeof(float) +
           row_acc.capacity() * sizeof(float);
  }

  void release_scratch() noexcept {
    std::vector<float>().swap(hidden);
    std::vector<float>().swap(residual);
    std::vector<float>().swap(norm_buf);
    std::vector<float>().swap(q_buf);
    std::vector<float>().swap(k_buf);
    std::vector<float>().swap(v_buf);
    std::vector<float>().swap(attn_out);
    std::vector<float>().swap(mlp_gate);
    std::vector<float>().swap(mlp_up);
    std::vector<float>().swap(mlp_act);
    std::vector<float>().swap(clamp_buf);
    std::vector<float>().swap(pos_row_tmp);
    std::vector<float>().swap(rope_cos);
    std::vector<float>().swap(rope_sin);
    std::vector<float>().swap(pooled);
    std::vector<float>().swap(pooled_normed);
    std::vector<float>().swap(row_acc);
  }
};

class Gemma4VisionEncoder {
 public:
  explicit Gemma4VisionEncoder(const Gemma4VisionWeights* weights = nullptr) noexcept
      : weights_(weights) {}

  void set_weights(const Gemma4VisionWeights* weights) noexcept { weights_ = weights; }

  // Encodes preprocessed patches -> [num_soft_tokens, text_hidden_size] post-embed_vision.
  [[nodiscard]] bool encode(const PreprocessedImage& img,
                            std::vector<float>& out_embeds,
                            std::string& err,
                            VisionScratchArena* ext_scratch = nullptr) const {
    if (!weights_) {
      err = "Gemma4VisionEncoder: weights not bound";
      return false;
    }
    return encode_impl(
        *weights_,
        [this](int32_t li, Gemma4VisionLayerWeights& /*staged*/, const Gemma4VisionLayerWeights*& out_ptr, std::string& /*e*/) {
          out_ptr = &weights_->layers[static_cast<size_t>(li)];
          return true;
        },
        img, out_embeds, err, nullptr, ext_scratch);
  }

  // Layer-by-layer staged execution keeping peak transient weight residency <= ~20 MB
  // (plus top-level embedder) and evicting staged weights & scratch immediately after use.
  [[nodiscard]] static bool encode_staged(const Gemma4ModelArchive& archive,
                                          const PreprocessedImage& img,
                                          std::vector<float>& out_embeds,
                                          std::string& err,
                                          size_t* out_peak_weight_bytes = nullptr,
                                          VisionScratchArena* ext_scratch = nullptr,
                                          const std::function<bool()>& cancelled = {}) {
    return encode_staged(make_archive_lookup(archive), archive.arch().vision,
                         archive.arch().hidden_size, img, out_embeds, err,
                         out_peak_weight_bytes, ext_scratch, cancelled);
  }

  [[nodiscard]] static bool encode_staged(const TensorLookupFn& lookup,
                                          const Gemma4VisionConfig& cfg,
                                          int32_t text_dim,
                                          const PreprocessedImage& img,
                                          std::vector<float>& out_embeds,
                                          std::string& err,
                                          size_t* out_peak_weight_bytes = nullptr,
                                          VisionScratchArena* ext_scratch = nullptr,
                                          const std::function<bool()>& cancelled = {}) {
    Gemma4VisionWeights top_w;
    if (!top_w.bind_top_level(lookup, cfg, text_dim, err)) return false;
    VisionScratchArena local_scratch;
    VisionScratchArena* S_ptr = ext_scratch ? ext_scratch : &local_scratch;
    size_t peak_bytes = top_w.top_level_weight_bytes();
    const bool ok = encode_impl(
        top_w,
        [&](int32_t li, Gemma4VisionLayerWeights& staged, const Gemma4VisionLayerWeights*& out_ptr, std::string& e) {
          if (cancelled && cancelled()) {
            e = "cancelled while its media was read";
            return false;
          }
          staged = Gemma4VisionLayerWeights{};
          if (!Gemma4VisionWeights::bind_layer(lookup, cfg, li, staged, e)) return false;
          peak_bytes = std::max(peak_bytes, top_w.top_level_weight_bytes() +
                                            Gemma4VisionWeights::layer_weight_bytes(staged));
          out_ptr = &staged;
          return true;
        },
        img, out_embeds, err, &peak_bytes, S_ptr);
    top_w.release_transient_weights();
    S_ptr->release_scratch();
    if (out_peak_weight_bytes) *out_peak_weight_bytes = peak_bytes;
    return ok;
  }

 private:
  template <typename LayerFetchFn>
  [[nodiscard]] static bool encode_impl(const Gemma4VisionWeights& top_w,
                                        LayerFetchFn&& fetch_layer,
                                        const PreprocessedImage& img,
                                        std::vector<float>& out_embeds,
                                        std::string& err,
                                        size_t* /*peak_bytes*/,
                                        VisionScratchArena* ext_scratch) {
    const auto& cfg = top_w.config;
    const uint32_t n_patches = img.num_patches;
    const uint32_t patch_dim = static_cast<uint32_t>(cfg.patch_size * cfg.patch_size * 3);
    const uint32_t h = static_cast<uint32_t>(cfg.hidden_size);
    const uint32_t nh = static_cast<uint32_t>(cfg.num_attention_heads);
    const uint32_t nkv = static_cast<uint32_t>(cfg.num_key_value_heads);
    const uint32_t hd = static_cast<uint32_t>(cfg.head_dim);
    const uint32_t ffn = static_cast<uint32_t>(cfg.intermediate_size);
    const uint32_t k = static_cast<uint32_t>(cfg.pooling_kernel_size);
    const uint32_t k2 = k * k;

    if (n_patches == 0 || (n_patches % k2) != 0u ||
        img.patch_pixels.size() != static_cast<size_t>(n_patches) * patch_dim ||
        img.pos_x.size() != n_patches || img.pos_y.size() != n_patches) {
      err = "Gemma4VisionEncoder: invalid PreprocessedImage shape";
      return false;
    }
    if (nh * hd != h || nkv == 0 || (nh % nkv) != 0u || (hd % 4u) != 0u) {
      err = "Gemma4VisionEncoder: invalid attention head geometry";
      return false;
    }

    VisionScratchArena local_scratch;
    VisionScratchArena& S = ext_scratch ? *ext_scratch : local_scratch;

    std::vector<uint8_t> is_pad(n_patches, 0u);
    int32_t max_valid_x = -1;
    uint32_t valid_count = 0u;
    for (uint32_t p = 0; p < n_patches; ++p) {
      if (img.pos_x[p] < 0 || img.pos_y[p] < 0) {
        is_pad[p] = 1u;
      } else {
        if (img.pos_x[p] >= cfg.position_embedding_size ||
            img.pos_y[p] >= cfg.position_embedding_size) {
          err = "Gemma4VisionEncoder: patch position ID out of bounds";
          return false;
        }
        max_valid_x = std::max(max_valid_x, img.pos_x[p]);
        ++valid_count;
      }
    }
    if (valid_count == 0u || ((max_valid_x + 1) % static_cast<int32_t>(k)) != 0) {
      err = "Gemma4VisionEncoder: invalid valid patch grid for pooling";
      return false;
    }

    // 1. Patch embedder: 2 * (px - 0.5) -> input_proj [768, 768] + pos_table[0][x] + pos_table[1][y].
    S.hidden.resize(static_cast<size_t>(n_patches) * h);
    S.norm_buf.resize(static_cast<size_t>(n_patches) * patch_dim);
    for (size_t i = 0; i < static_cast<size_t>(n_patches) * patch_dim; ++i) {
      S.norm_buf[i] = 2.0f * (img.patch_pixels[i] - 0.5f);
    }
    mm_ops::linear_f32(top_w.input_proj, S.norm_buf.data(), n_patches, patch_dim, h, S.hidden.data());

    S.pos_row_tmp.resize(h);
    const size_t pos_table_stride = static_cast<size_t>(cfg.position_embedding_size);
    for (uint32_t p = 0; p < n_patches; ++p) {
      if (is_pad[p]) continue;
      float* dst = S.hidden.data() + static_cast<size_t>(p) * h;
      const size_t row_x = static_cast<size_t>(img.pos_x[p]);
      const size_t row_y = pos_table_stride + static_cast<size_t>(img.pos_y[p]);
      mm_ops::dequant_row_to_f32(top_w.position_embedding_table, row_x, h, S.pos_row_tmp.data());
      for (uint32_t d = 0; d < h; ++d) dst[d] += S.pos_row_tmp[d];
      mm_ops::dequant_row_to_f32(top_w.position_embedding_table, row_y, h, S.pos_row_tmp.data());
      for (uint32_t d = 0; d < h; ++d) dst[d] += S.pos_row_tmp[d];
    }

    // 2. Precompute 2D axial RoPE (H-H-W-W, theta=100.0, spatial_dim=hd/2=32).
    const uint32_t spatial_dim = hd / 2u;
    const uint32_t n_freqs = spatial_dim / 2u;
    std::vector<float> inv_freq(n_freqs);
    for (uint32_t j = 0; j < n_freqs; ++j) {
      inv_freq[j] = static_cast<float>(
          1.0 / std::pow(cfg.rope_theta, static_cast<double>(2u * j) / static_cast<double>(spatial_dim)));
    }
    S.rope_cos.resize(static_cast<size_t>(n_patches) * hd);
    S.rope_sin.resize(static_cast<size_t>(n_patches) * hd);
    for (uint32_t p = 0; p < n_patches; ++p) {
      const float px = static_cast<float>(std::max(0, img.pos_x[p]));
      const float py = static_cast<float>(std::max(0, img.pos_y[p]));
      float* cp = S.rope_cos.data() + static_cast<size_t>(p) * hd;
      float* sp = S.rope_sin.data() + static_cast<size_t>(p) * hd;
      for (uint32_t j = 0; j < n_freqs; ++j) {
        const float ax = px * inv_freq[j];
        const float ay = py * inv_freq[j];
        const float cx = std::cos(ax), sx = std::sin(ax);
        const float cy = std::cos(ay), sy = std::sin(ay);
        cp[j] = cx;
        cp[n_freqs + j] = cx;
        sp[j] = sx;
        sp[n_freqs + j] = sx;
        cp[spatial_dim + j] = cy;
        cp[spatial_dim + n_freqs + j] = cy;
        sp[spatial_dim + j] = sy;
        sp[spatial_dim + n_freqs + j] = sy;
      }
    }

    auto apply_2d_rope = [&](float* vec, uint32_t n_tok, uint32_t n_heads) {
      for (uint32_t p = 0; p < n_tok; ++p) {
        const float* cp = S.rope_cos.data() + static_cast<size_t>(p) * hd;
        const float* sp = S.rope_sin.data() + static_cast<size_t>(p) * hd;
        for (uint32_t head = 0; head < n_heads; ++head) {
          float* v = vec + (static_cast<size_t>(p) * n_heads + head) * hd;
          for (uint32_t dim_base : {0u, spatial_dim}) {
            for (uint32_t j = 0; j < n_freqs; ++j) {
              const float x0 = v[dim_base + j];
              const float x1 = v[dim_base + n_freqs + j];
              const float c0 = cp[dim_base + j];
              const float s0 = sp[dim_base + j];
              const float c1 = cp[dim_base + n_freqs + j];
              const float s1 = sp[dim_base + n_freqs + j];
              v[dim_base + j] = x0 * c0 - x1 * s0;
              v[dim_base + n_freqs + j] = x1 * c1 + x0 * s1;
            }
          }
        }
      }
    };

    const uint32_t kv_dim = nkv * hd;
    const uint32_t kv_groups = nh / nkv;
    S.residual.resize(static_cast<size_t>(n_patches) * h);
    S.norm_buf.resize(static_cast<size_t>(n_patches) * h);
    S.q_buf.resize(static_cast<size_t>(n_patches) * h);
    S.k_buf.resize(static_cast<size_t>(n_patches) * kv_dim);
    S.v_buf.resize(static_cast<size_t>(n_patches) * kv_dim);
    S.attn_out.resize(static_cast<size_t>(n_patches) * h);
    S.mlp_gate.resize(static_cast<size_t>(n_patches) * ffn);
    S.mlp_up.resize(static_cast<size_t>(n_patches) * ffn);
    S.mlp_act.resize(static_cast<size_t>(n_patches) * ffn);
    S.row_acc.resize(static_cast<size_t>(VisionScratchArena::kTileQ) * hd);

    // 3. 16 Vision Encoder Layers (fast GPU-resident path when CUDA hooks are active).
    bool gpu_layers_done = false;
    if (const auto* hooks = mm_ops::active_mm_gpu_hooks();
        hooks && hooks->vision_layers_fn && nh == nkv && hd <= 64u && n_patches >= 8u) {
      std::vector<Gemma4VisionLayerWeights> staged_layers(static_cast<size_t>(cfg.num_hidden_layers));
      std::vector<mm_ops::MmVisionLayerDesc> descs(static_cast<size_t>(cfg.num_hidden_layers));
      bool all_ok = true;
      auto pack_proj = [](const mm_ops::ClippableLinearWeights& cl, mm_ops::MmVisionProjDesc& out) -> bool {
        if (cl.weight.format != VellumQuantFormat::BF16 && cl.weight.format != VellumQuantFormat::F32) return false;
        out.w_data = cl.weight.data;
        out.w_bytes = cl.weight.n_bytes;
        out.is_bf16 = (cl.weight.format == VellumQuantFormat::BF16);
        out.in_min = cl.bounds.input_min;
        out.in_max = cl.bounds.input_max;
        out.out_min = cl.bounds.output_min;
        out.out_max = cl.bounds.output_max;
        return true;
      };
      for (int32_t li = 0; li < cfg.num_hidden_layers; ++li) {
        const Gemma4VisionLayerWeights* L_ptr = nullptr;
        if (!fetch_layer(li, staged_layers[static_cast<size_t>(li)], L_ptr, err) || !L_ptr) {
          return false;
        }
        const auto& L = *L_ptr;
        auto& d = descs[static_cast<size_t>(li)];
        d.in_ln = L.input_layernorm.data();
        d.q_norm = L.q_norm.data();
        d.k_norm = L.k_norm.data();
        d.post_attn_ln = L.post_attention_layernorm.data();
        d.pre_ffn_ln = L.pre_feedforward_layernorm.data();
        d.post_ffn_ln = L.post_feedforward_layernorm.data();
        if (!pack_proj(L.q_proj, d.q) || !pack_proj(L.k_proj, d.k) || !pack_proj(L.v_proj, d.v) ||
            !pack_proj(L.o_proj, d.o) || !pack_proj(L.gate_proj, d.gate) ||
            !pack_proj(L.up_proj, d.up) || !pack_proj(L.down_proj, d.down)) {
          all_ok = false;
          break;
        }
      }
      if (all_ok) {
        std::vector<int32_t> pos_xy(static_cast<size_t>(n_patches) * 2u);
        std::vector<uint32_t> vmask(n_patches);
        for (uint32_t p = 0; p < n_patches; ++p) {
          pos_xy[static_cast<size_t>(p) * 2u + 0u] = std::max(0, img.pos_x[p]);
          pos_xy[static_cast<size_t>(p) * 2u + 1u] = std::max(0, img.pos_y[p]);
          vmask[p] = is_pad[p] ? 0u : 1u;
        }
        gpu_layers_done = hooks->vision_layers_fn(
            hooks->ctx, S.hidden.data(), pos_xy.data(), vmask.data(),
            n_patches, h, nh, hd, ffn, cfg.rms_norm_eps,
            static_cast<float>(cfg.rope_theta), cfg.use_clipped_linears,
            descs.data(), static_cast<uint32_t>(descs.size()));
      }
    }

    Gemma4VisionLayerWeights staged_layer;
    for (int32_t li = 0; !gpu_layers_done && li < cfg.num_hidden_layers; ++li) {
      const Gemma4VisionLayerWeights* L_ptr = nullptr;
      if (!fetch_layer(li, staged_layer, L_ptr, err) || !L_ptr) return false;
      const auto& L = *L_ptr;
      std::copy(S.hidden.begin(), S.hidden.end(), S.residual.begin());
      mm_ops::rms_norm_f32(S.hidden.data(), n_patches, h, cfg.rms_norm_eps,
                           L.input_layernorm.data(), S.norm_buf.data());

      L.q_proj.forward(S.norm_buf.data(), n_patches, h, h, S.q_buf.data(), S.clamp_buf, cfg.use_clipped_linears);
      L.k_proj.forward(S.norm_buf.data(), n_patches, h, kv_dim, S.k_buf.data(), S.clamp_buf, cfg.use_clipped_linears);
      L.v_proj.forward(S.norm_buf.data(), n_patches, h, kv_dim, S.v_buf.data(), S.clamp_buf, cfg.use_clipped_linears);

      mm_ops::rms_norm_f32(S.q_buf.data(), static_cast<size_t>(n_patches) * nh, hd,
                           cfg.rms_norm_eps, L.q_norm.data(), S.q_buf.data());
      mm_ops::rms_norm_f32(S.k_buf.data(), static_cast<size_t>(n_patches) * nkv, hd,
                           cfg.rms_norm_eps, L.k_norm.data(), S.k_buf.data());
      mm_ops::rms_norm_f32(S.v_buf.data(), static_cast<size_t>(n_patches) * nkv, hd,
                           cfg.rms_norm_eps, nullptr, S.v_buf.data());  // unscaled v_norm

      apply_2d_rope(S.q_buf.data(), n_patches, nh);
      apply_2d_rope(S.k_buf.data(), n_patches, nkv);

      // Multi-threaded tiled online-softmax attention (tile_q=64, tile_k=64), scaling = 1.0f.
      std::fill(S.attn_out.begin(), S.attn_out.end(), 0.0f);
      const uint32_t n_q_tiles = (n_patches + VisionScratchArena::kTileQ - 1u) / VisionScratchArena::kTileQ;
      const uint32_t n_k_tiles = (n_patches + VisionScratchArena::kTileK - 1u) / VisionScratchArena::kTileK;
      std::vector<uint8_t> q_tile_valid(n_q_tiles, 0u);
      std::vector<uint8_t> k_tile_valid(n_k_tiles, 0u);
      for (uint32_t qt = 0u; qt < n_q_tiles; ++qt) {
        const uint32_t qs = qt * VisionScratchArena::kTileQ;
        const uint32_t ql = std::min(VisionScratchArena::kTileQ, n_patches - qs);
        for (uint32_t qi = 0u; qi < ql; ++qi) {
          if (!is_pad[qs + qi]) {
            q_tile_valid[qt] = 1u;
            break;
          }
        }
      }
      for (uint32_t kt = 0u; kt < n_k_tiles; ++kt) {
        const uint32_t ks = kt * VisionScratchArena::kTileK;
        const uint32_t kl = std::min(VisionScratchArena::kTileK, n_patches - ks);
        for (uint32_t ki = 0u; ki < kl; ++ki) {
          if (!is_pad[ks + ki]) {
            k_tile_valid[kt] = 1u;
            break;
          }
        }
      }

      auto run_attn_head_range = [&](uint32_t h_begin, uint32_t h_end,
                                     std::array<float, VisionScratchArena::kTileQ * VisionScratchArena::kTileK>& score_tile,
                                     std::array<float, VisionScratchArena::kTileQ>& row_m,
                                     std::array<float, VisionScratchArena::kTileQ>& row_l,
                                     std::vector<float>& row_acc) noexcept {
        row_acc.resize(static_cast<size_t>(VisionScratchArena::kTileQ) * hd);
        for (uint32_t head = h_begin; head < h_end; ++head) {
          const uint32_t kv_head = head / kv_groups;
          for (uint32_t qt = 0u; qt < n_q_tiles; ++qt) {
            if (!q_tile_valid[qt]) continue;
            const uint32_t q_start = qt * VisionScratchArena::kTileQ;
            const uint32_t q_len = std::min(VisionScratchArena::kTileQ, n_patches - q_start);
            row_m.fill(-std::numeric_limits<float>::infinity());
            row_l.fill(0.0f);
            std::fill(row_acc.begin(), row_acc.begin() + static_cast<size_t>(q_len) * hd, 0.0f);

            for (uint32_t kt = 0u; kt < n_k_tiles; ++kt) {
              if (!k_tile_valid[kt]) continue;
              const uint32_t k_start = kt * VisionScratchArena::kTileK;
              const uint32_t k_len = std::min(VisionScratchArena::kTileK, n_patches - k_start);

              for (uint32_t qi = 0; qi < q_len; ++qi) {
                const uint32_t q_idx = q_start + qi;
                if (is_pad[q_idx]) continue;
                const float* qv = S.q_buf.data() + (static_cast<size_t>(q_idx) * nh + head) * hd;
                float* s_row = score_tile.data() + qi * VisionScratchArena::kTileK;

                float tile_max = -std::numeric_limits<float>::infinity();
                for (uint32_t ki = 0; ki < k_len; ++ki) {
                  const uint32_t k_idx = k_start + ki;
                  if (is_pad[k_idx]) {
                    s_row[ki] = -std::numeric_limits<float>::infinity();
                    continue;
                  }
                  const float* kv = S.k_buf.data() + (static_cast<size_t>(k_idx) * nkv + kv_head) * hd;
                  const float dot = mm_ops::dot_f32_simd(qv, kv, hd);
                  s_row[ki] = dot;
                  if (dot > tile_max) tile_max = dot;
                }
                if (!std::isfinite(tile_max)) continue;

                const float old_m = row_m[qi];
                const float new_m = std::max(old_m, tile_max);
                const float alpha = std::isfinite(old_m) ? std::exp(old_m - new_m) : 0.0f;
                float* acc = row_acc.data() + static_cast<size_t>(qi) * hd;
                if (alpha != 1.0f) {
                  for (uint32_t d = 0; d < hd; ++d) acc[d] *= alpha;
                }
                float tile_l = 0.0f;
                for (uint32_t ki = 0; ki < k_len; ++ki) {
                  const float s = s_row[ki];
                  if (!std::isfinite(s)) continue;
                  const float w = std::exp(s - new_m);
                  tile_l += w;
                  const uint32_t k_idx = k_start + ki;
                  const float* vv = S.v_buf.data() + (static_cast<size_t>(k_idx) * nkv + kv_head) * hd;
                  mm_ops::axpy_f32_simd(acc, vv, w, hd);
                }
                row_l[qi] = row_l[qi] * alpha + tile_l;
                row_m[qi] = new_m;
              }
            }

            for (uint32_t qi = 0; qi < q_len; ++qi) {
              const uint32_t q_idx = q_start + qi;
              if (is_pad[q_idx] || row_l[qi] <= 0.0f) continue;
              const float inv_l = 1.0f / row_l[qi];
              const float* acc = row_acc.data() + static_cast<size_t>(qi) * hd;
              float* out_head = S.attn_out.data() + (static_cast<size_t>(q_idx) * nh + head) * hd;
              for (uint32_t d = 0; d < hd; ++d) out_head[d] = acc[d] * inv_l;
            }
          }
        }
      };

      bool gpu_attn_done = false;
      if (const auto* hooks = mm_ops::active_mm_gpu_hooks();
          hooks && hooks->vision_attn_fn && n_patches >= 32u && nh == nkv && hd <= 64u) {
        std::vector<uint32_t> vmask(n_patches);
        for (uint32_t p = 0; p < n_patches; ++p) vmask[p] = is_pad[p] ? 0u : 1u;
        gpu_attn_done = hooks->vision_attn_fn(
            hooks->ctx, S.q_buf.data(), S.k_buf.data(), S.v_buf.data(),
            vmask.data(), S.attn_out.data(), n_patches, nh, hd, 1.0f);
      }
      {  // the threads go back before the products below ask for theirs
        const mm_ops::HostThreads::Share share(
            !gpu_attn_done && n_patches >= 128u ? std::min<size_t>(nh, 16u) : 1u);
        const uint32_t attn_threads = static_cast<uint32_t>(share.threads());
        if (gpu_attn_done) {
          // Executed on GPU via gemma4_vision_attn_tiled_f32.
        } else if (attn_threads <= 1u) {
          run_attn_head_range(0u, nh, S.score_tile, S.row_m, S.row_l, S.row_acc);
        } else {
          std::vector<std::thread> attn_pool;
          attn_pool.reserve(attn_threads - 1u);
          const uint32_t h_chunk = (nh + attn_threads - 1u) / attn_threads;
          for (uint32_t tid = 1u; tid < attn_threads; ++tid) {
            const uint32_t hb = tid * h_chunk;
            if (hb >= nh) break;
            const uint32_t he = std::min(nh, hb + h_chunk);
            attn_pool.emplace_back([&, hb, he]() noexcept {
              std::array<float, VisionScratchArena::kTileQ * VisionScratchArena::kTileK> t_score{};
              std::array<float, VisionScratchArena::kTileQ> t_m{};
              std::array<float, VisionScratchArena::kTileQ> t_l{};
              std::vector<float> t_acc;
              run_attn_head_range(hb, he, t_score, t_m, t_l, t_acc);
            });
          }
          run_attn_head_range(0u, std::min(nh, h_chunk), S.score_tile, S.row_m, S.row_l, S.row_acc);
          for (auto& th : attn_pool) th.join();
        }
      }

      L.o_proj.forward(S.attn_out.data(), n_patches, h, h, S.norm_buf.data(), S.clamp_buf, cfg.use_clipped_linears);
      mm_ops::rms_norm_f32(S.norm_buf.data(), n_patches, h, cfg.rms_norm_eps,
                           L.post_attention_layernorm.data(), S.norm_buf.data());
      for (size_t i = 0; i < static_cast<size_t>(n_patches) * h; ++i) {
        S.hidden[i] = S.residual[i] + S.norm_buf[i];
      }

      // MLP block.
      std::copy(S.hidden.begin(), S.hidden.end(), S.residual.begin());
      mm_ops::rms_norm_f32(S.hidden.data(), n_patches, h, cfg.rms_norm_eps,
                           L.pre_feedforward_layernorm.data(), S.norm_buf.data());
      L.gate_proj.forward(S.norm_buf.data(), n_patches, h, ffn, S.mlp_gate.data(), S.clamp_buf, cfg.use_clipped_linears);
      L.up_proj.forward(S.norm_buf.data(), n_patches, h, ffn, S.mlp_up.data(), S.clamp_buf, cfg.use_clipped_linears);
      for (size_t i = 0; i < static_cast<size_t>(n_patches) * ffn; ++i) {
        S.mlp_act[i] = mm_ops::gelu_pytorch_tanh(S.mlp_gate[i]) * S.mlp_up[i];
      }
      L.down_proj.forward(S.mlp_act.data(), n_patches, ffn, h, S.norm_buf.data(), S.clamp_buf, cfg.use_clipped_linears);
      mm_ops::rms_norm_f32(S.norm_buf.data(), n_patches, h, cfg.rms_norm_eps,
                           L.post_feedforward_layernorm.data(), S.norm_buf.data());
      for (size_t i = 0; i < static_cast<size_t>(n_patches) * h; ++i) {
        S.hidden[i] = S.residual[i] + S.norm_buf[i];
      }
    }

    // 4. Gemma4VisionPooler: mask padding -> k=3 spatial average -> sqrt(768) scale -> strip pad.
    const uint32_t output_length = n_patches / k2;
    const uint32_t grid_w = static_cast<uint32_t>(max_valid_x + 1) / k;
    S.pooled.assign(static_cast<size_t>(output_length) * h, 0.0f);
    std::vector<uint8_t> pool_valid(output_length, 0u);
    const float inv_k2 = 1.0f / static_cast<float>(k2);

    for (uint32_t p = 0; p < n_patches; ++p) {
      if (is_pad[p]) continue;
      const uint32_t kx = static_cast<uint32_t>(img.pos_x[p]) / k;
      const uint32_t ky = static_cast<uint32_t>(img.pos_y[p]) / k;
      const uint32_t kidx = kx + grid_w * ky;
      if (kidx >= output_length) {
        err = "Gemma4VisionPooler: kernel index exceeds output_length";
        return false;
      }
      pool_valid[kidx] = 1u;
      const float* src = S.hidden.data() + static_cast<size_t>(p) * h;
      float* dst = S.pooled.data() + static_cast<size_t>(kidx) * h;
      for (uint32_t d = 0; d < h; ++d) {
        dst[d] += src[d] * inv_k2;
      }
    }

    const float root_h = std::sqrt(static_cast<float>(h));
    uint32_t n_soft = 0u;
    for (uint32_t oi = 0; oi < output_length; ++oi) {
      if (!pool_valid[oi]) continue;
      const float* src = S.pooled.data() + static_cast<size_t>(oi) * h;
      float* dst = S.pooled.data() + static_cast<size_t>(n_soft) * h;
      for (uint32_t d = 0; d < h; ++d) {
        float v = src[d] * root_h;
        if (cfg.standardize) {
          v = (v - top_w.std_bias[d]) * top_w.std_scale[d];
        }
        dst[d] = v;
      }
      ++n_soft;
    }

    // 5. embed_vision: unscaled RMSNorm(eps=1e-6) -> embedding_projection [text_hidden_size, 768].
    const uint32_t out_dim = static_cast<uint32_t>(top_w.text_hidden_size);
    S.pooled_normed.resize(static_cast<size_t>(n_soft) * h);
    mm_ops::rms_norm_f32(S.pooled.data(), n_soft, h, cfg.rms_norm_eps, nullptr, S.pooled_normed.data());
    out_embeds.resize(static_cast<size_t>(n_soft) * out_dim);
    mm_ops::linear_f32(top_w.embed_vision_proj, S.pooled_normed.data(),
                       n_soft, h, out_dim, out_embeds.data());
    return true;
  }

  const Gemma4VisionWeights* weights_{nullptr};
};

}  // namespace kps::keel::gemma4
