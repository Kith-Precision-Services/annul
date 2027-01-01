// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave FITQ2 Packer & Multi-BPW Sweep Core.
//
// Composes directly on top of `dory2_fitq2_codec.hpp`, `dory2_natural_forms_fitq2.hpp`,
// `biweave_qwen4_vision_engine.hpp`, `biweave_qwen3_audio_engine.hpp`, and
// `ast_audio_tagger.hpp` — zero duplicated FITQ2 codec math, zero PyTorch.
//
// Supports all 3 Biweave encoder architectures:
//   - `qwen4_vit`: Qwen4-35B-A3B ViT trunk (27 blocks, H=1152, F=4304 -> K_pad=4352,
//                  0.0-ULP exact gelu_pytorch_tanh(0)==0 padding, pre-split Q/K/V
//                  sharing one per-layer SUH seed, real activation Hessians).
//   - `qwen3_aut`: Qwen3-ASR-1.7B AuT trunk (24 layers, H=1024, F=4096, pinned
//                  conv_out [1024, 7680] at Q8_0 or T5P5 floor via Block-128 LDLQ,
//                  optional native proj1/proj2, real activation Hessians).
//   - `ast`:       Audio Spectrogram Transformer (12 layers, H=768, F=3072, exact
//                  16.0x cls/dist, 1.0x active patch, 0.05x padded tail Hessian
//                  token weighting, speech/top-5/prob-delta parity metrics).
//
// Pipeline:
//   1. Real activation Hessian accumulation (full cols x cols for cols <= 4352,
//      Block-128 for conv_out cols > 4352).
//   2. Cut-1 end-to-end output perturbation probe -> per-matrix sensitivity_overrides.
//   3. Multi-tier quantization bank + budget allocation + 1D CA iso-budget relaxation
//      (rec_start = 0, rec_end = 0).
//   4. Sequential Layer 0 -> L-1 Self-Calibrating (SC) student-activation drift healing
//      (Block-128 ridge Cholesky with monotone calibration safety guard).
//   5. Multi-BPW sweep evaluation on unseen holdout clips + GGUF v3 streaming output
//      + JSON sensitivity bank export + GGUF round-trip verifier.

#pragma once

#include "kps/keel/ast_audio_tagger.hpp"
#include "kps/keel/biweave_qwen3_audio_engine.hpp"
#include "kps/keel/biweave_qwen4_vision_engine.hpp"
#include "kps/keel/dory2_fitq2_codec.hpp"
#include "kps/keel/dory2_natural_forms_fitq2.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

namespace kps::keel::biweave_fitq2 {

using dory2_fitq2::Dory2BankMetric;
using dory2_fitq2::Dory2MatFormat;
using dory2_fitq2::Fitq2Code;
using dory2_fitq2::Fitq2Header;
using dory2_fitq2::Fitq2QuantOptions;
using dory2_fitq2::Fitq2QuantResult;
using dory2_fitq2::GgufKv;
using dory2_fitq2::GgufParsedFile;
using dory2_fitq2::GgufStreamingWriter;
using dory2_fitq2::GgufTensorSpec;
using dory2_natural_forms::CaMatrixSlot;
using dory2_natural_forms::CaRelaxOptions;
using dory2_natural_forms::CaRelaxReport;

// ============================================================================
// 1. Architecture Enums, Options & Result Structs
// ============================================================================

enum class BiweaveArch : std::uint8_t {
  Qwen4Vit = 0,
  Qwen3Aut = 1,
  Ast = 2,
};

[[nodiscard]] inline const char* biweave_arch_name(BiweaveArch a) noexcept {
  switch (a) {
    case BiweaveArch::Qwen4Vit: return "qwen4_vit";
    case BiweaveArch::Qwen3Aut: return "qwen3_aut";
    case BiweaveArch::Ast: return "ast";
  }
  return "unknown";
}

[[nodiscard]] inline const char* biweave_gguf_arch_name(BiweaveArch a) noexcept {
  switch (a) {
    case BiweaveArch::Qwen4Vit: return "biweave_qwen4_vit";
    case BiweaveArch::Qwen3Aut: return "biweave_qwen3_aut";
    case BiweaveArch::Ast: return "biweave_ast";
  }
  return "biweave_unknown";
}

[[nodiscard]] inline std::optional<BiweaveArch> biweave_arch_from_name(std::string_view s) {
  if (s == "qwen4_vit" || s == "vit") return BiweaveArch::Qwen4Vit;
  if (s == "qwen3_aut" || s == "aut") return BiweaveArch::Qwen3Aut;
  if (s == "ast") return BiweaveArch::Ast;
  return std::nullopt;
}

struct BiweavePackOptions {
  BiweaveArch arch = BiweaveArch::Qwen4Vit;
  std::filesystem::path model_path;
  std::filesystem::path calib_dir;
  std::vector<std::string> targets = {"q8_0", "t5p5", "4.25", "3.50", "3.03"};
  std::filesystem::path out_gguf;
  std::filesystem::path out_dir;
  std::filesystem::path dump_bank_json;
  std::uint32_t beam_width = 64u;
  double sc_damp = 0.02;
  bool enable_sc_heal = true;
  bool enable_ca_relax = true;
  double ca_valley_floor_bpw = 3.25;
  Dory2MatFormat min_tier = Dory2MatFormat::Fitq2T2;          // global floor (e.g. t3p5 skips slow CPU SyAv)
  Dory2MatFormat conv_out_floor = Dory2MatFormat::Fitq2T5p5;  // T5p5 or Q8_0
  bool include_native_proj = false;  // qwen3_aut: false ignores dead proj1/proj2 to match 393-tensor contract
  std::int32_t calib_clips = 0;      // 0 = auto per arch
  std::int32_t holdout_clips = 0;    // 0 = auto per arch
  std::int64_t calib_max_pixels = 65536;
  std::int32_t num_threads = 0;      // 0 = hardware_concurrency
  bool emit_csv = false;
  bool verify_gguf = true;
  std::vector<double> damp_candidates = {1e-3, 1e-2, 5e-2};
};

struct MatrixBankEntry {
  std::string name;
  std::int32_t layer = -1;
  std::uint32_t rows = 0u;
  std::uint32_t cols = 0u;
  std::uint64_t suh_seed = 0u;
  bool use_blk128_ldlq = false;
  Dory2MatFormat min_format = Dory2MatFormat::Fitq2T2;
  double cut1_delta_mse = 0.0;
  double sensitivity = 1.0;
  std::map<Dory2MatFormat, Dory2BankMetric> tiers;
  std::map<Dory2MatFormat, std::vector<std::uint8_t>> blobs;
};

struct TargetSweepRow {
  std::string target;
  double effective_bpw = 0.0;
  double size_mib = 0.0;
  double mean_cos = 0.0;
  double p01_cos = 0.0;
  double max_norm_drift = 0.0;
  bool has_ast_metrics = false;
  double ast_speech_parity = 0.0;
  double ast_top5_recall = 0.0;
  double ast_max_prob_delta = 0.0;
  double elapsed_s = 0.0;
  std::size_t sc_healed_accepted = 0u;
  std::size_t sc_healed_total = 0u;
  CaRelaxReport ca_report{};
  std::map<std::string, Dory2MatFormat> assigned_formats;
  std::filesystem::path written_gguf;
};

struct SweepReport {
  BiweaveArch arch = BiweaveArch::Qwen4Vit;
  std::int32_t num_layers = 0;
  std::int32_t hidden_size = 0;
  std::int32_t intermediate_size = 0;
  std::int32_t intermediate_size_padded = 0;
  std::vector<MatrixBankEntry> bank;
  std::vector<TargetSweepRow> rows;
};

// ============================================================================
// 2. Threading, BLAS & Fast Linear Algebra Primitives
// ============================================================================

namespace detail {

[[nodiscard]] inline std::size_t resolve_threads(std::int32_t req) noexcept {
  const std::size_t hw = std::max<std::size_t>(1u, std::thread::hardware_concurrency());
  if (req <= 0) return hw;
  return std::max<std::size_t>(1u, static_cast<std::size_t>(req));
}

template <typename Fn>
inline void parallel_for_dynamic(std::size_t count, std::size_t n_threads, Fn&& fn) {
  if (count == 0u) return;
  const std::size_t nt = std::min(count, std::max<std::size_t>(1u, n_threads));
  if (nt <= 1u) {
    for (std::size_t i = 0u; i < count; ++i) fn(i);
    return;
  }
  std::atomic<std::size_t> next{0u};
  std::vector<std::thread> pool;
  pool.reserve(nt);
  for (std::size_t t = 0u; t < nt; ++t) {
    pool.emplace_back([&]() {
      while (true) {
        const std::size_t idx = next.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= count) break;
        fn(idx);
      }
    });
  }
  for (auto& th : pool) th.join();
}

// Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] (bias nullable)
inline void linear_nt_f32(const float* x, const float* w, const float* bias,
                          std::size_t M, std::size_t N, std::size_t K,
                          float* y, std::size_t n_threads = 1u) noexcept {
  if (M == 0u || N == 0u) return;
#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
  (void)n_threads;
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
              static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
              1.0f, x, static_cast<int>(K), w, static_cast<int>(K),
              0.0f, y, static_cast<int>(N));
  if (bias != nullptr) {
    for (std::size_t m = 0u; m < M; ++m) {
      float* ym = y + m * N;
      for (std::size_t n = 0u; n < N; ++n) ym[n] += bias[n];
    }
  }
#else
  const std::size_t nt = (M * N * K < 262144u) ? 1u : std::max<std::size_t>(1u, n_threads);
  parallel_for_dynamic(M, nt, [&](std::size_t m) {
    const float* xm = x + m * K;
    float* ym = y + m * N;
    for (std::size_t n = 0u; n < N; ++n) {
      const float* wn = w + n * K;
      float acc = (bias != nullptr) ? bias[n] : 0.0f;
      std::size_t k = 0u;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      for (; k + 4u <= K; k += 4u) {
        a0 += xm[k] * wn[k];
        a1 += xm[k + 1u] * wn[k + 1u];
        a2 += xm[k + 2u] * wn[k + 2u];
        a3 += xm[k + 3u] * wn[k + 3u];
      }
      acc += (a0 + a1) + (a2 + a3);
      for (; k < K; ++k) acc += xm[k] * wn[k];
      ym[n] = acc;
    }
  });
#endif
}

// Accumulates H[K, K] += X[M, K]^T @ diag(w) @ X[M, K] (exact symmetric F64).
inline void accumulate_hessian_full(const float* x, std::size_t M, std::size_t K,
                                    const float* token_weights, double* H,
                                    std::size_t n_threads = 1u) {
  if (M == 0u || K == 0u) return;
  std::vector<double> xd(M * K);
  for (std::size_t m = 0u; m < M; ++m) {
    const double sw = (token_weights != nullptr)
                          ? std::sqrt(std::max(0.0, static_cast<double>(token_weights[m])))
                          : 1.0;
    const float* src = x + m * K;
    double* dst = xd.data() + m * K;
    for (std::size_t k = 0u; k < K; ++k) dst[k] = static_cast<double>(src[k]) * sw;
  }
#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
  (void)n_threads;
  cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans,
              static_cast<int>(K), static_cast<int>(M),
              1.0, xd.data(), static_cast<int>(K),
              1.0, H, static_cast<int>(K));
  for (std::size_t i = 0u; i < K; ++i) {
    for (std::size_t j = i + 1u; j < K; ++j) H[j * K + i] = H[i * K + j];
  }
#else
  parallel_for_dynamic(K, n_threads, [&](std::size_t i) {
    double* hrow = H + i * K;
    for (std::size_t m = 0u; m < M; ++m) {
      const double* xrow = xd.data() + m * K;
      const double xi = xrow[i];
      if (xi == 0.0) continue;
      for (std::size_t j = i; j < K; ++j) hrow[j] += xi * xrow[j];
    }
  });
  for (std::size_t i = 0u; i < K; ++i) {
    for (std::size_t j = i + 1u; j < K; ++j) H[j * K + i] = H[i * K + j];
  }
#endif
}

// Accumulates Block-128 Hessian H_blk[n_blk, 128, 128] += X_b^T @ diag(w) @ X_b.
inline void accumulate_hessian_blk128(const float* x, std::size_t M, std::size_t K,
                                      const float* token_weights, double* H_blk,
                                      std::size_t n_threads = 1u) {
  if (M == 0u || K == 0u || (K % 128u) != 0u) return;
  const std::size_t n_blk = K / 128u;
  auto do_block = [&](std::size_t b) {
    const std::size_t c0 = b * 128u;
    std::vector<double> xb(M * 128u);
    for (std::size_t m = 0u; m < M; ++m) {
      const double sw = (token_weights != nullptr)
                            ? std::sqrt(std::max(0.0, static_cast<double>(token_weights[m])))
                            : 1.0;
      const float* src = x + m * K + c0;
      double* dst = xb.data() + m * 128u;
      for (std::size_t c = 0u; c < 128u; ++c) dst[c] = static_cast<double>(src[c]) * sw;
    }
    double* hb = H_blk + b * 128u * 128u;
#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
    cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans,
                128, static_cast<int>(M),
                1.0, xb.data(), 128,
                1.0, hb, 128);
    for (std::size_t i = 0u; i < 128u; ++i) {
      for (std::size_t j = i + 1u; j < 128u; ++j) hb[j * 128u + i] = hb[i * 128u + j];
    }
#else
    for (std::size_t m = 0u; m < M; ++m) {
      const double* xr = xb.data() + m * 128u;
      for (std::size_t i = 0u; i < 128u; ++i) {
        const double xi = xr[i];
        if (xi == 0.0) continue;
        double* hr = hb + i * 128u;
        for (std::size_t j = i; j < 128u; ++j) hr[j] += xi * xr[j];
      }
    }
    for (std::size_t i = 0u; i < 128u; ++i) {
      for (std::size_t j = i + 1u; j < 128u; ++j) hb[j * 128u + i] = hb[i * 128u + j];
    }
#endif
  };
  parallel_for_dynamic(n_blk, n_threads, do_block);
}

// Accumulates Block-128 SC stats:
//   C_tx[b] += X_tea_b^T @ diag(w) @ X_stu_b
//   H_stu[b] += X_stu_b^T @ diag(w) @ X_stu_b
inline void accumulate_sc_stats_blk128(const float* x_tea, const float* x_stu,
                                       std::size_t M, std::size_t K,
                                       const float* token_weights,
                                       double* C_tx_blk, double* H_stu_blk,
                                       std::size_t n_threads = 1u) {
  if (M == 0u || K == 0u || (K % 128u) != 0u) return;
  const std::size_t n_blk = K / 128u;
  parallel_for_dynamic(n_blk, n_threads, [&](std::size_t b) {
    const std::size_t c0 = b * 128u;
    std::vector<double> xt(M * 128u);
    std::vector<double> xs(M * 128u);
    for (std::size_t m = 0u; m < M; ++m) {
      const double sw = (token_weights != nullptr)
                            ? std::sqrt(std::max(0.0, static_cast<double>(token_weights[m])))
                            : 1.0;
      const float* st = x_tea + m * K + c0;
      const float* ss = x_stu + m * K + c0;
      double* dt = xt.data() + m * 128u;
      double* ds = xs.data() + m * 128u;
      for (std::size_t c = 0u; c < 128u; ++c) {
        dt[c] = static_cast<double>(st[c]) * sw;
        ds[c] = static_cast<double>(ss[c]) * sw;
      }
    }
    double* cb = C_tx_blk + b * 128u * 128u;
    double* hb = H_stu_blk + b * 128u * 128u;
#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                128, 128, static_cast<int>(M),
                1.0, xt.data(), 128, xs.data(), 128,
                1.0, cb, 128);
    cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans,
                128, static_cast<int>(M),
                1.0, xs.data(), 128,
                1.0, hb, 128);
    for (std::size_t i = 0u; i < 128u; ++i) {
      for (std::size_t j = i + 1u; j < 128u; ++j) hb[j * 128u + i] = hb[i * 128u + j];
    }
#else
    for (std::size_t m = 0u; m < M; ++m) {
      const double* rt = xt.data() + m * 128u;
      const double* rs = xs.data() + m * 128u;
      for (std::size_t i = 0u; i < 128u; ++i) {
        const double ti = rt[i];
        const double si = rs[i];
        double* cr = cb + i * 128u;
        double* hr = hb + i * 128u;
        for (std::size_t j = 0u; j < 128u; ++j) cr[j] += ti * rs[j];
        for (std::size_t j = i; j < 128u; ++j) hr[j] += si * rs[j];
      }
    }
    for (std::size_t i = 0u; i < 128u; ++i) {
      for (std::size_t j = i + 1u; j < 128u; ++j) hb[j * 128u + i] = hb[i * 128u + j];
    }
#endif
  });
}

inline void layer_norm_f32(const float* x, const float* w, const float* b,
                           std::size_t rows, std::size_t dim, float eps,
                           float* out) noexcept {
  for (std::size_t r = 0u; r < rows; ++r) {
    const float* xr = x + r * dim;
    float* yr = out + r * dim;
    double sum = 0.0;
    for (std::size_t d = 0u; d < dim; ++d) sum += static_cast<double>(xr[d]);
    const double mean = sum / static_cast<double>(dim);
    double var = 0.0;
    for (std::size_t d = 0u; d < dim; ++d) {
      const double diff = static_cast<double>(xr[d]) - mean;
      var += diff * diff;
    }
    const double inv_std = 1.0 / std::sqrt(var / static_cast<double>(dim) + static_cast<double>(eps));
    for (std::size_t d = 0u; d < dim; ++d) {
      const double norm = (static_cast<double>(xr[d]) - mean) * inv_std;
      yr[d] = static_cast<float>(norm * static_cast<double>(w[d]) + static_cast<double>(b[d]));
    }
  }
}

// Segmented bidirectional multi-head SDPA over cu_seqlens segments (defined once, composed everywhere).
inline void segmented_sdpa_f32(const float* q_buf, const float* k_buf, const float* v_buf,
                               const std::vector<std::int32_t>& cu_seqlens,
                               std::size_t S, std::size_t D, std::size_t H, std::size_t HD,
                               float* ctx_buf) {
  std::fill(ctx_buf, ctx_buf + S * D, 0.0f);
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  for (std::size_t seg = 1u; seg < cu_seqlens.size(); ++seg) {
    const std::size_t s0 = static_cast<std::size_t>(cu_seqlens[seg - 1u]);
    const std::size_t s1 = static_cast<std::size_t>(cu_seqlens[seg]);
    const std::size_t Ls = s1 - s0;
    std::vector<float> scores(Ls * Ls);
    for (std::size_t h = 0u; h < H; ++h) {
      const float* qh = q_buf + s0 * D + h * HD;
      const float* kh = k_buf + s0 * D + h * HD;
      const float* vh = v_buf + s0 * D + h * HD;
      float* ch = ctx_buf + s0 * D + h * HD;
#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                  static_cast<int>(Ls), static_cast<int>(Ls), static_cast<int>(HD),
                  scale, qh, static_cast<int>(D), kh, static_cast<int>(D),
                  0.0f, scores.data(), static_cast<int>(Ls));
      ast::detail::softmax_rows_inplace(scores.data(), Ls, Ls);
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                  static_cast<int>(Ls), static_cast<int>(HD), static_cast<int>(Ls),
                  1.0f, scores.data(), static_cast<int>(Ls), vh, static_cast<int>(D),
                  0.0f, ch, static_cast<int>(D));
#else
      for (std::size_t qi = 0u; qi < Ls; ++qi) {
        const float* qr = qh + qi * D;
        float* sr = scores.data() + qi * Ls;
        for (std::size_t ki = 0u; ki < Ls; ++ki) {
          const float* kr = kh + ki * D;
          float dot = 0.0f;
          for (std::size_t d = 0u; d < HD; ++d) dot += qr[d] * kr[d];
          sr[ki] = dot * scale;
        }
      }
      ast::detail::softmax_rows_inplace(scores.data(), Ls, Ls);
      for (std::size_t qi = 0u; qi < Ls; ++qi) {
        const float* sr = scores.data() + qi * Ls;
        float* cr = ch + qi * D;
        std::fill(cr, cr + HD, 0.0f);
        for (std::size_t ki = 0u; ki < Ls; ++ki) {
          const float w = sr[ki];
          const float* vr = vh + ki * D;
          for (std::size_t d = 0u; d < HD; ++d) cr[d] += w * vr[d];
        }
      }
#endif
    }
  }
}

[[nodiscard]] inline std::vector<float> tensor_view_to_f32(const MuseTensorView& tv) {
  const std::size_t n = tv.numel();
  std::vector<float> out(n, 0.0f);
  if (tv.dtype == MuseTensorDtype::F32) {
    std::memcpy(out.data(), tv.data, n * sizeof(float));
  } else if (tv.dtype == MuseTensorDtype::BF16) {
    for (std::size_t i = 0u; i < n; ++i) {
      std::uint16_t raw = 0u;
      std::memcpy(&raw, tv.data + i * 2u, 2u);
      out[i] = dory2_fitq2::bf16_bits_to_f32(raw);
    }
  } else if (tv.dtype == MuseTensorDtype::F16) {
    for (std::size_t i = 0u; i < n; ++i) {
      std::uint16_t raw = 0u;
      std::memcpy(&raw, tv.data + i * 2u, 2u);
      out[i] = dory2_fitq2::f16_bits_to_f32(raw);
    }
  }
  return out;
}

[[nodiscard]] inline std::uint64_t biweave_shared_suh_seed(BiweaveArch arch,
                                                           std::int32_t layer,
                                                           std::uint32_t group) noexcept {
  const std::uint64_t a_tag = (static_cast<std::uint64_t>(arch) + 1ull) << 48u;
  return 0xB13E202600000000ull ^ a_tag ^
         (static_cast<std::uint64_t>(layer + 17) * 0x9E3779B97F4A7C15ull) ^
         (static_cast<std::uint64_t>(group) * 0xBF58476D1CE4E5B9ull);
}

// ============================================================================
// 3. Fast Reverse-LDLQ & BLAS-Accelerated FITQ2 Quantizer
//    (Composes dory2_fitq2 primitives — zero duplicated Viterbi/ring/SWAR math)
// ============================================================================

inline bool factor_reverse_ldlq_fast(const double* h_rot, std::size_t cols, double damp,
                                     std::vector<float>& out_u_f32) {
#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
  if (cols > 256u) {
    double diag_sum = 0.0;
    for (std::size_t i = 0u; i < cols; ++i) {
      diag_sum += std::max(0.0, h_rot[i * cols + i]);
    }
    const double mean_diag = std::max(1e-12, diag_sum / static_cast<double>(cols));
    const double ridge = damp * mean_diag;

    // Reverse-conjugate: A_rev[a, b] = sym(H_rot)[N-1-a, N-1-b] + ridge * delta_{a,b}.
    // Symmetric matrix => row-major == col-major.
    std::vector<double> a_rev(cols * cols);
    for (std::size_t a = 0u; a < cols; ++a) {
      const std::size_t ra = cols - 1u - a;
      for (std::size_t b = a; b < cols; ++b) {
        const std::size_t rb = cols - 1u - b;
        double v = 0.5 * (h_rot[ra * cols + rb] + h_rot[rb * cols + ra]);
        if (a == b) v += ridge;
        a_rev[a * cols + b] = v;
        a_rev[b * cols + a] = v;
      }
    }
    // Fortran dpotrf_("L", N, A, N) factors A_rev = L L^T in col-major.
    // Lower triangle in col-major L[i, j] (i >= j) sits at a_rev[j * N + i] in row-major.
    __LAPACK_int n = static_cast<__LAPACK_int>(cols);
    __LAPACK_int info = 0;
    char uplo = 'L';
    dpotrf_(&uplo, &n, a_rev.data(), &n, &info);
    if (info == 0) {
      out_u_f32.assign(cols * cols, 0.0f);
      for (std::size_t c = 0u; c < cols; ++c) {
        const std::size_t j = cols - 1u - c;
        const double l_jj = a_rev[j * cols + j];
        if (!std::isfinite(l_jj) || l_jj <= 1e-15) {
          return dory2_fitq2::factor_reverse_ldlq_f64(h_rot, cols, damp, out_u_f32);
        }
        const double inv_l_jj = 1.0 / l_jj;
        out_u_f32[c * cols + c] = 1.0f;
        for (std::size_t r = 0u; r < c; ++r) {
          const std::size_t i = cols - 1u - r;  // i > j
          out_u_f32[r * cols + c] = static_cast<float>(a_rev[j * cols + i] * inv_l_jj);
        }
      }
      return true;
    }
  }
#endif
  return dory2_fitq2::factor_reverse_ldlq_f64(h_rot, cols, damp, out_u_f32);
}

// Compute exact H-weighted row-scale refit + MSE for Full or Block-128 Hessian.
inline void eval_h_weighted_refit(const float* w_orig, const float* q_orig,
                                  std::size_t rows, std::size_t cols,
                                  const double* h_full, const double* h_blk128,
                                  const std::vector<float>& s_row_init,
                                  const std::vector<bool>& row_is_zero,
                                  bool do_refit,
                                  std::vector<float>& out_s_final,
                                  double& out_whw, double& out_e1, double& out_e2) {
  out_s_final = s_row_init;
  out_whw = 0.0;
  out_e1 = 0.0;
  out_e2 = 0.0;

  if (h_full == nullptr && h_blk128 == nullptr) {
    for (std::size_t r = 0u; r < rows; ++r) {
      if (row_is_zero[r]) {
        out_s_final[r] = 0.0f;
        continue;
      }
      const float* wr = w_orig + r * cols;
      const float* qr = q_orig + r * cols;
      double num = 0.0, den = 0.0, ww = 0.0, e1 = 0.0;
      for (std::size_t c = 0u; c < cols; ++c) {
        const double wv = wr[c], qv = qr[c];
        num += wv * qv;
        den += qv * qv;
        ww += wv * wv;
        const double d = wv - qv;
        e1 += d * d;
      }
      const double alpha = (do_refit && den > 1e-30 && std::isfinite(num)) ? (num / den) : 1.0;
      out_s_final[r] = s_row_init[r] * static_cast<float>(alpha);
      const double e2 = std::max(0.0, ww - 2.0 * alpha * num + alpha * alpha * den);
      out_whw += ww;
      out_e1 += e1;
      out_e2 += e2;
    }
    return;
  }

  std::vector<double> Wd(rows * cols);
  std::vector<double> Qd(rows * cols);
  for (std::size_t i = 0u; i < rows * cols; ++i) {
    Wd[i] = static_cast<double>(w_orig[i]);
    Qd[i] = static_cast<double>(q_orig[i]);
  }
  std::vector<double> WH(rows * cols, 0.0);
  std::vector<double> QH(rows * cols, 0.0);

  if (h_full != nullptr) {
#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                static_cast<int>(rows), static_cast<int>(cols), static_cast<int>(cols),
                1.0, Wd.data(), static_cast<int>(cols), h_full, static_cast<int>(cols),
                0.0, WH.data(), static_cast<int>(cols));
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                static_cast<int>(rows), static_cast<int>(cols), static_cast<int>(cols),
                1.0, Qd.data(), static_cast<int>(cols), h_full, static_cast<int>(cols),
                0.0, QH.data(), static_cast<int>(cols));
#else
    for (std::size_t r = 0u; r < rows; ++r) {
      const double* wr = Wd.data() + r * cols;
      const double* qr = Qd.data() + r * cols;
      double* whr = WH.data() + r * cols;
      double* qhr = QH.data() + r * cols;
      for (std::size_t j = 0u; j < cols; ++j) {
        const double wj = wr[j], qj = qr[j];
        const double* hrow = h_full + j * cols;
        for (std::size_t k = 0u; k < cols; ++k) {
          whr[k] += wj * hrow[k];
          qhr[k] += qj * hrow[k];
        }
      }
    }
#endif
  } else {
    const std::size_t n_blk = cols / 128u;
    for (std::size_t b = 0u; b < n_blk; ++b) {
      const double* hb = h_blk128 + b * 128u * 128u;
      const std::size_t c0 = b * 128u;
#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
      cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                  static_cast<int>(rows), 128, 128,
                  1.0, Wd.data() + c0, static_cast<int>(cols), hb, 128,
                  0.0, WH.data() + c0, static_cast<int>(cols));
      cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                  static_cast<int>(rows), 128, 128,
                  1.0, Qd.data() + c0, static_cast<int>(cols), hb, 128,
                  0.0, QH.data() + c0, static_cast<int>(cols));
#else
      for (std::size_t r = 0u; r < rows; ++r) {
        const double* wr = Wd.data() + r * cols + c0;
        const double* qr = Qd.data() + r * cols + c0;
        double* whr = WH.data() + r * cols + c0;
        double* qhr = QH.data() + r * cols + c0;
        for (std::size_t j = 0u; j < 128u; ++j) {
          const double wj = wr[j], qj = qr[j];
          const double* hrow = hb + j * 128u;
          for (std::size_t k = 0u; k < 128u; ++k) {
            whr[k] += wj * hrow[k];
            qhr[k] += qj * hrow[k];
          }
        }
      }
#endif
    }
  }

  for (std::size_t r = 0u; r < rows; ++r) {
    if (row_is_zero[r]) {
      out_s_final[r] = 0.0f;
      continue;
    }
    const double* wr = Wd.data() + r * cols;
    const double* qr = Qd.data() + r * cols;
    const double* whr = WH.data() + r * cols;
    const double* qhr = QH.data() + r * cols;
    double num = 0.0, den = 0.0, ww = 0.0, e1 = 0.0;
    for (std::size_t k = 0u; k < cols; ++k) {
      num += qhr[k] * wr[k];
      den += qhr[k] * qr[k];
      ww += whr[k] * wr[k];
      e1 += (whr[k] - qhr[k]) * (wr[k] - qr[k]);
    }
    const double alpha = (do_refit && den > 1e-30 && std::isfinite(num)) ? (num / den) : 1.0;
    out_s_final[r] = s_row_init[r] * static_cast<float>(alpha);
    const double e2 = std::max(0.0, ww - 2.0 * alpha * num + alpha * alpha * den);
    out_whw += std::max(0.0, ww);
    out_e1 += std::max(0.0, e1);
    out_e2 += e2;
  }
}

// Fast multi-threaded FITQ2 quantizer supporting both full `cols x cols` Reverse-LDLQ
// (cols <= 4352) and Block-128 Reverse-LDLQ (conv_out cols > 4352), directly composing
// `dory2_fitq2` SUH, Viterbi, and wire-packing primitives.
inline bool quantize_matrix_fitq2_accel(const float* w_orig, std::uint32_t rows, std::uint32_t cols,
                                        Fitq2Code code, std::uint64_t suh_seed,
                                        const double* h_full, const double* h_blk128,
                                        const Fitq2QuantOptions& opts,
                                        Fitq2QuantResult& out, std::string& err,
                                        std::size_t tile_threads = 1u) {
  if (rows == 0u || cols == 0u || (rows % 16u) != 0u || (cols % 128u) != 0u) {
    err = "quantize_matrix_fitq2_accel requires rows % 16 == 0 and cols % 128 == 0";
    return false;
  }
  const bool use_full_h = (h_full != nullptr);
  const bool use_blk_h = (!use_full_h && h_blk128 != nullptr);
  const bool has_h = use_full_h || use_blk_h;

  std::vector<float> suh_signs;
  std::vector<std::uint8_t> suh_bits;
  dory2_fitq2::make_suh_signs(cols, suh_seed, suh_signs, suh_bits);

  const std::vector<float> w_rot_orig =
      dory2_fitq2::had128_fwd_rows(w_orig, rows, cols, suh_signs.data());
  const float gamma = dory2_fitq2::fitq2_syav_prescale(code);
  std::vector<float> s_row_init(rows, 1.0f);
  std::vector<bool> row_is_zero(rows, false);
  for (std::uint32_t r = 0u; r < rows; ++r) {
    double ss = 0.0;
    const float* row = w_rot_orig.data() + static_cast<std::size_t>(r) * cols;
    for (std::uint32_t c = 0u; c < cols; ++c) ss += static_cast<double>(row[c]) * row[c];
    if (ss == 0.0) {
      row_is_zero[r] = true;
      s_row_init[r] = 1.0f;
    } else {
      const float rms = static_cast<float>(std::sqrt(ss / static_cast<double>(cols)));
      s_row_init[r] = (rms > 1e-12f && std::isfinite(rms)) ? (rms * gamma) : 1.0f;
    }
  }

  std::vector<double> h_rot_full;
  std::vector<double> h_rot_blk;
  if (use_full_h) {
    h_rot_full = dory2_fitq2::had128_fwd_hessian(h_full, cols, suh_signs.data());
  } else if (use_blk_h) {
    h_rot_blk = dory2_fitq2::had128_fwd_hessian_blk128(h_blk128, cols, suh_signs.data());
  }

  const std::vector<double> damps =
      (has_h && !opts.damp_candidates.empty()) ? opts.damp_candidates : std::vector<double>{0.0};

  const std::size_t tr = rows / 16u;
  const std::size_t tc = cols / 16u;
  const std::size_t tw = dory2_fitq2::fitq2_tile_words(code);

  bool have_best = false;
  double best_metric = std::numeric_limits<double>::infinity();

  for (const double damp : damps) {
    std::vector<float> u_full;
    std::vector<float> u_blk;
    if (use_full_h) {
      factor_reverse_ldlq_fast(h_rot_full.data(), cols, damp, u_full);
    } else if (use_blk_h) {
      dory2_fitq2::factor_reverse_ldlq_blk128_f64(h_rot_blk.data(), cols, damp, u_blk);
    }

    std::vector<std::uint32_t> tile_words_all(tr * tc * tw, 0u);
    std::vector<float> w_acc(static_cast<std::size_t>(rows) * cols, 0.0f);
    std::vector<float> q_rot(static_cast<std::size_t>(rows) * cols, 0.0f);

    for (std::size_t ct = 0u; ct < tc; ++ct) {
      const std::size_t c0 = ct * 16u;
      const std::size_t c1 = c0 + 16u;
      const std::size_t blk_id = c0 / 128u;
      const std::size_t blk_c0 = c0 - blk_id * 128u;
      const std::size_t blk_end = (blk_id + 1u) * 128u;
      const std::size_t rest_full = cols - c1;
      const std::size_t rest_blk = blk_end - c1;

      parallel_for_dynamic(tr, tile_threads, [&](std::size_t rt) {
        float x_tile[256];
        float dec_tile[256];
        std::uint32_t words_tile[44];
        const std::size_t r0 = rt * 16u;

        for (std::size_t lr = 0u; lr < 16u; ++lr) {
          const std::size_t row = r0 + lr;
          const float inv_s = 1.0f / s_row_init[row];
          const float* wr = w_rot_orig.data() + row * cols + c0;
          if (use_full_h) {
            const float* ar = w_acc.data() + row * cols + c0;
            float x16[16];
            for (std::size_t j = 0u; j < 16u; ++j) {
              float v = ar[j];
              for (std::size_t i = 0u; i < j; ++i) {
                v -= x16[i] * u_full[(c0 + i) * cols + (c0 + j)];
              }
              x16[j] = v;
              x_tile[lr * 16u + j] = (wr[j] + v) * inv_s;
            }
          } else if (use_blk_h) {
            const float* ar = w_acc.data() + row * cols + c0;
            const float* ub = u_blk.data() + blk_id * 128u * 128u;
            float x16[16];
            for (std::size_t j = 0u; j < 16u; ++j) {
              float v = ar[j];
              for (std::size_t i = 0u; i < j; ++i) {
                v -= x16[i] * ub[(blk_c0 + i) * 128u + (blk_c0 + j)];
              }
              x16[j] = v;
              x_tile[lr * 16u + j] = (wr[j] + v) * inv_s;
            }
          } else {
            for (std::size_t j = 0u; j < 16u; ++j) x_tile[lr * 16u + j] = wr[j] * inv_s;
          }
        }

        dory2_fitq2::encode_tile_tailbite_host(code, x_tile, opts.beam_width, words_tile, dec_tile);
        std::memcpy(tile_words_all.data() + (rt * tc + ct) * tw, words_tile,
                    tw * sizeof(std::uint32_t));

        for (std::size_t lr = 0u; lr < 16u; ++lr) {
          const std::size_t row = r0 + lr;
          const float s = s_row_init[row];
          float* qr = q_rot.data() + row * cols + c0;
          const float* wr = w_rot_orig.data() + row * cols + c0;
          float e16[16];
          for (std::size_t lc = 0u; lc < 16u; ++lc) {
            const float qv = row_is_zero[row] ? 0.0f : (dec_tile[lr * 16u + lc] * s);
            qr[lc] = qv;
            e16[lc] = wr[lc] - qv;
          }
          if (use_full_h && rest_full > 0u) {
            float* wa = w_acc.data() + row * cols + c1;
            for (std::size_t k = 0u; k < 16u; ++k) {
              const float ek = e16[k];
              if (ek == 0.0f) continue;
              const float* urow = u_full.data() + (c0 + k) * cols + c1;
              for (std::size_t j = 0u; j < rest_full; ++j) wa[j] += ek * urow[j];
            }
          } else if (use_blk_h && rest_blk > 0u) {
            float* wa = w_acc.data() + row * cols + c1;
            const float* ub = u_blk.data() + blk_id * 128u * 128u;
            for (std::size_t k = 0u; k < 16u; ++k) {
              const float ek = e16[k];
              if (ek == 0.0f) continue;
              const float* urow = ub + (blk_c0 + k) * 128u + (blk_c0 + 16u);
              for (std::size_t j = 0u; j < rest_blk; ++j) wa[j] += ek * urow[j];
            }
          }
        }
      });
    }

    const std::vector<float> q_orig =
        dory2_fitq2::had128_inv_rows(q_rot.data(), rows, cols, suh_signs.data());
    std::vector<float> s_final;
    double whw_tot = 0.0, e1_tot = 0.0, e2_tot = 0.0;
    eval_h_weighted_refit(w_orig, q_orig.data(), rows, cols, h_full, h_blk128,
                          s_row_init, row_is_zero, opts.row_scale_refit,
                          s_final, whw_tot, e1_tot, e2_tot);

    if (!have_best || e2_tot < best_metric) {
      have_best = true;
      best_metric = e2_tot;
      const double rel1 = std::max(1e-16, e1_tot / std::max(1e-30, whw_tot));
      const double rel2 = std::max(1e-16, e2_tot / std::max(1e-30, whw_tot));
      Fitq2QuantResult cand{};
      if (!dory2_fitq2::pack_fitq2_matrix(code, rows, cols, tile_words_all, s_final, &suh_bits,
                                          cand.blob, err)) {
        return false;
      }
      cand.snr_before_refit_db = 10.0 * std::log10(1.0 / rel1);
      cand.snr_after_refit_db = 10.0 * std::log10(1.0 / rel2);
      cand.rel_err = rel2;
      cand.h_err_abs = e2_tot;
      cand.selected_damp = damp;
      out = std::move(cand);
    }
  }
  return have_best;
}

inline bool quantize_matrix_format(const float* w_orig, std::uint32_t rows, std::uint32_t cols,
                                   Dory2MatFormat fmt, std::uint64_t suh_seed,
                                   const double* h_full, const double* h_blk128,
                                   const Fitq2QuantOptions& opts,
                                   std::vector<std::uint8_t>& out_blob,
                                   Dory2BankMetric& out_metric,
                                   std::string& err,
                                   std::size_t tile_threads = 1u) {
  out_metric = Dory2BankMetric{};
  out_metric.format = fmt;
  if (fmt == Dory2MatFormat::Q8_0) {
    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    if (!dory2_fitq2::quant_q8_0(w_orig, n, out_blob, err)) return false;
    std::vector<float> q_deq;
    if (!dory2_fitq2::dequant_q8_0(out_blob.data(), n, q_deq, err)) return false;
    std::vector<float> s_dummy(rows, 1.0f), s_out;
    std::vector<bool> rz(rows, false);
    double whw = 0.0, e1 = 0.0, e2 = 0.0;
    eval_h_weighted_refit(w_orig, q_deq.data(), rows, cols, h_full, h_blk128,
                          s_dummy, rz, /*do_refit=*/false, s_out, whw, e1, e2);
    const double rel = std::max(1e-16, e2 / std::max(1e-30, whw));
    out_metric.rel_err = rel;
    out_metric.h_err_abs = e2;
    out_metric.snr_before_db = 10.0 * std::log10(1.0 / rel);
    out_metric.snr_after_db = out_metric.snr_before_db;
    out_metric.payload_bytes = out_blob.size();
    return true;
  }
  if (!dory2_fitq2::is_fitq2_format(fmt)) {
    err = "unsupported quantization format in biweave bank";
    return false;
  }
  Fitq2QuantResult qr;
  if (!quantize_matrix_fitq2_accel(w_orig, rows, cols, dory2_fitq2::format_to_fitq2_code(fmt),
                                   suh_seed, h_full, h_blk128, opts, qr, err, tile_threads)) {
    return false;
  }
  out_blob = std::move(qr.blob);
  out_metric.rel_err = qr.rel_err;
  out_metric.h_err_abs = qr.h_err_abs;
  out_metric.snr_before_db = qr.snr_before_refit_db;
  out_metric.snr_after_db = qr.snr_after_refit_db;
  out_metric.selected_damp = qr.selected_damp;
  out_metric.payload_bytes = out_blob.size();
  return true;
}

inline bool dequantize_matrix_format(Dory2MatFormat fmt, const std::vector<std::uint8_t>& blob,
                                     std::uint32_t rows, std::uint32_t cols,
                                     std::vector<float>& out_w, std::string& err) {
  if (fmt == Dory2MatFormat::Q8_0) {
    return dory2_fitq2::dequant_q8_0(blob.data(), static_cast<std::size_t>(rows) * cols, out_w, err);
  }
  std::uint32_t dr = 0u, dc = 0u;
  if (!dory2_fitq2::dequantize_matrix_fitq2(blob.data(), blob.size(), dr, dc, out_w, err)) {
    return false;
  }
  if (dr != rows || dc != cols) {
    err = "FTQ2 dequantized shape mismatch";
    return false;
  }
  return true;
}

// ============================================================================
// 4. Unified Biweave Encoder Pack Model (Composing Existing Keel Engines)
// ============================================================================

enum class FfnActKind : std::uint8_t {
  GeluPytorchTanh = 0,
  GeluExactErf = 1,
};

struct QuantMatrixSpec {
  std::string name;
  std::int32_t layer = -1;
  std::uint32_t rows = 0u;
  std::uint32_t cols = 0u;
  std::uint64_t suh_seed = 0u;
  bool use_blk128_ldlq = false;
  Dory2MatFormat min_format = Dory2MatFormat::Fitq2T2;
  std::vector<float> weight_f32;
};

struct UnquantTensorRecord {
  std::string name;
  std::vector<std::int64_t> shape;  // row-major shape
  Dory2MatFormat format = Dory2MatFormat::F32;
  std::vector<std::uint8_t> raw_bytes;
};

struct TransformerBlockRef {
  std::vector<float> ln1_w, ln1_b;
  std::vector<float> ln2_w, ln2_b;
  std::vector<float> q_b, k_b, v_b, o_b, fc1_b, fc2_b;
  std::size_t q_mat = 0u;
  std::size_t k_mat = 0u;
  std::size_t v_mat = 0u;
  std::size_t o_mat = 0u;
  std::size_t fc1_mat = 0u;
  std::size_t fc2_mat = 0u;
};

struct PrecomputedClip {
  std::int32_t seq_len = 0;
  std::vector<std::int32_t> cu_seqlens;
  // For qwen3_aut: entry_x is [seq_len, conv_out_in] before conv_out; pos_add is [seq_len, D].
  // For qwen4_vit / ast: x0 is [seq_len, D] directly entering block 0.
  std::vector<float> entry_x;
  std::vector<float> pos_add;
  std::vector<float> x0;
  // Optional Axial 2D RoPE tables for qwen4_vit: [seq_len, head_dim]
  std::vector<float> rope_cos;
  std::vector<float> rope_sin;
  // Optional per-token Hessian weights (non-empty for AST: 16x cls/dist, 1x active, 0.05x tail)
  std::vector<float> token_weights;
};

struct BiweavePackModel {
  BiweaveArch arch = BiweaveArch::Qwen4Vit;
  std::int32_t num_layers = 0;
  std::int32_t hidden_size = 0;
  std::int32_t num_heads = 0;
  std::int32_t head_dim = 0;
  std::int32_t intermediate_size = 0;
  std::int32_t intermediate_size_padded = 0;
  float layer_norm_eps = 1e-6f;
  FfnActKind ffn_act = FfnActKind::GeluPytorchTanh;
  bool use_rope = false;

  // Architecture-specific configs (for preprocessing, GGUF metadata, and AST metrics)
  biweave_vision::BiweaveQwen4VisionConfig vit_cfg{};
  biweave_audio::BiweaveQwen3AudioConfig aut_cfg{};
  ast::AstConfig ast_cfg{};
  ast::AstAudioTagger ast_tagger;

  // Frozen front-end weights (used to precompute clip tensors once)
  std::vector<float> vit_pe_2d_f32;
  std::vector<float> vit_pe_3d_f32;
  std::vector<float> vit_pe_b_f32;
  std::vector<float> vit_pos_embed_f32;
  std::vector<float> aut_conv1_w, aut_conv1_b;
  std::vector<float> aut_conv2_w, aut_conv2_b;
  std::vector<float> aut_conv3_w, aut_conv3_b;
  std::vector<float> aut_pos_table;
  std::vector<float> ast_cls_tok, ast_dist_tok, ast_patch_w, ast_patch_b, ast_pos_embed;

  // Frozen post-end weights
  std::vector<float> final_ln_w, final_ln_b;
  std::vector<float> ast_cls_ln_w, ast_cls_ln_b, ast_cls_w, ast_cls_b;
  bool aut_has_native_proj = false;
  std::vector<float> aut_proj1_b, aut_proj2_b;

  // Quantizable matrix table + block index bindings
  std::vector<QuantMatrixSpec> matrices;
  std::int32_t entry_mat_idx = -1;     // qwen3_aut conv_out
  std::int32_t head_proj1_idx = -1;    // qwen3_aut proj1
  std::int32_t head_proj2_idx = -1;    // qwen3_aut proj2
  std::vector<TransformerBlockRef> blocks;

  // Unquantized tensors verbatim for GGUF export
  std::vector<UnquantTensorRecord> unquantized_tensors;
  std::size_t ignored_native_count = 0u;

  [[nodiscard]] const float* weight_ptr(
      std::size_t mat_idx,
      const std::vector<const float*>* overrides) const noexcept {
    if (overrides != nullptr && mat_idx < overrides->size() && (*overrides)[mat_idx] != nullptr) {
      return (*overrides)[mat_idx];
    }
    return matrices[mat_idx].weight_f32.data();
  }

  void run_entry(const PrecomputedClip& clip,
                 const std::vector<const float*>* overrides,
                 std::vector<float>& out_x0,
                 std::size_t n_threads) const {
    if (entry_mat_idx < 0) {
      out_x0 = clip.x0;
      return;
    }
    const auto& m = matrices[static_cast<std::size_t>(entry_mat_idx)];
    const std::size_t S = static_cast<std::size_t>(clip.seq_len);
    const std::size_t D = static_cast<std::size_t>(hidden_size);
    out_x0.resize(S * D);
    linear_nt_f32(clip.entry_x.data(), weight_ptr(static_cast<std::size_t>(entry_mat_idx), overrides),
                  nullptr, S, m.rows, m.cols, out_x0.data(), n_threads);
    for (std::size_t i = 0u; i < S * D; ++i) out_x0[i] += clip.pos_add[i];
  }

  void run_block(std::int32_t layer_idx,
                 const PrecomputedClip& clip,
                 const std::vector<float>& x_in,
                 const std::vector<const float*>* overrides,
                 std::vector<float>& x_out,
                 std::size_t n_threads) const {
    const auto& blk = blocks[static_cast<std::size_t>(layer_idx)];
    const std::size_t S = static_cast<std::size_t>(clip.seq_len);
    const std::size_t D = static_cast<std::size_t>(hidden_size);
    const std::size_t F = static_cast<std::size_t>(intermediate_size_padded);
    const std::size_t H = static_cast<std::size_t>(num_heads);
    const std::size_t HD = static_cast<std::size_t>(head_dim);

    x_out = x_in;
    std::vector<float> norm_buf(S * D);
    std::vector<float> q_buf(S * D);
    std::vector<float> k_buf(S * D);
    std::vector<float> v_buf(S * D);
    std::vector<float> ctx_buf(S * D, 0.0f);
    std::vector<float> proj_out(S * D);
    std::vector<float> mlp_mid(S * F);

    layer_norm_f32(x_out.data(), blk.ln1_w.data(), blk.ln1_b.data(), S, D, layer_norm_eps,
                   norm_buf.data());
    linear_nt_f32(norm_buf.data(), weight_ptr(blk.q_mat, overrides), blk.q_b.data(), S, D, D,
                  q_buf.data(), n_threads);
    linear_nt_f32(norm_buf.data(), weight_ptr(blk.k_mat, overrides), blk.k_b.data(), S, D, D,
                  k_buf.data(), n_threads);
    linear_nt_f32(norm_buf.data(), weight_ptr(blk.v_mat, overrides), blk.v_b.data(), S, D, D,
                  v_buf.data(), n_threads);

    if (use_rope) {
      biweave_vision::cpu_ops::apply_rope_rotate_half(
          q_buf.data(), clip.rope_cos.data(), clip.rope_sin.data(),
          static_cast<std::int32_t>(S), num_heads, head_dim);
      biweave_vision::cpu_ops::apply_rope_rotate_half(
          k_buf.data(), clip.rope_cos.data(), clip.rope_sin.data(),
          static_cast<std::int32_t>(S), num_heads, head_dim);
    }

    segmented_sdpa_f32(q_buf.data(), k_buf.data(), v_buf.data(), clip.cu_seqlens, S, D, H, HD,
                       ctx_buf.data());

    linear_nt_f32(ctx_buf.data(), weight_ptr(blk.o_mat, overrides), blk.o_b.data(), S, D, D,
                  proj_out.data(), n_threads);
    for (std::size_t i = 0u; i < S * D; ++i) x_out[i] += proj_out[i];

    layer_norm_f32(x_out.data(), blk.ln2_w.data(), blk.ln2_b.data(), S, D, layer_norm_eps,
                   norm_buf.data());
    linear_nt_f32(norm_buf.data(), weight_ptr(blk.fc1_mat, overrides), blk.fc1_b.data(), S, F, D,
                  mlp_mid.data(), n_threads);
    if (ffn_act == FfnActKind::GeluPytorchTanh) {
      for (float& v : mlp_mid) v = biweave_vision::detail::gelu_pytorch_tanh(v);
    } else {
      ast::detail::gelu_exact_inplace(mlp_mid.data(), S * F);
    }
    linear_nt_f32(mlp_mid.data(), weight_ptr(blk.fc2_mat, overrides), blk.fc2_b.data(), S, D, F,
                  proj_out.data(), n_threads);
    for (std::size_t i = 0u; i < S * D; ++i) x_out[i] += proj_out[i];
  }

  // Runs frozen/quantized post-end head and returns output rows `[out_rows, out_dim]`.
  void run_post_head(const PrecomputedClip& clip,
                     const std::vector<float>& hidden,
                     const std::vector<const float*>* overrides,
                     std::vector<float>& out_vec,
                     std::size_t& out_rows,
                     std::size_t& out_dim,
                     std::size_t n_threads) const {
    const std::size_t S = static_cast<std::size_t>(clip.seq_len);
    const std::size_t D = static_cast<std::size_t>(hidden_size);
    if (arch == BiweaveArch::Qwen4Vit) {
      out_vec.resize(S * D);
      layer_norm_f32(hidden.data(), final_ln_w.data(), final_ln_b.data(), S, D, layer_norm_eps,
                     out_vec.data());
      out_rows = S / 4u;
      out_dim = D * 4u;
      return;
    }
    if (arch == BiweaveArch::Qwen3Aut) {
      std::vector<float> normed(S * D);
      layer_norm_f32(hidden.data(), final_ln_w.data(), final_ln_b.data(), S, D, layer_norm_eps,
                     normed.data());
      if (aut_has_native_proj && head_proj1_idx >= 0 && head_proj2_idx >= 0) {
        const auto& m1 = matrices[static_cast<std::size_t>(head_proj1_idx)];
        const auto& m2 = matrices[static_cast<std::size_t>(head_proj2_idx)];
        std::vector<float> mid(S * m1.rows);
        linear_nt_f32(normed.data(), weight_ptr(static_cast<std::size_t>(head_proj1_idx), overrides),
                      aut_proj1_b.data(), S, m1.rows, m1.cols, mid.data(), n_threads);
        ast::detail::gelu_exact_inplace(mid.data(), mid.size());
        out_vec.resize(S * m2.rows);
        linear_nt_f32(mid.data(), weight_ptr(static_cast<std::size_t>(head_proj2_idx), overrides),
                      aut_proj2_b.data(), S, m2.rows, m2.cols, out_vec.data(), n_threads);
        out_rows = S;
        out_dim = m2.rows;
      } else {
        out_vec = std::move(normed);
        out_rows = S;
        out_dim = D;
      }
      return;
    }
    // AST: final layernorm on tokens 0 (cls) and 1 (dist), average pool, classifier LN + dense.
    std::vector<float> top2(2u * D);
    layer_norm_f32(hidden.data(), final_ln_w.data(), final_ln_b.data(), 2u, D, layer_norm_eps,
                   top2.data());
    std::vector<float> pooled(D);
    for (std::size_t d = 0u; d < D; ++d) pooled[d] = 0.5f * (top2[d] + top2[D + d]);
    std::vector<float> cls_in(D);
    layer_norm_f32(pooled.data(), ast_cls_ln_w.data(), ast_cls_ln_b.data(), 1u, D, layer_norm_eps,
                   cls_in.data());
    const std::size_t C = static_cast<std::size_t>(ast_cfg.num_labels);
    out_vec.resize(C);
    linear_nt_f32(cls_in.data(), ast_cls_w.data(), ast_cls_b.data(), 1u, C, D, out_vec.data(), 1u);
    out_rows = 1u;
    out_dim = C;
  }

  void run_from_layer(std::int32_t start_layer,
                      const PrecomputedClip& clip,
                      const std::vector<float>& start_hidden,
                      const std::vector<const float*>* overrides,
                      std::vector<float>& out_vec,
                      std::size_t& out_rows,
                      std::size_t& out_dim,
                      std::size_t n_threads) const {
    std::vector<float> cur;
    std::vector<float> nxt;
    if (start_layer < 0) {
      run_entry(clip, overrides, cur, n_threads);
      start_layer = 0;
    } else {
      cur = start_hidden;
    }
    for (std::int32_t l = start_layer; l < num_layers; ++l) {
      run_block(l, clip, cur, overrides, nxt, n_threads);
      cur.swap(nxt);
    }
    run_post_head(clip, cur, overrides, out_vec, out_rows, out_dim, n_threads);
  }
};

// ============================================================================
// 5. Architecture Loaders (Qwen4 ViT, Qwen3 AuT, AST)
// ============================================================================

inline void push_unquant_f32(BiweavePackModel& m, std::string name,
                             std::vector<std::int64_t> shape,
                             const std::vector<float>& vals) {
  UnquantTensorRecord r;
  r.name = std::move(name);
  r.shape = std::move(shape);
  r.format = Dory2MatFormat::F32;
  r.raw_bytes = dory2_fitq2::encode_f32_bytes(vals.data(), vals.size());
  m.unquantized_tensors.push_back(std::move(r));
}

inline void push_unquant_bf16(BiweavePackModel& m, std::string name,
                              std::vector<std::int64_t> shape,
                              const std::vector<float>& vals) {
  UnquantTensorRecord r;
  r.name = std::move(name);
  r.shape = std::move(shape);
  r.format = Dory2MatFormat::BF16;
  r.raw_bytes = dory2_fitq2::encode_bf16_bytes(vals.data(), vals.size());
  m.unquantized_tensors.push_back(std::move(r));
}

[[nodiscard]] inline bool load_qwen4_vit_pack_model(
    const std::filesystem::path& path,
    BiweavePackModel& out,
    std::string& err,
    std::optional<biweave_vision::BiweaveQwen4VisionConfig> cfg_override = std::nullopt) {
  const std::filesystem::path resolved = biweave_vision::resolve_biweave_trunk_path(path);
  if (resolved.empty()) {
    err = "qwen4_vit: no trunk safetensors found at " + path.string();
    return false;
  }
  MuseSafetensorsArchive arch;
  if (!arch.add_file(resolved, err)) return false;

  const auto* pe_w = biweave_vision::detail::find_prefixed_or_bare(arch, "patch_embed.proj.weight");
  const auto* pos_w = biweave_vision::detail::find_prefixed_or_bare(arch, "pos_embed.weight");
  const auto* fc1_0 = biweave_vision::detail::find_prefixed_or_bare(arch, "blocks.0.mlp.linear_fc1.weight");
  if (!pe_w || !pos_w || !fc1_0 || pe_w->shape.size() != 5u || pos_w->shape.size() != 2u ||
      fc1_0->shape.size() != 2u) {
    err = "qwen4_vit: missing core trunk tensors or unexpected ranks";
    return false;
  }

  auto cfg = cfg_override.value_or(biweave_vision::BiweaveQwen4VisionConfig::ForMuseGlimmer15());
  cfg.hidden_size = static_cast<std::int32_t>(pe_w->shape[0]);
  cfg.in_channels = static_cast<std::int32_t>(pe_w->shape[1]);
  cfg.temporal_patch_size = static_cast<std::int32_t>(pe_w->shape[2]);
  cfg.patch_size = static_cast<std::int32_t>(pe_w->shape[3]);
  cfg.num_position_embeddings = static_cast<std::int32_t>(pos_w->shape[0]);
  cfg.pos_grid_size = static_cast<std::int32_t>(std::llround(std::sqrt(static_cast<double>(cfg.num_position_embeddings))));
  cfg.intermediate_size = static_cast<std::int32_t>(fc1_0->shape[0]);

  std::int32_t n_layers = 0;
  while (biweave_vision::detail::find_prefixed_or_bare(
             arch, "blocks." + std::to_string(n_layers) + ".norm1.weight") != nullptr) {
    ++n_layers;
  }
  if (n_layers <= 0) {
    err = "qwen4_vit: 0 transformer blocks found";
    return false;
  }
  cfg.num_layers = n_layers;
  if (!cfg_override.has_value()) {
    if (cfg.hidden_size == 1152) {
      cfg.num_heads = 16;
      cfg.head_dim = 72;
    } else {
      cfg.head_dim = (cfg.hidden_size % 64 == 0) ? 64 : ((cfg.hidden_size % 32 == 0) ? 32 : 16);
      cfg.num_heads = cfg.hidden_size / cfg.head_dim;
    }
  }
  if ((cfg.hidden_size % 128) != 0 || (cfg.hidden_size % 16) != 0) {
    err = "qwen4_vit: hidden_size must be divisible by 128 for FITQ2";
    return false;
  }
  const std::int32_t D = cfg.hidden_size;
  const std::int32_t F = cfg.intermediate_size;
  const std::int32_t F_pad = ((F + 127) / 128) * 128;

  out = BiweavePackModel{};
  out.arch = BiweaveArch::Qwen4Vit;
  out.vit_cfg = cfg;
  out.num_layers = n_layers;
  out.hidden_size = D;
  out.num_heads = cfg.num_heads;
  out.head_dim = cfg.head_dim;
  out.intermediate_size = F;
  out.intermediate_size_padded = F_pad;
  out.layer_norm_eps = cfg.layer_norm_eps;
  out.ffn_act = FfnActKind::GeluPytorchTanh;
  out.use_rope = true;
  out.ignored_native_count = biweave_vision::detail::count_ignored_native_mergers(arch);

  auto req = [&](std::string_view bare) -> const MuseTensorView* {
    const auto* tv = biweave_vision::detail::find_prefixed_or_bare(arch, bare);
    if (!tv || !tv->valid()) err = "qwen4_vit: missing tensor " + std::string(bare);
    return tv;
  };

  const auto* pe_b = req("patch_embed.proj.bias");
  const auto* mn_w = req("merger.norm.weight");
  const auto* mn_b = req("merger.norm.bias");
  if (!pe_b || !mn_w || !mn_b) return false;

  out.vit_pe_3d_f32 = tensor_view_to_f32(*pe_w);
  out.vit_pe_b_f32 = tensor_view_to_f32(*pe_b);
  out.vit_pos_embed_f32 = tensor_view_to_f32(*pos_w);
  out.final_ln_w = tensor_view_to_f32(*mn_w);
  out.final_ln_b = tensor_view_to_f32(*mn_b);

  // Compute exact FP32 summed Conv2d single-image fast-path kernel.
  const std::size_t plane = static_cast<std::size_t>(cfg.patch_size) * cfg.patch_size;
  const std::size_t stride_c_3d = 2u * plane;
  const std::size_t row_3d = static_cast<std::size_t>(cfg.in_channels) * stride_c_3d;
  const std::size_t row_2d = static_cast<std::size_t>(cfg.in_channels) * plane;
  out.vit_pe_2d_f32.assign(static_cast<std::size_t>(D) * row_2d, 0.0f);
  for (std::int32_t o = 0; o < D; ++o) {
    for (std::int32_t c = 0; c < cfg.in_channels; ++c) {
      for (std::size_t i = 0u; i < plane; ++i) {
        const std::size_t s0 = static_cast<std::size_t>(o) * row_3d + static_cast<std::size_t>(c) * stride_c_3d + i;
        out.vit_pe_2d_f32[static_cast<std::size_t>(o) * row_2d + static_cast<std::size_t>(c) * plane + i] =
            out.vit_pe_3d_f32[s0] + out.vit_pe_3d_f32[s0 + plane];
      }
    }
  }

  push_unquant_bf16(out, "patch_embed.proj.weight", pe_w->shape, out.vit_pe_3d_f32);
  push_unquant_f32(out, "patch_embed.proj.bias", {D}, out.vit_pe_b_f32);
  push_unquant_bf16(out, "pos_embed.weight", {cfg.num_position_embeddings, D}, out.vit_pos_embed_f32);
  push_unquant_f32(out, "merger.norm.weight", {D}, out.final_ln_w);
  push_unquant_f32(out, "merger.norm.bias", {D}, out.final_ln_b);

  out.blocks.resize(static_cast<std::size_t>(n_layers));
  for (std::int32_t l = 0; l < n_layers; ++l) {
    const std::string pfx = "blocks." + std::to_string(l) + ".";
    const auto* n1_w = req(pfx + "norm1.weight");
    const auto* n1_b = req(pfx + "norm1.bias");
    const auto* qkv_w = req(pfx + "attn.qkv.weight");
    const auto* qkv_b = req(pfx + "attn.qkv.bias");
    const auto* prj_w = req(pfx + "attn.proj.weight");
    const auto* prj_b = req(pfx + "attn.proj.bias");
    const auto* n2_w = req(pfx + "norm2.weight");
    const auto* n2_b = req(pfx + "norm2.bias");
    const auto* f1_w = req(pfx + "mlp.linear_fc1.weight");
    const auto* f1_b = req(pfx + "mlp.linear_fc1.bias");
    const auto* f2_w = req(pfx + "mlp.linear_fc2.weight");
    const auto* f2_b = req(pfx + "mlp.linear_fc2.bias");
    if (!n1_w || !n1_b || !qkv_w || !qkv_b || !prj_w || !prj_b ||
        !n2_w || !n2_b || !f1_w || !f1_b || !f2_w || !f2_b) {
      return false;
    }

    auto& blk = out.blocks[static_cast<std::size_t>(l)];
    blk.ln1_w = tensor_view_to_f32(*n1_w);
    blk.ln1_b = tensor_view_to_f32(*n1_b);
    blk.ln2_w = tensor_view_to_f32(*n2_w);
    blk.ln2_b = tensor_view_to_f32(*n2_b);

    // Pre-split attn.qkv [3*D, D] into independent q_proj, k_proj, v_proj sharing ONE suh_seed.
    const std::vector<float> qkv_wf = tensor_view_to_f32(*qkv_w);
    const std::vector<float> qkv_bf = tensor_view_to_f32(*qkv_b);
    const std::size_t dd = static_cast<std::size_t>(D) * D;
    blk.q_b.assign(qkv_bf.begin() + 0 * D, qkv_bf.begin() + 1 * D);
    blk.k_b.assign(qkv_bf.begin() + 1 * D, qkv_bf.begin() + 2 * D);
    blk.v_b.assign(qkv_bf.begin() + 2 * D, qkv_bf.begin() + 3 * D);
    blk.o_b = tensor_view_to_f32(*prj_b);

    // Zero-pad fc1.bias [F] -> [F_pad] so padded activations are 0.0-ULP exact zero.
    blk.fc1_b = tensor_view_to_f32(*f1_b);
    blk.fc1_b.resize(static_cast<std::size_t>(F_pad), 0.0f);
    blk.fc2_b = tensor_view_to_f32(*f2_b);

    push_unquant_f32(out, pfx + "norm1.weight", {D}, blk.ln1_w);
    push_unquant_f32(out, pfx + "norm1.bias", {D}, blk.ln1_b);
    push_unquant_f32(out, pfx + "attn.q_proj.bias", {D}, blk.q_b);
    push_unquant_f32(out, pfx + "attn.k_proj.bias", {D}, blk.k_b);
    push_unquant_f32(out, pfx + "attn.v_proj.bias", {D}, blk.v_b);
    push_unquant_f32(out, pfx + "attn.proj.bias", {D}, blk.o_b);
    push_unquant_f32(out, pfx + "norm2.weight", {D}, blk.ln2_w);
    push_unquant_f32(out, pfx + "norm2.bias", {D}, blk.ln2_b);
    push_unquant_f32(out, pfx + "mlp.linear_fc1.bias", {F_pad}, blk.fc1_b);
    push_unquant_f32(out, pfx + "mlp.linear_fc2.bias", {D}, blk.fc2_b);

    const std::uint64_t qkv_seed = biweave_shared_suh_seed(BiweaveArch::Qwen4Vit, l, 1u);
    auto add_mat = [&](std::string name, std::uint32_t r, std::uint32_t c,
                       std::uint64_t seed, std::vector<float> wf) -> std::size_t {
      const std::size_t idx = out.matrices.size();
      QuantMatrixSpec sp;
      sp.name = std::move(name);
      sp.layer = l;
      sp.rows = r;
      sp.cols = c;
      sp.suh_seed = seed;
      sp.weight_f32 = std::move(wf);
      out.matrices.push_back(std::move(sp));
      return idx;
    };

    blk.q_mat = add_mat(pfx + "attn.q_proj.weight", static_cast<std::uint32_t>(D),
                        static_cast<std::uint32_t>(D), qkv_seed,
                        std::vector<float>(qkv_wf.begin(), qkv_wf.begin() + static_cast<std::ptrdiff_t>(dd)));
    blk.k_mat = add_mat(pfx + "attn.k_proj.weight", static_cast<std::uint32_t>(D),
                        static_cast<std::uint32_t>(D), qkv_seed,
                        std::vector<float>(qkv_wf.begin() + static_cast<std::ptrdiff_t>(dd),
                                           qkv_wf.begin() + static_cast<std::ptrdiff_t>(2u * dd)));
    blk.v_mat = add_mat(pfx + "attn.v_proj.weight", static_cast<std::uint32_t>(D),
                        static_cast<std::uint32_t>(D), qkv_seed,
                        std::vector<float>(qkv_wf.begin() + static_cast<std::ptrdiff_t>(2u * dd),
                                           qkv_wf.begin() + static_cast<std::ptrdiff_t>(3u * dd)));
    blk.o_mat = add_mat(pfx + "attn.proj.weight", static_cast<std::uint32_t>(D),
                        static_cast<std::uint32_t>(D),
                        biweave_shared_suh_seed(BiweaveArch::Qwen4Vit, l, 2u),
                        tensor_view_to_f32(*prj_w));

    // Pad fc1 [F, D] -> [F_pad, D] with trailing zero rows.
    std::vector<float> fc1_wf = tensor_view_to_f32(*f1_w);
    fc1_wf.resize(static_cast<std::size_t>(F_pad) * static_cast<std::size_t>(D), 0.0f);
    blk.fc1_mat = add_mat(pfx + "mlp.linear_fc1.weight", static_cast<std::uint32_t>(F_pad),
                          static_cast<std::uint32_t>(D),
                          biweave_shared_suh_seed(BiweaveArch::Qwen4Vit, l, 3u),
                          std::move(fc1_wf));

    // Pad fc2 [D, F] -> [D, F_pad] with trailing zero columns per row.
    const std::vector<float> fc2_raw = tensor_view_to_f32(*f2_w);
    std::vector<float> fc2_pad(static_cast<std::size_t>(D) * static_cast<std::size_t>(F_pad), 0.0f);
    for (std::int32_t r = 0; r < D; ++r) {
      std::memcpy(fc2_pad.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(F_pad),
                  fc2_raw.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(F),
                  static_cast<std::size_t>(F) * sizeof(float));
    }
    blk.fc2_mat = add_mat(pfx + "mlp.linear_fc2.weight", static_cast<std::uint32_t>(D),
                          static_cast<std::uint32_t>(F_pad),
                          biweave_shared_suh_seed(BiweaveArch::Qwen4Vit, l, 4u),
                          std::move(fc2_pad));
  }
  return true;
}

[[nodiscard]] inline std::filesystem::path resolve_qwen3_audio_path(const std::filesystem::path& p) {
  namespace fs = std::filesystem;
  if (fs::is_regular_file(p)) return p;
  if (fs::is_directory(p)) {
    for (const char* cand : {"biweave_qwen3_audio_trunk.safetensors", "model.safetensors"}) {
      const fs::path c = p / cand;
      if (fs::is_regular_file(c)) return c;
    }
  }
  return {};
}

[[nodiscard]] inline bool load_qwen3_aut_pack_model(
    const std::filesystem::path& path,
    Dory2MatFormat conv_out_floor,
    BiweavePackModel& out,
    std::string& err,
    std::optional<biweave_audio::BiweaveQwen3AudioConfig> cfg_override = std::nullopt,
    bool include_native_proj = false) {
  const std::filesystem::path resolved = resolve_qwen3_audio_path(path);
  if (resolved.empty()) {
    err = "qwen3_aut: no trunk safetensors found at " + path.string();
    return false;
  }
  MuseSafetensorsArchive arch;
  if (!arch.add_file(resolved, err)) return false;

  auto find_t = [&](std::string_view bare) -> const MuseTensorView* {
    return biweave_audio::audio_detail::find_audio_tensor(arch, bare);
  };
  auto req = [&](std::string_view bare) -> const MuseTensorView* {
    const auto* tv = find_t(bare);
    if (!tv || !tv->valid()) err = "qwen3_aut: missing tensor " + std::string(bare);
    return tv;
  };

  const auto* c1_w = req("conv2d1.weight");
  const auto* c1_b = req("conv2d1.bias");
  const auto* c2_w = req("conv2d2.weight");
  const auto* c2_b = req("conv2d2.bias");
  const auto* c3_w = req("conv2d3.weight");
  const auto* c3_b = req("conv2d3.bias");
  const auto* co_w = req("conv_out.weight");
  const auto* lnp_w = req("ln_post.weight");
  const auto* lnp_b = req("ln_post.bias");
  const auto* fc1_0 = req("layers.0.fc1.weight");
  if (!c1_w || !c1_b || !c2_w || !c2_b || !c3_w || !c3_b || !co_w || !lnp_w || !lnp_b || !fc1_0) {
    return false;
  }

  auto cfg = cfg_override.value_or(biweave_audio::BiweaveQwen3AudioConfig::ForMuseGlimmer15());
  cfg.downsample_hidden_size = static_cast<std::int32_t>(c1_w->shape[0]);
  cfg.d_model = static_cast<std::int32_t>(co_w->shape[0]);
  cfg.encoder_ffn_dim = static_cast<std::int32_t>(fc1_0->shape[0]);
  const std::int32_t conv_in = static_cast<std::int32_t>(co_w->shape[1]);
  if (cfg.downsample_hidden_size <= 0 || (conv_in % cfg.downsample_hidden_size) != 0) {
    err = "qwen3_aut: conv_out in_features not divisible by downsample_hidden_size";
    return false;
  }
  const std::int32_t mel_after = conv_in / cfg.downsample_hidden_size;
  if (!cfg_override.has_value()) {
    cfg.num_mel_bins = mel_after * 8;  // 16 * 8 = 128 for stock, 4 * 8 = 32 for tiny
  }

  std::int32_t n_layers = 0;
  while (find_t("layers." + std::to_string(n_layers) + ".self_attn_layer_norm.weight") != nullptr) {
    ++n_layers;
  }
  cfg.encoder_layers = n_layers;
  if (!cfg_override.has_value()) {
    if (cfg.d_model == 1024) {
      cfg.encoder_attention_heads = 16;
    } else {
      const std::int32_t hd = (cfg.d_model % 64 == 0) ? 64 : ((cfg.d_model % 32 == 0) ? 32 : 16);
      cfg.encoder_attention_heads = std::max<std::int32_t>(1, cfg.d_model / hd);
    }
  }
  const std::int32_t D = cfg.d_model;
  const std::int32_t F = cfg.encoder_ffn_dim;
  if ((D % 128) != 0 || (F % 128) != 0 || (conv_in % 128) != 0) {
    err = "qwen3_aut: d_model, encoder_ffn_dim, and conv_out cols must be divisible by 128";
    return false;
  }

  // Clamp conv_out_floor strictly to {Fitq2T5p5, Q8_0} (never T2..T3p5).
  const Dory2MatFormat eff_conv_floor =
      (conv_out_floor == Dory2MatFormat::Q8_0) ? Dory2MatFormat::Q8_0 : Dory2MatFormat::Fitq2T5p5;

  out = BiweavePackModel{};
  out.arch = BiweaveArch::Qwen3Aut;
  out.aut_cfg = cfg;
  out.num_layers = n_layers;
  out.hidden_size = D;
  out.num_heads = cfg.encoder_attention_heads;
  out.head_dim = cfg.head_dim();
  out.intermediate_size = F;
  out.intermediate_size_padded = F;
  out.layer_norm_eps = cfg.layer_norm_eps;
  out.ffn_act = FfnActKind::GeluExactErf;
  out.use_rope = false;

  out.aut_conv1_w = tensor_view_to_f32(*c1_w);
  out.aut_conv1_b = tensor_view_to_f32(*c1_b);
  out.aut_conv2_w = tensor_view_to_f32(*c2_w);
  out.aut_conv2_b = tensor_view_to_f32(*c2_b);
  out.aut_conv3_w = tensor_view_to_f32(*c3_w);
  out.aut_conv3_b = tensor_view_to_f32(*c3_b);
  out.final_ln_w = tensor_view_to_f32(*lnp_w);
  out.final_ln_b = tensor_view_to_f32(*lnp_b);
  out.aut_pos_table =
      biweave_audio::build_sinusoids_pos_embed(cfg.max_source_positions, D, cfg.max_timescale);

  push_unquant_bf16(out, "conv2d1.weight", c1_w->shape, out.aut_conv1_w);
  push_unquant_f32(out, "conv2d1.bias", c1_b->shape, out.aut_conv1_b);
  push_unquant_bf16(out, "conv2d2.weight", c2_w->shape, out.aut_conv2_w);
  push_unquant_f32(out, "conv2d2.bias", c2_b->shape, out.aut_conv2_b);
  push_unquant_bf16(out, "conv2d3.weight", c3_w->shape, out.aut_conv3_w);
  push_unquant_f32(out, "conv2d3.bias", c3_b->shape, out.aut_conv3_b);
  push_unquant_f32(out, "ln_post.weight", {D}, out.final_ln_w);
  push_unquant_f32(out, "ln_post.bias", {D}, out.final_ln_b);

  // Entry funnel conv_out [D, conv_in]: Block-128 LDLQ, pinned floor >= T5P5 (or Q8_0).
  {
    QuantMatrixSpec sp;
    sp.name = "conv_out.weight";
    sp.layer = -1;
    sp.rows = static_cast<std::uint32_t>(D);
    sp.cols = static_cast<std::uint32_t>(conv_in);
    sp.suh_seed = biweave_shared_suh_seed(BiweaveArch::Qwen3Aut, -1, 5u);
    sp.use_blk128_ldlq = true;
    sp.min_format = eff_conv_floor;
    sp.weight_f32 = tensor_view_to_f32(*co_w);
    out.entry_mat_idx = static_cast<std::int32_t>(out.matrices.size());
    out.matrices.push_back(std::move(sp));
  }

  out.blocks.resize(static_cast<std::size_t>(n_layers));
  for (std::int32_t l = 0; l < n_layers; ++l) {
    const std::string pfx = "layers." + std::to_string(l) + ".";
    const auto* ln1_w = req(pfx + "self_attn_layer_norm.weight");
    const auto* ln1_b = req(pfx + "self_attn_layer_norm.bias");
    const auto* q_w = req(pfx + "self_attn.q_proj.weight");
    const auto* q_b = req(pfx + "self_attn.q_proj.bias");
    const auto* k_w = req(pfx + "self_attn.k_proj.weight");
    const auto* k_b = req(pfx + "self_attn.k_proj.bias");
    const auto* v_w = req(pfx + "self_attn.v_proj.weight");
    const auto* v_b = req(pfx + "self_attn.v_proj.bias");
    const auto* o_w = req(pfx + "self_attn.out_proj.weight");
    const auto* o_b = req(pfx + "self_attn.out_proj.bias");
    const auto* ln2_w = req(pfx + "final_layer_norm.weight");
    const auto* ln2_b = req(pfx + "final_layer_norm.bias");
    const auto* f1_w = req(pfx + "fc1.weight");
    const auto* f1_b = req(pfx + "fc1.bias");
    const auto* f2_w = req(pfx + "fc2.weight");
    const auto* f2_b = req(pfx + "fc2.bias");
    if (!ln1_w || !ln1_b || !q_w || !q_b || !k_w || !k_b || !v_w || !v_b ||
        !o_w || !o_b || !ln2_w || !ln2_b || !f1_w || !f1_b || !f2_w || !f2_b) {
      return false;
    }

    auto& blk = out.blocks[static_cast<std::size_t>(l)];
    blk.ln1_w = tensor_view_to_f32(*ln1_w);
    blk.ln1_b = tensor_view_to_f32(*ln1_b);
    blk.q_b = tensor_view_to_f32(*q_b);
    blk.k_b = tensor_view_to_f32(*k_b);
    blk.v_b = tensor_view_to_f32(*v_b);
    blk.o_b = tensor_view_to_f32(*o_b);
    blk.ln2_w = tensor_view_to_f32(*ln2_w);
    blk.ln2_b = tensor_view_to_f32(*ln2_b);
    blk.fc1_b = tensor_view_to_f32(*f1_b);
    blk.fc2_b = tensor_view_to_f32(*f2_b);

    push_unquant_f32(out, pfx + "self_attn_layer_norm.weight", {D}, blk.ln1_w);
    push_unquant_f32(out, pfx + "self_attn_layer_norm.bias", {D}, blk.ln1_b);
    push_unquant_f32(out, pfx + "self_attn.q_proj.bias", {D}, blk.q_b);
    push_unquant_f32(out, pfx + "self_attn.k_proj.bias", {D}, blk.k_b);
    push_unquant_f32(out, pfx + "self_attn.v_proj.bias", {D}, blk.v_b);
    push_unquant_f32(out, pfx + "self_attn.out_proj.bias", {D}, blk.o_b);
    push_unquant_f32(out, pfx + "final_layer_norm.weight", {D}, blk.ln2_w);
    push_unquant_f32(out, pfx + "final_layer_norm.bias", {D}, blk.ln2_b);
    push_unquant_f32(out, pfx + "fc1.bias", {F}, blk.fc1_b);
    push_unquant_f32(out, pfx + "fc2.bias", {D}, blk.fc2_b);

    const std::uint64_t qkv_seed = biweave_shared_suh_seed(BiweaveArch::Qwen3Aut, l, 1u);
    auto add_mat = [&](std::string name, std::uint32_t r, std::uint32_t c,
                       std::uint64_t seed, const MuseTensorView* tv) -> std::size_t {
      const std::size_t idx = out.matrices.size();
      QuantMatrixSpec sp;
      sp.name = std::move(name);
      sp.layer = l;
      sp.rows = r;
      sp.cols = c;
      sp.suh_seed = seed;
      sp.weight_f32 = tensor_view_to_f32(*tv);
      out.matrices.push_back(std::move(sp));
      return idx;
    };

    blk.q_mat = add_mat(pfx + "self_attn.q_proj.weight", static_cast<std::uint32_t>(D),
                        static_cast<std::uint32_t>(D), qkv_seed, q_w);
    blk.k_mat = add_mat(pfx + "self_attn.k_proj.weight", static_cast<std::uint32_t>(D),
                        static_cast<std::uint32_t>(D), qkv_seed, k_w);
    blk.v_mat = add_mat(pfx + "self_attn.v_proj.weight", static_cast<std::uint32_t>(D),
                        static_cast<std::uint32_t>(D), qkv_seed, v_w);
    blk.o_mat = add_mat(pfx + "self_attn.out_proj.weight", static_cast<std::uint32_t>(D),
                        static_cast<std::uint32_t>(D),
                        biweave_shared_suh_seed(BiweaveArch::Qwen3Aut, l, 2u), o_w);
    blk.fc1_mat = add_mat(pfx + "fc1.weight", static_cast<std::uint32_t>(F),
                          static_cast<std::uint32_t>(D),
                          biweave_shared_suh_seed(BiweaveArch::Qwen3Aut, l, 3u), f1_w);
    blk.fc2_mat = add_mat(pfx + "fc2.weight", static_cast<std::uint32_t>(D),
                          static_cast<std::uint32_t>(F),
                          biweave_shared_suh_seed(BiweaveArch::Qwen3Aut, l, 4u), f2_w);
  }

  // Optional native proj1 [D, D] + proj2 [P2_out, D]: ignored by default so the packed trunk
  // matches Biweave's strict 393-tensor ln_post ([N, 1024]) contract (like ViT ignoring merger.mlp.*).
  // Pass --include-native-proj to opt in for standalone Qwen3-ASR projector quantization.
  if (include_native_proj) {
    const auto* p1_w = find_t("proj1.weight");
    const auto* p1_b = find_t("proj1.bias");
    const auto* p2_w = find_t("proj2.weight");
    const auto* p2_b = find_t("proj2.bias");
    if (p1_w && p1_b && p2_w && p2_b && p1_w->shape.size() == 2u && p2_w->shape.size() == 2u &&
        (p1_w->shape[0] % 16) == 0 && (p1_w->shape[1] % 128) == 0 &&
        (p2_w->shape[0] % 16) == 0 && (p2_w->shape[1] % 128) == 0) {
      out.aut_has_native_proj = true;
      out.aut_proj1_b = tensor_view_to_f32(*p1_b);
      out.aut_proj2_b = tensor_view_to_f32(*p2_b);
      push_unquant_f32(out, "proj1.bias", p1_b->shape, out.aut_proj1_b);
      push_unquant_f32(out, "proj2.bias", p2_b->shape, out.aut_proj2_b);

      QuantMatrixSpec sp1;
      sp1.name = "proj1.weight";
      sp1.layer = n_layers;
      sp1.rows = static_cast<std::uint32_t>(p1_w->shape[0]);
      sp1.cols = static_cast<std::uint32_t>(p1_w->shape[1]);
      sp1.suh_seed = biweave_shared_suh_seed(BiweaveArch::Qwen3Aut, n_layers, 6u);
      sp1.weight_f32 = tensor_view_to_f32(*p1_w);
      out.head_proj1_idx = static_cast<std::int32_t>(out.matrices.size());
      out.matrices.push_back(std::move(sp1));

      QuantMatrixSpec sp2;
      sp2.name = "proj2.weight";
      sp2.layer = n_layers;
      sp2.rows = static_cast<std::uint32_t>(p2_w->shape[0]);
      sp2.cols = static_cast<std::uint32_t>(p2_w->shape[1]);
      sp2.suh_seed = biweave_shared_suh_seed(BiweaveArch::Qwen3Aut, n_layers, 7u);
      sp2.weight_f32 = tensor_view_to_f32(*p2_w);
      out.head_proj2_idx = static_cast<std::int32_t>(out.matrices.size());
      out.matrices.push_back(std::move(sp2));
    }
  }
  return true;
}

[[nodiscard]] inline bool load_ast_pack_model(
    const std::filesystem::path& model_dir,
    BiweavePackModel& out,
    std::string& err) {
  out = BiweavePackModel{};
  out.arch = BiweaveArch::Ast;
  const std::filesystem::path dir =
      std::filesystem::is_regular_file(model_dir) ? model_dir.parent_path() : model_dir;
  if (!out.ast_tagger.load(dir.string(), err)) return false;
  out.ast_cfg = out.ast_tagger.config();

  MuseSafetensorsArchive arch;
  if (!arch.add_file(dir / "model.safetensors", err)) return false;

  const auto& cfg = out.ast_cfg;
  const std::int32_t D = cfg.hidden_size;
  const std::int32_t F = cfg.intermediate_size;
  const std::int32_t L = cfg.num_hidden_layers;
  if ((D % 128) != 0 || (F % 128) != 0) {
    err = "ast: hidden_size and intermediate_size must be divisible by 128 for FITQ2";
    return false;
  }

  out.num_layers = L;
  out.hidden_size = D;
  out.num_heads = cfg.num_attention_heads;
  out.head_dim = cfg.head_dim();
  out.intermediate_size = F;
  out.intermediate_size_padded = F;
  out.layer_norm_eps = cfg.layer_norm_eps;
  out.ffn_act = FfnActKind::GeluExactErf;
  out.use_rope = false;

  auto req = [&](const std::string& name) -> const MuseTensorView* {
    const auto* tv = arch.find(name);
    if (!tv || !tv->valid()) err = "ast: missing tensor " + name;
    return tv;
  };

  const std::string emb = "audio_spectrogram_transformer.embeddings.";
  const auto* cls_t = req(emb + "cls_token");
  const auto* dst_t = req(emb + "distillation_token");
  const auto* pp_w = req(emb + "patch_embeddings.projection.weight");
  const auto* pp_b = req(emb + "patch_embeddings.projection.bias");
  const auto* pos_e = req(emb + "position_embeddings");
  const auto* fln_w = req("audio_spectrogram_transformer.layernorm.weight");
  const auto* fln_b = req("audio_spectrogram_transformer.layernorm.bias");
  const auto* cln_w = req("classifier.layernorm.weight");
  const auto* cln_b = req("classifier.layernorm.bias");
  const auto* cls_w = req("classifier.dense.weight");
  const auto* cls_b = req("classifier.dense.bias");
  if (!cls_t || !dst_t || !pp_w || !pp_b || !pos_e || !fln_w || !fln_b ||
      !cln_w || !cln_b || !cls_w || !cls_b) {
    return false;
  }

  out.ast_cls_tok = tensor_view_to_f32(*cls_t);
  out.ast_dist_tok = tensor_view_to_f32(*dst_t);
  out.ast_patch_w = tensor_view_to_f32(*pp_w);
  out.ast_patch_b = tensor_view_to_f32(*pp_b);
  out.ast_pos_embed = tensor_view_to_f32(*pos_e);
  out.final_ln_w = tensor_view_to_f32(*fln_w);
  out.final_ln_b = tensor_view_to_f32(*fln_b);
  out.ast_cls_ln_w = tensor_view_to_f32(*cln_w);
  out.ast_cls_ln_b = tensor_view_to_f32(*cln_b);
  out.ast_cls_w = tensor_view_to_f32(*cls_w);
  out.ast_cls_b = tensor_view_to_f32(*cls_b);

  push_unquant_f32(out, emb + "cls_token", cls_t->shape, out.ast_cls_tok);
  push_unquant_f32(out, emb + "distillation_token", dst_t->shape, out.ast_dist_tok);
  push_unquant_f32(out, emb + "patch_embeddings.projection.weight", pp_w->shape, out.ast_patch_w);
  push_unquant_f32(out, emb + "patch_embeddings.projection.bias", pp_b->shape, out.ast_patch_b);
  push_unquant_f32(out, emb + "position_embeddings", pos_e->shape, out.ast_pos_embed);
  push_unquant_f32(out, "audio_spectrogram_transformer.layernorm.weight", fln_w->shape, out.final_ln_w);
  push_unquant_f32(out, "audio_spectrogram_transformer.layernorm.bias", fln_b->shape, out.final_ln_b);
  push_unquant_f32(out, "classifier.layernorm.weight", cln_w->shape, out.ast_cls_ln_w);
  push_unquant_f32(out, "classifier.layernorm.bias", cln_b->shape, out.ast_cls_ln_b);
  push_unquant_f32(out, "classifier.dense.weight", cls_w->shape, out.ast_cls_w);
  push_unquant_f32(out, "classifier.dense.bias", cls_b->shape, out.ast_cls_b);

  out.blocks.resize(static_cast<std::size_t>(L));
  for (std::int32_t l = 0; l < L; ++l) {
    const std::string pfx = "audio_spectrogram_transformer.encoder.layer." + std::to_string(l) + ".";
    const auto* ln1_w = req(pfx + "layernorm_before.weight");
    const auto* ln1_b = req(pfx + "layernorm_before.bias");
    const auto* q_w = req(pfx + "attention.attention.query.weight");
    const auto* q_b = req(pfx + "attention.attention.query.bias");
    const auto* k_w = req(pfx + "attention.attention.key.weight");
    const auto* k_b = req(pfx + "attention.attention.key.bias");
    const auto* v_w = req(pfx + "attention.attention.value.weight");
    const auto* v_b = req(pfx + "attention.attention.value.bias");
    const auto* o_w = req(pfx + "attention.output.dense.weight");
    const auto* o_b = req(pfx + "attention.output.dense.bias");
    const auto* ln2_w = req(pfx + "layernorm_after.weight");
    const auto* ln2_b = req(pfx + "layernorm_after.bias");
    const auto* f1_w = req(pfx + "intermediate.dense.weight");
    const auto* f1_b = req(pfx + "intermediate.dense.bias");
    const auto* f2_w = req(pfx + "output.dense.weight");
    const auto* f2_b = req(pfx + "output.dense.bias");
    if (!ln1_w || !ln1_b || !q_w || !q_b || !k_w || !k_b || !v_w || !v_b ||
        !o_w || !o_b || !ln2_w || !ln2_b || !f1_w || !f1_b || !f2_w || !f2_b) {
      return false;
    }

    auto& blk = out.blocks[static_cast<std::size_t>(l)];
    blk.ln1_w = tensor_view_to_f32(*ln1_w);
    blk.ln1_b = tensor_view_to_f32(*ln1_b);
    blk.q_b = tensor_view_to_f32(*q_b);
    blk.k_b = tensor_view_to_f32(*k_b);
    blk.v_b = tensor_view_to_f32(*v_b);
    blk.o_b = tensor_view_to_f32(*o_b);
    blk.ln2_w = tensor_view_to_f32(*ln2_w);
    blk.ln2_b = tensor_view_to_f32(*ln2_b);
    blk.fc1_b = tensor_view_to_f32(*f1_b);
    blk.fc2_b = tensor_view_to_f32(*f2_b);

    push_unquant_f32(out, pfx + "layernorm_before.weight", {D}, blk.ln1_w);
    push_unquant_f32(out, pfx + "layernorm_before.bias", {D}, blk.ln1_b);
    push_unquant_f32(out, pfx + "attention.attention.query.bias", {D}, blk.q_b);
    push_unquant_f32(out, pfx + "attention.attention.key.bias", {D}, blk.k_b);
    push_unquant_f32(out, pfx + "attention.attention.value.bias", {D}, blk.v_b);
    push_unquant_f32(out, pfx + "attention.output.dense.bias", {D}, blk.o_b);
    push_unquant_f32(out, pfx + "layernorm_after.weight", {D}, blk.ln2_w);
    push_unquant_f32(out, pfx + "layernorm_after.bias", {D}, blk.ln2_b);
    push_unquant_f32(out, pfx + "intermediate.dense.bias", {F}, blk.fc1_b);
    push_unquant_f32(out, pfx + "output.dense.bias", {D}, blk.fc2_b);

    const std::uint64_t qkv_seed = biweave_shared_suh_seed(BiweaveArch::Ast, l, 1u);
    auto add_mat = [&](std::string name, std::uint32_t r, std::uint32_t c,
                       std::uint64_t seed, const MuseTensorView* tv) -> std::size_t {
      const std::size_t idx = out.matrices.size();
      QuantMatrixSpec sp;
      sp.name = std::move(name);
      sp.layer = l;
      sp.rows = r;
      sp.cols = c;
      sp.suh_seed = seed;
      sp.weight_f32 = tensor_view_to_f32(*tv);
      out.matrices.push_back(std::move(sp));
      return idx;
    };

    blk.q_mat = add_mat(pfx + "attention.attention.query.weight", static_cast<std::uint32_t>(D),
                        static_cast<std::uint32_t>(D), qkv_seed, q_w);
    blk.k_mat = add_mat(pfx + "attention.attention.key.weight", static_cast<std::uint32_t>(D),
                        static_cast<std::uint32_t>(D), qkv_seed, k_w);
    blk.v_mat = add_mat(pfx + "attention.attention.value.weight", static_cast<std::uint32_t>(D),
                        static_cast<std::uint32_t>(D), qkv_seed, v_w);
    blk.o_mat = add_mat(pfx + "attention.output.dense.weight", static_cast<std::uint32_t>(D),
                        static_cast<std::uint32_t>(D),
                        biweave_shared_suh_seed(BiweaveArch::Ast, l, 2u), o_w);
    blk.fc1_mat = add_mat(pfx + "intermediate.dense.weight", static_cast<std::uint32_t>(F),
                          static_cast<std::uint32_t>(D),
                          biweave_shared_suh_seed(BiweaveArch::Ast, l, 3u), f1_w);
    blk.fc2_mat = add_mat(pfx + "output.dense.weight", static_cast<std::uint32_t>(D),
                          static_cast<std::uint32_t>(F),
                          biweave_shared_suh_seed(BiweaveArch::Ast, l, 4u), f2_w);
  }
  return true;
}

// ============================================================================
// 6. AST Token Weight Builder & Precomputed Clip Builders (All 3 Arches)
// ============================================================================

// Exact AST token weighting rule:
//   - cls (idx 0) and dist (idx 1): 16.0x
//   - active spectrogram patches (ti * time_stride < valid_frames): 1.0x
//   - zero-padded mel tail patches (ti * time_stride >= valid_frames): 0.05x
[[nodiscard]] inline std::vector<float> build_ast_token_weights(
    const ast::AstConfig& cfg, std::size_t waveform_samples) {
  const std::size_t S = static_cast<std::size_t>(cfg.seq_len());
  const std::size_t f_out = static_cast<std::size_t>(cfg.freq_out());
  const std::size_t t_out = static_cast<std::size_t>(cfg.time_out());
  const std::size_t t_stride = static_cast<std::size_t>(cfg.time_stride);
  const std::size_t frame_len = static_cast<std::size_t>((cfg.sampling_rate * 25) / 1000);
  const std::size_t frame_shift = static_cast<std::size_t>((cfg.sampling_rate * 10) / 1000);
  std::size_t valid_frames = 0u;
  if (waveform_samples >= frame_len && frame_shift > 0u) {
    valid_frames = std::min<std::size_t>(
        static_cast<std::size_t>(cfg.max_length),
        (waveform_samples - frame_len) / frame_shift + 1u);
  }

  std::vector<float> w(S, 0.05f);
  w[0] = 16.0f;
  w[1] = 16.0f;
  for (std::size_t fi = 0u; fi < f_out; ++fi) {
    for (std::size_t ti = 0u; ti < t_out; ++ti) {
      const bool active = (ti * t_stride < valid_frames);
      w[2u + fi * t_out + ti] = active ? 1.0f : 0.05f;
    }
  }
  return w;
}

[[nodiscard]] inline PrecomputedClip precompute_vit_clip(
    const BiweavePackModel& model,
    const biweave_vision::PreprocessedBiweaveClip& clip,
    std::size_t n_threads) {
  PrecomputedClip pc;
  const auto& cfg = model.vit_cfg;
  const auto sched =
      biweave_vision::build_biweave_vision_schedule(clip.grid_t, clip.grid_h, clip.grid_w, cfg);
  const std::size_t S = static_cast<std::size_t>(clip.num_patches);
  const std::size_t D = static_cast<std::size_t>(cfg.hidden_size);
  pc.seq_len = clip.num_patches;
  pc.cu_seqlens = sched.cu_seqlens;
  pc.rope_cos = sched.rope_cos;
  pc.rope_sin = sched.rope_sin;
  pc.x0.assign(S * D, 0.0f);

  if (clip.is_single_image_fast_path) {
    linear_nt_f32(clip.patches_2d_f32.data(), model.vit_pe_2d_f32.data(), model.vit_pe_b_f32.data(),
                  S, D, static_cast<std::size_t>(cfg.patch_dim_2d()), pc.x0.data(), n_threads);
  } else {
    linear_nt_f32(clip.patches_3d_f32.data(), model.vit_pe_3d_f32.data(), model.vit_pe_b_f32.data(),
                  S, D, static_cast<std::size_t>(cfg.patch_dim_3d()), pc.x0.data(), n_threads);
  }
  for (std::size_t s = 0u; s < S; ++s) {
    float* dst = pc.x0.data() + s * D;
    for (std::size_t corner = 0u; corner < 4u; ++corner) {
      const std::size_t idx = static_cast<std::size_t>(sched.pos_idx[s * 4u + corner]);
      const float w = sched.pos_w[s * 4u + corner];
      const float* prow = model.vit_pos_embed_f32.data() + idx * D;
      for (std::size_t c = 0u; c < D; ++c) dst[c] += w * prow[c];
    }
  }
  return pc;
}

[[nodiscard]] inline PrecomputedClip precompute_aut_clip(
    const BiweavePackModel& model,
    const biweave_audio::BiweaveLogMelSpectrogram& mel) {
  PrecomputedClip pc;
  const auto& cfg = model.aut_cfg;
  const auto plan = biweave_audio::build_biweave_audio_chunk_plan(mel.num_frames, cfg);
  const std::int32_t B = plan.num_chunks;
  const std::int32_t F0 = cfg.num_mel_bins;
  const std::int32_t T0 = plan.max_chunk_mel;
  const std::int32_t C = cfg.downsample_hidden_size;

  std::vector<float> x0(static_cast<std::size_t>(B) * F0 * T0, 0.0f);
  std::int32_t cursor = 0;
  for (std::int32_t b = 0; b < B; ++b) {
    const std::int32_t clen = plan.chunk_mel_lens[static_cast<std::size_t>(b)];
    float* xb = x0.data() + static_cast<std::size_t>(b) * F0 * T0;
    for (std::int32_t f = 0; f < F0; ++f) {
      const float* src = mel.data.data() + static_cast<std::size_t>(f) * mel.num_frames + cursor;
      std::memcpy(xb + static_cast<std::size_t>(f) * T0, src, static_cast<std::size_t>(clen) * 4u);
    }
    cursor += clen;
  }

  const std::int32_t F1 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(F0);
  const std::int32_t T1 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(T0);
  std::vector<float> c1(static_cast<std::size_t>(B) * C * F1 * T1, 0.0f);
  biweave_audio::audio_detail::conv2d_k3_s2_p1_gelu(
      x0.data(), model.aut_conv1_w.data(), model.aut_conv1_b.data(), c1.data(), B, 1, C, F0, T0);

  const std::int32_t F2 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(F1);
  const std::int32_t T2 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(T1);
  std::vector<float> c2(static_cast<std::size_t>(B) * C * F2 * T2, 0.0f);
  biweave_audio::audio_detail::conv2d_k3_s2_p1_gelu(
      c1.data(), model.aut_conv2_w.data(), model.aut_conv2_b.data(), c2.data(), B, C, C, F1, T1);
  c1.clear();
  c1.shrink_to_fit();

  const std::int32_t F3 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(F2);
  const std::int32_t T3 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(T2);
  std::vector<float> c3(static_cast<std::size_t>(B) * C * F3 * T3, 0.0f);
  biweave_audio::audio_detail::conv2d_k3_s2_p1_gelu(
      c2.data(), model.aut_conv3_w.data(), model.aut_conv3_b.data(), c3.data(), B, C, C, F2, T2);
  c2.clear();
  c2.shrink_to_fit();

  const std::int32_t CF = C * F3;
  const std::int32_t N = plan.total_out_tokens;
  const std::int32_t D = cfg.d_model;
  pc.seq_len = N;
  pc.cu_seqlens = plan.cu_seqlens;
  pc.entry_x.assign(static_cast<std::size_t>(N) * CF, 0.0f);
  pc.pos_add.assign(static_cast<std::size_t>(N) * D, 0.0f);

  std::int32_t out_row = 0;
  for (std::int32_t b = 0; b < B; ++b) {
    const std::int32_t valid_t = plan.chunk_out_lens[static_cast<std::size_t>(b)];
    const float* cb = c3.data() + static_cast<std::size_t>(b) * C * F3 * T3;
    for (std::int32_t t = 0; t < valid_t; ++t) {
      float* dst = pc.entry_x.data() + static_cast<std::size_t>(out_row) * CF;
      for (std::int32_t c = 0; c < C; ++c) {
        const float* cc = cb + static_cast<std::size_t>(c) * F3 * T3;
        for (std::int32_t f = 0; f < F3; ++f) {
          dst[static_cast<std::size_t>(c) * F3 + f] = cc[static_cast<std::size_t>(f) * T3 + t];
        }
      }
      const float* pe = model.aut_pos_table.data() + static_cast<std::size_t>(t) * D;
      std::memcpy(pc.pos_add.data() + static_cast<std::size_t>(out_row) * D, pe,
                  static_cast<std::size_t>(D) * sizeof(float));
      ++out_row;
    }
  }
  return pc;
}

[[nodiscard]] inline PrecomputedClip precompute_ast_clip(
    const BiweavePackModel& model,
    std::span<const float> mono_wave,
    std::size_t n_threads) {
  PrecomputedClip pc;
  const auto& cfg = model.ast_cfg;
  std::vector<float> fbank;
  model.ast_tagger.extract_features(mono_wave, fbank);

  const std::size_t H = static_cast<std::size_t>(cfg.hidden_size);
  const std::size_t P = static_cast<std::size_t>(cfg.patch_size);
  const std::size_t f_stride = static_cast<std::size_t>(cfg.frequency_stride);
  const std::size_t t_stride = static_cast<std::size_t>(cfg.time_stride);
  const std::size_t f_out = static_cast<std::size_t>(cfg.freq_out());
  const std::size_t t_out = static_cast<std::size_t>(cfg.time_out());
  const std::size_t n_mels = static_cast<std::size_t>(cfg.num_mel_bins);
  const std::size_t n_patches = static_cast<std::size_t>(cfg.num_patches());
  const std::size_t S = static_cast<std::size_t>(cfg.seq_len());
  const std::size_t patch_dim = P * P;

  std::vector<float> patches(n_patches * patch_dim, 0.0f);
  for (std::size_t fi = 0u; fi < f_out; ++fi) {
    const std::size_t f0 = fi * f_stride;
    for (std::size_t ti = 0u; ti < t_out; ++ti) {
      const std::size_t t0 = ti * t_stride;
      float* dst = patches.data() + (fi * t_out + ti) * patch_dim;
      for (std::size_t df = 0u; df < P; ++df) {
        const std::size_t f_idx = f0 + df;
        for (std::size_t dt = 0u; dt < P; ++dt) {
          dst[df * P + dt] = fbank[(t0 + dt) * n_mels + f_idx];
        }
      }
    }
  }

  pc.seq_len = static_cast<std::int32_t>(S);
  pc.cu_seqlens = {0, static_cast<std::int32_t>(S)};
  pc.x0.assign(S * H, 0.0f);
  std::memcpy(pc.x0.data(), model.ast_cls_tok.data(), H * sizeof(float));
  std::memcpy(pc.x0.data() + H, model.ast_dist_tok.data(), H * sizeof(float));
  linear_nt_f32(patches.data(), model.ast_patch_w.data(), model.ast_patch_b.data(),
                n_patches, H, patch_dim, pc.x0.data() + 2u * H, n_threads);
  for (std::size_t i = 0u; i < S * H; ++i) pc.x0[i] += model.ast_pos_embed[i];
  pc.token_weights = build_ast_token_weights(cfg, mono_wave.size());
  return pc;
}

// ============================================================================
// 7. Calibration & Holdout Media Loaders + Deterministic Generators
// ============================================================================

[[nodiscard]] inline bool load_ppm_rgb(const std::filesystem::path& p,
                                       gemma4::ImageBuffer& out) {
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) return false;
  std::string magic;
  ifs >> magic;
  if (magic != "P6" && magic != "P3") return false;
  auto skip_ws_comments = [&]() {
    while (ifs) {
      int ch = ifs.peek();
      if (ch == '#') {
        std::string line;
        std::getline(ifs, line);
      } else if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
        ifs.get();
      } else {
        break;
      }
    }
  };
  std::uint32_t w = 0u, h = 0u, maxv = 0u;
  skip_ws_comments();
  ifs >> w;
  skip_ws_comments();
  ifs >> h;
  skip_ws_comments();
  ifs >> maxv;
  if (!ifs || w == 0u || h == 0u || maxv == 0u || maxv > 65535u || w > 8192u || h > 8192u) {
    return false;
  }
  ifs.get();  // single trailing whitespace
  out.width = w;
  out.height = h;
  const std::size_t n = static_cast<std::size_t>(w) * h * 3u;
  out.rgb_f32.resize(n);
  const float inv = 1.0f / static_cast<float>(maxv);
  if (magic == "P6" && maxv <= 255u) {
    std::vector<std::uint8_t> raw(n);
    ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(n));
    if (!ifs) return false;
    for (std::size_t i = 0u; i < n; ++i) out.rgb_f32[i] = static_cast<float>(raw[i]) * inv;
  } else if (magic == "P3") {
    for (std::size_t i = 0u; i < n; ++i) {
      std::uint32_t v = 0u;
      if (!(ifs >> v)) return false;
      out.rgb_f32[i] = static_cast<float>(v) * inv;
    }
  } else {
    return false;
  }
  return true;
}

[[nodiscard]] inline bool load_image_file(const std::filesystem::path& p,
                                          gemma4::ImageBuffer& out) {
  std::string ext = p.extension().string();
  for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (ext == ".ppm") return load_ppm_rgb(p, out);
  if (ext == ".png") {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return false;
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(ifs)),
                                    std::istreambuf_iterator<char>());
    int http_st = 0;
    std::string err;
    return gemma4::decode_png_rgb(bytes, out, http_st, err);
  }
  return false;
}

// Deterministic diverse synthetic image generator:
//   kind 0 = high-freq OCR / document page (crisp glyph blocks + rules)
//   kind 1 = chart / UI wireframe / diagonal grids & sharp boxes
//   kind 2 = photo-like multi-frequency Gabor textures + smooth lighting + color circles
//   kind 3 = textured natural scene with motion offset (for 2-frame video pairs)
[[nodiscard]] inline gemma4::ImageBuffer generate_diverse_synthetic_image(
    std::uint32_t w, std::uint32_t h, int kind, std::uint64_t seed,
    float motion_dx = 0.0f, float motion_dy = 0.0f) {
  gemma4::ImageBuffer img;
  img.width = w;
  img.height = h;
  img.rgb_f32.resize(static_cast<std::size_t>(w) * h * 3u);
  std::uint64_t st = seed ^ 0xA5A55A5A12345678ull;
  auto rand_u = [&]() -> float {
    return static_cast<float>(dory2_fitq2::splitmix64_next(st) >> 40u) * (1.0f / 16777216.0f);
  };
  const float p0 = rand_u() * 6.283185f;
  const float p1 = rand_u() * 6.283185f;
  const float f0 = 3.0f + rand_u() * 9.0f;
  const float f1 = 5.0f + rand_u() * 14.0f;
  const float bg_r = (kind == 0) ? 0.94f : (0.15f + 0.5f * rand_u());
  const float bg_g = (kind == 0) ? 0.93f : (0.15f + 0.5f * rand_u());
  const float bg_b = (kind == 0) ? 0.91f : (0.15f + 0.5f * rand_u());

  for (std::uint32_t y = 0u; y < h; ++y) {
    const float ny = (static_cast<float>(y) + motion_dy) / static_cast<float>(std::max(1u, h));
    for (std::uint32_t x = 0u; x < w; ++x) {
      const float nx = (static_cast<float>(x) + motion_dx) / static_cast<float>(std::max(1u, w));
      float r = bg_r, g = bg_g, b = bg_b;
      if (kind == 0) {
        // High-frequency OCR document lines + glyph-like hash blocks
        const std::uint32_t line_y = y % 14u;
        const std::uint32_t cell_x = x / 7u;
        const std::uint32_t cell_y = y / 14u;
        const std::uint64_t gh =
            (static_cast<std::uint64_t>(cell_x) * 2654435761ull) ^
            (static_cast<std::uint64_t>(cell_y) * 2246822519ull) ^ seed;
        const bool in_margin = (x < w / 12u || x > (w * 11u) / 12u || y < h / 14u);
        if (!in_margin && line_y >= 3u && line_y <= 10u && (gh & 7u) < 5u) {
          const std::uint32_t gx = x % 7u;
          const std::uint32_t gy = line_y - 3u;
          const bool stroke = (((gh >> ((gx + gy * 3u) & 31u)) & 1u) != 0u) && (gx < 5u);
          if (stroke) {
            r = 0.08f;
            g = 0.09f;
            b = 0.12f;
          }
        }
        if (y == h / 8u || y == (h * 7u) / 8u) {
          r = 0.25f;
          g = 0.28f;
          b = 0.35f;
        }
      } else if (kind == 1) {
        // Chart / UI wireframe: grid lines + bars + colored panels
        const bool grid = ((x % 24u) == 0u || (y % 24u) == 0u);
        r = grid ? 0.80f : 0.96f;
        g = grid ? 0.82f : 0.97f;
        b = grid ? 0.86f : 0.99f;
        const std::uint32_t bar = (x * 8u) / std::max(1u, w);
        const float bar_h = 0.2f + 0.65f * std::fabs(std::sin(static_cast<float>(bar + 1u) * 1.37f + p0));
        if ((x % (std::max(8u, w / 8u))) > 3u && (1.0f - ny) < bar_h && ny > 0.15f) {
          r = (bar & 1u) ? 0.16f : 0.84f;
          g = (bar & 2u) ? 0.58f : 0.30f;
          b = (bar & 4u) ? 0.78f : 0.22f;
        }
        if (std::fabs(ny - (0.5f + 0.25f * std::sin(nx * 10.0f + p1))) < 0.015f) {
          r = 0.05f;
          g = 0.10f;
          b = 0.18f;
        }
      } else {
        // Photo / video scene: smooth multi-band illumination + Gabor texture + shapes
        const float gabor =
            0.5f + 0.5f * std::sin(6.283185f * (nx * f0 + ny * 0.5f * f1) + p0) *
                              std::cos(6.283185f * (ny * f0 - nx * 0.4f * f1) + p1);
        const float dx = nx - (0.35f + 0.3f * std::sin(p0));
        const float dy = ny - (0.40f + 0.25f * std::cos(p1));
        const float rad = std::sqrt(dx * dx + dy * dy);
        const float blob = std::exp(-rad * rad * 18.0f);
        r = std::clamp(0.25f + 0.45f * nx + 0.22f * gabor + 0.35f * blob, 0.0f, 1.0f);
        g = std::clamp(0.20f + 0.50f * ny + 0.20f * (1.0f - gabor) + 0.15f * blob, 0.0f, 1.0f);
        b = std::clamp(0.30f + 0.35f * (1.0f - nx * ny) + 0.25f * std::sin(rad * 22.0f + p0), 0.0f, 1.0f);
      }
      const std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 3u;
      img.rgb_f32[idx + 0u] = r;
      img.rgb_f32[idx + 1u] = g;
      img.rgb_f32[idx + 2u] = b;
    }
  }
  return img;
}

inline void build_vit_calib_and_holdout(const BiweavePackModel& model,
                                        const BiweavePackOptions& opts,
                                        std::vector<PrecomputedClip>& out_calib,
                                        std::vector<PrecomputedClip>& out_holdout,
                                        std::size_t n_threads) {
  out_calib.clear();
  out_holdout.clear();
  const auto& cfg = model.vit_cfg;
  const std::int64_t min_px = static_cast<std::int64_t>(cfg.spatial_unit_px()) * cfg.spatial_unit_px();
  const std::int64_t max_px = std::max(min_px, opts.calib_max_pixels);

  std::vector<biweave_vision::PreprocessedBiweaveClip> raw_clips;
  if (!opts.calib_dir.empty() && std::filesystem::is_directory(opts.calib_dir)) {
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(opts.calib_dir)) {
      if (entry.is_regular_file()) files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());
    std::map<std::string, std::filesystem::path> f0_pairs;
    std::vector<std::filesystem::path> singles;
    for (const auto& f : files) {
      const std::string stem = f.stem().string();
      if (stem.size() > 3u && stem.ends_with("_f0")) {
        f0_pairs[stem.substr(0u, stem.size() - 3u)] = f;
      } else if (stem.size() > 3u && stem.ends_with("_f1")) {
        const std::string key = stem.substr(0u, stem.size() - 3u);
        auto it = f0_pairs.find(key);
        if (it != f0_pairs.end()) {
          gemma4::ImageBuffer im0, im1;
          if (load_image_file(it->second, im0) && load_image_file(f, im1)) {
            std::array<gemma4::ImageBuffer, 2> pair = {std::move(im0), std::move(im1)};
            raw_clips.push_back(biweave_vision::preprocess_biweave_video_frames(pair, cfg, max_px, min_px));
          }
          f0_pairs.erase(it);
        }
      } else {
        singles.push_back(f);
      }
    }
    for (const auto& [_, f] : f0_pairs) singles.push_back(f);
    for (const auto& f : singles) {
      gemma4::ImageBuffer im;
      if (load_image_file(f, im)) {
        raw_clips.push_back(biweave_vision::preprocess_biweave_image(im, cfg, max_px, min_px));
      }
    }
  }

  const bool is_tiny = (cfg.hidden_size < 512);
  const std::int32_t want_calib = (opts.calib_clips > 0) ? opts.calib_clips : (is_tiny ? 6 : 16);
  const std::int32_t want_hold = (opts.holdout_clips > 0) ? opts.holdout_clips : (is_tiny ? 3 : 6);
  const std::uint32_t base_u = static_cast<std::uint32_t>(cfg.spatial_unit_px());

  const std::array<std::pair<std::uint32_t, std::uint32_t>, 6> aspects = {{
      {is_tiny ? base_u * 2u : 256u, is_tiny ? base_u * 2u : 256u},
      {is_tiny ? base_u * 3u : 320u, is_tiny ? base_u * 2u : 192u},
      {is_tiny ? base_u * 2u : 192u, is_tiny ? base_u * 3u : 320u},
      {is_tiny ? base_u * 4u : 384u, is_tiny ? base_u * 2u : 160u},
      {is_tiny ? base_u * 2u : 224u, is_tiny ? base_u * 2u : 288u},
      {is_tiny ? base_u * 2u : 256u, is_tiny ? base_u * 2u : 256u},
  }};

  auto make_synth = [&](std::int32_t idx, std::uint64_t seed_base) {
    const auto [w, h] = aspects[static_cast<std::size_t>(idx) % aspects.size()];
    const int kind = idx % 4;
    if (kind == 3) {
      // 2-frame video pair with spatial pan/motion
      std::array<gemma4::ImageBuffer, 2> pair = {
          generate_diverse_synthetic_image(w, h, 2, seed_base + static_cast<std::uint64_t>(idx) * 101ull, 0.0f, 0.0f),
          generate_diverse_synthetic_image(w, h, 2, seed_base + static_cast<std::uint64_t>(idx) * 101ull, 9.0f, -6.0f),
      };
      return biweave_vision::preprocess_biweave_video_frames(pair, cfg, max_px, min_px);
    }
    auto im = generate_diverse_synthetic_image(w, h, kind, seed_base + static_cast<std::uint64_t>(idx) * 97ull);
    return biweave_vision::preprocess_biweave_image(im, cfg, max_px, min_px);
  };

  if (raw_clips.size() >= 2u) {
    const std::size_t n_hold = std::max<std::size_t>(1u, raw_clips.size() / 4u);
    const std::size_t n_cal = raw_clips.size() - n_hold;
    for (std::size_t i = 0u; i < n_cal; ++i) {
      out_calib.push_back(precompute_vit_clip(model, raw_clips[i], n_threads));
    }
    for (std::size_t i = n_cal; i < raw_clips.size(); ++i) {
      out_holdout.push_back(precompute_vit_clip(model, raw_clips[i], n_threads));
    }
    return;
  }

  for (std::int32_t i = 0; i < want_calib; ++i) {
    out_calib.push_back(precompute_vit_clip(model, make_synth(i, 0xC011B001ull), n_threads));
  }
  for (std::int32_t i = 0; i < want_hold; ++i) {
    out_holdout.push_back(precompute_vit_clip(model, make_synth(i, 0x401D0001ull), n_threads));
  }
}

// Deterministic diverse 16 kHz mono audio generator:
//   kind 0 = multi-formant speech-like harmonic train + syllable envelope + consonant bursts
//   kind 1 = music / polyphonic chord progression + rhythmic percussion
//   kind 2 = speech + broadband/pink noise mixture
//   kind 3 = short burst + trailing silence (exercises AST padded tail patches)
//   kind 4 = quiet low-energy ambient + soft tonal hum
[[nodiscard]] inline std::vector<float> generate_diverse_synthetic_audio(
    double duration_sec, int kind, std::uint64_t seed, std::uint32_t sr = 16000u) {
  const std::size_t n = std::max<std::size_t>(
      400u, static_cast<std::size_t>(std::llround(duration_sec * static_cast<double>(sr))));
  std::vector<float> pcm(n, 0.0f);
  std::uint64_t st = seed ^ 0x517CC1B727220A95ull;
  auto rand_sym = [&]() -> double {
    return static_cast<double>(dory2_fitq2::splitmix64_next(st) >> 11u) * (2.0 / 9007199254740992.0) - 1.0;
  };
  constexpr double kTwoPi = 6.28318530717958647692;
  const double f0 = 110.0 + 180.0 * (0.5 + 0.5 * rand_sym());
  const double syl_hz = 2.5 + 3.0 * (0.5 + 0.5 * rand_sym());
  double pink = 0.0;

  for (std::size_t i = 0u; i < n; ++i) {
    const double t = static_cast<double>(i) / static_cast<double>(sr);
    const double white = rand_sym();
    pink = 0.92 * pink + 0.08 * white;
    double v = 0.0;
    if (kind == 0 || kind == 2) {
      const double env = std::max(0.0, 0.55 + 0.45 * std::sin(kTwoPi * syl_hz * t));
      const double pitch = f0 * (1.0 + 0.08 * std::sin(kTwoPi * 1.2 * t));
      const double f1 = 550.0 + 250.0 * std::sin(kTwoPi * 0.9 * t);
      const double f2 = 1650.0 + 550.0 * std::cos(kTwoPi * 1.4 * t);
      const double f3 = 2750.0 + 300.0 * std::sin(kTwoPi * 0.6 * t);
      const double voice =
          0.35 * std::sin(kTwoPi * pitch * t) +
          0.25 * std::sin(kTwoPi * 2.0 * pitch * t) +
          0.20 * std::sin(kTwoPi * f1 * t) +
          0.14 * std::sin(kTwoPi * f2 * t) +
          0.08 * std::sin(kTwoPi * f3 * t);
      const double fric = (std::sin(kTwoPi * (syl_hz * 1.7) * t) > 0.85) ? (0.12 * white) : 0.0;
      v = env * voice + fric;
      if (kind == 2) v = 0.72 * v + 0.18 * pink + 0.06 * white;
    } else if (kind == 1) {
      const double beat = std::exp(-std::fmod(t, 0.5) * 14.0);
      const double root = (std::fmod(t, 2.0) < 1.0) ? 261.63 : 329.63;
      const double vib = 1.0 + 0.008 * std::sin(kTwoPi * 5.5 * t);
      v = 0.25 * std::sin(kTwoPi * root * vib * t) +
          0.20 * std::sin(kTwoPi * root * 1.25 * vib * t) +
          0.18 * std::sin(kTwoPi * root * 1.50 * vib * t) +
          0.12 * std::sin(kTwoPi * root * 2.00 * t) +
          0.22 * beat * std::sin(kTwoPi * 95.0 * t);
    } else if (kind == 3) {
      if (t < duration_sec * 0.35) {
        const double env = std::sin(3.141592653589793 * t / (duration_sec * 0.35));
        v = env * (0.35 * std::sin(kTwoPi * 380.0 * t) + 0.20 * std::sin(kTwoPi * 1140.0 * t) +
                   0.05 * white);
      } else {
        v = 0.0;
      }
    } else {
      v = 0.015 * pink + 0.008 * std::sin(kTwoPi * 120.0 * t) + 0.005 * white;
    }
    pcm[i] = static_cast<float>(std::clamp(v, -0.98, 0.98));
  }
  return pcm;
}

inline void load_wav_clips_from_dir(const std::filesystem::path& dir,
                                    std::uint32_t target_sr,
                                    double max_sec,
                                    std::vector<std::vector<float>>& out_waves) {
  if (dir.empty() || !std::filesystem::is_directory(dir)) return;
  std::vector<std::filesystem::path> files;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (!entry.is_regular_file()) continue;
    std::string ext = entry.path().extension().string();
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (ext == ".wav") files.push_back(entry.path());
  }
  std::sort(files.begin(), files.end());
  const std::size_t max_samples =
      static_cast<std::size_t>(std::llround(max_sec * static_cast<double>(target_sr)));
  for (const auto& f : files) {
    std::ifstream ifs(f, std::ios::binary);
    if (!ifs) continue;
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(ifs)),
                                    std::istreambuf_iterator<char>());
    gemma4::AudioBuffer ab;
    int http_st = 0;
    std::string err;
    if (!gemma4::decode_wav(bytes, ab, http_st, err) || ab.mono_f32.empty()) continue;
    std::vector<float> wave =
        gemma4::detail::resample_lanczos3(ab.mono_f32, ab.sample_rate, target_sr);
    for (std::size_t off = 0u; off < wave.size(); off += max_samples) {
      const std::size_t take = std::min(max_samples, wave.size() - off);
      if (take < target_sr / 4u) continue;
      out_waves.emplace_back(wave.begin() + static_cast<std::ptrdiff_t>(off),
                             wave.begin() + static_cast<std::ptrdiff_t>(off + take));
    }
  }
}

inline void build_audio_calib_and_holdout(const BiweavePackModel& model,
                                          const BiweavePackOptions& opts,
                                          std::vector<PrecomputedClip>& out_calib,
                                          std::vector<PrecomputedClip>& out_holdout,
                                          std::size_t n_threads) {
  out_calib.clear();
  out_holdout.clear();
  const bool is_ast = (model.arch == BiweaveArch::Ast);
  const std::uint32_t sr =
      static_cast<std::uint32_t>(is_ast ? model.ast_cfg.sampling_rate : model.aut_cfg.sample_rate_hz);
  const double max_sec = is_ast ? 10.0 : 8.0;
  const bool is_tiny = (model.hidden_size < 512);

  std::vector<std::vector<float>> loaded;
  load_wav_clips_from_dir(opts.calib_dir, sr, max_sec, loaded);

  auto to_clip = [&](const std::vector<float>& w) -> PrecomputedClip {
    if (is_ast) return precompute_ast_clip(model, w, n_threads);
    const auto mel = biweave_audio::compute_whisper_log_mel_128(w, model.aut_cfg);
    return precompute_aut_clip(model, mel);
  };

  if (loaded.size() >= 2u) {
    const std::size_t n_hold = std::max<std::size_t>(1u, loaded.size() / 4u);
    const std::size_t n_cal = loaded.size() - n_hold;
    for (std::size_t i = 0u; i < n_cal; ++i) out_calib.push_back(to_clip(loaded[i]));
    for (std::size_t i = n_cal; i < loaded.size(); ++i) out_holdout.push_back(to_clip(loaded[i]));
    return;
  }

  const std::int32_t want_calib = (opts.calib_clips > 0) ? opts.calib_clips : (is_tiny ? 6 : 16);
  const std::int32_t want_hold = (opts.holdout_clips > 0) ? opts.holdout_clips : (is_tiny ? 4 : 8);
  const std::array<double, 5> durs = is_tiny
                                         ? std::array<double, 5>{0.45, 0.30, 0.55, 0.25, 0.40}
                                         : std::array<double, 5>{8.0, 5.0, 8.0, 3.2, 6.0};
  for (std::int32_t i = 0; i < want_calib; ++i) {
    const auto w = generate_diverse_synthetic_audio(
        durs[static_cast<std::size_t>(i) % durs.size()], i % 5,
        0xA0D10C01ull + static_cast<std::uint64_t>(i) * 131ull, sr);
    out_calib.push_back(to_clip(w));
  }
  for (std::int32_t i = 0; i < want_hold; ++i) {
    const auto w = generate_diverse_synthetic_audio(
        durs[static_cast<std::size_t>(i + 1) % durs.size()], i % 5,
        0xA0D10401ull + static_cast<std::uint64_t>(i) * 173ull, sr);
    out_holdout.push_back(to_clip(w));
  }
}

// ============================================================================
// 8. Teacher Hessian Collection, Cut-1 Probe, CA Planner & SC Drift Healing
// ============================================================================

struct MatrixHessian {
  bool is_blk128 = false;
  std::vector<double> data;  // [cols * cols] or [(cols/128) * 128 * 128]
};

inline void collect_teacher_hessians(const BiweavePackModel& model,
                                     const std::vector<PrecomputedClip>& calib_clips,
                                     std::vector<MatrixHessian>& out_hessians,
                                     std::vector<std::vector<std::vector<float>>>& out_layer_inputs,
                                     std::vector<std::vector<float>>& out_teacher_outputs,
                                     std::size_t n_threads) {
  const std::size_t n_mat = model.matrices.size();
  out_hessians.resize(n_mat);
  for (std::size_t m = 0u; m < n_mat; ++m) {
    const auto& sp = model.matrices[m];
    out_hessians[m].is_blk128 = sp.use_blk128_ldlq;
    if (sp.use_blk128_ldlq) {
      out_hessians[m].data.assign((static_cast<std::size_t>(sp.cols) / 128u) * 128u * 128u, 0.0);
    } else {
      out_hessians[m].data.assign(static_cast<std::size_t>(sp.cols) * sp.cols, 0.0);
    }
  }

  const std::size_t n_clips = calib_clips.size();
  const std::size_t L = static_cast<std::size_t>(model.num_layers);
  const std::size_t D = static_cast<std::size_t>(model.hidden_size);
  const std::size_t F = static_cast<std::size_t>(model.intermediate_size_padded);
  const std::size_t H = static_cast<std::size_t>(model.num_heads);
  const std::size_t HD = static_cast<std::size_t>(model.head_dim);

  out_layer_inputs.assign(n_clips, std::vector<std::vector<float>>(L));
  out_teacher_outputs.resize(n_clips);

  auto accum_mat = [&](std::size_t mat_idx, const float* x, std::size_t S, const float* tw) {
    auto& hm = out_hessians[mat_idx];
    const std::size_t K = model.matrices[mat_idx].cols;
    if (hm.is_blk128) {
      accumulate_hessian_blk128(x, S, K, tw, hm.data.data(), n_threads);
    } else {
      accumulate_hessian_full(x, S, K, tw, hm.data.data(), n_threads);
    }
  };

  for (std::size_t ci = 0u; ci < n_clips; ++ci) {
    const auto& clip = calib_clips[ci];
    const std::size_t S = static_cast<std::size_t>(clip.seq_len);
    const float* tw = clip.token_weights.empty() ? nullptr : clip.token_weights.data();

    std::vector<float> cur;
    if (model.entry_mat_idx >= 0) {
      accum_mat(static_cast<std::size_t>(model.entry_mat_idx), clip.entry_x.data(), S, tw);
    }
    model.run_entry(clip, nullptr, cur, n_threads);

    std::vector<float> norm_buf(S * D);
    std::vector<float> q_buf(S * D), k_buf(S * D), v_buf(S * D);
    std::vector<float> ctx_buf(S * D), proj_out(S * D), mlp_mid(S * F);

    for (std::size_t l = 0u; l < L; ++l) {
      out_layer_inputs[ci][l] = cur;
      const auto& blk = model.blocks[l];

      layer_norm_f32(cur.data(), blk.ln1_w.data(), blk.ln1_b.data(), S, D, model.layer_norm_eps,
                     norm_buf.data());
      // Q, K, V share the exact same input norm_buf: accumulate once into Q, copy to K and V.
      accum_mat(blk.q_mat, norm_buf.data(), S, tw);

      linear_nt_f32(norm_buf.data(), model.matrices[blk.q_mat].weight_f32.data(), blk.q_b.data(),
                    S, D, D, q_buf.data(), n_threads);
      linear_nt_f32(norm_buf.data(), model.matrices[blk.k_mat].weight_f32.data(), blk.k_b.data(),
                    S, D, D, k_buf.data(), n_threads);
      linear_nt_f32(norm_buf.data(), model.matrices[blk.v_mat].weight_f32.data(), blk.v_b.data(),
                    S, D, D, v_buf.data(), n_threads);

      if (model.use_rope) {
        biweave_vision::cpu_ops::apply_rope_rotate_half(
            q_buf.data(), clip.rope_cos.data(), clip.rope_sin.data(),
            static_cast<std::int32_t>(S), model.num_heads, model.head_dim);
        biweave_vision::cpu_ops::apply_rope_rotate_half(
            k_buf.data(), clip.rope_cos.data(), clip.rope_sin.data(),
            static_cast<std::int32_t>(S), model.num_heads, model.head_dim);
      }

      segmented_sdpa_f32(q_buf.data(), k_buf.data(), v_buf.data(), clip.cu_seqlens, S, D, H, HD,
                         ctx_buf.data());

      accum_mat(blk.o_mat, ctx_buf.data(), S, tw);
      linear_nt_f32(ctx_buf.data(), model.matrices[blk.o_mat].weight_f32.data(), blk.o_b.data(),
                    S, D, D, proj_out.data(), n_threads);
      for (std::size_t i = 0u; i < S * D; ++i) cur[i] += proj_out[i];

      layer_norm_f32(cur.data(), blk.ln2_w.data(), blk.ln2_b.data(), S, D, model.layer_norm_eps,
                     norm_buf.data());
      accum_mat(blk.fc1_mat, norm_buf.data(), S, tw);
      linear_nt_f32(norm_buf.data(), model.matrices[blk.fc1_mat].weight_f32.data(), blk.fc1_b.data(),
                    S, F, D, mlp_mid.data(), n_threads);
      if (model.ffn_act == FfnActKind::GeluPytorchTanh) {
        for (float& v : mlp_mid) v = biweave_vision::detail::gelu_pytorch_tanh(v);
      } else {
        ast::detail::gelu_exact_inplace(mlp_mid.data(), S * F);
      }
      accum_mat(blk.fc2_mat, mlp_mid.data(), S, tw);
      linear_nt_f32(mlp_mid.data(), model.matrices[blk.fc2_mat].weight_f32.data(), blk.fc2_b.data(),
                    S, D, F, proj_out.data(), n_threads);
      for (std::size_t i = 0u; i < S * D; ++i) cur[i] += proj_out[i];
    }

    if (model.arch == BiweaveArch::Qwen3Aut && model.aut_has_native_proj &&
        model.head_proj1_idx >= 0 && model.head_proj2_idx >= 0) {
      std::vector<float> normed(S * D);
      layer_norm_f32(cur.data(), model.final_ln_w.data(), model.final_ln_b.data(), S, D,
                     model.layer_norm_eps, normed.data());
      accum_mat(static_cast<std::size_t>(model.head_proj1_idx), normed.data(), S, tw);
      const auto& m1 = model.matrices[static_cast<std::size_t>(model.head_proj1_idx)];
      std::vector<float> mid(S * m1.rows);
      linear_nt_f32(normed.data(), m1.weight_f32.data(), model.aut_proj1_b.data(),
                    S, m1.rows, m1.cols, mid.data(), n_threads);
      ast::detail::gelu_exact_inplace(mid.data(), mid.size());
      accum_mat(static_cast<std::size_t>(model.head_proj2_idx), mid.data(), S, tw);
    }

    std::size_t out_r = 0u, out_d = 0u;
    model.run_post_head(clip, cur, nullptr, out_teacher_outputs[ci], out_r, out_d, n_threads);
  }

  // Copy shared Q Hessian into K and V for each layer.
  for (std::size_t l = 0u; l < L; ++l) {
    const auto& blk = model.blocks[l];
    out_hessians[blk.k_mat].data = out_hessians[blk.q_mat].data;
    out_hessians[blk.v_mat].data = out_hessians[blk.q_mat].data;
  }
}

[[nodiscard]] inline std::vector<Dory2MatFormat> tiers_for_matrix(const QuantMatrixSpec& sp) {
  static constexpr std::array<Dory2MatFormat, 6> kAll = {
      Dory2MatFormat::Fitq2T2,   Dory2MatFormat::Fitq2T2p5, Dory2MatFormat::Fitq2T3,
      Dory2MatFormat::Fitq2T3p5, Dory2MatFormat::Fitq2T5p5, Dory2MatFormat::Q8_0,
  };
  const double floor_bpw = dory2_fitq2::dory2_format_nominal_bpw(sp.min_format);
  std::vector<Dory2MatFormat> out;
  for (Dory2MatFormat f : kAll) {
    if (dory2_fitq2::dory2_format_nominal_bpw(f) + 1e-9 >= floor_bpw) out.push_back(f);
  }
  return out;
}

inline bool build_quant_bank_and_cut1(
    const BiweavePackModel& model,
    const std::vector<PrecomputedClip>& calib_clips,
    const std::vector<MatrixHessian>& hessians,
    const std::vector<std::vector<std::vector<float>>>& layer_inputs,
    const std::vector<std::vector<float>>& teacher_outputs,
    const BiweavePackOptions& opts,
    std::vector<MatrixBankEntry>& out_bank,
    std::string& err) {
  const std::size_t n_mat = model.matrices.size();
  const std::size_t n_threads = resolve_threads(opts.num_threads);
  Fitq2QuantOptions qopts;
  qopts.beam_width = opts.beam_width;
  qopts.row_scale_refit = true;
  qopts.damp_candidates = opts.damp_candidates;

  out_bank.resize(n_mat);
  for (std::size_t m = 0u; m < n_mat; ++m) {
    const auto& sp = model.matrices[m];
    auto& be = out_bank[m];
    be.name = sp.name;
    be.layer = sp.layer;
    be.rows = sp.rows;
    be.cols = sp.cols;
    be.suh_seed = sp.suh_seed;
    be.use_blk128_ldlq = sp.use_blk128_ldlq;
    be.min_format = sp.min_format;
  }

  // Phase A: Select optimal Hessian Cholesky damping per matrix on the fast split-Viterbi
  // anchor tier (T3p5, or min_format if > T3p5 such as conv_out T5p5).
  std::vector<Dory2MatFormat> anchor_fmt(n_mat, Dory2MatFormat::Fitq2T3p5);
  std::vector<double> best_damp(n_mat, opts.damp_candidates.empty() ? 1e-2 : opts.damp_candidates.front());
  std::vector<std::vector<std::uint8_t>> anchor_blobs(n_mat);
  std::vector<Dory2BankMetric> anchor_metrics(n_mat);
  std::atomic<bool> failed{false};
  std::string first_err;
  std::atomic<bool> err_taken{false};

  for (std::size_t m = 0u; m < n_mat; ++m) {
    const auto tiers = tiers_for_matrix(model.matrices[m]);
    Dory2MatFormat af = tiers.front();
    for (Dory2MatFormat f : tiers) {
      if (f == Dory2MatFormat::Fitq2T3p5) {
        af = f;
        break;
      }
    }
    anchor_fmt[m] = af;
  }

  parallel_for_dynamic(n_mat, n_threads, [&](std::size_t m) {
    if (failed.load(std::memory_order_relaxed)) return;
    const auto& sp = model.matrices[m];
    const auto& hm = hessians[m];
    const double* hf = hm.is_blk128 ? nullptr : hm.data.data();
    const double* hb = hm.is_blk128 ? hm.data.data() : nullptr;
    std::string local_err;
    if (!quantize_matrix_format(sp.weight_f32.data(), sp.rows, sp.cols, anchor_fmt[m], sp.suh_seed,
                                hf, hb, qopts, anchor_blobs[m], anchor_metrics[m], local_err, 1u)) {
      failed.store(true, std::memory_order_relaxed);
      if (!err_taken.exchange(true)) first_err = local_err;
    } else {
      anchor_metrics[m].name = sp.name;
      if (anchor_metrics[m].selected_damp > 0.0) best_damp[m] = anchor_metrics[m].selected_damp;
    }
  });
  if (failed.load()) {
    err = first_err;
    return false;
  }
  for (std::size_t m = 0u; m < n_mat; ++m) {
    out_bank[m].tiers[anchor_fmt[m]] = std::move(anchor_metrics[m]);
    out_bank[m].blobs[anchor_fmt[m]] = std::move(anchor_blobs[m]);
  }

  // Phase B: Quantize all remaining (matrix, tier) pairs in parallel using each matrix's
  // winning Hessian damping (3x faster on SyAv T2/T2p5/T3 with identical regularization).
  struct Job {
    std::size_t mat_idx = 0u;
    Dory2MatFormat fmt = Dory2MatFormat::Fitq2T3;
  };
  std::vector<Job> jobs;
  for (std::size_t m = 0u; m < n_mat; ++m) {
    for (Dory2MatFormat f : tiers_for_matrix(model.matrices[m])) {
      if (f != anchor_fmt[m]) jobs.push_back({m, f});
    }
  }
  std::vector<std::vector<std::uint8_t>> job_blobs(jobs.size());
  std::vector<Dory2BankMetric> job_metrics(jobs.size());

  const std::size_t inner_threads =
      (jobs.size() < n_threads)
          ? std::max<std::size_t>(1u, n_threads / std::max<std::size_t>(1u, jobs.size()))
          : 1u;
  parallel_for_dynamic(jobs.size(), n_threads, [&](std::size_t ji) {
    if (failed.load(std::memory_order_relaxed)) return;
    const auto& j = jobs[ji];
    const auto& sp = model.matrices[j.mat_idx];
    const auto& hm = hessians[j.mat_idx];
    const double* hf = hm.is_blk128 ? nullptr : hm.data.data();
    const double* hb = hm.is_blk128 ? hm.data.data() : nullptr;
    Fitq2QuantOptions fixed_qopts = qopts;
    fixed_qopts.damp_candidates = {best_damp[j.mat_idx]};
    std::string local_err;
    if (!quantize_matrix_format(sp.weight_f32.data(), sp.rows, sp.cols, j.fmt, sp.suh_seed,
                                hf, hb, fixed_qopts, job_blobs[ji], job_metrics[ji], local_err,
                                inner_threads)) {
      failed.store(true, std::memory_order_relaxed);
      if (!err_taken.exchange(true)) first_err = local_err;
    } else {
      job_metrics[ji].name = sp.name;
    }
  });
  if (failed.load()) {
    err = first_err;
    return false;
  }
  for (std::size_t ji = 0u; ji < jobs.size(); ++ji) {
    auto& be = out_bank[jobs[ji].mat_idx];
    be.tiers[jobs[ji].fmt] = std::move(job_metrics[ji]);
    be.blobs[jobs[ji].fmt] = std::move(job_blobs[ji]);
  }

  // Stage 2: Cut-1 end-to-end output perturbation probe on a representative probe subset.
  const std::size_t n_probe = std::min<std::size_t>(calib_clips.size(), 4u);
  double teacher_norm2 = 0.0;
  for (std::size_t ci = 0u; ci < n_probe; ++ci) {
    for (float v : teacher_outputs[ci]) teacher_norm2 += static_cast<double>(v) * v;
  }
  const double inv_tnorm2 = 1.0 / std::max(1e-12, teacher_norm2);

  std::vector<double> raw_sens(n_mat, 1.0);
  parallel_for_dynamic(n_mat, n_threads, [&](std::size_t m) {
    const auto& sp = model.matrices[m];
    const auto& be = out_bank[m];
    const Dory2MatFormat probe_fmt =
        (be.blobs.find(Dory2MatFormat::Fitq2T3) != be.blobs.end()) ? Dory2MatFormat::Fitq2T3
                                                                   : sp.min_format;
    std::vector<float> deq_w;
    std::string derr;
    if (!dequantize_matrix_format(probe_fmt, be.blobs.at(probe_fmt), sp.rows, sp.cols, deq_w, derr)) {
      return;
    }
    std::vector<const float*> ov(n_mat, nullptr);
    ov[m] = deq_w.data();

    const std::int32_t start_l = (sp.layer < 0) ? -1 : std::min(sp.layer, model.num_layers);
    double diff2 = 0.0;
    for (std::size_t ci = 0u; ci < n_probe; ++ci) {
      std::vector<float> y_probe;
      std::size_t r = 0u, d = 0u;
      if (start_l < 0) {
        model.run_from_layer(-1, calib_clips[ci], {}, &ov, y_probe, r, d, 1u);
      } else if (start_l < model.num_layers) {
        model.run_from_layer(start_l, calib_clips[ci], layer_inputs[ci][static_cast<std::size_t>(start_l)],
                             &ov, y_probe, r, d, 1u);
      } else {
        // Post-transformer head (proj1/proj2): start from last block output.
        std::vector<float> last_h;
        model.run_block(model.num_layers - 1, calib_clips[ci],
                        layer_inputs[ci][static_cast<std::size_t>(model.num_layers - 1)],
                        nullptr, last_h, 1u);
        model.run_post_head(calib_clips[ci], last_h, &ov, y_probe, r, d, 1u);
      }
      const auto& y_ref = teacher_outputs[ci];
      for (std::size_t k = 0u; k < y_ref.size() && k < y_probe.size(); ++k) {
        const double df = static_cast<double>(y_probe[k]) - static_cast<double>(y_ref[k]);
        diff2 += df * df;
      }
    }
    const double delta_m = diff2 * inv_tnorm2;
    out_bank[m].cut1_delta_mse = delta_m;
    const double rel_e = std::max(1e-12, be.tiers.at(probe_fmt).rel_err);
    raw_sens[m] = std::max(1e-12, delta_m / rel_e);
  });

  double sum_s = 0.0;
  for (double s : raw_sens) sum_s += s;
  const double mean_s = (n_mat > 0u && sum_s > 0.0) ? (sum_s / static_cast<double>(n_mat)) : 1.0;
  for (std::size_t m = 0u; m < n_mat; ++m) {
    out_bank[m].sensitivity = std::clamp(raw_sens[m] / mean_s, 0.1, 20.0);
  }
  return true;
}

// Plans per-matrix formats for a target string (`q8_0`, `t5p5`, `4.25`, `3.50`, `3.03`, ...)
// using measured bank rel_err + Cut-1 sensitivity + 1D CA Iso-Budget Bank Relaxation
// (rec_start = 0, rec_end = 0).
inline bool plan_biweave_target(const BiweavePackModel& model,
                                const std::vector<MatrixBankEntry>& bank,
                                std::string_view target_str,
                                bool enable_ca_relax,
                                double ca_valley_floor_bpw,
                                std::vector<Dory2MatFormat>& out_formats,
                                CaRelaxReport& out_ca_report,
                                double& out_planned_bpw,
                                std::string& err) {
  const std::size_t n_mat = bank.size();
  out_formats.assign(n_mat, Dory2MatFormat::Fitq2T3p5);
  out_ca_report = CaRelaxReport{};

  // Named uniform target (e.g. q8_0, t5p5, t3p5, t3, t2p5, t2)
  if (auto named = dory2_fitq2::dory2_format_from_name(target_str)) {
    std::uint64_t total_p = 0u;
    double total_bits = 0.0;
    for (std::size_t m = 0u; m < n_mat; ++m) {
      Dory2MatFormat chosen = *named;
      if (dory2_fitq2::dory2_format_nominal_bpw(chosen) <
          dory2_fitq2::dory2_format_nominal_bpw(bank[m].min_format)) {
        chosen = bank[m].min_format;
      }
      out_formats[m] = chosen;
      const std::uint64_t p = static_cast<std::uint64_t>(bank[m].rows) * bank[m].cols;
      total_p += p;
      total_bits += static_cast<double>(p) * dory2_fitq2::dory2_format_nominal_bpw(chosen);
    }
    out_planned_bpw = (total_p > 0u) ? (total_bits / static_cast<double>(total_p)) : 0.0;
    return true;
  }

  // Numeric target BPW
  double target_bpw = 0.0;
  try {
    std::size_t pos = 0u;
    target_bpw = std::stod(std::string(target_str), &pos);
    if (pos != target_str.size() || !std::isfinite(target_bpw) || target_bpw <= 0.0) {
      err = "invalid sweep target: " + std::string(target_str);
      return false;
    }
  } catch (...) {
    err = "invalid sweep target: " + std::string(target_str);
    return false;
  }

  // Build per-matrix sorted tier ladders respecting min_format.
  std::vector<std::vector<Dory2MatFormat>> ladders(n_mat);
  std::vector<std::size_t> cur_ti(n_mat, 0u);
  std::uint64_t total_p = 0u;
  double total_bits = 0.0;

  for (std::size_t m = 0u; m < n_mat; ++m) {
    ladders[m] = tiers_for_matrix(model.matrices[m]);
    // For high-BPW targets (>= 5.55), start at T5p5 so Q8_0 promotions can never starve T3p5 -> T5p5.
    // Otherwise start at T3p5 (or lowest allowed if min_format > start tier).
    const Dory2MatFormat preferred_start =
        (target_bpw >= 5.55) ? Dory2MatFormat::Fitq2T5p5 : Dory2MatFormat::Fitq2T3p5;
    std::size_t start_idx = 0u;
    bool found_preferred = false;
    for (std::size_t ti = 0u; ti < ladders[m].size(); ++ti) {
      if (ladders[m][ti] == preferred_start) {
        start_idx = ti;
        found_preferred = true;
        break;
      }
    }
    if (!found_preferred && preferred_start == Dory2MatFormat::Fitq2T5p5) {
      for (std::size_t ti = 0u; ti < ladders[m].size(); ++ti) {
        if (ladders[m][ti] == Dory2MatFormat::Fitq2T3p5) {
          start_idx = ti;
          break;
        }
      }
    }
    cur_ti[m] = start_idx;
    const std::uint64_t p = static_cast<std::uint64_t>(bank[m].rows) * bank[m].cols;
    total_p += p;
    total_bits += static_cast<double>(p) * dory2_fitq2::dory2_format_nominal_bpw(ladders[m][start_idx]);
  }

  const double target_bits = target_bpw * static_cast<double>(total_p);

  // Step down if starting bits > target_bits (greedy min marginal distortion per freed bit)
  while (total_p > 0u && total_bits > target_bits + 1e-6 * static_cast<double>(total_p)) {
    std::size_t best_m = n_mat;
    double best_cost = std::numeric_limits<double>::infinity();
    for (std::size_t m = 0u; m < n_mat; ++m) {
      if (cur_ti[m] == 0u) continue;
      const Dory2MatFormat f_cur = ladders[m][cur_ti[m]];
      const Dory2MatFormat f_dn = ladders[m][cur_ti[m] - 1u];
      const double dbpw =
          dory2_fitq2::dory2_format_nominal_bpw(f_cur) - dory2_fitq2::dory2_format_nominal_bpw(f_dn);
      const double e_cur = bank[m].tiers.at(f_cur).rel_err;
      const double e_dn = bank[m].tiers.at(f_dn).rel_err;
      const double cost = bank[m].sensitivity * std::max(1e-12, e_dn - e_cur) / dbpw;
      if (cost < best_cost) {
        best_cost = cost;
        best_m = m;
      }
    }
    if (best_m >= n_mat) break;
    const Dory2MatFormat f_cur = ladders[best_m][cur_ti[best_m]];
    const Dory2MatFormat f_dn = ladders[best_m][cur_ti[best_m] - 1u];
    const double dbpw =
        dory2_fitq2::dory2_format_nominal_bpw(f_cur) - dory2_fitq2::dory2_format_nominal_bpw(f_dn);
    const std::uint64_t p = static_cast<std::uint64_t>(bank[best_m].rows) * bank[best_m].cols;
    cur_ti[best_m] -= 1u;
    total_bits -= static_cast<double>(p) * dbpw;
  }

  // Step up if bits < target_bits (greedy max distortion reduction per added bit)
  const double overshoot_slack = 0.05 * static_cast<double>(total_p);
  while (total_p > 0u && total_bits < target_bits - 1e-6 * static_cast<double>(total_p)) {
    std::size_t best_m = n_mat;
    double best_gain = -1.0;
    double best_add = 0.0;
    for (std::size_t m = 0u; m < n_mat; ++m) {
      if (cur_ti[m] + 1u >= ladders[m].size()) continue;
      const Dory2MatFormat f_cur = ladders[m][cur_ti[m]];
      const Dory2MatFormat f_up = ladders[m][cur_ti[m] + 1u];
      const double dbpw =
          dory2_fitq2::dory2_format_nominal_bpw(f_up) - dory2_fitq2::dory2_format_nominal_bpw(f_cur);
      const std::uint64_t p = static_cast<std::uint64_t>(bank[m].rows) * bank[m].cols;
      const double add_bits = static_cast<double>(p) * dbpw;
      if (total_bits + add_bits > target_bits + overshoot_slack) continue;
      const double e_cur = bank[m].tiers.at(f_cur).rel_err;
      const double e_up = bank[m].tiers.at(f_up).rel_err;
      const double gain = bank[m].sensitivity * std::max(0.0, e_cur - e_up) / dbpw;
      if (gain > best_gain) {
        best_gain = gain;
        best_m = m;
        best_add = add_bits;
      }
    }
    if (best_m >= n_mat) break;
    cur_ti[best_m] += 1u;
    total_bits += best_add;
  }

  // 1D CA Iso-Budget Bank Relaxation (feedforward encoder: rec_start = 0, rec_end = 0)
  if (enable_ca_relax && model.num_layers > 1) {
    std::vector<CaMatrixSlot> ca_slots;
    ca_slots.reserve(n_mat);
    for (std::size_t m = 0u; m < n_mat; ++m) {
      CaMatrixSlot sl;
      sl.name = bank[m].name;
      sl.layer = bank[m].layer;
      sl.param_count = static_cast<std::uint64_t>(bank[m].rows) * bank[m].cols;
      sl.sensitivity = bank[m].sensitivity;
      sl.tier_idx = cur_ti[m];
      sl.pinned = (bank[m].layer < 0 || bank[m].layer >= model.num_layers);
      for (Dory2MatFormat f : ladders[m]) {
        sl.tier_bpw.push_back(dory2_fitq2::dory2_format_nominal_bpw(f));
        sl.tier_rel_err.push_back(bank[m].tiers.at(f).rel_err);
      }
      ca_slots.push_back(std::move(sl));
    }
    CaRelaxOptions ca_opts;
    ca_opts.target_trunk_bpw = std::max(target_bpw, total_bits / static_cast<double>(total_p));
    ca_opts.valley_floor_bpw = std::min(ca_valley_floor_bpw, target_bpw + 0.15);
    ca_opts.n_layers = model.num_layers;
    ca_opts.rec_start = 0;
    ca_opts.rec_end = 0;

    out_ca_report = dory2_natural_forms::ca_relax_plan_on_bank(ca_slots, ca_opts);
    total_bits = 0.0;
    for (std::size_t m = 0u; m < n_mat; ++m) {
      cur_ti[m] = ca_slots[m].tier_idx;
      const std::uint64_t p = static_cast<std::uint64_t>(bank[m].rows) * bank[m].cols;
      total_bits += static_cast<double>(p) * dory2_fitq2::dory2_format_nominal_bpw(ladders[m][cur_ti[m]]);
    }
  }

  for (std::size_t m = 0u; m < n_mat; ++m) out_formats[m] = ladders[m][cur_ti[m]];
  out_planned_bpw = (total_p > 0u) ? (total_bits / static_cast<double>(total_p)) : 0.0;
  return true;
}

// Sequential Layer 0 -> L-1 Self-Calibrating (SC) Student-Activation Drift Healing:
// Walks teacher X_t and student X_s in lockstep; at each quantizable linear matrix m
// where X_s has upstream drift, fits W_sc via `apply_sc_student_drift_healing_blk128`,
// quantizes W_sc on student Hessian H_stu, and accepts Q(W_sc) strictly when it improves
// or matches unhealed Q(W_orig) on calibration activations (zero-regression guard).
inline bool run_sequential_sc_healing(
    const BiweavePackModel& model,
    const std::vector<PrecomputedClip>& calib_clips,
    const std::vector<Dory2MatFormat>& plan_formats,
    const std::vector<MatrixBankEntry>& bank,
    const BiweavePackOptions& opts,
    std::vector<std::vector<std::uint8_t>>& out_blobs,
    std::vector<std::vector<float>>& out_deq_weights,
    std::size_t& out_healed_accepted,
    std::size_t& out_healed_total,
    std::string& err) {
  const std::size_t n_mat = model.matrices.size();
  const std::size_t n_threads = resolve_threads(opts.num_threads);
  out_blobs.resize(n_mat);
  out_deq_weights.resize(n_mat);
  out_healed_accepted = 0u;
  out_healed_total = 0u;

  for (std::size_t m = 0u; m < n_mat; ++m) {
    out_blobs[m] = bank[m].blobs.at(plan_formats[m]);
    if (!dequantize_matrix_format(plan_formats[m], out_blobs[m],
                                  model.matrices[m].rows, model.matrices[m].cols,
                                  out_deq_weights[m], err)) {
      return false;
    }
  }
  if (!opts.enable_sc_heal || calib_clips.empty()) return true;

  Fitq2QuantOptions qopts;
  qopts.beam_width = opts.beam_width;
  qopts.row_scale_refit = true;
  qopts.damp_candidates = opts.damp_candidates;

  const std::size_t n_clips = calib_clips.size();
  const std::size_t L = static_cast<std::size_t>(model.num_layers);
  const std::size_t D = static_cast<std::size_t>(model.hidden_size);
  const std::size_t F = static_cast<std::size_t>(model.intermediate_size_padded);
  const std::size_t H = static_cast<std::size_t>(model.num_heads);
  const std::size_t HD = static_cast<std::size_t>(model.head_dim);

  std::vector<const float*> stu_ov(n_mat, nullptr);
  for (std::size_t m = 0u; m < n_mat; ++m) stu_ov[m] = out_deq_weights[m].data();

  // Initialize teacher & student layer-0 inputs (for AuT, conv_out introduces drift before L0!)
  std::vector<std::vector<float>> x_tea(n_clips), x_stu(n_clips);
  for (std::size_t ci = 0u; ci < n_clips; ++ci) {
    model.run_entry(calib_clips[ci], nullptr, x_tea[ci], n_threads);
    model.run_entry(calib_clips[ci], &stu_ov, x_stu[ci], n_threads);
  }

  std::atomic<std::size_t> sc_total_atom{0u};
  std::atomic<std::size_t> sc_acc_atom{0u};

  auto heal_one_matrix = [&](std::size_t m,
                             const std::vector<std::vector<float>>& xt_list,
                             const std::vector<std::vector<float>>& xs_list,
                             std::size_t local_threads,
                             std::string& local_err) -> bool {
    const auto& sp = model.matrices[m];
    const std::size_t K = sp.cols;
    const std::size_t R = sp.rows;
    const std::size_t n_blk = K / 128u;
    sc_total_atom.fetch_add(1u, std::memory_order_relaxed);

    std::vector<double> c_tx(n_blk * 128u * 128u, 0.0);
    std::vector<double> h_stu_blk(n_blk * 128u * 128u, 0.0);
    std::vector<double> h_stu_full;
    if (!sp.use_blk128_ldlq) h_stu_full.assign(K * K, 0.0);

    for (std::size_t ci = 0u; ci < n_clips; ++ci) {
      const std::size_t S = static_cast<std::size_t>(calib_clips[ci].seq_len);
      const float* tw = calib_clips[ci].token_weights.empty()
                            ? nullptr
                            : calib_clips[ci].token_weights.data();
      accumulate_sc_stats_blk128(xt_list[ci].data(), xs_list[ci].data(), S, K, tw,
                                 c_tx.data(), h_stu_blk.data(), local_threads);
      if (!sp.use_blk128_ldlq) {
        accumulate_hessian_full(xs_list[ci].data(), S, K, tw, h_stu_full.data(), local_threads);
      }
    }

    std::vector<float> w_sc;
    if (!dory2_natural_forms::apply_sc_student_drift_healing_blk128(
            sp.weight_f32.data(), sp.rows, sp.cols, c_tx.data(), h_stu_blk.data(), opts.sc_damp,
            w_sc)) {
      return true;  // keep baseline
    }
    // Preserve exact zero rows (e.g. ViT fc1 padded rows [F..F_pad))
    for (std::size_t r = 0u; r < R; ++r) {
      bool all_zero = true;
      const float* wr = sp.weight_f32.data() + r * K;
      for (std::size_t c = 0u; c < K; ++c) {
        if (wr[c] != 0.0f) {
          all_zero = false;
          break;
        }
      }
      if (all_zero) std::fill(w_sc.data() + r * K, w_sc.data() + (r + 1u) * K, 0.0f);
    }

    std::vector<std::uint8_t> cand_blob;
    Dory2BankMetric cand_metric;
    const double* hf = sp.use_blk128_ldlq ? nullptr : h_stu_full.data();
    const double* hb = sp.use_blk128_ldlq ? h_stu_blk.data() : nullptr;
    Fitq2QuantOptions sc_qopts = qopts;
    auto it_bm = bank[m].tiers.find(plan_formats[m]);
    if (it_bm != bank[m].tiers.end() && it_bm->second.selected_damp > 0.0) {
      sc_qopts.damp_candidates = {it_bm->second.selected_damp};
    }
    if (!quantize_matrix_format(w_sc.data(), sp.rows, sp.cols, plan_formats[m], sp.suh_seed,
                                hf, hb, sc_qopts, cand_blob, cand_metric, local_err, local_threads)) {
      return false;
    }
    std::vector<float> cand_deq;
    if (!dequantize_matrix_format(plan_formats[m], cand_blob, sp.rows, sp.cols, cand_deq, local_err)) {
      return false;
    }

    // Zero-regression calibration guard: accept cand_deq iff
    // || cand_deq @ X_s^T - W_orig @ X_t^T ||_W^2 <= || base_deq @ X_s^T - W_orig @ X_t^T ||_W^2.
    double err_base = 0.0;
    double err_cand = 0.0;
    for (std::size_t ci = 0u; ci < n_clips; ++ci) {
      const std::size_t S = static_cast<std::size_t>(calib_clips[ci].seq_len);
      const float* tw = calib_clips[ci].token_weights.empty()
                            ? nullptr
                            : calib_clips[ci].token_weights.data();
      std::vector<float> y_ref(S * R), y_base(S * R), y_cand(S * R);
      linear_nt_f32(xt_list[ci].data(), sp.weight_f32.data(), nullptr, S, R, K, y_ref.data(), local_threads);
      linear_nt_f32(xs_list[ci].data(), out_deq_weights[m].data(), nullptr, S, R, K, y_base.data(), local_threads);
      linear_nt_f32(xs_list[ci].data(), cand_deq.data(), nullptr, S, R, K, y_cand.data(), local_threads);
      for (std::size_t s = 0u; s < S; ++s) {
        const double w_s = (tw != nullptr) ? static_cast<double>(tw[s]) : 1.0;
        for (std::size_t r = 0u; r < R; ++r) {
          const double ref = y_ref[s * R + r];
          const double db = static_cast<double>(y_base[s * R + r]) - ref;
          const double dc = static_cast<double>(y_cand[s * R + r]) - ref;
          err_base += w_s * db * db;
          err_cand += w_s * dc * dc;
        }
      }
    }
    if (std::isfinite(err_cand) && err_cand <= err_base) {
      out_blobs[m] = std::move(cand_blob);
      out_deq_weights[m] = std::move(cand_deq);
      stu_ov[m] = out_deq_weights[m].data();
      sc_acc_atom.fetch_add(1u, std::memory_order_relaxed);
    }
    return true;
  };

  auto compute_sdpa = [&](const PrecomputedClip& clip, const std::vector<float>& q_buf,
                          const std::vector<float>& k_buf, const std::vector<float>& v_buf,
                          std::vector<float>& ctx_buf) {
    const std::size_t S = static_cast<std::size_t>(clip.seq_len);
    ctx_buf.resize(S * D);
    segmented_sdpa_f32(q_buf.data(), k_buf.data(), v_buf.data(), clip.cu_seqlens, S, D, H, HD,
                       ctx_buf.data());
  };

  for (std::size_t l = 0u; l < L; ++l) {
    const auto& blk = model.blocks[l];
    const bool has_upstream_drift = (l > 0u) || (model.entry_mat_idx >= 0);

    // 1. LN1 -> Q, K, V
    std::vector<std::vector<float>> ln1_t(n_clips), ln1_s(n_clips);
    for (std::size_t ci = 0u; ci < n_clips; ++ci) {
      const std::size_t S = static_cast<std::size_t>(calib_clips[ci].seq_len);
      ln1_t[ci].resize(S * D);
      ln1_s[ci].resize(S * D);
      layer_norm_f32(x_tea[ci].data(), blk.ln1_w.data(), blk.ln1_b.data(), S, D,
                     model.layer_norm_eps, ln1_t[ci].data());
      layer_norm_f32(x_stu[ci].data(), blk.ln1_w.data(), blk.ln1_b.data(), S, D,
                     model.layer_norm_eps, ln1_s[ci].data());
    }
    if (has_upstream_drift) {
      const std::array<std::size_t, 3> qkv_mats = {blk.q_mat, blk.k_mat, blk.v_mat};
      std::array<std::string, 3> qkv_errs;
      std::array<bool, 3> qkv_ok = {true, true, true};
      const std::size_t sub_th = std::max<std::size_t>(1u, n_threads / 3u);
      parallel_for_dynamic(3u, std::min<std::size_t>(3u, n_threads), [&](std::size_t k) {
        qkv_ok[k] = heal_one_matrix(qkv_mats[k], ln1_t, ln1_s, sub_th, qkv_errs[k]);
      });
      for (std::size_t k = 0u; k < 3u; ++k) {
        if (!qkv_ok[k]) {
          err = qkv_errs[k];
          return false;
        }
      }
    }

    // 2. Attention -> O
    std::vector<std::vector<float>> ctx_t(n_clips), ctx_s(n_clips);
    for (std::size_t ci = 0u; ci < n_clips; ++ci) {
      const auto& clip = calib_clips[ci];
      const std::size_t S = static_cast<std::size_t>(clip.seq_len);
      auto run_qkv_sdpa = [&](const std::vector<float>& ln_in,
                              const std::vector<const float*>* ov,
                              std::vector<float>& ctx_out) {
        std::vector<float> qb(S * D), kb(S * D), vb(S * D);
        linear_nt_f32(ln_in.data(), model.weight_ptr(blk.q_mat, ov), blk.q_b.data(), S, D, D, qb.data(), n_threads);
        linear_nt_f32(ln_in.data(), model.weight_ptr(blk.k_mat, ov), blk.k_b.data(), S, D, D, kb.data(), n_threads);
        linear_nt_f32(ln_in.data(), model.weight_ptr(blk.v_mat, ov), blk.v_b.data(), S, D, D, vb.data(), n_threads);
        if (model.use_rope) {
          biweave_vision::cpu_ops::apply_rope_rotate_half(
              qb.data(), clip.rope_cos.data(), clip.rope_sin.data(),
              static_cast<std::int32_t>(S), model.num_heads, model.head_dim);
          biweave_vision::cpu_ops::apply_rope_rotate_half(
              kb.data(), clip.rope_cos.data(), clip.rope_sin.data(),
              static_cast<std::int32_t>(S), model.num_heads, model.head_dim);
        }
        compute_sdpa(clip, qb, kb, vb, ctx_out);
      };
      run_qkv_sdpa(ln1_t[ci], nullptr, ctx_t[ci]);
      run_qkv_sdpa(ln1_s[ci], &stu_ov, ctx_s[ci]);
    }
    if (!heal_one_matrix(blk.o_mat, ctx_t, ctx_s, n_threads, err)) return false;

    for (std::size_t ci = 0u; ci < n_clips; ++ci) {
      const std::size_t S = static_cast<std::size_t>(calib_clips[ci].seq_len);
      std::vector<float> pt(S * D), ps(S * D);
      linear_nt_f32(ctx_t[ci].data(), model.weight_ptr(blk.o_mat, nullptr), blk.o_b.data(), S, D, D, pt.data(), n_threads);
      linear_nt_f32(ctx_s[ci].data(), model.weight_ptr(blk.o_mat, &stu_ov), blk.o_b.data(), S, D, D, ps.data(), n_threads);
      for (std::size_t i = 0u; i < S * D; ++i) {
        x_tea[ci][i] += pt[i];
        x_stu[ci][i] += ps[i];
      }
    }

    // 3. LN2 -> FC1
    std::vector<std::vector<float>> ln2_t(n_clips), ln2_s(n_clips);
    for (std::size_t ci = 0u; ci < n_clips; ++ci) {
      const std::size_t S = static_cast<std::size_t>(calib_clips[ci].seq_len);
      ln2_t[ci].resize(S * D);
      ln2_s[ci].resize(S * D);
      layer_norm_f32(x_tea[ci].data(), blk.ln2_w.data(), blk.ln2_b.data(), S, D,
                     model.layer_norm_eps, ln2_t[ci].data());
      layer_norm_f32(x_stu[ci].data(), blk.ln2_w.data(), blk.ln2_b.data(), S, D,
                     model.layer_norm_eps, ln2_s[ci].data());
    }
    if (!heal_one_matrix(blk.fc1_mat, ln2_t, ln2_s, n_threads, err)) return false;

    // 4. Act -> FC2
    std::vector<std::vector<float>> mid_t(n_clips), mid_s(n_clips);
    for (std::size_t ci = 0u; ci < n_clips; ++ci) {
      const std::size_t S = static_cast<std::size_t>(calib_clips[ci].seq_len);
      mid_t[ci].resize(S * F);
      mid_s[ci].resize(S * F);
      linear_nt_f32(ln2_t[ci].data(), model.weight_ptr(blk.fc1_mat, nullptr), blk.fc1_b.data(), S, F, D, mid_t[ci].data(), n_threads);
      linear_nt_f32(ln2_s[ci].data(), model.weight_ptr(blk.fc1_mat, &stu_ov), blk.fc1_b.data(), S, F, D, mid_s[ci].data(), n_threads);
      if (model.ffn_act == FfnActKind::GeluPytorchTanh) {
        for (float& v : mid_t[ci]) v = biweave_vision::detail::gelu_pytorch_tanh(v);
        for (float& v : mid_s[ci]) v = biweave_vision::detail::gelu_pytorch_tanh(v);
      } else {
        ast::detail::gelu_exact_inplace(mid_t[ci].data(), S * F);
        ast::detail::gelu_exact_inplace(mid_s[ci].data(), S * F);
      }
    }
    if (!heal_one_matrix(blk.fc2_mat, mid_t, mid_s, n_threads, err)) return false;

    for (std::size_t ci = 0u; ci < n_clips; ++ci) {
      const std::size_t S = static_cast<std::size_t>(calib_clips[ci].seq_len);
      std::vector<float> pt(S * D), ps(S * D);
      linear_nt_f32(mid_t[ci].data(), model.weight_ptr(blk.fc2_mat, nullptr), blk.fc2_b.data(), S, D, F, pt.data(), n_threads);
      linear_nt_f32(mid_s[ci].data(), model.weight_ptr(blk.fc2_mat, &stu_ov), blk.fc2_b.data(), S, D, F, ps.data(), n_threads);
      for (std::size_t i = 0u; i < S * D; ++i) {
        x_tea[ci][i] += pt[i];
        x_stu[ci][i] += ps[i];
      }
    }
  }

  // Optional AuT native proj1 / proj2 SC healing
  if (model.arch == BiweaveArch::Qwen3Aut && model.aut_has_native_proj &&
      model.head_proj1_idx >= 0 && model.head_proj2_idx >= 0) {
    const std::size_t m1 = static_cast<std::size_t>(model.head_proj1_idx);
    const std::size_t m2 = static_cast<std::size_t>(model.head_proj2_idx);
    std::vector<std::vector<float>> lnp_t(n_clips), lnp_s(n_clips);
    for (std::size_t ci = 0u; ci < n_clips; ++ci) {
      const std::size_t S = static_cast<std::size_t>(calib_clips[ci].seq_len);
      lnp_t[ci].resize(S * D);
      lnp_s[ci].resize(S * D);
      layer_norm_f32(x_tea[ci].data(), model.final_ln_w.data(), model.final_ln_b.data(), S, D,
                     model.layer_norm_eps, lnp_t[ci].data());
      layer_norm_f32(x_stu[ci].data(), model.final_ln_w.data(), model.final_ln_b.data(), S, D,
                     model.layer_norm_eps, lnp_s[ci].data());
    }
    if (!heal_one_matrix(m1, lnp_t, lnp_s, n_threads, err)) return false;

    const std::size_t R1 = model.matrices[m1].rows;
    std::vector<std::vector<float>> p1_t(n_clips), p1_s(n_clips);
    for (std::size_t ci = 0u; ci < n_clips; ++ci) {
      const std::size_t S = static_cast<std::size_t>(calib_clips[ci].seq_len);
      p1_t[ci].resize(S * R1);
      p1_s[ci].resize(S * R1);
      linear_nt_f32(lnp_t[ci].data(), model.weight_ptr(m1, nullptr), model.aut_proj1_b.data(),
                    S, R1, D, p1_t[ci].data(), n_threads);
      linear_nt_f32(lnp_s[ci].data(), model.weight_ptr(m1, &stu_ov), model.aut_proj1_b.data(),
                    S, R1, D, p1_s[ci].data(), n_threads);
      ast::detail::gelu_exact_inplace(p1_t[ci].data(), p1_t[ci].size());
      ast::detail::gelu_exact_inplace(p1_s[ci].data(), p1_s[ci].size());
    }
    if (!heal_one_matrix(m2, p1_t, p1_s, n_threads, err)) return false;
  }
  out_healed_accepted = sc_acc_atom.load(std::memory_order_relaxed);
  out_healed_total = sc_total_atom.load(std::memory_order_relaxed);
  return true;
}

// ============================================================================
// 9. Holdout Evaluation, GGUF v3 Export, Round-Trip Verifier & JSON Dump
// ============================================================================

inline void evaluate_holdout_metrics(
    const BiweavePackModel& model,
    const std::vector<PrecomputedClip>& holdout_clips,
    const std::vector<std::vector<float>>& teacher_holdout_out,
    const std::vector<std::pair<std::size_t, std::size_t>>& teacher_holdout_shapes,
    const std::vector<std::vector<float>>& student_weights,
    TargetSweepRow& row,
    std::size_t n_threads) {
  std::vector<const float*> ov(student_weights.size(), nullptr);
  for (std::size_t m = 0u; m < student_weights.size(); ++m) ov[m] = student_weights[m].data();

  std::vector<double> cosines;
  double max_nd = 0.0;

  std::size_t ast_speech_agree = 0u;
  double ast_top5_sum = 0.0;
  double ast_max_pdelta = 0.0;

  for (std::size_t ci = 0u; ci < holdout_clips.size(); ++ci) {
    std::vector<float> y_stu;
    std::size_t r = 0u, d = 0u;
    model.run_from_layer(-1, holdout_clips[ci], {}, &ov, y_stu, r, d, n_threads);
    const auto& y_tea = teacher_holdout_out[ci];
    const auto [tr, td] = teacher_holdout_shapes[ci];
    for (std::size_t i = 0u; i < tr; ++i) {
      const float* a = y_tea.data() + i * td;
      const float* b = y_stu.data() + i * td;
      double dot = 0.0, na2 = 0.0, nb2 = 0.0;
      for (std::size_t k = 0u; k < td; ++k) {
        dot += static_cast<double>(a[k]) * b[k];
        na2 += static_cast<double>(a[k]) * a[k];
        nb2 += static_cast<double>(b[k]) * b[k];
      }
      const double na = std::sqrt(na2);
      const double nb = std::sqrt(nb2);
      const double cos_v = (na > 1e-12 && nb > 1e-12) ? std::clamp(dot / (na * nb), -1.0, 1.0) : 1.0;
      cosines.push_back(cos_v);
      const double nd = std::fabs(nb - na) / std::max(1e-12, na);
      if (nd > max_nd) max_nd = nd;
    }

    if (model.arch == BiweaveArch::Ast) {
      const std::size_t C = y_tea.size();
      std::vector<float> p_tea(C), p_stu(C);
      for (std::size_t c = 0u; c < C; ++c) {
        p_tea[c] = ast::detail::sigmoid_f32(y_tea[c]);
        p_stu[c] = ast::detail::sigmoid_f32(y_stu[c]);
        const double pd = std::fabs(static_cast<double>(p_stu[c]) - static_cast<double>(p_tea[c]));
        if (pd > ast_max_pdelta) ast_max_pdelta = pd;
      }
      ast::AstTagOptions topts;
      topts.prob_threshold = 0.0f;
      topts.top_k = std::min<std::size_t>(5u, C);
      const auto tags_tea = model.ast_tagger.select_top_tags(p_tea, topts);
      const auto tags_stu = model.ast_tagger.select_top_tags(p_stu, topts);
      const bool sp_tea = ast::AstAudioTagger::is_pure_speech_only(tags_tea);
      const bool sp_stu = ast::AstAudioTagger::is_pure_speech_only(tags_stu);
      if (sp_tea == sp_stu) ++ast_speech_agree;

      std::size_t hits = 0u;
      for (const auto& t : tags_tea) {
        for (const auto& s : tags_stu) {
          if (s.class_id == t.class_id) {
            ++hits;
            break;
          }
        }
      }
      ast_top5_sum += static_cast<double>(hits) / static_cast<double>(std::max<std::size_t>(1u, tags_tea.size()));
    }
  }

  if (!cosines.empty()) {
    std::sort(cosines.begin(), cosines.end());
    double sum_c = 0.0;
    for (double v : cosines) sum_c += v;
    row.mean_cos = sum_c / static_cast<double>(cosines.size());
    const std::size_t p01_idx = static_cast<std::size_t>(
        std::floor(0.01 * static_cast<double>(cosines.size() - 1u)));
    row.p01_cos = cosines[p01_idx];
  }
  row.max_norm_drift = max_nd;

  if (model.arch == BiweaveArch::Ast && !holdout_clips.empty()) {
    row.has_ast_metrics = true;
    row.ast_speech_parity = static_cast<double>(ast_speech_agree) / static_cast<double>(holdout_clips.size());
    row.ast_top5_recall = ast_top5_sum / static_cast<double>(holdout_clips.size());
    row.ast_max_prob_delta = ast_max_pdelta;
  }
}

[[nodiscard]] inline bool write_biweave_gguf(
    const BiweavePackModel& model,
    const std::filesystem::path& out_path,
    const std::string& target_str,
    double effective_bpw,
    bool sc_healed,
    bool ca_relaxed,
    const std::vector<Dory2MatFormat>& formats,
    const std::vector<std::vector<std::uint8_t>>& blobs,
    std::string& err) {
  std::vector<GgufKv> kvs;
  kvs.push_back(GgufKv::make_str("general.architecture", biweave_gguf_arch_name(model.arch)));
  kvs.push_back(GgufKv::make_str("kps.biweave.format", "fitq2_biweave_v1"));
  kvs.push_back(GgufKv::make_str("kps.biweave.target", target_str));
  kvs.push_back(GgufKv::make_f32("kps.biweave.effective_bpw", static_cast<float>(effective_bpw)));
  kvs.push_back(GgufKv::make_bool("kps.biweave.sc_healed", sc_healed));
  kvs.push_back(GgufKv::make_bool("kps.biweave.ca_relaxed", ca_relaxed));

  if (model.arch == BiweaveArch::Qwen4Vit) {
    const auto& c = model.vit_cfg;
    kvs.push_back(GgufKv::make_u32("biweave.hidden_size", static_cast<std::uint32_t>(c.hidden_size)));
    kvs.push_back(GgufKv::make_u32("biweave.num_layers", static_cast<std::uint32_t>(c.num_layers)));
    kvs.push_back(GgufKv::make_u32("biweave.num_heads", static_cast<std::uint32_t>(c.num_heads)));
    kvs.push_back(GgufKv::make_u32("biweave.head_dim", static_cast<std::uint32_t>(c.head_dim)));
    kvs.push_back(GgufKv::make_u32("biweave.intermediate_size", static_cast<std::uint32_t>(c.intermediate_size)));
    kvs.push_back(GgufKv::make_u32("biweave.intermediate_size_padded",
                                   static_cast<std::uint32_t>(model.intermediate_size_padded)));
    kvs.push_back(GgufKv::make_u32("biweave.patch_size", static_cast<std::uint32_t>(c.patch_size)));
    kvs.push_back(GgufKv::make_u32("biweave.temporal_patch_size", static_cast<std::uint32_t>(c.temporal_patch_size)));
    kvs.push_back(GgufKv::make_u32("biweave.spatial_merge_size", static_cast<std::uint32_t>(c.spatial_merge_size)));
    kvs.push_back(GgufKv::make_u32("biweave.pos_grid_size", static_cast<std::uint32_t>(c.pos_grid_size)));
    kvs.push_back(GgufKv::make_f32("biweave.layer_norm_eps", c.layer_norm_eps));
    kvs.push_back(GgufKv::make_f32("biweave.rope_theta", c.rope_theta));
    kvs.push_back(GgufKv::make_bool("biweave.qkv_split", true));
  } else if (model.arch == BiweaveArch::Qwen3Aut) {
    const auto& c = model.aut_cfg;
    kvs.push_back(GgufKv::make_u32("biweave.d_model", static_cast<std::uint32_t>(c.d_model)));
    kvs.push_back(GgufKv::make_u32("biweave.encoder_layers", static_cast<std::uint32_t>(c.encoder_layers)));
    kvs.push_back(GgufKv::make_u32("biweave.encoder_attention_heads",
                                   static_cast<std::uint32_t>(c.encoder_attention_heads)));
    kvs.push_back(GgufKv::make_u32("biweave.encoder_ffn_dim", static_cast<std::uint32_t>(c.encoder_ffn_dim)));
    kvs.push_back(GgufKv::make_u32("biweave.downsample_hidden_size",
                                   static_cast<std::uint32_t>(c.downsample_hidden_size)));
    kvs.push_back(GgufKv::make_u32("biweave.num_mel_bins", static_cast<std::uint32_t>(c.num_mel_bins)));
    kvs.push_back(GgufKv::make_u32("biweave.n_window", static_cast<std::uint32_t>(c.n_window)));
    kvs.push_back(GgufKv::make_u32("biweave.n_window_infer", static_cast<std::uint32_t>(c.n_window_infer)));
    kvs.push_back(GgufKv::make_f32("biweave.layer_norm_eps", c.layer_norm_eps));
    kvs.push_back(GgufKv::make_bool("biweave.has_native_proj", model.aut_has_native_proj));
  } else {
    const auto& c = model.ast_cfg;
    kvs.push_back(GgufKv::make_u32("biweave.hidden_size", static_cast<std::uint32_t>(c.hidden_size)));
    kvs.push_back(GgufKv::make_u32("biweave.num_hidden_layers", static_cast<std::uint32_t>(c.num_hidden_layers)));
    kvs.push_back(GgufKv::make_u32("biweave.num_attention_heads", static_cast<std::uint32_t>(c.num_attention_heads)));
    kvs.push_back(GgufKv::make_u32("biweave.intermediate_size", static_cast<std::uint32_t>(c.intermediate_size)));
    kvs.push_back(GgufKv::make_u32("biweave.patch_size", static_cast<std::uint32_t>(c.patch_size)));
    kvs.push_back(GgufKv::make_u32("biweave.frequency_stride", static_cast<std::uint32_t>(c.frequency_stride)));
    kvs.push_back(GgufKv::make_u32("biweave.time_stride", static_cast<std::uint32_t>(c.time_stride)));
    kvs.push_back(GgufKv::make_u32("biweave.max_length", static_cast<std::uint32_t>(c.max_length)));
    kvs.push_back(GgufKv::make_u32("biweave.num_mel_bins", static_cast<std::uint32_t>(c.num_mel_bins)));
    kvs.push_back(GgufKv::make_u32("biweave.num_labels", static_cast<std::uint32_t>(c.num_labels)));
    kvs.push_back(GgufKv::make_f32("biweave.layer_norm_eps", c.layer_norm_eps));
    kvs.push_back(GgufKv::make_f32("biweave.norm_mean", c.norm_mean));
    kvs.push_back(GgufKv::make_f32("biweave.norm_std", c.norm_std));
    kvs.push_back(GgufKv::make_str_array("biweave.id2label", c.id2label));
  }

  std::vector<GgufTensorSpec> specs;
  specs.reserve(model.unquantized_tensors.size() + model.matrices.size());

  for (const auto& u : model.unquantized_tensors) {
    GgufTensorSpec sp;
    sp.name = u.name;
    // GGUF fastest-axis-first order: reverse row-major shape.
    for (auto it = u.shape.rbegin(); it != u.shape.rend(); ++it) {
      sp.ne.push_back(static_cast<std::uint64_t>(*it));
    }
    sp.dtype = dory2_fitq2::dory2_format_gguf_dtype(u.format);
    sp.byte_size = u.raw_bytes.size();
    specs.push_back(std::move(sp));
  }

  for (std::size_t m = 0u; m < model.matrices.size(); ++m) {
    const auto& mat = model.matrices[m];
    const Dory2MatFormat fmt = formats[m];
    GgufTensorSpec sp;
    sp.name = mat.name;
    sp.dtype = dory2_fitq2::dory2_format_gguf_dtype(fmt);
    sp.byte_size = blobs[m].size();
    if (dory2_fitq2::is_fitq2_format(fmt)) {
      sp.ne = {static_cast<std::uint64_t>(blobs[m].size())};
    } else {
      sp.ne = {static_cast<std::uint64_t>(mat.cols), static_cast<std::uint64_t>(mat.rows)};
    }
    specs.push_back(std::move(sp));
  }

  if (out_path.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(out_path.parent_path(), ec);
  }
  GgufStreamingWriter writer;
  if (!writer.begin(out_path.string(), kvs, specs, err)) return false;
  for (const auto& u : model.unquantized_tensors) {
    if (!writer.write_next_tensor(u.name, u.raw_bytes.data(), u.raw_bytes.size(), err)) return false;
  }
  for (std::size_t m = 0u; m < model.matrices.size(); ++m) {
    if (!writer.write_next_tensor(model.matrices[m].name, blobs[m].data(), blobs[m].size(), err)) {
      return false;
    }
  }
  return writer.finish(err);
}

[[nodiscard]] inline bool verify_biweave_gguf_roundtrip(const std::filesystem::path& gguf_path,
                                                        std::string& err) {
  GgufParsedFile parsed;
  if (!dory2_fitq2::parse_gguf_header(gguf_path.string(), parsed, err)) return false;
  std::ifstream in(gguf_path, std::ios::binary);
  if (!in) {
    err = "cannot open GGUF for roundtrip verification: " + gguf_path.string();
    return false;
  }

  // Track SUH bits per layer for q/k/v shared-seed verification.
  std::map<std::string, std::vector<std::uint8_t>> qkv_suh_by_prefix;

  for (const auto& [name, sp] : parsed.tensors) {
    if (sp.dtype == dory2_fitq2::kGgufTypeI8 && sp.ne.size() == 1u) {
      const std::size_t nbytes = static_cast<std::size_t>(sp.ne[0]);
      std::vector<std::uint8_t> blob(nbytes);
      in.seekg(static_cast<std::streamoff>(parsed.data_start + sp.offset), std::ios::beg);
      in.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(nbytes));
      if (!in) {
        err = "truncated FTQ2 tensor in GGUF: " + name;
        return false;
      }
      Fitq2Header hdr{};
      if (!Fitq2Header::parse(blob.data(), blob.size(), hdr, err)) {
        err = "FTQ2 header parse failed on " + name + ": " + err;
        return false;
      }
      std::uint32_t dr = 0u, dc = 0u;
      std::vector<float> w;
      if (!dory2_fitq2::dequantize_matrix_fitq2(blob.data(), blob.size(), dr, dc, w, err)) {
        err = "FTQ2 dequant failed on " + name + ": " + err;
        return false;
      }
      for (float v : w) {
        if (!std::isfinite(v)) {
          err = "non-finite dequantized weight in " + name;
          return false;
        }
      }
      if (hdr.has_suh_had128()) {
        const std::size_t suh_len = static_cast<std::size_t>(hdr.cols) / 8u;
        std::vector<std::uint8_t> suh(blob.end() - static_cast<std::ptrdiff_t>(suh_len), blob.end());
        auto check_shared_qkv = [&](std::string_view suffix) -> bool {
          if (name.ends_with(suffix)) {
            const std::string pfx = name.substr(0u, name.size() - suffix.size());
            auto it = qkv_suh_by_prefix.find(pfx);
            if (it == qkv_suh_by_prefix.end()) {
              qkv_suh_by_prefix.emplace(pfx, std::move(suh));
            } else if (it->second != suh) {
              err = "Q/K/V SUH bits mismatch in layer prefix: " + pfx;
              return false;
            }
          }
          return true;
        };
        for (std::string_view suf : {"q_proj.weight", "k_proj.weight", "v_proj.weight",
                                     "query.weight", "key.weight", "value.weight"}) {
          if (!check_shared_qkv(suf)) return false;
        }
      }
    } else if (sp.dtype == dory2_fitq2::kGgufTypeQ8_0 && sp.ne.size() == 2u) {
      const std::size_t n = static_cast<std::size_t>(sp.ne[0] * sp.ne[1]);
      const std::size_t nbytes = (n / 32u) * 34u;
      std::vector<std::uint8_t> blob(nbytes);
      in.seekg(static_cast<std::streamoff>(parsed.data_start + sp.offset), std::ios::beg);
      in.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(nbytes));
      if (!in) {
        err = "truncated Q8_0 tensor in GGUF: " + name;
        return false;
      }
      std::vector<float> w;
      if (!dory2_fitq2::dequant_q8_0(blob.data(), n, w, err)) {
        err = "Q8_0 dequant failed on " + name + ": " + err;
        return false;
      }
    }
  }
  return true;
}

inline std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 4u);
  for (char c : s) {
    if (c == '\\' || c == '"') out.push_back('\\');
    out.push_back(c);
  }
  return out;
}

[[nodiscard]] inline bool dump_bank_json(const std::filesystem::path& path,
                                         const SweepReport& rep,
                                         std::string& err) {
  if (path.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
  }
  std::ofstream ofs(path, std::ios::trunc);
  if (!ofs) {
    err = "cannot open dump-bank JSON path: " + path.string();
    return false;
  }
  ofs << std::fixed << std::setprecision(6);
  ofs << "{\n";
  ofs << "  \"arch\": \"" << biweave_arch_name(rep.arch) << "\",\n";
  ofs << "  \"num_layers\": " << rep.num_layers << ",\n";
  ofs << "  \"hidden_size\": " << rep.hidden_size << ",\n";
  ofs << "  \"intermediate_size\": " << rep.intermediate_size << ",\n";
  ofs << "  \"intermediate_size_padded\": " << rep.intermediate_size_padded << ",\n";
  ofs << "  \"bank\": [\n";
  for (std::size_t i = 0u; i < rep.bank.size(); ++i) {
    const auto& b = rep.bank[i];
    ofs << "    {\n";
    ofs << "      \"name\": \"" << json_escape(b.name) << "\",\n";
    ofs << "      \"layer\": " << b.layer << ",\n";
    ofs << "      \"rows\": " << b.rows << ",\n";
    ofs << "      \"cols\": " << b.cols << ",\n";
    ofs << "      \"suh_seed\": " << b.suh_seed << ",\n";
    ofs << "      \"use_blk128_ldlq\": " << (b.use_blk128_ldlq ? "true" : "false") << ",\n";
    ofs << "      \"min_format\": \"" << dory2_fitq2::dory2_format_short_name(b.min_format) << "\",\n";
    ofs << "      \"cut1_delta_mse\": " << std::scientific << b.cut1_delta_mse << std::fixed << ",\n";
    ofs << "      \"sensitivity\": " << b.sensitivity << ",\n";
    ofs << "      \"tiers\": {\n";
    std::size_t ti = 0u;
    for (const auto& [fmt, met] : b.tiers) {
      ofs << "        \"" << dory2_fitq2::dory2_format_short_name(fmt) << "\": {"
          << "\"bpw\": " << dory2_fitq2::dory2_format_nominal_bpw(fmt)
          << ", \"rel_err\": " << std::scientific << met.rel_err << std::fixed
          << ", \"snr_db\": " << met.snr_after_db
          << ", \"payload_bytes\": " << met.payload_bytes << "}";
      if (++ti < b.tiers.size()) ofs << ",";
      ofs << "\n";
    }
    ofs << "      }\n";
    ofs << "    }" << ((i + 1u < rep.bank.size()) ? "," : "") << "\n";
  }
  ofs << "  ],\n";
  ofs << "  \"sweep\": [\n";
  for (std::size_t i = 0u; i < rep.rows.size(); ++i) {
    const auto& r = rep.rows[i];
    ofs << "    {\n";
    ofs << "      \"target\": \"" << json_escape(r.target) << "\",\n";
    ofs << "      \"effective_bpw\": " << r.effective_bpw << ",\n";
    ofs << "      \"size_mib\": " << r.size_mib << ",\n";
    ofs << "      \"mean_cos\": " << r.mean_cos << ",\n";
    ofs << "      \"p01_cos\": " << r.p01_cos << ",\n";
    ofs << "      \"max_norm_drift\": " << r.max_norm_drift << ",\n";
    if (r.has_ast_metrics) {
      ofs << "      \"ast_speech_parity\": " << r.ast_speech_parity << ",\n";
      ofs << "      \"ast_top5_recall\": " << r.ast_top5_recall << ",\n";
      ofs << "      \"ast_max_prob_delta\": " << r.ast_max_prob_delta << ",\n";
    } else {
      ofs << "      \"ast_speech_parity\": null,\n";
      ofs << "      \"ast_top5_recall\": null,\n";
      ofs << "      \"ast_max_prob_delta\": null,\n";
    }
    ofs << "      \"elapsed_s\": " << r.elapsed_s << ",\n";
    ofs << "      \"sc_healed_accepted\": " << r.sc_healed_accepted << ",\n";
    ofs << "      \"sc_healed_total\": " << r.sc_healed_total << ",\n";
    ofs << "      \"ca_valleys_before\": " << r.ca_report.valleys_before << ",\n";
    ofs << "      \"ca_valleys_after\": " << r.ca_report.valleys_after << ",\n";
    ofs << "      \"ca_swaps_applied\": " << r.ca_report.swaps_applied << "\n";
    ofs << "    }" << ((i + 1u < rep.rows.size()) ? "," : "") << "\n";
  }
  ofs << "  ]\n";
  ofs << "}\n";
  return static_cast<bool>(ofs);
}

[[nodiscard]] inline std::string format_sweep_table_markdown(const SweepReport& rep) {
  std::ostringstream oss;
  oss << "| target | effective_bpw | size_mib | mean_cos | p01_cos | max_norm_drift"
      << " | ast_speech_parity | ast_top5_recall | ast_max_prob_delta | elapsed_s |\n";
  oss << "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
  for (const auto& r : rep.rows) {
    oss << "| " << r.target << " | "
        << std::fixed << std::setprecision(3) << r.effective_bpw << " | "
        << std::setprecision(2) << r.size_mib << " | "
        << std::setprecision(6) << r.mean_cos << " | "
        << std::setprecision(6) << r.p01_cos << " | "
        << std::setprecision(5) << r.max_norm_drift << " | ";
    if (r.has_ast_metrics) {
      oss << std::setprecision(4) << r.ast_speech_parity << " | "
          << std::setprecision(4) << r.ast_top5_recall << " | "
          << std::setprecision(5) << r.ast_max_prob_delta << " | ";
    } else {
      oss << "- | - | - | ";
    }
    oss << std::setprecision(2) << r.elapsed_s << " |\n";
  }
  return oss.str();
}

[[nodiscard]] inline std::string format_sweep_table_csv(const SweepReport& rep) {
  std::ostringstream oss;
  oss << "target,effective_bpw,size_mib,mean_cos,p01_cos,max_norm_drift,"
      << "ast_speech_parity,ast_top5_recall,ast_max_prob_delta,elapsed_s\n";
  for (const auto& r : rep.rows) {
    oss << r.target << ","
        << std::fixed << std::setprecision(4) << r.effective_bpw << ","
        << std::setprecision(3) << r.size_mib << ","
        << std::setprecision(6) << r.mean_cos << ","
        << std::setprecision(6) << r.p01_cos << ","
        << std::setprecision(6) << r.max_norm_drift << ",";
    if (r.has_ast_metrics) {
      oss << std::setprecision(4) << r.ast_speech_parity << ","
          << std::setprecision(4) << r.ast_top5_recall << ","
          << std::setprecision(6) << r.ast_max_prob_delta << ",";
    } else {
      oss << ",,,";
    }
    oss << std::setprecision(3) << r.elapsed_s << "\n";
  }
  return oss.str();
}

}  // namespace detail

// ============================================================================
// 10. Top-Level Entry Point: Load -> Calibrate -> Cut-1 -> CA -> SC -> Sweep/Pack
// ============================================================================

[[nodiscard]] inline bool run_biweave_fitq2_sweep_and_pack(
    const BiweavePackOptions& opts,
    SweepReport& out_report,
    std::string& err) {
  const std::size_t n_threads = detail::resolve_threads(opts.num_threads);
  detail::BiweavePackModel model;
  if (opts.arch == BiweaveArch::Qwen4Vit) {
    if (!detail::load_qwen4_vit_pack_model(opts.model_path, model, err)) return false;
  } else if (opts.arch == BiweaveArch::Qwen3Aut) {
    if (!detail::load_qwen3_aut_pack_model(opts.model_path, opts.conv_out_floor, model, err,
                                           std::nullopt, opts.include_native_proj)) {
      return false;
    }
  } else {
    if (!detail::load_ast_pack_model(opts.model_path, model, err)) return false;
  }
  const double global_floor_bpw = dory2_fitq2::dory2_format_nominal_bpw(opts.min_tier);
  for (auto& sp : model.matrices) {
    if (dory2_fitq2::dory2_format_nominal_bpw(sp.min_format) + 1e-9 < global_floor_bpw) {
      sp.min_format = opts.min_tier;
    }
  }
  const auto t_start = std::chrono::steady_clock::now();
  auto elapsed_sec = [&]() -> double {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  };
  std::fprintf(stderr, "[biweave-fitq2 +%.1fs] loaded %s (%zu matrices, min_tier=%s)\n",
               elapsed_sec(), biweave_arch_name(opts.arch), model.matrices.size(),
               dory2_fitq2::dory2_format_name(opts.min_tier));
  std::fflush(stderr);

  std::vector<detail::PrecomputedClip> calib_clips, holdout_clips;
  if (opts.arch == BiweaveArch::Qwen4Vit) {
    detail::build_vit_calib_and_holdout(model, opts, calib_clips, holdout_clips, n_threads);
  } else {
    detail::build_audio_calib_and_holdout(model, opts, calib_clips, holdout_clips, n_threads);
  }
  if (calib_clips.empty() || holdout_clips.empty()) {
    err = "calibration or holdout clip set is empty";
    return false;
  }
  std::fprintf(stderr, "[biweave-fitq2 +%.1fs] precomputed %zu calib + %zu holdout clips\n",
               elapsed_sec(), calib_clips.size(), holdout_clips.size());
  std::fflush(stderr);

  // Stage 1: Teacher Hessians + Teacher Holdout Reference
  std::vector<detail::MatrixHessian> hessians;
  std::vector<std::vector<std::vector<float>>> layer_inputs;
  std::vector<std::vector<float>> teacher_calib_out;
  detail::collect_teacher_hessians(model, calib_clips, hessians, layer_inputs, teacher_calib_out,
                                   n_threads);

  std::vector<std::vector<float>> teacher_holdout_out(holdout_clips.size());
  std::vector<std::pair<std::size_t, std::size_t>> teacher_holdout_shapes(holdout_clips.size());
  for (std::size_t ci = 0u; ci < holdout_clips.size(); ++ci) {
    std::size_t r = 0u, d = 0u;
    model.run_from_layer(-1, holdout_clips[ci], {}, nullptr, teacher_holdout_out[ci], r, d, n_threads);
    teacher_holdout_shapes[ci] = {r, d};
  }
  std::fprintf(stderr, "[biweave-fitq2 +%.1fs] collected teacher Hessians + holdout ref; starting bank + Cut-1...\n",
               elapsed_sec());
  std::fflush(stderr);

  // Stage 2: Multi-tier bank + Cut-1 sensitivity
  out_report = SweepReport{};
  out_report.arch = opts.arch;
  out_report.num_layers = model.num_layers;
  out_report.hidden_size = model.hidden_size;
  out_report.intermediate_size = model.intermediate_size;
  out_report.intermediate_size_padded = model.intermediate_size_padded;

  if (!detail::build_quant_bank_and_cut1(model, calib_clips, hessians, layer_inputs,
                                         teacher_calib_out, opts, out_report.bank, err)) {
    return false;
  }
  std::fprintf(stderr, "[biweave-fitq2 +%.1fs] bank + Cut-1 complete; running %zu sweep targets...\n",
               elapsed_sec(), opts.targets.empty() ? 5u : opts.targets.size());
  std::fflush(stderr);

  // Total unquantized byte overhead (for realistic size_mib & total effective_bpw)
  std::uint64_t unquant_bytes = 0u;
  for (const auto& u : model.unquantized_tensors) unquant_bytes += u.raw_bytes.size();
  std::uint64_t quant_params = 0u;
  for (const auto& m : model.matrices) quant_params += static_cast<std::uint64_t>(m.rows) * m.cols;

  const std::vector<std::string> targets =
      opts.targets.empty() ? std::vector<std::string>{"q8_0", "t5p5", "4.25", "3.50", "3.03"}
                           : opts.targets;

  for (std::size_t ti = 0u; ti < targets.size(); ++ti) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::string& tstr = targets[ti];

    std::vector<Dory2MatFormat> plan_formats;
    CaRelaxReport ca_rep{};
    double planned_bpw = 0.0;
    if (!detail::plan_biweave_target(model, out_report.bank, tstr, opts.enable_ca_relax,
                                     opts.ca_valley_floor_bpw, plan_formats, ca_rep,
                                     planned_bpw, err)) {
      return false;
    }

    std::fprintf(stderr,
                 "[biweave-fitq2 +%.1fs] target %zu/%zu (%s) starting (planned=%.3f bpw)...\n",
                 elapsed_sec(), ti + 1u, targets.size(), tstr.c_str(), planned_bpw);
    std::fflush(stderr);

    std::vector<std::vector<std::uint8_t>> final_blobs;
    std::vector<std::vector<float>> final_deq;
    std::size_t sc_acc = 0u, sc_tot = 0u;
    if (!detail::run_sequential_sc_healing(model, calib_clips, plan_formats, out_report.bank, opts,
                                           final_blobs, final_deq, sc_acc, sc_tot, err)) {
      return false;
    }

    std::uint64_t quant_bytes = 0u;
    for (const auto& b : final_blobs) quant_bytes += b.size();
    const std::uint64_t total_bytes = unquant_bytes + quant_bytes;

    TargetSweepRow row;
    row.target = tstr;
    row.effective_bpw =
        (quant_params > 0u) ? (static_cast<double>(quant_bytes) * 8.0 / static_cast<double>(quant_params))
                            : planned_bpw;
    row.size_mib = static_cast<double>(total_bytes) / (1024.0 * 1024.0);
    row.sc_healed_accepted = sc_acc;
    row.sc_healed_total = sc_tot;
    row.ca_report = ca_rep;
    for (std::size_t m = 0u; m < model.matrices.size(); ++m) {
      row.assigned_formats[model.matrices[m].name] = plan_formats[m];
    }

    detail::evaluate_holdout_metrics(model, holdout_clips, teacher_holdout_out,
                                     teacher_holdout_shapes, final_deq, row, n_threads);

    std::filesystem::path gguf_dest;
    if (!opts.out_dir.empty()) {
      std::string safe_t = tstr;
      for (char& c : safe_t) {
        if (c == '.') c = 'p';
      }
      gguf_dest = opts.out_dir / (std::string(biweave_arch_name(opts.arch)) + "_" + safe_t + ".gguf");
    } else if (!opts.out_gguf.empty() && ti + 1u == targets.size()) {
      gguf_dest = opts.out_gguf;
    }
    if (!gguf_dest.empty()) {
      if (!detail::write_biweave_gguf(model, gguf_dest, tstr, row.effective_bpw,
                                      opts.enable_sc_heal, opts.enable_ca_relax,
                                      plan_formats, final_blobs, err)) {
        return false;
      }
      if (opts.verify_gguf) {
        if (!detail::verify_biweave_gguf_roundtrip(gguf_dest, err)) return false;
      }
      row.written_gguf = gguf_dest;
    }

    const auto t1 = std::chrono::steady_clock::now();
    row.elapsed_s = std::chrono::duration<double>(t1 - t0).count();
    out_report.rows.push_back(std::move(row));
  }

  if (!opts.dump_bank_json.empty()) {
    if (!detail::dump_bank_json(opts.dump_bank_json, out_report, err)) return false;
  }
  return true;
}

}  // namespace kps::keel::biweave_fitq2
