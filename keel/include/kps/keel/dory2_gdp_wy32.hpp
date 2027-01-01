// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Dory 2.0 (Dory2ForCausalLM) Chunkwise Compact-WY 3-Householder
// Parallel Gated DeltaProduct (GDP) Scan:
//   - Exact FP32 & FP64 serial 3-Householder reference (stride-compatible with k_dory2_gdp_scan).
//   - 3-stage Chunk-32 (M_H = 96 reflections/chunk) Compact-WY parallel scan:
//       Stage 0 (k_dory2_gdp_wy32_gram_kh8): Shared key-head (8 key heads -> 96 value heads,
//         12x Gram reuse) [96, 64] x [64, 96] K*K^T and [32, 64] x [64, 96] Q*K^T.
//       Stage 1 (k_dory2_gdp_wy32_solve): Per-(value-head, chunk) parallel 6x6 Block-16
//         unit-lower-triangular forward-substitution (I_96 + L)^{-1} [U_0 | W_0] using
//         division-free pairwise token decay tables (exact even when decay == 0.0f).
//       Stage 2 (k_dory2_gdp_wy32_prop & _packed): Dense chunk state propagation
//         Delta_c = U_c - W_c * S_{c-1}, O_c = Q_init * S_{c-1} + M_c * Delta_c,
//         S_c = g_all * S_{c-1} + K_end^T * Delta_c (supports FP32 & BF16 resting state,
//         plus multi-slot Dory2PackedSliceMeta batches).
//   - Embedded NVIDIA CUDA (__CUDACC__) and AMD ROCm/Catalyst-AQL (__HIP_PLATFORM_AMD__,
//     Wave32 RDNA3.5 gfx1151 & RDNA4 gfx1201) device kernels.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace kps::keel::dory2_wy32 {

inline constexpr uint32_t kGdpKeyHeads = 8u;
inline constexpr uint32_t kGdpKeyDim = 64u;
inline constexpr uint32_t kGdpValueHeads = 96u;
inline constexpr uint32_t kGdpValueDim = 32u;
inline constexpr uint32_t kGdpGroupSize = kGdpValueHeads / kGdpKeyHeads;  // 12
inline constexpr uint32_t kGdpUpdates = 3u;
inline constexpr uint32_t kWyChunkTokens = 32u;
inline constexpr uint32_t kWyChunkSteps = kWyChunkTokens * kGdpUpdates;   // 96
inline constexpr uint32_t kWyBlock16 = 16u;
inline constexpr uint32_t kWyNumBlocks = kWyChunkSteps / kWyBlock16;      // 6

// Binary-compatible with Dory2PackedSliceMeta in metal_dory2.metal & dory2_*_engine.hpp.
struct Dory2PackedSliceMeta {
  int32_t slot;
  uint32_t tok_off;
  uint32_t tok_len;
  uint32_t start_pos;
};

// Flattened per-chunk work descriptor for multi-slot _packed execution.
struct Dory2WyChunkTask {
  uint32_t slice_idx;
  uint32_t tok_off;
  uint32_t chunk_len;  // 1..32 valid tokens in this chunk
  uint32_t pad0;
};

[[nodiscard]] inline uint16_t f32_to_bf16_rn(float v) noexcept {
  uint32_t bits = 0u;
  std::memcpy(&bits, &v, sizeof(uint32_t));
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  const uint32_t lsb = (bits >> 16u) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<uint16_t>(bits >> 16u);
}

[[nodiscard]] inline float bf16_to_f32(uint16_t h) noexcept {
  const uint32_t bits = static_cast<uint32_t>(h) << 16u;
  float v = 0.0f;
  std::memcpy(&v, &bits, sizeof(float));
  return v;
}

[[nodiscard]] inline float round_bf16(float v) noexcept {
  return bf16_to_f32(f32_to_bf16_rn(v));
}

// ============================================================================
// 1. Exact Serial 3-Householder Reference Oracles (FP32 & FP64)
//    Matches k_dory2_gdp_scan buffer layouts and operation order verbatim.
// ============================================================================

template <typename AccT>
inline void gdp_scan_serial_ref_impl(
    const float* q_norm,      // [T, 8, 64]
    const float* k_norm,      // [T * 3, 8, 64]
    const float* v_conv,      // [T, v_stride] (>= 3 * 96 * 32 = 9216; live conv_out = 11264)
    const float* decay,       // [T, 96]
    const float* beta,        // [T * 3, 96]
    float* state_s,           // [96, 64, 32] in/out
    float* readout_out,       // [T, 96, 32] out
    uint32_t T,
    uint32_t v_stride) {
  for (uint32_t vh = 0u; vh < kGdpValueHeads; ++vh) {
    const uint32_t kh = vh / kGdpGroupSize;
    float* sh = state_s + static_cast<size_t>(vh) * kGdpKeyDim * kGdpValueDim;

    AccT st[kGdpKeyDim][kGdpValueDim];
    for (uint32_t kd = 0u; kd < kGdpKeyDim; ++kd) {
      for (uint32_t c = 0u; c < kGdpValueDim; ++c) {
        st[kd][c] = static_cast<AccT>(sh[kd * kGdpValueDim + c]);
      }
    }

    for (uint32_t t = 0u; t < T; ++t) {
      const AccT dec = static_cast<AccT>(decay[static_cast<size_t>(t) * kGdpValueHeads + vh]);
      for (uint32_t kd = 0u; kd < kGdpKeyDim; ++kd) {
        for (uint32_t c = 0u; c < kGdpValueDim; ++c) {
          st[kd][c] *= dec;
        }
      }

      const float* v_row = v_conv + static_cast<size_t>(t) * v_stride;
      for (uint32_t u = 0u; u < kGdpUpdates; ++u) {
        const size_t sub = static_cast<size_t>(t) * kGdpUpdates + u;
        const float* k_vec = k_norm + (sub * kGdpKeyHeads + kh) * kGdpKeyDim;
        const AccT b = static_cast<AccT>(beta[sub * kGdpValueHeads + vh]);
        const float* v_vec = v_row + (u * kGdpValueHeads + vh) * kGdpValueDim;

        for (uint32_t c = 0u; c < kGdpValueDim; ++c) {
          AccT sk = AccT(0);
          for (uint32_t kd = 0u; kd < kGdpKeyDim; ++kd) {
            sk += st[kd][c] * static_cast<AccT>(k_vec[kd]);
          }
          const AccT delta = b * (static_cast<AccT>(v_vec[c]) - sk);
          for (uint32_t kd = 0u; kd < kGdpKeyDim; ++kd) {
            st[kd][c] += delta * static_cast<AccT>(k_vec[kd]);
          }
        }
      }

      const float* q_vec = q_norm + (static_cast<size_t>(t) * kGdpKeyHeads + kh) * kGdpKeyDim;
      float* ro_dst = readout_out + (static_cast<size_t>(t) * kGdpValueHeads + vh) * kGdpValueDim;
      for (uint32_t c = 0u; c < kGdpValueDim; ++c) {
        AccT ro = AccT(0);
        for (uint32_t kd = 0u; kd < kGdpKeyDim; ++kd) {
          ro += st[kd][c] * static_cast<AccT>(q_vec[kd]);
        }
        ro_dst[c] = static_cast<float>(ro);
      }
    }

    for (uint32_t kd = 0u; kd < kGdpKeyDim; ++kd) {
      for (uint32_t c = 0u; c < kGdpValueDim; ++c) {
        sh[kd * kGdpValueDim + c] = static_cast<float>(st[kd][c]);
      }
    }
  }
}

inline void gdp_scan_serial_ref_f32(
    const float* q_norm, const float* k_norm, const float* v_conv,
    const float* decay, const float* beta,
    float* state_s, float* readout_out,
    uint32_t T, uint32_t v_stride) {
  gdp_scan_serial_ref_impl<float>(
      q_norm, k_norm, v_conv, decay, beta, state_s, readout_out, T, v_stride);
}

inline void gdp_scan_serial_ref_f64(
    const float* q_norm, const float* k_norm, const float* v_conv,
    const float* decay, const float* beta,
    float* state_s, float* readout_out,
    uint32_t T, uint32_t v_stride) {
  gdp_scan_serial_ref_impl<double>(
      q_norm, k_norm, v_conv, decay, beta, state_s, readout_out, T, v_stride);
}

// ============================================================================
// 2. Host C++20 3-Stage Compact-WY Chunk-32 Parallel Scan & Precision Emulators
// ============================================================================

struct GdpWy32Scratch {
  uint32_t cap_chunks = 0u;
  std::vector<float> gram_kk;   // [num_chunks, 8, 96, 96]
  std::vector<float> gram_qk;   // [num_chunks, 8, 32, 96]
  std::vector<float> wy_u;      // [96, num_chunks, 96, 32]
  std::vector<float> wy_w;      // [96, num_chunks, 96, 64]

  void ensure(uint32_t num_chunks) {
    if (num_chunks <= cap_chunks) return;
    cap_chunks = num_chunks;
    gram_kk.resize(static_cast<size_t>(num_chunks) * kGdpKeyHeads * kWyChunkSteps * kWyChunkSteps);
    gram_qk.resize(static_cast<size_t>(num_chunks) * kGdpKeyHeads * kWyChunkTokens * kWyChunkSteps);
    wy_u.resize(static_cast<size_t>(kGdpValueHeads) * num_chunks * kWyChunkSteps * kGdpValueDim);
    wy_w.resize(static_cast<size_t>(kGdpValueHeads) * num_chunks * kWyChunkSteps * kGdpKeyDim);
  }
};

struct GdpWy32Options {
  // Emulate BF16 hardware matrix-unit operands (WMMA / DPAS / simdgroup_bf16 / TensorCore)
  // on Stage-0 K*K^T & Q*K^T Gram matrices while keeping Stage-1 solve & Stage-2 state FP32.
  bool bf16_gram_tiles = false;
  // Store resting per-slot GDP state S in BF16 between chunks (24.61 MiB/lane mode).
  bool bf16_resting_state = false;
  // Host worker thread count (0 = single-threaded deterministic; >1 = parallel stages).
  uint32_t num_threads = 0u;
};

// Division-free pairwise decay table for up to 32 tokens:
//   g_pair[t_hi][t_lo] = prod_{s = t_lo + 1}^{t_hi} d_tok[s]  for 0 <= t_lo <= t_hi < 32
//   g_init[t]          = prod_{s = 0}^{t}           d_tok[s]  for 0 <= t < 32
inline void build_chunk_decay_tables(
    const float* decay_base,
    uint32_t chunk_len,
    uint32_t vh,
    float (&g_init)[kWyChunkTokens],
    float (&g_pair)[kWyChunkTokens][kWyChunkTokens]) noexcept {
  float d_tok[kWyChunkTokens];
  for (uint32_t t = 0u; t < kWyChunkTokens; ++t) {
    d_tok[t] = (t < chunk_len) ? decay_base[static_cast<size_t>(t) * kGdpValueHeads + vh] : 1.0f;
  }
  float p_init = 1.0f;
  for (uint32_t t = 0u; t < kWyChunkTokens; ++t) {
    p_init *= d_tok[t];
    g_init[t] = p_init;
  }
  for (uint32_t t_lo = 0u; t_lo < kWyChunkTokens; ++t_lo) {
    for (uint32_t t_hi = 0u; t_hi < t_lo; ++t_hi) {
      g_pair[t_hi][t_lo] = 0.0f;
    }
    g_pair[t_lo][t_lo] = 1.0f;
    float p = 1.0f;
    for (uint32_t t_hi = t_lo + 1u; t_hi < kWyChunkTokens; ++t_hi) {
      p *= d_tok[t_hi];
      g_pair[t_hi][t_lo] = p;
    }
  }
}

// Stage 0: Shared Key-Head Gram Matrices (8 key heads instead of 96 value heads -> 12x savings!)
inline void wy32_stage0_gram_chunk(
    const float* q_norm,
    const float* k_norm,
    uint32_t tok_off,
    uint32_t chunk_len,
    uint32_t kh,
    bool bf16_tiles,
    float* out_kk_96x96,
    float* out_qk_32x96) noexcept {
  const uint32_t active_steps = chunk_len * kGdpUpdates;
  float k_tile[kWyChunkSteps][kGdpKeyDim];
  float q_tile[kWyChunkTokens][kGdpKeyDim];

  for (uint32_t i = 0u; i < kWyChunkSteps; ++i) {
    if (i < active_steps) {
      const size_t sub = static_cast<size_t>(tok_off) * kGdpUpdates + i;
      const float* src = k_norm + (sub * kGdpKeyHeads + kh) * kGdpKeyDim;
      for (uint32_t d = 0u; d < kGdpKeyDim; ++d) {
        k_tile[i][d] = bf16_tiles ? round_bf16(src[d]) : src[d];
      }
    } else {
      std::memset(k_tile[i], 0, sizeof(k_tile[i]));
    }
  }

  for (uint32_t t = 0u; t < kWyChunkTokens; ++t) {
    if (t < chunk_len) {
      const float* src = q_norm + (static_cast<size_t>(tok_off + t) * kGdpKeyHeads + kh) * kGdpKeyDim;
      for (uint32_t d = 0u; d < kGdpKeyDim; ++d) {
        q_tile[t][d] = bf16_tiles ? round_bf16(src[d]) : src[d];
      }
    } else {
      std::memset(q_tile[t], 0, sizeof(q_tile[t]));
    }
  }

  // Lower-triangular K * K^T [96, 96] (only i > j is used by Stage 1!)
  for (uint32_t i = 0u; i < kWyChunkSteps; ++i) {
    float* row = out_kk_96x96 + static_cast<size_t>(i) * kWyChunkSteps;
    for (uint32_t j = 0u; j < i; ++j) {
      float acc = 0.0f;
      for (uint32_t d = 0u; d < kGdpKeyDim; ++d) {
        acc = std::fma(k_tile[i][d], k_tile[j][d], acc);
      }
      row[j] = acc;
    }
    for (uint32_t j = i; j < kWyChunkSteps; ++j) row[j] = 0.0f;
  }

  // Causal Q * K^T [32, 96] (only j <= 3*t + 2 is used by Stage 2!)
  for (uint32_t t = 0u; t < kWyChunkTokens; ++t) {
    float* row = out_qk_32x96 + static_cast<size_t>(t) * kWyChunkSteps;
    const uint32_t max_j = std::min<uint32_t>(t * kGdpUpdates + 2u, kWyChunkSteps - 1u);
    for (uint32_t j = 0u; j <= max_j; ++j) {
      float acc = 0.0f;
      for (uint32_t d = 0u; d < kGdpKeyDim; ++d) {
        acc = std::fma(q_tile[t][d], k_tile[j][d], acc);
      }
      row[j] = acc;
    }
    for (uint32_t j = max_j + 1u; j < kWyChunkSteps; ++j) row[j] = 0.0f;
  }
}

// Stage 1: Per-(value-head, chunk) 6x6 Block-16 Unit-Lower-Triangular Compact-WY Solve
// Solves (I_96 + L) * [U | W] = [U_0 | W_0] where [U | W] has exact width 32 + 64 = 96!
inline void wy32_stage1_solve_chunk(
    const float* k_norm,
    const float* v_conv,
    const float* decay,
    const float* beta,
    const float* kk_96x96,
    uint32_t tok_off,
    uint32_t chunk_len,
    uint32_t v_stride,
    uint32_t vh,
    float* out_u_96x32,
    float* out_w_96x64) noexcept {
  const uint32_t kh = vh / kGdpGroupSize;
  const uint32_t active_steps = chunk_len * kGdpUpdates;

  float g_init[kWyChunkTokens];
  float g_pair[kWyChunkTokens][kWyChunkTokens];
  build_chunk_decay_tables(
      decay + static_cast<size_t>(tok_off) * kGdpValueHeads, chunk_len, vh, g_init, g_pair);

  float L[kWyChunkSteps][kWyChunkSteps];
  float rhs[kWyChunkSteps][kWyChunkSteps];  // cols [0..31] = U, cols [32..95] = W

  for (uint32_t i = 0u; i < kWyChunkSteps; ++i) {
    std::memset(L[i], 0, sizeof(L[i]));
    if (i >= active_steps) {
      std::memset(rhs[i], 0, sizeof(rhs[i]));
      continue;
    }
    const uint32_t ti = i / kGdpUpdates;
    const uint32_t ui = i % kGdpUpdates;
    const size_t sub_i = static_cast<size_t>(tok_off) * kGdpUpdates + i;
    const float bi = beta[sub_i * kGdpValueHeads + vh];

    const float* kk_row = kk_96x96 + static_cast<size_t>(i) * kWyChunkSteps;
    for (uint32_t j = 0u; j < i; ++j) {
      const uint32_t tj = j / kGdpUpdates;
      L[i][j] = bi * g_pair[ti][tj] * kk_row[j];
    }

    const float* v_src = v_conv + static_cast<size_t>(tok_off + ti) * v_stride +
                         (ui * kGdpValueHeads + vh) * kGdpValueDim;
    for (uint32_t c = 0u; c < kGdpValueDim; ++c) {
      rhs[i][c] = bi * v_src[c];
    }

    const float* k_src = k_norm + (sub_i * kGdpKeyHeads + kh) * kGdpKeyDim;
    const float bw = bi * g_init[ti];
    for (uint32_t d = 0u; d < kGdpKeyDim; ++d) {
      rhs[i][kGdpValueDim + d] = bw * k_src[d];
    }
  }

  // 6x6 Block-16 Unit-Lower-Triangular Forward-Substitution (0 divisions, hardware-tile structured!)
  for (uint32_t b = 0u; b < kWyNumBlocks; ++b) {
    const uint32_t r0 = b * kWyBlock16;
    if (r0 >= active_steps) break;
    const uint32_t r_lim = std::min<uint32_t>(r0 + kWyBlock16, active_steps);

    // 1. Solve 16x16 diagonal block
    for (uint32_t i = r0; i < r_lim; ++i) {
      for (uint32_t j = r0; j < i; ++j) {
        const float lij = L[i][j];
        for (uint32_t col = 0u; col < kWyChunkSteps; ++col) {
          rhs[i][col] = std::fma(-lij, rhs[j][col], rhs[i][col]);
        }
      }
    }

    // 2. Trailing panel GEMM update: rhs[r1..active, 0..95] -= L[r1..active, r0..r_lim] * rhs[r0..r_lim, 0..95]
    const uint32_t r1 = r0 + kWyBlock16;
    for (uint32_t i = r1; i < active_steps; ++i) {
      for (uint32_t k = r0; k < r_lim; ++k) {
        const float lik = L[i][k];
        for (uint32_t col = 0u; col < kWyChunkSteps; ++col) {
          rhs[i][col] = std::fma(-lik, rhs[k][col], rhs[i][col]);
        }
      }
    }
  }

  for (uint32_t i = 0u; i < kWyChunkSteps; ++i) {
    std::memcpy(out_u_96x32 + static_cast<size_t>(i) * kGdpValueDim,
                &rhs[i][0], kGdpValueDim * sizeof(float));
    std::memcpy(out_w_96x64 + static_cast<size_t>(i) * kGdpKeyDim,
                &rhs[i][kGdpValueDim], kGdpKeyDim * sizeof(float));
  }
}

// Stage 2: Per-value-head chunk state propagation & token readout
inline void wy32_stage2_prop_sequence(
    const float* q_norm,
    const float* k_norm,
    const float* decay,
    const float* gram_qk_all,
    const float* wy_u_vh,
    const float* wy_w_vh,
    float* state_s_vh,
    float* readout_out,
    uint32_t tok_base,
    uint32_t tok_len,
    uint32_t chunk_task_base,
    uint32_t vh,
    bool bf16_resting_state) noexcept {
  if (tok_len == 0u) return;
  const uint32_t kh = vh / kGdpGroupSize;
  const uint32_t n_chunks = (tok_len + kWyChunkTokens - 1u) / kWyChunkTokens;

  float st[kGdpKeyDim][kGdpValueDim];
  for (uint32_t d = 0u; d < kGdpKeyDim; ++d) {
    for (uint32_t c = 0u; c < kGdpValueDim; ++c) {
      const float v = state_s_vh[d * kGdpValueDim + c];
      st[d][c] = bf16_resting_state ? round_bf16(v) : v;
    }
  }

  float g_init[kWyChunkTokens];
  float g_pair[kWyChunkTokens][kWyChunkTokens];
  float delta[kWyChunkSteps][kGdpValueDim];

  for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
    const uint32_t t0 = tok_base + ci * kWyChunkTokens;
    const uint32_t clen = std::min<uint32_t>(kWyChunkTokens, tok_base + tok_len - t0);
    const uint32_t asteps = clen * kGdpUpdates;
    const uint32_t ctask = chunk_task_base + ci;

    build_chunk_decay_tables(
        decay + static_cast<size_t>(t0) * kGdpValueHeads, clen, vh, g_init, g_pair);

    const float* u_mat = wy_u_vh + static_cast<size_t>(ctask) * kWyChunkSteps * kGdpValueDim;
    const float* w_mat = wy_w_vh + static_cast<size_t>(ctask) * kWyChunkSteps * kGdpKeyDim;
    const float* qk_mat =
        gram_qk_all + (static_cast<size_t>(ctask) * kGdpKeyHeads + kh) * kWyChunkTokens * kWyChunkSteps;

    // 1. GEMM 1: Delta_c [asteps, 32] = U_c - W_c [asteps, 64] * S_{c-1} [64, 32]
    for (uint32_t i = 0u; i < asteps; ++i) {
      const float* u_row = u_mat + static_cast<size_t>(i) * kGdpValueDim;
      const float* w_row = w_mat + static_cast<size_t>(i) * kGdpKeyDim;
      for (uint32_t c = 0u; c < kGdpValueDim; ++c) {
        float ws = 0.0f;
        for (uint32_t d = 0u; d < kGdpKeyDim; ++d) {
          ws = std::fma(w_row[d], st[d][c], ws);
        }
        delta[i][c] = u_row[c] - ws;
      }
    }

    // 2. GEMM 2: Token Readouts O_c [clen, 32] = Q_init * S_{c-1} + M_c * Delta_c
    for (uint32_t t = 0u; t < clen; ++t) {
      const float* q_vec = q_norm + (static_cast<size_t>(t0 + t) * kGdpKeyHeads + kh) * kGdpKeyDim;
      const float* qk_row = qk_mat + static_cast<size_t>(t) * kWyChunkSteps;
      const float gi = g_init[t];
      const uint32_t max_j = t * kGdpUpdates + 2u;
      float* ro_dst = readout_out + (static_cast<size_t>(t0 + t) * kGdpValueHeads + vh) * kGdpValueDim;

      for (uint32_t c = 0u; c < kGdpValueDim; ++c) {
        float qs = 0.0f;
        for (uint32_t d = 0u; d < kGdpKeyDim; ++d) {
          qs = std::fma(q_vec[d], st[d][c], qs);
        }
        float acc = gi * qs;
        for (uint32_t j = 0u; j <= max_j; ++j) {
          const float m_tj = g_pair[t][j / kGdpUpdates] * qk_row[j];
          acc = std::fma(m_tj, delta[j][c], acc);
        }
        ro_dst[c] = acc;
      }
    }

    // 3. GEMM 3: State Advance S_c [64, 32] = g_all * S_{c-1} + K_end^T [64, asteps] * Delta_c [asteps, 32]
    const uint32_t t_last = clen - 1u;
    const float g_all = g_init[t_last];
    for (uint32_t d = 0u; d < kGdpKeyDim; ++d) {
      for (uint32_t c = 0u; c < kGdpValueDim; ++c) {
        st[d][c] *= g_all;
      }
    }
    for (uint32_t j = 0u; j < asteps; ++j) {
      const float g_end = g_pair[t_last][j / kGdpUpdates];
      const size_t sub_j = static_cast<size_t>(t0) * kGdpUpdates + j;
      const float* k_vec = k_norm + (sub_j * kGdpKeyHeads + kh) * kGdpKeyDim;
      for (uint32_t d = 0u; d < kGdpKeyDim; ++d) {
        const float kw = g_end * k_vec[d];
        for (uint32_t c = 0u; c < kGdpValueDim; ++c) {
          st[d][c] = std::fma(kw, delta[j][c], st[d][c]);
        }
      }
    }

    if (bf16_resting_state) {
      for (uint32_t d = 0u; d < kGdpKeyDim; ++d) {
        for (uint32_t c = 0u; c < kGdpValueDim; ++c) {
          st[d][c] = round_bf16(st[d][c]);
        }
      }
    }
  }

  for (uint32_t d = 0u; d < kGdpKeyDim; ++d) {
    for (uint32_t c = 0u; c < kGdpValueDim; ++c) {
      state_s_vh[d * kGdpValueDim + c] = st[d][c];
    }
  }
}

// Unified multi-slice (_packed) & single-sequence Compact-WY32 entry points
inline void gdp_scan_chunk_wy32_packed_f32(
    const float* q_norm,
    const float* k_norm,
    const float* v_conv,
    const float* decay,
    const float* beta,
    float* const* slot_gdp_s_ptrs,
    const Dory2PackedSliceMeta* slices,
    uint32_t n_slices,
    uint32_t vgdp,
    float* readout_out,
    uint32_t v_stride,
    GdpWy32Scratch& scratch,
    const GdpWy32Options& opts = {}) {
  std::vector<Dory2WyChunkTask> tasks;
  std::vector<uint32_t> slice_task_base(n_slices, 0u);
  for (uint32_t si = 0u; si < n_slices; ++si) {
    slice_task_base[si] = static_cast<uint32_t>(tasks.size());
    const uint32_t len = slices[si].tok_len;
    const uint32_t nc = (len + kWyChunkTokens - 1u) / kWyChunkTokens;
    for (uint32_t ci = 0u; ci < nc; ++ci) {
      const uint32_t off = slices[si].tok_off + ci * kWyChunkTokens;
      const uint32_t clen = std::min<uint32_t>(kWyChunkTokens, slices[si].tok_off + len - off);
      tasks.push_back(Dory2WyChunkTask{si, off, clen, 0u});
    }
  }
  const uint32_t total_chunks = static_cast<uint32_t>(tasks.size());
  if (total_chunks == 0u) return;
  scratch.ensure(total_chunks);

  auto run_parallel = [&](uint32_t n_jobs, auto&& fn) {
    if (opts.num_threads <= 1u || n_jobs <= 1u) {
      for (uint32_t idx = 0u; idx < n_jobs; ++idx) fn(idx);
      return;
    }
    const uint32_t nw = std::min<uint32_t>(opts.num_threads, n_jobs);
    std::vector<std::thread> pool;
    pool.reserve(nw);
    for (uint32_t w = 0u; w < nw; ++w) {
      pool.emplace_back([&, w]() {
        for (uint32_t idx = w; idx < n_jobs; idx += nw) fn(idx);
      });
    }
    for (auto& th : pool) th.join();
  };

  // Stage 0: 8 * total_chunks parallel Gram blocks
  run_parallel(total_chunks * kGdpKeyHeads, [&](uint32_t job) {
    const uint32_t ctask = job / kGdpKeyHeads;
    const uint32_t kh = job % kGdpKeyHeads;
    const auto& tk = tasks[ctask];
    float* kk_dst =
        scratch.gram_kk.data() + (static_cast<size_t>(ctask) * kGdpKeyHeads + kh) * kWyChunkSteps * kWyChunkSteps;
    float* qk_dst =
        scratch.gram_qk.data() + (static_cast<size_t>(ctask) * kGdpKeyHeads + kh) * kWyChunkTokens * kWyChunkSteps;
    wy32_stage0_gram_chunk(
        q_norm, k_norm, tk.tok_off, tk.chunk_len, kh, opts.bf16_gram_tiles, kk_dst, qk_dst);
  });

  // Stage 1: 96 * total_chunks parallel Block-16 WY triangular solves
  run_parallel(total_chunks * kGdpValueHeads, [&](uint32_t job) {
    const uint32_t vh = job / total_chunks;
    const uint32_t ctask = job % total_chunks;
    const uint32_t kh = vh / kGdpGroupSize;
    const auto& tk = tasks[ctask];
    const float* kk_src =
        scratch.gram_kk.data() + (static_cast<size_t>(ctask) * kGdpKeyHeads + kh) * kWyChunkSteps * kWyChunkSteps;
    float* u_dst = scratch.wy_u.data() +
                   (static_cast<size_t>(vh) * total_chunks + ctask) * kWyChunkSteps * kGdpValueDim;
    float* w_dst = scratch.wy_w.data() +
                   (static_cast<size_t>(vh) * total_chunks + ctask) * kWyChunkSteps * kGdpKeyDim;
    wy32_stage1_solve_chunk(
        k_norm, v_conv, decay, beta, kk_src,
        tk.tok_off, tk.chunk_len, v_stride, vh, u_dst, w_dst);
  });

  // Stage 2: 96 * n_slices parallel chunk state propagations
  run_parallel(n_slices * kGdpValueHeads, [&](uint32_t job) {
    const uint32_t si = job / kGdpValueHeads;
    const uint32_t vh = job % kGdpValueHeads;
    const auto& sl = slices[si];
    if (sl.tok_len == 0u) return;
    float* s_vh = slot_gdp_s_ptrs[sl.slot] +
                  (static_cast<size_t>(vgdp) * kGdpValueHeads + vh) * kGdpKeyDim * kGdpValueDim;
    const float* u_vh =
        scratch.wy_u.data() + static_cast<size_t>(vh) * total_chunks * kWyChunkSteps * kGdpValueDim;
    const float* w_vh =
        scratch.wy_w.data() + static_cast<size_t>(vh) * total_chunks * kWyChunkSteps * kGdpKeyDim;
    wy32_stage2_prop_sequence(
        q_norm, k_norm, decay, scratch.gram_qk.data(),
        u_vh, w_vh, s_vh, readout_out,
        sl.tok_off, sl.tok_len, slice_task_base[si], vh, opts.bf16_resting_state);
  });
}

inline void gdp_scan_chunk_wy32_f32(
    const float* q_norm,
    const float* k_norm,
    const float* v_conv,
    const float* decay,
    const float* beta,
    float* state_s,
    float* readout_out,
    uint32_t T,
    uint32_t v_stride,
    GdpWy32Scratch& scratch,
    const GdpWy32Options& opts = {}) {
  float* slot_ptrs[1] = {state_s};
  const Dory2PackedSliceMeta sl{0, 0u, T, 0u};
  gdp_scan_chunk_wy32_packed_f32(
      q_norm, k_norm, v_conv, decay, beta,
      slot_ptrs, &sl, 1u, 0u, readout_out, v_stride, scratch, opts);
}

// ============================================================================
// 3. Embedded NVIDIA CUDA & AMD Catalyst-AQL (gfx1151 / gfx1201 Wave32) Kernels
// ============================================================================
#if defined(__CUDACC__) || defined(__HIP_PLATFORM_AMD__)

// Stage 0: Shared Key-Head Gram Matrices K*K^T [96,96] and Q*K^T [32,96]
// Grid: (8, total_chunks, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) k_dory2_gdp_wy32_gram_kh8(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const Dory2WyChunkTask* __restrict__ tasks,
    float* __restrict__ out_kk,
    float* __restrict__ out_qk,
    uint32_t total_chunks) {
  const uint32_t kh = blockIdx.x;
  const uint32_t ctask = blockIdx.y;
  if (kh >= kGdpKeyHeads || ctask >= total_chunks) return;
  const uint32_t tid = threadIdx.x;

  const Dory2WyChunkTask tk = tasks[ctask];
  const uint32_t asteps = tk.chunk_len * kGdpUpdates;

  __shared__ float s_k[96][64];
  __shared__ float s_q[32][64];

  for (uint32_t idx = tid; idx < 96u * 64u; idx += 128u) {
    const uint32_t i = idx >> 6u;
    const uint32_t d = idx & 63u;
    if (i < asteps) {
      const size_t sub = static_cast<size_t>(tk.tok_off) * kGdpUpdates + i;
      s_k[i][d] = k_norm[(sub * kGdpKeyHeads + kh) * kGdpKeyDim + d];
    } else {
      s_k[i][d] = 0.0f;
    }
  }
  for (uint32_t idx = tid; idx < 32u * 64u; idx += 128u) {
    const uint32_t t = idx >> 6u;
    const uint32_t d = idx & 63u;
    if (t < tk.chunk_len) {
      s_q[t][d] = q_norm[(static_cast<size_t>(tk.tok_off + t) * kGdpKeyHeads + kh) * kGdpKeyDim + d];
    } else {
      s_q[t][d] = 0.0f;
    }
  }
  __syncthreads();

  float* kk_dst = out_kk + (static_cast<size_t>(ctask) * kGdpKeyHeads + kh) * 96u * 96u;
  for (uint32_t idx = tid; idx < 96u * 96u; idx += 128u) {
    const uint32_t i = idx / 96u;
    const uint32_t j = idx % 96u;
    float acc = 0.0f;
    if (j < i && i < asteps) {
      #pragma unroll 8
      for (uint32_t d = 0u; d < 64u; ++d) {
        acc = fmaf(s_k[i][d], s_k[j][d], acc);
      }
    }
    kk_dst[idx] = acc;
  }

  float* qk_dst = out_qk + (static_cast<size_t>(ctask) * kGdpKeyHeads + kh) * 32u * 96u;
  for (uint32_t idx = tid; idx < 32u * 96u; idx += 128u) {
    const uint32_t t = idx / 96u;
    const uint32_t j = idx % 96u;
    float acc = 0.0f;
    if (t < tk.chunk_len && j <= (t * 3u + 2u)) {
      #pragma unroll 8
      for (uint32_t d = 0u; d < 64u; ++d) {
        acc = fmaf(s_q[t][d], s_k[j][d], acc);
      }
    }
    qk_dst[idx] = acc;
  }
}

// Stage 1: Per-(value-head, chunk) 96-column parallel Block-16 Compact-WY Solve
// Threads col = 0..31 solve U_c [96, 32]; threads col = 32..95 solve W_c [96, 64] in parallel!
// Grid: (96, total_chunks, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) k_dory2_gdp_wy32_solve(
    const float* __restrict__ k_norm,
    const float* __restrict__ v_conv,
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const float* __restrict__ gram_kk,
    const Dory2WyChunkTask* __restrict__ tasks,
    float* __restrict__ out_u,
    float* __restrict__ out_w,
    uint32_t total_chunks,
    uint32_t v_stride) {
  const uint32_t vh = blockIdx.x;
  const uint32_t ctask = blockIdx.y;
  if (vh >= kGdpValueHeads || ctask >= total_chunks) return;
  const uint32_t kh = vh / kGdpGroupSize;
  const uint32_t tid = threadIdx.x;

  const Dory2WyChunkTask tk = tasks[ctask];
  const uint32_t clen = tk.chunk_len;
  const uint32_t asteps = clen * 3u;

  __shared__ float s_d_tok[32];
  __shared__ float s_g_init[32];
  __shared__ float s_g_pair[32][32];
  __shared__ float s_L_blk[16][96];

  if (tid < 32u) {
    s_d_tok[tid] = (tid < clen)
                       ? decay[static_cast<size_t>(tk.tok_off + tid) * kGdpValueHeads + vh]
                       : 1.0f;
  }
  __syncthreads();

  if (tid == 0u) {
    float p = 1.0f;
    for (uint32_t t = 0u; t < 32u; ++t) {
      p *= s_d_tok[t];
      s_g_init[t] = p;
    }
  }
  if (tid < 32u) {
    for (uint32_t t_hi = 0u; t_hi < tid; ++t_hi) s_g_pair[t_hi][tid] = 0.0f;
    s_g_pair[tid][tid] = 1.0f;
    float p = 1.0f;
    for (uint32_t t_hi = tid + 1u; t_hi < 32u; ++t_hi) {
      p *= s_d_tok[t_hi];
      s_g_pair[t_hi][tid] = p;
    }
  }
  __syncthreads();

  // Each active column thread col in [0..95] holds its 96-element column of [U | W] in registers!
  float col_vals[96];
  if (tid < 96u) {
    for (uint32_t i = 0u; i < 96u; ++i) {
      if (i >= asteps) {
        col_vals[i] = 0.0f;
        continue;
      }
      const uint32_t ti = i / 3u;
      const uint32_t ui = i % 3u;
      const size_t sub_i = static_cast<size_t>(tk.tok_off) * 3u + i;
      const float bi = beta[sub_i * kGdpValueHeads + vh];
      if (tid < 32u) {
        const float v = v_conv[static_cast<size_t>(tk.tok_off + ti) * v_stride +
                               (ui * kGdpValueHeads + vh) * 32u + tid];
        col_vals[i] = bi * v;
      } else {
        const float k = k_norm[(sub_i * kGdpKeyHeads + kh) * 64u + (tid - 32u)];
        col_vals[i] = (bi * s_g_init[ti]) * k;
      }
    }
  }

  const float* kk_base = gram_kk + (static_cast<size_t>(ctask) * kGdpKeyHeads + kh) * 96u * 96u;

  // Stream L in 6 horizontal strips of 16x96 (6 KiB LDS -> high multi-WG occupancy, 0 VGPR spills!)
  for (uint32_t b = 0u; b < 6u; ++b) {
    const uint32_t r0 = b * 16u;
    if (r0 >= asteps) break;
    const uint32_t r_lim = min(r0 + 16u, asteps);

    for (uint32_t idx = tid; idx < 16u * 96u; idx += 128u) {
      const uint32_t lr = idx / 96u;
      const uint32_t j = idx % 96u;
      const uint32_t i = r0 + lr;
      float lv = 0.0f;
      if (i < r_lim && j < i) {
        const size_t sub_i = static_cast<size_t>(tk.tok_off) * 3u + i;
        const float bi = beta[sub_i * kGdpValueHeads + vh];
        lv = bi * s_g_pair[i / 3u][j / 3u] * kk_base[static_cast<size_t>(i) * 96u + j];
      }
      s_L_blk[lr][j] = lv;
    }
    __syncthreads();

    if (tid < 96u) {
      for (uint32_t lr = 0u; lr < (r_lim - r0); ++lr) {
        const uint32_t i = r0 + lr;
        float acc = col_vals[i];
        for (uint32_t j = 0u; j < i; ++j) {
          acc = fmaf(-s_L_blk[lr][j], col_vals[j], acc);
        }
        col_vals[i] = acc;
      }
    }
    __syncthreads();
  }

  if (tid < 32u) {
    float* u_dst = out_u + (static_cast<size_t>(vh) * total_chunks + ctask) * 96u * 32u;
    for (uint32_t i = 0u; i < 96u; ++i) u_dst[i * 32u + tid] = col_vals[i];
  } else if (tid < 96u) {
    const uint32_t d = tid - 32u;
    float* w_dst = out_w + (static_cast<size_t>(vh) * total_chunks + ctask) * 96u * 64u;
    for (uint32_t i = 0u; i < 96u; ++i) w_dst[i * 64u + d] = col_vals[i];
  }
}

// Stage 2: Packed Multi-Slot Chunk State Propagation & Readout
// Grid: (96, n_slices, 1), Block: (32, 1, 1) — each thread owns 1 value column c in [0..31]!
extern "C" __global__ void __launch_bounds__(32) k_dory2_gdp_wy32_prop_packed(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ decay,
    const float* __restrict__ gram_qk,
    const float* __restrict__ wy_u,
    const float* __restrict__ wy_w,
    uint64_t* __restrict__ slot_gdp_s_ptrs,
    const Dory2PackedSliceMeta* __restrict__ slices,
    const uint32_t* __restrict__ slice_task_base,
    float* __restrict__ readout_out,
    uint32_t total_chunks,
    uint32_t n_slices,
    uint32_t vgdp) {
  const uint32_t vh = blockIdx.x;
  const uint32_t si = blockIdx.y;
  if (vh >= kGdpValueHeads || si >= n_slices) return;
  const uint32_t kh = vh / kGdpGroupSize;
  const uint32_t col = threadIdx.x;

  const Dory2PackedSliceMeta sl = slices[si];
  if (sl.tok_len == 0u) return;

  float* sh = reinterpret_cast<float*>(slot_gdp_s_ptrs[sl.slot]) +
              (static_cast<size_t>(vgdp) * kGdpValueHeads + vh) * 64u * 32u;
  float st[64];
  #pragma unroll
  for (uint32_t d = 0u; d < 64u; ++d) st[d] = sh[d * 32u + col];

  __shared__ float s_d_tok[32];
  __shared__ float s_g_init[32];
  __shared__ float s_g_pair[32][32];

  const uint32_t n_chunks = (sl.tok_len + 31u) / 32u;
  const uint32_t base_task = slice_task_base[si];
  float delta[96];

  for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
    const uint32_t t0 = sl.tok_off + ci * 32u;
    const uint32_t clen = min(32u, sl.tok_off + sl.tok_len - t0);
    const uint32_t asteps = clen * 3u;
    const uint32_t ctask = base_task + ci;

    s_d_tok[col] = (col < clen)
                       ? decay[static_cast<size_t>(t0 + col) * kGdpValueHeads + vh]
                       : 1.0f;
    __syncthreads();
    if (col == 0u) {
      float p = 1.0f;
      for (uint32_t t = 0u; t < 32u; ++t) { p *= s_d_tok[t]; s_g_init[t] = p; }
    }
    for (uint32_t t_hi = 0u; t_hi < col; ++t_hi) s_g_pair[t_hi][col] = 0.0f;
    s_g_pair[col][col] = 1.0f;
    float p = 1.0f;
    for (uint32_t t_hi = col + 1u; t_hi < 32u; ++t_hi) {
      p *= s_d_tok[t_hi];
      s_g_pair[t_hi][col] = p;
    }
    __syncthreads();

    const float* u_mat = wy_u + (static_cast<size_t>(vh) * total_chunks + ctask) * 96u * 32u;
    const float* w_mat = wy_w + (static_cast<size_t>(vh) * total_chunks + ctask) * 96u * 64u;
    const float* qk_mat = gram_qk + (static_cast<size_t>(ctask) * kGdpKeyHeads + kh) * 32u * 96u;

    for (uint32_t i = 0u; i < asteps; ++i) {
      const float* w_row = w_mat + static_cast<size_t>(i) * 64u;
      float ws = 0.0f;
      #pragma unroll 8
      for (uint32_t d = 0u; d < 64u; ++d) ws = fmaf(w_row[d], st[d], ws);
      delta[i] = u_mat[i * 32u + col] - ws;
    }

    for (uint32_t t = 0u; t < clen; ++t) {
      const float* q_vec = q_norm + (static_cast<size_t>(t0 + t) * kGdpKeyHeads + kh) * 64u;
      const float* qk_row = qk_mat + static_cast<size_t>(t) * 96u;
      float qs = 0.0f;
      #pragma unroll 8
      for (uint32_t d = 0u; d < 64u; ++d) qs = fmaf(q_vec[d], st[d], qs);
      float acc = s_g_init[t] * qs;
      const uint32_t max_j = t * 3u + 2u;
      for (uint32_t j = 0u; j <= max_j; ++j) {
        acc = fmaf(s_g_pair[t][j / 3u] * qk_row[j], delta[j], acc);
      }
      readout_out[(static_cast<size_t>(t0 + t) * kGdpValueHeads + vh) * 32u + col] = acc;
    }

    const uint32_t t_last = clen - 1u;
    const float g_all = s_g_init[t_last];
    #pragma unroll
    for (uint32_t d = 0u; d < 64u; ++d) st[d] *= g_all;

    for (uint32_t j = 0u; j < asteps; ++j) {
      const float dj = s_g_pair[t_last][j / 3u] * delta[j];
      const size_t sub_j = static_cast<size_t>(t0) * 3u + j;
      const float* k_vec = k_norm + (sub_j * kGdpKeyHeads + kh) * 64u;
      #pragma unroll 8
      for (uint32_t d = 0u; d < 64u; ++d) st[d] = fmaf(dj, k_vec[d], st[d]);
    }
    __syncthreads();
  }

  #pragma unroll
  for (uint32_t d = 0u; d < 64u; ++d) sh[d * 32u + col] = st[d];
}

#endif  // defined(__CUDACC__) || defined(__HIP_PLATFORM_AMD__)

}  // namespace kps::keel::dory2_wy32
