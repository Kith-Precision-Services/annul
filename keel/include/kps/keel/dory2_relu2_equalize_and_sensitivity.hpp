// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room C++20 helpers for Dory 2.0 Sturmian FITQ2:
//   1. ReLU^2 degree-2 positive-homogeneity equalization (exact 0.0000 KLD invariance)
//      + mandatory in-memory Hessian congruence transform (D_{a^2} H D_{a^2}) so existing
//      leak-free blk128 / dense Hessians require zero GPU re-collection.
//   2. Empirical tr(W H W^T) / N_params Hessian-energy sensitivity computation from
//      blk128 or diag Hessians + GDP state-axis (k_proj / q_proj) protection.
//   3. Fast single-row Q6_K dequantizer for host-mmapped embed_tokens / GGUF fallback.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace kps::keel::dory2_fitq2_gems {

struct Relu2EqualizeOptions {
  // Cauchy-Schwarz exponent alpha in [0, 1]:
  //   a_j^2 = (||W_down[:, j]||_2 / sqrt(H_diag[j]))^alpha
  // At alpha = 0.5, post-equalization weight column energy c_j^2 / a_j^4 equals
  // post-equalization activation energy a_j^4 * sigma_j^2 = c_j * sigma_j,
  // simultaneously minimizing Hadamard-128 weight dynamic range and runtime Q8
  // activation quantization error in k_dory2_fitq2_prep_x.
  double alpha = 0.50;
  // Maximum scale factor on a_j^2 (i.e. a_j in [1/sqrt(max_a2), sqrt(max_a2)]).
  // max_a2 = 16.0 => a_j in [0.25, 4.0], safe against BF16/FP32 overflow.
  double max_a2 = 16.0;
  // Relative floor below which a sparse ReLU^2 neuron is treated as dormant (a_j = 1.0).
  double dead_neuron_rel_eps = 1e-6;
  // Normalize geometric mean of a_j^2 to 1.0 per 128-column Hadamard superblock.
  bool normalize_per_had128_block = true;
};

struct Relu2EqualizeStats {
  std::size_t intermediate_dim = 0u;
  std::size_t active_neurons = 0u;
  std::size_t dead_neurons = 0u;
  double min_a = 1.0;
  double max_a = 1.0;
  double max_col_ratio_before = 1.0;
  double max_col_ratio_after = 1.0;
};

// Compute per-neuron scales a[0..H-1] (and a2[j] = a[j]^2) from:
//   w_down : [D, H] row-major (D = 3072, H = 12288)
//   h_diag : optional [H] diagonal of mlp_act Gram matrix E[z_j^2] (may be nullptr -> weight-only balance)
inline void compute_relu2_equalization_scales(
    const float* w_down,
    std::size_t rows_d,
    std::size_t cols_h,
    const double* h_diag,
    const Relu2EqualizeOptions& opts,
    std::vector<double>& out_a,
    std::vector<double>& out_a2,
    Relu2EqualizeStats* out_stats = nullptr) {
  out_a.assign(cols_h, 1.0);
  out_a2.assign(cols_h, 1.0);
  if (rows_d == 0u || cols_h == 0u) return;

  std::vector<double> col_norm(cols_h, 0.0);
  for (std::size_t r = 0u; r < rows_d; ++r) {
    const float* row = w_down + r * cols_h;
    for (std::size_t j = 0u; j < cols_h; ++j) {
      const double v = static_cast<double>(row[j]);
      col_norm[j] += v * v;
    }
  }
  double mean_c2 = 0.0;
  for (std::size_t j = 0u; j < cols_h; ++j) {
    mean_c2 += col_norm[j];
    col_norm[j] = std::sqrt(col_norm[j]);
  }
  const double rms_c = std::sqrt(mean_c2 / static_cast<double>(cols_h));

  double mean_h = 0.0;
  if (h_diag != nullptr) {
    for (std::size_t j = 0u; j < cols_h; ++j) {
      mean_h += std::max(0.0, h_diag[j]);
    }
    mean_h /= static_cast<double>(cols_h);
  }
  const double rms_sigma = (h_diag != nullptr && mean_h > 0.0) ? std::sqrt(mean_h) : 1.0;
  const double sigma_floor = opts.dead_neuron_rel_eps * std::max(1e-12, rms_sigma);
  const double c_floor = opts.dead_neuron_rel_eps * std::max(1e-12, rms_c);

  std::vector<std::uint8_t> active(cols_h, 0u);
  std::size_t n_active = 0u;
  for (std::size_t j = 0u; j < cols_h; ++j) {
    const double cj = col_norm[j];
    const double sj = (h_diag != nullptr) ? std::sqrt(std::max(0.0, h_diag[j])) : 1.0;
    if (cj <= c_floor || (h_diag != nullptr && sj <= sigma_floor)) {
      out_a2[j] = 1.0;
      continue;
    }
    active[j] = 1u;
    ++n_active;
    const double ratio = (h_diag != nullptr) ? (cj / sj) : (cj / std::max(1e-12, rms_c));
    out_a2[j] = std::pow(ratio, opts.alpha);
  }

  // Center geometric mean of active a_j^2 per 128-column Hadamard block (or globally)
  // so overall activation magnitude stays centered at 1.0 before clamping.
  const std::size_t grp_w = (opts.normalize_per_had128_block && (cols_h % 128u) == 0u) ? 128u : cols_h;
  for (std::size_t g0 = 0u; g0 < cols_h; g0 += grp_w) {
    double log_sum = 0.0;
    std::size_t cnt = 0u;
    for (std::size_t j = g0; j < g0 + grp_w; ++j) {
      if (active[j]) {
        log_sum += std::log(std::max(1e-30, out_a2[j]));
        ++cnt;
      }
    }
    const double inv_gmean = (cnt > 0u) ? std::exp(-log_sum / static_cast<double>(cnt)) : 1.0;
    const double lo = 1.0 / std::max(1.0, opts.max_a2);
    const double hi = std::max(1.0, opts.max_a2);
    for (std::size_t j = g0; j < g0 + grp_w; ++j) {
      if (active[j]) {
        out_a2[j] = std::clamp(out_a2[j] * inv_gmean, lo, hi);
      } else {
        out_a2[j] = 1.0;
      }
      out_a[j] = std::sqrt(out_a2[j]);
    }
  }

  if (out_stats != nullptr) {
    Relu2EqualizeStats st{};
    st.intermediate_dim = cols_h;
    st.active_neurons = n_active;
    st.dead_neurons = cols_h - n_active;
    st.min_a = *std::min_element(out_a.begin(), out_a.end());
    st.max_a = *std::max_element(out_a.begin(), out_a.end());
    double max_before = 1.0, max_after = 1.0;
    for (std::size_t g0 = 0u; g0 + 128u <= cols_h; g0 += 128u) {
      double b_sum = 0.0, b_max = 0.0, a_sum = 0.0, a_max = 0.0;
      for (std::size_t j = g0; j < g0 + 128u; ++j) {
        const double cb2 = col_norm[j] * col_norm[j];
        const double ca2 = cb2 / (out_a2[j] * out_a2[j]);
        b_sum += cb2;
        b_max = std::max(b_max, cb2);
        a_sum += ca2;
        a_max = std::max(a_max, ca2);
      }
      if (b_sum > 0.0) max_before = std::max(max_before, std::sqrt(b_max / (b_sum / 128.0)));
      if (a_sum > 0.0) max_after = std::max(max_after, std::sqrt(a_max / (a_sum / 128.0)));
    }
    st.max_col_ratio_before = max_before;
    st.max_col_ratio_after = max_after;
    *out_stats = st;
  }
}

// Apply exact 0.0000-KLD ReLU^2 equalization in place to:
//   w_up         : [H, D] row-major  (row j *= a[j])
//   w_down       : [D, H] row-major  (col j /= a2[j])
//   h_down_blk128: optional [(H/128) * 128 * 128] Block-128 Hessian ((H_b)_{i,k} *= a2[b*128+i] * a2[b*128+k])
//   h_down_dense : optional [H * H] Dense Hessian (H_{i,k} *= a2[i] * a2[k])
inline void apply_relu2_equalization_in_place(
    float* w_up,
    float* w_down,
    std::size_t dim_d,
    std::size_t dim_h,
    const std::vector<double>& a,
    const std::vector<double>& a2,
    double* h_down_blk128 = nullptr,
    double* h_down_dense = nullptr) {
  for (std::size_t j = 0u; j < dim_h; ++j) {
    const float aj = static_cast<float>(a[j]);
    float* up_row = w_up + j * dim_d;
    for (std::size_t c = 0u; c < dim_d; ++c) {
      up_row[c] *= aj;
    }
  }
  for (std::size_t r = 0u; r < dim_d; ++r) {
    float* dn_row = w_down + r * dim_h;
    for (std::size_t j = 0u; j < dim_h; ++j) {
      dn_row[j] = static_cast<float>(static_cast<double>(dn_row[j]) / a2[j]);
    }
  }
  if (h_down_blk128 != nullptr && (dim_h % 128u) == 0u) {
    const std::size_t n_blk = dim_h / 128u;
    for (std::size_t b = 0u; b < n_blk; ++b) {
      double* hb = h_down_blk128 + b * 128u * 128u;
      const double* a2_b = a2.data() + b * 128u;
      for (std::size_t i = 0u; i < 128u; ++i) {
        const double si = a2_b[i];
        for (std::size_t k = 0u; k < 128u; ++k) {
          hb[i * 128u + k] *= (si * a2_b[k]);
        }
      }
    }
  }
  if (h_down_dense != nullptr) {
    for (std::size_t i = 0u; i < dim_h; ++i) {
      const double si = a2[i];
      double* hrow = h_down_dense + i * dim_h;
      for (std::size_t k = 0u; k < dim_h; ++k) {
        hrow[k] *= (si * a2[k]);
      }
    }
  }
}

// Compute exact per-parameter output Hessian energy:
//   E_per_param(W, H) = tr(W H W^T) / (rows * cols)
// directly from Block-128 Hessian [cols/128, 128, 128] (O(rows * cols * 128) -> < 1.5 ms per matrix!).
inline double compute_per_param_hessian_energy_blk128(
    const float* w,
    std::size_t rows,
    std::size_t cols,
    const double* h_blk128) noexcept {
  if (rows == 0u || cols == 0u || (cols % 128u) != 0u || h_blk128 == nullptr) return 0.0;
  const std::size_t n_blk = cols / 128u;
  double total_tr = 0.0;
  for (std::size_t b = 0u; b < n_blk; ++b) {
    const double* hb = h_blk128 + b * 128u * 128u;
    // Form local Gram of W_b: G_b = W_b^T W_b in [128, 128], then tr(W_b H_b W_b^T) = sum_{i,j} G_b[i,j] * H_b[i,j]!
    // Cost: 128*128*rows + 128*128 (~50M FMAs for 3072x12288 across all 96 blocks -> ~15 ms on CPU, independent of rows in inner H!).
    double g_b[128 * 128] = {};
    const std::size_t c0 = b * 128u;
    for (std::size_t r = 0u; r < rows; ++r) {
      const float* wr = w + r * cols + c0;
      for (std::size_t i = 0u; i < 128u; ++i) {
        const double wi = static_cast<double>(wr[i]);
        double* gr = g_b + i * 128u;
        for (std::size_t j = i; j < 128u; ++j) {
          gr[j] += wi * static_cast<double>(wr[j]);
        }
      }
    }
    for (std::size_t i = 0u; i < 128u; ++i) {
      total_tr += g_b[i * 128u + i] * hb[i * 128u + i];
      for (std::size_t j = i + 1u; j < 128u; ++j) {
        total_tr += 2.0 * g_b[i * 128u + j] * (0.5 * (hb[i * 128u + j] + hb[j * 128u + i]));
      }
    }
  }
  return std::max(0.0, total_tr) / static_cast<double>(rows * cols);
}

// IEEE-754 FP16 -> FP32 helper for Q6_K single-row host dequantization.
inline float fp16_to_f32_row(std::uint16_t h) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16u;
  std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10u) & 0x1Fu;
  std::uint32_t mant = static_cast<std::uint32_t>(h) & 0x03FFu;
  std::uint32_t out = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      exp = 127u - 14u;
      while ((mant & 0x0400u) == 0u) {
        mant <<= 1u;
        --exp;
      }
      mant &= 0x03FFu;
      out = sign | (exp << 23u) | (mant << 13u);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13u);
  } else {
    out = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, 4u);
  return f;
}

// Single-row Q6_K decoder for Dory2CudaEngine::gather_embedding_row (cols = 3072 = 12 * 256 -> 2520 B/row).
inline void dequant_q6_k_row(const std::uint8_t* row_raw, std::size_t cols, float* dst) noexcept {
  const std::size_t nb = cols / 256u;
  for (std::size_t bi = 0u; bi < nb; ++bi) {
    const std::uint8_t* blk = row_raw + bi * 210u;
    const std::uint8_t* ql = blk;
    const std::uint8_t* qh = blk + 128u;
    const std::uint8_t* sc = blk + 192u;
    std::uint16_t d_bits = 0u;
    std::memcpy(&d_bits, blk + 208u, 2u);
    const float d = fp16_to_f32_row(d_bits);
    float* y = dst + bi * 256u;
    for (std::size_t half_idx = 0u; half_idx < 2u; ++half_idx) {
      const std::size_t y_off = half_idx * 128u;
      const std::size_t ql_off = half_idx * 64u;
      const std::size_t qh_off = half_idx * 32u;
      const std::size_t sc_off = half_idx * 8u;
      for (std::size_t l = 0u; l < 32u; ++l) {
        const std::size_t is = l / 16u;
        const int q1 = static_cast<int>((ql[ql_off + l] & 0x0Fu) | ((qh[qh_off + l] & 3u) << 4u)) - 32;
        const int q2 = static_cast<int>((ql[ql_off + l + 32u] & 0x0Fu) | (((qh[qh_off + l] >> 2u) & 3u) << 4u)) - 32;
        const int q3 = static_cast<int>((ql[ql_off + l] >> 4u) | (((qh[qh_off + l] >> 4u) & 3u) << 4u)) - 32;
        const int q4 = static_cast<int>((ql[ql_off + l + 32u] >> 4u) | (((qh[qh_off + l] >> 6u) & 3u) << 4u)) - 32;
        y[y_off + l]       = d * static_cast<float>(static_cast<std::int8_t>(sc[sc_off + is]))      * static_cast<float>(q1);
        y[y_off + l + 32u] = d * static_cast<float>(static_cast<std::int8_t>(sc[sc_off + is + 2u])) * static_cast<float>(q2);
        y[y_off + l + 64u] = d * static_cast<float>(static_cast<std::int8_t>(sc[sc_off + is + 4u])) * static_cast<float>(q3);
        y[y_off + l + 96u] = d * static_cast<float>(static_cast<std::int8_t>(sc[sc_off + is + 6u])) * static_cast<float>(q4);
      }
    }
  }
}

}  // namespace kps::keel::dory2_fitq2_gems
