// SPDX-License-Identifier: Apache-2.0
//
// Copyright 2026 KPS Contributors
//
// Standalone C++20 reference, CUDA (__CUDACC__), and AMD AQL/HIP
// (__HIP_PLATFORM_AMD__) device kernels for Dory 2.0 Pillar 1 Wave-1:
//   1. k_dory2_gemv_i8_mr8         -- M=1..8 register-broadcast INT8 GEMV
//   2. k_dory2_gemv_fitq2_t5p5_mr8 -- M=1..8 register-broadcast FITQ2 T5P5 GEMV
//   3. k_dory2_cond_lora256_mr8    -- Single-launch fused LoRA-256 down + gate + up
//
// Eliminates the M>=2 matrix-tile cliff for speculative verification (M=5 in a
// single weight-read pass instead of two passes of 4) and fuses the conditioned
// adapter down-proj, gate scale, and up-proj residual add into one launch.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace kps::keel::dory2_mr8 {

// ---------------------------------------------------------------------------
// Kernel argument structs (ABI-compatible with Metal / OpenCL / CUDA / HIP)
// ---------------------------------------------------------------------------

struct Dory2GemmI8Mr8Args {
    const int8_t* w_i8;
    const float* s_eff;
    const int8_t* x_q8;
    const float* x_ds;  // packed pairs: [d0, s0, d1, s1, ...] (float2 layout)
    const float* bias;
    float* y;
    uint32_t rows;
    uint32_t K_pad;
    uint32_t batch;
    uint32_t out_stride;
    uint32_t col_offset;
    uint32_t add_mode;
};

struct Dory2GemvFitq2T5p5Mr8Args {
    const uint32_t* tiles;
    const float* s_eff;
    const int8_t* x_q8;
    const float* x_ds;  // packed pairs: [d0, s0, d1, s1, ...] (float2 layout)
    const float* bias;
    float* y;
    uint32_t rows;
    uint32_t K_pad;
    uint32_t batch;
    uint32_t out_stride;
    uint32_t col_offset;
    uint32_t add_mode;
};

struct Dory2CondLora256Mr8Args {
    const uint16_t* w_down_bf16;   // [rank, hidden] row-major BF16
    const uint16_t* w_up_bf16;     // [hidden, rank] row-major BF16
    const float* adapter_gate;     // [rank] FP32
    const float* x_in;             // [batch, hidden] FP32 (may alias x_hat_io)
    float* x_hat_io;               // [batch, hidden] FP32 residual destination
    uint32_t hidden;               // typically 3072
    uint32_t rank;                 // up to 256
    uint32_t batch;
};

static constexpr uint32_t kFitq2T5p5CodeId = 5u;
static constexpr uint32_t kFitq2T5p5TileWords = 44u;
static constexpr uint32_t kFitq2T5p5TilesPerSuper = 8u;
static constexpr uint32_t kFitq2T5p5SuperWords =
    kFitq2T5p5TileWords * kFitq2T5p5TilesPerSuper;  // 352 uint32 words
static constexpr uint32_t kMr8TileM = 8u;
static constexpr uint32_t kLoraMaxRank = 256u;

// ---------------------------------------------------------------------------
// Shared scalar helpers (host & device)
// ---------------------------------------------------------------------------

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    uint32_t rounding = 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>((u + rounding) >> 16u);
}

inline int32_t dot4_i8_u32(uint32_t a, uint32_t b) noexcept {
    int32_t a0 = static_cast<int8_t>(a & 0xFFu);
    int32_t a1 = static_cast<int8_t>((a >> 8u) & 0xFFu);
    int32_t a2 = static_cast<int8_t>((a >> 16u) & 0xFFu);
    int32_t a3 = static_cast<int8_t>((a >> 24u) & 0xFFu);
    int32_t b0 = static_cast<int8_t>(b & 0xFFu);
    int32_t b1 = static_cast<int8_t>((b >> 8u) & 0xFFu);
    int32_t b2 = static_cast<int8_t>((b >> 16u) & 0xFFu);
    int32_t b3 = static_cast<int8_t>((b >> 24u) & 0xFFu);
    return a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}

inline int32_t sdot16_u32x4(const uint32_t a[4], const uint32_t b[4]) noexcept {
    return dot4_i8_u32(a[0], b[0]) + dot4_i8_u32(a[1], b[1]) +
           dot4_i8_u32(a[2], b[2]) + dot4_i8_u32(a[3], b[3]);
}

inline uint32_t load_u32_le(const int8_t* ptr) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, ptr, sizeof(uint32_t));
    return v;
}

// Exact FITQ2 T5P5 (code_id = 5) row decoder for one 16x16 tile row r in [0..15].
// Produces 4 uint32 words (16 signed int8 weights).
inline void decode_t5p5_tile_row(const uint32_t* tw, uint32_t r,
                                 uint32_t out_w[4]) noexcept {
    const uint32_t bit0 = (r == 0u) ? 366u : (24u * r - 18u);
    const uint32_t i0 = bit0 >> 5u;
    const uint32_t s0 = bit0 & 31u;
    const uint32_t i1 = (i0 == 11u) ? 0u : (i0 + 1u);
    const uint32_t i2 = (i1 == 11u) ? 0u : (i1 + 1u);
    const uint32_t sh = 32u - s0;
    const uint32_t w0 = tw[i0];
    const uint32_t w1 = tw[i1];
    const uint32_t w2 = tw[i2];
    const uint32_t a = (w0 << s0) | ((s0 == 0u) ? 0u : (w1 >> sh));
    const uint32_t b = (w1 << s0) | ((s0 == 0u) ? 0u : (w2 >> sh));

    const uint32_t xc0 = a >> 8u;
    const uint32_t xc1 = (a >> 2u) & 0x00FFFFFFu;
    const uint32_t xc2 = ((a & 0x000FFFFFu) << 4u) | (b >> 28u);
    const uint32_t xc3 = ((a & 0x00003FFFu) << 10u) | (b >> 22u);

    const uint32_t a0 = xc0 * 0xA4B0A0D3u;
    const uint32_t a1 = xc1 * 0x56A38BFBu;
    const uint32_t a2 = xc2 * 0x67BC822Du;
    const uint32_t a3 = xc3 * 0xED744423u;

    const uint32_t c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu);
    const uint32_t c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu);
    const uint32_t c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu);
    const uint32_t c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu);

    const uint32_t fw0 = tw[12u + (r << 1u) + 0u];
    const uint32_t fw1 = tw[12u + (r << 1u) + 1u];
    const uint32_t f0 = (fw0 & 0x0F0F0F0Fu) << 2u;
    const uint32_t f1 = ((fw0 >> 4u) & 0x0F0F0F0Fu) << 2u;
    const uint32_t f2 = (fw1 & 0x0F0F0F0Fu) << 2u;
    const uint32_t f3 = ((fw1 >> 4u) & 0x0F0F0F0Fu) << 2u;

    out_w[0] = ((c0 + f0) + 0x53535353u) ^ 0x80808080u;
    out_w[1] = ((c1 + f1) + 0x53535353u) ^ 0x80808080u;
    out_w[2] = ((c2 + f2) + 0x53535353u) ^ 0x80808080u;
    out_w[3] = ((c3 + f3) + 0x53535353u) ^ 0x80808080u;
}

// ---------------------------------------------------------------------------
// Host C++20 reference implementations (exact FP32 reduction order)
// ---------------------------------------------------------------------------

// Bit-exact multi-row (M=1..8) INT8 GEMV reference matching 4-way K-superblock
// split reduction order used by GPU kernels.
inline void ref_gemv_i8_mr8(const Dory2GemmI8Mr8Args& args) noexcept {
    const uint32_t n_ksup = args.K_pad >> 7u;
    for (uint32_t m_base = 0u; m_base < args.batch; m_base += kMr8TileM) {
        const uint32_t m_cnt = std::min(kMr8TileM, args.batch - m_base);
        for (uint32_t r = 0u; r < args.rows; ++r) {
            const int8_t* w_row = args.w_i8 + static_cast<size_t>(r) * args.K_pad;
            // 4-way K-split buckets (ks % 4) x 8 sub-lanes (sub = 0..7)
            float acc[kMr8TileM][4][8]{};
            for (uint32_t ks = 0u; ks < n_ksup; ++ks) {
                const uint32_t bucket = ks & 3u;
                const float se = args.s_eff[static_cast<size_t>(r) * n_ksup + ks];
                for (uint32_t sub = 0u; sub < 8u; ++sub) {
                    const uint32_t k_off = (ks << 7u) + (sub << 4u);
                    uint32_t wv[4];
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        wv[q] = load_u32_le(w_row + k_off + q * 4u);
                    }
                    for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
                        const uint32_t m = m_base + mi;
                        const int8_t* x_ptr =
                            args.x_q8 + static_cast<size_t>(m) * args.K_pad + k_off;
                        uint32_t xv[4];
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            xv[q] = load_u32_le(x_ptr + q * 4u);
                        }
                        const float dx =
                            args.x_ds[(static_cast<size_t>(m) * n_ksup + ks) * 2u];
                        acc[mi][bucket][sub] +=
                            static_cast<float>(sdot16_u32x4(wv, xv)) * (dx * se);
                    }
                }
            }
            const float bv = (args.bias != nullptr) ? args.bias[r] : 0.0f;
            for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
                float total = 0.0f;
                for (uint32_t b = 0u; b < 4u; ++b) {
                    float lane_sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; ++s) lane_sum += acc[mi][b][s];
                    total += lane_sum;
                }
                total += bv;
                float& dst =
                    args.y[static_cast<size_t>(m_base + mi) * args.out_stride +
                           args.col_offset + r];
                dst = args.add_mode ? (dst + total) : total;
            }
        }
    }
}

// Bit-exact multi-row (M=1..8) FITQ2 T5P5 GEMV reference matching the 8-way
// K-superblock bucket reduction used by metal/cuda/hip/ze kernels.
inline void ref_gemv_fitq2_t5p5_mr8(const Dory2GemvFitq2T5p5Mr8Args& args) noexcept {
    const uint32_t n_ksup = args.K_pad >> 7u;
    const uint32_t n_row_tiles = (args.rows + 15u) >> 4u;
    for (uint32_t m_base = 0u; m_base < args.batch; m_base += kMr8TileM) {
        const uint32_t m_cnt = std::min(kMr8TileM, args.batch - m_base);
        for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
            const uint32_t r_base = rt << 4u;
            const uint32_t r_cnt = std::min(16u, args.rows - r_base);
            float acc[kMr8TileM][16][8]{};
            for (uint32_t ks = 0u; ks < n_ksup; ++ks) {
                const uint32_t wg_k = ks & 7u;
                const uint32_t* sup_base =
                    args.tiles +
                    (static_cast<size_t>(rt) * n_ksup + ks) * kFitq2T5p5SuperWords;
                for (uint32_t r_loc = 0u; r_loc < r_cnt; ++r_loc) {
                    const uint32_t r = r_base + r_loc;
                    const float se =
                        args.s_eff[static_cast<size_t>(r) * n_ksup + ks];
                    int32_t row_dot[kMr8TileM]{};
                    for (uint32_t ti = 0u; ti < kFitq2T5p5TilesPerSuper; ++ti) {
                        uint32_t wv[4];
                        decode_t5p5_tile_row(sup_base + ti * kFitq2T5p5TileWords,
                                             r_loc, wv);
                        const uint32_t k_off = (ks << 7u) + (ti << 4u);
                        for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
                            const uint32_t m = m_base + mi;
                            const int8_t* x_ptr =
                                args.x_q8 + static_cast<size_t>(m) * args.K_pad +
                                k_off;
                            uint32_t xv[4];
                            for (uint32_t q = 0u; q < 4u; ++q) {
                                xv[q] = load_u32_le(x_ptr + q * 4u);
                            }
                            row_dot[mi] += sdot16_u32x4(wv, xv);
                        }
                    }
                    for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
                        const uint32_t m = m_base + mi;
                        const float dx =
                            args.x_ds[(static_cast<size_t>(m) * n_ksup + ks) * 2u];
                        acc[mi][r_loc][wg_k] +=
                            static_cast<float>(row_dot[mi]) * (dx * se);
                    }
                }
            }
            for (uint32_t r_loc = 0u; r_loc < r_cnt; ++r_loc) {
                const uint32_t r = r_base + r_loc;
                const float bv = (args.bias != nullptr) ? args.bias[r] : 0.0f;
                for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
                    float total = 0.0f;
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        total += acc[mi][r_loc][b];
                    }
                    total += bv;
                    float& dst =
                        args.y[static_cast<size_t>(m_base + mi) * args.out_stride +
                               args.col_offset + r];
                    dst = args.add_mode ? (dst + total) : total;
                }
            }
        }
    }
}

// Single-launch fused conditioned LoRA-256 reference:
//   z[m, r] = adapter_gate[r] * dot(W_down[r, :], x_in[m, :])
//   x_hat_io[m, j] += dot(W_up[j, :], z[m, :])
// Alias-safe when x_in == x_hat_io because z[m_cnt, rank] is computed before
// any x_hat_io[m, j] is updated.
inline void ref_cond_lora256_mr8(const Dory2CondLora256Mr8Args& args) noexcept {
    const uint32_t R = args.rank;
    const uint32_t H = args.hidden;
    for (uint32_t m_base = 0u; m_base < args.batch; m_base += kMr8TileM) {
        const uint32_t m_cnt = std::min(kMr8TileM, args.batch - m_base);
        alignas(32) float z[kMr8TileM][kLoraMaxRank]{};
        for (uint32_t r = 0u; r < R; ++r) {
            const uint16_t* wd_row = args.w_down_bf16 + static_cast<size_t>(r) * H;
            const float g = args.adapter_gate[r];
            float dot_acc[kMr8TileM]{};
            for (uint32_t h = 0u; h < H; ++h) {
                const float w = bf16_to_f32(wd_row[h]);
                for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
                    dot_acc[mi] +=
                        w * args.x_in[static_cast<size_t>(m_base + mi) * H + h];
                }
            }
            for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
                z[mi][r] = dot_acc[mi] * g;
            }
        }
        for (uint32_t j = 0u; j < H; ++j) {
            const uint16_t* wu_row = args.w_up_bf16 + static_cast<size_t>(j) * R;
            float dot_acc[kMr8TileM]{};
            for (uint32_t r = 0u; r < R; ++r) {
                const float w = bf16_to_f32(wu_row[r]);
                for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
                    dot_acc[mi] += w * z[mi][r];
                }
            }
            for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
                args.x_hat_io[static_cast<size_t>(m_base + mi) * H + j] +=
                    dot_acc[mi];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// CUDA (__CUDACC__) & AMD ROCm/HIP/AQL (__HIP_PLATFORM_AMD__) device kernels
// ---------------------------------------------------------------------------
#if defined(__CUDACC__) || defined(__HIP_PLATFORM_AMD__)

__device__ __forceinline__ int dory2_dp4a_i8(uint32_t a, uint32_t b, int c) {
#if defined(__CUDACC__)
    return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
#elif defined(__HIP_PLATFORM_AMD__)
    return __builtin_amdgcn_sdot4(static_cast<int>(a), static_cast<int>(b), c, false);
#else
    return c;
#endif
}

__device__ __forceinline__ void dory2_decode_t5p5_row_dev(
    const uint32_t* __restrict__ tw, uint32_t r, uint32_t out_w[4]) {
    const uint32_t bit0 = (r == 0u) ? 366u : (24u * r - 18u);
    const uint32_t i0 = bit0 >> 5u;
    const uint32_t s0 = bit0 & 31u;
    const uint32_t i1 = (i0 == 11u) ? 0u : (i0 + 1u);
    const uint32_t i2 = (i1 == 11u) ? 0u : (i1 + 1u);
    const uint32_t sh = 32u - s0;
    const uint32_t w0 = tw[i0], w1 = tw[i1], w2 = tw[i2];
    const uint32_t a = (w0 << s0) | ((s0 == 0u) ? 0u : (w1 >> sh));
    const uint32_t b = (w1 << s0) | ((s0 == 0u) ? 0u : (w2 >> sh));
    const uint32_t xc0 = a >> 8u;
    const uint32_t xc1 = (a >> 2u) & 0x00FFFFFFu;
    const uint32_t xc2 = ((a & 0x000FFFFFu) << 4u) | (b >> 28u);
    const uint32_t xc3 = ((a & 0x00003FFFu) << 10u) | (b >> 22u);
    const uint32_t a0 = xc0 * 0xA4B0A0D3u;
    const uint32_t a1 = xc1 * 0x56A38BFBu;
    const uint32_t a2 = xc2 * 0x67BC822Du;
    const uint32_t a3 = xc3 * 0xED744423u;
    const uint32_t c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu);
    const uint32_t c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu);
    const uint32_t c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu);
    const uint32_t c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu);
    const uint32_t fw0 = tw[12u + (r << 1u) + 0u];
    const uint32_t fw1 = tw[12u + (r << 1u) + 1u];
    const uint32_t f0 = (fw0 & 0x0F0F0F0Fu) << 2u;
    const uint32_t f1 = ((fw0 >> 4u) & 0x0F0F0F0Fu) << 2u;
    const uint32_t f2 = (fw1 & 0x0F0F0F0Fu) << 2u;
    const uint32_t f3 = ((fw1 >> 4u) & 0x0F0F0F0Fu) << 2u;
    out_w[0] = ((c0 + f0) + 0x53535353u) ^ 0x80808080u;
    out_w[1] = ((c1 + f1) + 0x53535353u) ^ 0x80808080u;
    out_w[2] = ((c2 + f2) + 0x53535353u) ^ 0x80808080u;
    out_w[3] = ((c3 + f3) + 0x53535353u) ^ 0x80808080u;
}

// Block: 128 threads (4 groups of 32 lanes). 2 output rows per group = 8 rows/block.
// Grid: (ceil(rows / 8), ceil(batch / 8), 1).
extern "C" __global__ void k_dory2_gemv_i8_mr8(Dory2GemmI8Mr8Args args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t sub = lane & 7u;
    const uint32_t ks_start = lane >> 3u;
    const uint32_t r_base = blockIdx.x * 8u + sg * 2u;
    const uint32_t m_base = blockIdx.y * 8u;
    if (m_base >= args.batch || r_base >= args.rows) return;
    const uint32_t m_cnt = min(8u, args.batch - m_base);
    const uint32_t n_ksup = args.K_pad >> 7u;

    __shared__ float s_red[4][2][8][32];

    for (uint32_t rl = 0u; rl < 2u; ++rl) {
        const uint32_t r = r_base + rl;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (r < args.rows) {
            const uint32_t* w_row =
                reinterpret_cast<const uint32_t*>(args.w_i8 + size_t(r) * args.K_pad);
            for (uint32_t ks = ks_start; ks < n_ksup; ks += 4u) {
                const float se = args.s_eff[size_t(r) * n_ksup + ks];
                const uint32_t k_off_u32 = (ks << 5u) + (sub << 2u);
                const uint32_t w0 = w_row[k_off_u32 + 0u];
                const uint32_t w1 = w_row[k_off_u32 + 1u];
                const uint32_t w2 = w_row[k_off_u32 + 2u];
                const uint32_t w3 = w_row[k_off_u32 + 3u];
                #pragma unroll
                for (uint32_t mi = 0u; mi < 8u; ++mi) {
                    const uint32_t m = min(m_base + mi, args.batch - 1u);
                    const uint32_t* x_row = reinterpret_cast<const uint32_t*>(
                        args.x_q8 + size_t(m) * args.K_pad);
                    int d = dory2_dp4a_i8(w0, x_row[k_off_u32 + 0u], 0);
                    d = dory2_dp4a_i8(w1, x_row[k_off_u32 + 1u], d);
                    d = dory2_dp4a_i8(w2, x_row[k_off_u32 + 2u], d);
                    d = dory2_dp4a_i8(w3, x_row[k_off_u32 + 3u], d);
                    const float dx =
                        args.x_ds[(size_t(m) * n_ksup + ks) * 2u];
                    acc[mi] += float(d) * (dx * se);
                }
            }
        }
        #pragma unroll
        for (uint32_t mi = 0u; mi < 8u; ++mi) {
            s_red[sg][rl][mi][lane] = acc[mi];
        }
    }
    __syncthreads();

    if (lane < 2u) {
        const uint32_t rl = lane;
        const uint32_t r = r_base + rl;
        if (r < args.rows) {
            const float bv = (args.bias != nullptr) ? args.bias[r] : 0.f;
            for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
                float total = 0.f;
                #pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    float lane_sum = 0.f;
                    #pragma unroll
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        lane_sum += s_red[sg][rl][mi][b * 8u + s];
                    }
                    total += lane_sum;
                }
                total += bv;
                float* dst = args.y + size_t(m_base + mi) * args.out_stride +
                             args.col_offset + r;
                *dst = args.add_mode ? (*dst + total) : total;
            }
        }
    }
}

// Block: 128 threads. 2 tile-rows = 32 output rows per block, 8 K-splits.
// Grid: (ceil(rows / 32), ceil(batch / 8), 1).
extern "C" __global__ void k_dory2_gemv_fitq2_t5p5_mr8(
    Dory2GemvFitq2T5p5Mr8Args args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wg_k = (tid >> 4u) & 7u;  // 0..7 K-split
    const uint32_t r_loc = tid & 15u;        // 0..15 row within tile
    const uint32_t rt_base = blockIdx.x * 2u;
    const uint32_t m_base = blockIdx.y * 8u;
    if (m_base >= args.batch) return;
    const uint32_t m_cnt = min(8u, args.batch - m_base);
    const uint32_t n_ksup = args.K_pad >> 7u;

    __shared__ uint32_t s_w[2][8][kFitq2T5p5SuperWords];

    float acc[2][8];
    #pragma unroll
    for (uint32_t t = 0u; t < 2u; ++t) {
        #pragma unroll
        for (uint32_t mi = 0u; mi < 8u; ++mi) acc[t][mi] = 0.f;
    }

    for (uint32_t ks_base = 0u; ks_base < n_ksup; ks_base += 8u) {
        const uint32_t ks = ks_base + wg_k;
        for (uint32_t t = 0u; t < 2u; ++t) {
            const uint32_t rt = rt_base + t;
            if ((rt << 4u) < args.rows && ks < n_ksup) {
                const uint32_t* src =
                    args.tiles + (size_t(rt) * n_ksup + ks) * kFitq2T5p5SuperWords;
                for (uint32_t i = r_loc; i < kFitq2T5p5SuperWords; i += 16u) {
                    s_w[t][wg_k][i] = src[i];
                }
            }
        }
        __syncthreads();

        if (ks < n_ksup) {
            for (uint32_t t = 0u; t < 2u; ++t) {
                const uint32_t r = ((rt_base + t) << 4u) + r_loc;
                if (r < args.rows) {
                    const float se = args.s_eff[size_t(r) * n_ksup + ks];
                    int row_dot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (uint32_t ti = 0u; ti < 8u; ++ti) {
                        uint32_t wv[4];
                        dory2_decode_t5p5_row_dev(
                            s_w[t][wg_k] + ti * kFitq2T5p5TileWords, r_loc, wv);
                        const uint32_t k_off_u32 = (ks << 5u) + (ti << 2u);
                        #pragma unroll
                        for (uint32_t mi = 0u; mi < 8u; ++mi) {
                            const uint32_t m = min(m_base + mi, args.batch - 1u);
                            const uint32_t* xr = reinterpret_cast<const uint32_t*>(
                                args.x_q8 + size_t(m) * args.K_pad);
                            int d = dory2_dp4a_i8(wv[0], xr[k_off_u32 + 0u], row_dot[mi]);
                            d = dory2_dp4a_i8(wv[1], xr[k_off_u32 + 1u], d);
                            d = dory2_dp4a_i8(wv[2], xr[k_off_u32 + 2u], d);
                            row_dot[mi] = dory2_dp4a_i8(wv[3], xr[k_off_u32 + 3u], d);
                        }
                    }
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 8u; ++mi) {
                        const uint32_t m = min(m_base + mi, args.batch - 1u);
                        const float dx =
                            args.x_ds[(size_t(m) * n_ksup + ks) * 2u];
                        acc[t][mi] += float(row_dot[mi]) * (dx * se);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Reuse s_w as FP32 reduction buffer (2*8*8*16 = 2048 floats <= 5632 uint32s)
    float* s_red = reinterpret_cast<float*>(&s_w[0][0][0]);
    for (uint32_t t = 0u; t < 2u; ++t) {
        #pragma unroll
        for (uint32_t mi = 0u; mi < 8u; ++mi) {
            s_red[((t * 8u + mi) * 8u + wg_k) * 16u + r_loc] = acc[t][mi];
        }
    }
    __syncthreads();

    if (wg_k < 2u) {
        const uint32_t t = wg_k;
        const uint32_t r = ((rt_base + t) << 4u) + r_loc;
        if (r < args.rows) {
            const float bv = (args.bias != nullptr) ? args.bias[r] : 0.f;
            for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
                float total = 0.f;
                #pragma unroll
                for (uint32_t b = 0u; b < 8u; ++b) {
                    total += s_red[((t * 8u + mi) * 8u + b) * 16u + r_loc];
                }
                total += bv;
                float* dst = args.y + size_t(m_base + mi) * args.out_stride +
                             args.col_offset + r;
                *dst = args.add_mode ? (*dst + total) : total;
            }
        }
    }
}

// Single-launch fused conditioned LoRA-256 kernel.
// Grid: (ceil(batch / 8), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void k_dory2_cond_lora256_mr8(
    Dory2CondLora256Mr8Args args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t m_base = blockIdx.x * 8u;
    if (m_base >= args.batch) return;
    const uint32_t m_cnt = min(8u, args.batch - m_base);
    const uint32_t H = args.hidden;
    const uint32_t R = args.rank;

    __shared__ float s_z[8][kLoraMaxRank];  // 8 KiB

    // Phase 1: z[m, r] = adapter_gate[r] * dot(W_down[r, :], x_in[m, :])
    if (tid < R) {
        const uint16_t* wd_row = args.w_down_bf16 + size_t(tid) * H;
        const float g = args.adapter_gate[tid];
        float dot_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t h = 0u; h < H; ++h) {
            const float w = __uint_as_float(uint32_t(wd_row[h]) << 16u);
            #pragma unroll
            for (uint32_t mi = 0u; mi < 8u; ++mi) {
                const uint32_t m = min(m_base + mi, args.batch - 1u);
                dot_acc[mi] += w * args.x_in[size_t(m) * H + h];
            }
        }
        #pragma unroll
        for (uint32_t mi = 0u; mi < 8u; ++mi) {
            s_z[mi][tid] = dot_acc[mi] * g;
        }
    }
    __syncthreads();

    // Phase 2: x_hat_io[m, j] += dot(W_up[j, :], z[m, :])
    for (uint32_t j = tid; j < H; j += 256u) {
        const uint16_t* wu_row = args.w_up_bf16 + size_t(j) * R;
        float dot_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t r = 0u; r < R; ++r) {
            const float w = __uint_as_float(uint32_t(wu_row[r]) << 16u);
            #pragma unroll
            for (uint32_t mi = 0u; mi < 8u; ++mi) {
                dot_acc[mi] += w * s_z[mi][r];
            }
        }
        for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
            args.x_hat_io[size_t(m_base + mi) * H + j] += dot_acc[mi];
        }
    }
}

#endif  // defined(__CUDACC__) || defined(__HIP_PLATFORM_AMD__)

}  // namespace kps::keel::dory2_mr8
