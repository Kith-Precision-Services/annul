// SPDX-License-Identifier: Apache-2.0
//
// Copyright 2026 KPS Contributors
//
// Standalone Metal 3.0 kernels for Dory 2.0 Pillar 1 Wave-1:
//   1. k_dory2_gemv_i8_mr8         -- M=1..8 register-broadcast INT8 GEMV
//   2. k_dory2_gemv_fitq2_t5p5_mr8 -- M=1..8 register-broadcast FITQ2 T5P5 GEMV
//   3. k_dory2_cond_lora256_mr8    -- Single-launch fused LoRA-256 down + gate + up

#include <metal_stdlib>
using namespace metal;

constant uint DORY2_T5P5_TILE_WORDS = 44u;
constant uint DORY2_T5P5_SUPER_WORDS = 352u;
constant uint DORY2_LORA_MAX_RANK = 256u;

struct Dory2GemmI8Mr8Args {
    device const char* w_i8;
    device const float* s_eff;
    device const char* x_q8;
    device const float2* x_ds;
    device const float* bias;
    device float* y;
    uint rows;
    uint K_pad;
    uint batch;
    uint out_stride;
    uint col_offset;
    uint add_mode;
};

struct Dory2GemvFitq2T5p5Mr8Args {
    device const uint* tiles;
    device const float* s_eff;
    device const char* x_q8;
    device const float2* x_ds;
    device const float* bias;
    device float* y;
    uint rows;
    uint K_pad;
    uint batch;
    uint out_stride;
    uint col_offset;
    uint add_mode;
};

struct Dory2CondLora256Mr8Args {
    device const ushort* w_down_bf16;
    device const ushort* w_up_bf16;
    device const float* adapter_gate;
    device const float* x_in;
    device float* x_hat_io;
    uint hidden;
    uint rank;
    uint batch;
};

inline int dory2_mr8_dot4_i8(uint a, uint b) {
    char4 va = as_type<char4>(a);
    char4 vb = as_type<char4>(b);
    return int(va.x) * int(vb.x) + int(va.y) * int(vb.y) +
           int(va.z) * int(vb.z) + int(va.w) * int(vb.w);
}

inline int dory2_mr8_sdot16(uint4 a, uint4 b) {
    return dory2_mr8_dot4_i8(a.x, b.x) + dory2_mr8_dot4_i8(a.y, b.y) +
           dory2_mr8_dot4_i8(a.z, b.z) + dory2_mr8_dot4_i8(a.w, b.w);
}

inline float dory2_mr8_bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

inline uint4 dory2_mr8_unpack_t5p5_i8(threadgroup const uint* tw, uint r) {
    uint bit0 = (r == 0u) ? 366u : (24u * r - 18u);
    uint i0 = bit0 >> 5u;
    uint s0 = bit0 & 31u;
    uint i1 = (i0 == 11u) ? 0u : (i0 + 1u);
    uint i2 = (i1 == 11u) ? 0u : (i1 + 1u);
    uint sh = 32u - s0;
    uint w0 = tw[i0];
    uint w1 = tw[i1];
    uint w2 = tw[i2];
    uint a = (w0 << s0) | ((s0 == 0u) ? 0u : (w1 >> sh));
    uint b = (w1 << s0) | ((s0 == 0u) ? 0u : (w2 >> sh));

    uint xc0 = a >> 8u;
    uint xc1 = (a >> 2u) & 0x00FFFFFFu;
    uint xc2 = ((a & 0x000FFFFFu) << 4u) | (b >> 28u);
    uint xc3 = ((a & 0x00003FFFu) << 10u) | (b >> 22u);

    uint a0 = xc0 * 0xA4B0A0D3u;
    uint a1 = xc1 * 0x56A38BFBu;
    uint a2 = xc2 * 0x67BC822Du;
    uint a3 = xc3 * 0xED744423u;

    uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu);
    uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu);
    uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu);
    uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu);

    uint fw0 = tw[12u + (r << 1u) + 0u];
    uint fw1 = tw[12u + (r << 1u) + 1u];
    uint f0 = (fw0 & 0x0F0F0F0Fu) << 2u;
    uint f1 = ((fw0 >> 4u) & 0x0F0F0F0Fu) << 2u;
    uint f2 = (fw1 & 0x0F0F0F0Fu) << 2u;
    uint f3 = ((fw1 >> 4u) & 0x0F0F0F0Fu) << 2u;

    return uint4(
        ((c0 + f0) + 0x53535353u) ^ 0x80808080u,
        ((c1 + f1) + 0x53535353u) ^ 0x80808080u,
        ((c2 + f2) + 0x53535353u) ^ 0x80808080u,
        ((c3 + f3) + 0x53535353u) ^ 0x80808080u
    );
}

// ---------------------------------------------------------------------------
// 1. M=1..8 register-broadcast INT8 GEMV
//    Grid: (ceil(rows/8), ceil(batch/8), 1), Threadgroup: (128, 1, 1)
// ---------------------------------------------------------------------------
kernel void k_dory2_gemv_i8_mr8(
    constant Dory2GemmI8Mr8Args& args [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)tid;
    uint m_base = tgid.y * 8u;
    uint r_base = tgid.x * 8u + sg * 2u;
    if (m_base >= args.batch || r_base >= args.rows) return;
    uint m_cnt = min(8u, args.batch - m_base);
    uint n_ksup = args.K_pad >> 7u;
    uint sub = lane & 7u;
    uint ks_start = lane >> 3u;

    threadgroup float s_red[4][2][8][32];

    for (uint rl = 0u; rl < 2u; ++rl) {
        uint r = r_base + rl;
        float acc[8];
        for (uint mi = 0u; mi < 8u; ++mi) acc[mi] = 0.0f;
        if (r < args.rows) {
            device const uint4* w_row =
                (device const uint4*)(args.w_i8 + size_t(r) * args.K_pad);
            for (uint ks = ks_start; ks < n_ksup; ks += 4u) {
                float se = args.s_eff[size_t(r) * n_ksup + ks];
                uint4 wv = w_row[(ks << 3u) + sub];
                for (uint mi = 0u; mi < 8u; ++mi) {
                    uint m = min(m_base + mi, args.batch - 1u);
                    device const uint4* x_row =
                        (device const uint4*)(args.x_q8 + size_t(m) * args.K_pad);
                    uint4 xv = x_row[(ks << 3u) + sub];
                    float dx = args.x_ds[size_t(m) * n_ksup + ks].x;
                    acc[mi] += float(dory2_mr8_sdot16(wv, xv)) * (dx * se);
                }
            }
        }
        for (uint mi = 0u; mi < 8u; ++mi) {
            s_red[sg][rl][mi][lane] = acc[mi];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 2u) {
        uint rl = lane;
        uint r = r_base + rl;
        if (r < args.rows) {
            float bv = (args.bias != nullptr) ? args.bias[r] : 0.0f;
            for (uint mi = 0u; mi < m_cnt; ++mi) {
                float total = 0.0f;
                for (uint b = 0u; b < 4u; ++b) {
                    float lane_sum = 0.0f;
                    for (uint s = 0u; s < 8u; ++s) {
                        lane_sum += s_red[sg][rl][mi][b * 8u + s];
                    }
                    total += lane_sum;
                }
                total += bv;
                device float* dst = args.y + size_t(m_base + mi) * args.out_stride +
                                    args.col_offset + r;
                *dst = args.add_mode ? (*dst + total) : total;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. M=1..8 register-broadcast FITQ2 T5P5 GEMV (1 weight-read pass for M=5)
//    Grid: (ceil(rows/32), ceil(batch/8), 1), Threadgroup: (128, 1, 1)
// ---------------------------------------------------------------------------
kernel void k_dory2_gemv_fitq2_t5p5_mr8(
    constant Dory2GemvFitq2T5p5Mr8Args& args [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint m_base = tgid.y * 8u;
    if (m_base >= args.batch) return;
    uint m_cnt = min(8u, args.batch - m_base);
    uint rt_base = tgid.x * 2u;
    uint wg_k = (tid >> 4u) & 7u;
    uint r_loc = tid & 15u;
    uint n_ksup = args.K_pad >> 7u;

    threadgroup uint s_w[2][8][DORY2_T5P5_SUPER_WORDS];

    float acc[2][8];
    for (uint t = 0u; t < 2u; ++t) {
        for (uint mi = 0u; mi < 8u; ++mi) acc[t][mi] = 0.0f;
    }

    for (uint ks_base = 0u; ks_base < n_ksup; ks_base += 8u) {
        uint ks = ks_base + wg_k;
        for (uint t = 0u; t < 2u; ++t) {
            uint rt = rt_base + t;
            if ((rt << 4u) < args.rows && ks < n_ksup) {
                device const uint* src =
                    args.tiles + (size_t(rt) * n_ksup + ks) * DORY2_T5P5_SUPER_WORDS;
                for (uint i = r_loc; i < DORY2_T5P5_SUPER_WORDS; i += 16u) {
                    s_w[t][wg_k][i] = src[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ks < n_ksup) {
            for (uint t = 0u; t < 2u; ++t) {
                uint r = ((rt_base + t) << 4u) + r_loc;
                if (r < args.rows) {
                    float se = args.s_eff[size_t(r) * n_ksup + ks];
                    int row_dot[8];
                    for (uint mi = 0u; mi < 8u; ++mi) row_dot[mi] = 0;
                    for (uint ti = 0u; ti < 8u; ++ti) {
                        uint4 wv = dory2_mr8_unpack_t5p5_i8(
                            s_w[t][wg_k] + ti * DORY2_T5P5_TILE_WORDS, r_loc);
                        uint k_vec = (ks << 3u) + ti;
                        for (uint mi = 0u; mi < 8u; ++mi) {
                            uint m = min(m_base + mi, args.batch - 1u);
                            device const uint4* x_row =
                                (device const uint4*)(args.x_q8 + size_t(m) * args.K_pad);
                            row_dot[mi] += dory2_mr8_sdot16(wv, x_row[k_vec]);
                        }
                    }
                    for (uint mi = 0u; mi < 8u; ++mi) {
                        uint m = min(m_base + mi, args.batch - 1u);
                        float dx = args.x_ds[size_t(m) * n_ksup + ks].x;
                        acc[t][mi] += float(row_dot[mi]) * (dx * se);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* s_red = (threadgroup float*)(&s_w[0][0][0]);
    for (uint t = 0u; t < 2u; ++t) {
        for (uint mi = 0u; mi < 8u; ++mi) {
            s_red[((t * 8u + mi) * 8u + wg_k) * 16u + r_loc] = acc[t][mi];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (wg_k < 2u) {
        uint t = wg_k;
        uint r = ((rt_base + t) << 4u) + r_loc;
        if (r < args.rows) {
            float bv = (args.bias != nullptr) ? args.bias[r] : 0.0f;
            for (uint mi = 0u; mi < m_cnt; ++mi) {
                float total = 0.0f;
                for (uint b = 0u; b < 8u; ++b) {
                    total += s_red[((t * 8u + mi) * 8u + b) * 16u + r_loc];
                }
                total += bv;
                device float* dst = args.y + size_t(m_base + mi) * args.out_stride +
                                    args.col_offset + r;
                *dst = args.add_mode ? (*dst + total) : total;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Single-launch fused conditioned LoRA-256 kernel
//    Grid: (ceil(batch/8), 1, 1), Threadgroup: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void k_dory2_cond_lora256_mr8(
    constant Dory2CondLora256Mr8Args& args [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint m_base = tgid.x * 8u;
    if (m_base >= args.batch) return;
    uint m_cnt = min(8u, args.batch - m_base);
    uint H = args.hidden;
    uint R = args.rank;

    threadgroup float s_z[8][DORY2_LORA_MAX_RANK];

    if (tid < R) {
        device const ushort* wd_row = args.w_down_bf16 + size_t(tid) * H;
        float g = args.adapter_gate[tid];
        float dot_acc[8];
        for (uint mi = 0u; mi < 8u; ++mi) dot_acc[mi] = 0.0f;
        for (uint h = 0u; h < H; ++h) {
            float w = dory2_mr8_bf16_to_f32(wd_row[h]);
            for (uint mi = 0u; mi < 8u; ++mi) {
                uint m = min(m_base + mi, args.batch - 1u);
                dot_acc[mi] += w * args.x_in[size_t(m) * H + h];
            }
        }
        for (uint mi = 0u; mi < 8u; ++mi) {
            s_z[mi][tid] = dot_acc[mi] * g;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = tid; j < H; j += 256u) {
        device const ushort* wu_row = args.w_up_bf16 + size_t(j) * R;
        float dot_acc[8];
        for (uint mi = 0u; mi < 8u; ++mi) dot_acc[mi] = 0.0f;
        for (uint r = 0u; r < R; ++r) {
            float w = dory2_mr8_bf16_to_f32(wu_row[r]);
            for (uint mi = 0u; mi < 8u; ++mi) {
                dot_acc[mi] += w * s_z[mi][r];
            }
        }
        for (uint mi = 0u; mi < m_cnt; ++mi) {
            args.x_hat_io[size_t(m_base + mi) * H + j] += dot_acc[mi];
        }
    }
}
