// SPDX-License-Identifier: Apache-2.0
//
// Copyright 2026 KPS Contributors
//
// Standalone Intel Xe2 (Level-Zero / OpenCL C2.0) zero-spill simd16 kernels
// for Dory 2.0 Pillar 1 Wave-1:
//   1. k_dory2_gemv_i8_mr8         -- M=1..8 register-broadcast INT8 GEMV
//   2. k_dory2_gemv_fitq2_t5p5_mr8 -- M=1..8 register-broadcast FITQ2 T5P5 GEMV
//   3. k_dory2_cond_lora256_mr8    -- Single-launch fused LoRA-256 down + gate + up

#define DORY2_T5P5_TILE_WORDS 44u
#define DORY2_T5P5_SUPER_WORDS 352u
#define DORY2_LORA_MAX_RANK 256u

inline int dory2_mr8_dot4_i8(uint a, uint b) {
    int a0 = (int)((char)(a & 0xFFu));
    int a1 = (int)((char)((a >> 8u) & 0xFFu));
    int a2 = (int)((char)((a >> 16u) & 0xFFu));
    int a3 = (int)((char)((a >> 24u) & 0xFFu));
    int b0 = (int)((char)(b & 0xFFu));
    int b1 = (int)((char)((b >> 8u) & 0xFFu));
    int b2 = (int)((char)((b >> 16u) & 0xFFu));
    int b3 = (int)((char)((b >> 24u) & 0xFFu));
    return a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}

inline int dory2_mr8_sdot16(uint4 a, uint4 b) {
    return dory2_mr8_dot4_i8(a.x, b.x) + dory2_mr8_dot4_i8(a.y, b.y) +
           dory2_mr8_dot4_i8(a.z, b.z) + dory2_mr8_dot4_i8(a.w, b.w);
}

inline float dory2_mr8_bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16u);
}

inline uint4 dory2_mr8_unpack_t5p5_i8(__local const uint* tw, uint r) {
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

    return (uint4)(
        ((c0 + f0) + 0x53535353u) ^ 0x80808080u,
        ((c1 + f1) + 0x53535353u) ^ 0x80808080u,
        ((c2 + f2) + 0x53535353u) ^ 0x80808080u,
        ((c3 + f3) + 0x53535353u) ^ 0x80808080u
    );
}

// ---------------------------------------------------------------------------
// 1. M=1..8 register-broadcast INT8 GEMV (local size = 128)
// ---------------------------------------------------------------------------
__kernel void k_dory2_gemv_i8_mr8(
    __global const char* w_i8,
    __global const float* s_eff,
    __global const char* x_q8,
    __global const float2* x_ds,
    __global const float* bias,
    __global float* y,
    uint rows,
    uint K_pad,
    uint batch,
    uint out_stride,
    uint col_offset,
    uint add_mode
) {
    uint tid = get_local_id(0);
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint sub = lane & 7u;
    uint ks_start = lane >> 3u;
    uint r_base = get_group_id(0) * 8u + sg * 2u;
    uint m_base = get_group_id(1) * 8u;
    uint m_cnt = (m_base < batch) ? min(8u, batch - m_base) : 0u;
    uint n_ksup = K_pad >> 7u;

    __local float s_red[4][2][8][32];

    for (uint rl = 0u; rl < 2u; ++rl) {
        uint r = r_base + rl;
        float acc[8];
        for (uint mi = 0u; mi < 8u; ++mi) acc[mi] = 0.0f;
        if (m_cnt > 0u && r < rows) {
            __global const uint4* w_row =
                (__global const uint4*)(w_i8 + (ulong)r * (ulong)K_pad);
            for (uint ks = ks_start; ks < n_ksup; ks += 4u) {
                float se = s_eff[(ulong)r * (ulong)n_ksup + ks];
                uint4 wv = w_row[(ks << 3u) + sub];
                for (uint mi = 0u; mi < 8u; ++mi) {
                    uint m = min(m_base + mi, batch - 1u);
                    __global const uint4* x_row =
                        (__global const uint4*)(x_q8 + (ulong)m * (ulong)K_pad);
                    uint4 xv = x_row[(ks << 3u) + sub];
                    float dx = x_ds[(ulong)m * (ulong)n_ksup + ks].x;
                    acc[mi] += (float)dory2_mr8_sdot16(wv, xv) * (dx * se);
                }
            }
        }
        for (uint mi = 0u; mi < 8u; ++mi) {
            s_red[sg][rl][mi][lane] = acc[mi];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (m_cnt > 0u && lane < 2u) {
        uint rl = lane;
        uint r = r_base + rl;
        if (r < rows) {
            float bv = (bias != 0) ? bias[r] : 0.0f;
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
                ulong idx = (ulong)(m_base + mi) * (ulong)out_stride + col_offset + r;
                y[idx] = add_mode ? (y[idx] + total) : total;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. M=1..8 register-broadcast FITQ2 T5P5 GEMV (local size = 128)
// ---------------------------------------------------------------------------
__kernel void k_dory2_gemv_fitq2_t5p5_mr8(
    __global const uint* tiles,
    __global const float* s_eff,
    __global const char* x_q8,
    __global const float2* x_ds,
    __global const float* bias,
    __global float* y,
    uint rows,
    uint K_pad,
    uint batch,
    uint out_stride,
    uint col_offset,
    uint add_mode
) {
    uint tid = get_local_id(0);
    uint wg_k = (tid >> 4u) & 7u;
    uint r_loc = tid & 15u;
    uint rt_base = get_group_id(0) * 2u;
    uint m_base = get_group_id(1) * 8u;
    uint m_cnt = (m_base < batch) ? min(8u, batch - m_base) : 0u;
    uint n_ksup = K_pad >> 7u;

    __local uint s_w[2][8][DORY2_T5P5_SUPER_WORDS];

    float acc[2][8];
    for (uint t = 0u; t < 2u; ++t) {
        for (uint mi = 0u; mi < 8u; ++mi) acc[t][mi] = 0.0f;
    }

    for (uint ks_base = 0u; ks_base < n_ksup; ks_base += 8u) {
        uint ks = ks_base + wg_k;
        for (uint t = 0u; t < 2u; ++t) {
            uint rt = rt_base + t;
            if (m_cnt > 0u && (rt << 4u) < rows && ks < n_ksup) {
                __global const uint* src =
                    tiles + ((ulong)rt * (ulong)n_ksup + ks) * DORY2_T5P5_SUPER_WORDS;
                for (uint i = r_loc; i < DORY2_T5P5_SUPER_WORDS; i += 16u) {
                    s_w[t][wg_k][i] = src[i];
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (m_cnt > 0u && ks < n_ksup) {
            for (uint t = 0u; t < 2u; ++t) {
                uint r = ((rt_base + t) << 4u) + r_loc;
                if (r < rows) {
                    float se = s_eff[(ulong)r * (ulong)n_ksup + ks];
                    int row_dot[8];
                    for (uint mi = 0u; mi < 8u; ++mi) row_dot[mi] = 0;
                    for (uint ti = 0u; ti < 8u; ++ti) {
                        uint4 wv = dory2_mr8_unpack_t5p5_i8(
                            s_w[t][wg_k] + ti * DORY2_T5P5_TILE_WORDS, r_loc);
                        uint k_vec = (ks << 3u) + ti;
                        for (uint mi = 0u; mi < 8u; ++mi) {
                            uint m = min(m_base + mi, batch - 1u);
                            __global const uint4* x_row =
                                (__global const uint4*)(x_q8 + (ulong)m * (ulong)K_pad);
                            row_dot[mi] += dory2_mr8_sdot16(wv, x_row[k_vec]);
                        }
                    }
                    for (uint mi = 0u; mi < 8u; ++mi) {
                        uint m = min(m_base + mi, batch - 1u);
                        float dx = x_ds[(ulong)m * (ulong)n_ksup + ks].x;
                        acc[t][mi] += (float)row_dot[mi] * (dx * se);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    __local float* s_red = (__local float*)(&s_w[0][0][0]);
    for (uint t = 0u; t < 2u; ++t) {
        for (uint mi = 0u; mi < 8u; ++mi) {
            s_red[((t * 8u + mi) * 8u + wg_k) * 16u + r_loc] = acc[t][mi];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (m_cnt > 0u && wg_k < 2u) {
        uint t = wg_k;
        uint r = ((rt_base + t) << 4u) + r_loc;
        if (r < rows) {
            float bv = (bias != 0) ? bias[r] : 0.0f;
            for (uint mi = 0u; mi < m_cnt; ++mi) {
                float total = 0.0f;
                for (uint b = 0u; b < 8u; ++b) {
                    total += s_red[((t * 8u + mi) * 8u + b) * 16u + r_loc];
                }
                total += bv;
                ulong idx = (ulong)(m_base + mi) * (ulong)out_stride + col_offset + r;
                y[idx] = add_mode ? (y[idx] + total) : total;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Single-launch fused conditioned LoRA-256 kernel (local size = 256)
// ---------------------------------------------------------------------------
__kernel void k_dory2_cond_lora256_mr8(
    __global const ushort* w_down_bf16,
    __global const ushort* w_up_bf16,
    __global const float* adapter_gate,
    __global const float* x_in,
    __global float* x_hat_io,
    uint hidden,
    uint rank,
    uint batch
) {
    uint tid = get_local_id(0);
    uint m_base = get_group_id(0) * 8u;
    uint m_cnt = (m_base < batch) ? min(8u, batch - m_base) : 0u;

    __local float s_z[8][DORY2_LORA_MAX_RANK];

    if (m_cnt > 0u && tid < rank) {
        __global const ushort* wd_row = w_down_bf16 + (ulong)tid * (ulong)hidden;
        float g = adapter_gate[tid];
        float dot_acc[8];
        for (uint mi = 0u; mi < 8u; ++mi) dot_acc[mi] = 0.0f;
        for (uint h = 0u; h < hidden; ++h) {
            float w = dory2_mr8_bf16_to_f32(wd_row[h]);
            for (uint mi = 0u; mi < 8u; ++mi) {
                uint m = min(m_base + mi, batch - 1u);
                dot_acc[mi] += w * x_in[(ulong)m * (ulong)hidden + h];
            }
        }
        for (uint mi = 0u; mi < 8u; ++mi) {
            s_z[mi][tid] = dot_acc[mi] * g;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (m_cnt > 0u) {
        for (uint j = tid; j < hidden; j += 256u) {
            __global const ushort* wu_row = w_up_bf16 + (ulong)j * (ulong)rank;
            float dot_acc[8];
            for (uint mi = 0u; mi < 8u; ++mi) dot_acc[mi] = 0.0f;
            for (uint r = 0u; r < rank; ++r) {
                float w = dory2_mr8_bf16_to_f32(wu_row[r]);
                for (uint mi = 0u; mi < 8u; ++mi) {
                    dot_acc[mi] += w * s_z[mi][r];
                }
            }
            for (uint mi = 0u; mi < m_cnt; ++mi) {
                x_hat_io[(ulong)(m_base + mi) * (ulong)hidden + j] += dot_acc[mi];
            }
        }
    }
}
