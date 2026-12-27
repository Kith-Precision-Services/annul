// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Vulkan compute shader: Dual-head-dim (256 sliding / 512 full)
// MQA/GQA attention over FP16 KV cache with causal & sliding-window masking.
// Processes up to 4 Q-heads sharing the same KV head per workgroup and unrolls
// 2 KV tokens per barrier to cut KV bandwidth by 4x and barriers by 8x.
//
// Shared by gemma4_attn.comp (one sequence) and gemma4_attn_rows.comp (a packed pass).
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(std430, set = 0, binding = 0) readonly buffer QBuf {
    float q_data[];
};

layout(std430, set = 0, binding = 1) readonly buffer KBuf {
    uint k_fp16[]; // packed fp16 pairs
};

layout(std430, set = 0, binding = 2) readonly buffer VBuf {
    uint v_fp16[]; // packed fp16 pairs
};

layout(std430, set = 0, binding = 3) writeonly buffer OutBuf {
    float out_data[];
};

#if defined(GEMMA4_ATTN_ROWS)
layout(std430, set = 0, binding = 4) readonly buffer SpanBuf {
    uvec2 kv_span[];
};
#endif

layout(push_constant) uniform Push {
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;      // 256 or 512
    uint kv_len;        // total valid tokens in KV buffer (or ring len)
    uint q_pos;         // absolute query position (single-token decode or offset)
    uint sliding_win;   // 0 = full causal, >0 = sliding window (e.g. 512)
    uint ring_cap;      // 0 = linear, >0 = ring buffer modulo capacity
    float scale;        // Gemma-4 attention_scale = 1.0
} pc;

shared float s_dot[2][16][8];

void main() {
    uint q_row = gl_WorkGroupID.y;
    uint tile = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationID.x;

    uint heads_per_kv = pc.n_q_heads / pc.n_kv_heads;
    uint tiles_per_kv = (heads_per_kv + 3u) >> 2u;
    uint kv_head = tile / tiles_per_kv;
    if (kv_head >= pc.n_kv_heads) return;

    uint h_off = (tile % tiles_per_kv) * 4u;
    uint h0 = kv_head * heads_per_kv + h_off;
    uint n_h = min(4u, heads_per_kv - h_off);

    uint abs_q_pos = pc.q_pos + q_row;
    uint half_hd = pc.head_dim >> 1u;
    bool hd512 = (pc.head_dim == 512u);
    uint d0 = tid << 1u;
    uint d2 = (tid + 128u) << 1u;

    float q0[4], q1[4], q2[4], q3[4];
    float o0[4], o1[4], o2[4], o3[4];
    float m_run[4], l_run[4];

    for (uint j = 0u; j < 4u; ++j) {
        if (j < n_h) {
            uint qb = (q_row * pc.n_q_heads + (h0 + j)) * pc.head_dim;
            q0[j] = q_data[qb + d0];
            q1[j] = q_data[qb + d0 + 1u];
            if (hd512) {
                q2[j] = q_data[qb + d2];
                q3[j] = q_data[qb + d2 + 1u];
            } else {
                q2[j] = 0.0;
                q3[j] = 0.0;
            }
        } else {
            q0[j] = 0.0; q1[j] = 0.0; q2[j] = 0.0; q3[j] = 0.0;
        }
        o0[j] = 0.0; o1[j] = 0.0; o2[j] = 0.0; o3[j] = 0.0;
        m_run[j] = -1.0e30;
        l_run[j] = 0.0;
    }

#if defined(GEMMA4_ATTN_ROWS)
    // A packed pass: each query names the first and the last+1 KV position it may read.
    uint k_start = kv_span[q_row].x;
    uint k_end = min(kv_span[q_row].y, pc.kv_len);
#else
    uint k_start = 0u;
    uint k_end = min(pc.kv_len, abs_q_pos + 1u);
    if (pc.sliding_win == 0xFFFFFFFFu) {
        k_start = 0u;
        k_end = pc.kv_len;
    } else if (pc.sliding_win > 0u && abs_q_pos + 1u > pc.sliding_win) {
        k_start = abs_q_pos + 1u - pc.sliding_win;
    }
#endif

    uint sg_id = gl_SubgroupID;
    uint sg_lane = gl_SubgroupInvocationID;
    uint n_sg = gl_NumSubgroups;
    uint buf_idx = 0u;

    uint t = k_start;
    for (; t + 1u < k_end; t += 2u) {
        uint pt0 = (pc.ring_cap > 0u) ? (t % pc.ring_cap) : t;
        uint pt1 = (pc.ring_cap > 0u) ? ((t + 1u) % pc.ring_cap) : (t + 1u);
        uint kb0 = (pt0 * pc.n_kv_heads + kv_head) * half_hd;
        uint kb1 = (pt1 * pc.n_kv_heads + kv_head) * half_hd;

        vec2 ka01 = unpackHalf2x16(k_fp16[kb0 + tid]);
        vec2 kb01 = unpackHalf2x16(k_fp16[kb1 + tid]);
        vec2 ka23 = vec2(0.0);
        vec2 kb23 = vec2(0.0);
        if (hd512) {
            ka23 = unpackHalf2x16(k_fp16[kb0 + tid + 128u]);
            kb23 = unpackHalf2x16(k_fp16[kb1 + tid + 128u]);
        }

        for (uint j = 0u; j < 4u; ++j) {
            float pa = q0[j] * ka01.x + q1[j] * ka01.y;
            float pb = q0[j] * kb01.x + q1[j] * kb01.y;
            if (hd512) {
                pa += q2[j] * ka23.x + q3[j] * ka23.y;
                pb += q2[j] * kb23.x + q3[j] * kb23.y;
            }
            float sa = subgroupAdd(pa);
            float sb = subgroupAdd(pb);
            if (sg_lane == 0u) {
                s_dot[buf_idx][sg_id][j] = sa;
                s_dot[buf_idx][sg_id][j + 4u] = sb;
            }
        }
        barrier();

        vec2 va01 = unpackHalf2x16(v_fp16[kb0 + tid]);
        vec2 vb01 = unpackHalf2x16(v_fp16[kb1 + tid]);
        vec2 va23 = vec2(0.0);
        vec2 vb23 = vec2(0.0);
        if (hd512) {
            va23 = unpackHalf2x16(v_fp16[kb0 + tid + 128u]);
            vb23 = unpackHalf2x16(v_fp16[kb1 + tid + 128u]);
        }

        for (uint j = 0u; j < 4u; ++j) {
            float da = 0.0;
            float db = 0.0;
            for (uint s = 0u; s < n_sg; ++s) {
                da += s_dot[buf_idx][s][j];
                db += s_dot[buf_idx][s][j + 4u];
            }
            float sc_a = da * pc.scale;
            float sc_b = db * pc.scale;
            float m_new = max(m_run[j], max(sc_a, sc_b));
            float alpha = (l_run[j] > 0.0) ? exp(m_run[j] - m_new) : 0.0;
            float wa = exp(sc_a - m_new);
            float wb = exp(sc_b - m_new);
            l_run[j] = l_run[j] * alpha + wa + wb;
            m_run[j] = m_new;
            o0[j] = o0[j] * alpha + wa * va01.x + wb * vb01.x;
            o1[j] = o1[j] * alpha + wa * va01.y + wb * vb01.y;
            if (hd512) {
                o2[j] = o2[j] * alpha + wa * va23.x + wb * vb23.x;
                o3[j] = o3[j] * alpha + wa * va23.y + wb * vb23.y;
            }
        }
        buf_idx ^= 1u;
    }

    if (t < k_end) {
        uint pt0 = (pc.ring_cap > 0u) ? (t % pc.ring_cap) : t;
        uint kb0 = (pt0 * pc.n_kv_heads + kv_head) * half_hd;
        vec2 ka01 = unpackHalf2x16(k_fp16[kb0 + tid]);
        vec2 ka23 = vec2(0.0);
        if (hd512) ka23 = unpackHalf2x16(k_fp16[kb0 + tid + 128u]);

        for (uint j = 0u; j < 4u; ++j) {
            float pa = q0[j] * ka01.x + q1[j] * ka01.y;
            if (hd512) pa += q2[j] * ka23.x + q3[j] * ka23.y;
            float sa = subgroupAdd(pa);
            if (sg_lane == 0u) s_dot[buf_idx][sg_id][j] = sa;
        }
        barrier();

        vec2 va01 = unpackHalf2x16(v_fp16[kb0 + tid]);
        vec2 va23 = vec2(0.0);
        if (hd512) va23 = unpackHalf2x16(v_fp16[kb0 + tid + 128u]);

        for (uint j = 0u; j < 4u; ++j) {
            float da = 0.0;
            for (uint s = 0u; s < n_sg; ++s) da += s_dot[buf_idx][s][j];
            float sc_a = da * pc.scale;
            float m_new = max(m_run[j], sc_a);
            float alpha = (l_run[j] > 0.0) ? exp(m_run[j] - m_new) : 0.0;
            float wa = exp(sc_a - m_new);
            l_run[j] = l_run[j] * alpha + wa;
            m_run[j] = m_new;
            o0[j] = o0[j] * alpha + wa * va01.x;
            o1[j] = o1[j] * alpha + wa * va01.y;
            if (hd512) {
                o2[j] = o2[j] * alpha + wa * va23.x;
                o3[j] = o3[j] * alpha + wa * va23.y;
            }
        }
    }

    for (uint j = 0u; j < n_h; ++j) {
        uint ob = (q_row * pc.n_q_heads + (h0 + j)) * pc.head_dim;
        float inv_l = (l_run[j] > 0.0) ? (1.0 / l_run[j]) : 0.0;
        out_data[ob + d0] = o0[j] * inv_l;
        out_data[ob + d0 + 1u] = o1[j] * inv_l;
        if (hd512) {
            out_data[ob + d2] = o2[j] * inv_l;
            out_data[ob + d2 + 1u] = o3[j] * inv_l;
        }
    }
}
