// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Attention of a packed pass in 16x16 tiles, in three steps over one stretch of queries:
//   gemma4_attn_score.comp    scores[group][kv tile] = queries * keys^T
//   gemma4_attn_softmax.comp  scores -> weights, over each query's own span, exactly
//   gemma4_attn_apply.comp    out = weights * values
// A group is 16 query vectors: every head of 16 / heads neighbouring words. It has its own first kv
// tile, so a group touches only the tiles that its words may read, however many prompts share the
// pass. Keys and values are FP16 tiles of 16 words by 16 dimensions; one kv head serves all queries.

layout(push_constant) uniform Push {
    uint heads;      // query heads, a divisor of 16
    uint head_dim;   // a multiple of 16
    uint words;      // queries in this stretch
    uint kv_words;   // words in the kv plane
    uint width;      // kv tiles that each group has room for in scores and weights
    float scale;
} pc;

layout(std430, set = 0, binding = 0) readonly buffer SpanBuf {
    uvec2 kv_span[];  // per word: first kv position it may read, and one past the last
};

// First kv tile of the group and one past its last.
uvec2 group_tiles(uint group) {
    uint per = 16u / pc.heads;
    uint first = 0xffffffffu;
    uint end = 0u;
    for (uint i = group * per; i < min((group + 1u) * per, pc.words); ++i) {
        first = min(first, kv_span[i].x);
        end = max(end, min(kv_span[i].y, pc.kv_words));
    }
    if (first >= end) return uvec2(0u);
    return uvec2(first >> 4u, (end + 15u) >> 4u);
}
