// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors

layout(std430, set=0, binding=0) readonly buffer Weights { uint packed[]; };
#if defined(GEMMA4_FITQ2_PREPARED_F16)
layout(std430, set=0, binding=1) readonly buffer Input { float16_t xr[]; };
#else
layout(std430, set=0, binding=1) readonly buffer Input { float x[]; };
#endif
layout(std430, set=0, binding=2) readonly buffer Bias { float bias[]; };
layout(std430, set=0, binding=3) writeonly buffer Output { float y[]; };

layout(push_constant) uniform Push {
    uint rows, cols, batch, out_stride, has_bias;
    uint code, tile_words, scales_word, suh_word, has_suh;
    float centre;
} pc;

const uint syav_k[4] = uint[4](0x229c08b7u, 0x1721c301u, 0x1cbe79b1u, 0xef93fdedu);
const uint split_k[4] = uint[4](0xa4b0a0d3u, 0x56a38bfbu, 0x67bc822du, 0xed744423u);

uint ring_word(uint tile, uint words, uint offset) {
    uint index = offset >> 5u;
    uint bit = offset & 31u;
    uint left = packed[tile + index];
    if (bit == 0u) return left;
    uint right = packed[tile + ((index + 1u) % words)];
    return (left << bit) | (right >> (32u - bit));
}

vec4 unpack_codes(uint bits) {
    return vec4(uvec4(bits, bits >> 8u, bits >> 16u, bits >> 24u) & 255u) - pc.centre;
}

vec4 decode4(uint tile, uint row, uint phase) {
    uint step = row * 4u + phase;
    if (pc.code >= 3u) {
        uint coarse = ring_word(tile, 12u, ((step + 1u) * 6u + 360u) % 384u) >> 8u;
        uint mix = coarse * split_k[phase];
        uint coarse_codes = (mix & 0x0f0f0f0fu) + ((mix >> 4u) & 0x0f0f0f0fu);
        if (pc.code == 4u) return unpack_codes(coarse_codes);
        uint fine = (packed[tile + 12u + row] >> (2u * phase)) & 0x03030303u;
        return unpack_codes(coarse_codes + (fine << 2u));
    }
    uint ks = 8u + 2u * pc.code;
    uint total = ks * 64u;
    uint state = ring_word(tile, pc.tile_words, ((step + 1u) * ks + total - 32u) % total);
    uint mix = state * syav_k[phase];
    return unpack_codes((mix & 0x87878787u) * 0x11u + mix);
}
