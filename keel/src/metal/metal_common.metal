// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apple Silicon Metal 3.1 Common ABI, Tables, & Helpers.
//
// Automatically prepended by MetalModule to every keel/src/metal/*.metal module.
// Contains ZERO kernel entry points; provides shared C++<->MSL ABI structs,
// exact IEEE-754 F16/BF16 converters, SiTU activation, E8 IQ2_XXS lattice grid,
// OCP MXFP4 table, and 32-lane simdgroup FWHT-TurboQuant helpers.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// ---------------------------------------------------------------------------
// 1. Format & Geometry Constants (matching vellum_hip_backend.hpp / e8_lattice_quant.hpp)
// ---------------------------------------------------------------------------

constant uint kMetalFmtF32     = 0u;
constant uint kMetalFmtF16     = 1u;
constant uint kMetalFmtQ8_0    = 8u;
constant uint kMetalFmtIq2Xxs  = 16u;
constant uint kMetalFmtIq3S    = 21u;
constant uint kMetalFmtIq2S    = 22u;
constant uint kMetalFmtBf16    = 30u;
constant uint kMetalFmtMxfp4   = 39u;

constant ulong kMetalQ8_0BlockBytes            = 34ul;
constant ulong kMetalMxfp4BlockBytes           = 17ul;
constant ulong kMetalIq2XxsBlockBytes          = 66ul;
constant ulong kMetalIq2SBlockBytes            = 82ul;
constant ulong kMetalIq3SBlockBytes            = 110ul;
constant ulong kMetalIq2XxsW13SoaSubBytesPerBlk = 128ul;
constant ulong kMetalIq2SW2SoaBlk80Bytes       = 80ul;
constant ulong kMetalIq2SW2SoaGrp320Bytes      = 320ul;

constant float kMetalDefaultSituBeta       = 4.0f;
constant float kMetalDefaultSituLinearBeta = 25.0f;
constant float kMetalShortConvInvSqrt5     = 0.4472135955f;
constant float kMetalShortConvInvSqrt9     = 0.3333333333f;

constant ulong kMetalSconvTraceSlots       = 17ul;  // kVellumMaxDecodeRowsPerOwner (16) + 1
constant int   kMetalMaxSoloSpecBlock      = 16;
constant int   kMetalMaxSoloSpecCarryK     = 8;
constant int   kMetalMaxSoloSpecTopK       = 20;

// ---------------------------------------------------------------------------
// 2. Shared C++ <-> MSL ABI Structs (Natural arm64 / Metal 3.1 Alignment)
// ---------------------------------------------------------------------------

// Matches C++ FusedQ8Slabs6 (sizeof=152, alignof=8).
struct MetalFusedQ8Slabs6 {
  device const uchar* w[6];
  device float*       y[6];
  int                 n[6];
  int                 off[7];
};

// Matches C++ FusedGemvSlabs6 (sizeof=152, alignof=8).
struct MetalFusedBf16Slabs6 {
  device const ushort* w[6];
  device float*        y[6];
  int                  n[6];
  int                  off[7];
};

// Matches C++ hip_gemm_moe::ExpertTileTicket (sizeof=12, alignof=4).
struct MetalExpertTileTicket {
  int expert_id;
  int bucket_start;
  int count;
};

// Matches C++ hip_ops::ShortConvSpanDesc (sizeof=12, alignof=4).
struct MetalShortConvSpanDesc {
  int slot;
  int row_offset;
  int n_rows;
};

// Matches C++ hip_ops::QrkvRowMeta (sizeof=8, alignof=4).
struct MetalQrkvRowMeta {
  int slot;
  int pos;
};

// Matches C++ hip_attn::SoloSpecAttnRowDesc (sizeof=28, alignof=4).
struct MetalSoloSpecAttnRowDesc {
  int  slot;
  int  logical_pos;
  int  block_base_pos;
  int  block_len;
  int  row_block_base;
  uint ancestry_mask;
  uint flags;
};

// Matches C++ engine_hip_kernels::EnginePtrs16 (sizeof=128, alignof=8).
struct MetalEnginePtrs16 {
  device const float* p[16];
};

struct MetalEnginePtrs16U16 {
  device const ushort* p[16];
};

// Matches C++ engine_hip_kernels::MsgGateDownSlabs (sizeof=120, alignof=8).
struct MetalMsgGateDownSlabs {
  device const float*  h_cur[3];
  device const float*  h_msg[3];
  device const ushort* w_down[3];
  device float*        inv_in[3];
  device float*        z_out[3];
};

// Matches C++ engine_hip_kernels::MsgGateApplySlabs (sizeof=144, alignof=8).
struct MetalMsgGateApplySlabs {
  device const float*  h_cur[3];
  device const float*  h_msg[3];
  device const float*  z_in[3];
  device const ushort* w_forget[3];
  device const ushort* w_gain[3];
  device float*        out[3];
};

// Matches C++ engine_hip_kernels::RmsNormSlabs (sizeof=96, alignof=8).
struct MetalRmsNormSlabs {
  device const float* in[3];
  device const float* weight[3];
  device float*       out[3];
  device ushort*      out_bf16[3];
};

// Matches C++ engine_hip_kernels::RmsNormBf16Slabs (sizeof=96, alignof=8).
struct MetalRmsNormBf16Slabs {
  device const ushort* in_bf16[3];
  device const float*  weight[3];
  device ushort*       out_bf16[3];
  device float*        out_f32[3];
};

// ---------------------------------------------------------------------------
// 3. Exact IEEE-754 BF16 / F16 Conversions & SiTU Activation
// ---------------------------------------------------------------------------

inline float bf16_to_f32(ushort h) {
  return as_type<float>(uint(h) << 16u);
}

// Exact round-to-nearest-even F32 -> BF16 matching vellum_hip_ops.hpp.
inline ushort f32_to_bf16(float f) {
  const uint bits = as_type<uint>(f);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return ushort((bits >> 16u) | 0x0040u);
  }
  const uint round_bias = 0x7fffu + ((bits >> 16u) & 1u);
  return ushort((bits + round_bias) >> 16u);
}

inline uint pack_bf16_pair(float a, float b) {
  return uint(f32_to_bf16(a)) | (uint(f32_to_bf16(b)) << 16u);
}

inline float f16_to_f32(ushort h) {
  return float(as_type<half>(h));
}

inline ushort f32_to_f16(float f) {
  return as_type<ushort>(half(f));
}

// Exact Inkling-2 SiTU activation matching vellum_hip_gemm_moe.hpp:
//   SiTU(g, u; beta, linear_beta) = (beta * tanh(g / beta) * sigmoid(g))
//                                 * (linear_beta * tanh(u / linear_beta))
inline float situ_f32(float g, float u, float beta, float linear_beta) {
  const float sig = 1.0f / (1.0f + exp(-g));
  const float g_act = (beta > 0.0f) ? (beta * tanh(g / beta) * sig) : (g * sig);
  const float u_act = (linear_beta > 0.0f) ? (linear_beta * tanh(u / linear_beta)) : u;
  return g_act * u_act;
}

inline float metal_fast_tanh(float x) {
  const float ax = fabs(x);
  if (ax >= 9.0f) return copysign(1.0f, x);
  const float e = exp2(-2.8853900817779268147f * ax);
  return copysign((1.0f - e) / (1.0f + e), x);
}

inline float metal_mxfp4_e8m0_half_scale(uchar e) {
  const uint bits = (e < 2u) ? (0x00200000u << uint(e)) : (uint(e - 1u) << 23u);
  return as_type<float>(bits);
}

constant int kMetalMxfp4E2M1Doubled[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

// ---------------------------------------------------------------------------
// 4. Simdgroup & Threadgroup Reduction Helpers (32-lane Apple Silicon SIMD)
// ---------------------------------------------------------------------------

inline float metal_simd_sum(float v) {
  return simd_sum(v);
}

inline float metal_simd_max(float v) {
  return simd_max(v);
}

inline float metal_tg_sum256(float v, threadgroup float* smem8, uint lane, uint sg) {
  v = simd_sum(v);
  if (lane == 0u) smem8[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = (lane < 8u) ? smem8[lane] : 0.0f;
  tot = simd_sum(tot);
  return tot;
}

// ---------------------------------------------------------------------------
// 5. E8 IQ2_XXS 256-Entry Codebook & Even-Parity Sign Decoder
// ---------------------------------------------------------------------------

constant ulong kDevIq2XxsGrid[256] = {
    0x0808080808080808ul, 0x080808080808082bul, 0x0808080808081919ul, 0x0808080808082b08ul,
    0x0808080808082b2bul, 0x0808080808190819ul, 0x0808080808191908ul, 0x08080808082b0808ul,
    0x08080808082b082bul, 0x08080808082b2b08ul, 0x08080808082b2b2bul, 0x0808080819080819ul,
    0x0808080819081908ul, 0x0808080819190808ul, 0x0808080819192b08ul, 0x08080808192b0819ul,
    0x08080808192b1908ul, 0x080808082b080808ul, 0x080808082b08082bul, 0x080808082b082b2bul,
    0x080808082b2b082bul, 0x0808081908080819ul, 0x0808081908081908ul, 0x0808081908190808ul,
    0x0808081908191919ul, 0x0808081919080808ul, 0x080808192b081908ul, 0x080808192b192b08ul,
    0x0808082b08080808ul, 0x0808082b0808082bul, 0x0808082b082b082bul, 0x0808082b2b08082bul,
    0x0808190808080819ul, 0x0808190808081908ul, 0x0808190808190808ul, 0x08081908082b0819ul,
    0x08081908082b1908ul, 0x0808190819080808ul, 0x080819081908082bul, 0x0808190819082b08ul,
    0x08081908192b0808ul, 0x080819082b080819ul, 0x080819082b081908ul, 0x080819082b190808ul,
    0x080819082b2b1908ul, 0x0808191908080808ul, 0x080819190808082bul, 0x0808191908082b08ul,
    0x08081919082b0808ul, 0x080819191908192bul, 0x08081919192b2b19ul, 0x080819192b080808ul,
    0x080819192b190819ul, 0x0808192b08082b19ul, 0x0808192b08190808ul, 0x0808192b19080808ul,
    0x0808192b2b081908ul, 0x0808192b2b2b1908ul, 0x08082b0808080808ul, 0x08082b0808081919ul,
    0x08082b0808082b08ul, 0x08082b0808191908ul, 0x08082b08082b2b08ul, 0x08082b0819080819ul,
    0x08082b0819081908ul, 0x08082b0819190808ul, 0x08082b081919082bul, 0x08082b082b082b08ul,
    0x08082b1908081908ul, 0x08082b1919080808ul, 0x08082b2b0808082bul, 0x08082b2b08191908ul,
    0x0819080808080819ul, 0x0819080808081908ul, 0x0819080808190808ul, 0x08190808082b0819ul,
    0x0819080819080808ul, 0x08190808192b0808ul, 0x081908082b081908ul, 0x081908082b190808ul,
    0x081908082b191919ul, 0x0819081908080808ul, 0x0819081908082b08ul, 0x08190819082b0808ul,
    0x0819081919190808ul, 0x0819081919192b2bul, 0x081908192b080808ul, 0x0819082b082b1908ul,
    0x0819082b19081919ul, 0x0819190808080808ul, 0x0819190808082b08ul, 0x08191908082b0808ul,
    0x08191908082b1919ul, 0x0819190819082b19ul, 0x081919082b080808ul, 0x0819191908192b08ul,
    0x08191919192b082bul, 0x0819192b08080808ul, 0x0819192b0819192bul, 0x08192b0808080819ul,
    0x08192b0808081908ul, 0x08192b0808190808ul, 0x08192b0819080808ul, 0x08192b082b080819ul,
    0x08192b1908080808ul, 0x08192b1908081919ul, 0x08192b192b2b0808ul, 0x08192b2b19190819ul,
    0x082b080808080808ul, 0x082b08080808082bul, 0x082b080808082b2bul, 0x082b080819081908ul,
    0x082b0808192b0819ul, 0x082b08082b080808ul, 0x082b08082b08082bul, 0x082b0819082b2b19ul,
    0x082b081919082b08ul, 0x082b082b08080808ul, 0x082b082b0808082bul, 0x082b190808080819ul,
    0x082b190808081908ul, 0x082b190808190808ul, 0x082b190819080808ul, 0x082b19081919192bul,
    0x082b191908080808ul, 0x082b191919080819ul, 0x082b1919192b1908ul, 0x082b192b2b190808ul,
    0x082b2b0808082b08ul, 0x082b2b08082b0808ul, 0x082b2b082b191908ul, 0x082b2b2b19081908ul,
    0x1908080808080819ul, 0x1908080808081908ul, 0x1908080808190808ul, 0x1908080808192b08ul,
    0x19080808082b0819ul, 0x19080808082b1908ul, 0x1908080819080808ul, 0x1908080819082b08ul,
    0x190808081919192bul, 0x19080808192b0808ul, 0x190808082b080819ul, 0x190808082b081908ul,
    0x190808082b190808ul, 0x1908081908080808ul, 0x19080819082b0808ul, 0x19080819192b0819ul,
    0x190808192b080808ul, 0x190808192b081919ul, 0x1908082b08080819ul, 0x1908082b08190808ul,
    0x1908082b19082b08ul, 0x1908082b1919192bul, 0x1908082b192b2b08ul, 0x1908190808080808ul,
    0x1908190808082b08ul, 0x19081908082b0808ul, 0x190819082b080808ul, 0x190819082b192b19ul,
    0x190819190819082bul, 0x19081919082b1908ul, 0x1908192b08080808ul, 0x19082b0808080819ul,
    0x19082b0808081908ul, 0x19082b0808190808ul, 0x19082b0819080808ul, 0x19082b0819081919ul,
    0x19082b1908080808ul, 0x19082b1919192b08ul, 0x19082b19192b0819ul, 0x19082b192b08082bul,
    0x19082b2b19081919ul, 0x19082b2b2b190808ul, 0x1919080808080808ul, 0x1919080808082b08ul,
    0x1919080808190819ul, 0x1919080808192b19ul, 0x19190808082b0808ul, 0x191908082b080808ul,
    0x191908082b082b08ul, 0x1919081908081908ul, 0x191908191908082bul, 0x191908192b2b1908ul,
    0x1919082b2b190819ul, 0x191919082b190808ul, 0x191919082b19082bul, 0x1919191908082b2bul,
    0x1919192b08080819ul, 0x1919192b19191908ul, 0x19192b0808080808ul, 0x19192b0808190819ul,
    0x19192b0808192b19ul, 0x19192b08192b1908ul, 0x19192b1919080808ul, 0x19192b2b08082b08ul,
    0x192b080808081908ul, 0x192b080808190808ul, 0x192b080819080808ul, 0x192b0808192b2b08ul,
    0x192b081908080808ul, 0x192b081919191919ul, 0x192b082b08192b08ul, 0x192b082b192b0808ul,
    0x192b190808080808ul, 0x192b190808081919ul, 0x192b191908190808ul, 0x192b19190819082bul,
    0x192b19192b081908ul, 0x192b2b081908082bul, 0x2b08080808080808ul, 0x2b0808080808082bul,
    0x2b08080808082b2bul, 0x2b08080819080819ul, 0x2b0808082b08082bul, 0x2b08081908081908ul,
    0x2b08081908192b08ul, 0x2b08081919080808ul, 0x2b08082b08190819ul, 0x2b08190808080819ul,
    0x2b08190808081908ul, 0x2b08190808190808ul, 0x2b08190808191919ul, 0x2b08190819080808ul,
    0x2b081908192b0808ul, 0x2b08191908080808ul, 0x2b0819191908192bul, 0x2b0819192b191908ul,
    0x2b08192b08082b19ul, 0x2b08192b19080808ul, 0x2b08192b192b0808ul, 0x2b082b080808082bul,
    0x2b082b1908081908ul, 0x2b082b2b08190819ul, 0x2b19080808081908ul, 0x2b19080808190808ul,
    0x2b190808082b1908ul, 0x2b19080819080808ul, 0x2b1908082b2b0819ul, 0x2b1908190819192bul,
    0x2b1908192b080808ul, 0x2b19082b19081919ul, 0x2b19190808080808ul, 0x2b191908082b082bul,
    0x2b19190819081908ul, 0x2b19191919190819ul, 0x2b192b082b080819ul, 0x2b192b19082b0808ul,
    0x2b2b08080808082bul, 0x2b2b080819190808ul, 0x2b2b08082b081919ul, 0x2b2b081908082b19ul,
    0x2b2b082b08080808ul, 0x2b2b190808192b08ul, 0x2b2b2b0819190808ul, 0x2b2b2b1908081908ul,
};

inline uint dev_iq2xs_sign8(uint idx7) {
  const uint b = idx7 & 0x7fu;
  return b | ((popcount(b) & 1u) << 7u);
}

// ---------------------------------------------------------------------------
// 6. FWHT-TurboQuant 128-Dim & 64-Dim Orthogonal Transform + Lloyd-Max TQ4
//    (Bit-exact with keel/include/kps/keel/turboquant_kv.hpp)
// ---------------------------------------------------------------------------

constant uint  kTqFwhtSignMask0 = 0x9e3779b9u;
constant uint  kTqFwhtSignMask1 = 0x7f4a7c15u;
constant uint  kTqFwhtSignMask2 = 0xf39cc060u;
constant uint  kTqFwhtSignMask3 = 0x4b9ace1du;
constant uint  kTqFwhtSb1Salt   = 0x5bd1e995u;
constant float kTqInvSqrt128    = 0.08838834764831844f;
constant float kTqInvSqrt64     = 0.125f;

constant float kTq4Centroids[16] = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f,
};

constant float kTq4Thresholds[15] = {
    -2.4008034f, -1.8435318f, -1.4371388f, -1.0992858f,
    -0.7995498f, -0.5224037f, -0.2582216f,  0.0000000f,
     0.2582216f,  0.5224037f,  0.7995498f,  1.0992858f,
     1.4371388f,  1.8435318f,  2.4008034f,
};

inline uint tq_splitmix32(uint x) {
  x += 0x9e3779b9u;
  x = (x ^ (x >> 16u)) * 0x85ebca6bu;
  x = (x ^ (x >> 13u)) * 0xc2b2ae35u;
  return x ^ (x >> 16u);
}

inline uint tq_fwht_kv_salt(int layer_idx, int kv_head) {
  return (layer_idx < 0) ? 0u : tq_splitmix32(uint(layer_idx) * 131u + uint(kv_head));
}

inline float tq_fwht_sign(int d, uint salt = 0u) {
  const uint word = ((d < 32) ? kTqFwhtSignMask0
                   : (d < 64) ? kTqFwhtSignMask1
                   : (d < 96) ? kTqFwhtSignMask2
                              : kTqFwhtSignMask3) ^ salt;
  return ((word >> uint(d & 31)) & 1u) ? 1.0f : -1.0f;
}

inline half4 tq_tq8_unpack_h4(uint pk4, half sc) {
  return half4(half(float(as_type<char>(uchar(pk4 & 0xffu))) * float(sc)),
               half(float(as_type<char>(uchar((pk4 >> 8u) & 0xffu))) * float(sc)),
               half(float(as_type<char>(uchar((pk4 >> 16u) & 0xffu))) * float(sc)),
               half(float(as_type<char>(uchar((pk4 >> 24u) & 0xffu))) * float(sc)));
}

inline float tq_tq4_centroid(uint idx) {
  return kTq4Centroids[idx & 15u];
}

inline uint tq_tq4_quantize(float xn) {
  if (xn >= 0.0f) {
    if (xn >= 1.0992858f) {
      return (xn >= 1.8435318f) ? ((xn >= 2.4008034f) ? 15u : 14u)
                                : ((xn >= 1.4371388f) ? 13u : 12u);
    } else {
      return (xn >= 0.5224037f) ? ((xn >= 0.7995498f) ? 11u : 10u)
                                : ((xn >= 0.2582216f) ? 9u : 8u);
    }
  } else {
    if (xn >= -1.0992858f) {
      return (xn >= -0.5224037f) ? ((xn >= -0.2582216f) ? 7u : 6u)
                                 : ((xn >= -0.7995498f) ? 5u : 4u);
    } else {
      return (xn >= -1.8435318f) ? ((xn >= -1.4371388f) ? 3u : 2u)
                                 : ((xn >= -2.4008034f) ? 1u : 0u);
    }
  }
}

// 32-lane simdgroup 128-dim signed FWHT for contiguous float4 layout (d = lane*4 + 0..3).
inline void tq_fwht128_simd32(thread float4& v, uint lane, bool inverse, uint salt = 0u) {
  const int d4 = int(lane << 2u);
  if (!inverse) {
    v.x *= tq_fwht_sign(d4 + 0, salt);
    v.y *= tq_fwht_sign(d4 + 1, salt);
    v.z *= tq_fwht_sign(d4 + 2, salt);
    v.w *= tq_fwht_sign(d4 + 3, salt);
  }
  {
    const float a0 = v.x + v.y, b0 = v.x - v.y;
    const float a1 = v.z + v.w, b1 = v.z - v.w;
    v.x = a0 + a1;
    v.y = b0 + b1;
    v.z = a0 - a1;
    v.w = b0 - b1;
  }
  for (ushort mask = 1u; mask < 32u; mask <<= 1u) {
    const float sgn = ((lane & uint(mask)) != 0u) ? -1.0f : 1.0f;
    const float px = simd_shuffle_xor(v.x, mask);
    const float py = simd_shuffle_xor(v.y, mask);
    const float pz = simd_shuffle_xor(v.z, mask);
    const float pw = simd_shuffle_xor(v.w, mask);
    v.x = px + sgn * v.x;
    v.y = py + sgn * v.y;
    v.z = pz + sgn * v.z;
    v.w = pw + sgn * v.w;
  }
  v *= kTqInvSqrt128;
  if (inverse) {
    v.x *= tq_fwht_sign(d4 + 0, salt);
    v.y *= tq_fwht_sign(d4 + 1, salt);
    v.z *= tq_fwht_sign(d4 + 2, salt);
    v.w *= tq_fwht_sign(d4 + 3, salt);
  }
}

// 32-lane simdgroup 128-dim signed FWHT for strided layout (d = lane + i*32, i in 0..3).
inline void tq_fwht128_simd32_strided(thread float o[4], uint lane, bool inverse, uint salt = 0u) {
  const int il = int(lane);
  if (!inverse) {
    o[0] *= tq_fwht_sign(il + 0, salt);
    o[1] *= tq_fwht_sign(il + 32, salt);
    o[2] *= tq_fwht_sign(il + 64, salt);
    o[3] *= tq_fwht_sign(il + 96, salt);
  }
  for (ushort mask = 1u; mask < 32u; mask <<= 1u) {
    const float sgn = ((lane & uint(mask)) != 0u) ? -1.0f : 1.0f;
    o[0] = simd_shuffle_xor(o[0], mask) + sgn * o[0];
    o[1] = simd_shuffle_xor(o[1], mask) + sgn * o[1];
    o[2] = simd_shuffle_xor(o[2], mask) + sgn * o[2];
    o[3] = simd_shuffle_xor(o[3], mask) + sgn * o[3];
  }
  {
    const float a0 = o[0] + o[1], b0 = o[0] - o[1];
    const float a1 = o[2] + o[3], b1 = o[2] - o[3];
    o[0] = (a0 + a1) * kTqInvSqrt128;
    o[1] = (b0 + b1) * kTqInvSqrt128;
    o[2] = (a0 - a1) * kTqInvSqrt128;
    o[3] = (b0 - b1) * kTqInvSqrt128;
  }
  if (inverse) {
    o[0] *= tq_fwht_sign(il + 0, salt);
    o[1] *= tq_fwht_sign(il + 32, salt);
    o[2] *= tq_fwht_sign(il + 64, salt);
    o[3] *= tq_fwht_sign(il + 96, salt);
  }
}

// 32-lane simdgroup 64-dim signed FWHT for contiguous float2 layout (d = lane*2 + 0..1).
inline void tq_fwht64_simd32(thread float2& v, uint lane, bool inverse) {
  const int d2 = int(lane << 1u);
  if (!inverse) {
    v.x *= tq_fwht_sign(d2 + 0);
    v.y *= tq_fwht_sign(d2 + 1);
  }
  {
    const float a = v.x + v.y;
    const float b = v.x - v.y;
    v.x = a;
    v.y = b;
  }
  for (ushort mask = 1u; mask < 32u; mask <<= 1u) {
    const float sgn = ((lane & uint(mask)) != 0u) ? -1.0f : 1.0f;
    v.x = simd_shuffle_xor(v.x, mask) + sgn * v.x;
    v.y = simd_shuffle_xor(v.y, mask) + sgn * v.y;
  }
  v *= kTqInvSqrt64;
  if (inverse) {
    v.x *= tq_fwht_sign(d2 + 0);
    v.y *= tq_fwht_sign(d2 + 1);
  }
}
