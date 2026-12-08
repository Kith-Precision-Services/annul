// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Offline AMDGPU (gfx1151) Device Kernel Export Translation Unit.
//
// Compiled strictly offline (`clang++ -x hip --cuda-device-only --offload-arch=gfx1151
// --no-gpu-bundle-output`) to emit raw elf64-amdgpu (.hsaco) code objects with
// zero host HIP/HSA runtime dependencies. Never linked into host executables.

#define VELLUM_DEVICE_KERNELS_ONLY 1

#include "kps/keel/vellum_hip_ops.hpp"
#include "kps/keel/vellum_hip_gemm_moe.hpp"
#include "kps/keel/vellum_hip_attention.hpp"
#include "kps/keel/vellum_hip_dspark.hpp"
#include "kps/keel/vellum_hip_engine.hpp"

namespace kps::keel::engine_hip_kernels {

template __global__ void k_engine_attnres_depth_mix_f32<1>(
    EnginePtrs8, int32_t, const float*, float*, int32_t, int32_t);
template __global__ void k_engine_attnres_depth_mix_f32<3>(
    EnginePtrs8, int32_t, const float*, float*, int32_t, int32_t);
template __global__ void k_engine_attnres_depth_mix_f32<4>(
    EnginePtrs8, int32_t, const float*, float*, int32_t, int32_t);

}  // namespace kps::keel::engine_hip_kernels

namespace kps::keel::hip_ops {

template __global__ void k_unembed_softcap_q8_0_multirow<1>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_unembed_softcap_q8_0_multirow<4>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_unembed_softcap_q8_0_multirow<16>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);

}  // namespace kps::keel::hip_ops

namespace kps::keel::hip_gemm_moe::hip_kernels {

template __global__ void k_vellum_bf16_gemv_vec8_multirow<1>(
    const uint16_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_bf16_gemv_vec8_multirow<4>(
    const uint16_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_bf16_gemv_vec8_multirow<8>(
    const uint16_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_bf16_gemv_vec8_multirow<15>(
    const uint16_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);

template __global__ void k_vellum_bf16_gemv_fused6<1>(
    FusedGemvSlabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_bf16_gemv_fused6<4>(
    FusedGemvSlabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_bf16_gemv_fused6<8>(
    FusedGemvSlabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_bf16_gemv_fused6<15>(
    FusedGemvSlabs6, const float*, int32_t, int32_t, int32_t);

#define KPS_INSTANTIATE_W13(FMT)                                                         \
  template __global__ void k_vellum_moe_grouped_w13_situ_wmma128<FMT>(                   \
      const uint8_t*, size_t, const uint16_t*, const ExpertTileTicket*, const int32_t*,  \
      const uint64_t*, const uint32_t*, uint16_t*, int32_t, int32_t, float, float,       \
      bool);                                                                             \
  template __global__ void k_vellum_moe_grouped_w13_situ_wmma64<FMT>(                    \
      const uint8_t*, size_t, const float*, const ExpertTileTicket*, const int32_t*,     \
      const int32_t*, const uint64_t*, const uint32_t*, float*, int32_t, int32_t, float, \
      float, bool);                                                                      \
  template __global__ void k_vellum_moe_grouped_w13_situ_wmma<FMT>(                      \
      const uint8_t*, size_t, const float*, const ExpertTileTicket*, const int32_t*,     \
      const int32_t*, const uint64_t*, const uint32_t*, float*, int32_t, int32_t, float, \
      float, bool);                                                                      \
  template __global__ void k_vellum_moe_grouped_w13_situ_fast<FMT>(                      \
      const uint8_t*, size_t, const float*, const ExpertTileTicket*, const int32_t*,     \
      const int32_t*, const uint64_t*, const uint32_t*, float*, int32_t, int32_t, float, \
      float, bool)

#define KPS_INSTANTIATE_W2(FMT)                                                          \
  template __global__ void k_vellum_moe_grouped_w2_wmma128x128<FMT>(                     \
      const uint8_t*, size_t, const uint16_t*, const ExpertTileTicket*, const int32_t*,  \
      const uint64_t*, const uint32_t*, float*, int32_t, int32_t, int32_t);              \
  template __global__ void k_vellum_moe_grouped_w2_wmma64x128<FMT>(                      \
      const uint8_t*, size_t, const float*, const ExpertTileTicket*, const int32_t*,     \
      const uint64_t*, const uint32_t*, float*, int32_t, int32_t, int32_t);              \
  template __global__ void k_vellum_moe_grouped_w2_wmma<FMT>(                            \
      const uint8_t*, size_t, const float*, const ExpertTileTicket*, const int32_t*,     \
      const uint64_t*, const uint32_t*, float*, int32_t, int32_t, int32_t);              \
  template __global__ void k_vellum_moe_grouped_w2_fast<FMT>(                            \
      const uint8_t*, size_t, const float*, const ExpertTileTicket*, const int32_t*,     \
      const uint64_t*, const uint32_t*, float*, int32_t, int32_t, int32_t)

KPS_INSTANTIATE_W13(static_cast<uint32_t>(VellumQuantFormat::IQ3_S));
KPS_INSTANTIATE_W13(static_cast<uint32_t>(VellumQuantFormat::IQ2_S));
KPS_INSTANTIATE_W13(static_cast<uint32_t>(VellumQuantFormat::MXFP4));

KPS_INSTANTIATE_W2(static_cast<uint32_t>(VellumQuantFormat::IQ3_S));
KPS_INSTANTIATE_W2(static_cast<uint32_t>(VellumQuantFormat::IQ2_S));
KPS_INSTANTIATE_W2(static_cast<uint32_t>(VellumQuantFormat::MXFP4));

#undef KPS_INSTANTIATE_W13
#undef KPS_INSTANTIATE_W2

}  // namespace kps::keel::hip_gemm_moe::hip_kernels

namespace kps::keel::hip_dspark::hip_kernels {

template __global__ void k_dspark_pair_attn_multi<1>(
    const float*, uint16_t* const*, uint16_t* const*, const float*, const float*,
    const int32_t*, const int32_t*, float*, float*, float*, int32_t, int32_t, int32_t,
    int32_t);
template __global__ void k_dspark_pair_attn_multi<4>(
    const float*, uint16_t* const*, uint16_t* const*, const float*, const float*,
    const int32_t*, const int32_t*, float*, float*, float*, int32_t, int32_t, int32_t,
    int32_t);
template __global__ void k_dspark_pair_attn_multi<8>(
    const float*, uint16_t* const*, uint16_t* const*, const float*, const float*,
    const int32_t*, const int32_t*, float*, float*, float*, int32_t, int32_t, int32_t,
    int32_t);
template __global__ void k_dspark_pair_attn_multi<16>(
    const float*, uint16_t* const*, uint16_t* const*, const float*, const float*,
    const int32_t*, const int32_t*, float*, float*, float*, int32_t, int32_t, int32_t,
    int32_t);

template __global__ void k_dspark_pair_attn_reduce<1>(
    const float*, const float*, const float*, float*, int32_t);
template __global__ void k_dspark_pair_attn_reduce<4>(
    const float*, const float*, const float*, float*, int32_t);
template __global__ void k_dspark_pair_attn_reduce<8>(
    const float*, const float*, const float*, float*, int32_t);
template __global__ void k_dspark_pair_attn_reduce<16>(
    const float*, const float*, const float*, float*, int32_t);

template __global__ void k_dspark_unembed_screen_q8_0_multi<4>(
    const uint8_t*, const float*, float*, int32_t*, int32_t, int32_t, int32_t);
template __global__ void k_dspark_unembed_screen_q8_0_multi<8>(
    const uint8_t*, const float*, float*, int32_t*, int32_t, int32_t, int32_t);

}  // namespace kps::keel::hip_dspark::hip_kernels
