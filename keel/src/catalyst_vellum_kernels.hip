// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Offline AMDGPU (gfx1151) Device Kernel Export Translation Unit.
//
// Compiled strictly offline (`clang++ -x hip --cuda-device-only --offload-arch=gfx1151
// --no-gpu-bundle-output`) to emit raw elf64-amdgpu (.hsaco) code objects with
// zero host HIP/HSA runtime dependencies. Never linked into host executables.

#define VELLUM_DEVICE_KERNELS_ONLY 1

#include "kps/keel/vellum_hip_ops.hpp"
#include "kps/keel/vellum_hip_gemm_moe.hpp"
#include "kps/keel/inkwell_moe_soa_fdot2.hpp"
#include "kps/keel/vellum_moe_soa.hpp"
#include "kps/keel/vellum_moe_prefill_opt.hpp"
#include "kps/keel/inkwell_q8_raw_fast.hpp"
#include "kps/keel/vellum_hip_attention.hpp"
#include "kps/keel/vellum_attn_prefill_opt.hpp"
#include "kps/keel/vellum_qkv_ctrl_opt.hpp"
#include "kps/keel/vellum_decode_sdot4_opt.hpp"
#include "kps/keel/vellum_decode_attn_moe_opt.hpp"
#include "kps/keel/vellum_midbatch_opt.hpp"
#include "kps/keel/vellum_hip_dspark.hpp"
#include "kps/keel/vellum_hip_engine.hpp"

namespace kps::keel::engine_hip_kernels {

template __global__ void k_engine_attnres_depth_mix_f32<1>(
    EnginePtrs16, int32_t, const float*, float*, int32_t, int32_t);
template __global__ void k_engine_attnres_depth_mix_f32<3>(
    EnginePtrs16, int32_t, const float*, float*, int32_t, int32_t);
template __global__ void k_engine_attnres_depth_mix_f32<4>(
    EnginePtrs16, int32_t, const float*, float*, int32_t, int32_t);
template __global__ void k_engine_attnres_depth_mix_cur_f32<1>(
    EnginePtrs16, int32_t, const float*, const float*, float*, int32_t, int32_t, float);
template __global__ void k_engine_attnres_depth_mix_cur_f32<3>(
    EnginePtrs16, int32_t, const float*, const float*, float*, int32_t, int32_t, float);
template __global__ void k_engine_attnres_depth_mix_bf16<1>(
    EnginePtrs16, int32_t, const float*, float*, int32_t, int32_t, bool);
template __global__ void k_engine_attnres_depth_mix_bf16<3>(
    EnginePtrs16, int32_t, const float*, float*, int32_t, int32_t, bool);
template __global__ void k_engine_attnres_depth_mix_bf16<4>(
    EnginePtrs16, int32_t, const float*, float*, int32_t, int32_t, bool);
template __global__ void k_engine_attnres_depth_mix_cur_bf16<1>(
    EnginePtrs16, int32_t, const float*, const float*, float*, int32_t, int32_t, float, bool, const int32_t*);
template __global__ void k_engine_attnres_depth_mix_cur_bf16<3>(
    EnginePtrs16, int32_t, const float*, const float*, float*, int32_t, int32_t, float, bool, const int32_t*);
template __global__ void k_engine_attnres_depth_mix_cur_bf16_lds<1>(
    EnginePtrs16, int32_t, const float*, const float*, float*, int32_t, int32_t, float, bool, const int32_t*);
template __global__ void k_engine_attnres_depth_mix_cur_bf16_lds<3>(
    EnginePtrs16, int32_t, const float*, const float*, float*, int32_t, int32_t, float, bool, const int32_t*);
template __global__ void k_vellum_attnres_msggate_norm_down_wmma<1>(
    AttnResPtrs16, int32_t, const float*, const float*, AttnResMsgGateSlabs,
    int32_t, int32_t, int32_t, float);
template __global__ void k_vellum_attnres_msggate_norm_down_wmma<3>(
    AttnResPtrs16, int32_t, const float*, const float*, AttnResMsgGateSlabs,
    int32_t, int32_t, int32_t, float);
template __global__ void k_engine_msggate_down_slabs_bf16<1>(
    MsgGateDownSlabs, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_engine_msggate_down_slabs_bf16<4>(
    MsgGateDownSlabs, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_engine_msggate_down_slabs_bf16<8>(
    MsgGateDownSlabs, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_engine_msggate_down_slabs_bf16<15>(
    MsgGateDownSlabs, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_engine_msggate_down_slabs_bf16<24>(
    MsgGateDownSlabs, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_engine_msggate_down_slabs_bf16<31>(
    MsgGateDownSlabs, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_engine_w_o_sconv_decode<1>(
    const uint16_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    int32_t, uint16_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_w_o_sconv_decode<4>(
    const uint16_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    int32_t, uint16_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_w_o_sconv_decode<8>(
    const uint16_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    int32_t, uint16_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_w_o_sconv_decode<15>(
    const uint16_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    int32_t, uint16_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_w_o_q8_sconv_decode<1>(
    const uint8_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    int32_t, uint16_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_w_o_q8_sconv_decode<2>(
    const uint8_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    int32_t, uint16_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_w_o_q8_sconv_decode<3>(
    const uint8_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    int32_t, uint16_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_w_o_q8_sconv_decode<4>(
    const uint8_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    int32_t, uint16_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_w_o_q8_sconv_decode<6>(
    const uint8_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    int32_t, uint16_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_w_o_q8_sconv_decode<8>(
    const uint8_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    int32_t, uint16_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_q8_0_gemv_vec32_fused6<1>(
    hip_gemm_moe::hip_kernels::FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_q8_0_gemv_vec32_fused6<2>(
    hip_gemm_moe::hip_kernels::FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_q8_0_gemv_vec32_fused6<3>(
    hip_gemm_moe::hip_kernels::FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_q8_0_gemv_vec32_fused6<4>(
    hip_gemm_moe::hip_kernels::FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_q8_0_gemv_vec32_fused6<6>(
    hip_gemm_moe::hip_kernels::FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_q8_0_gemv_vec32_fused6<8>(
    hip_gemm_moe::hip_kernels::FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_q8_0_gemv_vec32_lds_fused6<2>(
    hip_gemm_moe::hip_kernels::FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_q8_0_gemv_vec32_lds_fused6<3>(
    hip_gemm_moe::hip_kernels::FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_q8_0_gemv_vec32_lds_fused6<4>(
    hip_gemm_moe::hip_kernels::FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_q8_0_gemv_vec32_lds_fused6<6>(
    hip_gemm_moe::hip_kernels::FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_q8_0_gemv_vec32_lds_fused6<8>(
    hip_gemm_moe::hip_kernels::FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_w_o_q8_sconv_solospec<2>(
    const uint8_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    const int8_t*, int32_t, const uint16_t*, uint16_t*, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_w_o_q8_sconv_solospec<3>(
    const uint8_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    const int8_t*, int32_t, const uint16_t*, uint16_t*, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_w_o_q8_sconv_solospec<4>(
    const uint8_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    const int8_t*, int32_t, const uint16_t*, uint16_t*, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_w_o_q8_sconv_solospec<6>(
    const uint8_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    const int8_t*, int32_t, const uint16_t*, uint16_t*, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_w_o_q8_sconv_solospec<8>(
    const uint8_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    const int8_t*, int32_t, const uint16_t*, uint16_t*, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_w_o_bf16_sconv_solospec_lds8<2>(
    const uint16_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    const int8_t*, int32_t, const uint16_t*, uint16_t*, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_w_o_bf16_sconv_solospec_lds8<3>(
    const uint16_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    const int8_t*, int32_t, const uint16_t*, uint16_t*, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_w_o_bf16_sconv_solospec_lds8<4>(
    const uint16_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    const int8_t*, int32_t, const uint16_t*, uint16_t*, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_w_o_bf16_sconv_solospec_lds8<6>(
    const uint16_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    const int8_t*, int32_t, const uint16_t*, uint16_t*, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_w_o_bf16_sconv_solospec_lds8<8>(
    const uint16_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    const int8_t*, int32_t, const uint16_t*, uint16_t*, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_inkwell_verify_bf16_sconv_solospec<2>(
    const uint16_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    const int8_t*, int32_t, const uint16_t*, uint16_t*, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_inkwell_verify_bf16_sconv_solospec<3>(
    const uint16_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    const int8_t*, int32_t, const uint16_t*, uint16_t*, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_inkwell_verify_bf16_sconv_solospec<4>(
    const uint16_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    const int8_t*, int32_t, const uint16_t*, uint16_t*, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_inkwell_verify_bf16_sconv_solospec<6>(
    const uint16_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    const int8_t*, int32_t, const uint16_t*, uint16_t*, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_inkwell_verify_bf16_sconv_solospec<8>(
    const uint16_t*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    const int8_t*, int32_t, const uint16_t*, uint16_t*, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_engine_unembed_softcap_q8_0_vec32_lds<2>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_engine_unembed_softcap_q8_0_vec32_lds<3>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_engine_unembed_softcap_q8_0_vec32_lds<4>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_engine_unembed_softcap_q8_0_vec32_lds<6>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_engine_unembed_softcap_q8_0_vec32_lds<8>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_engine_unembed_softcap_q8_0_vec32<1>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_engine_unembed_softcap_q8_0_vec32<2>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_engine_unembed_softcap_q8_0_vec32<3>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_engine_unembed_softcap_q8_0_vec32<4>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_engine_unembed_softcap_q8_0_vec32<6>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_engine_unembed_softcap_q8_0_vec32<8>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_engine_moe_reduce_sconv_decode<false>(
    const void*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    int32_t, uint16_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_engine_moe_reduce_sconv_decode<true>(
    const void*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    int32_t, uint16_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_engine_moe_reduce_sconv_prefill<false>(
    const void*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    int32_t, const uint16_t*, int32_t, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_engine_moe_reduce_sconv_prefill<true>(
    const void*, const float*, float*, const float*, const hip_ops::ShortConvSpanDesc*,
    int32_t, const uint16_t*, int32_t, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_engine_moe_reduce_sconv_commit<false>(
    const void*, const float*, const hip_ops::ShortConvSpanDesc*, int32_t, uint16_t*, int32_t,
    int32_t, int32_t, int32_t);
template __global__ void k_engine_moe_reduce_sconv_commit<true>(
    const void*, const float*, const hip_ops::ShortConvSpanDesc*, int32_t, uint16_t*, int32_t,
    int32_t, int32_t, int32_t);

template __global__ void k_engine_msggate_down_bf16_multirow<1>(
    const float*, const float*, const float*, const uint16_t*, float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_msggate_down_bf16_multirow<4>(
    const float*, const float*, const float*, const uint16_t*, float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_msggate_down_bf16_multirow<8>(
    const float*, const float*, const float*, const uint16_t*, float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_msggate_down_bf16_multirow<16>(
    const float*, const float*, const float*, const uint16_t*, float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_msggate_down_bf16_multirow<32>(
    const float*, const float*, const float*, const uint16_t*, float*, int32_t, int32_t, int32_t);

template __global__ void k_engine_msggate_apply_bf16_multirow<1>(
    const float*, const float*, const float*, const uint16_t*, const uint16_t*, float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_msggate_apply_bf16_multirow<4>(
    const float*, const float*, const float*, const uint16_t*, const uint16_t*, float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_msggate_apply_bf16_multirow<8>(
    const float*, const float*, const float*, const uint16_t*, const uint16_t*, float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_msggate_apply_bf16_multirow<16>(
    const float*, const float*, const float*, const uint16_t*, const uint16_t*, float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_msggate_apply_bf16_multirow<32>(
    const float*, const float*, const float*, const uint16_t*, const uint16_t*, float*, int32_t, int32_t, int32_t);

template __global__ void k_engine_qrkv_clip_store_paged_tq_f32<4>(
    const hip_ops::QrkvRowMeta*, int32_t, const float*, const float*, const float*, const float*,
    const float*, const float*, float*, float*, const int32_t*, int32_t, uint8_t*, uint8_t*,
    uint16_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t, float, float, float, int32_t, float);
template __global__ void k_engine_qrkv_clip_store_paged_tq_f32<8>(
    const hip_ops::QrkvRowMeta*, int32_t, const float*, const float*, const float*, const float*,
    const float*, const float*, float*, float*, const int32_t*, int32_t, uint8_t*, uint8_t*,
    uint16_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t, float, float, float, int32_t, float);
template __global__ void k_engine_solospec_kv_copy_tq<4>(
    const int32_t*, int32_t, uint8_t*, uint8_t*, uint16_t*, uint16_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_engine_solospec_kv_copy_tq<8>(
    const int32_t*, int32_t, uint8_t*, uint8_t*, uint16_t*, uint16_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t);

template __global__ void k_engine_f32_gemv_multirow<1>(
    const float*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_f32_gemv_multirow<4>(
    const float*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_f32_gemv_multirow<8>(
    const float*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_f32_gemv_multirow<15>(
    const float*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_f32_gemv_1row_wg<1>(
    const float*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_f32_gemv_1row_wg<4>(
    const float*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_f32_gemv_1row_wg<8>(
    const float*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_engine_f32_gemv_1row_wg<16>(
    const float*, const float*, const float*, float*, int32_t, int32_t, int32_t);

}  // namespace kps::keel::engine_hip_kernels

namespace kps::keel::hip_ops {

template __global__ void k_unembed_softcap_q8_0_multirow<1>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_unembed_softcap_q8_0_multirow<4>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_unembed_softcap_q8_0_multirow<16>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_unembed_softcap_q8_0_multirow<32>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_unembed_softcap_q8_0_wmma<16>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_unembed_softcap_q8_0_wmma<32>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_unembed_softcap_q8_0_wmma<64>(
    const float*, const uint8_t*, float*, int32_t, int32_t, int32_t, float);
template __global__ void k_unembed_softcap_q8_0_wmma<128>(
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

template __global__ void k_vellum_bf16_gemv_1row_wg_multirow<1>(
    const uint16_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_bf16_gemv_1row_wg_multirow<4>(
    const uint16_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_bf16_gemv_1row_wg_multirow<16>(
    const uint16_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_bf16_gemv_1row_wg_multirow<32>(
    const uint16_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);

template __global__ void k_vellum_q8_0_gemv_multirow<1>(
    const uint8_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_q8_0_gemv_multirow<2>(
    const uint8_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_q8_0_gemv_multirow<3>(
    const uint8_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_q8_0_gemv_multirow<4>(
    const uint8_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_q8_0_gemv_multirow<8>(
    const uint8_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_q8_0_gemv_multirow<15>(
    const uint8_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);

template __global__ void k_vellum_q8_0_gemv_lds_multirow<1>(
    const uint8_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_q8_0_gemv_lds_multirow<2>(
    const uint8_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_q8_0_gemv_lds_multirow<3>(
    const uint8_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_q8_0_gemv_lds_multirow<4>(
    const uint8_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_q8_0_gemv_lds_multirow<8>(
    const uint8_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_q8_0_gemv_lds_multirow<15>(
    const uint8_t*, const float*, const float*, float*, int32_t, int32_t, int32_t);

template __global__ void k_vellum_q8_0_gemv_fused6<1>(
    FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_q8_0_gemv_fused6<4>(
    FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_q8_0_gemv_fused6<8>(
    FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_q8_0_gemv_fused6<15>(
    FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);

template __global__ void k_vellum_q8_0_gemv_lds_fused6<1>(
    FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_q8_0_gemv_lds_fused6<4>(
    FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_q8_0_gemv_lds_fused6<8>(
    FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_q8_0_gemv_lds_fused6<15>(
    FusedQ8Slabs6, const float*, int32_t, int32_t, int32_t);

#define KPS_INSTANTIATE_W13(FMT)                                                         \
  template __global__ void k_vellum_moe_grouped_w13_situ_wmma128<FMT>(                   \
      const uint8_t*, size_t, const uint16_t*, const ExpertTileTicket*, const uint64_t*, \
      const uint32_t*, uint16_t*, int32_t, int32_t, float, float, bool);                 \
  template __global__ void k_vellum_moe_grouped_w13_situ_wmma64_bf16<FMT>(               \
      const uint8_t*, size_t, const uint16_t*, const ExpertTileTicket*, const uint64_t*, \
      const uint32_t*, uint16_t*, int32_t, int32_t, float, float, bool);                 \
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
      float, bool);                                                                      \
  template __global__ void k_vellum_moe_grouped_w13_situ_fast_mc<FMT, 1>(                \
      const uint8_t*, size_t, const float*, const ExpertTileTicket*, const int32_t*,     \
      const int32_t*, const uint64_t*, const uint32_t*, float*, int32_t, int32_t, float, \
      float, bool);                                                                      \
  template __global__ void k_vellum_moe_grouped_w13_situ_fast_mc<FMT, 4>(                \
      const uint8_t*, size_t, const float*, const ExpertTileTicket*, const int32_t*,     \
      const int32_t*, const uint64_t*, const uint32_t*, float*, int32_t, int32_t, float, \
      float, bool);                                                                      \
  template __global__ void k_vellum_moe_grouped_w13_situ_fast_mc<FMT, 8>(                \
      const uint8_t*, size_t, const float*, const ExpertTileTicket*, const int32_t*,     \
      const int32_t*, const uint64_t*, const uint32_t*, float*, int32_t, int32_t, float, \
      float, bool)

#define KPS_INSTANTIATE_W2(FMT)                                                          \
  template __global__ void k_vellum_moe_grouped_w2_wmma128x128<FMT>(                     \
      const uint8_t*, size_t, const uint16_t*, const ExpertTileTicket*, const int32_t*,  \
      const uint64_t*, const uint32_t*, uint16_t*, int32_t, int32_t, int32_t);           \
  template __global__ void k_vellum_moe_grouped_w2_wmma64x128_bf16<FMT>(                 \
      const uint8_t*, size_t, const uint16_t*, const ExpertTileTicket*, const int32_t*,  \
      const uint64_t*, const uint32_t*, uint16_t*, int32_t, int32_t, int32_t);           \
  template __global__ void k_vellum_moe_grouped_w2_wmma64x128<FMT>(                      \
      const uint8_t*, size_t, const float*, const ExpertTileTicket*, const int32_t*,     \
      const uint64_t*, const uint32_t*, float*, int32_t, int32_t, int32_t);              \
  template __global__ void k_vellum_moe_grouped_w2_wmma<FMT>(                            \
      const uint8_t*, size_t, const float*, const ExpertTileTicket*, const int32_t*,     \
      const uint64_t*, const uint32_t*, float*, int32_t, int32_t, int32_t);              \
  template __global__ void k_vellum_moe_grouped_w2_fast<FMT>(                            \
      const uint8_t*, size_t, const float*, const ExpertTileTicket*, const int32_t*,     \
      const uint64_t*, const uint32_t*, float*, int32_t, int32_t, int32_t);              \
  template __global__ void k_vellum_moe_grouped_w2_fast_mc<FMT, 1>(                      \
      const uint8_t*, size_t, const float*, const ExpertTileTicket*, const int32_t*,     \
      const uint64_t*, const uint32_t*, float*, int32_t, int32_t, int32_t);              \
  template __global__ void k_vellum_moe_grouped_w2_fast_mc<FMT, 4>(                      \
      const uint8_t*, size_t, const float*, const ExpertTileTicket*, const int32_t*,     \
      const uint64_t*, const uint32_t*, float*, int32_t, int32_t, int32_t);              \
  template __global__ void k_vellum_moe_grouped_w2_fast_mc<FMT, 8>(                      \
      const uint8_t*, size_t, const float*, const ExpertTileTicket*, const int32_t*,     \
      const uint64_t*, const uint32_t*, float*, int32_t, int32_t, int32_t)

KPS_INSTANTIATE_W13(static_cast<uint32_t>(VellumQuantFormat::IQ3_S));
KPS_INSTANTIATE_W13(static_cast<uint32_t>(VellumQuantFormat::IQ2_S));
KPS_INSTANTIATE_W13(static_cast<uint32_t>(VellumQuantFormat::MXFP4));
KPS_INSTANTIATE_W13(static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS));

KPS_INSTANTIATE_W2(static_cast<uint32_t>(VellumQuantFormat::IQ3_S));
KPS_INSTANTIATE_W2(static_cast<uint32_t>(VellumQuantFormat::IQ2_S));
KPS_INSTANTIATE_W2(static_cast<uint32_t>(VellumQuantFormat::MXFP4));
KPS_INSTANTIATE_W2(static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS));

#undef KPS_INSTANTIATE_W13
#undef KPS_INSTANTIATE_W2

}  // namespace kps::keel::hip_gemm_moe::hip_kernels

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)
namespace kps::keel::inkwell_moe_soa::hip_kernels {

template __global__ void k_inkwell_moe_w13_iq2xxs_soa_fdot2<1>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, float*, int32_t, int32_t, float, float);
template __global__ void k_inkwell_moe_w13_iq2xxs_soa_fdot2<4>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, float*, int32_t, int32_t, float, float);
template __global__ void k_inkwell_moe_w13_iq2xxs_soa_fdot2<8>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, float*, int32_t, int32_t, float, float);

template __global__ void k_inkwell_moe_w2_iq2s_soa_fdot2<1>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint64_t*, float*, int32_t, int32_t, int32_t);
template __global__ void k_inkwell_moe_w2_iq2s_soa_fdot2<4>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint64_t*, float*, int32_t, int32_t, int32_t);
template __global__ void k_inkwell_moe_w2_iq2s_soa_fdot2<8>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint64_t*, float*, int32_t, int32_t, int32_t);

#if !defined(__CUDACC__)
template __global__ void k_inkwell_moe_w13_iq2xxs_soa_fdot2_lds8<1>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, float*, int32_t, int32_t, float, float);
template __global__ void k_inkwell_moe_w13_iq2xxs_soa_fdot2_lds8<4>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, float*, int32_t, int32_t, float, float);
template __global__ void k_inkwell_moe_w13_iq2xxs_soa_fdot2_lds8<8>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, float*, int32_t, int32_t, float, float);

template __global__ void k_inkwell_moe_w2_iq2s_soa_fdot2_lds8<1>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint64_t*, float*, int32_t, int32_t, int32_t);
template __global__ void k_inkwell_moe_w2_iq2s_soa_fdot2_lds8<4>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint64_t*, float*, int32_t, int32_t, int32_t);
template __global__ void k_inkwell_moe_w2_iq2s_soa_fdot2_lds8<8>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint64_t*, float*, int32_t, int32_t, int32_t);
#endif

}  // namespace kps::keel::inkwell_moe_soa::hip_kernels

namespace kps::keel::vellum_moe_soa::hip_kernels {

template __global__ void k_vellum_moe_w13_iq2s_soa_fdot2<1>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, const uint64_t*, float*, int32_t, int32_t, float, float);
template __global__ void k_vellum_moe_w13_iq2s_soa_fdot2<4>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, const uint64_t*, float*, int32_t, int32_t, float, float);
template __global__ void k_vellum_moe_w13_iq2s_soa_fdot2<8>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, const uint64_t*, float*, int32_t, int32_t, float, float);

template __global__ void k_vellum_moe_w13_iq3s_soa_fdot2<1>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, const uint32_t*, float*, int32_t, int32_t, float, float);
template __global__ void k_vellum_moe_w13_iq3s_soa_fdot2<4>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, const uint32_t*, float*, int32_t, int32_t, float, float);
template __global__ void k_vellum_moe_w13_iq3s_soa_fdot2<8>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, const uint32_t*, float*, int32_t, int32_t, float, float);

template __global__ void k_vellum_moe_w2_iq3s_soa_fdot2<1>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint32_t*, float*, int32_t, int32_t, int32_t);
#if !defined(__CUDACC__)
template __global__ void k_vellum_moe_w13_iq2s_soa_fdot2_lds8<1>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, const uint64_t*, float*, int32_t, int32_t, float, float);
template __global__ void k_vellum_moe_w13_iq2s_soa_fdot2_lds8<4>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, const uint64_t*, float*, int32_t, int32_t, float, float);
template __global__ void k_vellum_moe_w13_iq2s_soa_fdot2_lds8<8>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, const uint64_t*, float*, int32_t, int32_t, float, float);

template __global__ void k_vellum_moe_w13_iq3s_soa_fdot2_lds8<1>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, const uint32_t*, float*, int32_t, int32_t, float, float);
template __global__ void k_vellum_moe_w13_iq3s_soa_fdot2_lds8<4>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, const uint32_t*, float*, int32_t, int32_t, float, float);
template __global__ void k_vellum_moe_w13_iq3s_soa_fdot2_lds8<8>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, const uint32_t*, float*, int32_t, int32_t, float, float);

template __global__ void k_vellum_moe_w2_iq3s_soa_fdot2_lds8<1>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint32_t*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_moe_w2_iq3s_soa_fdot2_lds8<4>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint32_t*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_moe_w2_iq3s_soa_fdot2_lds8<8>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint32_t*, float*, int32_t, int32_t, int32_t);
#endif
template __global__ void k_vellum_moe_w2_iq3s_soa_fdot2<4>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint32_t*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_moe_w2_iq3s_soa_fdot2<8>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint32_t*, float*, int32_t, int32_t, int32_t);

template __global__ void k_vellum_moe_w13_soa_wmma_bf16<
    static_cast<uint32_t>(VellumQuantFormat::IQ2_S), 64>(
    const uint8_t*, size_t, const uint16_t*, const hip_gemm_moe::ExpertTileTicket*,
    const uint64_t*, const uint32_t*, uint16_t*, int32_t, int32_t, float, float);
template __global__ void k_vellum_moe_w13_soa_wmma_bf16<
    static_cast<uint32_t>(VellumQuantFormat::IQ2_S), 128>(
    const uint8_t*, size_t, const uint16_t*, const hip_gemm_moe::ExpertTileTicket*,
    const uint64_t*, const uint32_t*, uint16_t*, int32_t, int32_t, float, float);
template __global__ void k_vellum_moe_w13_soa_wmma_bf16<
    static_cast<uint32_t>(VellumQuantFormat::IQ3_S), 64>(
    const uint8_t*, size_t, const uint16_t*, const hip_gemm_moe::ExpertTileTicket*,
    const uint64_t*, const uint32_t*, uint16_t*, int32_t, int32_t, float, float);
template __global__ void k_vellum_moe_w13_soa_wmma_bf16<
    static_cast<uint32_t>(VellumQuantFormat::IQ3_S), 128>(
    const uint8_t*, size_t, const uint16_t*, const hip_gemm_moe::ExpertTileTicket*,
    const uint64_t*, const uint32_t*, uint16_t*, int32_t, int32_t, float, float);

template __global__ void k_vellum_moe_w2_iq3s_soa_wmma_bf16<64>(
    const uint8_t*, size_t, const uint16_t*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint32_t*, uint16_t*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_moe_w2_iq3s_soa_wmma_bf16<128>(
    const uint8_t*, size_t, const uint16_t*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint32_t*, uint16_t*, int32_t, int32_t, int32_t);

}  // namespace kps::keel::vellum_moe_soa::hip_kernels

namespace kps::keel::vellum_moe_prefill_opt::hip_kernels {

template __global__ void k_vellum_moe_w13_iq2s_soa_tq4_i4_wmma128x64<false>(
    const uint8_t*, size_t, const uint8_t*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint64_t*, void*, int32_t, int32_t, int32_t, int32_t, float, float);
template __global__ void k_vellum_moe_w13_iq2s_soa_tq4_i4_wmma128x64<true>(
    const uint8_t*, size_t, const uint8_t*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint64_t*, void*, int32_t, int32_t, int32_t, int32_t, float, float);

template __global__ void k_vellum_moe_w13_iq3s_soa_tq4_i4_wmma128x64<false>(
    const uint8_t*, size_t, const uint8_t*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint32_t*, void*, int32_t, int32_t, int32_t, int32_t, float, float);
template __global__ void k_vellum_moe_w13_iq3s_soa_tq4_i4_wmma128x64<true>(
    const uint8_t*, size_t, const uint8_t*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint32_t*, void*, int32_t, int32_t, int32_t, int32_t, float, float);

template __global__ void k_vellum_moe_w2_iq2s_soa_tq4_i4_wmma128x64<false, false>(
    const uint8_t*, size_t, const uint8_t*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint64_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_vellum_moe_w2_iq2s_soa_tq4_i4_wmma128x64<false, true>(
    const uint8_t*, size_t, const uint8_t*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint64_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_vellum_moe_w2_iq2s_soa_tq4_i4_wmma128x64<true, false>(
    const uint8_t*, size_t, const uint8_t*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint64_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_vellum_moe_w2_iq2s_soa_tq4_i4_wmma128x64<true, true>(
    const uint8_t*, size_t, const uint8_t*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint64_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t);

template __global__ void k_vellum_moe_w2_iq3s_soa_tq4_i4_wmma128x64<false, false>(
    const uint8_t*, size_t, const uint8_t*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint32_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_vellum_moe_w2_iq3s_soa_tq4_i4_wmma128x64<false, true>(
    const uint8_t*, size_t, const uint8_t*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint32_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_vellum_moe_w2_iq3s_soa_tq4_i4_wmma128x64<true, false>(
    const uint8_t*, size_t, const uint8_t*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint32_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_vellum_moe_w2_iq3s_soa_tq4_i4_wmma128x64<true, true>(
    const uint8_t*, size_t, const uint8_t*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint32_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t);

template __global__ void k_vellum_moe_w2_iq2s_soa_tq4_i4_wmma256x64<false>(
    const uint8_t*, size_t, const uint8_t*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint64_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_vellum_moe_w2_iq2s_soa_tq4_i4_wmma256x64<true>(
    const uint8_t*, size_t, const uint8_t*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint64_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_vellum_moe_w2_iq3s_soa_tq4_i4_wmma256x64<false>(
    const uint8_t*, size_t, const uint8_t*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint32_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_vellum_moe_w2_iq3s_soa_tq4_i4_wmma256x64<true>(
    const uint8_t*, size_t, const uint8_t*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint32_t*, uint16_t*, int32_t, int32_t, int32_t, int32_t);

template __global__ void k_vellum_moe_reduce_sconv_commit_bucket<true>(
    const void*, const float*, const hip_ops::ShortConvSpanDesc*, int32_t,
    uint16_t*, int32_t, int32_t, int32_t, int32_t, const int32_t*);

}  // namespace kps::keel::vellum_moe_prefill_opt::hip_kernels
#endif

namespace kps::keel::hip_dspark::hip_kernels {

template __global__ void k_dspark_ctx_kv_norm_rope_scatter_paged_tq<4>(
    const float*, const float*, uint8_t*, uint8_t*, uint16_t*, uint16_t*,
    const int32_t* const*, const int32_t*, int32_t, int32_t, int32_t, int32_t,
    int32_t, float, float);
template __global__ void k_dspark_ctx_kv_norm_rope_scatter_paged_tq<8>(
    const float*, const float*, uint8_t*, uint8_t*, uint16_t*, uint16_t*,
    const int32_t* const*, const int32_t*, int32_t, int32_t, int32_t, int32_t,
    int32_t, float, float);

template __global__ void k_dspark_pair_attn_multi<1>(
    const float*, uint16_t* const*, uint16_t* const*, const uint16_t*, const uint16_t*,
    const int32_t* const*, const float*, const float*, const int32_t*, const int32_t*,
    float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_dspark_pair_attn_multi<4>(
    const float*, uint16_t* const*, uint16_t* const*, const uint16_t*, const uint16_t*,
    const int32_t* const*, const float*, const float*, const int32_t*, const int32_t*,
    float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_dspark_pair_attn_multi<8>(
    const float*, uint16_t* const*, uint16_t* const*, const uint16_t*, const uint16_t*,
    const int32_t* const*, const float*, const float*, const int32_t*, const int32_t*,
    float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_dspark_pair_attn_multi<16>(
    const float*, uint16_t* const*, uint16_t* const*, const uint16_t*, const uint16_t*,
    const int32_t* const*, const float*, const float*, const int32_t*, const int32_t*,
    float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);

template __global__ void k_dspark_pair_attn_multi_tq<1, 4>(
    const float*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*,
    const int32_t* const*, const float*, const float*, const int32_t*, const int32_t*,
    float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_dspark_pair_attn_multi_tq<4, 4>(
    const float*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*,
    const int32_t* const*, const float*, const float*, const int32_t*, const int32_t*,
    float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_dspark_pair_attn_multi_tq<8, 4>(
    const float*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*,
    const int32_t* const*, const float*, const float*, const int32_t*, const int32_t*,
    float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_dspark_pair_attn_multi_tq<16, 4>(
    const float*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*,
    const int32_t* const*, const float*, const float*, const int32_t*, const int32_t*,
    float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_dspark_pair_attn_multi_tq<1, 8>(
    const float*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*,
    const int32_t* const*, const float*, const float*, const int32_t*, const int32_t*,
    float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_dspark_pair_attn_multi_tq<4, 8>(
    const float*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*,
    const int32_t* const*, const float*, const float*, const int32_t*, const int32_t*,
    float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_dspark_pair_attn_multi_tq<8, 8>(
    const float*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*,
    const int32_t* const*, const float*, const float*, const int32_t*, const int32_t*,
    float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_dspark_pair_attn_multi_tq<16, 8>(
    const float*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*,
    const int32_t* const*, const float*, const float*, const int32_t*, const int32_t*,
    float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, bool);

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
template __global__ void k_dspark_unembed_screen_q8_0_wmma<16>(
    const uint8_t*, const float*, float*, int32_t*, int32_t, int32_t, int32_t);
template __global__ void k_dspark_unembed_screen_q8_0_wmma<32>(
    const uint8_t*, const float*, float*, int32_t*, int32_t, int32_t, int32_t);

}  // namespace kps::keel::hip_dspark::hip_kernels

namespace kps::keel::hip_attn {

template __global__ void k_flash_attn_decode_split_part_gqa_f16<1>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const float*, const float*, const float*,
    float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, bool);
template __global__ void k_flash_attn_decode_split_part_gqa_f16<4>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const float*, const float*, const float*,
    float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, bool);
template __global__ void k_flash_attn_decode_split_part_gqa_tq<1, 4>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_decode_split_part_gqa_tq<4, 4>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_decode_split_part_gqa_tq<1, 8>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_decode_split_part_gqa_tq<4, 8>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_decode_split_part_gqa6_f16<1>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const float*, const float*, const float*,
    float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, bool);
template __global__ void k_flash_attn_decode_split_part_gqa6_f16<4>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const float*, const float*, const float*,
    float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, bool);
template __global__ void k_flash_attn_decode_split_part_gqa6_tq<1, 4>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_decode_split_part_gqa6_tq<4, 4>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_decode_split_part_gqa6_tq<1, 8>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_decode_split_part_gqa6_tq<4, 8>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_decode_direct_gqa6_f16<1>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const float*, const float*, const float*,
    const float*, const float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, bool);
template __global__ void k_flash_attn_decode_direct_gqa6_f16<2>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const float*, const float*, const float*,
    const float*, const float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, bool);
template __global__ void k_flash_attn_decode_direct_gqa6_f16<4>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const float*, const float*, const float*,
    const float*, const float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, bool);
template __global__ void k_flash_attn_decode_direct_gqa6_tq<1, 4>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, const float*, const float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_decode_direct_gqa6_tq<2, 4>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, const float*, const float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_decode_direct_gqa6_tq<4, 4>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, const float*, const float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_decode_direct_gqa6_tq<1, 8>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, const float*, const float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_decode_direct_gqa6_tq<2, 8>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, const float*, const float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_decode_direct_gqa6_tq<4, 8>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, const float*, const float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_decode_wmma_gqa3_tq<4>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_decode_wmma_gqa3_tq<8>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*,
    int32_t, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
#if defined(__gfx1151__)
template __global__ void k_flash_attn_prefill_gqa3_q32_k64_global_tq<kStagedTq4>(
    const AttentionRowDesc*, int32_t, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, bool, const float*, const float*, uint16_t*);
#endif
template __global__ void k_flash_attn_prefill_gqa3_q32_k64_global_tq<4>(
    const AttentionRowDesc*, int32_t, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, bool, const float*, const float*, uint16_t*);
template __global__ void k_flash_attn_prefill_gqa3_q32_k64_global_tq<8>(
    const AttentionRowDesc*, int32_t, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, bool, const float*, const float*, uint16_t*);
template __global__ void k_flash_attn_solospec_split_part_wave32<16>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_split_part_wave32<4>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_split_part_wave32<8>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_gqa_split_part_wave32<16, 3>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_gqa_split_part_wave32<4, 3>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_gqa_split_part_wave32<8, 3>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_gqa_split_part_wave32<16, 6>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_gqa_split_part_wave32<4, 6>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_gqa_split_part_wave32<8, 6>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_gqa6_6w_split_part_wave32<16, 2>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_gqa6_6w_split_part_wave32<4, 2>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_gqa6_6w_split_part_wave32<8, 2>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_gqa6_6w_direct_wave32<16, 2>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, const float*, const float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_gqa6_6w_direct_wave32<4, 2>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, const float*, const float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_gqa6_6w_direct_wave32<8, 2>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, const float*, const float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_verify_wmma_gqa6_tq<16>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_verify_wmma_gqa6_tq<4>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_verify_wmma_gqa6_tq<8>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_draft_wmma_gqa3_tq<4>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool, bool, bool);
template __global__ void k_flash_attn_solospec_draft_wmma_gqa3_tq<8>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool, bool, bool);
template __global__ void k_flash_attn_prompt_chain_wmma_gqa6_tq<4>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_prompt_chain_wmma_gqa6_tq<8>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_prompt_chain_wmma_gqa6_tq<16>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_prompt_chain_wmma_gqa3_tq<4>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_prompt_chain_wmma_gqa3_tq<8>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_prompt_chain_wmma_gqa3_tq<16>(
    const AttentionRowDesc*, const AttentionSpanDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_verify_wmma_gqa3_tq<16>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_verify_wmma_gqa3_tq<4>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_verify_wmma_gqa3_tq<8>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool);
template __global__ void k_flash_attn_solospec_draft_wmma_gqa3_m8_tq<4>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool, bool);
template __global__ void k_flash_attn_solospec_draft_wmma_gqa3_m8_tq<8>(
    const SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool, bool);

}  // namespace kps::keel::hip_attn

namespace kps::keel::vellum_decode_sdot4::hip_kernels {

#define VELLUM_INST_Q8_SDOT4_FUSED6(MMAX, PQ)                                   \
  template __global__ void k_engine_q8_0_gemv_sdot4_lds_fused6<MMAX, PQ>(       \
      hip_gemm_moe::hip_kernels::FusedQ8Slabs6, const void*, const float*,      \
      int32_t, int32_t, int32_t);
VELLUM_INST_Q8_SDOT4_FUSED6(2, false)
VELLUM_INST_Q8_SDOT4_FUSED6(3, false)
VELLUM_INST_Q8_SDOT4_FUSED6(4, false)
VELLUM_INST_Q8_SDOT4_FUSED6(6, false)
VELLUM_INST_Q8_SDOT4_FUSED6(8, false)
VELLUM_INST_Q8_SDOT4_FUSED6(2, true)
VELLUM_INST_Q8_SDOT4_FUSED6(3, true)
VELLUM_INST_Q8_SDOT4_FUSED6(4, true)
VELLUM_INST_Q8_SDOT4_FUSED6(6, true)
VELLUM_INST_Q8_SDOT4_FUSED6(8, true)
#undef VELLUM_INST_Q8_SDOT4_FUSED6

#define VELLUM_INST_WO_Q8_SDOT4(MMAX, PQ)                                       \
  template __global__ void k_engine_w_o_q8_sdot4_sconv_solospec<MMAX, PQ>(      \
      const uint8_t*, const void*, const float*, float*, const float*,          \
      const hip_ops::ShortConvSpanDesc*, const int8_t*, int32_t,                \
      const uint16_t*, uint16_t*, int32_t, int32_t, int32_t,                    \
      int32_t, int32_t, int32_t, int32_t, bool);
VELLUM_INST_WO_Q8_SDOT4(2, false)
VELLUM_INST_WO_Q8_SDOT4(3, false)
VELLUM_INST_WO_Q8_SDOT4(4, false)
VELLUM_INST_WO_Q8_SDOT4(6, false)
VELLUM_INST_WO_Q8_SDOT4(8, false)
#undef VELLUM_INST_WO_Q8_SDOT4

#define VELLUM_INST_UNEMB_Q8_SDOT4(MMAX, PQ)                                    \
  template __global__ void k_engine_unembed_softcap_q8_0_sdot4_lds<MMAX, PQ>(   \
      const void*, const float*, const uint8_t*, float*,                        \
      int32_t, int32_t, int32_t, float);
VELLUM_INST_UNEMB_Q8_SDOT4(2, false)
VELLUM_INST_UNEMB_Q8_SDOT4(3, false)
VELLUM_INST_UNEMB_Q8_SDOT4(4, false)
VELLUM_INST_UNEMB_Q8_SDOT4(6, false)
VELLUM_INST_UNEMB_Q8_SDOT4(8, false)
VELLUM_INST_UNEMB_Q8_SDOT4(2, true)
VELLUM_INST_UNEMB_Q8_SDOT4(3, true)
VELLUM_INST_UNEMB_Q8_SDOT4(4, true)
VELLUM_INST_UNEMB_Q8_SDOT4(6, true)
VELLUM_INST_UNEMB_Q8_SDOT4(8, true)
#undef VELLUM_INST_UNEMB_Q8_SDOT4

#define VELLUM_INST_WO_BF16_WMMA16X32(MMAX)                                     \
  template __global__ void k_engine_w_o_bf16_wmma16x32_sconv_solospec<MMAX>(    \
      const uint16_t*, const float*, float*, const float*,                      \
      const hip_ops::ShortConvSpanDesc*, const int8_t*, int32_t,                \
      const uint16_t*, uint16_t*, int32_t, int32_t, int32_t,                    \
      int32_t, int32_t, int32_t, int32_t, bool);
VELLUM_INST_WO_BF16_WMMA16X32(2)
VELLUM_INST_WO_BF16_WMMA16X32(3)
VELLUM_INST_WO_BF16_WMMA16X32(4)
VELLUM_INST_WO_BF16_WMMA16X32(6)
VELLUM_INST_WO_BF16_WMMA16X32(8)
VELLUM_INST_WO_BF16_WMMA16X32(16)
#undef VELLUM_INST_WO_BF16_WMMA16X32

template __global__ void k_engine_bf16_wmma_gemm_32x64_fused6<false>(
    hip_gemm_moe::hip_kernels::FusedGemvSlabs6, const void*, const float*,
    int32_t, int32_t, int32_t);
template __global__ void k_engine_bf16_wmma_gemm_32x64_fused6<true>(
    hip_gemm_moe::hip_kernels::FusedGemvSlabs6, const void*, const float*,
    int32_t, int32_t, int32_t);

#define VELLUM_INST_MSGGATE_DECODE(MMAX, NS, MBF)                               \
  template __global__ void k_engine_msggate_norm_down_slabs<MMAX, NS, false, MBF>( \
      MsgGateDecodeSlabs, float*, int32_t, int32_t, int32_t, float);            \
  template __global__ void k_engine_msggate_apply_slabs<MMAX, NS, false, MBF, false>( \
      MsgGateDecodeSlabs, float*, int32_t, int32_t, int32_t);
VELLUM_INST_MSGGATE_DECODE(2, 1, false)
VELLUM_INST_MSGGATE_DECODE(4, 1, false)
VELLUM_INST_MSGGATE_DECODE(6, 1, false)
VELLUM_INST_MSGGATE_DECODE(8, 1, false)
VELLUM_INST_MSGGATE_DECODE(2, 3, false)
VELLUM_INST_MSGGATE_DECODE(4, 3, false)
VELLUM_INST_MSGGATE_DECODE(6, 3, false)
VELLUM_INST_MSGGATE_DECODE(8, 3, false)
VELLUM_INST_MSGGATE_DECODE(2, 1, true)
VELLUM_INST_MSGGATE_DECODE(4, 1, true)
VELLUM_INST_MSGGATE_DECODE(6, 1, true)
VELLUM_INST_MSGGATE_DECODE(8, 1, true)
VELLUM_INST_MSGGATE_DECODE(2, 3, true)
VELLUM_INST_MSGGATE_DECODE(4, 3, true)
VELLUM_INST_MSGGATE_DECODE(6, 3, true)
VELLUM_INST_MSGGATE_DECODE(8, 3, true)
#undef VELLUM_INST_MSGGATE_DECODE

template __global__ void k_engine_rmsnorm_from_ss_slabs<1, false, true, false>(
    MsgGateDecodeSlabs, const float*, int32_t, int32_t, float);
template __global__ void k_engine_rmsnorm_from_ss_slabs<3, false, true, false>(
    MsgGateDecodeSlabs, const float*, int32_t, int32_t, float);
template __global__ void k_engine_rmsnorm_from_ss_slabs<1, false, true, true>(
    MsgGateDecodeSlabs, const float*, int32_t, int32_t, float);
template __global__ void k_engine_rmsnorm_from_ss_slabs<3, false, true, true>(
    MsgGateDecodeSlabs, const float*, int32_t, int32_t, float);

template __global__ void k_engine_attnres_depth_mix_f32_outbf16<1>(
    DecodeSourcePtrs16, int32_t, const float*, uint16_t*, int32_t, int32_t);
template __global__ void k_engine_attnres_depth_mix_f32_outbf16<3>(
    DecodeSourcePtrs16, int32_t, const float*, uint16_t*, int32_t, int32_t);
template __global__ void k_engine_attnres_depth_mix_f32_outbf16<4>(
    DecodeSourcePtrs16, int32_t, const float*, uint16_t*, int32_t, int32_t);
template __global__ void k_engine_attnres_depth_mix_cur_f32_outbf16<1>(
    DecodeSourcePtrs16, int32_t, const float*, const float*, uint16_t*, int32_t, int32_t, float);
template __global__ void k_engine_attnres_depth_mix_cur_f32_outbf16<3>(
    DecodeSourcePtrs16, int32_t, const float*, const float*, uint16_t*, int32_t, int32_t, float);

}  // namespace kps::keel::vellum_decode_sdot4::hip_kernels

namespace kps::keel::decode_opt::hip_kernels {

template __global__ void k_flash_attn_solospec_wmma_gqa3_tq_opt<4, false>(
    const hip_attn::SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool, bool);
template __global__ void k_flash_attn_solospec_wmma_gqa3_tq_opt<4, true>(
    const hip_attn::SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool, bool);
template __global__ void k_flash_attn_solospec_wmma_gqa3_tq_opt<8, false>(
    const hip_attn::SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool, bool);
template __global__ void k_flash_attn_solospec_wmma_gqa3_tq_opt<8, true>(
    const hip_attn::SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool, bool);
template __global__ void k_flash_attn_solospec_wmma_gqa3_tq_opt<16, false>(
    const hip_attn::SoloSpecAttnRowDesc*, int32_t, const float*, const int32_t*, int32_t,
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const float*, const float*, const float*, float*, float*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool, bool);

template __global__ void k_vellum_moe_w13_iq3s_soa_fdot2_opt<4>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, const uint32_t*, float*, int32_t, int32_t, float, float);
template __global__ void k_vellum_moe_w13_iq3s_soa_fdot2_opt<8>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, const uint32_t*, float*, int32_t, int32_t, float, float);
template __global__ void k_vellum_moe_w13_iq2s_soa_fdot2_opt<4>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, const uint64_t*, float*, int32_t, int32_t, float, float);
template __global__ void k_vellum_moe_w13_iq2s_soa_fdot2_opt<8>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const int32_t*, const uint64_t*, float*, int32_t, int32_t, float, float);
template __global__ void k_vellum_moe_w2_iq3s_soa_fdot2_opt<4>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint32_t*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_moe_w2_iq3s_soa_fdot2_opt<8>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint32_t*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_moe_w2_iq2s_soa_fdot2_opt<4>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint64_t*, float*, int32_t, int32_t, int32_t);
template __global__ void k_vellum_moe_w2_iq2s_soa_fdot2_opt<8>(
    const uint8_t*, size_t, const float*, const hip_gemm_moe::ExpertTileTicket*,
    const int32_t*, const uint64_t*, float*, int32_t, int32_t, int32_t);

template __global__ void k_engine_fused_router_gemv_top8_tickets<0>(
    const void*, const float*, const float*, int32_t, int32_t, int32_t, int32_t, int32_t,
    float, int32_t*, float*, int32_t*, int32_t*, int32_t*,
    hip_gemm_moe::ExpertTileTicket*, int32_t*, int32_t*);
template __global__ void k_engine_fused_router_gemv_top8_tickets<1>(
    const void*, const float*, const float*, int32_t, int32_t, int32_t, int32_t, int32_t,
    float, int32_t*, float*, int32_t*, int32_t*, int32_t*,
    hip_gemm_moe::ExpertTileTicket*, int32_t*, int32_t*);
template __global__ void k_engine_fused_router_gemv_top8_tickets<2>(
    const void*, const float*, const float*, int32_t, int32_t, int32_t, int32_t, int32_t,
    float, int32_t*, float*, int32_t*, int32_t*, int32_t*,
    hip_gemm_moe::ExpertTileTicket*, int32_t*, int32_t*);

template __global__ void k_engine_fused_router_gemv_solospec_shared<0>(
    const void*, const float*, const float*, const hip_ops::ShortConvSpanDesc*,
    int32_t, int32_t, int32_t, int32_t, int32_t, float, float, int32_t, int32_t,
    int32_t*, float*, int32_t*, int32_t*, int32_t*,
    hip_gemm_moe::ExpertTileTicket*, int32_t*, int32_t*);
template __global__ void k_engine_fused_router_gemv_solospec_shared<1>(
    const void*, const float*, const float*, const hip_ops::ShortConvSpanDesc*,
    int32_t, int32_t, int32_t, int32_t, int32_t, float, float, int32_t, int32_t,
    int32_t*, float*, int32_t*, int32_t*, int32_t*,
    hip_gemm_moe::ExpertTileTicket*, int32_t*, int32_t*);
template __global__ void k_engine_fused_router_gemv_solospec_shared<2>(
    const void*, const float*, const float*, const hip_ops::ShortConvSpanDesc*,
    int32_t, int32_t, int32_t, int32_t, int32_t, float, float, int32_t, int32_t,
    int32_t*, float*, int32_t*, int32_t*, int32_t*,
    hip_gemm_moe::ExpertTileTicket*, int32_t*, int32_t*);

}  // namespace kps::keel::decode_opt::hip_kernels

namespace kps::keel::midbatch_opt::hip_kernels {

template __global__ void k_midbatch_commit_slots_kv_tq<4>(
    MidbatchCommitPtTable, int32_t, int32_t,
    uint8_t* __restrict__, uint8_t* __restrict__,
    uint16_t* __restrict__, uint16_t* __restrict__,
    MidbatchCommitBatch, int32_t, int32_t);
template __global__ void k_midbatch_commit_slots_kv_tq<8>(
    MidbatchCommitPtTable, int32_t, int32_t,
    uint8_t* __restrict__, uint8_t* __restrict__,
    uint16_t* __restrict__, uint16_t* __restrict__,
    MidbatchCommitBatch, int32_t, int32_t);

template __global__ void k_midbatch_msggate_qkv_msg_add_wmma<16>(
    MidbatchMsgGateQkvSlabs, int32_t, int32_t, int32_t, float);
template __global__ void k_midbatch_msggate_qkv_msg_add_wmma<32>(
    MidbatchMsgGateQkvSlabs, int32_t, int32_t, int32_t, float);

template __global__ void k_midbatch_msggate_qkv_norm_down_wmma<16>(
    MidbatchMsgGateQkvSlabs, int32_t, int32_t, int32_t, int32_t, float);
template __global__ void k_midbatch_msggate_qkv_norm_down_wmma<32>(
    MidbatchMsgGateQkvSlabs, int32_t, int32_t, int32_t, int32_t, float);

template __global__ void k_midbatch_msggate_qkv_norm_down_splitk_wmma<16>(
    MidbatchMsgGateQkvSlabs, float* __restrict__, int32_t, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_midbatch_msggate_qkv_norm_down_splitk_wmma<32>(
    MidbatchMsgGateQkvSlabs, float* __restrict__, int32_t, int32_t, int32_t, int32_t, int32_t);

template __global__ void k_midbatch_msggate_qkv_up_combine_bf16_wmma<16>(
    MidbatchMsgGateUpSlabs, int32_t, int32_t, int32_t, int32_t);
template __global__ void k_midbatch_msggate_qkv_up_combine_bf16_wmma<32>(
    MidbatchMsgGateUpSlabs, int32_t, int32_t, int32_t, int32_t);

template __global__ void k_midbatch_bf16_wmma_32x64_fused6<false>(
    hip_gemm_moe::hip_kernels::FusedGemvSlabs6, const void* __restrict__,
    const float* __restrict__, int32_t, int32_t, int32_t);
template __global__ void k_midbatch_bf16_wmma_32x64_fused6<true>(
    hip_gemm_moe::hip_kernels::FusedGemvSlabs6, const void* __restrict__,
    const float* __restrict__, int32_t, int32_t, int32_t);

template __global__ void k_midbatch_q8_0_wmma_32x64_fused6<false>(
    hip_gemm_moe::hip_kernels::FusedQ8Slabs6, const void* __restrict__,
    const float* __restrict__, int32_t, int32_t, int32_t);
template __global__ void k_midbatch_q8_0_wmma_32x64_fused6<true>(
    hip_gemm_moe::hip_kernels::FusedQ8Slabs6, const void* __restrict__,
    const float* __restrict__, int32_t, int32_t, int32_t);

template __global__ void k_midbatch_gemv_1row_wg_mr32<false, false>(
    const void* __restrict__, const void* __restrict__, const float* __restrict__,
    float* __restrict__, int32_t, int32_t, int32_t);
template __global__ void k_midbatch_gemv_1row_wg_mr32<false, true>(
    const void* __restrict__, const void* __restrict__, const float* __restrict__,
    float* __restrict__, int32_t, int32_t, int32_t);
template __global__ void k_midbatch_gemv_1row_wg_mr32<true, false>(
    const void* __restrict__, const void* __restrict__, const float* __restrict__,
    float* __restrict__, int32_t, int32_t, int32_t);
template __global__ void k_midbatch_gemv_1row_wg_mr32<true, true>(
    const void* __restrict__, const void* __restrict__, const float* __restrict__,
    float* __restrict__, int32_t, int32_t, int32_t);

template __global__ void k_midbatch_moe_w13_soa_wmma_bf16<
    static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS), 16>(
    const uint8_t* __restrict__, size_t, const uint16_t* __restrict__,
    const hip_gemm_moe::ExpertTileTicket* __restrict__, const int32_t* __restrict__,
    const uint64_t* __restrict__, const uint32_t* __restrict__, uint16_t* __restrict__,
    int32_t, int32_t, float, float);
template __global__ void k_midbatch_moe_w13_soa_wmma_bf16<
    static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS), 32>(
    const uint8_t* __restrict__, size_t, const uint16_t* __restrict__,
    const hip_gemm_moe::ExpertTileTicket* __restrict__, const int32_t* __restrict__,
    const uint64_t* __restrict__, const uint32_t* __restrict__, uint16_t* __restrict__,
    int32_t, int32_t, float, float);
template __global__ void k_midbatch_moe_w13_soa_wmma_bf16<
    static_cast<uint32_t>(VellumQuantFormat::IQ3_S), 16>(
    const uint8_t* __restrict__, size_t, const uint16_t* __restrict__,
    const hip_gemm_moe::ExpertTileTicket* __restrict__, const int32_t* __restrict__,
    const uint64_t* __restrict__, const uint32_t* __restrict__, uint16_t* __restrict__,
    int32_t, int32_t, float, float);
template __global__ void k_midbatch_moe_w13_soa_wmma_bf16<
    static_cast<uint32_t>(VellumQuantFormat::IQ3_S), 32>(
    const uint8_t* __restrict__, size_t, const uint16_t* __restrict__,
    const hip_gemm_moe::ExpertTileTicket* __restrict__, const int32_t* __restrict__,
    const uint64_t* __restrict__, const uint32_t* __restrict__, uint16_t* __restrict__,
    int32_t, int32_t, float, float);
template __global__ void k_midbatch_moe_w13_soa_wmma_bf16<
    static_cast<uint32_t>(VellumQuantFormat::IQ2_S), 16>(
    const uint8_t* __restrict__, size_t, const uint16_t* __restrict__,
    const hip_gemm_moe::ExpertTileTicket* __restrict__, const int32_t* __restrict__,
    const uint64_t* __restrict__, const uint32_t* __restrict__, uint16_t* __restrict__,
    int32_t, int32_t, float, float);
template __global__ void k_midbatch_moe_w13_soa_wmma_bf16<
    static_cast<uint32_t>(VellumQuantFormat::IQ2_S), 32>(
    const uint8_t* __restrict__, size_t, const uint16_t* __restrict__,
    const hip_gemm_moe::ExpertTileTicket* __restrict__, const int32_t* __restrict__,
    const uint64_t* __restrict__, const uint32_t* __restrict__, uint16_t* __restrict__,
    int32_t, int32_t, float, float);

template __global__ void k_midbatch_moe_w2_soa_wmma_bf16<
    static_cast<uint32_t>(VellumQuantFormat::IQ3_S), 16>(
    const uint8_t* __restrict__, size_t, const uint16_t* __restrict__,
    const hip_gemm_moe::ExpertTileTicket* __restrict__, const int32_t* __restrict__,
    const uint64_t* __restrict__, const uint32_t* __restrict__, uint16_t* __restrict__,
    int32_t, int32_t, int32_t);
template __global__ void k_midbatch_moe_w2_soa_wmma_bf16<
    static_cast<uint32_t>(VellumQuantFormat::IQ3_S), 32>(
    const uint8_t* __restrict__, size_t, const uint16_t* __restrict__,
    const hip_gemm_moe::ExpertTileTicket* __restrict__, const int32_t* __restrict__,
    const uint64_t* __restrict__, const uint32_t* __restrict__, uint16_t* __restrict__,
    int32_t, int32_t, int32_t);
template __global__ void k_midbatch_moe_w2_soa_wmma_bf16<
    static_cast<uint32_t>(VellumQuantFormat::IQ2_S), 16>(
    const uint8_t* __restrict__, size_t, const uint16_t* __restrict__,
    const hip_gemm_moe::ExpertTileTicket* __restrict__, const int32_t* __restrict__,
    const uint64_t* __restrict__, const uint32_t* __restrict__, uint16_t* __restrict__,
    int32_t, int32_t, int32_t);
template __global__ void k_midbatch_moe_w2_soa_wmma_bf16<
    static_cast<uint32_t>(VellumQuantFormat::IQ2_S), 32>(
    const uint8_t* __restrict__, size_t, const uint16_t* __restrict__,
    const hip_gemm_moe::ExpertTileTicket* __restrict__, const int32_t* __restrict__,
    const uint64_t* __restrict__, const uint32_t* __restrict__, uint16_t* __restrict__,
    int32_t, int32_t, int32_t);

}  // namespace kps::keel::midbatch_opt::hip_kernels
