// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Optional second cubin with faster kernels for FITQ2 Muse Glimmer 1.5 with DFlash-2 on RTX 40 (sm_89), for steps of 16 to 64 rows.
// The engine looks for these kernels by name and keeps its own kernel for everything that is missing here. Build:
//   nvcc -cubin -arch=sm_89 -std=c++20 -O3 --use_fast_math --expt-relaxed-constexpr -Ikeel/include \
//     keel/src/catalyst_muse_fast_ext.cu -o muse_fast_sm89.cubin
// and pass it after the main cubin: --cubin muse_sm89.cubin,muse_fast_sm89.cubin
// "_dsN" at the end of a name: the kernel takes N KB of dynamic shared memory; the engine reads N from the name.
#include "kps/keel/gpu_compat.hpp"
// Only the helpers of these headers are wanted, not their kernels, which the main cubin already holds.
#pragma push_macro("__global__")
#pragma push_macro("__launch_bounds__")
#undef __global__
#undef __launch_bounds__
#define __global__ __device__
#define __launch_bounds__(...)
#include "kps/keel/muse_aql_kernels.hpp"
#include "kps/keel/muse_exl3_kernels.hpp"
#include "kps/keel/muse_fitq2_kernels.hpp"
#include "kps/keel/muse_solospec_verify_kernel.hpp"
#pragma pop_macro("__launch_bounds__")
#pragma pop_macro("__global__")
#include "kps/keel/fast/split_sums.hpp"
using namespace kps::keel::muse_kernels;

// N KB of dynamic shared memory as a T.
template <class T, int B>
__device__ __forceinline__ T& dyn_shared() {
  static_assert(sizeof(T) <= B * 1024);
  extern __shared__ __align__(128) char raw[];
  return *reinterpret_cast<T*>(raw);
}

// ---- Trellis products in 128-column pieces: gate + up, down, and small matrices
#include "kps/keel/fast/gate_up.hpp"
#include "kps/keel/fast/down.hpp"
#define ARG_GU                                                                                                                      \
  const uint32_t *tg, const float *sg, const uint32_t *tu, const float *su, const int8_t *xq, const float2 *xd, const uint8_t *suh, \
      int8_t *oq, float2 *od, int32_t M, int32_t H, int32_t K, float *p, uint32_t *d
#define ARG_MM                                                                                                                   \
  const uint32_t *t, const float *s, const int8_t *xq, const float2 *xd, float *y, int32_t M, int32_t N, int32_t K, int32_t off, \
      int32_t st, int32_t add, float *p, uint32_t *d
extern "C" __global__ void __launch_bounds__(256, 1) k_fast_t3p5_gu_rows_ds64(ARG_GU) {
  fitq2_mlp_gu_rows8<3, 2>(dyn_shared<R8Shared<3, 2>, 64>(), tg, sg, tu, su, xq, xd, suh, oq, od, M, H, K, p, d);
}
extern "C" __global__ void __launch_bounds__(256, 1) k_fast_t3p5_gu_rows32_ds64(ARG_GU) {
  fitq2_mlp_gu_rows8<3, 2, 4>(dyn_shared<R8Shared<3, 2>, 64>(), tg, sg, tu, su, xq, xd, suh, oq, od, M, H, K, p, d);
}
extern "C" __global__ void __launch_bounds__(256, 1) k_fast_t3_gu_rows_ds64(ARG_GU) {
  fitq2_mlp_gu_rows8<2, 2>(dyn_shared<R8Shared<2, 2>, 64>(), tg, sg, tu, su, xq, xd, suh, oq, od, M, H, K, p, d);
}
extern "C" __global__ void __launch_bounds__(256, 1) k_fast_t3_gu_rows32_ds64(ARG_GU) {
  fitq2_mlp_gu_rows8<2, 2, 4>(dyn_shared<R8Shared<2, 2>, 64>(), tg, sg, tu, su, xq, xd, suh, oq, od, M, H, K, p, d);
}
extern "C" __global__ void __launch_bounds__(256, 1) k_fast_t3_gu_rows16_ds64(ARG_GU) {
  fitq2_mlp_gu_rows8<2, 2, 2>(dyn_shared<R8Shared<2, 2>, 64>(), tg, sg, tu, su, xq, xd, suh, oq, od, M, H, K, p, d);
}
extern "C" __global__ void __launch_bounds__(256, 1) k_fast_t3p5_mm_line_ds53(ARG_MM) {
  fitq2_mm_line<8, 3>(dyn_shared<LineShared<8, 3>, 53>(), t, s, xq, xd, y, M, N, K, off, st, p, d);
}
extern "C" __global__ void __launch_bounds__(256, 1) k_fast_t3p5_mm_line_open_ds53(ARG_MM) {
  fitq2_mm_line<8, 3, true>(dyn_shared<LineShared<8, 3>, 53>(), t, s, xq, xd, y, M, N, K, off, st, p, d);
}
extern "C" __global__ void __launch_bounds__(256, 1) k_fast_t3p5_mm_line32_open_ds53(ARG_MM) {
  fitq2_mm_line<8, 3, true, 32>(dyn_shared<LineShared<8, 3>, 53>(), t, s, xq, xd, y, M, N, K, off, st, p, d);
}
extern "C" __global__ void __launch_bounds__(128, 4) k_fast_t3p5_mm_m64(ARG_MM) {
  __shared__ Fitq2Shared<4, 4> sm;
  fitq2_mm_fast<3, 4, 4>(sm, t, s, xq, xd, y, M, N, K, off, st, add, blockIdx.x, 0, p, d, gridDim.z, blockIdx.z);
}
extern "C" __global__ void __launch_bounds__(128, 4) k_fast_t3p5_mm_m32(ARG_MM) {
  __shared__ Fitq2Shared<2, 4> sm;
  fitq2_mm_fast<3, 2, 4>(sm, t, s, xq, xd, y, M, N, K, off, st, add, blockIdx.x, 0, p, d, gridDim.z, blockIdx.z);
}
extern "C" __global__ void __launch_bounds__(128, 3) k_fast_t3_mm_m64(ARG_MM) {
  __shared__ Fitq2Shared<4, 4> sm;
  fitq2_mm_fast<2, 4, 4>(sm, t, s, xq, xd, y, M, N, K, off, st, add, blockIdx.x, 0, p, d, gridDim.z, blockIdx.z);
}
extern "C" __global__ void __launch_bounds__(128, 3) k_fast_t3_mm_m32(ARG_MM) {
  __shared__ Fitq2Shared<2, 4> sm;
  fitq2_mm_fast<2, 2, 4>(sm, t, s, xq, xd, y, M, N, K, off, st, add, blockIdx.x, 0, p, d, gridDim.z, blockIdx.z);
}

// ---- INT8 output projection, and q + gate + k + v of one layer in one launch
#include "kps/keel/fast/q8.hpp"
#include "kps/keel/fast/qgkv.hpp"
#define ARG_Q8                                                                                                                    \
  const uint8_t *w, const uint16_t *wd, int32_t ws, const int8_t *xq, const float *xd, float *y, int32_t M, int32_t N, int32_t K, \
      int32_t off, int32_t st, float *p, uint32_t *d
#define ARG_QGKV                                                                                                                  \
  const uint32_t *t0, const float *s0, const uint32_t *t1, const float *s1, const int8_t *xq, const float2 *xd, const uint8_t *w, \
      const uint16_t *wd, int32_t ws, const int8_t *x8, const float *x8d, float *y, int32_t M, int32_t N0, int32_t N1, int32_t K, \
      int32_t st, float *p, uint32_t *d
extern "C" __global__ void __launch_bounds__(256, 1) k_fast_q8_line_ds70(ARG_Q8) {
  q8_mm_line<64, 2>(dyn_shared<Q8LineShared<64, 2>, 70>(), w, wd, ws, xq, xd, y, M, N, K, off, st, p, d);
}
extern "C" __global__ void __launch_bounds__(256, 1) k_fast_q8_line_open_ds70(ARG_Q8) {
  q8_mm_line<64, 2, true>(dyn_shared<Q8LineShared<64, 2>, 70>(), w, wd, ws, xq, xd, y, M, N, K, off, st, p, d);
}
extern "C" __global__ void __launch_bounds__(256, 1) k_fast_q8_line32_open_ds70(ARG_Q8) {
  q8_mm_line<64, 2, true, 32>(dyn_shared<Q8LineShared<64, 2>, 70>(), w, wd, ws, xq, xd, y, M, N, K, off, st, p, d);
}
extern "C" __global__ void __launch_bounds__(256, 1) k_fast_qgkv_two_ds69(ARG_QGKV) {
  fitq2_qgkv2<2>(dyn_shared<Qgkv2Shared<2>, 69>(), t0, s0, t1, s1, xq, xd, w, wd, ws, x8, x8d, y, M, N0, N1, K, st, p, d);
}
extern "C" __global__ void __launch_bounds__(256, 1) k_fast_qgkv_two32_ds69(ARG_QGKV) {
  fitq2_qgkv2<2, 32>(dyn_shared<Qgkv2Shared<2>, 69>(), t0, s0, t1, s1, xq, xd, w, wd, ws, x8, x8d, y, M, N0, N1, K, st, p, d);
}

// ---- Residual, norm and input preparation between two products
#include "kps/keel/fast/norm.hpp"
extern "C" __global__ void __launch_bounds__(832, 1)
    k_fast_norm(float* res, const float* delta, const float* post_w, const float* pre_w, const uint8_t* suh, float* f32, int8_t* qs,
                float* qd, int8_t* fq, float2* fds, float* tap, uint16_t* tap16, int32_t ts, int32_t M, int32_t D, float pe, float re,
                int32_t c, const float* more, int32_t p_cols, int32_t p_steps) {
  norm_two(res, delta, post_w, pre_w, suh, f32, qs, qd, fq, fds, tap, tap16, ts, M, D, pe, re, c, more, p_cols, p_steps);
}

// ---- Tree attention in three launches
#include "kps/keel/fast/draft_attn.hpp"
#include "kps/keel/fast/tree_attn.hpp"
#define ARG_PREP                                                                                                                          \
  float *q, uint8_t *k1, uint8_t *v1, const uint64_t *ks, const uint64_t *vs, const int32_t *rope, const int32_t *kvp, const int32_t *bp, \
      int32_t pos0, int32_t M, int32_t nh, int32_t nkv, int32_t ring, int32_t vrb, float theta, float eps, float qsc, int32_t salt
#define ARG_TILES                                                                                                                         \
  const float *q, const void *k1, const void *v1, const uint64_t *ks, const uint64_t *vs, const int32_t *rope, const int32_t *bp,         \
      const uint64_t *mask, const int32_t *rbp, const int32_t *rto, const int32_t *rtl, const int32_t *nsp, float *o, float *m, float *l, \
      int32_t pos0, int32_t M, int32_t nh, int32_t nkv, int32_t win, int32_t ring, int32_t vrb, int32_t ns, int32_t bidir,                \
      const void *next, int32_t next_bytes
#define TILES_AHEAD                                                                                                                  \
  if (threadIdx.x >= 256) {                                                                                                          \
    read_ahead(next, next_bytes, blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z), gridDim.x * gridDim.y * gridDim.z); \
    return;                                                                                                                          \
  }
#define ARG_MERGE                                                                                                                        \
  const float *q, const float *o, const float *m, const float *l, int8_t *qs, float *qd, int32_t M, int32_t nh, int32_t nkv, int32_t ns, \
      int32_t salt
extern "C" __global__ void __launch_bounds__(320) k_fast_attn_prep_f16(ARG_PREP) {
  __shared__ AttnPrepShared sh;
  attn_prep<false>(sh, q, q, k1, v1, ks, vs, rope, kvp, bp, pos0, M, nh, nkv, ring, vrb, theta, eps, qsc, salt);
}
extern "C" __global__ void __launch_bounds__(320) k_fast_attn_prep_tq8k(ARG_PREP) {
  __shared__ AttnPrepShared sh;
  attn_prep<true>(sh, q, q, k1, v1, ks, vs, rope, kvp, bp, pos0, M, nh, nkv, ring, vrb, theta, eps, qsc, salt);
}
extern "C" __global__ void __launch_bounds__(288, 1) k_fast_attn_tiles_f16_ds65(ARG_TILES) {
  TILES_AHEAD extern __shared__ __align__(128) char raw[];
  static_assert(sizeof(AttnSkewShared<false, 4>) <= 65 * 1024);
  attn_tiles8<false, 4, 8>(*reinterpret_cast<AttnSkewShared<false, 4>*>(raw), q, ks, vs, k1, v1, rope, bp, mask, rbp, rto, rtl, nsp, o, m,
                           l, pos0, M, nh, nkv, win, ring, vrb, ns, bidir, 0);
}
extern "C" __global__ void __launch_bounds__(288, 1) k_fast_attn_tiles_tq8k(ARG_TILES) {
  TILES_AHEAD __shared__ AttnSkewShared<true, 4> sh;
  attn_tiles8<true, 4, 4>(sh, q, ks, vs, k1, v1, rope, bp, mask, rbp, rto, rtl, nsp, o, m, l, pos0, M, nh, nkv, win, ring, vrb, ns, bidir,
                          0);
}
extern "C" __global__ void __launch_bounds__(128) k_fast_attn_merge_f16(ARG_MERGE) {
  __shared__ AttnMergeShared sh;
  attn_merge<false>(sh, q, o, m, l, AttnOut{nullptr, nullptr, nullptr, qs, qd}, M, nh, nkv, ns, salt);
}
extern "C" __global__ void __launch_bounds__(128) k_fast_attn_merge_tq8k(ARG_MERGE) {
  __shared__ AttnMergeShared sh;
  attn_merge<true>(sh, q, o, m, l, AttnOut{nullptr, nullptr, nullptr, qs, qd}, M, nh, nkv, ns, salt);
}

// ---- Word shortlist, top k, tree walk and cache compaction
#include "kps/keel/fast/shortlist.hpp"
#include "kps/keel/fast/step.hpp"
#include "kps/keel/fast/tree_walk.hpp"
#define ARG_LM \
  const uint4 *pk, const uint16_t *rs, int32_t nblk, const int8_t *q, const float *s, float *y, int32_t M, int32_t V, float *p, uint32_t *d
extern "C" __global__ void __launch_bounds__(256) k_fast_lm_x8(const uint16_t* x, int8_t* q, float* s, int32_t M, int32_t K) {
  lm_x8(x, q, s, M, K);
}
extern "C" __global__ void __launch_bounds__(256, 1) k_fast_lm4_m64_ds49(ARG_LM) {
  lm4_score<8, 3>(dyn_shared<Lm4Shared<8, 3>, 49>(), pk, rs, nblk, q, s, y, M, V, p, d);
}
extern "C" __global__ void __launch_bounds__(256, 1) k_fast_lm4_m32(ARG_LM) {
  __shared__ Lm4Shared<4, 2> sm;
  lm4_score<4, 2>(sm, pk, rs, nblk, q, s, y, M, V, p, d);
}
extern "C" __global__ void __launch_bounds__(256, 1) k_fast_lm4_m16(ARG_LM) {
  __shared__ Lm4Shared<2, 2> sm;
  lm4_score<2, 2>(sm, pk, rs, nblk, q, s, y, M, V, p, d);
}
extern "C" __global__ void __launch_bounds__(1024, 1)
    k_fast_topk(const float* s, const int32_t*, const int32_t* f, const int32_t* nf, int32_t nfs, int32_t* o, int32_t* oc, float* om,
                int32_t M, int32_t N, int32_t K, int32_t st, int32_t V) {
  topk_fast(s, f, nf, nfs, o, oc, om, M, N, K, st, V);
}
extern "C" __global__ void __launch_bounds__(128)
    k_fast_kv_compact(const uint64_t* k, const uint64_t* v, const int32_t* caps, const int32_t* paths, const int32_t* keeps, int32_t ps,
                      int32_t nl, int32_t n4, int32_t n8, int32_t r4, int32_t r8, int32_t rf, CompactBases b) {
  compact_fast(k, v, caps, paths, keeps, ps, nl, n4, n8, r4, r8, rf, b);
}

// ---- Drafter
#include "kps/keel/fast/bf16_rows.hpp"
#include "kps/keel/fast/draft_many.hpp"
#include "kps/keel/fast/draft_ctx.hpp"
#include "kps/keel/fast/draft_step.hpp"
#include "kps/keel/fast/tree_build.hpp"
#define ARG_MANY                                                                                                                      \
  ManyMats mm, const int8_t *xq, const float2 *xd, uint64_t qs, uint64_t ds, int32_t M, int32_t K, int32_t n, int32_t g0, int32_t c0, \
      int32_t g1, int32_t c1, float *p, uint32_t *d
extern "C" __global__ void __launch_bounds__(256, 1) k_fast_many_m64_ds53(ARG_MANY) {
  fitq2_mm_many<4, 3>(dyn_shared<LineShared<8, 3>, 53>(), mm, xq, xd, qs, ds, ManyShape{M, K, n, g0, c0, g1, c1}, p, d);
}
extern "C" __global__ void __launch_bounds__(256, 1) k_fast_many_m32_ds53(ARG_MANY) {
  fitq2_mm_many<2, 3>(dyn_shared<LineShared<8, 3>, 53>(), mm, xq, xd, qs, ds, ManyShape{M, K, n, g0, c0, g1, c1}, p, d);
}
extern "C" __global__ void __launch_bounds__(128, 2)
    k_fast_dflash_attn(const float* q, const uint64_t* ks, const uint64_t* vs, const int32_t* cl, const uint16_t* bk, const uint16_t* bv,
                       float* o, uint16_t* of, int32_t B, int32_t nh, int32_t nkv, int32_t, int32_t win, int32_t ring, int32_t rb, float* p,
                       uint32_t* d) {
  dflash_attn_fast(q, ks, vs, cl, bk, bv, o, of, B, nh, nkv, win, ring, rb, p, d);
}
extern "C" __global__ void __launch_bounds__(832, 1)
    k_fast_df_step(const float* x, const float* base, const float* dyn, float* res, const float* w, float* out, const uint8_t* s0,
                   int8_t* q0, float2* d0, const uint8_t* s1, int8_t* q1, float2* d1, const uint8_t* s2, int8_t* q2, float2* d2, int32_t M,
                   int32_t B, int32_t D, int32_t group, int32_t side, float eps) {
  df_step(DfStepArgs{x, base, dyn, res, w, out, {{s0, q0, d0}, {s1, q1, d1}, {s2, q2, d2}}, M, B, D, group, side, eps});
}
extern "C" __global__ void __launch_bounds__(256)
    k_fast_df_ctx_taps(const float* x, const int32_t* paths, CtxRows at, const uint8_t* suh, int8_t* q, float2* ds, int32_t step,
                       int32_t rows, int32_t M, int32_t K) {
  df_ctx_taps(x, paths, step, rows, at, suh, q, ds, M, K);
}
extern "C" __global__ void __launch_bounds__(832, 1)
    k_fast_df_ctx_norm(const float* x, const float* w, CtxSigns s, int8_t* q, float2* ds, uint64_t qs, uint64_t dss, int32_t M, int32_t D,
                       int32_t n, float eps) {
  df_ctx_norm(x, w, s, q, ds, qs, dss, M, D, n, eps);
}
extern "C" __global__ void __launch_bounds__(32)
    k_fast_df_ctx_store(const float* kv, CtxNorms nw, CtxDst dst, CtxRows at, CtxPos pos, uint64_t lb, int32_t M, int32_t nh, int32_t ring,
                        int32_t rb, float theta, float eps) {
  df_ctx_store(kv, nw, dst, at, pos, lb, M, nh, ring, rb, theta, eps);
}
extern "C" __global__ void __launch_bounds__(32)
    k_fast_df_draft_norm(float* q, const float* k, const float* v, const float* qw, const float* kw, uint16_t* kd, uint16_t* vd,
                         const int32_t* pb, int32_t pos0, int32_t B, int32_t M, int32_t nq, int32_t nk, float theta, float eps) {
  df_draft_norm(q, k, v, qw, kw, kd, vd, pb, pos0, B, M, nq, nk, theta, eps);
}
extern "C" __global__ void __launch_bounds__(256, 1)
    k_fast_tree_edges(const kps::keel::muse_tree::MuseDFlash2TreeBuildArgs* args, float* lp) {
  tree_edges(args, lp);
}
extern "C" __global__ void __launch_bounds__(256, 1)
    k_fast_tree_pick_ds60(const kps::keel::muse_tree::MuseDFlash2TreeBuildArgs* args, const float* lp) {
  tree_pick(dyn_shared<TreePickShared, 60>(), args, lp);
}
extern "C" __global__ void __launch_bounds__(256, 1)
    k_fast_dedup(const int32_t* in, int32_t n, int32_t vocab, int32_t cap, int32_t* out, int32_t* out_n) {
  dedup_fast(in, n, vocab, cap, out, out_n);
}

// ---- Controls of the looped layers
#include "kps/keel/fast/loop_ctrl.hpp"
extern "C" __global__ void __launch_bounds__(128, 2)
    k_fast_loop_down(const float* x, const float* msg, const float* down, float* part, float* ss, int32_t M, int32_t D) {
  __shared__ LoopDownShared sm;
  loop_down(sm, x, msg, down, part, ss, M, D);
}
extern "C" __global__ void __launch_bounds__(64)
    k_fast_loop_down_sum(const float* part, const float* ss, float* z, int32_t pieces, int32_t D, float eps) {
  loop_down_sum(part, ss, z, pieces, D, eps);
}
extern "C" __global__ void __launch_bounds__(128, 1) k_fast_loop_apply(const float* x, const float* msg, const float* z, const float* gain,
                                                                       const float* forget, float* out, int32_t M, int32_t D) {
  __shared__ LoopApplyShared sm;
  loop_apply(sm, x, msg, z, gain, forget, out, M, D);
}
