// SPDX-License-Identifier: Apache-2.0
// Host ASan+UBSan end-to-end tests for concrete `kps::keel::VellumHipEngine`.
//
// Instantiates a tiny synthetic Inkling-2-Mini (SWA + Global visits, ShortConv4,
// RelPos, Sink, Gate, Mix-a IQ3_S/IQ2_S padded-down MoE) + DSpark Block-8 model
// inside `VellumHipEngine` and verifies:
//   1. Solo prefill + decode vs unified multi-owner mixed frame (2x3 verify + 2x128 prefill)
//      proving exact numerical parity (`max_abs < 1e-5`) and bitwise-zero partial rollback!
//   2. Batched `dspark_draft_many(K=3)` vs 3 independent solo `dspark_draft_one` calls
//      proving bitwise-identical draft proposals & slot-invariant graph cache reuse!
//   3. Monotonic 64-bit `scope_id` LRU fenced slot wipe (rejecting 0 / non-monotonic scope,
//      zeroing KV + ShortConv + DSpark state cleanly with zero cross-slot contamination).

#include "kps/keel/vellum_hip_engine.hpp"
#include "kps/keel/vellum_midbatch_opt.hpp"
#include "kps/keel/vellum_qkv_ctrl_opt.hpp"

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#if defined(ANNUL_HAS_CATALYST_AQL)
namespace kps::keel {
// Compare only committed rows. Physical pages need not match between slots.
struct InkwellStateComparison {
  static void compare(VellumHipEngine& e, int pos, int keep) {
    std::string err;
    if (!e.synchronize(err)) throw std::runtime_error(err);
    const auto& kv = e.dev_kv_;
    const size_t page = e.opts_.kv_page_tokens;
    const size_t heads = e.arch_.n_kv_heads;
    const size_t dim = heads * e.arch_.head_dim;
    if (e.arch_.head_dim != 128 || e.opts_.global_kv_quant != tq_kv::VellumKvQuantMode::TQ4)
      throw std::runtime_error("expected TQ4/128");
    int mismatches = 0;
    for (const auto& v : e.visits_) {
      auto diff = [&](const char* name, const hip_arena::UmaSlice& s,
                      size_t a, size_t b, size_t bytes, int row) {
        if (!s.valid || !s.host_ptr || bytes > s.bytes ||
            std::max(a, b) > s.bytes - bytes) throw std::runtime_error("invalid state slice");
        const auto* data = static_cast<const uint8_t*>(s.host_ptr);
        if (!std::memcmp(data + a, data + b, bytes)) return;
        size_t first = bytes, count = 0;
        for (size_t i = 0; i < bytes; ++i) if (data[a+i] != data[b+i]) {
          first = std::min(first, i);
          ++count;
        }
        std::printf("state pos=%d visit=%d row=%d plane=%s first_byte=%zu changed=%zu/%zu\n",
                    pos, v.visit_idx, row, name, first, count, bytes);
        ++mismatches;
      };
      auto history = [&](const char* name, const hip_arena::UmaSlice& s, size_t channels) {
        const size_t bytes = 3 * channels * sizeof(uint16_t);
        diff(name, s, v.visit_idx * bytes, (e.arch_.n_visits + v.visit_idx) * bytes, bytes, -1);
      };
      history("convK", kv.sconv_k_live, dim);
      history("convV", kv.sconv_v_live, dim);
      for (int i = 0; i < keep; ++i) {
        auto row = [&](int slot) {
          const auto p = v.is_swa
              ? e.kv_mgr_->swa_physical_page(slot, v.pool_visit_idx, pos+i)
              : e.kv_mgr_->global_physical_page(slot, v.pool_visit_idx, pos+i);
          if (p < 0) throw std::runtime_error("unmapped committed row");
          return size_t(p) * page + (pos+i) % page;
        };
        const auto a = row(0), b = row(1);
        auto plane = [&](const char* name, const hip_arena::UmaSlice& s, size_t bytes) {
          diff(name, s, a * bytes, b * bytes, bytes, i);
        };
        if (v.is_swa) {
          plane("swaK", kv.swa_pool_k, dim * 2);
          plane("swaV", kv.swa_pool_v, dim * 2);
        } else {
          plane("tqK", kv.glob_pool_k, heads * 64);
          plane("tqV", kv.glob_pool_v, heads * 64);
          plane("scaleK", kv.glob_scale_k, heads * 2);
          plane("scaleV", kv.glob_scale_v, heads * 2);
        }
      }
      history("convAttn", kv.sconv_pa_live, e.arch_.hidden);
      history("convFFN", kv.sconv_pf_live, e.arch_.hidden);
    }
    std::printf("state pos=%d keep=%d mismatches=%d\n", pos, keep, mismatches);
  }

  static void verify_live_hsaco_m1_m6_symbols(const char* hsaco_path) {
    VellumHipEngine eng;
    VellumHipInitOptions opts{};
    opts.catalyst_hsaco_path = hsaco_path;
    opts.max_slots = 1;
    opts.kv_page_tokens = 64;
    opts.swa_ring_tokens = 2048;
    std::string err;
    if (!eng.init(opts, err)) {
      std::fprintf(stderr, "skip live HSACO M1-M6 symbol check (%s)\n", err.c_str());
      return;
    }
    const auto& k = eng.k_;
    // M1/M2/M3/M4/M5/M6 representative kernel handles must all resolve cleanly.
    assert(k.attnres_rmsnorm_bf16_tq4_fwht128 != nullptr);
    assert(k.attnres_rmsnorm_bf16_3_tq4_fwht128 != nullptr);
    assert(k.attnres_msggate_qkv_shared_cur_wmma != nullptr);
    assert(k.attnres_msggate_norm_down_wmma_1 != nullptr);
    assert(k.attnres_msggate_norm_down_wmma_3 != nullptr);
    assert(k.msggate_apply_slabs_3_mbf_mr2 != nullptr);
    assert(k.flash_attn_swa_decode_wmma_gqa3_qhead_f16 != nullptr);
    assert(k.flash_attn_solospec_wmma_gqa3_tq4_opt != nullptr);
    assert(k.vellum_moe_w13_iq3s_soa_fdot2_opt_c4 != nullptr);
    assert(k.engine_fused_router_gemv_top8_tickets[0] != nullptr);
    assert(k.mb_commit_slots_kv_f16 != nullptr);
    assert(k.mb_commit_slots_kv_tq4 != nullptr);
    assert(k.mb_commit_slots_kv_tq8 != nullptr);
    assert(k.mb_commit_slots_sconv != nullptr);
    assert(k.mb_msggate_qkv_shared_cur_16 != nullptr);
    assert(k.mb_msggate_qkv_shared_cur_32 != nullptr);
    assert(k.mb_msggate_qkv_msg_add_16 != nullptr);
    assert(k.mb_msggate_qkv_msg_add_32 != nullptr);
    assert(k.mb_msggate_qkv_norm_down_16 != nullptr);
    assert(k.mb_msggate_qkv_norm_down_32 != nullptr);
    assert(k.mb_msggate_qkv_norm_down_splitk_16 != nullptr);
    assert(k.mb_msggate_qkv_norm_down_splitk_32 != nullptr);
    assert(k.mb_msggate_norm_down_splitk_reduce != nullptr);
    assert(k.mb_msggate_qkv_up_combine_16 != nullptr);
    assert(k.mb_msggate_qkv_up_combine_32 != nullptr);
    assert(k.mb_msggate_qkv_up_combine_swa_16 != nullptr);
    assert(k.mb_msggate_qkv_up_combine_swa_32 != nullptr);
    assert(k.mb_bf16_wmma_32x64_fused6_f32 != nullptr);
    assert(k.mb_bf16_wmma_32x64_fused6_bf16 != nullptr);
    assert(k.mb_q8_0_wmma_32x64_fused6_f32 != nullptr);
    assert(k.mb_q8_0_wmma_32x64_fused6_bf16 != nullptr);
    assert(k.mb_w_o_bf16_wmma_32x64_sconv != nullptr);
    assert(k.mb_w_o_q8_wmma_32x64_sconv != nullptr);
    assert(k.mb_router_top8_tickets_multi != nullptr);
    assert(k.mb_moe_w13_wmma16[0] != nullptr && k.mb_moe_w13_wmma16[1] != nullptr &&
           k.mb_moe_w13_wmma16[3] != nullptr);
    assert(k.mb_moe_w13_wmma32[0] != nullptr && k.mb_msggate_qkv_msg_add_32 != nullptr &&
           k.mb_moe_w13_wmma32[1] != nullptr && k.mb_moe_w13_wmma32[3] != nullptr);
    assert(k.mb_moe_w2_wmma16[0] != nullptr && k.mb_moe_w2_wmma16[1] != nullptr);
    assert(k.mb_moe_w2_wmma32[0] != nullptr && k.mb_moe_w2_wmma32[1] != nullptr);
    eng.shutdown();
  }
};
}  // namespace kps::keel
#endif

namespace {

using namespace kps::keel;
using namespace kps::keel::quant;

struct TinyVellumWorld {
  VellumSyntheticModelSpec model{};
  hip_dspark::DSparkWeightsView dspark{};

  // Owned storage for target model
  std::vector<uint16_t> token_embd;
  std::vector<float> token_embd_norm;
  std::vector<float> output_norm;
  std::vector<uint16_t> output_weight;
  struct LayerBufs {
    std::vector<float> attn_norm, rel_bias, sink_logits, k_conv, v_conv, post_attn_conv, ffn_norm,
        router_bias, post_ffn_conv;
    std::vector<uint16_t> w_q, w_k, w_v, w_gate, w_o, w_rel, w_router;
    std::vector<uint8_t> gu_exps, dn_exps;
  };
  std::array<LayerBufs, 2> lbufs{};

  // Owned storage for DSpark
  std::vector<float> mask_embed, ds_final_norm, ds_ctx_norm, ds_markov_bias;
  std::vector<uint16_t> ds_ctx_fc, ds_markov_in, ds_markov_h, ds_markov_out;
  struct DsLayerBufs {
    std::vector<uint16_t> w_qkv, w_o, w_gate, w_up, w_down;
    std::vector<float> attn_norm, ffn_norm, q_norm, k_norm;
  };
  std::array<DsLayerBufs, 3> ds_layers{};

  void build(uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    auto fill_bf16 = [&](std::vector<uint16_t>& v, size_t n, float sc = 1.0f) {
      v.resize(n);
      for (uint16_t& x : v) x = f32_to_bf16(dist(rng) * sc);
    };
    auto fill_f32 = [&](std::vector<float>& v, size_t n, float base, float sc) {
      v.resize(n);
      for (float& x : v) x = base + dist(rng) * sc;
    };

    // Tiny Inkling-2-Mini-shaped model:
    //   2 physical layers (L0 SWA, L1 Global) looped into 4 visits: {0, 1, 0, 1}.
    //   hidden=32 (MXFP4 block-aligned), inter=24 logical / 32 stored padded-down,
    //   H=6, KV=2 (3:1 GQA), hd=8, d_rel=4, rel_extent=32, swa_win=64, swa_ring=128.
    model.arch.n_phys_layers = 2;
    model.arch.n_visits = 4;
    model.arch.hidden = 32;
    model.arch.inter = 24;
    model.arch.stored_down_inter = 32;
    model.arch.n_experts = 8;
    model.arch.top_k = 2;
    model.arch.n_q_heads = 6;
    model.arch.n_kv_heads = 2;
    model.arch.head_dim = 8;
    model.arch.d_rel = 4;
    model.arch.rel_extent = 32;
    model.arch.swa_window = 64;
    model.arch.swa_ring = 128;
    model.arch.vocab_size = 64;
    model.arch.route_scale = 8.0f;
    model.arch.mixa_padded_down = true;
    model.visit_to_phys = {0, 1, 0, 1};

    const int32_t D = model.arch.hidden;
    const int32_t H = model.arch.n_q_heads;
    const int32_t KV = model.arch.n_kv_heads;
    const int32_t hd = model.arch.head_dim;
    const int32_t E = model.arch.n_experts;
    const int32_t inter = model.arch.inter;
    const int32_t stored_dn = model.arch.stored_down_inter;

    fill_bf16(token_embd, static_cast<size_t>(model.arch.vocab_size * D));
    fill_f32(token_embd_norm, static_cast<size_t>(D), 1.0f, 0.1f);
    fill_f32(output_norm, static_cast<size_t>(D), 1.0f, 0.1f);
    fill_bf16(output_weight, static_cast<size_t>(model.arch.vocab_size * D));

    model.token_embd_bf16 = token_embd.data();
    model.token_embd_norm = token_embd_norm.data();
    model.output_norm = output_norm.data();
    model.output_weight = output_weight.data();
    model.output_fmt = VellumQuantFormat::BF16;

    model.layers.resize(2);
    for (size_t l = 0; l < 2; ++l) {
      auto& b = lbufs[l];
      auto& ls = model.layers[l];
      ls.is_swa = (l == 0);
      ls.gu_fmt = VellumQuantFormat::MXFP4;
      ls.dn_fmt = VellumQuantFormat::MXFP4;
      fill_f32(b.attn_norm, static_cast<size_t>(D), 1.0f, 0.1f);
      fill_bf16(b.w_q, static_cast<size_t>(H * hd * D), 0.4f);
      fill_bf16(b.w_k, static_cast<size_t>(KV * hd * D), 0.4f);
      fill_bf16(b.w_v, static_cast<size_t>(KV * hd * D), 0.4f);
      fill_bf16(b.w_gate, static_cast<size_t>(H * hd * D), 0.4f);
      fill_bf16(b.w_o, static_cast<size_t>(D * H * hd), 0.4f);
      fill_bf16(b.w_rel, static_cast<size_t>(H * model.arch.d_rel * D), 0.4f);
      fill_f32(b.rel_bias, static_cast<size_t>(model.arch.rel_extent * model.arch.d_rel), 0.0f, 0.2f);
      fill_f32(b.sink_logits, static_cast<size_t>(H), 0.0f, 0.3f);
      fill_f32(b.k_conv, static_cast<size_t>(KV * hd * 4), 0.25f, 0.1f);
      fill_f32(b.v_conv, static_cast<size_t>(KV * hd * 4), 0.25f, 0.1f);
      fill_f32(b.post_attn_conv, static_cast<size_t>(D * 4), 0.25f, 0.1f);
      fill_f32(b.ffn_norm, static_cast<size_t>(D), 1.0f, 0.1f);
      fill_bf16(b.w_router, static_cast<size_t>(E * D), 0.5f);
      fill_f32(b.router_bias, static_cast<size_t>(E), 0.0f, 0.1f);
      fill_f32(b.post_ffn_conv, static_cast<size_t>(D * 4), 0.25f, 0.1f);

      const size_t gu_row_b = quant_row_bytes(ls.gu_fmt, static_cast<size_t>(D));
      const size_t dn_row_b = quant_row_bytes(ls.dn_fmt, static_cast<size_t>(stored_dn));
      ls.gu_expert_stride = static_cast<size_t>(2 * inter) * gu_row_b;
      ls.dn_expert_stride = static_cast<size_t>(D) * dn_row_b;
      b.gu_exps.resize(static_cast<size_t>(E) * ls.gu_expert_stride);
      b.dn_exps.resize(static_cast<size_t>(E) * ls.dn_expert_stride);
      for (size_t i = 0; i < b.gu_exps.size(); ++i) b.gu_exps[i] = static_cast<uint8_t>(rng() & 0xffu);
      for (size_t i = 0; i < b.dn_exps.size(); ++i) b.dn_exps[i] = static_cast<uint8_t>(rng() & 0xffu);
      // Pin small MXFP4 scales (UE8M0=122 -> 0.5 * 2^-5 = 0.015625).
      for (size_t blk = 0; blk < b.gu_exps.size(); blk += 17u) b.gu_exps[blk] = 122u;
      for (size_t blk = 0; blk < b.dn_exps.size(); blk += 17u) b.dn_exps[blk] = 122u;

      ls.attn_norm = b.attn_norm.data();
      ls.w_q = b.w_q.data();
      ls.w_k = b.w_k.data();
      ls.w_v = b.w_v.data();
      ls.w_gate = b.w_gate.data();
      ls.w_o = b.w_o.data();
      ls.w_rel = b.w_rel.data();
      ls.rel_bias = b.rel_bias.data();
      ls.sink_logits = b.sink_logits.data();
      ls.k_conv = b.k_conv.data();
      ls.v_conv = b.v_conv.data();
      ls.post_attn_conv = b.post_attn_conv.data();
      ls.ffn_norm = b.ffn_norm.data();
      ls.w_router = b.w_router.data();
      ls.router_bias = b.router_bias.data();
      ls.gu_exps = b.gu_exps.data();
      ls.dn_exps = b.dn_exps.data();
      ls.post_ffn_conv = b.post_ffn_conv.data();
    }

    // Matching DSpark 3-layer drafter sharing target embed/unembed.
    dspark.cfg.n_layers = 3;
    dspark.cfg.hidden = D;
    dspark.cfg.inter = 48;
    dspark.cfg.n_q_heads = H;
    dspark.cfg.n_kv_heads = KV;
    dspark.cfg.head_dim = hd;
    dspark.cfg.block_size = 8;
    dspark.cfg.markov_rank = 16;
    dspark.cfg.swa_window = 32;
    dspark.cfg.tap_visits = {0, 1, 2, 3};
    dspark.cfg.layer_is_swa = {true, false, true};
    dspark.vocab_size = model.arch.vocab_size;
    dspark.rms_eps = 1e-6f;
    dspark.split_kv_threshold = 32;
    dspark.embed_bf16 = token_embd.data();
    dspark.unembed_bf16 = output_weight.data();

    fill_f32(mask_embed, static_cast<size_t>(D), 0.0f, 0.3f);
    fill_f32(ds_final_norm, static_cast<size_t>(D), 1.0f, 0.1f);
    fill_bf16(ds_ctx_fc, static_cast<size_t>(D * 4 * D), 0.4f);
    fill_f32(ds_ctx_norm, static_cast<size_t>(D), 1.0f, 0.1f);
    dspark.mask_embed = mask_embed.data();
    dspark.final_norm = ds_final_norm.data();
    dspark.ctx_fc_bf16 = ds_ctx_fc.data();
    dspark.ctx_norm = ds_ctx_norm.data();

    for (size_t l = 0; l < 3; ++l) {
      auto& dl = ds_layers[l];
      fill_bf16(dl.w_qkv, static_cast<size_t>((H + 2 * KV) * hd * D), 0.4f);
      fill_bf16(dl.w_o, static_cast<size_t>(D * H * hd), 0.4f);
      fill_bf16(dl.w_gate, static_cast<size_t>(dspark.cfg.inter * D), 0.4f);
      fill_bf16(dl.w_up, static_cast<size_t>(dspark.cfg.inter * D), 0.4f);
      fill_bf16(dl.w_down, static_cast<size_t>(D * dspark.cfg.inter), 0.4f);
      fill_f32(dl.attn_norm, static_cast<size_t>(D), 1.0f, 0.1f);
      fill_f32(dl.ffn_norm, static_cast<size_t>(D), 1.0f, 0.1f);
      fill_f32(dl.q_norm, static_cast<size_t>(hd), 1.0f, 0.1f);
      fill_f32(dl.k_norm, static_cast<size_t>(hd), 1.0f, 0.1f);
      dspark.layers[l] = {
          dl.w_qkv.data(), dl.w_o.data(), dl.w_gate.data(), dl.w_up.data(), dl.w_down.data(),
          dl.attn_norm.data(), dl.ffn_norm.data(), dl.q_norm.data(), dl.k_norm.data(),
      };
    }

    const int32_t R = dspark.cfg.markov_rank;
    fill_bf16(ds_markov_in, static_cast<size_t>(R * D), 0.4f);
    fill_bf16(ds_markov_h, static_cast<size_t>(R * R), 0.4f);
    fill_f32(ds_markov_bias, static_cast<size_t>(R), 0.0f, 0.1f);
    fill_bf16(ds_markov_out, static_cast<size_t>(D * R), 0.4f);
    dspark.markov_in_bf16 = ds_markov_in.data();
    dspark.markov_h_bf16 = ds_markov_h.data();
    dspark.markov_bias = ds_markov_bias.data();
    dspark.markov_out_bf16 = ds_markov_out.data();
  }
};

void run_engine_end_to_end_tests() {
  TinyVellumWorld world;
  world.build(20261207u);

  VellumHipInitOptions opts{};
  opts.max_slots = 4;
  opts.max_ctx_per_slot = 512;
  opts.kv_page_tokens = 64;
  opts.swa_ring_tokens = 128;

  // Instantiate two identical engines: `solo` (one slot at a time) vs `mixed` (4-slot mixed frame!).
  VellumHipEngine solo;
  VellumHipEngine mixed;
  std::string err;
  assert(solo.init(opts, err) && mixed.init(opts, err));
  assert(solo.load_synthetic_model(world.model, err));
  assert(mixed.load_synthetic_model(world.model, err));
  assert(solo.load_synthetic_dspark(world.dspark, 512, err));
  assert(mixed.load_synthetic_dspark(world.dspark, 512, err));
  assert(solo.dspark_ready() && mixed.dspark_ready());

  for (int32_t s = 0; s < 4; ++s) {
    assert(solo.alloc_slot(s, 512, static_cast<uint64_t>(100 + s), err));
    assert(mixed.alloc_slot(s, 512, static_cast<uint64_t>(100 + s), err));
  }

  const int32_t V = world.model.arch.vocab_size;

  // Step 1: Prime slots 0 and 1 with 128-token prefills identically in both engines.
  std::vector<int32_t> p0(128), p1(128), p2(128), p3(128);
  for (int32_t i = 0; i < 128; ++i) {
    p0[static_cast<size_t>(i)] = (i * 7 + 1) % V;
    p1[static_cast<size_t>(i)] = (i * 11 + 3) % V;
    p2[static_cast<size_t>(i)] = (i * 13 + 5) % V;
    p3[static_cast<size_t>(i)] = (i * 17 + 9) % V;
  }
  auto run_solo_prefill = [&](VellumHipEngine& eng, int32_t slot,
                              std::span<const int32_t> toks, bool want_logit,
                              std::vector<float>& logits_out) {
    VellumMixedFrame f{};
    f.prefill_owners = 1;
    f.prefill[0] = VellumPrefillSpan{slot, eng.slot_state(slot).seq_len,
                                     static_cast<int32_t>(toks.size()), toks, want_logit};
    logits_out.assign(static_cast<size_t>(want_logit ? V : 0), 0.0f);
    VellumForwardOutput out{logits_out, true, 0.0, false};
    assert(eng.forward_mixed_frame(f, out, err));
  };

  std::vector<float> tmp;
  run_solo_prefill(solo, 0, p0, true, tmp);
  run_solo_prefill(solo, 1, p1, true, tmp);
  run_solo_prefill(mixed, 0, p0, true, tmp);
  run_solo_prefill(mixed, 1, p1, true, tmp);

  // Step 2: Snapshot slots 0 and 1, then run:
  //   - In `mixed`: ONE unified mixed frame with 2x3 decode/verify (slots 0,1) + 2x128 prefill (slots 2,3)!
  //   - In `solo`: 4 separate solo forwards!
  assert(solo.snapshot_slot(0, err) && solo.snapshot_slot(1, err));
  assert(mixed.snapshot_slot(0, err) && mixed.snapshot_slot(1, err));

  const std::array<int32_t, 3> v0{12, 34, 56};
  const std::array<int32_t, 3> v1{23, 45, 61};

  VellumMixedFrame mf{};
  mf.decode_owners = 2;
  mf.prefill_owners = 2;
  mf.decode[0] = VellumDecodeSpan{0, 128, 3, v0, true};
  mf.decode[1] = VellumDecodeSpan{1, 128, 3, v1, true};
  mf.prefill[0] = VellumPrefillSpan{2, 0, 128, p2, true};
  mf.prefill[1] = VellumPrefillSpan{3, 0, 128, p3, true};
  assert(mf.total_logit_rows() == 8);
  std::vector<float> mixed_logits(static_cast<size_t>(8 * V), 0.0f);
  VellumForwardOutput mixed_out{mixed_logits, true, 0.0, false};
  assert(mixed.forward_mixed_frame(mf, mixed_out, err));

  // Solo counterparts.
  auto run_solo_verify = [&](int32_t slot, std::span<const int32_t> toks,
                             std::vector<float>& out_l) {
    VellumMixedFrame f{};
    f.decode_owners = 1;
    f.decode[0] = VellumDecodeSpan{slot, 128, 3, toks, true};
    out_l.assign(static_cast<size_t>(3 * V), 0.0f);
    VellumForwardOutput o{out_l, true, 0.0, false};
    assert(solo.forward_mixed_frame(f, o, err));
  };
  std::vector<float> s_v0, s_v1, s_p2, s_p3;
  run_solo_verify(0, v0, s_v0);
  run_solo_verify(1, v1, s_v1);
  run_solo_prefill(solo, 2, p2, true, s_p2);
  run_solo_prefill(solo, 3, p3, true, s_p3);

  // Verify exact parity across ALL 8 logit rows (2x3 verify + 2x1 prefill tail)!
  for (size_t i = 0; i < static_cast<size_t>(3 * V); ++i) {
    assert(std::fabs(mixed_logits[i] - s_v0[i]) < 1e-5f);
    assert(std::fabs(mixed_logits[static_cast<size_t>(3 * V) + i] - s_v1[i]) < 1e-5f);
  }
  for (size_t i = 0; i < static_cast<size_t>(V); ++i) {
    assert(std::fabs(mixed_logits[static_cast<size_t>(6 * V) + i] - s_p2[i]) < 1e-5f);
    assert(std::fabs(mixed_logits[static_cast<size_t>(7 * V) + i] - s_p3[i]) < 1e-5f);
  }

  // Step 3: Partial speculative commit (slot 0 accepts 1 token, slot 1 accepts 2 tokens)
  //         followed by continuation decode step -> MUST BE BITWISE-ZERO identical!
  assert(solo.commit_slot(0, 1, err) && mixed.commit_slot(0, 1, err));
  assert(solo.commit_slot(1, 2, err) && mixed.commit_slot(1, 2, err));
  assert(mixed.slot_state(0).seq_len == 129 && mixed.slot_state(1).seq_len == 130);

  const std::array<int32_t, 1> cont0{19};
  const std::array<int32_t, 1> cont1{29};
  VellumMixedFrame cf0{}, cf1{};
  cf0.decode_owners = 1;
  cf0.decode[0] = VellumDecodeSpan{0, 129, 1, cont0, false};
  cf1.decode_owners = 1;
  cf1.decode[0] = VellumDecodeSpan{1, 130, 1, cont1, false};
  std::vector<float> sc0(V), mc0(V), sc1(V), mc1(V);
  VellumForwardOutput so0{sc0, true, 0.0, false}, mo0{mc0, true, 0.0, false};
  VellumForwardOutput so1{sc1, true, 0.0, false}, mo1{mc1, true, 0.0, false};
  assert(solo.forward_mixed_frame(cf0, so0, err) && mixed.forward_mixed_frame(cf0, mo0, err));
  assert(solo.forward_mixed_frame(cf1, so1, err) && mixed.forward_mixed_frame(cf1, mo1, err));
  for (int32_t i = 0; i < V; ++i) {
    assert(std::bit_cast<uint32_t>(sc0[static_cast<size_t>(i)]) ==
           std::bit_cast<uint32_t>(mc0[static_cast<size_t>(i)]));
    assert(std::bit_cast<uint32_t>(sc1[static_cast<size_t>(i)]) ==
           std::bit_cast<uint32_t>(mc1[static_cast<size_t>(i)]));
  }

  // Step 4: Batched `dspark_draft_many(K=3)` across slots {2, 0, 1} vs 3 independent solo calls!
  VellumDSparkBatchRequest ds_req{};
  ds_req.count = 3;
  ds_req.owners[0] = VellumDSparkOwnerRequest{2, 5, 128, 3, {true, 0.0f, 32, {}}};
  ds_req.owners[1] = VellumDSparkOwnerRequest{0, 19, 130, 3, {false, 0.8f, 32, {0.2, 0.5, 0.8}}};
  ds_req.owners[2] = VellumDSparkOwnerRequest{1, 29, 131, 3, {true, 0.0f, 32, {}}};
  VellumDSparkBatchResult ds_many{};
  assert(mixed.dspark_draft_many(ds_req, ds_many, err));
  for (int32_t si = 0; si < 3; ++si) {
    VellumDSparkOwnerResult ds_one{};
    assert(solo.dspark_draft_one(ds_req.owners[static_cast<size_t>(si)], ds_one, err));
    assert(ds_many.owners[static_cast<size_t>(si)].tokens == ds_one.tokens);
  }

  // Permute slot order {1, 2, 0} -> slot-invariant DSpark graph cache hits (0 recaptures)!
  VellumDSparkBatchRequest ds_perm{};
  ds_perm.count = 3;
  ds_perm.owners[0] = ds_req.owners[2];
  ds_perm.owners[1] = ds_req.owners[0];
  ds_perm.owners[2] = ds_req.owners[1];
  VellumDSparkBatchResult ds_perm_out{};
  assert(mixed.dspark_draft_many(ds_perm, ds_perm_out, err));
  assert(ds_perm_out.graph_replayed);
  assert(mixed.dspark_graph_stats().hits == 1 && mixed.dspark_graph_stats().misses == 1);

  // Step 5: Monotonic 64-bit scope_id LRU wipe on slot 0 (rejects 0 / stale scope, wipes cleanly).
  assert(!mixed.reset_slot(0, 0, err));
  assert(!mixed.reset_slot(0, 100, err));
  assert(mixed.reset_slot(0, 500, err));
  assert(mixed.slot_state(0).scope_id == 500 && mixed.slot_state(0).seq_len == 0);
  // Slot 1 remains completely intact at seq_len=131!
  assert(mixed.slot_state(1).scope_id == 101 && mixed.slot_state(1).seq_len == 131);

  // Device upload telemetry / codebook configuration + factory smoke check.
  assert(!mixed.hip_device_active());
  assert(mixed.upload_stats().tensors_uploaded == 0);
  assert(mixed.upload_stats().bytes_uploaded == 0);
  assert(!mixed.upload_stats().dspark_uploaded);
  mixed.set_iq_codebooks(quant::e8_iq2s_codebook(), quant::d4_odd_iq3s_codebook());

  // Coherent UMA KV compaction / repack_kv: preserves slabs_freed == 0 and keeps host-reference CPU-only.
  assert(mixed.repack_kv(err));
  assert(mixed.last_repack_receipt().slabs_freed == 0u);
  assert(!mixed.hip_device_active());

  VellumHipInitOptions abi_opts = opts;
  abi_opts.catalyst_hsaco_path.clear();
  auto factory_eng = make_vellum_hip_engine();
  assert(factory_eng != nullptr);
  assert(factory_eng->init(abi_opts, err));
  assert(!factory_eng->repack_kv(err));
  err.clear();
  factory_eng->shutdown();
}

void test_wave7b_abi_and_bf16_parity() {
  static_assert(std::is_trivially_copyable_v<engine_hip_kernels::EnginePtrs16>);
  static_assert(sizeof(engine_hip_kernels::EnginePtrs16) == 16u * sizeof(const float*));
  static_assert(std::is_trivially_copyable_v<hip_gemm_moe::hip_kernels::FusedGemvSlabs6>);
  static_assert(std::is_trivially_copyable_v<hip_gemm_moe::ExpertTileTicket>);
  static_assert(std::is_trivially_copyable_v<hip_ops::ShortConvSpanDesc>);
  static_assert(std::is_trivially_copyable_v<hip_ops::QrkvRowMeta>);

  // Verify host RMSNorm + F32->BF16 RNE conversion parity for Wave 7B fused norm-to-BF16 rows.
  constexpr int32_t kRows = 2;
  constexpr int32_t kD = 8;
  const std::vector<float> x = {
      1.0f, -2.0f, 3.0f, -4.0f, 0.5f, -0.5f, 1.25f, -1.25f,
      -0.25f, 0.75f, 1.5f, -2.5f, 3.5f, -1.75f, 0.125f, 2.0f,
  };
  const std::vector<float> w(kD, 1.0f);
  std::vector<float> y_f32(static_cast<size_t>(kRows * kD), 0.0f);
  hip_ops::rmsnorm_host(x.data(), w.data(), y_f32.data(), kRows, kD, 1e-6f);
  for (size_t i = 0; i < y_f32.size(); ++i) {
    const uint16_t bf = quant::f32_to_bf16(y_f32[i]);
    const float back = quant::bf16_to_f32(bf);
    assert(std::isfinite(back));
    assert(std::fabs(back - y_f32[i]) <= std::fabs(y_f32[i]) * 1e-2f + 1e-3f);
  }

  // Regression check: BF16 conversion must preserve quiet NaN (never collapse sNaN/qNaN to Inf or 0).
  const std::array<uint32_t, 6> kNanPatterns = {
      0x7f800001u,  // +sNaN (payload in low bits only)
      0x7fffffffu,  // +qNaN max payload
      0xffffffffu,  // -qNaN max payload
      0x7fc00000u,  // +canonical qNaN
      0xff800001u,  // -sNaN (payload in low bits only)
      0xffc01234u,  // -qNaN
  };
  for (uint32_t bits : kNanPatterns) {
    const float f = std::bit_cast<float>(bits);
    const uint16_t bf = quant::f32_to_bf16(f);
    assert((bf & 0x7fffu) > 0x7f80u);
    assert((bf & 0x0040u) != 0u);
    assert(std::isnan(quant::bf16_to_f32(bf)));
  }
  assert(quant::f32_to_bf16(std::bit_cast<float>(0x7f800000u)) == 0x7f80u);  // +Inf
  assert(quant::f32_to_bf16(std::bit_cast<float>(0xff800000u)) == 0xff80u);  // -Inf
  assert(quant::f32_to_bf16(std::bit_cast<float>(0x3f808000u)) == 0x3f80u);  // RNE tie to even
  assert(quant::f32_to_bf16(std::bit_cast<float>(0x3f818000u)) == 0x3f82u);  // RNE tie to even
}

void test_inkwell_wave10_unified_memory_and_gates() {
  constexpr uint64_t mib = 1ull << 20;
  constexpr uint64_t slab = 256 * mib, workers = 64 * mib;
  constexpr uint64_t draft_bytes = 16ull * 4608 * (3 * 6144 + 2 * 1024 + 768 + 48) / 32 * 34;
  constexpr uint64_t need = (2ull << 30) + slab + draft_bytes + workers;
  static_assert(!solospec_merge_fits(0, slab, draft_bytes, workers));
  static_assert(!solospec_merge_fits(2828236ull * 1024, slab, draft_bytes, workers));
  static_assert(!solospec_merge_fits(need - 1, slab, draft_bytes, workers));
  static_assert(solospec_merge_fits(need, slab, draft_bytes, workers));
  static_assert(!solospec_merge_fits(need, slab, UINT64_MAX, workers));
  static_assert(!solospec_merge_fits(need, slab, draft_bytes, UINT64_MAX));
  // 1. Elastic 500k/1M global pool + <= 120 GiB UMA arena budget.
  {
    hip_arena::PagedKvConfig pcfg{};
    pcfg.page_tokens = 64;
    pcfg.n_global_visits = 8;
    assert(pcfg.elastic_global_pool_pages_for_tokens(499968) == 7812u * 8u);
  }
  assert(hip_arena::compute_uma_arena_budget_bytes(124ull * 1024ull * 1024ull * 1024ull) ==
         116ull * 1024ull * 1024ull * 1024ull);
  assert(hip_arena::compute_uma_arena_budget_bytes(256ull * 1024ull * 1024ull * 1024ull) ==
         hip_arena::kMaxUmaArenaBytes);

  // 2. Inkwell non-looped scratch footprint stays <= 1.05 GiB at M=2080.
  VellumArchConfig ink{};
  ink.n_phys_layers = 48;
  ink.n_visits = 48;
  ink.is_looped = false;
  ink.hidden = 4608;
  ink.inter = 2304;
  ink.stored_down_inter = 2304;
  ink.n_experts = 256;
  ink.top_k = 8;
  ink.n_q_heads = 48;
  ink.n_kv_heads = 8;
  ink.head_dim = 128;
  ink.d_rel = 16;
  ink.rel_extent = 1024;
  ink.vocab_size = 201024;
  const size_t ink_bytes = VellumHipEngine::estimate_scratch_main_bytes(
      ink, 2080, 32, 32, 256, 2304, 64, 18432, /*max_slots=*/8);
  assert(ink_bytes <= 1050ull * 1024ull * 1024ull);

  VellumArchConfig vellum = ink;
  vellum.is_looped = true;
  const size_t vellum_bytes = VellumHipEngine::estimate_scratch_main_bytes(
      vellum, 2080, 32, 2080, 256, 2304, 64, 9216, /*max_slots=*/8);
  assert(vellum_bytes > 2u * ink_bytes);

  // 3. Unified turboquant_kv.hpp TQ4/TQ8 on Inkwell with kv_pool_tokens decoupling!
  {
    VellumHipEngine tq_eng;
    VellumHipInitOptions tq_opts{};
    tq_opts.max_slots = 8;
    tq_opts.max_ctx_per_slot = 65536;
    tq_opts.kv_pool_tokens = 1048576;
    tq_opts.swa_ring_tokens = 2048;
    tq_opts.kv_page_tokens = 64;
    tq_opts.global_kv_quant = tq_kv::VellumKvQuantMode::TQ4;
    std::string kverr;
    assert(tq_eng.init(tq_opts, kverr));
    VellumSyntheticModelSpec spec{};
    spec.arch = ink;
    spec.arch.is_looped = false;
    spec.arch.n_visits = 6;
    spec.arch.n_phys_layers = 6;
    spec.layers.resize(6);
    for (int32_t l = 0; l < 6; ++l) spec.layers[static_cast<size_t>(l)].is_swa = (l != 5);
    std::vector<uint16_t> dummy_emb(16, 0u);
    spec.token_embd_bf16 = dummy_emb.data();
    spec.output_weight = dummy_emb.data();
    assert(tq_eng.load_synthetic_model(spec, kverr));
    assert(tq_eng.kv_manager() != nullptr);
    assert(tq_eng.kv_manager()->config().global_kv_quant == tq_kv::VellumKvQuantMode::TQ4);
    assert(tq_eng.kv_manager()->config().global_page_payload_bytes_per_plane() ==
           64u * static_cast<size_t>(spec.arch.n_kv_heads) * 64u);
    assert(tq_eng.kv_manager()->config().global_scale_page_bytes_per_plane() ==
           64u * static_cast<size_t>(spec.arch.n_kv_heads) * 2u);
    assert(tq_eng.kv_manager()->config().elastic_global_pool_pages_for_tokens(1048576) ==
           16384u * 1u);
    assert(tq_eng.kv_manager()->config().shared_global_token_capacity() == 8 * 4096);
  }

  // 4. Gate 1: Catalyst wait timeout & adaptive subframe chunks.
  assert(VellumHipEngine::select_catalyst_wait_timeout_ms(true, 131072, nullptr) == 30000U);
  assert(VellumHipEngine::select_catalyst_wait_timeout_ms(false, 65536, nullptr) == 300000U);
  assert(VellumHipEngine::select_catalyst_wait_timeout_ms(false, 1048576, nullptr) == 300000U);
  assert(VellumHipEngine::select_catalyst_wait_timeout_ms(true, 131072, "45000") == 45000U);
  assert(VellumHipEngine::select_catalyst_wait_timeout_ms(false, 1048576, "500") == 10000U);
  assert(VellumHipEngine::select_catalyst_wait_timeout_ms(false, 1048576, "99999999") == 3600000U);
  assert(VellumHipEngine::select_inkwell_subframe_max_rows(0) == 2048);
  static_assert(VellumHipEngine::inkwell_draft_partitions(8191, 4, 1024, 32) == 32);
  static_assert(VellumHipEngine::inkwell_draft_partitions(8192, 4, 1024, 32) == 64);
  static_assert(VellumHipEngine::inkwell_draft_partitions(32903, 4, 512, 32) == 128);
  static_assert(VellumHipEngine::inkwell_draft_partitions(32903, 4, 511, 32) == 64);
  static_assert(VellumHipEngine::inkwell_draft_partitions(32903, 4, 255, 32) == 32);
  static_assert(VellumHipEngine::inkwell_draft_partitions(32903, 8, 1024, 32) == 32);
  static_assert(kps::keel::inkwell_group_rows(7168, 2, 2048) == 2048);
  static_assert(kps::keel::inkwell_group_rows(7168, 4, 2048) == 1792);
  static_assert(kps::keel::inkwell_group_rows(7168, 2, 1024) == 1024);
  static_assert(kps::keel::inkwell_group_rows(0, 2, 2048) == 0);
  {
    kps::keel::VellumArchConfig a{};
    a.is_looped = false;
    a.hidden = 4608;
    a.n_q_heads = 48;
    a.head_dim = 128;
    a.n_kv_heads = 8;
    a.swa_window = 1024;
    a.swa_ring = 3072;
    kps::keel::VellumHipInitOptions opts{};
    opts.max_slots = 4;
    opts.kv_page_tokens = 64;
    for (int rows : {6144, 7168, 8192}) {
      opts.ink_prefill_rows = rows;
      assert(VellumHipEngine::inkwell_lease_rows(a, opts) == rows);
    }
    for (int rows : {4096, 6145, 8193, 9216}) {
      opts.ink_prefill_rows = rows;
      assert(!VellumHipEngine::inkwell_lease_rows(a, opts));
    }
    opts.ink_prefill_rows = 7168;
    opts.max_slots = 5;
    assert(!VellumHipEngine::inkwell_lease_rows(a, opts));
    opts.max_slots = 4;
    a.is_looped = true;
    assert(!VellumHipEngine::inkwell_lease_rows(a, opts));
    a.is_looped = false;
    a.swa_ring = 2048;
    assert(!VellumHipEngine::inkwell_lease_rows(a, opts));
  }
  {
    kps::keel::VellumArchConfig va{};
    va.is_looped = true;
    va.hidden = 2304;
    va.n_q_heads = 24;
    va.head_dim = 128;
    va.n_kv_heads = 8;
    va.swa_window = 1024;
    va.swa_ring = 1152;
    kps::keel::VellumHipInitOptions vopts{};
    vopts.max_slots = 28;
    vopts.kv_page_tokens = 64;
    for (int rows : {2048, 4096, 8192}) {
      vopts.ink_prefill_rows = rows;
      assert(VellumHipEngine::inkwell_lease_rows(va, vopts) == rows);
    }
    vopts.max_slots = 64;
    vopts.ink_prefill_rows = 8192;
    assert(VellumHipEngine::inkwell_lease_rows(va, vopts) == 8192);
    vopts.max_slots = 65;
    assert(!VellumHipEngine::inkwell_lease_rows(va, vopts));
    vopts.max_slots = 28;
    va.swa_ring = 1088;
    assert(!VellumHipEngine::inkwell_lease_rows(va, vopts));
  }
  assert(VellumHipEngine::select_inkwell_subframe_max_rows(32905, 4096) == 4096);
  assert(VellumHipEngine::select_inkwell_subframe_max_rows(65536, 8192) == 4096);
  assert(VellumHipEngine::select_inkwell_subframe_max_rows(65537, 4096) == 2048);
  assert(VellumHipEngine::select_inkwell_subframe_max_rows(262144, 4096) == 512);
  assert(VellumHipEngine::select_inkwell_subframe_max_rows(524288, 4096) == 256);
  assert(VellumHipEngine::select_inkwell_subframe_max_rows(262144) == 512);
  assert(VellumHipEngine::select_inkwell_subframe_max_rows(524288) == 256);

  // 5. Gate 2: kInkwellSconvTailCap == 256 + rollback floor clamp.
  static_assert(kps::keel::VellumHipEngine::inkwell_sconv_tail_cap() == 256,
                "Gate 2 requires kInkwellSconvTailCap == 256");
  int32_t flr = 8192;
  int32_t end = 8448;
  VellumHipEngine::clamp_sconv_tail_bounds(flr, end, 8248);
  assert(end == 8248 && flr == 8192);
  VellumHipEngine::clamp_sconv_tail_bounds(flr, end, 7000);
  assert(end == 7000 && flr == 7000);
  VellumHipEngine::clamp_sconv_tail_bounds(flr, end, 0);
  assert(end == 0 && flr == 0);

  // 6. Milestone 3 & Milestone 6 POD slab / batch invariants & grid sizing helpers.
  {
    using namespace kps::keel;
    static_assert(std::is_trivially_copyable_v<hip_gemm_moe::hip_kernels::Tq4QuantBf16Slabs3>);
    static_assert(std::is_trivially_copyable_v<engine_hip_kernels::AttnResPtrs16>);
    static_assert(std::is_trivially_copyable_v<engine_hip_kernels::RmsNormTq4Slabs3>);
    static_assert(std::is_trivially_copyable_v<engine_hip_kernels::AttnResMsgGateSlabs>);
    static_assert(std::is_trivially_copyable_v<midbatch_opt::MidbatchSlotCommitItem>);
    static_assert(std::is_trivially_copyable_v<midbatch_opt::MidbatchCommitBatch>);
    static_assert(std::is_trivially_copyable_v<midbatch_opt::MidbatchCommitPtTable>);
    static_assert(std::is_trivially_copyable_v<midbatch_opt::MidbatchMsgGateQkvSlabs>);
    static_assert(std::is_trivially_copyable_v<midbatch_opt::MidbatchMsgGateUpSlabs>);
    static_assert(sizeof(midbatch_opt::MidbatchSlotCommitItem) == 28u);
    static_assert(midbatch_opt::kMaxCommitSlotsPerBatch == 32);
    static_assert(midbatch_opt::kMaxCommitVisits == 64);

    hip_gemm_moe::hip_kernels::Tq4QuantBf16Slabs3 tq4_sl{};
    engine_hip_kernels::RmsNormTq4Slabs3 norm_sl{};
    engine_hip_kernels::AttnResMsgGateSlabs mg_sl{};
    assert(sizeof(tq4_sl.src_bf16) / sizeof(tq4_sl.src_bf16[0]) == 3);
    assert(sizeof(norm_sl.out_tq4) / sizeof(norm_sl.out_tq4[0]) == 3);
    assert(sizeof(mg_sl.ar_out_bf16) / sizeof(mg_sl.ar_out_bf16[0]) == 3);

    midbatch_opt::MidbatchCommitBatch batch{};
    assert(batch.count == 0);
    for (int32_t i = 0; i < midbatch_opt::kMaxCommitSlotsPerBatch; ++i) {
      batch.items[static_cast<size_t>(i)].slot = i;
      batch.items[static_cast<size_t>(i)].snap_seq_len = 1024 + i;
      batch.items[static_cast<size_t>(i)].trace_idx = static_cast<int8_t>(i % 16);
      batch.items[static_cast<size_t>(i)].path_len = 4;
      for (int32_t j = 0; j < 4; ++j) {
        batch.items[static_cast<size_t>(i)].path_nodes[static_cast<size_t>(j)] = static_cast<int8_t>(j);
      }
      ++batch.count;
    }
    assert(batch.count == 32);
    assert(batch.items[31].slot == 31 && batch.items[31].snap_seq_len == 1055);
    assert(batch.items[31].path_nodes[3] == 3);

    // Mid-batch 16x64 / 32x64 tile geometry and MoE BM selection checks across M=9..112.
    auto mb_bm = [](int32_t m) noexcept { return (m <= 64) ? 16 : 32; };
    assert(mb_bm(16) == 16 && mb_bm(64) == 16 && mb_bm(65) == 32 && mb_bm(112) == 32);
    assert((2304 + 63) / 64 == 36);
    assert((9 + 15) / 16 == 1 && (32 + 15) / 16 == 2 && (33 + 31) / 32 == 2 && (112 + 31) / 32 == 4);
  }
}

#if defined(ANNUL_HAS_CATALYST_AQL)
// Opt-in on an isolated test seat only. Identical prefixes, identical
// logical paths, opposite sibling order. Both compact the grandchild;
// only slot 1 also moves the chosen sibling.
int check_tree_parity(const char* model, const char* hsaco, const char* ids, int fixed_steps,
                      const char* schedule) {
  std::ifstream input(ids);
  std::vector<int32_t> prefix;
  int32_t token;
  while (input >> token) {
    if (prefix.size() >= 65536u - 132 || token < 0) return 2;
    prefix.push_back(token);
  }
  if (!input.eof() || prefix.empty()) return 2;
  VellumHipInitOptions opts{};
  opts.max_slots = 2;
  opts.max_ctx_per_slot = 65536;
  opts.total_global_kv_tokens = opts.kv_pool_tokens = 131072;
  opts.swa_ring_tokens = 2048;
  opts.ink_prefill_rows = 1024;
  opts.enable_dspark = false;
  opts.global_kv_quant = tq_kv::VellumKvQuantMode::TQ4;
  opts.catalyst_hsaco_path = hsaco;
  VellumHipEngine eng;
  std::string err;
  auto check = [&](bool ok) { if (!ok) throw std::runtime_error(err); };
  check(eng.init(opts, err));
  check(eng.load_model(model, err));
  if (eng.arch().is_looped || eng.arch().hidden != 4608) return 2;
  const int vocab = eng.arch().vocab_size;
  for (auto id : prefix) if (id >= eng.arch().vocab_unpadded) return 2;
  for (int s = 0; s < 2; ++s) check(eng.alloc_slot(s, opts.max_ctx_per_slot, s + 1, err));
  auto run = [&](const VellumMixedFrame& f) {
    std::vector<float> scores(size_t(f.total_logit_rows()) * vocab);
    VellumForwardOutput result{scores, false};
    check(eng.forward_mixed_frame(f, result, err));
    return scores;
  };
  const int n = static_cast<int>(prefix.size());
  if (fixed_steps) {
    // Mirror the cacheable chat boundary: prefill to n-1 and seal before
    // forwarding the last input token. Only slot 1 receives speculative rows.
    const int limit = eng.arch().vocab_unpadded;
    auto winner = [&](const auto& scores) {
      return int(std::max_element(scores.begin(), scores.begin() + limit) - scores.begin());
    };
    auto delta = [&](const auto& a, const auto& b) {
      float diff = 0;
      for (int j = 0; j < limit; ++j) {
        if (!std::isfinite(a[j]) || !std::isfinite(b[j])) throw std::runtime_error("nonfinite score");
        diff = std::max(diff, std::abs(a[j] - b[j]));
      }
      return diff;
    };
    std::vector<float> initial;
    for (int s = 0; s < 2; ++s) {
      VellumMixedFrame f{};
      f.prefill_owners = 1;
      for (int p = 0; p < n - 1; p += 1024) {
        const int m = std::min(1024, n - 1 - p);
        f.prefill[0] = {s, p, m, std::span<const int32_t>(prefix).subspan(p, m), false};
        run(f);
      }
      check(eng.save_seal_checkpoint(s, n - 1, err));
      f.prefill[0] = {s, n - 1, 1, std::span<const int32_t>(prefix).last(1), true};
      auto scores = run(f);
      if (s && delta(initial, scores) != 0) throw std::runtime_error("prefix control mismatch");
      initial = std::move(scores);
    }
    int32_t pending = winner(initial);
    bool matches = true;
    if (schedule) {
      // Replay observed (width, committed rows) pairs. Force the reference
      // tokens onto the accepted path so even a flip cannot alter history.
      std::ifstream plan(schedule);
      if (!plan) return 2;
      int step = 0, width = 0, keep = 0;
      bool saw_accept = false;
      while (plan >> width) {
        if (!(plan >> keep) || width < 1 || width > 4 || keep < 1 || keep > width ||
            step + keep > fixed_steps) return 2;
        saw_accept |= keep > 1;
        const int pos = n + step;
        std::array<int32_t, 4> forced{17, 29, 43, 55};
        std::array<std::vector<float>, 4> reference;
        for (int i = 0; i < keep; ++i) {
          forced[i] = pending;
          VellumMixedFrame f{};
          f.decode_owners = 1;
          f.decode[0] = {0, pos + i, 1, std::span<const int32_t>(forced).subspan(i, 1), false};
          reference[i] = run(f);
          pending = winner(reference[i]);
        }
        VellumMixedFrame f{};
        f.decode_owners = 1;
        auto& d = f.decode[0];
        d = {1, pos, width, std::span<const int32_t>(forced).first(width), width > 1};
        VellumSlotCommit c{};
        if (width > 1) {
          check(eng.snapshot_slot(1, err));
          d.is_tree = true;
          c.slot = 1;
          c.accepted_tokens = c.commit_trace_idx = c.path_len = keep;
          c.spec_rows_written = width;
          for (int i = 0; i < width; ++i) {
            const int parent = i < keep ? i - 1 : keep - 1;
            d.tree_parent[i] = static_cast<int8_t>(parent);
            d.tree_pos[i] = pos + std::min(i, keep);
            d.tree_ancestry[i] = (1u << i) | ((1u << (parent + 1)) - 1);
            if (i < keep) c.path_nodes[i] = static_cast<int8_t>(i);
          }
        }
        const auto scores = run(f);
        for (int i = 0; i < keep; ++i) {
          auto row = std::span<const float>(scores).subspan(size_t(i) * vocab, vocab);
          const int expected = winner(reference[i]), got = winner(row);
          std::printf("step=%d pos=%d path=commit%d target=%d got=%d max_diff=%.9g margin=%.9g\n",
                      step + i, pos + i, width, expected, got, delta(reference[i], row),
                      reference[i][expected] - reference[i][got]);
          matches &= expected == got;
        }
        if (width > 1) check(eng.commit_slots_many(std::span<const VellumSlotCommit>(&c, 1), err));
        if (width > 1 || !saw_accept) InkwellStateComparison::compare(eng, pos, keep);
        step += keep;
        if (eng.slot_state(0).seq_len != n + step || eng.slot_state(1).seq_len != n + step)
          throw std::runtime_error("accepted history length drift");
      }
      if (!plan.eof() || !saw_accept || step != fixed_steps) return 2;
      return matches ? 0 : 1;
    }
    for (int step = 0; step < fixed_steps; ++step) {
      const int pos = n + step;
      const std::array<int32_t, 4> tokens{pending, 29, 43, 55};
      auto score = [&](int slot, int width, bool tree) {
        if (eng.slot_state(slot).seq_len != pos) throw std::runtime_error("prefix length drift");
        const bool probe = width > 1 || tree;
        if (probe) check(eng.snapshot_slot(slot, err));
        VellumMixedFrame f{};
        f.decode_owners = 1;
        auto& d = f.decode[0];
        d = VellumDecodeSpan{slot, pos, width, std::span<const int32_t>(tokens).first(width), probe};
        if (tree) {
          d.is_tree = true;
          d.tree_parent = {-1, 0, 0, 2};
          d.tree_pos = {pos, pos + 1, pos + 1, pos + 2};
          d.tree_ancestry = {1, 3, 5, 13};
        }
        auto logits = run(f);
        if (probe) check(eng.commit_slot(slot, 0, err));
        return logits;
      };
      auto ar = score(0, 1, false);
      const int expected = winner(ar);
      auto report = [&](const char* name, const auto& scores) {
        const auto diff = delta(ar, scores);
        const int got = winner(scores);
        std::printf("step=%d pos=%d path=%s target=%d got=%d max_diff=%.9g margin=%.9g\n",
                    step, pos, name, expected, got, diff, ar[expected] - ar[got]);
        matches &= got == expected;
        return diff;
      };
      report("tree1", score(1, 1, true));
      report("chain4", score(1, 4, false));
      report("tree4", score(1, 4, true));
      if (report("rollback", score(1, 1, false)) != 0)
        throw std::runtime_error("rejected proposal changed ordinary decode");
      pending = expected;
    }
    return matches ? 0 : 1;
  }
  for (int p = 0; p < n; p += 1024) {
    VellumMixedFrame f{};
    f.prefill_owners = 2;
    const int count = std::min(n - p, 1024);
    for (int s = 0; s < 2; ++s)
      f.prefill[s] = {s, p, count, std::span<const int32_t>(prefix).subspan(p, count), false};
    run(f);
  }
  VellumMixedFrame tree{};
  tree.decode_owners = 2;
  const int32_t paths[2][4] = {{17, 29, 43, 55}, {17, 43, 29, 55}};
  std::array<VellumSlotCommit, 2> commits{};
  for (int s = 0; s < 2; ++s) {
    check(eng.snapshot_slot(s, err));
    auto& d = tree.decode[s];
    d = VellumDecodeSpan{s, n, 4, paths[s], true};
    d.is_tree = true;
    d.tree_parent = {-1, 0, 0, static_cast<int8_t>(1 + s)};
    d.tree_pos = {n, n + 1, n + 1, n + 2};
    d.tree_ancestry = {1, 3, 5, s ? 13u : 11u};
    auto& c = commits[s];
    c.slot = s;
    c.accepted_tokens = c.path_len = 3;
    c.spec_rows_written = 4;
    c.commit_trace_idx = 4;
    c.path_nodes = {0, static_cast<int8_t>(1 + s), 3};
  }
  auto compare = [&](const std::vector<float>& logits, int a, int b) {
    float delta = 0;
    for (int j = 0; j < eng.arch().vocab_unpadded; ++j) {
      const float x = logits[size_t(a) * vocab + j], y = logits[size_t(b) * vocab + j];
      if (!std::isfinite(x) || !std::isfinite(y)) throw std::runtime_error("nonfinite verifier logits");
      delta = std::max(delta, std::abs(x - y));
    }
    std::printf("rows=%d,%d max_abs_diff=%.9g\n", a, b, delta);
    return delta == 0;
  };
  auto scores = run(tree);
  bool ok = true;
  constexpr std::array<int, 4> sibling_order{0, 2, 1, 3};
  for (int i = 0; i < 4; ++i) ok &= compare(scores, i, 4 + sibling_order[i]);
  check(eng.commit_slots_many(commits, err));
  const std::array<int32_t,1> next{61};
  VellumMixedFrame continuation{};
  continuation.decode_owners = 2;
  for (int s = 0; s < 2; ++s) {
    if (eng.slot_state(s).seq_len != n + 3) return 1;
    continuation.decode[s] = {s, n + 3, 1, next, false};
  }
  ok &= compare(run(continuation), 0, 1);
  return ok ? 0 : 1;
}
#endif

// One tear, two doors: a top-k kernel that reads row_max = s_val[0] must not
// write s_val[<index>] again before a barrier. The exp-sum belongs in its own
// s_sum slot, so thread 0 cannot clobber s_val[0] before delayed waves read it.
void check_topk_lse_uses_separate_slot(const char* rel_path, const char* kernel,
                                      const char* index_tok, const char* barrier_tok) {
  const auto src = std::filesystem::path(__FILE__).parent_path().parent_path() / rel_path;
  std::ifstream in(src);
  assert(in.is_open());
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(in, line)) lines.push_back(std::move(line));
  size_t start = lines.size();
  for (size_t i = 0; i < lines.size(); ++i) {
    if (lines[i].find(kernel) != std::string::npos) {
      start = i;
      break;
    }
  }
  assert(start < lines.size());
  const std::string val_write = std::string("s_val[") + index_tok + "]";
  const std::string sum_write = std::string("s_sum[") + index_tok + "]";
  int depth = 0;
  bool in_body = false;
  bool saw_row_max = false;
  bool saw_sum_write = false;
  for (size_t i = start; i < lines.size(); ++i) {
    const size_t cm = lines[i].find("//");
    const std::string code = (cm == std::string::npos) ? lines[i] : lines[i].substr(0u, cm);
    for (char c : code) {
      if (c == '{') { ++depth; in_body = true; }
      else if (c == '}') { --depth; }
    }
    if (code.find("const float row_max = s_val[0];") != std::string::npos) {
      saw_row_max = true;
    } else if (saw_row_max && !saw_sum_write) {
      if (code.find(barrier_tok) != std::string::npos) {
        saw_sum_write = true;
      } else if (code.find(val_write) != std::string::npos) {
        assert(false && "s_val[...] overwritten immediately after reading s_val[0] without a barrier");
      } else if (code.find(sum_write) != std::string::npos) {
        saw_sum_write = true;
      }
    }
    if (in_body && depth == 0) break;
  }
  assert(in_body && depth == 0 && saw_row_max && saw_sum_write);
}

void test_solospec_topk_separate_lds_slots() {
  check_topk_lse_uses_separate_slot("include/kps/keel/vellum_hip_engine.hpp",
                                    "k_engine_solospec_topk_f32(", "tid", "__syncthreads");
  check_topk_lse_uses_separate_slot("src/metal/metal_ops.metal",
                                    "k_metal_solospec_topk_f32(", "itid", "threadgroup_barrier");
}

}  // namespace

int main(int argc, char** argv) {
  test_solospec_topk_separate_lds_slots();
#if defined(ANNUL_HAS_CATALYST_AQL)
  const bool commit = argc == 6 && std::string_view(argv[1]) == "--commit-history";
  if (commit || (argc == 5 && (std::string_view(argv[1]) == "--tree-parity" ||
                               std::string_view(argv[1]) == "--fixed-history"))) {
    if (!std::getenv("ANNUL_AQL_RESERVE_MIB")) return 2;
    try { return check_tree_parity(argv[2], argv[3], argv[4],
                                  std::string_view(argv[1]) == "--tree-parity" ? 0 : 96,
                                  commit ? argv[5] : nullptr); }
    catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
  }
#else
  (void)argv;
#endif
  if (argc != 1) return 2;
  test_wave7b_abi_and_bf16_parity();
  test_inkwell_wave10_unified_memory_and_gates();
  run_engine_end_to_end_tests();
#if defined(ANNUL_HAS_CATALYST_AQL)
  if (const char* hsaco = std::getenv("ANNUL_VELLUM_TEST_HSACO"); hsaco && hsaco[0] != '\0') {
    kps::keel::InkwellStateComparison::verify_live_hsaco_m1_m6_symbols(hsaco);
  }
#endif
  std::puts("vellum_hip_engine_test: ALL PASS");
  return 0;
}
