// SPDX-License-Identifier: Apache-2.0
// Host ASan+UBSan parity suite for clean-room batched multi-owner DSpark
// Block-8 Recurrent Markov drafter (`vellum_hip_dspark.hpp`).
//
// Verifies:
//   1. Bitwise-identical `dspark_draft_many(K=4)` vs 4 independent solo
//      `dspark_draft_many(K=1)` calls across unsorted heterogeneous slots {2,0,3,1}
//      (proving 100% owner-local KV, Half-RoPE, Markov RNN, screen, and draw isolation).
//   2. Split-KV equivalence across Splits = 1, 4, 8, 16 (and NO returned-prefix gate!).
//   3. Normalized stochastic probability mass `sum(q) == 1 +- 1e-5` and greedy determinism.
//   4. Slot-permutation-invariant `VellumGraphCache` hits across {2,0,3,1} -> {3,1,2,0}
//      with 0 recaptures and automatic invalidation on `ptr_gen` bump.

#include "kps/keel/vellum_hip_dspark.hpp"

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace kps::keel;
using namespace kps::keel::quant;
using namespace kps::keel::hip_dspark;

struct SyntheticDSparkFixture {
  DSparkWeightsView w{};
  std::vector<uint16_t> embed_bf16;
  std::vector<uint16_t> unembed_bf16;
  std::vector<float> mask_embed;
  std::vector<float> final_norm;
  std::vector<uint16_t> ctx_fc_bf16;
  std::vector<float> ctx_norm;
  std::array<std::vector<uint16_t>, kDSparkLayers> w_qkv;
  std::array<std::vector<uint16_t>, kDSparkLayers> w_o;
  std::array<std::vector<uint16_t>, kDSparkLayers> w_gate;
  std::array<std::vector<uint16_t>, kDSparkLayers> w_up;
  std::array<std::vector<uint16_t>, kDSparkLayers> w_down;
  std::array<std::vector<float>, kDSparkLayers> attn_norm;
  std::array<std::vector<float>, kDSparkLayers> ffn_norm;
  std::array<std::vector<float>, kDSparkLayers> q_norm;
  std::array<std::vector<float>, kDSparkLayers> k_norm;
  std::vector<uint16_t> markov_in;
  std::vector<uint16_t> markov_h;
  std::vector<float> markov_bias;
  std::vector<uint16_t> markov_out;

  void build(uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
    auto fill_bf16 = [&](std::vector<uint16_t>& v, size_t n, float scale = 1.0f) {
      v.resize(n);
      for (uint16_t& x : v) x = f32_to_bf16(dist(rng) * scale);
    };
    auto fill_norm = [&](std::vector<float>& v, size_t n) {
      v.resize(n);
      for (float& x : v) x = 1.0f + dist(rng) * 0.1f;
    };

    // Scaled-down exact DSpark topology (3L: SWA/Full/SWA, 3:1 GQA, Half-RoPE, Block-8, Markov RNN).
    w.cfg.n_layers = 3;
    w.cfg.hidden = 32;
    w.cfg.inter = 64;
    w.cfg.n_q_heads = 6;
    w.cfg.n_kv_heads = 2;
    w.cfg.head_dim = 8;
    w.cfg.block_size = 8;
    w.cfg.markov_rank = 16;
    w.cfg.swa_window = 16;
    w.cfg.rope_theta = 10000.0f;
    w.cfg.layer_is_swa = {true, false, true};
    w.vocab_size = 128;
    w.rms_eps = 1e-6f;
    w.split_kv_threshold = 16;

    const int32_t D = w.cfg.hidden;
    const int32_t H = w.cfg.n_q_heads;
    const int32_t KV = w.cfg.n_kv_heads;
    const int32_t hd = w.cfg.head_dim;
    const int32_t inter = w.cfg.inter;
    const int32_t R = w.cfg.markov_rank;

    fill_bf16(embed_bf16, static_cast<size_t>(w.vocab_size * D));
    fill_bf16(unembed_bf16, static_cast<size_t>(w.vocab_size * D));
    mask_embed.resize(static_cast<size_t>(D));
    for (float& x : mask_embed) x = dist(rng);
    fill_norm(final_norm, static_cast<size_t>(D));
    fill_bf16(ctx_fc_bf16, static_cast<size_t>(D * 4 * D), 0.5f);
    fill_norm(ctx_norm, static_cast<size_t>(D));

    w.embed_bf16 = embed_bf16.data();
    w.unembed_bf16 = unembed_bf16.data();
    w.mask_embed = mask_embed.data();
    w.final_norm = final_norm.data();
    w.ctx_fc_bf16 = ctx_fc_bf16.data();
    w.ctx_norm = ctx_norm.data();

    for (int32_t l = 0; l < kDSparkLayers; ++l) {
      const size_t li = static_cast<size_t>(l);
      fill_bf16(w_qkv[li], static_cast<size_t>((H + 2 * KV) * hd * D), 0.5f);
      fill_bf16(w_o[li], static_cast<size_t>(D * H * hd), 0.5f);
      fill_bf16(w_gate[li], static_cast<size_t>(inter * D), 0.5f);
      fill_bf16(w_up[li], static_cast<size_t>(inter * D), 0.5f);
      fill_bf16(w_down[li], static_cast<size_t>(D * inter), 0.5f);
      fill_norm(attn_norm[li], static_cast<size_t>(D));
      fill_norm(ffn_norm[li], static_cast<size_t>(D));
      fill_norm(q_norm[li], static_cast<size_t>(hd));
      fill_norm(k_norm[li], static_cast<size_t>(hd));

      w.layers[li].w_qkv = w_qkv[li].data();
      w.layers[li].w_o = w_o[li].data();
      w.layers[li].w_gate = w_gate[li].data();
      w.layers[li].w_up = w_up[li].data();
      w.layers[li].w_down = w_down[li].data();
      w.layers[li].attn_norm = attn_norm[li].data();
      w.layers[li].ffn_norm = ffn_norm[li].data();
      w.layers[li].q_norm = q_norm[li].data();
      w.layers[li].k_norm = k_norm[li].data();
    }

    fill_bf16(markov_in, static_cast<size_t>(R * D), 0.5f);
    fill_bf16(markov_h, static_cast<size_t>(R * R), 0.5f);
    markov_bias.resize(static_cast<size_t>(R));
    for (float& x : markov_bias) x = dist(rng) * 0.1f;
    fill_bf16(markov_out, static_cast<size_t>(D * R), 0.5f);
    w.markov_in_bf16 = markov_in.data();
    w.markov_h_bf16 = markov_h.data();
    w.markov_bias = markov_bias.data();
    w.markov_out_bf16 = markov_out.data();
  }
};

void test_batched_vs_solo_bitwise_identical_and_split_kv() {
  SyntheticDSparkFixture fx;
  fx.build(20261207u);

  const int32_t D = fx.w.cfg.hidden;
  const int32_t kv_dim = fx.w.cfg.n_kv_heads * fx.w.cfg.head_dim;
  const int32_t R = fx.w.cfg.markov_rank;

  // Populate 4 heterogeneous slots with distinct context lengths {40, 5, 28, 19}.
  std::vector<DSparkSlotContext> slots(4);
  const std::array<int32_t, 4> ctx_lens{40, 5, 28, 19};
  std::mt19937 rng(999);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::array<std::vector<float>, 4> tap_bufs;
  for (auto& tb : tap_bufs) tb.resize(static_cast<size_t>(D));

  for (int32_t s = 0; s < 4; ++s) {
    slots[static_cast<size_t>(s)].allocate(64, kv_dim, R);
    for (int32_t p = 0; p < ctx_lens[static_cast<size_t>(s)]; ++p) {
      for (auto& tb : tap_bufs) {
        for (float& v : tb) v = dist(rng);
      }
      assert(host_scatter_dspark_context(
          fx.w, slots[static_cast<size_t>(s)], p,
          {tap_bufs[0].data(), tap_bufs[1].data(), tap_bufs[2].data(), tap_bufs[3].data()}));
    }
    for (float& v : slots[static_cast<size_t>(s)].frnn_init) v = dist(rng) * 0.2f;
  }

  // Unsorted heterogeneous K=4 batch {2, 0, 3, 1} mixing greedy and stochastic owners!
  VellumDSparkBatchRequest batch_req{};
  batch_req.count = 4;
  batch_req.owners[0] = VellumDSparkOwnerRequest{
      2, 17, 28, 3, {true, 0.0f, 64, {}}};
  batch_req.owners[1] = VellumDSparkOwnerRequest{
      0, 55, 40, 3, {false, 0.85f, 64, {0.13, 0.67, 0.91}}};
  batch_req.owners[2] = VellumDSparkOwnerRequest{
      3, 91, 19, 3, {false, 0.60f, 64, {0.42, 0.05, 0.77}}};
  batch_req.owners[3] = VellumDSparkOwnerRequest{
      1, 3, 5, 3, {true, 0.0f, 64, {}}};

  DSparkBatchRunner batch_runner;
  VellumDSparkBatchResult batch_out{};
  std::vector<std::vector<DSparkCandidateDist>> batch_dists;
  std::string err;
  assert(batch_runner.dspark_draft_many(
      fx.w, slots, batch_req, batch_out, err, &batch_dists, /*exact_split_override=*/8));
  assert(batch_out.count == 4);
  assert(!batch_out.graph_replayed);

  // Run 4 independent solo K=1 calls with matching split count=8 -> MUST BE BITWISE-IDENTICAL!
  for (int32_t si = 0; si < 4; ++si) {
    DSparkBatchRunner solo_runner;
    VellumDSparkBatchRequest solo_req{};
    solo_req.count = 1;
    solo_req.owners[0] = batch_req.owners[static_cast<size_t>(si)];
    VellumDSparkBatchResult solo_out{};
    std::vector<std::vector<DSparkCandidateDist>> solo_dists;
    assert(solo_runner.dspark_draft_many(
        fx.w, slots, solo_req, solo_out, err, &solo_dists, /*exact_split_override=*/8));

    const auto& br = batch_out.owners[static_cast<size_t>(si)];
    const auto& sr = solo_out.owners[0];
    assert(br.slot == sr.slot && br.n_drafted == sr.n_drafted && br.valid && sr.valid);
    for (int32_t t = 0; t < br.n_drafted; ++t) {
      assert(br.tokens[static_cast<size_t>(t)] == sr.tokens[static_cast<size_t>(t)]);
      const auto& bd = batch_dists[static_cast<size_t>(si)][static_cast<size_t>(t)];
      const auto& sd = solo_dists[0][static_cast<size_t>(t)];
      assert(bd.cand_ids == sd.cand_ids);
      assert(bd.probs.size() == sd.probs.size());
      double qsum = 0.0;
      for (size_t c = 0; c < bd.probs.size(); ++c) {
        assert(std::bit_cast<uint32_t>(bd.probs[c]) == std::bit_cast<uint32_t>(sd.probs[c]));
        qsum += static_cast<double>(bd.probs[c]);
      }
      assert(std::fabs(qsum - 1.0) < 1e-5);
    }
  }

  // Verify Split-KV numerical equivalence across Splits = 1, 4, 8, 16 (and NO returned-prefix gate).
  assert(select_dspark_full_splits(1, 33047) == 16);
  assert(select_dspark_full_splits(2, 33047) == 16);
  assert(select_dspark_full_splits(4, 33047) == 8);
  assert(select_dspark_full_splits(8, 33047) == 4);
  assert(select_dspark_full_splits(4, 1024) == 1);

  VellumDSparkBatchResult ref1{};
  std::vector<std::vector<DSparkCandidateDist>> dist1;
  assert(batch_runner.dspark_draft_many(fx.w, slots, batch_req, ref1, err, &dist1, 1));
  for (int32_t sp : {4, 8, 16}) {
    VellumDSparkBatchResult sp_out{};
    std::vector<std::vector<DSparkCandidateDist>> sp_dist;
    assert(batch_runner.dspark_draft_many(fx.w, slots, batch_req, sp_out, err, &sp_dist, sp));
    for (int32_t si = 0; si < 4; ++si) {
      for (int32_t t = 0; t < 3; ++t) {
        const auto& d_ref = dist1[static_cast<size_t>(si)][static_cast<size_t>(t)];
        const auto& d_sp = sp_dist[static_cast<size_t>(si)][static_cast<size_t>(t)];
        assert(d_ref.cand_ids[0] == d_sp.cand_ids[0]);
        for (size_t c = 0; c < d_ref.probs.size(); ++c) {
          assert(std::fabs(d_ref.probs[c] - d_sp.probs[c]) < 1e-5f);
        }
      }
    }
  }

  // Verify slot-permutation-invariant graph cache hits across {2,0,3,1} -> {3,1,2,0} -> {0,3,1,2}!
  DSparkBatchRunner perm_runner;
  const std::array<std::array<int32_t, 4>, 3> perms{{
      {2, 0, 3, 1},
      {3, 1, 2, 0},
      {0, 3, 1, 2},
  }};
  for (size_t p = 0; p < perms.size(); ++p) {
    VellumDSparkBatchRequest pr{};
    pr.count = 4;
    for (int32_t i = 0; i < 4; ++i) {
      const int32_t s = perms[p][static_cast<size_t>(i)];
      pr.owners[static_cast<size_t>(i)] =
          VellumDSparkOwnerRequest{s, 10 + s, ctx_lens[static_cast<size_t>(s)], 3, {true, 0.0f, 64, {}}};
    }
    VellumDSparkBatchResult po{};
    assert(perm_runner.dspark_draft_many(fx.w, slots, pr, po, err));
    assert(po.graph_replayed == (p > 0));
  }
  assert(perm_runner.graph_stats().hits == 2);
  assert(perm_runner.graph_stats().misses == 1);
  assert(perm_runner.graph_stats().ptr_gen_invalidations == 0);

  // Pointer-table rebuild bumps ptr_gen -> automatic invalidation.
  perm_runner.set_ptr_gen(perm_runner.ptr_gen() + 1u);
  VellumDSparkBatchResult after_bump{};
  assert(perm_runner.dspark_draft_many(fx.w, slots, batch_req, after_bump, err));
  assert(!after_bump.graph_replayed);
  assert(perm_runner.graph_stats().ptr_gen_invalidations == 1);
}

void test_inkwell_dspark_v2_markov_swa_and_paged_global() {
  using namespace kps::keel;
  using namespace kps::keel::hip_dspark;

  {
    DSparkGlobalKvPool default_pool;
    default_pool.allocate(kDSparkDefaultGlobalPoolTokens, 16, kDSparkGlobalPageSize);
    assert(default_pool.total_pages == 7812);
    assert(default_pool.free_page_count() == 7812);
  }

  constexpr int32_t D = 16;
  constexpr int32_t H = 4;
  constexpr int32_t KV = 2;
  constexpr int32_t hd = 16;
  constexpr int32_t inter = 24;
  constexpr int32_t R = 8;
  constexpr int32_t V_padded = 40;
  constexpr int32_t V_unpadded = 32;
  constexpr int32_t n_layers = 5;
  constexpr int32_t n_taps = 8;
  constexpr int32_t max_draft = 3;

  struct V2Fixture {
    DSparkWeightsView w{};
    std::vector<uint16_t> embed, unembed, joint_proj, markov_w1, markov_w2;
    std::vector<float> token_embd_norm, mask_embed, final_norm, markov_ctx_norm, markov_ctx_mix;
    std::vector<float> joint_proj_bias, markov_w2_bias;
    struct LBuf {
      std::vector<uint16_t> w_qkv, w_k_ctx, w_v_ctx, w_o, w_gate, w_up, w_down;
      std::vector<float> attn_norm, ffn_norm, q_norm, k_norm, k_ctx_norm, ctx_norm, ctx_mix;
    };
    std::array<LBuf, 5> lbufs{};
  } fx;

  auto fill_bf16 = [](std::vector<uint16_t>& buf, size_t n, uint32_t seed, float scale) {
    buf.resize(n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (size_t i = 0; i < n; ++i) buf[i] = quant::f32_to_bf16(dist(rng));
  };

  fx.w.cfg.n_layers = n_layers;
  fx.w.cfg.hidden = D;
  fx.w.cfg.inter = inter;
  fx.w.cfg.n_q_heads = H;
  fx.w.cfg.n_kv_heads = KV;
  fx.w.cfg.head_dim = hd;
  fx.w.cfg.rope_dims = hd;
  fx.w.cfg.swa_window = 5;
  fx.w.cfg.block_size = 8;
  fx.w.cfg.markov_rank = R;
  fx.w.cfg.rope_theta = 1000000.0f;
  fx.w.cfg.is_inkwell_v2 = true;
  fx.w.cfg.has_markov_context = true;
  fx.w.cfg.n_taps = n_taps;
  fx.w.cfg.vocab_padded = V_padded;
  fx.w.cfg.vocab_unpadded = V_unpadded;
  fx.w.cfg.logit_softcap = 30.0f;
  fx.w.cfg.all_layer_is_swa = {true, true, false, true, true, true, true, true};
  fx.w.cfg.target_taps = {5, 11, 17, 23, 29, 35, 41, 48};
  fx.w.vocab_size = V_padded;
  fx.w.markov_w2_vocab = V_unpadded;
  fx.w.rms_eps = 1e-6f;
  fx.w.split_kv_threshold = 4;

  fill_bf16(fx.embed, static_cast<size_t>(V_padded * D), 101, 0.3f);
  fill_bf16(fx.unembed, static_cast<size_t>(V_padded * D), 102, 0.3f);
  fill_bf16(fx.joint_proj, static_cast<size_t>(3 * R * (2 * R + 2 * D)), 103, 0.1f);
  fill_bf16(fx.markov_w1, static_cast<size_t>(V_padded * R), 104, 0.25f);
  fill_bf16(fx.markov_w2, static_cast<size_t>(V_unpadded * R), 105, 0.2f);
  fx.token_embd_norm.assign(D, 1.15f);
  fx.final_norm.assign(D, 1.0f);
  fx.markov_ctx_norm.assign(D, 1.0f);
  fx.markov_ctx_mix.assign(n_taps, 1.0f / static_cast<float>(n_taps));
  fx.joint_proj_bias.assign(static_cast<size_t>(3 * R), 0.05f);
  fx.markov_w2_bias.assign(V_unpadded, 0.0f);
  fx.mask_embed.resize(static_cast<size_t>(7 * D));
  for (int32_t r = 0; r < 7; ++r) {
    for (int32_t d = 0; d < D; ++d) {
      fx.mask_embed[static_cast<size_t>(r * D + d)] = 0.05f * static_cast<float>(r + 1);
    }
  }

  fx.w.embed_bf16 = fx.embed.data();
  fx.w.unembed_bf16 = fx.unembed.data();
  fx.w.token_embd_norm = fx.token_embd_norm.data();
  fx.w.mask_embed = fx.mask_embed.data();
  fx.w.final_norm = fx.final_norm.data();
  fx.w.markov_ctx_norm = fx.markov_ctx_norm.data();
  fx.w.markov_ctx_mix = fx.markov_ctx_mix.data();
  fx.w.joint_proj_bf16 = fx.joint_proj.data();
  fx.w.joint_proj_bias = fx.joint_proj_bias.data();
  fx.w.markov_w1_bf16 = fx.markov_w1.data();
  fx.w.markov_w2_bf16 = fx.markov_w2.data();
  fx.w.markov_w2_bias = fx.markov_w2_bias.data();

  const int32_t q_dim = H * hd;
  const int32_t kv_dim = KV * hd;
  for (int32_t l = 0; l < n_layers; ++l) {
    auto& lb = fx.lbufs[static_cast<size_t>(l)];
    fill_bf16(lb.w_qkv, static_cast<size_t>((q_dim + 2 * kv_dim) * D), 200u + l * 10u, 0.12f);
    fill_bf16(lb.w_k_ctx, static_cast<size_t>(kv_dim * D), 201u + l * 10u, 0.12f);
    fill_bf16(lb.w_v_ctx, static_cast<size_t>(kv_dim * D), 202u + l * 10u, 0.12f);
    fill_bf16(lb.w_o, static_cast<size_t>(D * q_dim), 203u + l * 10u, 0.12f);
    fill_bf16(lb.w_gate, static_cast<size_t>(inter * D), 204u + l * 10u, 0.12f);
    fill_bf16(lb.w_up, static_cast<size_t>(inter * D), 205u + l * 10u, 0.12f);
    fill_bf16(lb.w_down, static_cast<size_t>(D * inter), 206u + l * 10u, 0.12f);
    lb.attn_norm.assign(D, 1.0f);
    lb.ffn_norm.assign(D, 1.0f);
    lb.q_norm.assign(hd, 1.0f);
    lb.k_norm.assign(hd, 1.0f);
    lb.k_ctx_norm.assign(hd, 1.0f);
    lb.ctx_norm.assign(D, 1.0f);
    lb.ctx_mix.resize(n_taps);
    for (int32_t t = 0; t < n_taps; ++t) {
      lb.ctx_mix[static_cast<size_t>(t)] = (t % 2 == 0) ? 0.3f : -0.1f;
    }

    auto& lw = fx.w.layers[static_cast<size_t>(l)];
    lw.w_qkv = lb.w_qkv.data();
    lw.w_k_ctx = lb.w_k_ctx.data();
    lw.w_v_ctx = lb.w_v_ctx.data();
    lw.w_o = lb.w_o.data();
    lw.w_gate = lb.w_gate.data();
    lw.w_up = lb.w_up.data();
    lw.w_down = lb.w_down.data();
    lw.attn_norm = lb.attn_norm.data();
    lw.ffn_norm = lb.ffn_norm.data();
    lw.q_norm = lb.q_norm.data();
    lw.k_norm = lb.k_norm.data();
    lw.k_ctx_norm = lb.k_ctx_norm.data();
    lw.ctx_norm = lb.ctx_norm.data();
    lw.ctx_mix = lb.ctx_mix.data();
  }

  DSparkGlobalKvPool gpool;
  gpool.allocate(64, kv_dim, /*page_sz=*/4);
  const int32_t init_free = gpool.free_page_count();
  assert(init_free == 16);

  std::vector<DSparkSlotContext> slots(2);
  const std::span<const bool> is_swa(fx.w.cfg.all_layer_is_swa.data(), n_layers);
  for (auto& sl : slots) {
    sl.allocate_v2(/*max_ctx_tokens=*/64, /*swa_cap=*/12, kv_dim, D, R, n_layers, is_swa, &gpool);
    assert(sl.ctx_k_bf16[2].empty() && sl.ctx_v_bf16[2].empty());
    assert(!sl.ctx_k_bf16[0].empty() && !sl.ctx_k_bf16[4].empty());
  }

  std::array<std::vector<float>, n_taps> tap_vecs;
  for (int32_t t = 0; t < n_taps; ++t) tap_vecs[static_cast<size_t>(t)].resize(D);
  for (int32_t si = 0; si < 2; ++si) {
    const int32_t len = (si == 0) ? 15 : 10;
    for (int32_t pos = 0; pos < len; ++pos) {
      std::array<const float*, n_taps> tptrs{};
      for (int32_t t = 0; t < n_taps; ++t) {
        for (int32_t d = 0; d < D; ++d) {
          tap_vecs[static_cast<size_t>(t)][static_cast<size_t>(d)] =
              std::sin(0.13f * static_cast<float>((si + 1) * 31 + pos * 7 + t * 3 + d));
        }
        tptrs[static_cast<size_t>(t)] = tap_vecs[static_cast<size_t>(t)].data();
      }
      assert(host_scatter_dspark_context_v2(fx.w, slots[static_cast<size_t>(si)], pos, tptrs));
    }
  }
  assert(gpool.free_page_count() == init_free - 7);

  DSparkBatchRunner runner;
  VellumDSparkBatchRequest breq{};
  breq.count = 2;
  breq.owners[0] = VellumDSparkOwnerRequest{0, 5, 15, max_draft, {false, 0.7f, 64, {0.15, 0.45, 0.75}}};
  breq.owners[1] = VellumDSparkOwnerRequest{1, 9, 10, max_draft, {true, 0.0f, 64, {}}};
  std::string err;
  VellumDSparkBatchResult bout{};
  std::vector<std::vector<DSparkCandidateDist>> bdist;
  assert(runner.dspark_draft_many(fx.w, slots, breq, bout, err, &bdist, 1));
  assert(bout.count == 2);

  for (int32_t si = 0; si < 2; ++si) {
    VellumDSparkBatchRequest sreq{};
    sreq.count = 1;
    sreq.owners[0] = breq.owners[static_cast<size_t>(si)];
    VellumDSparkBatchResult sout{};
    std::vector<std::vector<DSparkCandidateDist>> sdist;
    assert(runner.dspark_draft_many(fx.w, slots, sreq, sout, err, &sdist, 1));
    assert(sout.owners[0].tokens == bout.owners[static_cast<size_t>(si)].tokens);
    assert(sdist[0][0].cand_ids.size() <= 64);
    for (int32_t t = 0; t < max_draft; ++t) {
      assert(sdist[0][static_cast<size_t>(t)].cand_ids ==
             bdist[static_cast<size_t>(si)][static_cast<size_t>(t)].cand_ids);
      for (size_t c = 0; c < sdist[0][static_cast<size_t>(t)].probs.size(); ++c) {
        assert(std::fabs(sdist[0][static_cast<size_t>(t)].probs[c] -
                         bdist[static_cast<size_t>(si)][static_cast<size_t>(t)].probs[c]) < 1e-6f);
      }
    }
  }
  VellumDSparkBatchResult bout8{};
  assert(runner.dspark_draft_many(fx.w, slots, breq, bout8, err, nullptr, 8));
  assert(bout8.owners[0].tokens == bout.owners[0].tokens);
  assert(bout8.owners[1].tokens == bout.owners[1].tokens);

  {
    std::fill(fx.unembed.begin(), fx.unembed.end(), quant::f32_to_bf16(0.0f));
    std::fill(fx.markov_w2.begin(), fx.markov_w2.end(), quant::f32_to_bf16(0.0f));
    std::fill(fx.markov_w2_bias.begin(), fx.markov_w2_bias.end(), -100.0f);
    fx.markov_w2_bias[7] = -39.0f;
    fx.markov_w2_bias[9] = 15.0f;
    VellumDSparkBatchRequest greq{};
    greq.count = 1;
    greq.owners[0] = VellumDSparkOwnerRequest{1, 2, 10, 1, {true, 0.0f, 64, {}}};
    VellumDSparkBatchResult gout{};
    std::vector<std::vector<DSparkCandidateDist>> gdist;
    assert(runner.dspark_draft_many(fx.w, slots, greq, gout, err, &gdist, 1));
    assert(gout.owners[0].tokens[0] == 9);
    for (int32_t id : gdist[0][0].cand_ids) {
      assert(id >= 0 && id < V_unpadded);
    }
  }

  slots[0].trim_and_free_pages(4);
  assert(gpool.free_page_count() == init_free - 4);
  slots[0].reset();
  slots[1].reset();
  assert(gpool.free_page_count() == init_free);
}

}  // namespace

int main() {
  test_batched_vs_solo_bitwise_identical_and_split_kv();
  test_inkwell_dspark_v2_markov_swa_and_paged_global();
  std::puts("vellum_hip_dspark_test: ALL PASS");
  return 0;
}
