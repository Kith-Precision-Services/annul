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

}  // namespace

int main() {
  test_batched_vs_solo_bitwise_identical_and_split_kv();
  std::puts("vellum_hip_dspark_test: ALL PASS");
  return 0;
}
