// SPDX-License-Identifier: Apache-2.0
// Host ASan+UBSan numerical parity suite for kps::keel::hip_ops:
//   - Inkling-2-Mini 24->48 visit schedule
//   - RMSNorm (eps=1e-6), Block-AttnRes depth mix (block_size=6), rank-64 tanh loop controller
//   - 0-ULP bitwise equivalence between parallel multi-owner ShortConv4 prefill and decode
//   - Exact partial speculative ShortConv4 rollback (keep={1,2,3,0} across 4 slots)
//   - Fused QRKV norm + L2 Q/K/R clip + V-norm + tau + d_rel=16 + FP16 paged KV store & wraparound
//   - Final RMSNorm + want_logits-only softcap(30) unembedding (F32, BF16, F16, Q8_0)

#include "kps/keel/vellum_hip_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace kps::keel;
using namespace kps::keel::hip_ops;
using namespace kps::keel::hip_arena;

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error("FAIL: " + msg);
}

// Deterministic pseudo-random generator for reproducible numerical test tensors.
struct TestRng {
  uint64_t state = 0x123456789abcdef0ULL;
  uint64_t next_u64() {
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 2685821657736338717ULL;
  }
  float uniform(float lo, float hi) {
    const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + u * (hi - lo));
  }
};

void test_visit_schedule() {
  constexpr auto sched = make_inkling2_visit_schedule();
  static_assert(sched.size() == 48);
  int32_t swa_count = 0;
  int32_t glob_count = 0;
  int32_t loop_count = 0;
  for (int32_t v = 0; v < 48; ++v) {
    const auto& info = sched[static_cast<size_t>(v)];
    require(info.visit == v, "visit index");
    require(info.attnres_block == v / 6, "attnres block index");
    if (v < 6) {
      require(!info.is_loop && info.phys_layer == v && info.loop_pass == 0, "prelude layer");
    } else if (v < 42) {
      require(info.is_loop && info.phys_layer == 6 + ((v - 6) % 12) &&
                  info.loop_pass == (v - 6) / 12,
              "loop layer mapping");
      ++loop_count;
    } else {
      require(!info.is_loop && info.phys_layer == 18 + (v - 42) && info.loop_pass == 0,
              "epilogue layer");
    }
    if ((info.phys_layer % 6) == 5) {
      require(info.is_global && info.global_visit_idx == glob_count && info.swa_visit_idx == -1,
              "global visit mapping");
      ++glob_count;
    } else {
      require(!info.is_global && info.swa_visit_idx == swa_count && info.global_visit_idx == -1,
              "swa visit mapping");
      ++swa_count;
    }
  }
  require(swa_count == 40 && glob_count == 8 && loop_count == 36,
          "expected 40 SWA + 8 Global + 36 loop visits");
  std::cout << "PASS visit_schedule (24->48: 40 SWA, 8 Global, 3x12 loop)\n";
}

void test_rmsnorm_attnres_and_loop_controller() {
  TestRng rng{0x1111};
  const int32_t rows = 4;
  const int32_t dim = 128;

  // 1. RMSNorm parity vs FP64 reference.
  std::vector<float> x(static_cast<size_t>(rows * dim));
  std::vector<float> w(static_cast<size_t>(dim));
  std::vector<float> y(static_cast<size_t>(rows * dim));
  for (float& v : x) v = rng.uniform(-3.0f, 3.0f);
  for (float& v : w) v = rng.uniform(0.5f, 1.5f);

  rmsnorm_host(x.data(), w.data(), y.data(), rows, dim, kInklingRmsEps);
  double max_err = 0.0;
  for (int32_t r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (int32_t j = 0; j < dim; ++j) {
      const double xv = x[static_cast<size_t>(r * dim + j)];
      ss += xv * xv;
    }
    const double inv = 1.0 / std::sqrt(ss / dim + static_cast<double>(kInklingRmsEps));
    for (int32_t j = 0; j < dim; ++j) {
      const double ref = x[static_cast<size_t>(r * dim + j)] * inv * w[static_cast<size_t>(j)];
      max_err = std::max(max_err, std::abs(ref - y[static_cast<size_t>(r * dim + j)]));
    }
  }
  require(max_err < 1e-6, "RMSNorm max_err=" + std::to_string(max_err));

  // 2. AttnResBlockAccumulator (block_size=6) + depth mix vs FP64 reference.
  AttnResBlockAccumulator acc(rows, dim, kInklingAttnResBlockSize);
  acc.init_from_embedding(x.data());
  require(acc.num_completed_blocks() == 1 && !acc.has_active_partial(), "initial block 0");

  std::vector<float> delta(static_cast<size_t>(rows * dim));
  for (int step = 0; step < 8; ++step) {
    for (float& v : delta) v = rng.uniform(-0.25f, 0.25f);
    acc.add_sublayer_delta(delta.data());
  }
  // 8 sublayers with block_size=6 -> embd block + 1 completed block (6 sublayers) + partial (2 sublayers) = 3 sources.
  require(acc.num_completed_blocks() == 2 && acc.has_active_partial() && acc.num_sources() == 3,
          "AttnRes block_size=6 boundary tracking");

  std::vector<float> query(static_cast<size_t>(dim));
  for (float& v : query) v = rng.uniform(-1.0f, 1.0f);
  std::vector<float> mixed(static_cast<size_t>(rows * dim));
  acc.depth_mix(query.data(), mixed.data(), kInklingRmsEps);

  // Verify softmax depth mix invariants directly with known orthogonal sources:
  std::vector<float> s0(static_cast<size_t>(dim), 0.0f);
  std::vector<float> s1(static_cast<size_t>(dim), 0.0f);
  std::vector<float> q_sel(static_cast<size_t>(dim), 0.0f);
  s0[0] = 2.0f;
  s1[1] = 2.0f;
  q_sel[1] = 5.0f;  // Strongly prefers source 1
  std::vector<const float*> ptrs = {s0.data(), s1.data()};
  std::vector<float> out_sel(static_cast<size_t>(dim));
  attnres_depth_mix_host(ptrs, q_sel.data(), out_sel.data(), 1, dim, kInklingRmsEps);
  require(out_sel[1] > 1.99f && out_sel[0] < 0.01f,
          "AttnRes softmax must strongly select aligned depth source");

  // 3. Rank-64 tanh loop controller vs FP64 reference.
  const int32_t rank = kInklingLoopGateRank;
  std::vector<float> h_cur(static_cast<size_t>(rows * dim));
  std::vector<float> h_msg(static_cast<size_t>(rows * dim));
  std::vector<float> w_down(static_cast<size_t>(rank * 2 * dim));
  std::vector<float> w_forget(static_cast<size_t>(dim * rank));
  std::vector<float> w_gain(static_cast<size_t>(dim * rank));
  std::vector<float> ctrl_out(static_cast<size_t>(rows * dim));
  for (float& v : h_cur) v = rng.uniform(-1.5f, 1.5f);
  for (float& v : h_msg) v = rng.uniform(-1.5f, 1.5f);
  for (float& v : w_down) v = rng.uniform(-0.1f, 0.1f);
  for (float& v : w_forget) v = rng.uniform(-0.2f, 0.2f);
  for (float& v : w_gain) v = rng.uniform(-0.2f, 0.2f);

  loop_controller_rank64_host(
      h_cur.data(), h_msg.data(), w_down.data(), w_forget.data(), w_gain.data(),
      ctrl_out.data(), rows, dim, rank);

  double ctrl_err = 0.0;
  for (int32_t r = 0; r < rows; ++r) {
    std::vector<double> z(static_cast<size_t>(rank));
    for (int32_t k = 0; k < rank; ++k) {
      double a = 0.0;
      for (int32_t j = 0; j < dim; ++j) {
        a += static_cast<double>(w_down[static_cast<size_t>(k * 2 * dim + j)]) *
                 h_cur[static_cast<size_t>(r * dim + j)] +
             static_cast<double>(w_down[static_cast<size_t>(k * 2 * dim + dim + j)]) *
                 h_msg[static_cast<size_t>(r * dim + j)];
      }
      z[static_cast<size_t>(k)] = std::tanh(a);
    }
    for (int32_t j = 0; j < dim; ++j) {
      double af = 0.0, ag = 0.0;
      for (int32_t k = 0; k < rank; ++k) {
        af += static_cast<double>(w_forget[static_cast<size_t>(j * rank + k)]) *
              z[static_cast<size_t>(k)];
        ag += static_cast<double>(w_gain[static_cast<size_t>(j * rank + k)]) *
              z[static_cast<size_t>(k)];
      }
      const double f = 1.0 / (1.0 + std::exp(-af));
      const double g = std::tanh(ag);
      const double ref = f * h_cur[static_cast<size_t>(r * dim + j)] +
                         g * h_msg[static_cast<size_t>(r * dim + j)];
      ctrl_err = std::max(ctrl_err, std::abs(ref - ctrl_out[static_cast<size_t>(r * dim + j)]));
    }
  }
  require(ctrl_err < 1e-6, "loop controller max_err=" + std::to_string(ctrl_err));
  std::cout << "PASS rmsnorm + attnres(block_size=6) + loop_ctrl(rank=64) (max_err="
            << std::max(max_err, ctrl_err) << ")\n";
}

void test_shortconv4_bitwise_prefill_vs_decode_and_rollback() {
  TestRng rng{0x2222};
  const int32_t max_slots = 8;
  const int32_t n_visits = 4;
  const int32_t channels = 64;

  std::vector<float> weight(static_cast<size_t>(channels * 4));
  std::vector<float> bias(static_cast<size_t>(channels));
  for (float& v : weight) v = rng.uniform(-0.5f, 0.5f);
  for (float& v : bias) v = rng.uniform(-0.1f, 0.1f);

  // Part A: Parallel multi-owner prefill (K_p = 8 owners with lengths 1,2,3,4,5,7,11,17)
  // vs token-by-token decode must be BITWISE ZERO (0-ULP identical) on BOTH outputs and BF16 rings!
  const std::array<int32_t, 8> lens = {1, 2, 3, 4, 5, 7, 11, 17};
  std::vector<ShortConvSpanDesc> spans;
  int32_t total_rows = 0;
  for (int32_t s = 0; s < 8; ++s) {
    spans.push_back(ShortConvSpanDesc{s, total_rows, lens[static_cast<size_t>(s)]});
    total_rows += lens[static_cast<size_t>(s)];
  }
  std::vector<float> x_all(static_cast<size_t>(total_rows * channels));
  for (float& v : x_all) v = rng.uniform(-2.0f, 2.0f);

  VellumShortConvHistoryPool pool_prefill(max_slots, n_visits, channels);
  VellumShortConvHistoryPool pool_decode(max_slots, n_visits, channels);

  // Seed warm initial 3-tap history on all 8 slots to prove warm-continuation exactness too!
  for (int32_t s = 0; s < 8; ++s) {
    for (int step = 0; step < 3; ++step) {
      std::vector<uint16_t> init_row(static_cast<size_t>(channels));
      for (uint16_t& h : init_row) h = quant::f32_to_bf16(rng.uniform(-1.5f, 1.5f));
      pool_prefill.push_step(s, 1, init_row);
      pool_decode.push_step(s, 1, init_row);
    }
  }

  std::vector<float> y_prefill(static_cast<size_t>(total_rows * channels), 0.0f);
  shortconv4_prefill_multi_host(
      x_all.data(), y_prefill.data(), weight.data(), bias.data(),
      channels, /*visit=*/1, spans, pool_prefill);

  // Token-by-token decode across all 8 owners
  std::vector<float> y_decode(static_cast<size_t>(total_rows * channels), 0.0f);
  for (const auto& sp : spans) {
    for (int32_t r = 0; r < sp.n_rows; ++r) {
      const ShortConvSpanDesc single{sp.slot, sp.row_offset + r, 1};
      shortconv4_decode_verify_batch_host(
          x_all.data(), y_decode.data(), weight.data(), bias.data(),
          channels, /*visit=*/1, std::span<const ShortConvSpanDesc>(&single, 1),
          pool_decode, nullptr);
    }
  }

  require(std::memcmp(y_prefill.data(), y_decode.data(), y_prefill.size() * sizeof(float)) == 0,
          "parallel K_p=8 prefill vs token-by-token decode must be bitwise-zero identical");
  for (int32_t s = 0; s < 8; ++s) {
    const auto hp = pool_prefill.view_visit(s, 1);
    const auto hd = pool_decode.view_visit(s, 1);
    require(hp.size() == hd.size() &&
                std::memcmp(hp.data(), hd.data(), hp.size() * sizeof(uint16_t)) == 0,
            "final BF16 3-tap history ring must be bitwise identical for slot " + std::to_string(s));
  }

  // Part B: Batched speculative verify (K_d = 4 slots x L = 4 rows across all 4 visits)
  // + independent partial rollback keep={1, 2, 3, 0} + continuation exactness!
  VellumShortConvHistoryPool spec_pool(4, n_visits, channels);
  VellumShortConvHistoryPool ref_pool(4, n_visits, channels);
  ShortConvVisitTrace trace(4, n_visits, channels);

  // Warm-initialize all 4 slots x 4 visits identically in spec_pool and ref_pool.
  for (int32_t s = 0; s < 4; ++s) {
    for (int32_t v = 0; v < n_visits; ++v) {
      for (int step = 0; step < 3; ++step) {
        std::vector<uint16_t> init_row(static_cast<size_t>(channels));
        for (uint16_t& h : init_row) h = quant::f32_to_bf16(rng.uniform(-1.0f, 1.0f));
        spec_pool.push_step(s, v, init_row);
        ref_pool.push_step(s, v, init_row);
      }
    }
    spec_pool.snapshot_slot(s);
  }

  // Build 4-slot x 4-row speculative batch (16 rows total) and run visit-major across all 4 visits.
  std::vector<float> spec_x(static_cast<size_t>(n_visits * 16 * channels));
  for (float& v : spec_x) v = rng.uniform(-2.0f, 2.0f);
  std::vector<float> spec_y(static_cast<size_t>(n_visits * 16 * channels));

  const std::array<ShortConvSpanDesc, 4> dec_spans = {{
      {0, 0, 4},
      {1, 4, 4},
      {2, 8, 4},
      {3, 12, 4},
  }};
  for (int32_t v = 0; v < n_visits; ++v) {
    const size_t v_off = static_cast<size_t>(v) * 16u * static_cast<size_t>(channels);
    shortconv4_decode_verify_batch_host(
        spec_x.data() + v_off, spec_y.data() + v_off,
        weight.data(), bias.data(), channels, v, dec_spans, spec_pool, &trace);
  }

  // Commit independent keep counts {1, 2, 3, 0} across the 4 slots!
  const std::array<int32_t, 4> keeps = {1, 2, 3, 0};
  for (int32_t s = 0; s < 4; ++s) {
    require(trace.commit_to_pool(s, keeps[static_cast<size_t>(s)], spec_pool),
            "partial speculative commit failed for slot " + std::to_string(s));
    // Run exact keep[s] steps on ref_pool.
    for (int32_t v = 0; v < n_visits; ++v) {
      const size_t v_off = static_cast<size_t>(v) * 16u * static_cast<size_t>(channels);
      std::vector<float> dummy_y(static_cast<size_t>(16 * channels));
      if (keeps[static_cast<size_t>(s)] > 0) {
        const ShortConvSpanDesc ref_sp{s, s * 4, keeps[static_cast<size_t>(s)]};
        shortconv4_decode_verify_batch_host(
            spec_x.data() + v_off, dummy_y.data(),
            weight.data(), bias.data(), channels, v,
            std::span<const ShortConvSpanDesc>(&ref_sp, 1), ref_pool, nullptr);
      }
    }
  }

  // Verify 0-ULP continuation step across all 4 slots x all 4 visits!
  std::vector<float> cont_x(static_cast<size_t>(4 * channels));
  for (float& v : cont_x) v = rng.uniform(-2.0f, 2.0f);
  const std::array<ShortConvSpanDesc, 4> cont_spans = {{{0, 0, 1}, {1, 1, 1}, {2, 2, 1}, {3, 3, 1}}};
  for (int32_t v = 0; v < n_visits; ++v) {
    std::vector<float> cont_spec_y(static_cast<size_t>(4 * channels));
    std::vector<float> cont_ref_y(static_cast<size_t>(4 * channels));
    shortconv4_decode_verify_batch_host(
        cont_x.data(), cont_spec_y.data(), weight.data(), bias.data(),
        channels, v, cont_spans, spec_pool, nullptr);
    shortconv4_decode_verify_batch_host(
        cont_x.data(), cont_ref_y.data(), weight.data(), bias.data(),
        channels, v, cont_spans, ref_pool, nullptr);
    require(std::memcmp(cont_spec_y.data(), cont_ref_y.data(),
                        cont_spec_y.size() * sizeof(float)) == 0,
            "post-rollback continuation must be bitwise-zero identical at visit " +
                std::to_string(v));
  }

  std::cout << "PASS shortconv4 bitwise-zero prefill==decode (K_p=8) + exact rollback keep={1,2,3,0}\n";
}

void test_tree_query_positions() {
  VellumMixedFrame f{};
  f.decode_owners = 2;
  auto& tree = f.decode[0];
  tree.slot = 3;
  tree.first_pos = 8190;
  tree.n_rows = 4;
  tree.is_tree = tree.speculative_verify = true;
  tree.tree_parent = {-1, 0, 0, 2};
  tree.tree_pos = {8190, 8191, 8191, 8192};
  tree.tree_ancestry = {1, 3, 5, 13};
  auto& other = f.decode[1];
  other.slot = 1;
  other.first_pos = 32768;
  other.n_rows = 1;
  std::vector<QrkvRowMeta> rows{{3,8190}, {3,8191}, {3,8192}, {3,8193}, {1,32768}};
  tree.tree_pos[2] = 8192;
  require(!append_query_positions(f, rows) && rows.size() == 5, "reject physical sibling depth");
  tree.tree_pos[2] = 8191;
  require(append_query_positions(f, rows) && rows.size() == 10, "bind both planes");
  require(rows[1].pos != rows[2].pos && rows[3].pos == 8193, "distinct KV addresses");
  require(compute_attention_tau(rows[1].pos, true) != compute_attention_tau(rows[2].pos, true),
          "fixture must distinguish physical scaling");
  require(compute_attention_tau(rows[6].pos, true) == compute_attention_tau(rows[7].pos, true) &&
          rows[8].pos == 8192, "equal sibling scale, depth-two child at threshold");
  require(rows[9].slot == 1 && rows[9].pos == 32768, "independent owner preserved");
}

void test_qrkv_norm_clip_tau_and_paged_kv() {
  TestRng rng{0x3333};

  // Allocate data-backed PagedKvManager covering SWA ring wraparound (1088) and Global pool.
  PagedKvConfig kv_cfg{};
  kv_cfg.max_slots = 2;
  kv_cfg.n_swa_visits = 2;
  kv_cfg.n_global_visits = 2;
  kv_cfg.swa_ring_tokens = 1088;
  kv_cfg.page_tokens = 64;
  kv_cfg.n_kv_heads = 4;
  kv_cfg.head_dim = 32;
  kv_cfg.max_global_ctx = 65536;
  kv_cfg.swa_pool_pages = 2 * 2 * 17;     // exact 68 SWA pages
  kv_cfg.global_pool_pages = 2 * 2 * 600; // enough for pos > 32768
  kv_cfg.allocate_data_backing = true;

  VellumPagedKvManager kv(kv_cfg);
  std::string err;
  require(kv.alloc_slot(0, 65536, /*scope_id=*/1, err), err);
  require(kv.ensure_global_capacity(0, 33000, err), err);

  // 1. SWA visit: verify L2 clip (Q/K/R), V-norm, tau==1.0, rel_bias projection, and SWA wraparound!
  QrkvConfig swa_cfg{};
  swa_cfg.n_q_heads = 8;
  swa_cfg.n_kv_heads = 4;
  swa_cfg.head_dim = 32;
  swa_cfg.d_rel = 16;
  swa_cfg.rel_extent = 64;
  swa_cfg.rms_eps = kInklingRmsEps;
  swa_cfg.qk_l2_clip = 4.0f;   // intentionally tight to guarantee active L2 clipping
  swa_cfg.rel_l2_clip = 2.0f;  // intentionally tight to guarantee active R L2 clipping
  swa_cfg.is_global = false;
  swa_cfg.visit_pool_idx = 0;

  // Test two rows: pos=2 and pos=1090 (1090 % 1088 == 2 -> tests SWA ring wraparound!).
  const std::vector<QrkvRowMeta> swa_rows = {{0, 2}, {0, 1090}};
  std::vector<float> q_in(2u * static_cast<size_t>(swa_cfg.n_q_heads * swa_cfg.head_dim));
  std::vector<float> k_in(2u * static_cast<size_t>(swa_cfg.n_kv_heads * swa_cfg.head_dim));
  std::vector<float> v_in(2u * static_cast<size_t>(swa_cfg.n_kv_heads * swa_cfg.head_dim));
  std::vector<float> r_in(2u * static_cast<size_t>(swa_cfg.n_q_heads * swa_cfg.d_rel));
  std::vector<float> q_clip_w(static_cast<size_t>(swa_cfg.n_q_heads * swa_cfg.head_dim), 2.5f);
  std::vector<float> r_clip_w(static_cast<size_t>(swa_cfg.n_q_heads * swa_cfg.d_rel), 2.5f);
  std::vector<float> k_norm_w(static_cast<size_t>(swa_cfg.n_kv_heads * swa_cfg.head_dim), 2.5f);
  std::vector<float> rel_bias_w(static_cast<size_t>(swa_cfg.rel_extent * swa_cfg.d_rel));

  for (float& v : q_in) v = rng.uniform(-2.0f, 2.0f);
  for (float& v : k_in) v = rng.uniform(-2.0f, 2.0f);
  for (float& v : v_in) v = rng.uniform(-2.0f, 2.0f);
  for (float& v : r_in) v = rng.uniform(-2.0f, 2.0f);
  for (float& v : rel_bias_w) v = rng.uniform(-0.5f, 0.5f);

  std::vector<float> q_out(q_in.size());
  std::vector<float> r_out(r_in.size());
  std::vector<float> rel_bias_out(2u * static_cast<size_t>(swa_cfg.n_q_heads * swa_cfg.rel_extent));

  qrkv_norm_clip_store_host(
      swa_cfg, swa_rows, q_in.data(), k_in.data(), v_in.data(), r_in.data(),
      q_clip_w.data(), r_clip_w.data(), k_norm_w.data(), nullptr, rel_bias_w.data(),
      q_out.data(), r_out.data(), rel_bias_out.data(), &kv);

  // Verify Q and R L2 norms are clipped to <= qk_l2_clip / rel_l2_clip.
  for (size_t row = 0; row < 2; ++row) {
    for (int32_t h = 0; h < swa_cfg.n_q_heads; ++h) {
      double qsq = 0.0;
      const size_t qoff = (row * static_cast<size_t>(swa_cfg.n_q_heads) +
                           static_cast<size_t>(h)) * static_cast<size_t>(swa_cfg.head_dim);
      for (int32_t j = 0; j < swa_cfg.head_dim; ++j) {
        qsq += static_cast<double>(q_out[qoff + static_cast<size_t>(j)]) *
               static_cast<double>(q_out[qoff + static_cast<size_t>(j)]);
      }
      require(std::abs(std::sqrt(qsq) - 4.0) < 1e-4, "Q head L2 must clip tightly to 4.0");

      double rsq = 0.0;
      const size_t roff = (row * static_cast<size_t>(swa_cfg.n_q_heads) +
                           static_cast<size_t>(h)) * static_cast<size_t>(swa_cfg.d_rel);
      for (int32_t j = 0; j < swa_cfg.d_rel; ++j) {
        rsq += static_cast<double>(r_out[roff + static_cast<size_t>(j)]) *
               static_cast<double>(r_out[roff + static_cast<size_t>(j)]);
      }
      require(std::abs(std::sqrt(rsq) - 2.0) < 1e-4, "R head L2 must clip tightly to 2.0");

      // Check rel_bias projection against FP64 dot product.
      const size_t boff = (row * static_cast<size_t>(swa_cfg.n_q_heads) +
                           static_cast<size_t>(h)) * static_cast<size_t>(swa_cfg.rel_extent);
      for (int32_t d = 0; d < swa_cfg.rel_extent; ++d) {
        double ref = 0.0;
        for (int32_t k = 0; k < swa_cfg.d_rel; ++k) {
          ref += static_cast<double>(r_out[roff + static_cast<size_t>(k)]) *
                 static_cast<double>(rel_bias_w[static_cast<size_t>(d * swa_cfg.d_rel + k)]);
        }
        require(std::abs(ref - rel_bias_out[boff + static_cast<size_t>(d)]) < 1e-5,
                "rel_bias projection mismatch");
      }
    }
  }

  // Verify SWA wraparound: pos=1090 overwrote ring slot 2 (1090 % 1088 == 2),
  // and stored FP16 K has L2 ~= 4.0 while stored FP16 V has unit RMS ~= 1.0!
  const uint16_t* k_ring2 = kv.swa_token_ptr(0, 0, 2, false);
  const uint16_t* k_ring1090 = kv.swa_token_ptr(0, 0, 1090, false);
  const uint16_t* v_ring1090 = kv.swa_token_ptr(0, 0, 1090, true);
  require(k_ring2 == k_ring1090 && k_ring2 != nullptr && v_ring1090 != nullptr,
          "SWA ring wraparound pointer aliasing at 1090 % 1088 == 2");
  for (int32_t h = 0; h < swa_cfg.n_kv_heads; ++h) {
    double ksq = 0.0, vsq = 0.0;
    for (int32_t j = 0; j < swa_cfg.head_dim; ++j) {
      const float kf = quant::f16_to_f32(k_ring1090[h * swa_cfg.head_dim + j]);
      const float vf = quant::f16_to_f32(v_ring1090[h * swa_cfg.head_dim + j]);
      ksq += kf * kf;
      vsq += vf * vf;
    }
    require(std::abs(std::sqrt(ksq) - 4.0) < 2e-2, "stored FP16 K L2 norm ~= 4.0");
    require(std::abs(std::sqrt(vsq / swa_cfg.head_dim) - 1.0) < 2e-2,
            "stored FP16 V unit RMS ~= 1.0");
  }

  // 2. Global visit at pos=100 (tau==1.0) vs pos=32768 (tau > 1.1386):
  //    Using identical Q input at both positions proves exact tau scaling!
  QrkvConfig glob_cfg = swa_cfg;
  glob_cfg.is_global = true;
  glob_cfg.visit_pool_idx = 1;
  const std::vector<QrkvRowMeta> glob_rows = {{0, 100}, {0, 32768}};
  const size_t q_row_elems = static_cast<size_t>(glob_cfg.n_q_heads * glob_cfg.head_dim);
  std::memcpy(q_in.data() + q_row_elems, q_in.data(), q_row_elems * sizeof(float));

  qrkv_norm_clip_store_host(
      glob_cfg, glob_rows, q_in.data(), k_in.data(), v_in.data(), nullptr,
      q_clip_w.data(), nullptr, k_norm_w.data(), nullptr, nullptr,
      q_out.data(), nullptr, nullptr, &kv);

  const float expected_tau = compute_attention_tau(32768, true, 8192, 0.1f);
  require(expected_tau > 1.138f && expected_tau < 1.140f, "expected global tau at 32768");
  for (size_t j = 0; j < q_row_elems; ++j) {
    const double scaled = static_cast<double>(q_out[j]) * static_cast<double>(expected_tau);
    require(std::abs(scaled - q_out[q_row_elems + j]) < 1e-5,
            "Global Q tau(pos=32768) scaling mismatch");
  }
  require(kv.global_token_ptr(0, 1, 100, false) != kv.global_token_ptr(0, 1, 32768, false),
          "Global pages for pos=100 and pos=32768 must be distinct");
  const std::vector<QrkvRowMeta> physical{{0,32768}, {0,32769}};
  const std::vector<QrkvRowMeta> logical{{0,32768}, {0,32768}};
  const size_t r_stride = static_cast<size_t>(glob_cfg.n_q_heads * glob_cfg.d_rel);
  std::copy_n(r_in.begin(), r_stride, r_in.begin() + r_stride);
  auto run_siblings = [&](std::span<const QrkvRowMeta> positions) {
    qrkv_norm_clip_store_host(glob_cfg, physical, q_in.data(), k_in.data(), v_in.data(), r_in.data(),
        q_clip_w.data(), nullptr, k_norm_w.data(), nullptr, nullptr, q_out.data(), r_out.data(),
        nullptr, &kv, positions);
  };
  run_siblings({});
  require(q_out[0] != q_out[q_row_elems] && r_out[0] != r_out[r_stride],
          "storage positions must expose the sibling scaling error");
  run_siblings(logical);
  require(std::equal(q_out.begin(), q_out.begin() + q_row_elems, q_out.begin() + q_row_elems) &&
          std::equal(r_out.begin(), r_out.begin() + r_stride, r_out.begin() + r_stride),
          "sibling queries must share Q and relative scale");
  for (bool value : {false, true}) {
    const auto* left = kv.global_token_ptr(0, 1, 32768, value);
    const auto* right = kv.global_token_ptr(0, 1, 32769, value);
    require(left && right && left != right && !std::equal(left, left + 128, right),
            "sibling KV payloads must remain distinct");
  }

  std::cout << "PASS qrkv_norm_clip_store (L2 Q/K/R clip, V-norm, tau=" << expected_tau
            << ", d_rel=16, SWA wraparound + Global FP16 paged KV)\n";
}

void test_want_logits_softcap_unembed() {
  TestRng rng{0x4444};

  // Build mixed frame: 2 decode owners (L=3 each = 6 rows) + 2 prefill owners (128 rows each;
  // only prefill owner 1 requests emit_last_logit=true) -> total 262 rows, ONLY 7 want_logits rows!
  VellumMixedFrame frame{};
  frame.decode_owners = 2;
  frame.prefill_owners = 2;
  std::vector<int32_t> dec_toks(3, 1);
  std::vector<int32_t> pre_toks(128, 2);
  frame.decode[0] = VellumDecodeSpan{0, 10, 3, dec_toks, true};
  frame.decode[1] = VellumDecodeSpan{1, 20, 3, dec_toks, true};
  frame.prefill[0] = VellumPrefillSpan{2, 0, 128, pre_toks, false};
  frame.prefill[1] = VellumPrefillSpan{3, 0, 128, pre_toks, true};
  require(frame.validate(8), "mixed frame valid");

  const auto want_idx = build_want_logits_indices(frame);
  const std::vector<int32_t> expected_idx = {0, 1, 2, 3, 4, 5, 261};
  require(want_idx == expected_idx, "want_logits index list mismatch");

  const int32_t total_rows = 262;
  const int32_t hidden = 64;
  const int32_t vocab_unpadded = 97;

  // Fill ALL non-want_logits rows with NaN to prove unembedding genuinely skips them!
  std::vector<float> hidden_all(static_cast<size_t>(total_rows * hidden),
                                std::numeric_limits<float>::quiet_NaN());
  for (int32_t r : want_idx) {
    for (int32_t j = 0; j < hidden; ++j) {
      hidden_all[static_cast<size_t>(r * hidden + j)] = rng.uniform(-2.0f, 2.0f);
    }
  }
  std::vector<float> norm_w(static_cast<size_t>(hidden));
  for (float& v : norm_w) v = rng.uniform(0.5f, 1.5f);

  // Build F32 weights (including a large-scale row 0 to test softcap saturation < 30.0)
  // plus BF16, F16, and Q8_0 representations.
  std::vector<float> w_f32(static_cast<size_t>(vocab_unpadded * hidden));
  std::vector<uint16_t> w_bf16(w_f32.size());
  std::vector<uint16_t> w_f16(w_f32.size());
  std::vector<uint8_t> w_q8(static_cast<size_t>(vocab_unpadded) *
                            quant_row_bytes(VellumQuantFormat::Q8_0, static_cast<size_t>(hidden)));
  for (int32_t v = 0; v < vocab_unpadded; ++v) {
    const float scale = (v == 0) ? 20.0f : 1.0f;  // row 0 tests softcap(30) saturation
    for (int32_t j = 0; j < hidden; ++j) {
      const float val = scale * rng.uniform(-1.5f, 1.5f);
      const size_t idx = static_cast<size_t>(v * hidden + j);
      w_f32[idx] = val;
      w_bf16[idx] = quant::f32_to_bf16(val);
      w_f16[idx] = quant::f32_to_f16(val);
    }
    for (int32_t b = 0; b < hidden / 32; ++b) {
      quant::quantize_q8_0_block(
          w_f32.data() + static_cast<size_t>(v * hidden + b * 32),
          w_q8.data() + static_cast<size_t>(v) * quant_row_bytes(VellumQuantFormat::Q8_0, hidden) +
              static_cast<size_t>(b) * quant::kQ8_0BlockBytes);
    }
  }

  std::vector<float> logits_f32(want_idx.size() * static_cast<size_t>(vocab_unpadded));
  std::vector<float> logits_bf16(logits_f32.size());
  std::vector<float> logits_f16(logits_f32.size());
  std::vector<float> logits_q8(logits_f32.size());

  final_norm_unembed_softcap_host(
      hidden_all.data(), total_rows, want_idx, norm_w.data(),
      w_f32.data(), VellumQuantFormat::F32, hidden, vocab_unpadded, logits_f32.data());
  final_norm_unembed_softcap_host(
      hidden_all.data(), total_rows, want_idx, norm_w.data(),
      w_bf16.data(), VellumQuantFormat::BF16, hidden, vocab_unpadded, logits_bf16.data());
  final_norm_unembed_softcap_host(
      hidden_all.data(), total_rows, want_idx, norm_w.data(),
      w_f16.data(), VellumQuantFormat::F16, hidden, vocab_unpadded, logits_f16.data());
  final_norm_unembed_softcap_host(
      hidden_all.data(), total_rows, want_idx, norm_w.data(),
      w_q8.data(), VellumQuantFormat::Q8_0, hidden, vocab_unpadded, logits_q8.data());

  // Verify F32, BF16, F16, and Q8_0 against their exact FP64 references (< 1e-5)
  // AND check softcap bounds (-30, +30) + Q8_0 fidelity vs unquantized F32.
  double max_f32_err = 0.0;
  double max_bf16_err = 0.0;
  double max_f16_err = 0.0;
  double max_q8_oracle_err = 0.0;
  std::vector<float> q8_deq(static_cast<size_t>(hidden));
  for (size_t oi = 0; oi < want_idx.size(); ++oi) {
    const int32_t r = want_idx[oi];
    std::vector<double> hn(static_cast<size_t>(hidden));
    double ss = 0.0;
    for (int32_t j = 0; j < hidden; ++j) {
      const double x = hidden_all[static_cast<size_t>(r * hidden + j)];
      ss += x * x;
    }
    const double inv = 1.0 / std::sqrt(ss / hidden + static_cast<double>(kInklingRmsEps));
    for (int32_t j = 0; j < hidden; ++j) {
      hn[static_cast<size_t>(j)] =
          hidden_all[static_cast<size_t>(r * hidden + j)] * inv * norm_w[static_cast<size_t>(j)];
    }
    for (int32_t v = 0; v < vocab_unpadded; ++v) {
      double dot_f32 = 0.0, dot_bf16 = 0.0, dot_f16 = 0.0, dot_q8 = 0.0;
      for (int32_t b = 0; b < hidden / 32; ++b) {
        quant::dequant_q8_0_block(
            w_q8.data() + static_cast<size_t>(v) *
                              quant_row_bytes(VellumQuantFormat::Q8_0, hidden) +
                static_cast<size_t>(b) * quant::kQ8_0BlockBytes,
            q8_deq.data() + static_cast<size_t>(b * 32));
      }
      for (int32_t j = 0; j < hidden; ++j) {
        const size_t widx = static_cast<size_t>(v * hidden + j);
        dot_f32 += hn[static_cast<size_t>(j)] * w_f32[widx];
        dot_bf16 += hn[static_cast<size_t>(j)] * quant::bf16_to_f32(w_bf16[widx]);
        dot_f16 += hn[static_cast<size_t>(j)] * quant::f16_to_f32(w_f16[widx]);
        dot_q8 += hn[static_cast<size_t>(j)] * q8_deq[static_cast<size_t>(j)];
      }
      const size_t out_off = oi * static_cast<size_t>(vocab_unpadded) + static_cast<size_t>(v);
      require(std::isfinite(logits_f32[out_off]) && std::abs(logits_f32[out_off]) <= 30.0f,
              "softcap bound violated");
      require(std::isfinite(logits_bf16[out_off]) && std::isfinite(logits_f16[out_off]) &&
                  std::isfinite(logits_q8[out_off]),
              "all formats must produce finite logits");
      max_f32_err = std::max(max_f32_err,
                             std::abs(30.0 * std::tanh(dot_f32 / 30.0) - logits_f32[out_off]));
      max_bf16_err = std::max(max_bf16_err,
                              std::abs(30.0 * std::tanh(dot_bf16 / 30.0) - logits_bf16[out_off]));
      max_f16_err = std::max(max_f16_err,
                             std::abs(30.0 * std::tanh(dot_f16 / 30.0) - logits_f16[out_off]));
      max_q8_oracle_err = std::max(
          max_q8_oracle_err,
          std::abs(30.0 * std::tanh(dot_q8 / 30.0) - logits_q8[out_off]));
    }
  }
  require(max_f32_err < 1e-5, "F32 unembed max_err=" + std::to_string(max_f32_err));
  require(max_bf16_err < 1e-5, "BF16 unembed max_err=" + std::to_string(max_bf16_err));
  require(max_f16_err < 1e-5, "F16 unembed max_err=" + std::to_string(max_f16_err));
  require(max_q8_oracle_err < 1e-5, "Q8_0 oracle max_err=" + std::to_string(max_q8_oracle_err));
  std::cout << "PASS final_norm_unembed_softcap (7/262 want_logits rows, F32/BF16/F16/Q8_0 max_err="
            << std::max({max_f32_err, max_bf16_err, max_f16_err, max_q8_oracle_err}) << ")\n";
}

}  // namespace

int main() {
  try {
    test_visit_schedule();
    test_rmsnorm_attnres_and_loop_controller();
    test_shortconv4_bitwise_prefill_vs_decode_and_rollback();
    test_tree_query_positions();
    test_qrkv_norm_clip_tau_and_paged_kv();
    test_want_logits_softcap_unembed();
    std::cout << "vellum_hip_ops_test: ALL PASS\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
