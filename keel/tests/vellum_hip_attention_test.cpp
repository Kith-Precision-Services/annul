// SPDX-License-Identifier: Apache-2.0
// Host ASan+UBSan numerical parity suite for kps::keel::hip_attn:
//   - SWA FlashAttn-2 (H=24, KV=8 GQA 3:1, hd=128, win=1024, 1088-pos ring wraparound)
//   - Global Split-KV FlashAttn-2 (Splits = 1, 4, 8, 16 + empty-split edge case + tau(pos))
//   - Relative positional bias (d_rel=16 pre-projected == on-the-fly), per-query sink,
//     and post-attention sigmoid gate vs independent 2-pass FP64 exact attention oracle
//   - Multi-owner mixed prefill (K_p=2) + decode/verify (K_d=3x3) slot isolation

#include "kps/keel/vellum_hip_attention.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace kps::keel;
using namespace kps::keel::hip_arena;
using namespace kps::keel::hip_ops;
using namespace kps::keel::hip_attn;

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error("FAIL: " + msg);
}

struct TestRng {
  uint64_t state = 0xfeedfacecafebeefULL;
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

// Completely independent 2-pass FP64 exact attention reference oracle.
std::vector<float> naive_fp64_attention(
    const VellumAttentionConfig& cfg,
    std::span<const AttentionRowDesc> rows,
    const float* q_in,
    VellumPagedKvManager& kv_mgr,
    const float* r_clipped,
    const float* rel_bias_w,
    const float* sink_logits,
    const float* gate_in) {
  const int32_t gqa = cfg.n_q_heads / cfg.n_kv_heads;
  const size_t hd = static_cast<size_t>(cfg.head_dim);
  std::vector<float> out(rows.size() * static_cast<size_t>(cfg.n_q_heads) * hd, 0.0f);

  for (size_t r = 0; r < rows.size(); ++r) {
    const auto& meta = rows[r];
    const int32_t k_start = cfg.is_global ? 0 : std::max(0, meta.pos - cfg.swa_window + 1);
    const int32_t k_end = meta.pos + 1;
    const double tau = (cfg.is_global && cfg.apply_tau_in_attn)
                           ? static_cast<double>(compute_attention_tau(
                                 meta.pos, true, cfg.log_scale_floor, cfg.log_scale_alpha))
                           : 1.0;
    const double scale = tau / std::sqrt(static_cast<double>(cfg.head_dim));

    for (int32_t h = 0; h < cfg.n_q_heads; ++h) {
      const int32_t kv_h = h / gqa;
      const size_t qh_off = (r * static_cast<size_t>(cfg.n_q_heads) +
                             static_cast<size_t>(h)) * hd;
      std::vector<double> scores(static_cast<size_t>(k_end - k_start));
      double max_s = sink_logits ? static_cast<double>(
                                       sink_logits[r * static_cast<size_t>(cfg.n_q_heads) +
                                                   static_cast<size_t>(h)])
                                 : -std::numeric_limits<double>::infinity();

      for (int32_t kp = k_start; kp < k_end; ++kp) {
        const uint16_t* kt = cfg.is_global
                                 ? kv_mgr.global_token_ptr(meta.slot, cfg.visit_pool_idx, kp, false)
                                 : kv_mgr.swa_token_ptr(meta.slot, cfg.visit_pool_idx, kp, false);
        require(kt != nullptr, "naive oracle null K ptr");
        double dot = 0.0;
        for (size_t d = 0; d < hd; ++d) {
          dot += static_cast<double>(q_in[qh_off + d]) *
                 static_cast<double>(quant::f16_to_f32(kt[static_cast<size_t>(kv_h) * hd + d]));
        }
        double rb = 0.0;
        if (r_clipped && rel_bias_w && cfg.d_rel > 0 && cfg.rel_extent > 0) {
          int32_t dist = meta.pos - kp;
          if (dist >= cfg.rel_extent) {
            dist = cfg.clamp_far_rel_bias ? (cfg.rel_extent - 1) : -1;
          }
          if (dist >= 0) {
            const float* rv = r_clipped + (r * static_cast<size_t>(cfg.n_q_heads) +
                                           static_cast<size_t>(h)) *
                                              static_cast<size_t>(cfg.d_rel);
            const float* wd =
                rel_bias_w + static_cast<size_t>(dist) * static_cast<size_t>(cfg.d_rel);
            for (int32_t k = 0; k < cfg.d_rel; ++k) {
              rb += static_cast<double>(rv[k]) * static_cast<double>(wd[k]);
            }
          }
        }
        const double sc = dot * scale + rb;
        scores[static_cast<size_t>(kp - k_start)] = sc;
        if (sc > max_s) max_s = sc;
      }

      double denom = sink_logits ? std::exp(static_cast<double>(
                                                sink_logits[r * static_cast<size_t>(cfg.n_q_heads) +
                                                            static_cast<size_t>(h)]) -
                                            max_s)
                                 : 0.0;
      std::vector<double> acc(hd, 0.0);
      for (int32_t kp = k_start; kp < k_end; ++kp) {
        const uint16_t* vt = cfg.is_global
                                 ? kv_mgr.global_token_ptr(meta.slot, cfg.visit_pool_idx, kp, true)
                                 : kv_mgr.swa_token_ptr(meta.slot, cfg.visit_pool_idx, kp, true);
        require(vt != nullptr, "naive oracle null V ptr");
        const double w = std::exp(scores[static_cast<size_t>(kp - k_start)] - max_s);
        denom += w;
        for (size_t d = 0; d < hd; ++d) {
          acc[d] += w * static_cast<double>(
                            quant::f16_to_f32(vt[static_cast<size_t>(kv_h) * hd + d]));
        }
      }

      for (size_t d = 0; d < hd; ++d) {
        double v = (denom > 0.0) ? (acc[d] / denom) : 0.0;
        if (gate_in) {
          v *= 1.0 / (1.0 + std::exp(-static_cast<double>(gate_in[qh_off + d])));
        }
        out[qh_off + d] = static_cast<float>(v);
      }
    }
  }
  return out;
}

void fill_swa_kv(VellumPagedKvManager& kv, int32_t slot, int32_t swa_visit,
                 int32_t n_tokens, int32_t kv_elems, TestRng& rng) {
  for (int32_t pos = 0; pos < n_tokens; ++pos) {
    uint16_t* kt = kv.swa_token_ptr(slot, swa_visit, pos, false);
    uint16_t* vt = kv.swa_token_ptr(slot, swa_visit, pos, true);
    require(kt && vt, "fill_swa_kv unmapped");
    for (int32_t j = 0; j < kv_elems; ++j) {
      kt[j] = quant::f32_to_f16(rng.uniform(-1.2f, 1.2f));
      vt[j] = quant::f32_to_f16(rng.uniform(-1.0f, 1.0f));
    }
  }
}

void fill_global_kv(VellumPagedKvManager& kv, int32_t slot, int32_t glob_visit,
                    int32_t n_tokens, int32_t kv_elems, TestRng& rng) {
  for (int32_t pos = 0; pos < n_tokens; ++pos) {
    uint16_t* kt = kv.global_token_ptr(slot, glob_visit, pos, false);
    uint16_t* vt = kv.global_token_ptr(slot, glob_visit, pos, true);
    require(kt && vt, "fill_global_kv unmapped");
    for (int32_t j = 0; j < kv_elems; ++j) {
      kt[j] = quant::f32_to_f16(rng.uniform(-1.2f, 1.2f));
      vt[j] = quant::f32_to_f16(rng.uniform(-1.0f, 1.0f));
    }
  }
}

void test_visible_split_edges() {
  SoloSpecAttnRowDesc row{};
  row.block_len = 4;
  row.block_base_pos = row.logical_pos = 32905;
  row.ancestry_mask = 1;
  if (visible_split_edge(row, 0, 15, 32, 64) != 15424)
    throw std::runtime_error("masked siblings moved a global page boundary");
  for (int base : {0, 37, 63, 1024, 32905, 65533}) {
    for (unsigned mask : {1u, 3u, 5u, 9u, 11u, 13u, 15u}) {
      row.block_base_pos = base;
      row.ancestry_mask = mask;
      row.logical_pos = base + __builtin_popcount(mask) - 1;
      for (int start : {0, std::max(0, row.logical_pos - 1023)}) {
        for (int parts : {1, 8, 32}) {
          int last = start;
          for (int i = 0; i <= parts; ++i) {
            int edge = visible_split_edge(row, start, i, parts, 64);
            if (edge < last || edge > base + 4) throw std::runtime_error("bad physical split");
            last = edge;
            int logical = std::min(edge, base);
            for (int j = 0; j < edge - base; ++j) logical += (mask >> j) & 1u;
            const int len = row.logical_pos + 1 - start;
            int want = start + len * i / parts;
            if (i && i < parts && len >= 64 * parts)
              want = std::min((want + 63) & ~63, row.logical_pos + 1);
            if (logical != want) throw std::runtime_error("visible split differs from decode");
          }
        }
      }
    }
  }
}

void test_swa_ring_wraparound_relpos_sink_gate() {
  TestRng rng{0x1001};
  // Full Inkling-2-Mini head geometry: H=24, KV=8 (3:1 GQA), hd=128, win=1024, ring=1088!
  PagedKvConfig kv_cfg{};
  kv_cfg.max_slots = 1;
  kv_cfg.n_swa_visits = 1;
  kv_cfg.n_global_visits = 1;
  kv_cfg.swa_ring_tokens = 1088;
  kv_cfg.page_tokens = 64;
  kv_cfg.n_kv_heads = 8;
  kv_cfg.head_dim = 128;
  kv_cfg.max_global_ctx = 2048;
  kv_cfg.swa_pool_pages = 17;
  kv_cfg.global_pool_pages = 32;
  kv_cfg.allocate_data_backing = true;

  VellumPagedKvManager kv(kv_cfg);
  std::string err;
  require(kv.alloc_slot(0, 2048, /*scope_id=*/1, err), err);

  // Write 1121 tokens (0..1120), wrapping ring slots 0..32!
  fill_swa_kv(kv, 0, 0, 1121, 8 * 128, rng);

  VellumAttentionConfig cfg{};
  cfg.n_q_heads = 24;
  cfg.n_kv_heads = 8;
  cfg.head_dim = 128;
  cfg.swa_window = 1024;
  cfg.swa_ring_tokens = 1088;
  cfg.d_rel = 16;
  cfg.rel_extent = 1024;
  cfg.is_global = false;
  cfg.visit_pool_idx = 0;

  // Test wrapped positions [1087, 1088, 1100, 1120] (note: ring slots 0..32 were overwritten,
  // while active SWA window [97..1120] stays intact in 1088-token ring!).
  const std::vector<AttentionRowDesc> rows = {{0, 1087}, {0, 1088}, {0, 1100}, {0, 1120}};
  const size_t n_rows = rows.size();
  std::vector<float> q(n_rows * 24u * 128u);
  std::vector<float> r(n_rows * 24u * 16u);
  std::vector<float> rel_w(1024u * 16u);
  std::vector<float> sink(n_rows * 24u);
  std::vector<float> gate(n_rows * 24u * 128u);
  for (float& v : q) v = rng.uniform(-1.0f, 1.0f);
  for (float& v : r) v = rng.uniform(-0.8f, 0.8f);
  for (float& v : rel_w) v = rng.uniform(-0.25f, 0.25f);
  for (float& v : sink) v = rng.uniform(-1.0f, 2.0f);
  for (float& v : gate) v = rng.uniform(-2.0f, 2.0f);

  // Pre-project rel_bias to test BOTH pre-projected and on-the-fly paths match!
  std::vector<float> rel_preproj(n_rows * 24u * 1024u);
  for (size_t row = 0; row < n_rows; ++row) {
    for (size_t h = 0; h < 24; ++h) {
      for (size_t d = 0; d < 1024; ++d) {
        double acc = 0.0;
        for (size_t k = 0; k < 16; ++k) {
          acc += static_cast<double>(r[(row * 24u + h) * 16u + k]) *
                 static_cast<double>(rel_w[d * 16u + k]);
        }
        rel_preproj[(row * 24u + h) * 1024u + d] = static_cast<float>(acc);
      }
    }
  }

  std::vector<float> out_preproj(q.size());
  std::vector<float> out_otf(q.size());
  flash_attn_swa_host(cfg, rows, q.data(), kv, rel_preproj.data(), nullptr, nullptr,
                      sink.data(), gate.data(), out_preproj.data());
  flash_attn_swa_host(cfg, rows, q.data(), kv, nullptr, r.data(), rel_w.data(),
                      sink.data(), gate.data(), out_otf.data());
  const auto ref = naive_fp64_attention(cfg, rows, q.data(), kv, r.data(), rel_w.data(),
                                        sink.data(), gate.data());

  double max_err_pre = 0.0, max_err_otf = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    max_err_pre = std::max<double>(max_err_pre, std::abs(ref[i] - out_preproj[i]));
    max_err_otf = std::max<double>(max_err_otf, std::abs(ref[i] - out_otf[i]));
  }
  require(max_err_pre < 1e-5, "SWA preproj max_err=" + std::to_string(max_err_pre));
  require(max_err_otf < 1e-5, "SWA on-the-fly max_err=" + std::to_string(max_err_otf));

  // Verify attention sink dominance: huge sink_logit drives output -> 0!
  std::vector<float> huge_sink(n_rows * 24u, 40.0f);
  std::vector<float> out_sunk(q.size());
  flash_attn_swa_host(cfg, rows, q.data(), kv, rel_preproj.data(), nullptr, nullptr,
                      huge_sink.data(), gate.data(), out_sunk.data());
  double max_sunk = 0.0;
  for (float v : out_sunk) max_sunk = std::max(max_sunk, std::abs(static_cast<double>(v)));
  require(max_sunk < 1e-6, "huge attention sink must zero-weight value output");

  std::cout << "PASS swa_flash_attn (H=24/KV=8/hd=128, 1088 ring wraparound, d_rel=16, sink, gate; max_err="
            << std::max(max_err_pre, max_err_otf) << ")\n";
}

void test_global_split_kv_1_4_8_16_and_tau() {
  TestRng rng{0x2002};
  // Use smaller head_dim=32, H=6/KV=2 so we can test >8192 context (exercising tau > 1.0!)
  // comfortably and quickly under ASan+UBSan.
  PagedKvConfig kv_cfg{};
  kv_cfg.max_slots = 1;
  kv_cfg.n_swa_visits = 1;
  kv_cfg.n_global_visits = 1;
  kv_cfg.swa_ring_tokens = 128;
  kv_cfg.page_tokens = 64;
  kv_cfg.n_kv_heads = 2;
  kv_cfg.head_dim = 32;
  kv_cfg.max_global_ctx = 9000;
  kv_cfg.swa_pool_pages = 2;
  kv_cfg.global_pool_pages = 150;  // 150 * 64 = 9600 tokens
  kv_cfg.allocate_data_backing = true;

  VellumPagedKvManager kv(kv_cfg);
  std::string err;
  require(kv.alloc_slot(0, 9000, /*scope_id=*/10, err), err);
  require(kv.ensure_global_capacity(0, 8257, err), err);
  fill_global_kv(kv, 0, 0, 8257, 2 * 32, rng);

  VellumAttentionConfig cfg{};
  cfg.n_q_heads = 6;
  cfg.n_kv_heads = 2;
  cfg.head_dim = 32;
  cfg.d_rel = 16;
  cfg.rel_extent = 128;
  cfg.is_global = true;
  cfg.visit_pool_idx = 0;
  cfg.apply_tau_in_attn = true;  // test global log-scale tau(pos) directly!
  cfg.log_scale_floor = 8192;
  cfg.log_scale_alpha = 0.1f;

  // Include pos=2 (< Splits=16 -> tests empty splits!), pos=300, and pos=8256 (> 8192 -> tau > 1.0!).
  const std::vector<AttentionRowDesc> rows = {{0, 2}, {0, 300}, {0, 8256}};
  const size_t n_rows = rows.size();
  std::vector<float> q(n_rows * 6u * 32u);
  std::vector<float> r(n_rows * 6u * 16u);
  std::vector<float> rel_w(128u * 16u);
  std::vector<float> sink(n_rows * 6u);
  std::vector<float> gate(n_rows * 6u * 32u);
  for (float& v : q) v = rng.uniform(-1.0f, 1.0f);
  for (float& v : r) v = rng.uniform(-0.8f, 0.8f);
  for (float& v : rel_w) v = rng.uniform(-0.3f, 0.3f);
  for (float& v : sink) v = rng.uniform(-1.0f, 1.5f);
  for (float& v : gate) v = rng.uniform(-2.0f, 2.0f);

  const auto ref = naive_fp64_attention(cfg, rows, q.data(), kv, r.data(), rel_w.data(),
                                        sink.data(), gate.data());

  double worst_err = 0.0;
  std::vector<float> out_s1(q.size());
  for (int32_t splits : {1, 4, 8, 16}) {
    std::vector<float> out(q.size());
    flash_attn_global_split_kv_host(
        cfg, rows, q.data(), kv, nullptr, r.data(), rel_w.data(),
        sink.data(), gate.data(), splits, out.data());
    double err_oracle = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      err_oracle = std::max<double>(err_oracle, std::abs(ref[i] - out[i]));
    }
    require(err_oracle < 1e-5,
            "Global Split-KV splits=" + std::to_string(splits) +
                " max_err=" + std::to_string(err_oracle));
    worst_err = std::max(worst_err, err_oracle);
    if (splits == 1) {
      out_s1 = out;
    } else {
      double err_vs_s1 = 0.0;
      for (size_t i = 0; i < out.size(); ++i) {
        err_vs_s1 = std::max<double>(err_vs_s1, std::abs(out_s1[i] - out[i]));
      }
      require(err_vs_s1 < 1e-5,
              "Global Split-KV splits=" + std::to_string(splits) + " vs splits=1 mismatch");
    }
  }

  std::cout << "PASS global_split_kv (Splits={1,4,8,16}, empty splits + pos=8256 tau>1.0; max_err="
            << worst_err << ")\n";
}

void test_multi_owner_mixed_prefill_decode_isolation() {
  TestRng rng{0x3003};
  // 5 distinct slots: 3 decode/verify owners (L=3 each -> slots 2, 0, 4) +
  // 2 prefill owners (128 rows each -> slots 3, 1) in ONE VellumMixedFrame!
  PagedKvConfig kv_cfg{};
  kv_cfg.max_slots = 5;
  kv_cfg.n_swa_visits = 1;
  kv_cfg.n_global_visits = 1;
  kv_cfg.swa_ring_tokens = 256;
  kv_cfg.page_tokens = 64;
  kv_cfg.n_kv_heads = 2;
  kv_cfg.head_dim = 32;
  kv_cfg.max_global_ctx = 512;
  kv_cfg.swa_pool_pages = 5 * 4;
  kv_cfg.global_pool_pages = 5 * 8;
  kv_cfg.allocate_data_backing = true;

  VellumPagedKvManager kv(kv_cfg);
  std::string err;
  for (int32_t s = 0; s < 5; ++s) {
    require(kv.alloc_slot(s, 512, static_cast<uint64_t>(100 + s), err), err);
    require(kv.ensure_global_capacity(s, 260, err), err);
    fill_swa_kv(kv, s, 0, 260, 2 * 32, rng);
    fill_global_kv(kv, s, 0, 260, 2 * 32, rng);
  }

  VellumMixedFrame frame{};
  frame.decode_owners = 3;
  frame.prefill_owners = 2;
  std::vector<int32_t> dt(3, 7);
  std::vector<int32_t> pt(128, 9);
  frame.decode[0] = VellumDecodeSpan{2, 50, 3, dt, true};
  frame.decode[1] = VellumDecodeSpan{0, 120, 3, dt, true};
  frame.decode[2] = VellumDecodeSpan{4, 240, 3, dt, true};
  frame.prefill[0] = VellumPrefillSpan{3, 0, 128, pt, false};
  frame.prefill[1] = VellumPrefillSpan{1, 64, 128, pt, true};
  require(frame.validate(5), "mixed 5-slot frame valid");

  const auto all_rows = build_attention_rows(frame);
  require(all_rows.size() == 3u * 3u + 2u * 128u, "expected 265 attention rows");

  const size_t n_rows = all_rows.size();
  std::vector<float> q(n_rows * 6u * 32u);
  std::vector<float> r(n_rows * 6u * 16u);
  std::vector<float> rel_w(256u * 16u);
  std::vector<float> sink(n_rows * 6u);
  std::vector<float> gate(n_rows * 6u * 32u);
  for (float& v : q) v = rng.uniform(-1.0f, 1.0f);
  for (float& v : r) v = rng.uniform(-0.5f, 0.5f);
  for (float& v : rel_w) v = rng.uniform(-0.2f, 0.2f);
  for (float& v : sink) v = rng.uniform(-1.0f, 1.0f);
  for (float& v : gate) v = rng.uniform(-1.5f, 1.5f);

  for (bool is_global : {false, true}) {
    VellumAttentionConfig cfg{};
    cfg.n_q_heads = 6;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 32;
    cfg.swa_window = 128;
    cfg.swa_ring_tokens = 256;
    cfg.d_rel = 16;
    cfg.rel_extent = 256;
    cfg.is_global = is_global;
    cfg.visit_pool_idx = 0;

    std::vector<float> out_mixed(q.size());
    flash_attn_mixed_frame_host(
        cfg, frame, q.data(), kv, nullptr, r.data(), rel_w.data(),
        sink.data(), gate.data(), /*global_splits=*/8, out_mixed.data());

    // Compare EVERY single row against running that row alone in isolation!
    const auto ref = naive_fp64_attention(cfg, all_rows, q.data(), kv, r.data(), rel_w.data(),
                                          sink.data(), gate.data());
    double max_err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      max_err = std::max<double>(max_err, std::abs(ref[i] - out_mixed[i]));
    }
    require(max_err < 1e-5,
            std::string("mixed frame isolation failed (global=") +
                (is_global ? "1" : "0") + ") max_err=" + std::to_string(max_err));
  }

  std::cout << "PASS mixed_frame_isolation (K_d=3x3 + K_p=2x128 = 265 rows across 5 slots, SWA + Global Split-KV)\n";
}

}  // namespace

int main() {
  try {
    test_visible_split_edges();
    test_swa_ring_wraparound_relpos_sink_gate();
    test_global_split_kv_1_4_8_16_and_tau();
    test_multi_owner_mixed_prefill_decode_isolation();
    std::cout << "vellum_hip_attention_test: ALL PASS\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
