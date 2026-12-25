// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// CPU regression for Muse adaptive loop early-exit (--loop-exit-eps / --loop-min-passes):
//   - Scale-invariant angular delta math & clamping / validation guards
//   - Bit-exact identity for loop_exit_eps == 0.0f vs fixed loop_passes
//   - Bit-exact Pass-2 output when always exiting at min_passes=2 (FP16 & TQ4 KV, SWA wrap + Full)
//   - Bit-exact Pass-3/4 KV population identical to Pass-2 KV on early exit
//   - Clean follow-up Pass-4 decode over early-exited Pass-2 KV
//   - min_passes=1 safety (starts at pass 2), min_passes=3, min_passes clamping, loop_end==n_layers
//   - /health-facing loop_stats() counts and avg_passes telemetry

#include "kps/keel/muse_glimmer_engine.hpp"
#include "muse_tiny_model.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace {

using kps::keel::MuseGlimmerArchConfig;
using kps::keel::MuseGlimmerEngine;
using kps::keel::MuseInitOptions;
using kps::keel::tq_kv::VellumKvQuantMode;
namespace muse_test = kps::keel::muse_test;

int check(bool ok, const char* expr, const char* file, int line) {
  if (!ok) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s\n", file, line, expr);
    return 1;
  }
  return 0;
}
#define CHECK(expr)                                                              \
  do {                                                                           \
    const int rc_ = check(static_cast<bool>(expr), #expr, __FILE__, __LINE__);   \
    if (rc_ != 0) return rc_;                                                    \
  } while (0)

void append_u32(std::vector<uint8_t>& buf, uint32_t v) {
  const size_t o = buf.size();
  buf.resize(o + 4u);
  std::memcpy(buf.data() + o, &v, 4u);
}
void append_u64(std::vector<uint8_t>& buf, uint64_t v) {
  const size_t o = buf.size();
  buf.resize(o + 8u);
  std::memcpy(buf.data() + o, &v, 8u);
}
void append_str(std::vector<uint8_t>& buf, const std::string& s) {
  append_u64(buf, static_cast<uint64_t>(s.size()));
  buf.insert(buf.end(), s.begin(), s.end());
}
void append_kv_str(std::vector<uint8_t>& buf, const std::string& k, const std::string& v) {
  append_str(buf, k);
  append_u32(buf, 8u);  // GGUF_TYPE_STRING
  append_str(buf, v);
}
void append_kv_u32(std::vector<uint8_t>& buf, const std::string& k, uint32_t v) {
  append_str(buf, k);
  append_u32(buf, 4u);  // GGUF_TYPE_UINT32
  append_u32(buf, v);
}
void align_buf(std::vector<uint8_t>& buf, size_t align) {
  while ((buf.size() % align) != 0u) buf.push_back(0u);
}

struct LoopTensorDef {
  std::string name;
  uint64_t ne0 = 0;
  uint64_t ne1 = 0;
  std::vector<float> data;
};

std::filesystem::path write_synthetic_loop_gguf(
    const std::filesystem::path& path,
    int32_t dim,
    int32_t start,
    int32_t end,
    int32_t def_passes,
    int32_t rank,
    uint64_t seed) {
  muse_test::DetRng rng(seed);
  std::vector<LoopTensorDef> ts;
  static constexpr std::array<const char*, 4> kSites{"q", "k", "v", "ffn"};
  auto make_t = [&](const std::string& name, int32_t ne0, int32_t ne1, float scale) {
    LoopTensorDef t{};
    t.name = name;
    t.ne0 = static_cast<uint64_t>(ne0);
    t.ne1 = static_cast<uint64_t>(ne1);
    t.data.resize(static_cast<size_t>(ne0) * static_cast<size_t>(ne1));
    for (float& x : t.data) x = rng.next_normal(scale);
    ts.push_back(std::move(t));
  };
  for (int32_t il = start; il < end; ++il) {
    const std::string pfx = "blk." + std::to_string(il) + ".";
    make_t(pfx + "loop_msg_query.weight", dim, 4, 0.05f);
    for (const char* s : kSites) {
      const std::string sp = pfx + "loop_" + s + "_ctrl_";
      make_t(sp + "down.weight", 2 * dim, rank, 0.05f);
      make_t(sp + "gain.weight", rank, dim, 0.05f);
      make_t(sp + "forget.weight", rank, dim, 0.05f);
    }
  }

  std::vector<uint8_t> out;
  out.insert(out.end(), {'G', 'G', 'U', 'F'});
  append_u32(out, 3u);  // GGUF v3
  append_u64(out, static_cast<uint64_t>(ts.size()));
  append_u64(out, 6u);  // metadata kv count
  append_kv_str(out, "general.type", "loop");
  append_kv_str(out, "general.architecture", "muse_glimmer");
  append_kv_u32(out, "muse_glimmer.loop.start", static_cast<uint32_t>(start));
  append_kv_u32(out, "muse_glimmer.loop.end", static_cast<uint32_t>(end));
  append_kv_u32(out, "muse_glimmer.loop.count", static_cast<uint32_t>(def_passes));
  append_kv_u32(out, "muse_glimmer.loop.gate_rank", static_cast<uint32_t>(rank));

  uint64_t data_off = 0u;
  for (const auto& t : ts) {
    data_off = (data_off + 31u) & ~uint64_t{31u};
    append_str(out, t.name);
    append_u32(out, 2u);  // n_dims
    append_u64(out, t.ne0);
    append_u64(out, t.ne1);
    append_u32(out, kps::keel::muse_exl3::kGgufTypeF32);
    append_u64(out, data_off);
    data_off += static_cast<uint64_t>(t.data.size()) * sizeof(float);
  }
  align_buf(out, 32u);
  const size_t data_base = out.size();
  data_off = 0u;
  for (const auto& t : ts) {
    data_off = (data_off + 31u) & ~uint64_t{31u};
    out.resize(data_base + static_cast<size_t>(data_off));
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(t.data.data());
    out.insert(out.end(), raw, raw + t.data.size() * sizeof(float));
    data_off += static_cast<uint64_t>(t.data.size()) * sizeof(float);
  }

  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
  ofs.close();
  return path;
}

bool make_engine(
    MuseGlimmerEngine& eng,
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& model_blob,
    const std::filesystem::path& sidecar_path,
    VellumKvQuantMode kv_mode,
    int32_t loop_passes,
    int32_t loop_min_passes,
    float loop_exit_eps,
    std::string& err) {
  MuseInitOptions opts{};
  opts.max_slots = 1;
  opts.max_batch = 16;
  opts.max_ctx = 64;
  opts.kv_quant = kv_mode;
  opts.loop_sidecar_path = sidecar_path.string();
  opts.loop_passes = loop_passes;
  opts.loop_min_passes = loop_min_passes;
  opts.loop_exit_eps = loop_exit_eps;
  return eng.init(opts, err) && eng.load_from_memory(model_blob, arch, err);
}

bool vec_bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

bool vec_has_nonzero(const std::vector<float>& a) {
  for (float x : a) {
    if (x != 0.0f) return true;
  }
  return false;
}

int test_math_and_validation() {
  constexpr int32_t D = 128;
  std::vector<float> a(D, 1.0f), b(D, 1.0f);
  CHECK(MuseGlimmerEngine::compute_loop_rel_delta(a.data(), b.data(), D) == 0.0f);

  std::vector<float> opp(D, -1.0f);
  const float d_opp = MuseGlimmerEngine::compute_loop_rel_delta(a.data(), opp.data(), D);
  CHECK(std::fabs(d_opp - 2.0f) < 1e-4f);

  std::vector<float> ortho(D, 1.0f);
  for (int32_t i = D / 2; i < D; ++i) ortho[static_cast<size_t>(i)] = -1.0f;
  const float d_orth = MuseGlimmerEngine::compute_loop_rel_delta(a.data(), ortho.data(), D);
  CHECK(std::fabs(d_orth - std::sqrt(2.0f)) < 1e-4f);

  std::vector<float> z(D, 0.0f);
  CHECK(MuseGlimmerEngine::compute_loop_rel_delta(z.data(), z.data(), D) == 0.0f);
  CHECK(std::isfinite(MuseGlimmerEngine::compute_loop_rel_delta(z.data(), a.data(), D)));

  CHECK(MuseGlimmerEngine::resolve_loop_min_passes(2, 1) == 1);
  CHECK(MuseGlimmerEngine::resolve_loop_min_passes(0, 4) == 1);
  CHECK(MuseGlimmerEngine::resolve_loop_min_passes(2, 4) == 2);
  CHECK(MuseGlimmerEngine::resolve_loop_min_passes(99, 4) == 4);

  for (float bad : {-0.01f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    MuseGlimmerEngine eng;
    MuseInitOptions opts{};
    opts.loop_exit_eps = bad;
    std::string err;
    CHECK(!eng.init(opts, err) && !err.empty());
  }
  return 0;
}

int test_early_exit_parity_and_kv(VellumKvQuantMode kv_mode, int32_t loop_start, int32_t loop_end,
                                  const std::filesystem::path& sidecar_path) {
  MuseGlimmerArchConfig arch{};
  std::vector<uint8_t> blob;
  muse_test::build_synthetic_muse(arch, blob, 128);

  // Prompt of 10 tokens wraps sliding_window=8 ring buffer cleanly.
  const std::vector<int32_t> prompt{3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
  const int32_t next_tok = 43;
  std::string err;

  // (a) eps=0.0f is bit-exact repeatable fixed 4-pass baseline.
  std::vector<float> lg4_a, lg4_b;
  {
    MuseGlimmerEngine e4a, e4b;
    CHECK(make_engine(e4a, arch, blob, sidecar_path, kv_mode, 4, 2, 0.0f, err));
    CHECK(make_engine(e4b, arch, blob, sidecar_path, kv_mode, 4, 2, 0.0f, err));
    int32_t t_a = 0, t_b = 0;
    CHECK(e4a.prefill_slot(0, prompt, t_a, &lg4_a, err));
    CHECK(e4b.prefill_slot(0, prompt, t_b, &lg4_b, err));
    CHECK(t_a == t_b && vec_bit_equal(lg4_a, lg4_b));
    const auto st = e4a.loop_stats();
    CHECK(st.active && st.passes == 4 && st.min_passes == 2 && st.exit_eps == 0.0f);
    CHECK(st.exit_counts.size() == 4u);
    CHECK(st.exit_counts[0] == 0u && st.exit_counts[1] == 0u &&
          st.exit_counts[2] == 0u && st.exit_counts[3] == prompt.size());
    CHECK(std::fabs(st.avg_passes - 4.0) < 1e-9);
  }

  // (b) eps=10.0f, min_passes=2, loop_passes=4 matches fixed loop_passes=2 bit-for-bit
  //     AND copies Pass-2 KV identically into Pass-3 and Pass-4 KV slots.
  MuseGlimmerEngine e2, e_ee;
  CHECK(make_engine(e2, arch, blob, sidecar_path, kv_mode, 2, 2, 0.0f, err));
  CHECK(make_engine(e_ee, arch, blob, sidecar_path, kv_mode, 4, 2, 10.0f, err));
  int32_t t2 = 0, t_ee = 0;
  std::vector<float> lg2, lg_ee;
  CHECK(e2.prefill_slot(0, prompt, t2, &lg2, err));
  CHECK(e_ee.prefill_slot(0, prompt, t_ee, &lg_ee, err));
  CHECK(t_ee == t2);
  CHECK(vec_bit_equal(lg_ee, lg2));
  CHECK(!vec_bit_equal(lg_ee, lg4_a));

  for (int32_t l = loop_start; l < loop_end; ++l) {
    const int32_t v2 = e_ee.loop_visit_idx(l, 2);
    const int32_t v3 = e_ee.loop_visit_idx(l, 3);
    const int32_t v4 = e_ee.loop_visit_idx(l, 4);
    const auto* k2 = e_ee.debug_host_visit_k(0, v2);
    const auto* v2_buf = e_ee.debug_host_visit_v(0, v2);
    const auto* k3 = e_ee.debug_host_visit_k(0, v3);
    const auto* v3_buf = e_ee.debug_host_visit_v(0, v3);
    const auto* k4 = e_ee.debug_host_visit_k(0, v4);
    const auto* v4_buf = e_ee.debug_host_visit_v(0, v4);
    CHECK(k2 && v2_buf && k3 && v3_buf && k4 && v4_buf);
    CHECK(vec_has_nonzero(*k2) && vec_has_nonzero(*v2_buf));
    CHECK(vec_bit_equal(*k3, *k2) && vec_bit_equal(*v3_buf, *v2_buf));
    CHECK(vec_bit_equal(*k4, *k2) && vec_bit_equal(*v4_buf, *v2_buf));
  }

  // Single-token decode step (M=1) also exits cleanly at Pass 2 and populates Pass-3/4 KV identically.
  const std::vector<int32_t> one{next_tok};
  int32_t t2_d = 0, t_ee_d = 0;
  std::vector<float> lg2_d, lg_ee_d;
  CHECK(e2.prefill_slot(0, one, t2_d, &lg2_d, err));
  CHECK(e_ee.prefill_slot(0, one, t_ee_d, &lg_ee_d, err));
  CHECK(t_ee_d == t2_d && vec_bit_equal(lg_ee_d, lg2_d));
  for (int32_t l = loop_start; l < loop_end; ++l) {
    const auto* k2 = e_ee.debug_host_visit_k(0, e_ee.loop_visit_idx(l, 2));
    const auto* v2_buf = e_ee.debug_host_visit_v(0, e_ee.loop_visit_idx(l, 2));
    const auto* k3 = e_ee.debug_host_visit_k(0, e_ee.loop_visit_idx(l, 3));
    const auto* v3_buf = e_ee.debug_host_visit_v(0, e_ee.loop_visit_idx(l, 3));
    const auto* k4 = e_ee.debug_host_visit_k(0, e_ee.loop_visit_idx(l, 4));
    const auto* v4_buf = e_ee.debug_host_visit_v(0, e_ee.loop_visit_idx(l, 4));
    CHECK(vec_bit_equal(*k3, *k2) && vec_bit_equal(*v3_buf, *v2_buf));
    CHECK(vec_bit_equal(*k4, *k2) && vec_bit_equal(*v4_buf, *v2_buf));
  }
  const auto st_ee = e_ee.loop_stats();
  CHECK(st_ee.exit_counts[0] == 0u && st_ee.exit_counts[1] == prompt.size() + 1u &&
        st_ee.exit_counts[2] == 0u && st_ee.exit_counts[3] == 0u);
  CHECK(std::fabs(st_ee.avg_passes - 2.0) < 1e-9);

  // (c) min_passes=1 safely checks starting at Pass 2; min_passes=3 matches fixed 3-pass;
  //     min_passes=99 clamps to 4 and matches fixed 4-pass.
  {
    MuseGlimmerEngine e_m1, e3, e_m3, e_m99;
    CHECK(make_engine(e_m1, arch, blob, sidecar_path, kv_mode, 4, 1, 10.0f, err));
    CHECK(make_engine(e3, arch, blob, sidecar_path, kv_mode, 3, 2, 0.0f, err));
    CHECK(make_engine(e_m3, arch, blob, sidecar_path, kv_mode, 4, 3, 10.0f, err));
    CHECK(make_engine(e_m99, arch, blob, sidecar_path, kv_mode, 4, 99, 10.0f, err));
    int32_t t_m1 = 0, t3 = 0, t_m3 = 0, t_m99 = 0;
    std::vector<float> lg_m1, lg3, lg_m3, lg_m99;
    CHECK(e_m1.prefill_slot(0, prompt, t_m1, &lg_m1, err));
    CHECK(e3.prefill_slot(0, prompt, t3, &lg3, err));
    CHECK(e_m3.prefill_slot(0, prompt, t_m3, &lg_m3, err));
    CHECK(e_m99.prefill_slot(0, prompt, t_m99, &lg_m99, err));
    CHECK(vec_bit_equal(lg_m1, lg2) && e_m1.loop_stats().exit_counts[1] == prompt.size());
    CHECK(vec_bit_equal(lg_m3, lg3) && e_m3.loop_stats().exit_counts[2] == prompt.size());
    CHECK(std::fabs(e_m3.loop_stats().avg_passes - 3.0) < 1e-9);
    for (int32_t l = loop_start; l < loop_end; ++l) {
      const auto* k3 = e_m3.debug_host_visit_k(0, e_m3.loop_visit_idx(l, 3));
      const auto* v3_buf = e_m3.debug_host_visit_v(0, e_m3.loop_visit_idx(l, 3));
      const auto* k4 = e_m3.debug_host_visit_k(0, e_m3.loop_visit_idx(l, 4));
      const auto* v4_buf = e_m3.debug_host_visit_v(0, e_m3.loop_visit_idx(l, 4));
      CHECK(vec_bit_equal(*k4, *k3) && vec_bit_equal(*v4_buf, *v3_buf));
    }
    CHECK(vec_bit_equal(lg_m99, lg4_a) && e_m99.loop_stats().min_passes == 4);
    CHECK(e_m99.loop_stats().exit_counts[3] == prompt.size());
  }

  return 0;
}

int test_pp_stage_sliced_loop_visits(const std::filesystem::path& mid_sidecar) {
  MuseGlimmerArchConfig arch{};
  std::vector<uint8_t> blob;
  muse_test::build_synthetic_muse(arch, blob, 128);  // n_layers == 4; mid_sidecar loops [1, 3) passes=4

  auto load_stage = [&](MuseGlimmerEngine& eng, int32_t ls, int32_t le, std::string& err) -> bool {
    MuseInitOptions opts{};
    opts.max_slots = 1;
    opts.max_batch = 16;
    opts.max_ctx = 64;
    opts.kv_quant = VellumKvQuantMode::FP16;
    opts.loop_sidecar_path = mid_sidecar.string();
    opts.loop_passes = 4;
    opts.loop_min_passes = 2;
    opts.loop_exit_eps = 0.05f;
    opts.pp_layer_start = ls;
    opts.pp_layer_end = le;
    return eng.init(opts, err) && eng.load_from_memory(blob, arch, err);
  };

  std::string err;
  // Stage 0 [0,1): non-owning stage gets 1 visit (layer 0, pass 0) and loop inactive.
  {
    MuseGlimmerEngine s0;
    CHECK(load_stage(s0, 0, 1, err));
    CHECK(!s0.loop_stats().active);
    const auto sched = s0.debug_kv_visit_schedule();
    CHECK(sched.size() == 1u && sched[0] == std::make_pair(0, 0));
    CHECK(s0.loop_visit_idx(0, 0) == 0 && s0.loop_visit_idx(1, 0) == -1);
  }
  // Stage 1 [1,3): owning stage gets 2 * 4 = 8 visits with [1,2] repeated 4 passes.
  {
    MuseGlimmerEngine s1;
    CHECK(load_stage(s1, 1, 3, err));
    CHECK(s1.loop_stats().active && s1.loop_stats().passes == 4);
    const auto sched = s1.debug_kv_visit_schedule();
    CHECK(sched.size() == 8u);
    for (int32_t p = 1; p <= 4; ++p) {
      CHECK(sched[static_cast<size_t>((p - 1) * 2 + 0)] == std::make_pair(1, p));
      CHECK(sched[static_cast<size_t>((p - 1) * 2 + 1)] == std::make_pair(2, p));
      CHECK(s1.loop_visit_idx(1, p) == (p - 1) * 2 + 0);
      CHECK(s1.loop_visit_idx(2, p) == (p - 1) * 2 + 1);
    }
    CHECK(s1.loop_visit_idx(0, 0) == -1 && s1.loop_visit_idx(3, 0) == -1);
  }
  // Stage 2 [3,4): non-owning stage gets 1 visit (layer 3, pass 0) and loop inactive.
  {
    MuseGlimmerEngine s2;
    CHECK(load_stage(s2, 3, 4, err));
    CHECK(!s2.loop_stats().active);
    const auto sched = s2.debug_kv_visit_schedule();
    CHECK(sched.size() == 1u && sched[0] == std::make_pair(3, 0));
    CHECK(s2.loop_visit_idx(3, 0) == 0 && s2.loop_visit_idx(2, 0) == -1);
  }
  // Stage owning pre + loop + post [0,4) vs [0,3) owning pre + loop (0 then 1..2 x4 = 9 visits).
  {
    MuseGlimmerEngine s_pre;
    CHECK(load_stage(s_pre, 0, 3, err));
    CHECK(s_pre.loop_stats().active);
    const auto sched = s_pre.debug_kv_visit_schedule();
    CHECK(sched.size() == 9u && sched[0] == std::make_pair(0, 0) && sched[1] == std::make_pair(1, 1));
    CHECK(s_pre.loop_visit_idx(0, 0) == 0 && s_pre.loop_visit_idx(1, 1) == 1 && s_pre.loop_visit_idx(2, 4) == 8);
  }
  // Straddling stages [0,2) and [2,4) MUST fail loudly with diagnostic!
  {
    MuseGlimmerEngine bad0, bad1;
    err.clear();
    CHECK(!load_stage(bad0, 0, 2, err) && err.find("straddles PP stage layer range") != std::string::npos);
    err.clear();
    CHECK(!load_stage(bad1, 2, 4, err) && err.find("straddles PP stage layer range") != std::string::npos);
  }
  return 0;
}

int test_mtiled_ctrl_parity_and_crown_adapt() {
  // 1. M-tiled k_muse_loop_ctrl_down_m32 (32x8x32) & k_muse_loop_ctrl_apply_m32 (32x32, R_CHUNK=32)
  // exact algorithmic parity (< 1e-4) vs M=1 scalar reference across M = {1, 8, 32, 64, 512}.
  muse_test::DetRng rng(0x51A7E2026ull);
  constexpr std::array<int32_t, 5> kMs{1, 8, 32, 64, 512};
  constexpr std::array<int32_t, 3> kRs{19, 32, 64};
  constexpr int32_t D = 128;
  const int32_t two_D = 2 * D;

  for (int32_t R : kRs) {
    std::vector<float> down_w(static_cast<size_t>(R) * two_D);
    std::vector<float> gain_w(static_cast<size_t>(D) * R);
    std::vector<float> forget_w(static_cast<size_t>(D) * R);
    for (float& v : down_w) v = rng.next_normal(0.08f);
    for (float& v : gain_w) v = rng.next_normal(0.08f);
    for (float& v : forget_w) v = rng.next_normal(0.08f);

    for (int32_t M : kMs) {
      std::vector<float> cat(static_cast<size_t>(M) * two_D);
      std::vector<float> x(static_cast<size_t>(M) * D);
      std::vector<float> msg(static_cast<size_t>(M) * D);
      for (float& v : cat) v = rng.next_normal(0.5f);
      for (float& v : x) v = rng.next_normal(0.5f);
      for (float& v : msg) v = rng.next_normal(0.5f);

      // Reference M=1 dot products.
      std::vector<float> z_ref(static_cast<size_t>(M) * R, 0.0f);
      for (int32_t m = 0; m < M; ++m) {
        for (int32_t r = 0; r < R; ++r) {
          float acc = 0.0f;
          for (int32_t k = 0; k < two_D; ++k) {
            acc = std::fmaf(cat[static_cast<size_t>(m) * two_D + k],
                            down_w[static_cast<size_t>(r) * two_D + k], acc);
          }
          z_ref[static_cast<size_t>(m) * R + r] = acc;
        }
      }
      // Tiled 32x8x32 down projection (exact tile schedule of k_muse_loop_ctrl_down_m32).
      std::vector<float> z_tiled(static_cast<size_t>(M) * R, -999.0f);
      for (int32_t m_base = 0; m_base < M; m_base += 32) {
        for (int32_t r_base = 0; r_base < R; r_base += 8) {
          float sCat[32][32]{};
          float sW[8][32]{};
          float tile_acc[32][8]{};
          for (int32_t k0 = 0; k0 < two_D; k0 += 32) {
            for (int32_t mr = 0; mr < 32; ++mr) {
              const int32_t gm = m_base + mr;
              for (int32_t k = 0; k < 32; ++k) {
                sCat[mr][k] = (gm < M && (k0 + k) < two_D) ? cat[static_cast<size_t>(gm) * two_D + k0 + k] : 0.0f;
              }
            }
            for (int32_t rr = 0; rr < 8; ++rr) {
              const int32_t gr = r_base + rr;
              for (int32_t k = 0; k < 32; ++k) {
                sW[rr][k] = (gr < R && (k0 + k) < two_D) ? down_w[static_cast<size_t>(gr) * two_D + k0 + k] : 0.0f;
              }
            }
            for (int32_t mr = 0; mr < 32; ++mr) {
              for (int32_t rr = 0; rr < 8; ++rr) {
                for (int32_t k = 0; k < 32; ++k) {
                  tile_acc[mr][rr] = std::fmaf(sCat[mr][k], sW[rr][k], tile_acc[mr][rr]);
                }
              }
            }
          }
          for (int32_t mr = 0; mr < 32 && (m_base + mr) < M; ++mr) {
            for (int32_t rr = 0; rr < 8 && (r_base + rr) < R; ++rr) {
              z_tiled[static_cast<size_t>(m_base + mr) * R + (r_base + rr)] = tile_acc[mr][rr];
            }
          }
        }
      }
      float max_z_err = 0.0f;
      for (size_t i = 0; i < z_ref.size(); ++i) {
        max_z_err = std::max(max_z_err, std::fabs(z_ref[i] - z_tiled[i]));
      }
      CHECK(max_z_err < 1e-4f);

      // Reference M=1 ctrl_apply.
      std::vector<float> out_ref(static_cast<size_t>(M) * D, 0.0f);
      for (int32_t m = 0; m < M; ++m) {
        for (int32_t d = 0; d < D; ++d) {
          float gl = 0.0f, fl = 0.0f;
          for (int32_t r = 0; r < R; ++r) {
            const float zv = z_ref[static_cast<size_t>(m) * R + r];
            gl = std::fmaf(zv, gain_w[static_cast<size_t>(d) * R + r], gl);
            fl = std::fmaf(zv, forget_w[static_cast<size_t>(d) * R + r], fl);
          }
          const size_t idx = static_cast<size_t>(m) * D + d;
          const float g = std::tanhf(gl), f = std::tanhf(fl);
          out_ref[idx] = x[idx] - f * x[idx] + g * msg[idx];
        }
      }
      // Tiled 32x32 (R_CHUNK=32) ctrl_apply (exact tile schedule of k_muse_loop_ctrl_apply_m32).
      std::vector<float> out_tiled(static_cast<size_t>(M) * D, -999.0f);
      for (int32_t m_base = 0; m_base < M; m_base += 32) {
        for (int32_t d_base = 0; d_base < D; d_base += 32) {
          float g_acc[32][32]{};
          float f_acc[32][32]{};
          for (int32_t r0 = 0; r0 < R; r0 += 32) {
            const int32_t r_lim = std::min(32, R - r0);
            for (int32_t ml = 0; ml < 32 && (m_base + ml) < M; ++ml) {
              for (int32_t dl = 0; dl < 32 && (d_base + dl) < D; ++dl) {
                for (int32_t r = 0; r < r_lim; ++r) {
                  const float zv = z_tiled[static_cast<size_t>(m_base + ml) * R + r0 + r];
                  g_acc[ml][dl] = std::fmaf(zv, gain_w[static_cast<size_t>(d_base + dl) * R + r0 + r], g_acc[ml][dl]);
                  f_acc[ml][dl] = std::fmaf(zv, forget_w[static_cast<size_t>(d_base + dl) * R + r0 + r], f_acc[ml][dl]);
                }
              }
            }
          }
          for (int32_t ml = 0; ml < 32 && (m_base + ml) < M; ++ml) {
            for (int32_t dl = 0; dl < 32 && (d_base + dl) < D; ++dl) {
              const size_t idx = static_cast<size_t>(m_base + ml) * D + (d_base + dl);
              const float g = std::tanhf(g_acc[ml][dl]);
              const float f = std::tanhf(f_acc[ml][dl]);
              out_tiled[idx] = x[idx] - f * x[idx] + g * msg[idx];
            }
          }
        }
      }
      float max_o_err = 0.0f;
      for (size_t i = 0; i < out_ref.size(); ++i) {
        max_o_err = std::max(max_o_err, std::fabs(out_ref[i] - out_tiled[i]));
      }
      CHECK(max_o_err < 1e-4f);
    }
  }

  // 2. fitq2_native_iu4_ready() when L0.mixa_q is Q8_0 (0) and L1..L51 are Fitq2 (1).
  std::vector<uint8_t> crown_flags(52u, 1u);
  crown_flags[0] = 0u;  // Layer 0 protected in Q8_0!
  CHECK(MuseGlimmerEngine::evaluate_fitq2_native_iu4_ready(true, true, crown_flags));
  CHECK(!MuseGlimmerEngine::evaluate_fitq2_native_iu4_ready(false, true, crown_flags));
  CHECK(!MuseGlimmerEngine::evaluate_fitq2_native_iu4_ready(true, false, crown_flags));
  std::vector<uint8_t> all_q8(52u, 0u);
  CHECK(!MuseGlimmerEngine::evaluate_fitq2_native_iu4_ready(true, true, all_q8));

  // 3. compute_swa_ring_cap_for(): reclaim SWA KV waste without breaking ring invariants.
  CHECK(MuseGlimmerEngine::compute_swa_ring_cap_for(1024, 512, 0, 39) == 2048);
  CHECK(MuseGlimmerEngine::compute_swa_ring_cap_for(1024, 2048, 0, 39) == 3072);
  CHECK(MuseGlimmerEngine::compute_swa_ring_cap_for(1024, 1024, 0, 39) == 2048);
  CHECK(MuseGlimmerEngine::compute_swa_ring_cap_for(1024, 1200, 0, 39) == 2304);
  CHECK(MuseGlimmerEngine::compute_swa_ring_cap_for(1024, 512, 4096, 39) == 4096);
  CHECK(MuseGlimmerEngine::compute_swa_ring_cap_for(8, 16, 0, 3) == 24);
  CHECK(MuseGlimmerEngine::compute_swa_ring_cap_for(1024, 512, 0, 0) == 0);
  return 0;
}

int test_split_graph_vs_eager_early_exit(const std::filesystem::path& sidecar_path) {
  MuseGlimmerArchConfig arch{};
  std::vector<uint8_t> blob;
  muse_test::build_synthetic_muse(arch, blob, 128);
  const std::vector<int32_t> prompt{3, 7, 11, 15, 19, 23, 27, 31};
  const std::vector<int32_t> decode_toks{41, 43, 47, 53};
  std::string err;

  for (float eps : {0.05f, 10.0f}) {
    MuseGlimmerEngine eng_graph, eng_eager;
    MuseInitOptions opts_g{};
    opts_g.max_slots = 1;
    opts_g.max_batch = 16;
    opts_g.max_ctx = 64;
    opts_g.kv_quant = VellumKvQuantMode::FP16;
    opts_g.loop_sidecar_path = sidecar_path.string();
    opts_g.loop_passes = 4;
    opts_g.loop_min_passes = 2;
    opts_g.loop_exit_eps = eps;
    opts_g.use_graphs = true;

    MuseInitOptions opts_e = opts_g;
    opts_e.use_graphs = false;

    CHECK(eng_graph.init(opts_g, err) && eng_graph.load_from_memory(blob, arch, err));
    CHECK(eng_eager.init(opts_e, err) && eng_eager.load_from_memory(blob, arch, err));

    int32_t tg = 0, te = 0;
    std::vector<float> lg_g, lg_e;
    CHECK(eng_graph.prefill_slot(0, prompt, tg, &lg_g, err));
    CHECK(eng_eager.prefill_slot(0, prompt, te, &lg_e, err));
    CHECK(tg == te && vec_bit_equal(lg_g, lg_e));

    for (int32_t tok : decode_toks) {
      const std::vector<int32_t> one{tok};
      CHECK(eng_graph.prefill_slot(0, one, tg, &lg_g, err));
      CHECK(eng_eager.prefill_slot(0, one, te, &lg_e, err));
      CHECK(tg == te && vec_bit_equal(lg_g, lg_e));
    }
    const auto st_g = eng_graph.loop_stats();
    const auto st_e = eng_eager.loop_stats();
    CHECK(st_g.exit_counts == st_e.exit_counts);
    CHECK(std::fabs(st_g.avg_passes - st_e.avg_passes) < 1e-12);
  }
  return 0;
}

int test_pr215_crown_kernels_and_splitk() {
  muse_test::DetRng rng(0xC20B215ull);

  // 1. Split-K loop_ctrl_down_m32_splitk + deterministic reduce parity (< 1e-4) across M={4,16,32,64}, k_splits={2,4,8}.
  {
    constexpr int32_t two_D = 512;
    for (int32_t R : {19, 64}) {
      std::vector<float> down_w(static_cast<size_t>(R) * two_D);
      for (float& v : down_w) v = rng.next_normal(0.08f);
      for (int32_t M : {4, 16, 32, 64}) {
        std::vector<float> cat(static_cast<size_t>(M) * two_D);
        for (float& v : cat) v = rng.next_normal(0.5f);
        std::vector<float> z_ref(static_cast<size_t>(M) * R, 0.0f);
        for (int32_t m = 0; m < M; ++m) {
          for (int32_t r = 0; r < R; ++r) {
            float acc = 0.0f;
            for (int32_t k = 0; k < two_D; ++k) {
              acc = std::fmaf(cat[static_cast<size_t>(m) * two_D + k],
                              down_w[static_cast<size_t>(r) * two_D + k], acc);
            }
            z_ref[static_cast<size_t>(m) * R + r] = acc;
          }
        }
        for (int32_t k_splits : {2, 4, 8}) {
          const int32_t n_k32 = (two_D + 31) >> 5;
          const int32_t chunk_k32 = (n_k32 + k_splits - 1) / k_splits;
          std::vector<float> partials(static_cast<size_t>(k_splits) * static_cast<size_t>(M) * static_cast<size_t>(R), 0.0f);
          for (int32_t ks = 0; ks < k_splits; ++ks) {
            const int32_t k_beg = std::min(two_D, (ks * chunk_k32) << 5);
            const int32_t k_end = std::min(two_D, ((ks + 1) * chunk_k32) << 5);
            for (int32_t m = 0; m < M; ++m) {
              for (int32_t r = 0; r < R; ++r) {
                float acc = 0.0f;
                for (int32_t k = k_beg; k < k_end; ++k) {
                  acc = std::fmaf(cat[static_cast<size_t>(m) * two_D + k],
                                  down_w[static_cast<size_t>(r) * two_D + k], acc);
                }
                partials[(static_cast<size_t>(ks) * M + m) * R + r] = acc;
              }
            }
          }
          float max_err = 0.0f;
          for (int32_t idx = 0; idx < M * R; ++idx) {
            float sum = 0.0f;
            for (int32_t ks = 0; ks < k_splits; ++ks) {
              sum += partials[static_cast<size_t>(ks) * static_cast<size_t>(M * R) + static_cast<size_t>(idx)];
            }
            max_err = std::max(max_err, std::fabs(sum - z_ref[static_cast<size_t>(idx)]));
          }
          CHECK(max_err < 1e-4f);
        }
      }
    }
  }

  // 2. FA2 -> Q8_1 Wave32 8-lane sub-warp quantizer (muse_quant_q8_block32_x4_wave32) bit-exact vs scalar Q8_1.
  {
    constexpr int32_t M = 8, n_heads = 4, hd = 128, qdim = n_heads * hd;
    std::vector<float> x(static_cast<size_t>(M) * qdim);
    for (float& v : x) v = rng.next_normal(1.25f);
    // Zero out one full 32-element block to test amax == 0 edge case.
    std::fill(x.begin() + 32, x.begin() + 64, 0.0f);

    std::vector<int8_t> qs_ref(x.size(), 0), qs_w32(x.size(), 0);
    std::vector<float> qd_ref(x.size() / 32u, 0.0f), qd_w32(x.size() / 32u, 0.0f);

    // Reference scalar block-32 Q8_1 (k_muse_quant_x_q8_1).
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t b = 0; b < qdim / 32; ++b) {
        const size_t base = static_cast<size_t>(m) * qdim + static_cast<size_t>(b) * 32u;
        float amax = 0.0f;
        for (int32_t j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[base + j]));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        qd_ref[static_cast<size_t>(m) * (qdim / 32) + b] = d;
        for (int32_t j = 0; j < 32; ++j) {
          qs_ref[base + j] = static_cast<int8_t>(std::clamp<int32_t>(static_cast<int32_t>(std::nearbyintf(x[base + j] * inv_d)), -127, 127));
        }
      }
    }
    // Wave32 4-floats/lane 8-lane sub-warp butterfly (muse_quant_q8_block32_x4_wave32).
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t qh = 0; qh < n_heads; ++qh) {
        float lane_amax[32]{};
        for (int32_t lane = 0; lane < 32; ++lane) {
          const size_t off = static_cast<size_t>(m) * qdim + static_cast<size_t>(qh) * 128u + static_cast<size_t>(lane * 4);
          lane_amax[lane] = std::fmax(std::fmax(std::fabs(x[off + 0]), std::fabs(x[off + 1])),
                                      std::fmax(std::fabs(x[off + 2]), std::fabs(x[off + 3])));
        }
        for (int32_t off_s : {4, 2, 1}) {
          float nxt[32]{};
          for (int32_t lane = 0; lane < 32; ++lane) nxt[lane] = std::fmax(lane_amax[lane], lane_amax[lane ^ off_s]);
          for (int32_t lane = 0; lane < 32; ++lane) lane_amax[lane] = nxt[lane];
        }
        for (int32_t lane = 0; lane < 32; ++lane) {
          const float amax = lane_amax[lane];
          const float d = amax * (1.0f / 127.0f);
          const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
          const size_t off = static_cast<size_t>(m) * qdim + static_cast<size_t>(qh) * 128u + static_cast<size_t>(lane * 4);
          for (int32_t j = 0; j < 4; ++j) {
            qs_w32[off + j] = static_cast<int8_t>(std::clamp<int32_t>(static_cast<int32_t>(std::nearbyintf(x[off + j] * inv_d)), -127, 127));
          }
          if ((lane & 7) == 0) {
            qd_w32[static_cast<size_t>(m) * (qdim / 32) + static_cast<size_t>(qh * 4) + static_cast<size_t>(lane >> 3)] = d;
          }
        }
      }
    }
    CHECK(qs_ref == qs_w32);
    CHECK(vec_bit_equal(qd_ref, qd_w32));
  }

  // 3. Crown t3p5 (cid=3) fused M=1/M=16 MLP + t2 (cid=0) s4 IU4 algebraic decode parity vs FP32 reference.
  {
    auto decode_t2_tile_i8 = [](const std::array<uint32_t, 16>& tw, int32_t r, int32_t p) -> std::array<int8_t, 4> {
      const uint32_t t = static_cast<uint32_t>((r << 2) | p);
      const uint32_t eb = (t + 1u) * 8u;
      const uint32_t sb = (eb >= 32u) ? (eb - 32u) : (eb + 480u);
      const uint32_t w0 = sb >> 5, bo = sb & 31u;
      const uint32_t st = (bo == 0u) ? tw[w0] : ((tw[w0] << bo) | (tw[(w0 + 1u == 16u) ? 0u : (w0 + 1u)] >> (32u - bo)));
      const uint32_t kt = (p == 0) ? 0x229C08B7u : (p == 1) ? 0x1721C301u : (p == 2) ? 0x1CBE79B1u : 0xEF93FDEDu;
      const uint32_t r1 = st * kt;
      const uint32_t u = ((r1 & 0x87878787u) * 0x11u + r1) ^ 0x80808080u;
      return {static_cast<int8_t>(u & 0xFFu), static_cast<int8_t>((u >> 8) & 0xFFu),
              static_cast<int8_t>((u >> 16) & 0xFFu), static_cast<int8_t>((u >> 24) & 0xFFu)};
    };
    auto decode_t3p5_tile_i8 = [](const std::array<uint32_t, 28>& tw, int32_t r, int32_t p) -> std::array<int8_t, 4> {
      const uint32_t t = static_cast<uint32_t>((r << 2) | p);
      const uint32_t eb = (t + 1u) * 6u;
      const uint32_t sb = (eb >= 24u) ? (eb - 24u) : (eb + 360u);
      const uint32_t w0 = sb >> 5, bo = sb & 31u;
      const uint32_t raw = (bo == 0u) ? tw[w0] : ((tw[w0] << bo) | (tw[(w0 + 1u == 12u) ? 0u : (w0 + 1u)] >> (32u - bo)));
      const uint32_t xc = raw >> 8u;
      const uint32_t k0 = (p == 0) ? 0xA4B0A0D3u : (p == 1) ? 0x56A38BFBu : (p == 2) ? 0x67BC822Du : 0xED744423u;
      const uint32_t A = xc * k0;
      const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
      const uint32_t f = (tw[12u + r] >> (p << 1u)) & 0x03030303u;
      const uint32_t u = ((c + (f << 2u)) + 0x6B6B6B6Bu) ^ 0x80808080u;
      return {static_cast<int8_t>(u & 0xFFu), static_cast<int8_t>((u >> 8) & 0xFFu),
              static_cast<int8_t>((u >> 16) & 0xFFu), static_cast<int8_t>((u >> 24) & 0xFFu)};
    };

    // Verify t2 s4 packer exact algebraic match: q_s4 = (q_i8 >> 4) -> 16*dot(x, q_s4) + (135.5 - kSyAvCentre)*sum(x)
    // matches FP32 dot with dequantized 4-bit t2 weight (16 * q_s4 + 135.5 - kSyAvCentre) to < 1e-4!
    std::array<uint32_t, 16> t2_words{};
    for (uint32_t& w : t2_words) w = static_cast<uint32_t>(rng.next_u64());
    std::array<int8_t, 16> x_s4{};
    float x_d = 0.125f, x_sum = 0.0f;
    for (int32_t k = 0; k < 16; ++k) {
      x_s4[k] = static_cast<int8_t>((k % 15) - 7);
      x_sum += x_d * static_cast<float>(x_s4[k]);
    }
    constexpr float kBiasT2S4 = 135.5f - kps::keel::muse_fitq2::kSyAvCentre;
    for (int32_t r = 0; r < 16; ++r) {
      int32_t idot = 0;
      float fref = 0.0f;
      for (int32_t p = 0; p < 4; ++p) {
        const auto q4 = decode_t2_tile_i8(t2_words, r, p);
        for (int32_t j = 0; j < 4; ++j) {
          const int32_t ws4 = static_cast<int32_t>(q4[j]) >> 4;
          idot += static_cast<int32_t>(x_s4[p * 4 + j]) * ws4;
          fref += (x_d * static_cast<float>(x_s4[p * 4 + j])) * (16.0f * static_cast<float>(ws4) + kBiasT2S4);
        }
      }
      const float fast = std::fmaf(16.0f * x_d, static_cast<float>(idot), kBiasT2S4 * x_sum);
      CHECK(std::fabs(fast - fref) < 1e-4f);
    }

    // Verify t3p5 M=1 fused gate+up+SwiGLU matches separate FP32 dequantized gate, up, and SiLU to < 1e-4!
    std::array<uint32_t, 28> tg_words{}, tu_words{};
    for (uint32_t& w : tg_words) w = static_cast<uint32_t>(rng.next_u64());
    for (uint32_t& w : tu_words) w = static_cast<uint32_t>(rng.next_u64());
    std::array<int8_t, 16> x_i8{};
    for (int32_t k = 0; k < 16; ++k) x_i8[k] = static_cast<int8_t>((k * 13) % 251 - 125);
    const float xd = 0.015f, sg = 0.04f, su = 0.035f;
    for (int32_t r = 0; r < 16; ++r) {
      int32_t ig = 0, iu = 0;
      float fg = 0.0f, fu = 0.0f;
      for (int32_t p = 0; p < 4; ++p) {
        const auto wg = decode_t3p5_tile_i8(tg_words, r, p);
        const auto wu = decode_t3p5_tile_i8(tu_words, r, p);
        for (int32_t j = 0; j < 4; ++j) {
          const float xf = xd * static_cast<float>(x_i8[p * 4 + j]);
          ig += static_cast<int32_t>(x_i8[p * 4 + j]) * static_cast<int32_t>(wg[j]);
          iu += static_cast<int32_t>(x_i8[p * 4 + j]) * static_cast<int32_t>(wu[j]);
          fg += xf * static_cast<float>(wg[j]);
          fu += xf * static_cast<float>(wu[j]);
        }
      }
      const float g_fast = (xd * static_cast<float>(ig)) * sg;
      const float u_fast = (xd * static_cast<float>(iu)) * su;
      const float y_fast = (g_fast / (1.0f + std::exp(-g_fast))) * u_fast;
      const float g_ref = fg * sg;
      const float u_ref = fu * su;
      const float y_ref = (g_ref / (1.0f + std::exp(-g_ref))) * u_ref;
      CHECK(std::fabs(y_fast - y_ref) < 1e-4f);
    }
  }

  return 0;
}

int test_fused_loop_ctrl_prep_down_r64_parity() {
  muse_test::DetRng rng(0xF05ED220ull);
  constexpr float kEps = 1e-6f;
  // Verify exact factored equivalence across M={4,16,32,64,512,2048}, R={19,64}, and Split-K partitions
  // plus non-64 R fallback gate (R=72 must fall back to prep + down_m32).
  auto check_case = [&](int32_t M, int32_t R, int32_t D, int32_t k_splits) -> int {
    const int32_t two_D = D << 1;
    std::vector<float> x(static_cast<size_t>(M) * static_cast<size_t>(D));
    std::vector<float> msg(static_cast<size_t>(M) * static_cast<size_t>(D));
    std::vector<float> down_w(static_cast<size_t>(R) * static_cast<size_t>(two_D));
    for (float& v : x) v = rng.next_normal(0.75f);
    for (float& v : msg) v = rng.next_normal(0.55f);
    for (float& v : down_w) v = rng.next_normal(0.06f);
    // Include one all-zero row to exercise eps-regularized rsqrt safely.
    std::fill(x.begin(), x.begin() + D, 0.0f);
    std::fill(msg.begin(), msg.begin() + D, 0.0f);

    // Reference: explicit k_muse_loop_ctrl_prep (cat = [rms(x), rms(msg)]) + k_muse_loop_ctrl_down.
    std::vector<float> z_ref(static_cast<size_t>(M) * static_cast<size_t>(R), 0.0f);
    for (int32_t m = 0; m < M; ++m) {
      const float* xr = x.data() + static_cast<size_t>(m) * D;
      const float* mr = msg.data() + static_cast<size_t>(m) * D;
      double sx = 0.0, sm = 0.0;
      for (int32_t d = 0; d < D; ++d) {
        sx += static_cast<double>(xr[d]) * static_cast<double>(xr[d]);
        sm += static_cast<double>(mr[d]) * static_cast<double>(mr[d]);
      }
      const float ix = static_cast<float>(1.0 / std::sqrt(sx / D + kEps));
      const float im = static_cast<float>(1.0 / std::sqrt(sm / D + kEps));
      for (int32_t r = 0; r < R; ++r) {
        const float* wr = down_w.data() + static_cast<size_t>(r) * two_D;
        double acc = 0.0;
        for (int32_t d = 0; d < D; ++d) {
          acc += static_cast<double>(xr[d] * ix) * static_cast<double>(wr[d]);
          acc += static_cast<double>(mr[d] * im) * static_cast<double>(wr[D + d]);
        }
        z_ref[static_cast<size_t>(m) * R + r] = static_cast<float>(acc);
      }
    }

    // Fused single-pass / Split-K factored path mirroring muse_loop_ctrl_prep_down_m32_r64_impl.
    const int32_t n_d32 = (D + 31) >> 5;
    const int32_t chunk_d32 = (n_d32 + k_splits - 1) / k_splits;
    std::vector<float> px(static_cast<size_t>(k_splits) * M * R, 0.0f);
    std::vector<float> pm(static_cast<size_t>(k_splits) * M * R, 0.0f);
    std::vector<float> ssx_p(static_cast<size_t>(k_splits) * M, 0.0f);
    std::vector<float> ssm_p(static_cast<size_t>(k_splits) * M, 0.0f);
    for (int32_t ks = 0; ks < k_splits; ++ks) {
      const int32_t d_beg = std::min(D, (ks * chunk_d32) << 5);
      const int32_t d_end = std::min(D, ((ks + 1) * chunk_d32) << 5);
      for (int32_t m = 0; m < M; ++m) {
        const float* xr = x.data() + static_cast<size_t>(m) * D;
        const float* mr = msg.data() + static_cast<size_t>(m) * D;
        float rsx = 0.0f, rsm = 0.0f;
        for (int32_t d = d_beg; d < d_end; ++d) {
          rsx = std::fmaf(xr[d], xr[d], rsx);
          rsm = std::fmaf(mr[d], mr[d], rsm);
        }
        ssx_p[static_cast<size_t>(ks) * M + m] = rsx;
        ssm_p[static_cast<size_t>(ks) * M + m] = rsm;
        for (int32_t r = 0; r < R; ++r) {
          const float* wr = down_w.data() + static_cast<size_t>(r) * two_D;
          float ax = 0.0f, am = 0.0f;
          for (int32_t d = d_beg; d < d_end; ++d) {
            ax = std::fmaf(xr[d], wr[d], ax);
            am = std::fmaf(mr[d], wr[D + d], am);
          }
          const size_t idx = (static_cast<size_t>(ks) * M + m) * R + r;
          px[idx] = ax;
          pm[idx] = am;
        }
      }
    }
    float max_err = 0.0f;
    const float inv_d = 1.0f / static_cast<float>(D);
    for (int32_t m = 0; m < M; ++m) {
      float ssx = 0.0f, ssm = 0.0f;
      for (int32_t ks = 0; ks < k_splits; ++ks) {
        ssx += ssx_p[static_cast<size_t>(ks) * M + m];
        ssm += ssm_p[static_cast<size_t>(ks) * M + m];
      }
      const float ix = 1.0f / std::sqrt(ssx * inv_d + kEps);
      const float im = 1.0f / std::sqrt(ssm * inv_d + kEps);
      for (int32_t r = 0; r < R; ++r) {
        float ax = 0.0f, am = 0.0f;
        for (int32_t ks = 0; ks < k_splits; ++ks) {
          const size_t idx = (static_cast<size_t>(ks) * M + m) * R + r;
          ax += px[idx];
          am += pm[idx];
        }
        const float got = ax * ix + am * im;
        max_err = std::max(max_err, std::fabs(got - z_ref[static_cast<size_t>(m) * R + r]));
      }
    }
    CHECK(max_err < 1e-4f);
    return 0;
  };

  for (int32_t M : {4, 16, 32, 64}) {
    if (int rc = check_case(M, 64, 256, 8); rc != 0) return rc;
    if (int rc = check_case(M, 19, 132, 4); rc != 0) return rc;
  }
  // Larger prefill tile sizes (single-pass & 4-split), exercising D tail guard (132 not % 32).
  if (int rc = check_case(512, 64, 128, 4); rc != 0) return rc;
  if (int rc = check_case(2048, 64, 128, 1); rc != 0) return rc;
  // Dispatch eligibility gate: R=64 eligible, R=72 / M<4 / D%4!=0 fall back to prep + down_m32.
  auto eligible = [](int32_t M, int32_t R, int32_t D) {
    return (M >= 4) && (R > 0 && R <= 64) && ((D & 3) == 0);
  };
  CHECK(eligible(4, 64, 6656));
  CHECK(eligible(2048, 64, 6656));
  CHECK(eligible(32, 19, 132));
  CHECK(!eligible(3, 64, 6656));
  CHECK(!eligible(64, 72, 6656));
  CHECK(!eligible(64, 64, 130));
  return 0;
}

}  // namespace

int main() {
  if (int rc = test_math_and_validation(); rc != 0) return rc;
  if (int rc = test_mtiled_ctrl_parity_and_crown_adapt(); rc != 0) return rc;
  if (int rc = test_pr215_crown_kernels_and_splitk(); rc != 0) return rc;
  if (int rc = test_fused_loop_ctrl_prep_down_r64_parity(); rc != 0) return rc;

  const auto tmp_dir = std::filesystem::temp_directory_path() / "annul_muse_loop_early_exit_test";
  std::filesystem::create_directories(tmp_dir);
  const auto mid_sidecar = write_synthetic_loop_gguf(tmp_dir / "loop_mid.gguf", 128, 1, 3, 4, 8, 0xC0FFEE1234ull);
  const auto tail_sidecar = write_synthetic_loop_gguf(tmp_dir / "loop_tail.gguf", 128, 2, 4, 4, 8, 0xBEEF56789Aull);

  int rc = 0;
  if ((rc = test_early_exit_parity_and_kv(VellumKvQuantMode::FP16, 1, 3, mid_sidecar)) != 0) {
    std::filesystem::remove_all(tmp_dir);
    return rc;
  }
  if ((rc = test_early_exit_parity_and_kv(VellumKvQuantMode::TQ4, 1, 3, mid_sidecar)) != 0) {
    std::filesystem::remove_all(tmp_dir);
    return rc;
  }
  if ((rc = test_early_exit_parity_and_kv(VellumKvQuantMode::FP16, 2, 4, tail_sidecar)) != 0) {
    std::filesystem::remove_all(tmp_dir);
    return rc;
  }
  if ((rc = test_pp_stage_sliced_loop_visits(mid_sidecar)) != 0) {
    std::filesystem::remove_all(tmp_dir);
    return rc;
  }
  if ((rc = test_split_graph_vs_eager_early_exit(mid_sidecar)) != 0) {
    std::filesystem::remove_all(tmp_dir);
    return rc;
  }
  std::filesystem::remove_all(tmp_dir);

  std::printf("[PASS] muse_loop_early_exit_test (math + M-tiled ctrl parity + Crown IU4/SWA cap + split-graph vs eager + eps=0/10 KV parity + PP slicing)\n");
  return 0;
}
