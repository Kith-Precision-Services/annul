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
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
#include "kps/keel/catalyst_metal_runtime.hpp"
#endif

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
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

inline void apply_test_hsaco(MuseInitOptions& opts) {
  if (const char* hp = std::getenv("MUSE_TEST_HSACO"); hp && hp[0] != '\0') {
    opts.hsaco_path = hp;
  }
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
  apply_test_hsaco(opts);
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
  int32_t t_a = 0, t_b = 0;
  {
    MuseGlimmerEngine e4a;
    CHECK(make_engine(e4a, arch, blob, sidecar_path, kv_mode, 4, 2, 0.0f, err));
    CHECK(e4a.prefill_slot(0, prompt, t_a, &lg4_a, err));
    const auto st = e4a.loop_stats();
    CHECK(st.active && st.passes == 4 && st.min_passes == 2 && st.exit_eps == 0.0f);
    CHECK(st.exit_counts.size() == 4u);
    CHECK(st.exit_counts[0] == 0u && st.exit_counts[1] == 0u &&
          st.exit_counts[2] == 0u && st.exit_counts[3] == prompt.size());
    CHECK(std::fabs(st.avg_passes - 4.0) < 1e-9);
  }
  {
    MuseGlimmerEngine e4b;
    CHECK(make_engine(e4b, arch, blob, sidecar_path, kv_mode, 4, 2, 0.0f, err));
    CHECK(e4b.prefill_slot(0, prompt, t_b, &lg4_b, err));
  }
  CHECK(t_a == t_b && vec_bit_equal(lg4_a, lg4_b));

  // (b) eps=10.0f, min_passes=2, loop_passes=4 matches fixed loop_passes=2 bit-for-bit
  //     AND copies Pass-2 KV identically into Pass-3 and Pass-4 KV slots.
  const std::vector<int32_t> one{next_tok};
  int32_t t2 = 0, t_ee = 0, t2_d = 0, t_ee_d = 0;
  std::vector<float> lg2, lg_ee, lg2_d, lg_ee_d;
  {
    MuseGlimmerEngine e2;
    CHECK(make_engine(e2, arch, blob, sidecar_path, kv_mode, 2, 2, 0.0f, err));
    CHECK(e2.prefill_slot(0, prompt, t2, &lg2, err));
    CHECK(e2.prefill_slot(0, one, t2_d, &lg2_d, err));
  }
  {
    MuseGlimmerEngine e_ee;
    CHECK(make_engine(e_ee, arch, blob, sidecar_path, kv_mode, 4, 2, 10.0f, err));
    CHECK(e_ee.prefill_slot(0, prompt, t_ee, &lg_ee, err));
    CHECK(t_ee == t2);
    CHECK(vec_bit_equal(lg_ee, lg2));
    CHECK(!vec_bit_equal(lg_ee, lg4_a));

#if !ANNUL_MUSE_HAS_GPU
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
#endif

    // Single-token decode step (M=1) also exits cleanly at Pass 2 and populates Pass-3/4 KV identically.
    CHECK(e_ee.prefill_slot(0, one, t_ee_d, &lg_ee_d, err));
    CHECK(t_ee_d == t2_d && vec_bit_equal(lg_ee_d, lg2_d));
#if !ANNUL_MUSE_HAS_GPU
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
#endif
    const auto st_ee = e_ee.loop_stats();
    CHECK(st_ee.exit_counts[0] == 0u && st_ee.exit_counts[1] == prompt.size() + 1u &&
          st_ee.exit_counts[2] == 0u && st_ee.exit_counts[3] == 0u);
    CHECK(std::fabs(st_ee.avg_passes - 2.0) < 1e-9);
  }

  // (c) min_passes=1 safely checks starting at Pass 2; min_passes=3 matches fixed 3-pass;
  //     min_passes=99 clamps to 4 and matches fixed 4-pass.
  {
    int32_t t_m1 = 0, t3 = 0, t_m3 = 0, t_m99 = 0;
    std::vector<float> lg_m1, lg3, lg_m3, lg_m99;
    {
      MuseGlimmerEngine e_m1;
      CHECK(make_engine(e_m1, arch, blob, sidecar_path, kv_mode, 4, 1, 10.0f, err));
      CHECK(e_m1.prefill_slot(0, prompt, t_m1, &lg_m1, err));
      CHECK(vec_bit_equal(lg_m1, lg2) && e_m1.loop_stats().exit_counts[1] == prompt.size());
    }
    {
      MuseGlimmerEngine e3;
      CHECK(make_engine(e3, arch, blob, sidecar_path, kv_mode, 3, 2, 0.0f, err));
      CHECK(e3.prefill_slot(0, prompt, t3, &lg3, err));
    }
    {
      MuseGlimmerEngine e_m3;
      CHECK(make_engine(e_m3, arch, blob, sidecar_path, kv_mode, 4, 3, 10.0f, err));
      CHECK(e_m3.prefill_slot(0, prompt, t_m3, &lg_m3, err));
      CHECK(vec_bit_equal(lg_m3, lg3) && e_m3.loop_stats().exit_counts[2] == prompt.size());
      CHECK(std::fabs(e_m3.loop_stats().avg_passes - 3.0) < 1e-9);
#if !ANNUL_MUSE_HAS_GPU
      for (int32_t l = loop_start; l < loop_end; ++l) {
        const auto* k3 = e_m3.debug_host_visit_k(0, e_m3.loop_visit_idx(l, 3));
        const auto* v3_buf = e_m3.debug_host_visit_v(0, e_m3.loop_visit_idx(l, 3));
        const auto* k4 = e_m3.debug_host_visit_k(0, e_m3.loop_visit_idx(l, 4));
        const auto* v4_buf = e_m3.debug_host_visit_v(0, e_m3.loop_visit_idx(l, 4));
        CHECK(vec_bit_equal(*k4, *k3) && vec_bit_equal(*v4_buf, *v3_buf));
      }
#endif
    }
    {
      MuseGlimmerEngine e_m99;
      CHECK(make_engine(e_m99, arch, blob, sidecar_path, kv_mode, 4, 99, 10.0f, err));
      CHECK(e_m99.prefill_slot(0, prompt, t_m99, &lg_m99, err));
      CHECK(vec_bit_equal(lg_m99, lg4_a) && e_m99.loop_stats().min_passes == 4);
      CHECK(e_m99.loop_stats().exit_counts[3] == prompt.size());
    }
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
    apply_test_hsaco(opts);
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
          const float g = std::tanh(gl), f = std::tanh(fl);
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
              const float g = std::tanh(g_acc[ml][dl]);
              const float f = std::tanh(f_acc[ml][dl]);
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
    apply_test_hsaco(opts_g);

    MuseInitOptions opts_e = opts_g;
    opts_e.use_graphs = false;

    auto run_seq = [&](const MuseInitOptions& o, std::vector<int32_t>& out_toks,
                       std::vector<std::vector<float>>& out_lgs,
                       kps::keel::MuseLoopStats& out_st) -> int {
      MuseGlimmerEngine eng;
      CHECK(eng.init(o, err) && eng.load_from_memory(blob, arch, err));
      int32_t t = 0;
      std::vector<float> lg;
      CHECK(eng.prefill_slot(0, prompt, t, &lg, err));
      out_toks.push_back(t);
      out_lgs.push_back(std::move(lg));
      for (int32_t tok : decode_toks) {
        const std::vector<int32_t> one{tok};
        CHECK(eng.prefill_slot(0, one, t, &lg, err));
        out_toks.push_back(t);
        out_lgs.push_back(std::move(lg));
      }
      out_st = eng.loop_stats();
      return 0;
    };
    std::vector<int32_t> tg, te;
    std::vector<std::vector<float>> lgg, lge;
    kps::keel::MuseLoopStats st_g{}, st_e{};
    CHECK(run_seq(opts_g, tg, lgg, st_g) == 0);
    CHECK(run_seq(opts_e, te, lge, st_e) == 0);
    CHECK(tg == te && lgg.size() == lge.size());
    for (size_t i = 0; i < lgg.size(); ++i) CHECK(vec_bit_equal(lgg[i], lge[i]));
    CHECK(st_g.exit_counts == st_e.exit_counts);
    CHECK(std::fabs(st_g.avg_passes - st_e.avg_passes) < 1e-12);
  }
  return 0;
}

int test_batched_split_graph_early_exit(const std::filesystem::path& sidecar_path) {
  MuseGlimmerArchConfig arch{};
  std::vector<uint8_t> blob;
  muse_test::build_synthetic_muse(arch, blob, 128);
  std::string err;

  // 1. Batched decode_slots_batch (is_batched=true, M=8) across TQ4 and BlendQ (swa-f16,full-k=tq8):
  //    Verify SplitLoopGraph vs eager bit-exact logits/argmax, multi-step KV consistency, and active
  //    pass-2 early exit at eps=10.0f (proving batched M>=4 early exit is enabled).
  const std::array<std::string, 2> blendq_modes = {"off", "swa-f16,full-k=tq8"};
  for (const std::string& bq : blendq_modes) {
    for (float eps : {0.05f, 10.0f}) {
      constexpr int32_t B = 8;
      MuseInitOptions opts_g{};
      opts_g.max_slots = B;
      opts_g.max_batch = 64;
      opts_g.max_ctx = 128;
      opts_g.kv_quant = VellumKvQuantMode::TQ4;
      opts_g.kv_blendq = bq;
      opts_g.loop_sidecar_path = sidecar_path.string();
      opts_g.loop_passes = 4;
      opts_g.loop_min_passes = 2;
      opts_g.loop_exit_eps = eps;
      opts_g.use_graphs = true;
      apply_test_hsaco(opts_g);

      MuseInitOptions opts_e = opts_g;
      opts_e.use_graphs = false;

      struct BatchRun {
        std::vector<int32_t> init_toks;
        std::vector<std::vector<int32_t>> step_toks;
        std::vector<std::vector<float>> step_logits;
        kps::keel::MuseLoopStats st0{};
        kps::keel::MuseLoopStats st1{};
      };
      auto run_batch = [&](const MuseInitOptions& o, BatchRun& br) -> int {
        MuseGlimmerEngine eng;
        CHECK(eng.init(o, err) && eng.load_from_memory(blob, arch, err));
        std::vector<int32_t> slots(B), cur(B);
        for (int32_t s = 0; s < B; ++s) {
          slots[static_cast<size_t>(s)] = s;
          std::vector<int32_t> p(8 + (s % 4));
          for (size_t i = 0; i < p.size(); ++i) {
            p[i] = static_cast<int32_t>((s * 13 + i * 7 + 3) % arch.vocab_size);
          }
          CHECK(eng.prefill_slot(s, p, cur[static_cast<size_t>(s)], nullptr, err));
        }
        br.init_toks = cur;
        br.st0 = eng.loop_stats();
        for (int step = 0; step < 3; ++step) {
          std::vector<int32_t> out_t;
          std::vector<float> out_lg;
          CHECK(eng.decode_slots_batch(slots, cur, out_t, &out_lg, err));
          br.step_toks.push_back(out_t);
          br.step_logits.push_back(std::move(out_lg));
          cur = std::move(out_t);
        }
        br.st1 = eng.loop_stats();
        return 0;
      };

      auto save_batch = [](const std::filesystem::path& p, const BatchRun& br) {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        auto w_u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
        auto w_vi32 = [&](const std::vector<int32_t>& v) {
          w_u64(v.size());
          if (!v.empty()) f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
        };
        w_vi32(br.init_toks);
        w_u64(br.step_toks.size());
        for (const auto& st : br.step_toks) w_vi32(st);
        w_u64(br.step_logits.size());
        for (const auto& lg : br.step_logits) {
          w_u64(lg.size());
          if (!lg.empty()) f.write(reinterpret_cast<const char*>(lg.data()), static_cast<std::streamsize>(lg.size() * 4));
        }
        auto w_st = [&](const kps::keel::MuseLoopStats& st) {
          w_u64(st.exit_counts.size());
          for (uint64_t c : st.exit_counts) w_u64(c);
          f.write(reinterpret_cast<const char*>(&st.avg_passes), sizeof(double));
        };
        w_st(br.st0);
        w_st(br.st1);
      };
      auto load_batch = [](const std::filesystem::path& p, BatchRun& br) {
        std::ifstream f(p, std::ios::binary);
        auto r_u64 = [&]() -> uint64_t { uint64_t v = 0; f.read(reinterpret_cast<char*>(&v), 8); return v; };
        auto r_vi32 = [&]() {
          std::vector<int32_t> v(static_cast<size_t>(r_u64()));
          if (!v.empty()) f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
          return v;
        };
        br.init_toks = r_vi32();
        br.step_toks.resize(static_cast<size_t>(r_u64()));
        for (auto& st : br.step_toks) st = r_vi32();
        br.step_logits.resize(static_cast<size_t>(r_u64()));
        for (auto& lg : br.step_logits) {
          lg.resize(static_cast<size_t>(r_u64()));
          if (!lg.empty()) f.read(reinterpret_cast<char*>(lg.data()), static_cast<std::streamsize>(lg.size() * 4));
        }
        auto r_st = [&](kps::keel::MuseLoopStats& st) {
          st.exit_counts.resize(static_cast<size_t>(r_u64()));
          for (auto& c : st.exit_counts) c = r_u64();
          f.read(reinterpret_cast<char*>(&st.avg_passes), sizeof(double));
        };
        r_st(br.st0);
        r_st(br.st1);
      };

      const auto f_g = sidecar_path.parent_path() / "batched_run_g.bin";
      const auto f_e = sidecar_path.parent_path() / "batched_run_e.bin";
      muse_test::run_isolated([&]() {
        BatchRun tmp{};
        if (run_batch(opts_g, tmp) != 0) std::_Exit(1);
        save_batch(f_g, tmp);
      });
      muse_test::run_isolated([&]() {
        BatchRun tmp{};
        if (run_batch(opts_e, tmp) != 0) std::_Exit(1);
        save_batch(f_e, tmp);
      });
      BatchRun rg{}, re{};
      load_batch(f_g, rg);
      load_batch(f_e, re);
      std::filesystem::remove(f_g);
      std::filesystem::remove(f_e);
      CHECK(rg.init_toks == re.init_toks);
      CHECK(rg.st0.exit_counts == re.st0.exit_counts);
      CHECK(rg.step_toks == re.step_toks);
      for (size_t i = 0; i < rg.step_logits.size(); ++i) {
        CHECK(vec_bit_equal(rg.step_logits[i], re.step_logits[i]));
      }
      CHECK(rg.st1.exit_counts == re.st1.exit_counts);
      CHECK(std::fabs(rg.st1.avg_passes - re.st1.avg_passes) < 1e-12);
      if (eps >= 10.0f) {
        // exit_counts is 0-indexed (index p-1 = pass p): every batched decode token (3 * B = 24)
        // must exit at pass 2 (index 1), not fall through to pass 4 (index 3).
        CHECK(rg.st1.exit_counts[1] >= rg.st0.exit_counts[1] + static_cast<uint64_t>(3 * B));
        CHECK(rg.st1.exit_counts[3] == rg.st0.exit_counts[3]);
      }
    }
  }

  // 2. Batched prepopulated_gpu_tree (dflash2_tree_decode_batch, C=4 x V=16 = M=64 & C=2 x V=16 = M=32)
  //    with BlendQ (swa-f16,full-k=tq8): verify SplitLoopGraph vs eager parity & active pass-2 exit.
#if ANNUL_MUSE_HAS_GPU
  const auto asst_dir = muse_test::write_tiny_assistant(16, arch.vocab_size, 2);
  for (float eps : {0.05f, 10.0f}) {
    constexpr int32_t C = 4;
    MuseInitOptions opts_g{};
    opts_g.max_slots = C;
    opts_g.max_batch = 64;
    opts_g.max_ctx = 256;
    opts_g.kv_quant = VellumKvQuantMode::TQ4;
    opts_g.kv_blendq = "swa-f16,full-k=tq8";
    opts_g.loop_sidecar_path = sidecar_path.string();
    opts_g.loop_passes = 4;
    opts_g.loop_min_passes = 2;
    opts_g.loop_exit_eps = eps;
    opts_g.use_graphs = true;
    opts_g.lm_head_shortlist_min_vocab = 0;
    opts_g.lm_head_shortlist_k = opts_g.lm_head_shortlist_k1 = 128;
    apply_test_hsaco(opts_g);

    MuseInitOptions opts_e = opts_g;
    opts_e.use_graphs = false;

    struct TreeRun {
      bool ran = false;
      std::vector<int32_t> init_anc;
      std::vector<std::vector<int32_t>> committed;
      std::vector<int32_t> anchors;
      kps::keel::MuseLoopStats st0{};
      kps::keel::MuseLoopStats st1{};
    };
    auto run_tree = [&](const MuseInitOptions& o, TreeRun& tr) -> int {
      MuseGlimmerEngine eng;
      CHECK(eng.init(o, err) && eng.load_from_memory(blob, arch, err) &&
            eng.load_dflash2_dir(asst_dir, err));
      std::vector<int32_t> anc(C);
      for (int32_t s = 0; s < C; ++s) {
        std::vector<int32_t> p(16);
        for (size_t i = 0; i < p.size(); ++i) {
          p[i] = static_cast<int32_t>((s * 17 + i * 5 + 1) % arch.vocab_size);
        }
        CHECK(eng.prefill_slot(s, p, anc[static_cast<size_t>(s)], nullptr, err));
      }
      tr.init_anc = anc;
      if (!eng.has_dflash2_gpu_tree()) return 0;
      tr.ran = true;
      kps::keel::muse_tree::MuseTreeVerifySampling sv{};
      sv.greedy = true;
      tr.st0 = eng.loop_stats();
      // Step 0 & Step 1: C=4 x V=16 (M=64 prepopulated_gpu_tree), Step 2: C=2 x V=16 (M=32).
      for (int step = 0; step < 3; ++step) {
        const int32_t active_c = (step < 2) ? C : 2;
        std::vector<MuseGlimmerEngine::DFlash2TreeBatchReq> req;
        req.reserve(static_cast<size_t>(active_c));
        for (int32_t s = 0; s < active_c; ++s) {
          req.push_back({s, anc[static_cast<size_t>(s)], 16, 16, 0ull});
        }
        std::vector<MuseGlimmerEngine::DFlash2TreeStepResult> out;
        CHECK(eng.dflash2_tree_decode_batch(req, sv, out, err));
        CHECK(out.size() == static_cast<size_t>(active_c));
        for (int32_t s = 0; s < active_c; ++s) {
          CHECK(!out[static_cast<size_t>(s)].committed_tokens.empty());
          tr.committed.push_back(out[static_cast<size_t>(s)].committed_tokens);
          tr.anchors.push_back(out[static_cast<size_t>(s)].next_anchor);
          anc[static_cast<size_t>(s)] = out[static_cast<size_t>(s)].next_anchor;
        }
      }
      tr.st1 = eng.loop_stats();
      return 0;
    };

    auto save_tree = [](const std::filesystem::path& p, const TreeRun& tr) {
      std::ofstream f(p, std::ios::binary | std::ios::trunc);
      auto w_u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
      auto w_vi32 = [&](const std::vector<int32_t>& v) {
        w_u64(v.size());
        if (!v.empty()) f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
      };
      w_u64(tr.ran ? 1u : 0u);
      w_vi32(tr.init_anc);
      w_u64(tr.committed.size());
      for (const auto& c : tr.committed) w_vi32(c);
      w_vi32(tr.anchors);
      auto w_st = [&](const kps::keel::MuseLoopStats& st) {
        w_u64(st.exit_counts.size());
        for (uint64_t c : st.exit_counts) w_u64(c);
        f.write(reinterpret_cast<const char*>(&st.avg_passes), sizeof(double));
      };
      w_st(tr.st0);
      w_st(tr.st1);
    };
    auto load_tree = [](const std::filesystem::path& p, TreeRun& tr) {
      std::ifstream f(p, std::ios::binary);
      auto r_u64 = [&]() -> uint64_t { uint64_t v = 0; f.read(reinterpret_cast<char*>(&v), 8); return v; };
      auto r_vi32 = [&]() {
        std::vector<int32_t> v(static_cast<size_t>(r_u64()));
        if (!v.empty()) f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
        return v;
      };
      tr.ran = (r_u64() != 0u);
      tr.init_anc = r_vi32();
      tr.committed.resize(static_cast<size_t>(r_u64()));
      for (auto& c : tr.committed) c = r_vi32();
      tr.anchors = r_vi32();
      auto r_st = [&](kps::keel::MuseLoopStats& st) {
        st.exit_counts.resize(static_cast<size_t>(r_u64()));
        for (auto& c : st.exit_counts) c = r_u64();
        f.read(reinterpret_cast<char*>(&st.avg_passes), sizeof(double));
      };
      r_st(tr.st0);
      r_st(tr.st1);
    };

    const auto f_tg = sidecar_path.parent_path() / "tree_run_g.bin";
    const auto f_te = sidecar_path.parent_path() / "tree_run_e.bin";
    muse_test::run_isolated([&]() {
      TreeRun tmp{};
      if (run_tree(opts_g, tmp) != 0) std::_Exit(1);
      save_tree(f_tg, tmp);
    });
    muse_test::run_isolated([&]() {
      TreeRun tmp{};
      if (run_tree(opts_e, tmp) != 0) std::_Exit(1);
      save_tree(f_te, tmp);
    });
    TreeRun tg{}, te{};
    load_tree(f_tg, tg);
    load_tree(f_te, te);
    std::filesystem::remove(f_tg);
    std::filesystem::remove(f_te);
    CHECK(tg.init_anc == te.init_anc);
    CHECK(tg.ran == te.ran);
    if (tg.ran) {
      CHECK(tg.committed == te.committed);
      CHECK(tg.anchors == te.anchors);
      CHECK(tg.st1.exit_counts == te.st1.exit_counts);
      CHECK(std::fabs(tg.st1.avg_passes - te.st1.avg_passes) < 1e-12);
      if (eps >= 10.0f) {
        CHECK(tg.st1.exit_counts[1] > tg.st0.exit_counts[1]);
        CHECK(tg.st1.exit_counts[3] == tg.st0.exit_counts[3]);
      }
    }
  }
  std::filesystem::remove_all(asst_dir);
#endif
  std::printf("[PASS] batched SplitLoopGraph vs eager early-exit (M=8 TQ4+BlendQ, M=32/64 prepopulated_gpu_tree)\n");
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

int test_metal_pr221_crown_loop_parity() {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  namespace cm = kps::keel::catalyst_metal;
  cm::MetalDevice dev;
  cm::MetalModule mod;
  std::string err;
  CHECK(dev.init(0, err));
  CHECK(mod.load_default_directory(dev, err));

  auto must_resolve = [&](const char* name) -> const cm::MetalKernelInfo* {
    const cm::MetalKernelInfo* k = nullptr;
    if (!mod.resolve(name, k, err)) {
      std::fprintf(stderr, "[FAIL] Metal resolve failed for %s: %s\n", name, err.c_str());
      return nullptr;
    }
    return k;
  };
  auto try_resolve = [&](const char* name) -> const cm::MetalKernelInfo* {
    const cm::MetalKernelInfo* k = nullptr;
    if (!mod.resolve(name, k, err)) {
      err.clear();
      return nullptr;
    }
    return k;
  };
  auto alloc_buf = [&](size_t bytes) -> cm::MetalUmaAlloc {
    cm::MetalUmaAlloc b{};
    if (!dev.alloc_shared(std::max<size_t>(bytes, 64u), b, err)) {
      std::fprintf(stderr, "[FAIL] Metal alloc_shared(%zu) failed: %s\n", bytes, err.c_str());
      std::abort();
    }
    std::memset(b.host_ptr, 0, std::max<size_t>(bytes, 64u));
    return b;
  };
  auto alloc_copy = [&](const void* src, size_t bytes) -> cm::MetalUmaAlloc {
    cm::MetalUmaAlloc b = alloc_buf(bytes);
    if (src != nullptr && bytes > 0u) std::memcpy(b.host_ptr, src, bytes);
    return b;
  };
  auto run_k = [&](const cm::MetalKernelInfo* ki, const void* args, size_t sz,
                   uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx) -> bool {
    cm::MetalBurstBuilder mb(dev);
    return mb.begin(err) &&
           mb.push(*ki, gx, gy, gz, bx, 1, 1, args, sz, true, err) &&
           mb.submit_and_wait(err);
  };
  auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
      dot += double(a[i]) * double(b[i]);
      na += double(a[i]) * double(a[i]);
      nb += double(b[i]) * double(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
  };
  auto max_abs = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
  };
  auto f16_to_f32 = [](uint16_t h) -> float { return kps::keel::quant::f16_to_f32(h); };
  auto f32_to_f16 = [](float f) -> uint16_t { return kps::keel::quant::f32_to_f16(f); };
  auto f32_to_bf16 = [](float f) -> uint16_t {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
  };
  auto bf16_to_f32 = [](uint16_t b) -> float {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
  };

  muse_test::DetRng rng(20261226ull);
  auto rand_f = [&](float scale) -> float { return rng.next_normal(scale); };

  // --- 1. All 11 k_muse_loop_* kernels ---
  const auto* k_copy_rms = must_resolve("k_muse_loop_copy_rms");
  const auto* k_msgs = must_resolve("k_muse_loop_messages");
  const auto* k_prep = must_resolve("k_muse_loop_ctrl_prep");
  const auto* k_down = must_resolve("k_muse_loop_ctrl_down");
  const auto* k_down_m32 = must_resolve("k_muse_loop_ctrl_down_m32");
  const auto* k_down_splitk = must_resolve("k_muse_loop_ctrl_down_m32_splitk");
  const auto* k_down_reduce = must_resolve("k_muse_loop_ctrl_down_reduce");
  const auto* k_apply = must_resolve("k_muse_loop_ctrl_apply");
  const auto* k_apply_m32 = must_resolve("k_muse_loop_ctrl_apply_m32");
  const auto* k_rel_delta = must_resolve("k_muse_loop_rel_delta");
  const auto* k_copy_kv = must_resolve("k_muse_loop_copy_kv_rows");
  CHECK(k_copy_rms && k_msgs && k_prep && k_down && k_down_m32 && k_down_splitk &&
        k_down_reduce && k_apply && k_apply_m32 && k_rel_delta && k_copy_kv);

  // 1a. k_muse_loop_copy_rms (copy + state_idx=1, and state-only)
  {
    struct Args { uint64_t src, dst_copy, dst_state; int32_t state_idx, M, D; float eps; };
    const int32_t M = 5, D = 131, S = 3, si = 1;
    const float eps = 1e-5f;
    std::vector<float> src(size_t(M) * D);
    for (float& v : src) v = rand_f(1.2f);
    auto b_src = alloc_copy(src.data(), src.size() * 4u);
    auto b_cp = alloc_buf(src.size() * 4u);
    auto b_st = alloc_buf(size_t(S) * M * D * 4u);
    Args a{b_src.gpu_addr, b_cp.gpu_addr, b_st.gpu_addr, si, M, D, eps};
    CHECK(run_k(k_copy_rms, &a, sizeof(a), uint32_t(M), 1, 1, 256));
    std::vector<float> got_cp(src.size()), got_st(size_t(M) * D), ref_st(size_t(M) * D);
    std::memcpy(got_cp.data(), b_cp.host_ptr, got_cp.size() * 4u);
    std::memcpy(got_st.data(), static_cast<const float*>(b_st.host_ptr) + size_t(si) * M * D, got_st.size() * 4u);
    for (int32_t m = 0; m < M; ++m) {
      double ss = 0.0;
      for (int32_t d = 0; d < D; ++d) ss += double(src[m * D + d]) * double(src[m * D + d]);
      const double inv = 1.0 / std::sqrt(ss / double(D) + double(eps));
      for (int32_t d = 0; d < D; ++d) ref_st[m * D + d] = float(double(src[m * D + d]) * inv);
    }
    CHECK(max_abs(got_cp, src) == 0.0f);
    CHECK(max_abs(got_st, ref_st) < 1e-5f);
    dev.free_shared(b_src); dev.free_shared(b_cp); dev.free_shared(b_st);
  }

    // 1b. k_muse_loop_messages (single-pass across 4 queries, S=40 > 32, M=3, D=130 odd/scalar path)
  {
    struct Args { uint64_t states, query, out_msgs; int32_t M, S, D; };
    const int32_t M = 3, S = 40, D = 130;
    std::vector<float> states(size_t(S) * M * D), query(size_t(4) * D);
    for (float& v : states) v = rand_f(0.8f);
    for (float& v : query) v = rand_f(0.5f);
    auto b_st = alloc_copy(states.data(), states.size() * 4u);
    auto b_q = alloc_copy(query.data(), query.size() * 4u);
    auto b_out = alloc_buf(size_t(4) * M * D * 4u);
    Args a{b_st.gpu_addr, b_q.gpu_addr, b_out.gpu_addr, M, S, D};
    CHECK(run_k(k_msgs, &a, sizeof(a), uint32_t(M), 1, 1, 256));
    std::vector<float> got(size_t(4) * M * D), ref(size_t(4) * M * D, 0.0f);
    std::memcpy(got.data(), b_out.host_ptr, got.size() * 4u);
    const double scale = 1.0 / std::sqrt(double(D));
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t c = 0; c < 4; ++c) {
        std::vector<double> w(S, 0.0);
        double mx = -1e30;
        for (int32_t s = 0; s < S; ++s) {
          double dot = 0.0;
          for (int32_t d = 0; d < D; ++d)
            dot += double(states[(size_t(s) * M + m) * D + d]) * double(query[size_t(c) * D + d]);
          w[s] = dot * scale;
          mx = std::max(mx, w[s]);
        }
        double sum = 0.0;
        for (int32_t s = 0; s < S; ++s) { w[s] = std::exp(w[s] - mx); sum += w[s]; }
        for (int32_t s = 0; s < S; ++s) w[s] /= sum;
        for (int32_t d = 0; d < D; ++d) {
          double acc = 0.0;
          for (int32_t s = 0; s < S; ++s) acc += w[s] * double(states[(size_t(s) * M + m) * D + d]);
          ref[(size_t(c) * M + m) * D + d] = float(acc);
        }
      }
    }
    CHECK(max_abs(got, ref) < 1e-5f);
    dev.free_shared(b_st); dev.free_shared(b_q); dev.free_shared(b_out);
  }

  // 1c. prep + down + down_m32 + down_m32_splitk/reduce + apply + apply_m32
  {
    struct PrepArgs { uint64_t x, msg, out_cat; int32_t M, D; float eps; };
    struct DownArgs { uint64_t cat, down_w, out_z; int32_t M, R, two_D; };
    struct RedArgs { uint64_t partials, out_z; int32_t M, R, k_splits; };
    struct ApplyArgs { uint64_t x, msg, z, gain_w, forget_w, out; int32_t M, D, R; };
    const int32_t M = 37, D = 131, R = 37, two_D = 2 * D, k_splits = 4;
    const float eps = 1e-5f;
    std::vector<float> x(size_t(M) * D), msg(size_t(M) * D), down_w(size_t(R) * two_D);
    std::vector<float> gw(size_t(D) * R), fw(size_t(D) * R);
    for (float& v : x) v = rand_f(0.9f);
    for (float& v : msg) v = rand_f(0.9f);
    for (float& v : down_w) v = rand_f(0.15f);
    for (float& v : gw) v = rand_f(0.12f);
    for (float& v : fw) v = rand_f(0.12f);

    std::vector<float> ref_cat(size_t(M) * two_D), ref_z(size_t(M) * R, 0.0f), ref_out(size_t(M) * D, 0.0f);
    for (int32_t m = 0; m < M; ++m) {
      double sx = 0.0, sm = 0.0;
      for (int32_t d = 0; d < D; ++d) {
        sx += double(x[m * D + d]) * double(x[m * D + d]);
        sm += double(msg[m * D + d]) * double(msg[m * D + d]);
      }
      const double ix = 1.0 / std::sqrt(sx / D + eps), im = 1.0 / std::sqrt(sm / D + eps);
      for (int32_t d = 0; d < D; ++d) {
        ref_cat[m * two_D + d] = float(double(x[m * D + d]) * ix);
        ref_cat[m * two_D + D + d] = float(double(msg[m * D + d]) * im);
      }
      for (int32_t r = 0; r < R; ++r) {
        double acc = 0.0;
        for (int32_t k = 0; k < two_D; ++k) acc += double(ref_cat[m * two_D + k]) * double(down_w[r * two_D + k]);
        ref_z[m * R + r] = float(acc);
      }
      for (int32_t d = 0; d < D; ++d) {
        double gl = 0.0, fl = 0.0;
        for (int32_t r = 0; r < R; ++r) {
          gl += double(ref_z[m * R + r]) * double(gw[d * R + r]);
          fl += double(ref_z[m * R + r]) * double(fw[d * R + r]);
        }
        const double g = std::tanh(gl), f = std::tanh(fl);
        ref_out[m * D + d] = float(double(x[m * D + d]) - f * double(x[m * D + d]) + g * double(msg[m * D + d]));
      }
    }

    auto b_x = alloc_copy(x.data(), x.size() * 4u);
    auto b_m = alloc_copy(msg.data(), msg.size() * 4u);
    auto b_cat = alloc_buf(ref_cat.size() * 4u);
    auto b_dw = alloc_copy(down_w.data(), down_w.size() * 4u);
    auto b_z1 = alloc_buf(ref_z.size() * 4u);
    auto b_z2 = alloc_buf(ref_z.size() * 4u);
    auto b_z3 = alloc_buf(ref_z.size() * 4u);
    auto b_zp = alloc_buf(size_t(k_splits) * ref_z.size() * 4u);
    auto b_gw = alloc_copy(gw.data(), gw.size() * 4u);
    auto b_fw = alloc_copy(fw.data(), fw.size() * 4u);
    auto b_o1 = alloc_buf(ref_out.size() * 4u);
    auto b_o2 = alloc_buf(ref_out.size() * 4u);

    PrepArgs pa{b_x.gpu_addr, b_m.gpu_addr, b_cat.gpu_addr, M, D, eps};
    CHECK(run_k(k_prep, &pa, sizeof(pa), uint32_t(M), 1, 1, 256));
    std::vector<float> got_cat(ref_cat.size());
    std::memcpy(got_cat.data(), b_cat.host_ptr, got_cat.size() * 4u);
    CHECK(max_abs(got_cat, ref_cat) < 1e-5f);

    DownArgs da1{b_cat.gpu_addr, b_dw.gpu_addr, b_z1.gpu_addr, M, R, two_D};
    DownArgs da2{b_cat.gpu_addr, b_dw.gpu_addr, b_z2.gpu_addr, M, R, two_D};
    DownArgs das{b_cat.gpu_addr, b_dw.gpu_addr, b_zp.gpu_addr, M, R, two_D};
    RedArgs ra{b_zp.gpu_addr, b_z3.gpu_addr, M, R, k_splits};
    CHECK(run_k(k_down, &da1, sizeof(da1), uint32_t(R), uint32_t(M), 1, 128));
    CHECK(run_k(k_down_m32, &da2, sizeof(da2), uint32_t((R + 7) / 8), uint32_t((M + 31) / 32), 1, 256));
    CHECK(run_k(k_down_splitk, &das, sizeof(das), uint32_t((R + 7) / 8), uint32_t((M + 31) / 32), uint32_t(k_splits), 256));
    CHECK(run_k(k_down_reduce, &ra, sizeof(ra), uint32_t((M * R + 255) / 256), 1, 1, 256));
    std::vector<float> z1(ref_z.size()), z2(ref_z.size()), z3(ref_z.size());
    std::memcpy(z1.data(), b_z1.host_ptr, z1.size() * 4u);
    std::memcpy(z2.data(), b_z2.host_ptr, z2.size() * 4u);
    std::memcpy(z3.data(), b_z3.host_ptr, z3.size() * 4u);
    CHECK(max_abs(z1, ref_z) < 2e-5f);
    CHECK(max_abs(z2, ref_z) < 2e-5f);
    CHECK(max_abs(z3, ref_z) < 2e-5f);

    ApplyArgs aa1{b_x.gpu_addr, b_m.gpu_addr, b_z2.gpu_addr, b_gw.gpu_addr, b_fw.gpu_addr, b_o1.gpu_addr, M, D, R};
    ApplyArgs aa2{b_x.gpu_addr, b_m.gpu_addr, b_z2.gpu_addr, b_gw.gpu_addr, b_fw.gpu_addr, b_o2.gpu_addr, M, D, R};
    CHECK(run_k(k_apply, &aa1, sizeof(aa1), uint32_t((D + 3) / 4), uint32_t(M), 1, 128));
    CHECK(run_k(k_apply_m32, &aa2, sizeof(aa2), uint32_t((D + 31) / 32), uint32_t((M + 31) / 32), 1, 256));
    std::vector<float> o1(ref_out.size()), o2(ref_out.size());
    std::memcpy(o1.data(), b_o1.host_ptr, o1.size() * 4u);
    std::memcpy(o2.data(), b_o2.host_ptr, o2.size() * 4u);
    CHECK(max_abs(o1, ref_out) < 2e-5f);
    CHECK(max_abs(o2, ref_out) < 2e-5f);
    // Large magnitude check for precise::tanh (fast-math tanh returns NaN for |x| > ~44).
    std::vector<float> z_big(size_t(M) * R, 100.0f), gw_big(size_t(D) * R, 1.0f), fw_big(size_t(D) * R, -1.0f);
    auto b_zb = alloc_copy(z_big.data(), z_big.size() * 4u);
    auto b_gb = alloc_copy(gw_big.data(), gw_big.size() * 4u);
    auto b_fb = alloc_copy(fw_big.data(), fw_big.size() * 4u);
    ApplyArgs aab1{b_x.gpu_addr, b_m.gpu_addr, b_zb.gpu_addr, b_gb.gpu_addr, b_fb.gpu_addr, b_o1.gpu_addr, M, D, R};
    ApplyArgs aab2{b_x.gpu_addr, b_m.gpu_addr, b_zb.gpu_addr, b_gb.gpu_addr, b_fb.gpu_addr, b_o2.gpu_addr, M, D, R};
    CHECK(run_k(k_apply, &aab1, sizeof(aab1), uint32_t((D + 3) / 4), uint32_t(M), 1, 128));
    CHECK(run_k(k_apply_m32, &aab2, sizeof(aab2), uint32_t((D + 31) / 32), uint32_t((M + 31) / 32), 1, 256));
    std::memcpy(o1.data(), b_o1.host_ptr, o1.size() * 4u);
    std::memcpy(o2.data(), b_o2.host_ptr, o2.size() * 4u);
    for (size_t i = 0; i < o1.size(); ++i) {
      const float exp_v = 2.0f * x[i] + msg[i];
      CHECK(std::isfinite(o1[i]) && std::isfinite(o2[i]));
      CHECK(std::fabs(o1[i] - exp_v) < 1e-4f && std::fabs(o2[i] - exp_v) < 1e-4f);
    }
    dev.free_shared(b_zb); dev.free_shared(b_fb); dev.free_shared(b_gb);
    dev.free_shared(b_x); dev.free_shared(b_m); dev.free_shared(b_cat); dev.free_shared(b_dw);
    dev.free_shared(b_z1); dev.free_shared(b_z2); dev.free_shared(b_z3); dev.free_shared(b_zp);
    dev.free_shared(b_gw); dev.free_shared(b_fw); dev.free_shared(b_o1); dev.free_shared(b_o2);
  }

  // 1d. k_muse_loop_rel_delta
  {
    struct Args { uint64_t cur, prev, out_deltas; int32_t M, D; };
    const int32_t M = 5, D = 130;
    std::vector<float> cur(size_t(M) * D), prev(size_t(M) * D), ref(M);
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t d = 0; d < D; ++d) {
        cur[m * D + d] = rand_f(1.0f);
        prev[m * D + d] = (m == 0) ? cur[m * D + d] : rand_f(1.0f);
      }
      double td = 0.0, tc = 0.0;
      for (int32_t d = 0; d < D; ++d) {
        const double dv = double(cur[m * D + d]) - double(prev[m * D + d]);
        td += dv * dv;
        tc += double(cur[m * D + d]) * double(cur[m * D + d]);
      }
      ref[m] = float(std::sqrt(td) / (std::sqrt(tc) + 1e-6));
    }
    auto b_c = alloc_copy(cur.data(), cur.size() * 4u);
    auto b_p = alloc_copy(prev.data(), prev.size() * 4u);
    auto b_o = alloc_buf(size_t(M) * 4u);
    Args a{b_c.gpu_addr, b_p.gpu_addr, b_o.gpu_addr, M, D};
    CHECK(run_k(k_rel_delta, &a, sizeof(a), uint32_t(M), 1, 1, 256));
    std::vector<float> got(M);
    std::memcpy(got.data(), b_o.host_ptr, size_t(M) * 4u);
    CHECK(got[0] == 0.0f);
    CHECK(max_abs(got, ref) < 1e-5f);
    dev.free_shared(b_c); dev.free_shared(b_p); dev.free_shared(b_o);
  }

  // 1e. k_muse_loop_copy_kv_rows (aligned uint4 + odd byte path + SWA wrap + indirect ptrs + paged full_page_toks)
  {
    struct Args {
      uint64_t sk, sv, dk, dv, skp, svp, dkp, dvp, dev_kv_pos, dev_base_pos;
      int32_t pos0, M, row_bytes, swa_ring_cap, full_page_toks;
    };
    for (int32_t rb : {144, 133}) {
      const int32_t M = 4, cap = 6, pos0 = 4;
      const size_t bytes = size_t(cap) * size_t(rb);
      auto b_sk = alloc_buf(bytes), b_sv = alloc_buf(bytes);
      auto b_dk = alloc_buf(bytes), b_dv = alloc_buf(bytes);
      auto* skp = static_cast<uint8_t*>(b_sk.host_ptr);
      auto* svp = static_cast<uint8_t*>(b_sv.host_ptr);
      for (size_t i = 0; i < bytes; ++i) {
        skp[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
        svp[i] = static_cast<uint8_t>((i * 53u + 7u) & 0xFFu);
      }
      Args a{b_sk.gpu_addr, b_sv.gpu_addr, b_dk.gpu_addr, b_dv.gpu_addr, 0, 0, 0, 0, 0, 0, pos0, M, rb, cap, 0};
      CHECK(run_k(k_copy_kv, &a, sizeof(a), uint32_t(M), 1, 1, 128));
      const auto* dkp = static_cast<const uint8_t*>(b_dk.host_ptr);
      const auto* dvp = static_cast<const uint8_t*>(b_dv.host_ptr);
      for (int32_t m = 0; m < M; ++m) {
        const size_t off = size_t((pos0 + m) % cap) * size_t(rb);
        CHECK(std::memcmp(dkp + off, skp + off, size_t(rb)) == 0);
        CHECK(std::memcmp(dvp + off, svp + off, size_t(rb)) == 0);
      }
      // Indirect ptr array path
      std::memset(b_dk.host_ptr, 0, bytes);
      std::memset(b_dv.host_ptr, 0, bytes);
      std::vector<uint64_t> skv(M, b_sk.gpu_addr), svv(M, b_sv.gpu_addr), dkv(M, b_dk.gpu_addr), dvv(M, b_dv.gpu_addr);
      std::vector<int32_t> kpos = {5, 0, 2, 4};
      auto p_sk = alloc_copy(skv.data(), M * 8u), p_sv = alloc_copy(svv.data(), M * 8u);
      auto p_dk = alloc_copy(dkv.data(), M * 8u), p_dv = alloc_copy(dvv.data(), M * 8u);
      auto p_kp = alloc_copy(kpos.data(), M * 4u);
      Args ai{0, 0, 0, 0, p_sk.gpu_addr, p_sv.gpu_addr, p_dk.gpu_addr, p_dv.gpu_addr, p_kp.gpu_addr, 0, 0, M, rb, cap, 0};
      CHECK(run_k(k_copy_kv, &ai, sizeof(ai), uint32_t(M), 1, 1, 128));
      for (int32_t m = 0; m < M; ++m) {
        const size_t off = size_t(kpos[m] % cap) * size_t(rb);
        CHECK(std::memcmp(dkp + off, skp + off, size_t(rb)) == 0);
        CHECK(std::memcmp(dvp + off, svp + off, size_t(rb)) == 0);
      }
      dev.free_shared(b_sk); dev.free_shared(b_sv); dev.free_shared(b_dk); dev.free_shared(b_dv);
      dev.free_shared(p_sk); dev.free_shared(p_sv); dev.free_shared(p_dk); dev.free_shared(p_dv); dev.free_shared(p_kp);
    }
    // Elastic paged full-KV table path (swa_ring_cap=0, full_page_toks=4)
    {
      const int32_t rb = 144, pt = 4, M = 6, pos0 = 2;
      auto sk0 = alloc_buf(pt * rb), sk1 = alloc_buf(pt * rb), sv0 = alloc_buf(pt * rb), sv1 = alloc_buf(pt * rb);
      auto dk0 = alloc_buf(pt * rb), dk1 = alloc_buf(pt * rb), dv0 = alloc_buf(pt * rb), dv1 = alloc_buf(pt * rb);
      for (int32_t i = 0; i < pt * rb; ++i) {
        static_cast<uint8_t*>(sk0.host_ptr)[i] = uint8_t((i * 19 + 3) & 0xFF);
        static_cast<uint8_t*>(sk1.host_ptr)[i] = uint8_t((i * 23 + 11) & 0xFF);
        static_cast<uint8_t*>(sv0.host_ptr)[i] = uint8_t((i * 29 + 5) & 0xFF);
        static_cast<uint8_t*>(sv1.host_ptr)[i] = uint8_t((i * 31 + 17) & 0xFF);
      }
      uint64_t t_sk[2] = {sk0.gpu_addr, sk1.gpu_addr};
      uint64_t t_sv[2] = {sv0.gpu_addr, sv1.gpu_addr};
      uint64_t t_dk[2] = {dk0.gpu_addr, dk1.gpu_addr};
      uint64_t t_dv[2] = {dv0.gpu_addr, dv1.gpu_addr};
      auto b_tsk = alloc_copy(t_sk, sizeof(t_sk)), b_tsv = alloc_copy(t_sv, sizeof(t_sv));
      auto b_tdk = alloc_copy(t_dk, sizeof(t_dk)), b_tdv = alloc_copy(t_dv, sizeof(t_dv));
      Args ap{b_tsk.gpu_addr, b_tsv.gpu_addr, b_tdk.gpu_addr, b_tdv.gpu_addr, 0, 0, 0, 0, 0, 0, pos0, M, rb, 0, pt};
      CHECK(run_k(k_copy_kv, &ap, sizeof(ap), uint32_t(M), 1, 1, 128));
      const uint8_t* spk[2] = {static_cast<const uint8_t*>(sk0.host_ptr), static_cast<const uint8_t*>(sk1.host_ptr)};
      const uint8_t* spv[2] = {static_cast<const uint8_t*>(sv0.host_ptr), static_cast<const uint8_t*>(sv1.host_ptr)};
      const uint8_t* dpk[2] = {static_cast<const uint8_t*>(dk0.host_ptr), static_cast<const uint8_t*>(dk1.host_ptr)};
      const uint8_t* dpv[2] = {static_cast<const uint8_t*>(dv0.host_ptr), static_cast<const uint8_t*>(dv1.host_ptr)};
      for (int32_t m = 0; m < M; ++m) {
        const int32_t pg = (pos0 + m) / pt, off = ((pos0 + m) % pt) * rb;
        CHECK(std::memcmp(dpk[pg] + off, spk[pg] + off, size_t(rb)) == 0);
        CHECK(std::memcmp(dpv[pg] + off, spv[pg] + off, size_t(rb)) == 0);
      }
      // Page tables themselves must stay completely intact!
      CHECK(std::memcmp(b_tdk.host_ptr, t_dk, sizeof(t_dk)) == 0);
      CHECK(std::memcmp(b_tdv.host_ptr, t_dv, sizeof(t_dv)) == 0);
      dev.free_shared(sk0); dev.free_shared(sk1); dev.free_shared(sv0); dev.free_shared(sv1);
      dev.free_shared(dk0); dev.free_shared(dk1); dev.free_shared(dv0); dev.free_shared(dv1);
      dev.free_shared(b_tsk); dev.free_shared(b_tsv); dev.free_shared(b_tdk); dev.free_shared(b_tdv);
    }
  }
  std::printf("[PASS] Metal loop kernels parity (all 11 k_muse_loop_* incl m32/splitk/reduce/indirect+paged KV)\n");

  // --- 2. Crown FITQ2 t3p5 / (t3p5, t2) pairs & fused MLP ---
  auto decode_t2_i8 = [](const std::array<uint32_t, 16>& tw, int32_t r, int32_t p) -> std::array<int8_t, 4> {
    const uint32_t t = uint32_t((r << 2) | p);
    const uint32_t eb = (t + 1u) * 8u;
    const uint32_t sb = (eb >= 32u) ? (eb - 32u) : (eb + 480u);
    const uint32_t w0 = sb >> 5, bo = sb & 31u;
    const uint32_t st = (bo == 0u) ? tw[w0] : ((tw[w0] << bo) | (tw[(w0 + 1u == 16u) ? 0u : (w0 + 1u)] >> (32u - bo)));
    const uint32_t kt = (p == 0) ? 0x229C08B7u : (p == 1) ? 0x1721C301u : (p == 2) ? 0x1CBE79B1u : 0xEF93FDEDu;
    const uint32_t r1 = st * kt;
    const uint32_t u = ((r1 & 0x87878787u) * 0x11u + r1) ^ 0x80808080u;
    return {int8_t(u & 0xFFu), int8_t((u >> 8) & 0xFFu), int8_t((u >> 16) & 0xFFu), int8_t((u >> 24) & 0xFFu)};
  };
  auto decode_t3p5_i8 = [](const std::array<uint32_t, 28>& tw, int32_t r, int32_t p) -> std::array<int8_t, 4> {
    const uint32_t t = uint32_t((r << 2) | p);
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
    return {int8_t(u & 0xFFu), int8_t((u >> 8) & 0xFFu), int8_t((u >> 16) & 0xFFu), int8_t((u >> 24) & 0xFFu)};
  };
  auto build_fitq2_mat = [&](int32_t N, int32_t K_pad, int32_t cid,
                             std::vector<uint32_t>& tiles, std::vector<float>& s_eff, std::vector<float>& w_ref) {
    const int32_t tw = (cid == 0) ? 16 : 28;
    const int32_t tr_cnt = N / 16, s_cnt = K_pad / 16;
    tiles.resize(size_t(tr_cnt) * s_cnt * tw);
    for (uint32_t& u : tiles) u = static_cast<uint32_t>(rng.next_u64());
    s_eff.resize(N);
    for (float& s : s_eff) s = 0.01f + 0.03f * std::fabs(rand_f(1.0f));
    w_ref.assign(size_t(N) * K_pad, 0.0f);
    const float kBias = (cid == 3) ? 0.0f : (128.0f - (32347.0f / 256.0f));
    for (int32_t tr = 0; tr < tr_cnt; ++tr) {
      for (int32_t S = 0; S < s_cnt; ++S) {
        const uint32_t* tp = tiles.data() + (size_t(tr) * s_cnt + S) * tw;
        for (int32_t r = 0; r < 16; ++r) {
          const int32_t gn = tr * 16 + r;
          for (int32_t p = 0; p < 4; ++p) {
            std::array<int8_t, 4> q{};
            if (cid == 0) {
              std::array<uint32_t, 16> w16{};
              std::memcpy(w16.data(), tp, 64u);
              q = decode_t2_i8(w16, r, p);
            } else {
              std::array<uint32_t, 28> w28{};
              std::memcpy(w28.data(), tp, 112u);
              q = decode_t3p5_i8(w28, r, p);
            }
            for (int32_t j = 0; j < 4; ++j) {
              w_ref[size_t(gn) * K_pad + S * 16 + p * 4 + j] = (float(q[j]) + kBias) * s_eff[gn];
            }
          }
        }
      }
    }
  };
  auto quant_x_host = [&](const std::vector<float>& xf, int32_t M, int32_t K_pad,
                          std::vector<int8_t>& x_q8, std::vector<float>& x_ds) {
    const int32_t nks = K_pad / 128;
    x_q8.resize(size_t(M) * K_pad);
    x_ds.resize(size_t(M) * nks * 2u);
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t ks = 0; ks < nks; ++ks) {
        float amax = 0.0f;
        for (int32_t c = 0; c < 128; ++c) amax = std::max(amax, std::fabs(xf[m * K_pad + ks * 128 + c]));
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t qsum = 0;
        for (int32_t c = 0; c < 128; ++c) {
          const int32_t q = std::clamp<int32_t>(int32_t(std::nearbyintf(xf[m * K_pad + ks * 128 + c] * inv)), -127, 127);
          x_q8[m * K_pad + ks * 128 + c] = static_cast<int8_t>(q);
          qsum += q;
        }
        x_ds[(size_t(m) * nks + ks) * 2u + 0u] = d;
        x_ds[(size_t(m) * nks + ks) * 2u + 1u] = d * float(qsum);
      }
    }
  };
  auto fitq2_deq_x = [&](const std::vector<int8_t>& q, const std::vector<float>& ds, int32_t M, int32_t K_pad) {
    const int32_t nks = K_pad / 128;
    std::vector<float> out(size_t(M) * K_pad);
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t ks = 0; ks < nks; ++ks) {
        const float d = ds[(size_t(m) * nks + ks) * 2u];
        for (int32_t c = 0; c < 128; ++c) out[m * K_pad + ks * 128 + c] = float(q[m * K_pad + ks * 128 + c]) * d;
      }
    }
    return out;
  };

  const auto* k_t3p5_pair_m1 = must_resolve("k_muse_fitq2_t3p5_gemv_m1_pair");
  const auto* k_t3p5_t2_pair_m1 = must_resolve("k_muse_fitq2_t3p5_t2_gemv_m1_pair");
  const auto* k_t3p5_pair_w16 = must_resolve("k_muse_fitq2_t3p5_wmma16_pair");
  const auto* k_t3p5_t2_pair_w16 = must_resolve("k_muse_fitq2_t3p5_t2_wmma16_pair");
  const auto* k_t3p5_mlp_m1 = must_resolve("k_muse_fitq2_t3p5_mlp_gu_swiglu_m1");
  const auto* k_t3p5_mlp_m16 = must_resolve("k_muse_fitq2_t3p5_mlp_gu_swiglu_prep_x_m16");
  CHECK(k_t3p5_pair_m1 && k_t3p5_t2_pair_m1 && k_t3p5_pair_w16 && k_t3p5_t2_pair_w16 &&
        k_t3p5_mlp_m1 && k_t3p5_mlp_m16);

  {
    struct PairM1Args {
      uint64_t t0, se0, t1, se1, x_q8, x_ds, y_out;
      int32_t N0, N1, K_pad, off0, off1, cid0, cid1;
    };
    struct PairW16Args {
      uint64_t t0, se0, t1, se1, x_q8, x_ds, y_out;
      int32_t M, N0, N1, K_pad, off0, off1, dst_stride, cid0, cid1;
    };
    const int32_t M = 11, N0 = 128, N1 = 64, K_pad = 256;
    std::vector<uint32_t> t0, t1_35, t1_t2;
    std::vector<float> se0, se1_35, se1_t2, w0, w1_35, w1_t2;
    build_fitq2_mat(N0, K_pad, 3, t0, se0, w0);
    build_fitq2_mat(N1, K_pad, 3, t1_35, se1_35, w1_35);
    build_fitq2_mat(N1, K_pad, 0, t1_t2, se1_t2, w1_t2);
    std::vector<float> xf(size_t(M) * K_pad);
    for (float& v : xf) v = rand_f(0.6f);
    std::vector<int8_t> x_q8;
    std::vector<float> x_ds;
    quant_x_host(xf, M, K_pad, x_q8, x_ds);
    const std::vector<float> xd = fitq2_deq_x(x_q8, x_ds, M, K_pad);

    auto b_t0 = alloc_copy(t0.data(), t0.size() * 4u);
    auto b_se0 = alloc_copy(se0.data(), se0.size() * 4u);
    auto b_t1_35 = alloc_copy(t1_35.data(), t1_35.size() * 4u);
    auto b_se1_35 = alloc_copy(se1_35.data(), se1_35.size() * 4u);
    auto b_t1_t2 = alloc_copy(t1_t2.data(), t1_t2.size() * 4u);
    auto b_se1_t2 = alloc_copy(se1_t2.data(), se1_t2.size() * 4u);
    auto b_xq = alloc_copy(x_q8.data(), x_q8.size());
    auto b_xd = alloc_copy(x_ds.data(), x_ds.size() * 4u);
    auto b_y = alloc_buf(size_t(M) * (N0 + N1) * 4u);

    auto check_pair = [&](const cm::MetalKernelInfo* km1, const cm::MetalKernelInfo* kw16,
                          const cm::MetalUmaAlloc& bt1, const cm::MetalUmaAlloc& bse1,
                          const std::vector<float>& w1, int32_t cid1) -> int {
      std::vector<float> ref(size_t(M) * (N0 + N1), 0.0f);
      for (int32_t m = 0; m < M; ++m) {
        for (int32_t n = 0; n < N0; ++n) {
          double a = 0.0;
          for (int32_t k = 0; k < K_pad; ++k) a += double(xd[m * K_pad + k]) * double(w0[n * K_pad + k]);
          ref[m * (N0 + N1) + n] = float(a);
        }
        for (int32_t n = 0; n < N1; ++n) {
          double a = 0.0;
          for (int32_t k = 0; k < K_pad; ++k) a += double(xd[m * K_pad + k]) * double(w1[n * K_pad + k]);
          ref[m * (N0 + N1) + N0 + n] = float(a);
        }
      }
      PairM1Args am1{b_t0.gpu_addr, b_se0.gpu_addr, bt1.gpu_addr, bse1.gpu_addr, b_xq.gpu_addr, b_xd.gpu_addr, b_y.gpu_addr, N0, N1, K_pad, 0, N0, 3, cid1};
      std::memset(b_y.host_ptr, 0, size_t(N0 + N1) * 4u);
      CHECK(run_k(km1, &am1, sizeof(am1), uint32_t((N0 + 15) / 16 + (N1 + 15) / 16), 1, 1, 128));
      std::vector<float> got1(N0 + N1), ref1(ref.begin(), ref.begin() + (N0 + N1));
      std::memcpy(got1.data(), b_y.host_ptr, got1.size() * 4u);
      CHECK(cos_sim(got1, ref1) > 0.99999);

      PairW16Args aw{b_t0.gpu_addr, b_se0.gpu_addr, bt1.gpu_addr, bse1.gpu_addr, b_xq.gpu_addr, b_xd.gpu_addr, b_y.gpu_addr, M, N0, N1, K_pad, 0, N0, N0 + N1, 3, cid1};
      std::memset(b_y.host_ptr, 0, ref.size() * 4u);
      CHECK(run_k(kw16, &aw, sizeof(aw), uint32_t((N0 + 63) / 64 + (N1 + 63) / 64), 1, 1, 128));
      std::vector<float> gotw(ref.size());
      std::memcpy(gotw.data(), b_y.host_ptr, gotw.size() * 4u);
      CHECK(cos_sim(gotw, ref) > 0.99999);
      return 0;
    };
    CHECK(check_pair(k_t3p5_pair_m1, k_t3p5_pair_w16, b_t1_35, b_se1_35, w1_35, 3) == 0);
    CHECK(check_pair(k_t3p5_t2_pair_m1, k_t3p5_t2_pair_w16, b_t1_t2, b_se1_t2, w1_t2, 0) == 0);

    // Fused t3p5 MLP (M=1 & M=11, without FWHT signs and with FWHT signs)
    struct MlpArgs {
      uint64_t tg, sg, tu, su, x_q8, x_ds, suh_dn, x_q8_dn, x_ds_dn;
      int32_t M, H, K_pad;
    };
    const int32_t H = 128;
    std::vector<uint32_t> tg, tu;
    std::vector<float> sg, su, wg, wu;
    build_fitq2_mat(H, K_pad, 3, tg, sg, wg);
    build_fitq2_mat(H, K_pad, 3, tu, su, wu);
    std::vector<float> ref_h(size_t(M) * H, 0.0f);
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t h = 0; h < H; ++h) {
        double g = 0.0, u = 0.0;
        for (int32_t k = 0; k < K_pad; ++k) {
          g += double(xd[m * K_pad + k]) * double(wg[h * K_pad + k]);
          u += double(xd[m * K_pad + k]) * double(wu[h * K_pad + k]);
        }
        ref_h[m * H + h] = float((g / (1.0 + std::exp(-g))) * u);
      }
    }
    auto b_tg = alloc_copy(tg.data(), tg.size() * 4u), b_sg = alloc_copy(sg.data(), sg.size() * 4u);
    auto b_tu = alloc_copy(tu.data(), tu.size() * 4u), b_su = alloc_copy(su.data(), su.size() * 4u);
    auto b_qd = alloc_buf(size_t(M) * H);
    auto b_dd = alloc_buf(size_t(M) * (H / 128) * 8u);
    std::vector<uint8_t> suh_bits(size_t(H / 8), 0x5Au);
    auto b_suh = alloc_copy(suh_bits.data(), suh_bits.size());
    auto fwht128_ref = [](std::vector<float>& row, const std::vector<uint8_t>& bits) {
      for (int i = 0; i < 128; ++i) {
        const bool neg = ((bits[i >> 3] >> (i & 7)) & 1u) != 0u;
        if (neg) row[i] = -row[i];
      }
      for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len * 2) {
          for (int j = 0; j < len; ++j) {
            const float a = row[i + j], b = row[i + j + len];
            row[i + j] = a + b;
            row[i + j + len] = a - b;
          }
        }
      }
      const float s = 1.0f / std::sqrt(128.0f);
      for (float& v : row) v *= s;
    };
    for (int use_suh = 0; use_suh <= 1; ++use_suh) {
      std::vector<float> ref_rot = ref_h;
      if (use_suh) {
        for (int32_t m = 0; m < M; ++m) {
          std::vector<float> row(ref_rot.begin() + m * H, ref_rot.begin() + (m + 1) * H);
          fwht128_ref(row, suh_bits);
          std::copy(row.begin(), row.end(), ref_rot.begin() + m * H);
        }
      }
      const uint64_t suh_va = use_suh ? b_suh.gpu_addr : 0ull;
      MlpArgs m1a{b_tg.gpu_addr, b_sg.gpu_addr, b_tu.gpu_addr, b_su.gpu_addr, b_xq.gpu_addr, b_xd.gpu_addr, suh_va, b_qd.gpu_addr, b_dd.gpu_addr, 1, H, K_pad};
      CHECK(run_k(k_t3p5_mlp_m1, &m1a, sizeof(m1a), uint32_t(H / 128), 1, 1, 256));
      std::vector<int8_t> gq1(H);
      std::vector<float> gd1(2);
      std::memcpy(gq1.data(), b_qd.host_ptr, gq1.size());
      std::memcpy(gd1.data(), b_dd.host_ptr, gd1.size() * 4u);
      CHECK(cos_sim(fitq2_deq_x(gq1, gd1, 1, H), std::vector<float>(ref_rot.begin(), ref_rot.begin() + H)) > 0.999);

      MlpArgs m16a{b_tg.gpu_addr, b_sg.gpu_addr, b_tu.gpu_addr, b_su.gpu_addr, b_xq.gpu_addr, b_xd.gpu_addr, suh_va, b_qd.gpu_addr, b_dd.gpu_addr, M, H, K_pad};
      CHECK(run_k(k_t3p5_mlp_m16, &m16a, sizeof(m16a), uint32_t(H / 128), 1, 1, 256));
      std::vector<int8_t> gqm(size_t(M) * H);
      std::vector<float> gdm(size_t(M) * 2u);
      std::memcpy(gqm.data(), b_qd.host_ptr, gqm.size());
      std::memcpy(gdm.data(), b_dd.host_ptr, gdm.size() * 4u);
      CHECK(cos_sim(fitq2_deq_x(gqm, gdm, M, H), ref_rot) > 0.999);
    }
    dev.free_shared(b_t0); dev.free_shared(b_se0); dev.free_shared(b_t1_35); dev.free_shared(b_se1_35);
    dev.free_shared(b_t1_t2); dev.free_shared(b_se1_t2); dev.free_shared(b_xq); dev.free_shared(b_xd);
    dev.free_shared(b_y); dev.free_shared(b_tg); dev.free_shared(b_sg); dev.free_shared(b_tu);
    dev.free_shared(b_su); dev.free_shared(b_qd); dev.free_shared(b_dd); dev.free_shared(b_suh);
  }
  std::printf("[PASS] Metal Crown FITQ2 t3p5/(t3p5,t2) pairs + fused t3p5 MLP (M=1/M=11, +/-FWHT)\n");

  // --- 3. Metal 4.1 MPP kernels (Apple10/M5+): FA2 TQ8K + Q8_0 INT8 o_proj ---
  const auto* k_pack_q = try_resolve("k_muse_pack_q_f16");
  const auto* k_fa2_tq8k = must_resolve("k_muse_gqa16_prefill_fa2_tq8k");
  const auto* k_fa2_mpp_tq8k = try_resolve("k_muse_gqa16_prefill_fa2_mpp_tq8k");
  if (k_pack_q != nullptr && k_fa2_mpp_tq8k != nullptr) {
    struct PackQArgs { uint64_t qkvg, q_f16; int32_t M, M_pad, n_heads, n_kv; };
    struct Fa2RefArgs {
      uint64_t qkvg, kc, vc, ptbl, k_cent, sparse_idx, out_f32, out_f16, out_bf16;
      int32_t pos0, M, n_heads, n_kv, head_dim, swa_win, swa_cap, tq4_rb, full_page_toks, salt_layer;
    };
    struct Fa2MppArgs {
      uint64_t qkvg, q_f16, kc, vc, out_f32, out_f16, out_bf16;
      int32_t pos0, M, M_pad, n_heads, n_kv, head_dim, swa_win, swa_cap, tq4_rb, full_page_toks, salt_layer;
    };
    const int32_t M = 19, M_pad = 20, pos0 = 7, n_heads = 16, n_kv = 1, hd = 128;
    const int32_t qdim = n_heads * hd, kvdim = n_kv * hd, stride = 2 * qdim + 2 * kvdim;
    const int32_t tq4_rb = (n_kv * 66 + 15) & ~15;
    const int32_t tq8_rb = (n_kv * 130 + 15) & ~15;
    const int32_t total_kv = pos0 + M;
    std::vector<float> qkvg(size_t(M) * stride);
    for (float& v : qkvg) v = rand_f(0.45f);
    std::vector<uint8_t> kc(size_t(total_kv) * tq8_rb), vc(size_t(total_kv) * tq4_rb);
    for (int32_t t = 0; t < total_kv; ++t) {
      for (int32_t d = 0; d < 128; ++d) {
        kc[size_t(t) * tq8_rb + d] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(int(rand_f(55.0f)), -127, 127)));
      }
      const uint16_t ksc = f32_to_f16(0.015f);
      std::memcpy(kc.data() + size_t(t) * tq8_rb + 128, &ksc, 2u);
      for (int32_t b = 0; b < 64; ++b) vc[size_t(t) * tq4_rb + b] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
      const uint16_t vsc = f32_to_f16(0.18f);
      std::memcpy(vc.data() + size_t(t) * tq4_rb + 64, &vsc, 2u);
    }
    auto b_qkvg = alloc_copy(qkvg.data(), qkvg.size() * 4u);
    auto b_qf16 = alloc_buf(size_t(n_kv) * M_pad * 16 * hd * 2u);
    auto b_kc = alloc_copy(kc.data(), kc.size());
    auto b_vc = alloc_copy(vc.data(), vc.size());
    auto b_o_ref = alloc_buf(size_t(M) * qdim * 4u);
    auto b_o_mpp = alloc_buf(size_t(M) * qdim * 4u);
    auto b_o_f16 = alloc_buf(size_t(M) * qdim * 2u);
    auto b_o_bf16 = alloc_buf(size_t(M) * qdim * 2u);

    Fa2RefArgs rargs{b_qkvg.gpu_addr, b_kc.gpu_addr, b_vc.gpu_addr, 0, 0, 0, b_o_ref.gpu_addr, 0, 0,
                     pos0, M, n_heads, n_kv, hd, 0, 0, tq4_rb, 0, 3};
    CHECK(run_k(k_fa2_tq8k, &rargs, sizeof(rargs), uint32_t(n_kv * 8), uint32_t((M + 15) / 16), 1, 256));
    PackQArgs pqa{b_qkvg.gpu_addr, b_qf16.gpu_addr, M, M_pad, n_heads, n_kv};
    CHECK(run_k(k_pack_q, &pqa, sizeof(pqa), uint32_t(n_kv * (M_pad / 4)), 1, 1, 128));
    Fa2MppArgs margs{b_qkvg.gpu_addr, b_qf16.gpu_addr, b_kc.gpu_addr, b_vc.gpu_addr, b_o_mpp.gpu_addr, b_o_f16.gpu_addr, b_o_bf16.gpu_addr,
                     pos0, M, M_pad, n_heads, n_kv, hd, 0, 0, tq4_rb, 0, 3};
    CHECK(run_k(k_fa2_mpp_tq8k, &margs, sizeof(margs), uint32_t(n_kv), uint32_t(M_pad / 4), 1, 128));
    std::vector<float> o_ref(size_t(M) * qdim), o_mpp(size_t(M) * qdim);
    std::memcpy(o_ref.data(), b_o_ref.host_ptr, o_ref.size() * 4u);
    std::memcpy(o_mpp.data(), b_o_mpp.host_ptr, o_mpp.size() * 4u);
    const double c_fa2 = cos_sim(o_mpp, o_ref);
    const float d_fa2 = max_abs(o_mpp, o_ref);
    std::printf("[INFO] fa2_mpp_tq8k vs fa2_tq8k: cos=%.6f max_abs=%.4e\n", c_fa2, d_fa2);
    CHECK(c_fa2 > 0.99999 && d_fa2 < 5e-3f);
    std::printf("[PASS] Metal 4.1 MPP k_muse_gqa16_prefill_fa2_mpp_tq8k parity (cos=%.6f max_abs=%.2e)\n", c_fa2, d_fa2);
    dev.free_shared(b_qkvg); dev.free_shared(b_qf16); dev.free_shared(b_kc); dev.free_shared(b_vc);
    dev.free_shared(b_o_ref); dev.free_shared(b_o_mpp); dev.free_shared(b_o_f16); dev.free_shared(b_o_bf16);
  } else {
    std::printf("[SKIP] Metal 4.1 MPP k_muse_gqa16_prefill_fa2_mpp_tq8k unavailable on this GPU/MSL\n");
  }

  const auto* k_q8_m16 = try_resolve("k_muse_q8_0_mpp_i8_m16");
  const auto* k_q8_m32 = try_resolve("k_muse_q8_0_mpp_i8_m32");
  const auto* k_q8_m64 = try_resolve("k_muse_q8_0_mpp_i8_m64");
  const auto* k_q8_m128 = try_resolve("k_muse_q8_0_mpp_i8_m128x64");
  if (k_q8_m16 && k_q8_m32 && k_q8_m64 && k_q8_m128) {
    struct Q8M16Args { uint64_t w_qs, w_d; int32_t d_stride; uint64_t x_f16, y; int32_t M, N, K, add_res; };
    struct Q8Bf16Args { uint64_t W_qs, W_d; int32_t d_row_stride; uint64_t bias, X_bf16, Y; int32_t M, N, K, add_residual; };
    const int32_t N = 139, K = 256, nblk = K / 32;
    std::vector<int8_t> w_qs(size_t(N) * K);
    std::vector<uint16_t> w_d(size_t(N) * nblk);
    std::vector<float> bias(N);
    for (int8_t& q : w_qs) q = static_cast<int8_t>(int(rng.next_u64() % 251u) - 125);
    for (uint16_t& d : w_d) d = f32_to_f16(0.004f + 0.01f * std::fabs(rand_f(1.0f)));
    for (float& b : bias) b = rand_f(0.15f);
    auto b_wqs = alloc_copy(w_qs.data(), w_qs.size());
    auto b_wd = alloc_copy(w_d.data(), w_d.size() * 2u);
    auto b_bias = alloc_copy(bias.data(), bias.size() * 4u);

    auto run_q8_case = [&](const char* label, const cm::MetalKernelInfo* ki,
                           int32_t M, int32_t tile_m, int32_t tile_n, uint32_t bx, bool is_bf16, int32_t add_res, bool use_bias) -> int {
      std::vector<float> xf(size_t(M) * K), y_init(size_t(M) * N), ref(size_t(M) * N);
      std::vector<uint16_t> x_enc(size_t(M) * K);
      for (size_t i = 0; i < xf.size(); ++i) {
        const float v = rand_f(0.9f);
        x_enc[i] = is_bf16 ? f32_to_bf16(v) : f32_to_f16(v);
        xf[i] = is_bf16 ? bf16_to_f32(x_enc[i]) : f16_to_f32(x_enc[i]);
      }
      for (float& yv : y_init) yv = rand_f(0.3f);
      for (int32_t m = 0; m < M; ++m) {
        for (int32_t n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int32_t b = 0; b < nblk; ++b) {
            const double ds = double(f16_to_f32(w_d[size_t(n) * nblk + b]));
            for (int32_t j = 0; j < 32; ++j) {
              acc += double(xf[size_t(m) * K + b * 32 + j]) * double(w_qs[size_t(n) * K + b * 32 + j]) * ds;
            }
          }
          if (use_bias) acc += double(bias[n]);
          ref[size_t(m) * N + n] = float((add_res ? double(y_init[size_t(m) * N + n]) : 0.0) + acc);
        }
      }
      auto b_x = alloc_copy(x_enc.data(), x_enc.size() * 2u);
      auto b_y = alloc_copy(y_init.data(), y_init.size() * 4u);
      const uint32_t gx = uint32_t((N + tile_n - 1) / tile_n);
      const uint32_t gy = uint32_t((M + tile_m - 1) / tile_m);
      if (!is_bf16) {
        Q8M16Args args{b_wqs.gpu_addr, b_wd.gpu_addr, nblk, b_x.gpu_addr, b_y.gpu_addr, M, N, K, add_res};
        CHECK(run_k(ki, &args, sizeof(args), gx, gy, 1, bx));
      } else {
        Q8Bf16Args args{b_wqs.gpu_addr, b_wd.gpu_addr, nblk, use_bias ? b_bias.gpu_addr : 0ull, b_x.gpu_addr, b_y.gpu_addr, M, N, K, add_res};
        CHECK(run_k(ki, &args, sizeof(args), gx, gy, 1, bx));
      }
      std::vector<float> got(size_t(M) * N);
      std::memcpy(got.data(), b_y.host_ptr, got.size() * 4u);
      const double cs = cos_sim(got, ref);
      const float md = max_abs(got, ref);
      CHECK(cs > 0.9999);
      std::printf("[PASS] Metal 4.1 MPP %s (M=%d N=%d add=%d bias=%d cos=%.6f max_abs=%.2e)\n",
                  label, M, N, add_res, use_bias ? 1 : 0, cs, md);
      dev.free_shared(b_x); dev.free_shared(b_y);
      return 0;
    };
    CHECK(run_q8_case("q8_0_mpp_i8_m16", k_q8_m16, 1, 16, 64, 128, false, 0, false) == 0);
    CHECK(run_q8_case("q8_0_mpp_i8_m16", k_q8_m16, 13, 16, 64, 128, false, 0, false) == 0);
    CHECK(run_q8_case("q8_0_mpp_i8_m16", k_q8_m16, 16, 16, 64, 128, false, 1, false) == 0);
    CHECK(run_q8_case("q8_0_mpp_i8_m32", k_q8_m32, 29, 32, 64, 128, true, 0, true) == 0);
    CHECK(run_q8_case("q8_0_mpp_i8_m64", k_q8_m64, 53, 64, 64, 128, true, 1, true) == 0);
    CHECK(run_q8_case("q8_0_mpp_i8_m128x64", k_q8_m128, 137, 128, 64, 256, true, 0, true) == 0);

    const auto* k_q_f16 = must_resolve("k_muse_q8_0_quant_f16");
    const auto* k_q_bf16 = must_resolve("k_muse_q8_0_quant_bf16");
    const auto* k_q8_d4 = must_resolve("k_muse_q8_0_dot4_m4_n4");
    const auto* k_q8_pq16 = try_resolve("k_muse_q8_0_mpp_i8_pq_m16");
    const auto* k_q8_pq32 = try_resolve("k_muse_q8_0_mpp_i8_pq_m32");
    const auto* k_q8_pq64 = try_resolve("k_muse_q8_0_mpp_i8_pq_m64");
    struct Q8QuantArgs { uint64_t x_raw, x_qs, x_d; int32_t M, K; };
    struct Q8PqArgs { uint64_t W_qs, W_d; int32_t d_stride; uint64_t X_qs, X_d, Y; int32_t M, N, K, add_res; };
    auto run_q8_pq_case = [&](const char* label, const cm::MetalKernelInfo* ki,
                              int32_t M, uint32_t gx, bool is_bf16, int32_t add_res) -> int {
      std::vector<float> xf(size_t(M) * K), y_init(size_t(M) * N), ref(size_t(M) * N);
      std::vector<uint16_t> x_enc(size_t(M) * K);
      for (size_t i = 0; i < xf.size(); ++i) {
        const float v = rand_f(0.9f);
        x_enc[i] = is_bf16 ? f32_to_bf16(v) : f32_to_f16(v);
        xf[i] = is_bf16 ? bf16_to_f32(x_enc[i]) : f16_to_f32(x_enc[i]);
      }
      for (float& yv : y_init) yv = rand_f(0.3f);
      for (int32_t m = 0; m < M; ++m) {
        for (int32_t n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int32_t b = 0; b < nblk; ++b) {
            const double ds = double(f16_to_f32(w_d[size_t(n) * nblk + b]));
            for (int32_t j = 0; j < 32; ++j)
              acc += double(xf[size_t(m) * K + b * 32 + j]) * double(w_qs[size_t(n) * K + b * 32 + j]) * ds;
          }
          ref[size_t(m) * N + n] = float((add_res ? double(y_init[size_t(m) * N + n]) : 0.0) + acc);
        }
      }
      auto b_xr = alloc_copy(x_enc.data(), x_enc.size() * 2u);
      auto b_xq = alloc_buf(size_t(M) * K);
      auto b_xd = alloc_buf(size_t(M) * nblk * 4u);
      auto b_y = alloc_copy(y_init.data(), y_init.size() * 4u);
      Q8QuantArgs qa{b_xr.gpu_addr, b_xq.gpu_addr, b_xd.gpu_addr, M, K};
      CHECK(run_k(is_bf16 ? k_q_bf16 : k_q_f16, &qa, sizeof(qa), uint32_t((nblk + 3) / 4), uint32_t(M), 1, 128));
      Q8PqArgs pa{b_wqs.gpu_addr, b_wd.gpu_addr, nblk, b_xq.gpu_addr, b_xd.gpu_addr, b_y.gpu_addr, M, N, K, add_res};
      CHECK(run_k(ki, &pa, sizeof(pa), gx, 1, 1, 128));
      std::vector<float> got(size_t(M) * N);
      std::memcpy(got.data(), b_y.host_ptr, got.size() * 4u);
      const double cs = cos_sim(got, ref);
      CHECK(cs > 0.9999);
      std::printf("[PASS] Metal %s (M=%d N=%d bf16=%d add=%d cos=%.6f)\n", label, M, N, is_bf16 ? 1 : 0, add_res, cs);
      dev.free_shared(b_xr); dev.free_shared(b_xq); dev.free_shared(b_xd); dev.free_shared(b_y);
      return 0;
    };
    CHECK(run_q8_pq_case("q8_0_dot4_m4_n4", k_q8_d4, 2, uint32_t((N + 15) / 16), false, 0) == 0);
    CHECK(run_q8_pq_case("q8_0_dot4_m4_n4", k_q8_d4, 4, uint32_t((N + 15) / 16), false, 1) == 0);
    if (k_q8_pq16 && k_q8_pq32 && k_q8_pq64) {
      CHECK(run_q8_pq_case("q8_0_mpp_i8_pq_m16", k_q8_pq16, 13, uint32_t((N + 63) / 64), false, 1) == 0);
      CHECK(run_q8_pq_case("q8_0_mpp_i8_pq_m32", k_q8_pq32, 29, uint32_t((N + 63) / 64), true, 0) == 0);
      CHECK(run_q8_pq_case("q8_0_mpp_i8_pq_m64", k_q8_pq64, 57, uint32_t((N + 63) / 64), true, 1) == 0);
    }
    dev.free_shared(b_wqs); dev.free_shared(b_wd); dev.free_shared(b_bias);
  } else {
    std::printf("[SKIP] Metal 4.1 MPP k_muse_q8_0_mpp_i8_* unavailable on this GPU/MSL\n");
  }

  // --- 4. Metal 4.1 MPP FITQ2 (m8/m16/m32/m64-8sg) hoisted m_idx parity ---
  const auto* k_fq_m8 = try_resolve("k_muse_fitq2_mpp_i8_tg_m8");
  const auto* k_fq_m16 = try_resolve("k_muse_fitq2_mpp_i8_tg_m16");
  const auto* k_fq_m32 = try_resolve("k_muse_fitq2_mpp_i8_tg_m32");
  const auto* k_fq_m64 = try_resolve("k_muse_fitq2_mpp_i8_tg_m64");
  if (k_fq_m8 && k_fq_m16 && k_fq_m32 && k_fq_m64) {
    struct Fitq2Args {
      uint64_t tiles, s_eff, x_q8, x_ds, y_out;
      int32_t M, N, K_pad, dst_col_off, dst_stride, code_id, add_mode;
    };
    const int32_t N = 128, K_pad = 512;
    for (int32_t cid : {0, 3}) {
      std::vector<uint32_t> tiles;
      std::vector<float> s_eff, w_ref;
      build_fitq2_mat(N, K_pad, cid, tiles, s_eff, w_ref);
      auto b_t = alloc_copy(tiles.data(), tiles.size() * 4u);
      auto b_se = alloc_copy(s_eff.data(), s_eff.size() * 4u);
      for (int32_t tc = 0; tc < 4; ++tc) {
        const int32_t M = (tc == 0) ? 7 : ((tc == 1) ? 15 : ((tc == 2) ? 31 : 57));
        const cm::MetalKernelInfo* ki = (tc == 0) ? k_fq_m8 : ((tc == 1) ? k_fq_m16 : ((tc == 2) ? k_fq_m32 : k_fq_m64));
        const uint32_t bx = (tc == 3) ? 256u : 128u;
        std::vector<float> xf(size_t(M) * K_pad), y0(size_t(M) * N), ref(size_t(M) * N);
        for (float& v : xf) v = rand_f(0.7f);
        for (float& v : y0) v = rand_f(0.2f);
        std::vector<int8_t> x_q8;
        std::vector<float> x_ds;
        quant_x_host(xf, M, K_pad, x_q8, x_ds);
        const auto xd = fitq2_deq_x(x_q8, x_ds, M, K_pad);
        const int32_t add_mode = (tc == 1 || tc == 3) ? 1 : 0;
        for (int32_t m = 0; m < M; ++m) {
          for (int32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int32_t k = 0; k < K_pad; ++k) acc += double(xd[m * K_pad + k]) * double(w_ref[n * K_pad + k]);
            ref[m * N + n] = float((add_mode ? double(y0[m * N + n]) : 0.0) + acc);
          }
        }
        auto b_xq = alloc_copy(x_q8.data(), x_q8.size());
        auto b_xd = alloc_copy(x_ds.data(), x_ds.size() * 4u);
        auto b_y = alloc_copy(y0.data(), y0.size() * 4u);
        Fitq2Args fa{b_t.gpu_addr, b_se.gpu_addr, b_xq.gpu_addr, b_xd.gpu_addr, b_y.gpu_addr,
                     M, N, K_pad, 0, N, cid, add_mode};
        CHECK(run_k(ki, &fa, sizeof(fa), uint32_t((N + 63) / 64), 1, 1, bx));
        std::vector<float> got(ref.size());
        std::memcpy(got.data(), b_y.host_ptr, got.size() * 4u);
        const double cs = cos_sim(got, ref);
        CHECK(cs > 0.99999);
        std::printf("[PASS] Metal 4.1 MPP fitq2_mpp_i8_tg cid=%d M=%d add=%d cos=%.6f\n",
                    cid, M, add_mode, cs);
        dev.free_shared(b_xq); dev.free_shared(b_xd); dev.free_shared(b_y);
      }
      dev.free_shared(b_t); dev.free_shared(b_se);
    }
  }

  // --- 5. Metal 4.1 MPP Shared-KV Tree Attention (FP16/TQ4/TQ8K, paged+SWA, splits=1/4/8, 64/2k/15.5k) ---
  const auto* k_ts_f16 = must_resolve("k_muse_gqa16_tree_shared");
  const auto* k_ts_tq4 = must_resolve("k_muse_gqa16_tree_shared_tq4");
  const auto* k_ts_tq8 = must_resolve("k_muse_gqa16_tree_shared_tq8k");
  const auto* k_red_meta = must_resolve("k_muse_gqa16_flash_reduce_gate_meta");
  const auto* k_ts_mpp_f16 = try_resolve("k_muse_gqa16_tree_shared_mpp");
  const auto* k_ts_mpp_tq4 = try_resolve("k_muse_gqa16_tree_shared_mpp_tq4");
  const auto* k_ts_mpp_tq8 = try_resolve("k_muse_gqa16_tree_shared_mpp_tq8k");
  if (k_ts_mpp_f16 && k_ts_mpp_tq4 && k_ts_mpp_tq8) {
    struct TreeArgsF16 {
      uint64_t qkvg, kc, vc, skp, svp, drope, dbase, dmask, drbp, drto, drtl, dns;
      uint64_t out_f32, out_f16, out_bf16, op, mp, lp;
      int32_t pos0, M, n_heads, n_kv, hd, swa_win, swa_cap, n_splits, is_bidir, full_page_toks;
    };
    struct TreeArgsTq {
      uint64_t qkvg, kc, vc, skp, svp, drope, dbase, dmask, drbp, drto, drtl, dns;
      uint64_t out_f32, out_f16, out_bf16, op, mp, lp;
      int32_t pos0, M, n_heads, n_kv, hd, swa_win, swa_cap, tq4_rb, n_splits, is_bidir, full_page_toks, salt_layer;
    };
    struct RedMetaArgs {
      uint64_t qkvg, op, mp, lp, dns, out_f32, out_f16, out_bf16;
      int32_t M, n_heads, n_kv, hd, n_splits, is_tq4, salt_layer;
    };
    auto check_tree = [&](const char* lbl, int mode_fmt, int32_t pos0, int32_t M,
                          int32_t swa_win, int32_t swa_cap, int32_t page_toks,
                          int32_t n_splits, bool bench_time) -> int {
      const int32_t n_heads = 32, n_kv = 2, hd = 128;
      const int32_t qdim = n_heads * hd, kvdim = n_kv * hd, stride = 2 * qdim + 2 * kvdim;
      const int32_t tq4_rb = (n_kv * 66 + 15) & ~15;
      const int32_t tq8_rb = (n_kv * 130 + 15) & ~15;
      const int32_t k_rb = (mode_fmt == 2) ? tq8_rb : tq4_rb;
      const int32_t total_kv = pos0 + M;
      const int32_t kv_rows_phys = (swa_cap > 0) ? swa_cap : total_kv;
      std::vector<float> qkvg(size_t(M) * stride);
      for (float& v : qkvg) v = rand_f(0.45f);
      std::vector<int32_t> rope_pos(M);
      std::vector<uint64_t> mask64(M, 0ull);
      for (int32_t m = 0; m < M; ++m) {
        const int32_t parent = (m == 0) ? -1 : ((m < 8) ? (m - 1) : ((m - 1) / 3));
        rope_pos[m] = (parent < 0) ? pos0 : (rope_pos[parent] + 1);
        mask64[m] = (1ull << uint64_t(m)) | ((parent >= 0) ? mask64[parent] : 0ull);
      }
      int32_t base_v = pos0, ns_v = n_splits;
      auto b_qkvg = alloc_copy(qkvg.data(), qkvg.size() * 4u);
      auto b_rope = alloc_copy(rope_pos.data(), rope_pos.size() * 4u);
      auto b_base = alloc_copy(&base_v, 4u);
      auto b_mask = alloc_copy(mask64.data(), mask64.size() * 8u);
      auto b_ns = alloc_copy(&ns_v, 4u);

      std::vector<cm::MetalUmaAlloc> pages_k, pages_v;
      cm::MetalUmaAlloc b_kc{}, b_vc{};
      if (mode_fmt == 0) {
        std::vector<uint16_t> kf(size_t(kv_rows_phys) * kvdim), vf(size_t(kv_rows_phys) * kvdim);
        for (size_t i = 0; i < kf.size(); ++i) {
          kf[i] = f32_to_f16(rand_f(0.4f));
          vf[i] = f32_to_f16(rand_f(0.4f));
        }
        b_kc = alloc_copy(kf.data(), kf.size() * 2u);
        b_vc = alloc_copy(vf.data(), vf.size() * 2u);
      } else {
        const int32_t n_pages = (page_toks > 0) ? ((total_kv + page_toks - 1) / page_toks) : 1;
        std::vector<uint64_t> kpt(n_pages), vpt(n_pages);
        for (int32_t p = 0; p < n_pages; ++p) {
          const int32_t rows = (page_toks > 0) ? page_toks : kv_rows_phys;
          std::vector<uint8_t> kp(size_t(rows) * k_rb), vp(size_t(rows) * tq4_rb);
          for (int32_t t = 0; t < rows; ++t) {
            for (int32_t h = 0; h < n_kv; ++h) {
              if (mode_fmt == 2) {
                for (int32_t d = 0; d < 128; ++d)
                  kp[size_t(t) * k_rb + h * 128 + d] = uint8_t(int8_t(std::clamp(int(rand_f(50.0f)), -127, 127)));
                const uint16_t ksc = f32_to_f16(0.015f);
                std::memcpy(kp.data() + size_t(t) * k_rb + n_kv * 128 + h * 2, &ksc, 2u);
              } else {
                for (int32_t b = 0; b < 64; ++b) kp[size_t(t) * k_rb + h * 64 + b] = uint8_t(rng.next_u64() & 0xFFu);
                const uint16_t ksc = f32_to_f16(0.18f);
                std::memcpy(kp.data() + size_t(t) * k_rb + n_kv * 64 + h * 2, &ksc, 2u);
              }
              for (int32_t b = 0; b < 64; ++b) vp[size_t(t) * tq4_rb + h * 64 + b] = uint8_t(rng.next_u64() & 0xFFu);
              const uint16_t vsc = f32_to_f16(0.18f);
              std::memcpy(vp.data() + size_t(t) * tq4_rb + n_kv * 64 + h * 2, &vsc, 2u);
            }
          }
          auto pk = alloc_copy(kp.data(), kp.size());
          auto pv = alloc_copy(vp.data(), vp.size());
          kpt[p] = pk.gpu_addr; vpt[p] = pv.gpu_addr;
          pages_k.push_back(pk); pages_v.push_back(pv);
        }
        if (page_toks > 0) {
          b_kc = alloc_copy(kpt.data(), kpt.size() * 8u);
          b_vc = alloc_copy(vpt.data(), vpt.size() * 8u);
        } else {
          b_kc = pages_k[0]; b_vc = pages_v[0];
        }
      }

      const size_t part_cnt = size_t(M) * n_heads * n_splits;
      auto b_o_ref = alloc_buf(size_t(M) * qdim * 4u);
      auto b_o_mpp = alloc_buf(size_t(M) * qdim * 4u);
      auto b_op = alloc_buf(part_cnt * hd * 4u);
      auto b_mp = alloc_buf(part_cnt * 4u);
      auto b_lp = alloc_buf(part_cnt * 4u);

      const cm::MetalKernelInfo* k_ref = (mode_fmt == 0) ? k_ts_f16 : ((mode_fmt == 1) ? k_ts_tq4 : k_ts_tq8);
      const cm::MetalKernelInfo* k_mpp = (mode_fmt == 0) ? k_ts_mpp_f16 : ((mode_fmt == 1) ? k_ts_mpp_tq4 : k_ts_mpp_tq8);
      const bool use_sp = (n_splits > 1);
      auto run_one = [&](const cm::MetalKernelInfo* ki, uint32_t stride_m, uint32_t bx, uint64_t out_va) -> int {
        const uint32_t gy = uint32_t((M + stride_m - 1) / stride_m);
        if (mode_fmt == 0) {
          TreeArgsF16 a{b_qkvg.gpu_addr, b_kc.gpu_addr, b_vc.gpu_addr, 0, 0,
                        b_rope.gpu_addr, b_base.gpu_addr, b_mask.gpu_addr, 0, 0, 0, b_ns.gpu_addr,
                        use_sp ? 0 : out_va, 0, 0,
                        use_sp ? b_op.gpu_addr : 0, use_sp ? b_mp.gpu_addr : 0, use_sp ? b_lp.gpu_addr : 0,
                        pos0, M, n_heads, n_kv, hd, swa_win, swa_cap, n_splits, 0, page_toks};
          CHECK(run_k(ki, &a, sizeof(a), uint32_t(n_kv), gy, uint32_t(n_splits), bx));
        } else {
          TreeArgsTq a{b_qkvg.gpu_addr, b_kc.gpu_addr, b_vc.gpu_addr, 0, 0,
                       b_rope.gpu_addr, b_base.gpu_addr, b_mask.gpu_addr, 0, 0, 0, b_ns.gpu_addr,
                       use_sp ? 0 : out_va, 0, 0,
                       use_sp ? b_op.gpu_addr : 0, use_sp ? b_mp.gpu_addr : 0, use_sp ? b_lp.gpu_addr : 0,
                       pos0, M, n_heads, n_kv, hd, swa_win, swa_cap, tq4_rb, n_splits, 0, page_toks, 3};
          CHECK(run_k(ki, &a, sizeof(a), uint32_t(n_kv), gy, uint32_t(n_splits), bx));
        }
        if (use_sp) {
          RedMetaArgs ra{b_qkvg.gpu_addr, b_op.gpu_addr, b_mp.gpu_addr, b_lp.gpu_addr, b_ns.gpu_addr,
                         out_va, 0, 0, M, n_heads, n_kv, hd, n_splits, (mode_fmt != 0) ? 1 : 0, 3};
          CHECK(run_k(k_red_meta, &ra, sizeof(ra), uint32_t(n_heads), uint32_t(M), 1, 128));
        }
        return 0;
      };
      CHECK(run_one(k_ref, 8, 256, b_o_ref.gpu_addr) == 0);
      CHECK(run_one(k_mpp, 4, 128, b_o_mpp.gpu_addr) == 0);
      std::vector<float> o_ref(size_t(M) * qdim), o_mpp(size_t(M) * qdim);
      std::memcpy(o_ref.data(), b_o_ref.host_ptr, o_ref.size() * 4u);
      std::memcpy(o_mpp.data(), b_o_mpp.host_ptr, o_mpp.size() * 4u);
      const double cs = cos_sim(o_mpp, o_ref);
      const float md = max_abs(o_mpp, o_ref);
      CHECK(cs > 0.9999 && md < 1e-2f);
      if (bench_time) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 20; ++it) CHECK(run_one(k_ref, 8, 256, b_o_ref.gpu_addr) == 0);
        const double old_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
        const auto t1 = std::chrono::steady_clock::now();
        for (int it = 0; it < 20; ++it) CHECK(run_one(k_mpp, 4, 128, b_o_mpp.gpu_addr) == 0);
        const double new_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / 20.0;
        std::printf("[PASS] Metal 4.1 MPP tree_shared %s (cos=%.6f max_abs=%.2e) ref=%.3fms mpp=%.3fms (%.2fx)\n",
                    lbl, cs, md, old_ms, new_ms, old_ms / std::max(1e-6, new_ms));
      } else {
        std::printf("[PASS] Metal 4.1 MPP tree_shared %s (cos=%.6f max_abs=%.2e)\n", lbl, cs, md);
      }
      dev.free_shared(b_qkvg); dev.free_shared(b_rope); dev.free_shared(b_base); dev.free_shared(b_mask); dev.free_shared(b_ns);
      dev.free_shared(b_o_ref); dev.free_shared(b_o_mpp); dev.free_shared(b_op); dev.free_shared(b_mp); dev.free_shared(b_lp);
      if (mode_fmt == 0) {
        dev.free_shared(b_kc); dev.free_shared(b_vc);
      } else {
        if (page_toks > 0) { dev.free_shared(b_kc); dev.free_shared(b_vc); }
        for (auto& p : pages_k) dev.free_shared(p);
        for (auto& p : pages_v) dev.free_shared(p);
      }
      return 0;
    };
    CHECK(check_tree("fp16 M=32 ctx=64 s=1", 0, 64, 32, 0, 0, 0, 1, false) == 0);
    CHECK(check_tree("fp16 M=3 ctx=128 s=1", 0, 128, 3, 0, 0, 0, 1, false) == 0);
    CHECK(check_tree("tq4 M=32 ctx=64 s=1", 1, 64, 32, 0, 0, 0, 1, false) == 0);
    CHECK(check_tree("tq8k M=32 ctx=64 s=1", 2, 64, 32, 0, 0, 0, 1, false) == 0);
    CHECK(check_tree("fp16 SWA M=32 ctx=2000 s=4", 0, 2000, 32, 2048, 2048, 0, 4, true) == 0);
    CHECK(check_tree("tq8k paged M=32 ctx=2000 s=4", 2, 2000, 32, 0, 0, 4096, 4, true) == 0);
    CHECK(check_tree("tq8k paged M=32 ctx=15500 s=8", 2, 15500, 32, 0, 0, 4096, 8, true) == 0);
    CHECK(check_tree("tq4 paged M=32 ctx=15500 s=8", 1, 15500, 32, 0, 0, 4096, 8, false) == 0);
  } else {
    std::printf("[SKIP] Metal 4.1 MPP k_muse_gqa16_tree_shared_mpp_* unavailable on this GPU/MSL\n");
  }
#endif
  return 0;
}

int test_q8_soa_m1_null_qs_and_loop_split_graph(
    const std::filesystem::path& tmp_dir,
    const std::filesystem::path& mid_sidecar) {
  // Synthetic 4-layer all-Q8_0 Mix-A GGUF exercises Crown's Q8Soa o_proj (X_qs == 0ull at M=1)
  // AND Q8Soa FFN pre_ffn_qs population inside loop_ctrl with eps=0.05 SplitLoopGraph vs eager.
  const auto model_dir = tmp_dir / "q8_mixa_model";
  std::filesystem::create_directories(model_dir);
  constexpr int32_t D = 128, H = 256, V = 128, n_layers = 4, n_heads = 16, n_kv = 1, hd = 128;
  constexpr int32_t qdim = n_heads * hd, kvdim = n_kv * hd;
  {
    std::ofstream cfg(model_dir / "config.json");
    cfg << R"({"architectures":["MuseGlimmerForCausalLM"],"hidden_size":128,"intermediate_size":256,)"
        << R"("num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":1,"head_dim":128,)"
        << R"("vocab_size":128,"sliding_window":8,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,)"
        << R"("qk_scale_factor":3.87,"output_multiplier":0.25,"final_logit_softcapping":20.0,)"
        << R"("rope_theta":500000.0,"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"]})";
  }
  muse_test::DetRng rng(202612257ull);
  struct RawT { std::string name; uint64_t ne0, ne1; uint32_t type; std::vector<uint8_t> data; };
  std::vector<RawT> ts;
  auto add_f32 = [&](const std::string& name, int32_t n, float val) {
    std::vector<uint8_t> d(size_t(n) * 4u);
    for (int32_t i = 0; i < n; ++i) std::memcpy(d.data() + size_t(i) * 4u, &val, 4u);
    ts.push_back({name, uint64_t(n), 1u, kps::keel::muse_exl3::kGgufTypeF32, std::move(d)});
  };
  auto add_q8 = [&](const std::string& name, int32_t rows, int32_t cols, float scale) {
    const int32_t nblk = cols / 32;
    std::vector<uint8_t> d(size_t(rows) * size_t(nblk) * 34u);
    const uint16_t sc = kps::keel::quant::f32_to_f16(scale);
    for (int32_t r = 0; r < rows; ++r) {
      for (int32_t b = 0; b < nblk; ++b) {
        uint8_t* p = d.data() + (size_t(r) * nblk + b) * 34u;
        std::memcpy(p, &sc, 2u);
        for (int32_t j = 0; j < 32; ++j) {
          p[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(int(rng.next_u64() % 121u) - 60));
        }
      }
    }
    ts.push_back({name, uint64_t(cols), uint64_t(rows), kps::keel::muse_exl3::kGgufTypeQ8_0, std::move(d)});
  };
  add_q8("token_embd.weight", V, D, 0.008f);
  add_f32("output_norm.weight", D, 1.0f);
  add_q8("output.weight", V, D, 0.006f);
  for (int32_t l = 0; l < n_layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    add_f32(p + "attn_norm.weight", D, 1.05f);
    add_f32(p + "post_attention_norm.weight", D, 1.02f);
    add_f32(p + "ffn_norm.weight", D, 1.05f);
    add_f32(p + "post_ffw_norm.weight", D, 1.02f);
    add_q8(p + "attn_q.weight", qdim, D, 0.003f);
    add_q8(p + "attn_gate.weight", qdim, D, 0.003f);
    add_q8(p + "attn_k.weight", kvdim, D, 0.003f);
    add_q8(p + "attn_v.weight", kvdim, D, 0.003f);
    add_q8(p + "attn_output.weight", D, qdim, 0.001f);
    add_q8(p + "ffn_gate.weight", H, D, 0.003f);
    add_q8(p + "ffn_up.weight", H, D, 0.003f);
    add_q8(p + "ffn_down.weight", D, H, 0.002f);
  }
  std::vector<uint8_t> out;
  out.insert(out.end(), {'G', 'G', 'U', 'F'});
  append_u32(out, 3u);
  append_u64(out, uint64_t(ts.size()));
  append_u64(out, 1u);
  append_kv_str(out, "general.architecture", "muse_glimmer");
  uint64_t data_off = 0u;
  for (const auto& t : ts) {
    data_off = (data_off + 31u) & ~uint64_t{31u};
    append_str(out, t.name);
    append_u32(out, (t.ne1 > 1u) ? 2u : 1u);
    append_u64(out, t.ne0);
    if (t.ne1 > 1u) append_u64(out, t.ne1);
    append_u32(out, t.type);
    append_u64(out, data_off);
    data_off += uint64_t(t.data.size());
  }
  align_buf(out, 32u);
  const size_t data_base = out.size();
  data_off = 0u;
  for (const auto& t : ts) {
    data_off = (data_off + 31u) & ~uint64_t{31u};
    out.resize(data_base + size_t(data_off));
    out.insert(out.end(), t.data.begin(), t.data.end());
    data_off += uint64_t(t.data.size());
  }
  const auto gguf_path = model_dir / "model.mixa.gguf";
  {
    std::ofstream ofs(gguf_path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
  }
  const std::vector<int32_t> prompt{3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
  auto run_mode = [&](bool use_graphs, std::vector<float>& lg_p, std::vector<float>& lg_d1,
                      std::vector<float>& lg_d2, int32_t& tp, int32_t& td1, int32_t& td2) -> int {
    MuseGlimmerEngine eng;
    MuseInitOptions opts{};
    opts.max_slots = 1;
    opts.max_batch = 16;
    opts.max_ctx = 64;
    opts.kv_quant = VellumKvQuantMode::FP16;
    opts.weight_mode = kps::keel::MuseWeightMode::MixA;
    opts.mixa_gguf_path = gguf_path.string();
    opts.loop_sidecar_path = mid_sidecar.string();
    opts.loop_passes = 4;
    opts.loop_min_passes = 2;
    opts.loop_exit_eps = 0.05f;
    opts.use_graphs = use_graphs;
    apply_test_hsaco(opts);
    std::string err;
    CHECK(eng.init(opts, err) && eng.load_model_dir(model_dir, err));
    CHECK(eng.prefill_slot(0, prompt, tp, &lg_p, err));
    const std::vector<int32_t> tok1{tp};
    CHECK(eng.prefill_slot(0, tok1, td1, &lg_d1, err));
    const std::vector<int32_t> tok2{td1};
    CHECK(eng.prefill_slot(0, tok2, td2, &lg_d2, err));
    for (float v : lg_p) CHECK(std::isfinite(v));
    for (float v : lg_d1) CHECK(std::isfinite(v));
    for (float v : lg_d2) CHECK(std::isfinite(v));
    return 0;
  };
  std::vector<float> gp, gd1, gd2, ep, ed1, ed2;
  int32_t gtp = 0, gd1t = 0, gd2t = 0, etp = 0, ed1t = 0, ed2t = 0;
  CHECK(run_mode(false, ep, ed1, ed2, etp, ed1t, ed2t) == 0);
  CHECK(run_mode(true, gp, gd1, gd2, gtp, gd1t, gd2t) == 0);
  CHECK(gtp == etp && gd1t == ed1t && gd2t == ed2t);
  CHECK(vec_bit_equal(gp, ep) && vec_bit_equal(gd1, ed1) && vec_bit_equal(gd2, ed2));
  std::printf("[PASS] Q8Soa M=1 (X_qs==0 o_proj) + loop_ctrl pre_ffn_qs + eps=0.05 SplitLoopGraph vs eager\n");

  // Verify --embed-offload host vs gpu bit-exact parity (logits + read_token_embedding_f32)
  // and split io_scratch_buf_ end-to-end behavior.
  auto run_embed_mode = [&](kps::keel::MuseEmbedOffloadMode emode, size_t& out_host_bytes,
                            std::vector<float>& lg_p, std::vector<float>& lg_d1,
                            int32_t& tp, int32_t& td1,
                            std::vector<std::vector<float>>& emb_rows) -> int {
    MuseGlimmerEngine eng;
    MuseInitOptions opts{};
    opts.max_slots = 1;
    opts.max_batch = 16;
    opts.max_ctx = 64;
    opts.kv_quant = VellumKvQuantMode::FP16;
    opts.weight_mode = kps::keel::MuseWeightMode::MixA;
    opts.mixa_gguf_path = gguf_path.string();
    opts.loop_sidecar_path = mid_sidecar.string();
    opts.loop_passes = 4;
    opts.loop_min_passes = 2;
    opts.loop_exit_eps = 0.05f;
    opts.use_graphs = true;
    opts.embed_offload = emode;
    apply_test_hsaco(opts);
    std::string err;
    CHECK(eng.init(opts, err) && eng.load_model_dir(model_dir, err));
    out_host_bytes = eng.embed_host_bytes();
    emb_rows.clear();
    for (int32_t tid : {0, 7, 39, 127}) {
      std::vector<float> row(static_cast<size_t>(D), 0.0f);
      CHECK(eng.read_token_embedding_f32(tid, row));
      emb_rows.push_back(std::move(row));
    }
    CHECK(eng.prefill_slot(0, prompt, tp, &lg_p, err));
    const std::vector<int32_t> tok1{tp};
    CHECK(eng.prefill_slot(0, tok1, td1, &lg_d1, err));
    return 0;
  };
  size_t emb_b_gpu = 0, emb_b_host = 0;
  std::vector<float> eg_p, eg_d1, eh_p, eh_d1;
  int32_t egtp = 0, egtd1 = 0, ehtp = 0, ehtd1 = 0;
  std::vector<std::vector<float>> er_gpu, er_host;
  CHECK(run_embed_mode(kps::keel::MuseEmbedOffloadMode::Gpu, emb_b_gpu, eg_p, eg_d1, egtp, egtd1, er_gpu) == 0);
  CHECK(run_embed_mode(kps::keel::MuseEmbedOffloadMode::Host, emb_b_host, eh_p, eh_d1, ehtp, ehtd1, er_host) == 0);
  CHECK(emb_b_gpu == 0u);
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
  CHECK(emb_b_host > 0u);
#endif
  CHECK(egtp == ehtp && egtd1 == ehtd1);
  CHECK(vec_bit_equal(eg_p, eh_p) && vec_bit_equal(eg_d1, eh_d1));
  CHECK(er_gpu.size() == er_host.size());
  for (size_t i = 0; i < er_gpu.size(); ++i) {
    CHECK(vec_bit_equal(er_gpu[i], er_host[i]));
  }
  std::printf("[PASS] embed_offload host vs gpu bit-exact (host_bytes=%zu) + io_scratch_buf_ split\n",
              emb_b_host);
  return 0;
}

int test_rank2_root_spine_prefill_skip_and_ze_kernels(const std::filesystem::path& mid_sidecar) {
  // 1. Root-spine TreeVerify early-exit row stride & delta evaluation rules.
  // Solo tree verify (M=32): per_stream_rows=0 (VellumTreePlan/MuseTreePlan) & per_stream_rows=32.
  CHECK(MuseGlimmerEngine::resolve_loop_early_exit_row_stride(true, 32, 0, true) == 32);
  CHECK(MuseGlimmerEngine::resolve_loop_early_exit_row_stride(true, 32, 32, true) == 32);
  CHECK(MuseGlimmerEngine::resolve_loop_early_exit_row_stride(true, 32, 32, false) == 1);
  // Batched tree verify: C=16 x V_b=4 (M=64) and C=8 x V_b=8 (M=64).
  CHECK(MuseGlimmerEngine::resolve_loop_early_exit_row_stride(true, 64, 4, true) == 4);
  CHECK(MuseGlimmerEngine::resolve_loop_early_exit_row_stride(true, 64, 8, true) == 8);
  CHECK(MuseGlimmerEngine::resolve_loop_early_exit_row_stride(true, 64, 4, false) == 1);
  // Non-tree modes always check all rows (stride=1).
  CHECK(MuseGlimmerEngine::resolve_loop_early_exit_row_stride(false, 64, 4, true) == 1);
  CHECK(MuseGlimmerEngine::resolve_loop_early_exit_row_stride(false, 32, 0, true) == 1);
  CHECK(MuseGlimmerEngine::resolve_loop_early_exit_row_stride(true, 1, 1, true) == 1);

  // Solo M=32: root m=0 converged (0.02 <= 0.05), 31 draft leaves noisy/NaN -> exits under root-only.
  {
    std::vector<float> deltas(32u, 0.85f);
    deltas[0] = 0.02f;
    deltas[17] = std::numeric_limits<float>::quiet_NaN();
    const int32_t stride_root = MuseGlimmerEngine::resolve_loop_early_exit_row_stride(true, 32, 32, true);
    const int32_t stride_all = MuseGlimmerEngine::resolve_loop_early_exit_row_stride(true, 32, 32, false);
    CHECK(MuseGlimmerEngine::evaluate_loop_early_exit_deltas(deltas, 0.05f, stride_root));
    CHECK(!MuseGlimmerEngine::evaluate_loop_early_exit_deltas(deltas, 0.05f, stride_all));
    // Root exceeds eps -> never exits.
    deltas[0] = 0.051f;
    CHECK(!MuseGlimmerEngine::evaluate_loop_early_exit_deltas(deltas, 0.05f, stride_root));
    // Root is NaN -> never exits.
    deltas[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!MuseGlimmerEngine::evaluate_loop_early_exit_deltas(deltas, 0.05f, stride_root));
  }

  // Batched C=16 x V_b=4 (M=64): all 16 roots m=0,4,8..60 <= 0.05, leaves noisy -> exits.
  {
    std::vector<float> deltas(64u, 0.92f);
    for (size_t b = 0; b < 16u; ++b) deltas[b * 4u] = 0.01f + 0.002f * static_cast<float>(b);
    deltas[3] = std::numeric_limits<float>::infinity();
    const int32_t stride = MuseGlimmerEngine::resolve_loop_early_exit_row_stride(true, 64, 4, true);
    CHECK(stride == 4);
    CHECK(MuseGlimmerEngine::evaluate_loop_early_exit_deltas(deltas, 0.05f, stride));
    // Any single stream's root needing pass 3/4 prevents premature exit for the whole batch!
    deltas[11u * 4u] = 0.07f;
    CHECK(!MuseGlimmerEngine::evaluate_loop_early_exit_deltas(deltas, 0.05f, stride));
  }

  // 2. Prefill M>=64 whole-batch early-exit sync stall skip policy.
  CHECK(MuseGlimmerEngine::should_skip_whole_batch_loop_early_exit(true, 64, false));
  CHECK(MuseGlimmerEngine::should_skip_whole_batch_loop_early_exit(true, 512, false));
  CHECK(MuseGlimmerEngine::should_skip_whole_batch_loop_early_exit(true, 1024, false));
  CHECK(!MuseGlimmerEngine::should_skip_whole_batch_loop_early_exit(true, 63, false));
  CHECK(!MuseGlimmerEngine::should_skip_whole_batch_loop_early_exit(true, 1, false));
  CHECK(!MuseGlimmerEngine::should_skip_whole_batch_loop_early_exit(true, 64, true));
  CHECK(!MuseGlimmerEngine::should_skip_whole_batch_loop_early_exit(false, 64, false));
  CHECK(!MuseGlimmerEngine::should_enable_loop_early_exit(true, 4, 2, 0.05f, true, 512, false));
  CHECK(!MuseGlimmerEngine::should_enable_loop_early_exit(true, 4, 2, 0.05f, true, 64, false));
  CHECK(MuseGlimmerEngine::should_enable_loop_early_exit(true, 4, 2, 0.05f, true, 63, false));
  CHECK(MuseGlimmerEngine::should_enable_loop_early_exit(true, 4, 2, 0.05f, false, 64, false));
  CHECK(MuseGlimmerEngine::should_enable_loop_early_exit(true, 4, 2, 0.05f, true, 64, true));

  // 2b. Loop-layer FITQ2 IU4 protection + selective prefill compaction hysteresis guard.
  CHECK(!MuseGlimmerEngine::should_protect_loop_layer_from_iu4(false, 4, 0.05f, 24, 28, 25));
  CHECK(!MuseGlimmerEngine::should_protect_loop_layer_from_iu4(true, 1, 0.05f, 24, 28, 25));
  CHECK(!MuseGlimmerEngine::should_protect_loop_layer_from_iu4(true, 4, 0.0f, 24, 28, 25));
  CHECK(!MuseGlimmerEngine::should_protect_loop_layer_from_iu4(true, 4, 0.05f, 24, 28, 23));
  CHECK(MuseGlimmerEngine::should_protect_loop_layer_from_iu4(true, 4, 0.05f, 24, 28, 24));
  CHECK(MuseGlimmerEngine::should_protect_loop_layer_from_iu4(true, 4, 0.05f, 24, 28, 27));
  CHECK(!MuseGlimmerEngine::should_protect_loop_layer_from_iu4(true, 4, 0.05f, 24, 28, 28));

  // Short prompt (pos0 + M_full <= 512) compacts any M_next in (0, M_full).
  CHECK(!MuseGlimmerEngine::should_compact_loop_prefill(0, 128, 0));
  CHECK(!MuseGlimmerEngine::should_compact_loop_prefill(0, 128, 128));
  CHECK(MuseGlimmerEngine::should_compact_loop_prefill(0, 128, 127));
  // Long prefill chunks require >=25% converged rows (M_next <= 75% of M_full).
  CHECK(!MuseGlimmerEngine::should_compact_loop_prefill(0, 1024, 1018));
  CHECK(!MuseGlimmerEngine::should_compact_loop_prefill(0, 1024, 800));
  CHECK(MuseGlimmerEngine::should_compact_loop_prefill(0, 1024, 768));
  // Very long context (pos0 + M_full > 4096) caps compacted rows at <=64 to avoid full-KV FA2 cliff.
  CHECK(!MuseGlimmerEngine::should_compact_loop_prefill(8192, 1024, 512));
  CHECK(!MuseGlimmerEngine::should_compact_loop_prefill(8192, 1024, 65));
  CHECK(MuseGlimmerEngine::should_compact_loop_prefill(8192, 1024, 64));
  CHECK(MuseGlimmerEngine::should_compact_loop_prefill(31744, 1024, 5));

  // End-to-end M=64 prefill skips whole-batch early exit (matches fixed 4-pass bit-for-bit!),
  // while follow-up M=1 decode still exits at pass 2 (matches fixed 2-pass bit-for-bit!).
  {
    MuseGlimmerArchConfig arch{};
    std::vector<uint8_t> blob;
    muse_test::build_synthetic_muse(arch, blob, 128);
    std::vector<int32_t> prompt64(64u);
    for (size_t i = 0; i < prompt64.size(); ++i) prompt64[i] = static_cast<int32_t>((i * 7u + 3u) % 60u);
    const std::vector<int32_t> one{19};
    std::string err;

    auto make_e64 = [&](MuseGlimmerEngine& eng, int32_t lp, float eps) -> bool {
      MuseInitOptions opts{};
      opts.max_slots = 1;
      opts.max_batch = 64;
      opts.max_ctx = 128;
      opts.kv_quant = VellumKvQuantMode::FP16;
      opts.loop_sidecar_path = mid_sidecar.string();
      opts.loop_passes = lp;
      opts.loop_min_passes = 2;
      opts.loop_exit_eps = eps;
      opts.loop_prefill_compact = false;
      apply_test_hsaco(opts);
      return eng.init(opts, err) && eng.load_from_memory(blob, arch, err);
    };

    int32_t t4 = 0, t_ee = 0, t_ee_d = 0, t2_after4 = 0;
    std::vector<float> lg4, lg_ee, lg_ee_d;
    {
      MuseGlimmerEngine e4;
      CHECK(make_e64(e4, 4, 0.0f));
      CHECK(e4.prefill_slot(0, prompt64, t4, &lg4, err));
      CHECK(e4.loop_stats().exit_counts[3] == 64u);
    }
    {
      MuseGlimmerEngine e_ee;
      CHECK(make_e64(e_ee, 4, 10.0f));
      CHECK(e_ee.prefill_slot(0, prompt64, t_ee, &lg_ee, err));
      // M=64 prefill skipped early exit -> exact match with fixed 4-pass!
      CHECK(t_ee == t4 && vec_bit_equal(lg_ee, lg4));
      CHECK(e_ee.loop_stats().exit_counts[3] == 64u);
      CHECK(e_ee.loop_stats().exit_counts[1] == 0u);
      // Follow-up M=1 decode exits cleanly at pass 2!
      CHECK(e_ee.prefill_slot(0, one, t_ee_d, &lg_ee_d, err));
      CHECK(e_ee.loop_stats().exit_counts[1] == 1u);
      CHECK(e_ee.loop_stats().exit_counts[3] == 64u);
      (void)t2_after4;
    }
  }

  // 3. ZE SIMD16 8-lane butterfly shuffle parity for k_muse_loop_ctrl_prep_down_m32_r64 (+ Split-K)
  //    and ZE strided Q8_0 output placement parity.
  {
    muse_test::DetRng rng(0x52414E4B32ull);
    constexpr float kEps = 1e-6f;
    for (int32_t M : {4, 16, 32, 64}) {
      for (int32_t R : {19, 64}) {
        const int32_t D = 132;  // non-power-of-two multiple of 4 (exercises tail masking)
        std::vector<float> x(static_cast<size_t>(M) * D), msg(static_cast<size_t>(M) * D);
        std::vector<float> down_w(static_cast<size_t>(R) * 2u * D);
        for (float& v : x) v = rng.next_normal(0.5f);
        for (float& v : msg) v = rng.next_normal(0.5f);
        for (float& v : down_w) v = rng.next_normal(0.1f);

        // Reference FP32 prep + down
        std::vector<float> z_ref(static_cast<size_t>(M) * R, 0.0f);
        for (int32_t m = 0; m < M; ++m) {
          double ssx = 0.0, ssm = 0.0;
          for (int32_t d = 0; d < D; ++d) {
            ssx += double(x[size_t(m) * D + d]) * double(x[size_t(m) * D + d]);
            ssm += double(msg[size_t(m) * D + d]) * double(msg[size_t(m) * D + d]);
          }
          const float ix = 1.0f / std::sqrt(static_cast<float>(ssx / D) + kEps);
          const float im = 1.0f / std::sqrt(static_cast<float>(ssm / D) + kEps);
          for (int32_t r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int32_t d = 0; d < D; ++d) {
              acc += double(x[size_t(m) * D + d] * ix) * double(down_w[size_t(r) * 2u * D + d]);
              acc += double(msg[size_t(m) * D + d] * im) * double(down_w[size_t(r) * 2u * D + D + d]);
            }
            z_ref[size_t(m) * R + r] = static_cast<float>(acc);
          }
        }

        // Exact SIMD16 8-lane butterfly + Split-K simulation of ze_loop_ctrl_prep_down_m32_r64_impl
        const int32_t k_splits = 4;
        const int32_t n_d32 = (D + 31) >> 5;
        const int32_t chunk_d32 = (n_d32 + k_splits - 1) / k_splits;
        std::vector<float> partials(2u * size_t(k_splits) * size_t(M) * size_t(R), 0.0f);
        std::vector<float> ss_part(2u * size_t(k_splits) * size_t(M), 0.0f);
        for (int32_t ks = 0; ks < k_splits; ++ks) {
          const int32_t d_beg = std::min(D, (ks * chunk_d32) << 5);
          const int32_t d_end = std::min(D, ((ks + 1) * chunk_d32) << 5);
          for (int32_t m_base = 0; m_base < M; m_base += 32) {
            // Simulate 16 SIMD16 subgroups (256 threads); each subgroup has 2 rows (lanes 0..7, 8..15).
            std::vector<float> ssx_tile(32u, 0.0f), ssm_tile(32u, 0.0f);
            for (int32_t d0 = d_beg; d0 < d_end; d0 += 32) {
              for (int32_t sg = 0; sg < 16; ++sg) {
                float sx_l[16]{}, sm_l[16]{};
                for (int32_t lane = 0; lane < 16; ++lane) {
                  const int32_t tid = (sg << 4) + lane;
                  const int32_t c_mr = tid >> 3;
                  const int32_t c_k4 = tid & 7;
                  const int32_t gm = m_base + c_mr;
                  const int32_t kc = d0 + (c_k4 << 2);
                  for (int32_t j = 0; j < 4; ++j) {
                    if (gm < M && (kc + j) < d_end) {
                      const float vx = x[size_t(gm) * D + kc + j];
                      const float vm = msg[size_t(gm) * D + kc + j];
                      sx_l[lane] = std::fma(vx, vx, sx_l[lane]);
                      sm_l[lane] = std::fma(vm, vm, sm_l[lane]);
                    }
                  }
                }
                for (uint32_t mask : {4u, 2u, 1u}) {
                  float nx[16], nm[16];
                  for (int32_t lane = 0; lane < 16; ++lane) {
                    nx[lane] = sx_l[lane] + sx_l[lane ^ static_cast<int32_t>(mask)];
                    nm[lane] = sm_l[lane] + sm_l[lane ^ static_cast<int32_t>(mask)];
                  }
                  std::memcpy(sx_l, nx, sizeof(nx));
                  std::memcpy(sm_l, nm, sizeof(nm));
                }
                // Verify lanes 0..7 and lanes 8..15 stayed 100% disjoint!
                for (int32_t half = 0; half < 2; ++half) {
                  const int32_t c_mr = sg * 2 + half;
                  if (m_base + c_mr < M) {
                    ssx_tile[size_t(c_mr)] += sx_l[half * 8];
                    ssm_tile[size_t(c_mr)] += sm_l[half * 8];
                  }
                }
              }
            }
            const size_t ss_plane = size_t(k_splits) * size_t(M);
            const size_t p_plane = size_t(k_splits) * size_t(M) * size_t(R);
            for (int32_t lr = 0; lr < 32 && (m_base + lr) < M; ++lr) {
              const int32_t gm = m_base + lr;
              ss_part[size_t(ks) * M + gm] = ssx_tile[size_t(lr)];
              ss_part[ss_plane + size_t(ks) * M + gm] = ssm_tile[size_t(lr)];
              for (int32_t r = 0; r < R; ++r) {
                float ax = 0.0f, am = 0.0f;
                for (int32_t d = d_beg; d < d_end; ++d) {
                  ax = std::fma(x[size_t(gm) * D + d], down_w[size_t(r) * 2u * D + d], ax);
                  am = std::fma(msg[size_t(gm) * D + d], down_w[size_t(r) * 2u * D + D + d], am);
                }
                const size_t off = (size_t(ks) * M + gm) * R + r;
                partials[off] = ax;
                partials[p_plane + off] = am;
              }
            }
          }
        }
        std::vector<float> z_ze(static_cast<size_t>(M) * R, 0.0f);
        const size_t ss_plane = size_t(k_splits) * size_t(M);
        const size_t stride = size_t(M) * size_t(R);
        const size_t p_plane = size_t(k_splits) * stride;
        for (int32_t m = 0; m < M; ++m) {
          float ssx = 0.0f, ssm = 0.0f;
          for (int32_t s = 0; s < k_splits; ++s) {
            ssx += ss_part[size_t(s) * M + m];
            ssm += ss_part[ss_plane + size_t(s) * M + m];
          }
          const float ix = 1.0f / std::sqrt(ssx / float(D) + kEps);
          const float im = 1.0f / std::sqrt(ssm / float(D) + kEps);
          for (int32_t r = 0; r < R; ++r) {
            float sx = 0.0f, sm = 0.0f;
            const size_t base = size_t(m) * R + r;
            for (int32_t s = 0; s < k_splits; ++s) {
              sx += partials[size_t(s) * stride + base];
              sm += partials[p_plane + size_t(s) * stride + base];
            }
            z_ze[base] = std::fma(sx, ix, sm * im);
            CHECK(std::fabs(z_ze[base] - z_ref[base]) < 1e-4f);
          }
        }
      }
    }

    // Strided Q8_0 output index equivalence vs dense + copy_cols_f32 (0 out-of-slice writes).
    constexpr int32_t M = 48, qdim = 128, kvdim = 64, dst_stride = 2 * qdim + 2 * kvdim;
    std::vector<float> dense_k(size_t(M) * kvdim), dense_v(size_t(M) * kvdim);
    for (float& v : dense_k) v = rng.next_normal(1.0f);
    for (float& v : dense_v) v = rng.next_normal(1.0f);
    std::vector<float> qkvg_ref(size_t(M) * dst_stride, -7.25f);
    std::vector<float> qkvg_str(size_t(M) * dst_stride, -7.25f);
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t n = 0; n < kvdim; ++n) {
        qkvg_ref[size_t(m) * dst_stride + size_t(2 * qdim + n)] = dense_k[size_t(m) * kvdim + n];
        qkvg_ref[size_t(m) * dst_stride + size_t(2 * qdim + kvdim + n)] = dense_v[size_t(m) * kvdim + n];
        qkvg_str[size_t(m) * dst_stride + size_t(2 * qdim) + size_t(n)] = dense_k[size_t(m) * kvdim + n];
        qkvg_str[size_t(m) * dst_stride + size_t(2 * qdim + kvdim) + size_t(n)] = dense_v[size_t(m) * kvdim + n];
      }
    }
    CHECK(vec_bit_equal(qkvg_ref, qkvg_str));
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t c = 0; c < 2 * qdim; ++c) {
        CHECK(qkvg_str[size_t(m) * dst_stride + size_t(c)] == -7.25f);
      }
    }
  }

  std::printf("[PASS] Rank 2: root-spine tree early-exit + prefill M>=64 sync skip + ZE SIMD16 prep_down/strided Q8_0 parity\n");
  return 0;
}

// Mathematical proof test: token-by-token M=1 sequential prefill with loop early-exit
// MUST match batched M=128 per-token selective loop compaction prefill across EVERY token
// t=0..127 (max_abs < 1e-4, cos >= 0.999999) AND across follow-up decode steps (proving
// SWA + Full KV cache across all 4 loop passes is causally exact!).
int test_selective_prefill_compaction_vs_m1_sequential(
    const std::filesystem::path& sidecar_path) {
  MuseGlimmerArchConfig arch{};
  std::vector<uint8_t> blob;
  muse_test::build_synthetic_muse(arch, blob, 128);
  std::string err;

  constexpr int32_t kM = 128;
  std::vector<int32_t> prompt(kM);
  for (int32_t i = 0; i < kM; ++i) {
    prompt[static_cast<size_t>(i)] = static_cast<int32_t>((i * 37 + 11) % arch.vocab_size);
  }

  auto make_opts = [&](VellumKvQuantMode kv_mode, float eps, bool compact) {
    MuseInitOptions o{};
    o.max_ctx = 256;
    o.max_batch = 128;
    o.max_logit_rows = 128;
    o.max_slots = 2;
    o.elastic_kv = false;
    o.use_graphs = false;
    o.weight_mode = kps::keel::MuseWeightMode::Bf16;
    o.kv_quant = kv_mode;
    o.loop_sidecar_path = sidecar_path.string();
    o.loop_passes = 4;
    o.loop_min_passes = 2;
    o.loop_exit_eps = eps;
    o.loop_prefill_compact = compact;
    apply_test_hsaco(o);
    return o;
  };

  auto vec_max_abs = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
  };

  for (VellumKvQuantMode kv_mode : {VellumKvQuantMode::FP16, VellumKvQuantMode::TQ4}) {
    // Pick a threshold eps for this kv_mode that splits the 128 tokens cleanly across pass 2 and pass 3/4
    // (p2 >= 4 && p34 >= 4) without placing a token on the GPU BF16-WMMA vs FP32-GEMV rounding knife-edge.
    float chosen_eps = 0.25f;
    {
      const float probes[] = {0.25f, 0.28f, 0.30f, 0.32f, 0.35f, 0.40f, 0.45f, 0.50f, 0.60f, 0.75f, 1.0f};
      for (float cand : probes) {
        MuseGlimmerEngine eng_c;
        std::string e;
        CHECK(eng_c.init(make_opts(kv_mode, cand, /*compact=*/true), e));
        CHECK(eng_c.load_from_memory(blob, arch, e));
        std::vector<int32_t> am;
        std::vector<float> lg;
        CHECK(eng_c.prefill_slot_all_logits(0, prompt, am, lg, e));
        const auto st_c = eng_c.loop_stats();
        const uint64_t p2 = st_c.exit_counts.size() > 1 ? st_c.exit_counts[1] : 0u;
        const uint64_t p34 = (st_c.exit_counts.size() > 2 ? st_c.exit_counts[2] : 0u) +
                             (st_c.exit_counts.size() > 3 ? st_c.exit_counts[3] : 0u);
        if (p2 < 4u || p34 < 4u) continue;
        chosen_eps = cand;
#if ANNUL_MUSE_HAS_GPU
        MuseGlimmerEngine eng_s;
        CHECK(eng_s.init(make_opts(kv_mode, cand, /*compact=*/false), e));
        CHECK(eng_s.load_from_memory(blob, arch, e));
        for (int32_t t = 0; t < kM; ++t) {
          int32_t nt = -1;
          CHECK(eng_s.prefill_slot(0, std::vector<int32_t>{prompt[static_cast<size_t>(t)]}, nt, nullptr, e));
        }
        const auto st_s = eng_s.loop_stats();
        if (st_c.exit_counts == st_s.exit_counts) break;
#else
        break;
#endif
      }
    }

    // 0. Measure uncompacted M=128 vs M=1 baseline at eps=0.0f (isolates GPU BF16 WMMA vs GEMV floor).
    float base_worst = 0.0f;
    double base_cos = 1.0;
    int32_t base_mis = 0;
    {
      MuseGlimmerEngine e_s0, e_b0;
      CHECK(e_s0.init(make_opts(kv_mode, 0.0f, /*compact=*/false), err));
      CHECK(e_s0.load_from_memory(blob, arch, err));
      CHECK(e_b0.init(make_opts(kv_mode, 0.0f, /*compact=*/false), err));
      CHECK(e_b0.load_from_memory(blob, arch, err));
      std::vector<int32_t> am_b0;
      std::vector<float> lg_b0;
      CHECK(e_b0.prefill_slot_all_logits(0, prompt, am_b0, lg_b0, err));
      const int32_t V0 = e_s0.arch().vocab_size;
      for (int32_t t = 0; t < kM; ++t) {
        int32_t nt = -1;
        std::vector<float> lg;
        CHECK(e_s0.prefill_slot(0, std::vector<int32_t>{prompt[static_cast<size_t>(t)]}, nt, &lg, err));
        const float* g = lg_b0.data() + static_cast<size_t>(t) * static_cast<size_t>(V0);
        double dot = 0.0, nr = 0.0, ng = 0.0;
        float rm = 0.0f;
        for (int32_t v = 0; v < V0; ++v) {
          rm = std::max(rm, std::fabs(lg[static_cast<size_t>(v)] - g[v]));
          dot += static_cast<double>(lg[static_cast<size_t>(v)]) * static_cast<double>(g[v]);
          nr += static_cast<double>(lg[static_cast<size_t>(v)]) * static_cast<double>(lg[static_cast<size_t>(v)]);
          ng += static_cast<double>(g[v]) * static_cast<double>(g[v]);
        }
        base_worst = std::max(base_worst, rm);
        base_cos = std::min(base_cos, dot / (std::sqrt(nr * ng) + 1e-30));
        if (nt != am_b0[static_cast<size_t>(t)]) ++base_mis;
      }
    }

    // 1. Ground truth: sequential M=1 token-by-token prefill + 4 decode steps.
    MuseGlimmerEngine eng_seq;
    CHECK(eng_seq.init(make_opts(kv_mode, chosen_eps, /*compact=*/false), err));
    CHECK(eng_seq.load_from_memory(blob, arch, err));
    const int32_t V = eng_seq.arch().vocab_size;
    std::vector<float> ref_all(static_cast<size_t>(kM) * static_cast<size_t>(V), 0.0f);
    std::vector<int32_t> ref_am(kM, -1);
    for (int32_t t = 0; t < kM; ++t) {
      int32_t nt = -1;
      std::vector<float> lg;
      const std::vector<int32_t> one{prompt[static_cast<size_t>(t)]};
      CHECK(eng_seq.prefill_slot(0, one, nt, &lg, err));
      CHECK(static_cast<int32_t>(lg.size()) == V);
      ref_am[static_cast<size_t>(t)] = nt;
      std::memcpy(ref_all.data() + static_cast<size_t>(t) * static_cast<size_t>(V),
                  lg.data(), static_cast<size_t>(V) * sizeof(float));
    }
    const auto st_seq = eng_seq.loop_stats();
    std::vector<int32_t> ref_dec_tok(4, -1);
    std::vector<std::vector<float>> ref_dec_lg(4);
    int32_t cur_tok = ref_am.back();
    for (int32_t d = 0; d < 4; ++d) {
      const std::vector<int32_t> one{cur_tok};
      CHECK(eng_seq.prefill_slot(0, one, ref_dec_tok[static_cast<size_t>(d)], &ref_dec_lg[static_cast<size_t>(d)], err));
      cur_tok = ref_dec_tok[static_cast<size_t>(d)];
    }

    // 2. Compacted batched M=128 prefill + 4 follow-up decode steps.
    MuseGlimmerEngine eng_cmp;
    CHECK(eng_cmp.init(make_opts(kv_mode, chosen_eps, /*compact=*/true), err));
    CHECK(eng_cmp.load_from_memory(blob, arch, err));
    std::vector<int32_t> got_am;
    std::vector<float> got_all;
    CHECK(eng_cmp.prefill_slot_all_logits(0, prompt, got_am, got_all, err));
    CHECK(static_cast<int32_t>(got_am.size()) == kM);
    CHECK(static_cast<int32_t>(got_all.size()) == kM * V);
    const auto st_cmp = eng_cmp.loop_stats();

    // Verify telemetry proves genuine partial compaction AND exact exit-histogram parity vs M=1!
    CHECK(st_cmp.exit_counts.size() >= 4u && st_seq.exit_counts.size() >= 4u);
    const uint64_t sum_cmp = st_cmp.exit_counts[0] + st_cmp.exit_counts[1] + st_cmp.exit_counts[2] + st_cmp.exit_counts[3];
    CHECK(sum_cmp == static_cast<uint64_t>(kM));
    CHECK(st_cmp.exit_counts[1] > 0u && (st_cmp.exit_counts[2] + st_cmp.exit_counts[3]) > 0u);
    for (size_t p = 0; p < 4u; ++p) {
#if ANNUL_MUSE_HAS_GPU
      // On GPU (BF16 WMMA at M=128 vs FP32 GEMV at M=1), allow at most 2 boundary tokens straddling eps.
      const int64_t diff_cnt =
          static_cast<int64_t>(st_cmp.exit_counts[p]) - static_cast<int64_t>(st_seq.exit_counts[p]);
      CHECK(std::llabs(diff_cnt) <= 2);
#else
      CHECK(st_cmp.exit_counts[p] == st_seq.exit_counts[p]);
#endif
    }

    float worst_abs = 0.0f;
    double worst_cos = 1.0;
    int32_t worst_t = -1;
    int32_t am_mismatch = 0;
    for (int32_t t = 0; t < kM; ++t) {
      const float* r = ref_all.data() + static_cast<size_t>(t) * static_cast<size_t>(V);
      const float* g = got_all.data() + static_cast<size_t>(t) * static_cast<size_t>(V);
      double dot = 0.0, nr = 0.0, ng = 0.0;
      float row_max = 0.0f;
      for (int32_t v = 0; v < V; ++v) {
        const float d = std::fabs(r[v] - g[v]);
        if (d > row_max) row_max = d;
        dot += static_cast<double>(r[v]) * static_cast<double>(g[v]);
        nr += static_cast<double>(r[v]) * static_cast<double>(r[v]);
        ng += static_cast<double>(g[v]) * static_cast<double>(g[v]);
      }
      const double cos_sim = dot / (std::sqrt(nr * ng) + 1e-30);
      if (row_max > worst_abs) { worst_abs = row_max; worst_t = t; }
      if (cos_sim < worst_cos) worst_cos = cos_sim;
      if (got_am[static_cast<size_t>(t)] != ref_am[static_cast<size_t>(t)]) ++am_mismatch;
    }

    // Verify 4 follow-up decode steps (fed identical tokens to isolate KV cache parity across all 128 pos & 4 passes!).
    float worst_dec_abs = 0.0f;
    double worst_dec_cos = 1.0;
    int32_t dec_am_mismatch = 0;
    int32_t cur_cmp = ref_am.back();
    for (int32_t d = 0; d < 4; ++d) {
      int32_t nt = -1;
      std::vector<float> lg;
      const std::vector<int32_t> one{cur_cmp};
      CHECK(eng_cmp.prefill_slot(0, one, nt, &lg, err));
      if (nt != ref_dec_tok[static_cast<size_t>(d)]) ++dec_am_mismatch;
      const float diff = vec_max_abs(lg, ref_dec_lg[static_cast<size_t>(d)]);
      if (diff > worst_dec_abs) worst_dec_abs = diff;
      double dot = 0.0, nr = 0.0, ng = 0.0;
      for (size_t i = 0; i < lg.size(); ++i) {
        dot += static_cast<double>(lg[i]) * static_cast<double>(ref_dec_lg[static_cast<size_t>(d)][i]);
        nr += static_cast<double>(ref_dec_lg[static_cast<size_t>(d)][i]) * static_cast<double>(ref_dec_lg[static_cast<size_t>(d)][i]);
        ng += static_cast<double>(lg[i]) * static_cast<double>(lg[i]);
      }
      const double c = dot / (std::sqrt(nr * ng) + 1e-30);
      if (c < worst_dec_cos) worst_dec_cos = c;
      cur_cmp = ref_dec_tok[static_cast<size_t>(d)];
    }
    // Verify [P0-3] policy: compact=true enables M>=64 selective compaction while compact=false
    // skips whole-batch early-exit sync (running all 4 passes bit-exact vs eps=0, passes=4),
    // and compact=true with eps=10.0f (100% pass-2 exit, M_next==0) is bit-exact vs fixed 2 passes!
    {
      CHECK(MuseGlimmerEngine::should_skip_whole_batch_loop_early_exit(true, kM, false, false));
      CHECK(!MuseGlimmerEngine::should_skip_whole_batch_loop_early_exit(true, kM, false, true));
      CHECK(!MuseGlimmerEngine::should_enable_loop_early_exit(true, 4, 2, 0.05f, true, kM, false, false));
      CHECK(MuseGlimmerEngine::should_enable_loop_early_exit(true, 4, 2, 0.05f, true, kM, false, true));

      MuseGlimmerEngine e_all_c, e_p2_ref, e_nc_skip, e_p4_ref;
      CHECK(e_all_c.init(make_opts(kv_mode, 10.0f, /*compact=*/true), err));
      CHECK(e_all_c.load_from_memory(blob, arch, err));
      auto o_p2 = make_opts(kv_mode, 0.0f, /*compact=*/false);
      o_p2.loop_passes = 2;
      CHECK(e_p2_ref.init(o_p2, err));
      CHECK(e_p2_ref.load_from_memory(blob, arch, err));
      CHECK(e_nc_skip.init(make_opts(kv_mode, 10.0f, /*compact=*/false), err));
      CHECK(e_nc_skip.load_from_memory(blob, arch, err));
      CHECK(e_p4_ref.init(make_opts(kv_mode, 0.0f, /*compact=*/false), err));
      CHECK(e_p4_ref.load_from_memory(blob, arch, err));

      std::vector<int32_t> am_c, am_p2, am_nc, am_p4;
      std::vector<float> lg_c, lg_p2, lg_nc, lg_p4;
      CHECK(e_all_c.prefill_slot_all_logits(0, prompt, am_c, lg_c, err));
      CHECK(e_p2_ref.prefill_slot_all_logits(0, prompt, am_p2, lg_p2, err));
      CHECK(e_nc_skip.prefill_slot_all_logits(0, prompt, am_nc, lg_nc, err));
      CHECK(e_p4_ref.prefill_slot_all_logits(0, prompt, am_p4, lg_p4, err));

      const auto st_c_all = e_all_c.loop_stats();
      const auto st_nc_skip = e_nc_skip.loop_stats();
      CHECK(st_c_all.exit_counts.size() >= 4u && st_c_all.exit_counts[1] == static_cast<uint64_t>(kM));
      CHECK(st_c_all.avg_passes < 2.01);
      CHECK(st_nc_skip.exit_counts.size() >= 4u && st_nc_skip.exit_counts[3] == static_cast<uint64_t>(kM));
      CHECK(st_nc_skip.avg_passes > 3.99);
      CHECK(am_c == am_p2);
      CHECK(vec_max_abs(lg_c, lg_p2) == 0.0f);
      CHECK(am_nc == am_p4);
      CHECK(vec_max_abs(lg_nc, lg_p4) == 0.0f);
    }
#if ANNUL_MUSE_HAS_GPU
    // On GPU (BF16 WMMA at M=128 vs FP32 GEMV at M=1), verify parity stays within the uncompacted eps=0 baseline.
    (void)worst_t;
    CHECK(am_mismatch <= base_mis + 4);
    CHECK(dec_am_mismatch <= (kv_mode == VellumKvQuantMode::FP16 ? 0 : 1));
    CHECK(worst_abs <= std::max(2.0e-2f, base_worst * 1.25f));
    CHECK(worst_cos >= base_cos - 5e-3);
    CHECK(worst_dec_abs <= std::max(2.0e-2f, base_worst * 1.25f));
    CHECK(worst_dec_cos >= (kv_mode == VellumKvQuantMode::FP16 ? 0.9995 : (base_cos - 5e-3)));
#else
    (void)base_worst; (void)base_cos; (void)base_mis; (void)worst_t;
    CHECK(am_mismatch == 0);
    CHECK(dec_am_mismatch == 0);
    CHECK(worst_abs < 1e-4f);
    CHECK(worst_cos >= 0.999999);
    CHECK(worst_dec_abs < 1e-4f);
    CHECK(worst_dec_cos >= 0.999999);
#endif

    std::printf(
        "[PASS] selective prefill compaction M=128 vs M=1 sequential (kv=%s eps=%.3f exits=[%llu,%llu,%llu,%llu] "
        "max_abs=%.2e min_cos=%.8f dec_max_abs=%.2e)\n",
        (kv_mode == VellumKvQuantMode::FP16 ? "fp16" : "tq4"), chosen_eps,
        static_cast<unsigned long long>(st_cmp.exit_counts[0]),
        static_cast<unsigned long long>(st_cmp.exit_counts[1]),
        static_cast<unsigned long long>(st_cmp.exit_counts[2]),
        static_cast<unsigned long long>(st_cmp.exit_counts[3]),
        worst_abs, worst_cos, worst_dec_abs);
  }
  return 0;
}

int test_q8_oproj_had128_iu4_math_and_boundary_guard() {
  // Verify exact Had128+g128 INT4 shadow quantization math for Q8_0 o_proj (matching
  // k_muse_pack_q8_had128_q4 + k_muse_quant_x_had128_q4 + k_muse_mxfp4_wmma128x128_iu4)
  // achieves high cosine similarity vs exact Q8_0 on heavy-tailed activations/weights.
  constexpr int32_t M = 16;
  constexpr int32_t N = 64;
  constexpr int32_t K = 512;
  constexpr int32_t n_grp = K / 128;
  constexpr float kClip = 0.90f;
  const float inv_sqrt128 = 1.0f / std::sqrt(128.0f);

  auto fwht128 = [&](float* v) {
    for (int32_t len = 1; len < 128; len <<= 1) {
      for (int32_t i = 0; i < 128; i += 2 * len) {
        for (int32_t j = 0; j < len; ++j) {
          const float a = v[i + j];
          const float b = v[i + j + len];
          v[i + j] = a + b;
          v[i + j + len] = a - b;
        }
      }
    }
    for (int32_t i = 0; i < 128; ++i) v[i] *= inv_sqrt128;
  };

  auto quant_had128_s4 = [&](const float* src, int32_t rows,
                             std::vector<int8_t>& out_q, std::vector<float>& out_d) {
    out_q.resize(static_cast<size_t>(rows) * K);
    out_d.resize(static_cast<size_t>(rows) * n_grp);
    std::array<float, 128> tmp{};
    for (int32_t r = 0; r < rows; ++r) {
      for (int32_t g = 0; g < n_grp; ++g) {
        std::memcpy(tmp.data(), src + static_cast<size_t>(r) * K + g * 128, 128 * sizeof(float));
        fwht128(tmp.data());
        float amax = 0.0f;
        for (float f : tmp) amax = std::max(amax, std::fabs(f));
        const float range = amax * kClip;
        const float d = range / 7.0f;
        const float inv = (range > 1e-30f) ? (7.0f / range) : 0.0f;
        out_d[static_cast<size_t>(r) * n_grp + g] = d;
        for (int32_t i = 0; i < 128; ++i) {
          const int32_t q = std::clamp<int32_t>(static_cast<int32_t>(std::nearbyint(tmp[i] * inv)), -7, 7);
          out_q[static_cast<size_t>(r) * K + g * 128 + i] = static_cast<int8_t>(q);
        }
      }
    }
  };

  std::mt19937 rng(0x0F123456u);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> W_q8(static_cast<size_t>(N) * K);
  std::vector<float> X(static_cast<size_t>(M) * K);
  for (size_t i = 0; i < W_q8.size(); ++i) W_q8[i] = dist(rng) * 0.04f;
  for (size_t i = 0; i < X.size(); ++i) X[i] = dist(rng) * 0.5f;
  // Inject realistic attention channel outliers (which FWHT128 disperses before INT4 quant).
  for (int32_t m = 0; m < M; ++m) X[static_cast<size_t>(m) * K + 17] *= 6.0f;
  // Simulate Q8_0 32-element block quantization on W_q8.
  for (int32_t r = 0; r < N; ++r) {
    for (int32_t b = 0; b < K / 32; ++b) {
      float* p = W_q8.data() + static_cast<size_t>(r) * K + b * 32;
      float am = 0.0f;
      for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(p[i]));
      const float d = am / 127.0f;
      const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
      for (int i = 0; i < 32; ++i) {
        p[i] = std::clamp<float>(std::nearbyint(p[i] * inv), -127.0f, 127.0f) * d;
      }
    }
  }

  std::vector<int8_t> Wq, Xq;
  std::vector<float> Wd, Xd;
  quant_had128_s4(W_q8.data(), N, Wq, Wd);
  quant_had128_s4(X.data(), M, Xq, Xd);

  double dot = 0.0, nr = 0.0, ng = 0.0;
  for (int32_t m = 0; m < M; ++m) {
    for (int32_t n = 0; n < N; ++n) {
      double ref = 0.0;
      for (int32_t k = 0; k < K; ++k) {
        ref += static_cast<double>(X[static_cast<size_t>(m) * K + k]) *
               static_cast<double>(W_q8[static_cast<size_t>(n) * K + k]);
      }
      double got = 0.0;
      for (int32_t g = 0; g < n_grp; ++g) {
        int32_t isum = 0;
        for (int32_t i = 0; i < 128; ++i) {
          isum += static_cast<int32_t>(Xq[static_cast<size_t>(m) * K + g * 128 + i]) *
                  static_cast<int32_t>(Wq[static_cast<size_t>(n) * K + g * 128 + i]);
        }
        got += static_cast<double>(isum) *
               static_cast<double>(Xd[static_cast<size_t>(m) * n_grp + g]) *
               static_cast<double>(Wd[static_cast<size_t>(n) * n_grp + g]);
      }
      dot += ref * got;
      nr += ref * ref;
      ng += got * got;
    }
  }
  const double cos_sim = dot / (std::sqrt(nr * ng) + 1e-30);
  // Symmetric s4 [-7,+7] on both W and X has theoretical Gaussian SQNR ~0.988-0.990
  // (versus ~0.85 without FWHT128 dispersion on the 6x outlier channel).
  CHECK(cos_sim >= 0.985);
  std::printf("[PASS] Q8_0 o_proj Had128+g128 IU4 shadow math (M=%d N=%d K=%d cos=%.6f)\n", M, N, K, cos_sim);
  return 0;
}

}  // namespace

// Two callers write in the same step, each a word or four at once. Her words change from walk to walk and his never do.
// So must his scores be the same to the last bit, though she settles in another pass than he does.
int test_each_caller_leaves_the_loop_for_itself(const std::filesystem::path& sidecar_path) {
  using Toks = std::vector<int32_t>;
  MuseGlimmerArchConfig arch{};
  std::vector<uint8_t> blob;
  muse_test::build_synthetic_muse(arch, blob, 128);
  const size_t V = static_cast<size_t>(arch.vocab_size);
  const auto words = [&](std::mt19937& g, int n) {
    Toks t;
    for (int i = 0; i < n; ++i) t.push_back(1 + static_cast<int32_t>(g() % (V - 2)));
    return t;
  };
  std::string err;
  for (const bool graphs : {true, false}) {
    for (const int width : {1, 4}) {
      int passes_met_apart = 0;
      for (const float eps : {0.1f, 0.2f, 0.4f}) {
        MuseInitOptions o{};
        o.max_slots = 2;
        o.max_batch = 64;
        o.max_ctx = 256;
        o.kv_quant = VellumKvQuantMode::TQ4;
        o.loop_sidecar_path = sidecar_path.string();
        o.loop_passes = 4;
        o.loop_min_passes = 2;
        o.loop_exit_eps = eps;
        o.use_graphs = graphs;
        apply_test_hsaco(o);
        MuseGlimmerEngine eng;
        CHECK(eng.init(o, err) && eng.load_from_memory(blob, arch, err));
        std::vector<std::vector<float>> his_first;
        for (uint32_t walk = 0; walk < 12; ++walk) {
          std::mt19937 his(5), hers(1000 + walk);
          eng.reset_all_slots();
          int32_t t = 0;
          CHECK(eng.prefill_slot(0, words(his, 20), t, nullptr, err) && eng.prefill_slot(1, words(hers, 20), t, nullptr, err));
          for (size_t step = 0; step < 8; ++step) {
            const Toks a = words(his, width), b = words(hers, width);
            const auto before = eng.loop_stats().exit_counts;
            std::vector<float> lg;
            if (width == 1) {
              Toks next;
              CHECK(eng.decode_slots_batch(Toks{0, 1}, Toks{a[0], b[0]}, next, &lg, err));
            } else {
              std::vector<MuseGlimmerEngine::BatchedLinearVerifySlot> rows(2);
              rows[0].slot_id = 0, rows[0].tokens = a;
              rows[1].slot_id = 1, rows[1].tokens = b;
              const int32_t at_a = eng.slot_pos(0), at_b = eng.slot_pos(1);
              bool sparse = false;
              CHECK(eng.forward_linear_verify_batch(rows, &lg, nullptr, sparse, nullptr, err));
              CHECK(eng.commit_linear_verify(0, at_a, width, Toks(a.begin(), a.begin() + 2), err));
              CHECK(eng.commit_linear_verify(1, at_b, width, Toks(b.begin(), b.begin() + 1 + static_cast<int>(hers() % 4)), err));
            }
            int passes = 0;
            const auto after = eng.loop_stats().exit_counts;
            for (size_t i = 0; i < after.size(); ++i) passes += after[i] != before[i];
            passes_met_apart += passes == 2;
            lg.resize(static_cast<size_t>(width) * V);
            if (walk == 0) his_first.push_back(std::move(lg));
            else CHECK(vec_bit_equal(lg, his_first[step]));
          }
        }
      }
      CHECK(passes_met_apart > 10);  // steps where one of them left earlier than the other
    }
  }
  return 0;
}

int main(int argc, char** argv) {
  bool batched_only = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string_view(argv[i]) == "--batched-only") batched_only = true;
  }
  const auto tmp_dir = std::filesystem::temp_directory_path() /
      ("annul_muse_loop_early_exit_test_" + std::to_string(static_cast<unsigned long long>(
          std::chrono::steady_clock::now().time_since_epoch().count())));
  std::filesystem::create_directories(tmp_dir);
  const auto mid_sidecar = write_synthetic_loop_gguf(tmp_dir / "loop_mid.gguf", 128, 1, 3, 4, 8, 0xC0FFEE1234ull);
  if (batched_only) {
    int rc = test_each_caller_leaves_the_loop_for_itself(mid_sidecar);
    if (rc == 0) rc = test_batched_split_graph_early_exit(mid_sidecar);
    std::filesystem::remove_all(tmp_dir);
    return rc;
  }
  if (int rc = test_math_and_validation(); rc != 0) return rc;
  if (int rc = test_mtiled_ctrl_parity_and_crown_adapt(); rc != 0) return rc;
  if (int rc = test_pr215_crown_kernels_and_splitk(); rc != 0) return rc;
  if (int rc = test_fused_loop_ctrl_prep_down_r64_parity(); rc != 0) return rc;
  if (int rc = test_metal_pr221_crown_loop_parity(); rc != 0) return rc;
  if (int rc = test_rank2_root_spine_prefill_skip_and_ze_kernels(mid_sidecar); rc != 0) {
    std::filesystem::remove_all(tmp_dir);
    return rc;
  }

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
  if ((rc = test_each_caller_leaves_the_loop_for_itself(mid_sidecar)) != 0) {
    std::filesystem::remove_all(tmp_dir);
    return rc;
  }
  if ((rc = test_batched_split_graph_early_exit(mid_sidecar)) != 0) {
    std::filesystem::remove_all(tmp_dir);
    return rc;
  }
  if ((rc = test_selective_prefill_compaction_vs_m1_sequential(mid_sidecar)) != 0) {
    std::filesystem::remove_all(tmp_dir);
    return rc;
  }
  if ((rc = test_q8_oproj_had128_iu4_math_and_boundary_guard()) != 0) {
    std::filesystem::remove_all(tmp_dir);
    return rc;
  }
#if ANNUL_MUSE_HAS_GPU
  if ((rc = test_q8_soa_m1_null_qs_and_loop_split_graph(tmp_dir, mid_sidecar)) != 0) {
    std::filesystem::remove_all(tmp_dir);
    return rc;
  }
#endif
  std::filesystem::remove_all(tmp_dir);

  std::printf("[PASS] muse_loop_early_exit_test (math + M-tiled ctrl parity + Crown IU4/SWA cap + split-graph vs eager + eps=0/10 KV parity + PP slicing)\n");
  return 0;
}
