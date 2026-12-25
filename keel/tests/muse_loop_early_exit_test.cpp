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

}  // namespace

int main() {
  if (int rc = test_math_and_validation(); rc != 0) return rc;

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
  std::filesystem::remove_all(tmp_dir);

  std::printf("[PASS] muse_loop_early_exit_test (math + eps=0 exact + eps=10 Pass-2/3 KV parity FP16/TQ4 + tail loop + PP stage slicing + telemetry)\n");
  return 0;
}
