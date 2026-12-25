// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room unit tests for Muse SoloSpec-AR v2 (`solospec_ar_v1` wire contract,
// norm shift & epsilon law, tap/token/RoPE/shifted-ring KV alignment, AR tree
// schedules, ancestry bitmasks, Coupled Gumbel-Max invariance, V=16 early stop,
// and end-to-end 64/64 exact greedy & Coupled Gumbel-Max parity vs M=1 base).

#include "kps/keel/muse_solospec_ar.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace kps::keel;
using namespace kps::keel::solospec_ar;
using namespace kps::keel::muse_tree;

// Minimal GGUF v3 writer mirroring the exact solospec_ar.rs exporter wire layout.
struct TestGgufBuilder {
  std::vector<uint8_t> kv_buf;
  uint64_t n_kv = 0;
  struct Tens {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t dtype = 0;
    std::vector<uint8_t> bytes;
  };
  std::vector<Tens> tensors;

  static void push_bytes(std::vector<uint8_t>& b, const void* p, size_t n) {
    const auto* s = static_cast<const uint8_t*>(p);
    b.insert(b.end(), s, s + n);
  }
  template <typename T>
  static void push_val(std::vector<uint8_t>& b, T v) {
    push_bytes(b, &v, sizeof(T));
  }
  static void push_str(std::vector<uint8_t>& b, const std::string& s) {
    push_val<uint64_t>(b, static_cast<uint64_t>(s.size()));
    push_bytes(b, s.data(), s.size());
  }

  void add_str(const std::string& k, const std::string& v) {
    push_str(kv_buf, k);
    push_val<uint32_t>(kv_buf, 8u);
    push_str(kv_buf, v);
    ++n_kv;
  }
  void add_u32(const std::string& k, uint32_t v) {
    push_str(kv_buf, k);
    push_val<uint32_t>(kv_buf, 4u);
    push_val<uint32_t>(kv_buf, v);
    ++n_kv;
  }
  void add_f32(const std::string& k, float v) {
    push_str(kv_buf, k);
    push_val<uint32_t>(kv_buf, 6u);
    push_val<float>(kv_buf, v);
    ++n_kv;
  }
  void add_u32_array(const std::string& k, const std::vector<uint32_t>& vs) {
    push_str(kv_buf, k);
    push_val<uint32_t>(kv_buf, 9u);
    push_val<uint32_t>(kv_buf, 4u);
    push_val<uint64_t>(kv_buf, static_cast<uint64_t>(vs.size()));
    for (uint32_t v : vs) push_val<uint32_t>(kv_buf, v);
    ++n_kv;
  }
  void add_f32_tensor(const std::string& name, std::vector<uint64_t> ne, const std::vector<float>& vals) {
    std::vector<uint8_t> b(vals.size() * sizeof(float));
    std::memcpy(b.data(), vals.data(), b.size());
    tensors.push_back(Tens{name, std::move(ne), muse_exl3::kGgufTypeF32, std::move(b)});
  }
  void add_bf16_tensor(const std::string& name, std::vector<uint64_t> ne, const std::vector<float>& vals) {
    std::vector<uint8_t> b(vals.size() * sizeof(uint16_t));
    for (size_t i = 0; i < vals.size(); ++i) {
      const uint16_t u = f32_to_bf16_rn(vals[i]);
      std::memcpy(b.data() + i * 2u, &u, 2u);
    }
    tensors.push_back(Tens{name, std::move(ne), muse_exl3::kGgufTypeBF16, std::move(b)});
  }
  void add_i32_tensor(const std::string& name, std::vector<uint64_t> ne, const std::vector<int32_t>& vals) {
    std::vector<uint8_t> b(vals.size() * sizeof(int32_t));
    std::memcpy(b.data(), vals.data(), b.size());
    tensors.push_back(Tens{name, std::move(ne), muse_exl3::kGgufTypeI32, std::move(b)});
  }
  void add_ftq2_tensor(const std::string& name, uint32_t rows, uint32_t cols) {
    muse_fitq2::Fitq2TensorHeader hdr{};
    std::memcpy(hdr.magic, "FTQ2", 4u);
    hdr.code_id = 2u;
    hdr.kS = muse_fitq2::expected_ks(2u);
    hdr.L = muse_fitq2::expected_L(2u);
    hdr.flags = muse_fitq2::kFitq2FlagHasSuhHad128;
    hdr.rows = rows;
    hdr.cols = cols;
    hdr.tile_words = muse_fitq2::expected_tile_words(2u);
    hdr.unit_f32 = muse_fitq2::kUnitT3;
    hdr.centre_f32 = muse_fitq2::kSyAvCentre;
    const size_t tiles_b = (static_cast<size_t>(rows >> 4) * (cols >> 4)) * hdr.tile_words * 4u;
    const size_t sc_off = (sizeof(hdr) + tiles_b + 31u) & ~size_t{31u};
    const size_t sc_b = static_cast<size_t>(rows) * sizeof(float);
    const size_t suh_b = static_cast<size_t>(cols) >> 3;
    std::vector<uint8_t> b(sc_off + sc_b + suh_b, 0u);
    std::memcpy(b.data(), &hdr, sizeof(hdr));
    tensors.push_back(Tens{name, {b.size()}, muse_exl3::kGgufTypeI8, std::move(b)});
  }

  void write_to(const std::filesystem::path& path) const {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_val<uint32_t>(out, 3u);
    push_val<uint64_t>(out, static_cast<uint64_t>(tensors.size()));
    push_val<uint64_t>(out, n_kv);
    out.insert(out.end(), kv_buf.begin(), kv_buf.end());

    uint64_t rel = 0u;
    for (const auto& t : tensors) {
      push_str(out, t.name);
      push_val<uint32_t>(out, static_cast<uint32_t>(t.ne.size()));
      for (uint64_t d : t.ne) push_val<uint64_t>(out, d);
      push_val<uint32_t>(out, t.dtype);
      push_val<uint64_t>(out, rel);
      rel = (rel + t.bytes.size() + 31u) & ~uint64_t{31u};
    }
    while ((out.size() & 31u) != 0u) out.push_back(0u);
    for (const auto& t : tensors) {
      out.insert(out.end(), t.bytes.begin(), t.bytes.end());
      while ((out.size() & 31u) != 0u) out.push_back(0u);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    assert(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    assert(ofs.good());
  }
};

std::vector<float> rand_vec(std::mt19937& rng, size_t n, float lo, float hi) {
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (float& x : v) x = dist(rng);
  return v;
}

MuseGlimmerArchConfig make_tiny_arch() {
  MuseGlimmerArchConfig arch{};
  arch.dim = 16;
  arch.intermediate_size = 32;
  arch.n_layers = 52;
  arch.n_heads = 4;
  arch.n_kv_heads = 2;
  arch.head_dim = 4;
  arch.vocab_size = 32;
  arch.sliding_window = 6;
  arch.rms_norm_eps = 1e-5f;
  arch.post_norm_eps = 1e-8f;
  arch.qk_scale_factor = 3.87f;
  arch.output_multiplier = 0.25f;
  arch.final_logit_softcapping = 20.0f;
  arch.default_rope_theta = 500000.0f;
  arch.eos_token_id = 30;
  arch.eot_token_id = 31;
  return arch;
}

SoloSpecArHostModel make_tiny_model(
    const MuseGlimmerArchConfig& arch,
    int32_t draft_vocab,
    bool zero_fc_in_up,
    uint32_t seed) {
  std::mt19937 rng(seed);
  SoloSpecArHostModel m{};
  auto& c = m.cfg;
  c.version = kSoloSpecArVersion;
  c.hidden_size = arch.dim;
  c.mlp_hidden = 16;
  c.num_attention_heads = arch.n_heads;
  c.num_key_value_heads = arch.n_kv_heads;
  c.head_dim = arch.head_dim;
  c.tap_layers = {20, 27, 34, 51};
  c.fusion_dim = 8;
  c.fc_in_dim = 10;
  c.init_layer = 50;
  c.rope_theta = 500000.0f;
  c.swa_window = arch.sliding_window;
  c.qk_scale_factor = arch.qk_scale_factor;
  c.rms_norm_eps = arch.rms_norm_eps;
  c.post_norm_eps = arch.post_norm_eps;
  c.output_multiplier = arch.output_multiplier;
  c.final_logit_softcapping = arch.final_logit_softcapping;
  c.draft_vocab_size = draft_vocab;

  const size_t D = static_cast<size_t>(c.hidden_size);
  m.fuser_tap_norm = rand_vec(rng, static_cast<size_t>(c.num_taps()) * D, -0.2f, 0.2f);
  m.fuser_down = rand_vec(rng, static_cast<size_t>(c.fusion_dim) * c.fuser_in_dim(), -0.15f, 0.15f);
  m.fuser_up = rand_vec(rng, D * c.fusion_dim, -0.15f, 0.15f);
  m.fc_in_hnorm_0 = rand_vec(rng, D, -0.2f, 0.2f);
  m.fc_in_hnorm_ar = rand_vec(rng, D, 0.3f, 0.6f);  // Intentionally distinct from hnorm_0!
  m.fc_in_enorm = rand_vec(rng, D, -0.2f, 0.2f);
  m.fc_in_down = rand_vec(rng, static_cast<size_t>(c.fc_in_dim) * c.fc_in_width(), -0.15f, 0.15f);
  m.fc_in_up = zero_fc_in_up ? std::vector<float>(D * c.fc_in_dim, 0.0f)
                             : rand_vec(rng, D * c.fc_in_dim, -0.15f, 0.15f);
  m.blk_input_ln = rand_vec(rng, D, -0.2f, 0.2f);
  m.blk_post_attn_ln = rand_vec(rng, D, -0.2f, 0.2f);
  m.blk_pre_ffn_ln = rand_vec(rng, D, -0.2f, 0.2f);
  m.blk_post_ffn_ln = rand_vec(rng, D, -0.2f, 0.2f);
  m.blk_qkvg = rand_vec(rng, static_cast<size_t>(c.qkvg_dim()) * D, -0.2f, 0.2f);
  m.blk_o = rand_vec(rng, D * c.q_dim(), -0.2f, 0.2f);
  m.blk_mlp_gate = rand_vec(rng, static_cast<size_t>(c.mlp_hidden) * D, -0.2f, 0.2f);
  m.blk_mlp_up = rand_vec(rng, static_cast<size_t>(c.mlp_hidden) * D, -0.2f, 0.2f);
  m.blk_mlp_down = rand_vec(rng, D * c.mlp_hidden, -0.2f, 0.2f);
  // UNSHIFTED final_norm around 1.0 (NOT centered around 0.0!).
  m.final_norm = rand_vec(rng, D, 0.7f, 1.3f);
  if (draft_vocab > 0) {
    m.d2t.resize(static_cast<size_t>(draft_vocab));
    for (int32_t i = 0; i < draft_vocab; ++i) m.d2t[static_cast<size_t>(i)] = (i * 2 + 1) % arch.vocab_size;
    m.draft_head = rand_vec(rng, static_cast<size_t>(draft_vocab) * D, -0.3f, 0.3f);
  }
  return m;
}

void write_model_gguf(const SoloSpecArHostModel& m, const std::filesystem::path& path, bool use_ftq2_blk = false) {
  const auto& c = m.cfg;
  TestGgufBuilder b;
  b.add_str(std::string(kKvArch), std::string(kSoloSpecArArch));
  b.add_u32(std::string(kKvVersion), kSoloSpecArVersion);
  std::vector<uint32_t> taps;
  for (int32_t l : c.tap_layers) taps.push_back(static_cast<uint32_t>(l));
  b.add_u32_array(std::string(kKvTapLayers), taps);
  b.add_u32(std::string(kKvFusionDim), static_cast<uint32_t>(c.fusion_dim));
  b.add_u32(std::string(kKvFcInDim), static_cast<uint32_t>(c.fc_in_dim));
  b.add_u32(std::string(kKvMlpHidden), static_cast<uint32_t>(c.mlp_hidden));
  b.add_u32(std::string(kKvInitLayer), static_cast<uint32_t>(c.init_layer));
  b.add_f32(std::string(kKvRopeTheta), c.rope_theta);
  b.add_u32(std::string(kKvSwaWindow), static_cast<uint32_t>(c.swa_window));
  b.add_f32(std::string(kKvQkScale), c.qk_scale_factor);
  b.add_f32(std::string(kKvRmsNormEps), c.rms_norm_eps);
  b.add_f32(std::string(kKvPostNormEps), c.post_norm_eps);
  b.add_u32(std::string(kKvDraftVocab), static_cast<uint32_t>(c.draft_vocab_size));
  b.add_u32(std::string(kKvNumHeads), static_cast<uint32_t>(c.num_attention_heads));
  b.add_u32(std::string(kKvNumKvHeads), static_cast<uint32_t>(c.num_key_value_heads));
  b.add_u32(std::string(kKvHeadDim), static_cast<uint32_t>(c.head_dim));
  b.add_f32(std::string(kKvOutputMult), c.output_multiplier);
  b.add_f32(std::string(kKvSoftcap), c.final_logit_softcapping);

  const uint64_t D = static_cast<uint64_t>(c.hidden_size);
  const uint64_t qd = static_cast<uint64_t>(c.q_dim());
  const uint64_t kvd = static_cast<uint64_t>(c.kv_dim());
  const uint64_t hs = static_cast<uint64_t>(c.mlp_hidden);

  b.add_f32_tensor(std::string(kTFuserTapNorm), {D, static_cast<uint64_t>(c.num_taps())}, m.fuser_tap_norm);
  b.add_f32_tensor(std::string(kTFcInHnorm0), {D}, m.fc_in_hnorm_0);
  b.add_f32_tensor(std::string(kTFcInHnormAr), {D}, m.fc_in_hnorm_ar);
  b.add_f32_tensor(std::string(kTFcInEnorm), {D}, m.fc_in_enorm);
  b.add_f32_tensor(std::string(kTBlkInputLn), {D}, m.blk_input_ln);
  b.add_f32_tensor(std::string(kTBlkPostAttnLn), {D}, m.blk_post_attn_ln);
  b.add_f32_tensor(std::string(kTBlkPreFfnLn), {D}, m.blk_pre_ffn_ln);
  b.add_f32_tensor(std::string(kTBlkPostFfnLn), {D}, m.blk_post_ffn_ln);
  b.add_f32_tensor(std::string(kTFinalNorm), {D}, m.final_norm);

  b.add_bf16_tensor(std::string(kTFuserDown), {static_cast<uint64_t>(c.fuser_in_dim()), static_cast<uint64_t>(c.fusion_dim)}, m.fuser_down);
  b.add_bf16_tensor(std::string(kTFuserUp), {static_cast<uint64_t>(c.fusion_dim), D}, m.fuser_up);
  b.add_bf16_tensor(std::string(kTFcInDown), {static_cast<uint64_t>(c.fc_in_width()), static_cast<uint64_t>(c.fc_in_dim)}, m.fc_in_down);
  b.add_bf16_tensor(std::string(kTFcInUp), {static_cast<uint64_t>(c.fc_in_dim), D}, m.fc_in_up);

  if (use_ftq2_blk) {
    b.add_ftq2_tensor(std::string(kTBlkQ), static_cast<uint32_t>(qd), 128u);
    b.add_ftq2_tensor(std::string(kTBlkGate), static_cast<uint32_t>(qd), 128u);
    b.add_ftq2_tensor(std::string(kTBlkK), static_cast<uint32_t>(kvd), 128u);
    b.add_ftq2_tensor(std::string(kTBlkV), static_cast<uint32_t>(kvd), 128u);
    b.add_ftq2_tensor(std::string(kTBlkO), 128u, static_cast<uint32_t>(qd));
    b.add_ftq2_tensor(std::string(kTBlkMlpGate), static_cast<uint32_t>(hs), 128u);
    b.add_ftq2_tensor(std::string(kTBlkMlpUp), static_cast<uint32_t>(hs), 128u);
    b.add_ftq2_tensor(std::string(kTBlkMlpDown), 128u, static_cast<uint32_t>(hs));
  } else {
    const auto q_end = static_cast<ptrdiff_t>(qd * D);
    const auto g_end = q_end + static_cast<ptrdiff_t>(qd * D);
    const auto k_end = g_end + static_cast<ptrdiff_t>(kvd * D);
    b.add_bf16_tensor(std::string(kTBlkQ), {D, qd}, {m.blk_qkvg.begin(), m.blk_qkvg.begin() + q_end});
    b.add_bf16_tensor(std::string(kTBlkGate), {D, qd}, {m.blk_qkvg.begin() + q_end, m.blk_qkvg.begin() + g_end});
    b.add_bf16_tensor(std::string(kTBlkK), {D, kvd}, {m.blk_qkvg.begin() + g_end, m.blk_qkvg.begin() + k_end});
    b.add_bf16_tensor(std::string(kTBlkV), {D, kvd}, {m.blk_qkvg.begin() + k_end, m.blk_qkvg.end()});
    b.add_bf16_tensor(std::string(kTBlkO), {qd, D}, m.blk_o);
    b.add_bf16_tensor(std::string(kTBlkMlpGate), {D, hs}, m.blk_mlp_gate);
    b.add_bf16_tensor(std::string(kTBlkMlpUp), {D, hs}, m.blk_mlp_up);
    b.add_bf16_tensor(std::string(kTBlkMlpDown), {hs, D}, m.blk_mlp_down);
  }
  if (c.draft_vocab_size > 0) {
    b.add_i32_tensor(std::string(kTDraftHeadD2t), {static_cast<uint64_t>(c.draft_vocab_size)}, m.d2t);
    b.add_bf16_tensor(std::string(kTDraftHeadW), {D, static_cast<uint64_t>(c.draft_vocab_size)}, m.draft_head);
  }
  b.write_to(path);
}

void test_gguf_wire_contract() {
  const auto tmp = std::filesystem::temp_directory_path() / "annul_ssar_test_v1.gguf";
  const auto tmp0 = std::filesystem::temp_directory_path() / "annul_ssar_test_vd0.gguf";
  const auto tmp_fq = std::filesystem::temp_directory_path() / "annul_ssar_test_ftq2.gguf";
  const auto arch = make_tiny_arch();
  const auto m = make_tiny_model(arch, 12, false, 101u);
  write_model_gguf(m, tmp);

  SoloSpecArHostModel loaded{};
  std::string err;
  assert(load_solospec_ar_host_gguf(tmp.string(), arch, loaded, err));
  assert(loaded.cfg.version == 1u);
  assert(loaded.cfg.tap_layers == (std::vector<int32_t>{20, 27, 34, 51}));
  assert(loaded.cfg.init_layer == 50);
  assert(std::fabs(loaded.cfg.rope_theta - 500000.0f) < 1e-3f);
  assert(std::fabs(loaded.cfg.qk_scale_factor - 3.87f) < 1e-5f);
  assert(std::fabs(loaded.cfg.rms_norm_eps - 1e-5f) < 1e-9f);
  assert(std::fabs(loaded.cfg.post_norm_eps - 1e-8f) < 1e-12f);
  assert(loaded.d2t == m.d2t);
  // Norms must load verbatim (no 1.0 subtraction!).
  for (size_t i = 0; i < m.final_norm.size(); ++i) {
    assert(loaded.final_norm[i] == m.final_norm[i]);
    assert(loaded.blk_input_ln[i] == m.blk_input_ln[i]);
  }
  // BF16 weights match round-trip bf16_to_f32(f32_to_bf16_rn(x)).
  for (size_t i = 0; i < m.blk_qkvg.size(); ++i) {
    assert(loaded.blk_qkvg[i] == bf16_to_f32(f32_to_bf16_rn(m.blk_qkvg[i])));
  }

  // draft_vocab_size == 0 fallback GGUF loads cleanly without d2t/draft_head.
  const auto m0 = make_tiny_model(arch, 0, false, 102u);
  write_model_gguf(m0, tmp0);
  SoloSpecArHostModel loaded0{};
  assert(load_solospec_ar_host_gguf(tmp0.string(), arch, loaded0, err));
  assert(loaded0.cfg.draft_vocab_size == 0 && loaded0.d2t.empty() && loaded0.draft_head.empty());

  // FTQ2-t3 quantized view validation (header parsed cleanly without CPU decode).
  auto arch_fq = arch;
  arch_fq.dim = 128;
  arch_fq.n_heads = 8;
  arch_fq.n_kv_heads = 1;
  arch_fq.head_dim = 16;
  auto m_fq = make_tiny_model(arch_fq, 12, false, 103u);
  m_fq.cfg.mlp_hidden = 128;
  write_model_gguf(m_fq, tmp_fq, true);
  {
    muse_exl3::MixAGgufFile gf;
    assert(gf.open(tmp_fq.string(), err));
    SoloSpecArGgufViews views{};
    if (!parse_solospec_ar_gguf_views(gf, arch_fq, views, err)) {
      std::fprintf(stderr, "FTQ2 parse err: %s\n", err.c_str());
      assert(false);
    }
    assert(views.blk_q.is_fitq2 && views.blk_mlp_gate.is_fitq2 && views.blk_mlp_down.is_fitq2);
  }

  // Out-of-range d2t, duplicate d2t, duplicate tap_layers, and out-of-range init_layer must be rejected.
  auto bad = m;
  bad.d2t[0] = arch.vocab_size;
  write_model_gguf(bad, tmp);
  assert(!load_solospec_ar_host_gguf(tmp.string(), arch, loaded, err));

  auto bad_dup_d2t = m;
  bad_dup_d2t.d2t[1] = bad_dup_d2t.d2t[0];
  write_model_gguf(bad_dup_d2t, tmp);
  assert(!load_solospec_ar_host_gguf(tmp.string(), arch, loaded, err));

  auto bad_dup_tap = m;
  bad_dup_tap.cfg.tap_layers = {20, 27, 27, 51};
  write_model_gguf(bad_dup_tap, tmp);
  assert(!load_solospec_ar_host_gguf(tmp.string(), arch, loaded, err));

  auto bad_init_layer = m;
  bad_init_layer.cfg.init_layer = arch.n_layers;
  write_model_gguf(bad_init_layer, tmp);
  assert(!load_solospec_ar_host_gguf(tmp.string(), arch, loaded, err));

  std::filesystem::remove(tmp);
  std::filesystem::remove(tmp0);
  std::filesystem::remove(tmp_fq);
  std::printf("[SoloSpecAR] PASS: GGUF wire contract (BF16, V_d=0, FTQ2-t3, d2t bounds)\n");
}

void test_norms_fc_in_and_d2t() {
  const auto arch = make_tiny_arch();
  const auto m = make_tiny_model(arch, 12, /*zero_fc_in_up=*/true, 202u);
  const int32_t D = m.cfg.hidden_size;
  std::mt19937 rng(203u);
  const auto h_ctx = rand_vec(rng, static_cast<size_t>(D), -1.0f, 1.0f);
  const auto raw_emb = rand_vec(rng, static_cast<size_t>(D), -1.0f, 1.0f);

  // W_up == 0 identity check + distinct hnorm_0 vs hnorm_ar!
  std::vector<float> hn0(D), hnar(D), en(D), r0_a(D), r0_b(D);
  ssar_rmsnorm(h_ctx.data(), m.fc_in_hnorm_0.data(), true, m.cfg.rms_norm_eps, 1, D, hn0.data());
  ssar_rmsnorm(h_ctx.data(), m.fc_in_hnorm_ar.data(), true, m.cfg.rms_norm_eps, 1, D, hnar.data());
  ssar_rmsnorm(raw_emb.data(), m.fc_in_enorm.data(), true, m.cfg.rms_norm_eps, 1, D, en.data());
  ssar_fc_in_fwd(m, h_ctx.data(), raw_emb.data(), true, 1, r0_a.data());
  ssar_fc_in_fwd(m, h_ctx.data(), raw_emb.data(), false, 1, r0_b.data());
  float diff_0_ar = 0.0f;
  for (int32_t c = 0; c < D; ++c) {
    assert(std::fabs(r0_a[c] - (hn0[c] + en[c])) < 1e-5f);
    assert(std::fabs(r0_b[c] - (hnar[c] + en[c])) < 1e-5f);
    diff_0_ar += std::fabs(r0_a[c] - r0_b[c]);
  }
  assert(diff_0_ar > 0.1f);

  // Unshifted final_norm check: MUST match centered=false, NOT centered=true!
  std::vector<float> logits(static_cast<size_t>(m.cfg.draft_vocab_size));
  ssar_draft_logits_fwd_host(m, h_ctx.data(), 1, logits.data());
  std::vector<float> h_unsh(D), h_cent(D), exp_unsh(logits.size()), exp_cent(logits.size());
  ssar_rmsnorm(h_ctx.data(), m.final_norm.data(), false, m.cfg.rms_norm_eps, 1, D, h_unsh.data());
  ssar_rmsnorm(h_ctx.data(), m.final_norm.data(), true, m.cfg.rms_norm_eps, 1, D, h_cent.data());
  ssar_linear_t(h_unsh.data(), m.draft_head.data(), 1, D, m.cfg.draft_vocab_size, false, exp_unsh.data());
  ssar_linear_t(h_cent.data(), m.draft_head.data(), 1, D, m.cfg.draft_vocab_size, false, exp_cent.data());
  float max_err_unsh = 0.0f, max_err_cent = 0.0f;
  for (size_t i = 0; i < logits.size(); ++i) {
    const float zu = m.cfg.final_logit_softcapping * std::tanh(exp_unsh[i] * m.cfg.output_multiplier / m.cfg.final_logit_softcapping);
    const float zc = m.cfg.final_logit_softcapping * std::tanh(exp_cent[i] * m.cfg.output_multiplier / m.cfg.final_logit_softcapping);
    max_err_unsh = std::max(max_err_unsh, std::fabs(logits[i] - zu));
    max_err_cent = std::max(max_err_cent, std::fabs(logits[i] - zc));
  }
  assert(max_err_unsh < 1e-5f);
  assert(max_err_cent > 0.05f);

  // Full-vocab log_softmax + d2t remap check (sum exp(log_q) == 1.0 over all V_d entries).
  std::vector<float> lq(logits.size());
  std::vector<int32_t> ids(logits.size());
  ssar_topk_d2t_host(logits.data(), m.d2t.data(), m.cfg.draft_vocab_size, m.cfg.draft_vocab_size, lq.data(), ids.data());
  double prob_sum = 0.0;
  for (size_t i = 0; i < lq.size(); ++i) {
    prob_sum += std::exp(static_cast<double>(lq[i]));
    assert(std::find(m.d2t.begin(), m.d2t.end(), ids[i]) != m.d2t.end());
    if (i > 0) assert(lq[i - 1] > lq[i] || (lq[i - 1] == lq[i] && ids[i - 1] < ids[i]));
  }
  assert(std::fabs(prob_sum - 1.0) < 1e-5);
  std::printf("[SoloSpecAR] PASS: fc_in W_up=0 identity, hnorm_0 vs hnorm_ar, unshifted final_norm, d2t log_q\n");
}

void test_prefix_kv_alignment_and_swa_window() {
  const auto arch = make_tiny_arch();
  const auto m = make_tiny_model(arch, 12, false, 303u);
  const int32_t D = m.cfg.hidden_size;
  const int32_t f_in = m.cfg.fuser_in_dim();
  std::mt19937 rng(304u);

  const int32_t L = 9;  // > swa_window=6 so ring wrapping & cutoff are exercised!
  const auto taps = rand_vec(rng, static_cast<size_t>(L) * f_in, -1.0f, 1.0f);
  const auto embs = rand_vec(rng, static_cast<size_t>(arch.vocab_size) * D, -1.0f, 1.0f);
  std::vector<int32_t> ids = {2, 5, 7, 1, 9, 11, 3, 4, 8, 13};

  // Shifted ring (q >= 1 lives at ring slot q - 1; q=0 has no taps[-1]).
  HostKvRing kv_shifted, kv_poisoned_slot0;
  kv_shifted.init(m.cfg.swa_window + 4, m.cfg.kv_dim());
  kv_poisoned_slot0.init(m.cfg.swa_window + 4, m.cfg.kv_dim());
  // Poison all entries in kv_poisoned_slot0 to prove we never read uncommitted slots!
  std::fill(kv_poisoned_slot0.k.begin(), kv_poisoned_slot0.k.end(), 1e6f);
  std::fill(kv_poisoned_slot0.v.begin(), kv_poisoned_slot0.v.end(), -1e6f);

  for (int32_t q = 1; q < L; ++q) {
    ssar_prefix_commit_host(m, taps.data() + static_cast<size_t>(q - 1) * f_in,
                            embs.data() + static_cast<size_t>(ids[q]) * D, q, kv_shifted);
    ssar_prefix_commit_host(m, taps.data() + static_cast<size_t>(q - 1) * f_in,
                            embs.data() + static_cast<size_t>(ids[q]) * D, q, kv_poisoned_slot0);
  }
  // Draft d=0 at pos=L using taps[L-1], ids[L], RoPE(L), kv_base_pos = L-1.
  std::vector<float> h_ctx(D), r0(D), hd_a(D), hd_b(D);
  ssar_fuser_fwd(m, taps.data() + static_cast<size_t>(L - 1) * f_in, 1, h_ctx.data());
  ssar_fc_in_fwd(m, h_ctx.data(), embs.data() + static_cast<size_t>(ids[L]) * D, true, 1, r0.data());
  ssar_block_step_fwd_host(m, r0.data(), L, L - 1, L - 1, 1, 1ull, &L, kv_shifted, hd_a.data());
  ssar_block_step_fwd_host(m, r0.data(), L, L - 1, L - 1, 1, 1ull, &L, kv_poisoned_slot0, hd_b.data());
  for (int32_t c = 0; c < D; ++c) assert(std::fabs(hd_a[c] - hd_b[c]) < 1e-5f);

  // Confirm base_pos=1 (single prompt token, empty prefix) reads ZERO uninitialized KV slots.
  HostKvRing kv_single;
  kv_single.init(m.cfg.swa_window + 4, m.cfg.kv_dim());
  std::fill(kv_single.k.begin(), kv_single.k.end(), 1e6f);
  std::fill(kv_single.v.begin(), kv_single.v.end(), -1e6f);
  const int32_t pos1 = 1;
  ssar_block_step_fwd_host(m, r0.data(), pos1, 0, 0, 1, 1ull, &pos1, kv_single, hd_b.data());
  for (int32_t c = 0; c < D; ++c) assert(std::isfinite(hd_b[c]) && std::fabs(hd_b[c]) < 1e4f);

  // Exact SWA-window boundary parity with solospec_ar.rs:
  // At rope_pos = L = 9 with swa_window = 6, visible shifted-ring slots must be
  // kp in [L - swa_window .. L - 2] = [3 .. 7] (q in [4 .. 8]) + current slot kp = 8 (q = 9),
  // totaling exactly 6 tokens. Mutating kp = 2 (q = 3, outside SWA-6) MUST NOT affect h_draft,
  // whereas mutating kp = 3 (q = 4, exact SWA-6 lower boundary) MUST change h_draft!
  HostKvRing kv_out_mut = kv_shifted;
  for (int32_t c = 0; c < m.cfg.kv_dim(); ++c) {
    kv_out_mut.k[static_cast<size_t>((2 % kv_out_mut.ring_cap) * m.cfg.kv_dim() + c)] += 777.0f;
    kv_out_mut.v[static_cast<size_t>((2 % kv_out_mut.ring_cap) * m.cfg.kv_dim() + c)] -= 777.0f;
  }
  ssar_block_step_fwd_host(m, r0.data(), L, L - 1, L - 1, 1, 1ull, &L, kv_out_mut, hd_b.data());
  for (int32_t c = 0; c < D; ++c) assert(std::fabs(hd_a[c] - hd_b[c]) < 1e-6f);

  HostKvRing kv_in_mut = kv_shifted;
  for (int32_t c = 0; c < m.cfg.kv_dim(); ++c) {
    kv_in_mut.v[static_cast<size_t>((3 % kv_in_mut.ring_cap) * m.cfg.kv_dim() + c)] += 25.0f;
  }
  ssar_block_step_fwd_host(m, r0.data(), L, L - 1, L - 1, 1, 1ull, &L, kv_in_mut, hd_b.data());
  float boundary_diff = 0.0f;
  for (int32_t c = 0; c < D; ++c) boundary_diff += std::fabs(hd_a[c] - hd_b[c]);
  assert(boundary_diff > 1e-3f);

  std::printf("[SoloSpecAR] PASS: tap/token/RoPE/shifted-ring KV alignment, SWA-6 exact boundary & zero uninit reads\n");
}

void test_schedules_expand_gumbel_and_early_stop() {
  // Exact schedules
  const auto s1 = plan_ar_tree_schedule(1, 32, 5);
  assert(s1.n_depths == 5 && s1.per_stream_nodes == 32);
  const int32_t exp_in1[5] = {1, 4, 8, 8, 6};
  const int32_t exp_ex1[5] = {4, 8, 8, 6, 5};
  for (int i = 0; i < 5; ++i) assert(s1.input_width[i] == exp_in1[i] && s1.expand_count[i] == exp_ex1[i]);

  const auto s4 = plan_ar_tree_schedule(4, 8, 4);
  assert(s4.n_depths == 4 && s4.per_stream_nodes == 8);
  for (int i = 0; i < 4; ++i) assert(s4.input_width[i] * 4 == (i == 0 ? 4 : 8));

  const auto s2 = plan_ar_tree_schedule(2, 16, 5);
  assert(s2.per_stream_nodes == 16);
  const auto s64 = plan_ar_tree_schedule(1, 64, 5);
  assert(s64.per_stream_nodes == 64);

  // Full C=1 V=32 expansion + ancestry mask + parent h_draft gather + MuseTreeVerifyPlanDev check
  constexpr int32_t D = 8;
  constexpr int32_t K = 8;
  auto run_expand = [&](bool coupled, uint64_t seed, float early_thresh, bool flat_low_conf,
                        MuseArTreeStateDev& st_out, MuseTreeVerifyPlanDev& vp_out, int32_t& early_flag) {
    st_out = MuseArTreeStateDev{};
    vp_out = MuseTreeVerifyPlanDev{};
    early_flag = 0;
    std::vector<float> h_buf(static_cast<size_t>(16 * D), 0.0f), next_h(static_cast<size_t>(16 * D), 0.0f);
    std::vector<int32_t> tok_out(32, 0), rope_out(32, 0), kv_out(32, 0);
    std::vector<uint64_t> mask_out(32, 0ull);
    std::vector<int32_t> next_tok(16, 0), next_rope(16, 0), next_kv(16, 0);
    std::vector<uint64_t> next_mask(16, 0ull);

    for (int32_t d = 0; d < s1.n_depths; ++d) {
      const int32_t m_in = s1.input_width[d];
      std::vector<float> lq(static_cast<size_t>(m_in * K));
      std::vector<int32_t> ids(static_cast<size_t>(m_in * K));
      for (int32_t ps = 0; ps < m_in; ++ps) {
        for (int32_t c = 0; c < D; ++c) h_buf[static_cast<size_t>(ps * D + c)] = static_cast<float>(d * 100 + ps * 10 + c);
        for (int32_t k = 0; k < K; ++k) {
          ids[static_cast<size_t>(ps * K + k)] = (d * 17 + ps * 3 + k) % 100;
          lq[static_cast<size_t>(ps * K + k)] = flat_low_conf ? -2.0794415f : (-0.1f - 0.6f * k);
        }
      }
      MuseArTreeExpandArgs a{};
      a.anchor_tok = 5;
      a.base_pos = 12;
      a.kv_pos_bias = -1;
      a.depth = d;
      a.in_row_off = 0;
      a.m_in = m_in;
      a.k_top = K;
      a.next_row_off = 0;
      a.n_expand = s1.expand_count[d];
      a.max_nodes = 32;
      a.slot_rows = 32;
      a.verify_row_off = 0;
      a.hidden_dim = D;
      a.vocab_size = 100;
      a.greedy = coupled ? 0 : 1;
      a.coupled_gumbel = coupled ? 1 : 0;
      a.early_stop_depth = (early_thresh > 0.0f) ? 2 : -1;
      a.write_verify_meta = (d + 1 == s1.n_depths) ? 1 : 0;
      a.temperature = 1.0f;
      a.edge_sigma = 1.0f;
      a.top_p = 1.0f;
      a.min_p = 0.0f;
      a.early_stop_thresh = early_thresh;
      a.gumbel_seed = seed;

      ssar_ar_expand_step_host(
          a, &st_out, lq.data(), ids.data(), h_buf.data(), next_h.data(),
          next_tok.data(), next_rope.data(), next_kv.data(), next_mask.data(),
          tok_out.data(), rope_out.data(), kv_out.data(), mask_out.data(), &vp_out, &early_flag);

      // Verify cooperative parent h_draft gather & shifted draft KV index on live steps.
      if (st_out.early_stopped == 0) {
        const int32_t cur_n_before = st_out.n_nodes - s1.expand_count[d];
        for (int32_t j = 0; j < s1.expand_count[d]; ++j) {
          const int32_t u = cur_n_before + j;
          assert(next_kv[j] == 12 - 1 + u);
          assert(next_rope[j] == 12 + d + 1);
          const int32_t pn = st_out.node_parent[u];
          assert(next_mask[j] == (st_out.node_mask[pn] | (1ull << static_cast<uint32_t>(u))));
          const float tag = next_h[static_cast<size_t>(j * D)];
          assert(static_cast<int32_t>(tag) / 100 == d);
        }
      }
    }
  };

  MuseArTreeStateDev st_g{}, st_c1{}, st_c2{}, st_es{};
  MuseTreeVerifyPlanDev vp_g{}, vp_c1{}, vp_c2{}, vp_es{};
  int32_t es_flag = 0;
  run_expand(false, 42ull, 0.08f, false, st_g, vp_g, es_flag);
  assert(es_flag == 0 && st_g.n_nodes == 32 && vp_g.n_nodes == 32);

  MuseTreePlan plan{};
  plan.n_nodes = vp_g.n_nodes;
  plan.base_pos = 12;
  for (int32_t u = 0; u < plan.n_nodes; ++u) {
    plan.token_ids[u] = vp_g.token_ids[u];
    plan.parent_idx[u] = vp_g.parent[u];
  }
  assert(plan.rebuild_metadata() && plan.validate());
  for (int32_t u = 0; u < plan.n_nodes; ++u) assert(plan.ancestry_mask[u] == st_g.node_mask[u]);

  // Coupled Gumbel-Max seed invariance & sensitivity.
  run_expand(true, 99ull, 0.0f, false, st_c1, vp_c1, es_flag);
  run_expand(true, 99ull, 0.0f, false, st_c2, vp_c2, es_flag);
  for (int32_t u = 0; u < 32; ++u) assert(vp_c1.token_ids[u] == vp_c2.token_ids[u]);
  run_expand(true, 100ull, 0.0f, false, st_c2, vp_c2, es_flag);
  bool any_diff = false;
  for (int32_t u = 1; u < 32; ++u) if (vp_c1.token_ids[u] != vp_c2.token_ids[u]) any_diff = true;
  assert(any_diff);

  // V=16 confidence early-stop on flat low-confidence distribution.
  run_expand(false, 42ull, 0.08f, true, st_es, vp_es, es_flag);
  assert(es_flag > 0 && es_flag <= 16 && st_es.early_stopped == 1 && st_es.n_nodes <= 16 && vp_es.n_nodes == st_es.n_nodes);

  // Realistic 12,288-vocab non-flat low-confidence test:
  // Suppose top-1 true full-vocab log_q = -6.5f (~0.15%) while ranks 1..7 have log_q = -9.5f (~0.0075%).
  // Under erroneous top-K renormalization, top-1 would falsely jump to ~74% (0.74^3 = 0.41 > 0.08, failing
  // to early-stop!). Preserving true full-vocab log_q MUST trigger V=16 early-stop cleanly!
  // Also test on the V=64 schedule (where m_in reaches 12 & 16 > 8, and cur_n at d=2 is 19 > 16) to verify:
  //   1) row_tail_len[0..15] (including wg_m = 8) are populated identically with n_nodes at every depth;
  //   2) V=16 early-stop clamps st.n_nodes == 16 and vp.n_nodes == 16 with a 100% valid tree!
  {
    MuseArTreeStateDev st64_full{}, st64_es{};
    MuseTreeVerifyPlanDev vp64_full{}, vp64_es{};
    int32_t flag64_full = 0, flag64_es = 0;
    auto run_v64 = [&](float thresh, bool low_conf_nonflat,
                       MuseArTreeStateDev& st_o, MuseTreeVerifyPlanDev& vp_o, int32_t& fl_o) {
      st_o = MuseArTreeStateDev{};
      vp_o = MuseTreeVerifyPlanDev{};
      fl_o = 0;
      std::vector<float> h_buf(static_cast<size_t>(16 * D), 0.0f), next_h(static_cast<size_t>(16 * D), 0.0f);
      std::vector<int32_t> tok_out(64, 0), rope_out(64, 0), kv_out(64, 0);
      std::vector<uint64_t> mask_out(64, 0ull);
      std::vector<int32_t> next_tok(16, 0), next_rope(16, 0), next_kv(16, 0);
      std::vector<uint64_t> next_mask(16, 0ull);
      for (int32_t d = 0; d < s64.n_depths; ++d) {
        const int32_t m_in = s64.input_width[d];
        std::vector<float> lq(static_cast<size_t>(m_in * K));
        std::vector<int32_t> ids(static_cast<size_t>(m_in * K));
        for (int32_t ps = 0; ps < m_in; ++ps) {
          for (int32_t k = 0; k < K; ++k) {
            ids[static_cast<size_t>(ps * K + k)] = (d * 19 + ps * 5 + k) % 100;
            if (low_conf_nonflat) {
              lq[static_cast<size_t>(ps * K + k)] = (k == 0) ? -6.5f : (-9.5f - 0.1f * k);
            } else {
              // Parent 0 sharp (-0.15f), other parents high-entropy flat (-9.4f): sharp parent must dominate!
              lq[static_cast<size_t>(ps * K + k)] = (ps == 0) ? (-0.15f - 0.5f * k) : -9.4f;
            }
          }
        }
        MuseArTreeExpandArgs a{};
        a.anchor_tok = 7;
        a.base_pos = 20;
        a.kv_pos_bias = -1;
        a.depth = d;
        a.m_in = m_in;
        a.k_top = K;
        a.n_expand = s64.expand_count[d];
        a.max_nodes = 64;
        a.slot_rows = 64;
        a.hidden_dim = D;
        a.vocab_size = 100;
        a.greedy = 1;
        a.early_stop_depth = (thresh > 0.0f) ? 2 : -1;
        a.write_verify_meta = (d + 1 == s64.n_depths) ? kArExpandWriteVerifySlots : 0;
        a.temperature = 1.0f;
        a.top_p = 1.0f;
        a.early_stop_thresh = thresh;
        ssar_ar_expand_step_host(
            a, &st_o, lq.data(), ids.data(), h_buf.data(), next_h.data(),
            next_tok.data(), next_rope.data(), next_kv.data(), next_mask.data(),
            tok_out.data(), rope_out.data(), kv_out.data(), mask_out.data(), &vp_o, &fl_o);
        for (int32_t r = 0; r < kMuseArMaxWidthPerStream; ++r) {
          assert(st_o.row_tail_len[r] == st_o.n_nodes);
        }
        if (fl_o > 0) break;
      }
    };

    run_v64(0.08f, false, st64_full, vp64_full, flag64_full);
    assert(flag64_full == 0 && st64_full.n_nodes == 64 && vp64_full.n_nodes == 64);
    // Sharp parent 0 must have its top-2 children selected ahead of flat -9.4f parents at d=1!
    assert(vp64_full.parent[7] == 1 && vp64_full.parent[8] == 1);

    run_v64(0.08f, true, st64_es, vp64_es, flag64_es);
    assert(flag64_es == 16 && st64_es.early_stopped == 1 && st64_es.n_nodes == 16 && vp64_es.n_nodes == 16);
    MuseTreePlan es_plan{};
    es_plan.n_nodes = vp64_es.n_nodes;
    es_plan.base_pos = 20;
    for (int32_t u = 0; u < es_plan.n_nodes; ++u) {
      es_plan.token_ids[u] = vp64_es.token_ids[u];
      es_plan.parent_idx[u] = vp64_es.parent[u];
    }
    assert(es_plan.rebuild_metadata() && es_plan.validate());
  }

  // Multi-row (M_d = 4) concatenated BF16 [blk_mlp_gate; blk_mlp_up] ([2*H, D]) -> interleaved [M_d, 2*H]
  // SwiGLU parity check (guards against row-major gate/up overwrite when M_d >= 2).
  {
    const auto arch = make_tiny_arch();
    const auto m = make_tiny_model(arch, 12, false, 399u);
    const int32_t Dm = m.cfg.hidden_size;
    const int32_t Hm = m.cfg.mlp_hidden;
    constexpr int32_t M_d = 4;
    std::mt19937 rng(400u);
    const auto x_norm = rand_vec(rng, static_cast<size_t>(M_d * Dm), -1.0f, 1.0f);
    std::vector<float> w_gu(static_cast<size_t>(2 * Hm * Dm));
    std::copy(m.blk_mlp_gate.begin(), m.blk_mlp_gate.end(), w_gu.begin());
    std::copy(m.blk_mlp_up.begin(), m.blk_mlp_up.end(), w_gu.begin() + static_cast<ptrdiff_t>(Hm * Dm));
    std::vector<float> gu_interleaved(static_cast<size_t>(M_d * 2 * Hm));
    ssar_linear_t(x_norm.data(), w_gu.data(), M_d, Dm, 2 * Hm, false, gu_interleaved.data());
    for (int32_t r = 0; r < M_d; ++r) {
      std::vector<float> g_ref(static_cast<size_t>(Hm)), u_ref(static_cast<size_t>(Hm));
      ssar_linear_t(x_norm.data() + r * Dm, m.blk_mlp_gate.data(), 1, Dm, Hm, false, g_ref.data());
      ssar_linear_t(x_norm.data() + r * Dm, m.blk_mlp_up.data(), 1, Dm, Hm, false, u_ref.data());
      const float* row_gu = gu_interleaved.data() + static_cast<size_t>(r * 2 * Hm);
      auto silu_f = [](float x) { return x / (1.0f + std::exp(-x)); };
      for (int32_t c = 0; c < Hm; ++c) {
        const float sw_fused = silu_f(row_gu[c]) * row_gu[Hm + c];
        const float sw_ref = silu_f(g_ref[static_cast<size_t>(c)]) * u_ref[static_cast<size_t>(c)];
        assert(std::fabs(sw_fused - sw_ref) < 1e-6f);
      }
    }
  }

  std::printf("[SoloSpecAR] PASS: schedules (C=1 V=32, C=4 V=8, C=2 V=16, C=1 V=64), masks, Coupled Gumbel, V=16 early stop\n");
}

void test_end_to_end_64_parity() {
  const auto arch = make_tiny_arch();
  // Partial d2t deliberately omits even tokens so losslessness is stress-tested!
  const auto m = make_tiny_model(arch, 12, false, 404u);
  const int32_t D = m.cfg.hidden_size;
  const int32_t f_in = m.cfg.fuser_in_dim();
  const int32_t V = arch.vocab_size;
  std::mt19937 rng(405u);
  const auto embs = rand_vec(rng, static_cast<size_t>(V) * D, -1.0f, 1.0f);

  // Deterministic synthetic target oracle conditioned on (pos, prev_tok).
  auto oracle_logits = [&](int32_t pos, int32_t tok, std::vector<float>& out) {
    out.resize(static_cast<size_t>(V));
    for (int32_t v = 0; v < V; ++v) {
      out[static_cast<size_t>(v)] = std::sin(0.37f * (pos + 1) + 1.13f * (tok + 1) + 0.71f * v) * 3.0f;
    }
  };
  auto oracle_tap = [&](int32_t pos, int32_t tok, std::vector<float>& out) {
    out.resize(static_cast<size_t>(f_in));
    for (int32_t i = 0; i < f_in; ++i) {
      out[static_cast<size_t>(i)] = std::cos(0.19f * (pos + 1) + 0.53f * (tok + 1) + 0.11f * i);
    }
  };

  auto run_mode = [&](bool greedy, uint64_t seed) {
    const std::vector<int32_t> prompt = {1, 3, 5, 7};
    std::vector<int32_t> base_seq;
    // Reference M=1 base decode for 64 tokens.
    int32_t cur = prompt.back();
    int32_t pos = static_cast<int32_t>(prompt.size());
    std::vector<float> lg;
    for (int32_t step = 0; step < 64; ++step) {
      oracle_logits(pos - 1, cur, lg);
      int32_t next_tok = 0;
      if (greedy) {
        next_tok = static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
      } else {
        const float max_l = *std::max_element(lg.begin(), lg.end());
        double best_z = -1e300;
        for (int32_t v = 0; v < V; ++v) {
          const double z = static_cast<double>(lg[v] - max_l) + muse_keyed_gumbel_noise_f64(seed, pos, v);
          if (z > best_z || (z == best_z && v < next_tok)) { best_z = z; next_tok = v; }
        }
      }
      base_seq.push_back(next_tok);
      cur = next_tok;
      ++pos;
    }

    // SoloSpec-AR draft -> expand -> sparse TreeVerify -> prefix commit loop.
    HostKvRing kv;
    kv.init(m.cfg.swa_window + 64, m.cfg.kv_dim());
    std::vector<float> tap_prev, tap_cur;
    oracle_tap(0, prompt[0], tap_prev);
    for (int32_t q = 1; q < static_cast<int32_t>(prompt.size()); ++q) {
      ssar_prefix_commit_host(m, tap_prev.data(), embs.data() + static_cast<size_t>(prompt[q]) * D, q, kv);
      oracle_tap(q, prompt[q], tap_cur);
      tap_prev = tap_cur;
    }

    const auto sched = plan_ar_tree_schedule(1, 32, 5);
    std::vector<int32_t> tree_seq;
    cur = base_seq[0];
    tree_seq.push_back(cur);
    pos = static_cast<int32_t>(prompt.size()) + 1;

    while (tree_seq.size() < 64u) {
      const int32_t base_pos = pos - 1;
      const int32_t kv_base = base_pos - 1;
      MuseArTreeStateDev st{};
      MuseTreeVerifyPlanDev vp{};
      int32_t es_flag = 0;
      std::vector<float> h_ctx(D), next_h(16 * D);
      ssar_fuser_fwd(m, tap_prev.data(), 1, h_ctx.data());
      std::vector<int32_t> cur_toks = {cur}, cur_ropes = {base_pos}, cur_kvs = {kv_base};
      std::vector<uint64_t> cur_masks = {1ull};
      std::vector<int32_t> all_ropes(32, base_pos);
      std::vector<int32_t> tok_out(32, 0), rope_out(32, 0), kv_out(32, 0);
      std::vector<uint64_t> mask_out(32, 0ull);

      for (int32_t d = 0; d < sched.n_depths; ++d) {
        const int32_t m_in = sched.input_width[d];
        std::vector<float> h_draft(static_cast<size_t>(m_in * D));
        std::vector<float> lq(static_cast<size_t>(m_in * 8));
        std::vector<int32_t> ids(static_cast<size_t>(m_in * 8));
        for (int32_t ps = 0; ps < m_in; ++ps) {
          std::vector<float> r0(D), d_lg(static_cast<size_t>(m.cfg.draft_vocab_size));
          ssar_fc_in_fwd(m, h_ctx.data() + ps * D, embs.data() + static_cast<size_t>(cur_toks[ps]) * D, d == 0, 1, r0.data());
          const int32_t tail_len = (d == 0) ? 1 : st.n_nodes;
          ssar_block_step_fwd_host(m, r0.data(), cur_ropes[ps], kv_base, cur_kvs[ps],
                                   tail_len, cur_masks[ps], all_ropes.data(), kv, h_draft.data() + ps * D);
          ssar_draft_logits_fwd_host(m, h_draft.data() + ps * D, 1, d_lg.data());
          ssar_topk_d2t_host(d_lg.data(), m.d2t.data(), m.cfg.draft_vocab_size, 8,
                             lq.data() + ps * 8, ids.data() + ps * 8);
        }
        std::vector<int32_t> nt(16, 0), nr(16, 0), nk(16, 0);
        std::vector<uint64_t> nm(16, 0ull);
        MuseArTreeExpandArgs a{};
        a.anchor_tok = cur; a.base_pos = base_pos; a.kv_pos_bias = -1; a.depth = d;
        a.m_in = m_in; a.k_top = 8; a.n_expand = sched.expand_count[d];
        a.max_nodes = 32; a.slot_rows = 32; a.hidden_dim = D; a.vocab_size = V;
        a.greedy = greedy ? 1 : 0; a.coupled_gumbel = greedy ? 0 : 1;
        a.early_stop_depth = -1; a.write_verify_meta = (d + 1 == sched.n_depths) ? 1 : 0;
        a.temperature = 1.0f; a.edge_sigma = 1.0f; a.top_p = 1.0f; a.gumbel_seed = seed;
        ssar_ar_expand_step_host(a, &st, lq.data(), ids.data(), h_draft.data(), next_h.data(),
                                 nt.data(), nr.data(), nk.data(), nm.data(),
                                 tok_out.data(), rope_out.data(), kv_out.data(), mask_out.data(), &vp, &es_flag);
        const int32_t ex = sched.expand_count[d];
        h_ctx.assign(next_h.begin(), next_h.begin() + static_cast<ptrdiff_t>(ex * D));
        cur_toks.assign(nt.begin(), nt.begin() + ex);
        cur_ropes.assign(nr.begin(), nr.begin() + ex);
        cur_kvs.assign(nk.begin(), nk.begin() + ex);
        cur_masks.assign(nm.begin(), nm.begin() + ex);
        for (int32_t u = 0; u < st.n_nodes; ++u) all_ropes[u] = base_pos + st.node_depth[u];
      }

      MuseTreePlan plan{};
      plan.n_nodes = vp.n_nodes;
      plan.base_pos = base_pos;
      for (int32_t u = 0; u < plan.n_nodes; ++u) {
        plan.token_ids[u] = vp.token_ids[u];
        plan.parent_idx[u] = vp.parent[u];
      }
      assert(plan.rebuild_metadata() && plan.validate());

      // Dense-as-sparse logits rows for exact verifier.
      std::vector<int32_t> sp_ids(static_cast<size_t>(plan.n_nodes * V));
      std::vector<float> sp_lg(static_cast<size_t>(plan.n_nodes * V));
      std::vector<int32_t> sp_cnt(static_cast<size_t>(plan.n_nodes), V);
      for (int32_t u = 0; u < plan.n_nodes; ++u) {
        oracle_logits(plan.logical_pos[u], plan.token_ids[u], lg);
        for (int32_t v = 0; v < V; ++v) {
          sp_ids[static_cast<size_t>(u * V + v)] = v;
          sp_lg[static_cast<size_t>(u * V + v)] = lg[static_cast<size_t>(v)];
        }
      }
      MuseTreeVerifySampling sv{};
      sv.eos_token_id = arch.eos_token_id;
      sv.eot_token_id = arch.eot_token_id;
      sv.max_accept = static_cast<int32_t>(64u - tree_seq.size());
      sv.temperature = greedy ? 0.0f : 1.0f;
      sv.top_p = 1.0f;
      sv.top_k = V;
      sv.greedy = greedy;
      sv.coupled_gumbel = !greedy;
      sv.gumbel_seed = seed;
      MuseTreeVerifySummary sum{};
      assert(verify_muse_tree_sparse_host(plan, sp_ids.data(), sp_lg.data(), sp_cnt.data(), V, sv, sum));

      for (int32_t i = 0; i < sum.keep_count; ++i) {
        const int32_t q = base_pos + i;
        const int32_t tok_q = (i == 0) ? cur : sum.emitted_tokens[i - 1];
        ssar_prefix_commit_host(m, tap_prev.data(), embs.data() + static_cast<size_t>(tok_q) * D, q, kv);
        oracle_tap(q, tok_q, tap_cur);
        tap_prev = tap_cur;
      }
      for (int32_t i = 0; i < sum.n_sampled && tree_seq.size() < 64u; ++i) {
        tree_seq.push_back(sum.emitted_tokens[i]);
      }
      cur = tree_seq.back();
      pos = base_pos + sum.keep_count + 1;
    }
    assert(tree_seq.size() == 64u);
    for (size_t i = 0; i < 64u; ++i) assert(tree_seq[i] == base_seq[i]);
  };

  run_mode(true, 42ull);
  run_mode(false, 20261225ull);
  std::printf("[SoloSpecAR] PASS: end-to-end 64/64 exact parity (greedy & Coupled Gumbel-Max T=1.0, partial d2t)\n");
}

void test_fuser_last_tap_skip_and_nope() {
  const auto arch = make_tiny_arch();
  auto m = make_tiny_model(arch, 12, false, 707u);
  m.cfg.rope_theta = 0.0f;
  std::string err;
  assert(m.cfg.validate(arch.n_layers, arch.dim, arch.vocab_size, err));
  std::fill(m.fuser_up.begin(), m.fuser_up.end(), 0.0f);

  const int32_t D = m.cfg.hidden_size;
  const int32_t nt = m.cfg.num_taps();
  const int32_t f_in = m.cfg.fuser_in_dim();
  std::mt19937 rng(708u);
  const auto taps = rand_vec(rng, static_cast<size_t>(2) * f_in, -3.0f, 3.0f);
  std::vector<float> h_ctx(static_cast<size_t>(2) * D, -999.0f);
  ssar_fuser_fwd(m, taps.data(), 2, h_ctx.data());
  for (int32_t r = 0; r < 2; ++r) {
    const size_t last_off = (static_cast<size_t>(r) * nt + (nt - 1)) * D;
    for (int32_t c = 0; c < D; ++c) {
      assert(std::fabs(h_ctx[static_cast<size_t>(r) * D + c] - taps[last_off + c]) < 1e-6f);
    }
  }
  std::printf("[SoloSpecAR] PASS: fuser last-tap residual skip + NoPE (rope_theta=0)\n");
}

}  // namespace

int main() {
  test_gguf_wire_contract();
  test_norms_fc_in_and_d2t();
  test_prefix_kv_alignment_and_swa_window();
  test_schedules_expand_gumbel_and_early_stop();
  test_end_to_end_64_parity();
  test_fuser_last_tap_skip_and_nope();
  std::printf("[SoloSpecAR] ALL TESTS PASSED\n");
  return 0;
}
