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
  void add_i32(const std::string& k, int32_t v) {
    push_str(kv_buf, k);
    push_val<uint32_t>(kv_buf, 5u);
    push_val<int32_t>(kv_buf, v);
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
  void add_f32_array(const std::string& k, const std::vector<float>& vs) {
    push_str(kv_buf, k);
    push_val<uint32_t>(kv_buf, 9u);
    push_val<uint32_t>(kv_buf, 6u);
    push_val<uint64_t>(kv_buf, static_cast<uint64_t>(vs.size()));
    for (float v : vs) push_val<float>(kv_buf, v);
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
    uint32_t seed,
    int32_t num_layers = 1,
    std::vector<int32_t> init_layers = {},
    std::vector<float> layer_rope_theta = {}) {
  std::mt19937 rng(seed);
  SoloSpecArHostModel m{};
  auto& c = m.cfg;
  c.version = kSoloSpecArVersion;
  c.num_layers = num_layers;
  c.hidden_size = arch.dim;
  c.mlp_hidden = 16;
  c.num_attention_heads = arch.n_heads;
  c.num_key_value_heads = arch.n_kv_heads;
  c.head_dim = arch.head_dim;
  c.tap_layers = {20, 27, 34, 51};
  c.fusion_dim = 8;
  c.fc_in_dim = 10;
  c.init_layer = init_layers.empty() ? 50 : init_layers[0];
  c.init_layers = init_layers.empty() ? std::vector<int32_t>(static_cast<size_t>(num_layers), 50) : std::move(init_layers);
  c.rope_theta = layer_rope_theta.empty() ? 500000.0f : layer_rope_theta[0];
  c.layer_rope_theta = layer_rope_theta.empty()
      ? std::vector<float>(static_cast<size_t>(num_layers), 500000.0f)
      : std::move(layer_rope_theta);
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
  m.layers.resize(static_cast<size_t>(num_layers));
  for (int32_t l = 0; l < num_layers; ++l) {
    auto& ly = m.layers[static_cast<size_t>(l)];
    ly.input_ln = rand_vec(rng, D, -0.2f, 0.2f);
    ly.post_attn_ln = rand_vec(rng, D, -0.2f, 0.2f);
    ly.pre_ffn_ln = rand_vec(rng, D, -0.2f, 0.2f);
    ly.post_ffn_ln = rand_vec(rng, D, -0.2f, 0.2f);
    ly.qkvg = rand_vec(rng, static_cast<size_t>(c.qkvg_dim()) * D, -0.2f, 0.2f);
    ly.o = rand_vec(rng, D * c.q_dim(), -0.2f, 0.2f);
    ly.mlp_gate = rand_vec(rng, static_cast<size_t>(c.mlp_hidden) * D, -0.2f, 0.2f);
    ly.mlp_up = rand_vec(rng, static_cast<size_t>(c.mlp_hidden) * D, -0.2f, 0.2f);
    ly.mlp_down = rand_vec(rng, D * c.mlp_hidden, -0.2f, 0.2f);
  }
  // UNSHIFTED final_norm around 1.0 (NOT centered around 0.0!).
  m.final_norm = rand_vec(rng, D, 0.7f, 1.3f);
  if (draft_vocab > 0) {
    m.d2t.resize(static_cast<size_t>(draft_vocab));
    for (int32_t i = 0; i < draft_vocab; ++i) m.d2t[static_cast<size_t>(i)] = (i * 2 + 1) % arch.vocab_size;
    m.draft_head = rand_vec(rng, static_cast<size_t>(draft_vocab) * D, -0.3f, 0.3f);
  }
  return m;
}

void write_model_gguf(
    const SoloSpecArHostModel& m,
    const std::filesystem::path& path,
    bool use_ftq2_blk = false,
    bool emit_multi_layer_meta = false) {
  const auto& c = m.cfg;
  TestGgufBuilder b;
  b.add_str(std::string(kKvArch), std::string(kSoloSpecArArch));
  b.add_u32(std::string(kKvVersion), kSoloSpecArVersion);
  const bool write_ml = emit_multi_layer_meta || (c.num_layers > 1);
  if (write_ml) {
    b.add_u32(std::string(kKvNumLayers), static_cast<uint32_t>(c.num_layers));
    if (!c.init_layers.empty()) {
      std::vector<uint32_t> ils;
      for (int32_t il : c.init_layers) ils.push_back(static_cast<uint32_t>(il));
      b.add_u32_array(std::string(kKvInitLayers), ils);
    }
    if (!c.layer_rope_theta.empty()) {
      b.add_f32_array(std::string(kKvLayerRopeTheta), c.layer_rope_theta);
    }
  }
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
  b.add_f32_tensor(std::string(kTFinalNorm), {D}, m.final_norm);

  b.add_bf16_tensor(std::string(kTFuserDown), {static_cast<uint64_t>(c.fuser_in_dim()), static_cast<uint64_t>(c.fusion_dim)}, m.fuser_down);
  b.add_bf16_tensor(std::string(kTFuserUp), {static_cast<uint64_t>(c.fusion_dim), D}, m.fuser_up);
  b.add_bf16_tensor(std::string(kTFcInDown), {static_cast<uint64_t>(c.fc_in_width()), static_cast<uint64_t>(c.fc_in_dim)}, m.fc_in_down);
  b.add_bf16_tensor(std::string(kTFcInUp), {static_cast<uint64_t>(c.fc_in_dim), D}, m.fc_in_up);

  for (int32_t l = 0; l < static_cast<int32_t>(m.layers.size()); ++l) {
    const auto& ly = m.layers[static_cast<size_t>(l)];
    b.add_f32_tensor(ssar_blk_tensor_name(l, "input_ln.weight"), {D}, ly.input_ln);
    b.add_f32_tensor(ssar_blk_tensor_name(l, "post_attn_ln.weight"), {D}, ly.post_attn_ln);
    b.add_f32_tensor(ssar_blk_tensor_name(l, "pre_ffn_ln.weight"), {D}, ly.pre_ffn_ln);
    b.add_f32_tensor(ssar_blk_tensor_name(l, "post_ffn_ln.weight"), {D}, ly.post_ffn_ln);
    if (use_ftq2_blk) {
      b.add_ftq2_tensor(ssar_blk_tensor_name(l, "q_proj.weight"), static_cast<uint32_t>(qd), 128u);
      b.add_ftq2_tensor(ssar_blk_tensor_name(l, "gate_proj.weight"), static_cast<uint32_t>(qd), 128u);
      b.add_ftq2_tensor(ssar_blk_tensor_name(l, "k_proj.weight"), static_cast<uint32_t>(kvd), 128u);
      b.add_ftq2_tensor(ssar_blk_tensor_name(l, "v_proj.weight"), static_cast<uint32_t>(kvd), 128u);
      b.add_ftq2_tensor(ssar_blk_tensor_name(l, "o_proj.weight"), 128u, static_cast<uint32_t>(qd));
      b.add_ftq2_tensor(ssar_blk_tensor_name(l, "mlp_gate.weight"), static_cast<uint32_t>(hs), 128u);
      b.add_ftq2_tensor(ssar_blk_tensor_name(l, "mlp_up.weight"), static_cast<uint32_t>(hs), 128u);
      b.add_ftq2_tensor(ssar_blk_tensor_name(l, "mlp_down.weight"), 128u, static_cast<uint32_t>(hs));
    } else {
      const auto q_end = static_cast<ptrdiff_t>(qd * D);
      const auto g_end = q_end + static_cast<ptrdiff_t>(qd * D);
      const auto k_end = g_end + static_cast<ptrdiff_t>(kvd * D);
      b.add_bf16_tensor(ssar_blk_tensor_name(l, "q_proj.weight"), {D, qd}, {ly.qkvg.begin(), ly.qkvg.begin() + q_end});
      b.add_bf16_tensor(ssar_blk_tensor_name(l, "gate_proj.weight"), {D, qd}, {ly.qkvg.begin() + q_end, ly.qkvg.begin() + g_end});
      b.add_bf16_tensor(ssar_blk_tensor_name(l, "k_proj.weight"), {D, kvd}, {ly.qkvg.begin() + g_end, ly.qkvg.begin() + k_end});
      b.add_bf16_tensor(ssar_blk_tensor_name(l, "v_proj.weight"), {D, kvd}, {ly.qkvg.begin() + k_end, ly.qkvg.end()});
      b.add_bf16_tensor(ssar_blk_tensor_name(l, "o_proj.weight"), {qd, D}, ly.o);
      b.add_bf16_tensor(ssar_blk_tensor_name(l, "mlp_gate.weight"), {D, hs}, ly.mlp_gate);
      b.add_bf16_tensor(ssar_blk_tensor_name(l, "mlp_up.weight"), {D, hs}, ly.mlp_up);
      b.add_bf16_tensor(ssar_blk_tensor_name(l, "mlp_down.weight"), {hs, D}, ly.mlp_down);
    }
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
  assert(loaded.cfg.num_layers == 1);
  assert(loaded.cfg.init_layers == (std::vector<int32_t>{50}));
  assert(loaded.cfg.layer_rope_theta.size() == 1u && std::fabs(loaded.cfg.layer_rope_theta[0] - 500000.0f) < 1e-3f);
  assert(loaded.cfg.tap_layers == (std::vector<int32_t>{20, 27, 34, 51}));
  assert(loaded.cfg.init_layer == 50);
  assert(std::fabs(loaded.cfg.rope_theta - 500000.0f) < 1e-3f);
  assert(std::fabs(loaded.cfg.qk_scale_factor - 3.87f) < 1e-5f);
  assert(std::fabs(loaded.cfg.rms_norm_eps - 1e-5f) < 1e-9f);
  assert(std::fabs(loaded.cfg.post_norm_eps - 1e-8f) < 1e-12f);
  assert(loaded.d2t == m.d2t);
  assert(loaded.layers.size() == 1u);
  // Norms must load verbatim (no 1.0 subtraction!).
  for (size_t i = 0; i < m.final_norm.size(); ++i) {
    assert(loaded.final_norm[i] == m.final_norm[i]);
    assert(loaded.layers[0].input_ln[i] == m.layers[0].input_ln[i]);
  }
  // BF16 weights match round-trip bf16_to_f32(f32_to_bf16_rn(x)).
  for (size_t i = 0; i < m.layers[0].qkvg.size(); ++i) {
    assert(loaded.layers[0].qkvg[i] == bf16_to_f32(f32_to_bf16_rn(m.layers[0].qkvg[i])));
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
    assert(views.layers.size() == 1u);
    assert(views.layers[0].q.is_fitq2 && views.layers[0].mlp_gate.is_fitq2 && views.layers[0].mlp_down.is_fitq2);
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
    std::copy(m.layers[0].mlp_gate.begin(), m.layers[0].mlp_gate.end(), w_gu.begin());
    std::copy(m.layers[0].mlp_up.begin(), m.layers[0].mlp_up.end(), w_gu.begin() + static_cast<ptrdiff_t>(Hm * Dm));
    std::vector<float> gu_interleaved(static_cast<size_t>(M_d * 2 * Hm));
    ssar_linear_t(x_norm.data(), w_gu.data(), M_d, Dm, 2 * Hm, false, gu_interleaved.data());
    for (int32_t r = 0; r < M_d; ++r) {
      std::vector<float> g_ref(static_cast<size_t>(Hm)), u_ref(static_cast<size_t>(Hm));
      ssar_linear_t(x_norm.data() + r * Dm, m.layers[0].mlp_gate.data(), 1, Dm, Hm, false, g_ref.data());
      ssar_linear_t(x_norm.data() + r * Dm, m.layers[0].mlp_up.data(), 1, Dm, Hm, false, u_ref.data());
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
  m.cfg.layer_rope_theta = {0.0f};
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

void test_two_layer_rope_nope_wire_and_64_parity() {
  const auto arch = make_tiny_arch();
  const auto tmp_bf16 = std::filesystem::temp_directory_path() / "annul_ssar_test_2l_bf16.gguf";
  const auto tmp_fq = std::filesystem::temp_directory_path() / "annul_ssar_test_2l_ftq2.gguf";
  const auto tmp_bad = std::filesystem::temp_directory_path() / "annul_ssar_test_2l_bad.gguf";

  // 1. 2-layer [L50 (RoPE=500000), L51 (NoPE=0)] GGUF BF16 wire round-trip.
  const auto m_orig = make_tiny_model(arch, 12, false, 808u, 2, {50, 51}, {500000.0f, 0.0f});
  write_model_gguf(m_orig, tmp_bf16, false, true);

  SoloSpecArHostModel m{};
  std::string err;
  if (!load_solospec_ar_host_gguf(tmp_bf16.string(), arch, m, err)) {
    std::fprintf(stderr, "2-layer BF16 load failed: %s\n", err.c_str());
    assert(false);
  }
  assert(m.cfg.num_layers == 2);
  assert(m.cfg.init_layers == (std::vector<int32_t>{50, 51}));
  assert(m.cfg.layer_rope_theta.size() == 2u);
  assert(std::fabs(m.cfg.rope_theta_for(0) - 500000.0f) < 1e-3f);
  assert(m.cfg.rope_theta_for(1) == 0.0f);
  assert(m.layers.size() == 2u);
  for (int32_t l = 0; l < 2; ++l) {
    for (size_t i = 0; i < m_orig.layers[l].input_ln.size(); ++i) {
      assert(m.layers[l].input_ln[i] == m_orig.layers[l].input_ln[i]);
      assert(m.layers[l].post_ffn_ln[i] == m_orig.layers[l].post_ffn_ln[i]);
    }
    for (size_t i = 0; i < m_orig.layers[l].qkvg.size(); ++i) {
      assert(m.layers[l].qkvg[i] == bf16_to_f32(f32_to_bf16_rn(m_orig.layers[l].qkvg[i])));
    }
  }

  // 2. 2-layer FTQ2-t3 wire validation (both ssar.blk.* and ssar.blk.1.*).
  {
    auto arch_fq = arch;
    arch_fq.dim = 128;
    arch_fq.n_heads = 8;
    arch_fq.n_kv_heads = 1;
    arch_fq.head_dim = 16;
    auto m_fq = make_tiny_model(arch_fq, 12, false, 809u, 2, {50, 51}, {500000.0f, 0.0f});
    m_fq.cfg.mlp_hidden = 128;
    write_model_gguf(m_fq, tmp_fq, true, true);
    muse_exl3::MixAGgufFile gf;
    assert(gf.open(tmp_fq.string(), err));
    SoloSpecArGgufViews views{};
    if (!parse_solospec_ar_gguf_views(gf, arch_fq, views, err)) {
      std::fprintf(stderr, "2-layer FTQ2 parse failed: %s\n", err.c_str());
      assert(false);
    }
    assert(views.cfg.num_layers == 2 && views.layers.size() == 2u);
    for (int32_t l = 0; l < 2; ++l) {
      assert(views.layers[l].q.is_fitq2 && views.layers[l].o.is_fitq2 &&
             views.layers[l].mlp_gate.is_fitq2 && views.layers[l].mlp_down.is_fitq2);
    }
  }

  // 3. Reject invalid multi-layer metadata (num_layers > 4, mismatched array lengths, negative rope_theta).
  {
    SoloSpecArHostModel bad_loaded{};
    auto bad_nl = m_orig;
    bad_nl.cfg.num_layers = kMaxSoloSpecArLayers + 1;
    write_model_gguf(bad_nl, tmp_bad, false, true);
    assert(!load_solospec_ar_host_gguf(tmp_bad.string(), arch, bad_loaded, err));

    auto bad_rope_len = m_orig;
    bad_rope_len.cfg.layer_rope_theta = {500000.0f};
    write_model_gguf(bad_rope_len, tmp_bad, false, true);
    assert(!load_solospec_ar_host_gguf(tmp_bad.string(), arch, bad_loaded, err));

    auto bad_neg_rope = m_orig;
    bad_neg_rope.cfg.layer_rope_theta = {500000.0f, -1.0f};
    write_model_gguf(bad_neg_rope, tmp_bad, false, true);
    assert(!load_solospec_ar_host_gguf(tmp_bad.string(), arch, bad_loaded, err));

    auto bad_init_oob = m_orig;
    bad_init_oob.cfg.init_layers = {50, arch.n_layers};
    write_model_gguf(bad_init_oob, tmp_bad, false, true);
    assert(!load_solospec_ar_host_gguf(tmp_bad.string(), arch, bad_loaded, err));
  }

  // 4. Shifted-ring SWA-6 boundary across BOTH layers' KV rings + layer-0 -> layer-1 prefix dependency.
  const int32_t D = m.cfg.hidden_size;
  const int32_t f_in = m.cfg.fuser_in_dim();
  const int32_t V = arch.vocab_size;
  std::mt19937 rng(810u);
  const int32_t L = 9;
  const auto taps = rand_vec(rng, static_cast<size_t>(L) * f_in, -1.0f, 1.0f);
  const auto embs = rand_vec(rng, static_cast<size_t>(V) * D, -1.0f, 1.0f);
  const std::vector<int32_t> ids = {2, 5, 7, 1, 9, 11, 3, 4, 8, 13};

  std::vector<HostKvRing> kvs_clean(2), kvs_poison(2);
  for (int32_t l = 0; l < 2; ++l) {
    kvs_clean[l].init(m.cfg.swa_window + 4, m.cfg.kv_dim());
    kvs_poison[l].init(m.cfg.swa_window + 4, m.cfg.kv_dim());
    std::fill(kvs_poison[l].k.begin(), kvs_poison[l].k.end(), 1e6f);
    std::fill(kvs_poison[l].v.begin(), kvs_poison[l].v.end(), -1e6f);
  }
  for (int32_t q = 1; q < L; ++q) {
    ssar_prefix_commit_host(m, taps.data() + static_cast<size_t>(q - 1) * f_in,
                            embs.data() + static_cast<size_t>(ids[q]) * D, q, kvs_clean);
    ssar_prefix_commit_host(m, taps.data() + static_cast<size_t>(q - 1) * f_in,
                            embs.data() + static_cast<size_t>(ids[q]) * D, q, kvs_poison);
  }

  std::vector<float> h_ctx(D), r0(D), hd_ref(D), hd_cmp(D);
  ssar_fuser_fwd(m, taps.data() + static_cast<size_t>(L - 1) * f_in, 1, h_ctx.data());
  ssar_fc_in_fwd(m, h_ctx.data(), embs.data() + static_cast<size_t>(ids[L]) * D, true, 1, r0.data());
  ssar_block_step_fwd_host(m, r0.data(), L, L - 1, L - 1, 1, 1ull, &L, kvs_clean, hd_ref.data());
  ssar_block_step_fwd_host(m, r0.data(), L, L - 1, L - 1, 1, 1ull, &L, kvs_poison, hd_cmp.data());
  for (int32_t c = 0; c < D; ++c) assert(std::fabs(hd_ref[c] - hd_cmp[c]) < 1e-5f);

  // Verify SWA-6 boundary independently on BOTH layer 0 and layer 1 KV rings.
  for (int32_t l = 0; l < 2; ++l) {
    auto kvs_out = kvs_clean;
    for (int32_t c = 0; c < m.cfg.kv_dim(); ++c) {
      kvs_out[l].k[static_cast<size_t>((2 % kvs_out[l].ring_cap) * m.cfg.kv_dim() + c)] += 777.0f;
      kvs_out[l].v[static_cast<size_t>((2 % kvs_out[l].ring_cap) * m.cfg.kv_dim() + c)] -= 777.0f;
    }
    ssar_block_step_fwd_host(m, r0.data(), L, L - 1, L - 1, 1, 1ull, &L, kvs_out, hd_cmp.data());
    for (int32_t c = 0; c < D; ++c) assert(std::fabs(hd_ref[c] - hd_cmp[c]) < 1e-6f);

    auto kvs_in = kvs_clean;
    for (int32_t c = 0; c < m.cfg.kv_dim(); ++c) {
      kvs_in[l].v[static_cast<size_t>((3 % kvs_in[l].ring_cap) * m.cfg.kv_dim() + c)] += 25.0f;
    }
    ssar_block_step_fwd_host(m, r0.data(), L, L - 1, L - 1, 1, 1ull, &L, kvs_in, hd_cmp.data());
    float diff = 0.0f;
    for (int32_t c = 0; c < D; ++c) diff += std::fabs(hd_ref[c] - hd_cmp[c]);
    assert(diff > 1e-3f);
  }

  // Verify prefix commit layer 0 computes full h_1 feeding layer 1's K/V ring:
  // perturbing layer 0's KV at q=7 before committing q=8 MUST change layer 1's KV at slot 7!
  {
    auto kvs_a = kvs_clean;
    auto kvs_b = kvs_clean;
    for (int32_t c = 0; c < m.cfg.kv_dim(); ++c) {
      kvs_b[0].v[static_cast<size_t>((6 % kvs_b[0].ring_cap) * m.cfg.kv_dim() + c)] += 10.0f;
    }
    ssar_prefix_commit_host(m, taps.data() + static_cast<size_t>(L - 1) * f_in,
                            embs.data() + static_cast<size_t>(ids[L]) * D, L, kvs_a);
    ssar_prefix_commit_host(m, taps.data() + static_cast<size_t>(L - 1) * f_in,
                            embs.data() + static_cast<size_t>(ids[L]) * D, L, kvs_b);
    float l1_kv_diff = 0.0f;
    const float* k1a = kvs_a[1].read_k(L - 1);
    const float* k1b = kvs_b[1].read_k(L - 1);
    for (int32_t c = 0; c < m.cfg.kv_dim(); ++c) l1_kv_diff += std::fabs(k1a[c] - k1b[c]);
    assert(l1_kv_diff > 1e-3f);
  }

  // 5. End-to-end 64/64 exact parity (greedy T=0.0 AND Coupled Gumbel-Max T=1.0, partial d2t).
  auto oracle_logits = [&](int32_t pos, int32_t tok, std::vector<float>& out) {
    out.resize(static_cast<size_t>(V));
    for (int32_t v = 0; v < V; ++v) {
      out[static_cast<size_t>(v)] = std::sin(0.41f * (pos + 1) + 1.07f * (tok + 1) + 0.67f * v) * 3.0f;
    }
  };
  auto oracle_tap = [&](int32_t pos, int32_t tok, std::vector<float>& out) {
    out.resize(static_cast<size_t>(f_in));
    for (int32_t i = 0; i < f_in; ++i) {
      out[static_cast<size_t>(i)] = std::cos(0.23f * (pos + 1) + 0.59f * (tok + 1) + 0.13f * i);
    }
  };

  auto run_mode = [&](bool greedy, uint64_t seed) {
    const std::vector<int32_t> prompt = {1, 3, 5, 7};
    std::vector<int32_t> base_seq;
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

    std::vector<HostKvRing> kvs(2);
    for (int32_t l = 0; l < 2; ++l) kvs[l].init(m.cfg.swa_window + 64, m.cfg.kv_dim());
    std::vector<float> tap_prev, tap_cur;
    oracle_tap(0, prompt[0], tap_prev);
    for (int32_t q = 1; q < static_cast<int32_t>(prompt.size()); ++q) {
      ssar_prefix_commit_host(m, tap_prev.data(), embs.data() + static_cast<size_t>(prompt[q]) * D, q, kvs);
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
      std::vector<float> hc(D), next_h(16 * D);
      ssar_fuser_fwd(m, tap_prev.data(), 1, hc.data());
      std::vector<int32_t> cur_toks = {cur}, cur_ropes = {base_pos}, cur_kvs = {kv_base};
      std::vector<uint64_t> cur_masks = {1ull};
      std::vector<int32_t> all_ropes(32, base_pos);
      std::vector<int32_t> tok_out(32, 0), rope_out(32, 0), kv_out(32, 0);
      std::vector<uint64_t> mask_out(32, 0ull);

      for (int32_t d = 0; d < sched.n_depths; ++d) {
        const int32_t m_in = sched.input_width[d];
        std::vector<float> h_draft(static_cast<size_t>(m_in * D));
        std::vector<float> lq(static_cast<size_t>(m_in * 8));
        std::vector<int32_t> d_ids(static_cast<size_t>(m_in * 8));
        for (int32_t ps = 0; ps < m_in; ++ps) {
          std::vector<float> r_in(D), d_lg(static_cast<size_t>(m.cfg.draft_vocab_size));
          ssar_fc_in_fwd(m, hc.data() + ps * D, embs.data() + static_cast<size_t>(cur_toks[ps]) * D, d == 0, 1, r_in.data());
          const int32_t tail_len = (d == 0) ? 1 : st.n_nodes;
          ssar_block_step_fwd_host(m, r_in.data(), cur_ropes[ps], kv_base, cur_kvs[ps],
                                   tail_len, cur_masks[ps], all_ropes.data(), kvs, h_draft.data() + ps * D);
          ssar_draft_logits_fwd_host(m, h_draft.data() + ps * D, 1, d_lg.data());
          ssar_topk_d2t_host(d_lg.data(), m.d2t.data(), m.cfg.draft_vocab_size, 8,
                             lq.data() + ps * 8, d_ids.data() + ps * 8);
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
        ssar_ar_expand_step_host(a, &st, lq.data(), d_ids.data(), h_draft.data(), next_h.data(),
                                 nt.data(), nr.data(), nk.data(), nm.data(),
                                 tok_out.data(), rope_out.data(), kv_out.data(), mask_out.data(), &vp, &es_flag);
        const int32_t ex = sched.expand_count[d];
        hc.assign(next_h.begin(), next_h.begin() + static_cast<ptrdiff_t>(ex * D));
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
        ssar_prefix_commit_host(m, tap_prev.data(), embs.data() + static_cast<size_t>(tok_q) * D, q, kvs);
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

  std::filesystem::remove(tmp_bf16);
  std::filesystem::remove(tmp_fq);
  std::filesystem::remove(tmp_bad);
  std::printf("[SoloSpecAR] PASS: 2-layer [RoPE=500000, NoPE=0] wire (BF16+FTQ2), dual-ring SWA-6 boundary, 64/64 exact parity (greedy & Coupled Gumbel-Max T=1.0)\n");
}

void test_wire_vtype_and_expand_nucleus_padding() {
  const auto arch = make_tiny_arch();
  const auto m1 = make_tiny_model(arch, 12, false, 909u, 1, {50}, {500000.0f});
  const auto tmp_ok = std::filesystem::temp_directory_path() / "annul_ssar_test_vtype_ok.gguf";
  const auto tmp_mut = std::filesystem::temp_directory_path() / "annul_ssar_test_vtype_mut.gguf";
  write_model_gguf(m1, tmp_ok, false, false);

  auto make_base_builder = [&]() {
    TestGgufBuilder b;
    const auto& c = m1.cfg;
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
    return b;
  };

  std::string err;
  SoloSpecArHostModel bad_m{};

  // 1a. Empty U32Array `solospec_ar.init_layers` MUST be rejected even when scalar `init_layer` exists.
  {
    auto b = make_base_builder();
    b.add_u32_array(std::string(kKvInitLayers), {});
    b.write_to(tmp_mut);
    assert(!load_solospec_ar_host_gguf(tmp_mut.string(), arch, bad_m, err));
  }
  // 1b. Empty F32Array `solospec_ar.layer_rope_theta` MUST be rejected even when scalar `rope_theta` exists.
  {
    auto b = make_base_builder();
    b.add_f32_array(std::string(kKvLayerRopeTheta), {});
    b.write_to(tmp_mut);
    assert(!load_solospec_ar_host_gguf(tmp_mut.string(), arch, bad_m, err));
  }
  // 1c. Wrong vtype (I32 instead of U32/U64) on optional `solospec_ar.num_layers` MUST NOT silently default to 1.
  {
    auto b = make_base_builder();
    b.add_i32(std::string(kKvNumLayers), 2);
    b.write_to(tmp_mut);
    assert(!load_solospec_ar_host_gguf(tmp_mut.string(), arch, bad_m, err));
  }
  // 1d. Wrong array element vtype (F32Array on `init_layers` or U32Array on `layer_rope_theta`) MUST be rejected.
  {
    auto b = make_base_builder();
    b.add_f32_array(std::string(kKvInitLayers), {50.0f});
    b.write_to(tmp_mut);
    assert(!load_solospec_ar_host_gguf(tmp_mut.string(), arch, bad_m, err));

    auto b2 = make_base_builder();
    b2.add_u32_array(std::string(kKvLayerRopeTheta), {500000u});
    b2.write_to(tmp_mut);
    assert(!load_solospec_ar_host_gguf(tmp_mut.string(), arch, bad_m, err));
  }

  std::filesystem::remove(tmp_ok);
  std::filesystem::remove(tmp_mut);

  // 2. Nucleus pruning (`eff_expand < n_expand` under Coupled Gumbel `min_p = 0.01f`) must safely pad
  //    inactive next-depth rows `[eff_expand .. n_expand)` into spare ring slot `base_pos + kv_pos_bias + max_nodes`.
  {
    constexpr int32_t D = 16;
    constexpr int32_t kTop = 8;
    constexpr int32_t nExpand = 4;
    constexpr int32_t maxNodes = 32;
    constexpr int32_t basePos = 10;
    constexpr int32_t kvBias = -1;
    constexpr int32_t anchorTok = 7;

    MuseArTreeStateDev st{};
    MuseArTreeExpandArgs a{};
    a.anchor_tok = anchorTok;
    a.base_pos = basePos;
    a.kv_pos_bias = kvBias;
    a.depth = 0;
    a.m_in = 1;
    a.k_top = kTop;
    a.n_expand = nExpand;
    a.max_nodes = maxNodes;
    a.slot_rows = maxNodes;
    a.hidden_dim = D;
    a.vocab_size = 32;
    a.greedy = 0;
    a.coupled_gumbel = 1;
    a.early_stop_depth = -1;
    a.write_verify_meta = 0;
    a.temperature = 1.0f;
    a.edge_sigma = 1.0f;
    a.top_p = 1.0f;
    a.min_p = 0.01f;
    a.gumbel_seed = 12345ull;

    // Only 1 candidate survives `min_p = 0.01` (`exp(-20) << 0.01 * exp(-0.0001)`), so `eff_expand == 1 < 4`.
    std::vector<float> lq(kTop, -20.0f);
    lq[0] = -0.0001f;
    std::vector<int32_t> ids = {5, 6, 8, 9, 10, 11, 12, 13};
    std::vector<float> h_in(D, 1.25f);
    std::vector<float> next_h(static_cast<size_t>(nExpand * D), std::numeric_limits<float>::quiet_NaN());
    std::vector<int32_t> nt(nExpand, -999), nr(nExpand, -999), nk(nExpand, 0);
    std::vector<uint64_t> nm(nExpand, 0xdeadbeefull);

    ssar_ar_expand_step_host(a, &st, lq.data(), ids.data(), h_in.data(), next_h.data(),
                             nt.data(), nr.data(), nk.data(), nm.data(),
                             nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    assert(st.n_nodes == 2);
    assert(nt[0] == 5 && nr[0] == basePos + 1 && nk[0] == basePos + kvBias + 1 && nm[0] == 3ull);
    for (int32_t c = 0; c < D; ++c) assert(next_h[static_cast<size_t>(c)] == 1.25f);

    const int32_t expected_pad_kv = basePos + kvBias + maxNodes;  // 41, disjoint from prefix [4..8] & tree [9..40]
    for (int32_t j = 1; j < nExpand; ++j) {
      assert(nt[static_cast<size_t>(j)] == anchorTok);
      assert(nr[static_cast<size_t>(j)] == basePos + 1);
      assert(nk[static_cast<size_t>(j)] == expected_pad_kv);
      assert(nm[static_cast<size_t>(j)] == 1ull);
      for (int32_t c = 0; c < D; ++c) {
        const float v = next_h[static_cast<size_t>(j * D + c)];
        assert(!std::isnan(v) && v == 0.0f);
      }
    }
  }
  std::printf("[SoloSpecAR] PASS: empty-array/wrong-vtype GGUF rejection & nucleus-pruned AR expand padding\n");
}

void test_eagle3_v64_d7_post_prune_and_early_stop() {
  const auto s64_d7 = plan_ar_tree_schedule(1, 64, 7);
  assert(s64_d7.n_depths == 7 && s64_d7.per_stream_nodes == 64);
  int32_t beam_nodes = 1;
  for (int32_t d = 0; d < s64_d7.n_depths; ++d) {
    assert(s64_d7.input_width[d] >= 1 && s64_d7.input_width[d] <= kMuseArMaxWidthPerStream);
    assert(s64_d7.expand_count[d] >= 1);
    if (d + 1 < s64_d7.n_depths) beam_nodes += s64_d7.expand_count[d];
  }
  assert(beam_nodes <= kMuseMaxTreeNodes);

  // 1. Global best-first post-pruning shifts slots dynamically + GPU alive_flag early-stop.
  constexpr int32_t D = 8;
  constexpr int32_t K = 8;
  {
    MuseArTreeStateDev st{};
    MuseTreeVerifyPlanDev vp{};
    int32_t es_flag = 0;
    int32_t alive_flag = 1;
    std::vector<float> h_buf(static_cast<size_t>(16 * D), 0.0f), next_h(static_cast<size_t>(16 * D), 0.0f);
    std::vector<int32_t> tok_out(64, 0), rope_out(64, 0), kv_out(64, 0);
    std::vector<uint64_t> mask_out(64, 0ull);
    std::vector<int32_t> next_tok(16, 0), next_rope(16, 0), next_kv(16, 0);
    std::vector<uint64_t> next_mask(16, 0ull);
    std::vector<int32_t> tail_pos(64, -999);

    for (int32_t d = 0; d < s64_d7.n_depths; ++d) {
      const int32_t m_in = s64_d7.input_width[d];
      std::vector<float> lq(static_cast<size_t>(m_in * K));
      std::vector<int32_t> ids(static_cast<size_t>(m_in * K));
      for (int32_t ps = 0; ps < m_in; ++ps) {
        for (int32_t k = 0; k < K; ++k) {
          ids[static_cast<size_t>(ps * K + k)] = (d * 13 + ps * 7 + k) % 100;
          // Parent 0 stays high-confidence all the way to depth 7; other parents decay sharply.
          lq[static_cast<size_t>(ps * K + k)] = (ps == 0) ? (-0.05f - 0.35f * k) : (-2.5f - 0.6f * k);
        }
      }
      MuseArTreeExpandArgs a{};
      a.anchor_tok = 9;
      a.base_pos = 30;
      a.kv_pos_bias = -1;
      a.depth = d;
      a.m_in = m_in;
      a.k_top = K;
      a.n_expand = s64_d7.expand_count[d];
      a.max_nodes = 64;
      a.slot_rows = 64;
      a.hidden_dim = D;
      a.vocab_size = 100;
      a.greedy = 1;
      a.early_stop_depth = 2;
      a.write_verify_meta = kArExpandPostPrune |
                            ((d + 1 == s64_d7.n_depths) ? kArExpandWriteVerifySlots : 0);
      a.post_prune_keep = 32;
      a.temperature = 1.0f;
      a.top_p = 1.0f;
      a.early_stop_thresh = 0.04f;
      ssar_ar_expand_step_host(
          a, &st, lq.data(), ids.data(), h_buf.data(), next_h.data(),
          next_tok.data(), next_rope.data(), next_kv.data(), next_mask.data(),
          tok_out.data(), rope_out.data(), kv_out.data(), mask_out.data(),
          &vp, &es_flag, tail_pos.data(), &alive_flag);
    }
    assert(es_flag == 0 && alive_flag == 1);
    assert(st.cand_count > 64);
    assert(vp.n_nodes == 64);
    MuseTreePlan plan{};
    plan.n_nodes = vp.n_nodes;
    plan.base_pos = 30;
    for (int32_t u = 0; u < plan.n_nodes; ++u) {
      plan.token_ids[u] = vp.token_ids[u];
      plan.parent_idx[u] = vp.parent[u];
    }
    assert(plan.rebuild_metadata() && plan.validate());
    int32_t max_d_reached = 0;
    for (int32_t u = 0; u < plan.n_nodes; ++u) {
      if (plan.depth[u] > max_d_reached) max_d_reached = plan.depth[u];
    }
    assert(max_d_reached == 7);
    for (int32_t u = 0; u < plan.n_nodes; ++u) {
      assert(mask_out[u] == plan.ancestry_mask[u]);
      assert(rope_out[u] == 30 + plan.depth[u]);
    }

    // Now test zero-sync early-stop (`alive_flag -> 0`) at d=2 with flat low-confidence logits!
    MuseArTreeStateDev st_es{};
    MuseTreeVerifyPlanDev vp_es{};
    int32_t es2 = 0, alive2 = 1;
    for (int32_t d = 0; d < s64_d7.n_depths; ++d) {
      const int32_t m_in = s64_d7.input_width[d];
      std::vector<float> lq(static_cast<size_t>(m_in * K), -5.0f);
      std::vector<int32_t> ids(static_cast<size_t>(m_in * K));
      for (int32_t i = 0; i < m_in * K; ++i) ids[static_cast<size_t>(i)] = (d * 11 + i) % 100;
      MuseArTreeExpandArgs a{};
      a.anchor_tok = 9;
      a.base_pos = 30;
      a.kv_pos_bias = -1;
      a.depth = d;
      a.m_in = m_in;
      a.k_top = K;
      a.n_expand = s64_d7.expand_count[d];
      a.max_nodes = 64;
      a.slot_rows = 64;
      a.hidden_dim = D;
      a.vocab_size = 100;
      a.greedy = 1;
      a.early_stop_depth = 2;
      a.write_verify_meta = kArExpandPostPrune |
                            ((d + 1 == s64_d7.n_depths) ? kArExpandWriteVerifySlots : 0);
      a.post_prune_keep = 32;
      a.temperature = 1.0f;
      a.top_p = 1.0f;
      a.early_stop_thresh = 0.04f;
      ssar_ar_expand_step_host(
          a, &st_es, lq.data(), ids.data(), h_buf.data(), next_h.data(),
          next_tok.data(), next_rope.data(), next_kv.data(), next_mask.data(),
          tok_out.data(), rope_out.data(), kv_out.data(), mask_out.data(),
          &vp_es, &es2, tail_pos.data(), &alive2);
      if (d == 2) assert(alive2 == 0 && es2 > 0 && es2 <= 16);
    }
    assert(alive2 == 0 && st_es.early_stopped == 1 && vp_es.n_nodes <= 16 && vp_es.n_nodes >= 2);
    MuseTreePlan es_plan{};
    es_plan.n_nodes = vp_es.n_nodes;
    es_plan.base_pos = 30;
    for (int32_t u = 0; u < es_plan.n_nodes; ++u) {
      es_plan.token_ids[u] = vp_es.token_ids[u];
      es_plan.parent_idx[u] = vp_es.parent[u];
    }
    assert(es_plan.rebuild_metadata() && es_plan.validate());
  }

  // 2. Full 64/64 exact parity (greedy & Coupled Gumbel-Max T=1.0) using V=64, D=7 post-pruned tree!
  const auto arch = make_tiny_arch();
  const auto m = make_tiny_model(arch, 12, false, 1001u, 2, {50, 51}, {500000.0f, 0.0f});
  const int32_t Dm = m.cfg.hidden_size;
  const int32_t f_in = m.cfg.fuser_in_dim();
  const int32_t V = arch.vocab_size;
  std::mt19937 rng(1002u);
  const auto embs = rand_vec(rng, static_cast<size_t>(V) * Dm, -1.0f, 1.0f);

  auto oracle_logits = [&](int32_t pos, int32_t tok, std::vector<float>& out) {
    out.resize(static_cast<size_t>(V));
    for (int32_t v = 0; v < V; ++v) {
      out[static_cast<size_t>(v)] = std::sin(0.31f * (pos + 1) + 1.17f * (tok + 1) + 0.59f * v) * 3.0f;
    }
  };
  auto oracle_tap = [&](int32_t pos, int32_t tok, std::vector<float>& out) {
    out.resize(static_cast<size_t>(f_in));
    for (int32_t i = 0; i < f_in; ++i) {
      out[static_cast<size_t>(i)] = std::cos(0.17f * (pos + 1) + 0.47f * (tok + 1) + 0.19f * i);
    }
  };

  auto run_mode = [&](bool greedy, uint64_t seed) {
    const std::vector<int32_t> prompt = {1, 3, 5, 7};
    std::vector<int32_t> base_seq;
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

    std::vector<HostKvRing> kvs(2);
    for (int32_t l = 0; l < 2; ++l) kvs[l].init(m.cfg.swa_window + 64, m.cfg.kv_dim());
    std::vector<float> tap_prev, tap_cur;
    oracle_tap(0, prompt[0], tap_prev);
    for (int32_t q = 1; q < static_cast<int32_t>(prompt.size()); ++q) {
      ssar_prefix_commit_host(m, tap_prev.data(), embs.data() + static_cast<size_t>(prompt[q]) * Dm, q, kvs);
      oracle_tap(q, prompt[q], tap_cur);
      tap_prev = tap_cur;
    }

    std::vector<int32_t> tree_seq;
    cur = base_seq[0];
    tree_seq.push_back(cur);
    pos = static_cast<int32_t>(prompt.size()) + 1;

    while (tree_seq.size() < 64u) {
      const int32_t base_pos = pos - 1;
      const int32_t kv_base = base_pos - 1;
      MuseArTreeStateDev st{};
      MuseTreeVerifyPlanDev vp{};
      int32_t es_flag = 0, alive_flag = 1;
      std::vector<float> hc(Dm), next_h(16 * Dm);
      ssar_fuser_fwd(m, tap_prev.data(), 1, hc.data());
      std::vector<int32_t> cur_toks = {cur}, cur_ropes = {base_pos}, cur_kvs = {kv_base};
      std::vector<uint64_t> cur_masks = {1ull};
      std::vector<int32_t> all_ropes(64, base_pos);
      std::vector<int32_t> tail_pos(64, base_pos - 1);
      std::vector<int32_t> tok_out(64, 0), rope_out(64, 0), kv_out(64, 0);
      std::vector<uint64_t> mask_out(64, 0ull);

      for (int32_t d = 0; d < s64_d7.n_depths; ++d) {
        const int32_t m_in = s64_d7.input_width[d];
        std::vector<float> h_draft(static_cast<size_t>(m_in * Dm));
        std::vector<float> lq(static_cast<size_t>(m_in * 8));
        std::vector<int32_t> d_ids(static_cast<size_t>(m_in * 8));
        if (alive_flag != 0) {
          for (int32_t ps = 0; ps < m_in; ++ps) {
            std::vector<float> r_in(Dm), d_lg(static_cast<size_t>(m.cfg.draft_vocab_size));
            ssar_fc_in_fwd(m, hc.data() + ps * Dm, embs.data() + static_cast<size_t>(cur_toks[ps]) * Dm, d == 0, 1, r_in.data());
            const int32_t tail_len = (d == 0) ? 1 : st.n_nodes;
            ssar_block_step_fwd_host(m, r_in.data(), cur_ropes[ps], kv_base, cur_kvs[ps],
                                     tail_len, cur_masks[ps], all_ropes.data(), kvs, h_draft.data() + ps * Dm);
            ssar_draft_logits_fwd_host(m, h_draft.data() + ps * Dm, 1, d_lg.data());
            ssar_topk_d2t_host(d_lg.data(), m.d2t.data(), m.cfg.draft_vocab_size, 8,
                               lq.data() + ps * 8, d_ids.data() + ps * 8);
          }
        }
        std::vector<int32_t> nt(16, 0), nr(16, 0), nk(16, 0);
        std::vector<uint64_t> nm(16, 0ull);
        MuseArTreeExpandArgs a{};
        a.anchor_tok = cur; a.base_pos = base_pos; a.kv_pos_bias = -1; a.depth = d;
        a.m_in = m_in; a.k_top = 8; a.n_expand = s64_d7.expand_count[d];
        a.max_nodes = 64; a.slot_rows = 64; a.hidden_dim = Dm; a.vocab_size = V;
        a.greedy = greedy ? 1 : 0; a.coupled_gumbel = greedy ? 0 : 1;
        a.early_stop_depth = -1;
        a.write_verify_meta = kArExpandPostPrune |
                              ((d + 1 == s64_d7.n_depths) ? kArExpandWriteVerifySlots : 0);
        a.post_prune_keep = 32;
        a.temperature = 1.0f; a.edge_sigma = 1.0f; a.top_p = 1.0f; a.gumbel_seed = seed;
        ssar_ar_expand_step_host(a, &st, lq.data(), d_ids.data(), h_draft.data(), next_h.data(),
                                 nt.data(), nr.data(), nk.data(), nm.data(),
                                 tok_out.data(), rope_out.data(), kv_out.data(), mask_out.data(),
                                 &vp, &es_flag, tail_pos.data(), &alive_flag);
        const int32_t ex = s64_d7.expand_count[d];
        hc.assign(next_h.begin(), next_h.begin() + static_cast<ptrdiff_t>(ex * Dm));
        cur_toks.assign(nt.begin(), nt.begin() + ex);
        cur_ropes.assign(nr.begin(), nr.begin() + ex);
        cur_kvs.assign(nk.begin(), nk.begin() + ex);
        cur_masks.assign(nm.begin(), nm.begin() + ex);
        for (int32_t u = 0; u < st.n_nodes; ++u) {
          if (d + 1 < s64_d7.n_depths) {
            assert(tail_pos[u] == (base_pos - 1) + st.node_depth[u]);
          }
          all_ropes[u] = base_pos + st.node_depth[u];
        }
      }

      MuseTreePlan plan{};
      plan.n_nodes = vp.n_nodes;
      plan.base_pos = base_pos;
      for (int32_t u = 0; u < plan.n_nodes; ++u) {
        plan.token_ids[u] = vp.token_ids[u];
        plan.parent_idx[u] = vp.parent[u];
      }
      assert(plan.rebuild_metadata() && plan.validate());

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
        ssar_prefix_commit_host(m, tap_prev.data(), embs.data() + static_cast<size_t>(tok_q) * Dm, q, kvs);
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

  run_mode(true, 777ull);
  run_mode(false, 20261226ull);
  std::printf("[SoloSpecAR] PASS: V=64 D=7 EAGLE-2/3 global best-first post-pruning, zero-sync alive_flag early-stop, 64/64 exact parity\n");
}

void test_batched_concurrency_c1_to_c96_cohorts() {
  // 1. Single-cohort batched schedules across C=1..64 and V=2..64 (ZERO C<=8 cap!).
  struct Case { int32_t C; int32_t V; int32_t D; };
  const Case cases[] = {
      {1, 64, 7}, {1, 64, 6}, {1, 32, 5}, {2, 32, 7}, {2, 32, 6},
      {4, 16, 6}, {8, 8, 5},  {12, 8, 4}, {12, 4, 3}, {16, 8, 4},
      {16, 4, 3}, {32, 4, 3}, {32, 2, 1}, {48, 4, 3}, {48, 2, 1},
      {64, 4, 3}, {64, 2, 1},
  };
  for (const auto& tc : cases) {
    const auto sc = plan_ar_tree_schedule(tc.C, tc.V, tc.D);
    assert(sc.n_depths >= 1 && sc.n_depths <= kMuseArMaxDepth);
    assert(sc.per_stream_nodes == tc.V);
    int32_t beam_nodes = 1;
    for (int32_t d = 0; d < sc.n_depths; ++d) {
      assert(sc.input_width[d] >= 1 && sc.input_width[d] <= kMuseArMaxWidthPerStream);
      assert(tc.C * sc.input_width[d] <= kMuseArMaxDraftBatch);
      if (tc.C >= 2) assert(sc.input_width[d] <= 8);
      assert(sc.expand_count[d] >= 1);
      if (d + 1 < sc.n_depths) beam_nodes += sc.expand_count[d];
    }
    assert(beam_nodes <= kMuseMaxTreeNodes);
    if (tc.V == 2) assert(sc.n_depths == 1 && sc.input_width[0] == 1 && sc.expand_count[0] == 1);
    if (tc.V == 4 && tc.D >= 3) assert(sc.n_depths == 3 && sc.input_width[0] == 1 && sc.input_width[1] == 1 && sc.input_width[2] == 1);
  }

  // 2. Cohort planning for C=1..96 (never dropping to 1.0 tok/step!).
  // Bucket 64: C=1..32 -> 1 cohort matching DFlash-2 exact shapes!
  {
    const int32_t cs[] = {1, 2, 4, 8, 12, 16, 32};
    const int32_t exp_v[] = {64, 32, 16, 8, 4, 4, 2};
    for (size_t i = 0; i < sizeof(cs) / sizeof(cs[0]); ++i) {
      const auto cp = plan_ar_tree_cohorts(cs[i], 64, 64);
      assert(cp.n_cohorts == 1 && cp.cohort_size[0] == cs[i] && cp.per_stream_nodes == exp_v[i]);
    }
  }
  // Bucket 256: C=48 -> 1 cohort V=4; C=64 -> 1 cohort V=4; C=96 -> 2 cohorts (48+48) V=4!
  {
    const auto cp48 = plan_ar_tree_cohorts(48, 64, 256);
    assert(cp48.n_cohorts == 1 && cp48.cohort_size[0] == 48 && cp48.per_stream_nodes == 4);

    const auto cp64 = plan_ar_tree_cohorts(64, 64, 256);
    assert(cp64.n_cohorts == 1 && cp64.cohort_size[0] == 64 && cp64.per_stream_nodes == 4);

    const auto cp96 = plan_ar_tree_cohorts(96, 64, 256);
    assert(cp96.n_cohorts == 2 && cp96.cohort_size[0] == 48 && cp96.cohort_size[1] == 48 && cp96.per_stream_nodes == 4);

    const auto cp96_128 = plan_ar_tree_cohorts(96, 64, 128);
    assert(cp96_128.n_cohorts == 2 && cp96_128.cohort_size[0] == 48 && cp96_128.cohort_size[1] == 48 && cp96_128.per_stream_nodes == 2);

    const auto cp96_64 = plan_ar_tree_cohorts(96, 64, 64);
    assert(cp96_64.n_cohorts == 3 && cp96_64.cohort_size[0] == 32 && cp96_64.cohort_size[1] == 32 &&
           cp96_64.cohort_size[2] == 32 && cp96_64.per_stream_nodes == 2);
  }
  std::printf("[SoloSpecAR] PASS: C=1..64 batched schedules (M<=128) & C=1..96 balanced speculative cohorts\n");
}

void test_two_tier_draft_head_slice_parity() {
  const auto arch = make_tiny_arch();
  const auto m = make_tiny_model(arch, 16, false, 1101u, 2, {50, 51}, {500000.0f, 0.0f});
  const int32_t Dm = m.cfg.hidden_size;
  const int32_t f_in = m.cfg.fuser_in_dim();
  const int32_t V = arch.vocab_size;
  constexpr int32_t kDeepV = 8;  // Mirrors 8192-row frequency slice of 16384+ draft_head at d >= 2!
  std::mt19937 rng(1102u);

  // Verify exact normalized log_q over v_active = 8 rows matches prefix slice of full draft_head.
  const auto h = rand_vec(rng, static_cast<size_t>(Dm), -1.0f, 1.0f);
  std::vector<float> lg_full(16), lg_slice(kDeepV);
  ssar_draft_logits_fwd_host(m, h.data(), 1, lg_full.data(), 0);
  ssar_draft_logits_fwd_host(m, h.data(), 1, lg_slice.data(), kDeepV);
  for (int32_t i = 0; i < kDeepV; ++i) assert(std::fabs(lg_full[i] - lg_slice[i]) < 1e-6f);

  std::vector<float> lq(kDeepV);
  std::vector<int32_t> ids(kDeepV);
  ssar_topk_d2t_host(lg_slice.data(), m.d2t.data(), kDeepV, kDeepV, lq.data(), ids.data());
  double psum = 0.0;
  for (int32_t i = 0; i < kDeepV; ++i) {
    psum += std::exp(static_cast<double>(lq[i]));
    assert(std::find(m.d2t.begin(), m.d2t.begin() + kDeepV, ids[i]) != m.d2t.begin() + kDeepV);
  }
  assert(std::fabs(psum - 1.0) < 1e-5);

  // End-to-end 64/64 lossless greedy & Coupled Gumbel-Max parity when d>=2 uses v_active=8 slice.
  const auto embs = rand_vec(rng, static_cast<size_t>(V) * Dm, -1.0f, 1.0f);
  auto oracle_logits = [&](int32_t pos, int32_t tok, std::vector<float>& out) {
    out.resize(static_cast<size_t>(V));
    for (int32_t v = 0; v < V; ++v) {
      out[static_cast<size_t>(v)] = std::sin(0.29f * (pos + 1) + 1.23f * (tok + 1) + 0.61f * v) * 3.0f;
    }
  };
  auto oracle_tap = [&](int32_t pos, int32_t tok, std::vector<float>& out) {
    out.resize(static_cast<size_t>(f_in));
    for (int32_t i = 0; i < f_in; ++i) {
      out[static_cast<size_t>(i)] = std::cos(0.13f * (pos + 1) + 0.61f * (tok + 1) + 0.23f * i);
    }
  };
  const auto sched = plan_ar_tree_schedule(1, 32, 5);
  for (bool greedy : {true, false}) {
    const uint64_t seed = greedy ? 42ull : 987654321ull;
    const std::vector<int32_t> prompt = {2, 4, 6, 8};
    std::vector<int32_t> base_seq;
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

    std::vector<HostKvRing> kvs(2);
    for (int32_t l = 0; l < 2; ++l) kvs[l].init(m.cfg.swa_window + 64, m.cfg.kv_dim());
    std::vector<float> tap_prev, tap_cur;
    oracle_tap(0, prompt[0], tap_prev);
    for (int32_t q = 1; q < static_cast<int32_t>(prompt.size()); ++q) {
      ssar_prefix_commit_host(m, tap_prev.data(), embs.data() + static_cast<size_t>(prompt[q]) * Dm, q, kvs);
      oracle_tap(q, prompt[q], tap_cur);
      tap_prev = tap_cur;
    }

    std::vector<int32_t> tree_seq = {base_seq[0]};
    cur = base_seq[0];
    pos = static_cast<int32_t>(prompt.size()) + 1;
    while (tree_seq.size() < 64u) {
      const int32_t base_pos = pos - 1;
      const int32_t kv_base = base_pos - 1;
      MuseArTreeStateDev st{};
      MuseTreeVerifyPlanDev vp{};
      std::vector<float> hc(Dm), next_h(16 * Dm);
      ssar_fuser_fwd(m, tap_prev.data(), 1, hc.data());
      std::vector<int32_t> cur_toks = {cur}, cur_ropes = {base_pos}, cur_kvs = {kv_base};
      std::vector<uint64_t> cur_masks = {1ull};
      std::vector<int32_t> all_ropes(32, base_pos);
      for (int32_t d = 0; d < sched.n_depths; ++d) {
        const int32_t m_in = sched.input_width[d];
        const int32_t v_act = (d >= 2) ? kDeepV : m.cfg.draft_vocab_size;
        std::vector<float> h_draft(static_cast<size_t>(m_in * Dm));
        std::vector<float> dlq(static_cast<size_t>(m_in * 8));
        std::vector<int32_t> dids(static_cast<size_t>(m_in * 8));
        for (int32_t ps = 0; ps < m_in; ++ps) {
          std::vector<float> r_in(Dm), d_lg(static_cast<size_t>(v_act));
          ssar_fc_in_fwd(m, hc.data() + ps * Dm, embs.data() + static_cast<size_t>(cur_toks[ps]) * Dm, d == 0, 1, r_in.data());
          ssar_block_step_fwd_host(m, r_in.data(), cur_ropes[ps], kv_base, cur_kvs[ps],
                                   (d == 0) ? 1 : st.n_nodes, cur_masks[ps], all_ropes.data(), kvs, h_draft.data() + ps * Dm);
          ssar_draft_logits_fwd_host(m, h_draft.data() + ps * Dm, 1, d_lg.data(), v_act);
          ssar_topk_d2t_host(d_lg.data(), m.d2t.data(), v_act, 8, dlq.data() + ps * 8, dids.data() + ps * 8);
        }
        std::vector<int32_t> nt(16, 0), nr(16, 0), nk(16, 0);
        std::vector<uint64_t> nm(16, 0ull);
        MuseArTreeExpandArgs a{};
        a.anchor_tok = cur; a.base_pos = base_pos; a.kv_pos_bias = -1; a.depth = d;
        a.m_in = m_in; a.k_top = 8; a.n_expand = sched.expand_count[d];
        a.max_nodes = 32; a.slot_rows = 32; a.hidden_dim = Dm; a.vocab_size = V;
        a.greedy = greedy ? 1 : 0; a.coupled_gumbel = greedy ? 0 : 1;
        a.early_stop_depth = -1; a.write_verify_meta = (d + 1 == sched.n_depths) ? 1 : 0;
        a.temperature = 1.0f; a.edge_sigma = 1.0f; a.top_p = 1.0f; a.gumbel_seed = seed;
        ssar_ar_expand_step_host(a, &st, dlq.data(), dids.data(), h_draft.data(), next_h.data(),
                                 nt.data(), nr.data(), nk.data(), nm.data(),
                                 nullptr, nullptr, nullptr, nullptr, &vp, nullptr);
        const int32_t ex = sched.expand_count[d];
        hc.assign(next_h.begin(), next_h.begin() + static_cast<ptrdiff_t>(ex * Dm));
        cur_toks.assign(nt.begin(), nt.begin() + ex);
        cur_ropes.assign(nr.begin(), nr.begin() + ex);
        cur_kvs.assign(nk.begin(), nk.begin() + ex);
        cur_masks.assign(nm.begin(), nm.begin() + ex);
        for (int32_t u = 0; u < st.n_nodes; ++u) all_ropes[u] = base_pos + st.node_depth[u];
      }
      MuseTreePlan plan{};
      plan.n_nodes = vp.n_nodes; plan.base_pos = base_pos;
      for (int32_t u = 0; u < plan.n_nodes; ++u) { plan.token_ids[u] = vp.token_ids[u]; plan.parent_idx[u] = vp.parent[u]; }
      assert(plan.rebuild_metadata() && plan.validate());
      std::vector<int32_t> sp_ids(static_cast<size_t>(plan.n_nodes * V));
      std::vector<float> sp_lg(static_cast<size_t>(plan.n_nodes * V));
      std::vector<int32_t> sp_cnt(static_cast<size_t>(plan.n_nodes), V);
      for (int32_t u = 0; u < plan.n_nodes; ++u) {
        oracle_logits(plan.logical_pos[u], plan.token_ids[u], lg);
        for (int32_t v = 0; v < V; ++v) { sp_ids[u * V + v] = v; sp_lg[u * V + v] = lg[v]; }
      }
      MuseTreeVerifySampling sv{};
      sv.eos_token_id = arch.eos_token_id; sv.eot_token_id = arch.eot_token_id;
      sv.max_accept = static_cast<int32_t>(64u - tree_seq.size());
      sv.temperature = greedy ? 0.0f : 1.0f; sv.top_p = 1.0f; sv.top_k = V;
      sv.greedy = greedy; sv.coupled_gumbel = !greedy; sv.gumbel_seed = seed;
      MuseTreeVerifySummary sum{};
      assert(verify_muse_tree_sparse_host(plan, sp_ids.data(), sp_lg.data(), sp_cnt.data(), V, sv, sum));
      for (int32_t i = 0; i < sum.keep_count; ++i) {
        const int32_t q = base_pos + i;
        const int32_t tok_q = (i == 0) ? cur : sum.emitted_tokens[i - 1];
        ssar_prefix_commit_host(m, tap_prev.data(), embs.data() + static_cast<size_t>(tok_q) * Dm, q, kvs);
        oracle_tap(q, tok_q, tap_cur);
        tap_prev = tap_cur;
      }
      for (int32_t i = 0; i < sum.n_sampled && tree_seq.size() < 64u; ++i) tree_seq.push_back(sum.emitted_tokens[i]);
      cur = tree_seq.back();
      pos = base_pos + sum.keep_count + 1;
    }
    assert(tree_seq.size() == 64u);
    for (size_t i = 0; i < 64u; ++i) assert(tree_seq[i] == base_seq[i]);
  }
  std::printf("[SoloSpecAR] PASS: 2-tier draft_head slice (d>=2 active vocab) normalized log_q & 64/64 exact parity\n");
}

void test_tail_pos_swa_window_and_fp16_kv_sizing() {
  // 1. Exact FP16 KV row sizing & arbitrary swa_window ring capacity (6, 64, 128, 256, 512).
  const size_t fp16_row_k = static_cast<size_t>(2) * 128u * sizeof(uint16_t);
  assert(fp16_row_k == 512u);  // 2 * 128 * 2 B = 512 B for K, 1,024 B/tok/layer for K+V!
  const int32_t swas[] = {6, 64, 128, 256, 512};
  for (int32_t w : swas) {
    const int32_t ring_cap = w + kMuseMaxTreeNodes;
    assert(ring_cap == w + 64);
    const size_t bytes_48_2l = static_cast<size_t>(48) * 2u * static_cast<size_t>(ring_cap) * (2u * fp16_row_k);
    if (w == 128) assert(bytes_48_2l == 18u * 1024u * 1024u);  // Exactly 18.0 MiB!
  }

  // 2. Latent D >= swa_window tail_pos SWA visibility fix (swa_window=6, D=7).
  const auto arch = make_tiny_arch();
  const auto m = make_tiny_model(arch, 12, false, 1201u, 1, {50}, {500000.0f});
  const int32_t Dm = m.cfg.hidden_size;
  const int32_t f_in = m.cfg.fuser_in_dim();
  std::mt19937 rng(1202u);
  const auto taps = rand_vec(rng, static_cast<size_t>(16) * f_in, -1.0f, 1.0f);
  const auto embs = rand_vec(rng, static_cast<size_t>(arch.vocab_size) * Dm, -1.0f, 1.0f);

  HostKvRing kv;
  kv.init(m.cfg.swa_window + 64, m.cfg.kv_dim());
  for (int32_t q = 1; q < 10; ++q) {
    ssar_prefix_commit_host(m, taps.data() + static_cast<size_t>(q - 1) * f_in,
                            embs.data() + static_cast<size_t>(q % arch.vocab_size) * Dm, q, kv);
  }

  // Simulate a 7-node chain (depths 0..6) rooted at base_pos=10 (kv_base=9):
  // Tail node u has logical pos 10 + u and lives at kv slot 9 + u.
  // At depth d = 6 (q_pos = 16, swa_window = 6):
  //   - Tail node 0 (k_pos = 10) has distance 16 - 10 = 6 >= swa_window -> MUST BE MASKED OUT!
  //   - Tail node 1 (k_pos = 11) has distance 16 - 11 = 5 <  swa_window -> MUST BE VISIBLE!
  const int32_t base_pos = 10;
  const int32_t kv_base = base_pos - 1;
  std::vector<int32_t> tail_ropes(7);
  for (int32_t u = 0; u < 7; ++u) tail_ropes[static_cast<size_t>(u)] = base_pos + u;
  std::vector<float> r_in(Dm, 0.25f), hd_ref(Dm), hd_mut0(Dm), hd_mut1(Dm);
  for (int32_t u = 0; u < 6; ++u) {
    const uint64_t mask = (1ull << (u + 1)) - 1ull;
    std::vector<float> tmp_out(Dm);
    ssar_block_step_fwd_host(m, r_in.data(), base_pos + u, kv_base, kv_base + u,
                             u + 1, mask, tail_ropes.data(), kv, tmp_out.data());
  }
  const uint64_t mask6 = (1ull << 7) - 1ull;  // All 7 chain nodes in ancestry!
  HostKvRing kv_snap = kv;
  ssar_block_step_fwd_host(m, r_in.data(), base_pos + 6, kv_base, kv_base + 6,
                           7, mask6, tail_ropes.data(), kv, hd_ref.data());

  // Mutate tail node 0 (outside SWA-6 from depth 6) -> zero change!
  HostKvRing kv_m0 = kv_snap;
  for (int32_t c = 0; c < m.cfg.kv_dim(); ++c) {
    kv_m0.k[static_cast<size_t>((kv_base % kv_m0.ring_cap) * m.cfg.kv_dim() + c)] += 500.0f;
    kv_m0.v[static_cast<size_t>((kv_base % kv_m0.ring_cap) * m.cfg.kv_dim() + c)] -= 500.0f;
  }
  ssar_block_step_fwd_host(m, r_in.data(), base_pos + 6, kv_base, kv_base + 6,
                           7, mask6, tail_ropes.data(), kv_m0, hd_mut0.data());
  for (int32_t c = 0; c < Dm; ++c) assert(std::fabs(hd_ref[c] - hd_mut0[c]) < 1e-6f);

  // Mutate tail node 1 (distance 5 < SWA-6 from depth 6) -> MUST change h_draft!
  HostKvRing kv_m1 = kv_snap;
  for (int32_t c = 0; c < m.cfg.kv_dim(); ++c) {
    kv_m1.v[static_cast<size_t>(((kv_base + 1) % kv_m1.ring_cap) * m.cfg.kv_dim() + c)] += 25.0f;
  }
  ssar_block_step_fwd_host(m, r_in.data(), base_pos + 6, kv_base, kv_base + 6,
                           7, mask6, tail_ropes.data(), kv_m1, hd_mut1.data());
  float d1 = 0.0f;
  for (int32_t c = 0; c < Dm; ++c) d1 += std::fabs(hd_ref[c] - hd_mut1[c]);
  assert(d1 > 1e-3f);

  // 3. Large SWA window (swa_window = 128) prefix commit + draft step sanity.
  auto arch128 = arch;
  arch128.sliding_window = 128;
  auto m128 = make_tiny_model(arch128, 12, false, 1203u, 2, {50, 51}, {500000.0f, 0.0f});
  assert(m128.cfg.swa_window == 128);
  std::vector<HostKvRing> kvs128(2);
  for (int32_t l = 0; l < 2; ++l) kvs128[l].init(m128.cfg.swa_window + 64, m128.cfg.kv_dim());
  const auto taps128 = rand_vec(rng, static_cast<size_t>(140) * f_in, -0.5f, 0.5f);
  for (int32_t q = 1; q < 140; ++q) {
    ssar_prefix_commit_host(m128, taps128.data() + static_cast<size_t>(q - 1) * f_in,
                            embs.data() + static_cast<size_t>(q % arch.vocab_size) * Dm, q, kvs128);
  }
  const int32_t pos140 = 140;
  std::vector<float> hd128(Dm);
  ssar_block_step_fwd_host(m128, r_in.data(), pos140, pos140 - 1, pos140 - 1,
                           1, 1ull, &pos140, kvs128, hd128.data());
  for (int32_t c = 0; c < Dm; ++c) assert(std::isfinite(hd128[c]));

  std::printf("[SoloSpecAR] PASS: exact FP16 KV sizing (1024 B/tok/L, 18 MiB @ 48L/swa128), swa=128 & D>=swa tail_pos visibility\n");
}

void test_non_post_prune_large_expand_and_small_bucket_cohorts() {
  // 1. Regression: D=1 (e={63}), D=2 (e={16, 47}), and D=6 (e={8,8,10,10,10,17}) where
  // final n_expand > kMuseArMaxWidthPerStream (16) must never overflow MuseArTreeStateDev::active_*[16].
  const int32_t Dm = 32;
  const int32_t V = 128;
  const int32_t base_pos = 12;
  for (bool with_nuc : {false, true}) {
    for (int32_t req_d : {1, 2, 6}) {
      const auto sched = plan_ar_tree_schedule(1, 64, req_d);
      assert(sched.n_depths == req_d);
      assert(sched.expand_count[req_d - 1] > kMuseArMaxWidthPerStream);
      const bool use_pp = (sched.n_depths >= 3);

      MuseArTreeStateDev st{};
      MuseTreeVerifyPlanDev vp{};
      int32_t es_flag = 0, alive_flag = 1;
      std::vector<int32_t> tail_pos(64, base_pos - 1);
      std::vector<int32_t> tok_out(64, 0), rope_out(64, 0), kv_out(64, 0);
      std::vector<uint64_t> mask_out(64, 0ull);

      for (int32_t d = 0; d < sched.n_depths; ++d) {
        const int32_t m_in = sched.input_width[d];
        const int32_t k_top = (req_d == 1) ? 32 : 16;
        const bool is_last = (d + 1 == sched.n_depths);
        std::vector<float> h_draft(static_cast<size_t>(m_in * Dm), 0.1f);
        std::vector<float> lq(static_cast<size_t>(m_in * k_top));
        std::vector<int32_t> ids(static_cast<size_t>(m_in * k_top));
        for (int32_t p = 0; p < m_in; ++p) {
          for (int32_t k = 0; k < k_top; ++k) {
            lq[static_cast<size_t>(p * k_top + k)] = -0.15f * static_cast<float>(k + 1) - 0.03f * static_cast<float>(p);
            ids[static_cast<size_t>(p * k_top + k)] = (p * 7 + k + 3) % V;
          }
        }
        const int32_t next_cap = is_last ? 1 : sched.expand_count[d];
        std::vector<float> next_h(static_cast<size_t>(next_cap * Dm), 0.0f);
        std::vector<int32_t> nt(static_cast<size_t>(next_cap), 0), nr(static_cast<size_t>(next_cap), 0), nk(static_cast<size_t>(next_cap), 0);
        std::vector<uint64_t> nm(static_cast<size_t>(next_cap), 0ull);

        MuseArTreeExpandArgs a{};
        a.anchor_tok = 2;
        a.base_pos = base_pos;
        a.kv_pos_bias = -1;
        a.depth = d;
        a.m_in = m_in;
        a.k_top = k_top;
        a.n_expand = sched.expand_count[d];
        a.max_nodes = 64;
        a.slot_rows = 64;
        a.hidden_dim = Dm;
        a.vocab_size = V;
        a.greedy = 0;
        a.coupled_gumbel = 1;
        a.early_stop_depth = -1;
        a.write_verify_meta = (use_pp ? kArExpandPostPrune : 0) | (is_last ? kArExpandWriteVerifySlots : 0);
        a.post_prune_keep = use_pp ? std::max<int32_t>(a.n_expand, 32) : 0;
        a.temperature = 0.8f;
        a.edge_sigma = 1.0f;
        a.top_p = with_nuc ? 0.95f : 1.0f;
        a.min_p = with_nuc ? 0.01f : 0.0f;
        a.gumbel_seed = 424242ull + static_cast<uint64_t>(req_d);

        ssar_ar_expand_step_host(
            a, &st, lq.data(), ids.data(),
            is_last ? nullptr : h_draft.data(),
            is_last ? nullptr : next_h.data(),
            is_last ? nullptr : nt.data(),
            is_last ? nullptr : nr.data(),
            is_last ? nullptr : nk.data(),
            is_last ? nullptr : nm.data(),
            tok_out.data(), rope_out.data(), kv_out.data(), mask_out.data(),
            &vp, &es_flag, tail_pos.data(), &alive_flag);
        assert(st.active_count >= 0 && st.active_count <= kMuseArMaxWidthPerStream);
      }

      const int32_t expected_n = (req_d == 1) ? 33 : 64;  // D=1 has 1 parent * k_top=32 -> 1 + 32 = 33
      if (!with_nuc) {
        assert(vp.n_nodes == expected_n);
      } else {
        assert((req_d == 1) ? (vp.n_nodes >= 8 && vp.n_nodes <= expected_n)
                            : (vp.n_nodes > 1 + kMuseArMaxWidthPerStream && vp.n_nodes <= expected_n));
      }
      assert(st.n_nodes == vp.n_nodes);
      MuseTreePlan plan{};
      plan.n_nodes = vp.n_nodes;
      plan.base_pos = base_pos;
      for (int32_t u = 0; u < plan.n_nodes; ++u) {
        plan.token_ids[u] = vp.token_ids[u];
        plan.parent_idx[u] = vp.parent[u];
        if (u > 0) assert(plan.parent_idx[u] >= 0 && plan.parent_idx[u] < u);
      }
      assert(plan.rebuild_metadata() && plan.validate());
    }
  }

  // 2. Small verify bucket (target_bucket = 16) cohort ceiling: 8 cohorts * (8 streams * V=2) = C=64 max.
  const auto p64_b16 = plan_ar_tree_cohorts(64, 64, 16);
  assert(p64_b16.n_cohorts == 8 && p64_b16.per_stream_nodes == 2);
  for (int32_t k = 0; k < p64_b16.n_cohorts; ++k) {
    assert(p64_b16.cohort_size[k] == 8);
  }
  const auto p65_b16 = plan_ar_tree_cohorts(65, 64, 16);
  assert(p65_b16.n_cohorts == 0);
  std::printf("[SoloSpecAR] PASS: D=1/D=2/D=6 large final n_expand (>16) bounds safety & bucket=16 cohort ceiling\n");
}

void test_wide_front_v32_schedules_and_batched_invariants() {
  // 1. Explicit wide-front (C=1, V=32, D=6) schedule: expand={6,8,8,4,3,2}, input={1,6,8,8,4,3}, total=32.
  const auto s32_d6 = plan_ar_tree_schedule(1, 32, 6);
  assert(s32_d6.n_depths == 6 && s32_d6.per_stream_nodes == 32);
  const int32_t exp_in6[6] = {1, 6, 8, 8, 4, 3};
  const int32_t exp_ex6[6] = {6, 8, 8, 4, 3, 2};
  int32_t sum6 = 0;
  for (int32_t d = 0; d < 6; ++d) {
    assert(s32_d6.input_width[d] == exp_in6[d]);
    assert(s32_d6.expand_count[d] == exp_ex6[d]);
    assert(s32_d6.expand_count[d] <= kMuseArMaxWidthPerStream);
    assert(s32_d6.input_width[d] <= kMuseArMaxDraftBatch);
    sum6 += s32_d6.expand_count[d];
  }
  assert(1 + sum6 == 32);

  // 2. Explicit wide-front (C=1, V=32, D=7) schedule: expand={6,8,6,4,3,2,2}, input={1,6,8,6,4,3,2}, total=32.
  const auto s32_d7 = plan_ar_tree_schedule(1, 32, 7);
  assert(s32_d7.n_depths == 7 && s32_d7.per_stream_nodes == 32);
  const int32_t exp_in7[7] = {1, 6, 8, 6, 4, 3, 2};
  const int32_t exp_ex7[7] = {6, 8, 6, 4, 3, 2, 2};
  int32_t sum7 = 0;
  for (int32_t d = 0; d < 7; ++d) {
    assert(s32_d7.input_width[d] == exp_in7[d]);
    assert(s32_d7.expand_count[d] == exp_ex7[d]);
    assert(s32_d7.expand_count[d] <= kMuseArMaxWidthPerStream);
    assert(s32_d7.input_width[d] <= kMuseArMaxDraftBatch);
    sum7 += s32_d7.expand_count[d];
  }
  assert(1 + sum7 == 32);

  // 3. End-to-end host tree expand verification for both wide-front V=32 D=6 and D=7 schedules.
  for (int32_t req_d : {6, 7}) {
    const auto sched = plan_ar_tree_schedule(1, 32, req_d);
    constexpr int32_t Dm = 8;
    constexpr int32_t K = 16;
    constexpr int32_t V = 64;
    MuseArTreeStateDev st{};
    MuseTreeVerifyPlanDev vp{};
    int32_t es_flag = 0;
    int32_t alive_flag = 1;
    std::vector<int32_t> tok_out(32, 0), rope_out(32, 0), kv_out(32, 0), tail_pos(32, 0);
    std::vector<uint64_t> mask_out(32, 0ull);
    for (int32_t d = 0; d < sched.n_depths; ++d) {
      const int32_t m_in = sched.input_width[d];
      const bool is_last = (d + 1 == sched.n_depths);
      std::vector<float> h_draft(static_cast<size_t>(m_in * Dm), 0.25f);
      std::vector<float> lq(static_cast<size_t>(m_in * K));
      std::vector<int32_t> ids(static_cast<size_t>(m_in * K));
      for (int32_t p = 0; p < m_in; ++p) {
        for (int32_t k = 0; k < K; ++k) {
          lq[static_cast<size_t>(p * K + k)] = -0.12f * static_cast<float>(k + 1) - 0.04f * static_cast<float>(p);
          ids[static_cast<size_t>(p * K + k)] = (d * 13 + p * 5 + k + 1) % V;
        }
      }
      const int32_t next_cap = is_last ? 1 : sched.expand_count[d];
      std::vector<float> next_h(static_cast<size_t>(next_cap * Dm), 0.0f);
      std::vector<int32_t> nt(static_cast<size_t>(next_cap), 0), nr(static_cast<size_t>(next_cap), 0), nk(static_cast<size_t>(next_cap), 0);
      std::vector<uint64_t> nm(static_cast<size_t>(next_cap), 0ull);

      MuseArTreeExpandArgs a{};
      a.anchor_tok = 3;
      a.base_pos = 16;
      a.kv_pos_bias = -1;
      a.depth = d;
      a.m_in = m_in;
      a.k_top = K;
      a.n_expand = sched.expand_count[d];
      a.max_nodes = 32;
      a.slot_rows = 32;
      a.hidden_dim = Dm;
      a.vocab_size = V;
      a.greedy = 1;
      a.coupled_gumbel = 0;
      a.early_stop_depth = -1;
      a.write_verify_meta = kArExpandPostPrune | (is_last ? kArExpandWriteVerifySlots : 0);
      a.post_prune_keep = std::max<int32_t>(a.n_expand, 31);
      a.temperature = 1.0f;
      a.edge_sigma = 1.0f;
      a.top_p = 1.0f;
      a.min_p = 0.0f;
      a.gumbel_seed = 777ull + static_cast<uint64_t>(req_d);

      ssar_ar_expand_step_host(
          a, &st, lq.data(), ids.data(),
          is_last ? nullptr : h_draft.data(),
          is_last ? nullptr : next_h.data(),
          is_last ? nullptr : nt.data(),
          is_last ? nullptr : nr.data(),
          is_last ? nullptr : nk.data(),
          is_last ? nullptr : nm.data(),
          tok_out.data(), rope_out.data(), kv_out.data(), mask_out.data(),
          &vp, &es_flag, tail_pos.data(), &alive_flag);
    }
    assert(st.n_nodes == 32 && vp.n_nodes == 32);
    MuseTreePlan plan{};
    plan.n_nodes = vp.n_nodes;
    plan.base_pos = 16;
    for (int32_t u = 0; u < plan.n_nodes; ++u) {
      plan.token_ids[u] = vp.token_ids[u];
      plan.parent_idx[u] = vp.parent[u];
    }
    assert(plan.rebuild_metadata() && plan.validate());
  }

  // 4. Exhaustive C=1..64, V in {2,4,8,16,32,64}, D=1..7 invariants including C>1 input_width<=8.
  for (int32_t C = 1; C <= kMuseMaxTreeStreams; ++C) {
    for (int32_t V : {2, 4, 8, 16, 32, 64}) {
      if (C > 1 && C * V > kMuseMaxVerifyRows) continue;
      for (int32_t D = 1; D <= kMuseArMaxDepth; ++D) {
        const auto sc = plan_ar_tree_schedule(C, V, D);
        assert(sc.n_depths >= 1 && sc.n_depths <= D);
        int32_t total = 1;
        for (int32_t d = 0; d < sc.n_depths; ++d) {
          assert(sc.input_width[d] >= 1);
          assert(sc.input_width[d] <= kMuseArMaxWidthPerStream);
          assert(C * sc.input_width[d] <= kMuseArMaxDraftBatch);
          if (C > 1) assert(sc.input_width[d] <= 8);
          if (d == 0) assert(sc.input_width[d] == 1);
          else assert(sc.input_width[d] == sc.expand_count[d - 1]);
          assert(sc.expand_count[d] >= 1);
          total += sc.expand_count[d];
        }
        assert(total == sc.per_stream_nodes && total <= V);
      }
    }
  }
  std::printf("[SoloSpecAR] PASS: wide-front (C=1,V=32,D=6/7) schedules & exhaustive C>1 input_width<=8 invariants\n");
}

}  // namespace

int main() {
  test_gguf_wire_contract();
  test_norms_fc_in_and_d2t();
  test_prefix_kv_alignment_and_swa_window();
  test_schedules_expand_gumbel_and_early_stop();
  test_end_to_end_64_parity();
  test_fuser_last_tap_skip_and_nope();
  test_two_layer_rope_nope_wire_and_64_parity();
  test_wire_vtype_and_expand_nucleus_padding();
  test_eagle3_v64_d7_post_prune_and_early_stop();
  test_batched_concurrency_c1_to_c96_cohorts();
  test_two_tier_draft_head_slice_parity();
  test_tail_pos_swa_window_and_fp16_kv_sizing();
  test_non_post_prune_large_expand_and_small_bucket_cohorts();
  test_wide_front_v32_schedules_and_batched_invariants();
  std::printf("[SoloSpecAR] ALL TESTS PASSED\n");
  return 0;
}
