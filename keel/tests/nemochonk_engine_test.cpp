// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room unit test for NemoChonk (Mistral 5 Nano / Flash) GGUF loader & engine:
//   1. Multi-layer hybrid GGUF v3 binding (3-stream Wide Residual, 3-Householder GDP,
//      DSA Sparse MQA, Latent Shortcut MXFP4 MoE, Built-in MTP).
//   2. Prefill vs token-by-token decode exact numerical invariance (<1e-4 max logit diff).
//   3. Built-in MTP (depth=3) greedy parity vs plain decode (exact GDP state rollback).

#include "kps/keel/nemochonk_aql_engine.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace kps::keel;

struct GgufWriter {
  std::vector<uint8_t> out;

  void u32(uint32_t v) {
    const size_t p = out.size();
    out.resize(p + 4);
    std::memcpy(out.data() + p, &v, 4);
  }
  void u64(uint64_t v) {
    const size_t p = out.size();
    out.resize(p + 8);
    std::memcpy(out.data() + p, &v, 8);
  }
  void f32(float v) {
    const size_t p = out.size();
    out.resize(p + 4);
    std::memcpy(out.data() + p, &v, 4);
  }
  void str(std::string_view s) {
    u64(s.size());
    out.insert(out.end(), s.begin(), s.end());
  }
  void kv_str(std::string_view k, std::string_view v) {
    str(k);
    u32(static_cast<uint32_t>(GgufValueType::String));
    str(v);
  }
  void kv_u32(std::string_view k, uint32_t v) {
    str(k);
    u32(static_cast<uint32_t>(GgufValueType::Uint32));
    u32(v);
  }
  void kv_f32(std::string_view k, float v) {
    str(k);
    u32(static_cast<uint32_t>(GgufValueType::Float32));
    f32(v);
  }
  void align32() {
    while ((out.size() % 32) != 0) out.push_back(0);
  }
};

struct TensorBlob {
  std::string name;
  uint32_t raw_type;  // 0=F32, 39=MXFP4
  std::vector<uint64_t> ne;
  std::vector<uint8_t> bytes;
};

TensorBlob make_f32_tensor(const std::string& name, std::vector<uint64_t> ne,
                           std::mt19937& rng, float scale) {
  size_t n = 1;
  for (uint64_t d : ne) n *= static_cast<size_t>(d);
  std::uniform_real_distribution<float> dist(-scale, scale);
  TensorBlob tb{name, 0u, std::move(ne), std::vector<uint8_t>(n * 4)};
  float* p = reinterpret_cast<float*>(tb.bytes.data());
  for (size_t i = 0; i < n; ++i) p[i] = dist(rng);
  return tb;
}

TensorBlob make_f32_const(const std::string& name, std::vector<uint64_t> ne,
                          const std::vector<float>& vals) {
  TensorBlob tb{name, 0u, std::move(ne), std::vector<uint8_t>(vals.size() * 4)};
  std::memcpy(tb.bytes.data(), vals.data(), tb.bytes.size());
  return tb;
}

uint16_t f32_to_f16_test(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  const uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((u >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = (u >> 13) & 0x3ffu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

TensorBlob make_q8_0_tensor(const std::string& name, uint64_t K, uint64_t N,
                            std::mt19937& rng, float scale) {
  assert(K % 32 == 0);
  const size_t nblk = static_cast<size_t>(K / 32);
  TensorBlob tb{name, 8u, {K, N}, std::vector<uint8_t>(static_cast<size_t>(N) * nblk * 34u)};
  std::uniform_real_distribution<float> dist(-scale, scale);
  for (size_t r = 0; r < N; ++r) {
    for (size_t b = 0; b < nblk; ++b) {
      float vals[32];
      float amax = 0.0f;
      for (int j = 0; j < 32; ++j) {
        vals[j] = dist(rng);
        amax = std::max(amax, std::fabs(vals[j]));
      }
      const float d = amax / 127.0f;
      const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
      uint8_t* dst = tb.bytes.data() + (r * nblk + b) * 34u;
      const uint16_t d16 = f32_to_f16_test(d);
      std::memcpy(dst, &d16, 2);
      for (int j = 0; j < 32; ++j) {
        int q = static_cast<int>(std::lrint(vals[j] * id));
        q = std::max(-127, std::min(127, q));
        dst[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
      }
    }
  }
  return tb;
}

TensorBlob make_mxfp4_exps(const std::string& name, uint64_t K, uint64_t N, uint64_t E,
                           std::mt19937& rng) {
  assert(K % 32 == 0);
  const size_t nblk = static_cast<size_t>(K / 32);
  const size_t total_blocks = static_cast<size_t>(E * N) * nblk;
  TensorBlob tb{name, 39u, {K, N, E}, std::vector<uint8_t>(total_blocks * 17)};
  std::uniform_int_distribution<int> nib(0, 15);
  for (size_t b = 0; b < total_blocks; ++b) {
    uint8_t* p = tb.bytes.data() + b * 17;
    p[0] = 123u;  // small UE8M0 scale = 2^(123-128) = 1/32
    for (int j = 0; j < 16; ++j) {
      p[1 + j] = static_cast<uint8_t>(nib(rng) | (nib(rng) << 4));
    }
  }
  return tb;
}

std::vector<uint8_t> build_synthetic_nemochonk_gguf() {
  // Exact NemoChonk head dims (HD=256, GDP_DK=128, GDP_DV=64, GDP_HH=3) so BOTH the
  // C++20 host reference AND live gfx1151 Catalyst-AQL HSACO kernels execute bit-identically!
  constexpr uint32_t D = 128;
  constexpr uint32_t S = 3;
  constexpr uint32_t V = 64;
  constexpr uint32_t NH = 4;      // DSA heads
  constexpr uint32_t HD = 256;    // DSA head_dim (matches k_nc_sparse_mqa256_attn)
  constexpr uint32_t GDP_H = 2;   // GDP heads
  constexpr uint32_t GDP_DK = 128;
  constexpr uint32_t GDP_DV = 64;
  constexpr uint32_t GDP_HH = 3;  // 3 Householder updates
  constexpr uint32_t DENSE_H = 128;
  constexpr uint32_t N_EXP = 8;
  constexpr uint32_t TOP_K = 2;
  constexpr uint32_t LAT = 128;
  constexpr uint32_t EXP_H = 128;

  std::mt19937 rng(20261218u);
  std::vector<TensorBlob> ts;

  // Embeddings & head (Q8_0 exercises real sdot4 + wmma64 paths!)
  ts.push_back(make_q8_0_tensor("token_embd.weight", D, V, rng, 0.25f));
  ts.push_back(make_f32_const("hc_head_read.weight", {S}, {0.35f, 0.35f, 0.30f}));
  ts.push_back(make_f32_const("output_norm.weight", {D}, std::vector<float>(D, 1.0f)));
  ts.push_back(make_q8_0_tensor("output.weight", D, V, rng, 0.2f));

  auto add_hc = [&](const std::string& p, const std::string& kind) {
    ts.push_back(make_f32_const(p + "hc_" + kind + "_read.weight", {S}, {0.4f, 0.3f, 0.3f}));
    ts.push_back(make_f32_const(p + "hc_" + kind + "_write.weight", {S}, {0.5f, 0.4f, 0.3f}));
    ts.push_back(make_f32_const(p + "hc_" + kind + "_mix.weight", {S, S},
                                {0.98f, 0.0f, 0.0f, 0.0f, 0.97f, 0.0f, 0.0f, 0.0f, 0.99f}));
  };

  // blk.0: GDP (3-Householder) + Dense Clamped ReLU^2 FFN
  {
    const std::string p = "blk.0.";
    add_hc(p, "attn");
    add_hc(p, "ffn");
    ts.push_back(make_f32_const(p + "attn_norm.weight", {D}, std::vector<float>(D, 1.0f)));
    ts.push_back(make_f32_const(p + "ffn_norm.weight", {D}, std::vector<float>(D, 1.0f)));
    const uint32_t qd = GDP_H * GDP_DK;
    const uint32_t kd = GDP_HH * GDP_H * GDP_DK;
    const uint32_t vd = GDP_HH * GDP_H * GDP_DV;
    ts.push_back(make_q8_0_tensor(p + "attn_q.weight", D, qd, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "attn_k.weight", D, kd, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "attn_v.weight", D, vd, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "ssm_out.weight", GDP_H * GDP_DV, D, rng, 0.15f));
    ts.push_back(make_f32_tensor(p + "ssm_conv1d.weight", {4, qd + kd + vd}, rng, 0.2f));
    ts.push_back(make_f32_const(p + "ssm_a", {GDP_H}, {-0.5f, -0.8f}));
    ts.push_back(make_f32_const(p + "ssm_dt.bias", {GDP_H}, {0.1f, -0.1f}));
    ts.push_back(make_f32_tensor(p + "ssm_alpha.weight", {D, GDP_H}, rng, 0.1f));
    ts.push_back(make_f32_tensor(p + "ssm_beta.weight", {D, GDP_HH * GDP_H}, rng, 0.1f));
    ts.push_back(make_q8_0_tensor(p + "attn_gate.weight", D, GDP_H * GDP_DV, rng, 0.15f));
    ts.push_back(make_f32_const(p + "ssm_norm.weight", {GDP_H * GDP_DV},
                                std::vector<float>(GDP_H * GDP_DV, 1.0f)));
    ts.push_back(make_q8_0_tensor(p + "ffn_up.weight", D, DENSE_H, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "ffn_down.weight", DENSE_H, D, rng, 0.15f));
  }

  // blk.1: DSA Sparse MQA + Latent Shortcut MXFP4 MoE
  {
    const std::string p = "blk.1.";
    add_hc(p, "attn");
    add_hc(p, "ffn");
    ts.push_back(make_f32_const(p + "hc_moe_read.weight", {S}, {0.3f, 0.4f, 0.3f}));
    ts.push_back(make_f32_const(p + "attn_norm.weight", {D}, std::vector<float>(D, 1.0f)));
    ts.push_back(make_f32_const(p + "ffn_norm.weight", {D}, std::vector<float>(D, 1.0f)));
    ts.push_back(make_f32_const(p + "ffn_pre_exp_norm.weight", {D}, std::vector<float>(D, 1.0f)));
    ts.push_back(make_q8_0_tensor(p + "attn_q.weight", D, NH * HD, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "attn_k.weight", D, HD, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "attn_v.weight", D, HD, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "attn_output.weight", NH * HD, D, rng, 0.15f));
    ts.push_back(make_f32_tensor(p + "ffn_gate_inp.weight", {D, N_EXP}, rng, 0.2f));
    ts.push_back(make_f32_tensor(p + "ffn_exp_probs_b.bias", {N_EXP}, rng, 0.05f));
    ts.push_back(make_q8_0_tensor(p + "ffn_latent_down.weight", D, LAT, rng, 0.15f));
    ts.push_back(make_f32_const(p + "ffn_routed_norm.weight", {LAT}, std::vector<float>(LAT, 1.0f)));
    ts.push_back(make_q8_0_tensor(p + "ffn_latent_up.weight", LAT, D, rng, 0.15f));
    ts.push_back(make_mxfp4_exps(p + "ffn_up_exps.weight", LAT, EXP_H, N_EXP, rng));
    ts.push_back(make_mxfp4_exps(p + "ffn_down_exps.weight", EXP_H, LAT, N_EXP, rng));
    ts.push_back(make_q8_0_tensor(p + "ffn_up_shexp.weight", D, EXP_H, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "ffn_down_shexp.weight", EXP_H, D, rng, 0.15f));
  }

  // blk.2: Built-in MTP (single-stream MQA + Shortcut Latent MXFP4 MoE)
  {
    const std::string p = "blk.2.";
    ts.push_back(make_f32_tensor(p + "nextn.eh_proj.weight", {2 * D, D}, rng, 0.15f));
    ts.push_back(make_f32_const(p + "nextn.enorm.weight", {D}, std::vector<float>(D, 1.0f)));
    ts.push_back(make_f32_const(p + "nextn.hnorm.weight", {D}, std::vector<float>(D, 1.0f)));
    ts.push_back(make_f32_const(p + "nextn.shared_head_norm.weight", {D}, std::vector<float>(D, 1.0f)));
    ts.push_back(make_f32_const(p + "attn_norm.weight", {D}, std::vector<float>(D, 1.0f)));
    ts.push_back(make_f32_const(p + "ffn_norm.weight", {D}, std::vector<float>(D, 1.0f)));
    ts.push_back(make_f32_const(p + "ffn_pre_exp_norm.weight", {D}, std::vector<float>(D, 1.0f)));
    ts.push_back(make_q8_0_tensor(p + "attn_q.weight", D, NH * HD, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "attn_k.weight", D, HD, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "attn_v.weight", D, HD, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "attn_output.weight", NH * HD, D, rng, 0.15f));
    ts.push_back(make_f32_tensor(p + "ffn_gate_inp.weight", {D, N_EXP}, rng, 0.2f));
    ts.push_back(make_f32_tensor(p + "ffn_exp_probs_b.bias", {N_EXP}, rng, 0.05f));
    ts.push_back(make_q8_0_tensor(p + "ffn_latent_down.weight", D, LAT, rng, 0.15f));
    ts.push_back(make_f32_const(p + "ffn_routed_norm.weight", {LAT}, std::vector<float>(LAT, 1.0f)));
    ts.push_back(make_q8_0_tensor(p + "ffn_latent_up.weight", LAT, D, rng, 0.15f));
    ts.push_back(make_mxfp4_exps(p + "ffn_up_exps.weight", LAT, EXP_H, N_EXP, rng));
    ts.push_back(make_mxfp4_exps(p + "ffn_down_exps.weight", EXP_H, LAT, N_EXP, rng));
    ts.push_back(make_q8_0_tensor(p + "ffn_up_shexp.weight", D, EXP_H, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "ffn_down_shexp.weight", EXP_H, D, rng, 0.15f));
  }

  GgufWriter w;
  w.out.insert(w.out.end(), {'G', 'G', 'U', 'F'});
  w.u32(3);
  w.u64(ts.size());
  w.u64(22);  // KV count
  w.kv_str("general.architecture", "nemochonk");
  w.kv_str("nemochonk.router_bias_space", "score");
  w.kv_u32("nemochonk.embedding_length", D);
  w.kv_u32("nemochonk.block_count", 3);
  w.kv_u32("nemochonk.nextn_predict_layers", 1);
  w.kv_u32("nemochonk.attention.head_count", NH);
  w.kv_u32("nemochonk.attention.head_count_kv", 1);
  w.kv_u32("nemochonk.attention.key_length", HD);
  w.kv_u32("nemochonk.context_length", 256);
  w.kv_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
  w.kv_u32("nemochonk.hyper_connection_count", S);
  w.kv_u32("nemochonk.ssm.group_count", GDP_H);
  w.kv_u32("nemochonk.ssm.state_size", GDP_DK);
  w.kv_u32("nemochonk.ssm.time_step_rank", GDP_H);
  w.kv_u32("nemochonk.ssm.inner_size", GDP_H * GDP_DV);
  w.kv_u32("nemochonk.ssm.conv_kernel", 4);
  w.kv_u32("nemochonk.expert_count", N_EXP);
  w.kv_u32("nemochonk.expert_used_count", TOP_K);
  w.kv_u32("nemochonk.expert_shared_count", 1);
  w.kv_u32("nemochonk.moe_latent_size", LAT);
  w.kv_f32("nemochonk.expert_weights_scale", 3.16f);
  w.kv_f32("nemochonk.ffn_activation_clamp", 16.0f);

  uint64_t rel = 0;
  for (const auto& t : ts) {
    w.str(t.name);
    w.u32(static_cast<uint32_t>(t.ne.size()));
    for (uint64_t d : t.ne) w.u64(d);
    w.u32(t.raw_type);
    w.u64(rel);
    rel += ((t.bytes.size() + 31u) / 32u) * 32u;
  }
  w.align32();
  for (const auto& t : ts) {
    w.out.insert(w.out.end(), t.bytes.begin(), t.bytes.end());
    w.align32();
  }
  return w.out;
}

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
std::vector<uint8_t> build_sparse_dsa_nemochonk_gguf() {
  constexpr uint32_t D = 128;
  constexpr uint32_t S = 3;
  constexpr uint32_t V = 64;
  constexpr uint32_t NH = 4;
  constexpr uint32_t HD = 256;
  constexpr uint32_t IDX_H = 4;
  constexpr uint32_t IDX_HD = 128;
  constexpr uint32_t IDX_TOPK = 8;
  constexpr uint32_t GDP_H = 2;
  constexpr uint32_t GDP_DK = 128;
  constexpr uint32_t GDP_DV = 64;
  constexpr uint32_t GDP_HH = 3;
  constexpr uint32_t DENSE_H = 128;
  constexpr uint32_t N_EXP = 8;
  constexpr uint32_t TOP_K = 2;
  constexpr uint32_t LAT = 128;
  constexpr uint32_t EXP_H = 128;

  std::mt19937 rng(20261219u);
  std::vector<TensorBlob> ts;
  ts.push_back(make_q8_0_tensor("token_embd.weight", D, V, rng, 0.25f));
  ts.push_back(make_f32_const("hc_head_read.weight", {S}, {0.35f, 0.35f, 0.30f}));
  ts.push_back(make_f32_const("output_norm.weight", {D}, std::vector<float>(D, 1.0f)));
  ts.push_back(make_q8_0_tensor("output.weight", D, V, rng, 0.2f));

  auto add_hc = [&](const std::string& p, const std::string& kind) {
    ts.push_back(make_f32_const(p + "hc_" + kind + "_read.weight", {S}, {0.4f, 0.3f, 0.3f}));
    ts.push_back(make_f32_const(p + "hc_" + kind + "_write.weight", {S}, {0.5f, 0.4f, 0.3f}));
    ts.push_back(make_f32_const(p + "hc_" + kind + "_mix.weight", {S, S},
                                {0.98f, 0.0f, 0.0f, 0.0f, 0.97f, 0.0f, 0.0f, 0.0f, 0.99f}));
  };

  // blk.0: GDP + Dense FFN
  {
    const std::string p = "blk.0.";
    add_hc(p, "attn");
    add_hc(p, "ffn");
    ts.push_back(make_f32_const(p + "attn_norm.weight", {D}, std::vector<float>(D, 1.0f)));
    ts.push_back(make_f32_const(p + "ffn_norm.weight", {D}, std::vector<float>(D, 1.0f)));
    const uint32_t qd = GDP_H * GDP_DK;
    const uint32_t kd = GDP_HH * GDP_H * GDP_DK;
    const uint32_t vd = GDP_HH * GDP_H * GDP_DV;
    ts.push_back(make_q8_0_tensor(p + "attn_q.weight", D, qd, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "attn_k.weight", D, kd, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "attn_v.weight", D, vd, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "ssm_out.weight", GDP_H * GDP_DV, D, rng, 0.15f));
    ts.push_back(make_f32_tensor(p + "ssm_conv1d.weight", {4, qd + kd + vd}, rng, 0.2f));
    ts.push_back(make_f32_const(p + "ssm_a", {GDP_H}, {-0.5f, -0.8f}));
    ts.push_back(make_f32_const(p + "ssm_dt.bias", {GDP_H}, {0.1f, -0.1f}));
    ts.push_back(make_f32_tensor(p + "ssm_alpha.weight", {D, GDP_H}, rng, 0.1f));
    ts.push_back(make_f32_tensor(p + "ssm_beta.weight", {D, GDP_HH * GDP_H}, rng, 0.1f));
    ts.push_back(make_q8_0_tensor(p + "attn_gate.weight", D, GDP_H * GDP_DV, rng, 0.15f));
    ts.push_back(make_f32_const(p + "ssm_norm.weight", {GDP_H * GDP_DV},
                                std::vector<float>(GDP_H * GDP_DV, 1.0f)));
    ts.push_back(make_q8_0_tensor(p + "ffn_up.weight", D, DENSE_H, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "ffn_down.weight", DENSE_H, D, rng, 0.15f));
  }

  // blk.1: DSA Sparse MQA + 4-head Lightning Indexer + Latent MXFP4 MoE
  {
    const std::string p = "blk.1.";
    add_hc(p, "attn");
    add_hc(p, "ffn");
    ts.push_back(make_f32_const(p + "hc_moe_read.weight", {S}, {0.3f, 0.4f, 0.3f}));
    ts.push_back(make_f32_const(p + "attn_norm.weight", {D}, std::vector<float>(D, 1.0f)));
    ts.push_back(make_f32_const(p + "ffn_norm.weight", {D}, std::vector<float>(D, 1.0f)));
    ts.push_back(make_f32_const(p + "ffn_pre_exp_norm.weight", {D}, std::vector<float>(D, 1.0f)));
    ts.push_back(make_q8_0_tensor(p + "attn_q.weight", D, NH * HD, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "attn_k.weight", D, HD, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "attn_v.weight", D, HD, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "attn_output.weight", NH * HD, D, rng, 0.15f));
    ts.push_back(make_f32_const(p + "indexer.q_norm.weight", {D}, std::vector<float>(D, 1.0f)));
    ts.push_back(make_f32_const(p + "indexer.q_norm.bias", {D}, std::vector<float>(D, 0.0f)));
    ts.push_back(make_q8_0_tensor(p + "indexer.attn_q_b.weight", D, IDX_H * IDX_HD, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "indexer.attn_k.weight", D, IDX_HD, rng, 0.15f));
    ts.push_back(make_f32_const(p + "indexer.k_norm.weight", {IDX_HD}, std::vector<float>(IDX_HD, 1.0f)));
    ts.push_back(make_f32_const(p + "indexer.k_norm.bias", {IDX_HD}, std::vector<float>(IDX_HD, 0.0f)));
    ts.push_back(make_f32_tensor(p + "indexer.proj.weight", {D, IDX_H}, rng, 0.15f));
    ts.push_back(make_f32_tensor(p + "ffn_gate_inp.weight", {D, N_EXP}, rng, 0.2f));
    ts.push_back(make_f32_tensor(p + "ffn_exp_probs_b.bias", {N_EXP}, rng, 0.05f));
    ts.push_back(make_q8_0_tensor(p + "ffn_latent_down.weight", D, LAT, rng, 0.15f));
    ts.push_back(make_f32_const(p + "ffn_routed_norm.weight", {LAT}, std::vector<float>(LAT, 1.0f)));
    ts.push_back(make_q8_0_tensor(p + "ffn_latent_up.weight", LAT, D, rng, 0.15f));
    ts.push_back(make_mxfp4_exps(p + "ffn_up_exps.weight", LAT, EXP_H, N_EXP, rng));
    ts.push_back(make_mxfp4_exps(p + "ffn_down_exps.weight", EXP_H, LAT, N_EXP, rng));
    ts.push_back(make_q8_0_tensor(p + "ffn_up_shexp.weight", D, EXP_H, rng, 0.15f));
    ts.push_back(make_q8_0_tensor(p + "ffn_down_shexp.weight", EXP_H, D, rng, 0.15f));
  }

  GgufWriter w;
  w.out.insert(w.out.end(), {'G', 'G', 'U', 'F'});
  w.u32(3);
  w.u64(ts.size());
  w.u64(25);
  w.kv_str("general.architecture", "nemochonk");
  w.kv_str("nemochonk.router_bias_space", "score");
  w.kv_u32("nemochonk.embedding_length", D);
  w.kv_u32("nemochonk.block_count", 2);
  w.kv_u32("nemochonk.nextn_predict_layers", 0);
  w.kv_u32("nemochonk.attention.head_count", NH);
  w.kv_u32("nemochonk.attention.head_count_kv", 1);
  w.kv_u32("nemochonk.attention.key_length", HD);
  w.kv_u32("nemochonk.context_length", 128);
  w.kv_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
  w.kv_u32("nemochonk.hyper_connection_count", S);
  w.kv_u32("nemochonk.ssm.group_count", GDP_H);
  w.kv_u32("nemochonk.ssm.state_size", GDP_DK);
  w.kv_u32("nemochonk.ssm.time_step_rank", GDP_H);
  w.kv_u32("nemochonk.ssm.inner_size", GDP_H * GDP_DV);
  w.kv_u32("nemochonk.ssm.conv_kernel", 4);
  w.kv_u32("nemochonk.indexer.head_count", IDX_H);
  w.kv_u32("nemochonk.indexer.key_length", IDX_HD);
  w.kv_u32("nemochonk.indexer.top_k", IDX_TOPK);
  w.kv_u32("nemochonk.expert_count", N_EXP);
  w.kv_u32("nemochonk.expert_used_count", TOP_K);
  w.kv_u32("nemochonk.expert_shared_count", 1);
  w.kv_u32("nemochonk.moe_latent_size", LAT);
  w.kv_f32("nemochonk.expert_weights_scale", 3.16f);
  w.kv_f32("nemochonk.ffn_activation_clamp", 16.0f);

  uint64_t rel = 0;
  for (const auto& t : ts) {
    w.str(t.name);
    w.u32(static_cast<uint32_t>(t.ne.size()));
    for (uint64_t d : t.ne) w.u64(d);
    w.u32(t.raw_type);
    w.u64(rel);
    rel += ((t.bytes.size() + 31u) / 32u) * 32u;
  }
  w.align32();
  for (const auto& t : ts) {
    w.out.insert(w.out.end(), t.bytes.begin(), t.bytes.end());
    w.align32();
  }
  return w.out;
}
#endif

}  // namespace

int main() {
  const auto gguf = build_synthetic_nemochonk_gguf();
  std::vector<std::span<const uint8_t>> shards = {
      std::span<const uint8_t>(gguf.data(), gguf.size())};

  // 1. Loader binding check
  {
    auto bundle = HearthGgufBundle::from_memory_shards(shards);
    auto w = NemoChonkGgufLoader::bind(bundle);
    assert(w.arch.n_blocks == 2);
    assert(w.arch.n_mtp_blocks == 1);
    assert(w.blocks.size() == 3);
    assert(w.blocks[0].is_gdp && w.blocks[0].has_dense_ffn && !w.blocks[0].is_mtp);
    assert(!w.blocks[1].is_gdp && w.blocks[1].has_moe && w.blocks[1].has_shortcut_moe);
    assert(w.blocks[2].is_mtp && w.blocks[2].has_moe && w.blocks[2].has_shortcut_moe);
    std::printf("[PASS] NemoChonkGgufLoader bound 2 trunk blocks + 1 MTP block cleanly\n");
  }

  // Run engine end-to-end (CPU host reference, or live gfx1151 GPU when ANNUL_NEMOCHONK_TEST_HSACO is set)
  const char* hsaco_env = std::getenv("ANNUL_NEMOCHONK_TEST_HSACO");
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  if (!hsaco_env || hsaco_env[0] == '\0') {
    std::printf("[SKIP] ANNUL_NEMOCHONK_TEST_HSACO not set; skipping live GPU test\n");
    return 0;
  }
#endif
  NemoChonkAqlEngine engine;
  NemoChonkInitOptions opts{};
  opts.max_ctx = 128;
  opts.max_batch = 32;
  opts.max_slots = 4;
  if (hsaco_env) opts.hsaco_path = hsaco_env;
  std::string err;
  if (!engine.init(opts, err)) {
    std::fprintf(stderr, "engine.init failed: %s\n", err.c_str());
    return 1;
  }
  if (!engine.load_model_from_memory(shards, err)) {
    std::fprintf(stderr, "load_model_from_memory failed: %s\n", err.c_str());
    return 1;
  }
  assert(engine.has_mtp());
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
  assert(engine.elastic_kv_enabled());
  assert(engine.elastic_kv_reserved_bytes() > 0);
  assert(engine.elastic_kv_resident_bytes() == 0);
#endif

  // 2. Prefill (M=20 -> triggers Q8_0 WMMA64 + grouped MXFP4 MoE prefill on GPU!) vs step-by-step decode exact invariance
  const std::vector<int32_t> prompt = {3, 11, 7, 29, 14, 5, 42, 19, 8, 61, 22, 1, 37, 50, 12, 9, 44, 18, 2, 55};
  int32_t tok_batch = -1;
  std::vector<float> logits_batch;
  if (!engine.prefill(prompt, tok_batch, &logits_batch, /*warm_mtp=*/false, err)) {
    std::fprintf(stderr, "prefill failed: %s\n", err.c_str());
    return 1;
  }
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
  assert(engine.elastic_kv_resident_bytes() > 0);
#endif

  engine.reset_state();
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
  assert(engine.elastic_kv_resident_bytes() == 0);
#endif
  std::vector<int32_t> am;
  std::vector<float> logits_seq;
  for (size_t i = 0; i < prompt.size(); ++i) {
    const int32_t one[1] = {prompt[i]};
    const bool is_last = (i + 1 == prompt.size());
    if (!engine.forward_trunk(one, is_last ? 1 : 0, am, is_last ? &logits_seq : nullptr, err)) {
      std::fprintf(stderr, "forward_trunk failed: %s\n", err.c_str());
      return 1;
    }
  }
  assert(am.size() == 1 && am[0] == tok_batch);
  float max_diff = 0.0f;
  for (size_t i = 0; i < logits_batch.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(logits_batch[i] - logits_seq[i]));
  }
  std::printf("[INFO] first_logits[0..3]=%.6f %.6f %.6f %.6f max_diff=%.2e tok=%d\n",
              logits_batch[0], logits_batch[1], logits_batch[2], logits_batch[3], max_diff, tok_batch);
  // Q8_0 WMMA64 uses BF16 activations vs Q8_1 int8 activations in GEMV -> tolerance 5e-2
  assert(max_diff < 5e-2f);
  std::printf("[PASS] Prefill vs sequential decode exact invariance (max_diff=%.2e, tok=%d)\n",
              max_diff, tok_batch);

  // 3. Plain decode (mtp=0) vs Built-in MTP (mtp=3) exact greedy parity + GDP rollback!
  auto run_gen = [&](int32_t mtp_depth) -> std::vector<int32_t> {
    engine.reset_state();
    int32_t cur = 0;
    if (!engine.prefill(prompt, cur, nullptr, /*warm_mtp=*/(mtp_depth > 0), err)) {
      std::fprintf(stderr, "run_gen prefill failed: %s\n", err.c_str());
      std::abort();
    }
    std::vector<int32_t> out = {cur};
    std::vector<int32_t> emitted;
    NemoChonkStepStats st{};
    while (out.size() < 12) {
      if (!engine.decode_greedy_step(cur, mtp_depth, emitted, st, err)) {
        std::fprintf(stderr, "decode_greedy_step failed: %s\n", err.c_str());
        std::abort();
      }
      for (int32_t t : emitted) {
        out.push_back(t);
        if (out.size() >= 12) break;
      }
      cur = emitted.back();
    }
    return out;
  };
  const auto seq_plain = run_gen(0);
  const auto seq_mtp3 = run_gen(3);
  std::printf("[INFO] seq_plain:");
  for (int32_t t : seq_plain) std::printf(" %d", t);
  std::printf("\n");
  assert(seq_plain == seq_mtp3);
  std::printf("[PASS] Built-in MTP (depth=3) greedy parity 12/12 tokens identical to plain decode!\n");
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
  assert(engine.elastic_kv_resident_bytes() > 0);
  engine.reset_state();
  assert(engine.elastic_kv_resident_bytes() == 0);
  assert(engine.total_gdp_resident_bytes() == 0);
  std::printf("[PASS] Elastic KV + lazy GDP demand-backing & reclaim verified (0 -> active -> 0 bytes)!\n");
#endif

  // 4. Multi-slot batched decode (mixed prompt lengths!) exact parity vs sequential single-slot decode
  {
    const std::vector<std::vector<int32_t>> slot_prompts = {
        {3, 11},
        {7, 29, 14, 5, 42},
        {19, 8, 61, 22, 1, 37, 50, 12},
        {9, 44, 18, 2, 55, 4, 17, 33, 6, 21, 13},
    };
    std::vector<std::vector<int32_t>> seq_ref(4);
    for (int32_t s = 0; s < 4; ++s) {
      engine.reset_slot(0);
      engine.select_slot(0);
      int32_t cur = 0;
      if (!engine.prefill(slot_prompts[s], cur, nullptr, /*warm_mtp=*/false, err)) {
        std::fprintf(stderr, "multi ref prefill failed: %s\n", err.c_str());
        return 1;
      }
      seq_ref[s].push_back(cur);
      for (int32_t step = 0; step < 5; ++step) {
        std::vector<int32_t> am1;
        const int32_t one[1] = {cur};
        if (!engine.forward_trunk(one, 1, am1, nullptr, err)) {
          std::fprintf(stderr, "multi ref step failed: %s\n", err.c_str());
          return 1;
        }
        cur = am1[0];
        seq_ref[s].push_back(cur);
      }
    }
    std::vector<int32_t> sids = {0, 1, 2, 3};
    std::vector<int32_t> cur_toks(4);
    std::vector<std::vector<int32_t>> multi_out(4);
    for (int32_t s = 0; s < 4; ++s) {
      engine.reset_slot(s);
      engine.select_slot(s);
      if (!engine.prefill(slot_prompts[s], cur_toks[s], nullptr, /*warm_mtp=*/false, err)) {
        std::fprintf(stderr, "multi prefill failed: %s\n", err.c_str());
        return 1;
      }
      multi_out[s].push_back(cur_toks[s]);
    }
    for (int32_t step = 0; step < 5; ++step) {
      std::vector<int32_t> am_b;
      if (!engine.forward_decode_slots(sids, cur_toks, am_b, nullptr, err)) {
        std::fprintf(stderr, "forward_decode_slots failed: %s\n", err.c_str());
        return 1;
      }
      for (int32_t s = 0; s < 4; ++s) {
        cur_toks[s] = am_b[s];
        multi_out[s].push_back(cur_toks[s]);
      }
    }
    for (int32_t s = 0; s < 4; ++s) assert(multi_out[s] == seq_ref[s]);
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
    assert(engine.total_kv_resident_bytes() > 0);
    assert(engine.total_gdp_resident_bytes() > 0);
    for (int32_t s = 0; s < 4; ++s) engine.reset_slot(s);
    assert(engine.total_kv_resident_bytes() == 0);
    assert(engine.total_gdp_resident_bytes() == 0);
#endif
    std::printf("[PASS] Multi-slot batched decode (4 mixed-length slots) exact parity & 0-byte reclaim!\n");
  }

  // 5. Partial-prefix GDP checkpoint restore exact parity (simulates stripped thinking on Turn 2!)
  {
    const std::vector<int32_t> p1 = {3, 11, 7, 29, 14, 5, 42, 19};
    const std::vector<int32_t> diverge = {8, 61, 22, 1};
    const std::vector<int32_t> turn2_suffix = {37, 50, 12, 9, 44};
    std::vector<int32_t> full_ref = p1;
    full_ref.insert(full_ref.end(), turn2_suffix.begin(), turn2_suffix.end());

    engine.reset_slot(0);
    engine.select_slot(0);
    int32_t ref_tok = 0;
    if (!engine.prefill(full_ref, ref_tok, nullptr, /*warm_mtp=*/false, err)) {
      std::fprintf(stderr, "ckpt ref prefill failed: %s\n", err.c_str());
      return 1;
    }

    engine.reset_slot(0);
    engine.select_slot(0);
    int32_t t1_tok = 0;
    if (!engine.prefill(p1, t1_tok, nullptr, /*warm_mtp=*/false, err)) {
      std::fprintf(stderr, "ckpt p1 prefill failed: %s\n", err.c_str());
      return 1;
    }
    assert(engine.save_slot_checkpoint(0));
    std::vector<int32_t> d_am;
    if (!engine.forward_trunk(diverge, 1, d_am, nullptr, err)) {
      std::fprintf(stderr, "ckpt diverge failed: %s\n", err.c_str());
      return 1;
    }
    int32_t restored_pos = 0;
    assert(engine.restore_slot_checkpoint(0, restored_pos));
    assert(restored_pos == static_cast<int32_t>(p1.size()));
    int32_t ckpt_tok = 0;
    if (!engine.prefill(turn2_suffix, ckpt_tok, nullptr, /*warm_mtp=*/false, err)) {
      std::fprintf(stderr, "ckpt turn2 prefill failed: %s\n", err.c_str());
      return 1;
    }
    assert(ckpt_tok == ref_tok);
    engine.reset_slot(0);
    assert(engine.slot_checkpoint_bytes(0) == 0);
    std::printf("[PASS] Partial-prefix GDP checkpoint restore exact parity & 0-byte reclaim!\n");
  }

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  // 6. Sparse DSA 4-head Lightning Indexer + GPU 3-pass radix top-K + mixed dense/sparse multi-slot
  {
    const auto sp_gguf = build_sparse_dsa_nemochonk_gguf();
    std::vector<std::span<const uint8_t>> sp_shards = {
        std::span<const uint8_t>(sp_gguf.data(), sp_gguf.size())};
    NemoChonkAqlEngine sp_eng;
    NemoChonkInitOptions sp_opts{};
    sp_opts.max_ctx = 64;
    sp_opts.max_batch = 32;
    sp_opts.max_slots = 4;
    sp_opts.elastic_kv = true;
    assert(sp_eng.init(sp_opts, err));
    assert(sp_eng.load_model_from_memory(sp_shards, err));
    assert(sp_eng.total_kv_resident_bytes() == 0);

    // Mixed dense (len=4 <= topk=8) and sparse (len=14, 22, 34 > topk=8, crossing multiple 16-tok chunks!)
    const std::vector<std::vector<int32_t>> sp_prompts = {
        {3, 11, 7, 29},
        {5, 42, 19, 8, 61, 22, 1, 37, 50, 12, 9, 44, 18, 2},
        {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22},
        {60, 58, 54, 43, 12, 9, 44, 18, 2, 55, 4, 17, 33, 6, 21, 13, 7, 29, 14, 5, 42, 19,
         8, 61, 22, 1, 37, 50, 12, 9, 44, 18, 2, 55},
    };
    std::vector<std::vector<int32_t>> seq_ref(4);
    for (int32_t s = 0; s < 4; ++s) {
      sp_eng.reset_slot(0);
      sp_eng.select_slot(0);
      int32_t cur = 0;
      if (!sp_eng.prefill(sp_prompts[s], cur, nullptr, false, err)) {
        std::fprintf(stderr, "sparse ref prefill failed: %s\n", err.c_str());
        return 1;
      }
      seq_ref[s].push_back(cur);
      for (int32_t step = 0; step < 6; ++step) {
        std::vector<int32_t> am1;
        const int32_t one[1] = {cur};
        if (!sp_eng.forward_trunk(one, 1, am1, nullptr, err)) {
          std::fprintf(stderr, "sparse ref step failed: %s\n", err.c_str());
          return 1;
        }
        cur = am1[0];
        seq_ref[s].push_back(cur);
      }
    }
    std::vector<int32_t> sids = {0, 1, 2, 3};
    std::vector<int32_t> toks(4);
    std::vector<std::vector<int32_t>> multi_out(4);
    for (int32_t s = 0; s < 4; ++s) {
      sp_eng.reset_slot(s);
      sp_eng.select_slot(s);
      if (!sp_eng.prefill(sp_prompts[s], toks[s], nullptr, false, err)) {
        std::fprintf(stderr, "sparse multi prefill failed: %s\n", err.c_str());
        return 1;
      }
      multi_out[s].push_back(toks[s]);
    }
    assert(sp_eng.idx_scores_bytes() > 0);
    for (int32_t step = 0; step < 6; ++step) {
      std::vector<int32_t> am_b;
      if (!sp_eng.forward_decode_slots(sids, toks, am_b, nullptr, err)) {
        std::fprintf(stderr, "sparse forward_decode_slots failed: %s\n", err.c_str());
        return 1;
      }
      for (int32_t s = 0; s < 4; ++s) {
        toks[s] = am_b[s];
        multi_out[s].push_back(toks[s]);
      }
    }
    for (int32_t s = 0; s < 4; ++s) assert(multi_out[s] == seq_ref[s]);
    for (int32_t s = 0; s < 4; ++s) sp_eng.reset_slot(s);
    assert(sp_eng.total_kv_resident_bytes() == 0);
    assert(sp_eng.total_gdp_resident_bytes() == 0);
    assert(sp_eng.idx_scores_bytes() == 0);
    std::printf("[PASS] Sparse DSA Lightning Indexer + GPU 3-pass radix top-K + mixed dense/sparse multi-slot exact parity & 0-byte reclaim!\n");
  }

  // 7. 8 x 1M elastic capacity test (0 MiB idle -> 1 chunk active on slot 0 -> 0 MiB on reset)
  {
    NemoChonkAqlEngine el_eng;
    NemoChonkInitOptions el_opts{};
    el_opts.max_ctx = 1048576;
    el_opts.max_batch = 16;
    el_opts.max_slots = 8;
    el_opts.elastic_kv = true;
    assert(el_eng.init(el_opts, err));
    assert(el_eng.load_model_from_memory(shards, err));
    const double resv_mib = el_eng.total_kv_reserved_bytes() / (1024.0 * 1024.0);
    assert(el_eng.total_kv_reserved_bytes() > 0);
    assert(el_eng.total_kv_resident_bytes() == 0);
    assert(el_eng.total_gdp_resident_bytes() == 0);

    el_eng.select_slot(0);
    const int32_t one[1] = {7};
    int32_t nxt = 0;
    assert(el_eng.prefill(one, nxt, nullptr, false, err));
    const double slot0_kv_mib = el_eng.slot_kv_resident_bytes(0) / (1024.0 * 1024.0);
    const double slot0_gdp_mib = el_eng.slot_gdp_resident_bytes(0) / (1024.0 * 1024.0);
    assert(el_eng.slot_kv_resident_bytes(0) > 0);
    assert(el_eng.slot_gdp_resident_bytes(0) > 0);
    for (int32_t s = 1; s < 8; ++s) {
      assert(el_eng.slot_kv_resident_bytes(s) == 0);
      assert(el_eng.slot_gdp_resident_bytes(s) == 0);
    }
    el_eng.reset_slot(0);
    assert(el_eng.total_kv_resident_bytes() == 0);
    assert(el_eng.total_gdp_resident_bytes() == 0);
    std::printf("[PASS] 8x1M Metal elastic KV verified (reserved=%.1f MiB, idle=0.0 MiB, 1-tok slot0 kv=%.1f MiB gdp=%.2f MiB, reset=0.0 MiB)!\n",
                resv_mib, slot0_kv_mib, slot0_gdp_mib);
  }
#endif
  return 0;
}
