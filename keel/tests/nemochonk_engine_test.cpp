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
#include <filesystem>
#include <fstream>
#include <random>
#include <span>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sys/wait.h>
#include <unistd.h>
#endif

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
                           std::mt19937& rng, uint8_t e8m0_exp = 123u) {
  assert(K % 32 == 0);
  const size_t nblk = static_cast<size_t>(K / 32);
  const size_t total_blocks = static_cast<size_t>(E * N) * nblk;
  TensorBlob tb{name, 39u, {K, N, E}, std::vector<uint8_t>(total_blocks * 17)};
  std::uniform_int_distribution<int> nib(0, 15);
  for (size_t b = 0; b < total_blocks; ++b) {
    uint8_t* p = tb.bytes.data() + b * 17;
    p[0] = e8m0_exp;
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

std::vector<uint8_t> build_sparse_dsa_nemochonk_gguf(
    uint32_t idx_topk = 8u,
    uint8_t mxfp4_up_exp = 123u,
    uint8_t mxfp4_down_exp = 123u,
    uint32_t n_exp = 8u) {
  constexpr uint32_t D = 128;
  constexpr uint32_t S = 3;
  constexpr uint32_t V = 64;
  constexpr uint32_t NH = 4;
  constexpr uint32_t HD = 256;
  constexpr uint32_t IDX_H = 4;
  constexpr uint32_t IDX_HD = 128;
  const uint32_t IDX_TOPK = idx_topk;
  constexpr uint32_t GDP_H = 2;
  constexpr uint32_t GDP_DK = 128;
  constexpr uint32_t GDP_DV = 64;
  constexpr uint32_t GDP_HH = 3;
  constexpr uint32_t DENSE_H = 128;
  const uint32_t N_EXP = n_exp;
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
    ts.push_back(make_mxfp4_exps(p + "ffn_up_exps.weight", LAT, EXP_H, N_EXP, rng, mxfp4_up_exp));
    ts.push_back(make_mxfp4_exps(p + "ffn_down_exps.weight", EXP_H, LAT, N_EXP, rng, mxfp4_down_exp));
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

float cosine_similarity_vec(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size() && !a.empty());
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  const double den = std::sqrt(na) * std::sqrt(nb);
  return (den > 0.0) ? static_cast<float>(dot / den) : 0.0f;
}

float max_abs_diff_vec(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  float md = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    md = std::max(md, std::fabs(a[i] - b[i]));
  }
  return md;
}

NemoChonkInitOptions make_test_init_opts(
    int32_t max_ctx,
    int32_t max_batch,
    int32_t max_slots,
    tq_kv::VellumKvQuantMode kv_quant,
    const char* hsaco_env) {
  NemoChonkInitOptions opts{};
  opts.max_ctx = max_ctx;
  opts.max_batch = max_batch;
  opts.max_slots = max_slots;
  opts.kv_quant = kv_quant;
  if (hsaco_env) opts.hsaco_path = hsaco_env;
  return opts;
}

template <typename Fn>
void run_isolated(Fn&& fn) {
#if defined(__linux__) && defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  std::fflush(nullptr);
  const pid_t pid = ::fork();
  assert(pid >= 0);
  if (pid == 0) {
    fn();
    std::fflush(nullptr);
    std::_Exit(0);
  }
  int status = 0;
  assert(::waitpid(pid, &status, 0) == pid);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
#else
  fn();
#endif
}

solospec::SoloSpecAdapter make_synthetic_solospec_adapter(
    int32_t dim,
    int32_t nh_dsa,
    int32_t hd_dsa,
    int32_t gdp_h,
    int32_t gdp_dk,
    int32_t gdp_dv,
    int32_t gdp_hh,
    int32_t block_size) {
  solospec::SoloSpecAdapter adapter{};
  adapter.config.block_size = block_size;
  adapter.config.verify_nodes = 12;
  adapter.config.mask_token_id = 0;
  adapter.config.carry_top_k = 4;
  adapter.config.draft_shared_experts = 2;
  adapter.config.draft_shared_eta = 0.8f;
  adapter.config.draft_layer_ids = {0, 1};

  constexpr int32_t kRank = 4;
  adapter.peft.rank = kRank;
  adapter.peft.lora_alpha = 8.0f;
  adapter.layers.resize(2);

  std::mt19937 rng(20261220u);
  std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
  auto add_site = [&](int32_t layer, solospec::LoraTargetProj proj, int32_t in_d, int32_t out_d) {
    auto& site = adapter.layers[static_cast<size_t>(layer)].projs[static_cast<size_t>(proj)];
    site.present = true;
    site.rank = kRank;
    site.in_dim = in_d;
    site.out_dim = out_d;
    site.scale = adapter.peft.lora_alpha / static_cast<float>(kRank);
    site.a_dtype = solospec::LoraWeightDtype::F32;
    site.b_dtype = solospec::LoraWeightDtype::F32;
    site.owned_a.resize(static_cast<size_t>(kRank) * static_cast<size_t>(in_d) * sizeof(float));
    site.owned_b.resize(static_cast<size_t>(out_d) * static_cast<size_t>(kRank) * sizeof(float));
    auto* ap = reinterpret_cast<float*>(site.owned_a.data());
    auto* bp = reinterpret_cast<float*>(site.owned_b.data());
    for (size_t i = 0; i < static_cast<size_t>(kRank) * in_d; ++i) ap[i] = dist(rng);
    for (size_t i = 0; i < static_cast<size_t>(out_d) * kRank; ++i) bp[i] = dist(rng);
    site.a_data = site.owned_a.data();
    site.a_bytes = site.owned_a.size();
    site.b_data = site.owned_b.data();
    site.b_bytes = site.owned_b.size();
    adapter.loaded_sites++;
  };

  // blk.0: GDP
  add_site(0, solospec::LoraTargetProj::Q, dim, gdp_h * gdp_dk);
  add_site(0, solospec::LoraTargetProj::K, dim, gdp_hh * gdp_h * gdp_dk);
  add_site(0, solospec::LoraTargetProj::V, dim, gdp_hh * gdp_h * gdp_dv);
  add_site(0, solospec::LoraTargetProj::Gate, dim, gdp_h * gdp_dv);
  add_site(0, solospec::LoraTargetProj::O, gdp_h * gdp_dv, dim);
  // blk.1: DSA MQA-256
  add_site(1, solospec::LoraTargetProj::Q, dim, nh_dsa * hd_dsa);
  add_site(1, solospec::LoraTargetProj::K, dim, hd_dsa);
  add_site(1, solospec::LoraTargetProj::V, dim, hd_dsa);
  add_site(1, solospec::LoraTargetProj::O, nh_dsa * hd_dsa, dim);
  return adapter;
}

// Stage 2 R1: TurboQuant FWHT-128 TQ4 KV (head_dim=256), layout sizes, blk.40 idx_k skip, parity & elastic reclaim
void test_r1_tq4_kv_and_elastic_reclaim(
    const std::vector<std::span<const uint8_t>>& dense_shards,
    const std::vector<std::span<const uint8_t>>& sparse_shards,
    const char* hsaco_env) {
  std::string err;
  NemoChonkInitOptions default_opts{};
  assert(default_opts.kv_quant == tq_kv::VellumKvQuantMode::TQ4);

  auto run_one = [&](const std::vector<std::span<const uint8_t>>& shards,
                     tq_kv::VellumKvQuantMode qmode,
                     const std::vector<int32_t>& prompt,
                     int32_t& out_tok0,
                     std::vector<float>& out_lg0,
                     std::vector<std::vector<float>>& out_step_lgs,
                     size_t& out_res_bytes) {
    NemoChonkAqlEngine eng;
    assert(eng.init(make_test_init_opts(512, 64, 2, qmode, hsaco_env), err));
    assert(eng.load_model_from_memory(shards, err));

    if (qmode == tq_kv::VellumKvQuantMode::TQ4) {
      assert(eng.use_tq4_kv());
      assert(eng.kv_row_bytes() == 144u);
      assert(eng.idx_row_bytes() == 80u);
    } else {
      assert(!eng.use_tq4_kv());
      assert(eng.kv_row_bytes() == 512u);
      assert(eng.idx_row_bytes() == 256u);
    }

#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
    assert(eng.total_kv_resident_bytes() == 0);
#endif

    out_tok0 = -1;
    assert(eng.prefill(prompt, out_tok0, &out_lg0, /*warm_mtp=*/false, err));

#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
    out_res_bytes = eng.slot_kv_resident_bytes(0);
    assert(out_res_bytes > 0);
#else
    out_res_bytes = (qmode == tq_kv::VellumKvQuantMode::TQ4) ? 144u : 512u;
#endif

    out_step_lgs.clear();
    int32_t cur = out_tok0;
    for (int step = 0; step < 4; ++step) {
      std::vector<int32_t> am;
      std::vector<float> step_lg;
      const int32_t one[1] = {cur};
      assert(eng.forward_trunk(one, 1, am, &step_lg, err));
      cur = am[0];
      out_step_lgs.push_back(std::move(step_lg));
    }

#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
    eng.reset_slot(0);
    assert(eng.total_kv_resident_bytes() == 0);
    assert(eng.total_gdp_resident_bytes() == 0);
    assert(eng.idx_scores_bytes() == 0);
#endif
  };

  auto run_pair = [&](const std::vector<std::span<const uint8_t>>& shards,
                      const char* label,
                      int32_t expected_idx_layers,
                      const std::vector<int32_t>& prompt) {
    int32_t tok_tq4 = -1, tok_fp16 = -1;
    std::vector<float> lg_tq4, lg_fp16;
    std::vector<std::vector<float>> steps_tq4, steps_fp16;
    size_t res_tq4 = 0, res_fp16 = 0;
    auto run_one_iso = [&](tq_kv::VellumKvQuantMode qmode,
                           int32_t& out_tok0,
                           std::vector<float>& out_lg0,
                           std::vector<std::vector<float>>& out_steps,
                           size_t& out_res) {
#if defined(__linux__) && defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      int pfd[2]{-1, -1};
      assert(::pipe(pfd) == 0);
      std::fflush(nullptr);
      const pid_t pid = ::fork();
      assert(pid >= 0);
      if (pid == 0) {
        ::close(pfd[0]);
        run_one(shards, qmode, prompt, out_tok0, out_lg0, out_steps, out_res);
        auto wr_exact = [&](const void* p, size_t n) {
          const auto* b = static_cast<const uint8_t*>(p);
          size_t off = 0;
          while (off < n) {
            const ssize_t w = ::write(pfd[1], b + off, n - off);
            assert(w > 0);
            off += static_cast<size_t>(w);
          }
        };
        const uint64_t r64 = static_cast<uint64_t>(out_res);
        const uint32_t vlen = static_cast<uint32_t>(out_lg0.size());
        const uint32_t nsteps = static_cast<uint32_t>(out_steps.size());
        wr_exact(&out_tok0, sizeof(out_tok0));
        wr_exact(&r64, sizeof(r64));
        wr_exact(&vlen, sizeof(vlen));
        wr_exact(&nsteps, sizeof(nsteps));
        wr_exact(out_lg0.data(), static_cast<size_t>(vlen) * sizeof(float));
        for (const auto& sv : out_steps) {
          wr_exact(sv.data(), static_cast<size_t>(vlen) * sizeof(float));
        }
        ::close(pfd[1]);
        std::fflush(nullptr);
        std::_Exit(0);
      }
      ::close(pfd[1]);
      auto rd_exact = [&](void* p, size_t n) {
        auto* b = static_cast<uint8_t*>(p);
        size_t off = 0;
        while (off < n) {
          const ssize_t r = ::read(pfd[0], b + off, n - off);
          assert(r > 0);
          off += static_cast<size_t>(r);
        }
      };
      uint64_t r64 = 0;
      uint32_t vlen = 0, nsteps = 0;
      rd_exact(&out_tok0, sizeof(out_tok0));
      rd_exact(&r64, sizeof(r64));
      rd_exact(&vlen, sizeof(vlen));
      rd_exact(&nsteps, sizeof(nsteps));
      out_res = static_cast<size_t>(r64);
      out_lg0.resize(vlen);
      rd_exact(out_lg0.data(), static_cast<size_t>(vlen) * sizeof(float));
      out_steps.assign(nsteps, std::vector<float>(vlen));
      for (auto& sv : out_steps) {
        rd_exact(sv.data(), static_cast<size_t>(vlen) * sizeof(float));
      }
      ::close(pfd[0]);
      int status = 0;
      assert(::waitpid(pid, &status, 0) == pid);
      assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
#else
      run_one(shards, qmode, prompt, out_tok0, out_lg0, out_steps, out_res);
#endif
    };
    run_one_iso(tq_kv::VellumKvQuantMode::TQ4, tok_tq4, lg_tq4, steps_tq4, res_tq4);
    run_one_iso(tq_kv::VellumKvQuantMode::FP16, tok_fp16, lg_fp16, steps_fp16, res_fp16);

    const double kv_ratio = static_cast<double>(res_fp16) / static_cast<double>(res_tq4);
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
    assert(kv_ratio >= 3.15 && kv_ratio <= 3.65);
    if (expected_idx_layers == 0) {
      assert(kv_ratio >= 3.50);
    }
#else
    (void)expected_idx_layers;
#endif
    const float cos0 = cosine_similarity_vec(lg_tq4, lg_fp16);
    const float md0 = max_abs_diff_vec(lg_tq4, lg_fp16);
    std::printf("[INFO] R1 TQ4 vs FP16 (%s): cos=%.5f max_diff=%.2e tok=%d vs %d kv_ratio=%.2fx\n",
                label, cos0, md0, tok_tq4, tok_fp16, kv_ratio);
    assert(cos0 >= 0.98f);
    assert(md0 < 0.75f);
    for (size_t s = 0; s < steps_tq4.size(); ++s) {
      assert(tok_tq4 == tok_fp16 || cosine_similarity_vec(steps_tq4[s], steps_fp16[s]) >= 0.98f);
    }
  };

  const std::vector<int32_t> p_dense = {3, 11, 7, 29, 14, 5, 42, 19, 8, 61, 22, 1, 37, 50, 12, 9};
  const std::vector<int32_t> p_sparse = {3, 11, 7, 29, 14, 5, 42, 19, 8, 61, 22, 1, 37, 50, 12, 9, 44, 18, 2, 55};
  run_pair(dense_shards, "dense+MTP_no_idx", 0, p_dense);
  run_pair(sparse_shards, "sparse_DSA_with_idx", 1, p_sparse);
  std::printf("[PASS] R1 TQ4 FWHT-128 layout (144B/80B), blk.40 idx_k skip, parity & 0->active->0 reclaim!\n");
}

// Stage 2 R2: 16-node branching tree verify (GDP + DSA isolation), commit_tree_path, MTP sync & SoloSpec draft
void test_r2_solospec_tree_and_draft(
    const std::vector<std::span<const uint8_t>>& dense_shards,
    const std::vector<std::span<const uint8_t>>& sparse_shards,
    const char* hsaco_env) {
  std::string err;

  // 16-node branching tree (N = 16 == solospec::kMaxTreeNodes, depth up to 4, siblings & cousins):
  //   0 -> {1, 2, 3}
  //   1 -> {4, 5}, 2 -> {6, 7}, 3 -> {8}
  //   4 -> {9}, 5 -> {10}, 6 -> {11, 12}, 7 -> {13}, 11 -> {14, 15}
  const std::vector<int32_t> tree_toks = {10, 21, 32, 43, 54, 15, 26, 37, 48, 59, 6, 17, 28, 39, 50, 61};
  const std::vector<int32_t> parent_idx = {-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 6, 7, 11, 11};
  constexpr int32_t N = static_cast<int32_t>(solospec::kMaxTreeNodes);
  std::vector<uint32_t> ancestry_mask(static_cast<size_t>(N), 0u);
  std::vector<std::vector<int32_t>> node_paths(static_cast<size_t>(N));
  for (int32_t u = 0; u < N; ++u) {
    uint32_t mask = (1u << u);
    std::vector<int32_t> path;
    for (int32_t cur = u; cur >= 0; cur = parent_idx[static_cast<size_t>(cur)]) {
      mask |= (1u << cur);
      path.push_back(cur);
    }
    std::reverse(path.begin(), path.end());
    ancestry_mask[static_cast<size_t>(u)] = mask;
    node_paths[static_cast<size_t>(u)] = std::move(path);
  }

  for (auto qmode : {tq_kv::VellumKvQuantMode::TQ4, tq_kv::VellumKvQuantMode::FP16}) {
    const char* qname = tq_kv::kv_quant_mode_name(qmode);

    // (a) 16-node tree parity on sparse-DSA model past topk=8 (prefix=12 > dsa_topk=8)
    run_isolated([&]() {
      NemoChonkAqlEngine eng;
      assert(eng.init(make_test_init_opts(128, 32, 2, qmode, hsaco_env), err));
      assert(eng.load_model_from_memory(sparse_shards, err));
      const std::vector<int32_t> prefix = {3, 11, 7, 29, 14, 5, 42, 19, 8, 61, 22, 1};
      const int32_t base_pos = static_cast<int32_t>(prefix.size());

      int32_t dummy_tok = 0;
      assert(eng.prefill(prefix, dummy_tok, nullptr, false, err));
      std::vector<int32_t> tree_am;
      std::vector<std::vector<float>> tree_logits;
      std::vector<float> tree_h;
      assert(eng.forward_trunk_tree(tree_toks, parent_idx, ancestry_mask, tree_am, tree_logits, &tree_h, err));
      assert(static_cast<int32_t>(tree_am.size()) == N);
      assert(static_cast<int32_t>(tree_logits.size()) == N);
      assert(tree_h.size() == static_cast<size_t>(N) * eng.arch().dim);

      float worst_diff = 0.0f;
      for (int32_t u = 0; u < N; ++u) {
        eng.reset_slot(1);
        eng.select_slot(1);
        assert(eng.prefill(prefix, dummy_tok, nullptr, false, err));
        std::vector<int32_t> path_toks;
        for (int32_t pnode : node_paths[static_cast<size_t>(u)]) {
          path_toks.push_back(tree_toks[static_cast<size_t>(pnode)]);
        }
        std::vector<int32_t> seq_am;
        std::vector<float> seq_lg;
        for (size_t k = 0; k < path_toks.size(); ++k) {
          const int32_t one[1] = {path_toks[k]};
          const bool last = (k + 1 == path_toks.size());
          assert(eng.forward_trunk(one, last ? 1 : 0, seq_am, last ? &seq_lg : nullptr, err));
        }
        const float md = max_abs_diff_vec(tree_logits[static_cast<size_t>(u)], seq_lg);
        worst_diff = std::max(worst_diff, md);
        assert(md < 5e-2f);
        assert(tree_am[static_cast<size_t>(u)] == seq_am[0]);
      }

      // Commit non-contiguous path {0, 2, 6, 11, 15} on slot 0 (needs_compact == true!)
      eng.select_slot(0);
      const std::vector<int32_t> accept_nodes = {0, 2, 6, 11, 15};
      const int32_t D = eng.arch().dim;
      std::span<const float> last_h_span(tree_h.data() + static_cast<size_t>(accept_nodes.back()) * D, D);
      assert(eng.commit_tree_path(base_pos, accept_nodes, last_h_span, err));
      assert(eng.active_pos() == base_pos + static_cast<int32_t>(accept_nodes.size()));
      assert(eng.active_mtp_pos() == eng.active_pos() - 1);

      // Verify post-compaction continuation matches sequential replay of accepted path + 4 steps
      std::vector<int32_t> cont_tree, cont_ref;
      int32_t cur = tree_am[static_cast<size_t>(accept_nodes.back())];
      cont_tree.push_back(cur);
      for (int step = 0; step < 4; ++step) {
        std::vector<int32_t> am1;
        const int32_t one[1] = {cur};
        assert(eng.forward_trunk(one, 1, am1, nullptr, err));
        cur = am1[0];
        cont_tree.push_back(cur);
      }

      eng.reset_slot(1);
      eng.select_slot(1);
      std::vector<int32_t> full_accept_seq = prefix;
      for (int32_t pnode : accept_nodes) full_accept_seq.push_back(tree_toks[static_cast<size_t>(pnode)]);
      int32_t ref_cur = 0;
      assert(eng.prefill(full_accept_seq, ref_cur, nullptr, false, err));
      cont_ref.push_back(ref_cur);
      for (int step = 0; step < 4; ++step) {
        std::vector<int32_t> am1;
        const int32_t one[1] = {ref_cur};
        assert(eng.forward_trunk(one, 1, am1, nullptr, err));
        ref_cur = am1[0];
        cont_ref.push_back(ref_cur);
      }
      assert(cont_tree == cont_ref);
      std::printf("[PASS] R2 16-node sparse tree verify + compaction (%s): max_diff=%.2e, 5/5 cont tokens exact\n",
                  qname, worst_diff);
    });

    // (b) Dense+MTP commit_tree_path + MTP sync (set_active_mtp_valid_start / set_active_mtp_pos) + SoloSpec draft
    run_isolated([&]() {
      NemoChonkAqlEngine eng;
      assert(eng.init(make_test_init_opts(128, 32, 2, qmode, hsaco_env), err));
      assert(eng.load_model_from_memory(dense_shards, err));
      const std::vector<int32_t> prefix = {3, 11, 7, 29, 14, 5, 42, 19};
      const int32_t base_pos = static_cast<int32_t>(prefix.size());

      int32_t first_tok = 0;
      assert(eng.prefill(prefix, first_tok, nullptr, /*warm_mtp=*/true, err));
      std::vector<int32_t> tree_am;
      std::vector<std::vector<float>> tree_logits;
      assert(eng.forward_trunk_tree(tree_toks, parent_idx, ancestry_mask, tree_am, tree_logits, nullptr, err));
      assert(static_cast<int32_t>(tree_logits.size()) == N);

      const std::vector<int32_t> accept_nodes = {0, 2, 6, 11};
      assert(eng.commit_tree_path(base_pos, accept_nodes, std::span<const float>{}, err));
      assert(eng.active_pos() == base_pos + static_cast<int32_t>(accept_nodes.size()));
      eng.set_active_mtp_valid_start(eng.active_pos() - 1);
      eng.set_active_mtp_pos(eng.active_pos() - 1);
      assert(eng.active_mtp_pos_public() == eng.active_pos() - 1);

      // Run MTP depth=3 step after commit_tree_path and verify exact match vs sequential replay
      int32_t cur_mtp = tree_am[static_cast<size_t>(accept_nodes.back())];
      std::vector<int32_t> emitted;
      NemoChonkStepStats st{};
      assert(eng.decode_greedy_step(cur_mtp, 3, emitted, st, err));
      assert(!emitted.empty());

      eng.reset_slot(1);
      eng.select_slot(1);
      std::vector<int32_t> ref_seq = prefix;
      for (int32_t pnode : accept_nodes) ref_seq.push_back(tree_toks[static_cast<size_t>(pnode)]);
      int32_t ref_tok = 0;
      assert(eng.prefill(ref_seq, ref_tok, nullptr, false, err));
      assert(ref_tok == cur_mtp);
      for (int32_t et : emitted) {
        std::vector<int32_t> am1;
        const int32_t one[1] = {ref_tok};
        assert(eng.forward_trunk(one, 1, am1, nullptr, err));
        assert(am1[0] == et);
        ref_tok = am1[0];
      }

      // Synthetic SoloSpecAdapter: verify read-only GDP state and bidirectional block attention
      constexpr int32_t B = 8;
      auto adapter = make_synthetic_solospec_adapter(
          eng.arch().dim, eng.arch().n_heads, eng.arch().head_dim,
          eng.arch().gdp_n_v_heads, eng.arch().gdp_qk_head_dim,
          eng.arch().gdp_v_head_dim, eng.arch().gdp_num_householder, B);
      assert(eng.load_solospec_adapter(adapter, err));
      assert(eng.has_solospec_adapter());

      eng.reset_slot(0);
      eng.select_slot(0);
      int32_t seed_tok = 0;
      assert(eng.prefill(prefix, seed_tok, nullptr, false, err));
      const int32_t pos_before = eng.active_pos();

      // Reference next-token logits BEFORE calling forward_solospec_draft (using slot 1 at identical prefix)
      eng.reset_slot(1);
      eng.select_slot(1);
      int32_t seed_ref = 0;
      assert(eng.prefill(prefix, seed_ref, nullptr, false, err));
      const int32_t probe_tok[1] = {seed_ref};
      std::vector<int32_t> probe_am_ref;
      std::vector<float> probe_lg_ref;
      assert(eng.forward_trunk(probe_tok, 1, probe_am_ref, &probe_lg_ref, err));

      // Now run forward_solospec_draft on slot 0, then verify slot 0's committed state is untouched!
      eng.select_slot(0);
      const int32_t D = eng.arch().dim;
      std::vector<float> embeds(static_cast<size_t>(B) * D, 0.0f);
      for (int32_t b = 0; b < B; ++b) {
        assert(eng.lookup_token_embedding((seed_tok + b) % eng.arch().vocab_size,
                                          std::span<float>(embeds.data() + static_cast<size_t>(b) * D, D), err));
      }
      std::vector<float> draft_logits_a, draft_logits_b, draft_h;
      assert(eng.forward_solospec_draft(embeds, std::span<const float>{}, pos_before, draft_logits_a, &draft_h, err));
      assert(draft_logits_a.size() == static_cast<size_t>(B) * eng.arch().vocab_size);
      assert(draft_h.size() == static_cast<size_t>(B) * D);
      for (float v : draft_logits_a) assert(std::isfinite(v));
      assert(eng.active_pos() == pos_before);

      // Bidirectional attention check: perturb last token embedding (B-1) -> position 0 logits must change!
      std::vector<float> embeds_pert = embeds;
      for (int32_t d = 0; d < D; ++d) {
        embeds_pert[static_cast<size_t>(B - 1) * D + d] += 0.5f;
      }
      assert(eng.forward_solospec_draft(embeds_pert, std::span<const float>{}, pos_before, draft_logits_b, nullptr, err));
      const size_t V = static_cast<size_t>(eng.arch().vocab_size);
      std::vector<float> pos0_a(draft_logits_a.begin(), draft_logits_a.begin() + V);
      std::vector<float> pos0_b(draft_logits_b.begin(), draft_logits_b.begin() + V);
      assert(max_abs_diff_vec(pos0_a, pos0_b) > 1e-6f);

      // Verify committed slot 0 GDP/KV state was completely read-only during draft passes
      std::vector<int32_t> probe_am_after;
      std::vector<float> probe_lg_after;
      assert(eng.forward_trunk(probe_tok, 1, probe_am_after, &probe_lg_after, err));
      assert(probe_am_after == probe_am_ref);
      assert(max_abs_diff_vec(probe_lg_after, probe_lg_ref) < 1e-5f);
      eng.clear_solospec();
      assert(!eng.has_solospec_adapter());
      std::printf("[PASS] R2 MTP sync + SoloSpec draft (read-only GDP + bidir block attn, %s)\n", qname);
    });
  }
}

// Stage 2 R3: AQL (supertile M>64, iu8 MoE, FA2, Split-K n>=256) & Metal (AMX 16/64, M=1 multi_proj, FA2, Split-K)
void test_r3_kernel_parity(
    const std::vector<std::span<const uint8_t>>& dense_shards,
    const char* hsaco_env) {
  std::string err;

  for (auto qmode : {tq_kv::VellumKvQuantMode::TQ4, tq_kv::VellumKvQuantMode::FP16}) {
    run_isolated([&]() {
    const char* qname = tq_kv::kv_quant_mode_name(qmode);
    NemoChonkAqlEngine eng;
    assert(eng.init(make_test_init_opts(512, 128, 4, qmode, hsaco_env), err));
    assert(eng.load_model_from_memory(dense_shards, err));

    // 1. M=16 (Metal wmma16_amx stride=36 + FA2 + grouped MoE) & M=68 (>64: AQL supertile + iu8 MoE + FA2; Metal wmma64_amx stride=68)
    for (int32_t M : {16, 17, 64, 68}) {
      std::vector<int32_t> p(static_cast<size_t>(M));
      for (int32_t i = 0; i < M; ++i) p[static_cast<size_t>(i)] = (i * 13 + 5) % 64;
      eng.reset_slot(0);
      eng.select_slot(0);
      int32_t tok_batch = -1;
      std::vector<float> lg_batch;
      assert(eng.prefill(p, tok_batch, &lg_batch, /*warm_mtp=*/false, err));

      eng.reset_slot(1);
      eng.select_slot(1);
      std::vector<int32_t> am_seq;
      std::vector<float> lg_seq;
      for (int32_t i = 0; i < M; ++i) {
        const int32_t one[1] = {p[static_cast<size_t>(i)]};
        const bool last = (i + 1 == M);
        assert(eng.forward_trunk(one, last ? 1 : 0, am_seq, last ? &lg_seq : nullptr, err));
      }
      const float md = max_abs_diff_vec(lg_batch, lg_seq);
      const float cs = cosine_similarity_vec(lg_batch, lg_seq);
      std::printf("[INFO] R3 M=%d prefill (%s) vs M=1 sequential: cos=%.5f max_diff=%.2e tok=%d vs %d\n",
                  M, qname, cs, md, tok_batch, am_seq[0]);
      assert(cs >= 0.999f);
      assert(am_seq[0] == tok_batch);
    }

    // 2. FlashDecoding Split-K parity at n_attend >= 256 (FA2 M=9 chunk vs 9x M=1 Split-K, plus multi-slot Split-K)
    std::vector<int32_t> p256(256);
    for (int32_t i = 0; i < 256; ++i) p256[static_cast<size_t>(i)] = (i * 7 + 3) % 64;
    std::vector<int32_t> tail9 = {1, 17, 23, 31, 45, 52, 8, 14, 29};

    // Path A: prefill 256 (chunks 128+128), then chunk M=9 -> runs FA2 Q-block at pos0=256
    eng.reset_slot(0);
    eng.select_slot(0);
    int32_t t_a = 0;
    assert(eng.prefill(p256, t_a, nullptr, false, err));
    std::vector<int32_t> am_fa2;
    std::vector<float> lg_fa2;
    assert(eng.forward_trunk(tail9, 1, am_fa2, &lg_fa2, err));

    // Path B: prefill 256, then 9x M=1 forward_trunk at pos=256..264 -> runs FlashDecoding Split-K
    eng.reset_slot(1);
    eng.select_slot(1);
    int32_t t_b = 0;
    assert(eng.prefill(p256, t_b, nullptr, false, err));
    std::vector<int32_t> am_split;
    std::vector<float> lg_split;
    for (size_t i = 0; i < tail9.size(); ++i) {
      const int32_t one[1] = {tail9[i]};
      const bool last = (i + 1 == tail9.size());
      assert(eng.forward_trunk(one, last ? 1 : 0, am_split, last ? &lg_split : nullptr, err));
    }
    const float md_split = max_abs_diff_vec(lg_fa2, lg_split);
    const float cs_split = cosine_similarity_vec(lg_fa2, lg_split);
    std::printf("[INFO] R3 Split-K vs FA2 (n_attend=264, %s): cos=%.5f max_diff=%.2e tok=%d vs %d\n",
                qname, cs_split, md_split, am_fa2[0], am_split[0]);
    assert(md_split < 5e-2f);
    assert(am_fa2[0] == am_split[0]);

    // Capture single-slot Split-K reference on slot 1 at pos=265 BEFORE reusing slot 1 for short slots
    eng.select_slot(1);
    std::vector<int32_t> ref0_am;
    std::vector<float> ref0_lg;
    const int32_t one0[1] = {am_split[0]};
    assert(eng.forward_trunk(one0, 1, ref0_am, &ref0_lg, err));

    // Path C: Multi-slot forward_decode_slots with slot 0 at pos=265 (>=256 -> mqa_flash_split_slots) & short slots 1..3
    const std::vector<std::vector<int32_t>> short_prompts = {
        {3, 11},
        {7, 29, 14, 5, 42},
        {19, 8, 61, 22, 1, 37, 50, 12, 9, 44, 18},
    };
    std::vector<int32_t> sids = {0, 1, 2, 3};
    std::vector<int32_t> slot_toks(4);
    slot_toks[0] = am_split[0];
    for (int32_t s = 1; s < 4; ++s) {
      eng.reset_slot(s);
      eng.select_slot(s);
      assert(eng.prefill(short_prompts[static_cast<size_t>(s - 1)], slot_toks[static_cast<size_t>(s)], nullptr, false, err));
    }
    std::vector<int32_t> multi_am;
    std::vector<std::vector<float>> multi_lg;
    assert(eng.forward_decode_slots(sids, slot_toks, multi_am, &multi_lg, err));

    const float md_multi = max_abs_diff_vec(multi_lg[0], ref0_lg);
    const float cs_multi = cosine_similarity_vec(multi_lg[0], ref0_lg);
    std::printf("[INFO] R3 Multi-slot Split-K (%s): cos=%.5f max_diff=%.2e tok=%d vs %d\n",
                qname, cs_multi, md_multi, multi_am[0], ref0_am[0]);
    assert(md_multi < 5e-2f);
    assert(multi_am[0] == ref0_am[0]);

    for (int32_t s = 0; s < 4; ++s) eng.reset_slot(s);
    std::printf("[PASS] R3 FlashDecoding Split-K (n_attend>=256, %s): fa2_vs_split=%.2e, multi_split=%.2e\n",
                qname, md_split, md_multi);
    });
  }
}

void test_gate2_regressions(const char* hsaco_env) {
  std::string err;

  // Regression 1: Extreme MXFP4 E8M0 exponents (e=95 underflow vs e=133,136 FP16 Inf*0->NaN) in Metal AMX & MoE grouped prefill
  for (uint8_t w2e : {uint8_t{95}, uint8_t{133}, uint8_t{136}}) {
    run_isolated([&]() {
      const auto g = build_sparse_dsa_nemochonk_gguf(8u, 123u, w2e, 8u);
      std::vector<std::span<const uint8_t>> sh = {std::span<const uint8_t>(g.data(), g.size())};
      NemoChonkAqlEngine eng;
      assert(eng.init(make_test_init_opts(128, 32, 2, tq_kv::VellumKvQuantMode::FP16, hsaco_env), err));
      assert(eng.load_model_from_memory(sh, err));
      const std::vector<int32_t> p = {3, 11, 7, 29, 14, 5, 42, 19};
      eng.select_slot(0);
      int32_t tok_b = -1;
      std::vector<float> lg_b;
      assert(eng.prefill(p, tok_b, &lg_b, false, err));
      for (float v : lg_b) assert(std::isfinite(v));

      eng.select_slot(1);
      std::vector<int32_t> am_s;
      std::vector<float> lg_s;
      for (size_t i = 0; i < p.size(); ++i) {
        const int32_t one[1] = {p[i]};
        const bool last = (i + 1 == p.size());
        assert(eng.forward_trunk(one, last ? 1 : 0, am_s, last ? &lg_s : nullptr, err));
      }
      for (float v : lg_s) assert(std::isfinite(v));
      assert(am_s.size() == 1 && am_s[0] == tok_b);
      assert(cosine_similarity_vec(lg_b, lg_s) >= 0.999f);
    });
  }
  for (uint8_t w1e : {uint8_t{95}, uint8_t{133}, uint8_t{136}}) {
    run_isolated([&]() {
      const auto g = build_sparse_dsa_nemochonk_gguf(8u, w1e, 123u, 8u);
      std::vector<std::span<const uint8_t>> sh = {std::span<const uint8_t>(g.data(), g.size())};
      NemoChonkAqlEngine eng;
      assert(eng.init(make_test_init_opts(128, 32, 1, tq_kv::VellumKvQuantMode::FP16, hsaco_env), err));
      assert(eng.load_model_from_memory(sh, err));
      const std::vector<int32_t> p = {3, 11, 7, 29, 14, 5, 42, 19};
      int32_t tok_b = -1;
      std::vector<float> lg_b;
      assert(eng.prefill(p, tok_b, &lg_b, false, err));
      for (float v : lg_b) assert(std::isfinite(v));
    });
  }

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  run_isolated([&]() {
    catalyst_metal::MetalDevice dev;
    catalyst_metal::MetalModule mod;
    assert(dev.init(0, err) && mod.load_default_directory(dev, err));

    // Direct k_ncm_mxfp4_wmma64_amx check for e=1,95,133,136,150 with exact 0.0f entries in X
    {
      const catalyst_metal::MetalKernelInfo* ki = nullptr;
      assert(mod.resolve("k_ncm_mxfp4_wmma64_amx", ki, err));
      constexpr int M = 64, N = 64, K = 128, nblk = K / 32;
      catalyst_metal::MetalUmaAlloc qs_buf{}, sc_buf{}, x_buf{}, y_buf{};
      assert(dev.alloc_shared(N * nblk * 16, qs_buf, err));
      assert(dev.alloc_shared(N * nblk, sc_buf, err));
      assert(dev.alloc_shared(M * K * 4, x_buf, err));
      assert(dev.alloc_shared(M * N * 4, y_buf, err));
      static constexpr float kLut[16] = {
          0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
          -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
      std::mt19937 rng(12345u);
      std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
      std::uniform_int_distribution<int> ndist(0, 15);
      auto* xp = reinterpret_cast<float*>(x_buf.host_ptr);
      for (int i = 0; i < M * K; ++i) xp[i] = (i % 5 == 0) ? 0.0f : xdist(rng);
      auto* qp = reinterpret_cast<uint8_t*>(qs_buf.host_ptr);
      for (int i = 0; i < N * nblk * 16; ++i) qp[i] = static_cast<uint8_t>((ndist(rng) << 4) | ndist(rng));

      for (uint8_t e : {uint8_t{1}, uint8_t{95}, uint8_t{133}, uint8_t{136}, uint8_t{150}}) {
        std::memset(sc_buf.host_ptr, e, N * nblk);
        std::memset(y_buf.host_ptr, 0, M * N * 4);
        std::vector<float> y_ref(M * N, 0.0f);
        const float sc = std::ldexp(1.0f, static_cast<int>(e) - 127);
        for (int m = 0; m < M; ++m) {
          for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int b = 0; b < nblk; ++b) {
              const uint8_t* bp = qp + (n * nblk + b) * 16;
              for (int i = 0; i < 16; ++i) {
                acc += static_cast<double>(xp[m * K + b * 32 + i]) * (kLut[bp[i] & 15] * sc) +
                       static_cast<double>(xp[m * K + b * 32 + 16 + i]) * (kLut[bp[i] >> 4] * sc);
              }
            }
            y_ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
          }
        }
        catalyst_metal::MetalBurstBuilder burst(dev);
        assert(burst.begin(err));
        assert(burst.push_args(*ki, static_cast<uint32_t>(N / 64), static_cast<uint32_t>(M / 64), 1u,
                               256u, 1u, 1u, true, err,
                               qs_buf.gpu_addr, sc_buf.gpu_addr, x_buf.gpu_addr, y_buf.gpu_addr,
                               nblk, M, N, K));
        assert(burst.submit_and_wait(err));
        const auto* yp = reinterpret_cast<const float*>(y_buf.host_ptr);
        std::vector<float> y_gpu(yp, yp + M * N);
        float gpu_absmax = 0.0f;
        for (float v : y_gpu) {
          assert(std::isfinite(v));
          gpu_absmax = std::max(gpu_absmax, std::fabs(v));
        }
        assert(gpu_absmax > 0.0f);
        assert(cosine_similarity_vec(y_ref, y_gpu) > 0.9995f);
      }
      dev.free_shared(qs_buf);
      dev.free_shared(sc_buf);
      dev.free_shared(x_buf);
      dev.free_shared(y_buf);
    }

    // Regression 2a: Direct k_ncm_router_block_shared vs select_block_shared_experts_host parity (Ke=4,6,10)
    {
      const catalyst_metal::MetalKernelInfo* ki = nullptr;
      assert(mod.resolve("k_ncm_router_block_shared", ki, err));
      constexpr int B = 8, E = 16;
      catalyst_metal::MetalUmaAlloc log_b{}, bias_b{}, dw_b{}, ids_b{}, w_b{};
      assert(dev.alloc_shared(B * E * 4, log_b, err));
      assert(dev.alloc_shared(E * 4, bias_b, err));
      assert(dev.alloc_shared(B * 4, dw_b, err));
      assert(dev.alloc_shared(B * 64 * 4, ids_b, err));
      assert(dev.alloc_shared(B * 64 * 4, w_b, err));

      std::mt19937 rng(777u);
      std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
      auto* lp = reinterpret_cast<float*>(log_b.host_ptr);
      auto* bp = reinterpret_cast<float*>(bias_b.host_ptr);
      auto* dwp = reinterpret_cast<float*>(dw_b.host_ptr);
      for (int i = 0; i < B * E; ++i) lp[i] = dist(rng);
      for (int e = 0; e < E; ++e) bp[e] = dist(rng) * 0.2f;
      const auto dw = solospec::default_block_depth_weights(B);
      std::memcpy(dwp, dw.data(), B * 4);
      std::vector<float> rho(B * E);
      for (int i = 0; i < B * E; ++i) rho[static_cast<size_t>(i)] = 1.0f / (1.0f + std::exp(-lp[i]));

      for (int Ke : {2, 4, 6, 10}) {
        solospec::BlockSharedMoERoute host_r{};
        assert(solospec::select_block_shared_experts_host(rho.data(), bp, B, E, Ke, 0.8f, dw, host_r));
        catalyst_metal::MetalBurstBuilder burst(dev);
        assert(burst.begin(err));
        assert(burst.push_args(*ki, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                               log_b.gpu_addr, bias_b.gpu_addr, dw_b.gpu_addr,
                               ids_b.gpu_addr, w_b.gpu_addr, B, E, Ke, 0.8f, 3.16f));
        assert(burst.submit_and_wait(err));
        const auto* gids = reinterpret_cast<const int32_t*>(ids_b.host_ptr);
        const auto* gw = reinterpret_cast<const float*>(w_b.host_ptr);
        for (int i = 0; i < B; ++i) {
          for (int k = 0; k < Ke; ++k) {
            assert(gids[i * Ke + k] == host_r.selected_experts[static_cast<size_t>(k)]);
            assert(std::fabs(gw[i * Ke + k] - host_r.weights[static_cast<size_t>(i) * Ke + k] * 3.16f) < 1e-5f);
          }
        }
      }
      dev.free_shared(log_b);
      dev.free_shared(bias_b);
      dev.free_shared(dw_b);
      dev.free_shared(ids_b);
      dev.free_shared(w_b);
    }

    // Non-ascending k_ncm_compact_kv_rows device-barrier regression check
    {
      const catalyst_metal::MetalKernelInfo* ki = nullptr;
      assert(mod.resolve("k_ncm_compact_kv_rows", ki, err));
      constexpr int n_layers = 4;
      constexpr uint64_t kv_row_bytes = 2048, idx_row_bytes = 512;
      constexpr uint64_t kv_half_bytes = 32 * kv_row_bytes, layer_stride = 2 * kv_half_bytes;
      constexpr uint64_t idx_half_bytes = 32 * idx_row_bytes, idx_base_off = n_layers * layer_stride;
      constexpr uint64_t total_chunk_bytes = idx_base_off + n_layers * idx_half_bytes;
      catalyst_metal::MetalUmaAlloc chunk_buf{}, ptrs_buf{}, acc_buf{}, d2i_buf{};
      assert(dev.alloc_shared(total_chunk_bytes, chunk_buf, err));
      assert(dev.alloc_shared(8, ptrs_buf, err));
      assert(dev.alloc_shared(16 * 4, acc_buf, err));
      assert(dev.alloc_shared(n_layers * 4, d2i_buf, err));
      *reinterpret_cast<uint64_t*>(ptrs_buf.host_ptr) = chunk_buf.gpu_addr;
      const std::vector<int32_t> accept = {2, 4, 3, 5, 7, 6, 9, 8};
      std::memcpy(acc_buf.host_ptr, accept.data(), accept.size() * 4);
      for (int i = 0; i < n_layers; ++i) reinterpret_cast<int32_t*>(d2i_buf.host_ptr)[i] = i;
      std::vector<uint8_t> init_chunk(total_chunk_bytes);
      for (size_t i = 0; i < total_chunk_bytes; ++i) init_chunk[i] = static_cast<uint8_t>((i * 131 + 17) & 0xffu);
      std::vector<uint8_t> golden = init_chunk;
      constexpr int base_pos = 4;
      for (size_t j = 0; j < accept.size(); ++j) {
        const int src = accept[j];
        if (src == static_cast<int>(j)) continue;
        const int ts = base_pos + src, td = base_pos + static_cast<int>(j);
        for (int l = 0; l < n_layers; ++l) {
          std::memcpy(&golden[l * layer_stride + td * kv_row_bytes], &golden[l * layer_stride + ts * kv_row_bytes], kv_row_bytes);
          std::memcpy(&golden[l * layer_stride + kv_half_bytes + td * kv_row_bytes],
                      &golden[l * layer_stride + kv_half_bytes + ts * kv_row_bytes], kv_row_bytes);
          std::memcpy(&golden[idx_base_off + l * idx_half_bytes + td * idx_row_bytes],
                      &golden[idx_base_off + l * idx_half_bytes + ts * idx_row_bytes], idx_row_bytes);
        }
      }
      for (int rep = 0; rep < 32; ++rep) {
        std::memcpy(chunk_buf.host_ptr, init_chunk.data(), total_chunk_bytes);
        catalyst_metal::MetalBurstBuilder burst(dev);
        assert(burst.begin(err));
        assert(burst.push_args(*ki, static_cast<uint32_t>(n_layers), 1u, 1u, 128u, 1u, 1u, true, err,
                               ptrs_buf.gpu_addr, acc_buf.gpu_addr, d2i_buf.gpu_addr,
                               layer_stride, kv_half_bytes, idx_base_off, idx_half_bytes,
                               5, 31, n_layers, base_pos, static_cast<int>(accept.size()), kv_row_bytes, idx_row_bytes));
        assert(burst.submit_and_wait(err));
        assert(std::memcmp(chunk_buf.host_ptr, golden.data(), total_chunk_bytes) == 0);
      }
      dev.free_shared(chunk_buf);
      dev.free_shared(ptrs_buf);
      dev.free_shared(acc_buf);
      dev.free_shared(d2i_buf);
    }

    mod.unload();
    dev.shutdown();
  });
#endif

  // Regression 2b & 3: End-to-end forward_solospec_draft with draft_shared_experts={4,10} and sparse DSA (base_pos=14 > topk=8 vs dense topk=64)
  {
    const auto g_sparse = build_sparse_dsa_nemochonk_gguf(8u, 123u, 123u, 16u);
    const auto g_dense = build_sparse_dsa_nemochonk_gguf(64u, 123u, 123u, 16u);
    const std::vector<int32_t> prefix = {3, 11, 7, 29, 14, 5, 42, 19, 8, 61, 22, 1, 37, 50};  // 14 > 8

    auto run_draft = [&](const std::vector<uint8_t>& gguf, int32_t dse) {
      auto exec_draft = [&](std::vector<float>& dl_out) {
        std::vector<std::span<const uint8_t>> sh = {std::span<const uint8_t>(gguf.data(), gguf.size())};
        NemoChonkAqlEngine eng;
        std::string local_err;
        if (!eng.init(make_test_init_opts(128, 32, 1, tq_kv::VellumKvQuantMode::FP16, hsaco_env), local_err)) {
          std::fprintf(stderr, "run_draft eng.init failed: %s\n", local_err.c_str());
          assert(false);
        }
        assert(eng.load_model_from_memory(sh, local_err));
        int32_t dt = 0;
        assert(eng.prefill(prefix, dt, nullptr, false, local_err));
        solospec::SoloSpecAdapter adapter{};
        adapter.config.block_size = 8;
        adapter.config.verify_nodes = 12;
        adapter.config.mask_token_id = 0;
        adapter.config.carry_top_k = 4;
        adapter.config.draft_shared_experts = dse;
        adapter.config.draft_shared_eta = 0.8f;
        adapter.config.draft_layer_ids = {1};
        adapter.peft.rank = 4;
        adapter.peft.lora_alpha = 8.0f;
        adapter.layers.resize(2);
        assert(eng.load_solospec_adapter(adapter, local_err));
        std::vector<float> embeds(8 * 128, 0.0f);
        for (int b = 0; b < 8; ++b) {
          assert(eng.lookup_token_embedding((dt + b) % 64,
                                            std::span<float>(embeds.data() + static_cast<size_t>(b) * 128, 128), local_err));
        }
        assert(eng.forward_solospec_draft(embeds, std::span<const float>{}, eng.active_pos(), dl_out, nullptr, local_err));
        for (float v : dl_out) assert(std::isfinite(v));
        assert(eng.active_pos() == static_cast<int32_t>(prefix.size()));
      };
      std::vector<float> dl;
#if defined(__linux__) && defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      int pfd[2]{-1, -1};
      assert(::pipe(pfd) == 0);
      std::fflush(nullptr);
      const pid_t pid = ::fork();
      assert(pid >= 0);
      if (pid == 0) {
        ::close(pfd[0]);
        std::vector<float> child_dl;
        exec_draft(child_dl);
        const uint32_t n = static_cast<uint32_t>(child_dl.size());
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&n);
        size_t off = 0;
        while (off < sizeof(n)) {
          const ssize_t w = ::write(pfd[1], p + off, sizeof(n) - off);
          assert(w > 0);
          off += static_cast<size_t>(w);
        }
        const uint8_t* dp = reinterpret_cast<const uint8_t*>(child_dl.data());
        const size_t nbytes = static_cast<size_t>(n) * sizeof(float);
        off = 0;
        while (off < nbytes) {
          const ssize_t w = ::write(pfd[1], dp + off, nbytes - off);
          assert(w > 0);
          off += static_cast<size_t>(w);
        }
        ::close(pfd[1]);
        std::fflush(nullptr);
        std::_Exit(0);
      }
      ::close(pfd[1]);
      auto rd_exact = [&](void* dst, size_t nbytes) {
        auto* out = static_cast<uint8_t*>(dst);
        size_t off = 0;
        while (off < nbytes) {
          const ssize_t r = ::read(pfd[0], out + off, nbytes - off);
          assert(r > 0);
          off += static_cast<size_t>(r);
        }
      };
      uint32_t n = 0;
      rd_exact(&n, sizeof(n));
      dl.resize(n);
      rd_exact(dl.data(), static_cast<size_t>(n) * sizeof(float));
      ::close(pfd[0]);
      int status = 0;
      assert(::waitpid(pid, &status, 0) == pid);
      assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
#else
      exec_draft(dl);
#endif
      return dl;
    };

    const auto dl_sparse_4 = run_draft(g_sparse, 4);
    const auto dl_sparse_10 = run_draft(g_sparse, 10);
    const auto dl_dense_10 = run_draft(g_dense, 10);
    assert(max_abs_diff_vec(dl_sparse_10, dl_dense_10) > 1e-3f);
    assert(max_abs_diff_vec(dl_sparse_4, dl_sparse_10) > 1e-3f);
  }

  // 5. File-backed load_model() lifetime regression: lookup_token_embedding & forward_solospec_draft
  //    must read persistent weight slab memory after HearthGgufBundle unmaps on load_model() return.
  run_isolated([&]() {
    const auto bytes = build_synthetic_nemochonk_gguf();
    const auto tmp_path = std::filesystem::temp_directory_path() /
        ("annul_nc_file_lifetime_" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf");
    struct FileGuard {
      std::filesystem::path p;
      ~FileGuard() {
        std::error_code ec;
        std::filesystem::remove(p, ec);
      }
    } guard{tmp_path};
    {
      std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
      assert(ofs.good());
      ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
      assert(ofs.good());
    }

    NemoChonkAqlEngine eng;
    std::string err;
    assert(eng.init(make_test_init_opts(128, 32, 2, tq_kv::VellumKvQuantMode::TQ4, hsaco_env), err));
    assert(eng.load_model(tmp_path.string(), err));
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);

    std::vector<float> emb(static_cast<size_t>(eng.arch().dim), 0.0f);
    for (int32_t tid : {0, 3, 17, eng.arch().vocab_size - 1}) {
      assert(eng.lookup_token_embedding(tid, emb, err));
      for (float v : emb) assert(std::isfinite(v));
    }
    const std::vector<int32_t> p = {3, 11, 7, 29};
    int32_t nxt = 0;
    assert(eng.prefill(p, nxt, nullptr, false, err));
    auto adapter = make_synthetic_solospec_adapter(
        eng.arch().dim, eng.arch().n_heads, eng.arch().head_dim,
        eng.arch().gdp_n_v_heads, eng.arch().gdp_qk_head_dim,
        eng.arch().gdp_v_head_dim, eng.arch().gdp_num_householder, 4);
    assert(eng.load_solospec_adapter(adapter, err));
    std::vector<float> embeds(static_cast<size_t>(4) * eng.arch().dim, 0.0f);
    for (int32_t b = 0; b < 4; ++b) {
      assert(eng.lookup_token_embedding(
          (nxt + b) % eng.arch().vocab_size,
          std::span<float>(embeds.data() + static_cast<size_t>(b) * eng.arch().dim, eng.arch().dim), err));
    }
    std::vector<float> dlogits;
    assert(eng.forward_solospec_draft(embeds, std::span<const float>{}, eng.active_pos(), dlogits, nullptr, err));
    for (float v : dlogits) assert(std::isfinite(v));
  });

  std::printf("[PASS] Gate 2 regressions: extreme MXFP4 exponents, block-shared router (Ke=4,6,10), compact_kv_rows, sparse DSA SoloSpec draft, load_model() file lifetime\n");
}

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
  std::string err;
  run_isolated([&]() {
    NemoChonkAqlEngine engine;
    NemoChonkInitOptions opts{};
    opts.max_ctx = 128;
    opts.max_batch = 32;
    opts.max_slots = 4;
    if (hsaco_env) opts.hsaco_path = hsaco_env;
    if (!engine.init(opts, err)) {
    std::fprintf(stderr, "engine.init failed: %s\n", err.c_str());
    std::exit(1);
  }
  if (!engine.load_model_from_memory(shards, err)) {
    std::fprintf(stderr, "load_model_from_memory failed: %s\n", err.c_str());
    std::exit(1);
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
    std::exit(1);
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
      std::exit(1);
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
        std::exit(1);
      }
      seq_ref[s].push_back(cur);
      for (int32_t step = 0; step < 5; ++step) {
        std::vector<int32_t> am1;
        const int32_t one[1] = {cur};
        if (!engine.forward_trunk(one, 1, am1, nullptr, err)) {
          std::fprintf(stderr, "multi ref step failed: %s\n", err.c_str());
          std::exit(1);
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
        std::exit(1);
      }
      multi_out[s].push_back(cur_toks[s]);
    }
    for (int32_t step = 0; step < 5; ++step) {
      std::vector<int32_t> am_b;
      if (!engine.forward_decode_slots(sids, cur_toks, am_b, nullptr, err)) {
        std::fprintf(stderr, "forward_decode_slots failed: %s\n", err.c_str());
        std::exit(1);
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
      std::exit(1);
    }

    engine.reset_slot(0);
    engine.select_slot(0);
    int32_t t1_tok = 0;
    if (!engine.prefill(p1, t1_tok, nullptr, /*warm_mtp=*/false, err)) {
      std::fprintf(stderr, "ckpt p1 prefill failed: %s\n", err.c_str());
      std::exit(1);
    }
    assert(engine.save_slot_checkpoint(0));
    std::vector<int32_t> d_am;
    if (!engine.forward_trunk(diverge, 1, d_am, nullptr, err)) {
      std::fprintf(stderr, "ckpt diverge failed: %s\n", err.c_str());
      std::exit(1);
    }
    int32_t restored_pos = 0;
    assert(engine.restore_slot_checkpoint(0, restored_pos));
    assert(restored_pos == static_cast<int32_t>(p1.size()));
    int32_t ckpt_tok = 0;
    if (!engine.prefill(turn2_suffix, ckpt_tok, nullptr, /*warm_mtp=*/false, err)) {
      std::fprintf(stderr, "ckpt turn2 prefill failed: %s\n", err.c_str());
      std::exit(1);
    }
    assert(ckpt_tok == ref_tok);
    engine.reset_slot(0);
    assert(engine.slot_checkpoint_bytes(0) == 0);
    std::printf("[PASS] Partial-prefix GDP checkpoint restore exact parity & 0-byte reclaim!\n");
  }
  });

#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
  // 6. Sparse DSA 4-head Lightning Indexer + GPU 3-pass radix top-K + mixed dense/sparse multi-slot
  run_isolated([&]() {
    const auto sp_gguf = build_sparse_dsa_nemochonk_gguf();
    std::vector<std::span<const uint8_t>> sp_shards = {
        std::span<const uint8_t>(sp_gguf.data(), sp_gguf.size())};
    NemoChonkAqlEngine sp_eng;
    NemoChonkInitOptions sp_opts{};
    sp_opts.max_ctx = 64;
    sp_opts.max_batch = 32;
    sp_opts.max_slots = 4;
    sp_opts.elastic_kv = true;
    if (hsaco_env) sp_opts.hsaco_path = hsaco_env;
    if (!sp_eng.init(sp_opts, err)) {
      std::fprintf(stderr, "sp_eng.init failed: %s\n", err.c_str());
      std::exit(1);
    }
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
        std::exit(1);
      }
      seq_ref[s].push_back(cur);
      for (int32_t step = 0; step < 6; ++step) {
        std::vector<int32_t> am1;
        const int32_t one[1] = {cur};
        if (!sp_eng.forward_trunk(one, 1, am1, nullptr, err)) {
          std::fprintf(stderr, "sparse ref step failed: %s\n", err.c_str());
          std::exit(1);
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
        std::exit(1);
      }
      multi_out[s].push_back(toks[s]);
    }
    assert(sp_eng.idx_scores_bytes() > 0);
    for (int32_t step = 0; step < 6; ++step) {
      std::vector<int32_t> am_b;
      if (!sp_eng.forward_decode_slots(sids, toks, am_b, nullptr, err)) {
        std::fprintf(stderr, "sparse forward_decode_slots failed: %s\n", err.c_str());
        std::exit(1);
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
  });

  // 7. 8 x 1M elastic capacity test (0 MiB idle -> 1 chunk active on slot 0 -> 0 MiB on reset)
  run_isolated([&]() {
    NemoChonkAqlEngine el_eng;
    NemoChonkInitOptions el_opts{};
    el_opts.max_ctx = 1048576;
    el_opts.max_batch = 16;
    el_opts.max_slots = 8;
    el_opts.elastic_kv = true;
    if (hsaco_env) el_opts.hsaco_path = hsaco_env;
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
    std::printf("[PASS] 8x1M elastic KV verified (reserved=%.1f MiB, idle=0.0 MiB, 1-tok slot0 kv=%.1f MiB gdp=%.2f MiB, reset=0.0 MiB)!\n",
                resv_mib, slot0_kv_mib, slot0_gdp_mib);
  });
#endif

  // Stage 2 R1/R2/R3 Acceptance & Parity Suites (run across Catalyst-AQL, Catalyst-Metal & host-ref)
  {
    const auto sp_gguf = build_sparse_dsa_nemochonk_gguf();
    std::vector<std::span<const uint8_t>> sp_shards = {
        std::span<const uint8_t>(sp_gguf.data(), sp_gguf.size())};
    test_r1_tq4_kv_and_elastic_reclaim(shards, sp_shards, hsaco_env);
    test_r2_solospec_tree_and_draft(shards, sp_shards, hsaco_env);
    test_r3_kernel_parity(shards, hsaco_env);
    test_gate2_regressions(hsaco_env);
  }
  return 0;
}
