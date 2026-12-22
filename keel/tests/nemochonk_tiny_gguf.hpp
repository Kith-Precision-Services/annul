// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// A tiny in-memory NemoChonk GGUF with the real head dims, for the engine's test and the serve's.
#pragma once

#include "kps/keel/nemochonk_aql_engine.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::nemochonk_test {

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

inline TensorBlob make_f32_tensor(const std::string& name, std::vector<uint64_t> ne,
                           std::mt19937& rng, float scale) {
  size_t n = 1;
  for (uint64_t d : ne) n *= static_cast<size_t>(d);
  std::uniform_real_distribution<float> dist(-scale, scale);
  TensorBlob tb{name, 0u, std::move(ne), std::vector<uint8_t>(n * 4)};
  float* p = reinterpret_cast<float*>(tb.bytes.data());
  for (size_t i = 0; i < n; ++i) p[i] = dist(rng);
  return tb;
}

inline TensorBlob make_f32_const(const std::string& name, std::vector<uint64_t> ne,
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

inline TensorBlob make_q8_0_tensor(const std::string& name, uint64_t K, uint64_t N,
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

inline TensorBlob make_mxfp4_exps(const std::string& name, uint64_t K, uint64_t N, uint64_t E,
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

inline std::vector<uint8_t> build_synthetic_nemochonk_gguf() {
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

inline std::vector<uint8_t> build_sparse_dsa_nemochonk_gguf(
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

}  // namespace kps::keel::nemochonk_test
