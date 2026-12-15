// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Host ASan+UBSan unit test for Hearth multi-shard GGUF v3 loader and
// 64-dim FWHT-TurboQuant (TQ4/TQ8) orthogonality & inner-product invariance.

#include "kps/keel/hearth_gguf_loader.hpp"
#include "kps/keel/turboquant_kv.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace kps::keel;

struct MiniGgufBuilder {
  std::vector<uint8_t> out;

  void write_u32(uint32_t v) {
    const size_t p = out.size();
    out.resize(p + 4);
    std::memcpy(out.data() + p, &v, 4);
  }
  void write_u64(uint64_t v) {
    const size_t p = out.size();
    out.resize(p + 8);
    std::memcpy(out.data() + p, &v, 8);
  }
  void write_f32(float v) {
    const size_t p = out.size();
    out.resize(p + 4);
    std::memcpy(out.data() + p, &v, 4);
  }
  void write_str(std::string_view s) {
    write_u64(s.size());
    out.insert(out.end(), s.begin(), s.end());
  }
  void kv_str(std::string_view k, std::string_view v) {
    write_str(k);
    write_u32(static_cast<uint32_t>(GgufValueType::String));
    write_str(v);
  }
  void kv_u32(std::string_view k, uint32_t v) {
    write_str(k);
    write_u32(static_cast<uint32_t>(GgufValueType::Uint32));
    write_u32(v);
  }
  void kv_f32(std::string_view k, float v) {
    write_str(k);
    write_u32(static_cast<uint32_t>(GgufValueType::Float32));
    write_f32(v);
  }
  void align32() {
    while ((out.size() % 32) != 0) out.push_back(0);
  }
};

struct TensorSpec {
  std::string name;
  uint32_t raw_type;
  std::vector<uint64_t> ne;
  size_t n_bytes;
};

std::vector<uint8_t> build_shard(
    const std::vector<std::pair<std::string, uint32_t>>& u32_kvs,
    const std::vector<std::pair<std::string, float>>& f32_kvs,
    const std::vector<std::pair<std::string, std::string>>& str_kvs,
    const std::vector<TensorSpec>& tensors) {
  MiniGgufBuilder b;
  b.out.insert(b.out.end(), {'G', 'G', 'U', 'F'});
  b.write_u32(3);
  b.write_u64(tensors.size());
  b.write_u64(u32_kvs.size() + f32_kvs.size() + str_kvs.size());
  for (const auto& [k, v] : str_kvs) b.kv_str(k, v);
  for (const auto& [k, v] : u32_kvs) b.kv_u32(k, v);
  for (const auto& [k, v] : f32_kvs) b.kv_f32(k, v);

  uint64_t rel_off = 0;
  for (const auto& t : tensors) {
    b.write_str(t.name);
    b.write_u32(static_cast<uint32_t>(t.ne.size()));
    for (uint64_t d : t.ne) b.write_u64(d);
    b.write_u32(t.raw_type);
    b.write_u64(rel_off);
    rel_off += ((t.n_bytes + 31u) / 32u) * 32u;
  }
  b.align32();
  const size_t payload_start = b.out.size();
  b.out.resize(payload_start + static_cast<size_t>(rel_off), 0x2au);
  return b.out;
}

void test_fwht64_and_tq4_64() {
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 1.5f);

  float q[64], k[64], v[64];
  for (int i = 0; i < 64; ++i) {
    q[i] = dist(rng);
    k[i] = dist(rng);
    v[i] = dist(rng);
  }
  // Exact orthogonality: inv(fwd(x)) == x and <R q, R k> == <q, k>.
  float rq[64], rk[64], back[64];
  std::memcpy(rq, q, sizeof(q));
  std::memcpy(rk, k, sizeof(k));
  tq_kv::fwht64_host(rq, false);
  tq_kv::fwht64_host(rk, false);
  std::memcpy(back, rq, sizeof(q));
  tq_kv::fwht64_host(back, true);

  float max_err = 0.0f;
  float dot_orig = 0.0f, dot_rot = 0.0f;
  for (int i = 0; i < 64; ++i) {
    max_err = std::max(max_err, std::fabs(back[i] - q[i]));
    dot_orig += q[i] * k[i];
    dot_rot += rq[i] * rk[i];
  }
  assert(max_err < 1e-5f);
  assert(std::fabs(dot_orig - dot_rot) < 1e-4f);

  // TQ4 64-dim roundtrip & inner-product correlation.
  uint8_t kq[32], vq[32];
  uint16_t ksc = 0, vsc = 0;
  tq_kv::tq4_quantize_64_host(k, true, kq, &ksc);
  tq_kv::tq4_quantize_64_host(v, false, vq, &vsc);
  float rk_hat[64], rv_hat[64];
  tq_kv::tq4_dequantize_64_host(kq, ksc, rk_hat);
  tq_kv::tq4_dequantize_64_host(vq, vsc, rv_hat);
  tq_kv::fwht64_host(rv_hat, true);

  float vv = 0.0f, v_mse = 0.0f;
  for (int i = 0; i < 64; ++i) {
    vv += v[i] * v[i];
    const float diff = v[i] - rv_hat[i];
    v_mse += diff * diff;
  }
  const float snr_db = 10.0f * std::log10(vv / std::max(v_mse, 1e-12f));
  assert(snr_db > 15.0f);

  // TQ8 64-dim > 35 dB SNR.
  int8_t vq8[64];
  uint16_t vsc8 = 0;
  tq_kv::tq8_quantize_64_host(v, vq8, &vsc8);
  float rv8[64];
  tq_kv::tq8_dequantize_64_host(vq8, vsc8, rv8);
  tq_kv::fwht64_host(rv8, true);
  float mse8 = 0.0f;
  for (int i = 0; i < 64; ++i) mse8 += (v[i] - rv8[i]) * (v[i] - rv8[i]);
  const float snr8_db = 10.0f * std::log10(vv / std::max(mse8, 1e-12f));
  assert(snr8_db > 35.0f);
  std::printf("[PASS] fwht64 + tq4_64 (SNR=%.2f dB) + tq8_64 (SNR=%.2f dB)\n", snr_db, snr8_db);
}

void test_multishard_hearth_gguf_loader() {
  constexpr uint32_t kLayers = 2;
  constexpr uint32_t kD = 64;
  constexpr uint32_t kI = 64;
  constexpr uint32_t kE = 4;
  constexpr uint32_t kH = 4;
  constexpr uint32_t kKV = 2;
  constexpr uint32_t kHd = 64;
  constexpr uint32_t kV = 32;
  constexpr uint32_t kQ = kH * kHd;
  constexpr uint32_t kK = kKV * kHd;

  const size_t mxfp4_di_e =
      static_cast<size_t>(kI) * kE * quant_row_bytes(VellumQuantFormat::MXFP4, kD);
  const size_t q8_dv = static_cast<size_t>(kV) * quant_row_bytes(VellumQuantFormat::Q8_0, kD);
  const size_t q8_dq = static_cast<size_t>(kQ) * quant_row_bytes(VellumQuantFormat::Q8_0, kD);
  const size_t q8_dk = static_cast<size_t>(kK) * quant_row_bytes(VellumQuantFormat::Q8_0, kD);
  const size_t q8_qd = static_cast<size_t>(kD) * quant_row_bytes(VellumQuantFormat::Q8_0, kQ);

  // Shard 0: MXFP4 experts (just like real Hearth shard 1!)
  std::vector<TensorSpec> s0_tensors;
  for (uint32_t l = 0; l < kLayers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    s0_tensors.push_back({p + "ffn_gate_exps.weight", 39, {kD, kI, kE}, mxfp4_di_e});
    s0_tensors.push_back({p + "ffn_up_exps.weight", 39, {kD, kI, kE}, mxfp4_di_e});
    s0_tensors.push_back({p + "ffn_down_exps.weight", 39, {kI, kD, kE}, mxfp4_di_e});
  }
  auto shard0 = build_shard(
      {{"gpt-oss.block_count", kLayers},
       {"gpt-oss.embedding_length", kD},
       {"gpt-oss.expert_feed_forward_length", kI},
       {"gpt-oss.expert_count", kE},
       {"gpt-oss.expert_used_count", 2},
       {"gpt-oss.attention.head_count", kH},
       {"gpt-oss.attention.head_count_kv", kKV},
       {"gpt-oss.attention.key_length", kHd},
       {"gpt-oss.context_length", 131072},
       {"gpt-oss.attention.sliding_window", 128},
       {"gpt-oss.rope.scaling.original_context_length", 4096},
       {"split.no", 0},
       {"split.count", 2}},
      {{"gpt-oss.attention.layer_norm_rms_epsilon", 1e-5f},
       {"gpt-oss.rope.freq_base", 150000.0f},
       {"gpt-oss.rope.scaling.factor", 32.0f},
       {"gpt-oss.rope.scaling.yarn_beta_fast", 32.0f},
       {"gpt-oss.rope.scaling.yarn_beta_slow", 1.0f}},
      {{"general.architecture", "gpt-oss"}},
      s0_tensors);

  // Shard 1: Q8_0 + F32 tensors (just like real Hearth shard 2!)
  std::vector<TensorSpec> s1_tensors;
  s1_tensors.push_back({"token_embd.weight", 8, {kD, kV}, q8_dv});
  s1_tensors.push_back({"output_norm.weight", 0, {kD}, kD * 4});
  s1_tensors.push_back({"output.weight", 8, {kD, kV}, q8_dv});
  for (uint32_t l = 0; l < kLayers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const bool f32_attn = (l == 1);
    s1_tensors.push_back({p + "attn_norm.weight", 0, {kD}, kD * 4});
    s1_tensors.push_back({p + "attn_q.weight", f32_attn ? 0u : 8u, {kD, kQ}, f32_attn ? static_cast<size_t>(kD) * kQ * 4 : q8_dq});
    s1_tensors.push_back({p + "attn_q.bias", 0, {kQ}, kQ * 4});
    s1_tensors.push_back({p + "attn_k.weight", f32_attn ? 0u : 8u, {kD, kK}, f32_attn ? static_cast<size_t>(kD) * kK * 4 : q8_dk});
    s1_tensors.push_back({p + "attn_k.bias", 0, {kK}, kK * 4});
    s1_tensors.push_back({p + "attn_v.weight", f32_attn ? 0u : 8u, {kD, kK}, f32_attn ? static_cast<size_t>(kD) * kK * 4 : q8_dk});
    s1_tensors.push_back({p + "attn_v.bias", 0, {kK}, kK * 4});
    s1_tensors.push_back({p + "attn_sinks.weight", 0, {kH}, kH * 4});
    s1_tensors.push_back({p + "attn_output.weight", f32_attn ? 0u : 8u, {kQ, kD}, f32_attn ? static_cast<size_t>(kQ) * kD * 4 : q8_qd});
    s1_tensors.push_back({p + "attn_output.bias", 0, {kD}, kD * 4});
    s1_tensors.push_back({p + "post_attention_norm.weight", 0, {kD}, kD * 4});
    s1_tensors.push_back({p + "ffn_gate_inp.weight", 0, {kD, kE}, kD * kE * 4});
    s1_tensors.push_back({p + "ffn_gate_inp.bias", 0, {kE}, kE * 4});
    s1_tensors.push_back({p + "ffn_gate_exps.bias", 0, {kI, kE}, kI * kE * 4});
    s1_tensors.push_back({p + "ffn_up_exps.bias", 0, {kI, kE}, kI * kE * 4});
    s1_tensors.push_back({p + "ffn_down_exps.bias", 0, {kD, kE}, kD * kE * 4});
  }
  auto shard1 = build_shard({{"split.no", 1}, {"split.count", 2}}, {}, {}, s1_tensors);

  auto bundle = HearthGgufBundle::from_memory_shards({shard0, shard1});
  assert(bundle.shard_count() == 2);
  auto weights = bundle.bind_weights();
  assert(weights.arch.n_layers == 2);
  assert(weights.arch.hidden == 64);
  assert(weights.arch.vocab_size == 32);
  assert(weights.layers[0].is_swa == true);
  assert(weights.layers[1].is_swa == false);
  assert(weights.layers[0].gate_expert_stride_bytes ==
         static_cast<size_t>(kI) * quant_row_bytes(VellumQuantFormat::MXFP4, kD));
  assert(weights.total_tensor_bytes > 0);
  std::printf("[PASS] multi-shard Hearth GGUF loader (2 shards, %zu tensors, %zu bytes)\n",
              bundle.total_tensors(), weights.total_tensor_bytes);
}

}  // namespace

int main() {
  test_fwht64_and_tq4_64();
  test_multishard_hearth_gguf_loader();
  return 0;
}
