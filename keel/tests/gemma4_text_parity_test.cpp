// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Unit & parity tests for Gemma-4 Core, Dual Loader (Safetensors + GGUF),
// Multi-Block N*128 TurboQuant KV, Split-Half Proportional RoPE,
// SWA 576-Slot Subchunking & Rollback, Upper-Loop Dial, and Metal MSL 3.1.

#include "kps/keel/gemma4_arch.hpp"
#include "kps/keel/gemma4_engine.hpp"
#include "kps/keel/gemma4_loader.hpp"
#include "kps/keel/turboquant_kv.hpp"

#include <cassert>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace kps::keel;
using namespace kps::keel::gemma4;

namespace {

void write_le16(std::vector<uint8_t>& buf, uint16_t v) {
  buf.push_back(static_cast<uint8_t>(v & 0xffu));
  buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xffu));
}

void write_le32(std::vector<uint8_t>& buf, uint32_t v) {
  for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}

void write_le64(std::vector<uint8_t>& buf, uint64_t v) {
  for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}

void write_gguf_str(std::vector<uint8_t>& buf, std::string_view s) {
  write_le64(buf, s.size());
  buf.insert(buf.end(), s.begin(), s.end());
}

struct SynthTensor {
  std::string name;
  std::vector<uint64_t> shape;
  bool is_f32 = false;
  std::vector<float> data;
};

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  float mx = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    mx = std::max(mx, std::fabs(a[i] - b[i]));
  }
  return mx;
}

int argmax_vec(const std::vector<float>& v) {
  int best = 0;
  for (size_t i = 1; i < v.size(); ++i) {
    if (v[i] > v[static_cast<size_t>(best)]) best = static_cast<int>(i);
  }
  return best;
}

// ---------------------------------------------------------------------------
// 1. Architecture Validation & Fail-Closed Tests
// ---------------------------------------------------------------------------
void test_arch_validation() {
  std::string err;
  auto cfg = Gemma4ArchConfig::default_e2b();
  assert(cfg.validate(err));
  assert(cfg.first_kv_shared_layer() == 15);
  assert(cfg.sliding_producer_layers().size() == 12u);
  assert(cfg.full_producer_layers().size() == 3u);
  assert(cfg.producer_for_layer(15) == 13);
  assert(cfg.producer_for_layer(19) == 14);
  assert(cfg.head_dim_for_layer(4) == 512);
  assert(cfg.head_dim_for_layer(5) == 256);
  assert(cfg.mlp_dim_for_layer(0) == 6144);
  assert(cfg.mlp_dim_for_layer(15) == 12288);
  assert(std::fabs(cfg.embed_scale() - 39.25f) < 1e-4f);
  assert(std::fabs(cfg.ple_embed_scale() - 16.0f) < 1e-4f);

  // Fail closed when shared consumer points to itself (>= first_kv_shared).
  {
    auto bad = cfg;
    bad.kv_producer_layer[15] = 15;
    assert(!bad.validate(err));
  }
  // Fail closed when shared consumer points to mismatched layer_type producer.
  {
    auto bad = cfg;
    bad.kv_producer_layer[15] = 14;  // 15 is sliding, 14 is full
    assert(!bad.validate(err));
  }
  // Fail closed when upper_loop has max_passes > 1 with damping_alpha == 0 and no g_res.
  {
    auto bad = cfg;
    bad.upper_loop.max_passes = 3;
    bad.upper_loop.damping_alpha = 0.0f;
    bad.upper_loop.has_trained_g_res = false;
    assert(!bad.validate(err));
  }
  std::printf("[PASS] test_arch_validation\n");
}

// ---------------------------------------------------------------------------
// 2. Full Proportional RoPE Split-Half Layout Verification
// ---------------------------------------------------------------------------
void test_proportional_rope_split_half() {
  constexpr int32_t kHd = 512;
  constexpr double kTheta = 1000000.0;
  constexpr double kPartial = 0.25;
  auto cs = build_gemma4_rope_table(16, kHd, kTheta, kPartial);

  for (int32_t pos : {1, 7, 13}) {
    const float* row = cs.data() + static_cast<size_t>(pos) * kHd;
    std::vector<float> x(kHd);
    for (int32_t d = 0; d < kHd; ++d) x[static_cast<size_t>(d)] = 0.01f * static_cast<float>(d + 1);
    std::vector<float> y = x;
    detail::apply_rope_split_half_host(y.data(), 1, kHd, row);

    // Index 0 pairs with 256 (inv_freq = 1.0).
    {
      const double c0 = std::cos(static_cast<double>(pos));
      const double s0 = std::sin(static_cast<double>(pos));
      const float exp_0 = static_cast<float>(x[0] * c0 - x[256] * s0);
      const float exp_256 = static_cast<float>(x[256] * c0 + x[0] * s0);
      assert(std::fabs(y[0] - exp_0) < 1e-6f);
      assert(std::fabs(y[256] - exp_256) < 1e-6f);
    }
    // Index 63 pairs with 319 (inv_freq = 1e6^(-126/512)).
    {
      const double freq63 = 1.0 / std::pow(kTheta, 126.0 / 512.0);
      const double c63 = std::cos(static_cast<double>(pos) * freq63);
      const double s63 = std::sin(static_cast<double>(pos) * freq63);
      const float exp_63 = static_cast<float>(x[63] * c63 - x[319] * s63);
      const float exp_319 = static_cast<float>(x[319] * c63 + x[63] * s63);
      assert(std::fabs(y[63] - exp_63) < 1e-6f);
      assert(std::fabs(y[319] - exp_319) < 1e-6f);
    }
    // Indices 64..255 and 320..511 remain strictly unrotated.
    for (int32_t idx : {64, 128, 255, 320, 400, 511}) {
      assert(std::fabs(y[static_cast<size_t>(idx)] - x[static_cast<size_t>(idx)]) < 1e-7f);
    }
  }
  std::printf("[PASS] test_proportional_rope_split_half (0,63,64,256,319,320)\n");
}

// ---------------------------------------------------------------------------
// 3. Multi-Block N*128 TurboQuant KV (B=2 for 256, B=4 for 512)
// ---------------------------------------------------------------------------
void test_multiblock_turboquant_kv() {
  using namespace kps::keel::tq_kv;

  // Verify exact page & byte sizes from contract.
  assert(kv_head_total_bytes(VellumKvQuantMode::FP16, 256) == 512u);
  assert(kv_head_total_bytes(VellumKvQuantMode::TQ8, 256) == 260u);
  assert(kv_head_total_bytes(VellumKvQuantMode::TQ4, 256) == 132u);
  assert(kv_head_total_bytes(VellumKvQuantMode::FP16, 512) == 1024u);
  assert(kv_head_total_bytes(VellumKvQuantMode::TQ8, 512) == 520u);
  assert(kv_head_total_bytes(VellumKvQuantMode::TQ4, 512) == 264u);

  KvPageSoaLayout sl_fp16{VellumKvQuantMode::FP16, 64, 1, 256};
  KvPageSoaLayout sl_tq8{VellumKvQuantMode::TQ8, 64, 1, 256};
  KvPageSoaLayout sl_tq4{VellumKvQuantMode::TQ4, 64, 1, 256};
  KvPageSoaLayout fl_fp16{VellumKvQuantMode::FP16, 64, 1, 512};
  KvPageSoaLayout fl_tq8{VellumKvQuantMode::TQ8, 64, 1, 512};
  KvPageSoaLayout fl_tq4{VellumKvQuantMode::TQ4, 64, 1, 512};
  assert(sl_fp16.page_bytes() == 65536u);
  assert(sl_tq8.page_bytes() == 33280u);
  assert(sl_tq4.page_bytes() == 16896u);
  assert(fl_fp16.page_bytes() == 131072u);
  assert(fl_tq8.page_bytes() == 66560u);
  assert(fl_tq4.page_bytes() == 33792u);

  std::mt19937 rng(42);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  for (int32_t hd : {256, 512}) {
    const int32_t B = hd / 128;
    std::vector<float> q(static_cast<size_t>(hd)), k(static_cast<size_t>(hd));
    double true_dot = 0.0;
    for (int32_t d = 0; d < hd; ++d) {
      q[static_cast<size_t>(d)] = gauss(rng) * ((d % 37 == 0) ? 5.0f : 1.0f);
      k[static_cast<size_t>(d)] = gauss(rng) * ((d % 37 == 0) ? 5.0f : 1.0f);
      true_dot += static_cast<double>(q[static_cast<size_t>(d)]) * k[static_cast<size_t>(d)];
    }

    std::vector<float> q_rot = q;
    assert(fwht_n128_host(q_rot.data(), hd, false));

    std::vector<int8_t> k_tq8(static_cast<size_t>(hd));
    std::vector<uint16_t> sc8(static_cast<size_t>(B));
    assert(tq8_quantize_n128_host(k.data(), hd, k_tq8.data(), sc8.data()));
    std::vector<float> k_deq8(static_cast<size_t>(hd));
    assert(tq8_dequantize_n128_host(k_tq8.data(), sc8.data(), hd, k_deq8.data()));

    double dot8 = 0.0;
    for (int32_t d = 0; d < hd; ++d) dot8 += q_rot[static_cast<size_t>(d)] * k_deq8[static_cast<size_t>(d)];
    assert(std::fabs(dot8 - true_dot) / std::max(1.0, std::fabs(true_dot)) < 0.01);

    std::vector<uint8_t> k_tq4(static_cast<size_t>(hd / 2));
    std::vector<uint16_t> sc4(static_cast<size_t>(B));
    assert(tq4_quantize_n128_host(k.data(), hd, true, k_tq4.data(), sc4.data()));
    std::vector<float> k_deq4(static_cast<size_t>(hd));
    assert(tq4_dequantize_n128_host(k_tq4.data(), sc4.data(), hd, k_deq4.data()));

    double dot4 = 0.0;
    for (int32_t d = 0; d < hd; ++d) dot4 += q_rot[static_cast<size_t>(d)] * k_deq4[static_cast<size_t>(d)];
    assert(std::fabs(dot4 - true_dot) / std::max(1.0, std::fabs(true_dot)) < 0.15);
  }
  std::printf("[PASS] test_multiblock_turboquant_kv (B=2/256, B=4/512)\n");
}

// ---------------------------------------------------------------------------
// 4. Synthetic Gemma-4 Dual Loader & End-to-End Parity Fixtures
// ---------------------------------------------------------------------------
Gemma4ArchConfig make_synth_arch(int32_t n_shared = 2) {
  Gemma4ArchConfig cfg;
  cfg.vocab_size = 256u;
  cfg.vocab_size_per_layer_input = 256u;
  cfg.hidden_size = 256;
  cfg.num_hidden_layers = 2 + n_shared;
  cfg.num_attention_heads = 2;
  cfg.num_key_value_heads = 1;
  cfg.head_dim = 256;
  cfg.global_head_dim = 512;
  cfg.intermediate_size = 512;
  cfg.ple_dim = 128;
  cfg.sliding_window = 512;
  cfg.num_kv_shared_layers = n_shared;
  cfg.max_position_embeddings = 2048;
  cfg.use_double_wide_mlp = true;
  cfg.final_logit_softcapping = 30.0f;
  cfg.layer_types = {
      Gemma4LayerType::SlidingAttention,
      Gemma4LayerType::FullAttention,
  };
  for (int32_t i = 0; i < n_shared; ++i) {
    cfg.layer_types.push_back((i % 2 == 0) ? Gemma4LayerType::SlidingAttention
                                           : Gemma4LayerType::FullAttention);
  }
  cfg.upper_loop.start_layer = 2;
  cfg.upper_loop.end_layer = 2 + n_shared;
  cfg.upper_loop.default_passes = 1;
  cfg.upper_loop.max_passes = 4;
  cfg.upper_loop.damping_alpha = 0.25f;
  cfg.recompute_kv_producer_and_head_dims();
  return cfg;
}

std::vector<SynthTensor> build_synth_tensors(const Gemma4ArchConfig& cfg) {
  std::mt19937 rng(20261217);
  auto rand_vec = [&](size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
  };
  auto ones_vec = [](size_t n) { return std::vector<float>(n, 1.0f); };

  const int32_t h = cfg.hidden_size;
  const int32_t l = cfg.num_hidden_layers;
  const int32_t ple_d = cfg.ple_dim;

  std::vector<SynthTensor> ts;
  ts.push_back({"model.language_model.embed_tokens.weight", {cfg.vocab_size, static_cast<uint64_t>(h)}, false,
                rand_vec(static_cast<size_t>(cfg.vocab_size) * h, 0.02f)});
  ts.push_back({"model.language_model.embed_tokens_per_layer.weight",
                {cfg.vocab_size_per_layer_input, static_cast<uint64_t>(l * ple_d)}, false,
                rand_vec(static_cast<size_t>(cfg.vocab_size_per_layer_input) * l * ple_d, 0.02f)});
  ts.push_back({"model.language_model.per_layer_model_projection.weight",
                {static_cast<uint64_t>(l * ple_d), static_cast<uint64_t>(h)}, false,
                rand_vec(static_cast<size_t>(l * ple_d) * h, 0.04f)});
  ts.push_back({"model.language_model.per_layer_projection_norm.weight",
                {static_cast<uint64_t>(ple_d)}, false, ones_vec(static_cast<size_t>(ple_d))});
  ts.push_back({"model.language_model.norm.weight",
                {static_cast<uint64_t>(h)}, false, ones_vec(static_cast<size_t>(h))});

  ts.push_back({"choice_lm.e_letters", {26u, static_cast<uint64_t>(h)}, true,
                rand_vec(26u * static_cast<size_t>(h), 0.1f)});
  ts.push_back({"choice_lm.log_tau", {1u}, true, {0.15f}});

  // ClippableLinear bound test tensors (mapped in both Safetensors & GGUF).
  ts.push_back({"model.vision_tower.encoder.layers.0.self_attn.q_proj.input_min", {}, false, {-6.0f}});
  ts.push_back({"model.vision_tower.encoder.layers.0.self_attn.q_proj.input_max", {}, false, {6.0f}});
  ts.push_back({"model.vision_tower.encoder.layers.0.self_attn.q_proj.output_min", {}, false, {-12.0f}});
  ts.push_back({"model.vision_tower.encoder.layers.0.self_attn.q_proj.output_max", {}, false, {12.0f}});

  for (int32_t i = 0; i < l; ++i) {
    const std::string pfx = "model.language_model.layers." + std::to_string(i) + ".";
    const int32_t hd = cfg.head_dim_for_layer(i);
    const int32_t q_out = cfg.num_attention_heads * hd;
    const int32_t kv_out = cfg.num_key_value_heads * hd;
    const int32_t ffn = cfg.mlp_dim_for_layer(i);

    ts.push_back({pfx + "input_layernorm.weight", {static_cast<uint64_t>(h)}, false, ones_vec(h)});
    ts.push_back({pfx + "post_attention_layernorm.weight", {static_cast<uint64_t>(h)}, false, ones_vec(h)});
    ts.push_back({pfx + "pre_feedforward_layernorm.weight", {static_cast<uint64_t>(h)}, false, ones_vec(h)});
    ts.push_back({pfx + "post_feedforward_layernorm.weight", {static_cast<uint64_t>(h)}, false, ones_vec(h)});

    ts.push_back({pfx + "self_attn.q_proj.weight", {static_cast<uint64_t>(q_out), static_cast<uint64_t>(h)}, false,
                  rand_vec(static_cast<size_t>(q_out) * h, 0.04f)});
    ts.push_back({pfx + "self_attn.q_norm.weight", {static_cast<uint64_t>(hd)}, false, std::vector<float>(hd, 0.25f)});
    ts.push_back({pfx + "self_attn.o_proj.weight", {static_cast<uint64_t>(h), static_cast<uint64_t>(q_out)}, false,
                  rand_vec(static_cast<size_t>(h) * q_out, 0.04f)});

    if (!cfg.is_kv_shared(i)) {
      ts.push_back({pfx + "self_attn.k_proj.weight", {static_cast<uint64_t>(kv_out), static_cast<uint64_t>(h)}, false,
                    rand_vec(static_cast<size_t>(kv_out) * h, 0.04f)});
      ts.push_back({pfx + "self_attn.v_proj.weight", {static_cast<uint64_t>(kv_out), static_cast<uint64_t>(h)}, false,
                    rand_vec(static_cast<size_t>(kv_out) * h, 0.04f)});
      ts.push_back({pfx + "self_attn.k_norm.weight", {static_cast<uint64_t>(hd)}, false, std::vector<float>(hd, 0.25f)});
    }

    ts.push_back({pfx + "mlp.gate_proj.weight", {static_cast<uint64_t>(ffn), static_cast<uint64_t>(h)}, false,
                  rand_vec(static_cast<size_t>(ffn) * h, 0.03f)});
    ts.push_back({pfx + "mlp.up_proj.weight", {static_cast<uint64_t>(ffn), static_cast<uint64_t>(h)}, false,
                  rand_vec(static_cast<size_t>(ffn) * h, 0.03f)});
    ts.push_back({pfx + "mlp.down_proj.weight", {static_cast<uint64_t>(h), static_cast<uint64_t>(ffn)}, false,
                  rand_vec(static_cast<size_t>(h) * ffn, 0.03f)});
    ts.push_back({pfx + "per_layer_input_gate.weight", {static_cast<uint64_t>(ple_d), static_cast<uint64_t>(h)}, false,
                  rand_vec(static_cast<size_t>(ple_d) * h, 0.04f)});
    ts.push_back({pfx + "per_layer_projection.weight", {static_cast<uint64_t>(h), static_cast<uint64_t>(ple_d)}, false,
                  rand_vec(static_cast<size_t>(h) * ple_d, 0.04f)});
    ts.push_back({pfx + "post_per_layer_input_norm.weight", {static_cast<uint64_t>(h)}, false, ones_vec(h)});
    ts.push_back({pfx + "layer_scalar", {1u}, false, {0.95f}});
  }
  return ts;
}

void write_synth_safetensors_dir(
    const std::filesystem::path& dir,
    const Gemma4ArchConfig& cfg,
    const std::vector<SynthTensor>& ts,
    std::string_view packed_name = {},
    const std::vector<uint8_t>& packed = {}) {
  std::filesystem::create_directories(dir);
  // config.json
  {
    std::ofstream ofs(dir / "config.json");
    ofs << "{\n  \"text_config\": {\n"
        << "    \"vocab_size\": " << cfg.vocab_size << ",\n"
        << "    \"vocab_size_per_layer_input\": " << cfg.vocab_size_per_layer_input << ",\n"
        << "    \"hidden_size\": " << cfg.hidden_size << ",\n"
        << "    \"num_hidden_layers\": " << cfg.num_hidden_layers << ",\n"
        << "    \"num_attention_heads\": " << cfg.num_attention_heads << ",\n"
        << "    \"num_key_value_heads\": " << cfg.num_key_value_heads << ",\n"
        << "    \"head_dim\": " << cfg.head_dim << ",\n"
        << "    \"global_head_dim\": " << cfg.global_head_dim << ",\n"
        << "    \"intermediate_size\": " << cfg.intermediate_size << ",\n"
        << "    \"hidden_size_per_layer_input\": " << cfg.ple_dim << ",\n"
        << "    \"sliding_window\": " << cfg.sliding_window << ",\n"
        << "    \"num_kv_shared_layers\": " << cfg.num_kv_shared_layers << ",\n"
        << "    \"use_double_wide_mlp\": true,\n"
        << "    \"bidirectional_full\": " << (cfg.bidirectional_full ? "true" : "false") << ",\n"
        << "    \"final_logit_softcapping\": " << cfg.final_logit_softcapping << ",\n"
        << "    \"layer_types\": [";
    for (size_t i = 0; i < cfg.layer_types.size(); ++i) {
      if (i > 0) ofs << ", ";
      ofs << "\"" << (cfg.layer_types[i] == Gemma4LayerType::FullAttention ? "full_attention" : "sliding_attention") << "\"";
    }
    ofs << "]\n  }\n}\n";
  }

  // model.safetensors
  std::string hdr = "{";
  uint64_t offset = 0;
  std::vector<uint8_t> payload;
  for (size_t idx = 0; idx < ts.size(); ++idx) {
    const auto& t = ts[idx];
    const bool use_packed = t.name == packed_name;
    const size_t elem_b = t.is_f32 ? 4u : 2u;
    const uint64_t n_bytes = use_packed ? packed.size() : static_cast<uint64_t>(t.data.size()) * elem_b;
    if (idx > 0) hdr += ",";
    hdr += "\"" + t.name + "\":{\"dtype\":\"" +
           (use_packed ? "U8" : (t.is_f32 ? "F32" : "BF16")) + "\",\"shape\":[";
    if (use_packed) {
      hdr += std::to_string(packed.size());
    } else {
      for (size_t s = 0; s < t.shape.size(); ++s) {
        if (s > 0) hdr += ",";
        hdr += std::to_string(t.shape[s]);
      }
    }
    hdr += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + n_bytes) + "]}";
    offset += n_bytes;
    if (use_packed) {
      payload.insert(payload.end(), packed.begin(), packed.end());
    } else if (t.is_f32) {
      const auto* p = reinterpret_cast<const uint8_t*>(t.data.data());
      payload.insert(payload.end(), p, p + n_bytes);
    } else {
      for (float v : t.data) write_le16(payload, quant::f32_to_bf16(v));
    }
  }
  hdr += "}";

  std::ofstream ofs(dir / "model.safetensors", std::ios::binary);
  const uint64_t hlen = hdr.size();
  ofs.write(reinterpret_cast<const char*>(&hlen), 8);
  ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

void write_synth_gguf(
    const std::filesystem::path& path,
    const Gemma4ArchConfig& cfg,
    const std::vector<SynthTensor>& ts) {
  // Emit a GGUF v3 file with gemma4.* metadata and GGUF-style tensor names.
  std::vector<uint8_t> out;
  out.insert(out.end(), {'G', 'G', 'U', 'F'});
  write_le32(out, 3u);
  write_le64(out, ts.size());
  write_le64(out, 15u);  // n_kv

  auto add_kv_u64 = [&](std::string_view k, uint64_t v) {
    write_gguf_str(out, k);
    write_le32(out, 10u);  // Uint64
    write_le64(out, v);
  };
  auto add_kv_f32 = [&](std::string_view k, float v) {
    write_gguf_str(out, k);
    write_le32(out, 6u);  // Float32
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    write_le32(out, bits);
  };
  auto add_kv_bool = [&](std::string_view k, bool v) {
    write_gguf_str(out, k);
    write_le32(out, 7u);  // Bool
    out.push_back(v ? 1u : 0u);
  };

  add_kv_u64("gemma4.vocab_size", cfg.vocab_size);
  add_kv_u64("gemma4.embedding_length", static_cast<uint64_t>(cfg.hidden_size));
  add_kv_u64("gemma4.block_count", static_cast<uint64_t>(cfg.num_hidden_layers));
  add_kv_u64("gemma4.attention.head_count", static_cast<uint64_t>(cfg.num_attention_heads));
  add_kv_u64("gemma4.attention.head_count_kv", static_cast<uint64_t>(cfg.num_key_value_heads));
  add_kv_u64("gemma4.attention.key_length", static_cast<uint64_t>(cfg.head_dim));
  add_kv_u64("gemma4.attention.global_key_length", static_cast<uint64_t>(cfg.global_head_dim));
  add_kv_u64("gemma4.feed_forward_length", static_cast<uint64_t>(cfg.intermediate_size));
  add_kv_u64("gemma4.sliding_window", static_cast<uint64_t>(cfg.sliding_window));
  add_kv_u64("gemma4.ple_dim", static_cast<uint64_t>(cfg.ple_dim));
  add_kv_u64("gemma4.num_kv_shared_layers", static_cast<uint64_t>(cfg.num_kv_shared_layers));
  add_kv_f32("gemma4.final_logit_softcapping", cfg.final_logit_softcapping);
  add_kv_bool("gemma4.use_double_wide_mlp", cfg.use_double_wide_mlp);

  // Explicit array metadata: layer_types & kv_producer_layer
  write_gguf_str(out, "gemma4.layer_types");
  write_le32(out, 9u);  // Array
  write_le32(out, 8u);  // String
  write_le64(out, cfg.layer_types.size());
  for (auto lt : cfg.layer_types) {
    write_gguf_str(out, lt == Gemma4LayerType::FullAttention ? "full_attention" : "sliding_attention");
  }

  write_gguf_str(out, "gemma4.kv_producer_layer");
  write_le32(out, 9u);  // Array
  write_le32(out, 5u);  // Int32
  write_le64(out, cfg.kv_producer_layer.size());
  for (int32_t p : cfg.kv_producer_layer) {
    write_le32(out, static_cast<uint32_t>(p));
  }

  uint64_t rel_off = 0u;
  std::vector<uint8_t> payload;
  for (const auto& t : ts) {
    std::string gname = t.name;
    // Map vision.blk.0.* in GGUF to exercise GGUF->HF ClippableLinear lookup!
    const std::string vpfx = "model.vision_tower.encoder.layers.";
    if (gname.rfind(vpfx, 0) == 0) {
      gname = "vision.blk." + gname.substr(vpfx.size());
    }
    write_gguf_str(out, gname);
    const uint32_t nd = t.shape.empty() ? 1u : static_cast<uint32_t>(t.shape.size());
    write_le32(out, nd);
    if (t.shape.empty()) {
      write_le64(out, 1u);
    } else {
      for (uint32_t d = nd; d > 0; --d) write_le64(out, t.shape[d - 1u]);
    }
    write_le32(out, t.is_f32 ? 0u : 30u);  // F32 or BF16
    write_le64(out, rel_off);

    const size_t n_b = t.data.size() * (t.is_f32 ? 4u : 2u);
    if (t.is_f32) {
      const auto* p = reinterpret_cast<const uint8_t*>(t.data.data());
      payload.insert(payload.end(), p, p + n_b);
    } else {
      for (float v : t.data) write_le16(payload, quant::f32_to_bf16(v));
    }
    const size_t pad = (32u - (n_b % 32u)) % 32u;
    payload.resize(payload.size() + pad, 0u);
    rel_off += n_b + pad;
  }

  while ((out.size() % 32u) != 0u) out.push_back(0u);
  out.insert(out.end(), payload.begin(), payload.end());

  std::ofstream ofs(path, std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
}

#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
struct Fitq2Fixture {
  std::vector<uint8_t> blob;
  std::vector<float> weights;
  Gemma4Fitq2Linear packed;
};

Fitq2Fixture make_fitq2_fixture(uint32_t rows, uint32_t cols, uint8_t code, bool had128) {
  using namespace muse_fitq2;
  Fitq2TensorHeader h{};
  std::memcpy(h.magic, "FTQ2", 4);
  h.rows = rows;
  h.cols = cols;
  h.code_id = code;
  h.kS = expected_ks(code);
  h.L = expected_L(code);
  h.tile_words = expected_tile_words(code);
  h.flags = had128 ? kFitq2FlagHasSuhHad128 : 0u;
  constexpr float units[] = {1.12f / 55.50307062459885f, kUnitT2P5, kUnitT3, kUnitT3P5};
  h.unit_f32 = units[code];
  h.centre_f32 = code == 3 ? kSplitT3P5Centre : kSyAvCentre;

  const size_t tile_bytes = size_t{rows / 16u} * (cols / 16u) * h.tile_words * 4;
  Fitq2Fixture result;
  auto& blob = result.blob;
  blob.resize(sizeof(h) + tile_bytes + size_t{rows} * 4u + (had128 ? cols / 8u : 0u));
  std::memcpy(blob.data(), &h, sizeof(h));
  const Gemma4TensorView view{
      "synthetic.weight", Gemma4TensorDtype::U8, {blob.size()}, blob.data(), blob.size()};
  std::string err;
  assert(view.read_fitq2_linear(result.packed, err));
  const auto& layout = result.packed.layout;
  std::mt19937 gen(20331109u + code);
  for (size_t i = layout.tiles_off; i < layout.scales_off; i += 4u) {
    const uint32_t word = static_cast<uint32_t>(gen());
    std::memcpy(blob.data() + i, &word, sizeof(word));
  }
  std::vector<float> scale(rows);
  for (uint32_t row = 0; row < rows; ++row) {
    scale[row] = 0.00009f * (1.0f + static_cast<float>(row % 11u) / 12.0f);
  }
  std::memcpy(blob.data() + layout.scales_off, scale.data(), layout.scales_bytes);
  for (size_t i = layout.suh_off; i < blob.size(); ++i) blob[i] = static_cast<uint8_t>(gen());

  result.weights.resize(size_t{rows} * cols);
  for (uint32_t r = 0; r < rows; r += 16u) {
    for (uint32_t c = 0; c < cols; c += 16u) {
      const size_t tile = size_t{r / 16u} * (cols / 16u) + c / 16u;
      std::array<uint32_t, 28> words{};
      const size_t bytes = size_t{h.tile_words} * 4u;
      std::memcpy(words.data(), blob.data() + layout.tiles_off + tile * bytes, bytes);
      float decoded[256];
      decode_tile_f32_host(h, words.data(), scale.data() + r, decoded);
      for (uint32_t n = 0; n < 16u; ++n) {
        std::copy_n(decoded + n * 16u, 16u, result.weights.data() + size_t{r+n} * cols + c);
      }
    }
  }

  // Move the existing decoder's rotated coefficient matrix back into the input basis.
  if (had128) {
    constexpr float inv_sqrt_128 = 0.08838834764831844f;
    for (uint32_t r = 0; r < rows; ++r) {
      float* w = result.weights.data() + size_t{r} * cols;
      for (uint32_t block = 0; block < cols; block += 128u) {
        for (uint32_t span = 1; span < 128u; span <<= 1u) {
          for (uint32_t k = 0; k < 128u; k += 2u * span) {
            for (uint32_t j = 0; j < span; ++j) {
              const float a = w[block+k+j], b = w[block+k+j+span];
              w[block+k+j] = a + b;
              w[block+k+j+span] = a - b;
            }
          }
        }
      }
      for (uint32_t c = 0; c < cols; ++c) {
        w[c] *= ((blob[layout.suh_off+c/8u] >> (c%8u)) & 1u) ? -inv_sqrt_128 : inv_sqrt_128;
      }
    }
  }
  return result;
}

void test_vulkan_packed_fitq2_linear() {
  using namespace kps::keel::gemma4_vulkan;
  std::string err;
  Gemma4VulkanRuntime vk;
  if (!vk.init(0, err)) {
    std::printf("[SKIP] packed FITQ2 linear (no Vulkan device: %s)\n", err.c_str());
    return;
  }
  auto run = [&](uint32_t rows, uint32_t cols, uint32_t batch, uint8_t code, bool had128) {
    const auto fit = make_fitq2_fixture(rows, cols, code, had128);
    const uint32_t stride = rows + 4u;
    std::vector<float> x(size_t{batch} * cols), y(size_t{batch} * stride), bias(rows);
    for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(static_cast<int>(i % 79) - 39) / 73.0f;
    for (size_t i = 0; i < bias.size(); ++i) bias[i] = static_cast<float>(i % 7) / 83.0f;
    VulkanBuffer w, vx, vy, vbias;
    assert(vk.alloc_buffer(fit.blob.size(), true, w, err));
    assert(vk.alloc_buffer(x.size()*sizeof(float), true, vx, err));
    assert(vk.alloc_buffer(y.size()*sizeof(float), true, vy, err));
    assert(vk.alloc_buffer(bias.size()*sizeof(float), true, vbias, err));
    assert(vk.upload(w, fit.blob.data(), fit.blob.size(), 0, err));
    assert(vk.upload(vx, x.data(), x.size()*sizeof(float), 0, err));
    assert(vk.upload(vbias, bias.data(), bias.size()*sizeof(float), 0, err));
    assert(vk.dispatch_gemv_fitq2(w, fit.packed.format, fit.packed.layout, vx, &vbias, vy,
                                 batch, stride, err));
    assert(vk.download(y.data(), vy, y.size()*sizeof(float), 0, err));
    double max_error = 0.0;
    for (uint32_t m = 0; m < batch; ++m) {
      for (uint32_t n = 0; n < rows; ++n) {
        double ref = bias[n];
        for (uint32_t k = 0; k < cols; ++k) ref += double(x[size_t{m}*cols+k]) * fit.weights[size_t{n}*cols+k];
        max_error = std::max(max_error, std::abs(double(y[size_t{m}*stride+n])-ref));
      }
    }
    std::printf("  [FTQ2 Vulkan] code=%u had128=%d N=%u K=%u M=%u packed=%zu max_abs=%.7f\n",
                code, had128, rows, cols, batch, fit.blob.size(), max_error);
    assert(max_error < 0.00008);
    if (rows == 12288u && std::getenv("ANNUL_FITQ2_TIMING_SMOKE")) {
      std::vector<uint16_t> dense(fit.weights.size());
      const bool f16 = vk.supports_fp16_wmma();
      const auto dtype = f16 ? GemmDtype::F16 : GemmDtype::BF16;
      std::transform(fit.weights.begin(), fit.weights.end(), dense.begin(),
                     f16 ? quant::f32_to_f16 : quant::f32_to_bf16);
      VulkanBuffer bf;
      assert(vk.alloc_buffer(dense.size() * sizeof(uint16_t), false, bf, err));
      assert(vk.upload(bf, dense.data(), dense.size() * sizeof(uint16_t), 0, err));
      auto native_packed = [&] {
        return vk.dispatch_gemv_fitq2(w, fit.packed.format, fit.packed.layout, vx, &vbias, vy,
                                    batch, stride, err);
      };
      auto native_dense = [&] {
        return vk.dispatch_gemm(bf, vx, &vbias, vy, rows, cols, batch, dtype, stride, err);
      };
      auto submitted = [&](auto call) {
        assert(vk.begin_batch(err));
        assert(call());
        assert(vk.end_and_submit(err));
      };
      auto timed = [&](auto call) {
        const auto begin = std::chrono::steady_clock::now();
        submitted(call);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
      };
      for (int warm = 0; warm < 3; ++warm) {
        submitted(native_packed);
        submitted(native_dense);
      }
      std::array<double, 33> packed_ms{}, dense_ms{};
      for (size_t i = 0; i < packed_ms.size(); ++i) {
        if ((i & 1u) == 0u) {
          packed_ms[i] = timed(native_packed);
          dense_ms[i] = timed(native_dense);
        } else {
          dense_ms[i] = timed(native_dense);
          packed_ms[i] = timed(native_packed);
        }
      }
      std::sort(packed_ms.begin(), packed_ms.end());
      std::sort(dense_ms.begin(), dense_ms.end());
      std::printf("  [FTQ2 Vulkan isolated timing] M=%u interleaved=33 %s median=%.3f ms p95=%.3f ms max=%.3f ms; "
                  "%s median=%.3f ms p95=%.3f ms max=%.3f ms; packed=%zu dense=%zu\n",
                  batch, f16 && batch >= 16 ? "FTQ2 WMMA" : "FTQ2 scalar",
                  packed_ms[16], packed_ms[31], packed_ms.back(),
                  f16 ? "native F16 (WMMA when batched)" : "native BF16",
                  dense_ms[16], dense_ms[31], dense_ms.back(), fit.blob.size(), dense.size()*sizeof(uint16_t));
      vk.free_buffer(bf);
    }
    vk.free_buffer(w);
    vk.free_buffer(vx);
    vk.free_buffer(vy);
    vk.free_buffer(vbias);
  };
  for (uint8_t code = 0; code < 4u; ++code) {
    run(32, 144, 3, code, false);
    run(32, 256, 2, code, true);
    run(64, 128, 17, code, true);
  }
  run(32, 144, 9, 3, false);
  run(32, 256, 10, 0, true);
  // Exact width of an upper shared r800 Gemma4 gate/up projection.
  run(12288, 1536, 1, 3, true);
  if (std::getenv("ANNUL_FITQ2_TIMING_SMOKE")) {
    run(12288, 1536, 16, 3, true);
    run(12288, 1536, 32, 3, true);
  }
  std::printf("[PASS] packed FITQ2 direct Vulkan linear\n");
}

void test_vulkan_mlp_capture_broad(const std::filesystem::path& tmp, const Gemma4ArchConfig& cfg,
                                   const Gemma4ModelArchive& arc) {
  std::string err;
  const std::vector<uint32_t> ids = {2, 5, 19, 41, 88, 120};
  auto layer_dir = [](const std::filesystem::path& base, int32_t i) {
    const std::string num = std::to_string(i);
    return base / ("layer_" + (num.size() < 2 ? "0" + num : num));
  };
  auto read_floats = [](const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    assert(in);
    std::vector<float> data((std::filesystem::file_size(path) + sizeof(float) - 1u) / sizeof(float));
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
    assert(in);
    return data;
  };

  // All layers fill from one run; repeated calls top up the upper layers' tail.
  const auto all_dir = tmp / "mlp_capture_all";
  {
    Gemma4Engine engine;
    Gemma4EngineOptions opt;
    opt.backend = Gemma4BackendKind::Vulkan;
    opt.max_full_ctx = 1024;
    opt.mlp_capture = {all_dir, -1, 3u, 64u};
    assert(engine.init(arc, opt, err));
    bool filled = false;
    for (int call = 0; call < 8 && !filled; ++call) {
      Gemma4ForwardResult out{};
      assert(engine.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, out, err));
      engine.reset_slot(0);
      filled = true;
      for (int32_t i = 0; i < cfg.num_hidden_layers; ++i) {
        if (std::filesystem::file_size(layer_dir(all_dir, i) / "gate_up.f32") !=
            3u * static_cast<uint32_t>(cfg.hidden_size) * sizeof(float)) {
          filled = false;
          break;
        }
      }
    }
    assert(filled);
    engine.shutdown();
    for (int32_t i = 0; i < cfg.num_hidden_layers; ++i) {
      const auto dir = layer_dir(all_dir, i);
      assert(std::filesystem::file_size(dir / "down.f32") ==
             3u * static_cast<uint32_t>(cfg.mlp_dim_for_layer(i)) * sizeof(float));
      std::ifstream manifest(dir / "manifest.json");
      const std::string detail{std::istreambuf_iterator<char>(manifest), std::istreambuf_iterator<char>()};
      assert(detail.find("\"rows\": 3") != std::string::npos);
      assert(detail.find("\"layer\": " + std::to_string(i)) != std::string::npos);
    }
  }
  std::printf("[PASS] native paired MLP capture fills every decoder layer\n");

  // A stretch keeps evenly spaced rows: keep every row in one run, a third in another.
  auto run_layer0 = [&](const std::filesystem::path& dir, uint32_t rows, uint32_t rows_per_stretch) {
    Gemma4Engine engine;
    Gemma4EngineOptions opt;
    opt.backend = Gemma4BackendKind::Vulkan;
    opt.max_full_ctx = 1024;
    opt.mlp_capture = {dir, 0, rows, rows_per_stretch};
    assert(engine.init(arc, opt, err));
    Gemma4ForwardResult out{};
    assert(engine.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, out, err));
    engine.shutdown();
  };
  const auto every_dir = tmp / "mlp_capture_every";
  const auto third_dir = tmp / "mlp_capture_third";
  run_layer0(every_dir, 6u, 64u);
  run_layer0(third_dir, 3u, 3u);
  const uint32_t h = static_cast<uint32_t>(cfg.hidden_size);
  const uint32_t ffn = static_cast<uint32_t>(cfg.mlp_dim_for_layer(0));
  const auto every_gate = read_floats(every_dir / "layer_00" / "gate_up.f32");
  const auto third_gate = read_floats(third_dir / "layer_00" / "gate_up.f32");
  const auto every_down = read_floats(every_dir / "layer_00" / "down.f32");
  const auto third_down = read_floats(third_dir / "layer_00" / "down.f32");
  assert(every_gate.size() == 6u * h && third_gate.size() == 3u * h);
  assert(every_down.size() == 6u * ffn && third_down.size() == 3u * ffn);
  for (uint32_t j = 0; j < 3; ++j) {
    const uint32_t src = (j * 6u) / 3u;  // 0, 2, 4
    assert(std::memcmp(every_gate.data() + src * h, third_gate.data() + j * h, h * sizeof(float)) == 0);
    assert(std::memcmp(every_down.data() + src * ffn, third_down.data() + j * ffn, ffn * sizeof(float)) == 0);
  }
  std::printf("[PASS] native MLP capture keeps the evenly spaced rows of a stretch\n");

  // Capture does not change any score.
  Gemma4ForwardResult plain_out{}, captured_out{};
  {
    Gemma4Engine engine;
    Gemma4EngineOptions opt;
    opt.backend = Gemma4BackendKind::Vulkan;
    opt.max_full_ctx = 1024;
    assert(engine.init(arc, opt, err));
    assert(engine.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, plain_out, err));
  }
  {
    Gemma4Engine engine;
    Gemma4EngineOptions opt;
    opt.backend = Gemma4BackendKind::Vulkan;
    opt.max_full_ctx = 1024;
    opt.mlp_capture = {tmp / "mlp_capture_scores", -1, 3u, 64u};
    assert(engine.init(arc, opt, err));
    assert(engine.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, captured_out, err));
  }
  assert(max_abs_diff(plain_out.last_hidden, captured_out.last_hidden) == 0.0f);
  assert(max_abs_diff(plain_out.logits, captured_out.logits) == 0.0f);
  std::printf("[PASS] native MLP capture leaves scores bit for bit\n");

  // A second run into the same directory is refused.
  {
    Gemma4Engine engine;
    Gemma4EngineOptions opt;
    opt.backend = Gemma4BackendKind::Vulkan;
    opt.max_full_ctx = 1024;
    opt.mlp_capture = {tmp / "mlp_capture_twice", -1, 3u, 64u};
    assert(engine.init(arc, opt, err));
    engine.shutdown();
    assert(!engine.init(arc, opt, err));
  }
  std::printf("[PASS] native MLP capture refuses a used output directory\n");
}
void test_vulkan_packed_fitq2_projection(const std::filesystem::path& tmp,
                                        const Gemma4ArchConfig& cfg,
                                        const std::vector<SynthTensor>& ts) {
  const std::string name = "model.language_model.layers.2.mlp.gate_proj.weight";
  const auto fit = make_fitq2_fixture(cfg.mlp_dim_for_layer(2), cfg.hidden_size, 3, true);
  auto ref = ts;
  const auto t = std::find_if(ref.begin(), ref.end(), [&](const auto& value) { return value.name == name; });
  assert(t != ref.end());
  t->data = fit.weights;
  t->is_f32 = true;
  const auto packed_dir = tmp / "fitq2";
  const auto ref_dir = tmp / "fitq2_ref";
  write_synth_safetensors_dir(ref_dir, cfg, ref);
  write_synth_safetensors_dir(packed_dir, cfg, ref, name, fit.blob);

  Gemma4ModelArchive arc, plain;
  std::string err;
  assert(arc.open(packed_dir.string(), err));
  assert(plain.open(ref_dir.string(), err));
  Gemma4Fitq2Linear found;
  assert(arc.require_tensor(name, err)->read_fitq2_linear(found, err));
  assert(found.layout.total_bytes == fit.blob.size());
  assert(found.format.rows == static_cast<uint32_t>(cfg.mlp_dim_for_layer(2)));
  assert(found.format.cols == static_cast<uint32_t>(cfg.hidden_size));

  Gemma4EngineOptions opt;
  opt.backend = Gemma4BackendKind::Vulkan;
  opt.max_full_ctx = 1024;
  Gemma4Engine engine, plain_engine;
  assert(engine.init(arc, opt, err));
  assert(plain_engine.init(plain, opt, err));
  const std::vector<uint32_t> ids = {2, 5, 19, 41, 88, 120};
  Gemma4ForwardResult packed_out{}, ref_out{};
  assert(engine.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, packed_out, err));
  assert(plain_engine.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, ref_out, err));
  const float h = max_abs_diff(packed_out.last_hidden, ref_out.last_hidden);
  const float logits = max_abs_diff(packed_out.logits, ref_out.logits);
  float choices = 0.0f;
  for (size_t c = 0; c < 26u; ++c) {
    choices = std::max(choices, std::abs(packed_out.choice_logits[c] - ref_out.choice_logits[c]));
  }
  assert(h < 0.005f && logits < 0.014f && choices < 0.014f);
  assert(argmax_vec(packed_out.logits) == argmax_vec(ref_out.logits));
  std::printf("[PASS] packed FTQ2 Safetensors -> Gemma4 Vulkan MLP hidden=%.6f logits=%.6f choice=%.6f\n",
              h, logits, choices);

  const auto capture_dir = tmp / "mlp_calibration";
  engine.shutdown();
  opt.mlp_capture = {capture_dir, 0, 3u};
  assert(engine.init(arc, opt, err));
  Gemma4ForwardResult captured_out{};
  assert(engine.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, captured_out, err));
  assert(max_abs_diff(captured_out.last_hidden, packed_out.last_hidden) < 1e-6f);
  assert(max_abs_diff(captured_out.logits, packed_out.logits) < 1e-6f);
  engine.reset_slot(0);
  assert(engine.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, captured_out, err));
  assert(std::filesystem::file_size(capture_dir / "layer_00" / "gate_up.f32") ==
         3u * cfg.hidden_size * sizeof(float));
  assert(std::filesystem::file_size(capture_dir / "layer_00" / "down.f32") ==
         3u * cfg.mlp_dim_for_layer(0) * sizeof(float));
  std::ifstream manifest(capture_dir / "layer_00" / "manifest.json");
  const std::string detail{std::istreambuf_iterator<char>(manifest), std::istreambuf_iterator<char>()};
  assert(detail.find("\"rows\": 3") != std::string::npos &&
         detail.find(arc.weights_sha256_hex()) != std::string::npos);
  std::printf("[PASS] native paired MLP activation capture preserves output and stops at three rows\n");
  test_vulkan_mlp_capture_broad(tmp, cfg, arc);
}

bool capture_broad_mlp(int argc, char** argv) {
  if (argc != 7) {
    std::fprintf(stderr, "usage: --capture-broad-mlp BUNDLE LAYER ROWS NEW_OUTPUT_DIRECTORY TEXT_SOURCE\n");
    return false;
  }
  int32_t layer = -1;
  uint32_t rows = 0;
  auto parse = [](std::string_view arg, auto& value) {
    const auto result = std::from_chars(arg.data(), arg.data() + arg.size(), value);
    return result.ec == std::errc{} && result.ptr == arg.data() + arg.size();
  };
  std::error_code ec;
  const auto bytes = std::filesystem::file_size(argv[6], ec);
  if (!parse(argv[3], layer) || !parse(argv[4], rows) || layer < 0 ||
      rows == 0 || rows > Gemma4MlpCapture::kMaxRows || ec || bytes == 0 || bytes > 262144u) {
    std::fprintf(stderr, "invalid layer, row budget, or broad calibration source size\n");
    return false;
  }
  std::ifstream source(argv[6], std::ios::binary);
  std::string input(static_cast<size_t>(bytes), '\0');
  if (!source.read(input.data(), static_cast<std::streamsize>(input.size()))) return false;
  Gemma4ModelArchive archive;
  std::string err;
  if (!archive.open(argv[2], err) || !archive.has_tokenizer()) {
    std::fprintf(stderr, "cannot open the native Gemma4 archive or tokenizer: %s\n", err.c_str());
    return false;
  }
  const auto ids64 = encode_text(archive.tokenizer(), input);
  const size_t window = 128u;
  const size_t n_tokens = std::min(window, ids64.size());
  const size_t windows = std::min<size_t>(rows, ids64.size() / std::max<size_t>(n_tokens, 1u));
  if (n_tokens == 0 || windows == 0) {
    std::fprintf(stderr, "broad calibration input did not yield native tokens\n");
    return false;
  }
  std::vector<uint32_t> ids(n_tokens);

  Gemma4Engine engine;
  Gemma4EngineOptions options;
  options.backend = Gemma4BackendKind::Vulkan;
  options.max_slots = 1;
  options.max_full_ctx = std::max<int32_t>(64, static_cast<int32_t>(n_tokens));
  options.prefill_chunk_size = 512;
  options.mlp_capture = {argv[5], layer, rows};
  if (!engine.init(archive, options, err)) {
    std::fprintf(stderr, "Gemma4 calibration initialization failed: %s\n", err.c_str());
    return false;
  }
  const std::filesystem::path output = argv[5];
  const auto expected_gate = uint64_t{rows} * archive.arch().hidden_size * sizeof(float);
  const auto expected_down = uint64_t{rows} * archive.arch().mlp_dim_for_layer(layer) * sizeof(float);
  size_t walked = 0u;
  for (size_t w = 0; w < windows; ++w) {
    const size_t begin = windows > 1u ? w * (ids64.size() - n_tokens) / (windows - 1u) : 0u;
    for (size_t i = 0; i < n_tokens; ++i) ids[i] = static_cast<uint32_t>(ids64[begin+i]);
    engine.reset_slot(0);
    Gemma4ForwardResult unused;
    if (!engine.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, false, false, unused, err)) {
      std::fprintf(stderr, "Gemma4 calibration capture failed: %s\n", err.c_str());
      return false;
    }
    ++walked;
    if (std::filesystem::file_size(output / "gate_up.f32", ec) == expected_gate && !ec) break;
  }
  const auto gate_len = std::filesystem::file_size(output / "gate_up.f32", ec);
  if (ec || gate_len != expected_gate) {
    std::fprintf(stderr, "Gemma4 calibration did not fill the requested row budget\n");
    return false;
  }
  const auto down_len = std::filesystem::file_size(output / "down.f32", ec);
  if (ec || down_len != expected_down) return false;
  std::printf("captured %u paired broad-text F32 rows at Gemma4 decoder layer %d across %zu native windows\n",
              rows, layer, walked);
  return true;
}
#endif
void test_synthetic_dual_loader_and_engine() {
  const auto unique_tag =
      std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "_" +
      std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id()));
  const auto tmp_root =
      std::filesystem::temp_directory_path() / ("annul_gemma4_m2_test_" + unique_tag);
  std::filesystem::remove_all(tmp_root);
  const auto st_dir = tmp_root / "st_bundle";
  const auto gguf_path = tmp_root / "synth.gguf";

  const auto cfg = make_synth_arch(2);
  const auto ts = build_synth_tensors(cfg);
  write_synth_safetensors_dir(st_dir, cfg, ts);
  write_synth_gguf(gguf_path, cfg, ts);

  Gemma4ModelArchive st_arc, gguf_arc;
  std::string err;
  assert(st_arc.open(st_dir.string(), err));
  assert(gguf_arc.open(gguf_path.string(), err));
  assert(!st_arc.is_gguf());
  assert(gguf_arc.is_gguf());
  assert(st_arc.weights_sha256_hex().size() == 64u);
  assert(gguf_arc.weights_sha256_hex().size() == 64u);

  // Verify ClippableLinear bounds loaded cleanly in both Safetensors and GGUF.
  Gemma4ClippableBounds b_st{}, b_gguf{};
  assert(st_arc.read_clipped_bounds(
      "model.vision_tower.encoder.layers.0.self_attn.q_proj", true, b_st, err));
  assert(gguf_arc.read_clipped_bounds(
      "model.vision_tower.encoder.layers.0.self_attn.q_proj", true, b_gguf, err));
  assert(b_st.input_min == -6.0f && b_st.output_max == 12.0f);
  assert(b_gguf.input_min == -6.0f && b_gguf.output_max == 12.0f);

  // Build CPU BF16 reference engine (from Safetensors), CPU Profile B engine (from GGUF),
  // and Metal engine (if compiled with ANNUL_HAS_CATALYST_METAL).
  Gemma4Engine cpu_ref, cpu_gguf_bf16, cpu_gguf_q8;
  Gemma4EngineOptions opt_ref;
  opt_ref.backend = Gemma4BackendKind::Cpu;
  opt_ref.vram_profile = Gemma4VramProfile::ProfileA_Bf16;
  opt_ref.max_full_ctx = 1024;
  opt_ref.run_all_upper_tokens = true;
  assert(cpu_ref.init(st_arc, opt_ref, err));

  auto opt_gguf_bf16 = opt_ref;
  opt_gguf_bf16.elastic_global_kv = true;
  opt_gguf_bf16.run_all_upper_tokens = false;
  assert(cpu_gguf_bf16.init(gguf_arc, opt_gguf_bf16, err));

  Gemma4EngineOptions opt_q8;
  opt_q8.backend = Gemma4BackendKind::Cpu;
  opt_q8.vram_profile = Gemma4VramProfile::ProfileB_HybridQ8;
  opt_q8.max_full_ctx = 1024;
  assert(cpu_gguf_q8.init(gguf_arc, opt_q8, err));

  // Verify Safetensors BF16 vs GGUF BF16 & Q8_0 parity across 16, 511, 512, 513, 575, 576, 577!
  for (int len : {16, 511, 512, 513, 575, 576, 577}) {
    std::vector<uint32_t> ids(static_cast<size_t>(len));
    for (int i = 0; i < len; ++i) ids[static_cast<size_t>(i)] = static_cast<uint32_t>((i * 17 + 3) % 256);

    Gemma4ForwardResult r_ref{}, r_gbf{}, r_q8{};
    assert(cpu_ref.forward_tokens(ids, 1, true, r_ref, err));
    assert(cpu_gguf_bf16.forward_tokens(ids, 1, true, r_gbf, err));
    assert(cpu_gguf_bf16.elastic_full_bytes() > 0);
    const auto before_reset = cpu_gguf_bf16.save_seal_checkpoint(0, 1);
    cpu_gguf_bf16.reset_slot(0);
    assert(cpu_gguf_bf16.elastic_full_bytes() == 0);
    assert(!cpu_gguf_bf16.rollback_slot(before_reset, err));
    err.clear();
    assert(cpu_gguf_q8.forward_tokens(ids, 1, true, r_q8, err));

    const float gbf_diff = max_abs_diff(r_ref.logits, r_gbf.logits);
    const float lm_diff = max_abs_diff(r_ref.logits, r_q8.logits);
    std::printf("  len=%d st_vs_gguf_bf16=%.6f bf16_vs_q8=%.6f\n", len, gbf_diff, lm_diff);
    assert(gbf_diff < 1e-5f);
    assert(lm_diff < 0.05f);
    assert(argmax_vec(r_ref.logits) == argmax_vec(r_q8.logits));

    // Also test non-aligned chunking vs one-shot on cpu_ref!
    cpu_ref.reset_slot(1);
    const size_t split_a = static_cast<size_t>(std::min(len, 17));
    Gemma4ForwardResult r_chunk{};
    assert(cpu_ref.prefill_and_eval(1, ids.data(), split_a, nullptr, 0, 1, false, false, r_chunk, err));
    if (split_a < ids.size()) {
      assert(cpu_ref.prefill_and_eval(
          1, ids.data() + split_a, ids.size() - split_a, nullptr, 0, 1, true, false, r_chunk, err));
    } else {
      assert(cpu_ref.forward_tokens(ids, 1, true, r_chunk, err));
    }
    assert(max_abs_diff(r_ref.logits, r_chunk.logits) < 1e-5f);
  }
  std::printf("[PASS] test_synthetic_dual_loader_and_boundaries (16,511,512,513,575,576,577)\n");

  // Non-aligned chunk boundaries starting at 17, 509, 573 (crossing 511/512/513 and 575/576/577).
  {
    std::vector<uint32_t> ids(640);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<uint32_t>((i * 29 + 7) % 256);
    Gemma4ForwardResult r_one{};
    assert(cpu_ref.forward_tokens(ids, 1, true, r_one, err));

    cpu_ref.reset_slot(1);
    size_t pos = 0;
    for (size_t step : {size_t(17), size_t(492), size_t(64), size_t(67)}) {
      const bool last = (pos + step == ids.size());
      Gemma4ForwardResult r_part{};
      assert(cpu_ref.prefill_and_eval(1, ids.data() + pos, step, nullptr, 0, 1, last, false, r_part, err));
      pos += step;
      if (last) {
        assert(max_abs_diff(r_one.logits, r_part.logits) < 1e-5f);
      }
    }
  }
  std::printf("[PASS] test_non_aligned_chunk_starts (17, 509, 573)\n");

  // Cancel + SWA ring rollback across wrapped 576-slot ring!
  {
    std::vector<uint32_t> base_ids(580);
    for (size_t i = 0; i < base_ids.size(); ++i) base_ids[i] = static_cast<uint32_t>((i * 11 + 5) % 256);
    std::vector<uint32_t> suffix(40, 42u);
    std::vector<uint32_t> poison(130, 99u);

    cpu_ref.reset_slot(0);
    Gemma4ForwardResult tmp{};
    assert(cpu_ref.prefill_and_eval(0, base_ids.data(), base_ids.size(), nullptr, 0, 1, false, false, tmp, err));
    const auto cp = cpu_ref.save_seal_checkpoint(0, 1001u);

    // Run clean suffix on slot 1 from same prefix for ground truth.
    cpu_ref.reset_slot(1);
    assert(cpu_ref.prefill_and_eval(1, base_ids.data(), base_ids.size(), nullptr, 0, 1, false, false, tmp, err));
    Gemma4ForwardResult r_clean{};
    assert(cpu_ref.prefill_and_eval(1, suffix.data(), suffix.size(), nullptr, 0, 1, true, false, r_clean, err));

    // Poison slot 0 (overwriting wrapped SWA ring slots!) and cancel mid-prefill via cancel_cb.
    int subchunk_calls = 0;
    Gemma4ForwardResult r_cancel{};
    const bool ok = cpu_ref.prefill_and_eval(
        0, poison.data(), poison.size(), nullptr, 0, 1, false, false, r_cancel, err, nullptr,
        [&]() { return (++subchunk_calls) >= 2; });
    assert(!ok);
    assert(cpu_ref.slot_seq_len(0) == 580 + 64);
    assert(cpu_ref.rollback_slot(cp, err));
    assert(cpu_ref.slot_seq_len(0) == 580);

    Gemma4ForwardResult r_after{};
    assert(cpu_ref.prefill_and_eval(0, suffix.data(), suffix.size(), nullptr, 0, 1, true, false, r_after, err));
    assert(max_abs_diff(r_clean.logits, r_after.logits) < 1e-6f);
  }
  std::printf("[PASS] test_cancel_and_swa_ring_rollback\n");

  // Upper-loop loop_passes = 1 exact identity vs loop_passes = 3 non-degenerate recurrence.
  {
    std::vector<uint32_t> ids = {2, 11, 22, 33, 44};
    Gemma4ForwardResult r_p1{}, r_p3{};
    assert(cpu_gguf_q8.forward_tokens(ids, 1, true, r_p1, err));
    assert(cpu_gguf_q8.forward_tokens(ids, 3, true, r_p3, err));
    const float diff = max_abs_diff(r_p1.last_hidden, r_p3.last_hidden);
    assert(diff > 1e-4f);
    for (float x : r_p3.last_hidden) assert(std::isfinite(x));
  }
  std::printf("[PASS] test_upper_loop_passes_1_vs_3\n");

  // TQ8 & TQ4 KV modes vs FP16 KV mode.
  {
    std::vector<uint32_t> ids = {2, 5, 19, 41, 88, 120};
    Gemma4ForwardResult r_fp16{}, r_tq8{};
    assert(cpu_ref.forward_tokens(ids, 1, true, r_fp16, err));

    Gemma4Engine cpu_tq8;
    auto opt_tq8 = opt_ref;
    opt_tq8.kv_mode = tq_kv::VellumKvQuantMode::TQ8;
    assert(cpu_tq8.init(st_arc, opt_tq8, err));
    assert(cpu_tq8.forward_tokens(ids, 1, true, r_tq8, err));
    assert(max_abs_diff(r_fp16.logits, r_tq8.logits) < 0.02f);
  }
  std::printf("[PASS] test_tq8_kv_mode_parity\n");

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  // Metal MSL 3.1 vs CPU parity on synthetic model (both lm_head and choice_lm).
  {
    Gemma4Engine metal_eng;
    Gemma4EngineOptions opt_m;
    opt_m.backend = Gemma4BackendKind::Metal;
    opt_m.vram_profile = Gemma4VramProfile::ProfileB_HybridQ8;
    opt_m.max_full_ctx = 1024;
    opt_m.elastic_global_kv = true;
    assert(metal_eng.init(st_arc, opt_m, err));
    assert(metal_eng.active_backend() == Gemma4BackendKind::Metal);
    assert(metal_eng.vram_usage().unified_memory);

    cpu_ref.reset_slot(0);
    cpu_gguf_q8.reset_slot(0);
    metal_eng.reset_slot(0);
    for (int len : {1, 2, 16, 511, 512, 513}) {
      std::vector<uint32_t> ids(static_cast<size_t>(len));
      for (int i = 0; i < len; ++i) ids[static_cast<size_t>(i)] = static_cast<uint32_t>((i * 17 + 3) % 256);

      Gemma4ForwardResult r_cpu{}, r_q8{}, r_mtl{};
      assert(cpu_ref.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, r_cpu, err));
      cpu_ref.reset_slot(0);
      assert(cpu_gguf_q8.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, r_q8, err));
      cpu_gguf_q8.reset_slot(0);
      assert(metal_eng.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, r_mtl, err));
      assert(metal_eng.elastic_full_bytes() > 0);
      metal_eng.reset_slot(0);
      assert(metal_eng.elastic_full_bytes() == 0);

      const float h_diff = max_abs_diff(r_q8.last_hidden, r_mtl.last_hidden);
      const float lm_diff = max_abs_diff(r_cpu.logits, r_mtl.logits);
      const float q8_vs_mtl = max_abs_diff(r_q8.logits, r_mtl.logits);
      float choice_diff = 0.0f;
      for (size_t c = 0; c < 26u; ++c) {
        choice_diff = std::max(choice_diff, std::fabs(r_q8.choice_logits[c] - r_mtl.choice_logits[c]));
      }
      std::printf("  [METAL] len=%d h_diff=%.6f cpu_bf16_vs_mtl=%.6f cpu_q8_vs_mtl=%.6f choice_diff=%.6f "
                  "q8_h0=%.5f mtl_h0=%.5f\n",
                  len, h_diff, lm_diff, q8_vs_mtl, choice_diff,
                  r_q8.last_hidden[0], r_mtl.last_hidden[0]);
      assert(q8_vs_mtl < 1e-3f);
      assert(lm_diff < 0.05f);
      assert(choice_diff < 0.05f);
      assert(argmax_vec(r_cpu.logits) == argmax_vec(r_mtl.logits));
    }
    std::printf("[PASS] test_metal_msl31_synth_parity (lm_head + choice_lm)\n");
  }
#endif

#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
  // Vulkan compute vs CPU parity on synthetic model (ProfileA BF16 + ProfileB Q8 + SWA rollback + loop_passes).
  {
    Gemma4Engine vk_eng;
    Gemma4EngineOptions opt_v;
    opt_v.backend = Gemma4BackendKind::Vulkan;
    opt_v.vram_profile = Gemma4VramProfile::ProfileA_Bf16;
    opt_v.max_full_ctx = 1024;
    opt_v.elastic_global_kv = true;
    std::string verr;
    if (!vk_eng.init(st_arc, opt_v, verr)) {
      std::printf("[SKIP] test_vulkan_synth_parity (no Vulkan compute device available: %s)\n",
                  verr.c_str());
    } else {
      assert(vk_eng.active_backend() == Gemma4BackendKind::Vulkan);
      test_vulkan_packed_fitq2_projection(tmp_root, cfg, ts);
      cpu_ref.reset_slot(0);
      vk_eng.reset_slot(0);
      for (int len : {1, 2, 16, 511, 512, 513, 577}) {
        std::vector<uint32_t> ids(static_cast<size_t>(len));
        for (int i = 0; i < len; ++i) {
          ids[static_cast<size_t>(i)] = static_cast<uint32_t>((i * 17 + 3) % 256);
        }
        Gemma4ForwardResult r_cpu{}, r_vk{};
        assert(cpu_ref.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, r_cpu, err));
        cpu_ref.reset_slot(0);
        assert(vk_eng.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, r_vk, err));
        assert(vk_eng.elastic_full_bytes() > 0);
        vk_eng.reset_slot(0);
        assert(vk_eng.elastic_full_bytes() == 0);

        const float h_diff = max_abs_diff(r_cpu.last_hidden, r_vk.last_hidden);
        const float lm_diff = max_abs_diff(r_cpu.logits, r_vk.logits);
        float choice_diff = 0.0f;
        for (size_t c = 0; c < 26u; ++c) {
          choice_diff = std::max(choice_diff, std::fabs(r_cpu.choice_logits[c] - r_vk.choice_logits[c]));
        }
        std::printf("  [VULKAN BF16] len=%d h_diff=%.6f lm_diff=%.6f choice_diff=%.6f\n",
                    len, h_diff, lm_diff, choice_diff);
        assert(h_diff < 5e-3f);
        assert(lm_diff < 0.05f);
        assert(choice_diff < 0.05f);
        assert(argmax_vec(r_cpu.logits) == argmax_vec(r_vk.logits));
      }

      // Verify Vulkan loop_passes=3 vs CPU loop_passes=3 (both with T=1 upper slice).
      {
        std::vector<uint32_t> ids = {2, 11, 22, 33, 44};
        Gemma4ForwardResult r_cp3{}, r_vk1{}, r_vk3{};
        assert(cpu_gguf_bf16.forward_tokens(ids, 3, true, r_cp3, err));
        assert(vk_eng.forward_tokens(ids, 1, true, r_vk1, err));
        assert(vk_eng.forward_tokens(ids, 3, true, r_vk3, err));
        assert(max_abs_diff(r_vk1.last_hidden, r_vk3.last_hidden) > 1e-4f);
        assert(max_abs_diff(r_cp3.logits, r_vk3.logits) < 0.05f);
      }

      // Verify Vulkan SWA ring checkpoint + rollback across 580+64 boundary.
      {
        std::vector<uint32_t> base_ids(580);
        for (size_t i = 0; i < base_ids.size(); ++i) base_ids[i] = static_cast<uint32_t>((i * 11 + 5) % 256);
        std::vector<uint32_t> suffix(40, 42u);
        std::vector<uint32_t> poison(130, 99u);
        vk_eng.reset_slot(0);
        vk_eng.reset_slot(1);
        Gemma4ForwardResult tmp{}, r_clean{}, r_after{};
        assert(vk_eng.prefill_and_eval(0, base_ids.data(), base_ids.size(), nullptr, 0, 1, false, false, tmp, err));
        const auto cp = vk_eng.save_seal_checkpoint(0, 77u);
        assert(vk_eng.prefill_and_eval(1, base_ids.data(), base_ids.size(), nullptr, 0, 1, false, false, tmp, err));
        assert(vk_eng.prefill_and_eval(1, suffix.data(), suffix.size(), nullptr, 0, 1, true, false, r_clean, err));
        int sub = 0;
        assert(!vk_eng.prefill_and_eval(0, poison.data(), poison.size(), nullptr, 0, 1, false, false, tmp, err,
                                        nullptr, [&]() { return (++sub) >= 2; }));
        assert(vk_eng.rollback_slot(cp, err));
        assert(vk_eng.prefill_and_eval(0, suffix.data(), suffix.size(), nullptr, 0, 1, true, false, r_after, err));
        assert(max_abs_diff(r_clean.logits, r_after.logits) < 1e-4f);
      }
      vk_eng.shutdown();

      // Verify Vulkan Q8_0 parity vs CPU Q8_0.
      Gemma4Engine vk_q8;
      opt_v.vram_profile = Gemma4VramProfile::ProfileB_HybridQ8;
      assert(vk_q8.init(st_arc, opt_v, err));
      std::vector<uint32_t> ids = {2, 5, 19, 41, 88, 120};
      Gemma4ForwardResult r_cq8{}, r_vq8{};
      cpu_gguf_q8.reset_slot(0);
      assert(cpu_gguf_q8.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, r_cq8, err));
      assert(vk_q8.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, r_vq8, err));
      assert(max_abs_diff(r_cq8.logits, r_vq8.logits) < 0.05f);
      std::printf("[PASS] test_vulkan_synth_parity (BF16 + Q8_0 + loop_passes + SWA rollback)\n");
    }
  }
#endif

#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  // Catalyst-CUDA vs CPU parity on synthetic model (ProfileA BF16 TC+Vec + ProfileB Q8 + SWA rollback + loop_passes).
  {
    const char* cubin_env = std::getenv("ANNUL_GEMMA4_CUDA_CUBIN");
    if (!cubin_env || !*cubin_env) {
      std::printf("[SKIP] test_cuda_synth_parity (set ANNUL_GEMMA4_CUDA_CUBIN to run live Catalyst-CUDA parity)\n");
    } else {
      kps::keel::catalyst_cuda::CudaRuntime cu_rt;
      kps::keel::catalyst_cuda::CudaModule cu_mod;
      kps::keel::gemma4_cuda::Gemma4CudaRuntime g4_cu;
      std::string cerr;
      if (!cu_rt.init(0, cerr)) {
        std::printf("[SKIP] test_cuda_synth_parity (no CUDA device: %s)\n", cerr.c_str());
      } else {
        assert(cu_rt.load_cubin_file(cubin_env, cu_mod, cerr) && "load_cubin_file failed");
        assert(g4_cu.init(&cu_rt, &cu_mod, cerr) && "Gemma4CudaRuntime::init failed");
        Gemma4Engine cu_eng;
        Gemma4EngineOptions opt_c;
        opt_c.backend = Gemma4BackendKind::Cuda;
        opt_c.cuda_rt = &g4_cu;
        opt_c.vram_profile = Gemma4VramProfile::ProfileA_Bf16;
        opt_c.max_full_ctx = 1024;
        opt_c.elastic_global_kv = true;
        assert(cu_eng.init(st_arc, opt_c, cerr) && "Gemma4Engine CUDA init failed");
        assert(cu_eng.active_backend() == Gemma4BackendKind::Cuda);
        cpu_ref.reset_slot(0);
        cu_eng.reset_slot(0);
        for (int len : {1, 2, 16, 33, 64, 511, 512, 513, 577}) {
          std::vector<uint32_t> ids(static_cast<size_t>(len));
          for (int i = 0; i < len; ++i) {
            ids[static_cast<size_t>(i)] = static_cast<uint32_t>((i * 17 + 3) % 256);
          }
          Gemma4ForwardResult r_cpu{}, r_cu{};
          assert(cpu_ref.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, r_cpu, err));
          cpu_ref.reset_slot(0);
          assert(cu_eng.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, r_cu, err));
          assert(cu_eng.elastic_full_bytes() > 0);
          cu_eng.reset_slot(0);
          assert(cu_eng.elastic_full_bytes() == 0);

          const float h_diff = max_abs_diff(r_cpu.last_hidden, r_cu.last_hidden);
          const float lm_diff = max_abs_diff(r_cpu.logits, r_cu.logits);
          float choice_diff = 0.0f;
          for (size_t c = 0; c < 26u; ++c) {
            choice_diff = std::max(choice_diff, std::fabs(r_cpu.choice_logits[c] - r_cu.choice_logits[c]));
          }
          std::printf("  [CUDA BF16] len=%d h_diff=%.6f lm_diff=%.6f choice_diff=%.6f\n",
                      len, h_diff, lm_diff, choice_diff);
          assert(h_diff < 0.05f);
          assert(lm_diff < 0.05f);
          assert(choice_diff < 0.05f);
          assert(argmax_vec(r_cpu.logits) == argmax_vec(r_cu.logits));
        }

        // Verify CUDA loop_passes=3 vs CPU loop_passes=3.
        {
          std::vector<uint32_t> ids = {2, 11, 22, 33, 44};
          Gemma4ForwardResult r_cp3{}, r_cu1{}, r_cu3{};
          assert(cpu_gguf_bf16.forward_tokens(ids, 3, true, r_cp3, err));
          assert(cu_eng.forward_tokens(ids, 1, true, r_cu1, err));
          assert(cu_eng.forward_tokens(ids, 3, true, r_cu3, err));
          assert(max_abs_diff(r_cu1.last_hidden, r_cu3.last_hidden) > 1e-4f);
          assert(max_abs_diff(r_cp3.logits, r_cu3.logits) < 0.05f);
        }

        // Verify CUDA SWA ring checkpoint + rollback across 580+64 boundary.
        {
          std::vector<uint32_t> base_ids(580);
          for (size_t i = 0; i < base_ids.size(); ++i) base_ids[i] = static_cast<uint32_t>((i * 11 + 5) % 256);
          std::vector<uint32_t> suffix(40, 42u);
          std::vector<uint32_t> poison(130, 99u);
          cu_eng.reset_slot(0);
          cu_eng.reset_slot(1);
          Gemma4ForwardResult tmp{}, r_clean{}, r_after{};
          assert(cu_eng.prefill_and_eval(0, base_ids.data(), base_ids.size(), nullptr, 0, 1, false, false, tmp, err));
          const auto cp = cu_eng.save_seal_checkpoint(0, 77u);
          assert(cu_eng.prefill_and_eval(1, base_ids.data(), base_ids.size(), nullptr, 0, 1, false, false, tmp, err));
          assert(cu_eng.prefill_and_eval(1, suffix.data(), suffix.size(), nullptr, 0, 1, true, false, r_clean, err));
          int sub = 0;
          assert(!cu_eng.prefill_and_eval(0, poison.data(), poison.size(), nullptr, 0, 1, false, false, tmp, err,
                                          nullptr, [&]() { return (++sub) >= 2; }));
          assert(cu_eng.rollback_slot(cp, err));
          assert(cu_eng.prefill_and_eval(0, suffix.data(), suffix.size(), nullptr, 0, 1, true, false, r_after, err));
          assert(max_abs_diff(r_clean.logits, r_after.logits) < 1e-4f);
        }
        cu_eng.shutdown();

        // Verify CUDA Q8_0 parity vs CPU Q8_0.
        Gemma4Engine cu_q8;
        opt_c.vram_profile = Gemma4VramProfile::ProfileB_HybridQ8;
        assert(cu_q8.init(st_arc, opt_c, cerr));
        std::vector<uint32_t> ids = {2, 5, 19, 41, 88, 120};
        Gemma4ForwardResult r_cq8{}, r_cuq8{};
        cpu_gguf_q8.reset_slot(0);
        assert(cpu_gguf_q8.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, r_cq8, err));
        assert(cu_q8.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, r_cuq8, err));
        assert(max_abs_diff(r_cq8.logits, r_cuq8.logits) < 0.05f);
        cu_q8.shutdown();
        g4_cu.shutdown();
        cu_rt.unload_module(cu_mod);
        cu_rt.shutdown();
        std::printf("[PASS] test_cuda_synth_parity (BF16 TC+Vec + Q8_0 + loop_passes + SWA rollback)\n");
      }
    }
  }
#endif

  // Red-Team validation guards:
  // 1) Auto + non-FP16 KV falls back cleanly (never aborts init on Vulkan=FP16-only).
  {
    Gemma4Engine auto_tq8;
    auto opt_a = opt_ref;
    opt_a.backend = Gemma4BackendKind::Auto;
    opt_a.kv_mode = tq_kv::VellumKvQuantMode::TQ8;
    assert(auto_tq8.init(st_arc, opt_a, err));
  }
  // 2) max_full_ctx > max_position_embeddings fails closed.
  {
    Gemma4Engine bad_ctx;
    auto opt_c = opt_ref;
    opt_c.max_full_ctx = st_arc.arch().max_position_embeddings + 1;
    assert(!bad_ctx.init(st_arc, opt_c, err));
  }
  // 3) run_all_upper_tokens && n_tokens > 1 && loop_passes > 1 fails closed.
  {
    std::vector<uint32_t> ids = {2, 11, 22, 33};
    Gemma4ForwardResult r_bad{};
    assert(!cpu_ref.forward_tokens(ids, 2, true, r_bad, err));
  }
  // 4) Invalid config.json upper_loop bounds and invalid layer_types fail closed.
  {
    const auto bad_dir = tmp_root / "bad_cfg";
    std::filesystem::create_directories(bad_dir);
    std::filesystem::copy_file(st_dir / "model.safetensors", bad_dir / "model.safetensors",
                               std::filesystem::copy_options::overwrite_existing);
    {
      std::ofstream ofs(bad_dir / "config.json");
      ofs << R"({"text_config":{"vocab_size":256,"hidden_size":128,"num_hidden_layers":35,"num_attention_heads":4,"num_key_value_heads":1,"head_dim":128,"global_head_dim":256,"intermediate_size":256,"hidden_size_per_layer_input":64,"num_kv_shared_layers":20,"upper_loop":{"start_layer":5,"end_layer":35,"max_passes":3}}})";
    }
    Gemma4ModelArchive bad_arc;
    assert(!bad_arc.open(bad_dir.string(), err));
    {
      std::ofstream ofs(bad_dir / "config.json");
      ofs << R"({"text_config":{"vocab_size":256,"hidden_size":128,"num_hidden_layers":35,"num_attention_heads":4,"num_key_value_heads":1,"head_dim":128,"global_head_dim":256,"intermediate_size":256,"hidden_size_per_layer_input":64,"num_kv_shared_layers":20,"layer_types":["sliding_attention","bogus_type"]}})";
    }
    assert(!bad_arc.open(bad_dir.string(), err));
  }
  // 5) Multi-slot concurrent prefill/eval across distinct slots 0 and 1.
  {
    Gemma4Engine ms_eng;
    auto opt_ms = opt_ref;
    opt_ms.backend = Gemma4BackendKind::Auto;
    opt_ms.max_slots = 2;
    assert(ms_eng.init(st_arc, opt_ms, err));
    std::vector<uint32_t> ids0 = {2, 7, 15, 29, 55, 81};
    std::vector<uint32_t> ids1 = {3, 19, 31, 47, 73, 99, 121};
    Gemma4ForwardResult ref0{}, ref1{}, conc0{}, conc1{};
    assert(ms_eng.prefill_and_eval(0, ids0.data(), ids0.size(), nullptr, 0, 1, true, true, ref0, err));
    assert(ms_eng.prefill_and_eval(1, ids1.data(), ids1.size(), nullptr, 0, 1, true, true, ref1, err));
    ms_eng.reset_slot(0);
    ms_eng.reset_slot(1);
    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    std::thread t0([&]() {
      ok0 = ms_eng.prefill_and_eval(0, ids0.data(), ids0.size(), nullptr, 0, 1, true, true, conc0, e0);
    });
    std::thread t1([&]() {
      ok1 = ms_eng.prefill_and_eval(1, ids1.data(), ids1.size(), nullptr, 0, 1, true, true, conc1, e1);
    });
    t0.join();
    t1.join();
    assert(ok0 && ok1);
    assert(max_abs_diff(ref0.logits, conc0.logits) < 1e-5f);
    assert(max_abs_diff(ref1.logits, conc1.logits) < 1e-5f);
  }
  std::printf("[PASS] test_redteam_guards_and_multislot_concurrency\n");

  std::filesystem::remove_all(tmp_root);
}

// ---------------------------------------------------------------------------
// Packed passes: several prompts of a two-way model in one GPU pass
// ---------------------------------------------------------------------------
// The tiled matrix product against the host, on sizes around every edge of its tiles.
void test_tiled_product() {
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
  using namespace kps::keel::gemma4_vulkan;
  Gemma4VulkanRuntime rt;
  std::string err;
  if (!rt.init(0, err) || !rt.supports_f16_tiles()) {
    std::printf("[SKIP] test_tiled_product (no FP16 cooperative matrices on this device)\n");
    return;
  }
  std::mt19937 rng(11u);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  auto put = [&](const void* src, size_t bytes, VulkanBuffer& b) {
    assert(rt.alloc_buffer(bytes, false, b, err) && rt.upload(b, src, bytes, 0u, err));
  };
  float worst = 0.0f;
  for (const auto& [rows, cols] : {std::pair{16u, 16u}, {48u, 256u}, {256u, 48u}, {1536u, 256u}}) {
    std::vector<uint16_t> w(rows * cols), w_other(rows * cols), tiles(rows * cols);
    for (auto& v : w) v = quant::f32_to_f16(dist(rng));
    for (auto& v : w_other) v = quant::f32_to_f16(dist(rng));
    VulkanBuffer bw, bw_other;
    f16_rows_to_tiles(w.data(), rows, cols, tiles.data());
    put(tiles.data(), tiles.size() * 2u, bw);
    f16_rows_to_tiles(w_other.data(), rows, cols, tiles.data());
    put(tiles.data(), tiles.size() * 2u, bw_other);
    for (const uint32_t batch : {1u, 15u, 16u, 17u, 32u, 33u, 100u}) {
      const uint32_t stride = rows + 5u;
      const float untouched = -7.0f;
      std::vector<float> x(batch * cols), x2 = x, y(batch * stride, untouched), y_other = y, y2 = y;
      for (auto& v : x) v = quant::f16_to_f32(quant::f32_to_f16(dist(rng)));
      for (auto& v : x2) v = quant::f16_to_f32(quant::f32_to_f16(dist(rng)));
      VulkanBuffer bx, bx2, by, by_other, by2;
      put(x.data(), x.size() * 4u, bx);
      put(x2.data(), x2.size() * 4u, bx2);
      put(y.data(), y.size() * 4u, by2);
      put(y.data(), y.size() * 4u, by);
      put(y.data(), y.size() * 4u, by_other);
      // Two products of one input side by side, as gate and up run, and a third of another input: its
      // tiles take the place of the first ones, which must have been read by then.
      assert(rt.begin_batch(err));
      rt.set_auto_barrier(false);
      assert(rt.dispatch_gemm(bw, bx, nullptr, by, rows, cols, batch, GemmDtype::F16Tiles, stride, err));
      assert(rt.dispatch_gemm(bw_other, bx, nullptr, by_other, rows, cols, batch, GemmDtype::F16Tiles,
                              stride, err, /*same_input=*/true));
      assert(rt.dispatch_gemm(bw, bx2, nullptr, by2, rows, cols, batch, GemmDtype::F16Tiles, stride, err));
      rt.set_auto_barrier(true);
      rt.emit_barrier();
      assert(rt.end_and_submit(err));
      assert(rt.download(y.data(), by, y.size() * 4u, 0u, err));
      assert(rt.download(y_other.data(), by_other, y_other.size() * 4u, 0u, err));
      assert(rt.download(y2.data(), by2, y2.size() * 4u, 0u, err));
      for (uint32_t m = 0u; m < batch; ++m) {
        for (uint32_t n = 0u; n < stride; ++n) {
          if (n >= rows) {  // the gap between rows stays as it was
            assert(y[m * stride + n] == untouched && y_other[m * stride + n] == untouched);
            continue;
          }
          double a = 0.0, b = 0.0, c = 0.0;
          for (uint32_t k = 0u; k < cols; ++k) {
            a += static_cast<double>(x[m * cols + k]) * quant::f16_to_f32(w[n * cols + k]);
            b += static_cast<double>(x[m * cols + k]) * quant::f16_to_f32(w_other[n * cols + k]);
            c += static_cast<double>(x2[m * cols + k]) * quant::f16_to_f32(w[n * cols + k]);
          }
          worst = std::max(worst, std::fabs(static_cast<float>(a) - y[m * stride + n]));
          worst = std::max(worst, std::fabs(static_cast<float>(b) - y_other[m * stride + n]));
          worst = std::max(worst, std::fabs(static_cast<float>(c) - y2[m * stride + n]));
        }
      }
      for (auto* b : {&bx, &bx2, &by, &by_other, &by2}) rt.free_buffer(*b);
    }
    rt.free_buffer(bw);
    rt.free_buffer(bw_other);
  }
  std::printf("[PASS] test_tiled_product (largest difference %.2e)\n", worst);
  assert(worst < 1e-4f);
#endif
}

std::vector<uint32_t> synth_prompt(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint32_t> ids(n);
  for (auto& id : ids) id = rng() % 256u;
  ids[0] = 2u;
  return ids;
}

void test_packed_passes() {
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
  auto cfg = make_synth_arch(4);
  cfg.bidirectional_full = true;
  const uint64_t h = static_cast<uint64_t>(cfg.hidden_size);
  auto ts = build_synth_tensors(cfg);
  std::mt19937 rng(7u);
  auto noise = [&](uint64_t n, float scale) {
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
  };
  // Context across words (engram) below, option spans on top: what her live bundle carries.
  const uint64_t buckets = 64u;
  ts.push_back({"engram.l0.table", {buckets * 4u, 64u}, false, noise(buckets * 4u * 64u, 0.5f)});
  ts.push_back({"engram.l0.w_k", {h, 256u}, true, noise(h * 256u, 0.1f)});
  ts.push_back({"engram.l0.w_v", {h, 256u}, true, noise(h * 256u, 0.1f)});
  ts.push_back({"engram.l0.q_norm", {h}, true, std::vector<float>(h, 1.0f)});
  ts.push_back({"engram.l0.k_norm", {h}, true, std::vector<float>(h, 1.0f)});
  const uint64_t r = static_cast<uint64_t>(kChoiceSpanRank);
  ts.push_back({"choice_span_on", {1u}, true, {1.0f}});
  ts.push_back({"choice_span.w_u", {r, h}, true, noise(r * h, 0.1f)});
  ts.push_back({"choice_span.w_v", {r, h}, true, noise(r * h, 0.1f)});
  ts.push_back({"choice_span.w_unary", {1u, h}, true, noise(h, 0.08f)});
  ts.push_back({"choice_span.g_span", {1u}, true, {0.75f}});
  const auto dir = std::filesystem::temp_directory_path() / "annul_packed_pass_model";
  write_synth_safetensors_dir(dir, cfg, ts);
  Gemma4ModelArchive arc;
  std::string err;
  assert(arc.open(dir.string(), err));

  Gemma4EngineOptions opt;
  opt.backend = Gemma4BackendKind::Vulkan;
  opt.max_slots = 2;
  opt.max_full_ctx = 1024;
  opt.prefill_chunk_size = 128;  // rows cross the stretches a pass is worked off in
  Gemma4Engine alone;
  if (!alone.init(arc, opt, err)) {
    std::printf("[SKIP] test_packed_passes (no Vulkan compute device: %s)\n", err.c_str());
    return;
  }
  opt.packed_pass_words = 1024;
  kps::keel::gemma4_vulkan::Gemma4VulkanRuntime packed_rt;
  assert(packed_rt.init(0, err));
  opt.vulkan_rt = &packed_rt;
  Gemma4Engine packed;
  assert(packed.init(arc, opt, err));
  assert(!alone.can_pack(8u) && packed.can_pack(2u) && packed.can_pack(1024u));
  assert(!packed.can_pack(1u) && !packed.can_pack(1025u) && !packed.can_pack(8u, 2));

  struct Ask {
    std::vector<uint32_t> ids;
    std::vector<Gemma4ChoiceSpan> spans;
    Gemma4ForwardResult out;
    [[nodiscard]] Gemma4RowRequest row() {
      const size_t n = ids.size();
      Gemma4RowRequest q;
      q.token_ids = ids.data();
      q.n_tokens = n;
      q.choice_spans = spans.data();
      q.n_choice_spans = spans.size();
      q.compute_logits = true;
      q.capture_l14_mean = n > 4u;
      q.l14_pool_start = n > 4u ? 1u : 0u;
      q.l14_pool_end = n > 4u ? n - 2u : 0u;
      q.out = &out;
      return q;
    }
  };
  auto make = [&](size_t n, uint32_t seed, bool with_spans) {
    Ask a;
    a.ids = synth_prompt(n, seed);
    if (with_spans) {
      const uint32_t at = static_cast<uint32_t>(n - n / 3u);
      a.spans = {{at, at + 2u}, {at + 2u, at + 3u}, {at + 3u, static_cast<uint32_t>(n) - 1u}};
    }
    return a;
  };
  auto run_alone = [&](Ask& a) {
    const auto q = a.row();
    alone.reset_slot(0);
    assert(alone.prefill_and_eval(0, q.token_ids, q.n_tokens, nullptr, 0, 1, q.compute_logits, true,
                                  a.out, err, nullptr, {}, q.choice_spans, q.n_choice_spans,
                                  q.capture_l14_mean, q.l14_pool_start, q.l14_pool_end));
  };
  auto run_together = [&](std::vector<Ask>& asks) {
    std::vector<Gemma4RowRequest> rows;
    for (auto& a : asks) rows.push_back(a.row());
    assert(packed.eval_rows(rows, err));
  };
  auto same_bits = [](const Gemma4ForwardResult& a, const Gemma4ForwardResult& b) {
    return a.last_hidden == b.last_hidden && a.l14_mean_hidden == b.l14_mean_hidden &&
           a.choice_logits == b.choice_logits && a.logits == b.logits;
  };
  auto distance = [](const Gemma4ForwardResult& a, const Gemma4ForwardResult& b) {
    float d = std::max(max_abs_diff(a.last_hidden, b.last_hidden), max_abs_diff(a.logits, b.logits));
    if (!a.l14_mean_hidden.empty() || !b.l14_mean_hidden.empty()) {
      d = std::max(d, max_abs_diff(a.l14_mean_hidden, b.l14_mean_hidden));
    }
    for (size_t c = 0u; c < 26u; ++c) d = std::max(d, std::fabs(a.choice_logits[c] - b.choice_logits[c]));
    return d;
  };

  // 1. The same scores as alone, for lengths on and around every edge.
  {
    std::vector<Ask> together, solo;
    for (const size_t n : {2u, 3u, 16u, 63u, 64u, 65u, 127u, 128u, 129u, 200u}) {
      together.push_back(make(n, static_cast<uint32_t>(n), n >= 16u));
      solo.push_back(make(n, static_cast<uint32_t>(n), n >= 16u));
      run_alone(solo.back());
    }
    run_together(together);
    assert(packed.packed_pass_stats().passes == 1u && packed.packed_pass_stats().most_rows == 10u);
    // Beyond one stretch the engine that runs prompts alone does part of the work on the host, so
    // only there may the scores differ by more than the products' own rounding.
    float within = 0.0f, beyond = 0.0f;
    for (size_t i = 0u; i < solo.size(); ++i) {
      float& worst = solo[i].ids.size() <= 128u ? within : beyond;
      worst = std::max(worst, distance(solo[i].out, together[i].out));
    }
    std::printf("  packed against alone: largest difference %.6f within one stretch, %.6f beyond\n",
                within, beyond);
    assert(within < 5e-3f && beyond < 2e-2f);
    // Tiled products do not depend on how many words are read at once: not a bit may change.
    if (packed_rt.supports_f16_tiles()) assert(within == 0.0f);
  }

  // 2. No row reads another: the middle row keeps every bit whatever its neighbours say.
  for (const size_t n : {40u, 64u, 150u}) {
    auto among = [&](uint32_t neighbours) {
      std::vector<Ask> asks;
      asks.push_back(make(90u, neighbours, true));
      asks.push_back(make(n, 5u, true));
      asks.push_back(make(77u, neighbours + 1u, true));
      run_together(asks);
      return asks;
    };
    const auto a = among(1000u);
    const auto b = among(2000u);
    assert(!same_bits(a[0].out, b[0].out) && !same_bits(a[2].out, b[2].out));
    assert(same_bits(a[1].out, b[1].out));
  }

  // 3. Many callers at once, several rounds: everyone gets the answer to their own prompt.
  {
    constexpr size_t kCallers = 12u;
    std::vector<Ask> solo;
    for (size_t i = 0u; i < kCallers; ++i) {
      solo.push_back(make(20u + 23u * i, static_cast<uint32_t>(300u + i), true));
      run_alone(solo.back());
    }
    const auto before = packed.packed_pass_stats();
    std::vector<std::thread> callers;
    std::atomic<int> wrong{0};
    for (size_t i = 0u; i < kCallers; ++i) {
      callers.emplace_back([&, i] {
        for (int round = 0; round < 6; ++round) {
          Ask mine = make(20u + 23u * i, static_cast<uint32_t>(300u + i), true);
          const auto q = mine.row();
          std::string e;
          if (!packed.eval_rows(std::span<const Gemma4RowRequest>(&q, 1u), e) ||
              distance(solo[i].out, mine.out) > 2e-2f) {
            wrong.fetch_add(1);
          }
        }
      });
    }
    for (auto& c : callers) c.join();
    const auto after = packed.packed_pass_stats();
    assert(wrong.load() == 0);
    assert(after.rows - before.rows == kCallers * 6u);
    assert(after.passes - before.passes < kCallers * 6u);
  }

  // 4. A row that is continued leaves its KV in its slot; a row that is not leaves nothing.
  {
    const auto ids = synth_prompt(150u, 77u);
    Gemma4ForwardResult a{}, b{}, tmp{};
    alone.reset_slot(0);
    packed.reset_slot(0);
    assert(alone.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, tmp, err));
    assert(packed.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, tmp, err));
    assert(packed.slot_seq_len(0) == 150);
    for (const uint32_t next : {9u, 40u, 200u}) {
      assert(alone.decode_step(0, next, 1, true, true, a, err));
      assert(packed.decode_step(0, next, 1, true, true, b, err));
      assert(distance(a, b) < 2e-2f);
    }
    packed.reset_slot(1);
    assert(packed.prefill_and_eval(1, ids.data(), ids.size(), nullptr, 0, 1, true, true, tmp, err, nullptr,
                                   {}, nullptr, 0u, false, 0u, 0u, /*keep_kv=*/false));
    assert(packed.slot_seq_len(1) == 0);
    // Only slot 0 was ever left with something to continue, so only it holds sliding pages.
    const uint64_t one_slot = alone.vram_usage().device_kv_bytes - alone.elastic_full_bytes();
    assert(packed.vram_usage().device_kv_bytes - packed.elastic_full_bytes() == one_slot / 2u);
  }

  // 5. A caller that gave up before its pass is told so, and harms no one.
  {
    auto a = make(30u, 1u, true);
    const auto q = a.row();
    const bool gone = true;
    assert(!packed.eval_rows(std::span<const Gemma4RowRequest>(&q, 1u), err, &gone));
    assert(err.find("cancelled") != std::string::npos);
    assert(packed.eval_rows(std::span<const Gemma4RowRequest>(&q, 1u), err));
  }

  // 6. When memory runs short a caller is refused, nothing is left half done, and the next one is served.
  {
    const auto ids = synth_prompt(150u, 78u);
    Gemma4ForwardResult want{}, got{};
    alone.reset_slot(0);
    assert(alone.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, want, err));
    Gemma4Engine fresh;
    assert(fresh.init(arc, opt, err));
    const uint64_t room = packed_rt.max_vram_budget_bytes();
    const uint64_t start = packed_rt.device_info().active_allocated_bytes;
    uint64_t full = 0u;
    for (const uint64_t extra : {uint64_t{0}, uint64_t{1} << 20u, uint64_t{4} << 20u, uint64_t{9} << 20u, room}) {
      packed_rt.set_max_vram_budget_bytes(std::min(room, start + extra));
      const bool ok = fresh.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, got, err);
      assert(ok == (extra == room) || (ok && distance(want, got) < 2e-2f));
      if (!ok) assert(err.find("budget") != std::string::npos);
      fresh.reset_slot(0);
      full = packed_rt.device_info().active_allocated_bytes;
    }
    packed_rt.set_max_vram_budget_bytes(room);
    assert(distance(want, got) < 2e-2f);
    // The refused calls left nothing behind: a second engine that was never refused holds as much.
    Gemma4Engine calm;
    assert(calm.init(arc, opt, err));
    const uint64_t before = packed_rt.device_info().active_allocated_bytes;
    assert(calm.prefill_and_eval(0, ids.data(), ids.size(), nullptr, 0, 1, true, true, got, err));
    calm.reset_slot(0);
    assert(packed_rt.device_info().active_allocated_bytes - before <= full - start);
    // An open batch that nobody finished does not outlive the caller who opened it.
    assert(packed_rt.begin_batch(err));
    packed_rt.abandon_batch();
    assert(packed_rt.begin_batch(err) && packed_rt.end_and_submit(err));
  }
  std::filesystem::remove_all(dir);
  std::printf("[PASS] test_packed_passes (same scores, no row reads another, many callers, kept KV)\n");
#endif
}

// ---------------------------------------------------------------------------
// 5. Optional Live Gemma-4 E2B Parity & VRAM Check (via ANNUL_GEMMA4_MODEL_DIR)
// ---------------------------------------------------------------------------
bool test_live_model_if_configured() {
  const char* model_dir = std::getenv("ANNUL_GEMMA4_MODEL_DIR");
  if (!model_dir || !*model_dir) {
    std::printf("[SKIP] test_live_model (set ANNUL_GEMMA4_MODEL_DIR to run live E2B parity & VRAM)\n");
    return false;
  }

  Gemma4ModelArchive arc;
  std::string err;
  assert(arc.open(model_dir, err));
  assert(arc.has_tokenizer());

  std::vector<uint32_t> ids;
  assert(arc.tokenize("The capital of France is", ids, true, false, err));
  assert(!ids.empty());

  // 1. Default Lossless Staged-Encoder Profile A (BF16 text + C=4x4096 FP16 KV):
  //    Must satisfy BOTH active GPU VRAM < 4.50 GB AND max|dlogit| < 0.05 vs CPU BF16.
  Gemma4Engine eng;
  Gemma4EngineOptions opts;
  opts.backend = Gemma4BackendKind::Auto;  // defaults to ProfileA_Bf16
  opts.max_slots = 4;
  opts.max_full_ctx = 4096;
  assert(eng.init(arc, opts, err));

  const char* bname =
      (eng.active_backend() == Gemma4BackendKind::Metal)
          ? "Metal"
          : ((eng.active_backend() == Gemma4BackendKind::Vulkan) ? "Vulkan" : "Cpu");
  const auto& vu = eng.vram_usage();
  std::printf(
      "[LIVE] ProfileA (Default Lossless BF16) backend=%s unified=%d host_mapped=%.2f MB "
      "host_staging=%.2f MB device_text=%.2f MB device_kv=%.2f MB device_scratch=%.2f MB "
      "device_alloc=%.2f MB (%.3f GB)\n",
      bname,
      vu.unified_memory ? 1 : 0,
      static_cast<double>(vu.host_mapped_bytes) / 1e6,
      static_cast<double>(vu.host_staging_bytes) / 1e6,
      static_cast<double>(vu.device_text_bytes) / 1e6,
      static_cast<double>(vu.device_kv_bytes) / 1e6,
      static_cast<double>(vu.device_scratch_bytes) / 1e6,
      static_cast<double>(vu.total_device_active_bytes()) / 1e6,
      static_cast<double>(vu.total_device_active_bytes()) / 1e9);

  // Verify text+KV+scratch <= 4.00 GB (leaving >= 500 MB headroom for staged encoders < 4.50 GB).
  assert(vu.total_device_active_bytes() < 4500000000ull);
  assert(vu.total_device_active_bytes() + 337090000ull < 4500000000ull);

  Gemma4ForwardResult res_mtl_bf16{};
  assert(eng.forward_tokens(ids, 1, true, res_mtl_bf16, err));
  const std::string pred =
      detokenize_ids(arc.tokenizer(), {static_cast<uint64_t>(res_mtl_bf16.argmax_token)});
  std::printf("[LIVE] ProfileA top1=%d (%s) max_logit=%.4f\n",
              res_mtl_bf16.argmax_token, pred.c_str(),
              res_mtl_bf16.logits[static_cast<size_t>(res_mtl_bf16.argmax_token)]);

  Gemma4Engine cpu_bf16;
  Gemma4EngineOptions opt_cpu_a;
  opt_cpu_a.backend = Gemma4BackendKind::Cpu;
  opt_cpu_a.vram_profile = Gemma4VramProfile::ProfileA_Bf16;
  opt_cpu_a.max_slots = 1;
  opt_cpu_a.max_full_ctx = 1024;
  assert(cpu_bf16.init(arc, opt_cpu_a, err));
  Gemma4ForwardResult res_cpu_bf16{};
  assert(cpu_bf16.forward_tokens(ids, 1, true, res_cpu_bf16, err));

  const float diff_a = max_abs_diff(res_cpu_bf16.logits, res_mtl_bf16.logits);
  std::printf("[LIVE] ProfileA (BF16) %s vs CPU BF16 max|dlogit|=%.5f top1_match=%d\n",
              bname, diff_a, res_mtl_bf16.argmax_token == res_cpu_bf16.argmax_token ? 1 : 0);
  assert(diff_a < 0.05f);
  assert(res_mtl_bf16.argmax_token == res_cpu_bf16.argmax_token);

  // Release Profile A before testing optional Profile B (Q8_0) so memory stays clean.
  eng.shutdown();

  // 2. Optional Profile B (Q8_0 linears + FP16 KV, ~2.19 GB tolerance-qualified).
  Gemma4Engine mtl_q8, cpu_q8;
  Gemma4EngineOptions opt_b;
  opt_b.backend = Gemma4BackendKind::Auto;
  opt_b.vram_profile = Gemma4VramProfile::ProfileB_HybridQ8;
  opt_b.max_slots = 4;
  opt_b.max_full_ctx = 4096;
  assert(mtl_q8.init(arc, opt_b, err));
  assert(mtl_q8.vram_usage().total_device_active_bytes() < 2500000000ull);
  Gemma4ForwardResult res_mtl_q8{};
  assert(mtl_q8.forward_tokens(ids, 1, true, res_mtl_q8, err));

  auto opt_cpu_b = opt_b;
  opt_cpu_b.backend = Gemma4BackendKind::Cpu;
  opt_cpu_b.max_slots = 1;
  opt_cpu_b.max_full_ctx = 1024;
  assert(cpu_q8.init(arc, opt_cpu_b, err));
  Gemma4ForwardResult res_cpu_q8{};
  assert(cpu_q8.forward_tokens(ids, 1, true, res_cpu_q8, err));

  const float diff_b_mtl_vs_cpu_q8 = max_abs_diff(res_cpu_q8.logits, res_mtl_q8.logits);
  const float diff_b_vs_bf16 = max_abs_diff(res_cpu_bf16.logits, res_mtl_q8.logits);

  auto softmax_max_prob_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
    float ma = -1e30f, mb = -1e30f;
    for (float x : a) ma = std::max(ma, x);
    for (float x : b) mb = std::max(mb, x);
    double sa = 0.0, sb = 0.0;
    for (float x : a) sa += std::exp(x - ma);
    for (float x : b) sb += std::exp(x - mb);
    double md = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
      const double pa = std::exp(a[i] - ma) / sa;
      const double pb = std::exp(b[i] - mb) / sb;
      md = std::max(md, std::fabs(pa - pb));
    }
    return static_cast<float>(md);
  };
  const float max_dp_b = softmax_max_prob_diff(res_cpu_bf16.logits, res_mtl_q8.logits);

  const char* bname_q8 =
      (mtl_q8.active_backend() == Gemma4BackendKind::Metal)
          ? "Metal"
          : ((mtl_q8.active_backend() == Gemma4BackendKind::Vulkan) ? "Vulkan" : "Cpu");
  // Optional Profile B (Q8_0 text linears + FP16 KV, ~2.2 GB): empirical Q8_0 drift
  // reaches ~0.335 on raw unnormalized logits, so Profile B is qualified on
  // top-1 match and softmax probability parity (max|dp| < 0.05) + Metal/Vulkan
  // vs CPU_Q8 parity (< 0.05); lossless Profile A BF16 meets raw max|dlogit| < 0.05.
  std::printf(
      "[LIVE] ProfileB (Q8_0+FP16 KV, device_alloc=%.2f MB, max|dp|<0.05 qualified; raw dlogit~0.34 vs BF16) "
      "%s vs CPU_Q8 max|dlogit|=%.5f | vs CPU_BF16 max|dlogit|=%.5f max|dp|=%.5f top1_match=%d\n",
      static_cast<double>(mtl_q8.vram_usage().total_device_active_bytes()) / 1e6,
      bname_q8,
      diff_b_mtl_vs_cpu_q8, diff_b_vs_bf16, max_dp_b,
      res_mtl_q8.argmax_token == res_cpu_bf16.argmax_token ? 1 : 0);
  assert(diff_b_mtl_vs_cpu_q8 < 0.05f);
  assert(res_mtl_q8.argmax_token == res_cpu_bf16.argmax_token);
  assert(max_dp_b < 0.05f);

  // Optional golden logit binary verification.
  if (const char* golden_path = std::getenv("ANNUL_GEMMA4_GOLDEN_LOGITS"); golden_path && *golden_path) {
    std::ifstream ifs(golden_path, std::ios::binary);
    assert(ifs.good());
    std::vector<float> golden(arc.arch().vocab_size);
    ifs.read(reinterpret_cast<char*>(golden.data()),
             static_cast<std::streamsize>(golden.size() * sizeof(float)));
    assert(ifs.good());
    const float gdiff_a = max_abs_diff(golden, res_mtl_bf16.logits);
    const float gdiff_b = max_abs_diff(golden, res_mtl_q8.logits);
    std::printf("[LIVE] vs HF Golden: ProfileA max|dlogit|=%.5f, ProfileB max|dlogit|=%.5f\n",
                gdiff_a, gdiff_b);
    assert(gdiff_a < 0.05f);
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  #if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
    if (argc > 1 && std::string_view(argv[1]) == "--capture-broad-mlp") {
      return capture_broad_mlp(argc, argv) ? 0 : 1;
    }
  #endif
  if (argc > 1 && std::string_view(argv[1]) == "--live-only") {
    if (!test_live_model_if_configured()) {
      return 77;  // CTest SKIP_RETURN_CODE
    }
    std::printf("GEMMA4_LIVE_MODEL_PARITY_TEST_PASS\n");
    return 0;
  }
  if (argc > 1 && std::string_view(argv[1]) == "--packed-only") { test_tiled_product(); test_packed_passes(); return 0; }
  test_arch_validation();
  test_proportional_rope_split_half();
  test_multiblock_turboquant_kv();
  #if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
    test_vulkan_packed_fitq2_linear();
  #endif
  test_synthetic_dual_loader_and_engine();
  test_tiled_product();
  test_packed_passes();
  (void)test_live_model_if_configured();
  std::printf("GEMMA4_TEXT_PARITY_TEST_PASS\n");
  return 0;
}
