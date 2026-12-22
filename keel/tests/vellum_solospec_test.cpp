// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 unit tests (Release + ASan/UBSan) for kps::keel::solospec.

#include "kps/keel/vellum_decode_attn_moe_opt.hpp"
#include "kps/keel/vellum_solospec.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace kps::keel;
using namespace kps::keel::solospec;

struct TestRng {
  uint64_t state;
  uint64_t next_u64() noexcept {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31u);
  }
  float uniform(float lo, float hi) noexcept {
    const double u = static_cast<double>(next_u64() >> 11u) / static_cast<double>(1ull << 53u);
    return static_cast<float>(static_cast<double>(lo) + u * static_cast<double>(hi - lo));
  }
};

// Minimal synthetic Safetensors encoder for deterministic unit tests.
struct SyntheticSafetensorsBuilder {
  struct Entry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
  };
  std::vector<Entry> entries;
  std::vector<std::pair<std::string, std::string>> metadata;

  void add_f32(std::string name, std::vector<int64_t> shape, const std::vector<float>& vals) {
    std::vector<uint8_t> b(vals.size() * sizeof(float));
    std::memcpy(b.data(), vals.data(), b.size());
    entries.push_back({std::move(name), "F32", std::move(shape), std::move(b)});
  }

  void add_f16(std::string name, std::vector<int64_t> shape, const std::vector<float>& vals) {
    std::vector<uint8_t> b(vals.size() * 2u);
    for (size_t i = 0; i < vals.size(); ++i) {
      quant::store_le16(b.data() + 2u * i, quant::f32_to_f16(vals[i]));
    }
    entries.push_back({std::move(name), "F16", std::move(shape), std::move(b)});
  }

  void add_bf16(std::string name, std::vector<int64_t> shape, const std::vector<float>& vals) {
    std::vector<uint8_t> b(vals.size() * 2u);
    for (size_t i = 0; i < vals.size(); ++i) {
      quant::store_le16(b.data() + 2u * i, quant::f32_to_bf16(vals[i]));
    }
    entries.push_back({std::move(name), "BF16", std::move(shape), std::move(b)});
  }

  void add_i8(std::string name, std::vector<int64_t> shape, const std::vector<int8_t>& vals) {
    std::vector<uint8_t> b(vals.size());
    std::memcpy(b.data(), vals.data(), b.size());
    entries.push_back({std::move(name), "I8", std::move(shape), std::move(b)});
  }

  void add_q8_0(std::string name, int32_t rows, int32_t cols, const std::vector<float>& vals) {
    std::vector<uint8_t> b;
    const bool ok = encode_matrix_q8_0(vals.data(), rows, cols, b);
    assert(ok);
    entries.push_back({std::move(name), "Q8_0", {rows, cols}, std::move(b)});
  }

  std::vector<uint8_t> build() const {
    std::ostringstream hdr;
    hdr << "{";
    bool first = true;
    if (!metadata.empty()) {
      hdr << "\"__metadata__\":{";
      for (size_t i = 0; i < metadata.size(); ++i) {
        if (i > 0) hdr << ",";
        hdr << "\"" << metadata[i].first << "\":\"" << metadata[i].second << "\"";
      }
      hdr << "}";
      first = false;
    }

    size_t offset = 0;
    for (const auto& e : entries) {
      if (!first) hdr << ",";
      first = false;
      const size_t end_off = offset + e.bytes.size();
      hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
      for (size_t i = 0; i < e.shape.size(); ++i) {
        if (i > 0) hdr << ",";
        hdr << e.shape[i];
      }
      hdr << "],\"data_offsets\":[" << offset << "," << end_off << "]}";
      offset = end_off;
    }
    hdr << "}";

    const std::string hdr_str = hdr.str();
    const uint64_t hlen = hdr_str.size();
    std::vector<uint8_t> out(8u + hdr_str.size() + offset);
    std::memcpy(out.data(), &hlen, sizeof(uint64_t));
    std::memcpy(out.data() + 8u, hdr_str.data(), hdr_str.size());
    size_t pos = 8u + hdr_str.size();
    for (const auto& e : entries) {
      if (!e.bytes.empty()) {
        std::memcpy(out.data() + pos, e.bytes.data(), e.bytes.size());
        pos += e.bytes.size();
      }
    }
    return out;
  }
};

// Minimal synthetic GGUF v3 encoder for LoRA sidecar unit tests.
struct SyntheticLoraGgufBuilder {
  struct Kv {
    std::string key;
    std::vector<uint8_t> encoded;
  };
  struct Tensor {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t raw_type;
    std::vector<uint8_t> payload;
  };
  std::vector<Kv> kvs;
  std::vector<Tensor> tensors;

  template <class T>
  static void push_le(std::vector<uint8_t>& buf, T v) {
    const size_t at = buf.size();
    buf.resize(at + sizeof(T));
    std::memcpy(buf.data() + at, &v, sizeof(T));
  }

  static void push_str(std::vector<uint8_t>& buf, std::string_view s) {
    push_le<uint64_t>(buf, static_cast<uint64_t>(s.size()));
    buf.insert(buf.end(), s.begin(), s.end());
  }

  void add_f32_kv(std::string key, float v) {
    std::vector<uint8_t> b;
    push_le<uint32_t>(b, static_cast<uint32_t>(GgufValueType::Float32));
    push_le<float>(b, v);
    kvs.push_back({std::move(key), std::move(b)});
  }

  void add_u32_kv(std::string key, uint32_t v) {
    std::vector<uint8_t> b;
    push_le<uint32_t>(b, static_cast<uint32_t>(GgufValueType::Uint32));
    push_le<uint32_t>(b, v);
    kvs.push_back({std::move(key), std::move(b)});
  }

  void add_bool_kv(std::string key, bool v) {
    std::vector<uint8_t> b;
    push_le<uint32_t>(b, static_cast<uint32_t>(GgufValueType::Bool));
    push_le<uint8_t>(b, v ? 1u : 0u);
    kvs.push_back({std::move(key), std::move(b)});
  }

  void add_u32_array_kv(std::string key, const std::vector<uint32_t>& vals) {
    std::vector<uint8_t> b;
    push_le<uint32_t>(b, static_cast<uint32_t>(GgufValueType::Array));
    push_le<uint32_t>(b, static_cast<uint32_t>(GgufValueType::Uint32));
    push_le<uint64_t>(b, static_cast<uint64_t>(vals.size()));
    for (uint32_t v : vals) push_le<uint32_t>(b, v);
    kvs.push_back({std::move(key), std::move(b)});
  }

  void add_f32_tensor(std::string name, uint64_t ne0, uint64_t ne1, const std::vector<float>& vals) {
    assert(vals.size() == static_cast<size_t>(ne0 * ne1));
    std::vector<uint8_t> p(vals.size() * sizeof(float));
    std::memcpy(p.data(), vals.data(), p.size());
    tensors.push_back({std::move(name), {ne0, ne1}, static_cast<uint32_t>(VellumQuantFormat::F32), std::move(p)});
  }

  void add_f32_1d_tensor(std::string name, uint64_t ne0, const std::vector<float>& vals) {
    assert(vals.size() == ne0);
    std::vector<uint8_t> p(vals.size() * sizeof(float));
    std::memcpy(p.data(), vals.data(), p.size());
    tensors.push_back({std::move(name), {ne0}, static_cast<uint32_t>(VellumQuantFormat::F32), std::move(p)});
  }

  void add_q8_0_tensor(std::string name, int32_t rows, int32_t cols, const std::vector<float>& vals) {
    std::vector<uint8_t> p;
    const bool ok = encode_matrix_q8_0(vals.data(), rows, cols, p);
    assert(ok);
    tensors.push_back({std::move(name),
                       {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)},
                       static_cast<uint32_t>(VellumQuantFormat::Q8_0),
                       std::move(p)});
  }

  std::vector<uint8_t> build() const {
    constexpr uint32_t kAlign = 32;
    auto align_up = [](size_t v) { return (v + kAlign - 1u) & ~size_t(kAlign - 1u); };

    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_le<uint32_t>(out, 3u);
    push_le<uint64_t>(out, static_cast<uint64_t>(tensors.size()));
    push_le<uint64_t>(out, static_cast<uint64_t>(kvs.size()));

    for (const auto& kv : kvs) {
      push_str(out, kv.key);
      out.insert(out.end(), kv.encoded.begin(), kv.encoded.end());
    }

    std::vector<size_t> rel_offsets(tensors.size(), 0);
    size_t rel = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
      rel_offsets[i] = rel;
      rel = align_up(rel + tensors[i].payload.size());
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
      const auto& t = tensors[i];
      push_str(out, t.name);
      push_le<uint32_t>(out, static_cast<uint32_t>(t.ne.size()));
      for (uint64_t d : t.ne) push_le<uint64_t>(out, d);
      push_le<uint32_t>(out, t.raw_type);
      push_le<uint64_t>(out, static_cast<uint64_t>(rel_offsets[i]));
    }

    const size_t data_off = align_up(out.size());
    out.resize(data_off + rel, 0u);
    for (size_t i = 0; i < tensors.size(); ++i) {
      std::memcpy(
          out.data() + data_off + rel_offsets[i],
          tensors[i].payload.data(),
          tensors[i].payload.size());
    }
    return out;
  }
};

// ---------------------------------------------------------------------------
// Test 1: Config JSON + BidirRelBiasMode + PEFT Adapter Config
// ---------------------------------------------------------------------------
void test_configs_and_json() {
  SoloSpecConfig cfg{};
  assert(cfg.valid());
  assert(cfg.block_size == 16);
  assert(cfg.verify_nodes == 16);
  assert(cfg.carry_top_k == 8);
  assert(cfg.draft_shared_experts == 8);
  assert(std::fabs(cfg.draft_shared_eta - 0.8f) < 1e-6f);
  assert(cfg.draft_single_loop);
  assert(cfg.bidir_rel_bias_mode == BidirRelBiasMode::Zero);
  assert(cfg.litetree_top_k == 20);
  assert(std::fabs(cfg.hedge_weight - 0.5f) < 1e-6f);

  const std::string ss_json = R"({
    "block_size": 12,
    "verify_nodes": 10,
    "mask_token_id": 199999,
    "carry_top_k": 6,
    "draft_shared_experts": 12,
    "draft_shared_eta": 0.75,
    "draft_single_loop": false,
    "bidir_rel_bias_mode": "abs_dist",
    "litetree_top_k": 16,
    "hedge_weight": 0.35,
    "depth_weights": [0, 10, 8, 7, 6, 5, 4, 3, 2, 2, 1, 1]
  })";
  // Tail-fusion parser regressions: positive paired file and legacy defaults.
  {
    std::string tf_err;
    SoloSpecConfig tf{};
    assert(parse_solospec_config_json(R"({"tail_fusion": true, "tap_layers": [0, 3, 5], "fusion_dim": 16, "fusion_eps": 0.001})", tf, tf_err));
    assert(tf.tail_fusion);
    assert(tf.tap_layers.size() == 3u);
    assert(tf.tap_layers[0] == 0 && tf.tap_layers[1] == 3 && tf.tap_layers[2] == 5);
    assert(tf.fusion_dim == 16);
    assert(std::fabs(tf.fusion_eps - 0.001f) < 1e-6f);
    assert(tf.valid());
    assert(tf.validate_tap_layers(48, tf_err));
    // Omitted tail-fusion fields preserve legacy defaults.
    SoloSpecConfig legacy{};
    assert(parse_solospec_config_json(R"({})", legacy, tf_err));
    assert(!legacy.tail_fusion);
    assert(legacy.tap_layers.empty());
    assert(legacy.fusion_dim == 0);
    assert(std::fabs(legacy.fusion_eps - 1e-5f) < 1e-9f);
    assert(legacy.valid());
    // Wrong types must fail cleanly.
    auto reject = [](std::string_view text) {
      SoloSpecConfig bad{};
      std::string why;
      assert(!parse_solospec_config_json(text, bad, why));
      assert(!why.empty());
    };
    reject(R"({"tail_fusion": "true"})");
    reject(R"({"tap_layers": "0,3,5"})");
    reject(R"({"fusion_dim": "16"})");
    reject(R"({"fusion_eps": "0.001"})");
    // Invalid tap_layers: negative, fractional, duplicate, unordered.
    reject(R"({"tap_layers": [-1, 0, 5]})");
    reject(R"({"tap_layers": [0, 1.5, 5]})");
    reject(R"({"tap_layers": [0, 3, 3]})");
    reject(R"({"tap_layers": [0, 5, 3]})");
    // Fusion enabled with no taps must fail; invalid dimension/epsilon must fail.
    reject(R"({"tail_fusion": true, "tap_layers": []})");
    reject(R"({"tail_fusion": true, "fusion_dim": -1})");
    reject(R"({"fusion_dim": -1})");
    reject(R"({"fusion_dim": 1.5})");
    reject(R"({"fusion_eps": 0.0})");
    reject(R"({"fusion_eps": -1e-5})");
    reject(R"({"tap_layers":[9223372036854775808]})");
    reject(R"({"fusion_eps":1e120})");
  }
  std::string err;
  assert(parse_solospec_config_json(ss_json, cfg, err));
  assert(cfg.block_size == 12);
  assert(cfg.verify_nodes == 10);
  assert(cfg.mask_token_id == 199999);
  assert(cfg.carry_top_k == 6);
  assert(cfg.draft_shared_experts == 12);
  assert(std::fabs(cfg.draft_shared_eta - 0.75f) < 1e-6f);
  assert(!cfg.draft_single_loop);
  assert(cfg.bidir_rel_bias_mode == BidirRelBiasMode::AbsDist);
  assert(cfg.litetree_top_k == 16);
  assert(std::fabs(cfg.hedge_weight - 0.35f) < 1e-6f);
  assert(cfg.depth_weights.size() == 12u);
  assert(cfg.draft_layer_ids.empty());  // backwards-compatible default when omitted

  // Parse explicit 24-layer strided draft_layer_ids and validate against num_layers=48.
  {
    const std::string stride_json = R"({
      "block_size": 6,
      "verify_nodes": 4,
      "draft_layer_ids": [0, 3, 5, 6, 9, 11, 12, 15, 17, 18, 21, 23, 24, 27, 29, 30, 33, 35, 36, 39, 41, 42, 45, 47]
    })";
    SoloSpecConfig stride_cfg{};
    assert(parse_solospec_config_json(stride_json, stride_cfg, err));
    assert(stride_cfg.draft_layer_ids.size() == 24u);
    assert(stride_cfg.draft_layer_ids.front() == 0);
    assert(stride_cfg.draft_layer_ids.back() == 47);
    assert(stride_cfg.validate_draft_layer_ids(48, err));
    assert(!stride_cfg.validate_draft_layer_ids(47, err));

    // Null or empty draft_layer_ids stays backwards-compatible (all layers).
    SoloSpecConfig null_cfg{};
    assert(parse_solospec_config_json(R"({"draft_layer_ids": null})", null_cfg, err));
    assert(null_cfg.draft_layer_ids.empty());
    assert(null_cfg.validate_draft_layer_ids(48, err));

    SoloSpecConfig empty_cfg{};
    assert(parse_solospec_config_json(R"({"draft_layer_ids": []})", empty_cfg, err));
    assert(empty_cfg.draft_layer_ids.empty());

    // Non-increasing, duplicate, negative, or non-array draft_layer_ids must fail cleanly.
    SoloSpecConfig bad_dl{};
    assert(!parse_solospec_config_json(R"({"draft_layer_ids": [0, 5, 5, 11]})", bad_dl, err));
    assert(!parse_solospec_config_json(R"({"draft_layer_ids": [0, 6, 3]})", bad_dl, err));
    assert(!parse_solospec_config_json(R"({"draft_layer_ids": [-1, 0, 5]})", bad_dl, err));
    assert(!parse_solospec_config_json(R"({"draft_layer_ids": [0, 1.5, 5]})", bad_dl, err));
    assert(!parse_solospec_config_json(R"({"draft_layer_ids": "0,3,5"})", bad_dl, err));
  }

  // Bidirectional relative bias mode lookup.
  assert(compute_rel_bias_index(10, 7, 1024, BidirRelBiasMode::Zero) == 3);
  assert(compute_rel_bias_index(7, 10, 1024, BidirRelBiasMode::Zero) == -1);
  assert(compute_rel_bias_index(7, 10, 1024, BidirRelBiasMode::AbsDist) == 3);
  assert(compute_rel_bias_index(0, 5000, 1024, BidirRelBiasMode::AbsDist) == 1023);

  // Invalid config must fail cleanly.
  SoloSpecConfig bad{};
  assert(!parse_solospec_config_json(R"({"verify_nodes": 32})", bad, err));

  // PEFT adapter_config.json.
  const std::string peft_json = R"({
    "peft_type": "LORA",
    "r": 16,
    "lora_alpha": 32,
    "bias": "none",
    "target_modules": ["wq_du", "wk_dv", "wv_dv", "wo_ud", "wr_du", "gate_attn", "sink_proj"]
  })";
  PeftAdapterConfig peft{};
  assert(parse_peft_adapter_config_json(peft_json, peft, err));
  assert(peft.rank == 16);
  assert(std::fabs(peft.lora_alpha - 32.0f) < 1e-6f);
  assert(std::fabs(peft.scale() - 2.0f) < 1e-6f);
  assert(peft.target_modules.size() == 7u);

  std::cout << "PASS test_configs_and_json\n";
}

// ---------------------------------------------------------------------------
// Test 2: Safetensors + Directory + GGUF LoRA Loader, Conversion & Apply
// ---------------------------------------------------------------------------
void test_safetensors_and_gguf_lora_adapter() {
  TestRng rng{0x12345678ull};
  const int32_t M = 5;
  const int32_t in_dim = 64;
  const int32_t out_dim = 48;
  const int32_t rank = 32;  // divisible by 32 for full Q8_0 round-trip on both A and B

  std::vector<float> a_f32(static_cast<size_t>(rank * in_dim));
  std::vector<float> b_f32(static_cast<size_t>(out_dim * rank));
  for (float& v : a_f32) v = rng.uniform(-0.4f, 0.4f);
  for (float& v : b_f32) v = rng.uniform(-0.4f, 0.4f);

  // Build safetensors containing ALL 7 projection aliases (mixing TML, HF, and PEFT names),
  // plus an MLP gate_proj decoy that MUST be ignored.
  SyntheticSafetensorsBuilder st;
  st.metadata.push_back({"format", "pt"});
  st.add_f32("base_model.model.model.layers.0.self_attn.wq_du.lora_A.weight", {rank, in_dim}, a_f32);
  st.add_f32("base_model.model.model.layers.0.self_attn.wq_du.lora_B.weight", {out_dim, rank}, b_f32);
  st.add_f16("base_model.model.model.layers.0.self_attn.wk_dv.lora_A.weight", {rank, in_dim}, a_f32);
  st.add_f16("base_model.model.model.layers.0.self_attn.wk_dv.lora_B.weight", {out_dim, rank}, b_f32);
  st.add_bf16("base_model.model.model.layers.0.self_attn.wv_dv.lora_A.weight", {rank, in_dim}, a_f32);
  st.add_bf16("base_model.model.model.layers.0.self_attn.wv_dv.lora_B.weight", {out_dim, rank}, b_f32);
  st.add_q8_0("base_model.model.model.layers.0.self_attn.wo_ud.lora_A.weight", rank, in_dim, a_f32);
  st.add_q8_0("base_model.model.model.layers.0.self_attn.wo_ud.lora_B.weight", out_dim, rank, b_f32);
  st.add_f32("model.layers.0.self_attn.wr_du.lora_A.weight", {rank, in_dim}, a_f32);
  st.add_f32("model.layers.0.self_attn.wr_du.lora_B.weight", {out_dim, rank}, b_f32);
  st.add_f32("model.layers.0.self_attn.gate_attn.lora_A.weight", {rank, in_dim}, a_f32);
  st.add_f32("model.layers.0.self_attn.gate_attn.lora_B.weight", {out_dim, rank}, b_f32);
  st.add_f32("model.layers.0.self_attn.sink_proj.lora_A.weight", {rank, in_dim}, a_f32);
  st.add_f32("model.layers.0.self_attn.sink_proj.lora_B.weight", {out_dim, rank}, b_f32);
  // Layer 1 uses HF/alternate aliases (q_proj, k_proj, v_proj, o_proj, rel_proj, gate_proj, attn_sink_proj)
  // plus I8 weight check on Rel.
  std::vector<int8_t> a_i8(static_cast<size_t>(rank * in_dim), 2);
  std::vector<int8_t> b_i8(static_cast<size_t>(out_dim * rank), -1);
  st.add_f32("model.layers.1.self_attn.q_proj.lora_A.weight", {rank, in_dim}, a_f32);
  st.add_f32("model.layers.1.self_attn.q_proj.lora_B.weight", {out_dim, rank}, b_f32);
  st.add_i8("model.layers.1.self_attn.rel_proj.lora_A.weight", {rank, in_dim}, a_i8);
  st.add_i8("model.layers.1.self_attn.rel_proj.lora_B.weight", {out_dim, rank}, b_i8);
  st.add_f32("model.layers.1.self_attn.gate_proj.lora_A.weight", {rank, in_dim}, a_f32);
  st.add_f32("model.layers.1.self_attn.gate_proj.lora_B.weight", {out_dim, rank}, b_f32);
  // Decoy MLP gate_proj must NOT overwrite or bind as attention Gate.
  st.add_f32("model.layers.2.mlp.gate_proj.lora_A.weight", {rank, in_dim}, a_f32);
  st.add_f32("model.layers.2.mlp.gate_proj.lora_B.weight", {out_dim, rank}, b_f32);

  const auto st_bytes = st.build();
  const std::string peft_json = R"({"r": 32, "lora_alpha": 64, "peft_type": "LORA"})";
  const std::string ss_json = R"({"block_size": 16, "verify_nodes": 12, "mask_token_id": 42})";

  // Directory round-trip test.
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() /
      ("annul_solospec_adapter_test_" + std::to_string(std::random_device{}()));
  if (!std::filesystem::create_directory(tmp_dir)) {
    throw std::runtime_error("cannot create isolated SoloSpec test directory");
  }
  {
    std::ofstream f1(tmp_dir / "adapter_config.json", std::ios::binary);
    f1 << peft_json;
    std::ofstream f2(tmp_dir / "solospec_config.json", std::ios::binary);
    f2 << ss_json;
    std::ofstream f3(tmp_dir / "adapter_model.safetensors", std::ios::binary);
    f3.write(reinterpret_cast<const char*>(st_bytes.data()), static_cast<std::streamsize>(st_bytes.size()));
  }

  SoloSpecAdapter adapter{};
  std::string err;
  assert(SoloSpecAdapter::load_from_directory(tmp_dir.string(), adapter, err));
  // Exercise the directory load, not only the JSON: the fusion tensors do
  // not encode which verifier layers produced the concatenated input.
  {
    auto config = [&](std::string_view text) {
      std::ofstream f(tmp_dir / "solospec_config.json", std::ios::binary);
      f << text;
      assert(f.good());
    };
    SoloSpecAdapter paired{};
    const auto load = [&] {
      err.clear();
      return SoloSpecAdapter::load_from_directory(tmp_dir.string(), paired, err);
    };
    config(R"({"tail_fusion":true,"tap_layers":[0,2],"fusion_dim":4,"fusion_eps":0.001})");
    assert(!load() && err.find("tail_fusion") != std::string::npos);
    SyntheticSafetensorsBuilder fusion;
    const auto tensor = [&](std::string name, std::vector<int64_t> dims) {
      const auto count = std::accumulate(dims.begin(), dims.end(), int64_t{1},
                                         [](auto x, auto y) { return x * y; });
      fusion.add_f32("solospec_tail_fusion." + name, dims, std::vector<float>(count, 0.5f));
    };
    tensor("tap_norm_w", {16});
    tensor("fc_down", {4, 16});
    tensor("fc_up", {8, 4});
    tensor("out_norm_w", {8});
    tensor("pos_emb", {16, 8});
    tensor("slot_gate", {16, 8});
    const auto bytes = fusion.build();
    {
      std::ofstream f(tmp_dir / "tail_fusion.safetensors", std::ios::binary);
      f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
      assert(f.good());
    }
    assert(load() && paired.config.valid() && paired.tail_fusion.valid());
    assert(paired.config.tap_layers == (std::vector<int32_t>{0, 2}));
    assert(paired.tail_fusion.fusion_dim == 4 && paired.tail_fusion.num_taps == 2);
    assert(paired.tail_fusion.eps == 0.001f);
    config(R"({"tail_fusion":true,"tap_layers":[0],"fusion_dim":4})");
    assert(!load() && err.find("num_taps") != std::string::npos);
    config(R"({"tail_fusion":true,"tap_layers":[0,2],"fusion_dim":8})");
    assert(!load() && err.find("fusion_dim") != std::string::npos);
    // Legacy metadata may omit the switch, but an explicit veto must not
    // silently load a stale sidecar from another export.
    config(R"({"tap_layers":[0,2]})");
    assert(load() && paired.config.tail_fusion && paired.tail_fusion.valid());
    config(R"({"tail_fusion":false,"tap_layers":[0,2]})");
    assert(!load() && err.find("disabled") != std::string::npos);
    config(R"({})");
    assert(!load() && err.find("tap_layers") != std::string::npos);
  }
  std::filesystem::remove_all(tmp_dir);

  assert(adapter.config.mask_token_id == 42);
  assert(adapter.layers.size() == 3u);
  assert(adapter.loaded_sites == 11u);
  for (int p = 0; p <= static_cast<int>(LoraTargetProj::Sink); ++p) {
    const auto* site = adapter.find_site(0, static_cast<LoraTargetProj>(p));
    assert(site != nullptr);
    assert(site->rank == rank && site->in_dim == in_dim && site->out_dim == out_dim);
    assert(std::fabs(site->scale - 2.0f) < 1e-6f);
  }
  assert(adapter.find_site(1, LoraTargetProj::Q) != nullptr);
  assert(adapter.find_site(1, LoraTargetProj::Rel) != nullptr);
  assert(adapter.find_site(1, LoraTargetProj::Gate) != nullptr);
  assert(adapter.find_site(2, LoraTargetProj::Gate) == nullptr);
  assert(adapter.find_site(2, LoraTargetProj::FfnGate) != nullptr);

  // Reference matmul: out = base + scale * (x @ A^T) @ B^T.
  std::vector<float> x(static_cast<size_t>(M * in_dim));
  std::vector<float> base_out(static_cast<size_t>(M * out_dim));
  for (float& v : x) v = rng.uniform(-1.0f, 1.0f);
  for (float& v : base_out) v = rng.uniform(-0.5f, 0.5f);

  std::vector<float> ref_out = base_out;
  for (int32_t m = 0; m < M; ++m) {
    std::vector<double> mid(static_cast<size_t>(rank), 0.0);
    for (int32_t k = 0; k < rank; ++k) {
      for (int32_t i = 0; i < in_dim; ++i) {
        mid[static_cast<size_t>(k)] +=
            static_cast<double>(x[static_cast<size_t>(m * in_dim + i)]) *
            static_cast<double>(a_f32[static_cast<size_t>(k * in_dim + i)]);
      }
    }
    for (int32_t o = 0; o < out_dim; ++o) {
      double acc = 0.0;
      for (int32_t k = 0; k < rank; ++k) {
        acc += mid[static_cast<size_t>(k)] *
               static_cast<double>(b_f32[static_cast<size_t>(o * rank + k)]);
      }
      ref_out[static_cast<size_t>(m * out_dim + o)] += static_cast<float>(2.0 * acc);
    }
  }

  auto check_site_err = [&](const LoraSiteWeights* site, float tol, const char* label) {
    assert(site != nullptr);
    std::vector<float> y = base_out;
    assert(apply_lora_host(x.data(), y.data(), M, in_dim, out_dim, *site));
    float max_err = 0.0f;
    for (size_t i = 0; i < y.size(); ++i) {
      max_err = std::max(max_err, std::fabs(y[i] - ref_out[i]));
    }
    if (max_err > tol) {
      std::cerr << "FAIL " << label << ": max_err=" << max_err << " > tol=" << tol << "\n";
    }
    assert(max_err <= tol);
  };

  check_site_err(adapter.find_site(0, LoraTargetProj::Q), 1e-5f, "F32");
  check_site_err(adapter.find_site(0, LoraTargetProj::K), 1e-2f, "F16");
  check_site_err(adapter.find_site(0, LoraTargetProj::V), 8e-2f, "BF16");
  check_site_err(adapter.find_site(0, LoraTargetProj::O), 8e-2f, "Q8_0");

  // Verify I8 site exactness: A=2, B=-1, scale=2 -> delta = 2 * sum(2*x) * (-rank) = -4*rank*sum(x).
  {
    std::vector<float> y(static_cast<size_t>(M * out_dim), 0.0f);
    assert(apply_lora_host(x.data(), y.data(), M, in_dim, out_dim, *adapter.find_site(1, LoraTargetProj::Rel)));
    for (int32_t m = 0; m < M; ++m) {
      double sx = 0.0;
      for (int32_t i = 0; i < in_dim; ++i) sx += x[static_cast<size_t>(m * in_dim + i)];
      const float expected = static_cast<float>(-4.0 * static_cast<double>(rank) * sx);
      assert(std::fabs(y[static_cast<size_t>(m * out_dim)] - expected) < 1e-3f);
    }
  }

  // Test host-side FP16 & Q8_0 conversion on in-memory loaded adapter.
  SoloSpecAdapter mem_adapter{};
  assert(SoloSpecAdapter::load_from_safetensors_memory(st_bytes, peft_json, ss_json, mem_adapter, err));
  assert(mem_adapter.convert_weights_to_fp16(err));
  assert(mem_adapter.find_site(0, LoraTargetProj::Q)->a_dtype == LoraWeightDtype::F16);
  check_site_err(mem_adapter.find_site(0, LoraTargetProj::Q), 1e-2f, "conv_F16");

  assert(mem_adapter.convert_weights_to_q8_0(err));
  assert(mem_adapter.find_site(0, LoraTargetProj::Q)->a_dtype == LoraWeightDtype::Q8_0);
  assert(mem_adapter.find_site(0, LoraTargetProj::Q)->b_dtype == LoraWeightDtype::Q8_0);
  check_site_err(mem_adapter.find_site(0, LoraTargetProj::Q), 8e-2f, "conv_Q8_0");

  // Test GGUF LoRA sidecar loading (both F32 and Q8_0 tensors).
  SyntheticLoraGgufBuilder gguf;
  gguf.add_f32_kv("adapter.lora.alpha", 64.0f);
  gguf.add_u32_kv("solospec.block_size", 16u);
  gguf.add_u32_kv("solospec.mask_token_id", 77u);
  gguf.add_bool_kv("solospec.draft_single_loop", true);
  gguf.add_u32_array_kv("solospec.draft_layer_ids", {0u, 3u, 5u, 6u, 11u});
  gguf.add_f32_tensor("blk.0.attn_q.lora_a", in_dim, rank, a_f32);
  gguf.add_f32_tensor("blk.0.attn_q.lora_b", rank, out_dim, b_f32);
  gguf.add_q8_0_tensor("blk.0.attn_rel.lora_a", rank, in_dim, a_f32);
  gguf.add_q8_0_tensor("blk.0.attn_rel.lora_b", out_dim, rank, b_f32);
  gguf.add_f32_tensor("blk.3.attn_sink_proj.lora_a", in_dim, rank, a_f32);
  gguf.add_f32_tensor("blk.3.attn_sink_proj.lora_b", rank, out_dim, b_f32);
  const auto gguf_bytes = gguf.build();

  SoloSpecAdapter gguf_adapter{};
  assert(SoloSpecAdapter::load_from_gguf_memory(gguf_bytes, gguf_adapter, err));
  assert(gguf_adapter.config.mask_token_id == 77);
  assert(gguf_adapter.config.draft_layer_ids == (std::vector<int32_t>{0, 3, 5, 6, 11}));
  assert(gguf_adapter.config.validate_draft_layer_ids(12, err));
  assert(!gguf_adapter.config.validate_draft_layer_ids(11, err));
  assert(gguf_adapter.loaded_sites == 3u);
  check_site_err(gguf_adapter.find_site(0, LoraTargetProj::Q), 1e-5f, "gguf_F32_Q");
  check_site_err(gguf_adapter.find_site(0, LoraTargetProj::Rel), 8e-2f, "gguf_Q8_0_Rel");
  check_site_err(gguf_adapter.find_site(3, LoraTargetProj::Sink), 1e-5f, "gguf_F32_Sink");

  std::cout << "PASS test_safetensors_and_gguf_lora_adapter\n";
}

// ---------------------------------------------------------------------------
// Test 3: Block-Shared MoE Routing (Reserve + Depth Pool + eta=0.8 Renorm)
// ---------------------------------------------------------------------------
void test_block_shared_moe_routing() {
  const int32_t B = 8;
  const int32_t E = 32;
  const int32_t Ke = 8;
  const float eta = 0.8f;

  // Construct rho [B, E] with small background values, and plant unique spikes on rows 0..3
  // plus massive spikes on rows 4..7 for other experts to prove early reserves ALWAYS enter S.
  std::vector<float> rho(static_cast<size_t>(B * E), 0.01f);
  std::vector<float> bias(static_cast<size_t>(E), 0.0f);

  // Row 1 top-2: experts 11, 12
  rho[1 * E + 11] = 0.90f;
  rho[1 * E + 12] = 0.85f;
  // Row 0 top-2: experts 2, 5
  rho[0 * E + 2] = 0.95f;
  rho[0 * E + 5] = 0.88f;
  // Row 2 top-1: expert 19
  rho[2 * E + 19] = 0.92f;
  // Row 3 top-1: expert 23
  rho[3 * E + 23] = 0.91f;

  // Later rows strongly prefer experts 28 and 29 (plus bias boost on 29 and 30).
  for (int32_t r = 4; r < B; ++r) {
    rho[static_cast<size_t>(r * E + 28)] = 0.99f;
    rho[static_cast<size_t>(r * E + 29)] = 0.98f;
  }
  bias[30] = 5.0f;  // huge bias so pooled s[30] wins one of the remaining 2 slots!
  bias[28] = 2.0f;  // pooled s[28] wins the other remaining slot!

  BlockSharedMoERoute route{};
  assert(select_block_shared_experts_host(
      rho.data(), bias.data(), B, E, Ke, eta, {}, route));

  assert(static_cast<int32_t>(route.selected_experts.size()) == Ke);
  // Check uniqueness and exact expected reserves.
  auto contains = [&](int32_t e) {
    return std::find(route.selected_experts.begin(), route.selected_experts.end(), e) !=
           route.selected_experts.end();
  };
  // Note: bias[30]=5.0 and bias[28]=2.0 also dominate per-row (rho + bias), so let's also test
  // zero-bias pure reserve verification right below! First check bias-included invariants:
  assert(contains(30));
  assert(contains(28));

  // Now zero-bias test verifying exact reserve order:
  // row 1 top-2 (11, 12), row 0 top-2 (2, 5), row 2 top-1 (19), row 3 top-1 (23),
  // plus pooled fill (28, 29)!
  BlockSharedMoERoute route0{};
  assert(select_block_shared_experts_host(
      rho.data(), nullptr, B, E, Ke, eta, {}, route0));
  assert(static_cast<int32_t>(route0.selected_experts.size()) == Ke);
  const std::array<int32_t, 8> expected_set = {11, 12, 2, 5, 19, 23, 28, 29};
  for (int32_t e : expected_set) {
    assert(std::find(route0.selected_experts.begin(), route0.selected_experts.end(), e) !=
           route0.selected_experts.end());
  }
  // Verify exact reserve ordering of first 6 slots:
  assert(route0.selected_experts[0] == 11);
  assert(route0.selected_experts[1] == 12);
  assert(route0.selected_experts[2] == 2);
  assert(route0.selected_experts[3] == 5);
  assert(route0.selected_experts[4] == 19);
  assert(route0.selected_experts[5] == 23);

  // Verify every row's renormalized gates match pow(rho, eta) / sum and sum to 1.
  for (int32_t i = 0; i < B; ++i) {
    double sum_w = 0.0;
    double denom = 0.0;
    for (int32_t s = 0; s < Ke; ++s) {
      const int32_t e = route0.selected_experts[static_cast<size_t>(s)];
      denom += std::pow(static_cast<double>(rho[static_cast<size_t>(i * E + e)]), static_cast<double>(eta));
    }
    for (int32_t s = 0; s < Ke; ++s) {
      const int32_t e = route0.selected_experts[static_cast<size_t>(s)];
      const double expected =
          std::pow(static_cast<double>(rho[static_cast<size_t>(i * E + e)]), static_cast<double>(eta)) / denom;
      const float actual = route0.weights[static_cast<size_t>(i * Ke + s)];
      assert(std::fabs(actual - static_cast<float>(expected)) < 1e-6f);
      sum_w += actual;
    }
    assert(std::fabs(sum_w - 1.0) < 1e-5);
  }

  std::cout << "PASS test_block_shared_moe_routing\n";
}

// ---------------------------------------------------------------------------
// Test 4: Prediction Carry Shift + Soft-Embedding + Mask Fallback
// ---------------------------------------------------------------------------
void test_prediction_carry() {
  const int32_t B = 8;
  const int32_t vocab = 16;
  const int32_t hidden = 4;
  const int32_t mask_id = 15;
  const int32_t pending_id = 3;

  // Orthogonal-ish distinct embeddings E[tok, d].
  std::vector<float> emb(static_cast<size_t>(vocab * hidden), 0.0f);
  for (int32_t t = 0; t < vocab; ++t) {
    for (int32_t d = 0; d < hidden; ++d) {
      emb[static_cast<size_t>(t * hidden + d)] = static_cast<float>(t * 10 + d + 1);
    }
  }

  SoloSpecCarryState carry{};
  carry.block_size = B;
  carry.carry_top_k = 3;

  // Populate slots 0..7 with known top-3 distributions.
  for (int32_t pos = 0; pos < B; ++pos) {
    std::vector<float> probs(static_cast<size_t>(vocab), 0.0f);
    probs[static_cast<size_t>((pos + 1) % 14)] = 0.5f;
    probs[static_cast<size_t>((pos + 2) % 14)] = 0.3f;
    probs[static_cast<size_t>((pos + 3) % 14)] = 0.2f;
    assert(carry.set_slot_from_probs(pos, probs, 3, true));
  }

  // Shift by committed count a = 3:
  //   j = 0: E[pending_id]
  //   j = 1..4 (j < B - a = 5): soft embedding from carry.slots[3 + j] (indices 4, 5, 6, 7)
  //   j = 5..7: E[mask_id]
  const int32_t committed = 3;
  std::vector<float> out(static_cast<size_t>(B * hidden), -1.0f);
  assert(build_carry_embeddings_host(
      carry, committed, pending_id, mask_id, B, emb.data(), vocab, hidden, out.data()));

  // Check row 0 = E[pending_id].
  for (int32_t d = 0; d < hidden; ++d) {
    assert(out[static_cast<size_t>(d)] == emb[static_cast<size_t>(pending_id * hidden + d)]);
  }
  // Check rows 1..4 = exact soft embeddings.
  for (int32_t j = 1; j < B - committed; ++j) {
    const int32_t src = committed + j;
    const int32_t t0 = (src + 1) % 14;
    const int32_t t1 = (src + 2) % 14;
    const int32_t t2 = (src + 3) % 14;
    for (int32_t d = 0; d < hidden; ++d) {
      const float expected =
          0.5f * emb[static_cast<size_t>(t0 * hidden + d)] +
          0.3f * emb[static_cast<size_t>(t1 * hidden + d)] +
          0.2f * emb[static_cast<size_t>(t2 * hidden + d)];
      assert(std::fabs(out[static_cast<size_t>(j * hidden + d)] - expected) < 1e-5f);
    }
  }
  // Check rows 5..7 = E[mask_id].
  for (int32_t j = B - committed; j < B; ++j) {
    for (int32_t d = 0; d < hidden; ++d) {
      assert(out[static_cast<size_t>(j * hidden + d)] == emb[static_cast<size_t>(mask_id * hidden + d)]);
    }
  }

  // Test in-place shift_by and full-block clear.
  carry.shift_by(committed);
  assert(carry.valid_len == B - committed);
  carry.shift_by(B);
  assert(carry.valid_len == 0);

  std::cout << "PASS test_prediction_carry\n";
}

// ---------------------------------------------------------------------------
// Test 5: LiteTree Zero-Init Invariant, Gumbel Hedge & Best-First Tree
// ---------------------------------------------------------------------------
void test_litetree_gumbel_and_tree_builder() {
  const int32_t vocab = 12;
  const int32_t embed_dim = 4;
  const int32_t hidden_dim = 4;
  const int32_t proj_dim = 2;

  std::vector<float> emb(static_cast<size_t>(vocab * embed_dim), 0.0f);
  for (int32_t t = 0; t < vocab; ++t) {
    emb[static_cast<size_t>(t * embed_dim + (t % embed_dim))] = 1.0f;
  }
  std::vector<float> h_j = {0.2f, -0.1f, 0.5f, 0.3f};

  const std::vector<int32_t> cands = {4, 7, 1, 9};
  const std::vector<float> log_q = {-0.2f, -0.7f, -1.5f, -2.3f};

  // Zero-head fallback (!loaded) returns exact log_q.
  SoloSpecLiteTreeHead empty_head{};
  std::vector<float> scores(cands.size(), 0.0f);
  assert(empty_head.score_candidates(0, 1, cands, log_q, emb.data(), vocab, h_j.data(), scores));
  for (size_t i = 0; i < cands.size(); ++i) assert(scores[i] == log_q[i]);

  // Zero-init learned head preserves exact marginal ranking!
  SoloSpecLiteTreeHead zero_head{};
  zero_head.init_zero(hidden_dim, embed_dim, proj_dim, 4);
  assert(zero_head.score_candidates(0, 1, cands, log_q, emb.data(), vocab, h_j.data(), scores));
  for (size_t i = 1; i < cands.size(); ++i) {
    assert(scores[i - 1] > scores[i]);  // strict descending marginal rank preserved!
  }
  // And exp(scores) sums to 1 (valid log_softmax).
  double sum_p = 0.0;
  for (float s : scores) sum_p += std::exp(static_cast<double>(s));
  assert(std::fabs(sum_p - 1.0) < 1e-5);

  // Learned LiteTree head loaded from Safetensors re-ranks candidate 9 above 4 when parent == 1!
  SyntheticSafetensorsBuilder lt_st;
  // proj_dim=2, embed_dim=4: parent token 1 has emb[1] = [0, 1, 0, 0]; child token 9 has emb[9] = [0, 1, 0, 0].
  // Set w_parent[0, 1] = 3.0 and w_child[0, 1] = 3.0 -> bilinear(1, 9) = +9.0!
  std::vector<float> wp(static_cast<size_t>(proj_dim * embed_dim), 0.0f);
  std::vector<float> wc(static_cast<size_t>(proj_dim * embed_dim), 0.0f);
  wp[0 * embed_dim + 1] = 3.0f;
  wc[0 * embed_dim + 1] = 3.0f;
  lt_st.add_f32("litetree.w_parent", {proj_dim, embed_dim}, wp);
  lt_st.add_f32("litetree.w_child", {proj_dim, embed_dim}, wc);
  lt_st.add_f32("litetree.tau", {1}, {1.0f});
  const auto lt_bytes = lt_st.build();

  SafetensorsView st_view;
  std::string err;
  assert(SafetensorsView::from_memory(lt_bytes, st_view, err));
  SoloSpecLiteTreeHead learned{};
  assert(SoloSpecLiteTreeHead::load_from_safetensors(st_view, learned, err));
  assert(learned.score_candidates(1, 1, cands, log_q, emb.data(), vocab, nullptr, scores));
  // Candidate 9 (index 3) and candidate 1 (index 2) both share axis 1 -> receive +9.0 boost over token 4 (axis 0)!
  assert(scores[2] > scores[0]);
  assert(scores[3] > scores[0]);

  // Gumbel hedge determinism, greedy invariance, and permutation invariance.
  const std::vector<float> pi = {0.55f, 0.25f, 0.15f, 0.05f};
  std::vector<float> out_greedy(4), out_h1(4), out_h2(4);
  assert(apply_gumbel_hedge(cands, pi, 0xCAFEull, 10, /*temp=*/0.0f, 0.5f, out_greedy));
  for (size_t i = 0; i < 4; ++i) assert(out_greedy[i] == pi[i]);

  assert(apply_gumbel_hedge(cands, pi, 0xCAFEull, 10, /*temp=*/0.8f, 0.5f, out_h1));
  assert(apply_gumbel_hedge(cands, pi, 0xCAFEull, 10, /*temp=*/0.8f, 0.5f, out_h2));
  double sh = 0.0;
  for (size_t i = 0; i < 4; ++i) {
    assert(out_h1[i] == out_h2[i]);
    assert(out_h1[i] >= 0.0f);
    sh += out_h1[i];
  }
  assert(std::fabs(sh - 1.0) < 1e-5);

  // Permutation invariance: reverse (cands, pi) and check reversed outputs match identically!
  const std::vector<int32_t> cands_rev = {9, 1, 7, 4};
  const std::vector<float> pi_rev = {0.05f, 0.15f, 0.25f, 0.55f};
  std::vector<float> out_rev(4);
  assert(apply_gumbel_hedge(cands_rev, pi_rev, 0xCAFEull, 10, 0.8f, 0.5f, out_rev));
  for (size_t i = 0; i < 4; ++i) {
    assert(std::fabs(out_rev[i] - out_h1[3 - i]) < 1e-6f);
  }

  // Best-first tree builder: 4 depths, 3 candidates per depth, verify_nodes = 12.
  std::vector<DraftDepthCandidates> dc(4);
  dc[0] = {{10, 11, 12}, {std::log(0.55f), std::log(0.35f), std::log(0.10f)}};
  dc[1] = {{20, 21, 22}, {std::log(0.60f), std::log(0.30f), std::log(0.10f)}};
  dc[2] = {{30, 31, 32}, {std::log(0.70f), std::log(0.20f), std::log(0.10f)}};
  dc[3] = {{40, 41, 42}, {std::log(0.80f), std::log(0.15f), std::log(0.05f)}};

  VellumTreePlan plan{};
  assert(build_verify_tree(/*pending=*/5, /*base_pos=*/100, /*max_nodes=*/12, dc, plan));
  assert(plan.n_nodes == 12);
  assert(plan.validate());
  assert(plan.token_ids[0] == 5);
  assert(plan.parent_idx[0] == -1);
  assert(plan.logical_pos[0] == 100);
  // Node 1 must be highest-prob depth-1 child (token 10), and root must branch (child_count[0] >= 2).
  assert(plan.token_ids[1] == 10);
  assert(plan.child_count[0] >= 2);
  // With a weak second depth, a second root child beats the first grandchild.
  // Changing only coverage must affect tree shape, not just local ranking.
  std::vector<DraftDepthCandidates> shortlists{
      {{1,2}, {std::log(.65f),std::log(.35f)}},
      {{3,4}, {std::log(.09f),std::log(.01f)}}};
  GumbelHedgeParams hedge{true, .85f, .001f, 42};
  VellumTreePlan branch{};
  auto choose = [&] {
    assert(build_verify_tree(5, 100, 3, shortlists, branch, &zero_head, emb.data(), vocab,
                             nullptr, hidden_dim, hedge));
    assert(branch.validate());
    return branch.parent_idx[2];
  };
  assert(choose() == 1);
  hedge.preserve_draft_mass = true;
  assert(choose() == 0);
  shortlists[1].log_probs = {std::log(.9f),std::log(.1f)};
  assert(choose() == 1);
  B4VerifyCosts costs{};
  {
    B4VerifyCosts writer{};
    writer.settle(1, 1, 54.07);
    writer.settle(1, 1, 53.90);
    writer.settle(4, 2, 147.61);
    assert(writer.permit());
    writer.settle(4, 1, 142.49);
    assert(writer.retired && !writer.permit());

    B4VerifyCosts prose{};
    prose.settle(1, 1, 68.48);
    prose.settle(1, 1, 67.73);
    prose.settle(4, 3, 201.61);
    prose.settle(4, 1, 203.49);
    assert(prose.permit());
    prose.settle(3, 1, 167.00);
    assert(prose.retired);

    B4VerifyCosts recovering{};
    recovering.settle(1, 1, 60);
    recovering.settle(1, 1, 60);
    recovering.settle(4, 1, 185);
    assert(recovering.permit());
    for (int i = 0; i < 5; ++i) recovering.settle(4, 4, 150);
    assert(recovering.permit() && recovering.paid_steps == 0);
  }
  {
    B4VerifyCosts local{};
    assert(!local.permit());
    local.settle(1, 1, 200);
    local.settle(1, 1, 67);
    assert(local.permit());
    for (int i = 0; i < 6; ++i) local.settle(4, 3, 193);
    assert(local.permit());
    for (int i = 0; i < 6; ++i) local.settle(4, 1 + i % 2, 193);
    assert(!local.permit() && local.retired);
    local = {};
    assert(!local.retired && !local.permit());
  }
  {
    // Sunk-cost split-timing mode: skips verify (N=1) on weak drafts, picks N=2 on
    // d1-only drafts, N=3/4 only when marginal verify cost beats marginal expected tokens.
    B4VerifyCosts split{};
    split.settle_split(1, 1, 0.0, 60.0);
    split.settle_split(1, 1, 0.0, 60.0);
    assert(split.permit());
    // Cold warmup skips N=2 on dead draft (p1 < 0.20), probes N=2 on decent draft.
    assert(split.width({1.0, 0.12, 0.05, 0.02}) == 1);
    assert(split.width({1.0, 0.85, 0.10, 0.05}) == 2);
    // Skipping verify still accounts sunk draft_ms honestly against budget without polluting ord_ms.
    split.settle_split(1, 1, 20.0, 60.0);
    assert(split.verify_ms[1] == 60.0 && split.paid_steps == 1 && split.paid_tokens == 1);
    // Warm N=2 verify_ms = 75 ms (marginal +15 ms = 0.25 * ord_ms).
    split.settle_split(2, 2, 20.0, 95.0);  // cold graph
    split.settle_split(2, 2, 20.0, 75.0);  // warm graph replaces cold
    assert(split.width({1.0, 0.18, 0.05, 0.02}) == 1);   // 0.18*60 = 10.8 < 15 -> skip!
    assert(split.width({1.0, 0.90, 0.10, 0.05}) == 2);   // 0.90*60 = 54 > 15; d2 6 < 15 -> N=2
    assert(split.width({1.0, 0.90, 0.50, 0.05}) == 3);   // d2 30 > 15; d3 3 < 15 -> N=3
    assert(split.width({1.0, 0.90, 0.70, 0.45}) == 4);   // d3 27 > 15 -> N=4
    // Once N=3/4 are observed with higher marginal cost, selector respects actual timings.
    split.observe_verify(3, 95.0);
    split.observe_verify(3, 95.0);  // +20 ms over N=2
    split.observe_verify(4, 120.0);
    split.observe_verify(4, 120.0); // +25 ms over N=3
    assert(split.width({1.0, 0.90, 0.30, 0.10}) == 2);   // 0.30*60=18 < 20 -> stays N=2
    assert(split.width({1.0, 0.90, 0.50, 0.30}) == 3);   // 0.50*60=30 > 20; 0.30*60=18 < 25 -> N=3
    assert(split.width({1.0, 0.90, 0.50, 0.50}) == 4);   // 0.50*60=30 > 25 -> N=4
  }
  const std::array<double, 4> weak{1, 0.85, 0.06, 0.03};
  for (int width : {4, 4, 3, 3, 2, 2}) {
    assert(costs.width(weak) == width);
    costs.observe(width, 60 + 10 * width);
  }
  assert(costs.width(weak) == 2);
  assert(costs.width({1, .95, .72, .04}) == 3);
  assert(costs.width({1, .95, .72, .51}) == 4);
  assert(costs.width({1, .95, NAN, .51}) == 4);
  VellumTreePlan prefix{};
  costs.observe(4, 1000);
  assert(build_verify_tree(5, 100, 4, dc, prefix, nullptr, nullptr, 0, nullptr, 0, {}, {}, &costs));
  assert(prefix.validate() && prefix.n_nodes == 3);
  for (int i = 0; i < prefix.n_nodes; ++i) {
    assert(prefix.token_ids[i] == plan.token_ids[i]);
    assert(prefix.parent_idx[i] == plan.parent_idx[i]);
    for (int j = 0; j < prefix.child_count[i]; ++j) assert(prefix.children[i][j] < prefix.n_nodes);
  }
  for (int32_t u = 1; u < plan.n_nodes; ++u) {
    assert(plan.parent_idx[static_cast<size_t>(u)] < u);
    assert(plan.logical_pos[static_cast<size_t>(u)] == 100 + plan.depth[static_cast<size_t>(u)]);
    assert((plan.ancestry_mask[static_cast<size_t>(u)] & 1u) != 0u);  // root is always an ancestor
    assert((plan.ancestry_mask[static_cast<size_t>(u)] & (1u << static_cast<uint32_t>(u))) != 0u);
  }

  std::cout << "PASS test_litetree_gumbel_and_tree_builder\n";
}

// ---------------------------------------------------------------------------
// Test 6: Exact Lossless Tree Verification (All Edge Cases + Sample-and-Match)
// ---------------------------------------------------------------------------
void test_verify_tree_all_cases() {
  // Construct 5-node tree: A(0) -> { B(1) -> D(3), C(2) -> E(4) }
  // Tokens: A=1, B=2, C=3, D=4, E=5; vocab=10.
  VellumTreePlan plan{};
  plan.base_pos = 20;
  plan.n_nodes = 5;
  plan.token_ids = {1, 2, 3, 4, 5};
  plan.parent_idx = {-1, 0, 0, 1, 2};
  assert(plan.rebuild_metadata() && plan.validate());

  const int32_t vocab = 10;
  auto make_logits = [&](std::array<int32_t, 5> peaks) {
    std::vector<float> logits(static_cast<size_t>(5 * vocab), -10.0f);
    for (int32_t u = 0; u < 5; ++u) {
      logits[static_cast<size_t>(u * vocab + peaks[static_cast<size_t>(u)])] = 10.0f;
    }
    return logits;
  };

  // Case A: Rejection at root (root predicts token 9, not B=2 or C=3).
  {
    auto logits = make_logits({9, 4, 5, 7, 8});
    VerifyTreeParams p{};
    p.greedy = true;
    VerifyTreeResult res{};
    assert(verify_tree_host(plan, logits.data(), vocab, p, res));
    assert(res.accepted_draft_count == 0);
    assert(res.accepted_path_len == 1);
    assert(res.accepted_path[0] == 0);
    assert(res.n_committed == 1);
    assert(res.committed_tokens[0] == 9);
    assert(res.bonus_token == 9);
    assert(!res.hit_eos);
    assert(res.rejected_carry_nodes.size() == 4u);
    assert(!res.rejected_suffix_nodes.empty());
  }

  // Case B: Rejection at middle branch (root -> B(1), B predicts 7 instead of D=4).
  {
    auto logits = make_logits({2, 7, 5, 8, 9});
    VerifyTreeParams p{};
    p.greedy = true;
    VerifyTreeResult res{};
    assert(verify_tree_host(plan, logits.data(), vocab, p, res));
    assert(res.accepted_draft_count == 1);
    assert(res.accepted_path_len == 2);
    assert(res.accepted_path[0] == 0 && res.accepted_path[1] == 1);
    assert(res.n_committed == 2);
    assert(res.committed_tokens[0] == 2 && res.committed_tokens[1] == 7);
    assert(res.bonus_token == 7);
    assert(res.rejected_suffix_nodes.size() == 1u && res.rejected_suffix_nodes[0] == 3);
  }

  // Case C: Alternate sibling acceptance (choosing C(2) -> E(4) over B(1) -> D(3)) + full-depth bonus 8.
  {
    auto logits = make_logits({3, 4, 5, 7, 8});
    VerifyTreeParams p{};
    p.greedy = true;
    VerifyTreeResult res{};
    assert(verify_tree_host(plan, logits.data(), vocab, p, res));
    assert(res.accepted_draft_count == 2);
    assert(res.accepted_path_len == 3);
    assert(res.accepted_path[0] == 0 && res.accepted_path[1] == 2 && res.accepted_path[2] == 4);
    assert(res.n_committed == 3);
    assert(res.committed_tokens[0] == 3 && res.committed_tokens[1] == 5 && res.committed_tokens[2] == 8);
    assert(res.bonus_token == 8);
    assert(res.last_accepted_node == 4);
    assert(res.rejected_carry_nodes == std::vector<int32_t>({1, 3}));
  }

  // Case D: EOS inside tree (C=3 is EOS -> stops immediately without emitting E or bonus).
  {
    auto logits = make_logits({3, 4, 5, 7, 8});
    VerifyTreeParams p{};
    p.greedy = true;
    p.eos_token_id = 3;
    VerifyTreeResult res{};
    assert(verify_tree_host(plan, logits.data(), vocab, p, res));
    assert(res.hit_eos);
    assert(res.accepted_draft_count == 1);
    assert(res.accepted_path_len == 2);
    assert(res.accepted_path[0] == 0 && res.accepted_path[1] == 2);
    assert(res.n_committed == 1);
    assert(res.committed_tokens[0] == 3);
    assert(res.bonus_token == -1);
  }

  // Case E: Token budget < block (max_new_tokens = 2 stops after C, E without bonus 8).
  {
    auto logits = make_logits({3, 4, 5, 7, 8});
    VerifyTreeParams p{};
    p.greedy = true;
    p.max_new_tokens = 2;
    VerifyTreeResult res{};
    assert(verify_tree_host(plan, logits.data(), vocab, p, res));
    assert(res.n_committed == 2);
    assert(res.committed_tokens[0] == 3 && res.committed_tokens[1] == 5);
    assert(res.bonus_token == -1);
  }

  // Case F: Sample-and-match lossless verification (forced uniforms & empirical Gumbel-Max parity).
  {
    // Non-degenerate distribution at root: P(tok 2)=0.2, P(tok 3)=0.5, P(tok 7)=0.3.
    std::vector<float> logits(static_cast<size_t>(5 * vocab), -30.0f);
    logits[0 * vocab + 2] = std::log(0.2f);
    logits[0 * vocab + 3] = std::log(0.5f);
    logits[0 * vocab + 7] = std::log(0.3f);
    // Node 2 (C) predicts E=5 with prob 1.0; node 4 (E) predicts bonus 8 with prob 1.0.
    logits[2 * vocab + 5] = 0.0f;
    logits[4 * vocab + 8] = 0.0f;
    // Node 1 (B) predicts D=4 with prob 1.0; node 3 (D) predicts bonus 6 with prob 1.0.
    logits[1 * vocab + 4] = 0.0f;
    logits[3 * vocab + 6] = 0.0f;

    // Forced uniform u=0.35 falls into tok 3 (CDF: [0..0.2)=2, [0.2..0.7)=3, [0.7..1.0)=7).
    const std::array<double, 3> forced = {0.35, 0.5, 0.5};
    VerifyTreeParams p{};
    p.greedy = false;
    p.temperature = 1.0f;
    p.forced_uniforms = forced;
    VerifyTreeResult res{};
    assert(verify_tree_host(plan, logits.data(), vocab, p, res));
    assert(res.accepted_path_len == 3 && res.accepted_path[1] == 2 && res.accepted_path[2] == 4);
    assert(res.committed_tokens[0] == 3 && res.committed_tokens[1] == 5 && res.committed_tokens[2] == 8);

    // Empirical Gumbel-Max sample-and-match parity across 6000 seeds:
    // Must reproduce exact target distribution (0.2, 0.5, 0.3) for first committed token!
    std::array<int32_t, 10> counts{};
    constexpr int32_t kTrials = 6000;
    for (int32_t t = 0; t < kTrials; ++t) {
      VerifyTreeParams gp{};
      gp.greedy = false;
      gp.temperature = 1.0f;
      gp.use_gumbel_max = true;
      gp.rng_seed = 0xABCDE000ull + static_cast<uint64_t>(t);
      VerifyTreeResult gres{};
      assert(verify_tree_host(plan, logits.data(), vocab, gp, gres));
      counts[static_cast<size_t>(gres.committed_tokens[0])]++;
    }
    assert(std::fabs(static_cast<double>(counts[2]) / kTrials - 0.2) < 0.02);
    assert(std::fabs(static_cast<double>(counts[3]) / kTrials - 0.5) < 0.02);
    assert(std::fabs(static_cast<double>(counts[7]) / kTrials - 0.3) < 0.02);
  }

  std::cout << "PASS test_verify_tree_all_cases\n";
}

// ---------------------------------------------------------------------------
// Test 7: Mandatory 5-Node Tree Branch-Isolation (A -> {B -> D, C -> E}) & Compaction
// ---------------------------------------------------------------------------
void test_branch_isolation_shortconv4_attention_and_compaction() {
  TestRng rng{0x987654321ull};

  // Tree: A(0) -> { B(1) -> D(3), C(2) -> E(4) } following a 5-token committed prefix.
  const int32_t prefix_len = 5;
  const int32_t n_nodes = 5;
  const int32_t channels = 16;
  const int32_t n_q_heads = 4;
  const int32_t n_kv_heads = 2;
  const int32_t head_dim = 8;
  const int32_t kv_elems = n_kv_heads * head_dim;  // 16
  const int32_t q_elems = n_q_heads * head_dim;    // 32

  VellumTreePlan tree{};
  tree.base_pos = prefix_len;
  tree.n_nodes = n_nodes;
  tree.token_ids = {10, 20, 30, 40, 50};  // A, B, C, D, E
  tree.parent_idx = {-1, 0, 0, 1, 2};
  assert(tree.rebuild_metadata() && tree.validate());
  assert(tree.ancestry_mask[3] == ((1u << 0u) | (1u << 1u) | (1u << 3u)));  // {A, B, D}
  assert(tree.ancestry_mask[4] == ((1u << 0u) | (1u << 2u) | (1u << 4u)));  // {A, C, E}

  // Linear chain plans for independent reference verification:
  //   Linear ABD: 0=A, 1=B, 2=D
  //   Linear ACE: 0=A, 1=C, 2=E
  VellumTreePlan lin_plan{};
  lin_plan.base_pos = prefix_len;
  lin_plan.n_nodes = 3;
  lin_plan.token_ids = {10, 20, 40};
  lin_plan.parent_idx = {-1, 0, 1};
  assert(lin_plan.rebuild_metadata() && lin_plan.validate());

  // ShortConv4 weights, bias, committed 3-tap pre-history, and node inputs.
  std::vector<float> conv_w(static_cast<size_t>(channels * 4));
  std::vector<float> conv_b(static_cast<size_t>(channels));
  std::vector<float> pre_hist(static_cast<size_t>(3 * channels));
  std::vector<float> x_tree(static_cast<size_t>(n_nodes * channels));
  for (float& v : conv_w) v = rng.uniform(-0.5f, 0.5f);
  for (float& v : conv_b) v = rng.uniform(-0.2f, 0.2f);
  for (float& v : pre_hist) v = rng.uniform(-1.0f, 1.0f);
  for (float& v : x_tree) v = rng.uniform(-1.0f, 1.0f);

  // Attention prefix KV and tree Q/K/V + relative bias table.
  std::vector<float> k_prefix(static_cast<size_t>(prefix_len * kv_elems));
  std::vector<float> v_prefix(static_cast<size_t>(prefix_len * kv_elems));
  std::vector<float> q_tree(static_cast<size_t>(n_nodes * q_elems));
  std::vector<float> k_tree(static_cast<size_t>(n_nodes * kv_elems));
  std::vector<float> v_tree(static_cast<size_t>(n_nodes * kv_elems));
  std::vector<float> rel_bias(32);
  for (float& v : k_prefix) v = rng.uniform(-1.0f, 1.0f);
  for (float& v : v_prefix) v = rng.uniform(-1.0f, 1.0f);
  for (float& v : q_tree) v = rng.uniform(-1.0f, 1.0f);
  for (float& v : k_tree) v = rng.uniform(-1.0f, 1.0f);
  for (float& v : v_tree) v = rng.uniform(-1.0f, 1.0f);
  for (float& v : rel_bias) v = rng.uniform(-0.3f, 0.3f);

  // 1. Run branch-isolated ShortConv4 + Tree-Masked Attention on 5-node tree {A, B, C, D, E}.
  std::vector<float> y_conv_tree(static_cast<size_t>(n_nodes * channels), 0.0f);
  assert(shortconv4_tree_host(
      tree, x_tree.data(), pre_hist.data(), conv_w.data(), conv_b.data(), channels, y_conv_tree.data()));

  std::vector<float> y_attn_tree(static_cast<size_t>(n_nodes * q_elems), 0.0f);
  assert(attention_tree_host(
      tree, q_tree.data(), k_tree.data(), v_tree.data(),
      k_prefix.data(), v_prefix.data(), prefix_len,
      n_q_heads, n_kv_heads, head_dim, y_attn_tree.data(),
      /*swa_window=*/0, rel_bias.data(), static_cast<int32_t>(rel_bias.size())));

  // Helper to pack a 3-node linear path {n0, n1, n2} and compare its final node against tree node n2.
  auto verify_linear_branch = [&](std::array<int32_t, 3> path) {
    std::vector<float> x_lin(static_cast<size_t>(3 * channels));
    std::vector<float> q_lin(static_cast<size_t>(3 * q_elems));
    std::vector<float> k_lin(static_cast<size_t>(3 * kv_elems));
    std::vector<float> v_lin(static_cast<size_t>(3 * kv_elems));
    for (int32_t i = 0; i < 3; ++i) {
      const auto u = static_cast<size_t>(path[static_cast<size_t>(i)]);
      std::memcpy(x_lin.data() + static_cast<size_t>(i * channels), x_tree.data() + u * channels,
                  static_cast<size_t>(channels) * sizeof(float));
      std::memcpy(q_lin.data() + static_cast<size_t>(i * q_elems), q_tree.data() + u * q_elems,
                  static_cast<size_t>(q_elems) * sizeof(float));
      std::memcpy(k_lin.data() + static_cast<size_t>(i * kv_elems), k_tree.data() + u * kv_elems,
                  static_cast<size_t>(kv_elems) * sizeof(float));
      std::memcpy(v_lin.data() + static_cast<size_t>(i * kv_elems), v_tree.data() + u * kv_elems,
                  static_cast<size_t>(kv_elems) * sizeof(float));
    }

    std::vector<float> y_conv_lin(static_cast<size_t>(3 * channels), 0.0f);
    assert(shortconv4_tree_host(
        lin_plan, x_lin.data(), pre_hist.data(), conv_w.data(), conv_b.data(), channels, y_conv_lin.data()));

    std::vector<float> y_attn_lin(static_cast<size_t>(3 * q_elems), 0.0f);
    assert(attention_tree_host(
        lin_plan, q_lin.data(), k_lin.data(), v_lin.data(),
        k_prefix.data(), v_prefix.data(), prefix_len,
        n_q_heads, n_kv_heads, head_dim, y_attn_lin.data(),
        /*swa_window=*/0, rel_bias.data(), static_cast<int32_t>(rel_bias.size())));

    for (int32_t i = 0; i < 3; ++i) {
      const auto u = static_cast<size_t>(path[static_cast<size_t>(i)]);
      // Must be BIT-IDENTICAL to independent linear execution!
      assert(std::memcmp(
                 y_conv_tree.data() + u * channels,
                 y_conv_lin.data() + static_cast<size_t>(i * channels),
                 static_cast<size_t>(channels) * sizeof(float)) == 0);
      assert(std::memcmp(
                 y_attn_tree.data() + u * q_elems,
                 y_attn_lin.data() + static_cast<size_t>(i * q_elems),
                 static_cast<size_t>(q_elems) * sizeof(float)) == 0);
    }
  };

  // 2. Compare D against linear prefix + A B D, and E against linear prefix + A C E!
  verify_linear_branch({0, 1, 3});  // A -> B -> D
  verify_linear_branch({0, 2, 4});  // A -> C -> E

  // 3. Mutate hidden / Q / K / V at node B(1) violently and prove E(4) is BIT-IDENTICAL!
  std::vector<float> y_conv_E_before(
      y_conv_tree.begin() + 4 * channels, y_conv_tree.begin() + 5 * channels);
  std::vector<float> y_attn_E_before(
      y_attn_tree.begin() + 4 * q_elems, y_attn_tree.begin() + 5 * q_elems);
  std::vector<float> y_conv_D_before(
      y_conv_tree.begin() + 3 * channels, y_conv_tree.begin() + 4 * channels);
  std::vector<float> y_attn_D_before(
      y_attn_tree.begin() + 3 * q_elems, y_attn_tree.begin() + 4 * q_elems);

  for (int32_t c = 0; c < channels; ++c) x_tree[static_cast<size_t>(1 * channels + c)] += 1337.5f;
  for (int32_t i = 0; i < q_elems; ++i) q_tree[static_cast<size_t>(1 * q_elems + i)] -= 404.25f;
  for (int32_t i = 0; i < kv_elems; ++i) {
    k_tree[static_cast<size_t>(1 * kv_elems + i)] = -999.0f;
    v_tree[static_cast<size_t>(1 * kv_elems + i)] = 4242.0f;
  }

  std::vector<float> y_conv_tree_mut(static_cast<size_t>(n_nodes * channels), 0.0f);
  assert(shortconv4_tree_host(
      tree, x_tree.data(), pre_hist.data(), conv_w.data(), conv_b.data(), channels, y_conv_tree_mut.data()));

  std::vector<float> y_attn_tree_mut(static_cast<size_t>(n_nodes * q_elems), 0.0f);
  assert(attention_tree_host(
      tree, q_tree.data(), k_tree.data(), v_tree.data(),
      k_prefix.data(), v_prefix.data(), prefix_len,
      n_q_heads, n_kv_heads, head_dim, y_attn_tree_mut.data(),
      /*swa_window=*/0, rel_bias.data(), static_cast<int32_t>(rel_bias.size())));

  // E(4) MUST be BIT-IDENTICAL to before mutating B(1)!
  assert(std::memcmp(
             y_conv_tree_mut.data() + 4 * channels,
             y_conv_E_before.data(),
             static_cast<size_t>(channels) * sizeof(float)) == 0);
  assert(std::memcmp(
             y_attn_tree_mut.data() + 4 * q_elems,
             y_attn_E_before.data(),
             static_cast<size_t>(q_elems) * sizeof(float)) == 0);

  // D(3) MUST have changed (proves mutation had real downstream effect on B's child).
  assert(std::memcmp(
             y_conv_tree_mut.data() + 3 * channels,
             y_conv_D_before.data(),
             static_cast<size_t>(channels) * sizeof(float)) != 0);
  assert(std::memcmp(
             y_attn_tree_mut.data() + 3 * q_elems,
             y_attn_D_before.data(),
             static_cast<size_t>(q_elems) * sizeof(float)) != 0);

  // 4. Test KV + ShortConv compaction along accepted path [0, 2, 4] (A -> C -> E), both out-of-place & in-place!
  const int32_t max_seq = 16;
  const std::array<int32_t, 3> ace_path = {0, 2, 4};

  // Place tree rows directly into cache[prefix_len .. prefix_len + n_nodes - 1] to test IN-PLACE compaction!
  std::vector<float> k_cache(static_cast<size_t>(max_seq * kv_elems), 0.0f);
  std::vector<float> v_cache(static_cast<size_t>(max_seq * kv_elems), 0.0f);
  std::memcpy(k_cache.data(), k_prefix.data(), k_prefix.size() * sizeof(float));
  std::memcpy(v_cache.data(), v_prefix.data(), v_prefix.size() * sizeof(float));
  std::memcpy(k_cache.data() + static_cast<size_t>(prefix_len * kv_elems), k_tree.data(),
              k_tree.size() * sizeof(float));
  std::memcpy(v_cache.data() + static_cast<size_t>(prefix_len * kv_elems), v_tree.data(),
              v_tree.size() * sizeof(float));

  std::vector<float> hist_ring = pre_hist;
  assert(compact_tree_path_host(
      ace_path, n_nodes, prefix_len, max_seq,
      k_cache.data() + static_cast<size_t>(prefix_len * kv_elems),
      v_cache.data() + static_cast<size_t>(prefix_len * kv_elems),
      k_cache.data(), v_cache.data(), kv_elems,
      x_tree.data(), hist_ring.data(), channels));

  // Verify compacted KV slots [prefix_len + 0, +1, +2] equal tree nodes {0, 2, 4} bit-identically.
  for (int32_t i = 0; i < 3; ++i) {
    const auto u = static_cast<size_t>(ace_path[static_cast<size_t>(i)]);
    assert(std::memcmp(
               k_cache.data() + static_cast<size_t>((prefix_len + i) * kv_elems),
               k_tree.data() + u * kv_elems,
               static_cast<size_t>(kv_elems) * sizeof(float)) == 0);
    assert(std::memcmp(
               v_cache.data() + static_cast<size_t>((prefix_len + i) * kv_elems),
               v_tree.data() + u * kv_elems,
               static_cast<size_t>(kv_elems) * sizeof(float)) == 0);
    // And 3-tap ShortConv history ring now holds [A(0), C(2), E(4)] chronologically!
    assert(std::memcmp(
               hist_ring.data() + static_cast<size_t>(i * channels),
               x_tree.data() + u * channels,
               static_cast<size_t>(channels) * sizeof(float)) == 0);
  }

  std::cout << "PASS test_branch_isolation_shortconv4_attention_and_compaction\n";
}

void test_fwd_graph_tag_packing() {
  using namespace kps::keel::decode_opt;

  // Verify dec_swa_splits {1,2,4,6,8,16} never alias (regression test for 2-bit pow2 wrap).
  std::vector<uint32_t> seen_ext;
  std::vector<uint64_t> seen_64;
  const std::array<int32_t, 6> swa_splits{1, 2, 4, 6, 8, 16};
  for (int32_t sp : swa_splits) {
    FwdGraphTagInputs in{};
    in.dec_swa_splits = sp;
    in.dec_glob_splits = 64;
    in.rel_active_extent = 32;
    const auto packed = pack_fwd_graph_tag(in);
    assert(std::find(seen_ext.begin(), seen_ext.end(), packed.ext_tag) == seen_ext.end());
    assert(std::find(seen_64.begin(), seen_64.end(), packed.key64) == seen_64.end());
    seen_ext.push_back(packed.ext_tag);
    seen_64.push_back(packed.key64);
  }

  // Verify rel_active_extent, WMMA active thresholds, prime_far, and router flags never alias.
  FwdGraphTagInputs base{};
  base.dec_swa_splits = 4;
  base.dec_glob_splits = 64;
  base.rel_active_extent = 32;
  const auto p_base = pack_fwd_graph_tag(base);

  for (int32_t ext : {1, 8, 31, 64, 512, 1024}) {
    auto cur = base;
    cur.rel_active_extent = ext;
    const auto p_cur = pack_fwd_graph_tag(cur);
    assert(p_cur.ext_tag != p_base.ext_tag);
    assert(p_cur.key64 != p_base.key64);
  }

  auto toggle_check = [&](auto mutator) {
    auto cur = base;
    mutator(cur);
    const auto p_cur = pack_fwd_graph_tag(cur);
    assert(p_cur.ext_tag != p_base.ext_tag);
    assert(p_cur.key64 != p_base.key64);
  };
  toggle_check([](FwdGraphTagInputs& x) { x.capture_taps = true; });
  toggle_check([](FwdGraphTagInputs& x) { x.ss_verify_wmma_gqa3_tq = true; });
  toggle_check([](FwdGraphTagInputs& x) { x.ss_verify_wmma_gqa3_f16 = true; });
  toggle_check([](FwdGraphTagInputs& x) { x.ss_draft_wmma_tq = true; });
  toggle_check([](FwdGraphTagInputs& x) { x.ss_draft_wmma_gqa3_m8_tq = true; });
  toggle_check([](FwdGraphTagInputs& x) { x.ss_prompt_chain_wmma = true; });
  toggle_check([](FwdGraphTagInputs& x) { x.use_prime_far = true; });
  toggle_check([](FwdGraphTagInputs& x) { x.use_swa_qhead_opt = true; });
  toggle_check([](FwdGraphTagInputs& x) { x.use_fused_router = true; });

  // Verify balanced SWA split recommendation maintains >= 40 CUs without 16-split slivers.
  const int32_t qh_sp = recommend_swa_decode_splits(1024, 64, 5, 8, 24, true, 40);
  assert(qh_sp == 4);
  assert(24 * qh_sp >= 40);
  const int32_t gqa_sp = recommend_swa_decode_splits(1024, 64, 5, 8, 24, false, 40);
  assert(gqa_sp == 6);
  assert(8 * gqa_sp >= 40);
  std::cout << "PASS test_fwd_graph_tag_packing\n";
}

void test_fused_router_top8_parity_and_tickets() {
  using namespace kps::keel::decode_opt;
  TestRng rng{0x524F55544552ULL};

  for (int32_t n_exp : {64, 128, 200}) {
    for (int32_t M : {1, 5, 8}) {
      constexpr int32_t K = 256;
      constexpr int32_t tile_rows = 4;
      const int32_t max_tickets = n_exp + (M * 8) / tile_rows + 8;

      std::vector<float> X(static_cast<size_t>(M) * K);
      std::vector<float> W_f32(static_cast<size_t>(n_exp) * K);
      std::vector<uint16_t> W_bf16(static_cast<size_t>(n_exp) * K);
      std::vector<uint8_t> W_q8(static_cast<size_t>(n_exp) * (K / 32) * 34u);
      std::vector<float> bias(static_cast<size_t>(n_exp));
      for (float& v : X) v = rng.uniform(-1.0f, 1.0f);
      for (size_t i = 0; i < W_f32.size(); ++i) {
        const float w = rng.uniform(-0.25f, 0.25f);
        W_f32[i] = w;
        W_bf16[i] = host_f32_to_bf16(w);
      }
      for (int32_t e = 0; e < n_exp; ++e) {
        bias[static_cast<size_t>(e)] = rng.uniform(-0.2f, 0.2f);
        for (int32_t b = 0; b < K / 32; ++b) {
          uint8_t* blk = W_q8.data() + (static_cast<size_t>(e) * (K / 32) + static_cast<size_t>(b)) * 34u;
          // fp16 scale = 0.015625 (1/64 -> 0x2C00)
          blk[0] = 0x00u;
          blk[1] = 0x2Cu;
          for (int32_t j = 0; j < 32; ++j) {
            const int32_t q = static_cast<int32_t>(std::round(rng.uniform(-60.0f, 60.0f)));
            blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(q, -127, 127)));
          }
        }
      }

      for (RouterWeightFmt fmt : {RouterWeightFmt::F32, RouterWeightFmt::BF16, RouterWeightFmt::Q8_0}) {
        const void* w_ptr = (fmt == RouterWeightFmt::F32)
                                ? static_cast<const void*>(W_f32.data())
                                : ((fmt == RouterWeightFmt::BF16)
                                       ? static_cast<const void*>(W_bf16.data())
                                       : static_cast<const void*>(W_q8.data()));
        std::vector<int32_t> topk_ids(static_cast<size_t>(M) * 8, -1);
        std::vector<float> topk_weights(static_cast<size_t>(M) * 8, 0.0f);
        std::vector<int32_t> expert_offsets(static_cast<size_t>(n_exp + 1), -1);
        std::vector<int32_t> bucket_tok(static_cast<size_t>(M) * 8, -1);
        std::vector<int32_t> bucket_slot(static_cast<size_t>(M) * 8, -1);
        std::vector<int32_t> slot_to_bucket(static_cast<size_t>(M) * 8, -1);
        std::vector<kps::keel::hip_gemm_moe::ExpertTileTicket> tickets(static_cast<size_t>(max_tickets));
        std::vector<float> logits(static_cast<size_t>(M) * static_cast<size_t>(n_exp), 0.0f);
        int32_t num_tickets = 0;
        const float route_scale = 2.5f;

        fused_router_top8_tickets_host(
            fmt, w_ptr, X.data(), bias.data(), M, K, n_exp, tile_rows, max_tickets, route_scale,
            topk_ids.data(), topk_weights.data(), expert_offsets.data(),
            bucket_tok.data(), bucket_slot.data(), tickets.data(), &num_tickets,
            slot_to_bucket.data(), logits.data());

        assert(expert_offsets[0] == 0);
        assert(expert_offsets[n_exp] == M * 8);
        for (int32_t m = 0; m < M; ++m) {
          float wsum = 0.0f;
          for (int32_t k = 0; k < 8; ++k) {
            const int32_t slot = m * 8 + k;
            const int32_t eid = topk_ids[static_cast<size_t>(slot)];
            assert(eid >= 0 && eid < n_exp);
            wsum += topk_weights[static_cast<size_t>(slot)];
            const int32_t bpos = slot_to_bucket[static_cast<size_t>(slot)];
            assert(bpos >= expert_offsets[eid] && bpos < expert_offsets[eid + 1]);
            assert(bucket_tok[static_cast<size_t>(bpos)] == m);
            assert(bucket_slot[static_cast<size_t>(bpos)] == slot);
          }
          assert(std::abs(wsum - route_scale) < 1e-4f);
        }

        int32_t total_tk_cnt = 0;
        for (int32_t ti = 0; ti < num_tickets; ++ti) {
          assert(tickets[static_cast<size_t>(ti)].count >= 1 &&
                 tickets[static_cast<size_t>(ti)].count <= tile_rows);
          total_tk_cnt += tickets[static_cast<size_t>(ti)].count;
        }
        assert(total_tk_cnt == M * 8);
      }
    }
  }

  // Exact tie-breaking parity check (lowest expert index wins on equal score).
  std::vector<float> zero_w(64u * 32u, 0.0f);
  std::vector<float> zero_x(32u, 0.0f);
  std::vector<float> zero_b(64u, 0.0f);
  std::vector<int32_t> ids(8, -1);
  std::vector<float> wts(8, 0.0f);
  std::vector<int32_t> offs(65, 0), btok(8, 0), bslot(8, 0);
  std::vector<kps::keel::hip_gemm_moe::ExpertTileTicket> tks(8);
  int32_t nt = 0;
  fused_router_top8_tickets_host(
      RouterWeightFmt::F32, zero_w.data(), zero_x.data(), zero_b.data(),
      1, 32, 64, 4, 8, 1.0f, ids.data(), wts.data(), offs.data(),
      btok.data(), bslot.data(), tks.data(), &nt);
  for (int32_t k = 0; k < 8; ++k) assert(ids[static_cast<size_t>(k)] == k);
  std::cout << "PASS test_fused_router_top8_parity_and_tickets\n";
}

void test_shortlist_coverage_tail_mass_and_fast_tree() {
  using namespace kps::keel::decode_opt;
  constexpr int32_t kVocab = 200058;

  // Case A: naive prefix-64k shortlist misses Vellum-v3's upper English/code BPE range [149876..199997].
  std::vector<int32_t> sl_prefix64k(65536);
  std::iota(sl_prefix64k.begin(), sl_prefix64k.end(), 0);
  const auto rep_a = analyze_shortlist_coverage(sl_prefix64k, kVocab);
  assert(rep_a.valid_unique_count == 65536u);
  assert(rep_a.duplicate_or_oob_count == 0u);
  assert(rep_a.byte_ascii_count == 256u);
  assert(rep_a.upper_bpe_count == 0u);
  assert(rep_a.upper_bpe_coverage_ratio == 0.0);

  // Case B: balanced shortlist covering bytes + mid merges + upper [149876..199997].
  std::vector<int32_t> sl_balanced;
  sl_balanced.reserve(65536);
  for (int32_t id = 0; id < 256; ++id) sl_balanced.push_back(id);
  for (int32_t id = 256; id < 149876 && sl_balanced.size() < 40000u; id += 3) sl_balanced.push_back(id);
  for (int32_t id = 149876; id <= 199997 && sl_balanced.size() < 65536u; id += 1) sl_balanced.push_back(id);
  const auto rep_b = analyze_shortlist_coverage(sl_balanced, kVocab);
  assert(rep_b.upper_bpe_count == sl_balanced.size() - 40000u);
  assert(rep_b.upper_bpe_coverage_ratio > 0.50);

  // Tail-mass reach calibration check: uncalibrated depth=4 at 20% missing mass inflates reach by 2.44x,
  // pushing B4VerifyCosts::width wider than calibrated reach allows.
  const double infl = estimate_shortlist_reach_inflation(0.20, 4);
  assert(infl > 2.4 && infl < 2.5);
  const float adj_lp = apply_shortlist_tail_logmass(-0.5f, 0.20f);
  assert(adj_lp < -0.5f);

  // Parity check: build_verify_tree_fast matches build_verify_tree bit-for-bit.
  B4VerifyCosts costs;
  for (int n = 1; n <= 8; ++n) {
    const double v_ms = 20.0 + 4.0 * static_cast<double>(n - 1);
    costs.observe_verify(n, v_ms);
    costs.observe_verify(n, v_ms);
  }
  std::vector<DraftDepthCandidates> dc(5);
  for (int32_t d = 0; d < 5; ++d) {
    dc[static_cast<size_t>(d)].token_ids = {100 + d, 200 + d, 300 + d, 400 + d};
    dc[static_cast<size_t>(d)].log_probs = {-0.2f, -1.3f, -2.5f, -4.0f};
  }

  SoloSpecTreeScratch scratch;
  for (bool hedge_on : {false, true}) {
    GumbelHedgeParams hedge{};
    hedge.enabled = hedge_on;
    hedge.seed = 123456789ULL;
    hedge.temperature = hedge_on ? 0.6f : 0.0f;
    hedge.hedge_weight = hedge_on ? 0.35f : 0.0f;
    VellumTreePlan ref{}, fast{};
    assert(build_verify_tree(42, 1000, 12, dc, ref, nullptr, nullptr, 0, nullptr, 0, hedge, {}, &costs));
    assert(build_verify_tree_fast(42, 1000, 12, dc, fast, scratch, nullptr, nullptr, 0, nullptr, 0, hedge, {}, &costs));
    assert(fast.n_nodes == ref.n_nodes);
    assert(fast.base_pos == ref.base_pos);
    for (int32_t u = 0; u < ref.n_nodes; ++u) {
      assert(fast.token_ids[static_cast<size_t>(u)] == ref.token_ids[static_cast<size_t>(u)]);
      assert(fast.parent_idx[static_cast<size_t>(u)] == ref.parent_idx[static_cast<size_t>(u)]);
      assert(fast.depth[static_cast<size_t>(u)] == ref.depth[static_cast<size_t>(u)]);
      assert(fast.logical_pos[static_cast<size_t>(u)] == ref.logical_pos[static_cast<size_t>(u)]);
      assert(fast.ancestry_mask[static_cast<size_t>(u)] == ref.ancestry_mask[static_cast<size_t>(u)]);
    }
  }
  std::cout << "PASS test_shortlist_coverage_tail_mass_and_fast_tree\n";
}

// ---------------------------------------------------------------------------
// Test 11: House Tail Hidden-Fusion SoloSpec GGUF Round-Trip + All 8 LoRA Targets
// ---------------------------------------------------------------------------
void test_tail_fusion_gguf_and_8_targets() {
  TestRng rng{0x7a1f0510ULL};
  const int32_t D = 8, H = 16, R = 6, K = 3, B = 4, rank = 2;
  const int32_t in_d = K * D;
  auto rand_vec = [&](size_t n, float s) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.uniform(-s, s);
    return v;
  };
  const auto tap_norm_w = rand_vec(static_cast<size_t>(in_d), 1.5f);
  const auto fc_down = rand_vec(static_cast<size_t>(R) * in_d, 0.3f);
  const auto fc_up = rand_vec(static_cast<size_t>(D) * R, 0.3f);
  const auto out_norm_w = rand_vec(static_cast<size_t>(D), 1.5f);
  const auto pos_emb = rand_vec(static_cast<size_t>(B) * D, 0.2f);
  const auto slot_gate = rand_vec(static_cast<size_t>(B) * D, 1.2f);

  SyntheticLoraGgufBuilder g;
  g.add_f32_kv("adapter.lora.alpha", 4.0f);
  g.add_u32_kv("adapter.lora.rank", static_cast<uint32_t>(rank));
  g.add_u32_kv("solospec.block_size", static_cast<uint32_t>(B));
  g.add_u32_kv("solospec.verify_nodes", 4u);
  g.add_u32_kv("solospec.mask_token_id", 11u);
  g.add_u32_array_kv("solospec.draft_layer_ids", {2u, 3u});
  g.add_bool_kv("solospec.tail_fusion", true);
  g.add_u32_array_kv("solospec.tap_layers", {0u, 1u, 2u});
  g.add_u32_kv("solospec.fusion_dim", static_cast<uint32_t>(R));
  g.add_f32_kv("solospec.fusion_eps", 1e-5f);

  struct TargetDesc { const char* stem; int32_t in_dim; int32_t out_dim; };
  const TargetDesc targets[8] = {
      {"attn_q", D, D}, {"attn_k", D, D}, {"attn_v", D, D}, {"attn_output", D, D},
      {"attn_gate", D, D}, {"ffn_gate", D, H}, {"ffn_up", D, H}, {"ffn_down", H, D},
  };
  for (const auto& t : targets) {
    g.add_f32_tensor(std::string("blk.3.") + t.stem + ".lora_a", t.in_dim, rank,
                     rand_vec(static_cast<size_t>(rank) * t.in_dim, 0.2f));
    g.add_f32_tensor(std::string("blk.3.") + t.stem + ".lora_b", rank, t.out_dim,
                     rand_vec(static_cast<size_t>(t.out_dim) * rank, 0.2f));
  }
  g.add_f32_1d_tensor("solospec_tail_fusion.tap_norm_w", static_cast<uint64_t>(in_d), tap_norm_w);
  g.add_f32_tensor("solospec_tail_fusion.fc_down", in_d, R, fc_down);
  g.add_f32_tensor("solospec_tail_fusion.fc_up", R, D, fc_up);
  g.add_f32_1d_tensor("solospec_tail_fusion.out_norm_w", static_cast<uint64_t>(D), out_norm_w);
  g.add_f32_tensor("solospec_tail_fusion.pos_emb", D, B, pos_emb);
  g.add_f32_tensor("solospec_tail_fusion.slot_gate", D, B, slot_gate);

  SoloSpecAdapter ad{};
  std::string err;
  assert(SoloSpecAdapter::load_from_gguf_memory(g.build(), ad, err));
  assert(ad.config.tail_fusion);
  assert(ad.config.tap_layers == (std::vector<int32_t>{0, 1, 2}));
  assert(ad.config.draft_layer_ids == (std::vector<int32_t>{2, 3}));
  assert(ad.config.fusion_dim == R);
  assert(std::fabs(ad.config.fusion_eps - 1e-5f) < 1e-9f);
  assert(ad.loaded_sites == 8u);
  assert(ad.find_site(3, LoraTargetProj::FfnGate) != nullptr);
  assert(ad.find_site(3, LoraTargetProj::FfnUp) != nullptr);
  assert(ad.find_site(3, LoraTargetProj::FfnDown) != nullptr);
  assert(ad.tail_fusion.valid());
  assert(ad.tail_fusion.num_taps == K && ad.tail_fusion.hidden_size == D &&
         ad.tail_fusion.fusion_dim == R && ad.tail_fusion.block_size == B);
  assert(ad.tail_fusion.fc_down == fc_down && ad.tail_fusion.slot_gate == slot_gate);

  // Verify apply_host runs cleanly and changes embeddings non-trivially.
  const auto raw_taps = rand_vec(static_cast<size_t>(in_d), 0.5f);
  auto emb = rand_vec(static_cast<size_t>(B) * D, 0.3f);
  const auto emb_orig = emb;
  assert(ad.tail_fusion.apply_host(raw_taps.data(), emb.data(), B));
  float md = 0.0f;
  for (size_t i = 0; i < emb.size(); ++i) md = std::max(md, std::fabs(emb[i] - emb_orig[i]));
  assert(md > 1e-3f);

  // Negative check: tail_fusion=true with missing tensor must fail loudly.
  SyntheticLoraGgufBuilder g_bad;
  g_bad.add_u32_kv("solospec.block_size", static_cast<uint32_t>(B));
  g_bad.add_bool_kv("solospec.tail_fusion", true);
  g_bad.add_u32_array_kv("solospec.tap_layers", {0u, 1u, 2u});
  g_bad.add_f32_1d_tensor("solospec_tail_fusion.tap_norm_w", static_cast<uint64_t>(in_d), tap_norm_w);
  assert(!SoloSpecAdapter::load_from_gguf_memory(g_bad.build(), ad, err));

  // Negative check: tap_layers count mismatch must fail loudly.
  SyntheticLoraGgufBuilder g_mis;
  g_mis.add_u32_kv("solospec.block_size", static_cast<uint32_t>(B));
  g_mis.add_bool_kv("solospec.tail_fusion", true);
  g_mis.add_u32_array_kv("solospec.tap_layers", {0u, 1u});
  g_mis.add_f32_1d_tensor("solospec_tail_fusion.tap_norm_w", static_cast<uint64_t>(in_d), tap_norm_w);
  g_mis.add_f32_tensor("solospec_tail_fusion.fc_down", in_d, R, fc_down);
  g_mis.add_f32_tensor("solospec_tail_fusion.fc_up", R, D, fc_up);
  g_mis.add_f32_1d_tensor("solospec_tail_fusion.out_norm_w", static_cast<uint64_t>(D), out_norm_w);
  g_mis.add_f32_tensor("solospec_tail_fusion.pos_emb", D, B, pos_emb);
  g_mis.add_f32_tensor("solospec_tail_fusion.slot_gate", D, B, slot_gate);
  assert(!SoloSpecAdapter::load_from_gguf_memory(g_mis.build(), ad, err));

  std::cout << "PASS test_tail_fusion_gguf_and_8_targets\n";
}

}  // namespace

int main() {
  test_configs_and_json();
  test_safetensors_and_gguf_lora_adapter();
  test_block_shared_moe_routing();
  test_prediction_carry();
  test_litetree_gumbel_and_tree_builder();
  test_verify_tree_all_cases();
  test_branch_isolation_shortconv4_attention_and_compaction();
  test_fwd_graph_tag_packing();
  test_fused_router_top8_parity_and_tickets();
  test_shortlist_coverage_tail_mass_and_fast_tree();
  test_tail_fusion_gguf_and_8_targets();
  std::cout << "ALL vellum_solospec_test PASSED\n";
  return 0;
}
