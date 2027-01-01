// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 CTest Suite for Qwen3-TTS-12Hz-1.7B GGUF v3 Packer &
// Causal AR KLD Evaluator (`annul_biweave_tts_pack_test`).
//
// Verifies:
//   1. Synthetic tiny Qwen3-TTS model (talker 2L H=128/F=256/4Q/2KV/QK-RMSNorm +
//      text_embedding + codec_embedding + codec_head + text_projection +
//      code_predictor 1L + lm_head + speaker_encoder Conv1d) safetensors + config.json load.
//   2. `--targets q8_0,t5p5` writes verified `qwen3_tts_1b7_q8_0.gguf` and
//      `qwen3_tts_1b7_t5p5.gguf`, preserving `speaker_encoder`, `text_projection`,
//      `codec_head`, `codec_embedding`, norms, and biases in BF16/F32 while quantizing
//      `talker.model` layers, `text_embedding`, and `code_predictor` layers.
//   3. GGUF v3 round-trip header + full tensor decode verification.
//   4. Causal AR forward-pass evaluator reports `mean_kld < 1e-3`, `top1_match_pct >= 99%`,
//      and `mean_cos > 0.9999` on `q8_0`, and strictly smaller `size_mib` / `effective_bpw`
//      with strong fidelity on `t5p5`.
//   5. Strict causal masking invariance: perturbing future token `t+1` causes exact 0.0-ULP
//      change in talker logits at all earlier positions `<= t`.

#include "kps/keel/biweave_tts_fitq2_pack.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace bt = kps::keel::biweave_tts_pack;
namespace df = kps::keel::dory2_fitq2;
namespace fs = std::filesystem;

namespace {

struct SynthTensor {
  std::string name;
  std::string dtype;  // "BF16" or "F32"
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

void write_synthetic_safetensors(const fs::path& path, const std::vector<SynthTensor>& tensors) {
  std::ostringstream hdr;
  hdr << "{";
  uint64_t off = 0u;
  for (size_t i = 0u; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    if (i > 0u) hdr << ",";
    hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
    for (size_t d = 0u; d < t.shape.size(); ++d) {
      if (d > 0u) hdr << ",";
      hdr << t.shape[d];
    }
    const uint64_t end = off + static_cast<uint64_t>(t.bytes.size());
    hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
    off = end;
  }
  hdr << "}";
  const std::string hdr_str = hdr.str();
  const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  assert(out.good());
  out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
  out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
  for (const auto& t : tensors) {
    out.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
  }
  assert(out.good());
}

std::vector<float> make_normal_like_weights(size_t n, float scale, uint64_t& st) {
  std::vector<float> out(n);
  for (size_t i = 0u; i < n; ++i) {
    // Sum of 4 centered uniforms (approx Gaussian, zero external RNG dependency).
    double u = 0.0;
    for (int k = 0; k < 4; ++k) {
      u += static_cast<double>(df::splitmix64_next(st) >> 11u) * (1.0 / 9007199254740992.0) - 0.5;
    }
    out[i] = static_cast<float>(u * static_cast<double>(scale));
  }
  return out;
}

void add_bf16(
    std::vector<SynthTensor>& dst,
    std::string name,
    std::vector<int64_t> shape,
    const std::vector<float>& vals) {
  dst.push_back(SynthTensor{
      std::move(name), "BF16", std::move(shape), df::encode_bf16_bytes(vals.data(), vals.size())});
}

void add_f32(
    std::vector<SynthTensor>& dst,
    std::string name,
    std::vector<int64_t> shape,
    const std::vector<float>& vals) {
  dst.push_back(SynthTensor{
      std::move(name), "F32", std::move(shape), df::encode_f32_bytes(vals.data(), vals.size())});
}

void build_synthetic_qwen3_tts_model(const fs::path& model_dir) {
  std::error_code ec;
  fs::create_directories(model_dir, ec);
  assert(!ec);

  constexpr int32_t kH = 128;
  constexpr int32_t kF = 256;
  constexpr int32_t kL = 2;
  constexpr int32_t kHeads = 4;
  constexpr int32_t kKvHeads = 2;
  constexpr int32_t kHd = 32;
  constexpr int32_t kTextV = 64;
  constexpr int32_t kCodecV = 64;
  constexpr int32_t kCpL = 1;

  // Write HF-style config.json with nested talker_config + code_predictor_config.
  {
    std::ofstream cf(model_dir / "config.json", std::ios::trunc);
    cf << "{\n"
       << "  \"model_type\": \"qwen3_tts\",\n"
       << "  \"talker_config\": {\n"
       << "    \"hidden_size\": " << kH << ",\n"
       << "    \"intermediate_size\": " << kF << ",\n"
       << "    \"num_hidden_layers\": " << kL << ",\n"
       << "    \"num_attention_heads\": " << kHeads << ",\n"
       << "    \"num_key_value_heads\": " << kKvHeads << ",\n"
       << "    \"head_dim\": " << kHd << ",\n"
       << "    \"rms_norm_eps\": 1e-6,\n"
       << "    \"rope_theta\": 1000000.0,\n"
       << "    \"text_vocab_size\": " << kTextV << ",\n"
       << "    \"text_hidden_size\": " << kH << ",\n"
       << "    \"vocab_size\": " << kCodecV << ",\n"
       << "    \"num_code_groups\": 16,\n"
       << "    \"code_predictor_config\": {\n"
       << "      \"hidden_size\": " << kH << ",\n"
       << "      \"intermediate_size\": " << kF << ",\n"
       << "      \"num_hidden_layers\": " << kCpL << ",\n"
       << "      \"num_attention_heads\": " << kHeads << ",\n"
       << "      \"num_key_value_heads\": " << kKvHeads << ",\n"
       << "      \"head_dim\": " << kHd << ",\n"
       << "      \"vocab_size\": " << kCodecV << "\n"
       << "    }\n"
       << "  }\n"
       << "}\n";
    assert(cf.good());
  }

  uint64_t st = 0x123456789ABCDEF0ull;
  std::vector<SynthTensor> ts;
  const std::vector<float> ones_h(kH, 1.0f);
  const std::vector<float> ones_hd(kHd, 1.0f);
  const std::vector<float> zeros_h(kH, 0.0f);

  add_bf16(ts, "talker.model.text_embedding.weight", {kTextV, kH}, make_normal_like_weights(kTextV * kH, 0.25f, st));
  add_bf16(ts, "talker.model.codec_embedding.weight", {kCodecV, kH}, make_normal_like_weights(kCodecV * kH, 0.25f, st));
  add_bf16(ts, "talker.codec_head.weight", {kCodecV, kH}, make_normal_like_weights(kCodecV * kH, 0.20f, st));
  add_f32(ts, "talker.model.norm.weight", {kH}, ones_h);

  // text_projection (preserved in BF16/F32).
  add_bf16(ts, "talker.text_projection.linear_fc1.weight", {kH, kH}, make_normal_like_weights(kH * kH, 0.12f, st));
  add_f32(ts, "talker.text_projection.linear_fc1.bias", {kH}, zeros_h);
  add_bf16(ts, "talker.text_projection.linear_fc2.weight", {kH, kH}, make_normal_like_weights(kH * kH, 0.12f, st));
  add_f32(ts, "talker.text_projection.linear_fc2.bias", {kH}, zeros_h);

  // 2 talker transformer layers (quantized linears + preserved norms).
  for (int32_t l = 0; l < kL; ++l) {
    const std::string p = "talker.model.layers." + std::to_string(l) + ".";
    add_f32(ts, p + "input_layernorm.weight", {kH}, ones_h);
    add_f32(ts, p + "post_attention_layernorm.weight", {kH}, ones_h);
    add_f32(ts, p + "self_attn.q_norm.weight", {kHd}, ones_hd);
    add_f32(ts, p + "self_attn.k_norm.weight", {kHd}, ones_hd);
    add_bf16(ts, p + "self_attn.q_proj.weight", {kHeads * kHd, kH}, make_normal_like_weights(kHeads * kHd * kH, 0.10f, st));
    add_bf16(ts, p + "self_attn.k_proj.weight", {kKvHeads * kHd, kH}, make_normal_like_weights(kKvHeads * kHd * kH, 0.10f, st));
    add_bf16(ts, p + "self_attn.v_proj.weight", {kKvHeads * kHd, kH}, make_normal_like_weights(kKvHeads * kHd * kH, 0.10f, st));
    add_bf16(ts, p + "self_attn.o_proj.weight", {kH, kHeads * kHd}, make_normal_like_weights(kH * kHeads * kHd, 0.10f, st));
    add_bf16(ts, p + "mlp.gate_proj.weight", {kF, kH}, make_normal_like_weights(kF * kH, 0.08f, st));
    add_bf16(ts, p + "mlp.up_proj.weight", {kF, kH}, make_normal_like_weights(kF * kH, 0.08f, st));
    add_bf16(ts, p + "mlp.down_proj.weight", {kH, kF}, make_normal_like_weights(kH * kF, 0.08f, st));
  }

  // code_predictor 1 layer (quantized linears) + codec_embedding / lm_head (preserved).
  {
    const std::string p = "talker.code_predictor.model.layers.0.";
    add_f32(ts, p + "input_layernorm.weight", {kH}, ones_h);
    add_f32(ts, p + "post_attention_layernorm.weight", {kH}, ones_h);
    add_f32(ts, p + "self_attn.q_norm.weight", {kHd}, ones_hd);
    add_f32(ts, p + "self_attn.k_norm.weight", {kHd}, ones_hd);
    add_bf16(ts, p + "self_attn.q_proj.weight", {kHeads * kHd, kH}, make_normal_like_weights(kHeads * kHd * kH, 0.10f, st));
    add_bf16(ts, p + "self_attn.k_proj.weight", {kKvHeads * kHd, kH}, make_normal_like_weights(kKvHeads * kHd * kH, 0.10f, st));
    add_bf16(ts, p + "self_attn.v_proj.weight", {kKvHeads * kHd, kH}, make_normal_like_weights(kKvHeads * kHd * kH, 0.10f, st));
    add_bf16(ts, p + "self_attn.o_proj.weight", {kH, kHeads * kHd}, make_normal_like_weights(kH * kHeads * kHd, 0.10f, st));
    add_bf16(ts, p + "mlp.gate_proj.weight", {kF, kH}, make_normal_like_weights(kF * kH, 0.08f, st));
    add_bf16(ts, p + "mlp.up_proj.weight", {kF, kH}, make_normal_like_weights(kF * kH, 0.08f, st));
    add_bf16(ts, p + "mlp.down_proj.weight", {kH, kF}, make_normal_like_weights(kH * kF, 0.08f, st));
    add_bf16(ts, "talker.code_predictor.model.codec_embedding.0.weight", {kCodecV, kH}, make_normal_like_weights(kCodecV * kH, 0.15f, st));
    add_bf16(ts, "talker.code_predictor.lm_head.0.weight", {kCodecV, kH}, make_normal_like_weights(kCodecV * kH, 0.15f, st));
  }

  // speaker_encoder (preserved in BF16/F32).
  add_bf16(ts, "speaker_encoder.blocks.0.conv.weight", {32, 16, 5}, make_normal_like_weights(32 * 16 * 5, 0.10f, st));
  add_f32(ts, "speaker_encoder.blocks.0.conv.bias", {32}, std::vector<float>(32, 0.01f));
  add_bf16(ts, "speaker_encoder.fc.weight", {kH, 32}, make_normal_like_weights(kH * 32, 0.10f, st));

  write_synthetic_safetensors(model_dir / "model.safetensors", ts);
}

void test_causal_mask_invariance(const fs::path& model_dir) {
  kps::keel::MuseSafetensorsArchive arch;
  std::string err;
  assert(arch.open_directory(model_dir, err));

  std::ifstream cfs(model_dir / "config.json");
  std::ostringstream ss;
  ss << cfs.rdbuf();
  bt::Qwen3TtsArchConfig cfg{};
  assert(bt::parse_qwen3_tts_config_json(ss.str(), cfg, err));

  std::unordered_map<std::string, std::vector<float>> bufs;
  bt::TalkerWeightView view{};
  for (const auto& [name, tv] : arch.tensors()) {
    std::vector<float> f32;
    assert(bt::detail::tensor_view_to_f32(tv, f32, err));
    auto [it, _] = bufs.emplace(name, std::move(f32));
    view.f32[name] = &it->second;
    view.shapes[name] = tv.shape;
  }

  const std::vector<int32_t> t1{1, 5, 11, 17, 23, 29};
  const std::vector<int32_t> c1{2, 4, 6, 8, 10, 12};
  std::vector<int32_t> t2 = t1;
  std::vector<int32_t> c2 = c1;
  t2[4] = 63;  // perturb future position 4
  c2[4] = 61;

  std::vector<float> h1, l1, h2, l2;
  assert(bt::forward_talker_causal_ar(view, cfg, t1, c1, h1, l1, err));
  assert(bt::forward_talker_causal_ar(view, cfg, t2, c2, h2, l2, err));

  // Positions 0..3 MUST be bit-exact 0.0-ULP identical (strict causal attention).
  const size_t prefix_elems = static_cast<size_t>(4) * static_cast<size_t>(cfg.codec_vocab_size);
  for (size_t i = 0u; i < prefix_elems; ++i) {
    assert(l1[i] == l2[i]);
  }
  // Position 4 MUST change.
  double diff_pos4 = 0.0;
  for (int32_t v = 0; v < cfg.codec_vocab_size; ++v) {
    diff_pos4 += std::fabs(l1[prefix_elems + static_cast<size_t>(v)] - l2[prefix_elems + static_cast<size_t>(v)]);
  }
  assert(diff_pos4 > 1e-4);
  std::printf("[PASS] Qwen3-TTS talker causal AR attention mask invariance (0.0-ULP prefix lock)\n");
}

}  // namespace

int main() {
  const fs::path tmp_root = fs::temp_directory_path() / "annul_biweave_tts_pack_test_tmp";
  std::error_code ec;
  fs::remove_all(tmp_root, ec);
  const fs::path model_dir = tmp_root / "model";
  const fs::path out_dir = tmp_root / "out";

  build_synthetic_qwen3_tts_model(model_dir);
  test_causal_mask_invariance(model_dir);

  bt::Qwen3TtsPackOptions opts{};
  opts.model_path = model_dir;
  opts.targets = {"q8_0", "t5p5"};
  opts.out_dir = out_dir;
  opts.beam_width = 32u;
  opts.num_threads = 2;
  opts.eval_seqs = 4;
  opts.eval_len = 12;
  opts.verify_gguf = true;

  bt::Qwen3TtsPackReport report{};
  std::string err;
  const bool ok = bt::run_qwen3_tts_fitq2_pack(opts, report, err);
  if (!ok) {
    std::cerr << "run_qwen3_tts_fitq2_pack failed: " << err << "\n";
  }
  assert(ok);
  assert(report.rows.size() == 2u);

  const auto& r_q8 = report.rows[0];
  const auto& r_t5p5 = report.rows[1];

  std::cout << bt::format_qwen3_tts_report_markdown(report);

  // Verify GGUF files exist and passed full round-trip verification.
  assert(r_q8.target == "q8_0" && r_q8.gguf_verified);
  assert(r_t5p5.target == "t5p5" && r_t5p5.gguf_verified);
  assert(fs::is_regular_file(out_dir / "qwen3_tts_1b7_q8_0.gguf"));
  assert(fs::is_regular_file(out_dir / "qwen3_tts_1b7_t5p5.gguf"));

  // Exact tensor count: 1 text_embedding + 2*7 talker linears + 1*7 code_predictor linears = 22 quantized.
  assert(r_q8.quantized_tensors == 22u);
  assert(r_t5p5.quantized_tensors == 22u);
  assert(r_q8.preserved_tensors > 0u && r_q8.preserved_tensors == r_t5p5.preserved_tensors);

  // Check GGUF header metadata & preservation invariants on both GGUF files.
  for (const auto& [fname, expected_q_dtype] : {
           std::pair<std::string, uint32_t>{"qwen3_tts_1b7_q8_0.gguf", df::kGgufTypeQ8_0},
           std::pair<std::string, uint32_t>{"qwen3_tts_1b7_t5p5.gguf", df::kGgufTypeI8}}) {
    df::GgufParsedFile gf{};
    assert(df::parse_gguf_header((out_dir / fname).string(), gf, err));
    assert(gf.kvs.at("general.architecture").str_val == "qwen3_tts");
    assert(gf.kvs.at("kps.biweave.format").str_val == "fitq2_qwen3_tts_v1");
    // Quantized tensors must have expected quantized dtype.
    assert(gf.tensors.at("talker.model.text_embedding.weight").dtype == expected_q_dtype);
    assert(gf.tensors.at("talker.model.layers.0.self_attn.q_proj.weight").dtype == expected_q_dtype);
    assert(gf.tensors.at("talker.model.layers.1.mlp.down_proj.weight").dtype == expected_q_dtype);
    assert(gf.tensors.at("talker.code_predictor.model.layers.0.mlp.gate_proj.weight").dtype == expected_q_dtype);
    // Preserved tensors must remain BF16/F32.
    assert(gf.tensors.at("speaker_encoder.blocks.0.conv.weight").dtype == df::kGgufTypeBF16);
    assert(gf.tensors.at("speaker_encoder.blocks.0.conv.bias").dtype == df::kGgufTypeF32);
    assert(gf.tensors.at("speaker_encoder.fc.weight").dtype == df::kGgufTypeBF16);
    assert(gf.tensors.at("talker.text_projection.linear_fc1.weight").dtype == df::kGgufTypeBF16);
    assert(gf.tensors.at("talker.text_projection.linear_fc1.bias").dtype == df::kGgufTypeF32);
    assert(gf.tensors.at("talker.codec_head.weight").dtype == df::kGgufTypeBF16);
    assert(gf.tensors.at("talker.model.codec_embedding.weight").dtype == df::kGgufTypeBF16);
    assert(gf.tensors.at("talker.model.norm.weight").dtype == df::kGgufTypeF32);
    assert(gf.tensors.at("talker.code_predictor.lm_head.0.weight").dtype == df::kGgufTypeBF16);
  }

  // Quality & compression assertions.
  assert(std::isfinite(r_q8.mean_kld) && r_q8.mean_kld < 1e-3);
  assert(r_q8.top1_match_pct >= 99.0);
  assert(r_q8.mean_cos > 0.9999);
  assert(r_q8.size_mib > 0.0 && r_q8.effective_bpw > 0.0);

  assert(std::isfinite(r_t5p5.mean_kld) && r_t5p5.mean_kld < 5e-2);
  assert(r_t5p5.mean_cos > 0.995);
  assert(r_t5p5.gguf_bytes < r_q8.gguf_bytes);
  assert(r_t5p5.effective_bpw < r_q8.effective_bpw);

  fs::remove_all(tmp_root, ec);
  std::printf("[PASS] annul_biweave_tts_pack_test (q8_0 mean_kld=%.2e top1=%.2f%% cos=%.6f | t5p5 mean_kld=%.2e bpw=%.3f)\n",
              r_q8.mean_kld, r_q8.top1_match_pct, r_q8.mean_cos, r_t5p5.mean_kld, r_t5p5.effective_bpw);
  return 0;
}
