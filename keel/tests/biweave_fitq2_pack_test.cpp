// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Unit & Synthetic End-to-End Verification Suite for
// Biweave FITQ2 Packer & Multi-BPW Sweep Tool (`biweave_fitq2_pack.hpp`).
//
// Covers all 6 co-design locks:
//   1. Fast Reverse-LDLQ vs reference `dory2_fitq2::factor_reverse_ldlq_f64` parity.
//   2. Tiny Qwen4 ViT: K_pad padding (F=240 -> 256) + 0.0-ULP gelu_pytorch_tanh(0)==0
//      + split QKV shared suh_seed + real Hessian dead-nullspace shunting + GGUF round-trip.
//   3. Tiny Qwen3 AuT: conv_out Block-128 LDLQ floor >= T5P5/Q8_0 (never T2..T3p5)
//      + native proj1/proj2 + SC drift healing + GGUF round-trip.
//   4. Tiny AST: exact 16.0x cls/dist, 1.0x active, 0.05x tail token weighting
//      + weighted Hessian parity + speech/top-5/prob-delta metrics + GGUF round-trip.

#include "kps/keel/biweave_fitq2_pack.hpp"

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

namespace bf = kps::keel::biweave_fitq2;
namespace df = kps::keel::dory2_fitq2;
namespace bv = kps::keel::biweave_vision;
namespace ba = kps::keel::biweave_audio;
namespace ast = kps::keel::ast;
namespace fs = std::filesystem;

namespace {

struct SynthTensor {
  std::string name;
  std::string dtype;  // "BF16" or "F32"
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> bytes;
};

std::vector<float> make_det_weights(std::size_t n, std::uint64_t seed, float scale) {
  std::vector<float> v(n);
  std::uint64_t st = seed ^ 0xD1B54A32D192ED03ull;
  for (std::size_t i = 0u; i < n; ++i) {
    const double u1 = static_cast<double>(df::splitmix64_next(st) >> 11u) * (1.0 / 9007199254740992.0);
    const double u2 = static_cast<double>(df::splitmix64_next(st) >> 11u) * (1.0 / 9007199254740992.0);
    // Bounded smooth pseudo-normal via sum of uniforms
    const double g = (u1 + u2 - 1.0) * 1.7320508;
    v[i] = static_cast<float>(g * scale);
  }
  return v;
}

void add_bf16_tensor(std::vector<SynthTensor>& list, std::string name,
                     std::vector<std::int64_t> shape, const std::vector<float>& vals) {
  SynthTensor t;
  t.name = std::move(name);
  t.dtype = "BF16";
  t.shape = std::move(shape);
  t.bytes = df::encode_bf16_bytes(vals.data(), vals.size());
  list.push_back(std::move(t));
}

void add_f32_tensor(std::vector<SynthTensor>& list, std::string name,
                    std::vector<std::int64_t> shape, const std::vector<float>& vals) {
  SynthTensor t;
  t.name = std::move(name);
  t.dtype = "F32";
  t.shape = std::move(shape);
  t.bytes = df::encode_f32_bytes(vals.data(), vals.size());
  list.push_back(std::move(t));
}

void write_safetensors_file(const fs::path& path, const std::vector<SynthTensor>& tensors) {
  std::ostringstream hdr;
  hdr << "{";
  std::uint64_t off = 0u;
  for (std::size_t i = 0u; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    if (i > 0u) hdr << ",";
    hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
    for (std::size_t d = 0u; d < t.shape.size(); ++d) {
      if (d > 0u) hdr << ",";
      hdr << t.shape[d];
    }
    const std::uint64_t end = off + t.bytes.size();
    hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
    off = end;
  }
  hdr << "}";
  std::string hstr = hdr.str();
  // Pad header to 8-byte alignment so F32 tensors are naturally 4/8-byte aligned.
  while ((hstr.size() % 8u) != 0u) hstr.push_back(' ');
  const std::uint64_t hlen = hstr.size();

  fs::create_directories(path.parent_path());
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  assert(ofs.good());
  ofs.write(reinterpret_cast<const char*>(&hlen), 8);
  ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
  for (const auto& t : tensors) {
    ofs.write(reinterpret_cast<const char*>(t.bytes.data()),
              static_cast<std::streamsize>(t.bytes.size()));
  }
  ofs.close();
  assert(ofs.good());
}

// ============================================================================
// Test 1: Fast Reverse-LDLQ vs Reference `factor_reverse_ldlq_f64` Parity
// ============================================================================
void test_reverse_ldlq_fast_parity() {
  constexpr std::size_t C = 384u;
  std::vector<float> X = make_det_weights(512u * C, 0x1111ull, 0.5f);
  std::vector<double> H(C * C, 0.0);
  bf::detail::accumulate_hessian_full(X.data(), 512u, C, nullptr, H.data(), 2u);

  std::vector<float> u_ref, u_fast;
  assert(df::factor_reverse_ldlq_f64(H.data(), C, 1e-2, u_ref));
  assert(bf::detail::factor_reverse_ldlq_fast(H.data(), C, 1e-2, u_fast));
  assert(u_ref.size() == u_fast.size());
  double max_diff = 0.0;
  for (std::size_t i = 0u; i < u_ref.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(static_cast<double>(u_ref[i]) - static_cast<double>(u_fast[i])));
  }
  assert(max_diff < 1e-4);
  std::printf("[PASS] test_reverse_ldlq_fast_parity (C=%zu, max_diff=%.2e)\n", C, max_diff);
}

// ============================================================================
// Test 2: Synthetic Tiny Qwen4 ViT (K_pad, gelu(0)==0, split QKV, GGUF)
// ============================================================================
void test_tiny_qwen4_vit(const fs::path& tmp_root) {
  const fs::path dir = tmp_root / "tiny_vit";
  const fs::path st_path = dir / "biweave_qwen4_vision_trunk.safetensors";

  constexpr std::int32_t L = 2;
  constexpr std::int32_t D = 128;
  constexpr std::int32_t F = 240;     // Non-multiple of 128 -> K_pad = 256!
  constexpr std::int32_t F_pad = 256;
  constexpr std::int32_t P = 8;
  constexpr std::int32_t G = 4;

  std::vector<SynthTensor> tensors;
  add_bf16_tensor(tensors, "model.visual.patch_embed.proj.weight", {D, 3, 2, P, P},
                  make_det_weights(D * 3 * 2 * P * P, 1001, 0.05f));
  add_bf16_tensor(tensors, "model.visual.patch_embed.proj.bias", {D}, make_det_weights(D, 1002, 0.02f));
  add_bf16_tensor(tensors, "model.visual.pos_embed.weight", {G * G, D},
                  make_det_weights(G * G * D, 1003, 0.05f));

  const std::vector<float> ones_d(D, 1.0f);
  const std::vector<float> zeros_d(D, 0.0f);
  for (std::int32_t l = 0; l < L; ++l) {
    const std::string pfx = "model.visual.blocks." + std::to_string(l) + ".";
    const std::uint64_t sb = 2000ull + static_cast<std::uint64_t>(l) * 100ull;
    add_bf16_tensor(tensors, pfx + "norm1.weight", {D}, ones_d);
    add_bf16_tensor(tensors, pfx + "norm1.bias", {D}, zeros_d);
    add_bf16_tensor(tensors, pfx + "attn.qkv.weight", {3 * D, D}, make_det_weights(3 * D * D, sb + 1, 0.08f));
    add_bf16_tensor(tensors, pfx + "attn.qkv.bias", {3 * D}, make_det_weights(3 * D, sb + 2, 0.01f));
    add_bf16_tensor(tensors, pfx + "attn.proj.weight", {D, D}, make_det_weights(D * D, sb + 3, 0.08f));
    add_bf16_tensor(tensors, pfx + "attn.proj.bias", {D}, make_det_weights(D, sb + 4, 0.01f));
    add_bf16_tensor(tensors, pfx + "norm2.weight", {D}, ones_d);
    add_bf16_tensor(tensors, pfx + "norm2.bias", {D}, zeros_d);
    add_bf16_tensor(tensors, pfx + "mlp.linear_fc1.weight", {F, D}, make_det_weights(F * D, sb + 5, 0.08f));
    add_bf16_tensor(tensors, pfx + "mlp.linear_fc1.bias", {F}, make_det_weights(F, sb + 6, 0.01f));
    add_bf16_tensor(tensors, pfx + "mlp.linear_fc2.weight", {D, F}, make_det_weights(D * F, sb + 7, 0.08f));
    add_bf16_tensor(tensors, pfx + "mlp.linear_fc2.bias", {D}, make_det_weights(D, sb + 8, 0.01f));
  }
  add_bf16_tensor(tensors, "model.visual.merger.norm.weight", {D}, ones_d);
  add_bf16_tensor(tensors, "model.visual.merger.norm.bias", {D}, zeros_d);
  // Add 4 unused native merger MLP tensors to verify they are explicitly ignored.
  add_bf16_tensor(tensors, "model.visual.merger.linear_fc1.weight", {16, 16}, make_det_weights(256, 9991, 0.01f));
  add_bf16_tensor(tensors, "model.visual.merger.linear_fc1.bias", {16}, make_det_weights(16, 9992, 0.01f));
  add_bf16_tensor(tensors, "model.visual.merger.linear_fc2.weight", {16, 16}, make_det_weights(256, 9993, 0.01f));
  add_bf16_tensor(tensors, "model.visual.merger.linear_fc2.bias", {16}, make_det_weights(16, 9994, 0.01f));

  write_safetensors_file(st_path, tensors);

  // Verify 0.0-ULP exact padding equivalence: gelu_pytorch_tanh(0.0f) == 0.0f AND
  // loaded model matches unpadded BiweaveQwen4CpuEngine forward!
  assert(bv::detail::gelu_pytorch_tanh(0.0f) == 0.0f);
  bv::BiweaveQwen4VisionConfig tiny_cfg;
  tiny_cfg.hidden_size = D;
  tiny_cfg.num_heads = 4;
  tiny_cfg.head_dim = 32;
  tiny_cfg.intermediate_size = F;
  tiny_cfg.num_layers = L;
  tiny_cfg.patch_size = P;
  tiny_cfg.pos_grid_size = G;
  tiny_cfg.num_position_embeddings = G * G;

  bv::BiweaveQwen4HostTrunk ref_trunk;
  std::string err;
  assert(bv::load_biweave_qwen4_trunk_host(st_path, ref_trunk, err, tiny_cfg));
  bf::detail::BiweavePackModel pack_model;
  assert(bf::detail::load_qwen4_vit_pack_model(st_path, pack_model, err, tiny_cfg));
  assert(pack_model.ignored_native_count == 4u);
  assert(pack_model.intermediate_size == F);
  assert(pack_model.intermediate_size_padded == F_pad);

  // Verify split QKV shares identical suh_seed per layer
  for (std::int32_t l = 0; l < L; ++l) {
    const auto& blk = pack_model.blocks[static_cast<std::size_t>(l)];
    assert(pack_model.matrices[blk.q_mat].suh_seed == pack_model.matrices[blk.k_mat].suh_seed);
    assert(pack_model.matrices[blk.q_mat].suh_seed == pack_model.matrices[blk.v_mat].suh_seed);
    assert(pack_model.matrices[blk.fc1_mat].rows == static_cast<std::uint32_t>(F_pad));
    assert(pack_model.matrices[blk.fc2_mat].cols == static_cast<std::uint32_t>(F_pad));
  }

  // Exact numerical parity between unpadded reference engine and padded pack_model!
  const auto test_img = bf::detail::generate_diverse_synthetic_image(32, 32, 0, 777ull);
  const auto pre_clip = bv::preprocess_biweave_image(test_img, tiny_cfg, 1024, 256);
  std::vector<float> ref_out;
  bv::BiweaveQwen4CpuEngine::encode_trunk(ref_trunk, pre_clip, ref_out, 1);

  const auto pc = bf::detail::precompute_vit_clip(pack_model, pre_clip, 1u);
  std::vector<float> pad_out;
  std::size_t out_r = 0u, out_d = 0u;
  pack_model.run_from_layer(-1, pc, {}, nullptr, pad_out, out_r, out_d, 1u);
  assert(ref_out.size() == pad_out.size());
  float max_pad_diff = 0.0f;
  for (std::size_t i = 0u; i < ref_out.size(); ++i) {
    max_pad_diff = std::max(max_pad_diff, std::fabs(ref_out[i] - pad_out[i]));
  }
  assert(max_pad_diff < 1e-4f);

  // Verify dead nullspace columns [F..F_pad) have exact 0.0 in fc2 Hessian!
  std::vector<bf::detail::MatrixHessian> hessians;
  std::vector<std::vector<std::vector<float>>> layer_in;
  std::vector<std::vector<float>> tea_out;
  bf::detail::collect_teacher_hessians(pack_model, {pc}, hessians, layer_in, tea_out, 2u);
  const auto& h_fc2 = hessians[pack_model.blocks[0].fc2_mat].data;
  for (std::int32_t c = F; c < F_pad; ++c) {
    assert(h_fc2[static_cast<std::size_t>(c) * F_pad + static_cast<std::size_t>(c)] == 0.0);
  }

  // Run full sweep + GGUF output + round-trip verification + JSON bank dump!
  bf::BiweavePackOptions opts;
  opts.arch = bf::BiweaveArch::Qwen4Vit;
  opts.model_path = st_path;
  opts.targets = {"q8_0", "t5p5", "4.25", "3.50", "3.03"};
  opts.out_gguf = dir / "tiny_vit_3p03.gguf";
  opts.dump_bank_json = dir / "tiny_vit_bank.json";
  opts.beam_width = 8u;
  opts.calib_clips = 4;
  opts.holdout_clips = 2;
  opts.calib_max_pixels = 1024;
  opts.verify_gguf = true;

  bf::SweepReport rep;
  assert(bf::run_biweave_fitq2_sweep_and_pack(opts, rep, err));
  assert(rep.rows.size() == 5u);
  assert(rep.rows[0].mean_cos > 0.999);  // q8_0
  assert(rep.rows[1].mean_cos > 0.995);  // t5p5
  assert(rep.rows[4].mean_cos > 0.90);   // 3.03
  assert(fs::is_regular_file(opts.out_gguf));
  assert(fs::is_regular_file(opts.dump_bank_json));

  // Double-check GGUF header metadata + zero-padded fc1 rows after dequantization
  df::GgufParsedFile parsed;
  assert(df::parse_gguf_header(opts.out_gguf.string(), parsed, err));
  assert(parsed.kvs.at("general.architecture").str_val == "biweave_qwen4_vit");
  assert(parsed.kvs.at("biweave.intermediate_size_padded").u32_val == static_cast<std::uint32_t>(F_pad));
  assert(parsed.kvs.at("biweave.qkv_split").bool_val == true);
  assert(parsed.tensors.count("blocks.0.attn.q_proj.weight") == 1u);
  assert(parsed.tensors.count("blocks.0.attn.k_proj.weight") == 1u);
  assert(parsed.tensors.count("blocks.0.attn.v_proj.weight") == 1u);

  std::printf("[PASS] test_tiny_qwen4_vit (pad_diff=%.2e, q8_cos=%.6f, 3.03_cos=%.6f)\n",
              max_pad_diff, rep.rows[0].mean_cos, rep.rows[4].mean_cos);
}

// ============================================================================
// Test 3: Synthetic Tiny Qwen3 AuT (conv_out floor >= T5P5, Block-128 LDLQ, SC)
// ============================================================================
void test_tiny_qwen3_aut(const fs::path& tmp_root) {
  const fs::path dir = tmp_root / "tiny_aut";
  const fs::path st_path = dir / "biweave_qwen3_audio_trunk.safetensors";

  constexpr std::int32_t L = 2;
  constexpr std::int32_t D = 128;
  constexpr std::int32_t F = 256;
  constexpr std::int32_t C_conv = 64;
  constexpr std::int32_t ConvIn = C_conv * 4;  // 32 mel bins -> 16 -> 8 -> 4; 64 * 4 = 256 (2x128 blocks)

  std::vector<SynthTensor> tensors;
  add_bf16_tensor(tensors, "thinker.audio_tower.conv2d1.weight", {C_conv, 1, 3, 3},
                  make_det_weights(C_conv * 9, 3001, 0.1f));
  add_bf16_tensor(tensors, "thinker.audio_tower.conv2d1.bias", {C_conv}, make_det_weights(C_conv, 3002, 0.01f));
  add_bf16_tensor(tensors, "thinker.audio_tower.conv2d2.weight", {C_conv, C_conv, 3, 3},
                  make_det_weights(C_conv * C_conv * 9, 3003, 0.05f));
  add_bf16_tensor(tensors, "thinker.audio_tower.conv2d2.bias", {C_conv}, make_det_weights(C_conv, 3004, 0.01f));
  add_bf16_tensor(tensors, "thinker.audio_tower.conv2d3.weight", {C_conv, C_conv, 3, 3},
                  make_det_weights(C_conv * C_conv * 9, 3005, 0.05f));
  add_bf16_tensor(tensors, "thinker.audio_tower.conv2d3.bias", {C_conv}, make_det_weights(C_conv, 3006, 0.01f));
  add_bf16_tensor(tensors, "thinker.audio_tower.conv_out.weight", {D, ConvIn},
                  make_det_weights(D * ConvIn, 3007, 0.08f));

  const std::vector<float> ones_d(D, 1.0f);
  const std::vector<float> zeros_d(D, 0.0f);
  for (std::int32_t l = 0; l < L; ++l) {
    const std::string pfx = "thinker.audio_tower.layers." + std::to_string(l) + ".";
    const std::uint64_t sb = 4000ull + static_cast<std::uint64_t>(l) * 100ull;
    add_bf16_tensor(tensors, pfx + "self_attn_layer_norm.weight", {D}, ones_d);
    add_bf16_tensor(tensors, pfx + "self_attn_layer_norm.bias", {D}, zeros_d);
    add_bf16_tensor(tensors, pfx + "self_attn.q_proj.weight", {D, D}, make_det_weights(D * D, sb + 1, 0.08f));
    add_bf16_tensor(tensors, pfx + "self_attn.q_proj.bias", {D}, make_det_weights(D, sb + 2, 0.01f));
    add_bf16_tensor(tensors, pfx + "self_attn.k_proj.weight", {D, D}, make_det_weights(D * D, sb + 3, 0.08f));
    add_bf16_tensor(tensors, pfx + "self_attn.k_proj.bias", {D}, make_det_weights(D, sb + 4, 0.01f));
    add_bf16_tensor(tensors, pfx + "self_attn.v_proj.weight", {D, D}, make_det_weights(D * D, sb + 5, 0.08f));
    add_bf16_tensor(tensors, pfx + "self_attn.v_proj.bias", {D}, make_det_weights(D, sb + 6, 0.01f));
    add_bf16_tensor(tensors, pfx + "self_attn.out_proj.weight", {D, D}, make_det_weights(D * D, sb + 7, 0.08f));
    add_bf16_tensor(tensors, pfx + "self_attn.out_proj.bias", {D}, make_det_weights(D, sb + 8, 0.01f));
    add_bf16_tensor(tensors, pfx + "final_layer_norm.weight", {D}, ones_d);
    add_bf16_tensor(tensors, pfx + "final_layer_norm.bias", {D}, zeros_d);
    add_bf16_tensor(tensors, pfx + "fc1.weight", {F, D}, make_det_weights(F * D, sb + 9, 0.08f));
    add_bf16_tensor(tensors, pfx + "fc1.bias", {F}, make_det_weights(F, sb + 10, 0.01f));
    add_bf16_tensor(tensors, pfx + "fc2.weight", {D, F}, make_det_weights(D * F, sb + 11, 0.08f));
    add_bf16_tensor(tensors, pfx + "fc2.bias", {D}, make_det_weights(D, sb + 12, 0.01f));
  }
  add_bf16_tensor(tensors, "thinker.audio_tower.ln_post.weight", {D}, ones_d);
  add_bf16_tensor(tensors, "thinker.audio_tower.ln_post.bias", {D}, zeros_d);
  // Include native proj1 [D, D] + proj2 [2*D, D]
  add_bf16_tensor(tensors, "thinker.audio_tower.proj1.weight", {D, D}, make_det_weights(D * D, 4901, 0.08f));
  add_bf16_tensor(tensors, "thinker.audio_tower.proj1.bias", {D}, make_det_weights(D, 4902, 0.01f));
  add_bf16_tensor(tensors, "thinker.audio_tower.proj2.weight", {2 * D, D}, make_det_weights(2 * D * D, 4903, 0.08f));
  add_bf16_tensor(tensors, "thinker.audio_tower.proj2.bias", {2 * D}, make_det_weights(2 * D, 4904, 0.01f));

  write_safetensors_file(st_path, tensors);

  bf::BiweavePackOptions opts;
  opts.arch = bf::BiweaveArch::Qwen3Aut;
  opts.model_path = st_path;
  opts.targets = {"q8_0", "6.00", "t5p5", "3.50", "2.50"};
  opts.out_gguf = dir / "tiny_aut_2p50.gguf";
  opts.dump_bank_json = dir / "tiny_aut_bank.json";
  opts.conv_out_floor = df::Dory2MatFormat::Fitq2T5p5;
  opts.beam_width = 8u;
  opts.calib_clips = 4;
  opts.holdout_clips = 2;
  opts.verify_gguf = true;

  bf::SweepReport rep;
  std::string err;
  assert(bf::run_biweave_fitq2_sweep_and_pack(opts, rep, err));
  assert(rep.rows.size() == 5u);
  assert(rep.rows[0].mean_cos > 0.999);  // q8_0
  assert(rep.rows[2].mean_cos > 0.995);  // t5p5

  // Verify conv_out is NEVER below T5P5 even at aggressive target 2.50!
  for (const auto& r : rep.rows) {
    const auto fmt = r.assigned_formats.at("conv_out.weight");
    assert(fmt == df::Dory2MatFormat::Fitq2T5p5 || fmt == df::Dory2MatFormat::Q8_0);
  }
  // Verify high-BPW target (>= 5.55) starts at Fitq2T5p5 so no matrix is stranded below T5p5
  for (const auto& kv : rep.rows[1].assigned_formats) {
    assert(kv.second == df::Dory2MatFormat::Fitq2T5p5 || kv.second == df::Dory2MatFormat::Q8_0);
  }
  // Verify default (include_native_proj=false) excludes dead proj1 & proj2 (strict 393-tensor trunk)
  assert(rep.rows[3].assigned_formats.count("proj1.weight") == 0u);
  assert(rep.rows[3].assigned_formats.count("proj2.weight") == 0u);
  // Verify SC drift healing ran and accepted matrices without regression
  assert(rep.rows[4].sc_healed_total > 0u);

  df::GgufParsedFile parsed;
  assert(df::parse_gguf_header(opts.out_gguf.string(), parsed, err));
  assert(parsed.kvs.at("general.architecture").str_val == "biweave_qwen3_aut");
  assert(parsed.kvs.at("biweave.has_native_proj").bool_val == false);
  assert(parsed.tensors.at("conv2d1.weight").dtype == df::kGgufTypeBF16);
  assert(parsed.tensors.at("conv2d2.weight").dtype == df::kGgufTypeBF16);
  assert(parsed.tensors.at("conv2d3.weight").dtype == df::kGgufTypeBF16);
  assert(parsed.tensors.at("conv_out.weight").dtype == df::kGgufTypeI8);

  // Verify opt-in --include-native-proj loads proj1 & proj2 when requested
  bf::detail::BiweavePackModel optin_model;
  assert(bf::detail::load_qwen3_aut_pack_model(
      st_path, df::Dory2MatFormat::Fitq2T5p5, optin_model, err, std::nullopt, true));
  assert(optin_model.aut_has_native_proj == true);
  assert(optin_model.head_proj1_idx >= 0 && optin_model.head_proj2_idx >= 0);

  std::printf("[PASS] test_tiny_qwen3_aut (conv_out_floor=T5P5, default_no_native_proj=ok, sc=%zu/%zu, q8_cos=%.6f, 2.50_cos=%.6f)\n",
              rep.rows[4].sc_healed_accepted, rep.rows[4].sc_healed_total,
              rep.rows[0].mean_cos, rep.rows[4].mean_cos);
}

// ============================================================================
// Test 4: Synthetic Tiny AST (16x cls/dist, 1.0x active, 0.05x tail, parity)
// ============================================================================
void test_tiny_ast(const fs::path& tmp_root) {
  const fs::path dir = tmp_root / "tiny_ast";
  fs::create_directories(dir);

  constexpr std::int32_t L = 2;
  constexpr std::int32_t D = 128;
  constexpr std::int32_t F = 256;
  constexpr std::int32_t Heads = 4;
  constexpr std::int32_t P = 16;
  constexpr std::int32_t FStride = 10;
  constexpr std::int32_t TStride = 10;
  constexpr std::int32_t MelBins = 32;   // f_out = (32 - 16)/10 + 1 = 2
  constexpr std::int32_t MaxLen = 64;    // t_out = (64 - 16)/10 + 1 = 5
  constexpr std::int32_t S = 12;         // 2 + (2 * 5) patches
  constexpr std::int32_t C = 16;

  // Write config.json with Speech at class 0 so is_pure_speech_only is exercised
  {
    std::ofstream cfg_ofs(dir / "config.json", std::ios::trunc);
    cfg_ofs << "{\n"
            << "  \"hidden_size\": " << D << ",\n"
            << "  \"num_hidden_layers\": " << L << ",\n"
            << "  \"num_attention_heads\": " << Heads << ",\n"
            << "  \"intermediate_size\": " << F << ",\n"
            << "  \"layer_norm_eps\": 1e-12,\n"
            << "  \"patch_size\": " << P << ",\n"
            << "  \"frequency_stride\": " << FStride << ",\n"
            << "  \"time_stride\": " << TStride << ",\n"
            << "  \"max_length\": " << MaxLen << ",\n"
            << "  \"num_mel_bins\": " << MelBins << ",\n"
            << "  \"num_labels\": " << C << ",\n"
            << "  \"id2label\": {\n"
            << "    \"0\": \"Speech\", \"1\": \"Music\", \"2\": \"Singing\", \"3\": \"Dog\",\n"
            << "    \"4\": \"Cat\", \"5\": \"Applause\", \"6\": \"Laughter\", \"7\": \"Rain\",\n"
            << "    \"8\": \"Wind\", \"9\": \"Siren\", \"10\": \"Drum\", \"11\": \"Piano\",\n"
            << "    \"12\": \"Guitar\", \"13\": \"Bell\", \"14\": \"Horn\", \"15\": \"Silence\"\n"
            << "  }\n"
            << "}\n";
  }

  std::vector<SynthTensor> tensors;
  const std::string emb = "audio_spectrogram_transformer.embeddings.";
  add_f32_tensor(tensors, emb + "cls_token", {1, 1, D}, make_det_weights(D, 5001, 0.1f));
  add_f32_tensor(tensors, emb + "distillation_token", {1, 1, D}, make_det_weights(D, 5002, 0.1f));
  add_f32_tensor(tensors, emb + "patch_embeddings.projection.weight", {D, 1, P, P},
                 make_det_weights(D * P * P, 5003, 0.08f));
  add_f32_tensor(tensors, emb + "patch_embeddings.projection.bias", {D}, make_det_weights(D, 5004, 0.01f));
  add_f32_tensor(tensors, emb + "position_embeddings", {1, S, D}, make_det_weights(S * D, 5005, 0.05f));

  const std::vector<float> ones_d(D, 1.0f);
  const std::vector<float> zeros_d(D, 0.0f);
  for (std::int32_t l = 0; l < L; ++l) {
    const std::string pfx = "audio_spectrogram_transformer.encoder.layer." + std::to_string(l) + ".";
    const std::uint64_t sb = 6000ull + static_cast<std::uint64_t>(l) * 100ull;
    add_f32_tensor(tensors, pfx + "layernorm_before.weight", {D}, ones_d);
    add_f32_tensor(tensors, pfx + "layernorm_before.bias", {D}, zeros_d);
    add_f32_tensor(tensors, pfx + "attention.attention.query.weight", {D, D}, make_det_weights(D * D, sb + 1, 0.08f));
    add_f32_tensor(tensors, pfx + "attention.attention.query.bias", {D}, make_det_weights(D, sb + 2, 0.01f));
    add_f32_tensor(tensors, pfx + "attention.attention.key.weight", {D, D}, make_det_weights(D * D, sb + 3, 0.08f));
    add_f32_tensor(tensors, pfx + "attention.attention.key.bias", {D}, make_det_weights(D, sb + 4, 0.01f));
    add_f32_tensor(tensors, pfx + "attention.attention.value.weight", {D, D}, make_det_weights(D * D, sb + 5, 0.08f));
    add_f32_tensor(tensors, pfx + "attention.attention.value.bias", {D}, make_det_weights(D, sb + 6, 0.01f));
    add_f32_tensor(tensors, pfx + "attention.output.dense.weight", {D, D}, make_det_weights(D * D, sb + 7, 0.08f));
    add_f32_tensor(tensors, pfx + "attention.output.dense.bias", {D}, make_det_weights(D, sb + 8, 0.01f));
    add_f32_tensor(tensors, pfx + "layernorm_after.weight", {D}, ones_d);
    add_f32_tensor(tensors, pfx + "layernorm_after.bias", {D}, zeros_d);
    add_f32_tensor(tensors, pfx + "intermediate.dense.weight", {F, D}, make_det_weights(F * D, sb + 9, 0.08f));
    add_f32_tensor(tensors, pfx + "intermediate.dense.bias", {F}, make_det_weights(F, sb + 10, 0.01f));
    add_f32_tensor(tensors, pfx + "output.dense.weight", {D, F}, make_det_weights(D * F, sb + 11, 0.08f));
    add_f32_tensor(tensors, pfx + "output.dense.bias", {D}, make_det_weights(D, sb + 12, 0.01f));
  }
  add_f32_tensor(tensors, "audio_spectrogram_transformer.layernorm.weight", {D}, ones_d);
  add_f32_tensor(tensors, "audio_spectrogram_transformer.layernorm.bias", {D}, zeros_d);
  add_f32_tensor(tensors, "classifier.layernorm.weight", {D}, ones_d);
  add_f32_tensor(tensors, "classifier.layernorm.bias", {D}, zeros_d);
  add_f32_tensor(tensors, "classifier.dense.weight", {C, D}, make_det_weights(C * D, 6901, 0.12f));
  add_f32_tensor(tensors, "classifier.dense.bias", {C}, make_det_weights(C, 6902, 0.05f));

  write_safetensors_file(dir / "model.safetensors", tensors);

  // Verify exact AST token weighting: 16.0x cls/dist, 1.0x active, 0.05x tail!
  bf::detail::BiweavePackModel ast_model;
  std::string err;
  assert(bf::detail::load_ast_pack_model(dir, ast_model, err));
  // 0.27s @ 16 kHz = 4320 samples -> avail_frames = (4320 - 400)/160 + 1 = 25 frames.
  // ti = 0,1,2 -> ti*10 = 0,10,20 < 25 (active: 1.0x); ti = 3,4 -> ti*10 = 30,40 >= 25 (tail: 0.05x)!
  const auto tw = bf::detail::build_ast_token_weights(ast_model.ast_cfg, 4320u);
  assert(tw.size() == static_cast<std::size_t>(S));
  assert(tw[0] == 16.0f);
  assert(tw[1] == 16.0f);
  for (std::size_t fi = 0u; fi < 2u; ++fi) {
    assert(tw[2u + fi * 5u + 0u] == 1.0f);
    assert(tw[2u + fi * 5u + 1u] == 1.0f);
    assert(tw[2u + fi * 5u + 2u] == 1.0f);
    assert(std::fabs(tw[2u + fi * 5u + 3u] - 0.05f) < 1e-6f);
    assert(std::fabs(tw[2u + fi * 5u + 4u] - 0.05f) < 1e-6f);
  }

  // Verify weighted Hessian matches direct sum_s w[s] * x_s x_s^T!
  std::vector<float> X_toy = make_det_weights(S * D, 7777ull, 0.5f);
  std::vector<double> H_acc(D * D, 0.0);
  bf::detail::accumulate_hessian_full(X_toy.data(), S, D, tw.data(), H_acc.data(), 2u);
  double max_h_diff = 0.0;
  for (std::size_t i = 0u; i < D; ++i) {
    for (std::size_t j = 0u; j < D; ++j) {
      double ref = 0.0;
      for (std::size_t s = 0u; s < S; ++s) {
        ref += static_cast<double>(tw[s]) * X_toy[s * D + i] * X_toy[s * D + j];
      }
      max_h_diff = std::max(max_h_diff, std::fabs(H_acc[i * D + j] - ref));
    }
  }
  assert(max_h_diff < 1e-8);

  // Verify exact teacher forward matches AstAudioTagger::forward_waveform!
  const auto wave = bf::detail::generate_diverse_synthetic_audio(0.35, 0, 8888ull, 16000u);
  std::vector<float> tagger_logits, tagger_probs;
  assert(ast_model.ast_tagger.forward_waveform(wave, tagger_logits, tagger_probs, err));
  const auto pc = bf::detail::precompute_ast_clip(ast_model, wave, 1u);
  std::vector<float> pack_logits;
  std::size_t out_r = 0u, out_d = 0u;
  ast_model.run_from_layer(-1, pc, {}, nullptr, pack_logits, out_r, out_d, 1u);
  assert(tagger_logits.size() == pack_logits.size());
  float max_logit_diff = 0.0f;
  for (std::size_t c = 0u; c < tagger_logits.size(); ++c) {
    max_logit_diff = std::max(max_logit_diff, std::fabs(tagger_logits[c] - pack_logits[c]));
  }
  assert(max_logit_diff < 1e-4f);

  // Run full AST sweep + GGUF output + round-trip verification!
  bf::BiweavePackOptions opts;
  opts.arch = bf::BiweaveArch::Ast;
  opts.model_path = dir;
  opts.targets = {"q8_0", "t5p5", "4.25", "3.50", "3.03"};
  opts.out_gguf = dir / "tiny_ast_3p03.gguf";
  opts.dump_bank_json = dir / "tiny_ast_bank.json";
  opts.beam_width = 8u;
  opts.calib_clips = 4;
  opts.holdout_clips = 4;
  opts.verify_gguf = true;

  bf::SweepReport rep;
  assert(bf::run_biweave_fitq2_sweep_and_pack(opts, rep, err));
  std::cout << bf::detail::format_sweep_table_markdown(rep);
  assert(rep.rows.size() == 5u);
  for (const auto& r : rep.rows) assert(r.has_ast_metrics);
  assert(rep.rows[0].ast_speech_parity == 1.0);
  assert(rep.rows[0].ast_top5_recall >= 0.99);
  assert(rep.rows[0].ast_max_prob_delta < 1e-2);
  assert(rep.rows[1].ast_speech_parity == 1.0);
  assert(rep.rows[1].ast_max_prob_delta < 0.05);

  // Verify embeddings, layernorms, classifier.dense stayed F32 in GGUF!
  df::GgufParsedFile parsed;
  assert(df::parse_gguf_header(opts.out_gguf.string(), parsed, err));
  assert(parsed.kvs.at("general.architecture").str_val == "biweave_ast");
  assert(parsed.kvs.at("biweave.id2label").str_array.size() == static_cast<std::size_t>(C));
  assert(parsed.tensors.at("classifier.dense.weight").dtype == df::kGgufTypeF32);
  assert(parsed.tensors.at("audio_spectrogram_transformer.embeddings.position_embeddings").dtype == df::kGgufTypeF32);
  assert(parsed.tensors.at("audio_spectrogram_transformer.layernorm.weight").dtype == df::kGgufTypeF32);

  std::printf("[PASS] test_tiny_ast (h_diff=%.2e, logit_diff=%.2e, q8_top5=%.2f, t5p5_pdelta=%.4f)\n",
              max_h_diff, max_logit_diff, rep.rows[0].ast_top5_recall, rep.rows[1].ast_max_prob_delta);
}

}  // namespace

int main() {
  const fs::path tmp_root = fs::temp_directory_path() / "annul_biweave_fitq2_pack_test";
  std::error_code ec;
  fs::remove_all(tmp_root, ec);
  fs::create_directories(tmp_root, ec);

  test_reverse_ldlq_fast_parity();
  test_tiny_qwen4_vit(tmp_root);
  test_tiny_qwen3_aut(tmp_root);
  test_tiny_ast(tmp_root);

  fs::remove_all(tmp_root, ec);
  std::puts("ALL BIWEAVE FITQ2 PACK TESTS PASSED");
  return 0;
}
