// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Bit-exact parity & VRAM-reduction test for Catalyst-CUDA GPU layer offloading
// with K-slot async H2D lookahead ("hot warming ahead") and immediate ring-slot
// release behind across MXFP4, BF16, and Mix-A FITQ2 GGUF formats.

#include "muse_tiny_model.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace kps::keel;
using namespace kps::keel::muse_test;

namespace {

#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA

// Build an 8-layer synthetic Muse Glimmer safetensors model (6 SWA + 2 Full layers)
// so K=3 staging ring wraps >2x when gpu_layers=1 or gpu_layers=0.
void build_synthetic_muse_8l(
    MuseGlimmerArchConfig& arch,
    std::vector<uint8_t>& blob,
    int32_t vocab = 256) {
  arch = MuseGlimmerArchConfig{};
  arch.dim = 256;
  arch.intermediate_size = 512;
  arch.n_layers = 8;
  arch.n_heads = 16;
  arch.n_kv_heads = 1;
  arch.head_dim = 128;
  arch.vocab_size = vocab;
  arch.sliding_window = 8;
  arch.rms_norm_eps = 1e-5f;
  arch.post_norm_eps = 1e-8f;
  arch.qk_scale_factor = 3.87f;
  arch.output_multiplier = 0.25f;
  arch.final_logit_softcapping = 20.0f;
  arch.default_rope_theta = 500000.0f;
  arch.is_sliding = {true, true, true, false, true, true, true, false};
  arch.layer_rope_theta = {500000.0f, 500000.0f, 500000.0f, 0.0f,
                           500000.0f, 500000.0f, 500000.0f, 0.0f};

  DetRng rng(20261223ull);
  std::vector<StTensor> ts;
  const int64_t D = arch.dim, H = arch.intermediate_size, V = arch.vocab_size;
  const int64_t qdim = arch.n_heads * arch.head_dim;
  const int64_t kvdim = arch.n_kv_heads * arch.head_dim;

  ts.push_back(make_bf16_rand("model.language_model.embed_tokens.weight", {V, D}, rng, 0.2f));
  ts.push_back(make_bf16_const("model.language_model.norm.weight", {D}, 1.0f));
  ts.push_back(make_bf16_rand("lm_head.weight", {V, D}, rng, 0.1f));

  for (int32_t l = 0; l < arch.n_layers; ++l) {
    const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
    ts.push_back(make_bf16_const(p + "input_layernorm.weight", {D}, 0.05f + 0.01f * static_cast<float>(l)));
    ts.push_back(make_bf16_const(p + "post_attention_layernorm.weight", {D}, 0.02f));
    ts.push_back(make_bf16_const(p + "pre_feedforward_layernorm.weight", {D}, 0.05f));
    ts.push_back(make_bf16_const(p + "post_feedforward_layernorm.weight", {D}, 0.02f));
    ts.push_back(make_bf16_rand(p + "self_attn.q_proj.weight", {qdim, D}, rng, 0.08f));
    ts.push_back(make_bf16_rand(p + "self_attn.k_proj.weight", {kvdim, D}, rng, 0.08f));
    ts.push_back(make_bf16_rand(p + "self_attn.v_proj.weight", {kvdim, D}, rng, 0.08f));
    ts.push_back(make_bf16_rand(p + "self_attn.gate_proj.weight", {qdim, D}, rng, 0.08f));
    ts.push_back(make_bf16_rand(p + "self_attn.o_proj.weight", {D, qdim}, rng, 0.04f));
    ts.push_back(make_bf16_rand(p + "mlp.gate_proj.weight", {H, D}, rng, 0.08f));
    ts.push_back(make_bf16_rand(p + "mlp.up_proj.weight", {H, D}, rng, 0.08f));
    ts.push_back(make_bf16_rand(p + "mlp.down_proj.weight", {D, H}, rng, 0.06f));
  }
  blob = serialize_safetensors(ts);
}

struct GgufTensorEntry {
  std::string name;
  std::vector<uint64_t> ne;
  uint32_t gguf_type = 0;
  std::vector<uint8_t> data;
};

uint16_t f32_to_f16_simple(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, 4u);
  const uint32_t sign = (x >> 16u) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | (mant >> 13u));
}

std::vector<uint8_t> make_q8_0_matrix(int32_t rows, int32_t cols, DetRng& rng, float scale) {
  assert((cols % 32) == 0);
  const size_t nblk = static_cast<size_t>(cols) / 32u;
  std::vector<uint8_t> out(static_cast<size_t>(rows) * nblk * 34u, 0u);
  for (int32_t r = 0; r < rows; ++r) {
    for (size_t b = 0; b < nblk; ++b) {
      float vals[32];
      float amax = 0.0f;
      for (int i = 0; i < 32; ++i) {
        vals[i] = rng.next_normal(scale);
        amax = std::max(amax, std::fabs(vals[i]));
      }
      const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
      const uint16_t dh = f32_to_f16_simple(d);
      uint8_t* dst = out.data() + (static_cast<size_t>(r) * nblk + b) * 34u;
      std::memcpy(dst, &dh, 2u);
      const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
      for (int i = 0; i < 32; ++i) {
        const int32_t q = std::clamp(static_cast<int32_t>(std::lround(vals[i] * inv)), -127, 127);
        dst[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
      }
    }
  }
  return out;
}

std::vector<uint8_t> make_fitq2_t3_blob(
    int32_t rows,
    int32_t cols,
    DetRng& rng,
    float scale,
    const std::vector<uint8_t>* shared_suh = nullptr) {
  using namespace kps::keel::muse_fitq2;
  assert((rows % 16) == 0 && (cols % 128) == 0);
  Fitq2TensorHeader h{};
  std::memcpy(h.magic, "FTQ2", 4u);
  h.code_id = 2u;  // t3
  h.kS = 12u;
  h.L = 32u;
  h.flags = kFitq2FlagHasSuhHad128;
  h.rows = static_cast<uint32_t>(rows);
  h.cols = static_cast<uint32_t>(cols);
  h.tile_words = 24u;
  h.reserved = 0u;
  h.unit_f32 = kUnitT3;
  h.centre_f32 = kSyAvCentre;

  const size_t tiles_b = (static_cast<size_t>(rows) / 16u) * (static_cast<size_t>(cols) / 16u) * 24u * 4u;
  const size_t scales_off = ((32u + tiles_b) + 31u) & ~size_t{31u};
  const size_t scales_b = static_cast<size_t>(rows) * sizeof(float);
  const size_t suh_off = scales_off + scales_b;
  const size_t suh_b = static_cast<size_t>(cols) / 8u;
  std::vector<uint8_t> blob(suh_off + suh_b, 0u);
  std::memcpy(blob.data(), &h, sizeof(h));

  uint32_t* tw = reinterpret_cast<uint32_t*>(blob.data() + 32u);
  for (size_t i = 0; i < tiles_b / 4u; ++i) {
    tw[i] = static_cast<uint32_t>(rng.next_u64());
  }
  float* sc = reinterpret_cast<float*>(blob.data() + scales_off);
  for (int32_t r = 0; r < rows; ++r) {
    sc[r] = scale * (0.5f + 0.5f * static_cast<float>((r * 17) % 13) / 12.0f);
  }
  if (shared_suh != nullptr) {
    assert(shared_suh->size() == suh_b);
    std::memcpy(blob.data() + suh_off, shared_suh->data(), suh_b);
  } else {
    for (size_t i = 0; i < suh_b; ++i) {
      blob[suh_off + i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    }
  }
  Fitq2TensorHeader chk{};
  Fitq2BlobLayout lay{};
  assert(parse_fitq2_header(blob.data(), blob.size(), chk, lay));
  return blob;
}

void write_synthetic_fitq2_dir(const std::filesystem::path& dir, MuseGlimmerArchConfig& arch) {
  std::filesystem::create_directories(dir);
  arch = MuseGlimmerArchConfig{};
  arch.dim = 256;
  arch.intermediate_size = 512;
  arch.n_layers = 8;
  arch.n_heads = 16;
  arch.n_kv_heads = 1;
  arch.head_dim = 128;
  arch.vocab_size = 256;
  arch.sliding_window = 8;
  arch.rms_norm_eps = 1e-5f;
  arch.post_norm_eps = 1e-8f;
  arch.qk_scale_factor = 3.87f;
  arch.output_multiplier = 0.25f;
  arch.final_logit_softcapping = 20.0f;
  arch.default_rope_theta = 500000.0f;
  arch.is_sliding = {true, true, true, false, true, true, true, false};
  arch.layer_rope_theta = {500000.0f, 500000.0f, 500000.0f, 0.0f,
                           500000.0f, 500000.0f, 500000.0f, 0.0f};

  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({
      "text_config": {
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 8,
        "num_attention_heads": 16,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "vocab_size": 256,
        "sliding_window": 8,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "qk_scale_factor": 3.87,
        "output_multiplier": 0.25,
        "final_logit_softcapping": 20.0,
        "layer_types": [
          "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
          "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"
        ],
        "rope_parameters": {
          "sliding_attention": {"rope_theta": 500000.0},
          "full_attention": {"rope_theta": 0.0}
        }
      }
    })";
    assert(cfg.good());
  }

  DetRng rng(0xF17C20261223ull);
  const int32_t D = arch.dim, H = arch.intermediate_size, V = arch.vocab_size;
  const int32_t qdim = arch.n_heads * arch.head_dim;
  const int32_t kvdim = arch.n_kv_heads * arch.head_dim;

  std::vector<GgufTensorEntry> entries;
  auto add_f32_norm = [&](const std::string& name, float val) {
    GgufTensorEntry e{};
    e.name = name;
    e.ne = {static_cast<uint64_t>(D)};
    e.gguf_type = muse_exl3::kGgufTypeF32;
    e.data.resize(static_cast<size_t>(D) * sizeof(float));
    float* p = reinterpret_cast<float*>(e.data.data());
    for (int32_t i = 0; i < D; ++i) p[i] = val;
    entries.push_back(std::move(e));
  };
  auto add_q8 = [&](const std::string& name, int32_t rows, int32_t cols, float scale) {
    GgufTensorEntry e{};
    e.name = name;
    e.ne = {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)};
    e.gguf_type = muse_exl3::kGgufTypeQ8_0;
    e.data = make_q8_0_matrix(rows, cols, rng, scale);
    entries.push_back(std::move(e));
  };
  auto add_ftq2 = [&](const std::string& name, int32_t rows, int32_t cols, float scale,
                      const std::vector<uint8_t>* shared_suh = nullptr) {
    GgufTensorEntry e{};
    e.name = name;
    e.data = make_fitq2_t3_blob(rows, cols, rng, scale, shared_suh);
    e.ne = {static_cast<uint64_t>(e.data.size())};
    e.gguf_type = muse_exl3::kGgufTypeI8;
    entries.push_back(std::move(e));
  };

  add_q8("token_embd.weight", V, D, 0.2f);
  add_f32_norm("output_norm.weight", 1.0f);
  add_q8("output.weight", V, D, 0.1f);

  for (int32_t l = 0; l < arch.n_layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    add_f32_norm(p + "attn_norm.weight", 1.05f + 0.01f * static_cast<float>(l));
    add_f32_norm(p + "post_attention_norm.weight", 1.02f);
    add_f32_norm(p + "ffn_norm.weight", 1.05f);
    add_f32_norm(p + "post_ffw_norm.weight", 1.02f);

    // Share suh between attn_q & attn_gate and between ffn_gate & ffn_up to exercise
    // fused post_res_pre_norm_fitq2_prep_x across ring slots!
    std::vector<uint8_t> suh_d(static_cast<size_t>(D) / 8u);
    for (auto& b : suh_d) b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    add_ftq2(p + "attn_q.weight", qdim, D, 0.03f, &suh_d);
    add_ftq2(p + "attn_gate.weight", qdim, D, 0.03f, &suh_d);
    add_q8(p + "attn_k.weight", kvdim, D, 0.08f);
    add_q8(p + "attn_v.weight", kvdim, D, 0.08f);
    add_ftq2(p + "attn_output.weight", D, qdim, 0.02f);

    std::vector<uint8_t> suh_ffn(static_cast<size_t>(D) / 8u);
    for (auto& b : suh_ffn) b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    add_ftq2(p + "ffn_gate.weight", H, D, 0.03f, &suh_ffn);
    add_ftq2(p + "ffn_up.weight", H, D, 0.03f, &suh_ffn);
    add_ftq2(p + "ffn_down.weight", D, H, 0.02f);
  }

  // Serialize minimal GGUF v3 file.
  std::vector<uint8_t> out;
  auto push_bytes = [&](const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    out.insert(out.end(), b, b + n);
  };
  auto push_u32 = [&](uint32_t v) { push_bytes(&v, 4u); };
  auto push_u64 = [&](uint64_t v) { push_bytes(&v, 8u); };
  auto push_str = [&](const std::string& s) {
    push_u64(static_cast<uint64_t>(s.size()));
    push_bytes(s.data(), s.size());
  };
  constexpr size_t kAlign = 32u;
  auto align_up_sz = [](size_t v, size_t a) { return (v + a - 1u) & ~(a - 1u); };

  push_bytes("GGUF", 4u);
  push_u32(3u);
  push_u64(static_cast<uint64_t>(entries.size()));
  push_u64(0u);  // 0 KV entries (default alignment = 32)

  std::vector<uint64_t> rel_offs(entries.size(), 0u);
  size_t cur_rel = 0u;
  for (size_t i = 0; i < entries.size(); ++i) {
    cur_rel = align_up_sz(cur_rel, kAlign);
    rel_offs[i] = cur_rel;
    cur_rel += entries[i].data.size();
  }
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& e = entries[i];
    push_str(e.name);
    push_u32(static_cast<uint32_t>(e.ne.size()));
    for (uint64_t d : e.ne) push_u64(d);
    push_u32(e.gguf_type);
    push_u64(rel_offs[i]);
  }
  const size_t data_base = align_up_sz(out.size(), kAlign);
  out.resize(data_base, 0u);
  for (size_t i = 0; i < entries.size(); ++i) {
    const size_t target = data_base + static_cast<size_t>(rel_offs[i]);
    if (out.size() < target) out.resize(target, 0u);
    push_bytes(entries[i].data.data(), entries[i].data.size());
  }

  std::ofstream gf(dir / "model.mixa.gguf", std::ios::binary | std::ios::trunc);
  gf.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
  assert(gf.good());
}

struct EvalTrace {
  int32_t prefill_tok = -1;
  std::vector<float> prefill_logits;
  std::vector<int32_t> seq_toks;
  std::vector<std::vector<float>> seq_logits;
  std::vector<std::vector<int32_t>> batch_toks;
  std::vector<std::vector<float>> batch_logits;
  MuseMemoryStats stats{};
};

EvalTrace run_engine_trace(
    MuseGlimmerEngine& eng,
    int32_t vocab_size) {
  EvalTrace tr{};
  tr.stats = eng.memory_stats();
  std::string err;

  // 1. Prefill 24 tokens on slot 0 (crosses SWA window=8 multiple times + FA2 prefill!)
  std::vector<int32_t> prompt(24);
  for (int32_t i = 0; i < 24; ++i) prompt[static_cast<size_t>(i)] = (i * 11 + 5) % vocab_size;
  assert(eng.prefill_slot(0, prompt, tr.prefill_tok, &tr.prefill_logits, err));
  assert(static_cast<int32_t>(tr.prefill_logits.size()) == vocab_size);

  // 2. Sequential single-slot decode: 8 steps
  int32_t cur = tr.prefill_tok;
  for (int step = 0; step < 8; ++step) {
    std::vector<int32_t> slots{0};
    std::vector<int32_t> toks{cur};
    std::vector<int32_t> out_toks;
    std::vector<float> out_logits;
    assert(eng.decode_slots_batch(slots, toks, out_toks, &out_logits, err));
    assert(out_toks.size() == 1u);
    tr.seq_toks.push_back(out_toks[0]);
    tr.seq_logits.push_back(std::move(out_logits));
    cur = out_toks[0];
  }

  // 3. Batched decode B=4 across slots 0..3 with distinct prompt lengths
  eng.reset_slot(0);
  std::vector<int32_t> batch_cur(4, 0);
  const int32_t lens[4] = {12, 16, 20, 24};
  for (int32_t s = 0; s < 4; ++s) {
    std::vector<int32_t> p(static_cast<size_t>(lens[s]));
    for (int32_t i = 0; i < lens[s]; ++i) {
      p[static_cast<size_t>(i)] = (i * 7 + s * 29 + 3) % vocab_size;
    }
    int32_t nt = -1;
    assert(eng.prefill_slot(s, p, nt, nullptr, err));
    batch_cur[static_cast<size_t>(s)] = nt;
  }
  const std::vector<int32_t> b_slots{0, 1, 2, 3};
  for (int step = 0; step < 4; ++step) {
    std::vector<int32_t> out_toks;
    std::vector<float> out_logits;
    assert(eng.decode_slots_batch(b_slots, batch_cur, out_toks, &out_logits, err));
    assert(out_toks.size() == 4u);
    tr.batch_toks.push_back(out_toks);
    tr.batch_logits.push_back(std::move(out_logits));
    batch_cur = out_toks;
  }
  return tr;
}

float max_abs_diff_vec(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  float md = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    assert(std::isfinite(a[i]) && std::isfinite(b[i]));
    md = std::max(md, std::fabs(a[i] - b[i]));
  }
  return md;
}

void assert_bit_exact(const EvalTrace& ref, const EvalTrace& cand, const char* label) {
  float worst = 0.0f;
  assert(ref.prefill_tok == cand.prefill_tok);
  worst = std::max(worst, max_abs_diff_vec(ref.prefill_logits, cand.prefill_logits));
  assert(ref.seq_toks == cand.seq_toks);
  for (size_t i = 0; i < ref.seq_logits.size(); ++i) {
    worst = std::max(worst, max_abs_diff_vec(ref.seq_logits[i], cand.seq_logits[i]));
  }
  assert(ref.batch_toks == cand.batch_toks);
  for (size_t i = 0; i < ref.batch_logits.size(); ++i) {
    worst = std::max(worst, max_abs_diff_vec(ref.batch_logits[i], cand.batch_logits[i]));
  }
  std::printf("[%s] max_abs_diff=%.6e (ref_vram=%zu B, cand_vram=%zu B, cand_host_pinned=%zu B, res=%d off=%d ring=%d)\n",
              label, worst, ref.stats.weight_bytes, cand.stats.weight_bytes,
              cand.stats.offload_host_bytes, cand.stats.gpu_layers_resident,
              cand.stats.gpu_layers_offloaded, cand.stats.offload_ring_slots);
  assert(worst == 0.0f);
}

void test_safetensors_mode(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    MuseWeightMode mode,
    tq_kv::VellumKvQuantMode kv_quant,
    const char* cubin_path,
    const char* tag) {
  auto run_cfg = [&](int32_t gpu_layers, int32_t prefetch_layers) -> EvalTrace {
    MuseGlimmerEngine eng;
    MuseInitOptions opts{};
    opts.max_ctx = 256;
    opts.max_batch = 64;
    opts.max_slots = 4;
    opts.elastic_kv = true;
    opts.use_graphs = true;  // Must auto-disable when offloading!
    opts.weight_mode = mode;
    opts.kv_quant = kv_quant;
    opts.hsaco_path = cubin_path;
    opts.gpu_layers = gpu_layers;
    opts.prefetch_layers = prefetch_layers;
    std::string err;
    if (!eng.init(opts, err)) {
      std::fprintf(stderr, "[%s] init failed: %s\n", tag, err.c_str());
      std::abort();
    }
    if (!eng.load_from_memory(blob, arch, err)) {
      std::fprintf(stderr, "[%s] load_from_memory failed: %s\n", tag, err.c_str());
      std::abort();
    }
    if (gpu_layers < arch.n_layers) {
      assert(eng.layer_offload_active());
      assert(eng.gpu_layers_resident() == gpu_layers);
      assert(eng.gpu_layers_offloaded() == arch.n_layers - gpu_layers);
    } else {
      assert(!eng.layer_offload_active());
      assert(eng.gpu_layers_resident() == arch.n_layers);
      assert(eng.gpu_layers_offloaded() == 0);
    }
    EvalTrace tr = run_engine_trace(eng, arch.vocab_size);
    eng.shutdown();
    return tr;
  };

  const EvalTrace ref = run_cfg(arch.n_layers, 3);
  const EvalTrace off_7_k3 = run_cfg(arch.n_layers - 1, 3);
  const EvalTrace off_1_k3 = run_cfg(1, 3);
  const EvalTrace off_0_k2 = run_cfg(0, 2);

  std::string l0 = std::string(tag) + " gpu_layers=7 prefetch=3 (ring=1)";
  std::string l1 = std::string(tag) + " gpu_layers=1 prefetch=3";
  std::string l2 = std::string(tag) + " gpu_layers=0 prefetch=2";
  assert_bit_exact(ref, off_7_k3, l0.c_str());
  assert(off_7_k3.stats.offload_ring_slots == 1);
  assert_bit_exact(ref, off_1_k3, l1.c_str());
  assert_bit_exact(ref, off_0_k2, l2.c_str());

  // Verify VRAM weight footprint strictly shrinks as gpu_layers decreases!
  assert(off_1_k3.stats.weight_bytes < ref.stats.weight_bytes);
  assert(off_0_k2.stats.weight_bytes < off_1_k3.stats.weight_bytes);
  assert(ref.stats.offload_host_bytes == 0u);
  assert(off_1_k3.stats.offload_host_bytes > 0u);
  assert(off_0_k2.stats.offload_host_bytes > off_1_k3.stats.offload_host_bytes);
}

void test_fitq2_gguf_offload(const char* cubin_path) {
  const auto tmp_dir =
      std::filesystem::temp_directory_path() / ("muse-offload-fitq2-" + std::to_string(::getpid()));
  MuseGlimmerArchConfig arch{};
  write_synthetic_fitq2_dir(tmp_dir, arch);

  auto run_cfg = [&](int32_t gpu_layers, int32_t prefetch_layers) -> EvalTrace {
    MuseGlimmerEngine eng;
    MuseInitOptions opts{};
    opts.max_ctx = 256;
    opts.max_batch = 64;
    opts.max_slots = 4;
    opts.elastic_kv = true;
    opts.use_graphs = true;
    opts.weight_mode = MuseWeightMode::MixA;
    opts.mixa_gguf_path = (tmp_dir / "model.mixa.gguf").string();
    opts.kv_quant = tq_kv::VellumKvQuantMode::TQ4;
    opts.hsaco_path = cubin_path;
    opts.gpu_layers = gpu_layers;
    opts.prefetch_layers = prefetch_layers;
    std::string err;
    if (!eng.init(opts, err)) {
      std::fprintf(stderr, "[FITQ2] init failed: %s\n", err.c_str());
      std::abort();
    }
    if (!eng.load_model_dir(tmp_dir, err)) {
      std::fprintf(stderr, "[FITQ2] load_model_dir failed: %s\n", err.c_str());
      std::abort();
    }
    if (gpu_layers < arch.n_layers) {
      assert(eng.layer_offload_active());
      assert(eng.gpu_layers_resident() == gpu_layers);
      assert(eng.gpu_layers_offloaded() == arch.n_layers - gpu_layers);
    } else {
      assert(!eng.layer_offload_active());
    }
    EvalTrace tr = run_engine_trace(eng, arch.vocab_size);
    eng.shutdown();
    return tr;
  };

  const EvalTrace ref = run_cfg(arch.n_layers, 3);
  const EvalTrace off_1_k3 = run_cfg(1, 3);
  const EvalTrace off_0_k2 = run_cfg(0, 2);

  assert_bit_exact(ref, off_1_k3, "FITQ2-MixA gpu_layers=1 prefetch=3");
  assert_bit_exact(ref, off_0_k2, "FITQ2-MixA gpu_layers=0 prefetch=2");

  assert(off_1_k3.stats.weight_bytes < ref.stats.weight_bytes);
  assert(off_0_k2.stats.weight_bytes < off_1_k3.stats.weight_bytes);
  assert(ref.stats.offload_host_bytes == 0u);
  assert(off_1_k3.stats.offload_host_bytes > 0u);
  assert(off_0_k2.stats.offload_host_bytes > off_1_k3.stats.offload_host_bytes);

  // Lifecycle leak check: 3 init/load/step/shutdown cycles cleanly release VRAM & pinned host memory.
  for (int cycle = 0; cycle < 3; ++cycle) {
    const EvalTrace cyc = run_cfg(2, 3);
    assert_bit_exact(ref, cyc, "FITQ2-MixA lifecycle-cycle");
  }

  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
}

void test_amuse_offload(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    const char* cubin_path) {
  const auto src_dir =
      std::filesystem::temp_directory_path() / ("muse-offload-amuse-src-" + std::to_string(::getpid()));
  const auto out_dir =
      std::filesystem::temp_directory_path() / ("muse-offload-amuse-out-" + std::to_string(::getpid()));
  std::filesystem::create_directories(src_dir);
  {
    std::ofstream cfg(src_dir / "config.json");
    cfg << R"({
      "text_config": {
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 8,
        "num_attention_heads": 16,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "vocab_size": 256,
        "sliding_window": 8,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "qk_scale_factor": 3.87,
        "output_multiplier": 0.25,
        "final_logit_softcapping": 20.0,
        "layer_types": [
          "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
          "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"
        ],
        "rope_parameters": {
          "sliding_attention": {"rope_theta": 500000.0},
          "full_attention": {"rope_theta": 0.0}
        }
      }
    })";
    assert(cfg.good());
  }
  {
    std::ofstream sf(src_dir / "model.safetensors", std::ios::binary | std::ios::trunc);
    sf.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
    assert(sf.good());
  }
  std::string err;
  if (!MuseGlimmerEngine::pack_mxfp4_dir(src_dir, {}, out_dir, err)) {
    std::fprintf(stderr, "[AMUSE] pack_mxfp4_dir failed: %s\n", err.c_str());
    std::abort();
  }
  assert(std::filesystem::is_regular_file(out_dir / "muse_target.amuse"));

  auto run_cfg = [&](int32_t gpu_layers, int32_t prefetch_layers) -> EvalTrace {
    MuseGlimmerEngine eng;
    MuseInitOptions opts{};
    opts.max_ctx = 256;
    opts.max_batch = 64;
    opts.max_slots = 4;
    opts.elastic_kv = true;
    opts.use_graphs = true;
    opts.weight_mode = MuseWeightMode::Mxfp4;
    opts.kv_quant = tq_kv::VellumKvQuantMode::TQ4;
    opts.hsaco_path = cubin_path;
    opts.gpu_layers = gpu_layers;
    opts.prefetch_layers = prefetch_layers;
    std::string e;
    if (!eng.init(opts, e) || !eng.load_model_dir(out_dir, e)) {
      std::fprintf(stderr, "[AMUSE] load_model_dir failed: %s\n", e.c_str());
      std::abort();
    }
    EvalTrace tr = run_engine_trace(eng, arch.vocab_size);
    eng.shutdown();
    return tr;
  };

  const EvalTrace ref = run_cfg(arch.n_layers, 3);
  const EvalTrace off_1_k3 = run_cfg(1, 3);
  assert_bit_exact(ref, off_1_k3, "AMUSE-MXFP4 gpu_layers=1 prefetch=3");
  assert(off_1_k3.stats.weight_bytes < ref.stats.weight_bytes);
  assert(off_1_k3.stats.offload_host_bytes > 0u);

  std::error_code ec;
  std::filesystem::remove_all(src_dir, ec);
  std::filesystem::remove_all(out_dir, ec);
}

#endif  // ANNUL_HAS_CATALYST_CUDA

}  // namespace

int main() {
  MuseInitOptions defaults{};
  assert(defaults.gpu_layers == -1);
  assert(defaults.prefetch_layers == 3);

#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  const char* cubin_env = std::getenv("ANNUL_MUSE_TEST_CUBIN");
  if (!cubin_env || cubin_env[0] == 0) cubin_env = std::getenv("ANNUL_MUSE_TEST_HSACO");
  if (!cubin_env || cubin_env[0] == 0) {
    std::printf("[SKIP] ANNUL_MUSE_TEST_CUBIN / ANNUL_MUSE_TEST_HSACO not set; skipping live CUDA offload test\n");
    return 0;
  }

  MuseGlimmerArchConfig arch{};
  std::vector<uint8_t> blob;
  build_synthetic_muse_8l(arch, blob);

  test_safetensors_mode(arch, blob, MuseWeightMode::Mxfp4, tq_kv::VellumKvQuantMode::TQ4, cubin_env, "MXFP4-TQ4KV");
  test_safetensors_mode(arch, blob, MuseWeightMode::Bf16, tq_kv::VellumKvQuantMode::FP16, cubin_env, "BF16-FP16KV");
  test_fitq2_gguf_offload(cubin_env);
  test_amuse_offload(arch, blob, cubin_env);

  std::printf("[ALL PASS] Muse CUDA layer offload bit-exact parity + VRAM reduction verified!\n");
#else
  std::printf("[PASS] Muse layer offload options/API check passed (non-CUDA build)\n");
#endif
  return 0;
}
