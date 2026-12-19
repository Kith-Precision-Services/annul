// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Self-contained unit + live gfx1151 GPU test for Muse Glimmer 1.5 Engine:
//   - Exercises exact 16:1 GQA head_dim=128 hardware FP16 WMMA attention + sigmoid gate
//   - Exercises 3 SWA (window=8) + 1 Full-Attention NoPE layer + SWA ring wrap past window
//   - Exercises MXFP4 SOA packing (M=1 GEMV + M>=2 WMMA64) & BF16 exact invariance
//   - Exercises multi-slot batched decode exact parity & truly elastic KV (0 -> active -> 0).

#include "kps/keel/muse_glimmer_engine.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace kps::keel;

namespace {

uint16_t f32_to_bf16(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, 4);
  const uint32_t lsb = (x >> 16u) & 1u;
  x += 0x7FFFu + lsb;
  return static_cast<uint16_t>(x >> 16u);
}

struct StTensor {
  std::string name;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

struct DetRng {
  uint64_t state;
  explicit DetRng(uint64_t seed) : state(seed) {}
  uint64_t next_u64() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31u);
  }
  float next_normal(float scale) {
    const double u1 = std::max(1e-12, static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0));
    const double u2 = static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0);
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2)) * scale;
  }
};

StTensor make_bf16_rand(const std::string& name, std::vector<int64_t> shape, DetRng& rng, float scale) {
  size_t n = 1;
  for (int64_t d : shape) n *= static_cast<size_t>(d);
  StTensor t{name, std::move(shape), std::vector<uint8_t>(n * 2u)};
  uint16_t* dst = reinterpret_cast<uint16_t*>(t.bytes.data());
  for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(rng.next_normal(scale));
  return t;
}

StTensor make_bf16_const(const std::string& name, std::vector<int64_t> shape, float val) {
  size_t n = 1;
  for (int64_t d : shape) n *= static_cast<size_t>(d);
  StTensor t{name, std::move(shape), std::vector<uint8_t>(n * 2u)};
  uint16_t* dst = reinterpret_cast<uint16_t*>(t.bytes.data());
  const uint16_t bv = f32_to_bf16(val);
  for (size_t i = 0; i < n; ++i) dst[i] = bv;
  return t;
}

std::vector<uint8_t> serialize_safetensors(const std::vector<StTensor>& ts) {
  std::ostringstream hdr;
  hdr << "{";
  size_t off = 0;
  for (size_t i = 0; i < ts.size(); ++i) {
    if (i > 0) hdr << ",";
    const auto& t = ts[i];
    hdr << "\"" << t.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
    for (size_t j = 0; j < t.shape.size(); ++j) {
      if (j > 0) hdr << ",";
      hdr << t.shape[j];
    }
    hdr << "],\"data_offsets\":[" << off << "," << (off + t.bytes.size()) << "]}";
    off += t.bytes.size();
  }
  hdr << "}";
  std::string hstr = hdr.str();
  while ((hstr.size() % 8u) != 0u) hstr.push_back(' ');
  const uint64_t hlen = hstr.size();
  std::vector<uint8_t> out(8u + hlen + off);
  std::memcpy(out.data(), &hlen, 8u);
  std::memcpy(out.data() + 8u, hstr.data(), hlen);
  size_t cur = 8u + hlen;
  for (const auto& t : ts) {
    std::memcpy(out.data() + cur, t.bytes.data(), t.bytes.size());
    cur += t.bytes.size();
  }
  return out;
}

void build_synthetic_muse(MuseGlimmerArchConfig& arch, std::vector<uint8_t>& blob) {
  arch = MuseGlimmerArchConfig{};
  arch.dim = 128;
  arch.intermediate_size = 256;
  arch.n_layers = 4;
  arch.n_heads = 16;
  arch.n_kv_heads = 1;
  arch.head_dim = 128;  // Exact 16:1 GQA head_dim=128 -> exercises hardware FP16 WMMA attention!
  arch.vocab_size = 128;
  arch.sliding_window = 8;  // Small window to test ring wrap cleanly!
  arch.rms_norm_eps = 1e-5f;
  arch.post_norm_eps = 1e-8f;
  arch.qk_scale_factor = 3.87f;
  arch.output_multiplier = 0.25f;
  arch.final_logit_softcapping = 20.0f;
  arch.default_rope_theta = 500000.0f;
  arch.is_sliding = {true, true, true, false};
  arch.layer_rope_theta = {500000.0f, 500000.0f, 500000.0f, 0.0f};

  DetRng rng(20261218ull);
  std::vector<StTensor> ts;
  const int64_t D = arch.dim, H = arch.intermediate_size, V = arch.vocab_size;
  const int64_t qdim = arch.n_heads * arch.head_dim;
  const int64_t kvdim = arch.n_kv_heads * arch.head_dim;

  ts.push_back(make_bf16_rand("model.language_model.embed_tokens.weight", {V, D}, rng, 0.2f));
  ts.push_back(make_bf16_const("model.language_model.norm.weight", {D}, 1.0f));
  ts.push_back(make_bf16_rand("lm_head.weight", {V, D}, rng, 0.1f));

  for (int32_t l = 0; l < arch.n_layers; ++l) {
    const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
    ts.push_back(make_bf16_const(p + "input_layernorm.weight", {D}, 0.05f));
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

void run_mode_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    MuseWeightMode mode,
    tq_kv::VellumKvQuantMode kv_quant,
    const char* hsaco_env,
    const char* label) {
  MuseGlimmerEngine engine;
  MuseInitOptions opts{};
  opts.max_ctx = 512;
  opts.max_batch = 320;
  opts.max_slots = 4;
  opts.elastic_kv = true;
  opts.weight_mode = mode;
  opts.kv_quant = kv_quant;
  if (hsaco_env) opts.hsaco_path = hsaco_env;
  std::string err;
  if (!engine.init(opts, err)) {
    std::fprintf(stderr, "[%s] engine.init failed: %s\n", label, err.c_str());
    std::abort();
  }
  if (!engine.load_from_memory(blob, arch, err)) {
    std::fprintf(stderr, "[%s] load_from_memory failed: %s\n", label, err.c_str());
    std::abort();
  }

#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
  {
    const auto ms = engine.memory_stats();
    assert(ms.kv_reserved_bytes > 0);
    assert(ms.kv_full_resident_bytes == 0);
    assert(ms.kv_swa_resident_bytes == 0);
  }
#endif

  // Prompt of length 14 (> sliding_window=8 -> tests SWA ring wrap AND full-attention NoPE!)
  const std::vector<int32_t> prompt = {5, 19, 42, 7, 101, 3, 88, 14, 63, 27, 9, 112, 31, 4};
  int32_t tok_prefill = -1;
  std::vector<float> logits_prefill;
  if (!engine.prefill_slot(0, prompt, tok_prefill, &logits_prefill, err)) {
    std::fprintf(stderr, "[%s] prefill_slot failed: %s\n", label, err.c_str());
    std::abort();
  }

#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
  {
    const auto ms = engine.memory_stats();
    assert(ms.kv_full_resident_bytes > 0);
    assert(ms.kv_swa_resident_bytes > 0);
  }
#endif

  // SWA-safe prefix reuse checks:
  // 1) Exact continuation (prompt + new token): reusable == 14
  {
    auto ext = prompt;
    ext.push_back(77);
    assert(engine.reusable_prefix_len(0, ext) == static_cast<int32_t>(prompt.size()));
  }
  // 2) Partial prefix reuse check:
  // On GPU backends (ring cap = sliding_window + max_batch = 24 >= 14), all 10 prefix entries
  // are intact in the ring (no wrap collision), so reusable == 10!
  // On host ref (ring cap == sliding_window == 8 < 14), ring wrapped so reusable == 0.
  {
    std::vector<int32_t> trunc(prompt.begin(), prompt.begin() + 10);
    trunc.push_back(99);
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
    assert(engine.reusable_prefix_len(0, trunc) == 10);
#else
    assert(engine.reusable_prefix_len(0, trunc) == 0);
#endif
  }

  // Sequential decode on slot 1 -> compare against prefill on slot 0!
  int32_t tok_seq = -1;
  std::vector<float> logits_seq;
  for (size_t i = 0; i < prompt.size(); ++i) {
    const int32_t one[1] = {prompt[i]};
    const bool is_last = (i + 1 == prompt.size());
    if (!engine.prefill_slot(1, one, tok_seq, is_last ? &logits_seq : nullptr, err)) {
      std::fprintf(stderr, "[%s] sequential step failed: %s\n", label, err.c_str());
      std::abort();
    }
  }
  float max_diff = 0.0f;
  for (size_t i = 0; i < logits_prefill.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(logits_prefill[i] - logits_seq[i]));
  }
  std::printf("[%s] prefill vs seq (len=14 > swa=8): tok=%d vs %d max_diff=%.2e logits[0..2]=%.5f %.5f %.5f\n",
              label, tok_prefill, tok_seq, max_diff, logits_prefill[0], logits_prefill[1], logits_prefill[2]);
  assert(tok_prefill == tok_seq);
  assert(max_diff < (kv_quant == tq_kv::VellumKvQuantMode::TQ4 ? 1e-1f : 5e-2f));

  // Multi-slot batched decode (B=3 slots at different positions!) vs single-slot decode parity!
  const std::vector<int32_t> pA = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  const std::vector<int32_t> pB = {11, 12, 13};
  const std::vector<int32_t> pC = {20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
  engine.reset_all_slots();
  int32_t dummy = 0;
  assert(engine.prefill_slot(0, pA, dummy, nullptr, err));
  assert(engine.prefill_slot(1, pB, dummy, nullptr, err));
  assert(engine.prefill_slot(2, pC, dummy, nullptr, err));

  // Run 3 batched decode steps across slots {0, 1, 2}
  std::vector<int32_t> b_slots = {0, 1, 2};
  std::vector<int32_t> cur_toks = {40, 41, 42};
  std::vector<std::vector<int32_t>> batch_hist(3);
  for (int step = 0; step < 3; ++step) {
    std::vector<int32_t> out_am;
    assert(engine.decode_slots_batch(b_slots, cur_toks, out_am, nullptr, err));
    for (size_t k = 0; k < 3; ++k) batch_hist[k].push_back(out_am[k]);
    cur_toks = out_am;
  }

  // Reference single-slot decode for each of the 3 prompts
  const std::vector<std::vector<int32_t>> prompts = {pA, pB, pC};
  const int32_t seeds[3] = {40, 41, 42};
  for (size_t k = 0; k < 3; ++k) {
    engine.reset_slot(3);
    assert(engine.prefill_slot(3, prompts[k], dummy, nullptr, err));
    int32_t t = seeds[k];
    for (int step = 0; step < 3; ++step) {
      int32_t nt = -1;
      const int32_t one[1] = {t};
      assert(engine.prefill_slot(3, one, nt, nullptr, err));
      assert(nt == batch_hist[k][static_cast<size_t>(step)]);
      t = nt;
    }
  }
  std::printf("[%s] PASS: 3-slot mixed-length batched decode exact parity!\n", label);

  // FlashDecoding Split-K parity (len=300, M=1 -> n_splits=5) vs single-pass prefill (M=301 > 32 -> n_splits=1)!
  {
    engine.reset_all_slots();
    std::vector<int32_t> long_p(301);
    for (size_t i = 0; i < long_p.size(); ++i) long_p[i] = static_cast<int32_t>((i * 37u + 11u) % 128u);
    int32_t tok_single = -1;
    std::vector<float> logits_single;
    assert(engine.prefill_slot(0, long_p, tok_single, &logits_single, err));

    int32_t tok_split = -1;
    std::vector<float> logits_split;
    assert(engine.prefill_slot(1, std::span<const int32_t>(long_p.data(), 300u), tok_split, nullptr, err));
    const int32_t last_one[1] = {long_p[300]};
    assert(engine.prefill_slot(1, last_one, tok_split, &logits_split, err));

    float split_diff = 0.0f;
    for (size_t i = 0; i < logits_single.size(); ++i) {
      split_diff = std::max(split_diff, std::fabs(logits_single[i] - logits_split[i]));
    }
    std::printf("[%s] FlashDecoding Split-K parity (len=301): tok=%d vs %d max_diff=%.2e\n",
                label, tok_single, tok_split, split_diff);
    assert(tok_single == tok_split);
    assert(split_diff < 5e-2f);
  }

  engine.reset_all_slots();
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
  {
    const auto ms = engine.memory_stats();
    assert(ms.kv_full_resident_bytes == 0);
    assert(ms.kv_swa_resident_bytes == 0);
    std::printf("[%s] PASS: Elastic KV 0 -> active -> 0 reclaim verified (reserved=%zu B)!\n",
                label, ms.kv_reserved_bytes);
  }
#endif
}

}  // namespace

int main() {
  MuseGlimmerArchConfig arch{};
  std::vector<uint8_t> blob;
  build_synthetic_muse(arch, blob);

  const char* hsaco_env = std::getenv("ANNUL_MUSE_TEST_HSACO");
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  if (!hsaco_env || hsaco_env[0] == '\0') hsaco_env = std::getenv("ANNUL_MUSE_TEST_METALLIB");
#elif defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  if (!hsaco_env || hsaco_env[0] == '\0') hsaco_env = std::getenv("ANNUL_MUSE_TEST_CUBIN");
  if (!hsaco_env || hsaco_env[0] == '\0') {
    std::printf("[SKIP] ANNUL_MUSE_TEST_CUBIN / ANNUL_MUSE_TEST_HSACO not set; skipping live CUDA test\n");
    return 0;
  }
#elif defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  if (!hsaco_env || hsaco_env[0] == '\0') {
    std::printf("[SKIP] ANNUL_MUSE_TEST_HSACO not set; skipping live GPU test\n");
    return 0;
  }
#endif

  const char* mode_env = std::getenv("ANNUL_MUSE_TEST_MODE");
  const bool run_bf16 = (!mode_env || std::strcmp(mode_env, "bf16") == 0 || std::strcmp(mode_env, "all") == 0);
  const bool run_mxfp4 = (!mode_env || std::strcmp(mode_env, "mxfp4") == 0 || std::strcmp(mode_env, "all") == 0);
  const bool run_tq4 = (!mode_env || std::strcmp(mode_env, "tq4") == 0 || std::strcmp(mode_env, "all") == 0);
  if (run_bf16) run_mode_test(arch, blob, MuseWeightMode::Bf16, tq_kv::VellumKvQuantMode::FP16, hsaco_env, "BF16-FP16KV");
  if (run_mxfp4) run_mode_test(arch, blob, MuseWeightMode::Mxfp4, tq_kv::VellumKvQuantMode::FP16, hsaco_env, "MXFP4-FP16KV");
  if (run_tq4) run_mode_test(arch, blob, MuseWeightMode::Mxfp4, tq_kv::VellumKvQuantMode::TQ4, hsaco_env, "MXFP4-TQ4KV");
  std::printf("[ALL PASS] Muse Glimmer 1.5 engine test succeeded!\n");
  return 0;
}
