// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Self-contained unit + live gfx1151 GPU test for Muse Glimmer 1.5 Engine:
//   - Exercises exact 16:1 GQA head_dim=128 hardware FP16 WMMA attention + sigmoid gate
//   - Exercises 3 SWA (window=8) + 1 Full-Attention NoPE layer + SWA ring wrap past window
//   - Exercises MXFP4 SOA packing (M=1 GEMV + M>=2 WMMA64) & BF16 exact invariance
//   - Exercises multi-slot batched decode exact parity & truly elastic KV (0 -> active -> 0).

#include "kps/keel/muse_glimmer_engine.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
#include <sys/wait.h>
#include <unistd.h>
#endif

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

template <typename Fn>
void run_isolated(Fn&& fn) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  std::fflush(nullptr);
  const pid_t pid = ::fork();
  assert(pid >= 0);
  if (pid == 0) {
    fn();
    std::fflush(nullptr);
    _exit(0);
  }
  int status = 0;
  assert(::waitpid(pid, &status, 0) == pid);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
#else
  fn();
#endif
}

template <typename T>
void write_pod_vec(const std::filesystem::path& p, const std::vector<T>& v) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  assert(out.good());
  const uint64_t n = v.size();
  out.write(reinterpret_cast<const char*>(&n), sizeof(n));
  if (n > 0) out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
  assert(out.good());
}

template <typename T>
std::vector<T> read_pod_vec(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  assert(in.good());
  uint64_t n = 0;
  in.read(reinterpret_cast<char*>(&n), sizeof(n));
  std::vector<T> v(static_cast<size_t>(n));
  if (n > 0) in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
  assert(in.good());
  return v;
}

bool init_engine_with_retry(MuseGlimmerEngine& engine, const MuseInitOptions& opts, std::string& err) {
  for (int attempt = 0; attempt < 60; ++attempt) {
    err.clear();
    if (engine.init(opts, err)) return true;
    if (err.find("ACQUIRE_VM") == std::string::npos && err.find("busy") == std::string::npos) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  return false;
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
  if (!init_engine_with_retry(engine, opts, err)) {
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
  std::vector<std::vector<std::vector<float>>> batch_logits(3);
  const int32_t V = arch.vocab_size;
  for (int step = 0; step < 3; ++step) {
    std::vector<int32_t> out_am;
    std::vector<float> out_bl;
    assert(engine.decode_slots_batch(b_slots, cur_toks, out_am, &out_bl, err));
    for (size_t k = 0; k < 3; ++k) {
      batch_hist[k].push_back(out_am[k]);
      batch_logits[k].emplace_back(
          out_bl.begin() + static_cast<ptrdiff_t>(k * static_cast<size_t>(V)),
          out_bl.begin() + static_cast<ptrdiff_t>((k + 1) * static_cast<size_t>(V)));
    }
    cur_toks = out_am;
  }

  // Reference single-slot decode for each of the 3 prompts
  const float mode_tol = (kv_quant == tq_kv::VellumKvQuantMode::TQ4 ? 1e-1f : 5e-2f);
  const std::vector<std::vector<int32_t>> prompts = {pA, pB, pC};
  const int32_t seeds[3] = {40, 41, 42};
  for (size_t k = 0; k < 3; ++k) {
    engine.reset_slot(3);
    assert(engine.prefill_slot(3, prompts[k], dummy, nullptr, err));
    int32_t t = seeds[k];
    for (int step = 0; step < 3; ++step) {
      int32_t nt = -1;
      std::vector<float> seq_lg;
      const int32_t one[1] = {t};
      assert(engine.prefill_slot(3, one, nt, &seq_lg, err));
      const auto& blg = batch_logits[k][static_cast<size_t>(step)];
      float step_diff = 0.0f;
      float top1 = -1e30f, top2 = -1e30f;
      for (size_t i = 0; i < seq_lg.size(); ++i) {
        const float lv = seq_lg[i];
        if (lv > top1) { top2 = top1; top1 = lv; }
        else if (lv > top2) { top2 = lv; }
        step_diff = std::max(step_diff, std::fabs(blg[i] - lv));
      }
      assert(step_diff < mode_tol);
      if ((top1 - top2) > 2.0f * step_diff) {
        assert(nt == batch_hist[k][static_cast<size_t>(step)]);
      }
      if (nt != batch_hist[k][static_cast<size_t>(step)]) break;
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
    float top1 = -1e30f, top2 = -1e30f;
    for (size_t i = 0; i < logits_single.size(); ++i) {
      const float lv = logits_split[i];
      if (lv > top1) { top2 = top1; top1 = lv; }
      else if (lv > top2) { top2 = lv; }
      split_diff = std::max(split_diff, std::fabs(logits_single[i] - lv));
    }
    std::printf("[%s] FlashDecoding Split-K parity (len=301): tok=%d vs %d max_diff=%.2e\n",
                label, tok_single, tok_split, split_diff);
    assert(split_diff < mode_tol);
    if ((top1 - top2) > 2.0f * split_diff) {
      assert(tok_single == tok_split);
    }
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

struct TempDirGuard {
  std::filesystem::path dir;
  explicit TempDirGuard(const char* prefix) {
    const auto base = std::filesystem::temp_directory_path();
    for (int attempt = 0; attempt < 64; ++attempt) {
      std::filesystem::path cand = base / (std::string(prefix) + "_" + std::to_string(attempt));
      std::error_code ec;
      if (std::filesystem::create_directory(cand, ec)) {
        dir = std::move(cand);
        return;
      }
    }
    std::abort();
  }
  ~TempDirGuard() {
    if (!dir.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  }
};

void write_text_file(const std::filesystem::path& p, const std::string& s) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  assert(out.good());
  out.write(s.data(), static_cast<std::streamsize>(s.size()));
  assert(out.good());
}

void write_bin_file(const std::filesystem::path& p, const std::vector<uint8_t>& b) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  assert(out.good());
  out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
  assert(out.good());
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  float md = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    assert(std::isfinite(a[i]) && std::isfinite(b[i]));
    md = std::max(md, std::fabs(a[i] - b[i]));
  }
  return md;
}

void build_solospec_peft_dir(
    const std::filesystem::path& dir,
    const MuseGlimmerArchConfig& arch,
    const std::vector<int32_t>& draft_layers,
    float b_scale) {
  write_text_file(
      dir / "adapter_config.json",
      "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8.0,"
      "\"target_modules\":[\"q_proj\",\"k_proj\",\"v_proj\",\"o_proj\",\"gate_proj\"]}");
  std::ostringstream sc;
  sc << "{\"block_size\":4,\"verify_nodes\":8,\"mask_token_id\":126,"
        "\"carry_top_k\":4,\"draft_layer_ids\":[";
  for (size_t i = 0; i < draft_layers.size(); ++i) {
    if (i > 0) sc << ",";
    sc << draft_layers[i];
  }
  sc << "]}";
  write_text_file(dir / "solospec_config.json", sc.str());

  const int32_t r = 4;
  const int64_t D = arch.dim;
  const int64_t qdim = arch.n_heads * arch.head_dim;
  const int64_t kvdim = arch.n_kv_heads * arch.head_dim;
  DetRng rng(987654321ull);
  std::vector<StTensor> ts;
  auto push_pair = [&](int32_t l, const char* mod, int64_t in_d, int64_t out_d) {
    const std::string base = "base_model.model.model.language_model.layers." +
                             std::to_string(l) + ".self_attn." + mod + ".";
    ts.push_back(make_bf16_rand(base + "lora_A.weight", {r, in_d}, rng, 0.1f));
    if (b_scale == 0.0f) {
      ts.push_back(make_bf16_const(base + "lora_B.weight", {out_d, r}, 0.0f));
    } else {
      ts.push_back(make_bf16_rand(base + "lora_B.weight", {out_d, r}, rng, b_scale));
    }
  };
  for (int32_t l : draft_layers) {
    push_pair(l, "q_proj", D, qdim);
    push_pair(l, "k_proj", D, kvdim);
    push_pair(l, "v_proj", D, kvdim);
    push_pair(l, "o_proj", qdim, D);
    push_pair(l, "gate_proj", D, qdim);
  }
  write_bin_file(dir / "adapter_model.safetensors", serialize_safetensors(ts));
}

void run_graph_and_fa2_parity_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    MuseWeightMode mode,
    tq_kv::VellumKvQuantMode kv_quant,
    const char* hsaco_env,
    const char* label) {
  auto make_engine = [&](bool use_graphs) {
    auto eng = std::make_unique<MuseGlimmerEngine>();
    MuseInitOptions opts{};
    opts.max_ctx = 512;
    opts.max_batch = 320;
    opts.max_slots = 2;
    opts.elastic_kv = true;
    opts.use_graphs = use_graphs;
    opts.weight_mode = mode;
    opts.kv_quant = kv_quant;
    if (hsaco_env) opts.hsaco_path = hsaco_env;
    std::string err;
    assert(init_engine_with_retry(*eng, opts, err));
    assert(eng->load_from_memory(blob, arch, err));
    return eng;
  };

  std::vector<int32_t> p24(24);
  for (size_t i = 0; i < p24.size(); ++i) p24[i] = static_cast<int32_t>((i * 13u + 5u) % 128u);
  const std::vector<int32_t> chunk6 = {11, 22, 33, 44, 55, 66};

  TempDirGuard io_dir("muse_gfa2");
  const auto p_fa2 = io_dir.dir / "lg_fa2.bin";
  const auto p_m6 = io_dir.dir / "lg_m6.bin";
  const auto p_tfa2 = io_dir.dir / "tg.bin";
  const auto p_tsteps = io_dir.dir / "tsteps.bin";
  auto p_step = [&](int s) { return io_dir.dir / ("lg_step_" + std::to_string(s) + ".bin"); };

  // Run graphed engine in isolated process/scope first (1 KFD VM/process on AQL)
  run_isolated([&]() {
    auto eg = make_engine(true);
    std::string err;
    int32_t tg = -1, tg_m6 = -1;
    std::vector<float> lg_fa2, lg_m6;
    assert(eg->prefill_slot(0, p24, tg, &lg_fa2, err));

    int32_t t_seq = -1;
    std::vector<float> l_seq;
    assert(eg->prefill_slot(1, std::span<const int32_t>(p24.data(), 23u), t_seq, nullptr, err));
    const int32_t last24[1] = {p24[23]};
    assert(eg->prefill_slot(1, last24, t_seq, &l_seq, err));
    const float md_seq = max_abs_diff(lg_fa2, l_seq);
    assert(tg == t_seq);
    assert(md_seq <= (kv_quant == tq_kv::VellumKvQuantMode::TQ4 ? 1e-1f : 5e-2f));

    std::vector<int32_t> tg_steps(4, -1);
    int32_t cur_g = tg;
    for (int step = 0; step < 4; ++step) {
      std::vector<float> ls;
      const int32_t one_g[1] = {cur_g};
      assert(eg->prefill_slot(0, one_g, cur_g, &ls, err));
      tg_steps[static_cast<size_t>(step)] = cur_g;
      write_pod_vec(p_step(step), ls);
    }

    assert(eg->prefill_slot(0, chunk6, tg_m6, &lg_m6, err));
    write_pod_vec(p_fa2, lg_fa2);
    write_pod_vec(p_m6, lg_m6);
    write_pod_vec(p_tfa2, std::vector<int32_t>{tg, tg_m6});
    write_pod_vec(p_tsteps, tg_steps);
    std::printf("[%s] FA2 M=24 vs M=23+1 seq: tok=%d vs %d md_seq=%.2e\n", label, tg, t_seq, md_seq);
  });

  run_isolated([&]() {
    const auto lg_fa2 = read_pod_vec<float>(p_fa2);
    const auto lg_m6 = read_pod_vec<float>(p_m6);
    const auto tvals = read_pod_vec<int32_t>(p_tfa2);
    const auto tg_steps = read_pod_vec<int32_t>(p_tsteps);
    const int32_t tg = tvals[0], tg_m6 = tvals[1];

    auto en = make_engine(false);
    std::string err;
    int32_t tn = -1, tn_m6 = -1;
    std::vector<float> ln_fa2, ln_m6;
    assert(en->prefill_slot(0, p24, tn, &ln_fa2, err));
    const float md_fa2 = max_abs_diff(lg_fa2, ln_fa2);
    assert(tg == tn);
    assert(md_fa2 <= 1e-5f);

    int32_t cur_n = tn;
    for (int step = 0; step < 4; ++step) {
      const int32_t one_n[1] = {cur_n};
      assert(en->prefill_slot(0, one_n, cur_n, &ln_m6, err));
      const auto lg_s = read_pod_vec<float>(p_step(step));
      const float md_step = max_abs_diff(lg_s, ln_m6);
      assert(tg_steps[static_cast<size_t>(step)] == cur_n);
      assert(md_step <= 1e-5f);
    }

    assert(en->prefill_slot(0, chunk6, tn_m6, &ln_m6, err));
    const float md_m6 = max_abs_diff(lg_m6, ln_m6);
    assert(tg_m6 == tn_m6);
    assert(md_m6 <= 1e-5f);

    std::printf("[%s] PASS: Graph vs ungraphed & FA2 M=24 parity (md_fa2=%.2e md_m6=%.2e)\n",
                label, md_fa2, md_m6);
  });
}

void run_solospec_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    tq_kv::VellumKvQuantMode kv_quant,
    const char* hsaco_env,
    const char* label) {
  TempDirGuard dir_lora("muse_ss_lora");
  TempDirGuard dir_zero("muse_ss_zero");
  const std::vector<int32_t> subset_layers = {1, 3};
  build_solospec_peft_dir(dir_lora.dir, arch, subset_layers, 0.08f);
  build_solospec_peft_dir(dir_zero.dir, arch, subset_layers, 0.0f);

  auto make_engine = [&](bool use_graphs) {
    auto eng = std::make_unique<MuseGlimmerEngine>();
    MuseInitOptions opts{};
    opts.max_ctx = 512;
    opts.max_batch = 64;
    opts.max_slots = 4;
    opts.elastic_kv = true;
    opts.use_graphs = use_graphs;
    opts.weight_mode = MuseWeightMode::Mxfp4;
    opts.kv_quant = kv_quant;
    if (hsaco_env) opts.hsaco_path = hsaco_env;
    std::string err;
    assert(init_engine_with_retry(*eng, opts, err));
    assert(eng->load_from_memory(blob, arch, err));
    return eng;
  };

  const std::vector<int32_t> prompt = {5, 19, 42, 7, 101, 3, 88, 14, 63, 27};
  solospec::SoloSpecCarryState carry{};
  carry.valid_len = 4;
  for (int32_t j = 1; j < 4; ++j) {
    carry.slots[static_cast<size_t>(j)].count = 2;
    carry.slots[static_cast<size_t>(j)].entries[0] = {static_cast<int32_t>(10 + j), 0.75f};
    carry.slots[static_cast<size_t>(j)].entries[1] = {static_cast<int32_t>(20 + j), 0.25f};
  }

  solospec::VellumTreePlan plan{};
  plan.base_pos = 10;
  plan.n_nodes = 6;
  const int32_t ttoks[6] = {7, 21, 35, 49, 63, 77};
  const int32_t parents[6] = {-1, 0, 0, 1, 2, 3};
  for (int32_t m = 0; m < 6; ++m) {
    plan.token_ids[static_cast<size_t>(m)] = ttoks[m];
    plan.parent_idx[static_cast<size_t>(m)] = parents[m];
  }
  assert(plan.rebuild_metadata());
  assert(plan.validate());

  const float tol = (kv_quant == tq_kv::VellumKvQuantMode::TQ4) ? 1.5e-1f : 5e-2f;
  const auto p_dlg = dir_lora.dir / "dl_g.bin";
  const auto p_tlg = dir_lora.dir / "tree_lg.bin";
  const auto p_tclg = dir_lora.dir / "tree_carry_lg.bin";

  MuseGlimmerEngine::TreeVerifyCarrySpec cv_spec{};
  cv_spec.n_nodes = 3;
  const uint32_t carry_bidir_mask = plan.ancestry_mask[4] | (1u << 6) | (1u << 7) | (1u << 8);
  for (int32_t c = 0; c < cv_spec.n_nodes; ++c) {
    cv_spec.token_ids[static_cast<size_t>(c)] = -1;
    cv_spec.logical_pos[static_cast<size_t>(c)] = plan.base_pos + 3 + c;
    cv_spec.ancestry_mask[static_cast<size_t>(c)] = carry_bidir_mask;
    cv_spec.soft_slots[static_cast<size_t>(c)] = carry.slots[static_cast<size_t>(1 + c)];
  }
  cv_spec.apply_lora = true;

  // Phase A: Graphed SoloSpec draft, tree verify, sequential path parity, WAR KV compaction
  run_isolated([&]() {
    auto eg = make_engine(true);
    std::string err;
    assert(!eg->load_solospec_adapter(dir_lora.dir / "nonexistent.gguf", err));
    assert(eg->load_solospec_adapter(dir_lora.dir, err));
    assert(eg->has_solospec());
    assert(eg->solospec_adapter().config.draft_layer_ids == subset_layers);

    int32_t tok0 = -1;
    assert(eg->prefill_slot(0, prompt, tok0, nullptr, err));
    const int32_t base_pos = eg->slot_pos(0);
    assert(base_pos == 10);

    std::vector<float> dl_g, dh_g, dl_noc, tree_lg;
    assert(eg->forward_solospec_draft(0, 7, 1, &carry, dl_g, &dh_g, err));
    assert(eg->slot_pos(0) == base_pos);
    assert(dl_g.size() == static_cast<size_t>(4 * arch.vocab_size));
    assert(dh_g.size() == static_cast<size_t>(4 * arch.dim));

    assert(eg->forward_solospec_draft(0, 7, 1, nullptr, dl_noc, nullptr, err));
    assert(max_abs_diff(dl_g, dl_noc) > 1e-4f);

    assert(eg->forward_tree_verify(0, plan, tree_lg, err));

    const int32_t V = arch.vocab_size;
    float max_node_diff = 0.0f;
    for (int32_t m = 0; m < 6; ++m) {
      std::vector<int32_t> path_toks;
      for (int32_t cur = m; cur >= 0; cur = parents[cur]) path_toks.push_back(ttoks[cur]);
      std::reverse(path_toks.begin(), path_toks.end());

      eg->reset_slot(1);
      int32_t seq_tok = -1;
      std::vector<float> seq_lg;
      assert(eg->prefill_slot(1, prompt, seq_tok, nullptr, err));
      for (size_t k = 0; k < path_toks.size(); ++k) {
        const int32_t one[1] = {path_toks[k]};
        assert(eg->prefill_slot(1, one, seq_tok, (k + 1 == path_toks.size()) ? &seq_lg : nullptr, err));
      }
      const float* node_ptr = tree_lg.data() + static_cast<size_t>(m) * V;
      int32_t tree_tok = 0;
      float node_diff = 0.0f, top1 = -1e30f, top2 = -1e30f;
      for (int32_t v = 0; v < V; ++v) {
        if (node_ptr[v] > node_ptr[tree_tok]) tree_tok = v;
        const float lv = seq_lg[static_cast<size_t>(v)];
        if (lv > top1) { top2 = top1; top1 = lv; }
        else if (lv > top2) { top2 = lv; }
        node_diff = std::max(node_diff, std::fabs(node_ptr[v] - lv));
      }
      max_node_diff = std::max(max_node_diff, node_diff);
      assert(node_diff <= tol);
      if ((top1 - top2) > 2.0f * node_diff) {
        assert(tree_tok == seq_tok);
      }
    }
    assert(max_node_diff <= tol);

    std::vector<float> tree_carry_lg, tree_carry_nolo, tree_carry_disc;
    assert(eg->forward_tree_verify_with_carry(0, plan, cv_spec, tree_carry_lg, err));
    assert(tree_carry_lg.size() == static_cast<size_t>((plan.n_nodes + cv_spec.n_nodes) * V));
    auto cv_nolo = cv_spec;
    cv_nolo.apply_lora = false;
    assert(eg->forward_tree_verify_with_carry(0, plan, cv_nolo, tree_carry_nolo, err));
    auto cv_disc = cv_spec;
    for (int32_t c = 0; c < cv_disc.n_nodes; ++c) cv_disc.soft_slots[static_cast<size_t>(c)] = {};
    assert(eg->forward_tree_verify_with_carry(0, plan, cv_disc, tree_carry_disc, err));

    const size_t verify_elems = static_cast<size_t>(plan.n_nodes) * static_cast<size_t>(V);
    float md_verify_nolo = 0.0f, md_verify_plain = 0.0f;
    for (size_t i = 0; i < verify_elems; ++i) {
      md_verify_nolo = std::max(md_verify_nolo, std::fabs(tree_carry_lg[i] - tree_carry_nolo[i]));
      md_verify_plain = std::max(md_verify_plain, std::fabs(tree_carry_lg[i] - tree_lg[i]));
    }
    assert(md_verify_nolo == 0.0f);
    assert(md_verify_plain <= tol);

    float md_carry_lora = 0.0f, md_carry_soft = 0.0f;
    for (size_t i = verify_elems; i < tree_carry_lg.size(); ++i) {
      md_carry_lora = std::max(md_carry_lora, std::fabs(tree_carry_lg[i] - tree_carry_nolo[i]));
      md_carry_soft = std::max(md_carry_soft, std::fabs(tree_carry_lg[i] - tree_carry_disc[i]));
    }
    assert(md_carry_lora > 1e-4f);
    assert(md_carry_soft > 1e-4f);
    write_pod_vec(p_tclg, tree_carry_lg);

    const int32_t acc_path[3] = {0, 2, 4};
    assert(eg->compact_tree_kv(0, plan, acc_path, err));
    assert(eg->slot_pos(0) == base_pos + 3);

    eg->reset_slot(2);
    int32_t ref_tok = -1;
    assert(eg->prefill_slot(2, prompt, ref_tok, nullptr, err));
    const int32_t acc_toks[3] = {7, 35, 63};
    assert(eg->prefill_slot(2, acc_toks, ref_tok, nullptr, err));

    const int32_t follow_toks[2] = {91, 105};
    for (int step = 0; step < 2; ++step) {
      int32_t t0 = -1, t2 = -1;
      std::vector<float> l0, l2;
      const int32_t one[1] = {follow_toks[step]};
      assert(eg->prefill_slot(0, one, t0, &l0, err));
      assert(eg->prefill_slot(2, one, t2, &l2, err));
      assert(t0 == t2);
      assert(max_abs_diff(l0, l2) <= tol);
    }

    eg->reset_all_slots();
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
    {
      const auto ms = eg->memory_stats();
      assert(ms.kv_full_resident_bytes == 0);
      assert(ms.kv_swa_resident_bytes == 0);
    }
#endif
    write_pod_vec(p_dlg, dl_g);
    write_pod_vec(p_tlg, tree_lg);
    std::printf("[%s] tree verify max_node_diff=%.2e (tol=%.2e)\n", label, max_node_diff, tol);
  });

  // Phase B: Ungraphed engine parity + zero-LoRA comparison
  run_isolated([&]() {
    const auto dl_g = read_pod_vec<float>(p_dlg);
    const auto tree_lg = read_pod_vec<float>(p_tlg);
    auto en = make_engine(false);
    std::string err;
    assert(en->load_solospec_adapter(dir_lora.dir, err));
    int32_t tok0 = -1;
    assert(en->prefill_slot(0, prompt, tok0, nullptr, err));

    std::vector<float> dl_n, dh_n, dl_zero, tree_ln;
    assert(en->forward_solospec_draft(0, 7, 1, &carry, dl_n, &dh_n, err));
    assert(max_abs_diff(dl_g, dl_n) <= 1e-5f);

    assert(en->load_solospec_adapter(dir_lora.dir, err));
    std::vector<float> tree_carry_ln;
    assert(en->forward_tree_verify_with_carry(0, plan, cv_spec, tree_carry_ln, err));
    const float md_carry_graph = max_abs_diff(read_pod_vec<float>(p_tclg), tree_carry_ln);
    assert(md_carry_graph <= 1e-5f);

    assert(en->load_solospec_adapter(dir_zero.dir, err));
    assert(en->forward_solospec_draft(0, 7, 1, &carry, dl_zero, nullptr, err));
    assert(max_abs_diff(dl_n, dl_zero) > 1e-4f);

    assert(en->forward_tree_verify(0, plan, tree_ln, err));
    const float md_tree_graph = max_abs_diff(tree_lg, tree_ln);
    assert(md_tree_graph <= 1e-5f);
    std::printf("[%s] PASS: SoloSpec draft(LoRA+carry+subset), tree verify (graph_diff=%.2e), carry_in_verify(graph=%.2e), WAR compact_tree_kv!\n",
                label, md_tree_graph, md_carry_graph);
  });
}

void run_long_context_8k_test(const char* hsaco_env) {
  MuseGlimmerArchConfig arch{};
  arch.dim = 128;
  arch.intermediate_size = 256;
  arch.n_layers = 2;
#if ANNUL_MUSE_HAS_GPU
  arch.n_heads = 16;  // 16:1 GQA exercises FA2_tq4 + Split-K on GPU
#else
  arch.n_heads = 2;   // Keeps host ASan CPU O(N^2) under ~5s while testing >8K TQ4 KV
#endif
  arch.n_kv_heads = 1;
  arch.head_dim = 128;
  arch.vocab_size = 128;
  arch.sliding_window = 64;
  arch.rms_norm_eps = 1e-5f;
  arch.post_norm_eps = 1e-8f;
  arch.qk_scale_factor = 3.87f;
  arch.output_multiplier = 0.25f;
  arch.final_logit_softcapping = 20.0f;
  arch.default_rope_theta = 500000.0f;
  arch.is_sliding = {true, false};
  arch.layer_rope_theta = {500000.0f, 0.0f};

  DetRng rng(20261219ull);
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
  const auto blob = serialize_safetensors(ts);

  MuseGlimmerEngine engine;
  MuseInitOptions opts{};
  opts.max_ctx = 8448;
  opts.max_batch = 8448;
  opts.max_slots = 2;
  opts.elastic_kv = true;
  opts.use_graphs = true;
  opts.weight_mode = MuseWeightMode::Mxfp4;
  opts.kv_quant = tq_kv::VellumKvQuantMode::TQ4;
  if (hsaco_env) opts.hsaco_path = hsaco_env;
  std::string err;
  assert(init_engine_with_retry(engine, opts, err));
  assert(engine.load_from_memory(blob, arch, err));

  constexpr int32_t kLen = 8256;  // > 8192 (8K+)
  std::vector<int32_t> long_p(kLen);
  for (int32_t i = 0; i < kLen; ++i) long_p[static_cast<size_t>(i)] = (i * 41 + 17) % 128;

  int32_t tok_full = -1, tok_split = -1;
  std::vector<float> l_full, l_split;
  assert(engine.prefill_slot(0, long_p, tok_full, &l_full, err));
  assert(engine.prefill_slot(1, std::span<const int32_t>(long_p.data(), kLen - 1), tok_split, nullptr, err));
  const int32_t last[1] = {long_p[kLen - 1]};
  assert(engine.prefill_slot(1, last, tok_split, &l_split, err));

  const float md = max_abs_diff(l_full, l_split);
  assert(tok_full == tok_split);
  assert(md < 1e-1f);

  // Run 2 more decode steps at >8K on both slots
  for (int step = 0; step < 2; ++step) {
    const int32_t one0[1] = {tok_full};
    const int32_t one1[1] = {tok_split};
    assert(engine.prefill_slot(0, one0, tok_full, &l_full, err));
    assert(engine.prefill_slot(1, one1, tok_split, &l_split, err));
    assert(tok_full == tok_split);
    assert(max_abs_diff(l_full, l_split) < 1e-1f);
  }

  engine.reset_all_slots();
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
  {
    const auto ms = engine.memory_stats();
    assert(ms.kv_full_resident_bytes == 0);
    assert(ms.kv_swa_resident_bytes == 0);
  }
#endif
  std::printf("[>8K-TQ4] PASS: seq_len=%d FA2_tq4 vs Split-K parity tok=%d vs %d max_diff=%.2e\n",
              kLen, tok_full, tok_split, md);
}

void run_parse_layer_spec_test() {
  std::vector<uint8_t> mask;
  std::string err;
  assert(MuseGlimmerEngine::parse_layer_spec("", 4, mask, err));
  assert((mask == std::vector<uint8_t>{0, 0, 0, 0}));
  assert(MuseGlimmerEngine::parse_layer_spec("0, 2-3", 4, mask, err));
  assert((mask == std::vector<uint8_t>{1, 0, 1, 1}));
  assert(MuseGlimmerEngine::parse_layer_spec(" 1-2 , 1 ", 4, mask, err));
  assert((mask == std::vector<uint8_t>{0, 1, 1, 0}));
  assert(!MuseGlimmerEngine::parse_layer_spec("4", 4, mask, err));
  assert(!MuseGlimmerEngine::parse_layer_spec("3-1", 4, mask, err));
  assert(!MuseGlimmerEngine::parse_layer_spec("1,", 4, mask, err));
  assert(!MuseGlimmerEngine::parse_layer_spec("abc", 4, mask, err));
  assert(!MuseGlimmerEngine::parse_layer_spec("0", 0, mask, err));
}

void run_keep_bf16_o_proj_and_pack_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    const char* hsaco_env) {
  run_parse_layer_spec_test();

#if ANNUL_MUSE_HAS_GPU
  TempDirGuard src_dir("muse_bf16o_src");
  TempDirGuard packed_dir("muse_bf16o_packed");
  TempDirGuard io_dir("muse_bf16o_io");

  {
    std::ofstream cfg(src_dir.dir / "config.json", std::ios::trunc);
    assert(cfg.good());
    cfg << "{\n"
        << "  \"hidden_size\": " << arch.dim << ",\n"
        << "  \"intermediate_size\": " << arch.intermediate_size << ",\n"
        << "  \"num_hidden_layers\": " << arch.n_layers << ",\n"
        << "  \"num_attention_heads\": " << arch.n_heads << ",\n"
        << "  \"num_key_value_heads\": " << arch.n_kv_heads << ",\n"
        << "  \"head_dim\": " << arch.head_dim << ",\n"
        << "  \"vocab_size\": " << arch.vocab_size << ",\n"
        << "  \"max_position_embeddings\": " << arch.max_position_embeddings << ",\n"
        << "  \"sliding_window\": " << arch.sliding_window << ",\n"
        << "  \"rms_norm_eps\": " << arch.rms_norm_eps << ",\n"
        << "  \"post_norm_eps\": " << arch.post_norm_eps << ",\n"
        << "  \"qk_scale_factor\": " << arch.qk_scale_factor << ",\n"
        << "  \"output_multiplier\": " << arch.output_multiplier << ",\n"
        << "  \"final_logit_softcapping\": " << arch.final_logit_softcapping << ",\n"
        << "  \"rope_theta\": " << arch.default_rope_theta << ",\n"
        << "  \"layer_types\": [\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"full_attention\"]\n"
        << "}\n";
    assert(cfg.good());
    std::ofstream st(src_dir.dir / "model.safetensors", std::ios::binary | std::ios::trunc);
    st.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
    assert(st.good());
  }

  std::string err;
  assert(MuseGlimmerEngine::pack_mxfp4_dir(src_dir.dir, {}, packed_dir.dir, err, "1,3"));

  // Inspect packed manifest header & PackKind (0=VecF32, 1=MatrixMxfp4, 2=MatrixQ8, 3=MatrixBf16)
  {
    struct Hdr {
      char magic[8];
      uint32_t version, weight_mode, n_layers, n_items, n_slabs, reserved;
    } hdr{};
    struct Meta {
      uint32_t kind;
      int32_t rows, cols, sc_stride;
      uint32_t slab_idx, reserved;
      uint64_t slab_off, sc_off, bytes;
    };
    static_assert(sizeof(Hdr) == 32 && sizeof(Meta) == 48);
    std::ifstream ifs(packed_dir.dir / "muse_target.amuse", std::ios::binary);
    assert(ifs.good());
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    assert(std::memcmp(hdr.magic, "AMUSE001", 8) == 0);
    assert(hdr.version == 1 && hdr.n_layers == 4 && hdr.n_items == 3u + 4u * 8u);
    std::vector<Meta> metas(hdr.n_items);
    ifs.read(reinterpret_cast<char*>(metas.data()), static_cast<std::streamsize>(metas.size() * sizeof(Meta)));
    assert(ifs.good());
    assert(metas[0].kind == 2u && metas[1].kind == 0u && metas[2].kind == 2u);
    for (uint32_t l = 0; l < 4u; ++l) {
      const size_t base = 3u + static_cast<size_t>(l) * 8u;
      assert(metas[base + 4u].kind == 1u);  // qkvg stays MatrixMxfp4
      assert(metas[base + 5u].kind == ((l == 1u || l == 3u) ? 3u : 1u));  // o_proj MatrixBf16 on {1,3}
      assert(metas[base + 6u].kind == 1u);  // gate_up stays MatrixMxfp4
      assert(metas[base + 7u].kind == 1u);  // down stays MatrixMxfp4
    }
  }

  const std::vector<int32_t> p = {5, 19, 42, 7, 101, 3, 88, 14, 63, 27};
  const auto p_pack = io_dir.dir / "lg_pack.bin";
  const auto p_dir = io_dir.dir / "lg_dir.bin";
  const auto p_plain = io_dir.dir / "lg_plain.bin";
  const auto p_toks = io_dir.dir / "toks.bin";

  auto make_opts = [&](const std::string& spec) {
    MuseInitOptions opts{};
    opts.max_ctx = 128;
    opts.max_batch = 64;
    opts.max_slots = 2;
    opts.elastic_kv = true;
    opts.use_graphs = true;
    opts.weight_mode = MuseWeightMode::Mxfp4;
    opts.kv_quant = tq_kv::VellumKvQuantMode::FP16;
    opts.keep_bf16_o_proj = spec;
    if (hsaco_env) opts.hsaco_path = hsaco_env;
    return opts;
  };

  // Scope 1a: mismatch rejection
  run_isolated([&]() {
    MuseGlimmerEngine bad;
    std::string lerr;
    assert(init_engine_with_retry(bad, make_opts("0"), lerr));
    assert(!bad.load_model_dir(packed_dir.dir, lerr));
  });

  // Scope 1b: packed .amuse keep_bf16_o_proj="1,3" load & decode
  run_isolated([&]() {
    MuseGlimmerEngine eg;
    std::string lerr;
    assert(init_engine_with_retry(eg, make_opts("1,3"), lerr));
    assert(eg.load_model_dir(packed_dir.dir, lerr));
    int32_t t0 = -1, t1 = -1;
    std::vector<float> l0, l1;
    assert(eg.prefill_slot(0, p, t0, &l0, lerr));
    assert(eg.prefill_slot(1, std::span<const int32_t>(p.data(), 6u), t1, nullptr, lerr));
    std::vector<int32_t> bt;
    std::vector<float> bl;
    const std::vector<int32_t> bs = {0, 1};
    const std::vector<int32_t> ct = {t0, 41};
    assert(eg.decode_slots_batch(bs, ct, bt, &bl, lerr));
    l0.insert(l0.end(), bl.begin(), bl.end());
    write_pod_vec(p_pack, l0);
    write_pod_vec(p_toks, std::vector<int32_t>{t0, bt[0], bt[1]});
  });

  // Scope 2: direct Safetensors load_from_memory with keep_bf16_o_proj="1,3"
  run_isolated([&]() {
    MuseGlimmerEngine eg;
    std::string lerr;
    assert(init_engine_with_retry(eg, make_opts("1,3"), lerr));
    assert(eg.load_from_memory(blob, arch, lerr));
    int32_t t0 = -1, t1 = -1;
    std::vector<float> l0;
    assert(eg.prefill_slot(0, p, t0, &l0, lerr));
    assert(eg.prefill_slot(1, std::span<const int32_t>(p.data(), 6u), t1, nullptr, lerr));
    std::vector<int32_t> bt;
    std::vector<float> bl;
    const std::vector<int32_t> bs = {0, 1};
    const std::vector<int32_t> ct = {t0, 41};
    assert(eg.decode_slots_batch(bs, ct, bt, &bl, lerr));
    l0.insert(l0.end(), bl.begin(), bl.end());
    write_pod_vec(p_dir, l0);
    const auto pt = read_pod_vec<int32_t>(p_toks);
    assert(t0 == pt[0] && bt[0] == pt[1] && bt[1] == pt[2]);
  });

  // Scope 3: plain all-MXFP4 load_from_memory (no keep_bf16_o_proj) must differ
  run_isolated([&]() {
    MuseGlimmerEngine eg;
    std::string lerr;
    assert(init_engine_with_retry(eg, make_opts(""), lerr));
    assert(eg.load_from_memory(blob, arch, lerr));
    int32_t t0 = -1, t1 = -1;
    std::vector<float> l0;
    assert(eg.prefill_slot(0, p, t0, &l0, lerr));
    assert(eg.prefill_slot(1, std::span<const int32_t>(p.data(), 6u), t1, nullptr, lerr));
    std::vector<int32_t> bt;
    std::vector<float> bl;
    const std::vector<int32_t> bs = {0, 1};
    const std::vector<int32_t> ct = {t0, 41};
    assert(eg.decode_slots_batch(bs, ct, bt, &bl, lerr));
    l0.insert(l0.end(), bl.begin(), bl.end());
    write_pod_vec(p_plain, l0);
  });

  const auto lp = read_pod_vec<float>(p_pack);
  const auto ld = read_pod_vec<float>(p_dir);
  const auto lq = read_pod_vec<float>(p_plain);
  const float md_pd = max_abs_diff(lp, ld);
  const float md_pq = max_abs_diff(lp, lq);
  assert(md_pd <= 1e-5f);
  assert(md_pq > 1e-4f);
  std::printf("[keep_bf16_o_proj] PASS: .amuse(o_proj={1,3} BF16) vs direct=%.2e, vs all-MXFP4=%.2e\n",
              md_pd, md_pq);
#else
  (void)hsaco_env;
  MuseGlimmerEngine eg;
  MuseInitOptions opts{};
  opts.max_ctx = 128;
  opts.max_batch = 64;
  opts.max_slots = 2;
  opts.weight_mode = MuseWeightMode::Mxfp4;
  opts.keep_bf16_o_proj = "1,3";
  std::string err;
  assert(init_engine_with_retry(eg, opts, err));
  assert(eg.load_from_memory(blob, arch, err));
  const std::vector<int32_t> p = {5, 19, 42, 7, 101, 3, 88, 14};
  int32_t t0 = -1;
  assert(eg.prefill_slot(0, p, t0, nullptr, err));
  std::printf("[keep_bf16_o_proj] PASS: host load_from_memory keep_bf16_o_proj=1,3 tok=%d\n", t0);
#endif
}

void run_kv_pool_and_b32_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    const char* hsaco_env) {
  TempDirGuard io_dir("muse_b32_kvp");
  const auto p_est = io_dir.dir / "est.bin";
  const auto p_lg = io_dir.dir / "b32_g.bin";
  const auto p_tg = io_dir.dir / "t32_g.bin";

#if ANNUL_MUSE_HAS_GPU
  // Measure single-slot KV bytes & verify kv_pool_tokens metadata
  run_isolated([&]() {
    MuseGlimmerEngine eg;
    MuseInitOptions opts{};
    opts.max_ctx = 256;
    opts.max_batch = 64;
    opts.max_slots = 4;
    opts.elastic_kv = true;
    opts.kv_pool_tokens = 128;
    opts.weight_mode = MuseWeightMode::Mxfp4;
    opts.kv_quant = tq_kv::VellumKvQuantMode::TQ4;
    if (hsaco_env) opts.hsaco_path = hsaco_env;
    std::string err;
    assert(init_engine_with_retry(eg, opts, err));
    assert(eg.load_from_memory(blob, arch, err));
    const size_t one_slot = eg.estimate_slot_kv_bytes(16);
    assert(one_slot > 0u);
    const auto ms = eg.memory_stats();
    assert(ms.kv_pool_tokens == 128);
    assert(ms.kv_pool_limit_bytes > 0u);
    write_pod_vec(p_est, std::vector<uint64_t>{static_cast<uint64_t>(one_slot)});
  });

  // Enforce explicit kv_pool_bytes fitting 1 backed slot -> second slot triggers LRU eviction
  run_isolated([&]() {
    const size_t one_slot = static_cast<size_t>(read_pod_vec<uint64_t>(p_est)[0]);
    MuseGlimmerEngine eg;
    MuseInitOptions opts{};
    opts.max_ctx = 256;
    opts.max_batch = 64;
    opts.max_slots = 4;
    opts.elastic_kv = true;
    opts.kv_pool_bytes = one_slot + one_slot / 4u;
    opts.weight_mode = MuseWeightMode::Mxfp4;
    opts.kv_quant = tq_kv::VellumKvQuantMode::TQ4;
    if (hsaco_env) opts.hsaco_path = hsaco_env;
    std::string err;
    assert(init_engine_with_retry(eg, opts, err));
    assert(eg.load_from_memory(blob, arch, err));
    const std::vector<int32_t> p = {5, 19, 42, 7, 101, 3};
    int32_t tok = -1;
    assert(eg.prefill_slot(0, p, tok, nullptr, err));
    const auto ms0 = eg.memory_stats();
    assert(ms0.active_slots == 1 && ms0.kv_pool_used_bytes > 0u &&
           ms0.kv_pool_used_bytes <= ms0.kv_pool_limit_bytes);
    assert(eg.prefill_slot(1, p, tok, nullptr, err));
    const auto ms1 = eg.memory_stats();
    assert(eg.slot_pos(0) == 0 && eg.slot_pos(1) == 6);
    assert(ms1.active_slots == 1 && ms1.kv_pool_used_bytes <= ms1.kv_pool_limit_bytes);
    std::printf("[kv_pool] PASS: LRU eviction under kv_pool_bytes=%zu (used=%zu B)\n",
                ms1.kv_pool_limit_bytes, ms1.kv_pool_used_bytes);
  });
#endif

  // B = 8, 16, 32 batched decode parity (graphed vs ungraphed + vs single-slot M=1)
  auto make_b32_opts = [&](bool use_graphs) {
    MuseInitOptions opts{};
    opts.max_ctx = 128;
    opts.max_batch = 64;
    opts.max_slots = 32;
    opts.elastic_kv = true;
    opts.use_graphs = use_graphs;
    opts.weight_mode = MuseWeightMode::Mxfp4;
    opts.kv_quant = tq_kv::VellumKvQuantMode::TQ4;
    if (hsaco_env) opts.hsaco_path = hsaco_env;
    return opts;
  };
  auto run_b32_pass = [&](MuseGlimmerEngine& eg, std::vector<float>& all_logits, std::vector<int32_t>& all_toks) {
    std::string err;
    for (int32_t s = 0; s < 32; ++s) {
      const int32_t plen = 3 + (s % 5);
      std::vector<int32_t> ps(static_cast<size_t>(plen));
      for (int32_t k = 0; k < plen; ++k) ps[static_cast<size_t>(k)] = (s * 17 + k * 9 + 3) % 128;
      int32_t dummy = -1;
      assert(eg.prefill_slot(s, ps, dummy, nullptr, err));
    }
    all_logits.clear();
    all_toks.clear();
    for (int32_t B : {8, 16, 32}) {
      std::vector<int32_t> slots(static_cast<size_t>(B)), cur(static_cast<size_t>(B));
      for (int32_t i = 0; i < B; ++i) {
        slots[static_cast<size_t>(i)] = i;
        cur[static_cast<size_t>(i)] = (i * 11 + B) % 128;
      }
      std::vector<int32_t> out_toks;
      std::vector<float> out_lg;
      assert(eg.decode_slots_batch(slots, cur, out_toks, &out_lg, err));
      all_toks.insert(all_toks.end(), out_toks.begin(), out_toks.end());
      all_logits.insert(all_logits.end(), out_lg.begin(), out_lg.end());
    }
  };

  run_isolated([&]() {
    MuseGlimmerEngine eg;
    std::string err;
    assert(init_engine_with_retry(eg, make_b32_opts(true), err));
    assert(eg.load_from_memory(blob, arch, err));
    std::vector<float> lg;
    std::vector<int32_t> tg;
    run_b32_pass(eg, lg, tg);
    write_pod_vec(p_lg, lg);
    write_pod_vec(p_tg, tg);
  });

  run_isolated([&]() {
    MuseGlimmerEngine en;
    std::string err;
    assert(init_engine_with_retry(en, make_b32_opts(false), err));
    assert(en.load_from_memory(blob, arch, err));
    std::vector<float> ln;
    std::vector<int32_t> tn;
    run_b32_pass(en, ln, tn);
    const auto lg = read_pod_vec<float>(p_lg);
    const auto tg = read_pod_vec<int32_t>(p_tg);
    assert(tn == tg);
    const float md_graph = max_abs_diff(lg, ln);
    assert(md_graph <= 1e-5f);

    // Compare B=32 slot samples against sequential M=1 single-slot decode
    const int32_t V = arch.vocab_size;
    float md_seq = 0.0f;
    for (int32_t s : {0, 7, 15, 23, 31}) {
      const int32_t plen = 3 + (s % 5);
      std::vector<int32_t> ps(static_cast<size_t>(plen));
      for (int32_t k = 0; k < plen; ++k) ps[static_cast<size_t>(k)] = (s * 17 + k * 9 + 3) % 128;
      en.reset_slot(0);
      int32_t t_seq = -1;
      assert(en.prefill_slot(0, ps, t_seq, nullptr, err));
      for (int32_t step_b : {8, 16}) {
        if (s < step_b) {
          const int32_t one[1] = {(s * 11 + step_b) % 128};
          assert(en.prefill_slot(0, one, t_seq, nullptr, err));
        }
      }
      std::vector<float> l_seq;
      const int32_t one32[1] = {(s * 11 + 32) % 128};
      assert(en.prefill_slot(0, one32, t_seq, &l_seq, err));
      const size_t off = static_cast<size_t>(8 + 16 + s) * static_cast<size_t>(V);
      float slot_md = 0.0f;
      float top1 = -1e30f, top2 = -1e30f;
      for (int32_t v = 0; v < V; ++v) {
        const float lv = l_seq[static_cast<size_t>(v)];
        if (lv > top1) { top2 = top1; top1 = lv; }
        else if (lv > top2) { top2 = lv; }
        slot_md = std::max(slot_md, std::fabs(lg[off + static_cast<size_t>(v)] - lv));
      }
      if ((top1 - top2) > 0.30f) {
        assert(tg[8 + 16 + static_cast<size_t>(s)] == t_seq);
      }
      md_seq = std::max(md_seq, slot_md);
    }
    assert(md_seq < 1.5e-1f);
    std::printf("[B=8/16/32] PASS: batched decode parity graph_diff=%.2e seq_diff=%.2e\n", md_graph, md_seq);
  });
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
  if (run_bf16) run_isolated([&]() { run_mode_test(arch, blob, MuseWeightMode::Bf16, tq_kv::VellumKvQuantMode::FP16, hsaco_env, "BF16-FP16KV"); });
  if (run_mxfp4) {
    run_isolated([&]() { run_mode_test(arch, blob, MuseWeightMode::Mxfp4, tq_kv::VellumKvQuantMode::FP16, hsaco_env, "MXFP4-FP16KV"); });
    run_graph_and_fa2_parity_test(arch, blob, MuseWeightMode::Mxfp4, tq_kv::VellumKvQuantMode::FP16, hsaco_env, "MXFP4-FP16KV");
    run_solospec_test(arch, blob, tq_kv::VellumKvQuantMode::FP16, hsaco_env, "SoloSpec-FP16KV");
    run_keep_bf16_o_proj_and_pack_test(arch, blob, hsaco_env);
  }
  if (run_tq4) {
    run_isolated([&]() { run_mode_test(arch, blob, MuseWeightMode::Mxfp4, tq_kv::VellumKvQuantMode::TQ4, hsaco_env, "MXFP4-TQ4KV"); });
    run_graph_and_fa2_parity_test(arch, blob, MuseWeightMode::Mxfp4, tq_kv::VellumKvQuantMode::TQ4, hsaco_env, "MXFP4-TQ4KV");
    run_solospec_test(arch, blob, tq_kv::VellumKvQuantMode::TQ4, hsaco_env, "SoloSpec-TQ4KV");
    run_kv_pool_and_b32_test(arch, blob, hsaco_env);
    run_isolated([&]() { run_long_context_8k_test(hsaco_env); });
  }
  std::printf("[ALL PASS] Muse Glimmer 1.5 engine test succeeded!\n");
  return 0;
}
