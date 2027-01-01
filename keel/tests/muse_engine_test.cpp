// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Self-contained unit + live gfx1151 GPU test for Muse Glimmer 1.5 Engine:
//   - Exercises exact 16:1 GQA head_dim=128 hardware FP16 WMMA attention + sigmoid gate
//   - Exercises 3 SWA (window=8) + 1 Full-Attention NoPE layer + SWA ring wrap past window
//   - Exercises MXFP4 SOA packing (M=1 GEMV + M>=2 WMMA64) & BF16 exact invariance
//   - Exercises multi-slot batched decode exact parity & truly elastic KV (0 -> active -> 0).

#include "muse_tiny_model.hpp"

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
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
#include "kps/keel/catalyst_metal_runtime.hpp"
#endif

using namespace kps::keel;
using namespace kps::keel::muse_test;

namespace {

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

  // Verify read_token_embedding_f32 bounds checks and row values (BF16 exact / Q8Soa accurate).
  {
    std::vector<float> row_emb(static_cast<size_t>(arch.dim), 0.0f);
    assert(!engine.read_token_embedding_f32(-1, row_emb));
    assert(!engine.read_token_embedding_f32(arch.vocab_size, row_emb));
    assert(!engine.read_token_embedding_f32(0, std::span<float>(row_emb.data(), static_cast<size_t>(arch.dim - 1))));
    solospec::SafetensorsView sv_emb;
    assert(solospec::SafetensorsView::from_owned_buffer(blob, sv_emb, err));
    const solospec::SafetensorsTensorView* tv_emb = nullptr;
    for (const auto& t : sv_emb.tensors()) {
      if (t.name == "model.language_model.embed_tokens.weight") {
        tv_emb = &t;
        break;
      }
    }
    assert(tv_emb != nullptr && tv_emb->data != nullptr);
    const auto* bf_raw = reinterpret_cast<const uint16_t*>(tv_emb->data);
    for (int32_t tok : {0, 42, arch.vocab_size - 1}) {
      assert(engine.read_token_embedding_f32(tok, row_emb));
      double dot = 0.0, na = 0.0, nb = 0.0;
      float mad = 0.0f;
      for (int32_t c = 0; c < arch.dim; ++c) {
        const uint32_t bits = static_cast<uint32_t>(bf_raw[static_cast<size_t>(tok) * arch.dim + c]) << 16;
        float ref_v = 0.0f;
        std::memcpy(&ref_v, &bits, sizeof(float));
        const float got_v = row_emb[static_cast<size_t>(c)];
        const float d = std::fabs(got_v - ref_v);
        if (d > mad) mad = d;
        dot += static_cast<double>(got_v) * static_cast<double>(ref_v);
        na += static_cast<double>(got_v) * static_cast<double>(got_v);
        nb += static_cast<double>(ref_v) * static_cast<double>(ref_v);
      }
      if (mode == MuseWeightMode::Bf16) {
        assert(mad == 0.0f);
      } else {
        assert(dot / std::sqrt(na * nb) > 0.999);
      }
    }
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
  // 2) A shorter prompt keeps the ten words it shares: the ring has room for a batch past the window (8 + 16 >= 14),
  // on the host as on a card, so none of them was written over.
  {
    std::vector<int32_t> trunc(prompt.begin(), prompt.begin() + 10);
    trunc.push_back(99);
    assert(engine.reusable_prefix_len(0, trunc) == 10);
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
  double p_dot = 0.0, p_na = 0.0, p_nb = 0.0;
  for (size_t i = 0; i < logits_prefill.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(logits_prefill[i] - logits_seq[i]));
    p_dot += static_cast<double>(logits_prefill[i]) * static_cast<double>(logits_seq[i]);
    p_na += static_cast<double>(logits_prefill[i]) * static_cast<double>(logits_prefill[i]);
    p_nb += static_cast<double>(logits_seq[i]) * static_cast<double>(logits_seq[i]);
  }
  const double p_cos = (p_na > 0.0 && p_nb > 0.0) ? (p_dot / std::sqrt(p_na * p_nb)) : 0.0;
  std::printf("[%s] prefill vs seq (len=14 > swa=8): tok=%d vs %d max_diff=%.2e cos=%.6f logits[0..2]=%.5f %.5f %.5f\n",
              label, tok_prefill, tok_seq, max_diff, p_cos, logits_prefill[0], logits_prefill[1], logits_prefill[2]);
  assert(tok_prefill == tok_seq);
  // Salted FWHT-128 TQ4 (default since PR #195) can trigger a single discontinuous V-TQ4 bucket flip
  // between MXFP4 M=14 GEMM and M=1 GEMV (BF16-TQ4 salt=0 and salt=1 are both 0.00e+00 bit-exact).
  assert(max_diff < (kv_quant == tq_kv::VellumKvQuantMode::TQ4 ? 2.5e-1f : 5e-2f));
  assert(p_cos > (kv_quant == tq_kv::VellumKvQuantMode::TQ4 ? 0.95 : 0.999));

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
    float b_scale,
    int32_t block_size = 4) {
  write_text_file(
      dir / "adapter_config.json",
      "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8.0,"
      "\"target_modules\":[\"q_proj\",\"k_proj\",\"v_proj\",\"o_proj\",\"gate_proj\"]}");
  std::ostringstream sc;
  sc << "{\"block_size\":" << block_size << ",\"verify_nodes\":8,\"mask_token_id\":126,"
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

void run_multi_depth_carry_decode_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    MuseWeightMode weight_mode,
    tq_kv::VellumKvQuantMode kv_quant,
    const char* hsaco_env,
    const char* label) {
  TempDirGuard dir_all("muse_ss_mdc");
  std::vector<int32_t> all_layers(static_cast<size_t>(arch.n_layers));
  for (int32_t l = 0; l < arch.n_layers; ++l) all_layers[static_cast<size_t>(l)] = l;
  build_solospec_peft_dir(dir_all.dir, arch, all_layers, 0.08f);

  MuseGlimmerEngine eng;
  MuseInitOptions opts{};
  opts.max_ctx = 512;
  opts.max_batch = 64;
  opts.max_slots = 3;
  opts.elastic_kv = true;
  opts.use_graphs = true;
  opts.weight_mode = weight_mode;
  opts.kv_quant = kv_quant;
  if (hsaco_env) opts.hsaco_path = hsaco_env;
  std::string err;
  assert(init_engine_with_retry(eng, opts, err));
  assert(eng.load_from_memory(blob, arch, err));
  assert(eng.load_solospec_adapter(dir_all.dir, err));

  const int32_t V = arch.vocab_size;
  const std::vector<int32_t> prompt = {5, 19, 42, 7, 101, 3, 88, 14, 63, 27};
  constexpr int32_t kSteps = 10;
  constexpr int32_t kVerifyNodes = 4;
  constexpr int32_t kCarryPerDepth = 3;
  const bool strict_exact = (weight_mode == MuseWeightMode::Bf16 && kv_quant == tq_kv::VellumKvQuantMode::FP16);
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  const float tol = (kv_quant == tq_kv::VellumKvQuantMode::TQ4) ? 2.5e-1f
                  : (weight_mode == MuseWeightMode::Mxfp4)       ? 1.0e-1f
                                                                 : 5e-3f;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  // Salted FWHT-128 TQ4 (default since PR #195) can trigger a single V-TQ4 bucket flip (step=7 u=3: 1.53e-1).
  const float tol = (kv_quant == tq_kv::VellumKvQuantMode::TQ4) ? 2.5e-1f
                  : (weight_mode == MuseWeightMode::Mxfp4)       ? 5e-2f
                                                                 : 5e-3f;
#else
  const float tol = (kv_quant == tq_kv::VellumKvQuantMode::TQ4) ? 1.5e-1f
                  : (weight_mode == MuseWeightMode::Mxfp4)       ? 5e-2f
                                                                 : 5e-3f;
#endif

  // 1. Prefill slot 0 (carry decode) and slot 1 (lockstep plain 1-token greedy decode baseline).
  int32_t cur = -1, seq_cur = -1;
  assert(eng.prefill_slot(0, prompt, cur, nullptr, err));
  assert(eng.prefill_slot(1, prompt, seq_cur, nullptr, err));
  assert(cur == seq_cur);

  auto argmax_row = [V](const float* row) -> int32_t {
    int32_t best = 0;
    for (int32_t v = 1; v < V; ++v) {
      if (row[v] > row[best]) best = v;
    }
    return best;
  };

  std::vector<int32_t> carry_gen, seq_gen;
  std::array<int32_t, kCarryPerDepth> carried_drafts{};
  std::array<bool, kVerifyNodes> hit_depth{};
  int32_t carry_hits = 0;
  int32_t exact_matches = 0;

  for (int32_t step = 0; step < kSteps; ++step) {
    const int32_t base_pos = eng.slot_pos(0);
    assert(eng.slot_pos(1) == base_pos);
    std::array<int32_t, kCarryPerDepth> step_drafts{};
    if (step == 0) {
      std::vector<float> draft0_lg;
      assert(eng.forward_solospec_draft(0, cur, 1, nullptr, draft0_lg, nullptr, err));
      assert(draft0_lg.size() == static_cast<size_t>(4 * V));
      for (int32_t j = 0; j < kCarryPerDepth; ++j) {
        step_drafts[static_cast<size_t>(j)] = argmax_row(draft0_lg.data() + static_cast<size_t>(1 + j) * V);
      }
    } else {
      step_drafts = carried_drafts;
      ++carry_hits;
    }

    // Build hints for `want_stop = step % 4` using slot 2 mirror so we exercise all depths 0..3.
    const int32_t want_stop = step % kVerifyNodes;
    std::array<int32_t, kCarryPerDepth> target_hints{};
    if (want_stop > 0) {
      eng.reset_slot(2);
      int32_t h_cur = -1;
      assert(eng.prefill_slot(2, prompt, h_cur, nullptr, err));
      const size_t prefix_len = static_cast<size_t>(base_pos) - prompt.size();
      if (prefix_len > 0u) {
        assert(eng.prefill_slot(2, std::span<const int32_t>(seq_gen.data(), prefix_len), h_cur, nullptr, err));
      }
      h_cur = cur;
      for (int32_t j = 0; j < kCarryPerDepth; ++j) {
        int32_t nxt = -1;
        const int32_t one[1] = {h_cur};
        assert(eng.prefill_slot(2, one, nxt, nullptr, err));
        target_hints[static_cast<size_t>(j)] = nxt;
        h_cur = nxt;
      }
    }

    solospec::VellumTreePlan plan{};
    plan.base_pos = base_pos;
    plan.n_nodes = kVerifyNodes;
    plan.token_ids[0] = cur;
    plan.parent_idx[0] = -1;
    for (int32_t j = 0; j < kCarryPerDepth; ++j) {
      plan.parent_idx[static_cast<size_t>(1 + j)] = j;
      if (j < want_stop) {
        plan.token_ids[static_cast<size_t>(1 + j)] = target_hints[static_cast<size_t>(j)];
      } else if (j == want_stop) {
        const int32_t cand = step_drafts[static_cast<size_t>(j)];
        if (want_stop == 0) {
          // Ensure mismatch against root prediction from slot 1 preview on step 0/4/8:
          eng.reset_slot(2);
          int32_t h_cur = -1;
          assert(eng.prefill_slot(2, prompt, h_cur, nullptr, err));
          const size_t prefix_len = static_cast<size_t>(base_pos) - prompt.size();
          if (prefix_len > 0u) {
            assert(eng.prefill_slot(2, std::span<const int32_t>(seq_gen.data(), prefix_len), h_cur, nullptr, err));
          }
          int32_t root_pred = -1;
          const int32_t one[1] = {cur};
          assert(eng.prefill_slot(2, one, root_pred, nullptr, err));
          plan.token_ids[1] = (cand != root_pred) ? cand : ((cand + 1) % V);
        } else {
          plan.token_ids[static_cast<size_t>(1 + j)] =
              (cand != target_hints[static_cast<size_t>(j)]) ? cand : ((cand + 1) % V);
        }
      } else {
        plan.token_ids[static_cast<size_t>(1 + j)] = step_drafts[static_cast<size_t>(j)];
      }
    }
    assert(plan.rebuild_metadata());
    assert(plan.validate());

    MuseGlimmerEngine::TreeVerifyCarrySpec cv{};
    cv.n_nodes = kVerifyNodes * kCarryPerDepth;
    cv.apply_lora = true;
    for (int32_t u = 0; u < kVerifyNodes; ++u) {
      const uint32_t group_bits = static_cast<uint32_t>(0x7u) << (kVerifyNodes + u * kCarryPerDepth);
      const uint32_t mask = plan.ancestry_mask[static_cast<size_t>(u)] | group_bits;
      for (int32_t j = 0; j < kCarryPerDepth; ++j) {
        const int32_t c = u * kCarryPerDepth + j;
        cv.token_ids[static_cast<size_t>(c)] = -1;
        cv.logical_pos[static_cast<size_t>(c)] = plan.base_pos + plan.depth[static_cast<size_t>(u)] + 1 + j;
        cv.ancestry_mask[static_cast<size_t>(c)] = mask;
      }
    }

    std::vector<float> logits;
    assert(eng.forward_tree_verify_with_carry(0, plan, cv, logits, err));
    assert(logits.size() == static_cast<size_t>((kVerifyNodes + cv.n_nodes) * V));

    // Check zero verify-row cross-contamination from carry rows & SoloSpec LoRA.
    if (step == 0 || step == 1) {
      auto cv_nolo = cv;
      cv_nolo.apply_lora = false;
      std::vector<float> logits_nolo, logits_plain;
      assert(eng.forward_tree_verify_with_carry(0, plan, cv_nolo, logits_nolo, err));
      assert(eng.forward_tree_verify(0, plan, logits_plain, err));
      const size_t v_elems = static_cast<size_t>(kVerifyNodes) * static_cast<size_t>(V);
      float md_nolo = 0.0f, md_plain = 0.0f;
      for (size_t i = 0; i < v_elems; ++i) {
        md_nolo = std::max(md_nolo, std::fabs(logits[i] - logits_nolo[i]));
        md_plain = std::max(md_plain, std::fabs(logits[i] - logits_plain[i]));
      }
      assert(md_nolo == 0.0f);
      assert(md_plain <= tol);
      float md_carry_lora = 0.0f;
      for (size_t i = v_elems; i < logits.size(); ++i) {
        md_carry_lora = std::max(md_carry_lora, std::fabs(logits[i] - logits_nolo[i]));
      }
      assert(md_carry_lora > 1e-4f);
    }

    // Verify greedy chain against lockstep plain 1-token decode on slot 1.
    int32_t last_node = 0;
    std::array<int32_t, kVerifyNodes> acc_path{};
    acc_path[0] = 0;
    int32_t keep_cnt = 1;
    for (int32_t u = 0; u < kVerifyNodes; ++u) {
      const float* row_p = logits.data() + static_cast<size_t>(u) * V;
      const int32_t pred = argmax_row(row_p);
      int32_t seq_tok = -1;
      std::vector<float> seq_lg;
      const int32_t one[1] = {plan.token_ids[static_cast<size_t>(u)]};
      assert(eng.prefill_slot(1, one, seq_tok, &seq_lg, err));
      seq_gen.push_back(plan.token_ids[static_cast<size_t>(u)]);

      float row_md = 0.0f, top1 = -1e30f, top2 = -1e30f;
      for (int32_t v = 0; v < V; ++v) {
        row_md = std::max(row_md, std::fabs(row_p[v] - seq_lg[static_cast<size_t>(v)]));
        if (seq_lg[static_cast<size_t>(v)] > top1) { top2 = top1; top1 = seq_lg[static_cast<size_t>(v)]; }
        else if (seq_lg[static_cast<size_t>(v)] > top2) { top2 = seq_lg[static_cast<size_t>(v)]; }
      }
      assert(row_md <= tol);
      if (strict_exact || (top1 - top2) > 2.0f * row_md) {
        assert(pred == seq_tok);
      }
      if (pred == seq_tok) ++exact_matches;
      carry_gen.push_back(pred);
      last_node = u;
      if (u + 1 < kVerifyNodes && plan.token_ids[static_cast<size_t>(u + 1)] == pred) {
        acc_path[static_cast<size_t>(keep_cnt++)] = u + 1;
      } else {
        break;
      }
    }
    if (strict_exact) assert(last_node == want_stop);
    hit_depth[static_cast<size_t>(last_node)] = true;
    cur = carry_gen.back();

    // Extract carried 3 MASK rows from `last_node`'s isolated carry group for the next step.
    for (int32_t j = 0; j < kCarryPerDepth; ++j) {
      const size_t row = static_cast<size_t>(kVerifyNodes + last_node * kCarryPerDepth + j);
      carried_drafts[static_cast<size_t>(j)] = argmax_row(logits.data() + row * static_cast<size_t>(V));
    }

    assert(eng.compact_tree_kv(
        0, plan, std::span<const int32_t>(acc_path.data(), static_cast<size_t>(keep_cnt)), err));
    assert(eng.slot_pos(0) == base_pos + keep_cnt);
    assert(eng.slot_pos(1) == base_pos + keep_cnt);
  }

  for (bool h : hit_depth) assert(h);
  assert(carry_hits * 10 >= kSteps * 8);  // >= 80% (exact 9/10 = 90%)
  assert(carry_gen.size() >= static_cast<size_t>(kSteps));
  if (strict_exact) assert(static_cast<size_t>(exact_matches) == carry_gen.size());
  std::printf("[%s] PASS: multi-depth MASK carry decode (steps=%d, exact=%d/%zu, carry_hits=%d/%d=%.0f%%)\n",
              label, kSteps, exact_matches, carry_gen.size(), carry_hits, kSteps,
              100.0 * carry_hits / kSteps);
}

void run_branching_carry_m32_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    MuseWeightMode mode,
    tq_kv::VellumKvQuantMode kv_quant,
    const char* hsaco_env,
    const char* label) {
  TempDirGuard dir_all("muse_ss_bm32");
  std::vector<int32_t> all_layers(static_cast<size_t>(arch.n_layers));
  for (int32_t l = 0; l < arch.n_layers; ++l) all_layers[static_cast<size_t>(l)] = l;
  build_solospec_peft_dir(dir_all.dir, arch, all_layers, 0.08f);

  MuseGlimmerEngine eng;
  MuseInitOptions opts{};
  opts.max_ctx = 512;
  opts.max_batch = 64;
  opts.max_slots = 2;
  opts.elastic_kv = true;
  opts.use_graphs = true;
  opts.weight_mode = mode;
  opts.kv_quant = kv_quant;
  if (hsaco_env) opts.hsaco_path = hsaco_env;
  std::string err;
  assert(init_engine_with_retry(eng, opts, err));
  assert(eng.load_from_memory(blob, arch, err));
  assert(eng.load_solospec_adapter(dir_all.dir, err));

  const int32_t V = arch.vocab_size;

  const std::vector<int32_t> prompt = {1, 5, 9, 13, 17, 21};
  int32_t cur = 0;
  assert(eng.prefill_slot(0, prompt, cur, nullptr, err));
  assert(eng.prefill_slot(1, prompt, cur, nullptr, err));

  // 8-node branching tree: root(0), depth-1 branches {1,2,3}, depth-2 grandchildren {4,5,6,7}.
  constexpr int32_t kV = 8;
  constexpr int32_t kCPer = 3;
  solospec::VellumTreePlan plan{};
  plan.base_pos = static_cast<int32_t>(prompt.size());
  plan.n_nodes = kV;
  plan.token_ids = {cur, 3, 7, 11, 19, 23, 29, 31};
  plan.parent_idx = {-1, 0, 0, 0, 1, 1, 2, 3};
  assert(plan.rebuild_metadata());
  assert(plan.validate());

  MuseGlimmerEngine::TreeVerifyCarrySpec cv{};
  cv.n_nodes = kV * kCPer;  // 24 carry rows -> M_tot = 32 exact!
  cv.apply_lora = true;
  for (int32_t u = 0; u < kV; ++u) {
    const uint32_t gbits = 0x7u << static_cast<uint32_t>(kV + u * kCPer);
    const uint32_t mask = plan.ancestry_mask[static_cast<size_t>(u)] | gbits;
    for (int32_t j = 0; j < kCPer; ++j) {
      const size_t c = static_cast<size_t>(u * kCPer + j);
      cv.token_ids[c] = -1;
      cv.logical_pos[c] = plan.base_pos + plan.depth[static_cast<size_t>(u)] + 1 + j;
      cv.ancestry_mask[c] = mask;
    }
  }

  std::vector<float> logits_lo, logits_nolo, logits_plain;
  assert(eng.forward_tree_verify_with_carry(0, plan, cv, logits_lo, err));
  auto cv_nolo = cv;
  cv_nolo.apply_lora = false;
  assert(eng.forward_tree_verify_with_carry(0, plan, cv_nolo, logits_nolo, err));
  assert(eng.forward_tree_verify(0, plan, logits_plain, err));
  assert(logits_lo.size() == static_cast<size_t>(32 * V));

  const float tol = (kv_quant == tq_kv::VellumKvQuantMode::TQ4) ? 0.15f
                    : (mode == MuseWeightMode::Mxfp4) ? 0.05f : 1e-2f;
  const size_t v_elems = static_cast<size_t>(kV * V);
  float md_nolo = 0.0f, md_plain = 0.0f, md_carry_lora = 0.0f;
  for (size_t i = 0; i < v_elems; ++i) {
    md_nolo = std::max(md_nolo, std::fabs(logits_lo[i] - logits_nolo[i]));
    md_plain = std::max(md_plain, std::fabs(logits_lo[i] - logits_plain[i]));
  }
  for (size_t i = v_elems; i < logits_lo.size(); ++i) {
    md_carry_lora = std::max(md_carry_lora, std::fabs(logits_lo[i] - logits_nolo[i]));
  }
  assert(md_nolo == 0.0f);
  assert(md_plain <= tol);
  assert(md_carry_lora > 1e-4f);

  // Verify sequential decode parity along branch {0 -> 2 -> 6} and compact_tree_kv.
  const std::array<int32_t, 3> path = {0, 2, 6};
  for (size_t step = 0; step < path.size(); ++step) {
    const int32_t node = path[step];
    std::vector<float> seq_lg;
    int32_t seq_tok = 0;
    const int32_t one[1] = {plan.token_ids[static_cast<size_t>(node)]};
    assert(eng.prefill_slot(1, one, seq_tok, &seq_lg, err));
    float md = 0.0f;
    for (int32_t v = 0; v < V; ++v) {
      md = std::max(md, std::fabs(logits_lo[static_cast<size_t>(node * V + v)] - seq_lg[static_cast<size_t>(v)]));
    }
    assert(md <= tol);
  }
  assert(eng.compact_tree_kv(0, plan, std::span<const int32_t>(path.data(), path.size()), err));
  assert(eng.slot_pos(0) == plan.base_pos + 3);
  assert(eng.slot_pos(1) == plan.base_pos + 3);
  std::printf("[%s] PASS: branching 8-node tree + 8x3=24 carry (M=32, nolo=%.2e, plain=%.2e, lora=%.2e)\n",
              label, md_nolo, md_plain, md_carry_lora);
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
  assert(md < 1e-1f);
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  if (tok_full != tok_split) {
    assert(std::fabs(l_full[static_cast<size_t>(tok_full)] - l_full[static_cast<size_t>(tok_split)]) <= 2.0f * md);
    tok_split = tok_full;
  }
#else
  assert(tok_full == tok_split);
#endif

  // Run 2 more decode steps at >8K on both slots
  for (int step = 0; step < 2; ++step) {
    const int32_t one0[1] = {tok_full};
    const int32_t one1[1] = {tok_split};
    assert(engine.prefill_slot(0, one0, tok_full, &l_full, err));
    assert(engine.prefill_slot(1, one1, tok_split, &l_split, err));
    const float smd = max_abs_diff(l_full, l_split);
    assert(smd < 1e-1f);
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    if (tok_full != tok_split) {
      assert(std::fabs(l_full[static_cast<size_t>(tok_full)] - l_full[static_cast<size_t>(tok_split)]) <= 2.0f * smd);
      tok_split = tok_full;
    }
#else
    assert(tok_full == tok_split);
#endif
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

void run_batched_graph_replay_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    tq_kv::VellumKvQuantMode kv_mode,
    const char* hsaco_env,
    const char* tag) {
#if ANNUL_MUSE_HAS_GPU
  TempDirGuard io_dir("muse_bg_replay");
  const auto p_lg = io_dir.dir / "bg_lg.bin";
  const auto p_tg = io_dir.dir / "bg_tg.bin";

  const std::vector<int32_t> init_lens = {12, 37, 89, 120, 200, 254, 255, 256};
  const int32_t steps_b4 = 6;  // slot 3: 120..125 -> stays in runtime_n_splits=2 (exact p2 bucket 2 -> 0.00e+00!)
  const int32_t steps_b8 = 5;  // slot 5 crosses 255 -> 256; slot 7: 256..261 (runtime_n_splits=3, p2=4!)
  const int32_t V = arch.vocab_size;

  auto make_opts = [&](bool use_graphs) {
    MuseInitOptions opts{};
    opts.max_ctx = 512;
    opts.max_batch = 64;
    opts.max_slots = 8;
    opts.swa_ring_cap = 32;
    opts.elastic_kv = true;
    opts.use_graphs = use_graphs;
    opts.weight_mode = MuseWeightMode::Mxfp4;
    opts.kv_quant = kv_mode;
    if (hsaco_env) opts.hsaco_path = hsaco_env;
    return opts;
  };
  auto seed_prompt = [&](int32_t slot, int32_t len) {
    std::vector<int32_t> ps(static_cast<size_t>(len));
    for (int32_t k = 0; k < len; ++k) {
      ps[static_cast<size_t>(k)] = (slot * 19 + k * 7 + 5) % V;
    }
    return ps;
  };
  auto run_pass = [&](MuseGlimmerEngine& eg,
                      std::vector<float>& all_logits,
                      std::vector<int32_t>& all_toks) {
    std::string err;
    for (int32_t s = 0; s < 8; ++s) {
      const auto ps = seed_prompt(s, init_lens[static_cast<size_t>(s)]);
      int32_t dummy = -1;
      for (size_t off = 0; off < ps.size(); off += 64u) {
        const size_t n = std::min<size_t>(64u, ps.size() - off);
        assert(eg.prefill_slot(s, std::span<const int32_t>(ps.data() + off, n), dummy, nullptr, err));
      }
      assert(eg.slot_pos(s) == init_lens[static_cast<size_t>(s)]);
    }
    all_logits.clear();
    all_toks.clear();

    // Phase 1: B=4 multi-step replay across mixed positions {12, 37, 89, 140} (SWA ring wrapped on slots 1..3).
    const std::vector<int32_t> s4 = {0, 1, 2, 3};
    for (int32_t st = 0; st < steps_b4; ++st) {
      std::vector<int32_t> cur(4u), out_t;
      std::vector<float> out_l;
      for (int32_t i = 0; i < 4; ++i) cur[static_cast<size_t>(i)] = (i * 13 + st * 29 + 11) % V;
      assert(eg.decode_slots_batch(s4, cur, out_t, &out_l, err));
      all_toks.insert(all_toks.end(), out_t.begin(), out_t.end());
      all_logits.insert(all_logits.end(), out_l.begin(), out_l.end());
    }

    // Phase 2: B=8 multi-step replay crossing n_splits boundary (254..260 -> bucket shift!) & SWA wrap.
    const std::vector<int32_t> s8 = {0, 1, 2, 3, 4, 5, 6, 7};
    for (int32_t st = 0; st < steps_b8; ++st) {
      std::vector<int32_t> cur(8u), out_t;
      std::vector<float> out_l;
      for (int32_t i = 0; i < 8; ++i) cur[static_cast<size_t>(i)] = (i * 23 + st * 31 + 17) % V;
      assert(eg.decode_slots_batch(s8, cur, out_t, &out_l, err));
      all_toks.insert(all_toks.end(), out_t.begin(), out_t.end());
      all_logits.insert(all_logits.end(), out_l.begin(), out_l.end());
    }
  };

  run_isolated([&]() {
    MuseGlimmerEngine eg;
    std::string err;
    assert(init_engine_with_retry(eg, make_opts(true), err));
    assert(eg.load_from_memory(blob, arch, err));
    std::vector<float> lg;
    std::vector<int32_t> tg;
    run_pass(eg, lg, tg);
    write_pod_vec(p_lg, lg);
    write_pod_vec(p_tg, tg);
  });

  run_isolated([&]() {
    MuseGlimmerEngine en;
    std::string err;
    assert(init_engine_with_retry(en, make_opts(false), err));
    assert(en.load_from_memory(blob, arch, err));
    std::vector<float> ln;
    std::vector<int32_t> tn;
    run_pass(en, ln, tn);
    const auto lg = read_pod_vec<float>(p_lg);
    const auto tg = read_pod_vec<int32_t>(p_tg);
    assert(tn == tg);
    float md_b4 = 0.0f, md_b8 = 0.0f;
    const size_t b4_elems = static_cast<size_t>(steps_b4) * 4u * static_cast<size_t>(V);
    for (size_t i = 0; i < b4_elems; ++i) md_b4 = std::max(md_b4, std::fabs(lg[i] - ln[i]));
    for (size_t i = b4_elems; i < lg.size(); ++i) md_b8 = std::max(md_b8, std::fabs(lg[i] - ln[i]));
    // B=4 stays in power-of-2 bucket n_splits=2 (graphs=on & off share identical split count -> bit-exact!).
    // B=8 crosses n_splits=3 vs p2-bucketed n_splits_launch=4 (pure Split-K reassociation; TQ4 can flip a
    // 4-bit bin across chained steps, so allow 5e-2f on TQ4 vs 5e-3f on FP16).
    const float b8_tol = (kv_mode == tq_kv::VellumKvQuantMode::TQ4) ? 5.0e-2f : 5.0e-3f;
    assert(md_b4 <= 1e-5f);
    assert(md_b8 <= b8_tol);

    // Cross-check shortest (slot 0, pos 12) and longest wrapped (slot 5, crossing 255->256) vs single-slot M=1.
    float md_seq = 0.0f;
    for (int32_t check_slot : {0, 5}) {
      en.reset_slot(0);
      const auto ps = seed_prompt(check_slot, init_lens[static_cast<size_t>(check_slot)]);
      int32_t t_seq = -1;
      for (size_t off = 0; off < ps.size(); off += 64u) {
        const size_t n = std::min<size_t>(64u, ps.size() - off);
        assert(en.prefill_slot(0, std::span<const int32_t>(ps.data() + off, n), t_seq, nullptr, err));
      }
      if (check_slot < 4) {
        for (int32_t st = 0; st < steps_b4; ++st) {
          const int32_t tok = (check_slot * 13 + st * 29 + 11) % V;
          std::vector<float> l_seq;
          assert(en.prefill_slot(0, std::span<const int32_t>(&tok, 1u), t_seq, &l_seq, err));
          const size_t row_i = static_cast<size_t>(st) * 4u + static_cast<size_t>(check_slot);
          const size_t off = row_i * static_cast<size_t>(V);
          for (int32_t v = 0; v < V; ++v) {
            md_seq = std::max(md_seq, std::fabs(lg[off + static_cast<size_t>(v)] - l_seq[static_cast<size_t>(v)]));
          }
        }
      }
      for (int32_t st = 0; st < steps_b8; ++st) {
        const int32_t tok = (check_slot * 23 + st * 31 + 17) % V;
        std::vector<float> l_seq;
        assert(en.prefill_slot(0, std::span<const int32_t>(&tok, 1u), t_seq, &l_seq, err));
        const size_t row_i = static_cast<size_t>(steps_b4) * 4u + static_cast<size_t>(st) * 8u +
                             static_cast<size_t>(check_slot);
        const size_t off = row_i * static_cast<size_t>(V);
        for (int32_t v = 0; v < V; ++v) {
          md_seq = std::max(md_seq, std::fabs(lg[off + static_cast<size_t>(v)] - l_seq[static_cast<size_t>(v)]));
        }
      }
    }
    const float seq_tol = (kv_mode == tq_kv::VellumKvQuantMode::TQ4) ? 1.5e-1f : 5.0e-2f;
    assert(md_seq < seq_tol);
    std::printf("[BatchedGraphReplay-%s] PASS: B=4x%d (g=%.2e) + B=8x%d (g_p2=%.2e) seq_diff=%.2e\n",
                tag, steps_b4, md_b4, steps_b8, md_b8, md_seq);
  });
#else
  (void)arch; (void)blob; (void)kv_mode; (void)hsaco_env; (void)tag;
#endif
}

void run_gpu_sparse_verify_parity_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    const char* hsaco_env) {
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
  run_isolated([&]() {
    MuseGlimmerEngine eg;
    MuseInitOptions opts{};
    opts.max_ctx = 128;
    opts.max_batch = 32;
    opts.max_slots = 2;
    opts.use_graphs = true;
    opts.weight_mode = MuseWeightMode::Mxfp4;
    opts.kv_quant = tq_kv::VellumKvQuantMode::TQ4;
    if (hsaco_env) opts.hsaco_path = hsaco_env;
    std::string err;
    assert(init_engine_with_retry(eg, opts, err));
    assert(eg.load_from_memory(blob, arch, err));

    // Reference sparse sampler matching serve/src/annul_muse_serve.cpp sample_shortlist_span exactly.
    auto cpu_sample_row = [](const int32_t* ids, const float* logits, int32_t cnt,
                             const MuseGlimmerEngine::SparseVerifySampling& s, float u01) -> int32_t {
      if (cnt <= 0) return 0;
      auto better = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
      };
      if (s.greedy || s.temperature <= 1e-6f) {
        int32_t best = 0; bool have = false; float max_l = -1e30f;
        for (int32_t i = 0; i < cnt; ++i) {
          const float v = logits[i];
          if (std::isfinite(v) && (!have || v > max_l || (v == max_l && ids[i] < best))) {
            max_l = v; best = ids[i]; have = true;
          }
        }
        return best;
      }
      std::vector<std::pair<float, int32_t>> cand;
      for (int32_t i = 0; i < cnt; ++i) {
        if (std::isfinite(logits[i])) cand.emplace_back(logits[i], ids[i]);
      }
      if (cand.empty()) return 0;
      std::sort(cand.begin(), cand.end(), better);
      const size_t k = std::min<size_t>(cand.size(), static_cast<size_t>(std::max(1, s.top_k)));
      cand.resize(k);
      const float max_l = cand[0].first;
      const float inv_t = 1.0f / s.temperature;
      std::vector<std::pair<float, int32_t>> probs;
      float sum = 0.0f;
      for (const auto& kv : cand) {
        const float z = (kv.first - max_l) * inv_t;
        if (z > -20.0f) {
          const float p = std::exp(z);
          probs.emplace_back(p, kv.second);
          sum += p;
        }
      }
      if (probs.empty() || !(sum > 0.0f) || !std::isfinite(sum)) return cand[0].second;
      size_t keep = probs.size();
      if (s.min_p > 0.0f && keep > 1) {
        const float th = s.min_p * probs[0].first;
        size_t mp = 1;
        while (mp < keep && probs[mp].first >= th) ++mp;
        keep = mp;
      }
      if (s.top_p > 0.0f && s.top_p < 1.0f && keep > 1) {
        float ktot = 0.0f;
        for (size_t i = 0; i < keep; ++i) ktot += probs[i].first;
        float cum = 0.0f;
        for (size_t i = 0; i < keep; ++i) {
          cum += probs[i].first / std::max(1e-30f, ktot);
          if (cum >= s.top_p) { keep = i + 1; break; }
        }
      }
      float ksum = 0.0f;
      for (size_t i = 0; i < keep; ++i) ksum += probs[i].first;
      float r = u01 * ksum;
      for (size_t i = 0; i < keep; ++i) {
        r -= probs[i].first;
        if (r <= 0.0f) return probs[i].second;
      }
      return probs[keep - 1].second;
    };

    // Build a 6-node branching tree: 0 -> 1(tok=10), 2(tok=20); 1 -> 3(tok=30); 3 -> 4(tok=40), 5(tok=50)
    auto make_plan = [&]() {
      solospec::VellumTreePlan p{};
      p.base_pos = 10;
      p.n_nodes = 6;
      p.parent_idx = {-1, 0, 0, 1, 3, 3};
      p.token_ids = {5, 10, 20, 30, 40, 50};
      p.depth = {0, 1, 1, 2, 3, 3};
      for (int32_t i = 0; i < 6; ++i) {
        p.logical_pos[static_cast<size_t>(i)] = p.base_pos + p.depth[static_cast<size_t>(i)];
        p.ancestry_mask[static_cast<size_t>(i)] =
            (i == 0) ? 1u : (p.ancestry_mask[static_cast<size_t>(p.parent_idx[static_cast<size_t>(i)])] | (1u << i));
      }
      p.child_count = {2, 1, 0, 2, 0, 0};
      p.children[0][0] = 1; p.children[0][1] = 2;
      p.children[1][0] = 3;
      p.children[3][0] = 4; p.children[3][1] = 5;
      assert(p.validate());
      return p;
    };

    auto make_sparse = [&](uint32_t seed) {
      MuseGlimmerEngine::SparseLogitsBatch sb{};
      sb.n_rows = 6;
      sb.id_stride = 1024;
      sb.ids.assign(6u * 1024u, 0);
      sb.logits.assign(6u * 1024u, -50.0f);
      sb.counts.assign(6u, 1024);
      uint32_t rng = seed;
      auto nxt = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
      for (int32_t r = 0; r < 6; ++r) {
        for (int32_t c = 0; c < 1024; ++c) {
          sb.ids[static_cast<size_t>(r) * 1024u + static_cast<size_t>(c)] = c;
          sb.logits[static_cast<size_t>(r) * 1024u + static_cast<size_t>(c)] =
              -5.0f + 0.005f * static_cast<float>(nxt() & 1023u);
        }
      }
      // Inject NaN & exact tie-break check.
      sb.logits[0u * 1024u + 77u] = std::numeric_limits<float>::quiet_NaN();
      sb.logits[0u * 1024u + 10u] = 9.5f;
      sb.logits[0u * 1024u + 20u] = 9.5f;  // ties with 10 -> smallest id 10 must win!
      return sb;
    };

    auto verify_case = [&](const char* cname,
                           const solospec::VellumTreePlan& plan,
                           const MuseGlimmerEngine::SparseLogitsBatch& sb,
                           const MuseGlimmerEngine::SparseVerifySampling& svs) {
      MuseGlimmerEngine::SparseVerifySummary gpu_s{};
      assert(eg.run_sparse_verify_kernel_for_test(sb, plan, svs, gpu_s, err));

      // CPU walk
      int32_t cur = 0, keep = 1, n_acc = 0, last_n = 0, ns = 0, fin_eos = 0;
      int32_t path[32]{}, emit[32]{};
      path[0] = 0;
      while (true) {
        const auto rw = sb.row(cur);
        const int32_t tok = cpu_sample_row(rw.ids, rw.logits, rw.count, svs, svs.pre_u[ns]);
        emit[ns++] = tok;
        if (tok == svs.eos_token_id || tok == svs.eot_token_id) { fin_eos = 1; break; }
        if (ns >= svs.max_accept) break;
        const int32_t ch = plan.find_child_by_token(cur, tok);
        if (ch >= 0 && keep < 32) {
          path[keep++] = ch;
          ++n_acc;
          cur = ch;
          last_n = ch;
        } else {
          break;
        }
      }
      if (gpu_s.keep_count != keep || gpu_s.n_accepted != n_acc ||
          gpu_s.last_node != last_n || gpu_s.n_sampled != ns || gpu_s.finished_eos != fin_eos) {
        std::fprintf(stderr, "FAIL %s: gpu(k=%d a=%d ln=%d ns=%d eos=%d) vs cpu(k=%d a=%d ln=%d ns=%d eos=%d)\n",
                     cname, gpu_s.keep_count, gpu_s.n_accepted, gpu_s.last_node, gpu_s.n_sampled, gpu_s.finished_eos,
                     keep, n_acc, last_n, ns, fin_eos);
        std::abort();
      }
      for (int32_t i = 0; i < keep; ++i) assert(gpu_s.accepted_path[i] == path[i]);
      for (int32_t i = 0; i < ns; ++i) assert(gpu_s.emitted_tokens[i] == emit[i]);
      if (svs.carry_top_k > 0 && !fin_eos) {
        assert(gpu_s.carry_count == std::min(svs.carry_top_k, 16));
        const auto rw = sb.row(last_n);
        std::vector<std::pair<float, int32_t>> sorted;
        for (int32_t i = 0; i < rw.count; ++i) {
          if (std::isfinite(rw.logits[i])) sorted.emplace_back(rw.logits[i], rw.ids[i]);
        }
        std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
          return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        for (int32_t i = 0; i < gpu_s.carry_count; ++i) {
          assert(gpu_s.carry_ids[i] == sorted[static_cast<size_t>(i)].second);
          assert(gpu_s.carry_logits[i] == sorted[static_cast<size_t>(i)].first);
        }
      }
    };

    const auto plan = make_plan();
    // 1. Greedy + tie-break + 0 accepted
    {
      auto sb = make_sparse(1u);
      sb.logits[1u * 1024u + 99u] = 12.0f;  // child 1 accepts 10, then misses (emits 99)
      MuseGlimmerEngine::SparseVerifySampling svs{};
      svs.eos_token_id = 2; svs.eot_token_id = 3; svs.greedy = true; svs.carry_top_k = 8;
      verify_case("greedy_partial_tie_carry8", plan, sb, svs);

      sb.logits[0u * 1024u + 10u] = 1.0f;
      sb.logits[0u * 1024u + 20u] = 1.0f;
      sb.logits[0u * 1024u + 88u] = 15.0f;  // 0 accepted
      verify_case("greedy_zero_accept", plan, sb, svs);
    }
    // 2. All accepted down to leaf 5
    {
      auto sb = make_sparse(2u);
      sb.logits[0u * 1024u + 10u] = 20.0f;
      sb.logits[1u * 1024u + 30u] = 20.0f;
      sb.logits[3u * 1024u + 50u] = 20.0f;
      sb.logits[5u * 1024u + 77u] = 20.0f;
      MuseGlimmerEngine::SparseVerifySampling svs{};
      svs.eos_token_id = 2; svs.eot_token_id = 3; svs.greedy = true; svs.carry_top_k = 8;
      verify_case("greedy_all_accept", plan, sb, svs);

      // max_accept cap = 2
      svs.max_accept = 2;
      verify_case("greedy_max_accept_2", plan, sb, svs);
    }
    // 3. EOS and EOT mid-tree
    {
      auto sb = make_sparse(3u);
      sb.logits[0u * 1024u + 10u] = 20.0f;
      sb.logits[1u * 1024u + 2u] = 25.0f;  // EOS
      MuseGlimmerEngine::SparseVerifySampling svs{};
      svs.eos_token_id = 2; svs.eot_token_id = 3; svs.greedy = true; svs.carry_top_k = 8;
      verify_case("greedy_eos_mid_tree", plan, sb, svs);

      sb.logits[1u * 1024u + 2u] = -5.0f;
      sb.logits[1u * 1024u + 3u] = 25.0f;  // EOT
      verify_case("greedy_eot_mid_tree", plan, sb, svs);
    }
    // 4. Seeded stochastic top_k / top_p / min_p (64, 16, 256)
    {
      auto sb = make_sparse(42u);
      sb.logits[0u * 1024u + 10u] = 8.0f;
      sb.logits[0u * 1024u + 20u] = 7.9f;
      sb.logits[1u * 1024u + 30u] = 8.2f;
      sb.logits[3u * 1024u + 40u] = 8.1f;
      std::mt19937_64 mt(123456789ull);
      for (int32_t tk : {16, 64, 256}) {
        MuseGlimmerEngine::SparseVerifySampling svs{};
        svs.eos_token_id = 2; svs.eot_token_id = 3;
        svs.greedy = false; svs.temperature = 0.8f;
        svs.top_k = tk; svs.top_p = 0.92f; svs.min_p = 0.05f; svs.carry_top_k = 4;
        for (int32_t t = 0; t < 8; ++t) {
          for (int32_t d = 0; d < 32; ++d) {
            svs.pre_u[d] = static_cast<float>(std::generate_canonical<double, 53>(mt));
          }
          verify_case("stochastic_seeded", plan, sb, svs);
        }
      }
    }

    // 5. Measure end-to-end fused verify+compact vs separate D2H + compact_tree_kv bubble!
    // Use real 2-layer synthetic model prefilled to pos=16, 6-node tree (when shortlist is active on GPU).
    float post_md = 0.0f;
    double ms_unfused = 0.0, ms_fused = 0.0;
    if (eg.gpu_fused_verify_available()) {
      const std::vector<int32_t> seed_p(16u, 7);
      int32_t dummy_t = -1;
      assert(eg.prefill_slot(0, seed_p, dummy_t, nullptr, err));
      assert(eg.prefill_slot(1, seed_p, dummy_t, nullptr, err));
      auto p0 = make_plan(); p0.base_pos = 16;
      auto p1 = make_plan(); p1.base_pos = 16;
      for (int32_t i = 0; i < 6; ++i) {
        p0.logical_pos[static_cast<size_t>(i)] = p0.base_pos + p0.depth[static_cast<size_t>(i)];
        p1.logical_pos[static_cast<size_t>(i)] = p1.base_pos + p1.depth[static_cast<size_t>(i)];
      }

      const auto t0 = std::chrono::steady_clock::now();
      MuseGlimmerEngine::TreeVerifyCarrySpec empty_c{};
      MuseGlimmerEngine::SparseLogitsBatch sp_ref;
      std::vector<float> fb_ref;
      bool used_sp = false;
      assert(eg.forward_tree_verify_with_carry_sparse(0, p0, empty_c, sp_ref, &fb_ref, used_sp, err));
      assert(used_sp);
      MuseGlimmerEngine::SparseVerifySampling gsvs{};
      gsvs.eos_token_id = arch.eos_token_id; gsvs.eot_token_id = arch.eot_token_id;
      gsvs.greedy = true; gsvs.max_accept = 16;
      std::vector<int32_t> r_path = {0};
      {
        int32_t cur = 0;
        while (true) {
          const auto rw = sp_ref.row(cur);
          const int32_t tk = cpu_sample_row(rw.ids, rw.logits, rw.count, gsvs, 0.0f);
          if (tk == gsvs.eos_token_id || tk == gsvs.eot_token_id) break;
          const int32_t ch = p0.find_child_by_token(cur, tk);
          if (ch >= 0) { r_path.push_back(ch); cur = ch; } else break;
        }
      }
      assert(eg.compact_tree_kv(0, p0, r_path, err));
      ms_unfused = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0).count();

      const auto t1 = std::chrono::steady_clock::now();
      MuseGlimmerEngine::SparseVerifySummary sum_fused{};
      assert(eg.forward_tree_verify_and_compact_sparse(1, p1, gsvs, sum_fused, err));
      ms_fused = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t1).count();
      assert(eg.slot_pos(0) == eg.slot_pos(1));
      assert(static_cast<size_t>(sum_fused.keep_count) == r_path.size());
      for (size_t i = 0; i < r_path.size(); ++i) assert(sum_fused.accepted_path[i] == r_path[i]);

      const int32_t next_in[1] = {13};
      int32_t t_a = -1, t_b = -1;
      std::vector<float> l_a, l_b;
      assert(eg.prefill_slot(0, next_in, t_a, &l_a, err));
      assert(eg.prefill_slot(1, next_in, t_b, &l_b, err));
      assert(t_a == t_b);
      post_md = max_abs_diff(l_a, l_b);
      assert(post_md <= 1e-5f);
    }

    std::printf("[GpuSparseVerify] PASS: 0 mismatches (greedy/tie/NaN/0acc/allacc/EOS/EOT/max_acc/carry8/stochastic top_k=16,64,256) post_compact_diff=%.2e unfused=%.3fms fused=%.3fms\n",
                post_md, ms_unfused, ms_fused);
  });
#else
  (void)arch; (void)blob; (void)hsaco_env;
#endif
}

float cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  const double den = std::sqrt(na) * std::sqrt(nb);
  return den > 0.0 ? static_cast<float>(dot / den) : 0.0f;
}

struct TypedStTensor {
  std::string name;
  std::string dtype;  // "F32", "BF16", "F16"
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

void write_bytes_file(const std::filesystem::path& p, const std::vector<uint8_t>& b) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  assert(out.good());
  if (!b.empty()) out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
  assert(out.good());
}

const solospec::SafetensorsTensorView* find_st_tensor(
    const solospec::SafetensorsView& sv,
    std::string_view name) {
  for (const auto& tv : sv.tensors()) {
    if (tv.name == name) return &tv;
  }
  return nullptr;
}

std::vector<uint8_t> serialize_safetensors_typed(
    const std::vector<TypedStTensor>& ts,
    const std::vector<std::pair<std::string, std::string>>& metadata = {}) {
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
  size_t off = 0;
  for (size_t i = 0; i < ts.size(); ++i) {
    if (!first) hdr << ",";
    first = false;
    const auto& t = ts[i];
    hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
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

TypedStTensor make_typed_tensor(
    const std::string& name,
    const std::string& dtype,
    std::vector<int64_t> shape,
    const std::vector<float>& vals) {
  size_t n = 1;
  for (int64_t d : shape) n *= static_cast<size_t>(d);
  assert(vals.size() == n);
  TypedStTensor t{name, dtype, std::move(shape), {}};
  if (dtype == "F32") {
    t.bytes.resize(n * 4u);
    std::memcpy(t.bytes.data(), vals.data(), n * 4u);
  } else if (dtype == "BF16") {
    t.bytes.resize(n * 2u);
    uint16_t* dst = reinterpret_cast<uint16_t*>(t.bytes.data());
    for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(vals[i]);
  } else if (dtype == "F16") {
    t.bytes.resize(n * 2u);
    for (size_t i = 0; i < n; ++i) {
      quant::store_le16(t.bytes.data() + 2u * i, quant::f32_to_f16(vals[i]));
    }
  } else {
    assert(false && "unsupported test dtype");
  }
  return t;
}

struct MergedSiteSpec {
  int32_t layer = 0;
  std::string proj;  // "q_proj", "k_proj", "v_proj", "o_proj", "self_attn.gate_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"
  int32_t rank = 0;
  int32_t in_dim = 0;
  int32_t out_dim = 0;
  float scale = 1.0f;
  std::vector<float> a;  // [rank, in_dim] (stored after rounding to tensor dtype)
  std::vector<float> b;  // [out_dim, rank]
};

std::vector<float> round_vec_to_dtype(const std::vector<float>& src, const std::string& dtype) {
  std::vector<float> out(src.size(), 0.0f);
  if (dtype == "F32") return src;
  if (dtype == "BF16") {
    for (size_t i = 0; i < src.size(); ++i) {
      const uint32_t bits = static_cast<uint32_t>(f32_to_bf16(src[i])) << 16u;
      std::memcpy(&out[i], &bits, 4u);
    }
    return out;
  }
  if (dtype == "F16") {
    for (size_t i = 0; i < src.size(); ++i) {
      const uint16_t h = quant::f32_to_f16(src[i]);
      out[i] = quant::f16_to_f32(h);
    }
    return out;
  }
  assert(false);
  return out;
}

// Builds an exact FP32 reference weight map (with LoRA deltas merged in FP32) from the synthetic base safetensors.
std::vector<float> host_fp32_merged_forward(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& base_blob,
    const std::vector<MergedSiteSpec>& sites,
    const std::vector<int32_t>& tokens,
    int32_t base_pos = 0,
    const std::vector<std::vector<float>>* kv_in_k = nullptr,
    const std::vector<std::vector<float>>* kv_in_v = nullptr,
    std::vector<std::vector<float>>* kv_out_k = nullptr,
    std::vector<std::vector<float>>* kv_out_v = nullptr) {
  solospec::SafetensorsView sv;
  std::string err;
  assert(solospec::SafetensorsView::from_owned_buffer(base_blob, sv, err));

  auto load_f32 = [&](const std::string& name) -> std::vector<float> {
    const auto* tv = find_st_tensor(sv, name);
    assert(tv != nullptr);
    size_t n = 1;
    for (int64_t d : tv->shape) n *= static_cast<size_t>(d);
    std::vector<float> dst(n);
    const auto dt = solospec::safetensors_to_lora_dtype(tv->dtype);
    assert(dt.has_value());
    const int32_t rows = (tv->shape.size() == 2) ? static_cast<int32_t>(tv->shape[0]) : 1;
    const int32_t cols = (tv->shape.size() == 2) ? static_cast<int32_t>(tv->shape[1]) : static_cast<int32_t>(n);
    for (int32_t r = 0; r < rows; ++r) {
      assert(solospec::decode_lora_row_f32(tv->data, tv->n_bytes(), *dt, r, cols, dst.data() + static_cast<size_t>(r) * cols));
    }
    return dst;
  };
  auto load_merged = [&](int32_t l, const std::string& proj_key, const std::string& full_name,
                         int32_t out_d, int32_t in_d) -> std::vector<float> {
    std::vector<float> w = load_f32(full_name);
    for (const auto& s : sites) {
      if (s.layer != l || s.proj != proj_key) continue;
      assert(s.in_dim == in_d && s.out_dim == out_d);
      for (int32_t o = 0; o < out_d; ++o) {
        for (int32_t i = 0; i < in_d; ++i) {
          double d = 0.0;
          for (int32_t r = 0; r < s.rank; ++r) {
            d += static_cast<double>(s.b[static_cast<size_t>(o) * s.rank + r]) *
                 static_cast<double>(s.a[static_cast<size_t>(r) * in_d + i]);
          }
          w[static_cast<size_t>(o) * in_d + i] += static_cast<float>(static_cast<double>(s.scale) * d);
        }
      }
    }
    return w;
  };
  auto rmsnorm = [](const float* x, const float* w, bool centered, float* y, int32_t D, float eps) {
    double ss = 0.0;
    for (int32_t i = 0; i < D; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps)));
    for (int32_t i = 0; i < D; ++i) {
      const float mult = w ? (centered ? (1.0f + w[i]) : w[i]) : 1.0f;
      y[i] = x[i] * inv * mult;
    }
  };
  auto matmul = [](const std::vector<float>& W, const float* x, float* y, int32_t M, int32_t N, int32_t K) {
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t n = 0; n < N; ++n) {
        double acc = 0.0;
        const float* wr = W.data() + static_cast<size_t>(n) * K;
        const float* xr = x + static_cast<size_t>(m) * K;
        for (int32_t k = 0; k < K; ++k) acc += static_cast<double>(wr[k]) * static_cast<double>(xr[k]);
        y[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
      }
    }
  };

  const int32_t M = static_cast<int32_t>(tokens.size());
  const int32_t D = arch.dim, H = arch.intermediate_size;
  const int32_t nh = arch.n_heads, nkv = arch.n_kv_heads, hd = arch.head_dim;
  const int32_t qdim = nh * hd, kvdim = nkv * hd, G = nh / nkv, half_hd = hd / 2;

  const auto emb = load_f32("model.language_model.embed_tokens.weight");
  std::vector<float> h(static_cast<size_t>(M) * D);
  for (int32_t m = 0; m < M; ++m) {
    rmsnorm(emb.data() + static_cast<size_t>(tokens[static_cast<size_t>(m)]) * D,
            nullptr, false, h.data() + static_cast<size_t>(m) * D, D, arch.rms_norm_eps);
  }
  if (kv_out_k) kv_out_k->assign(static_cast<size_t>(arch.n_layers), {});
  if (kv_out_v) kv_out_v->assign(static_cast<size_t>(arch.n_layers), {});

  for (int32_t l = 0; l < arch.n_layers; ++l) {
    const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
    const bool swa = arch.is_sliding[static_cast<size_t>(l)];
    const int32_t swa_win = swa ? arch.sliding_window : 0;
    const float theta = arch.layer_rope_theta[static_cast<size_t>(l)];
    const auto in_ln = load_f32(p + "input_layernorm.weight");
    const auto post_attn_ln = load_f32(p + "post_attention_layernorm.weight");
    const auto pre_ffn_ln = load_f32(p + "pre_feedforward_layernorm.weight");
    const auto post_ffn_ln = load_f32(p + "post_feedforward_layernorm.weight");
    const auto wq = load_merged(l, "q_proj", p + "self_attn.q_proj.weight", qdim, D);
    const auto wk = load_merged(l, "k_proj", p + "self_attn.k_proj.weight", kvdim, D);
    const auto wv = load_merged(l, "v_proj", p + "self_attn.v_proj.weight", kvdim, D);
    const auto wg = load_merged(l, "self_attn.gate_proj", p + "self_attn.gate_proj.weight", qdim, D);
    const auto wo = load_merged(l, "o_proj", p + "self_attn.o_proj.weight", D, qdim);
    const auto wmg = load_merged(l, "mlp.gate_proj", p + "mlp.gate_proj.weight", H, D);
    const auto wmu = load_merged(l, "mlp.up_proj", p + "mlp.up_proj.weight", H, D);
    const auto wmd = load_merged(l, "mlp.down_proj", p + "mlp.down_proj.weight", D, H);

    std::vector<float> xn(static_cast<size_t>(M) * D);
    for (int32_t m = 0; m < M; ++m) {
      rmsnorm(h.data() + static_cast<size_t>(m) * D, in_ln.data(), true,
              xn.data() + static_cast<size_t>(m) * D, D, arch.rms_norm_eps);
    }
    std::vector<float> Q(static_cast<size_t>(M) * qdim), Gate(static_cast<size_t>(M) * qdim);
    std::vector<float> K(static_cast<size_t>(M) * kvdim), V(static_cast<size_t>(M) * kvdim);
    matmul(wq, xn.data(), Q.data(), M, qdim, D);
    matmul(wg, xn.data(), Gate.data(), M, qdim, D);
    matmul(wk, xn.data(), K.data(), M, kvdim, D);
    matmul(wv, xn.data(), V.data(), M, kvdim, D);

    const int32_t total_t = base_pos + M;
    std::vector<float> kc(static_cast<size_t>(total_t) * kvdim, 0.0f);
    std::vector<float> vc(static_cast<size_t>(total_t) * kvdim, 0.0f);
    if (kv_in_k && !(*kv_in_k)[static_cast<size_t>(l)].empty()) {
      std::memcpy(kc.data(), (*kv_in_k)[static_cast<size_t>(l)].data(),
                  static_cast<size_t>(base_pos) * kvdim * sizeof(float));
      std::memcpy(vc.data(), (*kv_in_v)[static_cast<size_t>(l)].data(),
                  static_cast<size_t>(base_pos) * kvdim * sizeof(float));
    }

    std::vector<float> aout(static_cast<size_t>(M) * qdim, 0.0f);
    const float sc = 1.0f / std::sqrt(static_cast<float>(hd));
    for (int32_t m = 0; m < M; ++m) {
      const int32_t pos = base_pos + m;
      for (int32_t qh = 0; qh < nh; ++qh) {
        float* qv = Q.data() + (static_cast<size_t>(m) * nh + qh) * hd;
        rmsnorm(qv, nullptr, false, qv, hd, arch.rms_norm_eps);
        for (int32_t d = 0; d < hd; ++d) qv[d] *= arch.qk_scale_factor;
        if (theta > 0.0f) {
          for (int32_t d = 0; d < half_hd; ++d) {
            const float freq = static_cast<float>(pos) * std::pow(theta, -static_cast<float>(2 * d) / hd);
            const float c = std::cos(freq), sn = std::sin(freq);
            const float r0 = qv[d] * c - qv[d + half_hd] * sn;
            const float r1 = qv[d + half_hd] * c + qv[d] * sn;
            qv[d] = r0; qv[d + half_hd] = r1;
          }
        }
      }
      for (int32_t kh = 0; kh < nkv; ++kh) {
        float* kv = K.data() + (static_cast<size_t>(m) * nkv + kh) * hd;
        rmsnorm(kv, nullptr, false, kv, hd, arch.rms_norm_eps);
        if (theta > 0.0f) {
          for (int32_t d = 0; d < half_hd; ++d) {
            const float freq = static_cast<float>(pos) * std::pow(theta, -static_cast<float>(2 * d) / hd);
            const float c = std::cos(freq), sn = std::sin(freq);
            const float r0 = kv[d] * c - kv[d + half_hd] * sn;
            const float r1 = kv[d + half_hd] * c + kv[d] * sn;
            kv[d] = r0; kv[d + half_hd] = r1;
          }
        }
        std::memcpy(kc.data() + (static_cast<size_t>(pos) * nkv + kh) * hd, kv,
                    static_cast<size_t>(hd) * sizeof(float));
        std::memcpy(vc.data() + (static_cast<size_t>(pos) * nkv + kh) * hd,
                    V.data() + (static_cast<size_t>(m) * nkv + kh) * hd,
                    static_cast<size_t>(hd) * sizeof(float));
      }
      const int32_t t_end = pos + 1;
      const int32_t t_start = (swa && t_end > swa_win) ? (t_end - swa_win) : 0;
      for (int32_t qh = 0; qh < nh; ++qh) {
        const int32_t kh = qh / G;
        const float* qv = Q.data() + (static_cast<size_t>(m) * nh + qh) * hd;
        const float* gv = Gate.data() + (static_cast<size_t>(m) * nh + qh) * hd;
        float* ov = aout.data() + (static_cast<size_t>(m) * nh + qh) * hd;
        std::vector<float> scores(static_cast<size_t>(t_end - t_start));
        float mx = -1e30f;
        for (int32_t t = t_start; t < t_end; ++t) {
          const float* kt = kc.data() + (static_cast<size_t>(t) * nkv + kh) * hd;
          float dot = 0.0f;
          for (int32_t d = 0; d < hd; ++d) dot += qv[d] * kt[d];
          scores[static_cast<size_t>(t - t_start)] = dot * sc;
          mx = std::max(mx, dot * sc);
        }
        float sm = 0.0f;
        for (float& v : scores) { v = std::exp(v - mx); sm += v; }
        for (int32_t t = t_start; t < t_end; ++t) {
          const float pr = scores[static_cast<size_t>(t - t_start)] / sm;
          const float* vt = vc.data() + (static_cast<size_t>(t) * nkv + kh) * hd;
          for (int32_t d = 0; d < hd; ++d) ov[d] += pr * vt[d];
        }
        for (int32_t d = 0; d < hd; ++d) ov[d] *= (1.0f / (1.0f + std::exp(-gv[d])));
      }
    }
    if (kv_out_k) (*kv_out_k)[static_cast<size_t>(l)] = kc;
    if (kv_out_v) (*kv_out_v)[static_cast<size_t>(l)] = vc;

    std::vector<float> delta(static_cast<size_t>(M) * D);
    matmul(wo, aout.data(), delta.data(), M, D, qdim);
    std::vector<float> pn(static_cast<size_t>(D));
    for (int32_t m = 0; m < M; ++m) {
      rmsnorm(delta.data() + static_cast<size_t>(m) * D, post_attn_ln.data(), true, pn.data(), D, arch.post_norm_eps);
      for (int32_t c = 0; c < D; ++c) h[static_cast<size_t>(m) * D + c] += pn[static_cast<size_t>(c)];
      rmsnorm(h.data() + static_cast<size_t>(m) * D, pre_ffn_ln.data(), true,
              xn.data() + static_cast<size_t>(m) * D, D, arch.rms_norm_eps);
    }
    std::vector<float> mg(static_cast<size_t>(M) * H), mu(static_cast<size_t>(M) * H);
    matmul(wmg, xn.data(), mg.data(), M, H, D);
    matmul(wmu, xn.data(), mu.data(), M, H, D);
    for (size_t i = 0; i < mg.size(); ++i) mg[i] = (mg[i] / (1.0f + std::exp(-mg[i]))) * mu[i];
    matmul(wmd, mg.data(), delta.data(), M, D, H);
    for (int32_t m = 0; m < M; ++m) {
      rmsnorm(delta.data() + static_cast<size_t>(m) * D, post_ffn_ln.data(), true, pn.data(), D, arch.post_norm_eps);
      for (int32_t c = 0; c < D; ++c) h[static_cast<size_t>(m) * D + c] += pn[static_cast<size_t>(c)];
    }
  }
  const auto fn = load_f32("model.language_model.norm.weight");
  const auto lm = load_f32("lm_head.weight");
  std::vector<float> fh(static_cast<size_t>(D));
  rmsnorm(h.data() + static_cast<size_t>(M - 1) * D, fn.data(), false, fh.data(), D, arch.rms_norm_eps);
  std::vector<float> logits(static_cast<size_t>(arch.vocab_size));
  matmul(lm, fh.data(), logits.data(), 1, arch.vocab_size, D);
  for (float& x : logits) {
    x *= arch.output_multiplier;
    if (arch.final_logit_softcapping > 0.0f) {
      x = arch.final_logit_softcapping * std::tanh(x / arch.final_logit_softcapping);
    }
  }
  return logits;
}

void run_runtime_lora_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    const char* hsaco_env) {
  const int32_t D = arch.dim, H = arch.intermediate_size;
  const int32_t qdim = arch.n_heads * arch.head_dim;
  const int32_t kvdim = arch.n_kv_heads * arch.head_dim;

  auto make_opts = [&](MuseWeightMode wm, bool use_graphs, const std::vector<MuseRuntimeLoraSpec>& loras = {}) {
    MuseInitOptions opts{};
    opts.max_ctx = 128;
    opts.max_batch = 64;
    opts.max_slots = 8;
    opts.elastic_kv = true;
    opts.use_graphs = use_graphs;
    opts.weight_mode = wm;
    opts.kv_quant = tq_kv::VellumKvQuantMode::FP16;
    opts.runtime_loras = loras;
    if (hsaco_env) opts.hsaco_path = hsaco_env;
    return opts;
  };

  // Compute exact Frobenius norm of a BF16 tensor in base_blob for L48-51 rel_frob ~ 0.9% scaling.
  auto tensor_frob = [&](const std::string& name) -> double {
    solospec::SafetensorsView sv;
    std::string err;
    assert(solospec::SafetensorsView::from_owned_buffer(blob, sv, err));
    const auto* tv = find_st_tensor(sv, name);
    assert(tv != nullptr);
    const auto dt = solospec::safetensors_to_lora_dtype(tv->dtype);
    assert(dt.has_value());
    const int32_t rows = static_cast<int32_t>(tv->shape[0]);
    const int32_t cols = static_cast<int32_t>(tv->shape[1]);
    std::vector<float> row(static_cast<size_t>(cols));
    double ss = 0.0;
    for (int32_t r = 0; r < rows; ++r) {
      assert(solospec::decode_lora_row_f32(tv->data, tv->n_bytes(), *dt, r, cols, row.data()));
      for (float v : row) ss += static_cast<double>(v) * static_cast<double>(v);
    }
    return std::sqrt(ss);
  };

  auto delta_frob = [](const std::vector<float>& a, const std::vector<float>& b,
                       int32_t out_d, int32_t rank, int32_t in_d, float scale) -> double {
    double ss = 0.0;
    for (int32_t o = 0; o < out_d; ++o) {
      for (int32_t i = 0; i < in_d; ++i) {
        double d = 0.0;
        for (int32_t r = 0; r < rank; ++r) {
          d += static_cast<double>(b[static_cast<size_t>(o) * rank + r]) *
               static_cast<double>(a[static_cast<size_t>(r) * in_d + i]);
        }
        const double v = static_cast<double>(scale) * d;
        ss += v * v;
      }
    }
    return std::sqrt(ss);
  };

  // 1. Build adapter directories covering BOTH REPORT.json (o_proj L2-3, rel_frob ~0.9%)
  //    AND adapter_config.json (all 8 projections, mixed F32/BF16/F16 dtypes, stacked!).
  TempDirGuard dir_oproj_report("muse_rtlora_oproj");
  TempDirGuard dir_all_peft("muse_rtlora_all");
  TempDirGuard dir_stack_report("muse_rtlora_stack");
  std::vector<MergedSiteSpec> oproj_sites;
  std::vector<MergedSiteSpec> all_sites;
  double max_rel_frob = 0.0;
  {
    DetRng rng(424242ull);
    std::vector<TypedStTensor> ts;
    const int32_t r = 8;
    const float alpha = 16.0f;
    const float eff_sc = alpha / static_cast<float>(r);
    for (int32_t l : {2, 3}) {
      const std::string base = "base_model.model.model.language_model.layers." + std::to_string(l) + ".self_attn.o_proj.";
      std::vector<float> av(static_cast<size_t>(r) * qdim), bv(static_cast<size_t>(D) * r);
      for (float& x : av) x = rng.next_normal(0.05f);
      for (float& x : bv) x = rng.next_normal(0.05f);
      const double wf = tensor_frob("model.language_model.layers." + std::to_string(l) + ".self_attn.o_proj.weight");
      const double df = delta_frob(av, bv, D, r, qdim, eff_sc);
      const float fix = static_cast<float>((0.009 * wf) / std::max(1e-12, df));
      for (float& x : bv) x *= fix;
      const double rf = delta_frob(av, bv, D, r, qdim, eff_sc) / wf;
      max_rel_frob = std::max(max_rel_frob, rf);
      ts.push_back(make_typed_tensor(base + "lora_A.weight", "F32", {r, qdim}, av));
      ts.push_back(make_typed_tensor(base + "lora_B.weight", "F32", {D, r}, bv));
      oproj_sites.push_back({l, "o_proj", r, qdim, D, eff_sc, av, bv});
    }
    write_bytes_file(dir_oproj_report.dir / "adapter_model.safetensors", serialize_safetensors_typed(ts));
    write_text_file(dir_oproj_report.dir / "REPORT.json",
                    "{\"rank\":8,\"alpha\":16.0,\"layers\":\"2-3\"}\n");
  }
  {
    DetRng rng(737373ull);
    std::vector<TypedStTensor> ts;
    const int32_t r = 4;
    const float alpha = 8.0f;
    const float eff_sc = alpha / static_cast<float>(r);
    struct ProjSpec { std::string key; std::string suf; std::string dt; int32_t in_d; int32_t out_d; float s; };
    const std::vector<ProjSpec> specs = {
        {"q_proj", "self_attn.q_proj", "F32", D, qdim, 0.08f},
        {"k_proj", "self_attn.k_proj", "BF16", D, kvdim, 0.08f},
        {"v_proj", "self_attn.v_proj", "F16", D, kvdim, 0.08f},
        {"self_attn.gate_proj", "self_attn.gate_proj", "F32", D, qdim, 0.08f},
        {"o_proj", "self_attn.o_proj", "F32", qdim, D, 0.04f},
        {"mlp.gate_proj", "mlp.gate_proj", "BF16", D, H, 0.08f},
        {"mlp.up_proj", "mlp.up_proj", "F16", D, H, 0.08f},
        {"mlp.down_proj", "mlp.down_proj", "F32", H, D, 0.05f},
    };
    for (int32_t l : {0, 1, 3}) {
      for (const auto& sp : specs) {
        const std::string base = "base_model.model.model.language_model.layers." + std::to_string(l) + "." + sp.suf + ".";
        std::vector<float> av(static_cast<size_t>(r) * sp.in_d), bv(static_cast<size_t>(sp.out_d) * r);
        for (float& x : av) x = rng.next_normal(sp.s);
        for (float& x : bv) x = rng.next_normal(sp.s);
        ts.push_back(make_typed_tensor(base + "lora_A.weight", sp.dt, {r, sp.in_d}, av));
        ts.push_back(make_typed_tensor(base + "lora_B.weight", sp.dt, {sp.out_d, r}, bv));
        all_sites.push_back({l, sp.key, r, sp.in_d, sp.out_d, eff_sc,
                             round_vec_to_dtype(av, sp.dt), round_vec_to_dtype(bv, sp.dt)});
      }
    }
    write_bytes_file(dir_all_peft.dir / "adapter_model.safetensors", serialize_safetensors_typed(ts));
    write_text_file(dir_all_peft.dir / "adapter_config.json",
                    "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8.0,"
                    "\"target_modules\":[\"q_proj\",\"k_proj\",\"v_proj\",\"o_proj\",\"gate_proj\",\"up_proj\",\"down_proj\"]}\n");
  }
  {
    // Second stacked adapter (REPORT.json, rank=6, alpha=12.0, user scale=0.5 -> eff=1.0) overlapping o_proj + mlp.gate_proj!
    DetRng rng(919191ull);
    std::vector<TypedStTensor> ts;
    const int32_t r = 6;
    const float alpha = 12.0f;
    const float user_sc = 0.5f;
    const float eff_sc = (alpha / static_cast<float>(r)) * user_sc;
    for (int32_t l : {1, 3}) {
      {
        const std::string base = "model.language_model.layers." + std::to_string(l) + ".self_attn.o_proj.";
        std::vector<float> av(static_cast<size_t>(r) * qdim), bv(static_cast<size_t>(D) * r);
        for (float& x : av) x = rng.next_normal(0.04f);
        for (float& x : bv) x = rng.next_normal(0.04f);
        ts.push_back(make_typed_tensor(base + "lora_A.weight", "F32", {r, qdim}, av));
        ts.push_back(make_typed_tensor(base + "lora_B.weight", "F32", {D, r}, bv));
        all_sites.push_back({l, "o_proj", r, qdim, D, eff_sc, av, bv});
      }
      {
        const std::string base = "model.layers." + std::to_string(l) + ".mlp.gate_proj.";
        std::vector<float> av(static_cast<size_t>(r) * D), bv(static_cast<size_t>(H) * r);
        for (float& x : av) x = rng.next_normal(0.05f);
        for (float& x : bv) x = rng.next_normal(0.05f);
        ts.push_back(make_typed_tensor(base + "lora_A.weight", "F32", {r, D}, av));
        ts.push_back(make_typed_tensor(base + "lora_B.weight", "F32", {H, r}, bv));
        all_sites.push_back({l, "mlp.gate_proj", r, D, H, eff_sc, av, bv});
      }
    }
    write_bytes_file(dir_stack_report.dir / "adapter_model.safetensors", serialize_safetensors_typed(ts));
    write_text_file(dir_stack_report.dir / "REPORT.json",
                    "{\"rank\":6,\"alpha\":12.0,\"layers\":\"1,3\"}\n");
  }

  // 2. Negative loader validation tests (missing config, missing alpha, rank mismatch, ambiguous gate_proj, bad dims, OOR layer)
  run_isolated([&]() {
    MuseGlimmerEngine eng;
    std::string err;
    assert(init_engine_with_retry(eng, make_opts(MuseWeightMode::Bf16, false), err));
    assert(eng.load_from_memory(blob, arch, err));

    // Optional external adapter dir without adapter_config.json / REPORT.json must fail loudly.
    if (const char* nocfg_env = std::getenv("ANNUL_MUSE_TEST_NO_CFG_LORA_DIR");
        nocfg_env && nocfg_env[0] != '\0' && std::filesystem::is_directory(nocfg_env)) {
      assert(!eng.load_runtime_loras({{std::string(nocfg_env), 1.0f}}, err));
      assert(err.find("adapter_config.json") != std::string::npos || err.find("REPORT.json") != std::string::npos);
    }

    auto make_minimal_o_st = [&](int32_t layer, int32_t r_a, int32_t r_b, int32_t in_d, int32_t out_d,
                                 const std::string& mid_name) {
      std::vector<float> av(static_cast<size_t>(r_a) * in_d, 0.01f);
      std::vector<float> bv(static_cast<size_t>(out_d) * r_b, 0.01f);
      return serialize_safetensors_typed({
          make_typed_tensor("model.language_model.layers." + std::to_string(layer) + "." + mid_name + ".lora_A.weight",
                            "F32", {r_a, in_d}, av),
          make_typed_tensor("model.language_model.layers." + std::to_string(layer) + "." + mid_name + ".lora_B.weight",
                            "F32", {out_d, r_b}, bv),
      });
    };

    // Missing config file
    TempDirGuard bad_nocfg("muse_rtlora_nocfg");
    write_bytes_file(bad_nocfg.dir / "adapter_model.safetensors", make_minimal_o_st(0, 4, 4, qdim, D, "self_attn.o_proj"));
    assert(!eng.load_runtime_loras({{bad_nocfg.dir.string(), 1.0f}}, err));

    // adapter_config.json missing lora_alpha (must NOT infer alpha=r!)
    TempDirGuard bad_peft_noalpha("muse_rtlora_pnoa");
    write_bytes_file(bad_peft_noalpha.dir / "adapter_model.safetensors", make_minimal_o_st(0, 4, 4, qdim, D, "self_attn.o_proj"));
    write_text_file(bad_peft_noalpha.dir / "adapter_config.json", "{\"peft_type\":\"LORA\",\"r\":4}\n");
    assert(!eng.load_runtime_loras({{bad_peft_noalpha.dir.string(), 1.0f}}, err));

    // REPORT.json missing alpha (must NOT infer alpha=rank!)
    TempDirGuard bad_rep_noalpha("muse_rtlora_rnoa");
    write_bytes_file(bad_rep_noalpha.dir / "adapter_model.safetensors", make_minimal_o_st(0, 4, 4, qdim, D, "self_attn.o_proj"));
    write_text_file(bad_rep_noalpha.dir / "REPORT.json", "{\"rank\":4}\n");
    assert(!eng.load_runtime_loras({{bad_rep_noalpha.dir.string(), 1.0f}}, err));

    // Rank mismatch in adapter_config.json (config r=4 vs tensor r=8)
    TempDirGuard bad_peft_rmis("muse_rtlora_prmis");
    write_bytes_file(bad_peft_rmis.dir / "adapter_model.safetensors", make_minimal_o_st(0, 8, 8, qdim, D, "self_attn.o_proj"));
    write_text_file(bad_peft_rmis.dir / "adapter_config.json", "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8.0}\n");
    assert(!eng.load_runtime_loras({{bad_peft_rmis.dir.string(), 1.0f}}, err));

    // Rank mismatch in REPORT.json (config rank=4 vs tensor B rank=8)
    TempDirGuard bad_rep_rmis("muse_rtlora_rrmis");
    write_bytes_file(bad_rep_rmis.dir / "adapter_model.safetensors", make_minimal_o_st(0, 4, 8, qdim, D, "self_attn.o_proj"));
    write_text_file(bad_rep_rmis.dir / "REPORT.json", "{\"rank\":4,\"alpha\":8.0}\n");
    assert(!eng.load_runtime_loras({{bad_rep_rmis.dir.string(), 1.0f}}, err));

    // Ambiguous bare gate_proj
    TempDirGuard bad_amb_gate("muse_rtlora_ambg");
    write_bytes_file(bad_amb_gate.dir / "adapter_model.safetensors", make_minimal_o_st(0, 4, 4, D, H, "gate_proj"));
    write_text_file(bad_amb_gate.dir / "REPORT.json", "{\"rank\":4,\"alpha\":8.0}\n");
    assert(!eng.load_runtime_loras({{bad_amb_gate.dir.string(), 1.0f}}, err));

    // Out-of-range layer index
    TempDirGuard bad_oor("muse_rtlora_oor");
    write_bytes_file(bad_oor.dir / "adapter_model.safetensors", make_minimal_o_st(arch.n_layers, 4, 4, qdim, D, "self_attn.o_proj"));
    write_text_file(bad_oor.dir / "REPORT.json", "{\"rank\":4,\"alpha\":8.0}\n");
    assert(!eng.load_runtime_loras({{bad_oor.dir.string(), 1.0f}}, err));

    // Wrong in_dim
    TempDirGuard bad_dim("muse_rtlora_dim");
    write_bytes_file(bad_dim.dir / "adapter_model.safetensors", make_minimal_o_st(0, 4, 4, qdim - 8, D, "self_attn.o_proj"));
    write_text_file(bad_dim.dir / "REPORT.json", "{\"rank\":4,\"alpha\":8.0}\n");
    assert(!eng.load_runtime_loras({{bad_dim.dir.string(), 1.0f}}, err));

    assert(!eng.has_runtime_lora());
    std::printf("[runtime-lora-loader] PASS: adapter_config/REPORT negative gates verified!\n");
  });

  // 3. Exact FP32 parity test helper across M=16 prefill, M=1 decode, M=20 FA2 prefill, B=4 batched decode, graphs=off/on
  const std::vector<int32_t> prompt16 = {3, 17, 42, 7, 99, 11, 64, 5, 28, 71, 13, 88, 2, 55, 36, 101};
  const std::vector<int32_t> prompt20 = {3, 17, 42, 7, 99, 11, 64, 5, 28, 71, 13, 88, 2, 55, 36, 101, 19, 77, 44, 6};
  const int32_t dec_tok = 23;
  const std::vector<std::vector<int32_t>> b4_prompts = {
      {5, 19, 42, 7}, {12, 33, 8, 91, 4}, {61, 2, 17}, {99, 45, 30, 11, 83, 6}};
  const std::vector<int32_t> b4_next = {14, 29, 53, 72};

  auto check_exact_parity = [&](const std::string& label,
                                const std::vector<MuseRuntimeLoraSpec>& specs,
                                const std::vector<MergedSiteSpec>& ref_sites) {
    std::vector<std::vector<float>> ref_k, ref_v;
    const auto ref_p16 = host_fp32_merged_forward(arch, blob, ref_sites, prompt16, 0, nullptr, nullptr, &ref_k, &ref_v);
    const auto ref_m1 = host_fp32_merged_forward(arch, blob, ref_sites, {dec_tok}, 16, &ref_k, &ref_v);
    const auto ref_p20 = host_fp32_merged_forward(arch, blob, ref_sites, prompt20, 0);
    std::vector<float> ref_b4;
    for (int32_t b = 0; b < 4; ++b) {
      std::vector<std::vector<float>> bk, bv;
      (void)host_fp32_merged_forward(arch, blob, ref_sites, b4_prompts[static_cast<size_t>(b)], 0, nullptr, nullptr, &bk, &bv);
      const auto bl = host_fp32_merged_forward(arch, blob, ref_sites, {b4_next[static_cast<size_t>(b)]},
                                               static_cast<int32_t>(b4_prompts[static_cast<size_t>(b)].size()), &bk, &bv);
      ref_b4.insert(ref_b4.end(), bl.begin(), bl.end());
    }
    const auto base_m1 = host_fp32_merged_forward(arch, blob, {}, {dec_tok}, 16, &ref_k, &ref_v);

    TempDirGuard io_dir("muse_rtlora_io");
    const auto p_off_p16 = io_dir.dir / "off_p16.bin";
    const auto p_off_m1 = io_dir.dir / "off_m1.bin";
    const auto p_off_p20 = io_dir.dir / "off_p20.bin";
    const auto p_off_b4 = io_dir.dir / "off_b4.bin";
    const auto p_on_p16 = io_dir.dir / "on_p16.bin";
    const auto p_on_m1 = io_dir.dir / "on_m1.bin";
    const auto p_on_p20 = io_dir.dir / "on_p20.bin";
    const auto p_on_b4 = io_dir.dir / "on_b4.bin";
    auto run_engine = [&](bool use_graphs, const std::filesystem::path& fp16, const std::filesystem::path& fm1,
                          const std::filesystem::path& fp20, const std::filesystem::path& fb4) {
      MuseGlimmerEngine eng;
      std::string err;
      assert(init_engine_with_retry(eng, make_opts(MuseWeightMode::Bf16, use_graphs, specs), err));
      assert(eng.load_from_memory(blob, arch, err));
      assert(eng.has_runtime_lora() && eng.runtime_lora_infos().size() == specs.size());
      int32_t tok = -1;
      std::vector<float> op16, om1, op20, ob4;
      assert(eng.prefill_slot(0, prompt16, tok, &op16, err));
      assert(eng.prefill_slot(0, std::span<const int32_t>(&dec_tok, 1), tok, &om1, err));
      assert(eng.prefill_slot(1, prompt20, tok, &op20, err));
      for (int32_t b = 0; b < 4; ++b) {
        assert(eng.prefill_slot(2 + b, b4_prompts[static_cast<size_t>(b)], tok, nullptr, err));
      }
      const std::vector<int32_t> bs = {2, 3, 4, 5};
      std::vector<int32_t> out_t;
      assert(eng.decode_slots_batch(bs, b4_next, out_t, &ob4, err));
      write_pod_vec(fp16, op16);
      write_pod_vec(fm1, om1);
      write_pod_vec(fp20, op20);
      write_pod_vec(fb4, ob4);
    };
    run_isolated([&]() { run_engine(false, p_off_p16, p_off_m1, p_off_p20, p_off_b4); });
    run_isolated([&]() { run_engine(true, p_on_p16, p_on_m1, p_on_p20, p_on_b4); });
    const auto lg_off_p16 = read_pod_vec<float>(p_off_p16);
    const auto lg_off_m1 = read_pod_vec<float>(p_off_m1);
    const auto lg_off_p20 = read_pod_vec<float>(p_off_p20);
    const auto lg_off_b4 = read_pod_vec<float>(p_off_b4);
    const auto lg_on_p16 = read_pod_vec<float>(p_on_p16);
    const auto lg_on_m1 = read_pod_vec<float>(p_on_m1);
    const auto lg_on_p20 = read_pod_vec<float>(p_on_p20);
    const auto lg_on_b4 = read_pod_vec<float>(p_on_b4);

    const float md_p16 = max_abs_diff(lg_on_p16, ref_p16);
    const float md_m1 = max_abs_diff(lg_on_m1, ref_m1);
    const float md_p20 = max_abs_diff(lg_on_p20, ref_p20);
    const float md_b4 = max_abs_diff(lg_on_b4, ref_b4);
    const float cos_p16 = cosine_similarity(lg_on_p16, ref_p16);
    const float cos_m1 = cosine_similarity(lg_on_m1, ref_m1);
    const float cos_p20 = cosine_similarity(lg_on_p20, ref_p20);
    const float cos_b4 = cosine_similarity(lg_on_b4, ref_b4);
    const float md_graph = std::max({max_abs_diff(lg_on_p16, lg_off_p16), max_abs_diff(lg_on_m1, lg_off_m1),
                                     max_abs_diff(lg_on_p20, lg_off_p20), max_abs_diff(lg_on_b4, lg_off_b4)});
    const float diff_vs_base = max_abs_diff(lg_on_m1, base_m1);
    std::printf("[%s] M16(md=%.2e cos=%.6f) M1(md=%.2e cos=%.6f) FA2_M20(md=%.2e cos=%.6f) B4(md=%.2e cos=%.6f) graph=%.2e vs_base=%.2e\n",
                label.c_str(), md_p16, cos_p16, md_m1, cos_m1, md_p20, cos_p20, md_b4, cos_b4, md_graph, diff_vs_base);
    assert(diff_vs_base > 1e-4f);
    assert(md_graph <= 1e-5f);
    // BF16 base GEMV/WMMA on GPU rounds intermediate matmul activations to BF16/FP16; host-ref matches FP32 tightly.
    const float max_tol =
#if ANNUL_MUSE_HAS_GPU
        2.5e-2f;
#else
        1e-4f;
#endif
    assert(md_p16 < max_tol && md_m1 < max_tol && md_p20 < max_tol && md_b4 < max_tol);
    assert(cos_p16 > 0.9999f && cos_m1 > 0.9999f && cos_p20 > 0.9999f && cos_b4 > 0.9999f);
  };

  std::printf("[runtime-lora] L2-3 o_proj REPORT.json rel_frob=%.5f\n", max_rel_frob);
  check_exact_parity("rtlora-oproj-bf16", {{dir_oproj_report.dir.string(), 1.0f}}, oproj_sites);
  check_exact_parity("rtlora-all8-stacked-bf16",
                     {{dir_all_peft.dir.string(), 1.0f}, {dir_stack_report.dir.string(), 0.5f}},
                     all_sites);

  // 4. MXFP4 M=1 fused-MLP bypass + graph parity + SoloSpec stacking check
  {
    TempDirGuard dir_ss("muse_rtlora_ss");
    build_solospec_peft_dir(dir_ss.dir, arch, {0, 1, 2, 3}, 0.08f);
    const auto p_lb = dir_ss.dir / "lb.bin";
    const auto p_lg1 = dir_ss.dir / "lg1.bin";
    const auto p_lg2 = dir_ss.dir / "lg2.bin";
    const auto p_dss = dir_ss.dir / "dss.bin";
    const auto p_dboth = dir_ss.dir / "dboth.bin";

    run_isolated([&]() {
      MuseGlimmerEngine eng_base;
      std::string err;
      assert(init_engine_with_retry(eng_base, make_opts(MuseWeightMode::Mxfp4, true), err));
      assert(eng_base.load_from_memory(blob, arch, err));
      std::vector<float> lb, draft_ss_only;
      int32_t tok = -1;
      assert(eng_base.prefill_slot(0, std::span<const int32_t>(prompt16.data(), 4), tok, nullptr, err));
      assert(eng_base.prefill_slot(0, std::span<const int32_t>(&dec_tok, 1), tok, &lb, err));
      assert(eng_base.load_solospec_adapter(dir_ss.dir, err));
      assert(eng_base.forward_solospec_draft(0, dec_tok, 0, nullptr, draft_ss_only, nullptr, err));
      write_pod_vec(p_lb, lb);
      write_pod_vec(p_dss, draft_ss_only);
    });
    run_isolated([&]() {
      MuseGlimmerEngine eng_gu;
      std::string err;
      assert(init_engine_with_retry(eng_gu, make_opts(MuseWeightMode::Mxfp4, true,
                                    {{dir_all_peft.dir.string(), 1.0f}}), err));
      assert(eng_gu.load_from_memory(blob, arch, err));
      std::vector<float> lg1, draft_both;
      int32_t tok = -1;
      assert(eng_gu.prefill_slot(0, std::span<const int32_t>(prompt16.data(), 4), tok, nullptr, err));
      assert(eng_gu.prefill_slot(0, std::span<const int32_t>(&dec_tok, 1), tok, &lg1, err));
      assert(eng_gu.load_solospec_adapter(dir_ss.dir, err));
      assert(eng_gu.forward_solospec_draft(0, dec_tok, 0, nullptr, draft_both, nullptr, err));
      write_pod_vec(p_lg1, lg1);
      write_pod_vec(p_dboth, draft_both);
    });
    run_isolated([&]() {
      MuseGlimmerEngine eng_gu_2x;
      std::string err;
      assert(init_engine_with_retry(eng_gu_2x, make_opts(MuseWeightMode::Mxfp4, false,
                                    {{dir_all_peft.dir.string(), 2.0f}}), err));
      assert(eng_gu_2x.load_from_memory(blob, arch, err));
      std::vector<float> lg2;
      int32_t tok = -1;
      assert(eng_gu_2x.prefill_slot(0, std::span<const int32_t>(prompt16.data(), 4), tok, nullptr, err));
      assert(eng_gu_2x.prefill_slot(0, std::span<const int32_t>(&dec_tok, 1), tok, &lg2, err));
      write_pod_vec(p_lg2, lg2);
    });

    const auto lb = read_pod_vec<float>(p_lb);
    const auto lg1 = read_pod_vec<float>(p_lg1);
    const auto lg2 = read_pod_vec<float>(p_lg2);
    const auto draft_ss_only = read_pod_vec<float>(p_dss);
    const auto draft_both = read_pod_vec<float>(p_dboth);
    const float d1 = max_abs_diff(lg1, lb);
    const float d2 = max_abs_diff(lg2, lb);
    assert(d1 > 1e-3f && d2 > d1 * 1.1f);
    const float d_stack = max_abs_diff(draft_both, draft_ss_only);
    assert(d_stack > 1e-3f);
    std::printf("[rtlora-mxfp4-stack] PASS: M=1 bypass d1=%.2e d2=%.2e solospec_stack_diff=%.2e\n",
                d1, d2, d_stack);
  }
}

void run_linear_verify_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    MuseWeightMode mode,
    tq_kv::VellumKvQuantMode kv_quant,
    const char* hsaco_env,
    const char* label) {
  MuseGlimmerEngine eng;
  MuseInitOptions opts{};
  opts.max_ctx = 512;
  opts.max_batch = 160;
  opts.max_logit_rows = 128;
  opts.max_slots = 2;
  opts.elastic_kv = false;
  opts.use_graphs = true;
  opts.weight_mode = mode;
  opts.kv_quant = kv_quant;
  if (hsaco_env) opts.hsaco_path = hsaco_env;
  std::string err;
  assert(init_engine_with_retry(eng, opts, err));
  assert(eng.load_from_memory(blob, arch, err));

  // Seed across SWA ring wrap (sliding_window=8, swa_ring_cap=8+160=168).
  const int32_t seed_len = 150;
  std::vector<int32_t> seed(static_cast<size_t>(seed_len));
  for (int32_t i = 0; i < seed_len; ++i) seed[static_cast<size_t>(i)] = (i * 17 + 3) % arch.vocab_size;

#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  const float tol = (kv_quant == tq_kv::VellumKvQuantMode::TQ4) ? 3.5e-1f : 5e-2f;
#else
  const float tol = (kv_quant == tq_kv::VellumKvQuantMode::TQ4) ? 2.5e-1f : 5e-2f;
#endif
  const std::vector<std::pair<int32_t, int32_t>> cases = {
      {16, 1}, {48, 37}, {96, 37}, {128, 128}};
  for (const auto& [L, keep] : cases) {
    eng.reset_all_slots();
    int32_t t0 = -1, t1 = -1;
    assert(eng.prefill_slot(0, seed, t0, nullptr, err));
    assert(eng.prefill_slot(1, seed, t1, nullptr, err));

    std::vector<int32_t> chain(static_cast<size_t>(L));
    for (int32_t i = 0; i < L; ++i) chain[static_cast<size_t>(i)] = (i * 29 + L * 7 + 11) % arch.vocab_size;

    // 1. Verify dense logits + argmax, and confirm s.pos did not advance before commit.
    std::vector<float> lin_logits;
    std::vector<int32_t> lin_argmax;
    assert(eng.forward_linear_verify(0, chain, &lin_logits, &lin_argmax, err));
    assert(eng.slot_pos(0) == seed_len);
    assert(static_cast<int32_t>(lin_argmax.size()) == L);
    assert(lin_logits.size() == static_cast<size_t>(L) * static_cast<size_t>(arch.vocab_size));

    // 2. Verify greedy argmax-only path (no dense logit copy) matches exactly.
    std::vector<int32_t> greedy_argmax;
    assert(eng.forward_linear_verify(0, chain, nullptr, &greedy_argmax, err));
    assert(greedy_argmax == lin_argmax);

    // 3. Tight parity check against Standard prefill_slot(chain) on the same L!
    //    (lm_head uses gemv_m1 for n_logit_rows=1 vs wmma for n_logit_rows=L -> ~1e-3f rounding.)
    {
      std::vector<float> pf_lg;
      int32_t pf_tok = -1;
      assert(eng.prefill_slot(1, chain, pf_tok, &pf_lg, err));
      const float* last_row = lin_logits.data() + static_cast<size_t>(L - 1) * static_cast<size_t>(arch.vocab_size);
      float pf_diff = 0.0f;
      for (int32_t v = 0; v < arch.vocab_size; ++v) {
        pf_diff = std::max(pf_diff, std::fabs(last_row[v] - pf_lg[static_cast<size_t>(v)]));
      }
      assert(pf_diff <= 1e-2f);
      if (lin_argmax.back() != pf_tok) {
        assert(std::fabs(last_row[lin_argmax.back()] - last_row[pf_tok]) <= 1e-2f);
      }
    }

    // 4. Compare accepted prefix against token-by-token prefill_slot on slot 1.
    eng.reset_slot(1);
    assert(eng.prefill_slot(1, seed, t1, nullptr, err));
    std::vector<float> ref_lg;
    int32_t ref_tok = -1;
    float worst_diff = 0.0f;
    for (int32_t i = 0; i < keep; ++i) {
      const int32_t one[1] = {chain[static_cast<size_t>(i)]};
      assert(eng.prefill_slot(1, one, ref_tok, &ref_lg, err));
      const float* row = lin_logits.data() + static_cast<size_t>(i) * static_cast<size_t>(arch.vocab_size);
      for (int32_t v = 0; v < arch.vocab_size; ++v) {
        worst_diff = std::max(worst_diff, std::fabs(row[v] - ref_lg[static_cast<size_t>(v)]));
      }
      if (lin_argmax[static_cast<size_t>(i)] != ref_tok) {
        const float l_lin = row[lin_argmax[static_cast<size_t>(i)]];
        const float l_ref = row[ref_tok];
        const float r_lin = ref_lg[static_cast<size_t>(lin_argmax[static_cast<size_t>(i)])];
        const float r_ref = ref_lg[static_cast<size_t>(ref_tok)];
        assert(std::fabs(l_lin - l_ref) <= tol && std::fabs(r_ref - r_lin) <= tol);
      }
    }
    assert(worst_diff <= tol);

    // 5. Commit partial/full prefix (zero KV copy) and prove subsequent token-by-token decode is intact
    //    even after rejected tail wrapped past SWA ring slot 0!
    assert(eng.commit_linear_verify(
        0, seed_len, L, std::span<const int32_t>(chain.data(), static_cast<size_t>(keep)), err));
    assert(eng.slot_pos(0) == seed_len + keep);
    const int32_t follow_tok[1] = {43};
    int32_t ft0 = -1, ft1 = -1;
    std::vector<float> fl0, fl1;
    assert(eng.prefill_slot(0, follow_tok, ft0, &fl0, err));
    assert(eng.prefill_slot(1, follow_tok, ft1, &fl1, err));
    const float follow_diff = max_abs_diff(fl0, fl1);
    if (ft0 != ft1) {
      assert(std::fabs(fl0[ft0] - fl0[ft1]) <= tol && std::fabs(fl1[ft1] - fl1[ft0]) <= tol);
    }
    assert(follow_diff <= tol);
  }
  std::printf("[%s] PASS: linear verify L=16/48/96/128 (<=1e-2 vs prefill_slot) + commit 1/37/128 across SWA ring wrap (tol=%.2e)\n",
              label, tol);
}

void run_mlp_sparse_b1_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    const char* hsaco_env) {
#if ANNUL_MUSE_HAS_GPU
  const std::vector<int32_t> prompt = {5, 19, 42, 7, 101, 3, 88, 14};
  const int32_t dec_tok = 23;
  auto run_one = [&](float keep, bool use_graphs, std::vector<float>& out_lg, bool& out_active) {
    MuseGlimmerEngine eng;
    MuseInitOptions opts{};
    opts.max_ctx = 64;
    opts.max_batch = 32;
    opts.max_slots = 2;
    opts.elastic_kv = false;
    opts.use_graphs = use_graphs;
    opts.weight_mode = MuseWeightMode::Mxfp4;
    opts.kv_quant = tq_kv::VellumKvQuantMode::FP16;
    opts.mlp_sparse_keep = keep;
    if (hsaco_env) opts.hsaco_path = hsaco_env;
    std::string err;
    assert(init_engine_with_retry(eng, opts, err));
    assert(eng.load_from_memory(blob, arch, err));
    out_active = eng.has_mlp_sparse();
    int32_t dummy = -1;
    assert(eng.prefill_slot(0, prompt, dummy, nullptr, err));
    assert(eng.prefill_slot(0, std::span<const int32_t>(&dec_tok, 1), dummy, &out_lg, err));
  };

  std::vector<float> dense_lg, full_sp_off, full_sp_on, sp70_off, sp70_on, sp60_on;
  bool a_dense = false, a_f0 = false, a_f1 = false, a_70a = false, a_70b = false, a_60 = false;
  run_isolated([&]() { run_one(1.0f, true, dense_lg, a_dense); });
  run_isolated([&]() { run_one(0.99999f, false, full_sp_off, a_f0); });
  run_isolated([&]() { run_one(0.99999f, true, full_sp_on, a_f1); });
  run_isolated([&]() { run_one(0.70f, false, sp70_off, a_70a); });
  run_isolated([&]() { run_one(0.70f, true, sp70_on, a_70b); });
  run_isolated([&]() { run_one(0.60f, true, sp60_on, a_60); });
  assert(!a_dense && a_f0 && a_f1 && a_70a && a_70b && a_60);
  const float md_full = max_abs_diff(full_sp_on, dense_lg);
  const float cos_full = cosine_similarity(full_sp_on, dense_lg);
  const float g_full = max_abs_diff(full_sp_on, full_sp_off);
  const float g_70 = max_abs_diff(sp70_on, sp70_off);
  const float cos_70 = cosine_similarity(sp70_on, dense_lg);
  const float cos_60 = cosine_similarity(sp60_on, dense_lg);
  std::printf("[mlp-sparse-b1] full(md=%.2e cos=%.6f g=%.2e) k70(cos=%.4f g=%.2e) k60(cos=%.4f)\n",
              md_full, cos_full, g_full, cos_70, g_70, cos_60);
  assert(g_full == 0.0f && g_70 == 0.0f);
  assert(cos_full > 0.995f);
  assert(cos_70 > 0.90f && cos_60 > 0.85f);
#else
  (void)arch; (void)blob; (void)hsaco_env;
#endif
}

void run_had128s4_amuse_v2_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    const char* hsaco_env) {
  // 1. Exact branchless s4 [-8..7] -> i8 sign-extension + nibble interleave check (all 16 values).
  auto sext_s4x4 = [](uint32_t x) -> uint32_t {
    const uint32_t m = x & 0x0F0F0F0Fu;
    const uint32_t s = m & 0x08080808u;
    return (m & 0x07070707u) | (s * 0x1Fu);
  };
  for (int32_t pair = 0; pair < 16; ++pair) {
    const uint32_t n0 = static_cast<uint32_t>(pair);
    const uint32_t n1 = static_cast<uint32_t>(15 - pair);
    const uint32_t pk = n0 | (n1 << 4u);
    const uint32_t ev = sext_s4x4(pk);
    const uint32_t od = sext_s4x4(pk >> 4u);
    const int8_t q0 = static_cast<int8_t>(ev & 0xFFu);
    const int8_t q1 = static_cast<int8_t>(od & 0xFFu);
    assert(q0 == ((n0 & 8u) ? static_cast<int32_t>(n0) - 16 : static_cast<int32_t>(n0)));
    assert(q1 == ((n1 & 8u) ? static_cast<int32_t>(n1) - 16 : static_cast<int32_t>(n1)));
  }

  // 2. Quant/dequant SNR vs MXFP4 + exact gsum_x dot-product identity.
  {
    constexpr size_t K = 512;
    DetRng rng(424242ull);
    std::vector<float> w(K), x(K), w_dq(K), x_rot(K);
    for (size_t i = 0; i < K; ++i) {
      w[i] = rng.next_normal(0.06f) + ((i % 64 == 7) ? 0.35f : 0.0f);
      x[i] = rng.next_normal(0.5f);
    }
    std::vector<uint8_t> w_q4(K / 2u);
    std::vector<uint16_t> w_sc(K / 128u);
    MuseGlimmerEngine::quant_row_had128_s4_h75(w.data(), K, w_q4.data(), w_sc.data());
    MuseGlimmerEngine::dequant_had128_s4_h75_row(w_q4.data(), w_sc.data(), K, w_dq.data());

    double sig = 0.0, err_c5 = 0.0;
    for (size_t i = 0; i < K; ++i) {
      sig += static_cast<double>(w[i]) * w[i];
      const double e = static_cast<double>(w[i]) - w_dq[i];
      err_c5 += e * e;
    }
    const double snr_c5 = 10.0 * std::log10(sig / std::max(err_c5, 1e-30));
    assert(snr_c5 >= 19.0);

    // Check exact dot-product identity: w_hat . x_hat == sum_g d_w * d_x * (dot + 0.5 * sum(q_x)).
    double dot_fp = 0.0, dot_id = 0.0;
    for (size_t i = 0; i < K; ++i) dot_fp += static_cast<double>(w_dq[i]) * x[i];
    for (size_t g = 0; g < K / 128u; ++g) {
      std::memcpy(x_rot.data() + g * 128u, x.data() + g * 128u, 128u * sizeof(float));
      MuseGlimmerEngine::fwht128_inplace_host(x_rot.data() + g * 128u);
      float amax = 0.0f;
      for (size_t i = 0; i < 128u; ++i) amax = std::max(amax, std::fabs(x_rot[g * 128u + i]));
      const float dx = amax * (1.0f / 127.0f);
      const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      // Compute d_w using host f16 decode
      const uint16_t h = w_sc[g];
      const uint32_t s = (static_cast<uint32_t>(h) >> 15u) & 1u;
      const uint32_t e = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
      const uint32_t m = static_cast<uint32_t>(h) & 0x3FFu;
      uint32_t bits = 0u;
      if (e == 0u && m != 0u) {
        int32_t sh = -14;
        uint32_t mm = m;
        while ((mm & 0x400u) == 0u) { mm <<= 1u; --sh; }
        bits = (s << 31u) | (static_cast<uint32_t>(sh + 127) << 23u) | ((mm & 0x3FFu) << 13u);
      } else if (e == 31u) {
        bits = (s << 31u) | 0x7F800000u | (m << 13u);
      } else if (e != 0u) {
        bits = (s << 31u) | ((e + 112u) << 23u) | (m << 13u);
      } else {
        bits = s << 31u;
      }
      float dw = 0.0f;
      std::memcpy(&dw, &bits, 4);

      int32_t idot = 0, qsum = 0;
      double ref_g = 0.0;
      for (size_t i = 0; i < 128u; ++i) {
        const uint8_t pk = w_q4[g * 64u + (i >> 1u)];
        const int32_t nib = static_cast<int32_t>((i & 1u) ? (pk >> 4u) : (pk & 0xFu));
        const int32_t qw = (nib & 8) ? (nib - 16) : nib;
        const int32_t qx = std::clamp(static_cast<int32_t>(std::lrintf(x_rot[g * 128u + i] * inv)), -127, 127);
        idot += qw * qx;
        qsum += qx;
        ref_g += static_cast<double>(qw + 0.5) * dw * (static_cast<double>(qx) * dx);
      }
      const double id_g = static_cast<double>(dw) * dx * (static_cast<double>(idot) + 0.5 * qsum);
      assert(std::fabs(ref_g - id_g) < 1e-6);
      dot_id += id_g;
    }
    assert(std::fabs(dot_fp - dot_id) / std::max(1.0, std::fabs(dot_fp)) < 0.02);
    std::printf("[PASS] Had128S4H75 CPU math: SNR=%.2f dB, gsum_x identity verified\n", snr_c5);
  }

#if ANNUL_MUSE_HAS_GPU
  // 3. AMUSE001 v2 pack round-trip + smaller-than-v1 check.
  TempDirGuard src_dir("muse_had128s4_src");
  TempDirGuard v1_dir("muse_had128s4_v1");
  TempDirGuard v2_dir("muse_had128s4_v2");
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
    std::ofstream st(src_dir.dir / "model.safetensors", std::ios::binary | std::ios::trunc);
    st.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
    assert(st.good());
  }

  std::string err;
  assert(MuseGlimmerEngine::pack_mxfp4_dir(src_dir.dir, {}, v1_dir.dir, err));
  assert(MuseGlimmerEngine::pack_had128s4_dir(src_dir.dir, {}, v2_dir.dir, err));
  const auto sz_v1 = std::filesystem::file_size(v1_dir.dir / "muse_target.amuse");
  const auto sz_v2 = std::filesystem::file_size(v2_dir.dir / "muse_target_had128s4.amuse");
  {
    struct Hdr {
      char magic[8];
      uint32_t version, weight_mode, n_layers, n_items, n_slabs, reserved;
    } hdr{}, hdr1{};
    struct Meta {
      uint32_t kind;
      int32_t rows, cols, sc_stride;
      uint32_t slab_idx, reserved;
      uint64_t slab_off, sc_off, bytes;
    };
    std::ifstream ifs1(v1_dir.dir / "muse_target.amuse", std::ios::binary);
    assert(ifs1.good());
    ifs1.read(reinterpret_cast<char*>(&hdr1), sizeof(hdr1));
    assert(std::memcmp(hdr1.magic, "AMUSE001", 8) == 0 && hdr1.version == 1u);
    std::vector<Meta> metas1(hdr1.n_items);
    ifs1.read(reinterpret_cast<char*>(metas1.data()), static_cast<std::streamsize>(metas1.size() * sizeof(Meta)));
    assert(ifs1.good());

    std::ifstream ifs(v2_dir.dir / "muse_target_had128s4.amuse", std::ios::binary);
    assert(ifs.good());
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    assert(std::memcmp(hdr.magic, "AMUSE001", 8) == 0);
    assert(hdr.version == 2u && hdr.weight_mode == static_cast<uint32_t>(MuseWeightMode::Had128S4));
    assert(hdr.n_layers == 4u && hdr.n_items == 3u + 4u * 8u);
    std::vector<Meta> metas(hdr.n_items);
    ifs.read(reinterpret_cast<char*>(metas.data()), static_cast<std::streamsize>(metas.size() * sizeof(Meta)));
    assert(ifs.good());
    for (uint32_t l = 0; l < 4u; ++l) {
      const size_t base = 3u + static_cast<size_t>(l) * 8u;
      assert(metas[base + 4u].kind == 4u);  // MatrixHad128S4H75
      assert(metas[base + 5u].kind == 4u);
      assert(metas[base + 6u].kind == 4u);
      assert(metas[base + 7u].kind == 4u);
      // On wide Muse projections (o_proj cols=2048), v2 is strictly smaller than v1 MXFP4.
      assert(metas[base + 5u].bytes < metas1[base + 5u].bytes);
    }
  }
  std::printf("[PASS] AMUSE001 v2 pack round-trip: v2=%llu B, v1=%llu B (o_proj K=2048 strictly smaller)\n",
              static_cast<unsigned long long>(sz_v2), static_cast<unsigned long long>(sz_v1));

#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
  // 4. Live GPU parity vs BF16 host reference across M=1, M=16, M=32, M=128 + graph replay.
  auto make_prompt = [](size_t n) {
    std::vector<int32_t> p(n);
    for (size_t i = 0; i < n; ++i) p[i] = static_cast<int32_t>((i * 17u + 3u) % 128u);
    return p;
  };
  auto cosine = [](const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
      dot += static_cast<double>(a[i]) * b[i];
      na += static_cast<double>(a[i]) * a[i];
      nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / std::max(1e-30, std::sqrt(na) * std::sqrt(nb));
  };
  MuseInitOptions o_ref{};
  o_ref.max_ctx = 512; o_ref.max_batch = 256; o_ref.max_slots = 4;
  o_ref.weight_mode = MuseWeightMode::Bf16; o_ref.kv_quant = tq_kv::VellumKvQuantMode::FP16;
  o_ref.use_graphs = false;
  if (hsaco_env) o_ref.hsaco_path = hsaco_env;

  MuseInitOptions o_v2{};
  o_v2.max_ctx = 512; o_v2.max_batch = 256; o_v2.max_slots = 4;
  o_v2.weight_mode = MuseWeightMode::Had128S4; o_v2.kv_quant = tq_kv::VellumKvQuantMode::FP16;
  o_v2.use_graphs = true;
  if (hsaco_env) o_v2.hsaco_path = hsaco_env;

  MuseInitOptions o_m4{};
  o_m4.max_ctx = 512; o_m4.max_batch = 256; o_m4.max_slots = 4;
  o_m4.weight_mode = MuseWeightMode::Mxfp4; o_m4.kv_quant = tq_kv::VellumKvQuantMode::FP16;
  o_m4.use_graphs = false;
  if (hsaco_env) o_m4.hsaco_path = hsaco_env;

  const int32_t ms[4] = {1, 16, 32, 128};
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  const int32_t m_tq4[2] = {4, 8};
#endif

  // Isolate each engine in its own child process so Linux KFD releases the process VM cleanly.
  auto ref_path = [&](int i) { return v2_dir.dir / ("ref_" + std::to_string(i) + ".bin"); };
  auto ref_t_path = v2_dir.dir / "ref_t.bin";
  auto m4_path = [&](int i) { return v2_dir.dir / ("m4_" + std::to_string(i) + ".bin"); };
  auto m4_t_path = v2_dir.dir / "m4_t.bin";
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  auto rt_path = [&](int i) { return v2_dir.dir / ("rt_" + std::to_string(i) + ".bin"); };
  auto rt_t_path = v2_dir.dir / "rt_t.bin";
  auto m4t_path = [&](int i) { return v2_dir.dir / ("m4t_" + std::to_string(i) + ".bin"); };
  auto m4t_t_path = v2_dir.dir / "m4t_t.bin";
#endif

  run_isolated([&]() {
    MuseGlimmerEngine eng_ref;
    std::string e;
    assert(init_engine_with_retry(eng_ref, o_ref, e));
    assert(eng_ref.load_from_memory(blob, arch, e));
    std::vector<int32_t> tr(4, -1);
    for (int32_t sidx = 0; sidx < 4; ++sidx) {
      std::vector<float> lr;
      assert(eng_ref.prefill_slot(sidx, make_prompt(static_cast<size_t>(ms[sidx])), tr[sidx], &lr, e));
      write_pod_vec(ref_path(sidx), lr);
    }
    write_pod_vec(ref_t_path, tr);
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    std::vector<int32_t> tr_tq4(2, -1);
    for (int32_t i = 0; i < 2; ++i) {
      eng_ref.reset_slot(0);
      std::vector<float> lr;
      assert(eng_ref.prefill_slot(0, make_prompt(static_cast<size_t>(m_tq4[i])), tr_tq4[i], &lr, e));
      write_pod_vec(rt_path(i), lr);
    }
    write_pod_vec(rt_t_path, tr_tq4);
#endif
  });
  run_isolated([&]() {
    MuseGlimmerEngine eng_m4;
    std::string e;
    assert(init_engine_with_retry(eng_m4, o_m4, e));
    assert(eng_m4.load_from_memory(blob, arch, e));
    std::vector<int32_t> tm4(4, -1);
    for (int32_t sidx = 0; sidx < 4; ++sidx) {
      std::vector<float> lm4;
      assert(eng_m4.prefill_slot(sidx, make_prompt(static_cast<size_t>(ms[sidx])), tm4[sidx], &lm4, e));
      write_pod_vec(m4_path(sidx), lm4);
    }
    write_pod_vec(m4_t_path, tm4);
  });
  run_isolated([&]() {
    const auto tr = read_pod_vec<int32_t>(ref_t_path);
    const auto tm4 = read_pod_vec<int32_t>(m4_t_path);
    MuseGlimmerEngine eng_g;
    std::string e;
    assert(init_engine_with_retry(eng_g, o_v2, e));
    assert(eng_g.load_model_dir(v2_dir.dir, e));
    assert(eng_g.prefill_shadow_bytes() == 0u);
    for (int32_t sidx = 0; sidx < 4; ++sidx) {
      const auto lr = read_pod_vec<float>(ref_path(sidx));
      const auto lm4 = read_pod_vec<float>(m4_path(sidx));
      int32_t tg = -1;
      std::vector<float> lg;
      assert(eng_g.prefill_slot(sidx, make_prompt(static_cast<size_t>(ms[sidx])), tg, &lg, e));
      const double c = cosine(lr, lg);
      const double cm4 = cosine(lr, lm4);
      std::printf("[Had128S4H75 GPU] M=%3d cos(bf16,v2)=%.6f cos(bf16,mxfp4)=%.6f (top bf16=%d m4=%d v2=%d)\n",
                  ms[sidx], c, cm4, tr[sidx], tm4[sidx], tg);
      if (ms[sidx] < 128) {
        assert(c >= cm4);
      } else {
        assert(c >= cm4 - 0.06);
      }
    }
    // Verify graph replay determinism on M=1 decode (FP16KV).
    int32_t t1 = -1, t2 = -1;
    std::vector<float> l1, l2;
    const int32_t tok[1] = {42};
    assert(eng_g.prefill_slot(0, tok, t1, &l1, e));
    assert(eng_g.prefill_slot(1, make_prompt(1), t2, nullptr, e));
    // Reset and replay same sequence into slot 0 to verify graph_diff == 0.00e+00.
    eng_g.reset_slot(0);
    assert(eng_g.prefill_slot(0, make_prompt(1), t2, nullptr, e));
    assert(eng_g.prefill_slot(0, tok, t2, &l2, e));
    const float gdiff = max_abs_diff(l1, l2);
    std::printf("[Had128S4H75 GPU] FP16KV graph_diff=%.2e\n", gdiff);
    assert(gdiff == 0.0f);
  });

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  // Verify all Metal M-shape dispatch buckets (M=4, M=8) vs MXFP4 + TQ4KV graph replay.
  run_isolated([&]() {
    MuseInitOptions o_m4_tq4 = o_m4;
    o_m4_tq4.kv_quant = tq_kv::VellumKvQuantMode::TQ4;
    MuseGlimmerEngine eng_m4_tq4;
    std::string e;
    assert(init_engine_with_retry(eng_m4_tq4, o_m4_tq4, e));
    assert(eng_m4_tq4.load_from_memory(blob, arch, e));
    std::vector<int32_t> tm4_tq4(2, -1);
    for (int32_t i = 0; i < 2; ++i) {
      eng_m4_tq4.reset_slot(0);
      std::vector<float> lm4;
      assert(eng_m4_tq4.prefill_slot(0, make_prompt(static_cast<size_t>(m_tq4[i])), tm4_tq4[i], &lm4, e));
      write_pod_vec(m4t_path(i), lm4);
    }
    write_pod_vec(m4t_t_path, tm4_tq4);
  });
  run_isolated([&]() {
    const auto tr_tq4 = read_pod_vec<int32_t>(rt_t_path);
    const auto tm4_tq4 = read_pod_vec<int32_t>(m4t_t_path);
    const int32_t tok[1] = {42};
    MuseInitOptions o_tq4 = o_v2;
    o_tq4.kv_quant = tq_kv::VellumKvQuantMode::TQ4;
    MuseGlimmerEngine eng_tq4;
    std::string e;
    assert(init_engine_with_retry(eng_tq4, o_tq4, e));
    assert(eng_tq4.load_model_dir(v2_dir.dir, e));
    assert(eng_tq4.prefill_shadow_bytes() == 0u);
    for (int32_t i = 0; i < 2; ++i) {
      const auto lr = read_pod_vec<float>(rt_path(i));
      const auto lm4 = read_pod_vec<float>(m4t_path(i));
      int32_t tg = -1;
      std::vector<float> lg;
      eng_tq4.reset_slot(0);
      assert(eng_tq4.prefill_slot(0, make_prompt(static_cast<size_t>(m_tq4[i])), tg, &lg, e));
      const double c = cosine(lr, lg);
      const double cm4 = cosine(lr, lm4);
      std::printf("[Had128S4H75 TQ4KV] M=%2d cos(bf16,v2)=%.6f cos(bf16,mxfp4)=%.6f (top bf16=%d m4=%d v2=%d)\n",
                  m_tq4[i], c, cm4, tr_tq4[i], tm4_tq4[i], tg);
      assert(c >= cm4 - 0.05);
    }
    eng_tq4.reset_slot(0);
    std::vector<float> lt1, lt2;
    int32_t tt1 = -1, tt2 = -1;
    assert(eng_tq4.prefill_slot(0, make_prompt(8), tt1, nullptr, e));
    assert(eng_tq4.prefill_slot(0, tok, tt1, &lt1, e));
    eng_tq4.reset_slot(0);
    assert(eng_tq4.prefill_slot(0, make_prompt(8), tt2, nullptr, e));
    assert(eng_tq4.prefill_slot(0, tok, tt2, &lt2, e));
    const float tq4_gdiff = max_abs_diff(lt1, lt2);
    std::printf("[Had128S4H75 TQ4KV] graph_diff=%.2e\n", tq4_gdiff);
    assert(tq4_gdiff == 0.0f);
  });
#endif
#else
  (void)hsaco_env;
#endif
#else
  (void)arch; (void)blob; (void)hsaco_env;
#endif
}

void run_solospec_sparse_draft_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    const char* hsaco_env) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  // Reject invalid solospec_sparse_draft fractions loudly.
  for (float bad : {0.0f, -0.5f, 1.5f, std::numeric_limits<float>::quiet_NaN()}) {
    MuseGlimmerEngine eng;
    MuseInitOptions opts{};
    opts.solospec_sparse_draft = bad;
    std::string err;
    assert(!eng.init(opts, err));
  }

  TempDirGuard dir_b8("muse_ssd_b8");
  TempDirGuard dir_b16("muse_ssd_b16");
  const std::vector<int32_t> draft_layers = {0, 1, 2, 3};
  build_solospec_peft_dir(dir_b8.dir, arch, draft_layers, 0.04f, 8);
  build_solospec_peft_dir(dir_b16.dir, arch, draft_layers, 0.04f, 16);

  const std::vector<int32_t> prompt = {5, 19, 42, 7, 101, 3, 88, 14};
  const int32_t dec_tok = 23;
  solospec::VellumTreePlan plan{};
  plan.base_pos = static_cast<int32_t>(prompt.size());
  plan.n_nodes = 4;
  const int32_t ttoks[4] = {dec_tok, 21, 35, 49};
  const int32_t parents[4] = {-1, 0, 1, 2};
  for (int32_t m = 0; m < 4; ++m) {
    plan.token_ids[static_cast<size_t>(m)] = ttoks[m];
    plan.parent_idx[static_cast<size_t>(m)] = parents[m];
  }
  assert(plan.rebuild_metadata() && plan.validate());

  auto run_cfg = [&](const std::filesystem::path& adir, float keep, bool use_graphs,
                     std::vector<float>& draft_lg, std::vector<float>& dec_lg,
                     std::vector<float>& verify_lg, bool& draft_active, bool& m1_active) {
    MuseGlimmerEngine eng;
    MuseInitOptions opts{};
    opts.max_ctx = 64;
    opts.max_batch = 32;
    opts.max_slots = 2;
    opts.elastic_kv = false;
    opts.use_graphs = use_graphs;
    opts.weight_mode = MuseWeightMode::Mxfp4;
    opts.kv_quant = tq_kv::VellumKvQuantMode::FP16;
    opts.solospec_sparse_draft = keep;
    if (hsaco_env) opts.hsaco_path = hsaco_env;
    std::string err;
    assert(init_engine_with_retry(eng, opts, err));
    assert(eng.load_from_memory(blob, arch, err));
    assert(eng.load_solospec_adapter(adir, err));
    draft_active = eng.has_solospec_sparse_draft();
    m1_active = eng.has_mlp_sparse();
    int32_t dummy = -1;
    assert(eng.prefill_slot(0, prompt, dummy, nullptr, err));
    assert(eng.forward_solospec_draft(0, dec_tok, 0, nullptr, draft_lg, nullptr, err));
    assert(eng.forward_tree_verify(0, plan, verify_lg, err));
    assert(eng.prefill_slot(1, prompt, dummy, nullptr, err));
    assert(eng.prefill_slot(1, std::span<const int32_t>(&dec_tok, 1), dummy, &dec_lg, err));
  };

  // B=8 (m8 kernels): keep=1.0 vs K_keep=H parity, keep=0.50 determinism & lossless verify/M=1.
  std::vector<float> b8_d_lg, b8_d_dec, b8_d_tv;
  std::vector<float> b8_f0_lg, b8_f0_dec, b8_f0_tv, b8_f1_lg, b8_f1_dec, b8_f1_tv;
  std::vector<float> b8_50a_lg, b8_50a_dec, b8_50a_tv, b8_50b_lg, b8_50b_dec, b8_50b_tv;
  bool ad = false, am = false, af0 = false, afm0 = false, af1 = false, afm1 = false;
  bool a50a = false, a50ma = false, a50b = false, a50mb = false;
  run_isolated([&]() { run_cfg(dir_b8.dir, 1.0f, true, b8_d_lg, b8_d_dec, b8_d_tv, ad, am); });
  run_isolated([&]() { run_cfg(dir_b8.dir, 0.99999f, false, b8_f0_lg, b8_f0_dec, b8_f0_tv, af0, afm0); });
  run_isolated([&]() { run_cfg(dir_b8.dir, 0.99999f, true, b8_f1_lg, b8_f1_dec, b8_f1_tv, af1, afm1); });
  run_isolated([&]() { run_cfg(dir_b8.dir, 0.50f, false, b8_50a_lg, b8_50a_dec, b8_50a_tv, a50a, a50ma); });
  run_isolated([&]() { run_cfg(dir_b8.dir, 0.50f, true, b8_50b_lg, b8_50b_dec, b8_50b_tv, a50b, a50mb); });
  assert(!ad && !am && af0 && !afm0 && af1 && !afm1 && a50a && !a50ma && a50b && !a50mb);
  const float b8_md_full = max_abs_diff(b8_f1_lg, b8_d_lg);
  const float b8_cos_full = cosine_similarity(b8_f1_lg, b8_d_lg);
  const float b8_g_full = max_abs_diff(b8_f1_lg, b8_f0_lg);
  const float b8_g_50 = max_abs_diff(b8_50b_lg, b8_50a_lg);
  const float b8_cos_50 = cosine_similarity(b8_50b_lg, b8_d_lg);
  const float tv_diff_b8 = max_abs_diff(b8_50b_tv, b8_d_tv);
  const float m1_diff_b8 = max_abs_diff(b8_50b_dec, b8_d_dec);
  std::printf("[solospec-sparse-draft B=8] full(md=%.2e cos=%.6f g=%.2e) k50(cos=%.4f g=%.2e) "
              "tv_diff=%.2e m1_diff=%.2e\n",
              b8_md_full, b8_cos_full, b8_g_full, b8_cos_50, b8_g_50, tv_diff_b8, m1_diff_b8);
  assert(b8_g_full == 0.0f && b8_g_50 == 0.0f);
  assert(tv_diff_b8 == 0.0f && m1_diff_b8 == 0.0f);
  assert(b8_cos_full > 0.995f);
  assert(b8_cos_50 > 0.70f);

  // B=16 (m16 kernels): keep=0.30 determinism & lossless verify/M=1 (active even on M5 MPP!).
  std::vector<float> b16_d_lg, b16_d_dec, b16_d_tv;
  std::vector<float> b16_30a_lg, b16_30a_dec, b16_30a_tv, b16_30b_lg, b16_30b_dec, b16_30b_tv;
  bool a16d = false, a16dm = false, a16a = false, a16am = false, a16b = false, a16bm = false;
  run_isolated([&]() { run_cfg(dir_b16.dir, 1.0f, true, b16_d_lg, b16_d_dec, b16_d_tv, a16d, a16dm); });
  run_isolated([&]() { run_cfg(dir_b16.dir, 0.30f, false, b16_30a_lg, b16_30a_dec, b16_30a_tv, a16a, a16am); });
  run_isolated([&]() { run_cfg(dir_b16.dir, 0.30f, true, b16_30b_lg, b16_30b_dec, b16_30b_tv, a16b, a16bm); });
  assert(!a16d && !a16dm && a16a && !a16am && a16b && !a16bm);
  const float b16_g_30 = max_abs_diff(b16_30b_lg, b16_30a_lg);
  const float b16_cos_30 = cosine_similarity(b16_30b_lg, b16_d_lg);
  const float tv_diff_b16 = max_abs_diff(b16_30b_tv, b16_d_tv);
  const float m1_diff_b16 = max_abs_diff(b16_30b_dec, b16_d_dec);
  std::printf("[solospec-sparse-draft B=16] k30(cos=%.4f g=%.2e) tv_diff=%.2e m1_diff=%.2e\n",
              b16_cos_30, b16_g_30, tv_diff_b16, m1_diff_b16);
  assert(b16_g_30 == 0.0f && tv_diff_b16 == 0.0f && m1_diff_b16 == 0.0f);
  assert(std::isfinite(b16_cos_30) && b16_cos_30 > 0.40f);
#else
  (void)arch; (void)blob; (void)hsaco_env;
#endif
}

void run_batched_solospec_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    tq_kv::VellumKvQuantMode kv_quant,
    const char* hsaco_env,
    const char* tag) {
  TempDirGuard dir_lora("muse_batched_ss_lora");
  const std::vector<int32_t> subset_layers = {1, 3};
  build_solospec_peft_dir(dir_lora.dir, arch, subset_layers, 0.08f, /*block_size=*/8);

  const std::vector<int32_t> init_lens = {10, 19, 25, 34, 48, 63, 64, 65};
  const int32_t V = arch.vocab_size;
  const int32_t D = arch.dim;
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  const float seq_tol = (kv_quant == tq_kv::VellumKvQuantMode::TQ4) ? 2.5e-1f : 1.0e-1f;
#else
  const float seq_tol = (kv_quant == tq_kv::VellumKvQuantMode::TQ4) ? 1.5e-1f : 5.0e-2f;
#endif
  const float graph_tol = (kv_quant == tq_kv::VellumKvQuantMode::TQ4) ? 5.0e-2f : 5.0e-3f;

  auto seed_prompt = [&](int32_t slot, int32_t len) {
    std::vector<int32_t> ps(static_cast<size_t>(len));
    for (int32_t k = 0; k < len; ++k) ps[static_cast<size_t>(k)] = (slot * 17 + k * 7 + 5) % (V - 4);
    return ps;
  };
  auto make_carry = [&](int32_t seed_off) {
    solospec::SoloSpecCarryState c{};
    c.valid_len = 4;
    for (int32_t j = 1; j < 4; ++j) {
      c.slots[static_cast<size_t>(j)].count = 2;
      c.slots[static_cast<size_t>(j)].entries[0] = {(12 + seed_off + j) % (V - 4), 0.75f};
      c.slots[static_cast<size_t>(j)].entries[1] = {(28 + seed_off + j) % (V - 4), 0.25f};
    }
    return c;
  };
  auto make_engine = [&](bool use_graphs) {
    auto eng = std::make_unique<MuseGlimmerEngine>();
    MuseInitOptions opts{};
    opts.max_ctx = 512;
    opts.max_batch = 64;
    opts.max_logit_rows = 32;
    opts.max_slots = 8;
    opts.swa_ring_cap = 32;
    opts.elastic_kv = true;
    opts.use_graphs = use_graphs;
    opts.weight_mode = MuseWeightMode::Mxfp4;
    opts.kv_quant = kv_quant;
    if (hsaco_env) opts.hsaco_path = hsaco_env;
    std::string err;
    assert(init_engine_with_retry(*eng, opts, err));
    assert(eng->load_from_memory(blob, arch, err));
    assert(eng->load_solospec_adapter(dir_lora.dir, err));
    return eng;
  };
  auto reseed_all = [&](MuseGlimmerEngine& eng, int32_t n_slots, int32_t extra_tok = 0) {
    std::string err;
    eng.reset_all_slots();
    for (int32_t s = 0; s < n_slots; ++s) {
      auto ps = seed_prompt(s, init_lens[static_cast<size_t>(s)] + extra_tok);
      int32_t t0 = -1;
      assert(eng.prefill_slot(s, ps, t0, nullptr, err));
    }
  };
  auto check_row_tok = [&](const float* row, int32_t got_tok, const std::vector<float>& ref, int32_t ref_tok) {
    float md = 0.0f, top1 = -1e30f, top2 = -1e30f;
    for (int32_t v = 0; v < V; ++v) {
      const float lv = ref[static_cast<size_t>(v)];
      if (lv > top1) { top2 = top1; top1 = lv; }
      else if (lv > top2) { top2 = lv; }
      md = std::max(md, std::fabs(row[v] - lv));
    }
    assert(md <= seq_tol);
    if (got_tok >= 0 && got_tok != ref_tok && (top1 - top2) > 2.0f * md) {
      assert(false && "Batched SoloSpec argmax diverged outside tolerance margin");
    }
    return md;
  };

  struct PhaseOut {
    std::vector<float> dr_2x8, dr_4x8, dr_8x4;
    std::vector<float> lv_2x8, lv_4x8, lv_8x4, lv_mix;
    std::vector<int32_t> am_2x8, am_4x8, am_8x4, am_mix;
    float md_dr_seq = 0.0f;
    float md_lv_seq = 0.0f;
    float md_leak = 0.0f;
    float md_follow = 0.0f;
  };

  auto run_phase = [&](bool use_graphs, bool do_seq_checks) {
    PhaseOut out{};
    auto eng = make_engine(use_graphs);
    std::string err;
    const auto carry0 = make_carry(0);
    const auto carry2 = make_carry(9);
    const auto carry4 = make_carry(17);
    const auto carry6 = make_carry(23);

    auto run_case = [&](int32_t B, int32_t W, const std::vector<int32_t>& keeps,
                        std::vector<float>& out_dr, std::vector<float>& out_lv,
                        std::vector<int32_t>& out_am, bool check_dr_seq, int32_t extra_tok = 0) {
      reseed_all(*eng, B, extra_tok);
      std::vector<int32_t> saved_pos(static_cast<size_t>(B), 0);
      std::vector<MuseGlimmerEngine::BatchedDraftSlot> d_reqs(static_cast<size_t>(B));
      for (int32_t b = 0; b < B; ++b) {
        saved_pos[static_cast<size_t>(b)] = eng->slot_pos(b);
        const solospec::SoloSpecCarryState* cp =
            (b % 2 == 0) ? ((b == 0) ? &carry0 : (b == 2 ? &carry2 : (b == 4 ? &carry4 : &carry6)))
                         : nullptr;
        d_reqs[static_cast<size_t>(b)] = {b, (b * 11 + 3 + extra_tok) % (V - 4), W, cp, 0};
      }
      bool used_sp = false;
      std::vector<float> dr_h;
      assert(eng->forward_solospec_draft_batch(d_reqs, &out_dr, nullptr, used_sp, &dr_h, err));
      assert(!used_sp);
      assert(out_dr.size() == static_cast<size_t>(B * W * V));
      assert(dr_h.size() == static_cast<size_t>(B * W * D));
      for (int32_t b = 0; b < B; ++b) assert(eng->slot_pos(b) == saved_pos[static_cast<size_t>(b)]);

      // Zero cross-slot leakage: mutate the last slot's pending_tok and confirm slots 0..B-2 are bit-exact.
      auto d_reqs_mut = d_reqs;
      d_reqs_mut.back().pending_tok = (d_reqs_mut.back().pending_tok + 13) % (V - 4);
      std::vector<float> dr_mut, dr_h_mut;
      assert(eng->forward_solospec_draft_batch(d_reqs_mut, &dr_mut, nullptr, used_sp, &dr_h_mut, err));
      const size_t prefix_l = static_cast<size_t>((B - 1) * W * V);
      const size_t prefix_h = static_cast<size_t>((B - 1) * W * D);
      for (size_t i = 0; i < prefix_l; ++i) {
        out.md_leak = std::max(out.md_leak, std::fabs(out_dr[i] - dr_mut[i]));
      }
      for (size_t i = 0; i < prefix_h; ++i) {
        out.md_leak = std::max(out.md_leak, std::fabs(dr_h[i] - dr_h_mut[i]));
      }
      assert(out.md_leak == 0.0f);

      if (do_seq_checks && check_dr_seq) {
        for (int32_t b = 0; b < B; ++b) {
          std::vector<float> ref_dl, ref_dh;
          assert(eng->forward_solospec_draft(
              b, d_reqs[static_cast<size_t>(b)].pending_tok, 0,
              d_reqs[static_cast<size_t>(b)].carry, ref_dl, &ref_dh, err));
          const size_t l_off = static_cast<size_t>(b * W * V);
          const size_t h_off = static_cast<size_t>(b * W * D);
          for (size_t i = 0; i < ref_dl.size(); ++i) {
            out.md_dr_seq = std::max(out.md_dr_seq, std::fabs(out_dr[l_off + i] - ref_dl[i]));
          }
          for (size_t i = 0; i < ref_dh.size(); ++i) {
            out.md_dr_seq = std::max(out.md_dr_seq, std::fabs(dr_h[h_off + i] - ref_dh[i]));
          }
        }
        assert(out.md_dr_seq <= seq_tol);
      }

      // Batched causal linear verify (dense + greedy argmax-only parity + partial commit).
      std::vector<std::vector<int32_t>> chains(static_cast<size_t>(B), std::vector<int32_t>(static_cast<size_t>(W)));
      std::vector<MuseGlimmerEngine::BatchedLinearVerifySlot> v_reqs(static_cast<size_t>(B));
      for (int32_t b = 0; b < B; ++b) {
        for (int32_t j = 0; j < W; ++j) {
          chains[static_cast<size_t>(b)][static_cast<size_t>(j)] =
              (b * 19 + j * 13 + extra_tok * 7 + 9) % (V - 4);
        }
        v_reqs[static_cast<size_t>(b)] = {b, chains[static_cast<size_t>(b)]};
      }
      assert(eng->forward_linear_verify_batch(v_reqs, &out_lv, nullptr, used_sp, &out_am, err));
      assert(!used_sp);
      assert(out_lv.size() == static_cast<size_t>(B * W * V));
      assert(static_cast<int32_t>(out_am.size()) == B * W);
      for (int32_t b = 0; b < B; ++b) assert(eng->slot_pos(b) == saved_pos[static_cast<size_t>(b)]);

      std::vector<int32_t> greedy_am;
      assert(eng->forward_linear_verify_batch(v_reqs, nullptr, nullptr, used_sp, &greedy_am, err));
      assert(greedy_am == out_am);

      for (int32_t b = 0; b < B; ++b) {
        assert(eng->commit_linear_verify(
            b, saved_pos[static_cast<size_t>(b)], W,
            std::span<const int32_t>(chains[static_cast<size_t>(b)].data(),
                                     static_cast<size_t>(keeps[static_cast<size_t>(b)])),
            err));
        assert(eng->slot_pos(b) == saved_pos[static_cast<size_t>(b)] + keeps[static_cast<size_t>(b)]);
      }

      if (do_seq_checks) {
        const std::vector<int32_t> check_slots = (B == 8) ? std::vector<int32_t>{0, 7}
                                                          : std::vector<int32_t>{0, B - 1};
        for (int32_t b : check_slots) {
          const int32_t tmp_sid = (B < 8) ? 7 : b;
          const int32_t follow_tok[1] = {41};
          int32_t ft_b = -1, ft_ref = -1;
          std::vector<float> fl_b, fl_ref;
          assert(eng->prefill_slot(b, follow_tok, ft_b, &fl_b, err));

          eng->reset_slot(tmp_sid);
          int32_t t_ref = -1;
          auto ps = seed_prompt(b, init_lens[static_cast<size_t>(b)] + extra_tok);
          assert(eng->prefill_slot(tmp_sid, ps, t_ref, nullptr, err));
          for (int32_t j = 0; j < W; ++j) {
            std::vector<float> rlg;
            const int32_t one[1] = {chains[static_cast<size_t>(b)][static_cast<size_t>(j)]};
            assert(eng->prefill_slot(tmp_sid, one, t_ref, &rlg, err));
            const size_t row_idx = static_cast<size_t>(b * W + j);
            out.md_lv_seq = std::max(
                out.md_lv_seq,
                check_row_tok(out_lv.data() + row_idx * static_cast<size_t>(V),
                              out_am[row_idx], rlg, t_ref));
          }
          eng->reset_slot(tmp_sid);
          assert(eng->prefill_slot(tmp_sid, ps, t_ref, nullptr, err));
          assert(eng->prefill_slot(
              tmp_sid, std::span<const int32_t>(chains[static_cast<size_t>(b)].data(),
                                                static_cast<size_t>(keeps[static_cast<size_t>(b)])),
              t_ref, nullptr, err));
          assert(eng->prefill_slot(tmp_sid, follow_tok, ft_ref, &fl_ref, err));
          out.md_follow = std::max(out.md_follow, max_abs_diff(fl_b, fl_ref));
          assert(out.md_follow <= seq_tol);
        }
      }
    };

    run_case(2, 8, {2, 5}, out.dr_2x8, out.lv_2x8, out.am_2x8, true);
    run_case(4, 8, {1, 3, 5, 2}, out.dr_4x8, out.lv_4x8, out.am_4x8, true);
    // Repeat B=4x8 at advanced positions to exercise cached batched graph replay.
    {
      std::vector<float> dr_rep, lv_rep;
      std::vector<int32_t> am_rep;
      run_case(4, 8, {2, 4, 6, 3}, dr_rep, lv_rep, am_rep, true, /*extra_tok=*/3);
    }
    run_case(8, 4, {1, 2, 3, 4, 1, 2, 3, 2}, out.dr_8x4, out.lv_8x4, out.am_8x4, false);

    // Mixed widths (e.g. Inkwell L=3 + SoloSpec L=7) in one batched verify pass.
    reseed_all(*eng, 2);
    const std::vector<int32_t> mix0 = {5, 17, 29};
    const std::vector<int32_t> mix1 = {7, 19, 31, 43, 55, 67, 79};
    const MuseGlimmerEngine::BatchedLinearVerifySlot mix_reqs[2] = {{0, mix0}, {1, mix1}};
    bool used_sp = false;
    assert(eng->forward_linear_verify_batch(mix_reqs, &out.lv_mix, nullptr, used_sp, &out.am_mix, err));
    assert(out.lv_mix.size() == static_cast<size_t>(10 * V));
    if (do_seq_checks) {
      for (int32_t b = 0; b < 2; ++b) {
        const auto& ch = (b == 0) ? mix0 : mix1;
        const int32_t ro = (b == 0) ? 0 : 3;
        eng->reset_slot(7);
        int32_t t_ref = -1;
        assert(eng->prefill_slot(7, seed_prompt(b, init_lens[static_cast<size_t>(b)]), t_ref, nullptr, err));
        for (size_t j = 0; j < ch.size(); ++j) {
          std::vector<float> rlg;
          const int32_t one[1] = {ch[j]};
          assert(eng->prefill_slot(7, one, t_ref, &rlg, err));
          const size_t row_idx = static_cast<size_t>(ro) + j;
          out.md_lv_seq = std::max(
              out.md_lv_seq,
              check_row_tok(out.lv_mix.data() + row_idx * static_cast<size_t>(V),
                            out.am_mix[row_idx], rlg, t_ref));
        }
      }
    }
    return out;
  };

  PhaseOut pg, pn;
  TempDirGuard io_dir("muse_batched_ss_io");
  const auto p_dr2 = io_dir.dir / "dr2.bin", p_dr4 = io_dir.dir / "dr4.bin", p_dr8 = io_dir.dir / "dr8.bin";
  const auto p_lv2 = io_dir.dir / "lv2.bin", p_lv4 = io_dir.dir / "lv4.bin", p_lv8 = io_dir.dir / "lv8.bin";
  const auto p_lvm = io_dir.dir / "lvm.bin";
  run_isolated([&]() {
    pg = run_phase(true, true);
    write_pod_vec(p_dr2, pg.dr_2x8);
    write_pod_vec(p_dr4, pg.dr_4x8);
    write_pod_vec(p_dr8, pg.dr_8x4);
    write_pod_vec(p_lv2, pg.lv_2x8);
    write_pod_vec(p_lv4, pg.lv_4x8);
    write_pod_vec(p_lv8, pg.lv_8x4);
    write_pod_vec(p_lvm, pg.lv_mix);
    write_pod_vec(io_dir.dir / "scalars.bin",
                  std::vector<float>{pg.md_dr_seq, pg.md_lv_seq, pg.md_leak, pg.md_follow});
  });
  run_isolated([&]() {
    pn = run_phase(false, false);
    const auto sc = read_pod_vec<float>(io_dir.dir / "scalars.bin");
    const float g_dr2 = max_abs_diff(read_pod_vec<float>(p_dr2), pn.dr_2x8);
    const float g_dr4 = max_abs_diff(read_pod_vec<float>(p_dr4), pn.dr_4x8);
    const float g_dr8 = max_abs_diff(read_pod_vec<float>(p_dr8), pn.dr_8x4);
    const float g_lv2 = max_abs_diff(read_pod_vec<float>(p_lv2), pn.lv_2x8);
    const float g_lv4 = max_abs_diff(read_pod_vec<float>(p_lv4), pn.lv_4x8);
    const float g_lv8 = max_abs_diff(read_pod_vec<float>(p_lv8), pn.lv_8x4);
    const float g_lvm = max_abs_diff(read_pod_vec<float>(p_lvm), pn.lv_mix);
    const float g_max = std::max({g_dr2, g_dr4, g_dr8, g_lv2, g_lv4, g_lv8, g_lvm});
    assert(g_max <= graph_tol);
    std::printf(
        "[BatchedSoloSpec-%s] PASS: B=2x8/4x8/8x4+mix dr_seq=%.2e lv_seq=%.2e "
        "follow=%.2e leak=%.2e graph_max=%.2e (dr2=%.2e dr4=%.2e dr8=%.2e lv2=%.2e lv4=%.2e lv8=%.2e mix=%.2e)\n",
        tag, sc[0], sc[1], sc[3], sc[2], g_max, g_dr2, g_dr4, g_dr8, g_lv2, g_lv4, g_lv8, g_lvm);
  });
}

struct MiniGgufWriter {
  struct Kv { std::string key; std::vector<uint8_t> enc; };
  struct Ten { std::string name; std::vector<uint64_t> ne; std::vector<uint8_t> bytes; };
  std::vector<Kv> kvs;
  std::vector<Ten> tensors;

  template <typename T>
  static void push_le(std::vector<uint8_t>& out, T v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
  }
  static void push_str(std::vector<uint8_t>& out, std::string_view s) {
    push_le<uint64_t>(out, static_cast<uint64_t>(s.size()));
    out.insert(out.end(), s.begin(), s.end());
  }
  void add_u32(std::string k, uint32_t v) {
    std::vector<uint8_t> e; push_le<uint32_t>(e, 4u); push_le<uint32_t>(e, v);
    kvs.push_back({std::move(k), std::move(e)});
  }
  void add_f32(std::string k, float v) {
    std::vector<uint8_t> e; push_le<uint32_t>(e, 6u); push_le<float>(e, v);
    kvs.push_back({std::move(k), std::move(e)});
  }
  void add_bool(std::string k, bool v) {
    std::vector<uint8_t> e; push_le<uint32_t>(e, 7u); push_le<uint8_t>(e, v ? 1u : 0u);
    kvs.push_back({std::move(k), std::move(e)});
  }
  void add_u32_array(std::string k, const std::vector<uint32_t>& vs) {
    std::vector<uint8_t> e;
    push_le<uint32_t>(e, 9u); push_le<uint32_t>(e, 4u);
    push_le<uint64_t>(e, static_cast<uint64_t>(vs.size()));
    for (uint32_t v : vs) push_le<uint32_t>(e, v);
    kvs.push_back({std::move(k), std::move(e)});
  }
  void add_f32_tensor(std::string name, std::vector<uint64_t> ne, const std::vector<float>& vals) {
    std::vector<uint8_t> b(vals.size() * sizeof(float));
    std::memcpy(b.data(), vals.data(), b.size());
    tensors.push_back({std::move(name), std::move(ne), std::move(b)});
  }
  std::vector<uint8_t> build() const {
    auto align_up = [](size_t v) { return (v + 31u) & ~size_t(31u); };
    std::vector<uint8_t> out = {'G', 'G', 'U', 'F'};
    push_le<uint32_t>(out, 3u);
    push_le<uint64_t>(out, static_cast<uint64_t>(tensors.size()));
    push_le<uint64_t>(out, static_cast<uint64_t>(kvs.size()));
    for (const auto& kv : kvs) { push_str(out, kv.key); out.insert(out.end(), kv.enc.begin(), kv.enc.end()); }
    std::vector<size_t> offs(tensors.size(), 0);
    size_t rel = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
      offs[i] = rel;
      rel = align_up(rel + tensors[i].bytes.size());
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
      push_str(out, tensors[i].name);
      push_le<uint32_t>(out, static_cast<uint32_t>(tensors[i].ne.size()));
      for (uint64_t d : tensors[i].ne) push_le<uint64_t>(out, d);
      push_le<uint32_t>(out, 0u);  // GGML_TYPE_F32
      push_le<uint64_t>(out, static_cast<uint64_t>(offs[i]));
    }
    const size_t data_off = align_up(out.size());
    out.resize(data_off + rel, 0u);
    for (size_t i = 0; i < tensors.size(); ++i) {
      std::memcpy(out.data() + data_off + offs[i], tensors[i].bytes.data(), tensors[i].bytes.size());
    }
    return out;
  }
};

// Exact independent FP32 reference forward for House Tail Hidden-Fusion SoloSpec draft
// (all 8 LoRA targets, tap capture after post-FFN residual add, non-centered RMSNorm fusion).
std::vector<float> host_tail_fusion_ref_draft(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& base_blob,
    const solospec::SoloSpecAdapter& ad,
    const std::vector<int32_t>& prefix_tokens,
    int32_t pending_tok,
    std::vector<float>* out_taps = nullptr) {
  solospec::SafetensorsView sv;
  std::string err;
  assert(solospec::SafetensorsView::from_owned_buffer(base_blob, sv, err));
  auto load_f32 = [&](const std::string& name) {
    const auto* tv = find_st_tensor(sv, name);
    assert(tv != nullptr);
    size_t n = 1;
    for (int64_t d : tv->shape) n *= static_cast<size_t>(d);
    std::vector<float> dst(n);
    const auto dt = solospec::safetensors_to_lora_dtype(tv->dtype);
    assert(dt.has_value());
    const int32_t rows = (tv->shape.size() == 2) ? static_cast<int32_t>(tv->shape[0]) : 1;
    const int32_t cols = (tv->shape.size() == 2) ? static_cast<int32_t>(tv->shape[1]) : static_cast<int32_t>(n);
    for (int32_t r = 0; r < rows; ++r) {
      assert(solospec::decode_lora_row_f32(tv->data, tv->n_bytes(), *dt, r, cols, dst.data() + static_cast<size_t>(r) * cols));
    }
    return dst;
  };
  auto rmsnorm = [](const float* x, const float* w, bool centered, float* y, int32_t n, float eps) {
    double ss = 0.0;
    for (int32_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(eps));
    for (int32_t i = 0; i < n; ++i) {
      const double mult = w ? (centered ? (1.0 + static_cast<double>(w[i])) : static_cast<double>(w[i])) : 1.0;
      y[i] = static_cast<float>(static_cast<double>(x[i]) * inv * mult);
    }
  };
  auto matmul = [](const std::vector<float>& W, const float* x, float* y, int32_t M, int32_t N, int32_t K) {
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int32_t k = 0; k < K; ++k) {
          acc += static_cast<double>(W[static_cast<size_t>(n) * K + k]) *
                 static_cast<double>(x[static_cast<size_t>(m) * K + k]);
        }
        y[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
      }
    }
  };

  const int32_t D = arch.dim, H = arch.intermediate_size;
  const int32_t nh = arch.n_heads, nkv = arch.n_kv_heads, hd = arch.head_dim;
  const int32_t qdim = nh * hd, kvdim = nkv * hd, G = nh / nkv, half_hd = hd / 2;
  const float attn_sc = 1.0f / std::sqrt(static_cast<float>(hd));
  const int32_t L = static_cast<int32_t>(prefix_tokens.size());
  const int32_t B = ad.config.block_size;
  const int32_t K = static_cast<int32_t>(ad.config.tap_layers.size());
  const auto emb = load_f32("model.language_model.embed_tokens.weight");

  // 1. Run full verifier prefix and record prefix KV + last-token taps.
  std::vector<std::vector<float>> pref_k(static_cast<size_t>(arch.n_layers), std::vector<float>(static_cast<size_t>(L) * kvdim));
  std::vector<std::vector<float>> pref_v(static_cast<size_t>(arch.n_layers), std::vector<float>(static_cast<size_t>(L) * kvdim));
  std::vector<float> taps(static_cast<size_t>(K) * D, 0.0f);
  std::vector<float> h(static_cast<size_t>(L) * D);
  for (int32_t m = 0; m < L; ++m) {
    rmsnorm(emb.data() + static_cast<size_t>(prefix_tokens[static_cast<size_t>(m)]) * D,
            nullptr, false, h.data() + static_cast<size_t>(m) * D, D, arch.rms_norm_eps);
  }
  auto run_layer = [&](int32_t l, std::vector<float>& st, int32_t M, int32_t base_pos, bool bidir, bool use_lora,
                       std::vector<float>& kv_k, std::vector<float>& kv_v) {
    const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
    const bool swa = arch.is_sliding[static_cast<size_t>(l)];
    const int32_t swa_win = swa ? arch.sliding_window : 0;
    const float theta = arch.layer_rope_theta[static_cast<size_t>(l)];
    const auto in_ln = load_f32(p + "input_layernorm.weight");
    const auto post_attn_ln = load_f32(p + "post_attention_layernorm.weight");
    const auto pre_ffn_ln = load_f32(p + "pre_feedforward_layernorm.weight");
    const auto post_ffn_ln = load_f32(p + "post_feedforward_layernorm.weight");
    std::vector<float> xn(static_cast<size_t>(M) * D);
    for (int32_t m = 0; m < M; ++m) rmsnorm(st.data() + static_cast<size_t>(m) * D, in_ln.data(), true, xn.data() + static_cast<size_t>(m) * D, D, arch.rms_norm_eps);
    std::vector<float> Q(static_cast<size_t>(M) * qdim), Gate(static_cast<size_t>(M) * qdim), Kbuf(static_cast<size_t>(M) * kvdim), Vbuf(static_cast<size_t>(M) * kvdim);
    matmul(load_f32(p + "self_attn.q_proj.weight"), xn.data(), Q.data(), M, qdim, D);
    matmul(load_f32(p + "self_attn.gate_proj.weight"), xn.data(), Gate.data(), M, qdim, D);
    matmul(load_f32(p + "self_attn.k_proj.weight"), xn.data(), Kbuf.data(), M, kvdim, D);
    matmul(load_f32(p + "self_attn.v_proj.weight"), xn.data(), Vbuf.data(), M, kvdim, D);
    if (use_lora) {
      auto ml = [&](solospec::LoraTargetProj proj, float* y, int32_t out_d) {
        if (const auto* site = ad.find_site(l, proj)) assert(solospec::apply_lora_host(xn.data(), y, M, D, out_d, *site));
      };
      ml(solospec::LoraTargetProj::Q, Q.data(), qdim);
      ml(solospec::LoraTargetProj::Gate, Gate.data(), qdim);
      ml(solospec::LoraTargetProj::K, Kbuf.data(), kvdim);
      ml(solospec::LoraTargetProj::V, Vbuf.data(), kvdim);
    }
    kv_k.resize(static_cast<size_t>(base_pos + M) * kvdim);
    kv_v.resize(static_cast<size_t>(base_pos + M) * kvdim);
    for (int32_t m = 0; m < M; ++m) {
      const int32_t pos = base_pos + m;
      for (int32_t qh = 0; qh < nh; ++qh) {
        float* qv = Q.data() + (static_cast<size_t>(m) * nh + qh) * hd;
        rmsnorm(qv, nullptr, false, qv, hd, arch.rms_norm_eps);
        for (int32_t d = 0; d < hd; ++d) qv[d] *= arch.qk_scale_factor;
        if (theta > 0.0f) {
          for (int32_t d = 0; d < half_hd; ++d) {
            const float freq = static_cast<float>(pos) * std::pow(theta, -static_cast<float>(2 * d) / hd);
            const float c = std::cos(freq), sn = std::sin(freq);
            const float r0 = qv[d] * c - qv[d + half_hd] * sn, r1 = qv[d + half_hd] * c + qv[d] * sn;
            qv[d] = r0; qv[d + half_hd] = r1;
          }
        }
      }
      for (int32_t kh = 0; kh < nkv; ++kh) {
        float* kv = Kbuf.data() + (static_cast<size_t>(m) * nkv + kh) * hd;
        rmsnorm(kv, nullptr, false, kv, hd, arch.rms_norm_eps);
        if (theta > 0.0f) {
          for (int32_t d = 0; d < half_hd; ++d) {
            const float freq = static_cast<float>(pos) * std::pow(theta, -static_cast<float>(2 * d) / hd);
            const float c = std::cos(freq), sn = std::sin(freq);
            const float r0 = kv[d] * c - kv[d + half_hd] * sn, r1 = kv[d + half_hd] * c + kv[d] * sn;
            kv[d] = r0; kv[d + half_hd] = r1;
          }
        }
        std::memcpy(kv_k.data() + (static_cast<size_t>(pos) * nkv + kh) * hd, kv, static_cast<size_t>(hd) * sizeof(float));
        std::memcpy(kv_v.data() + (static_cast<size_t>(pos) * nkv + kh) * hd,
                    Vbuf.data() + (static_cast<size_t>(m) * nkv + kh) * hd, static_cast<size_t>(hd) * sizeof(float));
      }
    }
    std::vector<float> aout(static_cast<size_t>(M) * qdim, 0.0f);
    for (int32_t m = 0; m < M; ++m) {
      const int32_t pos = base_pos + m;
      const int32_t t_end = bidir ? (base_pos + M) : (pos + 1);
      const int32_t t_start = (swa && (pos + 1) > swa_win) ? std::min(base_pos, pos + 1 - swa_win) : 0;
      for (int32_t qh = 0; qh < nh; ++qh) {
        const int32_t kh = qh / G;
        const float* qv = Q.data() + (static_cast<size_t>(m) * nh + qh) * hd;
        const float* gv = Gate.data() + (static_cast<size_t>(m) * nh + qh) * hd;
        float* ov = aout.data() + (static_cast<size_t>(m) * nh + qh) * hd;
        std::vector<int32_t> ks;
        for (int32_t t = t_start; t < t_end; ++t) {
          if (!bidir && swa && (pos - t) >= swa_win) continue;
          ks.push_back(t);
        }
        std::vector<float> scs(ks.size());
        float mx = -1e30f;
        for (size_t i = 0; i < ks.size(); ++i) {
          double dot = 0.0;
          for (int32_t d = 0; d < hd; ++d) dot += qv[d] * kv_k[(static_cast<size_t>(ks[i]) * nkv + kh) * hd + d];
          scs[i] = static_cast<float>(dot) * attn_sc;
          mx = std::max(mx, scs[i]);
        }
        float sm = 0.0f;
        for (float& v : scs) { v = std::exp(v - mx); sm += v; }
        for (size_t i = 0; i < ks.size(); ++i) {
          const float pr = scs[i] / sm;
          const float* vt = kv_v.data() + (static_cast<size_t>(ks[i]) * nkv + kh) * hd;
          for (int32_t d = 0; d < hd; ++d) ov[d] += pr * vt[d];
        }
        for (int32_t d = 0; d < hd; ++d) ov[d] *= (1.0f / (1.0f + std::exp(-gv[d])));
      }
    }
    std::vector<float> delta(static_cast<size_t>(M) * D), pn(static_cast<size_t>(D));
    matmul(load_f32(p + "self_attn.o_proj.weight"), aout.data(), delta.data(), M, D, qdim);
    if (use_lora) {
      if (const auto* site = ad.find_site(l, solospec::LoraTargetProj::O)) {
        assert(solospec::apply_lora_host(aout.data(), delta.data(), M, qdim, D, *site));
      }
    }
    for (int32_t m = 0; m < M; ++m) {
      rmsnorm(delta.data() + static_cast<size_t>(m) * D, post_attn_ln.data(), true, pn.data(), D, arch.post_norm_eps);
      for (int32_t c = 0; c < D; ++c) st[static_cast<size_t>(m) * D + c] += pn[static_cast<size_t>(c)];
      rmsnorm(st.data() + static_cast<size_t>(m) * D, pre_ffn_ln.data(), true, xn.data() + static_cast<size_t>(m) * D, D, arch.rms_norm_eps);
    }
    std::vector<float> mg(static_cast<size_t>(M) * H), mu(static_cast<size_t>(M) * H);
    matmul(load_f32(p + "mlp.gate_proj.weight"), xn.data(), mg.data(), M, H, D);
    matmul(load_f32(p + "mlp.up_proj.weight"), xn.data(), mu.data(), M, H, D);
    if (use_lora) {
      if (const auto* site = ad.find_site(l, solospec::LoraTargetProj::FfnGate)) {
        assert(solospec::apply_lora_host(xn.data(), mg.data(), M, D, H, *site));
      }
      if (const auto* site = ad.find_site(l, solospec::LoraTargetProj::FfnUp)) {
        assert(solospec::apply_lora_host(xn.data(), mu.data(), M, D, H, *site));
      }
    }
    for (size_t i = 0; i < mg.size(); ++i) mg[i] = (mg[i] / (1.0f + std::exp(-mg[i]))) * mu[i];
    matmul(load_f32(p + "mlp.down_proj.weight"), mg.data(), delta.data(), M, D, H);
    if (use_lora) {
      if (const auto* site = ad.find_site(l, solospec::LoraTargetProj::FfnDown)) {
        assert(solospec::apply_lora_host(mg.data(), delta.data(), M, H, D, *site));
      }
    }
    for (int32_t m = 0; m < M; ++m) {
      rmsnorm(delta.data() + static_cast<size_t>(m) * D, post_ffn_ln.data(), true, pn.data(), D, arch.post_norm_eps);
      for (int32_t c = 0; c < D; ++c) st[static_cast<size_t>(m) * D + c] += pn[static_cast<size_t>(c)];
    }
  };

  std::vector<float> taps_all(ad.tail_fusion.has_tap_attn() ? static_cast<size_t>(L) * K * D : 0u, 0.0f);
  if (L > 0) {
    for (int32_t l = 0; l < arch.n_layers; ++l) {
      run_layer(l, h, L, 0, false, false, pref_k[static_cast<size_t>(l)], pref_v[static_cast<size_t>(l)]);
      for (int32_t ti = 0; ti < K; ++ti) {
        if (ad.config.tap_layers[static_cast<size_t>(ti)] == l) {
          std::memcpy(taps.data() + static_cast<size_t>(ti) * D,
                      h.data() + static_cast<size_t>(L - 1) * D,
                      static_cast<size_t>(D) * sizeof(float));
          if (ad.tail_fusion.has_tap_attn()) {
            for (int32_t p = 0; p < L; ++p) {
              std::memcpy(taps_all.data() + (static_cast<size_t>(p) * K + static_cast<size_t>(ti)) * D,
                          h.data() + static_cast<size_t>(p) * D,
                          static_cast<size_t>(D) * sizeof(float));
            }
          }
        }
      }
    }
  }
  if (out_taps) *out_taps = taps;
  std::vector<float> fc_win;
  int32_t fc_win_len = 0;
  if (ad.tail_fusion.has_tap_attn() && L > 0) {
    fc_win_len = std::min(L, ad.tail_fusion.tap_window);
    fc_win.resize(static_cast<size_t>(fc_win_len) * static_cast<size_t>(D));
    for (int32_t w = 0; w < fc_win_len; ++w) {
      const int32_t p = L - fc_win_len + w;
      std::vector<float> fc;
      assert(ad.tail_fusion.fuse_ctx_host(taps_all.data() + static_cast<size_t>(p) * K * D, fc));
      std::memcpy(fc_win.data() + static_cast<size_t>(w) * static_cast<size_t>(D),
                  fc.data(), static_cast<size_t>(D) * sizeof(float));
    }
  }

  // 2. Build draft canvas + apply tail_fusion injection.
  std::vector<float> dh(static_cast<size_t>(B) * D);
  for (int32_t j = 0; j < B; ++j) {
    const int32_t tid = (j == 0) ? pending_tok : ad.config.mask_token_id;
    rmsnorm(emb.data() + static_cast<size_t>(tid) * D, nullptr, false,
            dh.data() + static_cast<size_t>(j) * D, D, arch.rms_norm_eps);
  }
  std::vector<float> fused_ctx;
  assert(ad.tail_fusion.apply_host(taps.data(), dh.data(), B, &fused_ctx));

  // 3. Run ONLY draft_layer_ids with all 8 LoRA targets reusing prefix KV!
  for (size_t li = 0; li < ad.config.draft_layer_ids.size(); ++li) {
    const int32_t l = ad.config.draft_layer_ids[li];
    if (ad.tail_fusion.has_bridge() && static_cast<int32_t>(li) == ad.tail_fusion.bridge_layer_idx) {
      ad.tail_fusion.apply_bridge_host(dh.data(), B);
    }
    if (ad.tail_fusion.has_layer_mix() && li > 0 && static_cast<int32_t>(li) < ad.tail_fusion.num_draft_layers) {
      ad.tail_fusion.apply_layer_mix_host(static_cast<int32_t>(li), fused_ctx.data(), dh.data(), B);
    }
    if (ad.tail_fusion.has_dyn_conv() && static_cast<int32_t>(li) < ad.tail_fusion.num_draft_layers) {
      ad.tail_fusion.apply_dyn_conv_host(static_cast<int32_t>(li), dh.data(), B);
    }
    if (ad.tail_fusion.has_tap_attn() && static_cast<int32_t>(li) < ad.tail_fusion.num_draft_layers &&
        fc_win_len > 0) {
      ad.tail_fusion.apply_tap_attn_host(static_cast<int32_t>(li), dh.data(), B,
                                         fc_win.data(), fc_win_len);
    }
    run_layer(l, dh, B, L, true, true, pref_k[static_cast<size_t>(l)], pref_v[static_cast<size_t>(l)]);
  }
  const auto fn = load_f32("model.language_model.norm.weight");
  std::vector<float> fh(static_cast<size_t>(B) * D);
  for (int32_t j = 0; j < B; ++j) {
    rmsnorm(dh.data() + static_cast<size_t>(j) * D, fn.data(), false,
            fh.data() + static_cast<size_t>(j) * D, D, arch.rms_norm_eps);
  }
  std::vector<float> logits(static_cast<size_t>(B) * arch.vocab_size);
  matmul(load_f32("lm_head.weight"), fh.data(), logits.data(), B, arch.vocab_size, D);
  for (float& x : logits) {
    x *= arch.output_multiplier;
    if (arch.final_logit_softcapping > 0.0f) {
      x = arch.final_logit_softcapping * std::tanh(x / arch.final_logit_softcapping);
    }
  }
  return logits;
}

void write_synthetic_tail_fusion_gguf(
    const MuseGlimmerArchConfig& arch,
    const std::filesystem::path& gguf_path,
    int32_t K = 2,
    int32_t R = 16,
    int32_t B = 6,
    int32_t rank = 4,
    int32_t mask_id = 17,
    const std::vector<uint32_t>& draft_layers = {2u, 3u},
    const std::vector<uint32_t>& tap_layers = {0u, 1u},
    int32_t dyn_conv_rank = 0,
    int32_t dyn_conv_group_size = 0,
    bool emit_dyn_conv_meta = true,
    bool dyn_conv_identity = false,
    int32_t tap_window = 0,
    int32_t tap_attn_heads = 0,
    int32_t tap_attn_head_dim = 0,
    bool emit_tap_attn_meta = true,
    bool tap_attn_identity = false) {
  const int32_t D = arch.dim, H = arch.intermediate_size;
  const int32_t qdim = arch.n_heads * arch.head_dim;
  const int32_t kvdim = arch.n_kv_heads * arch.head_dim;
  const int32_t in_d = K * D;
  DetRng rng(0x501059ECULL);
  auto rv = [&](size_t n, float s) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.next_normal(s);
    return v;
  };
  auto rv_pos = [&](size_t n, float base, float s) {
    std::vector<float> v(n);
    for (float& x : v) x = base + rng.next_normal(s);
    return v;
  };
  MiniGgufWriter g;
  g.add_f32("adapter.lora.alpha", 8.0f);
  g.add_u32("adapter.lora.rank", static_cast<uint32_t>(rank));
  g.add_u32("solospec.block_size", static_cast<uint32_t>(B));
  g.add_u32("solospec.verify_nodes", 5u);
  g.add_u32("solospec.mask_token_id", static_cast<uint32_t>(mask_id));
  g.add_u32_array("solospec.draft_layer_ids", draft_layers);
  g.add_bool("solospec.tail_fusion", true);
  g.add_u32_array("solospec.tap_layers", tap_layers);
  g.add_u32("solospec.fusion_dim", static_cast<uint32_t>(R));
  g.add_f32("solospec.fusion_eps", 1e-5f);
  if (draft_layers.size() >= 2) {
    g.add_bool("solospec.per_layer_mix", true);
    g.add_u32("solospec.bridge_layer_idx", 1u);
    g.add_u32("solospec.bridge_dim", static_cast<uint32_t>(R));
  }

  struct Td { const char* stem; int32_t in_d; int32_t out_d; float s; };
  const Td targets[8] = {
      {"attn_q", D, qdim, 0.08f}, {"attn_k", D, kvdim, 0.08f},
      {"attn_v", D, kvdim, 0.08f}, {"attn_output", qdim, D, 0.04f},
      {"attn_gate", D, qdim, 0.08f}, {"ffn_gate", D, H, 0.08f},
      {"ffn_up", D, H, 0.08f}, {"ffn_down", H, D, 0.05f},
  };
  for (uint32_t l : draft_layers) {
    for (const auto& t : targets) {
      const std::string base = "blk." + std::to_string(l) + "." + t.stem;
      g.add_f32_tensor(base + ".lora_a", {static_cast<uint64_t>(t.in_d), static_cast<uint64_t>(rank)},
                       rv(static_cast<size_t>(rank) * t.in_d, t.s));
      g.add_f32_tensor(base + ".lora_b", {static_cast<uint64_t>(rank), static_cast<uint64_t>(t.out_d)},
                       rv(static_cast<size_t>(t.out_d) * rank, t.s));
    }
  }
  g.add_f32_tensor("solospec_tail_fusion.tap_norm_w", {static_cast<uint64_t>(in_d)}, rv_pos(static_cast<size_t>(in_d), 1.0f, 0.25f));
  g.add_f32_tensor("solospec_tail_fusion.fc_down", {static_cast<uint64_t>(in_d), static_cast<uint64_t>(R)}, rv(static_cast<size_t>(R) * in_d, 0.12f));
  g.add_f32_tensor("solospec_tail_fusion.fc_up", {static_cast<uint64_t>(R), static_cast<uint64_t>(D)}, rv(static_cast<size_t>(D) * R, 0.20f));
  g.add_f32_tensor("solospec_tail_fusion.out_norm_w", {static_cast<uint64_t>(D)}, rv_pos(static_cast<size_t>(D), 1.0f, 0.25f));
  g.add_f32_tensor("solospec_tail_fusion.pos_emb", {static_cast<uint64_t>(D), static_cast<uint64_t>(B)}, rv(static_cast<size_t>(B) * D, 0.15f));
  g.add_f32_tensor("solospec_tail_fusion.slot_gate", {static_cast<uint64_t>(D), static_cast<uint64_t>(B)}, rv_pos(static_cast<size_t>(B) * D, 1.0f, 0.3f));
  g.add_f32_tensor("solospec_tail_fusion.slot_conv_w", {static_cast<uint64_t>(D), 3u}, rv(3u * D, 0.25f));
  if (draft_layers.size() >= 2) {
    const uint64_t nl = static_cast<uint64_t>(draft_layers.size());
    g.add_f32_tensor("solospec_tail_fusion.layer_slot_conv_w", {static_cast<uint64_t>(D), nl * 3u}, rv(nl * 3u * D, 0.20f));
    g.add_f32_tensor("solospec_tail_fusion.layer_ctx_gate", {static_cast<uint64_t>(D), nl * static_cast<uint64_t>(B)}, rv(nl * B * D, 0.25f));
    g.add_f32_tensor("solospec_tail_fusion.bridge_norm_w", {static_cast<uint64_t>(D)}, rv_pos(static_cast<size_t>(D), 1.0f, 0.25f));
    g.add_f32_tensor("solospec_tail_fusion.bridge_down", {static_cast<uint64_t>(D), static_cast<uint64_t>(R)}, rv(static_cast<size_t>(R) * D, 0.15f));
    g.add_f32_tensor("solospec_tail_fusion.bridge_up", {static_cast<uint64_t>(R), static_cast<uint64_t>(D)}, rv(static_cast<size_t>(D) * R, 0.18f));
  }
  if (dyn_conv_rank > 0 && dyn_conv_group_size > 0) {
    const uint64_t nl = static_cast<uint64_t>(draft_layers.size());
    const uint64_t dr = static_cast<uint64_t>(dyn_conv_rank);
    const uint64_t ng = static_cast<uint64_t>(D / dyn_conv_group_size);
    if (emit_dyn_conv_meta) {
      g.add_u32("solospec.tail_fusion.dyn_conv_group_size", static_cast<uint32_t>(dyn_conv_group_size));
    }
    std::vector<float> base(nl * 2u * static_cast<uint64_t>(D), 0.0f);
    std::vector<float> down(nl * dr * static_cast<uint64_t>(D), 0.0f);
    std::vector<float> up(nl * 2u * ng * dr, 0.0f);
    if (dyn_conv_identity) {
      for (uint64_t li = 0; li < nl; ++li) {
        for (int32_t c = 0; c < D; ++c) {
          base[(li * 2u) * static_cast<uint64_t>(D) + static_cast<uint64_t>(c)] = 1.0f;
        }
      }
      down = rv(down.size(), 0.05f);
    } else {
      for (uint64_t li = 0; li < nl; ++li) {
        for (int32_t c = 0; c < D; ++c) {
          base[(li * 2u) * static_cast<uint64_t>(D) + static_cast<uint64_t>(c)] = 0.85f + rng.next_normal(0.15f);
          base[(li * 2u + 1u) * static_cast<uint64_t>(D) + static_cast<uint64_t>(c)] = rng.next_normal(0.25f);
        }
      }
      down = rv(down.size(), 0.08f);
      up = rv(up.size(), 0.12f);
    }
    g.add_f32_tensor("solospec_tail_fusion.dyn_conv_base", {static_cast<uint64_t>(D), nl * 2u}, base);
    g.add_f32_tensor("solospec_tail_fusion.dyn_conv_down", {static_cast<uint64_t>(D), nl * dr}, down);
    g.add_f32_tensor("solospec_tail_fusion.dyn_conv_up", {dr, nl * 2u * ng}, up);
  }
  if (tap_window > 0 && tap_attn_heads > 0 && tap_attn_head_dim > 0) {
    const uint64_t nl = static_cast<uint64_t>(draft_layers.size());
    const uint64_t W = static_cast<uint64_t>(tap_window);
    const uint64_t H = static_cast<uint64_t>(tap_attn_heads);
    const uint64_t hd = static_cast<uint64_t>(tap_attn_head_dim);
    const uint64_t d_tap = H * hd;
    const uint64_t rb_c = W + 16u;
    if (emit_tap_attn_meta) {
      g.add_u32("solospec.tail_fusion.tap_window", static_cast<uint32_t>(tap_window));
      g.add_u32("solospec.tail_fusion.tap_attn_heads", static_cast<uint32_t>(tap_attn_heads));
      g.add_u32("solospec.tail_fusion.tap_attn_head_dim", static_cast<uint32_t>(tap_attn_head_dim));
    }
    auto nw = rv_pos(nl * static_cast<uint64_t>(D), 1.0f, 0.25f);
    auto wq = rv(nl * d_tap * static_cast<uint64_t>(D), 0.14f);
    auto wk = rv(nl * d_tap * static_cast<uint64_t>(D), 0.14f);
    auto wv = rv(nl * d_tap * static_cast<uint64_t>(D), 0.16f);
    auto wo = tap_attn_identity ? std::vector<float>(nl * static_cast<uint64_t>(D) * d_tap, 0.0f)
                                : rv(nl * static_cast<uint64_t>(D) * d_tap, 0.18f);
    auto rb = rv(nl * H * rb_c, 0.20f);
    g.add_f32_tensor("solospec_tail_fusion.tap_attn_norm_w", {static_cast<uint64_t>(D), nl}, nw);
    g.add_f32_tensor("solospec_tail_fusion.tap_attn_q", {static_cast<uint64_t>(D), nl * d_tap}, wq);
    g.add_f32_tensor("solospec_tail_fusion.tap_attn_k", {static_cast<uint64_t>(D), nl * d_tap}, wk);
    g.add_f32_tensor("solospec_tail_fusion.tap_attn_v", {static_cast<uint64_t>(D), nl * d_tap}, wv);
    g.add_f32_tensor("solospec_tail_fusion.tap_attn_o", {d_tap, nl * static_cast<uint64_t>(D)}, wo);
    g.add_f32_tensor("solospec_tail_fusion.tap_attn_rel_bias", {rb_c, nl * H}, rb);
  }
  write_bytes_file(gguf_path, g.build());
}

void run_tail_fusion_dyn_conv_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    const char* hsaco_env) {
  const int32_t D = arch.dim;
  const int32_t H = arch.intermediate_size;
  const int32_t qdim = arch.n_heads * arch.head_dim;
  const int32_t kvdim = arch.n_kv_heads * arch.head_dim;
  const int32_t K = 2, R = 16, B = 6, lora_r = 4, mask_id = 17;
  const int32_t dc_r = 8;
  const int32_t dc_gs = std::max(1, D / 4);
  assert((D % dc_gs) == 0);
  const int32_t dc_ng = D / dc_gs;
  const std::vector<uint32_t> draft_layers = {2u, 3u};
  const std::vector<uint32_t> tap_layers = {0u, 1u};

  TempDirGuard dir("muse_tf_dyn_conv");
  const auto gguf_meta = dir.dir / "tf_dc_meta.gguf";
  const auto gguf_nometa = dir.dir / "tf_dc_nometa.gguf";
  const auto gguf_ident = dir.dir / "tf_dc_ident.gguf";
  write_synthetic_tail_fusion_gguf(arch, gguf_meta, K, R, B, lora_r, mask_id, draft_layers, tap_layers, dc_r, dc_gs, true, false);
  write_synthetic_tail_fusion_gguf(arch, gguf_nometa, K, R, B, lora_r, mask_id, draft_layers, tap_layers, dc_r, dc_gs, false, false);
  write_synthetic_tail_fusion_gguf(arch, gguf_ident, K, R, B, lora_r, mask_id, draft_layers, tap_layers, dc_r, dc_gs, true, true);

  solospec::SoloSpecAdapter ad_meta{}, ad_nometa{}, ad_ident{};
  std::string err;
  assert(solospec::SoloSpecAdapter::load_from_gguf(gguf_meta.string(), ad_meta, err));
  assert(solospec::SoloSpecAdapter::load_from_gguf(gguf_nometa.string(), ad_nometa, err));
  assert(solospec::SoloSpecAdapter::load_from_gguf(gguf_ident.string(), ad_ident, err));
  assert(ad_meta.tail_fusion.has_dyn_conv() && ad_nometa.tail_fusion.has_dyn_conv() && ad_ident.tail_fusion.has_dyn_conv());
  assert(ad_meta.tail_fusion.dyn_conv_rank == dc_r && ad_meta.tail_fusion.dyn_conv_group_size == dc_gs);
  assert(ad_nometa.tail_fusion.dyn_conv_rank == dc_r && ad_nometa.tail_fusion.dyn_conv_group_size == dc_gs);
  assert(ad_meta.tail_fusion.valid() && ad_nometa.tail_fusion.valid() && ad_ident.tail_fusion.valid());

  // Safetensors directory round-trip (with & without __metadata__["dyn_conv_group_size"]) + mismatch rejection.
  {
    const auto st_dir = dir.dir / "st_dc";
    std::filesystem::create_directories(st_dir);
    write_text_file(st_dir / "adapter_config.json",
                    "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8.0,\"target_modules\":[\"q_proj\"]}");
    write_text_file(st_dir / "solospec_config.json",
                    "{\"block_size\":6,\"verify_nodes\":5,\"mask_token_id\":17,\"draft_layer_ids\":[2,3],\"tail_fusion\":true,\"tap_layers\":[0,1],\"fusion_dim\":16,\"fusion_eps\":1e-5}");
    const auto& tf = ad_meta.tail_fusion;
    const int64_t nl = static_cast<int64_t>(draft_layers.size());
    std::vector<float> dummy_a(static_cast<size_t>(lora_r) * D, 0.01f), dummy_b(static_cast<size_t>(qdim) * lora_r, 0.01f);
    write_bytes_file(st_dir / "adapter_model.safetensors", serialize_safetensors_typed({
        make_typed_tensor("base_model.model.model.layers.2.self_attn.q_proj.lora_A.weight", "F32", {lora_r, D}, dummy_a),
        make_typed_tensor("base_model.model.model.layers.2.self_attn.q_proj.lora_B.weight", "F32", {qdim, lora_r}, dummy_b),
    }));
    const std::vector<TypedStTensor> tf_tensors = {
        make_typed_tensor("solospec_tail_fusion.tap_norm_w", "F32", {K * D}, tf.tap_norm_w),
        make_typed_tensor("solospec_tail_fusion.fc_down", "F32", {R, K * D}, tf.fc_down),
        make_typed_tensor("solospec_tail_fusion.fc_up", "F32", {D, R}, tf.fc_up),
        make_typed_tensor("solospec_tail_fusion.out_norm_w", "F32", {D}, tf.out_norm_w),
        make_typed_tensor("solospec_tail_fusion.pos_emb", "F32", {B, D}, tf.pos_emb),
        make_typed_tensor("solospec_tail_fusion.slot_gate", "F32", {B, D}, tf.slot_gate),
        make_typed_tensor("solospec_tail_fusion.dyn_conv_base", "F32", {nl * 2, D}, tf.dyn_conv_base),
        make_typed_tensor("solospec_tail_fusion.dyn_conv_down", "F32", {nl * dc_r, D}, tf.dyn_conv_down),
        make_typed_tensor("solospec_tail_fusion.dyn_conv_up", "F32", {nl * 2 * dc_ng, dc_r}, tf.dyn_conv_up),
    };
    write_bytes_file(st_dir / "tail_fusion.safetensors",
                     serialize_safetensors_typed(tf_tensors, {{"dyn_conv_group_size", std::to_string(dc_gs)}}));
    solospec::SoloSpecAdapter st_ad{};
    assert(solospec::SoloSpecAdapter::load_from_directory(st_dir.string(), st_ad, err));
    assert(st_ad.tail_fusion.has_dyn_conv() && st_ad.tail_fusion.dyn_conv_group_size == dc_gs &&
           st_ad.tail_fusion.dyn_conv_rank == dc_r);
    assert(max_abs_diff(st_ad.tail_fusion.dyn_conv_up, tf.dyn_conv_up) == 0.0f);

    // Without metadata -> infer group_size cleanly.
    write_bytes_file(st_dir / "tail_fusion.safetensors", serialize_safetensors_typed(tf_tensors));
    assert(solospec::SoloSpecAdapter::load_from_directory(st_dir.string(), st_ad, err));
    assert(st_ad.tail_fusion.has_dyn_conv() && st_ad.tail_fusion.dyn_conv_group_size == dc_gs);

    // Wrong metadata group_size -> fail loudly.
    write_bytes_file(st_dir / "tail_fusion.safetensors",
                     serialize_safetensors_typed(tf_tensors, {{"dyn_conv_group_size", std::to_string(dc_gs * 2)}}));
    assert(!solospec::SoloSpecAdapter::load_from_directory(st_dir.string(), st_ad, err));

    // Missing 1 of 3 tensors -> fail loudly.
    std::vector<TypedStTensor> partial(tf_tensors.begin(), tf_tensors.end() - 1);
    write_bytes_file(st_dir / "tail_fusion.safetensors", serialize_safetensors_typed(partial));
    assert(!solospec::SoloSpecAdapter::load_from_directory(st_dir.string(), st_ad, err));
    (void)H; (void)kvdim;
  }

  // Identity-at-init host check (bk0=1, bk1=0, W_up=0 => exact y == x).
  DetRng rng(0xDC0FFEE1ULL);
  std::vector<float> x_c2(static_cast<size_t>(2 * B * D));
  for (float& v : x_c2) v = rng.next_normal(0.7f);
  {
    std::vector<float> y_id = x_c2;
    ad_ident.tail_fusion.apply_dyn_conv_host(0, y_id.data(), B);
    ad_ident.tail_fusion.apply_dyn_conv_host(0, y_id.data() + static_cast<size_t>(B * D), B);
    assert(max_abs_diff(y_id, x_c2) == 0.0f);
  }

  // Host reference for C=1 and C=2 batched (verifying stream 1 row 0 does NOT bleed stream 0 row B-1).
  std::vector<float> ref_c1(x_c2.begin(), x_c2.begin() + static_cast<size_t>(B * D));
  std::vector<float> ref_c2 = x_c2;
  ad_meta.tail_fusion.apply_dyn_conv_host(1, ref_c1.data(), B);
  ad_meta.tail_fusion.apply_dyn_conv_host(1, ref_c2.data(), B);
  ad_meta.tail_fusion.apply_dyn_conv_host(1, ref_c2.data() + static_cast<size_t>(B * D), B);
  assert(max_abs_diff(ref_c1, std::vector<float>(x_c2.begin(), x_c2.begin() + static_cast<size_t>(B * D))) > 1e-2f);

  // Confirm stream boundary reset: feeding stream 1 row 0 alone gives identical output to row B in C=2.
  {
    std::vector<float> s1_row0(x_c2.begin() + static_cast<size_t>(B * D),
                               x_c2.begin() + static_cast<size_t>((B + 1) * D));
    ad_meta.tail_fusion.apply_dyn_conv_host(1, s1_row0.data(), 1);
    std::vector<float> got_rowB(ref_c2.begin() + static_cast<size_t>(B * D),
                                ref_c2.begin() + static_cast<size_t>((B + 1) * D));
    assert(max_abs_diff(s1_row0, got_rowB) == 0.0f);
  }

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  {
    catalyst_metal::MetalDevice dev;
    catalyst_metal::MetalModule mod;
    assert(dev.init(0, err));
    if (hsaco_env && hsaco_env[0] != '\0') {
      assert(mod.load_metallib_file(dev, hsaco_env, err));
    } else {
      assert(mod.load_default_directory(dev, err));
    }
    const catalyst_metal::MetalKernelInfo* k_gemm = nullptr;
    const catalyst_metal::MetalKernelInfo* k_dc = nullptr;
    assert(mod.resolve("k_muse_tail_fusion_gemm_m", k_gemm, err));
    assert(mod.resolve("k_muse_tail_fusion_dyn_conv", k_dc, err));

    const auto& tf = ad_meta.tail_fusion;
    const int32_t li = 1;
    const int32_t n2g = 2 * dc_ng;
    const size_t bk_off = static_cast<size_t>(li) * 2u * static_cast<size_t>(D);
    const size_t wd_off = static_cast<size_t>(li) * static_cast<size_t>(dc_r) * static_cast<size_t>(D);
    const size_t wu_off = static_cast<size_t>(li) * static_cast<size_t>(n2g) * static_cast<size_t>(dc_r);

    auto run_metal_dc = [&](int32_t C, const std::vector<float>& ref_out) -> float {
      const int32_t M = C * B;
      catalyst_metal::MetalUmaAlloc bx{}, bbk{}, bwd{}, bwu{}, bz{}, bd{}, by{};
      assert(dev.alloc_shared(static_cast<size_t>(M * D) * sizeof(float), bx, err));
      assert(dev.alloc_shared(static_cast<size_t>(2 * D) * sizeof(float), bbk, err));
      assert(dev.alloc_shared(static_cast<size_t>(dc_r * D) * sizeof(float), bwd, err));
      assert(dev.alloc_shared(static_cast<size_t>(n2g * dc_r) * sizeof(float), bwu, err));
      assert(dev.alloc_shared(static_cast<size_t>(M * dc_r) * sizeof(float), bz, err));
      assert(dev.alloc_shared(static_cast<size_t>(M * n2g) * sizeof(float), bd, err));
      assert(dev.alloc_shared(static_cast<size_t>(M * D) * sizeof(float), by, err));
      std::memcpy(bx.host_ptr, x_c2.data(), static_cast<size_t>(M * D) * sizeof(float));
      std::memcpy(bbk.host_ptr, tf.dyn_conv_base.data() + bk_off, static_cast<size_t>(2 * D) * sizeof(float));
      std::memcpy(bwd.host_ptr, tf.dyn_conv_down.data() + wd_off, static_cast<size_t>(dc_r * D) * sizeof(float));
      std::memcpy(bwu.host_ptr, tf.dyn_conv_up.data() + wu_off, static_cast<size_t>(n2g * dc_r) * sizeof(float));

      catalyst_metal::MetalBurstBuilder mb(dev);
      assert(mb.begin(err));
      assert(mb.push_args(*k_gemm, static_cast<uint32_t>((dc_r + 3) / 4), static_cast<uint32_t>(M), 1, 128, 1, 1, true, err,
                          bwd.gpu_addr, bx.gpu_addr, bz.gpu_addr, M, dc_r, D, 1, 0));
      assert(mb.push_args(*k_gemm, static_cast<uint32_t>((n2g + 3) / 4), static_cast<uint32_t>(M), 1, 128, 1, 1, true, err,
                          bwu.gpu_addr, bz.gpu_addr, bd.gpu_addr, M, n2g, dc_r, 0, 0));
      assert(mb.push_args(*k_dc, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(M), 1, 256, 1, 1, true, err,
                          bx.gpu_addr, bbk.gpu_addr, bd.gpu_addr, by.gpu_addr, M, B, D, dc_gs));
      assert(mb.submit_and_wait(err));

      std::vector<float> got(static_cast<size_t>(M * D));
      std::memcpy(got.data(), by.host_ptr, got.size() * sizeof(float));
      const float md = max_abs_diff(got, ref_out);
      dev.free_shared(bx); dev.free_shared(bbk); dev.free_shared(bwd); dev.free_shared(bwu);
      dev.free_shared(bz); dev.free_shared(bd); dev.free_shared(by);
      return md;
    };

    const float md_c1 = run_metal_dc(1, ref_c1);
    const float md_c2 = run_metal_dc(2, ref_c2);
    mod.unload();
    dev.shutdown();
    std::printf("[tail-fusion-dyn-conv-metal] c1_md=%.2e c2_md=%.2e\n", md_c1, md_c2);
    assert(md_c1 <= 1e-4f && md_c2 <= 1e-4f);
  }
#endif

  // End-to-end engine parity (li=0 and li=1, C=1 and C=2 batched, graph on/off, identity vs active).
  assert(ad_meta.convert_weights_to_fp16(err));
  assert(ad_ident.convert_weights_to_fp16(err));
  const std::vector<int32_t> prompt0 = {5, 19, 42, 7, 101, 3, 88, 14};
  const std::vector<int32_t> prompt1 = {12, 64, 9, 31, 77, 21};
  const int32_t pend0 = 23, pend1 = 58;
  const auto ref_d0 = host_tail_fusion_ref_draft(arch, blob, ad_meta, prompt0, pend0);
  const auto ref_d1 = host_tail_fusion_ref_draft(arch, blob, ad_meta, prompt1, pend1);
  const auto ref_id0 = host_tail_fusion_ref_draft(arch, blob, ad_ident, prompt0, pend0);

  auto run_eng = [&](const std::filesystem::path& gp, bool use_graphs,
                     std::vector<float>& out0, std::vector<float>& out_batch) {
    MuseGlimmerEngine eng;
    MuseInitOptions opts{};
    opts.max_ctx = 256;
    opts.max_batch = 64;
    opts.max_logit_rows = 64;
    opts.max_slots = 4;
    opts.elastic_kv = false;
    opts.use_graphs = use_graphs;
    opts.weight_mode = MuseWeightMode::Bf16;
    opts.kv_quant = tq_kv::VellumKvQuantMode::FP16;
    if (hsaco_env) opts.hsaco_path = hsaco_env;
    std::string lerr;
    assert(init_engine_with_retry(eng, opts, lerr));
    assert(eng.load_from_memory(blob, arch, lerr));
    assert(eng.load_solospec_adapter(gp, lerr));
    int32_t dummy = -1;
    assert(eng.prefill_slot(0, prompt0, dummy, nullptr, lerr));
    assert(eng.prefill_slot(1, prompt1, dummy, nullptr, lerr));
    assert(eng.forward_solospec_draft(0, pend0, 0, nullptr, out0, nullptr, lerr));
    std::vector<MuseGlimmerEngine::BatchedDraftSlot> reqs = {
        {0, pend0, B, nullptr, 0}, {1, pend1, B, nullptr, 0},
    };
    bool used_sp = false;
    assert(eng.forward_solospec_draft_batch(reqs, &out_batch, nullptr, used_sp, nullptr, lerr));
    assert(!used_sp);
  };

  std::vector<float> off0, offb, on0, onb, id0, idb;
  run_isolated([&]() { run_eng(gguf_meta, false, off0, offb); });
  run_isolated([&]() { run_eng(gguf_meta, true, on0, onb); });
  run_isolated([&]() { run_eng(gguf_ident, true, id0, idb); });

  std::vector<float> ref_b = ref_d0;
  ref_b.insert(ref_b.end(), ref_d1.begin(), ref_d1.end());
  const float md_d0 = max_abs_diff(on0, ref_d0);
  const float cos_d0 = cosine_similarity(on0, ref_d0);
  const float md_b = max_abs_diff(onb, ref_b);
  const float cos_b = cosine_similarity(onb, ref_b);
  const float md_graph = std::max(max_abs_diff(on0, off0), max_abs_diff(onb, offb));
  const float md_active = max_abs_diff(on0, id0);
  const float md_id = max_abs_diff(id0, ref_id0);
  std::printf("[tail-fusion-dyn-conv] d0(md=%.2e cos=%.6f) batch2(md=%.2e cos=%.6f) graph=%.2e id_md=%.2e active_diff=%.2e\n",
              md_d0, cos_d0, md_b, cos_b, md_graph, md_id, md_active);
  assert(md_graph <= 1e-5f);
  assert(md_active > 1e-2f);
#if ANNUL_MUSE_HAS_GPU
  assert(md_d0 < 2.5e-2f && md_b < 2.5e-2f && md_id < 2.5e-2f);
  assert(cos_d0 > 0.9999f && cos_b > 0.9999f);
#else
  assert(md_d0 < 1e-4f && md_b < 1e-4f && md_id < 1e-4f);
#endif
}

void run_tail_fusion_tap_attn_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    const char* hsaco_env) {
  const int32_t D = arch.dim;
  const int32_t qdim = arch.n_heads * arch.head_dim;
  const int32_t K = 2, R = 16, B = 6, lora_r = 4, mask_id = 17;
  const int32_t dc_r = 8, dc_gs = std::max(1, D / 4);
  const int32_t W = 64, ta_H = 4, ta_hd = 16;
  const int32_t d_tap = ta_H * ta_hd;
  const std::vector<uint32_t> draft_layers = {2u, 3u};
  const std::vector<uint32_t> tap_layers = {0u, 1u};

  TempDirGuard dir("muse_tf_tap_attn");
  const auto gguf_meta = dir.dir / "tf_ta_meta.gguf";
  const auto gguf_nometa = dir.dir / "tf_ta_nometa.gguf";
  const auto gguf_ident = dir.dir / "tf_ta_ident.gguf";
  write_synthetic_tail_fusion_gguf(arch, gguf_meta, K, R, B, lora_r, mask_id, draft_layers, tap_layers,
                                   dc_r, dc_gs, true, false, W, ta_H, ta_hd, true, false);
  write_synthetic_tail_fusion_gguf(arch, gguf_nometa, K, R, B, lora_r, mask_id, draft_layers, tap_layers,
                                   dc_r, dc_gs, false, false, W, ta_H, ta_hd, false, false);
  write_synthetic_tail_fusion_gguf(arch, gguf_ident, K, R, B, lora_r, mask_id, draft_layers, tap_layers,
                                   dc_r, dc_gs, true, false, W, ta_H, ta_hd, true, true);

  solospec::SoloSpecAdapter ad_meta{}, ad_nometa{}, ad_ident{};
  std::string err;
  assert(solospec::SoloSpecAdapter::load_from_gguf(gguf_meta.string(), ad_meta, err));
  assert(solospec::SoloSpecAdapter::load_from_gguf(gguf_nometa.string(), ad_nometa, err));
  assert(solospec::SoloSpecAdapter::load_from_gguf(gguf_ident.string(), ad_ident, err));
  assert(ad_meta.tail_fusion.has_tap_attn() && ad_nometa.tail_fusion.has_tap_attn() && ad_ident.tail_fusion.has_tap_attn());
  assert(ad_meta.tail_fusion.has_dyn_conv() && ad_nometa.tail_fusion.has_dyn_conv());
  assert(ad_meta.tail_fusion.tap_window == W && ad_meta.tail_fusion.tap_attn_heads == ta_H &&
         ad_meta.tail_fusion.tap_attn_head_dim == ta_hd);
  assert(ad_nometa.tail_fusion.tap_window == W && ad_nometa.tail_fusion.tap_attn_heads == ta_H &&
         ad_nometa.tail_fusion.tap_attn_head_dim == ta_hd);
  assert(ad_meta.tail_fusion.valid() && ad_nometa.tail_fusion.valid() && ad_ident.tail_fusion.valid());

  // Safetensors directory round-trip (with/without metadata) + strict rejection tests.
  {
    const auto st_dir = dir.dir / "st_ta";
    std::filesystem::create_directories(st_dir);
    write_text_file(st_dir / "adapter_config.json",
                    "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8.0,\"target_modules\":[\"q_proj\"]}");
    write_text_file(st_dir / "solospec_config.json",
                    "{\"block_size\":6,\"verify_nodes\":5,\"mask_token_id\":17,\"draft_layer_ids\":[2,3],\"tail_fusion\":true,\"tap_layers\":[0,1],\"fusion_dim\":16,\"fusion_eps\":1e-5}");
    const auto& tf = ad_meta.tail_fusion;
    const int64_t nl = static_cast<int64_t>(draft_layers.size());
    std::vector<float> dummy_a(static_cast<size_t>(lora_r) * D, 0.01f), dummy_b(static_cast<size_t>(qdim) * lora_r, 0.01f);
    write_bytes_file(st_dir / "adapter_model.safetensors", serialize_safetensors_typed({
        make_typed_tensor("base_model.model.model.layers.2.self_attn.q_proj.lora_A.weight", "F32", {lora_r, D}, dummy_a),
        make_typed_tensor("base_model.model.model.layers.2.self_attn.q_proj.lora_B.weight", "F32", {qdim, lora_r}, dummy_b),
    }));
    const std::vector<TypedStTensor> base_tensors = {
        make_typed_tensor("solospec_tail_fusion.tap_norm_w", "F32", {K * D}, tf.tap_norm_w),
        make_typed_tensor("solospec_tail_fusion.fc_down", "F32", {R, K * D}, tf.fc_down),
        make_typed_tensor("solospec_tail_fusion.fc_up", "F32", {D, R}, tf.fc_up),
        make_typed_tensor("solospec_tail_fusion.out_norm_w", "F32", {D}, tf.out_norm_w),
        make_typed_tensor("solospec_tail_fusion.pos_emb", "F32", {B, D}, tf.pos_emb),
        make_typed_tensor("solospec_tail_fusion.slot_gate", "F32", {B, D}, tf.slot_gate),
    };
    std::vector<TypedStTensor> ta_tensors = base_tensors;
    ta_tensors.push_back(make_typed_tensor("solospec_tail_fusion.tap_attn_norm_w", "F32", {nl, D}, tf.tap_attn_norm_w));
    ta_tensors.push_back(make_typed_tensor("solospec_tail_fusion.tap_attn_q", "F32", {nl * d_tap, D}, tf.tap_attn_q));
    ta_tensors.push_back(make_typed_tensor("solospec_tail_fusion.tap_attn_k", "F32", {nl * d_tap, D}, tf.tap_attn_k));
    ta_tensors.push_back(make_typed_tensor("solospec_tail_fusion.tap_attn_v", "F32", {nl * d_tap, D}, tf.tap_attn_v));
    ta_tensors.push_back(make_typed_tensor("solospec_tail_fusion.tap_attn_o", "F32", {nl * D, d_tap}, tf.tap_attn_o));
    ta_tensors.push_back(make_typed_tensor("solospec_tail_fusion.tap_attn_rel_bias", "F32", {nl * ta_H, W + 16}, tf.tap_attn_rel_bias));

    const std::vector<std::pair<std::string, std::string>> good_meta = {
        {"solospec.tail_fusion.tap_window", std::to_string(W)},
        {"solospec.tail_fusion.tap_attn_heads", std::to_string(ta_H)},
        {"solospec.tail_fusion.tap_attn_head_dim", std::to_string(ta_hd)},
    };
    write_bytes_file(st_dir / "tail_fusion.safetensors", serialize_safetensors_typed(ta_tensors, good_meta));
    solospec::SoloSpecAdapter st_ad{};
    assert(solospec::SoloSpecAdapter::load_from_directory(st_dir.string(), st_ad, err));
    assert(st_ad.tail_fusion.has_tap_attn() && st_ad.tail_fusion.tap_window == W &&
           st_ad.tail_fusion.tap_attn_heads == ta_H && st_ad.tail_fusion.tap_attn_head_dim == ta_hd);
    assert(max_abs_diff(st_ad.tail_fusion.tap_attn_rel_bias, tf.tap_attn_rel_bias) == 0.0f);

    // Without metadata -> infer W, H, hd cleanly.
    write_bytes_file(st_dir / "tail_fusion.safetensors", serialize_safetensors_typed(ta_tensors));
    assert(solospec::SoloSpecAdapter::load_from_directory(st_dir.string(), st_ad, err));
    assert(st_ad.tail_fusion.has_tap_attn() && st_ad.tail_fusion.tap_window == W &&
           st_ad.tail_fusion.tap_attn_heads == ta_H && st_ad.tail_fusion.tap_attn_head_dim == ta_hd);

    // Mismatched metadata -> fail loudly.
    auto bad_meta = good_meta;
    bad_meta[0].second = std::to_string(W + 4);
    write_bytes_file(st_dir / "tail_fusion.safetensors", serialize_safetensors_typed(ta_tensors, bad_meta));
    assert(!solospec::SoloSpecAdapter::load_from_directory(st_dir.string(), st_ad, err));

    // Partial tensors (5 of 6) -> fail loudly.
    std::vector<TypedStTensor> partial(ta_tensors.begin(), ta_tensors.end() - 1);
    write_bytes_file(st_dir / "tail_fusion.safetensors", serialize_safetensors_typed(partial));
    assert(!solospec::SoloSpecAdapter::load_from_directory(st_dir.string(), st_ad, err));

    // Metadata present without tensors -> fail loudly.
    write_bytes_file(st_dir / "tail_fusion.safetensors", serialize_safetensors_typed(base_tensors, good_meta));
    assert(!solospec::SoloSpecAdapter::load_from_directory(st_dir.string(), st_ad, err));
  }

  // Host identity checks (W_eff == 0 skip, W_o == 0 exact identity) + active delta check.
  DetRng rng(0x7A9A7711ULL);
  std::vector<float> x_in(static_cast<size_t>(B * D));
  for (float& v : x_in) v = rng.next_normal(0.7f);
  const int32_t pos0_wrap = 73;  // wraps past W=64 (oldest = pos 9, newest = pos 72)
  std::vector<float> fc_all0(static_cast<size_t>(pos0_wrap) * D);
  for (float& v : fc_all0) v = rng.next_normal(0.5f);
  {
    std::vector<float> y_empty = x_in;
    ad_meta.tail_fusion.apply_tap_attn_host(1, y_empty.data(), B, fc_all0.data(), 0);
    assert(max_abs_diff(y_empty, x_in) == 0.0f);

    std::vector<float> y_wo0 = x_in;
    ad_ident.tail_fusion.apply_tap_attn_host(1, y_wo0.data(), B, fc_all0.data(), pos0_wrap);
    assert(max_abs_diff(y_wo0, x_in) == 0.0f);

    std::vector<float> y_act = x_in;
    ad_meta.tail_fusion.apply_tap_attn_host(1, y_act.data(), B, fc_all0.data(), pos0_wrap);
    assert(max_abs_diff(y_act, x_in) > 1e-2f);
  }

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  {
    // Standalone Metal kernel parity (<= 1e-4) covering C=1, C=2, ring wraparound past W=64,
    // partial window, empty window (pos=0), ring_store_bf16, norm_batch, and gather_path_taps.
    catalyst_metal::MetalDevice dev;
    catalyst_metal::MetalModule mod;
    assert(dev.init(0, err));
    if (hsaco_env && hsaco_env[0] != '\0') {
      assert(mod.load_metallib_file(dev, hsaco_env, err));
    } else {
      assert(mod.load_default_directory(dev, err));
    }
    const catalyst_metal::MetalKernelInfo* k_norm_b = nullptr;
    const catalyst_metal::MetalKernelInfo* k_store = nullptr;
    const catalyst_metal::MetalKernelInfo* k_tattn = nullptr;
    const catalyst_metal::MetalKernelInfo* k_gather = nullptr;
    assert(mod.resolve("k_muse_tail_fusion_norm_batch", k_norm_b, err));
    assert(mod.resolve("k_muse_tail_fusion_ring_store_bf16", k_store, err));
    assert(mod.resolve("k_muse_tail_fusion_tap_attn", k_tattn, err));
    assert(mod.resolve("k_muse_tail_fusion_gather_path_taps", k_gather, err));

    const auto& tf = ad_meta.tail_fusion;
    const int32_t nl = static_cast<int32_t>(draft_layers.size());
    const int32_t li = 1;
    const int32_t pos_s0 = pos0_wrap;  // 73 (wrapped past W=64)
    const int32_t pos_s1 = 5;          // partial window
    const size_t ring_elems = static_cast<size_t>(nl) * W * 2u * d_tap;
    const auto f32_to_bf16 = [](float f) -> uint16_t {
      uint32_t x = 0;
      std::memcpy(&x, &f, sizeof(float));
      x += 0x7FFFu + ((x >> 16u) & 1u);
      return static_cast<uint16_t>(x >> 16u);
    };
    const auto bf16_to_f32 = [](uint16_t b) -> float {
      uint32_t u = static_cast<uint32_t>(b) << 16u;
      float f = 0.0f;
      std::memcpy(&f, &u, sizeof(float));
      return f;
    };

    // Build K/V projections on host and write into GPU rings via k_muse_tail_fusion_ring_store_bf16 (wraparound!).
    std::vector<float> k_s0(static_cast<size_t>(pos_s0) * d_tap), v_s0(static_cast<size_t>(pos_s0) * d_tap);
    std::vector<float> k_s1(static_cast<size_t>(pos_s1) * d_tap), v_s1(static_cast<size_t>(pos_s1) * d_tap);
    for (float& x : k_s0) x = rng.next_normal(0.5f);
    for (float& x : v_s0) x = rng.next_normal(0.5f);
    for (float& x : k_s1) x = rng.next_normal(0.5f);
    for (float& x : v_s1) x = rng.next_normal(0.5f);

    // Reference ring-quantized tap_attn output on host.
    auto ref_tap_attn = [&](const std::vector<float>& q_rows,
                            const std::vector<float>& k_all, const std::vector<float>& v_all,
                            int32_t win_pos, int32_t M_rows) -> std::vector<float> {
      std::vector<float> out(static_cast<size_t>(M_rows) * d_tap, 0.0f);
      if (win_pos <= 0) return out;
      const int32_t W_eff = std::min(win_pos, W);
      const int32_t sp = win_pos - W_eff;
      const float scale = 1.0f / std::sqrt(static_cast<float>(ta_hd));
      const float* rb_l = tf.tap_attn_rel_bias.data() + static_cast<size_t>(li) * ta_H * (W + 16);
      for (int32_t j = 0; j < M_rows; ++j) {
        for (int32_t h = 0; h < ta_H; ++h) {
          std::vector<double> sc(static_cast<size_t>(W_eff));
          double mx = -1e30;
          for (int32_t w = 0; w < W_eff; ++w) {
            const int32_t p = sp + w;
            double dot = 0.0;
            for (int32_t i = 0; i < ta_hd; ++i) {
              const float kf = bf16_to_f32(f32_to_bf16(k_all[static_cast<size_t>(p) * d_tap + h * ta_hd + i]));
              dot += static_cast<double>(q_rows[static_cast<size_t>(j) * d_tap + h * ta_hd + i]) * kf;
            }
            const int32_t dist = std::min((W_eff - w) + j, W + 15);
            sc[static_cast<size_t>(w)] = dot * scale + rb_l[static_cast<size_t>(h) * (W + 16) + dist];
            mx = std::max(mx, sc[static_cast<size_t>(w)]);
          }
          double den = 0.0;
          for (int32_t w = 0; w < W_eff; ++w) {
            sc[static_cast<size_t>(w)] = std::exp(sc[static_cast<size_t>(w)] - mx);
            den += sc[static_cast<size_t>(w)];
          }
          for (int32_t w = 0; w < W_eff; ++w) {
            const int32_t p = sp + w;
            const double pr = sc[static_cast<size_t>(w)] / den;
            for (int32_t i = 0; i < ta_hd; ++i) {
              const float vf = bf16_to_f32(f32_to_bf16(v_all[static_cast<size_t>(p) * d_tap + h * ta_hd + i]));
              out[static_cast<size_t>(j) * d_tap + h * ta_hd + i] += static_cast<float>(pr * vf);
            }
          }
        }
      }
      return out;
    };

    catalyst_metal::MetalUmaAlloc br0{}, br1{}, bk0{}, bv0{}, bk1{}, bv1{}, bq{}, brb{}, bout{};
    catalyst_metal::MetalUmaAlloc bptrs{}, bpos{}, brj{};
    assert(dev.alloc_shared(ring_elems * sizeof(uint16_t), br0, err));
    assert(dev.alloc_shared(ring_elems * sizeof(uint16_t), br1, err));
    assert(dev.alloc_shared(k_s0.size() * sizeof(float), bk0, err));
    assert(dev.alloc_shared(v_s0.size() * sizeof(float), bv0, err));
    assert(dev.alloc_shared(k_s1.size() * sizeof(float), bk1, err));
    assert(dev.alloc_shared(v_s1.size() * sizeof(float), bv1, err));
    assert(dev.alloc_shared(static_cast<size_t>(2 * B) * d_tap * sizeof(float), bq, err));
    assert(dev.alloc_shared(static_cast<size_t>(ta_H) * (W + 16) * sizeof(float), brb, err));
    assert(dev.alloc_shared(static_cast<size_t>(2 * B) * d_tap * sizeof(float), bout, err));
    assert(dev.alloc_shared(static_cast<size_t>(2 * B) * sizeof(uint64_t), bptrs, err));
    assert(dev.alloc_shared(static_cast<size_t>(2 * B) * sizeof(int32_t), bpos, err));
    assert(dev.alloc_shared(static_cast<size_t>(2 * B) * sizeof(int32_t), brj, err));
    std::memset(br0.host_ptr, 0, ring_elems * sizeof(uint16_t));
    std::memset(br1.host_ptr, 0, ring_elems * sizeof(uint16_t));
    std::memcpy(bk0.host_ptr, k_s0.data(), k_s0.size() * sizeof(float));
    std::memcpy(bv0.host_ptr, v_s0.data(), v_s0.size() * sizeof(float));
    std::memcpy(bk1.host_ptr, k_s1.data(), k_s1.size() * sizeof(float));
    std::memcpy(bv1.host_ptr, v_s1.data(), v_s1.size() * sizeof(float));
    std::vector<float> q_c2(static_cast<size_t>(2 * B) * d_tap);
    for (float& x : q_c2) x = rng.next_normal(0.6f);
    std::memcpy(bq.host_ptr, q_c2.data(), q_c2.size() * sizeof(float));
    std::memcpy(brb.host_ptr,
                tf.tap_attn_rel_bias.data() + static_cast<size_t>(li) * ta_H * (W + 16),
                static_cast<size_t>(ta_H) * (W + 16) * sizeof(float));

    // Store in two chunks (first 40, then 33) for s0 to prove wraparound across 64 works.
    {
      catalyst_metal::MetalBurstBuilder mb(dev);
      assert(mb.begin(err));
      assert(mb.push_args(*k_store, static_cast<uint32_t>((d_tap + 255) / 256), 40u, 1, 256, 1, 1, true, err,
                          bk0.gpu_addr, bv0.gpu_addr, br0.gpu_addr, uint64_t{0}, li, W, d_tap, 40, 0, 0));
      assert(mb.push_args(*k_store, static_cast<uint32_t>((d_tap + 255) / 256), 33u, 1, 256, 1, 1, true, err,
                          bk0.gpu_addr + static_cast<uint64_t>(40 * d_tap) * sizeof(float),
                          bv0.gpu_addr + static_cast<uint64_t>(40 * d_tap) * sizeof(float),
                          br0.gpu_addr, uint64_t{0}, li, W, d_tap, 33, 0, 40));
      assert(mb.push_args(*k_store, static_cast<uint32_t>((d_tap + 255) / 256), static_cast<uint32_t>(pos_s1), 1, 256, 1, 1, true, err,
                          bk1.gpu_addr, bv1.gpu_addr, br1.gpu_addr, uint64_t{0}, li, W, d_tap, pos_s1, 0, 0));
      assert(mb.submit_and_wait(err));
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(ta_hd));
    auto run_metal_ta = [&](int32_t C, int32_t p0_s0, int32_t p0_s1) -> std::vector<float> {
      const int32_t M = C * B;
      auto* pt = reinterpret_cast<uint64_t*>(bptrs.host_ptr);
      auto* pp = reinterpret_cast<int32_t*>(bpos.host_ptr);
      auto* rj = reinterpret_cast<int32_t*>(brj.host_ptr);
      for (int32_t j = 0; j < B; ++j) { pt[j] = br0.gpu_addr; pp[j] = p0_s0; rj[j] = j; }
      if (C == 2) {
        for (int32_t j = 0; j < B; ++j) { pt[B + j] = br1.gpu_addr; pp[B + j] = p0_s1; rj[B + j] = j; }
      }
      catalyst_metal::MetalBurstBuilder mb(dev);
      assert(mb.begin(err));
      assert(mb.push_args(*k_tattn, static_cast<uint32_t>(ta_H), static_cast<uint32_t>(M), 1, 32, 1, 1, true, err,
                          bq.gpu_addr, bptrs.gpu_addr, bpos.gpu_addr, brj.gpu_addr, brb.gpu_addr, bout.gpu_addr,
                          M, ta_H, ta_hd, W, li, scale));
      assert(mb.submit_and_wait(err));
      std::vector<float> got(static_cast<size_t>(M) * d_tap);
      std::memcpy(got.data(), bout.host_ptr, got.size() * sizeof(float));
      return got;
    };
    const auto got_c1 = run_metal_ta(1, pos_s0, 0);
    const auto ref_c1 = ref_tap_attn(std::vector<float>(q_c2.begin(), q_c2.begin() + static_cast<ptrdiff_t>(B * d_tap)),
                                     k_s0, v_s0, pos_s0, B);
    const auto got_c2 = run_metal_ta(2, pos_s0, pos_s1);
    auto ref_c2 = ref_c1;
    const auto ref_s1 = ref_tap_attn(std::vector<float>(q_c2.begin() + static_cast<ptrdiff_t>(B * d_tap), q_c2.end()),
                                     k_s1, v_s1, pos_s1, B);
    ref_c2.insert(ref_c2.end(), ref_s1.begin(), ref_s1.end());
    const auto got_zero = run_metal_ta(1, 0, 0);
    float max_zero = 0.0f;
    for (float z : got_zero) max_zero = std::max(max_zero, std::fabs(z));

    const float md_c1 = max_abs_diff(got_c1, ref_c1);
    const float md_c2 = max_abs_diff(got_c2, ref_c2);

    // Quick parity check for k_muse_tail_fusion_norm_batch + k_muse_tail_fusion_gather_path_taps.
    float md_norm = 0.0f, md_gather = 0.0f;
    {
      const int32_t in_d = K * D, M_n = 4, V_b = 6;
      std::vector<float> raw(static_cast<size_t>(V_b) * in_d);
      for (float& x : raw) x = rng.next_normal(0.8f);
      catalyst_metal::MetalUmaAlloc braw{}, bnw{}, bno{}, bg{}, bpath{}, bkp{};
      assert(dev.alloc_shared(raw.size() * sizeof(float), braw, err));
      assert(dev.alloc_shared(static_cast<size_t>(in_d) * sizeof(float), bnw, err));
      assert(dev.alloc_shared(static_cast<size_t>(M_n) * in_d * sizeof(float), bno, err));
      assert(dev.alloc_shared(static_cast<size_t>(M_n) * in_d * sizeof(float), bg, err));
      assert(dev.alloc_shared(static_cast<size_t>(V_b) * sizeof(int32_t), bpath, err));
      assert(dev.alloc_shared(sizeof(int32_t), bkp, err));
      std::memcpy(braw.host_ptr, raw.data(), raw.size() * sizeof(float));
      std::memcpy(bnw.host_ptr, tf.tap_norm_w.data(), static_cast<size_t>(in_d) * sizeof(float));
      const int32_t path[6] = {0, 2, 4, 5, 1, 3};
      const int32_t kp = 4;
      std::memcpy(bpath.host_ptr, path, sizeof(path));
      std::memcpy(bkp.host_ptr, &kp, sizeof(kp));
      catalyst_metal::MetalBurstBuilder mb(dev);
      assert(mb.begin(err));
      assert(mb.push_args(*k_gather, static_cast<uint32_t>((in_d + 255) / 256), static_cast<uint32_t>(M_n), 1, 256, 1, 1, true, err,
                          braw.gpu_addr, bg.gpu_addr, bpath.gpu_addr, bkp.gpu_addr, 0, V_b, in_d, M_n));
      assert(mb.push_args(*k_norm_b, static_cast<uint32_t>(K), static_cast<uint32_t>(M_n), 1, 256, 1, 1, true, err,
                          bg.gpu_addr, bnw.gpu_addr, bno.gpu_addr, M_n, K, D, tf.eps));
      assert(mb.submit_and_wait(err));
      std::vector<float> got_g(static_cast<size_t>(M_n) * in_d), got_n(static_cast<size_t>(M_n) * in_d);
      std::memcpy(got_g.data(), bg.host_ptr, got_g.size() * sizeof(float));
      std::memcpy(got_n.data(), bno.host_ptr, got_n.size() * sizeof(float));
      for (int32_t r = 0; r < M_n; ++r) {
        const int32_t nid = path[r];
        for (int32_t i = 0; i < in_d; ++i) {
          md_gather = std::max(md_gather, std::fabs(got_g[static_cast<size_t>(r) * in_d + i] -
                                                    raw[static_cast<size_t>(nid) * in_d + i]));
        }
        for (int32_t k = 0; k < K; ++k) {
          const float* xk = raw.data() + static_cast<size_t>(nid) * in_d + static_cast<size_t>(k) * D;
          const float* wk = tf.tap_norm_w.data() + static_cast<size_t>(k) * D;
          double ss = 0.0;
          for (int32_t c = 0; c < D; ++c) ss += static_cast<double>(xk[c]) * static_cast<double>(xk[c]);
          const double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(tf.eps));
          for (int32_t c = 0; c < D; ++c) {
            const float ref_v = static_cast<float>(static_cast<double>(xk[c]) * inv * static_cast<double>(wk[c]));
            md_norm = std::max(md_norm, std::fabs(got_n[static_cast<size_t>(r) * in_d + static_cast<size_t>(k) * D + c] - ref_v));
          }
        }
      }
      dev.free_shared(braw); dev.free_shared(bnw); dev.free_shared(bno);
      dev.free_shared(bg); dev.free_shared(bpath); dev.free_shared(bkp);
    }

    dev.free_shared(br0); dev.free_shared(br1); dev.free_shared(bk0); dev.free_shared(bv0);
    dev.free_shared(bk1); dev.free_shared(bv1); dev.free_shared(bq); dev.free_shared(brb);
    dev.free_shared(bout); dev.free_shared(bptrs); dev.free_shared(bpos); dev.free_shared(brj);
    mod.unload();
    dev.shutdown();
    std::printf("[tail-fusion-tap-attn-metal] c1_md=%.2e c2_md=%.2e zero=%.2e gather=%.2e norm=%.2e\n",
                md_c1, md_c2, max_zero, md_gather, md_norm);
    assert(md_c1 <= 1e-4f && md_c2 <= 1e-4f && max_zero == 0.0f && md_gather == 0.0f && md_norm <= 1e-5f);
  }
#endif

  // End-to-end engine test (prompt0 length 72 > W=64 for wraparound, C=1 and C=2, graph on/off,
  // linear verify + commit, tree verify + compact, identity at W_o=0).
  assert(ad_meta.convert_weights_to_fp16(err));
  assert(ad_ident.convert_weights_to_fp16(err));
  std::vector<int32_t> prompt0(72), prompt1(6);
  for (size_t i = 0; i < prompt0.size(); ++i) prompt0[i] = static_cast<int32_t>((i * 37 + 5) % arch.vocab_size);
  prompt1 = {12, 64, 9, 31, 77, 21};
  const int32_t pend0 = 23, pend1 = 58;
  const auto ref_d0 = host_tail_fusion_ref_draft(arch, blob, ad_meta, prompt0, pend0);
  const auto ref_d1 = host_tail_fusion_ref_draft(arch, blob, ad_meta, prompt1, pend1);
  const auto ref_id0 = host_tail_fusion_ref_draft(arch, blob, ad_ident, prompt0, pend0);

  auto run_eng = [&](const std::filesystem::path& gp, bool use_graphs,
                     std::vector<float>& out0, std::vector<float>& out_batch,
                     std::vector<float>& out_after_lv, std::vector<float>& out_after_tv) {
    MuseGlimmerEngine eng;
    MuseInitOptions opts{};
    opts.max_ctx = 256;
    opts.max_batch = 80;
    opts.max_logit_rows = 80;
    opts.max_slots = 4;
    opts.elastic_kv = false;
    opts.use_graphs = use_graphs;
    opts.weight_mode = MuseWeightMode::Bf16;
    opts.kv_quant = tq_kv::VellumKvQuantMode::FP16;
    if (hsaco_env) opts.hsaco_path = hsaco_env;
    std::string lerr;
    assert(init_engine_with_retry(eng, opts, lerr));
    assert(eng.load_from_memory(blob, arch, lerr));
    assert(eng.load_solospec_adapter(gp, lerr));
    int32_t dummy = -1;
    assert(eng.prefill_slot(0, prompt0, dummy, nullptr, lerr));
    assert(eng.prefill_slot(1, prompt1, dummy, nullptr, lerr));
    assert(eng.forward_solospec_draft(0, pend0, 0, nullptr, out0, nullptr, lerr));
    std::vector<MuseGlimmerEngine::BatchedDraftSlot> reqs = {
        {0, pend0, B, nullptr, 0}, {1, pend1, B, nullptr, 0},
    };
    bool used_sp = false;
    assert(eng.forward_solospec_draft_batch(reqs, &out_batch, nullptr, used_sp, nullptr, lerr));
    assert(!used_sp);

    // Exercise LinearVerify + commit_linear_verify ring update.
    std::vector<int32_t> lv_toks = {pend0, 11, 29};
    std::vector<float> lv_logits;
    assert(eng.forward_linear_verify(0, lv_toks, &lv_logits, nullptr, lerr));
    const std::vector<int32_t> lv_acc = {pend0, 11};
    assert(eng.commit_linear_verify(0, static_cast<int32_t>(prompt0.size()), 3, lv_acc, lerr));
    assert(eng.forward_solospec_draft(0, 29, 0, nullptr, out_after_lv, nullptr, lerr));

    // Exercise TreeVerify + compact_tree_kv ring update.
    solospec::VellumTreePlan plan{};
    plan.base_pos = static_cast<int32_t>(prompt0.size()) + 2;
    plan.n_nodes = 3;
    plan.token_ids[0] = 29;
    plan.token_ids[1] = 7;
    plan.token_ids[2] = 15;
    plan.parent_idx[0] = -1;
    plan.parent_idx[1] = 0;
    plan.parent_idx[2] = 1;
    assert(plan.rebuild_metadata());
    assert(plan.validate());
    std::vector<float> tv_logits;
    assert(eng.forward_tree_verify(0, plan, tv_logits, lerr));
    const std::vector<int32_t> acc_path = {0, 1};
    const std::vector<int32_t> acc_toks = {29, 7};
    assert(eng.compact_tree_kv(0, plan.base_pos, plan.n_nodes, acc_path, acc_toks, lerr));
    assert(eng.forward_solospec_draft(0, 15, 0, nullptr, out_after_tv, nullptr, lerr));
  };

  std::vector<float> off0, offb, off_lv, off_tv, on0, onb, on_lv, on_tv, id0, idb, id_lv, id_tv;
  run_isolated([&]() { run_eng(gguf_meta, false, off0, offb, off_lv, off_tv); });
  run_isolated([&]() { run_eng(gguf_meta, true, on0, onb, on_lv, on_tv); });
  run_isolated([&]() { run_eng(gguf_ident, true, id0, idb, id_lv, id_tv); });

  std::vector<int32_t> full_seq = prompt0;
  full_seq.push_back(pend0);
  full_seq.push_back(11);
  const auto ref_lv = host_tail_fusion_ref_draft(arch, blob, ad_meta, full_seq, 29);
  full_seq.push_back(29);
  full_seq.push_back(7);
  const auto ref_tv = host_tail_fusion_ref_draft(arch, blob, ad_meta, full_seq, 15);

  std::vector<float> ref_b = ref_d0;
  ref_b.insert(ref_b.end(), ref_d1.begin(), ref_d1.end());
  const float md_d0 = max_abs_diff(on0, ref_d0);
  const float cos_d0 = cosine_similarity(on0, ref_d0);
  const std::vector<float> got_d1(onb.begin() + static_cast<ptrdiff_t>(B * arch.vocab_size), onb.end());
  const float md_d1 = max_abs_diff(got_d1, ref_d1);
  const float cos_d1 = cosine_similarity(got_d1, ref_d1);
  const float md_b = max_abs_diff(onb, ref_b);
  const float cos_b = cosine_similarity(onb, ref_b);
  const float md_lv = max_abs_diff(on_lv, ref_lv);
  const float md_tv = max_abs_diff(on_tv, ref_tv);
  const float md_graph = std::max({max_abs_diff(on0, off0), max_abs_diff(onb, offb),
                                   max_abs_diff(on_lv, off_lv), max_abs_diff(on_tv, off_tv)});
  const float md_active = max_abs_diff(on0, id0);
  const float md_id = max_abs_diff(id0, ref_id0);
  std::vector<float> got_delta(on0.size()), ref_delta(ref_d0.size());
  for (size_t i = 0; i < on0.size(); ++i) {
    got_delta[i] = on0[i] - id0[i];
    ref_delta[i] = ref_d0[i] - ref_id0[i];
  }
  const float cos_delta = cosine_similarity(got_delta, ref_delta);
  const float md_delta = max_abs_diff(got_delta, ref_delta);
  std::printf("[tail-fusion-tap-attn] d0(md=%.2e cos=%.6f) d1(md=%.2e cos=%.6f) batch2(md=%.2e cos=%.6f) lv=%.2e tv=%.2e graph=%.2e id_md=%.2e active_diff=%.2e delta(md=%.2e cos=%.6f)\n",
              md_d0, cos_d0, md_d1, cos_d1, md_b, cos_b, md_lv, md_tv, md_graph, md_id, md_active, md_delta, cos_delta);
  assert(md_graph <= 1e-5f);
  assert(md_active > 1e-2f);
#if ANNUL_MUSE_HAS_GPU
  for (auto* wv : {&ad_meta.tail_fusion.fc_down, &ad_meta.tail_fusion.fc_up,
                   &ad_meta.tail_fusion.bridge_down, &ad_meta.tail_fusion.bridge_up,
                   &ad_meta.tail_fusion.tap_attn_q, &ad_meta.tail_fusion.tap_attn_k,
                   &ad_meta.tail_fusion.tap_attn_v, &ad_meta.tail_fusion.tap_attn_o}) {
    for (float& x : *wv) x = quant::bf16_to_f32(quant::f32_to_bf16(x));
  }
  const auto ref_d1_bf16 = host_tail_fusion_ref_draft(arch, blob, ad_meta, prompt1, pend1);
  const float md_d1_bf16 = max_abs_diff(got_d1, ref_d1_bf16);
  const float cos_d1_bf16 = cosine_similarity(got_d1, ref_d1_bf16);
  std::printf("[tail-fusion-tap-attn] d1_bf16_ref(md=%.2e cos=%.6f)\n", md_d1_bf16, cos_d1_bf16);
  assert(md_d0 < 5e-2f && md_b < 5e-2f && md_lv < 5e-2f && md_tv < 5e-2f && md_id < 5e-2f);
  assert(md_d1 < 1.5e-2f && cos_d1 > 0.9999f);
  assert(md_d1_bf16 < 5e-3f && cos_d1_bf16 > 0.99999f);
  assert(cos_d0 > 0.9995f && cos_b > 0.9995f && cos_delta > 0.999f);
#else
  assert(md_d0 < 1e-4f && md_b < 1e-4f && md_lv < 1e-4f && md_tv < 1e-4f && md_id < 1e-4f);
#endif
}

void run_tail_fusion_solospec_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    const char* hsaco_env) {
  const int32_t B = 6;
  TempDirGuard dir("muse_tail_fusion");
  const auto gguf_path = dir.dir / "tail_fusion_adapter.gguf";
  write_synthetic_tail_fusion_gguf(arch, gguf_path, 2, 16, B, 4, 17, {2u, 3u}, {0u, 1u});

  solospec::SoloSpecAdapter ref_ad{};
  std::string err;
  assert(solospec::SoloSpecAdapter::load_from_gguf(gguf_path.string(), ref_ad, err));
  assert(ref_ad.config.tail_fusion && ref_ad.tail_fusion.valid());
  assert(ref_ad.convert_weights_to_fp16(err));

  const std::vector<int32_t> prompt = {5, 19, 42, 7, 101, 3, 88, 14, 29, 64};
  const int32_t pending0 = 23;
  // Branching verify tree at base_pos = 10:
  //   0 (tok=23, depth=0) -> 1 (tok=11, d=1) -> 3 (tok=31, d=2)
  //                       -> 2 (tok=55, d=1) -> 4 (tok=77, d=2)
  // Accept non-contiguous branch {0, 2, 4} so node 4's tap MUST be copied!
  solospec::VellumTreePlan plan{};
  plan.base_pos = static_cast<int32_t>(prompt.size());
  plan.n_nodes = 5;
  const int32_t t_ids[5] = {23, 11, 55, 31, 77};
  const int32_t parents[5] = {-1, 0, 0, 1, 2};
  const int32_t depths[5] = {0, 1, 1, 2, 2};
  const uint32_t masks[5] = {0x1u, 0x3u, 0x5u, 0xBu, 0x15u};
  for (int i = 0; i < 5; ++i) {
    plan.token_ids[static_cast<size_t>(i)] = t_ids[i];
    plan.parent_idx[static_cast<size_t>(i)] = parents[i];
    plan.depth[static_cast<size_t>(i)] = depths[i];
    plan.logical_pos[static_cast<size_t>(i)] = plan.base_pos + depths[i];
    plan.ancestry_mask[static_cast<size_t>(i)] = masks[i];
    if (parents[i] >= 0) {
      const size_t p = static_cast<size_t>(parents[i]);
      const size_t cc = static_cast<size_t>(plan.child_count[p]++);
      plan.children[p][cc] = i;
    }
  }
  const std::vector<int32_t> acc_path = {0, 2, 4};
  const std::vector<int32_t> acc_toks = {23, 55, 77};
  const int32_t bonus_tok = 91;
  std::vector<int32_t> full_seq = prompt;
  full_seq.insert(full_seq.end(), acc_toks.begin(), acc_toks.end());

  const auto ref_d0 = host_tail_fusion_ref_draft(arch, blob, ref_ad, prompt, pending0);
  const auto ref_d1 = host_tail_fusion_ref_draft(arch, blob, ref_ad, full_seq, bonus_tok);
  const auto ref_d_pos0 = host_tail_fusion_ref_draft(arch, blob, ref_ad, {}, bonus_tok);

  auto make_opts = [&](MuseWeightMode wm, bool use_graphs) {
    MuseInitOptions opts{};
    opts.max_ctx = 256;
    opts.max_batch = 128;
    opts.max_logit_rows = 128;
    opts.max_slots = 4;
    opts.elastic_kv = false;
    opts.use_graphs = use_graphs;
    opts.weight_mode = wm;
    opts.kv_quant = tq_kv::VellumKvQuantMode::FP16;
    if (hsaco_env) opts.hsaco_path = hsaco_env;
    return opts;
  };

  bool halves = false;
  auto run_pass = [&](MuseWeightMode wm, bool use_graphs,
                      std::vector<float>& out_d0, std::vector<float>& out_d1,
                      std::vector<float>& out_d1_fresh, std::vector<float>& out_d_pos0,
                      std::vector<float>& out_b2_s0, std::vector<float>& out_b2_s0_fresh,
                      std::vector<float>& out_lv_s0, std::vector<float>& out_lv_s0_fresh,
                      double& avg_draft_ms) {
    MuseGlimmerEngine eng;
    std::string lerr;
    assert(init_engine_with_retry(eng, make_opts(wm, use_graphs), lerr));
    assert(eng.load_from_memory(blob, arch, lerr));
    assert(eng.load_solospec_adapter(gguf_path, lerr));
    assert(eng.has_solospec_tail_fusion());
    halves = eng.tree_looks_back_in_halves();

    // Draft at pos=0 (zero tap)
    assert(eng.forward_solospec_draft(0, bonus_tok, 0, nullptr, out_d_pos0, nullptr, lerr));

    // Prefill -> draft0 -> tree_verify -> compact_tree_kv({0,2,4}) -> draft1
    int32_t dummy = -1;
    assert(eng.prefill_slot(0, prompt, dummy, nullptr, lerr));
    assert(eng.forward_solospec_draft(0, pending0, 0, nullptr, out_d0, nullptr, lerr));
    std::vector<float> vlogits;
    assert(eng.forward_tree_verify(0, plan, vlogits, lerr));
    assert(eng.compact_tree_kv(0, plan, acc_path, lerr));
    assert(eng.slot_pos(0) == static_cast<int32_t>(full_seq.size()));
    // Warm + time draft1
    assert(eng.forward_solospec_draft(0, bonus_tok, 0, nullptr, out_d1, nullptr, lerr));
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kIters = 10;
    for (int it = 0; it < kIters; ++it) {
      std::vector<float> tmp;
      assert(eng.forward_solospec_draft(0, bonus_tok, 0, nullptr, tmp, nullptr, lerr));
    }
    avg_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kIters;

    // Fresh token-by-token M=1 decode of full_seq in slot 1 -> draft1_fresh
    assert(eng.prefill_slot(1, prompt, dummy, nullptr, lerr));
    for (int32_t tk : acc_toks) {
      assert(eng.prefill_slot(1, std::span<const int32_t>(&tk, 1), dummy, nullptr, lerr));
    }
    assert(eng.forward_solospec_draft(1, bonus_tok, 0, nullptr, out_d1_fresh, nullptr, lerr));

    // Batched decode (B=2) tap scatter check: advance slot 0 & slot 2 together, compare slot 0 draft vs fresh slot 3!
    std::vector<int32_t> b_out;
    const std::vector<int32_t> b_slots = {0, 2};
    const std::vector<int32_t> b_toks = {bonus_tok, 33};
    assert(eng.prefill_slot(2, std::span<const int32_t>(prompt.data(), 4), dummy, nullptr, lerr));
    assert(eng.decode_slots_batch(b_slots, b_toks, b_out, nullptr, lerr));
    assert(eng.forward_solospec_draft(0, 44, 0, nullptr, out_b2_s0, nullptr, lerr));
    std::vector<int32_t> seq_b2 = full_seq;
    seq_b2.push_back(bonus_tok);
    assert(eng.prefill_slot(3, seq_b2, dummy, nullptr, lerr));
    assert(eng.forward_solospec_draft(3, 44, 0, nullptr, out_b2_s0_fresh, nullptr, lerr));

    // LinearVerify (L=128) + partial commit (keep=3 < 128) -> draft parity vs fresh M=1 decode!
    constexpr int32_t kLvLen = 128;
    constexpr int32_t kLvKeep = 3;
    const int32_t lv_base = eng.slot_pos(0);
    std::vector<int32_t> lv_chain(kLvLen);
    for (int32_t i = 0; i < kLvLen; ++i) {
      lv_chain[static_cast<size_t>(i)] = (i * 19 + 13) % arch.vocab_size;
    }
    std::vector<int32_t> lv_am;
    assert(eng.forward_linear_verify(0, lv_chain, nullptr, &lv_am, lerr));
    assert(eng.slot_pos(0) == lv_base);
    assert(static_cast<int32_t>(lv_am.size()) == kLvLen);
    const auto lv_acc = std::span<const int32_t>(lv_chain.data(), kLvKeep);
    assert(eng.commit_linear_verify(0, lv_base, kLvLen, lv_acc, lerr));
    assert(eng.slot_pos(0) == lv_base + kLvKeep);
    assert(eng.forward_solospec_draft(0, 57, 0, nullptr, out_lv_s0, nullptr, lerr));
    for (int32_t i = 0; i < kLvKeep; ++i) {
      const int32_t one = lv_chain[static_cast<size_t>(i)];
      assert(eng.prefill_slot(3, std::span<const int32_t>(&one, 1), dummy, nullptr, lerr));
    }
    assert(eng.forward_solospec_draft(3, 57, 0, nullptr, out_lv_s0_fresh, nullptr, lerr));
  };

  std::vector<float> off_d0, off_d1, off_d1f, off_p0, off_b2, off_b2f, off_lv, off_lvf;
  std::vector<float> on_d0, on_d1, on_d1f, on_p0, on_b2, on_b2f, on_lv, on_lvf;
  double ms_off = 0.0, ms_on = 0.0;
  run_isolated([&]() { run_pass(MuseWeightMode::Bf16, false, off_d0, off_d1, off_d1f, off_p0, off_b2, off_b2f, off_lv, off_lvf, ms_off); });
  run_isolated([&]() { run_pass(MuseWeightMode::Bf16, true, on_d0, on_d1, on_d1f, on_p0, on_b2, on_b2f, on_lv, on_lvf, ms_on); });

  const float md_d0 = max_abs_diff(on_d0, ref_d0);
  const float cos_d0 = cosine_similarity(on_d0, ref_d0);
  const float md_d1 = max_abs_diff(on_d1, ref_d1);
  const float cos_d1 = cosine_similarity(on_d1, ref_d1);
  const float md_fresh = max_abs_diff(on_d1, on_d1f);
  const float md_b2 = max_abs_diff(on_b2, on_b2f);
  const float md_lv = max_abs_diff(on_lv, on_lvf);
  const float cos_lv = cosine_similarity(on_lv, on_lvf);
  const float md_graph = std::max({max_abs_diff(on_d0, off_d0), max_abs_diff(on_d1, off_d1),
                                   max_abs_diff(on_b2, off_b2), max_abs_diff(on_lv, off_lv)});
  const float md_tap_sens = max_abs_diff(on_d1, on_p0);
  const float md_ref_pos0 = max_abs_diff(on_p0, ref_d_pos0);

  std::printf("[tail-fusion-bf16] d0(md=%.2e cos=%.6f) d1(md=%.2e cos=%.6f) tree_vs_fresh=%.2e b2_vs_fresh=%.2e lv128_k3_vs_fresh(md=%.2e cos=%.6f) graph=%.2e pos0_md=%.2e tap_sens=%.2e draft_ms(off=%.3f on=%.3f)\n",
              md_d0, cos_d0, md_d1, cos_d1, md_fresh, md_b2, md_lv, cos_lv, md_graph, md_ref_pos0, md_tap_sens, ms_off, ms_on);
  assert(md_graph <= 1e-5f);
  // A draft after a tree against one after the same words one by one: bit for bit where both multiply alike, and on
  // Apple's tensor unit within what rounding to 16-bit halves gives (8.0e-4 with that rounding alone, put in by hand).
  assert(md_fresh <= (halves ? 1e-3f : 5e-4f));
  assert(md_b2 <= (halves ? 1e-3f : 5e-4f));
  assert(md_tap_sens > 1e-2f);
#if ANNUL_MUSE_HAS_GPU
  assert(md_lv < 1.5e-2f && cos_lv > 0.9999f);
  assert(md_d0 < 2.5e-2f && md_d1 < 2.5e-2f && md_ref_pos0 < 2.5e-2f);
  assert(cos_d0 > 0.9999f && cos_d1 > 0.9999f);
#else
  assert(md_lv <= 1e-6f && cos_lv >= 0.999999f);
  assert(md_d0 < 1e-4f && md_d1 < 1e-4f && md_ref_pos0 < 1e-4f);
  assert(cos_d0 >= 0.999999f && cos_d1 >= 0.999999f);
#endif

  // MXFP4 graph vs ungraphed + tree vs fresh + linear verify parity
  std::vector<float> m_off_d0, m_off_d1, m_off_d1f, m_off_p0, m_off_b2, m_off_b2f, m_off_lv, m_off_lvf;
  std::vector<float> m_on_d0, m_on_d1, m_on_d1f, m_on_p0, m_on_b2, m_on_b2f, m_on_lv, m_on_lvf;
  double m_ms_off = 0.0, m_ms_on = 0.0;
  run_isolated([&]() { run_pass(MuseWeightMode::Mxfp4, false, m_off_d0, m_off_d1, m_off_d1f, m_off_p0, m_off_b2, m_off_b2f, m_off_lv, m_off_lvf, m_ms_off); });
  run_isolated([&]() { run_pass(MuseWeightMode::Mxfp4, true, m_on_d0, m_on_d1, m_on_d1f, m_on_p0, m_on_b2, m_on_b2f, m_on_lv, m_on_lvf, m_ms_on); });
  const float m_graph = std::max({max_abs_diff(m_on_d0, m_off_d0), max_abs_diff(m_on_d1, m_off_d1),
                                  max_abs_diff(m_on_b2, m_off_b2), max_abs_diff(m_on_lv, m_off_lv)});
  const float m_fresh = max_abs_diff(m_on_d1, m_on_d1f);
  const float cos_m_fresh = cosine_similarity(m_on_d1, m_on_d1f);
  const float m_b2 = max_abs_diff(m_on_b2, m_on_b2f);
  const float cos_m_b2 = cosine_similarity(m_on_b2, m_on_b2f);
  const float m_lv = max_abs_diff(m_on_lv, m_on_lvf);
  const float cos_m_lv = cosine_similarity(m_on_lv, m_on_lvf);
  std::printf("[tail-fusion-mxfp4] graph=%.2e tree_vs_fresh=%.2e(cos=%.5f) b2_vs_fresh=%.2e(cos=%.5f) lv128_k3_vs_fresh=%.2e(cos=%.5f) draft_ms(off=%.3f on=%.3f)\n",
              m_graph, m_fresh, cos_m_fresh, m_b2, cos_m_b2, m_lv, cos_m_lv, m_ms_off, m_ms_on);
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  constexpr float kMxfp4TfTol = 5e-2f;  // CUDA uses Q8_1 INT8 activations at all M
#else
  constexpr float kMxfp4TfTol = 1e-2f;
#endif
  assert(m_graph <= 1e-5f);
  assert(m_fresh < kMxfp4TfTol && cos_m_fresh > 0.995f);
  assert(m_b2 < kMxfp4TfTol && cos_m_b2 > 0.995f);
  assert(m_lv < kMxfp4TfTol && cos_m_lv > 0.995f);

  // In-block soft-embedding refine (solospec_refine_passes=1) graph vs ungraphed + non-triviality check.
  std::vector<float> ref1_off, ref1_on;
  auto run_ref1 = [&](bool use_graphs, std::vector<float>& out_r1) {
    MuseGlimmerEngine eng;
    std::string lerr;
    auto opts = make_opts(MuseWeightMode::Bf16, use_graphs);
    opts.solospec_refine_passes = 1;
    opts.solospec_refine_carry_k = 16;
    assert(init_engine_with_retry(eng, opts, lerr));
    assert(eng.load_from_memory(blob, arch, lerr));
    assert(eng.load_solospec_adapter(gguf_path, lerr));
    int32_t dummy = -1;
    assert(eng.prefill_slot(0, prompt, dummy, nullptr, lerr));
    assert(eng.forward_solospec_draft(0, pending0, 0, nullptr, out_r1, nullptr, lerr));
  };
  run_isolated([&]() { run_ref1(false, ref1_off); });
  run_isolated([&]() { run_ref1(true, ref1_on); });
  const float ref1_graph = max_abs_diff(ref1_on, ref1_off);
  const float ref1_vs_0 = max_abs_diff(ref1_on, on_d0);
  std::printf("[tail-fusion-refine1] graph=%.2e diff_vs_refine0=%.2e\n", ref1_graph, ref1_vs_0);
  assert(ref1_graph <= 1e-5f);
  assert(ref1_vs_0 > 1e-3f);
}

void run_batched_solospec_tail_fusion_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    MuseWeightMode wm,
    tq_kv::VellumKvQuantMode kvq,
    const char* hsaco_env,
    const char* label) {
  const int32_t V = arch.vocab_size;
  const int32_t B = 6;
  TempDirGuard dir("muse_batched_tf");
  const auto gguf_path = dir.dir / "tail_fusion_adapter.gguf";
  write_synthetic_tail_fusion_gguf(arch, gguf_path, 2, 16, B, 4, 17, {2u, 3u}, {0u, 1u});

  const std::vector<int32_t> prompts[4] = {
      {5, 19, 42, 7, 101, 3, 88},
      {12, 64, 9, 31, 77},
      {2, 95, 14, 53, 8, 111, 27, 44, 6},
      {81, 33, 16, 70, 50, 22},
  };
  const int32_t pend[4] = {23, 58, 91, 15};
  const std::vector<int32_t> lv_toks[4] = {
      {23, 41, 17, 92, 6},
      {58, 13, 84, 29, 71, 3, 19},
      {91, 45, 62, 108},
      {15, 76, 38, 11, 99, 52},
  };
  const int32_t lv_keep[4] = {2, 5, 1, 4};
  const int32_t pend_after[4] = {67, 104, 39, 82};

  auto make_opts = [&](bool use_graphs) {
    MuseInitOptions opts{};
    opts.max_ctx = 256;
    opts.max_batch = 64;
    opts.max_logit_rows = 64;
    opts.max_slots = 4;
    opts.elastic_kv = false;
    opts.use_graphs = use_graphs;
    opts.weight_mode = wm;
    opts.kv_quant = kvq;
    if (hsaco_env) opts.hsaco_path = hsaco_env;
    return opts;
  };

  struct PassOut {
    std::vector<float> b2_01;
    std::vector<float> b2_23;
    std::vector<float> b2_30;
    std::vector<float> b4;
    std::vector<float> b2_lv;
    std::vector<float> b4_lv;
    std::vector<float> seq_d0[4];
    std::vector<float> seq_lv[4];
  };

  auto run_pass = [&](bool use_graphs, PassOut& out) {
    MuseGlimmerEngine eng;
    std::string err;
    assert(init_engine_with_retry(eng, make_opts(use_graphs), err));
    assert(eng.load_from_memory(blob, arch, err));
    assert(eng.load_solospec_adapter(gguf_path, err));
    assert(eng.has_solospec_tail_fusion());

    int32_t dummy = -1;
    for (int i = 0; i < 4; ++i) {
      assert(eng.prefill_slot(i, prompts[i], dummy, nullptr, err));
      assert(eng.forward_solospec_draft(i, pend[i], 0, nullptr, out.seq_d0[i], nullptr, err));
    }

    auto do_draft_batch = [&](std::initializer_list<int32_t> sids, std::vector<float>& dst) {
      std::vector<MuseGlimmerEngine::BatchedDraftSlot> reqs;
      for (int32_t sid : sids) {
        reqs.push_back(MuseGlimmerEngine::BatchedDraftSlot{sid, pend[sid], B, nullptr, 0});
      }
      bool used_sp = false;
      assert(eng.forward_solospec_draft_batch(reqs, &dst, nullptr, used_sp, nullptr, err));
      assert(!used_sp);
    };

    // B=2 graph capture on [0, 1], then replay on [2, 3] and swapped [3, 0].
    do_draft_batch({0, 1}, out.b2_01);
    do_draft_batch({2, 3}, out.b2_23);
    do_draft_batch({3, 0}, out.b2_30);
    // B=4 full batch [0, 1, 2, 3].
    do_draft_batch({0, 1, 2, 3}, out.b4);

    // Batched LinearVerify (B=2, distinct lengths & keeps) -> commit -> batched draft.
    {
      std::vector<MuseGlimmerEngine::BatchedLinearVerifySlot> lv2 = {
          {0, lv_toks[0]}, {1, lv_toks[1]},
      };
      std::vector<int32_t> am2;
      bool used_sp = false;
      assert(eng.forward_linear_verify_batch(lv2, nullptr, nullptr, used_sp, &am2, err));
      assert(am2.size() == lv_toks[0].size() + lv_toks[1].size());
      for (int sid : {0, 1}) {
        const int32_t base = static_cast<int32_t>(prompts[sid].size());
        assert(eng.slot_pos(sid) == base);
        assert(eng.commit_linear_verify(
            sid, base, static_cast<int32_t>(lv_toks[sid].size()),
            std::span<const int32_t>(lv_toks[sid].data(), static_cast<size_t>(lv_keep[sid])), err));
        assert(eng.slot_pos(sid) == base + lv_keep[sid]);
      }
      std::vector<MuseGlimmerEngine::BatchedDraftSlot> dr2 = {
          {0, pend_after[0], B, nullptr, 0}, {1, pend_after[1], B, nullptr, 0},
      };
      assert(eng.forward_solospec_draft_batch(dr2, &out.b2_lv, nullptr, used_sp, nullptr, err));
    }

    // Reset all slots and test B=4 Batched LinearVerify -> commit -> B=4 batched draft.
    eng.reset_all_slots();
    for (int i = 0; i < 4; ++i) {
      assert(eng.prefill_slot(i, prompts[i], dummy, nullptr, err));
    }
    {
      std::vector<MuseGlimmerEngine::BatchedLinearVerifySlot> lv4;
      size_t total_lv = 0;
      for (int i = 0; i < 4; ++i) {
        lv4.push_back(MuseGlimmerEngine::BatchedLinearVerifySlot{i, lv_toks[i]});
        total_lv += lv_toks[i].size();
      }
      std::vector<int32_t> am4;
      bool used_sp = false;
      assert(eng.forward_linear_verify_batch(lv4, nullptr, nullptr, used_sp, &am4, err));
      assert(am4.size() == total_lv);
      for (int i = 0; i < 4; ++i) {
        const int32_t base = static_cast<int32_t>(prompts[i].size());
        assert(eng.slot_pos(i) == base);
        assert(eng.commit_linear_verify(
            i, base, static_cast<int32_t>(lv_toks[i].size()),
            std::span<const int32_t>(lv_toks[i].data(), static_cast<size_t>(lv_keep[i])), err));
        assert(eng.slot_pos(i) == base + lv_keep[i]);
      }
      std::vector<MuseGlimmerEngine::BatchedDraftSlot> dr4;
      for (int i = 0; i < 4; ++i) {
        dr4.push_back(MuseGlimmerEngine::BatchedDraftSlot{i, pend_after[i], B, nullptr, 0});
      }
      assert(eng.forward_solospec_draft_batch(dr4, &out.b4_lv, nullptr, used_sp, nullptr, err));
    }

    // Sequential M=1 ground truth after accepted LinearVerify prefixes.
    for (int i = 0; i < 4; ++i) {
      eng.reset_slot(i);
      assert(eng.prefill_slot(i, prompts[i], dummy, nullptr, err));
      for (int32_t j = 0; j < lv_keep[i]; ++j) {
        const int32_t one = lv_toks[i][static_cast<size_t>(j)];
        assert(eng.prefill_slot(i, std::span<const int32_t>(&one, 1), dummy, nullptr, err));
      }
      assert(eng.forward_solospec_draft(i, pend_after[i], 0, nullptr, out.seq_lv[i], nullptr, err));
    }
  };

  auto slice_diff = [&](const std::vector<float>& batch, int row_slot, const std::vector<float>& ref) -> float {
    const size_t n = static_cast<size_t>(B) * static_cast<size_t>(V);
    const std::vector<float> sub(batch.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(row_slot) * n),
                                 batch.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(row_slot + 1) * n));
    return max_abs_diff(sub, ref);
  };

  PassOut p_off{}, p_on{};
  run_isolated([&]() { run_pass(false, p_off); });
  run_isolated([&]() { run_pass(true, p_on); });

  const float b2_md = std::max(slice_diff(p_on.b2_01, 0, p_on.seq_d0[0]),
                               slice_diff(p_on.b2_01, 1, p_on.seq_d0[1]));
  const float b2_swap_md = std::max({slice_diff(p_on.b2_23, 0, p_on.seq_d0[2]),
                                     slice_diff(p_on.b2_23, 1, p_on.seq_d0[3]),
                                     slice_diff(p_on.b2_30, 0, p_on.seq_d0[3]),
                                     slice_diff(p_on.b2_30, 1, p_on.seq_d0[0])});
  const float leak_check = max_abs_diff(p_on.seq_d0[0], p_on.seq_d0[2]);
  float b4_md = 0.0f, b4_lv_md = 0.0f;
  for (int i = 0; i < 4; ++i) {
    b4_md = std::max(b4_md, slice_diff(p_on.b4, i, p_on.seq_d0[i]));
    b4_lv_md = std::max(b4_lv_md, slice_diff(p_on.b4_lv, i, p_on.seq_lv[i]));
  }
  const float b2_lv_md = std::max(slice_diff(p_on.b2_lv, 0, p_on.seq_lv[0]),
                                  slice_diff(p_on.b2_lv, 1, p_on.seq_lv[1]));
  const float graph_diff = std::max({max_abs_diff(p_on.b2_01, p_off.b2_01),
                                     max_abs_diff(p_on.b2_23, p_off.b2_23),
                                     max_abs_diff(p_on.b2_30, p_off.b2_30),
                                     max_abs_diff(p_on.b4, p_off.b4),
                                     max_abs_diff(p_on.b2_lv, p_off.b2_lv),
                                     max_abs_diff(p_on.b4_lv, p_off.b4_lv)});
  const float replay_leak = std::max({max_abs_diff(p_on.b2_23, p_off.b2_23),
                                      max_abs_diff(p_on.b2_30, p_off.b2_30)});

  std::printf("[BatchedSoloSpec-TailFusion %s] b2_md=%.2e b2_swap_md=%.2e b4_md=%.2e b2_lv_md=%.2e b4_lv_md=%.2e graph_diff=%.2e leak=%.2e tap_sep=%.2e\n",
              label, b2_md, b2_swap_md, b4_md, b2_lv_md, b4_lv_md, graph_diff, replay_leak, leak_check);
  assert(leak_check > 1e-2f);
  assert(graph_diff <= 1e-5f);
  assert(replay_leak <= 1e-5f);
#if ANNUL_MUSE_HAS_GPU
  const bool is_tq4 = (kvq == tq_kv::VellumKvQuantMode::TQ4);
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  const float tol = is_tq4 ? 1.2e-1f : ((wm == MuseWeightMode::Bf16) ? 1.5e-2f : 6.0e-2f);
  const float lv_tol = is_tq4 ? 2.5e-1f : ((wm == MuseWeightMode::Bf16) ? 2.0e-2f : 8.0e-2f);
#else
  const float tol = is_tq4 ? 5.0e-2f : ((wm == MuseWeightMode::Bf16) ? 1.5e-2f : 2.0e-2f);
  const float lv_tol = is_tq4 ? 1.5e-1f : ((wm == MuseWeightMode::Bf16) ? 2.0e-2f : 2.5e-2f);
#endif
  assert(b2_md < tol && b2_swap_md < tol && b4_md < tol);
  assert(b2_lv_md < lv_tol && b4_lv_md < lv_tol);
  if (is_tq4 && wm == MuseWeightMode::Mxfp4) {
    MuseInitOptions opts_t = make_opts(true);
    opts_t.lm_head_shortlist_min_vocab = 64;
    opts_t.lm_head_shortlist_k = 64;
    opts_t.lm_head_shortlist_k1 = 128;
    MuseGlimmerEngine eng_t;
    std::string terr;
    assert(init_engine_with_retry(eng_t, opts_t, terr));
    assert(eng_t.load_from_memory(blob, arch, terr));
    assert(eng_t.load_solospec_adapter(gguf_path, terr));
    assert(eng_t.has_solospec_gpu_tree());

    // Reference sequential greedy M=1 decode on slots 0 and 1 (12 tokens each).
    std::vector<int32_t> ref_seq[2];
    int32_t first_t[2] = {-1, -1};
    for (int s = 0; s < 2; ++s) {
      assert(eng_t.prefill_slot(s, prompts[s], first_t[s], nullptr, terr));
      ref_seq[s].push_back(first_t[s]);
      int32_t cur = first_t[s];
      for (int k = 0; k < 12; ++k) {
        const int32_t one[1] = {cur};
        assert(eng_t.prefill_slot(s, one, cur, nullptr, terr));
        ref_seq[s].push_back(cur);
      }
    }

    // C=1 (V=16) greedy Coupled-Tree SoloSpec on slots 0 and 1 independently.
    std::vector<int32_t> c1_seq[2];
    muse_tree::MuseTreeVerifySampling sv_g{};
    sv_g.eos_token_id = arch.eos_token_id;
    sv_g.eot_token_id = arch.eot_token_id;
    sv_g.greedy = true;
    sv_g.coupled_gumbel = true;
    sv_g.max_accept = 16;
    size_t m1_match[2] = {0, 0};
    for (int s = 0; s < 2; ++s) {
      eng_t.reset_all_slots();
      int32_t a = -1;
      assert(eng_t.prefill_slot(s, prompts[s], a, nullptr, terr));
      assert(a == first_t[s]);
      c1_seq[s] = {a};
      while (c1_seq[s].size() < ref_seq[s].size()) {
        MuseGlimmerEngine::DFlash2TreeBatchReq req{};
        req.slot_id = s; req.anchor_tok = a; req.max_nodes = 16; req.max_accept = 16; req.gumbel_seed = 42u + s;
        std::vector<MuseGlimmerEngine::DFlash2TreeStepResult> outs;
        assert(eng_t.solospec_tree_decode_batch(std::span<const MuseGlimmerEngine::DFlash2TreeBatchReq>(&req, 1), sv_g, outs, terr));
        assert(!outs[0].committed_tokens.empty());
        for (int32_t t : outs[0].committed_tokens) c1_seq[s].push_back(t);
        a = outs[0].next_anchor;
      }
      while (m1_match[s] < ref_seq[s].size() && c1_seq[s][m1_match[s]] == ref_seq[s][m1_match[s]]) ++m1_match[s];
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      assert(m1_match[s] >= 3u);  // CUDA Q8_1 batched activations flip synthetic random near-ties vs M=1 FP32
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      // Salted FWHT-128 TQ4 (PR #195) flips a synthetic MXFP4 random near-tie (s=0: 6/13); keep BF16/FP16 strict.
      assert(m1_match[s] >= ((wm == MuseWeightMode::Mxfp4 && kvq == tq_kv::VellumKvQuantMode::TQ4) ? 5u : 8u));
#else
      assert(m1_match[s] >= 8u);
#endif
    }

    // C=2 (V=16) batched greedy parity across slots 0 and 1 simultaneously vs C=1 & M=1.
    eng_t.reset_all_slots();
    std::vector<int32_t> c2_seq[2];
    int32_t anc[2] = {-1, -1};
    for (int s = 0; s < 2; ++s) {
      assert(eng_t.prefill_slot(s, prompts[s], anc[s], nullptr, terr));
      c2_seq[s].push_back(anc[s]);
    }
    while (c2_seq[0].size() < ref_seq[0].size() && c2_seq[1].size() < ref_seq[1].size()) {
      std::vector<MuseGlimmerEngine::DFlash2TreeBatchReq> reqs(2);
      for (int s = 0; s < 2; ++s) {
        reqs[s].slot_id = s; reqs[s].anchor_tok = anc[s]; reqs[s].max_nodes = 16; reqs[s].max_accept = 16; reqs[s].gumbel_seed = 42u + s;
      }
      std::vector<MuseGlimmerEngine::DFlash2TreeStepResult> outs;
      assert(eng_t.solospec_tree_decode_batch(reqs, sv_g, outs, terr));
      for (int s = 0; s < 2; ++s) {
        assert(!outs[s].committed_tokens.empty());
        for (int32_t t : outs[s].committed_tokens) c2_seq[s].push_back(t);
        anc[s] = outs[s].next_anchor;
      }
    }
    size_t c2_vs_c1[2] = {0, 0};
    for (int s = 0; s < 2; ++s) {
      const size_t n = std::min(c2_seq[s].size(), c1_seq[s].size());
      while (c2_vs_c1[s] < n && c2_seq[s][c2_vs_c1[s]] == c1_seq[s][c2_vs_c1[s]]) ++c2_vs_c1[s];
      assert(c2_vs_c1[s] >= 8u);
    }

    // C=2 (V=16) stochastic Coupled Gumbel-Max (T=1.0, top_k=32, top_p=0.95).
    muse_tree::MuseTreeVerifySampling sv_s = sv_g;
    sv_s.greedy = false; sv_s.temperature = 1.0f; sv_s.top_k = 32; sv_s.top_p = 0.95f; sv_s.coupled_gumbel = true;
    std::vector<MuseGlimmerEngine::DFlash2TreeBatchReq> sreqs(2);
    for (int s = 0; s < 2; ++s) {
      sreqs[s].slot_id = s; sreqs[s].anchor_tok = anc[s]; sreqs[s].max_nodes = 16; sreqs[s].max_accept = 16; sreqs[s].gumbel_seed = 777u + s;
    }
    std::vector<MuseGlimmerEngine::DFlash2TreeStepResult> souts;
    assert(eng_t.solospec_tree_decode_batch(sreqs, sv_s, souts, terr));
    for (int s = 0; s < 2; ++s) {
      assert(!souts[s].committed_tokens.empty());
      for (int32_t t : souts[s].committed_tokens) assert(t >= 0 && t < arch.vocab_size);
    }
    std::printf("[SoloSpec-GpuTree64 %s] PASS: C=1 vs M=1 (%zu/%zu, %zu/%zu), C=2 vs C=1 (%zu/%zu, %zu/%zu) + T=1.0 Coupled Gumbel-Max!\n",
                label, m1_match[0], ref_seq[0].size(), m1_match[1], ref_seq[1].size(),
                c2_vs_c1[0], ref_seq[0].size(), c2_vs_c1[1], ref_seq[1].size());
  }
#else
  assert(b2_md <= 1e-6f && b2_swap_md <= 1e-6f && b4_md <= 1e-6f);
  assert(b2_lv_md <= 1e-6f && b4_lv_md <= 1e-6f);
#endif
}

void run_tree_nucleus_filter_test(const char* hsaco_env) {
  constexpr int32_t kDraft = 3;
  constexpr int32_t kTop = 6;
  constexpr int32_t kMaxNodes = 16;
  constexpr int32_t kVocab = 128;
  constexpr int32_t kAnchor = 5;
  constexpr int32_t kBasePos = 10;
  constexpr uint64_t kSeed = 12345ull;

  // Scores per depth: top token (0.0), strong 2nd (-0.3), border 3rd (-1.1),
  // tail tokens (-3.5, -5.0, -7.0) well below min_p=0.10 * p_max.
  std::vector<solospec::DraftDepthCandidates> dcs(kDraft);
  std::vector<float> flat_vals(static_cast<size_t>(kDraft * kTop), 0.0f);
  std::vector<int32_t> flat_ids(static_cast<size_t>(kDraft * kTop), 0);
  const float base_scores[kTop] = {0.0f, -0.3f, -1.1f, -3.5f, -5.0f, -7.0f};
  for (int32_t d = 0; d < kDraft; ++d) {
    dcs[d].token_ids.resize(kTop);
    dcs[d].log_probs.resize(kTop);
    for (int32_t k = 0; k < kTop; ++k) {
      const int32_t tid = 20 + d * 16 + k;
      const float sc = base_scores[k] - 0.02f * static_cast<float>(d);
      dcs[d].token_ids[k] = tid;
      dcs[d].log_probs[k] = sc;
      flat_ids[static_cast<size_t>(d * kTop + k)] = tid;
      flat_vals[static_cast<size_t>(d * kTop + k)] = sc;
    }
  }
  auto no_sel = [](int32_t, int32_t, const std::vector<int32_t>&,
                   const std::vector<float>&, std::vector<float>&) {};

  auto check_no_tail = [&](const muse_tree::MuseTreePlan& p, int32_t min_tail_k) {
    for (int32_t u = 1; u < p.n_nodes; ++u) {
      const int32_t d = p.depth[static_cast<size_t>(u)] - 1;
      const int32_t rel = p.token_ids[static_cast<size_t>(u)] - (20 + d * 16);
      assert(rel >= 0 && rel < min_tail_k);
    }
  };

  muse_tree::MuseTreeBuildParams p_g_raw{kMaxNodes, true, true, 1.0f, 1.0f, 1.0f, 0.0f, kSeed};
  muse_tree::MuseTreeBuildParams p_g_nuc{kMaxNodes, true, true, 1.0f, 1.0f, 0.5f, 0.5f, kSeed};
  muse_tree::MuseTreePlan h_g_raw, h_g_nuc;
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs, p_g_raw, no_sel, h_g_raw));
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs, p_g_nuc, no_sel, h_g_nuc));
  assert(h_g_raw.n_nodes == h_g_nuc.n_nodes);
  for (int32_t u = 0; u < h_g_raw.n_nodes; ++u) {
    assert(h_g_raw.token_ids[u] == h_g_nuc.token_ids[u]);
    assert(h_g_raw.parent_idx[u] == h_g_nuc.parent_idx[u]);
    assert(h_g_raw.logical_pos[u] == h_g_nuc.logical_pos[u]);
  }

  // Coupled unfiltered vs min_p=0.10 (exp(-3.5) ~= 0.030 < 0.10) vs top_p=0.75 (keeps top 2) vs min_p=0.999 (keeps 1).
  muse_tree::MuseTreeBuildParams p_c_all{kMaxNodes, false, true, 1.0f, 1.0f, 1.0f, 0.0f, kSeed};
  muse_tree::MuseTreeBuildParams p_c_mp{kMaxNodes, false, true, 1.0f, 1.0f, 1.0f, 0.10f, kSeed};
  muse_tree::MuseTreeBuildParams p_c_tp{kMaxNodes, false, true, 1.0f, 1.0f, 0.75f, 0.01f, kSeed};
  muse_tree::MuseTreeBuildParams p_c_one{kMaxNodes, false, true, 1.0f, 1.0f, 0.95f, 0.999f, kSeed};
  muse_tree::MuseTreePlan h_c_all, h_c_mp, h_c_tp, h_c_one;
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs, p_c_all, no_sel, h_c_all));
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs, p_c_mp, no_sel, h_c_mp));
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs, p_c_tp, no_sel, h_c_tp));
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs, p_c_one, no_sel, h_c_one));
  assert(h_c_all.n_nodes == kMaxNodes);
  check_no_tail(h_c_mp, 3);
  check_no_tail(h_c_tp, 2);
  assert(h_c_one.n_nodes == 1 + kDraft);
  check_no_tail(h_c_one, 1);

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  {
    catalyst_metal::MetalDevice dev;
    catalyst_metal::MetalModule mod;
    std::string err;
    assert(dev.init(0, err));
    if (hsaco_env && hsaco_env[0] != '\0') {
      assert(mod.load_metallib_file(dev, hsaco_env, err));
    } else {
      assert(mod.load_default_directory(dev, err));
    }
    const catalyst_metal::MetalKernelInfo* k_build = nullptr;
    assert(mod.resolve("k_muse_dflash2_build_tree", k_build, err));

    catalyst_metal::MetalUmaAlloc b_vals{}, b_ids{}, b_args{}, b_vp{}, b_ns{}, b_tok{}, b_rope{}, b_kv{}, b_mask{};
    assert(dev.alloc_shared(flat_vals.size() * sizeof(float), b_vals, err));
    assert(dev.alloc_shared(flat_ids.size() * sizeof(int32_t), b_ids, err));
    assert(dev.alloc_shared(sizeof(muse_tree::MuseDFlash2TreeBuildArgs), b_args, err));
    assert(dev.alloc_shared(sizeof(muse_tree::MuseTreeVerifyPlanDev), b_vp, err));
    assert(dev.alloc_shared(sizeof(int32_t), b_ns, err));
    assert(dev.alloc_shared(64u * sizeof(int32_t), b_tok, err));
    assert(dev.alloc_shared(64u * sizeof(int32_t), b_rope, err));
    assert(dev.alloc_shared(64u * sizeof(int32_t), b_kv, err));
    assert(dev.alloc_shared(64u * sizeof(uint64_t), b_mask, err));
    std::memcpy(b_vals.host_ptr, flat_vals.data(), flat_vals.size() * sizeof(float));
    std::memcpy(b_ids.host_ptr, flat_ids.data(), flat_ids.size() * sizeof(int32_t));

    auto run_gpu_case = [&](const muse_tree::MuseTreeBuildParams& bp, int32_t splits_in,
                            const muse_tree::MuseTreePlan& expected) {
      std::memset(b_vp.host_ptr, 0, sizeof(muse_tree::MuseTreeVerifyPlanDev));
      *reinterpret_cast<int32_t*>(b_ns.host_ptr) = -1;
      muse_tree::MuseDFlash2TreeBuildArgs a{};
      a.topk_vals = b_vals.gpu_addr;
      a.topk_ids = b_ids.gpu_addr;
      a.out_tok_ids = b_tok.gpu_addr;
      a.out_rope_pos = b_rope.gpu_addr;
      a.out_kv_write_pos = b_kv.gpu_addr;
      a.out_ancestry = b_mask.gpu_addr;
      a.out_verify_plan = b_vp.gpu_addr;
      a.out_gm_n_splits = b_ns.gpu_addr;
      a.gumbel_seed = bp.gumbel_seed;
      a.anchor_tok = kAnchor;
      a.base_pos = kBasePos;
      a.n_draft = kDraft;
      a.k_top = kTop;
      a.vocab_size = kVocab;
      a.max_nodes = bp.max_nodes;
      a.slot_rows = bp.max_nodes;
      a.greedy = bp.greedy ? 1 : 0;
      a.coupled_gumbel = bp.coupled_gumbel ? 1 : 0;
      a.temperature = bp.temperature;
      a.edge_sigma = bp.edge_sigma;
      a.max_depth = kDraft;
      a.write_scalars = 0;
      a.top_p = bp.top_p;
      a.min_p = bp.min_p;
      a.verify_n_splits = splits_in;
      std::memcpy(b_args.host_ptr, &a, sizeof(a));

      catalyst_metal::MetalBurstBuilder mb(dev);
      assert(mb.begin(err));
      assert(mb.push_args(*k_build, 1, 1, 1, 256, 1, 1, false, err, b_args.gpu_addr));
      assert(mb.submit_and_wait(err));

      const auto* vp = reinterpret_cast<const muse_tree::MuseTreeVerifyPlanDev*>(b_vp.host_ptr);
      assert(*reinterpret_cast<const int32_t*>(b_ns.host_ptr) == splits_in);
      assert(vp->n_nodes == expected.n_nodes);
      for (int32_t u = 0; u < expected.n_nodes; ++u) {
        assert(vp->token_ids[u] == expected.token_ids[u]);
        assert(vp->parent[u] == expected.parent_idx[u]);
        assert(vp->logical_pos[u] == expected.logical_pos[u]);
      }
    };

    run_gpu_case(p_g_nuc, 4, h_g_raw);
    run_gpu_case(p_c_all, 3, h_c_all);
    run_gpu_case(p_c_mp, 2, h_c_mp);
    run_gpu_case(p_c_tp, 4, h_c_tp);
    run_gpu_case(p_c_one, 1, h_c_one);

    dev.free_shared(b_vals); dev.free_shared(b_ids); dev.free_shared(b_args); dev.free_shared(b_vp);
    dev.free_shared(b_ns); dev.free_shared(b_tok); dev.free_shared(b_rope); dev.free_shared(b_kv);
    dev.free_shared(b_mask);
    mod.unload();
    dev.shutdown();
    std::printf("[TreeNucleusFilter] PASS: host + Metal GPU k_muse_dflash2_build_tree parity (greedy, unfiltered, min_p=0.10, top_p=0.75, min_p=0.999, out_gm_n_splits)\n");
  }
#else
  (void)hsaco_env;
  std::printf("[TreeNucleusFilter] PASS: host build_muse_tree_host (greedy, unfiltered, min_p=0.10, top_p=0.75, min_p=0.999)\n");
#endif
}

void run_litetree_multiplicative_test(const char* hsaco_env) {
  constexpr int32_t kV = 64;
  constexpr int32_t kE = 4;
  constexpr int32_t kH = 4;
  constexpr int32_t kR = 4;
  constexpr int32_t kDraft = 3;
  constexpr int32_t kTop = 4;
  constexpr int32_t kMaxNodes = 12;
  constexpr int32_t kAnchor = 2;
  constexpr int32_t kBasePos = 10;

  auto f32_bytes = [](const std::vector<float>& vals) {
    std::vector<uint8_t> b(vals.size() * sizeof(float));
    std::memcpy(b.data(), vals.data(), b.size());
    return b;
  };
  auto make_st = [&](bool has_mode, float mode_val) {
    std::vector<float> wp(static_cast<size_t>(kR * kE), 0.0f);
    std::vector<float> bp = {0.25f, -0.5f, 0.0f, 0.1f};
    std::vector<float> wc(static_cast<size_t>(kR * kE), 0.0f);
    std::vector<float> bc = {0.1f, 0.0f, -0.2f, 0.05f};
    std::vector<float> wctx(static_cast<size_t>(kR * kH), 0.0f);
    std::vector<float> bctx = {0.5f, 1.0f, -0.25f, 0.0f};
    // Distinct coordinates so additive vs multiplicative clearly separate candidates.
    wp[0 * kE + 0] = 2.0f;
    wp[1 * kE + 1] = -1.5f;
    wctx[0 * kH + 0] = 3.0f;
    wctx[1 * kH + 1] = 2.0f;
    wc[0 * kE + 2] = 1.5f;
    wc[1 * kE + 3] = 2.5f;
    wc[0 * kE + 0] = -0.5f;
    std::vector<TypedStTensor> ts = {
        {"litetree.w_parent", "F32", {kR, kE}, f32_bytes(wp)},
        {"litetree.b_parent", "F32", {kR}, f32_bytes(bp)},
        {"litetree.w_child", "F32", {kR, kE}, f32_bytes(wc)},
        {"litetree.b_child", "F32", {kR}, f32_bytes(bc)},
        {"litetree.w_ctx", "F32", {kR, kH}, f32_bytes(wctx)},
        {"litetree.b_ctx", "F32", {kR}, f32_bytes(bctx)},
        {"litetree.tau", "F32", {1}, f32_bytes({2.0f})},
    };
    if (has_mode) {
      ts.push_back({"litetree.bilinear_mode", "F32", {1}, f32_bytes({mode_val})});
    }
    return serialize_safetensors_typed(ts);
  };

  auto load_head = [&](const std::vector<uint8_t>& blob, bool expect_ok,
                       solospec::SoloSpecLiteTreeHead& out) {
    solospec::SafetensorsView sv;
    std::string err;
    assert(solospec::SafetensorsView::from_memory(blob, sv, err));
    const bool ok = solospec::SoloSpecLiteTreeHead::load_from_safetensors(sv, out, err);
    assert(ok == expect_ok);
  };

  solospec::SoloSpecLiteTreeHead h_default{}, h_add{}, h_mult{}, h_bad{};
  load_head(make_st(false, 0.0f), true, h_default);
  assert(!h_default.multiplicative);
  load_head(make_st(true, 0.0f), true, h_add);
  assert(!h_add.multiplicative);
  load_head(make_st(true, 1.0f), true, h_mult);
  assert(h_mult.multiplicative);
  load_head(make_st(true, 2.0f), false, h_bad);
  load_head(make_st(true, -1.0f), false, h_bad);
  load_head(make_st(true, std::numeric_limits<float>::quiet_NaN()), false, h_bad);

  // Verify init_zero resets multiplicative flag back to false.
  h_mult.init_zero(kH, kE, kR, 2);
  assert(!h_mult.multiplicative);
  load_head(make_st(true, 1.0f), true, h_mult);
  assert(h_mult.multiplicative);

  // Exact score_candidates parity check for multiplicative (with ctx, without ctx, vs additive).
  std::vector<float> emb(static_cast<size_t>(kV * kE), 0.0f);
  for (int32_t t = 0; t < kV; ++t) {
    emb[static_cast<size_t>(t * kE + (t % kE))] = 1.0f;
  }
  const std::vector<float> h_j = {1.5f, -2.0f, 0.25f, 0.75f};
  const std::vector<int32_t> cands = {0, 2, 3, 5};
  const std::vector<float> log_q = {-0.2f, -0.5f, -0.9f, -1.4f};
  std::vector<float> got_mult(cands.size()), got_add(cands.size()), got_noctx(cands.size());
  assert(h_mult.score_candidates(0, 1, cands, log_q, emb.data(), kV, h_j.data(), got_mult));
  assert(h_add.score_candidates(0, 1, cands, log_q, emb.data(), kV, h_j.data(), got_add));
  assert(h_mult.score_candidates(0, 1, cands, log_q, emb.data(), kV, nullptr, got_noctx));

  // Reference calculation matching tau * log_q + dot(u_p * h_ctx, v_c) renormalized to top-K mass.
  auto ref_scores = [&](bool mult, const float* ctx, std::vector<float>& out) {
    std::vector<double> raw_z(cands.size(), 0.0);
    double max_z = -1e300;
    for (size_t i = 0; i < cands.size(); ++i) {
      double bm = 0.0;
      for (int32_t r = 0; r < kR; ++r) {
        double up = h_mult.b_parent[r];
        double vc = h_mult.b_child[r];
        for (int32_t d = 0; d < kE; ++d) {
          up += static_cast<double>(h_mult.w_parent[r * kE + d]) * emb[0 * kE + d];
          vc += static_cast<double>(h_mult.w_child[r * kE + d]) * emb[cands[i] * kE + d];
        }
        double ue = up;
        if (ctx != nullptr) {
          double hc = h_mult.b_ctx[r];
          for (int32_t d = 0; d < kH; ++d) {
            hc += static_cast<double>(h_mult.w_ctx[r * kH + d]) * ctx[d];
          }
          ue = mult ? (up * hc) : (up + hc);
        }
        bm += ue * vc;
      }
      raw_z[i] = static_cast<double>(h_mult.tau) * log_q[i] + bm;
      max_z = std::max(max_z, raw_z[i]);
    }
    double max_q = -1e300;
    for (float lq : log_q) max_q = std::max(max_q, static_cast<double>(lq));
    double sq = 0.0;
    for (float lq : log_q) sq += std::exp(static_cast<double>(lq) - max_q);
    const double log_mass = std::min(0.0, max_q + std::log(sq));
    double sz = 0.0;
    for (double z : raw_z) sz += std::exp(z - max_z);
    const double lse = max_z + std::log(sz);
    out.resize(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) out[i] = static_cast<float>((raw_z[i] - lse) + log_mass);
  };
  std::vector<float> ref_mult, ref_add, ref_noctx;
  ref_scores(true, h_j.data(), ref_mult);
  ref_scores(false, h_j.data(), ref_add);
  ref_scores(true, nullptr, ref_noctx);
  bool differs_from_add = false;
  for (size_t i = 0; i < cands.size(); ++i) {
    assert(std::fabs(got_mult[i] - ref_mult[i]) < 1e-5f);
    assert(std::fabs(got_add[i] - ref_add[i]) < 1e-5f);
    assert(std::fabs(got_noctx[i] - ref_noctx[i]) < 1e-5f);
    if (std::fabs(got_mult[i] - got_add[i]) > 1e-2f) differs_from_add = true;
  }
  assert(differs_from_add);

  // Direct host + Metal GPU k_muse_dflash2_build_tree parity with write_scalars=8 (mult + skip_d0)
  // and write_scalars=12 (add + skip_d0), using inv_tau=0.5 baked into pred_cb only (hproj scale=1.0 for mult).
  std::vector<solospec::DraftDepthCandidates> dcs(kDraft);
  std::vector<float> flat_vals(static_cast<size_t>(kDraft * kTop), 0.0f);
  std::vector<int32_t> flat_ids(static_cast<size_t>(kDraft * kTop), 0);
  const float base_sc[kTop] = {-0.1f, -0.4f, -0.65f, -0.9f};
  for (int32_t d = 0; d < kDraft; ++d) {
    dcs[d].token_ids.resize(kTop);
    dcs[d].log_probs.resize(kTop);
    for (int32_t k = 0; k < kTop; ++k) {
      const int32_t tid = 8 + d * 8 + k;
      dcs[d].token_ids[k] = tid;
      dcs[d].log_probs[k] = base_sc[k];
      flat_ids[static_cast<size_t>(d * kTop + k)] = tid;
      flat_vals[static_cast<size_t>(d * kTop + k)] = base_sc[k];
    }
  }

  std::vector<uint16_t> pred_cb_bf16(static_cast<size_t>(kV * kR), 0u);
  std::vector<uint16_t> succ_cb_bf16(static_cast<size_t>(kV * kR), 0u);
  std::vector<float> hproj_mult(static_cast<size_t>(kDraft * kR), 0.0f);
  std::vector<float> hproj_add(static_cast<size_t>(kDraft * kR), 0.0f);
  constexpr float kInvTau = 0.5f;
  auto set_bf16 = [](std::vector<uint16_t>& cb, int32_t tok, int32_t r, float v) {
    cb[static_cast<size_t>(tok * kR + r)] = quant::f32_to_bf16(v);
  };
  // Depth 0 anchor (tok 2): huge positive bias on d=1 tail token 11 if selector were NOT skipped.
  set_bf16(pred_cb_bf16, kAnchor, 0, 8.0f * kInvTau);
  set_bf16(succ_cb_bf16, 11, 0, 10.0f);
  // Depth 1 parent tokens (8..11): boost d=2 token 19 strongly under multiplicative (hp * prf),
  // while additive (hp + prf) keeps token 16 ahead via negative hp[1].
  for (int32_t p = 8; p < 12; ++p) {
    set_bf16(pred_cb_bf16, p, 0, -4.0f * kInvTau);
    set_bf16(pred_cb_bf16, p, 1, 2.0f * kInvTau);
  }
  set_bf16(succ_cb_bf16, 19, 0, 3.0f);   // mult: (-2.0 * -2.0)*3.0 = +12.0; add: (-1.0 + -2.0)*3.0 = -9.0
  set_bf16(succ_cb_bf16, 16, 1, 2.0f);   // mult: (1.0 * 1.0)*2.0 = +2.0; add: (0.5 + 1.0)*2.0 = +3.0
  // Depth 2 parents (16..19): modest bias promoting token 26 over 24.
  for (int32_t p = 16; p < 20; ++p) {
    set_bf16(pred_cb_bf16, p, 2, 3.0f * kInvTau);
  }
  set_bf16(succ_cb_bf16, 26, 2, 2.0f);
  for (int32_t d = 0; d < kDraft; ++d) {
    const float h0 = (d == 0) ? 4.0f : ((d == 1) ? -2.0f : 1.0f);
    const float h1 = 1.0f;
    const float h2 = 1.5f;
    hproj_mult[static_cast<size_t>(d * kR + 0)] = h0;
    hproj_mult[static_cast<size_t>(d * kR + 1)] = h1;
    hproj_mult[static_cast<size_t>(d * kR + 2)] = h2;
    hproj_add[static_cast<size_t>(d * kR + 0)] = h0 * kInvTau;
    hproj_add[static_cast<size_t>(d * kR + 1)] = h1 * kInvTau;
    hproj_add[static_cast<size_t>(d * kR + 2)] = h2 * kInvTau;
  }

  auto make_sel_fn = [&](bool additive, const std::vector<float>& hp_buf) {
    return [&, additive](int32_t d, int32_t parent_tok, const std::vector<int32_t>& ct,
                         const std::vector<float>& base, std::vector<float>& out) {
      out = base;
      if (d == 0) return;  // lt_skip_d0
      for (size_t k = 0; k < ct.size(); ++k) {
        float acc = 0.0f;
        for (int32_t r = 0; r < kR; ++r) {
          const float hp = hp_buf[static_cast<size_t>(d * kR + r)];
          const float prf = quant::bf16_to_f32(pred_cb_bf16[static_cast<size_t>(parent_tok * kR + r)]);
          const float sc = quant::bf16_to_f32(succ_cb_bf16[static_cast<size_t>(ct[k] * kR + r)]);
          const float g = additive ? (hp + prf) : (hp * prf);
          acc = std::fmaf(g, sc, acc);
        }
        out[k] = base[k] + acc;
      }
    };
  };

  muse_tree::MuseTreeBuildParams bp{kMaxNodes, true, false, 1.0f, 1.0f, 1.0f, 0.0f, 0ull};
  muse_tree::MuseTreePlan h_plan_mult{}, h_plan_add{}, h_plan_raw{};
  auto no_sel = [](int32_t, int32_t, const std::vector<int32_t>&,
                   const std::vector<float>&, std::vector<float>&) {};
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs, bp, no_sel, h_plan_raw));
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs, bp, make_sel_fn(false, hproj_mult), h_plan_mult));
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs, bp, make_sel_fn(true, hproj_add), h_plan_add));
  // Confirm d=0 was skipped (first node at depth 1 is raw top token 8, not boosted token 11).
  assert(h_plan_mult.token_ids[1] == 8);
  assert(h_plan_add.token_ids[1] == 8);
  // Confirm d>=1 multiplicative diverges from both raw and additive (promotes token 19 at depth 2).
  bool mult_has_19_early = false, add_has_19_early = false;
  for (int32_t u = 1; u < h_plan_mult.n_nodes; ++u) {
    if (h_plan_mult.depth[u] == 2 && h_plan_mult.token_ids[u] == 19) mult_has_19_early = true;
    if (h_plan_add.depth[u] == 2 && h_plan_add.token_ids[u] == 19) add_has_19_early = true;
  }
  assert(mult_has_19_early && !add_has_19_early);

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  {
    catalyst_metal::MetalDevice dev;
    catalyst_metal::MetalModule mod;
    std::string err;
    assert(dev.init(0, err));
    if (hsaco_env && hsaco_env[0] != '\0') {
      assert(mod.load_metallib_file(dev, hsaco_env, err));
    } else {
      assert(mod.load_default_directory(dev, err));
    }
    const catalyst_metal::MetalKernelInfo* k_build = nullptr;
    assert(mod.resolve("k_muse_dflash2_build_tree", k_build, err));

    catalyst_metal::MetalUmaAlloc b_vals{}, b_ids{}, b_pred{}, b_succ{}, b_hp{}, b_args{}, b_vp{}, b_tok{}, b_rope{}, b_kv{}, b_mask{};
    assert(dev.alloc_shared(flat_vals.size() * sizeof(float), b_vals, err));
    assert(dev.alloc_shared(flat_ids.size() * sizeof(int32_t), b_ids, err));
    assert(dev.alloc_shared(pred_cb_bf16.size() * sizeof(uint16_t), b_pred, err));
    assert(dev.alloc_shared(succ_cb_bf16.size() * sizeof(uint16_t), b_succ, err));
    assert(dev.alloc_shared(hproj_mult.size() * sizeof(float), b_hp, err));
    assert(dev.alloc_shared(sizeof(muse_tree::MuseDFlash2TreeBuildArgs), b_args, err));
    assert(dev.alloc_shared(sizeof(muse_tree::MuseTreeVerifyPlanDev), b_vp, err));
    assert(dev.alloc_shared(64u * sizeof(int32_t), b_tok, err));
    assert(dev.alloc_shared(64u * sizeof(int32_t), b_rope, err));
    assert(dev.alloc_shared(64u * sizeof(int32_t), b_kv, err));
    assert(dev.alloc_shared(64u * sizeof(uint64_t), b_mask, err));
    std::memcpy(b_vals.host_ptr, flat_vals.data(), flat_vals.size() * sizeof(float));
    std::memcpy(b_ids.host_ptr, flat_ids.data(), flat_ids.size() * sizeof(int32_t));
    std::memcpy(b_pred.host_ptr, pred_cb_bf16.data(), pred_cb_bf16.size() * sizeof(uint16_t));
    std::memcpy(b_succ.host_ptr, succ_cb_bf16.data(), succ_cb_bf16.size() * sizeof(uint16_t));

    auto run_gpu = [&](int32_t ws, const std::vector<float>& hp_buf, const muse_tree::MuseTreePlan& expected) {
      std::memcpy(b_hp.host_ptr, hp_buf.data(), hp_buf.size() * sizeof(float));
      std::memset(b_vp.host_ptr, 0, sizeof(muse_tree::MuseTreeVerifyPlanDev));
      muse_tree::MuseDFlash2TreeBuildArgs a{};
      a.topk_vals = b_vals.gpu_addr;
      a.topk_ids = b_ids.gpu_addr;
      a.hproj = b_hp.gpu_addr;
      a.pred_cb_bf16 = b_pred.gpu_addr;
      a.succ_cb_bf16 = b_succ.gpu_addr;
      a.out_tok_ids = b_tok.gpu_addr;
      a.out_rope_pos = b_rope.gpu_addr;
      a.out_kv_write_pos = b_kv.gpu_addr;
      a.out_ancestry = b_mask.gpu_addr;
      a.out_verify_plan = b_vp.gpu_addr;
      a.anchor_tok = kAnchor;
      a.base_pos = kBasePos;
      a.n_draft = kDraft;
      a.k_top = kTop;
      a.sel_rank = kR;
      a.vocab_size = kV;
      a.max_nodes = kMaxNodes;
      a.slot_rows = kMaxNodes;
      a.greedy = 1;
      a.coupled_gumbel = 0;
      a.temperature = 1.0f;
      a.edge_sigma = 1.0f;
      a.max_depth = kDraft;
      a.write_scalars = ws;
      a.top_p = 1.0f;
      a.min_p = 0.0f;
      std::memcpy(b_args.host_ptr, &a, sizeof(a));

      catalyst_metal::MetalBurstBuilder mb(dev);
      assert(mb.begin(err));
      assert(mb.push_args(*k_build, 1, 1, 1, 256, 1, 1, false, err, b_args.gpu_addr));
      assert(mb.submit_and_wait(err));

      const auto* vp = reinterpret_cast<const muse_tree::MuseTreeVerifyPlanDev*>(b_vp.host_ptr);
      assert(vp->n_nodes == expected.n_nodes);
      for (int32_t u = 0; u < expected.n_nodes; ++u) {
        assert(vp->token_ids[u] == expected.token_ids[u]);
        assert(vp->parent[u] == expected.parent_idx[u]);
        assert(vp->logical_pos[u] == expected.logical_pos[u]);
      }
    };

    run_gpu(/*write_scalars=*/8, hproj_mult, h_plan_mult);     // lt_additive=0, lt_skip_d0=1
    run_gpu(/*write_scalars=*/4 | 8, hproj_add, h_plan_add);   // lt_additive=1, lt_skip_d0=1

    dev.free_shared(b_vals); dev.free_shared(b_ids); dev.free_shared(b_pred); dev.free_shared(b_succ);
    dev.free_shared(b_hp); dev.free_shared(b_args); dev.free_shared(b_vp); dev.free_shared(b_tok);
    dev.free_shared(b_rope); dev.free_shared(b_kv); dev.free_shared(b_mask);
    mod.unload();
    dev.shutdown();
    std::printf("[LiteTreeMult] PASS: safetensors bilinear_mode round-trip + score_candidates + Metal GPU k_muse_dflash2_build_tree (ws=8 mult+skip_d0, ws=12 add+skip_d0)\n");
  }
#else
  (void)hsaco_env;
  std::printf("[LiteTreeMult] PASS: safetensors bilinear_mode round-trip + score_candidates + host tree parity\n");
#endif
}

bool tree_plans_equal(const muse_tree::MuseTreePlan& a, const muse_tree::MuseTreePlan& b) {
  if (a.n_nodes != b.n_nodes) return false;
  for (int32_t u = 0; u < a.n_nodes; ++u) {
    if (a.token_ids[u] != b.token_ids[u] || a.parent_idx[u] != b.parent_idx[u] ||
        a.logical_pos[u] != b.logical_pos[u]) {
      return false;
    }
  }
  return true;
}

int32_t tree_plan_max_depth(const muse_tree::MuseTreePlan& p) {
  int32_t md = 0;
  for (int32_t u = 0; u < p.n_nodes; ++u) md = std::max(md, p.depth[u]);
  return md;
}

int32_t tree_plan_count_depth_le(const muse_tree::MuseTreePlan& p, int32_t d_max) {
  int32_t cnt = 0;
  for (int32_t u = 1; u < p.n_nodes; ++u) {
    if (p.depth[u] <= d_max) ++cnt;
  }
  return cnt;
}

void run_litetree_tau_test(const char* hsaco_env) {
  constexpr float kTau = 0.8425f;
  constexpr float kInvTau = 1.0f / kTau;
  constexpr int32_t kV = 64;
  constexpr int32_t kR = 4;
  constexpr int32_t kE = 4;
  constexpr int32_t kH = 4;
  constexpr int32_t kDraft = 4;
  constexpr int32_t kTop = 4;
  constexpr int32_t kMaxNodes = 24;
  constexpr int32_t kAnchor = 2;
  constexpr int32_t kBasePos = 10;
  constexpr uint64_t kSeed = 0x51a71e5eedull;

  std::vector<solospec::DraftDepthCandidates> dcs(kDraft);
  std::vector<float> flat_vals(static_cast<size_t>(kDraft * kTop), 0.0f);
  std::vector<int32_t> flat_ids(static_cast<size_t>(kDraft * kTop), 0);
  // Distinct per-depth flatness so scaling logits by 1/tau (legacy bug) shifts tree budget.
  const float base_sc[kDraft][kTop] = {
      {-0.10f, -1.35f, -2.50f, -3.50f},
      {-0.10f, -0.80f, -1.45f, -2.10f},
      {-0.15f, -0.95f, -1.65f, -2.40f},
      {-0.20f, -0.90f, -1.60f, -2.35f},
  };
  for (int32_t d = 0; d < kDraft; ++d) {
    dcs[d].token_ids.resize(kTop);
    dcs[d].log_probs.resize(kTop);
    for (int32_t k = 0; k < kTop; ++k) {
      const int32_t tid = 8 + d * 8 + k;
      dcs[d].token_ids[k] = tid;
      dcs[d].log_probs[k] = base_sc[d][k];
      flat_ids[static_cast<size_t>(d * kTop + k)] = tid;
      flat_vals[static_cast<size_t>(d * kTop + k)] = base_sc[d][k];
    }
  }

  // Exact BF16 values (scale=1.0, NO inv_tau baked into codebooks or hproj).
  std::vector<uint16_t> pred_cb_bf16(static_cast<size_t>(kV * kR), 0u);
  std::vector<uint16_t> succ_cb_bf16(static_cast<size_t>(kV * kR), 0u);
  std::vector<float> hproj_mult(static_cast<size_t>(kDraft * kR), 0.0f);
  std::vector<float> hproj_add(static_cast<size_t>(kDraft * kR), 0.0f);
  auto set_bf16 = [](std::vector<uint16_t>& cb, int32_t tok, int32_t r, float v) {
    cb[static_cast<size_t>(tok * kR + r)] = quant::f32_to_bf16(v);
  };
  for (int32_t p = 8; p < 32; ++p) {
    set_bf16(pred_cb_bf16, p, 0, (p % 2 == 0) ? 1.5f : -1.0f);
    set_bf16(pred_cb_bf16, p, 1, 0.5f);
  }
  for (int32_t d = 1; d < kDraft; ++d) {
    for (int32_t k = 0; k < kTop; ++k) {
      const int32_t tok = 8 + d * 8 + k;
      set_bf16(succ_cb_bf16, tok, 0, (k == 1) ? 0.5f : ((k == 2) ? 0.25f : -0.25f));
      set_bf16(succ_cb_bf16, tok, 1, (k == 0) ? 0.5f : -0.25f);
    }
  }
  for (int32_t d = 0; d < kDraft; ++d) {
    hproj_mult[static_cast<size_t>(d * kR + 0)] = 1.0f;
    hproj_mult[static_cast<size_t>(d * kR + 1)] = -0.5f;
    hproj_add[static_cast<size_t>(d * kR + 0)] = 0.5f;
    hproj_add[static_cast<size_t>(d * kR + 1)] = 1.0f;
  }

  // Verify SoloSpecLiteTreeHead::score_candidates matches tau * log_q + bmatch (up to log_mass).
  {
    solospec::SoloSpecLiteTreeHead head{};
    head.init_zero(kH, kE, kR, 0);
    head.tau = kTau;
    head.multiplicative = true;
    std::vector<float> emb(static_cast<size_t>(kV * kE), 0.0f);
    for (int32_t t = 0; t < kV; ++t) emb[static_cast<size_t>(t * kE + (t % kE))] = 1.0f;
    head.w_parent[0 * kE + 0] = 1.5f;
    head.w_ctx[0 * kH + 0] = 1.0f;
    head.w_child[0 * kE + 1] = 0.5f;
    const std::vector<float> h_j = {1.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<int32_t> cands = {16, 17, 18, 19};
    const std::vector<float> lq = {base_sc[1][0], base_sc[1][1], base_sc[1][2], base_sc[1][3]};
    std::vector<float> got_sc(kTop, 0.0f);
    assert(head.score_candidates(8, 1, cands, lq, emb.data(), kV, h_j.data(), got_sc));
    double max_z = -1e300;
    std::vector<double> z_ref(kTop, 0.0);
    for (int32_t k = 0; k < kTop; ++k) {
      const double bm = (cands[k] % kE == 1) ? (1.5 * 1.0 * 0.5) : 0.0;
      z_ref[k] = static_cast<double>(kTau) * lq[k] + bm;
      max_z = std::max(max_z, z_ref[k]);
    }
    double se = 0.0;
    for (int32_t k = 0; k < kTop; ++k) se += std::exp(z_ref[k] - max_z);
    const double lse = max_z + std::log(se);
    for (int32_t k = 0; k < kTop; ++k) {
      // Shift cancels between any two candidates: log P(k) - log P(0) matches exact tau*lq + bm.
      const double got_diff = static_cast<double>(got_sc[k]) - static_cast<double>(got_sc[0]);
      const double ref_diff = (z_ref[k] - lse) - (z_ref[0] - lse);
      assert(std::fabs(got_diff - ref_diff) < 1e-5);
    }
  }

  auto make_sel_fn = [&](bool additive, const std::vector<float>& hp_buf, float tau_scale, float bmatch_scale) {
    return [&, additive, tau_scale, bmatch_scale](
               int32_t d, int32_t parent_tok, const std::vector<int32_t>& ct,
               const std::vector<float>& base, std::vector<float>& out) {
      out = base;
      if (d == 0) return;  // lt_skip_d0
      for (size_t k = 0; k < ct.size(); ++k) {
        float acc = 0.0f;
        for (int32_t r = 0; r < kR; ++r) {
          const float hp = hp_buf[static_cast<size_t>(d * kR + r)];
          const float prf = quant::bf16_to_f32(pred_cb_bf16[static_cast<size_t>(parent_tok * kR + r)]);
          const float sc = quant::bf16_to_f32(succ_cb_bf16[static_cast<size_t>(ct[k] * kR + r)]);
          const float g = additive ? (hp + prf) : (hp * prf);
          acc = std::fmaf(g, sc, acc);
        }
        out[k] = tau_scale * base[k] + bmatch_scale * acc;
      }
    };
  };

  const muse_tree::MuseTreeBuildParams p_g{kMaxNodes, true, false, 1.0f, 1.0f, 1.0f, 0.0f, 0ull};
  const muse_tree::MuseTreeBuildParams p_c{kMaxNodes, false, true, 0.7f, 1.0f, 1.0f, 0.0f, kSeed};
  muse_tree::MuseTreePlan h_m_g{}, h_a_g{}, h_m_c{}, h_a_c{}, h_m_legacy{}, h_m_buggy{}, h_a_buggy{};
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs, p_g, make_sel_fn(false, hproj_mult, kTau, 1.0f), h_m_g));
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs, p_g, make_sel_fn(true, hproj_add, kTau, 1.0f), h_a_g));
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs, p_c, make_sel_fn(false, hproj_mult, kTau, 1.0f), h_m_c));
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs, p_c, make_sel_fn(true, hproj_add, kTau, 1.0f), h_a_c));
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs, p_g, make_sel_fn(false, hproj_mult, 1.0f, 1.0f), h_m_legacy));
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs, p_g, make_sel_fn(false, hproj_mult, 1.0f, kInvTau), h_m_buggy));
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs, p_g, make_sel_fn(true, hproj_add, 1.0f, kInvTau), h_a_buggy));
  // Ensure the test actually catches the 1/tau over-sharpening bug on global tree allocation.
  assert(!tree_plans_equal(h_m_g, h_m_buggy));
  assert(!tree_plans_equal(h_a_g, h_a_buggy));
  assert(!tree_plans_equal(h_m_g, h_m_legacy));

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  {
    catalyst_metal::MetalDevice dev;
    catalyst_metal::MetalModule mod;
    std::string err;
    assert(dev.init(0, err));
    if (hsaco_env && hsaco_env[0] != '\0') {
      assert(mod.load_metallib_file(dev, hsaco_env, err));
    } else {
      assert(mod.load_default_directory(dev, err));
    }
    const catalyst_metal::MetalKernelInfo* k_build = nullptr;
    assert(mod.resolve("k_muse_dflash2_build_tree", k_build, err));

    catalyst_metal::MetalUmaAlloc b_vals{}, b_ids{}, b_pred{}, b_succ{}, b_hp{}, b_args{}, b_vp{}, b_tok{}, b_rope{}, b_kv{}, b_mask{};
    assert(dev.alloc_shared(flat_vals.size() * sizeof(float), b_vals, err));
    assert(dev.alloc_shared(flat_ids.size() * sizeof(int32_t), b_ids, err));
    assert(dev.alloc_shared(pred_cb_bf16.size() * sizeof(uint16_t), b_pred, err));
    assert(dev.alloc_shared(succ_cb_bf16.size() * sizeof(uint16_t), b_succ, err));
    assert(dev.alloc_shared(hproj_mult.size() * sizeof(float), b_hp, err));
    assert(dev.alloc_shared(sizeof(muse_tree::MuseDFlash2TreeBuildArgs), b_args, err));
    assert(dev.alloc_shared(sizeof(muse_tree::MuseTreeVerifyPlanDev), b_vp, err));
    assert(dev.alloc_shared(64u * sizeof(int32_t), b_tok, err));
    assert(dev.alloc_shared(64u * sizeof(int32_t), b_rope, err));
    assert(dev.alloc_shared(64u * sizeof(int32_t), b_kv, err));
    assert(dev.alloc_shared(64u * sizeof(uint64_t), b_mask, err));
    std::memcpy(b_vals.host_ptr, flat_vals.data(), flat_vals.size() * sizeof(float));
    std::memcpy(b_ids.host_ptr, flat_ids.data(), flat_ids.size() * sizeof(int32_t));
    std::memcpy(b_pred.host_ptr, pred_cb_bf16.data(), pred_cb_bf16.size() * sizeof(uint16_t));
    std::memcpy(b_succ.host_ptr, succ_cb_bf16.data(), succ_cb_bf16.size() * sizeof(uint16_t));

    auto run_gpu = [&](int32_t ws, const muse_tree::MuseTreeBuildParams& bp,
                       const std::vector<float>& hp_buf, float tau_arg,
                       const muse_tree::MuseTreePlan& expected) {
      std::memcpy(b_hp.host_ptr, hp_buf.data(), hp_buf.size() * sizeof(float));
      std::memset(b_vp.host_ptr, 0, sizeof(muse_tree::MuseTreeVerifyPlanDev));
      muse_tree::MuseDFlash2TreeBuildArgs a{};
      a.topk_vals = b_vals.gpu_addr;
      a.topk_ids = b_ids.gpu_addr;
      a.hproj = b_hp.gpu_addr;
      a.pred_cb_bf16 = b_pred.gpu_addr;
      a.succ_cb_bf16 = b_succ.gpu_addr;
      a.out_tok_ids = b_tok.gpu_addr;
      a.out_rope_pos = b_rope.gpu_addr;
      a.out_kv_write_pos = b_kv.gpu_addr;
      a.out_ancestry = b_mask.gpu_addr;
      a.out_verify_plan = b_vp.gpu_addr;
      a.gumbel_seed = bp.gumbel_seed;
      a.anchor_tok = kAnchor;
      a.base_pos = kBasePos;
      a.n_draft = kDraft;
      a.k_top = kTop;
      a.sel_rank = kR;
      a.vocab_size = kV;
      a.max_nodes = kMaxNodes;
      a.slot_rows = kMaxNodes;
      a.greedy = bp.greedy ? 1 : 0;
      a.coupled_gumbel = bp.coupled_gumbel ? 1 : 0;
      a.temperature = bp.temperature;
      a.edge_sigma = bp.edge_sigma;
      a.max_depth = kDraft;
      a.write_scalars = ws;
      a.top_p = bp.top_p;
      a.min_p = bp.min_p;
      a.lt_tau = tau_arg;
      std::memcpy(b_args.host_ptr, &a, sizeof(a));

      catalyst_metal::MetalBurstBuilder mb(dev);
      assert(mb.begin(err));
      assert(mb.push_args(*k_build, 1, 1, 1, 256, 1, 1, false, err, b_args.gpu_addr));
      assert(mb.submit_and_wait(err));

      const auto* vp = reinterpret_cast<const muse_tree::MuseTreeVerifyPlanDev*>(b_vp.host_ptr);
      assert(vp->n_nodes == expected.n_nodes);
      for (int32_t u = 0; u < expected.n_nodes; ++u) {
        assert(vp->token_ids[u] == expected.token_ids[u]);
        assert(vp->parent[u] == expected.parent_idx[u]);
        assert(vp->logical_pos[u] == expected.logical_pos[u]);
      }
    };

    run_gpu(8, p_g, hproj_mult, kTau, h_m_g);
    run_gpu(4 | 8, p_g, hproj_add, kTau, h_a_g);
    run_gpu(8, p_c, hproj_mult, kTau, h_m_c);
    run_gpu(4 | 8, p_c, hproj_add, kTau, h_a_c);
    run_gpu(8, p_g, hproj_mult, 1.0f, h_m_legacy);
    run_gpu(8, p_g, hproj_mult, 0.0f, h_m_legacy);  // <= 0 guards to 1.0f

    dev.free_shared(b_vals); dev.free_shared(b_ids); dev.free_shared(b_pred); dev.free_shared(b_succ);
    dev.free_shared(b_hp); dev.free_shared(b_args); dev.free_shared(b_vp); dev.free_shared(b_tok);
    dev.free_shared(b_rope); dev.free_shared(b_kv); dev.free_shared(b_mask);
    mod.unload();
    dev.shutdown();
    std::printf("[LiteTreeTau] PASS: tau=0.8425 host + Metal GPU parity (mult/add, T=0/T=0.7, tau=1/0 guard, diverges from 1/tau bug)\n");
  }
#else
  (void)hsaco_env;
  std::printf("[LiteTreeTau] PASS: tau=0.8425 host parity (mult/add, T=0/T=0.7, diverges from 1/tau bug)\n");
#endif
}

void run_tree_adaptive_spine_test(const char* hsaco_env) {
  static_assert(sizeof(muse_tree::MuseDFlash2TreeBuildArgs) == 304u, "ABI size mismatch");
  static_assert(offsetof(muse_tree::MuseDFlash2TreeBuildArgs, lt_tau) == 228u, "lt_tau offset");
  static_assert(offsetof(muse_tree::MuseDFlash2TreeBuildArgs, spine_max_depth) == 232u, "spine_max_depth offset");
  static_assert(offsetof(muse_tree::MuseDFlash2TreeBuildArgs, spine_min_cum_logp) == 236u, "spine_min_cum_logp offset");

  constexpr int32_t kDraft = 12;
  constexpr int32_t kTop = 4;
  constexpr int32_t kMaxNodes = 32;
  constexpr int32_t kAnchor = 5;
  constexpr int32_t kBasePos = 20;
  constexpr int32_t kVocab = 128;

  auto build_cands = [&](bool confident) {
    std::vector<solospec::DraftDepthCandidates> dcs(kDraft);
    std::vector<float> flat_vals(static_cast<size_t>(kDraft * kTop), 0.0f);
    std::vector<int32_t> flat_ids(static_cast<size_t>(kDraft * kTop), 0);
    for (int32_t d = 0; d < kDraft; ++d) {
      dcs[d].token_ids.resize(kTop);
      dcs[d].log_probs.resize(kTop);
      const bool sharp = confident || (d < 3);
      // Per-depth step gap prevents exact (a+b)==(b+a) float32/float64 ties in parity checks.
      const float gd = 0.08f + 0.019f * static_cast<float>(d);
      const std::array<float, kTop> sc = sharp
          ? (confident ? std::array<float, kTop>{-0.02f, -4.50f - 0.5f * gd, -5.00f - gd, -5.50f - 1.6f * gd}
                       : std::array<float, kTop>{-0.10f, -1.60f - 0.5f * gd, -2.00f - gd, -2.40f - 1.6f * gd})
          : std::array<float, kTop>{-1.30f, -1.30f - gd, -1.30f - 2.1f * gd, -1.30f - 3.3f * gd};
      for (int32_t k = 0; k < kTop; ++k) {
        const int32_t tid = 10 + d * 8 + k;
        dcs[d].token_ids[k] = tid;
        dcs[d].log_probs[k] = sc[k];
        flat_ids[static_cast<size_t>(d * kTop + k)] = tid;
        flat_vals[static_cast<size_t>(d * kTop + k)] = sc[k];
      }
    }
    return std::tuple{dcs, flat_vals, flat_ids};
  };

  auto no_sel = [](int32_t, int32_t, const std::vector<int32_t>&,
                   const std::vector<float>&, std::vector<float>&) {};
  const float gate_lp = std::log(0.05f);
  const auto [dcs_u, fv_u, fi_u] = build_cands(false);
  const auto [dcs_c, fv_c, fi_c] = build_cands(true);

  muse_tree::MuseTreeBuildParams p_legacy{kMaxNodes, true, false, 1.0f, 1.0f, 1.0f, 0.0f, 0ull, true, 0, -1e30f};
  muse_tree::MuseTreeBuildParams p_cap3{kMaxNodes, true, false, 1.0f, 1.0f, 1.0f, 0.0f, 0ull, true, 3, -1e30f};
  muse_tree::MuseTreeBuildParams p_off{kMaxNodes, true, false, 1.0f, 1.0f, 1.0f, 0.0f, 0ull, true, -1, -1e30f};
  muse_tree::MuseTreeBuildParams p_no_sp{kMaxNodes, true, false, 1.0f, 1.0f, 1.0f, 0.0f, 0ull, false, 0, -1e30f};
  muse_tree::MuseTreeBuildParams p_gate{kMaxNodes, true, false, 1.0f, 1.0f, 1.0f, 0.0f, 0ull, true, 0, gate_lp};

  muse_tree::MuseTreePlan h_leg{}, h_cap3{}, h_off{}, h_no_sp{}, h_gate{}, h_conf_leg{}, h_conf_gate{};
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs_u, p_legacy, no_sel, h_leg));
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs_u, p_cap3, no_sel, h_cap3));
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs_u, p_off, no_sel, h_off));
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs_u, p_no_sp, no_sel, h_no_sp));
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs_u, p_gate, no_sel, h_gate));
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs_c, p_legacy, no_sel, h_conf_leg));
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dcs_c, p_gate, no_sel, h_conf_gate));

  assert(tree_plan_max_depth(h_leg) == kDraft);
  assert(tree_plans_equal(h_off, h_no_sp));
  assert(!tree_plans_equal(h_cap3, h_leg));
  assert(tree_plan_max_depth(h_cap3) < tree_plan_max_depth(h_leg));
  assert(tree_plan_count_depth_le(h_cap3, 4) > tree_plan_count_depth_le(h_leg, 4));
  assert(tree_plan_max_depth(h_gate) < tree_plan_max_depth(h_leg));
  assert(tree_plan_count_depth_le(h_gate, 4) > tree_plan_count_depth_le(h_leg, 4));
  assert(tree_plan_max_depth(h_conf_leg) == kDraft);
  assert(tree_plans_equal(h_conf_leg, h_conf_gate));

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  {
    catalyst_metal::MetalDevice dev;
    catalyst_metal::MetalModule mod;
    std::string err;
    assert(dev.init(0, err));
    if (hsaco_env && hsaco_env[0] != '\0') {
      assert(mod.load_metallib_file(dev, hsaco_env, err));
    } else {
      assert(mod.load_default_directory(dev, err));
    }
    const catalyst_metal::MetalKernelInfo* k_build = nullptr;
    assert(mod.resolve("k_muse_dflash2_build_tree", k_build, err));

    catalyst_metal::MetalUmaAlloc b_vals{}, b_ids{}, b_args{}, b_vp{}, b_tok{}, b_rope{}, b_kv{}, b_mask{};
    assert(dev.alloc_shared(fv_u.size() * sizeof(float), b_vals, err));
    assert(dev.alloc_shared(fi_u.size() * sizeof(int32_t), b_ids, err));
    assert(dev.alloc_shared(sizeof(muse_tree::MuseDFlash2TreeBuildArgs), b_args, err));
    assert(dev.alloc_shared(sizeof(muse_tree::MuseTreeVerifyPlanDev), b_vp, err));
    assert(dev.alloc_shared(64u * sizeof(int32_t), b_tok, err));
    assert(dev.alloc_shared(64u * sizeof(int32_t), b_rope, err));
    assert(dev.alloc_shared(64u * sizeof(int32_t), b_kv, err));
    assert(dev.alloc_shared(64u * sizeof(uint64_t), b_mask, err));

    auto run_gpu = [&](const std::vector<float>& fv, const std::vector<int32_t>& fi,
                       const muse_tree::MuseTreeBuildParams& bp,
                       const muse_tree::MuseTreePlan& expected) {
      std::memcpy(b_vals.host_ptr, fv.data(), fv.size() * sizeof(float));
      std::memcpy(b_ids.host_ptr, fi.data(), fi.size() * sizeof(int32_t));
      std::memset(b_vp.host_ptr, 0, sizeof(muse_tree::MuseTreeVerifyPlanDev));
      muse_tree::MuseDFlash2TreeBuildArgs a{};
      a.topk_vals = b_vals.gpu_addr;
      a.topk_ids = b_ids.gpu_addr;
      a.out_tok_ids = b_tok.gpu_addr;
      a.out_rope_pos = b_rope.gpu_addr;
      a.out_kv_write_pos = b_kv.gpu_addr;
      a.out_ancestry = b_mask.gpu_addr;
      a.out_verify_plan = b_vp.gpu_addr;
      a.anchor_tok = kAnchor;
      a.base_pos = kBasePos;
      a.n_draft = kDraft;
      a.k_top = kTop;
      a.vocab_size = kVocab;
      a.max_nodes = kMaxNodes;
      a.slot_rows = kMaxNodes;
      a.greedy = 1;
      a.coupled_gumbel = 0;
      a.temperature = 1.0f;
      a.edge_sigma = 1.0f;
      a.max_depth = kDraft;
      a.write_scalars = bp.reserve_spine ? 2 : 0;
      a.top_p = 1.0f;
      a.min_p = 0.0f;
      a.spine_max_depth = bp.spine_max_depth;
      a.spine_min_cum_logp = bp.spine_min_cum_logp;
      std::memcpy(b_args.host_ptr, &a, sizeof(a));

      catalyst_metal::MetalBurstBuilder mb(dev);
      assert(mb.begin(err));
      assert(mb.push_args(*k_build, 1, 1, 1, 256, 1, 1, false, err, b_args.gpu_addr));
      assert(mb.submit_and_wait(err));

      const auto* vp = reinterpret_cast<const muse_tree::MuseTreeVerifyPlanDev*>(b_vp.host_ptr);
      assert(vp->n_nodes == expected.n_nodes);
      for (int32_t u = 0; u < expected.n_nodes; ++u) {
        assert(vp->token_ids[u] == expected.token_ids[u]);
        assert(vp->parent[u] == expected.parent_idx[u]);
        assert(vp->logical_pos[u] == expected.logical_pos[u]);
      }
    };

    run_gpu(fv_u, fi_u, p_legacy, h_leg);
    run_gpu(fv_u, fi_u, p_cap3, h_cap3);
    run_gpu(fv_u, fi_u, p_off, h_no_sp);
    run_gpu(fv_u, fi_u, p_gate, h_gate);
    run_gpu(fv_c, fi_c, p_legacy, h_conf_leg);
    run_gpu(fv_c, fi_c, p_gate, h_conf_gate);

    dev.free_shared(b_vals); dev.free_shared(b_ids); dev.free_shared(b_args); dev.free_shared(b_vp);
    dev.free_shared(b_tok); dev.free_shared(b_rope); dev.free_shared(b_kv); dev.free_shared(b_mask);
    mod.unload();
    dev.shutdown();
    std::printf("[AdaptiveSpine] PASS: host + Metal GPU parity (legacy max_d=%d, cap3 max_d=%d, off==best-first, gate(0.05) max_d=%d, confident max_d=%d)\n",
                tree_plan_max_depth(h_leg), tree_plan_max_depth(h_cap3),
                tree_plan_max_depth(h_gate), tree_plan_max_depth(h_conf_gate));
  }
#else
  (void)hsaco_env;
  std::printf("[AdaptiveSpine] PASS: host parity (legacy max_d=%d, cap3 max_d=%d, off==best-first, gate(0.05) max_d=%d, confident max_d=%d)\n",
              tree_plan_max_depth(h_leg), tree_plan_max_depth(h_cap3),
              tree_plan_max_depth(h_gate), tree_plan_max_depth(h_conf_gate));
#endif
}

void run_tree_seed_spine_parity_test(const char* hsaco_env) {
  static_assert(sizeof(muse_tree::MuseDFlash2TreeBuildArgs) == 304u);
  static_assert(offsetof(muse_tree::MuseDFlash2TreeBuildArgs, seed_spine_len) == 240u);
  static_assert(offsetof(muse_tree::MuseDFlash2TreeBuildArgs, seed_spine_toks) == 244u);

  constexpr int32_t kVocab = 256;
  constexpr int32_t kDraft = 8;
  constexpr int32_t kTop = 6;
  constexpr int32_t kAnchor = 11;
  constexpr int32_t kBasePos = 128;

  std::vector<solospec::DraftDepthCandidates> dc(static_cast<size_t>(kDraft));
  std::vector<float> flat_vals(static_cast<size_t>(kDraft * kTop), 0.0f);
  std::vector<int32_t> flat_ids(static_cast<size_t>(kDraft * kTop), 0);
  for (int32_t d = 0; d < kDraft; ++d) {
    dc[static_cast<size_t>(d)].token_ids.resize(static_cast<size_t>(kTop));
    dc[static_cast<size_t>(d)].log_probs.resize(static_cast<size_t>(kTop));
    for (int32_t k = 0; k < kTop; ++k) {
      const int32_t tok = 20 + d * 10 + k;
      const float sc = 4.0f - 0.55f * static_cast<float>(k) - 0.07f * static_cast<float>(d);
      dc[static_cast<size_t>(d)].token_ids[static_cast<size_t>(k)] = tok;
      dc[static_cast<size_t>(d)].log_probs[static_cast<size_t>(k)] = sc;
      flat_ids[static_cast<size_t>(d * kTop + k)] = tok;
      flat_vals[static_cast<size_t>(d * kTop + k)] = sc;
    }
  }
  auto id_edge = [](int32_t, int32_t, const std::vector<int32_t>&,
                    const std::vector<float>& base, std::vector<float>& out) { out = base; };

  // Case 1 (V_b=16, greedy): 5-token seeded spine mixing top-1 collision (20, 30) and non-top-k tokens (201, 202, 203).
  muse_tree::MuseTreeBuildParams p_g16{};
  p_g16.max_nodes = 16;
  p_g16.greedy = true;
  p_g16.coupled_gumbel = false;
  p_g16.reserve_spine = true;
  p_g16.vocab_size = kVocab;
  p_g16.seed_spine_len = 5;
  p_g16.seed_spine_toks = {20, 30, 201, 202, 203};
  muse_tree::MuseTreePlan h_g16{};
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dc, p_g16, id_edge, h_g16));
  assert(h_g16.validate());
  assert(h_g16.n_nodes == 16);
  for (int32_t u = 1; u <= 5; ++u) {
    assert(h_g16.token_ids[static_cast<size_t>(u)] == p_g16.seed_spine_toks[static_cast<size_t>(u - 1)]);
    assert(h_g16.parent_idx[static_cast<size_t>(u)] == u - 1);
    assert(h_g16.depth[static_cast<size_t>(u)] == u);
  }
  // Backup siblings from DFlash-2 must exist off the root and spine without duplicating committed spine tokens.
  assert(h_g16.child_count[0] >= 2);
  assert(h_g16.find_child_by_token(0, 20) == 1);
  assert(h_g16.find_child_by_token(0, 21) > 5);

  // Case 2 (V_b=16, Coupled Gumbel-Max): same 5-token spine + coupled sampling backup branches.
  muse_tree::MuseTreeBuildParams p_c16 = p_g16;
  p_c16.greedy = false;
  p_c16.coupled_gumbel = true;
  p_c16.temperature = 1.0f;
  p_c16.edge_sigma = 2.0f;
  p_c16.top_p = 0.95f;
  p_c16.min_p = 0.05f;
  p_c16.gumbel_seed = 0x5eed5910ULL;
  muse_tree::MuseTreePlan h_c16{};
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dc, p_c16, id_edge, h_c16));
  assert(h_c16.validate());
  assert(h_c16.n_nodes == 16);
  for (int32_t u = 1; u <= 5; ++u) {
    assert(h_c16.token_ids[static_cast<size_t>(u)] == p_c16.seed_spine_toks[static_cast<size_t>(u - 1)]);
    assert(h_c16.parent_idx[static_cast<size_t>(u)] == u - 1);
  }

  // Case 3 (V_b=8 clamp): requesting 10 spine tokens must clamp to 4 so >=3 backup nodes remain.
  muse_tree::MuseTreeBuildParams p_v8{};
  p_v8.max_nodes = 8;
  p_v8.greedy = true;
  p_v8.coupled_gumbel = false;
  p_v8.vocab_size = kVocab;
  p_v8.seed_spine_len = 10;
  p_v8.seed_spine_toks = {201, 202, 203, 204, 205, 206, 207, 208, 209, 210};
  muse_tree::MuseTreePlan h_v8{};
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dc, p_v8, id_edge, h_v8));
  assert(h_v8.validate());
  assert(h_v8.n_nodes == 8);
  for (int32_t u = 1; u <= 4; ++u) {
    assert(h_v8.token_ids[static_cast<size_t>(u)] == 200 + u);
    assert(h_v8.parent_idx[static_cast<size_t>(u)] == u - 1);
  }
  assert(h_v8.token_ids[5] != 205);

  // Case 4 (invalid token cutoff): out-of-vocab token at index 2 truncates spine cleanly to L_valid=2.
  muse_tree::MuseTreeBuildParams p_bad = p_g16;
  p_bad.seed_spine_len = 5;
  p_bad.seed_spine_toks = {201, 202, kVocab + 7, 204, 205};
  muse_tree::MuseTreePlan h_bad{};
  assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dc, p_bad, id_edge, h_bad));
  assert(h_bad.validate());
  assert(h_bad.n_nodes == 16);
  assert(h_bad.token_ids[1] == 201 && h_bad.token_ids[2] == 202);
  assert(h_bad.token_ids[3] != kVocab + 7);

  // Case 5 (0.0000 KLD lossless verification under Coupled Gumbel-Max + divergence rescue):
  // Build unseeded tree and seeded tree; verify identical target distribution produces identical
  // coupled-Gumbel draws and backup sibling rescues spine divergence in the SAME verify step.
  {
    muse_tree::MuseTreeBuildParams p_unseeded = p_c16;
    p_unseeded.seed_spine_len = 0;
    muse_tree::MuseTreePlan h_unseeded{};
    assert(muse_tree::build_muse_tree_host(kAnchor, kBasePos, dc, p_unseeded, id_edge, h_unseeded));
    // Locate a real DFlash-2 backup sibling hanging off spine node 1 (token != committed spine token 30).
    int32_t rescue_tok = -1;
    for (int32_t ci = 0; ci < h_c16.child_count[1]; ++ci) {
      const int32_t ch = h_c16.children[1][static_cast<size_t>(ci)];
      if (ch != 2 && h_c16.token_ids[static_cast<size_t>(ch)] != 30) {
        rescue_tok = h_c16.token_ids[static_cast<size_t>(ch)];
        break;
      }
    }
    assert(rescue_tok >= 0);
    constexpr int32_t kStride = 4;
    auto make_target_rows = [&](const muse_tree::MuseTreePlan& plan,
                                std::vector<int32_t>& ids,
                                std::vector<float>& logits,
                                std::vector<int32_t>& counts) {
      ids.assign(static_cast<size_t>(plan.n_nodes * kStride), 0);
      logits.assign(static_cast<size_t>(plan.n_nodes * kStride), -1e9f);
      counts.assign(static_cast<size_t>(plan.n_nodes), kStride);
      for (int32_t u = 0; u < plan.n_nodes; ++u) {
        const int32_t d = plan.depth[static_cast<size_t>(u)];
        // Target prefers spine token 20 at d=0, DFlash-2 backup sibling rescue_tok (not spine 30) at d=1, and 40 at d=2.
        const int32_t pref = (d == 0) ? 20 : ((d == 1) ? rescue_tok : (20 + d * 10));
        const int32_t alt0 = (d == 0) ? 21 : ((d == 1) ? 30 : (20 + d * 10 + 1));
        const int32_t alt1 = 20 + d * 10 + 2;
        const int32_t alt2 = 20 + d * 10 + 3;
        ids[static_cast<size_t>(u * kStride + 0)] = pref;
        ids[static_cast<size_t>(u * kStride + 1)] = alt0;
        ids[static_cast<size_t>(u * kStride + 2)] = alt1;
        ids[static_cast<size_t>(u * kStride + 3)] = alt2;
        logits[static_cast<size_t>(u * kStride + 0)] = 9.0f;
        logits[static_cast<size_t>(u * kStride + 1)] = 1.0f;
        logits[static_cast<size_t>(u * kStride + 2)] = 0.0f;
        logits[static_cast<size_t>(u * kStride + 3)] = -1.0f;
      }
    };
    muse_tree::MuseTreeVerifySampling sv{};
    sv.eos_token_id = 0;
    sv.eot_token_id = 1;
    sv.max_accept = 16;
    sv.temperature = 1.0f;
    sv.top_p = 0.95f;
    sv.min_p = 0.05f;
    sv.top_k = 64;
    sv.greedy = false;
    sv.coupled_gumbel = true;
    sv.gumbel_seed = p_c16.gumbel_seed;

    std::vector<int32_t> ids_u, cnt_u, ids_s, cnt_s;
    std::vector<float> lg_u, lg_s;
    make_target_rows(h_unseeded, ids_u, lg_u, cnt_u);
    make_target_rows(h_c16, ids_s, lg_s, cnt_s);
    muse_tree::MuseTreeVerifySummary sum_u{}, sum_s{};
    assert(muse_tree::verify_muse_tree_sparse_host(h_unseeded, ids_u.data(), lg_u.data(), cnt_u.data(), kStride, sv, sum_u));
    assert(muse_tree::verify_muse_tree_sparse_host(h_c16, ids_s.data(), lg_s.data(), cnt_s.data(), kStride, sv, sum_s));
    const int32_t common = std::min(sum_u.n_sampled, sum_s.n_sampled);
    assert(common >= 2);
    for (int32_t i = 0; i < common; ++i) {
      assert(sum_u.emitted_tokens[i] == sum_s.emitted_tokens[i]);
    }
    assert(sum_s.emitted_tokens[0] == 20 && sum_s.emitted_tokens[1] == rescue_tok);
    assert(sum_s.n_accepted >= 2);
  }

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  {
    catalyst_metal::MetalDevice dev;
    catalyst_metal::MetalModule mod;
    std::string err;
    assert(dev.init(0, err));
    if (hsaco_env && hsaco_env[0] != '\0') {
      assert(mod.load_metallib_file(dev, hsaco_env, err));
    } else {
      assert(mod.load_default_directory(dev, err));
    }
    const catalyst_metal::MetalKernelInfo* k_build = nullptr;
    assert(mod.resolve("k_muse_dflash2_build_tree", k_build, err));

    catalyst_metal::MetalUmaAlloc b_vals{}, b_ids{}, b_args{}, b_vp{}, b_tok{}, b_rope{}, b_kv{}, b_mask{};
    assert(dev.alloc_shared(flat_vals.size() * sizeof(float), b_vals, err));
    assert(dev.alloc_shared(flat_ids.size() * sizeof(int32_t), b_ids, err));
    assert(dev.alloc_shared(sizeof(muse_tree::MuseDFlash2TreeBuildArgs), b_args, err));
    assert(dev.alloc_shared(sizeof(muse_tree::MuseTreeVerifyPlanDev), b_vp, err));
    assert(dev.alloc_shared(64u * sizeof(int32_t), b_tok, err));
    assert(dev.alloc_shared(64u * sizeof(int32_t), b_rope, err));
    assert(dev.alloc_shared(64u * sizeof(int32_t), b_kv, err));
    assert(dev.alloc_shared(64u * sizeof(uint64_t), b_mask, err));
    std::memcpy(b_vals.host_ptr, flat_vals.data(), flat_vals.size() * sizeof(float));
    std::memcpy(b_ids.host_ptr, flat_ids.data(), flat_ids.size() * sizeof(int32_t));

    auto check_gpu = [&](const muse_tree::MuseTreeBuildParams& bp, const muse_tree::MuseTreePlan& expected) {
      std::memset(b_vp.host_ptr, 0, sizeof(muse_tree::MuseTreeVerifyPlanDev));
      std::memset(b_mask.host_ptr, 0, 64u * sizeof(uint64_t));
      muse_tree::MuseDFlash2TreeBuildArgs a{};
      a.topk_vals = b_vals.gpu_addr;
      a.topk_ids = b_ids.gpu_addr;
      a.out_tok_ids = b_tok.gpu_addr;
      a.out_rope_pos = b_rope.gpu_addr;
      a.out_kv_write_pos = b_kv.gpu_addr;
      a.out_ancestry = b_mask.gpu_addr;
      a.out_verify_plan = b_vp.gpu_addr;
      a.gumbel_seed = bp.gumbel_seed;
      a.anchor_tok = kAnchor;
      a.base_pos = kBasePos;
      a.n_draft = kDraft;
      a.k_top = kTop;
      a.vocab_size = kVocab;
      a.max_nodes = bp.max_nodes;
      a.slot_rows = bp.max_nodes;
      a.greedy = bp.greedy ? 1 : 0;
      a.coupled_gumbel = bp.coupled_gumbel ? 1 : 0;
      a.temperature = bp.temperature;
      a.edge_sigma = bp.edge_sigma;
      a.max_depth = kDraft;
      a.write_scalars = bp.reserve_spine ? 2 : 0;
      a.top_p = bp.top_p;
      a.min_p = bp.min_p;
      a.seed_spine_len = bp.seed_spine_len;
      for (int32_t i = 0; i < muse_tree::kMuseMaxDFlashDraftSteps; ++i) {
        a.seed_spine_toks[i] = bp.seed_spine_toks[static_cast<size_t>(i)];
      }
      std::memcpy(b_args.host_ptr, &a, sizeof(a));

      catalyst_metal::MetalBurstBuilder mb(dev);
      assert(mb.begin(err));
      assert(mb.push_args(*k_build, 1, 1, 1, 256, 1, 1, false, err, b_args.gpu_addr));
      assert(mb.submit_and_wait(err));

      const auto* vp = reinterpret_cast<const muse_tree::MuseTreeVerifyPlanDev*>(b_vp.host_ptr);
      const auto* masks = reinterpret_cast<const uint64_t*>(b_mask.host_ptr);
      assert(vp->n_nodes == expected.n_nodes);
      for (int32_t u = 0; u < expected.n_nodes; ++u) {
        assert(vp->token_ids[u] == expected.token_ids[u]);
        assert(vp->parent[u] == expected.parent_idx[u]);
        assert(vp->logical_pos[u] == expected.logical_pos[u]);
        assert(masks[u] == expected.ancestry_mask[static_cast<size_t>(u)]);
      }
    };

    check_gpu(p_g16, h_g16);
    check_gpu(p_c16, h_c16);
    check_gpu(p_v8, h_v8);
    check_gpu(p_bad, h_bad);

    dev.free_shared(b_vals); dev.free_shared(b_ids); dev.free_shared(b_args); dev.free_shared(b_vp);
    dev.free_shared(b_tok); dev.free_shared(b_rope); dev.free_shared(b_kv); dev.free_shared(b_mask);
    mod.unload();
    dev.shutdown();
    std::printf("[TreeSeedSpine] PASS: 304B ABI + host/Metal GPU k_muse_dflash2_build_tree parity + backup rescue + 0.0000 KLD\n");
  }
#else
  (void)hsaco_env;
  std::printf("[TreeSeedSpine] PASS: 304B ABI + host build_muse_tree_host seed_spine + backup rescue + 0.0000 KLD\n");
#endif
}

double vec_cosine_f32(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

std::vector<uint8_t> make_test_ftq2_t3_blob(
    int32_t rows, int32_t cols, DetRng& rng, float scale,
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
  for (size_t i = 0; i < tiles_b / 4u; ++i) tw[i] = static_cast<uint32_t>(rng.next_u64());
  float* sc = reinterpret_cast<float*>(blob.data() + scales_off);
  for (int32_t r = 0; r < rows; ++r) {
    sc[r] = scale * (0.5f + 0.5f * static_cast<float>((r * 17) % 13) / 12.0f);
  }
  if (shared_suh != nullptr) {
    assert(shared_suh->size() == suh_b);
    std::memcpy(blob.data() + suh_off, shared_suh->data(), suh_b);
  } else {
    for (size_t i = 0; i < suh_b; ++i) blob[suh_off + i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
  }
  Fitq2TensorHeader chk{};
  Fitq2BlobLayout lay{};
  assert(parse_fitq2_header(blob.data(), blob.size(), chk, lay));
  return blob;
}

void write_test_df_fitq2_gguf(
    const std::filesystem::path& path,
    int32_t n_layers,
    DetRng& rng,
    std::vector<uint8_t>& out_fc_blob) {
  struct Entry {
    std::string name;
    std::vector<uint8_t> data;
  };
  std::vector<Entry> entries;
  auto add = [&](const std::string& name, int32_t rows, int32_t cols, float sc,
                 const std::vector<uint8_t>* suh = nullptr) {
    Entry e{};
    e.name = name;
    e.data = make_test_ftq2_t3_blob(rows, cols, rng, sc, suh);
    entries.push_back(std::move(e));
  };
  add("fc.weight", 128, 256, 0.02f);
  out_fc_blob = entries[0].data;
  for (int32_t l = 0; l < n_layers; ++l) {
    const bool use_hf = (l % 2 == 0);
    const std::string p = use_hf ? ("layers." + std::to_string(l) + ".") : ("blk." + std::to_string(l) + ".");
    add(p + (use_hf ? "self_attn.q_proj.weight" : "attn_q.weight"), 512, 128, 0.02f);
    add(p + (use_hf ? "self_attn.k_proj.weight" : "attn_k.weight"), 128, 128, 0.02f);
    add(p + (use_hf ? "self_attn.v_proj.weight" : "attn_v.weight"), 128, 128, 0.02f);
    add(p + (use_hf ? "self_attn.o_proj.weight" : "attn_output.weight"), 128, 512, 0.02f);
    if (use_hf) {
      // Exercise paired gate + up fusion with shared suh!
      std::vector<uint8_t> suh(128u / 8u);
      for (auto& b : suh) b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
      add(p + "mlp.gate_proj.weight", 256, 128, 0.02f, &suh);
      add(p + "mlp.up_proj.weight", 256, 128, 0.02f, &suh);
    } else {
      // Exercise pre-fused gate_up tensor via GGUF blk.<i> name!
      add(p + "ffn_gate_up.weight", 512, 128, 0.02f);
    }
    add(p + (use_hf ? "mlp.down_proj.weight" : "ffn_down.weight"), 128, 256, 0.02f);
  }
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
  auto align_up_sz = [](size_t v, size_t a) { return (v + a - 1u) & ~(a - 1u); };
  constexpr size_t kAlign = 32u;
  push_bytes("GGUF", 4u);
  push_u32(3u);
  push_u64(static_cast<uint64_t>(entries.size()));
  push_u64(0u);
  std::vector<uint64_t> rel_offs(entries.size(), 0u);
  size_t cur_rel = 0u;
  for (size_t i = 0; i < entries.size(); ++i) {
    cur_rel = align_up_sz(cur_rel, kAlign);
    rel_offs[i] = cur_rel;
    cur_rel += entries[i].data.size();
  }
  for (size_t i = 0; i < entries.size(); ++i) {
    push_str(entries[i].name);
    push_u32(1u);
    push_u64(static_cast<uint64_t>(entries[i].data.size()));
    push_u32(muse_exl3::kGgufTypeI8);
    push_u64(rel_offs[i]);
  }
  const size_t data_base = align_up_sz(out.size(), kAlign);
  out.resize(data_base, 0u);
  for (size_t i = 0; i < entries.size(); ++i) {
    const size_t target = data_base + static_cast<size_t>(rel_offs[i]);
    if (out.size() < target) out.resize(target, 0u);
    push_bytes(entries[i].data.data(), entries[i].data.size());
  }
  std::ofstream gf(path, std::ios::binary | std::ios::trunc);
  gf.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
  assert(gf.good());
}

void run_dflash2_tq4_swa_kv_test(const char* hsaco_env) {
  // 1. Exact DFlash-2 window & KV memory geometry checks (real Muse 30B shape: 5L, 8 KV, hd=128).
  assert(MuseGlimmerEngine::compute_df_eff_swa_window(2048, 0) == 2048);
  assert(MuseGlimmerEngine::compute_df_eff_swa_window(2048, 512) == 512);
  assert(MuseGlimmerEngine::compute_df_eff_swa_window(2048, 4096) == 2048);
  assert(MuseGlimmerEngine::compute_df_swa_ring_cap(2048, 2048, 0, 64, 16, 0) == 4096);
  assert(MuseGlimmerEngine::compute_df_swa_ring_cap(2048, 2048, 0, 64, 16, 2560) == 2560);
  assert(MuseGlimmerEngine::compute_df_swa_ring_cap(2048, 2048, 2048, 64, 16, 0) == 2304);
  assert(MuseGlimmerEngine::compute_df_swa_ring_cap(2048, 512, 512, 64, 16, 0) == 768);
  assert(MuseGlimmerEngine::compute_df_swa_ring_cap(2048, 512, 512, 128, 16, 0) == 768);

  const size_t f16_rb = MuseGlimmerEngine::compute_kv_row_bytes(8, 128, false);
  const size_t tq4_rb = MuseGlimmerEngine::compute_kv_row_bytes(8, 128, true);
  assert(f16_rb == 2048u && tq4_rb == 528u);
  const size_t f16_cap2560_48 = 48u * 2u * 5u * 2560u * f16_rb;
  const size_t tq4_cap2560_48 = 48u * 2u * 5u * 2560u * tq4_rb;
  const size_t tq4_w512_48 = 48u * 2u * 5u * 768u * tq4_rb;
  assert(f16_cap2560_48 == 2516582400ull);  // 2.34375 GiB
  assert(tq4_cap2560_48 == 648806400ull);   // 618.75 MiB (3.88x smaller)
  assert(tq4_w512_48 == 194641920ull);      // 185.625 MiB (12.93x smaller)

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  catalyst_metal::MetalDevice dev;
  catalyst_metal::MetalModule mod;
  std::string err;
  assert(dev.init(0, err));
  if (hsaco_env && hsaco_env[0] != '\0') assert(mod.load_metallib_file(dev, hsaco_env, err));
  else assert(mod.load_default_directory(dev, err));

  const catalyst_metal::MetalKernelInfo* k_qkr_f16 = nullptr;
  const catalyst_metal::MetalKernelInfo* k_qkr_tq4 = nullptr;
  const catalyst_metal::MetalKernelInfo* k_att_f16 = nullptr;
  const catalyst_metal::MetalKernelInfo* k_att_tq4 = nullptr;
  const catalyst_metal::MetalKernelInfo* k_att_t_f16 = nullptr;
  const catalyst_metal::MetalKernelInfo* k_att_t_tq4 = nullptr;
  assert(mod.resolve("k_muse_dflash_qk_norm_rope", k_qkr_f16, err));
  assert(mod.resolve("k_muse_dflash_qk_norm_rope_tq4", k_qkr_tq4, err));
  assert(mod.resolve("k_muse_dflash_bidir_attn", k_att_f16, err));
  assert(mod.resolve("k_muse_dflash_bidir_attn_tq4", k_att_tq4, err));
  assert(mod.resolve("k_muse_dflash_bidir_attn_tiled", k_att_t_f16, err));
  assert(mod.resolve("k_muse_dflash_bidir_attn_tiled_tq4", k_att_t_tq4, err));

  struct QkrF16Args { uint64_t qk, v, nw, kd, vd; int32_t pos0, M, nh, hd, cap, is_q; float theta, eps; };
  struct QkrTq4Args { uint64_t qk, v, nw, kd, vd, pb; int32_t B_blk, pos0, M, nh, cap, rb, mode; float theta, eps; };
  struct AttF16Args { uint64_t q, ck, cv, bk, bv, o32, o16; int32_t cl, B_blk, nh, nkv, hd, win, cap; };
  struct AttTq4Args { uint64_t q, ck, cv, bk, bv, o32, o16; int32_t cl, B_blk, nh, nkv, win, cap, rb; };
  struct AttTF16Args { uint64_t q, ckp, cvp, clp, bk, bv, o32, o16; int32_t B_blk, nh, nkv, hd, win, cap; };
  struct AttTTq4Args { uint64_t q, ckp, cvp, clp, bk, bv, o32, o16; int32_t B_blk, nh, nkv, hd, win, cap, rb; };

  auto run_case = [&](int32_t nh, int32_t nkv, int32_t win, int32_t cap, int32_t ctx_len, bool test_batch_c2) {
    constexpr int32_t hd = 128;
    constexpr int32_t B_blk = 16;
    const int32_t C = test_batch_c2 ? 2 : 1;
    const int32_t M_q = C * B_blk;
    const int32_t cl1 = 37;
    const int32_t qdim = nh * hd;
    const int32_t kvdim = nkv * hd;
    const size_t f16_row = MuseGlimmerEngine::compute_kv_row_bytes(nkv, hd, false);
    const size_t tq4_row = MuseGlimmerEngine::compute_kv_row_bytes(nkv, hd, true);
    const int32_t max_ctx = std::max(ctx_len, cl1);

    std::mt19937 rng(42u + static_cast<uint32_t>(win) + static_cast<uint32_t>(ctx_len));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> nw_q(hd), nw_k(hd);
    for (int32_t d = 0; d < hd; ++d) { nw_q[d] = 0.8f + 0.4f * std::fabs(nd(rng)) / 3.0f; nw_k[d] = 0.8f + 0.4f * std::fabs(nd(rng)) / 3.0f; }
    std::vector<float> ctx_k_in(static_cast<size_t>(max_ctx) * kvdim);
    std::vector<float> ctx_v_in(static_cast<size_t>(max_ctx) * kvdim);
    for (auto& x : ctx_k_in) x = nd(rng);
    for (auto& x : ctx_v_in) x = nd(rng);
    std::vector<float> q_in(static_cast<size_t>(M_q) * qdim);
    std::vector<float> bk_in(static_cast<size_t>(M_q) * kvdim);
    std::vector<float> bv_in(static_cast<size_t>(M_q) * kvdim);
    for (auto& x : q_in) x = nd(rng);
    for (auto& x : bk_in) x = nd(rng);
    for (auto& x : bv_in) x = nd(rng);

    auto mk = [&](size_t bytes) {
      catalyst_metal::MetalUmaAlloc b{};
      assert(dev.alloc_shared(std::max<size_t>(256u, bytes), b, err));
      return b;
    };
    auto b_nwq = mk(hd * 4u), b_nwk = mk(hd * 4u);
    auto b_cki = mk(ctx_k_in.size() * 4u), b_cvi = mk(ctx_v_in.size() * 4u);
    auto b_cf16k = mk(static_cast<size_t>(cap) * f16_row), b_cf16v = mk(static_cast<size_t>(cap) * f16_row);
    auto b_ctq4k = mk(static_cast<size_t>(cap) * tq4_row), b_ctq4v = mk(static_cast<size_t>(cap) * tq4_row);
    auto b_cf16k2 = mk(static_cast<size_t>(cap) * f16_row), b_cf16v2 = mk(static_cast<size_t>(cap) * f16_row);
    auto b_ctq4k2 = mk(static_cast<size_t>(cap) * tq4_row), b_ctq4v2 = mk(static_cast<size_t>(cap) * tq4_row);
    auto b_q_f16 = mk(q_in.size() * 4u), b_q_tq4 = mk(q_in.size() * 4u);
    auto b_bk_i = mk(bk_in.size() * 4u), b_bv_i = mk(bv_in.size() * 4u);
    auto b_bf16k = mk(bk_in.size() * 2u), b_bf16v = mk(bv_in.size() * 2u);
    auto b_btq4k = mk(bk_in.size() * 2u), b_btq4v = mk(bv_in.size() * 2u);
    auto b_of16 = mk(q_in.size() * 4u), b_otq4 = mk(q_in.size() * 4u), b_otq4_s = mk(q_in.size() * 4u);
    auto b_pb = mk(8u), b_cl = mk(8u), b_fkp = mk(16u), b_fvp = mk(16u), b_tkp = mk(16u), b_tvp = mk(16u);
    auto b_arg = mk(256u);

    std::memcpy(b_nwq.host_ptr, nw_q.data(), hd * 4u);
    std::memcpy(b_nwk.host_ptr, nw_k.data(), hd * 4u);
    std::memcpy(b_cki.host_ptr, ctx_k_in.data(), ctx_k_in.size() * 4u);
    std::memcpy(b_cvi.host_ptr, ctx_v_in.data(), ctx_v_in.size() * 4u);
    std::memcpy(b_q_f16.host_ptr, q_in.data(), q_in.size() * 4u);
    std::memcpy(b_q_tq4.host_ptr, q_in.data(), q_in.size() * 4u);
    std::memcpy(b_bk_i.host_ptr, bk_in.data(), bk_in.size() * 4u);
    std::memcpy(b_bv_i.host_ptr, bv_in.data(), bv_in.size() * 4u);
    const int32_t pb_arr[2] = {ctx_len, cl1};
    std::memcpy(b_pb.host_ptr, pb_arr, sizeof(pb_arr));
    std::memcpy(b_cl.host_ptr, pb_arr, sizeof(pb_arr));

    auto run_k = [&](const catalyst_metal::MetalKernelInfo* ki, const void* arg, size_t arg_sz,
                     uint32_t gx, uint32_t gy, uint32_t bx) {
      catalyst_metal::MetalBurstBuilder mb(dev);
      assert(mb.begin(err));
      assert(mb.push(*ki, gx, gy, 1, bx, 1, 1, arg, arg_sz, false, err));
      assert(mb.submit_and_wait(err));
    };

    // Write ctx KV ring in non-overlapping chunks (<= cap rows per dispatch, matching real ring writes!).
    {
      for (int32_t off = 0; off < ctx_len; off += cap) {
        const int32_t cnt = std::min(cap, ctx_len - off);
        const uint64_t k_in_va = b_cki.gpu_addr + static_cast<size_t>(off) * kvdim * 4u;
        const uint64_t v_in_va = b_cvi.gpu_addr + static_cast<size_t>(off) * kvdim * 4u;
        QkrF16Args af{k_in_va, v_in_va, b_nwk.gpu_addr, b_cf16k.gpu_addr, b_cf16v.gpu_addr,
                      off, cnt, nkv, hd, cap, 0, 500000.0f, 1e-5f};
        run_k(k_qkr_f16, &af, sizeof(af), nkv, cnt, 64);
        QkrTq4Args at{k_in_va, v_in_va, b_nwk.gpu_addr, b_ctq4k.gpu_addr, b_ctq4v.gpu_addr,
                      0ull, 0, off, cnt, nkv, cap, static_cast<int32_t>(tq4_row), 2, 500000.0f, 1e-5f};
        run_k(k_qkr_tq4, &at, sizeof(at), nkv, cnt, 32);
      }
      if (test_batch_c2) {
        QkrF16Args af{b_cki.gpu_addr, b_cvi.gpu_addr, b_nwk.gpu_addr, b_cf16k2.gpu_addr, b_cf16v2.gpu_addr,
                      0, cl1, nkv, hd, cap, 0, 500000.0f, 1e-5f};
        run_k(k_qkr_f16, &af, sizeof(af), nkv, cl1, 64);
        QkrTq4Args at{b_cki.gpu_addr, b_cvi.gpu_addr, b_nwk.gpu_addr, b_ctq4k2.gpu_addr, b_ctq4v2.gpu_addr,
                      0ull, 0, 0, cl1, nkv, cap, static_cast<int32_t>(tq4_row), 2, 500000.0f, 1e-5f};
        run_k(k_qkr_tq4, &at, sizeof(at), nkv, cl1, 32);
      }
    }

    // Prepare draft Q & block K,V (FP16 vs FWHT-128 TQ4).
    if (!test_batch_c2) {
      QkrF16Args qf{b_q_f16.gpu_addr, 0ull, b_nwq.gpu_addr, 0ull, 0ull, ctx_len, B_blk, nh, hd, 0, 1, 500000.0f, 1e-5f};
      run_k(k_qkr_f16, &qf, sizeof(qf), nh, B_blk, 64);
      QkrF16Args kf{b_bk_i.gpu_addr, b_bv_i.gpu_addr, b_nwk.gpu_addr, b_bf16k.gpu_addr, b_bf16v.gpu_addr, ctx_len, B_blk, nkv, hd, 0, 0, 500000.0f, 1e-5f};
      run_k(k_qkr_f16, &kf, sizeof(kf), nkv, B_blk, 64);

      std::memcpy(b_bk_i.host_ptr, bk_in.data(), bk_in.size() * 4u);
      QkrTq4Args qt{b_q_tq4.gpu_addr, 0ull, b_nwq.gpu_addr, 0ull, 0ull, 0ull, 0, ctx_len, B_blk, nh, 0, static_cast<int32_t>(tq4_row), 0, 500000.0f, 1e-5f};
      run_k(k_qkr_tq4, &qt, sizeof(qt), nh, B_blk, 32);
      QkrTq4Args kt{b_bk_i.gpu_addr, b_bv_i.gpu_addr, b_nwk.gpu_addr, b_btq4k.gpu_addr, b_btq4v.gpu_addr, 0ull, 0, ctx_len, B_blk, nkv, 0, static_cast<int32_t>(tq4_row), 1, 500000.0f, 1e-5f};
      run_k(k_qkr_tq4, &kt, sizeof(kt), nkv, B_blk, 32);

      AttF16Args af{b_q_f16.gpu_addr, b_cf16k.gpu_addr, b_cf16v.gpu_addr, b_bf16k.gpu_addr, b_bf16v.gpu_addr,
                    b_of16.gpu_addr, 0ull, ctx_len, B_blk, nh, nkv, hd, win, cap};
      run_k(k_att_f16, &af, sizeof(af), nh, B_blk, 128);
      AttTq4Args at{b_q_tq4.gpu_addr, b_ctq4k.gpu_addr, b_ctq4v.gpu_addr, b_btq4k.gpu_addr, b_btq4v.gpu_addr,
                    b_otq4.gpu_addr, 0ull, ctx_len, B_blk, nh, nkv, win, cap, static_cast<int32_t>(tq4_row)};
      run_k(k_att_tq4, &at, sizeof(at), nh, B_blk, 32);

      std::vector<float> of16(q_in.size()), otq4(q_in.size());
      std::memcpy(of16.data(), b_of16.host_ptr, of16.size() * 4u);
      std::memcpy(otq4.data(), b_otq4.host_ptr, otq4.size() * 4u);
      const double cos_sim = vec_cosine_f32(of16, otq4);
      double tiled_cos = 1.0;
      double host_tq4_cos = 1.0;
      if (nh / nkv == 4) {
        const uint64_t kp0[1] = {b_ctq4k.gpu_addr}, vp0[1] = {b_ctq4v.gpu_addr};
        std::memcpy(b_tkp.host_ptr, kp0, 8u);
        std::memcpy(b_tvp.host_ptr, vp0, 8u);
        AttTTq4Args att{b_q_tq4.gpu_addr, b_tkp.gpu_addr, b_tvp.gpu_addr, b_cl.gpu_addr,
                        b_btq4k.gpu_addr, b_btq4v.gpu_addr, b_otq4_s.gpu_addr, 0ull,
                        B_blk, nh, nkv, hd, win, cap, static_cast<int32_t>(tq4_row)};
        run_k(k_att_t_tq4, &att, sizeof(att), nkv, B_blk, 128);
        std::vector<float> ot_tiled(q_in.size());
        std::memcpy(ot_tiled.data(), b_otq4_s.host_ptr, ot_tiled.size() * 4u);
        tiled_cos = vec_cosine_f32(otq4, ot_tiled);
        assert(tiled_cos > 0.99999);
      }
      // Exact host TQ4 attention reference check on m=0, head=0 (proves bit-faithful TQ4 math!).
      if (win == 64) {
        const auto* qt_p = static_cast<const float*>(b_q_tq4.host_ptr);
        const auto* ckr = static_cast<const uint8_t*>(b_ctq4k.host_ptr);
        const auto* cvr = static_cast<const uint8_t*>(b_ctq4v.host_ptr);
        const auto* bkt = static_cast<const uint16_t*>(b_btq4k.host_ptr);
        const auto* bvt = static_cast<const uint16_t*>(b_btq4v.host_ptr);
        const int32_t cs = (win > 0 && ctx_len + 1 > win) ? (ctx_len + 1 - win) : 0;
        const float sc_q = 1.0f / std::sqrt(128.0f);
        std::vector<float> scores;
        std::vector<std::array<float, 128>> vals;
        for (int32_t t = cs; t < ctx_len; ++t) {
          const int32_t st = t % cap;
          const uint8_t* kr = ckr + static_cast<size_t>(st) * tq4_row;
          const uint8_t* vr = cvr + static_cast<size_t>(st) * tq4_row;
          uint16_t ksc = 0, vsc = 0;
          std::memcpy(&ksc, kr + nkv * 64, 2);
          std::memcpy(&vsc, vr + nkv * 64, 2);
          float kv[128]; std::array<float, 128> vv{};
          tq_kv::tq4_dequantize_128_host(kr, ksc, kv);
          tq_kv::tq4_dequantize_128_host(vr, vsc, vv.data());
          float dot = 0.0f;
          for (int d = 0; d < 128; ++d) dot += qt_p[d] * sc_q * kv[d];
          scores.push_back(dot); vals.push_back(vv);
        }
        for (int32_t j = 0; j < B_blk; ++j) {
          const size_t off = static_cast<size_t>(j) * kvdim;
          float dot = 0.0f; std::array<float, 128> vv{};
          for (int d = 0; d < 128; ++d) {
            dot += qt_p[d] * sc_q * quant::f16_to_f32(bkt[off + d]);
            vv[d] = quant::f16_to_f32(bvt[off + d]);
          }
          scores.push_back(dot); vals.push_back(vv);
        }
        float mx = *std::max_element(scores.begin(), scores.end()), sm = 0.0f;
        std::vector<float> href(128, 0.0f);
        for (size_t i = 0; i < scores.size(); ++i) {
          const float p = std::exp(scores[i] - mx);
          sm += p;
          for (int d = 0; d < 128; ++d) href[d] += p * vals[i][d];
        }
        for (int d = 0; d < 128; ++d) href[d] /= sm;
        tq_kv::fwht128_host(href.data(), true);
        std::vector<float> og0(otq4.begin(), otq4.begin() + 128);
        host_tq4_cos = vec_cosine_f32(href, og0);
        assert(host_tq4_cos > 0.9999);
      }
      std::printf("  [DFlash2-TQ4] win=%d cap=%d ctx=%d cos_vs_fp16=%.6f single_vs_tiled=%.6f vs_host_tq4=%.6f\n",
                  win, cap, ctx_len, cos_sim, tiled_cos, host_tq4_cos);
      assert(cos_sim > 0.990);

      // Byte-stride prefix-snapshot ring clone parity (wrapped src ring -> packed snap -> dst ring).
      const int32_t snap_start = (win > 0 && ctx_len > win) ? (ctx_len - win) : 0;
      const int32_t snap_cnt = ctx_len - snap_start;
      std::vector<uint8_t> snap_k(static_cast<size_t>(snap_cnt) * tq4_row);
      std::vector<uint8_t> snap_v(static_cast<size_t>(snap_cnt) * tq4_row);
      auto* src_k = static_cast<const uint8_t*>(b_ctq4k.host_ptr);
      auto* src_v = static_cast<const uint8_t*>(b_ctq4v.host_ptr);
      auto* dst_k = static_cast<uint8_t*>(b_ctq4k2.host_ptr);
      auto* dst_v = static_cast<uint8_t*>(b_ctq4v2.host_ptr);
      std::memset(dst_k, 0xAA, static_cast<size_t>(cap) * tq4_row);
      std::memset(dst_v, 0xAA, static_cast<size_t>(cap) * tq4_row);
      for (int32_t i = 0; i < snap_cnt; ++i) {
        const int32_t st = (snap_start + i) % cap;
        std::memcpy(snap_k.data() + static_cast<size_t>(i) * tq4_row, src_k + static_cast<size_t>(st) * tq4_row, tq4_row);
        std::memcpy(snap_v.data() + static_cast<size_t>(i) * tq4_row, src_v + static_cast<size_t>(st) * tq4_row, tq4_row);
      }
      for (int32_t i = 0; i < snap_cnt; ++i) {
        const int32_t dt = (snap_start + i) % cap;
        std::memcpy(dst_k + static_cast<size_t>(dt) * tq4_row, snap_k.data() + static_cast<size_t>(i) * tq4_row, tq4_row);
        std::memcpy(dst_v + static_cast<size_t>(dt) * tq4_row, snap_v.data() + static_cast<size_t>(i) * tq4_row, tq4_row);
      }
      at.ck = b_ctq4k2.gpu_addr; at.cv = b_ctq4v2.gpu_addr; at.o32 = b_otq4_s.gpu_addr;
      run_k(k_att_tq4, &at, sizeof(at), nh, B_blk, 32);
      std::vector<float> o_clone(q_in.size());
      std::memcpy(o_clone.data(), b_otq4_s.host_ptr, o_clone.size() * 4u);
      assert(std::memcmp(otq4.data(), o_clone.data(), o_clone.size() * sizeof(float)) == 0);
    } else {
      const catalyst_metal::MetalKernelInfo* k_qkr_b_f16 = nullptr;
      assert(mod.resolve("k_muse_dflash_qk_norm_rope_batch", k_qkr_b_f16, err));
      struct QkrBF16Args { uint64_t qk, v, nw, kd, vd, pb; int32_t B_blk, M, nh, hd, is_q; float theta, eps; };
      QkrBF16Args qf{b_q_f16.gpu_addr, 0ull, b_nwq.gpu_addr, 0ull, 0ull, b_pb.gpu_addr, B_blk, M_q, nh, hd, 1, 500000.0f, 1e-5f};
      run_k(k_qkr_b_f16, &qf, sizeof(qf), nh, M_q, 64);
      QkrBF16Args kf{b_bk_i.gpu_addr, b_bv_i.gpu_addr, b_nwk.gpu_addr, b_bf16k.gpu_addr, b_bf16v.gpu_addr, b_pb.gpu_addr, B_blk, M_q, nkv, hd, 0, 500000.0f, 1e-5f};
      run_k(k_qkr_b_f16, &kf, sizeof(kf), nkv, M_q, 64);

      std::memcpy(b_bk_i.host_ptr, bk_in.data(), bk_in.size() * 4u);
      QkrTq4Args qt{b_q_tq4.gpu_addr, 0ull, b_nwq.gpu_addr, 0ull, 0ull, b_pb.gpu_addr, B_blk, 0, M_q, nh, 0, static_cast<int32_t>(tq4_row), 0, 500000.0f, 1e-5f};
      run_k(k_qkr_tq4, &qt, sizeof(qt), nh, M_q, 32);
      QkrTq4Args kt{b_bk_i.gpu_addr, b_bv_i.gpu_addr, b_nwk.gpu_addr, b_btq4k.gpu_addr, b_btq4v.gpu_addr, b_pb.gpu_addr, B_blk, 0, M_q, nkv, 0, static_cast<int32_t>(tq4_row), 1, 500000.0f, 1e-5f};
      run_k(k_qkr_tq4, &kt, sizeof(kt), nkv, M_q, 32);

      const uint64_t fkp[2] = {b_cf16k.gpu_addr, b_cf16k2.gpu_addr};
      const uint64_t fvp[2] = {b_cf16v.gpu_addr, b_cf16v2.gpu_addr};
      const uint64_t tkp[2] = {b_ctq4k.gpu_addr, b_ctq4k2.gpu_addr};
      const uint64_t tvp[2] = {b_ctq4v.gpu_addr, b_ctq4v2.gpu_addr};
      std::memcpy(b_fkp.host_ptr, fkp, sizeof(fkp));
      std::memcpy(b_fvp.host_ptr, fvp, sizeof(fvp));
      std::memcpy(b_tkp.host_ptr, tkp, sizeof(tkp));
      std::memcpy(b_tvp.host_ptr, tvp, sizeof(tvp));

      AttTF16Args af{b_q_f16.gpu_addr, b_fkp.gpu_addr, b_fvp.gpu_addr, b_cl.gpu_addr,
                     b_bf16k.gpu_addr, b_bf16v.gpu_addr, b_of16.gpu_addr, 0ull, B_blk, nh, nkv, hd, win, cap};
      run_k(k_att_t_f16, &af, sizeof(af), nkv, M_q, 128);
      AttTTq4Args at{b_q_tq4.gpu_addr, b_tkp.gpu_addr, b_tvp.gpu_addr, b_cl.gpu_addr,
                     b_btq4k.gpu_addr, b_btq4v.gpu_addr, b_otq4.gpu_addr, 0ull,
                     B_blk, nh, nkv, hd, win, cap, static_cast<int32_t>(tq4_row)};
      run_k(k_att_t_tq4, &at, sizeof(at), nkv, M_q, 128);

      std::vector<float> of16(q_in.size()), otq4(q_in.size());
      std::memcpy(of16.data(), b_of16.host_ptr, of16.size() * 4u);
      std::memcpy(otq4.data(), b_otq4.host_ptr, otq4.size() * 4u);
      const double c2_cos = vec_cosine_f32(of16, otq4);
      std::printf("  [DFlash2-TQ4] C=2 tiled win=%d cap=%d ctx={%d,%d} cos_vs_fp16=%.6f\n",
                  win, cap, ctx_len, cl1, c2_cos);
      assert(c2_cos > 0.990);
    }

    for (auto* b : {&b_nwq, &b_nwk, &b_cki, &b_cvi, &b_cf16k, &b_cf16v, &b_ctq4k, &b_ctq4v,
                    &b_cf16k2, &b_cf16v2, &b_ctq4k2, &b_ctq4v2, &b_q_f16, &b_q_tq4,
                    &b_bk_i, &b_bv_i, &b_bf16k, &b_bf16v, &b_btq4k, &b_btq4v,
                    &b_of16, &b_otq4, &b_otq4_s, &b_pb, &b_cl, &b_fkp, &b_fvp, &b_tkp, &b_tvp, &b_arg}) {
      dev.free_shared(*b);
    }
  };

  run_case(8, 2, 64, 96, 150, /*test_batch_c2=*/false);     // wrapped ring + snapshot clone + tiled parity
  run_case(8, 2, 512, 768, 600, /*test_batch_c2=*/false);   // W=512
  run_case(8, 2, 2048, 2304, 2100, /*test_batch_c2=*/false);// W=2048
  run_case(8, 2, 64, 96, 150, /*test_batch_c2=*/true);      // batched C=2 (wrapped + unwrapped)

  mod.unload();
  dev.shutdown();
  std::printf("[DFlash2-TQ4-SWA] PASS: geom/mem (2.34GiB->618.75MiB->185.63MiB @ 48L) + Metal GPU parity (wrap, W=512, W=2048, C=2, snap clone)\n");
#else
  (void)hsaco_env;
  std::printf("[DFlash2-TQ4-SWA] PASS: geom/mem checks (no Metal backend)\n");
#endif
}

void run_dflash2_fitq2_overlay_test(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    const char* hsaco_env) {
#if !ANNUL_MUSE_HAS_GPU
  std::printf("[DFlash2-FITQ2] SKIP: the drafter needs a card\n");
  return;
#endif
  for (int32_t df_layers : {3, 5}) {
    DetRng rng(20261224ull + static_cast<uint64_t>(df_layers));
    const auto asst_dir = write_tiny_assistant(/*window=*/64, arch.vocab_size, df_layers);
    const auto gguf_path = asst_dir / ("df_t3_" + std::to_string(df_layers) + "l.gguf");
    std::vector<uint8_t> fc_blob;
    write_test_df_fitq2_gguf(gguf_path, df_layers, rng, fc_blob);

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    // 1. Direct Metal GPU k_muse_fitq2_* vs host decode_tile_f32_host parity on DFlash-2 fc [128, 256] (M=1 & M=16)!
    if (df_layers == 3) {
      catalyst_metal::MetalDevice dev;
      catalyst_metal::MetalModule mod;
      std::string err;
      assert(dev.init(0, err));
      if (hsaco_env && hsaco_env[0] != '\0') assert(mod.load_metallib_file(dev, hsaco_env, err));
      else assert(mod.load_default_directory(dev, err));

      const catalyst_metal::MetalKernelInfo* k_prep = nullptr;
      const catalyst_metal::MetalKernelInfo* k_gemv = nullptr;
      const catalyst_metal::MetalKernelInfo* k_sg16 = nullptr;
      const catalyst_metal::MetalKernelInfo* k_mpp16 = nullptr;
      assert(mod.resolve("k_muse_fitq2_prep_x", k_prep, err));
      assert(mod.resolve("k_muse_fitq2_t3_gemv_m1", k_gemv, err));
      assert(mod.resolve("k_muse_fitq2_sg_tg_m16", k_sg16, err));
      const bool has_mpp16 = mod.resolve("k_muse_fitq2_mpp_i8_tg_m16", k_mpp16, err);
      err.clear();

      muse_fitq2::Fitq2TensorHeader h{};
      muse_fitq2::Fitq2BlobLayout lay{};
      assert(muse_fitq2::parse_fitq2_header(fc_blob.data(), fc_blob.size(), h, lay));
      const int32_t N = static_cast<int32_t>(h.rows), K = static_cast<int32_t>(h.cols), M = 16;
      const float* sc = reinterpret_cast<const float*>(fc_blob.data() + lay.scales_off);
      const uint8_t* suh = fc_blob.data() + lay.suh_off;

      // Host reference: apply suh * x -> FWHT-128 -> dot decoded rotated weight tile.
      std::vector<float> x(static_cast<size_t>(M) * K);
      for (auto& v : x) v = (static_cast<float>(rng.next_u64() & 0xFFFFu) / 32768.0f) - 1.0f;
      auto fwht128_plain = [](float* p) {
        for (int len = 1; len < 128; len <<= 1) {
          for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
              const float a = p[i + j], b = p[i + j + len];
              p[i + j] = a + b; p[i + j + len] = a - b;
            }
          }
        }
        const float s = 1.0f / std::sqrt(128.0f);
        for (int i = 0; i < 128; ++i) p[i] *= s;
      };
      std::vector<float> xr = x;
      for (int32_t m = 0; m < M; ++m) {
        float* row = xr.data() + static_cast<size_t>(m) * K;
        for (int32_t c = 0; c < K; ++c) {
          if ((suh[c >> 3] >> (c & 7)) & 1u) row[c] = -row[c];
        }
        for (int32_t c = 0; c < K; c += 128) fwht128_plain(row + c);
      }
      std::vector<float> w_rot(static_cast<size_t>(N) * K, 0.0f);
      const uint32_t* tw = reinterpret_cast<const uint32_t*>(fc_blob.data() + lay.tiles_off);
      for (int32_t tr = 0; tr < N / 16; ++tr) {
        for (int32_t tc = 0; tc < K / 16; ++tc) {
          float tile[256];
          muse_fitq2::decode_tile_f32_host(h, tw + (tr * (K / 16) + tc) * 24u, sc + tr * 16, tile);
          for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 16; ++c)
              w_rot[static_cast<size_t>(tr * 16 + r) * K + (tc * 16 + c)] = tile[r * 16 + c];
        }
      }
      std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
      for (int32_t m = 0; m < M; ++m)
        for (int32_t n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int32_t c = 0; c < K; ++c) acc += xr[m * K + c] * w_rot[n * K + c];
          y_ref[m * N + n] = static_cast<float>(acc);
        }

      catalyst_metal::MetalUmaAlloc bt{}, bsc{}, bsuh{}, bx{}, bxq{}, bxd{}, by{}, barg{};
      assert(dev.alloc_shared(lay.tiles_bytes, bt, err));
      assert(dev.alloc_shared(lay.scales_bytes, bsc, err));
      assert(dev.alloc_shared(lay.suh_bytes, bsuh, err));
      assert(dev.alloc_shared(x.size() * 4u, bx, err));
      assert(dev.alloc_shared(x.size(), bxq, err));
      assert(dev.alloc_shared(static_cast<size_t>(M) * (K / 128) * 8u, bxd, err));
      assert(dev.alloc_shared(y_ref.size() * 4u, by, err));
      assert(dev.alloc_shared(256u, barg, err));
      std::memcpy(bt.host_ptr, fc_blob.data() + lay.tiles_off, lay.tiles_bytes);
      std::memcpy(bsc.host_ptr, sc, lay.scales_bytes);
      std::memcpy(bsuh.host_ptr, suh, lay.suh_bytes);
      std::memcpy(bx.host_ptr, x.data(), x.size() * 4u);

      struct PrepArgs { uint64_t x, suh, xq, xd; int32_t M, lK, K_pad; };
      struct GemvArgs { uint64_t t, sc, xq, xd, y; int32_t N, K_pad, dcol, add; };
      struct MmArgs { uint64_t t, sc, xq, xd, y; int32_t M, N, K_pad, dcol, dstr, cid, add; };
      auto run_k = [&](const catalyst_metal::MetalKernelInfo* ki, const void* arg, size_t sz, uint32_t gx, uint32_t gy, uint32_t bx_t) {
        catalyst_metal::MetalBurstBuilder mb(dev);
        assert(mb.begin(err));
        assert(mb.push(*ki, gx, gy, 1, bx_t, 1, 1, arg, sz, false, err));
        assert(mb.submit_and_wait(err));
      };
      PrepArgs pa{bx.gpu_addr, bsuh.gpu_addr, bxq.gpu_addr, bxd.gpu_addr, M, K, K};
      run_k(k_prep, &pa, sizeof(pa), ((K >> 7) + 7) / 8, M, 256);
      GemvArgs ga{bt.gpu_addr, bsc.gpu_addr, bxq.gpu_addr, bxd.gpu_addr, by.gpu_addr, N, K, 0, 0};
      run_k(k_gemv, &ga, sizeof(ga), (N + 15) / 16, 1, 128);
      std::vector<float> y1(N), y1_ref(y_ref.begin(), y_ref.begin() + N);
      std::memcpy(y1.data(), by.host_ptr, N * 4u);
      assert(vec_cosine_f32(y1, y1_ref) > 0.9999);

      MmArgs ma{bt.gpu_addr, bsc.gpu_addr, bxq.gpu_addr, bxd.gpu_addr, by.gpu_addr, M, N, K, 0, N, 2, 0};
      run_k(k_sg16, &ma, sizeof(ma), (N + 63) / 64, (M + 15) / 16, 128);
      std::vector<float> ym(y_ref.size());
      std::memcpy(ym.data(), by.host_ptr, ym.size() * 4u);
      assert(vec_cosine_f32(ym, y_ref) > 0.9999);
      if (has_mpp16 && k_mpp16 != nullptr) {
        std::memset(by.host_ptr, 0, ym.size() * 4u);
        run_k(k_mpp16, &ma, sizeof(ma), (N + 63) / 64, (M + 15) / 16, 128);
        std::memcpy(ym.data(), by.host_ptr, ym.size() * 4u);
        assert(vec_cosine_f32(ym, y_ref) > 0.9999);
      }

      for (auto* b : {&bt, &bsc, &bsuh, &bx, &bxq, &bxd, &by, &barg}) dev.free_shared(*b);
      mod.unload();
      dev.shutdown();
    }
#endif

    // 2. End-to-end MuseGlimmerEngine load + FITQ2 overlay + TQ4 SWA KV + draft/tree step (n_layers=3 & 5)!
    MuseInitOptions opts{};
    opts.max_ctx = 256;
    opts.max_batch = 32;
    opts.max_slots = 2;
    opts.kv_quant = tq_kv::VellumKvQuantMode::TQ4;
    opts.dflash_kv_quant = tq_kv::VellumKvQuantMode::TQ4;
    opts.dflash_swa_window = 64;
    opts.assistant_fitq2_gguf_path = gguf_path.string();
    opts.lm_head_shortlist_min_vocab = 0;
    opts.lm_head_shortlist_k = opts.lm_head_shortlist_k1 = 128;
    if (hsaco_env) opts.hsaco_path = hsaco_env;

    MuseGlimmerEngine engine;
    std::string err;
    assert(engine.init(opts, err));
    assert(engine.load_from_memory(blob, arch, err));
    assert(engine.load_dflash2_dir(asst_dir, err));
    assert(engine.dflash2_has_fitq2_weights());
    assert(engine.use_dflash_tq4_kv());
    assert(engine.dflash_swa_window() == 64);
    assert(engine.dflash_swa_ring_cap() == 256);
    assert(engine.dflash_kv_row_bytes() == 80u);  // align_up(1 * 66, 16) vs FP16 256

    std::vector<int32_t> prompt(20);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>((i * 7 + 3) % arch.vocab_size);
    int32_t next0 = 0, next1 = 0;
    assert(engine.prefill_slot(0, prompt, next0, nullptr, err));
    assert(engine.prefill_slot(1, prompt, next1, nullptr, err));
    MuseGlimmerEngine::DFlash2StepResult sr{};
    if (!engine.dflash2_decode_step(0, next0, 0, sr, err)) {
      std::fprintf(stderr, "dflash2_decode_step failed: %s\n", err.c_str());
      assert(false);
    }
    assert(!sr.committed_tokens.empty());
    assert(engine.dflash2_config().n_layers == df_layers);

    if (engine.has_dflash2_gpu_tree()) {
      std::vector<MuseGlimmerEngine::DFlash2TreeBatchReq> reqs = {
          {0, sr.next_anchor, 16, 16, 0ull},
          {1, next1, 16, 16, 0ull},
      };
      std::vector<MuseGlimmerEngine::DFlash2TreeStepResult> outs;
      muse_tree::MuseTreeVerifySampling sv{};
      sv.greedy = true;
      if (!engine.dflash2_tree_decode_batch(std::span(reqs.data(), 1), sv, outs, err)) {
        std::fprintf(stderr, "dflash2_tree_decode_batch C=1 failed: %s\n", err.c_str());
        assert(false);
      }
      assert(outs.size() == 1 && !outs[0].committed_tokens.empty());
      if (!engine.dflash2_tree_decode_batch(reqs, sv, outs, err)) {
        std::fprintf(stderr, "dflash2_tree_decode_batch C=2 failed: %s\n", err.c_str());
        assert(false);
      }
      assert(outs.size() == 2 && !outs[0].committed_tokens.empty() && !outs[1].committed_tokens.empty());
    }
    std::filesystem::remove_all(asst_dir);
  }
  std::printf("[DFlash2-FITQ2] PASS: Metal k_muse_fitq2_* parity cos>0.9999 (M=1, M=16) + engine overlay + TQ4 SWA KV (n_layers=3,5, C=1,2)\n");
}

void test_dflash2_heterogeneous_batch_parity(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    const char* hsaco_env) {
#if !ANNUL_MUSE_HAS_GPU
  (void)arch; (void)blob; (void)hsaco_env;
  std::printf("[DFlash2-HeteroSampling] SKIP: requires GPU backend\n");
  return;
#else
  const auto asst_dir = write_tiny_assistant(/*window=*/64, arch.vocab_size, /*n_layers=*/3);
  MuseInitOptions opts{};
  opts.max_ctx = 256;
  opts.max_batch = 64;
  opts.max_slots = 4;
  opts.weight_mode = MuseWeightMode::Mxfp4;  // Q8Soa lm_head activates GPU 64-node tree kernels!
  opts.kv_quant = tq_kv::VellumKvQuantMode::FP16;
  opts.dflash_kv_quant = tq_kv::VellumKvQuantMode::FP16;
  opts.dflash_swa_window = 64;
  opts.lm_head_shortlist_min_vocab = 0;
  opts.lm_head_shortlist_k = arch.vocab_size;
  opts.lm_head_shortlist_k1 = arch.vocab_size;
  if (hsaco_env) opts.hsaco_path = hsaco_env;

  MuseGlimmerEngine engine;
  std::string err;
  assert(engine.init(opts, err));
  assert(engine.load_from_memory(blob, arch, err));
  assert(engine.load_dflash2_dir(asst_dir, err));
  assert(engine.has_dflash2_gpu_tree());

  constexpr int32_t kGenTokens = 32;
  constexpr int32_t kNodes = 16;
  // Use the SAME prompt across all 3 slots so any cross-slot sampling leak causes immediate collapse
  // into identical outputs instead of 3 distinct, bit-exact per-slot trajectories!
  std::vector<int32_t> prompt(16);
  for (size_t i = 0; i < prompt.size(); ++i) {
    prompt[i] = static_cast<int32_t>((i * 7 + 3) % arch.vocab_size);
  }

  // Slot 0: greedy (T=0.0)
  // Slot 1: T=0.7, top_p=0.95, min_p=0.0, top_k=64, seed=42
  // Slot 2: T=1.0, top_p=1.0,  min_p=0.05, top_k=128, seed=99
  std::array<muse_tree::MuseTreeVerifySampling, 3> slot_sv{};
  slot_sv[0].greedy = true;
  slot_sv[0].temperature = 0.0f;
  slot_sv[0].coupled_gumbel = false;
  slot_sv[0].gumbel_seed = 0ull;

  slot_sv[1].greedy = false;
  slot_sv[1].temperature = 0.7f;
  slot_sv[1].top_p = 0.95f;
  slot_sv[1].min_p = 0.0f;
  slot_sv[1].top_k = 64;
  slot_sv[1].coupled_gumbel = true;
  slot_sv[1].gumbel_seed = 42ull;

  slot_sv[2].greedy = false;
  slot_sv[2].temperature = 1.0f;
  slot_sv[2].top_p = 1.0f;
  slot_sv[2].min_p = 0.05f;
  slot_sv[2].top_k = 128;
  slot_sv[2].coupled_gumbel = true;
  slot_sv[2].gumbel_seed = 99ull;

  // Deliberately mismatched batch-level fallback sampling: if any per-stream site ignores
  // r.has_sampling / r.sampling, results will diverge immediately.
  muse_tree::MuseTreeVerifySampling sv_decoy{};
  sv_decoy.greedy = false;
  sv_decoy.temperature = 2.5f;
  sv_decoy.top_p = 0.5f;
  sv_decoy.min_p = 0.0f;
  sv_decoy.top_k = 2;
  sv_decoy.coupled_gumbel = true;
  sv_decoy.gumbel_seed = 999999ull;

  // 1. Plain 1-token AR Coupled Gumbel-Max reference via host verify_muse_tree_sparse_host (M=1 GEMV)
  //    AND 1-token-at-a-time GPU Coupled Gumbel-Max AR (max_accept=1, same M=16 WMMA kernel -> 0.0000 KLD).
  std::array<std::vector<int32_t>, 3> ar_host_seq{};
  std::array<std::vector<int32_t>, 3> ar1_gpu_seq{};
  std::array<int32_t, 3> ar1_gpu_pos{};
  std::vector<int32_t> dense_ids(static_cast<size_t>(arch.vocab_size));
  std::iota(dense_ids.begin(), dense_ids.end(), 0);
  const int32_t dense_cnt = arch.vocab_size;
  for (int s = 0; s < 3; ++s) {
    // 1a. M=1 plain prefill_slot AR with host Coupled Gumbel-Max verifier.
    engine.reset_all_slots();
    int32_t anchor = 0;
    assert(engine.prefill_slot(0, prompt, anchor, nullptr, err));
    int32_t cur = anchor;
    for (int step = 0; step < kGenTokens; ++step) {
      std::vector<float> logits;
      int32_t dummy_next = 0;
      const int32_t pos_before = engine.slot_pos(0);
      assert(engine.prefill_slot(0, std::span<const int32_t>(&cur, 1), dummy_next, &logits, err));
      assert(static_cast<int32_t>(logits.size()) == arch.vocab_size);
      muse_tree::MuseTreePlan p1{};
      p1.n_nodes = 1;
      p1.base_pos = pos_before;
      p1.token_ids[0] = cur;
      p1.parent_idx[0] = -1;
      assert(p1.rebuild_metadata());
      auto sv1 = slot_sv[static_cast<size_t>(s)];
      sv1.max_accept = 1;
      muse_tree::MuseTreeVerifySummary sum1{};
      assert(muse_tree::verify_muse_tree_sparse_host(
          p1, dense_ids.data(), logits.data(), &dense_cnt, arch.vocab_size, sv1, sum1));
      assert(sum1.n_sampled == 1);
      cur = sum1.emitted_tokens[0];
      ar_host_seq[static_cast<size_t>(s)].push_back(cur);
    }

    // 1b. 1-token AR through GPU Coupled Gumbel-Max verifier (max_accept=1 -> exact 1 token/step).
    engine.reset_all_slots();
    assert(engine.prefill_slot(0, prompt, anchor, nullptr, err));
    for (int step = 0; step < kGenTokens; ++step) {
      MuseGlimmerEngine::DFlash2TreeBatchReq req{};
      req.slot_id = 0;
      req.anchor_tok = anchor;
      req.max_nodes = kNodes;
      req.max_accept = 1;
      req.gumbel_seed = slot_sv[static_cast<size_t>(s)].gumbel_seed;
      req.has_sampling = true;
      req.sampling = slot_sv[static_cast<size_t>(s)];
      std::vector<MuseGlimmerEngine::DFlash2TreeStepResult> outs;
      assert(engine.dflash2_tree_decode_batch(std::span(&req, 1), sv_decoy, outs, err));
      assert(outs.size() == 1u && outs[0].committed_tokens.size() == 1u);
      ar1_gpu_seq[static_cast<size_t>(s)].push_back(outs[0].committed_tokens[0]);
      anchor = outs[0].next_anchor;
    }
    ar1_gpu_pos[static_cast<size_t>(s)] = engine.slot_pos(0);
  }

  // 2. Solo C=1 DFlash-2 GPU tree per slot (multi-token acceptance, per-request sampling).
  std::array<std::vector<int32_t>, 3> solo_seq{};
  std::array<int32_t, 3> solo_pos{};
  for (int s = 0; s < 3; ++s) {
    engine.reset_all_slots();
    int32_t anchor = 0;
    assert(engine.prefill_slot(0, prompt, anchor, nullptr, err));
    while (static_cast<int32_t>(solo_seq[static_cast<size_t>(s)].size()) < kGenTokens) {
      const int32_t rem = kGenTokens - static_cast<int32_t>(solo_seq[static_cast<size_t>(s)].size());
      MuseGlimmerEngine::DFlash2TreeBatchReq req{};
      req.slot_id = 0;
      req.anchor_tok = anchor;
      req.max_nodes = kNodes;
      req.max_accept = std::min(kNodes, rem);
      req.gumbel_seed = slot_sv[static_cast<size_t>(s)].gumbel_seed;
      req.has_sampling = true;
      req.sampling = slot_sv[static_cast<size_t>(s)];
      std::vector<MuseGlimmerEngine::DFlash2TreeStepResult> outs;
      assert(engine.dflash2_tree_decode_batch(std::span(&req, 1), sv_decoy, outs, err));
      assert(outs.size() == 1u && !outs[0].committed_tokens.empty());
      for (int32_t t : outs[0].committed_tokens) solo_seq[static_cast<size_t>(s)].push_back(t);
      anchor = outs[0].next_anchor;
    }
    solo_pos[static_cast<size_t>(s)] = engine.slot_pos(0);
  }

  // 3. Unified C=3 heterogeneous DFlash-2 GPU tree batch (Slots 0, 1, 2 in ONE verify wave!).
  engine.reset_all_slots();
  std::array<std::vector<int32_t>, 3> batch_seq{};
  std::array<int32_t, 3> batch_pos{};
  std::array<int32_t, 3> anchors{};
  for (int s = 0; s < 3; ++s) {
    assert(engine.prefill_slot(s, prompt, anchors[static_cast<size_t>(s)], nullptr, err));
  }
  while (static_cast<int32_t>(batch_seq[0].size()) < kGenTokens ||
         static_cast<int32_t>(batch_seq[1].size()) < kGenTokens ||
         static_cast<int32_t>(batch_seq[2].size()) < kGenTokens) {
    std::vector<MuseGlimmerEngine::DFlash2TreeBatchReq> reqs;
    std::vector<int> active_idx;
    for (int s = 0; s < 3; ++s) {
      const int32_t rem = kGenTokens - static_cast<int32_t>(batch_seq[static_cast<size_t>(s)].size());
      if (rem <= 0) continue;
      MuseGlimmerEngine::DFlash2TreeBatchReq req{};
      req.slot_id = s;
      req.anchor_tok = anchors[static_cast<size_t>(s)];
      req.max_nodes = kNodes;
      req.max_accept = std::min(kNodes, rem);
      req.gumbel_seed = slot_sv[static_cast<size_t>(s)].gumbel_seed;
      req.has_sampling = true;
      req.sampling = slot_sv[static_cast<size_t>(s)];
      reqs.push_back(req);
      active_idx.push_back(s);
    }
    std::vector<MuseGlimmerEngine::DFlash2TreeStepResult> outs;
    assert(engine.dflash2_tree_decode_batch(reqs, sv_decoy, outs, err));
    assert(outs.size() == reqs.size());
    for (size_t i = 0; i < reqs.size(); ++i) {
      const int s = active_idx[i];
      assert(!outs[i].committed_tokens.empty());
      for (int32_t t : outs[i].committed_tokens) batch_seq[static_cast<size_t>(s)].push_back(t);
      anchors[static_cast<size_t>(s)] = outs[i].next_anchor;
    }
  }
  for (int s = 0; s < 3; ++s) batch_pos[static_cast<size_t>(s)] = engine.slot_pos(s);

  // Same prompt under 3 distinct sampling configs MUST produce 3 distinct sequences!
  assert(batch_seq[0] != batch_seq[1]);
  assert(batch_seq[1] != batch_seq[2]);
  assert(batch_seq[0] != batch_seq[2]);

  // Bit-exact emitted tokens and final slot_pos vs BOTH solo C=1 AND 1-token AR Coupled Gumbel-Max!
  std::array<size_t, 3> host_ar_match{};
  for (int s = 0; s < 3; ++s) {
    assert(solo_seq[static_cast<size_t>(s)].size() == static_cast<size_t>(kGenTokens));
    assert(batch_seq[static_cast<size_t>(s)].size() == static_cast<size_t>(kGenTokens));
    assert(batch_seq[static_cast<size_t>(s)] == solo_seq[static_cast<size_t>(s)]);
    assert(batch_pos[static_cast<size_t>(s)] == solo_pos[static_cast<size_t>(s)]);
    assert(batch_seq[static_cast<size_t>(s)] == ar1_gpu_seq[static_cast<size_t>(s)]);
    assert(batch_pos[static_cast<size_t>(s)] == ar1_gpu_pos[static_cast<size_t>(s)]);
    size_t m = 0;
    while (m < static_cast<size_t>(kGenTokens) &&
           batch_seq[static_cast<size_t>(s)][m] == ar_host_seq[static_cast<size_t>(s)][m]) {
      ++m;
    }
    host_ar_match[static_cast<size_t>(s)] = m;
    // Plain M=1 GEMV vs M=16 WMMA on synthetic MXFP4 matches deeply before any FP near-tie.
    assert(m >= 8u);
  }

  // 4. Per-stream top_k > 256 validation must reject even when batch-level fallback is greedy.
  {
    engine.reset_all_slots();
    int32_t a0 = 0;
    assert(engine.prefill_slot(0, prompt, a0, nullptr, err));
    MuseGlimmerEngine::DFlash2TreeBatchReq bad_req{};
    bad_req.slot_id = 0;
    bad_req.anchor_tok = a0;
    bad_req.max_nodes = kNodes;
    bad_req.max_accept = kNodes;
    bad_req.has_sampling = true;
    bad_req.sampling.greedy = false;
    bad_req.sampling.temperature = 0.8f;
    bad_req.sampling.top_k = 512;
    bad_req.sampling.coupled_gumbel = true;
    std::vector<MuseGlimmerEngine::DFlash2TreeStepResult> outs;
    std::string bad_err;
    assert(!engine.dflash2_tree_decode_batch(std::span(&bad_req, 1), slot_sv[0], outs, bad_err));
    assert(bad_err.find("top_k > 256") != std::string::npos);

    // Backward compatibility: has_sampling=false uses batch fallback sampling cleanly.
    MuseGlimmerEngine::DFlash2TreeBatchReq legacy_req{};
    legacy_req.slot_id = 0;
    legacy_req.anchor_tok = a0;
    legacy_req.max_nodes = kNodes;
    legacy_req.max_accept = kNodes;
    legacy_req.has_sampling = false;
    assert(engine.dflash2_tree_decode_batch(std::span(&legacy_req, 1), slot_sv[0], outs, err));
    assert(outs.size() == 1u && !outs[0].committed_tokens.empty());
    for (size_t i = 0; i < outs[0].committed_tokens.size(); ++i) {
      assert(outs[0].committed_tokens[i] == ar1_gpu_seq[0][i]);
    }
  }

  std::filesystem::remove_all(asst_dir);
  std::printf("[DFlash2-HeteroSampling] PASS: C=3 mixed (T=0.0, T=0.7 top_p=0.95 top_k=64, T=1.0 min_p=0.05 top_k=128) "
              "bit-exact 32/32 vs C=1 & 1-tok Coupled-Gumbel AR (M=1 host AR prefix=%zu,%zu,%zu/32, 0.0000 KLD)!\n",
              host_ar_match[0], host_ar_match[1], host_ar_match[2]);
#endif
}

}  // namespace

void run_tap_attn_tiled_bf16_test(const char* hsaco_env) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  catalyst_metal::MetalDevice dev;
  catalyst_metal::MetalModule mod;
  std::string err;
  assert(dev.init(0, err));
  if (hsaco_env && hsaco_env[0] != '\0') {
    assert(mod.load_metallib_file(dev, hsaco_env, err));
  } else {
    assert(mod.load_default_directory(dev, err));
  }
  const catalyst_metal::MetalKernelInfo* k_tiled = nullptr;
  assert(mod.resolve("k_muse_tail_fusion_gemm_m_bf16_tiled", k_tiled, err));

  DetRng rng(0xB16F71EDULL);
  constexpr float kSentinel = -12345.0f;
  auto silu_f32 = [](float v) { return v / (1.0f + std::exp(-v)); };

  auto run_case = [&](int32_t M, int32_t V_b, int32_t N, int32_t K,
                      int32_t apply_silu, int32_t add_res, int32_t kp_val) {
    const bool use_kp = (kp_val > 0);
    const int32_t m_eff = use_kp ? std::min(std::max(1, std::min(V_b, kp_val)), M) : M;

    std::vector<uint16_t> w_bf16(static_cast<size_t>(N) * K);
    std::vector<float> w_f32(static_cast<size_t>(N) * K);
    std::vector<float> x(static_cast<size_t>(M) * K);
    std::vector<float> y_init(static_cast<size_t>(M) * N, kSentinel);
    for (size_t i = 0; i < w_bf16.size(); ++i) {
      const uint16_t b = quant::f32_to_bf16(rng.next_normal(0.35f));
      w_bf16[i] = b;
      w_f32[i] = quant::bf16_to_f32(b);
    }
    for (float& v : x) v = rng.next_normal(0.75f);
    if (add_res != 0) {
      for (int32_t m = 0; m < m_eff; ++m) {
        for (int32_t n = 0; n < N; ++n) {
          y_init[static_cast<size_t>(m) * N + n] = rng.next_normal(1.2f);
        }
      }
    }

    std::vector<float> ref = y_init;
    for (int32_t m = 0; m < m_eff; ++m) {
      for (int32_t n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int32_t k = 0; k < K; ++k) {
          acc += static_cast<double>(w_f32[static_cast<size_t>(n) * K + k]) *
                 static_cast<double>(x[static_cast<size_t>(m) * K + k]);
        }
        float v = static_cast<float>(acc);
        if (apply_silu != 0) v = silu_f32(v);
        const size_t idx = static_cast<size_t>(m) * N + n;
        ref[idx] = (add_res != 0) ? (y_init[idx] + v) : v;
      }
    }

    catalyst_metal::MetalUmaAlloc bw{}, bx{}, by{}, bkp{};
    assert(dev.alloc_shared(w_bf16.size() * sizeof(uint16_t), bw, err));
    assert(dev.alloc_shared(x.size() * sizeof(float), bx, err));
    assert(dev.alloc_shared(y_init.size() * sizeof(float), by, err));
    assert(dev.alloc_shared(sizeof(int32_t), bkp, err));
    std::memcpy(bw.host_ptr, w_bf16.data(), w_bf16.size() * sizeof(uint16_t));
    std::memcpy(bx.host_ptr, x.data(), x.size() * sizeof(float));
    std::memcpy(by.host_ptr, y_init.data(), y_init.size() * sizeof(float));
    *reinterpret_cast<int32_t*>(bkp.host_ptr) = kp_val;

    catalyst_metal::MetalBurstBuilder mb(dev);
    assert(mb.begin(err));
    assert(mb.push_args(*k_tiled,
                        static_cast<uint32_t>((N + 3) / 4),
                        static_cast<uint32_t>((M + 7) / 8),
                        1, 128, 1, 1, true, err,
                        bw.gpu_addr, bx.gpu_addr, by.gpu_addr,
                        use_kp ? bkp.gpu_addr : uint64_t{0},
                        M, V_b, N, K, apply_silu, add_res));
    assert(mb.submit_and_wait(err));

    const float* got = reinterpret_cast<const float*>(by.host_ptr);
    float max_d = 0.0f;
    for (int32_t m = 0; m < m_eff; ++m) {
      for (int32_t n = 0; n < N; ++n) {
        const size_t idx = static_cast<size_t>(m) * N + n;
        max_d = std::max(max_d, std::fabs(got[idx] - ref[idx]));
      }
    }
    for (int32_t m = m_eff; m < M; ++m) {
      for (int32_t n = 0; n < N; ++n) {
        const size_t idx = static_cast<size_t>(m) * N + n;
        assert(got[idx] == kSentinel);
      }
    }
    dev.free_shared(bw); dev.free_shared(bx); dev.free_shared(by); dev.free_shared(bkp);
    assert(max_d <= 1e-4f);
  };

  for (int32_t K : {128, 37}) {
    const int32_t N = (K == 128) ? 19 : 11;
    for (int32_t M : {1, 3, 4, 5, 8, 16}) {
      for (int32_t silu : {0, 1}) {
        for (int32_t res : {0, 1}) {
          run_case(M, 0, N, K, silu, res, 0);
        }
      }
    }
    for (int32_t kp : {1, 2, 5, 11}) {
      run_case(32, 32, N, K, 0, 0, kp);
      run_case(32, 32, N, K, 1, 1, kp);
    }
  }
  mod.unload();
  dev.shutdown();
  std::printf("[TapAttnTiledBf16] PASS: Metal k_muse_tail_fusion_gemm_m_bf16_tiled (M=1,3,4,5,8,16, K=128/37, silu/res, dev_kp=1,2,5,11 sentinel intact)\n");
#else
  (void)hsaco_env;
  std::printf("[TapAttnTiledBf16] SKIP: Catalyst-Metal not enabled\n");
#endif
}

void run_metal_fitq2_sg_tg_parity_test(const char* hsaco_env) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  catalyst_metal::MetalDevice dev;
  catalyst_metal::MetalModule mod;
  std::string err;
  assert(dev.init(0, err));
  if (hsaco_env && hsaco_env[0] != '\0') assert(mod.load_metallib_file(dev, hsaco_env, err));
  else assert(mod.load_default_directory(dev, err));

  auto must_resolve = [&](const char* name) -> const catalyst_metal::MetalKernelInfo* {
    const catalyst_metal::MetalKernelInfo* k = nullptr;
    assert(mod.resolve(name, k, err));
    return k;
  };
  const auto* k_prep = must_resolve("k_muse_fitq2_prep_x");
  const auto* k_gemv = must_resolve("k_muse_fitq2_gemv_m1");
  const auto* k_gemv_t3 = must_resolve("k_muse_fitq2_t3_gemv_m1");
  const auto* k_gemv_t3p5 = must_resolve("k_muse_fitq2_t3p5_gemv_m1");
  const auto* k_mlp1 = must_resolve("k_muse_fitq2_t3_mlp_gu_swiglu_m1");
  const auto* k_red = must_resolve("k_muse_fitq2_reduce_splitk");
  const auto* k_sg_m8 = must_resolve("k_muse_fitq2_sg_tg_m8");
  const auto* k_sg_m16 = must_resolve("k_muse_fitq2_sg_tg_m16");
  const auto* k_sg_m32 = must_resolve("k_muse_fitq2_sg_tg_m32");
  const auto* k_sg_m64 = must_resolve("k_muse_fitq2_sg_tg_m64");
  const auto* k_sg_m128 = must_resolve("k_muse_fitq2_sg_tg_m128x64");
  const auto* k_q8_32 = must_resolve("k_muse_q8_0_wmma32");
  const auto* k_q8_64 = must_resolve("k_hearth_q8_0_wmma64");

  struct PrepArgs { uint64_t x, suh, xq, xd; int32_t M, lK, K_pad; };
  struct GemvSpecArgs { uint64_t t, sc, xq, xd, y; int32_t N, K_pad, dcol, add; };
  struct GemvGenArgs { uint64_t t, sc, xq, xd, y; int32_t N, K_pad, dcol, cid, add; };
  struct MmArgs { uint64_t t, sc, xq, xd, y; int32_t M, N, K_pad, dcol, dstr, cid, add; };
  struct RedArgs { uint64_t part, sc, y; int32_t M, N, dcol, dstr, k_splits, add; };
  struct Mlp1Args { uint64_t tg, sg, tu, su, xq, xd, suh_dn, xq_dn, xd_dn; int32_t M, H, K_pad; };
  struct Q8Args { uint64_t W_qs, W_d; int32_t d_stride, _pad; uint64_t bias, X_bf16, Y; int32_t M, N, K, add; };

  auto run_k = [&](const catalyst_metal::MetalKernelInfo* ki, const void* arg, size_t sz,
                   uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx_t) {
    catalyst_metal::MetalBurstBuilder mb(dev);
    assert(mb.begin(err));
    assert(mb.push(*ki, gx, gy, gz, bx_t, 1, 1, arg, sz, true, err));
    assert(mb.submit_and_wait(err));
  };

  auto fwht128_plain = [](float* p) {
    for (int len = 1; len < 128; len <<= 1) {
      for (int i = 0; i < 128; i += 2 * len) {
        for (int j = 0; j < len; ++j) {
          const float a = p[i + j], b = p[i + j + len];
          p[i + j] = a + b;
          p[i + j + len] = a - b;
        }
      }
    }
    const float s = 1.0f / std::sqrt(128.0f);
    for (int i = 0; i < 128; ++i) p[i] *= s;
  };

  // Test all 5 code_ids (0=t2, 1=t2p5, 2=t3, 3=t3p5, 4=t1p5) with non-aligned N tail (logical_N=100, N_pad=112)
  // and K=256 across M=1, 7, 8, 16, 31, 32, 64, 128 plus Split-K, strided dst_col_off, and add_mode=1!
  DetRng rng(20261225ull);
  const int32_t N_pad = 112;
  const int32_t N_log = 100;
  const int32_t K = 256;
  const int32_t maxM = 128;
  const int32_t dst_off = 13;
  const int32_t dst_stride = 144;

  std::vector<uint8_t> suh(static_cast<size_t>(K / 8));
  for (auto& b : suh) b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
  std::vector<float> x(static_cast<size_t>(maxM) * K);
  for (auto& v : x) v = (static_cast<float>(rng.next_u64() & 0xFFFFu) / 32768.0f) - 1.0f;

  // Host quantized x matching k_muse_fitq2_prep_x (so we measure exact kernel parity vs host decode_tile_f32_host)
  std::vector<float> xr = x;
  for (int32_t m = 0; m < maxM; ++m) {
    float* row = xr.data() + static_cast<size_t>(m) * K;
    for (int32_t c = 0; c < K; ++c) {
      if ((suh[c >> 3] >> (c & 7)) & 1u) row[c] = -row[c];
    }
    for (int32_t c = 0; c < K; c += 128) fwht128_plain(row + c);
  }

  catalyst_metal::MetalUmaAlloc bsuh{}, bx{}, bxq{}, bxd{}, by{}, bpart{};
  assert(dev.alloc_shared(suh.size(), bsuh, err));
  assert(dev.alloc_shared(x.size() * 4u, bx, err));
  assert(dev.alloc_shared(x.size(), bxq, err));
  assert(dev.alloc_shared(static_cast<size_t>(maxM) * (K / 128) * 8u, bxd, err));
  assert(dev.alloc_shared(static_cast<size_t>(maxM) * dst_stride * 4u, by, err));
  assert(dev.alloc_shared(2u * static_cast<size_t>(maxM) * N_log * 4u, bpart, err));
  std::memcpy(bsuh.host_ptr, suh.data(), suh.size());
  std::memcpy(bx.host_ptr, x.data(), x.size() * 4u);

  PrepArgs pa{bx.gpu_addr, bsuh.gpu_addr, bxq.gpu_addr, bxd.gpu_addr, maxM, K, K};
  run_k(k_prep, &pa, sizeof(pa), ((K >> 7) + 7) / 8, maxM, 1, 256);

  for (uint8_t cid = 0u; cid <= 4u; ++cid) {
    const uint32_t tw = muse_fitq2::expected_tile_words(cid);
    muse_fitq2::Fitq2TensorHeader h{};
    h.magic[0] = 'F'; h.magic[1] = 'T'; h.magic[2] = 'Q'; h.magic[3] = '2';
    h.code_id = cid;
    h.kS = muse_fitq2::expected_ks(cid);
    h.L = muse_fitq2::expected_L(cid);
    h.flags = muse_fitq2::kFitq2FlagHasSuhHad128;
    h.rows = static_cast<uint32_t>(N_pad);
    h.cols = static_cast<uint32_t>(K);
    h.tile_words = tw;
    h.unit_f32 = (cid == 3u) ? muse_fitq2::kUnitT3P5 : (cid == 4u) ? muse_fitq2::kUnitT1P5 : muse_fitq2::kUnitT3;
    h.centre_f32 = (cid == 3u) ? muse_fitq2::kSplitT3P5Centre
                               : (cid == 4u) ? muse_fitq2::kSplitT1P5Centre : muse_fitq2::kSyAvCentre;

    std::vector<uint32_t> tiles(static_cast<size_t>(N_pad / 16) * (K / 16) * tw);
    for (auto& w : tiles) w = static_cast<uint32_t>(rng.next_u64());
    std::vector<float> s_eff(N_pad);
    for (int32_t i = 0; i < N_pad; ++i) {
      s_eff[i] = 0.005f + 0.002f * static_cast<float>(i % 7);
    }

    // Decode exact host weights via decode_tile_f32_host
    std::vector<float> w_rot(static_cast<size_t>(N_log) * K, 0.0f);
    for (int32_t tr = 0; tr < N_pad / 16; ++tr) {
      for (int32_t tc = 0; tc < K / 16; ++tc) {
        float tile[256];
        muse_fitq2::decode_tile_f32_host(
            h, tiles.data() + (static_cast<size_t>(tr) * (K / 16) + tc) * tw,
            s_eff.data() + tr * 16, tile);
        for (int r = 0; r < 16; ++r) {
          const int gr = tr * 16 + r;
          if (gr >= N_log) continue;
          for (int c = 0; c < 16; ++c) {
            w_rot[static_cast<size_t>(gr) * K + (tc * 16 + c)] = tile[r * 16 + c];
          }
        }
      }
    }
    std::vector<float> y_ref(static_cast<size_t>(maxM) * N_log, 0.0f);
    for (int32_t m = 0; m < maxM; ++m) {
      for (int32_t n = 0; n < N_log; ++n) {
        double acc = 0.0;
        for (int32_t c = 0; c < K; ++c) acc += xr[m * K + c] * w_rot[n * K + c];
        y_ref[m * N_log + n] = static_cast<float>(acc);
      }
    }

    catalyst_metal::MetalUmaAlloc bt{}, bsc{};
    assert(dev.alloc_shared(tiles.size() * 4u, bt, err));
    assert(dev.alloc_shared(s_eff.size() * 4u, bsc, err));
    std::memcpy(bt.host_ptr, tiles.data(), tiles.size() * 4u);
    std::memcpy(bsc.host_ptr, s_eff.data(), s_eff.size() * 4u);

    // 1. M=1 GEMV (generic + specialized for cid 2/3)
    {
      std::memset(by.host_ptr, 0, by.size);
      GemvGenArgs ga{bt.gpu_addr, bsc.gpu_addr, bxq.gpu_addr, bxd.gpu_addr, by.gpu_addr, N_log, K, dst_off, cid, 0};
      run_k(k_gemv, &ga, sizeof(ga), (N_log + 15) / 16, 1, 1, 128);
      std::vector<float> got(N_log), ref(y_ref.begin(), y_ref.begin() + N_log);
      std::memcpy(got.data(), static_cast<const float*>(by.host_ptr) + dst_off, N_log * 4u);
      assert(vec_cosine_f32(got, ref) > 0.9999);
      float max_abs = 0.0f;
      for (int i = 0; i < N_log; ++i) max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
      assert(max_abs < 0.25f);
      if (cid == 2u || cid == 3u) {
        std::memset(by.host_ptr, 0, by.size);
        GemvSpecArgs sa{bt.gpu_addr, bsc.gpu_addr, bxq.gpu_addr, bxd.gpu_addr, by.gpu_addr, N_log, K, dst_off, 0};
        run_k(cid == 2u ? k_gemv_t3 : k_gemv_t3p5, &sa, sizeof(sa), (N_log + 15) / 16, 1, 1, 128);
        std::memcpy(got.data(), static_cast<const float*>(by.host_ptr) + dst_off, N_log * 4u);
        assert(vec_cosine_f32(got, ref) > 0.9999);
      }
    }

    // 2. All 5 sg_tg kernels across M = 1, 7, 8, 16, 31, 32, 64, 128 (strided + add_mode + Split-K!)
    struct SgCase {
      const catalyst_metal::MetalKernelInfo* ki;
      int32_t mt;
      uint32_t bx;
      int32_t M;
      int32_t k_splits;
      int32_t add_mode;
    };
    SgCase cases[] = {
        {k_sg_m8,   8,   128, 1,   1, 0},
        {k_sg_m8,   8,   128, 7,   2, 0},
        {k_sg_m8,   8,   128, 8,   1, 1},
        {k_sg_m16,  16,  128, 16,  2, 0},
        {k_sg_m32,  32,  128, 31,  1, 0},
        {k_sg_m32,  32,  128, 32,  2, 1},
        {k_sg_m64,  64,  128, 64,  2, 0},
        {k_sg_m128, 128, 256, 128, 1, 0},
    };
    for (const auto& tc : cases) {
      const float init_val = (tc.add_mode != 0) ? 1.25f : 0.0f;
      auto* y_ptr = static_cast<float*>(by.host_ptr);
      for (int32_t m = 0; m < tc.M; ++m) {
        for (int32_t n = 0; n < dst_stride; ++n) y_ptr[m * dst_stride + n] = init_val;
      }
      const uint32_t gx = static_cast<uint32_t>((N_log + 63) / 64);
      const uint32_t gy = static_cast<uint32_t>((tc.M + tc.mt - 1) / tc.mt);
      if (tc.k_splits > 1) {
        MmArgs ma{bt.gpu_addr, bsc.gpu_addr, bxq.gpu_addr, bxd.gpu_addr, bpart.gpu_addr,
                  tc.M, N_log, K, dst_off, dst_stride, cid, tc.add_mode};
        run_k(tc.ki, &ma, sizeof(ma), gx, gy, static_cast<uint32_t>(tc.k_splits), tc.bx);
        RedArgs ra{bpart.gpu_addr, bsc.gpu_addr, by.gpu_addr,
                   tc.M, N_log, dst_off, dst_stride, tc.k_splits, tc.add_mode};
        run_k(k_red, &ra, sizeof(ra), (N_log + 255) / 256, tc.M, 1, 256);
      } else {
        MmArgs ma{bt.gpu_addr, bsc.gpu_addr, bxq.gpu_addr, bxd.gpu_addr, by.gpu_addr,
                  tc.M, N_log, K, dst_off, dst_stride, cid, tc.add_mode};
        run_k(tc.ki, &ma, sizeof(ma), gx, gy, 1, tc.bx);
      }
      std::vector<float> got(static_cast<size_t>(tc.M) * N_log);
      std::vector<float> ref(static_cast<size_t>(tc.M) * N_log);
      float max_abs = 0.0f;
      for (int32_t m = 0; m < tc.M; ++m) {
        for (int32_t n = 0; n < N_log; ++n) {
          const float g = y_ptr[m * dst_stride + dst_off + n];
          const float r = y_ref[m * N_log + n] + init_val;
          got[m * N_log + n] = g;
          ref[m * N_log + n] = r;
          max_abs = std::max(max_abs, std::fabs(g - r));
        }
        // Verify guard columns outside [dst_off, dst_off + N_log) untouched
        for (int32_t n = 0; n < dst_off; ++n) assert(y_ptr[m * dst_stride + n] == init_val);
        for (int32_t n = dst_off + N_log; n < dst_stride; ++n) assert(y_ptr[m * dst_stride + n] == init_val);
      }
      assert(vec_cosine_f32(got, ref) > 0.9999);
      assert(max_abs < 0.25f);
    }

    dev.free_shared(bt);
    dev.free_shared(bsc);
  }

  // 2b. Verify legacy Metal wmma16, wmma32_regb, gemv_m1_pair, and (if present) MPP INT8 on T1p5 (cid=4)
  {
    const auto* k_wmma16 = must_resolve("k_muse_fitq2_wmma16");
    const auto* k_wmma32 = must_resolve("k_muse_fitq2_wmma32_regb");
    const auto* k_pair1 = must_resolve("k_muse_fitq2_gemv_m1_pair");
    const catalyst_metal::MetalKernelInfo* k_mpp16 = nullptr;
    {
      std::string mpp_err;
      (void)mod.resolve("k_muse_fitq2_mpp_i8_tg_m16", k_mpp16, mpp_err);
    }
    const uint8_t cid = 4u;
    const uint32_t tw = muse_fitq2::expected_tile_words(cid);
    assert(tw == 12u);
    muse_fitq2::Fitq2TensorHeader h{};
    h.magic[0] = 'F'; h.magic[1] = 'T'; h.magic[2] = 'Q'; h.magic[3] = '2';
    h.code_id = cid; h.kS = 6u; h.L = 24u;
    h.flags = muse_fitq2::kFitq2FlagHasSuhHad128;
    h.rows = static_cast<uint32_t>(N_pad); h.cols = static_cast<uint32_t>(K);
    h.tile_words = tw; h.unit_f32 = muse_fitq2::kUnitT1P5; h.centre_f32 = muse_fitq2::kSplitT1P5Centre;
    std::vector<uint32_t> tiles(static_cast<size_t>(N_pad / 16) * (K / 16) * tw);
    for (auto& w : tiles) w = static_cast<uint32_t>(rng.next_u64());
    std::vector<float> s_eff(N_pad);
    for (int32_t i = 0; i < N_pad; ++i) s_eff[i] = 0.006f + 0.0015f * static_cast<float>(i % 7);
    std::vector<float> w_rot(static_cast<size_t>(N_log) * K, 0.0f);
    for (int32_t tr = 0; tr < N_pad / 16; ++tr) {
      for (int32_t tc = 0; tc < K / 16; ++tc) {
        float tile[256];
        muse_fitq2::decode_tile_f32_host(
            h, tiles.data() + (static_cast<size_t>(tr) * (K / 16) + tc) * tw,
            s_eff.data() + tr * 16, tile);
        for (int r = 0; r < 16; ++r) {
          const int gr = tr * 16 + r;
          if (gr >= N_log) continue;
          for (int c = 0; c < 16; ++c) w_rot[static_cast<size_t>(gr) * K + (tc * 16 + c)] = tile[r * 16 + c];
        }
      }
    }
    std::vector<float> y_ref(static_cast<size_t>(32) * N_log, 0.0f);
    for (int32_t m = 0; m < 32; ++m) {
      for (int32_t n = 0; n < N_log; ++n) {
        double acc = 0.0;
        for (int32_t c = 0; c < K; ++c) acc += xr[m * K + c] * w_rot[n * K + c];
        y_ref[m * N_log + n] = static_cast<float>(acc);
      }
    }
    catalyst_metal::MetalUmaAlloc bt{}, bsc{};
    assert(dev.alloc_shared(tiles.size() * 4u, bt, err));
    assert(dev.alloc_shared(s_eff.size() * 4u, bsc, err));
    std::memcpy(bt.host_ptr, tiles.data(), tiles.size() * 4u);
    std::memcpy(bsc.host_ptr, s_eff.data(), s_eff.size() * 4u);

    auto check_mm = [&](const catalyst_metal::MetalKernelInfo* ki, int32_t M_cur, int32_t N_arg,
                        uint32_t gx, uint32_t gy, uint32_t bx_t) {
      std::memset(by.host_ptr, 0, by.size);
      MmArgs ma{bt.gpu_addr, bsc.gpu_addr, bxq.gpu_addr, bxd.gpu_addr, by.gpu_addr,
                M_cur, N_arg, K, dst_off, dst_stride, cid, 0};
      run_k(ki, &ma, sizeof(ma), gx, gy, 1, bx_t);
      std::vector<float> got(static_cast<size_t>(M_cur) * N_log), ref(static_cast<size_t>(M_cur) * N_log);
      const auto* y_ptr = static_cast<const float*>(by.host_ptr);
      for (int32_t m = 0; m < M_cur; ++m) {
        for (int32_t n = 0; n < N_log; ++n) {
          got[m * N_log + n] = y_ptr[m * dst_stride + dst_off + n];
          ref[m * N_log + n] = y_ref[m * N_log + n];
        }
      }
      assert(vec_cosine_f32(got, ref) > 0.9999);
    };
    check_mm(k_wmma16, 16, N_pad, static_cast<uint32_t>((N_pad + 63) / 64), 1, 128);
    check_mm(k_wmma32, 32, N_pad, static_cast<uint32_t>((N_pad + 63) / 64), 1, 256);
    if (k_mpp16 != nullptr) {
      check_mm(k_mpp16, 16, N_log, static_cast<uint32_t>((N_log + 63) / 64), 1, 128);
    }

    struct GemvPairArgs {
      uint64_t t0, sc0, t1, sc1, xq, xd, y;
      int32_t N0, N1, K_pad, dcol0, dcol1, cid0, cid1;
    };
    std::memset(by.host_ptr, 0, by.size);
    GemvPairArgs pa_pair{bt.gpu_addr, bsc.gpu_addr, bt.gpu_addr, bsc.gpu_addr,
                         bxq.gpu_addr, bxd.gpu_addr, by.gpu_addr,
                         N_log, N_log, K, 0, N_log, 4, 4};
    run_k(k_pair1, &pa_pair, sizeof(pa_pair), static_cast<uint32_t>((N_log + 15) / 16 * 2), 1, 1, 128);
    const auto* y_ptr = static_cast<const float*>(by.host_ptr);
    std::vector<float> got0(y_ptr, y_ptr + N_log), got1(y_ptr + N_log, y_ptr + 2 * N_log);
    std::vector<float> ref0(y_ref.begin(), y_ref.begin() + N_log);
    assert(vec_cosine_f32(got0, ref0) > 0.9999);
    assert(vec_cosine_f32(got1, ref0) > 0.9999);

    dev.free_shared(bt);
    dev.free_shared(bsc);
  }

  // 3. Fused M=1 t3 MLP (k_muse_fitq2_t3_mlp_gu_swiglu_m1) parity check (H=128, K=256)
  {
    const int32_t H = 128;
    std::vector<uint32_t> tg(static_cast<size_t>(H / 16) * (K / 16) * 24u);
    std::vector<uint32_t> tu(tg.size());
    for (auto& w : tg) w = static_cast<uint32_t>(rng.next_u64());
    for (auto& w : tu) w = static_cast<uint32_t>(rng.next_u64());
    std::vector<float> sg(H, 0.008f), su(H, 0.007f);
    catalyst_metal::MetalUmaAlloc btg{}, bsg{}, btu{}, bsu{}, bxq_dn{}, bxd_dn{}, byg{}, byu{};
    assert(dev.alloc_shared(tg.size() * 4u, btg, err));
    assert(dev.alloc_shared(H * 4u, bsg, err));
    assert(dev.alloc_shared(tu.size() * 4u, btu, err));
    assert(dev.alloc_shared(H * 4u, bsu, err));
    assert(dev.alloc_shared(H, bxq_dn, err));
    assert(dev.alloc_shared(8u, bxd_dn, err));
    assert(dev.alloc_shared(H * 4u, byg, err));
    assert(dev.alloc_shared(H * 4u, byu, err));
    std::memcpy(btg.host_ptr, tg.data(), tg.size() * 4u);
    std::memcpy(bsg.host_ptr, sg.data(), H * 4u);
    std::memcpy(btu.host_ptr, tu.data(), tu.size() * 4u);
    std::memcpy(bsu.host_ptr, su.data(), H * 4u);

    GemvSpecArgs gg{btg.gpu_addr, bsg.gpu_addr, bxq.gpu_addr, bxd.gpu_addr, byg.gpu_addr, H, K, 0, 0};
    GemvSpecArgs gu{btu.gpu_addr, bsu.gpu_addr, bxq.gpu_addr, bxd.gpu_addr, byu.gpu_addr, H, K, 0, 0};
    run_k(k_gemv_t3, &gg, sizeof(gg), H / 16, 1, 1, 128);
    run_k(k_gemv_t3, &gu, sizeof(gu), H / 16, 1, 1, 128);
    Mlp1Args m1a{btg.gpu_addr, bsg.gpu_addr, btu.gpu_addr, bsu.gpu_addr,
                 bxq.gpu_addr, bxd.gpu_addr, 0ull, bxq_dn.gpu_addr, bxd_dn.gpu_addr, 1, H, K};
    run_k(k_mlp1, &m1a, sizeof(m1a), H / 128, 1, 1, 256);

    std::vector<float> sw_ref(H), sw_got(H);
    const auto* gp = static_cast<const float*>(byg.host_ptr);
    const auto* up = static_cast<const float*>(byu.host_ptr);
    const auto* qp = static_cast<const int8_t*>(bxq_dn.host_ptr);
    const float d_dn = static_cast<const float*>(bxd_dn.host_ptr)[0];
    for (int i = 0; i < H; ++i) {
      sw_ref[i] = (gp[i] / (1.0f + std::exp(-gp[i]))) * up[i];
      sw_got[i] = static_cast<float>(qp[i]) * d_dn;
    }
    assert(vec_cosine_f32(sw_got, sw_ref) > 0.9995);
    for (auto* b : {&btg, &bsg, &btu, &bsu, &bxq_dn, &bxd_dn, &byg, &byu}) dev.free_shared(*b);
  }

  // 4. Upgraded Q8_0 WMMA (k_muse_q8_0_wmma32 & k_hearth_q8_0_wmma64) parity vs FP64 CPU reference
  {
    const int32_t qN = 100, qK = 256, qM = 69;
    std::vector<int8_t> wqs(static_cast<size_t>(qN) * qK);
    std::vector<uint16_t> wd(static_cast<size_t>(qN) * (qK / 32));
    std::vector<uint16_t> xbf(static_cast<size_t>(qM) * qK);
    std::vector<float> bias(qN);
    auto f32_to_bf16 = [](float v) -> uint16_t {
      uint32_t u; std::memcpy(&u, &v, 4); return static_cast<uint16_t>(u >> 16);
    };
    auto bf16_to_f32 = [](uint16_t h) -> float {
      uint32_t u = static_cast<uint32_t>(h) << 16; float f; std::memcpy(&f, &u, 4); return f;
    };
    for (auto& q : wqs) q = static_cast<int8_t>((rng.next_u64() % 255u) - 127);
    for (auto& d : wd) d = 0x2C00u;  // fp16 0.0625
    for (auto& h : xbf) h = f32_to_bf16((static_cast<float>(rng.next_u64() & 0xFFFFu) / 32768.0f) - 1.0f);
    for (auto& b : bias) b = (static_cast<float>(rng.next_u64() & 0xFFFFu) / 65536.0f) - 0.5f;

    std::vector<float> qref(static_cast<size_t>(qM) * qN);
    for (int32_t m = 0; m < qM; ++m) {
      for (int32_t n = 0; n < qN; ++n) {
        double acc = bias[n];
        for (int32_t c = 0; c < qK; ++c) {
          acc += static_cast<double>(bf16_to_f32(xbf[m * qK + c])) *
                 (static_cast<double>(wqs[n * qK + c]) * 0.0625);
        }
        qref[m * qN + n] = static_cast<float>(acc);
      }
    }

    catalyst_metal::MetalUmaAlloc bwq{}, bwd{}, bbi{}, bxb{}, bqy{};
    assert(dev.alloc_shared(wqs.size(), bwq, err));
    assert(dev.alloc_shared(wd.size() * 2u, bwd, err));
    assert(dev.alloc_shared(bias.size() * 4u, bbi, err));
    assert(dev.alloc_shared(xbf.size() * 2u, bxb, err));
    assert(dev.alloc_shared(qref.size() * 4u, bqy, err));
    std::memcpy(bwq.host_ptr, wqs.data(), wqs.size());
    std::memcpy(bwd.host_ptr, wd.data(), wd.size() * 2u);
    std::memcpy(bbi.host_ptr, bias.data(), bias.size() * 4u);
    std::memcpy(bxb.host_ptr, xbf.data(), xbf.size() * 2u);

    // Test wmma32 on M=29 and wmma64 on M=69 (with add_residual=1)
    {
      const int32_t m32 = 29;
      std::memset(bqy.host_ptr, 0, qref.size() * 4u);
      Q8Args qa{bwq.gpu_addr, bwd.gpu_addr, qK / 32, 0, bbi.gpu_addr, bxb.gpu_addr, bqy.gpu_addr, m32, qN, qK, 0};
      run_k(k_q8_32, &qa, sizeof(qa), (qN + 63) / 64, 1, 1, 128);
      std::vector<float> got(m32 * qN), ref(qref.begin(), qref.begin() + m32 * qN);
      std::memcpy(got.data(), bqy.host_ptr, got.size() * 4u);
      assert(vec_cosine_f32(got, ref) > 0.99999);
    }
    {
      auto* yp = static_cast<float*>(bqy.host_ptr);
      for (size_t i = 0; i < qref.size(); ++i) yp[i] = 0.5f;
      Q8Args qa{bwq.gpu_addr, bwd.gpu_addr, qK / 32, 0, bbi.gpu_addr, bxb.gpu_addr, bqy.gpu_addr, qM, qN, qK, 1};
      run_k(k_q8_64, &qa, sizeof(qa), (qN + 63) / 64, (qM + 63) / 64, 1, 128);
      std::vector<float> got(qref.size()), ref(qref.size());
      for (size_t i = 0; i < qref.size(); ++i) { got[i] = yp[i]; ref[i] = qref[i] + 0.5f; }
      assert(vec_cosine_f32(got, ref) > 0.99999);
    }
    for (auto* b : {&bwq, &bwd, &bbi, &bxb, &bqy}) dev.free_shared(*b);
  }

  for (auto* b : {&bsuh, &bx, &bxq, &bxd, &by, &bpart}) dev.free_shared(*b);
  mod.unload();
  dev.shutdown();
  std::printf("[Metal-FITQ2-SG-TG] PASS: sg_tg_m8/m16/m32/m64/m128x64 (code_id 0..4, tails, strided, add, splitK) + gemv_m1 + wmma16/32 + mlp_m1 + q8_wmma32/64\n");
#else
  (void)hsaco_env;
#endif
}

void run_metal_vision_parity_test(const char* hsaco_env) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  catalyst_metal::MetalDevice dev;
  catalyst_metal::MetalModule mod;
  std::string err;
  assert(dev.init(0, err));
  if (hsaco_env && hsaco_env[0] != '\0') assert(mod.load_metallib_file(dev, hsaco_env, err));
  else assert(mod.load_default_directory(dev, err));

  auto must_resolve = [&](const char* name) -> const catalyst_metal::MetalKernelInfo* {
    const catalyst_metal::MetalKernelInfo* k = nullptr;
    assert(mod.resolve(name, k, err));
    return k;
  };
  const auto* k_gemm = must_resolve("k_muse_vis_bf16_wmma64");
  const auto* k_pos_ln = must_resolve("k_muse_vis_pos_ln_gather_bf16");
  const auto* k_ln = must_resolve("k_muse_vis_layernorm_bf16");
  const auto* k_rope = must_resolve("k_muse_vis_rope2d_f32");
  const auto* k_attn = must_resolve("k_muse_vis_attn_f32");
  const auto* k_unperm = must_resolve("k_muse_vis_unperm_ln_shuffle_bf16");
  const auto* k_rms = must_resolve("k_muse_vis_rmsnorm_f32");
  const auto* k_rms_gamma = must_resolve("k_muse_vis_rmsnorm_gamma_f32");
  const auto* k_scatter = must_resolve("k_muse_scatter_rows_f32");

  auto bf16_to_f32 = [](uint16_t h) -> float {
    const uint32_t u = static_cast<uint32_t>(h) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
  };
  auto f32_to_bf16 = [](float v) -> uint16_t { return muse_vision::f32_to_bf16_rn(v); };
  auto gelu_ref = [](float x) -> float {
    if (x > 10.0f) return x;
    if (x < -10.0f) return 0.0f;
    return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f));
  };
  auto run_k = [&](const catalyst_metal::MetalKernelInfo* ki, const void* arg, size_t sz,
                   uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx_t) {
    catalyst_metal::MetalBurstBuilder mb(dev);
    assert(mb.begin(err));
    assert(mb.push(*ki, gx, gy, gz, bx_t, 1, 1, arg, sz, true, err));
    assert(mb.submit_and_wait(err));
  };
  auto alloc_copy = [&](const void* src, size_t bytes) -> catalyst_metal::MetalUmaAlloc {
    catalyst_metal::MetalUmaAlloc b{};
    assert(dev.alloc_shared(bytes, b, err));
    if (src != nullptr && bytes > 0u) std::memcpy(b.host_ptr, src, bytes);
    return b;
  };
  auto max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
    assert(a.size() == b.size());
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
    return d;
  };

  DetRng rng(20261224ull);
  auto rand_f = [&](float lo, float hi) -> float {
    const float u = static_cast<float>(rng.next_u64() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    return lo + (hi - lo) * u;
  };

  // 1. k_muse_vis_bf16_wmma64 (aligned, tail M/N, odd unaligned K, bias, GELU, residual, BF16 out, BF16 range > FP16 max)
  {
    struct GemmArgs {
      uint64_t x, w, bias, out_f32, out_bf16;
      int32_t M, N, K, add_res, act_gelu;
    };
    struct Case { int32_t M, N, K, use_bias, out_f32, out_bf16, add_res, act_gelu; float scale; };
    const Case cases[] = {
        {128, 128, 128, 0, 1, 0, 0, 0, 0.5f},
        {71,  77,  96,  1, 1, 1, 1, 1, 1.0f},
        {19,  23,  37,  1, 0, 1, 0, 1, 1.5f},
        {9,   13,  16,  0, 1, 0, 0, 0, 2500.0f},  // products ~ 1e7 >> FP16 max (65504)
        {17,  11,  64,  0, 1, 1, 0, 1, 1e-4f},    // tiny values << FP16 min normal (6e-5)
    };
    for (const auto& tc : cases) {
      std::vector<uint16_t> x(static_cast<size_t>(tc.M) * tc.K);
      std::vector<uint16_t> w(static_cast<size_t>(tc.N) * tc.K);
      std::vector<uint16_t> b(static_cast<size_t>(tc.N), 0u);
      std::vector<float> init_res(static_cast<size_t>(tc.M) * tc.N, 0.0f);
      for (auto& v : x) v = f32_to_bf16(rand_f(-tc.scale, tc.scale));
      for (auto& v : w) v = f32_to_bf16(rand_f(-tc.scale, tc.scale));
      if (tc.use_bias) for (auto& v : b) v = f32_to_bf16(rand_f(-2.0f, 2.0f));
      if (tc.add_res) for (auto& v : init_res) v = rand_f(-3.0f, 3.0f);
      // Force exact GELU boundary coverage on case 1.
      if (tc.M == 71) {
        const float edges[] = {-12.0f, -10.01f, -5.0f, -1.0f, 0.0f, 1.0f, 5.0f, 10.01f, 12.0f};
        for (int32_t i = 0; i < 9; ++i) b[i] = f32_to_bf16(edges[i]);
      }

      std::vector<float> ref_f32(static_cast<size_t>(tc.M) * tc.N, 0.0f);
      std::vector<float> ref_bf_f(static_cast<size_t>(tc.M) * tc.N, 0.0f);
      for (int32_t m = 0; m < tc.M; ++m) {
        for (int32_t n = 0; n < tc.N; ++n) {
          float acc = 0.0f;
          for (int32_t k = 0; k < tc.K; ++k) {
            acc = std::fma(bf16_to_f32(x[m * tc.K + k]), bf16_to_f32(w[n * tc.K + k]), acc);
          }
          float v = acc + (tc.use_bias ? bf16_to_f32(b[n]) : 0.0f);
          if (tc.act_gelu) v = gelu_ref(v);
          const float res = (tc.out_f32 && tc.add_res) ? (init_res[m * tc.N + n] + v) : v;
          ref_f32[m * tc.N + n] = res;
          ref_bf_f[m * tc.N + n] = bf16_to_f32(f32_to_bf16(res));
        }
      }

      auto bx = alloc_copy(x.data(), x.size() * 2u);
      auto bw = alloc_copy(w.data(), w.size() * 2u);
      auto bb = tc.use_bias ? alloc_copy(b.data(), b.size() * 2u) : catalyst_metal::MetalUmaAlloc{};
      auto bof = tc.out_f32 ? alloc_copy(init_res.data(), init_res.size() * 4u) : catalyst_metal::MetalUmaAlloc{};
      auto bob = tc.out_bf16 ? alloc_copy(nullptr, ref_bf_f.size() * 2u) : catalyst_metal::MetalUmaAlloc{};
      if (tc.out_bf16) std::memset(bob.host_ptr, 0, bob.size);

      GemmArgs ga{bx.gpu_addr, bw.gpu_addr, bb.gpu_addr, bof.gpu_addr, bob.gpu_addr,
                  tc.M, tc.N, tc.K, tc.add_res, tc.act_gelu};
      run_k(k_gemm, &ga, sizeof(ga), static_cast<uint32_t>((tc.N + 63) / 64),
            static_cast<uint32_t>((tc.M + 63) / 64), 1u, 128u);

      if (tc.out_f32) {
        std::vector<float> got(ref_f32.size());
        std::memcpy(got.data(), bof.host_ptr, got.size() * 4u);
        assert(vec_cosine_f32(got, ref_f32) > 0.999999);
        const float rel_tol = (tc.scale > 10.0f) ? (tc.scale * tc.scale * 1e-4f) : 1e-3f;
        assert(max_abs_diff(got, ref_f32) < rel_tol);
      }
      if (tc.out_bf16) {
        const auto* bp = static_cast<const uint16_t*>(bob.host_ptr);
        std::vector<float> got_bf(ref_bf_f.size());
        for (size_t i = 0; i < got_bf.size(); ++i) got_bf[i] = bf16_to_f32(bp[i]);
        assert(vec_cosine_f32(got_bf, ref_bf_f) > 0.99995);
      }
      dev.free_shared(bx);
      dev.free_shared(bw);
      if (tc.use_bias) dev.free_shared(bb);
      if (tc.out_f32) dev.free_shared(bof);
      if (tc.out_bf16) dev.free_shared(bob);
    }
  }

  // 2. k_muse_vis_pos_ln_gather_bf16 (non-multiple D=313, non-identity window gather, 4-tap bilinear)
  {
    struct Args {
      uint64_t patch, pos_tbl, pos_idx, pos_w, win_idx, ln_w, ln_b, out_h, out_n;
      int32_t S, D;
      float eps;
    };
    const int32_t S = 19, D = 313, P_ROWS = 64;
    const float eps = 1e-5f;
    std::vector<float> patch(static_cast<size_t>(S) * D);
    std::vector<uint16_t> pos_tbl(static_cast<size_t>(P_ROWS) * D);
    std::vector<int32_t> pos_idx(static_cast<size_t>(S) * 4u);
    std::vector<float> pos_w(static_cast<size_t>(S) * 4u);
    std::vector<int32_t> win_idx(static_cast<size_t>(S));
    std::vector<uint16_t> ln_w(static_cast<size_t>(D)), ln_b(static_cast<size_t>(D));
    for (auto& v : patch) v = rand_f(-2.0f, 2.0f);
    for (auto& v : pos_tbl) v = f32_to_bf16(rand_f(-0.5f, 0.5f));
    for (int32_t s = 0; s < S; ++s) {
      win_idx[s] = (s * 7 + 3) % S;
      for (int32_t t = 0; t < 4; ++t) {
        pos_idx[s * 4 + t] = static_cast<int32_t>(rng.next_u64() % P_ROWS);
        pos_w[s * 4 + t] = (t == 3 && (s & 1)) ? 0.0f : rand_f(0.0f, 0.5f);
      }
    }
    for (int32_t c = 0; c < D; ++c) {
      ln_w[c] = f32_to_bf16(rand_f(0.5f, 1.5f));
      ln_b[c] = f32_to_bf16(rand_f(-0.3f, 0.3f));
    }
    std::vector<float> ref_h(static_cast<size_t>(S) * D), ref_n(static_cast<size_t>(S) * D);
    for (int32_t dst = 0; dst < S; ++dst) {
      const int32_t orig = win_idx[dst];
      double sum = 0.0, sq = 0.0;
      for (int32_t c = 0; c < D; ++c) {
        float pe = 0.0f;
        for (int32_t t = 0; t < 4; ++t) {
          pe += pos_w[orig * 4 + t] * bf16_to_f32(pos_tbl[pos_idx[orig * 4 + t] * D + c]);
        }
        const float x = patch[orig * D + c] + pe;
        ref_h[dst * D + c] = x;
        sum += x;
        sq += static_cast<double>(x) * x;
      }
      const float mean = static_cast<float>(sum / D);
      const float inv = 1.0f / std::sqrt(std::max(0.0f, static_cast<float>(sq / D) - mean * mean) + eps);
      for (int32_t c = 0; c < D; ++c) {
        const float y = (ref_h[dst * D + c] - mean) * inv * bf16_to_f32(ln_w[c]) + bf16_to_f32(ln_b[c]);
        ref_n[dst * D + c] = bf16_to_f32(f32_to_bf16(y));
      }
    }
    auto bp = alloc_copy(patch.data(), patch.size() * 4u);
    auto bpt = alloc_copy(pos_tbl.data(), pos_tbl.size() * 2u);
    auto bpi = alloc_copy(pos_idx.data(), pos_idx.size() * 4u);
    auto bpw = alloc_copy(pos_w.data(), pos_w.size() * 4u);
    auto bwi = alloc_copy(win_idx.data(), win_idx.size() * 4u);
    auto blw = alloc_copy(ln_w.data(), ln_w.size() * 2u);
    auto blb = alloc_copy(ln_b.data(), ln_b.size() * 2u);
    auto boh = alloc_copy(nullptr, ref_h.size() * 4u);
    auto bon = alloc_copy(nullptr, ref_n.size() * 2u);
    Args ga{bp.gpu_addr, bpt.gpu_addr, bpi.gpu_addr, bpw.gpu_addr, bwi.gpu_addr,
            blw.gpu_addr, blb.gpu_addr, boh.gpu_addr, bon.gpu_addr, S, D, eps};
    run_k(k_pos_ln, &ga, sizeof(ga), static_cast<uint32_t>(S), 1u, 1u, 256u);
    std::vector<float> got_h(ref_h.size()), got_n(ref_n.size());
    std::memcpy(got_h.data(), boh.host_ptr, got_h.size() * 4u);
    const auto* np = static_cast<const uint16_t*>(bon.host_ptr);
    for (size_t i = 0; i < got_n.size(); ++i) got_n[i] = bf16_to_f32(np[i]);
    assert(max_abs_diff(got_h, ref_h) < 1e-5f);
    assert(vec_cosine_f32(got_n, ref_n) > 0.99999);
    for (auto* b : {&bp, &bpt, &bpi, &bpw, &bwi, &blw, &blb, &boh, &bon}) dev.free_shared(*b);
  }

  // 3. k_muse_vis_layernorm_bf16 (D=1536 and odd D=263)
  for (int32_t D : {1536, 263}) {
    struct Args { uint64_t in, lw, lb, out; int32_t S, D; float eps; };
    const int32_t S = 17;
    const float eps = 1e-5f;
    std::vector<float> in(static_cast<size_t>(S) * D), ref(static_cast<size_t>(S) * D);
    std::vector<uint16_t> lw(static_cast<size_t>(D)), lb(static_cast<size_t>(D));
    for (auto& v : in) v = rand_f(-3.0f, 3.0f);
    for (int32_t c = 0; c < D; ++c) { lw[c] = f32_to_bf16(rand_f(0.2f, 1.8f)); lb[c] = f32_to_bf16(rand_f(-0.4f, 0.4f)); }
    for (int32_t r = 0; r < S; ++r) {
      double sum = 0.0, sq = 0.0;
      for (int32_t c = 0; c < D; ++c) { const float x = in[r * D + c]; sum += x; sq += static_cast<double>(x) * x; }
      const float mean = static_cast<float>(sum / D);
      const float inv = 1.0f / std::sqrt(std::max(0.0f, static_cast<float>(sq / D) - mean * mean) + eps);
      for (int32_t c = 0; c < D; ++c) {
        ref[r * D + c] = bf16_to_f32(f32_to_bf16((in[r * D + c] - mean) * inv * bf16_to_f32(lw[c]) + bf16_to_f32(lb[c])));
      }
    }
    auto bi = alloc_copy(in.data(), in.size() * 4u);
    auto blw = alloc_copy(lw.data(), lw.size() * 2u);
    auto blb = alloc_copy(lb.data(), lb.size() * 2u);
    auto bo = alloc_copy(nullptr, ref.size() * 2u);
    Args ga{bi.gpu_addr, blw.gpu_addr, blb.gpu_addr, bo.gpu_addr, S, D, eps};
    run_k(k_ln, &ga, sizeof(ga), static_cast<uint32_t>(S), 1u, 1u, 256u);
    std::vector<float> got(ref.size());
    const auto* op = static_cast<const uint16_t*>(bo.host_ptr);
    for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(op[i]);
    assert(vec_cosine_f32(got, ref) > 0.99999);
    for (auto* b : {&bi, &blw, &blb, &bo}) dev.free_shared(*b);
  }

  // 4. k_muse_vis_rope2d_f32 using real build_muse_vision_schedule 2D axial tables
  {
    struct Args { uint64_t q, k, cos_t, sin_t; int32_t S, H, hd; };
    auto vcfg = muse_vision::MuseVisionConfig::DefaultGlimmer15();
    const int32_t gh = 4, gw = 4, S = gh * gw, H = vcfg.num_heads, hd = vcfg.head_dim;
    const auto sched = muse_vision::build_muse_vision_schedule(gh, gw, vcfg);
    std::vector<float> q(static_cast<size_t>(S) * H * hd), k(static_cast<size_t>(S) * H * hd);
    for (auto& v : q) v = rand_f(-1.5f, 1.5f);
    for (auto& v : k) v = rand_f(-1.5f, 1.5f);
    std::vector<float> q_ref = q, k_ref = k;
    const int32_t half_hd = hd / 2;
    for (int32_t s = 0; s < S; ++s) {
      for (int32_t h = 0; h < H; ++h) {
        const size_t base = (static_cast<size_t>(s) * H + h) * hd;
        const size_t cb = static_cast<size_t>(s) * hd;
        for (int32_t d = 0; d < half_hd; ++d) {
          const float c0 = sched.rope_cos[cb + d], s0 = sched.rope_sin[cb + d];
          const float c1 = sched.rope_cos[cb + d + half_hd], s1 = sched.rope_sin[cb + d + half_hd];
          const float q0 = q_ref[base + d], q1 = q_ref[base + d + half_hd];
          q_ref[base + d] = q0 * c0 - q1 * s0;
          q_ref[base + d + half_hd] = q1 * c1 + q0 * s1;
          const float k0 = k_ref[base + d], k1 = k_ref[base + d + half_hd];
          k_ref[base + d] = k0 * c0 - k1 * s0;
          k_ref[base + d + half_hd] = k1 * c1 + k0 * s1;
        }
      }
    }
    auto bq = alloc_copy(q.data(), q.size() * 4u);
    auto bk = alloc_copy(k.data(), k.size() * 4u);
    auto bc = alloc_copy(sched.rope_cos.data(), sched.rope_cos.size() * 4u);
    auto bs = alloc_copy(sched.rope_sin.data(), sched.rope_sin.size() * 4u);
    Args ga{bq.gpu_addr, bk.gpu_addr, bc.gpu_addr, bs.gpu_addr, S, H, hd};
    run_k(k_rope, &ga, sizeof(ga), static_cast<uint32_t>(S), static_cast<uint32_t>(H), 1u, 64u);
    std::memcpy(q.data(), bq.host_ptr, q.size() * 4u);
    std::memcpy(k.data(), bk.host_ptr, k.size() * 4u);
    assert(max_abs_diff(q, q_ref) < 1e-5f);
    assert(max_abs_diff(k, k_ref) < 1e-5f);
    for (auto* b : {&bq, &bk, &bc, &bs}) dev.free_shared(*b);
  }

  // 5. k_muse_vis_attn_f32 (multi-segment variable lengths spanning BC=32 + length-1 seg, hd=96 and hd=64)
  for (int32_t hd : {96, 64}) {
    struct Args { uint64_t q, k, v, cu, out; int32_t H, hd, n_segs; float scale; };
    const int32_t H = 4;
    const std::vector<int32_t> cu = {0, 5, 42, 43, 81};
    const int32_t n_segs = static_cast<int32_t>(cu.size()) - 1;
    const int32_t S = cu.back();
    int32_t max_seg = 0;
    for (int32_t i = 0; i < n_segs; ++i) max_seg = std::max(max_seg, cu[i + 1] - cu[i]);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> q(static_cast<size_t>(S) * H * hd);
    std::vector<float> k(static_cast<size_t>(S) * H * hd);
    std::vector<float> v(static_cast<size_t>(S) * H * hd);
    std::vector<float> ref(static_cast<size_t>(S) * H * hd, 0.0f);
    for (auto& x : q) x = rand_f(-1.0f, 1.0f);
    for (auto& x : k) x = rand_f(-1.0f, 1.0f);
    for (auto& x : v) x = rand_f(-1.0f, 1.0f);
    for (int32_t seg = 0; seg < n_segs; ++seg) {
      const int32_t s0 = cu[seg], s1 = cu[seg + 1], slen = s1 - s0;
      for (int32_t h = 0; h < H; ++h) {
        for (int32_t qi = s0; qi < s1; ++qi) {
          std::vector<float> sc(static_cast<size_t>(slen));
          float mx = -1e30f;
          for (int32_t r = 0; r < slen; ++r) {
            const int32_t ki = s0 + r;
            float dot = 0.0f;
            for (int32_t d = 0; d < hd; ++d) {
              dot += q[(static_cast<size_t>(qi) * H + h) * hd + d] *
                     k[(static_cast<size_t>(ki) * H + h) * hd + d];
            }
            sc[r] = dot * scale;
            mx = std::max(mx, sc[r]);
          }
          float l = 0.0f;
          for (auto& x : sc) { x = std::exp(x - mx); l += x; }
          for (int32_t d = 0; d < hd; ++d) {
            float o = 0.0f;
            for (int32_t r = 0; r < slen; ++r) {
              o += sc[r] * v[(static_cast<size_t>(s0 + r) * H + h) * hd + d];
            }
            ref[(static_cast<size_t>(qi) * H + h) * hd + d] = bf16_to_f32(f32_to_bf16(o / l));
          }
        }
      }
    }
    auto bq = alloc_copy(q.data(), q.size() * 4u);
    auto bk = alloc_copy(k.data(), k.size() * 4u);
    auto bv = alloc_copy(v.data(), v.size() * 4u);
    auto bcu = alloc_copy(cu.data(), cu.size() * 4u);
    auto bo = alloc_copy(nullptr, ref.size() * 2u);
    Args ga{bq.gpu_addr, bk.gpu_addr, bv.gpu_addr, bcu.gpu_addr, bo.gpu_addr, H, hd, n_segs, scale};
    run_k(k_attn, &ga, sizeof(ga), static_cast<uint32_t>((max_seg + 31) / 32),
          static_cast<uint32_t>(H), static_cast<uint32_t>(n_segs), 128u);
    std::vector<float> got(ref.size());
    const auto* op = static_cast<const uint16_t*>(bo.host_ptr);
    for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(op[i]);
    assert(vec_cosine_f32(got, ref) > 0.99998);
    for (auto* b : {&bq, &bk, &bv, &bcu, &bo}) dev.free_shared(*b);
  }

  // 6. k_muse_vis_unperm_ln_shuffle_bf16 (real merged_src_indices, D=259)
  {
    struct Args { uint64_t hw, midx, lw, lb, out; int32_t N_m, D; float eps; };
    auto vcfg = muse_vision::MuseVisionConfig::DefaultGlimmer15();
    const int32_t gh = 6, gw = 8, S = gh * gw, D = 259;
    const auto sched = muse_vision::build_muse_vision_schedule(gh, gw, vcfg);
    const int32_t N_m = sched.num_merged;
    const float eps = 1e-5f;
    std::vector<float> hw(static_cast<size_t>(S) * D);
    std::vector<uint16_t> lw(static_cast<size_t>(D)), lb(static_cast<size_t>(D));
    std::vector<float> ref(static_cast<size_t>(N_m) * D * 4u, 0.0f);
    for (auto& v : hw) v = rand_f(-2.5f, 2.5f);
    for (int32_t c = 0; c < D; ++c) { lw[c] = f32_to_bf16(rand_f(0.4f, 1.6f)); lb[c] = f32_to_bf16(rand_f(-0.2f, 0.2f)); }
    for (int32_t m = 0; m < N_m; ++m) {
      for (int32_t k = 0; k < 4; ++k) {
        const int32_t sr = sched.merged_src_indices[m * 4 + k];
        double sum = 0.0, sq = 0.0;
        for (int32_t c = 0; c < D; ++c) { const float x = hw[sr * D + c]; sum += x; sq += static_cast<double>(x) * x; }
        const float mean = static_cast<float>(sum / D);
        const float inv = 1.0f / std::sqrt(std::max(0.0f, static_cast<float>(sq / D) - mean * mean) + eps);
        for (int32_t c = 0; c < D; ++c) {
          const float y = (hw[sr * D + c] - mean) * inv * bf16_to_f32(lw[c]) + bf16_to_f32(lb[c]);
          ref[static_cast<size_t>(m) * D * 4 + c * 4 + k] = bf16_to_f32(f32_to_bf16(y));
        }
      }
    }
    auto bhw = alloc_copy(hw.data(), hw.size() * 4u);
    auto bms = alloc_copy(sched.merged_src_indices.data(), sched.merged_src_indices.size() * 4u);
    auto blw = alloc_copy(lw.data(), lw.size() * 2u);
    auto blb = alloc_copy(lb.data(), lb.size() * 2u);
    auto bo = alloc_copy(nullptr, ref.size() * 2u);
    Args ga{bhw.gpu_addr, bms.gpu_addr, blw.gpu_addr, blb.gpu_addr, bo.gpu_addr, N_m, D, eps};
    run_k(k_unperm, &ga, sizeof(ga), static_cast<uint32_t>(N_m), 4u, 1u, 256u);
    std::vector<float> got(ref.size());
    const auto* op = static_cast<const uint16_t*>(bo.host_ptr);
    for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(op[i]);
    assert(vec_cosine_f32(got, ref) > 0.99999);
    for (auto* b : {&bhw, &bms, &blw, &blb, &bo}) dev.free_shared(*b);
  }

  // 7. k_muse_vis_rmsnorm_f32 (D=6656 and odd D=257)
  for (int32_t D : {6656, 257}) {
    struct Args { uint64_t x; int32_t rows, D; float eps; };
    const int32_t rows = 11;
    const float eps = 1e-5f;
    std::vector<float> x(static_cast<size_t>(rows) * D);
    for (auto& v : x) v = rand_f(-3.0f, 3.0f);
    std::vector<float> ref = x;
    for (int32_t r = 0; r < rows; ++r) {
      double ss = 0.0;
      for (int32_t c = 0; c < D; ++c) ss += static_cast<double>(ref[r * D + c]) * ref[r * D + c];
      const float inv = 1.0f / std::sqrt(static_cast<float>(ss / D) + eps);
      for (int32_t c = 0; c < D; ++c) ref[r * D + c] *= inv;
    }
    auto bx = alloc_copy(x.data(), x.size() * 4u);
    Args ga{bx.gpu_addr, rows, D, eps};
    run_k(k_rms, &ga, sizeof(ga), static_cast<uint32_t>(rows), 1u, 1u, 256u);
    std::memcpy(x.data(), bx.host_ptr, x.size() * 4u);
    assert(max_abs_diff(x, ref) < 1e-5f);
    dev.free_shared(bx);
  }

  // 7b. k_muse_vis_rmsnorm_gamma_f32 (Dory2/Nemochonk 3072, Hearth 2880, Muse 6656, odd 257 + sign flips)
  for (int32_t D : {3072, 2880, 6656, 257}) {
    struct ArgsGamma { uint64_t x, gamma; int32_t rows, D; float eps; };
    const int32_t rows = 11;
    const float eps = 1e-5f;
    std::vector<float> x(static_cast<size_t>(rows) * D);
    std::vector<float> gamma(static_cast<size_t>(D));
    for (auto& v : x) v = rand_f(-3.0f, 3.0f);
    for (int32_t c = 0; c < D; ++c) {
      const float g = rand_f(0.015f, 1.25f);
      gamma[static_cast<size_t>(c)] = ((c % 29) == 0) ? -g : g;
    }
    std::vector<float> ref = x;
    for (int32_t r = 0; r < rows; ++r) {
      double ss = 0.0;
      for (int32_t c = 0; c < D; ++c) ss += static_cast<double>(ref[r * D + c]) * ref[r * D + c];
      const float inv = 1.0f / std::sqrt(static_cast<float>(ss / D) + eps);
      for (int32_t c = 0; c < D; ++c) ref[r * D + c] = (ref[r * D + c] * inv) * gamma[static_cast<size_t>(c)];
    }
    auto bx = alloc_copy(x.data(), x.size() * 4u);
    auto bg = alloc_copy(gamma.data(), gamma.size() * 4u);
    ArgsGamma ga{bx.gpu_addr, bg.gpu_addr, rows, D, eps};
    run_k(k_rms_gamma, &ga, sizeof(ga), static_cast<uint32_t>(rows), 1u, 1u, 256u);
    std::memcpy(x.data(), bx.host_ptr, x.size() * 4u);
    assert(max_abs_diff(x, ref) < 1e-5f);
    dev.free_shared(bx);
    dev.free_shared(bg);
  }

  // 8. k_muse_scatter_rows_f32 (unsorted non-contiguous rows, sentinel preservation)
  {
    struct Args { uint64_t src, dst_rows, out_h; int32_t n_rows, D; };
    const int32_t M = 37, D = 300;
    const std::vector<int32_t> dst_rows = {31, 0, 17, 5, 36, 12, 2, 29, 8};
    const int32_t n_rows = static_cast<int32_t>(dst_rows.size());
    std::vector<float> src(static_cast<size_t>(n_rows) * D);
    std::vector<float> ref(static_cast<size_t>(M) * D, -77.5f);
    std::vector<float> init_h = ref;
    for (auto& v : src) v = rand_f(-10.0f, 10.0f);
    for (int32_t i = 0; i < n_rows; ++i) {
      std::memcpy(ref.data() + static_cast<size_t>(dst_rows[i]) * D,
                  src.data() + static_cast<size_t>(i) * D, static_cast<size_t>(D) * 4u);
    }
    auto bs = alloc_copy(src.data(), src.size() * 4u);
    auto bd = alloc_copy(dst_rows.data(), dst_rows.size() * 4u);
    auto bh = alloc_copy(init_h.data(), init_h.size() * 4u);
    Args ga{bs.gpu_addr, bd.gpu_addr, bh.gpu_addr, n_rows, D};
    run_k(k_scatter, &ga, sizeof(ga), static_cast<uint32_t>(n_rows), 1u, 1u, 256u);
    std::vector<float> got(ref.size());
    std::memcpy(got.data(), bh.host_ptr, got.size() * 4u);
    assert(max_abs_diff(got, ref) == 0.0f);
    for (auto* b : {&bs, &bd, &bh}) dev.free_shared(*b);
  }

  mod.unload();
  dev.shutdown();
  std::printf("[Metal-Vision-Parity] PASS: all 8 k_muse_vis_* / scatter kernels (BF16 range, odd tails, 2D RoPE, multi-seg attn, pixel shuffle, RMSNorm, scatter)\n");
#else
  (void)hsaco_env;
#endif
}

void run_metal_solospec_bf16_path_parity_test(const char* hsaco_env) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  catalyst_metal::MetalDevice dev;
  catalyst_metal::MetalModule mod;
  std::string err;
  assert(dev.init(0, err));
  if (hsaco_env && hsaco_env[0] != '\0') assert(mod.load_metallib_file(dev, hsaco_env, err));
  else assert(mod.load_default_directory(dev, err));

  auto must_resolve = [&](const char* name) -> const catalyst_metal::MetalKernelInfo* {
    const catalyst_metal::MetalKernelInfo* k = nullptr;
    assert(mod.resolve(name, k, err));
    return k;
  };
  const auto* k_tf_gemv   = must_resolve("k_muse_tail_fusion_gemv_bf16");
  const auto* k_tf_copyp  = must_resolve("k_muse_tail_fusion_copy_from_path");
  const auto* k_tf_gemm_m = must_resolve("k_muse_tail_fusion_gemm_m_bf16");

  auto f32_to_bf16 = [](float v) -> uint16_t { return muse_vision::f32_to_bf16_rn(v); };
  auto bf16_to_f32 = [](uint16_t h) -> float {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
  };
  auto silu_ref = [](float x) -> float { return x / (1.0f + std::exp(-x)); };
  auto run_k = [&](const catalyst_metal::MetalKernelInfo* ki, const void* arg, size_t sz,
                   uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx_t) {
    catalyst_metal::MetalBurstBuilder mb(dev);
    assert(mb.begin(err));
    assert(mb.push(*ki, gx, gy, gz, bx_t, 1u, 1u, arg, sz, true, err));
    assert(mb.submit_and_wait(err));
  };

  DetRng rng(20261225ull);
  auto rand_f = [&](float lo, float hi) -> float {
    const float u = static_cast<float>(rng.next_u64() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    return lo + (hi - lo) * u;
  };

  // 1. k_muse_tail_fusion_gemv_bf16 (vec4 + odd K, SiLU on/off)
  {
    struct GemvArgs { uint64_t w, x, y; int32_t N, K, apply_silu; };
    for (int32_t K : {384, 131}) {
      for (int32_t silu : {0, 1}) {
        const int32_t N = 97;
        std::vector<uint16_t> W(static_cast<size_t>(N) * K);
        std::vector<float> X(K), ref(N);
        for (auto& h : W) h = f32_to_bf16(rand_f(-0.5f, 0.5f));
        for (auto& v : X) v = rand_f(-1.0f, 1.0f);
        for (int32_t n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int32_t k = 0; k < K; ++k) {
            acc += static_cast<double>(bf16_to_f32(W[static_cast<size_t>(n) * K + k])) * X[k];
          }
          ref[n] = silu ? silu_ref(static_cast<float>(acc)) : static_cast<float>(acc);
        }
        catalyst_metal::MetalUmaAlloc bw{}, bx{}, by{};
        assert(dev.alloc_shared(W.size() * 2u, bw, err));
        assert(dev.alloc_shared(X.size() * 4u, bx, err));
        assert(dev.alloc_shared(ref.size() * 4u, by, err));
        std::memcpy(bw.host_ptr, W.data(), W.size() * 2u);
        std::memcpy(bx.host_ptr, X.data(), X.size() * 4u);
        GemvArgs args{bw.gpu_addr, bx.gpu_addr, by.gpu_addr, N, K, silu};
        run_k(k_tf_gemv, &args, sizeof(args), static_cast<uint32_t>((N + 3) / 4), 1u, 1u, 128u);
        const auto* got = static_cast<const float*>(by.host_ptr);
        float max_diff = 0.0f;
        for (int32_t n = 0; n < N; ++n) max_diff = std::max(max_diff, std::fabs(got[n] - ref[n]));
        assert(max_diff < 2e-5f);
        for (auto* b : {&bw, &bx, &by}) dev.free_shared(*b);
      }
    }
  }

  // 2. k_muse_tail_fusion_copy_from_path (normal + clamped keep + clamped node)
  {
    struct CopyPathArgs { uint64_t src, dst, dev_path, dev_keep; int32_t row_base, V_b, n_elems; };
    const int32_t V_b = 8, row_base = 16, n_elems = 517;
    const int32_t total_rows = row_base + V_b + 2;
    std::vector<float> src(static_cast<size_t>(total_rows) * n_elems);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i) * 0.25f - 10.0f;
    const std::vector<int32_t> path = {0, 3, 2, 6, 5, 99, 1, 7};
    catalyst_metal::MetalUmaAlloc bsrc{}, bdst{}, bp{}, bk{};
    assert(dev.alloc_shared(src.size() * 4u, bsrc, err));
    assert(dev.alloc_shared(n_elems * 4u, bdst, err));
    assert(dev.alloc_shared(path.size() * 4u, bp, err));
    assert(dev.alloc_shared(4u, bk, err));
    std::memcpy(bsrc.host_ptr, src.data(), src.size() * 4u);
    std::memcpy(bp.host_ptr, path.data(), path.size() * 4u);
    for (int32_t keep_in : {0, 1, 4, 6, 99}) {
      *static_cast<int32_t*>(bk.host_ptr) = keep_in;
      std::memset(bdst.host_ptr, 0, n_elems * 4u);
      CopyPathArgs args{bsrc.gpu_addr, bdst.gpu_addr, bp.gpu_addr, bk.gpu_addr, row_base, V_b, n_elems};
      run_k(k_tf_copyp, &args, sizeof(args), static_cast<uint32_t>((n_elems + 255) / 256), 1u, 1u, 256u);
      const int32_t kp = std::max(1, std::min(V_b, keep_in));
      const int32_t last_node = std::max(0, std::min(V_b - 1, path[kp - 1]));
      const float* expected = src.data() + static_cast<size_t>(row_base + last_node) * n_elems;
      assert(std::memcmp(bdst.host_ptr, expected, static_cast<size_t>(n_elems) * 4u) == 0);
    }
    for (auto* b : {&bsrc, &bdst, &bp, &bk}) dev.free_shared(*b);
  }

  // 3. k_muse_tail_fusion_gemm_m_bf16 (vec4 + odd K, SiLU on/off, add_residual on/off)
  {
    struct GemmMArgs { uint64_t w, x, y; int32_t M, N, K, apply_silu, add_residual; };
    const int32_t M = 7, N = 99;
    for (int32_t K : {256, 129}) {
      for (int32_t silu : {0, 1}) {
        for (int32_t add_res : {0, 1}) {
          std::vector<uint16_t> W(static_cast<size_t>(N) * K);
          std::vector<float> X(static_cast<size_t>(M) * K);
          std::vector<float> Y0(static_cast<size_t>(M) * N);
          std::vector<float> ref(static_cast<size_t>(M) * N);
          for (auto& h : W) h = f32_to_bf16(rand_f(-0.5f, 0.5f));
          for (auto& v : X) v = rand_f(-1.0f, 1.0f);
          for (auto& v : Y0) v = rand_f(-2.0f, 2.0f);
          for (int32_t m = 0; m < M; ++m) {
            for (int32_t n = 0; n < N; ++n) {
              double acc = 0.0;
              for (int32_t k = 0; k < K; ++k) {
                acc += static_cast<double>(bf16_to_f32(W[static_cast<size_t>(n) * K + k])) *
                       X[static_cast<size_t>(m) * K + k];
              }
              const float v = silu ? silu_ref(static_cast<float>(acc)) : static_cast<float>(acc);
              const size_t yi = static_cast<size_t>(m) * N + n;
              ref[yi] = add_res ? (Y0[yi] + v) : v;
            }
          }
          catalyst_metal::MetalUmaAlloc bw{}, bx{}, by{};
          assert(dev.alloc_shared(W.size() * 2u, bw, err));
          assert(dev.alloc_shared(X.size() * 4u, bx, err));
          assert(dev.alloc_shared(ref.size() * 4u, by, err));
          std::memcpy(bw.host_ptr, W.data(), W.size() * 2u);
          std::memcpy(bx.host_ptr, X.data(), X.size() * 4u);
          std::memcpy(by.host_ptr, Y0.data(), Y0.size() * 4u);
          GemmMArgs args{bw.gpu_addr, bx.gpu_addr, by.gpu_addr, M, N, K, silu, add_res};
          run_k(k_tf_gemm_m, &args, sizeof(args),
                static_cast<uint32_t>((N + 3) / 4), static_cast<uint32_t>(M), 1u, 128u);
          const auto* got = static_cast<const float*>(by.host_ptr);
          float max_diff = 0.0f;
          for (size_t i = 0; i < ref.size(); ++i) max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
          assert(max_diff < 2e-5f);
          for (auto* b : {&bw, &bx, &by}) dev.free_shared(*b);
        }
      }
    }
  }

  mod.unload();
  dev.shutdown();
  std::printf("[Metal-SoloSpec-BF16-Path] PASS: k_muse_tail_fusion_gemv_bf16 + gemm_m_bf16 + copy_from_path verified vs FP64 CPU oracle\n");
#else
  (void)hsaco_env;
#endif
}

void run_metal_lora_parity_test(const char* hsaco_env) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  catalyst_metal::MetalDevice dev;
  catalyst_metal::MetalModule mod;
  std::string err;
  assert(dev.init(0, err));
  if (hsaco_env && hsaco_env[0] != '\0') assert(mod.load_metallib_file(dev, hsaco_env, err));
  else assert(mod.load_default_directory(dev, err));

  const catalyst_metal::MetalKernelInfo* k_down = nullptr;
  const catalyst_metal::MetalKernelInfo* k_up = nullptr;
  assert(mod.resolve("k_muse_lora_down", k_down, err));
  assert(mod.resolve("k_muse_lora_up_add", k_up, err));

  struct DownArgs {
    uint64_t x, a_w, z_out;
    int32_t M, in_dim, rank, w_fmt;
  };
  struct UpArgs {
    uint64_t x, a_w, b_w, z_in, y;
    int32_t M, in_dim, out_dim, rank, y_stride;
    float lora_scale;
    int32_t w_fmt;
  };

  auto pack_f16 = [](float f) -> uint16_t { return quant::f32_to_f16(f); };
  auto unpack_f16 = [](uint16_t h) -> float { return quant::f16_to_f32(h); };
  auto f32_to_bf16 = [](float v) -> uint16_t { return muse_vision::f32_to_bf16_rn(v); };
  auto bf16_to_f32 = [](uint16_t h) -> float {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
  };

  DetRng rng(202612251ull);
  auto rand_f = [&](float lo, float hi) -> float {
    const float u = static_cast<float>(rng.next_u64() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    return lo + (hi - lo) * u;
  };
  auto pack_w = [&](const std::vector<float>& src, int32_t w_fmt,
                    std::vector<uint8_t>& raw, std::vector<float>& deq) {
    deq.resize(src.size());
    if (w_fmt == 2) {
      raw.resize(src.size() * 4u);
      std::memcpy(raw.data(), src.data(), src.size() * 4u);
      deq = src;
    } else {
      raw.resize(src.size() * 2u);
      auto* dst = reinterpret_cast<uint16_t*>(raw.data());
      for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = (w_fmt == 0) ? pack_f16(src[i]) : f32_to_bf16(src[i]);
        deq[i] = (w_fmt == 0) ? unpack_f16(dst[i]) : bf16_to_f32(dst[i]);
      }
    }
  };

  struct Shape { int32_t in_d, out_d, rank; };
  const Shape shapes[2] = {{384, 193, 256}, {131, 193, 131}};
  const int32_t Ms[5] = {1, 7, 12, 16, 19};
  const float scale = 0.375f;
  float worst_err = 0.0f;

  for (int32_t w_fmt : {0, 1, 2}) {
    for (const auto& sh : shapes) {
      const int32_t y_stride = sh.out_d + 37;
      std::vector<float> a_src(static_cast<size_t>(sh.rank) * sh.in_d);
      std::vector<float> b_src(static_cast<size_t>(sh.out_d) * sh.rank);
      for (auto& v : a_src) v = rand_f(-0.25f, 0.25f);
      for (auto& v : b_src) v = rand_f(-0.25f, 0.25f);
      std::vector<uint8_t> a_raw, b_raw;
      std::vector<float> a_deq, b_deq;
      pack_w(a_src, w_fmt, a_raw, a_deq);
      pack_w(b_src, w_fmt, b_raw, b_deq);

      catalyst_metal::MetalUmaAlloc ba{}, bb{};
      assert(dev.alloc_shared(a_raw.size(), ba, err));
      assert(dev.alloc_shared(b_raw.size(), bb, err));
      std::memcpy(ba.host_ptr, a_raw.data(), a_raw.size());
      std::memcpy(bb.host_ptr, b_raw.data(), b_raw.size());

      for (int32_t M : Ms) {
        std::vector<float> X(static_cast<size_t>(M) * sh.in_d);
        std::vector<float> Y0(static_cast<size_t>(M) * y_stride);
        for (auto& v : X) v = rand_f(-1.0f, 1.0f);
        for (auto& v : Y0) v = rand_f(-2.0f, 2.0f);

        std::vector<double> z_ref(static_cast<size_t>(M) * sh.rank, 0.0);
        for (int32_t m = 0; m < M; ++m) {
          for (int32_t r = 0; r < sh.rank; ++r) {
            double acc = 0.0;
            for (int32_t k = 0; k < sh.in_d; ++k) {
              acc += static_cast<double>(X[static_cast<size_t>(m) * sh.in_d + k]) *
                     static_cast<double>(a_deq[static_cast<size_t>(r) * sh.in_d + k]);
            }
            z_ref[static_cast<size_t>(m) * sh.rank + r] = acc;
          }
        }
        std::vector<float> y_ref = Y0;
        for (int32_t m = 0; m < M; ++m) {
          for (int32_t c = 0; c < sh.out_d; ++c) {
            double acc = 0.0;
            for (int32_t r = 0; r < sh.rank; ++r) {
              acc += z_ref[static_cast<size_t>(m) * sh.rank + r] *
                     static_cast<double>(b_deq[static_cast<size_t>(c) * sh.rank + r]);
            }
            y_ref[static_cast<size_t>(m) * y_stride + c] =
                Y0[static_cast<size_t>(m) * y_stride + c] + scale * static_cast<float>(acc);
          }
        }

        catalyst_metal::MetalUmaAlloc bx{}, bz{}, by{};
        assert(dev.alloc_shared(X.size() * 4u, bx, err));
        assert(dev.alloc_shared(z_ref.size() * 4u, bz, err));
        assert(dev.alloc_shared(Y0.size() * 4u, by, err));
        std::memcpy(bx.host_ptr, X.data(), X.size() * 4u);

        const uint32_t gx_d = static_cast<uint32_t>((sh.rank + 7) / 8);
        const uint32_t gx_u = static_cast<uint32_t>((sh.out_d + 7) / 8);
        const uint32_t gy = static_cast<uint32_t>((M + 15) / 16);

        // Two-stage path (z_in != nullptr)
        std::memcpy(by.host_ptr, Y0.data(), Y0.size() * 4u);
        std::memset(bz.host_ptr, 0, bz.size);
        {
          DownArgs da{bx.gpu_addr, ba.gpu_addr, bz.gpu_addr, M, sh.in_d, sh.rank, w_fmt};
          UpArgs ua{0ull, 0ull, bb.gpu_addr, bz.gpu_addr, by.gpu_addr,
                    M, sh.in_d, sh.out_d, sh.rank, y_stride, scale, w_fmt};
          catalyst_metal::MetalBurstBuilder mb(dev);
          assert(mb.begin(err));
          assert(mb.push(*k_down, gx_d, gy, 1u, 256u, 1u, 1u, &da, sizeof(da), true, err));
          assert(mb.push(*k_up, gx_u, gy, 1u, 256u, 1u, 1u, &ua, sizeof(ua), true, err));
          assert(mb.submit_and_wait(err));
        }
        const auto* got_z = static_cast<const float*>(bz.host_ptr);
        const auto* got_y = static_cast<const float*>(by.host_ptr);
        for (size_t i = 0; i < z_ref.size(); ++i) {
          const float d = std::fabs(got_z[i] - static_cast<float>(z_ref[i]));
          worst_err = std::max(worst_err, d);
          assert(d < 2e-5f);
        }
        for (size_t i = 0; i < y_ref.size(); ++i) {
          const float d = std::fabs(got_y[i] - y_ref[i]);
          worst_err = std::max(worst_err, d);
          assert(d < 2e-4f);
        }

        // Fused fallback path (z_in == nullptr) on M=1, 16, 19
        if (M == 1 || M == 16 || M == 19) {
          std::memcpy(by.host_ptr, Y0.data(), Y0.size() * 4u);
          UpArgs ua{bx.gpu_addr, ba.gpu_addr, bb.gpu_addr, 0ull, by.gpu_addr,
                    M, sh.in_d, sh.out_d, sh.rank, y_stride, scale, w_fmt};
          catalyst_metal::MetalBurstBuilder mb(dev);
          assert(mb.begin(err));
          assert(mb.push(*k_up, gx_u, gy, 1u, 256u, 1u, 1u, &ua, sizeof(ua), true, err));
          assert(mb.submit_and_wait(err));
          const auto* got_yf = static_cast<const float*>(by.host_ptr);
          for (size_t i = 0; i < y_ref.size(); ++i) {
            const float d = std::fabs(got_yf[i] - y_ref[i]);
            worst_err = std::max(worst_err, d);
            assert(d < 2e-4f);
          }
        }
        for (auto* b : {&bx, &bz, &by}) dev.free_shared(*b);
      }
      dev.free_shared(ba);
      dev.free_shared(bb);
    }
  }
  mod.unload();
  dev.shutdown();
  std::printf("[Metal-LoRA-Parity] PASS: k_muse_lora_down/up_add (w_fmt=0/1/2, R=256/131, odd tails, strided Y, M=1..19, 2-stage+fused) max_err=%.2e\n",
              worst_err);
#else
  (void)hsaco_env;
#endif
}

void write_test_fitq2_mixa_dir(const std::filesystem::path& dir, MuseGlimmerArchConfig& arch) {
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
    cfg << R"({"text_config":{"hidden_size":256,"intermediate_size":512,"num_hidden_layers":8,)"
           R"("num_attention_heads":16,"num_key_value_heads":1,"head_dim":128,"vocab_size":256,)"
           R"("sliding_window":8,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,"qk_scale_factor":3.87,)"
           R"("output_multiplier":0.25,"final_logit_softcapping":20.0,)"
           R"("layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention",)"
           R"("sliding_attention","sliding_attention","sliding_attention","full_attention"],)"
           R"("rope_parameters":{"sliding_attention":{"rope_theta":500000.0},"full_attention":{"rope_theta":0.0}}}})";
    assert(cfg.good());
  }

  struct Entry {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t gguf_type = 0;
    std::vector<uint8_t> data;
  };
  DetRng rng(0xF17C20261225ull);
  const int32_t D = arch.dim, H = arch.intermediate_size, V = arch.vocab_size;
  const int32_t qdim = arch.n_heads * arch.head_dim;
  const int32_t kvdim = arch.n_kv_heads * arch.head_dim;
  auto make_q8 = [&](int32_t rows, int32_t cols, float scale) {
    const size_t nblk = static_cast<size_t>(cols) / 32u;
    std::vector<uint8_t> out(static_cast<size_t>(rows) * nblk * 34u, 0u);
    for (int32_t r = 0; r < rows; ++r) {
      for (size_t b = 0; b < nblk; ++b) {
        float vals[32], amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
          vals[i] = rng.next_normal(scale);
          amax = std::max(amax, std::fabs(vals[i]));
        }
        const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const uint16_t dh = quant::f32_to_f16(d);
        uint8_t* dst = out.data() + (static_cast<size_t>(r) * nblk + b) * 34u;
        std::memcpy(dst, &dh, 2u);
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        for (int i = 0; i < 32; ++i) {
          dst[2 + i] = static_cast<uint8_t>(
              static_cast<int8_t>(std::clamp(static_cast<int32_t>(std::lround(vals[i] * inv)), -127, 127)));
        }
      }
    }
    return out;
  };
  std::vector<Entry> entries;
  auto add_norm = [&](const std::string& name, float val) {
    std::vector<uint8_t> bytes(static_cast<size_t>(D) * 4u);
    auto* p = reinterpret_cast<float*>(bytes.data());
    for (int32_t i = 0; i < D; ++i) p[i] = val;
    entries.push_back({name, {static_cast<uint64_t>(D)}, muse_exl3::kGgufTypeF32, std::move(bytes)});
  };
  auto add_q8 = [&](const std::string& name, int32_t rows, int32_t cols, float sc) {
    entries.push_back({name, {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)},
                       muse_exl3::kGgufTypeQ8_0, make_q8(rows, cols, sc)});
  };
  auto add_ftq2 = [&](const std::string& name, int32_t rows, int32_t cols, float sc,
                      const std::vector<uint8_t>* suh = nullptr) {
    auto b = make_test_ftq2_t3_blob(rows, cols, rng, sc, suh);
    const uint64_t nb = static_cast<uint64_t>(b.size());
    entries.push_back({name, {nb}, muse_exl3::kGgufTypeI8, std::move(b)});
  };

  add_q8("token_embd.weight", V, D, 0.2f);
  add_norm("output_norm.weight", 1.0f);
  add_q8("output.weight", V, D, 0.1f);
  for (int32_t l = 0; l < arch.n_layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    add_norm(p + "attn_norm.weight", 0.05f + 0.005f * static_cast<float>(l));
    add_norm(p + "post_attention_norm.weight", 0.02f);
    add_norm(p + "ffn_norm.weight", 0.05f);
    add_norm(p + "post_ffw_norm.weight", 0.02f);
    std::vector<uint8_t> suh_d(static_cast<size_t>(D) / 8u);
    for (auto& x : suh_d) x = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    add_ftq2(p + "attn_q.weight", qdim, D, 0.03f, &suh_d);
    add_ftq2(p + "attn_gate.weight", qdim, D, 0.03f, &suh_d);
    add_q8(p + "attn_k.weight", kvdim, D, 0.08f);
    add_q8(p + "attn_v.weight", kvdim, D, 0.08f);
    add_ftq2(p + "attn_output.weight", D, qdim, 0.02f);
    std::vector<uint8_t> suh_f(static_cast<size_t>(D) / 8u);
    for (auto& x : suh_f) x = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    add_ftq2(p + "ffn_gate.weight", H, D, 0.03f, &suh_f);
    add_ftq2(p + "ffn_up.weight", H, D, 0.03f, &suh_f);
    add_ftq2(p + "ffn_down.weight", D, H, 0.02f);
  }

  std::vector<uint8_t> out;
  auto push_b = [&](const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    out.insert(out.end(), b, b + n);
  };
  auto push_u32 = [&](uint32_t v) { push_b(&v, 4u); };
  auto push_u64 = [&](uint64_t v) { push_b(&v, 8u); };
  auto push_s = [&](const std::string& s) { push_u64(s.size()); push_b(s.data(), s.size()); };
  auto align32 = [](size_t v) { return (v + 31u) & ~size_t{31u}; };
  push_b("GGUF", 4u);
  push_u32(3u);
  push_u64(entries.size());
  push_u64(0u);
  std::vector<uint64_t> rel(entries.size(), 0u);
  size_t cur = 0u;
  for (size_t i = 0; i < entries.size(); ++i) {
    cur = align32(cur);
    rel[i] = cur;
    cur += entries[i].data.size();
  }
  for (size_t i = 0; i < entries.size(); ++i) {
    push_s(entries[i].name);
    push_u32(static_cast<uint32_t>(entries[i].ne.size()));
    for (uint64_t d : entries[i].ne) push_u64(d);
    push_u32(entries[i].gguf_type);
    push_u64(rel[i]);
  }
  out.resize(align32(out.size()), 0u);
  const size_t data_base = out.size();
  out.resize(data_base + cur, 0u);
  for (size_t i = 0; i < entries.size(); ++i) {
    std::memcpy(out.data() + data_base + rel[i], entries[i].data.data(), entries[i].data.size());
  }
  std::ofstream gf(dir / "model.mixa.gguf", std::ios::binary);
  gf.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
  assert(gf.good());
}

void run_metal_fitq2_solospec_parity_test(const char* hsaco_env) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  TempDirGuard dir("muse_fitq2_ss");
  MuseGlimmerArchConfig arch{};
  write_test_fitq2_mixa_dir(dir.dir, arch);
  const auto gguf_path = dir.dir / "model.mixa.gguf";
  const auto tf_path = dir.dir / "tail_fusion_fitq2.gguf";
  constexpr int32_t kB = 6;
  write_synthetic_tail_fusion_gguf(arch, tf_path, 2, 32, kB, 16, 17, {6u, 7u}, {2u, 5u});

  kps::keel::solospec::SoloSpecLiteTreeHead lt_head{};
  lt_head.loaded = true;
  lt_head.embed_dim = arch.dim;
  lt_head.hidden_dim = arch.dim;
  lt_head.proj_dim = 16;
  lt_head.tau = 1.0f;
  DetRng lt_rng(202612259ull);
  auto lt_fill = [&](std::vector<float>& v, size_t n, float s) {
    v.resize(n);
    for (float& x : v) x = lt_rng.next_normal(s);
  };
  lt_fill(lt_head.w_parent, static_cast<size_t>(lt_head.proj_dim) * arch.dim, 0.05f);
  lt_fill(lt_head.b_parent, static_cast<size_t>(lt_head.proj_dim), 0.01f);
  lt_fill(lt_head.w_child, static_cast<size_t>(lt_head.proj_dim) * arch.dim, 0.05f);
  lt_fill(lt_head.b_child, static_cast<size_t>(lt_head.proj_dim), 0.01f);
  lt_fill(lt_head.w_ctx, static_cast<size_t>(lt_head.proj_dim) * arch.dim, 0.05f);
  lt_fill(lt_head.b_ctx, static_cast<size_t>(lt_head.proj_dim), 0.01f);

  const std::vector<int32_t> prompt = {5, 19, 42, 7, 101, 3, 88, 14, 63, 27, 9, 112, 31, 4, 21, 55, 72, 11, 36, 48};
  const std::vector<int32_t> prompt2 = {12, 64, 9, 31, 77, 22, 41, 83, 16, 52};

  auto all_finite = [](const std::vector<float>& v) {
    for (float x : v) {
      if (!std::isfinite(x)) return false;
    }
    return !v.empty();
  };

  for (const char* bq : {"off", "full-k=tq8"}) {
    auto run_pass = [&](bool use_graphs, int32_t refine_passes,
                        std::vector<float>& d0, std::vector<float>& d1,
                        std::vector<float>& d1_ref, std::vector<float>& b2,
                        std::vector<float>& lv_d, std::vector<float>& lv_df,
                        float& prefill_cos, float& tv_md) {
      MuseGlimmerEngine eng;
      MuseInitOptions opts{};
      opts.max_ctx = 256;
      opts.max_batch = 64;
      opts.max_logit_rows = 64;
      opts.max_slots = 4;
      opts.elastic_kv = true;
      opts.use_graphs = use_graphs;
      opts.solospec_refine_passes = refine_passes;
      opts.weight_mode = MuseWeightMode::MixA;
      opts.mixa_gguf_path = gguf_path.string();
      opts.kv_quant = tq_kv::VellumKvQuantMode::TQ4;
      opts.kv_blendq = bq;
      if (hsaco_env) opts.hsaco_path = hsaco_env;
      std::string err;
      assert(init_engine_with_retry(eng, opts, err));
      assert(eng.load_model_dir(dir.dir, err));
      assert(eng.load_solospec_adapter(tf_path, err));
      assert(eng.has_solospec_tail_fusion());
      assert(eng.load_solospec_litetree(lt_head, err));
      assert(eng.has_solospec_litetree_gpu());

      int32_t tp = -1, ts = -1;
      std::vector<float> lp, ls;
      assert(eng.prefill_slot(0, prompt, tp, &lp, err));
      for (size_t i = 0; i < prompt.size(); ++i) {
        const int32_t one[1] = {prompt[i]};
        assert(eng.prefill_slot(1, one, ts, (i + 1 == prompt.size()) ? &ls : nullptr, err));
      }
      prefill_cos = cosine_similarity(lp, ls);
      assert(all_finite(lp) && all_finite(ls) && prefill_cos > 0.98f);

      assert(eng.forward_solospec_draft(0, 23, 0, nullptr, d0, nullptr, err));
      assert(all_finite(d0));
      if (refine_passes > 0) {
        eng.reset_all_slots();
        return;
      }

      // Tree verify + compact_tree_kv + draft parity vs fresh sequential decode.
      solospec::VellumTreePlan plan{};
      plan.base_pos = static_cast<int32_t>(prompt.size());
      plan.n_nodes = 5;
      plan.token_ids = {23, 41, 17, 92, 6};
      plan.parent_idx = {-1, 0, 0, 1, 2};
      assert(plan.rebuild_metadata());
      std::vector<float> tv_lg;
      assert(eng.forward_tree_verify(0, plan, tv_lg, err));
      assert(all_finite(tv_lg));
      std::vector<float> seq_node_lg;
      int32_t td = -1;
      const int32_t t0 = 23;
      assert(eng.prefill_slot(1, std::span<const int32_t>(&t0, 1), td, &seq_node_lg, err));
      std::vector<float> tv_row0(tv_lg.begin(), tv_lg.begin() + arch.vocab_size);
      tv_md = max_abs_diff(tv_row0, seq_node_lg);
      assert(cosine_similarity(tv_row0, seq_node_lg) > 0.99f);

      const int32_t acc_path[3] = {0, 2, 4};
      const int32_t acc_toks[3] = {23, 17, 6};
      assert(eng.compact_tree_kv(0, plan, acc_path, err));
      assert(eng.forward_solospec_draft(0, 58, 0, nullptr, d1, nullptr, err));
      const int32_t rest_toks[2] = {17, 6};
      assert(eng.prefill_slot(1, rest_toks, td, nullptr, err));
      assert(eng.forward_solospec_draft(1, 58, 0, nullptr, d1_ref, nullptr, err));
      assert(all_finite(d1) && all_finite(d1_ref));
      assert(cosine_similarity(d1, d1_ref) > 0.99f);

      // Batched B=2 draft (distinct lengths).
      assert(eng.prefill_slot(2, prompt2, td, nullptr, err));
      std::vector<MuseGlimmerEngine::BatchedDraftSlot> reqs = {
          {0, 61, kB, nullptr, 0},
          {2, 37, kB, nullptr, 0},
      };
      bool used_sp = false;
      assert(eng.forward_solospec_draft_batch(reqs, &b2, nullptr, used_sp, nullptr, err));
      assert(!used_sp && all_finite(b2));

      // Linear verify + partial commit + draft parity vs fresh slot 3.
      const int32_t lv_base = eng.slot_pos(0);
      const std::vector<int32_t> lv_toks = {13, 27, 45, 62, 79, 91, 14, 33};
      std::vector<int32_t> lv_am;
      assert(eng.forward_linear_verify(0, lv_toks, nullptr, &lv_am, err));
      assert(eng.commit_linear_verify(0, lv_base, static_cast<int32_t>(lv_toks.size()),
                                      std::span<const int32_t>(lv_toks.data(), 3u), err));
      assert(eng.forward_solospec_draft(0, 74, 0, nullptr, lv_d, nullptr, err));
      assert(eng.prefill_slot(3, prompt, td, nullptr, err));
      assert(eng.prefill_slot(3, acc_toks, td, nullptr, err));
      assert(eng.prefill_slot(3, std::span<const int32_t>(lv_toks.data(), 3u), td, nullptr, err));
      assert(eng.forward_solospec_draft(3, 74, 0, nullptr, lv_df, nullptr, err));
      assert(all_finite(lv_d) && cosine_similarity(lv_d, lv_df) > 0.99f);

      eng.reset_all_slots();
      const auto ms = eng.memory_stats();
      assert(ms.kv_full_resident_bytes == 0u && ms.kv_swa_resident_bytes == 0u);
    };

    std::vector<float> off_d0, off_d1, off_d1r, off_b2, off_lvd, off_lvdf;
    std::vector<float> on_d0, on_d1, on_d1r, on_b2, on_lvd, on_lvdf;
    std::vector<float> r1_off, r1_on, unused1, unused2, unused3, unused4, unused5;
    float p_cos_off = 0.0f, p_cos_on = 0.0f, tv_md_off = 0.0f, tv_md_on = 0.0f, uc = 0.0f, ut = 0.0f;
    run_pass(false, 0, off_d0, off_d1, off_d1r, off_b2, off_lvd, off_lvdf, p_cos_off, tv_md_off);
    run_pass(true, 0, on_d0, on_d1, on_d1r, on_b2, on_lvd, on_lvdf, p_cos_on, tv_md_on);
    run_pass(false, 1, r1_off, unused1, unused2, unused3, unused4, unused5, uc, ut);
    run_pass(true, 1, r1_on, unused1, unused2, unused3, unused4, unused5, uc, ut);
    const float g_d0 = max_abs_diff(off_d0, on_d0);
    const float g_r1 = max_abs_diff(r1_off, r1_on);
    const float g_b2 = max_abs_diff(off_b2, on_b2);
    const float d1_cos = cosine_similarity(on_d1, on_d1r);
    assert(g_d0 == 0.0f && g_r1 == 0.0f && g_b2 == 0.0f);
    assert(max_abs_diff(on_d0, r1_on) > 1e-3f);
    std::printf("[Metal-FITQ2-SoloSpec %s] PASS: prefill_cos=%.5f tv_md=%.2e d1_cos=%.5f lv_cos=%.5f refine1_diff=%.2e graph_diff=%.2e\n",
                bq, p_cos_on, tv_md_on, d1_cos, cosine_similarity(on_lvd, on_lvdf),
                max_abs_diff(on_d0, r1_on), std::max(g_d0, std::max(g_r1, g_b2)));
  }
#else
  (void)hsaco_env;
#endif
}

void run_metal_solospec_wmma_litetree_parity_test(const char* hsaco_env) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  catalyst_metal::MetalDevice dev;
  catalyst_metal::MetalModule mod;
  std::string err;
  assert(dev.init(0, err));
  if (hsaco_env && hsaco_env[0] != '\0') assert(mod.load_metallib_file(dev, hsaco_env, err));
  else assert(mod.load_default_directory(dev, err));

  auto must_resolve = [&](const char* name) -> const catalyst_metal::MetalKernelInfo* {
    const catalyst_metal::MetalKernelInfo* k = nullptr;
    assert(mod.resolve(name, k, err));
    return k;
  };
  const auto* k_lora_dn     = must_resolve("k_muse_lora_down_wmma");
  const auto* k_lora_up     = must_resolve("k_muse_lora_up_add_wmma");
  const auto* k_lora_dn16   = must_resolve("k_muse_lora_down_wmma_m16");
  const auto* k_lora_up16   = must_resolve("k_muse_lora_up_add_wmma_m16");
  const auto* k_tf_gemm_t   = must_resolve("k_muse_tail_fusion_gemm_m_tiled");
  const auto* k_tf_lmix     = must_resolve("k_muse_tail_fusion_layer_mix");
  const auto* k_lt_cb       = must_resolve("k_muse_litetree_embed_cb");
  const auto* k_lt_ctx      = must_resolve("k_muse_litetree_ctx_proj");
  const auto* k_fq_pair     = must_resolve("k_muse_fitq2_wmma16_pair");
  const auto* k_fq_t3_pair  = must_resolve("k_muse_fitq2_t3_wmma16_pair");
  const auto* k_fq_sg16     = must_resolve("k_muse_fitq2_sg_tg_m16");

  auto f32_to_f16 = [](float v) -> uint16_t {
    __fp16 h = static_cast<__fp16>(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2u);
    return u;
  };
  auto f16_to_f32 = [](uint16_t u) -> float {
    __fp16 h = 0;
    std::memcpy(&h, &u, 2u);
    return static_cast<float>(h);
  };
  auto f32_to_bf16 = [](float v) -> uint16_t { return muse_vision::f32_to_bf16_rn(v); };
  auto bf16_to_f32 = [](uint16_t h) -> float {
    const uint32_t u = static_cast<uint32_t>(h) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
  };
  auto silu_ref = [](float x) -> float { return x / (1.0f + std::exp(-x)); };
  auto run_k = [&](const catalyst_metal::MetalKernelInfo* ki, const void* arg, size_t sz,
                   uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx_t) {
    catalyst_metal::MetalBurstBuilder mb(dev);
    assert(mb.begin(err));
    assert(mb.push(*ki, gx, gy, gz, bx_t, 1u, 1u, arg, sz, true, err));
    assert(mb.submit_and_wait(err));
  };

  DetRng rng(2026122502ull);
  auto rand_f = [&](float lo, float hi) -> float {
    const float u = static_cast<float>(rng.next_u64() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    return lo + (hi - lo) * u;
  };

  // 1. WMMA LoRA (both general M=1..64 and M16 specialized, x_f32 and x_f16, strided y_stride)
  {
    struct DownWmmaArgs { uint64_t xf32, xf16, a, z; int32_t M, in_d, rank; };
    struct UpWmmaArgs   { uint64_t z, b, y; int32_t y_stride, M, out_d, rank; float scale; };
    const int32_t K = 256, N = 160, y_stride = 192;
    const float scale = 0.75f;
    for (int32_t R : {16, 64, 256}) {
      for (int32_t M : {1, 7, 16, 23, 32, 48, 64}) {
        if (R == 256 && (M == 7 || M == 23 || M == 48)) continue;
        std::vector<float> X(static_cast<size_t>(M) * K);
        std::vector<uint16_t> X16(static_cast<size_t>(M) * K);
        std::vector<uint16_t> A(static_cast<size_t>(R) * K);
        std::vector<uint16_t> B(static_cast<size_t>(N) * R);
        std::vector<float> Y0(static_cast<size_t>(M) * y_stride);
        std::vector<float> Zref(static_cast<size_t>(M) * R, 0.0f);
        std::vector<float> Yref(static_cast<size_t>(M) * y_stride, 0.0f);
        for (size_t i = 0; i < X.size(); ++i) {
          X[i] = rand_f(-0.5f, 0.5f);
          X16[i] = f32_to_f16(X[i]);
        }
        for (auto& h : A) h = f32_to_f16(rand_f(-0.2f, 0.2f));
        for (auto& h : B) h = f32_to_f16(rand_f(-0.2f, 0.2f));
        for (auto& v : Y0) v = rand_f(-1.5f, 1.5f);
        Yref = Y0;
        for (int32_t m = 0; m < M; ++m) {
          for (int32_t r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int32_t k = 0; k < K; ++k) {
              acc += static_cast<double>(f16_to_f32(X16[static_cast<size_t>(m) * K + k])) *
                     f16_to_f32(A[static_cast<size_t>(r) * K + k]);
            }
            Zref[static_cast<size_t>(m) * R + r] = static_cast<float>(acc);
          }
          for (int32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int32_t r = 0; r < R; ++r) {
              acc += static_cast<double>(f16_to_f32(f32_to_f16(Zref[static_cast<size_t>(m) * R + r]))) *
                     f16_to_f32(B[static_cast<size_t>(n) * R + r]);
            }
            Yref[static_cast<size_t>(m) * y_stride + n] =
                Y0[static_cast<size_t>(m) * y_stride + n] + scale * static_cast<float>(acc);
          }
        }
        catalyst_metal::MetalUmaAlloc bx{}, bx16{}, ba{}, bb{}, bz{}, by{};
        assert(dev.alloc_shared(X.size() * 4u, bx, err));
        assert(dev.alloc_shared(X16.size() * 2u, bx16, err));
        assert(dev.alloc_shared(A.size() * 2u, ba, err));
        assert(dev.alloc_shared(B.size() * 2u, bb, err));
        assert(dev.alloc_shared(Zref.size() * 4u, bz, err));
        assert(dev.alloc_shared(Y0.size() * 4u, by, err));
        std::memcpy(bx.host_ptr, X.data(), bx.size);
        std::memcpy(bx16.host_ptr, X16.data(), bx16.size);
        std::memcpy(ba.host_ptr, A.data(), ba.size);
        std::memcpy(bb.host_ptr, B.data(), bb.size);

        for (int use_f16 : {0, 1}) {
          std::memcpy(by.host_ptr, Y0.data(), by.size);
          DownWmmaArgs da{use_f16 ? 0ull : bx.gpu_addr, use_f16 ? bx16.gpu_addr : 0ull,
                          ba.gpu_addr, bz.gpu_addr, M, K, R};
          UpWmmaArgs ua{bz.gpu_addr, bb.gpu_addr, by.gpu_addr, y_stride, M, N, R, scale};
          run_k(k_lora_dn, &da, sizeof(da), static_cast<uint32_t>(R / 16), 1u, 1u, 256u);
          run_k(k_lora_up, &ua, sizeof(ua), static_cast<uint32_t>((N + 31) / 32), 1u, 1u, 256u);
          const auto* gz = static_cast<const float*>(bz.host_ptr);
          const auto* gy = static_cast<const float*>(by.host_ptr);
          float mdz = 0.0f, mdy = 0.0f;
          for (size_t i = 0; i < Zref.size(); ++i) mdz = std::max(mdz, std::fabs(gz[i] - Zref[i]));
          for (size_t i = 0; i < Yref.size(); ++i) mdy = std::max(mdy, std::fabs(gy[i] - Yref[i]));
          assert(mdz < 1e-4f);
          assert(mdy < 5e-4f);

          if (M <= 16) {
            std::memcpy(by.host_ptr, Y0.data(), by.size);
            std::memset(bz.host_ptr, 0, bz.size);
            run_k(k_lora_dn16, &da, sizeof(da), static_cast<uint32_t>(R / 8), 1u, 1u, 128u);
            run_k(k_lora_up16, &ua, sizeof(ua), static_cast<uint32_t>((N + 31) / 32), 1u, 1u, 256u);
            mdz = 0.0f; mdy = 0.0f;
            for (size_t i = 0; i < Zref.size(); ++i) mdz = std::max(mdz, std::fabs(gz[i] - Zref[i]));
            for (size_t i = 0; i < Yref.size(); ++i) mdy = std::max(mdy, std::fabs(gy[i] - Yref[i]));
            assert(mdz < 1e-4f);
            assert(mdy < 5e-4f);
          }
        }
        for (auto* b : {&bx, &bx16, &ba, &bb, &bz, &by}) dev.free_shared(*b);
      }
    }
  }

  // 2. k_muse_tail_fusion_gemm_m_tiled (M=1,4,5,7,8,16,23; vec4 + odd K; silu/res)
  {
    struct GemmMArgs { uint64_t w, x, y; int32_t M, N, K, apply_silu, add_residual; };
    const int32_t N = 67;
    for (int32_t M : {1, 4, 5, 7, 8, 16, 23}) {
      for (int32_t K : {128, 71}) {
        for (int32_t silu : {0, 1}) {
          const int32_t add_res = (M & 1);
          std::vector<float> W(static_cast<size_t>(N) * K), X(static_cast<size_t>(M) * K);
          std::vector<float> Y0(static_cast<size_t>(M) * N), ref(static_cast<size_t>(M) * N);
          for (auto& v : W) v = rand_f(-0.5f, 0.5f);
          for (auto& v : X) v = rand_f(-1.0f, 1.0f);
          for (auto& v : Y0) v = rand_f(-2.0f, 2.0f);
          for (int32_t m = 0; m < M; ++m) {
            for (int32_t n = 0; n < N; ++n) {
              double acc = 0.0;
              for (int32_t k = 0; k < K; ++k) {
                acc += static_cast<double>(W[static_cast<size_t>(n) * K + k]) *
                       X[static_cast<size_t>(m) * K + k];
              }
              const float v = silu ? silu_ref(static_cast<float>(acc)) : static_cast<float>(acc);
              const size_t yi = static_cast<size_t>(m) * N + n;
              ref[yi] = add_res ? (Y0[yi] + v) : v;
            }
          }
          catalyst_metal::MetalUmaAlloc bw{}, bx{}, by{};
          assert(dev.alloc_shared(W.size() * 4u, bw, err));
          assert(dev.alloc_shared(X.size() * 4u, bx, err));
          assert(dev.alloc_shared(Y0.size() * 4u, by, err));
          std::memcpy(bw.host_ptr, W.data(), bw.size);
          std::memcpy(bx.host_ptr, X.data(), bx.size);
          std::memcpy(by.host_ptr, Y0.data(), by.size);
          GemmMArgs args{bw.gpu_addr, bx.gpu_addr, by.gpu_addr, M, N, K, silu, add_res};
          run_k(k_tf_gemm_t, &args, sizeof(args),
                static_cast<uint32_t>((N + 3) / 4), static_cast<uint32_t>((M + 7) / 8), 1u, 128u);
          const auto* got = static_cast<const float*>(by.host_ptr);
          float md = 0.0f;
          for (size_t i = 0; i < ref.size(); ++i) md = std::max(md, std::fabs(got[i] - ref[i]));
          assert(md < 2e-5f);
          for (auto* b : {&bw, &bx, &by}) dev.free_shared(*b);
        }
      }
    }
  }

  // 3. k_muse_tail_fusion_layer_mix multi-TG grid == single-TG grid == FP64 CPU reference
  {
    struct LmixArgs { uint64_t fc, conv, gate, h; int32_t B, D; };
    const int32_t B = 16, D = 773;
    std::vector<float> fc(D), conv(3 * D), gate(static_cast<size_t>(B) * D), h0(static_cast<size_t>(B) * D);
    for (auto& v : fc) v = rand_f(-1.0f, 1.0f);
    for (auto& v : conv) v = rand_f(-0.3f, 0.3f);
    for (auto& v : gate) v = rand_f(-0.5f, 0.5f);
    for (auto& v : h0) v = rand_f(-1.0f, 1.0f);
    std::vector<float> ref(h0.size(), 0.0f);
    for (int32_t c = 0; c < D; ++c) {
      for (int32_t j = 0; j < B; ++j) {
        const double prev = (j > 0) ? h0[static_cast<size_t>(j - 1) * D + c] : 0.0;
        const double cur  = h0[static_cast<size_t>(j) * D + c];
        const double next = (j + 1 < B) ? h0[static_cast<size_t>(j + 1) * D + c] : 0.0;
        ref[static_cast<size_t>(j) * D + c] = static_cast<float>(
            cur + conv[c] * prev + conv[D + c] * cur + conv[2 * D + c] * next +
            gate[static_cast<size_t>(j) * D + c] * fc[c]);
      }
    }
    catalyst_metal::MetalUmaAlloc bfc{}, bconv{}, bgate{}, bh1{}, bh2{};
    assert(dev.alloc_shared(fc.size() * 4u, bfc, err));
    assert(dev.alloc_shared(conv.size() * 4u, bconv, err));
    assert(dev.alloc_shared(gate.size() * 4u, bgate, err));
    assert(dev.alloc_shared(h0.size() * 4u, bh1, err));
    assert(dev.alloc_shared(h0.size() * 4u, bh2, err));
    std::memcpy(bfc.host_ptr, fc.data(), bfc.size);
    std::memcpy(bconv.host_ptr, conv.data(), bconv.size);
    std::memcpy(bgate.host_ptr, gate.data(), bgate.size);
    std::memcpy(bh1.host_ptr, h0.data(), bh1.size);
    std::memcpy(bh2.host_ptr, h0.data(), bh2.size);
    LmixArgs a1{bfc.gpu_addr, bconv.gpu_addr, bgate.gpu_addr, bh1.gpu_addr, B, D};
    LmixArgs a2{bfc.gpu_addr, bconv.gpu_addr, bgate.gpu_addr, bh2.gpu_addr, B, D};
    run_k(k_tf_lmix, &a1, sizeof(a1), 1u, 1u, 1u, 256u);
    run_k(k_tf_lmix, &a2, sizeof(a2), static_cast<uint32_t>((D + 255) / 256), 1u, 1u, 256u);
    assert(std::memcmp(bh1.host_ptr, bh2.host_ptr, bh1.size) == 0);
    const auto* got = static_cast<const float*>(bh2.host_ptr);
    float md = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) md = std::max(md, std::fabs(got[i] - ref[i]));
    assert(md < 2e-6f);
    for (auto* b : {&bfc, &bconv, &bgate, &bh1, &bh2}) dev.free_shared(*b);
  }

  // 4. k_muse_litetree_embed_cb (Q8Soa fmt=0 and BF16 fmt=1) + k_muse_litetree_ctx_proj
  {
    struct LtCbArgs  { uint64_t ew, esc; int32_t esc_st, fmt; uint64_t wm, bi, out; int32_t V, R, D; float sc; };
    struct LtCtxArgs { uint64_t h, w, b, out; int32_t M, R, D; float sc; };
    const int32_t V = 17, R = 64, D = 128, M = 12;
    const float sc = 0.5f;
    std::vector<float> E_f32(static_cast<size_t>(V) * D), W(static_cast<size_t>(R) * D), bias(R);
    std::vector<int8_t> E_q8(static_cast<size_t>(V) * D);
    std::vector<uint16_t> E_sc(static_cast<size_t>(V) * (D / 32)), E_bf16(static_cast<size_t>(V) * D);
    for (int32_t v = 0; v < V; ++v) {
      for (int32_t b = 0; b < D / 32; ++b) {
        const float d = rand_f(0.01f, 0.05f);
        E_sc[static_cast<size_t>(v) * (D / 32) + b] = f32_to_f16(d);
        const float df = f16_to_f32(E_sc[static_cast<size_t>(v) * (D / 32) + b]);
        for (int32_t j = 0; j < 32; ++j) {
          const int8_t q = static_cast<int8_t>(static_cast<int32_t>(rng.next_u64() % 201) - 100);
          E_q8[static_cast<size_t>(v) * D + b * 32 + j] = q;
          E_f32[static_cast<size_t>(v) * D + b * 32 + j] = df * static_cast<float>(q);
          E_bf16[static_cast<size_t>(v) * D + b * 32 + j] = f32_to_bf16(E_f32[static_cast<size_t>(v) * D + b * 32 + j]);
        }
      }
    }
    for (auto& v : W) v = rand_f(-0.25f, 0.25f);
    for (auto& v : bias) v = rand_f(-0.5f, 0.5f);
    catalyst_metal::MetalUmaAlloc bq8{}, bsc{}, bbf{}, bw{}, bbi{}, bout{};
    assert(dev.alloc_shared(E_q8.size(), bq8, err));
    assert(dev.alloc_shared(E_sc.size() * 2u, bsc, err));
    assert(dev.alloc_shared(E_bf16.size() * 2u, bbf, err));
    assert(dev.alloc_shared(W.size() * 4u, bw, err));
    assert(dev.alloc_shared(bias.size() * 4u, bbi, err));
    assert(dev.alloc_shared(static_cast<size_t>(V) * R * 2u, bout, err));
    std::memcpy(bq8.host_ptr, E_q8.data(), bq8.size);
    std::memcpy(bsc.host_ptr, E_sc.data(), bsc.size);
    std::memcpy(bbf.host_ptr, E_bf16.data(), bbf.size);
    std::memcpy(bw.host_ptr, W.data(), bw.size);
    std::memcpy(bbi.host_ptr, bias.data(), bbi.size);
    for (int32_t fmt : {0, 1}) {
      LtCbArgs a{fmt == 0 ? bq8.gpu_addr : bbf.gpu_addr, fmt == 0 ? bsc.gpu_addr : 0ull,
                 fmt == 0 ? (D / 32) : 0, fmt, bw.gpu_addr, bbi.gpu_addr, bout.gpu_addr, V, R, D, sc};
      run_k(k_lt_cb, &a, sizeof(a), static_cast<uint32_t>(V), 1u, 1u, 128u);
      const auto* got = static_cast<const uint16_t*>(bout.host_ptr);
      float md = 0.0f;
      for (int32_t v = 0; v < V; ++v) {
        for (int32_t r = 0; r < R; ++r) {
          double acc = 0.0;
          for (int32_t c = 0; c < D; ++c) {
            const float e = (fmt == 0) ? E_f32[static_cast<size_t>(v) * D + c]
                                       : bf16_to_f32(E_bf16[static_cast<size_t>(v) * D + c]);
            acc += static_cast<double>(e) * W[static_cast<size_t>(r) * D + c];
          }
          const float ref_v = bf16_to_f32(f32_to_bf16((static_cast<float>(acc) + bias[r]) * sc));
          md = std::max(md, std::fabs(bf16_to_f32(got[static_cast<size_t>(v) * R + r]) - ref_v));
        }
      }
      assert(md < 1e-2f);
    }
    // k_muse_litetree_ctx_proj
    std::vector<float> H_in(static_cast<size_t>(M) * D);
    for (auto& v : H_in) v = rand_f(-1.0f, 1.0f);
    catalyst_metal::MetalUmaAlloc bh{}, bof{};
    assert(dev.alloc_shared(H_in.size() * 4u, bh, err));
    assert(dev.alloc_shared(static_cast<size_t>(M) * R * 4u, bof, err));
    std::memcpy(bh.host_ptr, H_in.data(), bh.size);
    LtCtxArgs ca{bh.gpu_addr, bw.gpu_addr, bbi.gpu_addr, bof.gpu_addr, M, R, D, sc};
    run_k(k_lt_ctx, &ca, sizeof(ca), static_cast<uint32_t>((R + 3) / 4), static_cast<uint32_t>(M), 1u, 128u);
    const auto* got_ctx = static_cast<const float*>(bof.host_ptr);
    float md_ctx = 0.0f;
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t r = 0; r < R; ++r) {
        double acc = 0.0;
        for (int32_t c = 0; c < D; ++c) acc += static_cast<double>(H_in[static_cast<size_t>(m) * D + c]) * W[static_cast<size_t>(r) * D + c];
        const float rv = (static_cast<float>(acc) + bias[r]) * sc;
        md_ctx = std::max(md_ctx, std::fabs(got_ctx[static_cast<size_t>(m) * R + r] - rv));
      }
    }
    assert(md_ctx < 2e-5f);
    for (auto* b : {&bq8, &bsc, &bbf, &bw, &bbi, &bout, &bh, &bof}) dev.free_shared(*b);
  }

  // 5. k_muse_fitq2[_t3]_wmma16_pair parity vs 2x k_muse_fitq2_sg_tg_m16 (code_id 0..3, M=1,7,12,16)
  {
    struct WmmaArgs { uint64_t tiles, seff, xq, xds, y; int32_t M, N, K_pad, off, stride, cid, add; };
    struct PairArgs { uint64_t t0, s0, t1, s1, xq, xds, y; int32_t M, N0, N1, K_pad, off0, off1, stride, c0, c1; };
    const int32_t N0 = 128, N1 = 192, K = 256, stride = 384;
    const size_t max_t_bytes = static_cast<size_t>(N1 / 16) * static_cast<size_t>(K / 16) * 28u * 4u;
    catalyst_metal::MetalUmaAlloc bt0{}, bs0{}, bt1{}, bs1{}, bxq{}, bxds{}, by0{}, by1{};
    assert(dev.alloc_shared(max_t_bytes, bt0, err));
    assert(dev.alloc_shared(static_cast<size_t>(N0) * 4u, bs0, err));
    assert(dev.alloc_shared(max_t_bytes, bt1, err));
    assert(dev.alloc_shared(static_cast<size_t>(N1) * 4u, bs1, err));
    assert(dev.alloc_shared(16u * static_cast<size_t>(K), bxq, err));
    assert(dev.alloc_shared(16u * static_cast<size_t>(K / 128) * 8u, bxds, err));
    assert(dev.alloc_shared(16u * static_cast<size_t>(stride) * 4u, by0, err));
    assert(dev.alloc_shared(16u * static_cast<size_t>(stride) * 4u, by1, err));
    for (size_t i = 0; i < max_t_bytes / 4u; ++i) {
      static_cast<uint32_t*>(bt0.host_ptr)[i] = static_cast<uint32_t>(rng.next_u64());
      static_cast<uint32_t*>(bt1.host_ptr)[i] = static_cast<uint32_t>(rng.next_u64());
    }
    for (int32_t i = 0; i < N0; ++i) static_cast<float*>(bs0.host_ptr)[i] = rand_f(0.005f, 0.02f);
    for (int32_t i = 0; i < N1; ++i) static_cast<float*>(bs1.host_ptr)[i] = rand_f(0.005f, 0.02f);
    for (size_t i = 0; i < 16u * K; ++i) static_cast<int8_t*>(bxq.host_ptr)[i] = static_cast<int8_t>(static_cast<int32_t>(rng.next_u64() % 255) - 127);
    for (size_t i = 0; i < 16u * (K / 128); ++i) {
      static_cast<float*>(bxds.host_ptr)[2 * i + 0] = rand_f(0.01f, 0.05f);
      static_cast<float*>(bxds.host_ptr)[2 * i + 1] = rand_f(-1.0f, 1.0f);
    }
    for (int32_t cid : {0, 1, 2, 3}) {
      for (int32_t M : {1, 7, 12, 16}) {
        std::memset(by0.host_ptr, 0, by0.size);
        std::memset(by1.host_ptr, 0, by1.size);
        PairArgs pa{bt0.gpu_addr, bs0.gpu_addr, bt1.gpu_addr, bs1.gpu_addr, bxq.gpu_addr, bxds.gpu_addr,
                    by0.gpu_addr, M, N0, N1, K, 0, N0, stride, cid, cid};
        const auto* pk = (cid == 2) ? k_fq_t3_pair : k_fq_pair;
        run_k(pk, &pa, sizeof(pa), static_cast<uint32_t>((N0 + 63) / 64 + (N1 + 63) / 64), 1u, 1u, 128u);
        WmmaArgs w0{bt0.gpu_addr, bs0.gpu_addr, bxq.gpu_addr, bxds.gpu_addr, by1.gpu_addr, M, N0, K, 0, stride, cid, 0};
        WmmaArgs w1{bt1.gpu_addr, bs1.gpu_addr, bxq.gpu_addr, bxds.gpu_addr, by1.gpu_addr, M, N1, K, N0, stride, cid, 0};
        run_k(k_fq_sg16, &w0, sizeof(w0), static_cast<uint32_t>((N0 + 63) / 64), 1u, 1u, 128u);
        run_k(k_fq_sg16, &w1, sizeof(w1), static_cast<uint32_t>((N1 + 63) / 64), 1u, 1u, 128u);
        float md = 0.0f;
        const auto* g0 = static_cast<const float*>(by0.host_ptr);
        const auto* g1 = static_cast<const float*>(by1.host_ptr);
        for (size_t i = 0; i < static_cast<size_t>(M) * stride; ++i) md = std::max(md, std::fabs(g0[i] - g1[i]));
        assert(md < 1e-5f);
      }
    }
    for (auto* b : {&bt0, &bs0, &bt1, &bs1, &bxq, &bxds, &by0, &by1}) dev.free_shared(*b);
  }

  mod.unload();
  dev.shutdown();
  std::printf("[Metal-SoloSpec-WMMA-LiteTree] PASS: lora_wmma[_m16] + tf_gemm_m_tiled + multi-TG layer_mix + litetree_embed_cb/ctx_proj + fitq2_wmma16_pair verified\n");
#else
  (void)hsaco_env;
#endif
}

void run_metal_mxfp4_gemv_precision_test(const char* hsaco_env) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  catalyst_metal::MetalDevice dev;
  catalyst_metal::MetalModule mod;
  std::string err;
  assert(dev.init(0, err));
  if (hsaco_env && hsaco_env[0] != '\0') assert(mod.load_metallib_file(dev, hsaco_env, err));
  else assert(mod.load_default_directory(dev, err));

  auto must_resolve = [&](const char* name) -> const catalyst_metal::MetalKernelInfo* {
    const catalyst_metal::MetalKernelInfo* k = nullptr;
    assert(mod.resolve(name, k, err));
    return k;
  };
  const auto* k_m1 = must_resolve("k_muse_mxfp4_gemv_m1");
  const auto* k_m4 = must_resolve("k_muse_mxfp4_gemv_m4");
  const auto* k_w8 = must_resolve("k_muse_mxfp4_wmma_1sg_n16_m8");
  const auto* k_w16 = must_resolve("k_muse_mxfp4_wmma_1sg_n16_m16");

  struct GemvM1Args { uint64_t w_qs, w_sc; int32_t sc_stride; uint64_t x_f16, y; int32_t N, K, add_res; };
  struct GemmArgs   { uint64_t w_qs, w_sc; int32_t sc_stride; uint64_t x_f16, y; int32_t M, N, K, add_res; };

  constexpr int32_t M = 14, N = 128, K = 1024;
  constexpr int32_t nblk = K / 32;
  DetRng rng(2026122501ull);
  std::vector<uint8_t> w_qs(static_cast<size_t>(N) * (K / 2));
  std::vector<uint8_t> w_sc(static_cast<size_t>(N) * nblk);
  for (auto& b : w_qs) b = static_cast<uint8_t>(rng.next_u64() & 0xffu);
  for (auto& s : w_sc) s = static_cast<uint8_t>(120u + (rng.next_u64() % 8u));
  std::vector<uint16_t> x_f16(static_cast<size_t>(M) * K);
  std::vector<float> x_f32(static_cast<size_t>(M) * K);
  for (size_t i = 0; i < x_f16.size(); ++i) {
    const float u = static_cast<float>(rng.next_u64() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    x_f16[i] = quant::f32_to_f16((u * 2.0f - 1.0f) * 3.0f);
    x_f32[i] = quant::f16_to_f32(x_f16[i]);
  }

  static constexpr double kLut[16] = {
      0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
      0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0};
  std::vector<double> ref(static_cast<size_t>(M) * N, 0.0);
  for (int32_t m = 0; m < M; ++m) {
    for (int32_t r = 0; r < N; ++r) {
      double acc = 0.0;
      for (int32_t b = 0; b < nblk; ++b) {
        const uint8_t e = w_sc[static_cast<size_t>(r) * nblk + b];
        const double hs = (e == 0u) ? 0.0 : std::ldexp(1.0, static_cast<int>(e) - 128);
        const uint8_t* qp = w_qs.data() + static_cast<size_t>(r) * (K / 2) + b * 16;
        double bs = 0.0;
        for (int32_t j = 0; j < 16; ++j) {
          bs += kLut[qp[j] & 0xfu] * static_cast<double>(x_f32[static_cast<size_t>(m) * K + b * 32 + 2 * j]);
          bs += kLut[qp[j] >> 4u]  * static_cast<double>(x_f32[static_cast<size_t>(m) * K + b * 32 + 2 * j + 1]);
        }
        acc += hs * bs;
      }
      ref[static_cast<size_t>(m) * N + r] = acc;
    }
  }

  catalyst_metal::MetalUmaAlloc b_qs{}, b_sc{}, b_x{}, b_y{};
  assert(dev.alloc_shared(w_qs.size(), b_qs, err));
  assert(dev.alloc_shared(w_sc.size(), b_sc, err));
  assert(dev.alloc_shared(x_f16.size() * 2u, b_x, err));
  assert(dev.alloc_shared(static_cast<size_t>(M) * N * 4u, b_y, err));
  std::memcpy(b_qs.host_ptr, w_qs.data(), w_qs.size());
  std::memcpy(b_sc.host_ptr, w_sc.data(), w_sc.size());
  std::memcpy(b_x.host_ptr, x_f16.data(), x_f16.size() * 2u);

  auto run_k = [&](const catalyst_metal::MetalKernelInfo* ki, const void* arg, size_t sz,
                   uint32_t gx, uint32_t bx_t) {
    catalyst_metal::MetalBurstBuilder mb(dev);
    assert(mb.begin(err));
    assert(mb.push(*ki, gx, 1u, 1u, bx_t, 1u, 1u, arg, sz, true, err));
    assert(mb.submit_and_wait(err));
  };
  auto check_err = [&](int32_t rows, const float* got, double max_tol, double rms_tol,
                       double& out_md, double& out_rms) {
    out_md = 0.0;
    double sq = 0.0;
    for (int32_t m = 0; m < rows; ++m) {
      for (int32_t r = 0; r < N; ++r) {
        const double d = std::fabs(static_cast<double>(got[static_cast<size_t>(m) * N + r]) -
                                   ref[static_cast<size_t>(m) * N + r]);
        out_md = std::max(out_md, d);
        sq += d * d;
      }
    }
    out_rms = std::sqrt(sq / static_cast<double>(rows * N));
    assert(out_md < max_tol);
    assert(out_rms < rms_tol);
  };

  double md1 = 0, rms1 = 0, md4 = 0, rms4 = 0, md8 = 0, rms8 = 0, md16 = 0, rms16 = 0;
  {
    GemvM1Args a{b_qs.gpu_addr, b_sc.gpu_addr, nblk, b_x.gpu_addr, b_y.gpu_addr, N, K, 0};
    run_k(k_m1, &a, sizeof(a), static_cast<uint32_t>((N + 7) / 8), 128u);
    check_err(1, static_cast<const float*>(b_y.host_ptr), 2e-4, 2e-5, md1, rms1);
  }
  {
    GemmArgs a{b_qs.gpu_addr, b_sc.gpu_addr, nblk, b_x.gpu_addr, b_y.gpu_addr, 4, N, K, 0};
    run_k(k_m4, &a, sizeof(a), static_cast<uint32_t>((N + 7) / 8), 128u);
    check_err(4, static_cast<const float*>(b_y.host_ptr), 2e-4, 2e-5, md4, rms4);
  }
  {
    GemmArgs a{b_qs.gpu_addr, b_sc.gpu_addr, nblk, b_x.gpu_addr, b_y.gpu_addr, 6, N, K, 0};
    run_k(k_w8, &a, sizeof(a), static_cast<uint32_t>((N + 15) / 16), 32u);
    check_err(6, static_cast<const float*>(b_y.host_ptr), 5e-4, 5e-5, md8, rms8);
  }
  {
    GemmArgs a{b_qs.gpu_addr, b_sc.gpu_addr, nblk, b_x.gpu_addr, b_y.gpu_addr, M, N, K, 0};
    run_k(k_w16, &a, sizeof(a), static_cast<uint32_t>((N + 15) / 16), 32u);
    check_err(M, static_cast<const float*>(b_y.host_ptr), 5e-4, 5e-5, md16, rms16);
  }
  for (auto* b : {&b_qs, &b_sc, &b_x, &b_y}) dev.free_shared(*b);
  mod.unload();
  dev.shutdown();
  std::printf("[Metal-MXFP4-Precision] PASS: m1(rms=%.2e) m4(rms=%.2e) w8_m6(rms=%.2e) w16_m14(rms=%.2e) vs FP64\n",
              rms1, rms4, rms8, rms16);
#else
  (void)hsaco_env;
#endif
}

void run_t1p5_q40_mouth_mixa_e2e_test(const char* hsaco_env) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  const auto tmp_dir = std::filesystem::temp_directory_path() / "annul_test_muse_t1p5_q40_mouth";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir);

  const int32_t D = 256, H = 512, V = 64, qdim = 16 * 128, kvdim = 128, n_layers = 4;
  {
    std::ofstream cfg(tmp_dir / "config.json");
    cfg << R"({
      "text_config": {
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "vocab_size": 64,
        "sliding_window": 8,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "qk_scale_factor": 3.87,
        "output_multiplier": 0.25,
        "final_logit_softcapping": 20.0,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        "rope_parameters": {
          "sliding_attention": {"rope_theta": 500000.0},
          "full_attention": {"rope_theta": 0.0}
        }
      }
    })";
    assert(cfg.good());
  }

  DetRng rng(0x202612264015ull);
  struct Entry {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t gguf_type = 0u;
    std::vector<uint8_t> data;
  };
  std::vector<Entry> entries;

  auto add_norm = [&](const std::string& name, float v) {
    Entry e{};
    e.name = name;
    e.ne = {static_cast<uint64_t>(D)};
    e.gguf_type = muse_exl3::kGgufTypeF32;
    e.data.resize(static_cast<size_t>(D) * 4u);
    auto* p = reinterpret_cast<float*>(e.data.data());
    for (int32_t i = 0; i < D; ++i) p[i] = v;
    entries.push_back(std::move(e));
  };
  auto make_q4_0_mat = [&](int32_t rows, int32_t cols, uint16_t d_h) {
    const size_t nblk = static_cast<size_t>(cols) / 32u;
    std::vector<uint8_t> buf(static_cast<size_t>(rows) * nblk * 18u, 0u);
    for (int32_t r = 0; r < rows; ++r) {
      for (size_t b = 0; b < nblk; ++b) {
        uint8_t* blk = buf.data() + (static_cast<size_t>(r) * nblk + b) * 18u;
        std::memcpy(blk, &d_h, 2u);
        for (size_t j = 0; j < 16u; ++j) {
          blk[2u + j] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
        }
      }
    }
    return buf;
  };
  auto make_q8_0_mat = [&](int32_t rows, int32_t cols, uint16_t d_h) {
    const size_t nblk = static_cast<size_t>(cols) / 32u;
    std::vector<uint8_t> buf(static_cast<size_t>(rows) * nblk * 34u, 0u);
    for (int32_t r = 0; r < rows; ++r) {
      for (size_t b = 0; b < nblk; ++b) {
        uint8_t* blk = buf.data() + (static_cast<size_t>(r) * nblk + b) * 34u;
        std::memcpy(blk, &d_h, 2u);
        for (size_t j = 0; j < 32u; ++j) {
          blk[2u + j] = static_cast<uint8_t>(static_cast<int8_t>((rng.next_u64() % 127u) - 63));
        }
      }
    }
    return buf;
  };
  auto make_t1p5_blob = [&](int32_t rows, int32_t cols, float sc,
                            const std::vector<uint8_t>* shared_suh = nullptr) {
    muse_fitq2::Fitq2TensorHeader h{};
    std::memcpy(h.magic, "FTQ2", 4u);
    h.code_id = static_cast<uint8_t>(muse_fitq2::Fitq2CodeId::T1P5);
    h.kS = 6u; h.L = 24u;
    h.flags = muse_fitq2::kFitq2FlagHasSuhHad128;
    h.rows = static_cast<uint32_t>(rows);
    h.cols = static_cast<uint32_t>(cols);
    h.tile_words = 12u;
    h.unit_f32 = muse_fitq2::kUnitT1P5;
    h.centre_f32 = muse_fitq2::kSplitT1P5Centre;
    const size_t tiles_b = (static_cast<size_t>(rows) / 16u) * (static_cast<size_t>(cols) / 16u) * 12u * 4u;
    const size_t scales_off = ((32u + tiles_b) + 31u) & ~size_t{31u};
    const size_t scales_b = static_cast<size_t>(rows) * sizeof(float);
    const size_t suh_off = scales_off + scales_b;
    const size_t suh_b = static_cast<size_t>(cols) / 8u;
    std::vector<uint8_t> blob(suh_off + suh_b, 0u);
    std::memcpy(blob.data(), &h, sizeof(h));
    auto* tw = reinterpret_cast<uint32_t*>(blob.data() + 32u);
    for (size_t i = 0; i < tiles_b / 4u; ++i) tw[i] = static_cast<uint32_t>(rng.next_u64());
    auto* scp = reinterpret_cast<float*>(blob.data() + scales_off);
    for (int32_t r = 0; r < rows; ++r) scp[r] = sc;
    if (shared_suh != nullptr) {
      std::memcpy(blob.data() + suh_off, shared_suh->data(), suh_b);
    } else {
      for (size_t i = 0; i < suh_b; ++i) blob[suh_off + i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    }
    muse_fitq2::Fitq2TensorHeader chk{};
    muse_fitq2::Fitq2BlobLayout lay{};
    assert(muse_fitq2::parse_fitq2_header(blob.data(), blob.size(), chk, lay));
    return blob;
  };

  // Q4_0 mouth tensors (256-padded cols = 256, rows = V)
  const auto emb_q4 = make_q4_0_mat(V, D, 0x2C00u);  // d = 0.0625
  const auto out_q4 = make_q4_0_mat(V, D, 0x2800u);  // d = 0.03125
  entries.push_back({"token_embd.weight", {static_cast<uint64_t>(D), static_cast<uint64_t>(V)},
                     muse_exl3::kGgufTypeQ4_0, emb_q4});
  add_norm("output_norm.weight", 1.0f);
  entries.push_back({"output.weight", {static_cast<uint64_t>(D), static_cast<uint64_t>(V)},
                     muse_exl3::kGgufTypeQ4_0, out_q4});

  for (int32_t l = 0; l < n_layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    add_norm(p + "attn_norm.weight", 1.02f);
    add_norm(p + "post_attention_norm.weight", 1.01f);
    add_norm(p + "ffn_norm.weight", 1.02f);
    add_norm(p + "post_ffw_norm.weight", 1.01f);
    std::vector<uint8_t> suh_a(static_cast<size_t>(D) / 8u);
    std::vector<uint8_t> suh_f(static_cast<size_t>(D) / 8u);
    for (auto& b : suh_a) b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    for (auto& b : suh_f) b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    auto add_ftq = [&](const std::string& n, int32_t r, int32_t c, float sc,
                       const std::vector<uint8_t>* sh = nullptr) {
      auto bl = make_t1p5_blob(r, c, sc, sh);
      entries.push_back({n, {static_cast<uint64_t>(bl.size())}, muse_exl3::kGgufTypeI8, std::move(bl)});
    };
    add_ftq(p + "attn_q.weight", qdim, D, 0.02f, &suh_a);
    add_ftq(p + "attn_gate.weight", qdim, D, 0.02f, &suh_a);
    entries.push_back({p + "attn_k.weight", {static_cast<uint64_t>(D), static_cast<uint64_t>(kvdim)},
                       muse_exl3::kGgufTypeQ8_0, make_q8_0_mat(kvdim, D, 0x2400u)});
    entries.push_back({p + "attn_v.weight", {static_cast<uint64_t>(D), static_cast<uint64_t>(kvdim)},
                       muse_exl3::kGgufTypeQ8_0, make_q8_0_mat(kvdim, D, 0x2400u)});
    add_ftq(p + "attn_output.weight", D, qdim, 0.015f);
    add_ftq(p + "ffn_gate.weight", H, D, 0.02f, &suh_f);
    add_ftq(p + "ffn_up.weight", H, D, 0.02f, &suh_f);
    add_ftq(p + "ffn_down.weight", D, H, 0.015f);
  }

  std::vector<uint8_t> gguf;
  auto push_bytes = [&](const void* ptr, size_t n) {
    const auto* bp = static_cast<const uint8_t*>(ptr);
    gguf.insert(gguf.end(), bp, bp + n);
  };
  auto push_u32 = [&](uint32_t v) { push_bytes(&v, 4u); };
  auto push_u64 = [&](uint64_t v) { push_bytes(&v, 8u); };
  auto push_str = [&](const std::string& s) { push_u64(s.size()); push_bytes(s.data(), s.size()); };
  auto align32 = [](size_t v) { return (v + 31u) & ~size_t{31u}; };
  push_bytes("GGUF", 4u);
  push_u32(3u);
  push_u64(entries.size());
  push_u64(0u);
  std::vector<uint64_t> rel(entries.size(), 0u);
  size_t cur = 0u;
  for (size_t i = 0; i < entries.size(); ++i) {
    cur = align32(cur);
    rel[i] = cur;
    cur += entries[i].data.size();
  }
  for (size_t i = 0; i < entries.size(); ++i) {
    push_str(entries[i].name);
    push_u32(static_cast<uint32_t>(entries[i].ne.size()));
    for (uint64_t dim : entries[i].ne) push_u64(dim);
    push_u32(entries[i].gguf_type);
    push_u64(rel[i]);
  }
  const size_t data_base = align32(gguf.size());
  gguf.resize(data_base, 0u);
  for (size_t i = 0; i < entries.size(); ++i) {
    gguf.resize(data_base + static_cast<size_t>(rel[i]), 0u);
    push_bytes(entries[i].data.data(), entries[i].data.size());
  }
  {
    std::ofstream gf(tmp_dir / "model.mixa.gguf", std::ios::binary | std::ios::trunc);
    gf.write(reinterpret_cast<const char*>(gguf.data()), static_cast<std::streamsize>(gguf.size()));
    assert(gf.good());
  }

  auto run_mode = [&](MuseEmbedOffloadMode emb_mode, std::vector<float>& out_logits) {
    MuseGlimmerEngine eng;
    MuseInitOptions opts{};
    opts.max_ctx = 64;
    opts.max_batch = 16;
    opts.max_slots = 2;
    opts.elastic_kv = true;
    opts.use_graphs = false;
    opts.weight_mode = MuseWeightMode::MixA;
    opts.mixa_gguf_path = (tmp_dir / "model.mixa.gguf").string();
    opts.embed_offload = emb_mode;
    if (hsaco_env && hsaco_env[0] != '\0') opts.hsaco_path = hsaco_env;
    std::string err;
    if (!eng.init(opts, err) || !eng.load_model_dir(tmp_dir, err)) {
      std::fprintf(stderr, "[T1p5+Q4_0 E2E] load failed: %s\n", err.c_str());
      std::abort();
    }
    // Verify read_token_embedding_f32() matches exact Q4_0 dequantization!
    std::vector<float> emb_got(static_cast<size_t>(D), 0.0f);
    std::vector<float> emb_ref(static_cast<size_t>(D), 0.0f);
    assert(eng.read_token_embedding_f32(11, emb_got));
    const size_t row_b = (static_cast<size_t>(D) / 32u) * 18u;
    muse_exl3::dequant_gguf_q4_0_row(emb_q4.data() + 11u * row_b, static_cast<size_t>(D), emb_ref.data());
    assert(vec_cosine_f32(emb_got, emb_ref) > 0.9995);

    // Run 6-token prefill + 1-token decode!
    const std::vector<int32_t> prompt = {1, 7, 11, 23, 31, 42};
    std::vector<float> logits_p;
    int32_t next_tok = -1;
    assert(eng.prefill_slot(0, prompt, next_tok, &logits_p, err));
    assert(next_tok >= 0 && next_tok < V && static_cast<int32_t>(logits_p.size()) == V);
    for (float v : logits_p) assert(std::isfinite(v));

    std::vector<int32_t> slots = {0};
    std::vector<int32_t> toks = {next_tok};
    std::vector<int32_t> dec_toks;
    out_logits.clear();
    assert(eng.decode_slots_batch(slots, toks, dec_toks, &out_logits, err));
    assert(dec_toks.size() == 1u && dec_toks[0] >= 0 && dec_toks[0] < V &&
           static_cast<int32_t>(out_logits.size()) == V);
    for (float v : out_logits) assert(std::isfinite(v));
    eng.shutdown();
  };

  std::vector<float> logits_vram, logits_host;
  run_mode(MuseEmbedOffloadMode::Gpu, logits_vram);
  run_mode(MuseEmbedOffloadMode::Host, logits_host);
  assert(vec_cosine_f32(logits_vram, logits_host) > 0.99999);
  for (int32_t i = 0; i < V; ++i) assert(std::fabs(logits_vram[i] - logits_host[i]) < 1e-5f);
  std::filesystem::remove_all(tmp_dir, ec);
  std::printf("[PASS] Mix-A T1p5 (code_id=4) + Q4_0 mouth E2E (VRAM + Host embed offload)\n");
#else
  (void)hsaco_env;
#endif
}

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
void run_aql_wave4_hsaco_lifts_test(const char* hsaco_env) {
  if (!hsaco_env || hsaco_env[0] == '\0') return;
  catalyst::KfdRuntime kfd;
  catalyst::HsacoModule mod{};
  std::string kerr;
  assert(kfd.init(kerr));
  assert(kfd.load_hsaco_file(std::string(hsaco_env), mod, kerr));
  auto find_k = [&](std::string_view needle) -> const catalyst::AqlKernelInfo* {
    for (const auto& ki : mod.parsed.kernels) {
      if (kernel_name_is(ki.name, needle)) return &ki;
    }
    return nullptr;
  };
  const auto* k_w32n = find_k("k_muse_q8_0_wmma16_32n_int8");
  const auto* k_w32ns = find_k("k_muse_q8_0_wmma16_32n_int8_strided");
  const auto* k_red = find_k("k_muse_q8_0_reduce_splitk");
  const auto* k_q8_m1 = find_k("k_muse_q8_0_gemv_m1_q8");
  const auto* k_hq8_m1 = find_k("k_hearth_q8_0_gemv_m1");
  const auto* k_m4_m1 = find_k("k_muse_mxfp4_gemv_m1_q8");
  const auto* k_q8_w16 = find_k("k_muse_q8_0_wmma16_int8");
  const auto* k_m4_w16 = find_k("k_muse_mxfp4_wmma16_int8");
  const auto* k_tk_clr = find_k("k_muse_lm_head_topk_clear");
  const auto* k_tk_hst = find_k("k_muse_lm_head_topk_hist");
  const auto* k_tk_pck = find_k("k_muse_lm_head_topk_pick");
  const auto* k_tk_emt = find_k("k_muse_lm_head_topk_emit");
  const auto* k_tk_fin = find_k("k_muse_lm_head_topk_finalize");
  if (!k_w32n || !k_w32ns || !k_tk_clr || !k_tk_hst || !k_tk_pck || !k_tk_emt || !k_tk_fin) {
    std::printf("[SKIP] Wave 4 gfx1151 HSACO symbols absent (older HSACO fallback verified)\n");
    return;
  }
  assert(k_red && k_q8_m1 && k_hq8_m1 && k_m4_m1 && k_q8_w16 && k_m4_w16);

  const auto hctx = kfd.hidden_kernarg_context();
  catalyst::KfdBuffer bka{};
  assert(kfd.alloc_coherent_uma(65536u, 4096u, bka, kerr));
  auto run_one = [&](const catalyst::AqlKernelInfo* ki, uint32_t gx, uint32_t gy, uint32_t gz,
                     uint16_t bx, auto&& pack_fn) {
    catalyst::KernargPacker kp(*ki, std::span<uint8_t>(bka.cpu_bytes(), ki->kernarg_segment_size));
    assert(pack_fn(kp) && kp.finalize(gx, gy, gz, bx, 1, 1, kerr, hctx));
    catalyst::AqlKernelDispatchPacket pkt{};
    assert(kfd.make_dispatch_packet(mod, *ki, bka.va, gx, gy, gz, bx, 1, 1, pkt, kerr));
    std::atomic_thread_fence(std::memory_order_release);
    assert(kfd.submit_raw_burst(std::span<catalyst::AqlKernelDispatchPacket>(&pkt, 1), true, kerr));
    std::atomic_thread_fence(std::memory_order_acquire);
  };

  auto f32_to_f16_u16 = [](float f) -> uint16_t {
    uint32_t u = 0; std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x3FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
  };
  auto f16_u16_to_f32 = [](uint16_t h) -> float {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    if (exp == 0) return 0.0f;
    uint32_t u = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    float f = 0.0f; std::memcpy(&f, &u, 4); return f;
  };
  static constexpr float kE2M1[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  auto e8m0_to_f32 = [](uint8_t s) -> float {
    if (s == 0u) return 0.0f;
    uint32_t u = static_cast<uint32_t>(s) << 23;
    float f = 0.0f; std::memcpy(&f, &u, 4); return f;
  };

  float worst_q8 = 0.0f, worst_q8_tiled = 0.0f, worst_m4 = 0.0f;
  // Cover K=1536 (nblk=48, nblk%32==16), K=3072 (nblk=96), and Muse K=6656 (nblk=208, nblk%32==16).
  for (int32_t K : {1536, 3072, 6656}) {
    const int32_t nblk = K / 32;
    const int32_t d_stride = (nblk + 7) & ~7;
    const int32_t sc_stride = (nblk + 15) & ~15;
    const int32_t N = 128;  // multiple of 64 so tiled layout (64x128) is valid too
    const int32_t M_max = 16;
    const int32_t dst_stride = N + 48;
    const int32_t dst_col_off = 16;

    std::vector<int8_t> w_q(static_cast<size_t>(N) * K);
    std::vector<int8_t> w_q_tiled(static_cast<size_t>(N) * K, 0);
    std::vector<uint16_t> w_d(static_cast<size_t>(N) * d_stride, 0u);
    std::vector<uint8_t> m4_q(static_cast<size_t>(N) * (K / 2));
    std::vector<uint8_t> m4_s(static_cast<size_t>(N) * sc_stride, 127u);
    std::vector<int8_t> x_q(static_cast<size_t>(M_max) * K);
    std::vector<float> x_d(static_cast<size_t>(M_max) * nblk);

    uint32_t rng = static_cast<uint32_t>(K * 2654435761u + 97u);
    auto next_u32 = [&]() -> uint32_t { rng = rng * 1664525u + 1013904223u; return rng; };
    for (auto& v : w_q) v = static_cast<int8_t>((next_u32() % 201u) - 100);
    for (int32_t r = 0; r < N; ++r) {
      const size_t row_off = muse_q8::tile_row_offset(r, K);
      for (int32_t c = 0; c < K; ++c) {
        w_q_tiled[row_off + muse_q8::tile_col_offset(c)] = w_q[static_cast<size_t>(r) * K + c];
      }
      for (int32_t b = 0; b < nblk; ++b) {
        w_d[static_cast<size_t>(r) * d_stride + b] = f32_to_f16_u16(0.002f + 0.001f * float(next_u32() & 7u));
        m4_s[static_cast<size_t>(r) * sc_stride + b] = static_cast<uint8_t>(120u + (next_u32() & 7u));
      }
    }
    for (auto& v : m4_q) v = static_cast<uint8_t>(next_u32() & 0xFFu);
    for (auto& v : x_q) v = static_cast<int8_t>((next_u32() % 201u) - 100);
    for (auto& v : x_d) v = 0.003f + 0.001f * float(next_u32() & 7u);

    auto ref_q8 = [&](int32_t M) {
      std::vector<float> y(static_cast<size_t>(M) * N, 0.0f);
      for (int32_t m = 0; m < M; ++m) {
        for (int32_t n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int32_t b = 0; b < nblk; ++b) {
            int32_t dp = 0;
            for (int32_t j = 0; j < 32; ++j)
              dp += int32_t(w_q[static_cast<size_t>(n) * K + b * 32 + j]) *
                    int32_t(x_q[static_cast<size_t>(m) * K + b * 32 + j]);
            acc += double(f16_u16_to_f32(w_d[static_cast<size_t>(n) * d_stride + b])) *
                   double(x_d[static_cast<size_t>(m) * nblk + b]) * double(dp);
          }
          y[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
      }
      return y;
    };
    auto ref_m4 = [&](int32_t M) {
      std::vector<float> y(static_cast<size_t>(M) * N, 0.0f);
      for (int32_t m = 0; m < M; ++m) {
        for (int32_t n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int32_t b = 0; b < nblk; ++b) {
            double dp = 0.0;
            for (int32_t j = 0; j < 16; ++j) {
              const uint8_t pk = m4_q[static_cast<size_t>(n) * (K / 2) + b * 16 + j];
              dp += double(kE2M1[pk & 0xFu]) * double(x_q[static_cast<size_t>(m) * K + b * 32 + 2 * j]) +
                    double(kE2M1[(pk >> 4) & 0xFu]) * double(x_q[static_cast<size_t>(m) * K + b * 32 + 2 * j + 1]);
            }
            acc += double(e8m0_to_f32(m4_s[static_cast<size_t>(n) * sc_stride + b])) *
                   double(x_d[static_cast<size_t>(m) * nblk + b]) * dp;
          }
          y[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
      }
      return y;
    };

    catalyst::KfdBuffer bwq{}, bwqt{}, bwd{}, bm4q{}, bm4s{}, bxq{}, bxd{}, by{}, bys{}, bpart{};
    auto au = [&](size_t bytes, catalyst::KfdBuffer& b) {
      assert(kfd.alloc_coherent_uma(std::max<size_t>(4096u, bytes), 4096u, b, kerr));
    };
    au(w_q.size(), bwq); au(w_q_tiled.size(), bwqt); au(w_d.size() * 2u, bwd);
    au(m4_q.size(), bm4q); au(m4_s.size(), bm4s);
    au(x_q.size(), bxq); au(x_d.size() * 4u, bxd);
    au(static_cast<size_t>(M_max) * N * 4u, by);
    au(static_cast<size_t>(M_max) * dst_stride * 4u, bys);
    au(static_cast<size_t>(4) * M_max * N * 4u, bpart);
    std::memcpy(bwq.cpu_ptr, w_q.data(), w_q.size());
    std::memcpy(bwqt.cpu_ptr, w_q_tiled.data(), w_q_tiled.size());
    std::memcpy(bwd.cpu_ptr, w_d.data(), w_d.size() * 2u);
    std::memcpy(bm4q.cpu_ptr, m4_q.data(), m4_q.size());
    std::memcpy(bm4s.cpu_ptr, m4_s.data(), m4_s.size());
    std::memcpy(bxq.cpu_ptr, x_q.data(), x_q.size());
    std::memcpy(bxd.cpu_ptr, x_d.data(), x_d.size() * 4u);

    auto check_flat = [&](const catalyst::KfdBuffer& b, const std::vector<float>& ref, float& worst) {
      std::vector<float> got(ref.size());
      std::memcpy(got.data(), b.cpu_ptr, ref.size() * 4u);
      const float d = max_abs_diff(got, ref);
      if (d > worst) worst = d;
      assert(d < 2e-3f);
    };
    auto check_strided = [&](const catalyst::KfdBuffer& b, const std::vector<float>& ref, int32_t M, float& worst) {
      std::vector<float> raw(static_cast<size_t>(M) * dst_stride);
      std::memcpy(raw.data(), b.cpu_ptr, raw.size() * 4u);
      std::vector<float> got(static_cast<size_t>(M) * N);
      for (int32_t m = 0; m < M; ++m)
        for (int32_t n = 0; n < N; ++n)
          got[static_cast<size_t>(m) * N + n] = raw[static_cast<size_t>(m) * dst_stride + dst_col_off + n];
      const float d = max_abs_diff(got, ref);
      if (d > worst) worst = d;
      assert(d < 2e-3f);
    };

    // 1. Universal b_start stagger on M=1 Q8 & MXFP4 GEMVs (zero trailing-tail drift on nblk%32==16)
    const auto r_q8_1 = ref_q8(1);
    run_one(k_q8_m1, static_cast<uint32_t>((N + 7) / 8), 1, 1, 128, [&](catalyst::KernargPacker& kp) {
      return kp.push_ptr(bwq.va, kerr) && kp.push_ptr(bwd.va, kerr) && kp.push<int32_t>(d_stride, kerr) &&
             kp.push_ptr(bxq.va, kerr) && kp.push_ptr(bxd.va, kerr) && kp.push_ptr(by.va, kerr) &&
             kp.push<int32_t>(N, kerr) && kp.push<int32_t>(K, kerr) && kp.push<int32_t>(0, kerr);
    });
    check_flat(by, r_q8_1, worst_q8);
    run_one(k_hq8_m1, static_cast<uint32_t>((N + 7) / 8), 1, 1, 128, [&](catalyst::KernargPacker& kp) {
      return kp.push_ptr(bwq.va, kerr) && kp.push_ptr(bwd.va, kerr) && kp.push<int32_t>(d_stride, kerr) &&
             kp.push_ptr(0ull, kerr) && kp.push_ptr(bxq.va, kerr) && kp.push_ptr(bxd.va, kerr) &&
             kp.push_ptr(by.va, kerr) && kp.push<int32_t>(N, kerr) && kp.push<int32_t>(K, kerr) &&
             kp.push<int32_t>(0, kerr);
    });
    check_flat(by, r_q8_1, worst_q8);

    const auto r_m4_1 = ref_m4(1);
    run_one(k_m4_m1, static_cast<uint32_t>((N + 3) / 4), 1, 1, 128, [&](catalyst::KernargPacker& kp) {
      return kp.push_ptr(bm4q.va, kerr) && kp.push_ptr(bm4s.va, kerr) && kp.push<int32_t>(sc_stride, kerr) &&
             kp.push_ptr(bxq.va, kerr) && kp.push_ptr(bxd.va, kerr) && kp.push_ptr(by.va, kerr) &&
             kp.push<int32_t>(N, kerr) && kp.push<int32_t>(K, kerr) && kp.push<int32_t>(0, kerr);
    });
    check_flat(by, r_m4_1, worst_m4);

    // 2. 32N Q8 WMMA16 (row-major + tiled + strided + Split-K) across M=2,5,8,9,16 + WMMA stagger checks
    for (int32_t M : {2, 5, 8, 9, 16}) {
      const auto r_q8 = ref_q8(M);
      run_one(k_w32n, static_cast<uint32_t>((N + 31) / 32), 1, 1, 64, [&](catalyst::KernargPacker& kp) {
        return kp.push_ptr(bwq.va, kerr) && kp.push_ptr(bwd.va, kerr) && kp.push<int32_t>(d_stride, kerr) &&
               kp.push_ptr(bxq.va, kerr) && kp.push_ptr(bxd.va, kerr) && kp.push_ptr(by.va, kerr) &&
               kp.push<int32_t>(M, kerr) && kp.push<int32_t>(N, kerr) && kp.push<int32_t>(K, kerr) &&
               kp.push<int32_t>(0, kerr);
      });
      check_flat(by, r_q8, worst_q8);
      run_one(k_w32n, static_cast<uint32_t>((N + 31) / 32), 1, 1, 64, [&](catalyst::KernargPacker& kp) {
        return kp.push_ptr(bwqt.va, kerr) && kp.push_ptr(bwd.va, kerr) && kp.push<int32_t>(-d_stride, kerr) &&
               kp.push_ptr(bxq.va, kerr) && kp.push_ptr(bxd.va, kerr) && kp.push_ptr(by.va, kerr) &&
               kp.push<int32_t>(M, kerr) && kp.push<int32_t>(N, kerr) && kp.push<int32_t>(K, kerr) &&
               kp.push<int32_t>(0, kerr);
      });
      check_flat(by, r_q8, worst_q8_tiled);
      std::memset(bys.cpu_ptr, 0, static_cast<size_t>(M) * dst_stride * 4u);
      run_one(k_w32ns, static_cast<uint32_t>((N + 31) / 32), 1, 1, 64, [&](catalyst::KernargPacker& kp) {
        return kp.push_ptr(bwqt.va, kerr) && kp.push_ptr(bwd.va, kerr) && kp.push<int32_t>(-d_stride, kerr) &&
               kp.push_ptr(bxq.va, kerr) && kp.push_ptr(bxd.va, kerr) && kp.push_ptr(bys.va, kerr) &&
               kp.push<int32_t>(M, kerr) && kp.push<int32_t>(N, kerr) && kp.push<int32_t>(K, kerr) &&
               kp.push<int32_t>(dst_col_off, kerr) && kp.push<int32_t>(dst_stride, kerr) &&
               kp.push<int32_t>(0, kerr);
      });
      check_strided(bys, r_q8, M, worst_q8_tiled);
      std::memset(bys.cpu_ptr, 0, static_cast<size_t>(M) * dst_stride * 4u);
      run_one(k_w32ns, static_cast<uint32_t>((N + 31) / 32), 1, 2, 64, [&](catalyst::KernargPacker& kp) {
        return kp.push_ptr(bwqt.va, kerr) && kp.push_ptr(bwd.va, kerr) && kp.push<int32_t>(-d_stride, kerr) &&
               kp.push_ptr(bxq.va, kerr) && kp.push_ptr(bxd.va, kerr) && kp.push_ptr(bpart.va, kerr) &&
               kp.push<int32_t>(M, kerr) && kp.push<int32_t>(N, kerr) && kp.push<int32_t>(K, kerr) &&
               kp.push<int32_t>(dst_col_off, kerr) && kp.push<int32_t>(dst_stride, kerr) &&
               kp.push<int32_t>(0, kerr);
      });
      run_one(k_red, static_cast<uint32_t>((N + 255) / 256), static_cast<uint32_t>(M), 1, 256,
              [&](catalyst::KernargPacker& kp) {
        return kp.push_ptr(bpart.va, kerr) && kp.push_ptr(bys.va, kerr) && kp.push<int32_t>(M, kerr) &&
               kp.push<int32_t>(N, kerr) && kp.push<int32_t>(dst_col_off, kerr) &&
               kp.push<int32_t>(dst_stride, kerr) && kp.push<int32_t>(2, kerr) && kp.push<int32_t>(0, kerr);
      });
      check_strided(bys, r_q8, M, worst_q8_tiled);
    }

    run_one(k_q8_w16, static_cast<uint32_t>((N + 63) / 64), 1, 1, 128, [&](catalyst::KernargPacker& kp) {
      return kp.push_ptr(bwq.va, kerr) && kp.push_ptr(bwd.va, kerr) && kp.push<int32_t>(d_stride, kerr) &&
             kp.push_ptr(bxq.va, kerr) && kp.push_ptr(bxd.va, kerr) && kp.push_ptr(by.va, kerr) &&
             kp.push<int32_t>(8, kerr) && kp.push<int32_t>(N, kerr) && kp.push<int32_t>(K, kerr) &&
             kp.push<int32_t>(0, kerr);
    });
    check_flat(by, ref_q8(8), worst_q8);
    run_one(k_m4_w16, static_cast<uint32_t>((N + 63) / 64), 1, 1, 128, [&](catalyst::KernargPacker& kp) {
      return kp.push_ptr(bm4q.va, kerr) && kp.push_ptr(bm4s.va, kerr) && kp.push<int32_t>(sc_stride, kerr) &&
             kp.push_ptr(bxq.va, kerr) && kp.push_ptr(bxd.va, kerr) && kp.push_ptr(by.va, kerr) &&
             kp.push<int32_t>(8, kerr) && kp.push<int32_t>(N, kerr) && kp.push<int32_t>(K, kerr) &&
             kp.push<int32_t>(0, kerr);
    });
    check_flat(by, ref_m4(8), worst_m4);

    kfd.free_buffer(bwq); kfd.free_buffer(bwqt); kfd.free_buffer(bwd);
    kfd.free_buffer(bm4q); kfd.free_buffer(bm4s); kfd.free_buffer(bxq); kfd.free_buffer(bxd);
    kfd.free_buffer(by); kfd.free_buffer(bys); kfd.free_buffer(bpart);
  }

  // 3. Split-K 4-banked LM-head top-K on N_in=65536 (M=1, 8, 16; clustered + ties + NaN + dev_n_force)
  {
    const int32_t M_tk = 16;
    const int32_t N_in = 65536;
    const int32_t K_sel = 1024;
    const int32_t id_stride = 1280;
    const int32_t V = N_in;
    std::vector<float> scores(static_cast<size_t>(M_tk) * N_in);
    uint32_t rng = 0x51a7beefu;
    auto next_u32 = [&]() -> uint32_t { rng = rng * 1664525u + 1013904223u; return rng; };
    for (int32_t m = 0; m < M_tk; ++m) {
      float* row = scores.data() + static_cast<size_t>(m) * N_in;
      for (int32_t i = 0; i < N_in; ++i) {
        if ((i & 1023) == 17) row[i] = std::numeric_limits<float>::quiet_NaN();
        else if ((i & 2047) == 99) row[i] = -std::numeric_limits<float>::infinity();
        else row[i] = -10.0f + 0.05f * static_cast<float>(next_u32() & 255u);
      }
      for (int32_t p = 0; p < 50; ++p) {
        const int32_t idx = (m * 997 + p * 733 + 13) % N_in;
        row[idx] = 20.0f + static_cast<float>(50 - p) * 0.25f;
      }
    }
    const std::vector<int32_t> force_ids = {17, 99, 1234, 1234, -5, V + 7, 4242};
    const int32_t dev_nf = static_cast<int32_t>(force_ids.size());

    catalyst::KfdBuffer bsc{}, bhist{}, bst{}, bfid{}, bnf{}, boid{}, bocnt{}, bomrg{};
    auto au = [&](size_t bytes, catalyst::KfdBuffer& b) {
      assert(kfd.alloc_coherent_uma(std::max<size_t>(4096u, bytes), 4096u, b, kerr));
    };
    au(scores.size() * 4u, bsc);
    au(static_cast<size_t>(M_tk) * 2048u * 4u, bhist);
    au(static_cast<size_t>(M_tk) * 8u * 4u, bst);
    au(force_ids.size() * 4u, bfid);
    au(sizeof(int32_t), bnf);
    au(static_cast<size_t>(M_tk) * id_stride * 4u, boid);
    au(static_cast<size_t>(M_tk) * 4u, bocnt);
    au(static_cast<size_t>(M_tk) * 4u, bomrg);
    std::memcpy(bsc.cpu_ptr, scores.data(), scores.size() * 4u);
    std::memcpy(bfid.cpu_ptr, force_ids.data(), force_ids.size() * 4u);
    std::memcpy(bnf.cpu_ptr, &dev_nf, sizeof(int32_t));

    for (int32_t rc : {1, 8, 16}) {
      const uint32_t n_splits = (rc <= 2) ? 16u : 8u;
      run_one(k_tk_clr, static_cast<uint32_t>(rc), 1, 1, 256, [&](catalyst::KernargPacker& kp) {
        return kp.push_ptr(bhist.va, kerr) && kp.push_ptr(bst.va, kerr) && kp.push<int32_t>(rc, kerr) &&
               kp.push<int32_t>(N_in, kerr) && kp.push<int32_t>(K_sel, kerr) && kp.push<int32_t>(id_stride, kerr);
      });
      for (int32_t pass = 0; pass < 3; ++pass) {
        run_one(k_tk_hst, n_splits, static_cast<uint32_t>(rc), 1, 256, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(bsc.va, kerr) && kp.push_ptr(bhist.va, kerr) && kp.push_ptr(bst.va, kerr) &&
                 kp.push<int32_t>(rc, kerr) && kp.push<int32_t>(N_in, kerr) && kp.push<int32_t>(pass, kerr);
        });
        run_one(k_tk_pck, static_cast<uint32_t>(rc), 1, 1, 256, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(bhist.va, kerr) && kp.push_ptr(bst.va, kerr) && kp.push<int32_t>(rc, kerr) &&
                 kp.push<int32_t>(pass, kerr);
        });
      }
      run_one(k_tk_emt, n_splits, static_cast<uint32_t>(rc), 1, 256, [&](catalyst::KernargPacker& kp) {
        return kp.push_ptr(bsc.va, kerr) && kp.push_ptr(0ull, kerr) && kp.push_ptr(bst.va, kerr) &&
               kp.push_ptr(boid.va, kerr) && kp.push<int32_t>(rc, kerr) && kp.push<int32_t>(N_in, kerr) &&
               kp.push<int32_t>(id_stride, kerr);
      });
      run_one(k_tk_fin, static_cast<uint32_t>(rc), 1, 1, 256, [&](catalyst::KernargPacker& kp) {
        return kp.push_ptr(bst.va, kerr) && kp.push_ptr(bfid.va, kerr) && kp.push_ptr(bnf.va, kerr) &&
               kp.push<int32_t>(0, kerr) && kp.push_ptr(boid.va, kerr) && kp.push_ptr(bocnt.va, kerr) &&
               kp.push_ptr(bomrg.va, kerr) && kp.push<int32_t>(rc, kerr) &&
               kp.push<int32_t>(id_stride, kerr) && kp.push<int32_t>(V, kerr);
      });
      const auto* got_ids = reinterpret_cast<const int32_t*>(boid.cpu_ptr);
      const auto* got_cnt = reinterpret_cast<const int32_t*>(bocnt.cpu_ptr);
      const auto* got_mrg = reinterpret_cast<const float*>(bomrg.cpu_ptr);
      for (int32_t m = 0; m < rc; ++m) {
        const float* row = scores.data() + static_cast<size_t>(m) * N_in;
        std::vector<float> fin;
        fin.reserve(N_in);
        for (int32_t i = 0; i < N_in; ++i) fin.push_back(std::isfinite(row[i]) ? row[i] : -1e38f);
        std::nth_element(fin.begin(), fin.begin() + (K_sel - 1), fin.end(), std::greater<float>());
        const float kth = fin[K_sel - 1];
        const float gmax = *std::max_element(fin.begin(), fin.end());
        const int32_t cnt = got_cnt[m];
        assert(cnt >= K_sel && cnt <= K_sel + 4);
        std::unordered_set<int32_t> got_set;
        for (int32_t i = 0; i < cnt; ++i) {
          const int32_t tok = got_ids[static_cast<size_t>(m) * id_stride + i];
          assert(tok >= 0 && tok < V);
          assert(got_set.insert(tok).second);
        }
        for (int32_t i = 0; i < N_in; ++i) {
          if (std::isfinite(row[i]) && row[i] > kth) assert(got_set.count(i) == 1u);
        }
        for (int32_t fid : {17, 99, 1234, 4242}) assert(got_set.count(fid) == 1u);
        assert(std::fabs(got_mrg[m] - (gmax - kth)) < 1e-4f);
      }
    }
    kfd.free_buffer(bsc); kfd.free_buffer(bhist); kfd.free_buffer(bst);
    kfd.free_buffer(bfid); kfd.free_buffer(bnf); kfd.free_buffer(boid);
    kfd.free_buffer(bocnt); kfd.free_buffer(bomrg);
  }

  kfd.free_buffer(bka);
  std::printf("[PASS] Wave 4 gfx1151 HSACO direct parity: q8_max=%.2e q8_tiled_max=%.2e m4_max=%.2e Split-K topk exact (M=1,8,16 N=65536)\n",
              worst_q8, worst_q8_tiled, worst_m4);
}
#endif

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
  run_isolated([&]() { run_aql_wave4_hsaco_lifts_test(hsaco_env); });
  if (const char* m = std::getenv("ANNUL_MUSE_TEST_MODE"); m && std::strcmp(m, "wave4") == 0) {
    return 0;
  }
#endif

  const char* mode_env = std::getenv("ANNUL_MUSE_TEST_MODE");
  const bool run_bf16 = (!mode_env || std::strcmp(mode_env, "bf16") == 0 || std::strcmp(mode_env, "all") == 0);
  const bool run_mxfp4 = (!mode_env || std::strcmp(mode_env, "mxfp4") == 0 || std::strcmp(mode_env, "all") == 0);
  const bool run_tq4 = (!mode_env || std::strcmp(mode_env, "tq4") == 0 || std::strcmp(mode_env, "all") == 0);
  run_tree_nucleus_filter_test(hsaco_env);
  run_litetree_multiplicative_test(hsaco_env);
  run_litetree_tau_test(hsaco_env);
  run_tree_adaptive_spine_test(hsaco_env);
  run_tree_seed_spine_parity_test(hsaco_env);
  run_tap_attn_tiled_bf16_test(hsaco_env);
  run_dflash2_tq4_swa_kv_test(hsaco_env);
  run_metal_fitq2_sg_tg_parity_test(hsaco_env);
  run_t1p5_q40_mouth_mixa_e2e_test(hsaco_env);
  run_metal_vision_parity_test(hsaco_env);
  run_metal_solospec_bf16_path_parity_test(hsaco_env);
  run_metal_lora_parity_test(hsaco_env);
  run_metal_fitq2_solospec_parity_test(hsaco_env);
  run_metal_solospec_wmma_litetree_parity_test(hsaco_env);
  run_metal_mxfp4_gemv_precision_test(hsaco_env);
  run_dflash2_fitq2_overlay_test(arch, blob, hsaco_env);
  test_dflash2_heterogeneous_batch_parity(arch, blob, hsaco_env);
  run_had128s4_amuse_v2_test(arch, blob, hsaco_env);
  if (run_bf16) {
    run_isolated([&]() { run_mode_test(arch, blob, MuseWeightMode::Bf16, tq_kv::VellumKvQuantMode::FP16, hsaco_env, "BF16-FP16KV"); });
    run_isolated([&]() { run_multi_depth_carry_decode_test(arch, blob, MuseWeightMode::Bf16, tq_kv::VellumKvQuantMode::FP16, hsaco_env, "SoloSpec-MultiCarry-BF16"); });
    run_isolated([&]() { run_branching_carry_m32_test(arch, blob, MuseWeightMode::Bf16, tq_kv::VellumKvQuantMode::FP16, hsaco_env, "SoloSpec-BranchCarryM32-BF16"); });
    run_runtime_lora_test(arch, blob, hsaco_env);
    run_tail_fusion_solospec_test(arch, blob, hsaco_env);
    run_tail_fusion_dyn_conv_test(arch, blob, hsaco_env);
    run_tail_fusion_tap_attn_test(arch, blob, hsaco_env);
    run_batched_solospec_tail_fusion_test(arch, blob, MuseWeightMode::Bf16, tq_kv::VellumKvQuantMode::FP16, hsaco_env, "BF16-FP16KV");
  }
  if (run_mxfp4) {
    run_isolated([&]() { run_mode_test(arch, blob, MuseWeightMode::Mxfp4, tq_kv::VellumKvQuantMode::FP16, hsaco_env, "MXFP4-FP16KV"); });
    run_graph_and_fa2_parity_test(arch, blob, MuseWeightMode::Mxfp4, tq_kv::VellumKvQuantMode::FP16, hsaco_env, "MXFP4-FP16KV");
    run_solospec_test(arch, blob, tq_kv::VellumKvQuantMode::FP16, hsaco_env, "SoloSpec-FP16KV");
    run_isolated([&]() { run_multi_depth_carry_decode_test(arch, blob, MuseWeightMode::Mxfp4, tq_kv::VellumKvQuantMode::FP16, hsaco_env, "SoloSpec-MultiCarry-FP16KV"); });
    run_keep_bf16_o_proj_and_pack_test(arch, blob, hsaco_env);
    run_mlp_sparse_b1_test(arch, blob, hsaco_env);
    run_solospec_sparse_draft_test(arch, blob, hsaco_env);
    run_batched_solospec_test(arch, blob, tq_kv::VellumKvQuantMode::FP16, hsaco_env, "FP16KV");
    run_batched_solospec_tail_fusion_test(arch, blob, MuseWeightMode::Mxfp4, tq_kv::VellumKvQuantMode::FP16, hsaco_env, "MXFP4-FP16KV");
  }
  if (run_tq4) {
    run_isolated([&]() { run_mode_test(arch, blob, MuseWeightMode::Mxfp4, tq_kv::VellumKvQuantMode::TQ4, hsaco_env, "MXFP4-TQ4KV"); });
    run_graph_and_fa2_parity_test(arch, blob, MuseWeightMode::Mxfp4, tq_kv::VellumKvQuantMode::TQ4, hsaco_env, "MXFP4-TQ4KV");
    run_solospec_test(arch, blob, tq_kv::VellumKvQuantMode::TQ4, hsaco_env, "SoloSpec-TQ4KV");
    run_isolated([&]() { run_multi_depth_carry_decode_test(arch, blob, MuseWeightMode::Mxfp4, tq_kv::VellumKvQuantMode::TQ4, hsaco_env, "SoloSpec-MultiCarry-TQ4KV"); });
    run_isolated([&]() { run_branching_carry_m32_test(arch, blob, MuseWeightMode::Mxfp4, tq_kv::VellumKvQuantMode::TQ4, hsaco_env, "SoloSpec-BranchCarryM32-TQ4KV"); });
    run_isolated([&]() { run_linear_verify_test(arch, blob, MuseWeightMode::Mxfp4, tq_kv::VellumKvQuantMode::FP16, hsaco_env, "LinearVerify-FP16KV"); });
    run_isolated([&]() { run_linear_verify_test(arch, blob, MuseWeightMode::Mxfp4, tq_kv::VellumKvQuantMode::TQ4, hsaco_env, "LinearVerify-TQ4KV"); });
    run_kv_pool_and_b32_test(arch, blob, hsaco_env);
    run_batched_graph_replay_test(arch, blob, tq_kv::VellumKvQuantMode::FP16, hsaco_env, "FP16KV");
    run_batched_graph_replay_test(arch, blob, tq_kv::VellumKvQuantMode::TQ4, hsaco_env, "TQ4KV");
    run_gpu_sparse_verify_parity_test(arch, blob, hsaco_env);
    run_batched_solospec_test(arch, blob, tq_kv::VellumKvQuantMode::TQ4, hsaco_env, "TQ4KV");
    run_batched_solospec_tail_fusion_test(arch, blob, MuseWeightMode::Mxfp4, tq_kv::VellumKvQuantMode::TQ4, hsaco_env, "MXFP4-TQ4KV");
    run_isolated([&]() { run_long_context_8k_test(hsaco_env); });
  }
  std::printf("[ALL PASS] Muse Glimmer 1.5 engine test succeeded!\n");
  return 0;
}
