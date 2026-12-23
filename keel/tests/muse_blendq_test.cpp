// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Unit + optional GPU test for selective mixed-precision KV (BlendQ) in MuseGlimmerEngine:
//   - Spec parser coverage (off, swa-f16, global-early, balanced, full:<list>, ranges, rejects bad input)
//   - 8-layer synthetic Muse model (6 SWA w/ ring wrap + 2 full NoPE layers at 3 and 7)
//   - kv_blendq="off" is bit-identical to default TQ4 and FP16
//   - kv_blendq="balanced" splits full_lo (TQ4) and full_hi (FP16) cleanly, stays strictly between
//     TQ4 and FP16 KV memory, supports prefill/decode/prefix-reuse/tree-verify/compact/elastic-reset,
//     and matches pure FP16 reference strictly better than pure TQ4!

#include "muse_tiny_model.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace kps::keel;
using namespace kps::keel::muse_test;

namespace {

void build_synthetic_muse_8l(MuseGlimmerArchConfig& arch, std::vector<uint8_t>& blob, int32_t vocab = 128) {
  arch = MuseGlimmerArchConfig{};
  arch.dim = 128;
  arch.intermediate_size = 256;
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
  arch.layer_rope_theta = {500000.0f, 500000.0f, 500000.0f, 0.0f, 500000.0f, 500000.0f, 500000.0f, 0.0f};

  DetRng rng(20261223ull);
  std::vector<StTensor> ts;
  const int64_t D = arch.dim, H = arch.intermediate_size, V = arch.vocab_size;
  const int64_t qdim = arch.n_heads * arch.head_dim;
  const int64_t kvdim = arch.n_kv_heads * arch.head_dim;

  ts.push_back(make_bf16_rand("model.language_model.embed_tokens.weight", {V, D}, rng, 0.25f));
  ts.push_back(make_bf16_const("model.language_model.norm.weight", {D}, 1.0f));
  ts.push_back(make_bf16_rand("lm_head.weight", {V, D}, rng, 0.15f));

  for (int32_t l = 0; l < arch.n_layers; ++l) {
    const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
    ts.push_back(make_bf16_const(p + "input_layernorm.weight", {D}, 0.08f));
    ts.push_back(make_bf16_const(p + "post_attention_layernorm.weight", {D}, 0.04f));
    ts.push_back(make_bf16_const(p + "pre_feedforward_layernorm.weight", {D}, 0.08f));
    ts.push_back(make_bf16_const(p + "post_feedforward_layernorm.weight", {D}, 0.04f));
    ts.push_back(make_bf16_rand(p + "self_attn.q_proj.weight", {qdim, D}, rng, 0.10f));
    ts.push_back(make_bf16_rand(p + "self_attn.k_proj.weight", {kvdim, D}, rng, 0.10f));
    ts.push_back(make_bf16_rand(p + "self_attn.v_proj.weight", {kvdim, D}, rng, 0.10f));
    ts.push_back(make_bf16_rand(p + "self_attn.gate_proj.weight", {qdim, D}, rng, 0.10f));
    ts.push_back(make_bf16_rand(p + "self_attn.o_proj.weight", {D, qdim}, rng, 0.06f));
    ts.push_back(make_bf16_rand(p + "mlp.gate_proj.weight", {H, D}, rng, 0.09f));
    ts.push_back(make_bf16_rand(p + "mlp.up_proj.weight", {H, D}, rng, 0.09f));
    ts.push_back(make_bf16_rand(p + "mlp.down_proj.weight", {D, H}, rng, 0.07f));
  }
  blob = serialize_safetensors(ts);
}

void test_parser() {
  bool swa_f16 = false;
  std::vector<uint8_t> hi;
  std::string err;

  assert(MuseGlimmerEngine::parse_kv_blendq_spec("", 13, swa_f16, hi, err) && !swa_f16);
  for (uint8_t v : hi) assert(v == 0u);

  assert(MuseGlimmerEngine::parse_kv_blendq_spec("off", 13, swa_f16, hi, err) && !swa_f16);
  for (uint8_t v : hi) assert(v == 0u);

  assert(MuseGlimmerEngine::parse_kv_blendq_spec("swa-f16", 13, swa_f16, hi, err) && swa_f16);
  for (uint8_t v : hi) assert(v == 0u);

  assert(MuseGlimmerEngine::parse_kv_blendq_spec("global-early", 13, swa_f16, hi, err) && !swa_f16);
  assert(hi[0] == 1u && hi[2] == 1u && hi[1] == 0u && hi[12] == 0u);

  assert(MuseGlimmerEngine::parse_kv_blendq_spec("balanced", 13, swa_f16, hi, err) && swa_f16);
  assert(hi[0] == 1u && hi[2] == 1u && hi[1] == 0u && hi[12] == 0u);

  assert(MuseGlimmerEngine::parse_kv_blendq_spec("balanced", 2, swa_f16, hi, err) && swa_f16);
  assert(hi.size() == 2 && hi[0] == 1u && hi[1] == 0u);

  assert(MuseGlimmerEngine::parse_kv_blendq_spec("swa=f16,full=0,2", 13, swa_f16, hi, err) && swa_f16);
  assert(hi[0] == 1u && hi[2] == 1u && hi[1] == 0u && hi[3] == 0u);

  assert(MuseGlimmerEngine::parse_kv_blendq_spec("full:1-3", 5, swa_f16, hi, err) && !swa_f16);
  assert(hi[0] == 0u && hi[1] == 1u && hi[2] == 1u && hi[3] == 1u && hi[4] == 0u);

  // Syntax-only validation before model arch is loaded.
  assert(MuseGlimmerEngine::parse_kv_blendq_spec("swa=f16,full=0,2", -1, swa_f16, hi, err) && swa_f16);

  // Reject invalid specs.
  assert(!MuseGlimmerEngine::parse_kv_blendq_spec("bogus", 13, swa_f16, hi, err));
  assert(!MuseGlimmerEngine::parse_kv_blendq_spec("full:13", 13, swa_f16, hi, err));
  assert(!MuseGlimmerEngine::parse_kv_blendq_spec("2", 13, swa_f16, hi, err));
  assert(!MuseGlimmerEngine::parse_kv_blendq_spec("swa-f16,", 13, swa_f16, hi, err));
  assert(!MuseGlimmerEngine::parse_kv_blendq_spec("full:4-2", 13, swa_f16, hi, err));
  std::printf("[blendq-parser] PASS\n");
}

void test_kv_pool_accounting() {
  constexpr size_t kMiB = 1ull << 20;
  constexpr size_t kGiB = 1ull << 30;
  // Realistic Muse-Glimmer-1.5 TQ4 full-KV geometry:
  //   13 full layers * 2 (K,V) * 132 B/tok = 3,432 B/tok
  //   39 SWA layers * 2 * 4096 * 132 B ~ 40.2 MiB/slot
  //   DFlash-2 context ring: 2 * 40 MiB = 80 MiB/slot
  constexpr size_t kPerTok = 3432u;
  constexpr size_t kSwaSlot = 40u * kMiB;
  constexpr size_t kDfSlot = 80u * kMiB;
  constexpr size_t kFixedNoDf = kSwaSlot;
  constexpr size_t kFixedWithDf = kSwaSlot + kDfSlot;
  constexpr int32_t kSlots = 8;
  constexpr int32_t kCtx = 1048576;

  // 1. Explicit kv_pool_bytes: hard byte cap is never raised after DFlash-2 loads,
  //    and kv_pool_tokens() subtracts BOTH SWA and DFlash-2 rings.
  {
    constexpr size_t kHardCap = 2u * kGiB;
    const size_t lim_pre = MuseGlimmerEngine::compute_kv_pool_limit_bytes(
        kHardCap, 0, true, 8192, kSlots, kCtx, kPerTok, kFixedNoDf, 64u * kGiB, false);
    const size_t lim_post = MuseGlimmerEngine::compute_kv_pool_limit_bytes(
        kHardCap, 0, true, 8192, kSlots, kCtx, kPerTok, kFixedWithDf, 60u * kGiB, false);
    assert(lim_pre == kHardCap);
    assert(lim_post == kHardCap);
    const int64_t tok_pre = MuseGlimmerEngine::compute_kv_pool_tokens(
        lim_pre, kHardCap, 0, kSlots, kPerTok, kFixedNoDf);
    const int64_t tok_post = MuseGlimmerEngine::compute_kv_pool_tokens(
        lim_post, kHardCap, 0, kSlots, kPerTok, kFixedWithDf);
    assert(tok_pre == static_cast<int64_t>((kHardCap - kSlots * kFixedNoDf) / kPerTok));
    assert(tok_post == static_cast<int64_t>((kHardCap - kSlots * kFixedWithDf) / kPerTok));
    assert(tok_post < tok_pre);
    // Cap smaller than fixed rings reports 0 available full-KV tokens (no underflow).
    assert(MuseGlimmerEngine::compute_kv_pool_tokens(
               kSlots * kFixedWithDf - 1u, kSlots * kFixedWithDf - 1u, 0, kSlots, kPerTok, kFixedWithDf) == 0);
  }

  // 2. Explicit kv_pool_tokens on UMA: raises pool limit by max_slots * 2 * dflash2_kv_buffer_bytes
  //    while keeping reported full-KV token capacity exact.
  {
    constexpr int64_t kReqTok = 524288;
    const size_t lim_pre = MuseGlimmerEngine::compute_kv_pool_limit_bytes(
        0, kReqTok, true, 8192, kSlots, kCtx, kPerTok, kFixedNoDf, 64u * kGiB, false);
    const size_t lim_post = MuseGlimmerEngine::compute_kv_pool_limit_bytes(
        0, kReqTok, true, 8192, kSlots, kCtx, kPerTok, kFixedWithDf, 60u * kGiB, false);
    assert(lim_post - lim_pre == static_cast<size_t>(kSlots) * kDfSlot);
    assert(MuseGlimmerEngine::compute_kv_pool_tokens(
               lim_pre, 0, kReqTok, kSlots, kPerTok, kFixedNoDf) == kReqTok);
    assert(MuseGlimmerEngine::compute_kv_pool_tokens(
               lim_post, 0, kReqTok, kSlots, kPerTok, kFixedWithDf) == kReqTok);
  }

  // 3. Explicit kv_pool_tokens on a 24 GiB discrete CUDA GPU:
  //    clamps safely against (avail_vram - min_free) and (avail_vram / 2) when avail <= min_free,
  //    so DFlash-2 rings can never blow past discrete VRAM floor!
  {
    constexpr int64_t kReqTok = 1048576;  // ~3.6 GiB full KV + ~960 MiB fixed = ~4.56 GiB desired
    // Case 3a: 4 GiB free VRAM post-weights, 2 GiB min_free -> clamped to 2 GiB!
    const size_t lim_clamped = MuseGlimmerEngine::compute_kv_pool_limit_bytes(
        0, kReqTok, true, 2048, kSlots, kCtx, kPerTok, kFixedWithDf, 4u * kGiB, true);
    assert(lim_clamped == 2u * kGiB);
    const int64_t tok_clamped = MuseGlimmerEngine::compute_kv_pool_tokens(
        lim_clamped, 0, kReqTok, kSlots, kPerTok, kFixedWithDf);
    assert(tok_clamped == static_cast<int64_t>((2u * kGiB - kSlots * kFixedWithDf) / kPerTok));
    assert(tok_clamped < kReqTok);

    // Case 3b: tight 24 GiB card where avail (1.5 GiB) <= min_free (2 GiB) -> clamped to avail / 2 (768 MiB)!
    const size_t lim_tight = MuseGlimmerEngine::compute_kv_pool_limit_bytes(
        0, kReqTok, true, 2048, kSlots, kCtx, kPerTok, kFixedWithDf, 1536u * kMiB, true);
    assert(lim_tight == 768u * kMiB);
    assert(MuseGlimmerEngine::compute_kv_pool_tokens(
               lim_tight, 0, kReqTok, kSlots, kPerTok, kFixedWithDf) == 0);
  }

  // 4. Auto elastic (min_free_ram_mib) before & after DFlash-2 on UMA and 24 GiB discrete GPU:
  {
    // UMA 128 GiB host: 80 GiB free pre-DF2 -> 77 GiB free post-DF2 (min_free=8 GiB)
    const size_t uma_pre = MuseGlimmerEngine::compute_kv_pool_limit_bytes(
        0, 0, true, 8192, kSlots, kCtx, kPerTok, kFixedNoDf, 80u * kGiB, false);
    const size_t uma_post = MuseGlimmerEngine::compute_kv_pool_limit_bytes(
        0, 0, true, 8192, kSlots, kCtx, kPerTok, kFixedWithDf, 77u * kGiB, false);
    assert(uma_pre == 72u * kGiB);
    assert(uma_post == 69u * kGiB);
    const int64_t uma_tok_pre = MuseGlimmerEngine::compute_kv_pool_tokens(
        uma_pre, 0, 0, kSlots, kPerTok, kFixedNoDf);
    const int64_t uma_tok_post = MuseGlimmerEngine::compute_kv_pool_tokens(
        uma_post, 0, 0, kSlots, kPerTok, kFixedWithDf);
    assert(uma_tok_post < uma_tok_pre);
    assert(uma_tok_post == static_cast<int64_t>((69u * kGiB - kSlots * kFixedWithDf) / kPerTok));

    // Discrete 24 GiB GPU: 6 GiB free VRAM pre-DF2 -> 4 GiB free post-DF2 (min_free=2 GiB)
    const size_t cuda_pre = MuseGlimmerEngine::compute_kv_pool_limit_bytes(
        0, 0, true, 2048, kSlots, kCtx, kPerTok, kFixedNoDf, 6u * kGiB, true);
    const size_t cuda_post = MuseGlimmerEngine::compute_kv_pool_limit_bytes(
        0, 0, true, 2048, kSlots, kCtx, kPerTok, kFixedWithDf, 4u * kGiB, true);
    assert(cuda_pre == 4u * kGiB);
    assert(cuda_post == 2u * kGiB);
    const int64_t cuda_tok_post = MuseGlimmerEngine::compute_kv_pool_tokens(
        cuda_post, 0, 0, kSlots, kPerTok, kFixedWithDf);
    assert(cuda_tok_post == static_cast<int64_t>((2u * kGiB - kSlots * kFixedWithDf) / kPerTok));

    // Discrete GPU where avail <= min_free -> avail / 2
    const size_t cuda_tight = MuseGlimmerEngine::compute_kv_pool_limit_bytes(
        0, 0, true, 2048, kSlots, kCtx, kPerTok, kFixedWithDf, 1600u * kMiB, true);
    assert(cuda_tight == 800u * kMiB);

    // 5. Auto max_batch UMA guard: UMA >=40 GiB promotes 512 -> 2048,
    //    while discrete 32 GiB VRAM GPU inside a 256 GiB host MUST stay 512!
    assert(MuseGlimmerEngine::resolve_auto_max_batch(512, true, /*is_discrete=*/false, 96u * kGiB) == 2048);
    assert(MuseGlimmerEngine::resolve_auto_max_batch(512, true, /*is_discrete=*/true, 230u * kGiB) == 512);
    assert(MuseGlimmerEngine::resolve_auto_max_batch(512, false, /*is_discrete=*/false, 96u * kGiB) == 512);
    assert(MuseGlimmerEngine::resolve_auto_max_batch(512, true, /*is_discrete=*/false, 32u * kGiB) == 512);

    // 6. Transient boot-dip recovery on discrete 32 GiB R9700:
    //    If another process momentarily holds ~10 GiB at boot (7.5 GiB free -> 5.5 GiB limit),
    //    re-probing (raw_free + resident_kv = 19.5 GiB) recovers the full 17.5 GiB pool limit!
    const size_t boot_dip_lim = MuseGlimmerEngine::compute_kv_pool_limit_bytes(
        0, 0, true, 2048, kSlots, kCtx, kPerTok, kFixedWithDf, 7680u * kMiB, true);
    assert(boot_dip_lim == 5632u * kMiB);
    const size_t recovered_lim = MuseGlimmerEngine::compute_kv_pool_limit_bytes(
        0, 0, true, 2048, kSlots, kCtx, kPerTok, kFixedWithDf, 19968u * kMiB, true);
    assert(recovered_lim == 17920u * kMiB);
  }
  std::printf("[kv-pool-accounting] PASS\n");
}

struct RunOut {
  std::vector<float> logits;
  std::vector<float> clone_logits;
  std::vector<float> tree_logits;
  size_t kv_bytes_128 = 0;
  std::string summary;
  bool swa_tq4 = false;
  bool mixed = false;
  int32_t n_lo = 0;
  int32_t n_hi = 0;
  bool l3_tq4 = false;
  bool l7_tq4 = false;
};

double mse(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size() && !a.empty());
  double s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    s += d * d;
  }
  return s / static_cast<double>(a.size());
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  float mx = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    mx = std::max(mx, std::fabs(a[i] - b[i]));
  }
  return mx;
}

RunOut run_config(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    tq_kv::VellumKvQuantMode kv_quant,
    const char* blendq,
    const char* hsaco_env) {
  RunOut out{};
  MuseGlimmerEngine eng;
  MuseInitOptions opts{};
  opts.max_ctx = 512;
  opts.max_batch = 64;
  opts.max_slots = 3;
  opts.elastic_kv = true;
  opts.weight_mode = MuseWeightMode::Bf16;
  opts.kv_quant = kv_quant;
  opts.kv_blendq = blendq;
  if (hsaco_env) opts.hsaco_path = hsaco_env;
  std::string err;
  if (!eng.init(opts, err)) {
    std::fprintf(stderr, "[blendq:%s] init failed: %s\n", blendq, err.c_str());
    std::abort();
  }
  if (!eng.load_from_memory(blob, arch, err)) {
    std::fprintf(stderr, "[blendq:%s] load failed: %s\n", blendq, err.c_str());
    std::abort();
  }
  out.summary = eng.kv_blendq_summary();
  out.swa_tq4 = eng.swa_kv_tq4();
  out.mixed = eng.uses_mixed_kv();
  out.n_lo = eng.n_full_lo_layers();
  out.n_hi = eng.n_full_hi_layers();
  out.l3_tq4 = eng.layer_kv_tq4(3);
  out.l7_tq4 = eng.layer_kv_tq4(7);
  out.kv_bytes_128 = eng.estimate_slot_kv_bytes(128);

  // Prefill past SWA ring (24 > window=8) + 4 decode steps.
  const std::vector<int32_t> prompt = {
      1, 7, 13, 21, 34, 55, 89, 12, 24, 36, 48, 60,
      72, 84, 96, 108, 3, 9, 15, 27, 45, 63, 81, 99};
  int32_t tok = -1;
  std::vector<float> logits;
  assert(eng.prefill_slot(0, prompt, tok, &logits, err));
  for (int32_t step = 0; step < 4; ++step) {
    const int32_t one[1] = {(tok + step * 5 + 3) % arch.vocab_size};
    assert(eng.prefill_slot(0, one, tok, &logits, err));
  }
  out.logits = logits;

  // Cross-slot prefix clone/reuse check (slot 1 reuses slot 0's 24-token prefix + 2 fresh tokens).
  std::vector<int32_t> ext = prompt;
  ext.push_back(42);
  ext.push_back(19);
  int32_t tok_clone = -1;
  int32_t cached = 0;
  assert(eng.prefill_with_reuse(1, ext, tok_clone, cached, &out.clone_logits, err));

  // Tree verify + KV compaction check on slot 2.
  assert(eng.prefill_slot(2, prompt, tok, nullptr, err));
  solospec::VellumTreePlan plan{};
  plan.base_pos = static_cast<int32_t>(prompt.size());
  plan.n_nodes = 4;
  plan.token_ids[0] = tok;
  plan.token_ids[1] = (tok + 1) % 128;
  plan.token_ids[2] = (tok + 2) % 128;
  plan.token_ids[3] = (tok + 3) % 128;
  plan.parent_idx[0] = -1;
  plan.parent_idx[1] = 0;
  plan.parent_idx[2] = 0;
  plan.parent_idx[3] = 1;
  assert(plan.rebuild_metadata());
  assert(eng.forward_tree_verify_checked(2, plan, nullptr, &out.tree_logits, nullptr, err));
  const int32_t path[2] = {0, 1};
  const int32_t acc_toks[2] = {plan.token_ids[0], plan.token_ids[1]};
  assert(eng.compact_tree_kv(2, plan.base_pos, plan.n_nodes, path, acc_toks, err));

#if ANNUL_MUSE_HAS_GPU
  // Elastic reset accounting: all active KV returns to 0 bytes resident.
  assert(eng.memory_stats().kv_full_resident_bytes > 0);
  eng.reset_all_slots();
  const auto ms_after = eng.memory_stats();
  assert(ms_after.kv_full_resident_bytes == 0);
  assert(ms_after.kv_swa_resident_bytes == 0);
#endif
  return out;
}

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
void write_run_out(const std::filesystem::path& p, const RunOut& r) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  assert(out.good());
  auto wvec = [&](const std::vector<float>& v) {
    const uint64_t n = v.size();
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    if (n > 0) out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
  };
  auto wstr = [&](const std::string& s) {
    const uint64_t n = s.size();
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    if (n > 0) out.write(s.data(), static_cast<std::streamsize>(n));
  };
  wvec(r.logits);
  wvec(r.clone_logits);
  wvec(r.tree_logits);
  wstr(r.summary);
  out.write(reinterpret_cast<const char*>(&r.kv_bytes_128), sizeof(r.kv_bytes_128));
  out.write(reinterpret_cast<const char*>(&r.swa_tq4), sizeof(r.swa_tq4));
  out.write(reinterpret_cast<const char*>(&r.mixed), sizeof(r.mixed));
  out.write(reinterpret_cast<const char*>(&r.n_lo), sizeof(r.n_lo));
  out.write(reinterpret_cast<const char*>(&r.n_hi), sizeof(r.n_hi));
  out.write(reinterpret_cast<const char*>(&r.l3_tq4), sizeof(r.l3_tq4));
  out.write(reinterpret_cast<const char*>(&r.l7_tq4), sizeof(r.l7_tq4));
  assert(out.good());
}

RunOut read_run_out(const std::filesystem::path& p) {
  RunOut r{};
  std::ifstream in(p, std::ios::binary);
  assert(in.good());
  auto rvec = [&](std::vector<float>& v) {
    uint64_t n = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(n));
    v.resize(static_cast<size_t>(n));
    if (n > 0) in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
  };
  auto rstr = [&](std::string& s) {
    uint64_t n = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(n));
    s.resize(static_cast<size_t>(n));
    if (n > 0) in.read(s.data(), static_cast<std::streamsize>(n));
  };
  rvec(r.logits);
  rvec(r.clone_logits);
  rvec(r.tree_logits);
  rstr(r.summary);
  in.read(reinterpret_cast<char*>(&r.kv_bytes_128), sizeof(r.kv_bytes_128));
  in.read(reinterpret_cast<char*>(&r.swa_tq4), sizeof(r.swa_tq4));
  in.read(reinterpret_cast<char*>(&r.mixed), sizeof(r.mixed));
  in.read(reinterpret_cast<char*>(&r.n_lo), sizeof(r.n_lo));
  in.read(reinterpret_cast<char*>(&r.n_hi), sizeof(r.n_hi));
  in.read(reinterpret_cast<char*>(&r.l3_tq4), sizeof(r.l3_tq4));
  in.read(reinterpret_cast<char*>(&r.l7_tq4), sizeof(r.l7_tq4));
  assert(in.good());
  return r;
}
#endif

RunOut run_config_isolated(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    tq_kv::VellumKvQuantMode kv_quant,
    const char* blendq,
    const char* hsaco_env,
    const char* tag) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  const auto tmp = std::filesystem::temp_directory_path() /
                   ("muse-blendq-" + std::string(tag) + "-" + std::to_string(::getpid()) + ".bin");
  run_isolated([&] {
    const RunOut r = run_config(arch, blob, kv_quant, blendq, hsaco_env);
    write_run_out(tmp, r);
  });
  const RunOut r = read_run_out(tmp);
  std::error_code ec;
  std::filesystem::remove(tmp, ec);
  return r;
#else
  (void)tag;
  return run_config(arch, blob, kv_quant, blendq, hsaco_env);
#endif
}

}  // namespace

int main() {
  test_parser();
  test_kv_pool_accounting();
  MuseGlimmerArchConfig arch{};
  std::vector<uint8_t> blob;
  build_synthetic_muse_8l(arch, blob);

  const char* hsaco_env = std::getenv("ANNUL_MUSE_HSACO");
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  if (!hsaco_env || !*hsaco_env) {
    std::printf("[muse_blendq_test] SKIP GPU run (ANNUL_MUSE_HSACO unset)\n");
    return 0;
  }
#endif

  const RunOut fp16_ref = run_config_isolated(arch, blob, tq_kv::VellumKvQuantMode::FP16, "off", hsaco_env, "fp16");
  const RunOut fp16_noop = run_config_isolated(arch, blob, tq_kv::VellumKvQuantMode::FP16, "balanced", hsaco_env, "fp16-noop");
  const RunOut tq4_def = run_config_isolated(arch, blob, tq_kv::VellumKvQuantMode::TQ4, "", hsaco_env, "tq4-def");
  const RunOut tq4_off = run_config_isolated(arch, blob, tq_kv::VellumKvQuantMode::TQ4, "off", hsaco_env, "tq4-off");
  const RunOut swa_f16 = run_config_isolated(arch, blob, tq_kv::VellumKvQuantMode::TQ4, "swa-f16", hsaco_env, "swa-f16");
  const RunOut balanced = run_config_isolated(arch, blob, tq_kv::VellumKvQuantMode::TQ4, "balanced", hsaco_env, "balanced");

  // Off is bit-identical to default; balanced on FP16 base is a clean no-op.
  assert(max_abs_diff(tq4_def.logits, tq4_off.logits) == 0.0f);
  assert(max_abs_diff(tq4_def.tree_logits, tq4_off.tree_logits) == 0.0f);
  assert(fp16_noop.summary == "off" && !fp16_noop.mixed && fp16_noop.n_hi == 0);
  assert(max_abs_diff(fp16_ref.logits, fp16_noop.logits) == 0.0f);

  // Structural checks on balanced (swa-f16 + full:0 -> layer 3 FP16, layer 7 TQ4).
  assert(balanced.summary == "balanced");
  assert(!balanced.swa_tq4 && balanced.mixed);
  assert(balanced.n_lo == 1 && balanced.n_hi == 1);
  assert(!balanced.l3_tq4 && balanced.l7_tq4);
  assert(swa_f16.summary == "swa-f16" && !swa_f16.swa_tq4 && swa_f16.mixed);
  assert(swa_f16.n_lo == 2 && swa_f16.n_hi == 0);

  // Memory strictly between pure TQ4 and pure FP16.
  assert(balanced.kv_bytes_128 > tq4_off.kv_bytes_128);
  assert(balanced.kv_bytes_128 < fp16_ref.kv_bytes_128);

  const double mse_tq4 = mse(tq4_off.logits, fp16_ref.logits);
  const double mse_bal = mse(balanced.logits, fp16_ref.logits);
  const double tree_mse_tq4 = mse(tq4_off.tree_logits, fp16_ref.tree_logits);
  const double tree_mse_bal = mse(balanced.tree_logits, fp16_ref.tree_logits);
  std::printf("[muse_blendq_test] kv_bytes@128: tq4=%zu balanced=%zu fp16=%zu\n",
              tq4_off.kv_bytes_128, balanced.kv_bytes_128, fp16_ref.kv_bytes_128);
  std::printf("[muse_blendq_test] logit MSE vs FP16: tq4=%.6e balanced=%.6e (tree tq4=%.6e balanced=%.6e)\n",
              mse_tq4, mse_bal, tree_mse_tq4, tree_mse_bal);
  assert(mse_bal < mse_tq4);
  assert(tree_mse_bal < tree_mse_tq4);
  std::printf("[muse_blendq_test] PASS\n");
  return 0;
}
