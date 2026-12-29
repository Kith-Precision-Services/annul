// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Unit + optional GPU test for selective mixed-precision KV (BlendQ) in MuseGlimmerEngine:
//   - Spec parser coverage (off, swa-f16, global-early, balanced, full-k=tq8, full:<list>, ranges, rejects bad input)
//   - Byte-budget accounting for Muse 13-Global-NoPE geometry (raw & 16B-aligned)
//   - 8-layer synthetic Muse model (6 SWA w/ ring wrap + 2 full NoPE layers at 3 and 7)
//   - kv_blendq="off" is bit-identical to default TQ4 and FP16; balanced + full-k=tq8 on FP16 is a no-op
//   - kv_blendq="full-k=tq8" (K=TQ8, V=TQ4) + layer/head-salted FWHT-128 signs across prefill/decode/
//     prefix-reuse/tree-verify/compact/elastic-reset
//   - 13-Global-NoPE-layer (32:2 GQA, hd=128, qk_scale=3.87, seq_len=2048) witness comparing
//     off (TQ4) vs balanced (2/13 FP16) vs full-k=tq8 (13/13 K=TQ8,V=TQ4), salted vs unsalted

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

inline void check_ok(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "[muse_blendq_test] FAIL line %d: %s\n", line, msg);
    std::fflush(stderr);
    std::abort();
  }
}
#define CHECK_OK(cond, msg) check_ok((cond), (msg), __LINE__)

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
  bool full_k_tq8 = false;
  std::vector<uint8_t> hi;
  std::string err;

  CHECK_OK(MuseGlimmerEngine::parse_kv_blendq_spec("", 13, swa_f16, hi, full_k_tq8, err) && !swa_f16 && !full_k_tq8, "empty");
  for (uint8_t v : hi) CHECK_OK(v == 0u, "empty hi");

  CHECK_OK(MuseGlimmerEngine::parse_kv_blendq_spec("off", 13, swa_f16, hi, full_k_tq8, err) && !swa_f16 && !full_k_tq8, "off");
  for (uint8_t v : hi) CHECK_OK(v == 0u, "off hi");

  CHECK_OK(MuseGlimmerEngine::parse_kv_blendq_spec("swa-f16", 13, swa_f16, hi, full_k_tq8, err) && swa_f16 && !full_k_tq8, "swa-f16");
  for (uint8_t v : hi) CHECK_OK(v == 0u, "swa-f16 hi");

  CHECK_OK(MuseGlimmerEngine::parse_kv_blendq_spec("global-early", 13, swa_f16, hi, full_k_tq8, err) && !swa_f16 && !full_k_tq8, "global-early");
  CHECK_OK(hi[0] == 1u && hi[2] == 1u && hi[1] == 0u && hi[12] == 0u, "global-early mask");

  CHECK_OK(MuseGlimmerEngine::parse_kv_blendq_spec("balanced", 13, swa_f16, hi, full_k_tq8, err) && swa_f16 && !full_k_tq8, "balanced 13");
  CHECK_OK(hi[0] == 1u && hi[2] == 1u && hi[1] == 0u && hi[12] == 0u, "balanced mask");

  CHECK_OK(MuseGlimmerEngine::parse_kv_blendq_spec("balanced", 2, swa_f16, hi, err) && swa_f16, "balanced 2");
  CHECK_OK(hi.size() == 2 && hi[0] == 1u && hi[1] == 0u, "balanced 2 mask");

  CHECK_OK(MuseGlimmerEngine::parse_kv_blendq_spec("swa=f16,full=0,2", 13, swa_f16, hi, err) && swa_f16, "swa=f16,full=0,2");
  CHECK_OK(hi[0] == 1u && hi[2] == 1u && hi[1] == 0u && hi[3] == 0u, "swa=f16,full=0,2 mask");

  CHECK_OK(MuseGlimmerEngine::parse_kv_blendq_spec("full:1-3", 5, swa_f16, hi, err) && !swa_f16, "full:1-3");
  CHECK_OK(hi[0] == 0u && hi[1] == 1u && hi[2] == 1u && hi[3] == 1u && hi[4] == 0u, "full:1-3 mask");

  CHECK_OK(MuseGlimmerEngine::parse_kv_blendq_spec("full-k=tq8", 13, swa_f16, hi, full_k_tq8, err) && !swa_f16 && full_k_tq8, "full-k=tq8");
  CHECK_OK(MuseGlimmerEngine::parse_kv_blendq_spec("full-k:tq8", 13, swa_f16, hi, full_k_tq8, err) && !swa_f16 && full_k_tq8, "full-k:tq8");
  CHECK_OK(MuseGlimmerEngine::parse_kv_blendq_spec("full_k_tq8", 13, swa_f16, hi, full_k_tq8, err) && !swa_f16 && full_k_tq8, "full_k_tq8");
  CHECK_OK(MuseGlimmerEngine::parse_kv_blendq_spec("swa-f16,full-k=tq8", 13, swa_f16, hi, full_k_tq8, err) && swa_f16 && full_k_tq8, "swa-f16,full-k=tq8");
  CHECK_OK(MuseGlimmerEngine::parse_kv_blendq_spec("balanced,full-k=tq8", 13, swa_f16, hi, full_k_tq8, err) && swa_f16 && full_k_tq8 && hi[0] == 1u && hi[2] == 1u, "balanced,full-k=tq8");
  CHECK_OK(MuseGlimmerEngine::parse_kv_blendq_spec("full-k=tq8,full:0,2", 13, swa_f16, hi, full_k_tq8, err) && !swa_f16 && full_k_tq8 && hi[0] == 1u && hi[2] == 1u && hi[1] == 0u, "full-k=tq8,full:0,2");

  // Syntax-only validation before model arch is loaded.
  CHECK_OK(MuseGlimmerEngine::parse_kv_blendq_spec("swa=f16,full=0,2,full-k=tq8", -1, swa_f16, hi, full_k_tq8, err) && swa_f16 && full_k_tq8, "syntax-only");

  // Reject invalid specs.
  CHECK_OK(!MuseGlimmerEngine::parse_kv_blendq_spec("bogus", 13, swa_f16, hi, err), "reject bogus");
  CHECK_OK(!MuseGlimmerEngine::parse_kv_blendq_spec("full-k=bogus", 13, swa_f16, hi, full_k_tq8, err), "reject full-k=bogus");
  CHECK_OK(!MuseGlimmerEngine::parse_kv_blendq_spec("full-k=fp8", 13, swa_f16, hi, full_k_tq8, err), "reject full-k=fp8");
  CHECK_OK(!MuseGlimmerEngine::parse_kv_blendq_spec("full-k=", 13, swa_f16, hi, full_k_tq8, err), "reject full-k=");
  CHECK_OK(!MuseGlimmerEngine::parse_kv_blendq_spec("full:13", 13, swa_f16, hi, err), "reject full:13");
  CHECK_OK(!MuseGlimmerEngine::parse_kv_blendq_spec("2", 13, swa_f16, hi, err), "reject bare 2");
  CHECK_OK(!MuseGlimmerEngine::parse_kv_blendq_spec("swa-f16,", 13, swa_f16, hi, err), "reject trailing comma");
  CHECK_OK(!MuseGlimmerEngine::parse_kv_blendq_spec("full:4-2", 13, swa_f16, hi, err), "reject reversed range");
  std::printf("[blendq-parser] PASS\n");
}

void test_row_byte_budgets() {
  constexpr int32_t kNkv = 2;
  constexpr int32_t kHd = 128;
  constexpr size_t kFullLayers = 13u;

  const size_t raw_tq4 = kFullLayers * 2u * kNkv * tq_kv::kv_head_total_bytes(tq_kv::VellumKvQuantMode::TQ4, kHd);
  const size_t raw_tq8 = kFullLayers * kNkv *
                         (tq_kv::kv_head_total_bytes(tq_kv::VellumKvQuantMode::TQ8, kHd) +
                          tq_kv::kv_head_total_bytes(tq_kv::VellumKvQuantMode::TQ4, kHd));
  const size_t raw_bal = 2u * 2u * kNkv * tq_kv::kv_head_total_bytes(tq_kv::VellumKvQuantMode::FP16, kHd) +
                         11u * 2u * kNkv * tq_kv::kv_head_total_bytes(tq_kv::VellumKvQuantMode::TQ4, kHd);
  const size_t raw_f16 = kFullLayers * 2u * kNkv * tq_kv::kv_head_total_bytes(tq_kv::VellumKvQuantMode::FP16, kHd);

  CHECK_OK(raw_tq4 == 3432u, "raw tq4 3432");
  CHECK_OK(raw_bal == 4952u, "raw balanced 4952");
  CHECK_OK(raw_tq8 == 5096u, "raw full-k=tq8 5096");
  CHECK_OK(raw_f16 == 13312u, "raw fp16 13312");

  const size_t rb_tq4 = MuseGlimmerEngine::compute_kv_row_bytes(kNkv, kHd, tq_kv::VellumKvQuantMode::TQ4);
  const size_t rb_tq8 = MuseGlimmerEngine::compute_kv_row_bytes(kNkv, kHd, tq_kv::VellumKvQuantMode::TQ8);
  const size_t rb_f16 = MuseGlimmerEngine::compute_kv_row_bytes(kNkv, kHd, tq_kv::VellumKvQuantMode::FP16);
  CHECK_OK(rb_tq4 == 144u && rb_tq8 == 272u && rb_f16 == 512u, "16B-aligned row bytes n_kv=2");
  CHECK_OK((kFullLayers * 2u * rb_tq4) == 3744u, "aligned tq4 3744");
  CHECK_OK((2u * 2u * rb_f16 + 11u * 2u * rb_tq4) == 5216u, "aligned balanced 5216");
  CHECK_OK((kFullLayers * (rb_tq8 + rb_tq4)) == 5408u, "aligned full-k=tq8 5408");
  CHECK_OK((kFullLayers * 2u * rb_f16) == 13312u, "aligned fp16 13312");

  // Also check n_kv=1 16B-aligned row bytes (synthetic 8L model).
  CHECK_OK(MuseGlimmerEngine::compute_kv_row_bytes(1, 128, tq_kv::VellumKvQuantMode::TQ4) == 80u, "n_kv=1 tq4 80");
  CHECK_OK(MuseGlimmerEngine::compute_kv_row_bytes(1, 128, tq_kv::VellumKvQuantMode::TQ8) == 144u, "n_kv=1 tq8 144");
  CHECK_OK(MuseGlimmerEngine::compute_kv_row_bytes(1, 128, tq_kv::VellumKvQuantMode::FP16) == 256u, "n_kv=1 fp16 256");

  // Check layer/head salt properties: deterministic, layer<0 => 0u, distinct across layers & heads.
  CHECK_OK(tq_kv::fwht_kv_salt(-1, 0) == 0u, "salt(-1,0)==0");
  CHECK_OK(tq_kv::fwht_kv_salt(0, 0) != 0u, "salt(0,0)!=0");
  CHECK_OK(tq_kv::fwht_kv_salt(3, 0) != tq_kv::fwht_kv_salt(7, 0), "salt distinct across layers");
  CHECK_OK(tq_kv::fwht_kv_salt(3, 0) != tq_kv::fwht_kv_salt(3, 1), "salt distinct across kv heads");
  std::printf("[blendq-bytes-salt] PASS (raw B/tok: tq4=%zu bal=%zu full-k=tq8=%zu fp16=%zu; aligned: 3744/5216/5408/13312)\n",
              raw_tq4, raw_bal, raw_tq8, raw_f16);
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
    //    One rule for every serve, so it is asserted where it is defined: prefill_width.hpp.
    assert(resolve_auto_max_batch(512, true, /*is_discrete=*/false, 96u * kGiB) == 2048);
    assert(resolve_auto_max_batch(512, true, /*is_discrete=*/true, 230u * kGiB) == 512);
    assert(resolve_auto_max_batch(512, false, /*is_discrete=*/false, 96u * kGiB) == 512);
    assert(resolve_auto_max_batch(512, true, /*is_discrete=*/false, 32u * kGiB) == 512);
    // An explicit --max-batch always stands, above the auto width or below it.
    assert(resolve_auto_max_batch(4096, true, /*is_discrete=*/false, 96u * kGiB) == 4096);

    // 5b. The second width a serve carries. Nano hands the engine opts_.prefill_chunk, so the
    //     engine's raised bite only reads wider if this one follows it. A width nobody asked for
    //     follows; a width a caller asked for stands; neither ever exceeds the engine's bite.
    assert(resolve_prefill_chunk(512, /*chunk_set=*/false, 2048) == 2048);  // the rule reaches the serve
    assert(resolve_prefill_chunk(512, /*chunk_set=*/false, 512) == 512);    // no rule, no change
    assert(resolve_prefill_chunk(1024, /*chunk_set=*/true, 2048) == 1024);  // a caller's narrower width stands
    assert(resolve_prefill_chunk(4096, /*chunk_set=*/true, 2048) == 2048);  // and is held to the engine's bite
    assert(resolve_prefill_chunk(4096, /*chunk_set=*/true, 4096) == 4096);  // both named together, both honoured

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
  size_t full_bpt = 0;
  std::string summary;
  bool swa_tq4 = false;
  bool full_k_tq8 = false;
  bool mixed = false;
  int32_t n_lo = 0;
  int32_t n_hi = 0;
  bool l3_tq4 = false;
  bool l7_tq4 = false;
  bool l3_k_tq8 = false;
  bool l7_k_tq8 = false;
};

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double x = static_cast<double>(a[i]);
    const double y = static_cast<double>(b[i]);
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  const double den = std::sqrt(na) * std::sqrt(nb);
  return (den > 0.0) ? (dot / den) : 0.0;
}

double mse(const std::vector<float>& a, const std::vector<float>& b) {
  CHECK_OK(a.size() == b.size() && !a.empty(), "mse size mismatch");
  double s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    s += d * d;
  }
  return s / static_cast<double>(a.size());
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  CHECK_OK(a.size() == b.size(), "max_abs_diff size mismatch");
  float mx = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    mx = std::max(mx, std::fabs(a[i] - b[i]));
  }
  return mx;
}

bool all_finite(const std::vector<float>& v) {
  for (float x : v) {
    if (!std::isfinite(x)) return false;
  }
  return !v.empty();
}

RunOut run_config(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    tq_kv::VellumKvQuantMode kv_quant,
    const char* blendq,
    bool kv_fwht_salt,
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
  opts.kv_fwht_salt = kv_fwht_salt;
  if (hsaco_env) opts.hsaco_path = hsaco_env;
  std::string err;
  if (!eng.init(opts, err)) {
    std::fprintf(stderr, "[blendq:%s,salt=%d] init failed: %s\n", blendq, int(kv_fwht_salt), err.c_str());
    std::fflush(stderr);
    std::abort();
  }
  if (!eng.load_from_memory(blob, arch, err)) {
    std::fprintf(stderr, "[blendq:%s,salt=%d] load failed: %s\n", blendq, int(kv_fwht_salt), err.c_str());
    std::fflush(stderr);
    std::abort();
  }
  out.summary = eng.kv_blendq_summary();
  out.swa_tq4 = eng.swa_kv_tq4();
  out.full_k_tq8 = eng.full_k_tq8();
  out.mixed = eng.uses_mixed_kv();
  out.n_lo = eng.n_full_lo_layers();
  out.n_hi = eng.n_full_hi_layers();
  out.l3_tq4 = eng.layer_kv_tq4(3);
  out.l7_tq4 = eng.layer_kv_tq4(7);
  out.l3_k_tq8 = eng.layer_kv_k_tq8(3);
  out.l7_k_tq8 = eng.layer_kv_k_tq8(7);
  out.kv_bytes_128 = eng.estimate_slot_kv_bytes(128);
  out.full_bpt = eng.full_kv_bytes_per_token();

  // Prefill past SWA ring (24 > window=8) + 4 teacher-forced decode steps (fixed tokens so KV precision
  // is measured cleanly without greedy argmax token-flip chaos on near-ties).
  const std::vector<int32_t> prompt = {
      1, 7, 13, 21, 34, 55, 89, 12, 24, 36, 48, 60,
      72, 84, 96, 108, 3, 9, 15, 27, 45, 63, 81, 99};
  const int32_t dec_toks[4] = {17, 43, 91, 6};
  int32_t tok = -1;
  std::vector<float> logits;
  if (!eng.prefill_slot(0, prompt, tok, &logits, err)) {
    std::fprintf(stderr, "[blendq:%s,salt=%d] prefill failed: %s\n", blendq, int(kv_fwht_salt), err.c_str());
    std::fflush(stderr);
    std::abort();
  }
  for (int32_t step = 0; step < 4; ++step) {
    const int32_t one[1] = {dec_toks[step] % arch.vocab_size};
    if (!eng.prefill_slot(0, one, tok, &logits, err)) {
      std::fprintf(stderr, "[blendq:%s,salt=%d] decode %d failed: %s\n", blendq, int(kv_fwht_salt), step, err.c_str());
      std::fflush(stderr);
      std::abort();
    }
  }
  out.logits = logits;
  CHECK_OK(all_finite(out.logits), "decode logits finite");

  // Cross-slot prefix clone/reuse check (slot 1 reuses slot 0's 24-token prefix + 2 fresh tokens).
  std::vector<int32_t> ext = prompt;
  ext.push_back(42);
  ext.push_back(19);
  int32_t tok_clone = -1;
  int32_t cached = 0;
  if (!eng.prefill_with_reuse(1, ext, tok_clone, cached, &out.clone_logits, err)) {
    std::fprintf(stderr, "[blendq:%s,salt=%d] prefill_with_reuse failed: %s\n", blendq, int(kv_fwht_salt), err.c_str());
    std::fflush(stderr);
    std::abort();
  }
  CHECK_OK(all_finite(out.clone_logits), "clone logits finite");

  // Tree verify + KV compaction check on slot 2 (fixed token IDs for apples-to-apples MSE).
  if (!eng.prefill_slot(2, prompt, tok, nullptr, err)) {
    std::fprintf(stderr, "[blendq:%s,salt=%d] slot2 prefill failed: %s\n", blendq, int(kv_fwht_salt), err.c_str());
    std::fflush(stderr);
    std::abort();
  }
  solospec::VellumTreePlan plan{};
  plan.base_pos = static_cast<int32_t>(prompt.size());
  plan.n_nodes = 4;
  plan.token_ids[0] = 17;
  plan.token_ids[1] = 18;
  plan.token_ids[2] = 19;
  plan.token_ids[3] = 20;
  plan.parent_idx[0] = -1;
  plan.parent_idx[1] = 0;
  plan.parent_idx[2] = 0;
  plan.parent_idx[3] = 1;
  CHECK_OK(plan.rebuild_metadata(), "plan.rebuild_metadata");
  if (!eng.forward_tree_verify_checked(2, plan, nullptr, &out.tree_logits, nullptr, err)) {
    std::fprintf(stderr, "[blendq:%s,salt=%d] tree verify failed: %s\n", blendq, int(kv_fwht_salt), err.c_str());
    std::fflush(stderr);
    std::abort();
  }
  CHECK_OK(all_finite(out.tree_logits), "tree logits finite");
  const int32_t path[2] = {0, 1};
  const int32_t acc_toks[2] = {plan.token_ids[0], plan.token_ids[1]};
  if (!eng.compact_tree_kv(2, plan.base_pos, plan.n_nodes, path, acc_toks, err)) {
    std::fprintf(stderr, "[blendq:%s,salt=%d] compact failed: %s\n", blendq, int(kv_fwht_salt), err.c_str());
    std::fflush(stderr);
    std::abort();
  }

#if ANNUL_MUSE_HAS_GPU
  // Elastic reset accounting: all active KV returns to 0 bytes resident.
  CHECK_OK(eng.memory_stats().kv_full_resident_bytes > 0, "kv_full_resident_bytes > 0");
  eng.reset_all_slots();
  const auto ms_after = eng.memory_stats();
  CHECK_OK(ms_after.kv_full_resident_bytes == 0, "kv_full_resident_bytes reset to 0");
  CHECK_OK(ms_after.kv_swa_resident_bytes == 0, "kv_swa_resident_bytes reset to 0");
#endif
  return out;
}

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
void write_run_out(const std::filesystem::path& p, const RunOut& r) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  CHECK_OK(out.good(), "write_run_out open");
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
  out.write(reinterpret_cast<const char*>(&r.full_bpt), sizeof(r.full_bpt));
  out.write(reinterpret_cast<const char*>(&r.swa_tq4), sizeof(r.swa_tq4));
  out.write(reinterpret_cast<const char*>(&r.full_k_tq8), sizeof(r.full_k_tq8));
  out.write(reinterpret_cast<const char*>(&r.mixed), sizeof(r.mixed));
  out.write(reinterpret_cast<const char*>(&r.n_lo), sizeof(r.n_lo));
  out.write(reinterpret_cast<const char*>(&r.n_hi), sizeof(r.n_hi));
  out.write(reinterpret_cast<const char*>(&r.l3_tq4), sizeof(r.l3_tq4));
  out.write(reinterpret_cast<const char*>(&r.l7_tq4), sizeof(r.l7_tq4));
  out.write(reinterpret_cast<const char*>(&r.l3_k_tq8), sizeof(r.l3_k_tq8));
  out.write(reinterpret_cast<const char*>(&r.l7_k_tq8), sizeof(r.l7_k_tq8));
  CHECK_OK(out.good(), "write_run_out flush");
}

RunOut read_run_out(const std::filesystem::path& p) {
  RunOut r{};
  std::ifstream in(p, std::ios::binary);
  CHECK_OK(in.good(), "read_run_out open");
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
  in.read(reinterpret_cast<char*>(&r.full_bpt), sizeof(r.full_bpt));
  in.read(reinterpret_cast<char*>(&r.swa_tq4), sizeof(r.swa_tq4));
  in.read(reinterpret_cast<char*>(&r.full_k_tq8), sizeof(r.full_k_tq8));
  in.read(reinterpret_cast<char*>(&r.mixed), sizeof(r.mixed));
  in.read(reinterpret_cast<char*>(&r.n_lo), sizeof(r.n_lo));
  in.read(reinterpret_cast<char*>(&r.n_hi), sizeof(r.n_hi));
  in.read(reinterpret_cast<char*>(&r.l3_tq4), sizeof(r.l3_tq4));
  in.read(reinterpret_cast<char*>(&r.l7_tq4), sizeof(r.l7_tq4));
  in.read(reinterpret_cast<char*>(&r.l3_k_tq8), sizeof(r.l3_k_tq8));
  in.read(reinterpret_cast<char*>(&r.l7_k_tq8), sizeof(r.l7_k_tq8));
  CHECK_OK(in.good(), "read_run_out done");
  return r;
}
#endif

RunOut run_config_isolated(
    const MuseGlimmerArchConfig& arch,
    const std::vector<uint8_t>& blob,
    tq_kv::VellumKvQuantMode kv_quant,
    const char* blendq,
    bool kv_fwht_salt,
    const char* hsaco_env,
    const char* tag) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  const auto tmp = std::filesystem::temp_directory_path() /
                   ("muse-blendq-" + std::string(tag) + "-" + std::to_string(::getpid()) + ".bin");
  run_isolated([&] {
    const RunOut r = run_config(arch, blob, kv_quant, blendq, kv_fwht_salt, hsaco_env);
    write_run_out(tmp, r);
  });
  const RunOut r = read_run_out(tmp);
  std::error_code ec;
  std::filesystem::remove(tmp, ec);
  return r;
#else
  (void)tag;
  return run_config(arch, blob, kv_quant, blendq, kv_fwht_salt, hsaco_env);
#endif
}

// Direct 13-Global-NoPE-layer witness matching Muse's exact attention geometry:
//   n_full_layers=13, n_heads=32, n_kv=2 (16:1 GQA), head_dim=128, qk_scale_factor=3.87, seq_len=2048.
// Compares off (TQ4), balanced (2/13 Global FP16 + 11/13 TQ4), and full-k=tq8 (13/13 K=TQ8, V=TQ4),
// with unsalted vs layer/head-salted FWHT-128 signs.
struct GlobalWitnessMetrics {
  double logit_rms_nats = 0.0;
  double logit_max_nats = 0.0;
  double out_mse = 0.0;
  double out_max_abs = 0.0;
  double out_cos = 0.0;
  double needle_hit_rate = 0.0;
  double needle_margin_mean = 0.0;
  size_t raw_bpt = 0;
  size_t aligned_bpt = 0;
};

void rmsnorm_unit_128(float* v) {
  double ss = 0.0;
  for (int32_t d = 0; d < 128; ++d) ss += static_cast<double>(v[d]) * static_cast<double>(v[d]);
  const float inv = static_cast<float>(1.0 / std::sqrt(ss / 128.0 + 1e-5));
  for (int32_t d = 0; d < 128; ++d) v[d] *= inv;
}

GlobalWitnessMetrics eval_global_13l_witness(int mode, bool use_salt) {
  // mode: 0=off (13 TQ4), 1=balanced (fi 0,2 FP16 + 11 TQ4), 2=full-k=tq8 (13 K=TQ8,V=TQ4)
  constexpr int32_t kFullLayers = 13;
  constexpr int32_t kHeads = 32;
  constexpr int32_t kKv = 2;
  constexpr int32_t kG = kHeads / kKv;
  constexpr int32_t kHd = 128;
  constexpr int32_t kSeq = 2048;
  constexpr float kQkScale = 3.87f;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHd));

  GlobalWitnessMetrics gm{};
  if (mode == 0) {
    gm.raw_bpt = 13u * 2u * kKv * tq_kv::kv_head_total_bytes(tq_kv::VellumKvQuantMode::TQ4, kHd);
    gm.aligned_bpt = 13u * 2u * MuseGlimmerEngine::compute_kv_row_bytes(kKv, kHd, tq_kv::VellumKvQuantMode::TQ4);
  } else if (mode == 1) {
    gm.raw_bpt = 2u * 2u * kKv * tq_kv::kv_head_total_bytes(tq_kv::VellumKvQuantMode::FP16, kHd) +
                 11u * 2u * kKv * tq_kv::kv_head_total_bytes(tq_kv::VellumKvQuantMode::TQ4, kHd);
    gm.aligned_bpt = 2u * 2u * MuseGlimmerEngine::compute_kv_row_bytes(kKv, kHd, tq_kv::VellumKvQuantMode::FP16) +
                     11u * 2u * MuseGlimmerEngine::compute_kv_row_bytes(kKv, kHd, tq_kv::VellumKvQuantMode::TQ4);
  } else {
    gm.raw_bpt = 13u * kKv *
                 (tq_kv::kv_head_total_bytes(tq_kv::VellumKvQuantMode::TQ8, kHd) +
                  tq_kv::kv_head_total_bytes(tq_kv::VellumKvQuantMode::TQ4, kHd));
    gm.aligned_bpt = 13u * (MuseGlimmerEngine::compute_kv_row_bytes(kKv, kHd, tq_kv::VellumKvQuantMode::TQ8) +
                            MuseGlimmerEngine::compute_kv_row_bytes(kKv, kHd, tq_kv::VellumKvQuantMode::TQ4));
  }

  DetRng rng(20261224ull);
  double logit_sq_sum = 0.0;
  int64_t logit_cnt = 0;
  double logit_max = 0.0;
  double out_sq_sum = 0.0;
  double out_max = 0.0;
  double out_dot = 0.0, out_na = 0.0, out_nb = 0.0;
  int64_t needle_hits = 0, needle_total = 0;
  double margin_sum = 0.0;

  std::vector<float> k_ref(static_cast<size_t>(kSeq) * kHd);
  std::vector<float> v_ref(static_cast<size_t>(kSeq) * kHd);
  std::vector<float> k_q(static_cast<size_t>(kSeq) * kHd);
  std::vector<float> v_q(static_cast<size_t>(kSeq) * kHd);
  std::vector<float> q_vec(static_cast<size_t>(kG) * kHd);
  std::vector<float> scores_ref(kSeq), scores_q(kSeq);
  std::vector<float> o_ref(kHd), o_q(kHd);

  for (int32_t fi = 0; fi < kFullLayers; ++fi) {
    const int32_t layer_idx = fi * 4 + 3;  // Muse 3:1 SWA:Global cadence (L3, L7, ..., L51).
    const bool is_f16 = (mode == 1 && (fi == 0 || fi == 2));
    const bool is_k_tq8 = (mode == 2);
    for (int32_t kvh = 0; kvh < kKv; ++kvh) {
      const uint32_t salt = use_salt ? tq_kv::fwht_kv_salt(layer_idx, kvh) : 0u;
      // Realistic NoPE keys with mild shared outlier channels + 1 sharp needle per KV head.
      const int32_t needle_pos = (137 + fi * 149 + kvh * 571) % (kSeq - 32) + 16;
      for (int32_t t = 0; t < kSeq; ++t) {
        float* kr = k_ref.data() + static_cast<size_t>(t) * kHd;
        float* vr = v_ref.data() + static_cast<size_t>(t) * kHd;
        for (int32_t d = 0; d < kHd; ++d) {
          kr[d] = rng.next_normal(1.0f);
          vr[d] = rng.next_normal(1.0f);
        }
        // Massive NoPE channel spikes (rope_theta == 0.0).
        kr[0] += 4.5f;
        kr[17] -= 3.8f;
        kr[64] += 3.2f;
        rmsnorm_unit_128(kr);
        // Roundtrip FP16 reference KV cache.
        float* kdst = k_q.data() + static_cast<size_t>(t) * kHd;
        float* vdst = v_q.data() + static_cast<size_t>(t) * kHd;
        for (int32_t d = 0; d < kHd; ++d) {
          kr[d] = quant::f16_to_f32(quant::f32_to_f16(kr[d]));
          vr[d] = quant::f16_to_f32(quant::f32_to_f16(vr[d]));
          kdst[d] = kr[d];
          vdst[d] = vr[d];
        }
        if (!is_f16) {
          uint8_t pk64[64];
          int8_t pk128[128];
          uint16_t sc = 0;
          if (is_k_tq8) {
            tq_kv::tq8_quantize_128_host(kdst, pk128, &sc, salt);
            tq_kv::tq8_dequantize_128_host(pk128, sc, kdst);
          } else {
            tq_kv::tq4_quantize_128_host(kdst, /*is_key=*/true, pk64, &sc, salt);
            tq_kv::tq4_dequantize_128_host(pk64, sc, kdst);
          }
          tq_kv::fwht128_host(kdst, /*inverse=*/true, salt);
          tq_kv::tq4_quantize_128_host(vdst, /*is_key=*/false, pk64, &sc, salt);
          tq_kv::tq4_dequantize_128_host(pk64, sc, vdst);
          tq_kv::fwht128_host(vdst, /*inverse=*/true, salt);
        }
      }

      // Build 16 query heads: head 0..3 aim sharply at needle_pos (margin test), rest are generic queries.
      for (int32_t gh = 0; gh < kG; ++gh) {
        float* q = q_vec.data() + static_cast<size_t>(gh) * kHd;
        if (gh < 4) {
          const float* kn = k_ref.data() + static_cast<size_t>(needle_pos) * kHd;
          for (int32_t d = 0; d < kHd; ++d) q[d] = kn[d] + rng.next_normal(0.18f);
        } else {
          for (int32_t d = 0; d < kHd; ++d) q[d] = rng.next_normal(1.0f);
        }
        rmsnorm_unit_128(q);
        for (int32_t d = 0; d < kHd; ++d) q[d] *= kQkScale;

        float mr = -1e30f, mq = -1e30f;
        int32_t best_r = 0, best_q = 0;
        float top2_q = -1e30f;
        for (int32_t t = 0; t < kSeq; ++t) {
          const float* kr = k_ref.data() + static_cast<size_t>(t) * kHd;
          const float* kqt = k_q.data() + static_cast<size_t>(t) * kHd;
          double dr = 0.0, dq = 0.0;
          for (int32_t d = 0; d < kHd; ++d) {
            dr += static_cast<double>(q[d]) * static_cast<double>(kr[d]);
            dq += static_cast<double>(q[d]) * static_cast<double>(kqt[d]);
          }
          const float sr = static_cast<float>(dr) * attn_scale;
          const float sq = static_cast<float>(dq) * attn_scale;
          scores_ref[static_cast<size_t>(t)] = sr;
          scores_q[static_cast<size_t>(t)] = sq;
          const double diff = static_cast<double>(sq) - static_cast<double>(sr);
          logit_sq_sum += diff * diff;
          logit_max = std::max(logit_max, std::fabs(diff));
          ++logit_cnt;
          if (sr > mr) { mr = sr; best_r = t; }
          if (sq > mq) { top2_q = mq; mq = sq; best_q = t; }
          else if (sq > top2_q) { top2_q = sq; }
        }
        if (gh < 4) {
          ++needle_total;
          if (best_q == best_r && best_q == needle_pos) ++needle_hits;
          margin_sum += static_cast<double>(mq - top2_q);
        }

        double lr = 0.0, lq = 0.0;
        std::fill(o_ref.begin(), o_ref.end(), 0.0f);
        std::fill(o_q.begin(), o_q.end(), 0.0f);
        for (int32_t t = 0; t < kSeq; ++t) {
          const float wr = std::exp(scores_ref[static_cast<size_t>(t)] - mr);
          const float wq = std::exp(scores_q[static_cast<size_t>(t)] - mq);
          lr += wr;
          lq += wq;
          const float* vr = v_ref.data() + static_cast<size_t>(t) * kHd;
          const float* vqt = v_q.data() + static_cast<size_t>(t) * kHd;
          for (int32_t d = 0; d < kHd; ++d) {
            o_ref[static_cast<size_t>(d)] += wr * vr[d];
            o_q[static_cast<size_t>(d)] += wq * vqt[d];
          }
        }
        const float ir = static_cast<float>(1.0 / lr);
        const float iq = static_cast<float>(1.0 / lq);
        for (int32_t d = 0; d < kHd; ++d) {
          const double xr = static_cast<double>(o_ref[static_cast<size_t>(d)] * ir);
          const double xq = static_cast<double>(o_q[static_cast<size_t>(d)] * iq);
          const double diff = xq - xr;
          out_sq_sum += diff * diff;
          out_max = std::max(out_max, std::fabs(diff));
          out_dot += xr * xq;
          out_na += xr * xr;
          out_nb += xq * xq;
        }
      }
    }
  }

  gm.logit_rms_nats = std::sqrt(logit_sq_sum / static_cast<double>(logit_cnt));
  gm.logit_max_nats = logit_max;
  gm.out_mse = out_sq_sum / static_cast<double>(kFullLayers * kHeads * kHd);
  gm.out_max_abs = out_max;
  gm.out_cos = out_dot / (std::sqrt(out_na) * std::sqrt(out_nb));
  gm.needle_hit_rate = (needle_total > 0) ? (100.0 * static_cast<double>(needle_hits) / static_cast<double>(needle_total)) : 0.0;
  gm.needle_margin_mean = (needle_total > 0) ? (margin_sum / static_cast<double>(needle_total)) : 0.0;
  return gm;
}

}  // namespace

int main() {
  test_parser();
  test_row_byte_budgets();
  test_kv_pool_accounting();

  // Direct 13-Global-NoPE-layer witness (32:2 GQA, hd=128, qk_scale=3.87, seq_len=2048).
  {
    const GlobalWitnessMetrics w_off_u = eval_global_13l_witness(0, false);
    const GlobalWitnessMetrics w_off_s = eval_global_13l_witness(0, true);
    const GlobalWitnessMetrics w_bal_u = eval_global_13l_witness(1, false);
    const GlobalWitnessMetrics w_bal_s = eval_global_13l_witness(1, true);
    const GlobalWitnessMetrics w_tq8_u = eval_global_13l_witness(2, false);
    const GlobalWitnessMetrics w_tq8_s = eval_global_13l_witness(2, true);
    auto pr = [](const char* label, const GlobalWitnessMetrics& m) {
      std::printf("[witness-13L] %-18s raw=%5zu aln=%5zu logit_rms=%.4f logit_max=%.4f "
                  "out_mse=%.3e out_max=%.4f cos=%.6f needle=%.1f%% margin=%.3f\n",
                  label, m.raw_bpt, m.aligned_bpt, m.logit_rms_nats, m.logit_max_nats,
                  m.out_mse, m.out_max_abs, m.out_cos, m.needle_hit_rate, m.needle_margin_mean);
    };
    pr("off (unsalted)", w_off_u);
    pr("off (salted)", w_off_s);
    pr("balanced (unsalt)", w_bal_u);
    pr("balanced (salted)", w_bal_s);
    pr("full-k=tq8 (uns)", w_tq8_u);
    pr("full-k=tq8 (salt)", w_tq8_s);
    CHECK_OK(w_tq8_s.logit_rms_nats < w_off_s.logit_rms_nats * 0.15, "full-k=tq8 cuts logit RMS >6.5x vs TQ4");
    CHECK_OK(w_tq8_s.logit_rms_nats < w_bal_s.logit_rms_nats * 0.15, "full-k=tq8 cuts logit RMS >6.5x vs balanced");
    CHECK_OK(w_tq8_s.out_mse < w_bal_s.out_mse, "full-k=tq8 lowers attn output MSE vs balanced");
    CHECK_OK(w_tq8_s.out_cos > w_bal_s.out_cos, "full-k=tq8 improves attn cosine vs balanced");
    CHECK_OK(w_tq8_s.needle_hit_rate >= w_off_s.needle_hit_rate, "full-k=tq8 needle recall >= TQ4");
    std::printf("[witness-13L] PASS\n");
  }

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

  const RunOut fp16_ref = run_config_isolated(arch, blob, tq_kv::VellumKvQuantMode::FP16, "off", true, hsaco_env, "fp16");
  const RunOut fp16_noop = run_config_isolated(arch, blob, tq_kv::VellumKvQuantMode::FP16, "balanced,full-k=tq8", true, hsaco_env, "fp16-noop");
  const RunOut tq4_def = run_config_isolated(arch, blob, tq_kv::VellumKvQuantMode::TQ4, "", true, hsaco_env, "tq4-def");
  const RunOut tq4_off = run_config_isolated(arch, blob, tq_kv::VellumKvQuantMode::TQ4, "off", true, hsaco_env, "tq4-off");
  const RunOut tq4_unsalt = run_config_isolated(arch, blob, tq_kv::VellumKvQuantMode::TQ4, "off", false, hsaco_env, "tq4-unsalt");
  const RunOut swa_f16 = run_config_isolated(arch, blob, tq_kv::VellumKvQuantMode::TQ4, "swa-f16", true, hsaco_env, "swa-f16");
  const RunOut balanced = run_config_isolated(arch, blob, tq_kv::VellumKvQuantMode::TQ4, "balanced", true, hsaco_env, "balanced");
  const RunOut tq8_salt = run_config_isolated(arch, blob, tq_kv::VellumKvQuantMode::TQ4, "full-k=tq8", true, hsaco_env, "tq8-salt");
  const RunOut tq8_unsalt = run_config_isolated(arch, blob, tq_kv::VellumKvQuantMode::TQ4, "full-k=tq8", false, hsaco_env, "tq8-unsalt");
  const RunOut swa_f16_tq8 = run_config_isolated(arch, blob, tq_kv::VellumKvQuantMode::TQ4, "swa-f16,full-k=tq8", true, hsaco_env, "swa-f16-tq8");
  const RunOut tq8_all_f16 = run_config_isolated(arch, blob, tq_kv::VellumKvQuantMode::TQ4, "full-k=tq8,full:all", true, hsaco_env, "tq8-all-f16");

  // Off is bit-identical to default; balanced+full-k=tq8 on FP16 base is a clean no-op.
  CHECK_OK(max_abs_diff(tq4_def.logits, tq4_off.logits) == 0.0f, "tq4_def == tq4_off logits");
  CHECK_OK(max_abs_diff(tq4_def.tree_logits, tq4_off.tree_logits) == 0.0f, "tq4_def == tq4_off tree");
  CHECK_OK(fp16_noop.summary == "off" && !fp16_noop.mixed && fp16_noop.n_hi == 0 && !fp16_noop.full_k_tq8, "fp16 noop summary");
  CHECK_OK(max_abs_diff(fp16_ref.logits, fp16_noop.logits) == 0.0f, "fp16 noop logits");

  // Structural checks on balanced, full-k=tq8, swa-f16,full-k=tq8, full-k=tq8,full:all.
  CHECK_OK(balanced.summary == "balanced" && !balanced.swa_tq4 && balanced.mixed && !balanced.full_k_tq8, "balanced summary");
  CHECK_OK(balanced.n_lo == 1 && balanced.n_hi == 1 && !balanced.l3_tq4 && balanced.l7_tq4, "balanced layers");
  CHECK_OK(swa_f16.summary == "swa-f16" && !swa_f16.swa_tq4 && swa_f16.mixed && swa_f16.n_lo == 2 && swa_f16.n_hi == 0, "swa-f16");
  CHECK_OK(tq8_salt.summary == "full-k=tq8" && tq8_salt.swa_tq4 && tq8_salt.full_k_tq8 && tq8_salt.mixed, "tq8 summary");
  CHECK_OK(tq8_salt.n_lo == 2 && tq8_salt.n_hi == 0 && tq8_salt.l3_tq4 && tq8_salt.l7_tq4 && tq8_salt.l3_k_tq8 && tq8_salt.l7_k_tq8, "tq8 layers");
  CHECK_OK(swa_f16_tq8.summary == "swa-f16,full-k=tq8" && !swa_f16_tq8.swa_tq4 && swa_f16_tq8.full_k_tq8 && swa_f16_tq8.mixed, "swa_f16_tq8 summary");
  CHECK_OK(tq8_all_f16.n_lo == 0 && tq8_all_f16.n_hi == 2 && !tq8_all_f16.full_k_tq8, "full-k=tq8,full:all collapses");

  // Salted vs unsalted signs must genuinely differ on quantized modes (proves salt is wired end-to-end).
  CHECK_OK(max_abs_diff(tq4_off.logits, tq4_unsalt.logits) > 0.0f, "tq4 salt wired");
  CHECK_OK(max_abs_diff(tq8_salt.logits, tq8_unsalt.logits) > 0.0f, "tq8 salt wired");

  // Memory strictly between pure TQ4 and pure FP16.
  // A word's bytes are; the room for 128 words comes in whole blocks, 2 MB on CUDA, where all of them can be the same.
  for (const auto* r : {&tq8_salt, &balanced}) {
    CHECK_OK(r->full_bpt > tq4_off.full_bpt && r->full_bpt < fp16_ref.full_bpt, "bytes a word between tq4 and fp16");
    CHECK_OK(r->kv_bytes_128 >= tq4_off.kv_bytes_128 && r->kv_bytes_128 <= fp16_ref.kv_bytes_128, "room between tq4 and fp16");
  }

  auto pr_e2e = [&](const char* label, const RunOut& r) {
    std::printf("[e2e-8L] %-18s sum=%-18s kv@128=%6zu full_bpt=%4zu mse=%.3e max=%.4f cos=%.6f tree_mse=%.3e\n",
                label, r.summary.c_str(), r.kv_bytes_128, r.full_bpt,
                mse(r.logits, fp16_ref.logits), max_abs_diff(r.logits, fp16_ref.logits),
                cosine_sim(r.logits, fp16_ref.logits), mse(r.tree_logits, fp16_ref.tree_logits));
  };
  pr_e2e("off (unsalted)", tq4_unsalt);
  pr_e2e("off (salted)", tq4_off);
  pr_e2e("swa-f16 (salted)", swa_f16);
  pr_e2e("balanced (salted)", balanced);
  pr_e2e("full-k=tq8 (uns)", tq8_unsalt);
  pr_e2e("full-k=tq8 (salt)", tq8_salt);
  pr_e2e("swa-f16,full-k=tq8", swa_f16_tq8);
  pr_e2e("fp16 ref", fp16_ref);

  CHECK_OK(mse(balanced.logits, fp16_ref.logits) < mse(tq4_off.logits, fp16_ref.logits), "balanced decode MSE < tq4");
  CHECK_OK(mse(balanced.tree_logits, fp16_ref.tree_logits) < mse(tq4_off.tree_logits, fp16_ref.tree_logits), "balanced tree MSE < tq4");
  // Apples-to-apples on the 8L model (where SWA=6/8 layers): isolate the 2 Global NoPE layers with swa-f16.
  CHECK_OK(mse(swa_f16_tq8.logits, fp16_ref.logits) < mse(swa_f16.logits, fp16_ref.logits), "swa-f16,full-k=tq8 decode MSE < swa-f16");
  CHECK_OK(mse(swa_f16_tq8.tree_logits, fp16_ref.tree_logits) < mse(swa_f16.tree_logits, fp16_ref.tree_logits), "swa-f16,full-k=tq8 tree MSE < swa-f16");
  std::printf("[muse_blendq_test] PASS\n");
  return 0;
}
