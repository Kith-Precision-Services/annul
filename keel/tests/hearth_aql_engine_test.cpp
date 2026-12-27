// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Host ASan+UBSan end-to-end test for HearthAqlEngine:
//   - Multi-shard synthetic gpt-oss model load
//   - Prefill + ragged decode/verify + rollback parity across FP16, TQ8, and TQ4
//   - Huge shared Global KV pool page accounting & scope fencing.

#include "kps/keel/hearth_aql_engine.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace kps::keel;

struct MiniGguf {
  std::vector<uint8_t> out;
  void u32(uint32_t v) { size_t p = out.size(); out.resize(p + 4); std::memcpy(out.data() + p, &v, 4); }
  void u64(uint64_t v) { size_t p = out.size(); out.resize(p + 8); std::memcpy(out.data() + p, &v, 8); }
  void f32(float v) { size_t p = out.size(); out.resize(p + 4); std::memcpy(out.data() + p, &v, 4); }
  void str(std::string_view s) { u64(s.size()); out.insert(out.end(), s.begin(), s.end()); }
  void kv_str(std::string_view k, std::string_view v) { str(k); u32(8); str(v); }
  void kv_u32(std::string_view k, uint32_t v) { str(k); u32(4); u32(v); }
  void kv_f32(std::string_view k, float v) { str(k); u32(6); f32(v); }
  void align32() { while (out.size() % 32) out.push_back(0); }
};

struct TSpec {
  std::string name;
  uint32_t raw_type;
  std::vector<uint64_t> ne;
  std::vector<uint8_t> payload;
};

std::vector<uint8_t> make_q8_matrix(size_t rows, size_t cols, float scale, int8_t seed) {
  const size_t nb = cols / 32u;
  std::vector<uint8_t> buf(rows * nb * 34u, 0u);
  const uint16_t f16s = quant::f32_to_f16(scale);
  for (size_t r = 0; r < rows; ++r) {
    for (size_t b = 0; b < nb; ++b) {
      uint8_t* p = buf.data() + (r * nb + b) * 34u;
      std::memcpy(p, &f16s, 2);
      for (size_t j = 0; j < 32u; ++j) {
        p[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(((r * 13 + b * 7 + j * 3 + seed) % 19) - 9));
      }
    }
  }
  return buf;
}

std::vector<uint8_t> make_mxfp4_exps(size_t experts, size_t rows, size_t cols) {
  const size_t nb = cols / 32u;
  std::vector<uint8_t> buf(experts * rows * nb * 17u, 0u);
  for (size_t e = 0; e < experts; ++e) {
    for (size_t r = 0; r < rows; ++r) {
      for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = buf.data() + ((e * rows + r) * nb + b) * 17u;
        p[0] = 123u;  // modest scale
        for (size_t j = 0; j < 16u; ++j) {
          const uint8_t lo = static_cast<uint8_t>((e + r + j) & 0x0fu);
          const uint8_t hi = static_cast<uint8_t>((e * 3 + r + j + 5) & 0x0fu);
          p[1 + j] = static_cast<uint8_t>(lo | (hi << 4u));
        }
      }
    }
  }
  return buf;
}

std::vector<uint8_t> make_f32_vec(size_t n, float val) {
  std::vector<uint8_t> buf(n * 4u);
  for (size_t i = 0; i < n; ++i) {
    float v = val + 0.001f * static_cast<float>(i % 17);
    std::memcpy(buf.data() + i * 4u, &v, 4);
  }
  return buf;
}

std::vector<uint8_t> emit_gguf(
    const std::vector<std::pair<std::string, uint32_t>>& u32s,
    const std::vector<std::pair<std::string, float>>& f32s,
    const std::vector<std::pair<std::string, std::string>>& strs,
    const std::vector<TSpec>& tensors) {
  MiniGguf g;
  g.out.insert(g.out.end(), {'G', 'G', 'U', 'F'});
  g.u32(3);
  g.u64(tensors.size());
  g.u64(u32s.size() + f32s.size() + strs.size());
  for (const auto& [k, v] : strs) g.kv_str(k, v);
  for (const auto& [k, v] : u32s) g.kv_u32(k, v);
  for (const auto& [k, v] : f32s) g.kv_f32(k, v);

  uint64_t off = 0;
  for (const auto& t : tensors) {
    g.str(t.name);
    g.u32(static_cast<uint32_t>(t.ne.size()));
    for (uint64_t d : t.ne) g.u64(d);
    g.u32(t.raw_type);
    g.u64(off);
    off += ((t.payload.size() + 31u) / 32u) * 32u;
  }
  g.align32();
  const size_t base = g.out.size();
  g.out.resize(base + static_cast<size_t>(off), 0u);
  uint64_t cur = 0;
  for (const auto& t : tensors) {
    std::memcpy(g.out.data() + base + cur, t.payload.data(), t.payload.size());
    cur += ((t.payload.size() + 31u) / 32u) * 32u;
  }
  return g.out;
}

void build_synthetic_shards(std::vector<uint8_t>& s0, std::vector<uint8_t>& s1) {
  constexpr uint32_t kL = 2, kD = 64, kI = 64, kE = 4, kH = 4, kKV = 2, kHd = 64, kV = 32;
  constexpr uint32_t kQ = kH * kHd, kK = kKV * kHd;

  std::vector<TSpec> t0;
  for (uint32_t l = 0; l < kL; ++l) {
    std::string p = "blk." + std::to_string(l) + ".";
    t0.push_back({p + "ffn_gate_exps.weight", 39, {kD, kI, kE}, make_mxfp4_exps(kE, kI, kD)});
    t0.push_back({p + "ffn_up_exps.weight", 39, {kD, kI, kE}, make_mxfp4_exps(kE, kI, kD)});
    t0.push_back({p + "ffn_down_exps.weight", 39, {kI, kD, kE}, make_mxfp4_exps(kE, kD, kI)});
  }
  s0 = emit_gguf(
      {{"gpt-oss.block_count", kL}, {"gpt-oss.embedding_length", kD},
       {"gpt-oss.expert_feed_forward_length", kI}, {"gpt-oss.expert_count", kE},
       {"gpt-oss.expert_used_count", 2}, {"gpt-oss.attention.head_count", kH},
       {"gpt-oss.attention.head_count_kv", kKV}, {"gpt-oss.attention.key_length", kHd},
       {"gpt-oss.context_length", 131072}, {"gpt-oss.attention.sliding_window", 128},
       {"gpt-oss.rope.scaling.original_context_length", 4096},
       {"split.no", 0}, {"split.count", 2}},
      {{"gpt-oss.attention.layer_norm_rms_epsilon", 1e-5f},
       {"gpt-oss.rope.freq_base", 150000.0f},
       {"gpt-oss.rope.scaling.factor", 32.0f},
       {"gpt-oss.rope.scaling.yarn_beta_fast", 32.0f},
       {"gpt-oss.rope.scaling.yarn_beta_slow", 1.0f}},
      {{"general.architecture", "gpt-oss"}},
      t0);

  std::vector<TSpec> t1;
  t1.push_back({"token_embd.weight", 8, {kD, kV}, make_q8_matrix(kV, kD, 0.05f, 1)});
  t1.push_back({"output_norm.weight", 0, {kD}, make_f32_vec(kD, 1.0f)});
  t1.push_back({"output.weight", 8, {kD, kV}, make_q8_matrix(kV, kD, 0.04f, 7)});
  for (uint32_t l = 0; l < kL; ++l) {
    std::string p = "blk." + std::to_string(l) + ".";
    t1.push_back({p + "attn_norm.weight", 0, {kD}, make_f32_vec(kD, 1.0f)});
    t1.push_back({p + "attn_q.weight", 8, {kD, kQ}, make_q8_matrix(kQ, kD, 0.02f, 2)});
    t1.push_back({p + "attn_q.bias", 0, {kQ}, make_f32_vec(kQ, 0.01f)});
    t1.push_back({p + "attn_k.weight", 8, {kD, kK}, make_q8_matrix(kK, kD, 0.02f, 3)});
    t1.push_back({p + "attn_k.bias", 0, {kK}, make_f32_vec(kK, 0.01f)});
    t1.push_back({p + "attn_v.weight", 8, {kD, kK}, make_q8_matrix(kK, kD, 0.02f, 4)});
    t1.push_back({p + "attn_v.bias", 0, {kK}, make_f32_vec(kK, 0.01f)});
    t1.push_back({p + "attn_sinks.weight", 0, {kH}, make_f32_vec(kH, 0.5f)});
    t1.push_back({p + "attn_output.weight", 8, {kQ, kD}, make_q8_matrix(kD, kQ, 0.02f, 5)});
    t1.push_back({p + "attn_output.bias", 0, {kD}, make_f32_vec(kD, 0.0f)});
    t1.push_back({p + "post_attention_norm.weight", 0, {kD}, make_f32_vec(kD, 1.0f)});
    t1.push_back({p + "ffn_gate_inp.weight", 0, {kD, kE}, make_f32_vec(kD * kE, 0.02f)});
    t1.push_back({p + "ffn_gate_inp.bias", 0, {kE}, make_f32_vec(kE, 0.0f)});
    t1.push_back({p + "ffn_gate_exps.bias", 0, {kI, kE}, make_f32_vec(kI * kE, 0.0f)});
    t1.push_back({p + "ffn_up_exps.bias", 0, {kI, kE}, make_f32_vec(kI * kE, 0.0f)});
    t1.push_back({p + "ffn_down_exps.bias", 0, {kD, kE}, make_f32_vec(kD * kE, 0.0f)});
  }
  s1 = emit_gguf({{"split.no", 1}, {"split.count", 2}}, {}, {}, t1);
}

std::vector<float> run_mode(
    const std::vector<uint8_t>& s0,
    const std::vector<uint8_t>& s1,
    tq_kv::VellumKvQuantMode qmode) {
  HearthAqlEngine eng;
  HearthInitOptions opts{};
  opts.max_slots = 4;
  opts.max_ctx_per_slot = 512;
  opts.total_global_kv_tokens = 1024;
  opts.global_kv_quant = qmode;
  std::string err;
  assert(eng.init(opts, err));
  assert(eng.load_model_from_memory({s0, s1}, err));

  assert(eng.alloc_slot(0, 512, 1001, err));
  assert(eng.alloc_slot(1, 512, 1002, err));

  // Slot 2 is not allocated: preparing it must undo the first sibling's
  // speculative page reservation without exposing any partially bound frame.
  {
    HearthMixedFrame rejected{};
    std::array<int32_t, 1> tok{1};
    rejected.decode_owners = 2;
    rejected.decode[0] = {0, 0, 1, tok, false};
    rejected.decode[1] = {2, 0, 1, tok, false};
    HearthForwardOutput ignored{};
    assert(!eng.forward_mixed_frame(rejected, ignored, err));
    assert(err.find("unallocated slot") != std::string::npos);
    assert(eng.kv_pool_stats().active_pages == 0);
    assert(eng.slot_state(0).kv_pages_resident == 0);
    err.clear();
  }

  // Prefill 4 tokens on slot 0.
  std::array<int32_t, 4> prompt{1, 5, 11, 19};
  HearthMixedFrame pf{};
  pf.prefill_owners = 1;
  pf.prefill[0] = {0, 0, 4, prompt, true};
  HearthForwardOutput out{};
  assert(eng.forward_mixed_frame(pf, out, err));
  assert(out.logits.size() == 32u);
  for (float v : out.logits) assert(std::isfinite(v));

  // Ragged decode/verify: slot 0 verifies 3 tokens, slot 1 decodes 1 token in the SAME frame!
  std::array<int32_t, 3> ver0{7, 9, 13};
  std::array<int32_t, 1> dec1{2};
  HearthMixedFrame df{};
  df.decode_owners = 2;
  df.decode[0] = {0, 4, 3, ver0, true};
  df.decode[1] = {1, 0, 1, dec1, true};
  assert(eng.forward_mixed_frame(df, out, err));
  assert(out.logits.size() == 4u * 32u);
  std::vector<float> row0(out.logits.begin(), out.logits.begin() + 32);

  // Rollback slot 0 from 7 back to 5 and verify page accounting stays consistent.
  assert(eng.rollback_slot(0, 5, err));
  assert(eng.slot_state(0).seq_len == 5);
  const auto st = eng.kv_pool_stats();
  assert(st.active_pages == 2);  // 1 page for slot 0 + 1 page for slot 1

  eng.free_slot(0);
  eng.free_slot(1);
  assert(eng.kv_pool_stats().active_pages == 0);
  return row0;
}

}  // namespace

int main() {
  std::vector<uint8_t> s0, s1;
  build_synthetic_shards(s0, s1);

  const auto fp16 = run_mode(s0, s1, tq_kv::VellumKvQuantMode::FP16);
  const auto tq8 = run_mode(s0, s1, tq_kv::VellumKvQuantMode::TQ8);
  const auto tq4 = run_mode(s0, s1, tq_kv::VellumKvQuantMode::TQ4);

  auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
    return md;
  };
  const float d8 = max_diff(fp16, tq8);
  const float d4 = max_diff(fp16, tq4);
  assert(d8 < 0.05f);
  assert(d4 < 0.25f);

  // Verify load-time GGUF LoRA merge (F16 rank-4 adapter with alpha=8.0, stacked + scale=0 skip).
  {
    constexpr uint64_t kD = 64, kQ = 256, kR = 4;
    auto make_f16_mat = [](size_t count, float val) {
      std::vector<uint8_t> out(count * 2u);
      const uint16_t h = quant::f32_to_f16(val);
      for (size_t i = 0; i < count; ++i) quant::store_le16(out.data() + i * 2u, h);
      return out;
    };
    std::vector<TSpec> lt;
    lt.push_back({"blk.0.attn_q.weight.lora_a", 1, {kD, kR}, make_f16_mat(kD * kR, 0.25f)});
    lt.push_back({"blk.0.attn_q.weight.lora_b", 1, {kR, kQ}, make_f16_mat(kR * kQ, 0.50f)});
    const auto lora_buf = emit_gguf({}, {{"adapter.lora.alpha", 8.0f}}, {}, lt);

    // Zero-scale adapter must be a bit-exact no-op vs base FP16 run.
    {
      HearthAqlEngine eng;
      HearthInitOptions opts{};
      opts.max_slots = 4;
      opts.max_ctx_per_slot = 512;
      opts.total_global_kv_tokens = 1024;
      opts.global_kv_quant = tq_kv::VellumKvQuantMode::FP16;
      std::string err;
      assert(eng.init(opts, err));
      assert(eng.load_model_from_memory({s0, s1}, err, {{lora_buf, 0.0f}}));
      assert(eng.alloc_slot(0, 512, 2001, err));
      assert(eng.alloc_slot(1, 512, 2002, err));
      std::array<int32_t, 4> prompt{1, 5, 11, 19};
      HearthMixedFrame pf{};
      pf.prefill_owners = 1;
      pf.prefill[0] = {0, 0, 4, prompt, true};
      HearthForwardOutput out{};
      assert(eng.forward_mixed_frame(pf, out, err));
      std::array<int32_t, 3> ver0{7, 9, 13};
      std::array<int32_t, 1> dec1{2};
      HearthMixedFrame df{};
      df.decode_owners = 2;
      df.decode[0] = {0, 4, 3, ver0, true};
      df.decode[1] = {1, 0, 1, dec1, true};
      assert(eng.forward_mixed_frame(df, out, err));
      std::vector<float> zero_row(out.logits.begin(), out.logits.begin() + 32);
      assert(max_diff(fp16, zero_row) < 1e-6f);
    }

    // Active stacked LoRA (scale=1.0 + scale=0.5) must shift weights & produce finite, distinct logits.
    {
      HearthAqlEngine eng;
      HearthInitOptions opts{};
      opts.max_slots = 4;
      opts.max_ctx_per_slot = 512;
      opts.total_global_kv_tokens = 1024;
      opts.global_kv_quant = tq_kv::VellumKvQuantMode::FP16;
      std::string err;
      assert(eng.init(opts, err));
      assert(eng.load_model_from_memory({s0, s1}, err, {{lora_buf, 1.0f}, {lora_buf, 0.5f}}));
      assert(eng.alloc_slot(0, 512, 3001, err));
      std::array<int32_t, 4> prompt{1, 5, 11, 19};
      HearthMixedFrame pf{};
      pf.prefill_owners = 1;
      pf.prefill[0] = {0, 0, 4, prompt, true};
      HearthForwardOutput out{};
      assert(eng.forward_mixed_frame(pf, out, err));
      for (float v : out.logits) assert(std::isfinite(v));
      std::vector<float> lora_row(out.logits.begin(), out.logits.begin() + 32);
      assert(max_diff(fp16, lora_row) > 1e-3f);
    }

    // Exact numeric check of F32->BF16 merge: alpha=8, rank=4, scale=1.5 => eff_scale=3.0;
    // delta = 3.0 * sum_{j=0..3} (0.5 * 0.25) = 3.0 * 0.5 = 1.5 added to base 0.25 => 1.75.
    {
      const auto lset = HearthLoraSet::from_memory({{lora_buf, 1.5f}});
      const auto* contribs = lset.find("blk.0.attn_q.weight");
      assert(contribs != nullptr && contribs->size() == 1);
      std::vector<float> base_f32(kD * kQ, 0.25f);
      GgufTensorView base_tv{};
      base_tv.name = "blk.0.attn_q.weight";
      base_tv.format = VellumQuantFormat::F32;
      base_tv.n_dims = 2;
      base_tv.ne = {kD, kQ, 1, 1};
      base_tv.n_bytes = base_f32.size() * sizeof(float);
      base_tv.data = reinterpret_cast<const uint8_t*>(base_f32.data());
      std::vector<uint16_t> out_bf16(kD * kQ, 0u);
      HearthLoraSet::merge_into_f32_to_bf16(base_tv, *contribs, out_bf16.data());
      assert(std::fabs(quant::bf16_to_f32(out_bf16[0]) - 1.75f) < 1e-4f);
      assert(std::fabs(quant::bf16_to_f32(out_bf16.back()) - 1.75f) < 1e-4f);
    }
  }

  // Verify SWA ring-wrap rollback guard (prevents stale SWA ring reads on short-prefix reuse).
  {
    HearthAqlEngine eng;
    HearthInitOptions opts{};
    opts.max_slots = 2;
    opts.max_ctx_per_slot = 4096;
    opts.total_global_kv_tokens = 4096;
    opts.global_kv_quant = tq_kv::VellumKvQuantMode::FP16;
    std::string err;
    assert(eng.init(opts, err));
    assert(eng.load_model_from_memory({s0, s1}, err));
    assert(eng.alloc_slot(0, 4096, 4001, err));

    const auto whole = [](int32_t written, int32_t keep) {
      RingRows r{};
      r.wrote(written, kHearthDefaultSwaRingTokens);
      return r.whole_at(keep, 128);
    };
    assert(whole(2304, 64) && !whole(2305, 64));
    assert(whole(2588, 2500) && !whole(2588, 64) && whole(2588, 0));

    // Simulate a wrapped slot past swa_ring (2304) and confirm rollback to 64 is refused,
    // while rollback near the tip (2500) and full wipe (0) succeed cleanly.
    assert(eng.commit_slot(0, 2588, err));
    err.clear();
    assert(!eng.rollback_slot(0, 64, err));
    assert(err.find("SWA ring overwritten") != std::string::npos);
    assert(eng.slot_state(0).seq_len == 2588);
    assert(eng.rollback_slot(0, 2500, err));
    assert(eng.slot_state(0).seq_len == 2500);
    assert(eng.rollback_slot(0, 0, err));
    assert(eng.slot_state(0).seq_len == 0);
  }

  // A page that once wrapped its ring, was cut back and ended short is still a wrapped page. Whatever the guard
  // lets through must read like a page nobody wrote before, bit for bit; and what is whole must not be refused.
  {
    constexpr int32_t kRing = 192, kWindow = 128, kChunk = 64;
    std::string err;
    HearthForwardOutput out{};
    const auto text = [](int32_t n, int32_t salt) {
      std::vector<int32_t> t(static_cast<size_t>(n));
      for (int32_t i = 0; i < n; ++i) t[static_cast<size_t>(i)] = (i * 7 + i / 5 * salt + salt) % 32;
      return t;
    };
    const auto open_engine = [&](HearthAqlEngine& eng) {
      HearthInitOptions opts{};
      opts.max_slots = 1;
      opts.max_ctx_per_slot = 512;
      opts.total_global_kv_tokens = 1024;
      opts.global_kv_quant = tq_kv::VellumKvQuantMode::FP16;
      opts.swa_ring_tokens = kRing;
      assert(eng.init(opts, err));
      assert(eng.load_model_from_memory({s0, s1}, err));
      assert(eng.arch().swa_ring == kRing && eng.arch().sliding_window == kWindow);
      assert(eng.alloc_slot(0, 512, 6001, err));
    };
    const auto read = [&](HearthAqlEngine& eng, int32_t from, std::span<const int32_t> toks) {
      const int32_t n = static_cast<int32_t>(toks.size());
      for (int32_t at = 0; at < n; at += kChunk) {
        const int32_t rows = std::min(kChunk, n - at);
        HearthMixedFrame pf{};
        pf.prefill_owners = 1;
        pf.prefill[0] = {0, from + at, rows, toks.subspan(static_cast<size_t>(at), static_cast<size_t>(rows)),
                         at + rows == n};
        assert(eng.forward_mixed_frame(pf, out, err));
        assert(eng.commit_slot(0, from + at + rows, err));
      }
      return std::vector<float>(out.logits.begin(), out.logits.end());
    };
    // Grows the page to `grown`, by reading or by a draft the model then rejects, cuts it to `cut`, ends at `ended`.
    const auto use_page = [&](HearthAqlEngine& eng, int32_t grown, int32_t cut, int32_t ended, bool by_draft) {
      const auto first = text(grown, 3), second = text(ended, 11);
      if (by_draft) {
        read(eng, 0, std::span(first).first(static_cast<size_t>(cut)));
        HearthMixedFrame df{};
        df.decode_owners = 1;
        df.decode[0] = {0, cut, grown - cut, std::span(first).subspan(static_cast<size_t>(cut)), true};
        assert(eng.forward_mixed_frame(df, out, err));
      } else {
        read(eng, 0, first);
      }
      assert(eng.rollback_slot(0, cut, err));
      if (ended > cut) read(eng, cut, std::span(second).subspan(static_cast<size_t>(cut)));
    };
    struct Page { int32_t grown, cut, ended, keep; bool by_draft, whole; };
    const Page pages[] = {
        {250, 188, 190, 20, false, false},   // wrapped by a long text; the kept header is gone
        {250, 188, 190, 185, false, false},  // one row of its window is gone
        {250, 188, 190, 186, false, true},   // its window starts right after the last lost row
        {204, 180, 181, 20, true, false},    // wrapped only by draft rows that were thrown away
        {192, 150, 160, 20, false, true},    // filled to the brim, nothing lost
        {250, 188, 0, 0, false, true},       // emptied: nothing old is read again
    };
    const auto tail = text(24, 5);
    for (const auto& pg : pages) {
      HearthAqlEngine eng, clean;
      open_engine(eng);
      open_engine(clean);
      use_page(eng, pg.grown, pg.cut, pg.ended, pg.by_draft);
      const bool kept = eng.rollback_slot(0, pg.keep, err);
      if (kept) {
        auto whole = text(std::max(pg.grown, 1), 3);
        const auto second = text(std::max(pg.ended, 1), 11);
        for (int32_t i = pg.cut; i < pg.ended; ++i) whole[static_cast<size_t>(i)] = second[static_cast<size_t>(i)];
        if (pg.keep > 0) read(clean, 0, std::span(whole).first(static_cast<size_t>(pg.keep)));
        const float off = max_diff(read(clean, pg.keep, tail), read(eng, pg.keep, tail));
        if (off != 0.0f) {
          std::fprintf(stderr, "page grown to %d, cut to %d, ended at %d, kept %d: reads %g away from a clean one\n",
                       pg.grown, pg.cut, pg.ended, pg.keep, static_cast<double>(off));
        }
        assert(off == 0.0f);
      }
      assert(kept == pg.whole);
    }
  }

  // Verify Hearth v9 / Airy v3 gated loop-sidecar:
  //   1) Zero-init identity (query=0, gain=0, forget=0, down!=0) must match bare pass-1 bit-for-bit at @2 & @3!
  //   2) Non-zero controllers (query/gain/forget != 0) must shift logits cleanly with per-pass KV partitioning.
  {
    constexpr uint64_t kD = 64, kR = 8;
    auto make_loop_sidecar = [&](bool zero_init) -> std::vector<uint8_t> {
      auto f32_bytes = [](size_t count, float val) {
        std::vector<uint8_t> out(count * sizeof(float));
        for (size_t i = 0; i < count; ++i) {
          const float v = val * (1.0f + 0.01f * static_cast<float>(i % 7u));
          std::memcpy(out.data() + i * sizeof(float), &v, sizeof(float));
        }
        return out;
      };
      static constexpr std::array<const char*, 4> kSites{"q", "k", "v", "ffn"};
      std::vector<TSpec> lt;
      // Loop layers [0, 2) on the 2-layer synthetic model (covers both SWA layer 0 and Global layer 1!).
      for (int il = 0; il < 2; ++il) {
        const std::string pfx = "blk." + std::to_string(il) + ".";
        lt.push_back({pfx + "loop_msg_query.weight", 0, {kD, 4},
                      f32_bytes(4 * kD, zero_init ? 0.0f : 0.15f)});
        for (const char* s : kSites) {
          const std::string sp = pfx + "loop_" + s + "_ctrl_";
          lt.push_back({sp + "down.weight", 0, {2 * kD, kR}, f32_bytes(kR * 2 * kD, 0.08f)});
          lt.push_back({sp + "gain.weight", 0, {kR, kD},
                        f32_bytes(kD * kR, zero_init ? 0.0f : 0.12f)});
          lt.push_back({sp + "forget.weight", 0, {kR, kD},
                        f32_bytes(kD * kR, zero_init ? 0.0f : 0.06f)});
        }
      }
      return emit_gguf(
          {{"gpt-oss.loop.start", 0u}, {"gpt-oss.loop.end", 2u},
           {"gpt-oss.loop.count", 3u}, {"gpt-oss.loop.gate_rank", static_cast<uint32_t>(kR)}},
          {},
          {{"general.architecture", "gpt-oss"}, {"general.type", "loop"}},
          lt);
    };

    auto run_loop = [&](const std::vector<uint8_t>& sc_bytes, int32_t passes) -> std::vector<float> {
      HearthAqlEngine eng;
      HearthInitOptions opts{};
      opts.max_slots = 4;
      opts.max_ctx_per_slot = 512;
      opts.total_global_kv_tokens = 1024;
      opts.global_kv_quant = tq_kv::VellumKvQuantMode::FP16;
      opts.loop_passes = passes;
      std::string err;
      assert(eng.init(opts, err));
      assert(eng.load_model_from_memory({s0, s1}, err, {}, &sc_bytes));
      assert(eng.alloc_slot(0, 512, 5001, err));
      assert(eng.alloc_slot(1, 512, 5002, err));
      std::array<int32_t, 4> prompt{1, 5, 11, 19};
      HearthMixedFrame pf{};
      pf.prefill_owners = 1;
      pf.prefill[0] = {0, 0, 4, prompt, true};
      HearthForwardOutput out{};
      assert(eng.forward_mixed_frame(pf, out, err));
      std::array<int32_t, 3> ver0{7, 9, 13};
      std::array<int32_t, 1> dec1{2};
      HearthMixedFrame df{};
      df.decode_owners = 2;
      df.decode[0] = {0, 4, 3, ver0, true};
      df.decode[1] = {1, 0, 1, dec1, true};
      assert(eng.forward_mixed_frame(df, out, err));
      for (float v : out.logits) assert(std::isfinite(v));
      assert(static_cast<int32_t>(out.argmax_ids.size()) == df.total_logit_rows());
      const int32_t V = eng.arch().vocab_size;
      for (int32_t r = 0; r < df.total_logit_rows(); ++r) {
        const float* row = out.logits.data() + static_cast<size_t>(r) * static_cast<size_t>(V);
        int32_t ref_i = 0;
        float ref_v = row[0];
        for (int32_t v = 1; v < V; ++v) {
          if (row[v] > ref_v) { ref_v = row[v]; ref_i = v; }
        }
        assert(out.argmax_ids[static_cast<size_t>(r)] == ref_i);
      }
      return std::vector<float>(out.logits.begin(), out.logits.begin() + 32);
    };

    const auto zero_sc = make_loop_sidecar(/*zero_init=*/true);
    const auto active_sc = make_loop_sidecar(/*zero_init=*/false);

    const auto z_p2 = run_loop(zero_sc, 2);
    const auto z_p3 = run_loop(zero_sc, 3);
    assert(max_diff(fp16, z_p2) < 1e-6f);
    assert(max_diff(fp16, z_p3) < 1e-6f);

    const auto act_p1 = run_loop(active_sc, 1);
    const auto act_p3 = run_loop(active_sc, 3);
    assert(max_diff(fp16, act_p1) < 1e-6f);
    assert(max_diff(fp16, act_p3) > 1e-3f);

    // Verify per-request dynamic LoRA adapters (both bare and combined with 3-pass loop sidecar):
    //   1) adapter_id=0 matches base bit-for-bit.
    //   2) adapter_id=1 & adapter_id=2 match static merged LoRA closely and differ cleanly from each other.
    //   3) ONE mixed frame with slot0=off, slot1=alpha, slot2=beta yields exact independent per-slot outputs.
    {
      constexpr uint64_t kQ = 256, kKV = 128, kRdyn = 4;
      auto make_dyn_lora = [&](float a_val, float b_val) -> std::vector<uint8_t> {
        auto f32_fill = [](size_t n, float v) {
          std::vector<uint8_t> out(n * sizeof(float));
          for (size_t i = 0; i < n; ++i) {
            const float x = v * (1.0f + 0.05f * static_cast<float>(i % 5u));
            std::memcpy(out.data() + i * sizeof(float), &x, sizeof(float));
          }
          return out;
        };
        std::vector<TSpec> lt;
        // Target Q, K, V, O on layer 1 (Global) and Q on layer 0 (SWA).
        lt.push_back({"blk.0.attn_q.weight.lora_a", 0, {kD, kRdyn}, f32_fill(kD * kRdyn, a_val)});
        lt.push_back({"blk.0.attn_q.weight.lora_b", 0, {kRdyn, kQ}, f32_fill(kRdyn * kQ, b_val)});
        lt.push_back({"blk.1.attn_q.weight.lora_a", 0, {kD, kRdyn}, f32_fill(kD * kRdyn, a_val)});
        lt.push_back({"blk.1.attn_q.weight.lora_b", 0, {kRdyn, kQ}, f32_fill(kRdyn * kQ, b_val)});
        lt.push_back({"blk.1.attn_k.weight.lora_a", 0, {kD, kRdyn}, f32_fill(kD * kRdyn, a_val)});
        lt.push_back({"blk.1.attn_k.weight.lora_b", 0, {kRdyn, kKV}, f32_fill(kRdyn * kKV, b_val)});
        lt.push_back({"blk.1.attn_v.weight.lora_a", 0, {kD, kRdyn}, f32_fill(kD * kRdyn, a_val)});
        lt.push_back({"blk.1.attn_v.weight.lora_b", 0, {kRdyn, kKV}, f32_fill(kRdyn * kKV, b_val)});
        lt.push_back({"blk.1.attn_output.weight.lora_a", 0, {kQ, kRdyn}, f32_fill(kQ * kRdyn, a_val)});
        lt.push_back({"blk.1.attn_output.weight.lora_b", 0, {kRdyn, kD}, f32_fill(kRdyn * kD, b_val)});
        return emit_gguf({}, {{"adapter.lora.alpha", 8.0f}},
                         {{"general.architecture", "gpt-oss"}, {"general.type", "adapter"}}, lt);
      };
      const auto lora_alpha = make_dyn_lora(0.08f, 0.06f);
      const auto lora_beta = make_dyn_lora(-0.07f, 0.09f);

      // Reference static-merged runs for alpha and beta (with 3-pass active loop sidecar!).
      auto run_static = [&](const std::vector<uint8_t>* static_lora) -> std::vector<float> {
        HearthAqlEngine eng;
        HearthInitOptions opts{};
        opts.max_slots = 2;
        opts.max_ctx_per_slot = 512;
        opts.total_global_kv_tokens = 1024;
        opts.global_kv_quant = tq_kv::VellumKvQuantMode::FP16;
        opts.loop_passes = 3;
        std::string err;
        assert(eng.init(opts, err));
        std::vector<std::pair<std::span<const uint8_t>, float>> sl;
        if (static_lora) sl.push_back({*static_lora, 1.0f});
        assert(eng.load_model_from_memory({s0, s1}, err, sl, &active_sc));
        assert(eng.alloc_slot(0, 512, 6001, err));
        std::array<int32_t, 4> prompt{1, 5, 11, 19};
        HearthMixedFrame pf{};
        pf.prefill_owners = 1;
        pf.prefill[0] = {0, 0, 4, prompt, true, 0};
        HearthForwardOutput out{};
        assert(eng.forward_mixed_frame(pf, out, err));
        return std::vector<float>(out.logits.begin(), out.logits.begin() + 32);
      };
      const auto ref_off = run_static(nullptr);
      const auto ref_alpha = run_static(&lora_alpha);
      const auto ref_beta = run_static(&lora_beta);
      assert(max_diff(ref_off, ref_alpha) > 1e-2f);
      assert(max_diff(ref_off, ref_beta) > 1e-2f);
      assert(max_diff(ref_alpha, ref_beta) > 1e-2f);

      // Single engine with BOTH dynamic LoRAs loaded + 3-pass active loop sidecar!
      HearthAqlEngine eng;
      HearthInitOptions opts{};
      opts.max_slots = 4;
      opts.max_ctx_per_slot = 512;
      opts.total_global_kv_tokens = 1024;
      opts.global_kv_quant = tq_kv::VellumKvQuantMode::FP16;
      opts.loop_passes = 3;
      std::string err;
      assert(eng.init(opts, err));
      assert(eng.load_model_from_memory(
          {s0, s1}, err, {}, &active_sc,
          {{lora_alpha, 1.0f}, {lora_beta, 1.0f}}));
      assert(eng.alloc_slot(0, 512, 6100, err));
      assert(eng.alloc_slot(1, 512, 6101, err));
      assert(eng.alloc_slot(2, 512, 6102, err));

      // ONE mixed frame running slot0=off, slot1=alpha, slot2=beta simultaneously!
      std::array<int32_t, 4> prompt{1, 5, 11, 19};
      HearthMixedFrame mf{};
      mf.prefill_owners = 3;
      mf.prefill[0] = {0, 0, 4, prompt, true, 0};
      mf.prefill[1] = {1, 0, 4, prompt, true, 1};
      mf.prefill[2] = {2, 0, 4, prompt, true, 2};
      HearthForwardOutput out{};
      assert(eng.forward_mixed_frame(mf, out, err));
      const int32_t V = eng.arch().vocab_size;
      std::vector<float> got_off(out.logits.begin(), out.logits.begin() + 32);
      std::vector<float> got_alpha(out.logits.begin() + V, out.logits.begin() + V + 32);
      std::vector<float> got_beta(out.logits.begin() + 2 * V, out.logits.begin() + 2 * V + 32);

      // slot 0 (off) MUST be bit-identical to no-LoRA reference!
      assert(max_diff(ref_off, got_off) < 1e-6f);
      // slot 1 (alpha) & slot 2 (beta) MUST closely match static Q8_0-merged LoRAs (tolerance for Q8_0 requant)!
      assert(max_diff(ref_alpha, got_alpha) < 0.05f);
      assert(max_diff(ref_beta, got_beta) < 0.05f);
      assert(max_diff(got_off, got_alpha) > 1e-2f);
      assert(max_diff(got_alpha, got_beta) > 1e-2f);

      // Out-of-range adapter_id must fail cleanly.
      HearthMixedFrame bad{};
      bad.prefill_owners = 1;
      bad.prefill[0] = {0, 0, 4, prompt, true, 9};
      err.clear();
      assert(!eng.forward_mixed_frame(bad, out, err));
      assert(err.find("adapter_id") != std::string::npos);
    }
  }

  std::printf("[PASS] HearthAqlEngine host ASan+UBSan: FP16/TQ8 (max_diff=%.5f) / TQ4 (max_diff=%.5f), ragged verify, rollback, SWA-wrap guard, LoRA merge, gated loop-sidecar & mixed-batch dynamic LoRA\n",
              d8, d4);
  return 0;
}
