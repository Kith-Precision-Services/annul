// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// ASan+UBSan unit tests + real-GGUF CLI witness for kps::keel::vellum_gguf_loader.hpp.

#include "kps/keel/vellum_gguf_loader.hpp"

#include <cassert>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

using namespace kps::keel;

// Minimal little-endian GGUF v3 writer for deterministic synthetic test files.
struct SyntheticGgufBuilder {
  struct KvEntry {
    std::string key;
    std::vector<uint8_t> encoded;
  };
  struct TensorEntry {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t raw_type{0};
    std::vector<uint8_t> payload;
    std::optional<uint64_t> forced_rel_offset;
    size_t sparse_bytes{0};
  };

  uint32_t version{3};
  uint32_t alignment{32};
  bool write_alignment_kv{false};
  std::vector<KvEntry> kvs;
  std::vector<TensorEntry> tensors;

  template <class T>
  static void push_le(std::vector<uint8_t>& out, T val) {
    const size_t at = out.size();
    out.resize(at + sizeof(T));
    std::memcpy(out.data() + at, &val, sizeof(T));
  }

  static void push_str(std::vector<uint8_t>& out, std::string_view s) {
    push_le<uint64_t>(out, static_cast<uint64_t>(s.size()));
    out.insert(out.end(), s.begin(), s.end());
  }

  void add_u32(std::string key, uint32_t v) {
    std::vector<uint8_t> b;
    push_le<uint32_t>(b, static_cast<uint32_t>(GgufValueType::Uint32));
    push_le<uint32_t>(b, v);
    kvs.push_back({std::move(key), std::move(b)});
  }

  void add_f32(std::string key, float v) {
    std::vector<uint8_t> b;
    push_le<uint32_t>(b, static_cast<uint32_t>(GgufValueType::Float32));
    push_le<float>(b, v);
    kvs.push_back({std::move(key), std::move(b)});
  }

  void add_bool(std::string key, bool v) {
    std::vector<uint8_t> b;
    push_le<uint32_t>(b, static_cast<uint32_t>(GgufValueType::Bool));
    push_le<uint8_t>(b, v ? 1u : 0u);
    kvs.push_back({std::move(key), std::move(b)});
  }

  void add_string(std::string key, std::string_view s) {
    std::vector<uint8_t> b;
    push_le<uint32_t>(b, static_cast<uint32_t>(GgufValueType::String));
    push_str(b, s);
    kvs.push_back({std::move(key), std::move(b)});
  }

  void add_u32_array(std::string key, const std::vector<uint32_t>& vals) {
    std::vector<uint8_t> b;
    push_le<uint32_t>(b, static_cast<uint32_t>(GgufValueType::Array));
    push_le<uint32_t>(b, static_cast<uint32_t>(GgufValueType::Uint32));
    push_le<uint64_t>(b, static_cast<uint64_t>(vals.size()));
    for (uint32_t x : vals) push_le<uint32_t>(b, x);
    kvs.push_back({std::move(key), std::move(b)});
  }

  void add_i32_array(std::string key, const std::vector<int32_t>& vals) {
    std::vector<uint8_t> b;
    push_le<uint32_t>(b, static_cast<uint32_t>(GgufValueType::Array));
    push_le<uint32_t>(b, static_cast<uint32_t>(GgufValueType::Int32));
    push_le<uint64_t>(b, static_cast<uint64_t>(vals.size()));
    for (int32_t x : vals) push_le<int32_t>(b, x);
    kvs.push_back({std::move(key), std::move(b)});
  }

  void add_bool_array(std::string key, const std::vector<bool>& vals) {
    std::vector<uint8_t> b;
    push_le<uint32_t>(b, static_cast<uint32_t>(GgufValueType::Array));
    push_le<uint32_t>(b, static_cast<uint32_t>(GgufValueType::Bool));
    push_le<uint64_t>(b, static_cast<uint64_t>(vals.size()));
    for (bool x : vals) push_le<uint8_t>(b, x ? 1u : 0u);
    kvs.push_back({std::move(key), std::move(b)});
  }

  void add_str_array(std::string key, const std::vector<std::string>& vals) {
    std::vector<uint8_t> b;
    push_le<uint32_t>(b, static_cast<uint32_t>(GgufValueType::Array));
    push_le<uint32_t>(b, static_cast<uint32_t>(GgufValueType::String));
    push_le<uint64_t>(b, static_cast<uint64_t>(vals.size()));
    for (const auto& s : vals) push_str(b, s);
    kvs.push_back({std::move(key), std::move(b)});
  }

  void add_tensor(std::string name, std::vector<uint64_t> dims, VellumQuantFormat fmt,
                  uint8_t fill = 0x5A) {
    std::array<uint64_t, 4> ne{1, 1, 1, 1};
    for (size_t i = 0; i < dims.size(); ++i) ne[i] = dims[i];
    const auto nb = compute_gguf_tensor_bytes(fmt, static_cast<uint32_t>(dims.size()), ne);
    assert(nb.has_value());
    tensors.push_back({std::move(name), std::move(dims), static_cast<uint32_t>(fmt),
                       std::vector<uint8_t>(*nb, fill), std::nullopt, *nb});
  }

  void add_sparse_tensor(std::string name, std::vector<uint64_t> dims, VellumQuantFormat fmt) {
    std::array<uint64_t, 4> ne{1, 1, 1, 1};
    for (size_t i = 0; i < dims.size(); ++i) ne[i] = dims[i];
    const auto nb = compute_gguf_tensor_bytes(fmt, static_cast<uint32_t>(dims.size()), ne);
    assert(nb.has_value());
    tensors.push_back(
        {std::move(name), std::move(dims), static_cast<uint32_t>(fmt), {}, std::nullopt, *nb});
  }

  static uint64_t align_up(uint64_t v, uint32_t a) {
    const uint64_t m = static_cast<uint64_t>(a) - 1u;
    return (v + m) & ~m;
  }

  std::vector<uint8_t> build_bytes() const {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_le<uint32_t>(out, version);
    push_le<uint64_t>(out, static_cast<uint64_t>(tensors.size()));
    const uint64_t kv_count = kvs.size() + (write_alignment_kv ? 1u : 0u);
    push_le<uint64_t>(out, kv_count);
    for (const auto& kv : kvs) {
      push_str(out, kv.key);
      out.insert(out.end(), kv.encoded.begin(), kv.encoded.end());
    }
    if (write_alignment_kv) {
      push_str(out, "general.alignment");
      push_le<uint32_t>(out, static_cast<uint32_t>(GgufValueType::Uint32));
      push_le<uint32_t>(out, alignment);
    }

    const uint32_t eff_align = (alignment != 0 && (alignment & (alignment - 1u)) == 0) ? alignment : 32u;
    uint64_t rel = 0;
    std::vector<uint64_t> offsets;
    offsets.reserve(tensors.size());
    for (const auto& t : tensors) {
      const uint64_t off = t.forced_rel_offset.value_or(rel);
      offsets.push_back(off);
      push_str(out, t.name);
      push_le<uint32_t>(out, static_cast<uint32_t>(t.dims.size()));
      for (uint64_t d : t.dims) push_le<uint64_t>(out, d);
      push_le<uint32_t>(out, t.raw_type);
      push_le<uint64_t>(out, off);
      rel = align_up(off + t.payload.size(), eff_align);
    }

    const uint64_t data_off = align_up(static_cast<uint64_t>(out.size()), eff_align);
    out.resize(static_cast<size_t>(data_off), 0);
    for (size_t i = 0; i < tensors.size(); ++i) {
      const size_t abs_off = static_cast<size_t>(data_off + offsets[i]);
      if (out.size() < abs_off + tensors[i].payload.size()) {
        out.resize(abs_off + tensors[i].payload.size(), 0);
      }
      if (!tensors[i].payload.empty()) {
        std::memcpy(out.data() + abs_off, tensors[i].payload.data(), tensors[i].payload.size());
      }
    }
    return out;
  }

  // Write a sparse GGUF file (header written, tensor payload extents zero-extended
  // via ftruncate) so realistic 2304x1280x128 Mix-a bindings can be mmap-tested
  // with near-zero physical disk or RAM consumption.
  void write_sparse_file(const std::string& path) const {
    std::vector<uint8_t> hdr;
    hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
    push_le<uint32_t>(hdr, version);
    push_le<uint64_t>(hdr, static_cast<uint64_t>(tensors.size()));
    const uint64_t kv_count = kvs.size() + (write_alignment_kv ? 1u : 0u);
    push_le<uint64_t>(hdr, kv_count);
    for (const auto& kv : kvs) {
      push_str(hdr, kv.key);
      hdr.insert(hdr.end(), kv.encoded.begin(), kv.encoded.end());
    }
    if (write_alignment_kv) {
      push_str(hdr, "general.alignment");
      push_le<uint32_t>(hdr, static_cast<uint32_t>(GgufValueType::Uint32));
      push_le<uint32_t>(hdr, alignment);
    }

    uint64_t rel = 0;
    for (const auto& t : tensors) {
      const uint64_t off = t.forced_rel_offset.value_or(rel);
      push_str(hdr, t.name);
      push_le<uint32_t>(hdr, static_cast<uint32_t>(t.dims.size()));
      for (uint64_t d : t.dims) push_le<uint64_t>(hdr, d);
      push_le<uint32_t>(hdr, t.raw_type);
      push_le<uint64_t>(hdr, off);
      rel = align_up(off + t.sparse_bytes, alignment);
    }
    const uint64_t data_off = align_up(static_cast<uint64_t>(hdr.size()), alignment);
    hdr.resize(static_cast<size_t>(data_off), 0);

    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    assert(fd >= 0);
    size_t written = 0;
    while (written < hdr.size()) {
      const ssize_t n = ::write(fd, hdr.data() + written, hdr.size() - written);
      assert(n > 0);
      written += static_cast<size_t>(n);
    }
    const off_t total_size = static_cast<off_t>(data_off + rel);
    assert(::ftruncate(fd, total_size) == 0);
    ::close(fd);
  }
};

template <class Fn>
void expect_throws(Fn&& fn, std::string_view label) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  if (!threw) {
    std::cerr << "FAIL: expected exception for " << label << '\n';
    std::abort();
  }
}

void populate_vellum_synthetic(SyntheticGgufBuilder& b, bool sparse_mixa_1280,
                               VellumQuantFormat dn_fmt_override = VellumQuantFormat::IQ2_S) {
  const uint32_t H = sparse_mixa_1280 ? 2304 : 256;
  const uint32_t I = sparse_mixa_1280 ? 1152 : 256;
  const uint32_t DN_NE0 = sparse_mixa_1280 ? 1280 : 256;
  const uint32_t E = sparse_mixa_1280 ? 128 : 4;
  const uint32_t HQ = sparse_mixa_1280 ? 24 : 4;
  const uint32_t HKV = sparse_mixa_1280 ? 8 : 2;
  const uint32_t HD = sparse_mixa_1280 ? 128 : 64;
  const uint32_t VP = sparse_mixa_1280 ? 201024 : 512;
  const uint32_t VU = sparse_mixa_1280 ? 200058 : 500;
  const uint32_t DR = 16;
  const uint32_t RE = 64;
  const uint32_t R = 64;

  b.add_string("general.architecture", "inkling2_loop");
  b.add_u32("inkling2_loop.block_count", 2);
  b.add_u32("inkling2_loop.context_length", 1048576);
  b.add_u32("inkling2_loop.embedding_length", H);
  b.add_u32("inkling2_loop.feed_forward_length", I);
  b.add_u32("inkling2_loop.expert_count", E);
  b.add_u32("inkling2_loop.expert_used_count", sparse_mixa_1280 ? 8 : 2);
  b.add_i32_array("inkling2_loop.attention.head_count", {static_cast<int32_t>(HQ), static_cast<int32_t>(HQ)});
  b.add_i32_array("inkling2_loop.attention.head_count_kv", {static_cast<int32_t>(HKV), static_cast<int32_t>(HKV)});
  b.add_u32("inkling2_loop.attention.key_length", HD);
  b.add_u32("inkling2_loop.attention.sliding_window", 1024);
  b.add_bool_array("inkling2_loop.attention.sliding_window_pattern", {true, false});
  b.add_u32("inkling2_loop.shortconv.l_cache", 4);
  b.add_u32("inkling2_loop.attention.relative_length", DR);
  b.add_u32("inkling2_loop.attention.relative_extent", RE);
  b.add_u32("inkling2_loop.loop.start", 1);
  b.add_u32("inkling2_loop.loop.end", 2);
  b.add_u32("inkling2_loop.loop.count", 3);
  b.add_u32("inkling2_loop.loop.gate_rank", R);
  b.add_u32("inkling2_loop.vocab_size", VP);
  b.add_u32("inkling2_loop.vocab_size_unpadded", VU);
  b.add_f32("inkling2_loop.expert_weights_scale", 8.0f);
  b.add_f32("inkling2_loop.final_logit_softcapping", 30.0f);

  auto add_t = [&](std::string name, std::vector<uint64_t> dims, VellumQuantFormat fmt) {
    if (sparse_mixa_1280) {
      b.add_sparse_tensor(std::move(name), std::move(dims), fmt);
    } else {
      b.add_tensor(std::move(name), std::move(dims), fmt);
    }
  };

  add_t("token_embd.weight", {H, VP}, VellumQuantFormat::Q8_0);
  add_t("token_embd_norm.weight", {H}, VellumQuantFormat::F32);
  add_t("output.weight", {H, VP}, VellumQuantFormat::Q8_0);
  add_t("output_norm.weight", {H}, VellumQuantFormat::F32);
  add_t("output_res_query.weight", {H}, VellumQuantFormat::F32);

  for (int l = 0; l < 2; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    if (l == 0) {
      add_t(p + "attn_norm.weight", {H}, VellumQuantFormat::F32);
    }
    add_t(p + "attn_q.weight", {H, uint64_t(HQ) * HD}, VellumQuantFormat::Q8_0);
    add_t(p + "attn_k.weight", {H, uint64_t(HKV) * HD}, VellumQuantFormat::Q8_0);
    add_t(p + "attn_v.weight", {H, uint64_t(HKV) * HD}, VellumQuantFormat::Q8_0);
    add_t(p + "attn_gate.weight", {H, uint64_t(HQ) * HD}, VellumQuantFormat::Q8_0);
    add_t(p + "attn_output.weight", {uint64_t(HQ) * HD, H}, VellumQuantFormat::Q8_0);
    add_t(p + "attn_k_conv.weight", {4, uint64_t(HKV) * HD}, VellumQuantFormat::F32);
    add_t(p + "attn_v_conv.weight", {4, uint64_t(HKV) * HD}, VellumQuantFormat::F32);
    add_t(p + "attn_post_conv.weight", {4, H}, VellumQuantFormat::F32);
    add_t(p + "attn_q_clip.weight", {HD, HQ}, VellumQuantFormat::F32);
    add_t(p + "attn_rel.weight", {H, uint64_t(DR) * HQ}, VellumQuantFormat::Q8_0);
    add_t(p + "attn_rel_bias.weight", {DR, RE}, VellumQuantFormat::F32);
    add_t(p + "attn_rel_clip.weight", {DR, HQ}, VellumQuantFormat::F32);
    add_t(p + "attn_sink_proj.weight", {H, HQ}, VellumQuantFormat::Q8_0);
    if (l == 1) {
      add_t(p + "attn_res_query.weight", {H, 3}, VellumQuantFormat::F32);
      add_t(p + "attn_q_inp_norm.weight", {H}, VellumQuantFormat::F32);
      add_t(p + "attn_k_inp_norm.weight", {H}, VellumQuantFormat::F32);
      add_t(p + "attn_v_inp_norm.weight", {H}, VellumQuantFormat::F32);
      add_t(p + "attn_k_conv_proj.weight", {H, 4 * uint64_t(HKV)}, VellumQuantFormat::Q8_0);
      add_t(p + "attn_v_conv_proj.weight", {H, 4 * uint64_t(HKV)}, VellumQuantFormat::Q8_0);
    }
    add_t(p + "ffn_norm.weight", {H}, VellumQuantFormat::F32);
    add_t(p + "ffn_gate_inp.weight", {H, E}, VellumQuantFormat::F32);
    add_t(p + "exp_probs_b.bias", {E}, VellumQuantFormat::F32);
    add_t(p + "ffn_gate_up_exps.weight", {H, 2 * uint64_t(I), E},
          sparse_mixa_1280 ? VellumQuantFormat::IQ2_S : VellumQuantFormat::MXFP4);
    add_t(p + "ffn_down_exps.weight", {DN_NE0, H, E},
          sparse_mixa_1280 ? dn_fmt_override : VellumQuantFormat::IQ3_S);
    add_t(p + "ffn_post_conv.weight", {4, H}, VellumQuantFormat::F32);
    add_t(p + "ffn_res_query.weight", {H}, VellumQuantFormat::F32);
    if (l == 1) {
      add_t(p + "loop_msg_query.weight", {H, 4}, VellumQuantFormat::F32);
      for (const char* kind : {"q", "k", "v", "ffn"}) {
        add_t(p + "loop_" + kind + "_ctrl_down.weight", {2 * uint64_t(H), R}, VellumQuantFormat::F32);
        add_t(p + "loop_" + kind + "_ctrl_forget.weight", {R, H}, VellumQuantFormat::F32);
        add_t(p + "loop_" + kind + "_ctrl_gain.weight", {R, H}, VellumQuantFormat::F32);
      }
    }
  }
}

void test_synthetic_vellum_in_memory_and_mixa_1280() {
  // 1. In-memory compact inkling2_loop with MXFP4 + IQ3_S + Q8_0 + F32.
  {
    SyntheticGgufBuilder b;
    populate_vellum_synthetic(b, false);
    const auto raw = b.build_bytes();
    const auto doc = GgufDocument::from_memory(raw);
    const auto weights = bind_vellum_model_weights(doc);
    assert(weights.bound_tensor_count == doc.tensors().size());
    assert(weights.layers.size() == 2);
    assert(weights.layers[0].is_swa && !weights.layers[1].is_swa);
    assert(!weights.layers[0].is_loop_layer && weights.layers[1].is_loop_layer);
    assert(weights.layers[1].loop_ctrl.has_value());
    assert(weights.config.arch.n_visits == 4);  // 2 + (2-1)*(3-1)
    assert(!weights.config.arch.mixa_padded_down);
    assert(weights.layers[0].ffn_gate_up_exps.format == VellumQuantFormat::MXFP4);
    assert(weights.layers[0].ffn_down_exps.format == VellumQuantFormat::IQ3_S);
  }

  // 2. Full-scale sparse Mix-a 1280 padded-down mmap test (H=2304, I=1152->1280, E=128).
  const std::string sparse_path =
      "/tmp/annul_vellum_mixa_1280_test_" + std::to_string(::getpid()) + ".gguf";
  {
    SyntheticGgufBuilder b;
    populate_vellum_synthetic(b, true, VellumQuantFormat::IQ3_S);
    b.write_sparse_file(sparse_path);
    const auto doc = GgufDocument::open(sparse_path);
    const auto weights = bind_vellum_model_weights(doc);
    assert(weights.bound_tensor_count == doc.tensors().size());
    assert(weights.config.arch.mixa_padded_down);
    assert(weights.config.arch.stored_down_inter == 1280);
    assert(weights.mixa_padded_down_layers == 2);
    assert(weights.layers[0].mixa_padded_down && weights.layers[1].mixa_padded_down);
    ::unlink(sparse_path.c_str());
  }

  // 3. Mix-a 1280 shape with non-IQ format (Q8_0) MUST be refused!
  {
    SyntheticGgufBuilder b;
    populate_vellum_synthetic(b, true, VellumQuantFormat::Q8_0);
    b.write_sparse_file(sparse_path);
    const auto doc = GgufDocument::open(sparse_path);
    expect_throws([&] { (void)bind_vellum_model_weights(doc); },
                  "Mix-a 1280 padded down with non-IQ Q8_0");
    ::unlink(sparse_path.c_str());
  }
}

void test_synthetic_dspark_v1_and_v2() {
  for (bool v2_bf16 : {false, true}) {
    SyntheticGgufBuilder b;
    const uint32_t H = 64, I = 128, HQ = 4, HKV = 2, HD = 32, MR = 32, V = 128;
    const auto wfmt = v2_bf16 ? VellumQuantFormat::BF16 : VellumQuantFormat::Q8_0;
    b.add_string("general.architecture", "dflash");
    b.add_u32("dflash.block_count", 3);
    b.add_u32("dflash.context_length", 1048576);
    b.add_u32("dflash.embedding_length", H);
    b.add_u32("dflash.feed_forward_length", I);
    b.add_u32("dflash.attention.head_count", HQ);
    b.add_u32("dflash.attention.head_count_kv", HKV);
    b.add_u32("dflash.attention.key_length", HD);
    b.add_u32("dflash.block_size", 8);
    b.add_u32("dflash.dspark.markov_rank", MR);
    b.add_u32_array("dflash.target_layers", {5, 23, 41, 48});
    b.add_bool_array("dflash.attention.sliding_window_pattern", {true, false, true});
    b.add_bool("dflash.has_markov_context", v2_bf16);

    b.add_tensor("output_norm.weight", {H}, VellumQuantFormat::F32);
    b.add_tensor("mask_embd.weight", v2_bf16 ? std::vector<uint64_t>{H, 7} : std::vector<uint64_t>{H},
                 v2_bf16 ? VellumQuantFormat::BF16 : VellumQuantFormat::F32);
    b.add_tensor("joint_proj.weight", {256, 64}, VellumQuantFormat::BF16);
    b.add_tensor("joint_proj.bias", {64}, VellumQuantFormat::F32);
    b.add_tensor("markov_w1.weight", {MR, V}, VellumQuantFormat::BF16);
    if (!v2_bf16) {
      b.add_tensor("dspark_fuse.weight", {4, 4}, VellumQuantFormat::F32);
      b.add_tensor("dspark_norm.weight", {H}, VellumQuantFormat::F32);
      b.add_tensor("dspark_hidden_out.weight", {MR, H}, VellumQuantFormat::BF16);
      b.add_tensor("dspark_hidden_out.bias", {H}, VellumQuantFormat::F32);
    } else {
      b.add_tensor("token_embd_norm.weight", {H}, VellumQuantFormat::F32);
      b.add_tensor("markov_ctx_mix.weight", {4}, VellumQuantFormat::F32);
      b.add_tensor("markov_ctx_norm.weight", {H}, VellumQuantFormat::F32);
      b.add_tensor("markov_w2.weight", {MR, V}, VellumQuantFormat::BF16);
      b.add_tensor("markov_w2_bias", {V}, VellumQuantFormat::F32);
      b.tensors.back().name = "markov_w2.bias";
    }
    for (int l = 0; l < 3; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      b.add_tensor(p + "attn_norm.weight", {H}, VellumQuantFormat::F32);
      b.add_tensor(p + "attn_q.weight", {H, uint64_t(HQ) * HD}, wfmt);
      b.add_tensor(p + "attn_k.weight", {H, uint64_t(HKV) * HD}, wfmt);
      b.add_tensor(p + "attn_v.weight", {H, uint64_t(HKV) * HD}, wfmt);
      b.add_tensor(p + "attn_output.weight", {uint64_t(HQ) * HD, H}, wfmt);
      b.add_tensor(p + "attn_k_ctx.weight", {H, uint64_t(HKV) * HD}, wfmt);
      b.add_tensor(p + "attn_v_ctx.weight", {H, uint64_t(HKV) * HD}, wfmt);
      b.add_tensor(p + "attn_q_norm.weight", {HD}, VellumQuantFormat::F32);
      b.add_tensor(p + "attn_k_norm.weight", {HD}, VellumQuantFormat::F32);
      b.add_tensor(p + "attn_k_ctx_norm.weight", {HD}, VellumQuantFormat::F32);
      b.add_tensor(p + "ffn_norm.weight", {H}, VellumQuantFormat::F32);
      b.add_tensor(p + "ffn_gate.weight", {H, I}, wfmt);
      b.add_tensor(p + "ffn_up.weight", {H, I}, wfmt);
      b.add_tensor(p + "ffn_down.weight", {I, H}, wfmt);
      if (!v2_bf16) {
        b.add_tensor(p + "dflare_norm.weight", {H}, VellumQuantFormat::F32);
      } else {
        b.add_tensor(p + "ctx_norm.weight", {H}, VellumQuantFormat::F32);
        b.add_tensor(p + "ctx_mix.weight", {4}, VellumQuantFormat::F32);
      }
    }

    const auto raw = b.build_bytes();
    const auto doc = GgufDocument::from_memory(raw);
    const auto dw = bind_vellum_dspark_weights(doc);
    assert(dw.bound_tensor_count == doc.tensors().size());
    assert(dw.layers.size() == 3);
    assert(dw.layers[0].is_swa && !dw.layers[1].is_swa && dw.layers[2].is_swa);
    assert(dw.config.arch.tap_visits == (std::array<int32_t, 4>{5, 23, 41, 48}));
  }
}

void test_malformed_gguf_refusals() {
  // Bad magic
  {
    std::vector<uint8_t> bad(64, 0);
    std::memcpy(bad.data(), "BAD!", 4);
    expect_throws([&] { (void)GgufDocument::from_memory(bad); }, "bad magic");
  }
  // Wrong version (v2)
  {
    SyntheticGgufBuilder b;
    b.version = 2;
    const auto raw = b.build_bytes();
    expect_throws([&] { (void)GgufDocument::from_memory(raw); }, "gguf version 2");
  }
  // Non-power-of-two alignment
  {
    SyntheticGgufBuilder b;
    b.alignment = 24;
    b.write_alignment_kv = true;
    const auto raw = b.build_bytes();
    expect_throws([&] { (void)GgufDocument::from_memory(raw); }, "non-power-of-2 alignment");
  }
  // Misaligned tensor offset
  {
    SyntheticGgufBuilder b;
    b.add_tensor("w", {32}, VellumQuantFormat::F32);
    b.tensors[0].forced_rel_offset = 12;
    const auto raw = b.build_bytes();
    expect_throws([&] { (void)GgufDocument::from_memory(raw); }, "misaligned tensor offset");
  }
  // Truncated tensor payload
  {
    SyntheticGgufBuilder b;
    b.add_tensor("w", {64}, VellumQuantFormat::F32);
    auto raw = b.build_bytes();
    raw.resize(raw.size() - 4);
    expect_throws([&] { (void)GgufDocument::from_memory(raw); }, "truncated tensor payload");
  }
  // Duplicate tensor name
  {
    SyntheticGgufBuilder b;
    b.add_tensor("dup", {32}, VellumQuantFormat::F32);
    b.add_tensor("dup", {32}, VellumQuantFormat::F32);
    const auto raw = b.build_bytes();
    expect_throws([&] { (void)GgufDocument::from_memory(raw); }, "duplicate tensor name");
  }
  // Unsupported quant type ID
  {
    SyntheticGgufBuilder b;
    b.add_tensor("badq", {32}, VellumQuantFormat::F32);
    b.tensors[0].raw_type = 999;
    const auto raw = b.build_bytes();
    expect_throws([&] { (void)GgufDocument::from_memory(raw); }, "unsupported quant format");
  }
  // Unbound extra tensor refused by bind_vellum_model_weights
  {
    SyntheticGgufBuilder b;
    populate_vellum_synthetic(b, false);
    b.add_tensor("rogue.extra.weight", {32}, VellumQuantFormat::F32);
    const auto raw = b.build_bytes();
    const auto doc = GgufDocument::from_memory(raw);
    expect_throws([&] { (void)bind_vellum_model_weights(doc); }, "unbound extra tensor");
  }
}

void populate_inkling2_synthetic(SyntheticGgufBuilder& b, bool sparse_full_4608,
                                 const std::vector<uint32_t>& expert_counts) {
  const uint32_t n_layers = static_cast<uint32_t>(expert_counts.size());
  const uint32_t H = sparse_full_4608 ? 4608 : 256;
  const uint32_t I = sparse_full_4608 ? 2304 : 256;
  const uint32_t HQ = sparse_full_4608 ? 48 : 6;
  const uint32_t HKV = sparse_full_4608 ? 8 : 1;
  const uint32_t HD = sparse_full_4608 ? 128 : 64;
  const uint32_t VP = sparse_full_4608 ? 201024 : 512;
  const uint32_t VU = sparse_full_4608 ? 200058 : 500;
  const uint32_t DR = 16;
  const uint32_t RE = sparse_full_4608 ? 1024 : 64;
  const uint32_t SWA = sparse_full_4608 ? 1024 : 128;

  std::vector<int32_t> q_arr(n_layers, static_cast<int32_t>(HQ));
  std::vector<int32_t> kv_arr(n_layers, static_cast<int32_t>(HKV));
  std::vector<bool> swa_pat(n_layers, true);
  for (uint32_t l = 5; l < n_layers; l += 6) swa_pat[l] = false;

  b.add_string("general.architecture", "inkling2");
  b.add_u32("inkling2.block_count", n_layers);
  b.add_u32("inkling2.context_length", 1048576);
  b.add_u32("inkling2.embedding_length", H);
  b.add_u32("inkling2.expert_feed_forward_length", I);
  b.add_u32_array("inkling2.expert_count", expert_counts);
  b.add_u32("inkling2.expert_used_count", 8);
  b.add_i32_array("inkling2.attention.head_count", q_arr);
  b.add_i32_array("inkling2.attention.head_count_kv", kv_arr);
  b.add_u32("inkling2.attention.key_length", HD);
  b.add_u32("inkling2.attention.sliding_window", SWA);
  b.add_bool_array("inkling2.attention.sliding_window_pattern", swa_pat);
  b.add_u32("inkling2.shortconv.l_cache", 4);
  b.add_u32("inkling2.attention.relative_length", DR);
  b.add_u32("inkling2.attention.relative_extent", RE);
  b.add_u32("inkling2.attn_res.block_size", 6);
  b.add_u32("inkling2.vocab_size", VP);
  b.add_u32("inkling2.vocab_size_unpadded", VU);
  b.add_f32("inkling2.expert_weights_scale", 8.0f);
  b.add_f32("inkling2.final_logit_softcapping", 30.0f);

  auto add_t = [&](std::string name, std::vector<uint64_t> dims, VellumQuantFormat fmt) {
    if (sparse_full_4608) {
      b.add_sparse_tensor(std::move(name), std::move(dims), fmt);
    } else {
      b.add_tensor(std::move(name), std::move(dims), fmt);
    }
  };

  add_t("token_embd.weight", {H, VP}, VellumQuantFormat::Q8_0);
  add_t("token_embd_norm.weight", {H}, VellumQuantFormat::F32);
  add_t("output.weight", {H, VP}, VellumQuantFormat::Q8_0);
  add_t("output_norm.weight", {H}, VellumQuantFormat::F32);
  add_t("output_res_query.weight", {H}, VellumQuantFormat::F32);

  for (uint32_t l = 0; l < n_layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const bool is_swa = swa_pat[l];
    const uint32_t E_l = expert_counts[l];
    if (is_swa) {
      add_t(p + "attn_norm.weight", {H}, VellumQuantFormat::F32);
    }
    add_t(p + "attn_q.weight", {H, uint64_t(HQ) * HD}, VellumQuantFormat::Q8_0);
    add_t(p + "attn_k.weight", {H, uint64_t(HKV) * HD}, VellumQuantFormat::Q8_0);
    add_t(p + "attn_v.weight", {H, uint64_t(HKV) * HD}, VellumQuantFormat::Q8_0);
    add_t(p + "attn_gate.weight", {H, uint64_t(HQ) * HD}, VellumQuantFormat::Q8_0);
    add_t(p + "attn_output.weight", {uint64_t(HQ) * HD, H}, VellumQuantFormat::Q8_0);
    add_t(p + "attn_k_conv.weight", {4, uint64_t(HKV) * HD}, VellumQuantFormat::F32);
    add_t(p + "attn_v_conv.weight", {4, uint64_t(HKV) * HD}, VellumQuantFormat::F32);
    add_t(p + "attn_post_conv.weight", {4, H}, VellumQuantFormat::F32);
    add_t(p + "attn_q_clip.weight", {HD, HQ}, VellumQuantFormat::F32);
    add_t(p + "attn_rel.weight", {H, uint64_t(DR) * HQ}, VellumQuantFormat::Q8_0);
    add_t(p + "attn_rel_bias.weight", {DR, is_swa ? SWA : RE}, VellumQuantFormat::F32);
    add_t(p + "attn_rel_clip.weight", {DR, HQ}, VellumQuantFormat::F32);
    add_t(p + "attn_sink_proj.weight", {H, HQ}, VellumQuantFormat::Q8_0);
    if (l > 0) {
      if (is_swa) {
        add_t(p + "attn_res_query.weight", (l % 2 == 0) ? std::vector<uint64_t>{H, 1}
                                                        : std::vector<uint64_t>{H},
              VellumQuantFormat::F32);
      } else {
        add_t(p + "attn_res_query.weight", {H, 3}, VellumQuantFormat::F32);
      }
    }
    if (!is_swa) {
      add_t(p + "attn_q_inp_norm.weight", {H}, VellumQuantFormat::F32);
      add_t(p + "attn_k_inp_norm.weight", {H}, VellumQuantFormat::F32);
      add_t(p + "attn_v_inp_norm.weight", {H}, VellumQuantFormat::F32);
      add_t(p + "attn_k_conv_proj.weight", {H, 4 * uint64_t(HKV)}, VellumQuantFormat::Q8_0);
      add_t(p + "attn_v_conv_proj.weight", {H, 4 * uint64_t(HKV)}, VellumQuantFormat::Q8_0);
    }
    add_t(p + "ffn_norm.weight", {H}, VellumQuantFormat::F32);
    add_t(p + "ffn_gate_inp.weight", {H, E_l}, VellumQuantFormat::F32);
    add_t(p + "exp_probs_b.bias", {E_l}, VellumQuantFormat::F32);
    add_t(p + "ffn_gate_up_exps.weight", {H, 2 * uint64_t(I), E_l}, VellumQuantFormat::IQ2_XXS);
    add_t(p + "ffn_down_exps.weight", {I, H, E_l}, VellumQuantFormat::IQ2_S);
    add_t(p + "ffn_post_conv.weight", {4, H}, VellumQuantFormat::F32);
    add_t(p + "ffn_res_query.weight", {H}, VellumQuantFormat::F32);
  }
}

void test_synthetic_inkling2_ragged_and_inkwell_dspark() {
  // 1. In-memory non-looped inkling2 with ragged experts + IQ2_XXS W13 + IQ2_S W2.
  {
    const std::vector<uint32_t> counts{16, 23, 19, 31, 25, 29};
    SyntheticGgufBuilder b;
    populate_inkling2_synthetic(b, false, counts);
    const auto raw = b.build_bytes();
    const auto doc = GgufDocument::from_memory(raw);
    const auto weights = bind_vellum_model_weights(doc);

    assert(weights.config.arch_name == "inkling2");
    assert(!weights.config.arch.is_looped);
    assert(weights.config.arch.n_phys_layers == 6);
    assert(weights.config.arch.n_visits == 6);
    assert(weights.config.arch.has_ragged_experts);
    assert(weights.config.arch.n_experts == 31);
    assert(weights.config.vocab_padded == 512);
    assert(weights.config.arch.vocab_unpadded == 500);
    assert(weights.bound_tensor_count == doc.tensors().size());
    for (size_t l = 0; l < counts.size(); ++l) {
      const auto& lw = weights.layers[l];
      assert(!lw.is_loop_layer);
      assert(!lw.loop_ctrl.has_value());
      assert(lw.is_swa == (l != 5));
      assert(lw.n_experts == static_cast<int32_t>(counts[l]));
      assert(lw.ffn_gate_inp.format == VellumQuantFormat::F32);
      assert(lw.ffn_gate_up_exps.format == VellumQuantFormat::IQ2_XXS);
      assert(lw.ffn_down_exps.format == VellumQuantFormat::IQ2_S);
      assert(lw.gu_expert_stride_bytes == lw.ffn_gate_up_exps.n_bytes / counts[l]);
      assert(lw.dn_expert_stride_bytes == lw.ffn_down_exps.n_bytes / counts[l]);
    }
  }

  // 2. Full-scale sparse inkling2 (D=4608, I=2304, GQA-6, 48 layers, ragged up to 256, vocab 201024/200058).
  const std::string sparse_path =
      "/tmp/annul_inkling2_recut_test_" + std::to_string(::getpid()) + ".gguf";
  {
    std::vector<uint32_t> counts(48);
    for (uint32_t l = 0; l < 48; ++l) {
      counts[l] = (l == 17) ? 256u : (183u + ((l * 13u) % 70u));
    }
    SyntheticGgufBuilder b;
    populate_inkling2_synthetic(b, true, counts);
    b.write_sparse_file(sparse_path);
    const auto doc = GgufDocument::open(sparse_path);
    const auto weights = bind_vellum_model_weights(doc);
    assert(weights.config.arch.n_phys_layers == 48);
    assert(weights.config.arch.n_visits == 48);
    assert(weights.config.arch.hidden == 4608);
    assert(weights.config.arch.inter == 2304);
    assert(weights.config.arch.n_q_heads == 48);
    assert(weights.config.arch.n_kv_heads == 8);
    assert(weights.config.arch.n_experts == 256);
    assert(weights.config.arch.vocab_padded == 201024);
    assert(weights.config.arch.vocab_unpadded == 200058);
    assert(weights.bound_tensor_count == 1092u);
    ::unlink(sparse_path.c_str());
  }

  // 3. Negative checks: ragged > 256 experts and stray loop tensor on inkling2 refused.
  {
    SyntheticGgufBuilder b;
    populate_inkling2_synthetic(b, false, {16, 257, 16, 16, 16, 16});
    const auto raw = b.build_bytes();
    const auto doc = GgufDocument::from_memory(raw);
    expect_throws([&] { (void)bind_vellum_model_weights(doc); }, "inkling2 >256 experts");
  }
  {
    SyntheticGgufBuilder b;
    populate_inkling2_synthetic(b, false, {16, 16, 16, 16, 16, 16});
    b.add_tensor("blk.0.loop_msg_query.weight", {256, 4}, VellumQuantFormat::F32);
    const auto raw = b.build_bytes();
    const auto doc = GgufDocument::from_memory(raw);
    expect_throws([&] { (void)bind_vellum_model_weights(doc); }, "inkling2 stray loop tensor");
  }

  // 4. Inkwell DSpark v2 (5 layers [T,T,F,T,T], 8 taps [5,11,17,23,29,35,41,48], Full RoPE 128, Markov head).
  {
    SyntheticGgufBuilder b;
    const uint32_t H = 64, I = 256, HQ = 6, HKV = 1, HD = 16, MR = 16, V = 128;
    b.add_string("general.architecture", "dflash");
    b.add_string("general.basename", "Inkling-2");
    b.add_string("general.size_label", "Small");
    b.add_u32("dflash.block_count", 5);
    b.add_u32("dflash.context_length", 1048576);
    b.add_u32("dflash.embedding_length", H);
    b.add_u32("dflash.feed_forward_length", I);
    b.add_u32("dflash.attention.head_count", HQ);
    b.add_u32("dflash.attention.head_count_kv", HKV);
    b.add_u32("dflash.attention.key_length", HD);
    b.add_u32("dflash.block_size", 8);
    b.add_u32("dflash.attention.sliding_window", 1025);
    b.add_u32("dflash.rope.dimension_count", HD);
    b.add_f32("dflash.rope.freq_base", 1000000.0f);
    b.add_f32("dflash.final_logit_softcapping", 30.0f);
    b.add_u32_array("dflash.target_layers", {5, 11, 17, 23, 29, 35, 41, 48});
    b.add_bool_array("dflash.attention.sliding_window_pattern", {true, true, false, true, true});
    b.add_bool("dflash.has_markov_context", true);
    b.add_bool("dflash.has_confidence_head", false);
    b.add_bool("dflash.sample_from_anchor", false);
    b.add_str_array("tokenizer.ggml.tokens", std::vector<std::string>(V, "t"));

    b.add_tensor("token_embd_norm.weight", {H}, VellumQuantFormat::F32);
    b.add_tensor("output_norm.weight", {H}, VellumQuantFormat::F32);
    b.add_tensor("markov_ctx_mix.weight", {8}, VellumQuantFormat::F32);
    b.add_tensor("markov_ctx_norm.weight", {H}, VellumQuantFormat::F32);
    b.add_tensor("mask_embd.weight", {H, 7}, VellumQuantFormat::BF16);
    b.add_tensor("joint_proj.weight", {2 * H + 2 * MR, 3 * MR}, VellumQuantFormat::BF16);
    b.add_tensor("joint_proj.bias", {3 * MR}, VellumQuantFormat::F32);
    b.add_tensor("markov_w1.weight", {MR, V}, VellumQuantFormat::BF16);
    b.add_tensor("markov_w2.weight", {MR, V}, VellumQuantFormat::BF16);
    b.add_tensor("markov_w2.bias", {V}, VellumQuantFormat::F32);

    for (int l = 0; l < 5; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      b.add_tensor(p + "attn_norm.weight", {H}, VellumQuantFormat::F32);
      b.add_tensor(p + "attn_q.weight", {H, uint64_t(HQ) * HD}, VellumQuantFormat::BF16);
      b.add_tensor(p + "attn_k.weight", {H, uint64_t(HKV) * HD}, VellumQuantFormat::BF16);
      b.add_tensor(p + "attn_v.weight", {H, uint64_t(HKV) * HD}, VellumQuantFormat::BF16);
      b.add_tensor(p + "attn_output.weight", {uint64_t(HQ) * HD, H}, VellumQuantFormat::BF16);
      b.add_tensor(p + "attn_k_ctx.weight", {H, uint64_t(HKV) * HD}, VellumQuantFormat::BF16);
      b.add_tensor(p + "attn_v_ctx.weight", {H, uint64_t(HKV) * HD}, VellumQuantFormat::BF16);
      b.add_tensor(p + "attn_q_norm.weight", {HD}, VellumQuantFormat::F32);
      b.add_tensor(p + "attn_k_norm.weight", {HD}, VellumQuantFormat::F32);
      b.add_tensor(p + "attn_k_ctx_norm.weight", {HD}, VellumQuantFormat::F32);
      b.add_tensor(p + "ffn_norm.weight", {H}, VellumQuantFormat::F32);
      b.add_tensor(p + "ffn_gate.weight", {H, I}, VellumQuantFormat::BF16);
      b.add_tensor(p + "ffn_up.weight", {H, I}, VellumQuantFormat::BF16);
      b.add_tensor(p + "ffn_down.weight", {I, H}, VellumQuantFormat::BF16);
      b.add_tensor(p + "ctx_norm.weight", {H}, VellumQuantFormat::F32);
      b.add_tensor(p + "ctx_mix.weight", {8}, VellumQuantFormat::F32);
    }

    const auto raw = b.build_bytes();
    const auto doc = GgufDocument::from_memory(raw);
    const auto dw = bind_vellum_dspark_weights(doc);
    assert(dw.bound_tensor_count == 90u);
    assert(dw.config.arch.is_inkwell_v2);
    assert(dw.config.arch.n_layers == 5);
    assert(dw.config.arch.n_taps == 8);
    assert(dw.config.arch.markov_rank == static_cast<int32_t>(MR));
    assert(dw.config.arch.rope_dims == static_cast<int32_t>(HD));
    assert(dw.config.arch.rope_theta == 1000000.0f);
    assert(dw.config.arch.vocab_unpadded == static_cast<int32_t>(V));
    assert(dw.config.arch.is_swa_layer(0) && dw.config.arch.is_swa_layer(1) &&
           !dw.config.arch.is_swa_layer(2) && dw.config.arch.is_swa_layer(3) &&
           dw.config.arch.is_swa_layer(4));
    assert(dw.config.target_layers == (std::vector<int32_t>{5, 11, 17, 23, 29, 35, 41, 48}));
  }
}

int verify_real_gguf(const std::string& path) {
  const auto doc = GgufDocument::open(path);
  const auto arch = doc.kv_string("general.architecture");
  if (!arch) {
    std::cerr << "FAIL: missing general.architecture in " << path << '\n';
    return 1;
  }
  if (*arch == "inkling2_loop" || *arch == "inkling2") {
    const auto w = bind_vellum_model_weights(doc);
    std::cout << "GGUF_VELLUM_BIND_PASS arch=" << *arch
              << " path=" << path
              << " tensors=" << w.bound_tensor_count << "/" << doc.tensors().size()
              << " layers=" << w.layers.size()
              << " visits=" << w.config.arch.n_visits
              << " ragged=" << (w.config.arch.has_ragged_experts ? 1 : 0)
              << " max_experts=" << w.config.arch.n_experts
              << " mixa_padded_layers=" << w.mixa_padded_down_layers
              << " stored_down_inter=" << w.config.arch.stored_down_inter
              << " total_weight_bytes=" << w.total_weight_bytes << '\n';
    return 0;
  }
  if (*arch == "dflash") {
    const auto w = bind_vellum_dspark_weights(doc);
    std::cout << "GGUF_DSPARK_BIND_PASS path=" << path
              << " tensors=" << w.bound_tensor_count << "/" << doc.tensors().size()
              << " layers=" << w.layers.size()
              << " markov_ctx=" << (w.config.has_markov_context ? 1 : 0)
              << " total_weight_bytes=" << w.total_weight_bytes << '\n';
    return 0;
  }
  std::cerr << "FAIL: unsupported architecture '" << *arch << "' in " << path << '\n';
  return 1;
}

}  // namespace

int main(int argc, char** argv) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string_view(argv[i]) == "--gguf") {
      return verify_real_gguf(argv[i + 1]);
    }
  }
  test_synthetic_vellum_in_memory_and_mixa_1280();
  test_synthetic_dspark_v1_and_v2();
  test_synthetic_inkling2_ragged_and_inkwell_dspark();
  test_malformed_gguf_refusals();
  std::cout << "VELLUM_GGUF_LOADER_PASS all=4\n";
  return 0;
}
