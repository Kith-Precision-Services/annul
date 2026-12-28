// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// A tiny in-memory Muse Glimmer model with the real head dims, for the engine's test and the serve's.
#pragma once

#include "kps/keel/muse_glimmer_engine.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace kps::keel::muse_test {

inline uint16_t f32_to_bf16(float f) {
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

inline StTensor make_bf16_rand(const std::string& name, std::vector<int64_t> shape, DetRng& rng, float scale) {
  size_t n = 1;
  for (int64_t d : shape) n *= static_cast<size_t>(d);
  StTensor t{name, std::move(shape), std::vector<uint8_t>(n * 2u)};
  uint16_t* dst = reinterpret_cast<uint16_t*>(t.bytes.data());
  for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(rng.next_normal(scale));
  return t;
}

inline StTensor make_bf16_const(const std::string& name, std::vector<int64_t> shape, float val) {
  size_t n = 1;
  for (int64_t d : shape) n *= static_cast<size_t>(d);
  StTensor t{name, std::move(shape), std::vector<uint8_t>(n * 2u)};
  uint16_t* dst = reinterpret_cast<uint16_t*>(t.bytes.data());
  const uint16_t bv = f32_to_bf16(val);
  for (size_t i = 0; i < n; ++i) dst[i] = bv;
  return t;
}

inline std::vector<uint8_t> serialize_safetensors(const std::vector<StTensor>& ts) {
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

inline void build_synthetic_muse(MuseGlimmerArchConfig& arch, std::vector<uint8_t>& blob, int32_t vocab = 128) {
  arch = MuseGlimmerArchConfig{};
  arch.dim = 128;
  arch.intermediate_size = 256;
  arch.n_layers = 4;
  arch.n_heads = 16;
  arch.n_kv_heads = 1;
  arch.head_dim = 128;  // Exact 16:1 GQA head_dim=128 -> exercises hardware FP16 WMMA attention!
  arch.vocab_size = vocab;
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

// A tiny DFlash-2 assistant for the model above, written where load_dflash2_dir can read it.
inline std::filesystem::path write_tiny_assistant(int32_t window, int32_t vocab = 128, int32_t n_layers = 2) {
  const auto dir = std::filesystem::temp_directory_path() /
                   ("muse-tiny-assistant-" + std::to_string(::getpid()) + "-" + std::to_string(n_layers));
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "config.json") <<
      R"({"hidden_size":128,"intermediate_size":256,"num_hidden_layers":)" << n_layers
      << R"(,"num_attention_heads":4,"num_key_value_heads":1,"head_dim":128,"rms_norm_eps":1e-5,"vocab_size":)"
      << vocab << R"(,"sliding_window":)" << window << R"(,)"
      R"("rope_parameters":{"rope_theta":500000.0},"dflash_config":{"block_size":16,"mask_token_id":5,)"
      R"("target_layer_ids":[1,3]}})";
  DetRng rng(7ull);
  std::vector<StTensor> t;
  t.push_back(make_bf16_rand("fc.weight", {128, 256}, rng, 0.05f));
  t.push_back(make_bf16_const("hidden_norm.weight", {128}, 1.0f));
  t.push_back(make_bf16_const("norm.weight", {128}, 1.0f));
  for (int l = 0; l < n_layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    t.push_back(make_bf16_const(p + "input_layernorm.weight", {128}, 1.0f));
    t.push_back(make_bf16_const(p + "post_attention_layernorm.weight", {128}, 1.0f));
    t.push_back(make_bf16_const(p + "self_attn.q_norm.weight", {128}, 1.0f));
    t.push_back(make_bf16_const(p + "self_attn.k_norm.weight", {128}, 1.0f));
    t.push_back(make_bf16_rand(p + "self_attn.q_proj.weight", {512, 128}, rng, 0.05f));
    t.push_back(make_bf16_rand(p + "self_attn.k_proj.weight", {128, 128}, rng, 0.05f));
    t.push_back(make_bf16_rand(p + "self_attn.v_proj.weight", {128, 128}, rng, 0.05f));
    t.push_back(make_bf16_rand(p + "self_attn.o_proj.weight", {128, 512}, rng, 0.05f));
    t.push_back(make_bf16_rand(p + "mlp.gate_proj.weight", {256, 128}, rng, 0.05f));
    t.push_back(make_bf16_rand(p + "mlp.up_proj.weight", {256, 128}, rng, 0.05f));
    t.push_back(make_bf16_rand(p + "mlp.down_proj.weight", {128, 256}, rng, 0.05f));
  }
  const auto blob = serialize_safetensors(t);
  std::ofstream(dir / "model.safetensors", std::ios::binary)
      .write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
  return dir;
}

// A process may open an AMD card once, so there each engine runs in a child of its own.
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

// The same for a whole test, where a red one does not keep the next from running: it is counted, and all_tests_ran() says so.
inline int g_red_tests = 0;
template <typename Fn>
void on_its_own(Fn&& fn) {
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || (defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE)
  std::fflush(nullptr);
  const pid_t pid = ::fork();
  assert(pid >= 0);
  if (pid == 0) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);  // what passed before a red line is still said
    fn();
    std::fflush(nullptr);
    _exit(0);
  }
  int status = 0;
  assert(::waitpid(pid, &status, 0) == pid);
  if (WIFEXITED(status) && WEXITSTATUS(status) == 0) return;
  ++g_red_tests;
  std::printf("[RED] the test above did not end well (status %d)\n", status);
#else
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  fn();
#endif
}
[[nodiscard]] inline int all_tests_ran() {
  if (g_red_tests > 0) std::printf("%d RED\n", g_red_tests);
  return g_red_tests > 0 ? 1 : 0;
}

}  // namespace kps::keel::muse_test
