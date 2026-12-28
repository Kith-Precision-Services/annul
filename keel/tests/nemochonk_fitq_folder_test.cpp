// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// FITQ 2.0 folders: the fq5 / fq6 / fq3p5 decoders against the format's own reference reader, a tiny
// two-sided Mistral 5 folder walked by the backend and by the CPU reference engine, and what the
// reader refuses.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "kps/keel/nemochonk_aql_engine.hpp"

#include "nemochonk_fitq_walk.hpp"

#include <unistd.h>

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <sstream>

using namespace kps::keel;
using namespace kps::keel::nemochonk_test;

namespace {

uint64_t fnv(const std::vector<uint8_t>& v) {
  uint64_t h = 1469598103934665603ull;
  for (const uint8_t b : v) h = (h ^ b) * 1099511628211ull;
  return h;
}

// 64 tiles of words from one LCG. The digests are of the unsigned values that the FITQ 2.0 reference
// reader (reader2/fitq_codec.py, decode_rings) decodes from the same words.
void test_codes_match_the_reference_reader() {
  struct Want {
    uint8_t code;
    uint64_t seed, digest;
    uint32_t zero;  // what the signed byte is short of the unsigned value
  };
  for (const Want w : {Want{3u, 35u, 0x36e290b472d6ba7bull, 21u}, Want{5u, 50u, 0xb67c2eaf2cd58ec4ull, 128u},
                       Want{6u, 60u, 0xebe5fbe227861c75ull, 128u}}) {
    const uint32_t W = muse_fitq2::expected_tile_words(w.code);
    uint64_t x = w.seed;
    std::vector<uint32_t> words(64u * W);
    for (auto& v : words) {
      x = x * 6364136223846793005ull + 1442695040888963407ull;
      v = static_cast<uint32_t>(x >> 32);
    }
    std::vector<uint8_t> q(64u * 256u);
    for (size_t t = 0; t < 64u; ++t) {
      int8_t i8[256];
      muse_fitq2::decode_tile_i8_host(w.code, words.data() + t * W, i8);
      for (size_t i = 0; i < 256u; ++i) q[t * 256u + i] = static_cast<uint8_t>(i8[i] + static_cast<int32_t>(w.zero));
    }
    assert(fnv(q) == w.digest);
  }
  std::printf("  ok  fq3p5, fq5 and fq6 decode as the reference reader does\n");
}

// ----- a tiny FITQ 2.0 folder -----

struct TinyFolder {
  static constexpr int D = 256, kHeads = 20, kGdpHeads = 4, kIdxHeads = 8, kLatent = 128, kHidden = 256;
  static constexpr int kExperts = 24, kTopK = 4, kFfn = 512, kVocab = 512, kShared = 384;

  std::mt19937 rng{20261227u};
  std::vector<uint8_t> data;
  std::ostringstream header, records;
  bool first_t = true, first_r = true;
  std::string sign_flip;  // a planted fault: this sign vector is written as zeros

  void tensor(const std::string& name, const char* dtype, const std::vector<int>& shape, const void* p, size_t n) {
    header << (first_t ? "" : ",") << '"' << name << "\":{\"dtype\":\"" << dtype << "\",\"shape\":[";
    for (size_t i = 0; i < shape.size(); ++i) header << (i ? "," : "") << shape[i];
    header << "],\"data_offsets\":[" << data.size() << ',' << data.size() + n << "]}";
    first_t = false;
    const auto* b = static_cast<const uint8_t*>(p);
    data.insert(data.end(), b, b + n);
    while (data.size() % 256u) data.push_back(0u);
  }
  void record(const std::string& name, const std::string& body) {
    records << (first_r ? "" : ",") << '"' << name << "\":{" << body << '}';
    first_r = false;
  }
  std::vector<float> randf(size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
  }
  void bf16(const std::string& name, const std::vector<int>& shape, float lo, float hi, bool f32 = false) {
    size_t n = 1;
    for (const int s : shape) n *= static_cast<size_t>(s);
    const auto v = randf(n, lo, hi);
    if (f32) {
      tensor(name, "F32", shape, v.data(), n * 4u);
    } else {
      std::vector<uint16_t> h(n);
      for (size_t i = 0; i < n; ++i) {
        uint32_t w;
        std::memcpy(&w, &v[i], 4);
        h[i] = static_cast<uint16_t>(w >> 16u);
      }
      tensor(name, "BF16", shape, h.data(), n * 2u);
    }
    record(name, "\"kind\":\"exact\"");
  }
  void signs(const std::string& name, int n) {
    std::vector<uint32_t> w(static_cast<size_t>(n) / 32u);
    for (auto& x : w) x = (name == sign_flip) ? 0u : static_cast<uint32_t>(rng());
    tensor(name + ".signs", "U32", {n / 32}, w.data(), w.size() * 4u);
    record(name, "\"kind\":\"signs\",\"n\":" + std::to_string(n) + ",\"block\":128,\"parts\":{\"bits\":\"" + name +
                     ".signs\"}");
  }
  void packed(const std::string& name, const char* code, int rows, int cols, const std::string& sign_in,
              bool two_sided = true) {
    const std::string c(code);
    const uint32_t W = (c == "fq3p5") ? 28u : (c == "fq5") ? 40u : 48u;
    const char* unit = (c == "fq3p5") ? "0.14546477794647217" : (c == "fq5") ? "0.033017490059137344" : "0.0354977548122406";
    std::vector<uint32_t> st(static_cast<size_t>(rows / 16) * (cols / 16) * W);
    for (auto& x : st) x = static_cast<uint32_t>(rng());
    tensor(name + ".streams", "U32", {cols / 16, rows / 16, static_cast<int>(W)}, st.data(), st.size() * 4u);
    const float s = 1.0f / std::sqrt(static_cast<float>(cols));
    const auto sr = randf(static_cast<size_t>(rows), 0.5f * s, 1.5f * s);
    tensor(name + ".s_row", "F32", {rows}, sr.data(), sr.size() * 4u);
    std::string parts = "\"streams\":\"" + name + ".streams\",\"s_row\":\"" + name + ".s_row\"";
    if (two_sided) {
      std::vector<uint32_t> w(static_cast<size_t>(rows) / 32u);
      for (auto& x : w) x = (name + ".out_signs" == sign_flip) ? 0u : static_cast<uint32_t>(rng());
      tensor(name + ".out_signs", "U32", {rows / 32}, w.data(), w.size() * 4u);
      parts += ",\"out_signs\":\"" + name + ".out_signs\"";
    }
    record(name, "\"kind\":\"packed\",\"code\":\"" + c + "\",\"tile_order\":\"input_major\",\"unit\":" + unit +
                     ",\"rot_in\":128,\"rot_out\":" + (two_sided ? "128" : "1") + ",\"sign_in\":\"" + sign_in +
                     "\",\"shape\":[" + std::to_string(rows) + "," + std::to_string(cols) + "],\"parts\":{" + parts + "}");
  }
  void connection(const std::string& p) {
    bf16(p + ".reader.read_logit", {3}, -1.0f, 1.0f);
    bf16(p + ".writer.write_logit", {3}, -1.0f, 1.0f);
    bf16(p + ".writer.discount.retention_logit", {3}, -1.0f, 3.0f);
  }
  void gdp(const std::string& l) {
    const std::string a = l + "attention.", in = "S." + l + "in", out = "S." + l + "wo";
    connection(l + "attention_connection");
    bf16(l + "attention_norm.weight", {D}, 0.8f, 1.2f);
    signs(in, D);
    signs(out, kGdpHeads * 64);
    packed(a + "wq.weight", "fq5", kGdpHeads * 128, D, in);
    packed(a + "wk.weight", "fq5", 3 * kGdpHeads * 128, D, in);
    packed(a + "wv.weight", "fq5", 3 * kGdpHeads * 64, D, in);
    packed(a + "wo.weight", "fq5", D, kGdpHeads * 64, out);
    packed(a + "wo_gate.weight", "fq5", kGdpHeads * 64, D, in);
    bf16(a + "w_decay.weight", {kGdpHeads, D}, -0.05f, 0.05f);
    bf16(a + "w_beta.weight", {3 * kGdpHeads, D}, -0.05f, 0.05f);
    bf16(a + "q_conv1d.weight", {kGdpHeads * 128, 4}, -0.6f, 0.6f);
    bf16(a + "k_conv1d.weight", {3 * kGdpHeads * 128, 4}, -0.6f, 0.6f);
    bf16(a + "v_conv1d.weight", {3 * kGdpHeads * 64, 4}, -0.6f, 0.6f);
    bf16(a + "decay.A_log", {kGdpHeads}, -3.0f, 0.5f);
    bf16(a + "decay.dt_bias", {kGdpHeads}, -3.0f, 1.0f);
    bf16(a + "o_norm.weight", {kGdpHeads * 64}, 0.8f, 1.2f);
  }
  void dsa(const std::string& l, bool exact) {
    const std::string a = l + "attention.", in = "S." + l + "in", out = "S." + l + "wo", iq = "S." + l + "iq";
    if (!exact) connection(l + "attention_connection");
    bf16(l + "attention_norm.weight", {D}, 0.8f, 1.2f);
    const int Q = kHeads * 256;
    if (exact) {
      const float s = 1.7f / std::sqrt(static_cast<float>(D));
      bf16(a + "wq.weight", {Q, D}, -s, s);
      bf16(a + "wk.weight", {256, D}, -s, s);
      bf16(a + "wv.weight", {256, D}, -s, s);
      bf16(a + "wo.weight", {D, Q}, -s, s);
      bf16(a + "indexer.wq_b.weight", {kIdxHeads * 128, D}, -s, s);
    } else {
      signs(in, D);
      signs(out, Q);
      signs(iq, D);
      packed(a + "wq.weight", "fq5", Q, D, in);
      packed(a + "wk.weight", "fq5", 256, D, in);
      packed(a + "wv.weight", "fq5", 256, D, in);
      packed(a + "wo.weight", "fq5", D, Q, out);
      packed(a + "indexer.wq_b.weight", "fq6", kIdxHeads * 128, D, iq);
    }
    bf16(a + "indexer.wk.weight", {128, D}, -0.1f, 0.1f);
    bf16(a + "indexer.weights_proj.weight", {kIdxHeads, D}, -0.1f, 0.1f);
    bf16(a + "indexer.q_input_norm.weight", {D}, 0.8f, 1.2f);
    bf16(a + "indexer.q_input_norm.bias", {D}, -0.1f, 0.1f);
    bf16(a + "indexer.k_norm.weight", {128}, 0.8f, 1.2f);
    bf16(a + "indexer.k_norm.bias", {128}, -0.1f, 0.1f);
  }
  void moe(const std::string& l, bool mtp) {
    if (!mtp) {
      connection(l + "ffn_connection");
      bf16(l + "shortcut_moe_pre_norm.weight", {D}, 0.8f, 1.2f);
      bf16(l + "shortcut_moe_reader.read_logit", {3}, -1.0f, 1.0f);
    }
    bf16(l + "ffn_norm.weight", {D}, 0.8f, 1.2f);
    bf16(l + "gate.weight", {kExperts, D}, -0.2f, 0.2f);
    bf16(l + "router_biases", {kExperts}, -0.2f, 0.2f, /*f32=*/true);
    bf16(l + "routed_expert_norm.weight", {kLatent}, 0.8f, 1.2f);
    if (mtp) {
      const float s = 1.7f / std::sqrt(static_cast<float>(D));
      bf16(l + "routed_expert_down_proj.weight", {kLatent, D}, -s, s);
      bf16(l + "routed_expert_up_proj.weight", {D, kLatent}, -s, s);
      bf16(l + "shared_experts.w1.weight", {kShared, D}, -s, s);
      bf16(l + "shared_experts.w2.weight", {D, kShared}, -s, s);
      for (int e = 0; e < kExperts; ++e) {
        for (const auto& [leaf, r, c] : {std::tuple{"w1", kHidden, kLatent}, std::tuple{"w2", kLatent, kHidden}}) {
          std::vector<uint8_t> w(static_cast<size_t>(r) * c / 2), s8(static_cast<size_t>(r) * c / 32);
          for (auto& x : w) x = static_cast<uint8_t>(rng());
          for (auto& x : s8) x = static_cast<uint8_t>(119u + rng() % 4u);
          const std::string n = l + "experts." + std::to_string(e) + "." + leaf + ".weight";
          tensor(n, "U8", {r, c / 2}, w.data(), w.size());
          tensor(n + "_scale", "U8", {r, c / 32}, s8.data(), s8.size());
          record(n, "\"kind\":\"exact\"");
          record(n + "_scale", "\"kind\":\"exact\"");
        }
      }
      return;
    }
    signs("S." + l + "ld", D);
    signs("S." + l + "lu", kLatent);
    signs("S." + l + "s1", D);
    signs("S." + l + "s2", kShared);
    packed(l + "routed_expert_down_proj.weight", "fq5", kLatent, D, "S." + l + "ld");
    packed(l + "routed_expert_up_proj.weight", "fq5", D, kLatent, "S." + l + "lu");
    packed(l + "shared_experts.w1.weight", "fq5", kShared, D, "S." + l + "s1");
    packed(l + "shared_experts.w2.weight", "fq5", D, kShared, "S." + l + "s2");
    signs("S." + l + "gu", kLatent);
    // Dead neurons leave a layer at a time: here the first layer's experts keep half their hidden width.
    const int kept = (l == "layers.3.") ? kHidden / 2 : kHidden;
    for (int e = 0; e < kExperts; ++e) {
      const std::string x = l + "experts." + std::to_string(e);
      signs("S." + x, kept);
      packed(x + ".gate_up", "fq3p5", kept, kLatent, "S." + l + "gu");
      packed(x + ".down", "fq3p5", kLatent, kept, "S." + x);
    }
  }

  void write(const std::filesystem::path& dir) {
    bf16("tok_embeddings.weight", {kVocab, D}, -1.0f, 1.0f);
    bf16("norm.weight", {D}, 0.8f, 1.2f);
    bf16("wide_residual_readout.read_logit", {3}, -1.0f, 1.0f);
    signs("S.head", D);
    packed("output.weight", "fq6", kVocab, D, "S.head", /*two_sided=*/false);
    gdp("layers.0.");
    connection("layers.1.ffn_connection");
    bf16("layers.1.ffn_norm.weight", {D}, 0.8f, 1.2f);
    signs("S.f1", D);
    signs("S.f2", kFfn);
    packed("layers.1.ffn.ffn.w1.weight", "fq5", kFfn, D, "S.f1");
    packed("layers.1.ffn.ffn.w2.weight", "fq5", D, kFfn, "S.f2");
    gdp("layers.2.");
    dsa("layers.3.", false);
    moe("layers.3.", false);
    gdp("layers.5.");
    moe("layers.5.", false);
    dsa("mtp_layers.0.", true);
    moe("mtp_layers.0.", true);
    const float s = 1.7f / std::sqrt(2.0f * D);
    bf16("mtp_linear.weight", {D, 2 * D}, -s, s);
    bf16("mtp_norm_e.weight", {D}, 0.8f, 1.2f);
    bf16("mtp_norm_h.weight", {D}, 0.8f, 1.2f);
    bf16("mtp_norm.weight", {D}, 0.8f, 1.2f);

    std::filesystem::create_directories(dir);
    std::string h = "{" + header.str() + "}";
    while ((h.size() + 8u) % 256u) h.push_back(' ');
    const uint64_t hl = h.size();
    const auto shard = dir / "model-00001-of-00001.safetensors";
    std::ofstream f(shard, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hl), 8);
    f << h;
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    f.close();
    std::ofstream(dir / "fitq_manifest.json")
        << "{\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\",\"meta\":{\"partial\":null,\"shards\":[{"
        << "\"file\":\"" << shard.filename().string() << "\",\"bytes\":" << std::filesystem::file_size(shard)
        << "}]},\"tensors\":{" << records.str() << "}}";
    std::ofstream(dir / "config.json")
        << "{\"model_type\":\"mistral_large5\",\"hidden_size\":" << D << ",\"max_position_embeddings\":4096"
        << ",\"num_attention_heads\":" << kHeads << ",\"num_key_value_heads\":1,\"head_dim\":256,\"rms_norm_eps\":1e-5"
        << ",\"indexer_norm_eps\":1e-6,\"index_n_heads\":" << kIdxHeads << ",\"index_head_dim\":128,\"index_topk\":300"
        << ",\"num_residual_streams\":3,\"linear_num_key_heads\":" << kGdpHeads
        << ",\"linear_num_value_heads\":" << kGdpHeads
        << ",\"linear_key_head_dim\":128,\"linear_value_head_dim\":64,\"linear_conv_kernel_dim\":4"
        << ",\"linear_num_householder\":3,\"linear_decay_lower_bound\":-20.0,\"n_routed_experts\":" << kExperts
        << ",\"num_experts_per_tok\":" << kTopK << ",\"n_shared_experts\":1,\"moe_latent_size\":" << kLatent
        << ",\"routed_scaling_factor\":3.16,\"activation_tanh_clamp_scale\":16.0,\"router_bias_space\":\"logit\""
        << ",\"wide_residual_max_forget\":0.1,\"layer_types\":[\"gdp_only\",\"dense_ffn\",\"gdp_only\",\"dsa_moe\",\"gdp_moe\"]"
        << ",\"checkpoint_layer_ids\":[0,1,2,3,5]"
        << ",\"quantization_config\":{\"quant_method\":\"fitq\",\"version\":\"2.0\"}}";
  }
};

struct TempDir {
  std::filesystem::path path;
  TempDir() {
    path = std::filesystem::temp_directory_path() / ("annul-fitq-" + std::to_string(::getpid()));
    std::filesystem::remove_all(path);
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

double worst_gap(const std::vector<float>& got, const std::vector<float>& want) {
  assert(got.size() == want.size() && !got.empty());
  double peak = 0.0, gap = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    assert(std::isfinite(got[i]));
    peak = std::max(peak, std::fabs(static_cast<double>(want[i])));
    gap = std::max(gap, std::fabs(static_cast<double>(got[i]) - want[i]));
  }
  assert(peak > 0.0);
  return gap / peak;
}

std::vector<WalkStep> backend_walk(const std::string& folder, NemoChonkInitOptions opts = {}) {
  opts.max_ctx = 512;
  opts.max_batch = 128;
  opts.max_slots = 3;
  opts.kv_quant = tq_kv::VellumKvQuantMode::FP16;
  std::string err;
  auto w = walk<NemoChonkAqlEngine>(folder, opts, err);
  if (w.empty()) std::fprintf(stderr, "backend walk: %s\n", err.c_str());
  assert(!w.empty());
  return w;
}

void test_backend_walks_as_the_reference_does() {
  TempDir dir;
  TinyFolder().write(dir.path / "true");
  std::string err;
  const auto want = host_walk((dir.path / "true").string(), err);
  if (want.empty()) std::fprintf(stderr, "host walk: %s\n", err.c_str());
  assert(!want.empty());
  const auto got = backend_walk((dir.path / "true").string());
  assert(got.size() == want.size());
  double worst = 0.0;
  for (size_t i = 0; i < want.size(); ++i) {
    const double g = worst_gap(got[i].logits, want[i].logits);
    std::printf("      %-28s gap %.2e of the peak\n", want[i].name.c_str(), g);
    worst = std::max(worst, g);
  }
  assert(worst < 2e-2);

  // The comparison has to see each kind of sign vector: one missing must move the logits.
  for (const char* lost : {"layers.0.attention.wv.weight.out_signs", "layers.3.attention.wq.weight.out_signs",
                           "S.layers.5.experts.3", "layers.5.experts.3.gate_up.out_signs",
                           "layers.5.experts.3.down.out_signs", "S.head"}) {
    TinyFolder t;
    t.sign_flip = lost;
    const auto p = dir.path / "fault";
    std::filesystem::remove_all(p);
    t.write(p);
    const auto bad = backend_walk(p.string());
    double g = 0.0;
    for (size_t i = 0; i < want.size(); ++i) g = std::max(g, worst_gap(bad[i].logits, want[i].logits));
    if (g <= 5.0 * worst) std::fprintf(stderr, "a lost %s moves the logits by only %.2e\n", lost, g);
    assert(g > 5.0 * worst);
  }
  std::printf("  ok  a two-sided folder walks as the CPU reference does\n");
}

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
// With the CPU's matrix units and the Neural Engine beside the GPU the model is the same model: the
// first step reads 40 tokens, which with blocks of 48 are handed out. And it gives the same bits again,
// also from the products that were kept.
void test_helpers_read_the_same_model() {
  if (!neural_engine::available()) {
    std::printf("  --  no Neural Engine here: reading helpers not tested\n");
    return;
  }
  TempDir dir;
  TinyFolder().write(dir.path / "true");
  const std::string folder = (dir.path / "true").string();
  NemoChonkInitOptions opts{};
  opts.reading_helper_tokens = 48;
  opts.reading_helper_dir = (dir.path / "kept").string();
  std::string err;
  const auto want = host_walk(folder, err);
  const auto alone = backend_walk(folder);
  double gpu = 0.0;
  for (size_t i = 0; i < want.size(); ++i) gpu = std::max(gpu, worst_gap(alone[i].logits, want[i].logits));
  // The CPU's part is exact. The Neural Engine adds in halves, which for matrices as small as these is
  // ten times coarser than at a real model's size.
  for (const bool neural : {false, true}) {
    opts.reading_helper_neural = neural;
    const auto got = backend_walk(folder, opts), again = backend_walk(folder, opts);
    assert(!want.empty() && got.size() == want.size() && again.size() == want.size());
    double worst = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
      worst = std::max(worst, worst_gap(got[i].logits, want[i].logits));
      assert(std::memcmp(got[i].logits.data(), again[i].logits.data(), got[i].logits.size() * sizeof(float)) == 0);
    }
    std::printf("      worst gap %.2e of the peak with %s, %.2e without\n", worst, neural ? "both helpers" : "the CPU", gpu);
    assert(worst < (neural ? 3.0 : 1.1) * gpu);  // a forgotten half unit gives 30 times as much
    // They did take part: other sums, so not the bits of the GPU alone.
    assert(std::memcmp(got[0].logits.data(), alone[0].logits.data(), got[0].logits.size() * sizeof(float)) != 0);
  }
  std::printf("  ok  the helpers read the same model, and the same bits twice\n");

  // Three blocks at once, the last one not full, against the GPU alone.
  {
    NemoChonkInitOptions three = opts, plain{};
    three.reading_helper_neural = false;
    three.max_ctx = plain.max_ctx = 512;
    three.max_batch = plain.max_batch = 128;
    NemoChonkAqlEngine with, without;
    assert(with.init(three, err) && with.load_model(folder, err) && without.init(plain, err) && without.load_model(folder, err));
    std::vector<int32_t> toks(120), am;
    for (int32_t i = 0; i < 120; ++i) toks[static_cast<size_t>(i)] = (i * 37 + 5) % TinyFolder::kVocab;
    std::vector<float> a, b;
    assert(with.forward_trunk(toks, 1, am, &a, err) && without.forward_trunk(toks, 1, am, &b, err));
    const double g = worst_gap(a, b);
    std::printf("      three blocks: %.2e of the peak from the GPU alone\n", g);
    assert(g > 0.0 && g < 1.5 * gpu);
  }

  // Two pieces under way at once, half a block apart, and again behind them, where the sparse attention
  // has to choose its places: what the GPU alone gives, reading one after the other.
  {
    NemoChonkInitOptions pairs = opts, plain{};
    pairs.reading_helper_neural = false;
    pairs.reading_helper_pairs = true;
    pairs.max_ctx = plain.max_ctx = 1024;
    pairs.max_batch = plain.max_batch = 128;
    NemoChonkInitOptions single = pairs;  // the same helpers, one piece after the other
    single.reading_helper_pairs = false;
    NemoChonkAqlEngine with, without, one;
    assert(with.init(pairs, err) && with.load_model(folder, err) && without.init(plain, err) && without.load_model(folder, err) &&
           one.init(single, err) && one.load_model(folder, err));
    auto text = [](int32_t from, int32_t n) {
      std::vector<int32_t> t(static_cast<size_t>(n));
      for (int32_t i = 0; i < n; ++i) t[static_cast<size_t>(i)] = ((from + i) * 37 + (from + i) * (from + i)) % TinyFolder::kVocab;
      return t;
    };
    std::vector<int32_t> am;
    std::vector<std::vector<float>> first;
    for (int again = 0; again < 3; ++again) {
      with.reset_state();
      without.reset_state();
      one.reset_state();
      int32_t at = 0, step = 0;
      double worst = 0.0, usual = 0.0;
      for (const int32_t n : {256, 240, 1, 1, 200, 1}) {  // the second pair ends short; 200 is a pair too
        std::vector<float> a, b;
        const auto t = text(at, n);
        if (!with.forward_trunk(t, 1, am, &a, err)) std::fprintf(stderr, "pair: %s\n", err.c_str());
        assert(!a.empty() && without.forward_trunk(t, 1, am, &b, err));
        assert(with.pos() == without.pos());
        worst = std::max(worst, worst_gap(a, b));
        std::vector<float> c;
        assert(one.forward_trunk(t, 1, am, &c, err));
        usual = std::max(usual, worst_gap(c, b));
        if (again == 0) first.push_back(a);
        else assert(std::memcmp(a.data(), first[static_cast<size_t>(step)].data(), a.size() * sizeof(float)) == 0);
        at += n;
        ++step;
      }
      if (again == 0) std::printf("      pairs: worst %.2e of the peak from the GPU alone, one by one %.2e\n", worst, usual);
      assert(worst > 0.0 && worst < 2.0 * usual);
    }
    std::printf("  ok  two pieces read at once are the same text, and the same bits every time\n");

    pairs.reading_helper_fail_after = 1;
    NemoChonkAqlEngine failing;
    assert(failing.init(pairs, err) && failing.load_model(folder, err));
    std::vector<float> a;
    assert(failing.forward_trunk(text(0, 256), 1, am, &a, err));
    assert(!failing.forward_trunk(text(256, 256), 1, am, &a, err) && err.find("as the test asked") != std::string::npos);
    failing.reset_state();
    assert(failing.forward_trunk(text(0, 8), 1, am, &a, err));
    std::printf("  ok  a helper that fails ends both pieces, and the engine goes on\n");
  }

  // A helper that fails is an error of that piece, not a hang, and not of the next.
  opts.reading_helper_fail_after = 1;
  opts.max_ctx = 512;
  opts.max_batch = 128;
  NemoChonkAqlEngine eng;
  assert(eng.init(opts, err) && eng.load_model(folder, err));
  std::vector<int32_t> toks(64), am;
  for (int32_t i = 0; i < 64; ++i) toks[static_cast<size_t>(i)] = (i * 37 + 5) % TinyFolder::kVocab;
  std::vector<float> good, bad, few;
  assert(eng.forward_trunk(toks, 1, am, &good, err));
  assert(!eng.forward_trunk(toks, 1, am, &bad, err) && err.find("as the test asked") != std::string::npos);
  eng.reset_state();
  assert(eng.forward_trunk(std::span<const int32_t>(toks.data(), 8), 1, am, &few, err));
  std::printf("  ok  a helper that fails is reported, and the engine goes on\n");
}
#endif

void test_refusals() {
  TempDir dir;
  TinyFolder().write(dir.path);
  auto edit = [&](const char* file, const std::string& from, const std::string& to) {
    std::ifstream in(dir.path / file, std::ios::binary);
    std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    const auto at = s.find(from);
    assert(at != std::string::npos);
    s.replace(at, from.size(), to);
    std::ofstream(dir.path / file, std::ios::binary) << s;
  };
  auto refuses = [&](const char* word) {
    try {
      (void)NemoChonkFitqFolder::open(dir.path);
    } catch (const std::exception& e) {
      if (std::string(e.what()).find(word) == std::string::npos) std::fprintf(stderr, "refused with: %s\n", e.what());
      return std::string(e.what()).find(word) != std::string::npos;
    }
    return false;
  };
  (void)NemoChonkFitqFolder::open(dir.path);
  edit("fitq_manifest.json", "\"partial\":null", "\"partial\":true");
  assert(refuses("partial"));
  edit("fitq_manifest.json", "\"partial\":true", "\"partial\":null");
  edit("fitq_manifest.json", "\"code\":\"fq5\"", "\"code\":\"fq4\"");
  assert(refuses("fq4"));
  edit("fitq_manifest.json", "\"code\":\"fq4\"", "\"code\":\"fq5\"");
  edit("config.json", "\"gdp_only\"", "\"gdp_what\"");
  assert(refuses("gdp_what"));
  edit("config.json", "\"gdp_what\"", "\"gdp_only\"");
  std::filesystem::resize_file(dir.path / "model-00001-of-00001.safetensors", 4096);
  assert(refuses("full size"));

  // A reader that cannot undo the output rotation must not take a two-sided blob.
  muse_fitq2::Fitq2TensorHeader h{};
  muse_fitq2::Fitq2BlobLayout lay{};
  std::memcpy(h.magic, "FTQ2", 4);
  h.code_id = 5u;
  h.kS = 20u;
  h.L = 32u;
  h.tile_words = 40u;
  h.rows = h.cols = 128u;
  h.flags = muse_fitq2::kFitq2FlagHasSuhHad128 | muse_fitq2::kFitq2FlagHasSvhHad128;
  const auto in = h;
  const auto* p = reinterpret_cast<const uint8_t*>(&in);
  assert(muse_fitq2::parse_fitq2_header_any(p, SIZE_MAX, h, lay));
  assert(!muse_fitq2::parse_fitq2_header(p, SIZE_MAX, h, lay));
  std::printf("  ok  what cannot be served truthfully is refused by name\n");
}

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
// Which pairs of an expert are read together decides how they round, so the sort must keep the order of
// the text. The threads that place the pairs race; only many pairs over many turns show it.
void test_pairs_stand_in_the_order_of_the_text() {
  constexpr int32_t kRows = 256, kPick = 10, kE = 512, kPairs = kRows * kPick;
  catalyst_metal::MetalDevice dev;
  catalyst_metal::MetalModule mod;
  std::string err;
  assert(dev.init(0, err) && mod.load_default_directory(dev, err));
  const auto* sort = mod.find("k_ncm_moe_group_sort");
  assert(sort != nullptr);
  catalyst_metal::MetalUmaAlloc ids, w, off, row, slot, gw;
  for (auto* b : {&ids, &w, &row, &slot, &gw}) assert(dev.alloc_shared(kPairs * 4u, *b, err));
  assert(dev.alloc_shared((kE + 1) * 4u, off, err));
  auto* id = static_cast<int32_t*>(ids.host_ptr);
  auto* wt = static_cast<float*>(w.host_ptr);
  std::mt19937 rng(5u);
  for (int turn = 0; turn < 64; ++turn) {
    for (int32_t m = 0; m < kRows; ++m) {
      const int32_t from = static_cast<int32_t>(rng() % 24u);  // few experts, much shared
      for (int32_t k = 0; k < kPick; ++k) {
        id[m * kPick + k] = (from + 7 * k) % 97;
        wt[m * kPick + k] = static_cast<float>(m * kPick + k);
      }
    }
    catalyst_metal::MetalBurstBuilder burst(dev);
    assert(burst.begin(err) &&
           burst.push_args(*sort, 1u, 1u, 1u, 256u, 1u, 1u, true, err, ids.gpu_addr, w.gpu_addr, off.gpu_addr,
                           row.gpu_addr, slot.gpu_addr, gw.gpu_addr, kRows, kE, kPick) &&
           burst.submit_and_wait(err));
    const auto* o = static_cast<const int32_t*>(off.host_ptr);
    assert(o[0] == 0 && o[kE] == kPairs);
    for (int32_t e = 0; e < kE; ++e) {
      for (int32_t i = o[e], before = -1; i < o[e + 1]; ++i) {
        const int32_t at = static_cast<const int32_t*>(row.host_ptr)[i] * kPick + static_cast<const int32_t*>(slot.host_ptr)[i];
        assert(id[at] == e && at > before);
        assert(static_cast<const float*>(gw.host_ptr)[i] == wt[at]);
        before = at;
      }
    }
  }
  std::printf("  ok  an expert's pairs stand in the order of the text\n");
}
#endif

// One text gives one answer: the same pieces, again and again, to the last bit. The widths fall on each
// side of every kernel choice, and are wide enough that several pairs share an expert.
void test_the_same_text_gives_the_same_bits() {
  TempDir dir;
  TinyFolder().write(dir.path / "true");
  NemoChonkInitOptions opts{};
  opts.max_ctx = 512;
  opts.max_batch = 128;
  std::string err;
  NemoChonkAqlEngine eng;
  assert(eng.init(opts, err) && eng.load_model((dir.path / "true").string(), err));
  for (const int32_t width : {1, 4, 7, 16, 28, 60, 128}) {
    std::vector<std::vector<float>> first;
    for (int again = 0; again < 8; ++again) {
      eng.reset_state();
      for (int32_t at = 0, piece = 0; at + width <= 4 * std::max(width, 32); at += width, ++piece) {
        std::vector<int32_t> toks(static_cast<size_t>(width)), am;
        for (int32_t i = 0; i < width; ++i) toks[static_cast<size_t>(i)] = ((at + i) * 37 + (at + i) * (at + i)) % TinyFolder::kVocab;
        std::vector<float> lg;
        assert(eng.forward_trunk(toks, 1, am, &lg, err));
        if (again == 0) first.push_back(lg);
        else assert(std::memcmp(lg.data(), first[static_cast<size_t>(piece)].data(), lg.size() * sizeof(float)) == 0);
      }
    }
  }
  std::printf("  ok  the same text gives the same bits, in every width\n");
}

}  // namespace

int main() {
  std::printf("nemochonk_fitq_folder_test\n");
  test_codes_match_the_reference_reader();
  test_refusals();
  test_backend_walks_as_the_reference_does();
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  test_pairs_stand_in_the_order_of_the_text();
  test_helpers_read_the_same_model();
#endif
  test_the_same_text_gives_the_same_bits();
  std::printf("PASS\n");
  return 0;
}
