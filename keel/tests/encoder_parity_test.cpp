// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Synthetic unit tests for BERT-CLS, DistilBERT-SPLADE, and ModernBERT-Rank
// (validates GGUF binding + CPU reference + optional Catalyst-AQL gfx1151 parity),
// plus optional live-model CLI mode:
//   annul_encoder_parity_test --model <gguf> [--hsaco <hsaco>] [--text <s>]
//                             [--query <q> --doc <d>] [--gelu erf|tanh]

#include "kps/keel/encoder_engine.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace kps::keel::encoder;

namespace {

struct TinyGgufBuilder {
  std::vector<uint8_t> kv_bytes;
  std::vector<uint8_t> tensor_hdr;
  std::vector<uint8_t> tensor_data;
  uint64_t n_kv = 0;
  uint64_t n_tensors = 0;

  static void append_u32(std::vector<uint8_t>& b, uint32_t v) {
    const size_t o = b.size();
    b.resize(o + 4);
    std::memcpy(b.data() + o, &v, 4);
  }
  static void append_u64(std::vector<uint8_t>& b, uint64_t v) {
    const size_t o = b.size();
    b.resize(o + 8);
    std::memcpy(b.data() + o, &v, 8);
  }
  static void append_f32(std::vector<uint8_t>& b, float v) {
    const size_t o = b.size();
    b.resize(o + 4);
    std::memcpy(b.data() + o, &v, 4);
  }
  static void append_str(std::vector<uint8_t>& b, const std::string& s) {
    append_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
  }

  void kv_str(const std::string& k, const std::string& v) {
    append_str(kv_bytes, k);
    append_u32(kv_bytes, 8u);
    append_str(kv_bytes, v);
    ++n_kv;
  }
  void kv_u32(const std::string& k, uint32_t v) {
    append_str(kv_bytes, k);
    append_u32(kv_bytes, 4u);
    append_u32(kv_bytes, v);
    ++n_kv;
  }
  void kv_f32(const std::string& k, float v) {
    append_str(kv_bytes, k);
    append_u32(kv_bytes, 6u);
    append_f32(kv_bytes, v);
    ++n_kv;
  }

  void add_f32_tensor(const std::string& name, const std::vector<uint64_t>& dims,
                      const std::vector<float>& vals) {
    while ((tensor_data.size() % 32u) != 0u) tensor_data.push_back(0u);
    const uint64_t off = tensor_data.size();
    append_str(tensor_hdr, name);
    append_u32(tensor_hdr, static_cast<uint32_t>(dims.size()));
    for (uint64_t d : dims) append_u64(tensor_hdr, d);
    append_u32(tensor_hdr, 0u);  // F32
    append_u64(tensor_hdr, off);
    const size_t nbytes = vals.size() * 4u;
    const size_t o = tensor_data.size();
    tensor_data.resize(o + nbytes);
    std::memcpy(tensor_data.data() + o, vals.data(), nbytes);
    ++n_tensors;
  }

  void add_f16_tensor(const std::string& name, const std::vector<uint64_t>& dims,
                      const std::vector<float>& vals) {
    while ((tensor_data.size() % 32u) != 0u) tensor_data.push_back(0u);
    const uint64_t off = tensor_data.size();
    append_str(tensor_hdr, name);
    append_u32(tensor_hdr, static_cast<uint32_t>(dims.size()));
    for (uint64_t d : dims) append_u64(tensor_hdr, d);
    append_u32(tensor_hdr, 1u);  // F16
    append_u64(tensor_hdr, off);
    for (float v : vals) {
      const uint16_t h = f32_to_f16(v);
      tensor_data.push_back(static_cast<uint8_t>(h & 0xFFu));
      tensor_data.push_back(static_cast<uint8_t>((h >> 8u) & 0xFFu));
    }
    ++n_tensors;
  }

  std::vector<uint8_t> build() const {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    append_u32(out, 3u);
    append_u64(out, n_tensors);
    append_u64(out, n_kv);
    out.insert(out.end(), kv_bytes.begin(), kv_bytes.end());
    out.insert(out.end(), tensor_hdr.begin(), tensor_hdr.end());
    while ((out.size() % 32u) != 0u) out.push_back(0u);
    out.insert(out.end(), tensor_data.begin(), tensor_data.end());
    return out;
  }
};

std::vector<float> det_vec(size_t n, float scale, uint32_t seed) {
  std::vector<float> v(n);
  uint32_t s = seed;
  for (size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    const float u = static_cast<float>(static_cast<int32_t>(s >> 16) - 32768) / 32768.0f;
    v[i] = u * scale;
  }
  return v;
}

std::vector<float> ones_vec(size_t n) { return std::vector<float>(n, 1.0f); }
std::vector<float> zeros_vec(size_t n) { return std::vector<float>(n, 0.0f); }

void compare_vecs(const char* label, const std::vector<float>& a, const std::vector<float>& b,
                  float max_tol) {
  assert(a.size() == b.size() && !a.empty());
  double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    assert(std::isfinite(a[i]) && std::isfinite(b[i]));
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (d > max_abs) max_abs = d;
  }
  const double cos = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
  std::cout << "[parity] " << label << " dim=" << a.size()
            << " max_abs=" << max_abs << " cos=" << cos << "\n";
  assert(max_abs <= max_tol);
}

void build_tiny_bert(TinyGgufBuilder& b, bool splade, int32_t d = 64, int32_t ff = 128,
                     int32_t vocab = 32, int32_t ctx = 16, int32_t layers = 2) {
  b.kv_str("general.architecture", "bert");
  b.kv_u32("bert.block_count", static_cast<uint32_t>(layers));
  b.kv_u32("bert.context_length", static_cast<uint32_t>(ctx));
  b.kv_u32("bert.embedding_length", static_cast<uint32_t>(d));
  b.kv_u32("bert.feed_forward_length", static_cast<uint32_t>(ff));
  b.kv_u32("bert.attention.head_count", 2u);
  b.kv_f32("bert.attention.layer_norm_epsilon", 1e-5f);
  if (!splade) b.kv_u32("bert.pooling_type", 2u);

  b.add_f16_tensor("token_embd.weight", {static_cast<uint64_t>(d), static_cast<uint64_t>(vocab)},
                   det_vec(static_cast<size_t>(d * vocab), 0.1f, 1u));
  b.add_f32_tensor("position_embd.weight", {static_cast<uint64_t>(d), static_cast<uint64_t>(ctx)},
                   det_vec(static_cast<size_t>(d * ctx), 0.05f, 2u));
  if (!splade) {
    b.add_f32_tensor("token_types.weight", {static_cast<uint64_t>(d), 1u},
                     zeros_vec(static_cast<size_t>(d)));
  }
  b.add_f32_tensor("token_embd_norm.weight", {static_cast<uint64_t>(d)}, ones_vec(static_cast<size_t>(d)));
  b.add_f32_tensor("token_embd_norm.bias", {static_cast<uint64_t>(d)}, zeros_vec(static_cast<size_t>(d)));

  for (int32_t l = 0; l < layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const uint32_t s = static_cast<uint32_t>(100 + l * 17);
    b.add_f16_tensor(p + "attn_q.weight", {static_cast<uint64_t>(d), static_cast<uint64_t>(d)}, det_vec(static_cast<size_t>(d * d), 0.08f, s + 1));
    b.add_f32_tensor(p + "attn_q.bias", {static_cast<uint64_t>(d)}, det_vec(static_cast<size_t>(d), 0.02f, s + 2));
    b.add_f16_tensor(p + "attn_k.weight", {static_cast<uint64_t>(d), static_cast<uint64_t>(d)}, det_vec(static_cast<size_t>(d * d), 0.08f, s + 3));
    b.add_f32_tensor(p + "attn_k.bias", {static_cast<uint64_t>(d)}, det_vec(static_cast<size_t>(d), 0.02f, s + 4));
    b.add_f16_tensor(p + "attn_v.weight", {static_cast<uint64_t>(d), static_cast<uint64_t>(d)}, det_vec(static_cast<size_t>(d * d), 0.08f, s + 5));
    b.add_f32_tensor(p + "attn_v.bias", {static_cast<uint64_t>(d)}, det_vec(static_cast<size_t>(d), 0.02f, s + 6));
    b.add_f16_tensor(p + "attn_output.weight", {static_cast<uint64_t>(d), static_cast<uint64_t>(d)}, det_vec(static_cast<size_t>(d * d), 0.08f, s + 7));
    b.add_f32_tensor(p + "attn_output.bias", {static_cast<uint64_t>(d)}, zeros_vec(static_cast<size_t>(d)));
    b.add_f32_tensor(p + "attn_output_norm.weight", {static_cast<uint64_t>(d)}, ones_vec(static_cast<size_t>(d)));
    b.add_f32_tensor(p + "attn_output_norm.bias", {static_cast<uint64_t>(d)}, zeros_vec(static_cast<size_t>(d)));
    b.add_f16_tensor(p + "ffn_up.weight", {static_cast<uint64_t>(d), static_cast<uint64_t>(ff)}, det_vec(static_cast<size_t>(d * ff), 0.08f, s + 8));
    b.add_f32_tensor(p + "ffn_up.bias", {static_cast<uint64_t>(ff)}, det_vec(static_cast<size_t>(ff), 0.01f, s + 9));
    b.add_f16_tensor(p + "ffn_down.weight", {static_cast<uint64_t>(ff), static_cast<uint64_t>(d)}, det_vec(static_cast<size_t>(ff * d), 0.08f, s + 10));
    b.add_f32_tensor(p + "ffn_down.bias", {static_cast<uint64_t>(d)}, zeros_vec(static_cast<size_t>(d)));
    b.add_f32_tensor(p + "layer_output_norm.weight", {static_cast<uint64_t>(d)}, ones_vec(static_cast<size_t>(d)));
    b.add_f32_tensor(p + "layer_output_norm.bias", {static_cast<uint64_t>(d)}, zeros_vec(static_cast<size_t>(d)));
  }

  if (splade) {
    b.add_f16_tensor("cls.weight", {static_cast<uint64_t>(d), static_cast<uint64_t>(d)}, det_vec(static_cast<size_t>(d * d), 0.08f, 901u));
    b.add_f32_tensor("cls.bias", {static_cast<uint64_t>(d)}, det_vec(static_cast<size_t>(d), 0.05f, 902u));
    b.add_f32_tensor("cls.norm.weight", {static_cast<uint64_t>(d)}, ones_vec(static_cast<size_t>(d)));
    b.add_f32_tensor("cls.norm.bias", {static_cast<uint64_t>(d)}, zeros_vec(static_cast<size_t>(d)));
    b.add_f32_tensor("output.bias", {static_cast<uint64_t>(vocab)}, det_vec(static_cast<size_t>(vocab), 0.2f, 903u));
  }
}

void build_tiny_modernbert(TinyGgufBuilder& b, int32_t d = 64, int32_t ff = 96,
                           int32_t vocab = 32, int32_t ctx = 16, int32_t layers = 3) {
  b.kv_str("general.architecture", "modern-bert");
  b.kv_u32("modern-bert.block_count", static_cast<uint32_t>(layers));
  b.kv_u32("modern-bert.context_length", static_cast<uint32_t>(ctx));
  b.kv_u32("modern-bert.embedding_length", static_cast<uint32_t>(d));
  b.kv_u32("modern-bert.feed_forward_length", static_cast<uint32_t>(ff));
  b.kv_u32("modern-bert.attention.head_count", 2u);
  b.kv_u32("modern-bert.attention.sliding_window", 4u);
  b.kv_u32("modern-bert.attention.sliding_window_pattern", 3u);
  b.kv_f32("modern-bert.rope.freq_base", 160000.0f);
  b.kv_f32("modern-bert.rope.freq_base_swa", 10000.0f);
  b.kv_f32("modern-bert.attention.layer_norm_epsilon", 1e-5f);

  b.add_f16_tensor("token_embd.weight", {static_cast<uint64_t>(d), static_cast<uint64_t>(vocab)},
                   det_vec(static_cast<size_t>(d * vocab), 0.1f, 11u));
  b.add_f32_tensor("token_embd_norm.weight", {static_cast<uint64_t>(d)}, ones_vec(static_cast<size_t>(d)));
  b.add_f32_tensor("output_norm.weight", {static_cast<uint64_t>(d)}, ones_vec(static_cast<size_t>(d)));

  for (int32_t l = 0; l < layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const uint32_t s = static_cast<uint32_t>(300 + l * 13);
    if (l > 0) {
      b.add_f32_tensor(p + "attn_norm.weight", {static_cast<uint64_t>(d)}, ones_vec(static_cast<size_t>(d)));
    }
    b.add_f16_tensor(p + "attn_qkv.weight", {static_cast<uint64_t>(d), static_cast<uint64_t>(3 * d)}, det_vec(static_cast<size_t>(3 * d * d), 0.08f, s + 1));
    b.add_f16_tensor(p + "attn_output.weight", {static_cast<uint64_t>(d), static_cast<uint64_t>(d)}, det_vec(static_cast<size_t>(d * d), 0.08f, s + 2));
    b.add_f32_tensor(p + "ffn_norm.weight", {static_cast<uint64_t>(d)}, ones_vec(static_cast<size_t>(d)));
    b.add_f16_tensor(p + "ffn_up.weight", {static_cast<uint64_t>(d), static_cast<uint64_t>(2 * ff)}, det_vec(static_cast<size_t>(2 * d * ff), 0.08f, s + 3));
    b.add_f16_tensor(p + "ffn_down.weight", {static_cast<uint64_t>(ff), static_cast<uint64_t>(d)}, det_vec(static_cast<size_t>(ff * d), 0.08f, s + 4));
  }

  b.add_f16_tensor("cls.weight", {static_cast<uint64_t>(d), static_cast<uint64_t>(d)}, det_vec(static_cast<size_t>(d * d), 0.08f, 701u));
  b.add_f32_tensor("cls.norm.weight", {static_cast<uint64_t>(d)}, ones_vec(static_cast<size_t>(d)));
  b.add_f16_tensor("cls.output.weight", {static_cast<uint64_t>(d), 1u}, det_vec(static_cast<size_t>(d), 0.1f, 702u));
  b.add_f32_tensor("cls.output.bias", {1u}, {0.15f});
}

template <typename Fn>
void run_isolated(const char* label, Fn&& fn) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  std::fflush(nullptr);
  const pid_t pid = ::fork();
  if (pid < 0) {
    std::cerr << "[fail] fork failed for " << label << "\n";
    assert(false && "fork failed");
  }
  if (pid == 0) {
    fn();
    std::fflush(nullptr);
    _exit(0);
  }
  int status = 0;
  const pid_t waited = ::waitpid(pid, &status, 0);
  if (waited != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    std::cerr << "[fail] isolated AQL case '" << label
              << "' exited abnormally (wait=" << waited
              << " exited=" << WIFEXITED(status)
              << " code=" << (WIFEXITED(status) ? WEXITSTATUS(status) : -1)
              << " sig=" << (WIFSIGNALED(status) ? WTERMSIG(status) : 0) << ")\n";
    assert(false && "isolated AQL case failed");
  }
#else
  (void)label;
  fn();
#endif
}

void run_synthetic_suite(const std::string& hsaco_path, uint32_t device_ordinal) {
  const std::vector<int32_t> ids = {0, 3, 5, 7, 2};
  auto check_case = [&](const char* name, const std::vector<uint8_t>& blob,
                        EncoderPoolingKind expect_pool, size_t expect_dim) {
    EncoderEngine eng;
    EncoderEngineOptions opts;
    opts.device = EncoderDeviceMode::Cpu;
    std::string err;
    if (!eng.load_model_from_memory(blob, opts, err)) {
      std::cerr << "[fail] CPU load " << name << ": " << err << "\n";
      assert(false && "load CPU failed");
    }
    assert(eng.config().pooling == expect_pool);
    std::vector<float> cpu_out;
    if (!eng.forward_ids_cpu(ids, cpu_out, err)) {
      std::cerr << "[fail] CPU forward " << name << ": " << err << "\n";
      assert(false && "forward CPU failed");
    }
    assert(cpu_out.size() == expect_dim);
    for (float v : cpu_out) assert(std::isfinite(v));
    if (expect_pool == EncoderPoolingKind::Cls) {
      double sq = 0.0;
      for (float v : cpu_out) sq += static_cast<double>(v) * static_cast<double>(v);
      assert(std::fabs(std::sqrt(sq) - 1.0) < 1e-4);
    } else if (expect_pool == EncoderPoolingKind::SpladeMlm) {
      for (float v : cpu_out) assert(v >= 0.0f);
    }
    std::cout << "[ok] CPU " << name << " dim=" << cpu_out.size() << " v0=" << cpu_out[0] << "\n";

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (!hsaco_path.empty()) {
      // Fork each AQL case into its own process because Catalyst-AQL /dev/kfd
      // cannot be reopened reliably multiple times in a single process.
      run_isolated(name, [&]() {
        EncoderEngine gpu;
        EncoderEngineOptions gopts;
        gopts.device = EncoderDeviceMode::Aql;
        gopts.device_ordinal = device_ordinal;
        gopts.hsaco_path = hsaco_path;
        std::string gerr;
        if (!gpu.load_model_from_memory(blob, gopts, gerr)) {
          std::cerr << "[fail] AQL load " << name << ": " << gerr << "\n";
          _exit(1);
        }
        std::vector<float> gpu_out;
        if (!gpu.forward_ids_aql(ids, gpu_out, gerr)) {
          std::cerr << "[fail] AQL forward " << name << ": " << gerr << "\n";
          _exit(2);
        }
        compare_vecs(name, cpu_out, gpu_out, 2e-4f);
      });
    }
#else
    (void)hsaco_path;
    (void)device_ordinal;
#endif
  };

  { TinyGgufBuilder b; build_tiny_bert(b, false); check_case("bert_cls", b.build(), EncoderPoolingKind::Cls, 64u); }
  { TinyGgufBuilder b; build_tiny_bert(b, true); check_case("distilbert_splade", b.build(), EncoderPoolingKind::SpladeMlm, 32u); }
  { TinyGgufBuilder b; build_tiny_modernbert(b); check_case("modernbert_rank", b.build(), EncoderPoolingKind::RankMeanGelu, 1u); }
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path;
  std::string hsaco_path;
  std::string text = "hello world";
  std::string query;
  std::string doc;
  int32_t gelu_override = -1;
  uint32_t device_ordinal = 0;
  bool dump_json = false;

  for (int i = 1; i < argc; ++i) {
    const std::string_view a(argv[i]);
    if (a == "--model" && i + 1 < argc) model_path = argv[++i];
    else if (a == "--hsaco" && i + 1 < argc) hsaco_path = argv[++i];
    else if (a == "--text" && i + 1 < argc) text = argv[++i];
    else if (a == "--query" && i + 1 < argc) query = argv[++i];
    else if (a == "--doc" && i + 1 < argc) doc = argv[++i];
    else if (a == "--device-ordinal" && i + 1 < argc) {
      device_ordinal = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (a == "--gelu" && i + 1 < argc) {
      const std::string_view g(argv[++i]);
      gelu_override = (g == "tanh") ? 1 : 0;
    } else if (a == "--dump-json") {
      dump_json = true;
    }
  }

  if (model_path.empty()) {
    run_synthetic_suite(hsaco_path, device_ordinal);
    std::cout << "ALL_SYNTHETIC_ENCODER_TESTS_PASS\n";
    return 0;
  }

  EncoderEngine cpu;
  EncoderEngineOptions opts;
  opts.device = EncoderDeviceMode::Cpu;
  opts.device_ordinal = device_ordinal;
  opts.gelu_tanh_override = gelu_override;
  std::string err;
  if (!cpu.load(model_path, opts, err)) {
    std::cerr << "CPU load failed: " << err << "\n";
    return 1;
  }

  const auto& cfg = cpu.config();
  std::vector<int32_t> ids = (!query.empty() || !doc.empty())
                                 ? cpu.tokenizer().encode_pair(query, doc, cpu.max_seq())
                                 : cpu.tokenizer().encode_single(text, cpu.max_seq());
  std::vector<float> cpu_out;
  if (!cpu.forward_ids_cpu(ids, cpu_out, err)) {
    std::cerr << "CPU forward failed: " << err << "\n";
    return 1;
  }

  if (!hsaco_path.empty()) {
    EncoderEngine gpu;
    opts.device = EncoderDeviceMode::Aql;
    opts.hsaco_path = hsaco_path;
    if (!gpu.load(model_path, opts, err)) {
      std::cerr << "AQL load failed: " << err << "\n";
      return 1;
    }
    std::vector<float> gpu_out;
    if (!gpu.forward_ids_aql(ids, gpu_out, err)) {
      std::cerr << "AQL forward failed: " << err << "\n";
      return 1;
    }
    compare_vecs(cfg.arch_name.c_str(), cpu_out, gpu_out, 5e-3f);
    cpu_out = std::move(gpu_out);
  }

  std::cout << "arch=" << cfg.arch_name
            << " pooling=" << EncoderEngine::pooling_name(cfg.pooling)
            << " n_tok=" << ids.size() << " dim=" << cpu_out.size() << "\n";
  if (dump_json) {
    std::cout << "IDS=[";
    for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
    std::cout << "]\nVEC=[";
    for (size_t i = 0; i < cpu_out.size(); ++i) std::cout << (i ? "," : "") << cpu_out[i];
    std::cout << "]\n";
  } else {
    std::cout << "HEAD=[";
    for (size_t i = 0; i < std::min<size_t>(6u, cpu_out.size()); ++i) {
      std::cout << (i ? "," : "") << cpu_out[i];
    }
    std::cout << "]\n";
  }
  return 0;
}
