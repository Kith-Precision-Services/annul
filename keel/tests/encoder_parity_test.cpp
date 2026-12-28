// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Synthetic unit tests for BERT-CLS, DistilBERT-SPLADE, and ModernBERT-Rank
// (validates GGUF binding + CPU reference + optional Catalyst-AQL gfx1151 /
// Catalyst-CUDA sm_86 parity), plus optional live-model CLI mode:
//   annul_encoder_parity_test --model <gguf> [--hsaco <hsaco>] [--cubin <cubin>]
//                             [--text <s>] [--query <q> --doc <d>] [--gelu erf|tanh]
//                             [--write-ref <file>] [--read-ref <file>]

#include "kps/keel/encoder_cli.hpp"
#include "kps/keel/encoder_engine.hpp"
#include "kps/keel/encoder_http_wire.hpp"
#include "kps/serve/encoder_service.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cassert>
#include <filesystem>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>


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
  void kv_bool(const std::string& k, bool v) {
    append_str(kv_bytes, k);
    append_u32(kv_bytes, 7u);
    kv_bytes.push_back(v ? 1u : 0u);
    ++n_kv;
  }
  void kv_str_array(const std::string& k, const std::vector<std::string>& vals) {
    append_str(kv_bytes, k);
    append_u32(kv_bytes, 9u);
    append_u32(kv_bytes, 8u);
    append_u64(kv_bytes, vals.size());
    for (const auto& s : vals) append_str(kv_bytes, s);
    ++n_kv;
  }
  void kv_f32_array(const std::string& k, const std::vector<float>& vals) {
    append_str(kv_bytes, k);
    append_u32(kv_bytes, 9u);
    append_u32(kv_bytes, 6u);
    append_u64(kv_bytes, vals.size());
    for (float v : vals) append_f32(kv_bytes, v);
    ++n_kv;
  }
  void kv_i32_array(const std::string& k, const std::vector<int32_t>& vals) {
    append_str(kv_bytes, k);
    append_u32(kv_bytes, 9u);
    append_u32(kv_bytes, 5u);
    append_u64(kv_bytes, vals.size());
    for (int32_t v : vals) append_u32(kv_bytes, static_cast<uint32_t>(v));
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
                           int32_t vocab = 32, int32_t ctx = 16, int32_t layers = 3,
                           int32_t n_heads = 2, uint32_t swa = 4u,
                           float cls_out_bias = 0.15f) {
  b.kv_str("general.architecture", "modern-bert");
  b.kv_u32("modern-bert.block_count", static_cast<uint32_t>(layers));
  b.kv_u32("modern-bert.context_length", static_cast<uint32_t>(ctx));
  b.kv_u32("modern-bert.embedding_length", static_cast<uint32_t>(d));
  b.kv_u32("modern-bert.feed_forward_length", static_cast<uint32_t>(ff));
  b.kv_u32("modern-bert.attention.head_count", static_cast<uint32_t>(n_heads));
  b.kv_u32("modern-bert.attention.sliding_window", swa);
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
  b.add_f32_tensor("cls.output.bias", {1u}, {cls_out_bias});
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

void add_t5_tokenizer(TinyGgufBuilder& b) {
  const std::vector<std::string> toks = {
      "<s>", "<pad>", "</s>", "<unk>",
      "\xE2\x96\x81" "hello", "\xE2\x96\x81" "world", ",", "!",
      "\xE2\x96\x81" "caf\xC3\xA9", "\xE2\x96\x81" "na\xC3\xAF" "ve",
      "\xE2\x96\x81" "r\xC3\xA9" "sum\xC3\xA9",
      "\xE2\x96\x81", "\xE4\xBD\xA0", "\xE5\xA5\xBD", "\xE4\xB8\x96", "\xE7\x95\x8C",
      "R", "RR", "RRRR", "\xE2\x96\x81" "R", "\xE2\x96\x81" "RRRR",
      "\xE2\x96\x81" "alpha", "\xE2\x96\x81" "beta", "\xE2\x96\x81" "gamma",
      "\xE2\x96\x81" "query", "\xE2\x96\x81" "doc", "a", "b", "c", "1", "2", "3",
  };
  const std::vector<float> scores = {
      0.0f, 0.0f, 0.0f, 0.0f,
      -1.0f, -1.0f, -1.5f, -1.5f,
      -1.2f, -1.2f, -1.2f,
      -4.0f, -1.5f, -1.5f, -1.5f, -1.5f,
      -3.0f, -2.5f, -2.0f, -2.8f, -1.8f,
      -1.0f, -1.0f, -1.0f,
      -1.0f, -1.0f, -2.5f, -2.5f, -2.5f, -2.5f, -2.5f, -2.5f,
  };
  std::vector<int32_t> types(toks.size(), 1);
  types[0] = 3; types[1] = 3; types[2] = 3; types[3] = 2;
  b.kv_str("tokenizer.ggml.model", "t5");
  b.kv_str_array("tokenizer.ggml.tokens", toks);
  b.kv_f32_array("tokenizer.ggml.scores", scores);
  b.kv_i32_array("tokenizer.ggml.token_type", types);
  b.kv_u32("tokenizer.ggml.bos_token_id", 0u);
  b.kv_u32("tokenizer.ggml.padding_token_id", 1u);
  b.kv_u32("tokenizer.ggml.eos_token_id", 2u);
  b.kv_u32("tokenizer.ggml.unknown_token_id", 3u);
  b.kv_bool("tokenizer.ggml.add_bos_token", true);
  b.kv_bool("tokenizer.ggml.add_eos_token", true);
  b.kv_bool("tokenizer.ggml.add_space_prefix", true);
  b.kv_bool("tokenizer.ggml.remove_extra_whitespaces", true);
}

void add_bert_tokenizer(TinyGgufBuilder& b, bool sp_prefix_style) {
  std::vector<std::string> toks;
  if (sp_prefix_style) {
    toks = {
        "[PAD]", "[UNK]", "[CLS]", "[SEP]",
        "\xE2\x96\x81" "hello", "\xE2\x96\x81" "world", "\xE2\x96\x81" ",", "\xE2\x96\x81" "!",
        "\xE2\x96\x81\xE2\x80\x94", "\xE2\x96\x81\xEF\xBC\x8C",
        "\xE2\x96\x81" "cafe", "\xE2\x96\x81" "naive", "\xE2\x96\x81" "resume",
        "\xE2\x96\x81\xE4\xBD\xA0", "\xE2\x96\x81\xE5\xA5\xBD",
        "\xE2\x96\x81\xE4\xB8\x96", "\xE2\x96\x81\xE7\x95\x8C",
        "\xE2\x96\x81" "play", "ing",
    };
  } else {
    toks = {
        "[PAD]", "[UNK]", "[CLS]", "[SEP]",
        "hello", "world", ",", "!",
        "\xE2\x80\x94", "\xEF\xBC\x8C",
        "cafe", "naive", "resume",
        "\xE4\xBD\xA0", "\xE5\xA5\xBD",
        "\xE4\xB8\x96", "\xE7\x95\x8C",
        "play", "##ing",
    };
  }
  b.kv_str("tokenizer.ggml.model", "bert");
  b.kv_str_array("tokenizer.ggml.tokens", toks);
  b.kv_u32("tokenizer.ggml.padding_token_id", 0u);
  b.kv_u32("tokenizer.ggml.unknown_token_id", 1u);
  b.kv_u32("tokenizer.ggml.bos_token_id", 2u);
  b.kv_u32("tokenizer.ggml.seperator_token_id", 3u);
  b.kv_bool("tokenizer.ggml.add_bos_token", true);
  b.kv_bool("tokenizer.ggml.add_eos_token", true);
}

// Build a full 256-byte GPT-2/ModernBERT byte-level BPE tokenizer in GGUF.
void add_gpt2_bpe_tokenizer(TinyGgufBuilder& b, int32_t pad_to_vocab = 0) {
  auto cp_to_utf8 = [](uint32_t cp) -> std::string {
    std::string s;
    if (cp < 0x80u) {
      s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
      s.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
      s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      s.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
      s.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
      s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return s;
  };
  // Standard GPT-2 byte-to-unicode table.
  std::vector<std::string> byte_tok(256);
  std::vector<bool> direct(256, false);
  for (int c = 33; c <= 126; ++c) direct[c] = true;
  for (int c = 161; c <= 172; ++c) direct[c] = true;
  for (int c = 174; c <= 255; ++c) direct[c] = true;
  uint32_t extra = 256u;
  for (int c = 0; c < 256; ++c) {
    byte_tok[c] = cp_to_utf8(direct[c] ? static_cast<uint32_t>(c) : extra++);
  }

  std::vector<std::string> toks;
  std::vector<int32_t> types;
  toks.push_back("<cls>"); types.push_back(3);  // 0 = BOS
  toks.push_back("<pad>"); types.push_back(3);  // 1 = PAD
  toks.push_back("<sep>"); types.push_back(3);  // 2 = EOS/SEP
  toks.push_back("<unk>"); types.push_back(2);  // 3 = UNK
  for (int c = 0; c < 256; ++c) {
    toks.push_back(byte_tok[c]);
    types.push_back(1);
  }
  // Add a few BPE merged words ("he", "ll", "hell", "hello", "Ġworld").
  const std::string g_sp = byte_tok[' '];  // U+0120 "Ġ"
  const std::vector<std::string> merges = {
      "h e", "l l", "he ll", "hell o",
      g_sp + " w", "o r", "l d", "or ld", g_sp + "w orld",
  };
  const std::vector<std::string> merged_toks = {
      "he", "ll", "hell", "hello",
      g_sp + "w", "or", "ld", "orld", g_sp + "world",
  };
  for (const auto& mt : merged_toks) {
    toks.push_back(mt);
    types.push_back(1);
  }
  // UserDefined multi-space tokens (matching ModernBERT vocab 50254..50276)
  toks.push_back("    "); types.push_back(4);
  toks.push_back("   ");  types.push_back(4);
  toks.push_back("  ");   types.push_back(4);
  toks.push_back("|||EMAIL_ADDRESS|||"); types.push_back(4);
  while (static_cast<int32_t>(toks.size()) < pad_to_vocab) {
    toks.push_back("<extra_" + std::to_string(toks.size()) + ">");
    types.push_back(5);
  }
  b.kv_str("tokenizer.ggml.model", "gpt2");
  b.kv_str("tokenizer.ggml.pre", "gpt2");
  b.kv_str_array("tokenizer.ggml.tokens", toks);
  b.kv_str_array("tokenizer.ggml.merges", merges);
  b.kv_i32_array("tokenizer.ggml.token_type", types);
  b.kv_u32("tokenizer.ggml.bos_token_id", 0u);
  b.kv_u32("tokenizer.ggml.padding_token_id", 1u);
  b.kv_u32("tokenizer.ggml.eos_token_id", 2u);
  b.kv_u32("tokenizer.ggml.seperator_token_id", 2u);
  b.kv_u32("tokenizer.ggml.unknown_token_id", 3u);
  b.kv_bool("tokenizer.ggml.add_bos_token", true);
  b.kv_bool("tokenizer.ggml.add_eos_token", true);
  b.kv_bool("tokenizer.ggml.add_sep_token", true);
}

void run_tokenizer_edge_case_suite() {
  std::string err;

  // 1. t5 SentencePiece Unigram (bge-m3 contract)
  {
    TinyGgufBuilder b;
    add_t5_tokenizer(b);
    const auto blob = b.build();
    EncoderTokenizer tok;
    assert(tok.load_from_memory(blob, err));
    assert(tok.kind() == EncoderTokKind::Unigram);

    // Whitespace normalization: multiple spaces, tabs, newlines, NBSP, ideographic space
    const auto ids_clean = tok.encode_single("hello world", 64);
    const auto ids_ws = tok.encode_single("  hello\t\n\xC2\xA0  world\xE3\x80\x80 ", 64);
    assert(ids_clean == ids_ws);
    assert(ids_clean.size() == 4u && ids_clean[0] == 0 && ids_clean[1] == 4 &&
           ids_clean[2] == 5 && ids_clean[3] == 2);

    // All-whitespace -> empty body -> [BOS, EOS]
    const auto ids_blank = tok.encode_single("   \t\n  ", 64);
    assert(ids_blank.size() == 2u && ids_blank[0] == 0 && ids_blank[1] == 2);

    // Punctuation, accents, and CJK
    const auto ids_punct = tok.encode_single("hello, world!", 64);
    assert(ids_punct == (std::vector<int32_t>{0, 4, 6, 5, 7, 2}));
    const auto ids_acc = tok.encode_single(
        "caf\xC3\xA9 na\xC3\xAF" "ve r\xC3\xA9" "sum\xC3\xA9", 64);
    assert(ids_acc == (std::vector<int32_t>{0, 8, 9, 10, 2}));
    const auto ids_cjk = tok.encode_single("\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C", 64);
    assert(ids_cjk == (std::vector<int32_t>{0, 11, 12, 13, 14, 15, 2}));

    // Consecutive unknowns collapse to one UNK
    const auto ids_unk = tok.encode_single("xyz", 64);
    assert(ids_unk == (std::vector<int32_t>{0, 11, 3, 2}));

    // 8,000-char 'R'*8000 bge-m3 recall & truncation contract
    const std::string r8000(8000u, 'R');
    const auto r_trunc512 = tok.encode_single(r8000, 512);
    assert(r_trunc512.size() == 512u);
    assert(r_trunc512.front() == 0 && r_trunc512.back() == 2);
    const auto r_full8192 = tok.encode_single(r8000, 8192);
    assert(r_full8192.size() == 2002u);  // BOS + "▁RRRR" + 1999*"RRRR" + EOS
    assert(r_full8192.front() == 0 && r_full8192[1] == 20 && r_full8192.back() == 2);

    // Tiny max_seq safety invariant (never exceed max_seq)
    assert(tok.encode_single("hello world", 1).size() == 1u);
    assert(tok.encode_single("hello world", 2).size() == 2u);
    std::cout << "[ok] tokenizer t5 SentencePiece edge cases + 'R'*8000 recall contract\n";
  }

  // 2. bert WordPiece (both "▁" GGUF style and "##" standard style, SPLADE contract)
  for (bool sp_style : {true, false}) {
    TinyGgufBuilder b;
    add_bert_tokenizer(b, sp_style);
    const auto blob = b.build();
    EncoderTokenizer tok;
    assert(tok.load_from_memory(blob, err));
    assert(tok.kind() == EncoderTokKind::WordPiece);

    // Punctuation (ASCII + Unicode em-dash + CJK full-width comma)
    const auto p_ascii = tok.encode_single("Hello, WORLD!", 64);
    assert(p_ascii == (std::vector<int32_t>{2, 4, 6, 5, 7, 3}));
    const auto p_uni = tok.encode_single(
        "hello\xE2\x80\x94" "world\xE4\xBD\xA0\xE5\xA5\xBD\xEF\xBC\x8C\xE4\xB8\x96\xE7\x95\x8C", 64);
    assert(p_uni == (std::vector<int32_t>{2, 4, 8, 5, 13, 14, 9, 15, 16, 3}));

    // Accents (precomposed Latin-1 + NFD combining acute U+0301) & lowercasing
    const auto acc_pre = tok.encode_single(
        "Caf\xC3\xA9 NA\xC3\x8F" "VE R\xC3\x89" "SUM\xC3\x89", 64);
    const auto acc_nfd = tok.encode_single(
        "Cafe\xCC\x81 naive re\xCC\x81" "sume\xCC\x81", 64);
    assert(acc_pre == (std::vector<int32_t>{2, 10, 11, 12, 3}));
    assert(acc_nfd == acc_pre);

    // Subword splitting ("playing" -> ["▁play","ing"] or ["play","##ing"])
    const auto sub = tok.encode_single("  PLAYING\t\xC2\xA0\n", 64);
    assert(sub == (std::vector<int32_t>{2, 17, 18, 3}));

    // Over-200-char word maps to UNK
    const auto overlong = tok.encode_single(std::string(205u, 'a'), 64);
    assert(overlong == (std::vector<int32_t>{2, 1, 3}));

    std::cout << "[ok] tokenizer bert WordPiece (" << (sp_style ? "sp-prefix" : "##-suffix")
              << ") edge cases\n";
  }

  // 3. gpt2 / modern-bert BPE (GTE reranker contract)
  {
    TinyGgufBuilder b;
    add_gpt2_bpe_tokenizer(b);
    const auto blob = b.build();
    EncoderTokenizer tok;
    assert(tok.load_from_memory(blob, err));
    assert(tok.kind() == EncoderTokKind::Gpt2Bpe);

    // Merged BPE tokens for "hello world"
    const auto hw = tok.encode_raw("hello world");
    assert(hw.size() == 2u);

    // Punctuation, accents, CJK, whitespace all encode non-empty with valid IDs
    const auto mix = tok.encode_single("Hello, caf\xC3\xA9! \xE4\xBD\xA0\xE5\xA5\xBD\t\n", 128);
    assert(mix.size() > 6u && mix.front() == 0 && mix.back() == 2);
    for (int32_t id : mix) assert(id >= 0 && static_cast<size_t>(id) < tok.vocab_size());

    // Pair encoding framing: [BOS] + q + [EOS] + [SEP] + d + [EOS]
    const auto pair = tok.encode_pair("hello", " world", 64);
    assert(pair.size() == 6u);
    assert(pair[0] == 0 && pair[2] == 2 && pair[3] == 2 && pair[5] == 2);

    // Pair truncation preserves query up to budget/2 when q+d exceeds max_seq
    const auto trunc_pair = tok.encode_pair("hello hello hello hello", " world world world world", 10);
    assert(trunc_pair.size() == 10u);
    assert(trunc_pair.front() == 0 && trunc_pair.back() == 2);

    // ModernBERT UserDefined multi-space & sentinel tokens are matched while Control tokens stay plain
    const auto ud_sp4 = tok.encode_raw("hello    hello");
    assert(ud_sp4.size() == 3u && ud_sp4[0] == 263 && ud_sp4[1] == 269 && ud_sp4[2] == 263);
    const auto ud_sp3 = tok.encode_raw("hello   hello");
    assert(ud_sp3.size() == 3u && ud_sp3[0] == 263 && ud_sp3[1] == 270 && ud_sp3[2] == 263);
    const auto ud_em = tok.encode_raw("|||EMAIL_ADDRESS|||");
    assert(ud_em.size() == 1u && ud_em[0] == 272);
    const auto ctrl_lit = tok.encode_raw("<cls>");
    assert(ctrl_lit.size() > 1u && ctrl_lit[0] != 0);  // Control token NOT injected from user text

    std::cout << "[ok] tokenizer gpt2/modern-bert BPE edge cases + UserDefined + encode_pair framing\n";
  }
}

void run_wire_contract_suite() {
  std::string err;

  // 1. Multi-input /v1/embeddings contract on synthetic BERT + t5 tokenizer
  {
    TinyGgufBuilder b;
    build_tiny_bert(b, false, 64, 128, 32, 32, 1);
    add_t5_tokenizer(b);
    const auto blob = b.build();

    EncoderEngine eng;
    EncoderEngineOptions opts;
    opts.device = EncoderDeviceMode::Cpu;
    assert(eng.load_model_from_memory(blob, opts, err, /*load_tokenizer=*/true));

    // Multi-input array preserves ordering & index 0, 1, 2
    const auto resp = wire::handle_embeddings_json(
        eng, "bge-m3-test",
        R"({"model":"bge-m3-test","input":["hello world","caf\u00e9","\u4f60\u597d\u4e16\u754c"]})");
    assert(resp.http_status == 200);
    const auto top = kps::keel::native_json_wire::object(resp.body);
    assert(kps::keel::native_json_wire::string(top.at("object")) == "list");
    const auto data = kps::keel::native_json_wire::array(top.at("data"));
    assert(data.size() == 3u);
    for (size_t i = 0; i < 3u; ++i) {
      const auto item = kps::keel::native_json_wire::object(data[i]);
      assert(kps::keel::native_json_wire::unsigned_integer(item.at("index"), "index") == i);
      const auto emb = kps::keel::native_json_wire::array(item.at("embedding"));
      assert(emb.size() == 64u);
    }
    const auto usage = kps::keel::native_json_wire::object(top.at("usage"));
    const uint64_t pt = kps::keel::native_json_wire::unsigned_integer(usage.at("prompt_tokens"), "prompt_tokens");
    const uint64_t tt = kps::keel::native_json_wire::unsigned_integer(usage.at("total_tokens"), "total_tokens");
    assert(pt == tt && pt == (4u + 3u + 7u));

    // Single string input
    const auto single = wire::handle_embeddings_json(eng, "bge-m3-test", R"({"input":"hello world"})");
    assert(single.http_status == 200);
    const auto sdata = kps::keel::native_json_wire::array(
        kps::keel::native_json_wire::object(single.body).at("data"));
    assert(sdata.size() == 1u);

    // Invalid requests return 400
    assert(wire::handle_embeddings_json(eng, "bge-m3-test", R"({})").http_status == 400);
    assert(wire::handle_embeddings_json(eng, "bge-m3-test", R"({"input":[]})").http_status == 400);
    assert(wire::handle_embeddings_json(eng, "bge-m3-test", R"({"input":42})").http_status == 400);
    std::cout << "[ok] wire contract /v1/embeddings multi-input ordering & index\n";
  }

  // 2. /v1/rerank contract on synthetic ModernBERT + gpt2 BPE (raw logit, sort, top_n, documents vs texts)
  for (float bias_val : {-2.5f, 3.25f}) {
    constexpr int32_t kVocab = 280;
    TinyGgufBuilder b;
    build_tiny_modernbert(b, 64, 96, kVocab, 64, 2, 2, 4u, bias_val);
    add_gpt2_bpe_tokenizer(b, kVocab);
    const auto blob = b.build();

    EncoderEngine eng;
    EncoderEngineOptions opts;
    opts.device = EncoderDeviceMode::Cpu;
    assert(eng.load_model_from_memory(blob, opts, err, /*load_tokenizer=*/true));
    assert(eng.config().gelu_tanh_approx == true);

    const std::vector<std::string> docs = {" world", "alpha", "hello world", "beta gamma"};
    std::vector<float> direct_logits;
    int64_t direct_toks = 0;
    assert(eng.score_batch("hello", docs, direct_logits, direct_toks, err));

    // Verify raw logit output (not sigmoid-squashed into [0,1])
    for (float sc : direct_logits) {
      if (bias_val < 0.0f) assert(sc < -1.0f);
      else assert(sc > 1.5f);
    }

    const auto r_docs = wire::handle_rerank_json(
        eng, "gte-reranker-test",
        R"({"query":"hello","documents":[" world","alpha","hello world","beta gamma"]})");
    const auto r_texts = wire::handle_rerank_json(
        eng, "gte-reranker-test",
        R"({"query":"hello","texts":[" world","alpha","hello world","beta gamma"],"top_n":null})");
    assert(r_docs.http_status == 200 && r_texts.http_status == 200);
    assert(r_docs.body == r_texts.body);

    const auto top = kps::keel::native_json_wire::object(r_docs.body);
    const auto results = kps::keel::native_json_wire::array(top.at("results"));
    assert(results.size() == 4u);
    double prev_sc = 1e30;
    for (size_t i = 0; i < results.size(); ++i) {
      const auto item = kps::keel::native_json_wire::object(results[i]);
      const size_t idx = static_cast<size_t>(
          kps::keel::native_json_wire::unsigned_integer(item.at("index"), "index"));
      const double sc = kps::keel::native_json_wire::number(item.at("relevance_score"), "relevance_score");
      assert(sc <= prev_sc + 1e-9);
      assert(std::fabs(sc - static_cast<double>(direct_logits[idx])) < 1e-4);
      prev_sc = sc;
    }

    // top_n truncation + return_documents + object-wrapped documents
    const auto r_top2 = wire::handle_rerank_json(
        eng, "gte-reranker-test",
        R"({"query":"hello","documents":[{"text":" world"},{"text":"alpha"},{"text":"hello world"}],"top_n":2,"return_documents":true})");
    assert(r_top2.http_status == 200);
    const auto res2 = kps::keel::native_json_wire::array(
        kps::keel::native_json_wire::object(r_top2.body).at("results"));
    assert(res2.size() == 2u);
    const auto first_obj = kps::keel::native_json_wire::object(res2[0]);
    const size_t first_idx = static_cast<size_t>(
        kps::keel::native_json_wire::unsigned_integer(first_obj.at("index"), "index"));
    const auto doc_obj = kps::keel::native_json_wire::object(first_obj.at("document"));
    assert(kps::keel::native_json_wire::string(doc_obj.at("text")) == docs[first_idx]);

    // Invalid rerank requests
    assert(wire::handle_rerank_json(eng, "gte", R"({"query":"hi"})").http_status == 400);
    assert(wire::handle_rerank_json(eng, "gte", R"({"query":"hi","documents":[]})").http_status == 400);
  }
  std::cout << "[ok] wire contract /v1/rerank documents/texts, top_n, sort, raw logits\n";
}

// Two services on CPU over real sockets: each must answer with its own model
// id and pooling. The handlers capture the Service pointer, never loop locals,
// so a second service must not see the first one's identity.
std::string http_request(uint16_t port, const std::string& method,
                         const std::string& path, const std::string& body) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  assert(fd >= 0);
  struct sockaddr_in addr {};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  assert(::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0);
  std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    "Content-Length: " + std::to_string(body.size()) +
                    "\r\nConnection: close\r\n\r\n" + body;
  assert(::send(fd, req.data(), req.size(), 0) == static_cast<ssize_t>(req.size()));
  std::string resp;
  char buf[4096];
  ssize_t n = 0;
  while ((n = ::recv(fd, buf, sizeof(buf), 0)) > 0) resp.append(buf, static_cast<size_t>(n));
  ::close(fd);
  return resp;
}

void run_serve_two_services_suite() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "annul_encoder_serve_test";
  fs::create_directories(dir);
  auto write_blob = [&](const std::string& name, const std::vector<uint8_t>& blob) {
    const fs::path p = dir / name;
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    assert(ofs.good());
    ofs.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
    assert(ofs.good());
    return p.string();
  };
  std::string err;
  {
    TinyGgufBuilder b;
    build_tiny_bert(b, false);
    add_bert_tokenizer(b, false);
    write_blob("dense.gguf", b.build());
  }
  {
    TinyGgufBuilder b;
    build_tiny_bert(b, true);
    add_bert_tokenizer(b, false);
    write_blob("splade.gguf", b.build());
  }

  EncoderCli cli;
  cli.host = "127.0.0.1";
  cli.device = EncoderDeviceMode::Cpu;
  EncoderServiceCli a;
  a.model_path = (dir / "dense.gguf").string();
  a.alias = "dense-alias";
  a.port = 0;  // kernel picks a free port
  EncoderServiceCli b;
  b.model_path = (dir / "splade.gguf").string();
  b.alias = "splade-alias";
  b.port = 0;
  kps::serve::EncoderService svc_a, svc_b;
  assert(kps::serve::build_encoder_service(a, cli, svc_a, err));
  assert(kps::serve::build_encoder_service(b, cli, svc_b, err));
  std::thread ta([&svc_a]() { svc_a.edge->serve_forever(); });
  std::thread tb([&svc_b]() { svc_b.edge->serve_forever(); });
  const uint16_t pa = svc_a.edge->bound_port();
  const uint16_t pb = svc_b.edge->bound_port();
  assert(pa != 0 && pb != 0 && pa != pb);

  // /v1/models: each service answers with its own model id.
  assert(http_request(pa, "GET", "/v1/models", "").find("\"id\":\"dense-alias\"") != std::string::npos);
  assert(http_request(pb, "GET", "/v1/models", "").find("\"id\":\"splade-alias\"") != std::string::npos);
  // /health: each service answers with its own pooling.
  const std::string ha = http_request(pa, "GET", "/health", "");
  const std::string hb = http_request(pb, "GET", "/health", "");
  assert(ha.find("\"pooling\":\"cls\"") != std::string::npos);
  assert(hb.find("\"pooling\":\"splade\"") != std::string::npos);
  // /v1/embeddings: each service answers with its own model id.
  const std::string ea = http_request(pa, "POST", "/v1/embeddings", R"({"input":["hello world"]})");
  const std::string eb = http_request(pb, "POST", "/v1/embeddings", R"({"input":["hello world"]})");
  assert(ea.find("\"model\":\"dense-alias\"") != std::string::npos);
  assert(eb.find("\"model\":\"splade-alias\"") != std::string::npos);
  assert(ea.find("\"data\":[") != std::string::npos);
  assert(eb.find("\"data\":[") != std::string::npos);

  svc_a.edge->stop();
  svc_b.edge->stop();
  ta.join();
  tb.join();
  svc_a.engine.shutdown();
  svc_b.engine.shutdown();
  fs::remove_all(dir);
  std::cout << "[ok] two CPU services answer with their own ids and pooling\n";
}
// GPU-free checks: CLI parsing of several services, the argument packer and
// the upload piece arithmetic. These run in every build, no GPU needed.
void run_gpu_free_suite() {
  // --- CLI parsing: several services, per-service flags, doubled port -------
  {
    const char* argv[] = {"serve", "--model", "a.gguf", "--port", "9001", "--alias", "a",
                          "--model", "b.gguf", "--port", "9002", "--pooling", "splade",
                          "--device", "cuda", "--cuda-device", "01:00.0", "--cubin", "x.cubin"};
    EncoderCli cli;
    std::string err;
    assert(parse_encoder_cli(19, const_cast<char**>(argv), cli, err));
    assert(cli.services.size() == 2);
    assert(cli.services[0].model_path == "a.gguf");
    assert(cli.services[0].port == 9001);
    assert(cli.services[0].alias == "a");
    assert(cli.services[1].model_path == "b.gguf");
    assert(cli.services[1].port == 9002);
    assert(cli.services[1].pooling_override == 2);
    assert(cli.device == EncoderDeviceMode::Cuda);
    assert(cli.cuda_device_spec == "01:00.0");
    assert(cli.cubin_path == "x.cubin");
  }
  // Doubled port refuses at parse time.
  {
    const char* argv[] = {"serve", "--model", "a.gguf", "--port", "9001",
                          "--model", "b.gguf", "--port", "9001"};
    EncoderCli cli;
    std::string err;
    assert(!parse_encoder_cli(9, const_cast<char**>(argv), cli, err));
    assert(err.find("duplicate --port") != std::string::npos);
  }
  // Two services on the default port refuse too.
  {
    const char* argv[] = {"serve", "--model", "a.gguf", "--model", "b.gguf"};
    EncoderCli cli;
    std::string err;
    assert(!parse_encoder_cli(5, const_cast<char**>(argv), cli, err));  // 5 entries: serve + 2x(--model,path)
  }
  // One --model behaves the same whatever the order of its flags.
  {
    const char* argv1[] = {"serve", "--port", "9100", "--alias", "m", "--model", "m.gguf",
                           "--device", "cpu", "--pooling", "mean"};
    const char* argv2[] = {"serve", "--device", "cpu", "--model", "m.gguf", "--pooling", "mean",
                           "--alias", "m", "--port", "9100"};
    EncoderCli c1, c2;
    std::string err;
    assert(parse_encoder_cli(11, const_cast<char**>(argv1), c1, err));
    assert(parse_encoder_cli(11, const_cast<char**>(argv2), c2, err));
    assert(c1.services.size() == 1 && c2.services.size() == 1);
    assert(c1.services[0].model_path == c2.services[0].model_path);
    assert(c1.services[0].port == c2.services[0].port);
    assert(c1.services[0].alias == c2.services[0].alias);
    assert(c1.services[0].pooling_override == c2.services[0].pooling_override);
    assert(c1.device == c2.device);
  }
  // Several models in one program are for CUDA and CPU only.
  for (const char* dev : {"aql", "auto"}) {
    const char* argv[] = {"serve", "--device", dev, "--hsaco", "x.hsaco", "--model", "a.gguf", "--port", "9001",
                          "--model", "b.gguf", "--port", "9002"};
    EncoderCli cli;
    std::string err;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    const bool refused = true;
#else
    const bool refused = std::string_view(dev) == "aql";  // elsewhere --hsaco is not read
#endif
    assert(parse_encoder_cli(13, const_cast<char**>(argv), cli, err) != refused);
    assert((err.find("one program for each model") != std::string::npos) == refused);
    EncoderCli single;
    err.clear();
    assert(parse_encoder_cli(9, const_cast<char**>(argv), single, err));
  }
  std::cout << "[ok] CLI multi-service, doubled port, single-model flag order\n";

  // --- Argument packer: offsets and values as launch_raw will read them -----
  {
    CudaArgPacker p;
    std::string err;
    assert(p.push_ptr(0x1000ull, err));
    assert(p.template push<int32_t>(42, err));
    assert(p.template push<float>(1.5f, err));
    assert(p.push_ptr(0x2000ull, err));
    const auto ptrs = p.arg_ptrs();
    assert(ptrs.size() == 4);
    assert(*static_cast<const uint64_t*>(ptrs[0]) == 0x1000ull);
    assert(*static_cast<const int32_t*>(ptrs[1]) == 42);
    assert(*static_cast<const float*>(ptrs[2]) == 1.5f);
    assert(*static_cast<const uint64_t*>(ptrs[3]) == 0x2000ull);
    // Every argument is 8-byte aligned and offsets are strictly increasing.
    for (size_t i = 0; i < ptrs.size(); ++i) {
      assert(reinterpret_cast<uintptr_t>(ptrs[i]) % 8 == 0);
      if (i > 0) assert(ptrs[i] > ptrs[i - 1]);
    }
    // A second push after alignment padding keeps the earlier slots intact.
    assert(p.template push<int32_t>(-7, err));
    const auto ptrs2 = p.arg_ptrs();
    assert(ptrs2.size() == 5);
    assert(*static_cast<const uint64_t*>(ptrs2[0]) == 0x1000ull);
    assert(*static_cast<const int32_t*>(ptrs2[1]) == 42);
    assert(*static_cast<const int32_t*>(ptrs2[4]) == -7);
  }
  std::cout << "[ok] CudaArgPacker offsets and values\n";

  // --- Upload piece arithmetic: every byte once, sizes not a multiple ------
  {
    const size_t piece = EncoderEngine::kUploadPieceBytes;
    auto check = [&](size_t n) {
      size_t covered = 0;
      for (const auto& [off, len] : EncoderEngine::upload_pieces(n, piece)) {
        assert(off == covered);  // contiguous, no overlap, no gap
        assert(len > 0 && len <= piece);
        covered += len;
      }
      assert(covered == n);
    };
    check(0);
    check(1);
    check(piece);
    check(piece + 1);
    check(3 * piece + 17);
    check(100ull * 1024 * 1024 + 12345);
    // A page is only given back when fully inside the piece.
    const size_t page = 4096;
    // Piece starting mid-page: first whole page starts at the next boundary.
    auto [first, count] = EncoderEngine::whole_pages_inside(100, 3 * page, page);
    assert(first == page && count == 2);
    // Piece ending mid-page: the straddling last page is kept.
    std::tie(first, count) = EncoderEngine::whole_pages_inside(0, 2 * page + 100, page);
    assert(first == 0 && count == 2);
    // Piece shorter than one page: nothing given back.
    std::tie(first, count) = EncoderEngine::whole_pages_inside(100, 100, page);
    assert(count == 0);
    // Exact page-aligned piece gives back every page.
    std::tie(first, count) = EncoderEngine::whole_pages_inside(0, 4 * page, page);
    assert(first == 0 && count == 4);
  }
  std::cout << "[ok] upload piece arithmetic and whole-page drops\n";
}

// Hidden states of every stage, to compare two machines: model and ids, then for
// each stage a header line and a line of values.
bool write_layers_file(const std::string& path, const EncoderArchConfig& cfg, const std::vector<int32_t>& ids,
                       const std::vector<std::vector<float>>& stages, std::string& err) {
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  ofs << "annul-encoder-layers 1\nmodel " << cfg.arch_name << "\nhidden " << cfg.hidden << "\nids";
  for (int32_t id : ids) ofs << ' ' << id;
  ofs << "\n";
  ofs.precision(9);
  for (size_t st = 0; st < stages.size(); ++st) {
    ofs << "stage " << st << ' ' << stages[st].size() << "\n";
    for (float v : stages[st]) ofs << v << ' ';
    ofs << "\n";
  }
  ofs.flush();
  if (!ofs) { err = "cannot write " + path; return false; }
  return true;
}

bool read_layers_file(const std::string& path, const EncoderArchConfig& cfg, const std::vector<int32_t>& ids,
                      std::vector<std::vector<float>>& stages, std::string& err) {
  std::ifstream ifs(path, std::ios::binary);
  std::string line, key, model;
  if (!ifs || !std::getline(ifs, line) || line != "annul-encoder-layers 1") { err = "not a layers file: " + path; return false; }
  std::vector<int32_t> file_ids;
  stages.clear();
  while (std::getline(ifs, line)) {
    std::istringstream ss(line);
    if (!(ss >> key)) continue;
    if (key == "model") {
      ss >> model;
    } else if (key == "ids") {
      for (int32_t v; ss >> v;) file_ids.push_back(v);
    } else if (key == "stage") {
      size_t st = 0, n = 0;
      if (!(ss >> st >> n) || st != stages.size() || !std::getline(ifs, line)) { err = "broken stage in " + path; return false; }
      std::istringstream vs(line);
      std::vector<float> values;
      for (float v; vs >> v;) values.push_back(v);
      if (values.size() != n) { err = "stage " + std::to_string(st) + " is cut short in " + path; return false; }
      stages.push_back(std::move(values));
    }
  }
  if (model != cfg.arch_name || file_ids != ids) { err = "the file is of another model or text: " + path; return false; }
  return true;
}

// A listener that ends unasked ends the others too, and the program says so.
void run_listener_end_suite() {
  for (const bool asked_first : {false, true}) {
    const auto path = (std::filesystem::temp_directory_path() /
                       ("annul_encoder_listener." + std::to_string(::getpid()) + ".gguf")).string();
    {
      TinyGgufBuilder b;
      build_tiny_bert(b, false);
      add_bert_tokenizer(b, false);
      const auto blob = b.build();
      std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(blob.data()),
                                                  static_cast<std::streamsize>(blob.size()));
    }
    EncoderCli cli;
    cli.device = EncoderDeviceMode::Cpu;
    std::vector<std::unique_ptr<kps::serve::EncoderService>> services;
    std::string err;
    for (int i = 0; i < 2; ++i) {
      EncoderServiceCli one;
      one.model_path = path;
      one.port = 0;
      services.push_back(std::make_unique<kps::serve::EncoderService>());
      assert(kps::serve::build_encoder_service(one, cli, *services.back(), err));
    }
    std::atomic<bool> asked{asked_first};
    std::thread ender([&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      services[1]->edge->stop();
    });
    const int code = kps::serve::serve_all(services, asked);
    ender.join();
    assert(code == (asked_first ? 0 : 1));
    std::filesystem::remove(path);
  }
  std::cout << "[ok] a listener that ends by itself ends the program with 1\n";
}

// What the review of the first version found, as far as no GPU is needed.
void run_refusal_suite() {
  std::string err;
  // A pooling whose head the model does not have is refused at load.
  {
    TinyGgufBuilder b;
    build_tiny_bert(b, false);
    const auto blob = b.build();
    for (const auto pool : {EncoderPoolingKind::SpladeMlm, EncoderPoolingKind::RankMeanGelu}) {
      EncoderEngine eng;
      EncoderEngineOptions opts;
      opts.device = EncoderDeviceMode::Cpu;
      opts.pooling_override = static_cast<int32_t>(pool);
      assert(!eng.load_model_from_memory(blob, opts, err));
      assert(err.find("missing") != std::string::npos);
    }
    // What --dump-layers writes, --compare-layers reads.
    EncoderEngine eng;
    EncoderEngineOptions opts;
    opts.device = EncoderDeviceMode::Cpu;
    assert(eng.load_model_from_memory(blob, opts, err));
    const std::vector<int32_t> ids = {0, 3, 5, 7, 2};
    std::vector<std::vector<float>> stages(static_cast<size_t>(eng.config().n_layers) + 2u), back;
    for (size_t st = 0; st < stages.size(); ++st) assert(eng.forward_hidden(ids, static_cast<int32_t>(st), stages[st], err));
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("annul_encoder_layers." + std::to_string(::getpid()))).string();
    assert(write_layers_file(path, eng.config(), ids, stages, err));
    assert(read_layers_file(path, eng.config(), ids, back, err));
    assert(back == stages);
    assert(!read_layers_file(path, eng.config(), {0, 3}, back, err));
    std::filesystem::remove(path);
  }
  // A card number is a selector like an address: one that is not there is refused.
  assert(EncoderEngine::cuda_selector(2, "") == "2");
  assert(EncoderEngine::cuda_selector(2, "0000:03:00.0") == "0000:03:00.0");
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  {
    int dev = -1, ordinal = -1;
    std::string bdf;
    auto pick = [&](const std::string& spec) {
      return kps::keel::catalyst_cuda::detail::select_cuda_device_by_spec(
          2, 0, spec, [](const std::string&, int&) { return false; },
          [](int i, int& out) { out = i; return true; },
          [](int i, std::string& out) { out = "0000:0" + std::to_string(i + 1) + ":00.0"; return true; },
          dev, ordinal, bdf, err);
    };
    assert(pick(EncoderEngine::cuda_selector(1, "")) && ordinal == 1);
    assert(!pick(EncoderEngine::cuda_selector(2, "")));
  }
#endif
  // A lost card ends the process even while a thread waits for ever.
  {
    const pid_t pid = ::fork();
    assert(pid >= 0);
    if (pid == 0) {
      kps::serve::end_process_after(std::chrono::milliseconds(100), 3);
      for (;;) ::pause();
    }
    int status = 0;
    assert(::waitpid(pid, &status, 0) == pid);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 3);
  }
  std::cout << "[ok] missing head, unknown card, layer files, forced end\n";
}

void run_synthetic_suite(const std::string& hsaco_path, const std::string& cubin_path,
                         uint32_t device_ordinal, const std::string& cuda_device_spec) {
  (void)cuda_device_spec;
  run_gpu_free_suite();
  run_serve_two_services_suite();
  run_refusal_suite();
  run_listener_end_suite();
  const std::vector<int32_t> ids_short = {0, 3, 5, 7, 2};
  // CPU-only stop-stage check: the last stage pooled by hand (CLS token,
  // L2-normalized) equals the normal forward output, bit for bit.
  {
    TinyGgufBuilder b;
    build_tiny_bert(b, false);
    EncoderEngine eng;
    EncoderEngineOptions opts;
    opts.device = EncoderDeviceMode::Cpu;
    std::string err;
    const std::vector<uint8_t> blob = b.build();  // the engine reads the weights from here
    assert(eng.load_model_from_memory(blob, opts, err));
    std::vector<float> hidden, normal;
    assert(eng.forward_hidden(ids_short, eng.config().n_layers + 1, hidden, err));
    assert(eng.forward_ids_cpu(ids_short, normal, err));
    assert(hidden.size() == ids_short.size() * static_cast<size_t>(eng.config().hidden));
    // CLS pooling: first token, then L2-normalize.
    std::vector<float> pooled(hidden.begin(), hidden.begin() + eng.config().hidden);
    double sq = 0.0;
    for (float v : pooled) sq += static_cast<double>(v) * static_cast<double>(v);
    const float inv = (sq > 0.0) ? static_cast<float>(1.0 / std::sqrt(sq)) : 1.0f;
    for (float& v : pooled) v *= inv;
    assert(pooled == normal);
    std::cout << "[ok] CPU stop stage n_layers+1 pooled by hand == forward\n";
  }
  std::vector<int32_t> ids_wmma24(24u);
  for (size_t i = 0; i < ids_wmma24.size(); ++i) ids_wmma24[i] = static_cast<int32_t>((i * 7u + 1u) % 32u);
  std::vector<int32_t> ids_wmma68(68u);
  for (size_t i = 0; i < ids_wmma68.size(); ++i) ids_wmma68[i] = static_cast<int32_t>((i * 5u + 3u) % 32u);

  // The layer probe on a GPU against the CPU, before the first full forward:
  // what an earlier forward left in the buffers must not pass for an answer.
  auto check_probe = [&](const char* name, EncoderEngine& cpu, EncoderEngine& gpu,
                         const std::vector<int32_t>& ids) {
    const int32_t last = cpu.config().n_layers + 1;
    for (const int32_t stage : {0, 1, last}) {
      std::vector<float> want, got;
      std::string perr;
      if (!cpu.forward_hidden(ids, stage, want, perr) || !gpu.forward_hidden(ids, stage, got, perr)) {
        std::cerr << "[fail] probe " << name << " stage " << stage << ": " << perr << "\n";
        _exit(6);
      }
      compare_vecs((std::string(name) + " probe stage " + std::to_string(stage)).c_str(), want, got, 5e-3f);
    }
  };
  (void)check_probe;

  auto check_case = [&](const char* name, const std::vector<uint8_t>& blob,
                        const std::vector<int32_t>& ids,
                        EncoderPoolingKind expect_pool, size_t expect_dim, float tol) {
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
    std::cout << "[ok] CPU " << name << " seq=" << ids.size()
              << " dim=" << cpu_out.size() << " v0=" << cpu_out[0] << "\n";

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
        check_probe(name, eng, gpu, ids);
        std::vector<float> gpu_out;
        auto beyond = ids;
        beyond.back() = eng.config().vocab_size;
        std::vector<std::vector<float>> none;
        if (gpu.forward_ids_aql(beyond, gpu_out, gerr) ||
            gpu.forward_batch_ids_aql(std::vector<std::vector<int32_t>>{ids, beyond}, none, gerr) ||
            gerr.find("out of range") == std::string::npos || gpu.device_failed()) {
          std::cerr << "[fail] an id beyond the table was taken: " << name << "\n";
          _exit(7);
        }
        if (!gpu.forward_ids_aql(ids, gpu_out, gerr)) {
          std::cerr << "[fail] AQL forward " << name << ": " << gerr << "\n";
          _exit(2);
        }
        compare_vecs(name, cpu_out, gpu_out, tol);
      });
    }
#else
    (void)hsaco_path;
    (void)device_ordinal;
    (void)tol;
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    if (!cubin_path.empty()) {
      run_isolated(name, [&]() {
        EncoderEngine gpu;
        EncoderEngineOptions gopts;
        gopts.device = EncoderDeviceMode::Cuda;
        gopts.device_ordinal = device_ordinal;
        gopts.cubin_path = cubin_path;
        gopts.cuda_device_spec = cuda_device_spec;
        std::string gerr;
        if (!gpu.load_model_from_memory(blob, gopts, gerr)) {
          std::cerr << "[fail] CUDA load " << name << ": " << gerr << "\n";
          _exit(1);
        }
        check_probe(name, eng, gpu, ids);
        std::vector<float> gpu_out;
        auto beyond = ids;
        beyond.back() = eng.config().vocab_size;
        std::vector<std::vector<float>> none;
        if (gpu.forward_ids_cuda(beyond, gpu_out, gerr) ||
            gpu.forward_batch_ids_cuda(std::vector<std::vector<int32_t>>{ids, beyond}, none, gerr) ||
            gerr.find("out of range") == std::string::npos || gpu.device_failed()) {
          std::cerr << "[fail] an id beyond the table was taken: " << name << "\n";
          _exit(7);
        }
        if (!gpu.forward_ids_cuda(ids, gpu_out, gerr)) {
          std::cerr << "[fail] CUDA forward " << name << ": " << gerr << "\n";
          _exit(2);
        }
        // CUDA picks kernels by head_dim / n only, so even the short cases
        // run through FP16 WMMA inputs, not the FP32 plain kernel. Hence the
        // WMMA tolerance (3e-3) for every CUDA case; AMD keeps its 2e-4 for
        // short cases because its rows-and-columns rule still takes the FP32
        // plain kernel there.
        compare_vecs(name, cpu_out, gpu_out, 3e-3f);
      });
    }
#else
    (void)cubin_path;
#endif
  };

  // Small-M (<16) coalesced GEMM path
  { TinyGgufBuilder b; build_tiny_bert(b, false); check_case("bert_cls", b.build(), ids_short, EncoderPoolingKind::Cls, 64u, 2e-4f); }
  { TinyGgufBuilder b; build_tiny_bert(b, true); check_case("distilbert_splade", b.build(), ids_short, EncoderPoolingKind::SpladeMlm, 32u, 2e-4f); }
  { TinyGgufBuilder b; build_tiny_modernbert(b); check_case("modernbert_rank", b.build(), ids_short, EncoderPoolingKind::RankMeanGelu, 1u, 2e-4f); }

  // WMMA (>=16) + Tiled FlashAttention (global + SWA, multi-tile M=68 > 64)
  { TinyGgufBuilder b; build_tiny_bert(b, false, 128, 256, 32, 32, 2); check_case("bert_cls_wmma24", b.build(), ids_wmma24, EncoderPoolingKind::Cls, 128u, 3e-3f); }
  { TinyGgufBuilder b; build_tiny_modernbert(b, 128, 192, 32, 128, 3, 2, 16u); check_case("modernbert_rank_wmma68", b.build(), ids_wmma68, EncoderPoolingKind::RankMeanGelu, 1u, 3e-3f); }

  // Wave32 WMMA FlashAttention-2 (hd=64, multi-BQ64 tiles) + 64x128 WMMA GEMM
  std::vector<int32_t> ids_fa135(135u);
  for (size_t i = 0; i < ids_fa135.size(); ++i) ids_fa135[i] = static_cast<int32_t>((i * 13u + 5u) % 32u);
  std::vector<int32_t> ids_fa150(150u);
  for (size_t i = 0; i < ids_fa150.size(); ++i) ids_fa150[i] = static_cast<int32_t>((i * 9u + 7u) % 32u);
  { TinyGgufBuilder b; build_tiny_bert(b, false, 256, 512, 32, 256, 4); check_case("bert_cls_wmma_fa135", b.build(), ids_fa135, EncoderPoolingKind::Cls, 256u, 3e-3f); }
  { TinyGgufBuilder b; build_tiny_modernbert(b, 256, 384, 32, 256, 3, 4, 64u); check_case("modernbert_rank_wmma_fa150", b.build(), ids_fa150, EncoderPoolingKind::RankMeanGelu, 1u, 3e-3f); }

  // Packed varlen batching parity (B=1, 4, 6, 8, 20 heterogeneous lengths)
  auto check_varlen_batch = [&](const char* name, const std::vector<uint8_t>& blob,
                                const std::vector<int32_t>& lens) {
    std::vector<std::vector<int32_t>> seqs;
    seqs.reserve(lens.size());
    for (size_t b = 0; b < lens.size(); ++b) {
      std::vector<int32_t> s(static_cast<size_t>(lens[b]));
      for (int32_t i = 0; i < lens[b]; ++i) {
        s[static_cast<size_t>(i)] = static_cast<int32_t>((b * 11u + static_cast<size_t>(i) * 5u + 1u) % 32u);
      }
      seqs.push_back(std::move(s));
    }

    EncoderEngine cpu;
    EncoderEngineOptions copts;
    copts.device = EncoderDeviceMode::Cpu;
    std::string err;
    assert(cpu.load_model_from_memory(blob, copts, err));
    std::vector<std::vector<float>> cpu_seq(seqs.size());
    for (size_t i = 0; i < seqs.size(); ++i) {
      assert(cpu.forward_ids_cpu(seqs[i], cpu_seq[i], err));
    }
    std::vector<std::vector<float>> cpu_bat;
    assert(cpu.forward_batch_ids(seqs, cpu_bat, err));
    assert(cpu_bat.size() == seqs.size());
    for (size_t i = 0; i < seqs.size(); ++i) {
      compare_vecs(name, cpu_seq[i], cpu_bat[i], 1e-6f);
    }

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (!hsaco_path.empty()) {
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
        std::vector<std::vector<float>> gpu_bat;
        if (!gpu.forward_batch_ids_aql(seqs, gpu_bat, gerr)) {
          std::cerr << "[fail] AQL varlen batch " << name << ": " << gerr << "\n";
          _exit(2);
        }
        assert(gpu_bat.size() == seqs.size());
        double max_vs_cpu = 0.0;
        for (size_t i = 0; i < seqs.size(); ++i) {
          assert(gpu_bat[i].size() == cpu_seq[i].size());
          for (size_t j = 0; j < gpu_bat[i].size(); ++j) {
            max_vs_cpu = std::max(max_vs_cpu,
                                  std::fabs(static_cast<double>(gpu_bat[i][j]) -
                                            static_cast<double>(cpu_seq[i][j])));
          }
        }
        std::cout << "[parity] AQL varlen " << name << " B=" << seqs.size()
                  << " max_abs_vs_cpu=" << max_vs_cpu << "\n";
        assert(max_vs_cpu <= 3e-3);
      });
    }
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (!cubin_path.empty()) {
        run_isolated(name, [&]() {
          EncoderEngine gpu;
          EncoderEngineOptions gopts;
          gopts.device = EncoderDeviceMode::Cuda;
          gopts.device_ordinal = device_ordinal;
          gopts.cubin_path = cubin_path;
          gopts.cuda_device_spec = cuda_device_spec;
          std::string gerr;
          if (!gpu.load_model_from_memory(blob, gopts, gerr)) {
            std::cerr << "[fail] CUDA load " << name << ": " << gerr << "\n";
            _exit(1);
          }
          std::vector<std::vector<float>> gpu_bat;
          if (!gpu.forward_batch_ids_cuda(seqs, gpu_bat, gerr)) {
            std::cerr << "[fail] CUDA varlen batch " << name << ": " << gerr << "\n";
            _exit(2);
          }
          assert(gpu_bat.size() == seqs.size());
          double max_vs_cpu = 0.0;
          for (size_t i = 0; i < seqs.size(); ++i) {
            assert(gpu_bat[i].size() == cpu_seq[i].size());
            for (size_t j = 0; j < gpu_bat[i].size(); ++j) {
              max_vs_cpu = std::max(max_vs_cpu,
                                    std::fabs(static_cast<double>(gpu_bat[i][j]) -
                                              static_cast<double>(cpu_seq[i][j])));
            }
          }
          std::cout << "[parity] CUDA varlen " << name << " B=" << seqs.size()
                    << " max_abs_vs_cpu=" << max_vs_cpu << "\n";
          assert(max_vs_cpu <= 3e-3);
          // CUDA picks kernels by head_dim / n only, so the same text alone
          // and in a batch takes the same route: the results must be bit for
          // bit equal, and a repeat must be bit for bit equal too.
          std::vector<std::vector<float>> gpu_bat2;
          if (!gpu.forward_batch_ids_cuda(seqs, gpu_bat2, gerr)) {
            std::cerr << "[fail] CUDA varlen repeat " << name << ": " << gerr << "\n";
            _exit(3);
          }
          for (size_t i = 0; i < seqs.size(); ++i) {
            assert(gpu_bat[i] == gpu_bat2[i]);
            std::vector<float> alone;
            if (!gpu.forward_ids_cuda(seqs[i], alone, gerr)) {
              std::cerr << "[fail] CUDA alone " << name << " seq " << i << ": " << gerr << "\n";
              _exit(4);
            }
            if (alone != gpu_bat[i]) {
              std::cerr << "[fail] CUDA alone-vs-batched differs for " << name
                        << " seq " << i << "\n";
              _exit(5);
            }
          }
          std::cout << "[parity] CUDA varlen " << name << " alone==batched, repeat==repeat\n";
        });
      }
#else
      (void)cubin_path;
#endif
  };

  { TinyGgufBuilder b; build_tiny_bert(b, false, 64, 128, 32, 64, 2);
    check_varlen_batch("varlen_bert_b8", b.build(), {3, 19, 7, 35, 1, 16, 24, 5}); }
  { TinyGgufBuilder b; build_tiny_bert(b, true, 64, 128, 32, 64, 2);
    check_varlen_batch("varlen_splade_b4", b.build(), {4, 18, 9, 25}); }
  { TinyGgufBuilder b; build_tiny_modernbert(b, 64, 96, 32, 64, 3, 2, 16u);
    check_varlen_batch("varlen_modernbert_b20", b.build(),
                       {3, 17, 6, 29, 2, 16, 21, 9, 14, 33, 5, 18, 8, 27, 4, 15, 22, 11, 7, 19}); }
  // Varlen WMMA FlashAttention-2 (hd=64, multi-BQ64 + short seqs mixed) + 64x128 WMMA GEMM
  { TinyGgufBuilder b; build_tiny_bert(b, false, 256, 512, 32, 256, 4);
    check_varlen_batch("varlen_bert_fa_b6", b.build(), {5, 130, 64, 71, 19, 145}); }
  { TinyGgufBuilder b; build_tiny_modernbert(b, 256, 384, 32, 256, 3, 4, 64u);
    check_varlen_batch("varlen_modernbert_fa_b6", b.build(), {5, 130, 64, 71, 19, 145}); }

  // Requests that need several GPU batches: over the token cap (40 x 60 > 2048)
  // and over the SPLADE output cap (40 > 32).
  { TinyGgufBuilder b; build_tiny_modernbert(b, 64, 96, 32, 64, 6, 2, 16u);
    check_varlen_batch("varlen_two_batches_tokens", b.build(), std::vector<int32_t>(40, 60)); }
  { TinyGgufBuilder b; build_tiny_bert(b, true, 64, 128, 32, 64, 8);
    check_varlen_batch("varlen_two_batches_splade", b.build(), std::vector<int32_t>(40, 9)); }

#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  if (!cubin_path.empty()) {
    // One engine, two models: the second has no position or type table, and
    // must not see the first one's.
    TinyGgufBuilder b1, b2;
    build_tiny_bert(b1, false);
    build_tiny_modernbert(b2);
    const auto first = b1.build(), second = b2.build();
    run_isolated("reload", [&]() {
      EncoderEngine cpu, gpu;
      EncoderEngineOptions copts, gopts;
      copts.device = EncoderDeviceMode::Cpu;
      gopts.device = EncoderDeviceMode::Cuda;
      gopts.device_ordinal = device_ordinal;
      gopts.cubin_path = cubin_path;
      gopts.cuda_device_spec = cuda_device_spec;
      std::string e;
      std::vector<float> want, got;
      if (!cpu.load_model_from_memory(second, copts, e) || !cpu.forward_ids_cpu(ids_short, want, e) ||
          !gpu.load_model_from_memory(first, gopts, e) || !gpu.forward_ids_cuda(ids_short, got, e) ||
          !gpu.load_model_from_memory(second, gopts, e) || !gpu.forward_ids_cuda(ids_short, got, e)) {
        std::cerr << "[fail] CUDA reload: " << e << "\n";
        _exit(1);
      }
      compare_vecs("reload", want, got, 3e-3f);
    });
  }
#endif

  run_tokenizer_edge_case_suite();
  run_wire_contract_suite();
}

// Reference file for real-model mode: carries the model identity (arch,
// pooling, output_dim), the token ids and the expected vector. Written once
// from the CPU reference (very slow at 8192 tokens) and read back so a GPU
// parity run can compare without recomputing the reference.
bool write_ref_file(const std::string& path, const EncoderArchConfig& cfg,
                    const std::vector<int32_t>& ids, const std::vector<float>& vec,
                    std::string& err) {
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs) { err = "cannot open ref file for write: " + path; return false; }
  ofs << "annul-encoder-ref 1\n";
  ofs << "model " << cfg.arch_name << "\n";
  ofs << "pooling " << EncoderEngine::pooling_name(cfg.pooling) << "\n";
  ofs << "output_dim " << cfg.output_dim() << "\n";
  ofs << "ids";
  for (int32_t id : ids) ofs << ' ' << id;
  ofs << "\nvec";
  ofs.precision(9);
  for (float v : vec) ofs << ' ' << std::scientific << v << std::defaultfloat;
  ofs << "\n";
  if (!ofs) { err = "failed writing ref file: " + path; return false; }
  return true;
}

bool read_ref_file(const std::string& path, const EncoderArchConfig& cfg,
                   const std::vector<int32_t>& ids, std::vector<float>& vec_out,
                   std::string& err) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) { err = "cannot open ref file: " + path; return false; }
  std::string line;
  std::string ref_model, ref_pooling;
  int64_t ref_dim = -1;
  std::vector<int32_t> ref_ids;
  bool have_ids = false;
  while (std::getline(ifs, line)) {
    if (line.rfind("annul-encoder-ref ", 0) == 0) {
      if (line != "annul-encoder-ref 1") { err = "unsupported ref format: " + line; return false; }
      continue;
    }
    std::istringstream ss(line);
    std::string key;
    if (!(ss >> key)) continue;
    if (key == "model") {
      ss >> ref_model;
    } else if (key == "pooling") {
      ss >> ref_pooling;
    } else if (key == "output_dim") {
      ss >> ref_dim;
    } else if (key == "ids") {
      int32_t v;
      while (ss >> v) ref_ids.push_back(v);
      have_ids = true;
    } else if (key == "vec") {
      double v;
      while (ss >> v) vec_out.push_back(static_cast<float>(v));
    } else {
      err = "unknown ref key: " + key;
      return false;
    }
  }
  if (ref_model != cfg.arch_name) {
    err = "ref model identity mismatch: ref='" + ref_model + "' model='" + cfg.arch_name + "'";
    return false;
  }
  if (ref_pooling != EncoderEngine::pooling_name(cfg.pooling)) {
    err = "ref pooling mismatch: ref='" + ref_pooling + "' model='" +
          EncoderEngine::pooling_name(cfg.pooling) + "'";
    return false;
  }
  if (ref_dim != cfg.output_dim()) {
    err = "ref output_dim mismatch: ref=" + std::to_string(ref_dim) +
          " model=" + std::to_string(cfg.output_dim());
    return false;
  }
  if (!have_ids || ref_ids != ids) {
    err = "ref token ids do not match the encoded ids for this input";
    return false;
  }
  if (vec_out.size() != static_cast<size_t>(cfg.output_dim())) {
    err = "ref vector size " + std::to_string(vec_out.size()) +
          " != output_dim " + std::to_string(cfg.output_dim());
    return false;
  }
  for (float v : vec_out) {
    if (!std::isfinite(v)) { err = "ref vector contains a non-finite value"; return false; }
  }
  return true;
}
// --read-ref with no text given: take the token ids from the file, range-
// checked against the vocabulary and max_seq, instead of encoding.
bool read_ref_file_from_ids(const std::string& path, const EncoderArchConfig& cfg,
                            int32_t max_seq, std::vector<int32_t>& ids_out,
                            std::vector<float>& vec_out, std::string& err) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) { err = "cannot open ref file: " + path; return false; }
  std::string line;
  std::string ref_model, ref_pooling;
  int64_t ref_dim = -1;
  bool have_ids = false;
  while (std::getline(ifs, line)) {
    if (line.rfind("annul-encoder-ref ", 0) == 0) {
      if (line != "annul-encoder-ref 1") { err = "unsupported ref format: " + line; return false; }
      continue;
    }
    std::istringstream ss(line);
    std::string key;
    if (!(ss >> key)) continue;
    if (key == "model") {
      ss >> ref_model;
    } else if (key == "pooling") {
      ss >> ref_pooling;
    } else if (key == "output_dim") {
      ss >> ref_dim;
    } else if (key == "ids") {
      int32_t v;
      while (ss >> v) ids_out.push_back(v);
      have_ids = true;
    } else if (key == "vec") {
      double v;
      while (ss >> v) vec_out.push_back(static_cast<float>(v));
    } else {
      err = "unknown ref key: " + key;
      return false;
    }
  }
  if (ref_model != cfg.arch_name) {
    err = "ref model identity mismatch: ref='" + ref_model + "' model='" + cfg.arch_name + "'";
    return false;
  }
  if (ref_pooling != EncoderEngine::pooling_name(cfg.pooling)) {
    err = "ref pooling mismatch: ref='" + ref_pooling + "' model='" +
          EncoderEngine::pooling_name(cfg.pooling) + "'";
    return false;
  }
  if (ref_dim != cfg.output_dim()) {
    err = "ref output_dim mismatch: ref=" + std::to_string(ref_dim) +
          " model=" + std::to_string(cfg.output_dim());
    return false;
  }
  if (!have_ids || ids_out.empty()) {
    err = "ref file carries no token ids";
    return false;
  }
  if (static_cast<int32_t>(ids_out.size()) > max_seq) {
    err = "ref token count " + std::to_string(ids_out.size()) +
          " exceeds max_seq " + std::to_string(max_seq);
    return false;
  }
  for (int32_t id : ids_out) {
    if (id < 0 || id >= cfg.vocab_size) {
      err = "ref token id " + std::to_string(id) + " out of vocabulary " +
            std::to_string(cfg.vocab_size);
      return false;
    }
  }
  if (vec_out.size() != static_cast<size_t>(cfg.output_dim())) {
    err = "ref vector size " + std::to_string(vec_out.size()) +
          " != output_dim " + std::to_string(cfg.output_dim());
    return false;
  }
  for (float v : vec_out) {
    if (!std::isfinite(v)) { err = "ref vector contains a non-finite value"; return false; }
  }
  return true;
}

// One line per stage: the largest gap, and the gap's length over the reference's.
void print_stage_gap(const char* tag, int32_t stage, const std::vector<float>& ref, const std::vector<float>& got) {
  double max_abs = 0.0, diff_sq = 0.0, ref_sq = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
    max_abs = std::max(max_abs, std::fabs(d));
    diff_sq += d * d;
    ref_sq += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
  }
  const double rel = (ref_sq > 0.0) ? std::sqrt(diff_sq) / std::sqrt(ref_sq) : 0.0;
  std::cout << tag << "stage=" << stage << " max_abs=" << max_abs << " rel=" << rel << "\n";
}

// Layer probe: one line per stage, the largest gap and the relative gap
// (L2 of the difference over L2 of the reference), CPU against the GPU in use.
int run_layer_probe(EncoderEngine& cpu, EncoderEngine* gpu,
                    const std::vector<int32_t>& ids, const EncoderArchConfig& cfg,
                    const std::string& dump_path, const std::string& compare_path,
                    std::string& err) {
  const int32_t n_stages = cfg.n_layers + 2;
  std::vector<std::vector<float>> gpu_stages;
  for (int32_t stage = 0; stage < n_stages; ++stage) {
    std::vector<float> ref, got;
    if (!cpu.forward_hidden(ids, stage, ref, err)) {
      std::cerr << "CPU probe stage " << stage << " failed: " << err << "\n";
      return 1;
    }
    if (gpu) {
      if (!gpu->forward_hidden(ids, stage, got, err)) {
        std::cerr << "GPU probe stage " << stage << " failed: " << err << "\n";
        return 1;
      }
      print_stage_gap("", stage, ref, got);
      gpu_stages.push_back(std::move(got));
    }
  }
  if (!dump_path.empty() && gpu) {
    if (!write_layers_file(dump_path, cfg, ids, gpu_stages, err)) {
      std::cerr << "dump-layers failed: " << err << "\n";
      return 1;
    }
    std::cout << "[probe] dumped " << dump_path << "\n";
  }
  if (!compare_path.empty()) {
    std::vector<std::vector<float>> other;
    if (!read_layers_file(compare_path, cfg, ids, other, err)) {
      std::cerr << "compare-layers failed: " << err << "\n";
      return 1;
    }
    if (other.size() != gpu_stages.size()) {
      std::cerr << "compare-layers: " << other.size() << " stages in the file, " << gpu_stages.size() << " here\n";
      return 1;
    }
    for (size_t st = 0; st < other.size(); ++st) {
      if (other[st].size() != gpu_stages[st].size()) {
        std::cerr << "[compare] stage " << st << " size mismatch\n";
        return 1;
      }
      print_stage_gap("[compare] ", static_cast<int32_t>(st), other[st], gpu_stages[st]);
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path;
  std::string hsaco_path;
  std::string cubin_path;
  std::string cuda_device_spec;
  std::string write_ref_path;
  std::string read_ref_path;
  std::string text = "hello world";
  std::string query;
  std::string doc;
  int32_t gelu_override = -1;
  uint32_t device_ordinal = 0;
  bool dump_json = false;
  bool probe_layers = false;
  std::string dump_layers_path;
  std::string compare_layers_path;

  for (int i = 1; i < argc; ++i) {
    const std::string_view a(argv[i]);
    if (a == "--model" && i + 1 < argc) model_path = argv[++i];
    else if (a == "--hsaco" && i + 1 < argc) hsaco_path = argv[++i];
    else if (a == "--cubin" && i + 1 < argc) cubin_path = argv[++i];
    else if (a == "--cuda-device" && i + 1 < argc) cuda_device_spec = argv[++i];
    else if (a == "--write-ref" && i + 1 < argc) write_ref_path = argv[++i];
    else if (a == "--read-ref" && i + 1 < argc) read_ref_path = argv[++i];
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
    } else if (a == "--probe-layers") {
      probe_layers = true;
    } else if (a == "--dump-layers" && i + 1 < argc) {
      dump_layers_path = argv[++i];
    } else if (a == "--compare-layers" && i + 1 < argc) {
      compare_layers_path = argv[++i];
    }
  }

  if (model_path.empty()) {
    run_synthetic_suite(hsaco_path, cubin_path, device_ordinal, cuda_device_spec);
    std::cout << "ALL_SYNTHETIC_ENCODER_TESTS_PASS\n";
    return 0;
  }

  EncoderEngine cpu;
  EncoderEngineOptions opts;
  opts.device = EncoderDeviceMode::Cpu;
  opts.device_ordinal = device_ordinal;
  opts.cuda_device_spec = cuda_device_spec;
  opts.gelu_tanh_override = gelu_override;
  std::string err;
  if (!cpu.load(model_path, opts, err)) {
    std::cerr << "CPU load failed: " << err << "\n";
    return 1;
  }

  const auto& cfg = cpu.config();
  std::vector<int32_t> ids;
  std::vector<float> expected;
  // With no text given, --read-ref takes the token ids from the file
  // (range-checked); with a text given, the ids are encoded and a mismatch
  // against the file fails loudly.
  const bool no_input = query.empty() && doc.empty() && text.empty();
  if (!read_ref_path.empty() && no_input) {
    if (!read_ref_file_from_ids(read_ref_path, cfg, cpu.max_seq(), ids, expected, err)) {
      std::cerr << "read-ref failed: " << err << "\n";
      return 1;
    }
  } else {
    ids = (!query.empty() || !doc.empty())
              ? cpu.tokenizer().encode_pair(query, doc, cpu.max_seq())
              : cpu.tokenizer().encode_single(text, cpu.max_seq());
    if (!read_ref_path.empty()) {
      // Skip the (very slow) CPU forward: validate the stored reference
      // against this model and input, then compare the GPU runs to it.
      if (!read_ref_file(read_ref_path, cfg, ids, expected, err)) {
        std::cerr << "read-ref failed: " << err << "\n";
        return 1;
      }
    } else {
      if (!cpu.forward_ids_cpu(ids, expected, err)) {
        std::cerr << "CPU forward failed: " << err << "\n";
        return 1;
      }
      if (!write_ref_path.empty()) {
        if (!write_ref_file(write_ref_path, cfg, ids, expected, err)) {
          std::cerr << "write-ref failed: " << err << "\n";
          return 1;
        }
        std::cout << "[ref] wrote " << write_ref_path << " dim=" << expected.size() << "\n";
      }
    }
  }

  std::vector<float> shown = expected;
  EncoderEngine gpu;
  bool have_gpu = false;
  if (!hsaco_path.empty()) {
    opts.device = EncoderDeviceMode::Aql;
    opts.hsaco_path = hsaco_path;
    if (!gpu.load(model_path, opts, err)) {
      std::cerr << "AQL load failed: " << err << "\n";
      return 1;
    }
    have_gpu = true;
    std::vector<float> gpu_out;
    if (!gpu.forward_ids_aql(ids, gpu_out, err)) {
      std::cerr << "AQL forward failed: " << err << "\n";
      return 1;
    }
    compare_vecs(cfg.arch_name.c_str(), expected, gpu_out, 5e-3f);
    shown = std::move(gpu_out);
  }
  if (!cubin_path.empty()) {
    opts.device = EncoderDeviceMode::Cuda;
    opts.cubin_path = cubin_path;
    if (!gpu.load(model_path, opts, err)) {
      std::cerr << "CUDA load failed: " << err << "\n";
      return 1;
    }
    have_gpu = true;
    std::vector<float> gpu_out;
    if (!gpu.forward_ids_cuda(ids, gpu_out, err)) {
      std::cerr << "CUDA forward failed: " << err << "\n";
      return 1;
    }
    compare_vecs(cfg.arch_name.c_str(), expected, gpu_out, 5e-3f);
    shown = std::move(gpu_out);
  }
  if (probe_layers || !dump_layers_path.empty() || !compare_layers_path.empty()) {
    if (run_layer_probe(cpu, have_gpu ? &gpu : nullptr, ids, cfg, dump_layers_path,
                        compare_layers_path, err) != 0) {
      return 1;
    }
  }

  std::cout << "arch=" << cfg.arch_name
            << " pooling=" << EncoderEngine::pooling_name(cfg.pooling)
            << " n_tok=" << ids.size() << " dim=" << shown.size() << "\n";
  if (dump_json) {
    std::cout << "IDS=[";
    for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
    std::cout << "]\nVEC=[";
    for (size_t i = 0; i < shown.size(); ++i) std::cout << (i ? "," : "") << shown[i];
    std::cout << "]\n";
  } else {
    std::cout << "HEAD=[";
    for (size_t i = 0; i < std::min<size_t>(6u, shown.size()); ++i) {
      std::cout << (i ? "," : "") << shown[i];
    }
    std::cout << "]\n";
  }
  return 0;
}
