// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Synthetic unit tests for BERT-CLS, DistilBERT-SPLADE, and ModernBERT-Rank
// (validates GGUF binding + CPU reference + optional Catalyst-AQL gfx1151 parity),
// plus optional live-model CLI mode:
//   annul_encoder_parity_test --model <gguf> [--hsaco <hsaco>] [--text <s>]
//                             [--query <q> --doc <d>] [--gelu erf|tanh]

#include "kps/keel/encoder_engine.hpp"
#include "kps/keel/encoder_http_wire.hpp"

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

void run_synthetic_suite(const std::string& hsaco_path, uint32_t device_ordinal) {
  const std::vector<int32_t> ids_short = {0, 3, 5, 7, 2};
  std::vector<int32_t> ids_wmma24(24u);
  for (size_t i = 0; i < ids_wmma24.size(); ++i) ids_wmma24[i] = static_cast<int32_t>((i * 7u + 1u) % 32u);
  std::vector<int32_t> ids_wmma68(68u);
  for (size_t i = 0; i < ids_wmma68.size(); ++i) ids_wmma68[i] = static_cast<int32_t>((i * 5u + 3u) % 32u);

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
        std::vector<float> gpu_out;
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

  run_tokenizer_edge_case_suite();
  run_wire_contract_suite();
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
