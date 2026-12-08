// SPDX-License-Identifier: Apache-2.0
// Standalone ASan+UBSan unit tests for Keel BPE Tokenizer v2 (Inkling2 profile,
// GGUF token_type/eot/padding parsing, parse_special control splitting,
// ignore_merges, token_to_piece, is_eog, and O(L log L) heap BPE).
#include "kps/keel/tokenizer.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace kps::keel;

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error("FAIL: " + msg);
}

std::array<std::string, 256> build_gpt2_bytes() {
  std::array<std::string, 256> t{};
  std::array<bool, 256> direct{};
  auto mark = [&](int lo, int hi) {
    for (int b = lo; b <= hi; ++b) direct[static_cast<std::size_t>(b)] = true;
  };
  mark('!', '~');
  mark(0xA1, 0xAC);
  mark(0xAE, 0xFF);
  auto utf8_of = [](unsigned int cp) {
    std::string s;
    if (cp < 0x80) {
      s.push_back(static_cast<char>(cp));
    } else {
      s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
  };
  unsigned int extra = 0;
  for (int b = 0; b < 256; ++b) {
    const auto ub = static_cast<std::size_t>(b);
    t[ub] = direct[ub] ? utf8_of(static_cast<unsigned int>(b))
                       : utf8_of(0x100 + extra);
    if (!direct[ub]) ++extra;
  }
  return t;
}

// Minimal GGUF v3 binary writer for testing load_tokenizer_from_gguf end-to-end.
struct GgufWriter {
  std::vector<std::uint8_t> buf;

  void u8(std::uint8_t v) { buf.push_back(v); }
  void u32(std::uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFF));
  }
  void i32(std::int32_t v) { u32(static_cast<std::uint32_t>(v)); }
  void u64(std::uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFF));
  }
  void str(const std::string& s) {
    u64(s.size());
    buf.insert(buf.end(), s.begin(), s.end());
  }
  void kv_str(const std::string& k, const std::string& v) {
    str(k);
    u32(8);
    str(v);
  }
  void kv_u32(const std::string& k, std::uint32_t v) {
    str(k);
    u32(4);
    u32(v);
  }
  void kv_bool(const std::string& k, bool v) {
    str(k);
    u32(7);
    u8(v ? 1 : 0);
  }
  void kv_str_array(const std::string& k, const std::vector<std::string>& arr) {
    str(k);
    u32(9);
    u32(8);
    u64(arr.size());
    for (const auto& s : arr) str(s);
  }
  void kv_i32_array(const std::string& k, const std::vector<std::int32_t>& arr) {
    str(k);
    u32(9);
    u32(5);
    u64(arr.size());
    for (std::int32_t v : arr) i32(v);
  }
};

// Reference O(L^2) BPE over UTF-8 char strings (mirrors classic GPT-2 BPE).
std::vector<std::string> reference_bpe_o2(
    const std::string& token,
    const std::unordered_map<std::string, int>& ranks) {
  std::vector<std::string> word;
  for (std::size_t i = 0; i < token.size();) {
    const unsigned char c = static_cast<unsigned char>(token[i]);
    std::size_t n = 1;
    if ((c & 0x80) == 0) n = 1;
    else if ((c & 0xE0) == 0xC0) n = 2;
    else if ((c & 0xF0) == 0xE0) n = 3;
    else if ((c & 0xF8) == 0xF0) n = 4;
    if (i + n > token.size()) n = 1;
    word.push_back(token.substr(i, n));
    i += n;
  }
  while (word.size() > 1) {
    int best_rank = std::numeric_limits<int>::max();
    std::size_t best_idx = 0;
    bool found = false;
    for (std::size_t i = 0; i + 1 < word.size(); ++i) {
      const std::string key = word[i] + " " + word[i + 1];
      const auto it = ranks.find(key);
      if (it != ranks.end() && it->second < best_rank) {
        best_rank = it->second;
        best_idx = i;
        found = true;
      }
    }
    if (!found) break;
    word[best_idx] += word[best_idx + 1];
    word.erase(word.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
  }
  return word;
}

struct SyntheticInklingFixture {
  std::string path;
  std::uint64_t id_klebsiella{0};
  std::uint64_t id_unused{0};
  std::uint64_t id_endoftext{0};
  std::uint64_t id_msg_user{0};
  std::uint64_t id_msg_model{0};
  std::uint64_t id_msg_sys{0};
  std::uint64_t id_msg_tool{0};
  std::uint64_t id_content_text{0};
  std::uint64_t id_end_sampling{0};
  std::uint64_t id_content_thinking{0};
  std::uint64_t id_end_message{0};
  std::uint64_t id_end_short{0};
  std::uint64_t id_invoke_tool_json{0};
  std::uint64_t id_content_xml{0};
  std::uint64_t n_control{0};
};

SyntheticInklingFixture write_synthetic_inkling2_gguf() {
  SyntheticInklingFixture fx;
  const auto bytes = build_gpt2_bytes();
  std::vector<std::string> tokens;
  std::vector<std::int32_t> types;

  // 0..255: complete 256 GPT-2 byte alphabet (Normal = 1)
  for (int b = 0; b < 256; ++b) {
    tokens.push_back(bytes[static_cast<std::size_t>(b)]);
    types.push_back(1);
  }

  // Merged tokens + merges
  const std::string gi = bytes[static_cast<std::size_t>(' ')];
  const std::vector<std::string> merges = {
      "h e",
      "l l",
      "he ll",
      "hell o",
      "w o",
      "r l",
      "wo rl",
      "worl d",
      gi + " w",
      gi + "w o",
      gi + "wo rl",
      gi + "worl d",
      "a a",
      "aa aa",
      "aaaa aaaa",
      "a b",
      "ab ab",
      "i n",
      "in g",
  };
  for (const auto& m : merges) {
    const auto sp = m.find(' ');
    tokens.push_back(m.substr(0, sp) + m.substr(sp + 1));
    types.push_back(1);
  }

  // Direct-vocab normal token with NO BPE merge path (tests ignore_merges=true)
  fx.id_klebsiella = tokens.size();
  tokens.push_back("Klebsiella");
  types.push_back(1);

  // Add 60 control tokens mirroring Inkling2 (type = 3)
  auto add_ctrl = [&](const std::string& s) -> std::uint64_t {
    const std::uint64_t id = tokens.size();
    tokens.push_back(s);
    types.push_back(3);
    ++fx.n_control;
    return id;
  };
  fx.id_unused = add_ctrl("<|unused|>");
  fx.id_endoftext = add_ctrl("<|endoftext|>");
  fx.id_msg_user = add_ctrl("<|message_user|>");
  fx.id_msg_model = add_ctrl("<|message_model|>");
  fx.id_msg_sys = add_ctrl("<|message_system|>");
  fx.id_msg_tool = add_ctrl("<|message_tool|>");
  fx.id_content_text = add_ctrl("<|content_text|>");
  (void)add_ctrl("<|content_image|>");
  fx.id_end_sampling = add_ctrl("<|content_model_end_sampling|>");
  (void)add_ctrl("<|unused_200007|>");
  fx.id_content_thinking = add_ctrl("<|content_thinking|>");
  (void)add_ctrl("<|unused_200009|>");
  fx.id_end_message = add_ctrl("<|end_message|>");
  fx.id_end_short = add_ctrl("<|end|>");
  fx.id_content_xml = add_ctrl("<|content_xml|>");
  fx.id_invoke_tool_json = add_ctrl("<|content_invoke_tool_json|>");
  while (fx.n_control < 60) {
    (void)add_ctrl("<|unused_pad_" + std::to_string(fx.n_control) + "|>");
  }

  GgufWriter w;
  w.buf.insert(w.buf.end(), {'G', 'G', 'U', 'F'});
  w.u32(3);   // GGUF v3
  w.u64(0);   // n_tensors
  w.u64(11);  // n_kv

  w.kv_str("tokenizer.ggml.model", "gpt2");
  w.kv_str("tokenizer.ggml.pre", "inkling2");
  w.kv_str_array("tokenizer.ggml.tokens", tokens);
  w.kv_i32_array("tokenizer.ggml.token_type", types);
  w.kv_str_array("tokenizer.ggml.merges", merges);
  w.kv_u32("tokenizer.ggml.eos_token_id", static_cast<std::uint32_t>(fx.id_end_sampling));
  w.kv_u32("tokenizer.ggml.eot_token_id", static_cast<std::uint32_t>(fx.id_end_sampling));
  w.kv_u32("tokenizer.ggml.padding_token_id", static_cast<std::uint32_t>(fx.id_endoftext));
  w.kv_bool("tokenizer.ggml.add_bos_token", false);
  w.kv_bool("tokenizer.ggml.add_eos_token", false);
  w.kv_bool("tokenizer.ggml.clean_spaces", false);

  fx.path = "/tmp/keel_inkling2_synth_test.gguf";
  std::ofstream out(fx.path, std::ios::binary | std::ios::trunc);
  require(bool(out), "failed to create temp synthetic GGUF");
  out.write(reinterpret_cast<const char*>(w.buf.data()),
            static_cast<std::streamsize>(w.buf.size()));
  out.close();
  return fx;
}

void test_synthetic_inkling2() {
  const auto fx = write_synthetic_inkling2_gguf();
  const TokenizerTable tok = load_tokenizer_from_gguf(fx.path);
  std::remove(fx.path.c_str());

  require(tok.loaded, "loaded must be true: " + tok.note);
  require(tok.encode_ready, "encode_ready must be true: " + tok.note);
  require(tok.model == "gpt2", "model must be gpt2");
  require(tok.pre == "inkling2", "pre must be inkling2");
  require(tok.token_types.size() == tok.tokens.size(), "token_types loaded");
  require(tok.eos_known && tok.eos_id == fx.id_end_sampling, "eos_id parsed");
  require(tok.eot_known && tok.eot_id == fx.id_end_sampling, "eot_id parsed");
  require(tok.pad_known && tok.pad_id == fx.id_endoftext, "pad_id parsed");
  require(tok.ignore_merges, "inkling2 defaults ignore_merges=true");
  require(!tok.clean_spaces, "inkling2 defaults clean_spaces=false");
  require(!tok.add_bos, "inkling2 defaults add_bos=false");

  // EOG set checks: {<|content_model_end_sampling|>, <|endoftext|>}, excluding <|end_message|>.
  require(is_eog(tok, fx.id_end_sampling), "end_sampling must be EOG");
  require(is_eog(tok, fx.id_endoftext), "endoftext must be EOG");
  require(!is_eog(tok, fx.id_end_message), "<|end_message|> must NOT be EOG");
  require(!is_eog(tok, fx.id_msg_model), "<|message_model|> must NOT be EOG");
  require(!is_eog(tok, fx.id_invoke_tool_json), "<|content_invoke_tool_json|> must NOT be EOG");
  require(!is_eog(tok, 0), "normal token must NOT be EOG");
  require(!is_eog(tok, tok.vocab), "OOB token must NOT be EOG");

  // Control token classification & token_to_piece(id, special)
  require(is_control_token(tok, fx.id_end_message), "end_message is control");
  require(!is_control_token(tok, fx.id_klebsiella), "Klebsiella is normal");
  require(token_to_piece(tok, fx.id_end_message, true) == "<|end_message|>",
          "token_to_piece special=true renders control token");
  require(token_to_piece(tok, fx.id_end_message, false).empty(),
          "token_to_piece special=false hides control token");
  require(token_to_piece(tok, fx.id_end_sampling, true) == "<|content_model_end_sampling|>",
          "token_to_piece special=true renders EOG");
  require(token_to_piece(tok, fx.id_end_sampling, false).empty(),
          "token_to_piece special=false hides EOG");

  // Round-trip normal multi-line UTF-8 including newlines, tabs, and non-ASCII.
  const std::string text = "hello world\nline\t2 — café 🚀\n";
  const auto plain_ids = encode_text(tok, text);
  require(!plain_ids.empty(), "plain text encoded");
  require(detokenize_ids(tok, plain_ids) == text,
          "full byte-level GPT-2 round-trip must be exact");

  // ignore_merges=true emits direct normal vocab hit as 1 token,
  // while ignore_merges=false splits via BPE merges/bytes.
  const auto kleb_direct = tokenize(tok, "Klebsiella", false, true);
  require(kleb_direct.size() == 1 && kleb_direct[0] == fx.id_klebsiella,
          "ignore_merges=true must hit unmerged vocab entry directly");
  TokenizerTable tok_no_ignore = tok;
  tok_no_ignore.ignore_merges = false;
  const auto kleb_split = tokenize(tok_no_ignore, "Klebsiella", false, true);
  require(kleb_split.size() > 1,
          "ignore_merges=false must split unmerged vocab entry");
  require(detokenize_ids(tok_no_ignore, kleb_split) == "Klebsiella",
          "ignore_merges=false must still round-trip exactly");

  // parse_special=true splits control tokens atomically (including longest match),
  // while parse_special=false encodes control text as ordinary BPE tokens.
  const std::string wire =
      "<|message_system|><|content_text|>hello world<|end_message|>"
      "<|message_model|>read_file<|content_invoke_tool_json|>"
      "{\"name\":\"read_file\"}<|end_message|><|content_model_end_sampling|>";
  const auto special_ids = tokenize(tok, wire, false, true);
  require(special_ids.size() >= 8, "special_ids populated");
  require(special_ids[0] == fx.id_msg_sys, "first token <|message_system|>");
  require(special_ids[1] == fx.id_content_text, "second token <|content_text|>");
  require(special_ids.back() == fx.id_end_sampling, "last token <|content_model_end_sampling|>");
  require(detokenize_ids(tok, special_ids) == wire, "special wire round-trip exact");

  // Verify longest-match special token splitting (<|end_message|> vs <|end|>).
  const auto overlap_ids = tokenize(tok, "<|end_message|><|end|>", false, true);
  require(overlap_ids.size() == 2 &&
              overlap_ids[0] == fx.id_end_message &&
              overlap_ids[1] == fx.id_end_short,
          "special trie must prefer longest match");

  // Verify parse_special=false does NOT emit control token IDs.
  const auto raw_ids = tokenize(tok, "<|end_message|>", false, false);
  require(raw_ids.size() > 1, "parse_special=false must split control text");
  for (std::uint64_t id : raw_ids) {
    require(!is_control_token(tok, id),
            "parse_special=false must never emit a control token");
  }
  require(detokenize_ids(tok, raw_ids) == "<|end_message|>",
          "parse_special=false round-trip exact");

  // Compare O(L log L) heap BPE against reference O(L^2) BPE on overlapping runs.
  TokenizerTable tok_heap_only = tok;
  tok_heap_only.ignore_merges = false;
  for (const std::string& word :
       {"aaa", "aaaa", "aaaaa", "aaaaaa", "aaaaaaa", "aaaaaaaaa",
        "abab", "ababab", "hello", "world", "heelloo", "running"}) {
    const auto got_ids = encode_text(tok_heap_only, word);
    const auto expected_parts = reference_bpe_o2(word, tok_heap_only.bpe_ranks);
    require(got_ids.size() == expected_parts.size(),
            "heap BPE length mismatch vs O(L^2) reference on: " + word);
    for (std::size_t i = 0; i < got_ids.size(); ++i) {
      require(tok_heap_only.tokens[got_ids[i]] == expected_parts[i],
              "heap BPE piece mismatch on: " + word);
    }
  }

  // O(L log L) performance check on a 32,768-byte single word (no spaces).
  const std::string long_word(32768, 'a');
  const auto t0 = std::chrono::steady_clock::now();
  const auto long_ids = encode_text(tok_heap_only, long_word);
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
  require(long_ids.size() == 32768 / 8,
          "32768 'a's must merge cleanly into 4096 8-char 'aaaaaaaa' tokens");
  require(detokenize_ids(tok_heap_only, long_ids) == long_word,
          "32768-char word round-trip exact");
  std::cout << "PASS tokenizer_inkling2 synthetic (32K-word heap BPE: " << ms
            << " ms, tokens=" << long_ids.size() << ")\n";
}

void test_real_gguf(const std::string& gguf_path) {
  const TokenizerTable tok = load_tokenizer_from_gguf(gguf_path);
  require(tok.loaded && tok.encode_ready, "real GGUF load failed: " + tok.note);
  require(tok.vocab == 200058, "expected 200058 vocab");
  require(tok.pre == "inkling2", "expected pre=inkling2");
  require(tok.eos_id == 200006 && tok.eot_id == 200006, "expected eos=eot=200006");
  require(tok.pad_id == 199999, "expected pad=199999");
  require(is_eog(tok, 200006) && is_eog(tok, 199999) && !is_eog(tok, 200010),
          "real GGUF EOG set mismatch");

  const std::string sample =
      "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
      "<|message_user|><|content_text|>Hello Klebsiella! 123456\nNext line.<|end_message|>"
      "<|message_model|>read_file<|content_invoke_tool_json|>"
      "{\"name\":\"read_file\",\"args\":{\"path\":\"a.txt\"}}<|end_message|>"
      "<|content_model_end_sampling|>";
  const auto ids = tokenize(tok, sample, false, true);
  require(detokenize_ids(tok, ids) == sample, "real GGUF round-trip mismatch");
  std::cout << "PASS tokenizer_inkling2 real_gguf vocab=" << tok.vocab
            << " n_ids=" << ids.size() << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    test_synthetic_inkling2();
    if (argc == 3 && std::string(argv[1]) == "--gguf") {
      test_real_gguf(argv[2]);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
