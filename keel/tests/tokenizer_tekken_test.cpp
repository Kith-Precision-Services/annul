// SPDX-License-Identifier: Apache-2.0
// Tekken (tekken.json) tokenizer tests: a tiny synthetic tekken.json written by
// the test (specials + byte tokens, ranks) plus an optional full comparison
// against a real GGUF of the same family when ANNUL_TEKKEN_PATH and
// ANNUL_GGUF_PATH name the two files. The synthetic checks fail if the
// special-token offset is wrong: byte 104 ('h') must sit at id 108, not 104.
#include "kps/keel/tokenizer.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace kps::keel;

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error("FAIL: " + msg);
}

std::string base64_encode(const std::string& raw) {
  static const char* kTable =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  for (std::size_t i = 0; i < raw.size(); i += 3) {
    const std::uint32_t b0 = static_cast<unsigned char>(raw[i]);
    const std::uint32_t b1 =
        i + 1 < raw.size() ? static_cast<unsigned char>(raw[i + 1]) : 0;
    const std::uint32_t b2 =
        i + 2 < raw.size() ? static_cast<unsigned char>(raw[i + 2]) : 0;
    const int rem = static_cast<int>(raw.size() - i);
    out.push_back(kTable[b0 >> 2]);
    out.push_back(kTable[((b0 & 3) << 4) | (b1 >> 4)]);
    out.push_back(rem > 1 ? kTable[((b1 & 15) << 2) | (b2 >> 6)] : '=');
    out.push_back(rem > 2 ? kTable[b2 & 63] : '=');
  }
  return out;
}

std::string json_string(const std::string& s) {
  std::ostringstream o;
  o << '"';
  for (const unsigned char c : s) {
    switch (c) {
      case '"': o << "\\\""; break;
      case '\\': o << "\\\\"; break;
      case '\b': o << "\\b"; break;
      case '\f': o << "\\f"; break;
      case '\n': o << "\\n"; break;
      case '\r': o << "\\r"; break;
      case '\t': o << "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          o << buf;
        } else {
          o << static_cast<char>(c);
        }
    }
  }
  o << '"';
  return o.str();
}

std::string write_synthetic_tekken(const std::filesystem::path& dir) {
  std::filesystem::create_directories(dir);
  std::ostringstream json;
  json << "{\n  \"config\": {\n"
       << "    \"pattern\": \"x\",\n"
       << "    \"num_vocab_tokens\": 267,\n"
       << "    \"default_vocab_size\": 267,\n"
       << "    \"default_num_special_tokens\": 4,\n"
       << "    \"version\": \"v15\"\n"
       << "  },\n  \"vocab\": [";
  bool first = true;
  auto emit = [&](std::uint64_t rank, const std::string& bytes) {
    if (!first) json << ',';
    first = false;
    json << "\n    {\"rank\": " << rank
         << ", \"token_bytes\": " << json_string(base64_encode(bytes))
         << ", \"token_str\": " << json_string(bytes) << "}";
  };
  for (int b = 0; b < 256; ++b) {
    std::string one(1, static_cast<char>(b));
    emit(static_cast<std::uint64_t>(b), one);
  }
  emit(256, "  ");
  emit(257, "he");
  emit(258, "lo");
  emit(259, "hel");
  emit(260, "hello");
  emit(261, " he");
  emit(262, " hello");
  json << "\n  ],\n  \"special_tokens\": [\n";
  const char* specials[] = {"<unk>", "<s>", "</s>", "[INST]"};
  for (std::size_t i = 0; i < 4; ++i) {
    if (i) json << ',';
    json << "\n    {\"rank\": " << i << ", \"token_str\": "
         << json_string(specials[i]) << ", \"is_control\": true}";
  }
  json << "\n  ]\n}\n";
  const std::filesystem::path file = dir / "tekken.json";
  std::ofstream out(file, std::ios::binary);
  require(static_cast<bool>(out), "write synthetic tekken.json");
  out << json.str();
  require(static_cast<bool>(out), "write synthetic tekken.json body");
  return file.string();
}

void test_synthetic() {
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / "annul_tekken_synth";
  std::filesystem::remove_all(dir);
  const std::string file = write_synthetic_tekken(dir);
  const TokenizerTable tok = load_tokenizer_from_tekken(file);
  require(tok.loaded, "synthetic tekken loaded");
  require(tok.encode_ready, "synthetic tekken encode_ready: " + tok.note);
  require(tok.pre == "tekken-v15", "pre is tekken-v15, got " + tok.pre);
  require(tok.model == "gpt2", "model is gpt2, got " + tok.model);
  require(tok.vocab == 267, "vocab 267, got " + std::to_string(tok.vocab));
  require(tok.n_merges == 7, "n_merges 7, got " + std::to_string(tok.n_merges));
  // Specials first, then byte tokens offset by default_num_special_tokens.
  require(tok.tokens[0] == "<unk>" && tok.tokens[1] == "<s>" &&
              tok.tokens[2] == "</s>" && tok.tokens[3] == "[INST]",
          "specials occupy ids 0..3");
  require(tok.tokens[4] == "\u0100", "byte 0x00 at id 4");
  require(tok.tokens[36] == "\u0120", "byte 0x20 (space) at id 36");
  require(tok.tokens[108] == "h", "byte 0x68 ('h') at id 108, not 104");
  require(tok.tokens[264] == "hello", "rank 260 'hello' at id 264");
  require(tok.tokens[266] == "\u0120hello", "rank 262 ' hello' at id 266");
  require(tok.token_types.size() == tok.tokens.size(), "token_types sized");
  for (std::uint64_t i = 0; i < 4; ++i)
    require(tok.token_types[static_cast<std::size_t>(i)] ==
                static_cast<std::uint8_t>(TokenType::Control),
            "special type Control at " + std::to_string(i));
  for (std::uint64_t i = 4; i < tok.tokens.size(); ++i)
    require(tok.token_types[static_cast<std::size_t>(i)] ==
                static_cast<std::uint8_t>(TokenType::Normal),
            "regular type Normal at " + std::to_string(i));
  require(tok.unk_known && tok.unk_id == 0, "unk id 0");
  require(tok.bos_known && tok.bos_id == 1, "bos id 1");
  require(tok.eos_known && tok.eos_id == 2, "eos id 2");
  require(!tok.pad_known, "no <pad> special -> pad unknown");
  require(tok.add_bos && !tok.add_eos, "add_bos true, add_eos false");
  // Merge behaviour: rank-derived merges collapse pieces into single ids.
  require(encode_text(tok, "hello") == std::vector<std::uint64_t>{264},
          "encode hello -> [264]");
  require(encode_text(tok, "hello hello") ==
              std::vector<std::uint64_t>{264, 266},
          "encode 'hello hello' -> [264, 266]");
  require(encode_text(tok, "hello\thello") ==
              std::vector<std::uint64_t>{264, 13, 264},
          "encode tab-separated -> [264, 13, 264]");
  require(encode_text(tok, "h") == std::vector<std::uint64_t>{108},
          "encode 'h' -> [108] (offset applied)");
  require(encode_text(tok, "  ") == std::vector<std::uint64_t>{260},
          "encode two spaces -> [260] (ĠĠ merge)");
  // Control tokens: template spelling vs content spelling.
  require(encode_text(tok, "[INST]hello", true) ==
              std::vector<std::uint64_t>{3, 264},
          "parse_special: '[INST]hello' -> [3, 264]");
  require(encode_text(tok, "[INST]hello") !=
              std::vector<std::uint64_t>{3, 264},
          "content '[INST]hello' is not the control id");
  // Dispatcher: folder and file both resolve; junk refuses.
  const TokenizerTable from_folder = load_tokenizer(dir.string());
  require(from_folder.loaded && from_folder.encode_ready &&
              from_folder.pre == "tekken-v15",
          "load_tokenizer(folder) -> tekken");
  const TokenizerTable from_file = load_tokenizer(file);
  require(from_file.loaded && from_file.encode_ready,
          "load_tokenizer(tekken.json file)");
  const TokenizerTable missing = load_tokenizer("/definitely/not/here");
  require(!missing.loaded && !missing.note.empty(),
          "missing path refuses with a note");
  const std::filesystem::path empty_dir =
      std::filesystem::temp_directory_path() / "annul_tekken_empty";
  std::filesystem::create_directories(empty_dir);
  const TokenizerTable empty = load_tokenizer(empty_dir.string());
  require(!empty.loaded && !empty.note.empty(),
          "empty folder refuses with a note");
  std::filesystem::remove_all(dir);
  std::filesystem::remove_all(empty_dir);
  std::cout << "PASS tokenizer_tekken synthetic\n";
}

struct EncodeOutcome {
  bool threw{false};
  std::vector<std::uint64_t> ids;
};

EncodeOutcome try_encode(const TokenizerTable& t, const std::string& text,
                         bool parse_special) {
  EncodeOutcome out;
  try {
    out.ids = encode_text(t, text, parse_special);
  } catch (const std::exception&) {
    out.threw = true;
  }
  return out;
}

void test_full_comparison() {
  const char* tekken_env = std::getenv("ANNUL_TEKKEN_PATH");
  const char* gguf_env = std::getenv("ANNUL_GGUF_PATH");
  if (!tekken_env || !gguf_env || !*tekken_env || !*gguf_env) {
    std::cout << "SKIP tokenizer_tekken full comparison (ANNUL_TEKKEN_PATH / "
                 "ANNUL_GGUF_PATH unset)\n";
    return;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const TokenizerTable tek = load_tokenizer_from_tekken(tekken_env);
  const auto t1 = std::chrono::steady_clock::now();
  const TokenizerTable gguf = load_tokenizer_from_gguf(gguf_env);
  const auto t2 = std::chrono::steady_clock::now();
  const double tek_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double gguf_ms =
      std::chrono::duration<double, std::milli>(t2 - t1).count();
  require(tek.loaded && tek.encode_ready, "real tekken loaded: " + tek.note);
  require(gguf.loaded && gguf.encode_ready, "real gguf loaded: " + gguf.note);
  require(tek.pre == "tekken-v15", "tekken pre, got " + tek.pre);
  require(tek.vocab == gguf.vocab,
          "vocab equal: tekken " + std::to_string(tek.vocab) + " gguf " +
              std::to_string(gguf.vocab));
  require(tek.tokens.size() == gguf.tokens.size(), "token counts equal");
  for (std::size_t i = 0; i < tek.tokens.size(); ++i)
    require(tek.tokens[i] == gguf.tokens[i],
            "piece equal at id " + std::to_string(i));
  require(tek.token_types == gguf.token_types, "token types equal");
  require(tek.bos_known == gguf.bos_known && tek.bos_id == gguf.bos_id,
          "bos id equal");
  require(tek.eos_known == gguf.eos_known && tek.eos_id == gguf.eos_id,
          "eos id equal");
  require(tek.unk_known == gguf.unk_known && tek.unk_id == gguf.unk_id,
          "unk id equal");
  require(tek.pad_known == gguf.pad_known && tek.pad_id == gguf.pad_id,
          "pad id equal");
  require(tek.n_merges == gguf.n_merges,
          "n_merges equal: tekken " + std::to_string(tek.n_merges) + " gguf " +
              std::to_string(gguf.n_merges));
  require(tek.bpe_ranks.size() == gguf.bpe_ranks.size(),
          "bpe_ranks size equal");
  for (const auto& [key, rank] : tek.bpe_ranks) {
    const auto it = gguf.bpe_ranks.find(key);
    require(it != gguf.bpe_ranks.end() && it->second == rank,
            "merge rank equal for '" + key + "'");
  }
  const std::vector<std::string> texts = {
      "The quick brown fox jumps over the lazy dog. Pack my box with five "
      "dozen liquor jugs!",
      "int main() {\n    std::cout << \"hello, world\\n\";\n"
      "    return 0;\n}\n",
      "def f(x):\n\t\treturn x * 2 + 1\n\n\n\nif __name__ == \"__main__\":\n"
      "\tprint(f(21))",
      "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "        \\t\\t\\t        indented",
      std::string(64, ' ') + "after many spaces",
      std::string(32, '\t') + "after many tabs",
      "7 42 123 1234 12345 123456 1234567 12345678 123456789 1234567890 "
      "12345678901 123456789012",
      "3.14159265358979323846264338327950288",
      "Bonjour le monde, comment allez-vous aujourd'hui?",
      "Guten Morgen! Wie geht es Ihnen? Die schnellste Maus der Welt.",
      "\u00a1Hola, mundo! \u00bfC\u00f3mo est\u00e1s? El ni\u00f1o jugaba en el jard\u00edn.",
      "\u3053\u3093\u306b\u3061\u306f\u4e16\u754c\uff01\u65e9\u3044\u306e\u3053\u3068\u306b\u306a\u308a\u307e\u3057\u305f\u3002",
      "\u4f60\u597d\uff0c\u4e16\u754c\uff01\u8fd9\u662f\u4e00\u4e2a\u6d4b\u8bd5\u3002",
      "\uc548\ub155\ud558\uc138\uc694, \uc138\uacc4\uc694 \uc788\uc5b4\ub2c8\ub2e4.",
      "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440! \u041a\u0430\u043a \u0434\u0435\u043b\u0430, \u0443\u0442\u0440\u043e\u0435\u043d\u0438\u0435?",
      "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645\uff01 \u064a\u0648\u0645\u0643 \u0627\u0645\u0633\u0627\u0621 \u0627\u0644\u064a\u0648\u0645 \u062c\u0645\u064a\u0644\u0627\uff1f",
      "\U0001f600\U0001f389\U0001f680 \U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466 "
      "\U0001f3f3\ufe0f\u200d\U0001f308",
      "e\u0301 cafe\u0301 nai\u0308ve facade\u0301",
      "caf\u00e9 na\u00efve fa\u00e7ade \u2014 d\u00e9j\u00e0 vu",
      "a\U0001f600b",
      "\ufffd replacement char \ufffd",
      "\u0301\u0301 combining marks at the border",
      "trailing combining mark \u0301",
      "\u00e9\u00e9\u00e9\u00e9\u00e9",
      "[INST]You are a helpful assistant.[/INST]",
      "[TOOL_CALLS]get_weather{\"city\": \"Paris\"}[/TOOL_CALLS]",
      "[INST]hello[/INST] and [TOOL_CALLS] in one string",
      "[AVAILABLE_TOOLS][TOOL_RESULTS][IMG][IMG_END]",
      "<s>begin</s> and <unk> plus <pad>",
      "Line one\r\nLine two\nLine three\rLine four",
      "\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t",
      "  \t  \t  \t  \t  \t",
      "x=1;y=2;z=x+y;// comment\n/* block */",
      "The year 2026-12-27, 11:45 PST; version v15; build 95B-A7B.",
      "",
      " ",
      "a",
  };
  std::size_t compared_texts = 0;
  std::size_t compared_ids = 0;
  std::size_t differing = 0;
  auto compare = [&](const std::string& text, bool parse_special) {
    const EncodeOutcome a = try_encode(tek, text, parse_special);
    const EncodeOutcome b = try_encode(gguf, text, parse_special);
    ++compared_texts;
    if (a.threw != b.threw) {
      ++differing;
      std::cout << "THROW MISMATCH parse_special=" << parse_special
                << " text bytes=" << text.size() << "\n";
      return;
    }
    if (a.threw) return;
    compared_ids += a.ids.size();
    if (a.ids != b.ids) {
      ++differing;
      std::cout << "ID MISMATCH parse_special=" << parse_special
                << " text bytes=" << text.size() << " tekken=" << a.ids.size()
                << " gguf=" << b.ids.size() << "\n";
    }
  };
  for (const std::string& text : texts) {
    compare(text, false);
    compare(text, true);
  }
  std::cout << "full comparison: tekken load " << tek_ms << " ms, gguf load "
            << gguf_ms << " ms; texts compared " << compared_texts
            << ", ids compared " << compared_ids << ", differing " << differing
            << "\n";
  require(differing == 0, "tekken and gguf encodings differ in " +
                              std::to_string(differing) + " cases");
  std::cout << "PASS tokenizer_tekken full comparison\n";
}

}  // namespace

int main() {
  try {
    test_synthetic();
    test_full_comparison();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
