// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Native GGUF tokenizer: detok + O(L log L) BPE encode (GPT-2 / GPT-4o / Inkling2).
// Loads tokenizer.ggml.{tokens,merges,token_type,bos,eos,eot,padding,...} from GGUF. Zero llama.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace kps::keel {

// GGUF standard tokenizer.ggml.token_type enum values.
enum class TokenType : std::uint8_t {
  Undefined = 0,
  Normal = 1,
  Unknown = 2,
  Control = 3,
  UserDefined = 4,
  Unused = 5,
  Byte = 6,
};

struct SpecialTokenTrieNode {
  std::array<std::int32_t, 256> next{};
  std::uint64_t token_id{0};
  bool has_token{false};

  SpecialTokenTrieNode() { next.fill(-1); }
};

struct TokenizerTable {
  bool loaded{false};
  bool encode_ready{false};  // merges + piece map present
  std::string path;
  std::string model;   // e.g. gpt2, gemma4
  std::string pre;     // e.g. gpt-4o, inkling2, gpt2
  std::uint64_t vocab{0};
  std::uint64_t n_merges{0};
  std::uint64_t bos_id{0};
  std::uint64_t eos_id{0};
  std::uint64_t eot_id{0};
  std::uint64_t pad_id{0};
  std::uint64_t unk_id{0};
  bool bos_known{false};
  bool eos_known{false};
  bool eot_known{false};
  bool pad_known{false};
  bool unk_known{false};

  // Profile / GGUF tokenizer behavior flags.
  bool add_bos{false};
  bool add_eos{false};
  bool clean_spaces{true};
  bool ignore_merges{false};
  bool add_bos_known{false};
  bool add_eos_known{false};
  bool clean_spaces_known{false};
  bool ignore_merges_known{false};

  std::vector<std::string> tokens;        // size == vocab
  std::vector<std::uint8_t> token_types;  // empty or size == vocab (TokenType values)

  // merge "a b" rank = index in file; pair -> rank (lowest index wins)
  std::unordered_map<std::string, int> bpe_ranks;
  std::unordered_map<std::string, std::uint64_t> piece_to_id;
  // Normal/non-control piece lookup used for ignore_merges and BPE emission.
  std::unordered_map<std::string, std::uint64_t> normal_piece_to_id;
  // Precomputed EOG token set (e.g. {200006, 199999} for inkling2; never <|end_message|>).
  std::unordered_set<std::uint64_t> eog_ids;
  // Trie of Control + UserDefined special tokens for O(N) parse_special splitting.
  std::vector<SpecialTokenTrieNode> special_trie;

  std::string note;
};

// Build derived lookup tables (piece_to_id, normal_piece_to_id, eog_ids,
// special_trie, profile defaults, encode_ready) on an in-memory TokenizerTable.
void finalize_tokenizer_table(TokenizerTable* t);

// Walk GGUF metadata; load tokens + merges + token_type + special IDs.
TokenizerTable load_tokenizer_from_gguf(const std::string& path);

// Load a Mistral Tekken tokenizer from a tekken.json file (v15 family): special
// tokens occupy the first default_num_special_tokens ids, the byte-level
// vocabulary follows by rank, and merges are derived from ranks exactly as a
// GGUF converter derives them. Returns the same TokenizerTable shape as
// load_tokenizer_from_gguf (pre = "tekken-v15" for a v15 file). A folder is
// accepted and resolved to its tekken.json.
TokenizerTable load_tokenizer_from_tekken(const std::string& path);

// Dispatch on what is there: a folder (tekken.json inside, else a lone .gguf),
// a .gguf file, or a tekken.json file. Refuses anything else with a note.
TokenizerTable load_tokenizer(const std::string& path);

// Returns true iff id is a control token (TokenType::Control).
bool is_control_token(const TokenizerTable& t, std::uint64_t id);

// Returns true iff id is an End-Of-Generation token.
// For inkling2: {<|content_model_end_sampling|> (eos/eot=200006), <|endoftext|> (pad=199999)}.
// Explicitly excludes <|end_message|> (200010), which separates typed Inkling blocks.
bool is_eog(const TokenizerTable& t, std::uint64_t id);

// Convert one token ID back to its UTF-8/byte piece.
// When special == true, Control/Unused tokens render their literal piece (e.g. "<|end_message|>").
// When special == false, Control/Unused tokens return empty string.
// Normal tokens decode via the full GPT-2 byte table (or SentencePiece for gemma4).
std::string token_to_piece(const TokenizerTable& t, std::uint64_t id,
                           bool special = false);

// Piece for one id; empty if OOB / not loaded. Ġ → leading space for display.
std::string detokenize_id(const TokenizerTable& t, std::uint64_t id);

// Join pieces for a sequence (full GPT-2 byte decoding, or SentencePiece for gemma4).
std::string detokenize_ids(const TokenizerTable& t,
                           const std::vector<std::uint64_t>& ids);

// Tokenize text with optional special-token addition (add_bos/add_eos) and
// optional control-token splitting (parse_special=true).
// Uses O(L log L) heap BPE and honors ignore_merges when enabled (e.g. pre == "inkling2").
std::vector<std::uint64_t> tokenize(const TokenizerTable& t,
                                    std::string_view text,
                                    bool add_special = false,
                                    bool parse_special = false);

// Bytes [begin, end) of a rendered prompt that arrived in a message rather than from the template.
struct ContentSpan {
  std::size_t begin{0};
  std::size_t end{0};
};

// tokenize(parse_special=true) over a rendered prompt: a control token is one only where the
// template wrote every byte of it. Spelled in `content` (sorted, disjoint), or reaching into it,
// it is encoded as the words it is; text that spells none encodes exactly as before.
std::vector<std::uint64_t> tokenize_rendered(const TokenizerTable& t,
                                             std::string_view text,
                                             const std::vector<ContentSpan>& content,
                                             bool add_special = false);

// Declared GPT-2/GPT-4o/Inkling2 Unicode pre-tokenization followed by byte-level BPE.
// Returns empty if !encode_ready; invalid UTF-8/unsupported profiles or missing
// fallback pieces refuse, never silently drop content.
std::vector<std::uint64_t> encode_text(const TokenizerTable& t,
                                       const std::string& text);

// Overload allowing parse_special=true control-token splitting.
std::vector<std::uint64_t> encode_text(const TokenizerTable& t,
                                       const std::string& text,
                                       bool parse_special);

// Render the Gemma 4 single-user generation template without importing a
// Jinja/runtime dependency.
std::vector<std::uint64_t> encode_gemma4_user_prompt(
    const TokenizerTable& t, const std::string& user_text,
    bool enable_thinking = false);

// Render the GPT-OSS harmony generation prompt without a Jinja/runtime dependency.
std::vector<std::uint64_t> encode_gptoss_harmony_prompt(
    const TokenizerTable& t, const std::string& user_text,
    const std::string& reasoning = "medium",
    const std::string& instructions = "",
    const std::string& current_date = "2026-01-01");

// Round-trip helper: detok(encode(text)).
std::string roundtrip_text(const TokenizerTable& t, const std::string& text);

std::string tokenizer_table_json(const TokenizerTable& t);
std::string detok_result_json(const TokenizerTable& t,
                              const std::vector<std::uint64_t>& ids,
                              const std::string& text);
std::string encode_result_json(const TokenizerTable& t, const std::string& text,
                               const std::vector<std::uint64_t>& ids,
                               const std::string& roundtrip);

}  // namespace kps::keel
