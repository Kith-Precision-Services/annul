// SPDX-License-Identifier: Apache-2.0
// GGUF tokenizer: detok + O(L log L) heap BPE encode + Inkling2 support. Zero llama.
#include "kps/keel/tokenizer.hpp"
#include "tokenizer_regex.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace kps::keel {
namespace {

bool read_exact(std::ifstream& in, void* dest, std::size_t n) {
  in.read(reinterpret_cast<char*>(dest), static_cast<std::streamsize>(n));
  return static_cast<std::size_t>(in.gcount()) == n;
}

std::uint8_t read_u8(std::ifstream& in, bool* ok) {
  std::uint8_t v = 0;
  *ok = read_exact(in, &v, 1);
  return v;
}

std::uint32_t read_u32(std::ifstream& in, bool* ok) {
  std::uint32_t v = 0;
  *ok = read_exact(in, &v, 4);
  return v;
}

std::uint64_t read_u64(std::ifstream& in, bool* ok) {
  std::uint64_t v = 0;
  *ok = read_exact(in, &v, 8);
  return v;
}

std::string read_string(std::ifstream& in, bool* ok) {
  std::uint64_t len = read_u64(in, ok);
  if (!*ok) return {};
  if (len > (1ull << 24)) {
    *ok = false;
    return {};
  }
  std::string s(static_cast<std::size_t>(len), '\0');
  if (len > 0) *ok = read_exact(in, s.data(), static_cast<std::size_t>(len));
  return s;
}

std::size_t scalar_size(std::uint32_t type) {
  switch (type) {
    case 0:
    case 1:
    case 7:
      return 1;
    case 2:
    case 3:
      return 2;
    case 4:
    case 5:
    case 6:
      return 4;
    case 10:
    case 11:
    case 12:
      return 8;
    default:
      return 0;
  }
}

bool skip_value(std::ifstream& in, std::uint32_t type) {
  bool ok = true;
  if (const std::size_t sz = scalar_size(type); sz != 0) {
    in.seekg(static_cast<std::streamoff>(sz), std::ios::cur);
    return static_cast<bool>(in);
  }
  if (type == 8) {
    (void)read_string(in, &ok);
    return ok;
  }
  if (type == 9) {
    std::uint32_t et = read_u32(in, &ok);
    if (!ok) return false;
    std::uint64_t n = read_u64(in, &ok);
    if (!ok || n > (1ull << 26)) return false;
    if (const std::size_t esz = scalar_size(et); esz != 0) {
      in.seekg(static_cast<std::streamoff>(n * esz), std::ios::cur);
      return static_cast<bool>(in);
    }
    for (std::uint64_t i = 0; i < n; ++i) {
      if (!skip_value(in, et)) return false;
    }
    return true;
  }
  return false;
}

bool read_int_id(std::ifstream& in, std::uint32_t vtype, std::uint64_t* out,
                 bool* is_valid) {
  bool ok = true;
  *is_valid = false;
  if (vtype == 4) {
    *out = read_u32(in, &ok);
    *is_valid = ok;
  } else if (vtype == 5) {
    std::int32_t v = 0;
    ok = read_exact(in, &v, 4);
    if (ok && v >= 0) {
      *out = static_cast<std::uint64_t>(v);
      *is_valid = true;
    }
  } else if (vtype == 10) {
    *out = read_u64(in, &ok);
    *is_valid = ok;
  } else if (vtype == 11) {
    std::int64_t v = 0;
    ok = read_exact(in, &v, 8);
    if (ok && v >= 0) {
      *out = static_cast<std::uint64_t>(v);
      *is_valid = true;
    }
  } else {
    return false;
  }
  return ok;
}

std::string json_escape(const std::string& s) {
  std::string o;
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') o.push_back('\\');
    if (c == '\n') {
      o += "\\n";
      continue;
    }
    if (c == '\r') {
      o += "\\r";
      continue;
    }
    if (c < 0x20) continue;
    o.push_back(static_cast<char>(c));
  }
  return o;
}

// Ġ UTF-8
const char kGi0 = static_cast<char>(0xC4);
const char kGi1 = static_cast<char>(0xA0);
// SentencePiece U+2581 LOWER ONE EIGHTH BLOCK, used as the word boundary by
// Gemma-family vocabularies.
const char kSp0 = static_cast<char>(0xE2);
const char kSp1 = static_cast<char>(0x96);
const char kSp2 = static_cast<char>(0x81);

std::string pretty_piece(const std::string& p) {
  if (p.size() >= 2 && p[0] == kGi0 && p[1] == kGi1) {
    return std::string(" ") + p.substr(2);
  }
  if (p.size() >= 3 && p[0] == kSp0 && p[1] == kSp1 && p[2] == kSp2) {
    return std::string(" ") + p.substr(3);
  }
  return p;
}

// GPT-2 bytes_to_unicode: every byte 0..255 maps bijectively to a printable
// Unicode code point encoded as UTF-8, so no input byte is ever dropped.
const std::array<std::string, 256>& gpt2_byte_table() {
  static const std::array<std::string, 256> table = [] {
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
      } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
      } else {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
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
  }();
  return table;
}

const std::map<std::string, unsigned char>& gpt2_unicode_to_byte() {
  static const std::map<std::string, unsigned char> inverse = [] {
    std::map<std::string, unsigned char> m;
    const auto& t = gpt2_byte_table();
    for (int b = 0; b < 256; ++b) {
      m.emplace(t[static_cast<std::size_t>(b)], static_cast<unsigned char>(b));
    }
    return m;
  }();
  return inverse;
}

std::string space_to_gi(std::string_view text) {
  const auto& t = gpt2_byte_table();
  std::string o;
  o.reserve(text.size() + 8);
  for (unsigned char c : text) o += t[static_cast<std::size_t>(c)];
  return o;
}

std::string gpt2_piece_to_text(const std::string& piece) {
  const auto& inv = gpt2_unicode_to_byte();
  std::string out;
  out.reserve(piece.size());
  for (std::size_t i = 0; i < piece.size();) {
    unsigned char c = static_cast<unsigned char>(piece[i]);
    std::size_t n = 1;
    if ((c & 0xE0) == 0xC0)
      n = 2;
    else if ((c & 0xF0) == 0xE0)
      n = 3;
    else if ((c & 0xF8) == 0xF0)
      n = 4;
    if (i + n > piece.size()) n = 1;
    const std::string ch = piece.substr(i, n);
    const auto it = inv.find(ch);
    if (it != inv.end())
      out.push_back(static_cast<char>(it->second));
    else
      out += ch;
    i += n;
  }
  return out;
}

std::string space_to_sp(std::string_view text) {
  std::string o;
  o.reserve(text.size() + 8);
  for (unsigned char c : text) {
    if (c == ' ') {
      o.push_back(kSp0);
      o.push_back(kSp1);
      o.push_back(kSp2);
    } else {
      o.push_back(static_cast<char>(c));
    }
  }
  return o;
}

std::size_t utf8_char_len(std::string_view s, std::size_t pos) {
  const unsigned char c = static_cast<unsigned char>(s[pos]);
  std::size_t n = 1;
  if ((c & 0x80) == 0)
    n = 1;
  else if ((c & 0xE0) == 0xC0)
    n = 2;
  else if ((c & 0xF0) == 0xE0)
    n = 3;
  else if ((c & 0xF8) == 0xF0)
    n = 4;
  if (pos + n > s.size()) n = 1;
  return n;
}

std::string regex_profile_for(const std::string& pre) {
  if (pre == "inkling2") return "gpt-4o";
  if (pre == "modern-bert") return "gpt2";
  return pre;
}

bool pre_profile_supported(const std::string& pre) {
  return pre == "inkling2" || pre == "modern-bert" || tokenizer_regex::supported(pre);
}

TokenType token_type_of(const TokenizerTable& t, std::uint64_t id) {
  if (id < t.token_types.size()) {
    return static_cast<TokenType>(t.token_types[static_cast<std::size_t>(id)]);
  }
  return TokenType::Normal;
}

// O(L log L) doubly-linked symbol list + min-heap GPT-2 BPE merge loop.
// Orders candidate merges by (rank ASC, left_symbol_index ASC) so tie-breaking
// matches left-to-right greedy BPE semantics deterministically.
void bpe_encode_segment(const TokenizerTable& t, const std::string& seg,
                        std::vector<std::uint64_t>* ids,
                        std::string* scratch) {
  if (seg.empty()) return;

  const auto& lookup =
      !t.normal_piece_to_id.empty() ? t.normal_piece_to_id : t.piece_to_id;

  // ignore_merges (e.g. inkling2 / tiktoken): emit exact vocab hit before BPE.
  if (t.ignore_merges) {
    const auto direct = lookup.find(seg);
    if (direct != lookup.end()) {
      ids->push_back(direct->second);
      return;
    }
  }

  struct Symbol {
    std::uint32_t pos;
    std::uint32_t len;
    std::int32_t prev;
    std::int32_t next;
  };

  std::vector<Symbol> syms;
  syms.reserve(seg.size());
  for (std::size_t i = 0; i < seg.size();) {
    const std::size_t n = utf8_char_len(seg, i);
    const std::int32_t idx = static_cast<std::int32_t>(syms.size());
    syms.push_back(Symbol{
        static_cast<std::uint32_t>(i),
        static_cast<std::uint32_t>(n),
        idx - 1,
        -1,
    });
    if (idx > 0) syms[static_cast<std::size_t>(idx - 1)].next = idx;
    i += n;
  }

  auto emit_span = [&](std::uint32_t pos, std::uint32_t len) {
    scratch->assign(seg, pos, len);
    auto it = lookup.find(*scratch);
    if (it != lookup.end()) {
      ids->push_back(it->second);
      return;
    }
    // Fallback: emit individual UTF-8 character pieces if present in vocab.
    for (std::size_t off = pos; off < pos + len;) {
      const std::size_t cn = utf8_char_len(seg, off);
      scratch->assign(seg, off, cn);
      auto it2 = lookup.find(*scratch);
      if (it2 == lookup.end()) it2 = t.piece_to_id.find(*scratch);
      if (it2 != t.piece_to_id.end()) {
        ids->push_back(it2->second);
      } else {
        throw std::runtime_error(
            "native BPE vocabulary missing fallback piece; refusing partial encoding");
      }
      off += cn;
    }
  };

  if (syms.size() <= 1) {
    emit_span(0, static_cast<std::uint32_t>(seg.size()));
    return;
  }

  struct MergeCandidate {
    int rank;
    std::uint32_t left;
    std::uint32_t right;
    std::uint32_t merged_len;
  };
  struct MergeGreater {
    bool operator()(const MergeCandidate& a, const MergeCandidate& b) const {
      if (a.rank != b.rank) return a.rank > b.rank;
      return a.left > b.left;
    }
  };

  std::priority_queue<MergeCandidate, std::vector<MergeCandidate>, MergeGreater>
      heap;

  auto push_pair = [&](std::int32_t li, std::int32_t ri) {
    if (li < 0 || ri < 0) return;
    const auto& left = syms[static_cast<std::size_t>(li)];
    const auto& right = syms[static_cast<std::size_t>(ri)];
    if (left.len == 0 || right.len == 0 || left.next != ri) return;
    scratch->clear();
    scratch->reserve(static_cast<std::size_t>(left.len) + right.len + 1);
    scratch->append(seg, left.pos, left.len);
    scratch->push_back(' ');
    scratch->append(seg, right.pos, right.len);
    const auto it = t.bpe_ranks.find(*scratch);
    if (it != t.bpe_ranks.end()) {
      heap.push(MergeCandidate{
          it->second,
          static_cast<std::uint32_t>(li),
          static_cast<std::uint32_t>(ri),
          left.len + right.len,
      });
    }
  };

  for (std::size_t i = 0; i + 1 < syms.size(); ++i) {
    push_pair(static_cast<std::int32_t>(i), static_cast<std::int32_t>(i + 1));
  }

  while (!heap.empty()) {
    const MergeCandidate cand = heap.top();
    heap.pop();
    auto& left = syms[cand.left];
    auto& right = syms[cand.right];
    if (left.len == 0 || right.len == 0 ||
        left.next != static_cast<std::int32_t>(cand.right) ||
        left.len + right.len != cand.merged_len) {
      continue;  // stale entry invalidated by an earlier merge
    }
    left.len += right.len;
    right.len = 0;
    const std::int32_t rnext = right.next;
    left.next = rnext;
    if (rnext >= 0) {
      syms[static_cast<std::size_t>(rnext)].prev =
          static_cast<std::int32_t>(cand.left);
    }
    push_pair(left.prev, static_cast<std::int32_t>(cand.left));
    push_pair(static_cast<std::int32_t>(cand.left), rnext);
  }

  for (std::int32_t cur = 0; cur >= 0;
       cur = syms[static_cast<std::size_t>(cur)].next) {
    const auto& sym = syms[static_cast<std::size_t>(cur)];
    if (sym.len > 0) emit_span(sym.pos, sym.len);
  }
}

std::vector<std::string> pretok_gpt(std::string_view text,
                                    const std::string& pre) {
  auto chunks =
      tokenizer_regex::split(std::string(text), regex_profile_for(pre));
  for (auto& chunk : chunks) chunk = space_to_gi(chunk);
  return chunks;
}

std::vector<std::string> pretok_sp(std::string_view text) {
  const std::string s = space_to_sp(text);
  std::vector<std::string> segs;
  std::string cur;
  auto flush = [&]() {
    if (!cur.empty()) {
      segs.push_back(cur);
      cur.clear();
    }
  };
  for (std::size_t i = 0; i < s.size();) {
    if (i + 2 < s.size() && s[i] == kSp0 && s[i + 1] == kSp1 &&
        s[i + 2] == kSp2) {
      flush();
      cur.append(s, i, 3);
      i += 3;
      while (i < s.size() &&
             !(i + 2 < s.size() && s[i] == kSp0 && s[i + 1] == kSp1 &&
               s[i + 2] == kSp2)) {
        const std::size_t n = utf8_char_len(s, i);
        cur.append(s, i, n);
        i += n;
      }
      flush();
    } else {
      const std::size_t n = utf8_char_len(s, i);
      cur.append(s, i, n);
      i += n;
    }
  }
  flush();
  return segs;
}

void encode_plain_fragment(const TokenizerTable& t, std::string_view fragment,
                           std::vector<std::uint64_t>* ids,
                           std::string* scratch) {
  if (fragment.empty()) return;
  auto segs = t.model == "gemma4" ? pretok_sp(fragment)
                                  : pretok_gpt(fragment, t.pre);
  for (const auto& seg : segs) {
    bpe_encode_segment(t, seg, ids, scratch);
  }
}

void insert_special_trie(std::vector<SpecialTokenTrieNode>* trie,
                         const std::string& piece, std::uint64_t id) {
  if (piece.empty()) return;
  if (trie->empty()) trie->emplace_back();
  std::size_t node = 0;
  for (unsigned char c : piece) {
    std::int32_t next = (*trie)[node].next[c];
    if (next < 0) {
      next = static_cast<std::int32_t>(trie->size());
      (*trie)[node].next[c] = next;
      trie->emplace_back();
    }
    node = static_cast<std::size_t>(next);
  }
  if (!(*trie)[node].has_token) {
    (*trie)[node].has_token = true;
    (*trie)[node].token_id = id;
  }
}

bool match_special_trie(const std::vector<SpecialTokenTrieNode>& trie,
                        std::string_view text, std::size_t pos,
                        std::size_t* out_len, std::uint64_t* out_id) {
  if (trie.empty() || pos >= text.size()) return false;
  std::size_t node = 0;
  std::size_t best_len = 0;
  std::uint64_t best_id = 0;
  for (std::size_t i = pos; i < text.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    const std::int32_t next = trie[node].next[c];
    if (next < 0) break;
    node = static_cast<std::size_t>(next);
    if (trie[node].has_token) {
      best_len = i - pos + 1;
      best_id = trie[node].token_id;
    }
  }
  if (best_len > 0) {
    *out_len = best_len;
    *out_id = best_id;
    return true;
  }
  return false;
}

}  // namespace

void finalize_tokenizer_table(TokenizerTable* t) {
  if (!t) return;
  t->vocab = t->tokens.size();
  t->loaded = !t->tokens.empty();

  // Apply profile defaults where GGUF did not specify an explicit override.
  if (t->pre == "inkling2") {
    if (!t->ignore_merges_known) t->ignore_merges = true;
    if (!t->clean_spaces_known) t->clean_spaces = false;
    if (!t->add_bos_known) t->add_bos = false;
    if (!t->add_eos_known) t->add_eos = false;
  }

  t->piece_to_id.clear();
  t->normal_piece_to_id.clear();
  t->special_trie.clear();
  t->eog_ids.clear();

  t->piece_to_id.reserve(t->tokens.size() * 2);
  t->normal_piece_to_id.reserve(t->tokens.size() * 2);

  const bool has_types = t->token_types.size() == t->tokens.size();
  for (std::uint64_t i = 0; i < t->tokens.size(); ++i) {
    const std::string& p = t->tokens[static_cast<std::size_t>(i)];
    t->piece_to_id.emplace(p, i);
    const TokenType tt = has_types
                             ? static_cast<TokenType>(
                                   t->token_types[static_cast<std::size_t>(i)])
                             : TokenType::Normal;
    if (tt == TokenType::Control || tt == TokenType::UserDefined) {
      insert_special_trie(&t->special_trie, p, i);
    }
    if (tt != TokenType::Control && tt != TokenType::Unused) {
      t->normal_piece_to_id.emplace(p, i);
    }
  }

  // Build EOG set.
  if (t->eos_known && t->eos_id < t->tokens.size()) {
    t->eog_ids.insert(t->eos_id);
  }
  if (t->eot_known && t->eot_id < t->tokens.size()) {
    t->eog_ids.insert(t->eot_id);
  }
  for (std::uint64_t i = 0; i < t->tokens.size(); ++i) {
    const TokenType tt = has_types
                             ? static_cast<TokenType>(
                                   t->token_types[static_cast<std::size_t>(i)])
                             : TokenType::Normal;
    if (has_types && tt != TokenType::Control && tt != TokenType::UserDefined) {
      continue;
    }
    const std::string& p = t->tokens[static_cast<std::size_t>(i)];
    if (t->pre == "inkling2") {
      if (p == "<|content_model_end_sampling|>" || p == "<|endoftext|>") {
        t->eog_ids.insert(i);
      }
    } else {
      if (p == "<|endoftext|>" || p == "<|eot_id|>" || p == "<|im_end|>" ||
          p == "<|return|>" || p == "<end_of_turn>" || p == "<turn|>") {
        t->eog_ids.insert(i);
      }
    }
  }
  // Explicitly ensure <|end_message|> is never classified as EOG: Inkling uses
  // it as a typed block separator between thinking/text/tool messages.
  const auto end_msg_it = t->piece_to_id.find("<|end_message|>");
  if (end_msg_it != t->piece_to_id.end()) {
    t->eog_ids.erase(end_msg_it->second);
  }

  t->encode_ready = t->loaded &&
                    (!t->bpe_ranks.empty() || t->ignore_merges) &&
                    !t->piece_to_id.empty();
  if (t->loaded && t->model != "gemma4" && !pre_profile_supported(t->pre)) {
    t->encode_ready = false;
    t->note = "unsupported native tokenizer pre-tokenizer: " + t->pre;
    return;
  }
  if (t->encode_ready && (t->pre == "gpt-4o" || t->pre == "inkling2" ||
                          t->pre == "tekken" || t->pre == "tekken-v15" ||
                          t->pre == "tekken-num3" || t->pre == "tekken-v13")) {
    const auto& lookup =
        !t->normal_piece_to_id.empty() ? t->normal_piece_to_id : t->piece_to_id;
    for (const auto& byte_piece : gpt2_byte_table()) {
      if (lookup.find(byte_piece) == lookup.end()) {
        t->encode_ready = false;
        t->note = t->pre + " tokenizer missing complete byte fallback vocabulary";
        return;
      }
    }
  }
  if (t->encode_ready) {
    t->note =
        t->model == "gemma4"
            ? "GGUF tokens+merges loaded; SentencePiece boundary path"
            : "GGUF tokens+merges loaded; declared " +
                  (t->pre.empty() ? std::string("gpt2") : t->pre) +
                  " regex byte-BPE; " + tokenizer_regex::runtime();
  } else if (t->loaded) {
    t->note =
        "GGUF tokens loaded; detok only (no merges — encode unavailable)";
  }
}

TokenizerTable load_tokenizer_from_gguf(const std::string& path) {
  TokenizerTable t;
  t.path = path;
  if (path.empty()) {
    t.note = "empty path";
    return t;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    t.note = "unreadable:" + path;
    return t;
  }
  char magic[4];
  if (!read_exact(in, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
    t.note = "not GGUF";
    return t;
  }
  bool ok = true;
  (void)read_u32(in, &ok);
  if (!ok) {
    t.note = "truncated version";
    return t;
  }
  (void)read_u64(in, &ok);
  if (!ok) {
    t.note = "truncated n_tensors";
    return t;
  }
  std::uint64_t n_kv = read_u64(in, &ok);
  if (!ok || n_kv > 65536) {
    t.note = "bad n_kv";
    return t;
  }

  for (std::uint64_t i = 0; i < n_kv; ++i) {
    std::string key = read_string(in, &ok);
    if (!ok) {
      t.note = "truncated key";
      return t;
    }
    std::uint32_t vtype = read_u32(in, &ok);
    if (!ok) {
      t.note = "truncated type";
      return t;
    }

    if (key == "tokenizer.ggml.model" && vtype == 8) {
      t.model = read_string(in, &ok);
      if (!ok) {
        t.note = "bad model str";
        return t;
      }
    } else if (key == "tokenizer.ggml.pre" && vtype == 8) {
      t.pre = read_string(in, &ok);
      if (!ok) {
        t.note = "bad pre str";
        return t;
      }
    } else if (key == "tokenizer.ggml.tokens" && vtype == 9) {
      std::uint32_t et = read_u32(in, &ok);
      std::uint64_t n = read_u64(in, &ok);
      if (!ok || et != 8 || n == 0 || n > (1ull << 20)) {
        t.note = "bad tokens array";
        return t;
      }
      t.tokens.resize(static_cast<std::size_t>(n));
      for (std::uint64_t j = 0; j < n; ++j) {
        t.tokens[static_cast<std::size_t>(j)] = read_string(in, &ok);
        if (!ok) {
          t.note = "truncated token piece at " + std::to_string(j);
          return t;
        }
      }
      t.vocab = n;
    } else if (key == "tokenizer.ggml.token_type" && vtype == 9) {
      std::uint32_t et = read_u32(in, &ok);
      std::uint64_t n = read_u64(in, &ok);
      if (!ok || n > (1ull << 20) ||
          !(et == 0 || et == 1 || et == 4 || et == 5)) {
        t.note = "bad token_type array";
        return t;
      }
      t.token_types.resize(static_cast<std::size_t>(n));
      if (et == 5) {
        std::vector<std::int32_t> raw(static_cast<std::size_t>(n));
        if (n > 0 && !read_exact(in, raw.data(), raw.size() * sizeof(std::int32_t))) {
          t.note = "truncated token_type array";
          return t;
        }
        for (std::size_t j = 0; j < raw.size(); ++j) {
          const std::int32_t v = raw[j];
          t.token_types[j] =
              static_cast<std::uint8_t>((v >= 0 && v <= 255) ? v : 0);
        }
      } else if (et == 4) {
        std::vector<std::uint32_t> raw(static_cast<std::size_t>(n));
        if (n > 0 && !read_exact(in, raw.data(), raw.size() * sizeof(std::uint32_t))) {
          t.note = "truncated token_type array";
          return t;
        }
        for (std::size_t j = 0; j < raw.size(); ++j) {
          t.token_types[j] =
              static_cast<std::uint8_t>(raw[j] <= 255u ? raw[j] : 0u);
        }
      } else {
        if (n > 0 && !read_exact(in, t.token_types.data(), t.token_types.size())) {
          t.note = "truncated token_type array";
          return t;
        }
      }
    } else if (key == "tokenizer.ggml.merges" && vtype == 9) {
      std::uint32_t et = read_u32(in, &ok);
      std::uint64_t n = read_u64(in, &ok);
      if (!ok || et != 8 || n > (1ull << 22)) {
        t.note = "bad merges array";
        return t;
      }
      t.bpe_ranks.reserve(static_cast<std::size_t>(n) * 2);
      for (std::uint64_t j = 0; j < n; ++j) {
        std::string m = read_string(in, &ok);
        if (!ok) {
          t.note = "truncated merge at " + std::to_string(j);
          return t;
        }
        // rank = order in file (lowest index merges first; duplicate keeps first)
        t.bpe_ranks.emplace(std::move(m), static_cast<int>(j));
      }
      t.n_merges = n;
    } else if ((key == "tokenizer.ggml.bos_token_id" ||
                key == "tokenizer.ggml.eos_token_id" ||
                key == "tokenizer.ggml.eot_token_id" ||
                key == "tokenizer.ggml.unknown_token_id" ||
                key == "tokenizer.ggml.padding_token_id") &&
               (vtype == 4 || vtype == 5 || vtype == 10 || vtype == 11)) {
      std::uint64_t id = 0;
      bool valid = false;
      if (!read_int_id(in, vtype, &id, &valid)) {
        t.note = "bad special id";
        return t;
      }
      if (valid) {
        if (key == "tokenizer.ggml.bos_token_id") {
          t.bos_id = id;
          t.bos_known = true;
        } else if (key == "tokenizer.ggml.eos_token_id") {
          t.eos_id = id;
          t.eos_known = true;
        } else if (key == "tokenizer.ggml.eot_token_id") {
          t.eot_id = id;
          t.eot_known = true;
        } else if (key == "tokenizer.ggml.padding_token_id") {
          t.pad_id = id;
          t.pad_known = true;
        } else if (key == "tokenizer.ggml.unknown_token_id") {
          t.unk_id = id;
          t.unk_known = true;
        }
      }
    } else if ((key == "tokenizer.ggml.add_bos_token" ||
                key == "tokenizer.ggml.add_eos_token" ||
                key == "tokenizer.ggml.clean_spaces" ||
                key == "tokenizer.ggml.ignore_merges") &&
               vtype == 7) {
      const bool flag = read_u8(in, &ok) != 0;
      if (!ok) {
        t.note = "bad bool flag at " + key;
        return t;
      }
      if (key == "tokenizer.ggml.add_bos_token") {
        t.add_bos = flag;
        t.add_bos_known = true;
      } else if (key == "tokenizer.ggml.add_eos_token") {
        t.add_eos = flag;
        t.add_eos_known = true;
      } else if (key == "tokenizer.ggml.clean_spaces") {
        t.clean_spaces = flag;
        t.clean_spaces_known = true;
      } else if (key == "tokenizer.ggml.ignore_merges") {
        t.ignore_merges = flag;
        t.ignore_merges_known = true;
      }
    } else {
      if (!skip_value(in, vtype)) {
        t.note = "skip failed at " + key;
        return t;
      }
    }
  }

  if (t.tokens.empty()) {
    t.note = "no tokenizer.ggml.tokens in metadata";
    return t;
  }
  finalize_tokenizer_table(&t);
  return t;
}

bool is_control_token(const TokenizerTable& t, std::uint64_t id) {
  if (!t.loaded || id >= t.tokens.size()) return false;
  return token_type_of(t, id) == TokenType::Control;
}

bool is_eog(const TokenizerTable& t, std::uint64_t id) {
  if (!t.loaded || id >= t.tokens.size()) return false;
  return t.eog_ids.find(id) != t.eog_ids.end();
}

std::string token_to_piece(const TokenizerTable& t, std::uint64_t id,
                           bool special) {
  if (!t.loaded || id >= t.tokens.size()) return {};
  const std::string& piece = t.tokens[static_cast<std::size_t>(id)];
  const TokenType tt = token_type_of(t, id);
  if (tt == TokenType::Control || tt == TokenType::Unused) {
    return special ? piece : std::string{};
  }
  if (tt == TokenType::UserDefined) {
    return piece;
  }
  return t.model == "gemma4" ? pretty_piece(piece) : gpt2_piece_to_text(piece);
}

std::string detokenize_id(const TokenizerTable& t, std::uint64_t id) {
  if (!t.loaded || id >= t.tokens.size()) return {};
  return pretty_piece(t.tokens[static_cast<std::size_t>(id)]);
}

std::string detokenize_ids(const TokenizerTable& t,
                           const std::vector<std::uint64_t>& ids) {
  if (!t.loaded) return {};
  std::string out;
  out.reserve(ids.size() * 4);
  for (std::uint64_t id : ids) {
    if (id >= t.tokens.size()) {
      out += "<?>";
      continue;
    }
    out += token_to_piece(t, id, /*special=*/true);
  }
  return out;
}

std::vector<std::uint64_t> tokenize(const TokenizerTable& t,
                                    std::string_view text, bool add_special,
                                    bool parse_special) {
  if (parse_special) return tokenize_rendered(t, text, {}, add_special);
  std::vector<std::uint64_t> ids;
  if (!t.encode_ready) return ids;
  if (add_special && t.add_bos && t.bos_known) {
    ids.push_back(t.bos_id);
  }
  std::string scratch;
  encode_plain_fragment(t, text, &ids, &scratch);
  if (add_special && t.add_eos && t.eos_known) {
    ids.push_back(t.eos_id);
  }
  return ids;
}

std::vector<std::uint64_t> tokenize_rendered(const TokenizerTable& t,
                                             std::string_view text,
                                             const std::vector<ContentSpan>& content,
                                             bool add_special) {
  std::vector<std::uint64_t> ids;
  if (!t.encode_ready) return ids;
  if (add_special && t.add_bos && t.bos_known) {
    ids.push_back(t.bos_id);
  }
  std::string scratch;
  std::size_t plain_start = 0;
  std::size_t pos = 0;
  auto span = content.begin();  // the first span that ends past pos
  while (pos < text.size()) {
    while (span != content.end() && span->end <= pos) ++span;
    const std::size_t next_content = span != content.end() ? span->begin : text.size();
    std::size_t mlen = 0;
    std::uint64_t mid = 0;
    bool hit = match_special_trie(t.special_trie, text, pos, &mlen, &mid);
    if (hit && pos + mlen > next_content && is_control_token(t, mid)) {
      // Spelled by a message, or begun by the template and finished by one: only what the template
      // wrote alone can still be a token here.
      hit = pos < next_content &&
            match_special_trie(t.special_trie, text.substr(0, next_content), pos, &mlen, &mid);
    }
    if (hit) {
      if (pos > plain_start) {
        encode_plain_fragment(t, text.substr(plain_start, pos - plain_start),
                              &ids, &scratch);
      }
      ids.push_back(mid);
      pos += mlen;
      plain_start = pos;
    } else {
      ++pos;
    }
  }
  if (plain_start < text.size()) {
    encode_plain_fragment(t, text.substr(plain_start), &ids, &scratch);
  }
  if (add_special && t.add_eos && t.eos_known) {
    ids.push_back(t.eos_id);
  }
  return ids;
}

std::vector<std::uint64_t> encode_text(const TokenizerTable& t,
                                       const std::string& text) {
  return tokenize(t, text, /*add_special=*/false, /*parse_special=*/false);
}

std::vector<std::uint64_t> encode_text(const TokenizerTable& t,
                                       const std::string& text,
                                       bool parse_special) {
  return tokenize(t, text, /*add_special=*/false, parse_special);
}

std::vector<std::uint64_t> encode_gemma4_user_prompt(
    const TokenizerTable& t, const std::string& user_text,
    bool enable_thinking) {
  std::vector<std::uint64_t> ids;
  if (!t.encode_ready || t.model != "gemma4" || !t.bos_known ||
      user_text.empty())
    return ids;

  auto append_special = [&](const char* piece) {
    const auto it = t.piece_to_id.find(piece);
    if (it == t.piece_to_id.end()) return false;
    ids.push_back(it->second);
    return true;
  };
  auto append_text = [&](const std::string& text) {
    const auto encoded = encode_text(t, text);
    if (encoded.empty()) return false;
    ids.insert(ids.end(), encoded.begin(), encoded.end());
    return true;
  };

  ids.push_back(t.bos_id);
  if (!append_special("<|turn>") || !append_text("user\n") ||
      !append_text(user_text) || !append_special("<turn|>") ||
      !append_text("\n") || !append_special("<|turn>") ||
      !append_text("model\n"))
    return {};
  if (!enable_thinking &&
      (!append_special("<|channel>") || !append_text("thought\n") ||
       !append_special("<channel|>")))
    return {};
  return ids;
}

std::vector<std::uint64_t> encode_gptoss_harmony_prompt(
    const TokenizerTable& t, const std::string& user_text,
    const std::string& reasoning, const std::string& instructions,
    const std::string& current_date) {
  std::vector<std::uint64_t> ids;
  if (!t.encode_ready || t.model == "gemma4" || user_text.empty()) return ids;

  auto append_special = [&](const char* piece) {
    const auto it = t.piece_to_id.find(piece);
    if (it == t.piece_to_id.end()) return false;
    ids.push_back(it->second);
    return true;
  };
  auto append_text = [&](const std::string& text) {
    const auto encoded = encode_text(t, text);
    if (encoded.empty()) return false;
    ids.insert(ids.end(), encoded.begin(), encoded.end());
    return true;
  };

  const std::string system_text =
      "You are ChatGPT, a large language model trained by OpenAI.\n"
      "Knowledge cutoff: 2024-06\n"
      "Current date: " + current_date + "\n\n"
      "Reasoning: " + reasoning + "\n\n"
      "# Valid channels: analysis, commentary, final. Channel must be included "
      "for every message.";

  if (!append_special("<|start|>") || !append_text("system") ||
      !append_special("<|message|>") || !append_text(system_text) ||
      !append_special("<|end|>"))
    return {};

  if (!instructions.empty()) {
    if (!append_special("<|start|>") || !append_text("developer") ||
        !append_special("<|message|>") ||
        !append_text("# Instructions\n\n" + instructions) ||
        !append_special("<|end|>"))
      return {};
  }

  if (!append_special("<|start|>") || !append_text("user") ||
      !append_special("<|message|>") || !append_text(user_text) ||
      !append_special("<|end|>"))
    return {};

  if (!append_special("<|start|>") || !append_text("assistant")) return {};
  return ids;
}

std::string roundtrip_text(const TokenizerTable& t, const std::string& text) {
  return detokenize_ids(t, encode_text(t, text));
}

std::string tokenizer_table_json(const TokenizerTable& t) {
  std::ostringstream o;
  o << "{"
    << "\"loaded\":" << (t.loaded ? "true" : "false") << ","
    << "\"encode_ready\":" << (t.encode_ready ? "true" : "false") << ","
    << "\"path\":\"" << json_escape(t.path) << "\","
    << "\"model\":\"" << json_escape(t.model) << "\","
    << "\"pre\":\"" << json_escape(t.pre) << "\","
    << "\"vocab\":" << t.vocab << ","
    << "\"n_merges\":" << t.n_merges << ","
    << "\"bos_known\":" << (t.bos_known ? "true" : "false") << ","
    << "\"bos_id\":" << t.bos_id << ","
    << "\"eos_known\":" << (t.eos_known ? "true" : "false") << ","
    << "\"eos_id\":" << t.eos_id << ","
    << "\"eot_known\":" << (t.eot_known ? "true" : "false") << ","
    << "\"eot_id\":" << t.eot_id << ","
    << "\"pad_known\":" << (t.pad_known ? "true" : "false") << ","
    << "\"pad_id\":" << t.pad_id << ","
    << "\"ignore_merges\":" << (t.ignore_merges ? "true" : "false") << ","
    << "\"clean_spaces\":" << (t.clean_spaces ? "true" : "false") << ","
    << "\"note\":\"" << json_escape(t.note) << "\""
    << "}";
  return o.str();
}

std::string detok_result_json(const TokenizerTable& t,
                              const std::vector<std::uint64_t>& ids,
                              const std::string& text) {
  std::ostringstream o;
  o << "{"
    << "\"ok\":" << (t.loaded ? "true" : "false") << ","
    << "\"vocab\":" << t.vocab << ","
    << "\"n_ids\":" << ids.size() << ","
    << "\"ids\":\"";
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (i) o << ",";
    o << ids[i];
  }
  o << "\","
    << "\"text\":\"" << json_escape(text) << "\","
    << "\"model\":\"" << json_escape(t.model) << "\","
    << "\"note\":\"" << json_escape(t.note) << "\""
    << "}";
  return o.str();
}

std::string encode_result_json(const TokenizerTable& t, const std::string& text,
                               const std::vector<std::uint64_t>& ids,
                               const std::string& roundtrip) {
  std::ostringstream o;
  o << "{"
    << "\"ok\":" << (t.encode_ready && !ids.empty() ? "true" : "false") << ","
    << "\"encode_ready\":" << (t.encode_ready ? "true" : "false") << ","
    << "\"text\":\"" << json_escape(text) << "\","
    << "\"n_ids\":" << ids.size() << ","
    << "\"ids\":\"";
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (i) o << ",";
    o << ids[i];
  }
  o << "\","
    << "\"roundtrip\":\"" << json_escape(roundtrip) << "\","
    << "\"roundtrip_ok\":"
    << (roundtrip == text || roundtrip.find(text) != std::string::npos
            ? "true"
            : "false")
    << ","
    << "\"vocab\":" << t.vocab << ","
    << "\"n_merges\":" << t.n_merges << ","
    << "\"note\":\"" << json_escape(t.note) << "\""
    << "}";
  return o.str();
}

}  // namespace kps::keel
