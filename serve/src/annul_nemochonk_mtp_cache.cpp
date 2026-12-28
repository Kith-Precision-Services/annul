// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
//
// Fast served-FITQ2 teacher-cache dumper for Mistral 5 NemoChonk-Nano native blk.40 MTP alignment.
// Tokenizes rollout JSONL rows via the GGUF's exact tokenizer, streams them through
// NemoChonkAqlEngine (FP16 KV, exact full-vocab FITQ2 logits), and writes:
//   mtp_cache.safetensors + meta.json
//
// With --answer N each row is a prompt only. The engine reads it once, answers by the serve's sampling rule
// (temperature 1, min_p) and writes one file per row, so that any drafter can be replayed on it afterwards:
//   walk_<row>.safetensors: ids I32 [L]; h BF16 [H, D], the trunk's hidden states of places h0..h0+H;
//   topk_ids I32 / topk_probs F32 [A, K], the next-word odds after places p0..p0+A; metadata p0, h0, prompt_id

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "kps/keel/annul_commit.hpp"
#include "kps/keel/nemochonk_aql_engine.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/serve/native_json_wire.hpp"

namespace fs = std::filesystem;
namespace jw = kps::serve::native_json_wire;

namespace {

struct InputRow {
  std::string prompt_id;
  std::vector<int32_t> ids;
  int32_t p0 = 0;
  int32_t n_pos = 0;
  int32_t prompt_tokens_srv = 0;
};

struct TensorEntry {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  size_t nbytes = 0;
};

void write_u64_le(std::ostream& os, uint64_t v) {
  char buf[8];
  for (int i = 0; i < 8; ++i) buf[i] = static_cast<char>((v >> (8 * i)) & 0xffu);
  os.write(buf, 8);
}

bool write_safetensors_file(
    const fs::path& path,
    const std::vector<TensorEntry>& entries,
    const std::vector<std::vector<uint8_t>>& blobs,
    std::string& err,
    const std::string& metadata = {}) {
  std::ostringstream hdr;
  hdr << "{";
  if (!metadata.empty()) hdr << "\"__metadata__\":" << metadata << (entries.empty() ? "" : ",");
  size_t off = 0;
  for (size_t i = 0; i < entries.size(); ++i) {
    if (i > 0) hdr << ",";
    const auto& e = entries[i];
    const size_t end = off + e.nbytes;
    hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
    for (size_t d = 0; d < e.shape.size(); ++d) {
      if (d > 0) hdr << ",";
      hdr << e.shape[d];
    }
    hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
    off = end;
  }
  hdr << "}";
  std::string hstr = hdr.str();
  while ((hstr.size() % 8u) != 0u) hstr.push_back(' ');
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    err = "failed to open output safetensors: " + path.string();
    return false;
  }
  write_u64_le(ofs, static_cast<uint64_t>(hstr.size()));
  ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
  for (const auto& b : blobs) {
    if (!b.empty()) {
      ofs.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    }
  }
  if (!ofs.good()) {
    err = "write failed for safetensors: " + path.string();
    return false;
  }
  return true;
}

template <typename T>
std::vector<uint8_t> to_bytes(const std::vector<T>& v) {
  std::vector<uint8_t> out(v.size() * sizeof(T));
  if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
  return out;
}

void write_int_vec_json(std::ostream& os, const std::vector<int32_t>& v) {
  os << "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i > 0) os << ",";
    os << v[i];
  }
  os << "]";
}

void write_json_str(std::ostream& os, std::string_view s) {
  os << "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') {
      os << '\\' << c;
    } else if (c == '\n') {
      os << "\\n";
    } else if (c == '\r') {
      os << "\\r";
    } else if (c == '\t') {
      os << "\\t";
    } else {
      os << c;
    }
  }
  os << "\"";
}

uint16_t to_bf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

struct AnswerOptions {
  int32_t max_words = 0;     // 0: rows bring their own answers
  int32_t h_window = -1;     // prompt places whose hidden states are kept; -1: all
  double min_p = 0.005;
  uint64_t seed = 1;
};

// The next-word odds of one row of logits at temperature 1: the K most likely words, and one word drawn by the
// serve's rule (words under min_p times the best are dropped).
int32_t odds_and_word(const std::vector<float>& logits, int32_t K, double min_p, std::mt19937_64& rng,
                      std::vector<uint32_t>& ids, std::vector<float>& probs) {
  const float best = *std::max_element(logits.begin(), logits.end());
  double sum = 0.0, kept = 0.0;
  for (float v : logits) {
    const double e = std::exp(static_cast<double>(v) - best);
    sum += e;
    if (e >= min_p) kept += e;
  }
  std::vector<int32_t> order(logits.size());
  std::iota(order.begin(), order.end(), 0);
  std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int32_t a, int32_t b) {
    return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)];
  });
  for (int32_t k = 0; k < K; ++k) {
    ids.push_back(static_cast<uint32_t>(order[static_cast<size_t>(k)]));
    probs.push_back(static_cast<float>(std::exp(static_cast<double>(logits[ids.back()]) - best) / sum));
  }
  double u = std::uniform_real_distribution<double>(0.0, kept)(rng);
  int32_t word = order[0];
  for (size_t v = 0; v < logits.size(); ++v) {
    const double e = std::exp(static_cast<double>(logits[v]) - best);
    if (e < min_p) continue;
    word = static_cast<int32_t>(v);
    u -= e;
    if (u <= 0.0) break;
  }
  return word;
}

bool answer_and_record(kps::keel::NemoChonkAqlEngine& engine, const kps::keel::TokenizerTable& tok,
                       const InputRow& row, size_t index, int32_t top_k, const AnswerOptions& ans,
                       const fs::path& out_dir, int32_t& words, std::string& err) {
  const size_t D = static_cast<size_t>(engine.arch().dim);
  const int32_t p0 = row.p0;
  const int32_t h0 = ans.h_window < 0 ? 0 : std::max(0, p0 - ans.h_window);
  std::mt19937_64 rng(ans.seed * 1000003u + index);
  std::vector<int32_t> ids = row.ids, am;
  std::vector<uint16_t> h;
  std::vector<uint32_t> top_ids;
  std::vector<float> top_probs, logits, chunk_h;
  engine.reset_slot(0);
  engine.select_slot(0);
  auto keep_h = [&](const float* src, size_t rows) {
    for (size_t c = 0; c < rows * D; ++c) h.push_back(to_bf16(src[c]));
  };
  for (int32_t off = 0; off < p0;) {
    const int32_t n = std::min(engine.max_batch(), p0 - off);
    const bool last = off + n == p0;
    chunk_h.clear();
    if (!engine.forward_trunk_impl(std::span<const int32_t>(ids).subspan(static_cast<size_t>(off), static_cast<size_t>(n)),
                                   last ? 1 : 0, am, last ? &logits : nullptr, &chunk_h, err)) {
      return false;
    }
    const int32_t skip = std::clamp(h0 - off, 0, n);
    keep_h(chunk_h.data() + static_cast<size_t>(skip) * D, static_cast<size_t>(n - skip));
    off += n;
  }
  std::vector<uint32_t> first_ids;
  std::vector<float> first_probs;
  int32_t word = odds_and_word(logits, top_k, ans.min_p, rng, first_ids, first_probs);
  for (words = 0; words < ans.max_words; ++words) {
    ids.push_back(word);
    if (kps::keel::is_eog(tok, static_cast<uint64_t>(word))) break;
    const int32_t one[1] = {word};
    if (!engine.forward_trunk_impl(one, 1, am, &logits, nullptr, err)) return false;
    keep_h(engine.slot_state(0)->trunk_last_h.data(), 1);
    word = odds_and_word(logits, top_k, ans.min_p, rng, top_ids, top_probs);
  }
  ids.push_back(word);
  const int64_t A = static_cast<int64_t>(top_ids.size()) / top_k;
  std::vector<TensorEntry> entries;
  std::vector<std::vector<uint8_t>> blobs;
  auto add = [&](const char* name, const char* type, std::vector<int64_t> shape, std::vector<uint8_t> bytes) {
    entries.push_back({name, type, std::move(shape), bytes.size()});
    blobs.push_back(std::move(bytes));
  };
  add("ids", "I32", {static_cast<int64_t>(ids.size())}, to_bytes(ids));
  add("h", "BF16", {static_cast<int64_t>(h.size() / D), static_cast<int64_t>(D)}, to_bytes(h));
  add("topk_ids", "I32", {A, top_k}, to_bytes(top_ids));
  add("topk_probs", "F32", {A, top_k}, to_bytes(top_probs));
  std::ostringstream meta;
  meta << "{\"format\":\"nemochonk_walk_v1\",\"p0\":\"" << p0 << "\",\"h0\":\"" << h0 << "\",\"prompt_id\":";
  write_json_str(meta, row.prompt_id);
  meta << "}";
  char name[32];
  std::snprintf(name, sizeof name, "walk_%04zu.safetensors", index);
  return write_safetensors_file(out_dir / name, entries, blobs, err, meta.str());
}

void print_usage(std::ostream& os) {
  os << "usage: annul_nemochonk_mtp_cache --model GGUF --hsaco FILE --rows JSONL --out-dir DIR "
        "[--top-k 64] [--kv-pre-window 512] [--max-ctx 8192] [--max-batch 128] "
        "[--max-rows 0] [--max-turn-tokens 256] [--skip-prompt-delta 8]\n"
        "       [--answer WORDS [--h-window PLACES] [--seed N] [--min-p 0.005] [--first-row N]]\n"
        "       [--kv-quant fp16|tq4] [--kv-blendq SPEC] [--count-only]\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (kps::keel::said_version(argc, argv, "annul_nemochonk_mtp_cache")) return 0;
  std::string model_path, hsaco_path, rows_path, out_dir;
  int32_t top_k = 64;
  int32_t kv_pre_window = 512;
  int32_t max_ctx = 8192;
  int32_t max_batch = 128;
  int32_t max_rows = 0;
  int32_t max_turn_tokens = 256;
  int32_t skip_prompt_delta = 8;
  int32_t first_row = 0;
  bool count_only = false;
  std::string kv_quant = "fp16", kv_blendq = "off";
  AnswerOptions ans;

  for (int i = 1; i < argc; ++i) {
    std::string_view a = argv[i];
    auto need = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "missing value for " << flag << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      print_usage(std::cout);
      return 0;
    } else if (a == "--model") model_path = need("--model");
    else if (a == "--hsaco") hsaco_path = need("--hsaco");
    else if (a == "--rows") rows_path = need("--rows");
    else if (a == "--out-dir") out_dir = need("--out-dir");
    else if (a == "--top-k") top_k = std::stoi(need("--top-k"));
    else if (a == "--kv-pre-window") kv_pre_window = std::stoi(need("--kv-pre-window"));
    else if (a == "--max-ctx") max_ctx = std::stoi(need("--max-ctx"));
    else if (a == "--max-batch") max_batch = std::stoi(need("--max-batch"));
    else if (a == "--max-rows") max_rows = std::stoi(need("--max-rows"));
    else if (a == "--max-turn-tokens") max_turn_tokens = std::stoi(need("--max-turn-tokens"));
    else if (a == "--skip-prompt-delta") skip_prompt_delta = std::stoi(need("--skip-prompt-delta"));
    else if (a == "--answer") ans.max_words = std::stoi(need("--answer"));
    else if (a == "--h-window") ans.h_window = std::stoi(need("--h-window"));
    else if (a == "--seed") ans.seed = std::stoull(need("--seed"));
    else if (a == "--min-p") ans.min_p = std::stod(need("--min-p"));
    else if (a == "--first-row") first_row = std::stoi(need("--first-row"));
    else if (a == "--kv-quant") kv_quant = need("--kv-quant");
    else if (a == "--kv-blendq") kv_blendq = need("--kv-blendq");
    else if (a == "--count-only") count_only = true;
    else {
      std::cerr << "unknown arg: " << a << "\n";
      return 2;
    }
  }
  if (model_path.empty() || rows_path.empty() ||
      (!count_only && (hsaco_path.empty() || out_dir.empty())) || (kv_quant != "fp16" && kv_quant != "tq4") ||
      (kv_quant == "tq4" && ans.max_words <= 0)) {
    print_usage(std::cerr);
    return 2;
  }

  kps::keel::TokenizerTable tok = kps::keel::load_tokenizer_from_gguf(model_path);
  if (!tok.loaded || !tok.encode_ready) {
    std::cerr << "failed to load GGUF tokenizer: " << tok.note << "\n";
    return 1;
  }

  std::vector<InputRow> rows;
  int32_t skipped = 0;
  {
    std::ifstream ifs(rows_path);
    if (!ifs) {
      std::cerr << "failed to open rows JSONL: " << rows_path << "\n";
      return 1;
    }
    std::string line;
    int32_t line_idx = 0;
    while (std::getline(ifs, line)) {
      if (line.empty()) continue;
      ++line_idx;
      try {
        auto obj = jw::object(line);
        const std::string ptxt = jw::string(obj.at("prompt_text"));
        const bool prompt_only = count_only || ans.max_words > 0;
        const std::string ctxt = prompt_only ? std::string() : jw::string(obj.at("completion_text"));
        std::string pid = "row_" + std::to_string(line_idx - 1);
        if (auto it = obj.find("prompt_id"); it != obj.end() && it->second != "null") {
          pid = jw::string(it->second);
        }
        int32_t pt_srv = 0;
        if (auto it = obj.find("prompt_tokens_srv"); it != obj.end() && it->second != "null") {
          pt_srv = static_cast<int32_t>(std::stoll(std::string(it->second)));
        }
        // With the opening token, as the serve sends it.
        auto p_ids_u = kps::keel::tokenize(tok, ptxt, /*add_special=*/true, /*parse_special=*/true);
        auto c_ids_u = kps::keel::encode_text(tok, ctxt, /*parse_special=*/true);
        const int32_t p0 = static_cast<int32_t>(p_ids_u.size());
        if (count_only) {
          std::cout << pid << "\t" << p0 << "\n";
          continue;
        }
        if (prompt_only) {
          if (p0 < 1 || p0 + ans.max_words + 2 > max_ctx) {
            std::cerr << "[mtpcache] skip " << pid << ": " << p0 << " places do not fit\n";
            ++skipped;
            continue;
          }
          InputRow r{};
          r.prompt_id = std::move(pid);
          r.p0 = p0;
          for (uint64_t u : p_ids_u) r.ids.push_back(static_cast<int32_t>(u));
          rows.push_back(std::move(r));
          if (max_rows > 0 && static_cast<int32_t>(rows.size()) >= max_rows) break;
          continue;
        }
        if (p0 < 1 || c_ids_u.size() < 3) {
          ++skipped;
          continue;
        }
        if (skip_prompt_delta >= 0 && pt_srv > 0 && std::abs(p0 - pt_srv) > skip_prompt_delta) {
          std::cerr << "[mtpcache] skip " << pid << " p0=" << p0 << " vs srv=" << pt_srv << "\n";
          ++skipped;
          continue;
        }
        const int32_t avail_n = static_cast<int32_t>(c_ids_u.size()) - 1;
        const int32_t n_pos = (max_turn_tokens > 0) ? std::min(avail_n, max_turn_tokens) : avail_n;
        if (n_pos < 3 || p0 + n_pos + 1 > max_ctx) {
          ++skipped;
          continue;
        }
        InputRow r{};
        r.prompt_id = std::move(pid);
        r.p0 = p0;
        r.n_pos = n_pos;
        r.prompt_tokens_srv = pt_srv;
        r.ids.reserve(static_cast<size_t>(p0 + n_pos + 1));
        for (uint64_t u : p_ids_u) r.ids.push_back(static_cast<int32_t>(u));
        for (int32_t j = 0; j < n_pos + 1; ++j) {
          r.ids.push_back(static_cast<int32_t>(c_ids_u[static_cast<size_t>(j)]));
        }
        rows.push_back(std::move(r));
        if (max_rows > 0 && static_cast<int32_t>(rows.size()) >= max_rows) break;
      } catch (const std::exception& ex) {
        std::cerr << "[mtpcache] parse skip line " << line_idx << ": " << ex.what() << "\n";
        ++skipped;
      }
    }
  }
  if (count_only) return 0;
  if (rows.empty()) {
    std::cerr << "no valid rows loaded (skipped=" << skipped << ")\n";
    return 1;
  }
  std::cerr << "[mtpcache] tokenized rows=" << rows.size() << " skipped=" << skipped << "\n";

  kps::keel::NemoChonkInitOptions opts{};
  opts.max_ctx = max_ctx;
  opts.max_batch = max_batch;
  opts.max_slots = 1;
  opts.elastic_kv = false;
  opts.kv_quant = kv_quant == "tq4" ? kps::keel::tq_kv::VellumKvQuantMode::TQ4
                                    : kps::keel::tq_kv::VellumKvQuantMode::FP16;
  opts.kv_blendq = kv_blendq;
  opts.mtp_lookback = false;
  opts.enable_solospec = false;
  opts.hsaco_path = hsaco_path;
  opts.warm_mtp_max_tokens = 0;

  kps::keel::NemoChonkAqlEngine engine;
  std::string err;
  const auto t_load0 = std::chrono::steady_clock::now();
  if (!engine.init(opts, err)) {
    std::cerr << "engine init failed: " << err << "\n";
    return 1;
  }
  if (!engine.load_model(model_path, err)) {
    std::cerr << "engine load_model failed: " << err << "\n";
    return 1;
  }
  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
  std::cerr << "[mtpcache] loaded FITQ2 model in " << load_s << "s; dim=" << engine.arch().dim
            << " vocab=" << engine.arch().vocab_size << " top_k=" << top_k << "\n";

  if (ans.max_words > 0) {
    fs::create_directories(out_dir);
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t ri = static_cast<size_t>(std::max(0, first_row)); ri < rows.size(); ++ri) {
      const auto t_row = std::chrono::steady_clock::now();
      int32_t words = 0;
      if (!answer_and_record(engine, tok, rows[ri], ri, top_k, ans, out_dir, words, err)) {
        std::cerr << "row " << ri << " (" << rows[ri].prompt_id << ") failed: " << err << "\n";
        return 1;
      }
      const auto now = std::chrono::steady_clock::now();
      std::cerr << "[mtpcache] walk " << ri + 1 << "/" << rows.size() << " " << rows[ri].prompt_id
                << " prompt=" << rows[ri].p0 << " answer=" << words
                << " s=" << std::chrono::duration<double>(now - t_row).count()
                << " total_s=" << std::chrono::duration<double>(now - t0).count() << "\n";
    }
    return 0;
  }

  const int64_t D = engine.arch().dim;
  const int64_t kv_dim = static_cast<int64_t>(engine.arch().n_kv_heads) * engine.arch().head_dim;

  std::vector<TensorEntry> entries;
  std::vector<std::vector<uint8_t>> blobs;
  std::ostringstream rows_meta;
  rows_meta << "[";

  int64_t total_toks = 0;
  double mass_acc = 0.0;
  const auto t0 = std::chrono::steady_clock::now();
  for (size_t ri = 0; ri < rows.size(); ++ri) {
    const auto& r = rows[ri];
    kps::keel::NemoChonkAqlEngine::MtpTeacherRowCapture cap{};
    if (!engine.capture_mtp_teacher_row(r.ids, r.p0, r.n_pos, top_k, kv_pre_window, cap, err)) {
      std::cerr << "row " << ri << " (" << r.prompt_id << ") capture failed: " << err << "\n";
      return 1;
    }
    const std::string pfx = "r." + std::to_string(ri) + ".";
    {
      auto b = to_bytes(cap.trunk_h_bf16);
      entries.push_back({pfx + "trunk_h", "BF16", {cap.n_pos, D}, b.size()});
      blobs.push_back(std::move(b));
    }
    {
      auto b = to_bytes(cap.k_bf16);
      entries.push_back({pfx + "k", "BF16", {cap.kv_rows, kv_dim}, b.size()});
      blobs.push_back(std::move(b));
    }
    {
      auto b = to_bytes(cap.v_bf16);
      entries.push_back({pfx + "v", "BF16", {cap.kv_rows, kv_dim}, b.size()});
      blobs.push_back(std::move(b));
    }
    {
      auto b = to_bytes(cap.topk_ids);
      entries.push_back({pfx + "topk_ids", "U32", {cap.n_pos, cap.top_k}, b.size()});
      blobs.push_back(std::move(b));
    }
    {
      auto b = to_bytes(cap.topk_probs);
      entries.push_back({pfx + "topk_probs", "F32", {cap.n_pos, cap.top_k}, b.size()});
      blobs.push_back(std::move(b));
    }
    if (ri > 0) rows_meta << ",";
    rows_meta << "{\"row_index\":" << ri << ",\"prompt_id\":";
    write_json_str(rows_meta, r.prompt_id);
    rows_meta << ",\"ids\":";
    write_int_vec_json(rows_meta, r.ids);
    rows_meta << ",\"p0\":" << cap.p0 << ",\"n_pos\":" << cap.n_pos
              << ",\"kv_start\":" << cap.kv_start << "}";
    total_toks += static_cast<int64_t>(r.ids.size());
    mass_acc += cap.mean_topk_mass;
    if ((ri + 1) % 20 == 0 || ri + 1 == rows.size()) {
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::cerr << "[mtpcache] row=" << (ri + 1) << "/" << rows.size()
                << " toks=" << total_toks
                << " mean_topk_mass=" << (mass_acc / static_cast<double>(ri + 1))
                << " tps=" << (static_cast<double>(total_toks) / std::max(1e-6, dt))
                << " dt=" << dt << "s\n";
    }
  }
  rows_meta << "]";

  fs::create_directories(out_dir);
  const fs::path st_path = fs::path(out_dir) / "mtp_cache.safetensors";
  if (!write_safetensors_file(st_path, entries, blobs, err)) {
    std::cerr << err << "\n";
    return 1;
  }
  {
    std::ofstream mfs(fs::path(out_dir) / "meta.json", std::ios::trunc);
    mfs << "{\"hidden_size\":" << D
        << ",\"kv_dim\":" << kv_dim
        << ",\"top_k\":" << top_k
        << ",\"rows\":" << rows_meta.str() << "}\n";
  }
  const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::cout << "{\"ok\":true,\"rows\":" << rows.size()
            << ",\"skipped\":" << skipped
            << ",\"tokens\":" << total_toks
            << ",\"mean_topk_mass\":" << (mass_acc / static_cast<double>(rows.size()))
            << ",\"elapsed_s\":" << total_s
            << ",\"tok_per_s\":" << (static_cast<double>(total_toks) / std::max(1e-6, total_s))
            << ",\"out_dir\":\"" << out_dir << "\"}\n";
  return 0;
}
