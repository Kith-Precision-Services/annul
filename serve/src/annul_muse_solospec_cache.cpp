// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
//
// Fast Had128S4 / Mix-A (FITQ2) teacher-cache dumper for Muse Glimmer 1.5 SoloSpec training.
// Streams rows through MuseGlimmerEngine (exact served weights, configurable KV quant/blendq,
// prefill mode & loop compaction, and exact softcapped full-vocab lm_head) and writes
// solospec_cache.safetensors + meta.json.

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
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "kps/keel/muse_glimmer_engine.hpp"
#include "kps/serve/native_json_wire.hpp"

namespace fs = std::filesystem;

namespace {

std::vector<int32_t> parse_layer_spec(std::string_view spec) {
  std::vector<int32_t> out;
  size_t pos = 0;
  while (pos < spec.size()) {
    size_t comma = spec.find(',', pos);
    if (comma == std::string_view::npos) comma = spec.size();
    std::string_view tok = spec.substr(pos, comma - pos);
    while (!tok.empty() && tok.front() == ' ') tok.remove_prefix(1);
    while (!tok.empty() && tok.back() == ' ') tok.remove_suffix(1);
    if (!tok.empty()) {
      const size_t dash = tok.find('-');
      if (dash != std::string_view::npos) {
        const int32_t a = std::stoi(std::string(tok.substr(0, dash)));
        const int32_t b = std::stoi(std::string(tok.substr(dash + 1)));
        for (int32_t x = a; x <= b; ++x) out.push_back(x);
      } else {
        out.push_back(std::stoi(std::string(tok)));
      }
    }
    pos = comma + 1;
  }
  return out;
}

struct InputRow {
  int32_t row_index = 0;
  std::vector<int32_t> ids;
  int32_t p0 = 0;
  int32_t n_pos = 0;
};

struct TensorEntry {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  size_t nbytes = 0;
  size_t offset = 0;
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
    std::string& err) {
  std::ostringstream hdr;
  hdr << "{";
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
    if (!b.empty()) ofs.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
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

void print_usage(std::ostream& os) {
  os << "usage: annul_muse_solospec_cache --model DIR --hsaco FILE --rows JSONL --out-dir DIR "
        "[--weight-format had128s4|mxfp4|mixa|fitq2] [--mixa-gguf FILE] "
        "[--kv-quant fp16|tq4] [--kv-blendq SPEC] "
        "[--prefill-mode exact|iu8|iu4] [--[no-]prefill-iu4] [--prefill-iu4-clip F] [--[no-]prefill-iu4-q8-oproj] "
        "[--loop-sidecar FILE] [--loop-passes N] [--loop-min-passes N] [--loop-exit-eps F] "
        "[--[no-]loop-prefill-compact] "
        "[--draft-layers 48-51|none] [--tap-layers 9,19,29,39,47] [--top-k 64] [--unnormalized-topk] "
        "[--tap-pre-window 0] [--max-ctx 8192] [--max-batch 512] [--max-logit-rows 128] "
        "[--max-rows 0] [--max-turn-tokens 0] [--shard-rows 0]\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir, hsaco_path, rows_path, out_dir, mixa_gguf_path, loop_sidecar_path;
  std::string draft_spec = "48-51";
  std::string tap_spec = "9,19,29,39,47";
  std::string weight_fmt = "had128s4";
  bool weight_fmt_explicit = false;
  std::string kv_quant_str = "fp16";
  kps::keel::tq_kv::VellumKvQuantMode kv_quant = kps::keel::tq_kv::VellumKvQuantMode::FP16;
  std::string kv_blendq = "off";
  kps::keel::MusePrefillQuantMode prefill_mode = kps::keel::MusePrefillQuantMode::Exact;
  std::string prefill_mode_str = "exact";
  float prefill_iu4_clip = 0.90f;
  bool prefill_iu4_q8_oproj = false;
  int32_t loop_passes = 0;
  int32_t loop_min_passes = 2;
  float loop_exit_eps = 0.0f;
  bool loop_prefill_compact = true;
  int32_t top_k = 64;
  bool unnormalized_topk = false;
  int32_t tap_pre_window = 0;
  int32_t max_rows = 0;
  int32_t max_turn_tokens = 0;
  int32_t shard_rows = 0;
  int32_t max_ctx = 8192;
  int32_t max_batch = 512;
  int32_t max_logit_rows = 128;
  bool max_logit_rows_explicit = false;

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
    } else if (a == "--model") model_dir = need("--model");
    else if (a == "--hsaco") hsaco_path = need("--hsaco");
    else if (a == "--rows") rows_path = need("--rows");
    else if (a == "--out-dir") out_dir = need("--out-dir");
    else if (a == "--draft-layers") draft_spec = need("--draft-layers");
    else if (a == "--tap-layers") tap_spec = need("--tap-layers");
    else if (a == "--weight-format" || a == "--weights") {
      weight_fmt = need(a == "--weights" ? "--weights" : "--weight-format");
      weight_fmt_explicit = true;
    } else if (a == "--mixa-gguf" || a == "--fitq2-gguf" || a == "--gguf") {
      mixa_gguf_path = need(a == "--fitq2-gguf" ? "--fitq2-gguf" : (a == "--gguf" ? "--gguf" : "--mixa-gguf"));
    } else if (a == "--kv-quant") {
      kv_quant_str = need("--kv-quant");
      if (kv_quant_str == "fp16") kv_quant = kps::keel::tq_kv::VellumKvQuantMode::FP16;
      else if (kv_quant_str == "tq4") kv_quant = kps::keel::tq_kv::VellumKvQuantMode::TQ4;
      else if (kv_quant_str == "tq8") {
        std::cerr << "invalid --kv-quant: tq8 (expected fp16 or tq4; use --kv-quant tq4 --kv-blendq full-k=tq8 for TQ8 full keys)\n";
        return 2;
      } else {
        std::cerr << "invalid --kv-quant: " << kv_quant_str << " (expected fp16 or tq4)\n";
        return 2;
      }
    } else if (a == "--kv-blendq") {
      kv_blendq = need("--kv-blendq");
      bool dummy_swa = false;
      std::vector<uint8_t> dummy_hi;
      std::string berr;
      if (!kps::keel::MuseGlimmerEngine::parse_kv_blendq_spec(kv_blendq, -1, dummy_swa, dummy_hi, berr)) {
        std::cerr << berr << "\n";
        return 2;
      }
    } else if (a == "--prefill-mode") {
      prefill_mode_str = need("--prefill-mode");
      if (prefill_mode_str == "exact") prefill_mode = kps::keel::MusePrefillQuantMode::Exact;
      else if (prefill_mode_str == "iu8" || prefill_mode_str == "iu8_g256") {
        prefill_mode = kps::keel::MusePrefillQuantMode::Had128Iu8G256;
      } else if (prefill_mode_str == "iu4") {
        prefill_mode = kps::keel::MusePrefillQuantMode::Had128Iu4G128;
      } else {
        std::cerr << "invalid --prefill-mode: " << prefill_mode_str << " (expected exact, iu8, or iu4)\n";
        return 2;
      }
    } else if (a == "--prefill-iu4") {
      prefill_mode = kps::keel::MusePrefillQuantMode::Had128Iu4G128;
      prefill_mode_str = "iu4";
    } else if (a == "--no-prefill-iu4") {
      prefill_mode = kps::keel::MusePrefillQuantMode::Exact;
      prefill_mode_str = "exact";
    } else if (a == "--prefill-iu4-clip") {
      prefill_iu4_clip = std::stof(need("--prefill-iu4-clip"));
      if (!std::isfinite(prefill_iu4_clip) || prefill_iu4_clip < 0.1f || prefill_iu4_clip > 1.0f) {
        std::cerr << "invalid --prefill-iu4-clip (expected 0.1..1.0)\n";
        return 2;
      }
    } else if (a == "--prefill-iu4-q8-oproj") {
      prefill_iu4_q8_oproj = true;
    } else if (a == "--no-prefill-iu4-q8-oproj") {
      prefill_iu4_q8_oproj = false;
    } else if (a == "--loop-sidecar") {
      loop_sidecar_path = need("--loop-sidecar");
    } else if (a == "--loop-passes") {
      loop_passes = std::stoi(need("--loop-passes"));
    } else if (a == "--loop-min-passes") {
      loop_min_passes = std::stoi(need("--loop-min-passes"));
    } else if (a == "--loop-exit-eps") {
      loop_exit_eps = std::stof(need("--loop-exit-eps"));
    } else if (a == "--loop-prefill-compact") {
      loop_prefill_compact = true;
    } else if (a == "--no-loop-prefill-compact") {
      loop_prefill_compact = false;
    }
    else if (a == "--top-k") top_k = std::stoi(need("--top-k"));
    else if (a == "--unnormalized-topk") unnormalized_topk = true;
    else if (a == "--tap-pre-window") tap_pre_window = std::stoi(need("--tap-pre-window"));
    else if (a == "--max-rows") max_rows = std::stoi(need("--max-rows"));
    else if (a == "--max-turn-tokens") max_turn_tokens = std::stoi(need("--max-turn-tokens"));
    else if (a == "--shard-rows") shard_rows = std::stoi(need("--shard-rows"));
    else if (a == "--max-ctx") max_ctx = std::stoi(need("--max-ctx"));
    else if (a == "--max-batch") max_batch = std::stoi(need("--max-batch"));
    else if (a == "--max-logit-rows") {
      max_logit_rows = std::stoi(need("--max-logit-rows"));
      max_logit_rows_explicit = true;
    }
    else {
      std::cerr << "unknown arg: " << a << "\n";
      return 2;
    }
  }
  if (model_dir.empty() || hsaco_path.empty() || rows_path.empty() || out_dir.empty()) {
    print_usage(std::cerr);
    return 2;
  }

  if (!mixa_gguf_path.empty()) {
    if (weight_fmt_explicit && weight_fmt != "mixa" && weight_fmt != "fitq2") {
      std::cerr << "--mixa-gguf cannot be combined with --weight-format " << weight_fmt << "\n";
      return 2;
    }
    if (!weight_fmt_explicit) weight_fmt = "mixa";
  }

  kps::keel::MuseWeightMode weight_mode = kps::keel::MuseWeightMode::Had128S4;
  if (weight_fmt == "had128s4") weight_mode = kps::keel::MuseWeightMode::Had128S4;
  else if (weight_fmt == "mxfp4") weight_mode = kps::keel::MuseWeightMode::Mxfp4;
  else if (weight_fmt == "mixa" || weight_fmt == "fitq2") weight_mode = kps::keel::MuseWeightMode::MixA;
  else {
    std::cerr << "unsupported --weight-format: " << weight_fmt
              << " (expected had128s4, mxfp4, mixa, or fitq2)\n";
    return 2;
  }

  if (weight_mode == kps::keel::MuseWeightMode::MixA) {
    if (mixa_gguf_path.empty()) {
      const fs::path default_gguf = fs::path(model_dir) / "model.mixa.gguf";
      if (!fs::is_regular_file(default_gguf)) {
        std::cerr << "--weight-format " << weight_fmt
                  << " requires --mixa-gguf FILE (default " << default_gguf.string() << " not found)\n";
        return 2;
      }
      mixa_gguf_path = default_gguf.string();
    } else if (!fs::is_regular_file(mixa_gguf_path)) {
      std::cerr << "--mixa-gguf file not found: " << mixa_gguf_path << "\n";
      return 2;
    }
  }

  if (loop_exit_eps > 0.0f && !max_logit_rows_explicit) {
    // Match live adaptive-loop pass-2/3/4 chunking distribution by default.
    max_logit_rows = 16;
  }
  if (max_logit_rows <= 0) {
    std::cerr << "--max-logit-rows must be > 0\n";
    return 2;
  }
  if (top_k <= 0) {
    std::cerr << "--top-k must be > 0\n";
    return 2;
  }
  if (tap_pre_window < 0) {
    std::cerr << "--tap-pre-window must be >= 0\n";
    return 2;
  }
  std::vector<int32_t> draft_layers =
      (draft_spec == "none" || draft_spec == "off") ? std::vector<int32_t>{} : parse_layer_spec(draft_spec);
  std::vector<int32_t> tap_layers =
      (tap_spec == "none" || tap_spec == "off") ? std::vector<int32_t>{} : parse_layer_spec(tap_spec);
  if (draft_layers.empty() && tap_layers.empty()) {
    std::cerr << "empty --draft-layers and --tap-layers\n";
    return 2;
  }
  if (!draft_layers.empty() && kv_quant != kps::keel::tq_kv::VellumKvQuantMode::FP16) {
    std::cerr << "--kv-quant " << kv_quant_str
              << " requires --draft-layers none (raw FP16 draft-layer KV capture requires fp16)\n";
    return 2;
  }

  std::vector<InputRow> rows;
  {
    std::ifstream ifs(rows_path);
    if (!ifs) {
      std::cerr << "failed to open rows file: " << rows_path << "\n";
      return 1;
    }
    std::string line;
    int32_t idx = 0;
    while (std::getline(ifs, line)) {
      if (line.empty()) continue;
      auto obj = kps::serve::native_json_wire::object(line);
      auto ids_arr = kps::serve::native_json_wire::array(obj.at("ids"));
      auto mask_arr = kps::serve::native_json_wire::array(obj.at("loss_mask"));
      if (ids_arr.size() < 2 || mask_arr.size() != ids_arr.size()) {
        std::cerr << "row " << idx << ": invalid ids/loss_mask lengths\n";
        return 1;
      }
      InputRow r{};
      r.row_index = idx;
      r.ids.reserve(ids_arr.size());
      for (auto v : ids_arr) r.ids.push_back(static_cast<int32_t>(std::stoll(std::string(v))));
      int32_t p0 = -1;
      for (size_t j = 0; j < mask_arr.size(); ++j) {
        if (mask_arr[j] == "true") {
          p0 = static_cast<int32_t>(j);
          break;
        }
      }
      if (p0 < 0) {
        std::cerr << "row " << idx << ": zero supervised tokens\n";
        return 1;
      }
      const int32_t avail = static_cast<int32_t>(r.ids.size()) - 1 - p0;
      r.p0 = p0;
      r.n_pos = (max_turn_tokens > 0) ? std::min(avail, max_turn_tokens) : avail;
      if (r.n_pos <= 0) continue;
      rows.push_back(std::move(r));
      ++idx;
      if (max_rows > 0 && static_cast<int32_t>(rows.size()) >= max_rows) break;
    }
  }
  if (rows.empty()) {
    std::cerr << "no valid rows loaded\n";
    return 1;
  }

  kps::keel::MuseInitOptions opts{};
  opts.max_ctx = max_ctx;
  opts.max_batch = max_batch;
  opts.max_logit_rows = max_logit_rows;
  opts.max_slots = 1;
  opts.elastic_kv = false;
  opts.use_graphs = false;
  opts.kv_quant = kv_quant;
  opts.kv_blendq = kv_blendq;
  opts.prefill_mode = prefill_mode;
  opts.prefill_iu4 = (prefill_mode == kps::keel::MusePrefillQuantMode::Had128Iu4G128);
  opts.prefill_iu4_clip = prefill_iu4_clip;
  opts.prefill_iu4_q8_oproj = prefill_iu4_q8_oproj;
  opts.lm_head_shortlist_mode = kps::keel::MuseLmHeadShortlistMode::Off;
  opts.hsaco_path = hsaco_path;
  opts.weight_mode = weight_mode;
  opts.mixa_gguf_path = mixa_gguf_path;
  opts.loop_sidecar_path = loop_sidecar_path;
  opts.loop_passes = loop_passes;
  opts.loop_min_passes = loop_min_passes;
  opts.loop_exit_eps = loop_exit_eps;
  opts.loop_prefill_compact = loop_prefill_compact;

  kps::keel::MuseGlimmerEngine engine;
  std::string err;
  const auto t_load0 = std::chrono::steady_clock::now();
  if (!engine.init(opts, err)) {
    std::cerr << "engine init failed: " << err << "\n";
    return 1;
  }
  if (!engine.load_model_dir(model_dir, err)) {
    std::cerr << "engine load_model_dir failed: " << err << "\n";
    return 1;
  }
  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
  std::cerr << "[tcache] loaded " << weight_fmt;
  if (!opts.mixa_gguf_path.empty()) std::cerr << " (" << opts.mixa_gguf_path << ")";
  std::cerr << " in " << load_s << "s; rows=" << rows.size()
            << " taps=" << tap_layers.size() << " draft=" << draft_layers.size()
            << " top_k=" << top_k
            << " kv_quant=" << kv_quant_str
            << " kv_blendq=" << kv_blendq
            << " prefill=" << prefill_mode_str
            << " loop_compact=" << (loop_prefill_compact ? "true" : "false")
            << " max_logit_rows=" << max_logit_rows
            << " unnormalized_topk=" << (unnormalized_topk ? "true" : "false") << "\n";

  kps::keel::MuseGlimmerEngine::MuseTeacherCaptureSpec spec{};
  spec.draft_layers = draft_layers;
  spec.tap_layers = tap_layers;
  spec.top_k = top_k;
  spec.tap_pre_window = tap_pre_window;
  spec.max_sup_chunk = max_logit_rows;
  spec.unnormalized_topk = unnormalized_topk;

  if (shard_rows < 0) {
    std::cerr << "--shard-rows must be >= 0\n";
    return 2;
  }
  const size_t rows_per_shard = (shard_rows > 0) ? static_cast<size_t>(shard_rows) : rows.size();
  const bool multi_shard = (shard_rows > 0);
  int64_t total_toks = 0;
  int32_t n_shards_written = 0;
  const auto t0 = std::chrono::steady_clock::now();

  for (size_t s_beg = 0; s_beg < rows.size(); s_beg += rows_per_shard) {
    const size_t s_end = std::min(rows.size(), s_beg + rows_per_shard);
    std::vector<TensorEntry> entries;
    std::vector<std::vector<uint8_t>> blobs;
    std::ostringstream rows_meta;
    rows_meta << "[";

    for (size_t ri = s_beg; ri < s_end; ++ri) {
      const size_t local_ri = ri - s_beg;
      const auto& r = rows[ri];
      kps::keel::MuseGlimmerEngine::MuseTeacherRowCapture cap{};
      if (!engine.capture_solospec_teacher_row(r.ids, r.p0, r.n_pos, spec, cap, err)) {
        std::cerr << "row " << ri << " capture failed: " << err << "\n";
        return 1;
      }
      const int64_t D = engine.arch().dim;
      const int64_t kvdim = static_cast<int64_t>(engine.arch().n_kv_heads) * engine.arch().head_dim;
      const int64_t n_tap_rows = cap.cap_len - cap.tap_start;
      for (size_t ti = 0; ti < tap_layers.size(); ++ti) {
        std::vector<uint8_t> b = to_bytes(cap.htap_bf16[ti]);
        entries.push_back({"r." + std::to_string(local_ri) + ".htap." + std::to_string(tap_layers[ti]),
                           "BF16", {n_tap_rows, D}, b.size(), 0});
        blobs.push_back(std::move(b));
      }
      for (size_t di = 0; di < draft_layers.size(); ++di) {
        std::vector<uint8_t> kb = to_bytes(cap.k_bf16[di]);
        std::vector<uint8_t> vb = to_bytes(cap.v_bf16[di]);
        entries.push_back({"r." + std::to_string(local_ri) + ".k." + std::to_string(draft_layers[di]),
                           "BF16", {cap.cap_len, kvdim}, kb.size(), 0});
        blobs.push_back(std::move(kb));
        entries.push_back({"r." + std::to_string(local_ri) + ".v." + std::to_string(draft_layers[di]),
                           "BF16", {cap.cap_len, kvdim}, vb.size(), 0});
        blobs.push_back(std::move(vb));
      }
      {
        std::vector<uint8_t> ib = to_bytes(cap.topk_ids);
        std::vector<uint8_t> pb = to_bytes(cap.topk_probs);
        entries.push_back({"r." + std::to_string(local_ri) + ".topk_ids", "U32", {cap.n_pos, top_k}, ib.size(), 0});
        blobs.push_back(std::move(ib));
        entries.push_back({"r." + std::to_string(local_ri) + ".topk_probs", "F32", {cap.n_pos, top_k}, pb.size(), 0});
        blobs.push_back(std::move(pb));
      }
      if (local_ri > 0) rows_meta << ",";
      rows_meta << "{\"row_index\":" << local_ri << ",\"ids\":";
      write_int_vec_json(rows_meta, r.ids);
      rows_meta << ",\"p0\":" << cap.p0 << ",\"n_pos\":" << cap.n_pos
                << ",\"tap_start\":" << cap.tap_start << "}";
      total_toks += cap.cap_len;
      if ((ri + 1) % 10 == 0 || ri + 1 == rows.size()) {
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cerr << "[tcache] row=" << (ri + 1) << "/" << rows.size()
                  << " toks=" << total_toks << " dt=" << dt << "s"
                  << " tps=" << (static_cast<double>(total_toks) / std::max(1e-6, dt)) << "\n";
      }
    }
    rows_meta << "]";

    char sbuf[32];
    std::snprintf(sbuf, sizeof(sbuf), "shard_%02d", n_shards_written);
    const fs::path shard_dir = multi_shard ? (fs::path(out_dir) / sbuf) : fs::path(out_dir);
    fs::create_directories(shard_dir);
    const fs::path st_path = shard_dir / "solospec_cache.safetensors";
    if (!write_safetensors_file(st_path, entries, blobs, err)) {
      std::cerr << err << "\n";
      return 1;
    }
    {
      std::ofstream mfs(shard_dir / "meta.json", std::ios::trunc);
      const int64_t kvdim = static_cast<int64_t>(engine.arch().n_kv_heads) * engine.arch().head_dim;
      mfs << "{\"draft_layer_ids\":";
      write_int_vec_json(mfs, draft_layers);
      mfs << ",\"tap_layer_ids\":";
      write_int_vec_json(mfs, tap_layers);
      mfs << ",\"hidden_size\":" << engine.arch().dim
          << ",\"top_k\":" << top_k
          << ",\"unnormalized_topk\":" << (unnormalized_topk ? "true" : "false")
          << ",\"max_logit_rows\":" << max_logit_rows
          << ",\"kv_dim\":" << kvdim
          << ",\"rows\":" << rows_meta.str() << "}\n";
    }
    ++n_shards_written;
  }
  const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::cout << "{\"ok\":true,\"rows\":" << rows.size()
            << ",\"shards\":" << n_shards_written
            << ",\"tokens\":" << total_toks
            << ",\"elapsed_s\":" << total_s
            << ",\"tok_per_s\":" << (static_cast<double>(total_toks) / std::max(1e-6, total_s))
            << ",\"out_dir\":\"" << out_dir << "\"}\n";
  return 0;
}
