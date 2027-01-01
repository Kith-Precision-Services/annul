// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
//
// Fast served-FITQ2 teacher-cache dumper for Mistral 5 NemoChonk-Nano native blk.40 MTP alignment.
// Tokenizes rollout JSONL rows via the GGUF's exact tokenizer, streams them through
// NemoChonkAqlEngine (FP16 KV, exact full-vocab FITQ2 logits), and writes:
//   mtp_cache.safetensors + meta.json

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

#include "kps/keel/annul_commit.hpp"
#include "kps/keel/nemochonk_aql_engine.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/serve/native_json_wire.hpp"
#include "kps/serve/teacher_cache_io.hpp"

namespace fs = std::filesystem;
namespace jw = kps::serve::native_json_wire;
namespace tcio = kps::serve::teacher_cache_io;

namespace {

struct InputRow {
  std::string prompt_id;
  std::vector<int32_t> ids;
  int32_t p0 = 0;
  int32_t n_pos = 0;
  int32_t prompt_tokens_srv = 0;
};

void print_usage(std::ostream& os) {
  os << "usage: annul_nemochonk_mtp_cache --model GGUF --hsaco FILE --rows JSONL --out-dir DIR "
        "[--top-k 64] [--kv-pre-window 512] [--tap-layers 3,12,22,32,39] [--tap-pre-window 128] "
        "[--dflash-dir DIR] [--split train|test] [--skip-kv] [--max-ctx 8192] [--max-batch 128] "
        "[--max-rows 0] [--max-turn-tokens 256] [--skip-prompt-delta 8]\n";
}

bool write_per_row_dflash_safetensors(
    const fs::path& path,
    const std::vector<int32_t>& tap_layers,
    int64_t D,
    const std::vector<int32_t>& ids,
    int32_t p0,
    const kps::keel::NemoChonkAqlEngine::MtpTeacherRowCapture& cap,
    std::string& err) {
  std::vector<uint8_t> loss_mask(ids.size(), 0u);
  for (size_t i = static_cast<size_t>(std::max<int32_t>(0, p0)); i < ids.size(); ++i) {
    loss_mask[i] = 1u;
  }
  return tcio::write_per_row_dflash_safetensors(
      path, tap_layers, D, cap.tap_rows, cap.n_pos, cap.top_k,
      cap.htap_bf16, cap.topk_ids, cap.topk_probs, ids, loss_mask, err);
}

}  // namespace

int main(int argc, char** argv) {
  if (kps::keel::said_version(argc, argv, "annul_nemochonk_mtp_cache")) return 0;
  std::string model_path, hsaco_path, rows_path, out_dir, tap_spec, dflash_dir;
  std::string split_name = "train";
  int32_t top_k = 64;
  int32_t kv_pre_window = 512;
  int32_t tap_pre_window = 128;
  bool capture_kv = true;
  int32_t max_ctx = 8192;
  int32_t max_batch = 128;
  int32_t max_rows = 0;
  int32_t max_turn_tokens = 256;
  int32_t skip_prompt_delta = 8;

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
    else if (a == "--hsaco" || a == "--cubin") hsaco_path = need(a == "--cubin" ? "--cubin" : "--hsaco");
    else if (a == "--rows") rows_path = need("--rows");
    else if (a == "--out-dir") out_dir = need("--out-dir");
    else if (a == "--top-k") top_k = std::stoi(need("--top-k"));
    else if (a == "--kv-pre-window") kv_pre_window = std::stoi(need("--kv-pre-window"));
    else if (a == "--tap-layers") tap_spec = need("--tap-layers");
    else if (a == "--tap-pre-window") tap_pre_window = std::stoi(need("--tap-pre-window"));
    else if (a == "--dflash-dir") dflash_dir = need("--dflash-dir");
    else if (a == "--split") split_name = need("--split");
    else if (a == "--skip-kv") capture_kv = false;
    else if (a == "--max-ctx") max_ctx = std::stoi(need("--max-ctx"));
    else if (a == "--max-batch") max_batch = std::stoi(need("--max-batch"));
    else if (a == "--max-rows") max_rows = std::stoi(need("--max-rows"));
    else if (a == "--max-turn-tokens") max_turn_tokens = std::stoi(need("--max-turn-tokens"));
    else if (a == "--skip-prompt-delta") skip_prompt_delta = std::stoi(need("--skip-prompt-delta"));
    else {
      std::cerr << "unknown arg: " << a << "\n";
      return 2;
    }
  }
  if (model_path.empty() || hsaco_path.empty() || rows_path.empty() || out_dir.empty()) {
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
        const std::string ctxt = jw::string(obj.at("completion_text"));
        std::string pid = "row_" + std::to_string(line_idx - 1);
        if (auto it = obj.find("prompt_id"); it != obj.end() && it->second != "null") {
          pid = jw::string(it->second);
        }
        int32_t pt_srv = 0;
        if (auto it = obj.find("prompt_tokens_srv"); it != obj.end() && it->second != "null") {
          pt_srv = static_cast<int32_t>(std::stoll(std::string(it->second)));
        }
        auto p_ids_u = kps::keel::encode_text(tok, ptxt, /*parse_special=*/true);
        auto c_ids_u = kps::keel::encode_text(tok, ctxt, /*parse_special=*/true);
        const int32_t p0 = static_cast<int32_t>(p_ids_u.size());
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
  opts.kv_quant = kps::keel::tq_kv::VellumKvQuantMode::FP16;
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

  const std::vector<int32_t> tap_layers = tap_spec.empty() ? std::vector<int32_t>{} : tcio::parse_layer_spec(tap_spec);
  const bool emit_dflash_rows = !dflash_dir.empty() && !tap_layers.empty();
  const int64_t D = engine.arch().dim;
  const int64_t kv_dim = static_cast<int64_t>(engine.arch().n_kv_heads) * engine.arch().head_dim;

  fs::create_directories(out_dir);
  if (emit_dflash_rows) fs::create_directories(dflash_dir);
  const fs::path st_path = fs::path(out_dir) / "mtp_cache.safetensors";
  const fs::path raw_path = fs::path(out_dir) / "mtp_cache.data.tmp";
  std::ofstream raw_ofs(raw_path, std::ios::binary | std::ios::trunc);
  if (!raw_ofs) {
    std::cerr << "failed to open streaming data file: " << raw_path << "\n";
    return 1;
  }

  std::vector<tcio::TensorEntry> entries;
  std::ostringstream rows_meta;
  std::ostringstream df_rows_meta;
  rows_meta << "[";
  df_rows_meta << "[";

  int64_t total_toks = 0;
  double mass_acc = 0.0;
  const auto t0 = std::chrono::steady_clock::now();
  for (size_t ri = 0; ri < rows.size(); ++ri) {
    const auto& r = rows[ri];
    kps::keel::NemoChonkAqlEngine::MtpTeacherRowCapture cap{};
    if (!engine.capture_mtp_teacher_row(r.ids, r.p0, r.n_pos, top_k, kv_pre_window, cap, err,
                                        tap_layers, tap_pre_window, capture_kv)) {
      std::cerr << "row " << ri << " (" << r.prompt_id << ") capture failed: " << err << "\n";
      return 1;
    }
    const std::string pfx = "r." + std::to_string(ri) + ".";
    if (!tcio::stream_tensor(raw_ofs, entries, pfx + "trunk_h", "BF16", {cap.n_pos, D}, cap.trunk_h_bf16, err)) {
      std::cerr << err << "\n";
      return 1;
    }
    if (capture_kv) {
      if (!tcio::stream_tensor(raw_ofs, entries, pfx + "k", "BF16", {cap.kv_rows, kv_dim}, cap.k_bf16, err) ||
          !tcio::stream_tensor(raw_ofs, entries, pfx + "v", "BF16", {cap.kv_rows, kv_dim}, cap.v_bf16, err)) {
        std::cerr << err << "\n";
        return 1;
      }
    }
    if (!emit_dflash_rows) {
      for (size_t ti = 0; ti < tap_layers.size(); ++ti) {
        if (!tcio::stream_tensor(raw_ofs, entries, pfx + "htap." + std::to_string(tap_layers[ti]),
                                 "BF16", {cap.tap_rows, D}, cap.htap_bf16[ti], err)) {
          std::cerr << err << "\n";
          return 1;
        }
      }
    } else {
      char fname[64];
      std::snprintf(fname, sizeof(fname), "row_%05zu.safetensors", ri);
      if (!write_per_row_dflash_safetensors(fs::path(dflash_dir) / fname, tap_layers, D, r.ids, r.p0, cap, err)) {
        std::cerr << err << "\n";
        return 1;
      }
      const int64_t turn_end = std::min<int64_t>(
          static_cast<int64_t>(r.ids.size()),
          static_cast<int64_t>(cap.p0) + static_cast<int64_t>(cap.n_pos) + 1);
      if (ri > 0) df_rows_meta << ",";
      df_rows_meta << "{\"file\":\"" << fname << "\",\"p0\":" << cap.p0
                   << ",\"n_pos\":" << cap.n_pos
                   << ",\"tap_start\":" << cap.tap_start
                   << ",\"turns\":[{\"start\":" << cap.p0 << ",\"end\":" << turn_end << "}]"
                   << ",\"walk\":";
      tcio::write_json_str(df_rows_meta, r.prompt_id);
      df_rows_meta << ",\"split\":";
      tcio::write_json_str(df_rows_meta, split_name);
      df_rows_meta << "}";
    }
    if (!tcio::stream_tensor(raw_ofs, entries, pfx + "topk_ids", "U32", {cap.n_pos, cap.top_k}, cap.topk_ids, err) ||
        !tcio::stream_tensor(raw_ofs, entries, pfx + "topk_probs", "F32", {cap.n_pos, cap.top_k}, cap.topk_probs, err)) {
      std::cerr << err << "\n";
      return 1;
    }
    if (ri > 0) rows_meta << ",";
    rows_meta << "{\"row_index\":" << ri << ",\"prompt_id\":";
    tcio::write_json_str(rows_meta, r.prompt_id);
    rows_meta << ",\"ids\":";
    tcio::write_int_vec_json(rows_meta, r.ids);
    rows_meta << ",\"p0\":" << cap.p0 << ",\"n_pos\":" << cap.n_pos
              << ",\"kv_start\":" << cap.kv_start;
    if (!tap_layers.empty()) {
      rows_meta << ",\"tap_start\":" << cap.tap_start;
    }
    rows_meta << "}";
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
  df_rows_meta << "]";
  raw_ofs.close();

  if (!tcio::finalize_streaming_safetensors(st_path, raw_path, entries, err)) {
    std::cerr << err << "\n";
    return 1;
  }
  {
    std::ofstream mfs(fs::path(out_dir) / "meta.json", std::ios::trunc);
    mfs << "{\"hidden_size\":" << D
        << ",\"kv_dim\":" << kv_dim
        << ",\"top_k\":" << top_k;
    if (!tap_layers.empty()) {
      mfs << ",\"tap_layer_ids\":";
      tcio::write_int_vec_json(mfs, tap_layers);
    }
    mfs << ",\"rows\":" << rows_meta.str() << "}\n";
  }
  if (emit_dflash_rows) {
    std::ofstream dfs(fs::path(dflash_dir) / "meta.json", std::ios::trunc);
    dfs << "{\"tap_layer_ids\":";
    tcio::write_int_vec_json(dfs, tap_layers);
    dfs << ",\"hidden_size\":" << D
        << ",\"top_k\":" << top_k
        << ",\"rows\":" << df_rows_meta.str() << "}\n";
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
