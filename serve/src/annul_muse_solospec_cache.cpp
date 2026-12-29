// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
//
// Fast Had128S4 / Mix-A (FITQ2) teacher-cache dumper for Muse Glimmer 1.5
// SoloSpec and DFlash-2 training. Streams rows through MuseGlimmerEngine
// (exact served weights, FP16 KV, exact softcapped full-vocab lm_head) and
// writes either:
//   - monolithic solospec_cache.safetensors + meta.json (default), or
//   - per-row streaming row_000000.safetensors ... + meta.json (--per-row / --dflash-dir).

#include <algorithm>
#include <chrono>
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
#include "kps/keel/muse_glimmer_engine.hpp"
#include "kps/serve/native_json_wire.hpp"
#include "kps/serve/teacher_cache_io.hpp"

namespace fs = std::filesystem;
namespace jw = kps::serve::native_json_wire;
namespace tcio = kps::serve::teacher_cache_io;

namespace {

struct RowTurn {
  int64_t start = 0;
  int64_t end = 0;
  bool has_seed = false;
  uint64_t seed = 0;
};

struct InputRow {
  int32_t row_index = 0;
  std::vector<int32_t> ids;
  std::vector<uint8_t> loss_mask;
  std::vector<RowTurn> turns;
  std::string walk;
  std::string split;
  int32_t p0 = 0;
  int32_t n_pos = 0;
};

void write_turns_json(std::ostream& os, const std::vector<RowTurn>& turns) {
  os << "[";
  for (size_t i = 0; i < turns.size(); ++i) {
    if (i > 0) os << ",";
    os << "{\"start\":" << turns[i].start << ",\"end\":" << turns[i].end;
    if (turns[i].has_seed) os << ",\"seed\":" << turns[i].seed;
    os << "}";
  }
  os << "]";
}

void print_usage(std::ostream& os) {
  os << "usage: annul_muse_solospec_cache --model DIR --hsaco FILE --rows JSONL "
        "(--out-dir DIR | --dflash-dir DIR) "
        "[--weight-format had128s4|mxfp4|mixa|fitq2] [--mixa-gguf FILE] "
        "[--loop-sidecar FILE] [--loop-passes 0] [--loop-min-passes 2] "
        "[--loop-exit-eps 0.0] [--[no-]loop-prefill-compact] "
        "[--kv-quant fp16] [--draft-layers 48-51] [--tap-layers 9,19,29,39,47] "
        "[--prefill-iu4] [--top-k 64] [--tap-pre-window 0] [--skip-kv] "
        "[--per-row] [--dflash-dir DIR] [--split train] [--skip-prompt-delta 0] "
        "[--max-ctx 8192] [--max-batch 512] [--max-logit-rows 128] "
        "[--max-rows 0] [--max-turn-tokens 0]\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (kps::keel::said_version(argc, argv, "annul_muse_solospec_cache")) return 0;
  std::string model_dir, hsaco_path, rows_path, out_dir, dflash_dir, mixa_gguf_path;
  std::string loop_sidecar_path;
  std::string draft_spec = "48-51";
  std::string tap_spec = "9,19,29,39,47";
  std::string weight_fmt = "had128s4";
  std::string kv_quant = "fp16";
  std::string default_split = "train";
  bool weight_fmt_explicit = false;
  bool skip_kv = false;
  bool per_row = false;
  bool loop_prefill_compact = true;
  int32_t loop_passes = 0;
  int32_t loop_min_passes = 2;
  float loop_exit_eps = 0.0f;
  int32_t top_k = 64;
  int32_t tap_pre_window = 0;
  int32_t max_rows = 0;
  int32_t max_turn_tokens = 0;
  int32_t skip_prompt_delta = 0;
  int32_t max_ctx = 8192;
  int32_t max_batch = 512;
  bool prefill_iu4 = false;
  int32_t max_logit_rows = 128;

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
    else if (a == "--dflash-dir") {
      dflash_dir = need("--dflash-dir");
      per_row = true;
    } else if (a == "--per-row") per_row = true;
    else if (a == "--skip-kv") skip_kv = true;
    else if (a == "--split") default_split = need("--split");
    else if (a == "--skip-prompt-delta") skip_prompt_delta = std::stoi(need("--skip-prompt-delta"));
    else if (a == "--kv-quant") kv_quant = need("--kv-quant");
    else if (a == "--draft-layers") draft_spec = need("--draft-layers");
    else if (a == "--tap-layers") tap_spec = need("--tap-layers");
    else if (a == "--weight-format" || a == "--weights") {
      weight_fmt = need(a == "--weights" ? "--weights" : "--weight-format");
      weight_fmt_explicit = true;
    } else if (a == "--mixa-gguf" || a == "--fitq2-gguf" || a == "--gguf") {
      mixa_gguf_path = need(a == "--fitq2-gguf" ? "--fitq2-gguf" : (a == "--gguf" ? "--gguf" : "--mixa-gguf"));
    }
    else if (a == "--loop-sidecar") loop_sidecar_path = need("--loop-sidecar");
    else if (a == "--loop-passes") loop_passes = std::stoi(need("--loop-passes"));
    else if (a == "--loop-min-passes") loop_min_passes = std::stoi(need("--loop-min-passes"));
    else if (a == "--loop-exit-eps") loop_exit_eps = std::stof(need("--loop-exit-eps"));
    else if (a == "--loop-prefill-compact") loop_prefill_compact = true;
    else if (a == "--no-loop-prefill-compact") loop_prefill_compact = false;
    else if (a == "--prefill-iu4") prefill_iu4 = true;
    else if (a == "--top-k") top_k = std::stoi(need("--top-k"));
    else if (a == "--tap-pre-window") tap_pre_window = std::stoi(need("--tap-pre-window"));
    else if (a == "--max-rows") max_rows = std::stoi(need("--max-rows"));
    else if (a == "--max-turn-tokens") max_turn_tokens = std::stoi(need("--max-turn-tokens"));
    else if (a == "--max-ctx") max_ctx = std::stoi(need("--max-ctx"));
    else if (a == "--max-batch") max_batch = std::stoi(need("--max-batch"));
    else if (a == "--max-logit-rows") max_logit_rows = std::stoi(need("--max-logit-rows"));
    else {
      std::cerr << "unknown arg: " << a << "\n";
      return 2;
    }
  }
  const std::string target_dir = !dflash_dir.empty() ? dflash_dir : out_dir;
  if (model_dir.empty() || hsaco_path.empty() || rows_path.empty() || target_dir.empty()) {
    print_usage(std::cerr);
    return 2;
  }
  if (kv_quant != "fp16" && kv_quant != "FP16") {
    std::cerr << "unsupported --kv-quant: " << kv_quant
              << " (teacher cache capture requires fp16)\n";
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

  if (tap_pre_window < 0) {
    std::cerr << "--tap-pre-window must be >= 0\n";
    return 2;
  }
  std::vector<int32_t> draft_layers = (skip_kv || per_row) ? std::vector<int32_t>{} : tcio::parse_layer_spec(draft_spec);
  std::vector<int32_t> tap_layers = tcio::parse_layer_spec(tap_spec);
  if (!skip_kv && !per_row && draft_layers.empty()) {
    std::cerr << "empty --draft-layers (pass --skip-kv or --per-row to omit KV capture)\n";
    return 2;
  }
  if (per_row && tap_layers.empty()) {
    std::cerr << "--per-row / --dflash-dir requires non-empty --tap-layers\n";
    return 2;
  }

  std::vector<InputRow> rows;
  int32_t skipped = 0;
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
      auto obj = jw::object(line);
      auto ids_arr = jw::array(obj.at("ids"));
      auto mask_arr = jw::array(obj.at("loss_mask"));
      if (ids_arr.size() < 2 || mask_arr.size() != ids_arr.size()) {
        std::cerr << "row " << idx << ": invalid ids/loss_mask lengths\n";
        return 1;
      }
      InputRow r{};
      r.row_index = idx;
      r.ids.reserve(ids_arr.size());
      for (auto v : ids_arr) r.ids.push_back(static_cast<int32_t>(std::stoll(std::string(v))));
      r.loss_mask.resize(mask_arr.size(), 0u);
      int32_t p0 = -1;
      int32_t n_sup = 0;
      for (size_t j = 0; j < mask_arr.size(); ++j) {
        const bool sup = (mask_arr[j] == "true" || mask_arr[j] == "1");
        if (sup) {
          r.loss_mask[j] = 1u;
          ++n_sup;
          if (p0 < 0) p0 = static_cast<int32_t>(j);
        }
      }
      if (p0 < 0) {
        if (skip_prompt_delta > 0) {
          ++skipped;
          ++idx;
          continue;
        }
        std::cerr << "row " << idx << ": zero supervised tokens\n";
        return 1;
      }
      if (skip_prompt_delta > 0 && n_sup < skip_prompt_delta) {
        ++skipped;
        ++idx;
        continue;
      }
      const int32_t avail = static_cast<int32_t>(r.ids.size()) - 1 - p0;
      r.p0 = p0;
      r.n_pos = (max_turn_tokens > 0) ? std::min(avail, max_turn_tokens) : avail;
      if (r.n_pos <= 0 || r.p0 + r.n_pos > max_ctx) {
        if (r.p0 + r.n_pos > max_ctx) {
          std::cerr << "[tcache] skip row " << idx << " (cap_len=" << (r.p0 + r.n_pos)
                    << " > max_ctx=" << max_ctx << ")\n";
        }
        ++skipped;
        ++idx;
        continue;
      }
      // When --max-turn-tokens truncates r.n_pos < avail, clear loss_mask past the captured
      // target window so downstream loaders walking loss_mask stay strictly inside [0, p0 + n_pos].
      const int32_t cap_end = r.p0 + r.n_pos;
      const int32_t scan_end = std::min<int32_t>(static_cast<int32_t>(r.ids.size()), cap_end + 1);
      for (int32_t j = scan_end; j < static_cast<int32_t>(r.loss_mask.size()); ++j) {
        r.loss_mask[static_cast<size_t>(j)] = 0u;
      }
      if (auto it = obj.find("turns"); it != obj.end() && it->second != "null") {
        for (auto tv : jw::array(it->second)) {
          auto tobj = jw::object(tv);
          RowTurn t{};
          t.start = std::stoll(std::string(tobj.at("start")));
          t.end = std::stoll(std::string(tobj.at("end")));
          if (auto sit = tobj.find("seed"); sit != tobj.end() && sit->second != "null") {
            t.has_seed = true;
            t.seed = jw::unsigned_integer(sit->second, "turn.seed");
          }
          r.turns.push_back(t);
        }
      }
      if (r.turns.empty()) {
        int32_t cur = r.p0;
        while (cur < cap_end) {
          while (cur < cap_end && r.loss_mask[static_cast<size_t>(cur)] == 0u) ++cur;
          if (cur >= cap_end) break;
          const int32_t start = cur;
          while (cur < scan_end && r.loss_mask[static_cast<size_t>(cur)] != 0u) ++cur;
          r.turns.push_back(RowTurn{static_cast<int64_t>(start), static_cast<int64_t>(cur), false, 0});
        }
      }
      if (auto it = obj.find("walk"); it != obj.end() && it->second != "null") {
        r.walk = jw::string(it->second);
      } else if (auto pit = obj.find("prompt_id"); pit != obj.end() && pit->second != "null") {
        r.walk = jw::string(pit->second);
      } else {
        r.walk = "row_" + std::to_string(idx);
      }
      if (auto it = obj.find("split"); it != obj.end() && it->second != "null") {
        r.split = jw::string(it->second);
      }
      if (r.split.empty()) r.split = default_split;

      rows.push_back(std::move(r));
      ++idx;
      if (max_rows > 0 && static_cast<int32_t>(rows.size()) >= max_rows) break;
    }
  }
  if (rows.empty()) {
    std::cerr << "no valid rows loaded (skipped=" << skipped << ")\n";
    return 1;
  }

  kps::keel::MuseInitOptions opts{};
  opts.max_ctx = max_ctx;
  opts.max_batch = max_batch;
  opts.prefill_iu4 = prefill_iu4;
  opts.max_logit_rows = max_logit_rows;
  opts.max_slots = 1;
  opts.elastic_kv = false;
  opts.use_graphs = false;
  opts.kv_quant = kps::keel::tq_kv::VellumKvQuantMode::FP16;
  opts.lm_head_shortlist_mode = kps::keel::MuseLmHeadShortlistMode::Off;
  opts.hsaco_path = hsaco_path;
  opts.weight_mode = weight_mode;
  opts.mixa_gguf_path = mixa_gguf_path;
  if (!loop_sidecar_path.empty() && loop_sidecar_path != "off") {
    if (!fs::is_regular_file(loop_sidecar_path)) {
      std::cerr << "--loop-sidecar file not found: " << loop_sidecar_path << "\n";
      return 2;
    }
    opts.loop_sidecar_path = loop_sidecar_path;
    opts.loop_passes = loop_passes;
    opts.loop_min_passes = loop_min_passes;
    opts.loop_exit_eps = loop_exit_eps;
    opts.loop_prefill_compact = loop_prefill_compact;
  }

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
  if (!opts.loop_sidecar_path.empty()) {
    std::cerr << " + loop(" << fs::path(opts.loop_sidecar_path).filename().string()
              << ", passes=" << opts.loop_passes << ", min=" << opts.loop_min_passes
              << ", eps=" << opts.loop_exit_eps << ")";
  }
  std::cerr << " in " << load_s << "s; mode=" << (per_row ? "per-row" : "monolithic")
            << " rows=" << rows.size() << " skipped=" << skipped
            << " taps=" << tap_layers.size() << " draft=" << draft_layers.size()
            << " top_k=" << top_k << "\n";

  kps::keel::MuseGlimmerEngine::MuseTeacherCaptureSpec spec{};
  spec.draft_layers = draft_layers;
  spec.tap_layers = tap_layers;
  spec.top_k = top_k;
  spec.tap_pre_window = tap_pre_window;

  fs::create_directories(target_dir);
  const fs::path st_path = fs::path(target_dir) / "solospec_cache.safetensors";
  const fs::path raw_path = fs::path(target_dir) / "solospec_cache.data.tmp";
  std::ofstream raw_ofs;
  std::vector<tcio::TensorEntry> entries;
  if (!per_row) {
    raw_ofs.open(raw_path, std::ios::binary | std::ios::trunc);
    if (!raw_ofs) {
      std::cerr << "failed to open streaming data file: " << raw_path << "\n";
      return 1;
    }
  }

  const int64_t D = engine.arch().dim;
  const int64_t kvdim = static_cast<int64_t>(engine.arch().n_kv_heads) * engine.arch().head_dim;
  std::ostringstream rows_meta;
  rows_meta << "[";

  int64_t total_toks = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (size_t ri = 0; ri < rows.size(); ++ri) {
    const auto& r = rows[ri];
    kps::keel::MuseGlimmerEngine::MuseTeacherRowCapture cap{};
    if (!engine.capture_solospec_teacher_row(r.ids, r.p0, r.n_pos, spec, cap, err)) {
      std::cerr << "row " << ri << " capture failed: " << err << "\n";
      return 1;
    }
    const int64_t n_tap_rows = cap.cap_len - cap.tap_start;
    if (per_row) {
      char fname[64];
      std::snprintf(fname, sizeof(fname), "row_%06zu.safetensors", ri);
      if (!tcio::write_per_row_dflash_safetensors(
              fs::path(target_dir) / fname, tap_layers, D, n_tap_rows, cap.n_pos, top_k,
              cap.htap_bf16, cap.topk_ids, cap.topk_probs, r.ids, r.loss_mask, err)) {
        std::cerr << err << "\n";
        return 1;
      }
      if (ri > 0) rows_meta << ",";
      rows_meta << "{\"file\":\"" << fname << "\",\"p0\":" << cap.p0
                << ",\"n_pos\":" << cap.n_pos
                << ",\"tap_start\":" << cap.tap_start
                << ",\"turns\":";
      write_turns_json(rows_meta, r.turns);
      rows_meta << ",\"walk\":";
      tcio::write_json_str(rows_meta, r.walk);
      rows_meta << ",\"split\":";
      tcio::write_json_str(rows_meta, r.split);
      rows_meta << "}";
    } else {
      const std::string pfx = "r." + std::to_string(ri) + ".";
      for (size_t ti = 0; ti < tap_layers.size(); ++ti) {
        if (!tcio::stream_tensor(raw_ofs, entries,
                                 pfx + "htap." + std::to_string(tap_layers[ti]),
                                 "BF16", {n_tap_rows, D}, cap.htap_bf16[ti], err)) {
          std::cerr << err << "\n";
          return 1;
        }
      }
      for (size_t di = 0; di < draft_layers.size(); ++di) {
        const std::string lstr = std::to_string(draft_layers[di]);
        if (!tcio::stream_tensor(raw_ofs, entries, pfx + "k." + lstr, "BF16",
                                 {cap.cap_len, kvdim}, cap.k_bf16[di], err) ||
            !tcio::stream_tensor(raw_ofs, entries, pfx + "v." + lstr, "BF16",
                                 {cap.cap_len, kvdim}, cap.v_bf16[di], err)) {
          std::cerr << err << "\n";
          return 1;
        }
      }
      if (!tcio::stream_tensor(raw_ofs, entries, pfx + "topk_ids", "U32",
                               {cap.n_pos, top_k}, cap.topk_ids, err) ||
          !tcio::stream_tensor(raw_ofs, entries, pfx + "topk_probs", "F32",
                               {cap.n_pos, top_k}, cap.topk_probs, err)) {
        std::cerr << err << "\n";
        return 1;
      }
      if (ri > 0) rows_meta << ",";
      rows_meta << "{\"row_index\":" << ri << ",\"ids\":";
      tcio::write_int_vec_json(rows_meta, r.ids);
      rows_meta << ",\"p0\":" << cap.p0 << ",\"n_pos\":" << cap.n_pos
                << ",\"tap_start\":" << cap.tap_start << "}";
    }
    total_toks += cap.cap_len;
    if ((ri + 1) % 10 == 0 || ri + 1 == rows.size()) {
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::cerr << "[tcache] row=" << (ri + 1) << "/" << rows.size()
                << " toks=" << total_toks << " dt=" << dt << "s"
                << " tps=" << (static_cast<double>(total_toks) / std::max(1e-6, dt)) << "\n";
    }
  }
  rows_meta << "]";

  if (!per_row) {
    raw_ofs.close();
    if (!tcio::finalize_streaming_safetensors(st_path, raw_path, entries, err)) {
      std::cerr << err << "\n";
      return 1;
    }
  }
  {
    std::ofstream mfs(fs::path(target_dir) / "meta.json", std::ios::trunc);
    if (per_row) {
      mfs << "{\"tap_layer_ids\":";
      tcio::write_int_vec_json(mfs, tap_layers);
      mfs << ",\"hidden_size\":" << D
          << ",\"top_k\":" << top_k;
      if (!opts.loop_sidecar_path.empty()) {
        mfs << ",\"loop_sidecar\":";
        tcio::write_json_str(mfs, fs::path(opts.loop_sidecar_path).filename().string());
        mfs << ",\"loop_passes\":" << opts.loop_passes
            << ",\"loop_min_passes\":" << opts.loop_min_passes
            << ",\"loop_exit_eps\":" << opts.loop_exit_eps;
      }
      mfs << ",\"rows\":" << rows_meta.str() << "}\n";
    } else {
      mfs << "{\"draft_layer_ids\":";
      tcio::write_int_vec_json(mfs, draft_layers);
      mfs << ",\"tap_layer_ids\":";
      tcio::write_int_vec_json(mfs, tap_layers);
      mfs << ",\"hidden_size\":" << D
          << ",\"top_k\":" << top_k
          << ",\"kv_dim\":" << kvdim
          << ",\"rows\":" << rows_meta.str() << "}\n";
    }
  }
  const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::cout << "{\"ok\":true,\"mode\":\"" << (per_row ? "per-row" : "monolithic")
            << "\",\"rows\":" << rows.size()
            << ",\"skipped\":" << skipped
            << ",\"tokens\":" << total_toks
            << ",\"elapsed_s\":" << total_s
            << ",\"tok_per_s\":" << (static_cast<double>(total_toks) / std::max(1e-6, total_s))
            << ",\"out_dir\":";
  tcio::write_json_str(std::cout, target_dir);
  std::cout << "}\n";
  return 0;
}
